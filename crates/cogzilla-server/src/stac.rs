use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};
use std::path::Path;
use std::sync::Arc;

use bytes::Bytes;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::ColormapName;
use cogzilla_kernel::png_fast::{encode_filtered_png, filter_sub_rgb_row};
use cogzilla_raster::SampleType;
use dashmap::DashMap;

use crate::engine::{EngineError, TileEngine};
use crate::http::zarr::OpenedZarrAsset;

/// Raster storage format for an entry in [`StacItem::assets`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AssetFormat {
    Cog,
    Zarr,
}

/// Resolved STAC asset metadata preserved alongside its href (#715).
#[derive(Debug, Clone, PartialEq)]
pub struct StacAssetMeta {
    pub href: String,
    pub media_type: Option<String>,
    pub roles: Vec<String>,
    pub format: AssetFormat,
    /// Optional STAC `xarray:open_kwargs` metadata for Zarr stores.
    pub open_kwargs: Option<serde_json::Value>,
    /// Data variable names listed in an asset-level `cube:variables` object.
    pub cube_data_variables: Vec<String>,
    /// Optional STAC `rpc:*` rational polynomial camera coefficients on this asset.
    pub rpc: Option<cogzilla_tiff::RpcCoeffs>,
}

impl Hash for StacAssetMeta {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.href.hash(state);
        self.media_type.hash(state);
        self.roles.hash(state);
        self.format.hash(state);
        self.cube_data_variables.hash(state);
    }
}

impl StacAssetMeta {
    pub fn cog(href: String) -> Self {
        Self {
            href,
            media_type: None,
            roles: Vec::new(),
            format: AssetFormat::Cog,
            open_kwargs: None,
            cube_data_variables: Vec::new(),
            rpc: None,
        }
    }
}

fn extract_cube_data_vars(val: Option<&serde_json::Value>) -> Vec<String> {
    val.and_then(|v| v.as_object())
        .map(|obj| {
            obj.iter()
                .filter(|(_, meta)| {
                    meta.get("type").and_then(|t| t.as_str()) == Some("data")
                })
                .map(|(k, _)| k.clone())
                .collect()
        })
        .unwrap_or_default()
}

/// Format-polymorphic raster handle resolved for `/stac/*` routes (#715).
#[derive(Clone)]
pub(crate) enum StacRasterAsset {
    Cog(Arc<OpenedCog>),
    Zarr(Arc<OpenedZarrAsset>),
}

impl StacRasterAsset {
    pub(crate) fn band_count(&self) -> u16 {
        match self {
            StacRasterAsset::Cog(cog) => {
                let ifd = cog.index.full_res();
                if cogzilla_codec::alpha_channel_index(
                    ifd.samples_per_pixel as usize,
                    &ifd.extra_samples,
                )
                .is_some()
                {
                    ifd.samples_per_pixel.saturating_sub(1).max(1)
                } else {
                    ifd.samples_per_pixel
                }
            }
            StacRasterAsset::Zarr(_) => 1,
        }
    }

    pub(crate) fn sample_type(&self) -> SampleType {
        match self {
            StacRasterAsset::Cog(cog) => cog.index.full_res().sample_type,
            StacRasterAsset::Zarr(z) => z.dtype,
        }
    }

    pub(crate) fn as_cog(&self) -> Option<&Arc<OpenedCog>> {
        match self {
            StacRasterAsset::Cog(c) => Some(c),
            StacRasterAsset::Zarr(_) => None,
        }
    }

    pub(crate) fn wgs84_bounds_with_ortho(
        &self,
        engine: &TileEngine,
        ortho: &crate::ortho::OrthoOptions,
    ) -> Result<[f64; 4], EngineError> {
        match self {
            StacRasterAsset::Cog(cog) => {
                crate::ortho::cog_wgs84_bounds_with_ortho(engine, cog, ortho)
            }
            StacRasterAsset::Zarr(z) => Ok(z.wgs84_bounds),
        }
    }
}

/// Result of opening requested STAC assets: pure-COG preserves the zero-overhead fast path,
/// while Zarr or mixed COG+Zarr items share the format-polymorphic plane/sampling pipeline.
#[derive(Clone)]
pub(crate) enum ResolvedAssets {
    AllCog(Vec<Arc<OpenedCog>>),
    Mixed(Vec<StacRasterAsset>),
}

impl ResolvedAssets {
    pub(crate) fn as_polymorphic(&self) -> Vec<StacRasterAsset> {
        match self {
            ResolvedAssets::AllCog(v) => v.iter().cloned().map(StacRasterAsset::Cog).collect(),
            ResolvedAssets::Mixed(v) => v.clone(),
        }
    }

    pub(crate) fn into_raster_assets(self) -> Vec<StacRasterAsset> {
        match self {
            ResolvedAssets::AllCog(v) => v.into_iter().map(StacRasterAsset::Cog).collect(),
            ResolvedAssets::Mixed(v) => v,
        }
    }
}

/// Parsed & cached STAC Item holding resolved raster asset metadata.
#[derive(Debug, Clone)]
pub struct StacItem {
    pub id: String,
    pub bbox: Option<[f64; 4]>,
    pub geometry: Option<serde_json::Value>,
    /// Ordered map of raster asset key -> resolved asset metadata (`href`, media type, format).
    pub assets: BTreeMap<String, StacAssetMeta>,
    /// Optional STAC `cube:variables` data variable names (from item root or `properties`).
    pub cube_data_variables: Vec<String>,
    /// Optional STAC Render Extension (`renders`) definitions.
    pub renders: BTreeMap<String, serde_json::Value>,
    /// Optional item-level STAC `rpc:*` / `sat:*` rational polynomial coefficients.
    pub item_rpc: Option<cogzilla_tiff::RpcCoeffs>,
    /// Optional companion `.RPB` sidecar asset or link href on the item.
    pub rpc_sidecar_href: Option<String>,
}

impl StacItem {
    pub fn asset_href(&self, name: &str) -> Option<&str> {
        self.assets.get(name).map(|a| a.href.as_str())
    }
}

fn classify_raster_asset(key: &str, asset: &serde_json::Value) -> Option<AssetFormat> {
    let href = asset.get("href").and_then(|v| v.as_str()).unwrap_or("");
    if href.is_empty() {
        return None;
    }
    let path_only = href
        .split(['?', '#'])
        .next()
        .unwrap_or(href)
        .trim_end_matches('/')
        .to_ascii_lowercase();
    if let Some(ty) = asset.get("type").and_then(|v| v.as_str()) {
        let lower = ty.to_ascii_lowercase();
        if lower.contains("zarr") {
            return Some(AssetFormat::Zarr);
        }
        if lower.contains("tiff") || lower.contains("geotiff") {
            return Some(AssetFormat::Cog);
        }
        if lower.contains("json")
            || lower.contains("xml")
            || lower.contains("png")
            || lower.contains("jpeg")
            || lower.contains("text")
        {
            return None;
        }
    }
    if path_only.ends_with(".zarr") || asset.get("xarray:open_kwargs").is_some() {
        return Some(AssetFormat::Zarr);
    }
    let is_tiff = path_only.ends_with(".tif")
        || path_only.ends_with(".tiff")
        || path_only.ends_with(".cog")
        || (!key.contains("thumbnail") && !key.contains("metadata") && path_only.contains(".tif"));
    is_tiff.then_some(AssetFormat::Cog)
}

/// Split a remote URI (including GDAL `/vsicurl/`, `/vsis3/`, `/vsigs/`, `/vsiaz/`)
/// into `(origin_prefix, path_part)` with query/fragment stripped from `item_uri`.
/// Returns `None` for local filesystem paths.
fn split_remote_origin_and_path(item_uri: &str) -> Option<(&str, &str)> {
    let path_only = item_uri.split(['?', '#']).next().unwrap_or(item_uri);
    if let Some(rest) = path_only.strip_prefix("/vsicurl/") {
        let scheme_end = rest.find("://")?;
        let after_scheme = "/vsicurl/".len() + scheme_end + 3;
        let origin_end = path_only[after_scheme..]
            .find('/')
            .map(|p| after_scheme + p)
            .unwrap_or(path_only.len());
        return Some((&path_only[..origin_end], &path_only[origin_end..]));
    }
    for vsi in ["/vsis3/", "/vsigs/", "/vsiaz/"] {
        if let Some(rest) = path_only.strip_prefix(vsi) {
            let bucket_end = vsi.len() + rest.find('/').unwrap_or(rest.len());
            return Some((&path_only[..bucket_end], &path_only[bucket_end..]));
        }
    }
    if path_only.starts_with("http://")
        || path_only.starts_with("https://")
        || path_only.starts_with("s3://")
        || path_only.starts_with("gs://")
        || path_only.starts_with("az://")
        || path_only.starts_with("abfs://")
        || path_only.starts_with("abfss://")
    {
        let scheme_end = path_only.find("://")?;
        let after_scheme = scheme_end + 3;
        let origin_end = path_only[after_scheme..]
            .find('/')
            .map(|p| after_scheme + p)
            .unwrap_or(path_only.len());
        return Some((&path_only[..origin_end], &path_only[origin_end..]));
    }
    None
}

/// Normalize `.` and `..` segments in a remote URI path, clamped at the origin/bucket root,
/// while preserving any `?query` or `#fragment` suffix on `href`.
fn normalize_remote_path(base_dir: &str, href: &str) -> String {
    let (href_path, suffix) = match href.find(['?', '#']) {
        Some(idx) => (&href[..idx], &href[idx..]),
        None => (href, ""),
    };
    let mut segs: Vec<&str> = Vec::new();
    let iter = if href_path.starts_with('/') {
        itertools_none_or_chain("", href_path)
    } else {
        itertools_none_or_chain(base_dir, href_path)
    };
    for seg in iter {
        match seg {
            "" | "." => {}
            ".." => {
                segs.pop();
            }
            s => segs.push(s),
        }
    }
    if segs.is_empty() {
        format!("/{suffix}")
    } else {
        format!("/{}{suffix}", segs.join("/"))
    }
}

fn itertools_none_or_chain<'a>(a: &'a str, b: &'a str) -> impl Iterator<Item = &'a str> {
    a.split('/').chain(b.split('/'))
}

pub(crate) fn resolve_href(item_uri: &str, href: &str) -> String {
    if href.starts_with("http://")
        || href.starts_with("https://")
        || href.starts_with("s3://")
        || href.starts_with("gs://")
        || href.starts_with("az://")
        || href.starts_with("abfs://")
        || href.starts_with("abfss://")
        || href.starts_with("file://")
        || href.starts_with("/vsicurl/")
        || href.starts_with("/vsis3/")
        || href.starts_with("/vsigs/")
        || href.starts_with("/vsiaz/")
    {
        return href.to_string();
    }
    if let Some((origin, item_path)) = split_remote_origin_and_path(item_uri) {
        let base_dir = match item_path.rfind('/') {
            Some(idx) => &item_path[..=idx],
            None => "/",
        };
        let norm = normalize_remote_path(base_dir, href);
        format!("{origin}{norm}")
    } else if href.starts_with('/') {
        href.to_string()
    } else {
        let local = match cogzilla_io::strip_file_uri_prefix(item_uri) {
            Ok(Some(path)) => path,
            _ => item_uri,
        };
        let parent = Path::new(local).parent().unwrap_or_else(|| Path::new("."));
        parent
            .join(href)
            .to_string_lossy()
            .into_owned()
    }
}

fn parse_stac_rpc_scalar(
    asset_obj: Option<&serde_json::Map<String, serde_json::Value>>,
    props: Option<&serde_json::Map<String, serde_json::Value>>,
    keys: &[&str],
) -> Option<f64> {
    for map in [asset_obj, props].into_iter().flatten() {
        for &k in keys {
            if let Some(v) = map.get(k) {
                if let Some(f) = v.as_f64() {
                    return Some(f);
                }
                if let Some(s) = v.as_str()
                    && let Ok(f) = s.trim().parse::<f64>()
                {
                    return Some(f);
                }
            }
        }
    }
    None
}

fn parse_stac_rpc_coeffs20(
    asset_obj: Option<&serde_json::Map<String, serde_json::Value>>,
    props: Option<&serde_json::Map<String, serde_json::Value>>,
    keys: &[&str],
) -> Option<[f64; 20]> {
    for map in [asset_obj, props].into_iter().flatten() {
        for &k in keys {
            if let Some(v) = map.get(k) {
                if let Some(arr) = v.as_array()
                    && arr.len() == 20
                {
                    let mut out = [0.0f64; 20];
                    let mut ok = true;
                    for (dst, elem) in out.iter_mut().zip(arr) {
                        if let Some(f) = elem.as_f64().filter(|x| x.is_finite()) {
                            *dst = f;
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if ok {
                        return Some(out);
                    }
                } else if let Some(s) = v.as_str() {
                    let vals: Vec<f64> = s
                        .split(|c: char| c.is_ascii_whitespace() || c == ',')
                        .filter(|t| !t.is_empty())
                        .filter_map(|t| t.parse::<f64>().ok().filter(|x| x.is_finite()))
                        .collect();
                    if vals.len() == 20 {
                        let mut out = [0.0f64; 20];
                        out.copy_from_slice(&vals);
                        return Some(out);
                    }
                }
            }
        }
    }
    None
}

fn parse_stac_rpc_from_maps(
    asset_obj: Option<&serde_json::Map<String, serde_json::Value>>,
    props: Option<&serde_json::Map<String, serde_json::Value>>,
) -> Option<cogzilla_tiff::RpcCoeffs> {
    let line_off = parse_stac_rpc_scalar(asset_obj, props, &["rpc:line_off", "line_off"])?;
    let samp_off = parse_stac_rpc_scalar(asset_obj, props, &["rpc:samp_off", "samp_off"])?;
    let lat_off = parse_stac_rpc_scalar(asset_obj, props, &["rpc:lat_off", "lat_off"])?;
    let long_off = parse_stac_rpc_scalar(
        asset_obj,
        props,
        &["rpc:long_off", "rpc:lon_off", "long_off", "lon_off"],
    )?;
    let height_off = parse_stac_rpc_scalar(asset_obj, props, &["rpc:height_off", "height_off"])?;

    let line_scale =
        parse_stac_rpc_scalar(asset_obj, props, &["rpc:line_scale", "line_scale"])?;
    let samp_scale =
        parse_stac_rpc_scalar(asset_obj, props, &["rpc:samp_scale", "samp_scale"])?;
    let lat_scale = parse_stac_rpc_scalar(asset_obj, props, &["rpc:lat_scale", "lat_scale"])?;
    let long_scale = parse_stac_rpc_scalar(
        asset_obj,
        props,
        &["rpc:long_scale", "rpc:lon_scale", "long_scale", "lon_scale"],
    )?;
    let height_scale =
        parse_stac_rpc_scalar(asset_obj, props, &["rpc:height_scale", "height_scale"])?;

    let line_num_coeff = parse_stac_rpc_coeffs20(
        asset_obj,
        props,
        &["rpc:line_num_coeff", "line_num_coeff"],
    )?;
    let line_den_coeff = parse_stac_rpc_coeffs20(
        asset_obj,
        props,
        &["rpc:line_den_coeff", "line_den_coeff"],
    )?;
    let samp_num_coeff = parse_stac_rpc_coeffs20(
        asset_obj,
        props,
        &["rpc:samp_num_coeff", "samp_num_coeff"],
    )?;
    let samp_den_coeff = parse_stac_rpc_coeffs20(
        asset_obj,
        props,
        &["rpc:samp_den_coeff", "samp_den_coeff"],
    )?;

    let err_bias = parse_stac_rpc_scalar(asset_obj, props, &["rpc:err_bias", "err_bias"])
        .unwrap_or(0.0);
    let err_rand = parse_stac_rpc_scalar(asset_obj, props, &["rpc:err_rand", "err_rand"])
        .unwrap_or(0.0);
    let pixel_is_area = ["rpc:pixel_is_area", "pixel_is_area"]
        .iter()
        .find_map(|k| {
            asset_obj
                .and_then(|m| m.get(*k))
                .or_else(|| props.and_then(|m| m.get(*k)))
        })
        .and_then(|v| {
            v.as_bool().or_else(|| {
                v.as_str()
                    .map(cogzilla_tiff::rpc::parse_bool_flag)
            })
        })
        .unwrap_or(false);

    let rpc = cogzilla_tiff::RpcCoeffs {
        err_bias,
        err_rand,
        line_off,
        samp_off,
        lat_off,
        long_off,
        height_off,
        line_scale,
        samp_scale,
        lat_scale,
        long_scale,
        height_scale,
        line_num_coeff,
        line_den_coeff,
        samp_num_coeff,
        samp_den_coeff,
        pixel_is_area,
    };
    rpc.is_valid().then_some(rpc)
}

/// Build the item from its parsed JSON. Relative asset hrefs are resolved against `item_uri`.
pub fn stac_item_from_json(val: &serde_json::Value, item_uri: &str) -> StacItem {
    let id = val
        .get("id")
        .and_then(|v| v.as_str())
        .unwrap_or("stac-item")
        .to_string();
    let bbox = val.get("bbox").and_then(|v| v.as_array()).and_then(|a| {
        // Four numbers, or six with heights: west, south, low, east, north, high.
        let (east, north) = match a.len() {
            4 => (2, 3),
            6 => (3, 4),
            _ => return None,
        };
        let coords = [a[0].as_f64()?, a[1].as_f64()?, a[east].as_f64()?, a[north].as_f64()?];
        coords.iter().all(|x| x.is_finite()).then_some(coords)
    });
    let geometry = val.get("geometry").cloned();
    let props_obj = val.get("properties").and_then(|v| v.as_object());
    let item_rpc = parse_stac_rpc_from_maps(None, props_obj);
    let mut rpc_sidecar_href: Option<String> = None;

    let mut assets = BTreeMap::new();
    if let Some(obj) = val.get("assets").and_then(|v| v.as_object()) {
        for (k, a) in obj {
            let asset_href_raw = a.get("href").and_then(|v| v.as_str()).unwrap_or("");
            let roles: Vec<String> = a
                .get("roles")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|r| r.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default();
            if rpc_sidecar_href.is_none() && !asset_href_raw.is_empty() {
                let path_lower = asset_href_raw
                    .split(['?', '#'])
                    .next()
                    .unwrap_or(asset_href_raw)
                    .to_ascii_lowercase();
                if path_lower.ends_with(".rpb")
                    || k.eq_ignore_ascii_case("rpc")
                    || k.eq_ignore_ascii_case("rpb")
                    || roles.iter().any(|r| r.eq_ignore_ascii_case("rpc"))
                {
                    rpc_sidecar_href = Some(resolve_href(item_uri, asset_href_raw));
                }
            }
            if let Some(format) = classify_raster_asset(k, a)
                && let Some(href) = a.get("href").and_then(|v| v.as_str())
            {
                let media_type = a.get("type").and_then(|v| v.as_str()).map(str::to_string);
                let open_kwargs = a.get("xarray:open_kwargs").cloned();
                let asset_cube_vars = extract_cube_data_vars(a.get("cube:variables"));
                let asset_rpc = if a.as_object().is_some_and(|m| m.keys().any(|key| key.starts_with("rpc:"))) {
                    parse_stac_rpc_from_maps(a.as_object(), props_obj)
                } else {
                    None
                };
                assets.insert(
                    k.clone(),
                    StacAssetMeta {
                        href: resolve_href(item_uri, href),
                        media_type,
                        roles,
                        format,
                        open_kwargs,
                        cube_data_variables: asset_cube_vars,
                        rpc: asset_rpc,
                    },
                );
            }
        }
    }
    if rpc_sidecar_href.is_none()
        && let Some(links) = val.get("links").and_then(|v| v.as_array())
    {
        for link in links {
            let rel = link.get("rel").and_then(|v| v.as_str()).unwrap_or("");
            let href = link.get("href").and_then(|v| v.as_str()).unwrap_or("");
            if href.is_empty() {
                continue;
            }
            let path_lower = href
                .split(['?', '#'])
                .next()
                .unwrap_or(href)
                .to_ascii_lowercase();
            if rel.eq_ignore_ascii_case("rpc") || path_lower.ends_with(".rpb") {
                rpc_sidecar_href = Some(resolve_href(item_uri, href));
                break;
            }
        }
    }

    let cube_data_variables = extract_cube_data_vars(
        val.get("cube:variables")
            .or_else(|| val.get("properties").and_then(|p| p.get("cube:variables"))),
    );

    // The item's named renderings, at its root or among its properties.
    let mut renders = BTreeMap::new();
    let renders_obj = val
        .get("renders")
        .or_else(|| val.get("properties").and_then(|p| p.get("renders")))
        .and_then(|v| v.as_object());
    if let Some(robj) = renders_obj {
        for (k, v) in robj {
            renders.insert(k.clone(), v.clone());
        }
    }
    StacItem {
        id,
        bbox,
        geometry,
        assets,
        cube_data_variables,
        renders,
        item_rpc,
        rpc_sidecar_href,
    }
}

/// Where a `/stac`-style request gets its item: the `url` parameter, or an item the caller
/// already holds (one read from pgSTAC).
#[derive(Clone)]
pub enum StacSource {
    Url(Option<String>),
    Item(Arc<StacItem>),
}

impl StacSource {
    pub async fn load(self, engine: &TileEngine) -> Result<Arc<StacItem>, EngineError> {
        match self {
            StacSource::Item(item) => Ok(item),
            StacSource::Url(url) => {
                let u = url.ok_or_else(|| EngineError::BadRequest("missing ?url=".into()))?;
                load_stac_item(&engine.stac_cache, &engine.store, &u).await
            }
        }
    }
}

/// Maximum STAC Item JSON size (16 MiB) to prevent OOM on hostile/oversized metadata URLs.
pub const MAX_STAC_JSON_BYTES: usize = 16 * 1024 * 1024;

/// Load (or fetch from lock-free cache) a STAC Item JSON from local disk, HTTP(S), S3, GCS, or Azure.
pub async fn load_stac_item(
    cache: &DashMap<String, Arc<StacItem>, ahash::RandomState>,
    store: &cogzilla_io::CogStore,
    uri: &str,
) -> Result<Arc<StacItem>, EngineError> {
    cogzilla_io::check_uri_allowed(uri)?;
    if let Some(hit) = cache.get(uri) {
        return Ok(hit.clone());
    }

    let raw_bytes = store.fetch_uri_bytes(uri, MAX_STAC_JSON_BYTES).await?;

    let val: serde_json::Value = serde_json::from_slice(&raw_bytes)
        .map_err(|e| EngineError::BadRequest(format!("invalid STAC JSON: {e}")))?;

    let item = Arc::new(stac_item_from_json(&val, uri));
    if cache.len() >= 1024 {
        cache.clear();
    }
    cache.insert(uri.to_string(), item.clone());
    Ok(item)
}

/// Resolve requested STAC asset names (expanding `:all:`, extracting asset names referenced in
/// `?expression=`, or defaulting to up to 3 raster assets) without opening COGs.
pub fn select_stac_asset_names(
    item: &StacItem,
    requested_assets: &[String],
    expr_raw: Option<&str>,
) -> Result<Vec<String>, EngineError> {
    let mut names: Vec<String> = if requested_assets.iter().any(|a| a == ":all:") {
        item.assets.keys().take(16).cloned().collect()
    } else {
        requested_assets.to_vec()
    };

    // If no explicit `?assets=` given, extract exact identifier tokens referenced in `?expression=`
    // using longest-prefix matching against known asset names (supporting both unspaced
    // subtraction like `nir-red` and hyphenated asset names like `SR-B5-SR-B4`), otherwise
    // default to all raster assets (up to 3).
    if names.is_empty() {
        if let Some(expr) = expr_raw {
            let mut known: Vec<&str> = item.assets.keys().map(|s| s.as_str()).collect();
            known.sort_by_key(|s| std::cmp::Reverse(s.len()));
            let mut seen = std::collections::HashSet::new();
            let bytes = expr.as_bytes();
            let mut i = 0usize;
            while i < bytes.len() {
                let prev_is_ident =
                    i > 0 && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
                if !prev_is_ident && (bytes[i].is_ascii_alphabetic() || bytes[i] == b'_') {
                    let rest = &expr[i..];
                    if let Some(&matched) = known.iter().find(|&&name| {
                        if !rest.starts_with(name) {
                            return false;
                        }
                        let after = i + name.len();
                        if !bytes
                            .get(after)
                            .is_some_and(|&c| c.is_ascii_alphanumeric() || c == b'_')
                        {
                            return true;
                        }
                        // Also match TiTiler's default `{asset}_b{k}` band syntax (e.g. `nir_b1`).
                        if bytes.get(after) == Some(&b'_') && bytes.get(after + 1) == Some(&b'b') {
                            let mut j = after + 2;
                            while j < bytes.len() && bytes[j].is_ascii_digit() {
                                j += 1;
                            }
                            if j > after + 2
                                && !bytes
                                    .get(j)
                                    .is_some_and(|&c| c.is_ascii_alphanumeric() || c == b'_')
                            {
                                return true;
                            }
                        }
                        false
                    }) {
                        if seen.insert(matched) {
                            names.push(matched.to_string());
                        }
                        i += matched.len();
                        if bytes.get(i) == Some(&b'_') && bytes.get(i + 1) == Some(&b'b') {
                            let mut j = i + 2;
                            while j < bytes.len() && bytes[j].is_ascii_digit() {
                                j += 1;
                            }
                            if j > i + 2
                                && !bytes
                                    .get(j)
                                    .is_some_and(|&c| c.is_ascii_alphanumeric() || c == b'_')
                            {
                                i = j;
                            }
                        }
                        continue;
                    }
                }
                i += 1;
            }
        }
        if names.is_empty() {
            return Err(EngineError::BadRequest(
                "missing ?assets= (or asset names in ?expression=)".into(),
            ));
        }
    }
    if names.is_empty() {
        return Err(EngineError::BadRequest(
            "STAC item has no raster COG assets".into(),
        ));
    }
    if names.len() > 16 {
        return Err(EngineError::BadRequest(format!(
            "too many STAC assets ({}; max 16)",
            names.len()
        )));
    }
    Ok(names)
}

/// Per-slot Zarr selection modifiers extracted from `assets=name|variable=...|group=...|sel=...`.
#[derive(Clone, Default)]
pub(crate) struct StacZarrSlotOpts {
    pub(crate) variable: Option<String>,
    pub(crate) group: Option<String>,
    pub(crate) sel: Vec<String>,
    pub(crate) bidx_0based: Option<u64>,
}

/// Resolve requested STAC asset names and open all referenced COG and Zarr assets concurrently (#715).
///
/// Returns `ResolvedAssets::AllCog` when every asset is a GeoTIFF/COG so the existing zero-overhead
/// COG fast path runs undisturbed, or `ResolvedAssets::Mixed` whenever any Zarr asset participates.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn resolve_stac_assets_poly(
    engine: &TileEngine,
    item: &StacItem,
    requested_assets: &[String],
    slot_zarr_opts: &[StacZarrSlotOpts],
    top_variable: Option<&str>,
    top_group: Option<&str>,
    top_sel: &[String],
    decode_times: bool,
    expr_raw: Option<&str>,
    nodata: Option<f32>,
    require_pinned: bool,
) -> Result<(Vec<String>, ResolvedAssets, Option<String>), EngineError> {
    let names = select_stac_asset_names(item, requested_assets, expr_raw)?;

    let mut metas = Vec::with_capacity(names.len());
    for name in &names {
        let meta = item.assets.get(name).ok_or_else(|| {
            EngineError::NotFound(format!(
                "STAC asset '{name}' not found (available: {:?})",
                item.assets.keys().collect::<Vec<_>>()
            ))
        })?;
        metas.push(meta.clone());
    }

    let cube_hint: Option<Vec<String>> = if item.cube_data_variables.is_empty() {
        None
    } else {
        Some(item.cube_data_variables.clone())
    };

    let mut js = tokio::task::JoinSet::new();
    for (idx, meta) in metas.into_iter().enumerate() {
        let store = engine.store.clone();
        let slot_opt = slot_zarr_opts.get(idx).cloned().unwrap_or_default();
        let top_var_s = top_variable.map(str::to_string);
        let top_grp_s = top_group.map(str::to_string);
        let top_sel_v = top_sel.to_vec();
        let cube_hint_c = cube_hint.clone();
        let item_rpc = item.item_rpc.clone();
        let sidecar_href = item.rpc_sidecar_href.clone();
        js.spawn(async move {
            match meta.format {
                AssetFormat::Cog => {
                    let mut cog = store
                        .open_uri(&meta.href)
                        .await
                        .map_err(|e| crate::engine::asset_fetch_error(&meta.href, e))?;
                    if cog.index.rpc.is_none() {
                        if let Some(rpc) = meta.rpc.clone().or(item_rpc) {
                            cog = store.with_rpc(&cog, rpc);
                        } else if let Some(ref rpb_href) = sidecar_href
                            && let Ok(bytes) = store.fetch_uri_bytes(rpb_href, 256 * 1024).await
                            && let Some(rpc) = cogzilla_tiff::RpcCoeffs::from_rpb(&String::from_utf8_lossy(&bytes))
                        {
                            cog = store.with_rpc(&cog, rpc);
                        }
                    }
                    Ok::<_, EngineError>((idx, StacRasterAsset::Cog(store.with_nodata(&cog, nodata))))
                }
                AssetFormat::Zarr => {
                    let kw_var = meta
                        .open_kwargs
                        .as_ref()
                        .and_then(|kw| kw.get("variable"))
                        .and_then(|v| v.as_str())
                        .map(str::to_string);
                    let kw_grp = meta
                        .open_kwargs
                        .as_ref()
                        .and_then(|kw| kw.get("group"))
                        .and_then(|v| v.as_str())
                        .map(str::to_string);
                    let var_hint = slot_opt.variable.or(kw_var).or(top_var_s);
                    let grp_hint = slot_opt.group.or(kw_grp).or(top_grp_s);
                    let sel = if slot_opt.sel.is_empty() {
                        top_sel_v
                    } else {
                        slot_opt.sel
                    };
                    let effective_cube_hint: Option<&[String]> = if !meta.cube_data_variables.is_empty() {
                        Some(meta.cube_data_variables.as_slice())
                    } else {
                        cube_hint_c.as_deref()
                    };
                    let zarr = crate::http::zarr::open_zarr_asset(
                        &store,
                        &meta.href,
                        var_hint.as_deref(),
                        grp_hint.as_deref(),
                        &sel,
                        slot_opt.bidx_0based,
                        decode_times,
                        effective_cube_hint,
                        require_pinned,
                    )
                    .await?;
                    Ok::<_, EngineError>((idx, StacRasterAsset::Zarr(zarr)))
                }
            }
        });
    }

    let mut opened: Vec<Option<StacRasterAsset>> = vec![None; names.len()];
    while let Some(res) = js.join_next().await {
        let (idx, asset) = res.map_err(|e| EngineError::BadRequest(format!("join error: {e}")))??;
        opened[idx] = Some(asset);
    }
    let resolved_vec: Vec<StacRasterAsset> = opened.into_iter().map(|o| o.unwrap()).collect();

    let all_cog = resolved_vec.iter().all(|a| matches!(a, StacRasterAsset::Cog(_)));
    let resolved = if all_cog {
        ResolvedAssets::AllCog(
            resolved_vec
                .into_iter()
                .map(|a| match a {
                    StacRasterAsset::Cog(c) => c,
                    StacRasterAsset::Zarr(_) => unreachable!(),
                })
                .collect(),
        )
    } else {
        ResolvedAssets::Mixed(resolved_vec)
    };

    let rewritten_expr = expr_raw
        .map(|expr| rewrite_stac_expr(expr, &names))
        .transpose()?;

    Ok((names, resolved, rewritten_expr))
}

/// Resolve requested STAC asset names (or extract them from a STAC `?expression=`) and open all
/// referenced COGs concurrently via `CogStore`; `nodata` (`?nodata=`) replaces each asset's own
/// nodata, as GDAL's override does. Also rewrites asset-name identifiers in `expr_raw` (e.g. `(red-green)/(red+green)` -> `(b1-b2)/(b1+b2)`).
pub async fn resolve_stac_assets(
    engine: &TileEngine,
    item: &StacItem,
    requested_assets: &[String],
    expr_raw: Option<&str>,
    nodata: Option<f32>,
) -> Result<(Vec<String>, Vec<Arc<OpenedCog>>, Option<String>), EngineError> {
    let (names, resolved, rewritten_expr) = resolve_stac_assets_poly(
        engine,
        item,
        requested_assets,
        &[],
        None,
        None,
        &[],
        true,
        expr_raw,
        nodata,
        false,
    )
    .await?;
    match resolved {
        ResolvedAssets::AllCog(cogs) => Ok((names, cogs, rewritten_expr)),
        ResolvedAssets::Mixed(_) => Err(EngineError::BadRequest(
            "this operation requires COG/GeoTIFF assets; found a Zarr asset".into(),
        )),
    }
}

/// Single-pass longest-prefix identifier-boundary replacement of STAC asset names with
/// `b1`, `b2`, ... (handles TiTiler's default `{asset}_b{i}` syntax, bare `{asset}` when
/// `asset_as_band=true`, unspaced subtraction `nir-red`, and hyphenated names `SR-B5-SR-B4`).
pub(crate) fn rewrite_stac_expr(expr: &str, names: &[String]) -> Result<String, EngineError> {
    let single_asset = names.len() == 1;
    rewrite_stac_expr_to(expr, names, |asset_1based, name, band_k| match band_k {
        None => Ok(asset_1based),
        Some(k) if single_asset => Ok(k),
        Some(1) => Ok(asset_1based),
        Some(k) => Err(EngineError::BadRequest(format!(
            "multi-asset STAC expression '{name}_b{k}' with band != 1 is not supported; use band 1 ({name}_b1) or a single multi-band asset"
        ))),
    })
}

/// [`rewrite_stac_expr`] with the band each name stands for given by `target`: from the
/// asset's place among `names` (from one), its name, and the `k` of `{asset}_b{k}` (`None`
/// for the bare name). Every other token, `bN` among them, is left as it is.
pub(crate) fn rewrite_stac_expr_to(
    expr: &str,
    names: &[String],
    target: impl Fn(usize, &str, Option<usize>) -> Result<usize, EngineError>,
) -> Result<String, EngineError> {
    rewrite_stac_expr_with(expr, names, target, |_| Ok(None))
}

/// [`rewrite_stac_expr_to`], with each `bN` that is not an asset's name given by `positional`
/// in the same pass (`None` leaves it as it is): names are matched first, longest first, so
/// a band token inside a name (`SR-B5`) or a name like a band (`b2`) is read as the name.
pub(crate) fn rewrite_stac_expr_with(
    expr: &str,
    names: &[String],
    target: impl Fn(usize, &str, Option<usize>) -> Result<usize, EngineError>,
    mut positional: impl FnMut(usize) -> Result<Option<usize>, EngineError>,
) -> Result<String, EngineError> {
    let mut ordered: Vec<(usize, &str)> = names
        .iter()
        .enumerate()
        .map(|(idx, n)| (idx + 1, n.as_str()))
        .collect();
    ordered.sort_by_key(|&(_, s)| std::cmp::Reverse(s.len()));

    let bytes = expr.as_bytes();
    let mut out = String::with_capacity(expr.len());
    let mut i = 0;
    while i < bytes.len() {
        let prev_is_ident =
            i > 0 && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
        if !prev_is_ident && (bytes[i].is_ascii_alphabetic() || bytes[i] == b'_') {
            let rest = &expr[i..];
            // 1. Bare `{asset}` first (longest-first, matching `select_stac_asset_names`), so an
            //    asset literally named `red_b1` beats prefix `red` + `_b1`.
            if let Some(&(band_1based, matched)) = ordered.iter().find(|&&(_, name)| {
                rest.starts_with(name)
                    && !bytes
                        .get(i + name.len())
                        .is_some_and(|&c| c.is_ascii_alphanumeric() || c == b'_')
            }) {
                out.push('b');
                out.push_str(&target(band_1based, matched, None)?.to_string());
                i += matched.len();
                continue;
            }

            // 2. TiTiler default `{asset}_b{k}` (e.g. `nir_b1`, `visual_b3`).
            let mut matched_band_suffix: Option<(usize, usize)> = None;
            for &(asset_1based, name) in &ordered {
                if !rest.starts_with(name) {
                    continue;
                }
                let after = i + name.len();
                if bytes.get(after) == Some(&b'_') && bytes.get(after + 1) == Some(&b'b') {
                    let mut j = after + 2;
                    while j < bytes.len() && bytes[j].is_ascii_digit() {
                        j += 1;
                    }
                    if j > after + 2
                        && !bytes
                            .get(j)
                            .is_some_and(|&c| c.is_ascii_alphanumeric() || c == b'_')
                        && let Ok(band_k) = expr[after + 2..j].parse::<usize>() {
                            let target_band = target(asset_1based, name, Some(band_k))?;
                            matched_band_suffix = Some((target_band, j - i));
                            break;
                        }
                }
            }
            if let Some((target_band, consumed)) = matched_band_suffix {
                out.push('b');
                out.push_str(&target_band.to_string());
                i += consumed;
                continue;
            }

            // 3. Any other identifier is passed over whole; a `bN` is given by `positional`.
            let mut j = i + 1;
            while j < bytes.len() && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_') {
                j += 1;
            }
            let ident = &expr[i..j];
            let band = ident
                .strip_prefix(['b', 'B'])
                .filter(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
                .and_then(|n| n.parse::<usize>().ok());
            match band.map(&mut positional).transpose()?.flatten() {
                Some(to) => {
                    out.push('b');
                    out.push_str(&to.to_string());
                }
                None => out.push_str(ident),
            }
            i = j;
            continue;
        }
        let ch = expr[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    Ok(out)
}

// ============================================================================
// /colorMaps & /colorMaps/{colorMapId}
// ============================================================================

pub const AVAILABLE_COLORMAPS: &[&str] = &[
    "gray",
    "viridis",
    "magma",
    "plasma",
    "inferno",
    "turbo",
    "terrain",
    "coolwarm",
    "rdylgn",
    "ndvi",
];

pub fn list_colormaps_json(host: &str) -> serde_json::Value {
    let origin = if host.starts_with("http://") || host.starts_with("https://") {
        host.to_string()
    } else {
        format!("http://{host}")
    };
    let items: Vec<serde_json::Value> = cogzilla_kernel::colormap_catalog::COLORMAP_CATALOG_NAMES
        .iter()
        .map(|id| {
            serde_json::json!({
                "id": id,
                "links": [{
                    "href": format!("{origin}/colorMaps/{id}"),
                    "rel": "item",
                    "type": "application/json",
                    "title": format!("Definition of {id} ColorMap")
                }]
            })
        })
        .collect();
    serde_json::json!({ "colormaps": items })
}

pub fn get_colormap_json(id: &str) -> Result<serde_json::Value, EngineError> {
    let cm = ColormapName::from_str_opt(id)
        .ok_or_else(|| EngineError::NotFound(format!("unknown colormap '{id}'")))?;
    let lut = cm.lut();
    let mut map = serde_json::Map::with_capacity(256);
    for i in 0..256 {
        let [r, g, b, a] = lut.rgba_u32[i].to_le_bytes();
        map.insert(i.to_string(), serde_json::json!([r, g, b, a]));
    }
    Ok(serde_json::Value::Object(map))
}

pub fn get_colormap_png(
    id: &str,
    vertical: bool,
    width: Option<u32>,
    height: Option<u32>,
) -> Result<Bytes, EngineError> {
    let cm = ColormapName::from_str_opt(id)
        .ok_or_else(|| EngineError::NotFound(format!("unknown colormap '{id}'")))?;
    let lut = cm.lut();
    let (def_w, def_h) = if vertical { (20u32, 256u32) } else { (256u32, 20u32) };
    let w = width.unwrap_or(def_w).clamp(1, 4096) as usize;
    let h = height.unwrap_or(def_h).clamp(1, 4096) as usize;
    let stride = 1 + w * 3;
    let mut filtered = vec![0u8; h * stride];
    let mut row = vec![0u8; w * 3];
    if vertical {
        let denom = (h.saturating_sub(1)).max(1);
        for y in 0..h {
            let idx = ((y * 255 + denom / 2) / denom).min(255);
            let c = lut.rgb[idx];
            for x in 0..w {
                row[x * 3] = c[0];
                row[x * 3 + 1] = c[1];
                row[x * 3 + 2] = c[2];
            }
            filter_sub_rgb_row(&row, &mut filtered[y * stride..(y + 1) * stride]);
        }
    } else {
        let denom = (w.saturating_sub(1)).max(1);
        for x in 0..w {
            let idx = ((x * 255 + denom / 2) / denom).min(255);
            let c = lut.rgb[idx];
            row[x * 3] = c[0];
            row[x * 3 + 1] = c[1];
            row[x * 3 + 2] = c[2];
        }
        for y in 0..h {
            filter_sub_rgb_row(&row, &mut filtered[y * stride..(y + 1) * stride]);
        }
    }
    Ok(encode_filtered_png(w as u32, h as u32, 2, &filtered))
}

/// Render a colormap colorbar in PNG, JPEG, or WebP with optional custom width/height.
pub fn get_colormap_image(
    id: &str,
    format: cogzilla_kernel::OutputFormat,
    vertical: bool,
    width: Option<u32>,
    height: Option<u32>,
) -> Result<Bytes, EngineError> {
    if matches!(format, cogzilla_kernel::OutputFormat::Png) {
        return get_colormap_png(id, vertical, width, height);
    }
    let cm = ColormapName::from_str_opt(id)
        .ok_or_else(|| EngineError::NotFound(format!("unknown colormap '{id}'")))?;
    let lut = cm.lut();
    let (def_w, def_h) = if vertical { (20u32, 256u32) } else { (256u32, 20u32) };
    let w = width.unwrap_or(def_w).clamp(1, 4096) as usize;
    let h = height.unwrap_or(def_h).clamp(1, 4096) as usize;
    let denom = if vertical {
        (h.saturating_sub(1)).max(1)
    } else {
        (w.saturating_sub(1)).max(1)
    };
    if matches!(format, cogzilla_kernel::OutputFormat::Npy) {
        let mut dict = format!(
            "{{'descr': '|u1', 'fortran_order': False, 'shape': (4, {h}, {w}), }}"
        );
        while (10 + dict.len() + 1) % 64 != 0 {
            dict.push(' ');
        }
        dict.push('\n');
        let hlen = dict.len() as u16;
        let pixels = w * h;
        let mut out = Vec::with_capacity(10 + dict.len() + 4 * pixels);
        out.extend_from_slice(b"\x93NUMPY\x01\x00");
        out.extend_from_slice(&hlen.to_le_bytes());
        out.extend_from_slice(dict.as_bytes());
        for ch in 0..4usize {
            for y in 0..h {
                for x in 0..w {
                    let pos = if vertical { y } else { x };
                    let idx = ((pos * 255 + denom / 2) / denom).min(255);
                    out.push(lut.rgba_u32[idx].to_le_bytes()[ch]);
                }
            }
        }
        return Ok(Bytes::from(out));
    }
    let mut rgba = vec![0u8; w * h * 4];
    for y in 0..h {
        let row_off = y * w * 4;
        for x in 0..w {
            let pos = if vertical { y } else { x };
            let idx = ((pos * 255 + denom / 2) / denom).min(255);
            let [r, g, b, a] = lut.rgba_u32[idx].to_le_bytes();
            let o = row_off + x * 4;
            rgba[o] = r;
            rgba[o + 1] = g;
            rgba[o + 2] = b;
            rgba[o + 3] = a;
        }
    }
    Ok(crate::stats::encode_rgba_output(w, h, &rgba, format, false))
}

// ============================================================================
// /tileMatrixSets & /tileMatrixSets/{tileMatrixSetId}
// ============================================================================

pub fn list_tms_json(host: &str) -> serde_json::Value {
    crate::tms::list_all_tms_json(host)
}

pub fn get_tms_json(id: &str) -> Result<serde_json::Value, EngineError> {
    crate::tms::get_tms_def_json(id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stac_expr_rewriter_is_single_pass_and_respects_boundaries() {
        // Overlapping asset names (`b2`, `b1`) must NOT double-replace and collapse!
        let names = vec!["b2".to_string(), "b1".to_string()];
        assert_eq!(
            rewrite_stac_expr("(b2-b1)/(b2+b1)", &names).unwrap(),
            "(b1-b2)/(b1+b2)"
        );

        // Short asset names (`r`, `g`, `b`) must NOT clobber function names (`abs`, `sqrt`)
        let rgb = vec!["r".to_string(), "g".to_string(), "b".to_string()];
        assert_eq!(
            rewrite_stac_expr("sqrt(abs(r - b)) + g", &rgb).unwrap(),
            "sqrt(abs(b1 - b3)) + b2"
        );

        // Unspaced subtraction with hyphenated asset names (`SR-B5-SR-B4`) must rewrite cleanly
        let hyphenated = vec!["SR-B5".to_string(), "SR-B4".to_string()];
        assert_eq!(
            rewrite_stac_expr("(SR-B5-SR-B4)/(SR-B5+SR-B4)", &hyphenated).unwrap(),
            "(b1-b2)/(b1+b2)"
        );

        // TiTiler default `{asset}_b{i}` syntax for both multi-asset and single multi-band assets
        let nir_red = vec!["nir".to_string(), "red".to_string()];
        assert_eq!(
            rewrite_stac_expr("(nir_b1-red_b1)/(nir_b1+red_b1)", &nir_red).unwrap(),
            "(b1-b2)/(b1+b2)"
        );
        // Multi-asset `{asset}_b{k}` with k != 1 must fail loud instead of silently mapping to band 1
        assert!(rewrite_stac_expr("(nir_b2-red_b1)/(nir_b2+red_b1)", &nir_red).is_err());
        assert!(rewrite_stac_expr("nir_b0 + red_b1", &nir_red).is_err());

        let visual = vec!["visual".to_string()];
        assert_eq!(
            rewrite_stac_expr("(visual_b3-visual_b1)/(visual_b3+visual_b1)", &visual).unwrap(),
            "(b3-b1)/(b3+b1)"
        );

        // resolve_href must ignore slashes inside signed query strings, handle /vsi* prefixes
        // without escaping to local disk, and normalize `..` segments clamped at origin/bucket root
        assert_eq!(
            resolve_href(
                "https://host.example/items/scene.json?sig=a/b/c",
                "./B10.tif"
            ),
            "https://host.example/items/B10.tif"
        );
        assert_eq!(
            resolve_href("https://host.example/stac/items/scene.json", "/data/B10.tif"),
            "https://host.example/data/B10.tif"
        );
        assert_eq!(
            resolve_href("s3://bucket/stac/items/scene.json", "../cogs/B04.tif"),
            "s3://bucket/stac/cogs/B04.tif"
        );
        assert_eq!(
            resolve_href("s3://bucket/stac/scene.json", "../../../../cogs/B04.tif"),
            "s3://bucket/cogs/B04.tif"
        );
        assert_eq!(
            resolve_href(
                "/vsicurl/https://host.example/stac/item.json?sig=a/b",
                "/etc/passwd"
            ),
            "/vsicurl/https://host.example/etc/passwd"
        );
        assert_eq!(
            resolve_href(
                "/vsicurl/https://host.example/stac/items/item.json?sig=a/b",
                "../cogs/B04.tif"
            ),
            "/vsicurl/https://host.example/stac/cogs/B04.tif"
        );
        assert_eq!(
            resolve_href("/vsis3/mybucket/stac/items/item.json", "/etc/passwd"),
            "/vsis3/mybucket/etc/passwd"
        );
        assert_eq!(
            resolve_href("/vsis3/mybucket/stac/items/item.json", "../cogs/B04.tif"),
            "/vsis3/mybucket/stac/cogs/B04.tif"
        );
        assert_eq!(
            resolve_href("file://localhost/allowed/items/item.json", "B04.tif"),
            "/allowed/items/B04.tif"
        );
        assert_eq!(
            resolve_href("file:///allowed/items/item.json", "B04.tif"),
            "/allowed/items/B04.tif"
        );
    }

    #[test]
    fn names_are_read_whole_before_the_bands_beside_them() {
        let pick = [2usize, 1];
        let remap = |expr: &str, names: &[&str]| {
            let names: Vec<String> = names.iter().map(|n| n.to_string()).collect();
            rewrite_stac_expr_with(expr, &names, |_, _, band| Ok(band.unwrap_or(pick[0])), |k| Ok(pick.get(k - 1).copied()))
                .unwrap()
        };
        // A band token inside a hyphenated name is the name's.
        assert_eq!(remap("SR-B5+b1", &["SR-B5"]), "b2+b2");
        // A name like a band, and its own band, are the name's; the `bN` beside it is positional.
        assert_eq!(remap("b2_b2+b1", &["b2"]), "b2+b2");
        assert_eq!(remap("b2+b2", &["b2"]), "b2+b2");
        // Without names every `bN` is positional, and other words are left whole.
        assert_eq!(remap("b2*where(b1>0,b1,0)", &[]), "b1*where(b2>0,b2,0)");
    }

    #[test]
    fn rewrite_stac_expr_prefers_exact_asset_name_over_shorter_band_suffix() {
        // Audit #70 #7: assets ["red", "red_b1"] with expr "red_b1-red" -> "b2-b1" (not "b1-b1")
        let names = vec!["red".to_string(), "red_b1".to_string()];
        assert_eq!(rewrite_stac_expr("red_b1-red", &names).unwrap(), "b2-b1");
        let names2 = vec!["red".to_string(), "red_b2".to_string()];
        assert_eq!(rewrite_stac_expr("red_b2-red", &names2).unwrap(), "b2-b1");
        // Single-asset band suffix still works
        let single = vec!["visual".to_string()];
        assert_eq!(rewrite_stac_expr("visual_b3-visual_b1", &single).unwrap(), "b3-b1");
    }
}
