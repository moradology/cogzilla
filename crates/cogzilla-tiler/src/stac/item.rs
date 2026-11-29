//! STAC Item parsing, asset indexing, relative HREF resolution, single-item & 2..=4-epoch
//! expression rewriting (`t1_`..`t4_`, `t{e}_b{k}`, `EpochFootprintMode::Intersection` vs `Union`),
//! and cached STAC Item loading over any [`CogBlockStore`].

use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};
use std::path::Path;
use std::sync::Arc;

use futures_util::future::try_join_all;

use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::error::TilerError;

/// Maximum STAC Item JSON size (16 MiB) to prevent OOM on hostile/oversized metadata URLs.
pub const MAX_STAC_JSON_BYTES: usize = 16 * 1024 * 1024;

/// Maximum number of temporal epochs supported in a single multi-item STAC request.
pub const MAX_STAC_EPOCHS: usize = 4;

/// Maximum combined raster band slots across all epochs in a multi-item STAC expression.
pub const MAX_STAC_EXPR_SLOTS: usize = 16;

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
                .filter(|(_, meta)| meta.get("type").and_then(|t| t.as_str()) == Some("data"))
                .map(|(k, _)| k.clone())
                .collect()
        })
        .unwrap_or_default()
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
        || path_only.starts_with("mem://")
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

fn normalize_remote_path(base_dir: &str, href: &str) -> String {
    let (href_path, suffix) = match href.find(['?', '#']) {
        Some(idx) => (&href[..idx], &href[idx..]),
        None => (href, ""),
    };
    let mut segs: Vec<&str> = Vec::new();
    let iter = if href_path.starts_with('/') {
        "".split('/').chain(href_path.split('/'))
    } else {
        base_dir.split('/').chain(href_path.split('/'))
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

/// Resolve a relative asset HREF against a STAC Item URI (supporting local paths, `file://`,
/// `http(s)://`, `s3://`, `gs://`, `az://`, `abfs(s)://`, `mem://`, and GDAL `/vsi*` prefixes).
pub fn resolve_href(item_uri: &str, href: &str) -> String {
    if href.starts_with("http://")
        || href.starts_with("https://")
        || href.starts_with("s3://")
        || href.starts_with("gs://")
        || href.starts_with("az://")
        || href.starts_with("abfs://")
        || href.starts_with("abfss://")
        || href.starts_with("mem://")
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
        parent.join(href).to_string_lossy().into_owned()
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

    let err_bias =
        parse_stac_rpc_scalar(asset_obj, props, &["rpc:err_bias", "err_bias"]).unwrap_or(0.0);
    let err_rand =
        parse_stac_rpc_scalar(asset_obj, props, &["rpc:err_rand", "err_rand"]).unwrap_or(0.0);
    let pixel_is_area = ["rpc:pixel_is_area", "pixel_is_area"]
        .iter()
        .find_map(|k| {
            asset_obj
                .and_then(|m| m.get(*k))
                .or_else(|| props.and_then(|m| m.get(*k)))
        })
        .and_then(|v| {
            v.as_bool()
                .or_else(|| v.as_str().map(cogzilla_tiff::rpc::parse_bool_flag))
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

/// Parse a [`StacItem`] from a JSON value, resolving relative asset HREFs against `item_uri`.
pub fn stac_item_from_json(val: &serde_json::Value, item_uri: &str) -> StacItem {
    let id = val
        .get("id")
        .and_then(|v| v.as_str())
        .unwrap_or("stac-item")
        .to_string();
    let bbox = val.get("bbox").and_then(|v| v.as_array()).and_then(|a| {
        let (east, north) = match a.len() {
            4 => (2, 3),
            6 => (3, 4),
            _ => return None,
        };
        let coords = [
            a[0].as_f64()?,
            a[1].as_f64()?,
            a[east].as_f64()?,
            a[north].as_f64()?,
        ];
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
                let asset_rpc = if a
                    .as_object()
                    .is_some_and(|m| m.keys().any(|key| key.starts_with("rpc:")))
                {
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

/// Load (or hit the [`TilerContext::catalog_caches`] STAC cache for) a STAC Item JSON via `ByteStore::get_bytes_capped`.
pub async fn load_stac_item<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    uri: &str,
) -> Result<Arc<StacItem>, TilerError> {
    cogzilla_io::check_uri_allowed(uri)?;
    if let Some(hit) = ctx.catalog_caches.stac_cache.get_cloned(uri) {
        return Ok(hit);
    }
    let raw_bytes = ctx
        .store
        .get_bytes_capped(uri, MAX_STAC_JSON_BYTES)
        .await?;
    let val: serde_json::Value = serde_json::from_slice(&raw_bytes)
        .map_err(|e| TilerError::BadRequest(format!("invalid STAC JSON: {e}")))?;
    let item = Arc::new(stac_item_from_json(&val, uri));
    if ctx.catalog_caches.stac_cache.len() >= 1024 {
        ctx.catalog_caches.stac_cache.clear();
    }
    ctx.catalog_caches
        .stac_cache
        .insert(uri.to_string(), Arc::clone(&item));
    Ok(item)
}

/// Concurrently load `1..=4` STAC items in deterministic epoch order (`t1..=tN`).
pub async fn load_stac_epochs<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    urls: &[String],
) -> Result<Vec<Arc<StacItem>>, TilerError> {
    if urls.is_empty() {
        return Err(TilerError::BadRequest("missing STAC item URLs".into()));
    }
    if urls.len() > MAX_STAC_EPOCHS {
        return Err(TilerError::BadRequest(format!(
            "too many STAC ?url= items ({}; max {MAX_STAC_EPOCHS})",
            urls.len()
        )));
    }
    if urls.len() == 1 {
        return Ok(vec![load_stac_item(ctx, &urls[0]).await?]);
    }
    let futs = urls.iter().map(|u| load_stac_item(ctx, u));
    try_join_all(futs).await
}

/// Resolve requested STAC asset names (expanding `:all:` or extracting asset names referenced in
/// `expr_raw`) without opening COGs.
pub fn select_stac_asset_names(
    item: &StacItem,
    requested_assets: &[String],
    expr_raw: Option<&str>,
) -> Result<Vec<String>, TilerError> {
    let mut names: Vec<String> = if requested_assets.iter().any(|a| a == ":all:") {
        item.assets.keys().take(16).cloned().collect()
    } else {
        requested_assets.to_vec()
    };

    if names.is_empty() {
        if let Some(expr) = expr_raw {
            let mut known: Vec<&str> = item.assets.keys().map(String::as_str).collect();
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
            return Err(TilerError::BadRequest(
                "missing ?assets= (or asset names in ?expression=)".into(),
            ));
        }
    }
    if names.is_empty() {
        return Err(TilerError::BadRequest(
            "STAC item has no raster COG assets".into(),
        ));
    }
    if names.len() > 16 {
        return Err(TilerError::BadRequest(format!(
            "too many STAC assets ({}; max 16)",
            names.len()
        )));
    }
    Ok(names)
}

/// Single-pass longest-prefix identifier-boundary replacement of STAC asset names with
/// `b1`, `b2`, ...
pub fn rewrite_stac_expr(expr: &str, names: &[String]) -> Result<String, TilerError> {
    let single_asset = names.len() == 1;
    rewrite_stac_expr_to(expr, names, |asset_1based, name, band_k| match band_k {
        None => Ok(asset_1based),
        Some(k) if single_asset => Ok(k),
        Some(1) => Ok(asset_1based),
        Some(k) => Err(TilerError::BadRequest(format!(
            "multi-asset STAC expression '{name}_b{k}' with band != 1 is not supported; use band 1 ({name}_b1) or a single multi-band asset"
        ))),
    })
}

pub fn rewrite_stac_expr_to(
    expr: &str,
    names: &[String],
    target: impl Fn(usize, &str, Option<usize>) -> Result<usize, TilerError>,
) -> Result<String, TilerError> {
    rewrite_stac_expr_with(expr, names, target, |_| Ok(None))
}

pub fn rewrite_stac_expr_with(
    expr: &str,
    names: &[String],
    target: impl Fn(usize, &str, Option<usize>) -> Result<usize, TilerError>,
    mut positional: impl FnMut(usize) -> Result<Option<usize>, TilerError>,
) -> Result<String, TilerError> {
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
                        && let Ok(band_k) = expr[after + 2..j].parse::<usize>()
                    {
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

/// Spatial footprint rule across multiple temporal epochs or mosaic windows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EpochFootprintMode {
    /// Standard change algebra (`t2_b1 - t1_b1`): require all referenced epochs to intersect.
    Intersection,
    /// `where(...)` (`Op::Where`) expression: evaluate over the union of referenced epochs.
    Union,
}

/// Per-slot Zarr selection modifiers.
#[derive(Debug, Clone, Default)]
pub struct StacZarrSlotOpts {
    pub variable: Option<String>,
    pub group: Option<String>,
    pub sel: Vec<String>,
    pub bidx_0based: Option<u64>,
}

/// Declarative per-asset selection entry (library counterpart to HTTP `AssetEntry`).
#[derive(Debug, Clone, Default)]
pub struct AssetSpec {
    pub name: String,
    pub bands: Option<Vec<u16>>,
    pub expression: Option<String>,
    pub variable: Option<String>,
    pub group: Option<String>,
    pub sel: Vec<String>,
}

impl AssetSpec {
    pub fn named(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            ..Default::default()
        }
    }
}

/// One resolved asset slot in a multi-epoch STAC request, ordered deterministically by epoch.
#[derive(Debug, Clone)]
pub struct EpochAssetSelection {
    pub epoch_1based: usize,
    pub asset_name: String,
    pub explicit_bidx: Option<Vec<u16>>,
    pub own_expr: Option<String>,
    pub zarr_opts: StacZarrSlotOpts,
}

/// Pre-open plan for a multi-epoch STAC request (`2..=4` epochs).
#[derive(Debug, Clone)]
pub struct MultiEpochPlan {
    pub selections: Vec<EpochAssetSelection>,
    pub qualified_names: Vec<String>,
    pub referenced_epochs: Vec<usize>,
    pub footprint_mode: EpochFootprintMode,
    pub rewritten_expr: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum EpochToken {
    Asset {
        epoch: usize,
        asset: String,
        band: Option<usize>,
    },
    Positional {
        epoch: usize,
        band: usize,
    },
}

#[inline]
fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn is_known_expr_keyword(ident: &str) -> bool {
    matches!(
        ident.to_ascii_lowercase().as_str(),
        "pi" | "e" | "nan" | "inf" | "true" | "false" | "and" | "or" | "not"
    )
}

pub(crate) fn parse_epoch_prefix(s: &str) -> Option<(usize, usize)> {
    let bytes = s.as_bytes();
    if bytes.first() != Some(&b't') {
        return None;
    }
    let mut j = 1usize;
    while j < bytes.len() && bytes[j].is_ascii_digit() {
        j += 1;
    }
    if j == 1 || bytes.get(j) != Some(&b'_') {
        return None;
    }
    let epoch = s[1..j].parse::<usize>().ok()?;
    Some((epoch, j + 1))
}

pub(crate) fn scan_and_rewrite_multi_epoch_expr(
    expr: &str,
    items: &[Arc<StacItem>],
    mut resolve_token: impl FnMut(&EpochToken) -> Result<usize, TilerError>,
) -> Result<(String, Vec<EpochToken>), TilerError> {
    let n_epochs = items.len();
    let per_epoch_sorted: Vec<Vec<&str>> = items
        .iter()
        .map(|it| {
            let mut keys: Vec<&str> = it.assets.keys().map(String::as_str).collect();
            keys.sort_by_key(|s| std::cmp::Reverse(s.len()));
            keys
        })
        .collect();

    let bytes = expr.as_bytes();
    let mut out = String::with_capacity(expr.len());
    let mut tokens: Vec<EpochToken> = Vec::new();
    let mut i = 0usize;

    while i < bytes.len() {
        let prev_is_ident = i > 0 && is_ident_byte(bytes[i - 1]);
        if !prev_is_ident && (bytes[i].is_ascii_alphabetic() || bytes[i] == b'_') {
            let rest = &expr[i..];
            if let Some((epoch, prefix_len)) = parse_epoch_prefix(rest) {
                if epoch == 0 || epoch > n_epochs {
                    return Err(TilerError::BadRequest(format!(
                        "expression references epoch t{epoch}, but only {n_epochs} STAC ?url= items were provided"
                    )));
                }
                let after = &rest[prefix_len..];
                let after_off = i + prefix_len;
                let known = &per_epoch_sorted[epoch - 1];

                if let Some(&asset) = known.iter().find(|&&name| {
                    after.starts_with(name)
                        && !bytes
                            .get(after_off + name.len())
                            .is_some_and(|&c| is_ident_byte(c))
                }) {
                    let tok = EpochToken::Asset {
                        epoch,
                        asset: asset.to_string(),
                        band: None,
                    };
                    let slot = resolve_token(&tok)?;
                    out.push('b');
                    out.push_str(&slot.to_string());
                    tokens.push(tok);
                    i = after_off + asset.len();
                    continue;
                }

                let mut matched_asset_band: Option<(EpochToken, usize)> = None;
                for &asset in known {
                    if !after.starts_with(asset) {
                        continue;
                    }
                    let b_off = after_off + asset.len();
                    if bytes.get(b_off) == Some(&b'_')
                        && matches!(bytes.get(b_off + 1), Some(b'b' | b'B'))
                    {
                        let mut j = b_off + 2;
                        while j < bytes.len() && bytes[j].is_ascii_digit() {
                            j += 1;
                        }
                        if j > b_off + 2 && !bytes.get(j).is_some_and(|&c| is_ident_byte(c)) {
                            let band_k = expr[b_off + 2..j].parse::<usize>().map_err(|_| {
                                TilerError::BadRequest(format!(
                                    "invalid band index in 't{epoch}_{asset}_b{}'",
                                    &expr[b_off + 2..j]
                                ))
                            })?;
                            if band_k == 0 {
                                return Err(TilerError::BadRequest(format!(
                                    "band index in 't{epoch}_{asset}_b0' must be >= 1"
                                )));
                            }
                            matched_asset_band = Some((
                                EpochToken::Asset {
                                    epoch,
                                    asset: asset.to_string(),
                                    band: Some(band_k),
                                },
                                j,
                            ));
                            break;
                        }
                    }
                }
                if let Some((tok, next_i)) = matched_asset_band {
                    let slot = resolve_token(&tok)?;
                    out.push('b');
                    out.push_str(&slot.to_string());
                    tokens.push(tok);
                    i = next_i;
                    continue;
                }

                if matches!(after.as_bytes().first(), Some(b'b' | b'B')) {
                    let mut j = after_off + 1;
                    while j < bytes.len() && bytes[j].is_ascii_digit() {
                        j += 1;
                    }
                    if j > after_off + 1 && !bytes.get(j).is_some_and(|&c| is_ident_byte(c)) {
                        let band_k = expr[after_off + 1..j].parse::<usize>().map_err(|_| {
                            TilerError::BadRequest(format!(
                                "invalid positional band index in 't{epoch}_{}'",
                                &expr[after_off..j]
                            ))
                        })?;
                        if band_k == 0 {
                            return Err(TilerError::BadRequest(format!(
                                "band index in 't{epoch}_b0' must be >= 1"
                            )));
                        }
                        let tok = EpochToken::Positional {
                            epoch,
                            band: band_k,
                        };
                        let slot = resolve_token(&tok)?;
                        out.push('b');
                        out.push_str(&slot.to_string());
                        tokens.push(tok);
                        i = j;
                        continue;
                    }
                }

                let mut end = after_off;
                while end < bytes.len() && is_ident_byte(bytes[end]) {
                    end += 1;
                }
                let missing = &expr[after_off..end];
                return Err(TilerError::NotFound(format!(
                    "STAC asset '{missing}' not found in epoch t{epoch} (available: {:?})",
                    items[epoch - 1].assets.keys().collect::<Vec<_>>()
                )));
            }

            let mut j = i + 1;
            while j < bytes.len() && is_ident_byte(bytes[j]) {
                j += 1;
            }
            let ident = &expr[i..j];
            let mut ws = j;
            while ws < bytes.len() && bytes[ws].is_ascii_whitespace() {
                ws += 1;
            }
            let is_call = bytes.get(ws) == Some(&b'(');
            if !is_call && !is_known_expr_keyword(ident) {
                let is_bare_band = ident
                    .strip_prefix(['b', 'B'])
                    .is_some_and(|d| !d.is_empty() && d.bytes().all(|c| c.is_ascii_digit()));
                if is_bare_band {
                    return Err(TilerError::BadRequest(format!(
                        "multi-epoch STAC expression must qualify band '{ident}' with an epoch prefix (e.g. t1_{ident}, t2_{ident})"
                    )));
                }
                if items.iter().any(|it| it.assets.contains_key(ident)) {
                    return Err(TilerError::BadRequest(format!(
                        "multi-epoch STAC expression must qualify asset '{ident}' with an epoch prefix (e.g. t1_{ident}, t2_{ident})"
                    )));
                }
            }
            out.push_str(ident);
            i = j;
            continue;
        }
        let ch = expr[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    Ok((out, tokens))
}

/// Detect whether any `;`-separated part of a rewritten expression uses `Op::Where` and validate syntax.
pub fn classify_footprint_mode_and_validate(
    rewritten_expr: &str,
) -> Result<EpochFootprintMode, TilerError> {
    let mut uses_where = false;
    for part in rewritten_expr
        .split(';')
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let prog = cogzilla_kernel::ExprProgram::compile(part).map_err(TilerError::BadRequest)?;
        if prog.ops.contains(&cogzilla_kernel::expr_vm::Op::Where) {
            uses_where = true;
        }
    }
    Ok(if uses_where {
        EpochFootprintMode::Union
    } else {
        EpochFootprintMode::Intersection
    })
}

/// Plan a multi-epoch STAC request (`items.len() in 1..=4`) BEFORE opening any raster assets.
pub fn plan_multi_epoch_stac(
    items: &[Arc<StacItem>],
    asset_entries: &[AssetSpec],
    asset_bidx_by_name: &[(String, Vec<u16>)],
    expr_raw: Option<&str>,
    top_bidx: &[u16],
) -> Result<MultiEpochPlan, TilerError> {
    let n_epochs = items.len();
    if n_epochs == 0 {
        return Err(TilerError::BadRequest("missing STAC items".into()));
    }
    if n_epochs > MAX_STAC_EPOCHS {
        return Err(TilerError::BadRequest(format!(
            "too many STAC ?url= items ({n_epochs}; max {MAX_STAC_EPOCHS})"
        )));
    }

    let mut expr_tokens: Vec<EpochToken> = Vec::new();
    let mut footprint_mode = EpochFootprintMode::Intersection;
    if let Some(expr) = expr_raw {
        let (placeholder_rw, tokens) =
            scan_and_rewrite_multi_epoch_expr(expr, items, |_| Ok(1))?;
        footprint_mode = classify_footprint_mode_and_validate(&placeholder_rw)?;
        expr_tokens = tokens;
    }

    let mut referenced_epochs: Vec<usize> = Vec::new();
    for tok in &expr_tokens {
        let e = match tok {
            EpochToken::Asset { epoch, .. } | EpochToken::Positional { epoch, .. } => *epoch,
        };
        if !referenced_epochs.contains(&e) {
            referenced_epochs.push(e);
        }
    }
    if referenced_epochs.is_empty() {
        referenced_epochs = (1..=n_epochs).collect();
    } else {
        referenced_epochs.sort_unstable();
    }

    let mut selections: Vec<EpochAssetSelection> = Vec::new();
    let lookup_named_bidx = |name: &str| -> Option<Vec<u16>> {
        asset_bidx_by_name
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, b)| b.clone())
    };
    let push_selection = |out: &mut Vec<EpochAssetSelection>,
                          epoch: usize,
                          asset_name: &str,
                          entry: Option<&AssetSpec>|
     -> Result<(), TilerError> {
        let item = &items[epoch - 1];
        if !item.assets.contains_key(asset_name) {
            return Err(TilerError::NotFound(format!(
                "STAC asset '{asset_name}' not found in epoch t{epoch} (available: {:?})",
                item.assets.keys().collect::<Vec<_>>()
            )));
        }
        let explicit_bidx = entry
            .and_then(|e| e.bands.clone())
            .or_else(|| lookup_named_bidx(asset_name))
            .or_else(|| {
                if !top_bidx.is_empty() && asset_entries.len() <= 1 {
                    Some(top_bidx.to_vec())
                } else {
                    None
                }
            });
        let zarr_opts = entry
            .map(|e| StacZarrSlotOpts {
                variable: e.variable.clone(),
                group: e.group.clone(),
                sel: e.sel.clone(),
                bidx_0based: explicit_bidx
                    .as_ref()
                    .and_then(|b| b.first())
                    .map(|&v| u64::from(v.saturating_sub(1))),
            })
            .unwrap_or_default();
        out.push(EpochAssetSelection {
            epoch_1based: epoch,
            asset_name: asset_name.to_string(),
            explicit_bidx,
            own_expr: entry.and_then(|e| e.expression.clone()),
            zarr_opts,
        });
        Ok(())
    };

    if asset_entries.is_empty() {
        if expr_tokens.is_empty() {
            return Err(TilerError::BadRequest(
                "missing ?assets= (or epoch-qualified tokens in ?expression=)".into(),
            ));
        }
        for &epoch in &referenced_epochs {
            let item = &items[epoch - 1];
            let mut epoch_assets: Vec<String> = Vec::new();
            for tok in &expr_tokens {
                match tok {
                    EpochToken::Asset {
                        epoch: te, asset, ..
                    } if *te == epoch && !epoch_assets.contains(asset) => {
                        epoch_assets.push(asset.clone());
                    }
                    EpochToken::Positional { epoch: te, .. } if *te == epoch => {
                        if item.assets.len() == 1 {
                            let sole = item.assets.keys().next().unwrap().clone();
                            if !epoch_assets.contains(&sole) {
                                epoch_assets.push(sole);
                            }
                        } else {
                            return Err(TilerError::BadRequest(format!(
                                "missing ?assets= for positional band token 't{epoch}_b...' when epoch t{epoch} has {} assets",
                                item.assets.len()
                            )));
                        }
                    }
                    _ => {}
                }
            }
            for asset in epoch_assets {
                push_selection(&mut selections, epoch, &asset, None)?;
            }
        }
    } else {
        let mut epoch_specific: Vec<(usize, String, &AssetSpec)> = Vec::new();
        let mut shared: Vec<&AssetSpec> = Vec::new();
        for entry in asset_entries {
            if entry.name == ":all:" {
                shared.push(entry);
            } else if let Some((e, plen)) = parse_epoch_prefix(&entry.name)
                && e >= 1
                && e <= n_epochs
            {
                let sub = &entry.name[plen..];
                if !items.iter().all(|it| it.assets.contains_key(&entry.name))
                    && items[e - 1].assets.contains_key(sub)
                {
                    epoch_specific.push((e, sub.to_string(), entry));
                } else {
                    shared.push(entry);
                }
            } else {
                shared.push(entry);
            }
        }
        for &epoch in &referenced_epochs {
            for entry in &shared {
                if entry.name == ":all:" {
                    for key in items[epoch - 1].assets.keys() {
                        push_selection(&mut selections, epoch, key, None)?;
                    }
                } else {
                    push_selection(&mut selections, epoch, &entry.name, Some(entry))?;
                }
            }
            for (te, sub, entry) in &epoch_specific {
                if *te == epoch {
                    push_selection(&mut selections, epoch, sub, Some(entry))?;
                }
            }
        }
        for tok in &expr_tokens {
            if let EpochToken::Asset { epoch, asset, .. } = tok
                && !selections
                    .iter()
                    .any(|s| s.epoch_1based == *epoch && s.asset_name == *asset)
            {
                return Err(TilerError::BadRequest(format!(
                    "expression references 't{epoch}_{asset}' which is not included in ?assets="
                )));
            }
        }
    }

    if selections.is_empty() {
        return Err(TilerError::BadRequest(
            "no STAC assets resolved across epochs".into(),
        ));
    }

    let min_slots: usize = selections
        .iter()
        .map(|s| s.explicit_bidx.as_ref().map_or(1, |b| b.len().max(1)))
        .sum();
    if min_slots > MAX_STAC_EXPR_SLOTS {
        return Err(TilerError::BadRequest(format!(
            "too many STAC slots across epochs ({min_slots}; max {MAX_STAC_EXPR_SLOTS})"
        )));
    }

    let qualified_names: Vec<String> = selections
        .iter()
        .map(|s| format!("t{}:{}", s.epoch_1based, s.asset_name))
        .collect();

    let rewritten_expr = if let Some(expr) = expr_raw {
        let mut sel_offsets = Vec::with_capacity(selections.len());
        let mut at = 0usize;
        for s in &selections {
            sel_offsets.push(at);
            at += s.explicit_bidx.as_ref().map_or(1, Vec::len);
        }
        let (rw, _) = scan_and_rewrite_multi_epoch_expr(expr, items, |tok| match tok {
            EpochToken::Asset {
                epoch, asset, band, ..
            } => {
                let idx = selections
                    .iter()
                    .position(|s| s.epoch_1based == *epoch && s.asset_name == *asset)
                    .ok_or_else(|| {
                        TilerError::BadRequest(format!(
                            "asset 't{epoch}_{asset}' not in selections"
                        ))
                    })?;
                let k = band.unwrap_or(1);
                if let Some(ref b) = selections[idx].explicit_bidx {
                    let pos = b
                        .iter()
                        .position(|&v| usize::from(v) == k)
                        .ok_or_else(|| {
                            TilerError::BadRequest(format!(
                                "band {k} of 't{epoch}:{asset}' is not selected in |bidx="
                            ))
                        })?;
                    Ok(sel_offsets[idx] + pos + 1)
                } else {
                    Ok(sel_offsets[idx] + k)
                }
            }
            EpochToken::Positional { epoch, band } => {
                let epoch_sels: Vec<usize> = selections
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| s.epoch_1based == *epoch)
                    .map(|(i, _)| i)
                    .collect();
                if epoch_sels.len() == 1 {
                    let idx = epoch_sels[0];
                    Ok(sel_offsets[idx] + band)
                } else if *band <= epoch_sels.len() {
                    let idx = epoch_sels[band - 1];
                    Ok(sel_offsets[idx] + 1)
                } else {
                    Err(TilerError::BadRequest(format!(
                        "positional band t{epoch}_b{band} out of range (epoch t{epoch} has {} selections)",
                        epoch_sels.len()
                    )))
                }
            }
        })?;
        Some(rw)
    } else {
        None
    };

    Ok(MultiEpochPlan {
        selections,
        qualified_names,
        referenced_epochs,
        footprint_mode,
        rewritten_expr,
    })
}

/// Pre-inspect a dual/multi-window mosaic expression before reading any scene rasters.
pub fn inspect_temporal_window_expr(
    expr: &str,
    n_epochs: usize,
) -> Result<(EpochFootprintMode, Vec<usize>), TilerError> {
    if n_epochs == 0 || n_epochs > MAX_STAC_EPOCHS {
        return Err(TilerError::BadRequest(format!(
            "temporal window count ({n_epochs}) must be in 1..={MAX_STAC_EPOCHS}"
        )));
    }
    let bytes = expr.as_bytes();
    let mut dummy = String::with_capacity(expr.len());
    let mut referenced_epochs: Vec<usize> = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let prev_is_ident = i > 0 && is_ident_byte(bytes[i - 1]);
        if !prev_is_ident && (bytes[i].is_ascii_alphabetic() || bytes[i] == b'_') {
            if let Some((epoch, prefix_len)) = parse_epoch_prefix(&expr[i..]) {
                if epoch == 0 || epoch > n_epochs {
                    return Err(TilerError::BadRequest(format!(
                        "expression references temporal window t{epoch}, but only {n_epochs} windows were provided"
                    )));
                }
                if !referenced_epochs.contains(&epoch) {
                    referenced_epochs.push(epoch);
                }
                dummy.push_str("b1");
                i += prefix_len;
                while i < bytes.len() && is_ident_byte(bytes[i]) {
                    i += 1;
                }
                continue;
            }
            let mut j = i + 1;
            while j < bytes.len() && is_ident_byte(bytes[j]) {
                j += 1;
            }
            let ident = &expr[i..j];
            let mut ws = j;
            while ws < bytes.len() && bytes[ws].is_ascii_whitespace() {
                ws += 1;
            }
            let is_call = bytes.get(ws) == Some(&b'(');
            if n_epochs > 1 && !is_call && !is_known_expr_keyword(ident) {
                let is_bare_band = ident
                    .strip_prefix(['b', 'B'])
                    .is_some_and(|d| !d.is_empty() && d.bytes().all(|c| c.is_ascii_digit()));
                if is_bare_band {
                    return Err(TilerError::BadRequest(format!(
                        "dual-window mosaic expression must qualify band '{ident}' with a window prefix (e.g. t1_{ident}, t2_{ident})"
                    )));
                }
            }
            dummy.push_str(ident);
            i = j;
            continue;
        }
        let ch = expr[i..].chars().next().unwrap();
        dummy.push(ch);
        i += ch.len_utf8();
    }
    if referenced_epochs.is_empty() {
        referenced_epochs = (1..=n_epochs).collect();
    } else {
        referenced_epochs.sort_unstable();
    }
    let mode = classify_footprint_mode_and_validate(&dummy)?;
    Ok((mode, referenced_epochs))
}

/// Rewrite a dual/multi-window mosaic expression (`t{e}_b{k}`, or `t{e}_{asset}[_b{k}]`)
/// into flat `b1..bN` indices over the concatenated epoch composite planes.
pub fn rewrite_temporal_window_expr(
    expr: &str,
    window_bands: &[usize],
    asset_names: Option<&[String]>,
) -> Result<(String, EpochFootprintMode, Vec<usize>), TilerError> {
    let n_epochs = window_bands.len();
    if n_epochs == 0 || n_epochs > MAX_STAC_EPOCHS {
        return Err(TilerError::BadRequest(format!(
            "temporal window count ({n_epochs}) must be in 1..={MAX_STAC_EPOCHS}"
        )));
    }
    let total_slots: usize = window_bands.iter().sum();
    if total_slots > MAX_STAC_EXPR_SLOTS {
        return Err(TilerError::BadRequest(format!(
            "{total_slots} bands across temporal windows exceed maximum {MAX_STAC_EXPR_SLOTS} slots"
        )));
    }
    let mut offsets = Vec::with_capacity(n_epochs);
    let mut acc = 0usize;
    for &nb in window_bands {
        offsets.push(acc);
        acc += nb;
    }

    let mut sorted_assets: Vec<(usize, &str)> = asset_names
        .unwrap_or(&[])
        .iter()
        .enumerate()
        .map(|(i, n)| (i, n.as_str()))
        .collect();
    sorted_assets.sort_by_key(|&(_, s)| std::cmp::Reverse(s.len()));

    let bytes = expr.as_bytes();
    let mut out = String::with_capacity(expr.len());
    let mut referenced_epochs: Vec<usize> = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let prev_is_ident = i > 0 && is_ident_byte(bytes[i - 1]);
        if !prev_is_ident && (bytes[i].is_ascii_alphabetic() || bytes[i] == b'_') {
            let rest = &expr[i..];
            if let Some((epoch, prefix_len)) = parse_epoch_prefix(rest) {
                if epoch == 0 || epoch > n_epochs {
                    return Err(TilerError::BadRequest(format!(
                        "expression references temporal window t{epoch}, but only {n_epochs} windows were provided"
                    )));
                }
                if !referenced_epochs.contains(&epoch) {
                    referenced_epochs.push(epoch);
                }
                let after_off = i + prefix_len;
                let after = &expr[after_off..];
                let win_nb = window_bands[epoch - 1];

                let mut matched_asset: Option<(usize, usize)> = None;
                if !sorted_assets.is_empty() {
                    if let Some(&(a_idx, name)) = sorted_assets.iter().find(|&&(_, name)| {
                        after.starts_with(name)
                            && !bytes
                                .get(after_off + name.len())
                                .is_some_and(|&c| is_ident_byte(c))
                    }) {
                        let slot = a_idx + 1;
                        if slot > win_nb {
                            return Err(TilerError::BadRequest(format!(
                                "asset 't{epoch}_{name}' band {slot} out of range for window t{epoch} ({win_nb} bands)"
                            )));
                        }
                        matched_asset = Some((offsets[epoch - 1] + slot, after_off + name.len()));
                    } else {
                        for &(a_idx, name) in &sorted_assets {
                            if !after.starts_with(name) {
                                continue;
                            }
                            let b_off = after_off + name.len();
                            if bytes.get(b_off) == Some(&b'_')
                                && matches!(bytes.get(b_off + 1), Some(b'b' | b'B'))
                            {
                                let mut j = b_off + 2;
                                while j < bytes.len() && bytes[j].is_ascii_digit() {
                                    j += 1;
                                }
                                if j > b_off + 2
                                    && !bytes.get(j).is_some_and(|&c| is_ident_byte(c))
                                {
                                    let band_k =
                                        expr[b_off + 2..j].parse::<usize>().unwrap_or(0);
                                    if band_k == 0 {
                                        return Err(TilerError::BadRequest(format!(
                                            "band index in 't{epoch}_{name}_b0' must be >= 1"
                                        )));
                                    }
                                    let slot = if sorted_assets.len() == 1 {
                                        band_k
                                    } else if band_k == 1 {
                                        a_idx + 1
                                    } else {
                                        return Err(TilerError::BadRequest(format!(
                                            "multi-asset expression 't{epoch}_{name}_b{band_k}' with band != 1 is not supported"
                                        )));
                                    };
                                    if slot > win_nb {
                                        return Err(TilerError::BadRequest(format!(
                                            "band {slot} of 't{epoch}_{name}' out of range for window t{epoch} ({win_nb} bands)"
                                        )));
                                    }
                                    matched_asset = Some((offsets[epoch - 1] + slot, j));
                                    break;
                                }
                            }
                        }
                    }
                }
                if let Some((global_slot, next_i)) = matched_asset {
                    out.push('b');
                    out.push_str(&global_slot.to_string());
                    i = next_i;
                    continue;
                }

                if matches!(after.as_bytes().first(), Some(b'b' | b'B')) {
                    let mut j = after_off + 1;
                    while j < bytes.len() && bytes[j].is_ascii_digit() {
                        j += 1;
                    }
                    if j > after_off + 1 && !bytes.get(j).is_some_and(|&c| is_ident_byte(c)) {
                        let band_k = expr[after_off + 1..j].parse::<usize>().unwrap_or(0);
                        if band_k == 0 || band_k > win_nb {
                            return Err(TilerError::BadRequest(format!(
                                "band 't{epoch}_b{band_k}' out of range for window t{epoch} (1..={win_nb})"
                            )));
                        }
                        out.push('b');
                        out.push_str(&(offsets[epoch - 1] + band_k).to_string());
                        i = j;
                        continue;
                    }
                }

                let mut end = after_off;
                while end < bytes.len() && is_ident_byte(bytes[end]) {
                    end += 1;
                }
                return Err(TilerError::BadRequest(format!(
                    "unrecognized temporal window token '{}'",
                    &expr[i..end]
                )));
            }

            let mut j = i + 1;
            while j < bytes.len() && is_ident_byte(bytes[j]) {
                j += 1;
            }
            let ident = &expr[i..j];
            let mut ws = j;
            while ws < bytes.len() && bytes[ws].is_ascii_whitespace() {
                ws += 1;
            }
            let is_call = bytes.get(ws) == Some(&b'(');
            if n_epochs > 1 && !is_call && !is_known_expr_keyword(ident) {
                let is_bare_band = ident
                    .strip_prefix(['b', 'B'])
                    .is_some_and(|d| !d.is_empty() && d.bytes().all(|c| c.is_ascii_digit()));
                if is_bare_band {
                    return Err(TilerError::BadRequest(format!(
                        "dual-window mosaic expression must qualify band '{ident}' with a window prefix (e.g. t1_{ident}, t2_{ident})"
                    )));
                }
            }
            out.push_str(ident);
            i = j;
            continue;
        }
        let ch = expr[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }

    if referenced_epochs.is_empty() {
        referenced_epochs = (1..=n_epochs).collect();
    } else {
        referenced_epochs.sort_unstable();
    }
    let footprint_mode = classify_footprint_mode_and_validate(&out)?;
    Ok((out, footprint_mode, referenced_epochs))
}
