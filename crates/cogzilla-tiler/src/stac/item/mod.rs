//! STAC Item parsing, asset indexing, relative HREF resolution, single-item & 2..=4-epoch
//! expression rewriting (`t1_`..`t4_`, `t{e}_b{k}`, `EpochFootprintMode::Intersection` vs `Union`),
//! and cached STAC Item loading over any [`CogBlockStore`].

mod expr;
mod plan;

use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};
use std::path::Path;
use std::sync::Arc;

use futures_util::future::try_join_all;

use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::error::TilerError;

pub use self::expr::{
    EpochFootprintMode, classify_footprint_mode_and_validate, inspect_temporal_window_expr,
    rewrite_stac_expr, rewrite_stac_expr_to, rewrite_stac_expr_with, rewrite_temporal_window_expr,
    select_stac_asset_names,
};
pub(crate) use self::plan::bind_multi_epoch_slots;
pub use self::plan::{
    AssetSpec, EpochAssetSelection, MultiEpochPlan, StacZarrSlotOpts, plan_multi_epoch_stac,
};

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

impl AssetFormat {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cog => "cog",
            Self::Zarr => "zarr",
        }
    }
}

impl std::fmt::Display for AssetFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for AssetFormat {
    type Err = cogzilla_raster::ParseEnumError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "cog" => Ok(Self::Cog),
            "zarr" => Ok(Self::Zarr),
            _ => Err(cogzilla_raster::ParseEnumError(format!(
                "unknown asset format '{s}' (expected one of: cog, zarr)"
            ))),
        }
    }
}

/// Resolved STAC asset metadata preserved alongside its href (#715).
#[derive(Debug, Clone, PartialEq)]
pub struct StacAssetMeta {
    pub href: String,
    pub band_names: Vec<Option<String>>,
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
        self.band_names.hash(state);
        self.media_type.hash(state);
        self.roles.hash(state);
        self.format.hash(state);
        self.cube_data_variables.hash(state);
    }
}

/// rio-tiler chooses one key per band. Keep unnamed slots so indexes never shift.
pub fn asset_band_names(asset: &serde_json::Value) -> Vec<Option<String>> {
    ["bands", "eo:bands"]
        .into_iter()
        .filter_map(|key| asset.get(key)?.as_array())
        .find(|bands| !bands.is_empty())
        .into_iter()
        .flatten()
        .map(|band| {
            ["eo:common_name", "common_name", "name"]
                .into_iter()
                .find_map(|key| band.get(key)?.as_str().filter(|s| !s.is_empty()))
                .map(str::to_owned)
        })
        .collect()
}

pub fn resolve_band_names(
    asset: &str,
    metadata: &[Option<String>],
    requested: &str,
) -> Result<Vec<u16>, TilerError> {
    if metadata.is_empty() {
        return Err(TilerError::BadRequest(format!(
            "asset '{asset}' has no band metadata"
        )));
    }
    requested
        .split(',')
        .map(str::trim)
        .map(|name| {
            let pos = metadata
                .iter()
                .rposition(|key| key.as_deref() == Some(name))
                .ok_or_else(|| {
                    TilerError::BadRequest(format!("band '{name}' not found in asset '{asset}'"))
                })?;
            u16::try_from(pos + 1).map_err(|_| {
                TilerError::BadRequest(format!("band index out of range for asset '{asset}'"))
            })
        })
        .collect()
}

impl StacAssetMeta {
    pub fn cog(href: String) -> Self {
        Self {
            href,
            band_names: Vec::new(),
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

fn href_path_lower(href: &str) -> String {
    href.split(['?', '#'])
        .next()
        .unwrap_or(href)
        .trim_end_matches('/')
        .to_ascii_lowercase()
}

fn classify_raster_asset(roles: &[String], asset: &serde_json::Value) -> Option<AssetFormat> {
    let href = asset.get("href").and_then(|v| v.as_str()).unwrap_or("");
    if href.is_empty() {
        return None;
    }
    if let Some(ty) = asset.get("type").and_then(|v| v.as_str()) {
        let lower = ty.split(';').next()?.trim().to_ascii_lowercase();
        if matches!(
            lower.as_str(),
            "application/zarr"
                | "application/vnd+zarr"
                | "application/vnd.zarr"
                | "application/x-zarr"
        ) {
            return Some(AssetFormat::Zarr);
        }
        if matches!(
            lower.as_str(),
            "image/tiff"
                | "image/geotiff"
                | "image/x-geotiff"
                | "application/geotiff"
                | "application/x-geotiff"
        ) {
            return Some(AssetFormat::Cog);
        }
        if ["json", "xml", "png", "jpeg", "text"]
            .iter()
            .any(|s| lower.contains(s))
        {
            return None;
        }
    }
    if roles.iter().any(|role| {
        ["metadata", "auxiliary", "thumbnail", "overview", "rpc"]
            .iter()
            .any(|r| role.eq_ignore_ascii_case(r))
    }) {
        return None;
    }
    let path_only = href_path_lower(href);
    if path_only.ends_with(".zarr") || asset.get("xarray:open_kwargs").is_some() {
        return Some(AssetFormat::Zarr);
    }
    let is_tiff =
        path_only.ends_with(".tif") || path_only.ends_with(".tiff") || path_only.ends_with(".cog");
    is_tiff.then_some(AssetFormat::Cog)
}

fn normalize_remote_path(base_dir: &str, href: &str) -> String {
    let (href_path, suffix) = match href.find(['?', '#']) {
        Some(idx) => (&href[..idx], &href[idx..]),
        None => (href, ""),
    };
    let dir = if href_path.starts_with('/') {
        ""
    } else {
        base_dir
    };
    let norm = cogzilla_rt::text::normalize_path_segments(dir, href_path, true);
    if norm.is_empty() {
        format!("/{suffix}")
    } else {
        format!("/{norm}{suffix}")
    }
}

/// Resolve a relative asset HREF against a STAC Item URI (supporting local paths, `file://`,
/// `http(s)://`, `s3://`, `gs://`, `az://`, `abfs(s)://`, `mem://`, and GDAL `/vsi*` prefixes).
pub fn resolve_href(item_uri: &str, href: &str) -> String {
    if cogzilla_rt::uri::href_is_absolute(href) {
        return href.to_string();
    }
    if let Some((origin, item_path)) = cogzilla_rt::uri::split_remote_origin_and_path(item_uri) {
        let base_dir = match item_path.rfind('/') {
            Some(idx) => &item_path[..=idx],
            None => "/",
        };
        format!("{origin}{}", normalize_remote_path(base_dir, href))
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

fn find_in_maps<'a>(
    asset_obj: Option<&'a serde_json::Map<String, serde_json::Value>>,
    props: Option<&'a serde_json::Map<String, serde_json::Value>>,
    keys: &[&str],
) -> Option<&'a serde_json::Value> {
    for map in [asset_obj, props].into_iter().flatten() {
        for &k in keys {
            if let Some(v) = map.get(k) {
                return Some(v);
            }
        }
    }
    None
}

fn parse_stac_rpc_scalar(
    asset_obj: Option<&serde_json::Map<String, serde_json::Value>>,
    props: Option<&serde_json::Map<String, serde_json::Value>>,
    keys: &[&str],
) -> Option<f64> {
    let v = find_in_maps(asset_obj, props, keys)?;
    v.as_f64()
        .or_else(|| v.as_str().and_then(|s| s.trim().parse::<f64>().ok()))
}

fn parse_stac_rpc_coeffs20(
    asset_obj: Option<&serde_json::Map<String, serde_json::Value>>,
    props: Option<&serde_json::Map<String, serde_json::Value>>,
    keys: &[&str],
) -> Option<[f64; 20]> {
    let v = find_in_maps(asset_obj, props, keys)?;
    if let Some(arr) = v.as_array()
        && arr.len() == 20
    {
        let mut out = [0.0f64; 20];
        for (dst, elem) in out.iter_mut().zip(arr) {
            *dst = elem.as_f64().filter(|x| x.is_finite())?;
        }
        return Some(out);
    }
    if let Some(s) = v.as_str() {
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
    None
}

fn parse_stac_rpc_from_maps(
    asset_obj: Option<&serde_json::Map<String, serde_json::Value>>,
    props: Option<&serde_json::Map<String, serde_json::Value>>,
) -> Option<cogzilla_tiff::RpcCoeffs> {
    let s = |keys: &[&str]| parse_stac_rpc_scalar(asset_obj, props, keys);
    let c20 = |keys: &[&str]| parse_stac_rpc_coeffs20(asset_obj, props, keys);
    let pixel_is_area = find_in_maps(asset_obj, props, &["rpc:pixel_is_area", "pixel_is_area"])
        .and_then(|v| {
            v.as_bool()
                .or_else(|| v.as_str().map(cogzilla_tiff::rpc::parse_bool_flag))
        })
        .unwrap_or(false);

    let rpc = cogzilla_tiff::RpcCoeffs {
        err_bias: s(&["rpc:err_bias", "err_bias"]).unwrap_or(0.0),
        err_rand: s(&["rpc:err_rand", "err_rand"]).unwrap_or(0.0),
        line_off: s(&["rpc:line_off", "line_off"])?,
        samp_off: s(&["rpc:samp_off", "samp_off"])?,
        lat_off: s(&["rpc:lat_off", "lat_off"])?,
        long_off: s(&["rpc:long_off", "rpc:lon_off", "long_off", "lon_off"])?,
        height_off: s(&["rpc:height_off", "height_off"])?,
        line_scale: s(&["rpc:line_scale", "line_scale"])?,
        samp_scale: s(&["rpc:samp_scale", "samp_scale"])?,
        lat_scale: s(&["rpc:lat_scale", "lat_scale"])?,
        long_scale: s(&["rpc:long_scale", "rpc:lon_scale", "long_scale", "lon_scale"])?,
        height_scale: s(&["rpc:height_scale", "height_scale"])?,
        line_num_coeff: c20(&["rpc:line_num_coeff", "line_num_coeff"])?,
        line_den_coeff: c20(&["rpc:line_den_coeff", "line_den_coeff"])?,
        samp_num_coeff: c20(&["rpc:samp_num_coeff", "samp_num_coeff"])?,
        samp_den_coeff: c20(&["rpc:samp_den_coeff", "samp_den_coeff"])?,
        pixel_is_area,
    };
    cogzilla_tiff::rpc::rpc_is_valid(&rpc).then_some(rpc)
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
            if rpc_sidecar_href.is_none()
                && !asset_href_raw.is_empty()
                && (href_path_lower(asset_href_raw).ends_with(".rpb")
                    || k.eq_ignore_ascii_case("rpc")
                    || k.eq_ignore_ascii_case("rpb")
                    || roles.iter().any(|r| r.eq_ignore_ascii_case("rpc")))
            {
                rpc_sidecar_href = Some(resolve_href(item_uri, asset_href_raw));
            }
            if let Some(format) = classify_raster_asset(&roles, a)
                && let Some(href) = a.get("href").and_then(|v| v.as_str())
            {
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
                        band_names: asset_band_names(a),
                        media_type: a.get("type").and_then(|v| v.as_str()).map(str::to_string),
                        roles,
                        format,
                        open_kwargs: a.get("xarray:open_kwargs").cloned(),
                        cube_data_variables: extract_cube_data_vars(a.get("cube:variables")),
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
            if !href.is_empty()
                && (rel.eq_ignore_ascii_case("rpc") || href_path_lower(href).ends_with(".rpb"))
            {
                rpc_sidecar_href = Some(resolve_href(item_uri, href));
                break;
            }
        }
    }

    let cube_data_variables = extract_cube_data_vars(
        val.get("cube:variables")
            .or_else(|| val.get("properties").and_then(|p| p.get("cube:variables"))),
    );
    let renders = val
        .get("renders")
        .or_else(|| val.get("properties").and_then(|p| p.get("renders")))
        .and_then(|v| v.as_object())
        .map(|robj| robj.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
        .unwrap_or_default();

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

/// Validate that every asset href (and optional RPC sidecar href) in `item` is permitted when
/// loaded from `item_uri`. A remote STAC item (`http(s)://`, `s3://`, `gs://`, `az://`,
/// `abfs(s)://`, `/vsi*`) must never point at local filesystem paths or `file://` URIs.
pub fn validate_stac_item_hrefs(item: &StacItem, item_uri: &str) -> Result<(), TilerError> {
    for meta in item.assets.values() {
        cogzilla_io::check_child_uri_allowed(item_uri, &meta.href, "STAC item")?;
    }
    if let Some(ref sidecar) = item.rpc_sidecar_href {
        cogzilla_io::check_child_uri_allowed(item_uri, sidecar, "STAC item")?;
    }
    Ok(())
}

/// Maximum number of cached [`StacItem`] entries retained per [`BoundedStacCache`].
pub const MAX_STAC_CACHE_ENTRIES: usize = 1024;

/// Bounded concurrent LRU cache of parsed [`StacItem`] documents and their freshness validators.
///
/// Held per [`crate::CatalogCaches`] so distinct [`TilerContext`] instances are completely
/// isolated, clearing the cache clears validators atomically, and inserts at capacity evict only
/// the least-recently-used entry.
pub type BoundedStacCache = crate::context::BoundedValidatedCache<StacItem, MAX_STAC_CACHE_ENTRIES>;

/// Load (or hit `cache` for) a STAC Item JSON via `ByteStore::get_bytes_capped`, revalidating
/// local files on `stat` change and remote items after the 60 s catalog TTL on non-WASM targets.
pub async fn load_stac_item_with_cache<S: cogzilla_io::ByteStore>(
    cache: &BoundedStacCache,
    store: &S,
    uri: &str,
) -> Result<Arc<StacItem>, TilerError> {
    cogzilla_io::check_uri_allowed(uri)?;
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(hit) = cache.get_fresh(uri, uri) {
        return Ok(hit);
    }
    #[cfg(target_arch = "wasm32")]
    if let Some(hit) = cache.get(uri) {
        return Ok(hit);
    }
    #[cfg(not(target_arch = "wasm32"))]
    let pre_stamp = crate::context::local_file_stamp(uri);
    let raw_bytes = store.get_bytes_capped(uri, MAX_STAC_JSON_BYTES).await?;
    let val: serde_json::Value = serde_json::from_slice(&raw_bytes)
        .map_err(|e| TilerError::BadRequest(format!("invalid STAC JSON: {e}")))?;
    let item = stac_item_from_json(&val, uri);
    validate_stac_item_hrefs(&item, uri)?;
    let item = Arc::new(item);
    #[cfg(not(target_arch = "wasm32"))]
    {
        let validator = crate::context::CacheValidator::from_pre_stamp(pre_stamp);
        cache.insert_with_validator(uri.to_string(), Arc::clone(&item), validator);
    }
    #[cfg(target_arch = "wasm32")]
    cache.insert(uri.to_string(), Arc::clone(&item));
    Ok(item)
}

/// Load (or hit the [`TilerContext::catalog_caches`] STAC cache for) a STAC Item JSON via `ByteStore::get_bytes_capped`.
pub async fn load_stac_item<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    uri: &str,
) -> Result<Arc<StacItem>, TilerError> {
    load_stac_item_with_cache(&ctx.catalog_caches.stac_cache, &ctx.store, uri).await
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
            "too many STAC items ({}; max {MAX_STAC_EPOCHS})",
            urls.len()
        )));
    }
    if urls.len() == 1 {
        return Ok(vec![load_stac_item(ctx, &urls[0]).await?]);
    }
    try_join_all(urls.iter().map(|u| load_stac_item(ctx, u))).await
}

#[cfg(test)]
mod tests;
