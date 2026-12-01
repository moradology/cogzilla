//! STAC Item parsing, asset indexing, relative HREF resolution, single-item & 2..=4-epoch
//! expression rewriting (`t1_`..`t4_`, `t{e}_b{k}`, `EpochFootprintMode::Intersection` vs `Union`),
//! and cached STAC Item loading over any [`CogBlockStore`].

mod expr;
mod plan;

use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use cogzilla_io::SyncMap;
use futures_util::future::try_join_all;

use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::error::TilerError;

pub use self::expr::{
    EpochFootprintMode, classify_footprint_mode_and_validate, inspect_temporal_window_expr,
    rewrite_stac_expr, rewrite_stac_expr_to, rewrite_stac_expr_with, rewrite_temporal_window_expr,
    select_stac_asset_names,
};
pub(crate) use self::expr::{EpochToken, scan_and_rewrite_multi_epoch_expr};
pub use self::plan::{
    AssetSpec, EpochAssetSelection, MultiEpochPlan, StacZarrSlotOpts, plan_multi_epoch_stac,
};

/// Maximum STAC Item JSON size (16 MiB) to prevent OOM on hostile/oversized metadata URLs.
pub const MAX_STAC_JSON_BYTES: usize = 16 * 1024 * 1024;

/// Maximum number of temporal epochs supported in a single multi-item STAC request.
pub const MAX_STAC_EPOCHS: usize = 4;

/// Maximum combined raster band slots across all epochs in a multi-item STAC expression.
pub const MAX_STAC_EXPR_SLOTS: usize = 16;

const REMOTE_SCHEMES: &[&str] = &[
    "http://", "https://", "s3://", "gs://", "az://", "abfs://", "abfss://", "mem://",
];
const VSI_BUCKET_PREFIXES: &[&str] = &["/vsis3/", "/vsigs/", "/vsiaz/"];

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

fn href_path_lower(href: &str) -> String {
    href.split(['?', '#'])
        .next()
        .unwrap_or(href)
        .trim_end_matches('/')
        .to_ascii_lowercase()
}

fn classify_raster_asset(key: &str, asset: &serde_json::Value) -> Option<AssetFormat> {
    let href = asset.get("href").and_then(|v| v.as_str()).unwrap_or("");
    if href.is_empty() {
        return None;
    }
    if let Some(ty) = asset.get("type").and_then(|v| v.as_str()) {
        let lower = ty.to_ascii_lowercase();
        if lower.contains("zarr") {
            return Some(AssetFormat::Zarr);
        }
        if lower.contains("tiff") || lower.contains("geotiff") {
            return Some(AssetFormat::Cog);
        }
        if ["json", "xml", "png", "jpeg", "text"]
            .iter()
            .any(|s| lower.contains(s))
        {
            return None;
        }
    }
    let path_only = href_path_lower(href);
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
        let after_scheme = "/vsicurl/".len() + rest.find("://")? + 3;
        let origin_end = path_only[after_scheme..]
            .find('/')
            .map_or(path_only.len(), |p| after_scheme + p);
        return Some((&path_only[..origin_end], &path_only[origin_end..]));
    }
    for vsi in VSI_BUCKET_PREFIXES {
        if let Some(rest) = path_only.strip_prefix(vsi) {
            let bucket_end = vsi.len() + rest.find('/').unwrap_or(rest.len());
            return Some((&path_only[..bucket_end], &path_only[bucket_end..]));
        }
    }
    if REMOTE_SCHEMES.iter().any(|s| path_only.starts_with(s)) {
        let after_scheme = path_only.find("://")? + 3;
        let origin_end = path_only[after_scheme..]
            .find('/')
            .map_or(path_only.len(), |p| after_scheme + p);
        return Some((&path_only[..origin_end], &path_only[origin_end..]));
    }
    None
}

fn normalize_remote_path(base_dir: &str, href: &str) -> String {
    let (href_path, suffix) = match href.find(['?', '#']) {
        Some(idx) => (&href[..idx], &href[idx..]),
        None => (href, ""),
    };
    let dir = if href_path.starts_with('/') { "" } else { base_dir };
    let norm = cogzilla_raster::text::normalize_path_segments(dir, href_path, true);
    if norm.is_empty() {
        format!("/{suffix}")
    } else {
        format!("/{norm}{suffix}")
    }
}

/// Resolve a relative asset HREF against a STAC Item URI (supporting local paths, `file://`,
/// `http(s)://`, `s3://`, `gs://`, `az://`, `abfs(s)://`, `mem://`, and GDAL `/vsi*` prefixes).
pub fn resolve_href(item_uri: &str, href: &str) -> String {
    if REMOTE_SCHEMES.iter().any(|s| href.starts_with(s))
        || href.starts_with("file://")
        || href.starts_with("/vsicurl/")
        || VSI_BUCKET_PREFIXES.iter().any(|s| href.starts_with(s))
    {
        return href.to_string();
    }
    if let Some((origin, item_path)) = split_remote_origin_and_path(item_uri) {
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
            if let Some(format) = classify_raster_asset(k, a)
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

#[cfg(not(target_arch = "wasm32"))]
const REMOTE_STAC_CACHE_TTL: std::time::Duration = std::time::Duration::from_secs(60);

#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LocalStacStamp {
    modified: Option<std::time::SystemTime>,
    len: u64,
    #[cfg(unix)]
    ino: u64,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone, Copy)]
enum StacCacheValidator {
    Local(LocalStacStamp),
    Remote { fetched_at: std::time::Instant },
}

struct CachedStacEntry {
    item: Arc<StacItem>,
    #[cfg(not(target_arch = "wasm32"))]
    validator: Option<StacCacheValidator>,
    stamp: AtomicU64,
}

/// Bounded concurrent LRU cache of parsed [`StacItem`] documents and their freshness validators.
///
/// Held per [`crate::context::CatalogCaches`] (and [`crate::stac::native_assets`] callers) so
/// distinct [`TilerContext`] instances are completely isolated, clearing the cache clears
/// validators atomically, and inserts at capacity evict only the least-recently-used entry.
pub struct BoundedStacCache {
    map: SyncMap<String, CachedStacEntry>,
    clock: AtomicU64,
    cap: usize,
}

impl std::fmt::Debug for BoundedStacCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BoundedStacCache")
            .field("len", &self.map.len())
            .field("cap", &self.cap)
            .finish()
    }
}

impl Default for BoundedStacCache {
    fn default() -> Self {
        Self::new(MAX_STAC_CACHE_ENTRIES)
    }
}

impl BoundedStacCache {
    pub fn new(cap: usize) -> Self {
        Self {
            map: SyncMap::new(),
            clock: AtomicU64::new(0),
            cap: cap.max(1),
        }
    }

    #[inline]
    pub fn get(&self, key: &str) -> Option<Arc<StacItem>> {
        self.map.with_value(key, |entry| {
            let ts = self.clock.fetch_add(1, Ordering::Relaxed) + 1;
            entry.stamp.store(ts, Ordering::Relaxed);
            Arc::clone(&entry.item)
        })
    }

    #[inline]
    pub fn get_cloned(&self, key: &str) -> Option<Arc<StacItem>> {
        self.get(key)
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[inline]
    fn get_with_validator(
        &self,
        key: &str,
    ) -> Option<(Arc<StacItem>, Option<StacCacheValidator>)> {
        self.map.with_value(key, |entry| {
            let ts = self.clock.fetch_add(1, Ordering::Relaxed) + 1;
            entry.stamp.store(ts, Ordering::Relaxed);
            (Arc::clone(&entry.item), entry.validator)
        })
    }

    fn evict_if_full(&self, incoming_key: &str) {
        while self.map.len() >= self.cap && !self.map.contains_key(incoming_key) {
            let Some(oldest) = self
                .map
                .find_min_by_key(|v| v.stamp.load(Ordering::Relaxed))
            else {
                break;
            };
            self.map.remove(&oldest);
        }
    }

    pub fn insert(&self, key: String, item: Arc<StacItem>) {
        self.evict_if_full(&key);
        let ts = self.clock.fetch_add(1, Ordering::Relaxed) + 1;
        self.map.insert(
            key,
            CachedStacEntry {
                item,
                #[cfg(not(target_arch = "wasm32"))]
                validator: None,
                stamp: AtomicU64::new(ts),
            },
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn insert_with_validator(
        &self,
        key: String,
        item: Arc<StacItem>,
        validator: StacCacheValidator,
    ) {
        self.evict_if_full(&key);
        let ts = self.clock.fetch_add(1, Ordering::Relaxed) + 1;
        self.map.insert(
            key,
            CachedStacEntry {
                item,
                validator: Some(validator),
                stamp: AtomicU64::new(ts),
            },
        );
    }

    pub fn remove(&self, key: &str) -> Option<Arc<StacItem>> {
        self.map.remove(key).map(|(_, entry)| entry.item)
    }

    pub fn clear(&self) {
        self.map.clear();
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.map.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    #[inline]
    pub fn contains_key(&self, key: &str) -> bool {
        self.map.contains_key(key)
    }

    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub(crate) fn has_validator(&self, key: &str) -> bool {
        self.map
            .with_value(key, |entry| entry.validator.is_some())
            .unwrap_or(false)
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn local_stac_stamp(uri: &str) -> Option<LocalStacStamp> {
    if cogzilla_io::is_remote_uri(uri) {
        return None;
    }
    let path = match cogzilla_io::strip_file_uri_prefix(uri) {
        Ok(Some(p)) => p,
        Ok(None) => uri,
        Err(()) => return None,
    };
    let meta = std::fs::metadata(path).ok()?;
    #[cfg(unix)]
    let ino = std::os::unix::fs::MetadataExt::ino(&meta);
    Some(LocalStacStamp {
        modified: meta.modified().ok(),
        len: meta.len(),
        #[cfg(unix)]
        ino,
    })
}

/// Load (or hit the [`TilerContext::catalog_caches`] STAC cache for) a STAC Item JSON via `ByteStore::get_bytes_capped`.
pub async fn load_stac_item<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    uri: &str,
) -> Result<Arc<StacItem>, TilerError> {
    cogzilla_io::check_uri_allowed(uri)?;
    #[cfg(not(target_arch = "wasm32"))]
    if let Some((hit, validator)) = ctx.catalog_caches.stac_cache.get_with_validator(uri) {
        let fresh = validator.is_some_and(|v| match v {
            StacCacheValidator::Local(prev) => local_stac_stamp(uri).is_some_and(|cur| cur == prev),
            StacCacheValidator::Remote { fetched_at } => {
                fetched_at.elapsed() < REMOTE_STAC_CACHE_TTL
            }
        });
        if fresh {
            return Ok(hit);
        }
        ctx.catalog_caches.stac_cache.remove(uri);
    }
    #[cfg(target_arch = "wasm32")]
    if let Some(hit) = ctx.catalog_caches.stac_cache.get(uri) {
        return Ok(hit);
    }
    #[cfg(not(target_arch = "wasm32"))]
    let pre_stamp = local_stac_stamp(uri);
    let raw_bytes = ctx
        .store
        .get_bytes_capped(uri, MAX_STAC_JSON_BYTES)
        .await?;
    let val: serde_json::Value = serde_json::from_slice(&raw_bytes)
        .map_err(|e| TilerError::BadRequest(format!("invalid STAC JSON: {e}")))?;
    let item = stac_item_from_json(&val, uri);
    validate_stac_item_hrefs(&item, uri)?;
    let item = Arc::new(item);
    #[cfg(not(target_arch = "wasm32"))]
    {
        let validator = match pre_stamp {
            Some(stamp) => StacCacheValidator::Local(stamp),
            None => StacCacheValidator::Remote {
                fetched_at: std::time::Instant::now(),
            },
        };
        ctx.catalog_caches
            .stac_cache
            .insert_with_validator(uri.to_string(), Arc::clone(&item), validator);
    }
    #[cfg(target_arch = "wasm32")]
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
    try_join_all(urls.iter().map(|u| load_stac_item(ctx, u))).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_io::IoError;

    #[test]
    fn remote_stac_item_rejects_local_file_asset_and_sidecar() {
        let doc = serde_json::json!({
            "type": "Feature",
            "id": "evil-item",
            "assets": {
                "visual": { "href": "file:///data/private.tif", "type": "image/tiff; application=geotiff" }
            }
        });
        let item = stac_item_from_json(&doc, "https://evil.example/item.json");
        let err = validate_stac_item_hrefs(&item, "https://evil.example/item.json").unwrap_err();
        assert!(matches!(err, TilerError::Io(IoError::Forbidden(_))), "{err:?}");

        // Same STAC item loaded from a local path is allowed.
        let local_item = stac_item_from_json(&doc, "/data/item.json");
        validate_stac_item_hrefs(&local_item, "/data/item.json").unwrap();

        // Remote STAC item with remote asset + local .rpb sidecar must also be rejected.
        let sidecar_doc = serde_json::json!({
            "type": "Feature",
            "id": "evil-rpb",
            "assets": {
                "visual": { "href": "https://cdn.example/a.tif", "type": "image/tiff; application=geotiff" },
                "rpc": { "href": "file:///etc/passwd" }
            }
        });
        let sidecar_item = stac_item_from_json(&sidecar_doc, "s3://bucket/item.json");
        let err = validate_stac_item_hrefs(&sidecar_item, "s3://bucket/item.json").unwrap_err();
        assert!(matches!(err, TilerError::Io(IoError::Forbidden(_))), "{err:?}");

        // Remote STAC item with relative asset resolves to remote origin and succeeds.
        let rel_doc = serde_json::json!({
            "type": "Feature",
            "id": "good-item",
            "assets": {
                "visual": { "href": "band.tif", "type": "image/tiff; application=geotiff" }
            }
        });
        let good_item = stac_item_from_json(&rel_doc, "https://cdn.example/items/1.json");
        assert_eq!(good_item.asset_href("visual"), Some("https://cdn.example/items/band.tif"));
        validate_stac_item_hrefs(&good_item, "https://cdn.example/items/1.json").unwrap();
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[tokio::test]
    async fn load_stac_item_revalidates_local_file_on_inplace_modification() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("cogzilla-stac-reval-{}-{nanos}.json", std::process::id()));
        let uri = path.to_str().unwrap();

        let v1 = serde_json::json!({
            "type": "Feature",
            "id": "stac-v1",
            "assets": {
                "visual": { "href": "a.tif", "type": "image/tiff; application=geotiff" }
            }
        });
        std::fs::write(&path, v1.to_string()).unwrap();

        let ctx = TilerContext::from_cog_store(cogzilla_io::CogStore::new(1024 * 1024));
        let item1 = load_stac_item(&ctx, uri).await.unwrap();
        assert_eq!(item1.id, "stac-v1");
        assert!(item1.asset_href("visual").unwrap().ends_with("a.tif"));

        let v2 = serde_json::json!({
            "type": "Feature",
            "id": "stac-v2-modified",
            "assets": {
                "visual": { "href": "b_updated.tif", "type": "image/tiff; application=geotiff" }
            }
        });
        std::fs::write(&path, v2.to_string()).unwrap();

        let item2 = load_stac_item(&ctx, uri).await.unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(item2.id, "stac-v2-modified");
        assert!(item2.asset_href("visual").unwrap().ends_with("b_updated.tif"));
    }

    #[test]
    fn bounded_stac_cache_evicts_lru_without_clear_all_storm() {
        let cache = BoundedStacCache::new(MAX_STAC_CACHE_ENTRIES);
        for i in 0..MAX_STAC_CACHE_ENTRIES {
            let doc = serde_json::json!({ "type": "Feature", "id": format!("item-{i}"), "assets": {} });
            let uri = format!("https://example.com/items/{i}.json");
            let item = Arc::new(stac_item_from_json(&doc, &uri));
            cache.insert(uri, item);
        }
        assert_eq!(cache.len(), MAX_STAC_CACHE_ENTRIES);

        // Touch item 0 so item 1 becomes least-recently-used.
        let key0 = "https://example.com/items/0.json";
        let key1 = "https://example.com/items/1.json";
        assert_eq!(cache.get(key0).unwrap().id, "item-0");

        // Insert 1025th entry: only item 1 should be evicted, leaving 1024 entries warm.
        let key_new = format!("https://example.com/items/{MAX_STAC_CACHE_ENTRIES}.json");
        let doc_new = serde_json::json!({ "type": "Feature", "id": "item-new", "assets": {} });
        cache.insert(key_new.clone(), Arc::new(stac_item_from_json(&doc_new, &key_new)));

        assert_eq!(cache.len(), MAX_STAC_CACHE_ENTRIES);
        assert!(cache.contains_key(key0), "recently accessed item must stay cached");
        assert!(!cache.contains_key(key1), "LRU item must be evicted");
        assert!(cache.contains_key(&key_new), "newly inserted item must be cached");
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[tokio::test]
    async fn stac_cache_and_validators_are_isolated_per_tiler_context_and_cleared_together() {
        let store_a = cogzilla_io::MemoryByteStore::new();
        let store_b = cogzilla_io::MemoryByteStore::new();
        let uri = "https://example.com/isolated/item.json";
        let doc_a = serde_json::json!({ "type": "Feature", "id": "from-ctx-a", "assets": {} });
        let doc_b = serde_json::json!({ "type": "Feature", "id": "from-ctx-b", "assets": {} });
        store_a.insert(uri, doc_a.to_string().into_bytes());
        store_b.insert(uri, doc_b.to_string().into_bytes());

        let ctx_a = TilerContext::new(store_a, 1024 * 1024);
        let ctx_b = TilerContext::new(store_b, 1024 * 1024);

        let a = load_stac_item(&ctx_a, uri).await.unwrap();
        let b = load_stac_item(&ctx_b, uri).await.unwrap();
        assert_eq!(a.id, "from-ctx-a");
        assert_eq!(b.id, "from-ctx-b");
        assert!(ctx_a.catalog_caches.stac_cache.has_validator(uri));
        assert!(ctx_b.catalog_caches.stac_cache.has_validator(uri));

        // Clearing ctx_a must clear its STAC cache and validator without affecting ctx_b.
        ctx_a.catalog_caches.clear();
        assert!(ctx_a.catalog_caches.stac_cache.is_empty());
        assert!(!ctx_a.catalog_caches.stac_cache.has_validator(uri));
        assert_eq!(ctx_b.catalog_caches.stac_cache.len(), 1);
        assert!(ctx_b.catalog_caches.stac_cache.has_validator(uri));
    }
}
