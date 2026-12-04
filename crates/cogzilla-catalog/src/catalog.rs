use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

use cogzilla_proj::{ORIGIN_SHIFT, WEB_MERCATOR_MAX_LAT, WEB_MERCATOR_R};

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
type FastHasher = ahash::RandomState;
#[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
type FastHasher = std::collections::hash_map::RandomState;

const FINE_DIM: usize = 256;
const COARSE_DIM: usize = 32;
const WORLD_SPAN: f64 = ORIGIN_SHIFT * 2.0;

/// A single scene footprint in a spatial mosaic catalog.
#[derive(Debug, Clone)]
pub struct SceneEntry {
    pub uri: String,
    /// `[min_x, min_y, max_x, max_y]` in EPSG:3857 meters.
    pub bbox_3857: [f64; 4],
    /// Higher priority is composited first (front-to-back).
    pub priority: i64,
}

/// Multi-asset STAC scene returned by [`SceneCatalog::query_scenes_3857_async`].
#[derive(Debug, Clone, PartialEq)]
pub struct CatalogScene {
    pub id: Option<String>,
    pub collection: Option<String>,
    pub bbox_wgs84: Option<[f64; 4]>,
    pub assets: BTreeMap<String, String>,
}

/// Canonical raster-first default asset key priority shared across JSON and GeoParquet catalogs.
pub const DEFAULT_SCENE_ASSET_PRIORITY: &[&str] = &[
    "visual",
    "data",
    "image",
    "cog",
    "B04",
    "red",
    "tif",
];

#[inline]
fn is_raster_mime(mime_type: &str) -> bool {
    let lower = mime_type.to_ascii_lowercase();
    lower.contains("geotiff")
        || lower.contains("image/tiff")
        || lower.contains("image/jp2")
        || lower.contains("application/x-netcdf")
        || lower.contains("application/x-hdf")
        || lower.contains("application/vnd.zarr")
}

#[inline]
fn is_cog_mime(mime_type: &str) -> bool {
    let lower = mime_type.to_ascii_lowercase();
    lower.contains("profile=cloud-optimized")
        && (lower.contains("geotiff") || lower.contains("image/tiff"))
}

#[inline]
fn is_non_raster_mime(mime_type: &str) -> bool {
    let media = mime_type
        .split(';')
        .next()
        .unwrap_or(mime_type)
        .trim()
        .to_ascii_lowercase();
    matches!(
        media.as_str(),
        "image/png"
            | "image/jpeg"
            | "image/jpg"
            | "image/gif"
            | "image/webp"
            | "image/svg+xml"
            | "application/json"
            | "application/geo+json"
            | "application/xml"
            | "text/xml"
            | "application/pdf"
            | "application/xhtml+xml"
    ) || media.starts_with("text/")
}

#[inline]
fn is_raster_extension(href: &str) -> bool {
    let path_part = href.split(['?', '#']).next().unwrap_or(href);
    let lower = path_part.to_ascii_lowercase();
    lower.ends_with(".tif")
        || lower.ends_with(".tiff")
        || lower.ends_with(".vrt")
        || lower.ends_with(".cog")
        || lower.ends_with(".jp2")
        || lower.ends_with(".img")
}

#[inline]
fn is_non_raster_extension(href: &str) -> bool {
    let path_part = href.split(['?', '#']).next().unwrap_or(href);
    let lower = path_part.to_ascii_lowercase();
    lower.ends_with(".png")
        || lower.ends_with(".jpg")
        || lower.ends_with(".jpeg")
        || lower.ends_with(".gif")
        || lower.ends_with(".webp")
        || lower.ends_with(".svg")
        || lower.ends_with(".xml")
        || lower.ends_with(".json")
        || lower.ends_with(".geojson")
        || lower.ends_with(".txt")
        || lower.ends_with(".html")
        || lower.ends_with(".htm")
        || lower.ends_with(".pdf")
        || lower.ends_with(".md")
        || lower.ends_with(".csv")
}

#[inline]
fn is_non_raster_key(key: &str) -> bool {
    matches!(
        key.to_ascii_lowercase().as_str(),
        "thumbnail" | "rendered_preview" | "preview" | "metadata" | "tilejson" | "info"
    )
}

#[inline]
fn is_raster_tiff_asset(href: &str, mime_type: Option<&str>) -> bool {
    if let Some(mt) = mime_type
        && is_raster_mime(mt)
    {
        return true;
    }
    is_raster_extension(href)
}

struct StacAssetCandidate<'a> {
    key: &'a str,
    href: &'a str,
    mime: Option<&'a str>,
    roles: Vec<&'a str>,
}

/// Select the best raster asset href from STAC feature asset candidates.
///
/// Explicitly excludes non-raster / auxiliary assets (thumbnails, metadata, PNG/JPEG/XML/JSON
/// media types or extensions) and prefers raster media types (COG > GeoTIFF/TIFF > raster
/// extensions) and `data`/`visual` roles over overviews or untyped fallbacks.
fn select_stac_raster_asset_href<'a>(assets: &[StacAssetCandidate<'a>]) -> Option<&'a str> {
    type AssetRank<'b> = (u8, usize, u8, &'b str);
    let mut best: Option<(AssetRank<'_>, &'a str)> = None;

    for asset in assets {
        if asset.href.is_empty() {
            continue;
        }
        let has_data_role = asset
            .roles
            .iter()
            .any(|r| r.eq_ignore_ascii_case("data") || r.eq_ignore_ascii_case("visual"));
        let has_excluded_role = asset.roles.iter().any(|r| {
            matches!(
                r.to_ascii_lowercase().as_str(),
                "thumbnail" | "metadata" | "graphic"
            )
        });
        let has_overview_role = asset
            .roles
            .iter()
            .any(|r| r.eq_ignore_ascii_case("overview"));

        if has_excluded_role && !has_data_role {
            continue;
        }
        if asset.mime.is_some_and(is_non_raster_mime) {
            continue;
        }
        let has_raster_mime = asset.mime.is_some_and(is_raster_mime);
        let has_raster_ext = is_raster_extension(asset.href);
        let is_raster = has_raster_mime || has_raster_ext;

        if !has_raster_mime && is_non_raster_extension(asset.href) {
            continue;
        }
        if is_non_raster_key(asset.key) && !has_raster_mime && !has_data_role {
            continue;
        }
        if has_overview_role && !has_data_role && !is_raster {
            continue;
        }

        let preferred_pos = DEFAULT_SCENE_ASSET_PRIORITY
            .iter()
            .position(|&p| p == asset.key)
            .unwrap_or(usize::MAX);
        let is_preferred_key = preferred_pos != usize::MAX;

        let tier: u8 = if is_raster && is_preferred_key && (!has_overview_role || has_data_role) {
            0
        } else if is_raster && has_data_role {
            1
        } else if is_raster && !has_overview_role {
            2
        } else if is_raster {
            3
        } else if is_preferred_key || has_data_role {
            4
        } else {
            5
        };

        let mime_rank: u8 = if asset.mime.is_some_and(is_cog_mime) {
            0
        } else if has_raster_mime {
            1
        } else if has_raster_ext {
            2
        } else {
            3
        };

        let key_pos = if tier == 0 || tier == 4 {
            preferred_pos
        } else {
            usize::MAX
        };

        let rank = (tier, key_pos, mime_rank, asset.key);
        if best.is_none_or(|(best_rank, _)| rank < best_rank) {
            best = Some((rank, asset.href));
        }
    }

    best.map(|(_, href)| href)
}

/// Select the canonical primary asset href from `(key, href, optional_mime_type)` entries:
/// 1. First matching key in [`DEFAULT_SCENE_ASSET_PRIORITY`] (raster-first order).
/// 2. First GeoTIFF / `.tif` / `.tiff` asset (preferring rasters over PNG previews such as
///    `rendered_preview`).
/// 3. `"rendered_preview"` fallback if no raster asset exists.
/// 4. First remaining non-empty asset href.
pub(crate) fn select_primary_asset_href<'a>(
    assets: &[(&'a str, &'a str, Option<&'a str>)],
) -> Option<&'a str> {
    for &preferred in DEFAULT_SCENE_ASSET_PRIORITY {
        if let Some(&(_, href, _)) = assets
            .iter()
            .find(|&&(k, h, _)| k == preferred && !h.is_empty())
        {
            return Some(href);
        }
    }
    if let Some(&(_, href, _)) = assets
        .iter()
        .find(|&&(_, h, mt)| !h.is_empty() && is_raster_tiff_asset(h, mt))
    {
        return Some(href);
    }
    if let Some(&(_, href, _)) = assets
        .iter()
        .find(|&&(k, h, _)| k == "rendered_preview" && !h.is_empty())
    {
        return Some(href);
    }
    assets
        .iter()
        .find(|&&(_, h, _)| !h.is_empty())
        .map(|&(_, h, _)| h)
}

impl CatalogScene {
    /// Wrap a single asset URI into a `CatalogScene` under the default `"data"` key.
    pub fn from_single_uri(uri: String) -> Self {
        let mut assets = BTreeMap::new();
        assets.insert("data".to_string(), uri);
        Self {
            id: None,
            collection: None,
            bbox_wgs84: None,
            assets,
        }
    }

    /// Resolve ordered asset hrefs for `requested` asset names.
    ///
    /// When `requested` is empty, returns the highest-priority single asset href.
    /// When `requested` is non-empty, preserves `requested` order and returns `None` if any
    /// requested asset is missing (unless `allow_flat_fallback` is true for flat single-URI
    /// catalogs such as `InMemoryCatalog` / `MosaicJsonCatalog`).
    pub fn resolve_hrefs(
        &self,
        requested: &[String],
        allow_flat_fallback: bool,
    ) -> Option<Vec<String>> {
        if requested.is_empty() {
            return self.primary_href().map(|h| vec![h.to_string()]);
        }
        if allow_flat_fallback && self.assets.len() == 1 && self.assets.contains_key("data") {
            return self.assets.get("data").map(|h| vec![h.clone()]);
        }
        let mut out = Vec::with_capacity(requested.len());
        for name in requested {
            out.push(self.assets.get(name)?.clone());
        }
        Some(out)
    }

    pub fn primary_href(&self) -> Option<&str> {
        let entries: Vec<(&str, &str, Option<&str>)> = self
            .assets
            .iter()
            .map(|(k, h)| (k.as_str(), h.as_str(), None))
            .collect();
        select_primary_asset_href(&entries)
    }
}

/// Dynamic query options passed to [`SceneCatalog::query_scenes_3857_async`].
#[derive(Debug, Clone, Default)]
pub struct CatalogQuery {
    pub bbox_3857: [f64; 4],
    /// Optional exact WGS84 `[west, south, east, north]` (degrees) query bounds.
    ///
    /// When `Some`, catalogs whose native spatial index is in WGS84 (such as
    /// [`crate::geoparquet::GeoparquetCatalog`]) query these bounds directly instead of
    /// reverse-projecting `bbox_3857`, avoiding Web Mercator's `±85.051129°` latitude clamp
    /// on polar requests. Catalogs indexed in EPSG:3857 continue to use `bbox_3857`.
    pub wgs84_bbox: Option<[f64; 4]>,
    pub grid: Option<crate::coverage::SampleGrid>,
    pub assets: Vec<String>,
    pub datetime: Option<String>,
    pub collections: Vec<String>,
    pub filter: Option<String>,
    pub filter_lang: Option<String>,
    pub scan_limit: Option<usize>,
    pub sort_by_datetime: Option<bool>,
    /// Whether the catalog may skip scenes that add no new spatial coverage and
    /// early-exit once the query footprint is 100% covered.
    ///
    /// Only valid for `Selection::First` compositing; must remain `false` for
    /// folding/combining pixel selections (`highest`, `lowest`, `mean`, `median`,
    /// `stdev`, `count`, `lastbandlow`, `lastbandhigh`, etc.) and asset/point queries.
    pub allow_coverage_pruning: bool,
}

pub use crate::datetime::{DatetimeRange, epoch_int_to_ns, parse_iso_datetime_bounds_ns};

/// Pluggable spatial index for mosaic scene lookups.
///
/// Implementations can back this with an in-memory spatial grid ([`InMemoryCatalog`]),
/// a MosaicJSON quadkey index ([`MosaicJsonCatalog`]), an R-tree, or an external STAC /
/// GeoParquet index.
pub trait SceneCatalog: Send + Sync {
    /// Return scene URIs whose bounding box intersects `[min_x, min_y, max_x, max_y]`
    /// (in EPSG:3857 meters), ordered front-to-back (descending priority).
    fn query_bbox_3857(&self, min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> Vec<String>;

    /// Async query variant supporting lazy remote catalogs (e.g. STAC-GeoParquet `#716`) with
    /// optional pixel-coverage early exit via `SampleGrid`.
    fn query_bbox_3857_async<'a>(
        &'a self,
        min_x: f64,
        min_y: f64,
        max_x: f64,
        max_y: f64,
        _grid: Option<crate::coverage::SampleGrid>,
    ) -> std::pin::Pin<
        Box<
            dyn std::future::Future<Output = Result<Vec<String>, crate::CatalogError>>
                + Send
                + 'a,
        >,
    > {
        let out = self.query_bbox_3857(min_x, min_y, max_x, max_y);
        Box::pin(async move { Ok(out) })
    }

    /// Multi-asset, filter-aware async query returning [`CatalogScene`] entries.
    ///
    /// Default blanket implementation wraps [`Self::query_bbox_3857_async`] so existing
    /// `InMemoryCatalog` and `MosaicJsonCatalog` keep their sub-microsecond hot path.
    fn query_scenes_3857_async<'a>(
        &'a self,
        q: &'a CatalogQuery,
    ) -> std::pin::Pin<
        Box<
            dyn std::future::Future<Output = Result<Vec<CatalogScene>, crate::CatalogError>>
                + Send
                + 'a,
        >,
    > {
        Box::pin(async move {
            if q.filter.is_some() || !q.collections.is_empty() {
                return Err(crate::CatalogError::BadRequest(
                    "catalog backend does not support CQL2 / collection filtering".into(),
                ));
            }
            let mut uris = if let Some(ref dt) = q.datetime {
                let range = DatetimeRange::parse(dt)?;
                self.query_bbox_3857_in_datetime_async(
                    q.bbox_3857[0],
                    q.bbox_3857[1],
                    q.bbox_3857[2],
                    q.bbox_3857[3],
                    &range,
                    q.grid,
                )
                .await?
            } else {
                self.query_bbox_3857_async(
                    q.bbox_3857[0],
                    q.bbox_3857[1],
                    q.bbox_3857[2],
                    q.bbox_3857[3],
                    q.grid,
                )
                .await?
            };
            if let Some(limit) = q.scan_limit {
                uris.truncate(limit);
            }
            Ok(uris.into_iter().map(CatalogScene::from_single_uri).collect())
        })
    }

    /// Query scenes whose bounding box intersects `[min_x, min_y, max_x, max_y]` AND whose
    /// acquisition timestamp intersects `range`. Catalogs without per-scene timestamps (e.g.
    /// MosaicJSON) return `Err(CatalogError::BadRequest)` so dual-window differencing fails loud.
    fn query_bbox_3857_in_datetime_async<'a>(
        &'a self,
        _min_x: f64,
        _min_y: f64,
        _max_x: f64,
        _max_y: f64,
        _range: &'a DatetimeRange,
        _grid: Option<crate::coverage::SampleGrid>,
    ) -> std::pin::Pin<
        Box<
            dyn std::future::Future<Output = Result<Vec<String>, crate::CatalogError>>
                + Send
                + 'a,
        >,
    > {
        Box::pin(async move {
            Err(crate::CatalogError::BadRequest(
                "temporal datetime filtering (datetime_a / datetime_b) is not supported by this catalog (use STAC FeatureCollection, GeoParquet, or pgSTAC)"
                    .into(),
            ))
        })
    }

    /// Optional WGS84 `[west, south, east, north]` catalog bounds.
    fn bounds_wgs84(&self) -> Option<[f64; 4]> {
        None
    }

    fn minzoom(&self) -> u8 {
        0
    }

    fn maxzoom(&self) -> u8 {
        24
    }

    fn doc_version(&self) -> &str {
        "1.0.0"
    }

    /// Unique opaque monotonic generation folded into tile-cache keys so reopened or
    /// invalidated catalogs never collide with stale cached tiles or with other catalog instances.
    fn cache_generation(&self) -> u64 {
        0
    }

    fn asset_names(&self) -> Vec<String> {
        Vec::new()
    }

    fn supports_named_assets(&self) -> bool {
        false
    }

    fn info_json(&self) -> serde_json::Value {
        serde_json::json!({
            "bounds": self.bounds_wgs84(),
            "crs": "http://www.opengis.net/def/crs/EPSG/0/4326",
            "minzoom": self.minzoom(),
            "maxzoom": self.maxzoom(),
            "mosaic_tilematrixset": "WebMercatorQuad",
            "mosaic_minzoom": self.minzoom(),
            "mosaic_maxzoom": self.maxzoom(),
            "scenes": self.len(),
        })
    }

    /// Total number of indexed scenes.
    fn len(&self) -> usize;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Convert WGS84 `[min_lon, min_lat, max_lon, max_lat]` (degrees) to EPSG:3857 meters.
pub fn wgs84_bbox_to_3857(bbox: [f64; 4]) -> [f64; 4] {
    let lon_to_x = |lon: f64| -> f64 {
        (lon.clamp(-180.0, 180.0).to_radians() * WEB_MERCATOR_R)
            .clamp(-ORIGIN_SHIFT, ORIGIN_SHIFT)
    };
    let lat_to_y = |lat: f64| -> f64 {
        let clamped = lat.clamp(-WEB_MERCATOR_MAX_LAT, WEB_MERCATOR_MAX_LAT).to_radians();
        ((std::f64::consts::FRAC_PI_4 + clamped * 0.5).tan().ln() * WEB_MERCATOR_R)
            .clamp(-ORIGIN_SHIFT, ORIGIN_SHIFT)
    };
    let (mut w, mut e) = (bbox[0], bbox[2]);
    if w <= e && (e - w) < 360.0 - 1e-9 {
        if w >= 180.0 - 1e-9 && e > 180.0 + 1e-9 {
            w -= 360.0;
            e -= 360.0;
        } else if e <= -180.0 + 1e-9 && w < -180.0 - 1e-9 {
            w += 360.0;
            e += 360.0;
        }
    }
    let (min_x, max_x) = if w > e || w < -180.0 || e > 180.0 {
        // Antimeridian-crossing bbox: cover full WebMercator X span conservatively.
        (-ORIGIN_SHIFT, ORIGIN_SHIFT)
    } else {
        (lon_to_x(w), lon_to_x(e))
    };
    let min_y = lat_to_y(bbox[1]);
    let max_y = lat_to_y(bbox[3]);
    [min_x.min(max_x), min_y.min(max_y), min_x.max(max_x), min_y.max(max_y)]
}

#[inline]
fn cell_range(min_v: f64, max_v: f64, dim: usize) -> (usize, usize) {
    let scale = dim as f64 / WORLD_SPAN;
    let c0 = ((min_v + ORIGIN_SHIFT) * scale).floor() as isize;
    let c1 = ((max_v + ORIGIN_SHIFT) * scale).floor() as isize;
    let max_idx = (dim - 1) as isize;
    (c0.clamp(0, max_idx) as usize, c1.clamp(0, max_idx) as usize)
}

#[inline]
fn bboxes_intersect(a: &[f64; 4], min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> bool {
    cogzilla_raster::bboxes_intersect(*a, [min_x, min_y, max_x, max_y])
}

struct FlatGrid {
    dim: usize,
    offsets: Vec<u32>,
    entries: Vec<u32>,
}

impl FlatGrid {
    fn build(dim: usize, items: &[(u32, [f64; 4])]) -> Self {
        let n_cells = dim * dim;
        let mut counts = vec![0u32; n_cells];
        for &(_, bb) in items {
            let (x0, x1) = cell_range(bb[0], bb[2], dim);
            let (y0, y1) = cell_range(bb[1], bb[3], dim);
            for cy in y0..=y1 {
                let row = cy * dim;
                for cx in x0..=x1 {
                    counts[row + cx] += 1;
                }
            }
        }
        let mut offsets = Vec::with_capacity(n_cells + 1);
        let mut acc = 0u32;
        for &c in &counts {
            offsets.push(acc);
            acc += c;
        }
        offsets.push(acc);

        let mut entries = vec![0u32; acc as usize];
        let mut cursor = offsets[..n_cells].to_vec();
        for &(idx, bb) in items {
            let (x0, x1) = cell_range(bb[0], bb[2], dim);
            let (y0, y1) = cell_range(bb[1], bb[3], dim);
            for cy in y0..=y1 {
                let row = cy * dim;
                for cx in x0..=x1 {
                    let cell = row + cx;
                    let pos = cursor[cell] as usize;
                    entries[pos] = idx;
                    cursor[cell] = (pos + 1) as u32;
                }
            }
        }
        Self {
            dim,
            offsets,
            entries,
        }
    }

    #[inline]
    fn cell_slice(&self, cx: usize, cy: usize) -> &[u32] {
        let cell = cy * self.dim + cx;
        let start = self.offsets[cell] as usize;
        let end = self.offsets[cell + 1] as usize;
        &self.entries[start..end]
    }
}

/// High-speed two-tier CSR spatial grid index in EPSG:3857.
///
/// Scenes are sorted once at construction time by descending `priority`, so scene index
/// `0..len` directly encodes priority order. Small/medium scenes go into a `256×256` fine
/// CSR grid, larger scenes into a `32×32` coarse CSR grid, and global scenes into an
/// overflow list. Typical tile queries touch 1 fine cell + 1 coarse cell in `< 1 µs`.
static NEXT_CACHE_GENERATION: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(1);

/// Allocate a process-wide unique opaque monotonic cache generation (`>= 1`).
pub(crate) fn next_cache_generation() -> u64 {
    NEXT_CACHE_GENERATION.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

type NamedAssetMap = BTreeMap<String, String>;
type TimedAssetEntry = (SceneEntry, Option<(i128, i128)>, Option<NamedAssetMap>);

pub struct InMemoryCatalog {
    uris: Vec<String>,
    named_assets: Vec<Option<NamedAssetMap>>,
    bboxes: Vec<[f64; 4]>,
    datetimes_ns: Vec<Option<(i128, i128)>>,
    fine: FlatGrid,
    coarse: FlatGrid,
    overflow: Vec<u32>,
    instance_id: u64,
}

impl std::fmt::Debug for InMemoryCatalog {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InMemoryCatalog")
            .field("scene_count", &self.uris.len())
            .field("overflow_count", &self.overflow.len())
            .finish_non_exhaustive()
    }
}

use crate::datetime::extract_json_datetime_interval;

/// Map a UTC nanosecond timestamp to an `i64` priority key that preserves full
/// nanosecond ordering for all years `1677..=2262` and strictly outranks `i64::MIN`
/// (used for undated scenes, matching `Option<i128>` ordering in `GeoparquetCatalog`).
#[inline]
fn utc_ns_to_priority(ns: i128) -> i64 {
    ns.clamp((i64::MIN as i128) + 1, i64::MAX as i128) as i64
}

impl InMemoryCatalog {
    pub fn new(entries: Vec<SceneEntry>) -> Self {
        let with_dt = entries.into_iter().map(|e| (e, None)).collect();
        Self::new_with_datetimes(with_dt)
    }

    pub fn new_with_datetimes(entries: Vec<(SceneEntry, Option<(i128, i128)>)>) -> Self {
        let with_assets = entries.into_iter().map(|(e, dt)| (e, dt, None)).collect();
        Self::new_with_datetimes_and_assets(with_assets)
    }

    fn new_with_datetimes_and_assets(mut entries: Vec<TimedAssetEntry>) -> Self {
        // Stable sort by descending priority so ties preserve input order.
        entries.sort_by_key(|(e, _, _)| std::cmp::Reverse(e.priority));

        let mut uris = Vec::with_capacity(entries.len());
        let mut named_assets = Vec::with_capacity(entries.len());
        let mut bboxes = Vec::with_capacity(entries.len());
        let mut datetimes_ns = Vec::with_capacity(entries.len());
        let mut fine_items = Vec::new();
        let mut coarse_items = Vec::new();
        let mut overflow = Vec::new();

        for (i, (e, dt, assets)) in entries.into_iter().enumerate() {
            let idx = i as u32;
            let bb = [
                e.bbox_3857[0].min(e.bbox_3857[2]),
                e.bbox_3857[1].min(e.bbox_3857[3]),
                e.bbox_3857[0].max(e.bbox_3857[2]),
                e.bbox_3857[1].max(e.bbox_3857[3]),
            ];
            uris.push(e.uri);
            named_assets.push(assets);
            bboxes.push(bb);
            datetimes_ns.push(dt);

            let (fx0, fx1) = cell_range(bb[0], bb[2], FINE_DIM);
            let (fy0, fy1) = cell_range(bb[1], bb[3], FINE_DIM);
            if (fx1 - fx0 + 1) * (fy1 - fy0 + 1) <= 16 {
                fine_items.push((idx, bb));
            } else {
                let (cx0, cx1) = cell_range(bb[0], bb[2], COARSE_DIM);
                let (cy0, cy1) = cell_range(bb[1], bb[3], COARSE_DIM);
                if (cx1 - cx0 + 1) * (cy1 - cy0 + 1) <= 16 {
                    coarse_items.push((idx, bb));
                } else {
                    overflow.push(idx);
                }
            }
        }

        let fine = FlatGrid::build(FINE_DIM, &fine_items);
        let coarse = FlatGrid::build(COARSE_DIM, &coarse_items);

        Self {
            uris,
            named_assets,
            bboxes,
            datetimes_ns,
            fine,
            coarse,
            overflow,
            instance_id: next_cache_generation(),
        }
    }

    fn query_hits_3857(&self, min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> Vec<u32> {
        let mut hits: Vec<u32> = Vec::new();

        let (fx0, fx1) = cell_range(min_x, max_x, FINE_DIM);
        let (fy0, fy1) = cell_range(min_y, max_y, FINE_DIM);
        for cy in fy0..=fy1 {
            for cx in fx0..=fx1 {
                for &idx in self.fine.cell_slice(cx, cy) {
                    if bboxes_intersect(&self.bboxes[idx as usize], min_x, min_y, max_x, max_y) {
                        hits.push(idx);
                    }
                }
            }
        }

        let (cx0, cx1) = cell_range(min_x, max_x, COARSE_DIM);
        let (cy0, cy1) = cell_range(min_y, max_y, COARSE_DIM);
        for cy in cy0..=cy1 {
            for cx in cx0..=cx1 {
                for &idx in self.coarse.cell_slice(cx, cy) {
                    if bboxes_intersect(&self.bboxes[idx as usize], min_x, min_y, max_x, max_y) {
                        hits.push(idx);
                    }
                }
            }
        }

        for &idx in &self.overflow {
            if bboxes_intersect(&self.bboxes[idx as usize], min_x, min_y, max_x, max_y) {
                hits.push(idx);
            }
        }

        if hits.len() > 1 {
            hits.sort_unstable();
            hits.dedup();
        }
        hits
    }

    /// Load a catalog from either:
    /// - A STAC `FeatureCollection` JSON (`{"type": "FeatureCollection", "features": [...]}`), or
    /// - A JSON array of objects (`[{"url": "...", "bbox": [minlon, minlat, maxlon, maxlat], "priority": 10}]`).
    ///
    /// For STAC items, `bbox` is WGS84 degrees; if an entry specifies `"bbox_3857"`, it is used directly.
    pub fn from_json_str(json: &str) -> Result<Self, crate::CatalogError> {
        let val: serde_json::Value = serde_json::from_str(json)
            .map_err(|e| crate::CatalogError::InvalidJson(format!("invalid catalog JSON: {e}")))?;
        let mut entries = Vec::new();

        if let Some(arr) = val.as_array() {
            for (i, item) in arr.iter().enumerate() {
                if !item.is_object() {
                    return Err(crate::CatalogError::InvalidJson(format!(
                        "catalog entry {i} must be a JSON object"
                    )));
                }
                let uri = item
                    .get("url")
                    .or_else(|| item.get("uri"))
                    .or_else(|| item.get("href"))
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        crate::CatalogError::InvalidJson(format!(
                            "catalog entry {i} missing url/uri/href"
                        ))
                    })?
                    .to_string();
                let bbox_3857 = parse_entry_bbox_checked(item).map_err(|reason| {
                    crate::CatalogError::InvalidJson(format!("catalog entry {i} {reason}"))
                })?;
                let dt = extract_json_datetime_interval(item);
                let priority = item
                    .get("priority")
                    .and_then(|v| v.as_i64())
                    .or_else(|| dt.map(|(lo, _)| utc_ns_to_priority(lo)))
                    .unwrap_or(i64::MIN);
                entries.push((
                    SceneEntry {
                        uri,
                        bbox_3857,
                        priority,
                    },
                    dt,
                ));
            }
            if entries.is_empty() {
                return Err(crate::CatalogError::InvalidJson(
                    "catalog contains no scenes".into(),
                ));
            }
            return Ok(Self::new_with_datetimes(entries));
        }

        if let Some(features_val) = val.get("features") {
            let features = features_val.as_array().ok_or_else(|| {
                crate::CatalogError::InvalidJson("catalog 'features' must be a JSON array".into())
            })?;
            let mut stac_entries = Vec::with_capacity(features.len());
            for (i, feat) in features.iter().enumerate() {
                if !feat.is_object() {
                    return Err(crate::CatalogError::InvalidJson(format!(
                        "catalog feature {i} must be a JSON object"
                    )));
                }
                let label = format_feature_label(i, feat);
                let bbox_3857 = parse_entry_bbox_checked(feat).map_err(|reason| {
                    crate::CatalogError::InvalidJson(format!("{label} {reason}"))
                })?;
                let uri = extract_stac_feature_uri(feat).ok_or_else(|| {
                    crate::CatalogError::InvalidJson(format!("{label} has no usable raster asset"))
                })?;
                let named = extract_stac_feature_named_assets(feat);
                let dt = extract_json_datetime_interval(feat);
                let priority = feat
                    .get("properties")
                    .and_then(|p| p.get("priority").and_then(|v| v.as_i64()))
                    .or_else(|| dt.map(|(lo, _)| utc_ns_to_priority(lo)))
                    .unwrap_or(i64::MIN);
                stac_entries.push((
                    SceneEntry {
                        uri,
                        bbox_3857,
                        priority,
                    },
                    dt,
                    named,
                ));
            }
            if stac_entries.is_empty() {
                return Err(crate::CatalogError::InvalidJson(
                    "catalog contains no scenes".into(),
                ));
            }
            return Ok(Self::new_with_datetimes_and_assets(stac_entries));
        }

        Err(crate::CatalogError::InvalidJson(
            "expected JSON array or STAC FeatureCollection with 'features'".into(),
        ))
    }

    pub fn from_json_file(path: impl AsRef<Path>) -> Result<Self, crate::CatalogError> {
        let raw = std::fs::read_to_string(path.as_ref()).map_err(|e| {
            crate::CatalogError::Io(cogzilla_io::IoError::Fs(std::io::Error::new(
                e.kind(),
                format!("failed to read catalog {}: {e}", path.as_ref().display()),
            )))
        })?;
        Self::from_json_str(&raw)
    }

    /// Validate that every primary scene URI in this catalog is allowed when loaded from
    /// `parent_uri`. When `parent_uri` is remote, any scene URI resolving to a local path or
    /// `file://` URI is rejected with
    /// [`CatalogError::Io(IoError::Forbidden)`](crate::CatalogError::Io).
    pub fn validate_for_parent_uri(&self, parent_uri: &str) -> Result<(), crate::CatalogError> {
        for u in &self.uris {
            cogzilla_io::check_child_uri_allowed(parent_uri, u, "catalog")?;
        }
        Ok(())
    }

    /// Drop any named asset hrefs disallowed for `parent_uri` (e.g. relative thumbnail or metadata
    /// links in a remote STAC FeatureCollection) so disallowed assets cannot be reached via
    /// `?assets=` without rejecting catalogs whose primary raster URI is valid.
    pub fn retain_allowed_named_assets(&mut self, parent_uri: &str) {
        for map in self.named_assets.iter_mut().flatten() {
            map.retain(|_, u| cogzilla_io::check_child_uri_allowed(parent_uri, u, "catalog").is_ok());
        }
    }
}

impl SceneCatalog for InMemoryCatalog {
    fn query_bbox_3857(&self, min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> Vec<String> {
        self.query_hits_3857(min_x, min_y, max_x, max_y)
            .into_iter()
            .map(|idx| self.uris[idx as usize].clone())
            .collect()
    }

    fn query_bbox_3857_in_datetime_async<'a>(
        &'a self,
        min_x: f64,
        min_y: f64,
        max_x: f64,
        max_y: f64,
        range: &'a DatetimeRange,
        _grid: Option<crate::coverage::SampleGrid>,
    ) -> std::pin::Pin<
        Box<
            dyn std::future::Future<Output = Result<Vec<String>, crate::CatalogError>>
                + Send
                + 'a,
        >,
    > {
        let out: Vec<String> = self
            .query_hits_3857(min_x, min_y, max_x, max_y)
            .into_iter()
            .filter(|&idx| {
                self.datetimes_ns
                    .get(idx as usize)
                    .copied()
                    .flatten()
                    .is_some_and(|iv| range.intersects(iv))
            })
            .map(|idx| self.uris[idx as usize].clone())
            .collect();
        Box::pin(async move { Ok(out) })
    }

    fn query_scenes_3857_async<'a>(
        &'a self,
        q: &'a CatalogQuery,
    ) -> std::pin::Pin<
        Box<
            dyn std::future::Future<Output = Result<Vec<CatalogScene>, crate::CatalogError>>
                + Send
                + 'a,
        >,
    > {
        if q.filter.is_some() || !q.collections.is_empty() {
            return Box::pin(async move {
                Err(crate::CatalogError::BadRequest(
                    "catalog backend does not support CQL2 / collection filtering".into(),
                ))
            });
        }
        let dt_range = match q.datetime.as_deref() {
            Some(dt) => match DatetimeRange::parse(dt) {
                Ok(r) => Some(r),
                Err(e) => {
                    return Box::pin(async move { Err(e) });
                }
            },
            None => None,
        };
        let [min_x, min_y, max_x, max_y] = q.bbox_3857;
        let mut out: Vec<CatalogScene> = self
            .query_hits_3857(min_x, min_y, max_x, max_y)
            .into_iter()
            .filter(|&idx| {
                if let Some(ref range) = dt_range {
                    self.datetimes_ns
                        .get(idx as usize)
                        .copied()
                        .flatten()
                        .is_some_and(|iv| range.intersects(iv))
                } else {
                    true
                }
            })
            .filter_map(|idx| {
                let i = idx as usize;
                if q.assets.is_empty() {
                    return Some(CatalogScene::from_single_uri(self.uris[i].clone()));
                }
                if let Some(assets) = self.named_assets.get(i).and_then(|a| a.as_ref()) {
                    let mut selected = BTreeMap::new();
                    for name in &q.assets {
                        let href = assets.get(name)?;
                        selected.insert(name.clone(), href.clone());
                    }
                    Some(CatalogScene {
                        id: None,
                        collection: None,
                        bbox_wgs84: None,
                        assets: selected,
                    })
                } else {
                    Some(CatalogScene::from_single_uri(self.uris[i].clone()))
                }
            })
            .collect();
        if let Some(limit) = q.scan_limit {
            out.truncate(limit);
        }
        Box::pin(async move { Ok(out) })
    }

    fn bounds_wgs84(&self) -> Option<[f64; 4]> {
        let mut iter = self.bboxes.iter();
        let first = *iter.next()?;
        let mut min_x = first[0];
        let mut min_y = first[1];
        let mut max_x = first[2];
        let mut max_y = first[3];
        for b in iter {
            min_x = min_x.min(b[0]);
            min_y = min_y.min(b[1]);
            max_x = max_x.max(b[2]);
            max_y = max_y.max(b[3]);
        }
        let (w, s) = cogzilla_proj::mercator_to_lonlat_deg(min_x, min_y);
        let (e, n) = cogzilla_proj::mercator_to_lonlat_deg(max_x, max_y);
        if [w, s, e, n].iter().all(|v| v.is_finite()) {
            Some([w, s, e, n])
        } else {
            None
        }
    }

    fn len(&self) -> usize {
        self.uris.len()
    }

    fn cache_generation(&self) -> u64 {
        self.instance_id
    }
}

pub(crate) fn parse_bbox4(v: &serde_json::Value) -> Option<[f64; 4]> {
    cogzilla_parquet::geoparquet::parse_bbox_json(v)
}

fn format_feature_label(i: usize, feat: &serde_json::Value) -> String {
    match feat.get("id") {
        Some(serde_json::Value::String(id)) if !id.is_empty() => {
            format!("catalog feature {i} (id '{id}')")
        }
        Some(serde_json::Value::Number(n)) => format!("catalog feature {i} (id {n})"),
        _ => format!("catalog feature {i}"),
    }
}

struct BboxAcc {
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
    count: usize,
}

impl BboxAcc {
    fn new() -> Self {
        Self {
            min_x: f64::INFINITY,
            min_y: f64::INFINITY,
            max_x: f64::NEG_INFINITY,
            max_y: f64::NEG_INFINITY,
            count: 0,
        }
    }

    fn push_pos(&mut self, v: &serde_json::Value) -> bool {
        let Some(arr) = v.as_array() else {
            return false;
        };
        if arr.len() < 2 {
            return false;
        }
        let (Some(x), Some(y)) = (arr[0].as_f64(), arr[1].as_f64()) else {
            return false;
        };
        if !x.is_finite() || !y.is_finite() {
            return false;
        }
        self.min_x = self.min_x.min(x);
        self.min_y = self.min_y.min(y);
        self.max_x = self.max_x.max(x);
        self.max_y = self.max_y.max(y);
        self.count += 1;
        true
    }

    fn push_positions(&mut self, v: &serde_json::Value) -> bool {
        let Some(arr) = v.as_array() else {
            return false;
        };
        arr.iter().all(|p| self.push_pos(p))
    }

    fn push_position_lists(&mut self, v: &serde_json::Value) -> bool {
        let Some(arr) = v.as_array() else {
            return false;
        };
        arr.iter().all(|l| self.push_positions(l))
    }

    fn push_polygons(&mut self, v: &serde_json::Value) -> bool {
        let Some(arr) = v.as_array() else {
            return false;
        };
        arr.iter().all(|p| self.push_position_lists(p))
    }

    fn finish(self) -> Option<[f64; 4]> {
        (self.count > 0).then_some([self.min_x, self.min_y, self.max_x, self.max_y])
    }
}

fn accumulate_geometry_bbox(geom: &serde_json::Value, acc: &mut BboxAcc, depth: usize) -> bool {
    if depth > 32 {
        return false;
    }
    let Some(obj) = geom.as_object() else {
        return false;
    };
    let Some(ty) = obj.get("type").and_then(|v| v.as_str()) else {
        return false;
    };
    match ty {
        "Point" => obj.get("coordinates").is_some_and(|c| acc.push_pos(c)),
        "MultiPoint" | "LineString" => obj.get("coordinates").is_some_and(|c| acc.push_positions(c)),
        "MultiLineString" | "Polygon" => obj
            .get("coordinates")
            .is_some_and(|c| acc.push_position_lists(c)),
        "MultiPolygon" => obj.get("coordinates").is_some_and(|c| acc.push_polygons(c)),
        "GeometryCollection" => obj
            .get("geometries")
            .and_then(|g| g.as_array())
            .is_some_and(|gs| {
                gs.iter()
                    .all(|g| accumulate_geometry_bbox(g, acc, depth + 1))
            }),
        _ => false,
    }
}

/// Derive a WGS84 `[min_lon, min_lat, max_lon, max_lat]` bounding box from a GeoJSON geometry.
fn geojson_geometry_bbox(geom: &serde_json::Value) -> Option<[f64; 4]> {
    let mut acc = BboxAcc::new();
    if accumulate_geometry_bbox(geom, &mut acc, 0) {
        acc.finish()
    } else {
        None
    }
}

fn parse_entry_bbox_checked(obj: &serde_json::Value) -> Result<[f64; 4], &'static str> {
    if let Some(v) = obj.get("bbox_3857")
        && !v.is_null()
    {
        return parse_bbox4(v).ok_or("has invalid bbox_3857");
    }
    if let Some(v) = obj.get("bbox")
        && !v.is_null()
    {
        let bb = parse_bbox4(v).ok_or("has invalid bbox")?;
        return Ok(wgs84_bbox_to_3857(bb));
    }
    if let Some(geom) = obj.get("geometry")
        && !geom.is_null()
    {
        let bb = geojson_geometry_bbox(geom).ok_or("has invalid geometry")?;
        return Ok(wgs84_bbox_to_3857(bb));
    }
    Err("missing valid bbox, bbox_3857, or geometry")
}

fn extract_stac_feature_uri(feat: &serde_json::Value) -> Option<String> {
    if let Some(u) = feat
        .get("url")
        .or_else(|| feat.get("href"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
    {
        return Some(u.to_string());
    }
    let assets = feat.get("assets")?.as_object()?;
    let entries: Vec<StacAssetCandidate<'_>> = assets
        .iter()
        .filter_map(|(k, v)| {
            let href = v.get("href").and_then(|h| h.as_str())?;
            let mime = v.get("type").and_then(|t| t.as_str());
            let roles = v
                .get("roles")
                .and_then(|r| r.as_array())
                .map(|arr| arr.iter().filter_map(|x| x.as_str()).collect())
                .unwrap_or_default();
            Some(StacAssetCandidate {
                key: k.as_str(),
                href,
                mime,
                roles,
            })
        })
        .collect();
    select_stac_raster_asset_href(&entries).map(str::to_string)
}

/// Extract all named non-empty asset hrefs from a STAC feature's `assets` object so multi-asset
/// JSON `FeatureCollection` catalogs resolve `?assets=<name>` accurately instead of collapsing
/// every item to a single `"data"` href.
fn extract_stac_feature_named_assets(feat: &serde_json::Value) -> Option<BTreeMap<String, String>> {
    let assets = feat.get("assets")?.as_object()?;
    let mut map = BTreeMap::new();
    for (k, v) in assets {
        if let Some(href) = v
            .get("href")
            .and_then(|h| h.as_str())
            .filter(|s| !s.is_empty())
        {
            map.insert(k.clone(), href.to_string());
        }
    }
    (!map.is_empty()).then_some(map)
}

/// Encode an XYZ WebMercator tile `(z, x, y)` into a Bing/Mercantile quadkey string.
pub fn tile_to_quadkey(z: u8, x: u32, y: u32) -> String {
    let mut qk = String::with_capacity(z as usize);
    for i in (1..=z).rev() {
        let mask = 1u32 << (i - 1);
        let mut digit = b'0';
        if (x & mask) != 0 {
            digit += 1;
        }
        if (y & mask) != 0 {
            digit += 2;
        }
        qk.push(digit as char);
    }
    qk
}

/// MosaicJSON 0.0.2 / 0.0.3 quadkey-indexed spatial catalog.
///
/// Implements [`SceneCatalog`] so MosaicJSON documents can be queried through the same
/// spatial catalog interface as STAC and in-memory catalogs.
pub struct MosaicJsonCatalog {
    pub version: String,
    pub doc_version: String,
    pub name: Option<String>,
    pub minzoom: u8,
    pub maxzoom: u8,
    pub quadkey_zoom: u8,
    pub bounds: [f64; 4],
    pub raw_json: serde_json::Value,
    tiles: HashMap<String, Vec<String>, FastHasher>,
    instance_id: u64,
}

impl std::fmt::Debug for MosaicJsonCatalog {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MosaicJsonCatalog")
            .field("version", &self.version)
            .field("doc_version", &self.doc_version)
            .field("name", &self.name)
            .field("minzoom", &self.minzoom)
            .field("maxzoom", &self.maxzoom)
            .field("quadkey_zoom", &self.quadkey_zoom)
            .field("bounds", &self.bounds)
            .field("tile_count", &self.tiles.len())
            .finish_non_exhaustive()
    }
}

fn apply_asset_prefix(prefix: &str, asset: &str) -> String {
    if prefix.is_empty() || asset.starts_with('/') || asset.contains("://") {
        return asset.to_string();
    }
    if prefix.ends_with('/') {
        format!("{prefix}{asset}")
    } else {
        format!("{prefix}/{asset}")
    }
}

impl MosaicJsonCatalog {
    pub fn from_json_str(json: &str) -> Result<Self, crate::CatalogError> {
        let val: serde_json::Value = serde_json::from_str(json)
            .map_err(|e| crate::CatalogError::InvalidJson(format!("invalid MosaicJSON: {e}")))?;
        let version = val
            .get("mosaicjson")
            .and_then(|v| v.as_str())
            .ok_or_else(|| {
                crate::CatalogError::InvalidJson("missing 'mosaicjson' version field".to_string())
            })?
            .to_string();
        let doc_version = val
            .get("version")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("1.0.0")
            .to_string();
        let name = val.get("name").and_then(|v| v.as_str()).map(String::from);
        let asset_prefix = val
            .get("asset_prefix")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let minzoom_u64 = match val.get("minzoom") {
            Some(v) => v.as_u64().ok_or_else(|| {
                crate::CatalogError::InvalidJson(
                    "MosaicJSON 'minzoom' must be a non-negative integer".to_string(),
                )
            })?,
            None => {
                return Err(crate::CatalogError::InvalidJson(
                    "missing required 'minzoom' field in MosaicJSON".to_string(),
                ));
            }
        };
        let maxzoom_u64 = match val.get("maxzoom") {
            Some(v) => v.as_u64().ok_or_else(|| {
                crate::CatalogError::InvalidJson(
                    "MosaicJSON 'maxzoom' must be a non-negative integer".to_string(),
                )
            })?,
            None => {
                return Err(crate::CatalogError::InvalidJson(
                    "missing required 'maxzoom' field in MosaicJSON".to_string(),
                ));
            }
        };
        if minzoom_u64 > 30 {
            return Err(crate::CatalogError::InvalidJson(format!(
                "MosaicJSON minzoom {minzoom_u64} exceeds maximum supported zoom 30"
            )));
        }
        if maxzoom_u64 > 30 {
            return Err(crate::CatalogError::InvalidJson(format!(
                "MosaicJSON maxzoom {maxzoom_u64} exceeds maximum supported zoom 30"
            )));
        }
        if minzoom_u64 > maxzoom_u64 {
            return Err(crate::CatalogError::InvalidJson(format!(
                "MosaicJSON minzoom ({minzoom_u64}) must be <= maxzoom ({maxzoom_u64})"
            )));
        }
        let minzoom = minzoom_u64 as u8;
        let maxzoom = maxzoom_u64 as u8;
        let bounds = match val.get("bounds") {
            None | Some(serde_json::Value::Null) => {
                [-180.0, -WEB_MERCATOR_MAX_LAT, 180.0, WEB_MERCATOR_MAX_LAT]
            }
            Some(v) => {
                let b = parse_bbox4(v).ok_or_else(|| {
                    crate::CatalogError::InvalidJson(
                        "MosaicJSON 'bounds' must be a 4-element finite numeric array [minx, miny, maxx, maxy]"
                            .to_string(),
                    )
                })?;
                if b[0] > b[2] || b[1] > b[3] {
                    return Err(crate::CatalogError::InvalidJson(
                        "MosaicJSON 'bounds' has min > max".to_string(),
                    ));
                }
                b
            }
        };
        let tiles_obj = val
            .get("tiles")
            .and_then(|v| v.as_object())
            .ok_or_else(|| {
                crate::CatalogError::InvalidJson("missing 'tiles' object in MosaicJSON".to_string())
            })?;

        let mut inferred_qk_zoom: Option<usize> = None;
        let mut tiles: HashMap<String, Vec<String>, FastHasher> =
            HashMap::with_capacity_and_hasher(tiles_obj.len(), FastHasher::new());
        for (qk, arr) in tiles_obj {
            if !qk.bytes().all(|b| matches!(b, b'0'..=b'3')) {
                return Err(crate::CatalogError::InvalidJson(format!(
                    "MosaicJSON 'tiles' key '{qk}' is not a valid quadkey (expected digits 0-3)"
                )));
            }
            if inferred_qk_zoom.is_none() {
                inferred_qk_zoom = Some(qk.len());
            }
            let urls = arr.as_array().ok_or_else(|| {
                crate::CatalogError::InvalidJson(format!(
                    "MosaicJSON 'tiles[{qk}]' must be an array of asset URI strings"
                ))
            })?;
            let mut list: Vec<String> = Vec::with_capacity(urls.len());
            for u in urls {
                let s = u.as_str().ok_or_else(|| {
                    crate::CatalogError::InvalidJson(format!(
                        "MosaicJSON 'tiles[{qk}]' entries must be strings"
                    ))
                })?;
                list.push(apply_asset_prefix(asset_prefix, s));
            }
            if !list.is_empty() {
                tiles.insert(qk.clone(), list);
            }
        }
        let raw_qk_zoom = match val.get("quadkey_zoom") {
            None | Some(serde_json::Value::Null) => {
                inferred_qk_zoom.map(|z| z as u64).unwrap_or(minzoom as u64)
            }
            Some(v) => v.as_u64().ok_or_else(|| {
                crate::CatalogError::InvalidJson(
                    "MosaicJSON 'quadkey_zoom' must be a non-negative integer".to_string(),
                )
            })?,
        };
        if raw_qk_zoom > 30 {
            return Err(crate::CatalogError::InvalidJson(format!(
                "MosaicJSON quadkey_zoom {raw_qk_zoom} exceeds maximum supported zoom 30"
            )));
        }
        let quadkey_zoom = raw_qk_zoom as u8;

        Ok(Self {
            version,
            doc_version,
            name,
            minzoom,
            maxzoom,
            quadkey_zoom,
            bounds,
            raw_json: val,
            tiles,
            instance_id: next_cache_generation(),
        })
    }

    pub fn first_asset(&self) -> Option<&str> {
        self.tiles
            .values()
            .flat_map(|v| v.iter())
            .next()
            .map(String::as_str)
    }

    /// Validate that `asset_prefix` (if non-empty) and every scene URL in this MosaicJSON are
    /// allowed when loaded from `parent_uri`. When `parent_uri` is remote, any local path or
    /// `file://` URI is rejected with [`CatalogError::Io(IoError::Forbidden)`](crate::CatalogError::Io).
    pub fn validate_for_parent_uri(&self, parent_uri: &str) -> Result<(), crate::CatalogError> {
        if let Some(prefix) = self.raw_json.get("asset_prefix").and_then(|v| v.as_str())
            && !prefix.is_empty()
        {
            cogzilla_io::check_child_uri_allowed(parent_uri, prefix, "MosaicJSON")?;
        }
        for urls in self.tiles.values() {
            for u in urls {
                cogzilla_io::check_child_uri_allowed(parent_uri, u, "MosaicJSON")?;
            }
        }
        Ok(())
    }

    pub fn info_json(&self) -> serde_json::Value {
        let mut quadkeys: Vec<&String> = self.tiles.keys().collect();
        quadkeys.sort();
        serde_json::json!({
            "bounds": self.bounds,
            "crs": "http://www.opengis.net/def/crs/EPSG/0/4326",
            "name": self.name.as_deref().unwrap_or("mosaic"),
            "quadkeys": quadkeys,
            "mosaic_tilematrixset": "WebMercatorQuad",
            "mosaic_minzoom": self.minzoom,
            "mosaic_maxzoom": self.maxzoom,
            "mosaicjson": self.version,
            "minzoom": self.minzoom,
            "maxzoom": self.maxzoom,
            "quadkey_zoom": self.quadkey_zoom,
            "tiles_count": self.tiles.len(),
        })
    }
}

impl SceneCatalog for MosaicJsonCatalog {
    fn query_bbox_3857(&self, min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> Vec<String> {
        if !min_x.is_finite()
            || !min_y.is_finite()
            || !max_x.is_finite()
            || !max_y.is_finite()
            || min_x > max_x
            || min_y > max_y
        {
            return Vec::new();
        }
        let qz = self.quadkey_zoom;
        let n = (1u64 << qz) as f64;
        let tile_span = WORLD_SPAN / n;
        // Shrink slightly inward so adjacent-tile shared edges don't pull neighboring quadkeys,
        // while still allowing degenerate point queries (`min_x == max_x && min_y == max_y`).
        let min_span = (max_x - min_x).min(max_y - min_y);
        let eps = if min_span > 0.0 {
            (min_span * 1e-6).max(1e-6).min(min_span * 0.25)
        } else {
            0.0
        };
        let max_idx = (1i64 << qz) - 1;
        let x0 = if min_x == max_x && (ORIGIN_SHIFT - 1e-6..=ORIGIN_SHIFT + 1e-6).contains(&min_x) {
            max_idx
        } else {
            (((min_x + eps) + ORIGIN_SHIFT) / tile_span).floor() as i64
        };
        let x1 = if min_x == max_x && (ORIGIN_SHIFT - 1e-6..=ORIGIN_SHIFT + 1e-6).contains(&min_x) {
            max_idx
        } else {
            (((max_x - eps) + ORIGIN_SHIFT) / tile_span).floor() as i64
        };
        // WebMercator Y increases northwards while XYZ tile y increases southwards.
        let y0 = if min_y == max_y && (-ORIGIN_SHIFT - 1e-6..=-ORIGIN_SHIFT + 1e-6).contains(&min_y) {
            max_idx
        } else {
            ((ORIGIN_SHIFT - (max_y - eps)) / tile_span).floor() as i64
        };
        let y1 = if min_y == max_y && (-ORIGIN_SHIFT - 1e-6..=-ORIGIN_SHIFT + 1e-6).contains(&min_y) {
            max_idx
        } else {
            ((ORIGIN_SHIFT - (min_y + eps)) / tile_span).floor() as i64
        };
        if x1 < 0 || x0 > max_idx || y1 < 0 || y0 > max_idx || x0 > x1 || y0 > y1 {
            return Vec::new();
        }
        let cx0 = x0.clamp(0, max_idx) as u32;
        let cx1 = x1.clamp(0, max_idx) as u32;
        let cy0 = y0.clamp(0, max_idx) as u32;
        let cy1 = y1.clamp(0, max_idx) as u32;
        if cx0 > cx1 || cy0 > cy1 {
            return Vec::new();
        }

        // Fast path: single quadkey hit (all requests at z >= quadkey_zoom)
        if cx0 == cx1 && cy0 == cy1 {
            let qk = tile_to_quadkey(qz, cx0, cy0);
            return self.tiles.get(&qk).cloned().unwrap_or_default();
        }

        // Low-zoom overview request: cap scan to avoid pathological zoom-0 fan-out
        let span_tiles = (cx1 - cx0 + 1) as u64 * (cy1 - cy0 + 1) as u64;
        let mut out = Vec::new();
        let mut seen: HashSet<&str, FastHasher> = HashSet::with_hasher(FastHasher::new());
        if span_tiles <= 4096 {
            for ty in cy0..=cy1 {
                for tx in cx0..=cx1 {
                    let qk = tile_to_quadkey(qz, tx, ty);
                    if let Some(urls) = self.tiles.get(&qk) {
                        for u in urls {
                            if seen.insert(u.as_str()) {
                                out.push(u.clone());
                            }
                        }
                    }
                }
            }
        } else {
            // Very zoomed-out request: iterate indexed quadkeys directly, filtering each key's
            // decoded (tx, ty) against (cx0..=cx1, cy0..=cy1) so out-of-bbox scenes are excluded.
            let mut matched: Vec<(&str, &Vec<String>)> = self
                .tiles
                .iter()
                .filter_map(|(qk, urls)| {
                    if qk.len() != qz as usize {
                        return None;
                    }
                    let (tx, ty) = quadkey_to_tile(qk)?;
                    if tx >= cx0 && tx <= cx1 && ty >= cy0 && ty <= cy1 {
                        Some((qk.as_str(), urls))
                    } else {
                        None
                    }
                })
                .collect();
            matched.sort_unstable_by_key(|(qk, _)| *qk);
            for (_, urls) in matched {
                for u in urls {
                    if seen.insert(u.as_str()) {
                        out.push(u.clone());
                    }
                }
            }
        }
        out
    }

    fn bounds_wgs84(&self) -> Option<[f64; 4]> {
        if self.bounds.iter().all(|v| v.is_finite()) && self.bounds[0] < self.bounds[2] && self.bounds[1] < self.bounds[3] {
            Some(self.bounds)
        } else {
            None
        }
    }

    fn minzoom(&self) -> u8 {
        self.minzoom
    }

    fn maxzoom(&self) -> u8 {
        self.maxzoom
    }

    fn doc_version(&self) -> &str {
        &self.doc_version
    }

    fn info_json(&self) -> serde_json::Value {
        MosaicJsonCatalog::info_json(self)
    }

    fn len(&self) -> usize {
        self.tiles.len()
    }

    fn cache_generation(&self) -> u64 {
        self.instance_id
    }
}

/// Decode a Bing/MosaicJSON quadkey string into `(tx, ty)`.
fn quadkey_to_tile(qk: &str) -> Option<(u32, u32)> {
    if qk.len() > 30 {
        return None;
    }
    let mut tx = 0u32;
    let mut ty = 0u32;
    for b in qk.bytes() {
        tx <<= 1;
        ty <<= 1;
        match b {
            b'0' => {}
            b'1' => tx |= 1,
            b'2' => ty |= 1,
            b'3' => {
                tx |= 1;
                ty |= 1;
            }
            _ => return None,
        }
    }
    Some((tx, ty))
}

/// Auto-detect and parse any supported catalog JSON format:
/// 1. MosaicJSON (`{"mosaicjson": ..., "tiles": {...}}`)
/// 2. STAC `FeatureCollection` (`{"features": [...]}`)
/// 3. Simple JSON array (`[{"url": ..., "bbox": [...]}]`)
pub fn load_catalog_json_str(json: &str) -> Result<Arc<dyn SceneCatalog>, crate::CatalogError> {
    let val: serde_json::Value = serde_json::from_str(json)
        .map_err(|e| crate::CatalogError::InvalidJson(format!("invalid catalog JSON: {e}")))?;
    if val.get("mosaicjson").is_some() && val.get("tiles").is_some() {
        return Ok(Arc::new(MosaicJsonCatalog::from_json_str(json)?));
    }
    Ok(Arc::new(InMemoryCatalog::from_json_str(json)?))
}

/// Like [`load_catalog_json_str`], additionally enforcing that a remote `parent_uri` never
/// references local filesystem paths or `file://` URIs (returning
/// [`CatalogError::Io(IoError::Forbidden)`](crate::CatalogError::Io)) and honoring
/// `COGZILLA_ALLOWED_URL_PREFIXES`.
pub fn load_catalog_json_str_for_uri(
    json: &str,
    parent_uri: &str,
) -> Result<Arc<dyn SceneCatalog>, crate::CatalogError> {
    let val: serde_json::Value = serde_json::from_str(json)
        .map_err(|e| crate::CatalogError::InvalidJson(format!("invalid catalog JSON: {e}")))?;
    if val.get("mosaicjson").is_some() && val.get("tiles").is_some() {
        let cat = MosaicJsonCatalog::from_json_str(json)?;
        cat.validate_for_parent_uri(parent_uri)?;
        return Ok(Arc::new(cat));
    }
    let mut cat = InMemoryCatalog::from_json_str(json)?;
    cat.validate_for_parent_uri(parent_uri)?;
    cat.retain_allowed_named_assets(parent_uri);
    Ok(Arc::new(cat))
}

pub fn load_catalog_json_file(
    path: impl AsRef<Path>,
) -> Result<Arc<dyn SceneCatalog>, crate::CatalogError> {
    let raw_bytes = std::fs::read(path.as_ref()).map_err(|e| {
        crate::CatalogError::Io(cogzilla_io::IoError::Fs(std::io::Error::new(
            e.kind(),
            format!("failed to read catalog {}: {e}", path.as_ref().display()),
        )))
    })?;
    let json_bytes = if raw_bytes.len() >= 2 && raw_bytes[0] == 0x1f && raw_bytes[1] == 0x8b {
        cogzilla_codec::decompress_gzip_limited(&raw_bytes, 64 * 1024 * 1024)?
    } else {
        raw_bytes
    };
    let raw = String::from_utf8(json_bytes).map_err(|e| {
        crate::CatalogError::InvalidJson(format!(
            "catalog {} is not valid UTF-8: {e}",
            path.as_ref().display()
        ))
    })?;
    load_catalog_json_str(&raw)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_proj::{TileCoord, tile_bounds_3857};
    use std::time::Instant;

    #[test]
    fn spatial_index_prunes_100k_scenes_in_microseconds_and_preserves_priority() {
        // Generate 100,000 scenes scattered uniformly across the globe (~20km x 20km footprints)
        // plus 3 overlapping target scenes at SF Bay with distinct priorities.
        let mut entries = Vec::with_capacity(100_003);
        let mut seed: u64 = 0x1234_5678_9abc_def0;
        let next_f64 = |s: &mut u64| -> f64 {
            *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((*s >> 11) as f64) / ((1u64 << 53) as f64)
        };
        for i in 0..100_000usize {
            let x = (next_f64(&mut seed) * 2.0 - 1.0) * (ORIGIN_SHIFT * 0.95);
            let y = (next_f64(&mut seed) * 2.0 - 1.0) * (ORIGIN_SHIFT * 0.95);
            entries.push(SceneEntry {
                uri: format!("s3://bucket/scene_{i}.tif"),
                bbox_3857: [x, y, x + 20_000.0, y + 20_000.0],
                priority: i as i64,
            });
        }
        // SF Bay tile z=12, x=655, y=1583
        let target_tile = TileCoord { z: 12, x: 655, y: 1583 };
        let (tx0, ty0, tx1, ty1) = tile_bounds_3857(target_tile);
        entries.push(SceneEntry {
            uri: "s3://bucket/sf_low.tif".into(),
            bbox_3857: [tx0 - 1000.0, ty0 - 1000.0, tx1 + 1000.0, ty1 + 1000.0],
            priority: 1_000_000,
        });
        entries.push(SceneEntry {
            uri: "s3://bucket/sf_high.tif".into(),
            bbox_3857: [tx0 - 500.0, ty0 - 500.0, tx1 + 500.0, ty1 + 500.0],
            priority: 3_000_000,
        });
        entries.push(SceneEntry {
            uri: "s3://bucket/sf_mid.tif".into(),
            bbox_3857: [tx0 - 2000.0, ty0 - 2000.0, tx1 + 2000.0, ty1 + 2000.0],
            priority: 2_000_000,
        });

        let cat = InMemoryCatalog::new(entries);
        assert_eq!(cat.len(), 100_003);

        let hits = cat.query_bbox_3857(tx0, ty0, tx1, ty1);
        assert!(hits.len() >= 3);
        assert_eq!(hits[0], "s3://bucket/sf_high.tif");
        assert_eq!(hits[1], "s3://bucket/sf_mid.tif");
        assert_eq!(hits[2], "s3://bucket/sf_low.tif");

        // Measure 1,000 queries to verify sub-microsecond / single-digit-microsecond latency.
        let t0 = Instant::now();
        let mut total_hits = 0usize;
        for _ in 0..1_000 {
            total_hits += cat.query_bbox_3857(tx0, ty0, tx1, ty1).len();
        }
        let elapsed = t0.elapsed();
        assert!(total_hits >= 3_000);
        let avg_us = elapsed.as_secs_f64() * 1e6 / 1_000.0;
        eprintln!("InMemoryCatalog 100k-scene query avg: {avg_us:.3} µs");
        assert!(avg_us < 50.0, "expected fast spatial query, got {avg_us:.2} µs");
    }

    #[test]
    fn loads_stac_feature_collection_and_orders_by_datetime() {
        let json = r#"{
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "bbox": [-122.6, 37.6, -122.2, 37.9],
                    "properties": { "datetime": "2024-01-15T10:00:00Z" },
                    "assets": { "visual": { "href": "/old.tif" } }
                },
                {
                    "type": "Feature",
                    "bbox": [-122.6, 37.6, -122.2, 37.9],
                    "properties": { "datetime": "2025-06-20T18:30:00Z" },
                    "assets": { "visual": { "href": "/new.tif" } }
                }
            ]
        }"#;
        let cat = InMemoryCatalog::from_json_str(json).unwrap();
        assert_eq!(cat.len(), 2);
        let bb = wgs84_bbox_to_3857([-122.45, 37.75, -122.40, 37.78]);
        let hits = cat.query_bbox_3857(bb[0], bb[1], bb[2], bb[3]);
        assert_eq!(hits, vec!["/new.tif".to_string(), "/old.tif".to_string()]);
    }

    #[test]
    fn mosaicjson_quadkey_lookup_and_autodetect() {
        let tile = TileCoord { z: 12, x: 655, y: 1583 };
        let qk = tile_to_quadkey(12, 655, 1583);
        assert_eq!(qk.len(), 12);
        let json = serde_json::json!({
            "mosaicjson": "0.0.3",
            "minzoom": 10,
            "maxzoom": 16,
            "quadkey_zoom": 12,
            "bounds": [-123.0, 37.0, -122.0, 38.0],
            "tiles": {
                qk: ["/front.tif", "/back.tif"]
            }
        })
        .to_string();

        let cat = load_catalog_json_str(&json).unwrap();
        assert_eq!(cat.len(), 1);
        // Exact z=12 match
        let (x0, y0, x1, y1) = tile_bounds_3857(tile);
        assert_eq!(
            cat.query_bbox_3857(x0, y0, x1, y1),
            vec!["/front.tif".to_string(), "/back.tif".to_string()]
        );
        // Child z=13 tile inside z=12 quadkey also hits!
        let (cx0, cy0, cx1, cy1) = tile_bounds_3857(TileCoord {
            z: 13,
            x: 655 * 2,
            y: 1583 * 2,
        });
        assert_eq!(
            cat.query_bbox_3857(cx0, cy0, cx1, cy1),
            vec!["/front.tif".to_string(), "/back.tif".to_string()]
        );
        // Unrelated tile returns empty
        let (ox0, oy0, ox1, oy1) = tile_bounds_3857(TileCoord { z: 12, x: 10, y: 10 });
        assert!(cat.query_bbox_3857(ox0, oy0, ox1, oy1).is_empty());

        // Global z=0 MosaicJSON must still match degenerate point queries on +180° / -85.0511° edges
        let global_json = serde_json::json!({
            "mosaicjson": "0.0.3",
            "minzoom": 0,
            "maxzoom": 4,
            "quadkey_zoom": 0,
            "bounds": [-180.0, -85.05112878, 180.0, 85.05112878],
            "tiles": { "": ["/world.tif"] }
        })
        .to_string();
        let gcat = MosaicJsonCatalog::from_json_str(&global_json).unwrap();
        assert_eq!(
            gcat.query_bbox_3857(ORIGIN_SHIFT, 0.0, ORIGIN_SHIFT, 0.0),
            vec!["/world.tif".to_string()]
        );
        assert_eq!(
            gcat.query_bbox_3857(0.0, -ORIGIN_SHIFT, 0.0, -ORIGIN_SHIFT),
            vec!["/world.tif".to_string()]
        );

        // Audit #70 #3: wholly-shifted 0..360 regional bbox (CONUS [235, 25, 295, 50]) must
        // normalize to [-125, 25, -65, 50] instead of expanding to full-world [-ORIGIN_SHIFT, +ORIGIN_SHIFT].
        let conus = wgs84_bbox_to_3857([235.0, 25.0, 295.0, 50.0]);
        let conus_norm = wgs84_bbox_to_3857([-125.0, 25.0, -65.0, 50.0]);
        for i in 0..4 {
            assert!((conus[i] - conus_norm[i]).abs() < 1e-6);
        }

        // Audit #70 #8: signed GeoTIFF URL with query string beats non-raster .xml/.png assets
        let feat = serde_json::json!({
            "type": "Feature",
            "assets": {
                "a_metadata": { "href": "https://example.com/meta.xml", "type": "application/xml" },
                "z_band": {
                    "href": "https://pc.example.com/B08.tif?se=2026-01-01&sig=abc",
                    "type": "image/tiff; application=geotiff; profile=cloud-optimized"
                }
            }
        });
        assert_eq!(
            extract_stac_feature_uri(&feat).as_deref(),
            Some("https://pc.example.com/B08.tif?se=2026-01-01&sig=abc")
        );

        // Audit #102: strict MosaicJSON schema validation rejects invalid zooms, bounds, and tiles
        for bad in [
            r#"{"mosaicjson":"0.0.3","maxzoom":5,"tiles":{}}"#,
            r#"{"mosaicjson":"0.0.3","minzoom":256,"maxzoom":5,"tiles":{}}"#,
            r#"{"mosaicjson":"0.0.3","minzoom":8,"maxzoom":4,"tiles":{}}"#,
            r#"{"mosaicjson":"0.0.3","minzoom":0,"maxzoom":5,"bounds":"bad","tiles":{}}"#,
            r#"{"mosaicjson":"0.0.3","minzoom":0,"maxzoom":5,"tiles":{"xyz":["/a.tif"]}}"#,
            r#"{"mosaicjson":"0.0.3","minzoom":0,"maxzoom":5,"tiles":{"0123":123}}"#,
        ] {
            assert!(
                MosaicJsonCatalog::from_json_str(bad).is_err(),
                "expected invalid MosaicJSON to be rejected: {bad}"
            );
        }
    }

    #[test]
    fn catalog_bounds_wgs84_returns_union_for_in_memory_and_mosaicjson() {
        let empty = InMemoryCatalog::new(vec![]);
        assert_eq!(empty.bounds_wgs84(), None);

        let cat = InMemoryCatalog::new(vec![
            SceneEntry {
                uri: "a.tif".into(),
                bbox_3857: wgs84_bbox_to_3857([-122.5, 37.5, -122.1, 38.0]),
                priority: 1,
            },
            SceneEntry {
                uri: "b.tif".into(),
                bbox_3857: wgs84_bbox_to_3857([-122.4, 37.4, -122.0, 37.9]),
                priority: 2,
            },
        ]);
        let b = cat.bounds_wgs84().expect("non-empty catalog must return bounds");
        assert!((b[0] - (-122.5)).abs() < 1e-5);
        assert!((b[1] - 37.4).abs() < 1e-5);
        assert!((b[2] - (-122.0)).abs() < 1e-5);
        assert!((b[3] - 38.0).abs() < 1e-5);

        let mj = MosaicJsonCatalog::from_json_str(
            r#"{"mosaicjson":"0.0.3","minzoom":8,"maxzoom":12,"bounds":[-122.5,37.5,-122.0,38.0],"tiles":{"02301020":["a.tif"]}}"#,
        )
        .unwrap();
        assert_eq!(mj.bounds_wgs84(), Some([-122.5, 37.5, -122.0, 38.0]));
    }

    #[tokio::test]
    async fn datetime_range_and_in_memory_catalog_temporal_filtering() {
        // Closed/open intervals, timezone offsets, and leap-day boundaries
        let r_june = DatetimeRange::parse("2024-06-01/2024-06-30").unwrap();
        let r_utc_equiv = DatetimeRange::parse("2024-06-01T00:00:00Z/2024-06-30T23:59:59.999999999Z").unwrap();
        assert_eq!(r_june.normalized_key(), r_utc_equiv.normalized_key());

        let t_tz = parse_iso_datetime_bounds_ns("2024-06-01T02:00:00+02:00").unwrap();
        let t_z = parse_iso_datetime_bounds_ns("2024-06-01T00:00:00Z").unwrap();
        assert_eq!(t_tz, t_z);

        let r_open_end = DatetimeRange::parse("2024-08-01/..").unwrap();
        assert!(r_open_end.start_ns.is_some() && r_open_end.end_ns.is_none());
        assert!(DatetimeRange::parse("../..").is_err());

        let fc = r#"{
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "bbox": [-122.5, 37.5, -122.1, 37.9],
                    "properties": { "datetime": "2024-06-15T12:00:00Z" },
                    "assets": { "visual": { "href": "/june.tif" } }
                },
                {
                    "type": "Feature",
                    "bbox": [-122.5, 37.5, -122.1, 37.9],
                    "properties": { "datetime": "2024-09-15T12:00:00Z" },
                    "assets": { "visual": { "href": "/sept.tif" } }
                }
            ]
        }"#;
        let cat = InMemoryCatalog::from_json_str(fc).unwrap();
        let bb = wgs84_bbox_to_3857([-122.4, 37.6, -122.2, 37.8]);
        let hits_june = cat
            .query_bbox_3857_in_datetime_async(bb[0], bb[1], bb[2], bb[3], &r_june, None)
            .await
            .unwrap();
        assert_eq!(hits_june, vec!["/june.tif".to_string()]);
        let hits_open = cat
            .query_bbox_3857_in_datetime_async(bb[0], bb[1], bb[2], bb[3], &r_open_end, None)
            .await
            .unwrap();
        assert_eq!(hits_open, vec!["/sept.tif".to_string()]);

        // MosaicJSON lacks per-scene timestamps and must fail loud
        let mj = MosaicJsonCatalog::from_json_str(
            r#"{"mosaicjson":"0.0.3","minzoom":8,"maxzoom":12,"bounds":[-122.5,37.5,-122.0,38.0],"tiles":{"02301020":["a.tif"]}}"#,
        )
        .unwrap();
        assert!(
            mj.query_bbox_3857_in_datetime_async(bb[0], bb[1], bb[2], bb[3], &r_june, None)
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn query_scenes_rejects_unsupported_filters_and_applies_datetime() {
        let fc = r#"{
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "bbox": [-122.5, 37.5, -122.1, 37.9],
                    "properties": { "datetime": "2024-06-15T12:00:00Z" },
                    "assets": { "visual": { "href": "/june.tif" } }
                },
                {
                    "type": "Feature",
                    "bbox": [-122.5, 37.5, -122.1, 37.9],
                    "properties": { "datetime": "2024-09-15T12:00:00Z" },
                    "assets": { "visual": { "href": "/sept.tif" } }
                }
            ]
        }"#;
        let mem_cat = InMemoryCatalog::from_json_str(fc).unwrap();
        let mj_cat = MosaicJsonCatalog::from_json_str(
            r#"{"mosaicjson":"0.0.3","minzoom":8,"maxzoom":12,"bounds":[-122.5,37.5,-122.0,38.0],"tiles":{"02301020":["a.tif"]}}"#,
        )
        .unwrap();
        let bb = wgs84_bbox_to_3857([-122.4, 37.6, -122.2, 37.8]);

        // CQL2 filter must fail loudly instead of silently returning all scenes
        let q_cql2 = CatalogQuery {
            bbox_3857: bb,
            filter: Some("eo:cloud_cover < 10".into()),
            ..Default::default()
        };
        assert!(matches!(
            mem_cat.query_scenes_3857_async(&q_cql2).await,
            Err(crate::CatalogError::BadRequest(_))
        ));
        assert!(matches!(
            mj_cat.query_scenes_3857_async(&q_cql2).await,
            Err(crate::CatalogError::BadRequest(_))
        ));

        // Collection filter must fail loudly instead of silently returning all scenes
        let q_col = CatalogQuery {
            bbox_3857: bb,
            collections: vec!["sentinel-2-l2a".into()],
            ..Default::default()
        };
        assert!(matches!(
            mem_cat.query_scenes_3857_async(&q_col).await,
            Err(crate::CatalogError::BadRequest(_))
        ));
        assert!(matches!(
            mj_cat.query_scenes_3857_async(&q_col).await,
            Err(crate::CatalogError::BadRequest(_))
        ));

        // Datetime filter on InMemoryCatalog filters by scene timestamp instead of being ignored
        let q_dt = CatalogQuery {
            bbox_3857: bb,
            datetime: Some("2024-06-01/2024-06-30".into()),
            ..Default::default()
        };
        let june_scenes = mem_cat.query_scenes_3857_async(&q_dt).await.unwrap();
        assert_eq!(june_scenes.len(), 1);
        assert_eq!(june_scenes[0].primary_href(), Some("/june.tif"));

        // Datetime filter on MosaicJsonCatalog fails loudly
        assert!(matches!(
            mj_cat.query_scenes_3857_async(&q_dt).await,
            Err(crate::CatalogError::BadRequest(_))
        ));
    }

    #[test]
    fn catalogs_implement_debug() {
        let mem_cat = InMemoryCatalog::new(vec![SceneEntry {
            uri: "/scene.tif".into(),
            bbox_3857: [-100.0, -100.0, 100.0, 100.0],
            priority: 1,
        }]);
        let mem_dbg = format!("{mem_cat:?}");
        assert!(mem_dbg.contains("InMemoryCatalog"));
        assert!(mem_dbg.contains("scene_count: 1"));

        let mj_json = r#"{
            "mosaicjson": "0.0.3",
            "version": "1.0.0",
            "name": "test-mosaic",
            "minzoom": 0,
            "maxzoom": 12,
            "quadkey_zoom": 4,
            "bounds": [-180.0, -85.0, 180.0, 85.0],
            "tiles": { "0000": ["/scene.tif"] }
        }"#;
        let mj_cat = MosaicJsonCatalog::from_json_str(mj_json).unwrap();
        let mj_dbg = format!("{mj_cat:?}");
        assert!(mj_dbg.contains("MosaicJsonCatalog"));
        assert!(mj_dbg.contains("test-mosaic"));
        assert!(mj_dbg.contains("tile_count: 1"));
    }

    #[test]
    fn remote_mosaicjson_and_catalog_reject_local_file_targets() {
        let mj_local_scene = r#"{
            "mosaicjson": "0.0.3",
            "minzoom": 0,
            "maxzoom": 12,
            "quadkey_zoom": 4,
            "tiles": { "0000": ["file:///data/private.tif"] }
        }"#;
        let err = load_catalog_json_str_for_uri(mj_local_scene, "https://evil.example/mosaic.json")
            .err()
            .expect("remote MosaicJSON pointing at file:// must fail");
        assert!(
            matches!(err, crate::CatalogError::Io(cogzilla_io::IoError::Forbidden(_))),
            "{err:?}"
        );
        // Same MosaicJSON loaded from a local file is allowed.
        load_catalog_json_str_for_uri(mj_local_scene, "/data/mosaic.json").unwrap();

        // Remote MosaicJSON using local asset_prefix is rejected.
        let mj_local_prefix = r#"{
            "mosaicjson": "0.0.3",
            "minzoom": 0,
            "maxzoom": 12,
            "quadkey_zoom": 4,
            "asset_prefix": "/data/private",
            "tiles": { "0000": ["secret.tif"] }
        }"#;
        let err = load_catalog_json_str_for_uri(mj_local_prefix, "s3://bucket/mosaic.json")
            .err()
            .expect("remote MosaicJSON with local asset_prefix must fail");
        assert!(
            matches!(err, crate::CatalogError::Io(cogzilla_io::IoError::Forbidden(_))),
            "{err:?}"
        );

        // Remote STAC FeatureCollection catalog pointing at file:// is rejected.
        let fc_local = r#"{
            "type": "FeatureCollection",
            "features": [{
                "type": "Feature",
                "bbox": [-10.0, -10.0, 10.0, 10.0],
                "assets": { "visual": { "href": "file:///data/private.tif" } }
            }]
        }"#;
        let err = load_catalog_json_str_for_uri(fc_local, "https://stac.example/search")
            .err()
            .expect("remote STAC FeatureCollection pointing at file:// must fail");
        assert!(
            matches!(err, crate::CatalogError::Io(cogzilla_io::IoError::Forbidden(_))),
            "{err:?}"
        );
        // Local catalog pointing at local file is allowed.
        load_catalog_json_str_for_uri(fc_local, "/data/catalog.json").unwrap();

        // Remote catalog pointing at remote assets succeeds.
        let fc_remote = r#"{
            "type": "FeatureCollection",
            "features": [{
                "type": "Feature",
                "bbox": [-10.0, -10.0, 10.0, 10.0],
                "assets": { "visual": { "href": "https://cdn.example/scene.tif" } }
            }]
        }"#;
        load_catalog_json_str_for_uri(fc_remote, "https://stac.example/search").unwrap();
    }

    #[test]
    fn feature_collection_derives_bbox_from_all_geojson_geometry_types() {
        let cases: &[(&str, serde_json::Value, [f64; 4])] = &[
            (
                "point",
                serde_json::json!({ "type": "Point", "coordinates": [-122.4, 37.8, 15.0] }),
                [-122.4, 37.8, -122.4, 37.8],
            ),
            (
                "multipoint",
                serde_json::json!({ "type": "MultiPoint", "coordinates": [[-122.5, 37.5], [-122.1, 37.9]] }),
                [-122.5, 37.5, -122.1, 37.9],
            ),
            (
                "linestring",
                serde_json::json!({ "type": "LineString", "coordinates": [[-122.6, 37.4], [-122.0, 38.0]] }),
                [-122.6, 37.4, -122.0, 38.0],
            ),
            (
                "multilinestring",
                serde_json::json!({
                    "type": "MultiLineString",
                    "coordinates": [[[-123.0, 37.0], [-122.5, 37.5]], [[-122.2, 37.8], [-121.8, 38.2]]]
                }),
                [-123.0, 37.0, -121.8, 38.2],
            ),
            (
                "polygon",
                serde_json::json!({
                    "type": "Polygon",
                    "coordinates": [[[-122.5, 37.5], [-122.1, 37.5], [-122.1, 37.9], [-122.5, 37.9], [-122.5, 37.5]]]
                }),
                [-122.5, 37.5, -122.1, 37.9],
            ),
            (
                "multipolygon",
                serde_json::json!({
                    "type": "MultiPolygon",
                    "coordinates": [
                        [[[-122.5, 37.5], [-122.3, 37.5], [-122.3, 37.7], [-122.5, 37.5]]],
                        [[[-122.2, 37.8], [-121.9, 37.8], [-121.9, 38.1], [-122.2, 37.8]]]
                    ]
                }),
                [-122.5, 37.5, -121.9, 38.1],
            ),
            (
                "geometrycollection",
                serde_json::json!({
                    "type": "GeometryCollection",
                    "geometries": [
                        { "type": "Point", "coordinates": [-123.5, 36.5] },
                        {
                            "type": "Polygon",
                            "coordinates": [[[-122.5, 37.5], [-122.0, 37.5], [-122.0, 38.5], [-122.5, 37.5]]]
                        }
                    ]
                }),
                [-123.5, 36.5, -122.0, 38.5],
            ),
        ];

        for (name, geom, expected_wgs84) in cases {
            let fc = serde_json::json!({
                "type": "FeatureCollection",
                "features": [{
                    "type": "Feature",
                    "id": name,
                    "geometry": geom,
                    "assets": {
                        "data": {
                            "href": format!("https://cdn.example/{name}.tif"),
                            "type": "image/tiff; application=geotiff"
                        }
                    }
                }]
            })
            .to_string();
            let cat = InMemoryCatalog::from_json_str(&fc)
                .unwrap_or_else(|e| panic!("geometry '{name}' should derive bbox: {e}"));
            assert_eq!(cat.len(), 1);
            let b = cat.bounds_wgs84().expect("derived bounds");
            for i in 0..4 {
                assert!(
                    (b[i] - expected_wgs84[i]).abs() < 1e-4,
                    "{name}: axis {i} expected {} got {}",
                    expected_wgs84[i],
                    b[i]
                );
            }
        }

        // Explicit null bbox also falls back to geometry.
        let fc_null_bbox = serde_json::json!({
            "type": "FeatureCollection",
            "features": [{
                "type": "Feature",
                "id": "null-bbox",
                "bbox": null,
                "geometry": { "type": "Point", "coordinates": [-122.4, 37.8] },
                "assets": { "visual": { "href": "/scene.tif" } }
            }]
        })
        .to_string();
        assert_eq!(InMemoryCatalog::from_json_str(&fc_null_bbox).unwrap().len(), 1);
    }

    #[test]
    fn feature_collection_rejects_unusable_features_and_empty_catalogs() {
        // 1. Malformed string bbox -> error naming index and id (even if geometry is present).
        let bad_bbox = serde_json::json!({
            "type": "FeatureCollection",
            "features": [{
                "type": "Feature",
                "id": "bad-bbox-scene",
                "bbox": ["-122.5", "37.5", "-122.1", "37.9"],
                "geometry": { "type": "Point", "coordinates": [-122.3, 37.7] },
                "assets": { "data": { "href": "/a.tif" } }
            }]
        })
        .to_string();
        let err = InMemoryCatalog::from_json_str(&bad_bbox).unwrap_err().to_string();
        assert!(err.contains("feature 0"), "missing index: {err}");
        assert!(err.contains("bad-bbox-scene"), "missing id: {err}");

        // 2. Empty assets: {} -> error naming index and id.
        let empty_assets = serde_json::json!({
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "id": "ok-0",
                    "bbox": [-122.5, 37.5, -122.1, 37.9],
                    "assets": { "visual": { "href": "/ok.tif" } }
                },
                {
                    "type": "Feature",
                    "id": "empty-assets-1",
                    "bbox": [-122.5, 37.5, -122.1, 37.9],
                    "assets": {}
                }
            ]
        })
        .to_string();
        let err = InMemoryCatalog::from_json_str(&empty_assets).unwrap_err().to_string();
        assert!(err.contains("feature 1"), "missing index: {err}");
        assert!(err.contains("empty-assets-1"), "missing id: {err}");

        // 3. Bare string in features -> error naming index.
        let bare_str = r#"{"type":"FeatureCollection","features":["not-a-feature"]}"#;
        let err = InMemoryCatalog::from_json_str(bare_str).unwrap_err().to_string();
        assert!(err.contains("feature 0"), "missing index: {err}");

        // 4. Missing both bbox and geometry -> error naming index and id.
        let no_spatial = serde_json::json!({
            "type": "FeatureCollection",
            "features": [{
                "type": "Feature",
                "id": "no-geom",
                "assets": { "data": { "href": "/a.tif" } }
            }]
        })
        .to_string();
        let err = InMemoryCatalog::from_json_str(&no_spatial).unwrap_err().to_string();
        assert!(err.contains("feature 0"), "missing index: {err}");
        assert!(err.contains("no-geom"), "missing id: {err}");

        // 5. Empty FeatureCollection and empty array -> refused as zero-scene catalog.
        let err = InMemoryCatalog::from_json_str(r#"{"type":"FeatureCollection","features":[]}"#)
            .unwrap_err()
            .to_string();
        assert!(err.contains("no scenes"), "unexpected error: {err}");

        let err = InMemoryCatalog::from_json_str("[]").unwrap_err().to_string();
        assert!(err.contains("no scenes"), "unexpected error: {err}");
    }

    #[test]
    fn feature_collection_asset_selection_prefers_rasters_and_rejects_thumbnail_only() {
        // 1. PNG thumbnail only -> rejected with index and id.
        let thumb_only = serde_json::json!({
            "type": "FeatureCollection",
            "features": [{
                "type": "Feature",
                "id": "thumb-only-scene",
                "bbox": [-122.5, 37.5, -122.1, 37.9],
                "assets": {
                    "thumbnail": {
                        "href": "https://cdn.example/thumb.png",
                        "type": "image/png",
                        "roles": ["thumbnail"]
                    }
                }
            }]
        })
        .to_string();
        let err = InMemoryCatalog::from_json_str(&thumb_only).unwrap_err().to_string();
        assert!(err.contains("feature 0"), "missing index: {err}");
        assert!(err.contains("thumb-only-scene"), "missing id: {err}");

        // 2. Thumbnail + GeoTIFF -> picks GeoTIFF (even when thumbnail sorts alphabetically first).
        let mixed = serde_json::json!({
            "type": "FeatureCollection",
            "features": [{
                "type": "Feature",
                "id": "mixed-scene",
                "bbox": [-122.5, 37.5, -122.1, 37.9],
                "assets": {
                    "a_thumbnail": {
                        "href": "https://cdn.example/thumb.png",
                        "type": "image/png",
                        "roles": ["thumbnail"]
                    },
                    "b_metadata": {
                        "href": "https://cdn.example/meta.xml",
                        "type": "application/xml",
                        "roles": ["metadata"]
                    },
                    "c_overview": {
                        "href": "https://cdn.example/overview.tif",
                        "type": "image/tiff",
                        "roles": ["overview"]
                    },
                    "z_analytic": {
                        "href": "https://cdn.example/analytic.tif",
                        "type": "image/tiff; application=geotiff; profile=cloud-optimized",
                        "roles": ["data"]
                    }
                }
            }]
        })
        .to_string();
        let cat = InMemoryCatalog::from_json_str(&mixed).unwrap();
        let bb = wgs84_bbox_to_3857([-122.4, 37.6, -122.2, 37.8]);
        assert_eq!(
            cat.query_bbox_3857(bb[0], bb[1], bb[2], bb[3]),
            vec!["https://cdn.example/analytic.tif".to_string()]
        );

        // 3. Key named "visual" that is actually a PNG must NOT beat a real GeoTIFF asset.
        let png_visual = serde_json::json!({
            "type": "FeatureCollection",
            "features": [{
                "type": "Feature",
                "id": "png-visual",
                "bbox": [-122.5, 37.5, -122.1, 37.9],
                "assets": {
                    "visual": {
                        "href": "https://cdn.example/visual.png",
                        "type": "image/png"
                    },
                    "band1": {
                        "href": "https://cdn.example/band1.tif",
                        "type": "image/tiff; application=geotiff"
                    }
                }
            }]
        })
        .to_string();
        let cat = InMemoryCatalog::from_json_str(&png_visual).unwrap();
        assert_eq!(
            cat.query_bbox_3857(bb[0], bb[1], bb[2], bb[3]),
            vec!["https://cdn.example/band1.tif".to_string()]
        );
    }

    #[test]
    fn mosaicjson_quadkey_roundtrip_zoom_bounds_and_validation() {
        // Quadkey encode/decode roundtrip across zoom levels.
        assert_eq!(tile_to_quadkey(0, 0, 0), "");
        assert_eq!(quadkey_to_tile(""), Some((0, 0)));
        for (z, x, y) in [(1, 1, 0), (1, 0, 1), (4, 9, 6), (12, 655, 1583), (16, 12345, 54321)] {
            let qk = tile_to_quadkey(z, x, y);
            assert_eq!(qk.len(), z as usize);
            assert_eq!(quadkey_to_tile(&qk), Some((x, y)), "z={z} x={x} y={y}");
        }
        assert_eq!(quadkey_to_tile("0124"), None);
        assert_eq!(quadkey_to_tile(&"0".repeat(31)), None);

        // Empty tiles object is valid, uses minzoom for quadkey_zoom, and reports empty.
        let empty_mj = MosaicJsonCatalog::from_json_str(
            r#"{"mosaicjson":"0.0.3","version":"2.1.0","minzoom":6,"maxzoom":14,"tiles":{}}"#,
        )
        .unwrap();
        assert!(empty_mj.is_empty());
        assert_eq!(empty_mj.len(), 0);
        assert_eq!(empty_mj.quadkey_zoom, 6);
        assert_eq!(empty_mj.minzoom(), 6);
        assert_eq!(empty_mj.maxzoom(), 14);
        assert_eq!(empty_mj.doc_version(), "2.1.0");
        assert_eq!(empty_mj.first_asset(), None);
        assert!(empty_mj.bounds_wgs84().is_some());

        // Explicit quadkey_zoom and default doc_version ("1.0.0") when version is omitted.
        let minimal = MosaicJsonCatalog::from_json_str(
            r#"{"mosaicjson":"0.0.2","minzoom":4,"maxzoom":30,"quadkey_zoom":4,"tiles":{"0123":["a.tif"]}}"#,
        )
        .unwrap();
        assert_eq!(minimal.quadkey_zoom, 4);
        assert_eq!(minimal.doc_version(), "1.0.0");
        assert_eq!(minimal.first_asset(), Some("a.tif"));

        // Invalid MosaicJSON documents rejected.
        for bad in [
            r#"{"minzoom":0,"maxzoom":5,"tiles":{}}"#,
            r#"{"mosaicjson":"0.0.3","minzoom":0,"tiles":{}}"#,
            r#"{"mosaicjson":"0.0.3","minzoom":31,"maxzoom":31,"tiles":{}}"#,
            r#"{"mosaicjson":"0.0.3","minzoom":0,"maxzoom":31,"tiles":{}}"#,
            r#"{"mosaicjson":"0.0.3","minzoom":0,"maxzoom":5,"quadkey_zoom":31,"tiles":{}}"#,
            r#"{"mosaicjson":"0.0.3","minzoom":-1,"maxzoom":5,"tiles":{}}"#,
            r#"{"mosaicjson":"0.0.3","minzoom":0,"maxzoom":5,"bounds":[10,0,-10,10],"tiles":{}}"#,
            r#"{"mosaicjson":"0.0.3","minzoom":0,"maxzoom":5}"#,
            r#"{"mosaicjson":"0.0.3","minzoom":0,"maxzoom":5,"tiles":{"01":[42]}}"#,
            r#"not-json"#,
        ] {
            assert!(
                matches!(MosaicJsonCatalog::from_json_str(bad), Err(crate::CatalogError::InvalidJson(_))),
                "expected InvalidJson for: {bad}"
            );
        }
    }

    #[test]
    fn mosaicjson_asset_prefix_multi_tile_dedup_and_deterministic_order() {
        // Asset prefix with trailing slash applies to relative paths and preserves scheme URIs.
        let mj = MosaicJsonCatalog::from_json_str(
            r#"{
                "mosaicjson": "0.0.3",
                "name": "prefixed",
                "minzoom": 0,
                "maxzoom": 10,
                "quadkey_zoom": 1,
                "asset_prefix": "s3://bucket/scenes/",
                "tiles": {
                    "0": ["shared.tif", "nw.tif"],
                    "1": ["shared.tif", "https://cdn.example/ne.tif"],
                    "2": ["sw.tif"],
                    "3": []
                }
            }"#,
        )
        .unwrap();
        // Empty asset list for quadkey "3" is dropped.
        assert_eq!(mj.len(), 3);

        // Full world bbox at z=1 scans (ty=0,tx=0)->"0", (ty=0,tx=1)->"1", (ty=1,tx=0)->"2"
        // in deterministic row-major order, deduplicating shared.tif.
        let hits = mj.query_bbox_3857(-ORIGIN_SHIFT, -ORIGIN_SHIFT, ORIGIN_SHIFT, ORIGIN_SHIFT);
        assert_eq!(
            hits,
            vec![
                "s3://bucket/scenes/shared.tif".to_string(),
                "s3://bucket/scenes/nw.tif".to_string(),
                "https://cdn.example/ne.tif".to_string(),
                "s3://bucket/scenes/sw.tif".to_string(),
            ]
        );

        // Trailing slash in asset_prefix does not double-slash.
        let mj_slash = MosaicJsonCatalog::from_json_str(
            r#"{
                "mosaicjson": "0.0.3",
                "minzoom": 0,
                "maxzoom": 2,
                "quadkey_zoom": 0,
                "asset_prefix": "s3://bucket/scenes/",
                "tiles": { "": ["a.tif"] }
            }"#,
        )
        .unwrap();
        assert_eq!(mj_slash.first_asset(), Some("s3://bucket/scenes/a.tif"));

        // Invalid / inverted / non-finite query bboxes return empty.
        assert!(mj.query_bbox_3857(100.0, 0.0, 50.0, 100.0).is_empty());
        assert!(mj.query_bbox_3857(0.0, 100.0, 100.0, 50.0).is_empty());
        assert!(mj.query_bbox_3857(f64::NAN, 0.0, 10.0, 10.0).is_empty());
        assert!(mj.query_bbox_3857(f64::NEG_INFINITY, 0.0, 10.0, 10.0).is_empty());

        // Very zoomed-out span (> 4096 tiles at quadkey_zoom=10) iterates indexed quadkeys
        // in deterministic lexicographic order, filtering out-of-bbox quadkeys and deduplicating.
        let qk_nw = tile_to_quadkey(10, 10, 10); // starts with "0..."
        let qk_ne = tile_to_quadkey(10, 900, 10); // starts with "1..."
        let qk_sw = tile_to_quadkey(10, 10, 900); // starts with "2..."
        let zoomed_out_json = serde_json::json!({
            "mosaicjson": "0.0.3",
            "minzoom": 0,
            "maxzoom": 12,
            "quadkey_zoom": 10,
            "tiles": {
                qk_sw.clone(): ["sw.tif"],
                qk_ne.clone(): ["shared.tif", "ne.tif"],
                qk_nw.clone(): ["shared.tif", "nw.tif"]
            }
        })
        .to_string();
        let zo = MosaicJsonCatalog::from_json_str(&zoomed_out_json).unwrap();
        // Query northern hemisphere (spans 1024 * 512 > 4096 tiles): excludes qk_sw, sorts qk_nw < qk_ne.
        let north_hits = zo.query_bbox_3857(-ORIGIN_SHIFT, 0.0, ORIGIN_SHIFT, ORIGIN_SHIFT);
        assert_eq!(
            north_hits,
            vec![
                "shared.tif".to_string(),
                "nw.tif".to_string(),
                "ne.tif".to_string(),
            ]
        );

        // info_json sorts quadkeys deterministically.
        let info = mj.info_json();
        assert_eq!(info["name"], "prefixed");
        assert_eq!(info["tiles_count"], 3);
        assert_eq!(info["quadkeys"], serde_json::json!(["0", "1", "2"]));
    }

    #[test]
    fn mosaicjson_asset_prefix_joining_quadkey_zoom_inference_and_null_bounds() {
        // Direct asset_prefix joining rules: with/without trailing slash, empty prefix,
        // leading-slash absolute paths, and scheme URIs.
        assert_eq!(
            apply_asset_prefix("s3://bucket/scenes", "sub/tile.tif"),
            "s3://bucket/scenes/sub/tile.tif"
        );
        assert_eq!(
            apply_asset_prefix("s3://bucket/scenes/", "sub/tile.tif"),
            "s3://bucket/scenes/sub/tile.tif"
        );
        assert_eq!(
            apply_asset_prefix("s3://bucket/scenes", "/abs/local.tif"),
            "/abs/local.tif"
        );
        assert_eq!(
            apply_asset_prefix("s3://bucket/scenes/", "https://cdn.example/ne.tif"),
            "https://cdn.example/ne.tif"
        );
        assert_eq!(
            apply_asset_prefix("s3://bucket/scenes", "s3://other/b.tif"),
            "s3://other/b.tif"
        );
        assert_eq!(apply_asset_prefix("", "rel.tif"), "rel.tif");

        // End-to-end MosaicJSON parsing with prefix lacking a trailing slash, mixed relative,
        // absolute, and scheme asset URIs.
        let mj_no_slash = MosaicJsonCatalog::from_json_str(
            r#"{
                "mosaicjson": "0.0.3",
                "minzoom": 0,
                "maxzoom": 10,
                "quadkey_zoom": 1,
                "asset_prefix": "s3://bucket/scenes",
                "tiles": {
                    "0": ["rel.tif"],
                    "1": ["https://cdn.example/ne.tif"],
                    "2": ["/abs/sw.tif"]
                }
            }"#,
        )
        .unwrap();
        let hits = mj_no_slash.query_bbox_3857(-ORIGIN_SHIFT, -ORIGIN_SHIFT, ORIGIN_SHIFT, ORIGIN_SHIFT);
        assert_eq!(
            hits,
            vec![
                "s3://bucket/scenes/rel.tif".to_string(),
                "https://cdn.example/ne.tif".to_string(),
                "/abs/sw.tif".to_string(),
            ]
        );

        // quadkey_zoom inference from tile key length when omitted or explicitly null.
        let inferred_omitted = MosaicJsonCatalog::from_json_str(
            r#"{"mosaicjson":"0.0.2","minzoom":0,"maxzoom":30,"tiles":{"0123":["a.tif"]}}"#,
        )
        .unwrap();
        assert_eq!(inferred_omitted.quadkey_zoom, 4);

        let inferred_null = MosaicJsonCatalog::from_json_str(
            r#"{"mosaicjson":"0.0.3","minzoom":0,"maxzoom":12,"quadkey_zoom":null,"tiles":{"012":["a.tif"]}}"#,
        )
        .unwrap();
        assert_eq!(inferred_null.quadkey_zoom, 3);

        let inferred_zoom0 = MosaicJsonCatalog::from_json_str(
            r#"{"mosaicjson":"0.0.3","minzoom":2,"maxzoom":10,"tiles":{"":["world.tif"]}}"#,
        )
        .unwrap();
        assert_eq!(inferred_zoom0.quadkey_zoom, 0);

        let null_qk_empty_tiles = MosaicJsonCatalog::from_json_str(
            r#"{"mosaicjson":"0.0.3","minzoom":6,"maxzoom":14,"quadkey_zoom":null,"tiles":{}}"#,
        )
        .unwrap();
        assert_eq!(null_qk_empty_tiles.quadkey_zoom, 6);

        // Explicit `bounds: null` and omitted `bounds` both default to Web Mercator WGS84 bounds.
        let default_bounds = [-180.0, -WEB_MERCATOR_MAX_LAT, 180.0, WEB_MERCATOR_MAX_LAT];
        let null_bounds = MosaicJsonCatalog::from_json_str(
            r#"{"mosaicjson":"0.0.3","minzoom":0,"maxzoom":5,"bounds":null,"tiles":{}}"#,
        )
        .unwrap();
        assert_eq!(null_bounds.bounds_wgs84(), Some(default_bounds));
        assert_eq!(inferred_omitted.bounds_wgs84(), Some(default_bounds));

        let explicit_bounds = MosaicJsonCatalog::from_json_str(
            r#"{"mosaicjson":"0.0.3","minzoom":0,"maxzoom":5,"bounds":[-10.0,20.0,30.0,40.0],"tiles":{}}"#,
        )
        .unwrap();
        assert_eq!(explicit_bounds.bounds_wgs84(), Some([-10.0, 20.0, 30.0, 40.0]));
    }

    #[test]
    fn in_memory_catalog_tiers_priority_ties_and_json_array_format() {
        // Combine fine-grid scene, coarse-grid scene, overflow (global) scene,
        // inverted bbox, and equal-priority ties.
        let cat = InMemoryCatalog::new(vec![
            SceneEntry {
                uri: "fine_tie_a.tif".into(),
                bbox_3857: [-1_000.0, -1_000.0, 1_000.0, 1_000.0],
                priority: 10,
            },
            SceneEntry {
                uri: "fine_tie_b.tif".into(),
                // Inverted bbox coordinates are normalized at construction.
                bbox_3857: [1_000.0, 1_000.0, -1_000.0, -1_000.0],
                priority: 10,
            },
            SceneEntry {
                uri: "coarse_mid.tif".into(),
                bbox_3857: [-2_000_000.0, -2_000_000.0, 2_000_000.0, 2_000_000.0],
                priority: 20,
            },
            SceneEntry {
                uri: "overflow_top.tif".into(),
                bbox_3857: [-ORIGIN_SHIFT, -ORIGIN_SHIFT, ORIGIN_SHIFT, ORIGIN_SHIFT],
                priority: 30,
            },
        ]);
        let hits = cat.query_bbox_3857(-500.0, -500.0, 500.0, 500.0);
        assert_eq!(
            hits,
            vec![
                "overflow_top.tif".to_string(),
                "coarse_mid.tif".to_string(),
                "fine_tie_a.tif".to_string(),
                "fine_tie_b.tif".to_string(),
            ]
        );

        // Distinct instances get distinct cache generations.
        let cat2 = InMemoryCatalog::new(vec![]);
        assert_ne!(cat.cache_generation(), cat2.cache_generation());

        // JSON array format supports url/uri/href, bbox_3857, and explicit priority.
        let arr_json = r#"[
            {"url": "/a.tif", "bbox_3857": [-100, -100, 100, 100], "priority": 5},
            {"uri": "/b.tif", "bbox": [-0.01, -0.01, 0.01, 0.01], "priority": 15},
            {"href": "/c.tif", "bbox_3857": [-100, -100, 100, 100], "datetime": "2024-05-01T00:00:00Z"}
        ]"#;
        let arr_cat = InMemoryCatalog::from_json_str(arr_json).unwrap();
        assert_eq!(arr_cat.len(), 3);
        let arr_hits = arr_cat.query_bbox_3857(-50.0, -50.0, 50.0, 50.0);
        // /c.tif derives nanosecond timestamp priority (> 15), then /b.tif (15), then /a.tif (5).
        assert_eq!(
            arr_hits,
            vec!["/c.tif".to_string(), "/b.tif".to_string(), "/a.tif".to_string()]
        );

        // Malformed array entries and unknown top-level objects are rejected.
        for bad in [
            r#"["not-an-object"]"#,
            r#"[{"bbox": [0, 0, 1, 1]}]"#,
            r#"[{"url": "/a.tif", "bbox_3857": [1, 2]}]"#,
            r#"{"unexpected": true}"#,
        ] {
            assert!(
                matches!(InMemoryCatalog::from_json_str(bad), Err(crate::CatalogError::InvalidJson(_))),
                "expected InvalidJson for: {bad}"
            );
        }
    }

    #[test]
    fn catalog_scene_asset_selection_and_resolve_hrefs() {
        // CatalogScene::resolve_hrefs with multi-asset scene.
        let mut assets = BTreeMap::new();
        assets.insert("B04".into(), "s3://b/red.tif".into());
        assets.insert("B08".into(), "s3://b/nir.tif".into());
        assets.insert("visual".into(), "s3://b/vis.tif".into());
        let scene = CatalogScene {
            id: Some("s1".into()),
            collection: Some("s2".into()),
            bbox_wgs84: None,
            assets,
        };
        assert_eq!(scene.primary_href(), Some("s3://b/vis.tif"));
        assert_eq!(scene.resolve_hrefs(&[], false), Some(vec!["s3://b/vis.tif".into()]));
        assert_eq!(
            scene.resolve_hrefs(&["B08".into(), "B04".into()], false),
            Some(vec!["s3://b/nir.tif".into(), "s3://b/red.tif".into()])
        );
        assert_eq!(scene.resolve_hrefs(&["B04".into(), "missing".into()], false), None);

        // Single-URI scene respects allow_flat_fallback.
        let flat = CatalogScene::from_single_uri("s3://b/single.tif".into());
        assert_eq!(
            flat.resolve_hrefs(&["B04".into()], true),
            Some(vec!["s3://b/single.tif".into()])
        );
        assert_eq!(flat.resolve_hrefs(&["B04".into()], false), None);

        // select_primary_asset_href fallback chain: raster tiff > rendered_preview > first non-empty.
        assert_eq!(
            select_primary_asset_href(&[
                ("rendered_preview", "https://ex/prev.png", Some("image/png")),
                ("band_a", "https://ex/a.tif", Some("image/tiff")),
            ]),
            Some("https://ex/a.tif")
        );
        assert_eq!(
            select_primary_asset_href(&[
                ("meta", "https://ex/meta.xml", Some("application/xml")),
                ("rendered_preview", "https://ex/prev.png", Some("image/png")),
            ]),
            Some("https://ex/prev.png")
        );
        assert_eq!(
            select_primary_asset_href(&[("empty", "", None), ("other", "https://ex/raw.bin", None)]),
            Some("https://ex/raw.bin")
        );
        assert_eq!(select_primary_asset_href(&[("empty", "", None)]), None);
    }

    #[test]
    fn wgs84_bbox_to_3857_antimeridian_shifted_and_polar_bounds() {
        // Antimeridian crossing (west > east) conservatively covers full WebMercator X span.
        let anti = wgs84_bbox_to_3857([170.0, -10.0, -170.0, 10.0]);
        assert!((anti[0] - (-ORIGIN_SHIFT)).abs() < 1e-6);
        assert!((anti[2] - ORIGIN_SHIFT).abs() < 1e-6);
        assert!(anti[1] < 0.0 && anti[3] > 0.0);

        // Wholly west-shifted regional bbox (<-180°) normalizes by +360°.
        let west_shifted = wgs84_bbox_to_3857([-300.0, 10.0, -250.0, 20.0]);
        let normal = wgs84_bbox_to_3857([60.0, 10.0, 110.0, 20.0]);
        for i in 0..4 {
            assert!((west_shifted[i] - normal[i]).abs() < 1e-6, "axis {i}");
        }

        // Polar latitudes clamp cleanly to WebMercator bounds without NaN/Inf.
        let polar = wgs84_bbox_to_3857([-10.0, -90.0, 10.0, 90.0]);
        assert!(polar.iter().all(|v| v.is_finite()));
        assert!((polar[1] - (-ORIGIN_SHIFT)).abs() < 1.0);
        assert!((polar[3] - ORIGIN_SHIFT).abs() < 1.0);

        // Inverted latitude order normalizes so min_y <= max_y.
        let inv_lat = wgs84_bbox_to_3857([0.0, 40.0, 10.0, 20.0]);
        assert!(inv_lat[1] < inv_lat[3]);
    }

    #[tokio::test]
    async fn query_scenes_applies_scan_limit() {
        let mem = InMemoryCatalog::new(vec![
            SceneEntry { uri: "/low.tif".into(), bbox_3857: [-100.0, -100.0, 100.0, 100.0], priority: 1 },
            SceneEntry { uri: "/high.tif".into(), bbox_3857: [-100.0, -100.0, 100.0, 100.0], priority: 2 },
        ]);
        let q = CatalogQuery {
            bbox_3857: [-50.0, -50.0, 50.0, 50.0],
            scan_limit: Some(1),
            ..Default::default()
        };
        let scenes = mem.query_scenes_3857_async(&q).await.unwrap();
        assert_eq!(scenes.len(), 1);
        assert_eq!(scenes[0].primary_href(), Some("/high.tif"));
    }

    #[tokio::test]
    async fn query_scenes_preserves_default_asset_selection_and_filters_disallowed_remote_assets() {
        let fc = serde_json::json!({
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "bbox": [0.0, 0.0, 1.0, 1.0],
                    "properties": { "priority": 3 },
                    "assets": {
                        "a_thumb": { "href": "https://example.com/thumb.tif", "roles": ["thumbnail"] },
                        "main": { "href": "https://example.com/main.tif", "roles": ["data"] }
                    }
                },
                {
                    "type": "Feature",
                    "bbox": [0.0, 0.0, 1.0, 1.0],
                    "url": "https://example.com/explicit.tif",
                    "properties": { "priority": 2 },
                    "assets": {
                        "visual": { "href": "https://example.com/visual.tif" }
                    }
                },
                {
                    "type": "Feature",
                    "bbox": [0.0, 0.0, 1.0, 1.0],
                    "properties": { "priority": 1 },
                    "assets": {
                        "a_png": { "href": "https://example.com/p.png", "type": "image/png" },
                        "cog": { "href": "https://example.com/signed-object", "type": "image/tiff; application=geotiff" },
                        "local_thumb": { "href": "./thumb.png" }
                    }
                }
            ]
        })
        .to_string();

        // Remote catalog loads cleanly despite the unused relative `./thumb.png` asset.
        let cat = load_catalog_json_str_for_uri(&fc, "https://example.com/catalog.json")
            .expect("remote catalog with relative unused thumbnail should load");
        let bbox_3857 = wgs84_bbox_to_3857([0.2, 0.2, 0.8, 0.8]);

        // With empty q.assets, default asset selection matches roles/url/MIME exactly.
        let default_scenes = cat
            .query_scenes_3857_async(&CatalogQuery {
                bbox_3857,
                ..Default::default()
            })
            .await
            .unwrap();
        let default_hrefs: Vec<Option<&str>> =
            default_scenes.iter().map(|s| s.primary_href()).collect();
        assert_eq!(
            default_hrefs,
            vec![
                Some("https://example.com/main.tif"),
                Some("https://example.com/explicit.tif"),
                Some("https://example.com/signed-object"),
            ]
        );

        // Allowed named asset is reachable via ?assets=visual.
        let vis_scenes = cat
            .query_scenes_3857_async(&CatalogQuery {
                bbox_3857,
                assets: vec!["visual".into()],
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(vis_scenes.len(), 1);
        assert_eq!(
            vis_scenes[0].resolve_hrefs(&["visual".into()], true),
            Some(vec!["https://example.com/visual.tif".into()])
        );

        // Disallowed relative asset `./thumb.png` was stripped and is unreachable via ?assets=.
        let thumb_scenes = cat
            .query_scenes_3857_async(&CatalogQuery {
                bbox_3857,
                assets: vec!["local_thumb".into()],
                ..Default::default()
            })
            .await
            .unwrap();
        assert!(thumb_scenes.is_empty());
    }
}
