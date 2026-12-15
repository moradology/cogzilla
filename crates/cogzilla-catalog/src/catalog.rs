#![warn(missing_docs)]

//! Spatial scene queries and in-memory STAC and MosaicJSON indexes.

use std::collections::{BTreeMap, HashMap};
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
    /// URI of the raster to open.
    pub uri: String,
    /// `[min_x, min_y, max_x, max_y]` in EPSG:3857 meters.
    pub bbox_3857: [f64; 4],
    /// Higher priority is composited first (front-to-back).
    pub priority: i64,
}

/// Multi-asset STAC scene returned by [`SceneCatalog::query_scenes_3857_async`].
#[derive(Debug, Clone, PartialEq)]
pub struct CatalogScene {
    /// STAC item identifier, when supplied by the catalog.
    pub id: Option<String>,
    /// STAC collection identifier, when known.
    pub collection: Option<String>,
    /// Geographic bounds in west, south, east, north order.
    pub bbox_wgs84: Option<[f64; 4]>,
    /// Resolved asset hrefs keyed by STAC asset name.
    pub assets: BTreeMap<String, String>,
}

/// Canonical raster-first default asset key priority shared across JSON and GeoParquet catalogs.
pub const DEFAULT_SCENE_ASSET_PRIORITY: &[&str] =
    &["visual", "data", "image", "cog", "B04", "red", "tif"];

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
#[cfg(test)]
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

    /// Resolve ordered asset hrefs into a [`SceneUris`] value, avoiding an inner `Vec`
    /// allocation for single-asset scenes.
    pub fn resolve_scene_uris(
        &self,
        requested: &[String],
        allow_flat_fallback: bool,
    ) -> Option<SceneUris> {
        if requested.is_empty() {
            return self.primary_href().map(|h| SceneUris::Single(Arc::from(h)));
        }
        if allow_flat_fallback && self.assets.len() == 1 && self.assets.contains_key("data") {
            return self
                .assets
                .get("data")
                .map(|h| SceneUris::Single(Arc::from(h.as_str())));
        }
        if requested.len() == 1 {
            return self
                .assets
                .get(&requested[0])
                .map(|h| SceneUris::Single(Arc::from(h.as_str())));
        }
        let mut out = Vec::with_capacity(requested.len());
        for name in requested {
            out.push(Arc::from(self.assets.get(name)?.as_str()));
        }
        Some(SceneUris::Multi(out))
    }

    /// Choose the preferred raster asset using the catalog asset priority order.
    pub fn primary_href(&self) -> Option<&str> {
        if self.assets.len() == 1 {
            return self
                .assets
                .values()
                .next()
                .map(String::as_str)
                .filter(|h| !h.is_empty());
        }
        for &preferred in DEFAULT_SCENE_ASSET_PRIORITY {
            if let Some(href) = self.assets.get(preferred).filter(|h| !h.is_empty()) {
                return Some(href.as_str());
            }
        }
        if let Some(href) = self
            .assets
            .values()
            .find(|h| !h.is_empty() && is_raster_tiff_asset(h, None))
        {
            return Some(href.as_str());
        }
        if let Some(href) = self
            .assets
            .get("rendered_preview")
            .filter(|h| !h.is_empty())
        {
            return Some(href.as_str());
        }
        self.assets
            .values()
            .find(|h| !h.is_empty())
            .map(String::as_str)
    }
}

/// Dynamic query options passed to [`SceneCatalog::query_scenes_3857_async`].
#[derive(Debug, Clone, Default)]
pub struct CatalogQuery {
    /// Query bounds in Web Mercator meters, ordered west, south, east, north.
    pub bbox_3857: [f64; 4],
    /// Optional exact WGS84 `[west, south, east, north]` (degrees) query bounds.
    ///
    /// When `Some`, catalogs whose native spatial index is in WGS84 (such as
    /// [`crate::geoparquet::GeoparquetCatalog`]) query these bounds directly instead of
    /// reverse-projecting `bbox_3857`, avoiding Web Mercator's `±85.051129°` latitude clamp
    /// on polar requests. Catalogs indexed in EPSG:3857 continue to use `bbox_3857`.
    pub wgs84_bbox: Option<[f64; 4]>,
    /// Optional pixel grid for footprint coverage tests.
    pub grid: Option<crate::coverage::SampleGrid>,
    /// Requested STAC asset keys in band order.
    pub assets: Vec<String>,
    /// Acquisition instant or interval in STAC datetime syntax.
    pub datetime: Option<String>,
    /// Collection identifiers to include. An empty list accepts any collection.
    pub collections: Vec<String>,
    /// Optional CQL2 predicate.
    pub filter: Option<String>,
    /// Language used to encode the filter.
    pub filter_lang: Option<String>,
    /// Optional upper bound on the number of scenes returned.
    pub scan_limit: Option<usize>,
    /// Optional datetime ordering (true for descending).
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

/// The boxed future a [`SceneCatalog`] query method returns.
pub type CatalogFuture<'a, T> = std::pin::Pin<
    Box<dyn std::future::Future<Output = Result<T, crate::CatalogError>> + Send + 'a>,
>;

enum CatalogLookupInner<'a, T> {
    Ready(Result<T, crate::CatalogError>),
    Pending(CatalogFuture<'a, T>),
    Done,
}

/// Result of a [`SceneCatalog`] query that completes either synchronously (zero future boxing)
/// or asynchronously via a boxed [`CatalogFuture`].
///
/// Implements [`std::future::Future`] directly so callers can `.await` it without matching,
/// while synchronous catalogs ([`InMemoryCatalog`], [`MosaicJsonCatalog`], etc.) return
/// [`CatalogLookup::ready`] with zero heap future allocations.
#[must_use = "futures do nothing unless you `.await` or poll them"]
pub struct CatalogLookup<'a, T> {
    inner: CatalogLookupInner<'a, T>,
}

impl<'a, T> CatalogLookup<'a, T> {
    /// Construct a synchronously resolved lookup (zero heap boxing).
    #[inline]
    pub fn ready(result: Result<T, crate::CatalogError>) -> Self {
        Self {
            inner: CatalogLookupInner::Ready(result),
        }
    }

    /// Construct a synchronously resolved `Ok(value)` lookup (zero heap boxing).
    #[inline]
    pub fn ok(value: T) -> Self {
        Self::ready(Ok(value))
    }

    /// Construct a synchronously resolved `Err(error)` lookup (zero heap boxing).
    #[inline]
    pub fn err(error: crate::CatalogError) -> Self {
        Self::ready(Err(error))
    }

    /// Construct an asynchronously pending lookup backed by a [`CatalogFuture`].
    #[inline]
    pub fn pending(future: CatalogFuture<'a, T>) -> Self {
        Self {
            inner: CatalogLookupInner::Pending(future),
        }
    }

    /// Whether this lookup is already synchronously resolved without polling an async future.
    #[inline]
    pub fn is_ready(&self) -> bool {
        matches!(self.inner, CatalogLookupInner::Ready(_))
    }

    /// Extract the synchronous result immediately if ready, or return `Err(self)` if pending.
    #[inline]
    pub fn into_ready(self) -> Result<Result<T, crate::CatalogError>, Self> {
        match self.inner {
            CatalogLookupInner::Ready(res) => Ok(res),
            other => Err(Self { inner: other }),
        }
    }
}

impl<T> std::fmt::Debug for CatalogLookup<'_, T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.inner {
            CatalogLookupInner::Ready(Ok(_)) => f.write_str("CatalogLookup::Ready(Ok(..))"),
            CatalogLookupInner::Ready(Err(e)) => f
                .debug_tuple("CatalogLookup::Ready")
                .field(&Err::<(), _>(e))
                .finish(),
            CatalogLookupInner::Pending(_) => f.write_str("CatalogLookup::Pending(..)"),
            CatalogLookupInner::Done => f.write_str("CatalogLookup::Done"),
        }
    }
}

impl<T: Unpin> std::future::Future for CatalogLookup<'_, T> {
    type Output = Result<T, crate::CatalogError>;

    #[inline]
    fn poll(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Self::Output> {
        let this = self.get_mut();
        match &mut this.inner {
            CatalogLookupInner::Pending(fut) => fut.as_mut().poll(cx),
            CatalogLookupInner::Ready(_) => {
                let prev = std::mem::replace(&mut this.inner, CatalogLookupInner::Done);
                match prev {
                    CatalogLookupInner::Ready(res) => std::task::Poll::Ready(res),
                    _ => unreachable!("matched Ready above"),
                }
            }
            CatalogLookupInner::Done => {
                panic!("CatalogLookup polled after completion")
            }
        }
    }
}

/// Resolved asset URI(s) for a single scene returned by [`SceneCatalog::lookup_scene_uris_3857`].
///
/// Single-asset scenes (the common case for MosaicJSON, flat catalogs, and single-band STAC
/// queries) are stored inline as a single [`Arc<str>`] without an inner `Vec` allocation.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum SceneUris {
    /// A single asset URI stored inline with no inner `Vec` allocation.
    Single(Arc<str>),
    /// Multiple ordered asset URIs (e.g. `?assets=B04,B03,B02`).
    Multi(Vec<Arc<str>>),
}

impl SceneUris {
    /// Construct a single-asset [`SceneUris`] inline.
    #[inline]
    pub fn single(uri: impl Into<Arc<str>>) -> Self {
        Self::Single(uri.into())
    }

    /// Construct a [`SceneUris`] from a non-empty `Vec<Arc<str>>`, storing 1-element lists inline.
    #[inline]
    pub fn from_vec(mut uris: Vec<Arc<str>>) -> Option<Self> {
        match uris.len() {
            0 => None,
            1 => uris.pop().map(Self::Single),
            _ => Some(Self::Multi(uris)),
        }
    }

    /// View the resolved asset URIs as a contiguous slice.
    #[inline]
    pub fn as_slice(&self) -> &[Arc<str>] {
        match self {
            Self::Single(uri) => std::slice::from_ref(uri),
            Self::Multi(uris) => uris.as_slice(),
        }
    }

    /// First asset URI as a `&str`, if non-empty.
    #[inline]
    pub fn first_str(&self) -> Option<&str> {
        self.as_slice().first().map(Arc::as_ref)
    }

    /// Convert to owned `Vec<String>` copies (for APIs that require `Vec<String>`).
    #[inline]
    pub fn to_strings(&self) -> Vec<String> {
        self.as_slice()
            .iter()
            .map(|u| u.as_ref().to_owned())
            .collect()
    }
}

impl std::ops::Deref for SceneUris {
    type Target = [Arc<str>];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl AsRef<[Arc<str>]> for SceneUris {
    #[inline]
    fn as_ref(&self) -> &[Arc<str>] {
        self.as_slice()
    }
}

/// The error a catalog without CQL2 or collection filtering answers a filtered query with.
fn unsupported_filter_error() -> crate::CatalogError {
    crate::CatalogError::BadRequest(
        "catalog backend does not support CQL2 / collection filtering".into(),
    )
}

/// The error a catalog without per-scene acquisition timestamps answers a datetime query with.
fn unsupported_datetime_error() -> crate::CatalogError {
    crate::CatalogError::BadRequest(
        "temporal datetime filtering (datetime_a / datetime_b) is not supported by this catalog (use STAC FeatureCollection, GeoParquet, or pgSTAC)"
            .into(),
    )
}

fn resolve_catalog_scenes_to_uris(
    scenes: &[CatalogScene],
    requested_assets: &[String],
    allow_flat_fallback: bool,
) -> Vec<SceneUris> {
    let mut out = Vec::with_capacity(scenes.len());
    for sc in scenes {
        if let Some(uris) = sc.resolve_scene_uris(requested_assets, allow_flat_fallback)
            && !uris.is_empty()
        {
            out.push(uris);
        }
    }
    out
}

/// Pluggable spatial index for mosaic scene lookups.
///
/// Implementations can back this with an in-memory spatial grid ([`InMemoryCatalog`]),
/// a MosaicJSON quadkey index ([`MosaicJsonCatalog`]), an R-tree, or an external STAC /
/// GeoParquet index.
pub trait SceneCatalog: Send + Sync {
    /// Whether scene queries honor a wrapped or shifted WGS84 bbox as one
    /// footprint, applying ordering and scan limits across both halves.
    fn supports_wrapped_bbox(&self) -> bool {
        false
    }

    /// Return scene URIs whose bounding box intersects `[min_x, min_y, max_x, max_y]`
    /// (in EPSG:3857 meters), ordered front-to-back (descending priority).
    fn query_bbox_3857(&self, min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> Vec<String>;

    /// Return interned [`Arc<str>`] scene URIs whose bounding box intersects
    /// `[min_x, min_y, max_x, max_y]` (in EPSG:3857 meters), ordered front-to-back.
    ///
    /// In-memory catalogs ([`InMemoryCatalog`], [`MosaicJsonCatalog`]) override this to clone
    /// interned [`Arc<str>`] handles instead of allocating fresh `String` copies per query.
    fn query_bbox_3857_uris(
        &self,
        min_x: f64,
        min_y: f64,
        max_x: f64,
        max_y: f64,
    ) -> Vec<Arc<str>> {
        self.query_bbox_3857(min_x, min_y, max_x, max_y)
            .into_iter()
            .map(Arc::from)
            .collect()
    }

    /// Zero-box async spatial query returning interned [`Arc<str>`] scene URIs.
    ///
    /// Synchronous catalogs override this to return [`CatalogLookup::ok`] without boxing a
    /// future or cloning URI `String`s; asynchronous catalogs inherit the default delegation to
    /// [`Self::query_bbox_3857_async`].
    fn lookup_bbox_3857<'a>(
        &'a self,
        min_x: f64,
        min_y: f64,
        max_x: f64,
        max_y: f64,
        grid: Option<crate::coverage::SampleGrid>,
    ) -> CatalogLookup<'a, Vec<Arc<str>>> {
        CatalogLookup::pending(Box::pin(async move {
            Ok(self
                .query_bbox_3857_async(min_x, min_y, max_x, max_y, grid)
                .await?
                .into_iter()
                .map(Arc::from)
                .collect())
        }))
    }

    /// Zero-box async datetime-filtered spatial query returning interned [`Arc<str>`] URIs.
    fn lookup_bbox_3857_in_datetime<'a>(
        &'a self,
        min_x: f64,
        min_y: f64,
        max_x: f64,
        max_y: f64,
        range: &'a DatetimeRange,
        grid: Option<crate::coverage::SampleGrid>,
    ) -> CatalogLookup<'a, Vec<Arc<str>>> {
        CatalogLookup::pending(Box::pin(async move {
            Ok(self
                .query_bbox_3857_in_datetime_async(min_x, min_y, max_x, max_y, range, grid)
                .await?
                .into_iter()
                .map(Arc::from)
                .collect())
        }))
    }

    /// Zero-box async multi-asset, filter-aware query returning [`CatalogScene`] entries.
    fn lookup_scenes_3857<'a>(
        &'a self,
        q: &'a CatalogQuery,
    ) -> CatalogLookup<'a, Vec<CatalogScene>> {
        CatalogLookup::pending(self.query_scenes_3857_async(q))
    }

    /// Zero-box async query returning resolved per-scene asset URI(s) as [`SceneUris`].
    ///
    /// Avoids both `Box::pin` future allocation and intermediate [`CatalogScene`] / `BTreeMap`
    /// construction on synchronous catalogs when callers only need the ordered asset URIs.
    fn lookup_scene_uris_3857<'a>(
        &'a self,
        q: &'a CatalogQuery,
    ) -> CatalogLookup<'a, Vec<SceneUris>> {
        let allow_flat_fallback = !self.supports_named_assets();
        match self.lookup_scenes_3857(q).into_ready() {
            Ok(res) => CatalogLookup::ready(res.map(|scenes| {
                resolve_catalog_scenes_to_uris(&scenes, &q.assets, allow_flat_fallback)
            })),
            Err(lookup) => CatalogLookup::pending(Box::pin(async move {
                let scenes = lookup.await?;
                Ok(resolve_catalog_scenes_to_uris(
                    &scenes,
                    &q.assets,
                    allow_flat_fallback,
                ))
            })),
        }
    }

    /// Async query variant supporting lazy remote catalogs (e.g. STAC-GeoParquet `#716`) with
    /// optional pixel-coverage early exit via `SampleGrid`.
    fn query_bbox_3857_async<'a>(
        &'a self,
        min_x: f64,
        min_y: f64,
        max_x: f64,
        max_y: f64,
        _grid: Option<crate::coverage::SampleGrid>,
    ) -> CatalogFuture<'a, Vec<String>> {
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
    ) -> CatalogFuture<'a, Vec<CatalogScene>> {
        Box::pin(async move {
            if q.filter.is_some() || !q.collections.is_empty() {
                return Err(unsupported_filter_error());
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
            Ok(uris
                .into_iter()
                .map(CatalogScene::from_single_uri)
                .collect())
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
    ) -> CatalogFuture<'a, Vec<String>> {
        Box::pin(async move { Err(unsupported_datetime_error()) })
    }

    /// Optional WGS84 `[west, south, east, north]` catalog bounds.
    fn bounds_wgs84(&self) -> Option<[f64; 4]> {
        None
    }

    /// Lowest advertised tile zoom.
    fn minzoom(&self) -> u8 {
        0
    }

    /// Highest advertised tile zoom.
    fn maxzoom(&self) -> u8 {
        24
    }

    /// Catalog document version string.
    fn doc_version(&self) -> &str {
        "1.0.0"
    }

    /// Unique opaque monotonic generation folded into tile-cache keys so reopened or
    /// invalidated catalogs never collide with stale cached tiles or with other catalog instances.
    fn cache_generation(&self) -> u64 {
        0
    }

    /// Named assets available for selection.
    fn asset_names(&self) -> Vec<String> {
        Vec::new()
    }

    /// Whether the catalog can resolve a scene by STAC asset name.
    fn supports_named_assets(&self) -> bool {
        false
    }

    /// Describe the catalog bounds, tiling scheme and indexed scene count.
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

    /// Whether the index contains any scenes.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[inline]
fn lon_to_3857_x(lon: f64) -> f64 {
    (lon.clamp(-180.0, 180.0).to_radians() * WEB_MERCATOR_R).clamp(-ORIGIN_SHIFT, ORIGIN_SHIFT)
}

/// Convert WGS84 `[min_lon, min_lat, max_lon, max_lat]` (degrees) to EPSG:3857 meters.
///
/// Antimeridian-crossing boxes collapse to the full Web Mercator X span; internal
/// callers needing the exact two-sided footprint use `wgs84_bbox_to_3857_parts`.
pub fn wgs84_bbox_to_3857(bbox: [f64; 4]) -> [f64; 4] {
    let lon_to_x = lon_to_3857_x;
    let lat_to_y = |lat: f64| -> f64 {
        let clamped = lat
            .clamp(-WEB_MERCATOR_MAX_LAT, WEB_MERCATOR_MAX_LAT)
            .to_radians();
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
    [
        min_x.min(max_x),
        min_y.min(max_y),
        min_x.max(max_x),
        min_y.max(max_y),
    ]
}

/// Normalize a WGS84 longitude extent `[w, e]` into one or two closed intervals on `[-180, 180]`.
///
/// Handles canonical `[-180, 180]` boxes, explicit antimeridian crossings (`w > e`), multi-turn
/// shifted boxes (e.g. `[550, 560]`, `[-560, -550]`, `[180, 190]`, `[-190, -180]`), and
/// boxes spilling past `±180` (e.g. `[170, 190]`, `[530, 550]`). Full-globe and non-finite
/// extents map to `[(-180, 180)]`.
fn normalize_wgs84_lon_intervals(w: f64, e: f64) -> ((f64, f64), Option<(f64, f64)>) {
    if !(w.is_finite() && e.is_finite()) {
        return ((-180.0, 180.0), None);
    }
    if w > e {
        if (-180.0..=180.0).contains(&w) && (-180.0..=180.0).contains(&e) {
            return ((w, 180.0), Some((-180.0, e)));
        }
        return ((-180.0, 180.0), None);
    }
    let span = e - w;
    if span >= 360.0 - 1e-9 {
        return ((-180.0, 180.0), None);
    }
    if (-180.0..=180.0).contains(&w) && (-180.0..=180.0).contains(&e) {
        return ((w, e), None);
    }
    // Shift both endpoints independently by whole 360-degree turns so `w_norm` lands in
    // `[-180, 180)` without losing 1-ULP excursions past `±180` to span subtraction.
    let turns = ((w + 180.0) / 360.0).floor();
    let mut shift = turns * 360.0;
    let mut w_norm = w - shift;
    if w_norm >= 180.0 {
        shift += 360.0;
        w_norm = w - shift;
    } else if w_norm < -180.0 {
        shift -= 360.0;
        w_norm = w - shift;
    }
    let e_norm = e - shift;
    if e_norm <= 180.0 {
        (
            (w_norm.clamp(-180.0, 180.0), e_norm.clamp(-180.0, 180.0)),
            None,
        )
    } else {
        (
            (w_norm.clamp(-180.0, 180.0), 180.0),
            Some((-180.0, (e - (shift + 360.0)).clamp(-180.0, 180.0))),
        )
    }
}

/// Exact EPSG:3857 footprint of a WGS84 bbox: one rectangle, or for antimeridian-crossing
/// boxes the eastern-hemisphere part `[x(west), +MAX]` plus the western part `[-MAX, x(east)]`.
pub(crate) fn wgs84_bbox_to_3857_parts(bbox: [f64; 4]) -> ([f64; 4], Option<[f64; 4]>) {
    let lat_to_y = |lat: f64| -> f64 {
        let clamped = lat
            .clamp(-WEB_MERCATOR_MAX_LAT, WEB_MERCATOR_MAX_LAT)
            .to_radians();
        ((std::f64::consts::FRAC_PI_4 + clamped * 0.5).tan().ln() * WEB_MERCATOR_R)
            .clamp(-ORIGIN_SHIFT, ORIGIN_SHIFT)
    };
    let y0 = lat_to_y(bbox[1]);
    let y1 = lat_to_y(bbox[3]);
    let (min_y, max_y) = (y0.min(y1), y0.max(y1));
    let ((w0, e0), second) = normalize_wgs84_lon_intervals(bbox[0], bbox[2]);
    let first = [lon_to_3857_x(w0), min_y, lon_to_3857_x(e0), max_y];
    let second = second.map(|(w1, e1)| [lon_to_3857_x(w1), min_y, lon_to_3857_x(e1), max_y]);
    (first, second)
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
fn normalize_bbox(b: [f64; 4]) -> [f64; 4] {
    [
        b[0].min(b[2]),
        b[1].min(b[3]),
        b[0].max(b[2]),
        b[1].max(b[3]),
    ]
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

static NEXT_CACHE_GENERATION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Allocate a process-wide unique opaque monotonic cache generation (`>= 1`).
pub(crate) fn next_cache_generation() -> u64 {
    NEXT_CACHE_GENERATION.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

const INLINE_HITS_CAP: usize = 64;

/// Stack-first hit buffer for spatial grid queries.
///
/// Tracks strict monotonicity while pushing so single-cell queries (already strictly ascending
/// by construction in [`FlatGrid`]) skip both sorting and deduplication with zero heap
/// allocations.
struct SmallHits {
    buf: [u32; INLINE_HITS_CAP],
    len: usize,
    heap: Option<Vec<u32>>,
    needs_sort: bool,
    last: u32,
}

impl SmallHits {
    #[inline]
    fn new() -> Self {
        Self {
            buf: [0; INLINE_HITS_CAP],
            len: 0,
            heap: None,
            needs_sort: false,
            last: 0,
        }
    }

    #[inline]
    fn push(&mut self, idx: u32) {
        if let Some(ref mut v) = self.heap {
            if !v.is_empty() && idx <= self.last {
                self.needs_sort = true;
            }
            self.last = idx;
            v.push(idx);
            return;
        }
        if self.len > 0 && idx <= self.last {
            self.needs_sort = true;
        }
        self.last = idx;
        if self.len < INLINE_HITS_CAP {
            self.buf[self.len] = idx;
            self.len += 1;
        } else {
            let mut v = Vec::with_capacity(INLINE_HITS_CAP * 2);
            v.extend_from_slice(&self.buf);
            v.push(idx);
            self.heap = Some(v);
        }
    }

    #[inline]
    fn finish(&mut self) -> &[u32] {
        if let Some(ref mut v) = self.heap {
            if self.needs_sort && v.len() > 1 {
                v.sort_unstable();
                v.dedup();
            }
            v.as_slice()
        } else {
            if self.needs_sort && self.len > 1 {
                let slice = &mut self.buf[..self.len];
                slice.sort_unstable();
                let mut write = 1usize;
                for read in 1..slice.len() {
                    if slice[read] != slice[write - 1] {
                        slice[write] = slice[read];
                        write += 1;
                    }
                }
                self.len = write;
            }
            &self.buf[..self.len]
        }
    }
}

type NamedAssetMap = BTreeMap<String, String>;
type InternedNamedAssetMap = BTreeMap<Arc<str>, Arc<str>>;
type TimedAssetEntry = (SceneEntry, Option<(i128, i128)>, Option<NamedAssetMap>);
/// Internal index entry: a scene plus the western 3857 part of an antimeridian-split footprint.
type IndexEntry = (TimedAssetEntry, Option<[f64; 4]>);

/// High-speed two-tier CSR spatial grid index in EPSG:3857.
///
/// Scenes are sorted once at construction time by descending `priority`, so scene index
/// `0..len` directly encodes priority order. Small/medium scenes go into a `256×256` fine
/// CSR grid, larger scenes into a `32×32` coarse CSR grid, and global scenes into an
/// overflow list. Typical tile queries touch 1 fine cell + 1 coarse cell in `< 1 µs`.
pub struct InMemoryCatalog {
    uris: Vec<Arc<str>>,
    named_assets: Vec<Option<InternedNamedAssetMap>>,
    /// Footprint parts indexed by part id. Part `i < uris.len()` belongs to scene `i`; the
    /// western half of antimeridian-split scenes is appended after, owned per `extra_part_owner`.
    bboxes: Vec<[f64; 4]>,
    extra_part_owner: Vec<u32>,
    datetimes_ns: Vec<Option<(i128, i128)>>,
    has_datetimes: bool,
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

fn json_priority(
    value: Option<&serde_json::Value>,
    label: impl std::fmt::Display,
) -> Result<Option<i64>, crate::CatalogError> {
    match value {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(v) => v.as_i64().map(Some).ok_or_else(|| {
            crate::CatalogError::InvalidJson(format!(
                "{label} 'priority' must be a signed 64-bit integer or null"
            ))
        }),
    }
}

/// Map a UTC nanosecond timestamp to an `i64` priority key that preserves full
/// nanosecond ordering for all years `1677..=2262` and strictly outranks `i64::MIN`
/// (used for undated scenes, matching `Option<i128>` ordering in `GeoparquetCatalog`).
#[inline]
fn utc_ns_to_priority(ns: i128) -> i64 {
    ns.clamp((i64::MIN as i128) + 1, i64::MAX as i128) as i64
}

impl InMemoryCatalog {
    /// Index scene footprints by bounding box and descending priority. Equal priorities retain input order.
    pub fn new(entries: Vec<SceneEntry>) -> Self {
        let with_dt = entries.into_iter().map(|e| (e, None)).collect();
        Self::new_with_datetimes(with_dt)
    }

    /// Index scenes with optional acquisition intervals in Unix epoch nanoseconds.
    pub fn new_with_datetimes(entries: Vec<(SceneEntry, Option<(i128, i128)>)>) -> Self {
        let with_assets = entries
            .into_iter()
            .map(|(e, dt)| ((e, dt, None), None))
            .collect();
        Self::build_index(with_assets)
    }

    fn build_index(mut entries: Vec<IndexEntry>) -> Self {
        // Stable sort by descending priority so ties preserve input order.
        entries.sort_by_key(|((e, _, _), _)| std::cmp::Reverse(e.priority));

        let any_named_assets = entries.iter().any(|((_, _, a), _)| a.is_some());
        let mut has_datetimes = false;
        let mut interner: HashMap<String, Arc<str>, FastHasher> =
            HashMap::with_capacity_and_hasher(entries.len(), FastHasher::new());
        let mut intern = |s: String| -> Arc<str> {
            if let Some(existing) = interner.get(&s) {
                Arc::clone(existing)
            } else {
                let arc: Arc<str> = Arc::from(s.as_str());
                interner.insert(s, Arc::clone(&arc));
                arc
            }
        };

        let mut uris = Vec::with_capacity(entries.len());
        let mut named_assets = if any_named_assets {
            Vec::with_capacity(entries.len())
        } else {
            Vec::new()
        };
        let mut bboxes = Vec::with_capacity(entries.len());
        let mut datetimes_ns = Vec::with_capacity(entries.len());
        let mut fine_items = Vec::new();
        let mut coarse_items = Vec::new();
        let mut overflow = Vec::new();
        let n_scenes = entries.len();
        let mut west_parts = Vec::new();
        let mut extra_part_owner = Vec::new();

        let mut place = |idx: u32, bb: [f64; 4]| {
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
        };

        for (i, ((e, dt, assets), west)) in entries.into_iter().enumerate() {
            let idx = i as u32;
            let bb = normalize_bbox(e.bbox_3857);
            if let Some(w) = west {
                west_parts.push(normalize_bbox(w));
                extra_part_owner.push(idx);
            }
            uris.push(intern(e.uri));
            if any_named_assets {
                named_assets.push(assets.map(|map| {
                    map.into_iter()
                        .map(|(k, v)| (intern(k), intern(v)))
                        .collect()
                }));
            }
            bboxes.push(bb);
            if dt.is_some() {
                has_datetimes = true;
            }
            datetimes_ns.push(dt);
            place(idx, bb);
        }
        for (k, bb) in west_parts.into_iter().enumerate() {
            place((n_scenes + k) as u32, bb);
            bboxes.push(bb);
        }

        let fine = FlatGrid::build(FINE_DIM, &fine_items);
        let coarse = FlatGrid::build(COARSE_DIM, &coarse_items);

        Self {
            uris,
            named_assets,
            bboxes,
            extra_part_owner,
            datetimes_ns,
            has_datetimes,
            fine,
            coarse,
            overflow,
            instance_id: next_cache_generation(),
        }
    }

    fn query_hits_3857(&self, min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> SmallHits {
        let mut hits = SmallHits::new();
        self.push_hits_3857(&mut hits, min_x, min_y, max_x, max_y);
        hits
    }

    /// Hits for a [`CatalogQuery`]: when `wgs84_bbox` is provided, probe its normalized
    /// 3857 footprint part(s) (clipped to `bbox_3857`) so antimeridian-crossing and shifted
    /// queries do not fall back to a full-span rectangle.
    fn query_hits_for(&self, q: &CatalogQuery) -> SmallHits {
        let [min_x, min_y, max_x, max_y] = q.bbox_3857;
        if let Some((first, second)) = q.wgs84_bbox.map(wgs84_bbox_to_3857_parts) {
            let mut hits = SmallHits::new();
            for part in std::iter::once(first).chain(second) {
                let (x0, x1) = (part[0].max(min_x), part[2].min(max_x));
                if x0 <= x1 {
                    self.push_hits_3857(&mut hits, x0, min_y, x1, max_y);
                }
            }
            return hits;
        }
        self.query_hits_3857(min_x, min_y, max_x, max_y)
    }

    /// Scene index owning footprint part `part`.
    #[inline]
    fn part_owner(&self, part: u32) -> u32 {
        let n = self.uris.len() as u32;
        if part < n {
            part
        } else {
            self.extra_part_owner[(part - n) as usize]
        }
    }

    /// Push owning scene indices of all parts intersecting the rectangle. Split scenes may be
    /// pushed twice (or out of order); [`SmallHits::finish`] sorts and dedups by scene index,
    /// which is priority order, before any `scan_limit` is applied.
    fn push_hits_3857(&self, hits: &mut SmallHits, min_x: f64, min_y: f64, max_x: f64, max_y: f64) {
        if !self.fine.entries.is_empty() {
            let (fx0, fx1) = cell_range(min_x, max_x, FINE_DIM);
            let (fy0, fy1) = cell_range(min_y, max_y, FINE_DIM);
            for cy in fy0..=fy1 {
                for cx in fx0..=fx1 {
                    for &idx in self.fine.cell_slice(cx, cy) {
                        if bboxes_intersect(&self.bboxes[idx as usize], min_x, min_y, max_x, max_y)
                        {
                            hits.push(self.part_owner(idx));
                        }
                    }
                }
            }
        }

        if !self.coarse.entries.is_empty() {
            let (cx0, cx1) = cell_range(min_x, max_x, COARSE_DIM);
            let (cy0, cy1) = cell_range(min_y, max_y, COARSE_DIM);
            for cy in cy0..=cy1 {
                for cx in cx0..=cx1 {
                    for &idx in self.coarse.cell_slice(cx, cy) {
                        if bboxes_intersect(&self.bboxes[idx as usize], min_x, min_y, max_x, max_y)
                        {
                            hits.push(self.part_owner(idx));
                        }
                    }
                }
            }
        }

        if !self.overflow.is_empty() {
            for &idx in &self.overflow {
                if bboxes_intersect(&self.bboxes[idx as usize], min_x, min_y, max_x, max_y) {
                    hits.push(self.part_owner(idx));
                }
            }
        }
    }

    /// For `sort_by_datetime=true`, reorder hits newest-first by acquisition start, with
    /// undated scenes last and priority order breaking ties (matching the GeoParquet backend).
    fn datetime_order(&self, hits: &[u32], q: &CatalogQuery) -> Option<Vec<u32>> {
        if q.sort_by_datetime != Some(true) {
            return None;
        }
        let mut v = hits.to_vec();
        v.sort_by_key(|&i| {
            let ts = self.datetimes_ns.get(i as usize).copied().flatten();
            (std::cmp::Reverse(ts.map(|(lo, _)| lo)), i)
        });
        Some(v)
    }

    fn query_scenes_3857_sync(
        &self,
        q: &CatalogQuery,
    ) -> Result<Vec<CatalogScene>, crate::CatalogError> {
        if q.filter.is_some() || !q.collections.is_empty() {
            return Err(unsupported_filter_error());
        }
        let dt_range = match q.datetime.as_deref() {
            Some(dt) => Some(DatetimeRange::parse(dt)?),
            None => None,
        };
        if dt_range.is_some() && !self.has_datetimes {
            return Ok(Vec::new());
        }
        let limit = q.scan_limit.unwrap_or(usize::MAX);
        if limit == 0 {
            return Ok(Vec::new());
        }
        let mut hits = self.query_hits_for(q);
        let mut hit_slice = hits.finish();
        if hit_slice.is_empty() {
            return Ok(Vec::new());
        }
        let sorted;
        if let Some(v) = self.datetime_order(hit_slice, q) {
            sorted = v;
            hit_slice = &sorted;
        }
        let mut out = Vec::with_capacity(hit_slice.len().min(limit));
        for &idx in hit_slice {
            let i = idx as usize;
            if let Some(ref range) = dt_range
                && !self
                    .datetimes_ns
                    .get(i)
                    .copied()
                    .flatten()
                    .is_some_and(|iv| range.intersects(iv))
            {
                continue;
            }
            let scene = if q.assets.is_empty() {
                Some(CatalogScene::from_single_uri(
                    self.uris[i].as_ref().to_owned(),
                ))
            } else if let Some(assets) = self.named_assets.get(i).and_then(|a| a.as_ref()) {
                let mut selected = BTreeMap::new();
                let mut all_found = true;
                for name in &q.assets {
                    if let Some(href) = assets.get(name.as_str()) {
                        selected.insert(name.clone(), href.as_ref().to_owned());
                    } else {
                        all_found = false;
                        break;
                    }
                }
                all_found.then_some(CatalogScene {
                    id: None,
                    collection: None,
                    bbox_wgs84: None,
                    assets: selected,
                })
            } else {
                Some(CatalogScene::from_single_uri(
                    self.uris[i].as_ref().to_owned(),
                ))
            };
            if let Some(sc) = scene {
                out.push(sc);
                if out.len() >= limit {
                    break;
                }
            }
        }
        Ok(out)
    }

    fn query_scene_uris_3857_sync(
        &self,
        q: &CatalogQuery,
    ) -> Result<Vec<SceneUris>, crate::CatalogError> {
        if q.filter.is_some() || !q.collections.is_empty() {
            return Err(unsupported_filter_error());
        }
        let dt_range = match q.datetime.as_deref() {
            Some(dt) => Some(DatetimeRange::parse(dt)?),
            None => None,
        };
        if dt_range.is_some() && !self.has_datetimes {
            return Ok(Vec::new());
        }
        let limit = q.scan_limit.unwrap_or(usize::MAX);
        if limit == 0 {
            return Ok(Vec::new());
        }
        let mut hits = self.query_hits_for(q);
        let mut hit_slice = hits.finish();
        if hit_slice.is_empty() {
            return Ok(Vec::new());
        }
        let sorted;
        if let Some(v) = self.datetime_order(hit_slice, q) {
            sorted = v;
            hit_slice = &sorted;
        }
        // Hot fast path: no datetime filter and either no named assets requested or flat catalog.
        if dt_range.is_none() && (q.assets.is_empty() || self.named_assets.is_empty()) {
            let take = hit_slice.len().min(limit);
            let mut out = Vec::with_capacity(take);
            for &idx in &hit_slice[..take] {
                out.push(SceneUris::Single(Arc::clone(&self.uris[idx as usize])));
            }
            return Ok(out);
        }
        let mut out = Vec::with_capacity(hit_slice.len().min(limit));
        for &idx in hit_slice {
            let i = idx as usize;
            if let Some(ref range) = dt_range
                && !self
                    .datetimes_ns
                    .get(i)
                    .copied()
                    .flatten()
                    .is_some_and(|iv| range.intersects(iv))
            {
                continue;
            }
            let uris = if q.assets.is_empty() {
                Some(SceneUris::Single(Arc::clone(&self.uris[i])))
            } else if let Some(assets) = self.named_assets.get(i).and_then(|a| a.as_ref()) {
                if q.assets.len() == 1 {
                    assets
                        .get(q.assets[0].as_str())
                        .map(|href| SceneUris::Single(Arc::clone(href)))
                } else {
                    let mut selected = Vec::with_capacity(q.assets.len());
                    let mut all_found = true;
                    for name in &q.assets {
                        if let Some(href) = assets.get(name.as_str()) {
                            selected.push(Arc::clone(href));
                        } else {
                            all_found = false;
                            break;
                        }
                    }
                    all_found.then_some(SceneUris::Multi(selected))
                }
            } else {
                Some(SceneUris::Single(Arc::clone(&self.uris[i])))
            };
            if let Some(u) = uris {
                out.push(u);
                if out.len() >= limit {
                    break;
                }
            }
        }
        Ok(out)
    }

    /// Load a catalog from either:
    /// - A STAC `FeatureCollection` JSON (`{"type": "FeatureCollection", "features": [...]}`), or
    /// - A JSON array of objects (`[{"url": "...", "bbox": [minlon, minlat, maxlon, maxlat], "priority": 10}]`).
    ///
    /// For STAC items, `bbox` is WGS84 degrees; if an entry specifies `"bbox_3857"`, it is used directly.
    /// Priorities must be signed 64-bit JSON integers. STAC `properties.priority` takes
    /// precedence over feature-level `priority`. Missing or null values fall back to
    /// the next source, then the scene datetime.
    pub fn from_json_str(json: &str) -> Result<Self, crate::CatalogError> {
        let val: serde_json::Value = serde_json::from_str(json)
            .map_err(|e| crate::CatalogError::InvalidJson(format!("invalid catalog JSON: {e}")))?;
        Self::from_json_value(&val)
    }

    fn from_json_value(val: &serde_json::Value) -> Result<Self, crate::CatalogError> {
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
                let (bbox_3857, west) = parse_entry_bbox_checked(item).map_err(|reason| {
                    crate::CatalogError::InvalidJson(format!("catalog entry {i} {reason}"))
                })?;
                let dt = extract_json_datetime_interval(item);
                let priority =
                    json_priority(item.get("priority"), format_args!("catalog entry {i}"))?
                        .or_else(|| dt.map(|(lo, _)| utc_ns_to_priority(lo)))
                        .unwrap_or(i64::MIN);
                entries.push((
                    (
                        SceneEntry {
                            uri,
                            bbox_3857,
                            priority,
                        },
                        dt,
                        None,
                    ),
                    west,
                ));
            }
            if entries.is_empty() {
                return Err(crate::CatalogError::InvalidJson(
                    "catalog contains no scenes".into(),
                ));
            }
            return Ok(Self::build_index(entries));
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
                let (bbox_3857, west) = parse_entry_bbox_checked(feat).map_err(|reason| {
                    crate::CatalogError::InvalidJson(format!("{label} {reason}"))
                })?;
                let uri = extract_stac_feature_uri(feat).ok_or_else(|| {
                    crate::CatalogError::InvalidJson(format!("{label} has no usable raster asset"))
                })?;
                let named = extract_stac_feature_named_assets(feat);
                let dt = extract_json_datetime_interval(feat);
                let priority = json_priority(
                    feat.get("properties").and_then(|p| p.get("priority")),
                    &label,
                )?
                .or(json_priority(feat.get("priority"), &label)?)
                .or_else(|| dt.map(|(lo, _)| utc_ns_to_priority(lo)))
                .unwrap_or(i64::MIN);
                stac_entries.push((
                    (
                        SceneEntry {
                            uri,
                            bbox_3857,
                            priority,
                        },
                        dt,
                        named,
                    ),
                    west,
                ));
            }
            if stac_entries.is_empty() {
                return Err(crate::CatalogError::InvalidJson(
                    "catalog contains no scenes".into(),
                ));
            }
            return Ok(Self::build_index(stac_entries));
        }

        Err(crate::CatalogError::InvalidJson(
            "expected JSON array or STAC FeatureCollection with 'features'".into(),
        ))
    }

    /// Read and index a local scene catalog document.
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
            map.retain(|_, u| {
                cogzilla_io::check_child_uri_allowed(parent_uri, u, "catalog").is_ok()
            });
        }
    }
}

impl SceneCatalog for InMemoryCatalog {
    fn supports_wrapped_bbox(&self) -> bool {
        true
    }

    fn query_bbox_3857(&self, min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> Vec<String> {
        let mut hits = self.query_hits_3857(min_x, min_y, max_x, max_y);
        let slice = hits.finish();
        let mut out = Vec::with_capacity(slice.len());
        for &idx in slice {
            out.push(self.uris[idx as usize].as_ref().to_owned());
        }
        out
    }

    fn query_bbox_3857_uris(
        &self,
        min_x: f64,
        min_y: f64,
        max_x: f64,
        max_y: f64,
    ) -> Vec<Arc<str>> {
        let mut hits = self.query_hits_3857(min_x, min_y, max_x, max_y);
        let slice = hits.finish();
        let mut out = Vec::with_capacity(slice.len());
        for &idx in slice {
            out.push(Arc::clone(&self.uris[idx as usize]));
        }
        out
    }

    fn lookup_bbox_3857<'a>(
        &'a self,
        min_x: f64,
        min_y: f64,
        max_x: f64,
        max_y: f64,
        _grid: Option<crate::coverage::SampleGrid>,
    ) -> CatalogLookup<'a, Vec<Arc<str>>> {
        CatalogLookup::ok(self.query_bbox_3857_uris(min_x, min_y, max_x, max_y))
    }

    fn lookup_bbox_3857_in_datetime<'a>(
        &'a self,
        min_x: f64,
        min_y: f64,
        max_x: f64,
        max_y: f64,
        range: &'a DatetimeRange,
        _grid: Option<crate::coverage::SampleGrid>,
    ) -> CatalogLookup<'a, Vec<Arc<str>>> {
        if !self.has_datetimes {
            return CatalogLookup::ok(Vec::new());
        }
        let mut hits = self.query_hits_3857(min_x, min_y, max_x, max_y);
        let slice = hits.finish();
        let mut out = Vec::new();
        for &idx in slice {
            if self
                .datetimes_ns
                .get(idx as usize)
                .copied()
                .flatten()
                .is_some_and(|iv| range.intersects(iv))
            {
                out.push(Arc::clone(&self.uris[idx as usize]));
            }
        }
        CatalogLookup::ok(out)
    }

    fn lookup_scenes_3857<'a>(
        &'a self,
        q: &'a CatalogQuery,
    ) -> CatalogLookup<'a, Vec<CatalogScene>> {
        CatalogLookup::ready(self.query_scenes_3857_sync(q))
    }

    fn lookup_scene_uris_3857<'a>(
        &'a self,
        q: &'a CatalogQuery,
    ) -> CatalogLookup<'a, Vec<SceneUris>> {
        CatalogLookup::ready(self.query_scene_uris_3857_sync(q))
    }

    fn query_bbox_3857_in_datetime_async<'a>(
        &'a self,
        min_x: f64,
        min_y: f64,
        max_x: f64,
        max_y: f64,
        range: &'a DatetimeRange,
        _grid: Option<crate::coverage::SampleGrid>,
    ) -> CatalogFuture<'a, Vec<String>> {
        let out: Vec<String> = if !self.has_datetimes {
            Vec::new()
        } else {
            let mut hits = self.query_hits_3857(min_x, min_y, max_x, max_y);
            hits.finish()
                .iter()
                .copied()
                .filter(|&idx| {
                    self.datetimes_ns
                        .get(idx as usize)
                        .copied()
                        .flatten()
                        .is_some_and(|iv| range.intersects(iv))
                })
                .map(|idx| self.uris[idx as usize].as_ref().to_owned())
                .collect()
        };
        Box::pin(async move { Ok(out) })
    }

    fn query_scenes_3857_async<'a>(
        &'a self,
        q: &'a CatalogQuery,
    ) -> CatalogFuture<'a, Vec<CatalogScene>> {
        let res = self.query_scenes_3857_sync(q);
        Box::pin(async move { res })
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

    fn asset_names(&self) -> Vec<String> {
        let mut names = std::collections::BTreeSet::new();
        for map in self.named_assets.iter().flatten() {
            for key in map.keys() {
                names.insert(key.as_ref());
            }
        }
        names.into_iter().map(str::to_owned).collect()
    }

    fn supports_named_assets(&self) -> bool {
        true
    }

    fn cache_generation(&self) -> u64 {
        self.instance_id
    }
}

pub(crate) fn parse_bbox4(v: &serde_json::Value) -> Option<[f64; 4]> {
    cogzilla_raster::Bounds::from_bbox_ordinates(v.as_array()?, serde_json::Value::as_f64)
        .map(cogzilla_raster::Bounds::to_array)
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

/// Derive a WGS84 `[min_lon, min_lat, max_lon, max_lat]` bounding box from a GeoJSON geometry.
fn geojson_geometry_bbox(geom: &serde_json::Value) -> Option<[f64; 4]> {
    use cogzilla_raster::geojson::{
        GeoJsonError, GeoJsonLimits, GeoJsonMode, GeoJsonVisitor, walk_geojson_geometry,
    };

    struct BboxAcc {
        min_x: f64,
        min_y: f64,
        max_x: f64,
        max_y: f64,
        count: usize,
    }

    impl GeoJsonVisitor for BboxAcc {
        type Error = GeoJsonError;

        fn on_xy(&mut self, [x, y]: [f64; 2]) -> Result<(), GeoJsonError> {
            self.min_x = self.min_x.min(x);
            self.min_y = self.min_y.min(y);
            self.max_x = self.max_x.max(x);
            self.max_y = self.max_y.max(y);
            self.count += 1;
            Ok(())
        }
    }

    let mut acc = BboxAcc {
        min_x: f64::INFINITY,
        min_y: f64::INFINITY,
        max_x: f64::NEG_INFINITY,
        max_y: f64::NEG_INFINITY,
        count: 0,
    };
    let limits = GeoJsonLimits {
        max_node_depth: 32,
        max_collection_levels: None,
        max_leaves: None,
    };
    walk_geojson_geometry(geom, GeoJsonMode::Strict, limits, &mut acc).ok()?;
    (acc.count > 0).then_some([acc.min_x, acc.min_y, acc.max_x, acc.max_y])
}

/// Primary EPSG:3857 footprint plus the western part of an antimeridian-split WGS84 bbox.
type FootprintParts = ([f64; 4], Option<[f64; 4]>);

fn parse_entry_bbox_checked(obj: &serde_json::Value) -> Result<FootprintParts, &'static str> {
    if let Some(v) = obj.get("bbox_3857")
        && !v.is_null()
    {
        return Ok((parse_bbox4(v).ok_or("has invalid bbox_3857")?, None));
    }
    if let Some(v) = obj.get("bbox")
        && !v.is_null()
    {
        let bb = parse_bbox4(v).ok_or("has invalid bbox")?;
        return Ok(wgs84_bbox_to_3857_parts(bb));
    }
    if let Some(geom) = obj.get("geometry")
        && !geom.is_null()
    {
        // A bbox over raw coordinates cannot see a crossing; keep the conservative envelope.
        let bb = geojson_geometry_bbox(geom).ok_or("has invalid geometry")?;
        return Ok((wgs84_bbox_to_3857(bb), None));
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
        let mask = 1u32.checked_shl(u32::from(i - 1)).unwrap_or(0);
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

#[inline]
const fn pack_xy(tx: u32, ty: u32) -> u64 {
    ((tx as u64) << 32) | (ty as u64)
}

const INLINE_BITSET_WORDS: usize = 16; // 1024 unique URIs on stack, zero heap allocations.

enum UriIdSet {
    Inline([u64; INLINE_BITSET_WORDS]),
    Heap(Vec<u64>),
}

impl UriIdSet {
    #[inline]
    fn new(universe: usize) -> Self {
        let words = universe.div_ceil(64);
        if words <= INLINE_BITSET_WORDS {
            Self::Inline([0; INLINE_BITSET_WORDS])
        } else {
            Self::Heap(vec![0; words])
        }
    }

    #[inline]
    fn insert(&mut self, id: u32) -> bool {
        let idx = id as usize;
        let word = idx >> 6;
        let mask = 1u64 << (idx & 63);
        let slot = match self {
            Self::Inline(arr) => &mut arr[word],
            Self::Heap(v) => &mut v[word],
        };
        let was_new = (*slot & mask) == 0;
        *slot |= mask;
        was_new
    }
}

#[derive(Clone, Copy)]
struct IndexedTile {
    morton: u64,
    tx: u32,
    ty: u32,
    offset: u32,
    len: u32,
}

/// MosaicJSON 0.0.2 / 0.0.3 quadkey-indexed spatial catalog.
///
/// Implements [`SceneCatalog`] so MosaicJSON documents can be queried through the same
/// spatial catalog interface as STAC and in-memory catalogs.
pub struct MosaicJsonCatalog {
    /// MosaicJSON format version.
    pub version: String,
    /// Version of the mosaic document.
    pub doc_version: String,
    /// Optional display name.
    pub name: Option<String>,
    /// Minimum advertised tile zoom.
    pub minzoom: u8,
    /// Maximum advertised tile zoom.
    pub maxzoom: u8,
    /// Zoom level used to index assets by quadkey.
    pub quadkey_zoom: u8,
    /// WGS84 bounding box in west, south, east, north order.
    pub bounds: [f64; 4],
    /// Original parsed MosaicJSON document.
    pub raw_json: serde_json::Value,
    /// Interned unique asset URIs across all indexed quadkeys.
    uri_pool: Vec<Arc<str>>,
    /// Flat contiguous array of `uri_pool` indices referenced by `tiles_by_xy` and `sorted_tiles`.
    tile_uri_ids: Vec<u32>,
    /// Packed `(tx << 32) | ty` -> `(offset, len)` into `tile_uri_ids` for quadkeys at `quadkey_zoom`.
    tiles_by_xy: HashMap<u64, (u32, u32), FastHasher>,
    /// Pre-sorted (by Morton / lexicographical quadkey order) tiles at `quadkey_zoom` for zoomed-out scans.
    sorted_tiles: Vec<IndexedTile>,
    /// Sorted list of all non-empty quadkey strings (for `info_json()` and `len()`).
    quadkeys: Vec<String>,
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
            .field("tile_count", &self.quadkeys.len())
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
    /// Parse a MosaicJSON document and index its tile assets.
    pub fn from_json_str(json: &str) -> Result<Self, crate::CatalogError> {
        let val: serde_json::Value = serde_json::from_str(json)
            .map_err(|e| crate::CatalogError::InvalidJson(format!("invalid MosaicJSON: {e}")))?;
        Self::from_json_value(val)
    }

    fn from_json_value(val: serde_json::Value) -> Result<Self, crate::CatalogError> {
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
                // GeoJSON also permits six ordinates. MosaicJSON bounds are strictly 2D.
                let bounds = v
                    .as_array()
                    .filter(|a| a.len() == 4)
                    .and_then(|_| parse_bbox4(v));
                let b = bounds.ok_or_else(|| {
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
        let mut uri_pool: Vec<Arc<str>> = Vec::new();
        // Track the last tile offset alongside each ID so even single-key
        // lookups can take a unique prefix without a per-query set.
        let mut uri_intern: HashMap<String, (u32, u32), FastHasher> =
            HashMap::with_hasher(FastHasher::new());
        let mut tile_uri_ids: Vec<u32> = Vec::new();
        let mut raw_tiles: Vec<(String, u32, u32)> = Vec::with_capacity(tiles_obj.len());
        let mut quadkeys: Vec<String> = Vec::with_capacity(tiles_obj.len());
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
            let start = tile_uri_ids.len() as u32;
            for u in urls {
                let s = u.as_str().ok_or_else(|| {
                    crate::CatalogError::InvalidJson(format!(
                        "MosaicJSON 'tiles[{qk}]' entries must be strings"
                    ))
                })?;
                let resolved = apply_asset_prefix(asset_prefix, s);
                let id = if let Some((existing_id, last_start)) = uri_intern.get_mut(&resolved) {
                    if *last_start == start {
                        continue;
                    }
                    *last_start = start;
                    *existing_id
                } else {
                    let next_id = uri_pool.len() as u32;
                    let arc: Arc<str> = Arc::from(resolved.as_str());
                    uri_pool.push(arc);
                    uri_intern.insert(resolved, (next_id, start));
                    next_id
                };
                tile_uri_ids.push(id);
            }
            let len = (tile_uri_ids.len() as u32) - start;
            if len > 0 {
                quadkeys.push(qk.clone());
                raw_tiles.push((qk.clone(), start, len));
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
        for qk in tiles_obj.keys() {
            if qk.len() != quadkey_zoom as usize {
                return Err(crate::CatalogError::InvalidJson(format!(
                    "MosaicJSON 'tiles' key '{qk}' has length {}, expected quadkey_zoom {quadkey_zoom}",
                    qk.len()
                )));
            }
        }
        quadkeys.sort_unstable();

        let mut tiles_by_xy: HashMap<u64, (u32, u32), FastHasher> =
            HashMap::with_capacity_and_hasher(raw_tiles.len(), FastHasher::new());
        let mut sorted_tiles: Vec<IndexedTile> = Vec::with_capacity(raw_tiles.len());
        for (qk, offset, len) in raw_tiles {
            let Some((tx, ty, morton)) = quadkey_to_tile_and_morton(&qk) else {
                return Err(crate::CatalogError::InvalidJson(format!(
                    "MosaicJSON 'tiles' key '{qk}' is not a valid quadkey at zoom {quadkey_zoom}"
                )));
            };
            tiles_by_xy.insert(pack_xy(tx, ty), (offset, len));
            sorted_tiles.push(IndexedTile {
                morton,
                tx,
                ty,
                offset,
                len,
            });
        }
        sorted_tiles.sort_unstable_by_key(|t| t.morton);

        Ok(Self {
            version,
            doc_version,
            name,
            minzoom,
            maxzoom,
            quadkey_zoom,
            bounds,
            raw_json: val,
            uri_pool,
            tile_uri_ids,
            tiles_by_xy,
            sorted_tiles,
            quadkeys,
            instance_id: next_cache_generation(),
        })
    }

    /// Return an example asset URI from a nonempty tile entry.
    pub fn first_asset(&self) -> Option<&str> {
        self.uri_pool.first().map(Arc::as_ref)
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
        for u in &self.uri_pool {
            cogzilla_io::check_child_uri_allowed(parent_uri, u, "MosaicJSON")?;
        }
        Ok(())
    }

    /// Describe this mosaic, its bounds and its indexed quadkeys.
    pub fn info_json(&self) -> serde_json::Value {
        serde_json::json!({
            "bounds": self.bounds,
            "crs": "http://www.opengis.net/def/crs/EPSG/0/4326",
            "name": self.name.as_deref().unwrap_or("mosaic"),
            "quadkeys": &self.quadkeys,
            "mosaic_tilematrixset": "WebMercatorQuad",
            "mosaic_minzoom": self.minzoom,
            "mosaic_maxzoom": self.maxzoom,
            "mosaicjson": self.version,
            "minzoom": self.minzoom,
            "maxzoom": self.maxzoom,
            "quadkey_zoom": self.quadkey_zoom,
            "tiles_count": self.quadkeys.len(),
        })
    }

    #[inline]
    fn resolve_bbox_tile_range(
        &self,
        min_x: f64,
        min_y: f64,
        max_x: f64,
        max_y: f64,
    ) -> Option<(u32, u32, u32, u32)> {
        if !min_x.is_finite()
            || !min_y.is_finite()
            || !max_x.is_finite()
            || !max_y.is_finite()
            || min_x > max_x
            || min_y > max_y
        {
            return None;
        }
        let n = 1u32 << self.quadkey_zoom;
        let tile_span = WORLD_SPAN / f64::from(n);
        let axis_range = |min: f64, max: f64| {
            // Adding the world offset can introduce a few ULPs at the scale of the grid.
            let normalize = |v: f64| {
                let t = (v + ORIGIN_SHIFT) / tile_span;
                let edge = t.round();
                if (t - edge).abs() <= 2.0 * f64::EPSILON * f64::from(n) {
                    edge
                } else {
                    t
                }
            };
            if min == max {
                // Points belong to the tile starting here, except at the outer world edge.
                if !(-ORIGIN_SHIFT..=ORIGIN_SHIFT).contains(&min) {
                    return None;
                }
                let tile = (normalize(min).floor() as u32).min(n - 1);
                return Some((tile, tile));
            }
            let mut start = normalize(min).floor();
            let mut end = normalize(max).ceil();
            if start == end {
                // Both endpoints rounded to one edge. Recover the sides touched in
                // meters, before adding the world offset loses the interval.
                let edge = (start - f64::from(n) / 2.0) * tile_span;
                if min < edge {
                    start -= 1.0;
                }
                if max > edge {
                    end += 1.0;
                }
            }
            let start = start.max(0.0);
            let end = end.min(f64::from(n));
            (start < end).then(|| (start as u32, end as u32 - 1))
        };
        let (x0, x1) = axis_range(min_x, max_x)?;
        // Web Mercator Y increases northwards while XYZ tile y increases southwards.
        let (y0, y1) = axis_range(-max_y, -min_y)?;
        Some((x0, x1, y0, y1))
    }

    fn query_uris_into<T>(
        &self,
        min_x: f64,
        min_y: f64,
        max_x: f64,
        max_y: f64,
        limit: usize,
        mut map_uri: impl FnMut(&Arc<str>) -> T,
    ) -> Vec<T> {
        if limit == 0 || self.tiles_by_xy.is_empty() {
            return Vec::new();
        }
        let Some((cx0, cx1, cy0, cy1)) = self.resolve_bbox_tile_range(min_x, min_y, max_x, max_y)
        else {
            return Vec::new();
        };

        // Fast path: single quadkey hit (all requests at z >= quadkey_zoom).
        // Zero String quadkey formatting, zero HashSet, exact single Vec allocation.
        if cx0 == cx1 && cy0 == cy1 {
            let Some(&(offset, len)) = self.tiles_by_xy.get(&pack_xy(cx0, cy0)) else {
                return Vec::new();
            };
            let start = offset as usize;
            let take = (len as usize).min(limit);
            let mut out = Vec::with_capacity(take);
            for &id in &self.tile_uri_ids[start..start + take] {
                out.push(map_uri(&self.uri_pool[id as usize]));
            }
            return out;
        }

        // Multi-quadkey overview request: stack bitset deduplication over dense u32 URI IDs.
        let span_tiles = (cx1 - cx0 + 1) as u64 * (cy1 - cy0 + 1) as u64;
        let mut out = Vec::new();
        let mut seen = UriIdSet::new(self.uri_pool.len());
        if span_tiles <= 4096 {
            'outer: for ty in cy0..=cy1 {
                for tx in cx0..=cx1 {
                    if let Some(&(offset, len)) = self.tiles_by_xy.get(&pack_xy(tx, ty)) {
                        let start = offset as usize;
                        let end = start + len as usize;
                        for &id in &self.tile_uri_ids[start..end] {
                            if seen.insert(id) {
                                out.push(map_uri(&self.uri_pool[id as usize]));
                                if out.len() >= limit {
                                    break 'outer;
                                }
                            }
                        }
                    }
                }
            }
        } else {
            // Very zoomed-out request: iterate pre-sorted indexed tiles in exact lexicographical
            // quadkey order with zero intermediate Vec allocation or sorting.
            'outer_zoom: for t in &self.sorted_tiles {
                if t.tx >= cx0 && t.tx <= cx1 && t.ty >= cy0 && t.ty <= cy1 {
                    let start = t.offset as usize;
                    let end = start + t.len as usize;
                    for &id in &self.tile_uri_ids[start..end] {
                        if seen.insert(id) {
                            out.push(map_uri(&self.uri_pool[id as usize]));
                            if out.len() >= limit {
                                break 'outer_zoom;
                            }
                        }
                    }
                }
            }
        }
        out
    }

    fn validate_query(&self, q: &CatalogQuery) -> Result<(), crate::CatalogError> {
        if q.filter.is_some() || !q.collections.is_empty() {
            return Err(unsupported_filter_error());
        }
        if let Some(ref dt) = q.datetime {
            let _ = DatetimeRange::parse(dt)?;
            return Err(unsupported_datetime_error());
        }
        Ok(())
    }
}

impl SceneCatalog for MosaicJsonCatalog {
    fn query_bbox_3857(&self, min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> Vec<String> {
        self.query_uris_into(min_x, min_y, max_x, max_y, usize::MAX, |u| {
            u.as_ref().to_owned()
        })
    }

    fn query_bbox_3857_uris(
        &self,
        min_x: f64,
        min_y: f64,
        max_x: f64,
        max_y: f64,
    ) -> Vec<Arc<str>> {
        self.query_uris_into(min_x, min_y, max_x, max_y, usize::MAX, Arc::clone)
    }

    fn lookup_bbox_3857<'a>(
        &'a self,
        min_x: f64,
        min_y: f64,
        max_x: f64,
        max_y: f64,
        _grid: Option<crate::coverage::SampleGrid>,
    ) -> CatalogLookup<'a, Vec<Arc<str>>> {
        CatalogLookup::ok(self.query_bbox_3857_uris(min_x, min_y, max_x, max_y))
    }

    fn lookup_bbox_3857_in_datetime<'a>(
        &'a self,
        _min_x: f64,
        _min_y: f64,
        _max_x: f64,
        _max_y: f64,
        _range: &'a DatetimeRange,
        _grid: Option<crate::coverage::SampleGrid>,
    ) -> CatalogLookup<'a, Vec<Arc<str>>> {
        CatalogLookup::err(unsupported_datetime_error())
    }

    fn lookup_scenes_3857<'a>(
        &'a self,
        q: &'a CatalogQuery,
    ) -> CatalogLookup<'a, Vec<CatalogScene>> {
        if let Err(e) = self.validate_query(q) {
            return CatalogLookup::err(e);
        }
        let [min_x, min_y, max_x, max_y] = q.bbox_3857;
        let limit = q.scan_limit.unwrap_or(usize::MAX);
        let scenes = self.query_uris_into(min_x, min_y, max_x, max_y, limit, |u| {
            CatalogScene::from_single_uri(u.as_ref().to_owned())
        });
        CatalogLookup::ok(scenes)
    }

    fn lookup_scene_uris_3857<'a>(
        &'a self,
        q: &'a CatalogQuery,
    ) -> CatalogLookup<'a, Vec<SceneUris>> {
        if let Err(e) = self.validate_query(q) {
            return CatalogLookup::err(e);
        }
        let [min_x, min_y, max_x, max_y] = q.bbox_3857;
        let limit = q.scan_limit.unwrap_or(usize::MAX);
        let uris = self.query_uris_into(min_x, min_y, max_x, max_y, limit, |u| {
            SceneUris::Single(Arc::clone(u))
        });
        CatalogLookup::ok(uris)
    }

    fn query_scenes_3857_async<'a>(
        &'a self,
        q: &'a CatalogQuery,
    ) -> CatalogFuture<'a, Vec<CatalogScene>> {
        let res = match self.validate_query(q) {
            Ok(()) => {
                let [min_x, min_y, max_x, max_y] = q.bbox_3857;
                let limit = q.scan_limit.unwrap_or(usize::MAX);
                Ok(
                    self.query_uris_into(min_x, min_y, max_x, max_y, limit, |u| {
                        CatalogScene::from_single_uri(u.as_ref().to_owned())
                    }),
                )
            }
            Err(e) => Err(e),
        };
        Box::pin(async move { res })
    }

    fn bounds_wgs84(&self) -> Option<[f64; 4]> {
        if self.bounds.iter().all(|v| v.is_finite())
            && self.bounds[0] < self.bounds[2]
            && self.bounds[1] < self.bounds[3]
        {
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
        self.quadkeys.len()
    }

    fn cache_generation(&self) -> u64 {
        self.instance_id
    }
}

/// Decode a Bing/MosaicJSON quadkey string into `(tx, ty, morton)`.
///
/// For equal-length quadkeys (`len <= 30`), `morton` preserves exact lexicographical ordering.
fn quadkey_to_tile_and_morton(qk: &str) -> Option<(u32, u32, u64)> {
    if qk.len() > 30 {
        return None;
    }
    let mut tx = 0u32;
    let mut ty = 0u32;
    let mut morton = 0u64;
    for b in qk.bytes() {
        tx <<= 1;
        ty <<= 1;
        morton <<= 2;
        match b {
            b'0' => {}
            b'1' => {
                tx |= 1;
                morton |= 1;
            }
            b'2' => {
                ty |= 1;
                morton |= 2;
            }
            b'3' => {
                tx |= 1;
                ty |= 1;
                morton |= 3;
            }
            _ => return None,
        }
    }
    Some((tx, ty, morton))
}

#[cfg(test)]
fn quadkey_to_tile(qk: &str) -> Option<(u32, u32)> {
    quadkey_to_tile_and_morton(qk).map(|(tx, ty, _)| (tx, ty))
}

fn load_catalog_json_inner(
    json: &str,
    parent_uri: Option<&str>,
) -> Result<Arc<dyn SceneCatalog>, crate::CatalogError> {
    let val: serde_json::Value = serde_json::from_str(json)
        .map_err(|e| crate::CatalogError::InvalidJson(format!("invalid catalog JSON: {e}")))?;
    if val.get("mosaicjson").is_some() && val.get("tiles").is_some() {
        let cat = MosaicJsonCatalog::from_json_value(val)?;
        if let Some(parent) = parent_uri {
            cat.validate_for_parent_uri(parent)?;
        }
        return Ok(Arc::new(cat));
    }
    let mut cat = InMemoryCatalog::from_json_value(&val)?;
    if let Some(parent) = parent_uri {
        cat.validate_for_parent_uri(parent)?;
        cat.retain_allowed_named_assets(parent);
    }
    Ok(Arc::new(cat))
}

/// Auto-detect and parse any supported catalog JSON format:
/// 1. MosaicJSON (`{"mosaicjson": ..., "tiles": {...}}`)
/// 2. STAC `FeatureCollection` (`{"features": [...]}`)
/// 3. Simple JSON array (`[{"url": ..., "bbox": [...]}]`)
pub fn load_catalog_json_str(json: &str) -> Result<Arc<dyn SceneCatalog>, crate::CatalogError> {
    load_catalog_json_inner(json, None)
}

/// Like [`load_catalog_json_str`], additionally enforcing that a remote `parent_uri` never
/// references local filesystem paths or `file://` URIs (returning
/// [`CatalogError::Io(IoError::Forbidden)`](crate::CatalogError::Io)) and honoring
/// `COGZILLA_ALLOWED_URL_PREFIXES`.
pub fn load_catalog_json_str_for_uri(
    json: &str,
    parent_uri: &str,
) -> Result<Arc<dyn SceneCatalog>, crate::CatalogError> {
    load_catalog_json_inner(json, Some(parent_uri))
}

/// Read a local catalog document and select its spatial index implementation.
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
mod tests;

#[cfg(test)]
mod antimeridian_tests;
