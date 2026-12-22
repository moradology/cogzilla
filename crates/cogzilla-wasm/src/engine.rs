//! Target-agnostic WASM rendering engine built directly on `cogzilla-tiler<WasmByteStore>`.
//!
//! Routes all COG, multi-COG, mosaic, and Zarr rendering through [`TilerContext`],
//! [`CogReader`], [`MultiCogReader`], `MosaicReader`, and `ZarrReader`.

use std::borrow::Cow;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::Duration;

use rustc_hash::FxHashMap;

use bytes::Bytes;
use cogzilla_tiler::{
    CogReader, ColormapName, ColormapSpace, CustomColormapLookup, DatasetReader, IoError,
    MultiCogReader, OutputFormat, RenderPlan, RenderStyle, ResampleMode, TilerContext, TilerError,
    TilerOutputFormat,
};
#[cfg(feature = "zarr")]
use cogzilla_tiler::{
    CoordValues, ZarrCaches, ZarrError, ZarrOpenOpts, ZarrReader, read_coord_1d_values,
};
#[cfg(feature = "mosaic")]
use cogzilla_tiler::{
    InMemoryCatalog, MosaicQuery, MosaicReader, OpenedCog, SceneEntry, Selection,
    wgs84_bbox_to_3857,
};
use futures_util::future::try_join_all;
use futures_util::stream::{FuturesUnordered, StreamExt};

use crate::batch::{
    BatchAssembler, BatchTileFormat, DEFAULT_BATCH_CONCURRENCY, MAX_BATCH_OUTPUT_BYTES,
    MAX_BATCH_TILES, WasmTileBatch,
};
#[cfg(feature = "mosaic")]
use crate::options::parse_pixel_selection;
use crate::options::{
    CogMetadata, RenderOptions, WasmCacheStats, build_render_plan_with_parsed, non_empty_trimmed,
    parse_colormap, parse_opt_colormap, parse_resample, resolve_tile_geobox_with_tms,
    resolve_tms_def,
};
#[cfg(feature = "vector")]
use crate::options::{TerrainTileOptions, ViewshedOptions};
#[cfg(feature = "zarr")]
use crate::options::{ZarrMetadata, ZarrRenderOptions, split_zarr_sel_shorthands};
use crate::store::WasmByteStore;

/// Structured error returned by [`WasmEngine`] and converted to a JS `Error` with `.code` on
/// `wasm32`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WasmError {
    pub code: &'static str,
    pub message: String,
}

impl WasmError {
    pub const BAD_REQUEST: &'static str = "BAD_REQUEST";
    pub const NOT_FOUND: &'static str = "NOT_FOUND";
    pub const UNSUPPORTED: &'static str = "UNSUPPORTED";
    pub const OUTPUT_LIMIT_EXCEEDED: &'static str = "OUTPUT_LIMIT_EXCEEDED";
    pub const IO_ERROR: &'static str = "IO_ERROR";
    pub const INTERNAL: &'static str = "INTERNAL";

    pub fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }

    pub fn bad_request(message: impl Into<String>) -> Self {
        Self::new(Self::BAD_REQUEST, message)
    }

    pub fn not_found(message: impl Into<String>) -> Self {
        Self::new(Self::NOT_FOUND, message)
    }

    pub fn unsupported(message: impl Into<String>) -> Self {
        Self::new(Self::UNSUPPORTED, message)
    }

    pub fn io_error(message: impl Into<String>) -> Self {
        Self::new(Self::IO_ERROR, message)
    }

    pub fn output_limit(message: impl Into<String>) -> Self {
        Self::new(Self::OUTPUT_LIMIT_EXCEEDED, message)
    }

    pub fn internal(message: impl Into<String>) -> Self {
        Self::new(Self::INTERNAL, message)
    }

    fn classify_kind(kind: cogzilla_tiler::ErrorKind, default_code: &'static str) -> &'static str {
        use cogzilla_tiler::ErrorKind;
        match kind {
            ErrorKind::NotFound | ErrorKind::OutOfBounds => Self::NOT_FOUND,
            ErrorKind::Unsupported => Self::UNSUPPORTED,
            ErrorKind::InvalidInput | ErrorKind::LimitExceeded => Self::BAD_REQUEST,
            ErrorKind::Forbidden | ErrorKind::Upstream | ErrorKind::Timeout | ErrorKind::Io => {
                Self::IO_ERROR
            }
            _ => default_code,
        }
    }

    fn classify_io(err: &IoError) -> &'static str {
        Self::classify_kind(err.kind(), Self::IO_ERROR)
    }

    #[cfg(feature = "zarr")]
    fn classify_zarr(err: &ZarrError) -> &'static str {
        match err {
            ZarrError::SelOutOfRange { .. }
            | ZarrError::Json(_)
            | ZarrError::MissingField { .. }
            | ZarrError::BadField { .. } => Self::BAD_REQUEST,
            _ => Self::classify_kind(err.kind(), Self::INTERNAL),
        }
    }

    fn classify_tiler(err: &TilerError) -> &'static str {
        match err {
            TilerError::Shared(inner) => Self::classify_tiler(inner),
            TilerError::Proj(_) | TilerError::Tms(_) => Self::BAD_REQUEST,
            TilerError::Io(io) => Self::classify_io(io),
            #[cfg(feature = "zarr")]
            TilerError::Zarr(z) => Self::classify_zarr(z),
            _ => Self::classify_kind(err.kind(), Self::INTERNAL),
        }
    }
}

impl fmt::Display for WasmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for WasmError {}

impl From<TilerError> for WasmError {
    fn from(err: TilerError) -> Self {
        Self::new(Self::classify_tiler(&err), err.to_string())
    }
}

impl From<IoError> for WasmError {
    fn from(err: IoError) -> Self {
        Self::new(Self::classify_io(&err), err.to_string())
    }
}

#[cfg(feature = "zarr")]
impl From<ZarrError> for WasmError {
    fn from(err: ZarrError) -> Self {
        Self::new(Self::classify_zarr(&err), err.to_string())
    }
}

/// Default decoded-block cache budget for browser sessions (64 MiB).
pub const DEFAULT_WASM_BLOCK_CACHE_BYTES: usize = 64 * 1024 * 1024;
/// Minimum decoded-block cache budget (1 MiB) when a non-zero custom budget is configured.
const MIN_WASM_BLOCK_CACHE_BYTES: usize = 1024 * 1024;

/// Normalize a requested decoded-block cache budget (`0` restores [`DEFAULT_WASM_BLOCK_CACHE_BYTES`],
/// otherwise clamps to at least 1 MiB).
#[inline]
pub fn normalize_block_cache_bytes(bytes: usize) -> usize {
    if bytes == 0 {
        DEFAULT_WASM_BLOCK_CACHE_BYTES
    } else {
        bytes.max(MIN_WASM_BLOCK_CACHE_BYTES)
    }
}

/// Default freshness TTL for cached dynamic Zarr selectors (e.g. `init_time=latest`).
///
/// Opens and tile renders within this window reuse the cached Zarr reader and metadata with zero
/// metadata re-fetches; after the TTL elapses, the next `latest` open/render revalidates the
/// store's consolidated metadata and coordinate arrays so newly appended time slices are
/// discovered within the same session.
#[cfg(feature = "zarr")]
pub const DEFAULT_ZARR_LATEST_TTL: Duration = Duration::from_secs(60);

/// Target-agnostic monotonic/wall-clock timestamp safe on both native and `wasm32`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FreshnessClock {
    #[cfg(target_arch = "wasm32")]
    ms: f64,
    #[cfg(not(target_arch = "wasm32"))]
    instant: std::time::Instant,
}

impl FreshnessClock {
    pub(crate) fn now() -> Self {
        Self {
            #[cfg(target_arch = "wasm32")]
            ms: js_sys::Date::now(),
            #[cfg(not(target_arch = "wasm32"))]
            instant: std::time::Instant::now(),
        }
    }

    pub(crate) fn elapsed(&self) -> Duration {
        #[cfg(target_arch = "wasm32")]
        {
            let diff_ms = (js_sys::Date::now() - self.ms).max(0.0);
            if diff_ms.is_finite() {
                Duration::from_secs_f64(diff_ms / 1000.0)
            } else {
                Duration::ZERO
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.instant.elapsed()
        }
    }
}

#[cfg(feature = "zarr")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ParsedIsoTimestamp {
    nanos_utc: i128,
    has_tz: bool,
}

/// Parse an ISO-8601 / RFC-3339 date or datetime string into UTC epoch nanoseconds.
#[cfg(feature = "zarr")]
fn parse_iso8601_timestamp(raw: &str) -> Result<ParsedIsoTimestamp, String> {
    let trimmed = raw.trim();
    if trimmed.as_bytes().get(10) == Some(&b'_') {
        return Err(format!("invalid date/time separator in timestamp {raw:?}"));
    }
    let parsed = cogzilla_tiler::datetime::parse_rfc3339_parts(trimmed)
        .filter(|p| !p.is_leap_second)
        .ok_or_else(|| format!("invalid ISO-8601/RFC-3339 timestamp {raw:?}"))?;
    Ok(ParsedIsoTimestamp {
        nanos_utc: parsed.nanos_utc,
        has_tz: parsed.has_tz,
    })
}

/// Resolve the index of the most recent coordinate on a strictly monotonic ascending or descending
/// coordinate axis using `cmp`.
#[cfg(feature = "zarr")]
fn resolve_latest_by<T>(
    dim: &str,
    vals: &[T],
    cmp: impl Fn(&T, &T) -> std::cmp::Ordering,
) -> Result<usize, WasmError> {
    if vals.is_empty() {
        return Err(WasmError::bad_request(format!(
            "coordinate '{dim}' is empty"
        )));
    }
    if vals.len() == 1 {
        return Ok(0);
    }
    if vals.windows(2).all(|w| cmp(&w[0], &w[1]).is_lt()) {
        return Ok(vals.len() - 1);
    }
    if vals.windows(2).all(|w| cmp(&w[0], &w[1]).is_gt()) {
        return Ok(0);
    }
    Err(WasmError::bad_request(format!(
        "coordinate '{dim}' is not strictly monotonic; cannot resolve 'latest' unambiguously"
    )))
}

#[cfg(feature = "zarr")]
fn resolve_latest_ord_index<T: Ord>(dim: &str, vals: &[T]) -> Result<usize, WasmError> {
    resolve_latest_by(dim, vals, T::cmp)
}

#[cfg(feature = "zarr")]
fn resolve_latest_numeric_index(dim: &str, nums: &[f64]) -> Result<usize, WasmError> {
    if nums.iter().any(|v| !v.is_finite()) {
        return Err(WasmError::bad_request(format!(
            "coordinate '{dim}' contains non-finite values; cannot resolve 'latest'"
        )));
    }
    resolve_latest_by(dim, nums, |a, b| {
        a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
    })
}

/// Resolve the index of the most recent coordinate on a strictly monotonic ascending or descending
/// ISO-8601 / RFC-3339 string coordinate axis.
#[cfg(feature = "zarr")]
fn resolve_latest_string_index(dim: &str, strs: &[String]) -> Result<usize, WasmError> {
    if strs.is_empty() {
        return Err(WasmError::bad_request(format!(
            "coordinate '{dim}' is empty"
        )));
    }
    let parsed: Vec<ParsedIsoTimestamp> = strs
        .iter()
        .map(|s| {
            parse_iso8601_timestamp(s).map_err(|detail| {
                WasmError::bad_request(format!(
                    "coordinate '{dim}' has unsupported string time coordinate ({detail}); cannot resolve 'latest'"
                ))
            })
        })
        .collect::<Result<_, _>>()?;
    let first_has_tz = parsed[0].has_tz;
    if parsed.iter().any(|p| p.has_tz != first_has_tz) {
        return Err(WasmError::bad_request(format!(
            "coordinate '{dim}' mixes timezone-aware and naive timestamps; cannot resolve 'latest' unambiguously"
        )));
    }
    resolve_latest_by(dim, &parsed, |a, b| a.nanos_utc.cmp(&b.nanos_utc))
}

#[cfg(target_arch = "wasm32")]
type EngineLock<T> = std::cell::RefCell<T>;
#[cfg(not(target_arch = "wasm32"))]
type EngineLock<T> = std::sync::RwLock<T>;

/// Maximum number of `(url, variable, sel)` Zarr readers retained per [`WasmEngine`] (#1686).
#[cfg(feature = "zarr")]
pub(crate) const MAX_WASM_OPENED_ZARR_ENTRIES: usize = 64;

#[cfg(feature = "zarr")]
struct CachedZarr {
    reader: Arc<ZarrReader<WasmByteStore>>,
    meta: ZarrMetadata,
    /// `(dim, coord_len, resolved_value)` tuples for dynamic (`latest`) selectors, used to
    /// skip `zarr_caches` invalidation when revalidation confirms the store has not advanced.
    resolved_fingerprint: Vec<(String, usize, String)>,
    fetched_at: FreshnessClock,
    last_used: AtomicU64,
}

// Keep advancing across cache clears and engine replacements.
static NEXT_OPTION_HANDLE: AtomicU32 = AtomicU32::new(1);

fn insert_option<T>(
    next: &AtomicU32,
    table: &mut FxHashMap<u32, T>,
    value: T,
) -> Result<u32, WasmError> {
    // Probe at most one u32 cycle, skipping zero and handles still live after wraparound.
    for _ in 0..=u32::MAX {
        let h = next.fetch_add(1, Ordering::Relaxed);
        if h == 0 {
            continue;
        }
        if let std::collections::hash_map::Entry::Vacant(entry) = table.entry(h) {
            entry.insert(value);
            return Ok(h);
        }
    }
    Err(WasmError::internal("compiled option handles exhausted"))
}

/// Maximum distinct `(band_count, asset_count)` base [`RenderPlan`] entries cached per compiled
/// handle (eliminates per-tile expression VM compilation, `ColorFormula::from_str`, and option string
/// cloning on warm handle renders; `#1323`).
const MAX_COMPILED_BASE_PLANS: usize = 4;

struct Compiled<T> {
    opts: T,
    tms: &'static cogzilla_tiler::TmsDef,
    resample: ResampleMode,
    colormap: Option<ColormapName>,
    #[cfg(feature = "mosaic")]
    pixel_selection: Option<Selection>,
    custom_colormap: Option<CustomColormapLookup>,
    base_plans: std::sync::RwLock<Vec<((u16, usize), RenderPlan)>>,
}

enum Call<'a, T> {
    Raw(&'a T),
    Compiled(&'a Compiled<T>),
}

impl<'a, T> Call<'a, T> {
    fn opts(&self) -> &'a T {
        match self {
            Self::Raw(opts) => opts,
            Self::Compiled(compiled) => &compiled.opts,
        }
    }

    fn resolve_tms(
        &self,
        raw: impl FnOnce(&'a T) -> Option<&'a str>,
    ) -> Result<&'static cogzilla_tiler::TmsDef, WasmError> {
        match self {
            Self::Compiled(compiled) => Ok(compiled.tms),
            Self::Raw(opts) => resolve_tms_def(raw(opts)).map_err(WasmError::bad_request),
        }
    }

    fn resolve_resample(
        &self,
        raw: impl FnOnce(&'a T) -> Option<&'a str>,
    ) -> Result<ResampleMode, WasmError> {
        match self {
            Self::Compiled(compiled) => Ok(compiled.resample),
            Self::Raw(opts) => parse_resample(raw(opts)).map_err(WasmError::bad_request),
        }
    }

    fn resolve_opt_colormap(
        &self,
        raw: impl FnOnce(&'a T) -> Option<&'a str>,
    ) -> Result<Option<ColormapName>, WasmError> {
        match self {
            Self::Compiled(compiled) => Ok(compiled.colormap),
            Self::Raw(opts) => parse_opt_colormap(raw(opts)).map_err(WasmError::bad_request),
        }
    }

    #[cfg(feature = "mosaic")]
    fn resolve_pixel_selection(
        &self,
        raw: impl FnOnce(&'a T) -> Option<&'a str>,
    ) -> Result<Option<Selection>, WasmError> {
        match self {
            Self::Compiled(compiled) => Ok(compiled.pixel_selection),
            Self::Raw(opts) => parse_pixel_selection(raw(opts)).map_err(WasmError::bad_request),
        }
    }

    fn resolve_custom_colormap(
        &self,
        raw: impl FnOnce(&'a T) -> (Option<&'a str>, bool),
    ) -> Result<Option<Cow<'a, CustomColormapLookup>>, WasmError> {
        match self {
            Self::Compiled(compiled) => Ok(compiled.custom_colormap.as_ref().map(Cow::Borrowed)),
            Self::Raw(opts) => {
                let (raw_cmap, rescale_explicit) = raw(opts);
                Ok(parse_custom_colormap(raw_cmap, rescale_explicit)?.map(Cow::Owned))
            }
        }
    }
}

struct PreparsedRawRender {
    resample: ResampleMode,
    colormap: Option<ColormapName>,
    custom_colormap: Option<CustomColormapLookup>,
}

impl Call<'_, RenderOptions> {
    fn preparse_raw(&self) -> Result<Option<PreparsedRawRender>, WasmError> {
        match self {
            Self::Compiled(_) => Ok(None),
            Self::Raw(_) => {
                let resample = self.resolve_resample(|o| o.reproject.as_deref())?;
                let colormap = self.resolve_opt_colormap(|o| o.colormap_name.as_deref())?;
                let custom_colormap = self
                    .resolve_custom_colormap(|o| {
                        (o.custom_colormap.as_deref(), o.rescale.is_some())
                    })?
                    .map(Cow::into_owned);
                Ok(Some(PreparsedRawRender {
                    resample,
                    colormap,
                    custom_colormap,
                }))
            }
        }
    }

    fn build_base_plan_with_preparsed(
        &self,
        band_count: u16,
        asset_count: usize,
        preparsed_raw: Option<&PreparsedRawRender>,
    ) -> Result<RenderPlan, WasmError> {
        match self {
            Self::Compiled(compiled) => {
                let key = (band_count, asset_count);
                if let Some((_, cached)) = compiled
                    .base_plans
                    .read()
                    .unwrap_or_else(|e| e.into_inner())
                    .iter()
                    .find(|(k, _)| *k == key)
                {
                    return Ok(cached.clone());
                }

                let mut plan = build_render_plan_with_parsed(
                    &compiled.opts,
                    band_count,
                    asset_count,
                    compiled.resample,
                    compiled.colormap,
                )
                .map_err(WasmError::bad_request)?;
                attach_custom_colormap(&mut plan, compiled.custom_colormap.as_ref())?;

                {
                    let mut cache = compiled
                        .base_plans
                        .write()
                        .unwrap_or_else(|e| e.into_inner());
                    if cache.len() < MAX_COMPILED_BASE_PLANS
                        && !cache.iter().any(|(k, _)| *k == key)
                    {
                        cache.push((key, plan.clone()));
                    }
                }
                Ok(plan)
            }
            Self::Raw(opts) => {
                let parsed = preparsed_raw
                    .ok_or_else(|| WasmError::internal("raw render options were not pre-parsed"))?;
                let mut plan = build_render_plan_with_parsed(
                    opts,
                    band_count,
                    asset_count,
                    parsed.resample,
                    parsed.colormap,
                )
                .map_err(WasmError::bad_request)?;
                attach_custom_colormap(&mut plan, parsed.custom_colormap.as_ref())?;
                Ok(plan)
            }
        }
    }
}

/// Pre-resolved Zarr styling shared by single-tile and batch Zarr renders.
#[cfg(feature = "zarr")]
struct ZarrStyle {
    colormap: ColormapName,
    resample: ResampleMode,
    custom_colormap: Option<CustomColormapLookup>,
}

#[cfg(feature = "zarr")]
impl ZarrStyle {
    fn resolve(call: &Call<'_, ZarrRenderOptions>) -> Result<Self, WasmError> {
        Ok(Self {
            colormap: call
                .resolve_opt_colormap(|o| o.colormap_name.as_deref())?
                .unwrap_or(ColormapName::Viridis),
            resample: call.resolve_resample(|o| o.reproject.as_deref())?,
            custom_colormap: call
                .resolve_custom_colormap(|o| (o.custom_colormap.as_deref(), o.rescale.is_some()))?
                .map(Cow::into_owned),
        })
    }

    /// Build the single-band [`RenderPlan`] for `opened`, defaulting `rescale` to the
    /// variable's `valid_min`/`valid_max`.
    fn plan(
        &self,
        opened: &CachedZarr,
        opts: &ZarrRenderOptions,
        format: OutputFormat,
    ) -> RenderPlan {
        let asset = &opened.reader.asset;
        let rescale = opts.rescale.map(|[a, b]| (a, b)).unwrap_or_else(|| {
            resolve_zarr_default_rescale(
                asset.valid_min,
                asset.valid_max,
                opts.unscale,
                asset.meta.scale_offset_f64(),
            )
        });
        let mut plan = RenderPlan::new(
            RenderStyle::SingleBand {
                band_1based: 1,
                rescale,
                colormap: self.colormap,
            },
            TilerOutputFormat::Raster(format),
        );
        plan.resample = self.resample;
        plan.unscale = opts.unscale;
        plan.nodata_override = opts.nodata;
        plan.custom_colormap.clone_from(&self.custom_colormap);
        plan
    }
}

enum PreparedCogBatchReader {
    Single(CogReader<WasmByteStore>),
    Multi(MultiCogReader<WasmByteStore>),
    #[cfg(feature = "mosaic")]
    Mosaic(Box<MosaicReader<WasmByteStore>>),
}

impl PreparedCogBatchReader {
    async fn render_tile(
        &self,
        geobox: &cogzilla_tiler::GeoBox,
        plan: &RenderPlan,
    ) -> Result<Bytes, TilerError> {
        match self {
            Self::Single(r) => Ok(r.render(geobox, plan).await?.bytes),
            Self::Multi(r) => Ok(r.render(geobox, plan).await?.bytes),
            #[cfg(feature = "mosaic")]
            Self::Mosaic(r) => Ok(r.render(geobox, plan).await?.bytes),
        }
    }
}

/// The one tile renderer a batch attempt drives; enum dispatch keeps [`execute_batch_attempt`]
/// a single non-generic async state machine shared by the COG and Zarr batch paths.
enum BatchRenderer<'a> {
    Cog(&'a PreparedCogBatchReader, &'a RenderPlan),
    #[cfg(feature = "zarr")]
    Zarr(&'a ZarrReader<WasmByteStore>, &'a RenderPlan),
    #[cfg(feature = "zarr")]
    ZarrVector {
        u: &'a ZarrReader<WasmByteStore>,
        v: &'a ZarrReader<WasmByteStore>,
        opts: &'a ZarrRenderOptions,
        vector: cogzilla_tiler::vector_field::VectorFieldOpts,
        colormap: ColormapName,
        resample: ResampleMode,
        format: OutputFormat,
    },
}

impl BatchRenderer<'_> {
    async fn render_tile(&self, geobox: &cogzilla_tiler::GeoBox) -> Result<Bytes, TilerError> {
        match *self {
            Self::Cog(reader, plan) => reader.render_tile(geobox, plan).await,
            #[cfg(feature = "zarr")]
            Self::Zarr(reader, plan) => Ok(reader.render(geobox, plan).await?.bytes),
            #[cfg(feature = "zarr")]
            Self::ZarrVector {
                u,
                v,
                opts,
                vector,
                colormap,
                resample,
                format,
            } => {
                render_zarr_vector_geobox(u, v, geobox, opts, &vector, colormap, resample, format)
                    .await
            }
        }
    }
}

/// Render a single 2-variable `(U, V)` Zarr vector-field tile from already-opened readers.
#[cfg(feature = "zarr")]
#[allow(clippy::too_many_arguments)]
async fn render_zarr_vector_geobox(
    ru: &ZarrReader<WasmByteStore>,
    rv: &ZarrReader<WasmByteStore>,
    geobox: &cogzilla_tiler::GeoBox,
    opts: &ZarrRenderOptions,
    vector: &cogzilla_tiler::vector_field::VectorFieldOpts,
    colormap: ColormapName,
    resample: ResampleMode,
    format: OutputFormat,
) -> Result<Bytes, TilerError> {
    use cogzilla_tiler::{ZarrRenderOpts, ZarrRenderSpec};
    let halo = vector.halo();
    let grid = if halo > 0 {
        geobox
            .pad_pixels(halo as u32)
            .map_err(|e| TilerError::BadRequest(e.to_string()))?
    } else {
        geobox.clone()
    };
    let render_opts = ZarrRenderOpts {
        resample,
        unscale: opts.unscale,
        nodata: opts.nodata,
        ..ZarrRenderOpts::default()
    };
    let padded = grid.bounds();
    let (pw, ph) = (grid.width, grid.height);
    let ((mut u, _, _), (mut v, _, _)) = futures_util::future::try_join(
        ru.render_scalar_plane(
            &grid.crs,
            padded,
            pw,
            ph,
            &render_opts,
            ZarrRenderSpec::default(),
            None,
        ),
        rv.render_scalar_plane(
            &grid.crs,
            padded,
            pw,
            ph,
            &render_opts,
            ZarrRenderSpec::default(),
            None,
        ),
    )
    .await?;
    let rescale = opts.rescale.map(|[lo, hi]| (lo, hi));
    let (bytes, _) = cogzilla_tiler::vector_field::finish_vector_field(
        &mut u,
        &mut v,
        &grid,
        halo,
        &ru.asset.geo.crs.model,
        rescale.as_slice(),
        colormap,
        true,
        vector,
        format,
    )?;
    Ok(bytes)
}

/// Outcome of one render attempt: a `SourceChanged` failure is retried once after invalidation.
enum AttemptError {
    SourceChanged(TilerError),
    Fatal(WasmError),
}

impl From<TilerError> for AttemptError {
    fn from(err: TilerError) -> Self {
        if err.is_source_changed() {
            Self::SourceChanged(err)
        } else {
            Self::Fatal(WasmError::from(err))
        }
    }
}

impl From<WasmError> for AttemptError {
    fn from(err: WasmError) -> Self {
        Self::Fatal(err)
    }
}

/// Run `attempt(false)`; on `SourceChanged`, call `invalidate` and run `attempt(true)` once more.
async fn retry_once_on_source_changed<T, F, Fut>(
    mut attempt: F,
    invalidate: impl Fn(&TilerError),
) -> Result<T, WasmError>
where
    F: FnMut(bool) -> Fut,
    Fut: std::future::Future<Output = Result<T, AttemptError>>,
{
    match attempt(false).await {
        Err(AttemptError::SourceChanged(err)) => invalidate(&err),
        Err(AttemptError::Fatal(err)) => return Err(err),
        Ok(v) => return Ok(v),
    }
    match attempt(true).await {
        Ok(v) => Ok(v),
        Err(AttemptError::SourceChanged(err)) => {
            invalidate(&err);
            Err(WasmError::from(err))
        }
        Err(AttemptError::Fatal(err)) => Err(err),
    }
}

fn check_batch_len(coords: &[[u32; 3]]) -> Result<(), WasmError> {
    if coords.len() > MAX_BATCH_TILES {
        return Err(WasmError::bad_request(format!(
            "batch tile count ({}) exceeds maximum supported batch size ({MAX_BATCH_TILES})",
            coords.len()
        )));
    }
    Ok(())
}

/// Finalize a batch whose every coordinate failed validation (no reader is opened).
fn all_failed_batch(
    format: BatchTileFormat,
    slots: Vec<Result<cogzilla_tiler::GeoBox, WasmError>>,
) -> Result<WasmTileBatch, WasmError> {
    let mut asm = BatchAssembler::with_tile_count(slots.len(), format, 0)?;
    for (idx, slot) in slots.into_iter().enumerate() {
        if let Err(err) = slot {
            asm.put_err(idx, err);
        }
    }
    asm.finish()
}

fn required_fixed_batch_bytes(
    valid_count: usize,
    format: BatchTileFormat,
    f32_output_bands: usize,
) -> Result<usize, WasmError> {
    let bands = match format {
        BatchTileFormat::Png => return Ok(0),
        BatchTileFormat::Rgba => 1,
        BatchTileFormat::F32 => f32_output_bands.max(1),
    };
    let name = format.as_str();
    let exact = valid_count
        .checked_mul(256 * 256 * 4)
        .and_then(|b| b.checked_mul(bands))
        .ok_or_else(|| WasmError::output_limit(format!("batch {name} byte size overflow")))?;
    if exact > MAX_BATCH_OUTPUT_BYTES {
        return Err(WasmError::output_limit(format!(
            "batch {name} output ({exact} bytes) exceeds batch limit ({MAX_BATCH_OUTPUT_BYTES} bytes)"
        )));
    }
    Ok(exact)
}

fn resolve_batch_geoboxes(
    tms: &cogzilla_tiler::TmsDef,
    coords: &[[u32; 3]],
) -> (Vec<Result<cogzilla_tiler::GeoBox, WasmError>>, usize) {
    let mut valid_count = 0;
    let slots = coords
        .iter()
        .map(|&[z_u32, x, y]| {
            let z = cogzilla_tiler::Zoom::from_f64(z_u32.into())
                .map_err(WasmError::bad_request)?
                .get();
            let gb =
                resolve_tile_geobox_with_tms(tms, z, x, y, 256).map_err(WasmError::bad_request)?;
            valid_count += 1;
            Ok(gb)
        })
        .collect();
    (slots, valid_count)
}

async fn indexed_tile_fut<Fut: std::future::Future>(idx: usize, fut: Fut) -> (usize, Fut::Output) {
    (idx, fut.await)
}

/// Time-slice budget between cooperative macrotask yields on `wasm32` (`24 ms`) for cancelable
/// batches so mid-flight `cancel_render(request_id)` timers/messages abort long CPU batches
/// promptly while normal 16/32/64-tile viewports pay near-zero scheduling overhead.
#[cfg(target_arch = "wasm32")]
const BATCH_COOPERATIVE_YIELD_BUDGET: Duration = Duration::from_millis(24);

/// Yields one macrotask every [`BATCH_COOPERATIVE_YIELD_BUDGET`] while a cancelable batch runs on
/// `wasm32`; a no-op elsewhere.
struct CoopYield {
    #[cfg(target_arch = "wasm32")]
    enabled: bool,
    #[cfg(target_arch = "wasm32")]
    slice: FreshnessClock,
}

impl CoopYield {
    fn new() -> Self {
        Self {
            #[cfg(target_arch = "wasm32")]
            enabled: crate::cancel_registry::current_request_id().is_some(),
            #[cfg(target_arch = "wasm32")]
            slice: FreshnessClock::now(),
        }
    }

    async fn maybe_yield(&mut self, more_pending: bool) {
        #[cfg(target_arch = "wasm32")]
        if self.enabled && more_pending && self.slice.elapsed() >= BATCH_COOPERATIVE_YIELD_BUDGET {
            crate::coalescer::wasm_impl::yield_macrotask().await;
            self.slice = FreshnessClock::now();
        }
        #[cfg(not(target_arch = "wasm32"))]
        let _ = more_pending;
    }
}

/// Store one tile result: per-tile errors stay in their slot, `SourceChanged` aborts the attempt.
fn record_tile(
    asm: &mut BatchAssembler,
    idx: usize,
    res: Result<Bytes, TilerError>,
) -> Result<(), AttemptError> {
    match res.map_err(AttemptError::from) {
        Ok(bytes) => asm.put_ok_bytes(idx, bytes)?,
        Err(AttemptError::Fatal(err)) => asm.put_err(idx, err),
        Err(source_changed) => return Err(source_changed),
    }
    Ok(())
}

async fn execute_batch_attempt(
    format: BatchTileFormat,
    upfront_required_bytes: usize,
    all_in_memory_local: bool,
    slot_geoboxes: &[Result<cogzilla_tiler::GeoBox, WasmError>],
    renderer: BatchRenderer<'_>,
) -> Result<WasmTileBatch, AttemptError> {
    let render_one = |gb| renderer.render_tile(gb);
    let mut asm =
        BatchAssembler::with_tile_count(slot_geoboxes.len(), format, upfront_required_bytes)?;
    let mut valid_slots = Vec::with_capacity(slot_geoboxes.len());
    for (idx, slot) in slot_geoboxes.iter().enumerate() {
        match slot {
            Ok(gb) => valid_slots.push((idx, gb)),
            Err(err) => asm.put_err(idx, err.clone()),
        }
    }
    let mut coop = CoopYield::new();

    if all_in_memory_local {
        // Synchronous in-memory `local://` reads never suspend on I/O: render sequentially and
        // skip the per-tile `FuturesUnordered` task allocations.
        for (pos, &(idx, gb)) in valid_slots.iter().enumerate() {
            record_tile(&mut asm, idx, render_one(gb).await)?;
            coop.maybe_yield(pos + 1 < valid_slots.len()).await;
        }
        return Ok(asm.finish()?);
    }

    let first_wave = valid_slots.len().min(DEFAULT_BATCH_CONCURRENCY);
    let mut pending = valid_slots[first_wave..].iter();
    let mut in_flight = FuturesUnordered::new();
    // `FuturesUnordered::push` prepends to its ready queue; seed in reverse so warm-cache
    // synchronous hits poll in ascending input slot order `0, 1, ...`.
    for &(idx, gb) in valid_slots[..first_wave].iter().rev() {
        in_flight.push(indexed_tile_fut(idx, render_one(gb)));
    }
    while let Some((idx, res)) = in_flight.next().await {
        record_tile(&mut asm, idx, res)?;
        if let Some(&(next_idx, gb)) = pending.next() {
            in_flight.push(indexed_tile_fut(next_idx, render_one(gb)));
        }
        coop.maybe_yield(!in_flight.is_empty()).await;
    }
    Ok(asm.finish()?)
}

/// Returns `true` when `style` produces a single scalar channel that can accept a custom colormap.
fn supports_custom_colormap(style: &RenderStyle) -> bool {
    match style {
        RenderStyle::SingleBand { .. }
        | RenderStyle::Spectral { .. }
        | RenderStyle::ExprVm { .. }
        | RenderStyle::Dem { .. }
        | RenderStyle::Complex { .. }
        | RenderStyle::ComplexCoherence { .. } => true,
        RenderStyle::Speckle {
            bands_1based, post, ..
        } => post.is_none() && bands_1based.len() == 1,
        RenderStyle::Rgb { .. }
        | RenderStyle::SarRgb { .. }
        | RenderStyle::LuptonRgb { .. }
        | RenderStyle::ExprRgb { .. }
        | RenderStyle::ExprMulti { .. }
        | RenderStyle::MultiBand { .. }
        | RenderStyle::Terrain { .. }
        | RenderStyle::Pansharpen { .. }
        | RenderStyle::Vector { .. } => false,
    }
}

/// Normalize and parse an optional custom JSON colormap string.
fn parse_custom_colormap(
    raw: Option<&str>,
    rescale_explicit: bool,
) -> Result<Option<CustomColormapLookup>, WasmError> {
    match non_empty_trimmed(raw) {
        None => Ok(None),
        Some(trimmed) => {
            let kind = cogzilla_tiler::plan::dims::colormap_json_kind(false, ColormapSpace::Srgb);
            cogzilla_tiler::plan::dims::parse_custom_colormap(trimmed, rescale_explicit, kind)
                .map_err(|e| WasmError::bad_request(e.to_string()))
        }
    }
}

/// Attach a parsed `custom_colormap` to `plan`, rejecting non-single-band styles.
fn attach_custom_colormap(
    plan: &mut RenderPlan,
    custom_colormap: Option<&CustomColormapLookup>,
) -> Result<(), WasmError> {
    if let Some(cmap) = custom_colormap {
        if !supports_custom_colormap(&plan.style) {
            return Err(WasmError::bad_request(
                "custom_colormap cannot be applied to multi-band or RGB output",
            ));
        }
        plan.custom_colormap = Some(cmap.clone());
    }
    Ok(())
}

/// Auto-apply an embedded TIFF RGBA palette when no explicit colormap/rescale was supplied and
/// output is a single-band visual raster (skipping `RawF32`), forcing `ResampleMode::Nearest`
/// unless `opts.reproject` was explicitly specified.
fn apply_embedded_palette_if_applicable(
    plan: &mut RenderPlan,
    opts: &RenderOptions,
    format: OutputFormat,
    embedded_palette: Option<&[[u8; 4]]>,
) {
    if format == OutputFormat::RawF32 {
        return;
    }
    if non_empty_trimmed(opts.custom_colormap.as_deref()).is_some()
        || non_empty_trimmed(opts.colormap_name.as_deref()).is_some()
        || opts.rescale.is_some()
        || !matches!(plan.style, RenderStyle::SingleBand { .. })
    {
        return;
    }
    if let Some(pal) = embedded_palette {
        plan.custom_colormap = Some(CustomColormapLookup::from_rgba_palette(pal));
        if non_empty_trimmed(opts.reproject.as_deref()).is_none() {
            plan.resample = ResampleMode::Nearest;
        }
    }
}

/// Compute the default Zarr rescale window from CF `valid_min`/`valid_max`, transforming packed
/// bounds through CF `scale_factor`/`add_offset` when `unscale` is enabled (ordering `(min, max)`
/// when `scale_factor` is negative).
#[cfg(feature = "zarr")]
fn resolve_zarr_default_rescale(
    valid_min: Option<f64>,
    valid_max: Option<f64>,
    unscale: bool,
    scale_offset: Option<(f64, f64)>,
) -> (f32, f32) {
    let raw_min = valid_min.unwrap_or(0.0);
    let raw_max = valid_max.unwrap_or(1.0);
    if unscale
        && (valid_min.is_some() || valid_max.is_some())
        && let Some((scale, offset)) = scale_offset
    {
        let a = valid_min.map(|v| v * scale + offset).unwrap_or(raw_min);
        let b = valid_max.map(|v| v * scale + offset).unwrap_or(raw_max);
        (a.min(b) as f32, a.max(b) as f32)
    } else {
        (raw_min as f32, raw_max as f32)
    }
}

#[cfg(feature = "zarr")]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ZarrOpenKey {
    pub(crate) base_url: String,
    pub(crate) variable: String,
    pub(crate) selectors: Box<[String]>,
}

#[cfg(feature = "zarr")]
impl ZarrOpenKey {
    pub(crate) fn new(url: &str, variable: &str, selectors: &[String]) -> Self {
        Self {
            base_url: url.trim_end_matches('/').to_string(),
            variable: variable.trim().to_string(),
            selectors: selectors.to_vec().into_boxed_slice(),
        }
    }
}

struct EngineTables {
    /// Generation-versioned aliases for `local://` drag-and-drop COGs so re-dropping a file
    /// with the same name cleanly invalidates `TilerContext`'s internal `cog_cache` & block cache.
    local_aliases: FxHashMap<String, String>,
    /// Monotonic engine-wide generation counter (never reset on `clear_caches()`) so re-dropped
    /// local aliases stay unique without an unbounded per-name generation map (#1686).
    next_local_gen: u64,
    #[cfg(feature = "zarr")]
    opened_zarr: FxHashMap<ZarrOpenKey, Arc<CachedZarr>>,
    #[cfg(feature = "zarr")]
    max_opened_zarr: usize,
    #[cfg(feature = "zarr")]
    zarr_lru_seq: u64,
    #[cfg(feature = "zarr")]
    zarr_clear_epoch: u64,
    #[cfg(feature = "zarr")]
    zarr_base_epochs: FxHashMap<String, u64>,
    #[cfg(feature = "zarr")]
    zarr_latest_ttl: Duration,
    compiled_render_opts: FxHashMap<u32, Arc<Compiled<RenderOptions>>>,
    #[cfg(feature = "zarr")]
    compiled_zarr_opts: FxHashMap<u32, Arc<Compiled<ZarrRenderOptions>>>,
}

#[cfg(feature = "zarr")]
impl EngineTables {
    #[cfg(feature = "zarr")]
    fn next_zarr_seq(&mut self) -> u64 {
        self.zarr_lru_seq = self.zarr_lru_seq.wrapping_add(1);
        self.zarr_lru_seq
    }

    #[cfg(feature = "zarr")]
    fn insert_opened_zarr(&mut self, key: ZarrOpenKey, entry: Arc<CachedZarr>) {
        self.opened_zarr.insert(key, entry);
        let cap = self.max_opened_zarr.max(1);
        while self.opened_zarr.len() > cap {
            if let Some(evict_key) = self
                .opened_zarr
                .iter()
                .min_by_key(|(_, v)| v.last_used.load(Ordering::Relaxed))
                .map(|(k, _)| k.clone())
            {
                self.opened_zarr.remove(&evict_key);
            } else {
                break;
            }
        }
    }
}

impl Default for EngineTables {
    fn default() -> Self {
        Self {
            local_aliases: FxHashMap::default(),
            next_local_gen: 0,
            #[cfg(feature = "zarr")]
            opened_zarr: FxHashMap::default(),
            #[cfg(feature = "zarr")]
            max_opened_zarr: MAX_WASM_OPENED_ZARR_ENTRIES,
            #[cfg(feature = "zarr")]
            zarr_lru_seq: 0,
            #[cfg(feature = "zarr")]
            zarr_clear_epoch: 0,
            #[cfg(feature = "zarr")]
            zarr_base_epochs: FxHashMap::default(),
            #[cfg(feature = "zarr")]
            zarr_latest_ttl: DEFAULT_ZARR_LATEST_TTL,
            compiled_render_opts: FxHashMap::default(),
            #[cfg(feature = "zarr")]
            compiled_zarr_opts: FxHashMap::default(),
        }
    }
}

/// Core tile rendering engine shared by the `wasm32` `#[wasm_bindgen]` entrypoints and native
/// host unit/parity tests.
pub struct WasmEngine {
    pub ctx: Arc<TilerContext<WasmByteStore>>,
    block_cache_bytes: std::sync::atomic::AtomicUsize,
    tables: EngineLock<EngineTables>,
    tiles_rendered: AtomicU64,
}

impl Default for WasmEngine {
    fn default() -> Self {
        Self::new(WasmByteStore::new())
    }
}

impl WasmEngine {
    pub fn new(store: WasmByteStore) -> Self {
        Self::with_block_cache_bytes(store, DEFAULT_WASM_BLOCK_CACHE_BYTES)
    }

    /// Construct a [`WasmEngine`] with an explicit decoded-block cache budget (in bytes).
    ///
    /// Useful for multi-worker pools (`#1409`) to divide an aggregate memory budget across `N`
    /// workers (e.g. `64 MiB / 4 = 16 MiB` per worker) instead of multiplying the default 64 MiB
    /// budget by the pool size. Passing `0` restores [`DEFAULT_WASM_BLOCK_CACHE_BYTES`].
    ///
    /// On WASM32, linear memory cannot shrink once grown, and compressed HTTP byte ranges are
    /// already cached once in JS `SharedFetchPool` (or the browser HTTP cache). To avoid
    /// duplicating compressed bytes across every worker, raw COG (`RawBlockCache`) and raw Zarr
    /// (`ZarrRemoteChunkCache`) retention are disabled (`0`), reserving WASM linear memory for
    /// expensive-to-recompute decoded blocks/chunks (`budget`) and sharding footers
    /// (`min(budget, 4 MiB)`).
    pub fn with_block_cache_bytes(store: WasmByteStore, block_cache_bytes: usize) -> Self {
        let budget = normalize_block_cache_bytes(block_cache_bytes);
        #[cfg_attr(target_arch = "wasm32", allow(clippy::arc_with_non_send_sync))]
        let ctx = Arc::new(TilerContext::new_decoded_only(store, budget));
        #[cfg(target_arch = "wasm32")]
        let tables = std::cell::RefCell::new(EngineTables::default());
        #[cfg(not(target_arch = "wasm32"))]
        let tables = std::sync::RwLock::new(EngineTables::default());
        Self {
            ctx,
            block_cache_bytes: std::sync::atomic::AtomicUsize::new(budget),
            tables,
            tiles_rendered: AtomicU64::new(0),
        }
    }

    /// Return the configured decoded-block cache budget in bytes.
    pub fn block_cache_bytes(&self) -> usize {
        self.block_cache_bytes.load(Ordering::Acquire)
    }

    /// Resize the decoded-block, decoded-Zarr-chunk, and Zarr-shard-index caches in place
    /// without resetting internal engine tables (preserving registered `local://` sources, opened
    /// datasets, and compiled option handles) or disrupting in-flight singleflight waiters.
    pub fn set_block_cache_bytes(&self, block_cache_bytes: usize) -> usize {
        let budget = normalize_block_cache_bytes(block_cache_bytes);
        self.block_cache_bytes.store(budget, Ordering::Release);
        self.ctx.set_block_cache_bytes(budget);
        // Raw Zarr chunks stay disabled on WASM32 (the JS `SharedFetchPool` already caches them);
        // resize only decoded/shard caches so we never bump `remote_chunks`'s clear epoch.
        #[cfg(feature = "zarr")]
        self.ctx.set_zarr_decoded_cache_bytes(budget);
        budget
    }

    /// Builder-style helper to configure the freshness TTL for dynamic Zarr selectors such as
    /// `init_time=latest` (defaults to [`DEFAULT_ZARR_LATEST_TTL`]).
    ///
    /// Setting `Duration::ZERO` revalidates `latest` selectors on every open/render call while
    /// keeping immutable (non-`latest`) selectors cached.
    #[cfg(feature = "zarr")]
    pub fn with_zarr_latest_ttl(self, ttl: Duration) -> Self {
        self.set_zarr_latest_ttl(ttl);
        self
    }

    /// Update the freshness TTL for cached dynamic Zarr selectors (e.g. `init_time=latest`).
    ///
    /// Immutable selectors (without `latest`) remain cached regardless of this setting.
    #[cfg(feature = "zarr")]
    pub fn set_zarr_latest_ttl(&self, ttl: Duration) {
        self.with_tables_mut(|t| {
            t.zarr_latest_ttl = ttl;
        });
    }

    /// Return the configured freshness TTL for cached dynamic Zarr selectors.
    #[cfg(feature = "zarr")]
    pub fn zarr_latest_ttl(&self) -> Duration {
        self.with_tables(|t| t.zarr_latest_ttl)
    }

    fn with_tables<R>(&self, f: impl FnOnce(&EngineTables) -> R) -> R {
        #[cfg(target_arch = "wasm32")]
        {
            f(&self.tables.borrow())
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            f(&self.tables.read().unwrap_or_else(|e| e.into_inner()))
        }
    }

    fn with_tables_mut<R>(&self, f: impl FnOnce(&mut EngineTables) -> R) -> R {
        #[cfg(target_arch = "wasm32")]
        {
            f(&mut self.tables.borrow_mut())
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            f(&mut self.tables.write().unwrap_or_else(|e| e.into_inner()))
        }
    }

    pub(crate) fn resolve_uri(&self, uri: &str) -> String {
        self.with_tables(|t| {
            t.local_aliases
                .get(uri)
                .cloned()
                .unwrap_or_else(|| uri.to_string())
        })
    }

    fn bump_local_alias(&self, name: &str) -> String {
        let (prev_alias, next_alias) = self.with_tables_mut(|t| {
            t.next_local_gen = t.next_local_gen.saturating_add(1);
            let generation = t.next_local_gen;
            let next = format!("{name}#gen={generation}");
            let prev = t.local_aliases.insert(name.to_string(), next.clone());
            (prev, next)
        });
        if let Some(old) = prev_alias {
            self.invalidate_cog_uri(&old);
            self.ctx.store.remove_local(&old);
        }
        next_alias
    }

    /// Register an in-memory GeoTIFF byte buffer under a virtual URL (e.g. `local://myfile.tif`),
    /// invalidating any previously cached opened reader/metadata for `name`.
    pub fn register_local_cog(&self, name: String, bytes: Bytes) {
        let next_alias = self.bump_local_alias(&name);
        self.ctx.store.register_local(next_alias, bytes);
    }

    /// Register a browser `File`/`Blob` handle under a virtual URL (e.g. `local://myfile.tif`)
    /// for lazy `Blob.slice()` byte-range reads without reading the entire file into RAM upfront.
    #[cfg(target_arch = "wasm32")]
    pub fn register_local_file(&self, name: String, blob: web_sys::Blob) {
        let next_alias = self.bump_local_alias(&name);
        self.ctx.store.register_local_blob(next_alias, blob);
    }

    /// Unregister a previously registered local virtual URL, releasing its bytes/blob and
    /// evicting its cached COG metadata without affecting other registered sources (`#1337`).
    pub fn unregister_local(&self, name: &str) {
        let prev_alias = self.with_tables_mut(|t| t.local_aliases.remove(name));
        if let Some(old) = prev_alias {
            self.invalidate_cog_uri(&old);
            self.ctx.store.remove_local(&old);
        }
    }

    fn invalidate_cog_uri(&self, uri: &str) {
        self.ctx.evict_cog_by_uri(uri);
        self.ctx.store.invalidate_uri(uri);
    }

    /// Evict only the URI(s) identified by `IoError::SourceChanged { url }` (preserving warm
    /// caches for healthy inputs in Multi-COG / Mosaic stacks), falling back to evicting all
    /// `resolved_urls` if the failing URI cannot be matched.
    fn invalidate_source_changed_uris(&self, resolved_urls: &[String], err: &TilerError) {
        fn extract_url(e: &TilerError) -> Option<&str> {
            match e {
                TilerError::Shared(inner) => extract_url(inner),
                TilerError::Io(io) => match io.root() {
                    IoError::SourceChanged { url } => Some(url.as_str()),
                    _ => None,
                },
                _ => None,
            }
        }
        if let Some(failing) = extract_url(err) {
            let mut matched = false;
            for u in resolved_urls {
                if u == failing || u.split(['?', '#']).next() == Some(failing) {
                    self.invalidate_cog_uri(u);
                    matched = true;
                }
            }
            if matched {
                return;
            }
        }
        for u in resolved_urls {
            self.invalidate_cog_uri(u);
        }
    }

    async fn open_reader(&self, url: &str) -> Result<CogReader<WasmByteStore>, WasmError> {
        let resolved = self.resolve_uri(url);
        match CogReader::open(Arc::clone(&self.ctx), &resolved).await {
            Ok(r) => Ok(r),
            Err(err) if err.is_source_changed() => {
                self.invalidate_cog_uri(&resolved);
                CogReader::open(Arc::clone(&self.ctx), &resolved)
                    .await
                    .map_err(WasmError::from)
            }
            Err(err) => Err(WasmError::from(err)),
        }
    }

    #[cfg(feature = "vector")]
    async fn open_dem(
        &self,
        url: &str,
        bidx: Option<u16>,
    ) -> Result<(CogReader<WasmByteStore>, RenderStyle), WasmError> {
        if bidx.is_some_and(|b| cogzilla_tiler::BandIndex::new(b.into()).is_none()) {
            return Err(WasmError::bad_request("bidx is 1-based"));
        }
        let reader = self.open_reader(url).await?;
        let count = cogzilla_tiler::output::data_band_count(reader.cog.index.full_res());
        if bidx.is_some_and(|band| band > count) {
            return Err(WasmError::bad_request(format!(
                "bidx exceeds the {count} available data bands"
            )));
        }
        if count != 1 && bidx.is_none() {
            return Err(WasmError::bad_request(
                "multi-band DEM requires an explicit bidx",
            ));
        }
        Ok((
            reader,
            RenderStyle::SingleBand {
                band_1based: bidx.unwrap_or(1),
                rescale: (0.0, 1.0),
                colormap: ColormapName::Viridis,
            },
        ))
    }

    /// Open a remote (CORS-enabled) or registered local COG and return its bounds & metadata.
    ///
    /// Warm HTTP opens and renders revalidate the validator and object size after the freshness TTL.
    pub async fn open_cog(&self, url: &str) -> Result<CogMetadata, WasmError> {
        let reader = self.open_reader(url).await?;
        let info = reader.info();
        let epsg = reader
            .cog
            .index
            .geo_keys
            .projected_cs_type
            .or(reader.cog.index.geo_keys.geographic_type)
            .unwrap_or(4326);
        Ok(CogMetadata {
            bounds: info.bounds_wgs84,
            minzoom: info.minzoom,
            maxzoom: info.maxzoom,
            width: info.width,
            height: info.height,
            bands: info.band_count,
            // Not `{:?}`: `WASM_SIZE_OPT=1` builds with `-Z fmt-debug=none`, which empties it.
            dtype: info.sample_type.variant_name().to_string(),
            epsg,
        })
    }

    async fn render_tile_inline_fmt(
        &self,
        url: &str,
        z: u8,
        x: u32,
        y: u32,
        opts: &RenderOptions,
        format: OutputFormat,
    ) -> Result<Bytes, WasmError> {
        self.render_tile_with_format(url, z, x, y, Call::Raw(opts), format)
            .await
    }

    /// Render a 256×256 PNG tile for a single COG, multi-COG expression (`ndvi`, `sar_rgb`,
    /// cross-resolution Sentinel-2 math), or multi-scene mosaic (`pixel_selection`).
    pub async fn render_tile(
        &self,
        url: &str,
        z: u8,
        x: u32,
        y: u32,
        opts: &RenderOptions,
    ) -> Result<Bytes, WasmError> {
        self.render_tile_inline_fmt(url, z, x, y, opts, OutputFormat::Png)
            .await
    }

    /// Render a 256×256 uncompressed RGBA8 tile (`262,144` bytes) for zero-PNG Canvas2D / WebGL
    /// upload.
    pub async fn render_tile_rgba(
        &self,
        url: &str,
        z: u8,
        x: u32,
        y: u32,
        opts: &RenderOptions,
    ) -> Result<Bytes, WasmError> {
        self.render_tile_inline_fmt(url, z, x, y, opts, OutputFormat::RawRgba)
            .await
    }

    /// Render a 256×256 raw little-endian `f32` tile plane (`262,144` bytes per band, CHW order)
    /// for WebGL2 `R32F` shader upload or instant client-side re-styling via
    /// [`Self::colorize_f32_plane_rgba`] / [`Self::colorize_f32_plane_png`].
    pub async fn render_tile_f32(
        &self,
        url: &str,
        z: u8,
        x: u32,
        y: u32,
        opts: &RenderOptions,
    ) -> Result<Bytes, WasmError> {
        self.render_tile_inline_fmt(url, z, x, y, opts, OutputFormat::RawF32)
            .await
    }

    /// Colorize a cached single-band `f32` tile plane (non-finite `NaN`/`±Inf` = transparent) into
    /// uncompressed RGBA8 (`plane.len() * 4` bytes) without re-decoding or re-resampling the COG.
    pub fn colorize_f32_plane_rgba(
        plane: &[f32],
        rescale_min: f32,
        rescale_max: f32,
        colormap_name: Option<&str>,
    ) -> Result<Vec<u8>, WasmError> {
        let cmap =
            parse_colormap(colormap_name, ColormapName::Viridis).map_err(WasmError::bad_request)?;
        cogzilla_tiler::encode_f32_plane_rgba(plane, rescale_min, rescale_max, cmap)
            .map_err(WasmError::bad_request)
    }

    /// Colorize a cached single-band `f32` tile plane (non-finite `NaN`/`±Inf` = transparent) into
    /// a compact 8-bit indexed/grayscale PNG for instant MapLibre `addProtocol` re-styling without
    /// re-resampling.
    pub fn colorize_f32_plane_png(
        plane: &[f32],
        width: u32,
        height: u32,
        rescale_min: f32,
        rescale_max: f32,
        colormap_name: Option<&str>,
    ) -> Result<Bytes, WasmError> {
        let cmap =
            parse_colormap(colormap_name, ColormapName::Viridis).map_err(WasmError::bad_request)?;
        cogzilla_tiler::encode_f32_plane_png(plane, width, height, rescale_min, rescale_max, cmap)
            .map_err(WasmError::bad_request)
    }

    async fn render_tile_with_format(
        &self,
        url: &str,
        z: u8,
        x: u32,
        y: u32,
        call: Call<'_, RenderOptions>,
        format: OutputFormat,
    ) -> Result<Bytes, WasmError> {
        let tms = call.resolve_tms(|o| o.tms.as_deref())?;
        let geobox =
            resolve_tile_geobox_with_tms(tms, z, x, y, 256).map_err(WasmError::bad_request)?;
        self.render_geobox_with_format(url, geobox, call, format)
            .await
    }

    pub(crate) fn resolve_urls(&self, url: &str, extra_urls: &[String]) -> Vec<String> {
        std::iter::once(url)
            .chain(extra_urls.iter().map(String::as_str))
            .map(|u| self.resolve_uri(u))
            .collect()
    }

    #[cfg(feature = "mosaic")]
    pub(crate) fn build_mosaic_reader(
        &self,
        resolved_urls: &[String],
        opened_cogs: &[Arc<OpenedCog>],
        method: cogzilla_tiler::Selection,
    ) -> MosaicReader<WasmByteStore> {
        let total = opened_cogs.len();
        let entries: Vec<SceneEntry> = resolved_urls
            .iter()
            .zip(opened_cogs.iter())
            .enumerate()
            .map(|(i, (uri, cog))| {
                let reader = CogReader::from_opened(Arc::clone(&self.ctx), Arc::clone(cog));
                SceneEntry {
                    uri: uri.clone(),
                    bbox_3857: wgs84_bbox_to_3857(reader.info().bounds_wgs84),
                    priority: (total - i) as i64,
                }
            })
            .collect();
        MosaicReader::new(
            Arc::clone(&self.ctx),
            Arc::new(InMemoryCatalog::new(entries)),
            MosaicQuery {
                pixel_selection: method,
                max_scenes: total.max(1),
                ..MosaicQuery::default()
            },
        )
    }

    /// Open the reader for `resolved_urls` (single COG, multi-COG, or mosaic) and build its plan.
    ///
    /// Shared by single-tile and batch COG renders so the open/plan/render paths monomorphize
    /// once. `plan_errors_as_tiler` keeps the single-tile contract of reporting plan-build
    /// failures as `TilerError::BadRequest`.
    #[allow(clippy::too_many_arguments)]
    async fn open_cog_batch_reader(
        &self,
        resolved_urls: &[String],
        call: &Call<'_, RenderOptions>,
        preparsed_raw: Option<&PreparsedRawRender>,
        #[cfg(feature = "mosaic")] pixel_selection: Option<cogzilla_tiler::Selection>,
        out_fmt: OutputFormat,
        plan_errors_as_tiler: bool,
    ) -> Result<(PreparedCogBatchReader, RenderPlan), AttemptError> {
        let make_plan = |band_count: u16, asset_count: usize| -> Result<RenderPlan, AttemptError> {
            match call.build_base_plan_with_preparsed(band_count, asset_count, preparsed_raw) {
                Ok(mut plan) => {
                    plan.format = TilerOutputFormat::Raster(out_fmt);
                    Ok(plan)
                }
                Err(e) if plan_errors_as_tiler => Err(TilerError::BadRequest(e.message).into()),
                Err(e) => Err(e.into()),
            }
        };
        if call.opts().extra_urls.is_empty() {
            let reader = CogReader::open(Arc::clone(&self.ctx), &resolved_urls[0]).await?;
            let mut plan = make_plan(reader.cog.index.full_res().samples_per_pixel, 1)?;
            apply_embedded_palette_if_applicable(
                &mut plan,
                call.opts(),
                out_fmt,
                reader.cog.index.color_map.as_deref(),
            );
            return Ok((PreparedCogBatchReader::Single(reader), plan));
        }
        let cogs = try_join_all(resolved_urls.iter().map(|u| self.ctx.open_cog(u))).await?;
        let band_count = cogs.first().map(|c| c.index.full_res().samples_per_pixel);
        #[cfg(feature = "mosaic")]
        if let Some(method) = pixel_selection {
            let plan = make_plan(band_count.unwrap_or(3), 1)?;
            let reader = self.build_mosaic_reader(resolved_urls, &cogs, method);
            return Ok((PreparedCogBatchReader::Mosaic(Box::new(reader)), plan));
        }
        let plan = make_plan(band_count.unwrap_or(1), cogs.len())?;
        let reader = MultiCogReader::new(Arc::clone(&self.ctx), cogs);
        Ok((PreparedCogBatchReader::Multi(reader), plan))
    }

    async fn render_geobox_with_format(
        &self,
        url: &str,
        geobox: cogzilla_tiler::GeoBox,
        call: Call<'_, RenderOptions>,
        format: OutputFormat,
    ) -> Result<Bytes, WasmError> {
        let opts = call.opts();
        // Validate options upfront so typos and invalid specs fail fast before any I/O;
        // compiled handles reuse their pre-parsed options and cached base RenderPlans (#1323).
        #[cfg(feature = "mosaic")]
        let pixel_selection = call.resolve_pixel_selection(|o| o.pixel_selection.as_deref())?;
        let preparsed_raw = call.preparse_raw()?;
        let resolved_urls = if opts.extra_urls.is_empty() {
            vec![self.resolve_uri(url)]
        } else {
            self.resolve_urls(url, &opts.extra_urls)
        };
        let bytes = retry_once_on_source_changed(
            |_| async {
                let (reader, plan) = self
                    .open_cog_batch_reader(
                        &resolved_urls,
                        &call,
                        preparsed_raw.as_ref(),
                        #[cfg(feature = "mosaic")]
                        pixel_selection,
                        format,
                        true,
                    )
                    .await?;
                Ok(reader.render_tile(&geobox, &plan).await?)
            },
            |err| self.invalidate_source_changed_uris(&resolved_urls, err),
        )
        .await?;
        self.tiles_rendered.fetch_add(1, Ordering::Relaxed);
        Ok(bytes)
    }

    #[cfg(feature = "zarr")]
    async fn open_zarr_reader_raw(
        &self,
        store: &WasmByteStore,
        caches: &Arc<ZarrCaches>,
        base_url: &str,
        var_opt: Option<&str>,
        open_opts: &ZarrOpenOpts,
    ) -> Result<Arc<ZarrReader<WasmByteStore>>, WasmError> {
        let (group_opt, leaf_var) = match var_opt {
            Some(v) => {
                if v.split('/').any(|seg| seg.is_empty()) {
                    return Err(WasmError::bad_request(format!(
                        "invalid Zarr variable path '{v}'"
                    )));
                }
                match v.rsplit_once('/') {
                    Some((grp, var)) => (Some(grp), Some(var)),
                    None => (None, Some(v)),
                }
            }
            None => (None, None),
        };
        ZarrReader::open(
            store,
            caches,
            cogzilla_tiler::GpuSlot::none(),
            Some(Arc::clone(&self.ctx.stats)),
            base_url,
            leaf_var,
            group_opt,
            open_opts,
        )
        .await
        .map_err(WasmError::from)
    }

    #[cfg(feature = "zarr")]
    fn cache_opened_zarr(
        &self,
        cache_key: ZarrOpenKey,
        epochs: (u64, u64),
        observed: Option<&Arc<CachedZarr>>,
        (reader, meta): (Arc<ZarrReader<WasmByteStore>>, ZarrMetadata),
        resolved_fingerprint: Vec<(String, usize, String)>,
        force_reload: bool,
    ) -> Arc<CachedZarr> {
        let (clear_epoch, base_epoch) = epochs;
        self.with_tables_mut(|t| {
            let cur_base_epoch = t
                .zarr_base_epochs
                .get(&cache_key.base_url)
                .copied()
                .unwrap_or(0);
            let publish = if t.zarr_clear_epoch != clear_epoch || cur_base_epoch != base_epoch {
                false
            } else {
                match t.opened_zarr.get(&cache_key) {
                    Some(current) => match observed {
                        Some(prev)
                            if Arc::ptr_eq(prev, current)
                                || (current.resolved_fingerprint == prev.resolved_fingerprint
                                    && resolved_fingerprint != prev.resolved_fingerprint) =>
                        {
                            true
                        }
                        _ => return Arc::clone(current),
                    },
                    None => true,
                }
            };
            let seq = t.next_zarr_seq();
            #[cfg_attr(target_arch = "wasm32", allow(clippy::arc_with_non_send_sync))]
            let cached = Arc::new(CachedZarr {
                reader,
                meta,
                resolved_fingerprint,
                fetched_at: FreshnessClock::now(),
                last_used: AtomicU64::new(seq),
            });
            if publish {
                if force_reload {
                    // Advance the per-base epoch so delayed older opens for sibling selectors
                    // cannot repopulate vacant pinned keys after this forced reload (#3400).
                    if t.zarr_base_epochs.len() >= 256
                        && !t.zarr_base_epochs.contains_key(&cache_key.base_url)
                    {
                        t.zarr_base_epochs.clear();
                        t.zarr_clear_epoch = t.zarr_clear_epoch.wrapping_add(1);
                    }
                    let slot = t
                        .zarr_base_epochs
                        .entry(cache_key.base_url.clone())
                        .or_insert(0);
                    *slot = slot.wrapping_add(1);
                    // All selections at this store may still hold the previous georeferencing.
                    t.opened_zarr
                        .retain(|key, _| key.base_url != cache_key.base_url);
                    // JS renders by resolved index. Share the refreshed reader so its
                    // reload-once policy also applies to the first data chunk fetch.
                    let mut pinned = cache_key.clone();
                    pinned.selectors = cached
                        .meta
                        .selection
                        .iter()
                        .map(|(dim, value)| format!("{dim}=index::{}", value.index))
                        .collect();
                    if pinned != cache_key {
                        t.insert_opened_zarr(pinned, Arc::clone(&cached));
                    }
                }
                t.insert_opened_zarr(cache_key, Arc::clone(&cached));
            }
            cached
        })
    }

    #[cfg(feature = "zarr")]
    fn invalidate_zarr_source_changed(&self, url: &str, err: &TilerError) {
        fn extract_zarr_changed(e: &TilerError, base_url: &str) -> Option<String> {
            match e {
                TilerError::Shared(inner) => extract_zarr_changed(inner, base_url),
                TilerError::Io(io) => match io.root() {
                    IoError::SourceChanged { url } => Some(url.clone()),
                    _ => None,
                },
                TilerError::Zarr(ZarrError::SourceChanged { key }) => {
                    if key.starts_with("http://")
                        || key.starts_with("https://")
                        || key.starts_with("local://")
                    {
                        Some(key.clone())
                    } else {
                        Some(format!("{base_url}/{}", key.trim_start_matches('/')))
                    }
                }
                _ => None,
            }
        }
        let base_url = url.trim_end_matches('/');
        if let Some(failing_uri) = extract_zarr_changed(err, base_url) {
            self.ctx.store.invalidate_uri(&failing_uri);
        }
        self.ctx.store.mark_prefix_needs_reload(base_url);
        self.ctx.clear_zarr_caches();
        self.with_tables_mut(|t| {
            if t.zarr_base_epochs.len() >= 256 && !t.zarr_base_epochs.contains_key(base_url) {
                t.zarr_base_epochs.clear();
                t.zarr_clear_epoch = t.zarr_clear_epoch.wrapping_add(1);
            }
            let slot = t.zarr_base_epochs.entry(base_url.to_string()).or_insert(0);
            *slot = slot.wrapping_add(1);
            t.opened_zarr.retain(|k, _| k.base_url != base_url);
        });
    }

    #[cfg(feature = "zarr")]
    async fn get_or_open_zarr_inner(
        &self,
        url: &str,
        variable: &str,
        sel: &[String],
        force_reload: bool,
    ) -> Result<Arc<CachedZarr>, WasmError> {
        let cache_key = ZarrOpenKey::new(url, variable, sel);
        let base_url = cache_key.base_url.clone();
        let var_trimmed = cache_key.variable.clone();
        let parsed_sel = split_zarr_sel_shorthands(sel);
        let is_dynamic = !parsed_sel.latest_dims.is_empty();
        let revalidate = is_dynamic || force_reload;

        let (existing, latest_ttl, clear_epoch, base_epoch) = self.with_tables_mut(|t| {
            let entry = t.opened_zarr.get(&cache_key).cloned();
            if let Some(ref e) = entry {
                let seq = t.next_zarr_seq();
                e.last_used.store(seq, Ordering::Relaxed);
            }
            let base_ep = t.zarr_base_epochs.get(&base_url).copied().unwrap_or(0);
            (entry, t.zarr_latest_ttl, t.zarr_clear_epoch, base_ep)
        });
        if !force_reload
            && let Some(ref entry) = existing
            && (!is_dynamic
                || (latest_ttl > Duration::ZERO && entry.fetched_at.elapsed() < latest_ttl))
        {
            return Ok(Arc::clone(entry));
        }

        let var_opt = (!var_trimmed.is_empty()).then_some(var_trimmed.as_str());
        let mut shorthand_pins: FxHashMap<String, u64> = FxHashMap::default();
        for (dim, idx) in parsed_sel.index_pins {
            if let Some(prev_idx) = shorthand_pins.insert(dim.clone(), idx)
                && prev_idx != idx
            {
                return Err(WasmError::bad_request(format!(
                    "conflicting index selectors for dimension '{dim}'"
                )));
            }
        }
        let mut resolved_fingerprint = Vec::new();

        if !parsed_sel.latest_dims.is_empty() || !parsed_sel.first_dims.is_empty() {
            // Resolve WASM `dim=latest` / `dim=first` shorthands directly to 0-based slice
            // indices (avoiding lossy whole-second CF timestamp string round-trips) while keeping
            // the exact original coordinate value in the freshness fingerprint (#1995).
            //
            // For dynamic (`latest`) selectors and explicit metadata reloads:
            // 1. Probe through a fresh temporary `ZarrCaches` so updated consolidated metadata
            //    (`zarr.json`/`.zmetadata`) and coordinate chunks at the same URL are never
            //    masked by stale entries in `self.ctx.zarr_caches` (#1150).
            // 2. Use `with_cache_reload()` so metadata and coordinate probe fetches set
            //    `RequestInit.cache = "reload"`, bypassing both `SharedFetchPool` and the
            //    browser HTTP cache without wiping unrelated immutable data chunks (#1819).
            #[cfg_attr(target_arch = "wasm32", allow(clippy::arc_with_non_send_sync))]
            let probe_caches = if revalidate {
                Some(Arc::new(ZarrCaches::with_budgets(
                    4 * 1024 * 1024,
                    1024 * 1024,
                )))
            } else {
                None
            };
            let caches_ref = probe_caches.as_ref().unwrap_or(&self.ctx.zarr_caches);
            let probe_store = if revalidate {
                self.ctx.store.with_cache_reload()
            } else {
                self.ctx.store.without_prefix_reload()
            };
            let base_reader = self
                .open_zarr_reader_raw(
                    &probe_store,
                    caches_ref,
                    &base_url,
                    var_opt,
                    &ZarrOpenOpts {
                        require_pinned: false,
                        decode_times: true,
                        ..ZarrOpenOpts::default()
                    },
                )
                .await?;
            let group = base_reader
                .hierarchy
                .group(base_reader.asset.group_path.as_deref())
                .map_err(|e| {
                    WasmError::new(
                        WasmError::classify_zarr(&e),
                        format!(
                            "failed to open Zarr group '{}': {e}",
                            base_reader.asset.group_path.as_deref().unwrap_or("/")
                        ),
                    )
                })?;
            for (dim, is_latest) in parsed_sel
                .latest_dims
                .iter()
                .map(|d| (d.as_str(), true))
                .chain(parsed_sel.first_dims.iter().map(|d| (d.as_str(), false)))
            {
                let coord_meta = group.array(dim).ok_or_else(|| {
                    WasmError::bad_request(format!("dimension '{dim}' has no 1D coordinate array"))
                })?;
                let vals = read_coord_1d_values(
                    &base_reader.asset.store,
                    &group.child_prefix(dim),
                    coord_meta,
                )
                .await
                .map_err(|e| {
                    WasmError::new(
                        WasmError::classify_zarr(&e),
                        format!("failed to read coordinate values for dimension '{dim}': {e}"),
                    )
                })?;
                let first_or_err = |len: usize| -> Result<usize, WasmError> {
                    if len == 0 {
                        Err(WasmError::bad_request(format!(
                            "coordinate '{dim}' is empty"
                        )))
                    } else {
                        Ok(0)
                    }
                };
                let (idx, coord_len, fingerprint_val) = match &vals {
                    CoordValues::Numeric(nums) => {
                        let idx = if is_latest {
                            resolve_latest_numeric_index(dim, nums)?
                        } else {
                            first_or_err(nums.len())?
                        };
                        (idx, nums.len(), format!("f64:{:016x}", nums[idx].to_bits()))
                    }
                    CoordValues::Int64(nums) => {
                        let idx = if is_latest {
                            resolve_latest_ord_index(dim, nums)?
                        } else {
                            first_or_err(nums.len())?
                        };
                        (idx, nums.len(), format!("i64:{}", nums[idx]))
                    }
                    CoordValues::Uint64(nums) => {
                        let idx = if is_latest {
                            resolve_latest_ord_index(dim, nums)?
                        } else {
                            first_or_err(nums.len())?
                        };
                        (idx, nums.len(), format!("u64:{}", nums[idx]))
                    }
                    CoordValues::MaskedInteger(nums) => {
                        let (indices, values): (Vec<_>, Vec<_>) = nums
                            .iter()
                            .enumerate()
                            .filter_map(|(i, n)| n.map(|n| (i, n)))
                            .unzip();
                        let pos = if is_latest {
                            resolve_latest_ord_index(dim, &values)?
                        } else {
                            first_or_err(values.len())?
                        };
                        (indices[pos], nums.len(), format!("integer:{}", values[pos]))
                    }
                    CoordValues::String(strs) => {
                        let idx = if is_latest {
                            resolve_latest_string_index(dim, strs)?
                        } else {
                            first_or_err(strs.len())?
                        };
                        (idx, strs.len(), format!("str:{}", strs[idx]))
                    }
                };
                if is_dynamic {
                    let units = coord_meta
                        .attributes
                        .get("units")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or("");
                    let calendar = coord_meta
                        .attributes
                        .get("calendar")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or("");
                    resolved_fingerprint.push((
                        dim.to_string(),
                        coord_len,
                        format!("{idx}|{fingerprint_val}|{units}|{calendar}"),
                    ));
                }
                if let Some(prev_idx) = shorthand_pins.insert(dim.to_string(), idx as u64)
                    && prev_idx != idx as u64
                {
                    return Err(WasmError::bad_request(format!(
                        "conflicting shorthand selectors for dimension '{dim}'"
                    )));
                }
            }
        }

        if revalidate {
            // Explicit refresh also re-reads metadata outside the latest fingerprint.
            if !force_reload
                && let Some(ref prev) = existing
                && prev.resolved_fingerprint == resolved_fingerprint
            {
                return Ok(self.cache_opened_zarr(
                    cache_key,
                    (clear_epoch, base_epoch),
                    Some(prev),
                    (Arc::clone(&prev.reader), prev.meta.clone()),
                    resolved_fingerprint,
                    false,
                ));
            }
            if existing.is_some() || self.ctx.has_zarr_hierarchy(&base_url) {
                // Reopening a cached store after a refresh, rollover or eviction must
                // bypass stale chunks, coordinates and georeferencing (#1686).
                self.ctx.clear_zarr_caches();
            }
            // Whether this is a rollover, an evicted reopen, or a cold worker opening a `latest`
            // store whose prior revision may still be cached in `SharedFetchPool`, mark the store
            // prefix for reload-once so reused chunk URLs bypass stale shared/HTTP caches (#1888).
            self.ctx.store.mark_prefix_needs_reload(&base_url);
        }

        let open_store = if revalidate {
            self.ctx.store.clone()
        } else {
            self.ctx.store.without_prefix_reload()
        };
        let open_opts = ZarrOpenOpts {
            sel: parsed_sel.explicit_sel,
            pinned_indices: shorthand_pins.into_iter().collect(),
            require_pinned: true,
            decode_times: true,
            ..ZarrOpenOpts::default()
        };
        let reader = self
            .open_zarr_reader_raw(
                &open_store,
                &self.ctx.zarr_caches,
                &base_url,
                var_opt,
                &open_opts,
            )
            .await?;

        let (time_steps, selected_time_idx) = reader
            .asset
            .dims
            .non_spatial
            .iter()
            .find(|ns| {
                let name = ns.name.as_deref().unwrap_or("");
                name.contains("time") && !name.contains("lead")
            })
            .map(|ns| {
                let idx = reader
                    .asset
                    .pinned
                    .iter()
                    .find(|(axis, _)| *axis == ns.axis)
                    .map(|(_, idx)| *idx)
                    .unwrap_or(0);
                (ns.len, idx)
            })
            .unwrap_or((1, 0));

        let mut selection = std::collections::BTreeMap::new();
        let group_for_labels = reader
            .hierarchy
            .group(reader.asset.group_path.as_deref())
            .ok();
        for ns in &reader.asset.dims.non_spatial {
            let Some(dim_name) = ns.name.as_deref() else {
                continue;
            };
            let Some(&(_, idx)) = reader
                .asset
                .pinned
                .iter()
                .find(|(axis, _)| *axis == ns.axis)
            else {
                continue;
            };
            let mut label = idx.to_string();
            if let Some(ref grp) = group_for_labels
                && let Some(coord_meta) = grp.array(dim_name)
                && let Ok(vals) = read_coord_1d_values(
                    &reader.asset.store,
                    &grp.child_prefix(dim_name),
                    coord_meta,
                )
                .await
            {
                let cf_time = if coord_meta.is_string() {
                    None
                } else {
                    cogzilla_tiler::CfTimeUnits::from_meta(coord_meta)
                        .ok()
                        .flatten()
                };
                if let Some(formatted) = vals.format_label(idx as usize, cf_time.as_ref()) {
                    label = formatted;
                }
            }
            selection.insert(
                dim_name.to_string(),
                crate::options::ResolvedDimSelection { index: idx, label },
            );
        }

        let info = reader.info();
        let variable = match reader.asset.group_path.as_deref().filter(|g| !g.is_empty()) {
            Some(grp) if !reader.asset.variable.is_empty() => {
                format!("{grp}/{}", reader.asset.variable)
            }
            _ => reader.asset.variable.clone(),
        };
        let meta = ZarrMetadata {
            bounds: info.bounds_wgs84,
            minzoom: info.minzoom,
            maxzoom: info.maxzoom,
            width: info.width,
            height: info.height,
            variable,
            dtype: reader.asset.meta.dtype_label(),
            time_steps,
            selected_time_idx,
            selection,
        };
        Ok(self.cache_opened_zarr(
            cache_key,
            (clear_epoch, base_epoch),
            existing.as_ref(),
            (reader, meta),
            resolved_fingerprint,
            force_reload,
        ))
    }

    /// Open a Zarr v2/v3 dataset and return its bounds, zoom range, dimensions, and time info.
    #[cfg(feature = "zarr")]
    pub async fn open_zarr(
        &self,
        url: &str,
        variable: &str,
        sel: &[String],
    ) -> Result<ZarrMetadata, WasmError> {
        self.open_zarr_with_reload(url, variable, sel, false).await
    }

    /// Revalidate this selection on demand without changing the engine's freshness TTL.
    #[cfg(feature = "zarr")]
    pub async fn open_zarr_with_reload(
        &self,
        url: &str,
        variable: &str,
        sel: &[String],
        reload: bool,
    ) -> Result<ZarrMetadata, WasmError> {
        let opened = self
            .get_or_open_zarr_inner(url, variable, sel, reload)
            .await?;
        Ok(opened.meta.clone())
    }

    #[cfg(feature = "zarr")]
    async fn render_zarr_inline_fmt(
        &self,
        url: &str,
        z: u8,
        x: u32,
        y: u32,
        opts: &ZarrRenderOptions,
        format: OutputFormat,
    ) -> Result<Bytes, WasmError> {
        self.render_zarr_tile_with_format(url, z, x, y, Call::Raw(opts), format)
            .await
    }

    /// Render a 256×256 PNG tile from a Zarr v2/v3 variable via [`ZarrReader::render`].
    #[cfg(feature = "zarr")]
    pub async fn render_zarr_tile(
        &self,
        url: &str,
        z: u8,
        x: u32,
        y: u32,
        opts: &ZarrRenderOptions,
    ) -> Result<Bytes, WasmError> {
        self.render_zarr_inline_fmt(url, z, x, y, opts, OutputFormat::Png)
            .await
    }

    /// Render a 256×256 uncompressed RGBA8 tile from a Zarr v2/v3 variable.
    #[cfg(feature = "zarr")]
    pub async fn render_zarr_tile_rgba(
        &self,
        url: &str,
        z: u8,
        x: u32,
        y: u32,
        opts: &ZarrRenderOptions,
    ) -> Result<Bytes, WasmError> {
        self.render_zarr_inline_fmt(url, z, x, y, opts, OutputFormat::RawRgba)
            .await
    }

    #[cfg(feature = "zarr")]
    async fn render_zarr_tile_with_format(
        &self,
        url: &str,
        z: u8,
        x: u32,
        y: u32,
        call: Call<'_, ZarrRenderOptions>,
        format: OutputFormat,
    ) -> Result<Bytes, WasmError> {
        let opts = call.opts();
        let tms = call.resolve_tms(|o| o.tms.as_deref())?;
        let geobox =
            resolve_tile_geobox_with_tms(tms, z, x, y, 256).map_err(WasmError::bad_request)?;
        let style = ZarrStyle::resolve(&call)?;

        let vector = Self::vector_options(opts)?;
        let bytes = retry_once_on_source_changed(
            |reload| {
                let (geobox, style) = (&geobox, &style);
                async move {
                    if let Some(vector) = vector {
                        let (ou, ov) = self.open_zarr_vector_pair(url, opts, reload).await?;
                        Ok(render_zarr_vector_geobox(
                            &ou.reader,
                            &ov.reader,
                            geobox,
                            opts,
                            &vector,
                            style.colormap,
                            style.resample,
                            format,
                        )
                        .await?)
                    } else {
                        let opened = self
                            .get_or_open_zarr_inner(url, &opts.variable, &opts.sel, reload)
                            .await?;
                        let plan = style.plan(&opened, opts, format);
                        Ok(opened.reader.render(geobox, &plan).await?.bytes)
                    }
                }
            },
            |err| self.invalidate_zarr_source_changed(url, err),
        )
        .await?;
        self.tiles_rendered.fetch_add(1, Ordering::Relaxed);
        Ok(bytes)
    }

    /// Pre-validate and store [`RenderOptions`] (plus pre-parsed TMS, resample, colormap,
    /// pixel selection, `custom_colormap`, and memoized base [`RenderPlan`] cache) under an
    /// integer handle so repeated tile renders skip per-tile JSON, string, and expression parsing.
    pub fn compile_render_options(&self, opts: RenderOptions) -> Result<u32, WasmError> {
        let tms = resolve_tms_def(opts.tms.as_deref()).map_err(WasmError::bad_request)?;
        #[cfg(feature = "mosaic")]
        let pixel_selection = parse_pixel_selection(opts.pixel_selection.as_deref())
            .map_err(WasmError::bad_request)?;
        let resample = parse_resample(opts.reproject.as_deref()).map_err(WasmError::bad_request)?;
        let colormap =
            parse_opt_colormap(opts.colormap_name.as_deref()).map_err(WasmError::bad_request)?;
        let plan = build_render_plan_with_parsed(&opts, 1, 1, resample, colormap)
            .map_err(WasmError::bad_request)?;
        let custom_colormap =
            parse_custom_colormap(opts.custom_colormap.as_deref(), opts.rescale.is_some())?;
        if custom_colormap.is_some() && !supports_custom_colormap(&plan.style) {
            return Err(WasmError::bad_request(
                "custom_colormap cannot be applied to multi-band or RGB output",
            ));
        }
        let compiled = Arc::new(Compiled {
            opts,
            tms,
            resample,
            colormap,
            #[cfg(feature = "mosaic")]
            pixel_selection,
            custom_colormap,
            base_plans: std::sync::RwLock::new(Vec::new()),
        });
        self.with_tables_mut(|t| {
            insert_option(&NEXT_OPTION_HANDLE, &mut t.compiled_render_opts, compiled)
        })
    }

    pub fn drop_render_options(&self, handle: u32) {
        self.with_tables_mut(|t| {
            t.compiled_render_opts.remove(&handle);
        });
    }

    fn lookup_render_handle(&self, handle: u32) -> Result<Arc<Compiled<RenderOptions>>, WasmError> {
        self.with_tables(|t| t.compiled_render_opts.get(&handle).cloned())
            .ok_or_else(|| {
                WasmError::bad_request(format!("unknown render options handle {handle}"))
            })
    }

    pub(crate) async fn render_tile_handle_fmt(
        &self,
        url: &str,
        z: u8,
        x: u32,
        y: u32,
        handle: u32,
        format: OutputFormat,
    ) -> Result<Bytes, WasmError> {
        let compiled = self.lookup_render_handle(handle)?;
        self.render_tile_with_format(url, z, x, y, Call::Compiled(&compiled), format)
            .await
    }

    pub async fn render_tile_with_handle(
        &self,
        url: &str,
        z: u8,
        x: u32,
        y: u32,
        handle: u32,
    ) -> Result<Bytes, WasmError> {
        self.render_tile_handle_fmt(url, z, x, y, handle, OutputFormat::Png)
            .await
    }

    pub async fn render_tile_rgba_with_handle(
        &self,
        url: &str,
        z: u8,
        x: u32,
        y: u32,
        handle: u32,
    ) -> Result<Bytes, WasmError> {
        self.render_tile_handle_fmt(url, z, x, y, handle, OutputFormat::RawRgba)
            .await
    }

    /// Render a horizontal `K×1` row strip (`min_x..=max_x` at row `y`, `K <= 8`) into one
    /// uncompressed RGBA8 buffer (`(K * 256) * 256 * 4` bytes) in a single coalesced I/O +
    /// halo-amortized render pass (#1932 Workstream 4).
    pub async fn render_tile_strip_rgba_with_handle(
        &self,
        url: &str,
        z: u8,
        min_x: u32,
        max_x: u32,
        y: u32,
        handle: u32,
    ) -> Result<Bytes, WasmError> {
        if min_x > max_x || max_x - min_x >= 8 {
            return Err(WasmError::bad_request(format!(
                "invalid strip x range [{min_x}..={max_x}] (must have 1..=8 tiles)"
            )));
        }
        let compiled = self.lookup_render_handle(handle)?;
        let mut geobox = resolve_tile_geobox_with_tms(compiled.tms, z, min_x, y, 256)
            .map_err(WasmError::bad_request)?;
        geobox.width = (max_x - min_x + 1) * 256;
        self.render_geobox_with_format(
            url,
            geobox,
            Call::Compiled(&compiled),
            OutputFormat::RawRgba,
        )
        .await
    }

    pub async fn render_tile_f32_with_handle(
        &self,
        url: &str,
        z: u8,
        x: u32,
        y: u32,
        handle: u32,
    ) -> Result<Bytes, WasmError> {
        self.render_tile_handle_fmt(url, z, x, y, handle, OutputFormat::RawF32)
            .await
    }

    /// Render a batch of `[z, x, y]` viewport tiles for a COG, multi-COG expression, or mosaic
    /// using inline [`RenderOptions`], sharing reader setup, `RenderPlan` construction, block
    /// caches, and byte-range coalescing across the entire batch (`#1323`).
    pub async fn render_tiles_batch(
        &self,
        url: &str,
        coords: &[[u32; 3]],
        opts: &RenderOptions,
        format: BatchTileFormat,
    ) -> Result<WasmTileBatch, WasmError> {
        self.render_tiles_batch_inner(url, coords, Call::Raw(opts), format)
            .await
    }

    /// Render a batch of `[z, x, y]` viewport tiles using a pre-compiled option handle from
    /// [`Self::compile_render_options`] (`#1323`).
    pub async fn render_tiles_batch_with_handle(
        &self,
        url: &str,
        coords: &[[u32; 3]],
        handle: u32,
        format: BatchTileFormat,
    ) -> Result<WasmTileBatch, WasmError> {
        let compiled = self.lookup_render_handle(handle)?;
        self.render_tiles_batch_inner(url, coords, Call::Compiled(&compiled), format)
            .await
    }

    async fn render_tiles_batch_inner(
        &self,
        url: &str,
        coords: &[[u32; 3]],
        call: Call<'_, RenderOptions>,
        format: BatchTileFormat,
    ) -> Result<WasmTileBatch, WasmError> {
        check_batch_len(coords)?;
        let opts = call.opts();
        let tms = call.resolve_tms(|o| o.tms.as_deref())?;
        #[cfg(feature = "mosaic")]
        let pixel_selection = call.resolve_pixel_selection(|o| o.pixel_selection.as_deref())?;
        let preparsed_raw = call.preparse_raw()?;
        if preparsed_raw.is_some() {
            // Validate raw options before any I/O, even for empty or all-invalid batches.
            call.build_base_plan_with_preparsed(1, 1, preparsed_raw.as_ref())?;
        }
        if coords.is_empty() {
            return Ok(WasmTileBatch::empty(format));
        }

        let (slot_geoboxes, valid_count) = resolve_batch_geoboxes(tms, coords);
        if valid_count == 0 {
            return all_failed_batch(format, slot_geoboxes);
        }

        required_fixed_batch_bytes(valid_count, format, 1)?;
        let out_fmt = format.to_output_format();
        let resolved_urls = if opts.extra_urls.is_empty() {
            vec![self.resolve_uri(url)]
        } else {
            self.resolve_urls(url, &opts.extra_urls)
        };
        let all_in_memory_local = resolved_urls
            .iter()
            .all(|u| self.ctx.store.is_in_memory_local(u));

        let batch = retry_once_on_source_changed(
            |_| {
                let (call, slot_geoboxes, resolved_urls) = (&call, &slot_geoboxes, &resolved_urls);
                let preparsed_raw = preparsed_raw.as_ref();
                async move {
                    let (reader, plan) = self
                        .open_cog_batch_reader(
                            resolved_urls,
                            call,
                            preparsed_raw,
                            #[cfg(feature = "mosaic")]
                            pixel_selection,
                            out_fmt,
                            false,
                        )
                        .await?;
                    let upfront =
                        required_fixed_batch_bytes(valid_count, format, plan.style.output_bands())?;
                    execute_batch_attempt(
                        format,
                        upfront,
                        all_in_memory_local,
                        slot_geoboxes,
                        BatchRenderer::Cog(&reader, &plan),
                    )
                    .await
                }
            },
            |err| self.invalidate_source_changed_uris(&resolved_urls, err),
        )
        .await?;
        self.tiles_rendered
            .fetch_add(batch.ok_count() as u64, Ordering::Relaxed);
        Ok(batch)
    }

    /// Pre-validate and store [`ZarrRenderOptions`] (plus pre-parsed TMS, resample, colormap, and
    /// `custom_colormap`) under an integer handle so repeated Zarr tile renders skip per-tile JSON
    /// and string parsing.
    #[cfg(feature = "zarr")]
    pub fn compile_zarr_options(&self, opts: ZarrRenderOptions) -> Result<u32, WasmError> {
        Self::vector_options(&opts)?;
        let tms = resolve_tms_def(opts.tms.as_deref()).map_err(WasmError::bad_request)?;
        let colormap =
            parse_opt_colormap(opts.colormap_name.as_deref()).map_err(WasmError::bad_request)?;
        let resample = parse_resample(opts.reproject.as_deref()).map_err(WasmError::bad_request)?;
        let custom_colormap =
            parse_custom_colormap(opts.custom_colormap.as_deref(), opts.rescale.is_some())?;
        let compiled = Arc::new(Compiled {
            opts,
            tms,
            resample,
            colormap,
            #[cfg(feature = "mosaic")]
            pixel_selection: None,
            custom_colormap,
            base_plans: std::sync::RwLock::new(Vec::new()),
        });
        self.with_tables_mut(|t| {
            insert_option(&NEXT_OPTION_HANDLE, &mut t.compiled_zarr_opts, compiled)
        })
    }

    #[cfg(feature = "zarr")]
    pub fn drop_zarr_options(&self, handle: u32) {
        self.with_tables_mut(|t| {
            t.compiled_zarr_opts.remove(&handle);
        });
    }

    #[cfg(feature = "zarr")]
    async fn render_zarr_handle_fmt(
        &self,
        url: &str,
        z: u8,
        x: u32,
        y: u32,
        handle: u32,
        format: OutputFormat,
    ) -> Result<Bytes, WasmError> {
        let compiled = self
            .with_tables(|t| t.compiled_zarr_opts.get(&handle).cloned())
            .ok_or_else(|| {
                WasmError::bad_request(format!("unknown zarr options handle {handle}"))
            })?;
        self.render_zarr_tile_with_format(url, z, x, y, Call::Compiled(&compiled), format)
            .await
    }

    #[cfg(feature = "zarr")]
    pub async fn render_zarr_tile_with_handle(
        &self,
        url: &str,
        z: u8,
        x: u32,
        y: u32,
        handle: u32,
    ) -> Result<Bytes, WasmError> {
        self.render_zarr_handle_fmt(url, z, x, y, handle, OutputFormat::Png)
            .await
    }

    #[cfg(feature = "zarr")]
    pub async fn render_zarr_tile_rgba_with_handle(
        &self,
        url: &str,
        z: u8,
        x: u32,
        y: u32,
        handle: u32,
    ) -> Result<Bytes, WasmError> {
        self.render_zarr_handle_fmt(url, z, x, y, handle, OutputFormat::RawRgba)
            .await
    }

    /// Render a batch of `[z, x, y]` Zarr viewport tiles using a pre-compiled handle from
    /// [`Self::compile_zarr_options`] (`#1323`).
    #[cfg(feature = "zarr")]
    pub async fn render_zarr_tiles_batch_with_handle(
        &self,
        url: &str,
        coords: &[[u32; 3]],
        handle: u32,
        format: BatchTileFormat,
    ) -> Result<WasmTileBatch, WasmError> {
        let compiled = self
            .with_tables(|t| t.compiled_zarr_opts.get(&handle).cloned())
            .ok_or_else(|| {
                WasmError::bad_request(format!("unknown zarr options handle {handle}"))
            })?;
        self.render_zarr_tiles_batch_inner(url, coords, Call::Compiled(&compiled), format)
            .await
    }

    #[cfg(feature = "zarr")]
    async fn render_zarr_tiles_batch_inner(
        &self,
        url: &str,
        coords: &[[u32; 3]],
        call: Call<'_, ZarrRenderOptions>,
        format: BatchTileFormat,
    ) -> Result<WasmTileBatch, WasmError> {
        check_batch_len(coords)?;
        let opts = call.opts();
        let tms = call.resolve_tms(|o| o.tms.as_deref())?;
        let style = ZarrStyle::resolve(&call)?;
        let vector = Self::vector_options(opts)?;
        if coords.is_empty() {
            return Ok(WasmTileBatch::empty(format));
        }

        let (slot_geoboxes, valid_count) = resolve_batch_geoboxes(tms, coords);
        if valid_count == 0 {
            return all_failed_batch(format, slot_geoboxes);
        }

        let upfront_bytes = required_fixed_batch_bytes(valid_count, format, 1)?;
        let out_fmt = format.to_output_format();
        let batch = retry_once_on_source_changed(
            |reload| {
                let (style, slot_geoboxes) = (&style, &slot_geoboxes);
                async move {
                    if let Some(vector) = vector {
                        let (ou, ov) = self.open_zarr_vector_pair(url, opts, reload).await?;
                        execute_batch_attempt(
                            format,
                            upfront_bytes,
                            false,
                            slot_geoboxes,
                            BatchRenderer::ZarrVector {
                                u: &ou.reader,
                                v: &ov.reader,
                                opts,
                                vector,
                                colormap: style.colormap,
                                resample: style.resample,
                                format: out_fmt,
                            },
                        )
                        .await
                    } else {
                        let opened = self
                            .get_or_open_zarr_inner(url, &opts.variable, &opts.sel, reload)
                            .await?;
                        let plan = style.plan(&opened, opts, out_fmt);
                        execute_batch_attempt(
                            format,
                            upfront_bytes,
                            false,
                            slot_geoboxes,
                            BatchRenderer::Zarr(&opened.reader, &plan),
                        )
                        .await
                    }
                }
            },
            |err| self.invalidate_zarr_source_changed(url, err),
        )
        .await?;
        self.tiles_rendered
            .fetch_add(batch.ok_count() as u64, Ordering::Relaxed);
        Ok(batch)
    }

    /// Clear all registered in-memory `local://` COGs and opened-dataset caches.
    pub fn clear_caches(&self) {
        self.ctx.store.clear_local();
        #[cfg(feature = "zarr")]
        self.ctx.store.clear_reload_prefixes();
        self.ctx.clear_cog_cache();
        #[cfg(feature = "zarr")]
        self.ctx.clear_zarr_caches();
        self.with_tables_mut(|t| {
            t.local_aliases.clear();
            #[cfg(feature = "zarr")]
            t.opened_zarr.clear();
            #[cfg(feature = "zarr")]
            {
                t.zarr_base_epochs.clear();
                t.zarr_clear_epoch = t.zarr_clear_epoch.wrapping_add(1);
            }
            t.compiled_render_opts.clear();
            #[cfg(feature = "zarr")]
            t.compiled_zarr_opts.clear();
        });
    }

    #[cfg(feature = "zarr")]
    fn vector_options(
        opts: &ZarrRenderOptions,
    ) -> Result<Option<cogzilla_tiler::vector_field::VectorFieldOpts>, WasmError> {
        let frame = non_empty_trimmed(opts.uv_frame.as_deref())
            .map(str::parse)
            .transpose()
            .map_err(WasmError::bad_request)?
            .unwrap_or(cogzilla_tiler::UvFrame::Auto);
        let units = non_empty_trimmed(opts.units.as_deref())
            .map(str::parse)
            .transpose()
            .map_err(WasmError::bad_request)?;
        let Some(name) = non_empty_trimmed(opts.algorithm.as_deref()) else {
            if !opts.variables.is_empty() {
                return Err(WasmError::bad_request(
                    "variables requires a vector-field algorithm",
                ));
            }
            return Ok(None);
        };
        let alg = cogzilla_tiler::vector_field_algorithm(name).ok_or_else(|| {
            WasmError::bad_request(format!("unsupported Zarr algorithm '{name}'"))
        })?;
        if !opts.variable.is_empty() {
            return Err(WasmError::bad_request(
                "pass either variable or variables, not both",
            ));
        }
        if opts.variables.len() != 2 {
            return Err(WasmError::bad_request(
                "vector-field algorithms require two (U, V) variables",
            ));
        }
        if non_empty_trimmed(opts.custom_colormap.as_deref()).is_some() {
            return Err(WasmError::bad_request(
                "custom_colormap is not supported for vector-field algorithms",
            ));
        }
        Ok(Some(cogzilla_tiler::vector_field::VectorFieldOpts::new(
            alg,
            frame,
            units,
            opts.spacing,
            opts.line_width,
            opts.scale,
        )))
    }

    /// Open and validate the `(U, V)` Zarr readers for a 2-variable vector-field render.
    #[cfg(feature = "zarr")]
    async fn open_zarr_vector_pair(
        &self,
        url: &str,
        opts: &ZarrRenderOptions,
        reload: bool,
    ) -> Result<(Arc<CachedZarr>, Arc<CachedZarr>), AttemptError> {
        let (ou, ov) = futures_util::future::try_join(
            self.get_or_open_zarr_inner(url, &opts.variables[0], &opts.sel, reload),
            self.get_or_open_zarr_inner(url, &opts.variables[1], &opts.sel, reload),
        )
        .await?;
        let (ru, rv) = (&ou.reader, &ov.reader);
        cogzilla_tiler::check_vector_pair(
            &ru.asset.selected_variable(),
            &rv.asset.selected_variable(),
        )
        .map_err(WasmError::from)?;
        let (gu, gv) = (&ru.asset.geo, &rv.asset.geo);
        if (
            gu.width,
            gu.height,
            gu.bounds,
            gu.lon_wrap_shift,
            &gu.crs.model,
        ) != (
            gv.width,
            gv.height,
            gv.bounds,
            gv.lon_wrap_shift,
            &gv.crs.model,
        ) {
            return Err(AttemptError::Fatal(WasmError::bad_request(format!(
                "variables '{}' and '{}' are not on the same grid or CRS",
                opts.variables[0], opts.variables[1]
            ))));
        }
        Ok((ou, ov))
    }

    /// Render a Cesium Quantized-Mesh 1.0 (`.terrain`) tile in `WorldCRS84Quad` from a DEM COG.
    /// Returns `Ok(None)` when the tile lies outside the dataset or is entirely nodata.
    #[cfg(feature = "vector")]
    pub async fn render_terrain_tile(
        &self,
        url: &str,
        z: u8,
        x: u32,
        y: u32,
        opts: &TerrainTileOptions,
    ) -> Result<Option<Bytes>, WasmError> {
        use cogzilla_tiler::TileCoord;
        use cogzilla_tiler::ortho::OrthoOptions;
        use cogzilla_tiler::terrain::{
            DEFAULT_MESH_MAX_ERROR, TerrainTileRequest, parse_terrain_grid_size,
            render_cog_terrain_tile, terrain_flip_y,
        };

        let y = match opts.scheme.as_deref().map(str::trim) {
            Some("tms") => terrain_flip_y(z, y).map_err(WasmError::from)?,
            None | Some("") | Some("xyz") => y,
            Some(other) => {
                return Err(WasmError::bad_request(format!(
                    "scheme must be 'tms' or 'xyz' (got '{other}')"
                )));
            }
        };
        let grid_size = parse_terrain_grid_size(opts.grid_size).map_err(WasmError::from)?;
        let max_error = opts.mesh_error.unwrap_or(DEFAULT_MESH_MAX_ERROR);
        if !max_error.is_finite() || max_error < 0.0 {
            return Err(WasmError::bad_request(
                "mesh_error must be a finite non-negative number",
            ));
        }

        let (reader, bands) = self.open_dem(url, opts.bidx).await?;
        let ortho = OrthoOptions::default();
        let req = TerrainTileRequest {
            tile: TileCoord::new(z, x, y),
            grid_size,
            max_error,
            bands: &bands,
            nodata: opts.nodata,
            unscale: opts.unscale,
            ortho: &ortho,
        };
        let bytes = render_cog_terrain_tile(&self.ctx, &[reader.cog], &req)
            .await
            .map_err(WasmError::from)?;
        if bytes.is_some() {
            self.tiles_rendered.fetch_add(1, Ordering::Relaxed);
        }
        Ok(bytes)
    }

    /// Compute an observer-centred R2 geodesic viewshed over a DEM COG and return a translucent PNG.
    #[cfg(feature = "vector")]
    pub async fn compute_viewshed_cog(
        &self,
        url: &str,
        opts: &ViewshedOptions,
    ) -> Result<Bytes, WasmError> {
        use cogzilla_tiler::analytics::viewshed::{
            ViewshedFormat, ViewshedRequest, compute_cog_viewshed,
        };
        use cogzilla_tiler::ortho::OrthoOptions;

        let req = ViewshedRequest {
            lon: opts.lon,
            lat: opts.lat,
            radius_m: opts.radius,
            width: opts.width.unwrap_or(256),
            height: opts.height.unwrap_or(256),
            observer_height_m: opts.observer_height.unwrap_or(1.7),
            target_height_m: opts.target_height.unwrap_or(0.0),
            refraction_k: opts.refraction.unwrap_or(0.13),
            format: ViewshedFormat::Png,
        };
        req.validate().map_err(WasmError::from)?;

        let (reader, bands) = self.open_dem(url, opts.bidx).await?;
        let bounds = reader.info().bounds_wgs84;
        let ortho = OrthoOptions::default();
        let (bytes, _) = compute_cog_viewshed(
            &self.ctx,
            &[reader.cog],
            &bands,
            opts.nodata,
            opts.unscale,
            &ortho,
            bounds,
            &req,
        )
        .await
        .map_err(WasmError::from)?;
        Ok(bytes)
    }

    /// Return live client-side cache & fetch telemetry.
    pub fn cache_stats(&self) -> WasmCacheStats {
        let opened_cogs = self.ctx.cog_cache_len();
        let store_tel = self.ctx.store.snapshot_telemetry();
        let tiler_stats = self.ctx.cache_stats();
        let cog_block_bytes = tiler_stats.block_cache_ready_bytes;
        let cog_blocks_est = if cog_block_bytes > 0 {
            (cog_block_bytes / (256 * 256)).max(1)
        } else {
            0
        };
        let block_hits = tiler_stats.block_cache_hits;
        let block_misses = tiler_stats.block_cache_misses;
        // L1 (decoded block_cache) misses fall through to L2 (WasmByteStore / CompressedRangeCache).
        // Avoid double-counting a single cold block read as two misses or diluting a 100% L2 hit to 50%.
        let cog_and_store_hits = block_hits + store_tel.cache_hits;
        let cog_and_store_misses = store_tel
            .cache_misses
            .max(block_misses.saturating_sub(store_tel.cache_hits));
        let rc_stats = self.ctx.store.compressed_range_cache_stats();
        let stats = WasmCacheStats {
            opened_cogs,
            cached_blocks: cog_blocks_est,
            cache_hits: cog_and_store_hits,
            cache_misses: cog_and_store_misses,
            remote_bytes_fetched: store_tel.remote_bytes_fetched,
            tiles_rendered: self.tiles_rendered.load(Ordering::Relaxed),
            compressed_cache_bytes: rc_stats.used_bytes,
            compressed_cache_cap: rc_stats.max_bytes,
            compressed_cache_hits: rc_stats.hits,
        };
        #[cfg(feature = "zarr")]
        let stats = {
            let zarr = tiler_stats.zarr;
            let chunk_bytes = zarr.remote_chunk_cache_bytes + zarr.decoded_chunk_cache_bytes;
            let cached = zarr.hierarchy_cache_entries
                + (chunk_bytes / (64 * 1024)) as usize
                + usize::from(chunk_bytes > 0)
                + usize::from(zarr.shard_index_cache_bytes > 0);
            WasmCacheStats {
                opened_cogs: stats.opened_cogs + self.with_tables(|t| t.opened_zarr.len()),
                cached_blocks: stats.cached_blocks + cached,
                cache_hits: stats.cache_hits + zarr.geo_cache_hits,
                cache_misses: stats.cache_misses + zarr.geo_cache_misses,
                ..stats
            }
        };
        stats
    }
}

#[cfg(test)]
mod tests;
