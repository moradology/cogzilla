//! Target-agnostic WASM rendering engine built directly on `cogzilla-tiler<WasmByteStore>`.
//!
//! Routes all COG, multi-COG, mosaic, and Zarr rendering through [`TilerContext`],
//! [`CogReader`], [`MultiCogReader`], [`MosaicReader`], and [`ZarrReader`].

use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::Duration;

use rustc_hash::FxHashMap;

use bytes::Bytes;
use cogzilla_tiler::{
    CfTimeUnits, CogReader, ColormapName, CoordValues, CustomColormap, DatasetReader,
    InMemoryCatalog, IoError, MosaicQuery, MosaicReader, MultiCogReader, OpenedCog, OutputFormat,
    RenderPlan, RenderStyle, ResampleMode, SceneEntry, TilerContext, TilerError, TilerOutputFormat,
    ZarrBandSelection, ZarrCaches, ZarrError, ZarrOpenOpts, ZarrReader, parse_sel_params,
    read_coord_1d_values, resolve_sel_indices_values, wgs84_bbox_to_3857,
};
use futures_util::future::try_join_all;

use crate::options::{
    CogMetadata, RenderOptions, WasmCacheStats, ZarrMetadata, ZarrRenderOptions, build_render_plan,
    non_empty_trimmed, parse_colormap, parse_pixel_selection, parse_resample, resolve_tile_geobox,
    split_zarr_sel_shorthands,
};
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

    pub fn internal(message: impl Into<String>) -> Self {
        Self::new(Self::INTERNAL, message)
    }

    fn classify_io(err: &IoError) -> &'static str {
        match err.root() {
            IoError::HttpStatus { status: 404, .. } => Self::NOT_FOUND,
            IoError::Fs(e) if e.kind() == std::io::ErrorKind::NotFound => Self::NOT_FOUND,
            IoError::Unsupported(_) | IoError::RangeNotSupported { .. } => Self::UNSUPPORTED,
            IoError::InvalidUri(_)
            | IoError::InvalidZone(_)
            | IoError::ResponseTooLarge { .. }
            | IoError::LimitExceeded { .. } => Self::BAD_REQUEST,
            _ => Self::IO_ERROR,
        }
    }

    fn classify_zarr(err: &ZarrError) -> &'static str {
        match err {
            ZarrError::NotFound { .. }
            | ZarrError::OutOfBounds { .. }
            | ZarrError::GroupNotFound { .. }
            | ZarrError::VariableNotFound { .. }
            | ZarrError::MissingChunk { .. } => Self::NOT_FOUND,
            ZarrError::UnsupportedVersion(_)
            | ZarrError::UnsupportedSampleType(_)
            | ZarrError::UnsupportedRank(_)
            | ZarrError::UnsupportedCodec { .. }
            | ZarrError::UnsupportedCodecId { .. }
            | ZarrError::UnsupportedCrs { .. }
            | ZarrError::UnsupportedCalendar { .. }
            | ZarrError::IrregularGrid { .. } => Self::UNSUPPORTED,
            ZarrError::Io { .. }
            | ZarrError::Forbidden(_)
            | ZarrError::UpstreamRefused { .. }
            | ZarrError::UpstreamTimeout { .. }
            | ZarrError::UpstreamError { .. } => Self::IO_ERROR,
            ZarrError::InvalidSelection { .. }
            | ZarrError::InvalidSel { .. }
            | ZarrError::SelOutOfRange { .. }
            | ZarrError::AmbiguousVariable { .. }
            | ZarrError::ChunkTooLarge { .. }
            | ZarrError::NotAZarrStore { .. }
            | ZarrError::Json(_)
            | ZarrError::MissingField { .. }
            | ZarrError::BadField { .. } => Self::BAD_REQUEST,
            _ => Self::INTERNAL,
        }
    }

    fn classify_tiler(err: &TilerError) -> &'static str {
        match err {
            TilerError::Shared(inner) => Self::classify_tiler(inner),
            TilerError::BadRequest(_)
            | TilerError::Tms(_)
            | TilerError::Proj(_)
            | TilerError::PayloadTooLarge(_) => Self::BAD_REQUEST,
            TilerError::NotFound(_) | TilerError::NoContent => Self::NOT_FOUND,
            TilerError::NotImplemented(_) | TilerError::MethodNotAllowed(_) => Self::UNSUPPORTED,
            TilerError::RequestTimeout(_) | TilerError::BadGateway(_) => Self::IO_ERROR,
            TilerError::Work(w) => match w {
                cogzilla_tiler::WorkError::TooLarge { .. }
                | cogzilla_tiler::WorkError::Busy { .. } => Self::BAD_REQUEST,
            },
            TilerError::Io(io) => Self::classify_io(io),
            TilerError::Zarr(z) => Self::classify_zarr(z),
            _ => Self::INTERNAL,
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
pub const DEFAULT_ZARR_LATEST_TTL: Duration = Duration::from_secs(60);

/// Target-agnostic monotonic/wall-clock timestamp safe on both native and `wasm32`.
#[derive(Debug, Clone, Copy)]
struct FreshnessClock {
    #[cfg(target_arch = "wasm32")]
    ms: f64,
    #[cfg(not(target_arch = "wasm32"))]
    instant: std::time::Instant,
}

impl FreshnessClock {
    fn now() -> Self {
        Self {
            #[cfg(target_arch = "wasm32")]
            ms: js_sys::Date::now(),
            #[cfg(not(target_arch = "wasm32"))]
            instant: std::time::Instant::now(),
        }
    }

    fn elapsed(&self) -> Duration {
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ParsedIsoTimestamp {
    nanos_utc: i128,
    has_tz: bool,
}

fn is_leap_year(year: i64) -> bool {
    (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
}

fn days_in_month(year: i64, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(year) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

/// Howard Hinnant's civil-to-days conversion (days since `1970-01-01`).
fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let y = year - i64::from(month <= 2);
    let era = y.div_euclid(400);
    let yoe = (y - era * 400) as u64;
    let m = u64::from(month);
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + u64::from(day) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe as i64 - 719_468
}

fn parse_ascii_digits(bytes: &[u8]) -> Option<u32> {
    if bytes.is_empty() {
        return None;
    }
    let mut val = 0u32;
    for &b in bytes {
        if !b.is_ascii_digit() {
            return None;
        }
        val = val.checked_mul(10)?.checked_add(u32::from(b - b'0'))?;
    }
    Some(val)
}

/// Parse an ISO-8601 / RFC-3339 date or datetime string into UTC epoch nanoseconds.
fn parse_iso8601_timestamp(raw: &str) -> Result<ParsedIsoTimestamp, String> {
    let s = raw.trim();
    if !s.is_ascii() || s.len() < 10 {
        return Err(format!("invalid ISO-8601/RFC-3339 timestamp {raw:?}"));
    }
    let bytes = s.as_bytes();
    if bytes[4] != b'-' || bytes[7] != b'-' {
        return Err(format!("invalid ISO-8601/RFC-3339 date {raw:?}"));
    }
    let year = i64::from(
        parse_ascii_digits(&bytes[0..4])
            .ok_or_else(|| format!("invalid year in timestamp {raw:?}"))?,
    );
    let month = parse_ascii_digits(&bytes[5..7])
        .ok_or_else(|| format!("invalid month in timestamp {raw:?}"))?;
    let day = parse_ascii_digits(&bytes[8..10])
        .ok_or_else(|| format!("invalid day in timestamp {raw:?}"))?;
    if !(1..=12).contains(&month) || day == 0 || day > days_in_month(year, month) {
        return Err(format!("out-of-range calendar date in timestamp {raw:?}"));
    }

    let mut pos = 10usize;
    let mut hour = 0u32;
    let mut minute = 0u32;
    let mut second = 0u32;
    let mut nanos_frac = 0u32;
    let mut offset_secs = 0i64;
    let mut has_tz = false;

    if pos < bytes.len() {
        if !matches!(bytes[pos], b'T' | b't' | b' ') {
            return Err(format!(
                "invalid date/time separator in timestamp {raw:?}"
            ));
        }
        pos += 1;
        if bytes.len() < pos + 5 || bytes[pos + 2] != b':' {
            return Err(format!("invalid HH:MM time in timestamp {raw:?}"));
        }
        hour = parse_ascii_digits(&bytes[pos..pos + 2])
            .ok_or_else(|| format!("invalid hour in timestamp {raw:?}"))?;
        minute = parse_ascii_digits(&bytes[pos + 3..pos + 5])
            .ok_or_else(|| format!("invalid minute in timestamp {raw:?}"))?;
        if hour > 23 || minute > 59 {
            return Err(format!("out-of-range hour/minute in timestamp {raw:?}"));
        }
        pos += 5;

        if pos < bytes.len() && bytes[pos] == b':' {
            pos += 1;
            if bytes.len() < pos + 2 {
                return Err(format!("truncated seconds in timestamp {raw:?}"));
            }
            second = parse_ascii_digits(&bytes[pos..pos + 2])
                .ok_or_else(|| format!("invalid second in timestamp {raw:?}"))?;
            if second > 59 {
                return Err(format!("out-of-range second in timestamp {raw:?}"));
            }
            pos += 2;

            if pos < bytes.len() && bytes[pos] == b'.' {
                pos += 1;
                let frac_start = pos;
                while pos < bytes.len() && bytes[pos].is_ascii_digit() {
                    pos += 1;
                }
                if pos == frac_start {
                    return Err(format!("empty fractional seconds in timestamp {raw:?}"));
                }
                let mut scale = 100_000_000u32;
                for &b in &bytes[frac_start..pos.min(frac_start + 9)] {
                    nanos_frac += u32::from(b - b'0') * scale;
                    scale /= 10;
                }
            }
        }

        if pos < bytes.len() {
            match bytes[pos] {
                b'Z' | b'z' => {
                    has_tz = true;
                    pos += 1;
                }
                b'+' | b'-' => {
                    let sign = if bytes[pos] == b'+' { 1i64 } else { -1i64 };
                    pos += 1;
                    let remaining = bytes.len() - pos;
                    let (tz_h, tz_m) = if remaining == 5 && bytes[pos + 2] == b':' {
                        let h = parse_ascii_digits(&bytes[pos..pos + 2])
                            .ok_or_else(|| format!("invalid tz hour in timestamp {raw:?}"))?;
                        let m = parse_ascii_digits(&bytes[pos + 3..pos + 5])
                            .ok_or_else(|| format!("invalid tz minute in timestamp {raw:?}"))?;
                        pos += 5;
                        (h, m)
                    } else if remaining == 4 {
                        let h = parse_ascii_digits(&bytes[pos..pos + 2])
                            .ok_or_else(|| format!("invalid tz hour in timestamp {raw:?}"))?;
                        let m = parse_ascii_digits(&bytes[pos + 2..pos + 4])
                            .ok_or_else(|| format!("invalid tz minute in timestamp {raw:?}"))?;
                        pos += 4;
                        (h, m)
                    } else {
                        return Err(format!("invalid timezone offset in timestamp {raw:?}"));
                    };
                    if tz_h > 23 || tz_m > 59 {
                        return Err(format!(
                            "out-of-range timezone offset in timestamp {raw:?}"
                        ));
                    }
                    offset_secs = sign * (i64::from(tz_h) * 3_600 + i64::from(tz_m) * 60);
                    has_tz = true;
                }
                _ => {
                    return Err(format!("unexpected trailing characters in timestamp {raw:?}"));
                }
            }
        }
    }

    if pos != bytes.len() {
        return Err(format!("unexpected trailing characters in timestamp {raw:?}"));
    }

    let days = days_from_civil(year, month, day);
    let secs = days * 86_400
        + i64::from(hour) * 3_600
        + i64::from(minute) * 60
        + i64::from(second)
        - offset_secs;
    let nanos_utc = i128::from(secs) * 1_000_000_000 + i128::from(nanos_frac);
    Ok(ParsedIsoTimestamp { nanos_utc, has_tz })
}

/// Resolve the index of the most recent coordinate on a strictly monotonic ascending or descending
/// numeric coordinate axis.
fn resolve_latest_ord_index<T: Ord>(dim: &str, vals: &[T]) -> Result<usize, WasmError> {
    if vals.is_empty() {
        return Err(WasmError::bad_request(format!(
            "coordinate '{dim}' is empty"
        )));
    }
    if vals.len() == 1 {
        return Ok(0);
    }
    if vals.windows(2).all(|w| w[0] < w[1]) {
        return Ok(vals.len() - 1);
    }
    if vals.windows(2).all(|w| w[0] > w[1]) {
        return Ok(0);
    }
    Err(WasmError::bad_request(format!(
        "coordinate '{dim}' is not strictly monotonic; cannot resolve 'latest' unambiguously"
    )))
}

fn resolve_latest_numeric_index(dim: &str, nums: &[f64]) -> Result<usize, WasmError> {
    if nums.is_empty() {
        return Err(WasmError::bad_request(format!(
            "coordinate '{dim}' is empty"
        )));
    }
    if nums.iter().any(|v| !v.is_finite()) {
        return Err(WasmError::bad_request(format!(
            "coordinate '{dim}' contains non-finite values; cannot resolve 'latest'"
        )));
    }
    if nums.len() == 1 {
        return Ok(0);
    }
    if nums.windows(2).all(|w| w[0] < w[1]) {
        return Ok(nums.len() - 1);
    }
    if nums.windows(2).all(|w| w[0] > w[1]) {
        return Ok(0);
    }
    Err(WasmError::bad_request(format!(
        "coordinate '{dim}' is not strictly monotonic; cannot resolve 'latest' unambiguously"
    )))
}

/// Resolve the index of the most recent coordinate on a strictly monotonic ascending or descending
/// ISO-8601 / RFC-3339 string coordinate axis.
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
    if parsed.len() == 1 {
        return Ok(0);
    }
    if parsed.windows(2).all(|w| w[0].nanos_utc < w[1].nanos_utc) {
        return Ok(parsed.len() - 1);
    }
    if parsed.windows(2).all(|w| w[0].nanos_utc > w[1].nanos_utc) {
        return Ok(0);
    }
    Err(WasmError::bad_request(format!(
        "coordinate '{dim}' is not strictly monotonic; cannot resolve 'latest' unambiguously"
    )))
}

#[cfg(target_arch = "wasm32")]
type EngineLock<T> = std::cell::RefCell<T>;
#[cfg(not(target_arch = "wasm32"))]
type EngineLock<T> = std::sync::RwLock<T>;

/// Maximum number of `(url, variable, sel)` Zarr readers retained per [`WasmEngine`] (#1686).
pub(crate) const MAX_WASM_OPENED_ZARR_ENTRIES: usize = 64;

struct CachedZarr {
    reader: Arc<ZarrReader<WasmByteStore>>,
    meta: ZarrMetadata,
    /// `(dim, coord_len, resolved_value)` tuples for dynamic (`latest`) selectors, used to
    /// skip `zarr_caches` invalidation when revalidation confirms the store has not advanced.
    resolved_fingerprint: Vec<(String, usize, String)>,
    fetched_at: FreshnessClock,
    last_used: AtomicU64,
}

/// Process-wide monotonic non-zero handle allocator so handles never collide across `clear_caches()`
/// or engine replacements.
fn next_option_handle() -> u32 {
    static NEXT_OPTION_HANDLE: AtomicU32 = AtomicU32::new(1);
    loop {
        let h = NEXT_OPTION_HANDLE.fetch_add(1, Ordering::Relaxed);
        if h != 0 {
            return h;
        }
    }
}

struct CompiledRenderOptions {
    opts: RenderOptions,
    custom_colormap: Option<CustomColormap>,
}

struct CompiledZarrOptions {
    opts: ZarrRenderOptions,
    custom_colormap: Option<CustomColormap>,
}

struct RenderCallOpts<'a> {
    opts: &'a RenderOptions,
    preparsed_custom_colormap: Option<&'a Option<CustomColormap>>,
}

struct ZarrCallOpts<'a> {
    opts: &'a ZarrRenderOptions,
    preparsed_custom_colormap: Option<&'a Option<CustomColormap>>,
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
            bands_1based,
            post,
            ..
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
) -> Result<Option<CustomColormap>, WasmError> {
    match non_empty_trimmed(raw) {
        None => Ok(None),
        Some(trimmed) => CustomColormap::from_json_str(trimmed, rescale_explicit)
            .map(Some)
            .map_err(WasmError::bad_request),
    }
}

/// Attach a parsed `custom_colormap` to `plan`, rejecting non-single-band styles.
fn attach_custom_colormap(
    plan: &mut RenderPlan,
    custom_colormap: Option<&CustomColormap>,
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
        plan.custom_colormap = Some(CustomColormap::from_rgba_palette(pal));
        if non_empty_trimmed(opts.reproject.as_deref()).is_none() {
            plan.resample = ResampleMode::Nearest;
        }
    }
}

/// Compute the default Zarr rescale window from CF `valid_min`/`valid_max`, transforming packed
/// bounds through CF `scale_factor`/`add_offset` when `unscale` is enabled (ordering `(min, max)`
/// when `scale_factor` is negative).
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

struct EngineTables {
    /// Generation-versioned aliases for `local://` drag-and-drop COGs so re-dropping a file
    /// with the same name cleanly invalidates `TilerContext`'s internal `cog_cache` & block cache.
    local_aliases: FxHashMap<String, String>,
    /// Monotonic engine-wide generation counter (never reset on `clear_caches()`) so re-dropped
    /// local aliases stay unique without an unbounded per-name generation map (#1686).
    next_local_gen: u64,
    opened_zarr: FxHashMap<(String, String, String), Arc<CachedZarr>>,
    max_opened_zarr: usize,
    zarr_lru_seq: u64,
    zarr_latest_ttl: Duration,
    compiled_render_opts: FxHashMap<u32, Arc<CompiledRenderOptions>>,
    compiled_zarr_opts: FxHashMap<u32, Arc<CompiledZarrOptions>>,
}

impl EngineTables {
    fn next_zarr_seq(&mut self) -> u64 {
        self.zarr_lru_seq = self.zarr_lru_seq.wrapping_add(1);
        self.zarr_lru_seq
    }

    fn insert_opened_zarr(
        &mut self,
        key: (String, String, String),
        entry: Arc<CachedZarr>,
    ) {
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
            opened_zarr: FxHashMap::default(),
            max_opened_zarr: MAX_WASM_OPENED_ZARR_ENTRIES,
            zarr_lru_seq: 0,
            zarr_latest_ttl: DEFAULT_ZARR_LATEST_TTL,
            compiled_render_opts: FxHashMap::default(),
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
        self.ctx.block_cache.set_max_bytes(budget);
        self.ctx
            .zarr_caches
            .decoded_chunks
            .set_max_bytes(budget as u64);
        self.ctx
            .zarr_caches
            .shard_indexes
            .set_max_bytes((budget as u64).min(4 * 1024 * 1024));
        budget
    }

    /// Builder-style helper to configure the freshness TTL for dynamic Zarr selectors such as
    /// `init_time=latest` (defaults to [`DEFAULT_ZARR_LATEST_TTL`]).
    ///
    /// Setting `Duration::ZERO` revalidates `latest` selectors on every open/render call while
    /// keeping immutable (non-`latest`) selectors cached.
    pub fn with_zarr_latest_ttl(self, ttl: Duration) -> Self {
        self.set_zarr_latest_ttl(ttl);
        self
    }

    /// Update the freshness TTL for cached dynamic Zarr selectors (e.g. `init_time=latest`).
    ///
    /// Immutable selectors (without `latest`) remain cached regardless of this setting.
    pub fn set_zarr_latest_ttl(&self, ttl: Duration) {
        self.with_tables_mut(|t| {
            t.zarr_latest_ttl = ttl;
        });
    }

    /// Return the configured freshness TTL for cached dynamic Zarr selectors.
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

    /// Open a remote (CORS-enabled) or registered local COG and return its bounds & metadata.
    pub async fn open_cog(&self, url: &str) -> Result<CogMetadata, WasmError> {
        let resolved = self.resolve_uri(url);
        let reader = match CogReader::open(Arc::clone(&self.ctx), &resolved).await {
            Ok(r) => r,
            Err(err) if err.is_source_changed() => {
                self.invalidate_cog_uri(&resolved);
                CogReader::open(Arc::clone(&self.ctx), &resolved)
                    .await
                    .map_err(WasmError::from)?
            }
            Err(err) => return Err(WasmError::from(err)),
        };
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
            dtype: format!("{:?}", info.sample_type),
            epsg,
        })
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
        self.render_tile_with_format(
            url,
            z,
            x,
            y,
            RenderCallOpts {
                opts,
                preparsed_custom_colormap: None,
            },
            OutputFormat::Png,
        )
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
        self.render_tile_with_format(
            url,
            z,
            x,
            y,
            RenderCallOpts {
                opts,
                preparsed_custom_colormap: None,
            },
            OutputFormat::RawRgba,
        )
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
        self.render_tile_with_format(
            url,
            z,
            x,
            y,
            RenderCallOpts {
                opts,
                preparsed_custom_colormap: None,
            },
            OutputFormat::RawF32,
        )
        .await
    }

    /// Colorize a cached single-band `f32` tile plane (`NaN` = transparent) into uncompressed RGBA8
    /// (`plane.len() * 4` bytes) without re-decoding or re-resampling the COG.
    pub fn colorize_f32_plane_rgba(
        plane: &[f32],
        rescale_min: f32,
        rescale_max: f32,
        colormap_name: Option<&str>,
    ) -> Result<Vec<u8>, WasmError> {
        let cmap = parse_colormap(colormap_name, ColormapName::Viridis)
            .map_err(WasmError::bad_request)?;
        cogzilla_tiler::encode_f32_plane_rgba(plane, rescale_min, rescale_max, cmap)
            .map_err(WasmError::bad_request)
    }

    /// Colorize a cached single-band `f32` tile plane (`NaN` = transparent) into a compact 8-bit
    /// indexed/grayscale PNG for instant MapLibre `addProtocol` re-styling without re-resampling.
    pub fn colorize_f32_plane_png(
        plane: &[f32],
        width: u32,
        height: u32,
        rescale_min: f32,
        rescale_max: f32,
        colormap_name: Option<&str>,
    ) -> Result<Bytes, WasmError> {
        let cmap = parse_colormap(colormap_name, ColormapName::Viridis)
            .map_err(WasmError::bad_request)?;
        cogzilla_tiler::encode_f32_plane_png(plane, width, height, rescale_min, rescale_max, cmap)
            .map_err(WasmError::bad_request)
    }

    async fn render_tile_with_format(
        &self,
        url: &str,
        z: u8,
        x: u32,
        y: u32,
        call: RenderCallOpts<'_>,
        format: OutputFormat,
    ) -> Result<Bytes, WasmError> {
        let geobox = resolve_tile_geobox(call.opts.tms.as_deref(), z, x, y, 256)
            .map_err(WasmError::bad_request)?;
        self.render_geobox_with_format(url, geobox, call, format)
            .await
    }

    async fn render_geobox_with_format(
        &self,
        url: &str,
        geobox: cogzilla_tiler::GeoBox,
        call: RenderCallOpts<'_>,
        format: OutputFormat,
    ) -> Result<Bytes, WasmError> {
        let RenderCallOpts {
            opts,
            preparsed_custom_colormap,
        } = call;
        // Validate options upfront so typos and invalid specs fail fast before any I/O.
        let pixel_selection = parse_pixel_selection(opts.pixel_selection.as_deref())
            .map_err(WasmError::bad_request)?;
        let _ = parse_resample(opts.reproject.as_deref()).map_err(WasmError::bad_request)?;
        let _ = parse_colormap(opts.colormap_name.as_deref(), ColormapName::Grayscale)
            .map_err(WasmError::bad_request)?;
        let parsed_cmap_owned;
        let custom_colormap: Option<&CustomColormap> = match preparsed_custom_colormap {
            Some(cached) => cached.as_ref(),
            None => {
                parsed_cmap_owned =
                    parse_custom_colormap(opts.custom_colormap.as_deref(), opts.rescale.is_some())?;
                parsed_cmap_owned.as_ref()
            }
        };

        // 0. Multi-scene mosaic path (`pixel_selection` + `extra_urls`) via `MosaicReader`.
        if let Some(method) = pixel_selection
            && !opts.extra_urls.is_empty()
        {
            let mut all_urls = Vec::with_capacity(1 + opts.extra_urls.len());
            all_urls.push(url.to_string());
            all_urls.extend(opts.extra_urls.iter().cloned());

            let resolved_urls: Vec<String> =
                all_urls.iter().map(|u| self.resolve_uri(u)).collect();
            for attempt in 0..2 {
                let opened_cogs: Vec<Arc<OpenedCog>> = match try_join_all(
                    resolved_urls.iter().map(|u| self.ctx.open_cog(u)),
                )
                .await
                {
                    Ok(cogs) => cogs,
                    Err(err) if attempt == 0 && err.is_source_changed() => {
                        self.invalidate_source_changed_uris(&resolved_urls, &err);
                        continue;
                    }
                    Err(err) => return Err(WasmError::from(err)),
                };

                let band_count = opened_cogs
                    .first()
                    .map(|c| c.index.full_res().samples_per_pixel)
                    .unwrap_or(3);
                let total = opened_cogs.len();
                let entries: Vec<SceneEntry> = resolved_urls
                    .iter()
                    .zip(opened_cogs.iter())
                    .enumerate()
                    .map(|(i, (uri, cog))| {
                        let reader = CogReader::from_opened(Arc::clone(&self.ctx), Arc::clone(cog));
                        let bbox_3857 = wgs84_bbox_to_3857(reader.info().bounds_wgs84);
                        SceneEntry {
                            uri: uri.clone(),
                            bbox_3857,
                            priority: (total - i) as i64,
                        }
                    })
                    .collect();

                let catalog = Arc::new(InMemoryCatalog::new(entries));
                let query = MosaicQuery {
                    pixel_selection: method,
                    max_scenes: total.max(1),
                    ..MosaicQuery::default()
                };
                let mut plan =
                    build_render_plan(opts, band_count, 1).map_err(WasmError::bad_request)?;
                attach_custom_colormap(&mut plan, custom_colormap)?;
                plan.format = TilerOutputFormat::Raster(format);
                let mosaic = MosaicReader::new(Arc::clone(&self.ctx), catalog, query);
                match mosaic.render(&geobox, &plan).await {
                    Ok(out) => {
                        self.tiles_rendered.fetch_add(1, Ordering::Relaxed);
                        return Ok(out.bytes);
                    }
                    Err(err) if err.is_source_changed() => {
                        self.invalidate_source_changed_uris(&resolved_urls, &err);
                        if attempt == 0 {
                            continue;
                        }
                        return Err(WasmError::from(err));
                    }
                    Err(err) => return Err(WasmError::from(err)),
                }
            }
            unreachable!("mosaic SourceChanged retry loop always returns");
        }

        // 1. Multi-COG expression / `sar_rgb` path (`extra_urls` without `pixel_selection`).
        if !opts.extra_urls.is_empty() {
            let mut all_urls = Vec::with_capacity(1 + opts.extra_urls.len());
            all_urls.push(url.to_string());
            all_urls.extend(opts.extra_urls.iter().cloned());

            let resolved_urls: Vec<String> =
                all_urls.iter().map(|u| self.resolve_uri(u)).collect();
            for attempt in 0..2 {
                let cogs: Vec<Arc<OpenedCog>> = match try_join_all(
                    resolved_urls.iter().map(|u| self.ctx.open_cog(u)),
                )
                .await
                {
                    Ok(cogs) => cogs,
                    Err(err) if attempt == 0 && err.is_source_changed() => {
                        self.invalidate_source_changed_uris(&resolved_urls, &err);
                        continue;
                    }
                    Err(err) => return Err(WasmError::from(err)),
                };

                let band_count = cogs
                    .first()
                    .map(|c| c.index.full_res().samples_per_pixel)
                    .unwrap_or(1);
                let mut plan = build_render_plan(opts, band_count, cogs.len())
                    .map_err(WasmError::bad_request)?;
                attach_custom_colormap(&mut plan, custom_colormap)?;
                plan.format = TilerOutputFormat::Raster(format);
                match MultiCogReader::new(Arc::clone(&self.ctx), cogs)
                    .render(&geobox, &plan)
                    .await
                {
                    Ok(out) => {
                        self.tiles_rendered.fetch_add(1, Ordering::Relaxed);
                        return Ok(out.bytes);
                    }
                    Err(err) if err.is_source_changed() => {
                        self.invalidate_source_changed_uris(&resolved_urls, &err);
                        if attempt == 0 {
                            continue;
                        }
                        return Err(WasmError::from(err));
                    }
                    Err(err) => return Err(WasmError::from(err)),
                }
            }
            unreachable!("multi-COG SourceChanged retry loop always returns");
        }

        // 2. Single-COG path via `CogReader::render`.
        let resolved = self.resolve_uri(url);
        for attempt in 0..2 {
            let reader = match CogReader::open(Arc::clone(&self.ctx), &resolved).await {
                Ok(r) => r,
                Err(err) if attempt == 0 && err.is_source_changed() => {
                    self.invalidate_cog_uri(&resolved);
                    continue;
                }
                Err(err) => return Err(WasmError::from(err)),
            };
            let info = reader.info();
            let mut plan =
                build_render_plan(opts, info.band_count, 1).map_err(WasmError::bad_request)?;
            attach_custom_colormap(&mut plan, custom_colormap)?;
            apply_embedded_palette_if_applicable(
                &mut plan,
                opts,
                format,
                reader.cog.index.color_map.as_deref(),
            );
            plan.format = TilerOutputFormat::Raster(format);
            match reader.render(&geobox, &plan).await {
                Ok(out) => {
                    self.tiles_rendered.fetch_add(1, Ordering::Relaxed);
                    return Ok(out.bytes);
                }
                Err(err) if err.is_source_changed() => {
                    self.invalidate_cog_uri(&resolved);
                    if attempt == 0 {
                        continue;
                    }
                    return Err(WasmError::from(err));
                }
                Err(err) => return Err(WasmError::from(err)),
            }
        }
        unreachable!("single-COG SourceChanged retry loop always returns")
    }

    async fn get_or_open_zarr(
        &self,
        url: &str,
        variable: &str,
        sel: &[String],
    ) -> Result<Arc<CachedZarr>, WasmError> {
        let base_url = url.trim_end_matches('/').to_string();
        let var_trimmed = variable.trim().to_string();
        let sel_key = sel.join("&");
        let cache_key = (base_url.clone(), var_trimmed.clone(), sel_key);
        let parsed_sel = split_zarr_sel_shorthands(sel);
        let is_dynamic = !parsed_sel.latest_dims.is_empty();

        let (existing, latest_ttl) = self.with_tables_mut(|t| {
            let entry = t.opened_zarr.get(&cache_key).cloned();
            if let Some(ref e) = entry {
                let seq = t.next_zarr_seq();
                e.last_used.store(seq, Ordering::Relaxed);
            }
            (entry, t.zarr_latest_ttl)
        });
        if let Some(ref entry) = existing
            && (!is_dynamic || (latest_ttl > Duration::ZERO && entry.fetched_at.elapsed() < latest_ttl))
        {
            return Ok(Arc::clone(entry));
        }

        let var_opt = (!var_trimmed.is_empty()).then_some(var_trimmed.as_str());
        let mut shorthand_pins: FxHashMap<String, u64> = FxHashMap::default();
        let mut resolved_fingerprint = Vec::new();

        if !parsed_sel.latest_dims.is_empty() || !parsed_sel.first_dims.is_empty() {
            // Resolve WASM `dim=latest` / `dim=first` shorthands directly to 0-based slice
            // indices (avoiding lossy whole-second CF timestamp string round-trips) while keeping
            // the exact original coordinate value in the freshness fingerprint (#1995).
            //
            // For dynamic (`latest`) selectors:
            // 1. Probe through a fresh temporary `ZarrCaches` so updated consolidated metadata
            //    (`zarr.json`/`.zmetadata`) and coordinate chunks at the same URL are never
            //    masked by stale entries in `self.ctx.zarr_caches` (#1150).
            // 2. Use `with_cache_reload()` so metadata and coordinate probe fetches set
            //    `RequestInit.cache = "reload"`, bypassing both `SharedFetchPool` and the
            //    browser HTTP cache without wiping unrelated immutable data chunks (#1819).
            #[cfg_attr(target_arch = "wasm32", allow(clippy::arc_with_non_send_sync))]
            let probe_caches = if is_dynamic {
                Some(Arc::new(ZarrCaches::with_budgets(4 * 1024 * 1024, 1024 * 1024)))
            } else {
                None
            };
            let caches_ref = probe_caches.as_ref().unwrap_or(&self.ctx.zarr_caches);
            let probe_store = if is_dynamic {
                self.ctx.store.with_cache_reload()
            } else {
                self.ctx.store.without_prefix_reload()
            };
            let base_reader = ZarrReader::open(
                &probe_store,
                caches_ref,
                cogzilla_tiler::GpuSlot::none(),
                Some(Arc::clone(&self.ctx.stats)),
                &base_url,
                var_opt,
                None,
                &ZarrOpenOpts {
                    require_pinned: false,
                    decode_times: true,
                    ..ZarrOpenOpts::default()
                },
            )
            .await
            .map_err(WasmError::from)?;
            let group = base_reader.hierarchy.group(None).map_err(|e| {
                WasmError::new(
                    WasmError::classify_zarr(&e),
                    format!("failed to open Zarr root group: {e}"),
                )
            })?;
            for (dim, is_latest) in parsed_sel
                .latest_dims
                .iter()
                .map(|d| (d.as_str(), true))
                .chain(parsed_sel.first_dims.iter().map(|d| (d.as_str(), false)))
            {
                let coord_meta = group.array(dim).ok_or_else(|| {
                    WasmError::bad_request(format!(
                        "dimension '{dim}' has no 1D coordinate array"
                    ))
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
                let (idx, coord_len, fingerprint_val) = match &vals {
                    CoordValues::Numeric(nums) => {
                        let idx = if is_latest {
                            resolve_latest_numeric_index(dim, nums)?
                        } else if nums.is_empty() {
                            return Err(WasmError::bad_request(format!(
                                "coordinate '{dim}' is empty"
                            )));
                        } else {
                            0
                        };
                        (idx, nums.len(), format!("f64:{:016x}", nums[idx].to_bits()))
                    }
                    CoordValues::Int64(nums) => {
                        let idx = if is_latest {
                            resolve_latest_ord_index(dim, nums)?
                        } else if nums.is_empty() {
                            return Err(WasmError::bad_request(format!(
                                "coordinate '{dim}' is empty"
                            )));
                        } else {
                            0
                        };
                        (idx, nums.len(), format!("i64:{}", nums[idx]))
                    }
                    CoordValues::Uint64(nums) => {
                        let idx = if is_latest {
                            resolve_latest_ord_index(dim, nums)?
                        } else if nums.is_empty() {
                            return Err(WasmError::bad_request(format!(
                                "coordinate '{dim}' is empty"
                            )));
                        } else {
                            0
                        };
                        (idx, nums.len(), format!("u64:{}", nums[idx]))
                    }
                    CoordValues::String(strs) => {
                        let idx = if is_latest {
                            resolve_latest_string_index(dim, strs)?
                        } else if strs.is_empty() {
                            return Err(WasmError::bad_request(format!(
                                "coordinate '{dim}' is empty"
                            )));
                        } else {
                            0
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

        if is_dynamic {
            if let Some(ref prev) = existing
                && prev.resolved_fingerprint == resolved_fingerprint
            {
                let refreshed = self.with_tables_mut(|t| {
                    let seq = t.next_zarr_seq();
                    #[cfg_attr(target_arch = "wasm32", allow(clippy::arc_with_non_send_sync))]
                    let refreshed = Arc::new(CachedZarr {
                        reader: Arc::clone(&prev.reader),
                        meta: prev.meta.clone(),
                        resolved_fingerprint,
                        fetched_at: FreshnessClock::now(),
                        last_used: AtomicU64::new(seq),
                    });
                    t.insert_opened_zarr(cache_key, Arc::clone(&refreshed));
                    refreshed
                });
                return Ok(refreshed);
            }
            if existing.is_some() || self.ctx.zarr_caches.hierarchies.contains(&base_url) {
                // Fingerprint changed OR an evicted `latest` entry is reopening an already-cached
                // store: clear local Zarr caches so stale chunks/coords/geo are never served (#1686).
                self.ctx.zarr_caches.clear();
            }
            // Whether this is a rollover, an evicted reopen, or a cold worker opening a `latest`
            // store whose prior revision may still be cached in `SharedFetchPool`, mark the store
            // prefix for reload-once so reused chunk URLs bypass stale shared/HTTP caches (#1888).
            self.ctx.store.mark_prefix_needs_reload(&base_url);
        }

        let open_store = if is_dynamic {
            self.ctx.store.clone()
        } else {
            self.ctx.store.without_prefix_reload()
        };
        let reader = if shorthand_pins.is_empty() {
            let open_opts = ZarrOpenOpts {
                sel: parsed_sel.explicit_sel,
                require_pinned: true,
                decode_times: true,
                ..ZarrOpenOpts::default()
            };
            ZarrReader::open(
                &open_store,
                &self.ctx.zarr_caches,
                cogzilla_tiler::GpuSlot::none(),
                Some(Arc::clone(&self.ctx.stats)),
                &base_url,
                var_opt,
                None,
                &open_opts,
            )
            .await
            .map_err(WasmError::from)?
        } else {
            let open_opts = ZarrOpenOpts {
                require_pinned: false,
                decode_times: true,
                ..ZarrOpenOpts::default()
            };
            let reader = ZarrReader::open(
                &open_store,
                &self.ctx.zarr_caches,
                cogzilla_tiler::GpuSlot::none(),
                Some(Arc::clone(&self.ctx.stats)),
                &base_url,
                var_opt,
                None,
                &open_opts,
            )
            .await
            .map_err(WasmError::from)?;
            let explicit_specs = if parsed_sel.explicit_sel.is_empty() {
                Vec::new()
            } else {
                parse_sel_params(&parsed_sel.explicit_sel)
                    .map_err(|e| WasmError::new(WasmError::classify_zarr(&e), e.to_string()))?
            };
            let selectable: Vec<&str> = reader
                .asset
                .dims
                .non_spatial
                .iter()
                .filter_map(|ns| ns.name.as_deref())
                .collect();
            for dim in shorthand_pins.keys() {
                if !selectable.contains(&dim.as_str()) {
                    return Err(WasmError::bad_request(format!(
                        "unknown or spatial dimension {dim:?} in sel (selectable non-spatial dimensions: {selectable:?})"
                    )));
                }
            }
            for spec in &explicit_specs {
                if !selectable.contains(&spec.dim.as_str()) {
                    return Err(WasmError::bad_request(format!(
                        "unknown or spatial dimension {:?} in sel (selectable non-spatial dimensions: {selectable:?})",
                        spec.dim
                    )));
                }
                if shorthand_pins.contains_key(&spec.dim) {
                    return Err(WasmError::bad_request(format!(
                        "dimension {:?} specified with both shorthand and explicit selector",
                        spec.dim
                    )));
                }
            }
            let group = if explicit_specs.is_empty() {
                None
            } else {
                Some(reader.hierarchy.group(None).map_err(|e| {
                    WasmError::new(
                        WasmError::classify_zarr(&e),
                        format!("failed to open Zarr root group: {e}"),
                    )
                })?)
            };
            let rank = reader.asset.meta.shape.len();
            let mut pinned = Vec::with_capacity(reader.asset.dims.non_spatial.len());
            let mut missing = Vec::new();
            for ns in &reader.asset.dims.non_spatial {
                if let Some(&idx) = ns.name.as_deref().and_then(|d| shorthand_pins.get(d)) {
                    if idx >= ns.len {
                        return Err(WasmError::bad_request(format!(
                            "resolved index {idx} out of bounds for dimension {:?} (len {})",
                            ns.name.as_deref().unwrap_or(""),
                            ns.len
                        )));
                    }
                    pinned.push((ns.axis, idx));
                } else if let Some(spec) = ns
                    .name
                    .as_deref()
                    .and_then(|d| explicit_specs.iter().find(|s| s.dim == d))
                {
                    let grp = group.as_ref().expect("group loaded for explicit specs");
                    let coord_meta = grp.array(&spec.dim).ok_or_else(|| {
                        WasmError::bad_request(format!(
                            "dimension '{}' has no 1D coordinate array",
                            spec.dim
                        ))
                    })?;
                    let vals = read_coord_1d_values(
                        &reader.asset.store,
                        &grp.child_prefix(&spec.dim),
                        coord_meta,
                    )
                    .await
                    .map_err(|e| {
                        WasmError::new(
                            WasmError::classify_zarr(&e),
                            format!(
                                "failed to read coordinate values for dimension '{}': {e}",
                                spec.dim
                            ),
                        )
                    })?;
                    let cf = if !coord_meta.is_string() {
                        CfTimeUnits::from_meta(coord_meta).map_err(|e| {
                            WasmError::bad_request(format!(
                                "invalid CF time units for coordinate '{}': {e}",
                                spec.dim
                            ))
                        })?
                    } else {
                        None
                    };
                    let idxs = resolve_sel_indices_values(spec, &vals, cf.as_ref())
                        .map_err(|e| WasmError::new(WasmError::classify_zarr(&e), e.to_string()))?;
                    if idxs.len() != 1 {
                        return Err(WasmError::bad_request(format!(
                            "dimension {:?} matched {} slices via 'sel'; single-band raster operation requires a single pinned value",
                            spec.dim,
                            idxs.len()
                        )));
                    }
                    pinned.push((ns.axis, idxs[0] as u64));
                } else if rank == 3 || ns.len == 1 {
                    pinned.push((ns.axis, 0));
                } else {
                    missing.push(
                        ns.name
                            .clone()
                            .unwrap_or_else(|| format!("axis_{}", ns.axis)),
                    );
                }
            }
            if !missing.is_empty() {
                return Err(WasmError::bad_request(format!(
                    "{rank}D variable {:?} requires 'sel' pinning for all non-spatial dimensions; missing: {}",
                    reader.asset.variable,
                    missing.join(", ")
                )));
            }
            let mut asset = (*reader.asset).clone();
            asset.pinned = pinned.clone();
            #[cfg_attr(target_arch = "wasm32", allow(clippy::arc_with_non_send_sync))]
            Arc::new(ZarrReader {
                asset: Arc::new(asset),
                hierarchy: Arc::clone(&reader.hierarchy),
                selection: ZarrBandSelection::Single(pinned),
                gpu: reader.gpu.clone(),
                stats: reader.stats.clone(),
            })
        };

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

        let info = reader.info();
        let meta = ZarrMetadata {
            bounds: info.bounds_wgs84,
            minzoom: info.minzoom,
            maxzoom: info.maxzoom,
            width: info.width,
            height: info.height,
            variable: reader.asset.variable.clone(),
            dtype: reader.asset.meta.dtype_label(),
            time_steps,
            selected_time_idx,
        };
        let cached = self.with_tables_mut(|t| {
            let seq = t.next_zarr_seq();
            #[cfg_attr(target_arch = "wasm32", allow(clippy::arc_with_non_send_sync))]
            let cached = Arc::new(CachedZarr {
                reader,
                meta,
                resolved_fingerprint,
                fetched_at: FreshnessClock::now(),
                last_used: AtomicU64::new(seq),
            });
            t.insert_opened_zarr(cache_key, Arc::clone(&cached));
            cached
        });
        Ok(cached)
    }

    /// Open a Zarr v2/v3 dataset and return its bounds, zoom range, dimensions, and time info.
    pub async fn open_zarr(
        &self,
        url: &str,
        variable: &str,
        sel: &[String],
    ) -> Result<ZarrMetadata, WasmError> {
        let opened = self.get_or_open_zarr(url, variable, sel).await?;
        Ok(opened.meta.clone())
    }

    /// Render a 256×256 PNG tile from a Zarr v2/v3 variable via [`ZarrReader::render`].
    pub async fn render_zarr_tile(
        &self,
        url: &str,
        z: u8,
        x: u32,
        y: u32,
        opts: &ZarrRenderOptions,
    ) -> Result<Bytes, WasmError> {
        self.render_zarr_tile_with_format(
            url,
            z,
            x,
            y,
            ZarrCallOpts {
                opts,
                preparsed_custom_colormap: None,
            },
            OutputFormat::Png,
        )
        .await
    }

    /// Render a 256×256 uncompressed RGBA8 tile from a Zarr v2/v3 variable.
    pub async fn render_zarr_tile_rgba(
        &self,
        url: &str,
        z: u8,
        x: u32,
        y: u32,
        opts: &ZarrRenderOptions,
    ) -> Result<Bytes, WasmError> {
        self.render_zarr_tile_with_format(
            url,
            z,
            x,
            y,
            ZarrCallOpts {
                opts,
                preparsed_custom_colormap: None,
            },
            OutputFormat::RawRgba,
        )
        .await
    }

    async fn render_zarr_tile_with_format(
        &self,
        url: &str,
        z: u8,
        x: u32,
        y: u32,
        call: ZarrCallOpts<'_>,
        format: OutputFormat,
    ) -> Result<Bytes, WasmError> {
        let ZarrCallOpts {
            opts,
            preparsed_custom_colormap,
        } = call;
        let geobox = resolve_tile_geobox(opts.tms.as_deref(), z, x, y, 256)
            .map_err(WasmError::bad_request)?;
        let colormap = parse_colormap(opts.colormap_name.as_deref(), ColormapName::Viridis)
            .map_err(WasmError::bad_request)?;
        let resample = parse_resample(opts.reproject.as_deref()).map_err(WasmError::bad_request)?;
        let parsed_cmap_owned;
        let custom_colormap: Option<&CustomColormap> = match preparsed_custom_colormap {
            Some(cached) => cached.as_ref(),
            None => {
                parsed_cmap_owned =
                    parse_custom_colormap(opts.custom_colormap.as_deref(), opts.rescale.is_some())?;
                parsed_cmap_owned.as_ref()
            }
        };

        let opened = self.get_or_open_zarr(url, &opts.variable, &opts.sel).await?;
        let default_rescale = resolve_zarr_default_rescale(
            opened.reader.asset.valid_min,
            opened.reader.asset.valid_max,
            opts.unscale,
            opened.reader.asset.meta.scale_offset_f64(),
        );
        let rescale = opts
            .rescale
            .map(|[a, b]| (a, b))
            .unwrap_or(default_rescale);
        let mut plan = RenderPlan::new(
            RenderStyle::SingleBand {
                band_1based: 1,
                rescale,
                colormap,
            },
            TilerOutputFormat::Raster(format),
        );
        plan.resample = resample;
        plan.unscale = opts.unscale;
        plan.nodata_override = opts.nodata;
        plan.custom_colormap = custom_colormap.cloned();

        let out = opened
            .reader
            .render(&geobox, &plan)
            .await
            .map_err(WasmError::from)?;
        self.tiles_rendered.fetch_add(1, Ordering::Relaxed);
        Ok(out.bytes)
    }

    /// Pre-validate and store [`RenderOptions`] (plus any pre-parsed `custom_colormap`) under an
    /// integer handle so repeated tile renders skip per-tile JSON parsing.
    pub fn compile_render_options(&self, opts: RenderOptions) -> Result<u32, WasmError> {
        let _ = parse_pixel_selection(opts.pixel_selection.as_deref())
            .map_err(WasmError::bad_request)?;
        let plan = build_render_plan(&opts, 1, 1).map_err(WasmError::bad_request)?;
        let custom_colormap =
            parse_custom_colormap(opts.custom_colormap.as_deref(), opts.rescale.is_some())?;
        if custom_colormap.is_some() && !supports_custom_colormap(&plan.style) {
            return Err(WasmError::bad_request(
                "custom_colormap cannot be applied to multi-band or RGB output",
            ));
        }
        let h = next_option_handle();
        let compiled = Arc::new(CompiledRenderOptions {
            opts,
            custom_colormap,
        });
        self.with_tables_mut(|t| {
            t.compiled_render_opts.insert(h, compiled);
        });
        Ok(h)
    }

    pub fn drop_render_options(&self, handle: u32) {
        self.with_tables_mut(|t| {
            t.compiled_render_opts.remove(&handle);
        });
    }

    pub async fn render_tile_with_handle(
        &self,
        url: &str,
        z: u8,
        x: u32,
        y: u32,
        handle: u32,
    ) -> Result<Bytes, WasmError> {
        let compiled = self
            .with_tables(|t| t.compiled_render_opts.get(&handle).cloned())
            .ok_or_else(|| WasmError::bad_request(format!("unknown render options handle {handle}")))?;
        self.render_tile_with_format(
            url,
            z,
            x,
            y,
            RenderCallOpts {
                opts: &compiled.opts,
                preparsed_custom_colormap: Some(&compiled.custom_colormap),
            },
            OutputFormat::Png,
        )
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
        let compiled = self
            .with_tables(|t| t.compiled_render_opts.get(&handle).cloned())
            .ok_or_else(|| WasmError::bad_request(format!("unknown render options handle {handle}")))?;
        self.render_tile_with_format(
            url,
            z,
            x,
            y,
            RenderCallOpts {
                opts: &compiled.opts,
                preparsed_custom_colormap: Some(&compiled.custom_colormap),
            },
            OutputFormat::RawRgba,
        )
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
        let compiled = self
            .with_tables(|t| t.compiled_render_opts.get(&handle).cloned())
            .ok_or_else(|| WasmError::bad_request(format!("unknown render options handle {handle}")))?;
        let mut geobox = resolve_tile_geobox(compiled.opts.tms.as_deref(), z, min_x, y, 256)
            .map_err(WasmError::bad_request)?;
        geobox.width = (max_x - min_x + 1) * 256;
        self.render_geobox_with_format(
            url,
            geobox,
            RenderCallOpts {
                opts: &compiled.opts,
                preparsed_custom_colormap: Some(&compiled.custom_colormap),
            },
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
        let compiled = self
            .with_tables(|t| t.compiled_render_opts.get(&handle).cloned())
            .ok_or_else(|| WasmError::bad_request(format!("unknown render options handle {handle}")))?;
        self.render_tile_with_format(
            url,
            z,
            x,
            y,
            RenderCallOpts {
                opts: &compiled.opts,
                preparsed_custom_colormap: Some(&compiled.custom_colormap),
            },
            OutputFormat::RawF32,
        )
        .await
    }

    /// Pre-validate and store [`ZarrRenderOptions`] (plus any pre-parsed `custom_colormap`) under
    /// an integer handle so repeated Zarr tile renders skip per-tile JSON parsing.
    pub fn compile_zarr_options(&self, opts: ZarrRenderOptions) -> Result<u32, WasmError> {
        let _ = parse_colormap(opts.colormap_name.as_deref(), ColormapName::Viridis)
            .map_err(WasmError::bad_request)?;
        let _ = parse_resample(opts.reproject.as_deref()).map_err(WasmError::bad_request)?;
        let custom_colormap =
            parse_custom_colormap(opts.custom_colormap.as_deref(), opts.rescale.is_some())?;
        let h = next_option_handle();
        let compiled = Arc::new(CompiledZarrOptions {
            opts,
            custom_colormap,
        });
        self.with_tables_mut(|t| {
            t.compiled_zarr_opts.insert(h, compiled);
        });
        Ok(h)
    }

    pub fn drop_zarr_options(&self, handle: u32) {
        self.with_tables_mut(|t| {
            t.compiled_zarr_opts.remove(&handle);
        });
    }

    pub async fn render_zarr_tile_with_handle(
        &self,
        url: &str,
        z: u8,
        x: u32,
        y: u32,
        handle: u32,
    ) -> Result<Bytes, WasmError> {
        let compiled = self
            .with_tables(|t| t.compiled_zarr_opts.get(&handle).cloned())
            .ok_or_else(|| WasmError::bad_request(format!("unknown zarr options handle {handle}")))?;
        self.render_zarr_tile_with_format(
            url,
            z,
            x,
            y,
            ZarrCallOpts {
                opts: &compiled.opts,
                preparsed_custom_colormap: Some(&compiled.custom_colormap),
            },
            OutputFormat::Png,
        )
        .await
    }

    pub async fn render_zarr_tile_rgba_with_handle(
        &self,
        url: &str,
        z: u8,
        x: u32,
        y: u32,
        handle: u32,
    ) -> Result<Bytes, WasmError> {
        let compiled = self
            .with_tables(|t| t.compiled_zarr_opts.get(&handle).cloned())
            .ok_or_else(|| WasmError::bad_request(format!("unknown zarr options handle {handle}")))?;
        self.render_zarr_tile_with_format(
            url,
            z,
            x,
            y,
            ZarrCallOpts {
                opts: &compiled.opts,
                preparsed_custom_colormap: Some(&compiled.custom_colormap),
            },
            OutputFormat::RawRgba,
        )
        .await
    }

    /// Clear all registered in-memory `local://` COGs and opened-dataset caches.
    pub fn clear_caches(&self) {
        self.ctx.store.clear_local();
        self.ctx.store.clear_reload_prefixes();
        self.ctx.clear_cog_cache();
        self.ctx.zarr_caches.clear();
        self.with_tables_mut(|t| {
            t.local_aliases.clear();
            t.opened_zarr.clear();
            t.compiled_render_opts.clear();
            t.compiled_zarr_opts.clear();
        });
    }

    /// Return live client-side cache & fetch telemetry.
    pub fn cache_stats(&self) -> WasmCacheStats {
        let opened_cogs = self.ctx.cog_cache_len();
        let opened_zarr = self.with_tables(|t| t.opened_zarr.len());
        let store_tel = self.ctx.store.snapshot_telemetry();
        let zarr_stats = self.ctx.zarr_caches.stats();
        let cog_block_bytes = self.ctx.block_cache.exact_ready_bytes();
        let cog_blocks_est = if cog_block_bytes > 0 {
            (cog_block_bytes / (256 * 256)).max(1)
        } else {
            0
        };
        let zarr_chunk_bytes =
            zarr_stats.remote_chunk_cache_bytes + zarr_stats.decoded_chunk_cache_bytes;
        let zarr_cached_est = zarr_stats.hierarchy_cache_entries
            + (zarr_chunk_bytes / (64 * 1024)) as usize
            + usize::from(zarr_chunk_bytes > 0)
            + usize::from(zarr_stats.shard_index_cache_bytes > 0);
        let block_hits = self.ctx.block_cache.hits.load(Ordering::Relaxed);
        let block_misses = self.ctx.block_cache.misses.load(Ordering::Relaxed);
        // L1 (decoded block_cache) misses fall through to L2 (WasmByteStore / CompressedRangeCache).
        // Avoid double-counting a single cold block read as two misses or diluting a 100% L2 hit to 50%.
        let cog_and_store_hits = block_hits + store_tel.cache_hits;
        let cog_and_store_misses = store_tel
            .cache_misses
            .max(block_misses.saturating_sub(store_tel.cache_hits));
        WasmCacheStats {
            opened_cogs: opened_cogs + opened_zarr,
            cached_blocks: cog_blocks_est + zarr_cached_est,
            cache_hits: cog_and_store_hits + zarr_stats.geo_cache_hits,
            cache_misses: cog_and_store_misses + zarr_stats.geo_cache_misses,
            remote_bytes_fetched: store_tel.remote_bytes_fetched,
            tiles_rendered: self.tiles_rendered.load(Ordering::Relaxed),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_iso8601_and_rfc3339_timestamps_accurately() {
        let utc = parse_iso8601_timestamp("2026-01-01T00:00:00Z").unwrap();
        let plus5 = parse_iso8601_timestamp("2026-01-01T05:00:00+05:00").unwrap();
        let minus5 = parse_iso8601_timestamp("2025-12-31T19:00:00-05:00").unwrap();
        let compact_tz = parse_iso8601_timestamp("2026-01-01T05:00:00+0500").unwrap();
        assert_eq!(utc.nanos_utc, plus5.nanos_utc);
        assert_eq!(utc.nanos_utc, minus5.nanos_utc);
        assert_eq!(utc.nanos_utc, compact_tz.nanos_utc);
        assert!(utc.has_tz);

        let frac_hi = parse_iso8601_timestamp("2026-01-01T00:00:00.5Z").unwrap();
        let frac_lo = parse_iso8601_timestamp("2026-01-01T00:00:00.25Z").unwrap();
        assert!(frac_hi.nanos_utc > frac_lo.nanos_utc);

        let date_only = parse_iso8601_timestamp("2024-02-29").unwrap();
        let space_sep = parse_iso8601_timestamp("2024-02-29 00:00:00").unwrap();
        assert_eq!(date_only.nanos_utc, space_sep.nanos_utc);
        assert!(!date_only.has_tz);

        assert!(parse_iso8601_timestamp("2026-02-29T00:00:00Z").is_err());
        assert!(parse_iso8601_timestamp("2026-13-01").is_err());
        assert!(parse_iso8601_timestamp("not-a-timestamp").is_err());
        assert!(parse_iso8601_timestamp("2026-01-01T00:00:00Zextra").is_err());
    }

    #[test]
    fn latest_numeric_handles_ascending_descending_and_rejects_ambiguous() {
        assert_eq!(
            resolve_latest_numeric_index("init_time", &[1000.0, 2000.0, 3000.0]).unwrap(),
            2
        );
        assert_eq!(
            resolve_latest_numeric_index("init_time", &[3000.0, 2000.0, 1000.0]).unwrap(),
            0
        );
        assert_eq!(resolve_latest_numeric_index("init_time", &[42.0]).unwrap(), 0);

        assert_eq!(
            resolve_latest_numeric_index("init_time", &[]).unwrap_err().code,
            WasmError::BAD_REQUEST
        );
        assert_eq!(
            resolve_latest_numeric_index("init_time", &[1000.0, 3000.0, 2000.0])
                .unwrap_err()
                .code,
            WasmError::BAD_REQUEST
        );
        assert_eq!(
            resolve_latest_numeric_index("init_time", &[1000.0, 2000.0, 2000.0])
                .unwrap_err()
                .code,
            WasmError::BAD_REQUEST
        );
        assert_eq!(
            resolve_latest_numeric_index("init_time", &[1000.0, f64::NAN])
                .unwrap_err()
                .code,
            WasmError::BAD_REQUEST
        );
    }

    #[test]
    fn latest_string_handles_ascending_descending_tz_and_rejects_ambiguous() {
        let asc = vec![
            "2026-01-01T00:00:00Z".to_string(),
            "2026-01-02T00:00:00Z".to_string(),
            "2026-01-03T00:00:00Z".to_string(),
        ];
        assert_eq!(resolve_latest_string_index("init_time", &asc).unwrap(), 2);

        let desc: Vec<String> = asc.iter().rev().cloned().collect();
        assert_eq!(resolve_latest_string_index("init_time", &desc).unwrap(), 0);

        // Chronological order disagrees with lexicographic string order due to timezone offset.
        let tz_asc = vec![
            "2026-01-01T05:00:00+05:00".to_string(),
            "2026-01-01T01:00:00Z".to_string(),
        ];
        assert_eq!(resolve_latest_string_index("init_time", &tz_asc).unwrap(), 1);
        let tz_desc: Vec<String> = tz_asc.iter().rev().cloned().collect();
        assert_eq!(resolve_latest_string_index("init_time", &tz_desc).unwrap(), 0);

        // Reject non-monotonic, duplicate instant, mixed tz/naive, and unsupported strings.
        let non_mono = vec![
            "2026-01-01T00:00:00Z".to_string(),
            "2026-01-03T00:00:00Z".to_string(),
            "2026-01-02T00:00:00Z".to_string(),
        ];
        assert_eq!(
            resolve_latest_string_index("init_time", &non_mono).unwrap_err().code,
            WasmError::BAD_REQUEST
        );

        let dup_instant = vec![
            "2026-01-01T00:00:00Z".to_string(),
            "2026-01-01T02:00:00+02:00".to_string(),
        ];
        assert_eq!(
            resolve_latest_string_index("init_time", &dup_instant)
                .unwrap_err()
                .code,
            WasmError::BAD_REQUEST
        );

        let mixed_tz = vec![
            "2026-01-01T00:00:00Z".to_string(),
            "2026-01-02T00:00:00".to_string(),
        ];
        assert_eq!(
            resolve_latest_string_index("init_time", &mixed_tz).unwrap_err().code,
            WasmError::BAD_REQUEST
        );

        let non_iso = vec!["run_a".to_string(), "run_b".to_string()];
        assert_eq!(
            resolve_latest_string_index("init_time", &non_iso).unwrap_err().code,
            WasmError::BAD_REQUEST
        );
    }

    #[test]
    fn compiled_handle_ids_never_reuse_across_clear_caches_or_new_engine() {
        let engine = WasmEngine::default();
        let h1 = engine.compile_render_options(RenderOptions::default()).unwrap();
        let z1 = engine.compile_zarr_options(ZarrRenderOptions::default()).unwrap();
        assert_ne!(h1, 0);
        assert_ne!(z1, 0);
        assert_ne!(h1, z1);

        engine.clear_caches();
        let h2 = engine.compile_render_options(RenderOptions::default()).unwrap();
        assert_ne!(h2, h1, "handle ID must not collide after clear_caches()");

        // Replacing the whole engine (as `browser_bindings::clear_caches()` does) must also
        // never re-issue prior handle IDs.
        let fresh_engine = WasmEngine::default();
        let h3 = fresh_engine
            .compile_render_options(RenderOptions::default())
            .unwrap();
        assert_ne!(h3, h1);
        assert_ne!(h3, h2);
    }

    #[test]
    fn block_cache_budget_normalizes_and_configures_engine() {
        assert_eq!(normalize_block_cache_bytes(0), DEFAULT_WASM_BLOCK_CACHE_BYTES);
        assert_eq!(normalize_block_cache_bytes(64), MIN_WASM_BLOCK_CACHE_BYTES);
        assert_eq!(normalize_block_cache_bytes(16 * 1024 * 1024), 16 * 1024 * 1024);

        let e_default = WasmEngine::default();
        assert_eq!(e_default.block_cache_bytes(), DEFAULT_WASM_BLOCK_CACHE_BYTES);

        let e_split = WasmEngine::with_block_cache_bytes(WasmByteStore::new(), 16 * 1024 * 1024);
        assert_eq!(e_split.block_cache_bytes(), 16 * 1024 * 1024);
        // Redundant per-worker raw COG and raw Zarr caches are disabled on WASM32;
        // decoded caches receive the full per-worker budget without static partitioning cliffs.
        assert!(!e_split.ctx.raw_block_cache.is_enabled());
        e_split
            .ctx
            .zarr_caches
            .remote_chunks
            .put("raw/0".into(), bytes::Bytes::from_static(b"compressed"));
        assert!(
            e_split.ctx.zarr_caches.remote_chunks.get("raw/0").is_none(),
            "raw Zarr chunk cache must decline retention on WASM32"
        );
        e_split
            .ctx
            .zarr_caches
            .decoded_chunks
            .put("dec/0".into(), Arc::new(vec![1u8; 1024]));
        assert!(
            e_split.ctx.zarr_caches.decoded_chunks.get("dec/0").is_some(),
            "decoded Zarr chunk cache must retain entries within budget"
        );
        assert!(
            e_split.cache_stats().cached_blocks >= 1,
            "cache_stats().cached_blocks must reflect decoded Zarr chunks"
        );
    }

    #[test]
    fn resolve_latest_ord_index_preserves_64bit_integer_precision_above_2_pow_53() {
        let base_i64: i64 = 1_i64 << 53;
        assert_eq!(
            resolve_latest_ord_index("time", &[base_i64, base_i64 + 1]).unwrap(),
            1
        );
        assert_eq!(
            resolve_latest_ord_index("time", &[base_i64 + 1, base_i64]).unwrap(),
            0
        );
        assert_eq!(
            resolve_latest_ord_index("time", &[base_i64, base_i64])
                .unwrap_err()
                .code,
            WasmError::BAD_REQUEST
        );

        let base_u64: u64 = 1_u64 << 53;
        assert_eq!(
            resolve_latest_ord_index("time", &[base_u64, base_u64 + 1]).unwrap(),
            1
        );
        assert_eq!(
            resolve_latest_ord_index("time", &[base_u64 + 1, base_u64]).unwrap(),
            0
        );
    }

    #[test]
    fn colorize_f32_plane_rgba_and_png_special_values_and_rescale_modes() {
        let plane = [
            f32::NAN,
            f32::NEG_INFINITY,
            0.0,
            50.0,
            100.0,
            f32::INFINITY,
        ];
        let lut = ColormapName::Viridis.lut();

        // Standard rescale [0, 100]: NaN -> transparent, -inf -> 0, +inf -> 255.
        let rgba = WasmEngine::colorize_f32_plane_rgba(&plane, 0.0, 100.0, Some("viridis"))
            .expect("viridis rgba");
        assert_eq!(rgba.len(), plane.len() * 4);
        assert_eq!(&rgba[0..4], &[0, 0, 0, 0], "NaN must be transparent");
        assert_eq!(
            &rgba[4..8],
            &[lut.rgb[0][0], lut.rgb[0][1], lut.rgb[0][2], 255],
            "-inf must clamp to LUT index 0"
        );
        assert_eq!(
            &rgba[8..12],
            &[lut.rgb[0][0], lut.rgb[0][1], lut.rgb[0][2], 255]
        );
        assert_eq!(
            &rgba[16..20],
            &[lut.rgb[255][0], lut.rgb[255][1], lut.rgb[255][2], 255]
        );
        assert_eq!(
            &rgba[20..24],
            &[lut.rgb[255][0], lut.rgb[255][1], lut.rgb[255][2], 255],
            "+inf must clamp to LUT index 255"
        );

        // Zero-width rescale [50, 50]: delegates to render_f32_array's safe_rescale_denom (1e-12),
        // so values < 50 clamp to 0, == 50 map to 0, > 50 clamp to 255, NaN stays transparent.
        let zero_w = WasmEngine::colorize_f32_plane_rgba(&plane, 50.0, 50.0, Some("viridis"))
            .expect("zero-width rescale");
        assert_eq!(&zero_w[0..4], &[0, 0, 0, 0]);
        assert_eq!(
            &zero_w[8..12],
            &[lut.rgb[0][0], lut.rgb[0][1], lut.rgb[0][2], 255]
        );
        assert_eq!(
            &zero_w[12..16],
            &[lut.rgb[0][0], lut.rgb[0][1], lut.rgb[0][2], 255]
        );
        assert_eq!(
            &zero_w[16..20],
            &[lut.rgb[255][0], lut.rgb[255][1], lut.rgb[255][2], 255]
        );

        // Inverted rescale [100, 0]: 0.0 -> 255, 100.0 -> 0, -inf -> 255, +inf -> 0.
        let inv = WasmEngine::colorize_f32_plane_rgba(&plane, 100.0, 0.0, Some("viridis"))
            .expect("inverted rescale");
        assert_eq!(&inv[0..4], &[0, 0, 0, 0]);
        assert_eq!(
            &inv[4..8],
            &[lut.rgb[255][0], lut.rgb[255][1], lut.rgb[255][2], 255]
        );
        assert_eq!(
            &inv[8..12],
            &[lut.rgb[255][0], lut.rgb[255][1], lut.rgb[255][2], 255]
        );
        assert_eq!(
            &inv[16..20],
            &[lut.rgb[0][0], lut.rgb[0][1], lut.rgb[0][2], 255]
        );
        assert_eq!(
            &inv[20..24],
            &[lut.rgb[0][0], lut.rgb[0][1], lut.rgb[0][2], 255]
        );

        // PNG encoding succeeds with valid PNG signature and rejects dimension mismatch / bad cmap.
        let png = WasmEngine::colorize_f32_plane_png(&plane, 3, 2, 0.0, 100.0, Some("viridis"))
            .expect("viridis png");
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
        assert!(WasmEngine::colorize_f32_plane_png(&plane, 2, 2, 0.0, 100.0, None).is_err());
        assert!(WasmEngine::colorize_f32_plane_rgba(&plane, 0.0, 100.0, Some("nope")).is_err());
        assert!(WasmEngine::colorize_f32_plane_rgba(&[], 0.0, 100.0, None).unwrap().is_empty());
    }

    #[test]
    fn set_block_cache_bytes_resizes_in_place_without_wiping_tables() {
        let engine = WasmEngine::new(WasmByteStore::new());
        let cog_opts = engine
            .compile_render_options(crate::RenderOptions {
                colormap_name: Some("viridis".to_string()),
                ..Default::default()
            })
            .expect("compile cog render options");
        let zarr_opts = engine
            .compile_zarr_options(crate::ZarrRenderOptions {
                variable: "temp".to_string(),
                ..Default::default()
            })
            .expect("compile zarr render options");
        engine.register_local_cog("local://keep.tif".to_string(), Bytes::from_static(b"II*\0"));

        // Populate Zarr decoded chunk cache and shard index cache above the 1 MiB target.
        let big = Arc::new(vec![42u8; 768 * 1024]);
        engine
            .ctx
            .zarr_caches
            .decoded_chunks
            .put(Arc::from("chunk-1"), Arc::clone(&big));
        engine
            .ctx
            .zarr_caches
            .decoded_chunks
            .put(Arc::from("chunk-2"), Arc::clone(&big));
        assert!(engine.ctx.zarr_caches.decoded_chunks.current_bytes() > 1024 * 1024);

        let effective = engine.set_block_cache_bytes(1024 * 1024);
        assert_eq!(effective, 1024 * 1024);
        assert_eq!(engine.block_cache_bytes(), 1024 * 1024);
        assert!(
            engine.ctx.zarr_caches.decoded_chunks.current_bytes() <= 1024 * 1024,
            "decoded_chunks should shrink to new budget"
        );

        // Both compiled handles and registered local:// source must remain intact.
        engine.with_tables(|t| {
            assert!(t.compiled_render_opts.contains_key(&cog_opts));
            assert!(t.compiled_zarr_opts.contains_key(&zarr_opts));
            assert!(t.local_aliases.contains_key("local://keep.tif"));
        });
    }

    #[test]
    fn local_alias_generation_stays_monotonic_and_bounded_across_clears_1686() {
        let engine = WasmEngine::default();
        let a1 = engine.bump_local_alias("local://a.tif");
        let b1 = engine.bump_local_alias("local://b.tif");
        assert_ne!(a1, b1);
        engine.clear_caches();
        engine.with_tables(|t| assert!(t.local_aliases.is_empty()));
        let a2 = engine.bump_local_alias("local://a.tif");
        assert_ne!(a1, a2, "generation must stay monotonic across clear_caches()");
    }

    #[test]
    fn cache_stats_includes_decoded_block_cache_hits_and_misses() {
        let engine = WasmEngine::default();
        assert_eq!(engine.cache_stats().cache_hits, 0);
        assert_eq!(engine.cache_stats().cache_misses, 0);

        engine.ctx.block_cache.hits.fetch_add(7, Ordering::Relaxed);
        engine.ctx.block_cache.misses.fetch_add(3, Ordering::Relaxed);

        let stats = engine.cache_stats();
        assert_eq!(stats.cache_hits, 7);
        assert_eq!(stats.cache_misses, 3);
    }

    #[test]
    fn wasm_error_maps_tiler_work_errors_to_bad_request_1759() {
        use cogzilla_tiler::WorkError;
        let too_large = WasmError::from(TilerError::Work(WorkError::TooLarge {
            needed: 512,
            limit: 256,
        }));
        assert_eq!(too_large.code, WasmError::BAD_REQUEST);

        let busy = WasmError::from(TilerError::Work(WorkError::Busy {
            needed: 128,
            available: 64,
            limit: 256,
        }));
        assert_eq!(busy.code, WasmError::BAD_REQUEST);
    }

    #[test]
    fn custom_colormap_parsing_normalization_and_style_rejection() {
        // Valid discrete and interval colormaps parse cleanly; blank/empty returns None.
        let discrete = parse_custom_colormap(Some(r#"{"1":[255,0,0,255]}"#), false)
            .unwrap()
            .expect("discrete custom_colormap");
        assert!(matches!(discrete, CustomColormap::Discrete { direct_lookup: true, .. }));

        let interval = parse_custom_colormap(Some(r#"[[[0,10],[0,255,0,255]]]"#), true)
            .unwrap()
            .expect("interval custom_colormap");
        assert!(matches!(interval, CustomColormap::Intervals { direct_lookup: false, .. }));

        assert!(parse_custom_colormap(None, false).unwrap().is_none());
        assert!(parse_custom_colormap(Some(""), false).unwrap().is_none());
        assert!(parse_custom_colormap(Some("   \n\t "), false).unwrap().is_none());

        let invalid = parse_custom_colormap(Some("not json"), false).unwrap_err();
        assert_eq!(invalid.code, WasmError::BAD_REQUEST);

        // SingleBand accepts custom_colormap.
        let mut single_plan = build_render_plan(&RenderOptions::default(), 1, 1).unwrap();
        attach_custom_colormap(&mut single_plan, Some(&discrete)).unwrap();
        assert!(single_plan.custom_colormap.is_some());

        // Non-single-band styles reject custom_colormap with BAD_REQUEST.
        let rgb_opts: RenderOptions = serde_json::from_str(r#"{"bidx":[1,2,3]}"#).unwrap();
        let mut rgb_plan = build_render_plan(&rgb_opts, 4, 1).unwrap();
        assert_eq!(
            attach_custom_colormap(&mut rgb_plan, Some(&discrete))
                .unwrap_err()
                .code,
            WasmError::BAD_REQUEST
        );

        let default_rgb_plan = build_render_plan(&RenderOptions::default(), 4, 1).unwrap();
        assert!(!supports_custom_colormap(&default_rgb_plan.style));

        let expr_rgb_opts: RenderOptions =
            serde_json::from_str(r#"{"expression":"b1;b2;b3"}"#).unwrap();
        let mut expr_rgb_plan = build_render_plan(&expr_rgb_opts, 3, 1).unwrap();
        assert_eq!(
            attach_custom_colormap(&mut expr_rgb_plan, Some(&discrete))
                .unwrap_err()
                .code,
            WasmError::BAD_REQUEST
        );

        let sar_rgb_opts: RenderOptions =
            serde_json::from_str(r#"{"expression":"sar_rgb"}"#).unwrap();
        let mut sar_rgb_plan = build_render_plan(&sar_rgb_opts, 2, 1).unwrap();
        assert_eq!(
            attach_custom_colormap(&mut sar_rgb_plan, Some(&discrete))
                .unwrap_err()
                .code,
            WasmError::BAD_REQUEST
        );

        let multiband_opts: RenderOptions = serde_json::from_str(r#"{"bidx":[1,2]}"#).unwrap();
        let mut multiband_plan = build_render_plan(&multiband_opts, 4, 1).unwrap();
        assert_eq!(
            attach_custom_colormap(&mut multiband_plan, Some(&discrete))
                .unwrap_err()
                .code,
            WasmError::BAD_REQUEST
        );
    }

    #[test]
    fn compile_render_and_zarr_options_validate_upfront_and_cache_custom_colormap() {
        let engine = WasmEngine::default();

        // Reject invalid color_formula, custom_colormap, expression, bidx, and RGB+custom_colormap.
        for bad_json in [
            r#"{"color_formula":"NotAFormula 9"}"#,
            r#"{"custom_colormap":"not json"}"#,
            r#"{"expression":"b1+"}"#,
            r#"{"bidx":[1,2],"colormap":"viridis"}"#,
            r#"{"bidx":[1,2,3],"custom_colormap":"{\"1\":[255,0,0,255]}"}"#,
            r#"{"expression":"sar_rgb","custom_colormap":"{\"1\":[255,0,0,255]}"}"#,
            r#"{"bidx":0}"#,
            r#"{"bidx":[]}"#,
            r#"{"bidx":[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16]}"#,
        ] {
            let opts: RenderOptions = serde_json::from_str(bad_json).unwrap();
            let err = engine.compile_render_options(opts).unwrap_err();
            assert_eq!(
                err.code,
                WasmError::BAD_REQUEST,
                "expected BAD_REQUEST for {bad_json}"
            );
        }

        // Valid custom_colormap is pre-parsed and cached in the compiled handle.
        let valid_opts: RenderOptions = serde_json::from_str(
            r#"{"bidx":1,"custom_colormap":"{\"1\":[255,0,0,255]}"}"#,
        )
        .unwrap();
        let h = engine.compile_render_options(valid_opts).unwrap();
        engine.with_tables(|t| {
            let entry = t.compiled_render_opts.get(&h).expect("compiled handle");
            assert!(entry.custom_colormap.is_some());
        });

        // Blank custom_colormap compiles cleanly to None.
        let blank_opts: RenderOptions =
            serde_json::from_str(r#"{"bidx":[1,2,3],"custom_colormap":"   "}"#).unwrap();
        let hb = engine.compile_render_options(blank_opts).unwrap();
        engine.with_tables(|t| {
            let entry = t.compiled_render_opts.get(&hb).expect("compiled blank handle");
            assert!(entry.custom_colormap.is_none());
        });

        // Zarr upfront validation and pre-parsing.
        let bad_zarr: ZarrRenderOptions =
            serde_json::from_str(r#"{"variable":"t2m","custom_colormap":"{bad"}"#).unwrap();
        assert_eq!(
            engine.compile_zarr_options(bad_zarr).unwrap_err().code,
            WasmError::BAD_REQUEST
        );

        let good_zarr: ZarrRenderOptions = serde_json::from_str(
            r#"{"variable":"t2m","custom_colormap":"{\"10\":[0,128,255,255]}"}"#,
        )
        .unwrap();
        let zh = engine.compile_zarr_options(good_zarr).unwrap();
        engine.with_tables(|t| {
            let entry = t.compiled_zarr_opts.get(&zh).expect("compiled zarr handle");
            assert!(entry.custom_colormap.is_some());
        });
    }

    #[test]
    fn embedded_palette_forces_nearest_by_default_and_skips_raw_f32() {
        let palette = [[0u8, 0, 0, 255], [255, 0, 0, 255], [0, 255, 0, 255]];

        // Default single-band PNG: applies palette and forces Nearest.
        let default_opts = RenderOptions::default();
        let mut plan = build_render_plan(&default_opts, 1, 1).unwrap();
        apply_embedded_palette_if_applicable(&mut plan, &default_opts, OutputFormat::Png, Some(&palette));
        assert!(plan.custom_colormap.is_some());
        assert_eq!(plan.resample, ResampleMode::Nearest);

        // Blank colormap_name / custom_colormap / reproject must NOT suppress palette or Nearest.
        let blank_opts = RenderOptions {
            colormap_name: Some("  ".into()),
            custom_colormap: Some("".into()),
            reproject: Some("  ".into()),
            ..Default::default()
        };
        let mut blank_plan = build_render_plan(&blank_opts, 1, 1).unwrap();
        apply_embedded_palette_if_applicable(
            &mut blank_plan,
            &blank_opts,
            OutputFormat::RawRgba,
            Some(&palette),
        );
        assert!(blank_plan.custom_colormap.is_some());
        assert_eq!(blank_plan.resample, ResampleMode::Nearest);

        // Empty JSON object / array custom_colormap deserializes to None and falls through to
        // the embedded palette instead of rendering transparent tiles.
        for empty_cm_json in [
            r#"{"custom_colormap":{}}"#,
            r#"{"custom_colormap":[]}"#,
            r#"{"custom_colormap":"{}"}"#,
            r#"{"custom_colormap":"[]"}"#,
        ] {
            let empty_opts: RenderOptions = serde_json::from_str(empty_cm_json).unwrap();
            let mut empty_plan = build_render_plan(&empty_opts, 1, 1).unwrap();
            apply_embedded_palette_if_applicable(
                &mut empty_plan,
                &empty_opts,
                OutputFormat::Png,
                Some(&palette),
            );
            assert!(
                empty_plan.custom_colormap.is_some(),
                "embedded palette should apply for {empty_cm_json}"
            );
            assert_eq!(empty_plan.resample, ResampleMode::Nearest);
        }

        // Explicit reproject is preserved even when palette is auto-applied.
        let explicit_resamp = RenderOptions {
            reproject: Some("bilinear".into()),
            ..Default::default()
        };
        let mut resamp_plan = build_render_plan(&explicit_resamp, 1, 1).unwrap();
        apply_embedded_palette_if_applicable(
            &mut resamp_plan,
            &explicit_resamp,
            OutputFormat::Png,
            Some(&palette),
        );
        assert!(resamp_plan.custom_colormap.is_some());
        assert_eq!(resamp_plan.resample, ResampleMode::Bilinear);

        // OutputFormat::RawF32 skips auto-palette and leaves resample unchanged.
        let mut f32_plan = build_render_plan(&default_opts, 1, 1).unwrap();
        let initial_resample = f32_plan.resample;
        apply_embedded_palette_if_applicable(
            &mut f32_plan,
            &default_opts,
            OutputFormat::RawF32,
            Some(&palette),
        );
        assert!(f32_plan.custom_colormap.is_none());
        assert_eq!(f32_plan.resample, initial_resample);

        // Explicit rescale or colormap_name suppresses auto-palette.
        let rescaled_opts = RenderOptions {
            rescale: Some([0.0, 255.0]),
            ..Default::default()
        };
        let mut rescaled_plan = build_render_plan(&rescaled_opts, 1, 1).unwrap();
        apply_embedded_palette_if_applicable(
            &mut rescaled_plan,
            &rescaled_opts,
            OutputFormat::Png,
            Some(&palette),
        );
        assert!(rescaled_plan.custom_colormap.is_none());
    }

    #[test]
    fn compile_options_accepts_raw_json_object_and_array_custom_colormap() {
        let engine = WasmEngine::default();

        let obj_opts: RenderOptions =
            serde_json::from_str(r#"{"bidx":1,"custom_colormap":{"1":[255,0,0,255]}}"#).unwrap();
        let h_obj = engine.compile_render_options(obj_opts).unwrap();
        engine.with_tables(|t| {
            let entry = t.compiled_render_opts.get(&h_obj).unwrap();
            assert!(matches!(
                entry.custom_colormap,
                Some(CustomColormap::Discrete { .. })
            ));
        });

        let arr_opts: RenderOptions = serde_json::from_str(
            r#"{"bidx":1,"custom_colormap":[[[0,10],[0,255,0,255]]]}"#,
        )
        .unwrap();
        let h_arr = engine.compile_render_options(arr_opts).unwrap();
        engine.with_tables(|t| {
            let entry = t.compiled_render_opts.get(&h_arr).unwrap();
            assert!(matches!(
                entry.custom_colormap,
                Some(CustomColormap::Intervals { .. })
            ));
        });

        let z_obj: ZarrRenderOptions = serde_json::from_str(
            r#"{"variable":"t2m","custom_colormap":{"10":[0,128,255,255]}}"#,
        )
        .unwrap();
        let zh = engine.compile_zarr_options(z_obj).unwrap();
        engine.with_tables(|t| {
            let entry = t.compiled_zarr_opts.get(&zh).unwrap();
            assert!(matches!(
                entry.custom_colormap,
                Some(CustomColormap::Discrete { .. })
            ));
        });
    }

    #[test]
    fn zarr_unscale_transforms_default_rescale_including_negative_scale() {
        // Positive scale + offset
        assert_eq!(
            resolve_zarr_default_rescale(Some(0.0), Some(10_000.0), true, Some((0.01, 273.15))),
            (273.15, 373.15)
        );
        // Negative scale orders (min, max) properly
        assert_eq!(
            resolve_zarr_default_rescale(Some(0.0), Some(100.0), true, Some((-0.5, 50.0))),
            (0.0, 50.0)
        );
        // unscale=false leaves packed bounds intact
        assert_eq!(
            resolve_zarr_default_rescale(Some(0.0), Some(10_000.0), false, Some((0.01, 273.15))),
            (0.0, 10_000.0)
        );
        // No scale_offset leaves bounds intact
        assert_eq!(
            resolve_zarr_default_rescale(Some(-10.0), Some(40.0), true, None),
            (-10.0, 40.0)
        );
        // Missing valid_min/valid_max keeps generic (0.0, 1.0) fallback
        assert_eq!(
            resolve_zarr_default_rescale(None, None, true, Some((0.01, 273.15))),
            (0.0, 1.0)
        );
    }
}
