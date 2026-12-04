//! Zarr chunk window reader (#365).
//!
//! Fetches covering chunks concurrently through [`ZarrStore`], decodes them into
//! [`cogzilla_codec::DecodedBand`] with exact edge dimensions and [`BlockStats`], and maps
//! unwritten chunks (when `fill_value` is present) to `None` so downstream kernel consumers can
//! construct a `BandSource` with sparse all-nodata fast paths.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::ops::Range;
use std::sync::{Arc, OnceLock};

use cogzilla_codec::{AlignedF32Slab, BandData, BlockStats, DecodedBand};
pub use cogzilla_raster::PixelWindow;
use futures_util::stream::{self, StreamExt};

use crate::codecs::{PlaneSlicePlan, max_decoded_bytes_per_sample};
use crate::decode_pool::{DecodeWork, decode_parallel};
use crate::sharding::{
    ShardIndexCache, ShardingConfig, decode_sharded_inner_chunk, fetch_sharded_inner_chunk_raw,
    fetch_sharded_raw_batch, fetch_sharded_raw_batch_with_meta,
};
use crate::temporal::{
    TemporalOp, TemporalParams, TemporalSlice, TileTemporalAccumulator, compute_stats_f64,
    decode_sample_f64,
};
use crate::{
    ArrangedDims, ArrayMeta, SampleType, ZarrError, ZarrStore, ZarrVersion, arrange_dims,
    decode_chunk_bytes,
};

/// Default concurrency limit for chunk fetches inside a single window read.
pub const DEFAULT_CHUNK_CONCURRENCY: usize = 16;

/// Default maximum number of chunks a single Zarr request may fan out to (#386).
pub const DEFAULT_MAX_CHUNKS_PER_REQUEST: usize = 256;

/// Default maximum total decoded bytes across all covering chunks in one Zarr request (256 MiB, #386).
pub const DEFAULT_MAX_DECODED_WINDOW_BYTES: usize = 256 * 1024 * 1024;

/// Default maximum combined decoded bytes for 2-D curvilinear `(lat, lon)` coordinate arrays (64 MiB, #783).
pub const DEFAULT_MAX_CURVILINEAR_COORD_BYTES: usize = 64 * 1024 * 1024;

/// Alias for [`DEFAULT_MAX_CURVILINEAR_COORD_BYTES`].
pub const MAX_CURVILINEAR_COORD_BYTES: usize = DEFAULT_MAX_CURVILINEAR_COORD_BYTES;

/// Pre-fetch fan-out and decoded-byte safety caps (#386, #783).
/// Default maximum total unique `(tz, ty, tx)` chunks permitted for `/zarr/timeseries` (#797).
pub const DEFAULT_MAX_TIMESERIES_CHUNKS: usize = 4096;

/// Environment variable overriding [`ZarrCaps::max_chunks_per_request`].
pub const ZARR_MAX_CHUNKS_PER_REQUEST_ENV: &str = "COGZILLA_ZARR_MAX_CHUNKS_PER_REQUEST";

/// Environment variable overriding [`ZarrCaps::max_decoded_window_bytes`].
pub const ZARR_MAX_DECODED_WINDOW_BYTES_ENV: &str = "COGZILLA_ZARR_MAX_DECODED_WINDOW_BYTES";

/// Environment variable overriding [`ZarrCaps::max_curvilinear_coord_bytes`].
pub const ZARR_MAX_COORD_BYTES_ENV: &str = "COGZILLA_ZARR_MAX_COORD_BYTES";

/// Environment variable overriding [`ZarrCaps::max_timeseries_chunks`].
pub const ZARR_MAX_TIMESERIES_CHUNKS_ENV: &str = "COGZILLA_ZARR_MAX_TIMESERIES_CHUNKS";

/// Pre-fetch fan-out and decoded-byte safety caps (#386, #783, #797).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZarrCaps {
    pub max_chunks_per_request: usize,
    pub max_decoded_window_bytes: usize,
    pub max_curvilinear_coord_bytes: usize,
    pub max_timeseries_chunks: usize,
}

impl Default for ZarrCaps {
    fn default() -> Self {
        Self {
            max_chunks_per_request: DEFAULT_MAX_CHUNKS_PER_REQUEST,
            max_decoded_window_bytes: DEFAULT_MAX_DECODED_WINDOW_BYTES,
            max_curvilinear_coord_bytes: DEFAULT_MAX_CURVILINEAR_COORD_BYTES,
            max_timeseries_chunks: DEFAULT_MAX_TIMESERIES_CHUNKS,
        }
    }
}

fn parse_positive_usize(
    get: &dyn Fn(&str) -> Option<String>,
    var: &'static str,
    default: usize,
) -> usize {
    let Some(raw) = get(var) else {
        return default;
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return default;
    }
    match trimmed.parse::<usize>() {
        Ok(v) if v > 0 => v,
        _ => {
            tracing::warn!(
                var,
                raw = %raw,
                default,
                "invalid environment variable (expected positive integer; using default)"
            );
            default
        }
    }
}

impl ZarrCaps {
    /// Parse caps from an arbitrary environment lookup function (used by [`Self::global`] and
    /// unit tests) reading `COGZILLA_ZARR_MAX_CHUNKS_PER_REQUEST`,
    /// `COGZILLA_ZARR_MAX_DECODED_WINDOW_BYTES`, `COGZILLA_ZARR_MAX_COORD_BYTES`, and
    /// `COGZILLA_ZARR_MAX_TIMESERIES_CHUNKS`, falling back to defaults on unset, zero, or
    /// unparseable values (logging a warning when a non-empty value is ignored).
    pub fn from_lookup(get: &dyn Fn(&str) -> Option<String>) -> Self {
        Self {
            max_chunks_per_request: parse_positive_usize(
                get,
                ZARR_MAX_CHUNKS_PER_REQUEST_ENV,
                DEFAULT_MAX_CHUNKS_PER_REQUEST,
            ),
            max_decoded_window_bytes: parse_positive_usize(
                get,
                ZARR_MAX_DECODED_WINDOW_BYTES_ENV,
                DEFAULT_MAX_DECODED_WINDOW_BYTES,
            ),
            max_curvilinear_coord_bytes: parse_positive_usize(
                get,
                ZARR_MAX_COORD_BYTES_ENV,
                DEFAULT_MAX_CURVILINEAR_COORD_BYTES,
            ),
            max_timeseries_chunks: parse_positive_usize(
                get,
                ZARR_MAX_TIMESERIES_CHUNKS_ENV,
                DEFAULT_MAX_TIMESERIES_CHUNKS,
            ),
        }
    }

    /// Process-wide caps parsed once from the environment and cached in a [`OnceLock`].
    pub fn global() -> Self {
        static CAPS: OnceLock<ZarrCaps> = OnceLock::new();
        *CAPS.get_or_init(|| Self::from_lookup(&|k| std::env::var(k).ok()))
    }

    /// Load caps from `COGZILLA_ZARR_MAX_CHUNKS_PER_REQUEST`,
    /// `COGZILLA_ZARR_MAX_DECODED_WINDOW_BYTES`, `COGZILLA_ZARR_MAX_COORD_BYTES`, and
    /// `COGZILLA_ZARR_MAX_TIMESERIES_CHUNKS`, falling back to defaults.
    ///
    /// Cached once per process via [`Self::global`] so request hot paths do not re-read the
    /// process environment.
    pub fn from_env() -> Self {
        Self::global()
    }
}

/// Rectangular chunk-grid window covering a requested pixel-space rectangle `[x0..x1, y0..y1]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkWindow {
    pub ifd_w: u32,
    pub ifd_h: u32,
    pub tile_w: u32,
    pub tile_h: u32,
    pub tx0: u32,
    pub ty0: u32,
    pub grid_w: u32,
    pub grid_h: u32,
}

impl ChunkWindow {
    /// Compute the covering chunk grid for pixel window `[x0..x1, y0..y1]` on any N-D array (`rank >= 2`).
    pub fn from_pixel_window(
        meta: &ArrayMeta,
        x0: u32,
        y0: u32,
        x1: u32,
        y1: u32,
    ) -> Result<Self, ZarrError> {
        Self::from_pixel_window_with_dims(meta, None, x0, y0, x1, y1)
    }

    /// Compute the covering chunk grid respecting [`ArrangedDims`] spatial axis ordering.
    pub fn from_pixel_window_dims(
        meta: &ArrayMeta,
        dims: &ArrangedDims,
        x0: u32,
        y0: u32,
        x1: u32,
        y1: u32,
    ) -> Result<Self, ZarrError> {
        Self::from_pixel_window_with_dims(meta, Some(dims), x0, y0, x1, y1)
    }

    fn from_pixel_window_with_dims(
        meta: &ArrayMeta,
        dims: Option<&ArrangedDims>,
        x0: u32,
        y0: u32,
        x1: u32,
        y1: u32,
    ) -> Result<Self, ZarrError> {
        meta.require_renderable_rank()?;
        let sharding = ShardingConfig::from_meta(meta)?;
        let effective_chunk_shape = sharding
            .as_ref()
            .map(|s| s.inner_chunk_shape.as_slice())
            .unwrap_or(&meta.chunk_shape);
        let (h_u64, w_u64, ch_u64, cw_u64) = match dims {
            Some(d) => (
                meta.shape[d.y_axis],
                meta.shape[d.x_axis],
                effective_chunk_shape[d.y_axis],
                effective_chunk_shape[d.x_axis],
            ),
            None => spatial_dims(meta, effective_chunk_shape)?,
        };
        let ifd_w = u32::try_from(w_u64).map_err(|_| ZarrError::InvalidSelection {
            detail: format!("array width {w_u64} exceeds u32"),
        })?;
        let ifd_h = u32::try_from(h_u64).map_err(|_| ZarrError::InvalidSelection {
            detail: format!("array height {h_u64} exceeds u32"),
        })?;
        let tile_w = u32::try_from(cw_u64).map_err(|_| ZarrError::InvalidSelection {
            detail: format!("chunk width {cw_u64} exceeds u32"),
        })?;
        let tile_h = u32::try_from(ch_u64).map_err(|_| ZarrError::InvalidSelection {
            detail: format!("chunk height {ch_u64} exceeds u32"),
        })?;
        if tile_w == 0 || tile_h == 0 || ifd_w == 0 || ifd_h == 0 {
            return Err(ZarrError::InvalidSelection {
                detail: "array or chunk spatial dimension is zero".into(),
            });
        }

        let cx0 = x0.min(ifd_w);
        let cy0 = y0.min(ifd_h);
        let cx1 = x1.min(ifd_w);
        let cy1 = y1.min(ifd_h);
        if cx0 >= cx1 || cy0 >= cy1 {
            return Ok(Self {
                ifd_w,
                ifd_h,
                tile_w,
                tile_h,
                tx0: 0,
                ty0: 0,
                grid_w: 0,
                grid_h: 0,
            });
        }

        let tx0 = cx0 / tile_w;
        let ty0 = cy0 / tile_h;
        let tx1 = (cx1 - 1) / tile_w;
        let ty1 = (cy1 - 1) / tile_h;
        Ok(Self {
            ifd_w,
            ifd_h,
            tile_w,
            tile_h,
            tx0,
            ty0,
            grid_w: tx1 - tx0 + 1,
            grid_h: ty1 - ty0 + 1,
        })
    }

    /// Exact total number of chunks in this window (`grid_w * grid_h`) in `u64`, immune to
    /// 32-bit `usize` wraparound on `wasm32` (#1687).
    #[inline]
    pub fn chunk_count_u64(&self) -> u64 {
        u64::from(self.grid_w) * u64::from(self.grid_h)
    }

    /// Total number of chunks in this window (`grid_w * grid_h`), saturating at `usize::MAX`.
    pub fn chunk_count(&self) -> usize {
        usize::try_from(self.chunk_count_u64()).unwrap_or(usize::MAX)
    }

    /// Enforce fan-out and total decoded-byte caps from metadata BEFORE issuing any upstream GET (#386).
    pub fn check_caps(&self, meta: &ArrayMeta, caps: &ZarrCaps) -> Result<(), ZarrError> {
        self.check_caps_for_time_chunks(meta, caps, 1)
    }

    /// Enforce fan-out and total decoded-byte caps across `num_time_chunks` unique temporal
    /// chunk groups before issuing any upstream GET (#386, #729).
    pub fn check_caps_for_time_chunks(
        &self,
        meta: &ArrayMeta,
        caps: &ZarrCaps,
        num_time_chunks: usize,
    ) -> Result<(), ZarrError> {
        let count_u64 = self.chunk_count_u64().saturating_mul(num_time_chunks as u64);
        if count_u64 > caps.max_chunks_per_request as u64 {
            return Err(ZarrError::CapExceeded {
                kind: "covering chunk count",
                computed: usize::try_from(count_u64).unwrap_or(usize::MAX),
                cap: caps.max_chunks_per_request,
            });
        }
        let count = count_u64 as usize;
        let sharding = ShardingConfig::from_meta(meta)?;
        let chunk_shape = sharding
            .as_ref()
            .map(|s| s.inner_chunk_shape.as_slice())
            .unwrap_or(&meta.chunk_shape);
        let chunk_elems = chunk_shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(usize::try_from(d).ok()?))
            .unwrap_or(usize::MAX);
        let mut max_bps = max_decoded_bytes_per_sample(meta)?;
        if ValidRangeFilter::from_meta(meta).is_active()
            && matches!(meta.dtype, SampleType::Uint8 | SampleType::Bool | SampleType::Uint16)
        {
            // Active CF valid_min/valid_max promotes U8/U16 blocks to BandData::F32 (4 bytes/sample).
            max_bps = max_bps.max(4);
        }
        let chunk_bytes = chunk_elems.saturating_mul(max_bps);
        let window_bytes = count.saturating_mul(chunk_bytes);
        if window_bytes > caps.max_decoded_window_bytes {
            return Err(ZarrError::CapExceeded {
                kind: "decoded window bytes",
                computed: window_bytes,
                cap: caps.max_decoded_window_bytes,
            });
        }
        Ok(())
    }

    /// Valid (edge-truncated) `(width, height)` for chunk `(tx, ty)`.
    pub fn valid_chunk_dims(&self, tx: u32, ty: u32) -> (u32, u32) {
        let ox = tx * self.tile_w;
        let oy = ty * self.tile_h;
        let w = self.ifd_w.saturating_sub(ox).min(self.tile_w);
        let h = self.ifd_h.saturating_sub(oy).min(self.tile_h);
        (w, h)
    }
}

/// Exact 64-bit integer nodata value for `Int64` / `Uint64` Zarr arrays, avoiding IEEE-754
/// `f64` 53-bit significand rounding for values with magnitude above `2^53`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExactInt64Nodata {
    /// Exact signed 64-bit integer nodata value.
    I64(i64),
    /// Exact unsigned 64-bit integer nodata value.
    U64(u64),
}

/// Convert a finite integral `f64` in `[-2^63, 2^63)` to its exact `i64` representation.
#[inline]
pub(crate) fn exact_i64_from_f64(v: f64) -> Option<i64> {
    if v.is_finite()
        && v.fract() == 0.0
        && ((i64::MIN as f64)..9_223_372_036_854_775_808.0).contains(&v)
    {
        Some(v as i64)
    } else {
        None
    }
}

/// Convert a finite integral `f64` in `[0, 2^64)` to its exact `u64` representation.
#[inline]
pub(crate) fn exact_u64_from_f64(v: f64) -> Option<u64> {
    if v.is_finite() && v.fract() == 0.0 && (0.0..18_446_744_073_709_551_616.0).contains(&v) {
        Some(v as u64)
    } else {
        None
    }
}

fn exact_int64_from_json(
    v: &serde_json::Value,
    dtype: SampleType,
    cf_unsigned: bool,
) -> Option<ExactInt64Nodata> {
    match (dtype, v) {
        (SampleType::Int64, serde_json::Value::Number(n)) => n
            .as_i64()
            .or_else(|| n.as_f64().and_then(exact_i64_from_f64))
            .map(ExactInt64Nodata::I64),
        (SampleType::Uint64, serde_json::Value::Number(n)) => n
            .as_u64()
            .or_else(|| {
                if cf_unsigned {
                    n.as_i64().map(|i| i as u64)
                } else {
                    None
                }
            })
            .or_else(|| {
                n.as_f64().and_then(|f| {
                    let f = if cf_unsigned {
                        crate::reinterpret_unsigned_f64(f, SampleType::Uint64)
                    } else {
                        f
                    };
                    exact_u64_from_f64(f)
                })
            })
            .map(ExactInt64Nodata::U64),
        (SampleType::Int64, serde_json::Value::String(s)) => s
            .trim()
            .parse::<i64>()
            .ok()
            .or_else(|| s.trim().parse::<f64>().ok().and_then(exact_i64_from_f64))
            .map(ExactInt64Nodata::I64),
        (SampleType::Uint64, serde_json::Value::String(s)) => {
            let trimmed = s.trim();
            trimmed
                .parse::<u64>()
                .ok()
                .or_else(|| {
                    if cf_unsigned {
                        trimmed.parse::<i64>().ok().map(|i| i as u64)
                    } else {
                        None
                    }
                })
                .or_else(|| {
                    trimmed.parse::<f64>().ok().and_then(|f| {
                        let f = if cf_unsigned {
                            crate::reinterpret_unsigned_f64(f, SampleType::Uint64)
                        } else {
                            f
                        };
                        exact_u64_from_f64(f)
                    })
                })
                .map(ExactInt64Nodata::U64)
        }
        (SampleType::Int64, serde_json::Value::Bool(b)) => {
            Some(ExactInt64Nodata::I64(i64::from(*b)))
        }
        (SampleType::Uint64, serde_json::Value::Bool(b)) => {
            Some(ExactInt64Nodata::U64(u64::from(*b)))
        }
        _ => None,
    }
}

fn exact_int64_list_from_json(
    v: &serde_json::Value,
    dtype: SampleType,
    cf_unsigned: bool,
) -> Vec<ExactInt64Nodata> {
    match v {
        serde_json::Value::Null => Vec::new(),
        serde_json::Value::Array(arr) => arr
            .iter()
            .filter_map(|elem| exact_int64_from_json(elem, dtype, cf_unsigned))
            .collect(),
        scalar => exact_int64_from_json(scalar, dtype, cf_unsigned)
            .into_iter()
            .collect(),
    }
}

#[derive(Debug, Clone)]
pub(crate) enum ExactInt64NodataList {
    I64(Vec<i64>),
    U64(Vec<u64>),
}

impl ExactInt64NodataList {
    fn push(&mut self, item: ExactInt64Nodata) {
        match (self, item) {
            (Self::I64(list), ExactInt64Nodata::I64(v)) if !list.contains(&v) => list.push(v),
            (Self::U64(list), ExactInt64Nodata::U64(v)) if !list.contains(&v) => list.push(v),
            _ => {}
        }
    }

    fn is_empty(&self) -> bool {
        match self {
            Self::I64(list) => list.is_empty(),
            Self::U64(list) => list.is_empty(),
        }
    }
}

pub(crate) fn resolve_exact_int64_nodata(meta: &ArrayMeta) -> Option<ExactInt64NodataList> {
    let mut out = match meta.dtype {
        SampleType::Int64 => ExactInt64NodataList::I64(Vec::new()),
        SampleType::Uint64 => ExactInt64NodataList::U64(Vec::new()),
        _ => return None,
    };
    let cf_fill = meta
        .attributes
        .get("_FillValue")
        .filter(|v| !v.is_null())
        .and_then(|v| exact_int64_from_json(v, meta.dtype, meta.cf_unsigned));
    if let Some(exact) = cf_fill {
        out.push(exact);
    } else if meta.version == ZarrVersion::V2 {
        // In Zarr v2, `.zarray`'s `fill_value` is where xarray stores CF `_FillValue`.
        // In Zarr v3, `zarr.json`'s `fill_value` is mandatory and only describes unwritten chunks,
        // so it must not be treated as nodata for written samples unless CF `_FillValue` or
        // `missing_value` declares it (#1276).
        //
        // `ArrayMeta::fill_value_typed` preserves exact 64-bit integer storage fill values from
        // the initial metadata parse (including consolidated-only v2 stores) with zero secondary
        // `.zarray` re-reads (#1628).
        let storage_exact = match meta.dtype {
            SampleType::Int64 => meta.storage_fill_i64().map(ExactInt64Nodata::I64),
            SampleType::Uint64 => meta.storage_fill_u64().map(ExactInt64Nodata::U64),
            _ => None,
        };
        if let Some(exact) = storage_exact {
            out.push(exact);
        }
    }
    if let Some(v) = meta.attributes.get("missing_value").filter(|v| !v.is_null()) {
        for exact in exact_int64_list_from_json(v, meta.dtype, meta.cf_unsigned) {
            out.push(exact);
        }
    }
    if out.is_empty() { None } else { Some(out) }
}

/// Decoded 64-bit integer chunk storage preserving exact values beyond `±2^53`.
#[derive(Debug, Clone)]
pub enum ExactInt64BlockData {
    /// Exact signed 64-bit integer chunk samples with optional exact nodata values.
    I64 {
        data: Box<[i64]>,
        nodata: Vec<i64>,
        nodata_override: Option<i64>,
    },
    /// Exact unsigned 64-bit integer chunk samples with optional exact nodata values.
    U64 {
        data: Box<[u64]>,
        nodata: Vec<u64>,
        nodata_override: Option<u64>,
    },
}

impl ExactInt64BlockData {
    /// Number of stored samples in this chunk block.
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::I64 { data, .. } => data.len(),
            Self::U64 { data, .. } => data.len(),
        }
    }

    /// Returns `true` if this chunk block contains zero samples.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// One decoded exact 64-bit integer chunk with valid (edge-truncated) dimensions.
#[derive(Debug, Clone)]
pub struct ExactInt64Block {
    pub data: ExactInt64BlockData,
    pub width: u32,
    pub height: u32,
}

/// Decoded exact `i64`/`u64` chunk blocks for a spatial pixel window, used for lossless
/// unstyled nearest-neighbor `.npy` and `.tif` rendering.
#[derive(Debug)]
pub struct ZarrExactInt64Window {
    pub window: ChunkWindow,
    pub dtype: SampleType,
    pub blocks: Vec<Option<ExactInt64Block>>,
    pub(crate) valid_range: ValidRangeFilter,
}

impl ZarrExactInt64Window {
    /// Construct a [`ZarrExactInt64Window`] with no CF `valid_min`/`valid_max` filter.
    pub fn new(
        window: ChunkWindow,
        dtype: SampleType,
        blocks: Vec<Option<ExactInt64Block>>,
    ) -> Self {
        Self {
            window,
            dtype,
            blocks,
            valid_range: ValidRangeFilter::default(),
        }
    }

    /// Whether 2-D sample coordinate `(u, v)` lies inside the raster's
    /// `[-0.5, ifd_w - 0.5] × [-0.5, ifd_h - 0.5]` sample extent.
    #[inline]
    pub fn contains_sample_f64(&self, u: f64, v: f64) -> bool {
        u.is_finite()
            && u >= -0.5
            && u <= self.window.ifd_w as f64 - 0.5
            && v.is_finite()
            && v >= -0.5
            && v <= self.window.ifd_h as f64 - 0.5
    }

    /// Sample exact `i64` pixel `(col, row)`, returning `None` for out-of-bounds, missing chunk,
    /// or nodata pixels.
    #[inline]
    pub fn sample_i64_checked(&self, col: i32, row: i32) -> Option<i64> {
        if col < 0
            || row < 0
            || col >= self.window.ifd_w as i32
            || row >= self.window.ifd_h as i32
            || self.window.tile_w == 0
            || self.window.tile_h == 0
        {
            return None;
        }
        let col = col as u32;
        let row = row as u32;
        let tx = col / self.window.tile_w;
        let lx = col % self.window.tile_w;
        let ty = row / self.window.tile_h;
        let ly = row % self.window.tile_h;
        let gx = tx.wrapping_sub(self.window.tx0);
        let gy = ty.wrapping_sub(self.window.ty0);
        if gx >= self.window.grid_w || gy >= self.window.grid_h {
            return None;
        }
        let bidx = (gy as usize) * (self.window.grid_w as usize) + (gx as usize);
        let blk = self.blocks.get(bidx)?.as_ref()?;
        if ly >= blk.height || lx >= blk.width {
            return None;
        }
        let pidx = (ly as usize) * (self.window.tile_w as usize) + (lx as usize);
        match &blk.data {
            ExactInt64BlockData::I64 {
                data,
                nodata,
                nodata_override,
            } => {
                let v = *data.get(pidx)?;
                if nodata.contains(&v)
                    || *nodata_override == Some(v)
                    || self.valid_range.rejects_i64(v)
                {
                    None
                } else {
                    Some(v)
                }
            }
            ExactInt64BlockData::U64 { .. } => None,
        }
    }

    /// Sample exact `u64` pixel `(col, row)`, returning `None` for out-of-bounds, missing chunk,
    /// or nodata pixels.
    #[inline]
    pub fn sample_u64_checked(&self, col: i32, row: i32) -> Option<u64> {
        if col < 0
            || row < 0
            || col >= self.window.ifd_w as i32
            || row >= self.window.ifd_h as i32
            || self.window.tile_w == 0
            || self.window.tile_h == 0
        {
            return None;
        }
        let col = col as u32;
        let row = row as u32;
        let tx = col / self.window.tile_w;
        let lx = col % self.window.tile_w;
        let ty = row / self.window.tile_h;
        let ly = row % self.window.tile_h;
        let gx = tx.wrapping_sub(self.window.tx0);
        let gy = ty.wrapping_sub(self.window.ty0);
        if gx >= self.window.grid_w || gy >= self.window.grid_h {
            return None;
        }
        let bidx = (gy as usize) * (self.window.grid_w as usize) + (gx as usize);
        let blk = self.blocks.get(bidx)?.as_ref()?;
        if ly >= blk.height || lx >= blk.width {
            return None;
        }
        let pidx = (ly as usize) * (self.window.tile_w as usize) + (lx as usize);
        match &blk.data {
            ExactInt64BlockData::U64 {
                data,
                nodata,
                nodata_override,
            } => {
                let v = *data.get(pidx)?;
                if nodata.contains(&v)
                    || *nodata_override == Some(v)
                    || self.valid_range.rejects_u64(v)
                {
                    None
                } else {
                    Some(v)
                }
            }
            ExactInt64BlockData::I64 { .. } => None,
        }
    }

    /// Nearest-neighbor sample at floating-point pixel coordinates `(u, v)` for `Int64`.
    #[inline]
    pub fn sample_nearest_i64(&self, u: f64, v: f64) -> Option<i64> {
        if !self.contains_sample_f64(u, v) {
            return None;
        }
        let ix = (u + 0.5).floor() as i32;
        let iy = (v + 0.5).floor() as i32;
        self.sample_i64_checked(ix, iy)
    }

    /// Nearest-neighbor sample at floating-point pixel coordinates `(u, v)` for `Uint64`.
    #[inline]
    pub fn sample_nearest_u64(&self, u: f64, v: f64) -> Option<u64> {
        if !self.contains_sample_f64(u, v) {
            return None;
        }
        let ix = (u + 0.5).floor() as i32;
        let iy = (v + 0.5).floor() as i32;
        self.sample_u64_checked(ix, iy)
    }
}

/// Decoded chunk blocks for a window, ready to borrow into a kernel `BandSource` with zero copies.
#[derive(Debug)]
pub struct ZarrWindowBlocks {
    pub window: ChunkWindow,
    pub blocks: Vec<Option<DecodedBand>>,
    pub scale_offset: Option<(f64, f64)>,
}

impl ZarrWindowBlocks {
    /// Borrow the decoded chunks as a slice of optional [`DecodedBand`] references.
    ///
    /// Pass the returned temporary `Vec<Option<&DecodedBand>>` to a kernel `BandSource`
    /// constructor so it borrows from `self` without extra indirection.
    pub fn block_refs(&self) -> Vec<Option<&DecodedBand>> {
        self.blocks.iter().map(|b| b.as_ref()).collect()
    }

    /// Sample a single pixel `(col, row)` as `f64` (applying `scale_offset` if present),
    /// returning `f64::NAN` for out-of-bounds or missing/nodata pixels.
    pub fn sample_f64_checked(&self, col: u32, row: u32) -> f64 {
        if col >= self.window.ifd_w
            || row >= self.window.ifd_h
            || self.window.tile_w == 0
            || self.window.tile_h == 0
        {
            return f64::NAN;
        }
        let tx = col / self.window.tile_w;
        let lx = col % self.window.tile_w;
        let ty = row / self.window.tile_h;
        let ly = row % self.window.tile_h;
        let gx = tx.wrapping_sub(self.window.tx0);
        let gy = ty.wrapping_sub(self.window.ty0);
        if gx >= self.window.grid_w || gy >= self.window.grid_h {
            return f64::NAN;
        }
        let bidx = (gy as usize) * (self.window.grid_w as usize) + (gx as usize);
        let v = match self.blocks.get(bidx).and_then(|b| b.as_ref()) {
            Some(blk) if ly < blk.height && lx < blk.width => {
                let pidx = (ly as usize) * (self.window.tile_w as usize) + (lx as usize);
                blk.data.get_f64(pidx)
            }
            _ => f64::NAN,
        };
        if let Some((sc, off)) = self.scale_offset
            && !v.is_nan()
        {
            return v * sc + off;
        }
        v
    }

    #[cfg(test)]
    fn as_band_source<'a>(
        &self,
        block_refs: &'a [Option<&'a DecodedBand>],
    ) -> cogzilla_kernel::BandSource<'a> {
        let mut src = cogzilla_kernel::BandSource::new(
            self.window.ifd_w,
            self.window.ifd_h,
            self.window.tile_w,
            self.window.tile_h,
            self.window.tx0,
            self.window.ty0,
            self.window.grid_w,
            self.window.grid_h,
            block_refs,
        );
        if let Some((scale, offset)) = self.scale_offset {
            src = src.with_scale_offset_f64(scale, offset);
        }
        src
    }
}

/// Request parameters for reading a spatial pixel window `[x0..x1, y0..y1]` of a Zarr array.
///
/// Replaces the positional parameter ladders of `read_chunk_window*` with a self-documenting
/// builder-style struct. Construct with [`ChunkWindowRequest::new`], refine with
/// [`with_band`](Self::with_band), [`with_slices`](Self::with_slices),
/// [`with_concurrency`](Self::with_concurrency), [`with_caps`](Self::with_caps), and
/// [`with_nodata_override`](Self::with_nodata_override), and execute
/// via [`ChunkWindowRequest::read_chunk_window`].
#[derive(Debug, Clone)]
pub struct ChunkWindowRequest<'a> {
    pub array_prefix: &'a str,
    pub meta: &'a ArrayMeta,
    pub x0: u32,
    pub y0: u32,
    pub x1: u32,
    pub y1: u32,
    pub dims: Option<&'a ArrangedDims>,
    pub pinned: &'a [(usize, u64)],
    pub band_idx: Option<u64>,
    pub max_concurrency: usize,
    pub caps: ZarrCaps,
    /// Optional request-level nodata override applied at the chunk decode boundary.
    ///
    /// When `Some(nd)`, `nd` is masked **in addition to** the declared CF metadata nodata sentinels
    /// (`_FillValue`, `missing_value`, and Zarr v2 storage `fill_value`) for written samples, as
    /// TiTiler does for Zarr. Unwritten/absent chunks remain masked.
    pub nodata_override: Option<f64>,
}

impl<'a> ChunkWindowRequest<'a> {
    /// Create a request for pixel window `[x0..x1, y0..y1]` with default concurrency and [`ZarrCaps`].
    pub fn new(
        array_prefix: &'a str,
        meta: &'a ArrayMeta,
        x0: u32,
        y0: u32,
        x1: u32,
        y1: u32,
    ) -> Self {
        Self {
            array_prefix,
            meta,
            x0,
            y0,
            x1,
            y1,
            dims: None,
            pinned: &[],
            band_idx: None,
            max_concurrency: DEFAULT_CHUNK_CONCURRENCY,
            caps: ZarrCaps::default(),
            nodata_override: None,
        }
    }

    /// Select a 0-based band index for 2-D/3-D arrays (clears any explicit `dims`/`pinned`).
    pub fn with_band(mut self, band_idx: Option<u64>) -> Self {
        self.dims = None;
        self.pinned = &[];
        self.band_idx = band_idx;
        self
    }

    /// Pin explicit `(axis, index)` slices for any N-D array (`rank >= 2`).
    pub fn with_slices(mut self, dims: &'a ArrangedDims, pinned: &'a [(usize, u64)]) -> Self {
        self.dims = Some(dims);
        self.pinned = pinned;
        self.band_idx = None;
        self
    }

    /// Override maximum concurrent chunk fetches.
    pub fn with_concurrency(mut self, max_concurrency: usize) -> Self {
        self.max_concurrency = max_concurrency;
        self
    }

    /// Override pre-fetch chunk-count and decoded-byte safety caps.
    pub fn with_caps(mut self, caps: ZarrCaps) -> Self {
        self.caps = caps;
        self
    }

    /// Override the array's declared nodata sentinel(s) at the chunk decode boundary.
    ///
    /// When `Some(nd)`, `nd` is masked **in addition to** the metadata nodata sentinels
    /// (`_FillValue`, `missing_value`, and Zarr v2 storage `fill_value`) for physically written
    /// samples. Unwritten/absent chunks remain masked regardless of this override.
    pub fn with_nodata_override(mut self, nodata_override: Option<f64>) -> Self {
        self.nodata_override = nodata_override;
        self
    }

    /// Fetch and decode all covering chunks for this request from `store`.
    pub async fn read_chunk_window(&self, store: &dyn ZarrStore) -> Result<ZarrWindowBlocks, ZarrError> {
        let _ = self.meta.numeric_dtype()?;
        let (owned_dims, owned_pinned);
        let (dims, pinned): (&ArrangedDims, &[(usize, u64)]) = match self.dims {
            Some(d) => (d, self.pinned),
            None => {
                let (d, p) = pin_band_dims(self.meta, self.band_idx)?;
                owned_dims = d;
                owned_pinned = p;
                (&owned_dims, &owned_pinned)
            }
        };
        let window =
            ChunkWindow::from_pixel_window_dims(self.meta, dims, self.x0, self.y0, self.x1, self.y1)?;
        window.check_caps(self.meta, &self.caps)?;
        let scale_offset = self.meta.scale_offset_f64();
        if window.chunk_count() == 0 {
            return Ok(ZarrWindowBlocks {
                window,
                blocks: Vec::new(),
                scale_offset,
            });
        }
        let mut coords = Vec::with_capacity(window.chunk_count());
        for gy in 0..window.grid_h {
            let ty = window.ty0 + gy;
            for gx in 0..window.grid_w {
                coords.push((window.tx0 + gx, ty));
            }
        }
        let blocks = read_chunk_coords_with_slices_and_caps(
            store,
            &ChunkCoordsReadRequest {
                array_prefix: self.array_prefix,
                meta: self.meta,
                grid: ChunkGridDims {
                    ifd_w: window.ifd_w,
                    ifd_h: window.ifd_h,
                    tile_w: window.tile_w,
                    tile_h: window.tile_h,
                },
                coords: &coords,
                max_concurrency: self.max_concurrency,
                caps: &self.caps,
                nodata_override: self.nodata_override,
            },
            dims,
            pinned,
        )
        .await?;
        Ok(ZarrWindowBlocks {
            window,
            blocks,
            scale_offset,
        })
    }

    /// Fetch and decode all covering chunks for an `Int64` or `Uint64` array without converting
    /// samples through `f64`, preserving exact 64-bit integers beyond `±2^53` and exact nodata
    /// comparisons.
    ///
    /// When `nodata_override` (or [`Self::nodata_override`]) is `Some(nd)`, it is masked in
    /// addition to the declared metadata nodata sentinels at the decode boundary (unwritten chunks
    /// remain absent).
    pub async fn read_chunk_window_exact_int64(
        &self,
        store: &dyn ZarrStore,
        nodata_override: Option<f64>,
    ) -> Result<ZarrExactInt64Window, ZarrError> {
        let dtype = self.meta.numeric_dtype()?;
        if !matches!(dtype, SampleType::Int64 | SampleType::Uint64) {
            return Err(ZarrError::InvalidSelection {
                detail: format!(
                    "exact 64-bit integer window read requires int64 or uint64 dtype, got {dtype:?}"
                ),
            });
        }
        let (owned_dims, owned_pinned);
        let (dims, pinned): (&ArrangedDims, &[(usize, u64)]) = match self.dims {
            Some(d) => (d, self.pinned),
            None => {
                let (d, p) = pin_band_dims(self.meta, self.band_idx)?;
                owned_dims = d;
                owned_pinned = p;
                (&owned_dims, &owned_pinned)
            }
        };
        let window =
            ChunkWindow::from_pixel_window_dims(self.meta, dims, self.x0, self.y0, self.x1, self.y1)?;
        window.check_caps(self.meta, &self.caps)?;
        let valid_range = ValidRangeFilter::from_meta(self.meta);
        if window.chunk_count() == 0 {
            return Ok(ZarrExactInt64Window {
                window,
                dtype,
                blocks: Vec::new(),
                valid_range,
            });
        }
        let mut coords = Vec::with_capacity(window.chunk_count());
        for gy in 0..window.grid_h {
            let ty = window.ty0 + gy;
            for gx in 0..window.grid_w {
                coords.push((window.tx0 + gx, ty));
            }
        }
        let effective_override = nodata_override.or(self.nodata_override);
        // The override is masked in addition to the declared sentinels (see
        // `nodata_values_with_override`).
        let exact_nodata = resolve_exact_int64_nodata(self.meta);
        let tile_w = window.tile_w;
        let mut cached_fill_probe: Option<Option<ExactInt64Block>> = None;
        let blocks = read_chunk_coords_with_slices_and_caps_map(
            store,
            &ChunkCoordsReadRequest {
                array_prefix: self.array_prefix,
                meta: self.meta,
                grid: ChunkGridDims {
                    ifd_w: window.ifd_w,
                    ifd_h: window.ifd_h,
                    tile_w: window.tile_w,
                    tile_h: window.tile_h,
                },
                coords: &coords,
                max_concurrency: self.max_concurrency,
                caps: &self.caps,
                nodata_override: effective_override,
            },
            dims,
            pinned,
            |valid_w, valid_h| {
                let probe = cached_fill_probe.get_or_insert_with(|| {
                    if self.meta.version != ZarrVersion::V3 {
                        return None;
                    }
                    let (buf, len) = encode_storage_fill_sample_bytes(self.meta, dtype)?;
                    let p = bytes_to_exact_int64_block(
                        &buf[..len],
                        dtype,
                        ChunkBlockDims {
                            tile_w: 1,
                            tile_h: 1,
                            valid_w: 1,
                            valid_h: 1,
                        },
                        exact_nodata.as_ref(),
                        effective_override,
                    );
                    let valid = match &p.data {
                        ExactInt64BlockData::I64 {
                            data,
                            nodata,
                            nodata_override,
                        } => {
                            let v = data[0];
                            !nodata.contains(&v)
                                && *nodata_override != Some(v)
                                && !valid_range.rejects_i64(v)
                        }
                        ExactInt64BlockData::U64 {
                            data,
                            nodata,
                            nodata_override,
                        } => {
                            let v = data[0];
                            !nodata.contains(&v)
                                && *nodata_override != Some(v)
                                && !valid_range.rejects_u64(v)
                        }
                    };
                    valid.then_some(p)
                });
                let probe = probe.as_ref()?;
                let required = required_strided_block_len(tile_w, valid_w, valid_h);
                Some(repeat_constant_exact_int64_block(probe, required, valid_w, valid_h))
            },
            |plane_bytes, valid_w, valid_h| {
                bytes_to_exact_int64_block(
                    plane_bytes,
                    dtype,
                    ChunkBlockDims {
                        tile_w: window.tile_w,
                        tile_h: window.tile_h,
                        valid_w,
                        valid_h,
                    },
                    exact_nodata.as_ref(),
                    effective_override,
                )
            },
        )
        .await?;
        Ok(ZarrExactInt64Window {
            window,
            dtype,
            blocks,
            valid_range,
        })
    }
}

/// Read all covering chunks for pixel window `[x0..x1, y0..y1]` of a 2-D array.
pub async fn read_chunk_window(
    store: &dyn ZarrStore,
    array_prefix: &str,
    meta: &ArrayMeta,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
) -> Result<ZarrWindowBlocks, ZarrError> {
    ChunkWindowRequest::new(array_prefix, meta, x0, y0, x1, y1)
        .read_chunk_window(store)
        .await
}

fn pin_band_dims(
    meta: &ArrayMeta,
    band_idx: Option<u64>,
) -> Result<(ArrangedDims, Vec<(usize, u64)>), ZarrError> {
    let dims = arrange_dims(meta)?;
    let pinned: Vec<(usize, u64)> = match meta.rank() {
        2 => {
            if let Some(b) = band_idx
                && b != 0
            {
                return Err(ZarrError::InvalidSelection {
                    detail: format!("band index {b} invalid for 2D array"),
                });
            }
            Vec::new()
        }
        3 => {
            let ax = dims.extra_axis().ok_or_else(|| ZarrError::InvalidSelection {
                detail: "3D array has no non-spatial axis".into(),
            })?;
            vec![(ax, band_idx.unwrap_or(0))]
        }
        r => {
            return Err(ZarrError::InvalidSelection {
                detail: format!(
                    "{r}D array requires explicit 'sel' pinning for all non-spatial dimensions"
                ),
            });
        }
    };
    Ok((dims, pinned))
}

/// Decoded strided chunk sample across an array (at most `max_chunks`, e.g. 16), used for
/// overview/multiscale-free percentile estimation (#730).
#[derive(Debug)]
pub struct ZarrSampledBlocks {
    pub tile_w: u32,
    pub blocks: Vec<Option<DecodedBand>>,
    pub scale_offset: Option<(f64, f64)>,
}

/// Sample at most `max_chunks` (clamped to `1..=64`) evenly strided chunks across the entire
/// 2-D spatial extent of a Zarr array, honoring `ZarrCaps` before fetching.
pub async fn read_strided_chunk_sample_for_band_with_caps(
    store: &dyn ZarrStore,
    array_prefix: &str,
    meta: &ArrayMeta,
    band_idx: Option<u64>,
    max_chunks: usize,
    max_concurrency: usize,
    caps: &ZarrCaps,
) -> Result<ZarrSampledBlocks, ZarrError> {
    let probe = ChunkWindow::from_pixel_window(meta, 0, 0, 1, 1)?;
    let chunks_across = probe.ifd_w.div_ceil(probe.tile_w);
    let chunks_down = probe.ifd_h.div_ceil(probe.tile_h);
    let cap = max_chunks.clamp(1, 64);
    let total = (chunks_across as usize).saturating_mul(chunks_down as usize);
    let mut coords = Vec::with_capacity(total.min(cap));
    if total <= cap {
        for ty in 0..chunks_down {
            for tx in 0..chunks_across {
                coords.push((tx, ty));
            }
        }
    } else {
        let pick_axis = |len: u32, count: usize| -> Vec<u32> {
            if count <= 1 {
                return vec![len / 2];
            }
            let max_idx = (len - 1) as usize;
            (0..count).map(|i| ((i * max_idx) / (count - 1)) as u32).collect()
        };
        let ratio = (chunks_across as f64) / (chunks_down as f64);
        let mut ny = ((cap as f64 / ratio).sqrt().round() as usize)
            .clamp(1, (chunks_down as usize).min(cap));
        let nx = (cap / ny).clamp(1, chunks_across as usize);
        if nx * ny < cap && (ny as u32) < chunks_down {
            ny = (cap / nx).clamp(1, chunks_down as usize);
        }
        let xs = pick_axis(chunks_across, nx);
        let ys = pick_axis(chunks_down, ny);
        for &ty in &ys {
            for &tx in &xs {
                coords.push((tx, ty));
            }
        }
    }
    let blocks = if coords.is_empty() {
        Vec::new()
    } else {
        read_chunk_coords_for_band_with_caps(
            store,
            &ChunkCoordsReadRequest {
                array_prefix,
                meta,
                grid: ChunkGridDims {
                    ifd_w: probe.ifd_w,
                    ifd_h: probe.ifd_h,
                    tile_w: probe.tile_w,
                    tile_h: probe.tile_h,
                },
                coords: &coords,
                max_concurrency,
                caps,
                nodata_override: None,
            },
            band_idx,
        )
        .await?
    };
    Ok(ZarrSampledBlocks {
        tile_w: probe.tile_w,
        blocks,
        scale_offset: meta.scale_offset_f64(),
    })
}

/// Decoded sparse chunks for a Zarr 2-D/3-D band keyed by `(tx, ty)` chunk indices.
#[derive(Debug)]
pub struct ZarrSparseChunks {
    pub ifd_w: u32,
    pub ifd_h: u32,
    pub tile_w: u32,
    pub tile_h: u32,
    pub scale_offset: Option<(f64, f64)>,
    pub chunks: HashMap<(u32, u32), Option<DecodedBand>>,
}

/// Request parameters for reading an explicit list of `(tx, ty)` chunks for a 2-D/3-D Zarr array.
///
/// Construct with [`SparseChunksRequest::new`], refine with [`with_band`](Self::with_band),
/// [`with_concurrency`](Self::with_concurrency), [`with_caps`](Self::with_caps), and
/// [`with_nodata_override`](Self::with_nodata_override), and execute via
/// [`read_sparse_chunks`](Self::read_sparse_chunks).
#[derive(Debug, Clone)]
pub struct SparseChunksRequest<'a> {
    pub array_prefix: &'a str,
    pub meta: &'a ArrayMeta,
    pub chunks: &'a [(u32, u32)],
    pub band_idx: Option<u64>,
    pub max_concurrency: usize,
    pub caps: ZarrCaps,
    /// Optional request-level nodata override applied at the chunk decode boundary.
    ///
    /// When `Some(nd)`, `nd` is masked **in addition to** the declared CF metadata nodata sentinels
    /// (`_FillValue`, `missing_value`, and Zarr v2 storage `fill_value`) for written samples, as
    /// TiTiler does for Zarr. Unwritten/absent chunks remain masked.
    pub nodata_override: Option<f64>,
}

impl<'a> SparseChunksRequest<'a> {
    /// Create a sparse chunk request with default concurrency, default [`ZarrCaps`], and no nodata override.
    pub fn new(array_prefix: &'a str, meta: &'a ArrayMeta, chunks: &'a [(u32, u32)]) -> Self {
        Self {
            array_prefix,
            meta,
            chunks,
            band_idx: None,
            max_concurrency: DEFAULT_CHUNK_CONCURRENCY,
            caps: ZarrCaps::default(),
            nodata_override: None,
        }
    }

    /// Select a 0-based band index for 2-D/3-D arrays.
    pub fn with_band(mut self, band_idx: Option<u64>) -> Self {
        self.band_idx = band_idx;
        self
    }

    /// Override maximum concurrent chunk fetches.
    pub fn with_concurrency(mut self, max_concurrency: usize) -> Self {
        self.max_concurrency = max_concurrency;
        self
    }

    /// Override pre-fetch chunk-count and decoded-byte safety caps.
    pub fn with_caps(mut self, caps: ZarrCaps) -> Self {
        self.caps = caps;
        self
    }

    /// Override the array's declared nodata sentinel(s) at the chunk decode boundary.
    pub fn with_nodata_override(mut self, nodata_override: Option<f64>) -> Self {
        self.nodata_override = nodata_override;
        self
    }

    /// Fetch and decode the requested sparse chunks from `store`.
    pub async fn read_sparse_chunks(
        &self,
        store: &dyn ZarrStore,
    ) -> Result<ZarrSparseChunks, ZarrError> {
        let probe = ChunkWindow::from_pixel_window(self.meta, 0, 0, 1, 1)?;
        let scale_offset = self.meta.scale_offset_f64();
        if self.chunks.is_empty() {
            return Ok(ZarrSparseChunks {
                ifd_w: probe.ifd_w,
                ifd_h: probe.ifd_h,
                tile_w: probe.tile_w,
                tile_h: probe.tile_h,
                scale_offset,
                chunks: HashMap::new(),
            });
        }
        let blocks = read_chunk_coords_for_band_with_caps(
            store,
            &ChunkCoordsReadRequest {
                array_prefix: self.array_prefix,
                meta: self.meta,
                grid: ChunkGridDims {
                    ifd_w: probe.ifd_w,
                    ifd_h: probe.ifd_h,
                    tile_w: probe.tile_w,
                    tile_h: probe.tile_h,
                },
                coords: self.chunks,
                max_concurrency: self.max_concurrency,
                caps: &self.caps,
                nodata_override: self.nodata_override,
            },
            self.band_idx,
        )
        .await?;
        let map = self.chunks.iter().copied().zip(blocks).collect();
        Ok(ZarrSparseChunks {
            ifd_w: probe.ifd_w,
            ifd_h: probe.ifd_h,
            tile_w: probe.tile_w,
            tile_h: probe.tile_h,
            scale_offset,
            chunks: map,
        })
    }
}

/// Read an explicit list of `(tx, ty)` chunks for a 2-D/3-D Zarr array, enforcing pre-fetch
/// chunk and decoded-byte safety caps without materializing the covering bounding box rectangle.
pub async fn read_sparse_chunks_for_band_with_caps(
    store: &dyn ZarrStore,
    array_prefix: &str,
    meta: &ArrayMeta,
    band_idx: Option<u64>,
    chunks: &[(u32, u32)],
    max_concurrency: usize,
    caps: &ZarrCaps,
) -> Result<ZarrSparseChunks, ZarrError> {
    SparseChunksRequest::new(array_prefix, meta, chunks)
        .with_band(band_idx)
        .with_concurrency(max_concurrency)
        .with_caps(*caps)
        .read_sparse_chunks(store)
        .await
}

#[derive(Clone, Copy)]
struct ChunkGridDims {
    ifd_w: u32,
    ifd_h: u32,
    tile_w: u32,
    tile_h: u32,
}

#[derive(Clone, Copy)]
struct ChunkCoordsReadRequest<'a> {
    array_prefix: &'a str,
    meta: &'a ArrayMeta,
    grid: ChunkGridDims,
    coords: &'a [(u32, u32)],
    max_concurrency: usize,
    caps: &'a ZarrCaps,
    nodata_override: Option<f64>,
}

async fn read_chunk_coords_for_band_with_caps(
    store: &dyn ZarrStore,
    req: &ChunkCoordsReadRequest<'_>,
    band_idx: Option<u64>,
) -> Result<Vec<Option<DecodedBand>>, ZarrError> {
    let (dims, pinned) = pin_band_dims(req.meta, band_idx)?;
    read_chunk_coords_with_slices_and_caps(store, req, &dims, &pinned).await
}

/// The array's declared nodata sentinels plus a request override, if any (masked together).
fn nodata_values_with_override(meta: &ArrayMeta, nodata_override: Option<f64>) -> Vec<f64> {
    let mut values = meta.nodata_values();
    if let Some(nd) = nodata_override {
        crate::push_unique_f64(&mut values, nd);
    }
    values
}

async fn read_chunk_coords_with_slices_and_caps(
    store: &dyn ZarrStore,
    req: &ChunkCoordsReadRequest<'_>,
    dims: &ArrangedDims,
    pinned: &[(usize, u64)],
) -> Result<Vec<Option<DecodedBand>>, ZarrError> {
    let dtype = req.meta.numeric_dtype()?;
    // One nodata override policy at the decode boundary for every route (#1250): a request's
    // `nodata_override` is masked in addition to the array's declared sentinels (`_FillValue`,
    // `missing_value`, v2 storage `fill_value`), as TiTiler does for Zarr (xarray decodes the CF
    // sentinels, then rio-tiler adds the override). Replacing them would hand back a CF fill
    // value as data. Absent/unwritten chunks remain `None`.
    let nodata_values = nodata_values_with_override(req.meta, req.nodata_override);
    let valid_range = ValidRangeFilter::from_meta(req.meta);
    let mut exact_int64_nodata = resolve_exact_int64_nodata(req.meta);
    if let Some(nd) = req.nodata_override {
        match dtype {
            SampleType::Int64 => {
                if let Some(v) = exact_i64_from_f64(nd) {
                    exact_int64_nodata
                        .get_or_insert_with(|| ExactInt64NodataList::I64(Vec::new()))
                        .push(ExactInt64Nodata::I64(v));
                }
            }
            SampleType::Uint64 => {
                if let Some(v) = exact_u64_from_f64(nd) {
                    exact_int64_nodata
                        .get_or_insert_with(|| ExactInt64NodataList::U64(Vec::new()))
                        .push(ExactInt64Nodata::U64(v));
                }
            }
            _ => {}
        }
    }
    let tile_w = req.grid.tile_w;
    let tile_h = req.grid.tile_h;
    let complex_nodata = if dtype.is_complex() {
        req.meta.complex_nodata_values()
    } else {
        Vec::new()
    };
    // In Zarr v3, `zarr.json`'s storage `fill_value` supplies valid samples for unwritten chunks
    // (and missing inner chunks in a shard) unless masked by CF `_FillValue`/`missing_value`,
    // `valid_range`, `nodata_override`, or `NaN` (#1878). Probe a 1x1 sample lazily (only when an
    // absent chunk is actually encountered) and repeat the single decoded sample to the minimum
    // strided buffer length `(valid_h - 1) * tile_w + valid_w` (avoiding padded `tile_w * tile_h`
    // allocations on partial/edge chunks).
    let mut cached_fill_probe: Option<Option<DecodedBand>> = None;
    read_chunk_coords_with_slices_and_caps_map(
        store,
        req,
        dims,
        pinned,
        |valid_w, valid_h| {
            let probe = cached_fill_probe.get_or_insert_with(|| {
                if req.meta.version != ZarrVersion::V3 {
                    return None;
                }
                let (buf, len) = encode_storage_fill_sample_bytes(req.meta, dtype)?;
                let p = bytes_to_decoded_band_with_exact_nodata(
                    &buf[..len],
                    dtype,
                    ChunkBlockDims {
                        tile_w: 1,
                        tile_h: 1,
                        valid_w: 1,
                        valid_h: 1,
                    },
                    &nodata_values,
                    exact_int64_nodata.as_ref(),
                    &complex_nodata,
                    valid_range,
                );
                (!p.stats.all_nodata).then_some(p)
            });
            let probe = probe.as_ref()?;
            let required = required_strided_block_len(tile_w, valid_w, valid_h);
            Some(repeat_constant_decoded_band(probe, required, valid_w, valid_h))
        },
        |plane_bytes, valid_w, valid_h| {
            bytes_to_decoded_band_with_exact_nodata(
                plane_bytes,
                dtype,
                ChunkBlockDims {
                    tile_w,
                    tile_h,
                    valid_w,
                    valid_h,
                },
                &nodata_values,
                exact_int64_nodata.as_ref(),
                &complex_nodata,
                valid_range,
            )
        },
    )
    .await
}

/// Pack decoded sharded inner-chunk bytes with an opaque revision-validator trailer for storage
/// in the `Arc<Vec<u8>>` decoded-chunk cache under the `#sharded/...` key namespace.
///
/// Wire layout (treated as opaque bytes by [`ZarrStore::put_decoded_chunk_at`]):
/// - `validator = Some(v)` with `v.len() < u32::MAX`:
///   `[decoded_payload (expected_payload_len bytes)][v.as_bytes() (vlen bytes)][vlen: u32 LE]`
/// - `validator = None` (or `v.len() >= u32::MAX`):
///   `[decoded_payload (expected_payload_len bytes)][u32::MAX: u32 LE]`
fn pack_sharded_decoded_chunk(mut decoded: Vec<u8>, validator: Option<&str>) -> Arc<Vec<u8>> {
    match validator {
        Some(v) if u32::try_from(v.len()).is_ok_and(|n| n < u32::MAX) => {
            let vlen = v.len() as u32;
            decoded.reserve(v.len() + 4);
            decoded.extend_from_slice(v.as_bytes());
            decoded.extend_from_slice(&vlen.to_le_bytes());
        }
        _ => {
            decoded.extend_from_slice(&u32::MAX.to_le_bytes());
        }
    }
    Arc::new(decoded)
}

/// Unpack a cached `#sharded/...` entry produced by [`pack_sharded_decoded_chunk`].
///
/// Returns `None` (treating the entry as a cache miss) if the buffer is truncated, the trailing
/// length tag disagrees with `expected_payload_len`, or the validator bytes are not valid UTF-8.
fn unpack_sharded_decoded_chunk(
    raw: &[u8],
    expected_payload_len: usize,
) -> Option<(&[u8], Option<&str>)> {
    if raw.len() < expected_payload_len.checked_add(4)? {
        return None;
    }
    let len_offset = raw.len() - 4;
    let tag = u32::from_le_bytes(raw[len_offset..].try_into().ok()?);
    if tag == u32::MAX {
        if len_offset != expected_payload_len {
            return None;
        }
        return Some((&raw[..expected_payload_len], None));
    }
    let vlen = usize::try_from(tag).ok()?;
    if expected_payload_len.checked_add(vlen)? != len_offset {
        return None;
    }
    let val = std::str::from_utf8(&raw[expected_payload_len..len_offset]).ok()?;
    Some((&raw[..expected_payload_len], Some(val)))
}

fn shard_key_for_inner(
    prefix: &str,
    meta: &ArrayMeta,
    scfg: &ShardingConfig,
    chunk_coords: &[u64],
) -> String {
    let shard_idx: Vec<u64> = chunk_coords
        .iter()
        .zip(&scfg.chunks_per_shard)
        .map(|(&c, &cps)| c / cps)
        .collect();
    let rel_shard_key = meta.chunk_key(&shard_idx);
    if prefix.is_empty() {
        rel_shard_key
    } else {
        format!("{prefix}/{rel_shard_key}")
    }
}

/// Encode `meta`'s storage `fill_value` into native-endian bytes for a single sample of `dtype`.
fn encode_storage_fill_sample_bytes(
    meta: &ArrayMeta,
    dtype: SampleType,
) -> Option<([u8; 16], usize)> {
    if !meta.has_fill_value() {
        return None;
    }
    let fv = meta
        .fill_value_typed
        .map(crate::StorageFillValue::as_f64)
        .or(meta.fill_value)?;
    let mut buf = [0u8; 16];
    let len = match dtype {
        SampleType::Bool => {
            buf[0] = u8::from(fv != 0.0 && !fv.is_nan());
            1
        }
        SampleType::Uint8 | SampleType::Uint1 | SampleType::Uint4 => {
            buf[0] = fv as u8;
            1
        }
        SampleType::Int8 => {
            buf[0] = (fv as i8) as u8;
            1
        }
        SampleType::Uint16 | SampleType::Uint12 => {
            buf[..2].copy_from_slice(&(fv as u16).to_ne_bytes());
            2
        }
        SampleType::Int16 => {
            buf[..2].copy_from_slice(&(fv as i16).to_ne_bytes());
            2
        }
        SampleType::Uint32 => {
            buf[..4].copy_from_slice(&(fv as u32).to_ne_bytes());
            4
        }
        SampleType::Int32 => {
            buf[..4].copy_from_slice(&(fv as i32).to_ne_bytes());
            4
        }
        SampleType::Uint64 => {
            let v = meta.storage_fill_u64().unwrap_or(fv as u64);
            buf[..8].copy_from_slice(&v.to_ne_bytes());
            8
        }
        SampleType::Int64 => {
            let v = meta.storage_fill_i64().unwrap_or(fv as i64);
            buf[..8].copy_from_slice(&v.to_ne_bytes());
            8
        }
        SampleType::Float16 => {
            buf[..2].copy_from_slice(&half::f16::from_f64(fv).to_bits().to_ne_bytes());
            2
        }
        SampleType::Float32 => {
            buf[..4].copy_from_slice(&(fv as f32).to_ne_bytes());
            4
        }
        SampleType::Float64 => {
            buf[..8].copy_from_slice(&fv.to_ne_bytes());
            8
        }
        SampleType::CInt16 => {
            let (re, im) = meta.storage_fill_complex().unwrap_or((fv, 0.0));
            buf[..2].copy_from_slice(&(re as i16).to_ne_bytes());
            buf[2..4].copy_from_slice(&(im as i16).to_ne_bytes());
            4
        }
        SampleType::CInt32 => {
            let (re, im) = meta.storage_fill_complex().unwrap_or((fv, 0.0));
            buf[..4].copy_from_slice(&(re as i32).to_ne_bytes());
            buf[4..8].copy_from_slice(&(im as i32).to_ne_bytes());
            8
        }
        SampleType::CFloat32 => {
            let (re, im) = meta.storage_fill_complex().unwrap_or((fv, 0.0));
            buf[..4].copy_from_slice(&(re as f32).to_ne_bytes());
            buf[4..8].copy_from_slice(&(im as f32).to_ne_bytes());
            8
        }
        SampleType::CFloat64 => {
            let (re, im) = meta.storage_fill_complex().unwrap_or((fv, 0.0));
            buf[..8].copy_from_slice(&re.to_ne_bytes());
            buf[8..16].copy_from_slice(&im.to_ne_bytes());
            16
        }
    };
    Some((buf, len))
}

/// Build a native-endian byte buffer repeating `sample` `count` times.
fn fill_repeated_bytes(sample: &[u8], count: usize) -> Vec<u8> {
    if sample.len() == 1 {
        return vec![sample[0]; count];
    }
    let total = sample.len().saturating_mul(count);
    let mut out = Vec::with_capacity(total);
    for _ in 0..count {
        out.extend_from_slice(sample);
    }
    out
}

/// Minimum backing element count required for a row-strided `(valid_w, valid_h)` block with
/// row stride `tile_w` (matching `BandSource::try_new`'s `(valid_h - 1) * tile_w + valid_w` bound).
#[inline]
fn required_strided_block_len(tile_w: u32, valid_w: u32, valid_h: u32) -> usize {
    if valid_w == 0 || valid_h == 0 {
        0
    } else {
        (valid_h as usize - 1)
            .saturating_mul(tile_w as usize)
            .saturating_add(valid_w as usize)
    }
}

/// Construct a constant-filled [`DecodedBand`] of length `len` and valid extent
/// `(valid_w, valid_h)` by repeating the single valid sample from a 1×1 `probe`.
fn repeat_constant_decoded_band(
    probe: &DecodedBand,
    len: usize,
    valid_w: u32,
    valid_h: u32,
) -> DecodedBand {
    let data = match &probe.data {
        BandData::F32(s) => {
            let mut slab = AlignedF32Slab::new_uninit(len);
            if len > 0 {
                slab.as_mut_slice().fill(s.as_slice()[0]);
            }
            BandData::F32(slab)
        }
        BandData::U16 { data, nodata } => BandData::U16 {
            data: if len > 0 {
                vec![data[0]; len].into_boxed_slice()
            } else {
                Box::new([])
            },
            nodata: *nodata,
        },
        BandData::U8 { data, nodata } => BandData::U8 {
            data: if len > 0 {
                vec![data[0]; len].into_boxed_slice()
            } else {
                Box::new([])
            },
            nodata: *nodata,
        },
        BandData::F64(data) => BandData::F64(if len > 0 {
            vec![data[0]; len].into_boxed_slice()
        } else {
            Box::new([])
        }),
        BandData::ComplexF32 { re, im } => {
            let mut re_slab = AlignedF32Slab::new_uninit(len);
            let mut im_slab = AlignedF32Slab::new_uninit(len);
            if len > 0 {
                re_slab.as_mut_slice().fill(re.as_slice()[0]);
                im_slab.as_mut_slice().fill(im.as_slice()[0]);
            }
            BandData::ComplexF32 {
                re: re_slab,
                im: im_slab,
            }
        }
        BandData::ComplexF64 { re, im } => BandData::ComplexF64 {
            re: if len > 0 {
                vec![re[0]; len].into_boxed_slice()
            } else {
                Box::new([])
            },
            im: if len > 0 {
                vec![im[0]; len].into_boxed_slice()
            } else {
                Box::new([])
            },
        },
        BandData::I64 {
            data,
            nodata,
            valid,
        } => BandData::I64 {
            data: if len > 0 {
                vec![data[0]; len].into_boxed_slice()
            } else {
                Box::new([])
            },
            nodata: *nodata,
            valid: valid.as_ref().map(|v| {
                if len > 0 {
                    vec![v[0]; len].into_boxed_slice()
                } else {
                    Box::new([])
                }
            }),
        },
        BandData::U64 {
            data,
            nodata,
            valid,
        } => BandData::U64 {
            data: if len > 0 {
                vec![data[0]; len].into_boxed_slice()
            } else {
                Box::new([])
            },
            nodata: *nodata,
            valid: valid.as_ref().map(|v| {
                if len > 0 {
                    vec![v[0]; len].into_boxed_slice()
                } else {
                    Box::new([])
                }
            }),
        },
        BandData::RgbU8Channel { .. } => {
            unreachable!("Zarr chunk decoder never produces RgbU8Channel")
        }
    };
    let stats = if len == 0 {
        BlockStats::ALL_NODATA
    } else {
        probe.stats
    };
    DecodedBand {
        data,
        width: valid_w,
        height: valid_h,
        stats,
    }
}

/// Construct a constant-filled [`ExactInt64Block`] of length `len` and valid extent
/// `(valid_w, valid_h)` by repeating the single valid sample from a 1×1 `probe`.
fn repeat_constant_exact_int64_block(
    probe: &ExactInt64Block,
    len: usize,
    valid_w: u32,
    valid_h: u32,
) -> ExactInt64Block {
    let data = match &probe.data {
        ExactInt64BlockData::I64 {
            data,
            nodata,
            nodata_override,
        } => ExactInt64BlockData::I64 {
            data: if len > 0 {
                vec![data[0]; len].into_boxed_slice()
            } else {
                Box::new([])
            },
            nodata: nodata.clone(),
            nodata_override: *nodata_override,
        },
        ExactInt64BlockData::U64 {
            data,
            nodata,
            nodata_override,
        } => ExactInt64BlockData::U64 {
            data: if len > 0 {
                vec![data[0]; len].into_boxed_slice()
            } else {
                Box::new([])
            },
            nodata: nodata.clone(),
            nodata_override: *nodata_override,
        },
    };
    ExactInt64Block {
        data,
        width: valid_w,
        height: valid_h,
    }
}

async fn read_chunk_coords_with_slices_and_caps_map<T, F, U>(
    store: &dyn ZarrStore,
    req: &ChunkCoordsReadRequest<'_>,
    dims: &ArrangedDims,
    pinned: &[(usize, u64)],
    mut fill_unwritten: U,
    decode_plane: F,
) -> Result<Vec<Option<T>>, ZarrError>
where
    T: Send,
    F: Fn(&[u8], u32, u32) -> T + Send + Sync,
    U: FnMut(u32, u32) -> Option<T>,
{
    let ChunkCoordsReadRequest {
        array_prefix,
        meta,
        grid:
            ChunkGridDims {
                ifd_w,
                ifd_h,
                tile_w,
                tile_h,
            },
        coords,
        max_concurrency,
        caps,
        nodata_override: _,
    } = *req;
    let dtype = meta.numeric_dtype()?;
    let count = coords.len();
    if count > caps.max_chunks_per_request {
        return Err(ZarrError::CapExceeded {
            kind: "covering chunk count",
            computed: count,
            cap: caps.max_chunks_per_request,
        });
    }
    let sharding = ShardingConfig::from_meta(meta)?.map(Arc::new);
    let effective_chunk_shape: &[u64] = sharding
        .as_ref()
        .map(|s| s.inner_chunk_shape.as_slice())
        .unwrap_or(&meta.chunk_shape);
    let chunk_elems = effective_chunk_shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(usize::try_from(d).ok()?))
        .unwrap_or(usize::MAX);
    let max_bps = max_decoded_bytes_per_sample(meta)?;
    let chunk_bytes = chunk_elems.saturating_mul(max_bps);
    let window_bytes = count.saturating_mul(chunk_bytes);
    if window_bytes > caps.max_decoded_window_bytes {
        return Err(ZarrError::CapExceeded {
            kind: "decoded window bytes",
            computed: window_bytes,
            cap: caps.max_decoded_window_bytes,
        });
    }

    let rank = meta.rank();
    let mut pinned_by_axis: Vec<Option<u64>> = vec![None; rank];
    for &(ax, idx) in pinned {
        if ax >= rank || ax == dims.y_axis || ax == dims.x_axis {
            return Err(ZarrError::InvalidSelection {
                detail: format!("invalid non-spatial slice axis {ax} for rank-{rank} array"),
            });
        }
        if pinned_by_axis[ax].is_some() {
            return Err(ZarrError::InvalidSelection {
                detail: format!("duplicate slice index for axis {ax}"),
            });
        }
        let depth = meta.shape[ax];
        if idx >= depth {
            let dim_label = meta
                .dimension_names
                .as_ref()
                .and_then(|n| n.get(ax))
                .and_then(|o| o.as_deref())
                .unwrap_or("dim");
            return Err(ZarrError::InvalidSelection {
                detail: format!("index {idx} out of range for dimension {dim_label:?} (size {depth})"),
            });
        }
        pinned_by_axis[ax] = Some(idx);
    }

    let mut base_chunk_coords = vec![0u64; rank];
    let mut local_non_spatial: Vec<(usize, usize)> = Vec::with_capacity(dims.non_spatial.len());
    for ns in &dims.non_spatial {
        let ax = ns.axis;
        let idx = match pinned_by_axis[ax] {
            Some(v) => v,
            None if ns.len == 1 => 0,
            None => {
                return Err(ZarrError::InvalidSelection {
                    detail: format!(
                        "missing 'sel' pinning for non-spatial dimension {:?} (axis {ax}, size {})",
                        ns.name.as_deref().unwrap_or("unnamed"),
                        ns.len
                    ),
                });
            }
        };
        let cd = effective_chunk_shape[ax];
        if cd == 0 {
            return Err(ZarrError::InvalidSelection {
                detail: format!("array has chunk size 0 on axis {ax}"),
            });
        }
        base_chunk_coords[ax] = idx / cd;
        local_non_spatial.push((ax, (idx % cd) as usize));
    }

    let has_fill = meta.has_fill_value();
    let prefix = array_prefix.trim_matches('/');
    let concurrency = max_concurrency.max(1);
    let index_cache = Arc::new(ShardIndexCache::new());

    let jobs: Vec<(usize, u32, u32)> = coords
        .iter()
        .enumerate()
        .map(|(slot, &(tx, ty))| (slot, tx, ty))
        .collect();

    let mut blocks: Vec<Option<T>> = (0..count).map(|_| None).collect();
    let decoded_chunk_bytes = chunk_elems.saturating_mul(dtype.bytes_per_sample());
    // Default max decoded-cache entry size (16 MiB); chunks exceeding this or on stores without
    // a decoded-chunk cache use N-D slice pushdown directly without materializing the full volume.
    const MAX_CACHED_DECODED_CHUNK_BYTES: usize = 16 * 1024 * 1024;

    if let Some(ref scfg) = sharding {
        struct ShardedJob {
            slot: usize,
            tx: u32,
            ty: u32,
            cache_key: String,
            chunk_coords: Vec<u64>,
            shard_key: String,
        }
        struct WarmShardedHit {
            job: ShardedJob,
            validator: Option<String>,
        }

        let cache_decoded = store.has_decoded_chunk_cache();
        let cache_gen = store.decoded_chunk_generation();
        let mut misses: Vec<ShardedJob> = Vec::with_capacity(jobs.len());
        let mut warm_by_shard: HashMap<String, Vec<WarmShardedHit>> = HashMap::new();
        for (slot, tx, ty) in jobs {
            let mut chunk_coords = base_chunk_coords.clone();
            chunk_coords[dims.y_axis] = ty as u64;
            chunk_coords[dims.x_axis] = tx as u64;
            let shard_key = shard_key_for_inner(prefix, meta, scfg, &chunk_coords);
            if cache_decoded {
                let rel_key = meta.chunk_key(&chunk_coords);
                let cache_key = if prefix.is_empty() {
                    format!("#sharded/{rel_key}")
                } else {
                    format!("{prefix}/#sharded/{rel_key}")
                };
                if let Some(decoded_bytes) = store.get_decoded_chunk_at(&cache_key, cache_gen)
                    && let Some((payload, cached_validator)) =
                        unpack_sharded_decoded_chunk(&decoded_bytes, decoded_chunk_bytes)
                {
                    let plane_bytes = extract_2d_plane_nd(
                        effective_chunk_shape,
                        dtype,
                        dims.y_axis,
                        dims.x_axis,
                        &local_non_spatial,
                        payload,
                    )?;
                    let valid_w = ifd_w.saturating_sub(tx * tile_w).min(tile_w);
                    let valid_h = ifd_h.saturating_sub(ty * tile_h).min(tile_h);
                    blocks[slot] = Some(decode_plane(plane_bytes.as_ref(), valid_w, valid_h));
                    warm_by_shard
                        .entry(shard_key.clone())
                        .or_default()
                        .push(WarmShardedHit {
                            job: ShardedJob {
                                slot,
                                tx,
                                ty,
                                cache_key,
                                chunk_coords,
                                shard_key,
                            },
                            validator: cached_validator.map(str::to_string),
                        });
                    continue;
                }
                misses.push(ShardedJob {
                    slot,
                    tx,
                    ty,
                    cache_key,
                    chunk_coords,
                    shard_key,
                });
            } else {
                misses.push(ShardedJob {
                    slot,
                    tx,
                    ty,
                    cache_key: String::new(),
                    chunk_coords,
                    shard_key,
                });
            }
        }

        let decode_and_store = |batch_jobs: &[ShardedJob],
                                raw_slots: Vec<Option<(Vec<u8>, String)>>,
                                shard_meta: &HashMap<String, crate::sharding::ShardFetchMeta>,
                                blocks: &mut [Option<T>]|
         -> Result<(), ZarrError> {
            let fetched: Vec<_> = batch_jobs
                .iter()
                .zip(raw_slots)
                .filter_map(|(job, raw_opt)| {
                    raw_opt.map(|(raw, key)| {
                        let validator = shard_meta
                            .get(&job.shard_key)
                            .and_then(|m| m.validator.clone());
                        (
                            job.slot,
                            job.tx,
                            job.ty,
                            job.cache_key.clone(),
                            key,
                            raw,
                            validator,
                        )
                    })
                })
                .collect();
            if fetched.is_empty() {
                return Ok(());
            }
            let plane_plan =
                if !cache_decoded || decoded_chunk_bytes > MAX_CACHED_DECODED_CHUNK_BYTES {
                    PlaneSlicePlan::try_compile(
                        meta,
                        &scfg.inner_chunk_shape,
                        &scfg.inner_codecs,
                        dims.y_axis,
                        dims.x_axis,
                        &local_non_spatial,
                        &fetched[0].4,
                    )?
                } else {
                    None
                };
            let work = DecodeWork::new(&scfg.inner_codecs, fetched.len(), decoded_chunk_bytes);
            let plan_ref = plane_plan.as_ref();
            let results = decode_parallel(
                fetched,
                work,
                |(slot, tx, ty, cache_key, key, raw, validator)| {
                    let valid_w = ifd_w.saturating_sub(tx.saturating_mul(tile_w)).min(tile_w);
                    let valid_h = ifd_h.saturating_sub(ty.saturating_mul(tile_h)).min(tile_h);
                    if let Some(plan) = plan_ref {
                        let plane_bytes = plan.extract_plane_bytes(&raw, &key)?;
                        let band = decode_plane(plane_bytes.as_ref(), valid_w, valid_h);
                        return Ok::<_, ZarrError>((slot, cache_key, None, band));
                    }
                    let decoded_vec = decode_sharded_inner_chunk(meta, scfg, &raw, &key)?;
                    let plane_bytes = extract_2d_plane_nd(
                        effective_chunk_shape,
                        dtype,
                        dims.y_axis,
                        dims.x_axis,
                        &local_non_spatial,
                        &decoded_vec,
                    )?;
                    let band = decode_plane(plane_bytes.as_ref(), valid_w, valid_h);
                    let cached = cache_decoded
                        .then(|| pack_sharded_decoded_chunk(decoded_vec, validator.as_deref()));
                    Ok::<_, ZarrError>((slot, cache_key, cached, band))
                },
            );
            for result in results {
                let (slot, cache_key, cached, band) = result?;
                if let Some(decoded_bytes) = cached {
                    store.put_decoded_chunk_at(&cache_key, cache_gen, decoded_bytes);
                }
                blocks[slot] = Some(band);
            }
            Ok(())
        };

        // If multiple warm decoded hits from the same shard disagree on shard validator (e.g.
        // chunk 0 warmed at rev-A, shard replaced, chunk 1 warmed at rev-B, then a window covers
        // both), invalidate those warm hits and refetch the shard's blocks together consistently.
        let disagreeing_shards: Vec<String> = warm_by_shard
            .iter()
            .filter_map(|(shard_key, hits)| {
                let first = &hits.first()?.validator;
                hits.iter()
                    .skip(1)
                    .any(|h| &h.validator != first)
                    .then(|| shard_key.clone())
            })
            .collect();
        for shard_key in disagreeing_shards {
            if let Some(hits) = warm_by_shard.remove(&shard_key) {
                for hit in hits {
                    blocks[hit.job.slot] = None;
                    misses.push(hit.job);
                }
            }
        }

        if !misses.is_empty() {
            let inner_indices: Vec<Vec<u64>> =
                misses.iter().map(|j| j.chunk_coords.clone()).collect();
            let (raw_slots, shard_meta) = fetch_sharded_raw_batch_with_meta(
                store,
                prefix,
                meta,
                scfg,
                &index_cache,
                &inner_indices,
                concurrency,
            )
            .await?;
            decode_and_store(&misses, raw_slots, &shard_meta, &mut blocks)?;

            // Check whether any cold sibling read observed a shard replacement or a different
            // shard revision than a warm decoded block from the same shard in this window (#1703).
            let mut retry_warm: Vec<ShardedJob> = Vec::new();
            for (shard_key, smeta) in &shard_meta {
                let Some(warm_hits) = warm_by_shard.get(shard_key) else {
                    continue;
                };
                let inconsistent = smeta.replaced
                    || warm_hits.iter().any(|w| w.validator != smeta.validator);
                if inconsistent && let Some(hits) = warm_by_shard.remove(shard_key) {
                    for hit in hits {
                        blocks[hit.job.slot] = None;
                        retry_warm.push(hit.job);
                    }
                }
            }

            if !retry_warm.is_empty() {
                let retry_indices: Vec<Vec<u64>> =
                    retry_warm.iter().map(|j| j.chunk_coords.clone()).collect();
                let (retry_raw, retry_meta) = fetch_sharded_raw_batch_with_meta(
                    store,
                    prefix,
                    meta,
                    scfg,
                    &index_cache,
                    &retry_indices,
                    concurrency,
                )
                .await?;
                decode_and_store(&retry_warm, retry_raw, &retry_meta, &mut blocks)?;

                // If the shard changed *again* while re-fetching the warm blocks, re-fetch every
                // requested block (both originally-warm and originally-cold) of those shards
                // together in one consistent batch.
                let mut double_changed_shards: std::collections::HashSet<String> =
                    std::collections::HashSet::new();
                for (shard_key, rmeta) in &retry_meta {
                    let prev_val = shard_meta.get(shard_key).and_then(|m| m.validator.as_ref());
                    if rmeta.replaced || rmeta.validator.as_ref() != prev_val {
                        double_changed_shards.insert(shard_key.clone());
                    }
                }
                if !double_changed_shards.is_empty() {
                    let mut all_affected: Vec<ShardedJob> = Vec::new();
                    for job in misses.into_iter().chain(retry_warm) {
                        if double_changed_shards.contains(&job.shard_key) {
                            blocks[job.slot] = None;
                            all_affected.push(job);
                        }
                    }
                    let all_indices: Vec<Vec<u64>> =
                        all_affected.iter().map(|j| j.chunk_coords.clone()).collect();
                    let (final_raw, final_meta) = fetch_sharded_raw_batch_with_meta(
                        store,
                        prefix,
                        meta,
                        scfg,
                        &index_cache,
                        &all_indices,
                        concurrency,
                    )
                    .await?;
                    decode_and_store(&all_affected, final_raw, &final_meta, &mut blocks)?;
                }
            }
        }
    } else {
        let cache_decoded = store.has_decoded_chunk_cache();
        let cache_gen = store.decoded_chunk_generation();
        let mut miss_jobs: Vec<(usize, u32, u32)> = Vec::with_capacity(jobs.len());
        let mut miss_keys: Vec<String> = Vec::with_capacity(jobs.len());
        for (slot, tx, ty) in jobs {
            let mut chunk_coords = base_chunk_coords.clone();
            chunk_coords[dims.y_axis] = ty as u64;
            chunk_coords[dims.x_axis] = tx as u64;
            let rel_key = meta.chunk_key(&chunk_coords);
            let key = if prefix.is_empty() {
                rel_key
            } else {
                format!("{prefix}/{rel_key}")
            };
            if cache_decoded
                && let Some(decoded_bytes) = store.get_decoded_chunk_at(&key, cache_gen)
            {
                let plane_bytes = extract_2d_plane_nd(
                    effective_chunk_shape,
                    dtype,
                    dims.y_axis,
                    dims.x_axis,
                    &local_non_spatial,
                    &decoded_bytes,
                )?;
                let valid_w = ifd_w.saturating_sub(tx * tile_w).min(tile_w);
                let valid_h = ifd_h.saturating_sub(ty * tile_h).min(tile_h);
                blocks[slot] = Some(decode_plane(plane_bytes.as_ref(), valid_w, valid_h));
            } else {
                miss_jobs.push((slot, tx, ty));
                miss_keys.push(key);
            }
        }
        if !miss_jobs.is_empty() {
            let payloads = crate::virtual_store::fetch_chunk_payloads(
                store,
                &miss_keys,
                has_fill,
                concurrency,
            )
            .await?;
            let fetched: Vec<_> = miss_jobs
                .into_iter()
                .zip(miss_keys)
                .zip(payloads)
                .filter_map(|(((slot, tx, ty), key), raw)| raw.map(|raw| (slot, tx, ty, key, raw)))
                .collect();
            if !fetched.is_empty() {
                let plane_plan =
                    if !cache_decoded || decoded_chunk_bytes > MAX_CACHED_DECODED_CHUNK_BYTES {
                        PlaneSlicePlan::try_compile(
                            meta,
                            &meta.chunk_shape,
                            &meta.codecs,
                            dims.y_axis,
                            dims.x_axis,
                            &local_non_spatial,
                            &fetched[0].3,
                        )?
                    } else {
                        None
                    };
                let work = DecodeWork::new(&meta.codecs, fetched.len(), decoded_chunk_bytes);
                let plan_ref = plane_plan.as_ref();
                let results = decode_parallel(fetched, work, |(slot, tx, ty, key, raw)| {
                    let valid_w = ifd_w.saturating_sub(tx.saturating_mul(tile_w)).min(tile_w);
                    let valid_h = ifd_h.saturating_sub(ty.saturating_mul(tile_h)).min(tile_h);
                    if let Some(plan) = plan_ref {
                        let plane_bytes = plan.extract_plane_bytes(&raw, &key)?;
                        let band = decode_plane(plane_bytes.as_ref(), valid_w, valid_h);
                        return Ok::<_, ZarrError>((slot, key, None, band));
                    }
                    let decoded_vec = decode_chunk_bytes(meta, &raw, &key)?;
                    let plane_bytes = extract_2d_plane_nd(
                        effective_chunk_shape,
                        dtype,
                        dims.y_axis,
                        dims.x_axis,
                        &local_non_spatial,
                        &decoded_vec,
                    )?;
                    let band = decode_plane(plane_bytes.as_ref(), valid_w, valid_h);
                    let cached = cache_decoded.then(|| Arc::new(decoded_vec));
                    Ok::<_, ZarrError>((slot, key, cached, band))
                });
                for result in results {
                    let (slot, key, cached, band) = result?;
                    if let Some(decoded_bytes) = cached {
                        store.put_decoded_chunk_at(&key, cache_gen, decoded_bytes);
                    }
                    blocks[slot] = Some(band);
                }
            }
        }
    }

    // Materialize unwritten chunks (both unsharded absent keys and missing sharded inner chunks)
    // lazily when the caller determines that Zarr v3's storage `fill_value` is valid data (#1878).
    if blocks.iter().any(Option::is_none) {
        for (slot, &(tx, ty)) in coords.iter().enumerate() {
            if blocks[slot].is_none() {
                let valid_w = ifd_w.saturating_sub(tx.saturating_mul(tile_w)).min(tile_w);
                let valid_h = ifd_h.saturating_sub(ty.saturating_mul(tile_h)).min(tile_h);
                let Some(band) = fill_unwritten(valid_w, valid_h) else {
                    break;
                };
                blocks[slot] = Some(band);
            }
        }
    }

    Ok(blocks)
}

/// Parameters for [`read_raw_chunk_planes_with_slices_and_caps`].
pub(crate) struct RawChunkPlanesRequest<'a> {
    pub(crate) array_prefix: &'a str,
    pub(crate) meta: &'a ArrayMeta,
    pub(crate) dims: &'a ArrangedDims,
    pub(crate) pinned: &'a [(usize, u64)],
    pub(crate) window: &'a ChunkWindow,
    pub(crate) max_concurrency: usize,
    pub(crate) caps: &'a ZarrCaps,
}

/// Fetch and decode raw native-endian 2-D chunk planes intersecting `window`, returning `None`
/// for unwritten chunks without applying CF masking, nodata substitution, or scaling.
pub(crate) async fn read_raw_chunk_planes_with_slices_and_caps(
    store: &dyn ZarrStore,
    req: &RawChunkPlanesRequest<'_>,
) -> Result<Vec<Option<Vec<u8>>>, ZarrError> {
    req.window.check_caps(req.meta, req.caps)?;
    let mut coords = Vec::with_capacity(req.window.chunk_count());
    for gy in 0..req.window.grid_h {
        for gx in 0..req.window.grid_w {
            coords.push((req.window.tx0 + gx, req.window.ty0 + gy));
        }
    }
    let coords_req = ChunkCoordsReadRequest {
        array_prefix: req.array_prefix,
        meta: req.meta,
        grid: ChunkGridDims {
            ifd_w: req.window.ifd_w,
            ifd_h: req.window.ifd_h,
            tile_w: req.window.tile_w,
            tile_h: req.window.tile_h,
        },
        coords: &coords,
        max_concurrency: req.max_concurrency,
        caps: req.caps,
        nodata_override: None,
    };
    read_chunk_coords_with_slices_and_caps_map(
        store,
        &coords_req,
        req.dims,
        req.pinned,
        |_, _| None,
        |plane_bytes, _, _| plane_bytes.to_vec(),
    )
    .await
}

async fn fetch_and_decode_nd_chunk(
    store: &dyn ZarrStore,
    prefix: &str,
    meta: &ArrayMeta,
    sharding: Option<&ShardingConfig>,
    index_cache: &ShardIndexCache,
    idx: &[u64],
    has_fill: bool,
) -> Result<Option<Vec<u8>>, ZarrError> {
    fetch_nd_chunk_raw(store, prefix, meta, sharding, index_cache, idx, has_fill)
        .await?
        .map(|(raw, key)| decode_nd_chunk_raw(meta, sharding, &raw, &key))
        .transpose()
}

async fn fetch_nd_chunk_raw(
    store: &dyn ZarrStore,
    prefix: &str,
    meta: &ArrayMeta,
    sharding: Option<&ShardingConfig>,
    index_cache: &ShardIndexCache,
    idx: &[u64],
    has_fill: bool,
) -> Result<Option<(Vec<u8>, String)>, ZarrError> {
    meta.require_readable()?;
    if let Some(scfg) = sharding {
        return fetch_sharded_inner_chunk_raw(store, prefix, meta, scfg, index_cache, idx).await;
    }
    let rel_key = meta.chunk_key(idx);
    let full_key = if prefix.is_empty() {
        rel_key
    } else {
        format!("{prefix}/{rel_key}")
    };
    let Some(raw) = store.get(&full_key).await? else {
        if has_fill {
            return Ok(None);
        }
        return Err(ZarrError::MissingChunk {
            chunk_key: full_key,
        });
    };
    Ok(Some((raw, full_key)))
}

fn decode_nd_chunk_raw(
    meta: &ArrayMeta,
    sharding: Option<&ShardingConfig>,
    raw: &[u8],
    key: &str,
) -> Result<Vec<u8>, ZarrError> {
    match sharding {
        Some(scfg) => decode_sharded_inner_chunk(meta, scfg, raw, key),
        None => decode_chunk_bytes(meta, raw, key),
    }
}

/// One resolved time step inside a physical temporal chunk group `tz`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TemporalSlabSlice {
    pub slice_idx: usize,
    pub lz: usize,
    pub t_val: f64,
    pub is_last: bool,
}

/// Decoded chunk slab for a single temporal chunk `tz`, aligned 1:1 with `spatial_coords`.
#[derive(Debug)]
pub struct TimeseriesTzSlab {
    pub tz_pos: usize,
    pub tz: u64,
    pub slices: Vec<TemporalSlabSlice>,
    pub chunks: Vec<Option<Vec<u8>>>,
}

/// Unified N-D temporal chunk plan supporting 3-D and `?sel=`-pinned N-D arrays (including
/// v3 `sharding_indexed` and arbitrary non-canonical axis orders via [`ArrangedDims`]) (#797).
#[derive(Debug, Clone)]
pub struct TemporalChunkPlan {
    pub rank: usize,
    pub time_axis: usize,
    pub y_axis: usize,
    pub x_axis: usize,
    pub sharding: Option<Arc<ShardingConfig>>,
    pub effective_chunk_shape: Vec<u64>,
    pub base_chunk_coords: Vec<u64>,
    pub base_elem: usize,
    pub st: usize,
    pub sy: usize,
    pub sx: usize,
    pub expected_bytes: usize,
    pub chunk_bytes: usize,
    pub dtype: SampleType,
    pub nodata: Option<f64>,
    pub nodata_values: Vec<f64>,
    pub nd_f16: Option<f32>,
    pub nd_f16_values: Vec<f32>,
    pub(crate) exact_int64_nodata: Option<ExactInt64NodataList>,
    pub(crate) complex_nodata: Vec<(f64, f64)>,
    pub scale_offset_f64: Option<(f64, f64)>,
    pub(crate) valid_range: ValidRangeFilter,
    pub has_fill: bool,
    pub tz_groups: Vec<(u64, Vec<TemporalSlabSlice>)>,
}

impl TemporalChunkPlan {
    /// Build a chunk-major temporal plan for `time_axis` with all other non-spatial axes pinned.
    pub fn new(
        meta: &ArrayMeta,
        dims: &ArrangedDims,
        time_axis: usize,
        pinned: &[(usize, u64)],
        slices: &[TemporalSlice],
        nodata_override: Option<f64>,
        unscale: bool,
    ) -> Result<Self, ZarrError> {
        meta.require_readable()?;
        let dtype = meta.numeric_dtype()?;
        let rank = meta.rank();
        if rank < 3 {
            return Err(ZarrError::InvalidSelection {
                detail: format!("temporal selection requires at least 3 dimensions, got {rank}D"),
            });
        }
        if time_axis >= rank || time_axis == dims.y_axis || time_axis == dims.x_axis {
            return Err(ZarrError::InvalidSelection {
                detail: format!("invalid temporal axis {time_axis} for rank-{rank} array"),
            });
        }
        if slices.is_empty() {
            return Err(ZarrError::InvalidSelection {
                detail: "temporal reduction matched zero slices".into(),
            });
        }

        let sharding = ShardingConfig::from_meta(meta)?.map(Arc::new);
        let effective_chunk_shape: Vec<u64> = sharding
            .as_ref()
            .map(|s| s.inner_chunk_shape.clone())
            .unwrap_or_else(|| meta.chunk_shape.clone());

        let depth = meta.shape[time_axis];
        let ce = effective_chunk_shape[time_axis];
        if ce == 0 {
            return Err(ZarrError::InvalidSelection {
                detail: "array has temporal chunk size 0".into(),
            });
        }

        let mut pinned_by_axis: Vec<Option<u64>> = vec![None; rank];
        for &(ax, idx) in pinned {
            if ax >= rank || ax == dims.y_axis || ax == dims.x_axis || ax == time_axis {
                return Err(ZarrError::InvalidSelection {
                    detail: format!("invalid non-spatial slice axis {ax} for rank-{rank} array"),
                });
            }
            if pinned_by_axis[ax].is_some() {
                return Err(ZarrError::InvalidSelection {
                    detail: format!("duplicate slice index for axis {ax}"),
                });
            }
            let dlen = meta.shape[ax];
            if idx >= dlen {
                let dim_label = meta
                    .dimension_names
                    .as_ref()
                    .and_then(|n| n.get(ax))
                    .and_then(|o| o.as_deref())
                    .unwrap_or("dim");
                return Err(ZarrError::InvalidSelection {
                    detail: format!("index {idx} out of range for dimension {dim_label:?} (size {dlen})"),
                });
            }
            pinned_by_axis[ax] = Some(idx);
        }

        let mut base_chunk_coords = vec![0u64; rank];
        let mut local_non_spatial: Vec<(usize, usize)> = Vec::new();
        for ns in &dims.non_spatial {
            let ax = ns.axis;
            if ax == time_axis {
                continue;
            }
            let idx = match pinned_by_axis[ax] {
                Some(v) => v,
                None if ns.len == 1 => 0,
                None => {
                    return Err(ZarrError::InvalidSelection {
                        detail: format!(
                            "missing 'sel' pinning for non-spatial dimension {:?} (axis {ax}, size {})",
                            ns.name.as_deref().unwrap_or("unnamed"),
                            ns.len
                        ),
                    });
                }
            };
            let cd = effective_chunk_shape[ax];
            if cd == 0 {
                return Err(ZarrError::InvalidSelection {
                    detail: format!("array has chunk size 0 on axis {ax}"),
                });
            }
            base_chunk_coords[ax] = idx / cd;
            local_non_spatial.push((ax, (idx % cd) as usize));
        }

        let mut tz_map: BTreeMap<u64, Vec<TemporalSlabSlice>> = BTreeMap::new();
        for s in slices {
            let idx_u64 = s.slice_idx as u64;
            if idx_u64 >= depth {
                return Err(ZarrError::InvalidSelection {
                    detail: format!(
                        "temporal slice index {} out of range for depth {depth}",
                        s.slice_idx
                    ),
                });
            }
            let tz = idx_u64 / ce;
            let lz = (idx_u64 % ce) as usize;
            tz_map.entry(tz).or_default().push(TemporalSlabSlice {
                slice_idx: s.slice_idx,
                lz,
                t_val: s.t_val,
                is_last: s.is_last,
            });
        }
        let tz_groups: Vec<(u64, Vec<TemporalSlabSlice>)> = tz_map.into_iter().collect();

        let chunk_elems = effective_chunk_shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(usize::try_from(d).ok()?))
            .ok_or_else(|| ZarrError::InvalidSelection {
                detail: "N-D chunk element count overflow".into(),
            })?;
        let chunk_bytes = chunk_elems
            .checked_mul(dtype.bytes_per_sample())
            .ok_or_else(|| ZarrError::InvalidSelection {
                detail: "N-D chunk byte count overflow".into(),
            })?;

        let mut strides_elems = vec![1usize; rank];
        for d in (0..rank.saturating_sub(1)).rev() {
            strides_elems[d] = strides_elems[d + 1] * (effective_chunk_shape[d + 1] as usize);
        }
        let mut base_elem = 0usize;
        for &(ax, coord) in &local_non_spatial {
            base_elem = base_elem.saturating_add(coord * strides_elems[ax]);
        }

        let nodata_values = nodata_values_with_override(meta, nodata_override);
        let nodata = nodata_values.first().copied();
        let nd_f16_values: Vec<f32> = if dtype == SampleType::Float16 {
            nodata_values
                .iter()
                .filter(|v| !v.is_nan())
                .map(|&v| half::f16::from_f64(v).to_f32())
                .collect()
        } else {
            Vec::new()
        };
        let nd_f16 = nd_f16_values.first().copied();
        let mut exact_int64_nodata = resolve_exact_int64_nodata(meta);
        if let Some(nd) = nodata_override {
            match dtype {
                SampleType::Int64 => {
                    if let Some(v) = exact_i64_from_f64(nd) {
                        exact_int64_nodata
                            .get_or_insert_with(|| ExactInt64NodataList::I64(Vec::new()))
                            .push(ExactInt64Nodata::I64(v));
                    }
                }
                SampleType::Uint64 => {
                    if let Some(v) = exact_u64_from_f64(nd) {
                        exact_int64_nodata
                            .get_or_insert_with(|| ExactInt64NodataList::U64(Vec::new()))
                            .push(ExactInt64Nodata::U64(v));
                    }
                }
                _ => {}
            }
        }
        let complex_nodata = if dtype.is_complex() {
            meta.complex_nodata_values()
        } else {
            Vec::new()
        };
        let scale_offset_f64 = if unscale { meta.scale_offset_f64() } else { None };
        let valid_range = ValidRangeFilter::from_meta(meta);

        Ok(Self {
            rank,
            time_axis,
            y_axis: dims.y_axis,
            x_axis: dims.x_axis,
            sharding,
            effective_chunk_shape,
            base_chunk_coords,
            base_elem,
            st: strides_elems[time_axis],
            sy: strides_elems[dims.y_axis],
            sx: strides_elems[dims.x_axis],
            expected_bytes: chunk_bytes,
            chunk_bytes,
            dtype,
            nodata,
            nodata_values,
            nd_f16,
            nd_f16_values,
            exact_int64_nodata,
            complex_nodata,
            scale_offset_f64,
            valid_range,
            has_fill: meta.has_fill_value(),
            tz_groups,
        })
    }

    pub fn num_time_chunks(&self) -> usize {
        self.tz_groups.len()
    }

    /// Enforce `/zarr/timeseries` total unique `(tz, ty, tx)` chunk cap and peak single-`tz`-slab
    /// resident byte cap BEFORE issuing any upstream GET (#797).
    pub fn check_timeseries_caps(
        &self,
        active_spatial_chunks: usize,
        caps: &ZarrCaps,
    ) -> Result<(), ZarrError> {
        let total_chunks = active_spatial_chunks.saturating_mul(self.tz_groups.len());
        if total_chunks > caps.max_timeseries_chunks {
            return Err(ZarrError::CapExceeded {
                kind: "timeseries chunk count",
                computed: total_chunks,
                cap: caps.max_timeseries_chunks,
            });
        }
        let resident_bytes = active_spatial_chunks.saturating_mul(self.chunk_bytes);
        if resident_bytes > caps.max_decoded_window_bytes {
            return Err(ZarrError::CapExceeded {
                kind: "decoded window bytes",
                computed: resident_bytes,
                cap: caps.max_decoded_window_bytes,
            });
        }
        Ok(())
    }

    #[inline(always)]
    pub fn chunk_coords_for(&self, tz: u64, tx: u32, ty: u32) -> Vec<u64> {
        let mut idx = self.base_chunk_coords.clone();
        idx[self.time_axis] = tz;
        idx[self.y_axis] = ty as u64;
        idx[self.x_axis] = tx as u64;
        idx
    }

    /// Decode a single `(lz, local_y, local_x)` sample from a decoded chunk buffer in `f64`.
    #[inline(always)]
    pub fn decode_sample(&self, bytes: &[u8], lz: usize, local_y: usize, local_x: usize) -> f64 {
        let elem_idx = self.base_elem + lz * self.st + local_y * self.sy + local_x * self.sx;
        decode_sample_f64(
            bytes,
            elem_idx,
            self.dtype,
            &self.nodata_values,
            &self.nd_f16_values,
            self.exact_int64_nodata.as_ref(),
            &self.complex_nodata,
            self.scale_offset_f64,
            self.valid_range,
        )
    }
}

/// Parameters for [`read_timeseries_tz_slab`].
#[derive(Debug, Clone, Copy)]
pub struct TimeseriesTzSlabRequest<'a> {
    pub array_prefix: &'a str,
    pub meta: &'a ArrayMeta,
    pub plan: &'a TemporalChunkPlan,
    pub index_cache: &'a ShardIndexCache,
    pub tz_pos: usize,
    pub spatial_coords: &'a [(u32, u32)],
    pub max_concurrency: usize,
}

/// Fetch and decode all active spatial chunks for a single temporal chunk group `tz_pos` (#797).
pub async fn read_timeseries_tz_slab(
    store: &dyn ZarrStore,
    req: &TimeseriesTzSlabRequest<'_>,
) -> Result<TimeseriesTzSlab, ZarrError> {
    let TimeseriesTzSlabRequest {
        array_prefix,
        meta,
        plan,
        index_cache,
        tz_pos,
        spatial_coords,
        max_concurrency,
    } = *req;
    let (tz, ref slices) = plan.tz_groups[tz_pos];
    if spatial_coords.is_empty() {
        return Ok(TimeseriesTzSlab {
            tz_pos,
            tz,
            slices: slices.clone(),
            chunks: Vec::new(),
        });
    }

    let prefix = array_prefix.trim_matches('/');
    let concurrency = max_concurrency.max(1);
    let sharding = plan.sharding.as_deref();
    let mut chunks = vec![None; spatial_coords.len()];
    let fetched: Vec<(usize, Vec<u8>, String)> = if let Some(scfg) = sharding {
        let inner_indices: Vec<Vec<u64>> = spatial_coords
            .iter()
            .map(|&(tx, ty)| plan.chunk_coords_for(tz, tx, ty))
            .collect();
        let raw_slots = fetch_sharded_raw_batch(
            store,
            prefix,
            meta,
            scfg,
            index_cache,
            &inner_indices,
            concurrency,
        )
        .await?;
        raw_slots
            .into_iter()
            .enumerate()
            .filter_map(|(slot, opt)| opt.map(|(raw, key)| (slot, raw, key)))
            .collect()
    } else {
        let fetched: Vec<_> = stream::iter(spatial_coords.iter().copied().enumerate())
            .map(|(slot, (tx, ty))| {
                let idx = plan.chunk_coords_for(tz, tx, ty);
                async move {
                    fetch_nd_chunk_raw(
                        store,
                        prefix,
                        meta,
                        sharding,
                        index_cache,
                        &idx,
                        plan.has_fill,
                    )
                    .await
                    .transpose()
                    .map(|result| result.map(|(raw, key)| (slot, raw, key)))
                }
            })
            .buffered(concurrency)
            .filter_map(std::future::ready)
            .collect()
            .await;
        fetched.into_iter().collect::<Result<Vec<_>, _>>()?
    };
    let codecs = sharding.map_or(&meta.codecs, |scfg| &scfg.inner_codecs);
    let work = DecodeWork::new(codecs, fetched.len(), plan.chunk_bytes);
    let results = decode_parallel(fetched, work, |(slot, raw, key)| {
        let bytes = decode_nd_chunk_raw(meta, sharding, &raw, &key)?;
        if bytes.len() < plan.expected_bytes {
            return Err(ZarrError::Codec {
                codec: "chunk".into(),
                chunk_key: format!("tz[{tz}] slot[{slot}]"),
                detail: format!(
                    "decoded N-D chunk len {} < expected {}",
                    bytes.len(),
                    plan.expected_bytes
                ),
            });
        }
        Ok((slot, bytes))
    });
    for result in results {
        let (slot, decoded) = result?;
        chunks[slot] = Some(decoded);
    }

    // Materialize unwritten Zarr v3 chunks when storage `fill_value` is valid data (#1878).
    if meta.version == ZarrVersion::V3
        && chunks.iter().any(Option::is_none)
        && let Some((buf, len)) = encode_storage_fill_sample_bytes(meta, plan.dtype)
    {
        let sample = &buf[..len];
        let y = decode_sample_f64(
            sample,
            0,
            plan.dtype,
            &plan.nodata_values,
            &plan.nd_f16_values,
            plan.exact_int64_nodata.as_ref(),
            &plan.complex_nodata,
            plan.scale_offset_f64,
            plan.valid_range,
        );
        if y.is_finite() {
            let elem_count = plan.expected_bytes / len;
            for slot in &mut chunks {
                if slot.is_none() {
                    *slot = Some(fill_repeated_bytes(sample, elem_count));
                }
            }
        }
    }

    Ok(TimeseriesTzSlab {
        tz_pos,
        tz,
        slices: slices.clone(),
        chunks,
    })
}

/// Boxed stream of decoded [`TimeseriesTzSlab`]s.
#[cfg(not(target_arch = "wasm32"))]
pub type TimeseriesSlabStream = std::pin::Pin<
    Box<dyn futures_util::Stream<Item = Result<TimeseriesTzSlab, ZarrError>> + Send + 'static>,
>;
/// Boxed stream of decoded [`TimeseriesTzSlab`]s on `wasm32` (single-threaded JS event loop).
#[cfg(target_arch = "wasm32")]
pub type TimeseriesSlabStream =
    std::pin::Pin<Box<dyn futures_util::Stream<Item = Result<TimeseriesTzSlab, ZarrError>> + 'static>>;

/// Stream decoded `TimeseriesTzSlab`s monotonically by temporal chunk `tz`, holding only one `tz`
/// slab in memory at a time (`O(T_c * active_spatial_chunks)` peak RAM) (#797).
pub fn stream_timeseries_chunks(
    store: Arc<dyn ZarrStore>,
    array_prefix: String,
    meta: Arc<ArrayMeta>,
    plan: Arc<TemporalChunkPlan>,
    spatial_coords: Vec<(u32, u32)>,
    max_concurrency: usize,
    caps: &ZarrCaps,
) -> Result<TimeseriesSlabStream, ZarrError> {
    plan.check_timeseries_caps(spatial_coords.len(), caps)?;
    let index_cache = Arc::new(ShardIndexCache::new());
    let total_tz = plan.tz_groups.len();

    Ok(Box::pin(stream::unfold(0usize, move |tz_pos| {
        let store = Arc::clone(&store);
        let array_prefix = array_prefix.clone();
        let meta = Arc::clone(&meta);
        let plan = Arc::clone(&plan);
        let spatial_coords = spatial_coords.clone();
        let index_cache = Arc::clone(&index_cache);
        async move {
            if tz_pos >= total_tz {
                return None;
            }
            let res = read_timeseries_tz_slab(
                store.as_ref(),
                &TimeseriesTzSlabRequest {
                    array_prefix: &array_prefix,
                    meta: &meta,
                    plan: &plan,
                    index_cache: &index_cache,
                    tz_pos,
                    spatial_coords: &spatial_coords,
                    max_concurrency,
                },
            )
            .await;
            Some((res, tz_pos + 1))
        }
    })))
}

/// Contiguous `(batch_t, vh, vw)` temporal slice batch pushed into a [`TemporalGpuSession`].
#[derive(Debug, Clone, Copy)]
pub struct TemporalGpuSlotBatch<'a> {
    pub state_base: u32,
    pub state_row_stride: u32,
    pub vw: u32,
    pub vh: u32,
    pub slices_f32: &'a [f32],
    pub t_vals: &'a [f32],
    pub is_last: &'a [bool],
    pub merge: bool,
}

/// Stream-reduce a 3-D Zarr temporal window in `O(W * H)` pixel memory, fetching and decoding each
/// unique `(tz, ty, tx)` chunk at most once after validating `caps` up front (#729).
/// Per-request streaming GPU accumulator handle returned by [`TemporalCubeGpu::start_session`].
pub trait TemporalGpuSession: crate::store::MaybeSend {
    fn push_slot_batch(&mut self, batch: TemporalGpuSlotBatch<'_>) -> Result<(), String>;

    fn finish_grid(self: Box<Self>, op: TemporalOp, tw: u32) -> Result<Vec<f32>, String>;
}

/// Optional GPU accelerator hook for streaming 3D `(T, Y, X)` temporal reductions.
pub trait TemporalCubeGpu: crate::store::MaybeSync {
    fn should_use_gpu(
        &self,
        op: TemporalOp,
        num_slices: usize,
        slot_count: usize,
        tw: usize,
        th: usize,
    ) -> bool;

    fn start_session(&self, total_state_elems: usize)
    -> Result<Box<dyn TemporalGpuSession>, String>;
}

/// Request parameters for streaming temporal reductions over a 3-D or N-D Zarr window.
///
/// Replaces the 14–18 positional argument lists of `read_temporal_window*` with a self-documenting
/// builder-style struct. Construct with [`TemporalWindowRequest::new`], configure optional axes,
/// parameters, concurrency, caps, nodata, and scaling, then call
/// [`TemporalWindowRequest::read_temporal_window`] or
/// [`TemporalWindowRequest::read_temporal_window_with_gpu`].
#[derive(Debug, Clone)]
pub struct TemporalWindowRequest<'a> {
    pub array_prefix: &'a str,
    pub meta: &'a ArrayMeta,
    pub dims: &'a ArrangedDims,
    pub time_axis: Option<usize>,
    pub pinned: &'a [(usize, u64)],
    pub op: TemporalOp,
    pub params: TemporalParams,
    pub slices: &'a [TemporalSlice],
    pub x0: u32,
    pub y0: u32,
    pub x1: u32,
    pub y1: u32,
    pub max_concurrency: usize,
    pub caps: ZarrCaps,
    pub nodata_override: Option<f64>,
    pub unscale: bool,
}

impl<'a> TemporalWindowRequest<'a> {
    /// Create a temporal reduction request for pixel window `window` (`[x0..x1, y0..y1]`).
    ///
    /// For 3-D arrays, `time_axis` defaults to [`ArrangedDims::extra_axis`]; for higher-rank
    /// N-D arrays, call [`with_time_axis`](Self::with_time_axis) and [`with_pinned`](Self::with_pinned).
    pub fn new(
        array_prefix: &'a str,
        meta: &'a ArrayMeta,
        dims: &'a ArrangedDims,
        op: TemporalOp,
        slices: &'a [TemporalSlice],
        window: PixelWindow,
    ) -> Self {
        Self::from_ranges(array_prefix, meta, dims, op, slices, window.cols(), window.rows())
    }

    /// Create a temporal reduction request from half-open column and row ranges.
    /// Empty or reversed ranges produce an empty window after temporal validation.
    pub fn from_ranges(
        array_prefix: &'a str,
        meta: &'a ArrayMeta,
        dims: &'a ArrangedDims,
        op: TemporalOp,
        slices: &'a [TemporalSlice],
        cols: Range<u32>,
        rows: Range<u32>,
    ) -> Self {
        Self {
            array_prefix,
            meta,
            dims,
            time_axis: None,
            pinned: &[],
            op,
            params: TemporalParams::default(),
            slices,
            x0: cols.start,
            y0: rows.start,
            x1: cols.end,
            y1: rows.end,
            max_concurrency: DEFAULT_CHUNK_CONCURRENCY,
            caps: ZarrCaps::default(),
            nodata_override: None,
            unscale: false,
        }
    }

    /// Explicitly specify the temporal axis index (required for rank > 3 arrays).
    pub fn with_time_axis(mut self, time_axis: usize) -> Self {
        self.time_axis = Some(time_axis);
        self
    }

    /// Pin non-spatial, non-temporal axes for N-D arrays (`rank > 3`).
    pub fn with_pinned(mut self, pinned: &'a [(usize, u64)]) -> Self {
        self.pinned = pinned;
        self
    }

    /// Set operator-specific parameters (e.g. quantile `p`, trend units, harmonic frequency).
    pub fn with_params(mut self, params: TemporalParams) -> Self {
        self.params = params;
        self
    }

    /// Override maximum concurrent chunk fetches.
    pub fn with_concurrency(mut self, max_concurrency: usize) -> Self {
        self.max_concurrency = max_concurrency;
        self
    }

    /// Override pre-fetch chunk-count and decoded-byte safety caps.
    pub fn with_caps(mut self, caps: ZarrCaps) -> Self {
        self.caps = caps;
        self
    }

    /// Override the array's nodata/fill value during temporal reduction.
    pub fn with_nodata_override(mut self, nodata_override: Option<f64>) -> Self {
        self.nodata_override = nodata_override;
        self
    }

    /// Apply CF `scale_factor` / `add_offset` unscaling before reduction when `true`.
    pub fn with_unscale(mut self, unscale: bool) -> Self {
        self.unscale = unscale;
        self
    }

    /// Stream-reduce this temporal window on CPU.
    pub async fn read_temporal_window(
        &self,
        store: &dyn ZarrStore,
    ) -> Result<ZarrWindowBlocks, ZarrError> {
        self.read_temporal_window_with_gpu(store, None).await
    }

    /// Stream-reduce this temporal window, optionally offloading non-`f64` Welford ops to `gpu`
    /// when `gpu` approves (#729, #797, #806).
    pub async fn read_temporal_window_with_gpu(
        &self,
        store: &dyn ZarrStore,
        gpu: Option<&dyn TemporalCubeGpu>,
    ) -> Result<ZarrWindowBlocks, ZarrError> {
        let time_axis = match self.time_axis {
            Some(ax) => ax,
            None => {
                if self.meta.rank() != 3 {
                    return Err(ZarrError::InvalidSelection {
                        detail: format!(
                            "temporal_op requires a 3-D array, got {}D",
                            self.meta.rank()
                        ),
                    });
                }
                self.dims
                    .extra_axis()
                    .ok_or_else(|| ZarrError::InvalidSelection {
                        detail: "3-D array has no extra/temporal axis".into(),
                    })?
            }
        };
        let Self {
            array_prefix,
            meta,
            dims,
            pinned,
            op,
            ref params,
            slices,
            x0,
            y0,
            x1,
            y1,
            max_concurrency,
            ref caps,
            nodata_override,
            unscale,
            ..
        } = *self;
        params.validate_for_op(op, slices.len())?;

        let window = ChunkWindow::from_pixel_window_dims(meta, dims, x0, y0, x1, y1)?;
        let plan = TemporalChunkPlan::new(
            meta,
            dims,
            time_axis,
            pinned,
            slices,
            nodata_override,
            unscale,
        )?;

        // Check aggregate fan-out + decoded bytes over all unique (tz, ty, tx) chunks BEFORE fetching!
        window.check_caps_for_time_chunks(meta, caps, plan.num_time_chunks())?;
        if window.chunk_count() == 0 {
            return Ok(ZarrWindowBlocks {
                window,
                blocks: Vec::new(),
                scale_offset: None,
            });
        }

        let tw = window.tile_w as usize;
        let th = window.tile_h as usize;
        let mut slot_dims = Vec::with_capacity(window.chunk_count());
        for gy in 0..window.grid_h {
            let ty = window.ty0 + gy;
            for gx in 0..window.grid_w {
                let tx = window.tx0 + gx;
                let (vw, vh) = window.valid_chunk_dims(tx, ty);
                slot_dims.push((tx, ty, vw as usize, vh as usize));
            }
        }

        let slot_plane = tw.checked_mul(th).unwrap_or(0);
        let total_state_elems = slot_dims.len().checked_mul(slot_plane).unwrap_or(0);
        let can_gpu = gpu
            .filter(|_| {
                op.supports_gpu()
                    && !meta.dtype.needs_f64()
                    && !(unscale && !meta.dtype.is_complex() && meta.scale_offset_f64().is_some())
                    && !matches!(
                        meta.dtype,
                        SampleType::Uint1 | SampleType::Uint4 | SampleType::Uint12
                    )
                    && tw <= 65_535
                    && total_state_elems > 0
            })
            .filter(|g| g.should_use_gpu(op, slices.len(), slot_dims.len(), tw, th));
        let mut gpu_session = can_gpu.and_then(|g| g.start_session(total_state_elems).ok());

        let mut accumulators = if gpu_session.is_none() {
            slot_dims
                .iter()
                .map(|&(_, _, vw, vh)| {
                    TileTemporalAccumulator::new_with_params(op, params, tw, th, vw, vh)
                })
                .collect()
        } else {
            Vec::new()
        };
        let mut slot_started = vec![false; slot_dims.len()];
        let prefix = array_prefix.trim_matches('/');
        let concurrency = max_concurrency.max(1);
        let index_cache = Arc::new(ShardIndexCache::new());

        // Build jobs ordered by `tz` so `.buffered(concurrency)` downloads/decodes up to
        // `concurrency` chunks in parallel while yielding chunks in deterministic chronological order.
        let mut jobs = Vec::with_capacity(plan.tz_groups.len() * slot_dims.len());
        for (tz_pos, (tz, _)) in plan.tz_groups.iter().enumerate() {
            for (slot, &(tx, ty, _, _)) in slot_dims.iter().enumerate() {
                let idx = plan.chunk_coords_for(*tz, tx, ty);
                jobs.push((tz_pos, slot, idx));
            }
        }

        let mut chunk_stream = stream::iter(jobs)
            .map(|(tz_pos, slot, idx)| {
                let sharding = plan.sharding.clone();
                let index_cache = Arc::clone(&index_cache);
                let has_fill = plan.has_fill;
                async move {
                    let decoded = fetch_and_decode_nd_chunk(
                        store,
                        prefix,
                        meta,
                        sharding.as_deref(),
                        &index_cache,
                        &idx,
                        has_fill,
                    )
                    .await?;
                    Ok::<_, ZarrError>((tz_pos, slot, decoded))
                }
            })
            .buffered(concurrency);

        let omega = params.harmonic_omega.unwrap_or(2.0 * std::f64::consts::PI);
        let is_harmonic = op.is_harmonic();

        // In Zarr v3, unwritten chunks (unsharded or missing sharded inner chunks) supply the
        // declared storage `fill_value` unless masked by CF nodata, `valid_range`, override, or
        // `NaN` (#1878). Probe lazily on the first absent chunk so present-only reads do zero
        // extra work, and stream the constant value directly without allocating an N-D buffer.
        let mut v3_unwritten_fill_y: Option<Option<f64>> = None;

        while let Some(res) = chunk_stream.next().await {
            let (tz_pos, slot, decoded) = res?;
            let (_, _, vw, vh) = slot_dims[slot];
            let Some(bytes) = decoded else {
                let y_opt = *v3_unwritten_fill_y.get_or_insert_with(|| {
                    (meta.version == ZarrVersion::V3)
                        .then(|| encode_storage_fill_sample_bytes(meta, plan.dtype))
                        .flatten()
                        .and_then(|(buf, len)| {
                            let y = decode_sample_f64(
                                &buf[..len],
                                0,
                                plan.dtype,
                                &plan.nodata_values,
                                &plan.nd_f16_values,
                                plan.exact_int64_nodata.as_ref(),
                                &plan.complex_nodata,
                                plan.scale_offset_f64,
                                plan.valid_range,
                            );
                            y.is_finite().then_some(y)
                        })
                });
                let Some(y) = y_opt else {
                    continue;
                };
                if let Some(session) = gpu_session.as_mut() {
                    let tz_slices = &plan.tz_groups[tz_pos].1;
                    let slice_elems = vw.saturating_mul(vh);
                    // Keep each host staging buffer <= 64 MiB (16M f32s) per GPU push.
                    let max_batch_t = (16 * 1024 * 1024 / slice_elems.max(1)).max(1);
                    for sub in tz_slices.chunks(max_batch_t) {
                        let batch_f32 = vec![y as f32; sub.len() * slice_elems];
                        let t_vals_f32: Vec<f32> = sub.iter().map(|s| s.t_val as f32).collect();
                        let last_flags: Vec<bool> = sub.iter().map(|s| s.is_last).collect();
                        session
                            .push_slot_batch(TemporalGpuSlotBatch {
                                state_base: (slot * slot_plane) as u32,
                                state_row_stride: tw as u32,
                                vw: vw as u32,
                                vh: vh as u32,
                                slices_f32: &batch_f32,
                                t_vals: &t_vals_f32,
                                is_last: &last_flags,
                                merge: slot_started[slot],
                            })
                            .map_err(|detail| ZarrError::Codec {
                                codec: "gpu-temporal".into(),
                                chunk_key: format!("tz[{tz_pos}] slot[{slot}]"),
                                detail,
                            })?;
                        slot_started[slot] = true;
                    }
                } else {
                    let acc = &mut accumulators[slot];
                    for s in &plan.tz_groups[tz_pos].1 {
                        let (sin_wt, cos_wt) = if is_harmonic {
                            (omega * s.t_val).sin_cos()
                        } else {
                            (0.0, 0.0)
                        };
                        for r in 0..vh {
                            let px_row = r * tw;
                            for c in 0..vw {
                                acc.update_pixel_with_trig(
                                    px_row + c,
                                    y,
                                    s.t_val,
                                    cos_wt,
                                    sin_wt,
                                    s.is_last,
                                );
                            }
                        }
                    }
                }
                continue;
            };
            if bytes.len() < plan.expected_bytes {
                return Err(ZarrError::Codec {
                    codec: "chunk".into(),
                    chunk_key: format!("tz[{tz_pos}] slot[{slot}]"),
                    detail: format!(
                        "decoded N-D chunk len {} < expected {}",
                        bytes.len(),
                        plan.expected_bytes
                    ),
                });
            }
            if let Some(session) = gpu_session.as_mut() {
                let tz_slices = &plan.tz_groups[tz_pos].1;
                let mut batch_f32 = Vec::with_capacity(tz_slices.len() * vw * vh);
                let mut t_vals_f32 = Vec::with_capacity(tz_slices.len());
                let mut last_flags = Vec::with_capacity(tz_slices.len());
                for s in tz_slices {
                    t_vals_f32.push(s.t_val as f32);
                    last_flags.push(s.is_last);
                    for r in 0..vh {
                        for c in 0..vw {
                            let y = plan.decode_sample(&bytes, s.lz, r, c);
                            batch_f32.push(if y.is_finite() { y as f32 } else { f32::NAN });
                        }
                    }
                }
                session
                    .push_slot_batch(TemporalGpuSlotBatch {
                        state_base: (slot * slot_plane) as u32,
                        state_row_stride: tw as u32,
                        vw: vw as u32,
                        vh: vh as u32,
                        slices_f32: &batch_f32,
                        t_vals: &t_vals_f32,
                        is_last: &last_flags,
                        merge: slot_started[slot],
                    })
                    .map_err(|detail| ZarrError::Codec {
                        codec: "gpu-temporal".into(),
                        chunk_key: format!("tz[{tz_pos}] slot[{slot}]"),
                        detail,
                    })?;
                slot_started[slot] = true;
            } else {
                let acc = &mut accumulators[slot];
                for s in &plan.tz_groups[tz_pos].1 {
                    let (sin_wt, cos_wt) = if is_harmonic {
                        (omega * s.t_val).sin_cos()
                    } else {
                        (0.0, 0.0)
                    };
                    for r in 0..vh {
                        let px_row = r * tw;
                        for c in 0..vw {
                            let y = plan.decode_sample(&bytes, s.lz, r, c);
                            acc.update_pixel_with_trig(
                                px_row + c,
                                y,
                                s.t_val,
                                cos_wt,
                                sin_wt,
                                s.is_last,
                            );
                        }
                    }
                }
            }
        }

        let blocks = if let Some(session) = gpu_session {
            let gpu_out = session
                .finish_grid(op, tw as u32)
                .map_err(|detail| ZarrError::Codec {
                    codec: "gpu-temporal".into(),
                    chunk_key: prefix.into(),
                    detail,
                })?;
            slot_dims
                .iter()
                .enumerate()
                .map(|(slot, &(_, _, vw, vh))| {
                    let start = slot * slot_plane;
                    let mut slab = AlignedF32Slab::new_uninit(slot_plane);
                    slab.as_mut_slice()
                        .copy_from_slice(&gpu_out[start..start + slot_plane]);
                    let stats = compute_stats_f32(slab.as_slice(), tw, vw, vh);
                    if stats.all_nodata {
                        None
                    } else {
                        Some(DecodedBand {
                            data: BandData::F32(slab),
                            width: vw as u32,
                            height: vh as u32,
                            stats,
                        })
                    }
                })
                .collect()
        } else {
            accumulators
                .into_iter()
                .map(TileTemporalAccumulator::finalize)
                .collect()
        };
        Ok(ZarrWindowBlocks {
            window,
            blocks,
            // Both `scale_offset` and `nodata` were already applied per sample during folding.
            scale_offset: None,
        })
    }
}

/// Stream-reduce a 3-D Zarr temporal window in `O(W * H)` pixel memory via single-pass
/// `f64` Welford, fetching and decoding each unique `(tz, ty, tx)` chunk at most once after
/// validating `req.caps` up front (#729).
pub async fn read_temporal_window_with_caps(
    store: &dyn ZarrStore,
    req: &TemporalWindowRequest<'_>,
) -> Result<ZarrWindowBlocks, ZarrError> {
    req.read_temporal_window(store).await
}

/// Stream-reduce a 3-D Zarr temporal window, offloading non-`f64` cubes to GPU Welford when
/// `gpu` is provided and [`TemporalCubeGpu::should_use_gpu`] approves (#806).
pub async fn read_temporal_window_with_caps_and_gpu(
    store: &dyn ZarrStore,
    req: &TemporalWindowRequest<'_>,
    gpu: Option<&dyn TemporalCubeGpu>,
) -> Result<ZarrWindowBlocks, ZarrError> {
    req.read_temporal_window_with_gpu(store, gpu).await
}

/// Stream-reduce any 3-D or `?sel=`-pinned N-D Zarr temporal window, optionally offloading
/// non-`f64` Welford ops to GPU when `gpu` approves (#729, #797, #806).
pub async fn read_temporal_window_nd_with_caps_and_gpu(
    store: &dyn ZarrStore,
    req: &TemporalWindowRequest<'_>,
    gpu: Option<&dyn TemporalCubeGpu>,
) -> Result<ZarrWindowBlocks, ZarrError> {
    req.read_temporal_window_with_gpu(store, gpu).await
}

fn spatial_dims(meta: &ArrayMeta, chunk_shape: &[u64]) -> Result<(u64, u64, u64, u64), ZarrError> {
    let dims = arrange_dims(meta)?;
    Ok((
        meta.shape[dims.y_axis],
        meta.shape[dims.x_axis],
        chunk_shape[dims.y_axis],
        chunk_shape[dims.x_axis],
    ))
}

pub(crate) fn extract_2d_plane_nd<'a>(
    chunk_shape: &[u64],
    dtype: SampleType,
    y_axis: usize,
    x_axis: usize,
    local_non_spatial: &[(usize, usize)],
    decoded: &'a [u8],
) -> Result<Cow<'a, [u8]>, ZarrError> {
    let rank = chunk_shape.len();
    let elem_size = dtype.bytes_per_sample();
    let ch = chunk_shape[y_axis] as usize;
    let cw = chunk_shape[x_axis] as usize;
    let total_elems: usize = chunk_shape.iter().map(|&d| d as usize).product();
    let expected_len = total_elems.saturating_mul(elem_size);
    if decoded.len() < expected_len {
        return Err(ZarrError::Codec {
            codec: "chunk".into(),
            chunk_key: format!("slice{local_non_spatial:?}"),
            detail: format!(
                "decoded chunk len {} smaller than expected {expected_len}",
                decoded.len()
            ),
        });
    }

    let mut strides_elems = vec![1usize; rank];
    for d in (0..rank.saturating_sub(1)).rev() {
        strides_elems[d] = strides_elems[d + 1] * (chunk_shape[d + 1] as usize);
    }

    let mut base_elem = 0usize;
    for &(ax, coord) in local_non_spatial {
        base_elem = base_elem.saturating_add(coord * strides_elems[ax]);
    }

    let plane_bytes = ch * cw * elem_size;
    // Zero-copy fast path for canonical (..., y, x) layout where y has stride C_x and x has stride 1.
    if y_axis == rank - 2 && x_axis == rank - 1 {
        let start = base_elem * elem_size;
        let end = start + plane_bytes;
        return Ok(Cow::Borrowed(&decoded[start..end]));
    }

    let mut out = Vec::with_capacity(plane_bytes);
    let y_stride_bytes = strides_elems[y_axis] * elem_size;
    let base_bytes = base_elem * elem_size;

    // Row-contiguous fast path when x is the innermost axis (stride 1), e.g. [t, y, lev, x].
    if x_axis == rank - 1 {
        let row_bytes = cw * elem_size;
        for ry in 0..ch {
            let row_start = base_bytes + ry * y_stride_bytes;
            out.extend_from_slice(&decoded[row_start..row_start + row_bytes]);
        }
        return Ok(Cow::Owned(out));
    }

    // General strided path for any arbitrary (y_axis, x_axis) layout, e.g. [t, y, x, band] or [x, y].
    let x_stride_bytes = strides_elems[x_axis] * elem_size;
    for ry in 0..ch {
        let row_base = base_bytes + ry * y_stride_bytes;
        for rx in 0..cw {
            let px_off = row_base + rx * x_stride_bytes;
            out.extend_from_slice(&decoded[px_off..px_off + elem_size]);
        }
    }
    Ok(Cow::Owned(out))
}

#[derive(Clone, Copy)]
struct ChunkBlockDims {
    tile_w: u32,
    tile_h: u32,
    valid_w: u32,
    valid_h: u32,
}

fn bytes_to_exact_int64_block(
    bytes: &[u8],
    dtype: SampleType,
    dims: ChunkBlockDims,
    exact_nodata: Option<&ExactInt64NodataList>,
    nodata_override: Option<f64>,
) -> ExactInt64Block {
    let ChunkBlockDims {
        tile_w,
        tile_h,
        valid_w,
        valid_h,
    } = dims;
    let total = (tile_w as usize) * (tile_h as usize);
    let data = match dtype {
        SampleType::Int64 => {
            let mut vals = Vec::with_capacity(total);
            for &c in bytes[..total * 8].as_chunks::<8>().0 {
                vals.push(i64::from_ne_bytes(c));
            }
            let nodata = match exact_nodata {
                Some(ExactInt64NodataList::I64(list)) => list.clone(),
                _ => Vec::new(),
            };
            let nodata_override = nodata_override.and_then(exact_i64_from_f64);
            ExactInt64BlockData::I64 {
                data: vals.into_boxed_slice(),
                nodata,
                nodata_override,
            }
        }
        SampleType::Uint64 => {
            let mut vals = Vec::with_capacity(total);
            for &c in bytes[..total * 8].as_chunks::<8>().0 {
                vals.push(u64::from_ne_bytes(c));
            }
            let nodata = match exact_nodata {
                Some(ExactInt64NodataList::U64(list)) => list.clone(),
                _ => Vec::new(),
            };
            let nodata_override = nodata_override.and_then(exact_u64_from_f64);
            ExactInt64BlockData::U64 {
                data: vals.into_boxed_slice(),
                nodata,
                nodata_override,
            }
        }
        _ => unreachable!("bytes_to_exact_int64_block called for non-int64/uint64 dtype"),
    };
    ExactInt64Block {
        data,
        width: valid_w,
        height: valid_h,
    }
}

/// CF §2.5.1 packed-unit `valid_min` / `valid_max` / `valid_range` filter applied at the
/// Zarr chunk decode boundary before `scale_factor` / `add_offset` (#1857).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ValidRangeFilter {
    pub min: Option<crate::select::ExactValidBound>,
    pub max: Option<crate::select::ExactValidBound>,
}

impl ValidRangeFilter {
    pub(crate) fn from_meta(meta: &ArrayMeta) -> Self {
        let (mut min, mut max) = crate::select::exact_valid_min_max(meta);
        // Quantize floating-point bounds to the packed sample precision so inclusive
        // endpoints (e.g. `0.1f32` widening to `0.10000000149_f64` against `valid_max: 0.1`)
        // are accepted while the next representable value is rejected (#1857).
        let quantize = |b: crate::select::ExactValidBound| match meta.dtype {
            SampleType::Float32 => {
                let f = b.as_f64();
                if f.is_finite() {
                    crate::select::ExactValidBound::Float(f64::from(f as f32))
                } else {
                    b
                }
            }
            SampleType::Float16 => {
                let f = b.as_f64();
                if f.is_finite() {
                    crate::select::ExactValidBound::Float(f64::from(
                        half::f16::from_f64(f).to_f32(),
                    ))
                } else {
                    b
                }
            }
            _ => b,
        };
        min = min.map(quantize);
        max = max.map(quantize);
        Self { min, max }
    }

    #[inline(always)]
    pub(crate) fn is_active(&self) -> bool {
        self.min.is_some() || self.max.is_some()
    }

    #[inline(always)]
    pub(crate) fn rejects_f64(&self, v: f64) -> bool {
        self.min.is_some_and(|lo| v < lo.as_f64()) || self.max.is_some_and(|hi| v > hi.as_f64())
    }

    #[inline(always)]
    pub(crate) fn rejects_i64(&self, v: i64) -> bool {
        let iv = i128::from(v);
        self.min.is_some_and(|lo| lo.int_is_below(iv))
            || self.max.is_some_and(|hi| hi.int_is_above(iv))
    }

    #[inline(always)]
    pub(crate) fn rejects_u64(&self, v: u64) -> bool {
        let iv = i128::from(v);
        self.min.is_some_and(|lo| lo.int_is_below(iv))
            || self.max.is_some_and(|hi| hi.int_is_above(iv))
    }
}

#[cfg(test)]
fn bytes_to_decoded_band(
    bytes: &[u8],
    dtype: SampleType,
    tile_w: u32,
    tile_h: u32,
    valid_w: u32,
    valid_h: u32,
    nodata: Option<f64>,
) -> DecodedBand {
    let nodata_slice: &[f64] = match nodata {
        Some(ref v) => std::slice::from_ref(v),
        None => &[],
    };
    bytes_to_decoded_band_with_exact_nodata(
        bytes,
        dtype,
        ChunkBlockDims {
            tile_w,
            tile_h,
            valid_w,
            valid_h,
        },
        nodata_slice,
        None,
        &[],
        ValidRangeFilter::default(),
    )
}

/// Convert native-endian C-order 2-D chunk bytes (stride `tile_w`, rows `tile_h`) into a
/// [`DecodedBand`] with exact edge dimensions `(valid_w, valid_h)` and accurate [`BlockStats`]
/// computed strictly over `0..valid_h, 0..valid_w`.
fn bytes_to_decoded_band_with_exact_nodata(
    bytes: &[u8],
    dtype: SampleType,
    dims: ChunkBlockDims,
    nodata_values: &[f64],
    exact_int64_nodata: Option<&ExactInt64NodataList>,
    complex_nodata: &[(f64, f64)],
    valid_range: ValidRangeFilter,
) -> DecodedBand {
    let ChunkBlockDims {
        tile_w,
        tile_h,
        valid_w,
        valid_h,
    } = dims;
    let tw = tile_w as usize;
    let th = tile_h as usize;
    let vw = valid_w as usize;
    let vh = valid_h as usize;
    let total = tw * th;

    let full_chunk = vw == tw && vh == th;
    let has_range = valid_range.is_active();

    match dtype {
        SampleType::Uint8 | SampleType::Bool => {
            let mut nd_count = 0usize;
            let mut nd0 = 0u8;
            for &v in nodata_values {
                if v.is_finite() && (0.0..=255.0).contains(&v) && v.fract() == 0.0 {
                    let u = v as u8;
                    if nd_count == 0 {
                        nd0 = u;
                        nd_count = 1;
                    } else if u != nd0 {
                        nd_count = 2;
                        break;
                    }
                }
            }
            if nd_count <= 1 && !has_range {
                let nd_u8 = (nd_count == 1).then_some(nd0);
                let data: Box<[u8]> = bytes[..total].into();
                let stats = compute_stats_u8(&data, tw, vw, vh, nd_u8);
                DecodedBand {
                    data: BandData::U8 { data, nodata: nd_u8 },
                    width: valid_w,
                    height: valid_h,
                    stats,
                }
            } else {
                // Multiple distinct u8 nodata sentinels or CF valid_min/valid_max:
                // promote to `F32` (lossless for u8) with all invalid values masked to `NaN`.
                let mut nd_u8s: Vec<u8> = Vec::new();
                for &v in nodata_values {
                    if v.is_finite() && (0.0..=255.0).contains(&v) && v.fract() == 0.0 {
                        let u = v as u8;
                        if !nd_u8s.contains(&u) {
                            nd_u8s.push(u);
                        }
                    }
                }
                let mut slab = AlignedF32Slab::new_uninit(total);
                for (d, &b) in slab.as_mut_slice().iter_mut().zip(&bytes[..total]) {
                    *d = if nd_u8s.contains(&b) || valid_range.rejects_f64(f64::from(b)) {
                        f32::NAN
                    } else {
                        f32::from(b)
                    };
                }
                let stats = compute_stats_f32(slab.as_slice(), tw, vw, vh);
                DecodedBand {
                    data: BandData::F32(slab),
                    width: valid_w,
                    height: valid_h,
                    stats,
                }
            }
        }
        SampleType::Uint16 => {
            let mut nd_count = 0usize;
            let mut nd0 = 0u16;
            for &v in nodata_values {
                if v.is_finite() && (0.0..=65535.0).contains(&v) && v.fract() == 0.0 {
                    let u = v as u16;
                    if nd_count == 0 {
                        nd0 = u;
                        nd_count = 1;
                    } else if u != nd0 {
                        nd_count = 2;
                        break;
                    }
                }
            }
            if nd_count <= 1 && !has_range {
                let nd_u16 = (nd_count == 1).then_some(nd0);
                let mut data = vec![0u16; total].into_boxed_slice();
                let stats = if full_chunk {
                    match nd_u16 {
                        None => {
                            let mut min_v = u16::MAX;
                            let mut max_v = 0u16;
                            for (d, c) in data.iter_mut().zip(bytes[..total * 2].chunks_exact(2)) {
                                let v = u16::from_ne_bytes([c[0], c[1]]);
                                *d = v;
                                min_v = min_v.min(v);
                                max_v = max_v.max(v);
                            }
                            if total == 0 {
                                BlockStats::ALL_NODATA
                            } else {
                                BlockStats {
                                    all_nodata: false,
                                    no_nodata: true,
                                    min: f32::from(min_v),
                                    max: f32::from(max_v),
                                }
                            }
                        }
                        Some(nd) => {
                            let mut min_v = u16::MAX;
                            let mut max_v = 0u16;
                            let mut nd_hits = 0u32;
                            for (d, c) in data.iter_mut().zip(bytes[..total * 2].chunks_exact(2)) {
                                let v = u16::from_ne_bytes([c[0], c[1]]);
                                *d = v;
                                let is_nd = v == nd;
                                nd_hits += u32::from(is_nd);
                                min_v = min_v.min(if is_nd { u16::MAX } else { v });
                                max_v = max_v.max(if is_nd { 0 } else { v });
                            }
                            if (nd_hits as usize) == total {
                                BlockStats::ALL_NODATA
                            } else {
                                BlockStats {
                                    all_nodata: false,
                                    no_nodata: nd_hits == 0,
                                    min: f32::from(min_v),
                                    max: f32::from(max_v),
                                }
                            }
                        }
                    }
                } else {
                    for (d, c) in data.iter_mut().zip(bytes[..total * 2].chunks_exact(2)) {
                        *d = u16::from_ne_bytes([c[0], c[1]]);
                    }
                    compute_stats_u16(&data, tw, vw, vh, nd_u16)
                };
                DecodedBand {
                    data: BandData::U16 { data, nodata: nd_u16 },
                    width: valid_w,
                    height: valid_h,
                    stats,
                }
            } else {
                // Multiple distinct u16 nodata sentinels: promote to `F32` (lossless for u16)
                // with all sentinels masked to `NaN`.
                let mut nd_u16s: Vec<u16> = Vec::new();
                for &v in nodata_values {
                    if v.is_finite() && (0.0..=65535.0).contains(&v) && v.fract() == 0.0 {
                        let u = v as u16;
                        if !nd_u16s.contains(&u) {
                            nd_u16s.push(u);
                        }
                    }
                }
                let mut slab = AlignedF32Slab::new_uninit(total);
                for (d, chunk) in slab
                    .as_mut_slice()
                    .iter_mut()
                    .zip(bytes[..total * 2].chunks_exact(2))
                {
                    let u = u16::from_ne_bytes([chunk[0], chunk[1]]);
                    *d = if nd_u16s.contains(&u) || valid_range.rejects_f64(f64::from(u)) {
                        f32::NAN
                    } else {
                        f32::from(u)
                    };
                }
                let stats = compute_stats_f32(slab.as_slice(), tw, vw, vh);
                DecodedBand {
                    data: BandData::F32(slab),
                    width: valid_w,
                    height: valid_h,
                    stats,
                }
            }
        }
        SampleType::Float32 | SampleType::Float16 | SampleType::Int8 | SampleType::Int16 => {
            let mut slab = AlignedF32Slab::new_uninit(total);
            let dst = slab.as_mut_slice();
            let mut nd_count = 0usize;
            let mut nd0 = 0.0f32;
            for &v in nodata_values {
                if !v.is_nan() {
                    let vf = v as f32;
                    if nd_count == 0 {
                        nd0 = vf;
                        nd_count = 1;
                    } else if vf != nd0 {
                        nd_count = 2;
                        break;
                    }
                }
            }
            let stats = match dtype {
                SampleType::Float32 if full_chunk && nd_count == 0 && !has_range => {
                    let mut min_v = f32::INFINITY;
                    let mut max_v = f32::NEG_INFINITY;
                    let mut nan_hits = 0u32;
                    for (d, c) in dst.iter_mut().zip(bytes[..total * 4].chunks_exact(4)) {
                        let v = f32::from_ne_bytes([c[0], c[1], c[2], c[3]]);
                        *d = v;
                        nan_hits += u32::from(v.is_nan());
                        min_v = if v < min_v { v } else { min_v };
                        max_v = if v > max_v { v } else { max_v };
                    }
                    if (nan_hits as usize) == total {
                        BlockStats::ALL_NODATA
                    } else {
                        BlockStats {
                            all_nodata: false,
                            no_nodata: nan_hits == 0,
                            min: min_v,
                            max: max_v,
                        }
                    }
                }
                SampleType::Float32 if full_chunk && nd_count == 1 && !has_range => {
                    let mut min_v = f32::INFINITY;
                    let mut max_v = f32::NEG_INFINITY;
                    let mut nd_hits = 0u32;
                    for (d, c) in dst.iter_mut().zip(bytes[..total * 4].chunks_exact(4)) {
                        let raw = f32::from_ne_bytes([c[0], c[1], c[2], c[3]]);
                        let is_nd = (raw == nd0) | raw.is_nan();
                        let v = if is_nd { f32::NAN } else { raw };
                        *d = v;
                        nd_hits += u32::from(is_nd);
                        min_v = if v < min_v { v } else { min_v };
                        max_v = if v > max_v { v } else { max_v };
                    }
                    if (nd_hits as usize) == total {
                        BlockStats::ALL_NODATA
                    } else {
                        BlockStats {
                            all_nodata: false,
                            no_nodata: nd_hits == 0,
                            min: min_v,
                            max: max_v,
                        }
                    }
                }
                SampleType::Int16 if full_chunk && nd_count == 0 && !has_range => {
                    let mut min_v = i16::MAX;
                    let mut max_v = i16::MIN;
                    for (d, c) in dst.iter_mut().zip(bytes[..total * 2].chunks_exact(2)) {
                        let raw = i16::from_ne_bytes([c[0], c[1]]);
                        *d = f32::from(raw);
                        min_v = min_v.min(raw);
                        max_v = max_v.max(raw);
                    }
                    if total == 0 {
                        BlockStats::ALL_NODATA
                    } else {
                        BlockStats {
                            all_nodata: false,
                            no_nodata: true,
                            min: f32::from(min_v),
                            max: f32::from(max_v),
                        }
                    }
                }
                SampleType::Int16 if full_chunk && nd_count == 1 && !has_range => {
                    let mut min_v = f32::INFINITY;
                    let mut max_v = f32::NEG_INFINITY;
                    let mut nd_hits = 0u32;
                    for (d, c) in dst.iter_mut().zip(bytes[..total * 2].chunks_exact(2)) {
                        let v = f32::from(i16::from_ne_bytes([c[0], c[1]]));
                        let is_nd = v == nd0;
                        let out = if is_nd { f32::NAN } else { v };
                        *d = out;
                        nd_hits += u32::from(is_nd);
                        min_v = if out < min_v { out } else { min_v };
                        max_v = if out > max_v { out } else { max_v };
                    }
                    if (nd_hits as usize) == total {
                        BlockStats::ALL_NODATA
                    } else {
                        BlockStats {
                            all_nodata: false,
                            no_nodata: nd_hits == 0,
                            min: min_v,
                            max: max_v,
                        }
                    }
                }
                SampleType::Int8 if full_chunk && nd_count == 0 && !has_range => {
                    let mut min_v = i8::MAX;
                    let mut max_v = i8::MIN;
                    for (d, &b) in dst.iter_mut().zip(&bytes[..total]) {
                        let raw = b as i8;
                        *d = f32::from(raw);
                        min_v = min_v.min(raw);
                        max_v = max_v.max(raw);
                    }
                    if total == 0 {
                        BlockStats::ALL_NODATA
                    } else {
                        BlockStats {
                            all_nodata: false,
                            no_nodata: true,
                            min: f32::from(min_v),
                            max: f32::from(max_v),
                        }
                    }
                }
                _ => {
                    let nd_f32s: Vec<f32> = nodata_values
                        .iter()
                        .filter(|v| !v.is_nan())
                        .map(|&v| v as f32)
                        .collect();
                    match dtype {
                        SampleType::Float32 => {
                            if nd_f32s.is_empty() && !has_range {
                                for (d, c) in dst.iter_mut().zip(bytes[..total * 4].chunks_exact(4)) {
                                    *d = f32::from_ne_bytes([c[0], c[1], c[2], c[3]]);
                                }
                            } else if nd_f32s.len() == 1 && !has_range {
                                let nd = nd_f32s[0];
                                for (d, c) in dst.iter_mut().zip(bytes[..total * 4].chunks_exact(4)) {
                                    let v = f32::from_ne_bytes([c[0], c[1], c[2], c[3]]);
                                    *d = if v == nd { f32::NAN } else { v };
                                }
                            } else {
                                for (d, c) in dst.iter_mut().zip(bytes[..total * 4].chunks_exact(4)) {
                                    let v = f32::from_ne_bytes([c[0], c[1], c[2], c[3]]);
                                    *d = if nd_f32s.contains(&v)
                                        || valid_range.rejects_f64(f64::from(v))
                                    {
                                        f32::NAN
                                    } else {
                                        v
                                    };
                                }
                            }
                        }
                        SampleType::Float16 => {
                            let nd_f16s: Vec<f32> = nodata_values
                                .iter()
                                .filter(|v| !v.is_nan())
                                .map(|&v| half::f16::from_f64(v).to_f32())
                                .collect();
                            for (d, c) in dst.iter_mut().zip(bytes[..total * 2].chunks_exact(2)) {
                                let v = half::f16::from_bits(u16::from_ne_bytes([c[0], c[1]])).to_f32();
                                *d = if nd_f16s.contains(&v)
                                    || valid_range.rejects_f64(f64::from(v))
                                {
                                    f32::NAN
                                } else {
                                    v
                                };
                            }
                        }
                        SampleType::Int8 => {
                            for (d, &b) in dst.iter_mut().zip(&bytes[..total]) {
                                let v = (b as i8) as f32;
                                *d = if nd_f32s.contains(&v)
                                    || valid_range.rejects_f64(f64::from(v))
                                {
                                    f32::NAN
                                } else {
                                    v
                                };
                            }
                        }
                        SampleType::Int16 => {
                            for (d, c) in dst.iter_mut().zip(bytes[..total * 2].chunks_exact(2)) {
                                let v = i16::from_ne_bytes([c[0], c[1]]) as f32;
                                *d = if nd_f32s.contains(&v)
                                    || valid_range.rejects_f64(f64::from(v))
                                {
                                    f32::NAN
                                } else {
                                    v
                                };
                            }
                        }
                        _ => unreachable!(),
                    }
                    compute_stats_f32(slab.as_slice(), tw, vw, vh)
                }
            };
            DecodedBand {
                data: BandData::F32(slab),
                width: valid_w,
                height: valid_h,
                stats,
            }
        }
        // Wide dtypes stay exact in `BandData::F64` (never truncated through `f32`).
        SampleType::Int32
        | SampleType::Uint32
        | SampleType::Int64
        | SampleType::Uint64
        | SampleType::Float64 => {
            let mut data = vec![0.0f64; total].into_boxed_slice();
            let mut nd_count = 0usize;
            let mut nd0 = 0.0f64;
            for &v in nodata_values {
                if !v.is_nan() {
                    if nd_count == 0 {
                        nd0 = v;
                        nd_count = 1;
                    } else if v != nd0 {
                        nd_count = 2;
                        break;
                    }
                }
            }
            let stats = match dtype {
                SampleType::Float64 if full_chunk && nd_count == 0 && !has_range => {
                    let mut min_v = f64::INFINITY;
                    let mut max_v = f64::NEG_INFINITY;
                    let mut has_nan = false;
                    let mut has_valid = false;
                    for (d, &c) in data.iter_mut().zip(bytes[..total * 8].as_chunks::<8>().0) {
                        let v = f64::from_ne_bytes(c);
                        *d = v;
                        let is_nan = v.is_nan();
                        has_nan |= is_nan;
                        has_valid |= !is_nan;
                        if v < min_v {
                            min_v = v;
                        }
                        if v > max_v {
                            max_v = v;
                        }
                    }
                    if !has_valid {
                        BlockStats::ALL_NODATA
                    } else {
                        BlockStats {
                            all_nodata: false,
                            no_nodata: !has_nan,
                            min: min_v as f32,
                            max: max_v as f32,
                        }
                    }
                }
                SampleType::Float64 if full_chunk && nd_count == 1 && !has_range => {
                    let mut min_v = f64::INFINITY;
                    let mut max_v = f64::NEG_INFINITY;
                    let mut has_nan = false;
                    let mut has_valid = false;
                    for (d, &c) in data.iter_mut().zip(bytes[..total * 8].as_chunks::<8>().0) {
                        let raw = f64::from_ne_bytes(c);
                        let is_nd = (raw == nd0) | raw.is_nan();
                        let v = if is_nd { f64::NAN } else { raw };
                        *d = v;
                        has_nan |= is_nd;
                        has_valid |= !is_nd;
                        if v < min_v {
                            min_v = v;
                        }
                        if v > max_v {
                            max_v = v;
                        }
                    }
                    if !has_valid {
                        BlockStats::ALL_NODATA
                    } else {
                        BlockStats {
                            all_nodata: false,
                            no_nodata: !has_nan,
                            min: min_v as f32,
                            max: max_v as f32,
                        }
                    }
                }
                _ => {
                    let nd_f64s: Vec<f64> = nodata_values
                        .iter()
                        .copied()
                        .filter(|v| !v.is_nan())
                        .collect();
                    match dtype {
                        SampleType::Int32 => {
                            for (d, c) in data.iter_mut().zip(bytes[..total * 4].chunks_exact(4)) {
                                let v = i32::from_ne_bytes([c[0], c[1], c[2], c[3]]) as f64;
                                *d = if nd_f64s.contains(&v) || valid_range.rejects_f64(v) {
                                    f64::NAN
                                } else {
                                    v
                                };
                            }
                        }
                        SampleType::Uint32 => {
                            for (d, c) in data.iter_mut().zip(bytes[..total * 4].chunks_exact(4)) {
                                let v = u32::from_ne_bytes([c[0], c[1], c[2], c[3]]) as f64;
                                *d = if nd_f64s.contains(&v) || valid_range.rejects_f64(v) {
                                    f64::NAN
                                } else {
                                    v
                                };
                            }
                        }
                        SampleType::Int64 => {
                            let nd_i64s: Vec<i64> = match exact_int64_nodata {
                                Some(ExactInt64NodataList::I64(list)) => list.clone(),
                                _ => nd_f64s
                                    .iter()
                                    .copied()
                                    .filter_map(exact_i64_from_f64)
                                    .collect(),
                            };
                            for (d, &c) in data.iter_mut().zip(bytes[..total * 8].as_chunks::<8>().0) {
                                let raw = i64::from_ne_bytes(c);
                                *d = if nd_i64s.contains(&raw) || valid_range.rejects_i64(raw) {
                                    f64::NAN
                                } else {
                                    raw as f64
                                };
                            }
                        }
                        SampleType::Uint64 => {
                            let nd_u64s: Vec<u64> = match exact_int64_nodata {
                                Some(ExactInt64NodataList::U64(list)) => list.clone(),
                                _ => nd_f64s
                                    .iter()
                                    .copied()
                                    .filter_map(exact_u64_from_f64)
                                    .collect(),
                            };
                            for (d, &c) in data.iter_mut().zip(bytes[..total * 8].as_chunks::<8>().0) {
                                let raw = u64::from_ne_bytes(c);
                                *d = if nd_u64s.contains(&raw) || valid_range.rejects_u64(raw) {
                                    f64::NAN
                                } else {
                                    raw as f64
                                };
                            }
                        }
                        SampleType::Float64 => {
                            for (d, &c) in data.iter_mut().zip(bytes[..total * 8].as_chunks::<8>().0) {
                                let v = f64::from_ne_bytes(c);
                                *d = if nd_f64s.contains(&v) || valid_range.rejects_f64(v) {
                                    f64::NAN
                                } else {
                                    v
                                };
                            }
                        }
                        _ => unreachable!(),
                    }
                    compute_stats_f64(&data, tw, vw, vh)
                }
            };
            DecodedBand {
                data: BandData::F64(data),
                width: valid_w,
                height: valid_h,
                stats,
            }
        }
        SampleType::CInt16 | SampleType::CFloat32 => {
            let mut re_slab = AlignedF32Slab::new_uninit(total);
            let mut im_slab = AlignedF32Slab::new_uninit(total);
            let re_dst = re_slab.as_mut_slice();
            let im_dst = im_slab.as_mut_slice();
            let nd_f32s: Vec<f32> = nodata_values
                .iter()
                .filter(|v| !v.is_nan())
                .map(|&v| v as f32)
                .collect();
            match dtype {
                SampleType::CFloat32 => {
                    for ((r_slot, i_slot), c) in re_dst
                        .iter_mut()
                        .zip(im_dst.iter_mut())
                        .zip(bytes[..total * 8].chunks_exact(8))
                    {
                        let rv = f32::from_ne_bytes([c[0], c[1], c[2], c[3]]);
                        let iv = f32::from_ne_bytes([c[4], c[5], c[6], c[7]]);
                        if !rv.is_finite()
                            || !iv.is_finite()
                            || nd_f32s.iter().any(|&nd| rv == nd && (iv == 0.0 || iv == nd))
                            || complex_nodata.iter().any(|&(nr, ni)| {
                                !nr.is_nan() && !ni.is_nan() && rv == (nr as f32) && iv == (ni as f32)
                            })
                        {
                            *r_slot = f32::NAN;
                            *i_slot = f32::NAN;
                        } else {
                            *r_slot = rv;
                            *i_slot = iv;
                        }
                    }
                }
                SampleType::CInt16 => {
                    for ((r_slot, i_slot), c) in re_dst
                        .iter_mut()
                        .zip(im_dst.iter_mut())
                        .zip(bytes[..total * 4].chunks_exact(4))
                    {
                        let rv = i16::from_ne_bytes([c[0], c[1]]) as f32;
                        let iv = i16::from_ne_bytes([c[2], c[3]]) as f32;
                        if nd_f32s.iter().any(|&nd| rv == nd && (iv == 0.0 || iv == nd))
                            || complex_nodata.iter().any(|&(nr, ni)| {
                                !nr.is_nan() && !ni.is_nan() && rv == (nr as f32) && iv == (ni as f32)
                            })
                        {
                            *r_slot = f32::NAN;
                            *i_slot = f32::NAN;
                        } else {
                            *r_slot = rv;
                            *i_slot = iv;
                        }
                    }
                }
                _ => unreachable!(),
            }
            let stats = compute_stats_complex_f32(re_slab.as_slice(), im_slab.as_slice(), tw, vw, vh);
            DecodedBand {
                data: BandData::ComplexF32 {
                    re: re_slab,
                    im: im_slab,
                },
                width: valid_w,
                height: valid_h,
                stats,
            }
        }
        SampleType::CInt32 | SampleType::CFloat64 => {
            let mut re_vec = Vec::with_capacity(total);
            let mut im_vec = Vec::with_capacity(total);
            let nd_f64s: Vec<f64> = nodata_values
                .iter()
                .copied()
                .filter(|v| !v.is_nan())
                .collect();
            match dtype {
                SampleType::CFloat64 => {
                    for &[re_b, im_b] in bytes[..total * 16].as_chunks::<8>().0.as_chunks::<2>().0 {
                        let rv = f64::from_ne_bytes(re_b);
                        let iv = f64::from_ne_bytes(im_b);
                        if !rv.is_finite()
                            || !iv.is_finite()
                            || nd_f64s.iter().any(|&nd| rv == nd && (iv == 0.0 || iv == nd))
                            || complex_nodata
                                .iter()
                                .any(|&(nr, ni)| !nr.is_nan() && !ni.is_nan() && rv == nr && iv == ni)
                        {
                            re_vec.push(f64::NAN);
                            im_vec.push(f64::NAN);
                        } else {
                            re_vec.push(rv);
                            im_vec.push(iv);
                        }
                    }
                }
                SampleType::CInt32 => {
                    for &[re_b, im_b] in bytes[..total * 8].as_chunks::<4>().0.as_chunks::<2>().0 {
                        let rv = f64::from(i32::from_ne_bytes(re_b));
                        let iv = f64::from(i32::from_ne_bytes(im_b));
                        if nd_f64s.iter().any(|&nd| rv == nd && (iv == 0.0 || iv == nd))
                            || complex_nodata
                                .iter()
                                .any(|&(nr, ni)| !nr.is_nan() && !ni.is_nan() && rv == nr && iv == ni)
                        {
                            re_vec.push(f64::NAN);
                            im_vec.push(f64::NAN);
                        } else {
                            re_vec.push(rv);
                            im_vec.push(iv);
                        }
                    }
                }
                _ => unreachable!(),
            }
            let re = re_vec.into_boxed_slice();
            let im = im_vec.into_boxed_slice();
            let stats = compute_stats_complex_f64(&re, &im, tw, vw, vh);
            DecodedBand {
                data: BandData::ComplexF64 { re, im },
                width: valid_w,
                height: valid_h,
                stats,
            }
        }
        SampleType::Uint1 | SampleType::Uint4 | SampleType::Uint12 => {
            unreachable!("Zarr stores never produce bit-packed TIFF sample types")
        }
    }
}

fn compute_stats_u8(data: &[u8], stride: usize, vw: usize, vh: usize, nd: Option<u8>) -> BlockStats {
    if vw == 0 || vh == 0 {
        return BlockStats::ALL_NODATA;
    }
    match nd {
        None => {
            let mut min_v = u8::MAX;
            let mut max_v = 0u8;
            for r in 0..vh {
                for &v in &data[r * stride..r * stride + vw] {
                    min_v = min_v.min(v);
                    max_v = max_v.max(v);
                }
            }
            BlockStats {
                all_nodata: false,
                no_nodata: true,
                min: f32::from(min_v),
                max: f32::from(max_v),
            }
        }
        Some(nd_val) => {
            let mut min_v = u8::MAX;
            let mut max_v = 0u8;
            let mut has_nd = false;
            let mut has_valid = false;
            for r in 0..vh {
                for &v in &data[r * stride..r * stride + vw] {
                    let is_nd = v == nd_val;
                    has_nd |= is_nd;
                    has_valid |= !is_nd;
                    min_v = min_v.min(if is_nd { u8::MAX } else { v });
                    max_v = max_v.max(if is_nd { 0 } else { v });
                }
            }
            if !has_valid {
                BlockStats::ALL_NODATA
            } else {
                BlockStats {
                    all_nodata: false,
                    no_nodata: !has_nd,
                    min: f32::from(min_v),
                    max: f32::from(max_v),
                }
            }
        }
    }
}

fn compute_stats_u16(
    data: &[u16],
    stride: usize,
    vw: usize,
    vh: usize,
    nd: Option<u16>,
) -> BlockStats {
    if vw == 0 || vh == 0 {
        return BlockStats::ALL_NODATA;
    }
    match nd {
        None => {
            let mut min_v = u16::MAX;
            let mut max_v = 0u16;
            for r in 0..vh {
                for &v in &data[r * stride..r * stride + vw] {
                    min_v = min_v.min(v);
                    max_v = max_v.max(v);
                }
            }
            BlockStats {
                all_nodata: false,
                no_nodata: true,
                min: f32::from(min_v),
                max: f32::from(max_v),
            }
        }
        Some(nd_val) => {
            let mut min_v = u16::MAX;
            let mut max_v = 0u16;
            let mut has_nd = false;
            let mut has_valid = false;
            for r in 0..vh {
                for &v in &data[r * stride..r * stride + vw] {
                    let is_nd = v == nd_val;
                    has_nd |= is_nd;
                    has_valid |= !is_nd;
                    min_v = min_v.min(if is_nd { u16::MAX } else { v });
                    max_v = max_v.max(if is_nd { 0 } else { v });
                }
            }
            if !has_valid {
                BlockStats::ALL_NODATA
            } else {
                BlockStats {
                    all_nodata: false,
                    no_nodata: !has_nd,
                    min: f32::from(min_v),
                    max: f32::from(max_v),
                }
            }
        }
    }
}

fn compute_stats_f32(data: &[f32], stride: usize, vw: usize, vh: usize) -> BlockStats {
    let mut has_valid = false;
    let mut has_nan = false;
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    for r in 0..vh {
        for &v in &data[r * stride..r * stride + vw] {
            let is_nan = v.is_nan();
            has_nan |= is_nan;
            has_valid |= !is_nan;
            if v < min {
                min = v;
            }
            if v > max {
                max = v;
            }
        }
    }
    if !has_valid {
        BlockStats::ALL_NODATA
    } else {
        BlockStats {
            all_nodata: false,
            no_nodata: !has_nan,
            min,
            max,
        }
    }
}

fn compute_stats_complex_f32(
    re: &[f32],
    im: &[f32],
    stride: usize,
    vw: usize,
    vh: usize,
) -> BlockStats {
    let mut all_nodata = true;
    let mut no_nodata = true;
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    for r in 0..vh {
        let off = r * stride;
        for c in 0..vw {
            let rv = re[off + c];
            let iv = im[off + c];
            if !rv.is_finite() || !iv.is_finite() {
                no_nodata = false;
            } else {
                all_nodata = false;
                let amp = rv.hypot(iv);
                if amp < min {
                    min = amp;
                }
                if amp > max {
                    max = amp;
                }
            }
        }
    }
    if all_nodata {
        BlockStats::ALL_NODATA
    } else {
        BlockStats {
            all_nodata,
            no_nodata,
            min,
            max,
        }
    }
}

fn compute_stats_complex_f64(
    re: &[f64],
    im: &[f64],
    stride: usize,
    vw: usize,
    vh: usize,
) -> BlockStats {
    let mut all_nodata = true;
    let mut no_nodata = true;
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    for r in 0..vh {
        let off = r * stride;
        for c in 0..vw {
            let rv = re[off + c];
            let iv = im[off + c];
            if !rv.is_finite() || !iv.is_finite() {
                no_nodata = false;
            } else {
                all_nodata = false;
                let amp = rv.hypot(iv);
                if amp < min {
                    min = amp;
                }
                if amp > max {
                    max = amp;
                }
            }
        }
    }
    if all_nodata {
        BlockStats::ALL_NODATA
    } else {
        BlockStats {
            all_nodata,
            no_nodata,
            min: (min as f32).clamp(f32::MIN, f32::MAX),
            max: (max as f32).clamp(f32::MIN, f32::MAX),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ChunkKeyEncoding, Endianness, MemoryStore, ZarrVersion};

    fn make_2d_meta(h: u64, w: u64, ch: u64, cw: u64, dtype: SampleType, fill: Option<f64>) -> ArrayMeta {
        ArrayMeta {
            version: ZarrVersion::V3,
            shape: vec![h, w],
            chunk_shape: vec![ch, cw],
            dtype,
            string_dtype: None,
            endianness: Endianness::Little,
            fill_value: fill,
            fill_value_typed: None,
            codecs: vec![],
            chunk_key: ChunkKeyEncoding::Default { separator: '/' },
            dimension_names: Some(vec![Some("y".into()), Some("x".into())]),
            attributes: Default::default(),
            unreadable: None,
            cf_unsigned: false,
        }
    }

    fn window_reference_zstd_chunk(byte: u8, decoded_bytes: u32) -> Vec<u8> {
        const BLOCK_BYTES: u32 = 128 * 1024;
        // A single-segment Zstd frame with a four-byte content size and run-length blocks.
        let mut encoded = vec![0x28, 0xb5, 0x2f, 0xfd, 0xa0];
        encoded.extend_from_slice(&decoded_bytes.to_le_bytes());
        let block_count = decoded_bytes / BLOCK_BYTES;
        for block in 1..=block_count {
            let header = (BLOCK_BYTES << 3) | 0b10 | u32::from(block == block_count);
            encoded.extend_from_slice(&header.to_le_bytes()[..3]);
            encoded.push(byte);
        }
        encoded
    }

    #[tokio::test]
    async fn window_read_matches_serial_reference() {
        use serde_json::json;

        let _test = crate::decode_pool::TEST_LOCK.lock().await;

        const CHUNK_SIDE: u32 = 512;
        const ARRAY_SIDE: u32 = 4 * CHUNK_SIDE;
        const MISSING_SLOT: usize = 5;
        const CORRUPT_SLOT: usize = 11;

        let bytes_codec = json!({"name": "bytes", "configuration": {"endian": "little"}});
        let chunk_codecs = json!([bytes_codec, {"name": "zstd", "configuration": {"level": 3}}]);
        let make_meta = |chunk_side, codecs| {
            ArrayMeta::from_v3_value(&json!({
                "zarr_format": 3,
                "node_type": "array",
                "shape": [ARRAY_SIDE, ARRAY_SIDE],
                "data_type": "float32",
                "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [chunk_side, chunk_side]}},
                "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                "dimension_names": ["y", "x"],
                "fill_value": -9999.0,
                "attributes": {"_FillValue": -9999.0},
                "codecs": codecs,
            }))
            .unwrap()
        };
        let inner_meta = make_meta(CHUNK_SIDE, chunk_codecs.clone());
        let sharded_meta = make_meta(
            ARRAY_SIDE,
            json!([{
                "name": "sharding_indexed",
                "configuration": {
                    "chunk_shape": [CHUNK_SIDE, CHUNK_SIDE],
                    "codecs": chunk_codecs,
                    "index_codecs": [bytes_codec],
                    "index_location": "end",
                }
            }]),
        );

        let mut payloads = Vec::new();
        let mut reference = Vec::new();
        let mut keys = Vec::new();
        for slot in 0..16 {
            let key = format!(
                "arr/{}",
                inner_meta.chunk_key(&[(slot / 4) as u64, (slot % 4) as u64])
            );
            let raw = (slot != MISSING_SLOT).then(|| {
                window_reference_zstd_chunk(0x40 + slot as u8, 4 * CHUNK_SIDE * CHUNK_SIDE)
            });
            reference.push(raw.as_ref().map(|raw| {
                let bytes = decode_chunk_bytes(&inner_meta, raw, &key).unwrap();
                bytes_to_decoded_band(
                    &bytes,
                    SampleType::Float32,
                    CHUNK_SIDE,
                    CHUNK_SIDE,
                    CHUNK_SIDE,
                    CHUNK_SIDE,
                    inner_meta.effective_nodata(),
                )
            }));
            payloads.push(raw);
            keys.push(key);
        }

        let make_store = |sharded: bool, payloads: &[Option<Vec<u8>>]| {
            let mut store = MemoryStore::new();
            if sharded {
                let mut shard = Vec::new();
                let mut index = Vec::new();
                for raw in payloads {
                    let (offset, len) = match raw {
                        Some(raw) => (shard.len() as u64, raw.len() as u64),
                        None => (u64::MAX, u64::MAX),
                    };
                    index.extend_from_slice(&offset.to_le_bytes());
                    index.extend_from_slice(&len.to_le_bytes());
                    if let Some(raw) = raw {
                        shard.extend_from_slice(raw);
                    }
                }
                shard.extend_from_slice(&index);
                store.insert(format!("arr/{}", sharded_meta.chunk_key(&[0, 0])), shard);
            } else {
                for (key, raw) in keys.iter().zip(payloads) {
                    if let Some(raw) = raw {
                        store.insert(key, raw.clone());
                    }
                }
            }
            store
        };

        let mut damaged = payloads.clone();
        damaged[CORRUPT_SLOT] = Some(vec![0]);
        for (meta, sharded, expected_error) in [
            (
                &inner_meta,
                false,
                r#"codec "zstd" failed on chunk "arr/c/2/3": zstd decompression failed: truncated zstd frame"#,
            ),
            (
                &sharded_meta,
                true,
                r#"codec "zstd" failed on chunk "arr/c/0/0#[2, 3]": zstd decompression failed: truncated zstd frame"#,
            ),
        ] {
            let store = make_store(sharded, &payloads);
            let window = read_chunk_window(&store, "arr", meta, 0, 0, ARRAY_SIDE, ARRAY_SIDE)
                .await
                .unwrap();
            assert_eq!(window.blocks.len(), reference.len());
            for (actual, expected) in window.blocks.iter().zip(&reference) {
                let Some(expected) = expected else {
                    assert!(actual.is_none());
                    continue;
                };
                let actual = actual.as_ref().unwrap();
                assert_eq!(actual.data.as_f32_slice(), expected.data.as_f32_slice());
                assert_eq!(
                    (actual.width, actual.height),
                    (expected.width, expected.height)
                );
                assert_eq!(actual.stats.no_nodata, expected.stats.no_nodata);
                assert_eq!(actual.stats.all_nodata, expected.stats.all_nodata);
                assert_eq!(actual.stats.min, expected.stats.min);
                assert_eq!(actual.stats.max, expected.stats.max);
            }

            let store = make_store(sharded, &damaged);
            let error = read_chunk_window(&store, "arr", meta, 0, 0, ARRAY_SIDE, ARRAY_SIDE)
                .await
                .unwrap_err();
            assert_eq!(error.to_string(), expected_error);
        }
    }

    #[tokio::test]
    async fn edge_chunk_returns_truncated_dims_and_exact_stats() {
        // 10x10 array with 8x8 chunks -> chunk (1,1) has valid dims (2, 2)
        let meta = make_2d_meta(10, 10, 8, 8, SampleType::Float32, Some(f64::NAN));
        let mut store = MemoryStore::new();
        let mut chunk = vec![999.0f32; 64]; // overhang sentinel must NOT pollute stats
        chunk[0] = 10.0;
        chunk[1] = 20.0;
        chunk[8] = 30.0;
        chunk[9] = f32::NAN;
        let bytes: Vec<u8> = chunk.iter().flat_map(|v| v.to_le_bytes()).collect();
        store.insert("arr/c/1/1", bytes);

        let wb = read_chunk_window(&store, "arr", &meta, 8, 8, 10, 10).await.unwrap();
        assert_eq!(wb.blocks.len(), 1);
        let blk = wb.blocks[0].as_ref().unwrap();
        assert_eq!((blk.width, blk.height), (2, 2));
        assert!(!blk.stats.all_nodata);
        assert!(!blk.stats.no_nodata);
        assert_eq!(blk.stats.min, 10.0);
        assert_eq!(blk.stats.max, 30.0);

        let refs = wb.block_refs();
        let src = wb.as_band_source(&refs);
        assert_eq!(src.sample_checked(8, 8), 10.0);
        assert_eq!(src.sample_checked(9, 8), 20.0);
        assert_eq!(src.sample_checked(8, 9), 30.0);
        assert!(src.sample_checked(9, 9).is_nan());
        assert!(src.sample_checked(10, 8).is_nan()); // out of array bounds
    }

    #[tokio::test]
    async fn missing_chunk_with_no_fill_value_is_error() {
        let meta = make_2d_meta(16, 16, 8, 8, SampleType::Float32, None);
        let store = MemoryStore::new();
        let err = read_chunk_window(&store, "arr", &meta, 0, 0, 8, 8)
            .await
            .expect_err("expected MissingChunk");
        assert!(matches!(err, ZarrError::MissingChunk { .. }), "{err}");
    }

    #[tokio::test]
    async fn wide_dtype_int32_stays_exact_in_f64_band_data() {
        let mut meta = make_2d_meta(4, 4, 4, 4, SampleType::Int32, Some(-9999.0));
        meta.attributes
            .insert("_FillValue".into(), serde_json::json!(-9999.0));
        let mut store = MemoryStore::new();
        // Value > 2^24 that would lose precision if cast through f32!
        let exact_val: i32 = 16_777_217;
        let mut vals = [exact_val; 16];
        vals[0] = -9999;
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        store.insert("wide/c/0/0", bytes);

        let wb = read_chunk_window(&store, "wide", &meta, 0, 0, 4, 4).await.unwrap();
        let blk = wb.blocks[0].as_ref().unwrap();
        assert!(matches!(blk.data, BandData::F64(_)));
        let refs = wb.block_refs();
        let src = wb.as_band_source(&refs);
        assert!(src.sample_f64_checked(0, 0).is_nan());
        assert_eq!(src.sample_f64_checked(1, 0), exact_val as f64);
    }

    #[tokio::test]
    async fn caps_refuse_oversized_fanout_before_first_fetch() {
        // 1024x1024 array with 16x16 chunks = 64x64 = 4096 chunks
        let meta = make_2d_meta(1024, 1024, 16, 16, SampleType::Float32, Some(f64::NAN));
        let store = MemoryStore::new();
        let caps = ZarrCaps {
            max_chunks_per_request: 16,
            max_decoded_window_bytes: 1024 * 1024,
            ..ZarrCaps::default()
        };
        let err = ChunkWindowRequest::new("arr", &meta, 0, 0, 1024, 1024)
            .with_concurrency(4)
            .with_caps(caps)
            .read_chunk_window(&store)
            .await
            .expect_err("expected CapExceeded");
        assert!(
            matches!(err, ZarrError::CapExceeded { computed: 4096, cap: 16, .. }),
            "{err}"
        );
        assert_eq!(
            store.get_count(),
            0,
            "cap refusal must happen before any upstream GET"
        );
    }

    #[tokio::test]
    async fn float16_fill_value_quantizes_to_binary16() {
        // CF _FillValue = -9999.0 quantizes to -10000.0 (0xF0E2) in IEEE-754 binary16.
        let mut meta = make_2d_meta(4, 4, 4, 4, SampleType::Float16, Some(-9999.0));
        meta.attributes
            .insert("_FillValue".into(), serde_json::json!(-9999.0));
        let mut store = MemoryStore::new();
        let mut bits = [0x4900u16; 16]; // 10.0 in binary16
        bits[0] = 0xF0E2; // -10000.0 in binary16 (nearest f16 to -9999.0)
        let bytes: Vec<u8> = bits.iter().flat_map(|v| v.to_le_bytes()).collect();
        store.insert("f16/c/0/0", bytes);

        let wb = read_chunk_window(&store, "f16", &meta, 0, 0, 4, 4).await.unwrap();
        let refs = wb.block_refs();
        let src = wb.as_band_source(&refs);
        assert!(src.sample_checked(0, 0).is_nan(), "binary16 -10000.0 must match fill_value -9999.0");
        assert_eq!(src.sample_checked(1, 0), 10.0);
    }

    #[tokio::test]
    async fn temporal_window_fetches_unique_chunks_once_handles_scale_and_enforces_caps() {
        use crate::temporal::{TrendUnit, normalize_temporal_slices};
        use crate::{CfCalendar, CfTimeUnits};

        // 36 monthly slices chunked as [12, 4, 4] -> exactly 3 unique chunks total!
        let mut attrs = std::collections::BTreeMap::new();
        attrs.insert("scale_factor".into(), serde_json::json!(0.1));
        attrs.insert("add_offset".into(), serde_json::json!(273.15));
        let meta = ArrayMeta {
            version: crate::ZarrVersion::V3,
            shape: vec![36, 4, 4],
            chunk_shape: vec![12, 4, 4],
            dtype: SampleType::Float64,
            string_dtype: None,
            endianness: crate::Endianness::Little,
            fill_value: Some(f64::NAN),
            fill_value_typed: None,
            codecs: vec![],
            chunk_key: crate::ChunkKeyEncoding::Default { separator: '/' },
            dimension_names: Some(vec![Some("time".into()), Some("y".into()), Some("x".into())]),
            attributes: attrs,
            unreadable: None,
            cf_unsigned: false,
        };
        let dims = arrange_dims(&meta).unwrap();

        let mut store = MemoryStore::new();
        for tz in 0..3usize {
            let mut vals = Vec::with_capacity(12 * 4 * 4);
            for lz in 0..12usize {
                let m = tz * 12 + lz;
                let t_yr = (m as f64) / 12.0;
                for r in 0..4usize {
                    for c in 0..4usize {
                        // Raw value unscaled by scale_factor=0.1, add_offset=273.15:
                        // physical y = 10.0 + 0.25 * t_yr (+ 1.5 * sin(2*pi*m/12) orthogonal over exact whole years!)
                        let phys = if r == 0 && c == 0 && matches!(m % 12, 0 | 1 | 11) {
                            f64::NAN
                        } else {
                            // Orthogonal 1-yr harmonic on (r==1) vs pure linear on others
                            let seasonal = if r == 1 {
                                1.5 * (2.0 * std::f64::consts::PI * (m as f64) / 12.0).sin()
                            } else {
                                0.0
                            };
                            10.0 + 0.25 * t_yr + seasonal
                        };
                        let raw = if phys.is_nan() {
                            f64::NAN
                        } else {
                            (phys - 273.15) / 0.1
                        };
                        vals.push(raw);
                    }
                }
            }
            let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            store.insert(format!("var/c/{tz}/0/0"), bytes);
        }

        let cf = CfTimeUnits {
            step_seconds: 86400.0,
            ref_days: 0,
            ref_sec_of_day: 0,
            calendar: CfCalendar::Days360,
        };
        let raw_slices: Vec<(usize, f64)> = (0..36).map(|m| (m, (m as f64) * 30.0)).collect();
        let slices = normalize_temporal_slices(&raw_slices, TrendUnit::Year, Some(&cf)).unwrap();

        // 1. Cap enforcement stops BEFORE any GET!
        let small_caps = ZarrCaps {
            max_chunks_per_request: 2,
            max_decoded_window_bytes: 1024 * 1024,
            ..ZarrCaps::default()
        };
        let err = read_temporal_window_with_caps(
            &store,
            &TemporalWindowRequest::new(
                "var",
                &meta,
                &dims,
                TemporalOp::TrendSlope,
                &slices,
                PixelWindow::new(0..4, 0..4).unwrap(),
            )
            .with_concurrency(4)
            .with_caps(small_caps)
            .with_unscale(true),
        )
        .await
        .expect_err("3 time chunks exceed cap=2");
        assert!(matches!(err, ZarrError::CapExceeded { computed: 3, cap: 2, .. }));
        assert_eq!(store.get_count(), 0, "cap refusal must not fetch chunks");

        // 2. Full 36-step temporal reduction reads ONLY 3 unique chunks total and yields F64 slope!
        let wb = read_temporal_window_with_caps(
            &store,
            &TemporalWindowRequest::new(
                "var",
                &meta,
                &dims,
                TemporalOp::TrendSlope,
                &slices,
                PixelWindow::new(0..4, 0..4).unwrap(),
            )
            .with_concurrency(4)
            .with_unscale(true),
        )
        .await
        .unwrap();
        assert_eq!(store.get_count(), 3, "must read each (tz, ty, tx) chunk exactly once");
        assert!(wb.scale_offset.is_none(), "scale_offset must not be reapplied downstream");
        let refs = wb.block_refs();
        let src = wb.as_band_source(&refs);
        // Pixel (2, 0): pure linear 0.25/yr; pixel (0, 0) has winter NaN gaps; pixel (0, 1) has sinusoid.
        assert!((src.sample_f64_checked(2, 0) - 0.25).abs() < 1e-12);
        assert!((src.sample_f64_checked(0, 0) - 0.25).abs() < 1e-12);
        // Harmonic at full integer years has slight residual covariance with t -> exact analytical slope match check:
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        let tm = 35.0 / 24.0;
        for m in 0..36 {
            let t = (m as f64) / 12.0;
            let y = 10.0 + 0.25 * t + 1.5 * (2.0 * std::f64::consts::PI * (m as f64) / 12.0).sin();
            num += (t - tm) * y;
            den += (t - tm) * (t - tm);
        }
        assert!((src.sample_f64_checked(0, 1) - (num / den)).abs() < 1e-12);
    }

    #[tokio::test]
    async fn reads_4d_non_unit_chunks_and_5d_sharded_and_non_canonical_axes() {
        // 1. 4-D [time=3, level=3, y=5, x=6] with chunks=[2, 2, 4, 4] (non-unit non-spatial & edge truncation)
        let meta4 = ArrayMeta {
            version: ZarrVersion::V3,
            shape: vec![3, 3, 5, 6],
            chunk_shape: vec![2, 2, 4, 4],
            dtype: SampleType::Float32,
            string_dtype: None,
            endianness: Endianness::Little,
            fill_value: Some(f64::NAN),
            fill_value_typed: None,
            codecs: vec![],
            chunk_key: ChunkKeyEncoding::Default { separator: '/' },
            dimension_names: Some(vec![
                Some("time".into()),
                Some("level".into()),
                Some("y".into()),
                Some("x".into()),
            ]),
            attributes: Default::default(),
            unreadable: None,
            cf_unsigned: false,
        };
        let dims4 = arrange_dims(&meta4).unwrap();
        let mut store4 = MemoryStore::new();
        for ct in 0..2u64 {
            for cl in 0..2u64 {
                for cy in 0..2u64 {
                    for cx in 0..2u64 {
                        let mut buf = Vec::with_capacity(2 * 2 * 4 * 4 * 4);
                        for lt in 0..2u64 {
                            let gt = ct * 2 + lt;
                            for ll in 0..2u64 {
                                let gl = cl * 2 + ll;
                                for ly in 0..4u64 {
                                    let gy = cy * 4 + ly;
                                    for lx in 0..4u64 {
                                        let gx = cx * 4 + lx;
                                        let val = (gt * 1000 + gl * 100 + gy * 10 + gx) as f32;
                                        buf.extend_from_slice(&val.to_le_bytes());
                                    }
                                }
                            }
                        }
                        store4.insert(format!("t/c/{ct}/{cl}/{cy}/{cx}"), buf);
                    }
                }
            }
        }
        let wb4 = ChunkWindowRequest::new("t", &meta4, 0, 0, 6, 5)
            .with_slices(&dims4, &[(0, 2), (1, 1)])
            .with_concurrency(4)
            .read_chunk_window(&store4)
            .await
            .unwrap();
        let refs4 = wb4.block_refs();
        let src4 = wb4.as_band_source(&refs4);
        assert_eq!(src4.sample_checked(5, 4), 2145.0);
        assert_eq!(src4.sample_checked(0, 0), 2100.0);

        // 2. Non-canonical 4-D [time=2, y=3, x=4, level=2] (y_axis=1, x_axis=2, non_spatial=[0,3])
        let meta_nc = ArrayMeta {
            version: ZarrVersion::V2,
            shape: vec![2, 3, 4, 2],
            chunk_shape: vec![2, 3, 4, 2],
            dtype: SampleType::Int64,
            string_dtype: None,
            endianness: Endianness::Little,
            fill_value: None,
            fill_value_typed: None,
            codecs: vec![],
            chunk_key: ChunkKeyEncoding::V2 { separator: '.' },
            dimension_names: Some(vec![
                Some("time".into()),
                Some("lat".into()),
                Some("lon".into()),
                Some("level".into()),
            ]),
            attributes: Default::default(),
            unreadable: None,
            cf_unsigned: false,
        };
        let dims_nc = arrange_dims(&meta_nc).unwrap();
        assert!(!dims_nc.is_canonical());
        assert_eq!((dims_nc.y_axis, dims_nc.x_axis), (1, 2));
        let mut store_nc = MemoryStore::new();
        let mut nc_bytes = Vec::new();
        for t in 0..2i64 {
            for y in 0..3i64 {
                for x in 0..4i64 {
                    for l in 0..2i64 {
                        let v = 10_000_000_000i64 + t * 1000 + l * 100 + y * 10 + x;
                        nc_bytes.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
        }
        store_nc.insert("nc/0.0.0.0", nc_bytes);
        let wb_nc = ChunkWindowRequest::new("nc", &meta_nc, 0, 0, 4, 3)
            .with_slices(&dims_nc, &[(0, 1), (3, 1)])
            .with_concurrency(1)
            .read_chunk_window(&store_nc)
            .await
            .unwrap();
        let refs_nc = wb_nc.block_refs();
        let src_nc = wb_nc.as_band_source(&refs_nc);
        assert_eq!(src_nc.sample_f64_checked(3, 2), 10_000_001_123.0);

        // 3. 5-D sharded array [ens=2, time=2, lev=2, y=4, x=4] with index_location="start"
        let s5_json = br#"{
            "zarr_format": 3,
            "node_type": "array",
            "shape": [2, 2, 2, 4, 4],
            "data_type": "float32",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1, 2, 2, 4, 4]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": "NaN",
            "dimension_names": ["member", "time", "level", "y", "x"],
            "codecs": [{
                "name": "sharding_indexed",
                "configuration": {
                    "chunk_shape": [1, 1, 2, 2, 2],
                    "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                    "index_codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                    "index_location": "start"
                }
            }]
        }"#;
        let meta5 = ArrayMeta::from_v3(s5_json).unwrap();
        let dims5 = arrange_dims(&meta5).unwrap();
        // Shard 1 covers member=1, time=0..2, lev=0..2, y=0..4, x=0..4 -> chunks_per_shard = [1, 2, 1, 2, 2] = 8 inner chunks
        let index_bytes = 8 * 16usize;
        let mut shard_buf = vec![0u8; index_bytes];
        let mut idx_table = Vec::with_capacity(8);
        for it in 0..2u64 {
            for iy in 0..2u64 {
                for ix in 0..2u64 {
                    let off = shard_buf.len() as u64;
                    let mut inner = Vec::new();
                    for ll in 0..2u64 {
                        for ly in 0..2u64 {
                            let gy = iy * 2 + ly;
                            for lx in 0..2u64 {
                                let gx = ix * 2 + lx;
                                let v = (10_000 + it * 1000 + ll * 100 + gy * 10 + gx) as f32;
                                inner.extend_from_slice(&v.to_le_bytes());
                            }
                        }
                    }
                    let len = inner.len() as u64;
                    shard_buf.extend_from_slice(&inner);
                    idx_table.push((off, len));
                }
            }
        }
        for (i, (off, len)) in idx_table.iter().enumerate() {
            shard_buf[i * 16..i * 16 + 8].copy_from_slice(&off.to_le_bytes());
            shard_buf[i * 16 + 8..i * 16 + 16].copy_from_slice(&len.to_le_bytes());
        }
        let mut store5 = MemoryStore::new();
        store5.insert("s5/c/1/0/0/0/0", shard_buf);
        let wb5 = ChunkWindowRequest::new("s5", &meta5, 0, 0, 4, 4)
            .with_slices(&dims5, &[(0, 1), (1, 1), (2, 1)])
            .with_concurrency(4)
            .read_chunk_window(&store5)
            .await
            .unwrap();
        let refs5 = wb5.block_refs();
        let src5 = wb5.as_band_source(&refs5);
        assert_eq!(src5.sample_checked(3, 2), 11123.0);
    }

    #[tokio::test]
    async fn non_canonical_xy_dims_window_reads_exact_transposed_pixels() {
        let meta_json = br#"{
            "zarr_format": 3,
            "node_type": "array",
            "shape": [4, 3],
            "data_type": "float32",
            "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [2, 2] } },
            "chunk_key_encoding": { "name": "default", "configuration": { "separator": "/" } },
            "fill_value": "NaN",
            "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
            "dimension_names": ["x", "y"]
        }"#;
        let meta = ArrayMeta::from_v3(meta_json).unwrap();
        let dims = arrange_dims(&meta).unwrap();
        assert_eq!((dims.x_axis, dims.y_axis), (0, 1));
        let mut store = MemoryStore::new();
        for cx in 0..2u64 {
            for cy in 0..2u64 {
                let mut buf = Vec::new();
                for lx in 0..2u64 {
                    for ly in 0..2u64 {
                        let gx = cx * 2 + lx;
                        let gy = cy * 2 + ly;
                        let val = if gx < 4 && gy < 3 {
                            (gy * 100 + gx) as f32
                        } else {
                            f32::NAN
                        };
                        buf.extend_from_slice(&val.to_le_bytes());
                    }
                }
                store.insert(format!("a/c/{cx}/{cy}"), buf);
            }
        }
        let wb = ChunkWindowRequest::new("a", &meta, 1, 1, 4, 3)
            .with_slices(&dims, &[])
            .with_concurrency(16)
            .read_chunk_window(&store)
            .await
            .unwrap();
        let refs = wb.block_refs();
        let src = wb.as_band_source(&refs);
        assert_eq!(src.sample_checked(1, 1), 101.0);
        assert_eq!(src.sample_checked(3, 2), 203.0);
    }

    #[tokio::test]
    async fn timeseries_chunk_plan_4d_and_active_slot_pruning_and_caps() {
        use crate::temporal::{TrendUnit, normalize_temporal_slices};
        use crate::{CfCalendar, CfTimeUnits};

        // 4-D (time=6, level=3, y=8, x=8), chunked [2, 2, 4, 4] -> 3 time chunks, 2x2 spatial chunks.
        // Pin level=2 (chunk_idx=1, local_lev=0).
        let meta = ArrayMeta {
            version: crate::ZarrVersion::V3,
            shape: vec![6, 3, 8, 8],
            chunk_shape: vec![2, 2, 4, 4],
            dtype: SampleType::Float64,
            string_dtype: None,
            endianness: crate::Endianness::Little,
            fill_value: Some(f64::NAN),
            fill_value_typed: None,
            codecs: vec![],
            chunk_key: crate::ChunkKeyEncoding::Default { separator: '/' },
            dimension_names: Some(vec![
                Some("time".into()),
                Some("level".into()),
                Some("y".into()),
                Some("x".into()),
            ]),
            attributes: BTreeMap::new(),
            unreadable: None,
            cf_unsigned: false,
        };
        let dims = arrange_dims(&meta).unwrap();
        let mut store = MemoryStore::new();
        for tz in 0..3u64 {
            for ty in 0..2u64 {
                for tx in 0..2u64 {
                    let mut vals = vec![0.0_f64; 2 * 2 * 4 * 4];
                    for lt in 0..2usize {
                        let t = (tz as usize) * 2 + lt;
                        for ll in 0..2usize {
                            let lev = 2 + ll; // chunk_idx 1 covers level=2..4
                            for ly in 0..4usize {
                                let gy = (ty as usize) * 4 + ly;
                                for lx in 0..4usize {
                                    let gx = (tx as usize) * 4 + lx;
                                    let off = lt * (2 * 4 * 4) + ll * (4 * 4) + ly * 4 + lx;
                                    vals[off] = (t as f64) * 1000.0
                                        + (lev as f64) * 100.0
                                        + (gy as f64) * 10.0
                                        + (gx as f64);
                                }
                            }
                        }
                    }
                    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
                    store.insert(format!("var/c/{tz}/1/{ty}/{tx}"), bytes);
                }
            }
        }

        let cf = CfTimeUnits {
            step_seconds: 86400.0,
            ref_days: 0,
            ref_sec_of_day: 0,
            calendar: CfCalendar::Days360,
        };
        let raw_slices: Vec<(usize, f64)> = (0..6).map(|i| (i, (i as f64) * 30.0)).collect();
        let slices = normalize_temporal_slices(&raw_slices, TrendUnit::Year, Some(&cf)).unwrap();
        let plan = Arc::new(
            TemporalChunkPlan::new(&meta, &dims, 0, &[(1, 2)], &slices, None, false).unwrap(),
        );

        // 1. Cap refusal on max_timeseries_chunks stops BEFORE any GET!
        let tiny_caps = ZarrCaps {
            max_chunks_per_request: 256,
            max_decoded_window_bytes: 256 * 1024 * 1024,
            max_timeseries_chunks: 5, // 3 time chunks * 2 spatial slots = 6 > 5
            ..ZarrCaps::default()
        };
        let store_arc: Arc<dyn ZarrStore> = Arc::new(store);
        let meta_arc = Arc::new(meta);
        assert!(
            stream_timeseries_chunks(
                Arc::clone(&store_arc),
                "var".into(),
                Arc::clone(&meta_arc),
                Arc::clone(&plan),
                vec![(0, 0), (1, 1)],
                4,
                &tiny_caps,
            )
            .is_err()
        );

        // 2. Active-slot pruning: only (0,0) and (1,1) requested -> 3 * 2 = 6 GETs (not 12!).
        let mut s = stream_timeseries_chunks(
            Arc::clone(&store_arc),
            "var".into(),
            Arc::clone(&meta_arc),
            Arc::clone(&plan),
            vec![(0, 0), (1, 1)],
            4,
            &ZarrCaps::default(),
        )
        .unwrap();
        let mut seen = Vec::new();
        while let Some(res) = s.next().await {
            let slab = res.unwrap();
            for sl in &slab.slices {
                let b0 = slab.chunks[0].as_ref().unwrap();
                let b1 = slab.chunks[1].as_ref().unwrap();
                let v0 = plan.decode_sample(b0, sl.lz, 2, 3); // (gy=2, gx=3)
                let v1 = plan.decode_sample(b1, sl.lz, 1, 2); // (gy=5, gx=6)
                seen.push((sl.slice_idx, v0, v1));
            }
        }
        assert_eq!(seen.len(), 6);
        for (t, v0, v1) in seen {
            assert_eq!(v0, (t as f64) * 1000.0 + 200.0 + 23.0);
            assert_eq!(v1, (t as f64) * 1000.0 + 200.0 + 56.0);
        }

        // 3. read_temporal_window_nd_with_caps_and_gpu on 4-D array with TheilSen > 256 cap returns Err before fetch.
        let over_slices: Vec<TemporalSlice> = (0..257)
            .map(|i| TemporalSlice {
                slice_idx: i % 6,
                t_val: i as f64,
                is_last: i == 256,
            })
            .collect();
        let fresh_store = MemoryStore::new();
        let err = read_temporal_window_nd_with_caps_and_gpu(
            &fresh_store,
            &TemporalWindowRequest::new(
                "var",
                &meta_arc,
                &dims,
                TemporalOp::TheilSen,
                &over_slices,
                PixelWindow::new(0..8, 0..8).unwrap(),
            )
            .with_time_axis(0)
            .with_pinned(&[(1, 2)])
            .with_concurrency(4),
            None,
        )
        .await
        .expect_err("TheilSen > 256 slices must be rejected");
        assert!(matches!(err, ZarrError::InvalidSelection { .. }));
        assert_eq!(fresh_store.get_count(), 0);
    }

    #[tokio::test]
    async fn sharded_v3_fixedscaleoffset_and_holes_and_widening_zarr_caps() {
        use base64::Engine;
        // Python-generated 4x4 float64 sharded array (inner chunks 2x2) with numcodecs.fixedscaleoffset
        let zjson = br#"{
            "shape":[4,4],
            "data_type":"float64",
            "chunk_grid":{"name":"regular","configuration":{"chunk_shape":[4,4]}},
            "chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},
            "fill_value":0.0,
            "codecs":[{
                "name":"sharding_indexed",
                "configuration":{
                    "chunk_shape":[2,2],
                    "codecs":[
                        {"name":"numcodecs.fixedscaleoffset","configuration":{"offset":100.0,"scale":4.0,"dtype":"float64","astype":"int16"}},
                        {"name":"bytes","configuration":{"endian":"little"}},
                        {"name":"zstd","configuration":{"level":3,"checksum":false}}
                    ],
                    "index_codecs":[{"name":"bytes","configuration":{"endian":"little"}},{"name":"crc32c"}],
                    "index_location":"end"
                }
            }],
            "zarr_format":3
        }"#;
        let meta = ArrayMeta::from_v3(zjson).unwrap();
        let shard_bytes = base64::engine::general_purpose::STANDARD
            .decode("KLUv/SAIQQAAAAABAAQABQAotS/9IAhBAAAIAAkADAANACi1L/0gCEEAAAIAAwAGAAcAKLUv/SAIQQAACgALAA4ADwAAAAAAAAAAABEAAAAAAAAAIgAAAAAAAAARAAAAAAAAABEAAAAAAAAAEQAAAAAAAAAzAAAAAAAAABEAAAAAAAAA55jZ7g==")
            .unwrap();
        let mut store = MemoryStore::new();
        store.insert("sh/c/0/0", shard_bytes);

        let wb = read_chunk_window(&store, "sh", &meta, 0, 0, 4, 4).await.unwrap();
        let refs = wb.block_refs();
        let src = wb.as_band_source(&refs);
        for y in 0..4i32 {
            for x in 0..4i32 {
                let expected = (y * 4 + x) as f64 * 0.25 + 100.0;
                assert_eq!(src.sample_checked(x, y) as f64, expected);
            }
        }

        // Missing-chunk hole with finite logical fill_value (-3276.8) and FixedScaleOffset
        let hole_zarray = br#"{
            "zarr_format":2,
            "shape":[4,4],
            "chunks":[2,2],
            "dtype":"<f8",
            "fill_value":-3276.8,
            "filters":[{"id":"fixedscaleoffset","scale":10.0,"offset":0.0,"dtype":"<f8","astype":"<i2"}],
            "compressor":null
        }"#;
        let hole_meta = ArrayMeta::from_v2(hole_zarray, None).unwrap();
        let mut hole_store = MemoryStore::new();
        // Only write chunk 0.0 (with one sentinel -32768 -> -3276.8 nodata); 0.1/1.0/1.1 are holes.
        let c00: Vec<u8> = [100i16, 200, 300, -32768]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        hole_store.insert("hole/0.0", c00);
        let hole_wb = read_chunk_window(&hole_store, "hole", &hole_meta, 0, 0, 4, 4)
            .await
            .unwrap();
        let b0 = hole_wb.blocks[0].as_ref().unwrap();
        assert!(!b0.stats.all_nodata);
        assert!(!b0.stats.no_nodata);
        assert_eq!(b0.stats.min, 10.0);
        assert_eq!(b0.stats.max, 30.0);
        assert!(hole_wb.blocks[1].is_none());
        assert!(hole_wb.blocks[2].is_none());
        assert!(hole_wb.blocks[3].is_none());

        // ZarrCaps must account for widening inner codec (f32 logical -> f64 wire inside sharding_indexed)
        let wide_shard_json = br#"{
            "shape":[8,8],
            "data_type":"float32",
            "chunk_grid":{"name":"regular","configuration":{"chunk_shape":[8,8]}},
            "chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},
            "fill_value":0.0,
            "codecs":[{
                "name":"sharding_indexed",
                "configuration":{
                    "chunk_shape":[4,4],
                    "codecs":[
                        {"name":"numcodecs.astype","configuration":{"encode_dtype":"float64","decode_dtype":"float32"}},
                        {"name":"bytes","configuration":{"endian":"little"}}
                    ],
                    "index_codecs":[{"name":"bytes","configuration":{"endian":"little"}}],
                    "index_location":"end"
                }
            }],
            "zarr_format":3
        }"#;
        let wide_meta = ArrayMeta::from_v3(wide_shard_json).unwrap();
        // 16 elems * 8 bytes (wire f64) = 128 bytes per inner chunk (vs 64 bytes at logical f32).
        let cap_100 = ZarrCaps {
            max_chunks_per_request: 16,
            max_decoded_window_bytes: 100,
            ..ZarrCaps::default()
        };
        let empty_store = MemoryStore::new();
        let err = ChunkWindowRequest::new("w", &wide_meta, 0, 0, 1, 1)
            .with_concurrency(1)
            .with_caps(cap_100)
            .read_chunk_window(&empty_store)
            .await
            .expect_err("widening inner codec should exceed 100-byte ZarrCaps");
        assert!(matches!(err, ZarrError::CapExceeded { computed: 128, cap: 100, .. }), "{err}");

        // Sharded V3 inner chunks combining numcodecs.delta(i64 <- i32) + numcodecs.pcodec + zstd
        #[cfg(feature = "pcodec")]
        {
            let delta_pco_json = br#"{
                "shape":[4,4],
                "data_type":"int64",
                "chunk_grid":{"name":"regular","configuration":{"chunk_shape":[4,4]}},
                "chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},
                "fill_value":0,
                "codecs":[{
                    "name":"sharding_indexed",
                    "configuration":{
                        "chunk_shape":[2,2],
                        "codecs":[
                            {"name":"numcodecs.delta","configuration":{"dtype":"int64","astype":"int32"}},
                            {"name":"numcodecs.pcodec","configuration":{"level":4}},
                            {"name":"zstd","configuration":{"level":0,"checksum":false}}
                        ],
                        "index_codecs":[{"name":"bytes","configuration":{"endian":"little"}},{"name":"crc32c"}],
                        "index_location":"end"
                    }
                }],
                "zarr_format":3
            }"#;
            let dp_meta = ArrayMeta::from_v3(delta_pco_json).unwrap();
            let dp_shard = base64::engine::general_purpose::STANDARD
                .decode("KLUv/SAkIQEAcGNvIQMAAgEEAQMDAAAAMgAIILy+EABgNDwSAEBZcxcAIQAAKLUv/SAkIQEAcGNvIQMAAgEEAQMDAAAAMgAIILy+EABgNDwSAEA6aR0AIQAAKLUv/SAkIQEAcGNvIQMAAgEEAQMDAAAAMgAIILy+EABgNDwSAIDR8BgAIQAAKLUv/SAkIQEAcGNvIQMAAgEEAQMDAAAAMgAIILy+EABgNDwSAICy5h4AIQAAAAAAAAAAAAAtAAAAAAAAAFoAAAAAAAAALQAAAAAAAAAtAAAAAAAAAC0AAAAAAAAAhwAAAAAAAAAtAAAAAAAAANPKylQ=")
                .unwrap();
            let mut dp_store = MemoryStore::new();
            dp_store.insert("dp/c/0/0", dp_shard);
            let dp_wb = read_chunk_window(&dp_store, "dp", &dp_meta, 0, 0, 4, 4).await.unwrap();
            let dp_refs = dp_wb.block_refs();
            let dp_src = dp_wb.as_band_source(&dp_refs);
            for y in 0..4i32 {
                for x in 0..4i32 {
                    let expected = 1_000_000_000_i64 + ((y * 4 + x) as i64) * 100_000_000;
                    assert_eq!(dp_src.sample_f64_checked(x, y), expected as f64);
                }
            }
        }
    }

    #[tokio::test]
    async fn chunk_and_temporal_window_request_builders_work() {
        // 3-D array: shape [2, 4, 4], chunk_shape [1, 4, 4], f32
        let meta = ArrayMeta::from_v3(
            br#"{
                "zarr_format": 3,
                "node_type": "array",
                "shape": [2, 4, 4],
                "data_type": "float32",
                "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1, 4, 4]}},
                "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                "fill_value": "NaN",
                "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                "dimension_names": ["time", "y", "x"]
            }"#,
        )
        .unwrap();

        let mut store = MemoryStore::new();
        let slice0: Vec<u8> = [10.0f32; 16].iter().flat_map(|v| v.to_le_bytes()).collect();
        let slice1: Vec<u8> = [30.0f32; 16].iter().flat_map(|v| v.to_le_bytes()).collect();
        store.insert("var/c/0/0/0", slice0);
        store.insert("var/c/1/0/0", slice1);

        // 1. ChunkWindowRequest with band selection + Clone + Debug
        let req = ChunkWindowRequest::new("var", &meta, 0, 0, 4, 4)
            .with_band(Some(1))
            .with_concurrency(2)
            .with_caps(ZarrCaps::default());
        let cloned = req.clone();
        assert!(!format!("{cloned:?}").is_empty());
        let wb = req.read_chunk_window(&store).await.unwrap();
        let refs = wb.block_refs();
        let src = wb.as_band_source(&refs);
        assert_eq!(src.sample_f64_checked(2, 2), 30.0);

        // 2. ChunkWindowRequest with explicit N-D slices
        let dims = arrange_dims(&meta).unwrap();
        let wb_slice = ChunkWindowRequest::new("var", &meta, 0, 0, 4, 4)
            .with_slices(&dims, &[(0, 0)])
            .read_chunk_window(&store)
            .await
            .unwrap();
        let refs_slice = wb_slice.block_refs();
        let src_slice = wb_slice.as_band_source(&refs_slice);
        assert_eq!(src_slice.sample_f64_checked(1, 1), 10.0);

        // 3. TemporalWindowRequest mean across both time slices => 20.0
        let slices = [
            TemporalSlice {
                slice_idx: 0,
                t_val: 0.0,
                is_last: false,
            },
            TemporalSlice {
                slice_idx: 1,
                t_val: 1.0,
                is_last: true,
            },
        ];
        let treq = TemporalWindowRequest::new(
            "var",
            &meta,
            &dims,
            TemporalOp::Mean,
            &slices,
            PixelWindow::new(0..4, 0..4).unwrap(),
        )
        .with_concurrency(2)
        .with_caps(ZarrCaps::default());
        let treq_clone = treq.clone();
        assert!(!format!("{treq_clone:?}").is_empty());
        let twb = treq.read_temporal_window(&store).await.unwrap();
        let trefs = twb.block_refs();
        let tsrc = twb.as_band_source(&trefs);
        assert_eq!(tsrc.sample_f64_checked(0, 0), 20.0);
        assert_eq!(tsrc.sample_f64_checked(3, 3), 20.0);
    }

    #[test]
    fn zarr_caps_from_lookup_parses_trimmed_and_falls_back_on_zero_or_invalid() {
        assert_eq!(ZarrCaps::from_lookup(&|_| None), ZarrCaps::default());

        let custom = ZarrCaps::from_lookup(&|k| match k {
            ZARR_MAX_CHUNKS_PER_REQUEST_ENV => Some(" 512 ".into()),
            ZARR_MAX_DECODED_WINDOW_BYTES_ENV => Some("1048576".into()),
            ZARR_MAX_COORD_BYTES_ENV => Some(" 2097152 ".into()),
            ZARR_MAX_TIMESERIES_CHUNKS_ENV => Some("1024".into()),
            _ => None,
        });
        assert_eq!(custom.max_chunks_per_request, 512);
        assert_eq!(custom.max_decoded_window_bytes, 1_048_576);
        assert_eq!(custom.max_curvilinear_coord_bytes, 2_097_152);
        assert_eq!(custom.max_timeseries_chunks, 1024);

        let fallback = ZarrCaps::from_lookup(&|k| match k {
            ZARR_MAX_CHUNKS_PER_REQUEST_ENV => Some("0".into()),
            ZARR_MAX_DECODED_WINDOW_BYTES_ENV => Some("not-a-number".into()),
            ZARR_MAX_COORD_BYTES_ENV => Some("   ".into()),
            ZARR_MAX_TIMESERIES_CHUNKS_ENV => Some("-10".into()),
            _ => None,
        });
        assert_eq!(fallback, ZarrCaps::default());
    }

    #[tokio::test]
    async fn exact_uint64_above_2_pow_53_preserves_values_and_fill_mask() {
        let zarr_json = br#"{
            "zarr_format": 3,
            "node_type": "array",
            "shape": [2, 2],
            "data_type": "uint64",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": 9007199254740992,
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "dimension_names": ["y", "x"],
            "attributes": {"_FillValue": 9007199254740992}
        }"#;
        let meta = ArrayMeta::from_v3(zarr_json).unwrap();
        let samples: [u64; 4] = [
            9_007_199_254_740_992,
            9_007_199_254_740_993,
            9_007_199_254_740_995,
            u64::MAX,
        ];
        let raw: Vec<u8> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut store = MemoryStore::new();
        store.insert("u64var/zarr.json", zarr_json.to_vec());
        store.insert("u64var/c/0/0", raw);

        // 1. Exact 64-bit integer window preserves all values bit-exact and masks only _FillValue.
        let win = ChunkWindowRequest::new("u64var", &meta, 0, 0, 2, 2)
            .read_chunk_window_exact_int64(&store, None)
            .await
            .unwrap();
        assert_eq!(win.sample_u64_checked(0, 0), None);
        assert_eq!(win.sample_u64_checked(1, 0), Some(9_007_199_254_740_993));
        assert_eq!(win.sample_u64_checked(0, 1), Some(9_007_199_254_740_995));
        assert_eq!(win.sample_u64_checked(1, 1), Some(u64::MAX));

        // 2. Standard BandData::F64 window must NOT falsely mask 9007199254740993 as nodata!
        let wb = read_chunk_window(&store, "u64var", &meta, 0, 0, 2, 2)
            .await
            .unwrap();
        assert!(wb.sample_f64_checked(0, 0).is_nan());
        assert!(!wb.sample_f64_checked(1, 0).is_nan());
        assert!(!wb.sample_f64_checked(0, 1).is_nan());
        assert!(!wb.sample_f64_checked(1, 1).is_nan());

        // 3. Odd _FillValue above 2^53 (not representable in f64) is preserved in v3 attributes,
        //    and v2 `.zarray` storage fill_value above 2^53 is re-read from `.zarray`!
        let odd_fill_json = br#"{
            "zarr_format": 3,
            "node_type": "array",
            "shape": [2, 2],
            "data_type": "uint64",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": 0,
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "dimension_names": ["y", "x"],
            "attributes": {"_FillValue": 9007199254740993}
        }"#;
        let odd_meta = ArrayMeta::from_v3(odd_fill_json).unwrap();
        let mut odd_store = MemoryStore::new();
        odd_store.insert("u64odd/zarr.json", odd_fill_json.to_vec());
        odd_store.insert(
            "u64odd/c/0/0",
            samples.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
        );
        let odd_win = ChunkWindowRequest::new("u64odd", &odd_meta, 0, 0, 2, 2)
            .read_chunk_window_exact_int64(&odd_store, None)
            .await
            .unwrap();
        assert_eq!(odd_win.sample_u64_checked(0, 0), Some(9_007_199_254_740_992));
        assert_eq!(odd_win.sample_u64_checked(1, 0), None);
        assert_eq!(odd_win.sample_u64_checked(0, 1), Some(9_007_199_254_740_995));
        assert_eq!(odd_win.sample_u64_checked(1, 1), Some(u64::MAX));

        // V2 `.zarray` odd storage fill_value fallback
        let v2_odd_zarray = br#"{
            "zarr_format": 2,
            "shape": [2, 2],
            "chunks": [2, 2],
            "dtype": "<u8",
            "fill_value": 9007199254740993,
            "order": "C",
            "compressor": null,
            "filters": null
        }"#;
        let v2_odd_meta = ArrayMeta::from_v2(v2_odd_zarray, None).unwrap();
        let mut v2_odd_store = MemoryStore::new();
        v2_odd_store.insert("u64v2/.zarray", v2_odd_zarray.to_vec());
        v2_odd_store.insert(
            "u64v2/0.0",
            samples.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
        );
        let v2_odd_win = ChunkWindowRequest::new("u64v2", &v2_odd_meta, 0, 0, 2, 2)
            .read_chunk_window_exact_int64(&v2_odd_store, None)
            .await
            .unwrap();
        assert_eq!(v2_odd_win.sample_u64_checked(0, 0), Some(9_007_199_254_740_992));
        assert_eq!(v2_odd_win.sample_u64_checked(1, 0), None);
        assert_eq!(v2_odd_win.sample_u64_checked(0, 1), Some(9_007_199_254_740_995));
        assert_eq!(v2_odd_win.sample_u64_checked(1, 1), Some(u64::MAX));
    }

    #[tokio::test]
    async fn exact_int64_above_2_pow_53_preserves_values_and_fill_mask() {
        let zarr_json = br#"{
            "zarr_format": 3,
            "node_type": "array",
            "shape": [2, 2],
            "data_type": "int64",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": -9007199254740992,
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "dimension_names": ["y", "x"],
            "attributes": {"_FillValue": -9007199254740992}
        }"#;
        let meta = ArrayMeta::from_v3(zarr_json).unwrap();
        let samples: [i64; 4] = [
            -9_007_199_254_740_992,
            -9_007_199_254_740_993,
            -9_007_199_254_740_995,
            i64::MAX,
        ];
        let raw: Vec<u8> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut store = MemoryStore::new();
        store.insert("i64var/zarr.json", zarr_json.to_vec());
        store.insert("i64var/c/0/0", raw);

        let win = ChunkWindowRequest::new("i64var", &meta, 0, 0, 2, 2)
            .read_chunk_window_exact_int64(&store, None)
            .await
            .unwrap();
        assert_eq!(win.sample_i64_checked(0, 0), None);
        assert_eq!(win.sample_i64_checked(1, 0), Some(-9_007_199_254_740_993));
        assert_eq!(win.sample_i64_checked(0, 1), Some(-9_007_199_254_740_995));
        assert_eq!(win.sample_i64_checked(1, 1), Some(i64::MAX));

        // Standard BandData::F64 window must NOT falsely mask -9007199254740993 as nodata!
        let wb = read_chunk_window(&store, "i64var", &meta, 0, 0, 2, 2)
            .await
            .unwrap();
        assert!(wb.sample_f64_checked(0, 0).is_nan());
        assert!(!wb.sample_f64_checked(1, 0).is_nan());
        assert!(!wb.sample_f64_checked(0, 1).is_nan());
        assert!(!wb.sample_f64_checked(1, 1).is_nan());
    }

    #[tokio::test]
    async fn cf_unsigned_int16_reinterprets_values_scale_offset_and_fill_value() {
        // 1) int16 with _Unsigned = "true": stored -1, -2, -32768, 42 -> 65535, 65534, 32768, 42
        let zarray = br#"{
            "zarr_format": 2,
            "shape": [2, 2],
            "chunks": [2, 2],
            "dtype": "<i2",
            "fill_value": null,
            "order": "C",
            "compressor": null
        }"#;
        let zattrs = br#"{"_ARRAY_DIMENSIONS": ["y", "x"], "_Unsigned": "true"}"#;
        let meta = ArrayMeta::from_v2(zarray, Some(zattrs)).unwrap();
        assert_eq!(meta.dtype, SampleType::Uint16);

        let samples: [i16; 4] = [-1, -2, -32768, 42];
        let raw: Vec<u8> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut store = MemoryStore::new();
        store.insert("u16/0.0", raw.clone());

        let wb = read_chunk_window(&store, "u16", &meta, 0, 0, 2, 2)
            .await
            .unwrap();
        assert_eq!(wb.sample_f64_checked(0, 0), 65535.0);
        assert_eq!(wb.sample_f64_checked(1, 0), 65534.0);
        assert_eq!(wb.sample_f64_checked(0, 1), 32768.0);
        assert_eq!(wb.sample_f64_checked(1, 1), 42.0);

        // 2) Same values with scale_factor = 0.01, add_offset = 100 -> -1 becomes 65535 * 0.01 + 100 = 755.35
        let zattrs_scaled = br#"{
            "_ARRAY_DIMENSIONS": ["y", "x"],
            "_Unsigned": "true",
            "scale_factor": 0.01,
            "add_offset": 100.0
        }"#;
        let meta_scaled = ArrayMeta::from_v2(zarray, Some(zattrs_scaled)).unwrap();
        let wb_scaled = read_chunk_window(&store, "u16", &meta_scaled, 0, 0, 2, 2)
            .await
            .unwrap();
        assert!((wb_scaled.sample_f64_checked(0, 0) - 755.35).abs() < 1e-3);
        assert!((wb_scaled.sample_f64_checked(1, 0) - 755.34).abs() < 1e-3);
        assert!((wb_scaled.sample_f64_checked(0, 1) - 427.68).abs() < 1e-3);

        // 3) _FillValue = -1 with _Unsigned = "true" masks stored -1 (65535) and keeps -2 (65534)
        let zattrs_fill = br#"{
            "_ARRAY_DIMENSIONS": ["y", "x"],
            "_Unsigned": "true",
            "_FillValue": -1
        }"#;
        let meta_fill = ArrayMeta::from_v2(zarray, Some(zattrs_fill)).unwrap();
        assert_eq!(meta_fill.effective_nodata(), Some(65535.0));
        let wb_fill = read_chunk_window(&store, "u16", &meta_fill, 0, 0, 2, 2)
            .await
            .unwrap();
        assert!(wb_fill.sample_f64_checked(0, 0).is_nan());
        assert_eq!(wb_fill.sample_f64_checked(1, 0), 65534.0);
        assert_eq!(wb_fill.sample_f64_checked(0, 1), 32768.0);
        assert_eq!(wb_fill.sample_f64_checked(1, 1), 42.0);
    }

    #[tokio::test]
    async fn missing_value_and_fill_value_both_mask_across_dtypes_and_temporal() {
        // 1) Float32 with _FillValue = -9999 and missing_value = -999
        let zarray_f32 = br#"{
            "zarr_format": 2,
            "shape": [2, 2],
            "chunks": [2, 2],
            "dtype": "<f4",
            "fill_value": -9999.0,
            "order": "C",
            "compressor": null
        }"#;
        let zattrs_both = br#"{
            "_ARRAY_DIMENSIONS": ["y", "x"],
            "_FillValue": -9999.0,
            "missing_value": -999.0
        }"#;
        let meta_f32 = ArrayMeta::from_v2(zarray_f32, Some(zattrs_both)).unwrap();
        let f32_raw: Vec<u8> = [-9999.0_f32, -999.0, 10.0, 20.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let mut store = MemoryStore::new();
        store.insert("f32v/0.0", f32_raw);
        let wb = read_chunk_window(&store, "f32v", &meta_f32, 0, 0, 2, 2)
            .await
            .unwrap();
        assert!(wb.sample_f64_checked(0, 0).is_nan());
        assert!(wb.sample_f64_checked(1, 0).is_nan());
        assert_eq!(wb.sample_f64_checked(0, 1), 10.0);
        assert_eq!(wb.sample_f64_checked(1, 1), 20.0);

        // 2) Uint16 (from int16 + _Unsigned = "true") with BOTH _FillValue = -1 (65535) and missing_value = -2 (65534)
        let zarray_i16 = br#"{
            "zarr_format": 2,
            "shape": [2, 2],
            "chunks": [2, 2],
            "dtype": "<i2",
            "fill_value": -1,
            "order": "C",
            "compressor": null
        }"#;
        let zattrs_u16_both = br#"{
            "_ARRAY_DIMENSIONS": ["y", "x"],
            "_Unsigned": "true",
            "_FillValue": -1,
            "missing_value": -2
        }"#;
        let meta_u16 = ArrayMeta::from_v2(zarray_i16, Some(zattrs_u16_both)).unwrap();
        let i16_raw: Vec<u8> = [-1_i16, -2, -32768, 7]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        store.insert("u16v/0.0", i16_raw);
        let wb_u16 = read_chunk_window(&store, "u16v", &meta_u16, 0, 0, 2, 2)
            .await
            .unwrap();
        assert!(wb_u16.sample_f64_checked(0, 0).is_nan());
        assert!(wb_u16.sample_f64_checked(1, 0).is_nan());
        assert_eq!(wb_u16.sample_f64_checked(0, 1), 32768.0);
        assert_eq!(wb_u16.sample_f64_checked(1, 1), 7.0);

        // 3) Int64 exact path with _FillValue = -9999 and missing_value = -999
        let zarr_i64 = br#"{
            "zarr_format": 3,
            "node_type": "array",
            "shape": [2, 2],
            "data_type": "int64",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": -9999,
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "dimension_names": ["y", "x"],
            "attributes": {"_FillValue": -9999, "missing_value": -999}
        }"#;
        let meta_i64 = ArrayMeta::from_v3(zarr_i64).unwrap();
        let i64_raw: Vec<u8> = [-9999_i64, -999, 9_007_199_254_740_993, 42]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        store.insert("i64both/zarr.json", zarr_i64.to_vec());
        store.insert("i64both/c/0/0", i64_raw);
        let exact = ChunkWindowRequest::new("i64both", &meta_i64, 0, 0, 2, 2)
            .read_chunk_window_exact_int64(&store, None)
            .await
            .unwrap();
        assert_eq!(exact.sample_i64_checked(0, 0), None);
        assert_eq!(exact.sample_i64_checked(1, 0), None);
        assert_eq!(exact.sample_i64_checked(0, 1), Some(9_007_199_254_740_993));
        assert_eq!(exact.sample_i64_checked(1, 1), Some(42));

        // 4) 3-D temporal mean with _FillValue = -9999 and missing_value = -999
        let zarr_t = br#"{
            "zarr_format": 3,
            "node_type": "array",
            "shape": [3, 1, 1],
            "data_type": "float32",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [3, 1, 1]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": -9999.0,
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "dimension_names": ["time", "y", "x"],
            "attributes": {"_FillValue": -9999.0, "missing_value": -999.0}
        }"#;
        let meta_t = ArrayMeta::from_v3(zarr_t).unwrap();
        let dims_t = arrange_dims(&meta_t).unwrap();
        let t_raw: Vec<u8> = [-9999.0_f32, -999.0, 25.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        store.insert("t3d/c/0/0/0", t_raw);
        let slices = vec![
            TemporalSlice { slice_idx: 0, t_val: 0.0, is_last: false },
            TemporalSlice { slice_idx: 1, t_val: 1.0, is_last: false },
            TemporalSlice { slice_idx: 2, t_val: 2.0, is_last: true },
        ];
        let wb_t = read_temporal_window_with_caps(
            &store,
            &TemporalWindowRequest::new(
                "t3d",
                &meta_t,
                &dims_t,
                TemporalOp::Mean,
                &slices,
                PixelWindow::new(0..1, 0..1).unwrap(),
            )
            .with_concurrency(4),
        )
        .await
        .unwrap();
        assert_eq!(wb_t.sample_f64_checked(0, 0), 25.0);
    }

    #[tokio::test]
    async fn zarr_v3_storage_fill_value_does_not_mask_written_zeros() {
        let make_v3 = |dtype: &str, attrs: serde_json::Value| {
            ArrayMeta::from_v3_value(&serde_json::json!({
                "zarr_format": 3,
                "node_type": "array",
                "shape": [2, 4],
                "data_type": dtype,
                "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2]}},
                "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                "fill_value": 0,
                "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                "dimension_names": ["y", "x"],
                "attributes": attrs,
            }))
            .unwrap()
        };

        let mut store = MemoryStore::new();
        // Chunk (0, 0) written with [0, 1, 2, 255]; chunk (0, 1) left unwritten.
        store.insert("cls/c/0/0", vec![0u8, 1, 2, 255]);

        // 1) No CF attributes: written 0 is valid, and unwritten chunk (0, 1) materializes valid
        //    storage fill 0 (#1878).
        let meta_no_cf = make_v3("uint8", serde_json::json!({}));
        let wb = read_chunk_window(&store, "cls", &meta_no_cf, 0, 0, 4, 2)
            .await
            .unwrap();
        assert_eq!(wb.sample_f64_checked(0, 0), 0.0);
        assert_eq!(wb.sample_f64_checked(1, 0), 1.0);
        assert_eq!(wb.sample_f64_checked(0, 1), 2.0);
        assert_eq!(wb.sample_f64_checked(1, 1), 255.0);
        assert!(
            wb.blocks[1].is_some(),
            "unwritten v3 chunk with valid storage fill must materialize fill samples"
        );
        assert_eq!(wb.sample_f64_checked(2, 0), 0.0);
        assert_eq!(wb.sample_f64_checked(3, 1), 0.0);

        // 2) CF _FillValue = 0: written 0 AND unwritten chunk (0, 1) ARE masked.
        let meta_cf_fill = make_v3("uint8", serde_json::json!({"_FillValue": 0}));
        let wb_fill = read_chunk_window(&store, "cls", &meta_cf_fill, 0, 0, 4, 2)
            .await
            .unwrap();
        assert!(wb_fill.sample_f64_checked(0, 0).is_nan());
        assert_eq!(wb_fill.sample_f64_checked(1, 0), 1.0);
        assert!(
            wb_fill.blocks[1].is_none(),
            "unwritten v3 chunk masked by CF _FillValue remains absent/masked"
        );
        assert!(wb_fill.sample_f64_checked(2, 0).is_nan());

        // 3) CF missing_value = 255: 255 IS masked, 0 remains valid.
        let meta_cf_miss = make_v3("uint8", serde_json::json!({"missing_value": 255}));
        let wb_miss = read_chunk_window(&store, "cls", &meta_cf_miss, 0, 0, 2, 2)
            .await
            .unwrap();
        assert_eq!(wb_miss.sample_f64_checked(0, 0), 0.0);
        assert!(wb_miss.sample_f64_checked(1, 1).is_nan());

        // 4) Exact int64/uint64 path on Zarr v3 with fill_value = 0 and no CF attributes keeps 0 valid.
        let meta_u64 = make_v3("uint64", serde_json::json!({}));
        let u64_raw: Vec<u8> = [0u64, 1, 2, 3]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        store.insert("u64_zero/c/0/0", u64_raw);
        let win_u64 = ChunkWindowRequest::new("u64_zero", &meta_u64, 0, 0, 2, 2)
            .read_chunk_window_exact_int64(&store, None)
            .await
            .unwrap();
        assert_eq!(win_u64.sample_u64_checked(0, 0), Some(0));
        assert_eq!(win_u64.sample_u64_checked(1, 0), Some(1));
    }

    #[tokio::test]
    async fn vector_missing_value_masks_all_entries_before_scaling_and_preserves_v3_fill() {
        // Issue #1249: 2x3 int16 variable with missing_value: [-9999, -32768] and separate storage
        // fill_value: -12345. All 6 samples written: [[-9999, -32768, 10], [20, 30, 40]].
        let raw_i16: Vec<u8> = [-9999i16, -32768, 10, 20, 30, 40]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();

        // 1) Zarr v2 with vector missing_value + separate storage fill_value
        let mut meta_v2 = ArrayMeta::from_v2_value(
            &serde_json::json!({
                "zarr_format": 2,
                "shape": [2, 3],
                "chunks": [2, 3],
                "dtype": "<i2",
                "compressor": null,
                "fill_value": -12345,
                "order": "C",
                "filters": null
            }),
            Some(&serde_json::json!({
                "missing_value": [-9999, -32768]
            })),
        )
        .unwrap();
        let mut store = MemoryStore::new();
        store.insert("v/0.0", raw_i16.clone());

        let wb = read_chunk_window(&store, "v", &meta_v2, 0, 0, 3, 2)
            .await
            .unwrap();
        assert!(wb.sample_f64_checked(0, 0).is_nan());
        assert!(wb.sample_f64_checked(1, 0).is_nan());
        assert_eq!(wb.sample_f64_checked(2, 0), 10.0);
        assert_eq!(wb.sample_f64_checked(0, 1), 20.0);
        assert_eq!(wb.sample_f64_checked(1, 1), 30.0);
        assert_eq!(wb.sample_f64_checked(2, 1), 40.0);

        // 2) Vector missing_value masked BEFORE scale_factor / add_offset
        meta_v2
            .attributes
            .insert("scale_factor".into(), serde_json::json!(0.5));
        meta_v2
            .attributes
            .insert("add_offset".into(), serde_json::json!(100.0));
        let wb_scaled = read_chunk_window(&store, "v", &meta_v2, 0, 0, 3, 2)
            .await
            .unwrap();
        assert!(wb_scaled.sample_f64_checked(0, 0).is_nan());
        assert!(wb_scaled.sample_f64_checked(1, 0).is_nan());
        assert_eq!(wb_scaled.sample_f64_checked(2, 0), 105.0);
        assert_eq!(wb_scaled.sample_f64_checked(0, 1), 110.0);

        // 3) Zarr v3: vector missing_value masks both entries, while storage fill_value (-12345)
        // remains valid when written and not declared in CF _FillValue / missing_value (#1334).
        let raw_v3: Vec<u8> = [-9999i16, -32768, -12345, 20, 30, 40]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let meta_v3 = ArrayMeta::from_v3_value(&serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [2, 3],
            "data_type": "int16",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 3]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": -12345,
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "dimension_names": ["y", "x"],
            "attributes": {"missing_value": [-9999, -32768]},
        }))
        .unwrap();
        store.insert("v3/c/0/0", raw_v3);
        let wb_v3 = read_chunk_window(&store, "v3", &meta_v3, 0, 0, 3, 2)
            .await
            .unwrap();
        assert!(wb_v3.sample_f64_checked(0, 0).is_nan());
        assert!(wb_v3.sample_f64_checked(1, 0).is_nan());
        assert_eq!(wb_v3.sample_f64_checked(2, 0), -12345.0);
    }

    #[tokio::test]
    async fn nodata_override_adds_to_metadata_sentinels_at_decode_boundary_across_paths() {
        // Issue #1250: Zarr v3 int16 (time=2, y=2, x=4) with chunk_shape [1, 2, 3] so
        // chunk (t, 0, 0) has written [-9999, -7, 10] in row 0 and chunk (t, 0, 1) is unwritten.
        let meta = ArrayMeta::from_v3_value(&serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [2, 2, 4],
            "data_type": "int16",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1, 2, 3]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": -9999,
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "dimension_names": ["time", "y", "x"],
            "attributes": {"_FillValue": -9999},
        }))
        .unwrap();
        let t0_bytes: Vec<u8> = [-9999i16, -7, 10, 20, 30, 40]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let t1_bytes: Vec<u8> = [-9999i16, -7, 11, 21, 31, 41]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let mut store = MemoryStore::new();
        store.insert("v/c/0/0/0", t0_bytes);
        store.insert("v/c/1/0/0", t1_bytes);
        // Chunk x=1 (col 3) is intentionally unwritten.

        // 1) ChunkWindowRequest without override: [-9999 -> NaN, -7, 10, unwritten -> NaN]
        let wb_default = ChunkWindowRequest::new("v", &meta, 0, 0, 4, 2)
            .with_band(Some(0))
            .read_chunk_window(&store)
            .await
            .unwrap();
        assert!(wb_default.sample_f64_checked(0, 0).is_nan());
        assert_eq!(wb_default.sample_f64_checked(1, 0), -7.0);
        assert_eq!(wb_default.sample_f64_checked(2, 0), 10.0);
        assert!(wb_default.sample_f64_checked(3, 0).is_nan());

        // 2) ChunkWindowRequest with nodata_override = Some(-7.0): -7 is masked in addition to
        //    the CF sentinel -9999 (TiTiler's Zarr behaviour); the unwritten chunk stays masked.
        let wb_override = ChunkWindowRequest::new("v", &meta, 0, 0, 4, 2)
            .with_band(Some(0))
            .with_nodata_override(Some(-7.0))
            .read_chunk_window(&store)
            .await
            .unwrap();
        assert!(wb_override.sample_f64_checked(0, 0).is_nan());
        assert!(wb_override.sample_f64_checked(1, 0).is_nan());
        assert_eq!(wb_override.sample_f64_checked(2, 0), 10.0);
        assert!(wb_override.sample_f64_checked(3, 0).is_nan());

        // 3) SparseChunksRequest with nodata_override = Some(-7.0): the same additive policy.
        let sparse = SparseChunksRequest::new("v", &meta, &[(0, 0), (1, 0)])
            .with_band(Some(0))
            .with_nodata_override(Some(-7.0))
            .read_sparse_chunks(&store)
            .await
            .unwrap();
        let blk0 = sparse.chunks.get(&(0, 0)).unwrap().as_ref().unwrap();
        assert!(blk0.data.get_f64(0).is_nan());
        assert!(blk0.data.get_f64(1).is_nan());
        assert_eq!(blk0.data.get_f64(2), 10.0);
        assert!(sparse.chunks.get(&(1, 0)).unwrap().is_none());

        // 4) Exact int64 window with nodata_override = Some(-7.0) and non-integer Some(0.5):
        let meta_i64 = ArrayMeta::from_v3_value(&serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [1, 3],
            "data_type": "int64",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1, 3]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": -9999,
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "dimension_names": ["y", "x"],
            "attributes": {"_FillValue": -9999, "missing_value": [-32768]},
        }))
        .unwrap();
        let i64_bytes: Vec<u8> = [-9999i64, -7, -32768]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        store.insert("i64v/c/0/0", i64_bytes);
        let exact_override = ChunkWindowRequest::new("i64v", &meta_i64, 0, 0, 3, 1)
            .read_chunk_window_exact_int64(&store, Some(-7.0))
            .await
            .unwrap();
        assert_eq!(exact_override.sample_i64_checked(0, 0), None);
        assert_eq!(exact_override.sample_i64_checked(1, 0), None);
        assert_eq!(exact_override.sample_i64_checked(2, 0), None);

        let exact_frac = ChunkWindowRequest::new("i64v", &meta_i64, 0, 0, 3, 1)
            .read_chunk_window_exact_int64(&store, Some(0.5))
            .await
            .unwrap();
        // A non-integer override cannot match an int64 sample; the CF sentinels stay masked.
        assert_eq!(exact_frac.sample_i64_checked(0, 0), None);
        assert_eq!(exact_frac.sample_i64_checked(1, 0), Some(-7));
        assert_eq!(exact_frac.sample_i64_checked(2, 0), None);

        // 5) Ordinary window & sparse reads on Int64 and Uint64 with CF sentinels + nodata_override:
        let i64_bytes2: Vec<u8> = [-9999i64, -7, 10]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        store.insert("i64w/c/0/0", i64_bytes2);
        let i64_win = ChunkWindowRequest::new("i64w", &meta_i64, 0, 0, 3, 1)
            .with_nodata_override(Some(-7.0))
            .read_chunk_window(&store)
            .await
            .unwrap();
        let i64_blk = i64_win.blocks[0].as_ref().unwrap();
        assert!(i64_blk.data.get_f64(0).is_nan(), "CF _FillValue -9999 must be masked");
        assert!(i64_blk.data.get_f64(1).is_nan(), "override -7 must be masked on ordinary Int64 window");
        assert_eq!(i64_blk.data.get_f64(2), 10.0);

        let i64_sparse = SparseChunksRequest::new("i64w", &meta_i64, &[(0, 0)])
            .with_nodata_override(Some(-7.0))
            .read_sparse_chunks(&store)
            .await
            .unwrap();
        let i64_sblk = i64_sparse.chunks.get(&(0, 0)).unwrap().as_ref().unwrap();
        assert!(i64_sblk.data.get_f64(0).is_nan());
        assert!(i64_sblk.data.get_f64(1).is_nan());
        assert_eq!(i64_sblk.data.get_f64(2), 10.0);

        let meta_u64 = ArrayMeta::from_v3_value(&serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [1, 3],
            "data_type": "uint64",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1, 3]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": 9999,
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "dimension_names": ["y", "x"],
            "attributes": {"_FillValue": 9999},
        }))
        .unwrap();
        let u64_bytes: Vec<u8> = [9999u64, 7, 10]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        store.insert("u64w/c/0/0", u64_bytes);
        let u64_win = ChunkWindowRequest::new("u64w", &meta_u64, 0, 0, 3, 1)
            .with_nodata_override(Some(7.0))
            .read_chunk_window(&store)
            .await
            .unwrap();
        let u64_blk = u64_win.blocks[0].as_ref().unwrap();
        assert!(u64_blk.data.get_f64(0).is_nan(), "CF _FillValue 9999 must be masked");
        assert!(u64_blk.data.get_f64(1).is_nan(), "override 7 must be masked on ordinary Uint64 window");
        assert_eq!(u64_blk.data.get_f64(2), 10.0);

        let u64_sparse = SparseChunksRequest::new("u64w", &meta_u64, &[(0, 0)])
            .with_nodata_override(Some(7.0))
            .read_sparse_chunks(&store)
            .await
            .unwrap();
        let u64_sblk = u64_sparse.chunks.get(&(0, 0)).unwrap().as_ref().unwrap();
        assert!(u64_sblk.data.get_f64(0).is_nan());
        assert!(u64_sblk.data.get_f64(1).is_nan());
        assert_eq!(u64_sblk.data.get_f64(2), 10.0);
    }

    #[tokio::test]
    async fn decoded_chunk_cache_reuses_decoded_5d_chunk_across_distinct_slices() {
        use std::collections::HashMap;
        use std::sync::Mutex;
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct CachingCountingStore {
            inner: MemoryStore,
            gets: AtomicUsize,
            decoded: Mutex<HashMap<String, Arc<Vec<u8>>>>,
        }

        impl ZarrStore for CachingCountingStore {
            fn get<'a>(
                &'a self,
                key: &'a str,
            ) -> crate::BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
                self.gets.fetch_add(1, Ordering::SeqCst);
                self.inner.get(key)
            }

            fn get_range<'a>(
                &'a self,
                key: &'a str,
                start: u64,
                end: u64,
            ) -> crate::BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
                self.gets.fetch_add(1, Ordering::SeqCst);
                self.inner.get_range(key, start, end)
            }

            fn get_suffix_with_size<'a>(
                &'a self,
                key: &'a str,
                suffix_bytes: u64,
            ) -> crate::BoxFuture<'a, Result<Option<(Vec<u8>, u64)>, ZarrError>> {
                self.inner.get_suffix_with_size(key, suffix_bytes)
            }

            fn has_decoded_chunk_cache(&self) -> bool {
                true
            }

            fn get_decoded_chunk(&self, key: &str) -> Option<Arc<Vec<u8>>> {
                self.decoded.lock().unwrap().get(key).cloned()
            }

            fn put_decoded_chunk(&self, key: &str, bytes: Arc<Vec<u8>>) {
                self.decoded.lock().unwrap().insert(key.to_string(), bytes);
            }
        }

        // 5D cube: (ensemble=2, time=3, level=2, y=4, x=4) in a single chunk [2, 3, 2, 4, 4]
        let meta = ArrayMeta::from_v3_value(&serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [2, 3, 2, 4, 4],
            "data_type": "float32",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 3, 2, 4, 4]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": "NaN",
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "dimension_names": ["ensemble", "time", "level", "y", "x"],
            "attributes": {},
        }))
        .unwrap();

        let mut raw = Vec::with_capacity(2 * 3 * 2 * 4 * 4 * 4);
        for ens in 0..2u32 {
            for t in 0..3u32 {
                for lv in 0..2u32 {
                    for y in 0..4u32 {
                        for x in 0..4u32 {
                            let val = (ens * 1000 + t * 100 + lv * 10 + y * 4 + x) as f32;
                            raw.extend_from_slice(&val.to_le_bytes());
                        }
                    }
                }
            }
        }

        let mut inner = MemoryStore::new();
        inner.insert("cube5d/c/0/0/0/0/0", raw);
        let store = CachingCountingStore {
            inner,
            gets: AtomicUsize::new(0),
            decoded: Mutex::new(HashMap::new()),
        };

        let dims = crate::select::arrange_dims(&meta).unwrap();

        // Read 6 distinct (ensemble, time, level) slices from the SAME 5D chunk.
        for (ens, t, lv) in [(0, 0, 0), (0, 1, 0), (0, 2, 1), (1, 0, 1), (1, 1, 0), (1, 2, 1)] {
            let pinned = [(0usize, ens as u64), (1usize, t as u64), (2usize, lv as u64)];
            let wb = ChunkWindowRequest::new("cube5d", &meta, 0, 0, 4, 4)
                .with_slices(&dims, &pinned)
                .read_chunk_window(&store)
                .await
                .unwrap();
            let blk = wb.blocks[0].as_ref().expect("5D slice block present");
            let expected = (ens * 1000 + t * 100 + lv * 10 + 2 * 4 + 3) as f64;
            assert_eq!(blk.data.get_f64(2 * 4 + 3), expected);
        }

        // Underlying store `get()` must have been called ONLY ONCE across all 6 distinct 5D slices!
        assert_eq!(
            store.gets.load(Ordering::SeqCst),
            1,
            "all 6 distinct 5D slices in the same chunk must share 1 decoded-chunk entry"
        );

        // Sharded 3D array: (time=2, y=4, x=4), shard=[2, 4, 4], inner chunk=[2, 4, 4].
        // Reading t=0 then t=1 must hit the sharded decoded-chunk cache on t=1 (zero extra range GETs).
        let sharded_meta = ArrayMeta::from_v3_value(&serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [2, 4, 4],
            "data_type": "float32",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 4, 4]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": "NaN",
            "codecs": [{
                "name": "sharding_indexed",
                "configuration": {
                    "chunk_shape": [2, 4, 4],
                    "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                    "index_codecs": [
                        {"name": "bytes", "configuration": {"endian": "little"}},
                        {"name": "crc32c"}
                    ],
                    "index_location": "end"
                }
            }],
            "dimension_names": ["time", "y", "x"],
            "attributes": {},
        }))
        .unwrap();
        let mut inner_bytes = Vec::with_capacity(2 * 4 * 4 * 4);
        for t in 0..2u32 {
            for y in 0..4u32 {
                for x in 0..4u32 {
                    inner_bytes.extend_from_slice(&((t * 100 + y * 4 + x) as f32).to_le_bytes());
                }
            }
        }
        let mut shard_blob = inner_bytes.clone();
        let mut index_raw = Vec::with_capacity(20);
        index_raw.extend_from_slice(&0u64.to_le_bytes());
        index_raw.extend_from_slice(&(inner_bytes.len() as u64).to_le_bytes());
        let crc = crc32c::crc32c(&index_raw);
        index_raw.extend_from_slice(&crc.to_le_bytes());
        shard_blob.extend_from_slice(&index_raw);

        let mut sharded_inner = MemoryStore::new();
        sharded_inner.insert("sh3d/c/0/0/0", shard_blob);
        let sharded_store = CachingCountingStore {
            inner: sharded_inner,
            gets: AtomicUsize::new(0),
            decoded: Mutex::new(HashMap::new()),
        };
        let sharded_dims = crate::select::arrange_dims(&sharded_meta).unwrap();
        for t in [0u64, 1u64] {
            let wb = ChunkWindowRequest::new("sh3d", &sharded_meta, 0, 0, 4, 4)
                .with_slices(&sharded_dims, &[(0usize, t)])
                .read_chunk_window(&sharded_store)
                .await
                .unwrap();
            let blk = wb.blocks[0].as_ref().expect("sharded 3D slice present");
            assert_eq!(blk.data.get_f64(2 * 4 + 3), (t as u32 * 100 + 2 * 4 + 3) as f64);
        }
        assert_eq!(
            sharded_store.gets.load(Ordering::SeqCst),
            1,
            "second slice of sharded 3D inner chunk must hit decoded cache with 0 extra range GETs"
        );
    }

    fn encode_test_blosc_lz4(raw: &[u8], typesize: usize, blocksize: usize, shuffle: bool) -> Vec<u8> {
        const BLOSC_DOSHUFFLE: u8 = 0x01;
        const BLOSC_NON_SPLIT: u8 = 0x10;
        const COMP_LZ4: u8 = 1;
        let nbytes = raw.len();
        let nblocks = nbytes.div_ceil(blocksize);
        let mut flags = BLOSC_NON_SPLIT | (COMP_LZ4 << 5);
        if shuffle && typesize > 1 {
            flags |= BLOSC_DOSHUFFLE;
        }
        let header_and_bstarts = 16 + nblocks * 4;
        let mut buf = vec![0u8; header_and_bstarts];
        let mut bstarts = Vec::with_capacity(nblocks);
        for j in 0..nblocks {
            let start = j * blocksize;
            let end = (start + blocksize).min(nbytes);
            let blk = &raw[start..end];
            let filtered: Vec<u8> = if shuffle && typesize > 1 {
                let count = blk.len() / typesize;
                let mut out = vec![0u8; blk.len()];
                for i in 0..count {
                    for b in 0..typesize {
                        out[b * count + i] = blk[i * typesize + b];
                    }
                }
                let rem = count * typesize;
                out[rem..].copy_from_slice(&blk[rem..]);
                out
            } else {
                blk.to_vec()
            };
            let comp = lz4_flex::block::compress(&filtered);
            bstarts.push(buf.len() as i32);
            if comp.len() < filtered.len() {
                buf.extend_from_slice(&(comp.len() as i32).to_le_bytes());
                buf.extend_from_slice(&comp);
            } else {
                buf.extend_from_slice(&(filtered.len() as i32).to_le_bytes());
                buf.extend_from_slice(&filtered);
            }
        }
        let cbytes = buf.len() as i32;
        buf[0] = 2;
        buf[1] = 1;
        buf[2] = flags;
        buf[3] = typesize as u8;
        buf[4..8].copy_from_slice(&(nbytes as i32).to_le_bytes());
        buf[8..12].copy_from_slice(&(blocksize as i32).to_le_bytes());
        buf[12..16].copy_from_slice(&cbytes.to_le_bytes());
        for (j, bs) in bstarts.iter().enumerate() {
            let p = 16 + j * 4;
            buf[p..p + 4].copy_from_slice(&bs.to_le_bytes());
        }
        buf
    }

    #[tokio::test]
    async fn nd_slice_pushdown_density_endian_transposed_and_whole_chunk_validity() {
        use crate::CodecSpec;
        // 1) Dense 2-D [Y, X] and singleton [1, Y, X] must return None from PlaneSlicePlan::try_compile
        //    so they stay on the bulk decode path.
        let dense_codecs = vec![
            CodecSpec {
                name: "bytes".into(),
                configuration: serde_json::json!({ "endian": "little" }),
            },
            CodecSpec {
                name: "blosc".into(),
                configuration: serde_json::json!({
                    "cname": "lz4",
                    "clevel": 1,
                    "shuffle": "shuffle",
                    "typesize": 4,
                    "blocksize": 256,
                }),
            },
        ];
        let mk_meta = |shape: Vec<u64>, endianness: Endianness, codecs: Vec<CodecSpec>, dim_names: Option<Vec<&str>>| ArrayMeta {
            version: ZarrVersion::V3,
            shape: shape.clone(),
            chunk_shape: shape,
            dtype: SampleType::Float32,
            string_dtype: None,
            endianness,
            fill_value: None,
            fill_value_typed: None,
            codecs,
            chunk_key: ChunkKeyEncoding::Default { separator: '/' },
            dimension_names: dim_names.map(|v| v.into_iter().map(|s| Some(s.to_string())).collect()),
            attributes: Default::default(),
            unreadable: None,
            cf_unsigned: false,
        };
        let meta_2d = mk_meta(vec![8, 8], Endianness::Little, dense_codecs.clone(), None);
        assert!(
            PlaneSlicePlan::try_compile(&meta_2d, &[8, 8], &meta_2d.codecs, 0, 1, &[], "c/0/0")
                .unwrap()
                .is_none(),
            "2-D dense plane must use bulk path"
        );
        let meta_singleton = mk_meta(vec![1, 8, 8], Endianness::Little, dense_codecs.clone(), None);
        assert!(
            PlaneSlicePlan::try_compile(
                &meta_singleton,
                &[1, 8, 8],
                &meta_singleton.codecs,
                1,
                2,
                &[(0, 0)],
                "c/0/0/0",
            )
            .unwrap()
            .is_none(),
            "singleton [1, Y, X] dense plane must use bulk path"
        );

        // 2) Transposed Fortran-order [T=4, Y=8, X=8] with Big-Endian f32 + Blosc LZ4:
        //    verify exact parity with full decode across every time slice.
        let (nt, ny, nx) = (4usize, 8usize, 8usize);
        let mut wire = Vec::with_capacity(nt * ny * nx * 4);
        // Stored order [2, 1, 0] -> X slowest, Y middle, T fastest
        for x in 0..nx {
            for y in 0..ny {
                for t in 0..nt {
                    let v = (t * 1000 + y * 10 + x) as f32 + 0.25;
                    wire.extend_from_slice(&v.to_be_bytes());
                }
            }
        }
        let blosc_payload = encode_test_blosc_lz4(&wire, 4, 128, true);
        let codecs = vec![
            CodecSpec {
                name: "transpose".into(),
                configuration: serde_json::json!({ "order": [2, 1, 0] }),
            },
            CodecSpec {
                name: "bytes".into(),
                configuration: serde_json::json!({ "endian": "big" }),
            },
            CodecSpec {
                name: "blosc".into(),
                configuration: serde_json::json!({
                    "cname": "lz4",
                    "clevel": 1,
                    "shuffle": "shuffle",
                    "typesize": 4,
                    "blocksize": 128,
                }),
            },
        ];
        let meta = mk_meta(
            vec![nt as u64, ny as u64, nx as u64],
            Endianness::Big,
            codecs,
            Some(vec!["time", "y", "x"]),
        );
        let mut store = MemoryStore::new();
        store.insert("be3d/c/0/0/0", blosc_payload);
        let dims = crate::select::arrange_dims(&meta).unwrap();
        for t in 0..nt {
            let wb = ChunkWindowRequest::new("be3d", &meta, 0, 0, nx as u32, ny as u32)
                .with_slices(&dims, &[(0usize, t as u64)])
                .read_chunk_window(&store)
                .await
                .unwrap();
            let blk = wb.blocks[0].as_ref().expect("plane present");
            for y in 0..ny {
                for x in 0..nx {
                    let expected = (t * 1000 + y * 10 + x) as f64 + 0.25;
                    assert_eq!(blk.data.get_f64(y * nx + x), expected);
                }
            }
        }

        // 3) Whole-chunk validity: corrupting a block that does NOT intersect slice t=0
        //    must still return an error (matching full-chunk decode semantics).
        let mut c_wire = Vec::with_capacity(nt * ny * nx * 4);
        for t in 0..nt {
            for y in 0..ny {
                for x in 0..nx {
                    let v = (t * 100 + y * 10 + x) as f32;
                    c_wire.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        let mut corrupt_blosc = encode_test_blosc_lz4(&c_wire, 4, 256, true);
        let nblocks = c_wire.len().div_ceil(256);
        let last_bstart_pos = 16 + (nblocks - 1) * 4;
        let last_bstart = i32::from_le_bytes(
            corrupt_blosc[last_bstart_pos..last_bstart_pos + 4]
                .try_into()
                .unwrap(),
        ) as usize;
        corrupt_blosc[last_bstart..last_bstart + 4].copy_from_slice(&(-999i32).to_le_bytes());

        let c_meta = mk_meta(
            vec![nt as u64, ny as u64, nx as u64],
            Endianness::Little,
            dense_codecs,
            Some(vec!["time", "y", "x"]),
        );
        let mut corrupt_store = MemoryStore::new();
        corrupt_store.insert("bad/c/0/0/0", corrupt_blosc);
        let c_dims = crate::select::arrange_dims(&c_meta).unwrap();
        let res = ChunkWindowRequest::new("bad", &c_meta, 0, 0, nx as u32, ny as u32)
            .with_slices(&c_dims, &[(0usize, 0)])
            .read_chunk_window(&corrupt_store)
            .await;
        assert!(
            res.is_err(),
            "corrupt unread Blosc block must still fail under default whole-chunk validity"
        );

        // 4) Overlong raw uncompressed chunk must be rejected (matching full-chunk decode).
        let raw_codecs = vec![CodecSpec {
            name: "bytes".into(),
            configuration: serde_json::json!({ "endian": "little" }),
        }];
        let raw_meta = mk_meta(
            vec![nt as u64, ny as u64, nx as u64],
            Endianness::Little,
            raw_codecs,
            Some(vec!["time", "y", "x"]),
        );
        let mut overlong_wire = c_wire.clone();
        overlong_wire.extend_from_slice(&[0u8; 4]);
        let mut overlong_store = MemoryStore::new();
        overlong_store.insert("over/c/0/0/0", overlong_wire);
        let raw_dims = crate::select::arrange_dims(&raw_meta).unwrap();
        assert!(
            ChunkWindowRequest::new("over", &raw_meta, 0, 0, nx as u32, ny as u32)
                .with_slices(&raw_dims, &[(0usize, 0)])
                .read_chunk_window(&overlong_store)
                .await
                .is_err(),
            "overlong raw chunk must fail pushdown identically to full decode"
        );

        // 5) Unwritten chunk exceeding 128 MiB decode cap with fill_value must succeed without
        //    tripping planner errors: valid v3 storage fill materializes the 2-D plane, while
        //    masked (NaN) storage fill returns None.
        let mut huge_meta = mk_meta(
            vec![48, 1024, 1024],
            Endianness::Little,
            vec![CodecSpec {
                name: "bytes".into(),
                configuration: serde_json::json!({ "endian": "little" }),
            }],
            Some(vec!["time", "y", "x"]),
        );
        huge_meta.fill_value = Some(0.0);
        let empty_store = MemoryStore::new();
        let huge_dims = crate::select::arrange_dims(&huge_meta).unwrap();
        let huge_wb = ChunkWindowRequest::new("empty", &huge_meta, 0, 0, 1024, 1024)
            .with_slices(&huge_dims, &[(0usize, 0)])
            .read_chunk_window(&empty_store)
            .await
            .unwrap();
        assert!(huge_wb.blocks[0].is_some());
        assert_eq!(huge_wb.sample_f64_checked(0, 0), 0.0);
        huge_meta.fill_value = Some(f64::NAN);
        let huge_nan_wb = ChunkWindowRequest::new("empty", &huge_meta, 0, 0, 1024, 1024)
            .with_slices(&huge_dims, &[(0usize, 0)])
            .read_chunk_window(&empty_store)
            .await
            .unwrap();
        assert!(huge_nan_wb.blocks[0].is_none());

        // 6) Repeated `bytes` stage must be declined by PlaneSlicePlan::try_compile.
        let double_bytes = vec![
            CodecSpec {
                name: "bytes".into(),
                configuration: serde_json::json!({ "endian": "big" }),
            },
            CodecSpec {
                name: "bytes".into(),
                configuration: serde_json::json!({ "endian": "big" }),
            },
        ];
        let dbl_meta = mk_meta(
            vec![nt as u64, ny as u64, nx as u64],
            Endianness::Big,
            double_bytes,
            Some(vec!["time", "y", "x"]),
        );
        assert!(
            PlaneSlicePlan::try_compile(
                &dbl_meta,
                &dbl_meta.chunk_shape,
                &dbl_meta.codecs,
                1,
                2,
                &[(0, 0)],
                "c/0/0/0",
            )
            .unwrap()
            .is_none(),
            "repeated bytes stage must fall back to full decode"
        );

        // 7) Empty codec chain with Big endianness must match full decode (no spurious byte swap).
        let mut empty_meta = mk_meta(
            vec![2, 1, 1],
            Endianness::Big,
            vec![],
            Some(vec!["time", "y", "x"]),
        );
        empty_meta.dtype = SampleType::Uint16;
        let empty_plan = PlaneSlicePlan::try_compile(
            &empty_meta,
            &empty_meta.chunk_shape,
            &empty_meta.codecs,
            1,
            2,
            &[(0, 0)],
            "0.0.0",
        )
        .unwrap()
        .expect("non-dense empty-codec chunk compiles");
        let raw_u16 = [0x00u8, 0x01u8, 0x00u8, 0x02u8];
        let pushdown_bytes = empty_plan.extract_plane_bytes(&raw_u16, "0.0.0").unwrap();
        let full_bytes = crate::codecs::decode_chunk_bytes(&empty_meta, &raw_u16, "0.0.0").unwrap();
        assert_eq!(pushdown_bytes.as_ref(), &full_bytes[..2]);
    }

    #[tokio::test]
    async fn consolidated_only_v2_and_v3_exact_int64_storage_fill_1628() {
        // Consolidated-only v2 store (NO per-array `.zarray` key in store!):
        // fill_value = 2^53 + 1 = 9007199254740993, neighbor = 2^53 = 9007199254740992.
        // Without typed storage fill on `ArrayMeta`, `f64` rounds 2^53+1 to 2^53 and
        // either masks the valid neighbor or fails to mask the fill value!
        let fill_i64: i64 = 9_007_199_254_740_993;
        let valid_i64: i64 = 9_007_199_254_740_992;
        let zmeta_v2 = serde_json::json!({
            "zarr_consolidated_format": 1,
            "metadata": {
                ".zgroup": { "zarr_format": 2 },
                "band/.zarray": {
                    "zarr_format": 2,
                    "shape": [2, 2],
                    "chunks": [2, 2],
                    "dtype": "<i8",
                    "compressor": null,
                    "fill_value": fill_i64,
                    "order": "C",
                    "filters": null
                },
                "band/.zattrs": { "_ARRAY_DIMENSIONS": ["y", "x"] }
            }
        });
        let mut store = MemoryStore::default();
        store.insert(".zmetadata", serde_json::to_vec(&zmeta_v2).unwrap());
        let mut chunk_bytes = Vec::with_capacity(4 * 8);
        for v in [fill_i64, valid_i64, valid_i64, fill_i64] {
            chunk_bytes.extend_from_slice(&v.to_le_bytes());
        }
        store.insert("band/0.0", chunk_bytes);

        let arr = crate::ZarrArray::open(&store, "band").await.unwrap();
        assert_eq!(arr.meta().storage_fill_i64(), Some(fill_i64));
        let win = arr
            .read_cf_window(PixelWindow::new(0..2, 0..2).unwrap())
            .await
            .unwrap();
        assert_eq!(win.validity(), Some(&[false, true, true, false][..]));

        // Uint64 `u64::MAX` fill_value via numeric string in v2 + CF `_Unsigned` reinterpretation:
        let u64_meta = ArrayMeta::from_v2(
            br#"{"zarr_format":2,"shape":[2,2],"chunks":[2,2],"dtype":"<u8","compressor":null,"fill_value":"18446744073709551615","order":"C","filters":null}"#,
            None,
        )
        .unwrap();
        assert_eq!(u64_meta.storage_fill_u64(), Some(u64::MAX));
        let u64_nodata = resolve_exact_int64_nodata(&u64_meta).unwrap();
        assert!(matches!(u64_nodata, ExactInt64NodataList::U64(ref v) if v == &[u64::MAX]));

        // Zarr v3 storage fill_value = 2^53+1 without CF `_FillValue`: unwritten chunk materializes
        // exact 2^53+1, while written sample equal to 2^53+1 stays valid!
        let v3_meta = ArrayMeta::from_v3(
            br#"{"zarr_format":3,"node_type":"array","shape":[2,2],"data_type":"int64","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2,2]}},"chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},"fill_value":9007199254740993,"codecs":[{"name":"bytes","configuration":{"endian":"little"}}],"dimension_names":["y","x"],"attributes":{}}"#,
        )
        .unwrap();
        assert_eq!(v3_meta.storage_fill_i64(), Some(fill_i64));
        assert!(
            resolve_exact_int64_nodata(&v3_meta).is_none(),
            "v3 storage fill_value alone must not mark written samples as nodata"
        );
    }

    #[tokio::test]
    async fn window_read_does_not_mix_warm_and_cold_siblings_across_shard_replacement_1703() {
        use std::sync::Mutex;

        fn build_two_chunk_shard(c0: &[u8], c1: &[u8]) -> Vec<u8> {
            let mut buf = Vec::new();
            let off0 = 0u64;
            let len0 = c0.len() as u64;
            buf.extend_from_slice(c0);
            let off1 = buf.len() as u64;
            let len1 = c1.len() as u64;
            buf.extend_from_slice(c1);
            let mut idx = Vec::new();
            for v in [off0, len0, off1, len1] {
                idx.extend_from_slice(&v.to_le_bytes());
            }
            let crc = crc32c::crc32c(&idx);
            buf.extend_from_slice(&idx);
            buf.extend_from_slice(&crc.to_le_bytes());
            buf
        }

        struct DecodedCachingShardStore {
            shard: Mutex<(String, Vec<u8>)>,
            decoded: Mutex<HashMap<String, Arc<Vec<u8>>>>,
        }

        impl ZarrStore for DecodedCachingShardStore {
            fn has_decoded_chunk_cache(&self) -> bool {
                true
            }

            fn get_decoded_chunk(&self, key: &str) -> Option<Arc<Vec<u8>>> {
                self.decoded.lock().unwrap().get(key).cloned()
            }

            fn put_decoded_chunk(&self, key: &str, bytes: Arc<Vec<u8>>) {
                self.decoded.lock().unwrap().insert(key.to_string(), bytes);
            }

            fn get<'a>(&'a self, _key: &'a str) -> crate::BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
                Box::pin(async { Ok(None) })
            }

            fn get_suffix_with_size_and_validator<'a>(
                &'a self,
                _key: &'a str,
                suffix_bytes: u64,
            ) -> crate::BoxFuture<
                'a,
                Result<Option<crate::store::SuffixWithSizeAndValidator>, ZarrError>,
            > {
                Box::pin(async move {
                    let (rev, bytes) = self.shard.lock().unwrap().clone();
                    let total = bytes.len() as u64;
                    let start = total.saturating_sub(suffix_bytes) as usize;
                    Ok(Some((bytes[start..].to_vec(), total, Some(rev))))
                })
            }

            fn get_shard_index_tail<'a>(
                &'a self,
                key: &'a str,
                index_bytes: u64,
                _demanded_chunks: usize,
                _total_inner_chunks: usize,
                _uncompressed_shard_bytes: u64,
            ) -> crate::BoxFuture<'a, Result<Option<crate::ShardIndexTail>, ZarrError>> {
                Box::pin(async move {
                    let Some((raw, total_size, validator)) = self
                        .get_suffix_with_size_and_validator(key, index_bytes)
                        .await?
                    else {
                        return Ok(None);
                    };
                    let start = total_size.saturating_sub(raw.len() as u64);
                    Ok(Some(crate::ShardIndexTail {
                        raw,
                        start,
                        total_size,
                        validator,
                    }))
                })
            }

            fn get_range_validated<'a>(
                &'a self,
                key: &'a str,
                start: u64,
                end: u64,
                validator: Option<&'a str>,
            ) -> crate::BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
                let key = key.to_string();
                let expected = validator.map(str::to_string);
                Box::pin(async move {
                    let (rev, bytes) = self.shard.lock().unwrap().clone();
                    if let Some(ref exp) = expected
                        && *exp != rev
                    {
                        return Err(ZarrError::SourceChanged { key });
                    }
                    Ok(Some(bytes[start as usize..end as usize].to_vec()))
                })
            }
        }

        // 2x4 float32 array with 1 shard of shape [2, 4] and 2 inner chunks of shape [2, 2].
        let meta = ArrayMeta::from_v3(
            br#"{
                "zarr_format": 3,
                "node_type": "array",
                "shape": [2, 4],
                "data_type": "float32",
                "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 4]}},
                "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                "fill_value": "NaN",
                "codecs": [{
                    "name": "sharding_indexed",
                    "configuration": {
                        "chunk_shape": [2, 2],
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                        "index_codecs": [
                            {"name": "bytes", "configuration": {"endian": "little"}},
                            {"name": "crc32c"}
                        ],
                        "index_location": "end"
                    }
                }],
                "dimension_names": ["y", "x"],
                "attributes": {}
            }"#,
        )
        .unwrap();

        let a0: Vec<u8> = [1.0f32; 4].iter().flat_map(|v| v.to_le_bytes()).collect();
        let a1: Vec<u8> = [2.0f32; 4].iter().flat_map(|v| v.to_le_bytes()).collect();
        let b0: Vec<u8> = [10.0f32; 4].iter().flat_map(|v| v.to_le_bytes()).collect();
        let b1: Vec<u8> = [20.0f32; 4].iter().flat_map(|v| v.to_le_bytes()).collect();

        let store = DecodedCachingShardStore {
            shard: Mutex::new(("rev-A".to_string(), build_two_chunk_shard(&a0, &a1))),
            decoded: Mutex::new(HashMap::new()),
        };

        let dims = arrange_dims(&meta).unwrap();
        let grid = ChunkGridDims {
            ifd_w: 4,
            ifd_h: 2,
            tile_w: 2,
            tile_h: 2,
        };
        let caps = ZarrCaps::default();

        // 1. Warm ONLY inner chunk (0, 0) from shard revision A.
        let req_warm = ChunkCoordsReadRequest {
            array_prefix: "",
            meta: &meta,
            grid,
            coords: &[(0, 0)],
            max_concurrency: 2,
            caps: &caps,
            nodata_override: None,
        };
        let warm_blocks =
            read_chunk_coords_with_slices_and_caps(&store, &req_warm, &dims, &[])
                .await
                .unwrap();
        assert_eq!(
            warm_blocks[0].as_ref().unwrap().data.as_f32_slice(),
            Some(&[1.0f32; 4][..])
        );

        // 2. Replace the shard with revision B (distinct values for BOTH inner chunks).
        *store.shard.lock().unwrap() = ("rev-B".to_string(), build_two_chunk_shard(&b0, &b1));

        // 3. Request BOTH inner chunks (0, 0) [warm from A] and (1, 0) [cold from B] in one window:
        //    window MUST NOT mix A and B — both blocks must come from revision B!
        let req_both = ChunkCoordsReadRequest {
            array_prefix: "",
            meta: &meta,
            grid,
            coords: &[(0, 0), (1, 0)],
            max_concurrency: 2,
            caps: &caps,
            nodata_override: None,
        };
        let both_blocks =
            read_chunk_coords_with_slices_and_caps(&store, &req_both, &dims, &[])
                .await
                .unwrap();
        assert_eq!(
            both_blocks[0].as_ref().unwrap().data.as_f32_slice(),
            Some(&[10.0f32; 4][..]),
            "warm sibling block (0, 0) must be refreshed to rev-B, not left at rev-A"
        );
        assert_eq!(
            both_blocks[1].as_ref().unwrap().data.as_f32_slice(),
            Some(&[20.0f32; 4][..]),
            "cold sibling block (1, 0) must be rev-B"
        );
    }

    #[tokio::test]
    async fn window_read_does_not_mix_two_warm_siblings_from_different_shard_revisions() {
        use std::sync::Mutex;

        fn build_two_chunk_shard(c0: &[u8], c1: &[u8]) -> Vec<u8> {
            let mut buf = Vec::new();
            let off0 = 0u64;
            let len0 = c0.len() as u64;
            buf.extend_from_slice(c0);
            let off1 = buf.len() as u64;
            let len1 = c1.len() as u64;
            buf.extend_from_slice(c1);
            let mut idx = Vec::new();
            for v in [off0, len0, off1, len1] {
                idx.extend_from_slice(&v.to_le_bytes());
            }
            let crc = crc32c::crc32c(&idx);
            buf.extend_from_slice(&idx);
            buf.extend_from_slice(&crc.to_le_bytes());
            buf
        }

        struct DecodedCachingShardStore {
            shard: Mutex<(String, Vec<u8>)>,
            decoded: Mutex<HashMap<String, Arc<Vec<u8>>>>,
        }

        impl ZarrStore for DecodedCachingShardStore {
            fn has_decoded_chunk_cache(&self) -> bool {
                true
            }

            fn get_decoded_chunk(&self, key: &str) -> Option<Arc<Vec<u8>>> {
                self.decoded.lock().unwrap().get(key).cloned()
            }

            fn put_decoded_chunk(&self, key: &str, bytes: Arc<Vec<u8>>) {
                self.decoded.lock().unwrap().insert(key.to_string(), bytes);
            }

            fn get<'a>(&'a self, _key: &'a str) -> crate::BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
                Box::pin(async { Ok(None) })
            }

            fn get_suffix_with_size_and_validator<'a>(
                &'a self,
                _key: &'a str,
                suffix_bytes: u64,
            ) -> crate::BoxFuture<
                'a,
                Result<Option<crate::store::SuffixWithSizeAndValidator>, ZarrError>,
            > {
                Box::pin(async move {
                    let (rev, bytes) = self.shard.lock().unwrap().clone();
                    let total = bytes.len() as u64;
                    let start = total.saturating_sub(suffix_bytes) as usize;
                    Ok(Some((bytes[start..].to_vec(), total, Some(rev))))
                })
            }

            fn get_shard_index_tail<'a>(
                &'a self,
                key: &'a str,
                index_bytes: u64,
                _demanded_chunks: usize,
                _total_inner_chunks: usize,
                _uncompressed_shard_bytes: u64,
            ) -> crate::BoxFuture<'a, Result<Option<crate::ShardIndexTail>, ZarrError>> {
                Box::pin(async move {
                    let Some((raw, total_size, validator)) = self
                        .get_suffix_with_size_and_validator(key, index_bytes)
                        .await?
                    else {
                        return Ok(None);
                    };
                    let start = total_size.saturating_sub(raw.len() as u64);
                    Ok(Some(crate::ShardIndexTail {
                        raw,
                        start,
                        total_size,
                        validator,
                    }))
                })
            }

            fn get_range_validated<'a>(
                &'a self,
                key: &'a str,
                start: u64,
                end: u64,
                validator: Option<&'a str>,
            ) -> crate::BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
                let key = key.to_string();
                let expected = validator.map(str::to_string);
                Box::pin(async move {
                    let (rev, bytes) = self.shard.lock().unwrap().clone();
                    if let Some(ref exp) = expected
                        && *exp != rev
                    {
                        return Err(ZarrError::SourceChanged { key });
                    }
                    Ok(Some(bytes[start as usize..end as usize].to_vec()))
                })
            }
        }

        let meta = ArrayMeta::from_v3(
            br#"{
                "zarr_format": 3,
                "node_type": "array",
                "shape": [2, 4],
                "data_type": "float32",
                "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 4]}},
                "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                "fill_value": "NaN",
                "codecs": [{
                    "name": "sharding_indexed",
                    "configuration": {
                        "chunk_shape": [2, 2],
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                        "index_codecs": [
                            {"name": "bytes", "configuration": {"endian": "little"}},
                            {"name": "crc32c"}
                        ],
                        "index_location": "end"
                    }
                }],
                "dimension_names": ["y", "x"],
                "attributes": {}
            }"#,
        )
        .unwrap();

        let a0: Vec<u8> = [1.0f32; 4].iter().flat_map(|v| v.to_le_bytes()).collect();
        let a1: Vec<u8> = [2.0f32; 4].iter().flat_map(|v| v.to_le_bytes()).collect();
        let b0: Vec<u8> = [10.0f32; 4].iter().flat_map(|v| v.to_le_bytes()).collect();
        let b1: Vec<u8> = [20.0f32; 4].iter().flat_map(|v| v.to_le_bytes()).collect();

        let store = DecodedCachingShardStore {
            shard: Mutex::new(("rev-A".to_string(), build_two_chunk_shard(&a0, &a1))),
            decoded: Mutex::new(HashMap::new()),
        };

        let dims = arrange_dims(&meta).unwrap();
        let grid = ChunkGridDims {
            ifd_w: 4,
            ifd_h: 2,
            tile_w: 2,
            tile_h: 2,
        };
        let caps = ZarrCaps::default();

        // 1. Warm chunk (0, 0) at rev-A.
        let req0 = ChunkCoordsReadRequest {
            array_prefix: "",
            meta: &meta,
            grid,
            coords: &[(0, 0)],
            max_concurrency: 2,
            caps: &caps,
            nodata_override: None,
        };
        let b_a0 = read_chunk_coords_with_slices_and_caps(&store, &req0, &dims, &[])
            .await
            .unwrap();
        assert_eq!(b_a0[0].as_ref().unwrap().data.as_f32_slice(), Some(&[1.0f32; 4][..]));

        // 2. Replace shard with rev-B, then warm chunk (1, 0) at rev-B.
        *store.shard.lock().unwrap() = ("rev-B".to_string(), build_two_chunk_shard(&b0, &b1));
        let req1 = ChunkCoordsReadRequest {
            array_prefix: "",
            meta: &meta,
            grid,
            coords: &[(1, 0)],
            max_concurrency: 2,
            caps: &caps,
            nodata_override: None,
        };
        let b_b1 = read_chunk_coords_with_slices_and_caps(&store, &req1, &dims, &[])
            .await
            .unwrap();
        assert_eq!(b_b1[0].as_ref().unwrap().data.as_f32_slice(), Some(&[20.0f32; 4][..]));

        // 3. Now BOTH (0, 0) [rev-A] and (1, 0) [rev-B] are warm in the decoded cache.
        //    A window covering both must detect the validator mismatch and return [10, 20], not [1, 20].
        let req_both = ChunkCoordsReadRequest {
            array_prefix: "",
            meta: &meta,
            grid,
            coords: &[(0, 0), (1, 0)],
            max_concurrency: 2,
            caps: &caps,
            nodata_override: None,
        };
        let both_blocks =
            read_chunk_coords_with_slices_and_caps(&store, &req_both, &dims, &[])
                .await
                .unwrap();
        assert_eq!(
            both_blocks[0].as_ref().unwrap().data.as_f32_slice(),
            Some(&[10.0f32; 4][..]),
            "double-warm window must not return stale rev-A chunk alongside rev-B sibling"
        );
        assert_eq!(
            both_blocks[1].as_ref().unwrap().data.as_f32_slice(),
            Some(&[20.0f32; 4][..]),
            "double-warm window must return rev-B chunk (1, 0)"
        );
    }

    #[test]
    fn chunk_window_u64_count_prevents_32bit_overflow_1687() {
        let win = ChunkWindow {
            ifd_w: u32::MAX,
            ifd_h: u32::MAX,
            tile_w: 1,
            tile_h: 1,
            tx0: 0,
            ty0: 0,
            grid_w: 65_536,
            grid_h: 65_536,
        };
        assert_eq!(win.chunk_count_u64(), 1u64 << 32);
        let meta = ArrayMeta::from_v3(
            br#"{"zarr_format":3,"node_type":"array","shape":[65536,65536],"data_type":"float32","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[1,1]}},"chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},"codecs":[{"name":"bytes","configuration":{"endian":"little"}}],"dimension_names":["y","x"],"attributes":{}}"#,
        )
        .unwrap();
        let err = win.check_caps(&meta, &ZarrCaps::default()).unwrap_err();
        assert!(matches!(err, ZarrError::CapExceeded { kind: "covering chunk count", .. }));
    }

    #[tokio::test]
    async fn valid_range_handles_exact_int64_cf_unsigned_f32_endpoint_and_cap_1857() {
        // 1. Exact int64 window export applies valid_max without f64 conversion.
        let i64_meta = ArrayMeta::from_v3(
            br#"{"zarr_format":3,"node_type":"array","shape":[2,2],"data_type":"int64","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2,2]}},"chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},"codecs":[{"name":"bytes","configuration":{"endian":"little"}}],"dimension_names":["y","x"],"attributes":{"valid_max":100}}"#,
        )
        .unwrap();
        let mut i64_store = MemoryStore::new();
        let mut i64_bytes = Vec::new();
        for v in [99_i64, 100, 101, 102] {
            i64_bytes.extend_from_slice(&v.to_le_bytes());
        }
        i64_store.insert("c/0/0", i64_bytes);
        let exact_win = ChunkWindowRequest::new("", &i64_meta, 0, 0, 2, 2)
            .read_chunk_window_exact_int64(&i64_store, None)
            .await
            .unwrap();
        assert_eq!(exact_win.sample_i64_checked(0, 0), Some(99));
        assert_eq!(exact_win.sample_i64_checked(1, 0), Some(100));
        assert_eq!(exact_win.sample_i64_checked(0, 1), None);
        assert_eq!(exact_win.sample_i64_checked(1, 1), None);

        // 2. CF `_Unsigned: "true"` int16 with valid_range [0, -2] -> [0, 65534].
        let u16_meta = ArrayMeta::from_v3(
            br#"{"zarr_format":3,"node_type":"array","shape":[2,2],"data_type":"int16","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2,2]}},"chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},"codecs":[{"name":"bytes","configuration":{"endian":"little"}}],"dimension_names":["y","x"],"attributes":{"_Unsigned":"true","valid_range":[0,-2]}}"#,
        )
        .unwrap();
        let vr_u16 = ValidRangeFilter::from_meta(&u16_meta);
        assert!(!vr_u16.rejects_f64(0.0));
        assert!(!vr_u16.rejects_f64(65534.0));
        assert!(vr_u16.rejects_f64(65535.0));

        // 3. Float32 inclusive endpoint `valid_max: 0.1` accepts `0.1f32` and rejects next representable f32.
        let f32_meta = ArrayMeta::from_v3(
            br#"{"zarr_format":3,"node_type":"array","shape":[2,2],"data_type":"float32","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2,2]}},"chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},"codecs":[{"name":"bytes","configuration":{"endian":"little"}}],"dimension_names":["y","x"],"attributes":{"valid_max":0.1}}"#,
        )
        .unwrap();
        let vr_f32 = ValidRangeFilter::from_meta(&f32_meta);
        let endpoint = 0.1_f32;
        let next_up = f32::from_bits(endpoint.to_bits() + 1);
        assert!(!vr_f32.rejects_f64(f64::from(endpoint)), "inclusive 0.1f32 endpoint must be accepted");
        assert!(vr_f32.rejects_f64(f64::from(next_up)), "next f32 above 0.1 must be rejected");

        // 4. `check_caps` accounts for U8 -> F32 promotion (4 bytes/sample) when valid_range is active.
        let u8_meta = ArrayMeta::from_v3(
            br#"{"zarr_format":3,"node_type":"array","shape":[4,4],"data_type":"uint8","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[4,4]}},"chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},"codecs":[{"name":"bytes","configuration":{"endian":"little"}}],"dimension_names":["y","x"],"attributes":{"valid_range":[1,250]}}"#,
        )
        .unwrap();
        let win = ChunkWindow::from_pixel_window(&u8_meta, 0, 0, 4, 4).unwrap();
        let tight_caps = ZarrCaps {
            max_decoded_window_bytes: 32, // fits 16*1B u8, must reject 16*4B=64B promoted f32
            ..ZarrCaps::default()
        };
        assert!(matches!(
            win.check_caps(&u8_meta, &tight_caps),
            Err(ZarrError::CapExceeded { kind: "decoded window bytes", computed: 64, cap: 32 })
        ));
    }

    #[tokio::test]
    async fn zarr_v3_unwritten_chunk_materializes_valid_storage_fill_1878() {
        let u16_bytes = |vals: &[u16]| -> Vec<u8> {
            vals.iter().flat_map(|v| v.to_le_bytes()).collect()
        };
        let build_shard = |inner_chunks: &[Option<&[u8]>]| -> Vec<u8> {
            let mut shard = Vec::new();
            let mut index = Vec::new();
            for chunk in inner_chunks {
                match chunk {
                    Some(raw) => {
                        let off = shard.len() as u64;
                        let len = raw.len() as u64;
                        index.extend_from_slice(&off.to_le_bytes());
                        index.extend_from_slice(&len.to_le_bytes());
                        shard.extend_from_slice(raw);
                    }
                    None => {
                        index.extend_from_slice(&u64::MAX.to_le_bytes());
                        index.extend_from_slice(&u64::MAX.to_le_bytes());
                    }
                }
            }
            shard.extend_from_slice(&index);
            shard
        };

        let left = u16_bytes(&[1, 3, 2, 4]);
        let fill_chunk = u16_bytes(&[7, 7, 7, 7]);

        // 1. Unsharded 2D uint16 [2, 4], chunk [2, 2], storage fill_value=7:
        //    sparse (right chunk unwritten) vs explicit (right chunk physically written [7,7,7,7]).
        let make_unsharded = |attrs: serde_json::Value| {
            ArrayMeta::from_v3_value(&serde_json::json!({
                "zarr_format": 3,
                "node_type": "array",
                "shape": [2, 4],
                "data_type": "uint16",
                "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2]}},
                "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                "fill_value": 7,
                "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                "dimension_names": ["y", "x"],
                "attributes": attrs,
            }))
            .unwrap()
        };
        let make_sharded = |attrs: serde_json::Value| {
            ArrayMeta::from_v3_value(&serde_json::json!({
                "zarr_format": 3,
                "node_type": "array",
                "shape": [2, 4],
                "data_type": "uint16",
                "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 4]}},
                "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                "fill_value": 7,
                "codecs": [{
                    "name": "sharding_indexed",
                    "configuration": {
                        "chunk_shape": [2, 2],
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                        "index_codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                        "index_location": "end"
                    }
                }],
                "dimension_names": ["y", "x"],
                "attributes": attrs,
            }))
            .unwrap()
        };

        let mut sparse_unsharded = MemoryStore::new();
        sparse_unsharded.insert("elev/c/0/0", left.clone());
        let mut explicit_unsharded = MemoryStore::new();
        explicit_unsharded.insert("elev/c/0/0", left.clone());
        explicit_unsharded.insert("elev/c/0/1", fill_chunk.clone());

        let mut sparse_sharded = MemoryStore::new();
        sparse_sharded.insert("elev/c/0/0", build_shard(&[Some(&left), None]));
        let mut explicit_sharded = MemoryStore::new();
        explicit_sharded.insert("elev/c/0/0", build_shard(&[Some(&left), Some(&fill_chunk)]));

        let expected_valid = [1.0, 3.0, 7.0, 7.0, 2.0, 4.0, 7.0, 7.0];
        for (meta_no_cf, meta_cf_fill, sparse, explicit, label) in [
            (
                make_unsharded(serde_json::json!({})),
                make_unsharded(serde_json::json!({"_FillValue": 7})),
                &sparse_unsharded,
                &explicit_unsharded,
                "unsharded",
            ),
            (
                make_sharded(serde_json::json!({})),
                make_sharded(serde_json::json!({"_FillValue": 7})),
                &sparse_sharded,
                &explicit_sharded,
                "sharded",
            ),
        ] {
            let wb_sparse = read_chunk_window(sparse, "elev", &meta_no_cf, 0, 0, 4, 2)
                .await
                .unwrap();
            let wb_explicit = read_chunk_window(explicit, "elev", &meta_no_cf, 0, 0, 4, 2)
                .await
                .unwrap();
            for y in 0..2 {
                for x in 0..4 {
                    let want = expected_valid[(y * 4 + x) as usize];
                    assert_eq!(
                        wb_sparse.sample_f64_checked(x, y),
                        want,
                        "{label} sparse ({x},{y})"
                    );
                    assert_eq!(
                        wb_explicit.sample_f64_checked(x, y),
                        want,
                        "{label} explicit ({x},{y})"
                    );
                }
            }

            // Control: explicit CF `_FillValue: 7` masks the fill chunk in BOTH stores.
            let wb_cf_sparse = read_chunk_window(sparse, "elev", &meta_cf_fill, 0, 0, 4, 2)
                .await
                .unwrap();
            let wb_cf_explicit = read_chunk_window(explicit, "elev", &meta_cf_fill, 0, 0, 4, 2)
                .await
                .unwrap();
            for y in 0..2 {
                for x in 0..4 {
                    let s = wb_cf_sparse.sample_f64_checked(x, y);
                    let e = wb_cf_explicit.sample_f64_checked(x, y);
                    if x >= 2 {
                        assert!(s.is_nan(), "{label} CF sparse ({x},{y}) should be NaN");
                        assert!(e.is_nan(), "{label} CF explicit ({x},{y}) should be NaN");
                    } else {
                        assert_eq!(s, expected_valid[(y * 4 + x) as usize]);
                        assert_eq!(e, expected_valid[(y * 4 + x) as usize]);
                    }
                }
            }
        }

        // 2. Exact uint64 path: unwritten chunk with storage fill > 2^53 materializes exact value,
        //    and explicit CF `_FillValue` masks it.
        let big_fill: u64 = (1u64 << 53) + 77;
        let meta_u64_valid = ArrayMeta::from_v3_value(&serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [2, 4],
            "data_type": "uint64",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": big_fill,
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "dimension_names": ["y", "x"],
            "attributes": {},
        }))
        .unwrap();
        let meta_u64_masked = ArrayMeta::from_v3_value(&serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [2, 4],
            "data_type": "uint64",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": big_fill,
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "dimension_names": ["y", "x"],
            "attributes": {"_FillValue": big_fill},
        }))
        .unwrap();
        let mut u64_store = MemoryStore::new();
        let u64_left: Vec<u8> = [10u64, 20, 30, 40]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        u64_store.insert("u64v/c/0/0", u64_left);
        let win_valid = ChunkWindowRequest::new("u64v", &meta_u64_valid, 0, 0, 4, 2)
            .read_chunk_window_exact_int64(&u64_store, None)
            .await
            .unwrap();
        assert_eq!(win_valid.sample_u64_checked(0, 0), Some(10));
        assert_eq!(win_valid.sample_u64_checked(2, 0), Some(big_fill));
        let win_masked = ChunkWindowRequest::new("u64v", &meta_u64_masked, 0, 0, 4, 2)
            .read_chunk_window_exact_int64(&u64_store, None)
            .await
            .unwrap();
        assert_eq!(win_masked.sample_u64_checked(0, 0), Some(10));
        assert_eq!(win_masked.sample_u64_checked(2, 0), None);

        // 3. 3D temporal reduction and timeseries slab: unwritten time chunk matches written fill chunk.
        let make_3d = |attrs: serde_json::Value| {
            ArrayMeta::from_v3_value(&serde_json::json!({
                "zarr_format": 3,
                "node_type": "array",
                "shape": [2, 2, 2],
                "data_type": "uint16",
                "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1, 2, 2]}},
                "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                "fill_value": 7,
                "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                "dimension_names": ["time", "y", "x"],
                "attributes": attrs,
            }))
            .unwrap()
        };
        let meta_3d_valid = make_3d(serde_json::json!({}));
        let meta_3d_masked = make_3d(serde_json::json!({"_FillValue": 7}));
        let dims_3d = crate::select::arrange_dims(&meta_3d_valid).unwrap();
        let t0 = u16_bytes(&[1, 3, 2, 4]);
        let mut sparse_3d = MemoryStore::new();
        sparse_3d.insert("t3/c/0/0/0", t0.clone());
        let mut explicit_3d = MemoryStore::new();
        explicit_3d.insert("t3/c/0/0/0", t0);
        explicit_3d.insert("t3/c/1/0/0", fill_chunk.clone());

        let slices = [
            TemporalSlice { slice_idx: 0, t_val: 0.0, is_last: false },
            TemporalSlice { slice_idx: 1, t_val: 1.0, is_last: true },
        ];
        let tr_sparse = TemporalWindowRequest::new(
            "t3",
            &meta_3d_valid,
            &dims_3d,
            TemporalOp::Mean,
            &slices,
            PixelWindow::new(0..2, 0..2).unwrap(),
        )
        .read_temporal_window(&sparse_3d)
        .await
        .unwrap();
        let tr_explicit = TemporalWindowRequest::new(
            "t3",
            &meta_3d_valid,
            &dims_3d,
            TemporalOp::Mean,
            &slices,
            PixelWindow::new(0..2, 0..2).unwrap(),
        )
        .read_temporal_window(&explicit_3d)
        .await
        .unwrap();
        // Mean of [1, 7] = 4.0, [3, 7] = 5.0, [2, 7] = 4.5, [4, 7] = 5.5
        for (x, y, want) in [(0, 0, 4.0), (1, 0, 5.0), (0, 1, 4.5), (1, 1, 5.5)] {
            assert_eq!(tr_sparse.sample_f64_checked(x, y), want);
            assert_eq!(tr_explicit.sample_f64_checked(x, y), want);
        }

        // Control: CF `_FillValue: 7` masks t=1 in BOTH sparse and explicit 3D stores -> mean equals t=0.
        let tr_cf_sparse = TemporalWindowRequest::new(
            "t3",
            &meta_3d_masked,
            &dims_3d,
            TemporalOp::Mean,
            &slices,
            PixelWindow::new(0..2, 0..2).unwrap(),
        )
        .read_temporal_window(&sparse_3d)
        .await
        .unwrap();
        let tr_cf_explicit = TemporalWindowRequest::new(
            "t3",
            &meta_3d_masked,
            &dims_3d,
            TemporalOp::Mean,
            &slices,
            PixelWindow::new(0..2, 0..2).unwrap(),
        )
        .read_temporal_window(&explicit_3d)
        .await
        .unwrap();
        for (x, y, want) in [(0, 0, 1.0), (1, 0, 3.0), (0, 1, 2.0), (1, 1, 4.0)] {
            assert_eq!(tr_cf_sparse.sample_f64_checked(x, y), want);
            assert_eq!(tr_cf_explicit.sample_f64_checked(x, y), want);
        }

        // Timeseries tz slab for tz=1 (unwritten in sparse_3d) materializes 7 when valid, None when CF-masked.
        let plan_valid =
            TemporalChunkPlan::new(&meta_3d_valid, &dims_3d, 0, &[], &slices, None, false).unwrap();
        let plan_masked =
            TemporalChunkPlan::new(&meta_3d_masked, &dims_3d, 0, &[], &slices, None, false)
                .unwrap();
        let idx_cache = ShardIndexCache::new();
        let slab_valid = read_timeseries_tz_slab(
            &sparse_3d,
            &TimeseriesTzSlabRequest {
                array_prefix: "t3",
                meta: &meta_3d_valid,
                plan: &plan_valid,
                index_cache: &idx_cache,
                tz_pos: 1,
                spatial_coords: &[(0, 0)],
                max_concurrency: 2,
            },
        )
        .await
        .unwrap();
        let bytes = slab_valid.chunks[0].as_deref().expect("unwritten v3 slab chunk must materialize");
        assert_eq!(plan_valid.decode_sample(bytes, 0, 0, 0), 7.0);
        let slab_masked = read_timeseries_tz_slab(
            &sparse_3d,
            &TimeseriesTzSlabRequest {
                array_prefix: "t3",
                meta: &meta_3d_masked,
                plan: &plan_masked,
                index_cache: &idx_cache,
                tz_pos: 1,
                spatial_coords: &[(0, 0)],
                max_concurrency: 2,
            },
        )
        .await
        .unwrap();
        assert!(slab_masked.chunks[0].is_none(), "CF-masked unwritten v3 slab chunk must stay None");

        // 4. Zarr v2 control: storage `fill_value: 7` IS nodata, so unwritten chunk stays masked.
        let meta_v2 = ArrayMeta::from_v2(
            br#"{"zarr_format":2,"shape":[2,4],"chunks":[2,2],"dtype":"<u2","compressor":null,"fill_value":7,"order":"C","filters":null}"#,
            None,
        )
        .unwrap();
        let mut v2_store = MemoryStore::new();
        v2_store.insert("v2/0.0", left);
        let wb_v2 = read_chunk_window(&v2_store, "v2", &meta_v2, 0, 0, 4, 2)
            .await
            .unwrap();
        assert_eq!(wb_v2.sample_f64_checked(0, 0), 1.0);
        assert!(wb_v2.blocks[1].is_none());
        assert!(wb_v2.sample_f64_checked(2, 0).is_nan());

        // 5. complex64 unwritten chunk with `fill_value = _FillValue = [3, 4]` stays masked (None).
        let meta_c64_masked = ArrayMeta::from_v3_value(&serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [2, 2],
            "data_type": "complex64",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": [3.0, 4.0],
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "dimension_names": ["y", "x"],
            "attributes": {"_FillValue": [3.0, 4.0]},
        }))
        .unwrap();
        let empty = MemoryStore::new();
        let wb_c64 = read_chunk_window(&empty, "c64", &meta_c64_masked, 0, 0, 2, 2)
            .await
            .unwrap();
        assert!(
            wb_c64.blocks[0].is_none(),
            "complex64 unwritten chunk with fill_value == _FillValue == [3, 4] must stay masked"
        );

        // 6. uint64 unwritten chunk with `fill_value = _FillValue = 9007199254740993` (2^53 + 1)
        //    stays masked in temporal reduction (exact u64 comparison, no f64 rounding collision).
        let meta_u64_t = ArrayMeta::from_v3_value(&serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [2, 2, 2],
            "data_type": "uint64",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1, 2, 2]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": 9007199254740993u64,
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "dimension_names": ["time", "y", "x"],
            "attributes": {"_FillValue": 9007199254740993u64},
        }))
        .unwrap();
        let dims_u64_t = crate::select::arrange_dims(&meta_u64_t).unwrap();
        let mut u64_t_store = MemoryStore::new();
        let u64_t0: Vec<u8> = [10u64, 20, 30, 40]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        u64_t_store.insert("u64t/c/0/0/0", u64_t0);
        let tr_u64 = TemporalWindowRequest::new(
            "u64t",
            &meta_u64_t,
            &dims_u64_t,
            TemporalOp::Mean,
            &slices,
            PixelWindow::new(0..2, 0..2).unwrap(),
        )
        .read_temporal_window(&u64_t_store)
        .await
        .unwrap();
        assert_eq!(tr_u64.sample_f64_checked(0, 0), 10.0);
        assert_eq!(tr_u64.sample_f64_checked(1, 1), 40.0);

        // 7. Float16 unwritten chunk with `fill_value = _FillValue = 1.00048830` stays masked
        //    in both spatial and temporal reads (unified half::f16::from_f64 rounding).
        let meta_f16_2d = ArrayMeta::from_v3_value(&serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [2, 2],
            "data_type": "float16",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": 1.00048830,
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "dimension_names": ["y", "x"],
            "attributes": {"_FillValue": 1.00048830},
        }))
        .unwrap();
        let wb_f16 = read_chunk_window(&empty, "f16", &meta_f16_2d, 0, 0, 2, 2)
            .await
            .unwrap();
        assert!(
            wb_f16.blocks[0].is_none(),
            "Float16 unwritten chunk with fill_value == _FillValue == 1.00048830 must stay masked"
        );
        let meta_f16_3d = ArrayMeta::from_v3_value(&serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [2, 2, 2],
            "data_type": "float16",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1, 2, 2]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": 1.00048830,
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "dimension_names": ["time", "y", "x"],
            "attributes": {"_FillValue": 1.00048830},
        }))
        .unwrap();
        let dims_f16_3d = crate::select::arrange_dims(&meta_f16_3d).unwrap();
        let tr_f16 = TemporalWindowRequest::new(
            "f16t",
            &meta_f16_3d,
            &dims_f16_3d,
            TemporalOp::Mean,
            &slices,
            PixelWindow::new(0..2, 0..2).unwrap(),
        )
        .read_temporal_window(&empty)
        .await
        .unwrap();
        assert!(
            tr_f16.blocks[0].is_none(),
            "Float16 temporal unwritten chunks with fill_value == _FillValue == 1.00048830 must stay masked"
        );
    }

    #[test]
    fn sharded_decoded_chunk_trailer_roundtrip_and_malformed_rejection() {
        let payload = vec![1u8, 2, 3, 4, 5, 6, 7, 8];

        // Valid round-trips: non-empty validator, empty validator, and None sentinel.
        let packed_some = pack_sharded_decoded_chunk(payload.clone(), Some("etag-v1"));
        assert_eq!(
            unpack_sharded_decoded_chunk(&packed_some, payload.len()),
            Some((payload.as_slice(), Some("etag-v1")))
        );

        let packed_empty = pack_sharded_decoded_chunk(payload.clone(), Some(""));
        assert_eq!(
            unpack_sharded_decoded_chunk(&packed_empty, payload.len()),
            Some((payload.as_slice(), Some("")))
        );

        let packed_none = pack_sharded_decoded_chunk(payload.clone(), None);
        assert_eq!(
            unpack_sharded_decoded_chunk(&packed_none, payload.len()),
            Some((payload.as_slice(), None))
        );

        // Truncated buffers (empty, bare payload without 4-byte tag, shorter than expected + 4).
        assert_eq!(unpack_sharded_decoded_chunk(&[], payload.len()), None);
        assert_eq!(unpack_sharded_decoded_chunk(&payload, payload.len()), None);
        assert_eq!(
            unpack_sharded_decoded_chunk(&packed_none[..packed_none.len() - 1], payload.len()),
            None
        );

        // Wrong expected_payload_len.
        assert_eq!(
            unpack_sharded_decoded_chunk(&packed_some, payload.len() + 1),
            None
        );
        assert_eq!(
            unpack_sharded_decoded_chunk(&packed_none, payload.len() - 1),
            None
        );

        // None sentinel (u32::MAX) with unexpected extra bytes between payload and tag.
        let mut extra_with_none = payload.clone();
        extra_with_none.extend_from_slice(b"junk");
        extra_with_none.extend_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(
            unpack_sharded_decoded_chunk(&extra_with_none, payload.len()),
            None
        );

        // Declared vlen disagrees with actual validator length (too small and too large).
        let mut bad_vlen_small = payload.clone();
        bad_vlen_small.extend_from_slice(b"abcd");
        bad_vlen_small.extend_from_slice(&2u32.to_le_bytes());
        assert_eq!(
            unpack_sharded_decoded_chunk(&bad_vlen_small, payload.len()),
            None
        );

        let mut bad_vlen_large = payload.clone();
        bad_vlen_large.extend_from_slice(b"ab");
        bad_vlen_large.extend_from_slice(&99u32.to_le_bytes());
        assert_eq!(
            unpack_sharded_decoded_chunk(&bad_vlen_large, payload.len()),
            None
        );

        // Invalid UTF-8 bytes in validator slice.
        let mut bad_utf8 = payload.clone();
        bad_utf8.extend_from_slice(&[0xff, 0xfe]);
        bad_utf8.extend_from_slice(&2u32.to_le_bytes());
        assert_eq!(unpack_sharded_decoded_chunk(&bad_utf8, payload.len()), None);
    }
}
