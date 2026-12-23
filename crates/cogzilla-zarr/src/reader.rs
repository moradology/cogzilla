//! Zarr chunk window reader (#365).
//!
//! Fetches covering chunks concurrently through [`ZarrStore`], decodes them into
//! [`cogzilla_codec::DecodedBand`] with exact edge dimensions and [`BlockStats`], and maps
//! unwritten chunks with explicit v2 fill to `None` so downstream kernel consumers can
//! construct a `BandSource` with sparse all-nodata fast paths.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::{Arc, OnceLock};

use cogzilla_codec::{AlignedF32Slab, BandData, BlockStats, DecodedBand};
pub use cogzilla_raster::PixelWindow;
use cogzilla_raster::ScalarValue;
use futures_util::stream::{self, FuturesUnordered, StreamExt};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::codecs::{PlaneSlicePlan, max_decoded_bytes_per_sample};
use crate::decode_pool::{DecodeWork, decode_parallel};
use crate::sharding::{
    ShardFetchMeta, ShardIndexCache, ShardRevision, ShardedRawChunk, ShardingConfig,
    decode_sharded_inner_chunk, fetch_sharded_raw_batch_with_meta,
    fetch_sharded_raw_batch_with_meta_and_prefix,
};
use crate::temporal::{
    RowCtx, TemporalOp, TemporalParams, TemporalSample, TemporalSlice, TileTemporalAccumulator,
    band_from_plane, decode_row_fn, decode_temporal_sample, fold_row_fn,
};
use crate::validity::{Complex, PackedValidity, Scalar};
use crate::{
    ArrangedDims, ArrayMeta, SampleType, ZarrError, ZarrStore, ZarrVersion, arrange_dims,
    decode_chunk_bytes,
};
use cogzilla_rt::work::CancelProbe;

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
            crate::trace_warn!(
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

    /// Select evenly spaced chunk coordinates across the entire array, independent
    /// of the window origin. The sample count is capped at 64.
    pub fn strided_sample_coords(&self, max_chunks: usize) -> Vec<(u32, u32)> {
        let chunks_across = self.ifd_w.div_ceil(self.tile_w);
        let chunks_down = self.ifd_h.div_ceil(self.tile_h);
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
                (0..count)
                    .map(|i| ((i * max_idx) / (count - 1)) as u32)
                    .collect()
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
        coords
    }

    fn chunk_coords(&self) -> Vec<(u32, u32)> {
        let mut coords = Vec::with_capacity(self.chunk_count());
        for gy in 0..self.grid_h {
            let ty = self.ty0 + gy;
            for gx in 0..self.grid_w {
                coords.push((self.tx0 + gx, ty));
            }
        }
        coords
    }

    fn grid_dims(&self) -> ChunkGridDims {
        ChunkGridDims {
            ifd_w: self.ifd_w,
            ifd_h: self.ifd_h,
            tile_w: self.tile_w,
            tile_h: self.tile_h,
        }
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
        let count_u64 = self
            .chunk_count_u64()
            .saturating_mul(num_time_chunks as u64);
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
        if matches!(
            meta.dtype,
            SampleType::Uint8 | SampleType::Bool | SampleType::Uint16
        ) && crate::select::exact_valid_min_max(meta) != (None, None)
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
    valid_range: Option<(i128, i128)>,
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
            valid_range: None,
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

    #[inline]
    fn block_sample(&self, col: i32, row: i32) -> Option<(&ExactInt64BlockData, usize)> {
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
        Some((&blk.data, pidx))
    }

    #[inline]
    fn check_valid_sample<T: Copy + PartialEq + Into<i128>>(
        &self,
        data: &[T],
        pidx: usize,
        nodata: &[T],
        nodata_override: Option<T>,
    ) -> Option<T> {
        let v = *data.get(pidx)?;
        let masked = nodata.contains(&v)
            || nodata_override == Some(v)
            || self
                .valid_range
                .is_some_and(|(lo, hi)| !(lo..=hi).contains(&v.into()));
        (!masked).then_some(v)
    }

    #[inline]
    fn nearest_coords(&self, u: f64, v: f64) -> Option<(i32, i32)> {
        if !self.contains_sample_f64(u, v) {
            return None;
        }
        Some((
            cogzilla_raster::nearest_index_f64(u),
            cogzilla_raster::nearest_index_f64(v),
        ))
    }

    /// Sample exact `i64` pixel `(col, row)`, returning `None` for out-of-bounds, missing chunk,
    /// or nodata pixels.
    #[inline]
    pub fn sample_i64_checked(&self, col: i32, row: i32) -> Option<i64> {
        let (
            ExactInt64BlockData::I64 {
                data,
                nodata,
                nodata_override,
            },
            pidx,
        ) = self.block_sample(col, row)?
        else {
            return None;
        };
        self.check_valid_sample(data, pidx, nodata, *nodata_override)
    }

    /// Sample exact `u64` pixel `(col, row)`, returning `None` for out-of-bounds, missing chunk,
    /// or nodata pixels.
    #[inline]
    pub fn sample_u64_checked(&self, col: i32, row: i32) -> Option<u64> {
        let (
            ExactInt64BlockData::U64 {
                data,
                nodata,
                nodata_override,
            },
            pidx,
        ) = self.block_sample(col, row)?
        else {
            return None;
        };
        self.check_valid_sample(data, pidx, nodata, *nodata_override)
    }

    /// Nearest-neighbor sample at floating-point pixel coordinates `(u, v)` for `Int64`.
    #[inline]
    pub fn sample_nearest_i64(&self, u: f64, v: f64) -> Option<i64> {
        let (ix, iy) = self.nearest_coords(u, v)?;
        self.sample_i64_checked(ix, iy)
    }

    /// Nearest-neighbor sample at floating-point pixel coordinates `(u, v)` for `Uint64`.
    #[inline]
    pub fn sample_nearest_u64(&self, u: f64, v: f64) -> Option<u64> {
        let (ix, iy) = self.nearest_coords(u, v)?;
        self.sample_u64_checked(ix, iy)
    }
}

/// Decoded chunk blocks for a window, ready to borrow into a kernel `BandSource` with zero copies.
#[derive(Debug)]
pub struct ZarrWindowBlocks {
    pub window: ChunkWindow,
    pub blocks: Vec<Option<Arc<DecodedBand>>>,
    pub scale_offset: Option<(f64, f64)>,
}

impl ZarrWindowBlocks {
    /// Borrow the decoded chunks as a slice of optional [`DecodedBand`] references.
    ///
    /// Pass the returned temporary `Vec<Option<&DecodedBand>>` to a kernel `BandSource`
    /// constructor so it borrows from `self` without extra indirection.
    pub fn block_refs(&self) -> Vec<Option<&DecodedBand>> {
        self.blocks.iter().map(Option::as_deref).collect()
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

/// Setters shared by the chunk-read request builders.
macro_rules! chunk_read_setters {
    () => {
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
        /// samples. It never unmasks a chunk that is absent from the store.
        pub fn with_nodata_override(mut self, nodata_override: Option<f64>) -> Self {
            self.nodata_override = nodata_override;
            self.nodata_scalar = nodata_override.map(ScalarValue::F64);
            self
        }

        /// Override the array's declared nodata sentinel(s) using an exact [`ScalarValue`] (#3321),
        /// preserving 64-bit integer precision above `2^53`.
        pub fn with_nodata_scalar(mut self, nodata_scalar: Option<ScalarValue>) -> Self {
            self.nodata_scalar = nodata_scalar;
            self.nodata_override = nodata_scalar.map(ScalarValue::as_f64);
            self
        }

        #[inline]
        fn effective_nodata_scalar(&self) -> Option<ScalarValue> {
            self.nodata_scalar
                .or_else(|| self.nodata_override.map(ScalarValue::F64))
        }
    };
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
    /// Optional exact scalar nodata override preserving 64-bit integer precision above `2^53`
    /// (#3321). Takes precedence over [`Self::nodata_override`] when set.
    pub nodata_scalar: Option<ScalarValue>,
    /// Partition cached bands by the caller's scale policy. Scaling remains a render step.
    pub unscale: bool,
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
            nodata_scalar: None,
            unscale: false,
        }
    }

    /// Set the scale policy used for render-band cache identity.
    pub fn with_unscale(mut self, unscale: bool) -> Self {
        self.unscale = unscale;
        self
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

    chunk_read_setters!();

    fn resolve_dims_and_window<'s>(
        &'s self,
        owned: &'s mut Option<(ArrangedDims, Vec<(usize, u64)>)>,
    ) -> Result<ResolvedWindow<'s>, ZarrError> {
        let (dims, pinned): (&ArrangedDims, &[(usize, u64)]) = match self.dims {
            Some(d) => (d, self.pinned),
            None => {
                let (d, p) = owned.insert(pin_band_dims(self.meta, self.band_idx)?);
                (d, p.as_slice())
            }
        };
        let window = ChunkWindow::from_pixel_window_dims(
            self.meta, dims, self.x0, self.y0, self.x1, self.y1,
        )?;
        window.check_caps(self.meta, &self.caps)?;
        Ok((dims, pinned, window))
    }

    fn coords_read_request<'s>(
        &'s self,
        window: &ChunkWindow,
        coords: &'s [(u32, u32)],
        nodata_override: Option<ScalarValue>,
    ) -> ChunkCoordsReadRequest<'s> {
        ChunkCoordsReadRequest {
            array_prefix: self.array_prefix,
            meta: self.meta,
            grid: window.grid_dims(),
            coords,
            max_concurrency: self.max_concurrency,
            caps: &self.caps,
            nodata_override,
        }
    }

    /// Fetch and decode all covering chunks for this request from `store`.
    pub async fn read_chunk_window(
        &self,
        store: &dyn ZarrStore,
    ) -> Result<ZarrWindowBlocks, ZarrError> {
        self.read_chunk_window_with_probe(store, &CancelProbe::default())
            .await
    }

    /// Read a chunk window with cooperative cancellation between fetch and decode stages.
    pub async fn read_chunk_window_with_probe(
        &self,
        store: &dyn ZarrStore,
        probe: &CancelProbe,
    ) -> Result<ZarrWindowBlocks, ZarrError> {
        self.read_chunk_window_with_lease(
            store,
            probe,
            &mut cogzilla_rt::WorkingMemoryLease::inert(),
        )
        .await
    }

    /// Grow the caller's lease only for newly materialized bands.
    pub async fn read_chunk_window_with_lease(
        &self,
        store: &dyn ZarrStore,
        probe: &CancelProbe,
        lease: &mut cogzilla_rt::WorkingMemoryLease,
    ) -> Result<ZarrWindowBlocks, ZarrError> {
        probe.check()?;
        let _ = self.meta.numeric_dtype()?;
        let mut owned = None;
        let (dims, pinned, window) = self.resolve_dims_and_window(&mut owned)?;
        let scale_offset = self.meta.scale_offset_f64();
        if window.chunk_count() == 0 {
            return Ok(ZarrWindowBlocks {
                window,
                blocks: Vec::new(),
                scale_offset,
            });
        }
        let coords = window.chunk_coords();
        let req = self.coords_read_request(&window, &coords, self.effective_nodata_scalar());
        // Without a decoded cache every chunk is a miss. Keep admission before
        // the first fetch in that case, then release unused space for holes.
        let cache = store.has_decoded_chunk_cache();
        let start = lease.bytes();
        if !cache {
            let bytes = cogzilla_rt::checked_working_bytes(&[
                coords.len(),
                window.tile_w as usize,
                window.tile_h as usize,
                band_sample_bytes(self.meta.dtype),
            ])
            .unwrap_or(u64::MAX);
            lease.try_grow_to(start.saturating_add(bytes))?;
        }
        let blocks = read_band_planes::<Arc<DecodedBand>>(
            store,
            &req,
            dims,
            pinned,
            probe,
            cache.then_some((self.unscale, &mut *lease)),
        )
        .await?;
        if !cache {
            let actual = blocks
                .iter()
                .flatten()
                .map(|b| b.data.byte_len() as u64)
                .sum();
            lease.shrink_to(start.saturating_add(actual));
        }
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
        self.read_chunk_window_exact_int64_with_probe(
            store,
            nodata_override,
            &CancelProbe::default(),
        )
        .await
    }

    /// Read an exact integer window with cooperative chunk cancellation.
    pub async fn read_chunk_window_exact_int64_with_probe(
        &self,
        store: &dyn ZarrStore,
        nodata_override: Option<f64>,
        probe: &CancelProbe,
    ) -> Result<ZarrExactInt64Window, ZarrError> {
        probe.check()?;
        let dtype = self.meta.numeric_dtype()?;
        if !matches!(dtype, SampleType::Int64 | SampleType::Uint64) {
            return Err(ZarrError::InvalidSelection {
                detail: format!(
                    "exact 64-bit integer window read requires int64 or uint64 dtype, got {dtype:?}"
                ),
            });
        }
        let mut owned = None;
        let (dims, pinned, window) = self.resolve_dims_and_window(&mut owned)?;
        let validity = PackedValidity::from_meta(self.meta, None);
        let valid_range = match &validity {
            PackedValidity::I64(rule) => {
                rule.range.map(|(lo, hi)| (i128::from(lo), i128::from(hi)))
            }
            PackedValidity::U64(rule) => {
                rule.range.map(|(lo, hi)| (i128::from(lo), i128::from(hi)))
            }
            _ => unreachable!("checked 64-bit integer dtype"),
        };
        if window.chunk_count() == 0 {
            return Ok(ZarrExactInt64Window {
                window,
                dtype,
                blocks: Vec::new(),
                valid_range,
            });
        }
        let coords = window.chunk_coords();
        let effective_override = self
            .nodata_scalar
            .or_else(|| nodata_override.map(ScalarValue::F64))
            .or_else(|| self.nodata_override.map(ScalarValue::F64));
        // The override is masked in addition to the declared sentinels.
        let req = self.coords_read_request(&window, &coords, effective_override);
        let mut fill_probe = LazyFillProbe::new(self.meta, dtype, window.tile_w);
        let blocks = read_chunk_coords_with_slices_and_caps_map(
            store,
            &req,
            dims,
            pinned,
            probe,
            None,
            |valid_w, valid_h| {
                Ok(fill_probe.synthesize(
                    valid_w,
                    valid_h,
                    |bytes, dims1x1| {
                        let p = bytes_to_exact_int64_block(
                            bytes,
                            dims1x1,
                            &validity,
                            effective_override,
                        );
                        let valid = match (&validity, &p.data) {
                            (
                                PackedValidity::I64(rule),
                                ExactInt64BlockData::I64 {
                                    data,
                                    nodata_override,
                                    ..
                                },
                            ) => rule.accepts(data[0]) && *nodata_override != Some(data[0]),
                            (
                                PackedValidity::U64(rule),
                                ExactInt64BlockData::U64 {
                                    data,
                                    nodata_override,
                                    ..
                                },
                            ) => rule.accepts(data[0]) && *nodata_override != Some(data[0]),
                            _ => unreachable!("checked 64-bit integer dtype"),
                        };
                        valid.then_some(p)
                    },
                    repeat_constant_exact_int64_block,
                ))
            },
            |plane_bytes, valid_w, valid_h| {
                Ok(bytes_to_exact_int64_block(
                    plane_bytes,
                    ChunkBlockDims {
                        tile_w: window.tile_w,
                        tile_h: window.tile_h,
                        valid_w,
                        valid_h,
                    },
                    &validity,
                    effective_override,
                ))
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

type ResolvedWindow<'a> = (&'a ArrangedDims, &'a [(usize, u64)], ChunkWindow);

struct LazyFillProbe<'a, T> {
    meta: &'a ArrayMeta,
    dtype: SampleType,
    tile_w: u32,
    cached: Option<Option<T>>,
}

impl<'a, T> LazyFillProbe<'a, T> {
    fn new(meta: &'a ArrayMeta, dtype: SampleType, tile_w: u32) -> Self {
        Self {
            meta,
            dtype,
            tile_w,
            cached: None,
        }
    }

    fn synthesize<R>(
        &mut self,
        valid_w: u32,
        valid_h: u32,
        decode_1x1: impl FnOnce(&[u8], ChunkBlockDims) -> Option<T>,
        repeat: impl FnOnce(&T, usize, u32, u32) -> R,
    ) -> Option<R> {
        let probe = self.cached.get_or_insert_with(|| {
            let (buf, len) = unwritten_data_sample(self.meta, self.dtype)?;
            decode_1x1(
                &buf[..len],
                ChunkBlockDims {
                    tile_w: 1,
                    tile_h: 1,
                    valid_w: 1,
                    valid_h: 1,
                },
            )
        });
        let probe = probe.as_ref()?;
        let required = required_strided_block_len(self.tile_w, valid_w, valid_h);
        Some(repeat(probe, required, valid_w, valid_h))
    }
}

/// Low-level read of decoded chunks intersecting a 2-D pixel window. Ends are exclusive
/// and clipped to the array. An empty intersection returns no blocks.
/// For contiguous samples use [`crate::ZarrArray::read_window`], optionally after
/// [`crate::ZarrArray::select_index`] or [`crate::ZarrArray::select_coord`].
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
            let ax = dims
                .extra_axis()
                .ok_or_else(|| ZarrError::InvalidSelection {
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
    read_strided_chunk_sample_with_nodata(
        store,
        array_prefix,
        meta,
        band_idx,
        None,
        max_chunks,
        max_concurrency,
        caps,
    )
    .await
}

/// Sample strided chunks, applying the request nodata in the stored dtype during decode.
#[allow(clippy::too_many_arguments)]
pub async fn read_strided_chunk_sample_with_nodata(
    store: &dyn ZarrStore,
    array_prefix: &str,
    meta: &ArrayMeta,
    band_idx: Option<u64>,
    nodata_override: Option<f64>,
    max_chunks: usize,
    max_concurrency: usize,
    caps: &ZarrCaps,
) -> Result<ZarrSampledBlocks, ZarrError> {
    read_strided_chunk_sample_with_nodata_and_probe(
        store,
        array_prefix,
        meta,
        band_idx,
        nodata_override,
        max_chunks,
        max_concurrency,
        caps,
        &CancelProbe::default(),
    )
    .await
}

/// Sample strided chunks, applying the request nodata and checking `cancel_probe` cooperatively.
#[allow(clippy::too_many_arguments)]
pub async fn read_strided_chunk_sample_with_nodata_and_probe(
    store: &dyn ZarrStore,
    array_prefix: &str,
    meta: &ArrayMeta,
    band_idx: Option<u64>,
    nodata_override: Option<f64>,
    max_chunks: usize,
    max_concurrency: usize,
    caps: &ZarrCaps,
    cancel_probe: &CancelProbe,
) -> Result<ZarrSampledBlocks, ZarrError> {
    cancel_probe.check()?;
    let probe = ChunkWindow::from_pixel_window(meta, 0, 0, 1, 1)?;
    let coords = probe.strided_sample_coords(max_chunks);
    let blocks = if coords.is_empty() {
        Vec::new()
    } else {
        read_chunk_coords_for_band_with_caps(
            store,
            &ChunkCoordsReadRequest {
                array_prefix,
                meta,
                grid: probe.grid_dims(),
                coords: &coords,
                max_concurrency,
                caps,
                nodata_override: nodata_override.map(ScalarValue::F64),
            },
            band_idx,
            cancel_probe,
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
    pub chunks: std::collections::HashMap<(u32, u32), Option<DecodedBand>>,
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
    /// Optional exact scalar nodata override preserving 64-bit integer precision above `2^53`
    /// (#3321). Takes precedence over [`Self::nodata_override`] when set.
    pub nodata_scalar: Option<ScalarValue>,
    /// Cooperative cancellation probe checked between chunk batches and decodes.
    pub cancel_probe: CancelProbe,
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
            nodata_scalar: None,
            cancel_probe: CancelProbe::default(),
        }
    }

    /// Select a 0-based band index for 2-D/3-D arrays.
    pub fn with_band(mut self, band_idx: Option<u64>) -> Self {
        self.band_idx = band_idx;
        self
    }

    chunk_read_setters!();

    /// Attach a cooperative [`CancelProbe`] to abort between chunk batches and decodes.
    pub fn with_probe(mut self, probe: CancelProbe) -> Self {
        self.cancel_probe = probe;
        self
    }

    /// Fetch and decode the requested sparse chunks from `store`.
    pub async fn read_sparse_chunks(
        &self,
        store: &dyn ZarrStore,
    ) -> Result<ZarrSparseChunks, ZarrError> {
        self.cancel_probe.check()?;
        let probe = ChunkWindow::from_pixel_window(self.meta, 0, 0, 1, 1)?;
        let scale_offset = self.meta.scale_offset_f64();
        let chunks = if self.chunks.is_empty() {
            std::collections::HashMap::new()
        } else {
            let blocks = read_chunk_coords_for_band_with_caps(
                store,
                &ChunkCoordsReadRequest {
                    array_prefix: self.array_prefix,
                    meta: self.meta,
                    grid: probe.grid_dims(),
                    coords: self.chunks,
                    max_concurrency: self.max_concurrency,
                    caps: &self.caps,
                    nodata_override: self.effective_nodata_scalar(),
                },
                self.band_idx,
                &self.cancel_probe,
            )
            .await?;
            self.chunks.iter().copied().zip(blocks).collect()
        };
        Ok(ZarrSparseChunks {
            ifd_w: probe.ifd_w,
            ifd_h: probe.ifd_h,
            tile_w: probe.tile_w,
            tile_h: probe.tile_h,
            scale_offset,
            chunks,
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
    nodata_override: Option<ScalarValue>,
}

async fn read_chunk_coords_for_band_with_caps(
    store: &dyn ZarrStore,
    req: &ChunkCoordsReadRequest<'_>,
    band_idx: Option<u64>,
    probe: &CancelProbe,
) -> Result<Vec<Option<DecodedBand>>, ZarrError> {
    let (dims, pinned) = pin_band_dims(req.meta, band_idx)?;
    read_chunk_coords_with_slices_and_caps(store, req, &dims, &pinned, probe).await
}

async fn read_chunk_coords_with_slices_and_caps(
    store: &dyn ZarrStore,
    req: &ChunkCoordsReadRequest<'_>,
    dims: &ArrangedDims,
    pinned: &[(usize, u64)],
    probe: &CancelProbe,
) -> Result<Vec<Option<DecodedBand>>, ZarrError> {
    read_band_planes(store, req, dims, pinned, probe, None).await
}

#[derive(Debug, PartialEq)]
struct BandKey {
    axes: (usize, usize),
    pinned: Vec<(usize, u64)>,
    shape: Vec<u64>,
    tile: (u32, u32),
    validity: PackedValidity,
    nodata: Option<(u8, u64)>,
    unscale: bool,
    scale: Option<(u64, u64)>,
}

#[derive(Debug)]
pub(crate) struct CachedBand {
    key: Arc<BandKey>,
    band: Arc<DecodedBand>,
}

// Exact integers, raw planes and owned sparse reads share the fetch pipeline
// but must never consume a render band.
trait PlaneOutput: Send + Sized {
    fn with_cache(
        _entry: &crate::ValidatedChunkEntry,
        _key: Option<&Arc<BandKey>>,
        _extent: (u32, u32),
        decode: impl FnOnce() -> Result<Self, ZarrError>,
    ) -> Result<Self, ZarrError> {
        decode()
    }
}

impl PlaneOutput for Vec<u8> {}
impl PlaneOutput for ExactInt64Block {}
impl PlaneOutput for DecodedBand {}
impl PlaneOutput for Arc<DecodedBand> {
    fn with_cache(
        entry: &crate::ValidatedChunkEntry,
        key: Option<&Arc<BandKey>>,
        extent: (u32, u32),
        decode: impl FnOnce() -> Result<Self, ZarrError>,
    ) -> Result<Self, ZarrError> {
        let Some(key) = key else { return decode() };
        let mut slot = entry.band.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(hit) = slot.as_ref()
            && hit.key == *key
            && (hit.band.width, hit.band.height) == extent
        {
            return Ok(Arc::clone(&hit.band));
        }
        let band = decode()?;
        if band.data.byte_len() <= entry.band_bytes {
            *slot = Some(CachedBand {
                key: Arc::clone(key),
                band: Arc::clone(&band),
            });
        }
        Ok(band)
    }
}

async fn read_band_planes<T: PlaneOutput + From<DecodedBand>>(
    store: &dyn ZarrStore,
    req: &ChunkCoordsReadRequest<'_>,
    dims: &ArrangedDims,
    pinned: &[(usize, u64)],
    probe: &CancelProbe,
    render: Option<(bool, &mut cogzilla_rt::WorkingMemoryLease)>,
) -> Result<Vec<Option<T>>, ZarrError> {
    let dtype = req.meta.numeric_dtype()?;
    let validity = PackedValidity::from_meta_scalar(req.meta, req.nodata_override);
    let tile_w = req.grid.tile_w;
    let tile_h = req.grid.tile_h;
    let key = render.as_ref().map(|(unscale, _)| {
        Arc::new(BandKey {
            axes: (dims.y_axis, dims.x_axis),
            pinned: pinned.to_vec(),
            shape: req.meta.chunk_shape.clone(),
            tile: (tile_w, tile_h),
            validity: validity.clone(),
            nodata: req.nodata_override.map(ScalarValue::cache_key_bits),
            unscale: *unscale,
            scale: req
                .meta
                .scale_offset_f64()
                .map(|(a, b)| (a.to_bits(), b.to_bits())),
        })
    });
    let lease = render.map(|(_, lease)| std::sync::Mutex::new(lease));
    let sample_bytes = match &validity {
        PackedValidity::U8(r) if r.missing.len() <= 1 && r.range.is_none() => 1,
        PackedValidity::U16(r) if r.missing.len() <= 1 && r.range.is_none() => 2,
        _ => band_sample_bytes(dtype),
    };
    let reserve = |count: usize| -> Result<(), ZarrError> {
        if let Some(lease) = &lease {
            let mut lease = lease.lock().unwrap_or_else(|e| e.into_inner());
            let target = lease
                .bytes()
                .saturating_add(count.saturating_mul(sample_bytes) as u64);
            lease.try_grow_to(target)?;
        }
        Ok(())
    };
    // V3 storage fill and v2 implicit zero supply valid samples for unwritten chunks
    // (and missing inner chunks in a shard) unless masked by CF `_FillValue`/`missing_value`,
    // `valid_range`, `nodata_override`, or `NaN` (#1878). Probe a 1x1 sample lazily (only when an
    // absent chunk is actually encountered) and repeat the single decoded sample to the minimum
    // strided buffer length `(valid_h - 1) * tile_w + valid_w` (avoiding padded `tile_w * tile_h`
    // allocations on partial/edge chunks).
    let mut fill_probe = LazyFillProbe::new(req.meta, dtype, tile_w);
    Box::pin(read_chunk_coords_with_slices_and_caps_map(
        store,
        req,
        dims,
        pinned,
        probe,
        key.as_ref(),
        |valid_w, valid_h| {
            fill_probe
                .synthesize(
                    valid_w,
                    valid_h,
                    |bytes, dims1x1| {
                        let p = bytes_to_decoded_band(bytes, dims1x1, &validity);
                        (!p.stats.all_nodata).then_some(p)
                    },
                    |p, len, w, h| {
                        reserve(len)?;
                        Ok(T::from(repeat_constant_decoded_band(p, len, w, h)))
                    },
                )
                .transpose()
        },
        |plane_bytes, valid_w, valid_h| {
            reserve(tile_w as usize * tile_h as usize)?;
            Ok(T::from(bytes_to_decoded_band(
                plane_bytes,
                ChunkBlockDims {
                    tile_w,
                    tile_h,
                    valid_w,
                    valid_h,
                },
                &validity,
            )))
        },
    ))
    .await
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

// Explicit v2 fills are nodata in raster and temporal reads. Coordinates still
// need the actual sample for CF decoding, so they call the encoder directly.
fn unwritten_data_sample(meta: &ArrayMeta, dtype: SampleType) -> Option<([u8; 16], usize)> {
    if meta.version == ZarrVersion::V2 && meta.has_fill_value() {
        return None;
    }
    encode_storage_fill_sample_bytes(meta, dtype)
}

/// Encode `meta`'s storage `fill_value` into native-endian bytes for a single sample of `dtype`.
pub(crate) fn encode_storage_fill_sample_bytes(
    meta: &ArrayMeta,
    dtype: SampleType,
) -> Option<([u8; 16], usize)> {
    if !meta.has_fill_value() {
        return meta
            .can_fill_missing_chunk()
            .then_some(([0; 16], dtype.bytes_per_sample()));
    }
    let fv = meta
        .fill_value_typed
        .as_ref()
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
            buf[..2].copy_from_slice(&crate::packed_f16(fv).to_bits().to_ne_bytes());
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

#[inline]
fn repeat_boxed<T: Copy>(src: &[T], len: usize) -> Box<[T]> {
    if len > 0 {
        vec![src[0]; len].into_boxed_slice()
    } else {
        Box::new([])
    }
}

#[inline]
fn repeat_slab(src: &AlignedF32Slab, len: usize) -> AlignedF32Slab {
    let mut slab = AlignedF32Slab::new_uninit(len);
    if len > 0 {
        slab.as_mut_slice().fill(src.as_slice()[0]);
    }
    slab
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
        BandData::F32(s) => BandData::F32(repeat_slab(s, len)),
        BandData::U16 { data, nodata } => BandData::U16 {
            data: repeat_boxed(data, len),
            nodata: *nodata,
        },
        BandData::U8 { data, nodata } => BandData::U8 {
            data: repeat_boxed(data, len),
            nodata: *nodata,
        },
        BandData::F64(data) => BandData::F64(repeat_boxed(data, len)),
        BandData::ComplexF32 { re, im } => BandData::ComplexF32 {
            re: repeat_slab(re, len),
            im: repeat_slab(im, len),
        },
        BandData::ComplexF64 { re, im } => BandData::ComplexF64 {
            re: repeat_boxed(re, len),
            im: repeat_boxed(im, len),
        },
        BandData::I64 {
            data,
            nodata,
            valid,
        } => BandData::I64 {
            data: repeat_boxed(data, len),
            nodata: *nodata,
            valid: valid.as_ref().map(|v| repeat_boxed(v, len)),
        },
        BandData::U64 {
            data,
            nodata,
            valid,
        } => BandData::U64 {
            data: repeat_boxed(data, len),
            nodata: *nodata,
            valid: valid.as_ref().map(|v| repeat_boxed(v, len)),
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
            data: repeat_boxed(data, len),
            nodata: nodata.clone(),
            nodata_override: *nodata_override,
        },
        ExactInt64BlockData::U64 {
            data,
            nodata,
            nodata_override,
        } => ExactInt64BlockData::U64 {
            data: repeat_boxed(data, len),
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

struct ResolvedPins {
    base_chunk_coords: Vec<u64>,
    local_non_spatial: Vec<(usize, usize)>,
}

fn resolve_non_spatial_pins(
    meta: &ArrayMeta,
    dims: &ArrangedDims,
    pinned: &[(usize, u64)],
    effective_chunk_shape: &[u64],
    reserved_axis: Option<usize>,
) -> Result<ResolvedPins, ZarrError> {
    let rank = meta.rank();
    let mut pinned_by_axis: Vec<Option<u64>> = vec![None; rank];
    for &(ax, idx) in pinned {
        if ax >= rank || ax == dims.y_axis || ax == dims.x_axis || Some(ax) == reserved_axis {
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
                detail: format!(
                    "index {idx} out of range for dimension {dim_label:?} (size {depth})"
                ),
            });
        }
        pinned_by_axis[ax] = Some(idx);
    }

    let mut base_chunk_coords = vec![0u64; rank];
    let mut local_non_spatial: Vec<(usize, usize)> = Vec::with_capacity(dims.non_spatial.len());
    for ns in &dims.non_spatial {
        let ax = ns.axis;
        if Some(ax) == reserved_axis {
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
    Ok(ResolvedPins {
        base_chunk_coords,
        local_non_spatial,
    })
}

fn band_sample_bytes(dtype: SampleType) -> usize {
    (if dtype.needs_f64() { 8 } else { 4 }) * (if dtype.is_complex() { 2 } else { 1 })
}

#[allow(clippy::too_many_arguments)]
async fn read_chunk_coords_with_slices_and_caps_map<T, F, U>(
    store: &dyn ZarrStore,
    req: &ChunkCoordsReadRequest<'_>,
    dims: &ArrangedDims,
    pinned: &[(usize, u64)],
    probe: &CancelProbe,
    band_key: Option<&Arc<BandKey>>,
    mut fill_unwritten: U,
    decode_plane: F,
) -> Result<Vec<Option<T>>, ZarrError>
where
    T: PlaneOutput,
    F: Fn(&[u8], u32, u32) -> Result<T, ZarrError> + Send + Sync,
    U: FnMut(u32, u32) -> Result<Option<T>, ZarrError>,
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

    let ResolvedPins {
        base_chunk_coords,
        local_non_spatial,
    } = resolve_non_spatial_pins(meta, dims, pinned, effective_chunk_shape, None)?;

    let has_fill = meta.can_fill_missing_chunk();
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
    let plane_bytes = (tile_w as usize)
        .saturating_mul(tile_h as usize)
        .saturating_mul(dtype.bytes_per_sample());
    // Default max decoded-cache entry size (16 MiB); chunks exceeding this or on stores without
    // a decoded-chunk cache use N-D slice pushdown directly without materializing the full volume.
    const MAX_CACHED_DECODED_CHUNK_BYTES: usize = 16 * 1024 * 1024;
    // When an N-D chunk is large (>= 512 KiB) and the requested 2-D plane is at least 4x smaller
    // than the full chunk (e.g. 64-band embeddings or 105-lead-time forecasts), cache only the
    // extracted 2-D plane keyed by slice coordinates so 100s of chunks fit in the decoded cache
    // without thrashing and PlaneSlicePlan streams without full-volume allocations.
    const MIN_PLANE_ONLY_CHUNK_BYTES: usize = 512 * 1024;

    let cache_decoded = store.has_decoded_chunk_cache();
    let cache_token = store.decoded_chunk_token();
    let cache_plane_only = cache_decoded
        && !local_non_spatial.is_empty()
        && decoded_chunk_bytes >= MIN_PLANE_ONLY_CHUNK_BYTES
        && plane_bytes > 0
        && plane_bytes.saturating_mul(4) <= decoded_chunk_bytes;
    let expected_cached_bytes = if cache_plane_only {
        plane_bytes
    } else {
        decoded_chunk_bytes
    };
    let plane_key_suffix: Option<String> = cache_plane_only.then(|| {
        use std::fmt::Write as _;
        let mut s = format!("#p:{},{}", dims.y_axis, dims.x_axis);
        for &(ax, coord) in &local_non_spatial {
            let _ = write!(s, ";{ax}={coord}");
        }
        s
    });
    let effective_codecs = sharding
        .as_ref()
        .map_or(meta.codecs.as_slice(), |scfg| scfg.inner_codecs.as_slice());

    let extract_warm_plane =
        |tx: u32, ty: u32, entry: &crate::ValidatedChunkEntry| -> Result<T, ZarrError> {
            probe.check()?;
            let valid_w = ifd_w.saturating_sub(tx.saturating_mul(tile_w)).min(tile_w);
            let valid_h = ifd_h.saturating_sub(ty.saturating_mul(tile_h)).min(tile_h);
            T::with_cache(entry, band_key, (valid_w, valid_h), || {
                let payload = &entry.payload;
                if cache_plane_only {
                    return decode_plane(payload, valid_w, valid_h);
                }
                let plane_bytes = extract_2d_plane_nd(
                    effective_chunk_shape,
                    dtype,
                    dims.y_axis,
                    dims.x_axis,
                    &local_non_spatial,
                    payload,
                )?;
                decode_plane(plane_bytes.as_ref(), valid_w, valid_h)
            })
        };

    struct FetchedChunkItem {
        slot: usize,
        tx: u32,
        ty: u32,
        cache_key: Option<String>,
        key: String,
        raw: Vec<u8>,
        validator: Option<String>,
        full_compressed_len: Option<u64>,
    }
    // Compile the plane extraction plan once per request (shared by prefix narrowing and full
    // decode batches) without failing before confirming any chunk actually exists (unwritten
    // chunks >128 MiB must still materialize fill_value without tripping planner errors).
    let batch_plane_plan_result = if !cache_decoded
        || cache_plane_only
        || decoded_chunk_bytes > MAX_CACHED_DECODED_CHUNK_BYTES
    {
        Some(PlaneSlicePlan::try_compile(
            meta,
            effective_chunk_shape,
            effective_codecs,
            dims.y_axis,
            dims.x_axis,
            &local_non_spatial,
            prefix,
        ))
    } else {
        None
    };
    let batch_plane_plan = batch_plane_plan_result
        .as_ref()
        .and_then(|res| res.as_ref().ok())
        .and_then(Option::as_ref);
    let sharded_prefix_plan = if sharding.is_some() && (!cache_decoded || cache_plane_only) {
        batch_plane_plan.filter(|p| p.max_prefix_bytes().is_some())
    } else {
        None
    };
    let max_prefix_bytes = sharded_prefix_plan.and_then(PlaneSlicePlan::max_prefix_bytes);
    let can_claim_decoded = cache_decoded
        && (cache_plane_only
            || (decoded_chunk_bytes <= MAX_CACHED_DECODED_CHUNK_BYTES
                && batch_plane_plan.is_none()));

    type FlightLeader<'a> = Option<Box<dyn crate::DecodedChunkFlightLeader + 'a>>;
    let decode_and_store_batch = |fetched: Vec<FetchedChunkItem>,
                                  leaders: &mut [FlightLeader<'_>],
                                  blocks: &mut [Option<T>]|
     -> Result<Vec<(usize, usize)>, ZarrError> {
        probe.check()?;
        if fetched.is_empty() {
            return Ok(Vec::new());
        }
        if let Some(Err(_)) = &batch_plane_plan_result {
            let _ = PlaneSlicePlan::try_compile(
                meta,
                effective_chunk_shape,
                effective_codecs,
                dims.y_axis,
                dims.x_axis,
                &local_non_spatial,
                &fetched[0].key,
            )?;
        }
        let work = DecodeWork::new(effective_codecs, fetched.len(), decoded_chunk_bytes);
        let plan_ref = batch_plane_plan;
        let prefix_plan_ref = sharded_prefix_plan;
        let sharding_ref = sharding.as_deref();
        let results = decode_parallel(fetched, work, |item| {
            probe.check()?;
            let FetchedChunkItem {
                slot,
                tx,
                ty,
                cache_key,
                key,
                raw,
                validator,
                full_compressed_len,
            } = item;
            let valid_w = ifd_w.saturating_sub(tx.saturating_mul(tile_w)).min(tile_w);
            let valid_h = ifd_h.saturating_sub(ty.saturating_mul(tile_h)).min(tile_h);
            let decoded =
                if let (Some(plan), Some(full_len)) = (prefix_plan_ref, full_compressed_len) {
                    let Some(plane) = plan
                        .try_extract_plane_from_prefix(&raw, full_len, &key)?
                        .and_then(|decoded| decoded.into_plane(plan))
                    else {
                        return Ok::<_, ZarrError>((slot, None, None));
                    };
                    Cow::Owned(plane)
                } else if let Some(plan) = plan_ref {
                    plan.extract_plane_bytes(&raw, &key)?
                } else {
                    let decoded = decode_nd_chunk_raw(meta, sharding_ref, &raw, &key)?;
                    if cache_plane_only {
                        Cow::Owned(
                            extract_2d_plane_nd(
                                effective_chunk_shape,
                                dtype,
                                dims.y_axis,
                                dims.x_axis,
                                &local_non_spatial,
                                &decoded,
                            )?
                            .into_owned(),
                        )
                    } else {
                        Cow::Owned(decoded)
                    }
                };
            if plan_ref.is_some() && !cache_plane_only {
                return Ok((slot, None, Some(decode_plane(&decoded, valid_w, valid_h)?)));
            }
            let mut entry = crate::ValidatedChunkEntry::new(decoded.into_owned(), validator);
            // Keep the payload cacheable even if adding a band would put
            // this entry over the decoded cache's per-entry limit.
            let band_bytes = (tile_w as usize)
                .saturating_mul(tile_h as usize)
                .saturating_mul(band_sample_bytes(dtype));
            if entry.byte_len().saturating_add(band_bytes as u64)
                <= MAX_CACHED_DECODED_CHUNK_BYTES as u64
            {
                entry.band_bytes = band_bytes;
            }
            let band = extract_warm_plane(tx, ty, &entry)?;
            let cached = cache_decoded.then(|| (cache_key.unwrap_or(key), Arc::new(entry)));
            Ok::<_, ZarrError>((slot, cached, Some(band)))
        });
        let mut prefix_fallbacks = Vec::new();
        for (idx, (result, leader)) in results.into_iter().zip(leaders.iter_mut()).enumerate() {
            let (slot, cached, band_opt) = result?;
            let Some(band) = band_opt else {
                // Prefix did not cover the target plane: preserve leader in `leaders[idx]`.
                prefix_fallbacks.push((slot, idx));
                continue;
            };
            if let Some((cache_key, entry)) = cached {
                if let Some(leader) = leader.take() {
                    leader.finish(crate::DecodedFlightResult::Ready(entry));
                } else {
                    store.put_decoded_chunk_at(&cache_key, cache_token, entry);
                }
            } else if let Some(leader) = leader.take() {
                leader.finish(crate::DecodedFlightResult::Failed);
            }
            blocks[slot] = Some(band);
        }
        Ok(prefix_fallbacks)
    };

    // Budget batch concurrency by the actual per-item working set for the active fetch+decode route.
    let per_item_bytes =
        if let (Some(plan), Some(prefix_cap)) = (sharded_prefix_plan, max_prefix_bytes) {
            plan.plane_end_bytes()
                .unwrap_or(plane_bytes)
                .saturating_add(prefix_cap as usize)
        } else {
            decoded_chunk_bytes
        };
    let batch_size = crate::virtual_store::chunk_batch_size(concurrency, per_item_bytes);
    if let Some(ref scfg) = sharding {
        #[derive(Clone)]
        struct ShardedJob {
            slot: usize,
            tx: u32,
            ty: u32,
            cache_key: String,
            chunk_coords: Vec<u64>,
            shard_key: String,
        }
        struct WarmShardedHit<T> {
            job: ShardedJob,
            validator: Option<String>,
            /// `Some(band)` for a decoded hit; `None` for a provisional missing hole reconciled
            /// against the shard's observed revision (#1703).
            band: Option<T>,
        }
        fn keep_warm<T>(
            warm_by_shard: &mut FxHashMap<String, Vec<WarmShardedHit<T>>>,
            job: ShardedJob,
            validator: Option<String>,
            band: Option<T>,
        ) {
            warm_by_shard
                .entry(job.shard_key.clone())
                .or_default()
                .push(WarmShardedHit {
                    job,
                    validator,
                    band,
                });
        }

        let mut pending: Vec<ShardedJob> = Vec::with_capacity(jobs.len());
        for (slot, tx, ty) in jobs {
            probe.check()?;
            let mut chunk_coords = base_chunk_coords.clone();
            chunk_coords[dims.y_axis] = ty as u64;
            chunk_coords[dims.x_axis] = tx as u64;
            let shard_key = shard_key_for_inner(prefix, meta, scfg, &chunk_coords);
            let cache_key = if cache_decoded {
                let rel_key = meta.chunk_key(&chunk_coords);
                let mut k = if prefix.is_empty() {
                    format!("#sharded/{rel_key}")
                } else {
                    format!("{prefix}/#sharded/{rel_key}")
                };
                if let Some(ref suffix) = plane_key_suffix {
                    k.push_str(suffix);
                }
                k
            } else {
                String::new()
            };
            pending.push(ShardedJob {
                slot,
                tx,
                ty,
                cache_key,
                chunk_coords,
                shard_key,
            });
        }

        let to_fetched =
            |job: ShardedJob,
             raw_opt: Option<ShardedRawChunk>,
             shard_meta: &FxHashMap<String, crate::sharding::ShardFetchMeta>| {
                raw_opt.map(|chunk| {
                    let validator = shard_meta
                        .get(&job.shard_key)
                        .and_then(|m| m.validator.clone());
                    FetchedChunkItem {
                        slot: job.slot,
                        tx: job.tx,
                        ty: job.ty,
                        cache_key: Some(job.cache_key),
                        key: chunk.key,
                        raw: chunk.raw,
                        validator,
                        full_compressed_len: chunk.full_compressed_len,
                    }
                })
            };

        let siblings_agree =
            |shard_key: &str, hits: &[WarmShardedHit<T>], observed: Option<&ShardRevision>| {
                hits.first().is_none_or(|first| {
                    observed.is_none_or(|rev| rev.validator == first.validator)
                        && hits[1..].iter().all(|h| h.validator == first.validator)
                        && (scfg.index_location != crate::sharding::IndexLocation::Start
                            || store.shard_prefix_matches(shard_key, first.validator.as_deref()))
                })
            };
        let mut warm_by_shard: FxHashMap<String, Vec<WarmShardedHit<T>>> = FxHashMap::default();
        let mut revisions: FxHashMap<String, ShardRevision> = FxHashMap::default();

        while !pending.is_empty() {
            probe.check()?;
            let mut misses: Vec<(
                ShardedJob,
                Option<Box<dyn crate::DecodedChunkFlightLeader + '_>>,
            )> = Vec::new();
            let mut followers: Vec<(
                ShardedJob,
                crate::BoxFuture<'static, Option<crate::DecodedFlightResult>>,
            )> = Vec::new();

            let claimed = if can_claim_decoded {
                let keys: Vec<String> = pending.iter().map(|j| j.cache_key.clone()).collect();
                store.claim_decoded_chunks_at(&keys, cache_token)
            } else {
                None
            };

            if let Some(claims) = claimed {
                for (job, claim) in pending.into_iter().zip(claims) {
                    match claim {
                        crate::DecodedChunkClaim::Hit(entry)
                            if entry.payload.len() == expected_cached_bytes =>
                        {
                            let band = extract_warm_plane(job.tx, job.ty, &entry)?;
                            keep_warm(&mut warm_by_shard, job, entry.validator.clone(), Some(band));
                        }
                        crate::DecodedChunkClaim::Hit(_) => {
                            misses.push((job, None));
                        }
                        crate::DecodedChunkClaim::Owner(leader) => {
                            misses.push((job, Some(leader)));
                        }
                        crate::DecodedChunkClaim::Follower(fut) => {
                            followers.push((job, fut));
                        }
                    }
                }
            } else {
                for job in pending {
                    if cache_decoded
                        && let Some(entry) = store.get_decoded_chunk_at(&job.cache_key, cache_token)
                        && entry.payload.len() == expected_cached_bytes
                    {
                        let band = extract_warm_plane(job.tx, job.ty, &entry)?;
                        keep_warm(&mut warm_by_shard, job, entry.validator.clone(), Some(band));
                    } else {
                        misses.push((job, None));
                    }
                }
            }

            // Warm siblings from the same shard that disagree on revision must be refetched together.
            warm_by_shard.retain(|shard_key, hits| {
                let consistent = siblings_agree(shard_key, hits, revisions.get(shard_key));
                if !consistent {
                    misses.extend(hits.drain(..).map(|h| (h.job, None)));
                }
                consistent
            });

            let mut refetch_all: Vec<ShardedJob> = Vec::new();
            let mut prefix_retry: Vec<(ShardedJob, FlightLeader<'_>)> = Vec::new();
            let mut misses_iter = misses.into_iter();
            loop {
                probe.check()?;
                let batch: Vec<_> = misses_iter.by_ref().take(batch_size).collect();
                if batch.is_empty() {
                    break;
                }
                let inner_indices: Vec<Vec<u64>> =
                    batch.iter().map(|(j, _)| j.chunk_coords.clone()).collect();
                let (raw_slots, shard_meta) = fetch_sharded_raw_batch_with_meta_and_prefix(
                    store,
                    prefix,
                    meta,
                    scfg,
                    &index_cache,
                    &inner_indices,
                    concurrency,
                    max_prefix_bytes,
                )
                .await?;

                crate::sharding::check_batch_revisions(&mut revisions, &shard_meta)?;
                // Any shard whose cold fetch observed a replacement or a different revision than its
                // provisional warm siblings (#1703) falls straight through to one whole-group refetch.
                let mut conflicted: FxHashSet<&str> = FxHashSet::default();
                for (shard_key, smeta) in &shard_meta {
                    let conflict = warm_by_shard.get(shard_key).is_some_and(|hits| {
                        smeta.replaced.is_some()
                            || hits.iter().any(|w| w.validator != smeta.validator)
                    });
                    if conflict && let Some(hits) = warm_by_shard.remove(shard_key) {
                        conflicted.insert(shard_key.as_str());
                        refetch_all.extend(hits.into_iter().map(|h| h.job));
                    }
                }

                let mut consistent_fetched: Vec<FetchedChunkItem> = Vec::new();
                let mut consistent_leaders = Vec::new();
                let mut prefix_jobs: FxHashMap<usize, ShardedJob> = FxHashMap::default();
                for ((job, leader), raw_opt) in batch.into_iter().zip(raw_slots) {
                    if conflicted.contains(job.shard_key.as_str()) {
                        drop(leader);
                        refetch_all.push(job);
                    } else if let Some(chunk) = raw_opt {
                        if chunk.full_compressed_len.is_some() {
                            prefix_jobs.insert(job.slot, job.clone());
                        }
                        if let Some(item) = to_fetched(job, Some(chunk), &shard_meta) {
                            consistent_fetched.push(item);
                            consistent_leaders.push(leader);
                        }
                    } else if let Some(leader) = leader {
                        let validator = shard_meta
                            .get(&job.shard_key)
                            .and_then(|m| m.validator.clone());
                        leader.finish(crate::DecodedFlightResult::Missing { validator });
                    }
                }
                let fallbacks = decode_and_store_batch(
                    consistent_fetched,
                    &mut consistent_leaders,
                    &mut blocks,
                )?;
                for (slot, idx) in fallbacks {
                    if let Some(job) = prefix_jobs.remove(&slot) {
                        prefix_retry.push((job, consistent_leaders[idx].take()));
                    }
                }
            }

            // Complete any prefix-decode fallbacks with full inner-chunk fetches BEFORE awaiting
            // followers so every owned singleflight leader publishes cleanly (deadlock-free).
            let mut prefix_retries = prefix_retry.into_iter();
            let full_batch_size =
                crate::virtual_store::chunk_batch_size(concurrency, decoded_chunk_bytes);
            loop {
                probe.check()?;
                let retry_batch: Vec<_> = prefix_retries.by_ref().take(full_batch_size).collect();
                if retry_batch.is_empty() {
                    break;
                }
                let all_indices: Vec<Vec<u64>> = retry_batch
                    .iter()
                    .map(|(j, _)| j.chunk_coords.clone())
                    .collect();
                let (full_raw, full_meta) = fetch_sharded_raw_batch_with_meta_and_prefix(
                    store,
                    prefix,
                    meta,
                    scfg,
                    &index_cache,
                    &all_indices,
                    concurrency,
                    None,
                )
                .await?;
                crate::sharding::check_batch_revisions(&mut revisions, &full_meta)?;
                let mut fetched = Vec::with_capacity(retry_batch.len());
                let mut leaders = Vec::with_capacity(retry_batch.len());
                for ((job, leader), raw_opt) in retry_batch.into_iter().zip(full_raw) {
                    let missing_validator = full_meta
                        .get(&job.shard_key)
                        .and_then(|m| m.validator.clone());
                    if let Some(item) = to_fetched(job, raw_opt, &full_meta) {
                        fetched.push(item);
                        leaders.push(leader);
                    } else if let Some(leader) = leader {
                        leader.finish(crate::DecodedFlightResult::Missing {
                            validator: missing_validator,
                        });
                    }
                }
                let _ = decode_and_store_batch(fetched, &mut leaders, &mut blocks)?;
            }

            // Await any joined follower flights ONLY AFTER all owned leaders above have finished
            // (guaranteeing deadlock freedom).
            let mut retry_jobs: Vec<ShardedJob> = Vec::new();
            if !followers.is_empty() {
                for (job, fut) in followers {
                    probe.check()?;
                    match fut.await {
                        Some(crate::DecodedFlightResult::Ready(entry))
                            if entry.payload.len() == expected_cached_bytes =>
                        {
                            let band = extract_warm_plane(job.tx, job.ty, &entry)?;
                            keep_warm(&mut warm_by_shard, job, entry.validator.clone(), Some(band));
                        }
                        Some(crate::DecodedFlightResult::Missing { validator }) => {
                            keep_warm(&mut warm_by_shard, job, validator, None);
                        }
                        _ => retry_jobs.push(job),
                    }
                }
                warm_by_shard.retain(|shard_key, hits| {
                    let consistent = siblings_agree(shard_key, hits, revisions.get(shard_key));
                    if !consistent {
                        refetch_all.extend(hits.drain(..).map(|h| h.job));
                    }
                    consistent
                });
            }

            let mut retries = refetch_all.into_iter();
            loop {
                probe.check()?;
                let refetch_batch: Vec<_> = retries.by_ref().take(full_batch_size).collect();
                if refetch_batch.is_empty() {
                    break;
                }
                let all_indices: Vec<Vec<u64>> = refetch_batch
                    .iter()
                    .map(|j| j.chunk_coords.clone())
                    .collect();
                let (final_raw, final_meta) = fetch_sharded_raw_batch_with_meta_and_prefix(
                    store,
                    prefix,
                    meta,
                    scfg,
                    &index_cache,
                    &all_indices,
                    concurrency,
                    None,
                )
                .await?;
                crate::sharding::check_batch_revisions(&mut revisions, &final_meta)?;
                let fetched: Vec<FetchedChunkItem> = refetch_batch
                    .into_iter()
                    .zip(final_raw)
                    .filter_map(|(job, raw_opt)| to_fetched(job, raw_opt, &final_meta))
                    .collect();
                let mut no_leaders: Vec<FlightLeader<'_>> =
                    (0..fetched.len()).map(|_| None).collect();
                let _ = decode_and_store_batch(fetched, &mut no_leaders, &mut blocks)?;
            }

            pending = retry_jobs;
        }

        // Commit surviving provisional warm hits once all siblings in their shard agree.
        for hits in warm_by_shard.into_values() {
            for hit in hits {
                if let Some(band) = hit.band {
                    blocks[hit.job.slot] = Some(band);
                }
            }
        }
    } else {
        struct UnshardedJob {
            slot: usize,
            tx: u32,
            ty: u32,
            key: String,
            cache_key: String,
        }

        let mut pending: Vec<UnshardedJob> = Vec::with_capacity(jobs.len());
        for (slot, tx, ty) in jobs {
            probe.check()?;
            let mut chunk_coords = base_chunk_coords.clone();
            chunk_coords[dims.y_axis] = ty as u64;
            chunk_coords[dims.x_axis] = tx as u64;
            let rel_key = meta.chunk_key(&chunk_coords);
            let key = if prefix.is_empty() {
                rel_key
            } else {
                format!("{prefix}/{rel_key}")
            };
            let cache_key = if let Some(ref suffix) = plane_key_suffix {
                format!("{key}{suffix}")
            } else {
                key.clone()
            };
            pending.push(UnshardedJob {
                slot,
                tx,
                ty,
                key,
                cache_key,
            });
        }

        while !pending.is_empty() {
            probe.check()?;
            let mut owned: Vec<(
                UnshardedJob,
                Option<Box<dyn crate::DecodedChunkFlightLeader + '_>>,
            )> = Vec::new();
            let mut followers: Vec<(
                UnshardedJob,
                crate::BoxFuture<'static, Option<crate::DecodedFlightResult>>,
            )> = Vec::new();

            let claimed = if can_claim_decoded {
                let keys: Vec<String> = pending.iter().map(|j| j.cache_key.clone()).collect();
                store.claim_decoded_chunks_at(&keys, cache_token)
            } else {
                None
            };

            if let Some(claims) = claimed {
                for (job, claim) in pending.into_iter().zip(claims) {
                    match claim {
                        crate::DecodedChunkClaim::Hit(entry)
                            if entry.payload.len() == expected_cached_bytes =>
                        {
                            blocks[job.slot] = Some(extract_warm_plane(job.tx, job.ty, &entry)?);
                        }
                        crate::DecodedChunkClaim::Hit(_) => {
                            owned.push((job, None));
                        }
                        crate::DecodedChunkClaim::Owner(leader) => {
                            owned.push((job, Some(leader)));
                        }
                        crate::DecodedChunkClaim::Follower(fut) => {
                            followers.push((job, fut));
                        }
                    }
                }
            } else {
                for job in pending {
                    if cache_decoded
                        && let Some(entry) = store.get_decoded_chunk_at(&job.cache_key, cache_token)
                        && entry.payload.len() == expected_cached_bytes
                    {
                        blocks[job.slot] = Some(extract_warm_plane(job.tx, job.ty, &entry)?);
                    } else {
                        owned.push((job, None));
                    }
                }
            }

            let mut owned_iter = owned.into_iter();
            loop {
                probe.check()?;
                let batch: Vec<_> = owned_iter.by_ref().take(batch_size).collect();
                if batch.is_empty() {
                    break;
                }
                let batch_keys: Vec<String> = batch.iter().map(|(j, _)| j.key.clone()).collect();
                let payloads = crate::virtual_store::fetch_chunk_payloads(
                    store,
                    &batch_keys,
                    has_fill,
                    concurrency,
                )
                .await?;
                let mut fetched = Vec::with_capacity(batch.len());
                let mut leaders = Vec::with_capacity(batch.len());
                for ((job, leader), raw_opt) in batch.into_iter().zip(payloads) {
                    if let Some(raw) = raw_opt {
                        fetched.push(FetchedChunkItem {
                            slot: job.slot,
                            tx: job.tx,
                            ty: job.ty,
                            cache_key: Some(job.cache_key),
                            key: job.key,
                            raw,
                            validator: None,
                            full_compressed_len: None,
                        });
                        leaders.push(leader);
                    } else if let Some(leader) = leader {
                        leader.finish(crate::DecodedFlightResult::Missing { validator: None });
                    }
                }
                let _ = decode_and_store_batch(fetched, &mut leaders, &mut blocks)?;
            }

            let mut retry_jobs = Vec::new();
            for (job, fut) in followers {
                probe.check()?;
                match fut.await {
                    Some(crate::DecodedFlightResult::Ready(entry))
                        if entry.payload.len() == expected_cached_bytes =>
                    {
                        blocks[job.slot] = Some(extract_warm_plane(job.tx, job.ty, &entry)?);
                    }
                    Some(crate::DecodedFlightResult::Missing { .. }) => {}
                    _ => retry_jobs.push(job),
                }
            }
            pending = retry_jobs;
        }
    }

    // Materialize unwritten chunks (both unsharded absent keys and missing sharded inner chunks)
    // lazily when the caller determines that the fill is valid data (#1878, #3006).
    if blocks.iter().any(Option::is_none) {
        for (slot, &(tx, ty)) in coords.iter().enumerate() {
            if blocks[slot].is_none() {
                probe.check()?;
                let valid_w = ifd_w.saturating_sub(tx.saturating_mul(tile_w)).min(tile_w);
                let valid_h = ifd_h.saturating_sub(ty.saturating_mul(tile_h)).min(tile_h);
                let Some(band) = fill_unwritten(valid_w, valid_h)? else {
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
        &CancelProbe::default(),
        None,
        |_, _| Ok(None),
        |plane_bytes, _, _| Ok(plane_bytes.to_vec()),
    )
    .await
}

/// Fetch one encoded N-D chunk, with the revision of the shard it came from (empty when unsharded).
async fn fetch_nd_chunk_raw(
    store: &dyn ZarrStore,
    prefix: &str,
    meta: &ArrayMeta,
    sharding: Option<&ShardingConfig>,
    index_cache: &ShardIndexCache,
    idx: &[u64],
    has_fill: bool,
) -> Result<(Option<(Vec<u8>, String)>, FxHashMap<String, ShardFetchMeta>), ZarrError> {
    meta.require_readable()?;
    if let Some(scfg) = sharding {
        let (mut chunks, observed) = fetch_sharded_raw_batch_with_meta(
            store,
            prefix,
            meta,
            scfg,
            index_cache,
            &[idx.to_vec()],
            1,
        )
        .await?;
        return Ok((chunks.pop().flatten(), observed));
    }
    let rel_key = meta.chunk_key(idx);
    let full_key = if prefix.is_empty() {
        rel_key
    } else {
        format!("{prefix}/{rel_key}")
    };
    let Some(raw) = store.get(&full_key).await? else {
        if has_fill {
            return Ok((None, FxHashMap::default()));
        }
        return Err(ZarrError::MissingChunk {
            chunk_key: full_key,
        });
    };
    Ok((Some((raw, full_key)), FxHashMap::default()))
}

pub(crate) fn decode_nd_chunk_raw(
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
    pub duration_days: f64,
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
    pub chunk_bytes: usize,
    pub dtype: SampleType,
    validity: PackedValidity,
    pub scale_offset_f64: Option<(f64, f64)>,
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
        Self::new_scalar(
            meta,
            dims,
            time_axis,
            pinned,
            slices,
            nodata_override.map(ScalarValue::F64),
            unscale,
        )
    }

    pub fn new_scalar(
        meta: &ArrayMeta,
        dims: &ArrangedDims,
        time_axis: usize,
        pinned: &[(usize, u64)],
        slices: &[TemporalSlice],
        nodata_override: Option<ScalarValue>,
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

        let ResolvedPins {
            base_chunk_coords,
            local_non_spatial,
        } = resolve_non_spatial_pins(meta, dims, pinned, &effective_chunk_shape, Some(time_axis))?;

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
                duration_days: s.duration_days,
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

        let scale_offset_f64 = if unscale {
            meta.scale_offset_f64()
        } else {
            None
        };

        Ok(Self {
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
            chunk_bytes,
            dtype,
            validity: PackedValidity::from_meta_scalar(meta, nodata_override),
            scale_offset_f64,
            has_fill: meta.can_fill_missing_chunk(),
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
        self.sample_at(bytes, self.elem_index(lz, local_y, local_x))
            .as_f64()
    }

    #[inline(always)]
    fn elem_index(&self, lz: usize, local_y: usize, local_x: usize) -> usize {
        self.base_elem + lz * self.st + local_y * self.sy + local_x * self.sx
    }

    #[inline(always)]
    fn sample_at(&self, bytes: &[u8], elem_idx: usize) -> TemporalSample {
        decode_temporal_sample(bytes, elem_idx, &self.validity, self.scale_offset_f64)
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
    read_timeseries_tz_slab_with_probe(store, req, &CancelProbe::default()).await
}

/// [`read_timeseries_tz_slab`] that checks `probe` before each fetch batch and inside each
/// parallel chunk decode.
pub async fn read_timeseries_tz_slab_with_probe(
    store: &dyn ZarrStore,
    req: &TimeseriesTzSlabRequest<'_>,
    probe: &CancelProbe,
) -> Result<TimeseriesTzSlab, ZarrError> {
    read_tz_slab(store, req, probe, &mut FxHashMap::default()).await
}

/// Read one slab, checking its shards against the `revisions` seen by earlier slabs of the series.
async fn read_tz_slab(
    store: &dyn ZarrStore,
    req: &TimeseriesTzSlabRequest<'_>,
    probe: &CancelProbe,
    revisions: &mut FxHashMap<String, ShardRevision>,
) -> Result<TimeseriesTzSlab, ZarrError> {
    probe.check()?;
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
    let batch_size = crate::virtual_store::chunk_batch_size(concurrency, plan.chunk_bytes);
    for (batch, coords) in spatial_coords.chunks(batch_size).enumerate() {
        probe.check()?;
        let indices: Vec<_> = coords
            .iter()
            .map(|&(tx, ty)| plan.chunk_coords_for(tz, tx, ty))
            .collect();
        let raw_slots = if let Some(scfg) = sharding {
            let (slots, observed) = fetch_sharded_raw_batch_with_meta(
                store,
                prefix,
                meta,
                scfg,
                index_cache,
                &indices,
                concurrency,
            )
            .await?;
            crate::sharding::check_batch_revisions(revisions, &observed)?;
            slots
        } else {
            let keys: Vec<_> = indices
                .iter()
                .map(|idx| {
                    let key = meta.chunk_key(idx);
                    if prefix.is_empty() {
                        key
                    } else {
                        format!("{prefix}/{key}")
                    }
                })
                .collect();
            crate::virtual_store::fetch_chunk_payloads(store, &keys, plan.has_fill, concurrency)
                .await?
                .into_iter()
                .zip(keys)
                .map(|(raw, key)| raw.map(|r| (r, key)))
                .collect()
        };
        let fetched: Vec<_> = raw_slots
            .into_iter()
            .enumerate()
            .filter_map(|(i, slot)| slot.map(|(raw, key)| (batch * batch_size + i, raw, key)))
            .collect();
        let codecs = sharding.map_or(&meta.codecs, |scfg| &scfg.inner_codecs);
        let work = DecodeWork::new(codecs, fetched.len(), plan.chunk_bytes);
        let results = decode_parallel(fetched, work, |(slot, raw, key)| {
            probe.check()?;
            let bytes = decode_nd_chunk_raw(meta, sharding, &raw, &key)?;
            if bytes.len() < plan.chunk_bytes {
                return Err(ZarrError::Codec {
                    codec: "chunk".into(),
                    chunk_key: format!("tz[{tz}] slot[{slot}]"),
                    detail: format!(
                        "decoded N-D chunk len {} < expected {}",
                        bytes.len(),
                        plan.chunk_bytes
                    ),
                });
            }
            Ok((slot, bytes))
        });
        for result in results {
            let (slot, decoded) = result?;
            chunks[slot] = Some(decoded);
        }
    }

    if chunks.iter().any(Option::is_none)
        && let Some((buf, len)) = unwritten_data_sample(meta, plan.dtype)
    {
        let sample = &buf[..len];
        let y = plan.sample_at(sample, 0).as_f64();
        if y.is_finite() {
            let elem_count = plan.chunk_bytes / len;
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
pub type TimeseriesSlabStream = std::pin::Pin<
    Box<dyn futures_util::Stream<Item = Result<TimeseriesTzSlab, ZarrError>> + 'static>,
>;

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
    stream_timeseries_chunks_with_probe(
        store,
        array_prefix,
        meta,
        plan,
        spatial_coords,
        max_concurrency,
        caps,
        CancelProbe::default(),
    )
}

/// [`stream_timeseries_chunks`] that aborts with [`ZarrError::Work`] once `probe` trips.
#[allow(clippy::too_many_arguments)]
pub fn stream_timeseries_chunks_with_probe(
    store: Arc<dyn ZarrStore>,
    array_prefix: String,
    meta: Arc<ArrayMeta>,
    plan: Arc<TemporalChunkPlan>,
    spatial_coords: Vec<(u32, u32)>,
    max_concurrency: usize,
    caps: &ZarrCaps,
    probe: CancelProbe,
) -> Result<TimeseriesSlabStream, ZarrError> {
    plan.check_timeseries_caps(spatial_coords.len(), caps)?;
    let index_cache = Arc::new(ShardIndexCache::new());
    let total_tz = plan.tz_groups.len();
    let start = (0usize, FxHashMap::default());

    Ok(Box::pin(stream::unfold(start, move |state| {
        let (tz_pos, mut revisions) = state;
        let store = Arc::clone(&store);
        let array_prefix = array_prefix.clone();
        let meta = Arc::clone(&meta);
        let plan = Arc::clone(&plan);
        let spatial_coords = spatial_coords.clone();
        let index_cache = Arc::clone(&index_cache);
        let probe = probe.clone();
        async move {
            if tz_pos >= total_tz {
                return None;
            }
            let res = read_tz_slab(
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
                &probe,
                &mut revisions,
            )
            .await;
            Some((res, (tz_pos + 1, revisions)))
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
///
/// An error from either method discards the session, and the reader reduces the window again on
/// CPU. The implementation records the failure in its own metrics.
pub trait TemporalGpuSession: crate::store::MaybeSend {
    fn push_slot_batch(&mut self, batch: TemporalGpuSlotBatch<'_>) -> Result<(), String>;

    fn finish_grid(self: Box<Self>, op: TemporalOp, tw: u32) -> Result<Vec<f32>, String>;
}

/// Optional GPU accelerator hook for streaming 3D `(T, Y, X)` temporal reductions.
pub trait TemporalCubeGpu: crate::store::MaybeSync {
    /// Inspect original timestamps before narrowing to f32 or starting a session.
    /// Declining here selects the CPU accumulator before any chunks are fetched.
    fn supports_slices(&self, _op: TemporalOp, _slices: &[TemporalSlice]) -> bool {
        true
    }

    fn should_use_gpu(
        &self,
        op: TemporalOp,
        num_slices: usize,
        slot_count: usize,
        tw: usize,
        th: usize,
    ) -> bool;

    fn start_session(
        &self,
        total_state_elems: usize,
    ) -> Result<Box<dyn TemporalGpuSession + '_>, String>;
}

/// Why one pass over a temporal window stopped. Only a GPU failure may be retried on CPU.
enum TemporalPassError {
    Gpu(ZarrError),
    Zarr(ZarrError),
}

impl From<TemporalPassError> for ZarrError {
    fn from(err: TemporalPassError) -> Self {
        let (TemporalPassError::Gpu(err) | TemporalPassError::Zarr(err)) = err;
        err
    }
}

impl From<ZarrError> for TemporalPassError {
    fn from(err: ZarrError) -> Self {
        Self::Zarr(err)
    }
}

impl From<cogzilla_rt::WorkError> for TemporalPassError {
    fn from(err: cogzilla_rt::WorkError) -> Self {
        Self::Zarr(err.into())
    }
}

type TemporalBlocks = Vec<Option<Arc<DecodedBand>>>;

/// Shard indices and versions seen while reducing one temporal window.
#[derive(Default)]
struct ShardSnapshot {
    indices: ShardIndexCache,
    revisions: FxHashMap<String, ShardRevision>,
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
    pub nodata_scalar: Option<ScalarValue>,
    pub unscale: bool,
}

// One byte denotes a fully masked tile. Reject any other unexpected size so
// an unusable entry falls back to reduction instead of changing the result.
fn cached_temporal_band(
    entry: &crate::ValidatedChunkEntry,
    elems: usize,
    tw: usize,
    vw: usize,
    vh: usize,
) -> Option<Option<Arc<DecodedBand>>> {
    if entry.payload.len() == 1 {
        return Some(None);
    }
    if entry.payload.len() != elems * 8 {
        return None;
    }
    let plane = entry
        .payload
        .as_chunks::<8>()
        .0
        .iter()
        .copied()
        .map(f64::from_ne_bytes)
        .collect();
    Some(band_from_plane(plane, tw, vw, vh).map(Arc::new))
}

impl<'a> TemporalWindowRequest<'a> {
    fn plane_key_prefix(&self, plan: &TemporalChunkPlan) -> String {
        use sha2::{Digest, Sha256};
        // Hash actual processing order. Within a time chunk, even a permutation
        // of identical slice selections can change floating-point rounding.
        let mut hash = Sha256::new();
        for (_, group) in &plan.tz_groups {
            for s in group {
                hash.update((s.slice_idx as u64).to_le_bytes());
                hash.update(s.t_val.to_bits().to_le_bytes());
                hash.update(s.duration_days.to_bits().to_le_bytes());
                hash.update([u8::from(s.is_last)]);
            }
        }
        let fp = u128::from_be_bytes(hash.finalize().as_chunks::<16>().0[0]);
        let mut pins = self.pinned.to_vec();
        pins.sort_unstable_by_key(|&(ax, _)| ax);
        let pins = pins
            .iter()
            .map(|(ax, idx)| format!("{ax}={idx}"))
            .collect::<Vec<_>>()
            .join(",");
        let thr = self
            .params
            .threshold
            .filter(|_| self.op.requires_threshold())
            .unwrap_or_default()
            .to_bits();
        let omega = self
            .params
            .harmonic_omega
            .filter(|_| self.op.is_harmonic())
            .unwrap_or_default()
            .to_bits();
        let nodata = self.effective_nodata_scalar().map_or_else(
            || "-".into(),
            |n| {
                let (tag, bits) = n.cache_key_bits();
                format!("{tag}.{bits:016x}")
            },
        );
        format!(
            "{}/#tr1/{}/a{}.{}.{}/p{pins}/s{}.{fp:032x}/q{thr:016x}.{omega:016x}/n{nodata}/u{}",
            self.array_prefix.trim_matches('/'),
            self.op.as_str(),
            plan.time_axis,
            plan.y_axis,
            plan.x_axis,
            self.slices.len(),
            u8::from(plan.scale_offset_f64.is_some())
        )
    }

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
        Self::from_ranges(
            array_prefix,
            meta,
            dims,
            op,
            slices,
            window.cols(),
            window.rows(),
        )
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
            nodata_scalar: None,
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

    chunk_read_setters!();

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
        self.read_temporal_window_with_gpu_and_probe(store, gpu, &CancelProbe::default())
            .await
    }

    /// Reduce a temporal window with cooperative cancellation between chunks.
    pub async fn read_temporal_window_with_gpu_and_probe(
        &self,
        store: &dyn ZarrStore,
        gpu: Option<&dyn TemporalCubeGpu>,
        probe: &CancelProbe,
    ) -> Result<ZarrWindowBlocks, ZarrError> {
        probe.check()?;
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
            unscale,
            ..
        } = *self;
        params.validate_for_op(op, slices.len())?;

        let effective_nodata = self.effective_nodata_scalar();
        let window = ChunkWindow::from_pixel_window_dims(meta, dims, x0, y0, x1, y1)?;
        let plan = TemporalChunkPlan::new_scalar(
            meta,
            dims,
            time_axis,
            pinned,
            slices,
            effective_nodata,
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
        const MAX_BATCH_ELEMS: usize = 16 * 1024 * 1024;
        enum Backend<'g> {
            Cpu(Vec<TileTemporalAccumulator>),
            Gpu {
                session: Box<dyn TemporalGpuSession + 'g>,
                started: Vec<bool>,
            },
        }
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
                    && slot_plane <= MAX_BATCH_ELEMS
                    && total_state_elems > 0
            })
            .filter(|g| g.supports_slices(op, slices))
            .filter(|g| g.should_use_gpu(op, slices.len(), slot_dims.len(), tw, th));
        let session = match can_gpu.map(|g| g.start_session(total_state_elems)) {
            Some(Ok(session)) => Some(session),
            Some(Err(_)) => {
                probe.check()?;
                None
            }
            None => None,
        };
        let prefix = array_prefix.trim_matches('/');
        let concurrency = max_concurrency.max(1);
        let decode = decode_row_fn(&plan.validity);
        let fold = fold_row_fn(op);
        let exact_count = matches!(op, TemporalOp::CountAbove | TemporalOp::CountBelow)
            && matches!(
                plan.validity,
                PackedValidity::U64(_) | PackedValidity::I64(_)
            )
            && plan.scale_offset_f64.is_none();
        let mut scratch = Vec::new();

        // Compact active slots so cache hits and followers need no accumulator
        // or fetch job. GPU sessions always process the full grid in order.
        let mut reduce_slots = async |active: &[usize],
                                      session: Option<Box<dyn TemporalGpuSession + '_>>,
                                      snapshot: &mut ShardSnapshot|
               -> Result<TemporalBlocks, TemporalPassError> {
            let ShardSnapshot { indices, revisions } = snapshot;
            let indices = &*indices;
            let mut backend = match session {
                Some(session) => Backend::Gpu {
                    session,
                    started: vec![false; active.len()],
                },
                None => {
                    if !exact_count && scratch.is_empty() {
                        scratch.resize(slot_dims.iter().map(|slot| slot.2).max().unwrap_or(0), 0.0);
                    }
                    Backend::Cpu(
                        active
                            .iter()
                            .map(|&i| {
                                let (_, _, vw, vh) = slot_dims[i];
                                TileTemporalAccumulator::new_with_params(op, params, tw, th, vw, vh)
                            })
                            .collect(),
                    )
                }
            };
            // Build jobs ordered by `tz` and poll them in completion order via `FuturesUnordered`
            // while bounding `in_flight + ready <= concurrency` and draining `ready` in deterministic
            // chronological order. Unlike `.buffered(concurrency)`, this surfaces any cancellation or
            // fetch error immediately without waiting behind an earlier stalled chunk.
            let mut jobs = Vec::with_capacity(plan.tz_groups.len() * active.len());
            for (tz_pos, (tz, _)) in plan.tz_groups.iter().enumerate() {
                for (slot, &i) in active.iter().enumerate() {
                    let (tx, ty, _, _) = slot_dims[i];
                    let idx = plan.chunk_coords_for(*tz, tx, ty);
                    jobs.push((tz_pos, slot, idx));
                }
            }

            let mut pending_jobs = jobs.into_iter().enumerate();
            let mut in_flight = FuturesUnordered::new();
            let mut ready: BTreeMap<usize, (usize, usize, Option<Vec<u8>>)> = BTreeMap::new();
            let mut next_seq = 0usize;

            let make_job = |seq: usize, tz_pos: usize, slot: usize, idx: Vec<u64>| {
                let sharding = plan.sharding.clone();
                let has_fill = plan.has_fill;
                async move {
                    probe.check()?;
                    let (raw, observed) = fetch_nd_chunk_raw(
                        store,
                        prefix,
                        meta,
                        sharding.as_deref(),
                        indices,
                        &idx,
                        has_fill,
                    )
                    .await?;
                    probe.check()?;
                    let decoded = raw
                        .map(|(raw, key)| {
                            decode_nd_chunk_raw(meta, sharding.as_deref(), &raw, &key)
                        })
                        .transpose()?;
                    Ok::<_, ZarrError>((seq, tz_pos, slot, decoded, observed))
                }
            };

            while in_flight.len() < concurrency {
                let Some((seq, (tz_pos, slot, idx))) = pending_jobs.next() else {
                    break;
                };
                in_flight.push(make_job(seq, tz_pos, slot, idx));
            }

            let omega = params.harmonic_omega.unwrap_or(2.0 * std::f64::consts::PI);
            let is_harmonic = op.is_harmonic();

            // Unwritten chunks supply the v3 storage fill or v2 implicit zero
            // unless masked by CF nodata, `valid_range`, override, or
            // `NaN` (#1878). Probe lazily on the first absent chunk so present-only reads do zero
            // extra work, and stream the constant value directly without allocating an N-D buffer.
            let mut unwritten_fill_y: Option<Option<TemporalSample>> = None;

            while let Some(res) = in_flight.next().await {
                probe.check()?;
                let (seq, tz_pos, slot, decoded, observed) = res?;
                crate::sharding::check_batch_revisions(revisions, &observed)?;
                ready.insert(seq, (tz_pos, slot, decoded));

                while let Some((tz_pos, slot, decoded)) = ready.remove(&next_seq) {
                    next_seq += 1;
                    probe.check()?;
                    let (_, _, vw, vh) = slot_dims[active[slot]];
                    enum Samples<'a> {
                        Decoded(&'a [u8]),
                        Fill(TemporalSample),
                    }
                    let source = match decoded.as_deref() {
                        Some(bytes) if bytes.len() < plan.chunk_bytes => {
                            return Err(TemporalPassError::Zarr(ZarrError::Codec {
                                codec: "chunk".into(),
                                chunk_key: format!("tz[{tz_pos}] slot[{slot}]"),
                                detail: format!(
                                    "decoded N-D chunk len {} < expected {}",
                                    bytes.len(),
                                    plan.chunk_bytes
                                ),
                            }));
                        }
                        Some(bytes) => Samples::Decoded(bytes),
                        None => {
                            let Some(fill) = *unwritten_fill_y.get_or_insert_with(|| {
                                unwritten_data_sample(meta, plan.dtype).and_then(|(buf, len)| {
                                    let y = plan.sample_at(&buf[..len], 0);
                                    y.as_f64().is_finite().then_some(y)
                                })
                            }) else {
                                continue;
                            };
                            Samples::Fill(fill)
                        }
                    };
                    let sample = |lz, r, c| match source {
                        Samples::Decoded(bytes) => plan.sample_at(bytes, plan.elem_index(lz, r, c)),
                        Samples::Fill(fill) => fill,
                    };
                    let slices = &plan.tz_groups[tz_pos].1;
                    match &mut backend {
                        Backend::Gpu { session, started } => {
                            let slice_elems = vw * vh;
                            let max_batch_t = MAX_BATCH_ELEMS / slice_elems.max(1);
                            for sub in slices.chunks(max_batch_t) {
                                probe.check()?;
                                let mut batch_f32 = Vec::with_capacity(sub.len() * slice_elems);
                                for s in sub {
                                    for r in 0..vh {
                                        for c in 0..vw {
                                            let y = sample(s.lz, r, c).as_f64();
                                            batch_f32.push(if y.is_finite() {
                                                y as f32
                                            } else {
                                                f32::NAN
                                            });
                                        }
                                    }
                                }
                                let t_vals_f32: Vec<f32> =
                                    sub.iter().map(|s| s.t_val as f32).collect();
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
                                        merge: started[slot],
                                    })
                                    .map_err(|detail| {
                                        TemporalPassError::Gpu(ZarrError::Codec {
                                            codec: "gpu-temporal".into(),
                                            chunk_key: format!("tz[{tz_pos}] slot[{slot}]"),
                                            detail,
                                        })
                                    })?;
                                started[slot] = true;
                            }
                        }
                        Backend::Cpu(accumulators) => {
                            let acc = &mut accumulators[slot];
                            for s in slices {
                                probe.check()?;
                                let trig = if is_harmonic {
                                    (omega * s.t_val).sin_cos()
                                } else {
                                    (0.0, 0.0)
                                };
                                let ctx = RowCtx {
                                    t_val: s.t_val,
                                    trig,
                                    is_last: s.is_last,
                                    duration_days: s.duration_days,
                                };
                                for r in 0..vh {
                                    // A conversion to f64 would round integers above 2^53
                                    // before comparing them with the threshold.
                                    if exact_count {
                                        for c in 0..vw {
                                            acc.update_pixel_with_trig(
                                                r * tw + c,
                                                sample(s.lz, r, c),
                                                s.t_val,
                                                trig,
                                                s.is_last,
                                                s.duration_days,
                                            );
                                        }
                                        continue;
                                    }
                                    let row = &mut scratch[..vw];
                                    match source {
                                        Samples::Fill(fill) => row.fill(fill.as_f64()),
                                        Samples::Decoded(bytes) => {
                                            decode(
                                                &plan.validity,
                                                bytes,
                                                plan.elem_index(s.lz, r, 0),
                                                plan.sx,
                                                row,
                                            );
                                            if let Some((scale, offset)) = plan.scale_offset_f64 {
                                                for y in &mut *row {
                                                    *y = *y * scale + offset;
                                                }
                                            }
                                        }
                                    }
                                    fold(acc, r * tw, row, &ctx);
                                }
                            }
                        }
                    }
                }

                while in_flight.len() + ready.len() < concurrency {
                    let Some((seq, (tz_pos, slot, idx))) = pending_jobs.next() else {
                        break;
                    };
                    in_flight.push(make_job(seq, tz_pos, slot, idx));
                }
            }

            probe.check()?;
            let blocks = match backend {
                Backend::Gpu { session, .. } => {
                    let gpu_out = session.finish_grid(op, tw as u32).map_err(|detail| {
                        TemporalPassError::Gpu(ZarrError::Codec {
                            codec: "gpu-temporal".into(),
                            chunk_key: prefix.into(),
                            detail,
                        })
                    })?;
                    slot_dims
                        .iter()
                        .enumerate()
                        .map(|(slot, &(_, _, vw, vh))| {
                            let start = slot * slot_plane;
                            let mut slab = AlignedF32Slab::new_uninit(slot_plane);
                            slab.as_mut_slice()
                                .copy_from_slice(&gpu_out[start..start + slot_plane]);
                            let stats = compute_stats_float(slab.as_slice(), tw, vw, vh);
                            (!stats.all_nodata).then(|| {
                                Arc::new(DecodedBand {
                                    data: BandData::F32(slab),
                                    width: vw as u32,
                                    height: vh as u32,
                                    stats,
                                })
                            })
                        })
                        .collect()
                }
                Backend::Cpu(accumulators) => accumulators
                    .into_iter()
                    .zip(active)
                    .map(|(acc, &i)| {
                        let (_, _, vw, vh) = slot_dims[i];
                        band_from_plane(acc.finalize_plane(), tw, vw, vh).map(Arc::new)
                    })
                    .collect(),
            };
            Ok(blocks)
        };

        let mut active: Vec<usize> = (0..slot_dims.len()).collect();
        let blocks = if let Some(session) = session {
            // A failed GPU pass leaves nothing behind. Retry directly on CPU with a fresh shard
            // snapshot, bypassing the decoded-plane cache so a warm cached tile cannot mix with
            // a newer shard revision.
            let mut snapshot = ShardSnapshot::default();
            match reduce_slots(&active, Some(session), &mut snapshot).await {
                Ok(blocks) => blocks,
                Err(TemporalPassError::Gpu(_)) => {
                    probe.check()?;
                    let mut retry_snapshot = ShardSnapshot::default();
                    reduce_slots(&active, None, &mut retry_snapshot).await?
                }
                Err(TemporalPassError::Zarr(err)) => return Err(err),
            }
        } else if !store.has_decoded_chunk_cache() || slot_plane > 16 * 1024 * 1024 / 8 {
            let mut snapshot = ShardSnapshot::default();
            reduce_slots(&active, None, &mut snapshot).await?
        } else {
            let mut snapshot = ShardSnapshot::default();
            use crate::{DecodedChunkClaim, DecodedFlightResult, ValidatedChunkEntry};
            let token = store.decoded_chunk_token();
            let base = self.plane_key_prefix(&plan);
            let keys: Vec<_> = slot_dims
                .iter()
                .map(|(tx, ty, _, _)| format!("{base}/c{tx}.{ty}"))
                .collect();
            let mut claims = store
                .claim_decoded_chunks_at(&keys, token)
                .map(Vec::into_iter);
            let mut blocks = vec![None; keys.len()];
            let mut leaders = Vec::new();
            let mut followers = Vec::new();
            let restore = |i: usize, entry: &ValidatedChunkEntry| {
                let (_, _, vw, vh) = slot_dims[i];
                cached_temporal_band(entry, slot_plane, tw, vw, vh)
            };
            active.clear();
            for (i, key) in keys.iter().enumerate() {
                probe.check()?;
                let claim = claims.as_mut().and_then(Iterator::next).or_else(|| {
                    store
                        .get_decoded_chunk_at(key, token)
                        .map(DecodedChunkClaim::Hit)
                });
                let leader = match claim {
                    Some(DecodedChunkClaim::Hit(entry)) => {
                        if let Some(band) = restore(i, &entry) {
                            blocks[i] = band;
                            continue;
                        }
                        None
                    }
                    Some(DecodedChunkClaim::Follower(future)) => {
                        followers.push((i, future));
                        continue;
                    }
                    Some(DecodedChunkClaim::Owner(leader)) => Some(leader),
                    None => None,
                };
                active.push(i);
                leaders.push(leader);
            }
            // Complete every owned flight before waiting on a peer. Overlapping
            // windows can each lead one tile and follow the other.
            loop {
                if !active.is_empty() {
                    let reduced = reduce_slots(&active, None, &mut snapshot).await?;
                    for ((i, band), leader) in active.drain(..).zip(reduced).zip(leaders.drain(..))
                    {
                        probe.check()?;
                        let payload = match &band {
                            None => vec![0],
                            Some(band) => {
                                let BandData::F64(plane) = &band.data else {
                                    unreachable!()
                                };
                                plane.iter().flat_map(|y| y.to_ne_bytes()).collect()
                            }
                        };
                        let entry = Arc::new(ValidatedChunkEntry::unvalidated(payload));
                        if let Some(leader) = leader {
                            leader.finish(DecodedFlightResult::Ready(entry));
                        } else {
                            store.put_decoded_chunk_at(&keys[i], token, entry);
                        }
                        blocks[i] = band;
                    }
                }
                for (i, future) in followers.drain(..) {
                    let result = future.await;
                    probe.check()?;
                    if let Some(DecodedFlightResult::Ready(entry)) = result
                        && let Some(band) = restore(i, &entry)
                    {
                        blocks[i] = band;
                    } else {
                        // Cancelled, failed or unusable flight. Retry independently
                        // under the original epoch, without claiming again.
                        active.push(i);
                        leaders.push(None);
                    }
                }
                if active.is_empty() {
                    break;
                }
            }
            blocks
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

#[inline(always)]
fn decode_ne_vec<T, const N: usize>(
    bytes: &[u8],
    total: usize,
    from_ne: impl Fn([u8; N]) -> T,
) -> Box<[T]> {
    let mut vals = Vec::with_capacity(total);
    for &c in bytes[..total * N].as_chunks::<N>().0 {
        vals.push(from_ne(c));
    }
    vals.into_boxed_slice()
}

/// Write floating output and fuse statistics for a full chunk. Edge statistics exclude padding.
fn write_float_block<F: BandFloat>(
    dst: &mut [F],
    samples: impl Iterator<Item = F>,
    dims: ChunkBlockDims,
) -> BlockStats {
    if dims.valid_w != dims.tile_w || dims.valid_h != dims.tile_h {
        for (slot, value) in dst.iter_mut().zip(samples) {
            *slot = value;
        }
        return compute_stats_float::<F>(
            dst,
            dims.tile_w as usize,
            dims.valid_w as usize,
            dims.valid_h as usize,
        );
    }
    let mut min = F::INF;
    let mut max = F::NEG_INF;
    let mut missing = 0;
    for (slot, value) in dst.iter_mut().zip(samples) {
        *slot = value;
        missing += usize::from(value.into().is_nan());
        if value < min {
            min = value;
        }
        if value > max {
            max = value;
        }
    }
    if missing == dst.len() {
        BlockStats::ALL_NODATA
    } else {
        BlockStats {
            all_nodata: false,
            no_nodata: missing == 0,
            min: min.to_clamped_f32(),
            max: max.to_clamped_f32(),
        }
    }
}

fn decode_real_block<T: Copy + PartialOrd, F: BandFloat, const N: usize>(
    bytes: &[u8],
    dims: ChunkBlockDims,
    dst: &mut [F],
    rule: &Scalar<T>,
    decode: impl Fn([u8; N]) -> T,
    project: impl Fn(T) -> F,
) -> BlockStats {
    let samples = bytes[..dst.len() * N]
        .as_chunks::<N>()
        .0
        .iter()
        .copied()
        .map(decode);
    match (&rule.range, rule.missing.as_slice()) {
        (None, []) => write_float_block(dst, samples.map(project), dims),
        (None, &[one]) => write_float_block(
            dst,
            samples.map(|v| if v == one { F::NAN } else { project(v) }),
            dims,
        ),
        _ => write_float_block(
            dst,
            samples.map(|v| if rule.accepts(v) { project(v) } else { F::NAN }),
            dims,
        ),
    }
}

fn decode_complex_pairs<const N: usize, F: BandFloat>(
    bytes: &[u8],
    re_dst: &mut [F],
    im_dst: &mut [F],
    rule: &Complex<F>,
    decode: impl Fn([u8; N]) -> F,
) {
    let pairs = bytes[..re_dst.len() * N * 2]
        .as_chunks::<N>()
        .0
        .as_chunks::<2>()
        .0;
    for ((r, i), &[re, im]) in re_dst.iter_mut().zip(im_dst).zip(pairs) {
        let pair = (decode(re), decode(im));
        (*r, *i) = if rule.accepts(pair) {
            pair
        } else {
            (F::NAN, F::NAN)
        };
    }
}

fn bytes_to_exact_int64_block(
    bytes: &[u8],
    dims: ChunkBlockDims,
    validity: &PackedValidity,
    nodata_override: Option<ScalarValue>,
) -> ExactInt64Block {
    let ChunkBlockDims {
        tile_w,
        tile_h,
        valid_w,
        valid_h,
    } = dims;
    let total = (tile_w as usize) * (tile_h as usize);
    let data = match validity {
        PackedValidity::I64(rule) => ExactInt64BlockData::I64 {
            data: decode_ne_vec(bytes, total, i64::from_ne_bytes),
            nodata: rule.missing.clone(),
            nodata_override: nodata_override.and_then(ScalarValue::exact_i64),
        },
        PackedValidity::U64(rule) => ExactInt64BlockData::U64 {
            data: decode_ne_vec(bytes, total, u64::from_ne_bytes),
            nodata: rule.missing.clone(),
            nodata_override: nodata_override.and_then(ScalarValue::exact_u64),
        },
        _ => unreachable!("bytes_to_exact_int64_block called for non-int64/uint64 dtype"),
    };
    ExactInt64Block {
        data,
        width: valid_w,
        height: valid_h,
    }
}

/// Decode a native-endian plane. Mask packed samples before converting them to the band dtype.
fn bytes_to_decoded_band(
    bytes: &[u8],
    dims: ChunkBlockDims,
    validity: &PackedValidity,
) -> DecodedBand {
    let ChunkBlockDims {
        tile_w,
        tile_h,
        valid_w,
        valid_h,
    } = dims;
    let (tw, vw, vh) = (tile_w as usize, valid_w as usize, valid_h as usize);
    let total = tw * tile_h as usize;

    macro_rules! f32_band {
        ($rule:expr, $decode:expr) => {{
            let mut slab = AlignedF32Slab::new_uninit(total);
            let stats =
                decode_real_block(bytes, dims, slab.as_mut_slice(), $rule, $decode, f32::from);
            (BandData::F32(slab), stats)
        }};
    }
    macro_rules! f64_band {
        ($rule:expr, $decode:expr, $project:expr) => {{
            let mut data = vec![0.0f64; total].into_boxed_slice();
            let stats = decode_real_block(bytes, dims, &mut data, $rule, $decode, $project);
            (BandData::F64(data), stats)
        }};
    }
    use PackedValidity::*;
    let (data, stats) = match validity {
        U8(rule) if rule.missing.len() <= 1 && rule.range.is_none() => {
            let nodata = rule.missing.first().copied();
            let data: Box<[u8]> = bytes[..total].into();
            let stats = compute_stats_uint(&data, tw, vw, vh, nodata);
            (BandData::U8 { data, nodata }, stats)
        }
        U16(rule) if rule.missing.len() <= 1 && rule.range.is_none() => {
            let nodata = rule.missing.first().copied();
            let samples = bytes[..total * 2]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| u16::from_ne_bytes(b));
            let mut data = Vec::with_capacity(total);
            let stats = if valid_w == tile_w && valid_h == tile_h {
                uint_stats(samples.inspect(|&v| data.push(v)), nodata)
            } else {
                data.extend(samples);
                compute_stats_uint(&data, tw, vw, vh, nodata)
            };
            let data = data.into_boxed_slice();
            (BandData::U16 { data, nodata }, stats)
        }
        U8(rule) => f32_band!(rule, u8::from_ne_bytes),
        I8(rule) => f32_band!(rule, i8::from_ne_bytes),
        U16(rule) => f32_band!(rule, u16::from_ne_bytes),
        I16(rule) => f32_band!(rule, i16::from_ne_bytes),
        F16(rule) => f32_band!(rule, |b| half::f16::from_bits(u16::from_ne_bytes(b))
            .to_f32()),
        F32(rule) => f32_band!(rule, f32::from_ne_bytes),
        I32(rule) => f64_band!(rule, i32::from_ne_bytes, f64::from),
        U32(rule) => f64_band!(rule, u32::from_ne_bytes, f64::from),
        I64(rule) => f64_band!(rule, i64::from_ne_bytes, |v| v as f64),
        U64(rule) => f64_band!(rule, u64::from_ne_bytes, |v| v as f64),
        F64(rule) => f64_band!(rule, f64::from_ne_bytes, f64::from),
        CInt16(rule) | CFloat32(rule) => {
            let mut re = AlignedF32Slab::new_uninit(total);
            let mut im = AlignedF32Slab::new_uninit(total);
            if matches!(validity, CFloat32(_)) {
                decode_complex_pairs(
                    bytes,
                    re.as_mut_slice(),
                    im.as_mut_slice(),
                    rule,
                    f32::from_ne_bytes,
                );
            } else {
                decode_complex_pairs(bytes, re.as_mut_slice(), im.as_mut_slice(), rule, |b| {
                    f32::from(i16::from_ne_bytes(b))
                });
            }
            let stats = compute_stats_complex(re.as_slice(), im.as_slice(), tw, vw, vh);
            (BandData::ComplexF32 { re, im }, stats)
        }
        CInt32(rule) | CFloat64(rule) => {
            let mut re = vec![0.0f64; total].into_boxed_slice();
            let mut im = vec![0.0f64; total].into_boxed_slice();
            if matches!(validity, CFloat64(_)) {
                decode_complex_pairs(bytes, &mut re, &mut im, rule, f64::from_ne_bytes);
            } else {
                decode_complex_pairs(bytes, &mut re, &mut im, rule, |b| {
                    f64::from(i32::from_ne_bytes(b))
                });
            }
            let stats = compute_stats_complex(&re, &im, tw, vw, vh);
            (BandData::ComplexF64 { re, im }, stats)
        }
    };
    DecodedBand {
        data,
        width: valid_w,
        height: valid_h,
        stats,
    }
}

trait CompactUint: Copy + Ord {
    const ZERO: Self;
    const MAX_VAL: Self;
    fn to_f32(self) -> f32;
}

impl CompactUint for u8 {
    const ZERO: Self = 0;
    const MAX_VAL: Self = u8::MAX;
    #[inline(always)]
    fn to_f32(self) -> f32 {
        f32::from(self)
    }
}

impl CompactUint for u16 {
    const ZERO: Self = 0;
    const MAX_VAL: Self = u16::MAX;
    #[inline(always)]
    fn to_f32(self) -> f32 {
        f32::from(self)
    }
}

fn compute_stats_uint<T: CompactUint>(
    data: &[T],
    stride: usize,
    vw: usize,
    vh: usize,
    nd: Option<T>,
) -> BlockStats {
    let samples = (0..vh).flat_map(|row| data[row * stride..row * stride + vw].iter().copied());
    uint_stats(samples, nd)
}

fn uint_stats<T: CompactUint>(samples: impl Iterator<Item = T>, nodata: Option<T>) -> BlockStats {
    let mut min = T::MAX_VAL;
    let mut max = T::ZERO;
    let mut has_valid = false;
    let mut has_missing = false;
    match nodata {
        None => {
            for value in samples {
                has_valid = true;
                min = min.min(value);
                max = max.max(value);
            }
        }
        Some(nd) => {
            for value in samples {
                let missing = value == nd;
                has_missing |= missing;
                has_valid |= !missing;
                min = min.min(if missing { T::MAX_VAL } else { value });
                max = max.max(if missing { T::ZERO } else { value });
            }
        }
    }
    if has_valid {
        BlockStats {
            all_nodata: false,
            no_nodata: !has_missing,
            min: min.to_f32(),
            max: max.to_f32(),
        }
    } else {
        BlockStats::ALL_NODATA
    }
}

pub(crate) fn compute_stats_float<F: BandFloat>(
    data: &[F],
    stride: usize,
    vw: usize,
    vh: usize,
) -> BlockStats {
    let mut has_valid = false;
    let mut has_nan = false;
    let mut min = F::INF;
    let mut max = F::NEG_INF;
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
            min: min.to_clamped_f32(),
            max: max.to_clamped_f32(),
        }
    }
}

pub(crate) trait BandFloat: Copy + PartialOrd + Into<f64> {
    const NAN: Self;
    const INF: Self;
    const NEG_INF: Self;
    fn is_nan(self) -> bool;
    fn is_finite(self) -> bool;
    fn hypot(self, other: Self) -> Self;
    fn to_clamped_f32(self) -> f32;
}

impl BandFloat for f32 {
    const NAN: Self = f32::NAN;
    const INF: Self = f32::INFINITY;
    const NEG_INF: Self = f32::NEG_INFINITY;
    #[inline(always)]
    fn is_nan(self) -> bool {
        f32::is_nan(self)
    }
    #[inline(always)]
    fn is_finite(self) -> bool {
        f32::is_finite(self)
    }
    #[inline(always)]
    fn hypot(self, other: Self) -> Self {
        f32::hypot(self, other)
    }
    #[inline(always)]
    fn to_clamped_f32(self) -> f32 {
        self
    }
}

impl BandFloat for f64 {
    const NAN: Self = f64::NAN;
    const INF: Self = f64::INFINITY;
    const NEG_INF: Self = f64::NEG_INFINITY;
    #[inline(always)]
    fn is_nan(self) -> bool {
        f64::is_nan(self)
    }
    #[inline(always)]
    fn is_finite(self) -> bool {
        f64::is_finite(self)
    }
    #[inline(always)]
    fn hypot(self, other: Self) -> Self {
        f64::hypot(self, other)
    }
    #[inline(always)]
    fn to_clamped_f32(self) -> f32 {
        (self as f32).clamp(f32::MIN, f32::MAX)
    }
}

fn compute_stats_complex<F: BandFloat>(
    re: &[F],
    im: &[F],
    stride: usize,
    vw: usize,
    vh: usize,
) -> BlockStats {
    let mut all_nodata = true;
    let mut no_nodata = true;
    let mut min = F::INF;
    let mut max = F::NEG_INF;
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
            min: min.to_clamped_f32(),
            max: max.to_clamped_f32(),
        }
    }
}

#[cfg(test)]
mod tests;
