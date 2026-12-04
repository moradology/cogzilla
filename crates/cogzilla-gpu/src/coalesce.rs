//! Heterogeneous command-buffer micro-batcher (`GpuCoalescer`).
//!
//! Coalesces arbitrary concurrent GPU jobs — across different COGs, slabs, colormaps,
//! `CoordPlan`s (`Separable1D`, 17×17 `Grid2D`, `Exact2D`), output formats (`Rgba8`, `IndexedU8`,
//! `RawF32`), and shader families (single-band colormap + DEM numpy-gradient / Terrarium / TerrainRGB)
//! — into **one `wgpu::CommandEncoder` → one `queue.submit()` → one `staging_buf.map_async()` →
//! one `device.poll(Wait)`**.
//!
//! This eliminates `(K - 1)` Metal/Vulkan synchronization fences across concurrent HTTP tile
//! requests without requiring callers to use a batch API or share the same source slab.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use bytemuck::{Pod, Zeroable};

use crate::colormap::{GpuColormapMode, GpuPixelOutput};
use crate::context::{GpuContext, GpuError, GpuHealth};
use crate::expr::{GpuColorFormula, GpuInstr, GpuMultiBandSlab};
use crate::jpeg::JpegDctPipeline;
use crate::resample::GpuSlab;
use crate::stats::StatsPipeline;
use crate::wgpu_util::{
    IdleShrinkTracker, MapWaitError, UnmapGuard, create_buffer_checked, safe_unmap,
    with_error_scopes,
};
use cogzilla_raster::telemetry::{AtomicHistogram, HistogramSnapshot, duration_to_us};
use cogzilla_raster::{DemAlgorithm, PansharpenParams, SpeckleAlgorithm};

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct ColormapParams {
    src_w: u32,
    src_h: u32,
    src_stride: u32,
    dst_w: u32,
    dst_h: u32,
    mode: u32,
    rescale_min: f32,
    inv_range_255: f32,
    _pad0: u32,
    coord_mode: u32,
    scale_x: f32,
    scale_y: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct TerrainParams {
    src_w: u32,
    src_h: u32,
    src_stride: u32,
    dst_w: u32,
    dst_h: u32,
    resample_mode: u32,
    alg_mode: u32,
    coord_mode: u32,
    inv_dx: f32,
    inv_dy: f32,
    z_factor: f32,
    sun_e: f32,
    sun_n: f32,
    sun_u: f32,
    rescale_min: f32,
    inv_range_255: f32,
    inv_range_254: f32,
    _pad1: f32,
    _pad2: f32,
    _pad3: f32,
    horizon_radius: u32,
    horizon_dirs: u32,
    penumbra_deg: f32,
    ambient_svf: f32,
    formula_flags: u32,
    saturation: f32,
    /// Sub-mode for the algorithm in `alg_mode`; [`DemAlgorithm::gpu_submode`] is the only writer.
    alg_submode: u32,
    _pad5: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct ExprParams {
    src_w: u32,
    src_h: u32,
    src_stride: u32,
    band_stride: u32,
    dst_w: u32,
    dst_h: u32,
    num_bands: u32,
    num_instrs: u32,
    resample_mode: u32,
    formula_flags: u32,
    coord_mode: u32,
    _pad1: u32,
    rescale_min: f32,
    inv_range_255: f32,
    inv_range_254: f32,
    saturation: f32,
    rgb_min: [f32; 4],
    rgb_inv_255: [f32; 4],
    rgb_nodata_fill: [f32; 4],
    scale_x: f32,
    scale_y: f32,
    _pad2: u32,
    _pad3: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct SpeckleParams {
    src_w: u32,
    src_h: u32,
    src_stride: u32,
    band_stride: u32,
    dst_w: u32,
    dst_h: u32,
    num_bands: u32,
    resample_mode: u32,
    alg_mode: u32,
    radius: u32,
    coord_mode: u32,
    to_db: u32,
    looks: f32,
    rescale_min: f32,
    inv_range_255: f32,
    inv_range_254: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct PanParams {
    pan_src_w: u32,
    pan_src_h: u32,
    pan_src_stride: u32,
    dst_w: u32,
    dst_h: u32,
    pan_resample_mode: u32,
    pan_coord_mode: u32,
    method: u32,
    has_nir: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    weights: [f32; 4],
}

/// Optional post-speckle composition run on the linear-power filtered planes inside `CoalescedJob::Speckle`.
#[derive(Debug, Clone)]
pub enum GpuSpecklePost {
    None,
    SarRgb,
    Expr(Vec<GpuInstr>),
}

/// Owned coordinate plan for submission to `GpuCoalescer`.
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)] // Grid2D keeps 17x17 f32 control grids inline to avoid per-tile heap allocs
pub enum OwnedCoordPlan {
    Separable1D { u: Vec<f32>, v: Vec<f32> },
    Grid2D { dst_w: usize, dst_h: usize, grid_u: [f32; 289], grid_v: [f32; 289] },
    Exact2D { dst_w: usize, dst_h: usize, u: Vec<f32>, v: Vec<f32> },
    /// 1D separable axes packed into `uv_packed = [u (dst_w), v (dst_h)]` + 1-bit-per-pixel mask.
    SeparableMasked {
        dst_w: usize,
        dst_h: usize,
        uv_packed: Vec<f32>,
        mask_bits: Vec<u32>,
    },
    /// 17×17 Grid2D packed into `uv_packed = [grid_u (289), grid_v (289)]` + 1-bit-per-pixel mask.
    Grid2DMasked {
        dst_w: usize,
        dst_h: usize,
        uv_packed: Vec<f32>,
        mask_bits: Vec<u32>,
    },
}

impl OwnedCoordPlan {
    /// Output raster dimensions `(dst_w, dst_h)` for this coordinate plan.
    #[inline]
    pub fn dst_dims(&self) -> (usize, usize) {
        match self {
            Self::Separable1D { u, v } => (u.len(), v.len()),
            Self::Grid2D { dst_w, dst_h, .. }
            | Self::Exact2D { dst_w, dst_h, .. }
            | Self::SeparableMasked { dst_w, dst_h, .. }
            | Self::Grid2DMasked { dst_w, dst_h, .. } => (*dst_w, *dst_h),
        }
    }

    /// Slice a row band `[y0..y1]` out of `Separable1D`, `Exact2D`, or cell-aligned `Grid2D`
    /// plans so large bulk GPU readbacks can be dispatched in bounded strips that interleave
    /// cleanly with interactive tiles. Returns `None` for invalid ranges, malformed plans, or
    /// masked/unaligned plans (which dispatch in a single shot).
    pub fn slice_rows(&self, y0: usize, y1: usize) -> Option<Self> {
        let (dst_w, dst_h) = self.dst_dims();
        if y0 >= y1 || y1 > dst_h {
            return None;
        }
        match self {
            Self::Separable1D { u, v } => Some(Self::Separable1D {
                u: u.clone(),
                v: v.get(y0..y1)?.to_vec(),
            }),
            Self::Grid2D {
                dst_w,
                dst_h,
                grid_u,
                grid_v,
            } => {
                // Exact sub-grid evaluation when the strip aligns to the 16-cell vertical grid
                // (e.g. 256-row strips on 4096px = 1 cell/strip, 128-row on 2048px, etc.).
                let strip_h = y1 - y0;
                let y0_16 = y0.checked_mul(16)?;
                let y1_16 = y1.checked_mul(16)?;
                if *dst_h == 0
                    || !y0_16.is_multiple_of(*dst_h)
                    || !y1_16.is_multiple_of(*dst_h)
                {
                    return None;
                }
                let cell0 = y0_16 / *dst_h;
                let cell1 = y1_16 / *dst_h;
                if cell1 != cell0 + 1 {
                    return None;
                }
                let mut sub_u = [0.0f32; 289];
                let mut sub_v = [0.0f32; 289];
                let r0 = cell0 * 17;
                let r1 = (cell0 + 1) * 17;
                for j in 0..17usize {
                    let ty = (j as f32) / 16.0;
                    let dst_row = j * 17;
                    for i in 0..17usize {
                        let u0 = grid_u[r0 + i];
                        let v0 = grid_v[r0 + i];
                        sub_u[dst_row + i] = u0 + (grid_u[r1 + i] - u0) * ty;
                        sub_v[dst_row + i] = v0 + (grid_v[r1 + i] - v0) * ty;
                    }
                }
                Some(Self::Grid2D {
                    dst_w: *dst_w,
                    dst_h: strip_h,
                    grid_u: sub_u,
                    grid_v: sub_v,
                })
            }
            Self::Exact2D { u, v, .. } => {
                let start = y0.checked_mul(dst_w)?;
                let end = y1.checked_mul(dst_w)?;
                Some(Self::Exact2D {
                    dst_w,
                    dst_h: y1 - y0,
                    u: u.get(start..end)?.to_vec(),
                    v: v.get(start..end)?.to_vec(),
                })
            }
            _ => None,
        }
    }

    /// Returns `true` when `mode` uses the fixed-tap (unwidened, scale 1:1) GPU kernel on this
    /// plan, so strip-chunked dispatches cannot alter a widened downsampling kernel's scale.
    #[inline]
    pub fn is_unwidened(&self, mode: GpuColormapMode) -> bool {
        self.widened_scale(mode) == Some((1.0, 1.0))
    }

    /// Zero-allocation check that every `strip_rows` band of this plan is sliceable and stays
    /// unwidened (`scale == (1.0, 1.0)`) under `mode`, preventing a locally warped strip from
    /// switching to a widened kernel without cloning any coordinate buffers.
    pub fn all_strips_unwidened(&self, mode: GpuColormapMode, strip_rows: usize) -> bool {
        if strip_rows == 0 || !self.is_unwidened(mode) {
            return false;
        }
        let (dst_w, dst_h) = self.dst_dims();
        if dst_w == 0 || dst_h <= strip_rows {
            return false;
        }
        let is_unit =
            |(sx, sy): (f32, f32)| (snap_widened_scale(sx), snap_widened_scale(sy)) == (1.0, 1.0);
        match self {
            Self::Separable1D { u, v } => {
                if v.len() != dst_h {
                    return false;
                }
                let mut y0 = 0usize;
                while y0 < dst_h {
                    let y1 = (y0 + strip_rows).min(dst_h);
                    if !matches!(mode, GpuColormapMode::Nearest)
                        && !is_unit(separable_coord_scale(u, &v[y0..y1]))
                    {
                        return false;
                    }
                    y0 = y1;
                }
                true
            }
            Self::Exact2D { u, v, .. } => {
                let Some(total) = dst_w.checked_mul(dst_h) else {
                    return false;
                };
                if u.len() < total || v.len() < total {
                    return false;
                }
                let mut y0 = 0usize;
                while y0 < dst_h {
                    let y1 = (y0 + strip_rows).min(dst_h);
                    let start = y0 * dst_w;
                    let end = y1 * dst_w;
                    if !matches!(mode, GpuColormapMode::Nearest)
                        && !is_unit(exact_coord_scale(
                            &u[start..end],
                            &v[start..end],
                            dst_w,
                            y1 - y0,
                        ))
                    {
                        return false;
                    }
                    y0 = y1;
                }
                true
            }
            Self::Grid2D {
                dst_w,
                dst_h,
                grid_u,
                grid_v,
            } => {
                if matches!(mode, GpuColormapMode::Nearest) {
                    return false;
                }
                let mut y0 = 0usize;
                while y0 < *dst_h {
                    let y1 = (y0 + strip_rows).min(*dst_h);
                    let Some(y0_16) = y0.checked_mul(16) else {
                        return false;
                    };
                    let Some(y1_16) = y1.checked_mul(16) else {
                        return false;
                    };
                    if !y0_16.is_multiple_of(*dst_h) || !y1_16.is_multiple_of(*dst_h) {
                        return false;
                    }
                    let cell0 = y0_16 / *dst_h;
                    let cell1 = y1_16 / *dst_h;
                    if cell1 != cell0 + 1 {
                        return false;
                    }
                    let mut sub_u = [0.0f32; 289];
                    let mut sub_v = [0.0f32; 289];
                    let r0 = cell0 * 17;
                    let r1 = (cell0 + 1) * 17;
                    for j in 0..17usize {
                        let ty = (j as f32) / 16.0;
                        let dst_row = j * 17;
                        for i in 0..17usize {
                            let u0 = grid_u[r0 + i];
                            let v0 = grid_v[r0 + i];
                            sub_u[dst_row + i] = u0 + (grid_u[r1 + i] - u0) * ty;
                            sub_v[dst_row + i] = v0 + (grid_v[r1 + i] - v0) * ty;
                        }
                    }
                    if !is_unit(grid_coord_scale(&sub_u, &sub_v, *dst_w, y1 - y0)) {
                        return false;
                    }
                    y0 = y1;
                }
                true
            }
            _ => false,
        }
    }
}

type CoordPlanSlices<'a> = (usize, usize, u32, &'a [u8], &'a [u8]);

/// Maximum post-overview GDAL widened convolution scale supported by the GPU shaders.
///
/// `common_sample.wgsl` (shared by 1-band and multiband samplers) precomputes horizontal weights into
/// `wx_buf: array<f32, 32>`, which accommodates up to 24 taps for Lanczos3 at `scale = 4.0`.
/// Requests with a snapped downsampling scale above this limit must decline GPU dispatch and fall
/// back to the CPU widened sampler instead of silently clamping on the GPU.
pub const MAX_GPU_WIDENED_SCALE: f32 = 4.0;

/// Snap near-integer downsampling scale factors to their exact integer (matching `gdal_kernel_scale`
/// / WGSL shader widening) and clamp upsampling or non-finite scales to `1.0`.
#[inline]
pub(crate) fn snap_widened_scale(s: f32) -> f32 {
    if !s.is_finite() || s <= 1.0 {
        return 1.0;
    }
    let r = s.round();
    if (s - r).abs() < 0.05 { r } else { s }
}

/// Canonical separable coordinate scale estimator (mirrors `cogzilla_kernel::separable_coord_scale`).
#[inline]
pub(crate) fn separable_coord_scale(u: &[f32], v: &[f32]) -> (f32, f32) {
    let span = |c: &[f32]| match (c.first(), c.last()) {
        (Some(a), Some(b)) => (b - a).abs() / (c.len().saturating_sub(1)).max(1) as f32,
        _ => 1.0,
    };
    let usable = |s: f32| if s.is_finite() && s > 1e-4 { s } else { 1.0 };
    (usable(span(u)), usable(span(v)))
}

/// Canonical 17x17 Grid2D coordinate scale estimator (mirrors `cogzilla_kernel::grid_coord_scale`
/// using integer cell-step `(dst / 16).max(1)` so GPU and CPU tiler gate agree).
#[inline]
fn grid_coord_scale(grid_u: &[f32], grid_v: &[f32], dst_w: usize, dst_h: usize) -> (f32, f32) {
    let i00 = 8 * 17 + 8;
    let i10 = i00 + 1;
    let i01 = 9 * 17 + 8;
    let cell_x = (dst_w / 16).max(1) as f32;
    let cell_y = (dst_h / 16).max(1) as f32;
    let sx = (grid_u[i10] - grid_u[i00]).hypot(grid_v[i10] - grid_v[i00]) / cell_x;
    let sy = (grid_u[i01] - grid_u[i00]).hypot(grid_v[i01] - grid_v[i00]) / cell_y;
    let usable = |s: f32| if s.is_finite() && s > 1e-4 { s } else { 1.0 };
    (usable(sx), usable(sy))
}

/// Canonical dense Exact2D coordinate scale estimator (mirrors `cogzilla_kernel::exact_coord_scale`:
/// centre first, then coarse 16-step scan, then full scan for the first finite non-degenerate step).
fn exact_coord_scale(u: &[f32], v: &[f32], w: usize, h: usize) -> (f32, f32) {
    if w <= 1 || h <= 1 || u.len() < w * h || v.len() < w * h {
        return (1.0, 1.0);
    }
    let probe = |py: usize, px: usize| -> Option<(f32, f32)> {
        let i00 = py * w + px;
        let i10 = i00 + 1;
        let i01 = (py + 1) * w + px;
        let sx = (u[i10] - u[i00]).hypot(v[i10] - v[i00]);
        let sy = (u[i01] - u[i00]).hypot(v[i01] - v[i00]);
        if sx.is_finite() && sx > 1e-4 && sy.is_finite() && sy > 1e-4 {
            Some((sx, sy))
        } else {
            None
        }
    };
    if let Some(s) = probe((h / 2).min(h - 2), (w / 2).min(w - 2)) {
        return s;
    }
    let (step_y, step_x) = ((h / 16).max(1), (w / 16).max(1));
    for py in (0..h - 1).step_by(step_y) {
        for px in (0..w - 1).step_by(step_x) {
            if let Some(s) = probe(py, px) {
                return s;
            }
        }
    }
    for py in 0..h - 1 {
        for px in 0..w - 1 {
            if let Some(s) = probe(py, px) {
                return s;
            }
        }
    }
    (1.0, 1.0)
}

impl OwnedCoordPlan {
    /// Post-overview GDAL widened kernel scales `(sx, sy) >= (1.0, 1.0)` for `mode`, or `None`
    /// when either axis exceeds [`MAX_GPU_WIDENED_SCALE`] (declining GPU dispatch so callers fall
    /// back to CPU instead of silently clamping in WGSL).
    /// Returns `Some((1.0, 1.0))` for `Nearest` or upsampling/1:1 (keeping the fixed-tap GPU fast path).
    /// Matches `cogzilla_kernel::{separable,grid,exact}_coord_scale` so GPU shader widening agrees
    /// with the CPU tiler gate (including Exact2D plans with NaN centres and Grid2D integer cell steps).
    pub(crate) fn widened_scale(&self, mode: GpuColormapMode) -> Option<(f32, f32)> {
        if matches!(mode, GpuColormapMode::Nearest) {
            return Some((1.0, 1.0));
        }
        let (sx, sy) = match self {
            Self::Separable1D { u, v } => separable_coord_scale(u, v),
            Self::Grid2D {
                dst_w,
                dst_h,
                grid_u,
                grid_v,
            } => grid_coord_scale(grid_u, grid_v, *dst_w, *dst_h),
            Self::Exact2D { dst_w, dst_h, u, v } => exact_coord_scale(u, v, *dst_w, *dst_h),
            Self::SeparableMasked {
                dst_w,
                dst_h,
                uv_packed,
                ..
            } => {
                if uv_packed.len() >= *dst_w + *dst_h {
                    separable_coord_scale(
                        &uv_packed[..*dst_w],
                        &uv_packed[*dst_w..*dst_w + *dst_h],
                    )
                } else {
                    (1.0, 1.0)
                }
            }
            Self::Grid2DMasked {
                dst_w,
                dst_h,
                uv_packed,
                ..
            } => {
                if uv_packed.len() >= 578 {
                    grid_coord_scale(
                        &uv_packed[..289],
                        &uv_packed[289..578],
                        *dst_w,
                        *dst_h,
                    )
                } else {
                    (1.0, 1.0)
                }
            }
        };
        let (sx, sy) = (snap_widened_scale(sx), snap_widened_scale(sy));
        if sx > MAX_GPU_WIDENED_SCALE || sy > MAX_GPU_WIDENED_SCALE {
            return None;
        }
        Some((sx, sy))
    }

    fn dims(&self) -> (usize, usize) {
        match self {
            Self::Separable1D { u, v } => (u.len(), v.len()),
            Self::Grid2D { dst_w, dst_h, .. }
            | Self::Exact2D { dst_w, dst_h, .. }
            | Self::SeparableMasked { dst_w, dst_h, .. }
            | Self::Grid2DMasked { dst_w, dst_h, .. } => (*dst_w, *dst_h),
        }
    }

    fn dims_mode_slices(&self) -> Result<CoordPlanSlices<'_>, GpuError> {
        match self {
            Self::Separable1D { u, v } => Ok((
                u.len(),
                v.len(),
                0,
                bytemuck::cast_slice(u.as_slice()),
                bytemuck::cast_slice(v.as_slice()),
            )),
            Self::Grid2D {
                dst_w,
                dst_h,
                grid_u,
                grid_v,
            } => Ok((
                *dst_w,
                *dst_h,
                1,
                bytemuck::cast_slice(grid_u.as_slice()),
                bytemuck::cast_slice(grid_v.as_slice()),
            )),
            Self::Exact2D { dst_w, dst_h, u, v } => {
                if u.len() != dst_w * dst_h || v.len() != dst_w * dst_h {
                    return Err(GpuError::InvalidDimensions(
                        "Exact2D u/v len mismatch".into(),
                    ));
                }
                Ok((
                    *dst_w,
                    *dst_h,
                    2,
                    bytemuck::cast_slice(u.as_slice()),
                    bytemuck::cast_slice(v.as_slice()),
                ))
            }
            Self::SeparableMasked {
                dst_w,
                dst_h,
                uv_packed,
                mask_bits,
            } => {
                let need_words = (dst_w * dst_h).div_ceil(32);
                if uv_packed.len() != dst_w + dst_h || mask_bits.len() < need_words {
                    return Err(GpuError::InvalidDimensions(
                        "SeparableMasked uv_packed/mask_bits len mismatch".into(),
                    ));
                }
                Ok((
                    *dst_w,
                    *dst_h,
                    3,
                    bytemuck::cast_slice(uv_packed.as_slice()),
                    bytemuck::cast_slice(&mask_bits[..need_words]),
                ))
            }
            Self::Grid2DMasked {
                dst_w,
                dst_h,
                uv_packed,
                mask_bits,
            } => {
                let need_words = (dst_w * dst_h).div_ceil(32);
                if uv_packed.len() != 578 || mask_bits.len() < need_words {
                    return Err(GpuError::InvalidDimensions(
                        "Grid2DMasked uv_packed/mask_bits len mismatch".into(),
                    ));
                }
                Ok((
                    *dst_w,
                    *dst_h,
                    4,
                    bytemuck::cast_slice(uv_packed.as_slice()),
                    bytemuck::cast_slice(&mask_bits[..need_words]),
                ))
            }
        }
    }
}

/// Output pixel format for a coalesced GPU job.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoalescedOutput {
    Rgba8,
    IndexedU8,
    RawF32,
}

impl From<GpuPixelOutput> for CoalescedOutput {
    fn from(v: GpuPixelOutput) -> Self {
        match v {
            GpuPixelOutput::Rgba8 => Self::Rgba8,
            GpuPixelOutput::IndexedU8 => Self::IndexedU8,
        }
    }
}

/// A heterogeneous GPU render job eligible for command-buffer coalescing.
pub enum CoalescedJob {
    Colormap {
        slab: Arc<GpuSlab>,
        plan: OwnedCoordPlan,
        mode: GpuColormapMode,
        rescale_min: f32,
        rescale_max: f32,
        lut_u32: [u32; 256],
        output: CoalescedOutput,
    },
    Terrain {
        slab: Arc<GpuSlab>,
        plan: OwnedCoordPlan,
        mode: GpuColormapMode,
        alg: DemAlgorithm,
        pixel_size_x_m: f32,
        pixel_size_y_m: f32,
        rescale_min: f32,
        rescale_max: f32,
        lut_u32: [u32; 256],
        formula: Option<GpuColorFormula>,
        output: CoalescedOutput,
    },
    /// VRAM-only 2-pass `ExprVM -> Terrain/DEM` chaining (`expr_eval_slab_f32` into `JobSlot`
    /// scratch -> `terrain.wgsl` without host readback/re-upload).
    TerrainFromExpr {
        slab: Arc<GpuMultiBandSlab>,
        plan: OwnedCoordPlan,
        mode: GpuColormapMode,
        instrs: Vec<GpuInstr>,
        alg: DemAlgorithm,
        pixel_size_x_m: f32,
        pixel_size_y_m: f32,
        rescale_min: f32,
        rescale_max: f32,
        lut_u32: [u32; 256],
        formula: Option<GpuColorFormula>,
        output: CoalescedOutput,
    },
    Expr {
        slab: Arc<GpuMultiBandSlab>,
        plan: OwnedCoordPlan,
        mode: GpuColormapMode,
        instrs: Vec<GpuInstr>,
        rescale_min: f32,
        rescale_max: f32,
        lut_u32: [u32; 256],
        output: CoalescedOutput,
    },
    Rgb {
        slab: Arc<GpuMultiBandSlab>,
        plan: OwnedCoordPlan,
        mode: GpuColormapMode,
        rescale_min: [f32; 3],
        rescale_max: [f32; 3],
        nodata_fill: [f32; 3],
        formula: GpuColorFormula,
        /// Optional Lupton `asinh` stretch `[q, stretch]` (using `rescale_min` as per-channel `minimum`).
        lupton: Option<[f32; 2]>,
        output: CoalescedOutput,
    },
    SarRgb {
        slab: Arc<GpuMultiBandSlab>,
        plan: OwnedCoordPlan,
        mode: GpuColormapMode,
        rescale_min: [f32; 3],
        rescale_max: [f32; 3],
        formula: GpuColorFormula,
    },
    ExprRgb {
        slab: Arc<GpuMultiBandSlab>,
        plan: OwnedCoordPlan,
        mode: GpuColormapMode,
        instrs: Vec<GpuInstr>,
        lens: [u8; 3],
        rescale_min: [f32; 3],
        rescale_max: [f32; 3],
        formula: GpuColorFormula,
    },
    MultiBandF32 {
        slab: Arc<GpuMultiBandSlab>,
        plan: OwnedCoordPlan,
        mode: GpuColormapMode,
    },
    ExprRgbF32 {
        slab: Arc<GpuMultiBandSlab>,
        plan: OwnedCoordPlan,
        mode: GpuColormapMode,
        instrs: Vec<GpuInstr>,
        lens: [u8; 3],
    },
    /// Shared-memory windowed SAR multiplicative speckle filter (`Lee` / `GammaMap`, `window = 3..=15`)
    /// with optional GPU post-processing (`SarRgb` or `ExprVM`) and `ColorFormula`.
    Speckle {
        slab: Arc<GpuMultiBandSlab>,
        plan: OwnedCoordPlan,
        mode: GpuColormapMode,
        alg: SpeckleAlgorithm,
        post: GpuSpecklePost,
        rescale_min: [f32; 3],
        rescale_max: [f32; 3],
        lut_u32: [u32; 256],
        formula: GpuColorFormula,
        output: CoalescedOutput,
    },
    /// Dual-`CoordPlan` mixed-resolution pansharpening (`Brovey`, `Ihs`, `Weighted`) over `3..=4`
    /// MS bands (`ms_slab`) + `1` PAN band (`pan_slab`).
    Pansharpen {
        ms_slab: Arc<GpuMultiBandSlab>,
        ms_plan: Box<OwnedCoordPlan>,
        ms_mode: GpuColormapMode,
        pan_slab: Arc<GpuSlab>,
        pan_plan: Box<OwnedCoordPlan>,
        pan_mode: GpuColormapMode,
        params: PansharpenParams,
        rescale_min: [f32; 3],
        rescale_max: [f32; 3],
        formula: GpuColorFormula,
        output: CoalescedOutput,
    },
}

/// Optional fused post-processing pass chained onto a base [`CoalescedJob`] inside the same
/// `CommandEncoder` (zero intermediate readback or re-upload).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CoalescedPostPass {
    /// Return the base render job's output directly.
    None,
    /// Chains `jpeg_dct.wgsl` directly onto an RGBA8-producing [`CoalescedJob`], returning packed
    /// quantized `i16` MCU coefficients ready for [`crate::jpeg::huffman_encode_coeffs`].
    Jpeg { quality: u8 },
    /// Chains the 3-stage `stats.wgsl` reducer directly onto a `RawF32`-producing [`CoalescedJob`]
    /// (`Colormap`, `Terrain`, `Expr`), returning a packed ~12 KB buffer ready for
    /// [`crate::stats::decode_stats_readback`].
    Stats {
        nodata: Option<f32>,
        num_bins: usize,
        hist_range: Option<(f64, f64)>,
    },
}

/// A coalesced GPU job paired with at most one fused post-processing pass.
///
/// Separating the base render job ([`CoalescedJob`]) from the optional post-pass
/// ([`CoalescedPostPass`]) makes nested `WithJpeg` / `WithStats` wrappers unconstructible at
/// compile time.
#[derive(Debug)]
pub struct CoalescedSubmission {
    pub job: CoalescedJob,
    pub post: CoalescedPostPass,
}

impl From<CoalescedJob> for CoalescedSubmission {
    #[inline]
    fn from(job: CoalescedJob) -> Self {
        Self {
            job,
            post: CoalescedPostPass::None,
        }
    }
}

impl std::fmt::Debug for CoalescedJob {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Colormap { mode, output, .. } => f
                .debug_struct("CoalescedJob::Colormap")
                .field("mode", mode)
                .field("output", output)
                .finish_non_exhaustive(),
            Self::Terrain { mode, alg, output, .. } => f
                .debug_struct("CoalescedJob::Terrain")
                .field("mode", mode)
                .field("alg", alg)
                .field("output", output)
                .finish_non_exhaustive(),
            Self::TerrainFromExpr { mode, alg, output, .. } => f
                .debug_struct("CoalescedJob::TerrainFromExpr")
                .field("mode", mode)
                .field("alg", alg)
                .field("output", output)
                .finish_non_exhaustive(),
            Self::Expr { mode, output, .. } => f
                .debug_struct("CoalescedJob::Expr")
                .field("mode", mode)
                .field("output", output)
                .finish_non_exhaustive(),
            Self::Rgb { mode, output, .. } => f
                .debug_struct("CoalescedJob::Rgb")
                .field("mode", mode)
                .field("output", output)
                .finish_non_exhaustive(),
            Self::SarRgb { mode, .. } => f
                .debug_struct("CoalescedJob::SarRgb")
                .field("mode", mode)
                .finish_non_exhaustive(),
            Self::ExprRgb { mode, .. } => f
                .debug_struct("CoalescedJob::ExprRgb")
                .field("mode", mode)
                .finish_non_exhaustive(),
            Self::MultiBandF32 { mode, .. } => f
                .debug_struct("CoalescedJob::MultiBandF32")
                .field("mode", mode)
                .finish_non_exhaustive(),
            Self::ExprRgbF32 { mode, .. } => f
                .debug_struct("CoalescedJob::ExprRgbF32")
                .field("mode", mode)
                .finish_non_exhaustive(),
            Self::Speckle { mode, alg, output, .. } => f
                .debug_struct("CoalescedJob::Speckle")
                .field("mode", mode)
                .field("alg", alg)
                .field("output", output)
                .finish_non_exhaustive(),
            Self::Pansharpen { params, output, .. } => f
                .debug_struct("CoalescedJob::Pansharpen")
                .field("params", params)
                .field("output", output)
                .finish_non_exhaustive(),
        }
    }
}

impl CoalescedJob {
    /// Wrap this base render job with a fused GPU JPEG DCT + quantization pass.
    #[inline]
    pub fn with_jpeg(self, quality: u8) -> CoalescedSubmission {
        CoalescedSubmission {
            job: self,
            post: CoalescedPostPass::Jpeg { quality },
        }
    }

    /// Wrap this base render job with a fused 3-stage GPU statistics reduction pass.
    #[inline]
    pub fn with_stats(
        self,
        nodata: Option<f32>,
        num_bins: usize,
        hist_range: Option<(f64, f64)>,
    ) -> CoalescedSubmission {
        CoalescedSubmission {
            job: self,
            post: CoalescedPostPass::Stats {
                nodata,
                num_bins,
                hist_range,
            },
        }
    }

    fn output_dims(&self) -> (u64, u64) {
        let (w, h) = match self {
            Self::Colormap { plan, .. }
            | Self::Terrain { plan, .. }
            | Self::TerrainFromExpr { plan, .. }
            | Self::Expr { plan, .. }
            | Self::Rgb { plan, .. }
            | Self::SarRgb { plan, .. }
            | Self::ExprRgb { plan, .. }
            | Self::MultiBandF32 { plan, .. }
            | Self::ExprRgbF32 { plan, .. }
            | Self::Speckle { plan, .. } => plan.dims(),
            Self::Pansharpen { pan_plan, .. } => pan_plan.dims(),
        };
        (w as u64, h as u64)
    }

    /// Conservative upper bound on `(staging_bytes, max_slot_storage_bytes)` required by this job.
    /// Used to guard `wgpu::Device::limits()` before submission and cap per-batch staging size.
    pub(crate) fn estimated_staging_and_slot_bytes(&self) -> (u64, u64) {
        let plan_dims = |plan: &OwnedCoordPlan| -> (u64, u64) {
            let (w, h) = plan.dims();
            (w as u64, h as u64)
        };
        let out_bytes_for = |w: u64, h: u64, out: CoalescedOutput| -> u64 {
            match out {
                CoalescedOutput::IndexedU8 => w.div_ceil(4).saturating_mul(h).saturating_mul(4),
                CoalescedOutput::Rgba8 | CoalescedOutput::RawF32 => {
                    w.saturating_mul(h).saturating_mul(4)
                }
            }
        };
        let terrain_out_bytes = |w: u64, h: u64, alg: DemAlgorithm, out: CoalescedOutput| -> u64 {
            match out {
                CoalescedOutput::RawF32 if alg.output_channels() == 3 => {
                    3u64.saturating_mul(w).saturating_mul(h).saturating_mul(4)
                }
                _ => out_bytes_for(w, h, out),
            }
        };
        match self {
            CoalescedJob::Colormap { plan, output, .. }
            | CoalescedJob::Expr { plan, output, .. } => {
                let (w, h) = plan_dims(plan);
                let b = out_bytes_for(w, h, *output);
                (b, b)
            }
            CoalescedJob::Terrain { plan, alg, output, .. } => {
                let (w, h) = plan_dims(plan);
                let b = terrain_out_bytes(w, h, *alg, *output);
                let aux_b = match *alg {
                    DemAlgorithm::Tpi {
                        radius: r @ 2..=32,
                        radius_m: None,
                        ..
                    } => w.saturating_mul(h + 2 * u64::from(r)).saturating_mul(8),
                    _ => 0,
                };
                (b, b.max(aux_b))
            }
            CoalescedJob::TerrainFromExpr { slab, plan, alg, output, .. } => {
                let (w, h) = plan_dims(plan);
                let out_b = terrain_out_bytes(w, h, *alg, *output);
                let scratch_b = (slab.width as u64).saturating_mul(slab.height as u64).saturating_mul(4);
                let aux_b = match *alg {
                    DemAlgorithm::Tpi {
                        radius: r @ 2..=32,
                        radius_m: None,
                        ..
                    } => w.saturating_mul(h + 2 * u64::from(r)).saturating_mul(8),
                    _ => 0,
                };
                (out_b, out_b.max(scratch_b).max(aux_b))
            }
            CoalescedJob::Rgb { plan, output, .. } => {
                let (w, h) = plan_dims(plan);
                let channels = if *output == CoalescedOutput::RawF32 { 3u64 } else { 1u64 };
                let b = channels.saturating_mul(w).saturating_mul(h).saturating_mul(4);
                (b, b)
            }
            CoalescedJob::SarRgb { plan, .. }
            | CoalescedJob::ExprRgb { plan, .. } => {
                let (w, h) = plan_dims(plan);
                let b = w.saturating_mul(h).saturating_mul(4);
                (b, b)
            }
            CoalescedJob::MultiBandF32 { slab, plan, .. } => {
                let (w, h) = plan_dims(plan);
                let b = (slab.num_bands as u64)
                    .saturating_mul(w)
                    .saturating_mul(h)
                    .saturating_mul(4);
                (b, b)
            }
            CoalescedJob::ExprRgbF32 { plan, .. } => {
                let (w, h) = plan_dims(plan);
                let b = 3u64
                    .saturating_mul(w)
                    .saturating_mul(h)
                    .saturating_mul(4);
                (b, b)
            }
            CoalescedJob::Speckle {
                slab,
                plan,
                post,
                output,
                ..
            } => {
                let (w, h) = plan_dims(plan);
                let nb = slab.num_bands as u64;
                let out_b = match (post, *output) {
                    (GpuSpecklePost::SarRgb, CoalescedOutput::RawF32) => {
                        3u64.saturating_mul(w).saturating_mul(h).saturating_mul(4)
                    }
                    (GpuSpecklePost::None, CoalescedOutput::RawF32) => {
                        nb.saturating_mul(w).saturating_mul(h).saturating_mul(4)
                    }
                    (_, out) => out_bytes_for(w, h, out),
                };
                let scratch_b = nb.saturating_mul(w).saturating_mul(h).saturating_mul(4);
                (out_b, out_b.max(scratch_b))
            }
            CoalescedJob::Pansharpen {
                pan_plan, output, ..
            } => {
                let (w, h) = plan_dims(pan_plan);
                let channels = if *output == CoalescedOutput::RawF32 {
                    3u64
                } else {
                    1u64
                };
                let b = channels.saturating_mul(w).saturating_mul(h).saturating_mul(4);
                (b, b)
            }
        }
    }
}

impl CoalescedSubmission {
    /// Conservative upper bound on `(staging_bytes, max_slot_storage_bytes)` required by this
    /// submission (base render job plus optional fused post-pass).
    pub(crate) fn estimated_staging_and_slot_bytes(&self) -> (u64, u64) {
        let (base_staging, base_slot) = self.job.estimated_staging_and_slot_bytes();
        match self.post {
            CoalescedPostPass::None => (base_staging, base_slot),
            CoalescedPostPass::Jpeg { .. } => {
                let (w, h) = self.job.output_dims();
                let jpeg_bytes = w
                    .div_ceil(16)
                    .saturating_mul(h.div_ceil(16))
                    .saturating_mul(192 * 4);
                (jpeg_bytes, base_slot.max(jpeg_bytes))
            }
            CoalescedPostPass::Stats { .. } => {
                let stats_bytes = (std::mem::size_of::<crate::stats::ResolvedStats>()
                    + 2 * crate::stats::CDF_BINS * 4
                    + (crate::stats::MAX_WG as usize) * 4) as u64;
                (stats_bytes, base_slot.max(stats_bytes))
            }
        }
    }
}

/// Telemetry counters for `GpuCoalescer`.
#[derive(Debug, Clone, Copy, Default)]
pub struct CoalescerStats {
    pub batches_submitted: u64,
    pub jobs_executed: u64,
    pub max_batch_seen: usize,
}

/// Inclusive upper bounds (in jobs) for `cogzilla_gpu_coalescer_batch_size`.
pub const COALESCER_BATCH_SIZE_BOUNDS: [u64; 7] = [1, 2, 4, 8, 16, 32, 64];

/// Inclusive upper bounds (in microseconds) for `cogzilla_gpu_coalescer_queue_wait_seconds`.
pub const COALESCER_QUEUE_WAIT_US_BOUNDS: [u64; 16] = [
    25, 50, 100, 250, 500, 1_000, 2_500, 5_000, 10_000, 25_000, 50_000, 100_000, 250_000,
    500_000, 1_000_000, 5_000_000,
];

/// Inclusive upper bounds (in microseconds) for `cogzilla_gpu_coalescer_readback_seconds`.
pub const COALESCER_READBACK_US_BOUNDS: [u64; 20] = [
    50, 100, 250, 500, 1_000, 2_500, 5_000, 10_000, 25_000, 50_000, 100_000, 250_000, 500_000,
    1_000_000, 2_500_000, 5_000_000, 10_000_000, 30_000_000, 60_000_000, 120_000_000,
];

/// Reason a job submission was rejected at admission in [`GpuCoalescer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum CoalescerRejectionReason {
    Unhealthy = 0,
    AdapterBufferLimit = 1,
    QueueFull = 2,
    WorkerUnavailable = 3,
}

impl CoalescerRejectionReason {
    pub const ALL: [Self; 4] = [
        Self::Unhealthy,
        Self::AdapterBufferLimit,
        Self::QueueFull,
        Self::WorkerUnavailable,
    ];

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unhealthy => "unhealthy",
            Self::AdapterBufferLimit => "adapter_buffer_limit",
            Self::QueueFull => "queue_full",
            Self::WorkerUnavailable => "worker_unavailable",
        }
    }
}

/// Lifecycle transition of a ring frame's staging buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum StagingEvent {
    Allocate = 0,
    Grow = 1,
    Shrink = 2,
    Discard = 3,
    AllocationFailed = 4,
}

impl StagingEvent {
    pub const ALL: [Self; 5] = [
        Self::Allocate,
        Self::Grow,
        Self::Shrink,
        Self::Discard,
        Self::AllocationFailed,
    ];

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Allocate => "allocate",
            Self::Grow => "grow",
            Self::Shrink => "shrink",
            Self::Discard => "discard",
            Self::AllocationFailed => "allocation_failed",
        }
    }
}

/// Classified reason a ring frame's `map_async` readback failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum ReadbackFailureReason {
    Timeout = 0,
    MapError = 1,
    CallbackDropped = 2,
    DeviceLost = 3,
}

impl ReadbackFailureReason {
    pub const ALL: [Self; 4] = [
        Self::Timeout,
        Self::MapError,
        Self::CallbackDropped,
        Self::DeviceLost,
    ];

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Timeout => "timeout",
            Self::MapError => "map_error",
            Self::CallbackDropped => "callback_dropped",
            Self::DeviceLost => "device_lost",
        }
    }
}

/// Lock-free atomic telemetry accumulator shared between `WorkerState` and `GpuCoalescer`.
struct CoalescerTelemetry {
    batch_size: AtomicHistogram<7>,
    queue_wait_us: AtomicHistogram<16>,
    readback_us: AtomicHistogram<20>,
    cancelled_before_submit: AtomicU64,
    rejections: [AtomicU64; 4],
    staging_splits: AtomicU64,
    ring_full_waits: AtomicU64,
    staging_events: [AtomicU64; 5],
    readback_failures: [AtomicU64; 4],
    ring_in_flight: AtomicUsize,
    staging_bytes: AtomicU64,
    staging_peak_bytes: AtomicU64,
}

impl CoalescerTelemetry {
    fn new() -> Self {
        Self {
            batch_size: AtomicHistogram::new(),
            queue_wait_us: AtomicHistogram::new(),
            readback_us: AtomicHistogram::new(),
            cancelled_before_submit: AtomicU64::new(0),
            rejections: std::array::from_fn(|_| AtomicU64::new(0)),
            staging_splits: AtomicU64::new(0),
            ring_full_waits: AtomicU64::new(0),
            staging_events: std::array::from_fn(|_| AtomicU64::new(0)),
            readback_failures: std::array::from_fn(|_| AtomicU64::new(0)),
            ring_in_flight: AtomicUsize::new(0),
            staging_bytes: AtomicU64::new(0),
            staging_peak_bytes: AtomicU64::new(0),
        }
    }

    #[inline]
    fn record_rejection(&self, reason: CoalescerRejectionReason) {
        self.rejections[reason.index()].fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    fn record_staging_event(&self, event: StagingEvent) {
        self.staging_events[event.index()].fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    fn record_readback_failure(&self, reason: ReadbackFailureReason) {
        self.readback_failures[reason.index()].fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    fn update_staging_bytes(&self, old_bytes: u64, new_bytes: u64) {
        let cur = self.staging_bytes.load(Ordering::Relaxed);
        let next = cur.saturating_sub(old_bytes).saturating_add(new_bytes);
        self.staging_bytes.store(next, Ordering::Relaxed);
        self.staging_peak_bytes.fetch_max(next, Ordering::Relaxed);
    }
}

/// Point-in-time snapshot of [`GpuCoalescer`] telemetry for `/metrics`.
#[derive(Debug, Clone, Copy)]
pub struct CoalescerTelemetrySnapshot {
    pub batch_size: HistogramSnapshot<7>,
    pub queue_wait_us: HistogramSnapshot<16>,
    pub readback_us: HistogramSnapshot<20>,
    pub cancelled_before_submit: u64,
    pub rejections: [u64; 4],
    pub staging_splits: u64,
    pub ring_full_waits: u64,
    pub staging_events: [u64; 5],
    pub readback_failures: [u64; 4],
    pub pending_jobs: usize,
    pub pending_limit_jobs: usize,
    pub ring_depth: usize,
    pub ring_in_flight: usize,
    pub staging_bytes: u64,
    pub staging_peak_bytes: u64,
    pub batch_staging_limit_bytes: u64,
    pub window_seconds: f64,
}

type ReplyFn = Box<dyn FnOnce(Result<Vec<u8>, GpuError>) + Send>;

struct PendingRequest {
    job: CoalescedSubmission,
    reply: ReplyFn,
    cancelled: Option<Arc<std::sync::atomic::AtomicBool>>,
    enqueued_at: Instant,
}

/// RAII permit bounding `GpuCoalescer::pending_count` to `max_pending` via an atomic CAS loop so
/// concurrent submitters can never overshoot the queue limit (#1627).
struct PendingPermit {
    counter: Arc<AtomicUsize>,
    released: bool,
}

impl PendingPermit {
    fn try_acquire(counter: &Arc<AtomicUsize>, max_pending: usize) -> Option<Self> {
        let mut cur = counter.load(Ordering::Acquire);
        loop {
            if cur >= max_pending {
                return None;
            }
            match counter.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    return Some(Self {
                        counter: Arc::clone(counter),
                        released: false,
                    });
                }
                Err(actual) => cur = actual,
            }
        }
    }

    fn release(&mut self) {
        if !self.released {
            self.released = true;
            self.counter.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

impl Drop for PendingPermit {
    fn drop(&mut self) {
        self.release();
    }
}

impl PendingRequest {
    #[inline]
    fn is_cancelled(&self) -> bool {
        self.cancelled
            .as_ref()
            .is_some_and(|c| c.load(Ordering::Acquire))
    }
}

struct StatsSlotBuffers {
    params_buf: wgpu::Buffer,
    partials_buf: wgpu::Buffer,
    resolved_buf: wgpu::Buffer,
    hist_buf: wgpu::Buffer,
    var_buf: wgpu::Buffer,
}

impl StatsSlotBuffers {
    fn new(device: &wgpu::Device) -> Result<Self, GpuError> {
        with_error_scopes(device, || {
            let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("cogzilla-coal-stats-params"),
                size: std::mem::size_of::<crate::stats::StatsParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let partials_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("cogzilla-coal-stats-partials"),
                size: (crate::stats::MAX_WG as usize
                    * std::mem::size_of::<crate::stats::PartialStats>()) as u64,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let resolved_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("cogzilla-coal-stats-resolved"),
                size: std::mem::size_of::<crate::stats::ResolvedStats>() as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let hist_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("cogzilla-coal-stats-hist"),
                size: (2 * crate::stats::CDF_BINS * std::mem::size_of::<u32>()) as u64,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let var_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("cogzilla-coal-stats-var"),
                size: (crate::stats::MAX_WG as usize * std::mem::size_of::<f32>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            Self {
                params_buf,
                partials_buf,
                resolved_buf,
                hist_buf,
                var_buf,
            }
        })
    }
}

/// Steady-state VRAM retention caps for per-slot and per-frame coalescer buffers.
/// Small and medium tiles (`<= 512x512`) stay hot with zero buffer churn, while oversized
/// transient crop allocations (e.g. `2048x2048` `16 MiB` output/JPEG/coord buffers) are
/// released once the ring frame drains so every ring slot cannot ratchet to `> 1 GiB` VRAM.
const MAX_RETAINED_SLOT_OUT_WORDS: usize = 512 * 512;
const MAX_RETAINED_SLOT_JPEG_WORDS: usize = 512 * 512;
const MAX_RETAINED_SLOT_COORD_WORDS: usize = 512 * 512;
const MAX_RETAINED_SLOT_AUX_WORDS: usize = 512 * 512;
const MAX_RETAINED_STAGING_WORDS: usize = 16 * 1024 * 1024; // 64 MiB

struct JobSlot {
    cm_params_buf: wgpu::Buffer,
    tr_params_buf: wgpu::Buffer,
    expr_params_buf: wgpu::Buffer,
    speckle_params_buf: wgpu::Buffer,
    instr_buf: wgpu::Buffer,
    lut_buf: wgpu::Buffer,
    dummy_ro_buf: wgpu::Buffer,
    aux_buf: wgpu::Buffer,
    aux_words_cap: usize,
    u_buf: wgpu::Buffer,
    u_cap: usize,
    v_buf: wgpu::Buffer,
    v_cap: usize,
    pan_params_buf: wgpu::Buffer,
    pan_u_buf: wgpu::Buffer,
    pan_u_cap: usize,
    pan_v_buf: wgpu::Buffer,
    pan_v_cap: usize,
    out_buf: wgpu::Buffer,
    out_words_cap: usize,
    scratch_slab_buf: Option<wgpu::Buffer>,
    scratch_slab_words_cap: usize,
    jpeg_params_buf: wgpu::Buffer,
    jpeg_inv_q_buf: wgpu::Buffer,
    jpeg_out_buf: Option<wgpu::Buffer>,
    jpeg_out_cap_words: usize,
    stats_slot: Option<StatsSlotBuffers>,
    shrink_tracker: IdleShrinkTracker,
    used_oversized_this_frame: bool,
}

impl JobSlot {
    fn new(device: &wgpu::Device) -> Result<Self, GpuError> {
        with_error_scopes(device, || {
            let cm_params_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("cogzilla-coal-cm-params"),
                size: std::mem::size_of::<TerrainParams>()
                    .max(std::mem::size_of::<ColormapParams>()) as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let tr_params_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("cogzilla-coal-tr-params"),
                size: std::mem::size_of::<TerrainParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let expr_params_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("cogzilla-coal-expr-params"),
                size: std::mem::size_of::<ExprParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let speckle_params_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("cogzilla-coal-speckle-params"),
                size: std::mem::size_of::<SpeckleParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let instr_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("cogzilla-coal-instrs"),
                size: (256 * std::mem::size_of::<GpuInstr>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let lut_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("cogzilla-coal-lut"),
                // 512 entries: [0..256] colormap LUT, [256..512] optional ColorFormula RGB LUT.
                size: (512 * std::mem::size_of::<u32>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let dummy_ro_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("cogzilla-coal-dummy-ro"),
                size: 16,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let aux_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("cogzilla-coal-aux"),
                size: 16,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let init_coord = 512usize;
            let u_buf = Self::alloc_coord_raw(device, init_coord);
            let v_buf = Self::alloc_coord_raw(device, init_coord);
            let pan_params_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("cogzilla-coal-pan-params"),
                size: std::mem::size_of::<PanParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let pan_u_buf = Self::alloc_coord_raw(device, init_coord);
            let pan_v_buf = Self::alloc_coord_raw(device, init_coord);
            let init_words = 256 * 256;
            let out_buf = Self::alloc_out_raw(device, init_words);
            let jpeg_params_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("cogzilla-coal-jpeg-params"),
                size: std::mem::size_of::<crate::jpeg::JpegParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let jpeg_inv_q_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("cogzilla-coal-jpeg-inv-q"),
                size: (128 * std::mem::size_of::<f32>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            Self {
                cm_params_buf,
                tr_params_buf,
                expr_params_buf,
                speckle_params_buf,
                instr_buf,
                lut_buf,
                dummy_ro_buf,
                aux_buf,
                aux_words_cap: 4,
                u_buf,
                u_cap: init_coord,
                v_buf,
                v_cap: init_coord,
                pan_params_buf,
                pan_u_buf,
                pan_u_cap: init_coord,
                pan_v_buf,
                pan_v_cap: init_coord,
                out_buf,
                out_words_cap: init_words,
                scratch_slab_buf: None,
                scratch_slab_words_cap: 0,
                jpeg_params_buf,
                jpeg_inv_q_buf,
                jpeg_out_buf: None,
                jpeg_out_cap_words: 0,
                stats_slot: None,
                shrink_tracker: IdleShrinkTracker::new(),
                used_oversized_this_frame: false,
            }
        })
    }

    fn alloc_coord_raw(device: &wgpu::Device, elems: usize) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cogzilla-coal-coord"),
            size: (elems.max(1) * std::mem::size_of::<f32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn alloc_coord(device: &wgpu::Device, elems: usize) -> Result<wgpu::Buffer, GpuError> {
        crate::wgpu_util::with_error_scopes(device, || Self::alloc_coord_raw(device, elems))
    }

    fn alloc_out_raw(device: &wgpu::Device, words: usize) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cogzilla-coal-out"),
            size: (words.max(1) * std::mem::size_of::<u32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }

    fn alloc_out(device: &wgpu::Device, words: usize) -> Result<wgpu::Buffer, GpuError> {
        crate::wgpu_util::with_error_scopes(device, || Self::alloc_out_raw(device, words))
    }

    fn ensure_caps(
        &mut self,
        device: &wgpu::Device,
        u_len: usize,
        v_len: usize,
        out_words: usize,
    ) -> Result<(), GpuError> {
        if u_len > MAX_RETAINED_SLOT_COORD_WORDS
            || v_len > MAX_RETAINED_SLOT_COORD_WORDS
            || out_words > MAX_RETAINED_SLOT_OUT_WORDS
        {
            self.used_oversized_this_frame = true;
        }
        let max_words = (device.limits().max_storage_buffer_binding_size / 4) as usize;
        if u_len > self.u_cap {
            let next_cap = u_len.next_power_of_two().min(max_words.max(u_len));
            self.u_buf = Self::alloc_coord(device, next_cap)?;
            self.u_cap = next_cap;
        }
        if v_len > self.v_cap {
            let next_cap = v_len.next_power_of_two().min(max_words.max(v_len));
            self.v_buf = Self::alloc_coord(device, next_cap)?;
            self.v_cap = next_cap;
        }
        if out_words > self.out_words_cap {
            let next_cap = out_words.next_power_of_two().min(max_words.max(out_words));
            self.out_buf = Self::alloc_out(device, next_cap)?;
            self.out_words_cap = next_cap;
        }
        Ok(())
    }

    fn ensure_pan_caps(
        &mut self,
        device: &wgpu::Device,
        pan_u_len: usize,
        pan_v_len: usize,
    ) -> Result<(), GpuError> {
        if pan_u_len > MAX_RETAINED_SLOT_COORD_WORDS || pan_v_len > MAX_RETAINED_SLOT_COORD_WORDS {
            self.used_oversized_this_frame = true;
        }
        let max_words = (device.limits().max_storage_buffer_binding_size / 4) as usize;
        if pan_u_len > self.pan_u_cap {
            let next_cap = pan_u_len.next_power_of_two().min(max_words.max(pan_u_len));
            self.pan_u_buf = Self::alloc_coord(device, next_cap)?;
            self.pan_u_cap = next_cap;
        }
        if pan_v_len > self.pan_v_cap {
            let next_cap = pan_v_len.next_power_of_two().min(max_words.max(pan_v_len));
            self.pan_v_buf = Self::alloc_coord(device, next_cap)?;
            self.pan_v_cap = next_cap;
        }
        Ok(())
    }

    fn ensure_jpeg_caps(
        &mut self,
        device: &wgpu::Device,
        jpeg_words: usize,
    ) -> Result<(), GpuError> {
        if jpeg_words > MAX_RETAINED_SLOT_JPEG_WORDS {
            self.used_oversized_this_frame = true;
        }
        let max_words = (device.limits().max_storage_buffer_binding_size / 4) as usize;
        if jpeg_words > self.jpeg_out_cap_words || self.jpeg_out_buf.is_none() {
            let next_cap = jpeg_words
                .next_power_of_two()
                .min(max_words.max(jpeg_words));
            self.jpeg_out_buf = Some(Self::alloc_out(device, next_cap)?);
            self.jpeg_out_cap_words = next_cap;
        }
        Ok(())
    }

    fn ensure_stats_slot(
        &mut self,
        device: &wgpu::Device,
    ) -> Result<&StatsSlotBuffers, GpuError> {
        if self.stats_slot.is_none() {
            self.stats_slot = Some(StatsSlotBuffers::new(device)?);
        }
        self.stats_slot
            .as_ref()
            .ok_or_else(|| GpuError::DeviceError("stats slot missing".into()))
    }

    fn is_oversized(&self) -> bool {
        self.out_words_cap > MAX_RETAINED_SLOT_OUT_WORDS
            || self.jpeg_out_cap_words > MAX_RETAINED_SLOT_JPEG_WORDS
            || self.u_cap > MAX_RETAINED_SLOT_COORD_WORDS
            || self.v_cap > MAX_RETAINED_SLOT_COORD_WORDS
            || self.pan_u_cap > MAX_RETAINED_SLOT_COORD_WORDS
            || self.pan_v_cap > MAX_RETAINED_SLOT_COORD_WORDS
            || self.scratch_slab_words_cap > MAX_RETAINED_SLOT_OUT_WORDS
            || self.aux_words_cap > MAX_RETAINED_SLOT_AUX_WORDS
    }

    /// Release oversized transient buffers (e.g. `2048x2048` crop outputs and TPI scratch) back to
    /// the GPU allocator after `IDLE_SHRINK_COMPLETIONS` consecutive frames without oversized
    /// demand, while keeping `<= 512x512` tile buffers hot.
    fn maybe_shrink_oversized(&mut self, device: &wgpu::Device) {
        let used_oversized = std::mem::take(&mut self.used_oversized_this_frame);
        let is_oversized = self.is_oversized();
        if !self.shrink_tracker.record_completion(is_oversized, used_oversized) {
            return;
        }
        if self.out_words_cap > MAX_RETAINED_SLOT_OUT_WORDS
            && let Ok(buf) = Self::alloc_out(device, MAX_RETAINED_SLOT_OUT_WORDS)
        {
            self.out_buf = buf;
            self.out_words_cap = MAX_RETAINED_SLOT_OUT_WORDS;
        }
        if self.jpeg_out_cap_words > MAX_RETAINED_SLOT_JPEG_WORDS {
            self.jpeg_out_buf = None;
            self.jpeg_out_cap_words = 0;
        }
        if self.u_cap > MAX_RETAINED_SLOT_COORD_WORDS
            && let Ok(buf) = Self::alloc_coord(device, MAX_RETAINED_SLOT_COORD_WORDS)
        {
            self.u_buf = buf;
            self.u_cap = MAX_RETAINED_SLOT_COORD_WORDS;
        }
        if self.v_cap > MAX_RETAINED_SLOT_COORD_WORDS
            && let Ok(buf) = Self::alloc_coord(device, MAX_RETAINED_SLOT_COORD_WORDS)
        {
            self.v_buf = buf;
            self.v_cap = MAX_RETAINED_SLOT_COORD_WORDS;
        }
        if self.pan_u_cap > MAX_RETAINED_SLOT_COORD_WORDS
            && let Ok(buf) = Self::alloc_coord(device, MAX_RETAINED_SLOT_COORD_WORDS)
        {
            self.pan_u_buf = buf;
            self.pan_u_cap = MAX_RETAINED_SLOT_COORD_WORDS;
        }
        if self.pan_v_cap > MAX_RETAINED_SLOT_COORD_WORDS
            && let Ok(buf) = Self::alloc_coord(device, MAX_RETAINED_SLOT_COORD_WORDS)
        {
            self.pan_v_buf = buf;
            self.pan_v_cap = MAX_RETAINED_SLOT_COORD_WORDS;
        }
        if self.scratch_slab_words_cap > MAX_RETAINED_SLOT_OUT_WORDS {
            self.scratch_slab_buf = None;
            self.scratch_slab_words_cap = 0;
        }
        if self.aux_words_cap > MAX_RETAINED_SLOT_AUX_WORDS
            && let Ok(buf) = create_buffer_checked(
                device,
                &wgpu::BufferDescriptor {
                    label: Some("cogzilla-coal-aux"),
                    size: 16,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                },
            )
        {
            self.aux_buf = buf;
            self.aux_words_cap = 4;
        }
    }

    fn ensure_scratch_slab(
        &mut self,
        device: &wgpu::Device,
        words: usize,
    ) -> Result<(), GpuError> {
        if words > MAX_RETAINED_SLOT_OUT_WORDS {
            self.used_oversized_this_frame = true;
        }
        let max_words = (device.limits().max_storage_buffer_binding_size / 4) as usize;
        if words > self.scratch_slab_words_cap || self.scratch_slab_buf.is_none() {
            let next_cap = words.next_power_of_two().min(max_words.max(words));
            let buf = create_buffer_checked(
                device,
                &wgpu::BufferDescriptor {
                    label: Some("cogzilla-coal-scratch-slab"),
                    size: (next_cap.max(1) * std::mem::size_of::<u32>()) as u64,
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_SRC
                        | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                },
            )?;
            self.scratch_slab_buf = Some(buf);
            self.scratch_slab_words_cap = next_cap;
        }
        Ok(())
    }

    fn ensure_aux_caps(&mut self, device: &wgpu::Device, words: usize) -> Result<(), GpuError> {
        if words > MAX_RETAINED_SLOT_AUX_WORDS {
            self.used_oversized_this_frame = true;
        }
        let max_words = (device.limits().max_storage_buffer_binding_size / 4) as usize;
        if words > self.aux_words_cap {
            let next_cap = words.next_power_of_two().min(max_words.max(words));
            self.aux_buf = create_buffer_checked(
                device,
                &wgpu::BufferDescriptor {
                    label: Some("cogzilla-coal-aux"),
                    size: (next_cap.max(1) * std::mem::size_of::<u32>()) as u64,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                },
            )?;
            self.aux_words_cap = next_cap;
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum PipeKind {
    CmRgba8,
    CmIndexed,
    CmF32,
    TrRgba8,
    TrIndexed,
    TrF32,
    TrRgb,
    TrRgbF32,
    TrShadedRelief,
    TrShadedReliefF32,
    TrHorizonRgba8,
    TrHorizonIndexed,
    TrHorizonF32,
    TrShadedReliefHorizon,
    TpiHoriz,
    TpiVertRgba8,
    TpiVertIndexed,
    TpiVertF32,
    SpeckleRgba8,
    SpeckleIndexed,
    SpeckleF32,
    ExprRgba8,
    ExprIndexed,
    ExprF32,
    ExprSlabF32,
    RgbFormula,
    LuptonRgbF32,
    SarRgbFormula,
    SarRgbF32,
    ExprRgbFormula,
    MbResampleF32,
    ExprRgbF32,
    PansharpenRgba8,
    PansharpenF32,
}

enum PreparedPixels {
    Rgba8 {
        dst_w: usize,
        dst_h: usize,
    },
    IndexedU8 {
        dst_w: usize,
        dst_h: usize,
        words_per_row: usize,
    },
    RawF32 {
        dst_w: usize,
        dst_h: usize,
        planes: usize,
    },
}

impl PreparedPixels {
    #[inline]
    fn from_format(output: CoalescedOutput, dst_w: usize, dst_h: usize, planes: usize) -> Self {
        match output {
            CoalescedOutput::Rgba8 => Self::Rgba8 { dst_w, dst_h },
            CoalescedOutput::IndexedU8 => Self::IndexedU8 {
                dst_w,
                dst_h,
                words_per_row: dst_w.div_ceil(4),
            },
            CoalescedOutput::RawF32 => Self::RawF32 {
                dst_w,
                dst_h,
                planes,
            },
        }
    }

    #[inline]
    fn staging_words(&self) -> usize {
        match *self {
            Self::Rgba8 { dst_w, dst_h } => dst_w * dst_h,
            Self::IndexedU8 {
                dst_h,
                words_per_row,
                ..
            } => words_per_row * dst_h,
            Self::RawF32 {
                dst_w,
                dst_h,
                planes,
            } => dst_w * dst_h * planes,
        }
    }
}

enum PreparedOutput {
    Pixels(PreparedPixels),
    JpegCoeffs {
        mcu_w: u32,
        mcu_h: u32,
        bind_group: wgpu::BindGroup,
    },
    Stats {
        num_wg: u32,
        bind_group: wgpu::BindGroup,
    },
}

impl PreparedOutput {
    const STATS_RESOLVED_WORDS: usize =
        std::mem::size_of::<crate::stats::ResolvedStats>() / std::mem::size_of::<u32>();
    const STATS_HIST_WORDS: usize = 2 * crate::stats::CDF_BINS;

    #[inline]
    fn staging_words(&self) -> usize {
        match self {
            Self::Pixels(pixels) => pixels.staging_words(),
            Self::JpegCoeffs { mcu_w, mcu_h, .. } => (*mcu_w as usize) * (*mcu_h as usize) * 192,
            Self::Stats { num_wg, .. } => {
                Self::STATS_RESOLVED_WORDS + Self::STATS_HIST_WORDS + (*num_wg as usize)
            }
        }
    }

    #[inline]
    fn staging_bytes(&self) -> usize {
        self.staging_words() * std::mem::size_of::<u32>()
    }

    fn extract_bytes(&self, mapped_slice: &[u8]) -> Vec<u8> {
        match self {
            Self::Pixels(PreparedPixels::IndexedU8 {
                dst_w,
                dst_h,
                words_per_row,
            }) => crate::wgpu_util::unpack_indexed_u8(
                mapped_slice,
                *dst_w,
                *dst_h,
                *words_per_row,
            ),
            Self::Pixels(PreparedPixels::Rgba8 { .. } | PreparedPixels::RawF32 { .. })
            | Self::JpegCoeffs { .. }
            | Self::Stats { .. } => mapped_slice.to_vec(),
        }
    }
}

struct PreparedDispatch {
    slot_idx: usize,
    output: PreparedOutput,
    pre_passes: Vec<(u32, u32, u32, PipeKind, wgpu::BindGroup)>,
    wg_x: u32,
    wg_y: u32,
    wg_z: u32,
    pipe_kind: PipeKind,
    bind_group: wgpu::BindGroup,
    pan_bind_group: Option<wgpu::BindGroup>,
}

impl PreparedDispatch {
    fn into_job(self, staging_byte_off: u64, reply: ReplyFn) -> PreparedJob {
        PreparedJob {
            slot_idx: self.slot_idx,
            staging_byte_off,
            output: self.output,
            pre_passes: self.pre_passes,
            wg_x: self.wg_x,
            wg_y: self.wg_y,
            wg_z: self.wg_z,
            pipe_kind: self.pipe_kind,
            bind_group: self.bind_group,
            pan_bind_group: self.pan_bind_group,
            reply,
        }
    }
}

struct PreparedJob {
    slot_idx: usize,
    staging_byte_off: u64,
    output: PreparedOutput,
    pre_passes: Vec<(u32, u32, u32, PipeKind, wgpu::BindGroup)>,
    wg_x: u32,
    wg_y: u32,
    wg_z: u32,
    pipe_kind: PipeKind,
    bind_group: wgpu::BindGroup,
    pan_bind_group: Option<wgpu::BindGroup>,
    reply: ReplyFn,
}

enum CoalescerMsg {
    Job(Box<PendingRequest>),
    FrameDone,
    Shutdown,
}

struct InFlightBatch {
    prepared: Vec<PreparedJob>,
    total_bytes: u64,
    map_rx: mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
    ready: Arc<AtomicBool>,
    poller_guard: Arc<crate::wgpu_util::PendingMapGuard>,
    map_started_at: Instant,
    deadline: Instant,
}

struct Staging {
    buf: wgpu::Buffer,
    words_cap: usize,
}

impl Staging {
    #[inline]
    fn bytes(&self) -> u64 {
        (self.words_cap * std::mem::size_of::<u32>()) as u64
    }
}

enum FrameState {
    Free(Option<Staging>),
    Mapping {
        staging: Staging,
        batch: InFlightBatch,
    },
}

struct RingFrame {
    slots: Vec<JobSlot>,
    staging_shrink: IdleShrinkTracker,
    state: FrameState,
    freed_seq: u64,
}

impl RingFrame {
    fn new(device: &wgpu::Device, telemetry: &CoalescerTelemetry, freed_seq: u64) -> Self {
        let init_cap = 512 * 512 * 4;
        let staging = match WorkerState::alloc_staging(device, init_cap) {
            Ok(buf) => {
                let s = Staging {
                    buf,
                    words_cap: init_cap,
                };
                telemetry.record_staging_event(StagingEvent::Allocate);
                telemetry.update_staging_bytes(0, s.bytes());
                Some(s)
            }
            Err(_) => {
                telemetry.record_staging_event(StagingEvent::AllocationFailed);
                None
            }
        };
        Self {
            slots: Vec::new(),
            staging_shrink: IdleShrinkTracker::new(),
            state: FrameState::Free(staging),
            freed_seq,
        }
    }
}

/// Immutable GPU handles, bind-group layouts, and compute pipelines shared across ring frames.
struct WorkerGpu {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    health: Arc<GpuHealth>,
    poller: Arc<crate::wgpu_util::GpuCompletionPoller>,
    readback_timeout: Duration,
    bgl: wgpu::BindGroupLayout,
    tr_bgl: wgpu::BindGroupLayout,
    expr_bgl: wgpu::BindGroupLayout,
    pan_bgl: wgpu::BindGroupLayout,
    cm_rgba8: wgpu::ComputePipeline,
    cm_indexed: wgpu::ComputePipeline,
    cm_f32: wgpu::ComputePipeline,
    tr_rgba8: wgpu::ComputePipeline,
    tr_indexed: wgpu::ComputePipeline,
    tr_f32: wgpu::ComputePipeline,
    tr_rgb: wgpu::ComputePipeline,
    tr_rgb_f32: wgpu::ComputePipeline,
    tr_shaded_relief: wgpu::ComputePipeline,
    tr_shaded_relief_f32: wgpu::ComputePipeline,
    tr_horizon_rgba8: wgpu::ComputePipeline,
    tr_horizon_indexed: wgpu::ComputePipeline,
    tr_horizon_f32: wgpu::ComputePipeline,
    tr_shaded_relief_horizon: wgpu::ComputePipeline,
    tpi_horiz: wgpu::ComputePipeline,
    tpi_vert_rgba8: wgpu::ComputePipeline,
    tpi_vert_indexed: wgpu::ComputePipeline,
    tpi_vert_f32: wgpu::ComputePipeline,
    speckle_rgba8: wgpu::ComputePipeline,
    speckle_indexed: wgpu::ComputePipeline,
    speckle_f32: wgpu::ComputePipeline,
    expr_rgba8: wgpu::ComputePipeline,
    expr_indexed: wgpu::ComputePipeline,
    expr_f32: wgpu::ComputePipeline,
    expr_slab_f32: wgpu::ComputePipeline,
    rgb_formula: wgpu::ComputePipeline,
    lupton_rgb_f32: wgpu::ComputePipeline,
    sar_rgb_formula: wgpu::ComputePipeline,
    sar_rgb_f32: wgpu::ComputePipeline,
    expr_rgb_formula: wgpu::ComputePipeline,
    mb_resample_f32: wgpu::ComputePipeline,
    expr_rgb_f32: wgpu::ComputePipeline,
    pansharpen_rgba8: wgpu::ComputePipeline,
    pansharpen_f32: wgpu::ComputePipeline,
    jpeg_pipeline: Arc<JpegDctPipeline>,
    stats_pipeline: Arc<StatsPipeline>,
}

struct WorkerState {
    gpu: WorkerGpu,
    frames: Vec<RingFrame>,
    next_free_seq: u64,
    wake_tx: Option<mpsc::Sender<CoalescerMsg>>,
    telemetry: Arc<CoalescerTelemetry>,
}

enum TerrainSource {
    Direct(Arc<GpuSlab>),
    FromExpr {
        slab: Arc<GpuMultiBandSlab>,
        instrs: Vec<GpuInstr>,
    },
}

struct PrepareColormapArgs {
    slab: Arc<GpuSlab>,
    plan: OwnedCoordPlan,
    mode: GpuColormapMode,
    rescale_min: f32,
    rescale_max: f32,
    lut_u32: [u32; 256],
    output: CoalescedOutput,
}

struct PrepareTerrainArgs {
    terrain_src: TerrainSource,
    plan: OwnedCoordPlan,
    mode: GpuColormapMode,
    alg: DemAlgorithm,
    pixel_size_x_m: f32,
    pixel_size_y_m: f32,
    rescale_min: f32,
    rescale_max: f32,
    lut_u32: [u32; 256],
    formula: Option<GpuColorFormula>,
    output: CoalescedOutput,
}

struct PrepareExprArgs {
    slab: Arc<GpuMultiBandSlab>,
    plan: OwnedCoordPlan,
    mode: GpuColormapMode,
    instrs: Vec<GpuInstr>,
    rescale_min: f32,
    rescale_max: f32,
    lut_u32: [u32; 256],
    output: CoalescedOutput,
}

struct PrepareRgbArgs {
    is_sar: bool,
    slab: Arc<GpuMultiBandSlab>,
    plan: OwnedCoordPlan,
    mode: GpuColormapMode,
    rescale_min: [f32; 3],
    rescale_max: [f32; 3],
    nodata_fill: [f32; 3],
    formula: GpuColorFormula,
    lupton: Option<[f32; 2]>,
    output: CoalescedOutput,
}

struct PrepareExprRgbArgs {
    slab: Arc<GpuMultiBandSlab>,
    plan: OwnedCoordPlan,
    mode: GpuColormapMode,
    instrs: Vec<GpuInstr>,
    lens: [u8; 3],
    rescale_min: [f32; 3],
    rescale_max: [f32; 3],
    formula: GpuColorFormula,
}

struct PrepareExprRgbF32Args {
    slab: Arc<GpuMultiBandSlab>,
    plan: OwnedCoordPlan,
    mode: GpuColormapMode,
    instrs: Vec<GpuInstr>,
    lens: [u8; 3],
}

struct PrepareSpeckleArgs {
    slab: Arc<GpuMultiBandSlab>,
    plan: OwnedCoordPlan,
    mode: GpuColormapMode,
    alg: SpeckleAlgorithm,
    post: GpuSpecklePost,
    rescale_min: [f32; 3],
    rescale_max: [f32; 3],
    lut_u32: [u32; 256],
    formula: GpuColorFormula,
    output: CoalescedOutput,
}

struct PreparePansharpenArgs<'a> {
    ms_slab: Arc<GpuMultiBandSlab>,
    ms_plan: &'a OwnedCoordPlan,
    ms_mode: GpuColormapMode,
    pan_slab: Arc<GpuSlab>,
    pan_plan: &'a OwnedCoordPlan,
    pan_mode: GpuColormapMode,
    params: PansharpenParams,
    rescale_min: [f32; 3],
    rescale_max: [f32; 3],
    formula: GpuColorFormula,
    output: CoalescedOutput,
}

struct TerrainAlgUniforms {
    sun_e: f32,
    sun_n: f32,
    sun_u: f32,
    z_factor: f32,
    pad1: f32,
    pad2: f32,
    pad3: f32,
    horizon_radius: u32,
    horizon_dirs: u32,
    penumbra_deg: f32,
    ambient_svf: f32,
}

impl TerrainAlgUniforms {
    fn from_algorithm(alg: DemAlgorithm) -> Self {
        let mut u = Self {
            sun_e: 0.0,
            sun_n: 0.0,
            sun_u: 1.0,
            z_factor: 1.0,
            pad1: 0.0,
            pad2: 0.0,
            pad3: 0.0,
            horizon_radius: 0,
            horizon_dirs: 0,
            penumbra_deg: 0.0,
            ambient_svf: 0.0,
        };
        match alg {
            DemAlgorithm::Hillshade {
                azimuth_deg,
                altitude_deg,
                z_factor,
            } => {
                let az = azimuth_deg.to_radians();
                let alt = altitude_deg.to_radians();
                u.sun_e = alt.cos() * az.sin();
                u.sun_n = alt.cos() * az.cos();
                u.sun_u = alt.sin();
                u.z_factor = z_factor;
            }
            DemAlgorithm::MultidirectionalHillshade {
                altitude_deg,
                z_factor,
            } => {
                let alt = altitude_deg.to_radians();
                u.sun_e = alt.cos();
                u.sun_u = alt.sin();
                u.z_factor = z_factor;
            }
            DemAlgorithm::ShadedRelief {
                azimuth_deg,
                altitude_deg,
                z_factor,
                blend_intensity,
                multidirectional,
                cast_shadows,
                ambient_svf,
                shadow_radius,
                penumbra_deg,
            } => {
                let alt = altitude_deg.to_radians();
                if multidirectional {
                    u.sun_e = alt.cos();
                } else {
                    let az = azimuth_deg.to_radians();
                    u.sun_e = alt.cos() * az.sin();
                    u.sun_n = alt.cos() * az.cos();
                }
                u.sun_u = alt.sin();
                u.z_factor = z_factor;
                u.pad1 = blend_intensity.clamp(0.0, 1.0);
                u.pad2 = if multidirectional { 1.0 } else { 0.0 };
                u.pad3 = azimuth_deg.to_radians();
                u.horizon_radius = u32::from(shadow_radius.clamp(8, 64));
                u.horizon_dirs = 8u32 | if cast_shadows { 0x100u32 } else { 0u32 };
                u.penumbra_deg = penumbra_deg.max(0.0);
                u.ambient_svf = ambient_svf.clamp(0.0, 1.0);
            }
            DemAlgorithm::Slope { z_factor } => {
                u.z_factor = z_factor;
            }
            DemAlgorithm::Curvature { z_factor, .. } => {
                u.z_factor = z_factor;
            }
            DemAlgorithm::Tri { .. } | DemAlgorithm::Roughness { .. } => {}
            DemAlgorithm::Tpi { radius, .. } => {
                u.pad2 = radius as f32;
            }
            DemAlgorithm::Contours {
                increment,
                thickness,
                ..
            } => {
                u.pad1 = increment;
                u.pad2 = thickness as f32;
            }
            DemAlgorithm::Svf {
                radius,
                directions,
                z_factor,
            } => {
                u.z_factor = z_factor;
                u.horizon_radius = u32::from(radius.clamp(8, 64));
                u.horizon_dirs = u32::from(directions.clamp(1, 32));
            }
            DemAlgorithm::Openness {
                radius,
                directions,
                z_factor,
                ..
            } => {
                u.z_factor = z_factor;
                u.horizon_radius = u32::from(radius.clamp(8, 64));
                u.horizon_dirs = u32::from(directions.clamp(1, 32));
            }
            DemAlgorithm::Shadows {
                azimuth_deg,
                altitude_deg,
                radius,
                z_factor,
                penumbra_deg,
            } => {
                u.z_factor = z_factor;
                u.pad2 = altitude_deg;
                u.pad3 = azimuth_deg.to_radians();
                u.horizon_radius = u32::from(radius.clamp(8, 64));
                u.horizon_dirs = 1;
                u.penumbra_deg = penumbra_deg.max(0.0);
            }
            DemAlgorithm::Terrarium { nodata_height } | DemAlgorithm::TerrainRgb { nodata_height } => {
                // What a sample with no elevation is written as: the height in `pad1`, and in
                // `pad2` whether it counts as data (`nodata_height` asked for) or stays masked.
                let asked = nodata_height.filter(|h| h.is_finite());
                u.pad1 = asked.unwrap_or(0.0);
                u.pad2 = if asked.is_some() { 1.0 } else { 0.0 };
            }
            DemAlgorithm::Aspect => {}
        }
        u
    }
}

impl WorkerGpu {
    fn new(
        ctx: &GpuContext,
        jpeg_pipeline: Arc<JpegDctPipeline>,
        stats_pipeline: Arc<StatsPipeline>,
    ) -> Self {
        let device = Arc::clone(&ctx.device);
        let queue = Arc::clone(&ctx.queue);
        let health = ctx.health_handle();
        let poller = ctx.poller();
        let readback_timeout = poller.timeout();

        let cm_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cogzilla-coal-cm-wgsl"),
            source: wgpu::ShaderSource::Wgsl(crate::shaders::COLORMAP_WGSL.into()),
        });
        let tr_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cogzilla-coal-tr-wgsl"),
            source: wgpu::ShaderSource::Wgsl(crate::shaders::TERRAIN_WGSL.into()),
        });
        let speckle_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cogzilla-coal-speckle-wgsl"),
            source: wgpu::ShaderSource::Wgsl(crate::shaders::SPECKLE_WGSL.into()),
        });
        let expr_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cogzilla-coal-expr-wgsl"),
            source: wgpu::ShaderSource::Wgsl(crate::shaders::EXPR_WGSL.into()),
        });

        // 6-binding layout shared by colormap.wgsl and speckle.wgsl:
        // 0: uniform params, 1: slab, 2: u_coords, 3: v_coords, 4: lut, 5: dst_words
        use crate::wgpu_util::{
            bgl_storage_ro, bgl_storage_rw, bgl_uniform, create_compute_pipeline,
        };
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cogzilla-coal-bgl"),
            entries: &[
                bgl_uniform(0),
                bgl_storage_ro(1),
                bgl_storage_ro(2),
                bgl_storage_ro(3),
                bgl_storage_ro(4),
                bgl_storage_rw(5),
            ],
        });

        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cogzilla-coal-pl"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });

        // 7-binding layout for terrain.wgsl (adds binding 6: aux_words for TPI(r=2..32)):
        let tr_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cogzilla-coal-tr-bgl"),
            entries: &[
                bgl_uniform(0),
                bgl_storage_ro(1),
                bgl_storage_ro(2),
                bgl_storage_ro(3),
                bgl_storage_ro(4),
                bgl_storage_rw(5),
                bgl_storage_ro(6),
            ],
        });
        let tr_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cogzilla-coal-tr-pl"),
            bind_group_layouts: &[&tr_bgl],
            push_constant_ranges: &[],
        });

        let mk_pipe = |label: &str,
                       layout: &wgpu::PipelineLayout,
                       module: &wgpu::ShaderModule,
                       entry: &str| {
            create_compute_pipeline(&device, label, layout, module, entry)
        };

        let cm_rgba8 = mk_pipe("coal-cm-rgba8", &pl, &cm_shader, "fused_colormap_rgba8");
        let cm_indexed = mk_pipe("coal-cm-idx", &pl, &cm_shader, "fused_colormap_indexed_u8");
        let cm_f32 = mk_pipe("coal-cm-f32", &pl, &cm_shader, "resample_f32");
        let speckle_rgba8 = mk_pipe("coal-speckle-rgba8", &pl, &speckle_shader, "speckle_eval_rgba8");
        let speckle_indexed = mk_pipe("coal-speckle-idx", &pl, &speckle_shader, "speckle_eval_indexed_u8");
        let speckle_f32 = mk_pipe("coal-speckle-f32", &pl, &speckle_shader, "speckle_eval_f32");

        let tr_rgba8 = mk_pipe("coal-tr-rgba8", &tr_pl, &tr_shader, "dem_horn_rgba8");
        let tr_indexed = mk_pipe("coal-tr-idx", &tr_pl, &tr_shader, "dem_horn_indexed_u8");
        let tr_f32 = mk_pipe("coal-tr-f32", &tr_pl, &tr_shader, "dem_horn_f32");
        let tr_rgb = mk_pipe("coal-tr-rgb", &tr_pl, &tr_shader, "dem_terrain_rgb");
        let tr_rgb_f32 = mk_pipe("coal-tr-rgb-f32", &tr_pl, &tr_shader, "dem_terrain_rgb_f32");
        let tr_shaded_relief = mk_pipe("coal-tr-shaded-relief", &tr_pl, &tr_shader, "dem_shaded_relief_rgba8");
        let tr_shaded_relief_f32 = mk_pipe("coal-tr-shaded-relief-f32", &tr_pl, &tr_shader, "dem_shaded_relief_f32");
        let tr_horizon_rgba8 = mk_pipe("coal-tr-horizon-rgba8", &tr_pl, &tr_shader, "dem_horizon_rgba8");
        let tr_horizon_indexed = mk_pipe("coal-tr-horizon-idx", &tr_pl, &tr_shader, "dem_horizon_indexed_u8");
        let tr_horizon_f32 = mk_pipe("coal-tr-horizon-f32", &tr_pl, &tr_shader, "dem_horizon_f32");
        let tr_shaded_relief_horizon = mk_pipe(
            "coal-tr-shaded-relief-horizon",
            &tr_pl,
            &tr_shader,
            "dem_shaded_relief_horizon_rgba8",
        );
        let tpi_horiz = mk_pipe("coal-tpi-horiz", &tr_pl, &tr_shader, "tpi_horiz_pass");
        let tpi_vert_rgba8 = mk_pipe("coal-tpi-vert-rgba8", &tr_pl, &tr_shader, "tpi_vert_rgba8");
        let tpi_vert_indexed = mk_pipe("coal-tpi-vert-idx", &tr_pl, &tr_shader, "tpi_vert_indexed_u8");
        let tpi_vert_f32 = mk_pipe("coal-tpi-vert-f32", &tr_pl, &tr_shader, "tpi_vert_f32");

        // 7-binding layout for expr.wgsl:
        // 0: uniform ExprParams, 1: multi-band slab, 2: u, 3: v, 4: instrs, 5: lut, 6: dst_words
        let expr_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cogzilla-coal-expr-bgl"),
            entries: &[
                bgl_uniform(0),
                bgl_storage_ro(1),
                bgl_storage_ro(2),
                bgl_storage_ro(3),
                bgl_storage_ro(4),
                bgl_storage_ro(5),
                bgl_storage_rw(6),
            ],
        });
        let expr_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cogzilla-coal-expr-pl"),
            bind_group_layouts: &[&expr_bgl],
            push_constant_ranges: &[],
        });
        let mk_expr_pipe = |label: &str, entry: &str| mk_pipe(label, &expr_pl, &expr_shader, entry);
        let expr_rgba8 = mk_expr_pipe("coal-expr-rgba8", "expr_eval_rgba8");
        let expr_indexed = mk_expr_pipe("coal-expr-idx", "expr_eval_indexed_u8");
        let expr_f32 = mk_expr_pipe("coal-expr-f32", "expr_eval_f32");
        let expr_slab_f32 = mk_expr_pipe("coal-expr-slab-f32", "expr_eval_slab_f32");
        let rgb_formula = mk_expr_pipe("coal-rgb-formula", "rgb_color_formula_rgba8");
        let lupton_rgb_f32 = mk_expr_pipe("coal-lupton-rgb-f32", "lupton_rgb_f32");
        let sar_rgb_formula = mk_expr_pipe("coal-sar-rgb-formula", "sar_rgb_color_formula_rgba8");
        let sar_rgb_f32 = mk_expr_pipe("coal-sar-rgb-f32", "sar_rgb_f32");
        let expr_rgb_formula = mk_expr_pipe("coal-expr-rgb-formula", "expr_rgb_color_formula_rgba8");
        let mb_resample_f32 = mk_expr_pipe("coal-mb-f32", "multiband_resample_f32");
        let expr_rgb_f32 = mk_expr_pipe("coal-expr-rgb-f32", "expr_rgb_f32");

        // 4-binding @group(1) layout for dual-CoordPlan pansharpening:
        // 0: uniform PanParams, 1: pan_slab, 2: pan_u_coords, 3: pan_v_coords
        let pan_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cogzilla-coal-pan-bgl"),
            entries: &[
                bgl_uniform(0),
                bgl_storage_ro(1),
                bgl_storage_ro(2),
                bgl_storage_ro(3),
            ],
        });
        let pansharpen_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cogzilla-coal-pansharpen-pl"),
            bind_group_layouts: &[&expr_bgl, &pan_bgl],
            push_constant_ranges: &[],
        });
        let pansharpen_rgba8 = mk_pipe("coal-pansharpen-rgba8", &pansharpen_pl, &expr_shader, "pansharpen_rgba8");
        let pansharpen_f32 = mk_pipe("coal-pansharpen-f32", &pansharpen_pl, &expr_shader, "pansharpen_f32");

        Self {
            device,
            queue,
            health,
            poller,
            readback_timeout,
            bgl,
            tr_bgl,
            expr_bgl,
            pan_bgl,
            cm_rgba8,
            cm_indexed,
            cm_f32,
            tr_rgba8,
            tr_indexed,
            tr_f32,
            tr_rgb,
            tr_rgb_f32,
            tr_shaded_relief,
            tr_shaded_relief_f32,
            tr_horizon_rgba8,
            tr_horizon_indexed,
            tr_horizon_f32,
            tr_shaded_relief_horizon,
            tpi_horiz,
            tpi_vert_rgba8,
            tpi_vert_indexed,
            tpi_vert_f32,
            speckle_rgba8,
            speckle_indexed,
            speckle_f32,
            expr_rgba8,
            expr_indexed,
            expr_f32,
            expr_slab_f32,
            rgb_formula,
            lupton_rgb_f32,
            sar_rgb_formula,
            sar_rgb_f32,
            expr_rgb_formula,
            mb_resample_f32,
            expr_rgb_f32,
            pansharpen_rgba8,
            pansharpen_f32,
            jpeg_pipeline,
            stats_pipeline,
        }
    }

    #[inline]
    fn validate_plan(plan: &OwnedCoordPlan) -> Result<CoordPlanSlices<'_>, GpuError> {
        let (dst_w, dst_h, coord_mode, u_slice, v_slice) = plan.dims_mode_slices()?;
        if dst_w == 0 || dst_h == 0 {
            return Err(GpuError::InvalidDimensions("zero dst dims".into()));
        }
        Ok((dst_w, dst_h, coord_mode, u_slice, v_slice))
    }

    #[inline]
    fn upload_coords(&self, slot: &JobSlot, u_slice: &[u8], v_slice: &[u8]) {
        self.queue.write_buffer(&slot.u_buf, 0, u_slice);
        self.queue.write_buffer(&slot.v_buf, 0, v_slice);
    }

    #[inline]
    fn upload_color_formula(
        &self,
        lut_buf: &wgpu::Buffer,
        lut_byte_offset: u64,
        formula: &GpuColorFormula,
    ) -> (u32, f32) {
        let mut flags = 0u32;
        if let Some(ref lut) = formula.rgb_lut {
            flags |= 1;
            self.queue
                .write_buffer(lut_buf, lut_byte_offset, bytemuck::cast_slice(lut));
        }
        let saturation = if let Some(s) = formula.saturation {
            flags |= 2;
            s
        } else {
            1.0
        };
        (flags, saturation)
    }

    #[inline]
    fn bind_group_6(
        &self,
        label: &str,
        params: &wgpu::Buffer,
        slab: &wgpu::Buffer,
        slot: &JobSlot,
        out: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        crate::wgpu_util::create_bind_group_buffers(
            &self.device,
            label,
            &self.bgl,
            [params, slab, &slot.u_buf, &slot.v_buf, &slot.lut_buf, out],
        )
    }

    #[inline]
    fn bind_group_terrain(
        &self,
        label: &str,
        slab: &wgpu::Buffer,
        slot: &JobSlot,
        out: &wgpu::Buffer,
        aux: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        crate::wgpu_util::create_bind_group_buffers(
            &self.device,
            label,
            &self.tr_bgl,
            [
                &slot.tr_params_buf,
                slab,
                &slot.u_buf,
                &slot.v_buf,
                &slot.lut_buf,
                out,
                aux,
            ],
        )
    }

    #[inline]
    fn bind_group_expr(
        &self,
        label: &str,
        slab: &wgpu::Buffer,
        slot: &JobSlot,
        out: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        crate::wgpu_util::create_bind_group_buffers(
            &self.device,
            label,
            &self.expr_bgl,
            [
                &slot.expr_params_buf,
                slab,
                &slot.u_buf,
                &slot.v_buf,
                &slot.instr_buf,
                &slot.lut_buf,
                out,
            ],
        )
    }

    #[inline]
    fn pipeline_for(&self, kind: PipeKind) -> &wgpu::ComputePipeline {
        match kind {
            PipeKind::CmRgba8 => &self.cm_rgba8,
            PipeKind::CmIndexed => &self.cm_indexed,
            PipeKind::CmF32 => &self.cm_f32,
            PipeKind::TrRgba8 => &self.tr_rgba8,
            PipeKind::TrIndexed => &self.tr_indexed,
            PipeKind::TrF32 => &self.tr_f32,
            PipeKind::TrRgb => &self.tr_rgb,
            PipeKind::TrRgbF32 => &self.tr_rgb_f32,
            PipeKind::TrShadedRelief => &self.tr_shaded_relief,
            PipeKind::TrShadedReliefF32 => &self.tr_shaded_relief_f32,
            PipeKind::TrHorizonRgba8 => &self.tr_horizon_rgba8,
            PipeKind::TrHorizonIndexed => &self.tr_horizon_indexed,
            PipeKind::TrHorizonF32 => &self.tr_horizon_f32,
            PipeKind::TrShadedReliefHorizon => &self.tr_shaded_relief_horizon,
            PipeKind::TpiHoriz => &self.tpi_horiz,
            PipeKind::TpiVertRgba8 => &self.tpi_vert_rgba8,
            PipeKind::TpiVertIndexed => &self.tpi_vert_indexed,
            PipeKind::TpiVertF32 => &self.tpi_vert_f32,
            PipeKind::SpeckleRgba8 => &self.speckle_rgba8,
            PipeKind::SpeckleIndexed => &self.speckle_indexed,
            PipeKind::SpeckleF32 => &self.speckle_f32,
            PipeKind::ExprRgba8 => &self.expr_rgba8,
            PipeKind::ExprIndexed => &self.expr_indexed,
            PipeKind::ExprF32 => &self.expr_f32,
            PipeKind::ExprSlabF32 => &self.expr_slab_f32,
            PipeKind::RgbFormula => &self.rgb_formula,
            PipeKind::LuptonRgbF32 => &self.lupton_rgb_f32,
            PipeKind::SarRgbFormula => &self.sar_rgb_formula,
            PipeKind::SarRgbF32 => &self.sar_rgb_f32,
            PipeKind::ExprRgbFormula => &self.expr_rgb_formula,
            PipeKind::MbResampleF32 => &self.mb_resample_f32,
            PipeKind::ExprRgbF32 => &self.expr_rgb_f32,
            PipeKind::PansharpenRgba8 => &self.pansharpen_rgba8,
            PipeKind::PansharpenF32 => &self.pansharpen_f32,
        }
    }

    fn prepare_job(
        &self,
        slot_idx: usize,
        slot: &mut JobSlot,
        job: CoalescedJob,
    ) -> Result<PreparedDispatch, GpuError> {
        match job {
            CoalescedJob::Colormap {
                slab,
                plan,
                mode,
                rescale_min,
                rescale_max,
                lut_u32,
                output,
            } => self.prepare_colormap(
                slot_idx,
                slot,
                PrepareColormapArgs {
                    slab,
                    plan,
                    mode,
                    rescale_min,
                    rescale_max,
                    lut_u32,
                    output,
                },
            ),
            CoalescedJob::Terrain {
                slab,
                plan,
                mode,
                alg,
                pixel_size_x_m,
                pixel_size_y_m,
                rescale_min,
                rescale_max,
                lut_u32,
                formula,
                output,
            } => self.prepare_terrain(
                slot_idx,
                slot,
                PrepareTerrainArgs {
                    terrain_src: TerrainSource::Direct(slab),
                    plan,
                    mode,
                    alg,
                    pixel_size_x_m,
                    pixel_size_y_m,
                    rescale_min,
                    rescale_max,
                    lut_u32,
                    formula,
                    output,
                },
            ),
            CoalescedJob::TerrainFromExpr {
                slab,
                plan,
                mode,
                instrs,
                alg,
                pixel_size_x_m,
                pixel_size_y_m,
                rescale_min,
                rescale_max,
                lut_u32,
                formula,
                output,
            } => self.prepare_terrain(
                slot_idx,
                slot,
                PrepareTerrainArgs {
                    terrain_src: TerrainSource::FromExpr { slab, instrs },
                    plan,
                    mode,
                    alg,
                    pixel_size_x_m,
                    pixel_size_y_m,
                    rescale_min,
                    rescale_max,
                    lut_u32,
                    formula,
                    output,
                },
            ),
            CoalescedJob::Expr {
                slab,
                plan,
                mode,
                instrs,
                rescale_min,
                rescale_max,
                lut_u32,
                output,
            } => self.prepare_expr(
                slot_idx,
                slot,
                PrepareExprArgs {
                    slab,
                    plan,
                    mode,
                    instrs,
                    rescale_min,
                    rescale_max,
                    lut_u32,
                    output,
                },
            ),
            CoalescedJob::Rgb {
                slab,
                plan,
                mode,
                rescale_min,
                rescale_max,
                nodata_fill,
                formula,
                lupton,
                output,
            } => self.prepare_rgb(
                slot_idx,
                slot,
                PrepareRgbArgs {
                    is_sar: false,
                    slab,
                    plan,
                    mode,
                    rescale_min,
                    rescale_max,
                    nodata_fill,
                    formula,
                    lupton,
                    output,
                },
            ),
            CoalescedJob::SarRgb {
                slab,
                plan,
                mode,
                rescale_min,
                rescale_max,
                formula,
            } => self.prepare_rgb(
                slot_idx,
                slot,
                PrepareRgbArgs {
                    is_sar: true,
                    slab,
                    plan,
                    mode,
                    rescale_min,
                    rescale_max,
                    nodata_fill: [0.0; 3],
                    formula,
                    lupton: None,
                    output: CoalescedOutput::Rgba8,
                },
            ),
            CoalescedJob::ExprRgb {
                slab,
                plan,
                mode,
                instrs,
                lens,
                rescale_min,
                rescale_max,
                formula,
            } => self.prepare_expr_rgb(
                slot_idx,
                slot,
                PrepareExprRgbArgs {
                    slab,
                    plan,
                    mode,
                    instrs,
                    lens,
                    rescale_min,
                    rescale_max,
                    formula,
                },
            ),
            CoalescedJob::MultiBandF32 { slab, plan, mode } => {
                self.prepare_multi_band_f32(slot_idx, slot, slab, plan, mode)
            }
            CoalescedJob::ExprRgbF32 {
                slab,
                plan,
                mode,
                instrs,
                lens,
            } => self.prepare_expr_rgb_f32(
                slot_idx,
                slot,
                PrepareExprRgbF32Args {
                    slab,
                    plan,
                    mode,
                    instrs,
                    lens,
                },
            ),
            CoalescedJob::Speckle {
                slab,
                plan,
                mode,
                alg,
                post,
                rescale_min,
                rescale_max,
                lut_u32,
                formula,
                output,
            } => self.prepare_speckle(
                slot_idx,
                slot,
                PrepareSpeckleArgs {
                    slab,
                    plan,
                    mode,
                    alg,
                    post,
                    rescale_min,
                    rescale_max,
                    lut_u32,
                    formula,
                    output,
                },
            ),
            CoalescedJob::Pansharpen {
                ms_slab,
                ms_plan,
                ms_mode,
                pan_slab,
                pan_plan,
                pan_mode,
                params,
                rescale_min,
                rescale_max,
                formula,
                output,
            } => self.prepare_pansharpen(
                slot_idx,
                slot,
                PreparePansharpenArgs {
                    ms_slab,
                    ms_plan: &ms_plan,
                    ms_mode,
                    pan_slab,
                    pan_plan: &pan_plan,
                    pan_mode,
                    params,
                    rescale_min,
                    rescale_max,
                    formula,
                    output,
                },
            ),
        }
    }

    #[inline]
    fn checked_widened_scale(
        plan: &OwnedCoordPlan,
        mode: GpuColormapMode,
    ) -> Result<(f32, f32), GpuError> {
        plan.widened_scale(mode).ok_or_else(|| {
            GpuError::Unsupported(format!(
                "widened downsampling scale exceeds GPU shader limit ({MAX_GPU_WIDENED_SCALE}x)"
            ))
        })
    }

    fn prepare_colormap(
        &self,
        slot_idx: usize,
        slot: &mut JobSlot,
        args: PrepareColormapArgs,
    ) -> Result<PreparedDispatch, GpuError> {
        let PrepareColormapArgs {
            slab,
            plan,
            mode,
            rescale_min,
            rescale_max,
            lut_u32,
            output,
        } = args;
        let (dst_w, dst_h, coord_mode, u_slice, v_slice) = Self::validate_plan(&plan)?;
        let (scale_x, scale_y) = Self::checked_widened_scale(&plan, mode)?;
        let pixels = PreparedPixels::from_format(output, dst_w, dst_h, 1);
        slot.ensure_caps(
            &self.device,
            u_slice.len() / 4,
            v_slice.len() / 4,
            pixels.staging_words(),
        )?;

        let inv_range_255 = 255.0 / crate::wgpu_util::safe_range(rescale_min, rescale_max);
        let params = ColormapParams {
            src_w: slab.width,
            src_h: slab.height,
            src_stride: slab.stride,
            dst_w: dst_w as u32,
            dst_h: dst_h as u32,
            mode: mode.as_u32(),
            rescale_min,
            inv_range_255,
            _pad0: 0,
            coord_mode,
            scale_x,
            scale_y,
        };
        self.queue
            .write_buffer(&slot.cm_params_buf, 0, bytemuck::bytes_of(&params));
        self.upload_coords(slot, u_slice, v_slice);
        if output == CoalescedOutput::Rgba8 {
            self.queue
                .write_buffer(&slot.lut_buf, 0, bytemuck::cast_slice(&lut_u32));
        }

        let bind_group = self.bind_group_6(
            "cogzilla-coal-cm-bg",
            &slot.cm_params_buf,
            &slab.buffer,
            slot,
            &slot.out_buf,
        );
        let (pipe_kind, wg_x) = match pixels {
            PreparedPixels::Rgba8 { .. } => (PipeKind::CmRgba8, (dst_w as u32).div_ceil(16)),
            PreparedPixels::IndexedU8 { words_per_row, .. } => {
                (PipeKind::CmIndexed, (words_per_row as u32).div_ceil(16))
            }
            PreparedPixels::RawF32 { .. } => (PipeKind::CmF32, (dst_w as u32).div_ceil(16)),
        };
        Ok(PreparedDispatch {
            slot_idx,
            output: PreparedOutput::Pixels(pixels),
            pre_passes: Vec::new(),
            wg_x,
            wg_y: (dst_h as u32).div_ceil(16),
            wg_z: 1,
            pipe_kind,
            bind_group,
            pan_bind_group: None,
        })
    }

    fn prepare_terrain(
        &self,
        slot_idx: usize,
        slot: &mut JobSlot,
        args: PrepareTerrainArgs,
    ) -> Result<PreparedDispatch, GpuError> {
        let PrepareTerrainArgs {
            terrain_src,
            plan,
            mode,
            alg,
            pixel_size_x_m,
            pixel_size_y_m,
            rescale_min,
            rescale_max,
            lut_u32,
            formula,
            output,
        } = args;
        let (dst_w, dst_h, coord_mode, u_slice, v_slice) = Self::validate_plan(&plan)?;
        let alg_mode = alg.gpu_mode().ok_or_else(|| {
            GpuError::Unsupported("unsupported GPU DEM algorithm".into())
        })?;
        let (src_w, src_h, src_stride, valid_expr) = match &terrain_src {
            TerrainSource::Direct(s) => (s.width, s.height, s.stride, true),
            TerrainSource::FromExpr { slab, instrs } => (
                slab.width,
                slab.height,
                slab.width,
                slab.num_bands > 0
                    && slab.num_bands <= 8
                    && !instrs.is_empty()
                    && instrs.len() <= 256,
            ),
        };
        if !valid_expr {
            return Err(GpuError::InvalidDimensions(
                "terrain_from_expr requires 1..=8 bands and 1..=256 instrs".into(),
            ));
        }

        let is_pointwise = alg.is_pointwise_terrain();
        let is_shaded_relief = matches!(alg, DemAlgorithm::ShadedRelief { .. });
        let is_horizon = alg.is_horizon();
        let is_shaded_horizon = alg.uses_horizon_lighting();
        if (is_pointwise || is_shaded_relief)
            && !matches!(output, CoalescedOutput::Rgba8 | CoalescedOutput::RawF32)
        {
            return Err(GpuError::Unsupported(
                "colorized terrain encoding requires Rgba8 or RawF32".into(),
            ));
        }
        if is_shaded_horizon && output != CoalescedOutput::Rgba8 {
            return Err(GpuError::Unsupported(
                "horizon-lit shaded relief requires Rgba8 output".into(),
            ));
        }

        let out_channels = if output == CoalescedOutput::RawF32 && alg.output_channels() == 3 {
            3
        } else {
            1
        };
        let tpi_window_r = match alg {
            DemAlgorithm::Tpi {
                radius: r @ 2..=32,
                radius_m: None,
                ..
            } => Some(r as usize),
            _ => None,
        };
        let pixels = PreparedPixels::from_format(output, dst_w, dst_h, out_channels);
        slot.ensure_caps(
            &self.device,
            u_slice.len() / 4,
            v_slice.len() / 4,
            pixels.staging_words(),
        )?;
        if let Some(r) = tpi_window_r {
            let aux_words = dst_w * (dst_h + 2 * r) * 2;
            slot.ensure_aux_caps(&self.device, aux_words)?;
        }

        let mut pre_passes = Vec::new();
        let slab_buf_ref: &wgpu::Buffer = match &terrain_src {
            TerrainSource::Direct(s) => &s.buffer,
            TerrainSource::FromExpr { slab, instrs } => {
                let scratch_words = (slab.width as usize) * (slab.height as usize);
                slot.ensure_scratch_slab(&self.device, scratch_words)?;
                let ep = ExprParams {
                    src_w: slab.width,
                    src_h: slab.height,
                    src_stride: slab.stride,
                    band_stride: slab.band_stride,
                    dst_w: slab.width,
                    dst_h: slab.height,
                    num_bands: slab.num_bands,
                    num_instrs: instrs.len() as u32,
                    resample_mode: 0,
                    formula_flags: 0,
                    coord_mode: 0,
                    _pad1: 0,
                    rescale_min: 0.0,
                    inv_range_255: 1.0,
                    inv_range_254: 1.0,
                    saturation: 1.0,
                    rgb_min: [0.0; 4],
                    rgb_inv_255: [1.0; 4],
                    rgb_nodata_fill: [0.0; 4],
                    scale_x: 1.0,
                    scale_y: 1.0,
                    _pad2: 0,
                    _pad3: 0,
                };
                self.queue
                    .write_buffer(&slot.expr_params_buf, 0, bytemuck::bytes_of(&ep));
                self.queue
                    .write_buffer(&slot.instr_buf, 0, bytemuck::cast_slice(instrs));
                let scratch_buf = slot.scratch_slab_buf.as_ref().ok_or_else(|| {
                    GpuError::BufferMap("scratch slab buffer not allocated".into())
                })?;
                let expr_bg = self.bind_group_expr(
                    "cogzilla-coal-expr-slab-bg",
                    &slab.buffer,
                    slot,
                    scratch_buf,
                );
                pre_passes.push((
                    slab.width.div_ceil(16),
                    slab.height.div_ceil(16),
                    1,
                    PipeKind::ExprSlabF32,
                    expr_bg,
                ));
                scratch_buf
            }
        };

        let (eff_min, eff_max) = match alg {
            DemAlgorithm::Contours { minz, maxz, .. } => (minz, maxz),
            _ => (rescale_min, rescale_max),
        };
        let (inv_range_255, inv_range_254) = crate::wgpu_util::safe_inv_ranges(eff_min, eff_max);

        let (formula_flags, saturation) = if output == CoalescedOutput::Rgba8
            && let Some(ref cf) = formula
        {
            self.upload_color_formula(&slot.lut_buf, (256 * std::mem::size_of::<u32>()) as u64, cf)
        } else {
            (0, 1.0)
        };

        let tpi_inv_norm = match alg {
            DemAlgorithm::Tpi {
                radius,
                normalize: true,
                ..
            } => 1.0 / ((radius as f32) * (0.5 * (pixel_size_x_m + pixel_size_y_m)).max(1e-9)),
            _ => 1.0,
        };
        let u = TerrainAlgUniforms::from_algorithm(alg);
        let params = TerrainParams {
            src_w,
            src_h,
            src_stride,
            dst_w: dst_w as u32,
            dst_h: dst_h as u32,
            resample_mode: mode.as_u32(),
            alg_mode,
            coord_mode,
            inv_dx: 1.0 / pixel_size_x_m.max(1e-9),
            inv_dy: 1.0 / pixel_size_y_m.max(1e-9),
            z_factor: u.z_factor,
            sun_e: u.sun_e,
            sun_n: u.sun_n,
            sun_u: u.sun_u,
            rescale_min: eff_min,
            inv_range_255,
            inv_range_254,
            _pad1: u.pad1,
            _pad2: u.pad2,
            _pad3: if tpi_window_r.is_some() { tpi_inv_norm } else { u.pad3 },
            horizon_radius: u.horizon_radius,
            horizon_dirs: u.horizon_dirs,
            penumbra_deg: u.penumbra_deg,
            ambient_svf: u.ambient_svf,
            formula_flags,
            saturation,
            alg_submode: alg.gpu_submode(),
            _pad5: 0,
        };
        self.queue
            .write_buffer(&slot.tr_params_buf, 0, bytemuck::bytes_of(&params));
        self.upload_coords(slot, u_slice, v_slice);
        if is_shaded_relief
            || alg.is_contours()
            || (!is_pointwise && output == CoalescedOutput::Rgba8)
        {
            self.queue
                .write_buffer(&slot.lut_buf, 0, bytemuck::cast_slice(&lut_u32));
        }

        if let Some(r) = tpi_window_r {
            let horiz_bg = self.bind_group_terrain(
                "cogzilla-coal-tpi-horiz-bg",
                slab_buf_ref,
                slot,
                &slot.aux_buf,
                &slot.dummy_ro_buf,
            );
            pre_passes.push((
                (dst_w as u32).div_ceil(256),
                (dst_h + 2 * r) as u32,
                1,
                PipeKind::TpiHoriz,
                horiz_bg,
            ));
        }

        let aux_ref = if tpi_window_r.is_some() {
            &slot.aux_buf
        } else {
            &slot.dummy_ro_buf
        };
        let bind_group = self.bind_group_terrain(
            "cogzilla-coal-tr-bg",
            slab_buf_ref,
            slot,
            &slot.out_buf,
            aux_ref,
        );

        let pipe_kind = if is_pointwise {
            match output {
                CoalescedOutput::RawF32 => PipeKind::TrRgbF32,
                CoalescedOutput::Rgba8 => PipeKind::TrRgb,
                CoalescedOutput::IndexedU8 => {
                    return Err(GpuError::Unsupported(
                        "colorized terrain encoding does not support IndexedU8".into(),
                    ));
                }
            }
        } else if is_shaded_horizon {
            match output {
                CoalescedOutput::Rgba8 => PipeKind::TrShadedReliefHorizon,
                CoalescedOutput::RawF32 | CoalescedOutput::IndexedU8 => {
                    return Err(GpuError::Unsupported(
                        "horizon-lit shaded relief requires Rgba8 output".into(),
                    ));
                }
            }
        } else if is_shaded_relief {
            match output {
                CoalescedOutput::RawF32 => PipeKind::TrShadedReliefF32,
                CoalescedOutput::Rgba8 => PipeKind::TrShadedRelief,
                CoalescedOutput::IndexedU8 => {
                    return Err(GpuError::Unsupported(
                        "shaded relief does not support IndexedU8".into(),
                    ));
                }
            }
        } else if is_horizon {
            match output {
                CoalescedOutput::Rgba8 => PipeKind::TrHorizonRgba8,
                CoalescedOutput::IndexedU8 => PipeKind::TrHorizonIndexed,
                CoalescedOutput::RawF32 => PipeKind::TrHorizonF32,
            }
        } else if tpi_window_r.is_some() {
            match output {
                CoalescedOutput::Rgba8 => PipeKind::TpiVertRgba8,
                CoalescedOutput::IndexedU8 => PipeKind::TpiVertIndexed,
                CoalescedOutput::RawF32 => PipeKind::TpiVertF32,
            }
        } else {
            match output {
                CoalescedOutput::Rgba8 => PipeKind::TrRgba8,
                CoalescedOutput::IndexedU8 => PipeKind::TrIndexed,
                CoalescedOutput::RawF32 => PipeKind::TrF32,
            }
        };

        Ok(PreparedDispatch {
            slot_idx,
            output: PreparedOutput::Pixels(pixels),
            pre_passes,
            wg_x: (dst_w as u32).div_ceil(16),
            wg_y: (dst_h as u32).div_ceil(16),
            wg_z: 1,
            pipe_kind,
            bind_group,
            pan_bind_group: None,
        })
    }

    fn prepare_expr(
        &self,
        slot_idx: usize,
        slot: &mut JobSlot,
        args: PrepareExprArgs,
    ) -> Result<PreparedDispatch, GpuError> {
        let PrepareExprArgs {
            slab,
            plan,
            mode,
            instrs,
            rescale_min,
            rescale_max,
            lut_u32,
            output,
        } = args;
        let (dst_w, dst_h, coord_mode, u_slice, v_slice) = Self::validate_plan(&plan)?;
        if instrs.is_empty() || instrs.len() > 256 {
            return Err(GpuError::InvalidDimensions(
                "expr job requires non-zero dims and 1..=256 instrs".into(),
            ));
        }
        let (scale_x, scale_y) = Self::checked_widened_scale(&plan, mode)?;
        let pixels = PreparedPixels::from_format(output, dst_w, dst_h, 1);
        slot.ensure_caps(
            &self.device,
            u_slice.len() / 4,
            v_slice.len() / 4,
            pixels.staging_words(),
        )?;

        let (inv_range_255, inv_range_254) =
            crate::wgpu_util::safe_inv_ranges(rescale_min, rescale_max);
        let params = ExprParams {
            src_w: slab.width,
            src_h: slab.height,
            src_stride: slab.stride,
            band_stride: slab.band_stride,
            dst_w: dst_w as u32,
            dst_h: dst_h as u32,
            num_bands: slab.num_bands,
            num_instrs: instrs.len() as u32,
            resample_mode: mode.as_u32(),
            formula_flags: 0,
            coord_mode,
            _pad1: 0,
            rescale_min,
            inv_range_255,
            inv_range_254,
            saturation: 1.0,
            rgb_min: [0.0; 4],
            rgb_inv_255: [1.0; 4],
            rgb_nodata_fill: [0.0; 4],
            scale_x,
            scale_y,
            _pad2: 0,
            _pad3: 0,
        };
        self.queue
            .write_buffer(&slot.expr_params_buf, 0, bytemuck::bytes_of(&params));
        self.queue
            .write_buffer(&slot.instr_buf, 0, bytemuck::cast_slice(&instrs));
        if !matches!(output, CoalescedOutput::RawF32) {
            self.queue
                .write_buffer(&slot.lut_buf, 0, bytemuck::cast_slice(&lut_u32));
        }
        self.upload_coords(slot, u_slice, v_slice);

        let bind_group = self.bind_group_expr("coal-expr-bg", &slab.buffer, slot, &slot.out_buf);
        let (wg_x, pipe_kind) = match pixels {
            PreparedPixels::Rgba8 { .. } => ((dst_w as u32).div_ceil(16), PipeKind::ExprRgba8),
            PreparedPixels::IndexedU8 { words_per_row, .. } => {
                ((words_per_row as u32).div_ceil(16), PipeKind::ExprIndexed)
            }
            PreparedPixels::RawF32 { .. } => ((dst_w as u32).div_ceil(16), PipeKind::ExprF32),
        };
        Ok(PreparedDispatch {
            slot_idx,
            output: PreparedOutput::Pixels(pixels),
            pre_passes: Vec::new(),
            wg_x,
            wg_y: (dst_h as u32).div_ceil(16),
            wg_z: 1,
            pipe_kind,
            bind_group,
            pan_bind_group: None,
        })
    }

    fn prepare_rgb(
        &self,
        slot_idx: usize,
        slot: &mut JobSlot,
        args: PrepareRgbArgs,
    ) -> Result<PreparedDispatch, GpuError> {
        let PrepareRgbArgs {
            is_sar,
            slab,
            plan,
            mode,
            rescale_min,
            rescale_max,
            nodata_fill,
            formula,
            lupton,
            output,
        } = args;
        let (dst_w, dst_h, coord_mode, u_slice, v_slice) = Self::validate_plan(&plan)?;
        let min_bands = if is_sar { 2 } else { 3 };
        if slab.num_bands < min_bands {
            return Err(GpuError::InvalidDimensions(
                "rgb/sar job requires sufficient bands and non-zero dims".into(),
            ));
        }
        if output == CoalescedOutput::IndexedU8
            || (output == CoalescedOutput::RawF32 && (is_sar || lupton.is_none()))
        {
            return Err(GpuError::Unsupported(
                "Rgb RawF32 requires lupton params; IndexedU8 unsupported".into(),
            ));
        }
        let (scale_x, scale_y) = Self::checked_widened_scale(&plan, mode)?;
        let pixels = if output == CoalescedOutput::RawF32 {
            PreparedPixels::RawF32 {
                dst_w,
                dst_h,
                planes: 3,
            }
        } else {
            PreparedPixels::Rgba8 { dst_w, dst_h }
        };
        slot.ensure_caps(
            &self.device,
            u_slice.len() / 4,
            v_slice.len() / 4,
            pixels.staging_words(),
        )?;

        let (mut flags, saturation) = self.upload_color_formula(&slot.lut_buf, 0, &formula);
        let rgb_inv_255 = if let Some([q, stretch]) = lupton {
            flags |= 4;
            [q, stretch, 0.0, 0.0]
        } else {
            crate::wgpu_util::rgb_inv_255(rescale_min, rescale_max)
        };
        let params = ExprParams {
            src_w: slab.width,
            src_h: slab.height,
            src_stride: slab.stride,
            band_stride: slab.band_stride,
            dst_w: dst_w as u32,
            dst_h: dst_h as u32,
            num_bands: min_bands,
            num_instrs: 0,
            resample_mode: mode.as_u32(),
            formula_flags: flags,
            coord_mode,
            _pad1: 0,
            rescale_min: 0.0,
            inv_range_255: 1.0,
            inv_range_254: 1.0,
            saturation,
            rgb_min: [rescale_min[0], rescale_min[1], rescale_min[2], 0.0],
            rgb_inv_255,
            rgb_nodata_fill: [nodata_fill[0], nodata_fill[1], nodata_fill[2], 0.0],
            scale_x,
            scale_y,
            _pad2: 0,
            _pad3: 0,
        };
        self.queue
            .write_buffer(&slot.expr_params_buf, 0, bytemuck::bytes_of(&params));
        self.upload_coords(slot, u_slice, v_slice);

        let bind_group = self.bind_group_expr(
            if is_sar { "coal-sar-rgb-bg" } else { "coal-rgb-bg" },
            &slab.buffer,
            slot,
            &slot.out_buf,
        );
        let pipe_kind = if is_sar {
            PipeKind::SarRgbFormula
        } else if output == CoalescedOutput::RawF32 {
            PipeKind::LuptonRgbF32
        } else {
            PipeKind::RgbFormula
        };
        Ok(PreparedDispatch {
            slot_idx,
            output: PreparedOutput::Pixels(pixels),
            pre_passes: Vec::new(),
            wg_x: (dst_w as u32).div_ceil(16),
            wg_y: (dst_h as u32).div_ceil(16),
            wg_z: 1,
            pipe_kind,
            bind_group,
            pan_bind_group: None,
        })
    }

    fn prepare_expr_rgb(
        &self,
        slot_idx: usize,
        slot: &mut JobSlot,
        args: PrepareExprRgbArgs,
    ) -> Result<PreparedDispatch, GpuError> {
        let PrepareExprRgbArgs {
            slab,
            plan,
            mode,
            instrs,
            lens,
            rescale_min,
            rescale_max,
            formula,
        } = args;
        let (dst_w, dst_h, coord_mode, u_slice, v_slice) = Self::validate_plan(&plan)?;
        let total_len = lens[0] as usize + lens[1] as usize + lens[2] as usize;
        if total_len == 0 || total_len > 256 || total_len != instrs.len() {
            return Err(GpuError::InvalidDimensions(
                "expr_rgb job requires non-zero dims and valid 1..=256 packed instrs".into(),
            ));
        }
        let (scale_x, scale_y) = Self::checked_widened_scale(&plan, mode)?;
        let pixels = PreparedPixels::Rgba8 { dst_w, dst_h };
        slot.ensure_caps(
            &self.device,
            u_slice.len() / 4,
            v_slice.len() / 4,
            pixels.staging_words(),
        )?;

        let (flags, saturation) = self.upload_color_formula(&slot.lut_buf, 0, &formula);
        let packed_lens = (lens[0] as u32) | ((lens[1] as u32) << 8) | ((lens[2] as u32) << 16);
        let params = ExprParams {
            src_w: slab.width,
            src_h: slab.height,
            src_stride: slab.stride,
            band_stride: slab.band_stride,
            dst_w: dst_w as u32,
            dst_h: dst_h as u32,
            num_bands: slab.num_bands,
            num_instrs: packed_lens,
            resample_mode: mode.as_u32(),
            formula_flags: flags,
            coord_mode,
            _pad1: 0,
            rescale_min: 0.0,
            inv_range_255: 1.0,
            inv_range_254: 1.0,
            saturation,
            rgb_min: [rescale_min[0], rescale_min[1], rescale_min[2], 0.0],
            rgb_inv_255: crate::wgpu_util::rgb_inv_255(rescale_min, rescale_max),
            rgb_nodata_fill: [0.0; 4],
            scale_x,
            scale_y,
            _pad2: 0,
            _pad3: 0,
        };
        self.queue
            .write_buffer(&slot.expr_params_buf, 0, bytemuck::bytes_of(&params));
        self.queue
            .write_buffer(&slot.instr_buf, 0, bytemuck::cast_slice(&instrs));
        self.upload_coords(slot, u_slice, v_slice);

        let bind_group =
            self.bind_group_expr("coal-expr-rgb-bg", &slab.buffer, slot, &slot.out_buf);
        Ok(PreparedDispatch {
            slot_idx,
            output: PreparedOutput::Pixels(pixels),
            pre_passes: Vec::new(),
            wg_x: (dst_w as u32).div_ceil(16),
            wg_y: (dst_h as u32).div_ceil(16),
            wg_z: 1,
            pipe_kind: PipeKind::ExprRgbFormula,
            bind_group,
            pan_bind_group: None,
        })
    }

    fn prepare_multi_band_f32(
        &self,
        slot_idx: usize,
        slot: &mut JobSlot,
        slab: Arc<GpuMultiBandSlab>,
        plan: OwnedCoordPlan,
        mode: GpuColormapMode,
    ) -> Result<PreparedDispatch, GpuError> {
        let (dst_w, dst_h, coord_mode, u_slice, v_slice) = Self::validate_plan(&plan)?;
        if slab.num_bands == 0 || slab.num_bands > 8 {
            return Err(GpuError::InvalidDimensions(
                "multiband_f32 job requires non-zero dims and 1..=8 bands".into(),
            ));
        }
        let (scale_x, scale_y) = Self::checked_widened_scale(&plan, mode)?;
        let pixels = PreparedPixels::RawF32 {
            dst_w,
            dst_h,
            planes: slab.num_bands as usize,
        };
        slot.ensure_caps(
            &self.device,
            u_slice.len() / 4,
            v_slice.len() / 4,
            pixels.staging_words(),
        )?;

        let params = ExprParams {
            src_w: slab.width,
            src_h: slab.height,
            src_stride: slab.stride,
            band_stride: slab.band_stride,
            dst_w: dst_w as u32,
            dst_h: dst_h as u32,
            num_bands: slab.num_bands,
            num_instrs: 0,
            resample_mode: mode.as_u32(),
            formula_flags: 0,
            coord_mode,
            _pad1: 0,
            rescale_min: 0.0,
            inv_range_255: 1.0,
            inv_range_254: 1.0,
            saturation: 1.0,
            rgb_min: [0.0; 4],
            rgb_inv_255: [1.0; 4],
            rgb_nodata_fill: [0.0; 4],
            scale_x,
            scale_y,
            _pad2: 0,
            _pad3: 0,
        };
        self.queue
            .write_buffer(&slot.expr_params_buf, 0, bytemuck::bytes_of(&params));
        self.upload_coords(slot, u_slice, v_slice);

        let bind_group =
            self.bind_group_expr("coal-mb-f32-bg", &slab.buffer, slot, &slot.out_buf);
        Ok(PreparedDispatch {
            slot_idx,
            output: PreparedOutput::Pixels(pixels),
            pre_passes: Vec::new(),
            wg_x: (dst_w as u32).div_ceil(16),
            wg_y: (dst_h as u32).div_ceil(16),
            wg_z: slab.num_bands,
            pipe_kind: PipeKind::MbResampleF32,
            bind_group,
            pan_bind_group: None,
        })
    }

    fn prepare_expr_rgb_f32(
        &self,
        slot_idx: usize,
        slot: &mut JobSlot,
        args: PrepareExprRgbF32Args,
    ) -> Result<PreparedDispatch, GpuError> {
        let PrepareExprRgbF32Args {
            slab,
            plan,
            mode,
            instrs,
            lens,
        } = args;
        let (dst_w, dst_h, coord_mode, u_slice, v_slice) = Self::validate_plan(&plan)?;
        let total_len = lens[0] as usize + lens[1] as usize + lens[2] as usize;
        if total_len == 0 || total_len > 256 || total_len != instrs.len() {
            return Err(GpuError::InvalidDimensions(
                "expr_rgb_f32 job requires non-zero dims and valid 1..=256 packed instrs".into(),
            ));
        }
        let (scale_x, scale_y) = Self::checked_widened_scale(&plan, mode)?;
        let pixels = PreparedPixels::RawF32 {
            dst_w,
            dst_h,
            planes: 3,
        };
        slot.ensure_caps(
            &self.device,
            u_slice.len() / 4,
            v_slice.len() / 4,
            pixels.staging_words(),
        )?;

        let packed_lens = (lens[0] as u32) | ((lens[1] as u32) << 8) | ((lens[2] as u32) << 16);
        let params = ExprParams {
            src_w: slab.width,
            src_h: slab.height,
            src_stride: slab.stride,
            band_stride: slab.band_stride,
            dst_w: dst_w as u32,
            dst_h: dst_h as u32,
            num_bands: slab.num_bands,
            num_instrs: packed_lens,
            resample_mode: mode.as_u32(),
            formula_flags: 0,
            coord_mode,
            _pad1: 0,
            rescale_min: 0.0,
            inv_range_255: 1.0,
            inv_range_254: 1.0,
            saturation: 1.0,
            rgb_min: [0.0; 4],
            rgb_inv_255: [1.0; 4],
            rgb_nodata_fill: [0.0; 4],
            scale_x,
            scale_y,
            _pad2: 0,
            _pad3: 0,
        };
        self.queue
            .write_buffer(&slot.expr_params_buf, 0, bytemuck::bytes_of(&params));
        self.queue
            .write_buffer(&slot.instr_buf, 0, bytemuck::cast_slice(&instrs));
        self.upload_coords(slot, u_slice, v_slice);

        let bind_group =
            self.bind_group_expr("coal-expr-rgb-f32-bg", &slab.buffer, slot, &slot.out_buf);
        Ok(PreparedDispatch {
            slot_idx,
            output: PreparedOutput::Pixels(pixels),
            pre_passes: Vec::new(),
            wg_x: (dst_w as u32).div_ceil(16),
            wg_y: (dst_h as u32).div_ceil(16),
            wg_z: 1,
            pipe_kind: PipeKind::ExprRgbF32,
            bind_group,
            pan_bind_group: None,
        })
    }

    fn prepare_speckle(
        &self,
        slot_idx: usize,
        slot: &mut JobSlot,
        args: PrepareSpeckleArgs,
    ) -> Result<PreparedDispatch, GpuError> {
        let PrepareSpeckleArgs {
            slab,
            plan,
            mode,
            alg,
            post,
            rescale_min,
            rescale_max,
            lut_u32,
            formula,
            output,
        } = args;
        let (dst_w, dst_h, coord_mode, u_slice, v_slice) = Self::validate_plan(&plan)?;
        let nb = slab.num_bands as usize;
        let expr_valid = match &post {
            GpuSpecklePost::Expr(instrs) => !instrs.is_empty() && instrs.len() <= 256,
            GpuSpecklePost::SarRgb => nb >= 2,
            GpuSpecklePost::None => true,
        };
        if nb == 0 || nb > 8 || !expr_valid {
            return Err(GpuError::InvalidDimensions(
                "speckle job requires non-zero dims, 1..=8 bands, and valid post-op".into(),
            ));
        }
        let needs_post_pass =
            !matches!(post, GpuSpecklePost::None) || (nb >= 3 && output != CoalescedOutput::RawF32);
        if output == CoalescedOutput::IndexedU8
            && (matches!(post, GpuSpecklePost::SarRgb)
                || (matches!(post, GpuSpecklePost::None) && nb >= 3))
        {
            return Err(GpuError::Unsupported(
                "speckle SAR-RGB / multiband RGB output does not support IndexedU8".into(),
            ));
        }
        if !needs_post_pass && output != CoalescedOutput::RawF32 && nb != 1 {
            return Err(GpuError::InvalidDimensions(
                "visual speckle output requires 1 or >=3 bands (or post-op)".into(),
            ));
        }
        let alg_mode = alg.gpu_mode().ok_or_else(|| {
            GpuError::Unsupported("unsupported GPU speckle algorithm".into())
        })?;
        let out_channels = match (&post, output) {
            (GpuSpecklePost::SarRgb, CoalescedOutput::RawF32) => 3,
            (GpuSpecklePost::None, CoalescedOutput::RawF32) => nb,
            _ => 1,
        };
        let pixels = PreparedPixels::from_format(output, dst_w, dst_h, out_channels);
        slot.ensure_caps(
            &self.device,
            u_slice.len() / 4,
            v_slice.len() / 4,
            pixels.staging_words(),
        )?;

        let (inv_range_255, inv_range_254) =
            crate::wgpu_util::safe_inv_ranges(rescale_min[0], rescale_max[0]);
        let speckle_to_db = u32::from(matches!(post, GpuSpecklePost::None) && alg.to_db());
        let sp_params = SpeckleParams {
            src_w: slab.width,
            src_h: slab.height,
            src_stride: slab.stride,
            band_stride: slab.band_stride,
            dst_w: dst_w as u32,
            dst_h: dst_h as u32,
            num_bands: slab.num_bands,
            resample_mode: mode.as_u32(),
            alg_mode,
            radius: alg.halo_pixels() as u32,
            coord_mode,
            to_db: speckle_to_db,
            looks: alg.looks(),
            rescale_min: rescale_min[0],
            inv_range_255,
            inv_range_254,
        };
        self.queue.write_buffer(
            &slot.speckle_params_buf,
            0,
            bytemuck::bytes_of(&sp_params),
        );
        self.upload_coords(slot, u_slice, v_slice);

        if !needs_post_pass {
            if output == CoalescedOutput::Rgba8 {
                self.queue
                    .write_buffer(&slot.lut_buf, 0, bytemuck::cast_slice(&lut_u32));
            }
            let bind_group = self.bind_group_6(
                "coal-speckle-bg",
                &slot.speckle_params_buf,
                &slab.buffer,
                slot,
                &slot.out_buf,
            );
            let (pipe_kind, wg_z) = match output {
                CoalescedOutput::Rgba8 => (PipeKind::SpeckleRgba8, 1),
                CoalescedOutput::IndexedU8 => (PipeKind::SpeckleIndexed, 1),
                CoalescedOutput::RawF32 => (PipeKind::SpeckleF32, slab.num_bands),
            };
            return Ok(PreparedDispatch {
                slot_idx,
                output: PreparedOutput::Pixels(pixels),
                pre_passes: Vec::new(),
                wg_x: (dst_w as u32).div_ceil(16),
                wg_y: (dst_h as u32).div_ceil(16),
                wg_z,
                pipe_kind,
                bind_group,
                pan_bind_group: None,
            });
        }

        let scratch_words = dst_w * dst_h * nb;
        slot.ensure_scratch_slab(&self.device, scratch_words)?;
        let scratch_buf = slot
            .scratch_slab_buf
            .as_ref()
            .ok_or_else(|| GpuError::BufferMap("scratch slab buffer not allocated".into()))?;
        let sp_pre_bg = self.bind_group_6(
            "coal-speckle-pre-bg",
            &slot.speckle_params_buf,
            &slab.buffer,
            slot,
            scratch_buf,
        );
        let pre_passes = vec![(
            (dst_w as u32).div_ceil(16),
            (dst_h as u32).div_ceil(16),
            slab.num_bands,
            PipeKind::SpeckleF32,
            sp_pre_bg,
        )];

        let (flags, saturation) = if matches!(post, GpuSpecklePost::SarRgb | GpuSpecklePost::None)
            && output != CoalescedOutput::RawF32
        {
            self.upload_color_formula(&slot.lut_buf, 0, &formula)
        } else {
            if matches!(output, CoalescedOutput::Rgba8) {
                self.queue
                    .write_buffer(&slot.lut_buf, 0, bytemuck::cast_slice(&lut_u32));
            }
            (0, 1.0)
        };
        let num_instrs = match &post {
            GpuSpecklePost::Expr(instrs) => {
                self.queue
                    .write_buffer(&slot.instr_buf, 0, bytemuck::cast_slice(instrs));
                instrs.len() as u32
            }
            _ => 0,
        };
        let ep = ExprParams {
            src_w: dst_w as u32,
            src_h: dst_h as u32,
            src_stride: dst_w as u32,
            band_stride: (dst_w * dst_h) as u32,
            dst_w: dst_w as u32,
            dst_h: dst_h as u32,
            num_bands: slab.num_bands,
            num_instrs,
            resample_mode: 3, // Nearest exact 1:1 read from scratch_buf
            formula_flags: flags,
            coord_mode: 5, // Identity (px, py)
            _pad1: 0,
            rescale_min: rescale_min[0],
            inv_range_255,
            inv_range_254,
            saturation,
            rgb_min: [rescale_min[0], rescale_min[1], rescale_min[2], 0.0],
            rgb_inv_255: crate::wgpu_util::rgb_inv_255(rescale_min, rescale_max),
            rgb_nodata_fill: [0.0; 4],
            scale_x: 1.0,
            scale_y: 1.0,
            _pad2: 0,
            _pad3: 0,
        };
        self.queue
            .write_buffer(&slot.expr_params_buf, 0, bytemuck::bytes_of(&ep));

        let bind_group =
            self.bind_group_expr("coal-speckle-post-bg", scratch_buf, slot, &slot.out_buf);
        let (wg_x, pipe_kind) = match (&post, &pixels) {
            (GpuSpecklePost::SarRgb, PreparedPixels::RawF32 { .. }) => {
                ((dst_w as u32).div_ceil(16), PipeKind::SarRgbF32)
            }
            (GpuSpecklePost::SarRgb, PreparedPixels::Rgba8 { .. }) => {
                ((dst_w as u32).div_ceil(16), PipeKind::SarRgbFormula)
            }
            (GpuSpecklePost::None, PreparedPixels::Rgba8 { .. }) => {
                ((dst_w as u32).div_ceil(16), PipeKind::RgbFormula)
            }
            (GpuSpecklePost::Expr(_), PreparedPixels::Rgba8 { .. }) => {
                ((dst_w as u32).div_ceil(16), PipeKind::ExprRgba8)
            }
            (GpuSpecklePost::Expr(_), PreparedPixels::IndexedU8 { words_per_row, .. }) => {
                ((*words_per_row as u32).div_ceil(16), PipeKind::ExprIndexed)
            }
            (GpuSpecklePost::Expr(_), PreparedPixels::RawF32 { .. }) => {
                ((dst_w as u32).div_ceil(16), PipeKind::ExprF32)
            }
            _ => {
                return Err(GpuError::Unsupported(
                    "unsupported speckle post-op and output format combination".into(),
                ));
            }
        };
        Ok(PreparedDispatch {
            slot_idx,
            output: PreparedOutput::Pixels(pixels),
            pre_passes,
            wg_x,
            wg_y: (dst_h as u32).div_ceil(16),
            wg_z: 1,
            pipe_kind,
            bind_group,
            pan_bind_group: None,
        })
    }

    fn prepare_pansharpen(
        &self,
        slot_idx: usize,
        slot: &mut JobSlot,
        args: PreparePansharpenArgs<'_>,
    ) -> Result<PreparedDispatch, GpuError> {
        let PreparePansharpenArgs {
            ms_slab,
            ms_plan,
            ms_mode,
            pan_slab,
            pan_plan,
            pan_mode,
            params,
            rescale_min,
            rescale_max,
            formula,
            output,
        } = args;
        let (ms_w, ms_h, ms_coord_mode, ms_u_slice, ms_v_slice) = Self::validate_plan(ms_plan)?;
        let (dst_w, dst_h, pan_coord_mode, pan_u_slice, pan_v_slice) =
            Self::validate_plan(pan_plan)?;
        let expected_ms_bands = if params.has_nir { 4u32 } else { 3u32 };
        if output == CoalescedOutput::IndexedU8 {
            return Err(GpuError::Unsupported(
                "pansharpen job does not support IndexedU8 output".into(),
            ));
        }
        if ms_w != dst_w || ms_h != dst_h || ms_slab.num_bands < expected_ms_bands {
            return Err(GpuError::InvalidDimensions(
                "pansharpen job requires matching non-zero MS/PAN dims and 3/4 MS bands".into(),
            ));
        }
        let pan_method = params.method.gpu_mode().ok_or_else(|| {
            GpuError::Unsupported("unsupported GPU pansharpen method".into())
        })?;
        let pixels = if output == CoalescedOutput::RawF32 {
            PreparedPixels::RawF32 {
                dst_w,
                dst_h,
                planes: 3,
            }
        } else {
            PreparedPixels::Rgba8 { dst_w, dst_h }
        };
        slot.ensure_caps(
            &self.device,
            ms_u_slice.len() / 4,
            ms_v_slice.len() / 4,
            pixels.staging_words(),
        )?;
        slot.ensure_pan_caps(&self.device, pan_u_slice.len() / 4, pan_v_slice.len() / 4)?;

        let (flags, saturation) = if output == CoalescedOutput::Rgba8 {
            self.upload_color_formula(&slot.lut_buf, 0, &formula)
        } else {
            (0, 1.0)
        };
        let ep = ExprParams {
            src_w: ms_slab.width,
            src_h: ms_slab.height,
            src_stride: ms_slab.stride,
            band_stride: ms_slab.band_stride,
            dst_w: dst_w as u32,
            dst_h: dst_h as u32,
            num_bands: expected_ms_bands,
            num_instrs: 0,
            resample_mode: ms_mode.as_u32(),
            formula_flags: flags,
            coord_mode: ms_coord_mode,
            _pad1: 0,
            rescale_min: 0.0,
            inv_range_255: 1.0,
            inv_range_254: 1.0,
            saturation,
            rgb_min: [rescale_min[0], rescale_min[1], rescale_min[2], 0.0],
            rgb_inv_255: crate::wgpu_util::rgb_inv_255(rescale_min, rescale_max),
            rgb_nodata_fill: [0.0; 4],
            scale_x: 1.0,
            scale_y: 1.0,
            _pad2: 0,
            _pad3: 0,
        };
        let pp = PanParams {
            pan_src_w: pan_slab.width,
            pan_src_h: pan_slab.height,
            pan_src_stride: pan_slab.stride,
            dst_w: dst_w as u32,
            dst_h: dst_h as u32,
            pan_resample_mode: pan_mode.as_u32(),
            pan_coord_mode,
            method: pan_method,
            has_nir: u32::from(params.has_nir),
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
            weights: params.weights,
        };
        self.queue
            .write_buffer(&slot.expr_params_buf, 0, bytemuck::bytes_of(&ep));
        self.upload_coords(slot, ms_u_slice, ms_v_slice);
        self.queue
            .write_buffer(&slot.pan_params_buf, 0, bytemuck::bytes_of(&pp));
        self.queue.write_buffer(&slot.pan_u_buf, 0, pan_u_slice);
        self.queue.write_buffer(&slot.pan_v_buf, 0, pan_v_slice);

        let bind_group =
            self.bind_group_expr("coal-pansharpen-ms-bg", &ms_slab.buffer, slot, &slot.out_buf);
        let pan_bind_group = crate::wgpu_util::create_bind_group_buffers(
            &self.device,
            "coal-pansharpen-pan-bg",
            &self.pan_bgl,
            [
                &slot.pan_params_buf,
                &pan_slab.buffer,
                &slot.pan_u_buf,
                &slot.pan_v_buf,
            ],
        );
        let pipe_kind = if output == CoalescedOutput::RawF32 {
            PipeKind::PansharpenF32
        } else {
            PipeKind::PansharpenRgba8
        };
        Ok(PreparedDispatch {
            slot_idx,
            output: PreparedOutput::Pixels(pixels),
            pre_passes: Vec::new(),
            wg_x: (dst_w as u32).div_ceil(16),
            wg_y: (dst_h as u32).div_ceil(16),
            wg_z: 1,
            pipe_kind,
            bind_group,
            pan_bind_group: Some(pan_bind_group),
        })
    }

    fn attach_jpeg_pass(
        &self,
        slot: &mut JobSlot,
        dispatch: &mut PreparedDispatch,
        quality: u8,
    ) -> Result<(), GpuError> {
        let PreparedOutput::Pixels(PreparedPixels::Rgba8 { dst_w, dst_h }) = dispatch.output else {
            return Err(GpuError::Unsupported(
                "WithJpeg requires an inner Rgba8 job".into(),
            ));
        };
        let mcu_w = (dst_w as u32).div_ceil(16);
        let mcu_h = (dst_h as u32).div_ceil(16);
        let jpeg_words = (mcu_w as usize) * (mcu_h as usize) * 192;
        slot.ensure_jpeg_caps(&self.device, jpeg_words)?;
        let jpeg_out_buf = slot
            .jpeg_out_buf
            .as_ref()
            .ok_or_else(|| GpuError::BufferMap("jpeg output buffer not allocated".into()))?;
        let (_q_y, _q_c, inv_q) = crate::jpeg::build_inv_qtables(quality);
        let params = crate::jpeg::JpegParams {
            width: dst_w as u32,
            height: dst_h as u32,
            mcu_w,
            mcu_h,
        };
        self.queue
            .write_buffer(&slot.jpeg_params_buf, 0, bytemuck::bytes_of(&params));
        self.queue
            .write_buffer(&slot.jpeg_inv_q_buf, 0, bytemuck::cast_slice(&inv_q));
        let jpeg_bg = crate::wgpu_util::create_bind_group_buffers(
            &self.device,
            "cogzilla-coal-jpeg-bg",
            &self.jpeg_pipeline.bgl,
            [
                &slot.jpeg_params_buf,
                &slot.out_buf,
                &slot.jpeg_inv_q_buf,
                jpeg_out_buf,
            ],
        );
        dispatch.output = PreparedOutput::JpegCoeffs {
            mcu_w,
            mcu_h,
            bind_group: jpeg_bg,
        };
        Ok(())
    }

    fn attach_stats_pass(
        &self,
        slot: &mut JobSlot,
        dispatch: &mut PreparedDispatch,
        nodata: Option<f32>,
        num_bins: usize,
        hist_range: Option<(f64, f64)>,
    ) -> Result<(), GpuError> {
        let PreparedOutput::Pixels(PreparedPixels::RawF32 {
            dst_w,
            dst_h,
            planes: 1,
        }) = dispatch.output
        else {
            return Err(GpuError::Unsupported(
                "WithStats requires an inner single-band RawF32 job".into(),
            ));
        };
        let len = dst_w * dst_h;
        let len_u32 = len as u32;
        let num_wg = len_u32.div_ceil(256 * 16).clamp(1, crate::stats::MAX_WG);
        let n_bins = num_bins.clamp(1, crate::stats::CDF_BINS) as u32;
        let (hr_min, hr_max) = hist_range.unwrap_or((0.0, 0.0));
        let params = crate::stats::StatsParams {
            len: len_u32,
            num_wg,
            has_nodata: u32::from(nodata.is_some()),
            num_bins: n_bins,
            has_hist_range: u32::from(hist_range.is_some()),
            nodata_val: nodata.unwrap_or(0.0),
            h_min: hr_min as f32,
            h_max: hr_max as f32,
        };
        slot.ensure_stats_slot(&self.device)?;
        let sb = slot
            .stats_slot
            .as_ref()
            .ok_or_else(|| GpuError::BufferMap("stats slot buffers not allocated".into()))?;
        self.queue
            .write_buffer(&sb.params_buf, 0, bytemuck::bytes_of(&params));
        let stats_bg = crate::wgpu_util::create_bind_group_buffers(
            &self.device,
            "cogzilla-coal-stats-bg",
            &self.stats_pipeline.bgl,
            [
                &sb.params_buf,
                &slot.out_buf,
                &sb.partials_buf,
                &sb.resolved_buf,
                &sb.hist_buf,
                &sb.var_buf,
            ],
        );
        dispatch.output = PreparedOutput::Stats {
            num_wg,
            bind_group: stats_bg,
        };
        Ok(())
    }

    fn encode_batch(
        &self,
        slots: &[JobSlot],
        staging_buf: &wgpu::Buffer,
        prepared: &[PreparedJob],
    ) -> wgpu::CommandBuffer {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("cogzilla-coal-enc"),
            });

        let max_pre = prepared.iter().map(|j| j.pre_passes.len()).max().unwrap_or(0);
        for pass_idx in 0..max_pre {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cogzilla-coal-pre-pass"),
                timestamp_writes: None,
            });
            for job in prepared {
                if let Some((wx, wy, wz, kind, bg)) = job.pre_passes.get(pass_idx) {
                    pass.set_pipeline(self.pipeline_for(*kind));
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(*wx, *wy, *wz);
                }
            }
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cogzilla-coal-pass"),
                timestamp_writes: None,
            });
            for job in prepared {
                pass.set_pipeline(self.pipeline_for(job.pipe_kind));
                pass.set_bind_group(0, &job.bind_group, &[]);
                if let Some(ref pbg) = job.pan_bind_group {
                    pass.set_bind_group(1, pbg, &[]);
                }
                pass.dispatch_workgroups(job.wg_x, job.wg_y, job.wg_z);
            }
        }
        // Pass 2 (fused VRAM-only): chain jpeg_dct.wgsl directly onto slot.out_buf -> slot.jpeg_out_buf
        if prepared
            .iter()
            .any(|j| matches!(j.output, PreparedOutput::JpegCoeffs { .. }))
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cogzilla-coal-jpeg-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.jpeg_pipeline.pipeline);
            for job in prepared {
                if let PreparedOutput::JpegCoeffs {
                    mcu_w,
                    mcu_h,
                    ref bind_group,
                } = job.output
                {
                    pass.set_bind_group(0, bind_group, &[]);
                    pass.dispatch_workgroups(mcu_w, mcu_h, 1);
                }
            }
        }
        // Pass 2b (fused VRAM-only): chain 3-stage stats.wgsl directly onto slot.out_buf
        if prepared
            .iter()
            .any(|j| matches!(j.output, PreparedOutput::Stats { .. }))
        {
            for job in prepared {
                if matches!(job.output, PreparedOutput::Stats { .. })
                    && let Some(sb) = slots[job.slot_idx].stats_slot.as_ref()
                {
                    encoder.clear_buffer(&sb.hist_buf, 0, None);
                }
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("cogzilla-coal-stats-pass1"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.stats_pipeline.pipe_pass1);
                for job in prepared {
                    if let PreparedOutput::Stats {
                        num_wg,
                        ref bind_group,
                    } = job.output
                    {
                        pass.set_bind_group(0, bind_group, &[]);
                        pass.dispatch_workgroups(num_wg, 1, 1);
                    }
                }
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("cogzilla-coal-stats-finalize1"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.stats_pipeline.pipe_finalize1);
                for job in prepared {
                    if let PreparedOutput::Stats { ref bind_group, .. } = job.output {
                        pass.set_bind_group(0, bind_group, &[]);
                        pass.dispatch_workgroups(1, 1, 1);
                    }
                }
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("cogzilla-coal-stats-pass2"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.stats_pipeline.pipe_pass2);
                for job in prepared {
                    if let PreparedOutput::Stats {
                        num_wg,
                        ref bind_group,
                    } = job.output
                    {
                        pass.set_bind_group(0, bind_group, &[]);
                        pass.dispatch_workgroups(num_wg, 1, 1);
                    }
                }
            }
        }
        for job in prepared {
            match &job.output {
                PreparedOutput::Stats { num_wg, .. } => {
                    if let Some(sb) = slots[job.slot_idx].stats_slot.as_ref() {
                        let rb = (PreparedOutput::STATS_RESOLVED_WORDS * 4) as u64;
                        let hb = (PreparedOutput::STATS_HIST_WORDS * 4) as u64;
                        let vb = (*num_wg as usize * std::mem::size_of::<f32>()) as u64;
                        encoder.copy_buffer_to_buffer(
                            &sb.resolved_buf,
                            0,
                            staging_buf,
                            job.staging_byte_off,
                            rb,
                        );
                        encoder.copy_buffer_to_buffer(
                            &sb.hist_buf,
                            0,
                            staging_buf,
                            job.staging_byte_off + rb,
                            hb,
                        );
                        encoder.copy_buffer_to_buffer(
                            &sb.var_buf,
                            0,
                            staging_buf,
                            job.staging_byte_off + rb + hb,
                            vb,
                        );
                    }
                }
                PreparedOutput::JpegCoeffs { .. } => {
                    if let Some(jpeg_buf) = slots[job.slot_idx].jpeg_out_buf.as_ref() {
                        encoder.copy_buffer_to_buffer(
                            jpeg_buf,
                            0,
                            staging_buf,
                            job.staging_byte_off,
                            job.output.staging_bytes() as u64,
                        );
                    }
                }
                PreparedOutput::Pixels(_) => {
                    encoder.copy_buffer_to_buffer(
                        &slots[job.slot_idx].out_buf,
                        0,
                        staging_buf,
                        job.staging_byte_off,
                        job.output.staging_bytes() as u64,
                    );
                }
            }
        }
        encoder.finish()
    }
}

impl WorkerState {
    #[cfg(test)]
    fn new(ctx: &GpuContext, ring_depth: usize) -> Self {
        Self::with_shared_pipelines(
            ctx,
            ring_depth,
            Arc::new(JpegDctPipeline::new(&ctx.device)),
            Arc::new(StatsPipeline::new(&ctx.device)),
        )
    }

    fn with_shared_pipelines(
        ctx: &GpuContext,
        ring_depth: usize,
        jpeg_pipeline: Arc<JpegDctPipeline>,
        stats_pipeline: Arc<StatsPipeline>,
    ) -> Self {
        let gpu = WorkerGpu::new(ctx, jpeg_pipeline, stats_pipeline);
        let depth = ring_depth.clamp(1, 4);
        let telemetry = Arc::new(CoalescerTelemetry::new());
        let frames: Vec<RingFrame> = (0..depth)
            .map(|i| RingFrame::new(&gpu.device, &telemetry, i as u64))
            .collect();
        Self {
            gpu,
            frames,
            next_free_seq: depth as u64,
            wake_tx: None,
            telemetry,
        }
    }

    fn alloc_staging(device: &wgpu::Device, words: usize) -> Result<wgpu::Buffer, GpuError> {
        create_buffer_checked(
            device,
            &wgpu::BufferDescriptor {
                label: Some("cogzilla-coal-staging"),
                size: (words.max(1) * std::mem::size_of::<u32>()) as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            },
        )
    }

    /// Non-blocking submission of a batch into `frame_idx`. Returns `true` if work was submitted
    /// to the GPU (transitioning `frame_idx` from `FrameState::Free` to `FrameState::Mapping`).
    fn submit_batch(&mut self, frame_idx: usize, batch: Vec<PendingRequest>) -> bool {
        // Re-check cancellation right before GPU slot allocation and encoding so jobs cancelled
        // during the micro-batch wait window consume zero GPU work (#1627).
        let mut live = Vec::with_capacity(batch.len());
        for req in batch {
            if req.is_cancelled() {
                self.telemetry
                    .cancelled_before_submit
                    .fetch_add(1, Ordering::Relaxed);
                (req.reply)(Err(GpuError::BufferMap("cancelled".into())));
            } else {
                live.push(req);
            }
        }
        if live.is_empty() {
            return false;
        }
        let wait_now = Instant::now();
        for req in &live {
            self.telemetry.queue_wait_us.observe(
                &COALESCER_QUEUE_WAIT_US_BOUNDS,
                duration_to_us(wait_now.saturating_duration_since(req.enqueued_at)),
            );
        }
        let mut batch = live;
        // Pack largest jobs into the lowest slot indices (`0..K`) so oversized transient crops
        // (e.g. `2048x2048`) reuse only slots `0..K` instead of ratcheting all 64 slots in every
        // ring frame to `16 MiB+` VRAM.
        if batch.len() > 1 {
            batch.sort_by_cached_key(|req| {
                std::cmp::Reverse(req.job.estimated_staging_and_slot_bytes().1)
            });
        }
        let gpu = &self.gpu;
        if let Err(e) = gpu.health.check() {
            let msg = e.to_string();
            for req in batch {
                (req.reply)(Err(GpuError::DeviceLost(msg.clone())));
            }
            return false;
        }
        let frame = &mut self.frames[frame_idx];
        if !matches!(frame.state, FrameState::Free(_)) {
            for req in batch {
                (req.reply)(Err(GpuError::DeviceError(
                    "ring frame already in flight".into(),
                )));
            }
            return false;
        }
        while frame.slots.len() < batch.len() {
            match JobSlot::new(&gpu.device) {
                Ok(slot) => frame.slots.push(slot),
                Err(e) => {
                    let msg = e.to_string();
                    for req in batch {
                        (req.reply)(Err(GpuError::DeviceError(msg.clone())));
                    }
                    return false;
                }
            }
        }

        let mut prepared = Vec::with_capacity(batch.len());
        let mut total_staging_words = 0usize;

        for (slot_idx, req) in batch.into_iter().enumerate() {
            let reply = req.reply;
            let CoalescedSubmission { job: inner_job, post } = req.job;
            let slot = &mut frame.slots[slot_idx];
            let res = gpu
                .prepare_job(slot_idx, slot, inner_job)
                .and_then(|mut dispatch| {
                    match post {
                        CoalescedPostPass::None => {}
                        CoalescedPostPass::Jpeg { quality } => {
                            gpu.attach_jpeg_pass(slot, &mut dispatch, quality)?;
                        }
                        CoalescedPostPass::Stats {
                            nodata,
                            num_bins,
                            hist_range,
                        } => {
                            gpu.attach_stats_pass(
                                slot,
                                &mut dispatch,
                                nodata,
                                num_bins,
                                hist_range,
                            )?;
                        }
                    }
                    Ok(dispatch)
                });
            match res {
                Ok(dispatch) => {
                    let staging_byte_off = (total_staging_words * 4) as u64;
                    total_staging_words += dispatch.output.staging_words();
                    prepared.push(dispatch.into_job(staging_byte_off, reply));
                }
                Err(e) => reply(Err(e)),
            }
        }

        if prepared.is_empty() {
            return false;
        }

        let FrameState::Free(ref mut staging_opt) = frame.state else {
            for job in prepared {
                (job.reply)(Err(GpuError::DeviceError(
                    "ring frame state changed unexpectedly".into(),
                )));
            }
            return false;
        };

        let needs_alloc = staging_opt
            .as_ref()
            .is_none_or(|s| total_staging_words > s.words_cap);
        if needs_alloc {
            let max_words = (gpu.device.limits().max_buffer_size / 4) as usize;
            let next_cap = total_staging_words
                .next_power_of_two()
                .min(max_words)
                .max(total_staging_words);
            let was_none = staging_opt.is_none();
            let old_bytes = staging_opt.as_ref().map_or(0, Staging::bytes);
            match Self::alloc_staging(&gpu.device, next_cap) {
                Ok(buf) => {
                    let next_staging = Staging {
                        buf,
                        words_cap: next_cap,
                    };
                    let new_bytes = next_staging.bytes();
                    *staging_opt = Some(next_staging);
                    self.telemetry.record_staging_event(if was_none {
                        StagingEvent::Allocate
                    } else {
                        StagingEvent::Grow
                    });
                    self.telemetry.update_staging_bytes(old_bytes, new_bytes);
                }
                Err(e) => {
                    self.telemetry
                        .record_staging_event(StagingEvent::AllocationFailed);
                    let msg = e.to_string();
                    for job in prepared {
                        (job.reply)(Err(GpuError::DeviceError(msg.clone())));
                    }
                    return false;
                }
            }
        }

        if let Err(e) = gpu.health.check() {
            let msg = e.to_string();
            for job in prepared {
                (job.reply)(Err(GpuError::DeviceLost(msg.clone())));
            }
            return false;
        }

        let Some(staging) = staging_opt.take() else {
            for job in prepared {
                (job.reply)(Err(GpuError::DeviceError(
                    "staging buffer unavailable".into(),
                )));
            }
            return false;
        };

        // Encode ALL heterogeneous jobs into ONE CommandEncoder -> ONE non-blocking submit!
        let cmd = gpu.encode_batch(&frame.slots, &staging.buf, &prepared);
        let _sub_idx = gpu.queue.submit(Some(cmd));
        self.telemetry
            .batch_size
            .observe(&COALESCER_BATCH_SIZE_BOUNDS, prepared.len() as u64);
        self.telemetry.ring_in_flight.fetch_add(1, Ordering::Relaxed);

        let total_bytes = (total_staging_words * 4) as u64;
        let slice = staging.buf.slice(..total_bytes);
        let (tx, map_rx) = mpsc::channel();
        let ready = Arc::new(AtomicBool::new(false));
        let ready_cb = Arc::clone(&ready);
        let poller_guard = gpu.poller.prepare_pending();
        let cb_guard = Arc::clone(&poller_guard);
        let wake_cb = self.wake_tx.clone();
        let map_started_at = Instant::now();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            cb_guard.release();
            let _ = tx.send(res);
            ready_cb.store(true, Ordering::Release);
            if let Some(wtx) = wake_cb {
                let _ = wtx.send(CoalescerMsg::FrameDone);
            }
        });
        poller_guard.activate();
        frame.state = FrameState::Mapping {
            staging,
            batch: InFlightBatch {
                prepared,
                total_bytes,
                map_rx,
                ready,
                poller_guard,
                map_started_at,
                deadline: Instant::now() + gpu.readback_timeout,
            },
        };
        true
    }

    /// Complete a single in-flight ring frame by waiting up to `timeout` for its `map_async`
    /// callback (driven by the shared `GpuCompletionPoller`). On timeout, device loss, or map
    /// error, the staging buffer is best-effort unmapped and discarded (`FrameState::Free(None)`)
    /// so the frame can never be reused while still mapped or pending-map.
    fn finish_mapping_frame(
        device: &wgpu::Device,
        frame: &mut RingFrame,
        timeout: Duration,
        health: &GpuHealth,
        telemetry: &CoalescerTelemetry,
    ) {
        if !matches!(frame.state, FrameState::Mapping { .. }) {
            return;
        }
        let FrameState::Mapping { staging, batch } =
            std::mem::replace(&mut frame.state, FrameState::Free(None))
        else {
            return;
        };

        struct InFlightDecrement<'a>(&'a CoalescerTelemetry);
        impl Drop for InFlightDecrement<'_> {
            fn drop(&mut self) {
                self.0.ring_in_flight.fetch_sub(1, Ordering::Relaxed);
            }
        }
        let in_flight_guard = InFlightDecrement(telemetry);

        let map_res = crate::wgpu_util::GpuCompletionPoller::wait_map_rx_classified(
            &batch.map_rx,
            timeout,
            health,
        );
        // Always release the poller guard on exit so a timed-out/lost frame never leaves
        // `GpuCompletionPoller` spinning while wgpu still owns the callback's Arc clone.
        batch.poller_guard.release();
        match map_res {
            Err(map_err) => {
                let failure_reason = match &map_err {
                    MapWaitError::Timeout(_) => ReadbackFailureReason::Timeout,
                    MapWaitError::Map(_) => ReadbackFailureReason::MapError,
                    MapWaitError::CallbackDropped => ReadbackFailureReason::CallbackDropped,
                    MapWaitError::DeviceLost(_) => ReadbackFailureReason::DeviceLost,
                };
                telemetry.record_readback_failure(failure_reason);
                // Unmap (best-effort) and quarantine/drop staging so the next batch submitted
                // into this ring frame allocates a fresh buffer instead of colliding with a
                // still-mapped or pending-map buffer. `frame.state` remains `Free(None)`.
                let old_bytes = staging.bytes();
                safe_unmap(device, &staging.buf);
                drop(staging);
                telemetry.record_staging_event(StagingEvent::Discard);
                telemetry.update_staging_bytes(old_bytes, 0);
                drop(in_flight_guard);
                match map_err.into_gpu_error() {
                    GpuError::DeviceLost(reason) => {
                        for job in batch.prepared {
                            (job.reply)(Err(GpuError::DeviceLost(reason.clone())));
                        }
                    }
                    other => {
                        let msg = other.to_string();
                        for job in batch.prepared {
                            (job.reply)(Err(GpuError::BufferMap(msg.clone())));
                        }
                    }
                }
            }
            Ok(()) => {
                telemetry.readback_us.observe(
                    &COALESCER_READBACK_US_BOUNDS,
                    duration_to_us(batch.map_started_at.elapsed()),
                );
                let mut replies = Vec::with_capacity(batch.prepared.len());
                {
                    let _unmap = UnmapGuard(&staging.buf);
                    let slice = staging.buf.slice(..batch.total_bytes);
                    let mapped = slice.get_mapped_range();
                    for job in batch.prepared {
                        let start = job.staging_byte_off as usize;
                        let len = job.output.staging_bytes();
                        let out = job.output.extract_bytes(&mapped[start..start + len]);
                        replies.push((job.reply, out));
                    }
                    // `mapped` drops before `_unmap` unmaps `staging.buf`.
                }
                let used_oversized_staging =
                    batch.total_bytes > (MAX_RETAINED_STAGING_WORDS as u64) * 4;
                if frame.staging_shrink.record_completion(
                    staging.words_cap > MAX_RETAINED_STAGING_WORDS,
                    used_oversized_staging,
                ) {
                    let old_bytes = staging.bytes();
                    drop(staging);
                    telemetry.record_staging_event(StagingEvent::Shrink);
                    telemetry.update_staging_bytes(old_bytes, 0);
                } else {
                    frame.state = FrameState::Free(Some(staging));
                }
                for slot in &mut frame.slots {
                    slot.maybe_shrink_oversized(device);
                }
                drop(in_flight_guard);
                for (reply, out) in replies {
                    reply(Ok(out));
                }
            }
        }
    }

    #[inline]
    fn has_in_flight(&self) -> bool {
        self.frames
            .iter()
            .any(|f| matches!(f.state, FrameState::Mapping { .. }))
    }

    #[inline]
    fn has_free_frame(&self) -> bool {
        self.frames
            .iter()
            .any(|f| matches!(f.state, FrameState::Free(_)))
    }

    /// Earliest remaining deadline across all in-flight ring frames, used to bound worker
    /// `recv_timeout` waits without relying on a hardcoded 50 ms poll interval.
    fn next_deadline_wait(&self) -> Duration {
        let now = Instant::now();
        self.frames
            .iter()
            .filter_map(|f| match &f.state {
                FrameState::Mapping { batch, .. } => Some(batch.deadline),
                FrameState::Free(_) => None,
            })
            .min()
            .map(|dl| dl.saturating_duration_since(now))
            .unwrap_or(Duration::from_millis(50))
    }

    /// Drain ANY completed, expired, or device-lost in-flight ring frame (not only the oldest,
    /// so a stalled frame 0 never blocks a completed frame 1 from replying). When `wait_oldest`
    /// is true and no frame is ready yet, waits up to the earliest deadline across in-flight
    /// frames for a frame to complete or expire.
    fn drain_completed(&mut self, wait_oldest: bool) -> usize {
        self.drain_completed_inner(wait_oldest, false)
    }

    /// Staging size threshold separating interactive tiles & 1024² previews (< 8 MiB, e.g.
    /// 512² RGBA = 1 MiB, 1024² RGBA = 4 MiB) from large bulk exports (e.g. 2048² PNG = 16 MiB,
    /// 4096×256 3-band strip = 12 MiB, 4096² .npy = 192 MiB).
    const BULK_STAGING_THRESHOLD_BYTES: u64 = 8 * 1024 * 1024;

    /// Dedicated ring frame index for bulk jobs when `ring_depth >= 2` (leaves frames `0..depth-1`
    /// permanently small and reserved for interactive tiles).
    #[inline]
    fn bulk_frame_idx(&self) -> usize {
        self.frames.len().saturating_sub(1)
    }

    #[inline]
    fn has_free_interactive_frame(&self, allow_bulk_frame: bool) -> bool {
        if self.frames.len() <= 1 {
            return self.has_free_frame();
        }
        let bulk_idx = self.bulk_frame_idx();
        self.frames
            .iter()
            .enumerate()
            .any(|(idx, f)| matches!(f.state, FrameState::Free(_)) && (allow_bulk_frame || idx != bulk_idx))
    }

    fn select_any_free_frame(&self) -> Option<usize> {
        self.frames
            .iter()
            .enumerate()
            .filter(|&(_, f)| matches!(f.state, FrameState::Free(_)))
            .min_by_key(|&(_, f)| f.freed_seq)
            .map(|(idx, _)| idx)
    }

    fn select_free_interactive_frame(&self, allow_bulk_frame: bool) -> Option<usize> {
        if self.frames.len() <= 1 {
            return self.select_any_free_frame();
        }
        let bulk_idx = self.bulk_frame_idx();
        self.frames
            .iter()
            .enumerate()
            .filter(|&(idx, f)| idx != bulk_idx && matches!(f.state, FrameState::Free(_)))
            .min_by_key(|&(_, f)| f.freed_seq)
            .map(|(idx, _)| idx)
            .or_else(|| {
                if allow_bulk_frame && matches!(self.frames[bulk_idx].state, FrameState::Free(_)) {
                    Some(bulk_idx)
                } else {
                    None
                }
            })
    }

    #[inline]
    fn has_free_bulk_frame(&self) -> bool {
        let bulk_idx = self.bulk_frame_idx();
        matches!(
            self.frames.get(bulk_idx).map(|f| &f.state),
            Some(FrameState::Free(_))
        )
    }

    fn select_free_bulk_frame(&self) -> Option<usize> {
        self.has_free_bulk_frame().then(|| self.bulk_frame_idx())
    }

    fn drain_completed_inner(&mut self, wait_oldest: bool, count_ring_full: bool) -> usize {
        if !self.has_in_flight() {
            return 0;
        }
        let mut drained = 0usize;
        let now = Instant::now();
        let unhealthy = !self.gpu.health.is_healthy();

        // Pass 1: drain every frame that is already ready, expired, or unhealthy.
        for frame_idx in 0..self.frames.len() {
            let ready_info = match &self.frames[frame_idx].state {
                FrameState::Mapping { batch, .. } => {
                    let is_ready = batch.ready.load(Ordering::Acquire);
                    let expired = now >= batch.deadline;
                    let remaining = batch.deadline.saturating_duration_since(now);
                    (is_ready || expired || unhealthy).then_some(remaining)
                }
                FrameState::Free(_) => None,
            };
            if let Some(remaining) = ready_info {
                Self::finish_mapping_frame(
                    &self.gpu.device,
                    &mut self.frames[frame_idx],
                    remaining,
                    &self.gpu.health,
                    &self.telemetry,
                );
                self.frames[frame_idx].freed_seq = self.next_free_seq;
                self.next_free_seq += 1;
                drained += 1;
            }
        }

        // Pass 2: if caller needs a free slot (`wait_oldest`) and none drained yet, block on the
        // frame with the earliest deadline.
        if drained == 0 && wait_oldest {
            let earliest = self
                .frames
                .iter()
                .enumerate()
                .filter_map(|(idx, f)| match &f.state {
                    FrameState::Mapping { batch, .. } => Some((idx, batch.deadline)),
                    FrameState::Free(_) => None,
                })
                .min_by_key(|&(_, dl)| dl);
            if let Some((frame_idx, deadline)) = earliest {
                if count_ring_full && !self.has_free_frame() {
                    self.telemetry
                        .ring_full_waits
                        .fetch_add(1, Ordering::Relaxed);
                }
                let remaining = deadline.saturating_duration_since(Instant::now());
                Self::finish_mapping_frame(
                    &self.gpu.device,
                    &mut self.frames[frame_idx],
                    remaining,
                    &self.gpu.health,
                    &self.telemetry,
                );
                self.frames[frame_idx].freed_seq = self.next_free_seq;
                self.next_free_seq += 1;
                drained += 1;
            }
        }
        drained
    }
}

/// Thread-safe heterogeneous GPU command-buffer micro-batcher.
///
/// Concurrent callers submit independent `CoalescedJob`s and await their individual results;
/// the background GPU worker packs whatever jobs arrive concurrently into a single command
/// encoder, single `queue.submit()`, and single `device.poll(Wait)`.
pub struct GpuCoalescer {
    tx: Option<mpsc::Sender<CoalescerMsg>>,
    worker: Option<JoinHandle<()>>,
    health: Arc<GpuHealth>,
    batches_submitted: Arc<AtomicU64>,
    jobs_executed: Arc<AtomicU64>,
    max_batch_seen: Arc<AtomicUsize>,
    pending_count: Arc<AtomicUsize>,
    telemetry: Arc<CoalescerTelemetry>,
    max_pending: usize,
    ring_depth: usize,
    window: Duration,
    max_frame_staging_bytes: u64,
    max_slot_storage_bytes: u64,
    jpeg_pipeline: Arc<JpegDctPipeline>,
    stats_pipeline: Arc<StatsPipeline>,
}

impl std::fmt::Debug for GpuCoalescer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuCoalescer")
            .field("batches_submitted", &self.batches_submitted.load(Ordering::Relaxed))
            .field("jobs_executed", &self.jobs_executed.load(Ordering::Relaxed))
            .field("max_batch_seen", &self.max_batch_seen.load(Ordering::Relaxed))
            .field("pending_count", &self.pending_count.load(Ordering::Relaxed))
            .field("max_pending", &self.max_pending)
            .finish_non_exhaustive()
    }
}

impl GpuCoalescer {
    /// Spawn a new heterogeneous GPU coalescer for `ctx`.
    ///
    /// `coalesce_window_us` controls the maximum time the worker waits to scoop concurrent burst
    /// arrivals before submitting (overridable via `COGZILLA_GPU_COALESCE_US`). When idle
    /// (`pending_count == 0` and no recent burst), isolated requests dispatch with **0 µs** wait.
    pub fn new(ctx: &GpuContext, max_batch: usize, coalesce_window_us: u64) -> Self {
        let jpeg_pipeline = Arc::new(JpegDctPipeline::new(&ctx.device));
        let stats_pipeline = Arc::new(StatsPipeline::new(&ctx.device));
        Self::with_shared_pipelines(
            ctx,
            max_batch,
            coalesce_window_us,
            jpeg_pipeline,
            stats_pipeline,
        )
    }

    /// Spawn a new heterogeneous GPU coalescer reusing precompiled [`JpegDctPipeline`] and
    /// [`StatsPipeline`] handles (shared with standalone [`crate::GpuJpegEncoder`] and
    /// [`crate::GpuStatsReducer`] so each WGSL shader is compiled once at startup).
    pub fn with_shared_pipelines(
        ctx: &GpuContext,
        max_batch: usize,
        coalesce_window_us: u64,
        jpeg_pipeline: Arc<JpegDctPipeline>,
        stats_pipeline: Arc<StatsPipeline>,
    ) -> Self {
        let max_batch = max_batch.clamp(1, 64);
        let env_us = std::env::var("COGZILLA_GPU_COALESCE_US")
            .ok()
            .and_then(|v| v.parse::<u64>().ok());
        let window = Duration::from_micros(env_us.unwrap_or(coalesce_window_us));
        let default_depth = if ctx.info.unified_memory { 2 } else { 3 };
        let ring_depth = std::env::var("COGZILLA_GPU_RING_DEPTH")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(default_depth)
            .clamp(1, 4);

        let max_pending = std::env::var("COGZILLA_GPU_MAX_QUEUED")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(4096)
            .max(max_batch);
        let limits = ctx.device.limits();
        let max_slot_storage_bytes =
            (limits.max_storage_buffer_binding_size as u64).min(limits.max_buffer_size);
        // Cap per-batch staging buffer at half of max_buffer_size (max 256 MiB) so coalescing
        // multiple large 4096² bboxes can never exceed `Device::limits().max_buffer_size`.
        let max_frame_staging_bytes = (limits.max_buffer_size / 2).min(256 * 1024 * 1024);

        let (tx, rx) = mpsc::channel::<CoalescerMsg>();
        let batches_submitted = Arc::new(AtomicU64::new(0));
        let jobs_executed = Arc::new(AtomicU64::new(0));
        let max_batch_seen = Arc::new(AtomicUsize::new(0));
        let pending_count = Arc::new(AtomicUsize::new(0));

        let b_stat = Arc::clone(&batches_submitted);
        let j_stat = Arc::clone(&jobs_executed);
        let m_stat = Arc::clone(&max_batch_seen);
        let p_stat = Arc::clone(&pending_count);

        let mut state = WorkerState::with_shared_pipelines(
            ctx,
            ring_depth,
            Arc::clone(&jpeg_pipeline),
            Arc::clone(&stats_pipeline),
        );
        state.wake_tx = Some(tx.clone());
        let telemetry = Arc::clone(&state.telemetry);
        let w_telemetry = Arc::clone(&telemetry);
        #[allow(clippy::expect_used)]
        let worker = std::thread::Builder::new()
            .name("cogzilla-gpu-coalescer".into())
            .spawn(move || {
                let mut batch: Vec<PendingRequest> = Vec::with_capacity(max_batch);
                let mut interactive_q: VecDeque<PendingRequest> = VecDeque::new();
                let mut bulk_q: VecDeque<PendingRequest> = VecDeque::new();
                let mut interactive_streak: usize = 0;
                let mut last_interactive_at: Option<Instant> = None;
                let mut in_burst = false;
                let mut disconnected = false;

                let enqueue_live = |interactive_q: &mut VecDeque<PendingRequest>,
                                    bulk_q: &mut VecDeque<PendingRequest>,
                                    last_interactive_at: &mut Option<Instant>,
                                    req: PendingRequest| {
                    if req.is_cancelled() {
                        w_telemetry
                            .cancelled_before_submit
                            .fetch_add(1, Ordering::Relaxed);
                        (req.reply)(Err(GpuError::BufferMap("cancelled".into())));
                        return;
                    }
                    let (req_bytes, _) = req.job.estimated_staging_and_slot_bytes();
                    if req_bytes >= WorkerState::BULK_STAGING_THRESHOLD_BYTES {
                        bulk_q.push_back(req);
                    } else {
                        *last_interactive_at = Some(Instant::now());
                        interactive_q.push_back(req);
                    }
                };

                let max_ingress_per_pass = max_batch.saturating_mul(4).max(64);
                loop {
                    // 1. Always harvest any GPU frames that have already finished (non-blocking)
                    //    and drain a bounded ingress batch into interactive vs bulk queues so a
                    //    flood of cancelled arrivals can never starve GPU dispatch.
                    state.drain_completed(false);
                    for _ in 0..max_ingress_per_pass {
                        match rx.try_recv() {
                            Ok(CoalescerMsg::Job(req)) => {
                                enqueue_live(
                                    &mut interactive_q,
                                    &mut bulk_q,
                                    &mut last_interactive_at,
                                    *req,
                                );
                            }
                            Ok(CoalescerMsg::FrameDone) => {
                                state.drain_completed(false);
                            }
                            Ok(CoalescerMsg::Shutdown) | Err(mpsc::TryRecvError::Disconnected) => {
                                disconnected = true;
                                break;
                            }
                            Err(mpsc::TryRecvError::Empty) => break,
                        }
                    }

                    // 2. Decide whether to dispatch an interactive batch or a bulk batch.
                    //    When interactive traffic is active (seen within 5 ms), bulk stays on its
                    //    1 dedicated ring frame with 1 job/frame so interactive tiles keep low p99.
                    //    Under pure bulk traffic (no interactive jobs in the last 5 ms), bulk can
                    //    use all free ring frames and batch up to `max_frame_staging_bytes`.
                    let interactive_active = !interactive_q.is_empty()
                        || last_interactive_at
                            .is_some_and(|t| t.elapsed() < Duration::from_millis(5));
                    let can_interactive = !interactive_q.is_empty()
                        && state.has_free_interactive_frame(bulk_q.is_empty());
                    let can_bulk = !bulk_q.is_empty()
                        && if interactive_active {
                            state.has_free_bulk_frame()
                        } else {
                            state.has_free_frame()
                        };

                    if !can_interactive && !can_bulk {
                        if disconnected && interactive_q.is_empty() && bulk_q.is_empty() {
                            break;
                        }
                        if !state.has_in_flight() {
                            // Idle: wait for the next incoming job or shutdown.
                            match rx.recv() {
                                Ok(CoalescerMsg::Job(req)) => {
                                    enqueue_live(
                                        &mut interactive_q,
                                        &mut bulk_q,
                                        &mut last_interactive_at,
                                        *req,
                                    );
                                }
                                Ok(CoalescerMsg::FrameDone) => {}
                                Ok(CoalescerMsg::Shutdown) | Err(_) => {
                                    disconnected = true;
                                }
                            }
                        } else {
                            // Frames are in flight. Wait on `rx` for EITHER `FrameDone` (from the
                            // first GPU frame to finish!) OR a new interactive job arrival so an
                            // interactive tile arriving while an interactive frame is free never
                            // blocks behind an in-flight bulk frame.
                            if !state.has_free_frame()
                                && (!interactive_q.is_empty() || !bulk_q.is_empty())
                            {
                                w_telemetry.ring_full_waits.fetch_add(1, Ordering::Relaxed);
                            }
                            match rx.recv_timeout(state.next_deadline_wait()) {
                                Ok(CoalescerMsg::Job(req)) => {
                                    enqueue_live(
                                        &mut interactive_q,
                                        &mut bulk_q,
                                        &mut last_interactive_at,
                                        *req,
                                    );
                                }
                                Ok(CoalescerMsg::FrameDone) => {
                                    state.drain_completed(false);
                                }
                                Ok(CoalescerMsg::Shutdown)
                                | Err(mpsc::RecvTimeoutError::Disconnected) => {
                                    disconnected = true;
                                    state.drain_completed(true);
                                }
                                Err(mpsc::RecvTimeoutError::Timeout) => {
                                    state.drain_completed(false);
                                }
                            }
                        }
                        continue;
                    }

                    batch.clear();
                    let run_interactive =
                        can_interactive && (!can_bulk || interactive_streak < 4);

                    let frame_idx = if run_interactive {
                        let mut batch_staging_bytes: u64 = 0;
                        let mut split_hit = false;
                        while batch.len() < max_batch {
                            let Some(req) = interactive_q.pop_front() else {
                                break;
                            };
                            if req.is_cancelled() {
                                w_telemetry
                                    .cancelled_before_submit
                                    .fetch_add(1, Ordering::Relaxed);
                                (req.reply)(Err(GpuError::BufferMap("cancelled".into())));
                                continue;
                            }
                            let (req_bytes, _) = req.job.estimated_staging_and_slot_bytes();
                            if !batch.is_empty()
                                && batch_staging_bytes.saturating_add(req_bytes)
                                    > max_frame_staging_bytes
                            {
                                w_telemetry.staging_splits.fetch_add(1, Ordering::Relaxed);
                                interactive_q.push_front(req);
                                split_hit = true;
                                break;
                            }
                            batch_staging_bytes = batch_staging_bytes.saturating_add(req_bytes);
                            batch.push(req);
                        }

                        // Adaptive coalescing window for interactive batches only.
                        let active_waiters = p_stat.load(Ordering::Acquire);
                        if !batch.is_empty()
                            && !disconnected
                            && !split_hit
                            && !window.is_zero()
                            && batch.len() < max_batch
                            && batch_staging_bytes < max_frame_staging_bytes
                            && (batch.len() > 1 || active_waiters > 1 || in_burst)
                        {
                            let deadline = Instant::now() + window;
                            while batch.len() < max_batch && !split_hit {
                                if state.has_in_flight() {
                                    state.drain_completed(false);
                                }
                                let now = Instant::now();
                                if now >= deadline {
                                    break;
                                }
                                let slice_wait = (deadline - now).min(Duration::from_micros(100));
                                match rx.recv_timeout(slice_wait) {
                                    Ok(CoalescerMsg::Job(next)) => {
                                        let req = *next;
                                        if req.is_cancelled() {
                                            w_telemetry
                                                .cancelled_before_submit
                                                .fetch_add(1, Ordering::Relaxed);
                                            (req.reply)(Err(GpuError::BufferMap(
                                                "cancelled".into(),
                                            )));
                                            continue;
                                        }
                                        let (req_bytes, _) =
                                            req.job.estimated_staging_and_slot_bytes();
                                        if req_bytes >= WorkerState::BULK_STAGING_THRESHOLD_BYTES {
                                            bulk_q.push_back(req);
                                        } else if batch_staging_bytes.saturating_add(req_bytes)
                                            > max_frame_staging_bytes
                                        {
                                            w_telemetry
                                                .staging_splits
                                                .fetch_add(1, Ordering::Relaxed);
                                            interactive_q.push_front(req);
                                            split_hit = true;
                                        } else {
                                            batch_staging_bytes =
                                                batch_staging_bytes.saturating_add(req_bytes);
                                            batch.push(req);
                                        }
                                    }
                                    Ok(CoalescerMsg::FrameDone) => {
                                        state.drain_completed(false);
                                    }
                                    Ok(CoalescerMsg::Shutdown)
                                    | Err(mpsc::RecvTimeoutError::Disconnected) => {
                                        disconnected = true;
                                        break;
                                    }
                                    Err(mpsc::RecvTimeoutError::Timeout) => {
                                        if Instant::now() >= deadline {
                                            break;
                                        }
                                    }
                                }
                            }
                        }

                        if batch.is_empty() {
                            continue;
                        }
                        interactive_streak = interactive_streak.saturating_add(1);
                        let Some(idx) = state.select_free_interactive_frame(bulk_q.is_empty())
                        else {
                            // Unreachable because `can_interactive` was true, but stay safe.
                            while let Some(r) = batch.pop() {
                                interactive_q.push_front(r);
                            }
                            continue;
                        };
                        idx
                    } else {
                        // Bulk dispatch: when interactive traffic is active, cap at 1 bulk job on
                        // the dedicated bulk ring frame; when pure bulk (no interactive traffic),
                        // batch up to `max_frame_staging_bytes` across all free ring frames.
                        let mut bulk_staging_bytes: u64 = 0;
                        let bulk_limit = if interactive_active { 1 } else { max_batch };
                        while batch.len() < bulk_limit {
                            let Some(req) = bulk_q.pop_front() else {
                                break;
                            };
                            if req.is_cancelled() {
                                w_telemetry
                                    .cancelled_before_submit
                                    .fetch_add(1, Ordering::Relaxed);
                                (req.reply)(Err(GpuError::BufferMap("cancelled".into())));
                                continue;
                            }
                            let (req_bytes, _) = req.job.estimated_staging_and_slot_bytes();
                            if !batch.is_empty()
                                && bulk_staging_bytes.saturating_add(req_bytes)
                                    > max_frame_staging_bytes
                            {
                                w_telemetry.staging_splits.fetch_add(1, Ordering::Relaxed);
                                bulk_q.push_front(req);
                                break;
                            }
                            bulk_staging_bytes = bulk_staging_bytes.saturating_add(req_bytes);
                            batch.push(req);
                        }
                        if batch.is_empty() {
                            continue;
                        }
                        interactive_streak = 0;
                        let frame_opt = if interactive_active {
                            state.select_free_bulk_frame()
                        } else {
                            state
                                .select_free_bulk_frame()
                                .or_else(|| state.select_any_free_frame())
                        };
                        let Some(idx) = frame_opt else {
                            while let Some(r) = batch.pop() {
                                bulk_q.push_front(r);
                            }
                            continue;
                        };
                        idx
                    };

                    let k = batch.len();
                    in_burst = run_interactive && k > 1;
                    b_stat.fetch_add(1, Ordering::Relaxed);
                    j_stat.fetch_add(k as u64, Ordering::Relaxed);
                    m_stat.fetch_max(k, Ordering::Relaxed);

                    let to_run = std::mem::take(&mut batch);
                    if !state.submit_batch(frame_idx, to_run) {
                        state.frames[frame_idx].freed_seq = state.next_free_seq;
                        state.next_free_seq += 1;
                    }
                    // For ring_depth == 1 (synchronous A/B baseline), complete immediately.
                    if ring_depth == 1 {
                        state.drain_completed(true);
                    }
                }
                while state.has_in_flight() {
                    state.drain_completed(true);
                }
            })
            .expect("invariant: OS can spawn cogzilla-gpu-coalescer worker thread");

        let health = ctx.health_handle();
        Self {
            tx: Some(tx),
            worker: Some(worker),
            health,
            batches_submitted,
            jobs_executed,
            max_batch_seen,
            pending_count,
            telemetry,
            max_pending,
            ring_depth,
            window,
            max_frame_staging_bytes,
            max_slot_storage_bytes,
            jpeg_pipeline,
            stats_pipeline,
        }
    }

    /// Shared handle to the compiled JPEG DCT pipeline used by fused `CoalescedPostPass::Jpeg` passes.
    #[inline]
    pub fn jpeg_pipeline(&self) -> &Arc<JpegDctPipeline> {
        &self.jpeg_pipeline
    }

    /// Shared handle to the compiled statistics pipelines used by fused `CoalescedPostPass::Stats` passes.
    #[inline]
    pub fn stats_pipeline(&self) -> &Arc<StatsPipeline> {
        &self.stats_pipeline
    }

    /// Submit a job asynchronously with a completion callback (non-blocking — ideal for
    /// Tokio `oneshot::Sender` so async HTTP handlers never block worker threads while
    /// waiting for the coalesced GPU command buffer).
    pub fn submit_with_callback(
        &self,
        job: impl Into<CoalescedSubmission>,
        on_done: impl FnOnce(Result<Vec<u8>, GpuError>) + Send + 'static,
    ) -> Result<(), GpuError> {
        self.submit_inner(job.into(), None, on_done)
    }

    /// Submit a cancellable job asynchronously. If `cancelled` becomes `true` before the worker
    /// encodes the job into a GPU command buffer (e.g. an HTTP client disconnected or timed out),
    /// the job is discarded immediately without consuming GPU work.
    pub fn submit_cancellable(
        &self,
        job: impl Into<CoalescedSubmission>,
        cancelled: Arc<std::sync::atomic::AtomicBool>,
        on_done: impl FnOnce(Result<Vec<u8>, GpuError>) + Send + 'static,
    ) -> Result<(), GpuError> {
        self.submit_inner(job.into(), Some(cancelled), on_done)
    }

    fn submit_inner(
        &self,
        job: CoalescedSubmission,
        cancelled: Option<Arc<std::sync::atomic::AtomicBool>>,
        on_done: impl FnOnce(Result<Vec<u8>, GpuError>) + Send + 'static,
    ) -> Result<(), GpuError> {
        if let Err(e) = self.health.check() {
            self.telemetry
                .record_rejection(CoalescerRejectionReason::Unhealthy);
            return Err(e);
        }
        let Some(ref tx) = self.tx else {
            self.telemetry
                .record_rejection(CoalescerRejectionReason::WorkerUnavailable);
            return Err(GpuError::BufferMap("coalescer shut down".into()));
        };
        let (staging_bytes, slot_bytes) = job.estimated_staging_and_slot_bytes();
        if staging_bytes > self.max_frame_staging_bytes || slot_bytes > self.max_slot_storage_bytes
        {
            self.telemetry
                .record_rejection(CoalescerRejectionReason::AdapterBufferLimit);
            return Err(GpuError::InvalidDimensions(format!(
                "coalesced job output ({staging_bytes} B staging / {slot_bytes} B slot) exceeds adapter buffer limit"
            )));
        }
        let Some(mut permit) = PendingPermit::try_acquire(&self.pending_count, self.max_pending)
        else {
            self.telemetry
                .record_rejection(CoalescerRejectionReason::QueueFull);
            return Err(GpuError::BufferMap("coalescer queue full".into()));
        };
        let send_res = tx.send(CoalescerMsg::Job(Box::new(PendingRequest {
            job,
            reply: Box::new(move |res| {
                // Release permit BEFORE invoking `on_done` so reentrant submissions succeed.
                permit.release();
                on_done(res);
            }),
            cancelled,
            enqueued_at: Instant::now(),
        })));
        if send_res.is_err() {
            // `PendingRequest` (and `permit` inside its closure) was dropped on send failure,
            // automatically releasing the permit exactly once.
            self.telemetry
                .record_rejection(CoalescerRejectionReason::WorkerUnavailable);
            return Err(GpuError::BufferMap("coalescer worker exited".into()));
        }
        Ok(())
    }

    /// Submit a job and wait synchronously for its result. Concurrent callers across threads
    /// are automatically packed into shared GPU command buffers.
    pub fn submit(&self, job: impl Into<CoalescedSubmission>) -> Result<Vec<u8>, GpuError> {
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        self.submit_with_callback(job, move |res| {
            let _ = reply_tx.send(res);
        })?;
        reply_rx
            .recv()
            .map_err(|e| GpuError::BufferMap(format!("coalescer reply dropped: {e}")))?
    }

    pub fn stats(&self) -> CoalescerStats {
        CoalescerStats {
            batches_submitted: self.batches_submitted.load(Ordering::Relaxed),
            jobs_executed: self.jobs_executed.load(Ordering::Relaxed),
            max_batch_seen: self.max_batch_seen.load(Ordering::Relaxed),
        }
    }

    /// Lock-free snapshot of coalescer histograms, lifecycle counters, and gauges.
    pub fn telemetry_snapshot(&self) -> CoalescerTelemetrySnapshot {
        CoalescerTelemetrySnapshot {
            batch_size: self.telemetry.batch_size.snapshot(),
            queue_wait_us: self.telemetry.queue_wait_us.snapshot(),
            readback_us: self.telemetry.readback_us.snapshot(),
            cancelled_before_submit: self
                .telemetry
                .cancelled_before_submit
                .load(Ordering::Relaxed),
            rejections: std::array::from_fn(|i| {
                self.telemetry.rejections[i].load(Ordering::Relaxed)
            }),
            staging_splits: self.telemetry.staging_splits.load(Ordering::Relaxed),
            ring_full_waits: self.telemetry.ring_full_waits.load(Ordering::Relaxed),
            staging_events: std::array::from_fn(|i| {
                self.telemetry.staging_events[i].load(Ordering::Relaxed)
            }),
            readback_failures: std::array::from_fn(|i| {
                self.telemetry.readback_failures[i].load(Ordering::Relaxed)
            }),
            pending_jobs: self.pending_count.load(Ordering::Relaxed),
            pending_limit_jobs: self.max_pending,
            ring_depth: self.ring_depth,
            ring_in_flight: self.telemetry.ring_in_flight.load(Ordering::Relaxed),
            staging_bytes: self.telemetry.staging_bytes.load(Ordering::Relaxed),
            staging_peak_bytes: self.telemetry.staging_peak_bytes.load(Ordering::Relaxed),
            batch_staging_limit_bytes: self.max_frame_staging_bytes,
            window_seconds: self.window.as_secs_f64(),
        }
    }
}

impl Drop for GpuCoalescer {
    fn drop(&mut self) {
        if let Some(tx) = self.tx.take() {
            let _ = tx.send(CoalescerMsg::Shutdown);
        }
        if let Some(h) = self.worker.take()
            && h.thread().id() != std::thread::current().id()
        {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
crate::layout_reflection_tests::private_layout_tests!(coalesce);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::colormap::pack_rgb_lut;

    #[test]
    fn heterogeneous_concurrent_burst_coalesces_and_matches_serial() {
        let Some(ctx) = crate::context::test_gpu_context("heterogeneous_concurrent_burst_coalesces_and_matches_serial") else {
            return;
        };

        // Two distinct slabs (simulating 2 different COGs)
        let make_slab = |phase: f32| {
            let w = 256usize;
            let h = 256usize;
            let mut data = vec![0.0f32; w * h];
            for y in 0..h {
                for x in 0..w {
                    data[y * w + x] = 500.0
                        + 300.0 * (x as f32 * 0.04 + phase).sin()
                        + 200.0 * (y as f32 * 0.05 - phase).cos();
                }
            }
            Arc::new(GpuSlab::upload(&ctx.device, &data, w as u32, h as u32, w as u32).unwrap())
        };
        let slab_a = make_slab(0.0);
        let slab_b = make_slab(1.3);

        let n = 128usize;
        let u: Vec<f32> = (0..n).map(|i| 8.0 + (i as f32 / n as f32) * 238.0).collect();
        let v: Vec<f32> = (0..n).map(|i| 8.0 + (i as f32 / n as f32) * 238.0).collect();
        let lut = cogzilla_kernel::ColormapName::Viridis.lut();
        let lut_u32 = pack_rgb_lut(&lut.rgb);

        let serial_coalescer = GpuCoalescer::new(&ctx, 1, 0);
        // Serial ground truth for 3 distinct job types
        let ref_cm = serial_coalescer
            .submit(CoalescedJob::Colormap {
                slab: Arc::clone(&slab_a),
                plan: OwnedCoordPlan::Separable1D {
                    u: u.clone(),
                    v: v.clone(),
                },
                mode: GpuColormapMode::Lanczos3,
                rescale_min: 0.0,
                rescale_max: 1200.0,
                lut_u32,
                output: CoalescedOutput::IndexedU8,
            })
            .unwrap();
        let ref_f32 = serial_coalescer
            .submit(CoalescedJob::Colormap {
                slab: Arc::clone(&slab_b),
                plan: OwnedCoordPlan::Separable1D {
                    u: u.clone(),
                    v: v.clone(),
                },
                mode: GpuColormapMode::Lanczos3,
                rescale_min: 0.0,
                rescale_max: 1.0,
                lut_u32: [0u32; 256],
                output: CoalescedOutput::RawF32,
            })
            .unwrap();
        let ref_dem = serial_coalescer
            .submit(CoalescedJob::Terrain {
                slab: Arc::clone(&slab_a),
                plan: OwnedCoordPlan::Separable1D {
                    u: u.clone(),
                    v: v.clone(),
                },
                mode: GpuColormapMode::Lanczos3,
                alg: DemAlgorithm::Hillshade {
                    azimuth_deg: 315.0,
                    altitude_deg: 45.0,
                    z_factor: 1.0,
                },
                pixel_size_x_m: 30.0,
                pixel_size_y_m: 30.0,
                rescale_min: 0.0,
                rescale_max: 255.0,
                lut_u32,
                formula: None,
                output: CoalescedOutput::Rgba8,
            })
            .unwrap();

        let coalescer = Arc::new(GpuCoalescer::new(&ctx, 32, 1000));
        let barrier = Arc::new(std::sync::Barrier::new(12));
        let mut handles = Vec::new();
        for i in 0..12usize {
            let c = Arc::clone(&coalescer);
            let b = Arc::clone(&barrier);
            let sa = Arc::clone(&slab_a);
            let sb = Arc::clone(&slab_b);
            let uu = u.clone();
            let vv = v.clone();
            handles.push(std::thread::spawn(move || {
                b.wait();
                let job = match i % 3 {
                    0 => CoalescedJob::Colormap {
                        slab: sa,
                        plan: OwnedCoordPlan::Separable1D { u: uu, v: vv },
                        mode: GpuColormapMode::Lanczos3,
                        rescale_min: 0.0,
                        rescale_max: 1200.0,
                        lut_u32,
                        output: CoalescedOutput::IndexedU8,
                    },
                    1 => CoalescedJob::Colormap {
                        slab: sb,
                        plan: OwnedCoordPlan::Separable1D { u: uu, v: vv },
                        mode: GpuColormapMode::Lanczos3,
                        rescale_min: 0.0,
                        rescale_max: 1200.0,
                        lut_u32,
                        output: CoalescedOutput::RawF32,
                    },
                    _ => CoalescedJob::Terrain {
                        slab: sa,
                        plan: OwnedCoordPlan::Separable1D { u: uu, v: vv },
                        mode: GpuColormapMode::Lanczos3,
                        alg: DemAlgorithm::Hillshade {
                            azimuth_deg: 315.0,
                            altitude_deg: 45.0,
                            z_factor: 1.0,
                        },
                        pixel_size_x_m: 30.0,
                        pixel_size_y_m: 30.0,
                        rescale_min: 0.0,
                        rescale_max: 255.0,
                        lut_u32,
                        formula: None,
                        output: CoalescedOutput::Rgba8,
                    },
                };
                (i % 3, c.submit(job).unwrap())
            }));
        }

        for h in handles {
            let (kind, out) = h.join().unwrap();
            match kind {
                0 => assert_eq!(out, ref_cm, "coalesced IndexedU8 must be bit-identical"),
                1 => assert_eq!(out, ref_f32, "coalesced RawF32 must be bit-identical"),
                _ => assert_eq!(out, ref_dem, "coalesced DEM Hillshade must be bit-identical"),
            }
        }
        let st = coalescer.stats();
        assert_eq!(st.jobs_executed, 12);
        assert!(
            st.batches_submitted < 12 && st.max_batch_seen >= 2,
            "expected coalescing across 12 concurrent threads, got {st:?}"
        );
    }

    #[test]
    fn five_family_multiband_burst_matches_serial() {
        let Some(ctx) = crate::context::test_gpu_context("five_family_multiband_burst_matches_serial") else {
            return;
        };

        let w = 128u32;
        let h = 128u32;
        let b0: Vec<f32> = (0..(w * h))
            .map(|i| 0.05 + ((i % w) as f32 * 0.008) + ((i / w) as f32 * 0.004))
            .collect();
        let b1: Vec<f32> = (0..(w * h))
            .map(|i| 0.02 + ((i % w) as f32 * 0.003) + ((i / w) as f32 * 0.006))
            .collect();
        let b2: Vec<f32> = (0..(w * h))
            .map(|i| 0.01 + (((i % w) ^ (i / w)) as f32 * 0.005))
            .collect();

        let single_slab = Arc::new(GpuSlab::upload(&ctx.device, &b0, w, h, w).unwrap());
        let mb3_slab = Arc::new(
            GpuMultiBandSlab::upload_bands(
                &ctx.device,
                &[b0.as_slice(), b1.as_slice(), b2.as_slice()],
                w,
                h,
                w,
            )
            .unwrap(),
        );
        let sar2_slab = Arc::new(
            GpuMultiBandSlab::upload_bands(&ctx.device, &[b0.as_slice(), b1.as_slice()], w, h, w)
                .unwrap(),
        );

        let n = 64usize;
        let u: Vec<f32> = (0..n).map(|i| 4.0 + i as f32 * 1.8).collect();
        let v: Vec<f32> = (0..n).map(|i| 4.0 + i as f32 * 1.8).collect();
        let mut lut_rgb = [[0u8; 3]; 256];
        for i in 0..256 {
            lut_rgb[i] = [i as u8, (255 - i) as u8, ((i * 3) & 255) as u8];
        }
        let lut_u32 = pack_rgb_lut(&lut_rgb);

        // NDVI = (b0 - b1) / (b0 + b1)
        let ndvi_instrs = vec![
            GpuInstr::load_band(0),
            GpuInstr::load_band(1),
            GpuInstr::op(cogzilla_kernel::expr_vm::Op::Sub.wire_opcode().unwrap()),
            GpuInstr::load_band(0),
            GpuInstr::load_band(1),
            GpuInstr::op(cogzilla_kernel::expr_vm::Op::Add.wire_opcode().unwrap()),
            GpuInstr::op(cogzilla_kernel::expr_vm::Op::Div.wire_opcode().unwrap()),
        ];
        let formula = GpuColorFormula::from_gamma_sigmoidal_sat(Some(1.2), Some((6.0, 0.5)), Some(1.3));

        let serial = GpuCoalescer::new(&ctx, 1, 0);
        let plan_ref = || OwnedCoordPlan::Separable1D {
            u: u.clone(),
            v: v.clone(),
        };
        let ref_cm = serial
            .submit(CoalescedJob::Colormap {
                slab: Arc::clone(&single_slab),
                plan: plan_ref(),
                mode: GpuColormapMode::Lanczos3,
                rescale_min: 0.0,
                rescale_max: 2.0,
                lut_u32,
                output: CoalescedOutput::IndexedU8,
            })
            .unwrap();
        let ref_dem = serial
            .submit(CoalescedJob::Terrain {
                slab: Arc::clone(&single_slab),
                plan: plan_ref(),
                mode: GpuColormapMode::Cubic,
                alg: DemAlgorithm::Hillshade {
                    azimuth_deg: 315.0,
                    altitude_deg: 45.0,
                    z_factor: 1.0,
                },
                pixel_size_x_m: 30.0,
                pixel_size_y_m: 30.0,
                rescale_min: 0.0,
                rescale_max: 255.0,
                lut_u32,
                formula: None,
                output: CoalescedOutput::Rgba8,
            })
            .unwrap();
        let ref_expr = serial
            .submit(CoalescedJob::Expr {
                slab: Arc::clone(&mb3_slab),
                plan: plan_ref(),
                mode: GpuColormapMode::Lanczos3,
                instrs: ndvi_instrs.clone(),
                rescale_min: -1.0,
                rescale_max: 1.0,
                lut_u32,
                output: CoalescedOutput::IndexedU8,
            })
            .unwrap();
        let ref_rgb = serial
            .submit(CoalescedJob::Rgb {
                slab: Arc::clone(&mb3_slab),
                plan: plan_ref(),
                mode: GpuColormapMode::Lanczos3,
                rescale_min: [0.0, 0.0, 0.0],
                rescale_max: [2.0, 2.0, 2.0],
                nodata_fill: [0.0; 3],
                formula: formula.clone(),
                lupton: None,
                output: CoalescedOutput::Rgba8,
            })
            .unwrap();
        let ref_sar = serial
            .submit(CoalescedJob::SarRgb {
                slab: Arc::clone(&sar2_slab),
                plan: plan_ref(),
                mode: GpuColormapMode::Lanczos3,
                rescale_min: [-25.0, -30.0, 0.0],
                rescale_max: [0.0, -5.0, 15.0],
                formula: formula.clone(),
            })
            .unwrap();

        let coalescer = Arc::new(GpuCoalescer::new(&ctx, 32, 2000));
        let barrier = Arc::new(std::sync::Barrier::new(15));
        let mut handles = Vec::new();
        for i in 0..15usize {
            let c = Arc::clone(&coalescer);
            let b = Arc::clone(&barrier);
            let s1 = Arc::clone(&single_slab);
            let s3 = Arc::clone(&mb3_slab);
            let s2 = Arc::clone(&sar2_slab);
            let u_c = u.clone();
            let v_c = v.clone();
            let instrs = ndvi_instrs.clone();
            let form = formula.clone();
            handles.push(std::thread::spawn(move || {
                b.wait();
                let plan = OwnedCoordPlan::Separable1D { u: u_c, v: v_c };
                let job = match i % 5 {
                    0 => CoalescedJob::Colormap {
                        slab: s1,
                        plan,
                        mode: GpuColormapMode::Lanczos3,
                        rescale_min: 0.0,
                        rescale_max: 2.0,
                        lut_u32,
                        output: CoalescedOutput::IndexedU8,
                    },
                    1 => CoalescedJob::Terrain {
                        slab: s1,
                        plan,
                        mode: GpuColormapMode::Cubic,
                        alg: DemAlgorithm::Hillshade {
                            azimuth_deg: 315.0,
                            altitude_deg: 45.0,
                            z_factor: 1.0,
                        },
                        pixel_size_x_m: 30.0,
                        pixel_size_y_m: 30.0,
                        rescale_min: 0.0,
                        rescale_max: 255.0,
                        lut_u32,
                        formula: None,
                        output: CoalescedOutput::Rgba8,
                    },
                    2 => CoalescedJob::Expr {
                        slab: s3,
                        plan,
                        mode: GpuColormapMode::Lanczos3,
                        instrs,
                        rescale_min: -1.0,
                        rescale_max: 1.0,
                        lut_u32,
                        output: CoalescedOutput::IndexedU8,
                    },
                    3 => CoalescedJob::Rgb {
                        slab: s3,
                        plan,
                        mode: GpuColormapMode::Lanczos3,
                        rescale_min: [0.0, 0.0, 0.0],
                        rescale_max: [2.0, 2.0, 2.0],
                        nodata_fill: [0.0; 3],
                        formula: form,
                        lupton: None,
                        output: CoalescedOutput::Rgba8,
                    },
                    _ => CoalescedJob::SarRgb {
                        slab: s2,
                        plan,
                        mode: GpuColormapMode::Lanczos3,
                        rescale_min: [-25.0, -30.0, 0.0],
                        rescale_max: [0.0, -5.0, 15.0],
                        formula: form,
                    },
                };
                (i % 5, c.submit(job).unwrap())
            }));
        }

        for h in handles {
            let (kind, out) = h.join().unwrap();
            match kind {
                0 => assert_eq!(out, ref_cm, "Colormap mismatch"),
                1 => assert_eq!(out, ref_dem, "Terrain mismatch"),
                2 => assert_eq!(out, ref_expr, "Expr NDVI mismatch"),
                3 => assert_eq!(out, ref_rgb, "Rgb+ColorFormula mismatch"),
                _ => assert_eq!(out, ref_sar, "SarRgb+ColorFormula mismatch"),
            }
        }
        let st = coalescer.stats();
        assert_eq!(st.jobs_executed, 15);
        assert!(
            st.batches_submitted < 15 && st.max_batch_seen >= 3,
            "expected multi-family coalescing across 15 threads, got {st:?}"
        );
    }

    #[test]
    fn dem_algorithm_gpu_modes_match_terrain_wgsl() {
        let rust_cases: &[(&str, DemAlgorithm, Option<u32>)] = &[
            (
                "Hillshade",
                DemAlgorithm::Hillshade {
                    azimuth_deg: 315.0,
                    altitude_deg: 45.0,
                    z_factor: 1.0,
                },
                Some(0),
            ),
            ("Slope", DemAlgorithm::Slope { z_factor: 1.0 }, Some(1)),
            ("Aspect", DemAlgorithm::Aspect, Some(2)),
            ("Terrarium", DemAlgorithm::Terrarium { nodata_height: None }, Some(3)),
            ("TerrainRgb", DemAlgorithm::TerrainRgb { nodata_height: None }, Some(4)),
            (
                "MultidirectionalHillshade",
                DemAlgorithm::MultidirectionalHillshade {
                    altitude_deg: 30.0,
                    z_factor: 1.0,
                },
                Some(5),
            ),
            (
                "ShadedRelief",
                DemAlgorithm::ShadedRelief {
                    azimuth_deg: 315.0,
                    altitude_deg: 45.0,
                    z_factor: 1.0,
                    blend_intensity: 0.6,
                    multidirectional: false,
                    cast_shadows: false,
                    ambient_svf: 0.0,
                    shadow_radius: 32,
                    penumbra_deg: 0.53,
                },
                Some(6),
            ),
            (
                "Curvature",
                DemAlgorithm::Curvature {
                    kind: cogzilla_raster::CurvatureKind::Mean,
                    z_factor: 1.0,
                },
                Some(7),
            ),
            ("Tri", DemAlgorithm::Tri { normalize: false }, Some(8)),
            ("Roughness", DemAlgorithm::Roughness { normalize: false }, Some(9)),
            ("TpiR1", DemAlgorithm::Tpi { radius: 1, radius_m: None, normalize: false }, Some(10)),
            ("TpiR4", DemAlgorithm::Tpi { radius: 4, radius_m: None, normalize: false }, Some(15)),
            ("Svf", DemAlgorithm::Svf { radius: 32, directions: 8, z_factor: 1.0 }, Some(11)),
            (
                "Openness",
                DemAlgorithm::Openness {
                    kind: cogzilla_raster::OpennessKind::Positive,
                    radius: 32,
                    directions: 8,
                    z_factor: 1.0,
                },
                Some(12),
            ),
            (
                "Shadows",
                DemAlgorithm::Shadows {
                    azimuth_deg: 315.0,
                    altitude_deg: 25.0,
                    radius: 32,
                    z_factor: 1.0,
                    penumbra_deg: 0.53,
                },
                Some(13),
            ),
            (
                "Contours",
                DemAlgorithm::Contours {
                    increment: 100.0,
                    thickness: 1,
                    minz: 0.0,
                    maxz: 1000.0,
                },
                Some(14),
            ),
        ];
        let mut rust_modes = std::collections::BTreeSet::new();
        for &(name, alg, expected) in rust_cases {
            assert_eq!(alg.gpu_mode(), expected, "{name} gpu_mode mismatch");
            if let Some(m) = alg.gpu_mode() {
                rust_modes.insert(m);
            }
        }
        crate::wire_modes::assert_wire_modes(
            include_str!("shaders/terrain.wgsl"),
            "params.alg_mode == ",
            &rust_modes,
            "terrain.wgsl vs DemAlgorithm::gpu_mode()",
        );
    }

    #[test]
    fn unsupported_mode_returns_unsupported_distinct_from_invalid_dimensions() {
        let Some(ctx) = crate::context::test_gpu_context("unsupported_mode_returns_unsupported_distinct_from_invalid_dimensions") else {
            return;
        };
        let coalescer = GpuCoalescer::new(&ctx, 4, 200);
        let plane = vec![1.0f32; 16];
        let slab = Arc::new(
            GpuMultiBandSlab::upload_bands(&ctx.device, &[&plane, &plane, &plane], 4, 4, 4)
                .unwrap(),
        );
        let plan = OwnedCoordPlan::Separable1D {
            u: vec![0.0, 1.0, 2.0, 3.0],
            v: vec![0.0, 1.0, 2.0, 3.0],
        };

        // Unsupported mode (Rgb with IndexedU8) must return GpuError::Unsupported.
        let err = coalescer
            .submit(CoalescedJob::Rgb {
                slab: Arc::clone(&slab),
                plan,
                mode: GpuColormapMode::Nearest,
                rescale_min: [0.0; 3],
                rescale_max: [1.0; 3],
                nodata_fill: [0.0; 3],
                formula: GpuColorFormula {
                    rgb_lut: None,
                    saturation: None,
                },
                lupton: None,
                output: CoalescedOutput::IndexedU8,
            })
            .unwrap_err();
        assert!(
            matches!(err, GpuError::Unsupported(_)),
            "expected GpuError::Unsupported, got {err:?}"
        );

        // Zero output dimensions must still return GpuError::InvalidDimensions.
        let dim_err = coalescer
            .submit(CoalescedJob::Rgb {
                slab,
                plan: OwnedCoordPlan::Separable1D {
                    u: vec![],
                    v: vec![],
                },
                mode: GpuColormapMode::Nearest,
                rescale_min: [0.0; 3],
                rescale_max: [1.0; 3],
                nodata_fill: [0.0; 3],
                formula: GpuColorFormula {
                    rgb_lut: None,
                    saturation: None,
                },
                lupton: None,
                output: CoalescedOutput::Rgba8,
            })
            .unwrap_err();
        assert!(
            matches!(dim_err, GpuError::InvalidDimensions(_)),
            "expected GpuError::InvalidDimensions, got {dim_err:?}"
        );
    }

    #[test]
    fn failed_or_timed_out_map_drops_staging_buffer_so_frame_reuses_cleanly() {
        let Some(ctx) = crate::context::test_gpu_context("failed_or_timed_out_map_drops_staging_buffer_so_frame_reuses_cleanly") else {
            return;
        };
        let mut state = WorkerState::new(&ctx, 1);
        let data = vec![0.5f32; 16];
        let slab = Arc::new(GpuSlab::upload(&ctx.device, &data, 4, 4, 4).unwrap());
        let mk_req = |slab: Arc<GpuSlab>| {
            let (tx, rx) = mpsc::sync_channel(1);
            let req = PendingRequest {
                job: CoalescedJob::Colormap {
                    slab,
                    plan: OwnedCoordPlan::Separable1D {
                        u: vec![0.0, 1.0, 2.0, 3.0],
                        v: vec![0.0, 1.0, 2.0, 3.0],
                    },
                    mode: GpuColormapMode::Nearest,
                    rescale_min: 0.0,
                    rescale_max: 1.0,
                    lut_u32: [0xFF00_00FF; 256],
                    output: CoalescedOutput::Rgba8,
                }
                .into(),
                reply: Box::new(move |res| {
                    let _ = tx.send(res);
                }),
                cancelled: None,
                enqueued_at: Instant::now(),
            };
            (req, rx)
        };

        // Case 1: Simulate map timeout while the real map_async is pending/completed on frame 0.
        let (req1, rx1) = mk_req(Arc::clone(&slab));
        assert!(state.submit_batch(0, vec![req1]));
        // Poll so the real staging buffer actually becomes mapped (worst-case for reuse bug!).
        state.gpu.device.poll(wgpu::Maintain::Wait);
        // Replace map_rx with a channel whose sender stays alive so recv_timeout genuinely times out.
        let (_hold_tx, timeout_rx) = mpsc::channel();
        if let FrameState::Mapping { ref mut batch, .. } = state.frames[0].state {
            batch.map_rx = timeout_rx;
        } else {
            panic!("expected frame 0 to be Mapping");
        }
        WorkerState::finish_mapping_frame(
            &state.gpu.device,
            &mut state.frames[0],
            Duration::from_millis(5),
            &state.gpu.health,
            &state.telemetry,
        );
        let err1 = rx1.recv().unwrap().unwrap_err();
        assert!(
            matches!(err1, GpuError::BufferMap(_)),
            "expected BufferMap timeout error, got {err1:?}"
        );
        assert!(
            matches!(state.frames[0].state, FrameState::Free(None)),
            "timed-out staging buffer must be dropped (Free(None)) so frame cannot be reused while mapped"
        );
        assert_eq!(
            state.telemetry.readback_failures[ReadbackFailureReason::Timeout.index()]
                .load(Ordering::Relaxed),
            1
        );
        assert_eq!(
            state.telemetry.staging_events[StagingEvent::Discard.index()].load(Ordering::Relaxed),
            1
        );
        assert_eq!(state.telemetry.ring_in_flight.load(Ordering::Relaxed), 0);
        assert_eq!(state.telemetry.staging_bytes.load(Ordering::Relaxed), 0);

        // Reuse the exact same ring frame 0 for a new batch — must allocate a fresh staging
        // buffer and succeed without "Buffer is still mapped" / "Buffer is already mapped".
        let (req2, rx2) = mk_req(Arc::clone(&slab));
        assert!(state.submit_batch(0, vec![req2]));
        assert_eq!(state.drain_completed(true), 1);
        let bytes2 = rx2.recv().unwrap().unwrap();
        assert_eq!(bytes2.len(), 4 * 4 * 4);
        assert!(ctx.is_healthy(), "reusing frame after timeout must stay healthy");

        // Case 2: Simulate map_async callback returning Err(BufferAsyncError).
        let (req3, rx3) = mk_req(Arc::clone(&slab));
        assert!(state.submit_batch(0, vec![req3]));
        state.gpu.device.poll(wgpu::Maintain::Wait);
        let (err_tx, err_rx) = mpsc::channel();
        err_tx.send(Err(wgpu::BufferAsyncError)).unwrap();
        if let FrameState::Mapping { ref mut batch, .. } = state.frames[0].state {
            batch.map_rx = err_rx;
        } else {
            panic!("expected frame 0 to be Mapping");
        }
        WorkerState::finish_mapping_frame(
            &state.gpu.device,
            &mut state.frames[0],
            Duration::from_secs(1),
            &state.gpu.health,
            &state.telemetry,
        );
        let err3 = rx3.recv().unwrap().unwrap_err();
        assert!(
            matches!(err3, GpuError::BufferMap(_)),
            "expected BufferMap error on BufferAsyncError, got {err3:?}"
        );
        assert!(matches!(state.frames[0].state, FrameState::Free(None)));
        assert_eq!(
            state.telemetry.readback_failures[ReadbackFailureReason::MapError.index()]
                .load(Ordering::Relaxed),
            1
        );
        assert_eq!(
            state.telemetry.staging_events[StagingEvent::Discard.index()].load(Ordering::Relaxed),
            2
        );

        // Reuse frame 0 once more and verify clean output.
        let (req4, rx4) = mk_req(slab);
        assert!(state.submit_batch(0, vec![req4]));
        assert_eq!(state.drain_completed(true), 1);
        let bytes4 = rx4.recv().unwrap().unwrap();
        assert_eq!(bytes4, bytes2);
        assert!(ctx.is_healthy());
        assert_eq!(
            state.telemetry.staging_events[StagingEvent::Allocate.index()].load(Ordering::Relaxed),
            3
        );
        assert_eq!(state.telemetry.readback_us.snapshot().total_count(), 2);
        assert_eq!(state.telemetry.ring_in_flight.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn oversized_idle_decay_state_machine_resets_on_use_and_shrinks_after_threshold() {
        use crate::wgpu_util::IDLE_SHRINK_COMPLETIONS;

        let mut tracker = IdleShrinkTracker::new();
        // Non-oversized buffers never trigger shrink and keep counter at 0.
        for _ in 0..100 {
            assert!(!tracker.record_completion(false, false));
            assert_eq!(tracker.idle_completions(), 0);
        }

        // Oversized buffer counts up to IDLE_SHRINK_COMPLETIONS - 1 without shrinking.
        for expected in 1..IDLE_SHRINK_COMPLETIONS {
            assert!(!tracker.record_completion(true, false));
            assert_eq!(tracker.idle_completions(), expected);
        }

        // An oversized use resets the counter back to 0 without shrinking.
        assert!(!tracker.record_completion(true, true));
        assert_eq!(tracker.idle_completions(), 0);

        // Full idle run of IDLE_SHRINK_COMPLETIONS triggers shrink on the final frame and resets.
        for _ in 1..IDLE_SHRINK_COMPLETIONS {
            assert!(!tracker.record_completion(true, false));
        }
        assert!(tracker.record_completion(true, false));
        assert_eq!(tracker.idle_completions(), 0);
    }

    #[test]
    fn job_slot_shrinks_oversized_tpi_aux_scratch_after_idle_completions() {
        use crate::wgpu_util::IDLE_SHRINK_COMPLETIONS;

        let Some(ctx) = crate::context::test_gpu_context(
            "job_slot_shrinks_oversized_tpi_aux_scratch_after_idle_completions",
        ) else {
            return;
        };
        let mut slot = JobSlot::new(&ctx.device).expect("JobSlot::new");
        assert!(!slot.is_oversized());
        slot.ensure_aux_caps(&ctx.device, MAX_RETAINED_SLOT_AUX_WORDS + 1024)
            .expect("ensure_aux_caps grow");
        assert!(slot.is_oversized());
        assert!(slot.aux_words_cap > MAX_RETAINED_SLOT_AUX_WORDS);

        // First completion used the oversized aux buffer -> counter resets to 0.
        slot.maybe_shrink_oversized(&ctx.device);
        assert!(slot.aux_words_cap > MAX_RETAINED_SLOT_AUX_WORDS);

        for _ in 0..(IDLE_SHRINK_COMPLETIONS - 1) {
            slot.maybe_shrink_oversized(&ctx.device);
            assert!(slot.aux_words_cap > MAX_RETAINED_SLOT_AUX_WORDS);
        }
        slot.maybe_shrink_oversized(&ctx.device);
        assert_eq!(slot.aux_words_cap, 4);
        assert!(!slot.is_oversized());
    }

    #[test]
    fn lch_saturation_truncates_to_match_rio_tiler_pixel_14_66_178() {
        let Some(ctx) = crate::context::test_gpu_context(
            "lch_saturation_truncates_to_match_rio_tiler_pixel_14_66_178",
        ) else {
            return;
        };
        let coalescer = GpuCoalescer::new(&ctx, 1, 0);
        // 3-band 2x2 slab with pixel (14, 66, 178) so rescale [0, 255] maps directly to (14, 66, 178).
        let r = [14.0f32; 4];
        let g = [66.0f32; 4];
        let b = [178.0f32; 4];
        let slab = Arc::new(
            GpuMultiBandSlab::upload_bands(&ctx.device, &[&r, &g, &b], 2, 2, 2).expect("upload slab"),
        );
        let rgba = coalescer
            .submit(CoalescedJob::Rgb {
                slab,
                plan: OwnedCoordPlan::Separable1D {
                    u: vec![0.0, 1.0],
                    v: vec![0.0, 1.0],
                },
                mode: GpuColormapMode::Nearest,
                rescale_min: [0.0, 0.0, 0.0],
                rescale_max: [255.0, 255.0, 255.0],
                nodata_fill: [0.0, 0.0, 0.0],
                formula: GpuColorFormula::from_gamma_sigmoidal_sat(None, None, Some(2.0)),
                lupton: None,
                output: CoalescedOutput::Rgba8,
            })
            .expect("Rgb Saturation 2.0");
        assert_eq!(
            rgba[1], 61,
            "LCH saturation must truncate linear-to-sRGB to match rio-tiler: expected G=61 for (14,66,178)@sat=2, got ({},{},{})",
            rgba[0], rgba[1], rgba[2]
        );
    }

    #[test]
    fn coalescer_shares_immutable_jpeg_and_stats_pipelines_with_standalone_executors() {
        let Some(ctx) = crate::context::test_gpu_context(
            "coalescer_shares_immutable_jpeg_and_stats_pipelines_with_standalone_executors",
        ) else {
            return;
        };
        let jpeg_pipe = Arc::new(JpegDctPipeline::new(&ctx.device));
        let stats_pipe = Arc::new(StatsPipeline::new(&ctx.device));
        let coalescer = GpuCoalescer::with_shared_pipelines(
            &ctx,
            2,
            0,
            Arc::clone(&jpeg_pipe),
            Arc::clone(&stats_pipe),
        );
        let jpeg_enc = crate::jpeg::GpuJpegEncoder::with_pipeline(&ctx, Arc::clone(&jpeg_pipe));
        let stats_red = crate::stats::GpuStatsReducer::with_pipeline(&ctx, Arc::clone(&stats_pipe));
        assert!(Arc::ptr_eq(coalescer.jpeg_pipeline(), jpeg_enc.pipeline()));
        assert!(Arc::ptr_eq(coalescer.stats_pipeline(), stats_red.pipeline()));
    }

    #[test]
    fn owned_coord_plan_widened_scale_small_exact2d() {
        // 1×1 Exact2D must not panic and must return Some((1.0, 1.0)).
        let plan_1x1 = OwnedCoordPlan::Exact2D {
            dst_w: 1,
            dst_h: 1,
            u: vec![5.0],
            v: vec![7.0],
        };
        assert_eq!(plan_1x1.widened_scale(GpuColormapMode::Bilinear), Some((1.0, 1.0)));
        assert_eq!(plan_1x1.widened_scale(GpuColormapMode::Lanczos3), Some((1.0, 1.0)));

        // 2×2 Exact2D with 2.0x / 3.0x downsampling: mid_r = 0, mid_c = 0 -> no OOB panic.
        let plan_2x2 = OwnedCoordPlan::Exact2D {
            dst_w: 2,
            dst_h: 2,
            u: vec![0.0, 2.0, 0.0, 2.0],
            v: vec![0.0, 0.0, 3.0, 3.0],
        };
        assert_eq!(plan_2x2.widened_scale(GpuColormapMode::Bilinear), Some((2.0, 3.0)));
        assert_eq!(plan_2x2.widened_scale(GpuColormapMode::Cubic), Some((2.0, 3.0)));
        assert_eq!(plan_2x2.widened_scale(GpuColormapMode::Nearest), Some((1.0, 1.0)));

        // 2×3 and 3×2 rectangular Exact2D plans must also stay strictly in bounds.
        let plan_2x3 = OwnedCoordPlan::Exact2D {
            dst_w: 2,
            dst_h: 3,
            u: vec![0.0, 1.5, 0.0, 1.5, 0.0, 1.5],
            v: vec![0.0, 0.0, 2.5, 2.5, 5.0, 5.0],
        };
        assert_eq!(plan_2x3.widened_scale(GpuColormapMode::Lanczos3), Some((1.5, 2.5)));

        let plan_3x2 = OwnedCoordPlan::Exact2D {
            dst_w: 3,
            dst_h: 2,
            u: vec![0.0, 4.0, 8.0, 0.0, 4.0, 8.0],
            v: vec![0.0, 0.0, 0.0, 2.0, 2.0, 2.0],
        };
        assert_eq!(plan_3x2.widened_scale(GpuColormapMode::Cubic), Some((4.0, 2.0)));

        // Exact2D plan with NaN at the centre coordinate must scan for a finite probe and still
        // recover the true 2.0x downsampling scale (matching `cogzilla_kernel::exact_coord_scale`).
        let (w, h) = (8usize, 8usize);
        let mut u = vec![0.0f32; w * h];
        let mut v = vec![0.0f32; w * h];
        for r in 0..h {
            for c in 0..w {
                u[r * w + c] = (c as f32) * 2.0;
                v[r * w + c] = (r as f32) * 2.0;
            }
        }
        let mid = (h / 2) * w + (w / 2);
        u[mid] = f32::NAN;
        v[mid] = f32::NAN;
        let plan_nan_center = OwnedCoordPlan::Exact2D {
            dst_w: w,
            dst_h: h,
            u,
            v,
        };
        assert_eq!(
            plan_nan_center.widened_scale(GpuColormapMode::Bilinear),
            Some((2.0, 2.0))
        );
    }

    #[test]
    fn owned_coord_plan_widened_scale_declines_above_max_limit() {
        // Near-4.0 (4.04) snaps to 4.0 and remains eligible for GPU widened shading.
        let plan_404 = OwnedCoordPlan::Separable1D {
            u: (0..8).map(|i| i as f32 * 4.04).collect(),
            v: (0..8).map(|i| i as f32 * 4.0).collect(),
        };
        assert_eq!(plan_404.widened_scale(GpuColormapMode::Lanczos3), Some((4.0, 4.0)));

        // Anything above 4.0 after snapping (on X, Y, or both) must return None so callers fall
        // back to CPU instead of silently clamping at 4.0 in WGSL.
        let plan_x_over = OwnedCoordPlan::Separable1D {
            u: (0..8).map(|i| i as f32 * 4.1).collect(),
            v: (0..8).map(|i| i as f32 * 2.0).collect(),
        };
        for mode in [
            GpuColormapMode::Bilinear,
            GpuColormapMode::Cubic,
            GpuColormapMode::Lanczos3,
        ] {
            assert_eq!(plan_x_over.widened_scale(mode), None, "mode={mode:?} must decline >4x X");
        }
        assert_eq!(
            plan_x_over.widened_scale(GpuColormapMode::Nearest),
            Some((1.0, 1.0)),
            "Nearest never widens and must remain eligible"
        );

        let plan_y_over = OwnedCoordPlan::Separable1D {
            u: (0..8).map(|i| i as f32 * 1.0).collect(),
            v: (0..8).map(|i| i as f32 * 8.0).collect(),
        };
        assert_eq!(plan_y_over.widened_scale(GpuColormapMode::Bilinear), None);

        // Exact2D > 4.0x must also decline.
        let plan_exact_over = OwnedCoordPlan::Exact2D {
            dst_w: 2,
            dst_h: 2,
            u: vec![0.0, 6.0, 0.0, 6.0],
            v: vec![0.0, 0.0, 2.0, 2.0],
        };
        assert_eq!(plan_exact_over.widened_scale(GpuColormapMode::Cubic), None);

        // Grid2D > 4.0x must also decline.
        let mut grid_u = [0.0f32; 289];
        let mut grid_v = [0.0f32; 289];
        for r in 0..17 {
            for c in 0..17 {
                grid_u[r * 17 + c] = (c as f32) * 16.0 * 8.0; // 8x over 256px (cell_x = 16)
                grid_v[r * 17 + c] = (r as f32) * 16.0 * 2.0;
            }
        }
        let plan_grid_over = OwnedCoordPlan::Grid2D {
            dst_w: 256,
            dst_h: 256,
            grid_u,
            grid_v,
        };
        assert_eq!(plan_grid_over.widened_scale(GpuColormapMode::Lanczos3), None);
    }

    #[test]
    fn coalescer_declines_widened_scale_above_max_limit() {
        let Some(ctx) = crate::context::test_gpu_context("coalescer_declines_widened_scale_above_max_limit")
        else {
            return;
        };
        let coalescer = GpuCoalescer::new(&ctx, 4, 0);
        let slab = Arc::new(
            GpuSlab::upload(&ctx.device, &[1.0f32; 64 * 64], 64, 64, 64).expect("slab upload"),
        );
        let lut = [0xff00_00ffu32; 256];

        // 8x downsampling with Bilinear/Cubic/Lanczos3 must be rejected as Unsupported.
        for mode in [
            GpuColormapMode::Bilinear,
            GpuColormapMode::Cubic,
            GpuColormapMode::Lanczos3,
        ] {
            let err = coalescer
                .submit(CoalescedJob::Colormap {
                    slab: Arc::clone(&slab),
                    plan: OwnedCoordPlan::Separable1D {
                        u: (0..4).map(|i| i as f32 * 8.0).collect(),
                        v: (0..4).map(|i| i as f32 * 8.0).collect(),
                    },
                    mode,
                    rescale_min: 0.0,
                    rescale_max: 2.0,
                    lut_u32: lut,
                    output: CoalescedOutput::Rgba8,
                })
                .expect_err("8x widened job must decline GPU dispatch");
            assert!(
                matches!(err, GpuError::Unsupported(_)),
                "expected GpuError::Unsupported for {mode:?}, got {err:?}"
            );
        }

        // Nearest at 8x and Bilinear at 4x must still succeed on the same coalescer.
        let nearest_ok = coalescer.submit(CoalescedJob::Colormap {
            slab: Arc::clone(&slab),
            plan: OwnedCoordPlan::Separable1D {
                u: (0..4).map(|i| i as f32 * 8.0).collect(),
                v: (0..4).map(|i| i as f32 * 8.0).collect(),
            },
            mode: GpuColormapMode::Nearest,
            rescale_min: 0.0,
            rescale_max: 2.0,
            lut_u32: lut,
            output: CoalescedOutput::Rgba8,
        });
        assert!(nearest_ok.is_ok(), "Nearest at 8x must succeed: {nearest_ok:?}");

        let boundary_ok = coalescer.submit(CoalescedJob::Colormap {
            slab,
            plan: OwnedCoordPlan::Separable1D {
                u: (0..4).map(|i| i as f32 * 4.0).collect(),
                v: (0..4).map(|i| i as f32 * 4.0).collect(),
            },
            mode: GpuColormapMode::Lanczos3,
            rescale_min: 0.0,
            rescale_max: 2.0,
            lut_u32: lut,
            output: CoalescedOutput::Rgba8,
        });
        assert!(boundary_ok.is_ok(), "Lanczos3 at 4.0x must succeed: {boundary_ok:?}");
    }

    #[test]
    fn drain_completed_non_blocking_reaps_expired_stalled_frame_at_depth_2() {
        let Ok(ctx) = GpuContext::new_default() else {
            return;
        };
        let slab = Arc::new(
            GpuSlab::upload(&ctx.device, &[1.0f32; 16], 4, 4, 4).expect("slab upload"),
        );
        let mut state = WorkerState::new(&ctx, 2);
        let (tx, rx) = mpsc::channel();
        let req = PendingRequest {
            job: CoalescedJob::Colormap {
                slab,
                plan: OwnedCoordPlan::Separable1D {
                    u: vec![0.0, 1.0, 2.0, 3.0],
                    v: vec![0.0, 1.0, 2.0, 3.0],
                },
                mode: GpuColormapMode::Nearest,
                rescale_min: 0.0,
                rescale_max: 1.0,
                lut_u32: [0xFF00_00FF; 256],
                output: CoalescedOutput::Rgba8,
            }
            .into(),
            reply: Box::new(move |res| {
                let _ = tx.send(res);
            }),
            cancelled: None,
            enqueued_at: Instant::now(),
        };
        let frame_idx = state.select_any_free_frame().unwrap();
        assert!(state.submit_batch(frame_idx, vec![req]));

        // Simulate a permanently stalled frame with an already-expired deadline while another
        // ring frame is still free (so the worker only calls `drain_completed(false)`).
        let (_hold_tx, stalled_rx) = mpsc::channel();
        if let FrameState::Mapping { ref mut batch, .. } = state.frames[frame_idx].state {
            batch.map_rx = stalled_rx;
            batch.ready.store(false, Ordering::Release);
            batch.deadline = Instant::now() - Duration::from_millis(1);
        } else {
            panic!("expected frame to be Mapping");
        }

        assert_eq!(state.drain_completed(false), 1);
        assert!(!state.has_in_flight());
        assert_eq!(
            state
                .frames
                .iter()
                .filter(|f| matches!(f.state, FrameState::Free(_)))
                .count(),
            2
        );
        let err = rx.recv().unwrap().unwrap_err();
        assert!(
            matches!(err, GpuError::BufferMap(_)),
            "expected BufferMap timeout on expired stalled frame, got {err:?}"
        );
        assert!(matches!(state.frames[frame_idx].state, FrameState::Free(None)));
        assert_eq!(
            state.telemetry.readback_failures[ReadbackFailureReason::Timeout.index()]
                .load(Ordering::Relaxed),
            1
        );
        assert_eq!(
            state.telemetry.staging_events[StagingEvent::Discard.index()].load(Ordering::Relaxed),
            1
        );
        assert_eq!(state.telemetry.ring_in_flight.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn coalescer_drop_drains_in_flight_frames_without_hanging() {
        let Ok(ctx) = GpuContext::new_default() else {
            return;
        };
        let slab = Arc::new(
            GpuSlab::upload(&ctx.device, &[0.5f32; 16], 4, 4, 4).expect("slab upload"),
        );
        let coalescer = GpuCoalescer::new(&ctx, 4, 0);
        let (tx, rx) = mpsc::channel();
        coalescer
            .submit_with_callback(
                CoalescedJob::Colormap {
                    slab,
                    plan: OwnedCoordPlan::Separable1D {
                        u: vec![0.0, 1.0, 2.0, 3.0],
                        v: vec![0.0, 1.0, 2.0, 3.0],
                    },
                    mode: GpuColormapMode::Nearest,
                    rescale_min: 0.0,
                    rescale_max: 1.0,
                    lut_u32: [0xFF00_00FF; 256],
                    output: CoalescedOutput::Rgba8,
                },
                move |res| {
                    let _ = tx.send(res);
                },
            )
            .expect("submit");
        // Immediately drop the coalescer on a helper thread while the frame is in flight so
        // the 5s timeout bounds BOTH the worker join and the in-flight job reply.
        let (done_tx, done_rx) = mpsc::channel();
        std::thread::spawn(move || {
            drop(coalescer);
            let _ = done_tx.send(());
        });
        done_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("coalescer drop/join must not hang");
        let bytes = rx
            .recv_timeout(Duration::from_secs(5))
            .expect("in-flight job reply after drop")
            .expect("job succeeded");
        assert_eq!(bytes.len(), 4 * 4 * 4);
    }

    /// Empirical Oracle #8: GPU coalescer job-routing, pre-encode cancellation, out-of-order
    /// ring-frame completion, and retired slot reuse oracle.
    ///
    /// Gives every job a unique pixel pattern (including two same-family, same-size jobs) so
    /// swapped results between siblings cannot hide, sandwiches a pre-encode cancelled job into
    /// a mixed-size batch, holds frame 0 while draining frame 1 out of order, then verifies
    /// actual slot reuse and zero leaked frames on a final sentinel job.
    #[test]
    fn coalescer_unique_job_routing_cancel_out_of_order_and_slot_reuse() {
        let Some(ctx) =
            crate::context::test_gpu_context("coalescer_unique_job_routing_cancel_out_of_order_and_slot_reuse")
        else {
            return;
        };

        let make_unique_slab = |base: f32, dim: u32| -> Arc<GpuSlab> {
            let mut data = Vec::with_capacity((dim * dim) as usize);
            for r in 0..dim {
                for c in 0..dim {
                    data.push(base + (r as f32) * 10.0 + (c as f32));
                }
            }
            Arc::new(GpuSlab::upload(&ctx.device, &data, dim, dim, dim).expect("slab upload"))
        };

        let make_job_f32 = |slab: Arc<GpuSlab>, dim: usize| CoalescedJob::Colormap {
            slab,
            plan: OwnedCoordPlan::Separable1D {
                u: (0..dim).map(|i| i as f32).collect(),
                v: (0..dim).map(|i| i as f32).collect(),
            },
            mode: GpuColormapMode::Nearest,
            rescale_min: 0.0,
            rescale_max: 1.0,
            lut_u32: [0u32; 256],
            output: CoalescedOutput::RawF32,
        };

        let lut = cogzilla_kernel::ColormapName::Viridis.lut();
        let lut_u32 = pack_rgb_lut(&lut.rgb);
        let make_job_idx8 = |slab: Arc<GpuSlab>, dim: usize| CoalescedJob::Colormap {
            slab,
            plan: OwnedCoordPlan::Separable1D {
                u: (0..dim).map(|i| i as f32).collect(),
                v: (0..dim).map(|i| i as f32).collect(),
            },
            mode: GpuColormapMode::Nearest,
            rescale_min: 0.0,
            rescale_max: 1000.0,
            lut_u32,
            output: CoalescedOutput::IndexedU8,
        };

        let slab_a = make_unique_slab(100.0, 4);
        let slab_b = make_unique_slab(500.0, 4); // same family & same size (64B) as A, distinct values!
        let slab_c = make_unique_slab(200.0, 9); // odd 9x9 IndexedU8 (108B staging != 64B, tests sort + non-4-multiple padding!)
        let slab_d = make_unique_slab(900.0, 4); // cancelled pre-encode
        let slab_e = make_unique_slab(300.0, 4); // frame 1 out-of-order batch
        let slab_f = make_unique_slab(700.0, 4); // reused-slot sentinel

        // Serial ground truth for each unique job.
        let serial = GpuCoalescer::new(&ctx, 1, 0);
        let ref_a = serial.submit(make_job_f32(Arc::clone(&slab_a), 4)).unwrap();
        let ref_b = serial.submit(make_job_f32(Arc::clone(&slab_b), 4)).unwrap();
        let ref_c = serial.submit(make_job_idx8(Arc::clone(&slab_c), 9)).unwrap();
        let ref_e = serial.submit(make_job_f32(Arc::clone(&slab_e), 4)).unwrap();
        let ref_f = serial.submit(make_job_f32(Arc::clone(&slab_f), 4)).unwrap();
        assert_ne!(ref_a, ref_b, "sibling same-family jobs must have distinct outputs");

        let mut state = WorkerState::new(&ctx, 2);
        assert_eq!(
            state
                .frames
                .iter()
                .filter(|f| matches!(f.state, FrameState::Free(_)))
                .count(),
            2
        );

        let (tx_a, rx_a) = mpsc::channel();
        let (tx_b, rx_b) = mpsc::channel();
        let (tx_c, rx_c) = mpsc::channel();
        let (tx_d, rx_d) = mpsc::channel();
        let cancel_flag = Arc::new(AtomicBool::new(true));

        let batch0 = vec![
            PendingRequest {
                job: make_job_f32(slab_a, 4).into(),
                reply: Box::new(move |r| { let _ = tx_a.send(r); }),
                cancelled: None,
                enqueued_at: Instant::now(),
            },
            PendingRequest {
                job: make_job_f32(slab_d, 4).into(),
                reply: Box::new(move |r| { let _ = tx_d.send(r); }),
                cancelled: Some(cancel_flag),
                enqueued_at: Instant::now(),
            },
            PendingRequest {
                job: make_job_idx8(slab_c, 9).into(),
                reply: Box::new(move |r| { let _ = tx_c.send(r); }),
                cancelled: None,
                enqueued_at: Instant::now(),
            },
            PendingRequest {
                job: make_job_f32(slab_b, 4).into(),
                reply: Box::new(move |r| { let _ = tx_b.send(r); }),
                cancelled: None,
                enqueued_at: Instant::now(),
            },
        ];

        let frame0 = state.select_any_free_frame().unwrap();
        assert!(state.submit_batch(frame0, batch0), "batch0 must submit");

        if let FrameState::Mapping { ref batch, .. } = state.frames[frame0].state {
            assert_eq!(batch.prepared.len(), 3, "cancelled job D must not be encoded");
            let mut byte_lens: Vec<usize> = batch
                .prepared
                .iter()
                .map(|j| j.output.staging_bytes())
                .collect();
            byte_lens.sort();
            assert_eq!(byte_lens, vec![64, 64, 108], "non-uniform staging sizes (64B vs 108B)");
        } else {
            panic!("expected frame0 to be Mapping");
        }

        // Pre-encode cancelled job D must fail immediately with Cancelled (never corrupting A/B/C).
        let err_d = rx_d
            .recv_timeout(Duration::from_secs(2))
            .expect("cancelled job reply")
            .unwrap_err();
        assert!(
            matches!(err_d, GpuError::BufferMap(ref m) if m.contains("cancelled")),
            "expected BufferMap(\"cancelled\") for pre-encode cancelled job D, got {err_d:?}"
        );

        // Hold frame0's completion notification so frame1 drains FIRST (out-of-order completion).
        let (saved_ready0, real_rx0) =
            if let FrameState::Mapping { ref mut batch, .. } = state.frames[frame0].state {
                let saved = Arc::clone(&batch.ready);
                let (_dummy_tx, dummy_rx) = mpsc::channel();
                batch.ready = Arc::new(AtomicBool::new(false));
                let real_rx = std::mem::replace(&mut batch.map_rx, dummy_rx);
                (saved, real_rx)
            } else {
                panic!("expected frame0 to be Mapping");
            };

        // Submit batch1 (Job E) on frame1 while frame0 is held.
        let (tx_e, rx_e) = mpsc::channel();
        let frame1 = state.select_any_free_frame().unwrap();
        assert_ne!(frame0, frame1);
        assert!(state.submit_batch(
            frame1,
            vec![PendingRequest {
                job: make_job_f32(slab_e, 4).into(),
                reply: Box::new(move |r| { let _ = tx_e.send(r); }),
                cancelled: None,
                enqueued_at: Instant::now(),
            }],
        ));

        // Poll until frame1 drains while frame0 stays held (generous 10s budget for Lavapipe).
        let mut drained_f1 = 0usize;
        for _ in 0..2000 {
            drained_f1 += state.drain_completed(false);
            if drained_f1 > 0 {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(drained_f1, 1, "frame1 must drain out-of-order while frame0 is held");
        assert_eq!(
            rx_e.recv_timeout(Duration::from_secs(2)).unwrap().unwrap(),
            ref_e,
            "Job E on frame1 must receive its exact unique bytes"
        );
        assert!(matches!(state.frames[frame1].state, FrameState::Free(Some(_))));

        // Now restore frame0's real readiness/receiver and drain frame0.
        if let FrameState::Mapping { ref mut batch, .. } = state.frames[frame0].state {
            batch.ready = saved_ready0;
            batch.map_rx = real_rx0;
        } else {
            panic!("expected frame0 to still be Mapping");
        }
        assert_eq!(state.drain_completed(true), 1, "frame0 must drain cleanly");
        assert_eq!(
            rx_a.recv_timeout(Duration::from_secs(2)).unwrap().unwrap(),
            ref_a,
            "Job A must receive Job A's exact bytes (not sibling B)"
        );
        assert_eq!(
            rx_b.recv_timeout(Duration::from_secs(2)).unwrap().unwrap(),
            ref_b,
            "Job B must receive Job B's exact bytes (not sibling A)"
        );
        assert_eq!(
            rx_c.recv_timeout(Duration::from_secs(2)).unwrap().unwrap(),
            ref_c,
            "Job C (9x9 IndexedU8) must receive its exact bytes"
        );
        assert!(!state.has_in_flight());
        assert_eq!(
            state
                .frames
                .iter()
                .filter(|f| matches!(f.state, FrameState::Free(_)))
                .count(),
            2
        );

        // Verify FIFO free-frame rotation: frame1 drained first so it is selected first,
        // then explicitly recycle retired `frame0` for final sentinel Job F.
        assert_eq!(
            state.select_any_free_frame(),
            Some(frame1),
            "frame1 drained first and should rotate ahead of frame0"
        );
        let (tx_f, rx_f) = mpsc::channel();
        assert!(state.submit_batch(
            frame0,
            vec![PendingRequest {
                job: make_job_f32(slab_f, 4).into(),
                reply: Box::new(move |r| { let _ = tx_f.send(r); }),
                cancelled: None,
                enqueued_at: Instant::now(),
            }],
        ));
        assert_eq!(state.drain_completed(true), 1);
        assert_eq!(
            rx_f.recv_timeout(Duration::from_secs(2)).unwrap().unwrap(),
            ref_f,
            "sentinel Job F on recycled slot must receive its exact bytes"
        );
        assert!(!state.has_in_flight());
        assert_eq!(
            state
                .frames
                .iter()
                .filter(|f| matches!(f.state, FrameState::Free(_)))
                .count(),
            2,
            "zero leaked ring frames after sentinel"
        );
        assert_eq!(
            state.telemetry.cancelled_before_submit.load(Ordering::Relaxed),
            1
        );
        let batch_snap = state.telemetry.batch_size.snapshot();
        assert_eq!(batch_snap.total_count(), 3, "three actual submits (sizes 3, 1, 1)");
        assert_eq!(batch_snap.sum, 5);
        assert_eq!(state.telemetry.queue_wait_us.snapshot().total_count(), 5);
        assert_eq!(state.telemetry.readback_us.snapshot().total_count(), 3);
        assert_eq!(state.telemetry.ring_in_flight.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn coalescer_telemetry_tracks_grow_idle_shrink_peak_and_prep_failure() {
        let Some(ctx) = crate::context::test_gpu_context(
            "coalescer_telemetry_tracks_grow_idle_shrink_peak_and_prep_failure",
        ) else {
            return;
        };
        let mut state = WorkerState::new(&ctx, 1);
        let init_bytes = state.telemetry.staging_bytes.load(Ordering::Relaxed);
        assert_eq!(init_bytes, (512 * 512 * 4 * 4) as u64);

        let slab = Arc::new(GpuSlab::upload(&ctx.device, &[0.5f32; 16], 4, 4, 4).unwrap());

        // 1. Mixed batch with 1 invalid-dimension prep failure + 1 valid job:
        //    actual submitted batch_size must record 1 (prepared.len()), not 2.
        let (tx_bad, rx_bad) = mpsc::channel();
        let (tx_ok, rx_ok) = mpsc::channel();
        let bad_job = CoalescedJob::Colormap {
            slab: Arc::clone(&slab),
            plan: OwnedCoordPlan::Separable1D {
                u: vec![],
                v: vec![0.0],
            },
            mode: GpuColormapMode::Nearest,
            rescale_min: 0.0,
            rescale_max: 1.0,
            lut_u32: [0u32; 256],
            output: CoalescedOutput::Rgba8,
        };
        let small_job = |s: Arc<GpuSlab>| CoalescedJob::Colormap {
            slab: s,
            plan: OwnedCoordPlan::Separable1D {
                u: vec![0.0, 1.0, 2.0, 3.0],
                v: vec![0.0, 1.0, 2.0, 3.0],
            },
            mode: GpuColormapMode::Nearest,
            rescale_min: 0.0,
            rescale_max: 1.0,
            lut_u32: [0u32; 256],
            output: CoalescedOutput::Rgba8,
        };
        assert!(state.submit_batch(
            0,
            vec![
                PendingRequest {
                    job: bad_job.into(),
                    reply: Box::new(move |r| {
                        let _ = tx_bad.send(r);
                    }),
                    cancelled: None,
                    enqueued_at: Instant::now(),
                },
                PendingRequest {
                    job: small_job(Arc::clone(&slab)).into(),
                    reply: Box::new(move |r| {
                        let _ = tx_ok.send(r);
                    }),
                    cancelled: None,
                    enqueued_at: Instant::now(),
                },
            ]
        ));
        assert_eq!(state.drain_completed(true), 1);
        assert!(rx_bad.recv().unwrap().is_err());
        assert!(rx_ok.recv().unwrap().is_ok());
        assert_eq!(state.telemetry.batch_size.snapshot().total_count(), 1);
        assert_eq!(state.telemetry.batch_size.snapshot().sum, 1);

        // 2. Oversized staging grow (> MAX_RETAINED_STAGING_WORDS = 16M words = 64 MiB):
        //    submit a 4097x4097 Rgba8 job (16_785_409 words > 16_777_216) to trigger Grow,
        //    then run OVERSIZED_IDLE_SHRINK_FRAMES small jobs to trigger Shrink while peak stays high.
        let big_dim = 4097usize;
        let max_buf = ctx.device.limits().max_buffer_size;
        if ((big_dim * big_dim * 4) as u64) <= max_buf / 2 {
            let (tx_big, rx_big) = mpsc::channel();
            assert!(state.submit_batch(
                0,
                vec![PendingRequest {
                    job: CoalescedJob::Colormap {
                        slab: Arc::clone(&slab),
                        plan: OwnedCoordPlan::Separable1D {
                            u: vec![0.0; big_dim],
                            v: vec![0.0; big_dim],
                        },
                        mode: GpuColormapMode::Nearest,
                        rescale_min: 0.0,
                        rescale_max: 1.0,
                        lut_u32: [0u32; 256],
                        output: CoalescedOutput::Rgba8,
                    }
                    .into(),
                    reply: Box::new(move |r| {
                        let _ = tx_big.send(r);
                    }),
                    cancelled: None,
                    enqueued_at: Instant::now(),
                }]
            ));
            assert_eq!(state.drain_completed(true), 1);
            assert!(rx_big.recv().unwrap().is_ok());
            assert_eq!(
                state.telemetry.staging_events[StagingEvent::Grow.index()].load(Ordering::Relaxed),
                1
            );
            let peak = state.telemetry.staging_peak_bytes.load(Ordering::Relaxed);
            assert!(peak > (MAX_RETAINED_STAGING_WORDS as u64) * 4);

            for _ in 0..crate::wgpu_util::IDLE_SHRINK_COMPLETIONS {
                let (tx_s, rx_s) = mpsc::channel();
                assert!(state.submit_batch(
                    0,
                    vec![PendingRequest {
                        job: small_job(Arc::clone(&slab)).into(),
                        reply: Box::new(move |r| {
                            let _ = tx_s.send(r);
                        }),
                        cancelled: None,
                        enqueued_at: Instant::now(),
                    }]
                ));
                assert_eq!(state.drain_completed(true), 1);
                assert!(rx_s.recv().unwrap().is_ok());
            }
            assert_eq!(
                state.telemetry.staging_events[StagingEvent::Shrink.index()]
                    .load(Ordering::Relaxed),
                1
            );
            assert_eq!(state.telemetry.staging_bytes.load(Ordering::Relaxed), 0);
            assert_eq!(
                state.telemetry.staging_peak_bytes.load(Ordering::Relaxed),
                peak,
                "peak staging bytes must be retained after idle shrink"
            );
        }
    }

    #[test]
    fn coalescer_telemetry_records_queue_full_rejection() {
        let Some(ctx) =
            crate::context::test_gpu_context("coalescer_telemetry_records_queue_full_rejection")
        else {
            return;
        };
        let coalescer = GpuCoalescer::new(&ctx, 1, 0);
        // Saturate pending_count to max_pending to exercise QueueFull without blocking the worker.
        coalescer
            .pending_count
            .store(coalescer.max_pending, Ordering::Release);
        let slab = Arc::new(GpuSlab::upload(&ctx.device, &[0.5f32; 16], 4, 4, 4).unwrap());
        let err = coalescer
            .submit(CoalescedJob::Colormap {
                slab,
                plan: OwnedCoordPlan::Separable1D {
                    u: vec![0.0, 1.0, 2.0, 3.0],
                    v: vec![0.0, 1.0, 2.0, 3.0],
                },
                mode: GpuColormapMode::Nearest,
                rescale_min: 0.0,
                rescale_max: 1.0,
                lut_u32: [0u32; 256],
                output: CoalescedOutput::Rgba8,
            })
            .unwrap_err();
        assert!(matches!(err, GpuError::BufferMap(ref m) if m.contains("queue full")));
        let snap = coalescer.telemetry_snapshot();
        assert_eq!(snap.rejections[CoalescerRejectionReason::QueueFull.index()], 1);
        coalescer.pending_count.store(0, Ordering::Release);
    }

    #[test]
    fn pending_permit_cas_never_overshoots_max_pending_under_concurrent_submitters() {
        use std::sync::Barrier;

        let max_pending = 4usize;
        let threads = 16usize;
        let rounds = 200usize;
        let pending_count = Arc::new(AtomicUsize::new(0));
        let max_observed = Arc::new(AtomicUsize::new(0));

        // Phase 1: Single contended wave where winners hold their permits across a barrier so
        // exactly `max_pending` submitters must succeed and the rest must be rejected.
        let start_barrier = Arc::new(Barrier::new(threads));
        let hold_barrier = Arc::new(Barrier::new(threads));
        let release_barrier = Arc::new(Barrier::new(threads));
        let accepted = Arc::new(AtomicUsize::new(0));
        let rejected = Arc::new(AtomicUsize::new(0));

        std::thread::scope(|s| {
            for _ in 0..threads {
                let pending_count = Arc::clone(&pending_count);
                let max_observed = Arc::clone(&max_observed);
                let start_barrier = Arc::clone(&start_barrier);
                let hold_barrier = Arc::clone(&hold_barrier);
                let release_barrier = Arc::clone(&release_barrier);
                let accepted = Arc::clone(&accepted);
                let rejected = Arc::clone(&rejected);
                s.spawn(move || {
                    start_barrier.wait();
                    let permit = PendingPermit::try_acquire(&pending_count, max_pending);
                    let cur = pending_count.load(Ordering::Acquire);
                    max_observed.fetch_max(cur, Ordering::AcqRel);
                    if permit.is_some() {
                        accepted.fetch_add(1, Ordering::Relaxed);
                    } else {
                        rejected.fetch_add(1, Ordering::Relaxed);
                    }
                    // Hold acquired permits until every thread has attempted acquisition and
                    // observed the saturated counter.
                    hold_barrier.wait();
                    assert_eq!(pending_count.load(Ordering::Acquire), max_pending);
                    release_barrier.wait();
                    drop(permit);
                });
            }
        });
        assert_eq!(accepted.load(Ordering::Relaxed), max_pending);
        assert_eq!(rejected.load(Ordering::Relaxed), threads - max_pending);
        assert_eq!(pending_count.load(Ordering::Acquire), 0);
        assert_eq!(max_observed.load(Ordering::Acquire), max_pending);

        // Phase 2: Sustained concurrent acquire/release churn across many rounds, mixing explicit
        // `release()` + `Drop` to verify both boundedness and idempotent release.
        let churn_barrier = Arc::new(Barrier::new(threads));
        std::thread::scope(|s| {
            for tid in 0..threads {
                let pending_count = Arc::clone(&pending_count);
                let max_observed = Arc::clone(&max_observed);
                let churn_barrier = Arc::clone(&churn_barrier);
                s.spawn(move || {
                    churn_barrier.wait();
                    for iter in 0..rounds {
                        if let Some(mut permit) =
                            PendingPermit::try_acquire(&pending_count, max_pending)
                        {
                            let cur = pending_count.load(Ordering::Acquire);
                            max_observed.fetch_max(cur, Ordering::AcqRel);
                            assert!(
                                cur <= max_pending,
                                "pending_count {cur} overshot max_pending {max_pending}"
                            );
                            if (tid + iter) % 2 == 0 {
                                permit.release();
                            }
                            // Drop runs either after `release()` (must be no-op) or as sole release.
                            drop(permit);
                        }
                    }
                });
            }
        });
        assert_eq!(pending_count.load(Ordering::Acquire), 0);
        assert!(
            max_observed.load(Ordering::Acquire) <= max_pending,
            "peak pending_count overshot max_pending"
        );
    }

    #[test]
    fn owned_coord_plan_grid2d_slice_rows_matches_full_grid_bilinear() {
        let mut grid_u = [0.0f32; 289];
        let mut grid_v = [0.0f32; 289];
        for r in 0..17usize {
            for c in 0..17usize {
                grid_u[r * 17 + c] = (c as f32) * 10.0 + (r as f32) * 0.25;
                grid_v[r * 17 + c] = (r as f32) * 20.0 - (c as f32) * 0.5;
            }
        }
        let plan = OwnedCoordPlan::Grid2D {
            dst_w: 512,
            dst_h: 512,
            grid_u,
            grid_v,
        };
        // Non-cell-aligned slice must return None.
        assert!(plan.slice_rows(0, 1).is_none());
        // Exact single-cell slice (`512 / 16 = 32` rows per cell) must match full-grid eval.
        let eval_grid = |gu: &[f32; 289], gv: &[f32; 289], dw: usize, dh: usize, px: usize, py: usize| {
            let gx_f = (px as f32) * 16.0 / (dw as f32);
            let gy_f = (py as f32) * 16.0 / (dh as f32);
            let gx = (gx_f as usize).min(15);
            let gy = (gy_f as usize).min(15);
            let tx = gx_f - gx as f32;
            let ty = gy_f - gy as f32;
            let r0 = gy * 17 + gx;
            let r1 = (gy + 1) * 17 + gx;
            let u_l = gu[r0] + (gu[r1] - gu[r0]) * ty;
            let u_r = gu[r0 + 1] + (gu[r1 + 1] - gu[r0 + 1]) * ty;
            let v_l = gv[r0] + (gv[r1] - gv[r0]) * ty;
            let v_r = gv[r0 + 1] + (gv[r1 + 1] - gv[r0 + 1]) * ty;
            (u_l + (u_r - u_l) * tx, v_l + (v_r - v_l) * tx)
        };
        for cell in 0..16usize {
            let y0 = cell * 32;
            let y1 = y0 + 32;
            let Some(OwnedCoordPlan::Grid2D {
                dst_w: sw,
                dst_h: sh,
                grid_u: su,
                grid_v: sv,
            }) = plan.slice_rows(y0, y1)
            else {
                panic!("expected Grid2D slice for cell {cell}");
            };
            assert_eq!((sw, sh), (512, 32));
            for local_y in [0, 7, 16, 31] {
                for px in [0, 123, 256, 511] {
                    let (u_full, v_full) = eval_grid(&grid_u, &grid_v, 512, 512, px, y0 + local_y);
                    let (u_sub, v_sub) = eval_grid(&su, &sv, sw, sh, px, local_y);
                    assert!(
                        (u_full - u_sub).abs() < 1e-4 && (v_full - v_sub).abs() < 1e-4,
                        "mismatch at cell={cell} px={px} y={local_y}: full=({u_full},{v_full}) sub=({u_sub},{v_sub})"
                    );
                }
            }
        }

        // Upsampled / near-1:1 scales (0.5, 0.99, 1.02) snap to 1.0 and MUST be strip-eligible;
        // genuinely downsampled scales (> 1.05) must NOT strip.
        let sep_up = OwnedCoordPlan::Separable1D {
            u: (0..512).map(|i| i as f32 * 0.5).collect(),
            v: (0..512).map(|i| i as f32 * 0.99).collect(),
        };
        assert!(sep_up.all_strips_unwidened(GpuColormapMode::Bilinear, 32));
        let sep_near1 = OwnedCoordPlan::Separable1D {
            u: (0..512).map(|i| i as f32 * 1.02).collect(),
            v: (0..512).map(|i| i as f32 * 1.02).collect(),
        };
        assert!(sep_near1.all_strips_unwidened(GpuColormapMode::Bilinear, 32));
        let sep_down = OwnedCoordPlan::Separable1D {
            u: (0..512).map(|i| i as f32 * 1.5).collect(),
            v: (0..512).map(|i| i as f32 * 1.5).collect(),
        };
        assert!(!sep_down.all_strips_unwidened(GpuColormapMode::Bilinear, 32));
    }

    #[test]
    fn concurrent_submitters_enforce_max_pending_without_overshoot() {
        use std::sync::Barrier;

        let Some(ctx) = crate::context::test_gpu_context(
            "concurrent_submitters_enforce_max_pending_without_overshoot",
        ) else {
            return;
        };
        let mut coalescer = GpuCoalescer::new(&ctx, 1, 0);
        coalescer.max_pending = 4;
        let coalescer = Arc::new(coalescer);
        let slab = Arc::new(GpuSlab::upload(&ctx.device, &[0.5f32; 16], 4, 4, 4).unwrap());
        let mk_job = |s: Arc<GpuSlab>| CoalescedJob::Colormap {
            slab: s,
            plan: OwnedCoordPlan::Separable1D {
                u: vec![0.0, 1.0, 2.0, 3.0],
                v: vec![0.0, 1.0, 2.0, 3.0],
            },
            mode: GpuColormapMode::Nearest,
            rescale_min: 0.0,
            rescale_max: 1.0,
            lut_u32: [0xFF00_00FF; 256],
            output: CoalescedOutput::Rgba8,
        };

        // Park the worker inside a setup callback (after its permit is released);
        // dropping `release_tx` unparks on unwind so the test can never deadlock.
        let (parked_tx, parked_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        coalescer
            .submit_with_callback(mk_job(Arc::clone(&slab)), move |res| {
                assert!(res.is_ok(), "setup job must succeed");
                let _ = parked_tx.send(());
                let _ = release_rx.recv();
            })
            .expect("setup submit");
        parked_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("worker must park in setup callback");

        let threads = 16usize;
        let start_barrier = Arc::new(Barrier::new(threads));
        let accepted = Arc::new(AtomicUsize::new(0));
        let rejected = Arc::new(AtomicUsize::new(0));
        let (done_tx, done_rx) = mpsc::channel();

        std::thread::scope(|s| {
            for _ in 0..threads {
                let coalescer = Arc::clone(&coalescer);
                let slab = Arc::clone(&slab);
                let start_barrier = Arc::clone(&start_barrier);
                let accepted = Arc::clone(&accepted);
                let rejected = Arc::clone(&rejected);
                let done_tx = done_tx.clone();
                s.spawn(move || {
                    start_barrier.wait();
                    let res = coalescer.submit_with_callback(mk_job(slab), move |out| {
                        let _ = done_tx.send(out);
                    });
                    match res {
                        Ok(()) => {
                            accepted.fetch_add(1, Ordering::Relaxed);
                        }
                        Err(GpuError::BufferMap(ref m)) if m.contains("queue full") => {
                            rejected.fetch_add(1, Ordering::Relaxed);
                        }
                        Err(other) => panic!("unexpected submit error: {other:?}"),
                    }
                });
            }
        });
        drop(done_tx);

        // While worker is still parked: exactly 4 accepted, 12 QueueFull, 4 pending held.
        assert_eq!(accepted.load(Ordering::Relaxed), 4);
        assert_eq!(rejected.load(Ordering::Relaxed), 12);
        let held_snap = coalescer.telemetry_snapshot();
        assert_eq!(held_snap.pending_jobs, 4);
        assert_eq!(
            held_snap.rejections[CoalescerRejectionReason::QueueFull.index()],
            12
        );

        // Release worker and verify all 4 accepted jobs drain cleanly to 0 pending.
        let _ = release_tx.send(());
        for _ in 0..4 {
            let bytes = done_rx
                .recv_timeout(Duration::from_secs(10))
                .expect("accepted job must complete")
                .expect("accepted job must succeed");
            assert_eq!(bytes.len(), 4 * 4 * 4);
        }
        assert_eq!(coalescer.telemetry_snapshot().pending_jobs, 0);
    }

    #[test]
    fn mixed_output_batch_readback_and_shader_mismatch_guards() {
        let Some(ctx) = crate::context::test_gpu_context(
            "mixed_output_batch_readback_and_shader_mismatch_guards",
        ) else {
            return;
        };

        let lut = cogzilla_kernel::ColormapName::Viridis.lut();
        let lut_u32 = pack_rgb_lut(&lut.rgb);

        // 1. Odd-width IndexedU8 (9x7 -> words_per_row=3, unpadded=63 bytes).
        let idx_data: Vec<f32> = (0..(9 * 7)).map(|i| i as f32).collect();
        let idx_slab = Arc::new(GpuSlab::upload(&ctx.device, &idx_data, 9, 7, 9).unwrap());
        let job_idx = CoalescedSubmission::from(CoalescedJob::Colormap {
            slab: Arc::clone(&idx_slab),
            plan: OwnedCoordPlan::Separable1D {
                u: (0..9).map(|i| i as f32).collect(),
                v: (0..7).map(|i| i as f32).collect(),
            },
            mode: GpuColormapMode::Nearest,
            rescale_min: 0.0,
            rescale_max: 62.0,
            lut_u32,
            output: CoalescedOutput::IndexedU8,
        });

        // 2. Multi-plane RawF32 with wg_z == 1 (ExprRgbF32 4x4 -> 3 planes, 192 bytes).
        let mb_b0: Vec<f32> = (0..16).map(|i| 1.0 + i as f32).collect();
        let mb_b1: Vec<f32> = (0..16).map(|i| 100.0 + i as f32).collect();
        let mb_b2: Vec<f32> = (0..16).map(|i| 200.0 + i as f32).collect();
        let mb_slab = Arc::new(
            GpuMultiBandSlab::upload_bands(&ctx.device, &[&mb_b0, &mb_b1, &mb_b2], 4, 4, 4)
                .unwrap(),
        );
        let job_mb_f32 = CoalescedSubmission::from(CoalescedJob::ExprRgbF32 {
            slab: Arc::clone(&mb_slab),
            plan: OwnedCoordPlan::Separable1D {
                u: vec![0.0, 1.0, 2.0, 3.0],
                v: vec![0.0, 1.0, 2.0, 3.0],
            },
            mode: GpuColormapMode::Nearest,
            instrs: vec![
                GpuInstr::load_band(0),
                GpuInstr::load_band(1),
                GpuInstr::load_band(2),
            ],
            lens: [1, 1, 1],
        });

        // 3. Fused JPEG coeffs (16x16 Rgba8 -> 1 MCU = 192 words = 768 bytes).
        let jpeg_data: Vec<f32> = (0..256).map(|i| (i as f32) / 255.0).collect();
        let jpeg_slab = Arc::new(GpuSlab::upload(&ctx.device, &jpeg_data, 16, 16, 16).unwrap());
        let job_jpeg = CoalescedSubmission {
            job: CoalescedJob::Colormap {
                slab: Arc::clone(&jpeg_slab),
                plan: OwnedCoordPlan::Separable1D {
                    u: (0..16).map(|i| i as f32).collect(),
                    v: (0..16).map(|i| i as f32).collect(),
                },
                mode: GpuColormapMode::Nearest,
                rescale_min: 0.0,
                rescale_max: 1.0,
                lut_u32,
                output: CoalescedOutput::Rgba8,
            },
            post: CoalescedPostPass::Jpeg { quality: 85 },
        };

        // 4. Fused Stats (4x4 RawF32 -> ResolvedStats + hist + exact num_wg variance words).
        let stats_data: Vec<f32> = (1..=16).map(|i| i as f32 * 2.0).collect();
        let stats_slab = Arc::new(GpuSlab::upload(&ctx.device, &stats_data, 4, 4, 4).unwrap());
        let job_stats = CoalescedSubmission {
            job: CoalescedJob::Colormap {
                slab: Arc::clone(&stats_slab),
                plan: OwnedCoordPlan::Separable1D {
                    u: vec![0.0, 1.0, 2.0, 3.0],
                    v: vec![0.0, 1.0, 2.0, 3.0],
                },
                mode: GpuColormapMode::Nearest,
                rescale_min: 0.0,
                rescale_max: 1.0,
                lut_u32,
                output: CoalescedOutput::RawF32,
            },
            post: CoalescedPostPass::Stats {
                nodata: None,
                num_bins: 16,
                hist_range: None,
            },
        };

        // Serial ground truth.
        let serial = GpuCoalescer::new(&ctx, 1, 0);
        let ref_idx = serial.submit(CoalescedJob::Colormap {
            slab: idx_slab,
            plan: OwnedCoordPlan::Separable1D {
                u: (0..9).map(|i| i as f32).collect(),
                v: (0..7).map(|i| i as f32).collect(),
            },
            mode: GpuColormapMode::Nearest,
            rescale_min: 0.0,
            rescale_max: 62.0,
            lut_u32,
            output: CoalescedOutput::IndexedU8,
        }).unwrap();
        let ref_mb_f32 = serial.submit(CoalescedJob::ExprRgbF32 {
            slab: Arc::clone(&mb_slab),
            plan: OwnedCoordPlan::Separable1D {
                u: vec![0.0, 1.0, 2.0, 3.0],
                v: vec![0.0, 1.0, 2.0, 3.0],
            },
            mode: GpuColormapMode::Nearest,
            instrs: vec![
                GpuInstr::load_band(0),
                GpuInstr::load_band(1),
                GpuInstr::load_band(2),
            ],
            lens: [1, 1, 1],
        }).unwrap();
        let ref_jpeg = serial.submit(CoalescedSubmission {
            job: CoalescedJob::Colormap {
                slab: jpeg_slab,
                plan: OwnedCoordPlan::Separable1D {
                    u: (0..16).map(|i| i as f32).collect(),
                    v: (0..16).map(|i| i as f32).collect(),
                },
                mode: GpuColormapMode::Nearest,
                rescale_min: 0.0,
                rescale_max: 1.0,
                lut_u32,
                output: CoalescedOutput::Rgba8,
            },
            post: CoalescedPostPass::Jpeg { quality: 85 },
        }).unwrap();
        let ref_stats = serial.submit(CoalescedSubmission {
            job: CoalescedJob::Colormap {
                slab: Arc::clone(&stats_slab),
                plan: OwnedCoordPlan::Separable1D {
                    u: vec![0.0, 1.0, 2.0, 3.0],
                    v: vec![0.0, 1.0, 2.0, 3.0],
                },
                mode: GpuColormapMode::Nearest,
                rescale_min: 0.0,
                rescale_max: 1.0,
                lut_u32,
                output: CoalescedOutput::RawF32,
            },
            post: CoalescedPostPass::Stats {
                nodata: None,
                num_bins: 16,
                hist_range: None,
            },
        }).unwrap();

        // Execute all 4 heterogeneous outputs in ONE coalesced batch & staging buffer.
        let mut state = WorkerState::new(&ctx, 1);
        let (tx_idx, rx_idx) = mpsc::channel();
        let (tx_mb, rx_mb) = mpsc::channel();
        let (tx_jpeg, rx_jpeg) = mpsc::channel();
        let (tx_stats, rx_stats) = mpsc::channel();
        let batch = vec![
            PendingRequest {
                job: job_idx,
                reply: Box::new(move |r| { let _ = tx_idx.send(r); }),
                cancelled: None,
                enqueued_at: Instant::now(),
            },
            PendingRequest {
                job: job_mb_f32,
                reply: Box::new(move |r| { let _ = tx_mb.send(r); }),
                cancelled: None,
                enqueued_at: Instant::now(),
            },
            PendingRequest {
                job: job_jpeg,
                reply: Box::new(move |r| { let _ = tx_jpeg.send(r); }),
                cancelled: None,
                enqueued_at: Instant::now(),
            },
            PendingRequest {
                job: job_stats,
                reply: Box::new(move |r| { let _ = tx_stats.send(r); }),
                cancelled: None,
                enqueued_at: Instant::now(),
            },
        ];
        assert!(state.submit_batch(0, batch));
        assert_eq!(state.drain_completed(true), 1);

        let out_idx = rx_idx.recv().unwrap().unwrap();
        let out_mb = rx_mb.recv().unwrap().unwrap();
        let out_jpeg = rx_jpeg.recv().unwrap().unwrap();
        let out_stats = rx_stats.recv().unwrap().unwrap();

        assert_eq!(out_idx.len(), 9 * 7);
        assert_eq!(out_idx, ref_idx);
        // Independently verify row-1 pixel (0, 1) (value 9.0 / 62.0 * 255 -> 37) to prove
        // per-row unpadding removed the 3 padding bytes after the 9-pixel first row.
        assert_eq!(out_idx[9], 37);
        assert_eq!(out_mb.len(), 4 * 4 * 3 * 4);
        assert_eq!(out_mb, ref_mb_f32);
        assert_eq!(out_jpeg.len(), 192 * 4);
        assert_eq!(out_jpeg, ref_jpeg);
        assert_eq!(out_stats, ref_stats);
        let decoded = crate::stats::decode_stats_readback(&out_stats, 16, 16, None, &[]);
        assert_eq!(decoded.valid_pixels, 16);
        assert!((decoded.min.unwrap() - 2.0).abs() < 1e-5);
        assert!((decoded.max.unwrap() - 32.0).abs() < 1e-5);

        // Verify the 2 shader-mismatch guards return GpuError::Unsupported.
        let err_horizon_f32 = serial
            .submit(CoalescedJob::Terrain {
                slab: stats_slab,
                plan: OwnedCoordPlan::Separable1D {
                    u: vec![0.0, 1.0, 2.0, 3.0],
                    v: vec![0.0, 1.0, 2.0, 3.0],
                },
                mode: GpuColormapMode::Nearest,
                alg: DemAlgorithm::ShadedRelief {
                    azimuth_deg: 315.0,
                    altitude_deg: 45.0,
                    z_factor: 1.0,
                    blend_intensity: 0.5,
                    multidirectional: false,
                    cast_shadows: true,
                    ambient_svf: 0.0,
                    shadow_radius: 8,
                    penumbra_deg: 0.0,
                },
                pixel_size_x_m: 10.0,
                pixel_size_y_m: 10.0,
                rescale_min: 0.0,
                rescale_max: 100.0,
                lut_u32,
                formula: None,
                output: CoalescedOutput::RawF32,
            })
            .unwrap_err();
        assert!(
            matches!(err_horizon_f32, GpuError::Unsupported(_)),
            "horizon-lit ShadedRelief with RawF32 must return Unsupported, got {err_horizon_f32:?}"
        );

        let err_speckle_sar_idx = serial
            .submit(CoalescedJob::Speckle {
                slab: Arc::clone(&mb_slab),
                plan: OwnedCoordPlan::Separable1D {
                    u: vec![0.0, 1.0, 2.0, 3.0],
                    v: vec![0.0, 1.0, 2.0, 3.0],
                },
                mode: GpuColormapMode::Nearest,
                alg: SpeckleAlgorithm::Lee {
                    window: 3,
                    looks: 1.0,
                    to_db: false,
                },
                post: GpuSpecklePost::SarRgb,
                rescale_min: [0.0; 3],
                rescale_max: [1.0; 3],
                lut_u32,
                formula: GpuColorFormula::from_gamma_sigmoidal_sat(None, None, None),
                output: CoalescedOutput::IndexedU8,
            })
            .unwrap_err();
        assert!(
            matches!(err_speckle_sar_idx, GpuError::Unsupported(_)),
            "Speckle SarRgb with IndexedU8 must return Unsupported, got {err_speckle_sar_idx:?}"
        );

        let err_speckle_rgb_idx = serial
            .submit(CoalescedJob::Speckle {
                slab: mb_slab,
                plan: OwnedCoordPlan::Separable1D {
                    u: vec![0.0, 1.0, 2.0, 3.0],
                    v: vec![0.0, 1.0, 2.0, 3.0],
                },
                mode: GpuColormapMode::Nearest,
                alg: SpeckleAlgorithm::Lee {
                    window: 3,
                    looks: 1.0,
                    to_db: false,
                },
                post: GpuSpecklePost::None,
                rescale_min: [0.0; 3],
                rescale_max: [1.0; 3],
                lut_u32,
                formula: GpuColorFormula::from_gamma_sigmoidal_sat(None, None, None),
                output: CoalescedOutput::IndexedU8,
            })
            .unwrap_err();
        assert!(
            matches!(err_speckle_rgb_idx, GpuError::Unsupported(_)),
            "Speckle multiband RGB with IndexedU8 must return Unsupported, got {err_speckle_rgb_idx:?}"
        );
    }
}
