//! Zarr rectangular coordinate maps (`ZarrRectCoords`), polygon mask packing, and CPU samplers.

use crate::PolygonMask;
use cogzilla_kernel::{
    BandSource, ResampleMode, exact_coord_scale, kernel_widens, sample_complex_general_scaled,
    sample_f64_scaled, sample_general_scaled,
};
use cogzilla_proj::CrsModel;
use cogzilla_raster::{AxisTopology, SampleType};
use cogzilla_zarr::{ZarrExactInt64Window, ZarrGeo};

use super::grid::{ZarrRectUvParams, plan_zarr_rect_uv};

/// Source-pixel fetch margin `(pad_x, pad_y)` required around `[min_u..max_u, min_v..max_v]`
/// so footprint reductions and widened downsampling kernels see every contributing source pixel.
#[inline]
pub(super) fn zarr_resample_pad(mode: ResampleMode, sx: f32, sy: f32) -> (u32, u32) {
    let sx = if sx.is_finite() { sx.abs() } else { 1.0 };
    let sy = if sy.is_finite() { sy.abs() } else { 1.0 };
    let widened = kernel_widens(mode, sx, sy);
    let pad = |s: f32| mode.fetch_margin(s.into(), widened, 0).1.max(2) as u32;
    (pad(sx), pad(sy))
}

#[inline]
fn usable_step(s: f32) -> bool {
    s.is_finite() && s > 1e-4
}

#[inline]
fn usable_or(s: f32, fallback: f32) -> f32 {
    if usable_step(s) { s } else { fallback }
}

/// Compute per-pixel source-coordinate step along a 1D separable axis (`u_cols` or `v_rows`),
/// guarding against longitude wrap / branch-cut jumps while remaining exact for uniform,
/// non-uniform (e.g. Web Mercator latitude), and small-grid downsampling.
fn axis_steps_1d(
    coords: &[f32],
    len: usize,
    src_dim: u32,
    fallback: f32,
    topology: AxisTopology,
) -> Vec<f32> {
    let distance = |a: f32, b: f32| topology.local_delta(a.into(), b.into()).abs() as f32;
    let n = len.min(coords.len());
    let fb = usable_or(fallback, 1.0);
    let mut steps = vec![fb; len];
    let jump_thresh = 0.25 * (src_dim.max(4) as f32);
    for i in 0..n {
        let c = coords[i];
        if !c.is_finite() {
            continue;
        }
        let d_prev = (i > 0 && coords[i - 1].is_finite()).then(|| distance(coords[i - 1], c));
        let d_next = (i + 1 < n && coords[i + 1].is_finite()).then(|| distance(c, coords[i + 1]));
        steps[i] = match (
            d_prev.filter(|&d| usable_step(d)),
            d_next.filter(|&d| usable_step(d)),
        ) {
            (Some(dp), Some(dn)) => {
                if dn > 4.0 * dp && dn > jump_thresh {
                    dp
                } else if dp > 4.0 * dn && dp > jump_thresh {
                    dn
                } else {
                    0.5 * (dp + dn)
                }
            }
            (Some(dp), None) => {
                if i >= 2 && coords[i - 2].is_finite() {
                    let dp2 = distance(coords[i - 2], coords[i - 1]);
                    if usable_step(dp2) && dp > 4.0 * dp2 && dp > jump_thresh {
                        dp2
                    } else {
                        dp
                    }
                } else {
                    dp
                }
            }
            (None, Some(dn)) => {
                if i + 2 < n && coords[i + 2].is_finite() {
                    let dn2 = distance(coords[i + 1], coords[i + 2]);
                    if usable_step(dn2) && dn > 4.0 * dn2 && dn > jump_thresh {
                        dn2
                    } else {
                        dn
                    }
                } else {
                    dn
                }
            }
            (None, None) => fb,
        };
    }
    steps
}

#[inline]
fn max_axis_step(
    coords: &[f32],
    len: usize,
    src_dim: u32,
    fallback: f32,
    topology: AxisTopology,
) -> f32 {
    axis_steps_1d(coords, len, src_dim, fallback, topology)
        .into_iter()
        .filter(|s| s.is_finite())
        .fold(1.0, f32::max)
}

#[inline]
fn diff_2d_axis(
    u: f32,
    v: f32,
    prev: Option<(f32, f32)>,
    next: Option<(f32, f32)>,
    jump_x: f32,
    jump_y: f32,
    topology: AxisTopology,
) -> Option<(f32, f32)> {
    let du = |a: f32, b: f32| topology.local_delta(a.into(), b.into()) as f32;
    let p_ok = prev.filter(|&(pu, pv)| pu.is_finite() && pv.is_finite());
    let n_ok = next.filter(|&(nu, nv)| nu.is_finite() && nv.is_finite());
    match (p_ok, n_ok) {
        (Some((pu, pv)), Some((nu, nv))) => {
            let dp = (du(pu, u), v - pv);
            let dn = (du(u, nu), nv - v);
            let mp = dp.0.hypot(dp.1);
            let mn = dn.0.hypot(dn.1);
            let p_jump = (dp.0.abs() > jump_x || dp.1.abs() > jump_y) && mp > 4.0 * mn && mn > 1e-4;
            let n_jump = (dn.0.abs() > jump_x || dn.1.abs() > jump_y) && mn > 4.0 * mp && mp > 1e-4;
            if n_jump {
                Some(dp)
            } else if p_jump {
                Some(dn)
            } else {
                Some((0.5 * (dp.0 + dn.0), 0.5 * (dp.1 + dn.1)))
            }
        }
        (Some((pu, pv)), None) => Some((du(pu, u), v - pv)),
        (None, Some((nu, nv))) => Some((du(u, nu), nv - v)),
        (None, None) => None,
    }
}

/// Compute local source-pixel footprint `(sx, sy)` at pixel `(px, py)` of a dense 2D `(u_map, v_map)`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn exact2d_pixel_scale(
    u_map: &[f32],
    v_map: &[f32],
    grid_w: usize,
    grid_h: usize,
    px: usize,
    py: usize,
    src_w: u32,
    src_h: u32,
    fallback: (f32, f32),
    topology: AxisTopology,
) -> (f32, f32) {
    let i = py * grid_w + px;
    let u = u_map[i];
    let v = v_map[i];
    let jump_x = 0.25 * (src_w.max(4) as f32);
    let jump_y = 0.25 * (src_h.max(4) as f32);

    let prev_x = (px > 0).then(|| (u_map[i - 1], v_map[i - 1]));
    let next_x = (px + 1 < grid_w).then(|| (u_map[i + 1], v_map[i + 1]));
    let prev_y = (py > 0).then(|| (u_map[i - grid_w], v_map[i - grid_w]));
    let next_y = (py + 1 < grid_h).then(|| (u_map[i + grid_w], v_map[i + grid_w]));

    let dx_opt = diff_2d_axis(u, v, prev_x, next_x, jump_x, jump_y, topology);
    let dy_opt = diff_2d_axis(u, v, prev_y, next_y, jump_x, jump_y, topology);

    let fb_x = usable_or(fallback.0, 1.0);
    let fb_y = usable_or(fallback.1, 1.0);

    match (dx_opt, dy_opt) {
        (Some((du_x, dv_x)), Some((du_y, dv_y))) => (
            usable_or(du_x.hypot(du_y), fb_x),
            usable_or(dv_x.hypot(dv_y), fb_y),
        ),
        (Some((du_x, dv_x)), None) => (usable_or(du_x.hypot(dv_x), fb_x), fb_y),
        (None, Some((du_y, dv_y))) => (fb_x, usable_or(du_y.hypot(dv_y), fb_y)),
        (None, None) => (fb_x, fb_y),
    }
}

pub fn sample_zarr_scalar(
    src: &BandSource<'_>,
    u: f32,
    v: f32,
    sx: f32,
    sy: f32,
    mode: ResampleMode,
    complex_mode: Option<cogzilla_raster::ComplexMode>,
) -> f32 {
    if let Some(cm) = complex_mode {
        sample_complex_general_scaled(src, u, v, sx, sy, mode, cm)
    } else {
        sample_general_scaled(src, u, v, sx, sy, mode)
    }
}

#[derive(Debug)]
pub enum ZarrRectCoords {
    Separable {
        u_cols: Vec<f32>,
        v_rows: Vec<f32>,
    },
    SeparableMasked {
        u_cols: Vec<f32>,
        v_rows: Vec<f32>,
        mask_bits: Vec<u32>,
    },
    Exact2D {
        u_map: Vec<f32>,
        v_map: Vec<f32>,
    },
}

#[inline]
fn for_each_separable(
    grid_w: usize,
    grid_h: usize,
    u_cols: &[f32],
    v_rows: &[f32],
    mask: Option<&[u32]>,
    mut f: impl FnMut(usize, usize, usize, f32, f32),
) {
    for (py, &v) in v_rows.iter().enumerate().take(grid_h) {
        if !v.is_finite() {
            continue;
        }
        let row_off = py * grid_w;
        for (px, &u) in u_cols.iter().enumerate().take(grid_w) {
            let idx = row_off + px;
            if mask.is_none_or(|bits| (bits[idx >> 5] >> (idx & 31)) & 1 != 0) && u.is_finite() {
                f(idx, px, py, u, v);
            }
        }
    }
}

impl ZarrRectCoords {
    fn mask_bits(&self) -> Option<&[u32]> {
        match self {
            Self::SeparableMasked { mask_bits, .. } => Some(mask_bits),
            _ => None,
        }
    }

    #[inline]
    fn for_each_uv(&self, grid_w: usize, grid_h: usize, mut f: impl FnMut(usize, f32, f32)) {
        match self {
            Self::Separable { u_cols, v_rows } | Self::SeparableMasked { u_cols, v_rows, .. } => {
                for_each_separable(
                    grid_w,
                    grid_h,
                    u_cols,
                    v_rows,
                    self.mask_bits(),
                    |idx, _, _, u, v| f(idx, u, v),
                );
            }
            Self::Exact2D { u_map, v_map } => {
                for (i, (&u, &v)) in u_map
                    .iter()
                    .zip(v_map.iter())
                    .enumerate()
                    .take(grid_w * grid_h)
                {
                    if u.is_finite() && v.is_finite() {
                        f(i, u, v);
                    }
                }
            }
        }
    }

    #[inline]
    fn for_each_uv_scaled(
        &self,
        grid_w: usize,
        grid_h: usize,
        (src_w, src_h): (u32, u32),
        topology: AxisTopology,
        fallback_scale: (f32, f32),
        mut f: impl FnMut(usize, f32, f32, f32, f32),
    ) {
        match self {
            Self::Separable { u_cols, v_rows } | Self::SeparableMasked { u_cols, v_rows, .. } => {
                let sx_cols = axis_steps_1d(u_cols, grid_w, src_w, fallback_scale.0, topology);
                let sy_rows = axis_steps_1d(
                    v_rows,
                    grid_h,
                    src_h,
                    fallback_scale.1,
                    AxisTopology::Bounded,
                );
                for_each_separable(
                    grid_w,
                    grid_h,
                    u_cols,
                    v_rows,
                    self.mask_bits(),
                    |idx, px, py, u, v| {
                        f(idx, u, v, sx_cols[px], sy_rows[py]);
                    },
                );
            }
            Self::Exact2D { u_map, v_map } => {
                let global_fb = if grid_w > 1 && grid_h > 1 && topology == AxisTopology::Bounded {
                    exact_coord_scale(u_map, v_map, grid_w, grid_h)
                } else {
                    fallback_scale
                };
                let fb = (
                    usable_or(global_fb.0, usable_or(fallback_scale.0, 1.0)),
                    usable_or(global_fb.1, usable_or(fallback_scale.1, 1.0)),
                );
                for py in 0..grid_h {
                    let row_off = py * grid_w;
                    for px in 0..grid_w {
                        let i = row_off + px;
                        let u = u_map[i];
                        let v = v_map[i];
                        if u.is_finite() && v.is_finite() {
                            let (sx, sy) = exact2d_pixel_scale(
                                u_map, v_map, grid_w, grid_h, px, py, src_w, src_h, fb, topology,
                            );
                            f(i, u, v, sx, sy);
                        }
                    }
                }
            }
        }
    }

    /// Maximum `(sx, sy)` source-pixel footprint across the grid (used to size chunk fetch padding).
    fn max_scale(
        &self,
        grid_w: usize,
        grid_h: usize,
        (src_w, src_h): (u32, u32),
        topology: AxisTopology,
        fallback_scale: (f32, f32),
    ) -> (f32, f32) {
        match self {
            Self::Separable { u_cols, v_rows } | Self::SeparableMasked { u_cols, v_rows, .. } => (
                max_axis_step(u_cols, grid_w, src_w, fallback_scale.0, topology),
                max_axis_step(
                    v_rows,
                    grid_h,
                    src_h,
                    fallback_scale.1,
                    AxisTopology::Bounded,
                ),
            ),
            Self::Exact2D { u_map, v_map } => {
                let mut max_sx = usable_or(fallback_scale.0, 1.0);
                let mut max_sy = usable_or(fallback_scale.1, 1.0);
                if grid_w > 1 && grid_h > 1 && topology == AxisTopology::Bounded {
                    let (esx, esy) = exact_coord_scale(u_map, v_map, grid_w, grid_h);
                    max_sx = max_sx.max(esx);
                    max_sy = max_sy.max(esy);
                }
                let step_y = (grid_h / 16).max(1);
                let step_x = (grid_w / 16).max(1);
                for py in (0..grid_h).step_by(step_y) {
                    for px in (0..grid_w).step_by(step_x) {
                        let i = py * grid_w + px;
                        if u_map[i].is_finite() && v_map[i].is_finite() {
                            let (sx, sy) = exact2d_pixel_scale(
                                u_map,
                                v_map,
                                grid_w,
                                grid_h,
                                px,
                                py,
                                src_w,
                                src_h,
                                fallback_scale,
                                topology,
                            );
                            if sx.is_finite() {
                                max_sx = max_sx.max(sx);
                            }
                            if sy.is_finite() {
                                max_sy = max_sy.max(sy);
                            }
                        }
                    }
                }
                (max_sx, max_sy)
            }
        }
    }

    pub fn sample_plane_cpu(
        &self,
        src: &BandSource<'_>,
        grid_w: usize,
        grid_h: usize,
        mode: ResampleMode,
        complex_mode: Option<cogzilla_raster::ComplexMode>,
    ) -> Vec<f32> {
        self.sample_plane_cpu_with_fallback(src, grid_w, grid_h, mode, complex_mode, (1.0, 1.0))
    }

    pub fn sample_plane_cpu_with_fallback(
        &self,
        src: &BandSource<'_>,
        grid_w: usize,
        grid_h: usize,
        mode: ResampleMode,
        complex_mode: Option<cogzilla_raster::ComplexMode>,
        fallback_scale: (f32, f32),
    ) -> Vec<f32> {
        let mut plane = vec![f32::NAN; grid_w * grid_h];
        self.for_each_uv_scaled(
            grid_w,
            grid_h,
            (src.ifd_w().max(0) as u32, src.ifd_h().max(0) as u32),
            src.x_topology(),
            fallback_scale,
            |i, u, v, sx, sy| {
                plane[i] = sample_zarr_scalar(src, u, v, sx, sy, mode, complex_mode);
            },
        );
        plane
    }

    pub fn as_bbox_coord_source(
        &self,
        dst_w: usize,
        dst_h: usize,
    ) -> crate::gpu::BboxCoordSource<'_> {
        match self {
            Self::Separable { u_cols, v_rows } => crate::gpu::BboxCoordSource::Separable {
                u: u_cols,
                v: v_rows,
            },
            Self::SeparableMasked {
                u_cols,
                v_rows,
                mask_bits,
            } => crate::gpu::BboxCoordSource::SeparableMasked {
                u: u_cols,
                v: v_rows,
                mask_bits,
            },
            Self::Exact2D { u_map, v_map } => crate::gpu::BboxCoordSource::Exact2D {
                dst_w,
                dst_h,
                u_map,
                v_map,
            },
        }
    }

    pub fn sample_plane_cpu_f64(
        &self,
        src: &BandSource<'_>,
        grid_w: usize,
        grid_h: usize,
        mode: ResampleMode,
    ) -> Vec<f64> {
        self.sample_plane_cpu_f64_with_fallback(src, grid_w, grid_h, mode, (1.0, 1.0))
    }

    pub fn sample_plane_cpu_f64_with_fallback(
        &self,
        src: &BandSource<'_>,
        grid_w: usize,
        grid_h: usize,
        mode: ResampleMode,
        fallback_scale: (f32, f32),
    ) -> Vec<f64> {
        self.sample_scaled_f64(src, grid_w, grid_h, fallback_scale, |u, v, sx, sy| {
            sample_f64_scaled(src, u.into(), v.into(), sx.into(), sy.into(), mode)
        })
    }

    fn sample_scaled_f64(
        &self,
        src: &BandSource<'_>,
        grid_w: usize,
        grid_h: usize,
        fallback_scale: (f32, f32),
        sample: impl Fn(f32, f32, f32, f32) -> f64,
    ) -> Vec<f64> {
        let mut plane = vec![f64::NAN; grid_w * grid_h];
        self.for_each_uv_scaled(
            grid_w,
            grid_h,
            (src.ifd_w().max(0) as u32, src.ifd_h().max(0) as u32),
            src.x_topology(),
            fallback_scale,
            |i, u, v, sx, sy| {
                plane[i] = sample(u, v, sx, sy);
            },
        );
        plane
    }

    /// Nearest-neighbor sample into an exact 64-bit integer plane (`i64` or `u64`) without
    /// converting samples through `f64`.
    pub fn sample_plane_cpu_exact_int64(
        &self,
        win: &ZarrExactInt64Window,
        grid_w: usize,
        grid_h: usize,
    ) -> ZarrExactInt64Plane {
        let len = grid_w * grid_h;
        match win.dtype {
            SampleType::Int64 => {
                let mut vals = vec![0i64; len];
                let mut valid = vec![false; len];
                self.for_each_uv(grid_w, grid_h, |i, u, v| {
                    if let Some(val) = win.sample_nearest_i64(u as f64, v as f64) {
                        vals[i] = val;
                        valid[i] = true;
                    }
                });
                ZarrExactInt64Plane::I64 { vals, valid }
            }
            SampleType::Uint64 => {
                let mut vals = vec![0u64; len];
                let mut valid = vec![false; len];
                self.for_each_uv(grid_w, grid_h, |i, u, v| {
                    if let Some(val) = win.sample_nearest_u64(u as f64, v as f64) {
                        vals[i] = val;
                        valid[i] = true;
                    }
                });
                ZarrExactInt64Plane::U64 { vals, valid }
            }
            other => unreachable!("sample_plane_cpu_exact_int64 called for {other:?}"),
        }
    }
}

/// Exact 64-bit integer sampled plane with per-pixel validity mask, preserving full 64-bit
/// precision beyond IEEE-754 `f64`'s `±2^53` exact integer range.
#[derive(Debug, Clone)]
pub enum ZarrExactInt64Plane {
    /// Exact `i64` samples (`0` where `valid[i] == false`).
    I64 { vals: Vec<i64>, valid: Vec<bool> },
    /// Exact `u64` samples (`0` where `valid[i] == false`).
    U64 { vals: Vec<u64>, valid: Vec<bool> },
}

/// Validation error returned when constructing a [`WindowLayout`], [`PaddedPlane`], or
/// [`CorePlane`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WindowLayoutError {
    /// Dimension or stride arithmetic overflowed `usize`.
    Overflow {
        core_w: usize,
        core_h: usize,
        halo: usize,
    },
    /// Supplied slice length did not match the layout's exact required element count.
    LengthMismatch { expected: usize, actual: usize },
    /// Halo does not match what the caller or algorithm requires.
    HaloMismatch { expected: usize, actual: usize },
}

impl std::fmt::Display for WindowLayoutError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Overflow {
                core_w,
                core_h,
                halo,
            } => write!(
                f,
                "window layout overflow for core {core_w}x{core_h} with halo {halo}"
            ),
            Self::LengthMismatch { expected, actual } => {
                write!(
                    f,
                    "window plane length mismatch: expected {expected}, got {actual}"
                )
            }
            Self::HaloMismatch { expected, actual } => {
                write!(f, "window halo mismatch: expected {expected}, got {actual}")
            }
        }
    }
}

impl std::error::Error for WindowLayoutError {}

/// Checked spatial layout of a halo-padded sampled plane and its cropped core output.
///
/// Guarantees checked arithmetic so `sampled_w = core_w + 2 * halo`, `sampled_h = core_h + 2 * halo`,
/// dense row `stride == sampled_w`, and both `sampled_len()` and `core_len()` fit in `usize`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WindowLayout {
    core_w: usize,
    core_h: usize,
    halo: usize,
    sampled_w: usize,
    sampled_h: usize,
    stride: usize,
    sampled_len: usize,
    core_len: usize,
}

impl WindowLayout {
    /// Construct a validated dense row-major layout where `sampled = core + 2 * halo` and
    /// `stride == sampled_w`.
    pub fn new(core_w: usize, core_h: usize, halo: usize) -> Result<Self, WindowLayoutError> {
        let overflow = || WindowLayoutError::Overflow {
            core_w,
            core_h,
            halo,
        };
        let two_halo = halo.checked_mul(2).ok_or_else(overflow)?;
        let sampled_w = core_w.checked_add(two_halo).ok_or_else(overflow)?;
        let sampled_h = core_h.checked_add(two_halo).ok_or_else(overflow)?;
        let sampled_len = sampled_w.checked_mul(sampled_h).ok_or_else(overflow)?;
        let core_len = core_w.checked_mul(core_h).ok_or_else(overflow)?;
        Ok(Self {
            core_w,
            core_h,
            halo,
            sampled_w,
            sampled_h,
            stride: sampled_w,
            sampled_len,
            core_len,
        })
    }

    /// Core (cropped) output width in pixels.
    #[inline]
    pub const fn core_w(&self) -> usize {
        self.core_w
    }

    /// Core (cropped) output height in pixels.
    #[inline]
    pub const fn core_h(&self) -> usize {
        self.core_h
    }

    /// Symmetric halo radius in pixels around the core output.
    #[inline]
    pub const fn halo(&self) -> usize {
        self.halo
    }

    /// Sampled (padded) width in pixels (`core_w + 2 * halo`).
    #[inline]
    pub const fn sampled_w(&self) -> usize {
        self.sampled_w
    }

    /// Sampled (padded) height in pixels (`core_h + 2 * halo`).
    #[inline]
    pub const fn sampled_h(&self) -> usize {
        self.sampled_h
    }

    /// Dense row stride of the sampled plane (`sampled_w`).
    #[inline]
    pub const fn stride(&self) -> usize {
        self.stride
    }

    /// Exact element count of the sampled (padded) plane (`sampled_w * sampled_h`).
    #[inline]
    pub const fn sampled_len(&self) -> usize {
        self.sampled_len
    }

    /// Exact element count of the core output plane (`core_w * core_h`).
    #[inline]
    pub const fn core_len(&self) -> usize {
        self.core_len
    }
}

/// Borrowed halo-padded `f32` plane validated against its [`WindowLayout`].
#[derive(Debug, Clone, Copy)]
pub struct PaddedPlane<'a> {
    data: &'a [f32],
    layout: WindowLayout,
}

impl<'a> PaddedPlane<'a> {
    /// Wrap `data` after verifying `data.len() == layout.sampled_len()`.
    pub fn new(data: &'a [f32], layout: WindowLayout) -> Result<Self, WindowLayoutError> {
        if data.len() != layout.sampled_len() {
            return Err(WindowLayoutError::LengthMismatch {
                expected: layout.sampled_len(),
                actual: data.len(),
            });
        }
        Ok(Self { data, layout })
    }

    /// Wrap `data` after verifying both `layout.halo() == expected_halo` and exact slice length.
    pub fn with_halo(
        data: &'a [f32],
        layout: WindowLayout,
        expected_halo: usize,
    ) -> Result<Self, WindowLayoutError> {
        if layout.halo() != expected_halo {
            return Err(WindowLayoutError::HaloMismatch {
                expected: expected_halo,
                actual: layout.halo(),
            });
        }
        Self::new(data, layout)
    }

    /// Validated sampled slice of length `layout.sampled_len()`.
    #[inline]
    pub const fn as_slice(&self) -> &'a [f32] {
        self.data
    }

    /// Checked layout describing this plane.
    #[inline]
    pub const fn layout(&self) -> WindowLayout {
        self.layout
    }
}

/// Owned core output `f32` plane sized to `layout.core_len()`.
#[derive(Debug, Clone)]
pub struct CorePlane {
    data: Vec<f32>,
    layout: WindowLayout,
}

impl CorePlane {
    /// Allocate a `NaN`-filled core buffer of exact length `layout.core_len()`.
    pub fn new_nan(layout: WindowLayout) -> Self {
        Self {
            data: vec![f32::NAN; layout.core_len()],
            layout,
        }
    }

    /// Wrap an existing buffer after verifying `data.len() == layout.core_len()`.
    pub fn from_vec(data: Vec<f32>, layout: WindowLayout) -> Result<Self, WindowLayoutError> {
        if data.len() != layout.core_len() {
            return Err(WindowLayoutError::LengthMismatch {
                expected: layout.core_len(),
                actual: data.len(),
            });
        }
        Ok(Self { data, layout })
    }

    /// Checked layout describing this plane.
    #[inline]
    pub const fn layout(&self) -> WindowLayout {
        self.layout
    }

    /// Core output slice of length `layout.core_len()`.
    #[inline]
    pub fn as_slice(&self) -> &[f32] {
        &self.data
    }

    /// Mutable core output slice of length `layout.core_len()`.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        &mut self.data
    }

    /// Consume the wrapper and return the backing `Vec<f32>`.
    #[inline]
    pub fn into_vec(self) -> Vec<f32> {
        self.data
    }
}

#[derive(Debug)]
pub struct BuiltZarrRectCoords {
    pub coords: ZarrRectCoords,
    pub layout: WindowLayout,
    pub grid_w: usize,
    pub grid_h: usize,
    pub wx0: u32,
    pub wy0: u32,
    pub wx1: u32,
    pub wy1: u32,
    pub lon_wrap_shift: bool,
    pub x_topology: AxisTopology,
    /// When present, skip this interior gap and fetch only the two seam strips.
    pub(super) skip_columns: Option<std::ops::Range<u32>>,
    pub fallback_scale: (f32, f32),
    pub(super) native_footprint: bool,
    pub(super) footprint_sizes: Option<(Vec<f32>, Vec<f32>)>,
}

pub(super) fn native_footprint_plane(
    src: &BandSource<'_>,
    w: usize,
    h: usize,
    mode: ResampleMode,
    round_integer: bool,
) -> Vec<f32> {
    (0..w * h)
        .map(|i| {
            cogzilla_kernel::render::sample_native_footprint_f32(src, i, w, h, mode, round_integer)
        })
        .collect()
}

impl BuiltZarrRectCoords {
    fn sample_footprints<T: Copy>(
        &self,
        missing: T,
        sample: impl Fn(f32, f32, f32, f32) -> T,
    ) -> Option<Vec<T>> {
        let (widths, heights) = self.footprint_sizes.as_ref()?;
        let mut plane = vec![missing; self.layout.sampled_len()];
        self.coords
            .for_each_uv(self.grid_w, self.grid_h, |i, u, v| {
                plane[i] = sample(u, v, widths[i % self.grid_w], heights[i / self.grid_w]);
            });
        Some(plane)
    }

    pub fn sample_plane_cpu(
        &self,
        src: &BandSource<'_>,
        mode: ResampleMode,
        complex_mode: Option<cogzilla_raster::ComplexMode>,
    ) -> Vec<f32> {
        if self.native_footprint && complex_mode.is_none() && !src.is_complex() {
            return native_footprint_plane(src, self.grid_w, self.grid_h, mode, false);
        }
        if let Some(plane) = self.sample_footprints(f32::NAN, |u, v, sx, sy| {
            sample_zarr_scalar(src, u, v, sx, sy, mode, complex_mode)
        }) {
            return plane;
        }
        self.coords.sample_plane_cpu_with_fallback(
            src,
            self.grid_w,
            self.grid_h,
            mode,
            complex_mode,
            self.fallback_scale,
        )
    }

    pub fn sample_plane_cpu_f64(&self, src: &BandSource<'_>, mode: ResampleMode) -> Vec<f64> {
        self.sample_plane_cpu_f64_typed(src, mode, false, None)
    }

    pub(super) fn sample_plane_cpu_f64_typed(
        &self,
        src: &BandSource<'_>,
        mode: ResampleMode,
        integer: bool,
        complex_mode: Option<cogzilla_raster::ComplexMode>,
    ) -> Vec<f64> {
        if self.native_footprint && complex_mode.is_none() && !src.is_complex() {
            return (0..self.grid_w * self.grid_h)
                .map(|i| {
                    cogzilla_kernel::render::sample_native_footprint(
                        src,
                        i,
                        self.grid_w,
                        self.grid_h,
                        mode,
                        integer,
                    )
                })
                .collect();
        }
        let sample = |u: f32, v: f32, sx: f32, sy: f32| match complex_mode {
            Some(cm) => {
                cogzilla_kernel::sample_complex_f64_general_scaled(src, u, v, sx, sy, mode, cm)
            }
            None => sample_f64_scaled(src, u.into(), v.into(), sx.into(), sy.into(), mode),
        };
        self.sample_footprints(f64::NAN, sample).unwrap_or_else(|| {
            self.coords.sample_scaled_f64(
                src,
                self.grid_w,
                self.grid_h,
                self.fallback_scale,
                sample,
            )
        })
    }
}

/// Parameters for [`build_zarr_rect_coords`].
#[derive(Debug, Clone, Copy)]
pub struct ZarrRectCoordsParams<'a> {
    pub dst_crs: &'a CrsModel,
    pub dst_bounds: [f64; 4],
    pub geo: &'a ZarrGeo,
    pub out_w: u32,
    pub out_h: u32,
    pub halo: usize,
    pub poly_mask: Option<&'a PolygonMask>,
    pub resample: ResampleMode,
}

fn estimate_fallback_scale(
    geo: &ZarrGeo,
    dst_crs: &CrsModel,
    dst_bounds: [f64; 4],
    out_w: u32,
    out_h: u32,
) -> (f32, f32) {
    let [min_x, min_y, max_x, max_y] = dst_bounds;
    let step_x = (max_x - min_x) / (out_w.max(1) as f64);
    let step_y = (max_y - min_y) / (out_h.max(1) as f64);
    let cx = 0.5 * (min_x + max_x);
    let cy = 0.5 * (min_y + max_y);
    let same_3857 = *dst_crs == CrsModel::WEB_MERCATOR && geo.crs.model == CrsModel::WEB_MERCATOR;
    let same_geo = dst_crs.is_wgs84_degrees() && geo.crs.model.is_wgs84_degrees();
    let project = |dx: f64, dy: f64| -> Option<(f64, f64)> {
        let (sx, sy) = if same_3857 || same_geo {
            (dx, dy)
        } else {
            let (lon, lat) = dst_crs.to_lonlat_deg_raw(dx, dy);
            if !lon.is_finite() || !lat.is_finite() {
                return None;
            }
            geo.crs.model.from_lonlat_deg_raw(lon, lat)
        };
        geo.crs_to_pixel(sx, sy)
    };
    let topology = geo.x_topology();
    let distance = |(c0, r0): (f64, f64), (c1, r1): (f64, f64)| {
        usable_or(topology.local_delta(c0, c1).hypot(r1 - r0) as f32, 1.)
    };
    // Native angular widths retain the winding number even for a full-turn pixel.
    let sx = if same_geo
        && let cogzilla_zarr::ZarrGrid::Regular(aff) = &geo.grid
        && aff.is_axis_aligned()
    {
        usable_or((step_x / aff.a).abs() as f32, 1.)
    } else {
        match (
            project(cx - 0.5 * step_x, cy),
            project(cx + 0.5 * step_x, cy),
        ) {
            (Some(a), Some(b)) => distance(a, b),
            _ => 1.0,
        }
    };
    let sy = match (
        project(cx, cy + 0.5 * step_y),
        project(cx, cy - 0.5 * step_y),
    ) {
        (Some(a), Some(b)) => distance(a, b),
        _ => 1.0,
    };
    (sx, sy)
}

// Each destination interval maps to a generally asymmetric interval about its mapped
// centre. Use the midpoint and width of its mapped edges for the footprint kernel.
fn rectilinear_footprints(
    p: &ZarrRectCoordsParams<'_>,
    layout: WindowLayout,
) -> Option<BuiltZarrRectCoords> {
    let cogzilla_zarr::ZarrGrid::Rectilinear1D(rect) = &p.geo.grid else {
        return None;
    };
    let same = p.dst_crs == &p.geo.crs.model;
    if !same && !super::grid::is_separable_crs_pair(p.dst_crs, &p.geo.crs.model) {
        return None;
    }
    let [x0, y0, x1, y1] = p.dst_bounds;
    let dx = (x1 - x0) / f64::from(p.out_w);
    let dy = (y0 - y1) / f64::from(p.out_h);
    let edge = |start: f64, step: f64, i: usize| start + (i as f64 - p.halo as f64) * step;
    let lon_domain = p.geo.lon_domain();
    let axis = |edges: Vec<f64>, size: u32, ascending: bool| {
        let mut lo = size;
        let mut hi = 0;
        let mut centers = Vec::with_capacity(edges.len() - 1);
        let mut widths = Vec::with_capacity(edges.len() - 1);
        for pair in edges.windows(2) {
            let (a, b) = (pair[0], pair[1]);
            if !a.is_finite() || !b.is_finite() || ((b < a) == ascending && a != b) {
                return None; // Projection or longitude seam: use the general coordinate plan.
            }
            let a = a.clamp(0.0, f64::from(size));
            let b = b.clamp(0.0, f64::from(size));
            centers.push(if a == b {
                f32::NAN
            } else {
                (a.midpoint(b) - 0.5) as f32
            });
            widths.push((b - a).abs() as f32);
            if a != b {
                lo = lo.min(a.min(b).floor() as u32);
                hi = hi.max(a.max(b).ceil() as u32);
            }
        }
        Some((centers, widths, lo, hi))
    };
    // On a closed global axis, move the whole output by full turns rather than edge by edge, so
    // an output ending on the seam does not have its last edge wrapped to the other end.
    let turn = if same && rect.x.is_periodic() {
        360.0 * ((x0.midpoint(x1) - rect.x.min_val) / 360.0).floor()
    } else {
        0.0
    };
    let x_edges = (0..=layout.sampled_w())
        .map(|i| {
            let x = edge(x0, dx, i) - turn;
            if same {
                let x = if (rect.x.min_val..=rect.x.max_val).contains(&x) {
                    x
                } else {
                    lon_domain.wrap(x)
                };
                rect.x.coord_to_pixel(x)
            } else {
                super::grid::map_separable_x_val(p.geo, p.dst_crs, x).unwrap_or(f64::NAN)
            }
        })
        .collect();
    let y_edges = (0..=layout.sampled_h())
        .map(|i| {
            let y = edge(y1, dy, i);
            if same {
                rect.y.coord_to_pixel(y)
            } else {
                super::grid::map_separable_y_val(p.geo, p.dst_crs, x0.midpoint(x1), y)
                    .unwrap_or(f64::NAN)
            }
        })
        .collect();
    let (u_cols, widths, wx0, wx1) = axis(x_edges, p.geo.width, rect.x.ascending == (dx > 0.0))?;
    let (v_rows, heights, wy0, wy1) = axis(y_edges, p.geo.height, rect.y.ascending == (dy > 0.0))?;
    #[cfg(not(feature = "zonal"))]
    let coords = ZarrRectCoords::Separable { u_cols, v_rows };
    #[cfg(feature = "zonal")]
    let coords = if let Some(mask) = p.poly_mask {
        let w = layout.sampled_w();
        let h = layout.sampled_h();
        let bounds = [
            edge(x0, dx, 0),
            edge(y1, dy, h),
            edge(x0, dx, w),
            edge(y1, dy, 0),
        ];
        let (mut mask_bits, _) = mask.rasterize_all_touched_bits_in_crs(w, h, bounds, p.dst_crs);
        for i in 0..layout.sampled_len() {
            if !u_cols[i % w].is_finite() || !v_rows[i / w].is_finite() {
                mask_bits[i >> 5] &= !(1 << (i & 31));
            }
        }
        if mask_bits.iter().all(|&bits| bits == 0) {
            return None;
        }
        ZarrRectCoords::SeparableMasked {
            u_cols,
            v_rows,
            mask_bits,
        }
    } else {
        ZarrRectCoords::Separable { u_cols, v_rows }
    };
    Some(BuiltZarrRectCoords {
        coords,
        layout,
        grid_w: layout.sampled_w(),
        grid_h: layout.sampled_h(),
        wx0,
        wy0,
        wx1,
        wy1,
        lon_wrap_shift: p.geo.lon_0_360,
        x_topology: p.geo.x_topology(),
        skip_columns: None,
        fallback_scale: (1.0, 1.0),
        native_footprint: false,
        footprint_sizes: Some((widths, heights)),
    })
}

pub fn build_zarr_rect_coords(
    params: &ZarrRectCoordsParams<'_>,
) -> Result<Option<BuiltZarrRectCoords>, cogzilla_zarr::ZarrError> {
    build_rect_coords(params, false)
}

pub(super) fn build_rect_coords(
    params: &ZarrRectCoordsParams<'_>,
    native_preview: bool,
) -> Result<Option<BuiltZarrRectCoords>, cogzilla_zarr::ZarrError> {
    let ZarrRectCoordsParams {
        dst_crs,
        dst_bounds,
        geo,
        out_w,
        out_h,
        halo,
        poly_mask,
        resample,
    } = *params;
    let layout = WindowLayout::new(out_w as usize, out_h as usize, halo).map_err(|e| {
        cogzilla_zarr::ZarrError::InvalidSelection {
            detail: e.to_string(),
        }
    })?;
    // Regular Zarr previews also arrive as a request for the full source bounds.
    let native_preview = native_preview
        || (resample.is_footprint()
            && halo == 0
            && poly_mask.is_none()
            && *dst_crs == geo.crs.model
            && dst_bounds == geo.bounds
            && matches!(&geo.grid, cogzilla_zarr::ZarrGrid::Regular(a)
                if a.is_axis_aligned() && a.a > 0. && a.e < 0.));
    if !native_preview
        && resample.is_footprint()
        && let Some(built) = rectilinear_footprints(params, layout)
    {
        return Ok((built.wx0 < built.wx1 && built.wy0 < built.wy1).then_some(built));
    }
    let Some((coords, (mut wx0, mut wy0, mut wx1, mut wy1))) =
        plan_zarr_rect_uv(&ZarrRectUvParams {
            geo,
            dst_crs,
            dst_bounds,
            out_w,
            out_h,
            halo,
            poly_mask,
            native_preview,
            pad: 2,
        })
    else {
        return Ok(None);
    };
    let grid_w = layout.sampled_w();
    let grid_h = layout.sampled_h();
    let lon_wrap_shift = geo.lon_0_360;
    let fallback_scale = if grid_w <= 1 || grid_h <= 1 {
        estimate_fallback_scale(geo, dst_crs, dst_bounds, out_w, out_h)
    } else {
        (1.0, 1.0)
    };
    let x_topology = geo.x_topology();
    let (max_sx, max_sy) = coords.max_scale(
        grid_w,
        grid_h,
        (geo.width, geo.height),
        x_topology,
        fallback_scale,
    );
    let (pad_x, pad_y) = zarr_resample_pad(resample, max_sx, max_sy);
    let extra_x = pad_x.saturating_sub(2);
    let extra_y = pad_y.saturating_sub(2);
    wx0 = wx0.saturating_sub(extra_x);
    wy0 = wy0.saturating_sub(extra_y);
    wx1 = wx1.saturating_add(extra_x).min(geo.width);
    wy1 = wy1.saturating_add(extra_y).min(geo.height);
    let mut skip_columns = None;
    if let Some(n) = x_topology.unique_samples() {
        let width = n as u32;
        if wx0 == 0 || wx1 >= width {
            // A single min/max box would fetch the entire globe at the seam.
            // Split only when the padded support leaves a real gap in the middle.
            let us = match &coords {
                ZarrRectCoords::Separable { u_cols, .. }
                | ZarrRectCoords::SeparableMasked { u_cols, .. } => u_cols,
                ZarrRectCoords::Exact2D { u_map, .. } => u_map,
            };
            let mut left_end = 0;
            let mut right_start = width;
            let pad = if resample == ResampleMode::Nearest {
                0
            } else {
                pad_x
            };
            for &u in us.iter().filter(|v| v.is_finite()) {
                let col = (cogzilla_kernel::nearest_index(u).max(0) as u32).min(width - 1);
                if col < width / 2 {
                    left_end = left_end.max(col.saturating_add(1).saturating_add(pad));
                    right_start = right_start.min(width.saturating_sub(pad.saturating_sub(col)));
                } else {
                    right_start = right_start.min(col.saturating_sub(pad));
                    left_end = left_end.max(pad.saturating_sub(width - 1 - col));
                }
            }
            if left_end > 0 && right_start < width {
                wx0 = 0;
                wx1 = width;
                if left_end < right_start {
                    skip_columns = Some(left_end..right_start);
                }
            }
        }
    }
    Ok(Some(BuiltZarrRectCoords {
        coords,
        layout,
        grid_w,
        grid_h,
        wx0,
        wy0,
        wx1,
        wy1,
        lon_wrap_shift,
        x_topology,
        skip_columns,
        fallback_scale,
        native_footprint: native_preview
            && resample.is_footprint()
            && halo == 0
            && poly_mask.is_none(),
        footprint_sizes: None,
    }))
}

#[cfg(test)]
mod tests;
