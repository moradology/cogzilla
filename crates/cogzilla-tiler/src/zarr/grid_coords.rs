//! Zarr rectangular coordinate maps (`ZarrRectCoords`), polygon mask packing, and CPU samplers.

use cogzilla_kernel::{
    BandSource, ResampleMode, exact_coord_scale, kernel_widens, sample_complex_general_scaled,
    sample_f64_scaled, sample_general_scaled, widened_kernel_radius,
};
use cogzilla_proj::CrsModel;
use cogzilla_raster::SampleType;
use cogzilla_zarr::{ZarrExactInt64Window, ZarrGeo};
use cogzilla_zonal::PolygonMask;

use super::grid::{ZarrRectPlan, ZarrRectUvParams, plan_zarr_rect_uv};

/// Source-pixel fetch margin `(pad_x, pad_y)` required around `[min_u..max_u, min_v..max_v]`
/// so footprint reductions and widened downsampling kernels see every contributing source pixel.
#[inline]
pub(super) fn zarr_resample_pad(mode: ResampleMode, sx: f32, sy: f32) -> (u32, u32) {
    let sx = if sx.is_finite() { sx.abs() } else { 1.0 };
    let sy = if sy.is_finite() { sy.abs() } else { 1.0 };
    if kernel_widens(mode, sx, sy) {
        let px = (widened_kernel_radius(mode, sx).ceil() as u32)
            .saturating_add(1)
            .max(2);
        let py = (widened_kernel_radius(mode, sy).ceil() as u32)
            .saturating_add(1)
            .max(2);
        (px, py)
    } else if matches!(
        mode,
        ResampleMode::Average
            | ResampleMode::Mode
            | ResampleMode::Rms
            | ResampleMode::Min
            | ResampleMode::Max
            | ResampleMode::Med
            | ResampleMode::Q1
            | ResampleMode::Q3
            | ResampleMode::Sum
    ) {
        let px = ((0.5 * sx).ceil() as u32).saturating_add(1).max(2);
        let py = ((0.5 * sy).ceil() as u32).saturating_add(1).max(2);
        (px, py)
    } else if mode == ResampleMode::Lanczos {
        (3, 3)
    } else {
        (2, 2)
    }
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
pub(crate) fn axis_steps_1d(coords: &[f32], len: usize, src_dim: u32, fallback: f32) -> Vec<f32> {
    let n = len.min(coords.len());
    let fb = usable_or(fallback, 1.0);
    let mut steps = vec![fb; len];
    let jump_thresh = 0.25 * (src_dim.max(4) as f32);
    for i in 0..n {
        let c = coords[i];
        if !c.is_finite() {
            continue;
        }
        let d_prev = (i > 0 && coords[i - 1].is_finite()).then(|| (c - coords[i - 1]).abs());
        let d_next = (i + 1 < n && coords[i + 1].is_finite()).then(|| (coords[i + 1] - c).abs());
        steps[i] = match (d_prev.filter(|&d| usable_step(d)), d_next.filter(|&d| usable_step(d))) {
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
                    let dp2 = (coords[i - 1] - coords[i - 2]).abs();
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
                    let dn2 = (coords[i + 2] - coords[i + 1]).abs();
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
#[allow(clippy::too_many_arguments)]
fn diff_2d_axis(
    u: f32,
    v: f32,
    prev: Option<(f32, f32)>,
    next: Option<(f32, f32)>,
    jump_x: f32,
    jump_y: f32,
) -> Option<(f32, f32)> {
    let p_ok = prev.filter(|&(pu, pv)| pu.is_finite() && pv.is_finite());
    let n_ok = next.filter(|&(nu, nv)| nu.is_finite() && nv.is_finite());
    match (p_ok, n_ok) {
        (Some((pu, pv)), Some((nu, nv))) => {
            let dp = (u - pu, v - pv);
            let dn = (nu - u, nv - v);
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
        (Some((pu, pv)), None) => Some((u - pu, v - pv)),
        (None, Some((nu, nv))) => Some((nu - u, nv - v)),
        (None, None) => None,
    }
}

/// Compute local source-pixel footprint `(sx, sy)` at pixel `(px, py)` of a dense 2D `(u_map, v_map)`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn exact2d_pixel_scale(
    u_map: &[f32],
    v_map: &[f32],
    grid_w: usize,
    grid_h: usize,
    px: usize,
    py: usize,
    src_w: u32,
    src_h: u32,
    fallback: (f32, f32),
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

    let dx_opt = diff_2d_axis(u, v, prev_x, next_x, jump_x, jump_y);
    let dy_opt = diff_2d_axis(u, v, prev_y, next_y, jump_x, jump_y);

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

impl ZarrRectCoords {
    #[inline]
    fn for_each_uv(&self, grid_w: usize, grid_h: usize, mut f: impl FnMut(usize, f32, f32)) {
        match self {
            Self::Separable { u_cols, v_rows } => {
                for (py, &v) in v_rows.iter().enumerate().take(grid_h) {
                    if !v.is_finite() {
                        continue;
                    }
                    let row_off = py * grid_w;
                    for (px, &u) in u_cols.iter().enumerate().take(grid_w) {
                        if u.is_finite() {
                            f(row_off + px, u, v);
                        }
                    }
                }
            }
            Self::SeparableMasked {
                u_cols,
                v_rows,
                mask_bits,
            } => {
                for (py, &v) in v_rows.iter().enumerate().take(grid_h) {
                    if !v.is_finite() {
                        continue;
                    }
                    let row_off = py * grid_w;
                    for (px, &u) in u_cols.iter().enumerate().take(grid_w) {
                        let idx = row_off + px;
                        if (mask_bits[idx >> 5] >> (idx & 31)) & 1 != 0 && u.is_finite() {
                            f(idx, u, v);
                        }
                    }
                }
            }
            Self::Exact2D { u_map, v_map } => {
                for (i, (&u, &v)) in u_map.iter().zip(v_map.iter()).enumerate().take(grid_w * grid_h)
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
        src_w: u32,
        src_h: u32,
        fallback_scale: (f32, f32),
        mut f: impl FnMut(usize, f32, f32, f32, f32),
    ) {
        match self {
            Self::Separable { u_cols, v_rows } => {
                let sx_cols = axis_steps_1d(u_cols, grid_w, src_w, fallback_scale.0);
                let sy_rows = axis_steps_1d(v_rows, grid_h, src_h, fallback_scale.1);
                for (py, &v) in v_rows.iter().enumerate().take(grid_h) {
                    if !v.is_finite() {
                        continue;
                    }
                    let sy = sy_rows[py];
                    let row_off = py * grid_w;
                    for (px, &u) in u_cols.iter().enumerate().take(grid_w) {
                        if u.is_finite() {
                            f(row_off + px, u, v, sx_cols[px], sy);
                        }
                    }
                }
            }
            Self::SeparableMasked {
                u_cols,
                v_rows,
                mask_bits,
            } => {
                let sx_cols = axis_steps_1d(u_cols, grid_w, src_w, fallback_scale.0);
                let sy_rows = axis_steps_1d(v_rows, grid_h, src_h, fallback_scale.1);
                for (py, &v) in v_rows.iter().enumerate().take(grid_h) {
                    if !v.is_finite() {
                        continue;
                    }
                    let sy = sy_rows[py];
                    let row_off = py * grid_w;
                    for (px, &u) in u_cols.iter().enumerate().take(grid_w) {
                        let idx = row_off + px;
                        if (mask_bits[idx >> 5] >> (idx & 31)) & 1 != 0 && u.is_finite() {
                            f(idx, u, v, sx_cols[px], sy);
                        }
                    }
                }
            }
            Self::Exact2D { u_map, v_map } => {
                let global_fb = if grid_w > 1 && grid_h > 1 {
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
                                u_map, v_map, grid_w, grid_h, px, py, src_w, src_h, fb,
                            );
                            f(i, u, v, sx, sy);
                        }
                    }
                }
            }
        }
    }

    /// Maximum `(sx, sy)` source-pixel footprint across the grid (used to size chunk fetch padding).
    pub(crate) fn max_scale(
        &self,
        grid_w: usize,
        grid_h: usize,
        src_w: u32,
        src_h: u32,
        fallback_scale: (f32, f32),
    ) -> (f32, f32) {
        match self {
            Self::Separable { u_cols, v_rows } | Self::SeparableMasked { u_cols, v_rows, .. } => {
                let sx_cols = axis_steps_1d(u_cols, grid_w, src_w, fallback_scale.0);
                let sy_rows = axis_steps_1d(v_rows, grid_h, src_h, fallback_scale.1);
                let max_sx = sx_cols
                    .into_iter()
                    .filter(|s| s.is_finite())
                    .fold(1.0f32, f32::max);
                let max_sy = sy_rows
                    .into_iter()
                    .filter(|s| s.is_finite())
                    .fold(1.0f32, f32::max);
                (max_sx, max_sy)
            }
            Self::Exact2D { u_map, v_map } => {
                let mut max_sx = usable_or(fallback_scale.0, 1.0);
                let mut max_sy = usable_or(fallback_scale.1, 1.0);
                if grid_w > 1 && grid_h > 1 {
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
            src.ifd_w().max(0) as u32,
            src.ifd_h().max(0) as u32,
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
        let mut plane = vec![f64::NAN; grid_w * grid_h];
        self.for_each_uv_scaled(
            grid_w,
            grid_h,
            src.ifd_w().max(0) as u32,
            src.ifd_h().max(0) as u32,
            fallback_scale,
            |i, u, v, sx, sy| {
                plane[i] = sample_f64_scaled(src, u as f64, v as f64, sx as f64, sy as f64, mode);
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

#[derive(Debug)]
pub struct BuiltZarrRectCoords {
    pub coords: ZarrRectCoords,
    pub grid_w: usize,
    pub grid_h: usize,
    pub wx0: u32,
    pub wy0: u32,
    pub wx1: u32,
    pub wy1: u32,
    pub lon_wrap_shift: bool,
    pub fallback_scale: (f32, f32),
}

impl BuiltZarrRectCoords {
    pub fn sample_plane_cpu(
        &self,
        src: &BandSource<'_>,
        mode: ResampleMode,
        complex_mode: Option<cogzilla_raster::ComplexMode>,
    ) -> Vec<f32> {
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
        self.coords.sample_plane_cpu_f64_with_fallback(
            src,
            self.grid_w,
            self.grid_h,
            mode,
            self.fallback_scale,
        )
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
    let same_3857 =
        matches!(dst_crs, CrsModel::Epsg3857) && matches!(geo.crs.model, CrsModel::Epsg3857);
    let same_geo = dst_crs.is_wgs84_degrees() && geo.crs.model.is_wgs84_degrees();
    let project = |dx: f64, dy: f64| -> Option<(f64, f64)> {
        let (sx, sy) = if same_3857 || same_geo {
            (dx, dy)
        } else {
            let (lon, lat) = dst_crs.to_lonlat_deg(dx, dy);
            if !lon.is_finite() || !lat.is_finite() {
                return None;
            }
            geo.crs.model.from_lonlat_deg(lon, lat)
        };
        geo.crs_to_pixel(sx, sy)
    };
    let sx = match (project(cx - 0.5 * step_x, cy), project(cx + 0.5 * step_x, cy)) {
        (Some((c0, r0)), Some((c1, r1))) => usable_or((c1 - c0).hypot(r1 - r0) as f32, 1.0),
        _ => 1.0,
    };
    let sy = match (project(cx, cy + 0.5 * step_y), project(cx, cy - 0.5 * step_y)) {
        (Some((c0, r0)), Some((c1, r1))) => usable_or((c1 - c0).hypot(r1 - r0) as f32, 1.0),
        _ => 1.0,
    };
    (sx, sy)
}

pub fn build_zarr_rect_coords(
    params: &ZarrRectCoordsParams<'_>,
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
    let Some(plan) = plan_zarr_rect_uv(&ZarrRectUvParams {
        geo,
        dst_crs,
        dst_bounds,
        out_w,
        out_h,
        halo,
        poly_mask,
        native_preview: false,
        pad: 2,
    }) else {
        return Ok(None);
    };
    let grid_w = (out_w as usize) + 2 * halo;
    let grid_h = (out_h as usize) + 2 * halo;
    let lon_wrap_shift = geo.lon_0_360;
    let fallback_scale = if grid_w <= 1 || grid_h <= 1 {
        estimate_fallback_scale(geo, dst_crs, dst_bounds, out_w, out_h)
    } else {
        (1.0, 1.0)
    };
    let (coords, mut wx0, mut wy0, mut wx1, mut wy1) = match plan {
        ZarrRectPlan::Separable {
            u_cols,
            v_rows,
            wx0,
            wy0,
            wx1,
            wy1,
        } => (ZarrRectCoords::Separable { u_cols, v_rows }, wx0, wy0, wx1, wy1),
        ZarrRectPlan::Dense {
            u_coords,
            v_coords,
            wx0,
            wy0,
            wx1,
            wy1,
        } => (
            ZarrRectCoords::Exact2D {
                u_map: u_coords,
                v_map: v_coords,
            },
            wx0,
            wy0,
            wx1,
            wy1,
        ),
    };
    let (max_sx, max_sy) = coords.max_scale(grid_w, grid_h, geo.width, geo.height, fallback_scale);
    let (pad_x, pad_y) = zarr_resample_pad(resample, max_sx, max_sy);
    let extra_x = pad_x.saturating_sub(2);
    let extra_y = pad_y.saturating_sub(2);
    wx0 = wx0.saturating_sub(extra_x);
    wy0 = wy0.saturating_sub(extra_y);
    wx1 = wx1.saturating_add(extra_x).min(geo.width);
    wy1 = wy1.saturating_add(extra_y).min(geo.height);
    Ok(Some(BuiltZarrRectCoords {
        coords,
        grid_w,
        grid_h,
        wx0,
        wy0,
        wx1,
        wy1,
        lon_wrap_shift,
        fallback_scale,
    }))
}

#[cfg(test)]
mod tests {
    use cogzilla_raster::{Affine2D, AlignedF32Slab, BandData, BlockStats, DecodedBand};
    use cogzilla_zarr::{ChunkWindow, ExactInt64Block, ExactInt64BlockData, ZarrCrs, ZarrGrid};

    use super::*;

    fn regular_geo_wgs84(
        width: u32,
        height: u32,
        origin_x: f64,
        origin_y: f64,
        dx: f64,
        dy: f64,
        lon_0_360: bool,
    ) -> ZarrGeo {
        let aff = Affine2D {
            a: dx,
            b: 0.0,
            c: origin_x,
            d: 0.0,
            e: dy,
            f: origin_y,
        };
        let x1 = origin_x + dx * (width as f64);
        let y1 = origin_y + dy * (height as f64);
        ZarrGeo {
            crs: ZarrCrs {
                model: CrsModel::Geographic,
                epsg: Some(4326),
                description: "EPSG:4326".to_string(),
            },
            grid: ZarrGrid::Regular(aff),
            width,
            height,
            bounds: [
                origin_x.min(x1),
                origin_y.min(y1),
                origin_x.max(x1),
                origin_y.max(y1),
            ],
            x_dim: "lon".to_string(),
            y_dim: "lat".to_string(),
            lon_0_360,
            lon_wrap_shift: 0,
        }
    }

    fn make_f32_band(width: u32, height: u32, vals: &[f32]) -> DecodedBand {
        let mut slab = AlignedF32Slab::new_uninit(vals.len());
        slab.as_mut_slice().copy_from_slice(vals);
        DecodedBand {
            width,
            height,
            data: BandData::F32(slab),
            stats: BlockStats {
                all_nodata: false,
                no_nodata: vals.iter().all(|v| v.is_finite()),
                min: vals.iter().copied().fold(f32::INFINITY, f32::min),
                max: vals.iter().copied().fold(f32::NEG_INFINITY, f32::max),
            },
        }
    }

    #[test]
    fn zarr_resample_pad_covers_nearest_lanczos_reductions_widened_and_non_finite() {
        assert_eq!(zarr_resample_pad(ResampleMode::Nearest, 1.0, 1.0), (2, 2));
        assert_eq!(zarr_resample_pad(ResampleMode::Bilinear, 1.0, 1.0), (2, 2));
        assert_eq!(zarr_resample_pad(ResampleMode::Lanczos, 1.0, 1.0), (3, 3));

        // Non-finite scale safely defaults to 1.0.
        assert_eq!(
            zarr_resample_pad(ResampleMode::Bilinear, f32::NAN, f32::INFINITY),
            (2, 2)
        );

        // Footprint reduction modes scale as ceil(0.5 * s) + 1 (min 2).
        for mode in [
            ResampleMode::Average,
            ResampleMode::Min,
            ResampleMode::Max,
            ResampleMode::Sum,
            ResampleMode::Rms,
            ResampleMode::Med,
            ResampleMode::Q1,
            ResampleMode::Q3,
            ResampleMode::Mode,
        ] {
            assert_eq!(zarr_resample_pad(mode, 6.0, 4.0), (4, 3));
        }

        // Widened downsampling kernels grow beyond baseline padding.
        let (wx, wy) = zarr_resample_pad(ResampleMode::Bilinear, 8.0, 1.0);
        assert!(wx > 2, "expected widened x pad > 2, got {wx}");
        assert_eq!(wy, 2);
    }

    #[test]
    fn axis_steps_1d_handles_uniform_nonuniform_branch_cuts_and_nans() {
        // Uniform spacing
        let uniform = axis_steps_1d(&[0.0, 2.0, 4.0, 6.0], 4, 100, 1.0);
        assert_eq!(uniform, vec![2.0, 2.0, 2.0, 2.0]);

        // Non-uniform spacing: interior uses average of left/right diffs
        let nonunif = axis_steps_1d(&[0.0, 1.0, 3.0, 7.0], 4, 100, 1.0);
        assert!((nonunif[0] - 1.0).abs() < 1e-6);
        assert!((nonunif[1] - 1.5).abs() < 1e-6);
        assert!((nonunif[2] - 3.0).abs() < 1e-6);
        assert!((nonunif[3] - 4.0).abs() < 1e-6);

        // Interior branch-cut jump guard (src_dim=100 => jump_thresh=25.0)
        let jump_mid = axis_steps_1d(&[98.0, 99.0, 0.0, 1.0], 4, 100, 1.0);
        assert_eq!(jump_mid, vec![1.0, 1.0, 1.0, 1.0]);

        // Endpoint jump guards (both trailing and leading)
        let jump_tail = axis_steps_1d(&[0.0, 1.0, 99.0], 3, 100, 1.0);
        assert_eq!(jump_tail, vec![1.0, 1.0, 1.0]);
        let jump_head = axis_steps_1d(&[99.0, 1.0, 2.0], 3, 100, 1.0);
        assert_eq!(jump_head, vec![1.0, 1.0, 1.0]);

        // Isolated finite value and NaN entries fall back cleanly.
        let with_nans = axis_steps_1d(&[f32::NAN, 5.0, f32::NAN], 3, 100, 2.5);
        assert_eq!(with_nans, vec![2.5, 2.5, 2.5]);

        // Unusable fallback (0.0) clamps to 1.0.
        let bad_fb = axis_steps_1d(&[5.0], 1, 100, 0.0);
        assert_eq!(bad_fb, vec![1.0]);
    }

    #[test]
    fn exact2d_pixel_scale_handles_affine_rotated_jumps_and_nans() {
        // 3x3 affine grid: u = 2*px, v = 3*py
        let mut u_map = Vec::new();
        let mut v_map = Vec::new();
        for py in 0..3 {
            for px in 0..3 {
                u_map.push((px * 2) as f32);
                v_map.push((py * 3) as f32);
            }
        }
        let (sx, sy) = exact2d_pixel_scale(&u_map, &v_map, 3, 3, 1, 1, 100, 100, (1.0, 1.0));
        assert!((sx - 2.0).abs() < 1e-5);
        assert!((sy - 3.0).abs() < 1e-5);

        // 90-degree rotated grid: u = 2*py, v = 3*px
        let mut ru = Vec::new();
        let mut rv = Vec::new();
        for py in 0..3 {
            for px in 0..3 {
                ru.push((py * 2) as f32);
                rv.push((px * 3) as f32);
            }
        }
        let (rsx, rsy) = exact2d_pixel_scale(&ru, &rv, 3, 3, 1, 1, 100, 100, (1.0, 1.0));
        assert!((rsx - 2.0).abs() < 1e-5);
        assert!((rsy - 3.0).abs() < 1e-5);

        // Seam jump across x in u_map is suppressed by diff_2d_axis.
        let seam_u = vec![
            98.0, 99.0, 0.0, 1.0, // row 0
            98.0, 99.0, 0.0, 1.0, // row 1
        ];
        let seam_v = vec![
            0.0, 0.0, 0.0, 0.0, // row 0
            1.0, 1.0, 1.0, 1.0, // row 1
        ];
        let (ssx, ssy) = exact2d_pixel_scale(&seam_u, &seam_v, 4, 2, 1, 0, 100, 100, (1.0, 1.0));
        assert!((ssx - 1.0).abs() < 1e-5);
        assert!((ssy - 1.0).abs() < 1e-5);

        // Isolated finite pixel with NaN neighbors falls back to provided fallback.
        let nan_u = vec![f32::NAN; 9];
        let nan_v = vec![f32::NAN; 9];
        let (fx, fy) = exact2d_pixel_scale(&nan_u, &nan_v, 3, 3, 1, 1, 100, 100, (4.0, 5.0));
        assert_eq!((fx, fy), (4.0, 5.0));
    }

    #[test]
    fn zarr_rect_coords_cpu_samplers_and_bbox_source_variants() {
        let band = make_f32_band(2, 2, &[10.0, 20.0, 30.0, 40.0]);
        let blocks = [Some(&band)];
        let src = BandSource::try_new(2, 2, 2, 2, 0, 0, 1, 1, &blocks).expect("band source");

        // Separable
        let sep = ZarrRectCoords::Separable {
            u_cols: vec![0.0, 1.0],
            v_rows: vec![0.0, 1.0],
        };
        assert_eq!(sep.max_scale(2, 2, 2, 2, (1.0, 1.0)), (1.0, 1.0));
        assert_eq!(
            sep.sample_plane_cpu(&src, 2, 2, ResampleMode::Nearest, None),
            vec![10.0, 20.0, 30.0, 40.0]
        );
        assert_eq!(
            sep.sample_plane_cpu_f64(&src, 2, 2, ResampleMode::Nearest),
            vec![10.0, 20.0, 30.0, 40.0]
        );
        assert!(matches!(
            sep.as_bbox_coord_source(2, 2),
            crate::gpu::BboxCoordSource::Separable { .. }
        ));

        // SeparableMasked: enable only pixels 0 and 3 (bitmask 0b1001 = 9)
        let masked = ZarrRectCoords::SeparableMasked {
            u_cols: vec![0.0, 1.0],
            v_rows: vec![0.0, 1.0],
            mask_bits: vec![0b1001],
        };
        let masked_out = masked.sample_plane_cpu(&src, 2, 2, ResampleMode::Nearest, None);
        assert!((masked_out[0] - 10.0).abs() < 1e-5);
        assert!(masked_out[1].is_nan());
        assert!(masked_out[2].is_nan());
        assert!((masked_out[3] - 40.0).abs() < 1e-5);
        assert!(matches!(
            masked.as_bbox_coord_source(2, 2),
            crate::gpu::BboxCoordSource::SeparableMasked { .. }
        ));

        // Exact2D
        let exact = ZarrRectCoords::Exact2D {
            u_map: vec![1.0, 0.0, f32::NAN, 1.0],
            v_map: vec![0.0, 1.0, 0.0, 1.0],
        };
        let exact_out = exact.sample_plane_cpu(&src, 2, 2, ResampleMode::Nearest, None);
        assert!((exact_out[0] - 20.0).abs() < 1e-5);
        assert!((exact_out[1] - 30.0).abs() < 1e-5);
        assert!(exact_out[2].is_nan());
        assert!((exact_out[3] - 40.0).abs() < 1e-5);
        assert!(matches!(
            exact.as_bbox_coord_source(2, 2),
            crate::gpu::BboxCoordSource::Exact2D { .. }
        ));
    }

    #[test]
    fn sample_plane_cpu_exact_int64_preserves_64bit_precision_and_nodata() {
        let big_i64_a = (1i64 << 55) + 7;
        let big_i64_b = -(1i64 << 56) - 19;
        let nodata_i64 = -9999i64;
        let win_i64 = ZarrExactInt64Window {
            window: ChunkWindow {
                ifd_w: 2,
                ifd_h: 2,
                tile_w: 2,
                tile_h: 2,
                tx0: 0,
                ty0: 0,
                grid_w: 1,
                grid_h: 1,
            },
            dtype: SampleType::Int64,
            blocks: vec![Some(ExactInt64Block {
                data: ExactInt64BlockData::I64 {
                    data: vec![big_i64_a, nodata_i64, big_i64_b, 42].into_boxed_slice(),
                    nodata: vec![nodata_i64],
                    nodata_override: None,
                },
                width: 2,
                height: 2,
            })],
        };

        let coords = ZarrRectCoords::SeparableMasked {
            u_cols: vec![0.0, 1.0],
            v_rows: vec![0.0, 1.0],
            mask_bits: vec![0b0111], // pixel 3 masked out
        };
        match coords.sample_plane_cpu_exact_int64(&win_i64, 2, 2) {
            ZarrExactInt64Plane::I64 { vals, valid } => {
                assert_eq!(vals, vec![big_i64_a, 0, big_i64_b, 0]);
                assert_eq!(valid, vec![true, false, true, false]);
            }
            ZarrExactInt64Plane::U64 { .. } => panic!("expected I64 plane"),
        }

        let big_u64 = (1u64 << 60) + 13;
        let win_u64 = ZarrExactInt64Window {
            window: ChunkWindow {
                ifd_w: 2,
                ifd_h: 1,
                tile_w: 2,
                tile_h: 1,
                tx0: 0,
                ty0: 0,
                grid_w: 1,
                grid_h: 1,
            },
            dtype: SampleType::Uint64,
            blocks: vec![Some(ExactInt64Block {
                data: ExactInt64BlockData::U64 {
                    data: vec![big_u64, u64::MAX].into_boxed_slice(),
                    nodata: vec![u64::MAX],
                    nodata_override: None,
                },
                width: 2,
                height: 1,
            })],
        };
        let sep = ZarrRectCoords::Separable {
            u_cols: vec![0.0, 1.0],
            v_rows: vec![0.0],
        };
        match sep.sample_plane_cpu_exact_int64(&win_u64, 2, 1) {
            ZarrExactInt64Plane::U64 { vals, valid } => {
                assert_eq!(vals, vec![big_u64, 0]);
                assert_eq!(valid, vec![true, false]);
            }
            ZarrExactInt64Plane::I64 { .. } => panic!("expected U64 plane"),
        }
    }

    #[test]
    fn build_zarr_rect_coords_estimates_1x1_fallback_scale_and_expands_window() {
        let geo = regular_geo_wgs84(16, 16, 0.0, 16.0, 1.0, -1.0, true);

        // Disjoint bounds return Ok(None).
        let disjoint = build_zarr_rect_coords(&ZarrRectCoordsParams {
            dst_crs: &CrsModel::Geographic,
            dst_bounds: [100.0, 100.0, 110.0, 110.0],
            geo: &geo,
            out_w: 4,
            out_h: 4,
            halo: 0,
            poly_mask: None,
            resample: ResampleMode::Nearest,
        })
        .expect("no error");
        assert!(disjoint.is_none());

        // 1x1 output over a 6x4 source sub-region triggers estimate_fallback_scale.
        let single = build_zarr_rect_coords(&ZarrRectCoordsParams {
            dst_crs: &CrsModel::Geographic,
            dst_bounds: [5.0, 6.0, 11.0, 10.0],
            geo: &geo,
            out_w: 1,
            out_h: 1,
            halo: 0,
            poly_mask: None,
            resample: ResampleMode::Average,
        })
        .expect("ok")
        .expect("built");

        assert!(single.lon_wrap_shift);
        assert_eq!((single.grid_w, single.grid_h), (1, 1));
        assert!((single.fallback_scale.0 - 6.0).abs() < 1e-4);
        assert!((single.fallback_scale.1 - 4.0).abs() < 1e-4);
        // Average with sx=6 => pad_x=4 (extra=2), sy=4 => pad_y=3 (extra=1).
        assert!(single.wx0 < single.wx1 && single.wx1 <= 16);
        assert!(single.wy0 < single.wy1 && single.wy1 <= 16);

        // End-to-end sample_plane_cpu & sample_plane_cpu_f64 via BuiltZarrRectCoords.
        let vals: Vec<f32> = (0..256).map(|i| i as f32).collect();
        let band = make_f32_band(16, 16, &vals);
        let blocks = [Some(&band)];
        let src = BandSource::try_new(16, 16, 16, 16, 0, 0, 1, 1, &blocks).expect("src");
        let p32 = single.sample_plane_cpu(&src, ResampleMode::Nearest, None);
        let p64 = single.sample_plane_cpu_f64(&src, ResampleMode::Nearest);
        assert_eq!(p32.len(), 1);
        assert_eq!(p64.len(), 1);
        assert!(p32[0].is_finite() && (p32[0] as f64 - p64[0]).abs() < 1e-5);
    }
}

