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

