//! Shared coordinate-planning, chunk-window bounds, and zoom-range helpers for Zarr grids (#783).
//!
//! Centralizes `ZarrGeo` pixel mapping across `/zarr/*` tiles, bbox/preview/contours/feature
//! renders, and `/stac/*` format-polymorphic Zarr assets so every consumer handles `Regular`,
//! `Rectilinear1D`, and `Curvilinear2D` grids identically.

use cogzilla_kernel::{BandSource, ResampleMode, exact_coord_scale, sample_general_scaled};
use cogzilla_proj::{AdaptiveGridConfig, CrsModel, fill_adaptive_grid};
use cogzilla_zarr::{ZarrGeo, ZarrGrid};
use cogzilla_zonal::PolygonMask;

use super::grid_coords::{axis_steps_1d, exact2d_pixel_scale, zarr_resample_pad};

pub(super) fn unshifted_crs(mut crs: &CrsModel) -> &CrsModel {
    while let CrsModel::DatumShifted { inner, .. } = crs {
        crs = inner;
    }
    crs
}

/// Precomputed `(u, v)` source-pixel coordinate plan for a rectangular output grid
/// `(out_w × out_h)` plus `halo` border pixels, along with the covering source window `[wx0..wx1, wy0..wy1]`.
#[derive(Debug)]
pub enum ZarrRectPlan {
    Separable {
        u_cols: Vec<f32>,
        v_rows: Vec<f32>,
        wx0: u32,
        wy0: u32,
        wx1: u32,
        wy1: u32,
    },
    Dense {
        u_coords: Vec<f32>,
        v_coords: Vec<f32>,
        wx0: u32,
        wy0: u32,
        wx1: u32,
        wy1: u32,
    },
}

impl ZarrRectPlan {
    pub fn window_bounds(&self) -> (u32, u32, u32, u32) {
        match *self {
            Self::Separable { wx0, wy0, wx1, wy1, .. }
            | Self::Dense { wx0, wy0, wx1, wy1, .. } => (wx0, wy0, wx1, wy1),
        }
    }

    pub fn expand_window_for_resample(
        &mut self,
        mode: ResampleMode,
        grid_w: usize,
        grid_h: usize,
        ifd_w: u32,
        ifd_h: u32,
    ) {
        let (max_sx, max_sy) = match self {
            Self::Separable { u_cols, v_rows, .. } => {
                let sx = axis_steps_1d(u_cols, grid_w, ifd_w, 1.0)
                    .into_iter()
                    .filter(|s| s.is_finite())
                    .fold(1.0f32, f32::max);
                let sy = axis_steps_1d(v_rows, grid_h, ifd_h, 1.0)
                    .into_iter()
                    .filter(|s| s.is_finite())
                    .fold(1.0f32, f32::max);
                (sx, sy)
            }
            Self::Dense { u_coords, v_coords, .. } => {
                if grid_w > 1 && grid_h > 1 {
                    exact_coord_scale(u_coords, v_coords, grid_w, grid_h)
                } else {
                    (1.0, 1.0)
                }
            }
        };
        let (pad_x, pad_y) = zarr_resample_pad(mode, max_sx, max_sy);
        let extra_x = pad_x.saturating_sub(2);
        let extra_y = pad_y.saturating_sub(2);
        match self {
            Self::Separable { wx0, wy0, wx1, wy1, .. }
            | Self::Dense { wx0, wy0, wx1, wy1, .. } => {
                *wx0 = wx0.saturating_sub(extra_x);
                *wy0 = wy0.saturating_sub(extra_y);
                *wx1 = wx1.saturating_add(extra_x).min(ifd_w);
                *wy1 = wy1.saturating_add(extra_y).min(ifd_h);
            }
        }
    }

    pub fn sample_plane(
        &self,
        src: &BandSource<'_>,
        grid_w: usize,
        grid_h: usize,
        mode: ResampleMode,
    ) -> Vec<f32> {
        let n_px = grid_w * grid_h;
        let mut plane = vec![f32::NAN; n_px];
        let src_w = src.ifd_w().max(0) as u32;
        let src_h = src.ifd_h().max(0) as u32;
        match self {
            Self::Separable { u_cols, v_rows, .. } => {
                let sx_cols = axis_steps_1d(u_cols, grid_w, src_w, 1.0);
                let sy_rows = axis_steps_1d(v_rows, grid_h, src_h, 1.0);
                for py in 0..grid_h {
                    let v = v_rows[py];
                    if !v.is_finite() {
                        continue;
                    }
                    let sy = sy_rows[py];
                    let row_off = py * grid_w;
                    for px in 0..grid_w {
                        let u = u_cols[px];
                        if u.is_finite() {
                            plane[row_off + px] =
                                sample_general_scaled(src, u, v, sx_cols[px], sy, mode);
                        }
                    }
                }
            }
            Self::Dense { u_coords, v_coords, .. } => {
                let fb = if grid_w > 1 && grid_h > 1 {
                    exact_coord_scale(u_coords, v_coords, grid_w, grid_h)
                } else {
                    (1.0, 1.0)
                };
                for py in 0..grid_h {
                    let row_off = py * grid_w;
                    for px in 0..grid_w {
                        let i = row_off + px;
                        let u = u_coords[i];
                        let v = v_coords[i];
                        if u.is_finite() && v.is_finite() {
                            let (sx, sy) = exact2d_pixel_scale(
                                u_coords, v_coords, grid_w, grid_h, px, py, src_w, src_h, fb,
                            );
                            plane[i] = sample_general_scaled(src, u, v, sx, sy, mode);
                        }
                    }
                }
            }
        }
        plane
    }
}

/// True iff `dst_crs` -> `src_crs` is strictly axis-separable (`x = f(dx)`, `y = g(dy)`).
#[inline]
pub fn is_separable_crs_pair(dst_crs: &CrsModel, src_crs: &CrsModel) -> bool {
    let is_sep = |c: &CrsModel| {
        matches!(
            c,
            CrsModel::Epsg3857
                | CrsModel::WorldMercator
                | CrsModel::Geographic
                | CrsModel::CylindricalEqualArea(_)
                | CrsModel::Equirectangular(_)
                | CrsModel::Mercator(_)
        )
    };
    let same = (matches!(dst_crs, CrsModel::Epsg3857) && matches!(src_crs, CrsModel::Epsg3857))
        || (dst_crs.is_wgs84_degrees() && src_crs.is_wgs84_degrees());
    same || (is_sep(dst_crs) && is_sep(src_crs))
}

pub(super) fn straddles_src_branch_cut(src_crs: &CrsModel, dst_crs: &CrsModel, dst_bounds: [f64; 4]) -> bool {
    let branch_lon0: Option<f64> = match unshifted_crs(src_crs) {
        CrsModel::Sinusoidal(p) => Some(p.lon0),
        CrsModel::EqualEarth(p) => Some(p.lon0),
        CrsModel::Mollweide(p) => Some(p.lon0),
        CrsModel::Albers(p) => Some(p.lon0),
        CrsModel::LambertConformalConic(p) => Some(p.lon0),
        CrsModel::CylindricalEqualArea(p) => Some(p.lon0),
        CrsModel::Equirectangular(p) => Some(p.lon0),
        CrsModel::Mercator(p) => Some(p.lon0),
        _ => None,
    };
    let Some(lon0) = branch_lon0 else {
        return false;
    };
    let [min_x, _, max_x, max_y] = dst_bounds;
    let (lon_w_deg, _) = dst_crs.to_lonlat_deg(min_x, max_y);
    let (lon_e_deg, _) = dst_crs.to_lonlat_deg(max_x, max_y);
    let wrap = |d: f64| {
        (d + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI
    };
    wrap(lon_w_deg.to_radians() - lon0) > 0.0 && wrap(lon_e_deg.to_radians() - lon0) < 0.0
}

pub(super) fn map_separable_x_val(geo: &ZarrGeo, dst_crs: &CrsModel, dx: f64) -> Option<f64> {
    let same_3857 =
        matches!(dst_crs, CrsModel::Epsg3857) && matches!(geo.crs.model, CrsModel::Epsg3857);
    let same_geo = dst_crs.is_wgs84_degrees() && geo.crs.model.is_wgs84_degrees();
    let sx = if same_3857 || same_geo {
        dx
    } else {
        let (lon, _) = dst_crs.to_lonlat_deg(dx, 0.0);
        if !lon.is_finite() {
            return None;
        }
        geo.crs.model.from_lonlat_deg(lon, 0.0).0
    };
    if !sx.is_finite() {
        return None;
    }
    let sx = geo.lon_domain().wrap_lon_into_domain(sx);
    Some(match &geo.grid {
        ZarrGrid::Regular(aff) => {
            let inv = aff.invert()?;
            inv.a * sx + inv.c
        }
        ZarrGrid::Rectilinear1D(rect) => rect.x.coord_to_pixel(sx),
        ZarrGrid::Curvilinear2D(_) => return None,
    })
}

pub(super) fn map_separable_y_val(geo: &ZarrGeo, dst_crs: &CrsModel, mid_x: f64, dy: f64) -> Option<f64> {
    let same_3857 =
        matches!(dst_crs, CrsModel::Epsg3857) && matches!(geo.crs.model, CrsModel::Epsg3857);
    let same_geo = dst_crs.is_wgs84_degrees() && geo.crs.model.is_wgs84_degrees();
    let sy = if same_3857 || same_geo {
        dy
    } else {
        let (_, lat) = dst_crs.to_lonlat_deg(mid_x, dy);
        if !lat.is_finite() {
            return None;
        }
        let src_lon_ref = match unshifted_crs(&geo.crs.model) {
            CrsModel::CylindricalEqualArea(p) => p.lon0.to_degrees(),
            CrsModel::Equirectangular(p) => p.lon0.to_degrees(),
            CrsModel::Mercator(p) => p.lon0.to_degrees(),
            _ => 0.0,
        };
        geo.crs.model.from_lonlat_deg(src_lon_ref, lat).1
    };
    if !sy.is_finite() {
        return None;
    }
    Some(match &geo.grid {
        ZarrGrid::Regular(aff) => {
            let inv = aff.invert()?;
            inv.e * sy + inv.f
        }
        ZarrGrid::Rectilinear1D(rect) => rect.y.coord_to_pixel(sy),
        ZarrGrid::Curvilinear2D(_) => return None,
    })
}

/// Parameters for [`plan_zarr_rect_uv`].
#[derive(Debug, Clone, Copy)]
pub struct ZarrRectUvParams<'a> {
    pub geo: &'a ZarrGeo,
    pub dst_crs: &'a CrsModel,
    pub dst_bounds: [f64; 4],
    pub out_w: u32,
    pub out_h: u32,
    pub halo: usize,
    pub poly_mask: Option<&'a PolygonMask>,
    pub native_preview: bool,
    pub pad: u32,
}

/// Plan `(u, v)` source pixel coordinates and covering chunk window `[wx0..wx1, wy0..wy1]`
/// for any rectangular output grid `(out_w × out_h)` with `halo` border pixels.
pub fn plan_zarr_rect_uv(params: &ZarrRectUvParams<'_>) -> Option<ZarrRectPlan> {
    let ZarrRectUvParams {
        geo,
        dst_crs,
        dst_bounds,
        out_w,
        out_h,
        halo,
        poly_mask,
        native_preview,
        pad,
    } = *params;
    let ifd_w = geo.width;
    let ifd_h = geo.height;
    let grid_w = (out_w as usize) + 2 * halo;
    let grid_h = (out_h as usize) + 2 * halo;
    if grid_w == 0 || grid_h == 0 || ifd_w == 0 || ifd_h == 0 {
        return None;
    }

    if native_preview && poly_mask.is_none() && halo == 0 {
        let sx = (ifd_w as f64) / (out_w.max(1) as f64);
        let sy = (ifd_h as f64) / (out_h.max(1) as f64);
        let mut u_cols = Vec::with_capacity(grid_w);
        let mut v_rows = Vec::with_capacity(grid_h);
        for px in 0..grid_w {
            u_cols.push(((px as f64 + 0.5) * sx - 0.5) as f32);
        }
        for py in 0..grid_h {
            v_rows.push(((py as f64 + 0.5) * sy - 0.5) as f32);
        }
        return Some(ZarrRectPlan::Separable {
            u_cols,
            v_rows,
            wx0: 0,
            wy0: 0,
            wx1: ifd_w,
            wy1: ifd_h,
        });
    }

    let [min_x, min_y, max_x, max_y] = dst_bounds;
    let step_x = (max_x - min_x) / (out_w.max(1) as f64);
    let step_y = (max_y - min_y) / (out_h.max(1) as f64);

    // Zero-2D-allocation Separable fast path for Regular & Rectilinear1D when dst_crs -> src_crs
    // is axis-separable and unmasked.
    if poly_mask.is_none()
        && !matches!(geo.grid, ZarrGrid::Curvilinear2D(_))
        && is_separable_crs_pair(dst_crs, &geo.crs.model)
        && !straddles_src_branch_cut(&geo.crs.model, dst_crs, dst_bounds)
    {
        let mut u_cols = vec![f32::NAN; grid_w];
        let mut v_rows = vec![f32::NAN; grid_h];
        let mut min_u = f32::INFINITY;
        let mut max_u = f32::NEG_INFINITY;
        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        let mut any_x = false;
        let mut any_y = false;
        let fw = ifd_w as f32;
        let fh = ifd_h as f32;
        let mid_x = 0.5 * (min_x + max_x);

        for px_g in 0..grid_w {
            let px_s = px_g as isize - halo as isize;
            let dx = min_x + (px_s as f64 + 0.5) * step_x;
            if let Some(col) = map_separable_x_val(geo, dst_crs, dx) {
                let uu = (col - 0.5) as f32;
                u_cols[px_g] = uu;
                if uu >= -1.0 && uu <= fw {
                    if px_g >= halo && px_g < halo + (out_w as usize) {
                        any_x = true;
                    }
                    min_u = min_u.min(uu);
                    max_u = max_u.max(uu);
                }
            }
        }
        for py_g in 0..grid_h {
            let py_s = py_g as isize - halo as isize;
            let dy = max_y - (py_s as f64 + 0.5) * step_y;
            if let Some(row) = map_separable_y_val(geo, dst_crs, mid_x, dy) {
                let vv = (row - 0.5) as f32;
                v_rows[py_g] = vv;
                if vv >= -1.0 && vv <= fh {
                    if py_g >= halo && py_g < halo + (out_h as usize) {
                        any_y = true;
                    }
                    min_v = min_v.min(vv);
                    max_v = max_v.max(vv);
                }
            }
        }
        if !any_x || !any_y || !min_u.is_finite() || !min_v.is_finite() {
            return None;
        }
        let wx0 = (min_u.floor().max(0.0) as u32).saturating_sub(pad);
        let wy0 = (min_v.floor().max(0.0) as u32).saturating_sub(pad);
        let wx1 = ((max_u.ceil().max(0.0) as u32) + 1 + pad).min(ifd_w);
        let wy1 = ((max_v.ceil().max(0.0) as u32) + 1 + pad).min(ifd_h);
        return Some(ZarrRectPlan::Separable {
            u_cols,
            v_rows,
            wx0,
            wy0,
            wx1,
            wy1,
        });
    }

    // Adaptive error-bounded quadtree for Curvilinear2D and non-separable grids when unmasked.
    if poly_mask.is_none() {
        let (u_coords, v_coords, min_u, max_u, min_v, max_v, any_in) =
            fill_adaptive_uv_grid(geo, dst_crs, dst_bounds, out_w, out_h, halo);
        if !any_in {
            return None;
        }
        let wx0 = (min_u.floor().max(0.0) as u32).saturating_sub(pad);
        let wy0 = (min_v.floor().max(0.0) as u32).saturating_sub(pad);
        let wx1 = ((max_u.ceil().max(0.0) as u32) + 1 + pad).min(ifd_w);
        let wy1 = ((max_v.ceil().max(0.0) as u32) + 1 + pad).min(ifd_h);
        return Some(ZarrRectPlan::Dense {
            u_coords,
            v_coords,
            wx0,
            wy0,
            wx1,
            wy1,
        });
    }

    let same_3857 =
        matches!(dst_crs, CrsModel::Epsg3857) && matches!(geo.crs.model, CrsModel::Epsg3857);
    let same_geo = dst_crs.is_wgs84_degrees() && geo.crs.model.is_wgs84_degrees();

    let fw = ifd_w as f32;
    let fh = ifd_h as f32;

    let n_px = grid_w * grid_h;
    let mut u_coords = vec![f32::NAN; n_px];
    let mut v_coords = vec![f32::NAN; n_px];
    let mut min_u = f32::INFINITY;
    let mut max_u = f32::NEG_INFINITY;
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    let mut any_in = false;

    let mut cursor = cogzilla_zarr::CurvilinearCursor::new();
    for py_g in 0..grid_h {
        let py_s = py_g as isize - halo as isize;
        let dy = max_y - (py_s as f64 + 0.5) * step_y;
        let row_off = py_g * grid_w;
        let row_in_interior = py_g >= halo && py_g < halo + (out_h as usize);
        for px_g in 0..grid_w {
            let px_s = px_g as isize - halo as isize;
            let dx = min_x + (px_s as f64 + 0.5) * step_x;
            if let Some(pm) = poly_mask {
                let (lon, lat) = dst_crs.to_lonlat_deg(dx, dy);
                if !lon.is_finite() || !lat.is_finite() || !pm.contains(lon, lat) {
                    continue;
                }
            }
            let (sx, sy) = if same_3857 || same_geo {
                (dx, dy)
            } else {
                let (lon, lat) = dst_crs.to_lonlat_deg(dx, dy);
                if !lon.is_finite() || !lat.is_finite() {
                    continue;
                }
                geo.crs.model.from_lonlat_deg(lon, lat)
            };
            if let Some((col, row)) = geo.crs_to_pixel_with_cursor(sx, sy, &mut cursor) {
                let uu = (col - 0.5) as f32;
                let vv = (row - 0.5) as f32;
                u_coords[row_off + px_g] = uu;
                v_coords[row_off + px_g] = vv;
                if uu >= -1.0 && uu <= fw && vv >= -1.0 && vv <= fh {
                    if row_in_interior && px_g >= halo && px_g < halo + (out_w as usize) {
                        any_in = true;
                    }
                    min_u = min_u.min(uu);
                    max_u = max_u.max(uu);
                    min_v = min_v.min(vv);
                    max_v = max_v.max(vv);
                }
            }
        }
    }

    if !any_in {
        return None;
    }
    let wx0 = (min_u.floor().max(0.0) as u32).saturating_sub(pad);
    let wy0 = (min_v.floor().max(0.0) as u32).saturating_sub(pad);
    let wx1 = ((max_u.ceil().max(0.0) as u32) + 1 + pad).min(ifd_w);
    let wy1 = ((max_v.ceil().max(0.0) as u32) + 1 + pad).min(ifd_h);

    Some(ZarrRectPlan::Dense {
        u_coords,
        v_coords,
        wx0,
        wy0,
        wx1,
        wy1,
    })
}

pub(super) type AdaptiveUvGrid = (Vec<f32>, Vec<f32>, f32, f32, f32, f32, bool);

/// Adaptive error-bounded quadtree filling `(u, v)` coordinates across `(out_w + 2*halo) x (out_h + 2*halo)`.
pub(super) fn fill_adaptive_uv_grid(
    geo: &ZarrGeo,
    dst_crs: &CrsModel,
    dst_bounds: [f64; 4],
    out_w: u32,
    out_h: u32,
    halo: usize,
) -> AdaptiveUvGrid {
    let grid_w = (out_w as usize) + 2 * halo;
    let grid_h = (out_h as usize) + 2 * halo;
    let [min_x, min_y, max_x, max_y] = dst_bounds;
    let step_x = (max_x - min_x) / (out_w.max(1) as f64);
    let step_y = (max_y - min_y) / (out_h.max(1) as f64);
    let same_3857 =
        matches!(dst_crs, CrsModel::Epsg3857) && matches!(geo.crs.model, CrsModel::Epsg3857);
    let same_geo = dst_crs.is_wgs84_degrees() && geo.crs.model.is_wgs84_degrees();

    let n_px = grid_w * grid_h;
    let mut u = vec![f32::NAN; n_px];
    let mut v = vec![f32::NAN; n_px];

    let project_px = |px_g: usize, py_g: usize| -> (f32, f32) {
        let px_s = px_g as isize - halo as isize;
        let py_s = py_g as isize - halo as isize;
        let dx = min_x + (px_s as f64 + 0.5) * step_x;
        let dy = max_y - (py_s as f64 + 0.5) * step_y;
        let (sx, sy) = if same_3857 || same_geo {
            (dx, dy)
        } else {
            let (lon, lat) = dst_crs.to_lonlat_deg(dx, dy);
            if !lon.is_finite() || !lat.is_finite() {
                return (f32::NAN, f32::NAN);
            }
            geo.crs.model.from_lonlat_deg(lon, lat)
        };
        let Some((col, row)) = geo.crs_to_pixel(sx, sy) else {
            return (f32::NAN, f32::NAN);
        };
        ((col - 0.5) as f32, (row - 0.5) as f32)
    };

    let skip_all_nan_cell = |x0: usize, y0: usize, x1: usize, y1: usize| -> bool {
        if geo.is_regular() {
            return false;
        }
        let bx0 = min_x + ((x0 as isize - halo as isize) as f64) * step_x;
        let bx1 = min_x + ((x1 as isize - halo as isize + 1) as f64) * step_x;
        let by1 = max_y - ((y0 as isize - halo as isize) as f64) * step_y;
        let by0 = max_y - ((y1 as isize - halo as isize + 1) as f64) * step_y;
        if same_3857 || same_geo {
            geo.covering_pixel_bounds_for_crs_bbox(
                bx0.min(bx1),
                by0.min(by1),
                bx0.max(bx1),
                by0.max(by1),
            )
            .is_none()
        } else {
            let mut sx_min = f64::INFINITY;
            let mut sx_max = f64::NEG_INFINITY;
            let mut sy_min = f64::INFINITY;
            let mut sy_max = f64::NEG_INFINITY;
            for (dx, dy) in [
                (bx0, by0),
                (bx1, by0),
                (bx0, by1),
                (bx1, by1),
                (0.5 * (bx0 + bx1), 0.5 * (by0 + by1)),
            ] {
                let (lon, lat) = dst_crs.to_lonlat_deg(dx, dy);
                if lon.is_finite() && lat.is_finite() {
                    let (sx, sy) = geo.crs.model.from_lonlat_deg(lon, lat);
                    if sx.is_finite() && sy.is_finite() {
                        sx_min = sx_min.min(sx);
                        sx_max = sx_max.max(sx);
                        sy_min = sy_min.min(sy);
                        sy_max = sy_max.max(sy);
                    }
                }
            }
            if !sx_min.is_finite() {
                return true;
            }
            geo.covering_pixel_bounds_for_crs_bbox(sx_min, sy_min, sx_max, sy_max)
                .is_none()
        }
    };

    let cfg = AdaptiveGridConfig {
        grid_w,
        grid_h,
        halo,
        out_w: out_w as usize,
        out_h: out_h as usize,
        src_w: geo.width as f32,
        src_h: geo.height as f32,
        check_subcell: false,
        jump_guard: true,
    };
    let bounds = fill_adaptive_grid(&cfg, project_px, skip_all_nan_cell, &mut u, &mut v);

    (
        u,
        v,
        bounds.min_u,
        bounds.max_u,
        bounds.min_v,
        bounds.max_v,
        bounds.any_in,
    )
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use cogzilla_raster::{Affine2D, AlignedF32Slab, BandData, BlockStats, DecodedBand};
    use cogzilla_zarr::{CurvilinearGrid2D, RectilinearAxis, RectilinearGrid, ZarrCrs};
    use serde_json::json;

    use super::*;

    fn regular_geo_wgs84(
        width: u32,
        height: u32,
        origin_x: f64,
        origin_y: f64,
        dx: f64,
        dy: f64,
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
            lon_0_360: false,
            lon_wrap_shift: 0,
        }
    }

    fn rectilinear_geo_wgs84(xs: &[f64], ys: &[f64]) -> ZarrGeo {
        let ax = RectilinearAxis::from_centers("lon", xs).expect("valid x axis");
        let ay = RectilinearAxis::from_centers("lat", ys).expect("valid y axis");
        let bounds = [ax.min_val, ay.min_val, ax.max_val, ay.max_val];
        ZarrGeo {
            crs: ZarrCrs {
                model: CrsModel::Geographic,
                epsg: Some(4326),
                description: "EPSG:4326".to_string(),
            },
            grid: ZarrGrid::Rectilinear1D(RectilinearGrid { x: ax, y: ay }),
            width: xs.len() as u32,
            height: ys.len() as u32,
            bounds,
            x_dim: "lon".to_string(),
            y_dim: "lat".to_string(),
            lon_0_360: false,
            lon_wrap_shift: 0,
        }
    }

    fn curvilinear_geo_wgs84(width: u32, height: u32) -> ZarrGeo {
        let mut xs = Vec::with_capacity((width * height) as usize);
        let mut ys = Vec::with_capacity((width * height) as usize);
        for r in 0..height {
            for c in 0..width {
                xs.push(10.0 + (c as f64) * 1.0 + (r as f64) * 0.1);
                ys.push(20.0 + ((height - 1 - r) as f64) * 1.0 + (c as f64) * 0.05);
            }
        }
        let curv =
            CurvilinearGrid2D::new("lon", "lat", width, height, xs, ys, true).expect("curv grid");
        let bounds = curv.bounds;
        ZarrGeo {
            crs: ZarrCrs {
                model: CrsModel::Geographic,
                epsg: Some(4326),
                description: "EPSG:4326".to_string(),
            },
            grid: ZarrGrid::Curvilinear2D(Arc::new(curv)),
            width,
            height,
            bounds,
            x_dim: "lon".to_string(),
            y_dim: "lat".to_string(),
            lon_0_360: false,
            lon_wrap_shift: 0,
        }
    }

    fn make_f32_band(width: u32, height: u32, vals: &[f32]) -> DecodedBand {
        let mut slab = AlignedF32Slab::new_uninit(vals.len());
        slab.as_mut_slice().copy_from_slice(vals);
        let mut min = f32::INFINITY;
        let mut max = f32::NEG_INFINITY;
        let mut no_nodata = true;
        for &v in vals {
            if v.is_finite() {
                min = min.min(v);
                max = max.max(v);
            } else {
                no_nodata = false;
            }
        }
        DecodedBand {
            width,
            height,
            data: BandData::F32(slab),
            stats: BlockStats {
                all_nodata: !min.is_finite(),
                no_nodata,
                min,
                max,
            },
        }
    }

    #[test]
    fn unshifted_crs_unwraps_datum_shifted_and_preserves_plain_models() {
        assert!(matches!(
            unshifted_crs(&CrsModel::Geographic),
            CrsModel::Geographic
        ));
        assert!(matches!(
            unshifted_crs(&CrsModel::Epsg3857),
            CrsModel::Epsg3857
        ));

        let shifted = CrsModel::from_epsg(27700).expect("EPSG:27700 is DatumShifted");
        assert!(matches!(shifted, CrsModel::DatumShifted { .. }));
        assert!(!matches!(
            unshifted_crs(&shifted),
            CrsModel::DatumShifted { .. }
        ));
    }

    #[test]
    fn is_separable_crs_pair_classifies_separable_and_non_separable_pairs() {
        let utm31n = CrsModel::from_epsg(32631).expect("UTM 31N");
        let eq_earth = CrsModel::from_epsg(8857).expect("EqualEarth");
        let eqc = CrsModel::from_epsg(32662).expect("Equirectangular");

        assert!(is_separable_crs_pair(&CrsModel::Epsg3857, &CrsModel::Epsg3857));
        assert!(is_separable_crs_pair(&CrsModel::Geographic, &CrsModel::Geographic));
        assert!(is_separable_crs_pair(&CrsModel::Epsg3857, &CrsModel::Geographic));
        assert!(is_separable_crs_pair(&CrsModel::Geographic, &CrsModel::WorldMercator));
        assert!(is_separable_crs_pair(&CrsModel::Epsg3857, &eqc));

        assert!(!is_separable_crs_pair(&CrsModel::Epsg3857, &utm31n));
        assert!(!is_separable_crs_pair(&CrsModel::Geographic, &eq_earth));
        assert!(!is_separable_crs_pair(&utm31n, &utm31n));
    }

    #[test]
    fn straddles_src_branch_cut_detects_antimeridian_crossing() {
        let eq_earth = CrsModel::from_epsg(8857).expect("EqualEarth lon0=0");
        let eqc = CrsModel::from_epsg(32662).expect("Equirectangular lon0=0");

        // Non-branch-cut CRS never straddles.
        assert!(!straddles_src_branch_cut(
            &CrsModel::Geographic,
            &CrsModel::Geographic,
            [170.0, -10.0, 190.0, 10.0],
        ));
        assert!(!straddles_src_branch_cut(
            &CrsModel::Epsg3857,
            &CrsModel::Geographic,
            [170.0, -10.0, 190.0, 10.0],
        ));

        // Interior bounds around prime meridian do not straddle ±180°.
        assert!(!straddles_src_branch_cut(
            &eq_earth,
            &CrsModel::Geographic,
            [-10.0, -10.0, 10.0, 10.0],
        ));
        // Bounds from +170° to +190° (= -170°) cross the branch cut opposite lon0=0.
        assert!(straddles_src_branch_cut(
            &eq_earth,
            &CrsModel::Geographic,
            [170.0, -10.0, 190.0, 10.0],
        ));
        assert!(straddles_src_branch_cut(
            &eqc,
            &CrsModel::Geographic,
            [175.0, 0.0, -175.0, 10.0],
        ));
    }

    #[test]
    fn map_separable_x_and_y_handle_regular_rectilinear_curvilinear_and_singular() {
        let reg = regular_geo_wgs84(4, 4, 10.0, 24.0, 1.0, -1.0);
        // Center of pixel (0, 0) is (10.5, 23.5) -> col=0.5, row=0.5.
        assert!((map_separable_x_val(&reg, &CrsModel::Geographic, 10.5).unwrap() - 0.5).abs() < 1e-9);
        assert!(
            (map_separable_y_val(&reg, &CrsModel::Geographic, 12.0, 23.5).unwrap() - 0.5).abs()
                < 1e-9
        );

        // Cross-CRS (EPSG:3857 -> Geographic) maps the same point accurately.
        let (mx, my) = CrsModel::Epsg3857.from_lonlat_deg(12.5, 21.5);
        assert!((map_separable_x_val(&reg, &CrsModel::Epsg3857, mx).unwrap() - 2.5).abs() < 1e-6);
        assert!(
            (map_separable_y_val(&reg, &CrsModel::Epsg3857, mx, my).unwrap() - 2.5).abs() < 1e-6
        );

        // Rectilinear1D maps non-uniform spacing via binary search.
        let rect = rectilinear_geo_wgs84(&[0.0, 1.0, 4.0, 10.0], &[10.0, 6.0, 3.0, 1.0]);
        assert!((map_separable_x_val(&rect, &CrsModel::Geographic, 2.5).unwrap() - 2.0).abs() < 1e-9);
        assert!(
            (map_separable_y_val(&rect, &CrsModel::Geographic, 2.0, 4.5).unwrap() - 2.0).abs()
                < 1e-9
        );

        // Curvilinear2D is not separable -> returns None.
        let curv = curvilinear_geo_wgs84(4, 4);
        assert!(map_separable_x_val(&curv, &CrsModel::Geographic, 11.0).is_none());
        assert!(map_separable_y_val(&curv, &CrsModel::Geographic, 11.0, 21.0).is_none());

        // Singular affine (det == 0) cannot be inverted -> returns None.
        let mut singular = regular_geo_wgs84(4, 4, 0.0, 4.0, 0.0, -1.0);
        singular.grid = ZarrGrid::Regular(Affine2D {
            a: 0.0,
            b: 0.0,
            c: 0.0,
            d: 0.0,
            e: -1.0,
            f: 4.0,
        });
        assert!(map_separable_x_val(&singular, &CrsModel::Geographic, 1.0).is_none());
        assert!(map_separable_y_val(&singular, &CrsModel::Geographic, 1.0, 2.0).is_none());

        // 0..360 longitude wrapping shifts negative longitudes into [0, 360].
        let mut geo_360 = regular_geo_wgs84(10, 4, 180.0, 4.0, 1.0, -1.0);
        geo_360.lon_0_360 = true;
        // -175.5° wraps to 184.5° -> col = 4.5.
        assert!(
            (map_separable_x_val(&geo_360, &CrsModel::Geographic, -175.5).unwrap() - 4.5).abs()
                < 1e-9
        );
    }

    #[test]
    fn plan_zarr_rect_uv_returns_none_on_zero_dims_or_disjoint_bounds() {
        let geo = regular_geo_wgs84(8, 8, 0.0, 8.0, 1.0, -1.0);
        let base = ZarrRectUvParams {
            geo: &geo,
            dst_crs: &CrsModel::Geographic,
            dst_bounds: [0.0, 0.0, 8.0, 8.0],
            out_w: 4,
            out_h: 4,
            halo: 0,
            poly_mask: None,
            native_preview: false,
            pad: 1,
        };
        assert!(plan_zarr_rect_uv(&ZarrRectUvParams { out_w: 0, ..base }).is_none());
        assert!(plan_zarr_rect_uv(&ZarrRectUvParams { out_h: 0, ..base }).is_none());
        assert!(
            plan_zarr_rect_uv(&ZarrRectUvParams {
                dst_bounds: [50.0, 50.0, 60.0, 60.0],
                ..base
            })
            .is_none()
        );

        let mut empty_geo = regular_geo_wgs84(8, 8, 0.0, 8.0, 1.0, -1.0);
        empty_geo.width = 0;
        assert!(
            plan_zarr_rect_uv(&ZarrRectUvParams {
                geo: &empty_geo,
                ..base
            })
            .is_none()
        );
    }

    #[test]
    fn plan_zarr_rect_uv_native_preview_produces_full_window_separable_plan() {
        let geo = regular_geo_wgs84(16, 8, 0.0, 8.0, 1.0, -1.0);
        let plan = plan_zarr_rect_uv(&ZarrRectUvParams {
            geo: &geo,
            dst_crs: &CrsModel::Geographic,
            dst_bounds: [0.0, 0.0, 16.0, 8.0],
            out_w: 4,
            out_h: 2,
            halo: 0,
            poly_mask: None,
            native_preview: true,
            pad: 0,
        })
        .expect("native preview plan");

        assert_eq!(plan.window_bounds(), (0, 0, 16, 8));
        match plan {
            ZarrRectPlan::Separable { u_cols, v_rows, .. } => {
                // sx = 16/4 = 4 => (0.5*4 - 0.5) = 1.5, 5.5, 9.5, 13.5
                assert_eq!(u_cols, vec![1.5, 5.5, 9.5, 13.5]);
                // sy = 8/2 = 4 => 1.5, 5.5
                assert_eq!(v_rows, vec![1.5, 5.5]);
            }
            ZarrRectPlan::Dense { .. } => panic!("expected Separable plan for native_preview"),
        }
    }

    #[test]
    fn plan_zarr_rect_uv_separable_fast_path_respects_halo_and_pad() {
        let geo = regular_geo_wgs84(10, 10, 0.0, 10.0, 1.0, -1.0);
        let plan = plan_zarr_rect_uv(&ZarrRectUvParams {
            geo: &geo,
            dst_crs: &CrsModel::Geographic,
            dst_bounds: [3.0, 3.0, 7.0, 7.0],
            out_w: 4,
            out_h: 4,
            halo: 1,
            poly_mask: None,
            native_preview: false,
            pad: 1,
        })
        .expect("separable plan");

        match &plan {
            ZarrRectPlan::Separable {
                u_cols,
                v_rows,
                wx0,
                wy0,
                wx1,
                wy1,
            } => {
                assert_eq!(u_cols.len(), 6);
                assert_eq!(v_rows.len(), 6);
                // Interior pixels map to u = 3,4,5,6; with halo=1 -> u = 2,3,4,5,6,7.
                assert!((u_cols[0] - 2.0).abs() < 1e-5);
                assert!((u_cols[5] - 7.0).abs() < 1e-5);
                assert!((v_rows[0] - 2.0).abs() < 1e-5);
                assert!((v_rows[5] - 7.0).abs() < 1e-5);
                // min_u = 2, max_u = 7, pad = 1 -> wx0 = 1, wx1 = min(7+1+1, 10) = 9.
                assert_eq!((*wx0, *wy0, *wx1, *wy1), (1, 1, 9, 9));
            }
            ZarrRectPlan::Dense { .. } => panic!("expected Separable plan"),
        }
    }

    #[test]
    fn plan_zarr_rect_uv_curvilinear_uses_dense_adaptive_grid() {
        let curv = curvilinear_geo_wgs84(8, 8);
        let plan = plan_zarr_rect_uv(&ZarrRectUvParams {
            geo: &curv,
            dst_crs: &CrsModel::Geographic,
            dst_bounds: [11.0, 21.0, 16.0, 26.0],
            out_w: 8,
            out_h: 8,
            halo: 0,
            poly_mask: None,
            native_preview: false,
            pad: 1,
        })
        .expect("curvilinear dense plan");

        match plan {
            ZarrRectPlan::Dense {
                u_coords,
                v_coords,
                wx0,
                wy0,
                wx1,
                wy1,
            } => {
                assert_eq!(u_coords.len(), 64);
                assert_eq!(v_coords.len(), 64);
                assert!(u_coords.iter().all(|u| u.is_finite()));
                assert!(v_coords.iter().all(|v| v.is_finite()));
                assert!(wx0 < wx1 && wx1 <= 8);
                assert!(wy0 < wy1 && wy1 <= 8);
            }
            ZarrRectPlan::Separable { .. } => panic!("expected Dense plan for Curvilinear2D"),
        }
    }

    #[test]
    fn plan_zarr_rect_uv_with_polygon_mask_filters_outside_pixels() {
        let geo = regular_geo_wgs84(8, 8, 0.0, 8.0, 1.0, -1.0);
        // Polygon covering only [2..6, 2..6]
        let poly_json = json!({
            "type": "Polygon",
            "coordinates": [[[2.0, 2.0], [6.0, 2.0], [6.0, 6.0], [2.0, 6.0], [2.0, 2.0]]]
        });
        let (mask, _) = PolygonMask::from_geojson_in_crs(&poly_json, None).expect("polygon mask");

        let plan = plan_zarr_rect_uv(&ZarrRectUvParams {
            geo: &geo,
            dst_crs: &CrsModel::Geographic,
            dst_bounds: [0.0, 0.0, 8.0, 8.0],
            out_w: 8,
            out_h: 8,
            halo: 0,
            poly_mask: Some(&mask),
            native_preview: false,
            pad: 0,
        })
        .expect("masked plan");

        match plan {
            ZarrRectPlan::Dense {
                u_coords,
                v_coords,
                wx0,
                wy0,
                wx1,
                wy1,
            } => {
                // Corner (0, 0) is at (0.5, 7.5), outside polygon -> NaN.
                assert!(u_coords[0].is_nan() && v_coords[0].is_nan());
                // Interior (3, 3) is at (3.5, 4.5), inside polygon -> (3.0, 3.0).
                let idx = 3 * 8 + 3;
                assert!((u_coords[idx] - 3.0).abs() < 1e-5);
                assert!((v_coords[idx] - 3.0).abs() < 1e-5);
                // Tightened window covers [2..6]
                assert_eq!((wx0, wy0, wx1, wy1), (2, 2, 6, 6));
            }
            ZarrRectPlan::Separable { .. } => panic!("expected Dense plan when poly_mask is Some"),
        }

        // Disjoint polygon returns None.
        let disjoint_json = json!({
            "type": "Polygon",
            "coordinates": [[[20.0, 20.0], [22.0, 20.0], [22.0, 22.0], [20.0, 22.0], [20.0, 20.0]]]
        });
        let (disjoint_mask, _) =
            PolygonMask::from_geojson_in_crs(&disjoint_json, None).expect("disjoint mask");
        assert!(
            plan_zarr_rect_uv(&ZarrRectUvParams {
                geo: &geo,
                dst_crs: &CrsModel::Geographic,
                dst_bounds: [0.0, 0.0, 8.0, 8.0],
                out_w: 8,
                out_h: 8,
                halo: 0,
                poly_mask: Some(&disjoint_mask),
                native_preview: false,
                pad: 0,
            })
            .is_none()
        );
    }

    #[test]
    fn expand_window_for_resample_and_sample_plane_work_for_separable_and_dense() {
        // 1. Separable: 4x downsampling with Average should expand window beyond base pad=2.
        let mut sep = ZarrRectPlan::Separable {
            u_cols: vec![10.0, 18.0, 26.0, 34.0],
            v_rows: vec![10.0, 18.0, 26.0, 34.0],
            wx0: 8,
            wy0: 8,
            wx1: 37,
            wy1: 37,
        };
        sep.expand_window_for_resample(ResampleMode::Average, 4, 4, 64, 64);
        // step=8 => pad = ceil(0.5*8)+1 = 5 => extra = 3 => [5..40]
        assert_eq!(sep.window_bounds(), (5, 5, 40, 40));

        // 2. Dense: 1:1 Bilinear has pad=2 (extra=0), leaving window unchanged.
        let mut dense = ZarrRectPlan::Dense {
            u_coords: vec![0.0, 1.0, 0.0, 1.0],
            v_coords: vec![0.0, 0.0, 1.0, 1.0],
            wx0: 0,
            wy0: 0,
            wx1: 2,
            wy1: 2,
        };
        dense.expand_window_for_resample(ResampleMode::Bilinear, 2, 2, 4, 4);
        assert_eq!(dense.window_bounds(), (0, 0, 2, 2));

        // 3. sample_plane on a 2x2 synthetic BandSource.
        let band = make_f32_band(2, 2, &[10.0, 20.0, 30.0, 40.0]);
        let blocks = [Some(&band)];
        let src = BandSource::try_new(2, 2, 2, 2, 0, 0, 1, 1, &blocks).expect("band source");

        let sep_plan = ZarrRectPlan::Separable {
            u_cols: vec![0.0, 1.0, f32::NAN],
            v_rows: vec![0.0, 1.0],
            wx0: 0,
            wy0: 0,
            wx1: 2,
            wy1: 2,
        };
        let sep_out = sep_plan.sample_plane(&src, 3, 2, ResampleMode::Nearest);
        assert_eq!(sep_out.len(), 6);
        assert!((sep_out[0] - 10.0).abs() < 1e-5);
        assert!((sep_out[1] - 20.0).abs() < 1e-5);
        assert!(sep_out[2].is_nan());
        assert!((sep_out[3] - 30.0).abs() < 1e-5);
        assert!((sep_out[4] - 40.0).abs() < 1e-5);
        assert!(sep_out[5].is_nan());

        let dense_out = dense.sample_plane(&src, 2, 2, ResampleMode::Nearest);
        assert_eq!(dense_out, vec![10.0, 20.0, 30.0, 40.0]);
    }
}
