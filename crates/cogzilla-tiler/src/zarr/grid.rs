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

    let cursor = std::cell::Cell::new(cogzilla_zarr::CurvilinearCursor::new());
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
        let mut c = cursor.get();
        let pixel = geo.crs_to_pixel_with_cursor(sx, sy, &mut c);
        cursor.set(c);
        let Some((col, row)) = pixel else {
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
