//! Shared coordinate-planning, chunk-window bounds, and zoom-range helpers for Zarr grids (#783).
//!
//! Centralizes `ZarrGeo` pixel mapping across `/zarr/*` tiles, bbox/preview/contours/feature
//! renders, and `/stac/*` format-polymorphic Zarr assets so every consumer handles `Regular`,
//! `Rectilinear1D`, and `Curvilinear2D` grids identically.

use crate::PolygonMask;
use cogzilla_proj::{AdaptiveGridConfig, CrsModel, Projection, fill_adaptive_grid};
use cogzilla_zarr::{ZarrGeo, ZarrGrid};

use super::grid_coords::ZarrRectCoords;

/// True iff `dst_crs` -> `src_crs` is strictly axis-separable (`x = f(dx)`, `y = g(dy)`).
#[inline]
pub fn is_separable_crs_pair(dst_crs: &CrsModel, src_crs: &CrsModel) -> bool {
    let is_sep = |c: &CrsModel| {
        c.datum_bridge().is_wgs84()
            && matches!(
                c.projection(),
                Projection::WebMercator
                    | Projection::WorldMercator
                    | Projection::Geographic
                    | Projection::CylindricalEqualArea(_)
                    | Projection::Equirectangular(_)
                    | Projection::Mercator(_)
            )
    };
    let same = (*dst_crs == CrsModel::WEB_MERCATOR && *src_crs == CrsModel::WEB_MERCATOR)
        || (dst_crs.is_wgs84_degrees() && src_crs.is_wgs84_degrees());
    same || (is_sep(dst_crs) && is_sep(src_crs))
}

pub(super) fn straddles_src_branch_cut(
    src_crs: &CrsModel,
    dst_crs: &CrsModel,
    dst_bounds: [f64; 4],
) -> bool {
    let branch_lon0_deg: Option<f64> = match src_crs.projection() {
        Projection::Sinusoidal(p) => Some(p.lon0_deg()),
        Projection::EqualEarth(p) => Some(p.lon0_deg()),
        Projection::Mollweide(p) => Some(p.lon0_deg()),
        Projection::Albers(p) => Some(p.lon0_deg()),
        Projection::LambertConformalConic(p) => Some(p.lon0_deg()),
        Projection::CylindricalEqualArea(p) => Some(p.lon0_deg()),
        Projection::Equirectangular(p) => Some(p.lon0_deg()),
        Projection::Mercator(p) => Some(p.lon0_deg()),
        _ => None,
    };
    let branch_lon0 = branch_lon0_deg.map(f64::to_radians);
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
    let same_3857 = *dst_crs == CrsModel::WEB_MERCATOR && geo.crs.model == CrsModel::WEB_MERCATOR;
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
    let sx = geo.lon_domain().wrap(sx);
    Some(geo.sampling_column(match &geo.grid {
        ZarrGrid::Regular(aff) => {
            let inv = aff.invert()?;
            inv.a * sx + inv.c
        }
        ZarrGrid::Rectilinear1D(rect) => rect.x.coord_to_pixel(sx),
        ZarrGrid::Curvilinear2D(_) => return None,
    }))
}

pub(super) fn map_separable_y_val(
    geo: &ZarrGeo,
    dst_crs: &CrsModel,
    mid_x: f64,
    dy: f64,
) -> Option<f64> {
    let same_3857 = *dst_crs == CrsModel::WEB_MERCATOR && geo.crs.model == CrsModel::WEB_MERCATOR;
    let same_geo = dst_crs.is_wgs84_degrees() && geo.crs.model.is_wgs84_degrees();
    let sy = if same_3857 || same_geo {
        dy
    } else {
        let (_, lat) = dst_crs.to_lonlat_deg(mid_x, dy);
        if !lat.is_finite() {
            return None;
        }
        let src_lon_ref = match geo.crs.model.projection() {
            Projection::CylindricalEqualArea(p) => p.lon0_deg(),
            Projection::Equirectangular(p) => p.lon0_deg(),
            Projection::Mercator(p) => p.lon0_deg(),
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

/// Preserve the f64 cell decision when compacting a fractional centre. Move
/// at most one representable step so interpolating kernels retain the fraction.
pub(super) fn compact_center(edge: f64) -> f32 {
    let center = edge - 0.5;
    let narrow = center as f32;
    let index = cogzilla_raster::nearest_index_f64(center);
    match cogzilla_kernel::nearest_index(narrow).cmp(&index) {
        std::cmp::Ordering::Greater => narrow.next_down(),
        std::cmp::Ordering::Less => narrow.next_up(),
        std::cmp::Ordering::Equal => narrow,
    }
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

/// Plan `(u, v)` source pixel coordinates and half-open source pixel bounds
/// `(col_start, row_start, col_end, row_end)` (exclusive ends)
/// for any rectangular output grid `(out_w × out_h)` with `halo` border pixels.
pub fn plan_zarr_rect_uv(
    params: &ZarrRectUvParams<'_>,
) -> Option<(ZarrRectCoords, (u32, u32, u32, u32))> {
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
            u_cols.push(compact_center((px as f64 + 0.5) * sx));
        }
        for py in 0..grid_h {
            v_rows.push(compact_center((py as f64 + 0.5) * sy));
        }
        return Some((
            ZarrRectCoords::Separable { u_cols, v_rows },
            (0, 0, ifd_w, ifd_h),
        ));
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
                let uu = compact_center(col);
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
                let vv = compact_center(row);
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
        let wx1 = (max_u.ceil().max(0.0) as u32)
            .saturating_add(1)
            .saturating_add(pad)
            .min(ifd_w);
        let wy1 = (max_v.ceil().max(0.0) as u32)
            .saturating_add(1)
            .saturating_add(pad)
            .min(ifd_h);
        return Some((
            ZarrRectCoords::Separable { u_cols, v_rows },
            (wx0, wy0, wx1, wy1),
        ));
    }

    // Adaptive error-bounded quadtree for Curvilinear2D and non-separable grids when unmasked.
    if poly_mask.is_none() && geo.x_topology().unique_samples().is_none() {
        let (u_coords, v_coords, min_u, max_u, min_v, max_v, any_in) =
            fill_adaptive_uv_grid(geo, dst_crs, dst_bounds, out_w, out_h, halo);
        if !any_in {
            return None;
        }
        let wx0 = (min_u.floor().max(0.0) as u32).saturating_sub(pad);
        let wy0 = (min_v.floor().max(0.0) as u32).saturating_sub(pad);
        let wx1 = (max_u.ceil().max(0.0) as u32)
            .saturating_add(1)
            .saturating_add(pad)
            .min(ifd_w);
        let wy1 = (max_v.ceil().max(0.0) as u32)
            .saturating_add(1)
            .saturating_add(pad)
            .min(ifd_h);
        return Some((
            ZarrRectCoords::Exact2D {
                u_map: u_coords,
                v_map: v_coords,
            },
            (wx0, wy0, wx1, wy1),
        ));
    }

    let proj = ZarrDstProjector::new(geo, dst_crs);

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
            let Some((sx, sy)) = proj.project_to_src(dx, dy, poly_mask) else {
                continue;
            };
            if let Some((col, row)) = geo.crs_to_pixel_with_cursor(sx, sy, &mut cursor) {
                let uu = compact_center(col);
                let vv = compact_center(row);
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
    let wx1 = (max_u.ceil().max(0.0) as u32)
        .saturating_add(1)
        .saturating_add(pad)
        .min(ifd_w);
    let wy1 = (max_v.ceil().max(0.0) as u32)
        .saturating_add(1)
        .saturating_add(pad)
        .min(ifd_h);

    Some((
        ZarrRectCoords::Exact2D {
            u_map: u_coords,
            v_map: v_coords,
        },
        (wx0, wy0, wx1, wy1),
    ))
}

pub(super) struct ZarrDstProjector<'a> {
    geo: &'a ZarrGeo,
    dst_crs: &'a CrsModel,
    identity: bool,
}

impl<'a> ZarrDstProjector<'a> {
    #[inline(always)]
    pub(super) fn new(geo: &'a ZarrGeo, dst_crs: &'a CrsModel) -> Self {
        let same_3857 =
            *dst_crs == CrsModel::WEB_MERCATOR && geo.crs.model == CrsModel::WEB_MERCATOR;
        let same_geo = dst_crs.is_wgs84_degrees() && geo.crs.model.is_wgs84_degrees();
        Self {
            geo,
            dst_crs,
            identity: same_3857 || same_geo,
        }
    }

    #[inline(always)]
    pub(super) fn project_to_src(
        &self,
        dx: f64,
        dy: f64,
        poly_mask: Option<&PolygonMask>,
    ) -> Option<(f64, f64)> {
        #[cfg(not(feature = "zonal"))]
        let _ = poly_mask;
        #[cfg(feature = "zonal")]
        if let Some(pm) = poly_mask {
            let (lon, lat) = self.dst_crs.to_lonlat_deg(dx, dy);
            if !lon.is_finite() || !lat.is_finite() || !pm.contains(lon, lat) {
                return None;
            }
            return Some(if self.identity {
                (dx, dy)
            } else {
                self.geo.crs.model.from_lonlat_deg(lon, lat)
            });
        }
        if self.identity {
            Some((dx, dy))
        } else {
            let (lon, lat) = self.dst_crs.to_lonlat_deg(dx, dy);
            (lon.is_finite() && lat.is_finite())
                .then(|| self.geo.crs.model.from_lonlat_deg(lon, lat))
        }
    }

    #[inline(always)]
    pub(super) fn project_to_uv(&self, dx: f64, dy: f64) -> (f32, f32) {
        let Some((sx, sy)) = self.project_to_src(dx, dy, None) else {
            return (f32::NAN, f32::NAN);
        };
        let Some((col, row)) = self.geo.crs_to_pixel(sx, sy) else {
            return (f32::NAN, f32::NAN);
        };
        (compact_center(col), compact_center(row))
    }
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
    let proj = ZarrDstProjector::new(geo, dst_crs);

    let n_px = grid_w * grid_h;
    let mut u = vec![f32::NAN; n_px];
    let mut v = vec![f32::NAN; n_px];

    let project_px = |px_g: usize, py_g: usize| -> (f32, f32) {
        let px_s = px_g as isize - halo as isize;
        let py_s = py_g as isize - halo as isize;
        let dx = min_x + (px_s as f64 + 0.5) * step_x;
        let dy = max_y - (py_s as f64 + 0.5) * step_y;
        proj.project_to_uv(dx, dy)
    };

    let skip_all_nan_cell = |x0: usize, y0: usize, x1: usize, y1: usize| -> bool {
        if geo.is_regular() {
            return false;
        }
        let bx0 = min_x + ((x0 as isize - halo as isize) as f64) * step_x;
        let bx1 = min_x + ((x1 as isize - halo as isize + 1) as f64) * step_x;
        let by1 = max_y - ((y0 as isize - halo as isize) as f64) * step_y;
        let by0 = max_y - ((y1 as isize - halo as isize + 1) as f64) * step_y;
        if proj.identity {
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
mod tests;
