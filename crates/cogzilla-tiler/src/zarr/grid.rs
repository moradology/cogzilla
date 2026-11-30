//! Shared coordinate-planning, chunk-window bounds, and zoom-range helpers for Zarr grids (#783).
//!
//! Centralizes `ZarrGeo` pixel mapping across `/zarr/*` tiles, bbox/preview/contours/feature
//! renders, and `/stac/*` format-polymorphic Zarr assets so every consumer handles `Regular`,
//! `Rectilinear1D`, and `Curvilinear2D` grids identically.

use cogzilla_kernel::{BandSource, ResampleMode, sample_general};
use cogzilla_proj::CrsModel;
use cogzilla_zarr::{ZarrGeo, ZarrGrid};
use cogzilla_zonal::PolygonMask;

pub(super) fn unshifted_crs(mut crs: &CrsModel) -> &CrsModel {
    while let CrsModel::DatumShifted { inner, .. } = crs {
        crs = inner;
    }
    crs
}

/// Precomputed `(u, v)` source-pixel coordinate plan for a rectangular output grid
/// `(out_w × out_h)` plus `halo` border pixels, along with the covering source window `[wx0..wx1, wy0..wy1]`.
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

    pub fn sample_plane(
        &self,
        src: &BandSource<'_>,
        grid_w: usize,
        grid_h: usize,
        mode: ResampleMode,
    ) -> Vec<f32> {
        let n_px = grid_w * grid_h;
        let mut plane = vec![f32::NAN; n_px];
        match self {
            Self::Separable { u_cols, v_rows, .. } => {
                for py in 0..grid_h {
                    let v = v_rows[py];
                    if !v.is_finite() {
                        continue;
                    }
                    let row_off = py * grid_w;
                    for px in 0..grid_w {
                        let u = u_cols[px];
                        if u.is_finite() {
                            plane[row_off + px] = sample_general(src, u, v, mode);
                        }
                    }
                }
            }
            Self::Dense { u_coords, v_coords, .. } => {
                for i in 0..n_px {
                    let u = u_coords[i];
                    let v = v_coords[i];
                    if u.is_finite() && v.is_finite() {
                        plane[i] = sample_general(src, u, v, mode);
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
    let mut sx = if same_3857 || same_geo {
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
    if let Some(lo) = geo.geographic_0_360_min_lon()
        && sx < lo
    {
        sx += 360.0;
    } else if let Some(hi) = geo.geographic_neg_180_max_lon()
        && sx > hi
    {
        sx -= 360.0;
    }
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

/// Plan `(u, v)` source pixel coordinates and covering chunk window `[wx0..wx1, wy0..wy1]`
/// for any rectangular output grid `(out_w × out_h)` with `halo` border pixels.
#[allow(clippy::too_many_arguments)]
pub fn plan_zarr_rect_uv(
    geo: &ZarrGeo,
    dst_crs: &CrsModel,
    dst_bounds: [f64; 4],
    out_w: u32,
    out_h: u32,
    halo: usize,
    poly_mask: Option<&PolygonMask>,
    native_preview: bool,
    pad: u32,
) -> Option<ZarrRectPlan> {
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
            if let Some((col, row)) = geo.crs_to_pixel(sx, sy) {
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

/// Adaptive error-bounded quadtree filling `(u, v)` coordinates across `(out_w + 2*halo) x (out_h + 2*halo)`.
#[allow(clippy::type_complexity)]
pub(super) fn fill_adaptive_uv_grid(
    geo: &ZarrGeo,
    dst_crs: &CrsModel,
    dst_bounds: [f64; 4],
    out_w: u32,
    out_h: u32,
    halo: usize,
) -> (Vec<f32>, Vec<f32>, f32, f32, f32, f32, bool) {
    let grid_w = (out_w as usize) + 2 * halo;
    let grid_h = (out_h as usize) + 2 * halo;
    let [min_x, min_y, max_x, max_y] = dst_bounds;
    let step_x = (max_x - min_x) / (out_w.max(1) as f64);
    let step_y = (max_y - min_y) / (out_h.max(1) as f64);
    let same_3857 =
        matches!(dst_crs, CrsModel::Epsg3857) && matches!(geo.crs.model, CrsModel::Epsg3857);
    let same_geo = dst_crs.is_wgs84_degrees() && geo.crs.model.is_wgs84_degrees();

    let fw = geo.width as f32;
    let fh = geo.height as f32;
    let n_px = grid_w * grid_h;
    let mut u = vec![f32::NAN; n_px];
    let mut v = vec![f32::NAN; n_px];
    let mut min_u = f32::INFINITY;
    let mut max_u = f32::NEG_INFINITY;
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    let mut any_in = false;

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

    let block_could_intersect = |x0: usize, y0: usize, x1: usize, y1: usize| -> bool {
        if geo.is_regular() {
            return true;
        }
        let bx0 = min_x + ((x0 as isize - halo as isize) as f64) * step_x;
        let bx1 = min_x + ((x1 as isize - halo as isize + 1) as f64) * step_x;
        let by1 = max_y - ((y0 as isize - halo as isize) as f64) * step_y;
        let by0 = max_y - ((y1 as isize - halo as isize + 1) as f64) * step_y;
        if same_3857 || same_geo {
            geo.covering_pixel_bounds_for_crs_bbox(bx0.min(bx1), by0.min(by1), bx0.max(bx1), by0.max(by1))
                .is_some()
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
                return false;
            }
            geo.covering_pixel_bounds_for_crs_bbox(sx_min, sy_min, sx_max, sy_max)
                .is_some()
        }
    };

    #[allow(clippy::too_many_arguments)]
    fn fill_cell<F, G>(
        x0: usize,
        y0: usize,
        x1: usize,
        y1: usize,
        c00: (f32, f32),
        c10: (f32, f32),
        c01: (f32, f32),
        c11: (f32, f32),
        grid_w: usize,
        halo: usize,
        out_w: usize,
        out_h: usize,
        fw: f32,
        fh: f32,
        project_px: &F,
        block_could_intersect: &G,
        u: &mut [f32],
        v: &mut [f32],
        any_in: &mut bool,
        min_u: &mut f32,
        max_u: &mut f32,
        min_v: &mut f32,
        max_v: &mut f32,
    ) where
        F: Fn(usize, usize) -> (f32, f32),
        G: Fn(usize, usize, usize, usize) -> bool,
    {
        let w = x1 - x0;
        let h = y1 - y0;
        if w <= 2 || h <= 2 {
            for py in y0..=y1 {
                let row_off = py * grid_w;
                let row_in_interior = py >= halo && py < halo + out_h;
                for px in x0..=x1 {
                    let (uu, vv) = project_px(px, py);
                    u[row_off + px] = uu;
                    v[row_off + px] = vv;
                    if uu >= -1.0 && uu <= fw && vv >= -1.0 && vv <= fh {
                        if row_in_interior && px >= halo && px < halo + out_w {
                            *any_in = true;
                        }
                        *min_u = (*min_u).min(uu);
                        *max_u = (*max_u).max(uu);
                        *min_v = (*min_v).min(vv);
                        *max_v = (*max_v).max(vv);
                    }
                }
            }
            return;
        }

        let all_finite = c00.0.is_finite()
            && c00.1.is_finite()
            && c10.0.is_finite()
            && c10.1.is_finite()
            && c01.0.is_finite()
            && c01.1.is_finite()
            && c11.0.is_finite()
            && c11.1.is_finite();

        let xm = (x0 + x1) / 2;
        let ym = (y0 + y1) / 2;

        if all_finite {
            let max_span_u = (c10.0 - c00.0)
                .abs()
                .max((c11.0 - c01.0).abs())
                .max((c01.0 - c00.0).abs());
            let max_span_v = (c01.1 - c00.1)
                .abs()
                .max((c11.1 - c10.1).abs())
                .max((c10.1 - c00.1).abs());
            let jump_guard = max_span_u <= 0.35 * fw.max(4.0) && max_span_v <= 0.35 * fh.max(4.0);

            if jump_guard {
                let tx = (xm - x0) as f32 / (w as f32);
                let ty = (ym - y0) as f32 / (h as f32);
                let interp = |fx: f32, fy: f32| -> (f32, f32) {
                    let top_u = c00.0 + (c10.0 - c00.0) * fx;
                    let bot_u = c01.0 + (c11.0 - c01.0) * fx;
                    let top_v = c00.1 + (c10.1 - c00.1) * fx;
                    let bot_v = c01.1 + (c11.1 - c01.1) * fx;
                    (top_u + (bot_u - top_u) * fy, top_v + (bot_v - top_v) * fy)
                };

                let cm = project_px(xm, ym);
                if cm.0.is_finite() && cm.1.is_finite() {
                    let est_m = interp(tx, ty);
                    let err_m = (cm.0 - est_m.0).abs().max((cm.1 - est_m.1).abs());

                    let margin = 2.0 + err_m * 2.0;
                    let all_left = c00.0 < -margin
                        && c10.0 < -margin
                        && c01.0 < -margin
                        && c11.0 < -margin
                        && cm.0 < -margin;
                    let all_right = c00.0 > fw + margin
                        && c10.0 > fw + margin
                        && c01.0 > fw + margin
                        && c11.0 > fw + margin
                        && cm.0 > fw + margin;
                    let all_above = c00.1 < -margin
                        && c10.1 < -margin
                        && c01.1 < -margin
                        && c11.1 < -margin
                        && cm.1 < -margin;
                    let all_below = c00.1 > fh + margin
                        && c10.1 > fh + margin
                        && c01.1 > fh + margin
                        && c11.1 > fh + margin
                        && cm.1 > fh + margin;
                    if (all_left || all_right || all_above || all_below) && err_m < 4.0 {
                        return;
                    }

                    if err_m <= 0.05 {
                        let ct = project_px(xm, y0);
                        let cl = project_px(x0, ym);
                        let est_t = interp(tx, 0.0);
                        let est_l = interp(0.0, ty);
                        let err_t = (ct.0 - est_t.0).abs().max((ct.1 - est_t.1).abs());
                        let err_l = (cl.0 - est_l.0).abs().max((cl.1 - est_l.1).abs());
                        if ct.0.is_finite()
                            && cl.0.is_finite()
                            && err_t <= 0.05
                            && err_l <= 0.05
                        {
                            let inv_w = 1.0f32 / (w as f32);
                            let inv_h = 1.0f32 / (h as f32);
                            for py in y0..=y1 {
                                let fy = (py - y0) as f32 * inv_h;
                                let lu = c00.0 + (c01.0 - c00.0) * fy;
                                let ru = c10.0 + (c11.0 - c10.0) * fy;
                                let lv = c00.1 + (c01.1 - c00.1) * fy;
                                let rv = c10.1 + (c11.1 - c10.1) * fy;
                                let du = (ru - lu) * inv_w;
                                let dv = (rv - lv) * inv_w;
                                let row_off = py * grid_w;
                                let row_in_interior = py >= halo && py < halo + out_h;
                                let mut uu = lu;
                                let mut vv = lv;
                                for px in x0..=x1 {
                                    u[row_off + px] = uu;
                                    v[row_off + px] = vv;
                                    if uu >= -1.0 && uu <= fw && vv >= -1.0 && vv <= fh {
                                        if row_in_interior && px >= halo && px < halo + out_w {
                                            *any_in = true;
                                        }
                                        *min_u = (*min_u).min(uu);
                                        *max_u = (*max_u).max(uu);
                                        *min_v = (*min_v).min(vv);
                                        *max_v = (*max_v).max(vv);
                                    }
                                    uu += du;
                                    vv += dv;
                                }
                            }
                            return;
                        }
                    }
                }
            }
        } else if !c00.0.is_finite()
            && !c10.0.is_finite()
            && !c01.0.is_finite()
            && !c11.0.is_finite()
            && !block_could_intersect(x0, y0, x1, y1)
        {
            return;
        }

        let q00_10 = project_px(xm, y0);
        let q00_01 = project_px(x0, ym);
        let q00_11 = project_px(xm, ym);
        fill_cell(
            x0, y0, xm, ym, c00, q00_10, q00_01, q00_11, grid_w, halo, out_w, out_h, fw, fh,
            project_px, block_could_intersect, u, v, any_in, min_u, max_u, min_v, max_v,
        );
        if xm < x1 {
            let q10_00 = project_px(xm + 1, y0);
            let q10_01 = project_px(xm + 1, ym);
            let q10_11 = project_px(x1, ym);
            fill_cell(
                xm + 1, y0, x1, ym, q10_00, c10, q10_01, q10_11, grid_w, halo, out_w, out_h, fw,
                fh, project_px, block_could_intersect, u, v, any_in, min_u, max_u, min_v, max_v,
            );
        }
        if ym < y1 {
            let q01_00 = project_px(x0, ym + 1);
            let q01_10 = project_px(xm, ym + 1);
            let q01_11 = project_px(xm, y1);
            fill_cell(
                x0, ym + 1, xm, y1, q01_00, q01_10, c01, q01_11, grid_w, halo, out_w, out_h, fw,
                fh, project_px, block_could_intersect, u, v, any_in, min_u, max_u, min_v, max_v,
            );
        }
        if xm < x1 && ym < y1 {
            let q11_00 = project_px(xm + 1, ym + 1);
            let q11_10 = project_px(x1, ym + 1);
            let q11_01 = project_px(xm + 1, y1);
            fill_cell(
                xm + 1, ym + 1, x1, y1, q11_00, q11_10, q11_01, c11, grid_w, halo, out_w, out_h,
                fw, fh, project_px, block_could_intersect, u, v, any_in, min_u, max_u, min_v,
                max_v,
            );
        }
    }

    let step = 16usize;
    let mut y0 = 0usize;
    while y0 < grid_h {
        let y1 = (y0 + step - 1).min(grid_h - 1);
        let mut x0 = 0usize;
        while x0 < grid_w {
            let x1 = (x0 + step - 1).min(grid_w - 1);
            let c00 = project_px(x0, y0);
            let c10 = project_px(x1, y0);
            let c01 = project_px(x0, y1);
            let c11 = project_px(x1, y1);
            fill_cell(
                x0,
                y0,
                x1,
                y1,
                c00,
                c10,
                c01,
                c11,
                grid_w,
                halo,
                out_w as usize,
                out_h as usize,
                fw,
                fh,
                &project_px,
                &block_could_intersect,
                &mut u,
                &mut v,
                &mut any_in,
                &mut min_u,
                &mut max_u,
                &mut min_v,
                &mut max_v,
            );
            x0 += step;
        }
        y0 += step;
    }

    (u, v, min_u, max_u, min_v, max_v, any_in)
}


pub use super::grid_plan::{
    build_general_tile_plan, build_zarr_tile_plan, multiscale_downsample_factor,
    sample_zarr_footprint_grid, wgs84_bounds_for_geo, zarr_geo_covers_bbox,
    zoom_range_for_zarr_geo,
};

pub use super::grid_coords::{
    BuiltZarrRectCoords, ZarrRectCoords, build_zarr_rect_coords, crs_is_separable_axis,
    crs_models_exact_same, pack_polygon_center_mask_bits, sample_zarr_scalar,
};
