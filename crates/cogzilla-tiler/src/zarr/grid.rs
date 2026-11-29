//! Shared coordinate-planning, chunk-window bounds, and zoom-range helpers for Zarr grids (#783).
//!
//! Centralizes `ZarrGeo` pixel mapping across `/zarr/*` tiles, bbox/preview/contours/feature
//! renders, and `/stac/*` format-polymorphic Zarr assets so every consumer handles `Regular`,
//! `Rectilinear1D`, and `Curvilinear2D` grids identically.

use cogzilla_kernel::{
    BandSource, ResampleMode, sample_complex_general_scaled, sample_f64_general, sample_general,
};
use cogzilla_proj::{CoordPlan, CrsModel, GRID_DIM, TileCoord};
use cogzilla_tms::TmsDef;
use cogzilla_zarr::{ZarrGeo, ZarrGrid};
use cogzilla_zonal::PolygonMask;

fn unshifted_crs(mut crs: &CrsModel) -> &CrsModel {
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

fn straddles_src_branch_cut(src_crs: &CrsModel, dst_crs: &CrsModel, dst_bounds: [f64; 4]) -> bool {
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

fn map_separable_x_val(geo: &ZarrGeo, dst_crs: &CrsModel, dx: f64) -> Option<f64> {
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

fn map_separable_y_val(geo: &ZarrGeo, dst_crs: &CrsModel, mid_x: f64, dy: f64) -> Option<f64> {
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
fn fill_adaptive_uv_grid(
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

/// Build an exact `CoordPlan<N>` from TMS bounds `[minx, miny, maxx, maxy]` in `dst_crs` into
/// the Zarr array's pixel grid (`geo`).
pub fn build_zarr_tile_plan<const N: usize>(
    tms_id: &str,
    tile: TileCoord,
    dst_crs: &CrsModel,
    dst_bounds: [f64; 4],
    geo: &ZarrGeo,
) -> Option<CoordPlan<N>> {
    match &geo.grid {
        ZarrGrid::Regular(aff) => {
            let crs_to_pixel = aff.invert()?;
            if tms_id == "WebMercatorQuad" {
                return CoordPlan::<N>::build(
                    &geo.crs.model,
                    &crs_to_pixel,
                    None,
                    geo.width,
                    geo.height,
                    tile,
                );
            }
            build_general_tile_plan_from_fn::<N>(dst_crs, dst_bounds, geo)
        }
        ZarrGrid::Rectilinear1D(_) => {
            if is_separable_crs_pair(dst_crs, &geo.crs.model)
                && !straddles_src_branch_cut(&geo.crs.model, dst_crs, dst_bounds)
            {
                return build_rectilinear_separable_plan::<N>(dst_crs, dst_bounds, geo);
            }
            build_general_tile_plan_from_fn::<N>(dst_crs, dst_bounds, geo)
        }
        ZarrGrid::Curvilinear2D(_) => {
            if let Some(grid_plan) = try_build_grid2d_plan::<N>(dst_crs, dst_bounds, geo) {
                return Some(grid_plan);
            }
            build_general_tile_plan_from_fn::<N>(dst_crs, dst_bounds, geo)
        }
    }
}

fn try_build_grid2d_plan<const N: usize>(
    dst_crs: &CrsModel,
    dst_bounds: [f64; 4],
    geo: &ZarrGeo,
) -> Option<CoordPlan<N>> {
    if N < 16 || straddles_src_branch_cut(&geo.crs.model, dst_crs, dst_bounds) {
        return None;
    }
    let ifd_w = geo.width;
    let ifd_h = geo.height;
    let [min_x, min_y, max_x, max_y] = dst_bounds;
    let step_x = (max_x - min_x) / (N as f64);
    let step_y = (max_y - min_y) / (N as f64);
    let same_3857 =
        matches!(dst_crs, CrsModel::Epsg3857) && matches!(geo.crs.model, CrsModel::Epsg3857);
    let same_geo = dst_crs.is_wgs84_degrees() && geo.crs.model.is_wgs84_degrees();

    let eval_px = |px_f: f64, py_f: f64| -> (f32, f32) {
        let dx = min_x + (px_f + 0.5) * step_x;
        let dy = max_y - (py_f + 0.5) * step_y;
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

    let mut grid_u = [0.0f32; GRID_DIM * GRID_DIM];
    let mut grid_v = [0.0f32; GRID_DIM * GRID_DIM];
    let cell_px = (N as f64) / ((GRID_DIM - 1) as f64);
    for gy in 0..GRID_DIM {
        let py_f = (gy as f64) * cell_px;
        for gx in 0..GRID_DIM {
            let px_f = (gx as f64) * cell_px;
            let (uu, vv) = eval_px(px_f, py_f);
            if !uu.is_finite() || !vv.is_finite() {
                return None;
            }
            grid_u[gy * GRID_DIM + gx] = uu;
            grid_v[gy * GRID_DIM + gx] = vv;
        }
    }

    // Verify bilinear error at cell centers across a 4x4 sub-sample of the 16x16 grid cells.
    let fw = ifd_w as f32;
    let fh = ifd_h as f32;
    for gy in (0..GRID_DIM - 1).step_by(4) {
        for gx in (0..GRID_DIM - 1).step_by(4) {
            let i00 = gy * GRID_DIM + gx;
            let i10 = i00 + 1;
            let i01 = i00 + GRID_DIM;
            let i11 = i01 + 1;
            let span_u = (grid_u[i10] - grid_u[i00])
                .abs()
                .max((grid_u[i01] - grid_u[i00]).abs());
            let span_v = (grid_v[i01] - grid_v[i00])
                .abs()
                .max((grid_v[i10] - grid_v[i00]).abs());
            if span_u > 0.25 * fw.max(4.0) || span_v > 0.25 * fh.max(4.0) {
                return None;
            }
            let est_u = 0.25 * (grid_u[i00] + grid_u[i10] + grid_u[i01] + grid_u[i11]);
            let est_v = 0.25 * (grid_v[i00] + grid_v[i10] + grid_v[i01] + grid_v[i11]);
            let (eu, ev) = eval_px((gx as f64 + 0.5) * cell_px, (gy as f64 + 0.5) * cell_px);
            if !eu.is_finite()
                || !ev.is_finite()
                || (eu - est_u).abs() > 0.08
                || (ev - est_v).abs() > 0.08
            {
                return None;
            }
        }
    }

    let mut min_u = f32::INFINITY;
    let mut max_u = f32::NEG_INFINITY;
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    let last = GRID_DIM - 1;
    let t_edge = ((cell_px - 1.0) / cell_px) as f32;
    let mut track = |uu: f32, vv: f32| {
        min_u = min_u.min(uu);
        max_u = max_u.max(uu);
        min_v = min_v.min(vv);
        max_v = max_v.max(vv);
    };
    for gy in 0..last {
        for gx in 0..last {
            track(grid_u[gy * GRID_DIM + gx], grid_v[gy * GRID_DIM + gx]);
        }
        let i0 = gy * GRID_DIM + (last - 1);
        let i1 = gy * GRID_DIM + last;
        track(
            grid_u[i0] + t_edge * (grid_u[i1] - grid_u[i0]),
            grid_v[i0] + t_edge * (grid_v[i1] - grid_v[i0]),
        );
    }
    for gx in 0..last {
        let i0 = (last - 1) * GRID_DIM + gx;
        let i1 = last * GRID_DIM + gx;
        track(
            grid_u[i0] + t_edge * (grid_u[i1] - grid_u[i0]),
            grid_v[i0] + t_edge * (grid_v[i1] - grid_v[i0]),
        );
    }
    let c00 = (last - 1) * GRID_DIM + (last - 1);
    let c10 = (last - 1) * GRID_DIM + last;
    let c01 = last * GRID_DIM + (last - 1);
    let c11 = last * GRID_DIM + last;
    let u_top = grid_u[c00] + t_edge * (grid_u[c10] - grid_u[c00]);
    let u_bot = grid_u[c01] + t_edge * (grid_u[c11] - grid_u[c01]);
    let v_top = grid_v[c00] + t_edge * (grid_v[c10] - grid_v[c00]);
    let v_bot = grid_v[c01] + t_edge * (grid_v[c11] - grid_v[c01]);
    track(u_top + t_edge * (u_bot - u_top), v_top + t_edge * (v_bot - v_top));

    if !min_u.is_finite()
        || max_u < -0.5
        || min_u > (ifd_w as f32 - 0.5)
        || max_v < -0.5
        || min_v > (ifd_h as f32 - 0.5)
    {
        return None;
    }

    let src_min_col = (min_u.floor() as i32).max(0);
    let src_max_col = (max_u.floor() as i32).saturating_add(1).min(ifd_w as i32 - 1);
    let src_min_row = (min_v.floor() as i32).max(0);
    let src_max_row = (max_v.floor() as i32).saturating_add(1).min(ifd_h as i32 - 1);
    if src_min_col > src_max_col || src_min_row > src_max_row {
        return None;
    }
    let all_in_bounds = min_u >= 0.0
        && min_v >= 0.0
        && (max_u.floor() as i32).saturating_add(1) < ifd_w as i32
        && (max_v.floor() as i32).saturating_add(1) < ifd_h as i32;

    Some(CoordPlan::Grid2D {
        grid_u,
        grid_v,
        src_min_col,
        src_max_col,
        src_min_row,
        src_max_row,
        all_in_bounds,
    })
}

fn build_rectilinear_separable_plan<const N: usize>(
    dst_crs: &CrsModel,
    dst_bounds: [f64; 4],
    geo: &ZarrGeo,
) -> Option<CoordPlan<N>> {
    let ifd_w = geo.width;
    let ifd_h = geo.height;
    let [min_x, min_y, max_x, max_y] = dst_bounds;
    let step_x = (max_x - min_x) / (N as f64);
    let step_y = (max_y - min_y) / (N as f64);
    let mid_x = 0.5 * (min_x + max_x);

    let mut u = Box::new([0.0f32; N]);
    let mut v = Box::new([0.0f32; N]);
    let mut min_u = f32::INFINITY;
    let mut max_u = f32::NEG_INFINITY;
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;

    for px in 0..N {
        let dx = min_x + (px as f64 + 0.5) * step_x;
        let col = map_separable_x_val(geo, dst_crs, dx)?;
        let uu = (col - 0.5) as f32;
        u[px] = uu;
        min_u = min_u.min(uu);
        max_u = max_u.max(uu);
    }
    for py in 0..N {
        let dy = max_y - (py as f64 + 0.5) * step_y;
        let row = map_separable_y_val(geo, dst_crs, mid_x, dy)?;
        let vv = (row - 0.5) as f32;
        v[py] = vv;
        min_v = min_v.min(vv);
        max_v = max_v.max(vv);
    }

    if !min_u.is_finite()
        || !min_v.is_finite()
        || max_u < -0.5
        || min_u > (ifd_w as f32 - 0.5)
        || max_v < -0.5
        || min_v > (ifd_h as f32 - 0.5)
    {
        return None;
    }

    let src_min_col = (min_u.floor() as i32).max(0);
    let src_max_col = (max_u.floor() as i32).saturating_add(1).min(ifd_w as i32 - 1);
    let src_min_row = (min_v.floor() as i32).max(0);
    let src_max_row = (max_v.floor() as i32).saturating_add(1).min(ifd_h as i32 - 1);
    if src_min_col > src_max_col || src_min_row > src_max_row {
        return None;
    }

    let all_in_bounds = min_u >= 0.0
        && min_v >= 0.0
        && (max_u.floor() as i32).saturating_add(1) < ifd_w as i32
        && (max_v.floor() as i32).saturating_add(1) < ifd_h as i32;

    Some(CoordPlan::Separable1D {
        u,
        v,
        src_min_col,
        src_max_col,
        src_min_row,
        src_max_row,
        all_in_bounds,
    })
}

fn build_general_tile_plan_from_fn<const N: usize>(
    dst_crs: &CrsModel,
    dst_bounds: [f64; 4],
    geo: &ZarrGeo,
) -> Option<CoordPlan<N>> {
    let ifd_w = geo.width;
    let ifd_h = geo.height;
    let (u_vec, v_vec, min_u, max_u, min_v, max_v, any_in) =
        fill_adaptive_uv_grid(geo, dst_crs, dst_bounds, N as u32, N as u32, 0);
    if !any_in {
        return None;
    }
    let src_min_col = (min_u.floor() as i32).max(0);
    let src_max_col = (max_u.floor() as i32)
        .saturating_add(1)
        .min(ifd_w as i32 - 1);
    let src_min_row = (min_v.floor() as i32).max(0);
    let src_max_row = (max_v.floor() as i32)
        .saturating_add(1)
        .min(ifd_h as i32 - 1);
    if src_min_col > src_max_col || src_min_row > src_max_row {
        return None;
    }
    Some(CoordPlan::Exact2D {
        u: u_vec.into_boxed_slice(),
        v: v_vec.into_boxed_slice(),
        src_min_col,
        src_max_col,
        src_min_row,
        src_max_row,
        all_in_bounds: false,
    })
}

/// Compute `(minzoom, maxzoom)` for a `ZarrGeo` in `tms`.
pub fn zoom_range_for_zarr_geo(tms: &TmsDef, geo: &ZarrGeo) -> (u8, u8) {
    match &geo.grid {
        ZarrGrid::Regular(aff) => {
            tms.zoom_range_for_cog(&geo.crs.model, aff, geo.width, geo.height, 1.0)
        }
        ZarrGrid::Rectilinear1D(_) | ZarrGrid::Curvilinear2D(_) => {
            zoom_range_for_non_regular_zarr(tms, geo)
        }
    }
}

fn zoom_range_for_non_regular_zarr(tms: &TmsDef, geo: &ZarrGeo) -> (u8, u8) {
    let wgs = geo.wgs84_bounds();
    let wf = (geo.width.max(1)) as f64;
    let hf = (geo.height.max(1)) as f64;
    let first_z = tms
        .matrices
        .iter()
        .filter_map(|m| m.id.parse::<u8>().ok())
        .min()
        .unwrap_or(0);
    let last_z = tms
        .matrices
        .iter()
        .filter_map(|m| m.id.parse::<u8>().ok())
        .max()
        .unwrap_or(first_z);

    let Ok(dst_crs) = tms.crs_model() else {
        return (first_z, last_z);
    };

    // Estimate finest local step in `dst_crs` at raster center + overall warped span.
    let cx = wf * 0.5;
    let cy = hf * 0.5;
    let to_dst = |col: f64, row: f64| -> Option<(f64, f64)> {
        let (sx, sy) = geo.pixel_to_crs(col, row);
        if !sx.is_finite() || !sy.is_finite() {
            return None;
        }
        let (lon, lat) = geo.crs.model.to_lonlat_deg(sx, sy);
        if !lon.is_finite() || !lat.is_finite() {
            return None;
        }
        let clat = if matches!(dst_crs, CrsModel::Epsg3857) {
            lat.clamp(-85.05112878, 85.05112878)
        } else {
            lat
        };
        let (dx, dy) = dst_crs.from_lonlat_deg(lon, clat);
        (dx.is_finite() && dy.is_finite()).then_some((dx, dy))
    };

    let local_res = if let (Some((x0, y0)), Some((x1, y1)), Some((x2, y2))) = (
        to_dst(cx, cy),
        to_dst((cx + 1.0).min(wf), cy),
        to_dst(cx, (cy + 1.0).min(hf)),
    ) {
        let rx = (x1 - x0).hypot(y1 - y0);
        let ry = (x2 - x0).hypot(y2 - y0);
        let m = rx.min(ry);
        (m.is_finite() && m > 0.0).then_some(m)
    } else {
        None
    };

    let min_lat = if matches!(dst_crs, CrsModel::Epsg3857) {
        wgs[1].clamp(-85.05112878, 85.05112878)
    } else {
        wgs[1]
    };
    let max_lat = if matches!(dst_crs, CrsModel::Epsg3857) {
        wgs[3].clamp(-85.05112878, 85.05112878)
    } else {
        wgs[3]
    };
    let span_res = if matches!(dst_crs, CrsModel::Epsg3857) {
        let (ax, ay) = CrsModel::Epsg3857.from_lonlat_deg(wgs[0], min_lat);
        let (bx, by) = CrsModel::Epsg3857.from_lonlat_deg(wgs[2], max_lat);
        let diag = (bx - ax).hypot(by - ay);
        if diag.is_finite() && diag > 0.0 {
            Some(diag / wf.hypot(hf))
        } else {
            None
        }
    } else {
        let (ax, ay) = dst_crs.from_lonlat_deg(wgs[0], min_lat);
        let (bx, by) = dst_crs.from_lonlat_deg(wgs[2], max_lat);
        let diag = (bx - ax).hypot(by - ay);
        if diag.is_finite() && diag > 0.0 {
            Some(diag / wf.hypot(hf))
        } else {
            None
        }
    };

    let res = match (local_res, span_res) {
        (Some(a), Some(b)) => a.min(b),
        (Some(a), None) => a,
        (None, Some(b)) => b,
        (None, None) => return (first_z, last_z.min(12).max(first_z)),
    }
    .max(1e-9);

    let mut max_z = first_z;
    for m in tms.matrices {
        if let Ok(z) = m.id.parse::<u8>() {
            max_z = z;
            if m.cell_size <= res * 1.1 {
                break;
            }
        }
    }
    let ov_factor = ((wf.max(hf)) / 256.0).max(1.0);
    let min_res = res * ov_factor;
    let mut min_z = first_z;
    for m in tms.matrices {
        if let Ok(z) = m.id.parse::<u8>()
            && m.cell_size >= min_res
        {
            min_z = z;
        }
    }
    (min_z.clamp(first_z, max_z), max_z)
}

/// Check whether `geo` overlaps `dst_bounds` in `dst_crs` without reading chunks.
pub fn zarr_geo_covers_bbox(
    geo: &ZarrGeo,
    dst_crs: &CrsModel,
    dst_bounds: [f64; 4],
) -> bool {
    let fw = geo.width as f64;
    let fh = geo.height as f64;
    let [min_x, min_y, max_x, max_y] = dst_bounds;
    let samples = 8usize;
    for py in 0..=samples {
        let fy = min_y + (max_y - min_y) * (py as f64 / samples as f64);
        for px in 0..=samples {
            let fx = min_x + (max_x - min_x) * (px as f64 / samples as f64);
            let (lon, lat) = dst_crs.to_lonlat_deg(fx, fy);
            if !lon.is_finite() || !lat.is_finite() {
                continue;
            }
            if let Some((col, row)) = geo.lonlat_to_pixel(lon, lat)
                && col >= -0.5
                && col <= fw + 0.5
                && row >= -0.5
                && row <= fh + 0.5
            {
                return true;
            }
        }
    }
    false
}

/// Sample footprint validity mask (`true` where output pixel lands inside `geo` and optional `poly_mask`).
pub fn sample_zarr_footprint_grid(
    geo: &ZarrGeo,
    dst_bounds: [f64; 4],
    dst_crs: &CrsModel,
    out_w: u32,
    out_h: u32,
    poly_mask: Option<&PolygonMask>,
) -> Vec<bool> {
    let n_px = (out_w as usize) * (out_h as usize);
    let mut out = vec![false; n_px];
    let ifd_w = geo.width as f64;
    let ifd_h = geo.height as f64;
    let [min_x, min_y, max_x, max_y] = dst_bounds;
    let step_x = (max_x - min_x) / (out_w.max(1) as f64);
    let step_y = (max_y - min_y) / (out_h.max(1) as f64);

    let same_3857 =
        matches!(dst_crs, CrsModel::Epsg3857) && matches!(geo.crs.model, CrsModel::Epsg3857);
    let same_geo = dst_crs.is_wgs84_degrees() && geo.crs.model.is_wgs84_degrees();

    for py in 0..out_h as usize {
        let dy = max_y - (py as f64 + 0.5) * step_y;
        let row_off = py * (out_w as usize);
        for px in 0..out_w as usize {
            let dx = min_x + (px as f64 + 0.5) * step_x;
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
            if let Some((col, row)) = geo.crs_to_pixel(sx, sy)
                && col >= 0.0
                && col < ifd_w
                && row >= 0.0
                && row < ifd_h
            {
                out[row_off + px] = true;
            }
        }
    }
    out
}

/// Return WGS84 `[west, south, east, north]` bounds for `geo`.
pub fn wgs84_bounds_for_geo(geo: &ZarrGeo, _width: u32, _height: u32) -> [f64; 4] {
    geo.wgs84_bounds()
}

/// Sample a single Zarr scalar or complex pixel at `(u, v)`.
#[inline]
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
        sample_general(src, u, v, mode)
    }
}

pub fn crs_is_separable_axis(crs: &CrsModel) -> bool {
    matches!(
        crs,
        CrsModel::Geographic
            | CrsModel::Epsg3857
            | CrsModel::WorldMercator
            | CrsModel::CylindricalEqualArea(_)
    )
}

pub fn crs_models_exact_same(
    dst_crs: &CrsModel,
    dst_epsg: Option<u16>,
    src_crs: &CrsModel,
    src_epsg: Option<u16>,
) -> bool {
    std::ptr::eq(dst_crs, src_crs)
        || (dst_epsg.is_some() && dst_epsg == src_epsg)
        || (matches!(dst_crs, CrsModel::Epsg3857) && matches!(src_crs, CrsModel::Epsg3857))
        || (dst_crs.is_wgs84_degrees() && src_crs.is_wgs84_degrees())
}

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
    pub fn sample_plane_cpu(
        &self,
        src: &BandSource<'_>,
        grid_w: usize,
        grid_h: usize,
        mode: ResampleMode,
        complex_mode: Option<cogzilla_raster::ComplexMode>,
    ) -> Vec<f32> {
        let n_px = grid_w * grid_h;
        let mut plane = vec![f32::NAN; n_px];
        match self {
            Self::Separable { u_cols, v_rows } => {
                for py in 0..grid_h {
                    let v = v_rows[py];
                    if !v.is_finite() {
                        continue;
                    }
                    let row_off = py * grid_w;
                    for px in 0..grid_w {
                        let u = u_cols[px];
                        if u.is_finite() {
                            plane[row_off + px] =
                                sample_zarr_scalar(src, u, v, 1.0, 1.0, mode, complex_mode);
                        }
                    }
                }
            }
            Self::SeparableMasked {
                u_cols,
                v_rows,
                mask_bits,
            } => {
                for py in 0..grid_h {
                    let v = v_rows[py];
                    if !v.is_finite() {
                        continue;
                    }
                    let row_off = py * grid_w;
                    for px in 0..grid_w {
                        let idx = row_off + px;
                        if (mask_bits[idx >> 5] >> (idx & 31)) & 1 == 0 {
                            continue;
                        }
                        let u = u_cols[px];
                        if u.is_finite() {
                            plane[idx] =
                                sample_zarr_scalar(src, u, v, 1.0, 1.0, mode, complex_mode);
                        }
                    }
                }
            }
            Self::Exact2D { u_map, v_map } => {
                for i in 0..n_px {
                    let u = u_map[i];
                    let v = v_map[i];
                    if u.is_finite() && v.is_finite() {
                        plane[i] = sample_zarr_scalar(src, u, v, 1.0, 1.0, mode, complex_mode);
                    }
                }
            }
        }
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
        let n_px = grid_w * grid_h;
        let mut plane = vec![f64::NAN; n_px];
        match self {
            Self::Separable { u_cols, v_rows } => {
                for py in 0..grid_h {
                    let v = v_rows[py];
                    if !v.is_finite() {
                        continue;
                    }
                    let row_off = py * grid_w;
                    for px in 0..grid_w {
                        let u = u_cols[px];
                        if u.is_finite() {
                            plane[row_off + px] =
                                sample_f64_general(src, u as f64, v as f64, mode);
                        }
                    }
                }
            }
            Self::SeparableMasked {
                u_cols,
                v_rows,
                mask_bits,
            } => {
                for py in 0..grid_h {
                    let v = v_rows[py];
                    if !v.is_finite() {
                        continue;
                    }
                    let row_off = py * grid_w;
                    for px in 0..grid_w {
                        let idx = row_off + px;
                        if (mask_bits[idx >> 5] >> (idx & 31)) & 1 == 0 {
                            continue;
                        }
                        let u = u_cols[px];
                        if u.is_finite() {
                            plane[idx] = sample_f64_general(src, u as f64, v as f64, mode);
                        }
                    }
                }
            }
            Self::Exact2D { u_map, v_map } => {
                for i in 0..n_px {
                    let u = u_map[i];
                    let v = v_map[i];
                    if u.is_finite() && v.is_finite() {
                        plane[i] = sample_f64_general(src, u as f64, v as f64, mode);
                    }
                }
            }
        }
        plane
    }
}

pub struct BuiltZarrRectCoords {
    pub coords: ZarrRectCoords,
    pub grid_w: usize,
    pub grid_h: usize,
    pub wx0: u32,
    pub wy0: u32,
    pub wx1: u32,
    pub wy1: u32,
    pub lon_wrap_shift: bool,
}

pub fn pack_polygon_center_mask_bits(
    pm: &PolygonMask,
    dst_crs: &CrsModel,
    dst_bounds: [f64; 4],
    out_w: usize,
    out_h: usize,
) -> (Vec<u32>, usize) {
    let n_px = out_w * out_h;
    let [min_x, min_y, max_x, max_y] = dst_bounds;
    let step_x = (max_x - min_x) / (out_w.max(1) as f64);
    let step_y = (max_y - min_y) / (out_h.max(1) as f64);
    let mut words = vec![0u32; n_px.div_ceil(32)];
    let mut covered = 0usize;
    for py in 0..out_h {
        let dy = max_y - (py as f64 + 0.5) * step_y;
        let row_off = py * out_w;
        for px in 0..out_w {
            let dx = min_x + (px as f64 + 0.5) * step_x;
            let (lon, lat) = dst_crs.to_lonlat_deg(dx, dy);
            if lon.is_finite() && lat.is_finite() && pm.contains(lon, lat) {
                let idx = row_off + px;
                words[idx >> 5] |= 1u32 << (idx & 31);
                covered += 1;
            }
        }
    }
    (words, covered)
}

#[allow(clippy::too_many_arguments)]
pub fn build_zarr_rect_coords(
    dst_crs: &CrsModel,
    _dst_epsg: Option<u16>,
    dst_bounds: [f64; 4],
    geo: &ZarrGeo,
    _ifd_w: u32,
    _ifd_h: u32,
    out_w: u32,
    out_h: u32,
    halo: usize,
    poly_mask: Option<&PolygonMask>,
    _mask_mode_all_touched: bool,
) -> Result<Option<BuiltZarrRectCoords>, cogzilla_zarr::ZarrError> {
    let Some(plan) = plan_zarr_rect_uv(
        geo,
        dst_crs,
        dst_bounds,
        out_w,
        out_h,
        halo,
        poly_mask,
        false,
        2,
    ) else {
        return Ok(None);
    };
    let grid_w = (out_w as usize) + 2 * halo;
    let grid_h = (out_h as usize) + 2 * halo;
    let lon_wrap_shift = geo.lon_0_360;
    let (coords, wx0, wy0, wx1, wy1) = match plan {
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
    Ok(Some(BuiltZarrRectCoords {
        coords,
        grid_w,
        grid_h,
        wx0,
        wy0,
        wx1,
        wy1,
        lon_wrap_shift,
    }))
}

pub fn build_general_tile_plan<const N: usize>(
    dst_crs: &CrsModel,
    dst_epsg: u16,
    dst_bounds: [f64; 4],
    geo: &ZarrGeo,
    ifd_w: u32,
    ifd_h: u32,
) -> Option<CoordPlan<N>> {
    let built = build_zarr_rect_coords(
        dst_crs,
        Some(dst_epsg),
        dst_bounds,
        geo,
        ifd_w,
        ifd_h,
        N as u32,
        N as u32,
        0,
        None,
        false,
    )
    .ok()??;
    match built.coords {
        ZarrRectCoords::Separable { u_cols, v_rows } => {
            let mut min_u = f32::INFINITY;
            let mut max_u = f32::NEG_INFINITY;
            let mut min_v = f32::INFINITY;
            let mut max_v = f32::NEG_INFINITY;
            let fw = ifd_w as f32;
            let fh = ifd_h as f32;
            for &uu in &u_cols {
                if uu.is_finite() && uu >= -1.0 && uu <= fw {
                    min_u = min_u.min(uu);
                    max_u = max_u.max(uu);
                }
            }
            for &vv in &v_rows {
                if vv.is_finite() && vv >= -1.0 && vv <= fh {
                    min_v = min_v.min(vv);
                    max_v = max_v.max(vv);
                }
            }
            let u: Box<[f32; N]> = u_cols.into_boxed_slice().try_into().ok()?;
            let v: Box<[f32; N]> = v_rows.into_boxed_slice().try_into().ok()?;
            let src_min_col = (min_u.floor() as i32).max(0);
            let src_max_col = (max_u.floor() as i32)
                .saturating_add(1)
                .min(ifd_w as i32 - 1);
            let src_min_row = (min_v.floor() as i32).max(0);
            let src_max_row = (max_v.floor() as i32)
                .saturating_add(1)
                .min(ifd_h as i32 - 1);
            if src_min_col > src_max_col || src_min_row > src_max_row {
                return None;
            }
            Some(CoordPlan::Separable1D {
                u,
                v,
                src_min_col,
                src_max_col,
                src_min_row,
                src_max_row,
                all_in_bounds: false,
            })
        }
        ZarrRectCoords::Exact2D { u_map, v_map } => {
            let mut min_u = f32::INFINITY;
            let mut max_u = f32::NEG_INFINITY;
            let mut min_v = f32::INFINITY;
            let mut max_v = f32::NEG_INFINITY;
            let fw = ifd_w as f32;
            let fh = ifd_h as f32;
            for (&uu, &vv) in u_map.iter().zip(v_map.iter()) {
                if uu.is_finite()
                    && vv.is_finite()
                    && uu >= -1.0
                    && uu <= fw
                    && vv >= -1.0
                    && vv <= fh
                {
                    min_u = min_u.min(uu);
                    max_u = max_u.max(uu);
                    min_v = min_v.min(vv);
                    max_v = max_v.max(vv);
                }
            }
            let src_min_col = (min_u.floor() as i32).max(0);
            let src_max_col = (max_u.floor() as i32)
                .saturating_add(1)
                .min(ifd_w as i32 - 1);
            let src_min_row = (min_v.floor() as i32).max(0);
            let src_max_row = (max_v.floor() as i32)
                .saturating_add(1)
                .min(ifd_h as i32 - 1);
            if src_min_col > src_max_col || src_min_row > src_max_row {
                return None;
            }
            Some(CoordPlan::Exact2D {
                u: u_map.into_boxed_slice(),
                v: v_map.into_boxed_slice(),
                src_min_col,
                src_max_col,
                src_min_row,
                src_max_row,
                all_in_bounds: false,
            })
        }
        ZarrRectCoords::SeparableMasked { .. } => None,
    }
}

/// Compute the ground-resolution downsampling ratio (`tile_res_in_src_units / base_res`)
/// for multiscale Zarr overview selection.
pub fn multiscale_downsample_factor(
    dst_crs: &CrsModel,
    tile_bounds: [f64; 4],
    tile_size: u32,
    base_crs: &CrsModel,
    base_res: f64,
) -> f64 {
    if !base_res.is_finite() || base_res <= 0.0 {
        return 1.0;
    }
    let denom = tile_size.max(1) as f64;
    let step_x = (tile_bounds[2] - tile_bounds[0]).abs() / denom;
    let step_y = (tile_bounds[3] - tile_bounds[1]).abs() / denom;
    let same_crs = (matches!(dst_crs, CrsModel::Epsg3857)
        && matches!(base_crs, CrsModel::Epsg3857))
        || (dst_crs.is_wgs84_degrees() && base_crs.is_wgs84_degrees());
    if same_crs {
        return step_x.min(step_y) / base_res;
    }
    let cx = 0.5 * (tile_bounds[0] + tile_bounds[2]);
    let cy = 0.5 * (tile_bounds[1] + tile_bounds[3]);
    let project = |dx: f64, dy: f64| -> Option<(f64, f64)> {
        let (lon, lat) = dst_crs.to_lonlat_deg(dx, dy);
        if !lon.is_finite() || !lat.is_finite() {
            return None;
        }
        let (sx, sy) = base_crs.from_lonlat_deg(lon, lat);
        (sx.is_finite() && sy.is_finite()).then_some((sx, sy))
    };
    if let (Some((x0, y0)), Some((x1, y1)), Some((x2, y2))) = (
        project(cx, cy),
        project(cx + step_x, cy),
        project(cx, cy + step_y),
    ) {
        let is_geo = base_crs.is_geographic();
        let wrap_dx = |d: f64| {
            if is_geo && d.abs() > 180.0 {
                d - 360.0 * d.signum()
            } else {
                d
            }
        };
        let rx = wrap_dx(x1 - x0).hypot(y1 - y0);
        let ry = wrap_dx(x2 - x0).hypot(y2 - y0);
        let tile_res_src = rx.min(ry);
        if tile_res_src.is_finite() && tile_res_src > 0.0 {
            return tile_res_src / base_res;
        }
    }
    1.0
}
