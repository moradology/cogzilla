//! Shared coordinate-planning, chunk-window bounds, and zoom-range helpers for Zarr grids (#783).
//!
//! Centralizes `ZarrGeo` pixel mapping across `/zarr/*` tiles, bbox/preview/contours/feature
//! renders, and `/stac/*` format-polymorphic Zarr assets so every consumer handles `Regular`,
//! `Rectilinear1D`, and `Curvilinear2D` grids identically.

use cogzilla_kernel::{BandSource, ResampleMode, sample_general};
use cogzilla_proj::{CoordPlan, CrsModel, TileCoord};
use cogzilla_zarr::{ZarrGeo, ZarrGrid};

use crate::stats::PolygonMask;
use crate::tms::TmsDef;

fn unshifted_crs(mut crs: &CrsModel) -> &CrsModel {
    while let CrsModel::DatumShifted { inner, .. } = crs {
        crs = inner;
    }
    crs
}

/// Precomputed `(u, v)` source-pixel coordinate plan for a rectangular output grid
/// `(out_w × out_h)` plus `halo` border pixels, along with the covering source window `[wx0..wx1, wy0..wy1]`.
pub(crate) enum ZarrRectPlan {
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
    pub(crate) fn window_bounds(&self) -> (u32, u32, u32, u32) {
        match *self {
            Self::Separable { wx0, wy0, wx1, wy1, .. }
            | Self::Dense { wx0, wy0, wx1, wy1, .. } => (wx0, wy0, wx1, wy1),
        }
    }

    pub(crate) fn sample_plane(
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
pub(crate) fn is_separable_crs_pair(dst_crs: &CrsModel, src_crs: &CrsModel) -> bool {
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
    })
}

/// Plan `(u, v)` source pixel coordinates and covering chunk window `[wx0..wx1, wy0..wy1]`
/// for any rectangular output grid `(out_w × out_h)` with `halo` border pixels.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_zarr_rect_uv(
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

/// Build an exact `CoordPlan<N>` from TMS bounds `[minx, miny, maxx, maxy]` in `dst_crs` into
/// the Zarr array's pixel grid (`geo`).
pub(crate) fn build_zarr_tile_plan<const N: usize>(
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
    }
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
    let [min_x, min_y, max_x, max_y] = dst_bounds;
    let step_x = (max_x - min_x) / (N as f64);
    let step_y = (max_y - min_y) / (N as f64);

    let mut u = vec![f32::NAN; N * N].into_boxed_slice();
    let mut v = vec![f32::NAN; N * N].into_boxed_slice();
    let mut min_u = f32::INFINITY;
    let mut max_u = f32::NEG_INFINITY;
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    let mut any_in = false;
    let fw = ifd_w as f32;
    let fh = ifd_h as f32;

    let same_3857 =
        matches!(dst_crs, CrsModel::Epsg3857) && matches!(geo.crs.model, CrsModel::Epsg3857);
    let same_geo = dst_crs.is_wgs84_degrees() && geo.crs.model.is_wgs84_degrees();

    for py in 0..N {
        let dy = max_y - (py as f64 + 0.5) * step_y;
        let row_off = py * N;
        for px in 0..N {
            let dx = min_x + (px as f64 + 0.5) * step_x;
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
                u[row_off + px] = uu;
                v[row_off + px] = vv;
                if uu >= -1.0 && uu <= fw && vv >= -1.0 && vv <= fh {
                    any_in = true;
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
        u,
        v,
        src_min_col,
        src_max_col,
        src_min_row,
        src_max_row,
        all_in_bounds: false,
    })
}

/// Compute `(minzoom, maxzoom)` for a `ZarrGeo` in `tms`.
pub(crate) fn zoom_range_for_zarr_geo(tms: &TmsDef, geo: &ZarrGeo) -> (u8, u8) {
    match &geo.grid {
        ZarrGrid::Regular(aff) => {
            tms.zoom_range_for_cog(&geo.crs.model, aff, geo.width, geo.height, 1.0)
        }
        ZarrGrid::Rectilinear1D(_) => zoom_range_for_non_regular_zarr(tms, geo),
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
pub(crate) fn zarr_geo_covers_bbox(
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
pub(crate) fn sample_zarr_footprint_grid(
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
