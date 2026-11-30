//! Zarr tile coordinate plans, zoom-range estimation, footprint sampling, and multiscale helpers.

use cogzilla_proj::{CoordPlan, CrsModel, GRID_DIM, TileCoord};
use cogzilla_tms::TmsDef;
use cogzilla_zarr::{ZarrGeo, ZarrGrid};
use cogzilla_zonal::PolygonMask;

use super::grid::{
    ZarrRectCoords, build_zarr_rect_coords, fill_adaptive_uv_grid, is_separable_crs_pair,
    map_separable_x_val, map_separable_y_val, straddles_src_branch_cut,
};

fn clamp_uv_src_bounds(
    min_u: f32,
    max_u: f32,
    min_v: f32,
    max_v: f32,
    ifd_w: u32,
    ifd_h: u32,
) -> Option<(i32, i32, i32, i32, bool)> {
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
    let all_in_bounds = min_u >= 0.0
        && min_v >= 0.0
        && (max_u.floor() as i32).saturating_add(1) < ifd_w as i32
        && (max_v.floor() as i32).saturating_add(1) < ifd_h as i32;
    Some((src_min_col, src_max_col, src_min_row, src_max_row, all_in_bounds))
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
    let (fw, fh) = (ifd_w as f32, ifd_h as f32);
    let (mut min_u, mut max_u, mut min_v, mut max_v) =
        (f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::NEG_INFINITY);
    match built.coords {
        ZarrRectCoords::Separable { u_cols, v_rows } => {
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
            let (src_min_col, src_max_col, src_min_row, src_max_row, _) =
                clamp_uv_src_bounds(min_u, max_u, min_v, max_v, ifd_w, ifd_h)?;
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
            for (&uu, &vv) in u_map.iter().zip(v_map.iter()) {
                if uu.is_finite() && vv.is_finite() && uu >= -1.0 && uu <= fw && vv >= -1.0 && vv <= fh {
                    min_u = min_u.min(uu);
                    max_u = max_u.max(uu);
                    min_v = min_v.min(vv);
                    max_v = max_v.max(vv);
                }
            }
            let (src_min_col, src_max_col, src_min_row, src_max_row, _) =
                clamp_uv_src_bounds(min_u, max_u, min_v, max_v, ifd_w, ifd_h)?;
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
