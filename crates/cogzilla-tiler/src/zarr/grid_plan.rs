//! Zarr tile coordinate plans, zoom-range estimation, footprint sampling, and multiscale helpers.

use crate::PolygonMask;
use crate::geo::{
    chord_crosses_seam, contact_rect, contact_tolerance_px, lonlat_strictly_inside,
    outline_enters_rect,
};
use cogzilla_proj::{CoordPlan, CrsModel, GRID_DIM, GridPlan, TileCoord};
use cogzilla_tms::TmsDef;
use cogzilla_zarr::{ZarrGeo, ZarrGrid};

use super::grid::{
    compact_center, fill_adaptive_uv_grid, is_separable_crs_pair, map_separable_x_val,
    map_separable_y_val, straddles_src_branch_cut,
};

/// Build an exact `CoordPlan<N>` from TMS bounds `[minx, miny, maxx, maxy]` in `dst_crs` into
/// the Zarr array's pixel grid (`geo`).
pub fn build_zarr_tile_plan<const N: usize>(
    tms_id: &str,
    tile: TileCoord,
    dst_crs: &CrsModel,
    dst_bounds: [f64; 4],
    geo: &ZarrGeo,
) -> Option<CoordPlan<N>> {
    if geo.x_topology().unique_samples().is_some() && is_separable_crs_pair(dst_crs, &geo.crs.model)
    {
        return build_rectilinear_separable_plan::<N>(dst_crs, dst_bounds, geo);
    }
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
    // Small curvilinear tiles are cheaper to sample densely than to project 289 knots.
    if N < GRID_DIM - 1 || straddles_src_branch_cut(&geo.crs.model, dst_crs, dst_bounds) {
        return None;
    }
    let ifd_w = geo.width;
    let ifd_h = geo.height;
    let [min_x, min_y, max_x, max_y] = dst_bounds;
    let step_x = (max_x - min_x) / (N as f64);
    let step_y = (max_y - min_y) / (N as f64);
    let proj = super::grid::ZarrDstProjector::new(geo, dst_crs);

    let eval_px = |px_f: f64, py_f: f64| -> (f32, f32) {
        let dx = min_x + (px_f + 0.5) * step_x;
        let dy = max_y - (py_f + 0.5) * step_y;
        proj.project_to_uv(dx, dy)
    };

    let grid = GridPlan::<N>::try_build(ifd_w, ifd_h, eval_px)?;
    let (grid_u, grid_v) = grid.knots();
    // Additional curvilinear accuracy probes on a 4×4 subset of cell centres.
    let cell_px = N as f64 / (GRID_DIM - 1) as f64;
    let fw = f64::from(ifd_w);
    let fh = f64::from(ifd_h);
    for gy in (0..GRID_DIM - 1).step_by(4) {
        for gx in (0..GRID_DIM - 1).step_by(4) {
            let i00 = gy * GRID_DIM + gx;
            let i10 = i00 + 1;
            let i01 = i00 + GRID_DIM;
            let span_u = (grid_u[i10] - grid_u[i00])
                .abs()
                .max((grid_u[i01] - grid_u[i00]).abs());
            let span_v = (grid_v[i01] - grid_v[i00])
                .abs()
                .max((grid_v[i10] - grid_v[i00]).abs());
            if span_u > 0.25 * fw.max(4.0) || span_v > 0.25 * fh.max(4.0) {
                return None;
            }
            let (est_u, est_v) =
                cogzilla_raster::grid::eval_grid_cell(grid_u, grid_v, gx, gy, 0.5, 0.5);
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

    Some(CoordPlan::Grid2D(grid))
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
        let uu = compact_center(col);
        u[px] = uu;
        min_u = min_u.min(uu);
        max_u = max_u.max(uu);
    }
    for py in 0..N {
        let dy = max_y - (py as f64 + 0.5) * step_y;
        let row = map_separable_y_val(geo, dst_crs, mid_x, dy)?;
        let vv = compact_center(row);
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

    let (src_min_col, src_max_col, src_min_row, src_max_row) =
        cogzilla_proj::checked_src_bounds(min_u, max_u, min_v, max_v, ifd_w, ifd_h)?;

    let all_in_bounds =
        cogzilla_proj::src_window_all_in_bounds(min_u, max_u, min_v, max_v, ifd_w, ifd_h);

    Some(CoordPlan::Separable1D {
        origin: Default::default(),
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
    let (src_min_col, src_max_col, src_min_row, src_max_row) =
        cogzilla_proj::checked_src_bounds(min_u, max_u, min_v, max_v, ifd_w, ifd_h)?;
    Some(CoordPlan::Exact2D {
        origin: Default::default(),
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
            tms.zoom_range_for_cog(&geo.crs.model, aff, geo.width, geo.height)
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
        let (lon, lat) = geo.crs.model.to_lonlat_deg_raw(sx, sy);
        if !lon.is_finite() || !lat.is_finite() {
            return None;
        }
        let clat = if matches!(dst_crs, CrsModel::WEB_MERCATOR) {
            lat.clamp(
                -cogzilla_proj::WEB_MERCATOR_MAX_LAT,
                cogzilla_proj::WEB_MERCATOR_MAX_LAT,
            )
        } else {
            lat
        };
        let (dx, dy) = dst_crs.from_lonlat_deg_raw(lon, clat);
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

    let min_lat = if matches!(dst_crs, CrsModel::WEB_MERCATOR) {
        wgs[1].clamp(
            -cogzilla_proj::WEB_MERCATOR_MAX_LAT,
            cogzilla_proj::WEB_MERCATOR_MAX_LAT,
        )
    } else {
        wgs[1]
    };
    let max_lat = if matches!(dst_crs, CrsModel::WEB_MERCATOR) {
        wgs[3].clamp(
            -cogzilla_proj::WEB_MERCATOR_MAX_LAT,
            cogzilla_proj::WEB_MERCATOR_MAX_LAT,
        )
    } else {
        wgs[3]
    };
    let span_res = if matches!(dst_crs, CrsModel::WEB_MERCATOR) {
        let (ax, ay) = CrsModel::WEB_MERCATOR.from_lonlat_deg_raw(wgs[0], min_lat);
        let (bx, by) = CrsModel::WEB_MERCATOR.from_lonlat_deg_raw(wgs[2], max_lat);
        let diag = (bx - ax).hypot(by - ay);
        if diag.is_finite() && diag > 0.0 {
            Some(diag / wf.hypot(hf))
        } else {
            None
        }
    } else {
        let (ax, ay) = dst_crs.from_lonlat_deg_raw(wgs[0], min_lat);
        let (bx, by) = dst_crs.from_lonlat_deg_raw(wgs[2], max_lat);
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
pub fn zarr_geo_covers_bbox(geo: &ZarrGeo, dst_crs: &CrsModel, dst_bounds: [f64; 4]) -> bool {
    let fw = geo.width as f64;
    let fh = geo.height as f64;
    let [min_x, min_y, max_x, max_y] = dst_bounds;
    if let ZarrGrid::Rectilinear1D(grid) = &geo.grid
        && (*dst_crs == geo.crs.model
            || (dst_crs.is_wgs84_degrees() && geo.crs.model.is_wgs84_degrees()))
    {
        // Positive-area overlap: touching the outer cell edge is outside (#3189).
        let overlaps = |a: f64, b: f64, lo: f64, hi: f64, cells: f64| {
            let cell = (hi - lo) / cells;
            b.min(hi) - a.max(lo) > contact_tolerance_px((b - a) / cell) * cell
        };
        let (x0, x1) = (grid.x.min_val, grid.x.max_val);
        let mut x_overlap = overlaps(min_x, max_x, x0, x1, fw);
        let domain = geo.lon_domain();
        if domain.wrap_below().is_some()
            || domain.wrap_above().is_some()
            || domain.global_extent().is_some()
        {
            let shift = ((min_x - x1) / 360.0).ceil() * 360.0;
            // The first turn reaching `min_x` may only touch it, so try the next one too.
            x_overlap = [shift, shift + 360.0]
                .iter()
                .any(|s| overlaps(min_x, max_x, x0 + s, x1 + s, fw));
        }
        return x_overlap && overlaps(min_y, max_y, grid.y.min_val, grid.y.max_val, fh);
    }
    let project = |x: f64, y: f64| -> [f64; 2] {
        let (lon, lat) = dst_crs.to_lonlat_deg_raw(x, y);
        geo.lonlat_to_pixel(lon, lat)
            .map_or([f64::NAN; 2], <[f64; 2]>::from)
    };
    let corners = [
        (min_x, min_y),
        (max_x, min_y),
        (min_x, max_y),
        (max_x, max_y),
    ]
    .map(|(x, y)| project(x, y));
    let rect = contact_rect([0.0, 0.0], [fw, fh], &corners);
    let samples = 8usize;
    for py in 0..=samples {
        let fy = min_y + (max_y - min_y) * (py as f64 / samples as f64);
        for px in 0..=samples {
            let fx = min_x + (max_x - min_x) * (px as f64 / samples as f64);
            let [col, row] = project(fx, fy);
            if col >= rect[0] && col <= rect[2] && row >= rect[1] && row <= rect[3] {
                return true;
            }
        }
    }
    // A dataset smaller than the lattice spacing: look for its corners, edge midpoints and center
    // inside the box.
    let anchored = [0.0, 0.5, 1.0].into_iter().any(|fx| {
        [0.0, 0.5, 1.0].into_iter().any(|fy| {
            let (sx, sy) = geo.pixel_to_crs(fx * fw, fy * fh);
            let (lon, lat) = geo.crs.model.to_lonlat_deg_raw(sx, sy);
            lonlat_strictly_inside(dst_crs, dst_bounds, lon, lat)
        })
    });
    // A narrow dataset can cross the box between all of those points.
    let is_seam = |p: [f64; 2], q: [f64; 2]| {
        let pt = |[col, row]: [f64; 2]| geo.pixel_to_crs(col, row);
        chord_crosses_seam(&geo.crs.model, pt(p), pt(q))
    };
    let curved = *dst_crs != geo.crs.model;
    let curvature_pad = |p: [f64; 2], q: [f64; 2], ratio: f64| {
        let pad = ratio * (q[0] - p[0]).hypot(q[1] - p[1]);
        curved.then_some([pad, pad])
    };
    anchored || outline_enters_rect(&project, dst_bounds, rect, &is_seam, &curvature_pad)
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
    #[cfg(not(feature = "zonal"))]
    let _ = poly_mask;
    #[cfg(feature = "zonal")]
    let touched = poly_mask.map(|mask| {
        mask.rasterize_all_touched_in_crs(out_w as usize, out_h as usize, dst_bounds, dst_crs)
    });
    let n_px = (out_w as usize) * (out_h as usize);
    let mut out = vec![false; n_px];
    let ifd_w = geo.width as f64;
    let ifd_h = geo.height as f64;
    let [min_x, min_y, max_x, max_y] = dst_bounds;
    let step_x = (max_x - min_x) / (out_w.max(1) as f64);
    let step_y = (max_y - min_y) / (out_h.max(1) as f64);

    let proj = super::grid::ZarrDstProjector::new(geo, dst_crs);

    let mut cursor = cogzilla_zarr::CurvilinearCursor::new();
    for py in 0..out_h as usize {
        let dy = max_y - (py as f64 + 0.5) * step_y;
        let row_off = py * (out_w as usize);
        for px in 0..out_w as usize {
            let dx = min_x + (px as f64 + 0.5) * step_x;
            #[cfg(feature = "zonal")]
            if touched.as_ref().is_some_and(|cells| !cells[row_off + px]) {
                continue;
            }
            let Some((sx, sy)) = proj.project_to_src(dx, dy) else {
                continue;
            };
            if let Some((col, row)) = geo.crs_to_pixel_with_cursor(sx, sy, &mut cursor)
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
    let same_crs = (*dst_crs == CrsModel::WEB_MERCATOR && *base_crs == CrsModel::WEB_MERCATOR)
        || (dst_crs.is_wgs84_degrees() && base_crs.is_wgs84_degrees());
    if same_crs {
        return step_x.min(step_y) / base_res;
    }
    let cx = 0.5 * (tile_bounds[0] + tile_bounds[2]);
    let cy = 0.5 * (tile_bounds[1] + tile_bounds[3]);
    let project = |dx: f64, dy: f64| -> Option<(f64, f64)> {
        let (lon, lat) = dst_crs.to_lonlat_deg_raw(dx, dy);
        if !lon.is_finite() || !lat.is_finite() {
            return None;
        }
        let (sx, sy) = base_crs.from_lonlat_deg_raw(lon, lat);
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

#[cfg(test)]
mod tests;
