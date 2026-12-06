//! Forward cell-footprint exact polygon coverage for 2-D curvilinear Zarr grids (#1879).
//!
//! Unlike regular and rectilinear grids, [`CurvilinearGrid2D::crs_to_pixel`] is only defined inside
//! the swath's Newton inversion domain. Projecting polygon rings into pixel space drops vertices
//! outside the swath, causing enclosing polygons to return empty statistics and partially
//! overlapping polygons to form false chords across the swath.
//!
//! This module evaluates polygon coverage in a common frame for all parts:
//! 1. Prepare each polygon's exterior and hole rings in native CRS (continuous longitude frame for
//!    geographic grids; densified + projected for non-WGS84/projected grids). If any ring crosses
//!    the projection domain, use WGS84 rings and inverse-projected cell corners for the whole mask.
//! 2. Prune candidate pixels per polygon via [`CurvilinearGrid2D::covering_pixel_bounds_for_crs_bbox`].
//! 3. For each candidate cell `(col, row)`, intersect its footprint in the chosen frame
//!    ([`CurvilinearGrid2D::cell_corners`]) with the union of all polygon parts `(ext \ holes)`
//!    using Sutherland-Hodgman clipping against convex cell pieces plus exact x-slab trapezoidal
//!    integration when holes or multiple overlapping parts touch the same cell.

use cogzilla_proj::unwrap_lon_near;
use cogzilla_raster::{
    WorkingMemoryBudget, WorkingMemoryLease, WorkingMemorySite, checked_working_bytes,
};
use cogzilla_zarr::{ArrangedDims, ArrayMeta, CurvilinearGrid2D, ZarrError, ZarrGeo};
use cogzilla_zonal::{
    COV_EPS, PolygonMask, PreparedZonalGeom, finite_points_bounds, lonlat_to_dataset_crs,
    rasterize_lines_and_points_into, ring_signed_area, visit_densified_lonlat,
};

use crate::work::resize_lease_checked;
use crate::zarr::zonal::{
    PreparedZarrZone, build_zarr_pixel_area_model, outside_result, project_lines_and_points,
    rasterize_zarr_line_lengths_m,
};

struct PreparedPolygon {
    /// Exterior ring (`rings[0]`) followed by any hole rings (`rings[1..]`), each stored without a
    /// duplicate closing vertex in the chosen clipping frame.
    rings: Vec<Vec<(f64, f64)>>,
    /// Bounding box `[min_x, min_y, max_x, max_y]` of the exterior ring in the polygon's frame.
    bounds: [f64; 4],
    /// Conservative half-open pixel window `[x0, y0, x1, y1]` from the curvilinear BVH (or full
    /// swath window when falling back to WGS84 for horizon-clipped projections).
    candidate_window: [u32; 4],
}

impl PreparedPolygon {
    fn includes_cell(&self, col: u32, row: u32) -> bool {
        let [x0, y0, x1, y1] = self.candidate_window;
        col >= x0 && col < x1 && row >= y0 && row < y1
    }
}

/// Prepare a [`PreparedZarrZone`] for a `ZarrGrid::Curvilinear2D` dataset when the mask contains
/// polygons (including mixed polygon + line/point geometries).
///
/// Coverage is the polygon union's fraction of the straight-sided cell in the chosen frame.
/// `total_area_px` sums polygon-only coverage across the swath.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_curvilinear_into_lease(
    var_meta: &ArrayMeta,
    dims: &ArrangedDims,
    geo: &ZarrGeo,
    curv: &CurvilinearGrid2D,
    mask: &PolygonMask,
    empty_if_outside: bool,
    working_mem: Option<&std::sync::Arc<WorkingMemoryBudget>>,
    work_lease: &mut WorkingMemoryLease,
    base_retained_bytes: u64,
) -> Result<Option<PreparedZarrZone>, ZarrError> {
    let ifd_w = var_meta.shape[dims.x_axis] as usize;
    let ifd_h = var_meta.shape[dims.y_axis] as usize;
    if ifd_w == 0 || ifd_h == 0 {
        return outside_result(empty_if_outside);
    }

    // Reserve an upper bound for densified polygon rings & lines before allocating them.
    let est_geom_bytes = estimate_mask_geometry_bytes(mask, geo.crs.model.is_wgs84_degrees());
    if let Some(budget) = working_mem {
        resize_lease_checked(
            budget,
            work_lease,
            WorkingMemorySite::NativeZonal,
            est_geom_bytes.and_then(|b| base_retained_bytes.checked_add(b)),
        )?;
    }

    let (polygons, fallback) = prepare_polygons(geo, curv, mask, ifd_w, ifd_h);

    let mut min_c = usize::MAX;
    let mut min_r = usize::MAX;
    let mut max_c = 0usize;
    let mut max_r = 0usize;

    for poly in &polygons {
        min_c = min_c.min(poly.candidate_window[0] as usize);
        min_r = min_r.min(poly.candidate_window[1] as usize);
        max_c = max_c.max(poly.candidate_window[2] as usize);
        max_r = max_r.max(poly.candidate_window[3] as usize);
    }

    let include_px = |c: f64, r: f64| {
        if c.is_finite()
            && r.is_finite()
            && c >= 0.0
            && r >= 0.0
            && c < ifd_w as f64
            && r < ifd_h as f64
        {
            let ci = (c.floor() as usize).min(ifd_w.saturating_sub(1));
            let ri = (r.floor() as usize).min(ifd_h.saturating_sub(1));
            min_c = min_c.min(ci);
            min_r = min_r.min(ri);
            max_c = max_c.max((ci + 1).min(ifd_w));
            max_r = max_r.max((ri + 1).min(ifd_h));
        }
    };

    let (px_lines, px_points) = project_lines_and_points(mask, geo, include_px);

    if min_c >= max_c || min_r >= max_r {
        work_lease.shrink_to(base_retained_bytes);
        return outside_result(empty_if_outside);
    }

    let c0 = min_c;
    let r0 = min_r;
    let win_w = max_c - c0;
    let win_h = max_r - r0;

    let slab_budget = if let Some(budget) = working_mem {
        let base = checked_working_bytes(&[win_w, win_h, 16])
            .and_then(|b| b.checked_add(est_geom_bytes?))
            .and_then(|b| {
                b.checked_add(clip_scratch_bytes(
                    &polygons,
                    fallback || curv.is_geographic,
                )?)
            })
            .and_then(|b| b.checked_add(base_retained_bytes))
            .ok_or_else(|| budget.reject_too_large_at(WorkingMemorySite::NativeZonal, u64::MAX))?;
        resize_lease_checked(
            budget,
            work_lease,
            WorkingMemorySite::NativeZonal,
            Some(base),
        )?;
        Some(SlabBudget {
            budget,
            lease: work_lease,
            base,
            max_vertices: 0,
        })
    } else {
        None
    };

    let mut cov = vec![0.0_f64; win_w * win_h];
    let poly_cov_sum = burn_curvilinear_polygons(
        geo,
        curv,
        &polygons,
        fallback,
        c0,
        r0,
        win_w,
        win_h,
        &mut cov,
        slab_budget,
    )?;
    let has_effective_polygons = poly_cov_sum > COV_EPS;

    if !px_lines.is_empty() || !px_points.is_empty() {
        rasterize_lines_and_points_into(
            &px_lines,
            &px_points,
            has_effective_polygons,
            c0,
            r0,
            win_w,
            win_h,
            &mut cov,
        );
    }

    // Find tight bounding box of cells with positive coverage; if none, feature is outside.
    let mut act_c0 = win_w;
    let mut act_r0 = win_h;
    let mut act_c1 = 0usize;
    let mut act_r1 = 0usize;
    for dy in 0..win_h {
        let row_off = dy * win_w;
        for dx in 0..win_w {
            if cov[row_off + dx] > COV_EPS {
                act_c0 = act_c0.min(dx);
                act_r0 = act_r0.min(dy);
                act_c1 = act_c1.max(dx + 1);
                act_r1 = act_r1.max(dy + 1);
            }
        }
    }

    if act_c0 >= act_c1 || act_r0 >= act_r1 {
        work_lease.shrink_to(base_retained_bytes);
        return outside_result(empty_if_outside);
    }

    let (final_c0, final_r0, final_w, final_h, final_cov) =
        if act_c0 == 0 && act_r0 == 0 && act_c1 == win_w && act_r1 == win_h {
            (c0, r0, win_w, win_h, cov)
        } else {
            let tw = act_c1 - act_c0;
            let th = act_r1 - act_r0;
            let mut trimmed = Vec::with_capacity(tw * th);
            for dy in act_r0..act_r1 {
                let start = dy * win_w + act_c0;
                trimmed.extend_from_slice(&cov[start..start + tw]);
            }
            drop(cov);
            (c0 + act_c0, r0 + act_r0, tw, th, trimmed)
        };

    let geom = if has_effective_polygons {
        let area_model = build_zarr_pixel_area_model(geo, final_c0, final_r0, final_w, final_h);
        PreparedZonalGeom::Polygon {
            area_model,
            total_area_px: Some(poly_cov_sum),
        }
    } else if !px_lines.is_empty() {
        let line_len_m =
            rasterize_zarr_line_lengths_m(&px_lines, geo, final_c0, final_r0, final_w, final_h)?;
        PreparedZonalGeom::Line { line_len_m }
    } else {
        PreparedZonalGeom::Point
    };

    let zone = PreparedZarrZone {
        c0: final_c0,
        r0: final_r0,
        win_w: final_w,
        win_h: final_h,
        cov: final_cov,
        geom,
    };
    work_lease.shrink_to(base_retained_bytes.saturating_add(zone.retained_bytes()));
    Ok(Some(zone))
}

/// Estimate peak heap bytes needed to materialize densified polygon rings and lines for `mask`.
fn estimate_mask_geometry_bytes(mask: &PolygonMask, is_wgs84_geo: bool) -> Option<u64> {
    let mut bytes = checked_working_bytes(&[mask.polygons.len(), size_of::<PreparedPolygon>()])?;
    for poly in &mask.polygons {
        bytes = bytes.checked_add(checked_working_bytes(&[
            poly.len(),
            size_of::<Vec<(f64, f64)>>(),
        ])?)?;
        for ring in poly {
            // At most 64 samples per edge, plus the old buffer (32) during growth.
            bytes = bytes.checked_add(checked_working_bytes(&[
                ring.len(),
                if is_wgs84_geo { 1 } else { 96 },
                16,
            ])?)?;
        }
    }
    // Curvilinear grids have no native x span, so each line has a single projected copy.
    for line in &mask.lines {
        bytes = bytes.checked_add(checked_working_bytes(&[96, 16, line.len()])?)?;
    }
    bytes
        .checked_add(checked_working_bytes(&[
            mask.lines.len(),
            4,
            size_of::<Vec<(f64, f64)>>(),
        ])?)?
        .checked_add(checked_working_bytes(&[mask.points.len(), 4, 16])?)
}

/// Linear scratch bound. Each clipping half-plane retains at most n vertices plus
/// n/2 new vertices (each outside run replaces at least one vertex with two).
/// Four passes thus produce at most (3/2)^4 n < 6n clipped vertices per ring copy.
fn clip_scratch_bytes(polys: &[PreparedPolygon], geographic: bool) -> Option<u64> {
    let mut largest_ring = 0;
    let mut copied_bytes = 0u64;
    for poly in polys {
        // Corners unwrapped around one corner span at most one turn.
        let copies = if geographic {
            (((poly.bounds[2] - poly.bounds[0]) / 360.0).floor() as u64).checked_add(2)?
        } else {
            1
        };
        let mut part = 4 * size_of::<ActivePart>() as u64;
        for ring in &poly.rings {
            largest_ring = largest_ring.max(ring.len());
            let points = checked_working_bytes(&[ring.len(), 6, size_of::<(f64, f64)>()])?;
            part = part
                .checked_add(points)?
                .checked_add(4 * size_of::<Vec<(f64, f64)>>() as u64)?;
        }
        copied_bytes = copied_bytes.checked_add(copies.checked_mul(part)?)?;
    }
    // Both clip buffers may retain their peak capacity, including growth/reallocation.
    checked_working_bytes(&[largest_ring, 6, 5, size_of::<(f64, f64)>()])?.checked_add(copied_bytes)
}

fn prepare_polygons(
    geo: &ZarrGeo,
    curv: &CurvilinearGrid2D,
    mask: &PolygonMask,
    ifd_w: usize,
    ifd_h: usize,
) -> (Vec<PreparedPolygon>, bool) {
    let mut fallback = false;
    'frame: loop {
        let mut out = Vec::with_capacity(mask.polygons.len());
        let keep_wgs84 = fallback || geo.crs.model.is_wgs84_degrees();
        for poly in &mask.polygons {
            let mut rings = Vec::with_capacity(poly.len());
            for ring in poly {
                let (vertices, failed) = project_ring_to_native_crs(ring, geo, keep_wgs84);
                if failed {
                    // Restart even if a hole was the first ring to cross the projection horizon.
                    fallback = true;
                    continue 'frame;
                }
                rings.push(vertices);
            }
            let Some(bounds) = rings.first().and_then(finite_points_bounds) else {
                continue;
            };
            if rings[0].len() < 3 || bounds[2] <= bounds[0] || bounds[3] <= bounds[1] {
                continue;
            }
            let candidate_window = if fallback {
                // A sampled swath perimeter need not enclose interior extrema in WGS84.
                [0, 0, ifd_w as u32, ifd_h as u32]
            } else {
                let Some([x0, y0, x1, y1]) = curv
                    .covering_pixel_bounds_for_crs_bbox(bounds[0], bounds[1], bounds[2], bounds[3])
                else {
                    continue;
                };
                let x1 = x1.min(ifd_w as u32);
                let y1 = y1.min(ifd_h as u32);
                if x0 >= x1 || y0 >= y1 {
                    continue;
                }
                [x0, y0, x1, y1]
            };

            if fallback || geo.crs.model.is_geographic() {
                let ext_mid_x = 0.5 * (bounds[0] + bounds[2]);
                for hole in &mut rings[1..] {
                    if let Some(hb) = finite_points_bounds(&*hole) {
                        let hole_mid_x = 0.5 * (hb[0] + hb[2]);
                        let shift = ((ext_mid_x - hole_mid_x) / 360.0).round() * 360.0;
                        for pt in hole {
                            pt.0 += shift;
                        }
                    }
                }
            }
            out.push(PreparedPolygon {
                rings,
                bounds,
                candidate_window,
            });
        }
        return (out, fallback);
    }
}

/// Convert a WGS84 `(lon, lat)` ring into an open vertex list (no duplicate closing vertex) in
/// `geo`'s native CRS without pixel snapping. Returns `(vertices, any_nonfinite)`.
fn project_ring_to_native_crs(
    ring: &[(f64, f64)],
    geo: &ZarrGeo,
    keep_wgs84: bool,
) -> (Vec<(f64, f64)>, bool) {
    let n = ring.len();
    if n < 3 {
        return (Vec::new(), false);
    }
    // Strip explicit duplicate closing vertex so we always walk `0..m` with closing edge `m-1 -> 0`.
    let m = if n > 3
        && (ring[0].0 - ring[n - 1].0).abs() <= 1e-15
        && (ring[0].1 - ring[n - 1].1).abs() <= 1e-15
    {
        n - 1
    } else {
        n
    };
    let crs = &geo.crs.model;
    let is_geo = crs.is_geographic();
    let mut out = Vec::with_capacity(m);
    let mut failed = false;
    visit_densified_lonlat(&ring[..m], !keep_wgs84, m, true, |lon, lat| {
        let (x, y) = lonlat_to_dataset_crs(crs, is_geo, keep_wgs84, 0.0, lon, lat);
        if x.is_finite() && y.is_finite() {
            out.push((x, y));
        } else if !keep_wgs84 {
            failed = true;
        }
    });
    (out, failed)
}

/// Reusable scratch buffers for cell-level polygon clipping and x-slab integration.
#[derive(Default)]
struct ClipScratch<'a> {
    slab_budget: Option<SlabBudget<'a>>,
    buf_a: Vec<(f64, f64)>,
    buf_b: Vec<(f64, f64)>,
    active_parts: Vec<ActivePart>,
    segs: Vec<SlabSeg>,
    xs: Vec<f64>,
    crossings_y: Vec<f64>,
    part_intervals: Vec<(f64, f64)>,
    next_intervals: Vec<(f64, f64)>,
    union_intervals: Vec<(f64, f64)>,
}

struct SlabBudget<'a> {
    budget: &'a std::sync::Arc<WorkingMemoryBudget>,
    lease: &'a mut WorkingMemoryLease,
    base: u64,
    max_vertices: usize,
}

impl ClipScratch<'_> {
    /// Linear sweep buffers retain their largest clipped cell. The event array can
    /// additionally grow once per proper edge crossing, including repeated x values.
    fn reserve_slab(&mut self, vertices: usize, needed_events: usize) -> Result<(), ZarrError> {
        let old = self.xs.capacity();
        let grow = needed_events > old;
        let capacity = if grow {
            needed_events.max(old.saturating_mul(2))
        } else {
            old
        };
        if let Some(b) = &mut self.slab_budget
            && (grow || vertices > b.max_vertices)
        {
            let max_vertices = b.max_vertices.max(vertices);
            // At most one segment and y crossing per vertex, plus three interval lists.
            // Allow for Vec doubling and transient old storage during reallocation.
            let per_vertex =
                3 * (size_of::<SlabSeg>() + size_of::<f64>() + 3 * size_of::<(f64, f64)>());
            let events = capacity.checked_add(if grow { old } else { 0 });
            let peak = checked_working_bytes(&[max_vertices, per_vertex])
                .and_then(|n| n.checked_add(b.base))
                .and_then(|n| n.checked_add(checked_working_bytes(&[events?, size_of::<f64>()])?));
            resize_lease_checked(b.budget, b.lease, WorkingMemorySite::NativeZonal, peak)?;
            b.max_vertices = max_vertices;
        }
        if grow {
            self.xs.reserve_exact(capacity - self.xs.len());
        }
        Ok(())
    }
}

struct ActivePart {
    ext: Vec<(f64, f64)>,
    holes: Vec<Vec<(f64, f64)>>,
}

#[derive(Clone, Copy)]
struct SlabSeg {
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    part_idx: u32,
    /// `0` for exterior ring, `1 + hole_idx` for a hole ring.
    ring_id: u32,
}

#[allow(clippy::too_many_arguments)]
fn burn_curvilinear_polygons(
    geo: &ZarrGeo,
    curv: &CurvilinearGrid2D,
    polygons: &[PreparedPolygon],
    fallback: bool,
    c0: usize,
    r0: usize,
    win_w: usize,
    win_h: usize,
    cov: &mut [f64],
    slab_budget: Option<SlabBudget<'_>>,
) -> Result<f64, ZarrError> {
    if polygons.is_empty() || win_w == 0 || win_h == 0 {
        return Ok(0.0);
    }
    let mut scratch = ClipScratch {
        slab_budget,
        ..Default::default()
    };
    let mut total_cov = 0.0_f64;

    for dy in 0..win_h {
        let row = (r0 + dy) as u32;
        let row_off = dy * win_w;
        for dx in 0..win_w {
            let col = (c0 + dx) as u32;
            if polygons.len() > 1 && !polygons.iter().any(|p| p.includes_cell(col, row)) {
                continue;
            }
            let Some(mut corners) = curv.cell_corners(col, row) else {
                continue;
            };

            if fallback {
                corners = corners.map(|(x, y)| geo.crs.model.to_lonlat_deg(x, y));
                if corners
                    .iter()
                    .any(|(x, y)| !x.is_finite() || !y.is_finite())
                {
                    continue;
                }
            }
            let frac = cell_quad_coverage(
                corners,
                fallback || curv.is_geographic,
                polygons,
                col,
                row,
                &mut scratch,
            )?;
            if frac > COV_EPS {
                cov[row_off + dx] = frac;
                total_cov += frac;
            }
        }
    }

    Ok(total_cov)
}

fn cell_quad_coverage(
    mut corners: [(f64, f64); 4],
    is_geographic: bool,
    polygons: &[PreparedPolygon],
    col: u32,
    row: u32,
    scratch: &mut ClipScratch<'_>,
) -> Result<f64, ZarrError> {
    if is_geographic {
        let ref_lon = corners[0].0;
        for pt in &mut corners[1..] {
            pt.0 = unwrap_lon_near(pt.0, ref_lon);
        }
    }

    let origin = corners[0];
    let mut local = [
        (0.0, 0.0),
        (corners[1].0 - origin.0, corners[1].1 - origin.1),
        (corners[2].0 - origin.0, corners[2].1 - origin.1),
        (corners[3].0 - origin.0, corners[3].1 - origin.1),
    ];
    let signed_area = ring_signed_area(&local);
    if !signed_area.is_finite() || signed_area == 0.0 {
        return Ok(0.0);
    }
    if signed_area < 0.0 {
        local.swap(1, 3);
    }
    let cell_area = signed_area.abs();
    let Some(cell_bbox) = finite_points_bounds(&corners) else {
        return Ok(0.0);
    };

    // Classify quad convexity: convex -> 1 clip polygon; simple concave -> 2 CCW triangles.
    let mut reflex_count = 0u8;
    let mut reflex_idx = 0usize;
    for i in 0..4 {
        let prev = local[(i + 3) & 3];
        let curr = local[i];
        let next = local[(i + 1) & 3];
        if cross2(prev, curr, next) < -1e-18 * cell_area {
            reflex_count += 1;
            reflex_idx = i;
        }
    }
    if reflex_count >= 2 {
        return Ok(0.0);
    }

    let mut clip = |vertices: &[(f64, f64)], area| {
        clip_union_area_in_convex(
            vertices,
            area,
            origin,
            cell_bbox,
            polygons,
            col,
            row,
            is_geographic,
            scratch,
        )
    };
    let covered_area = if reflex_count == 0 {
        clip(&local, cell_area)?
    } else {
        let mut sum = 0.0;
        for i in 1..=2 {
            let tri = [
                local[reflex_idx],
                local[(reflex_idx + i) & 3],
                local[(reflex_idx + i + 1) & 3],
            ];
            let area = 0.5 * cross2(tri[0], tri[1], tri[2]).abs();
            if area > 0.0 {
                sum += clip(&tri, area)?;
            }
        }
        sum
    };

    Ok((covered_area / cell_area).clamp(0.0, 1.0))
}

#[allow(clippy::too_many_arguments)]
fn clip_union_area_in_convex(
    clip_ccw: &[(f64, f64)],
    clip_area: f64,
    origin: (f64, f64),
    cell_bbox: [f64; 4],
    polygons: &[PreparedPolygon],
    col: u32,
    row: u32,
    is_geographic: bool,
    scratch: &mut ClipScratch<'_>,
) -> Result<f64, ZarrError> {
    scratch.active_parts.clear();
    let mut single_ext_area = 0.0_f64;

    for poly in polygons {
        if !poly.includes_cell(col, row) {
            continue;
        }
        if poly.bounds[3] <= cell_bbox[1] || poly.bounds[1] >= cell_bbox[3] {
            continue;
        }

        let (k_min, k_max) = if is_geographic {
            let k_lo = ((cell_bbox[0] - poly.bounds[2]) / 360.0).ceil() as i32;
            let k_hi = ((cell_bbox[2] - poly.bounds[0]) / 360.0).floor() as i32;
            (k_lo, k_hi)
        } else {
            if poly.bounds[2] <= cell_bbox[0] || poly.bounds[0] >= cell_bbox[2] {
                continue;
            }
            (0, 0)
        };
        if k_min > k_max {
            continue;
        }

        for k in k_min..=k_max {
            let dx_shift = (k as f64) * 360.0 - origin.0;
            let dy_shift = -origin.1;

            clip_ring_to_convex(
                &poly.rings[0],
                dx_shift,
                dy_shift,
                clip_ccw,
                &mut scratch.buf_a,
                &mut scratch.buf_b,
            );
            let ext_area = ring_signed_area(&scratch.buf_a).abs();
            if ext_area <= 1e-15 * clip_area {
                continue;
            }

            // Fast zero-allocation early exits when this polygon has no holes.
            if poly.rings.len() == 1 {
                if ext_area >= clip_area * (1.0 - 1e-12) {
                    return Ok(clip_area);
                }
                if polygons.len() == 1 && k_min == k_max {
                    return Ok(ext_area.min(clip_area));
                }
            }

            let ext_clipped = scratch.buf_a.clone();

            let mut holes_clipped = Vec::new();
            let mut fully_holed = false;
            for hole in &poly.rings[1..] {
                clip_ring_to_convex(
                    hole,
                    dx_shift,
                    dy_shift,
                    clip_ccw,
                    &mut scratch.buf_a,
                    &mut scratch.buf_b,
                );
                let hole_area = ring_signed_area(&scratch.buf_a).abs();
                if hole_area <= 1e-15 * clip_area {
                    continue;
                }
                if hole_area >= clip_area * (1.0 - 1e-12) {
                    fully_holed = true;
                    break;
                }
                holes_clipped.push(scratch.buf_a.clone());
            }
            if fully_holed {
                continue;
            }

            if holes_clipped.is_empty() && ext_area >= clip_area * (1.0 - 1e-12) {
                return Ok(clip_area);
            }

            single_ext_area = ext_area;
            scratch.active_parts.push(ActivePart {
                ext: ext_clipped,
                holes: holes_clipped,
            });
        }
    }

    if scratch.active_parts.is_empty() {
        return Ok(0.0);
    }
    if scratch.active_parts.len() == 1 && scratch.active_parts[0].holes.is_empty() {
        return Ok(single_ext_area.min(clip_area));
    }

    slab_union_area(clip_area, scratch)
}

/// Sutherland-Hodgman clip of an arbitrary (possibly concave) closed ring shifted by
/// `(dx_shift, dy_shift)` against a convex CCW clip polygon `clip_ccw`.
/// Result is written into `out`.
fn clip_ring_to_convex(
    ring: &[(f64, f64)],
    dx_shift: f64,
    dy_shift: f64,
    clip_ccw: &[(f64, f64)],
    out: &mut Vec<(f64, f64)>,
    tmp: &mut Vec<(f64, f64)>,
) {
    out.clear();
    if ring.len() < 3 || clip_ccw.len() < 3 {
        return;
    }
    out.extend(ring.iter().map(|&(x, y)| (x + dx_shift, y + dy_shift)));

    let m = clip_ccw.len();
    for e in 0..m {
        if out.is_empty() {
            return;
        }
        let a = clip_ccw[e];
        let b = clip_ccw[(e + 1) % m];
        let ex = b.0 - a.0;
        let ey = b.1 - a.1;

        tmp.clear();
        let n = out.len();
        let mut prev = out[n - 1];
        let mut prev_d = ex * (prev.1 - a.1) - ey * (prev.0 - a.0);

        for &curr in out.iter() {
            let curr_d = ex * (curr.1 - a.1) - ey * (curr.0 - a.0);
            let prev_in = prev_d >= 0.0;
            let curr_in = curr_d >= 0.0;
            if prev_in != curr_in {
                let t = (prev_d / (prev_d - curr_d)).clamp(0.0, 1.0);
                tmp.push((
                    prev.0 + t * (curr.0 - prev.0),
                    prev.1 + t * (curr.1 - prev.1),
                ));
            }
            if curr_in {
                tmp.push(curr);
            }
            prev = curr;
            prev_d = curr_d;
        }
        std::mem::swap(out, tmp);
    }
}

/// Exact x-slab trapezoidal union area of `scratch.active_parts` (each part = `ext \ ⋃ holes`),
/// clamped to `[0.0, clip_area]`.
fn slab_union_area(clip_area: f64, scratch: &mut ClipScratch<'_>) -> Result<f64, ZarrError> {
    scratch.segs.clear();
    scratch.xs.clear();

    let rings = scratch
        .active_parts
        .iter()
        .flat_map(|p| std::iter::once(&p.ext).chain(&p.holes));
    let Some(bounds) = finite_points_bounds(rings.clone().flatten()) else {
        return Ok(0.0);
    };
    let x_span = bounds[2] - bounds[0];
    let y_span = bounds[3] - bounds[1];
    let vertical_eps = 1e-15 * x_span;
    let determinant_eps = (1e-24 * x_span) * y_span;
    let vertices = rings.map(Vec::len).sum();
    scratch.reserve_slab(vertices, vertices)?;
    for (pi, part) in scratch.active_parts.iter().enumerate() {
        for (ri, ring) in std::iter::once(&part.ext).chain(&part.holes).enumerate() {
            for i in 0..ring.len() {
                let (x0, y0) = ring[i];
                let (x1, y1) = ring[(i + 1) % ring.len()];
                scratch.xs.push(x0);
                if (x1 - x0).abs() > vertical_eps {
                    scratch.segs.push(SlabSeg {
                        x0,
                        y0,
                        x1,
                        y1,
                        part_idx: pi as u32,
                        ring_id: ri as u32,
                    });
                }
            }
        }
    }

    // Add all pairwise proper segment intersection x-coordinates.
    let n_segs = scratch.segs.len();
    for i in 0..n_segs {
        let a = scratch.segs[i];
        let a_xlo = a.x0.min(a.x1);
        let a_xhi = a.x0.max(a.x1);
        let a_ylo = a.y0.min(a.y1);
        let a_yhi = a.y0.max(a.y1);
        let adx = a.x1 - a.x0;
        let ady = a.y1 - a.y0;
        for j in (i + 1)..n_segs {
            let b = scratch.segs[j];
            if a_xhi <= b.x0.min(b.x1)
                || b.x0.max(b.x1) <= a_xlo
                || a_yhi <= b.y0.min(b.y1)
                || b.y0.max(b.y1) <= a_ylo
            {
                continue;
            }
            let bdx = b.x1 - b.x0;
            let bdy = b.y1 - b.y0;
            let denom = adx * bdy - ady * bdx;
            if denom.abs() <= determinant_eps {
                continue;
            }
            let rx = b.x0 - a.x0;
            let ry = b.y0 - a.y0;
            let t = (rx * bdy - ry * bdx) / denom;
            let u = (rx * ady - ry * adx) / denom;
            if t > 1e-12 && t < 1.0 - 1e-12 && u > 1e-12 && u < 1.0 - 1e-12 {
                if scratch.xs.len() == scratch.xs.capacity() {
                    scratch.reserve_slab(vertices, scratch.xs.len() + 1)?;
                }
                scratch.xs.push(a.x0 + t * adx);
            }
        }
    }

    scratch.xs.sort_unstable_by(f64::total_cmp);
    let x_eps = 1e-13 * x_span;
    scratch.xs.dedup_by(|x, prev| *x - *prev <= x_eps);

    let n_parts = scratch.active_parts.len();
    let mut total_area = 0.0_f64;

    for slab in scratch.xs.windows(2) {
        let dx = slab[1] - slab[0];
        if dx <= x_eps {
            continue;
        }
        let xm = 0.5 * (slab[0] + slab[1]);
        scratch.union_intervals.clear();

        for pi in 0..n_parts {
            let p_u32 = pi as u32;
            let n_holes = scratch.active_parts[pi].holes.len();

            collect_y_crossings(&scratch.segs, p_u32, 0, xm, &mut scratch.crossings_y);
            scratch.part_intervals.clear();
            for pair in scratch.crossings_y.chunks_exact(2) {
                if pair[1] > pair[0] {
                    scratch.part_intervals.push((pair[0], pair[1]));
                }
            }

            // Subtract each hole's active y-intervals at `xm` from this part's exterior intervals.
            for hi in 0..n_holes {
                if scratch.part_intervals.is_empty() {
                    break;
                }
                let ring_id = (hi + 1) as u32;
                collect_y_crossings(&scratch.segs, p_u32, ring_id, xm, &mut scratch.crossings_y);
                for hpair in scratch.crossings_y.chunks_exact(2) {
                    let (hlo, hhi) = (hpair[0], hpair[1]);
                    if hhi <= hlo {
                        continue;
                    }
                    scratch.next_intervals.clear();
                    for &(ilo, ihi) in &scratch.part_intervals {
                        if hhi <= ilo || hlo >= ihi {
                            scratch.next_intervals.push((ilo, ihi));
                        } else {
                            if hlo > ilo {
                                scratch.next_intervals.push((ilo, hlo));
                            }
                            if hhi < ihi {
                                scratch.next_intervals.push((hhi, ihi));
                            }
                        }
                    }
                    std::mem::swap(&mut scratch.part_intervals, &mut scratch.next_intervals);
                }
            }

            scratch
                .union_intervals
                .extend_from_slice(&scratch.part_intervals);
        }

        if scratch.union_intervals.is_empty() {
            continue;
        }
        scratch
            .union_intervals
            .sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let mut cur_lo = scratch.union_intervals[0].0;
        let mut cur_hi = scratch.union_intervals[0].1;
        let mut covered_y = 0.0_f64;
        for &(lo, hi) in &scratch.union_intervals[1..] {
            if lo <= cur_hi {
                cur_hi = cur_hi.max(hi);
            } else {
                covered_y += cur_hi - cur_lo;
                cur_lo = lo;
                cur_hi = hi;
            }
        }
        covered_y += cur_hi - cur_lo;
        total_area += covered_y * dx;
    }

    Ok(total_area.clamp(0.0, clip_area))
}

fn collect_y_crossings(segs: &[SlabSeg], part: u32, ring: u32, xm: f64, ys: &mut Vec<f64>) {
    ys.clear();
    for seg in segs {
        if seg.part_idx == part
            && seg.ring_id == ring
            && seg.x0.min(seg.x1) <= xm
            && xm < seg.x0.max(seg.x1)
        {
            let t = (xm - seg.x0) / (seg.x1 - seg.x0);
            ys.push(seg.y0 + t * (seg.y1 - seg.y0));
        }
    }
    ys.sort_unstable_by(f64::total_cmp);
}

#[inline]
fn cross2(a: (f64, f64), b: (f64, f64), c: (f64, f64)) -> f64 {
    (b.0 - a.0) * (c.1 - b.1) - (b.1 - a.1) * (c.0 - b.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn duplicate_half_cell_and_crossing_triangles_are_scale_invariant() {
        for (w, h) in [(1.0, 1.0), (1e-14, 1.0), (1e-16, 1e-12)] {
            let corners = [(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)];
            let polygon = |ring| PreparedPolygon {
                bounds: finite_points_bounds(&ring).unwrap(),
                rings: vec![ring],
                candidate_window: [0, 0, 1, 1],
            };
            let half = || polygon(vec![(0.0, 0.0), (w / 2.0, 0.0), (w / 2.0, h), (0.0, h)]);
            let a = polygon(vec![(0.0, 0.0), (w, 0.0), (0.0, h)]);
            let b = polygon(vec![(0.0, 0.0), (w, 0.0), (w, h)]);
            let mut scratch = ClipScratch::default();
            for (polygons, expected) in [([half(), half()], 0.5), ([a, b], 0.75)] {
                let frac =
                    cell_quad_coverage(corners, false, &polygons, 0, 0, &mut scratch).unwrap();
                assert!(
                    (frac - expected).abs() < 1e-12,
                    "fraction {frac} for {w} x {h}"
                );
            }
        }
    }

    #[test]
    fn slab_charges_crossing_events_before_growth() {
        use std::sync::Arc;

        // Same vertex count in both cases. Reversing the order on the right makes
        // every thin strip cross every other one inside the cell.
        let run = |crossing, limit| {
            let budget = Arc::new(WorkingMemoryBudget::new(limit));
            let mut lease = budget.try_acquire(1).unwrap();
            let mut scratch = ClipScratch {
                slab_budget: Some(SlabBudget {
                    budget: &budget,
                    lease: &mut lease,
                    base: 1,
                    max_vertices: 0,
                }),
                ..Default::default()
            };
            for i in 0..32 {
                let left = i as f64 / 32.0;
                let right = if crossing {
                    (31 - i) as f64 / 32.0
                } else {
                    left
                };
                scratch.active_parts.push(ActivePart {
                    ext: vec![
                        (0.0, left),
                        (1.0, right),
                        (1.0, right + 0.01),
                        (0.0, left + 0.01),
                    ],
                    holes: Vec::new(),
                });
            }
            let result = slab_union_area(1.0, &mut scratch);
            (result, scratch.xs.capacity(), budget.peak_bytes())
        };
        let (parallel, initial, peak) = run(false, u64::MAX);
        assert!((parallel.unwrap() - 0.32).abs() < 1e-12);
        let (denied, capacity, limited_peak) = run(true, peak);
        assert!(matches!(
            denied,
            Err(ZarrError::Work(cogzilla_raster::WorkError::TooLarge { .. }))
        ));
        assert_eq!((capacity, limited_peak), (initial, peak));
        let (allowed, capacity, crossing_peak) = run(true, u64::MAX);
        assert!((0.0..0.32).contains(&allowed.unwrap()));
        assert!(capacity > initial && crossing_peak > peak);
    }
}
