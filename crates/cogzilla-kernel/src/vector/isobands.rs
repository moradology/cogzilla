//! Pure-Rust saddle-consistent filled marching-squares isobands (`march_isobands`, #788).
//!
//! Shares contour interpolation and the bilinear asymptotic decider with
//! [`super::contours::march_contours`]. Threshold ties belong to the upper band.

use std::collections::HashMap;
use std::f64::consts::TAU;

use super::contours::{CellEdge, ContourGrid, EdgeAxis, EdgeKey, interp_edge, level_segments};
use super::mvt::shoelace_2x_f64;

/// Extracted filled polygon bands for interval `[min_elevation, max_elevation)`.
#[derive(Debug, Clone, PartialEq)]
pub struct IsobandLevel {
    pub min_elevation: f64,
    pub max_elevation: f64,
    /// Polygons `[exterior, hole1, hole2, ...]`; every ring is closed (`first == last`).
    pub polygons: Vec<Vec<Vec<[f64; 2]>>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum ThresholdKind {
    Lo,
    Hi,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum TopoVertex {
    Corner {
        row: u32,
        col: u32,
    },
    Edge {
        axis: EdgeAxis,
        row: u32,
        col: u32,
        kind: ThresholdKind,
    },
}

struct DirSeg {
    u: TopoVertex,
    v: TopoVertex,
    pu: [f64; 2],
    pv: [f64; 2],
    /// Position in `(col_f, row_f)` Y-down grid index space for rightmost-turn disambiguation.
    gu: [f64; 2],
    gv: [f64; 2],
}

/// March filled `[breaks[i], breaks[i+1])` isobands across `grid`.
///
/// `breaks` should be strictly increasing finite thresholds. Returns one [`IsobandLevel`] per
/// non-empty band `[lo, hi)`, with exterior rings and nested holes cleanly grouped.
/// Passing `max_vertices == 0` disables the vertex cap (unlimited).
pub fn march_isobands(
    grid: &ContourGrid,
    breaks: &[f64],
    max_vertices: usize,
) -> Result<Vec<IsobandLevel>, String> {
    grid.validate_backing_slice(2)?;
    if breaks.len() < 2 {
        return Ok(Vec::new());
    }
    let w = grid.width;
    let h = grid.height;
    let max_verts = if max_vertices == 0 {
        usize::MAX
    } else {
        max_vertices
    };

    let cell_cols = w - 1;
    let cell_rows = h - 1;
    let mut cell_valid = vec![false; cell_cols * cell_rows];
    for r in 0..cell_rows {
        let row0 = &grid.values[r * w..(r + 1) * w];
        let row1 = &grid.values[(r + 1) * w..(r + 2) * w];
        for c in 0..cell_cols {
            cell_valid[r * cell_cols + c] = row0[c].is_finite()
                && row0[c + 1].is_finite()
                && row1[c + 1].is_finite()
                && row1[c].is_finite();
        }
    }

    let mut out = Vec::with_capacity(breaks.len() - 1);
    let mut total_vertices = 0usize;

    for pair in breaks.windows(2) {
        let lo = pair[0];
        let hi = pair[1];
        if !lo.is_finite() || !hi.is_finite() || lo >= hi {
            continue;
        }
        let mut segs: Vec<DirSeg> = Vec::new();
        let mut out_adj: HashMap<TopoVertex, Vec<usize>> = HashMap::new();

        let mut push_seg = |u: TopoVertex,
                            v: TopoVertex,
                            pu: [f64; 2],
                            pv: [f64; 2],
                            gu: [f64; 2],
                            gv: [f64; 2]| {
            if u == v {
                return;
            }
            let idx = segs.len();
            segs.push(DirSeg {
                u,
                v,
                pu,
                pv,
                gu,
                gv,
            });
            out_adj.entry(u).or_default().push(idx);
        };

        let edge_pt = |side: CellEdge,
                       c: usize,
                       r: usize,
                       z: f64,
                       kind: ThresholdKind,
                       v0: f64,
                       v1: f64|
         -> (TopoVertex, [f64; 2], [f64; 2]) {
            let (ek, p0, p1, g0, g1) = match side {
                CellEdge::Top => (
                    EdgeKey {
                        axis: EdgeAxis::H,
                        row: r as u32,
                        col: c as u32,
                    },
                    grid.node_xy(c, r),
                    grid.node_xy(c + 1, r),
                    [c as f64, r as f64],
                    [(c + 1) as f64, r as f64],
                ),
                CellEdge::Right => (
                    EdgeKey {
                        axis: EdgeAxis::V,
                        row: r as u32,
                        col: (c + 1) as u32,
                    },
                    grid.node_xy(c + 1, r),
                    grid.node_xy(c + 1, r + 1),
                    [(c + 1) as f64, r as f64],
                    [(c + 1) as f64, (r + 1) as f64],
                ),
                CellEdge::Bottom => (
                    EdgeKey {
                        axis: EdgeAxis::H,
                        row: (r + 1) as u32,
                        col: c as u32,
                    },
                    grid.node_xy(c, r + 1),
                    grid.node_xy(c + 1, r + 1),
                    [c as f64, (r + 1) as f64],
                    [(c + 1) as f64, (r + 1) as f64],
                ),
                CellEdge::Left => (
                    EdgeKey {
                        axis: EdgeAxis::V,
                        row: r as u32,
                        col: c as u32,
                    },
                    grid.node_xy(c, r),
                    grid.node_xy(c, r + 1),
                    [c as f64, r as f64],
                    [c as f64, (r + 1) as f64],
                ),
            };
            for (value, point, g) in [(v0, p0, g0), (v1, p1, g1)] {
                if value == z {
                    return (TopoVertex::Corner { row: g[1] as u32, col: g[0] as u32 }, point, g);
                }
            }
            let p = interp_edge(p0, v0, p1, v1, z);
            let g = interp_edge(g0, v0, g1, v1, z);
            (
                TopoVertex::Edge {
                    axis: ek.axis,
                    row: ek.row,
                    col: ek.col,
                    kind,
                },
                p,
                g,
            )
        };

        for r in 0..cell_rows {
            let row0 = &grid.values[r * w..(r + 1) * w];
            let row1 = &grid.values[(r + 1) * w..(r + 2) * w];
            for c in 0..cell_cols {
                if !cell_valid[r * cell_cols + c] {
                    continue;
                }
                let tl = row0[c];
                let tr = row0[c + 1];
                let br = row1[c + 1];
                let bl = row1[c];

                let corners = [tl, tr, br, bl];
                let above_lo = corners.map(|v| v >= lo);
                let above_hi = corners.map(|v| v >= hi);

                let states = std::array::from_fn(|i| u8::from(above_lo[i]) + u8::from(above_hi[i]));
                let [s_tl, s_tr, s_br, s_bl] = states;
                // All 4 corners strictly below lo or all 4 at or above hi -> empty in this cell.
                if states == [0; 4] || states == [2; 4] {
                    continue;
                }

                // Orient the lower and upper isolines in opposite directions to bound [lo, hi).
                for (z, kind, above) in [(lo, ThresholdKind::Lo, above_lo), (hi, ThresholdKind::Hi, above_hi)] {
                    let [tl_bit, tr_bit, br_bit, bl_bit] = above.map(u8::from);
                    let mask = (tl_bit << 3) | (tr_bit << 2) | (br_bit << 1) | bl_bit;
                    let point = |side| {
                        let (v0, v1) = match side {
                            CellEdge::Top => (tl, tr),
                            CellEdge::Right => (tr, br),
                            CellEdge::Bottom => (bl, br),
                            CellEdge::Left => (tl, bl),
                        };
                        edge_pt(side, c, r, z, kind, v0, v1)
                    };
                    level_segments(mask, corners, z, |a, b| {
                        let (from, to) = if kind == ThresholdKind::Lo { (a, b) } else { (b, a) };
                        let (u, pu, gu) = point(from);
                        let (v, pv, gv) = point(to);
                        push_seg(u, v, pu, pv, gu, gv);
                    });
                }

                // Emit cell-perimeter segments ONLY on domain or nodata boundaries
                // (shared interior edges between valid cells cancel identically!).
                let boundary_sides = [
                    (
                        CellEdge::Top,
                        r == 0 || !cell_valid[(r - 1) * cell_cols + c],
                        (c, r),
                        (c + 1, r),
                        s_tl,
                        s_tr,
                        (tl, tr),
                    ),
                    (
                        CellEdge::Right,
                        c + 1 == cell_cols || !cell_valid[r * cell_cols + (c + 1)],
                        (c + 1, r),
                        (c + 1, r + 1),
                        s_tr,
                        s_br,
                        (tr, br),
                    ),
                    (
                        CellEdge::Bottom,
                        r + 1 == cell_rows || !cell_valid[(r + 1) * cell_cols + c],
                        (c + 1, r + 1),
                        (c, r + 1),
                        s_br,
                        s_bl,
                        (bl, br),
                    ),
                    (
                        CellEdge::Left,
                        c == 0 || !cell_valid[r * cell_cols + (c - 1)],
                        (c, r + 1),
                        (c, r),
                        s_bl,
                        s_tl,
                        (tl, bl),
                    ),
                ];

                for (side, is_border, (c0, r0), (c1, r1), s0, s1, (v0, v1)) in
                    boundary_sides
                {
                    if !is_border || (s0 == 0 && s1 == 0) || (s0 == 2 && s1 == 2) {
                        continue;
                    }
                    let k0 = TopoVertex::Corner {
                        row: r0 as u32,
                        col: c0 as u32,
                    };
                    let p0 = grid.node_xy(c0, r0);
                    let g0 = [c0 as f64, r0 as f64];

                    let k1 = TopoVertex::Corner {
                        row: r1 as u32,
                        col: c1 as u32,
                    };
                    let p1 = grid.node_xy(c1, r1);
                    let g1 = [c1 as f64, r1 as f64];

                    match (s0, s1) {
                        (1, 1) => push_seg(k0, k1, p0, p1, g0, g1),
                        (0, 1) => {
                            let (el, pl, gl) = edge_pt(side, c, r, lo, ThresholdKind::Lo, v0, v1);
                            push_seg(el, k1, pl, p1, gl, g1);
                        }
                        (1, 0) => {
                            let (el, pl, gl) = edge_pt(side, c, r, lo, ThresholdKind::Lo, v0, v1);
                            push_seg(k0, el, p0, pl, g0, gl);
                        }
                        (1, 2) => {
                            let (eh, ph, gh) = edge_pt(side, c, r, hi, ThresholdKind::Hi, v0, v1);
                            push_seg(k0, eh, p0, ph, g0, gh);
                        }
                        (2, 1) => {
                            let (eh, ph, gh) = edge_pt(side, c, r, hi, ThresholdKind::Hi, v0, v1);
                            push_seg(eh, k1, ph, p1, gh, g1);
                        }
                        (0, 2) => {
                            let (el, pl, gl) = edge_pt(side, c, r, lo, ThresholdKind::Lo, v0, v1);
                            let (eh, ph, gh) = edge_pt(side, c, r, hi, ThresholdKind::Hi, v0, v1);
                            push_seg(el, eh, pl, ph, gl, gh);
                        }
                        (2, 0) => {
                            let (eh, ph, gh) = edge_pt(side, c, r, hi, ThresholdKind::Hi, v0, v1);
                            let (el, pl, gl) = edge_pt(side, c, r, lo, ThresholdKind::Lo, v0, v1);
                            push_seg(eh, el, ph, pl, gh, gl);
                        }
                        _ => {}
                    }
                }
            }
        }

        if segs.is_empty() {
            continue;
        }

        let rings = trace_closed_rings(&segs, &out_adj, &mut total_vertices, max_verts)?;
        let polygons = nest_rings(rings);
        if !polygons.is_empty() {
            out.push(IsobandLevel {
                min_elevation: lo,
                max_elevation: hi,
                polygons,
            });
        }
    }

    Ok(out)
}

type ClosedRingWithArea = (Vec<[f64; 2]>, f64);

/// Trace closed directed loops from half-edges, breaking ties at pinch corners via rightmost turn
/// (smallest CCW angle from incoming back-vector in `(col, row)` Y-down space).
fn trace_closed_rings(
    segs: &[DirSeg],
    out_adj: &HashMap<TopoVertex, Vec<usize>>,
    total_vertices: &mut usize,
    max_vertices: usize,
) -> Result<Vec<ClosedRingWithArea>, String> {
    let mut visited = vec![false; segs.len()];
    let mut rings = Vec::new();

    for start_idx in 0..segs.len() {
        if visited[start_idx] {
            continue;
        }
        visited[start_idx] = true;
        let first = &segs[start_idx];
        let start_v = first.u;
        let mut pts = vec![first.pu, first.pv];
        let mut g_pts = vec![first.gu, first.gv];
        let mut cur_v = first.v;
        let mut prev_g = first.gu;
        let mut cur_g = first.gv;

        *total_vertices += 2;
        if *total_vertices > max_vertices {
            return Err(format!(
                "isoband vertex count exceeds cap ({max_vertices}); increase increment or reduce bbox/max_size"
            ));
        }

        while cur_v != start_v {
            let Some(cands) = out_adj.get(&cur_v) else {
                break;
            };
            let bx = prev_g[0] - cur_g[0];
            let by = prev_g[1] - cur_g[1];
            let base_ang = by.atan2(bx);

            let mut best_idx: Option<usize> = None;
            let mut best_ang = f64::INFINITY;
            for &ci in cands {
                if visited[ci] {
                    continue;
                }
                let s = &segs[ci];
                let fx = s.gv[0] - cur_g[0];
                let fy = s.gv[1] - cur_g[1];
                // Smallest CCW angle in Y-down (decreasing atan2) from backward vector `b`.
                let mut diff = base_ang - fy.atan2(fx);
                if diff <= 0.0 {
                    diff += TAU;
                }
                if diff < best_ang {
                    best_ang = diff;
                    best_idx = Some(ci);
                }
            }
            let Some(next_idx) = best_idx else {
                break;
            };
            visited[next_idx] = true;
            let ns = &segs[next_idx];
            cur_v = ns.v;
            prev_g = cur_g;
            cur_g = ns.gv;
            if cur_v != start_v {
                pts.push(ns.pv);
                g_pts.push(ns.gv);
                *total_vertices += 1;
                if *total_vertices > max_vertices {
                    return Err(format!(
                        "isoband vertex count exceeds cap ({max_vertices}); increase increment or reduce bbox/max_size"
                    ));
                }
            }
        }

        if cur_v == start_v && pts.len() >= 3 {
            let g_area2 = shoelace_2x_f64(&g_pts);
            if g_area2.abs() > 1e-18 {
                pts.push(pts[0]);
                *total_vertices += 1;
                if *total_vertices > max_vertices {
                    return Err(format!(
                        "isoband vertex count exceeds cap ({max_vertices}); increase increment or reduce bbox/max_size"
                    ));
                }
                rings.push((pts, g_area2));
            }
        }
    }

    Ok(rings)
}

#[inline]
pub(crate) fn point_in_ring_2d(pt: [f64; 2], ring: &[[f64; 2]]) -> bool {
    let n = if ring.len() >= 2 && ring.first() == ring.last() {
        ring.len() - 1
    } else {
        ring.len()
    };
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let px = pt[0];
    let py = pt[1];
    let mut j = n - 1;
    for i in 0..n {
        let [xi, yi] = ring[i];
        let [xj, yj] = ring[j];
        if ((yi > py) != (yj > py)) && (px < (xj - xi) * (py - yi) / (yj - yi) + xi) {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// Group closed rings with `(pts, grid_y_down_area2)` (`> 0` exterior, `< 0` hole) into
/// `[exterior, hole1, ...]` polygons, assigning each hole to its smallest enclosing exterior.
pub(crate) fn nest_rings(rings: Vec<(Vec<[f64; 2]>, f64)>) -> Vec<Vec<Vec<[f64; 2]>>> {
    let mut exteriors: Vec<(Vec<[f64; 2]>, f64, [f64; 4])> = Vec::new();
    let mut holes: Vec<Vec<[f64; 2]>> = Vec::new();

    for (ring, area2) in rings {
        if area2 > 0.0 {
            let mut minx = f64::INFINITY;
            let mut miny = f64::INFINITY;
            let mut maxx = f64::NEG_INFINITY;
            let mut maxy = f64::NEG_INFINITY;
            for &[x, y] in &ring {
                minx = minx.min(x);
                miny = miny.min(y);
                maxx = maxx.max(x);
                maxy = maxy.max(y);
            }
            exteriors.push((ring, area2, [minx, miny, maxx, maxy]));
        } else {
            holes.push(ring);
        }
    }

    // Sort exteriors ascending by area so each hole matches the tightest enclosing island first.
    exteriors.sort_by(|a, b| a.1.total_cmp(&b.1));

    let mut polygons: Vec<Vec<Vec<[f64; 2]>>> =
        exteriors.iter().map(|(ext, _, _)| vec![ext.clone()]).collect();

    for hole in holes {
        if hole.len() < 4 {
            continue;
        }
        // Test edge midpoint so shared pinch corners never cause boundary ambiguity.
        let test_pt = [
            0.5 * (hole[0][0] + hole[1][0]),
            0.5 * (hole[0][1] + hole[1][1]),
        ];
        for (idx, (ext, _, bbox)) in exteriors.iter().enumerate() {
            if test_pt[0] >= bbox[0]
                && test_pt[0] <= bbox[2]
                && test_pt[1] >= bbox[1]
                && test_pt[1] <= bbox[3]
                && point_in_ring_2d(test_pt, ext)
            {
                polygons[idx].push(hole);
                break;
            }
        }
    }

    polygons
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plateau_belongs_to_the_band_starting_at_its_value() {
        let cell = ContourGrid::from_vertex_corners([0.0, 0.0, 1.0, 1.0], 2, 2, vec![1.0; 4]).unwrap();
        let bands = march_isobands(&cell, &[0.0, 1.0, 2.0], 0).unwrap();
        assert_eq!(bands.len(), 1);
        assert_eq!((bands[0].min_elevation, bands[0].max_elevation), (1.0, 2.0));
        assert_eq!(shoelace_2x_f64(&bands[0].polygons[0][0]).abs(), 2.0);
    }

    #[test]
    fn analytical_gaussian_hill_isobands_conserve_domain_area_and_nest_donuts() {
        let n = 65usize;
        let mut vals = Vec::with_capacity(n * n);
        for r in 0..n {
            let y = 1.0 - (r as f64) * (2.0 / ((n - 1) as f64));
            for c in 0..n {
                let x = -1.0 + (c as f64) * (2.0 / ((n - 1) as f64));
                vals.push(100.0 * (-3.0 * (x * x + y * y)).exp());
            }
        }
        let grid = ContourGrid::from_vertex_corners([-1.0, -1.0, 1.0, 1.0], n, n, vals).unwrap();
        let breaks = [0.0, 20.0, 40.0, 60.0, 80.0, 120.0];
        let bands = march_isobands(&grid, &breaks, 500_000).unwrap();
        assert_eq!(bands.len(), 5);

        // Bands [20,40), [40,60), [60,80) are donuts -> 1 exterior + 1 hole!
        for b in &bands[1..=3] {
            assert_eq!(b.polygons.len(), 1);
            assert_eq!(
                b.polygons[0].len(),
                2,
                "band [{}, {}) should have 1 exterior + 1 hole",
                b.min_elevation,
                b.max_elevation
            );
        }
        // Top peak [80, 120) has 1 exterior + 0 holes.
        assert_eq!(bands[4].polygons.len(), 1);
        assert_eq!(bands[4].polygons[0].len(), 1);

        // Exact area conservation across [-1, 1] x [-1, 1] (domain area = 4.0):
        let mut total_area = 0.0f64;
        for band in &bands {
            for poly in &band.polygons {
                let ext_a = (shoelace_2x_f64(&poly[0][..poly[0].len() - 1]) * 0.5).abs();
                let hole_a: f64 = poly[1..]
                    .iter()
                    .map(|h| (shoelace_2x_f64(&h[..h.len() - 1]) * 0.5).abs())
                    .sum();
                assert!(ext_a > hole_a);
                total_area += ext_a - hole_a;
            }
        }
        assert!(
            (total_area - 4.0).abs() < 1e-9,
            "isobands area {total_area} != domain area 4.0"
        );
    }

    #[test]
    fn saddle_and_double_saddle_isobands_conserve_area_with_zero_gaps() {
        // Explicit 2x2 saddle: TL=0, TR=10, BR=0, BL=10 -> center=5.0
        let grid = ContourGrid::from_vertex_corners(
            [0.0, 0.0, 1.0, 1.0],
            2,
            2,
            vec![0.0, 10.0, 10.0, 0.0],
        )
        .unwrap();
        let breaks = [-1.0, 3.0, 7.0, 11.0];
        let bands = march_isobands(&grid, &breaks, 10_000).unwrap();
        assert_eq!(bands.len(), 3);
        // Middle band [3, 7) spans the double saddle cleanly into 1 octagon.
        assert_eq!(bands[1].polygons.len(), 1);
        assert_eq!(bands[1].polygons[0][0].len(), 9); // 8 vertices + closing vertex

        let mut total_area = 0.0;
        for b in &bands {
            for poly in &b.polygons {
                let ext_a = (shoelace_2x_f64(&poly[0][..poly[0].len() - 1]) * 0.5).abs();
                total_area += ext_a;
            }
        }
        assert!(
            (total_area - 1.0).abs() < 1e-12,
            "double-saddle area {total_area} != 1.0"
        );
    }
}
