//! Pure-Rust marching-squares isoline extraction with bilinear saddle disambiguation
//! and canonical grid-edge topological segment chaining (#734).
//!
//! Kept zero-dependency and `#![forbid(unsafe_code)]` inside `cogzilla-raster`.

use std::collections::HashMap;

/// Default hard cap on contour output vertices per request to prevent DoS on noisy grids.
pub const DEFAULT_MAX_CONTOUR_VERTICES: usize = 500_000;

/// Regular 2-D row-major grid of elevation/scalar values with affine origin and cell step.
#[derive(Debug, Clone)]
pub struct ContourGrid {
    pub width: usize,
    pub height: usize,
    /// X coordinate of node `(col=0, row=0)`.
    pub origin_x: f64,
    /// Y coordinate of node `(col=0, row=0)`.
    pub origin_y: f64,
    /// X coordinate step per column (typically positive).
    pub step_x: f64,
    /// Y coordinate step per row (typically negative for north-up grids).
    pub step_y: f64,
    /// Row-major `width * height` values; non-finite values mark nodata gaps.
    pub values: Vec<f64>,
}

impl ContourGrid {
    /// Wrap a `width x height` raster rendered over `bbox = [minx, miny, maxx, maxy]`
    /// following GDAL's `(col + 0.5, row + 0.5)` pixel-center convention (#734 §1).
    pub fn from_pixel_centers(
        bbox: [f64; 4],
        width: usize,
        height: usize,
        values: Vec<f64>,
    ) -> Result<Self, String> {
        if width < 2 || height < 2 {
            return Err(format!(
                "contour grid must be at least 2x2 (got {width}x{height})"
            ));
        }
        if values.len() != width.saturating_mul(height) {
            return Err(format!(
                "contour grid value length {} != {width} * {height}",
                values.len()
            ));
        }
        let dx = (bbox[2] - bbox[0]) / (width as f64);
        let dy = (bbox[3] - bbox[1]) / (height as f64);
        Ok(Self {
            width,
            height,
            origin_x: bbox[0] + 0.5 * dx,
            origin_y: bbox[3] - 0.5 * dy,
            step_x: dx,
            step_y: -dy,
            values,
        })
    }

    /// Wrap a vertex-aligned `(N+1) x (N+1)` tile-corner lattice spanning exact `bbox` edges
    /// so neighboring tiles evaluate identical boundary vertices (`0` topological gap).
    pub fn from_vertex_corners(
        bbox: [f64; 4],
        width: usize,
        height: usize,
        values: Vec<f64>,
    ) -> Result<Self, String> {
        if width < 2 || height < 2 {
            return Err(format!(
                "contour vertex grid must be at least 2x2 (got {width}x{height})"
            ));
        }
        if values.len() != width.saturating_mul(height) {
            return Err(format!(
                "contour grid value length {} != {width} * {height}",
                values.len()
            ));
        }
        let dx = (bbox[2] - bbox[0]) / ((width - 1) as f64);
        let dy = (bbox[3] - bbox[1]) / ((height - 1) as f64);
        Ok(Self {
            width,
            height,
            origin_x: bbox[0],
            origin_y: bbox[3],
            step_x: dx,
            step_y: -dy,
            values,
        })
    }

    /// Compute finite `[min, max]` across grid nodes (`None` if all nodes are non-finite).
    pub fn finite_min_max(&self) -> Option<(f64, f64)> {
        let mut mn = f64::INFINITY;
        let mut mx = f64::NEG_INFINITY;
        let mut any = false;
        for &v in &self.values {
            if v.is_finite() {
                if v < mn {
                    mn = v;
                }
                if v > mx {
                    mx = v;
                }
                any = true;
            }
        }
        any.then_some((mn, mx))
    }

    #[inline(always)]
    fn node_xy(&self, col: usize, row: usize) -> [f64; 2] {
        [
            self.origin_x + (col as f64) * self.step_x,
            self.origin_y + (row as f64) * self.step_y,
        ]
    }

    /// Wrap this grid in a 1-pixel `0.0` exterior collar (`(width + 2) x (height + 2)`),
    /// replacing any non-finite cells with `0.0` so marching-squares isolines at positive
    /// thresholds (such as `0.5` for binary viewshed masks) always form closed loops.
    pub fn with_zero_collar(&self) -> Self {
        let cw = self.width + 2;
        let ch = self.height + 2;
        let mut out = vec![0.0_f64; cw * ch];
        for r in 0..self.height {
            let src_row = &self.values[r * self.width..(r + 1) * self.width];
            let dst_row = &mut out[(r + 1) * cw + 1..(r + 1) * cw + 1 + self.width];
            for (d, &s) in dst_row.iter_mut().zip(src_row.iter()) {
                *d = if s.is_finite() { s } else { 0.0 };
            }
        }
        Self {
            width: cw,
            height: ch,
            origin_x: self.origin_x - self.step_x,
            origin_y: self.origin_y - self.step_y,
            step_x: self.step_x,
            step_y: self.step_y,
            values: out,
        }
    }
}

/// Extracted contour polylines/rings for a single elevation level `z`.
#[derive(Debug, Clone, PartialEq)]
pub struct ContourLevel {
    pub elevation: f64,
    /// Connected chains `[ [x, y], ... ]`; closed interior loops satisfy `first == last`.
    pub lines: Vec<Vec<[f64; 2]>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum EdgeAxis {
    /// Horizontal grid edge between `(col, row)` and `(col + 1, row)`.
    H,
    /// Vertical grid edge between `(col, row)` and `(col, row + 1)`.
    V,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct EdgeKey {
    axis: EdgeAxis,
    row: u32,
    col: u32,
}

#[inline(always)]
fn perturb_exact(v: f64, z: f64, eps: f64) -> f64 {
    if (v - z).abs() <= eps {
        z - eps
    } else {
        v
    }
}

#[inline(always)]
fn interp_edge(p0: [f64; 2], v0: f64, p1: [f64; 2], v1: f64, z: f64) -> [f64; 2] {
    let denom = v1 - v0;
    let t = if denom.abs() <= 1e-30 {
        0.5
    } else {
        ((z - v0) / denom).clamp(0.0, 1.0)
    };
    [p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1])]
}

#[derive(Clone, Copy)]
enum CellEdge {
    Top,
    Right,
    Bottom,
    Left,
}

struct Segment {
    e0: EdgeKey,
    p0: [f64; 2],
    e1: EdgeKey,
    p1: [f64; 2],
}

/// March all requested `levels` across `grid` and stitch segments into topological chains,
/// enforcing `max_vertices` to keep noisy grids bounded.
pub fn march_contours(
    grid: &ContourGrid,
    levels: &[f64],
    max_vertices: usize,
) -> Result<Vec<ContourLevel>, String> {
    let w = grid.width;
    let h = grid.height;
    let max_verts = if max_vertices == 0 {
        usize::MAX
    } else {
        max_vertices
    };

    let mut out = Vec::with_capacity(levels.len());
    let mut total_vertices = 0usize;

    for &z in levels {
        if !z.is_finite() {
            continue;
        }
        let eps = 1e-9 * z.abs().max(1.0);
        let mut segs: Vec<Segment> = Vec::new();
        let mut adj: HashMap<EdgeKey, Vec<usize>> = HashMap::new();

        let edge_vertex = |axis_edge: CellEdge,
                           c: usize,
                           r: usize,
                           tl: f64,
                           tr: f64,
                           br: f64,
                           bl: f64|
         -> (EdgeKey, [f64; 2]) {
            match axis_edge {
                CellEdge::Top => (
                    EdgeKey {
                        axis: EdgeAxis::H,
                        row: r as u32,
                        col: c as u32,
                    },
                    interp_edge(grid.node_xy(c, r), tl, grid.node_xy(c + 1, r), tr, z),
                ),
                CellEdge::Right => (
                    EdgeKey {
                        axis: EdgeAxis::V,
                        row: r as u32,
                        col: (c + 1) as u32,
                    },
                    interp_edge(
                        grid.node_xy(c + 1, r),
                        tr,
                        grid.node_xy(c + 1, r + 1),
                        br,
                        z,
                    ),
                ),
                CellEdge::Bottom => (
                    EdgeKey {
                        axis: EdgeAxis::H,
                        row: (r + 1) as u32,
                        col: c as u32,
                    },
                    interp_edge(
                        grid.node_xy(c, r + 1),
                        bl,
                        grid.node_xy(c + 1, r + 1),
                        br,
                        z,
                    ),
                ),
                CellEdge::Left => (
                    EdgeKey {
                        axis: EdgeAxis::V,
                        row: r as u32,
                        col: c as u32,
                    },
                    interp_edge(grid.node_xy(c, r), tl, grid.node_xy(c, r + 1), bl, z),
                ),
            }
        };

        for r in 0..h - 1 {
            let row0 = &grid.values[r * w..(r + 1) * w];
            let row1 = &grid.values[(r + 1) * w..(r + 2) * w];
            for c in 0..w - 1 {
                let raw_tl = row0[c];
                let raw_tr = row0[c + 1];
                let raw_br = row1[c + 1];
                let raw_bl = row1[c];
                // Skip quads touching nodata / non-finite cells so lines terminate cleanly at voids.
                if !(raw_tl.is_finite()
                    && raw_tr.is_finite()
                    && raw_br.is_finite()
                    && raw_bl.is_finite())
                {
                    continue;
                }
                let tl = perturb_exact(raw_tl, z, eps);
                let tr = perturb_exact(raw_tr, z, eps);
                let br = perturb_exact(raw_br, z, eps);
                let bl = perturb_exact(raw_bl, z, eps);

                let mask = ((tl > z) as u8) << 3
                    | ((tr > z) as u8) << 2
                    | ((br > z) as u8) << 1
                    | ((bl > z) as u8);
                if mask == 0 || mask == 15 {
                    continue;
                }

                let mut push_pair = |ea: CellEdge, eb: CellEdge| {
                    let (k0, p0) = edge_vertex(ea, c, r, tl, tr, br, bl);
                    let (k1, p1) = edge_vertex(eb, c, r, tl, tr, br, bl);
                    let idx = segs.len();
                    segs.push(Segment {
                        e0: k0,
                        p0,
                        e1: k1,
                        p1,
                    });
                    adj.entry(k0).or_default().push(idx);
                    adj.entry(k1).or_default().push(idx);
                };

                match mask {
                    1 | 14 => push_pair(CellEdge::Left, CellEdge::Bottom),
                    2 | 13 => push_pair(CellEdge::Bottom, CellEdge::Right),
                    3 | 12 => push_pair(CellEdge::Left, CellEdge::Right),
                    4 | 11 => push_pair(CellEdge::Top, CellEdge::Right),
                    6 | 9 => push_pair(CellEdge::Top, CellEdge::Bottom),
                    7 | 8 => push_pair(CellEdge::Top, CellEdge::Left),
                    // Saddle-point asymptotic decider using exact bilinear center value.
                    5 => {
                        let center = 0.25 * (tl + tr + br + bl);
                        if center >= z {
                            push_pair(CellEdge::Top, CellEdge::Left);
                            push_pair(CellEdge::Bottom, CellEdge::Right);
                        } else {
                            push_pair(CellEdge::Top, CellEdge::Right);
                            push_pair(CellEdge::Bottom, CellEdge::Left);
                        }
                    }
                    10 => {
                        let center = 0.25 * (tl + tr + br + bl);
                        if center >= z {
                            push_pair(CellEdge::Top, CellEdge::Right);
                            push_pair(CellEdge::Bottom, CellEdge::Left);
                        } else {
                            push_pair(CellEdge::Top, CellEdge::Left);
                            push_pair(CellEdge::Bottom, CellEdge::Right);
                        }
                    }
                    _ => {}
                }
            }
        }

        if segs.is_empty() {
            continue;
        }

        let lines = chain_segments(&segs, &adj, &mut total_vertices, max_verts)?;
        if !lines.is_empty() {
            out.push(ContourLevel {
                elevation: z,
                lines,
            });
        }
    }

    Ok(out)
}

fn walk_chain(
    segs: &[Segment],
    adj: &HashMap<EdgeKey, Vec<usize>>,
    visited: &mut [bool],
    start_seg: usize,
    start_edge: EdgeKey,
    total_vertices: &mut usize,
    max_vertices: usize,
) -> Result<Vec<[f64; 2]>, String> {
    visited[start_seg] = true;
    let s0 = &segs[start_seg];
    let (first_pt, mut cur_pt, mut cur_edge) = if s0.e0 == start_edge {
        (s0.p0, s0.p1, s0.e1)
    } else {
        (s0.p1, s0.p0, s0.e0)
    };
    let mut pts = vec![first_pt, cur_pt];
    *total_vertices += 2;
    if *total_vertices > max_vertices {
        return Err(format!(
            "contour vertex count exceeds cap ({max_vertices}); increase increment or reduce bbox/max_size"
        ));
    }

    while let Some(neighbors) = adj.get(&cur_edge) {
        let next_seg = neighbors.iter().copied().find(|&idx| !visited[idx]);
        let Some(ns) = next_seg else {
            if cur_edge == start_edge && pts.len() >= 3 {
                pts.push(pts[0]);
                *total_vertices += 1;
                if *total_vertices > max_vertices {
                    return Err(format!(
                        "contour vertex count exceeds cap ({max_vertices}); increase increment or reduce bbox/max_size"
                    ));
                }
            }
            break;
        };
        visited[ns] = true;
        let seg = &segs[ns];
        let (next_pt, next_edge) = if seg.e0 == cur_edge {
            (seg.p1, seg.e1)
        } else {
            (seg.p0, seg.e0)
        };
        cur_pt = next_pt;
        cur_edge = next_edge;
        if cur_edge == start_edge && pts.len() >= 2 {
            pts.push(pts[0]);
            *total_vertices += 1;
            if *total_vertices > max_vertices {
                return Err(format!(
                    "contour vertex count exceeds cap ({max_vertices}); increase increment or reduce bbox/max_size"
                ));
            }
            break;
        }
        pts.push(cur_pt);
        *total_vertices += 1;
        if *total_vertices > max_vertices {
            return Err(format!(
                "contour vertex count exceeds cap ({max_vertices}); increase increment or reduce bbox/max_size"
            ));
        }
    }
    Ok(pts)
}

fn chain_segments(
    segs: &[Segment],
    adj: &HashMap<EdgeKey, Vec<usize>>,
    total_vertices: &mut usize,
    max_vertices: usize,
) -> Result<Vec<Vec<[f64; 2]>>, String> {
    let mut visited = vec![false; segs.len()];
    let mut chains = Vec::new();

    // Pass 1: open polylines anchored at degree-1 boundary / nodata endpoints (sorted deterministically).
    let mut open_starts: Vec<(EdgeKey, usize)> = adj
        .iter()
        .filter_map(|(&ek, list)| (list.len() == 1).then_some((ek, list[0])))
        .collect();
    open_starts.sort_unstable_by_key(|&(ek, seg_i)| {
        let ax = match ek.axis {
            EdgeAxis::H => 0u8,
            EdgeAxis::V => 1u8,
        };
        (ax, ek.row, ek.col, seg_i)
    });
    for (ek, seg_i) in open_starts {
        if !visited[seg_i] {
            chains.push(walk_chain(
                segs,
                adj,
                &mut visited,
                seg_i,
                ek,
                total_vertices,
                max_vertices,
            )?);
        }
    }

    // Pass 2: remaining interior closed rings.
    for (seg_i, seg) in segs.iter().enumerate() {
        if !visited[seg_i] {
            chains.push(walk_chain(
                segs,
                adj,
                &mut visited,
                seg_i,
                seg.e0,
                total_vertices,
                max_vertices,
            )?);
        }
    }

    Ok(chains)
}

/// Signed shoelace area of a closed ring (`> 0` is CCW, `< 0` is CW).
#[inline]
pub fn ring_signed_area(ring: &[[f64; 2]]) -> f64 {
    if ring.len() < 4 {
        return 0.0;
    }
    let mut sum = 0.0;
    for w in ring.windows(2) {
        sum += w[0][0] * w[1][1] - w[1][0] * w[0][1];
    }
    0.5 * sum
}

#[inline]
fn point_in_ring(pt: [f64; 2], ring: &[[f64; 2]]) -> bool {
    let mut inside = false;
    let x = pt[0];
    let y = pt[1];
    for w in ring.windows(2) {
        let x1 = w[0][0];
        let y1 = w[0][1];
        let x2 = w[1][0];
        let y2 = w[1][1];
        if ((y1 > y) != (y2 > y)) && (x < (x2 - x1) * (y - y1) / (y2 - y1) + x1) {
            inside = !inside;
        }
    }
    inside
}

/// Extract closed exterior/hole RFC 7946 polygons (`[exterior, hole1, ...]`) at `level`
/// by wrapping `grid` in a 1-pixel `0.0` collar and nesting closed `march_contours` rings
/// by Jordan depth (CCW exteriors, CW holes).
pub fn contours_to_multipolygon(
    grid: &ContourGrid,
    level: f64,
    max_vertices: usize,
) -> Result<Vec<Vec<Vec<[f64; 2]>>>, String> {
    let collared = grid.with_zero_collar();
    let levels = march_contours(&collared, &[level], max_vertices)?;
    let Some(lvl) = levels.into_iter().next() else {
        return Ok(Vec::new());
    };

    let mut rings: Vec<(f64, Vec<[f64; 2]>)> = Vec::new();
    for mut ring in lvl.lines {
        if ring.len() < 4 {
            continue;
        }
        if ring.first() != ring.last() {
            ring.push(ring[0]);
        }
        let area = ring_signed_area(&ring);
        if area.abs() > 0.0 {
            rings.push((area, ring));
        }
    }
    if rings.is_empty() {
        return Ok(Vec::new());
    }

    // Sort descending by absolute enclosed area so every parent ring precedes its children.
    rings.sort_by(|a, b| b.0.abs().total_cmp(&a.0.abs()));

    let mut polygons: Vec<Vec<Vec<[f64; 2]>>> = Vec::new();
    // Map ring index -> Some(polygon_index) if that ring is an exterior ring.
    let mut ring_poly_idx: Vec<Option<usize>> = vec![None; rings.len()];
    let mut assignments: Vec<(usize, Option<usize>)> = Vec::with_capacity(rings.len());

    for i in 0..rings.len() {
        let probe = rings[i].1[0];
        let mut depth = 0usize;
        let mut innermost_ext: Option<usize> = None;
        for j in 0..i {
            if point_in_ring(probe, &rings[j].1) {
                depth += 1;
                if let Some(poly_i) = ring_poly_idx[j] {
                    innermost_ext = Some(poly_i);
                }
            }
        }
        if depth.is_multiple_of(2) {
            let poly_idx = polygons.len();
            ring_poly_idx[i] = Some(poly_idx);
            polygons.push(Vec::new());
            assignments.push((poly_idx, None));
        } else {
            assignments.push((depth, innermost_ext));
        }
    }

    for (i, (area, mut ring)) in rings.into_iter().enumerate() {
        let (tag, parent_opt) = assignments[i];
        if ring_poly_idx[i].is_some() {
            // Exterior ring: RFC 7946 requires CCW (positive signed area).
            if area < 0.0 {
                ring.reverse();
            }
            polygons[tag].insert(0, ring);
        } else if let Some(poly_idx) = parent_opt {
            // Hole ring: RFC 7946 requires CW (negative signed area).
            if area > 0.0 {
                ring.reverse();
            }
            polygons[poly_idx].push(ring);
        }
    }

    Ok(polygons)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bilinear_sample_grid(grid: &ContourGrid, x: f64, y: f64) -> f64 {
        let fx = (x - grid.origin_x) / grid.step_x;
        let fy = (y - grid.origin_y) / grid.step_y;
        let c0 = (fx.floor() as isize).clamp(0, (grid.width - 2) as isize) as usize;
        let r0 = (fy.floor() as isize).clamp(0, (grid.height - 2) as isize) as usize;
        let tx = (fx - (c0 as f64)).clamp(0.0, 1.0);
        let ty = (fy - (r0 as f64)).clamp(0.0, 1.0);
        let w = grid.width;
        let v00 = grid.values[r0 * w + c0];
        let v10 = grid.values[r0 * w + c0 + 1];
        let v01 = grid.values[(r0 + 1) * w + c0];
        let v11 = grid.values[(r0 + 1) * w + c0 + 1];
        (1.0 - ty) * ((1.0 - tx) * v00 + tx * v10) + ty * ((1.0 - tx) * v01 + tx * v11)
    }

    #[test]
    fn analytical_gaussian_hill_produces_closed_rings_within_1e4() {
        let n = 81usize;
        let mut vals = Vec::with_capacity(n * n);
        for r in 0..n {
            let y = 1.0 - (r as f64) * (2.0 / ((n - 1) as f64));
            for c in 0..n {
                let x = -1.0 + (c as f64) * (2.0 / ((n - 1) as f64));
                vals.push(100.0 * (-3.0 * (x * x + y * y)).exp());
            }
        }
        let grid = ContourGrid::from_vertex_corners([-1.0, -1.0, 1.0, 1.0], n, n, vals).unwrap();
        let levels = [20.0, 40.0, 60.0, 80.0];
        let extracted = march_contours(&grid, &levels, DEFAULT_MAX_CONTOUR_VERTICES).unwrap();
        assert_eq!(extracted.len(), 4);
        for lvl in &extracted {
            assert_eq!(lvl.lines.len(), 1, "level {} should yield 1 closed ring", lvl.elevation);
            let ring = &lvl.lines[0];
            assert!(ring.len() >= 8);
            assert_eq!(ring.first(), ring.last(), "ring must close topologically");
            for &[x, y] in ring {
                let bval = bilinear_sample_grid(&grid, x, y);
                assert!(
                    (bval - lvl.elevation).abs() < 1e-4,
                    "vertex ({x}, {y}) bilinear={bval} vs target={}",
                    lvl.elevation
                );
            }
        }
    }

    #[test]
    fn saddle_quad_disambiguates_and_nodata_holes_break_cleanly() {
        // Explicit 2x2 saddle `5` (`TR=10, BL=10, TL=0, BR=0` -> center=5.0)
        // At z=4.0 (< center=5.0), high ridge bridges TR-BL cleanly into 2 non-crossing lines.
        let saddle = ContourGrid::from_vertex_corners(
            [0.0, 0.0, 1.0, 1.0],
            2,
            2,
            vec![0.0, 10.0, 10.0, 0.0],
        )
        .unwrap();
        let res_low = march_contours(&saddle, &[4.0], 1000).unwrap();
        assert_eq!(res_low[0].lines.len(), 2);

        // Nodata hole breaks loop cleanly into open chain without NaN coordinates.
        let vals = vec![
            0.0, 0.0, 0.0, 0.0, //
            0.0, 10.0, f64::NAN, 0.0, //
            0.0, 10.0, 10.0, 0.0, //
            0.0, 0.0, 0.0, 0.0, //
        ];
        let hole_grid = ContourGrid::from_vertex_corners([0.0, 0.0, 3.0, 3.0], 4, 4, vals).unwrap();
        let res_hole = march_contours(&hole_grid, &[5.0], 1000).unwrap();
        assert!(!res_hole.is_empty());
        for line in &res_hole[0].lines {
            assert!(line.iter().all(|p| p[0].is_finite() && p[1].is_finite()));
            assert_ne!(line.first(), line.last(), "hole must leave open polyline");
        }
    }

    #[test]
    fn adjacent_vertex_aligned_tiles_share_exact_boundary_coordinates() {
        // Analytical tilted plane z(x, y) = 100*x + 50*y evaluated over two adjacent [0..1] and [1..2] tiles
        let n = 17usize;
        let eval_tile = |x0: f64, x1: f64| -> ContourGrid {
            let mut vals = Vec::with_capacity(n * n);
            for r in 0..n {
                let y = 1.0 - (r as f64) / ((n - 1) as f64);
                for c in 0..n {
                    let x = x0 + (x1 - x0) * (c as f64) / ((n - 1) as f64);
                    vals.push(100.0 * x + 50.0 * y);
                }
            }
            ContourGrid::from_vertex_corners([x0, 0.0, x1, 1.0], n, n, vals).unwrap()
        };
        let g_left = eval_tile(0.0, 1.0);
        let g_right = eval_tile(1.0, 2.0);
        let c_left = march_contours(&g_left, &[125.0], 10_000).unwrap();
        let c_right = march_contours(&g_right, &[125.0], 10_000).unwrap();

        let left_seam = c_left[0]
            .lines
            .iter()
            .flat_map(|l| l.iter())
            .find(|p| (p[0] - 1.0).abs() < 1e-12)
            .expect("crossing on shared edge x=1.0 in left tile");
        let right_seam = c_right[0]
            .lines
            .iter()
            .flat_map(|l| l.iter())
            .find(|p| (p[0] - 1.0).abs() < 1e-12)
            .expect("crossing on shared edge x=1.0 in right tile");
        assert!((left_seam[0] - right_seam[0]).abs() < 1e-12);
        assert!((left_seam[1] - right_seam[1]).abs() < 1e-12);
    }

    #[test]
    fn binary_visibility_collar_produces_closed_ccw_exterior_and_cw_hole_polygons() {
        // 9x9 binary square touching the border with a 3x3 hole in the middle.
        let n = 9usize;
        let mut vals = vec![1.0_f64; n * n];
        for r in 3..=5 {
            for c in 3..=5 {
                vals[r * n + c] = 0.0;
            }
        }
        let grid = ContourGrid::from_pixel_centers([0.0, 0.0, 9.0, 9.0], n, n, vals).unwrap();
        let polys = contours_to_multipolygon(&grid, 0.5, DEFAULT_MAX_CONTOUR_VERTICES).unwrap();
        assert_eq!(polys.len(), 1, "expected 1 outer polygon with 1 hole");
        assert_eq!(polys[0].len(), 2, "expected 1 exterior + 1 hole ring");
        assert_eq!(polys[0][0].first(), polys[0][0].last());
        assert_eq!(polys[0][1].first(), polys[0][1].last());
        assert!(ring_signed_area(&polys[0][0]) > 0.0, "exterior must be CCW");
        assert!(ring_signed_area(&polys[0][1]) < 0.0, "hole must be CW");
    }
}
