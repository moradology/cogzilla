//! Pure-Rust discrete raster polygonization (`polygonize_grid`, #788).
//!
//! Traces exact orthogonal pixel-corner grid edges (no diagonal marching-squares bevels),
//! merges collinear run-length boundaries, excludes non-finite/nodata pixels, and nests
//! interior holes inside their enclosing exterior rings.

use std::collections::{BTreeMap, HashMap};
use std::f64::consts::TAU;

use super::contours::ContourGrid;
use super::isobands::nest_rings;
use super::mvt::shoelace_2x_i64;

/// Extracted polygon collection for a single discrete raster class value.
#[derive(Debug, Clone, PartialEq)]
pub struct PolygonizedClass {
    pub value: i64,
    /// Polygons `[exterior, hole1, hole2, ...]`; every ring is closed (`first == last`).
    pub polygons: Vec<Vec<Vec<[f64; 2]>>>,
}

/// Polygonize discrete/integer pixel values in `grid` along exact pixel-corner grid edges.
///
/// Non-finite (`NaN` / `±inf`) cells are treated as nodata and excluded. Finite values are
/// rounded to `i64` class IDs and returned sorted ascending by `value`.
/// Passing `max_vertices == 0` disables the vertex cap (unlimited).
pub fn polygonize_grid(
    grid: &ContourGrid,
    max_vertices: usize,
) -> Result<Vec<PolygonizedClass>, String> {
    grid.validate_backing_slice(0)?;
    let w = grid.width;
    let h = grid.height;
    if w == 0 || h == 0 {
        return Ok(Vec::new());
    }
    let max_verts = if max_vertices == 0 {
        usize::MAX
    } else {
        max_vertices
    };

    let mut classes: Vec<Option<i64>> = Vec::with_capacity(w * h);
    for &v in &grid.values {
        if v.is_finite() && v >= (i64::MIN as f64) && v < -(i64::MIN as f64) {
            classes.push(Some(v.round() as i64));
        } else {
            classes.push(None);
        }
    }

    // Collect directed CW pixel-corner edges per discrete class in one O(W * H) pass.
    type DirectedPixelEdge = ([u32; 2], [u32; 2]);
    let mut by_class: BTreeMap<i64, Vec<DirectedPixelEdge>> = BTreeMap::new();
    for r in 0..h {
        let rr = r as u32;
        for c in 0..w {
            let Some(cls) = classes[r * w + c] else {
                continue;
            };
            let cc = c as u32;
            let edges = by_class.entry(cls).or_default();
            // Top
            if r == 0 || classes[(r - 1) * w + c] != Some(cls) {
                edges.push(([cc, rr], [cc + 1, rr]));
            }
            // Right
            if c + 1 == w || classes[r * w + (c + 1)] != Some(cls) {
                edges.push(([cc + 1, rr], [cc + 1, rr + 1]));
            }
            // Bottom
            if r + 1 == h || classes[(r + 1) * w + c] != Some(cls) {
                edges.push(([cc + 1, rr + 1], [cc, rr + 1]));
            }
            // Left
            if c == 0 || classes[r * w + (c - 1)] != Some(cls) {
                edges.push(([cc, rr + 1], [cc, rr]));
            }
        }
    }

    let corner_xy = |gc: u32, gr: u32| -> [f64; 2] {
        [
            grid.origin_x + (f64::from(gc) - 0.5) * grid.step_x,
            grid.origin_y + (f64::from(gr) - 0.5) * grid.step_y,
        ]
    };

    let mut out = Vec::with_capacity(by_class.len());
    let mut total_vertices = 0usize;

    for (cls, edges) in by_class {
        if edges.is_empty() {
            continue;
        }
        let mut out_adj: HashMap<[u32; 2], Vec<usize>> = HashMap::new();
        for (idx, &(u, _)) in edges.iter().enumerate() {
            out_adj.entry(u).or_default().push(idx);
        }

        let mut visited = vec![false; edges.len()];
        let mut raw_rings: Vec<(Vec<[f64; 2]>, f64)> = Vec::new();

        let mut emit_cycle = |corner_loop: &[[u32; 2]]| -> Result<(), String> {
            // Merge collinear vertices along straight orthogonal pixel runs.
            let n = corner_loop.len();
            let mut simplified: Vec<[i32; 2]> = Vec::with_capacity(n);
            for i in 0..n {
                let p = corner_loop[(i + n - 1) % n];
                let c = corner_loop[i];
                let q = corner_loop[(i + 1) % n];
                let dx1 = i64::from(c[0]) - i64::from(p[0]);
                let dy1 = i64::from(c[1]) - i64::from(p[1]);
                let dx2 = i64::from(q[0]) - i64::from(c[0]);
                let dy2 = i64::from(q[1]) - i64::from(c[1]);
                if dx1 * dy2 - dy1 * dx2 != 0 {
                    simplified.push([c[0] as i32, c[1] as i32]);
                }
            }
            if simplified.len() < 3 {
                return Ok(());
            }
            let area2 = shoelace_2x_i64(&simplified);
            if area2 == 0 {
                return Ok(());
            }

            total_vertices += simplified.len() + 1;
            if total_vertices > max_verts {
                return Err(format!(
                    "polygonize vertex count exceeds cap ({max_vertices}); reduce bbox/max_size"
                ));
            }

            let mut world_ring: Vec<[f64; 2]> =
                simplified.iter().map(|&[gc, gr]| corner_xy(gc as u32, gr as u32)).collect();
            world_ring.push(world_ring[0]);
            raw_rings.push((world_ring, area2 as f64));
            Ok(())
        };

        for start_idx in 0..edges.len() {
            if visited[start_idx] {
                continue;
            }
            visited[start_idx] = true;
            let (start_v, mut cur_v) = edges[start_idx];
            let mut prev_v = start_v;
            let mut corner_loop: Vec<[u32; 2]> = vec![start_v];
            if cur_v != start_v {
                corner_loop.push(cur_v);
            }

            // Only corners with multiple outgoing edges can recur on the active walk.
            let mut junctions = HashMap::new();
            while cur_v != start_v {
                let Some(cands) = out_adj.get(&cur_v) else {
                    break;
                };
                if cands.len() > 1 {
                    let pos = corner_loop.len() - 1;
                    if let Some(&first) = junctions.get(&cur_v) {
                        emit_cycle(&corner_loop[first..pos])?;
                        for p in &corner_loop[first + 1..pos] {
                            junctions.remove(p);
                        }
                        corner_loop.truncate(first + 1);
                    } else {
                        junctions.insert(cur_v, pos);
                    }
                }
                let bx = f64::from(prev_v[0] as i64 as i32) - f64::from(cur_v[0] as i64 as i32);
                let by = f64::from(prev_v[1] as i64 as i32) - f64::from(cur_v[1] as i64 as i32);
                let base_ang = by.atan2(bx);

                let mut best_idx: Option<usize> = None;
                let mut best_ang = f64::INFINITY;
                for &ci in cands {
                    if visited[ci] {
                        continue;
                    }
                    let (_, nv) = edges[ci];
                    let fx = f64::from(nv[0] as i64 as i32) - f64::from(cur_v[0] as i64 as i32);
                    let fy = f64::from(nv[1] as i64 as i32) - f64::from(cur_v[1] as i64 as i32);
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
                let (_, nv) = edges[next_idx];
                prev_v = cur_v;
                cur_v = nv;
                if cur_v != start_v {
                    corner_loop.push(cur_v);
                }
            }

            if cur_v != start_v || corner_loop.len() < 3 {
                continue;
            }

            emit_cycle(&corner_loop)?;
        }

        let polygons = nest_rings(raw_rings);
        if !polygons.is_empty() {
            out.push(PolygonizedClass {
                value: cls,
                polygons,
            });
        }
    }

    Ok(out)
}

#[cfg(test)]
mod tests;
