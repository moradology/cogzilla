//! Raw MVT 2.1 geometry command encoders: quantize, clip to the tile buffer, sanitize, orient,
//! and emit `Feature.geometry` command streams.
//!
//! Vendored from `isoline` 0.0 (`isoline::mvt`), whose 0.1 API only exposes these through
//! [`isoline::mvt::Layer`]. The command streams are byte-for-byte those of `isoline` 0.0.

use super::ring::{shoelace_2x_i64, sutherland_hodgman_clip_ring};

const CMD_MOVE_TO: u32 = 1;
const CMD_LINE_TO: u32 = 2;
const CMD_CLOSE_PATH: u32 = 7;

/// MVT 2.1 feature geometry type (`Feature.type = 3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GeomType {
    /// `POINT`.
    Point = 1,
    /// `LINESTRING` ([`encode_lines_mvt`]).
    LineString = 2,
    /// `POLYGON` ([`encode_polygons_mvt`]).
    Polygon = 3,
}

/// One encoded MVT 2.1 `Feature`: optional id, packed `[key, value, ...]` tag indices, geometry
/// type, and packed command stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MvtFeature {
    /// Optional feature ID (`Feature.id = 1`).
    pub id: Option<u64>,
    /// Alternating `[key_index, value_index, ...]` into the layer's `keys` / `values` tables.
    pub tags: Vec<u32>,
    /// Geometry type (`Feature.type = 3`).
    pub geom_type: GeomType,
    /// Packed command/parameter stream (`Feature.geometry = 4`).
    pub geometry: Vec<u32>,
}

#[inline(always)]
const fn zigzag_i32(v: i32) -> u32 {
    ((v << 1) ^ (v >> 31)) as u32
}

#[inline(always)]
const fn command_integer(cmd: u32, count: u32) -> u32 {
    (cmd & 0x7) | (count << 3)
}

/// Liang-Barsky clip of a single segment `p0 -> p1` against `[min_x, min_y, max_x, max_y]`.
fn clip_segment_rect(
    p0: [f64; 2],
    p1: [f64; 2],
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
) -> Option<([f64; 2], [f64; 2])> {
    let dx = p1[0] - p0[0];
    let dy = p1[1] - p0[1];
    let mut t0 = 0.0f64;
    let mut t1 = 1.0f64;
    for (p, q) in [
        (-dx, p0[0] - min_x),
        (dx, max_x - p0[0]),
        (-dy, p0[1] - min_y),
        (dy, max_y - p0[1]),
    ] {
        if p == 0.0 {
            if q < 0.0 {
                return None;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                if r > t1 {
                    return None;
                }
                if r > t0 {
                    t0 = r;
                }
            } else {
                if r < t0 {
                    return None;
                }
                if r < t1 {
                    t1 = r;
                }
            }
        }
    }
    Some((
        [p0[0] + t0 * dx, p0[1] + t0 * dy],
        [p0[0] + t1 * dx, p0[1] + t1 * dy],
    ))
}

/// Clip a polyline against `[min_x, min_y, max_x, max_y]`, splitting at exits into contiguous pieces.
fn clip_polyline_rect(
    pts: &[[f64; 2]],
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
) -> Vec<Vec<[f64; 2]>> {
    if pts.len() < 2 {
        return Vec::new();
    }
    let mut chains: Vec<Vec<[f64; 2]>> = Vec::new();
    let mut cur: Vec<[f64; 2]> = Vec::new();
    for seg in pts.windows(2) {
        if let Some((a, b)) = clip_segment_rect(seg[0], seg[1], min_x, min_y, max_x, max_y) {
            if let Some(&last) = cur.last() {
                if (last[0] - a[0]).abs() <= 1e-9 && (last[1] - a[1]).abs() <= 1e-9 {
                    cur.push(b);
                } else {
                    if cur.len() >= 2 {
                        chains.push(std::mem::take(&mut cur));
                    } else {
                        cur.clear();
                    }
                    cur.push(a);
                    cur.push(b);
                }
            } else {
                cur.push(a);
                cur.push(b);
            }
        } else if cur.len() >= 2 {
            chains.push(std::mem::take(&mut cur));
        } else {
            cur.clear();
        }
    }
    if cur.len() >= 2 {
        chains.push(cur);
    }
    chains
}

/// Sanitize a quantized integer polyline:
/// deduplicate consecutive points and iteratively remove 180-degree backtracking spikes (`p[i-1] == p[i+1]`).
fn sanitize_int_line(raw: &[[i32; 2]]) -> Vec<[i32; 2]> {
    let mut pts: Vec<[i32; 2]> = Vec::with_capacity(raw.len());
    for &p in raw {
        while pts.len() >= 2 && pts[pts.len() - 2] == p {
            pts.pop();
        }
        if pts.last().copied() != Some(p) {
            pts.push(p);
        }
    }
    if pts.len() < 2 {
        pts.clear();
    }
    pts
}

/// Sanitize a quantized integer polygon ring (open loop, without closing duplicate):
/// deduplicate consecutive/wrap-around identical points, iteratively remove 180-degree spikes and
/// collinear midpoints, and return empty if degenerate (`len < 3` or zero shoelace area).
fn sanitize_int_ring(raw: &[[i32; 2]]) -> Vec<[i32; 2]> {
    let mut pts = raw.to_vec();
    loop {
        let mut changed = false;
        // 1. Deduplicate consecutive identical points (and wrap-around last == first).
        let mut dedup: Vec<[i32; 2]> = Vec::with_capacity(pts.len());
        for p in pts {
            if dedup.last().copied() != Some(p) {
                dedup.push(p);
            } else {
                changed = true;
            }
        }
        while dedup.len() > 1 && dedup.first() == dedup.last() {
            dedup.pop();
            changed = true;
        }
        if dedup.len() < 3 {
            return Vec::new();
        }

        // 2. Remove collinear midpoints and 180-degree backtracking spikes (`cross == 0`).
        let n = dedup.len();
        let mut filtered: Vec<[i32; 2]> = Vec::with_capacity(n);
        for i in 0..n {
            let prev = dedup[(i + n - 1) % n];
            let curr = dedup[i];
            let next = dedup[(i + 1) % n];
            let dx1 = i64::from(curr[0]) - i64::from(prev[0]);
            let dy1 = i64::from(curr[1]) - i64::from(prev[1]);
            let dx2 = i64::from(next[0]) - i64::from(curr[0]);
            let dy2 = i64::from(next[1]) - i64::from(curr[1]);
            if dx1 * dy2 - dy1 * dx2 == 0 {
                changed = true;
                continue;
            }
            filtered.push(curr);
        }
        pts = filtered;
        if pts.len() < 3 {
            return Vec::new();
        }
        if !changed {
            break;
        }
    }
    if shoelace_2x_i64(&pts) == 0 {
        return Vec::new();
    }
    pts
}

/// Quantize, clip to `[-buffer, extent + buffer]`, sanitize, and encode MVT `LineString` commands.
pub fn encode_lines_mvt(lines: &[Vec<[f64; 2]>], extent: u32, buffer: i32) -> Vec<u32> {
    let min_b = -f64::from(buffer);
    let max_b = f64::from(extent) + f64::from(buffer);
    let mut cmds = Vec::new();
    let mut cx = 0i32;
    let mut cy = 0i32;

    for line in lines {
        for piece in clip_polyline_rect(line, min_b, min_b, max_b, max_b) {
            let quantized: Vec<[i32; 2]> = piece
                .into_iter()
                .map(|[x, y]| [x.round() as i32, y.round() as i32])
                .collect();
            let clean = sanitize_int_line(&quantized);
            if clean.len() < 2 {
                continue;
            }
            // MoveTo(1)
            cmds.push(command_integer(CMD_MOVE_TO, 1));
            cmds.push(zigzag_i32(clean[0][0] - cx));
            cmds.push(zigzag_i32(clean[0][1] - cy));
            cx = clean[0][0];
            cy = clean[0][1];

            // LineTo(len - 1)
            cmds.push(command_integer(CMD_LINE_TO, (clean.len() - 1) as u32));
            for &[px, py] in &clean[1..] {
                let dx = px - cx;
                let dy = py - cy;
                debug_assert!(dx != 0 || dy != 0, "MVT LineTo(0, 0) forbidden");
                cmds.push(zigzag_i32(dx));
                cmds.push(zigzag_i32(dy));
                cx = px;
                cy = py;
            }
        }
    }
    cmds
}

/// Quantize, Sutherland-Hodgman clip to `[-buffer, extent + buffer]`, sanitize, orient
/// (MVT 2.1 §4.3.4.4 Y-down: CW exterior `area > 0`, CCW hole `area < 0`), and encode `Polygon` commands.
pub fn encode_polygons_mvt(polygons: &[Vec<Vec<[f64; 2]>>], extent: u32, buffer: i32) -> Vec<u32> {
    let min_b = -f64::from(buffer);
    let max_b = f64::from(extent) + f64::from(buffer);
    let mut cmds = Vec::new();
    let mut cx = 0i32;
    let mut cy = 0i32;

    for poly in polygons {
        let mut rings = Vec::with_capacity(poly.len());
        for (i, raw) in poly.iter().enumerate() {
            let clipped = sutherland_hodgman_clip_ring(raw, min_b, min_b, max_b, max_b);
            let mut ring: Vec<_> = clipped
                .into_iter()
                .map(|[x, y]| [x.round() as i32, y.round() as i32])
                .collect();
            ring.dedup();
            if ring.first() == ring.last() {
                ring.pop();
            }
            let area = shoelace_2x_i64(&ring);
            if area == 0 {
                if i == 0 {
                    break;
                }
                continue;
            }
            if (area > 0) != (i == 0) {
                ring.reverse();
            }
            rings.push(ring);
        }
        let (ext_components, sanitized_holes): (Vec<_>, Vec<_>) =
            split_clip_bridge_rings(rings, min_b as i32, max_b as i32)
                .into_iter()
                .partition(|ring| shoelace_2x_i64(ring) > 0);

        if ext_components.len() == 1 {
            emit_ring_cmds(&ext_components[0], &mut cmds, &mut cx, &mut cy);
            for hole in &sanitized_holes {
                emit_ring_cmds(hole, &mut cmds, &mut cx, &mut cy);
            }
        } else {
            // Multiple disjoint exterior components: assign each hole to the exterior component
            // that contains all of its vertices (interior or boundary), falling back to any
            // vertex inside/on the boundary so integer-snapped holes are never silently dropped.
            let mut hole_owner: Vec<Option<usize>> = vec![None; sanitized_holes.len()];
            for (hi, hole) in sanitized_holes.iter().enumerate() {
                hole_owner[hi] = ext_components
                    .iter()
                    .position(|ext_c| hole.iter().all(|&p| point_in_or_on_int_ring(p, ext_c)))
                    .or_else(|| {
                        ext_components.iter().position(|ext_c| {
                            hole.iter().any(|&p| point_in_or_on_int_ring(p, ext_c))
                        })
                    });
            }
            for (ei, ext_c) in ext_components.iter().enumerate() {
                emit_ring_cmds(ext_c, &mut cmds, &mut cx, &mut cy);
                for (hi, hole) in sanitized_holes.iter().enumerate() {
                    if hole_owner[hi] == Some(ei) {
                        emit_ring_cmds(hole, &mut cmds, &mut cx, &mut cy);
                    }
                }
            }
        }
    }
    cmds
}

/// Reconstruct a clipped shell and its holes together, cancelling shared edges along the
/// clip box boundaries `[min_i, max_i] x [min_i, max_i]` into disjoint simple components.
///
/// When a concave polygon (e.g., a U-shape) is clipped to a rectangle by Sutherland-Hodgman,
/// the output is a single ring with opposing collinear segments along the clip edge (e.g.,
/// `(1,0)->(7,0)` overlapping `(5,0)->(3,0)`). Subdividing boundary edges at all incident
/// boundary vertices, cancelling exact opposing pairs `(u->v)` / `(v->u)`, and tracing the
/// remaining directed edges recovers the exact disjoint MVT components.
fn split_clip_bridge_rings(
    rings: Vec<Vec<[i32; 2]>>,
    min_i: i32,
    max_i: i32,
) -> Vec<Vec<[i32; 2]>> {
    use std::collections::{BTreeMap, BTreeSet};

    // Collect all ring vertices on each of the 4 clip boundaries for subdivision AND fast-path
    // detection of either opposing boundary edges (U-bridge) or an interior point-contact pinch
    // (e.g. vertex `(4,0)` landing strictly inside boundary edge `(1,0)->(7,0)`).
    let mut on_y_min = BTreeSet::new();
    let mut on_y_max = BTreeSet::new();
    let mut on_x_min = BTreeSet::new();
    let mut on_x_max = BTreeSet::new();
    let mut seen = std::collections::HashSet::new();
    let mut needs_split = false;
    for &[x, y] in rings.iter().flatten() {
        needs_split |= !seen.insert([x, y]);
        if y == min_i {
            on_y_min.insert(x);
        }
        if y == max_i {
            on_y_max.insert(x);
        }
        if x == min_i {
            on_x_min.insert(y);
        }
        if x == max_i {
            on_x_max.insert(y);
        }
    }

    let edges = || {
        rings.iter().flat_map(|ring| {
            ring.iter()
                .copied()
                .zip(ring.iter().copied().cycle().skip(1))
        })
    };
    let interior = |points: &BTreeSet<i32>, a: i32, b: i32| {
        use std::ops::Bound::Excluded;
        points
            .range((Excluded(a.min(b)), Excluded(a.max(b))))
            .next()
            .is_some()
    };
    if !needs_split
        && !edges().any(|([x, y], [u, v])| {
            (y == v && y == min_i && interior(&on_y_min, x, u))
                || (y == v && y == max_i && interior(&on_y_max, x, u))
                || (x == u && x == min_i && interior(&on_x_min, y, v))
                || (x == u && x == max_i && interior(&on_x_max, y, v))
        })
    {
        return rings
            .iter()
            .map(|ring| sanitize_int_ring(ring))
            .filter(|ring| !ring.is_empty())
            .collect();
    }

    // Subdivide boundary edges and cancel opposing pairs `(u->v)` with `(v->u)`.
    let mut edge_counts: BTreeMap<([i32; 2], [i32; 2]), usize> = BTreeMap::new();
    let mut add_edge = |u: [i32; 2], v: [i32; 2]| {
        if u == v {
            return;
        }
        if let Some(cnt) = edge_counts.get_mut(&(v, u)) {
            *cnt -= 1;
            if *cnt == 0 {
                edge_counts.remove(&(v, u));
            }
        } else {
            *edge_counts.entry((u, v)).or_insert(0) += 1;
        }
    };

    for (a, b) in edges() {
        if a[1] == min_i && b[1] == min_i && a[0] != b[0] {
            let (lo, hi) = (a[0].min(b[0]), a[0].max(b[0]));
            let pts: Vec<i32> = on_y_min.range(lo..=hi).copied().collect();
            if b[0] > a[0] {
                for w in pts.windows(2) {
                    add_edge([w[0], min_i], [w[1], min_i]);
                }
            } else {
                for w in pts.windows(2).rev() {
                    add_edge([w[1], min_i], [w[0], min_i]);
                }
            }
        } else if a[1] == max_i && b[1] == max_i && a[0] != b[0] {
            let (lo, hi) = (a[0].min(b[0]), a[0].max(b[0]));
            let pts: Vec<i32> = on_y_max.range(lo..=hi).copied().collect();
            if b[0] > a[0] {
                for w in pts.windows(2) {
                    add_edge([w[0], max_i], [w[1], max_i]);
                }
            } else {
                for w in pts.windows(2).rev() {
                    add_edge([w[1], max_i], [w[0], max_i]);
                }
            }
        } else if a[0] == min_i && b[0] == min_i && a[1] != b[1] {
            let (lo, hi) = (a[1].min(b[1]), a[1].max(b[1]));
            let pts: Vec<i32> = on_x_min.range(lo..=hi).copied().collect();
            if b[1] > a[1] {
                for w in pts.windows(2) {
                    add_edge([min_i, w[0]], [min_i, w[1]]);
                }
            } else {
                for w in pts.windows(2).rev() {
                    add_edge([min_i, w[1]], [min_i, w[0]]);
                }
            }
        } else if a[0] == max_i && b[0] == max_i && a[1] != b[1] {
            let (lo, hi) = (a[1].min(b[1]), a[1].max(b[1]));
            let pts: Vec<i32> = on_x_max.range(lo..=hi).copied().collect();
            if b[1] > a[1] {
                for w in pts.windows(2) {
                    add_edge([max_i, w[0]], [max_i, w[1]]);
                }
            } else {
                for w in pts.windows(2).rev() {
                    add_edge([max_i, w[1]], [max_i, w[0]]);
                }
            }
        } else {
            add_edge(a, b);
        }
    }

    // Build adjacency list and trace closed loops.
    let mut adj: BTreeMap<[i32; 2], Vec<[i32; 2]>> = BTreeMap::new();
    for ((u, v), cnt) in edge_counts {
        let list = adj.entry(u).or_default();
        for _ in 0..cnt {
            list.push(v);
        }
    }

    let emit_if_valid = |pts: &[[i32; 2]], out: &mut Vec<Vec<[i32; 2]>>| {
        let clean = sanitize_int_ring(pts);
        if clean.len() >= 3 && shoelace_2x_i64(&clean) != 0 {
            out.push(clean);
        }
    };

    let mut out = Vec::new();
    let mut pos_map: std::collections::HashMap<[i32; 2], usize> = std::collections::HashMap::new();
    while let Some((&start, _)) = adj.first_key_value() {
        let mut loop_pts = vec![start];
        pos_map.clear();
        pos_map.insert(start, 0);
        let mut cur = start;
        let mut closed = false;
        while let Some(edges) = adj.get_mut(&cur) {
            let next = edges.pop();
            if edges.is_empty() {
                adj.remove(&cur);
            }
            let Some(next) = next else { break };
            if next == start {
                closed = true;
                break;
            }
            // Pinch / figure-8 vertex: if `next` is already on the active walk at `pos`,
            // split off the simple closed lobe `loop_pts[pos..]` in O(1) lookup so two lobes
            // are emitted as disjoint simple rings rather than one self-touching figure-8!
            if let Some(&pos) = pos_map.get(&next) {
                let lobe = loop_pts.split_off(pos);
                for p in &lobe {
                    pos_map.remove(p);
                }
                emit_if_valid(&lobe, &mut out);
                pos_map.insert(next, loop_pts.len());
                loop_pts.push(next);
                cur = next;
                continue;
            }
            pos_map.insert(next, loop_pts.len());
            loop_pts.push(next);
            cur = next;
        }
        if !closed {
            continue;
        }
        emit_if_valid(&loop_pts, &mut out);
    }
    out
}

fn point_in_or_on_int_ring(pt: [i32; 2], ring: &[[i32; 2]]) -> bool {
    let n = ring.len();
    let px = f64::from(pt[0]);
    let py = f64::from(pt[1]);
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        // Exact integer point-on-segment check so vertices snapped onto a ring's edge are
        // recognized as on the boundary (half-open ray-casting excludes right/top edges).
        let cross = (i64::from(pt[0]) - i64::from(ring[j][0]))
            * (i64::from(ring[i][1]) - i64::from(ring[j][1]))
            - (i64::from(pt[1]) - i64::from(ring[j][1]))
                * (i64::from(ring[i][0]) - i64::from(ring[j][0]));
        if cross == 0
            && pt[0] >= ring[i][0].min(ring[j][0])
            && pt[0] <= ring[i][0].max(ring[j][0])
            && pt[1] >= ring[i][1].min(ring[j][1])
            && pt[1] <= ring[i][1].max(ring[j][1])
        {
            return true;
        }
        let xi = f64::from(ring[i][0]);
        let yi = f64::from(ring[i][1]);
        let xj = f64::from(ring[j][0]);
        let yj = f64::from(ring[j][1]);
        if ((yi > py) != (yj > py)) && (px < (xj - xi) * (py - yi) / (yj - yi) + xi) {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn emit_ring_cmds(ring: &[[i32; 2]], cmds: &mut Vec<u32>, cx: &mut i32, cy: &mut i32) {
    // MoveTo(1)
    cmds.push(command_integer(CMD_MOVE_TO, 1));
    cmds.push(zigzag_i32(ring[0][0] - *cx));
    cmds.push(zigzag_i32(ring[0][1] - *cy));
    *cx = ring[0][0];
    *cy = ring[0][1];

    // LineTo(ring.len() - 1)
    cmds.push(command_integer(CMD_LINE_TO, (ring.len() - 1) as u32));
    for &[px, py] in &ring[1..] {
        let dx = px - *cx;
        let dy = py - *cy;
        debug_assert!(dx != 0 || dy != 0, "MVT polygon LineTo(0, 0) forbidden");
        cmds.push(zigzag_i32(dx));
        cmds.push(zigzag_i32(dy));
        *cx = px;
        *cy = py;
    }

    // ClosePath(1): cursor remains at `ring.last()` per MVT 2.1 §4.3.4!
    cmds.push(command_integer(CMD_CLOSE_PATH, 1));
}

#[cfg(test)]
mod tests;
