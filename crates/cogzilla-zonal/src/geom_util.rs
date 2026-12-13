//! Small planar / longitude helpers for Cogzilla-owned grid geometry (Zarr rectilinear and
//! curvilinear grids). Exact coverage, areas and statistics go through exactcover.

/// Uniform `360°` longitude shifts (`0.0`, `+360.0`, `-360.0`) for a whole ring so that every
/// returned shift overlaps a geographic raster's native `[x_lo, x_hi]` longitude span, without
/// tearing rings that cross `0°` or `±180°`. Returns `[0.0]` when no shift overlaps.
pub fn ring_lon_shifts(ring: &[(f64, f64)], x_span: (f64, f64)) -> Vec<f64> {
    if ring.is_empty() {
        return vec![0.0];
    }
    let (x_lo, x_hi) = if x_span.0 <= x_span.1 {
        x_span
    } else {
        (x_span.1, x_span.0)
    };
    let (mut r_lo, mut r_hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &(lon, _) in ring {
        if lon.is_finite() {
            r_lo = r_lo.min(lon);
            r_hi = r_hi.max(lon);
        }
    }
    if !r_lo.is_finite() {
        return vec![0.0];
    }
    let mut shifts: Vec<f64> = [0.0_f64, 360.0, -360.0]
        .into_iter()
        .filter(|&shift| r_lo + shift < x_hi && r_hi + shift > x_lo)
        .collect();
    if shifts.is_empty() {
        shifts.push(0.0);
    }
    shifts
}

/// Visit the vertices of a WGS84 path with at least two points, plus linear `(lon, lat)` samples
/// every `0.01°` (`0.1°` above 2048 vertices, at most 64 per edge) when `densify_lonlat`. Set
/// `close_ring` for an open ring to also sample its closing edge.
pub fn visit_densified_lonlat(
    ring: &[(f64, f64)],
    densify_lonlat: bool,
    total_vertices_hint: usize,
    close_ring: bool,
    mut visit: impl FnMut(f64, f64),
) {
    if ring.len() < 2 {
        return;
    }
    if !densify_lonlat {
        for &(lo, la) in ring {
            visit(lo, la);
        }
        return;
    }
    let max_step_deg = if total_vertices_hint > 2048 {
        0.1
    } else {
        0.01
    };
    for i in 0..ring.len() {
        let (x0, y0) = ring[i];
        visit(x0, y0);
        if i + 1 < ring.len() || close_ring {
            let (x1, y1) = ring[(i + 1) % ring.len()];
            let dist = (x1 - x0).hypot(y1 - y0);
            if dist > max_step_deg {
                let segs = ((dist / max_step_deg).ceil() as usize).clamp(1, 64);
                for k in 1..segs {
                    let t = k as f64 / segs as f64;
                    visit(x0 + t * (x1 - x0), y0 + t * (y1 - y0));
                }
            }
        }
    }
}

/// Bounding box of the finite points, in `[min_x, min_y, max_x, max_y]` order.
pub fn finite_points_bounds<'a>(
    points: impl IntoIterator<Item = &'a (f64, f64)>,
) -> Option<[f64; 4]> {
    let mut b = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    let mut any = false;
    for &(x, y) in points {
        if x.is_finite() && y.is_finite() {
            any = true;
            b[0] = b[0].min(x);
            b[1] = b[1].min(y);
            b[2] = b[2].max(x);
            b[3] = b[3].max(y);
        }
    }
    any.then_some(b)
}

/// Signed planar shoelace area, implicitly closing the ring. Counterclockwise rings are positive.
#[inline]
pub fn ring_signed_area(ring: &[(f64, f64)]) -> f64 {
    if ring.len() < 3 {
        return 0.0;
    }
    let (ox, oy) = ring[0];
    0.5 * ring[1..]
        .windows(2)
        .map(|edge| {
            let (ax, ay) = edge[0];
            let (bx, by) = edge[1];
            (ax - ox) * (by - oy) - (bx - ox) * (ay - oy)
        })
        .sum::<f64>()
}
