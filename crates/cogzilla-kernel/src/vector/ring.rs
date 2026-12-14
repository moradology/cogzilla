//! Ring geometry helpers: shoelace areas, y-up orientation, and rectangle clipping (delegated to
//! [`isoline::clip_ring`]).

/// Twice the signed shoelace area of an `f64` ring (open or closed), computed relative to the first
/// vertex to limit cancellation. Positive for counter-clockwise rings in a y-up frame.
pub fn shoelace_2x_f64(ring: &[[f64; 2]]) -> f64 {
    if ring.len() < 3 {
        return 0.0;
    }
    let [x, y] = ring[0];
    ring[1..]
        .windows(2)
        .map(|edge| {
            let [a, b] = edge[0];
            let [c, d] = edge[1];
            (a - x) * (d - y) - (c - x) * (b - y)
        })
        .sum()
}

/// Twice the signed shoelace area of an open integer ring.
pub fn shoelace_2x_i64(ring: &[[i32; 2]]) -> i64 {
    let n = ring.len();
    if n < 3 {
        return 0;
    }
    let mut sum = 0i64;
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        sum += i64::from(a[0]) * i64::from(b[1]) - i64::from(b[0]) * i64::from(a[1]);
    }
    sum
}

/// Orient a closed `f64` ring in a y-up frame: counter-clockwise for exteriors, clockwise for holes.
pub fn orient_ring_y_up(ring: &mut [[f64; 2]], is_exterior: bool) {
    if ring.len() < 4 {
        return;
    }
    let open_len = if ring.first() == ring.last() {
        ring.len() - 1
    } else {
        ring.len()
    };
    let area = shoelace_2x_f64(&ring[..open_len]);
    let flip = if is_exterior { area < 0.0 } else { area > 0.0 };
    if flip {
        ring.reverse();
    }
}

/// Clip a ring to the axis-aligned rectangle `[min_x, max_x] x [min_y, max_y]`
/// (Sutherland-Hodgman). Returns an open ring, or an empty `Vec` if nothing remains.
pub fn sutherland_hodgman_clip_ring(
    ring: &[[f64; 2]],
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
) -> Vec<[f64; 2]> {
    isoline::clip_ring(ring, [min_x, min_y, max_x, max_y])
}
