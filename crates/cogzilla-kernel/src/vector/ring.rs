//! Ring geometry helpers: signed shoelace areas, GeoJSON (Y-up) ring orientation, and a
//! Sutherland-Hodgman rectangle clipper.
//!
//! Vendored from `isoline` 0.0 (`isoline::mvt`), which no longer exports them.

/// Signed `2 * area` in integer coordinates via the shoelace formula:
/// `> 0` is CW in Y-down screen space (`0..4096`), `< 0` is CCW in Y-down screen space.
#[inline]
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

/// Signed `2 * area` in floating-point coordinates via the shoelace formula.
#[inline]
pub fn shoelace_2x_f64(ring: &[[f64; 2]]) -> f64 {
    let n = ring.len();
    if n < 3 {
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

/// Orient a closed ring (`first == last` or open) for RFC 7946 GeoJSON (Y-up coordinate space):
/// `is_exterior == true` -> CCW (`area > 0`), `is_exterior == false` (hole) -> CW (`area < 0`).
pub fn orient_ring_y_up(ring: &mut [[f64; 2]], is_exterior: bool) {
    if ring.len() < 4 {
        return;
    }
    let open_len = if ring.first() == ring.last() {
        ring.len() - 1
    } else {
        ring.len()
    };
    let area2 = shoelace_2x_f64(&ring[..open_len]);
    let flip = if is_exterior {
        area2 < 0.0
    } else {
        area2 > 0.0
    };
    if flip {
        ring.reverse();
    }
}

#[derive(Clone, Copy)]
enum ClipEdge {
    Left(f64),
    Right(f64),
    Top(f64),
    Bottom(f64),
}

impl ClipEdge {
    #[inline]
    fn inside(self, p: [f64; 2]) -> bool {
        match self {
            Self::Left(x) => p[0] >= x,
            Self::Right(x) => p[0] <= x,
            Self::Top(y) => p[1] >= y,
            Self::Bottom(y) => p[1] <= y,
        }
    }

    #[inline]
    fn intersect(self, a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
        match self {
            Self::Left(x) | Self::Right(x) => {
                let dx = b[0] - a[0];
                let t = if dx.abs() <= 1e-30 {
                    0.5
                } else {
                    ((x - a[0]) / dx).clamp(0.0, 1.0)
                };
                [x, a[1] + t * (b[1] - a[1])]
            }
            Self::Top(y) | Self::Bottom(y) => {
                let dy = b[1] - a[1];
                let t = if dy.abs() <= 1e-30 {
                    0.5
                } else {
                    ((y - a[1]) / dy).clamp(0.0, 1.0)
                };
                [a[0] + t * (b[0] - a[0]), y]
            }
        }
    }
}

/// Sutherland-Hodgman polygon ring clipper against `[min_x, min_y, max_x, max_y]`.
/// Returns an open ring (without duplicate closing vertex), or empty if clipped away.
pub fn sutherland_hodgman_clip_ring(
    ring: &[[f64; 2]],
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
) -> Vec<[f64; 2]> {
    let open_len = if ring.len() >= 2 && ring.first() == ring.last() {
        ring.len() - 1
    } else {
        ring.len()
    };
    if open_len < 3 {
        return Vec::new();
    }
    let mut output: Vec<[f64; 2]> = ring[..open_len].to_vec();
    for edge in [
        ClipEdge::Left(min_x),
        ClipEdge::Right(max_x),
        ClipEdge::Top(min_y),
        ClipEdge::Bottom(max_y),
    ] {
        if output.len() < 3 {
            return Vec::new();
        }
        let input = std::mem::take(&mut output);
        let Some(&last) = input.last() else {
            return Vec::new();
        };
        let mut prev = last;
        let mut prev_in = edge.inside(prev);
        for &curr in &input {
            let curr_in = edge.inside(curr);
            if curr_in {
                if !prev_in {
                    output.push(edge.intersect(prev, curr));
                }
                output.push(curr);
            } else if prev_in {
                output.push(edge.intersect(prev, curr));
            }
            prev = curr;
            prev_in = curr_in;
        }
    }
    output
}
