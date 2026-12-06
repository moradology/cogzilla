//! Fixed-height bounds of the inverse-projected image footprint.
use super::RpcModel;
use crate::{Bounds, zoom::EdgeBoundsAcc};

// Refine where an edge bends enough to affect the envelope. Reuse both endpoint
// inverses when splitting, and only contribute points returned by the inverse.
fn refine_edge(
    sample: &impl Fn(f64) -> (f64, f64),
    interval: std::ops::Range<f64>,
    a: (f64, f64),
    b: (f64, f64),
    pad: (f64, f64),
    depth: u8,
    acc: &mut EdgeBoundsAcc,
) {
    let t = interval.start.midpoint(interval.end);
    let m = sample(t);
    acc.push_point(Some(m));
    let needs_refinement = |a: f64, m: f64, b: f64, lo: f64, hi: f64, pad: f64| {
        if !(a.is_finite() && m.is_finite() && b.is_finite()) {
            // Follow the transition to a failed inverse.
            return a.is_finite() || m.is_finite() || b.is_finite();
        }
        let bend = (m - a.midpoint(b)).abs();
        bend > pad && (a.min(m).min(b) - bend < lo || a.max(m).max(b) + bend > hi)
    };
    if depth > 0
        && (needs_refinement(a.0, m.0, b.0, acc.min_x, acc.max_x, pad.0)
            || needs_refinement(a.1, m.1, b.1, acc.min_y, acc.max_y, pad.1))
    {
        refine_edge(sample, interval.start..t, a, m, pad, depth - 1, acc);
        refine_edge(sample, t..interval.end, m, b, pad, depth - 1, acc);
    }
}

impl RpcModel {
    /// Estimate the fixed-height footprint as `[west, south, east, north]` in WGS84 degrees.
    /// Sample the image interior and refine its four edges on the branch selected by the inverse.
    pub fn wgs84_bounds(&self, width: u32, height: u32, height_m: f64) -> [f64; 4] {
        let w = f64::from(width.max(1));
        let h = f64::from(height.max(1));
        let project = |x: f64, y: f64| {
            let (s, r) = self.corner_to_rpc_samp_line(x, y);
            let (lon, lat) = self.inverse_pixel_h(s, r, height_m);
            // Keep longitudes continuous around the sensor offset until the final wrap.
            (crate::wrap_degrees(lon - self.coeffs.long_off), lat)
        };
        let mut acc = EdgeBoundsAcc::new(180.0);
        for y in 1..4 {
            for x in 1..4 {
                acc.push_point(Some(project(
                    w * f64::from(x) / 4.0,
                    h * f64::from(y) / 4.0,
                )));
            }
        }

        // Use the same subpixel margin to stop refining and to pad the final bounds.
        let pixels = 32.0 * w.min(h);
        let margin = |span: f64| (span / pixels).max(1e-12);
        const SEGMENTS: usize = 8;
        for edge in 0..4 {
            let sample = |t| match edge {
                0 => project(t * w, 0.0),
                1 => project(t * w, h),
                2 => project(0.0, t * h),
                _ => project(w, t * h),
            };
            let at = |i: usize| i as f64 / SEGMENTS as f64;
            let points: [_; SEGMENTS + 1] = std::array::from_fn(|i| {
                let point = sample(at(i));
                acc.push_point(Some(point));
                point
            });
            let pad = (margin(acc.max_x - acc.min_x), margin(acc.max_y - acc.min_y));
            for i in 0..SEGMENTS {
                refine_edge(
                    &sample,
                    at(i)..at(i + 1),
                    points[i],
                    points[i + 1],
                    pad,
                    10,
                    &mut acc,
                );
            }
        }
        if !acc.is_valid() {
            return [-180.0, -90.0, 180.0, 90.0];
        }
        let bounds = Bounds::from_array(acc.bounds());
        let bounds = bounds.expand(margin(bounds.width()), margin(bounds.height()));
        let mut west = crate::wrap_degrees(bounds.min_x + self.coeffs.long_off);
        let mut east = crate::wrap_degrees(bounds.max_x + self.coeffs.long_off);
        if west > east || bounds.width() >= 360.0 {
            (west, east) = (-180.0, 180.0);
        }
        [west, bounds.min_y.max(-90.0), east, bounds.max_y.min(90.0)]
    }
}
