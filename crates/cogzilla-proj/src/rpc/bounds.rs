//! Conservative fixed-height RPC footprint bounds.
use super::{INVERSE_ITERS, INVERSE_PIXEL_TOL, MAX_STEP, RpcModel, eval_rpc00b_basis};
use crate::{Bounds, zoom::walk_edge_bounds};

// Bound one RPC polynomial on boxes within a single horizontal quadrant.
struct HeightPolynomial {
    coeff: [f64; 10],
    roundoff: f64,
}

impl HeightPolynomial {
    fn new(c: &[f64; 20], h: f64, max_basis: &[f64; 20]) -> Self {
        // Substitution leaves ten horizontal monomials. Bound roundoff against
        // the original terms, including cancellation between different powers of H.
        let magnitude: f64 = c.iter().zip(max_basis).map(|(c, b)| c.abs() * b).sum();
        Self {
            coeff: [
                c[0] + h * (c[3] + h * (c[9] + h * c[19])),
                c[1] + h * (c[5] + h * c[13]),
                c[2] + h * (c[6] + h * c[16]),
                c[4] + h * c[10],
                c[7] + h * c[17],
                c[8] + h * c[18],
                c[11],
                c[12],
                c[14],
                c[15],
            ],
            roundoff: 64.0 * f64::EPSILON * magnitude,
        }
    }

    fn range(&self, near: &[f64; 10], far: &[f64; 10]) -> (f64, f64) {
        let (mut lo, mut hi) = (0.0, 0.0);
        for i in 0..10 {
            let a = self.coeff[i] * near[i];
            let b = self.coeff[i] * far[i];
            lo += a.min(b);
            hi += a.max(b);
        }
        (lo - self.roundoff, hi + self.roundoff)
    }
}

fn horizontal_basis(l: f64, p: f64) -> [f64; 10] {
    [
        1.0,
        l,
        p,
        l * p,
        l * l,
        p * p,
        l * l * l,
        l * p * p,
        l * l * p,
        p * p * p,
    ]
}

fn ratio_misses((n0, n1): (f64, f64), (d0, d1): (f64, f64), (lo, hi): (f64, f64)) -> bool {
    if d0 <= 0.0 && d1 >= 0.0 {
        return false;
    }
    let q = [n0 / d0, n0 / d1, n1 / d0, n1 / d1];
    q.iter().all(|&x| x < lo) || q.iter().all(|&x| x > hi)
}

impl RpcModel {
    /// Enclose the fixed-height footprint as `[west, south, east, north]` in WGS84 degrees.
    /// Edge samples seed the bounds. Forward polynomial ranges enclose extrema between
    /// samples, retaining the entire candidate region if refinement exhausts its budget.
    pub fn wgs84_bounds(&self, width: u32, height: u32, height_m: f64) -> [f64; 4] {
        let c = &self.coeffs;
        let h = (height_m - c.height_off) / c.height_scale;
        let w = f64::from(width.max(1));
        let rows = f64::from(height.max(1));
        // Edge samples seed the envelope. Work in degrees relative to the offsets
        // so a continuous footprint across the antimeridian stays continuous.
        let acc = walk_edge_bounds(w, rows, 16, 180.0, |x, y| {
            let (s, r) = self.corner_to_rpc_samp_line(x, y);
            let (lon, lat) = self.inverse_pixel_h(s, r, height_m);
            Some((crate::wrap_degrees(lon - c.long_off), lat - c.lat_off))
        });
        if !acc.is_valid() {
            return [-180.0, -90.0, 180.0, 90.0];
        }
        let seed = Bounds::from_array(acc.bounds());
        let pixels = 32.0 * w.min(rows);
        let pad_x = (seed.width() / pixels).max(1e-12);
        let pad_y = (seed.height() / pixels).max(1e-12);
        let mut bounds = seed.expand(pad_x, pad_y);
        let (s0, r0) = self.corner_to_rpc_samp_line(0.0, 0.0);
        let (s1, r1) = self.corner_to_rpc_samp_line(w, rows);
        let image_range = |lo, hi, off, scale| {
            let a: f64 = (lo - INVERSE_PIXEL_TOL - off) / scale;
            let b: f64 = (hi + INVERSE_PIXEL_TOL - off) / scale;
            (a.min(b), a.max(b))
        };
        let samp = image_range(s0, s1, c.samp_off, c.samp_scale);
        let line = image_range(r0, r1, c.line_off, c.line_scale);

        // All returned inverses are within this many normalized units of their
        // starting ground offset, including the bounded step to the alternate seed.
        let reach = INVERSE_ITERS as f64 * MAX_STEP;
        let dx = (reach * c.long_scale.abs()).min(180.0);
        let dy = (reach * c.lat_scale.abs()).min(90.0 + c.lat_off.abs());
        let max_basis = eval_rpc00b_basis(reach, reach, h.abs());
        let at_height = |coeff| HeightPolynomial::new(coeff, h, &max_basis);
        let (sn, sd) = (at_height(&c.samp_num_coeff), at_height(&c.samp_den_coeff));
        let (ln, ld) = (at_height(&c.line_num_coeff), at_height(&c.line_den_coeff));
        for x in [-dx, dx] {
            for y in [-dy, dy] {
                // Search only outside the already enclosed rectangle. Split at its
                // sides first so straight edges can be certified in a single test.
                let cut_x =
                    if x < 0.0 { bounds.min_x } else { bounds.max_x }.clamp(x.min(0.0), x.max(0.0));
                let cut_y =
                    if y < 0.0 { bounds.min_y } else { bounds.max_y }.clamp(y.min(0.0), y.max(0.0));
                let mut pending = vec![
                    (0.0, 0.0, cut_x, cut_y),
                    (cut_x, 0.0, x, cut_y),
                    (0.0, cut_y, cut_x, y),
                    (cut_x, cut_y, x, y),
                ];
                let mut splits = 0;
                while let Some((x0, y0, x1, y1)) = pending.pop() {
                    if bounds.contains(x0, y0) && bounds.contains(x1, y1) {
                        continue;
                    }
                    // In one quadrant each RPC monomial takes its extrema at the
                    // near and far corners. Interval evaluation thus also covers
                    // unsampled stationary points and cells containing a pole.
                    let near = horizontal_basis(x0 / c.long_scale, y0 / c.lat_scale);
                    let far = horizontal_basis(x1 / c.long_scale, y1 / c.lat_scale);
                    if ratio_misses(sn.range(&near, &far), sd.range(&near, &far), samp)
                        || ratio_misses(ln.range(&near, &far), ld.range(&near, &far), line)
                    {
                        continue;
                    }
                    let width = (x1 - x0).abs() / pad_x;
                    let height = (y1 - y0).abs() / pad_y;
                    // Bound metadata work for ill-conditioned models. Every
                    // unresolved box is included whole when subdivision stops.
                    if width.max(height) <= 1.0 || splits >= 4096 {
                        bounds = bounds.union(Bounds::new(
                            x0.min(x1),
                            y0.min(y1),
                            x0.max(x1),
                            y0.max(y1),
                        ));
                    } else if width > height {
                        let xm = x0.midpoint(x1);
                        pending.extend([(xm, y0, x1, y1), (x0, y0, xm, y1)]);
                        splits += 1;
                    } else {
                        let ym = y0.midpoint(y1);
                        pending.extend([(x0, ym, x1, y1), (x0, y0, x1, ym)]);
                        splits += 1;
                    }
                }
            }
        }
        let mut w = crate::wrap_degrees(bounds.min_x + c.long_off);
        let mut e = crate::wrap_degrees(bounds.max_x + c.long_off);
        if w > e || bounds.width() >= 360.0 {
            (w, e) = (-180.0, 180.0);
        }
        [
            w,
            (bounds.min_y + c.lat_off).max(-90.0),
            e,
            (bounds.max_y + c.lat_off).min(90.0),
        ]
    }
}
