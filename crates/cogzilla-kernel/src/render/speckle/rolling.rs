//! Causal summed-area tables for the rectangular Lee and Gamma-MAP windows.
//! The first finite sample anchors both render paths. Coordinates are relative
//! to the oldest live row, while prefix sums continue across ring rotations.

use super::{SpeckleAlgorithm, eval_speckle_pixel};
use std::collections::VecDeque;

#[derive(Debug, Default, Clone, Copy)]
struct Prefix {
    sum: f64,
    square: f64,
    count: u64,
}

#[derive(Debug)]
pub(in crate::render) struct RollingSpeckle {
    alg: SpeckleAlgorithm,
    anchor: Option<f64>,
    samples: VecDeque<Vec<f32>>,
    // One more prefix than sample row, including the exclusive top edge.
    prefixes: VecDeque<Vec<Prefix>>,
}

impl RollingSpeckle {
    pub(in crate::render) fn new(width: usize, alg: SpeckleAlgorithm) -> Self {
        Self {
            alg,
            anchor: None,
            samples: VecDeque::new(),
            prefixes: VecDeque::from([vec![Prefix::default(); width + 1]]),
        }
    }

    pub(in crate::render) fn push(&mut self, row: &[f32]) {
        let full = self.samples.len() == usize::from(self.alg.window());
        if full {
            self.samples.rotate_left(1);
        } else {
            self.samples.push_back(Vec::with_capacity(row.len()));
        }
        let last = self.samples.len() - 1;
        self.samples[last].clear();
        self.samples[last].extend_from_slice(row);

        let mut prefix = if full {
            self.prefixes.pop_front().unwrap_or_default()
        } else {
            Vec::new()
        };
        prefix.resize(row.len() + 1, Prefix::default());
        let above = &self.prefixes[self.prefixes.len() - 1];
        let mut running = Prefix::default();
        for (x, &value) in row.iter().enumerate() {
            if value.is_finite() {
                let value = f64::from(value);
                let d = value - *self.anchor.get_or_insert(value);
                running.sum += d;
                running.square += d * d;
                running.count += 1;
            }
            let p = above[x + 1];
            prefix[x + 1] = Prefix {
                sum: p.sum + running.sum,
                square: p.square + running.square,
                count: p.count + running.count,
            };
        }
        self.prefixes.push_back(prefix);
    }

    /// Filter one row, identified by its distance from the most recent input.
    pub(in crate::render) fn render(
        &self,
        lag: usize,
        cols: std::ops::Range<usize>,
        mut emit: impl FnMut(usize, f32),
    ) {
        let r = self.alg.halo_pixels();
        let y = self.samples.len() - 1 - lag;
        let y0 = y.saturating_sub(r);
        let y1 = (y + r + 1).min(self.samples.len());
        let center = &self.samples[y];
        for x in cols {
            let z = f64::from(center[x]);
            let x0 = x.saturating_sub(r);
            let x1 = (x + r + 1).min(center.len());
            let (a, b) = (self.prefixes[y0][x0], self.prefixes[y0][x1]);
            let (c, d) = (self.prefixes[y1][x0], self.prefixes[y1][x1]);
            let n = ((d.count - b.count) - (c.count - a.count)) as u32;
            let mut s = d.sum + a.sum - c.sum - b.sum;
            let mut q = d.square + a.square - c.square - b.square;
            let mut anchor = self.anchor.unwrap_or(0.0);
            // Same cancellation guard as the f64 SAT filter. Recompute just
            // this rectangle around its center when differencing lost precision.
            if n > 1
                && z.is_finite()
                && d.square > 0.0
                && q - s * (s / f64::from(n)) <= 1e-8 * d.square
            {
                anchor = z;
                s = 0.0;
                q = 0.0;
                for row in self.samples.range(y0..y1) {
                    for &v in &row[x0..x1] {
                        if v.is_finite() {
                            let delta = f64::from(v) - z;
                            s += delta;
                            q += delta * delta;
                        }
                    }
                }
            }
            emit(x, eval_speckle_pixel(z, s, q, n, anchor, self.alg) as f32);
        }
    }
}

pub(super) fn filter(
    plane: &[f32],
    width: usize,
    height: usize,
    border: usize,
    alg: SpeckleAlgorithm,
    out: &mut [f32],
) {
    let mut filter = RollingSpeckle::new(width, alg);
    let r = alg.halo_pixels();
    let mut next = border;
    for (y, row) in plane.chunks_exact(width).take(height).enumerate() {
        filter.push(row);
        if y >= next + r && next < height - border {
            filter.render(y - next, border..width - border, |x, v| {
                out[(next - border) * (width - 2 * border) + (x - border)] = v
            });
            next += 1;
        }
    }
    for y in next..height - border {
        filter.render(height - 1 - y, border..width - border, |x, v| {
            out[(y - border) * (width - 2 * border) + (x - border)] = v
        });
    }
}
