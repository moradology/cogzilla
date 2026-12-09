//! Bounded summed-area tables for streaming Lee and Gamma-MAP windows.

use super::SpeckleAlgorithm;
use crate::bandmath::fast_db_from_power;
use std::collections::VecDeque;

#[derive(Debug, Default, Clone, Copy)]
struct Prefix {
    sum: f64,
    square: f64,
    abs: f64,
    count: u64,
}

#[derive(Debug)]
pub(in crate::render) struct RollingSpeckle {
    alg: SpeckleAlgorithm,
    anchor: Option<f64>,
    rotations: usize,
    samples: VecDeque<Vec<f32>>,
    // One more prefix than sample row, including the exclusive top edge.
    prefixes: VecDeque<Vec<Prefix>>,
}

impl RollingSpeckle {
    pub(in crate::render) fn new(width: usize, alg: SpeckleAlgorithm) -> Self {
        Self {
            alg,
            anchor: None,
            rotations: 0,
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
        Self::extend_prefix(&mut self.anchor, row, above, &mut prefix);
        self.prefixes.push_back(prefix);
        if full {
            self.rotations += 1;
            if self.rotations == self.samples.len() {
                // Rebuild once per ring turnover: amortized O(width) per push.
                // No prefix or anchor can accumulate the history of a tall tile.
                self.rotations = 0;
                self.anchor = None;
                let (top, prefixes) = self.prefixes.make_contiguous().split_at_mut(1);
                let mut above = &mut top[0];
                above.fill(Prefix::default());
                for (row, prefix) in self.samples.iter().zip(prefixes) {
                    Self::extend_prefix(&mut self.anchor, row, above, prefix);
                    above = prefix;
                }
            }
        }
    }

    fn extend_prefix(
        anchor: &mut Option<f64>,
        row: &[f32],
        above: &[Prefix],
        prefix: &mut [Prefix],
    ) {
        let mut running = Prefix::default();
        for (x, &value) in row.iter().enumerate() {
            if value.is_finite() {
                let value = f64::from(value);
                let d = value - *anchor.get_or_insert(value);
                running.sum += d;
                running.abs += d.abs();
                running.square += d * d;
                running.count += 1;
            }
            let p = above[x + 1];
            prefix[x + 1] = Prefix {
                sum: p.sum + running.sum,
                abs: p.abs + running.abs,
                square: p.square + running.square,
                count: p.count + running.count,
            };
        }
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
            let nf = f64::from(n);
            let shifted_abs = (d.abs - b.abs) - (c.abs - a.abs);
            let total = anchor * nf + s;
            let mean_cancellation = (shifted_abs > 0.0 && s.abs() < 1e-6 * shifted_abs)
                || total.abs() < 1e-6 * (anchor.abs() * nf + shifted_abs)
                || shifted_abs < 1e-8 * d.abs;
            if n > 1
                && z.is_finite()
                && (mean_cancellation || (d.square > 0.0 && q - s * (s / nf) <= 1e-8 * d.square))
            {
                let values = self
                    .samples
                    .range(y0..y1)
                    .flat_map(|row| row[x0..x1].iter().copied())
                    .filter(|v| v.is_finite())
                    .map(f64::from);
                // Compensated raw sum retains small residuals between opposite outliers.
                let mut sum = 0.0_f64;
                let mut correction = 0.0;
                for v in values.clone() {
                    let next = sum + v;
                    correction += if sum.abs() >= v.abs() {
                        (sum - next) + v
                    } else {
                        (v - next) + sum
                    };
                    sum = next;
                }
                anchor = (sum + correction) / nf;
                s = 0.0;
                q = values.map(|v| (v - anchor) * (v - anchor)).sum();
            }
            let filtered = if !z.is_finite() {
                f64::NAN
            } else if n < 2 {
                if self.alg.to_db() {
                    f64::from(fast_db_from_power(z as f32))
                } else {
                    z
                }
            } else {
                let shift = s / nf;
                filter_pixel(z, anchor + shift, ((q - s * shift) / nf).max(0.0), self.alg)
            };
            emit(x, filtered as f32);
        }
    }
}

fn filter_pixel(z: f64, mu: f64, var: f64, alg: SpeckleAlgorithm) -> f64 {
    let filtered = if mu <= 0.0 || var == 0.0 {
        // Homogeneous calm-water / zero-backscatter / negative thermal-noise region:
        // preserve local mean when positive, leaving noise-floor subtraction valid without NaNs.
        if mu > 0.0 || z <= 0.0 { mu } else { z }
    } else {
        let looks = f64::from(alg.looks());
        let cu2 = 1.0 / looks;
        let ci2 = var / (mu * mu);
        match alg {
            SpeckleAlgorithm::Lee { .. } | SpeckleAlgorithm::RefinedLee { .. } => {
                let w = ((1.0 - cu2 / ci2) / (1.0 + cu2)).clamp(0.0, 1.0);
                mu + w * (z - mu)
            }
            SpeckleAlgorithm::GammaMap { .. } => {
                let cmax2 = 2.0 * cu2;
                if ci2 <= cu2 {
                    mu
                } else if ci2 >= cmax2 {
                    z
                } else if z <= 0.0 {
                    mu
                } else {
                    let alpha = (1.0 + cu2) / (ci2 - cu2);
                    let b = alpha - looks - 1.0;
                    let disc = (b * b * mu * mu + 4.0 * alpha * looks * mu * z).max(0.0);
                    (b * mu + disc.sqrt()) / (2.0 * alpha)
                }
            }
        }
    };

    if alg.to_db() {
        fast_db_from_power(filtered as f32) as f64
    } else {
        filtered
    }
}
