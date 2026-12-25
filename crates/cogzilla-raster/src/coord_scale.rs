//! Source-pixel footprint estimators shared by the CPU kernel and the GPU batcher, so both
//! decide GDAL widened-kernel dispatch from bit-identical scales.

/// Control grid dimension: `17x17` points = `16x16` bilinear cells across any tile.
pub const GRID_DIM: usize = 17;

/// GDAL's kernel scale for one axis, in source pixels per output pixel (`>= 1`). Like the GDAL
/// warper, a factor within 0.05 of a whole number snaps to it, so a near-1:1 request keeps the
/// fixed kernel (and its fast paths).
#[inline]
pub fn gdal_kernel_scale(s: f32) -> f32 {
    if !s.is_finite() || s <= 1.0 {
        return 1.0;
    }
    let r = s.round();
    if (s - r).abs() < 0.05 { r } else { s }
}

#[inline(always)]
fn usable_scale(s: f32) -> f32 {
    if s.is_finite() && s > 1e-4 { s } else { 1.0 }
}

/// Coordinate scale of separable axes `u` (columns) x `v` (rows).
#[inline]
pub fn separable_coord_scale(u: &[f32], v: &[f32]) -> (f32, f32) {
    let span = |c: &[f32]| match (c.first(), c.last()) {
        (Some(a), Some(b)) => (b - a).abs() / (c.len().saturating_sub(1)).max(1) as f32,
        _ => 1.0,
    };
    (usable_scale(span(u)), usable_scale(span(v)))
}

/// Source pixels per output pixel along one separable axis, measured at each output pixel.
///
/// Latitude rows are not evenly spaced in Mercator output, and a footprint edge displaced by a
/// fraction of a source pixel visibly changes a partly covered pixel. Convolution kernels keep
/// the one tile-wide scale of [`separable_coord_scale`], like GDAL's.
#[derive(Debug, Clone)]
pub struct AxisScale<'a> {
    mean: f32,
    /// Empty when the spacing is uniform to within `f32` rounding, or not monotone (a longitude seam).
    coords: &'a [f32],
    /// Bits of the last coordinate looked up and its scale: a row shares one `v`.
    last: std::cell::Cell<(u32, f32)>,
}

impl<'a> AxisScale<'a> {
    pub fn new(coords: &'a [f32]) -> Self {
        let n = coords.len();
        let mut uneven = false;
        let mut mean = 1.0;
        if n >= 3 {
            let (first, end) = (coords[0], coords[n - 1]);
            mean = (end - first).abs() / (n - 1) as f32;
            // Steps of a uniform axis differ by a few ULPs. Using them would only add noise.
            let tol = 8.0 * f32::EPSILON * first.abs().max(end.abs());
            let ascending = end > first;
            let monotone = (end - first).is_finite()
                && first != end
                && coords
                    .windows(2)
                    .all(|w| if ascending { w[1] > w[0] } else { w[1] < w[0] });
            if monotone {
                uneven = (0..n).any(|i| (axis_step(coords, i) - mean).abs() > tol);
            } else {
                // A periodic seam (e.g. antimeridian wrap) flips sign at one jump; average the
                // consistent adjacent steps rather than letting endpoint subtraction collapse.
                let (mut pos_sum, mut pos_cnt, mut neg_sum, mut neg_cnt) =
                    (0.0f64, 0u32, 0.0f64, 0u32);
                for w in coords.windows(2) {
                    let d = f64::from(w[1]) - f64::from(w[0]);
                    if d.is_finite() && d != 0.0 {
                        if d > 0.0 {
                            pos_sum += d;
                            pos_cnt += 1;
                        } else {
                            neg_sum += -d;
                            neg_cnt += 1;
                        }
                    }
                }
                if pos_cnt.min(neg_cnt) == 1 && pos_cnt.max(neg_cnt) >= 1 {
                    mean = if pos_cnt > neg_cnt {
                        (pos_sum / f64::from(pos_cnt)) as f32
                    } else {
                        (neg_sum / f64::from(neg_cnt)) as f32
                    };
                }
            }
        } else if n == 2 {
            mean = (coords[1] - coords[0]).abs();
        }
        Self {
            mean: usable_scale(mean),
            coords: if uneven { coords } else { &[] },
            last: std::cell::Cell::new((f32::NAN.to_bits(), 1.0)),
        }
    }

    /// Scale at the output pixel with source coordinate `c`, or at the nearest one.
    #[inline]
    pub fn at(&self, c: f32) -> f32 {
        if self.coords.is_empty() {
            return self.mean;
        }
        let (key, scale) = self.last.get();
        if key == c.to_bits() {
            return scale;
        }
        self.look_up(c)
    }

    #[inline(never)]
    fn look_up(&self, c: f32) -> f32 {
        let coords = self.coords;
        let last = coords.len() - 1;
        let ascending = coords[last] > coords[0];
        let i = coords.partition_point(|&x| if ascending { x < c } else { x > c });
        let scale = usable_scale(axis_step(coords, i.min(last)));
        self.last.set((c.to_bits(), scale));
        scale
    }

    /// Largest scale at either end, which bounds how far footprints reach past the outer centres.
    pub fn at_ends(&self) -> f32 {
        match (self.coords.first(), self.coords.last()) {
            (Some(&a), Some(&b)) => self.at(a).max(self.at(b)),
            _ => self.mean,
        }
    }
}

/// Central difference at `i`, or its second-order one-sided form at the ends. `c.len() >= 3`.
fn axis_step(c: &[f32], i: usize) -> f32 {
    let end = c.len() - 1;
    let (near, next) = if i == 0 {
        (c[1] - c[0], c[2] - c[1])
    } else if i >= end {
        (c[end] - c[end - 1], c[end - 1] - c[end - 2])
    } else {
        return (c[i + 1] - c[i - 1]).abs() * 0.5;
    };
    let (near, next) = (near.abs(), next.abs());
    // Irregular axes can make the extrapolation meaningless, so keep it near the edge step.
    (1.5 * near - 0.5 * next).clamp(0.5 * near, 2.0 * near)
}

/// Coordinate scale of a `GRID_DIM` x `GRID_DIM` warp grid over a `dst_w` x `dst_h` output.
///
/// `f64` knots are narrowed first, so the CPU and the GPU take the same steps.
pub fn grid_coord_scale<K: Copy + Into<f64>>(
    grid_u: &[K],
    grid_v: &[K],
    dst_w: usize,
    dst_h: usize,
) -> (f32, f32) {
    let mid = (GRID_DIM - 1) / 2;
    let i00 = mid * GRID_DIM + mid;
    let i10 = i00 + 1;
    let i01 = (mid + 1) * GRID_DIM + mid;
    let cell_x = dst_w.max(1) as f32 / (GRID_DIM - 1) as f32;
    let cell_y = dst_h.max(1) as f32 / (GRID_DIM - 1) as f32;
    let scale = |coords: &[K]| {
        let at = |i: usize| coords[i].into() as f32;
        let dx = (at(i10) - at(i00)) / cell_x;
        let dy = (at(i01) - at(i00)) / cell_y;
        usable_scale(dx.hypot(dy))
    };
    (scale(grid_u), scale(grid_v))
}

/// Coordinate scale of dense row-major `w` x `h` coordinate maps: the first pixel step found
/// with finite, non-degenerate neighbours (centre first, then a coarse and a full scan).
pub fn exact_coord_scale(u: &[f32], v: &[f32], w: usize, h: usize) -> (f32, f32) {
    if w == 0 || h == 0 || u.len().min(v.len()) < w.saturating_mul(h) {
        return (1.0, 1.0);
    }
    let probe = |py: usize, px: usize| -> Option<(f32, f32)> {
        let i00 = py * w + px;
        let i10 = i00 + usize::from(w > 1);
        let i01 = if h > 1 { i00 + w } else { i00 };
        let scale = |c: &[f32]| (c[i10] - c[i00]).hypot(c[i01] - c[i00]);
        let (sx, sy) = (scale(u), scale(v));
        let step = if w == 1 || h == 1 {
            sx.max(sy)
        } else {
            sx.min(sy)
        };
        (sx.is_finite() && sy.is_finite() && step > 1e-4)
            .then(|| (usable_scale(sx), usable_scale(sy)))
    };
    let nx = (w - 1).max(1);
    let ny = (h - 1).max(1);
    if let Some(s) = probe((h / 2).min(ny - 1), (w / 2).min(nx - 1)) {
        return s;
    }
    let (step_y, step_x) = ((h / 16).max(1), (w / 16).max(1));
    for py in (0..ny).step_by(step_y) {
        for px in (0..nx).step_by(step_x) {
            if let Some(s) = probe(py, px) {
                return s;
            }
        }
    }
    for py in 0..ny {
        for px in 0..nx {
            if let Some(s) = probe(py, px) {
                return s;
            }
        }
    }
    (1.0, 1.0)
}

#[cfg(test)]
mod tests;
