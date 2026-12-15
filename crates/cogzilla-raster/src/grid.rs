//! Bilinear control-grid evaluation shared by square tiles and rectangular bbox renders.
pub use crate::coord_scale::GRID_DIM;

pub const GRID_CELLS: usize = GRID_DIM - 1;
pub type Knots = [f32; GRID_DIM * GRID_DIM];

/// Cell and local fraction for a pixel index `i < n`. Keep the quotient integer
/// until after extracting the remainder, as in common_eval_uv.wgsl.
#[inline]
pub fn grid_axis(i: usize, n: usize) -> (usize, f64) {
    assert!(i < n);
    let scaled = i as u128 * GRID_CELLS as u128;
    let cell = ((scaled / n as u128) as usize).min(GRID_CELLS - 1);
    let rem = scaled - cell as u128 * n as u128;
    (cell, rem as f64 / n as f64)
}

// Interpolate down both sides first. The horizontal step is monotone for
// fixed endpoints, even with f32 rounding.
#[derive(Clone, Copy)]
struct Segment {
    u: f32,
    v: f32,
    du: f32,
    dv: f32,
}

impl Segment {
    #[inline]
    fn new(u: &Knots, v: &Knots, gx: usize, (gy, fy): (usize, f64)) -> Self {
        let i = gy * GRID_DIM + gx;
        let at = |a: &Knots, j: usize| a[j] + (a[j + GRID_DIM] - a[j]) * fy as f32;
        let (ul, vl) = (at(u, i), at(v, i));
        Self {
            u: ul,
            v: vl,
            du: at(u, i + 1) - ul,
            dv: at(v, i + 1) - vl,
        }
    }

    #[inline]
    fn eval(self, fx: f64) -> (f32, f32) {
        (self.u + self.du * fx as f32, self.v + self.dv * fx as f32)
    }
}

/// Interpolate a control cell at local fractions (used for projection accuracy probes).
#[inline]
pub fn eval_grid_cell(u: &Knots, v: &Knots, gx: usize, gy: usize, fx: f64, fy: f64) -> (f32, f32) {
    Segment::new(u, v, gx, (gy, fy)).eval(fx)
}

#[inline]
pub fn eval_grid_uv(u: &Knots, v: &Knots, px: usize, py: usize, w: usize, h: usize) -> (f32, f32) {
    let (gx, fx) = grid_axis(px, w);
    Segment::new(u, v, gx, grid_axis(py, h)).eval(fx)
}

/// Visit exactly `w` pixels, in order, hoisting the vertical interpolation on aligned grids.
#[inline]
pub fn for_each_grid_row_uv(
    u: &Knots,
    v: &Knots,
    py: usize,
    w: usize,
    h: usize,
    mut f: impl FnMut(usize, f32, f32),
) {
    let y = grid_axis(py, h);
    if w >= GRID_CELLS && w.is_multiple_of(GRID_CELLS) {
        // w = G * step, so (gx * step + k) * G / w has quotient gx
        // and remainder k * G. Divide directly to avoid reciprocal rounding.
        let step = w / GRID_CELLS;
        for gx in 0..GRID_CELLS {
            let segment = Segment::new(u, v, gx, y);
            for k in 0..step {
                let (uu, vv) = segment.eval(k as f64 / step as f64);
                f(gx * step + k, uu, vv);
            }
        }
    } else {
        for px in 0..w {
            let (gx, fx) = grid_axis(px, w);
            let (uu, vv) = Segment::new(u, v, gx, y).eval(fx);
            f(px, uu, vv);
        }
    }
}

// Pixel ranges are [ceil(g*w/G), ceil((g+1)*w/G)). Skip empty cells,
// and compute their endpoint fractions once for all rows.
#[derive(Clone, Copy, Default)]
struct Span {
    gx: usize,
    start: usize,
    end: usize,
    first: f64,
    last: f64,
}

fn spans(w: usize) -> ([Span; GRID_CELLS], usize) {
    let mut spans = [Span::default(); GRID_CELLS];
    let mut count = 0;
    let mut start = 0;
    for gx in 0..GRID_CELLS {
        let end = ((gx + 1) as u128 * w as u128).div_ceil(GRID_CELLS as u128) as usize;
        if start < end {
            spans[count] = Span {
                gx,
                start,
                end,
                first: grid_axis(start, w).1,
                last: grid_axis(end - 1, w).1,
            };
            count += 1;
        }
        start = end;
    }
    (spans, count)
}

/// Extrema of the actual samples, excluding unused knots. Only the first and
/// last pixel of each nonempty horizontal segment can be extrema. Evaluate
/// every row to account for rounding of both vertically interpolated sides.
pub fn grid_uv_bounds(u: &Knots, v: &Knots, w: usize, h: usize) -> (f32, f32, f32, f32) {
    let (spans, count) = spans(w);
    let (mut min_u, mut max_u) = (f32::INFINITY, f32::NEG_INFINITY);
    let (mut min_v, mut max_v) = (f32::INFINITY, f32::NEG_INFINITY);
    for py in 0..h {
        let y = grid_axis(py, h);
        for span in &spans[..count] {
            let segment = Segment::new(u, v, span.gx, y);
            for fx in [span.first, span.last] {
                let (uu, vv) = segment.eval(fx);
                min_u = min_u.min(uu);
                max_u = max_u.max(uu);
                min_v = min_v.min(vv);
                max_v = max_v.max(vv);
            }
        }
    }
    (min_u, max_u, min_v, max_v)
}

/// True if at least one sampled centre lies in [-0.5, hi_u] × [-0.5, hi_v].
/// Reject disjoint segments before scanning their interior pixels.
pub fn grid_touches_raster(
    u: &Knots,
    v: &Knots,
    w: usize,
    h: usize,
    [lo_u, hi_u]: [f32; 2],
    [lo_v, hi_v]: [f32; 2],
) -> bool {
    let (spans, count) = spans(w);
    let inside = |(x, y): (f32, f32)| x >= lo_u && x <= hi_u && y >= lo_v && y <= hi_v;
    for py in 0..h {
        let y = grid_axis(py, h);
        for span in &spans[..count] {
            let segment = Segment::new(u, v, span.gx, y);
            let a = segment.eval(span.first);
            let b = segment.eval(span.last);
            if inside(a) || inside(b) {
                return true;
            }
            if a.0.max(b.0) < lo_u
                || a.0.min(b.0) > hi_u
                || a.1.max(b.1) < lo_v
                || a.1.min(b.1) > hi_v
            {
                continue;
            }
            if (span.start + 1..span.end - 1).any(|px| inside(segment.eval(grid_axis(px, w).1))) {
                return true;
            }
        }
    }
    false
}

#[cfg(test)]
mod tests;
