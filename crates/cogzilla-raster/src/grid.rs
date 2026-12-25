//! Bilinear control-grid evaluation shared by square tiles and rectangular bbox renders.
pub use crate::coord_scale::GRID_DIM;

pub const GRID_CELLS: usize = GRID_DIM - 1;
/// `f64`, so that interpolating between knots cannot move a centre across a cell edge.
pub type Knots = [f64; GRID_DIM * GRID_DIM];
/// Knots of either width. The GPU uploads and reads back `f32` ones.
type KnotsOf<K> = [K; GRID_DIM * GRID_DIM];

/// Narrow a source coordinate for nearest and interpolating samplers alike. Move only one ULP
/// when rounding would promote a coordinate just below a half-integer into the next cell.
// Branch-free, so that a row of centres vectorizes.
#[inline]
pub fn compact(c: f64) -> f32 {
    // Adding and subtracting this rounds to an integer without a call where `floor` needs one.
    const ROUND: f64 = 6_755_399_441_055_744.0; // 1.5 * 2^52
    let x = c as f32;
    let wide = f64::from(x);
    let half = (wide - ((wide + ROUND) - ROUND)).abs() == 0.5;
    let promoted = i32::from(half & (wide > c + 1e-11));
    // `next_down` of a finite nonzero float moves its bits away from or towards zero by sign.
    let bits = x.to_bits() as i32;
    f32::from_bits(bits.wrapping_sub(promoted * ((bits >> 31) | 1)) as u32)
}

/// Cell of a pixel index `i < n` and the numerator of its local fraction over `n`.
#[inline]
fn grid_cell(i: usize, n: usize) -> (usize, f64) {
    assert!(i < n);
    let scaled = i as u128 * GRID_CELLS as u128;
    let cell = ((scaled / n as u128) as usize).min(GRID_CELLS - 1);
    (cell, (scaled - cell as u128 * n as u128) as f64)
}

/// Cell and local fraction for a pixel index `i < n`. Keep the quotient integer
/// until after extracting the remainder, as in common_eval_uv.wgsl.
#[inline]
pub fn grid_axis(i: usize, n: usize) -> (usize, f64) {
    let (cell, rem) = grid_cell(i, n);
    (cell, rem / n as f64)
}

// Interpolate down both sides first. The horizontal step is monotone for
// fixed endpoints, even with rounding. `du` and `dv` are per unit of the
// fraction's numerator, so that a pixel needs no division.
#[derive(Clone, Copy)]
struct Segment {
    u: f64,
    v: f64,
    du: f64,
    dv: f64,
}

impl Segment {
    #[inline]
    fn new<K: Copy + Into<f64>>(
        u: &KnotsOf<K>,
        v: &KnotsOf<K>,
        gx: usize,
        (gy, fy): (usize, f64),
        per_w: f64,
    ) -> Self {
        let i = gy * GRID_DIM + gx;
        let at = |a: &KnotsOf<K>, j: usize| {
            let top: f64 = a[j].into();
            top + (a[j + GRID_DIM].into() - top) * fy
        };
        let (ul, vl) = (at(u, i), at(v, i));
        Self {
            u: ul,
            v: vl,
            du: (at(u, i + 1) - ul) * per_w,
            dv: (at(v, i + 1) - vl) * per_w,
        }
    }

    #[inline]
    fn at(self, rem: f64) -> (f64, f64) {
        (self.u + self.du * rem, self.v + self.dv * rem)
    }

    #[inline]
    fn eval(self, rem: f64) -> (f32, f32) {
        let (u, v) = self.at(rem);
        (compact(u), compact(v))
    }
}

/// Interpolate a control cell at local fractions (used for projection accuracy probes).
#[inline]
pub fn eval_grid_cell<K: Copy + Into<f64>>(
    u: &KnotsOf<K>,
    v: &KnotsOf<K>,
    gx: usize,
    gy: usize,
    fx: f64,
    fy: f64,
) -> (f32, f32) {
    Segment::new(u, v, gx, (gy, fy), 1.0).eval(fx)
}

#[inline]
pub fn eval_grid_uv<K: Copy + Into<f64>>(
    u: &KnotsOf<K>,
    v: &KnotsOf<K>,
    px: usize,
    py: usize,
    w: usize,
    h: usize,
) -> (f32, f32) {
    let (gx, rem) = grid_cell(px, w);
    Segment::new(u, v, gx, grid_axis(py, h), 1.0 / w as f64).eval(rem)
}

/// Visit exactly `w` pixels, in order, hoisting the vertical interpolation within each cell.
#[inline]
pub fn for_each_grid_row_uv<K: Copy + Into<f64>>(
    u: &KnotsOf<K>,
    v: &KnotsOf<K>,
    py: usize,
    w: usize,
    h: usize,
    mut f: impl FnMut(usize, f32, f32),
) {
    // Callers inline a sampler here, so the interpolation is shared instead of copied into each.
    const CHUNK: usize = 64;
    let (mut us, mut vs) = ([0.0; CHUNK], [0.0; CHUNK]);
    let y = grid_axis(py, h);
    let mut start = 0;
    while start < w {
        let len = CHUNK.min(w - start);
        fill_row(u, v, y, start, w, (&mut us[..len], &mut vs[..len]));
        for (i, (&uu, &vv)) in us[..len].iter().zip(&vs[..len]).enumerate() {
            f(start + i, uu, vv);
        }
        start += CHUNK;
    }
}

#[inline(never)]
fn fill_row<K: Copy + Into<f64>>(
    u: &KnotsOf<K>,
    v: &KnotsOf<K>,
    y: (usize, f64),
    start: usize,
    w: usize,
    (us, vs): (&mut [f32], &mut [f32]),
) {
    let per_w = 1.0 / w as f64;
    let (mut gx, mut rem) = grid_cell(start, w);
    let mut done = 0;
    while done < us.len() {
        let segment = Segment::new(u, v, gx, y, per_w);
        let end = (cell_end(gx, w) - start).min(us.len());
        let cell = us[done..end].iter_mut().zip(&mut vs[done..end]);
        for (k, (uu, vv)) in (0i32..).zip(cell) {
            (*uu, *vv) = segment.eval(rem + f64::from(k * GRID_CELLS as i32));
        }
        rem += ((end - done) * GRID_CELLS) as f64;
        done = end;
        // Cells narrower than a pixel may hold no centre.
        while rem >= w as f64 {
            rem -= w as f64;
            gx += 1;
        }
    }
}

/// First pixel past cell `gx`, whose pixel range is `[ceil(gx*w/G), ceil((gx+1)*w/G))`.
fn cell_end(gx: usize, w: usize) -> usize {
    ((gx + 1) as u128 * w as u128).div_ceil(GRID_CELLS as u128) as usize
}

// Skip empty cells, and compute their endpoint numerators once for all rows.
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
        let end = cell_end(gx, w);
        if start < end {
            spans[count] = Span {
                gx,
                start,
                end,
                first: grid_cell(start, w).1,
                last: grid_cell(end - 1, w).1,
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
pub fn grid_uv_bounds<K: Copy + Into<f64>>(
    u: &KnotsOf<K>,
    v: &KnotsOf<K>,
    w: usize,
    h: usize,
) -> (f32, f32, f32, f32) {
    let (spans, count) = spans(w);
    let per_w = 1.0 / w as f64;
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for py in 0..h {
        let y = grid_axis(py, h);
        for span in &spans[..count] {
            let segment = Segment::new(u, v, span.gx, y, per_w);
            for rem in [span.first, span.last] {
                let (uu, vv) = segment.at(rem);
                for (k, x) in [uu, vv].into_iter().enumerate() {
                    lo[k] = if x < lo[k] { x } else { lo[k] };
                    hi[k] = if x > hi[k] { x } else { hi[k] };
                }
            }
        }
    }
    // `compact` is monotone, so narrowing the extrema equals taking those of narrowed samples.
    (
        compact(lo[0]),
        compact(hi[0]),
        compact(lo[1]),
        compact(hi[1]),
    )
}

/// True if at least one sampled centre lies in [-0.5, hi_u] × [-0.5, hi_v].
/// Reject disjoint segments before scanning their interior pixels.
pub fn grid_touches_raster<K: Copy + Into<f64>>(
    u: &KnotsOf<K>,
    v: &KnotsOf<K>,
    w: usize,
    h: usize,
    [lo_u, hi_u]: [f32; 2],
    [lo_v, hi_v]: [f32; 2],
) -> bool {
    let (spans, count) = spans(w);
    let per_w = 1.0 / w as f64;
    let inside = |(x, y): (f32, f32)| x >= lo_u && x <= hi_u && y >= lo_v && y <= hi_v;
    for py in 0..h {
        let y = grid_axis(py, h);
        for span in &spans[..count] {
            let segment = Segment::new(u, v, span.gx, y, per_w);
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
            if (span.start + 1..span.end - 1).any(|px| inside(segment.eval(grid_cell(px, w).1))) {
                return true;
            }
        }
    }
    false
}

/// Choose at most `max_tiles` evenly spaced `(tx, ty)` coordinates across a
/// `(tiles_across x tiles_down)` block grid. Automatic rescale statistics depend on this order.
pub fn pick_strided_coords(
    tiles_across: u32,
    tiles_down: u32,
    max_tiles: usize,
) -> Vec<(u32, u32)> {
    if tiles_across == 0 || tiles_down == 0 || max_tiles == 0 {
        return Vec::new();
    }
    let total = (tiles_across as usize).saturating_mul(tiles_down as usize);
    if total <= max_tiles {
        let mut out = Vec::with_capacity(total);
        for ty in 0..tiles_down {
            for tx in 0..tiles_across {
                out.push((tx, ty));
            }
        }
        return out;
    }
    let pick_axis = |len: u32, count: usize| -> Vec<u32> {
        if count <= 1 {
            return vec![len / 2];
        }
        let max_idx = (len - 1) as usize;
        (0..count)
            .map(|i| ((i * max_idx) / (count - 1)) as u32)
            .collect()
    };
    let ratio = (tiles_across as f64) / (tiles_down as f64);
    let mut ny = ((max_tiles as f64 / ratio).sqrt().round() as usize)
        .clamp(1, (tiles_down as usize).min(max_tiles));
    let nx = (max_tiles / ny).clamp(1, tiles_across as usize);
    if nx * ny < max_tiles && (ny as u32) < tiles_down {
        ny = (max_tiles / nx).clamp(1, tiles_down as usize);
    }
    let xs = pick_axis(tiles_across, nx);
    let ys = pick_axis(tiles_down, ny);
    let mut out = Vec::with_capacity(xs.len() * ys.len());
    for &ty in &ys {
        for &tx in &xs {
            out.push((tx, ty));
        }
    }
    out
}

#[cfg(test)]
mod tests;
