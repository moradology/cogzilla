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

/// Coordinate scale of a `GRID_DIM` x `GRID_DIM` warp grid over a `dst_w` x `dst_h` output.
#[inline]
pub fn grid_coord_scale(grid_u: &[f32], grid_v: &[f32], dst_w: usize, dst_h: usize) -> (f32, f32) {
    let mid = (GRID_DIM - 1) / 2;
    let i00 = mid * GRID_DIM + mid;
    let i10 = i00 + 1;
    let i01 = (mid + 1) * GRID_DIM + mid;
    let cell_x = (dst_w / (GRID_DIM - 1)).max(1) as f32;
    let cell_y = (dst_h / (GRID_DIM - 1)).max(1) as f32;
    let sx = (grid_u[i10] - grid_u[i00]).hypot(grid_v[i10] - grid_v[i00]) / cell_x;
    let sy = (grid_u[i01] - grid_u[i00]).hypot(grid_v[i01] - grid_v[i00]) / cell_y;
    (usable_scale(sx), usable_scale(sy))
}

/// Coordinate scale of dense row-major `w` x `h` coordinate maps: the first pixel step found
/// with finite, non-degenerate neighbours (centre first, then a coarse and a full scan).
pub fn exact_coord_scale(u: &[f32], v: &[f32], w: usize, h: usize) -> (f32, f32) {
    if w <= 1 || h <= 1 || u.len() < w * h || v.len() < w * h {
        return (1.0, 1.0);
    }
    let probe = |py: usize, px: usize| -> Option<(f32, f32)> {
        let i00 = py * w + px;
        let i10 = i00 + 1;
        let i01 = (py + 1) * w + px;
        let sx = (u[i10] - u[i00]).hypot(v[i10] - v[i00]);
        let sy = (u[i01] - u[i00]).hypot(v[i01] - v[i00]);
        if sx.is_finite() && sx > 1e-4 && sy.is_finite() && sy > 1e-4 {
            Some((sx, sy))
        } else {
            None
        }
    };
    if let Some(s) = probe((h / 2).min(h - 2), (w / 2).min(w - 2)) {
        return s;
    }
    let (step_y, step_x) = ((h / 16).max(1), (w / 16).max(1));
    for py in (0..h - 1).step_by(step_y) {
        for px in (0..w - 1).step_by(step_x) {
            if let Some(s) = probe(py, px) {
                return s;
            }
        }
    }
    for py in 0..h - 1 {
        for px in 0..w - 1 {
            if let Some(s) = probe(py, px) {
                return s;
            }
        }
    }
    (1.0, 1.0)
}
