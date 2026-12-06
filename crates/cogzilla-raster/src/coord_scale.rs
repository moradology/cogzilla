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
    let cell_x = dst_w.max(1) as f32 / (GRID_DIM - 1) as f32;
    let cell_y = dst_h.max(1) as f32 / (GRID_DIM - 1) as f32;
    let scale = |coords: &[f32]| {
        let dx = (coords[i10] - coords[i00]) / cell_x;
        let dy = (coords[i01] - coords[i00]) / cell_y;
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
        let step = if w == 1 || h == 1 { sx.max(sy) } else { sx.min(sy) };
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
mod tests {
    use super::*;

    #[test]
    fn rotated_warp_measures_source_columns_and_rows() {
        let u: Vec<_> = (0..GRID_DIM * GRID_DIM).map(|i| (4 * (i / GRID_DIM)) as f32).collect();
        let v: Vec<_> = (0..GRID_DIM * GRID_DIM).map(|i| (i % GRID_DIM) as f32).collect();
        assert_eq!(grid_coord_scale(&u, &v, 16, 16), (4.0, 1.0));
        assert_eq!(exact_coord_scale(&u, &v, GRID_DIM, GRID_DIM), (4.0, 1.0));
    }

    #[test]
    fn identity_grid_uses_fractional_cell_width() {
        let u: Vec<_> = (0..GRID_DIM * GRID_DIM).map(|i| (i % GRID_DIM) as f32 * 31.0 / 16.0).collect();
        let v: Vec<_> = (0..GRID_DIM * GRID_DIM).map(|i| (i / GRID_DIM) as f32).collect();
        assert_eq!(grid_coord_scale(&u, &v, 31, 16), (1.0, 1.0));
    }

    #[test]
    fn single_row_and_column_keep_measurable_steps() {
        let steps = [0.0, 4.0, 8.0, 12.0];
        assert_eq!(exact_coord_scale(&steps, &[0.0; 4], 4, 1), (4.0, 1.0));
        assert_eq!(exact_coord_scale(&[0.0; 4], &steps, 1, 4), (1.0, 4.0));
    }
}
