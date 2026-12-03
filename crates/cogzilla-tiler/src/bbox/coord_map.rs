//! Source pixel coordinate map representations for bbox and preview renders.

/// Source pixel coordinate representation for `render_bbox_core`.
///
/// Keeping separable 1D axes compact (`w + h` floats = 32 KB at 4096²) instead of eagerly
/// broadcasting to 2D (`2 × w × h` floats = 128 MB) avoids 128 MB CPU allocations, 16.7M-pixel
/// broadcast loops, and 128 MB PCIe `Exact2D` uploads on `/cog/preview`, `/cog/bbox`, `/cog/crop`,
/// `WorldCRS84Quad`, and `WebMercatorQuad` renders — on both GPU and CPU-only deployments.
#[derive(Debug)]
pub enum BboxCoordMap {
    Separable { u_cols: Vec<f32>, v_rows: Vec<f32> },
    Grid2D { grid_u: [f32; 289], grid_v: [f32; 289] },
    SeparableMasked { u_cols: Vec<f32>, v_rows: Vec<f32>, mask_bits: Vec<u32> },
    Grid2DMasked { grid_u: [f32; 289], grid_v: [f32; 289], mask_bits: Vec<u32> },
    Exact2D { u_map: Vec<f32>, v_map: Vec<f32> },
}

impl BboxCoordMap {
    #[inline]
    pub(super) fn uv(&self, px: usize, py: usize, w: usize, h: usize) -> (f32, f32) {
        match self {
            Self::Exact2D { u_map, v_map } => {
                let idx = py * w + px;
                (u_map[idx], v_map[idx])
            }
            Self::Separable { u_cols, v_rows } => {
                let uu = u_cols[px];
                let vv = v_rows[py];
                if uu.is_finite() && vv.is_finite() {
                    (uu, vv)
                } else {
                    (f32::NAN, f32::NAN)
                }
            }
            Self::SeparableMasked { u_cols, v_rows, mask_bits } => {
                let idx = py * w + px;
                if (mask_bits[idx >> 5] & (1u32 << (idx & 31))) == 0 {
                    return (f32::NAN, f32::NAN);
                }
                let uu = u_cols[px];
                let vv = v_rows[py];
                if uu.is_finite() && vv.is_finite() {
                    (uu, vv)
                } else {
                    (f32::NAN, f32::NAN)
                }
            }
            Self::Grid2D { grid_u, grid_v } => Self::eval_grid2d(grid_u, grid_v, px, py, w, h),
            Self::Grid2DMasked { grid_u, grid_v, mask_bits } => {
                let idx = py * w + px;
                if (mask_bits[idx >> 5] & (1u32 << (idx & 31))) == 0 {
                    return (f32::NAN, f32::NAN);
                }
                Self::eval_grid2d(grid_u, grid_v, px, py, w, h)
            }
        }
    }

    #[inline]
    pub(super) fn eval_grid2d(
        grid_u: &[f32; 289],
        grid_v: &[f32; 289],
        px: usize,
        py: usize,
        w: usize,
        h: usize,
    ) -> (f32, f32) {
        let gy_f = (py as f32) * (16.0f32 / (h as f32));
        let gy = (gy_f as usize).min(15);
        let ty = gy_f - (gy as f32);
        let r0 = gy * 17;
        let r1 = (gy + 1) * 17;
        let gx_f = (px as f32) * (16.0f32 / (w as f32));
        let gx = (gx_f as usize).min(15);
        let tx = gx_f - (gx as f32);
        let u_l = grid_u[r0 + gx] + (grid_u[r1 + gx] - grid_u[r0 + gx]) * ty;
        let u_r = grid_u[r0 + gx + 1] + (grid_u[r1 + gx + 1] - grid_u[r0 + gx + 1]) * ty;
        let v_l = grid_v[r0 + gx] + (grid_v[r1 + gx] - grid_v[r0 + gx]) * ty;
        let v_r = grid_v[r0 + gx + 1] + (grid_v[r1 + gx + 1] - grid_v[r0 + gx + 1]) * ty;
        (u_l + (u_r - u_l) * tx, v_l + (v_r - v_l) * tx)
    }

    /// Visit every pixel `(idx, u, v)` in row-major order without materializing a dense 2D map.
    /// Hoists the variant dispatch and per-row state out of the inner pixel loop.
    #[inline]
    pub(super) fn for_each_uv(&self, w: usize, h: usize, mut f: impl FnMut(usize, f32, f32)) {
        match self {
            Self::Exact2D { u_map, v_map } => {
                for i in 0..(w * h) {
                    f(i, u_map[i], v_map[i]);
                }
            }
            Self::Separable { u_cols, v_rows } => {
                for py in 0..h {
                    let vv = v_rows[py];
                    let row_off = py * w;
                    if !vv.is_finite() {
                        for px in 0..w {
                            f(row_off + px, f32::NAN, f32::NAN);
                        }
                        continue;
                    }
                    for px in 0..w {
                        let uu = u_cols[px];
                        if uu.is_finite() {
                            f(row_off + px, uu, vv);
                        } else {
                            f(row_off + px, f32::NAN, f32::NAN);
                        }
                    }
                }
            }
            Self::SeparableMasked { u_cols, v_rows, mask_bits } => {
                for py in 0..h {
                    let vv = v_rows[py];
                    let row_off = py * w;
                    if !vv.is_finite() {
                        for px in 0..w {
                            f(row_off + px, f32::NAN, f32::NAN);
                        }
                        continue;
                    }
                    for px in 0..w {
                        let idx = row_off + px;
                        if (mask_bits[idx >> 5] & (1u32 << (idx & 31))) != 0 {
                            let uu = u_cols[px];
                            if uu.is_finite() {
                                f(idx, uu, vv);
                                continue;
                            }
                        }
                        f(idx, f32::NAN, f32::NAN);
                    }
                }
            }
            Self::Grid2D { grid_u, grid_v } => {
                let inv_w = 16.0f32 / (w as f32);
                let inv_h = 16.0f32 / (h as f32);
                for py in 0..h {
                    let gy_f = (py as f32) * inv_h;
                    let gy = (gy_f as usize).min(15);
                    let ty = gy_f - (gy as f32);
                    let r0 = gy * 17;
                    let r1 = (gy + 1) * 17;
                    let row_off = py * w;
                    for px in 0..w {
                        let gx_f = (px as f32) * inv_w;
                        let gx = (gx_f as usize).min(15);
                        let tx = gx_f - (gx as f32);
                        let u_l = grid_u[r0 + gx] + (grid_u[r1 + gx] - grid_u[r0 + gx]) * ty;
                        let u_r = grid_u[r0 + gx + 1] + (grid_u[r1 + gx + 1] - grid_u[r0 + gx + 1]) * ty;
                        let v_l = grid_v[r0 + gx] + (grid_v[r1 + gx] - grid_v[r0 + gx]) * ty;
                        let v_r = grid_v[r0 + gx + 1] + (grid_v[r1 + gx + 1] - grid_v[r0 + gx + 1]) * ty;
                        f(row_off + px, u_l + (u_r - u_l) * tx, v_l + (v_r - v_l) * tx);
                    }
                }
            }
            Self::Grid2DMasked { grid_u, grid_v, mask_bits } => {
                let inv_w = 16.0f32 / (w as f32);
                let inv_h = 16.0f32 / (h as f32);
                for py in 0..h {
                    let gy_f = (py as f32) * inv_h;
                    let gy = (gy_f as usize).min(15);
                    let ty = gy_f - (gy as f32);
                    let r0 = gy * 17;
                    let r1 = (gy + 1) * 17;
                    let row_off = py * w;
                    for px in 0..w {
                        let idx = row_off + px;
                        if (mask_bits[idx >> 5] & (1u32 << (idx & 31))) == 0 {
                            f(idx, f32::NAN, f32::NAN);
                            continue;
                        }
                        let gx_f = (px as f32) * inv_w;
                        let gx = (gx_f as usize).min(15);
                        let tx = gx_f - (gx as f32);
                        let u_l = grid_u[r0 + gx] + (grid_u[r1 + gx] - grid_u[r0 + gx]) * ty;
                        let u_r = grid_u[r0 + gx + 1] + (grid_u[r1 + gx + 1] - grid_u[r0 + gx + 1]) * ty;
                        let v_l = grid_v[r0 + gx] + (grid_v[r1 + gx] - grid_v[r0 + gx]) * ty;
                        let v_r = grid_v[r0 + gx + 1] + (grid_v[r1 + gx + 1] - grid_v[r0 + gx + 1]) * ty;
                        f(idx, u_l + (u_r - u_l) * tx, v_l + (v_r - v_l) * tx);
                    }
                }
            }
        }
    }

    pub(super) fn as_gpu_source(&self, w: usize, h: usize) -> crate::gpu::BboxCoordSource<'_> {
        match self {
            Self::Separable { u_cols, v_rows } => {
                crate::gpu::BboxCoordSource::Separable {
                    u: u_cols,
                    v: v_rows,
                }
            }
            Self::Grid2D { grid_u, grid_v } => crate::gpu::BboxCoordSource::Grid2D {
                dst_w: w,
                dst_h: h,
                grid_u,
                grid_v,
            },
            Self::SeparableMasked {
                u_cols,
                v_rows,
                mask_bits,
            } => crate::gpu::BboxCoordSource::SeparableMasked {
                u: u_cols,
                v: v_rows,
                mask_bits,
            },
            Self::Grid2DMasked {
                grid_u,
                grid_v,
                mask_bits,
            } => crate::gpu::BboxCoordSource::Grid2DMasked {
                dst_w: w,
                dst_h: h,
                grid_u,
                grid_v,
                mask_bits,
            },
            Self::Exact2D { u_map, v_map } => crate::gpu::BboxCoordSource::Exact2D {
                dst_w: w,
                dst_h: h,
                u_map,
                v_map,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::BboxCoordMap;

    fn assert_uv_eq(a: (f32, f32), b: (f32, f32)) {
        if a.0.is_nan() {
            assert!(b.0.is_nan(), "expected NaN u, got {}", b.0);
        } else {
            assert!((a.0 - b.0).abs() < 1e-5, "u mismatch: {} vs {}", a.0, b.0);
        }
        if a.1.is_nan() {
            assert!(b.1.is_nan(), "expected NaN v, got {}", b.1);
        } else {
            assert!((a.1 - b.1).abs() < 1e-5, "v mismatch: {} vs {}", a.1, b.1);
        }
    }

    #[test]
    fn separable_and_masked_uv_and_for_each_parity() {
        let map = BboxCoordMap::Separable {
            u_cols: vec![0.5, f32::NAN, 2.5, 3.5],
            v_rows: vec![1.0, f32::NAN, 3.0],
        };
        let mut visited = Vec::new();
        map.for_each_uv(4, 3, |idx, u, v| visited.push((idx, u, v)));
        assert_eq!(visited.len(), 12);
        for py in 0..3 {
            for px in 0..4 {
                let idx = py * 4 + px;
                assert_eq!(visited[idx].0, idx);
                assert_uv_eq(map.uv(px, py, 4, 3), (visited[idx].1, visited[idx].2));
            }
        }
        assert_uv_eq(map.uv(0, 0, 4, 3), (0.5, 1.0));
        assert!(map.uv(1, 0, 4, 3).0.is_nan());
        assert!(map.uv(0, 1, 4, 3).1.is_nan());

        // Mask bit 0 and bit 10 set; all others masked out to NaN
        let mask_bits = vec![(1u32 << 0) | (1u32 << 10)];
        let masked = BboxCoordMap::SeparableMasked {
            u_cols: vec![0.5, 1.5, 2.5, 3.5],
            v_rows: vec![1.0, 2.0, 3.0],
            mask_bits,
        };
        let mut m_visited = Vec::new();
        masked.for_each_uv(4, 3, |idx, u, v| m_visited.push((idx, u, v)));
        for py in 0..3 {
            for px in 0..4 {
                let idx = py * 4 + px;
                assert_uv_eq(masked.uv(px, py, 4, 3), (m_visited[idx].1, m_visited[idx].2));
                if idx == 0 {
                    assert_uv_eq((m_visited[idx].1, m_visited[idx].2), (0.5, 1.0));
                } else if idx == 10 {
                    assert_uv_eq((m_visited[idx].1, m_visited[idx].2), (2.5, 3.0));
                } else {
                    assert!(m_visited[idx].1.is_nan() && m_visited[idx].2.is_nan());
                }
            }
        }
    }

    #[test]
    fn grid2d_and_masked_bilinear_interpolation_and_exact2d() {
        let mut grid_u = [0.0f32; 289];
        let mut grid_v = [0.0f32; 289];
        for gy in 0..17 {
            for gx in 0..17 {
                // Linear ramp u = gx * 2, v = gy * 4
                grid_u[gy * 17 + gx] = (gx as f32) * 2.0;
                grid_v[gy * 17 + gx] = (gy as f32) * 4.0;
            }
        }
        let g = BboxCoordMap::Grid2D { grid_u, grid_v };
        // At (w=32, h=16), px=16 => gx_f = 8.0 => u = 16.0; py=4 => gy_f = 4.0 => v = 16.0
        assert_uv_eq(g.uv(16, 4, 32, 16), (16.0, 16.0));
        let mut seen = Vec::new();
        g.for_each_uv(8, 4, |idx, u, v| seen.push((idx, u, v)));
        for py in 0..4 {
            for px in 0..8 {
                let idx = py * 8 + px;
                assert_uv_eq(g.uv(px, py, 8, 4), (seen[idx].1, seen[idx].2));
            }
        }

        // Grid2DMasked masks out cleared bits
        let gm = BboxCoordMap::Grid2DMasked {
            grid_u,
            grid_v,
            mask_bits: vec![1u32 << 5],
        };
        let mut seen_m = Vec::new();
        gm.for_each_uv(8, 4, |idx, u, v| seen_m.push((idx, u, v)));
        for i in 0..32 {
            let (u, v) = (seen_m[i].1, seen_m[i].2);
            if i == 5 {
                assert!(u.is_finite() && v.is_finite());
            } else {
                assert!(u.is_nan() && v.is_nan());
            }
        }

        // Exact2D direct lookup
        let exact = BboxCoordMap::Exact2D {
            u_map: vec![1.0, 2.0, 3.0, 4.0],
            v_map: vec![10.0, 20.0, 30.0, 40.0],
        };
        assert_uv_eq(exact.uv(1, 1, 2, 2), (4.0, 40.0));
        let mut seen_e = Vec::new();
        exact.for_each_uv(2, 2, |idx, u, v| seen_e.push((idx, u, v)));
        assert_eq!(seen_e, vec![(0, 1.0, 10.0), (1, 2.0, 20.0), (2, 3.0, 30.0), (3, 4.0, 40.0)]);
    }
}
