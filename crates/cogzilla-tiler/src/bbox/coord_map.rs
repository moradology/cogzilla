//! Source pixel coordinate map representations for bbox and preview renders.

/// Source pixel coordinate representation for `render_bbox_core`.
///
/// Keeping separable 1D axes compact (`w + h` floats = 32 KB at 4096²) instead of eagerly
/// broadcasting to 2D (`2 × w × h` floats = 128 MB) avoids 128 MB CPU allocations, 16.7M-pixel
/// broadcast loops, and 128 MB PCIe `Exact2D` uploads on `/cog/preview`, `/cog/bbox`, `/cog/crop`,
/// `WorldCRS84Quad`, and `WebMercatorQuad` renders — on both GPU and CPU-only deployments.
#[derive(Debug)]
pub enum BboxCoordMap {
    Separable {
        u_cols: Vec<f32>,
        v_rows: Vec<f32>,
    },
    Grid2D {
        grid_u: [f32; 289],
        grid_v: [f32; 289],
    },
    SeparableMasked {
        u_cols: Vec<f32>,
        v_rows: Vec<f32>,
        mask_bits: Vec<u32>,
    },
    Grid2DMasked {
        grid_u: [f32; 289],
        grid_v: [f32; 289],
        mask_bits: Vec<u32>,
    },
    Exact2D {
        u_map: Vec<f32>,
        v_map: Vec<f32>,
    },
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
            Self::SeparableMasked {
                u_cols,
                v_rows,
                mask_bits,
            } => {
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
            Self::Grid2DMasked {
                grid_u,
                grid_v,
                mask_bits,
            } => {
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
    pub(super) fn for_each_uv(&self, w: usize, h: usize, f: impl FnMut(usize, f32, f32)) {
        let Ok(()) = self.visit_rows(w, h, || Ok::<(), std::convert::Infallible>(()), f);
    }

    pub(super) fn for_each_uv_checked(
        &self,
        probe: &cogzilla_rt::work::CancelProbe,
        w: usize,
        h: usize,
        f: impl FnMut(usize, f32, f32),
    ) -> Result<(), cogzilla_rt::WorkError> {
        self.visit_rows(w, h, || probe.check(), f)
    }

    fn visit_rows<E>(
        &self,
        w: usize,
        h: usize,
        check: impl Fn() -> Result<(), E>,
        mut f: impl FnMut(usize, f32, f32),
    ) -> Result<(), E> {
        match self {
            Self::Exact2D { u_map, v_map } => {
                for py in 0..h {
                    check()?;
                    for i in py * w..(py + 1) * w {
                        f(i, u_map[i], v_map[i]);
                    }
                }
            }
            Self::Separable { u_cols, v_rows } => {
                for py in 0..h {
                    check()?;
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
            Self::SeparableMasked {
                u_cols,
                v_rows,
                mask_bits,
            } => {
                for py in 0..h {
                    check()?;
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
                    check()?;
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
                        let u_r =
                            grid_u[r0 + gx + 1] + (grid_u[r1 + gx + 1] - grid_u[r0 + gx + 1]) * ty;
                        let v_l = grid_v[r0 + gx] + (grid_v[r1 + gx] - grid_v[r0 + gx]) * ty;
                        let v_r =
                            grid_v[r0 + gx + 1] + (grid_v[r1 + gx + 1] - grid_v[r0 + gx + 1]) * ty;
                        f(row_off + px, u_l + (u_r - u_l) * tx, v_l + (v_r - v_l) * tx);
                    }
                }
            }
            Self::Grid2DMasked {
                grid_u,
                grid_v,
                mask_bits,
            } => {
                let inv_w = 16.0f32 / (w as f32);
                let inv_h = 16.0f32 / (h as f32);
                for py in 0..h {
                    check()?;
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
                        let u_r =
                            grid_u[r0 + gx + 1] + (grid_u[r1 + gx + 1] - grid_u[r0 + gx + 1]) * ty;
                        let v_l = grid_v[r0 + gx] + (grid_v[r1 + gx] - grid_v[r0 + gx]) * ty;
                        let v_r =
                            grid_v[r0 + gx + 1] + (grid_v[r1 + gx + 1] - grid_v[r0 + gx + 1]) * ty;
                        f(idx, u_l + (u_r - u_l) * tx, v_l + (v_r - v_l) * tx);
                    }
                }
            }
        }
        Ok(())
    }

    pub(super) fn as_gpu_source(&self, w: usize, h: usize) -> crate::gpu::BboxCoordSource<'_> {
        match self {
            Self::Separable { u_cols, v_rows } => crate::gpu::BboxCoordSource::Separable {
                u: u_cols,
                v: v_rows,
            },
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
mod tests;
