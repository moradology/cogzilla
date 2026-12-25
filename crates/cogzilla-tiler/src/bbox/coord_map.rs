//! Source pixel coordinate map representations for bbox and preview renders.

use cogzilla_kernel::ResampleMode;
use cogzilla_raster::grid::Knots;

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
        grid_u: Box<Knots>,
        grid_v: Box<Knots>,
    },
    SeparableMasked {
        u_cols: Vec<f32>,
        v_rows: Vec<f32>,
        mask_bits: Vec<u32>,
    },
    Grid2DMasked {
        grid_u: Box<Knots>,
        grid_v: Box<Knots>,
        mask_bits: Vec<u32>,
    },
    Exact2D {
        u_map: Vec<f32>,
        v_map: Vec<f32>,
    },
}

impl BboxCoordMap {
    /// Whether the GPU, which only sees these coordinates, would widen `mode`. Its per-axis
    /// estimate differs from [`crate::geo::PixelFootprint::kernel_scale`] on rotated grids with
    /// unequal axes, so callers must not infer this from the CPU's choice (#3337).
    pub(super) fn widens_on_gpu(&self, mode: ResampleMode, w: usize, h: usize) -> bool {
        // The other modes have no kernel to widen, so skip the scan over an exact map.
        if !matches!(
            mode,
            ResampleMode::Bilinear
                | ResampleMode::Cubic
                | ResampleMode::CubicSpline
                | ResampleMode::Lanczos
        ) {
            return false;
        }
        let (sx, sy) = match self {
            Self::Separable { .. } | Self::SeparableMasked { .. } => return false,
            Self::Grid2D { grid_u, grid_v } | Self::Grid2DMasked { grid_u, grid_v, .. } => {
                cogzilla_kernel::grid_coord_scale(&grid_u[..], &grid_v[..], w, h)
            }
            Self::Exact2D { u_map, v_map } => {
                cogzilla_kernel::exact_coord_scale(u_map, v_map, w, h)
            }
        };
        cogzilla_kernel::kernel_widens(mode, sx, sy)
    }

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
            Self::Grid2D { grid_u, grid_v } => {
                cogzilla_raster::grid::eval_grid_uv(grid_u, grid_v, px, py, w, h)
            }
            Self::Grid2DMasked {
                grid_u,
                grid_v,
                mask_bits,
            } => {
                let idx = py * w + px;
                if (mask_bits[idx >> 5] & (1u32 << (idx & 31))) == 0 {
                    return (f32::NAN, f32::NAN);
                }
                cogzilla_raster::grid::eval_grid_uv(grid_u, grid_v, px, py, w, h)
            }
        }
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
                for py in 0..h {
                    check()?;
                    cogzilla_raster::grid::for_each_grid_row_uv(
                        grid_u,
                        grid_v,
                        py,
                        w,
                        h,
                        |px, u, v| f(py * w + px, u, v),
                    );
                }
            }
            Self::Grid2DMasked {
                grid_u,
                grid_v,
                mask_bits,
            } => {
                for py in 0..h {
                    check()?;
                    cogzilla_raster::grid::for_each_grid_row_uv(
                        grid_u,
                        grid_v,
                        py,
                        w,
                        h,
                        |px, u, v| {
                            let idx = py * w + px;
                            if mask_bits[idx >> 5] & (1u32 << (idx & 31)) == 0 {
                                f(idx, f32::NAN, f32::NAN);
                            } else {
                                f(idx, u, v);
                            }
                        },
                    );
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
