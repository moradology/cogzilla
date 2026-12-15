use super::{checked_src_bounds, grid2d_has_seam_or_curvature};
use cogzilla_raster::grid::{
    GRID_CELLS, GRID_DIM, Knots, eval_grid_uv, for_each_grid_row_uv, grid_uv_bounds,
};

/// Finite control points accepted by the shared seam and curvature guard.
/// Callers can apply additional projection-specific accuracy tests before promotion.
#[derive(Debug)]
pub struct ControlGrid {
    u: Knots,
    v: Knots,
}

impl ControlGrid {
    pub fn try_build(
        width: usize,
        height: usize,
        ifd_w: u32,
        ifd_h: u32,
        mut project: impl FnMut(f64, f64) -> (f32, f32),
    ) -> Option<Self> {
        if width == 0 || height == 0 || ifd_w == 0 || ifd_h == 0 {
            return None;
        }
        let mut u = [0.0; GRID_DIM * GRID_DIM];
        let mut v = [0.0; GRID_DIM * GRID_DIM];
        let dx = width as f64 / GRID_CELLS as f64;
        let dy = height as f64 / GRID_CELLS as f64;
        for gy in 0..GRID_DIM {
            for gx in 0..GRID_DIM {
                let i = gy * GRID_DIM + gx;
                (u[i], v[i]) = project(gx as f64 * dx, gy as f64 * dy);
                if !u[i].is_finite() || !v[i].is_finite() {
                    return None;
                }
            }
        }
        (!grid2d_has_seam_or_curvature(&u, &v, ifd_w as f32, ifd_h as f32)).then_some(Self { u, v })
    }

    pub fn knots(&self) -> (&Knots, &Knots) {
        (&self.u, &self.v)
    }

    pub fn into_knots(self) -> (Knots, Knots) {
        (self.u, self.v)
    }
}

/// An executable square grid with its sample extrema and clipped bilinear fetch window.
#[derive(Debug)]
pub struct GridPlan<const N: usize> {
    grid: ControlGrid,
    bounds: UvBounds,
    window: (i32, i32, i32, i32),
    source: (u32, u32),
}

impl<const N: usize> GridPlan<N> {
    /// Reject invalid grids and grids with no output pixel centre inside the raster.
    pub fn try_build(
        ifd_w: u32,
        ifd_h: u32,
        project: impl FnMut(f64, f64) -> (f32, f32),
    ) -> Option<Self> {
        Self::finish(
            ControlGrid::try_build(N, N, ifd_w, ifd_h, project)?,
            ifd_w,
            ifd_h,
        )
    }

    pub(super) fn finish(grid: ControlGrid, ifd_w: u32, ifd_h: u32) -> Option<Self> {
        let (min_u, max_u, min_v, max_v) = grid_uv_bounds(&grid.u, &grid.v, N, N);
        let window = checked_src_bounds(min_u, max_u, min_v, max_v, ifd_w, ifd_h)?;
        let plan = Self {
            grid,
            bounds: UvBounds {
                min_u,
                max_u,
                min_v,
                max_v,
            },
            window,
            source: (ifd_w, ifd_h),
        };
        plan.touches(ifd_w, ifd_h).then_some(plan)
    }

    pub fn knots(&self) -> (&Knots, &Knots) {
        self.grid.knots()
    }

    #[inline]
    pub fn eval_uv(&self, px: usize, py: usize) -> (f32, f32) {
        eval_grid_uv(&self.grid.u, &self.grid.v, px, py, N, N)
    }

    #[inline]
    pub fn for_each_row_uv(&self, py: usize, f: impl FnMut(usize, f32, f32)) {
        for_each_grid_row_uv(&self.grid.u, &self.grid.v, py, N, N, f);
    }

    /// Inclusive source columns and rows, padded for bilinear sampling.
    pub fn source_window(&self) -> (i32, i32, i32, i32) {
        self.window
    }

    pub fn touches(&self, w: u32, h: u32) -> bool {
        let UvBounds {
            min_u,
            max_u,
            min_v,
            max_v,
        } = self.bounds;
        let (hi_u, hi_v) = (w as f32 - 0.5, h as f32 - 0.5);
        if w == 0 || h == 0 || max_u < -0.5 || min_u > hi_u || max_v < -0.5 || min_v > hi_v {
            return false;
        }
        if min_u >= -0.5 && max_u <= hi_u && min_v >= -0.5 && max_v <= hi_v {
            return true;
        }
        cogzilla_raster::grid::grid_touches_raster(&self.grid.u, &self.grid.v, N, N, hi_u, hi_v)
    }

    pub fn all_in_bounds_for(&self, filter: FilterFootprint, w: u32, h: u32) -> bool {
        self.bounds.window(filter, w, h).is_some()
    }

    pub(super) fn bilinear_in_bounds(&self) -> bool {
        self.all_in_bounds_for(FilterFootprint::Bilinear, self.source.0, self.source.1)
    }
}

/// Fixed, unwidened sampling footprints. Widened kernels must check their actual tap tables.
#[derive(Debug, Clone, Copy)]
pub enum FilterFootprint {
    Nearest,
    Bilinear,
    Cubic,
    Lanczos,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct UvBounds {
    pub(super) min_u: f32,
    pub(super) max_u: f32,
    pub(super) min_v: f32,
    pub(super) max_v: f32,
}

impl UvBounds {
    pub(super) fn window(
        self,
        filter: FilterFootprint,
        w: u32,
        h: u32,
    ) -> Option<(i32, i32, i32, i32)> {
        let axis = |lo: f32, hi: f32, len: u32| {
            if !lo.is_finite() || !hi.is_finite() || lo > hi {
                return None;
            }
            let (first, last) = match filter {
                FilterFootprint::Nearest => {
                    let nearest = |x: f32| f64::from(x.floor()) + f64::from(x - x.floor() >= 0.5);
                    (nearest(lo), nearest(hi))
                }
                FilterFootprint::Bilinear => (f64::from(lo.floor()), f64::from(hi.floor()) + 1.0),
                FilterFootprint::Cubic => {
                    (f64::from(lo.floor()) - 1.0, f64::from(hi.floor()) + 2.0)
                }
                FilterFootprint::Lanczos => {
                    (f64::from(lo.floor()) - 2.0, f64::from(hi.floor()) + 3.0)
                }
            };
            (first >= 0.0 && last < f64::from(len) && last <= f64::from(i32::MAX))
                .then_some((first as i32, last as i32))
        };
        let (c0, c1) = axis(self.min_u, self.max_u, w)?;
        let (r0, r1) = axis(self.min_v, self.max_v, h)?;
        Some((c0, c1, r0, r1))
    }
}

impl<const N: usize> super::CoordPlan<N> {
    /// Validate the actual taps, including for public plans whose cached bounds
    /// or bilinear hint may have been supplied by a caller.
    pub fn in_bounds_window(
        &self,
        filter: FilterFootprint,
        w: u32,
        h: u32,
    ) -> Option<(i32, i32, i32, i32)> {
        fn extrema(values: &[f32]) -> Option<(f32, f32)> {
            values
                .iter()
                .try_fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &x| {
                    x.is_finite().then_some((lo.min(x), hi.max(x)))
                })
        }
        let (u, v): (&[f32], &[f32]) = match self {
            Self::Grid2D(grid) => return grid.bounds.window(filter, w, h),
            Self::Separable1D { u, v, .. } => (&u[..], &v[..]),
            Self::Exact2D { u, v, .. } => {
                let len = N.checked_mul(N)?;
                (u.get(..len)?, v.get(..len)?)
            }
        };
        let (min_u, max_u) = extrema(u)?;
        let (min_v, max_v) = extrema(v)?;
        UvBounds {
            min_u,
            max_u,
            min_v,
            max_v,
        }
        .window(filter, w, h)
    }
}
