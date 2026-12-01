//! Zarr rectangular coordinate maps (`ZarrRectCoords`), polygon mask packing, and CPU samplers.

use cogzilla_kernel::{
    BandSource, ResampleMode, sample_complex_general_scaled, sample_f64_general, sample_general,
};
use cogzilla_proj::CrsModel;
use cogzilla_raster::SampleType;
use cogzilla_zarr::{ZarrExactInt64Window, ZarrGeo};
use cogzilla_zonal::PolygonMask;

use super::grid::{ZarrRectPlan, ZarrRectUvParams, plan_zarr_rect_uv};

pub fn sample_zarr_scalar(
    src: &BandSource<'_>,
    u: f32,
    v: f32,
    sx: f32,
    sy: f32,
    mode: ResampleMode,
    complex_mode: Option<cogzilla_raster::ComplexMode>,
) -> f32 {
    if let Some(cm) = complex_mode {
        sample_complex_general_scaled(src, u, v, sx, sy, mode, cm)
    } else {
        sample_general(src, u, v, mode)
    }
}

#[derive(Debug)]
pub enum ZarrRectCoords {
    Separable {
        u_cols: Vec<f32>,
        v_rows: Vec<f32>,
    },
    SeparableMasked {
        u_cols: Vec<f32>,
        v_rows: Vec<f32>,
        mask_bits: Vec<u32>,
    },
    Exact2D {
        u_map: Vec<f32>,
        v_map: Vec<f32>,
    },
}

impl ZarrRectCoords {
    #[inline]
    fn for_each_uv(&self, grid_w: usize, grid_h: usize, mut f: impl FnMut(usize, f32, f32)) {
        match self {
            Self::Separable { u_cols, v_rows } => {
                for (py, &v) in v_rows.iter().enumerate().take(grid_h) {
                    if !v.is_finite() {
                        continue;
                    }
                    let row_off = py * grid_w;
                    for (px, &u) in u_cols.iter().enumerate().take(grid_w) {
                        if u.is_finite() {
                            f(row_off + px, u, v);
                        }
                    }
                }
            }
            Self::SeparableMasked {
                u_cols,
                v_rows,
                mask_bits,
            } => {
                for (py, &v) in v_rows.iter().enumerate().take(grid_h) {
                    if !v.is_finite() {
                        continue;
                    }
                    let row_off = py * grid_w;
                    for (px, &u) in u_cols.iter().enumerate().take(grid_w) {
                        let idx = row_off + px;
                        if (mask_bits[idx >> 5] >> (idx & 31)) & 1 != 0 && u.is_finite() {
                            f(idx, u, v);
                        }
                    }
                }
            }
            Self::Exact2D { u_map, v_map } => {
                for (i, (&u, &v)) in u_map.iter().zip(v_map.iter()).enumerate().take(grid_w * grid_h)
                {
                    if u.is_finite() && v.is_finite() {
                        f(i, u, v);
                    }
                }
            }
        }
    }

    pub fn sample_plane_cpu(
        &self,
        src: &BandSource<'_>,
        grid_w: usize,
        grid_h: usize,
        mode: ResampleMode,
        complex_mode: Option<cogzilla_raster::ComplexMode>,
    ) -> Vec<f32> {
        let mut plane = vec![f32::NAN; grid_w * grid_h];
        self.for_each_uv(grid_w, grid_h, |i, u, v| {
            plane[i] = sample_zarr_scalar(src, u, v, 1.0, 1.0, mode, complex_mode);
        });
        plane
    }

    pub fn as_bbox_coord_source(
        &self,
        dst_w: usize,
        dst_h: usize,
    ) -> crate::gpu::BboxCoordSource<'_> {
        match self {
            Self::Separable { u_cols, v_rows } => crate::gpu::BboxCoordSource::Separable {
                u: u_cols,
                v: v_rows,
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
            Self::Exact2D { u_map, v_map } => crate::gpu::BboxCoordSource::Exact2D {
                dst_w,
                dst_h,
                u_map,
                v_map,
            },
        }
    }

    pub fn sample_plane_cpu_f64(
        &self,
        src: &BandSource<'_>,
        grid_w: usize,
        grid_h: usize,
        mode: ResampleMode,
    ) -> Vec<f64> {
        let mut plane = vec![f64::NAN; grid_w * grid_h];
        self.for_each_uv(grid_w, grid_h, |i, u, v| {
            plane[i] = sample_f64_general(src, u as f64, v as f64, mode);
        });
        plane
    }

    /// Nearest-neighbor sample into an exact 64-bit integer plane (`i64` or `u64`) without
    /// converting samples through `f64`.
    pub fn sample_plane_cpu_exact_int64(
        &self,
        win: &ZarrExactInt64Window,
        grid_w: usize,
        grid_h: usize,
    ) -> ZarrExactInt64Plane {
        let len = grid_w * grid_h;
        match win.dtype {
            SampleType::Int64 => {
                let mut vals = vec![0i64; len];
                let mut valid = vec![false; len];
                self.for_each_uv(grid_w, grid_h, |i, u, v| {
                    if let Some(val) = win.sample_nearest_i64(u as f64, v as f64) {
                        vals[i] = val;
                        valid[i] = true;
                    }
                });
                ZarrExactInt64Plane::I64 { vals, valid }
            }
            SampleType::Uint64 => {
                let mut vals = vec![0u64; len];
                let mut valid = vec![false; len];
                self.for_each_uv(grid_w, grid_h, |i, u, v| {
                    if let Some(val) = win.sample_nearest_u64(u as f64, v as f64) {
                        vals[i] = val;
                        valid[i] = true;
                    }
                });
                ZarrExactInt64Plane::U64 { vals, valid }
            }
            other => unreachable!("sample_plane_cpu_exact_int64 called for {other:?}"),
        }
    }
}

/// Exact 64-bit integer sampled plane with per-pixel validity mask, preserving full 64-bit
/// precision beyond IEEE-754 `f64`'s `±2^53` exact integer range.
#[derive(Debug, Clone)]
pub enum ZarrExactInt64Plane {
    /// Exact `i64` samples (`0` where `valid[i] == false`).
    I64 { vals: Vec<i64>, valid: Vec<bool> },
    /// Exact `u64` samples (`0` where `valid[i] == false`).
    U64 { vals: Vec<u64>, valid: Vec<bool> },
}

#[derive(Debug)]
pub struct BuiltZarrRectCoords {
    pub coords: ZarrRectCoords,
    pub grid_w: usize,
    pub grid_h: usize,
    pub wx0: u32,
    pub wy0: u32,
    pub wx1: u32,
    pub wy1: u32,
    pub lon_wrap_shift: bool,
}

/// Parameters for [`build_zarr_rect_coords`].
#[derive(Debug, Clone, Copy)]
pub struct ZarrRectCoordsParams<'a> {
    pub dst_crs: &'a CrsModel,
    pub dst_bounds: [f64; 4],
    pub geo: &'a ZarrGeo,
    pub out_w: u32,
    pub out_h: u32,
    pub halo: usize,
    pub poly_mask: Option<&'a PolygonMask>,
}

pub fn build_zarr_rect_coords(
    params: &ZarrRectCoordsParams<'_>,
) -> Result<Option<BuiltZarrRectCoords>, cogzilla_zarr::ZarrError> {
    let ZarrRectCoordsParams {
        dst_crs,
        dst_bounds,
        geo,
        out_w,
        out_h,
        halo,
        poly_mask,
    } = *params;
    let Some(plan) = plan_zarr_rect_uv(&ZarrRectUvParams {
        geo,
        dst_crs,
        dst_bounds,
        out_w,
        out_h,
        halo,
        poly_mask,
        native_preview: false,
        pad: 2,
    }) else {
        return Ok(None);
    };
    let grid_w = (out_w as usize) + 2 * halo;
    let grid_h = (out_h as usize) + 2 * halo;
    let lon_wrap_shift = geo.lon_0_360;
    let (coords, wx0, wy0, wx1, wy1) = match plan {
        ZarrRectPlan::Separable {
            u_cols,
            v_rows,
            wx0,
            wy0,
            wx1,
            wy1,
        } => (ZarrRectCoords::Separable { u_cols, v_rows }, wx0, wy0, wx1, wy1),
        ZarrRectPlan::Dense {
            u_coords,
            v_coords,
            wx0,
            wy0,
            wx1,
            wy1,
        } => (
            ZarrRectCoords::Exact2D {
                u_map: u_coords,
                v_map: v_coords,
            },
            wx0,
            wy0,
            wx1,
            wy1,
        ),
    };
    Ok(Some(BuiltZarrRectCoords {
        coords,
        grid_w,
        grid_h,
        wx0,
        wy0,
        wx1,
        wy1,
        lon_wrap_shift,
    }))
}

