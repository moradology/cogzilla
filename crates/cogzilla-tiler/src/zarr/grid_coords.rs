//! Zarr rectangular coordinate maps (`ZarrRectCoords`), polygon mask packing, and CPU samplers.

use cogzilla_kernel::{
    BandSource, ResampleMode, sample_complex_general_scaled, sample_f64_general, sample_general,
};
use cogzilla_proj::CrsModel;
use cogzilla_zarr::ZarrGeo;
use cogzilla_zonal::PolygonMask;

use super::grid::{ZarrRectPlan, plan_zarr_rect_uv};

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

pub fn crs_is_separable_axis(crs: &CrsModel) -> bool {
    matches!(
        crs,
        CrsModel::Geographic
            | CrsModel::Epsg3857
            | CrsModel::WorldMercator
            | CrsModel::CylindricalEqualArea(_)
    )
}

pub fn crs_models_exact_same(
    dst_crs: &CrsModel,
    dst_epsg: Option<u16>,
    src_crs: &CrsModel,
    src_epsg: Option<u16>,
) -> bool {
    std::ptr::eq(dst_crs, src_crs)
        || (dst_epsg.is_some() && dst_epsg == src_epsg)
        || (matches!(dst_crs, CrsModel::Epsg3857) && matches!(src_crs, CrsModel::Epsg3857))
        || (dst_crs.is_wgs84_degrees() && src_crs.is_wgs84_degrees())
}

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
}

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

pub fn pack_polygon_center_mask_bits(
    pm: &PolygonMask,
    dst_crs: &CrsModel,
    dst_bounds: [f64; 4],
    out_w: usize,
    out_h: usize,
) -> (Vec<u32>, usize) {
    let n_px = out_w * out_h;
    let [min_x, min_y, max_x, max_y] = dst_bounds;
    let step_x = (max_x - min_x) / (out_w.max(1) as f64);
    let step_y = (max_y - min_y) / (out_h.max(1) as f64);
    let mut words = vec![0u32; n_px.div_ceil(32)];
    let mut covered = 0usize;
    for py in 0..out_h {
        let dy = max_y - (py as f64 + 0.5) * step_y;
        let row_off = py * out_w;
        for px in 0..out_w {
            let dx = min_x + (px as f64 + 0.5) * step_x;
            let (lon, lat) = dst_crs.to_lonlat_deg(dx, dy);
            if lon.is_finite() && lat.is_finite() && pm.contains(lon, lat) {
                let idx = row_off + px;
                words[idx >> 5] |= 1u32 << (idx & 31);
                covered += 1;
            }
        }
    }
    (words, covered)
}

#[allow(clippy::too_many_arguments)]
pub fn build_zarr_rect_coords(
    dst_crs: &CrsModel,
    _dst_epsg: Option<u16>,
    dst_bounds: [f64; 4],
    geo: &ZarrGeo,
    _ifd_w: u32,
    _ifd_h: u32,
    out_w: u32,
    out_h: u32,
    halo: usize,
    poly_mask: Option<&PolygonMask>,
    _mask_mode_all_touched: bool,
) -> Result<Option<BuiltZarrRectCoords>, cogzilla_zarr::ZarrError> {
    let Some(plan) = plan_zarr_rect_uv(
        geo,
        dst_crs,
        dst_bounds,
        out_w,
        out_h,
        halo,
        poly_mask,
        false,
        2,
    ) else {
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

