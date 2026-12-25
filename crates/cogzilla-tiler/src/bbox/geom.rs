//! Coordinate grid geometry construction for bbox and preview renders.

use std::sync::Arc;

use crate::PolygonMask;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::ResampleMode;
use cogzilla_kernel::render::WindowAxis;
use cogzilla_proj::{CrsModel, Projection};

use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::error::TilerError;
use crate::ortho::{OrthoOptions, PrefetchedDem, ResolvedCogRpc};

use super::coord_map::BboxCoordMap;
use cogzilla_kernel::{nearest_index, nearest_index_f64};

/// Shared RPC DEM prefetch for bbox/preview renders (`bbox/geom.rs` and `exact_f64.rs`, #3318).
pub(crate) async fn prefetch_rpc_dem_for_bbox<S: CogBlockStore>(
    engine: &TilerContext<S>,
    dst_crs: &CrsModel,
    bbox: [f64; 4],
    rpc_ctx: Option<&ResolvedCogRpc>,
    ortho: &OrthoOptions,
    target_res: (f64, f64),
) -> Result<Option<PrefetchedDem>, TilerError> {
    let Some(ref dem_url) = ortho.dem_url else {
        return Ok(None);
    };
    if rpc_ctx.is_none() {
        return Ok(None);
    }
    let wgs_b = crate::ortho::wgs84_bounds_for_dst_bbox(dst_crs, bbox);
    Ok(Some(
        crate::ortho::prefetch_dem_for_wgs84_bounds(
            engine,
            dem_url,
            wgs_b,
            target_res,
            ortho.rpc_height_offset,
        )
        .await?,
    ))
}

/// Shared outside-dataset-bounds check for both `f32` (`bbox/geom.rs`) and exact `f64`
/// (`exact_f64.rs`) renders when no projected pixels landed inside the raster (#3318, #3326).
pub(crate) fn check_bbox_intersects_cog(
    primary: &OpenedCog,
    crs: &CrsModel,
    dst_crs: &CrsModel,
    bbox: [f64; 4],
    rpc_ctx: Option<&ResolvedCogRpc>,
    has_dem: bool,
) -> Result<(), TilerError> {
    let full = primary.index.full_res();
    if let Some(resolved) = rpc_ctx {
        let rb = resolved.wgs84_bounds(full);
        let wb = crate::ortho::wgs84_bounds_for_dst_bbox(dst_crs, bbox);
        if !has_dem && !crate::ortho::wgs84_boxes_intersect(rb, wb) {
            return Err(TilerError::OutOfBounds(format!(
                "request is outside dataset bounds [{:.6}, {:.6}, {:.6}, {:.6}]",
                rb[0], rb[1], rb[2], rb[3]
            )));
        }
    } else if !crate::geo::tile_box_intersects_cog(crs, full, dst_crs, bbox) {
        let rb = crate::geo::ifd_wgs84_bounds(crs, full);
        return Err(TilerError::OutOfBounds(format!(
            "request is outside dataset bounds [{:.6}, {:.6}, {:.6}, {:.6}]",
            rb[0], rb[1], rb[2], rb[3]
        )));
    }
    Ok(())
}

/// Shared direct-grid / footprint / pixel-scale geometry resolved for both `f32` (`bbox/geom.rs`)
/// and exact `f64` (`exact_f64.rs`) bbox/preview renderers (#3318).
pub(crate) struct FootprintGridParams {
    pub(crate) direct_grid: bool,
    pub(crate) footprint: Option<crate::geo::PixelFootprint>,
    pub(crate) scale_x_f64: f64,
    pub(crate) scale_y_f64: f64,
    /// How to average integers into integers. `None` for other modes and for direct grids.
    pub(crate) integer_average: Option<IntegerAverage>,
}

/// Rounded averages of integer pixels, shared by the `f32` and exact `f64` renderers so both
/// round alike (#3337).
#[derive(Debug, Clone, Copy)]
pub(crate) struct IntegerAverage {
    /// Exact source columns and rows, when no output edge cuts a source pixel.
    window: Option<(WindowAxis, WindowAxis)>,
    oblique: Option<crate::geo::PixelFootprint>,
    /// Source pixels per output pixel.
    scale: (f64, f64),
}

impl IntegerAverage {
    /// Average for output pixel `(px, py)`, whose center is `(u, v)` in the source.
    pub(crate) fn sample(
        &self,
        src: &cogzilla_kernel::BandSource<'_>,
        at: (usize, usize),
        (u, v): (f64, f64),
    ) -> f64 {
        use cogzilla_kernel::render::{round_integer_mean, sample_window_average};
        if !u.is_finite() || !v.is_finite() {
            return f64::NAN;
        }
        if let Some(window) = self.window {
            return sample_window_average(src, window, at).round();
        }
        let mode = ResampleMode::Average;
        round_integer_mean(match self.oblique {
            Some(fp) => fp.sample(src, u, v, mode),
            None => cogzilla_kernel::sample_f64_scaled(src, u, v, self.scale.0, self.scale.1, mode),
        })
    }
}

/// [`IntegerAverage`] for the `f32` renderer, whose coordinate map is too coarse for ties. It
/// projects each output center again in `f64`, as [`project_bbox_uv_f64`] does.
pub(super) struct IntegerAverageGrid {
    average: IntegerAverage,
    bbox: [f64; 4],
    dst_affine: Option<cogzilla_raster::Affine2D>,
    dlx: f64,
    dly: f64,
    src_crs: CrsModel,
    dst_crs: CrsModel,
    lon_domain: cogzilla_proj::LonDomain,
    crs_to_pixel: cogzilla_raster::Affine2D,
    /// Raster origin in its own CRS.
    origin: (f64, f64),
    gcp_poly: Option<Box<cogzilla_tiff::GcpPoly>>,
    rpc_ctx: Option<ResolvedCogRpc>,
    dem: Option<Arc<PrefetchedDem>>,
    rpc_scale: (f64, f64),
    /// Both grids share a projected CRS.
    same_projected: bool,
}

impl IntegerAverageGrid {
    pub(super) fn sample(
        &self,
        src: &cogzilla_kernel::BandSource<'_>,
        (px, py): (usize, usize),
    ) -> f64 {
        let (col, row) = (px as f64 + 0.5, py as f64 + 0.5);
        let (corner, step) = match self.dst_affine {
            Some(a) => ((a.c, a.f), (a.a * col + a.b * row, a.d * col + a.e * row)),
            None => (
                (self.bbox[0], self.bbox[3]),
                (col * self.dlx, -row * self.dly),
            ),
        };
        let ctx = crate::geo::DstToIfdUvContext {
            dst_crs: &self.dst_crs,
            src_crs: &self.src_crs,
            lon_domain: self.lon_domain,
            crs_to_pixel: &self.crs_to_pixel,
            gcp_poly: self.gcp_poly.as_deref(),
            rpc_ctx: self.rpc_ctx.as_ref(),
            dem: self.dem.as_deref(),
            rpc_scale_x: self.rpc_scale.0,
            rpc_scale_y: self.rpc_scale.1,
        };
        let uv = output_uv(&ctx, self.origin, self.same_projected, corner, step);
        self.average.sample(src, (px, py), uv)
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_footprint_grid_params(
    primary: &OpenedCog,
    ifd: &cogzilla_tiff::IfdMeta,
    crs: &CrsModel,
    dst_crs: &CrsModel,
    bbox: [f64; 4],
    dst_affine: Option<cogzilla_raster::Affine2D>,
    dlx: f64,
    dly: f64,
    w: usize,
    h: usize,
    native_preview: bool,
    resample: ResampleMode,
    poly_mask_present: bool,
    rpc_ctx: Option<&ResolvedCogRpc>,
    target_rx: f64,
    target_ry: f64,
) -> FootprintGridParams {
    // Compare forward transforms before inverting a large translated affine.
    // Identity reads can use integer grid coordinates even for rotated grids.
    let native_identity = dst_crs == crs
        && rpc_ctx.is_none()
        && ifd.gcp_poly.is_none()
        && !poly_mask_present
        && w == ifd.width as usize
        && h == ifd.height as usize
        && dst_affine.unwrap_or_else(|| {
            cogzilla_raster::Affine2D::from_gdal([bbox[0], dlx, 0., bbox[3], 0., -dly])
        }) == ifd.pixel_to_crs;
    let native_footprint = resample.is_footprint()
        && dst_crs == crs
        && rpc_ctx.is_none()
        && !poly_mask_present
        && dst_affine.is_none()
        && crate::geo::full_grid_bbox(ifd, bbox);
    let direct_grid = native_preview || native_identity || native_footprint;
    let rotated = (!direct_grid && rpc_ctx.is_none() && resample != ResampleMode::Nearest)
        .then(|| {
            let (col, row) = dst_affine.map_or(((dlx, 0.), (0., -dly)), |aff| {
                ((aff.a, aff.d), (aff.b, aff.e))
            });
            crate::geo::PixelFootprint::for_rotated_grids(ifd, crs, dst_crs, bbox, col, row)
        })
        .flatten();
    let footprint = rotated.filter(|_| resample.is_footprint());
    let same_grid = !direct_grid && dst_crs == crs && rpc_ctx.is_none();
    let window = (same_grid && resample == ResampleMode::Average && footprint.is_none())
        .then(|| {
            let (x, y) = dst_affine.map_or(((bbox[0], bbox[2]), (bbox[3], bbox[1])), |aff| {
                let (left, top) = aff.forward(0., 0.);
                let (right, bottom) = aff.forward(w as f64, h as f64);
                ((left, right), (top, bottom))
            });
            crate::geo::whole_pixel_window(ifd, x, y, (w, h))
        })
        .flatten()
        // Longitudes outside the raster may wrap around to its other side.
        .filter(|(cols, _)| {
            !crs.is_geographic()
                || (cols.start >= 0 && cols.start + i64::from(cols.size) <= i64::from(ifd.width))
        });
    let (scale_x_f64, scale_y_f64) = if direct_grid {
        (ifd.width as f64 / w as f64, ifd.height as f64 / h as f64)
    } else if let Some(fp) = footprint {
        fp.extent()
    } else if let Some(pixel) = rotated {
        pixel.kernel_scale()
    } else {
        let (ifd_rx, ifd_ry) = if let Some(resolved) = rpc_ctx {
            let full = primary.index.full_res();
            let (rx0, ry0) = resolved.model.nominal_deg_per_px();
            (
                rx0 * (full.width as f64) / (ifd.width.max(1) as f64),
                ry0 * (full.height as f64) / (ifd.height.max(1) as f64),
            )
        } else {
            (
                ifd.pixel_to_crs.a.hypot(ifd.pixel_to_crs.d),
                ifd.pixel_to_crs.b.hypot(ifd.pixel_to_crs.e),
            )
        };
        let scale = |target: f64, src: f64| {
            if target.is_finite() && target > 0.0 && src > 0.0 {
                target / src
            } else {
                1.0
            }
        };
        (scale(target_rx, ifd_rx), scale(target_ry, ifd_ry))
    };
    let integer_average = (!direct_grid
        && resample == ResampleMode::Average
        && ifd.sample_type.storable_range().is_some())
    .then(|| IntegerAverage {
        window,
        oblique: footprint.filter(|p| p.oblique()),
        scale: (scale_x_f64, scale_y_f64),
    });
    FootprintGridParams {
        direct_grid,
        footprint,
        scale_x_f64,
        scale_y_f64,
        integer_average,
    }
}

/// Shared fractional direct-grid pixel center in full `f64` precision for non-`Nearest`
/// resampling (`bbox/geom.rs` and `exact_f64.rs`, #3318).
#[inline]
pub(crate) fn direct_grid_fractional_center_f64(px: usize, src: u32, dst: usize) -> f64 {
    (px as f64 + 0.5) * (src as f64 / dst as f64) - 0.5
}

/// Direct-grid coordinate in full `f64` precision for `exact_f64.rs`: returns the exact integer
/// source index for `Nearest` (`native_nearest_index`) and the fractional center otherwise
/// (#3318).
#[inline]
pub(crate) fn direct_grid_coord_f64(
    px: usize,
    src: u32,
    dst: usize,
    resample: ResampleMode,
) -> f64 {
    if resample == ResampleMode::Nearest {
        f64::from(cogzilla_raster::native_nearest_index(px, src, dst))
    } else {
        direct_grid_fractional_center_f64(px, src, dst)
    }
}

/// Compact full-precision `f64` coordinate storage for `exact_f64.rs` (#3367):
/// - `Axes`: `O(W + H)` storage (64 KiB at 4096² vs 256 MiB dense) for direct grids and unmasked
///   same-CRS axis-aligned nearest reads.
/// - `Dense`: `O(W * H)` fallback for polygon masks, RPC/DEM, GCP, oblique, and general warps.
pub(crate) enum ExactCoords {
    Axes { u: Vec<f64>, v: Vec<f64> },
    Dense { u: Vec<f64>, v: Vec<f64> },
}

/// Borrowed row view into [`ExactCoords`], indexed as `(row.u[px], row.v[px * row.v_step])`.
#[derive(Clone, Copy)]
pub(crate) struct ExactRow<'a> {
    pub(crate) u: &'a [f64],
    pub(crate) v: &'a [f64],
    /// `0` for `Axes` (constant `v[0]` across the row), `1` for `Dense`.
    pub(crate) v_step: usize,
}

impl ExactCoords {
    #[inline]
    pub(crate) fn row(&self, py: usize, w: usize) -> ExactRow<'_> {
        match self {
            Self::Axes { u, v } => ExactRow {
                u: &u[..w],
                v: &v[py..=py],
                v_step: 0,
            },
            Self::Dense { u, v } => {
                let r = py * w..(py + 1) * w;
                ExactRow {
                    u: &u[r.clone()],
                    v: &v[r],
                    v_step: 1,
                }
            }
        }
    }

    /// Borrow the separable `u` axis when this grid is [`Self::Axes`].
    #[inline]
    pub(crate) fn u_axis(&self) -> Option<&[f64]> {
        match self {
            Self::Axes { u, .. } => Some(u.as_slice()),
            Self::Dense { .. } => None,
        }
    }
}

/// Full-precision `f64` projected `(u, v)` coordinate grid and overlap bounds for `exact_f64.rs`,
/// sharing `direct_grid`, `PolygonMask`, `prefetch_rpc_dem_for_bbox`, separable axis-aligned
/// nearest tie-biasing, and `DstToIfdUvContext` projection with `bbox/geom.rs` (#3318, #3367).
pub(crate) struct BboxUvF64Grid {
    pub(crate) coords: ExactCoords,
    pub(crate) min_u: f64,
    pub(crate) max_u: f64,
    pub(crate) min_v: f64,
    pub(crate) max_v: f64,
}

/// Input parameters for [`project_bbox_uv_f64`].
pub(crate) struct ProjectBboxUvF64Params<'a> {
    pub(crate) crs: &'a CrsModel,
    pub(crate) dst_crs: &'a CrsModel,
    pub(crate) bbox: [f64; 4],
    pub(crate) dlx: f64,
    pub(crate) dly: f64,
    pub(crate) w: usize,
    pub(crate) h: usize,
    pub(crate) direct_grid: bool,
    pub(crate) scale_x_f64: f64,
    pub(crate) scale_y_f64: f64,
    pub(crate) resample: ResampleMode,
    #[cfg_attr(not(feature = "zonal"), allow(dead_code))]
    pub(crate) poly_mask: Option<&'a PolygonMask>,
    pub(crate) rpc_ctx: Option<&'a ResolvedCogRpc>,
    pub(crate) ortho: &'a OrthoOptions,
    pub(crate) target_res: Option<(f64, f64)>,
}

/// Subtracting a large affine origin can put an exact interior pixel edge a few ULPs below the
/// nearest-neighbor tie (e.g. `15.025°`); nudge interior ties within `2 * EPSILON * |offset|`.
#[inline]
fn nearest_edge_bias(value: f64, offset: f64, size: u32) -> f64 {
    let i = (value + 0.5).round();
    if i > 0. && i < f64::from(size) && (value + 0.5 - i).abs() <= 2. * f64::EPSILON * offset.abs()
    {
        i - 0.5
    } else {
        value
    }
}

/// Project an output `(w, h)` bbox grid into full-precision `f64` IFD `(u, v)` coordinates
/// without narrowing to `f32`, sharing `direct_grid`, `PolygonMask` rasterization, RPC DEM
/// prefetch, separable nearest tie-biasing, and `DstToIfdUvContext` projection (#3318).
pub(crate) async fn project_bbox_uv_f64<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cog: &OpenedCog,
    ifd_idx: usize,
    params: ProjectBboxUvF64Params<'_>,
) -> Result<BboxUvF64Grid, TilerError> {
    let ProjectBboxUvF64Params {
        crs,
        dst_crs,
        bbox,
        dlx,
        dly,
        w,
        h,
        direct_grid,
        scale_x_f64,
        scale_y_f64,
        resample,
        #[cfg(feature = "zonal")]
        poly_mask,
        #[cfg(not(feature = "zonal"))]
            poly_mask: _,
        rpc_ctx,
        ortho,
        target_res,
    } = params;
    let ifd = &cog.index.ifds[ifd_idx];
    let is_footprint_mode = resample.is_footprint();

    if direct_grid {
        // Reuse the same centers for block planning and sampling in O(W + H) storage.
        let u: Vec<f64> = (0..w)
            .map(|px| direct_grid_coord_f64(px, ifd.width, w, resample))
            .collect();
        let v: Vec<f64> = (0..h)
            .map(|py| direct_grid_coord_f64(py, ifd.height, h, resample))
            .collect();
        let min_u = u[0];
        let max_u = u[w - 1];
        let min_v = v[0];
        let max_v = v[h - 1];
        return Ok(BboxUvF64Grid {
            coords: ExactCoords::Axes { u, v },
            min_u,
            max_u,
            min_v,
            max_v,
        });
    }

    #[cfg(feature = "zonal")]
    if let Some(pm) = poly_mask {
        pm.check_work_budget(w * h)?;
    }
    #[cfg(not(feature = "zonal"))]
    let touched_mask: Option<Vec<bool>> = None;
    #[cfg(feature = "zonal")]
    let touched_mask: Option<Vec<bool>> =
        poly_mask.map(|pm| pm.rasterize_all_touched_in_crs(w, h, bbox, dst_crs));
    let full = cog.index.full_res();
    let rpc_scale_x = (full.width as f64) / (ifd.width.max(1) as f64);
    let rpc_scale_y = (full.height as f64) / (ifd.height.max(1) as f64);
    let dem = prefetch_rpc_dem_for_bbox(
        engine,
        dst_crs,
        bbox,
        rpc_ctx,
        ortho,
        target_res.unwrap_or((1e-5, 1e-5)),
    )
    .await?;
    let lon_domain = crs.lon_domain(&ifd.pixel_to_crs, ifd.width);

    // Same-CRS axis-aligned nearest reads need only the affine; geographic grids still wrap
    // longitude. Compute both axes once; retain as O(W + H) `Axes` when unmasked, or expand into
    // `Dense` when a polygon mask is active.
    let separable_nearest = resample == ResampleMode::Nearest
        && rpc_ctx.is_none()
        && ifd.gcp_poly.is_none()
        && *crs == *dst_crs
        && ifd.crs_to_pixel.is_axis_aligned();
    if separable_nearest {
        let affine = &ifd.crs_to_pixel;
        let u_axis: Vec<f64> = (0..w)
            .map(|px| {
                let x = bbox[0] + (px as f64 + 0.5) * dlx;
                let sx = if crs.is_geographic() {
                    dst_to_src_crs(dst_crs, crs, lon_domain, x, 0.).0
                } else {
                    x
                };
                nearest_edge_bias(affine.a * sx + affine.c - 0.5, affine.c, ifd.width)
            })
            .collect();
        let v_axis: Vec<f64> = (0..h)
            .map(|py| {
                let y = bbox[3] - (py as f64 + 0.5) * dly;
                nearest_edge_bias(affine.e * y + affine.f - 0.5, affine.f, ifd.height)
            })
            .collect();
        if touched_mask.is_none() {
            let (mut min_u, mut max_u) = (f64::INFINITY, f64::NEG_INFINITY);
            for &uu in &u_axis {
                if uu.is_finite() && uu >= -1.0 && uu <= ifd.width as f64 {
                    min_u = min_u.min(uu);
                    max_u = max_u.max(uu);
                }
            }
            let (mut min_v, mut max_v) = (f64::INFINITY, f64::NEG_INFINITY);
            for &vv in &v_axis {
                if vv.is_finite() && vv >= -1.0 && vv <= ifd.height as f64 {
                    min_v = min_v.min(vv);
                    max_v = max_v.max(vv);
                }
            }
            if !min_u.is_finite() || !min_v.is_finite() {
                (min_u, max_u, min_v, max_v) = (
                    f64::INFINITY,
                    f64::NEG_INFINITY,
                    f64::INFINITY,
                    f64::NEG_INFINITY,
                );
            }
            return Ok(BboxUvF64Grid {
                coords: ExactCoords::Axes {
                    u: u_axis,
                    v: v_axis,
                },
                min_u,
                max_u,
                min_v,
                max_v,
            });
        }
        #[cfg(feature = "zonal")]
        if let Some(mask) = touched_mask.as_deref() {
            let mut us = vec![f64::NAN; w * h];
            let mut vs = vec![f64::NAN; w * h];
            let (mut min_u, mut max_u) = (f64::INFINITY, f64::NEG_INFINITY);
            let (mut min_v, mut max_v) = (f64::INFINITY, f64::NEG_INFINITY);
            for (py, &v) in v_axis.iter().enumerate() {
                for (px, &u) in u_axis.iter().enumerate() {
                    let idx = py * w + px;
                    if mask[idx] && u.is_finite() && v.is_finite() {
                        us[idx] = u;
                        vs[idx] = v;
                        if u >= -1.0 && v >= -1.0 && u <= ifd.width as f64 && v <= ifd.height as f64
                        {
                            min_u = min_u.min(u);
                            max_u = max_u.max(u);
                            min_v = min_v.min(v);
                            max_v = max_v.max(v);
                        }
                    }
                }
            }
            return Ok(BboxUvF64Grid {
                coords: ExactCoords::Dense { u: us, v: vs },
                min_u,
                max_u,
                min_v,
                max_v,
            });
        }
    }

    let mut us = vec![f64::NAN; w * h];
    let mut vs = vec![f64::NAN; w * h];
    let mut min_u = f64::INFINITY;
    let mut max_u = f64::NEG_INFINITY;
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    let uv_ctx = crate::geo::DstToIfdUvContext {
        dst_crs,
        src_crs: crs,
        lon_domain,
        crs_to_pixel: &ifd.crs_to_pixel,
        gcp_poly: ifd.gcp_poly.as_deref(),
        rpc_ctx,
        dem: dem.as_ref(),
        rpc_scale_x,
        rpc_scale_y,
    };
    let same_projected = same_projected_crs(&uv_ctx);
    let origin = (ifd.pixel_to_crs.c, ifd.pixel_to_crs.f);
    for py in 0..h {
        let step_y = -(py as f64 + 0.5) * dly;
        for px in 0..w {
            let idx = py * w + px;
            if touched_mask.as_ref().is_some_and(|mask| !mask[idx]) {
                continue;
            }
            let step = ((px as f64 + 0.5) * dlx, step_y);
            let corner = (bbox[0], bbox[3]);
            let (u, v) = output_uv(&uv_ctx, origin, same_projected, corner, step);
            if u.is_finite() && v.is_finite() {
                us[idx] = u;
                vs[idx] = v;
                let overlaps = if is_footprint_mode {
                    !cogzilla_kernel::footprint_cells(u, scale_x_f64, ifd.width as i32).is_empty()
                        && !cogzilla_kernel::footprint_cells(v, scale_y_f64, ifd.height as i32)
                            .is_empty()
                } else {
                    u >= -1.0 && v >= -1.0 && u <= ifd.width as f64 && v <= ifd.height as f64
                };
                if overlaps {
                    min_u = min_u.min(u);
                    max_u = max_u.max(u);
                    min_v = min_v.min(v);
                    max_v = max_v.max(v);
                }
            }
        }
    }

    Ok(BboxUvF64Grid {
        coords: ExactCoords::Dense { u: us, v: vs },
        min_u,
        max_u,
        min_v,
        max_v,
    })
}

pub(super) struct BboxGridGeom {
    pub(super) direct_grid: bool,
    pub(super) coord_map: BboxCoordMap,
    pub(super) footprint_sx: f32,
    pub(super) footprint_sy: f32,
    pub(super) oblique: Option<crate::geo::PixelFootprint>,
    /// Shared on the heap to keep the render futures small.
    pub(super) integer_average: Option<Arc<IntegerAverageGrid>>,
    pub(super) widen_kernel: bool,
    pub(super) tx0: u32,
    pub(super) tx1: u32,
    pub(super) ty0: u32,
    pub(super) ty1: u32,
    pub(super) grid_w: u32,
    pub(super) grid_h: u32,
    /// Inclusive block-column run inside `tx0..=tx1` that no output column samples. Set when an
    /// antimeridian-crossing read touches both raster edges so the single `[min_u, max_u]`
    /// rectangle would otherwise span the whole globe; those columns are fetched as `None`.
    pub(super) hole_cols: Option<(u32, u32)>,
    /// Projected halo ring, present whenever the request needs a halo and samples the source.
    pub(super) halo_ring: Option<HaloRingUv>,
}

/// Source `(u, v)` of the outer `halo`-wide perimeter ring of a `(w + 2*halo) x (h + 2*halo)`
/// grid, projected through the same output-to-source mapping as the interior without allocating
/// or reprojecting the `w * h` interior pixels (#3296).
#[derive(Debug, Clone)]
pub(crate) struct HaloRingUv {
    pub(crate) halo: usize,
    pub(crate) w: usize,
    pub(crate) h: usize,
    /// Layout: top `halo * (w + 2*halo)`, bottom `halo * (w + 2*halo)`,
    /// left `h * halo`, right `h * halo`.
    pub(crate) uv: Vec<(f32, f32)>,
}

impl HaloRingUv {
    /// Build a perimeter-only halo ring by invoking `project(rx, ry)` ONLY for outer border
    /// pixels (`!(ry >= halo && ry < halo + h && rx >= halo && rx < halo + w)`).
    pub(crate) fn from_fn(
        w: usize,
        h: usize,
        halo: usize,
        mut project: impl FnMut(usize, usize) -> (f32, f32),
    ) -> Self {
        let (rw, rh) = (w + 2 * halo, h + 2 * halo);
        let mut uv = Vec::with_capacity(2 * halo * rw + 2 * h * halo);
        for ry in 0..halo {
            for rx in 0..rw {
                uv.push(project(rx, ry));
            }
        }
        for ry in (halo + h)..rh {
            for rx in 0..rw {
                uv.push(project(rx, ry));
            }
        }
        for ry in halo..(halo + h) {
            for rx in 0..halo {
                uv.push(project(rx, ry));
            }
        }
        for ry in halo..(halo + h) {
            for rx in (halo + w)..rw {
                uv.push(project(rx, ry));
            }
        }
        Self { halo, w, h, uv }
    }

    #[inline]
    pub(crate) fn get(&self, halo: usize, rx: usize, ry: usize) -> (f32, f32) {
        let off = self.halo - halo;
        let px = rx + off;
        let py = ry + off;
        let rw = self.w + 2 * self.halo;
        let top_len = self.halo * rw;
        if py < self.halo {
            self.uv[py * rw + px]
        } else if py >= self.halo + self.h {
            self.uv[top_len + (py - (self.halo + self.h)) * rw + px]
        } else {
            let iy = py - self.halo;
            let side_base = 2 * top_len;
            if px < self.halo {
                self.uv[side_base + iy * self.halo + px]
            } else {
                self.uv
                    [side_base + self.h * self.halo + iy * self.halo + (px - (self.halo + self.w))]
            }
        }
    }
}

/// Constant-memory accumulator finding the unique uncovered interior block-column run in
/// `tx0..=tx1` wider than `tiles_across / 2` (an antimeridian wrap), without allocating a
/// raster-width bitmap (#3367).
struct AntimeridianGap {
    tx0: u32,
    tx1: u32,
    mid: u64,
    lo: u64,
    end: u64,
    hit_mid: bool,
}

impl AntimeridianGap {
    #[inline]
    fn new(tx0: u32, tx1: u32) -> Self {
        debug_assert!(
            tx0 <= tx1,
            "AntimeridianGap requires tx0 <= tx1 ({tx0}..={tx1})"
        );
        let l = u64::from(tx0);
        let r = u64::from(tx1);
        Self {
            tx0,
            tx1,
            mid: l + r.saturating_sub(l) / 2,
            lo: l,
            end: r + 1,
            hit_mid: false,
        }
    }

    #[inline]
    fn cover(&mut self, a: u32, b: u32) {
        let a = u64::from(a.clamp(self.tx0, self.tx1));
        let b = u64::from(b.clamp(self.tx0, self.tx1));
        if b < self.mid {
            self.lo = self.lo.max(b + 1);
        } else if a > self.mid {
            self.end = self.end.min(a);
        } else {
            self.hit_mid = true;
        }
    }

    #[inline]
    fn hole(self, tiles_across: u32) -> Option<(u32, u32)> {
        if tiles_across < 2
            || self.tx1 <= self.tx0
            || self.hit_mid
            || self.end <= self.lo
            || self.end - self.lo <= u64::from(tiles_across / 2)
        {
            return None;
        }
        Some((self.lo as u32, (self.end - 1) as u32))
    }
}

/// Shared constant-memory antimeridian hole detector over any finite coordinate iterator (#3367).
pub(crate) fn antimeridian_hole_iter<T: Copy + PartialEq>(
    us: impl Iterator<Item = T>,
    is_finite: fn(T) -> bool,
    (tx0, tx1): (u32, u32),
    tiles_across: u32,
    tile_width: u32,
    mut col_bounds: impl FnMut(T) -> (u32, u32),
) -> Option<(u32, u32)> {
    if tiles_across < 2 || tx1 <= tx0 {
        return None;
    }
    let mut gap = AntimeridianGap::new(tx0, tx1);
    let mut last: Option<T> = None;
    for u in us.filter(|&u| is_finite(u)) {
        if last == Some(u) {
            continue;
        }
        last = Some(u);
        let (c0, c1) = col_bounds(u);
        gap.cover(c0 / tile_width, c1 / tile_width);
    }
    gap.hole(tiles_across)
}

pub fn select_ifd_for_bbox<S: CogBlockStore>(
    engine: &TilerContext<S>,
    primary: &OpenedCog,
    bbox: [f64; 4],
    dst_crs: &cogzilla_proj::CrsModel,
    native_preview: bool,
    w: usize,
    h: usize,
) -> Result<(cogzilla_proj::CrsModel, usize, f64, f64, f64, f64), TilerError> {
    select_ifd_for_bbox_with_affine(
        engine,
        primary,
        bbox,
        None,
        dst_crs,
        ResampleMode::Nearest,
        native_preview,
        w,
        h,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn select_ifd_for_bbox_with_affine<S: CogBlockStore>(
    engine: &TilerContext<S>,
    primary: &OpenedCog,
    bbox: [f64; 4],
    dst_affine: Option<cogzilla_raster::Affine2D>,
    dst_crs: &cogzilla_proj::CrsModel,
    resample: ResampleMode,
    native_preview: bool,
    w: usize,
    h: usize,
    rpc: Option<&ResolvedCogRpc>,
) -> Result<(cogzilla_proj::CrsModel, usize, f64, f64, f64, f64), TilerError> {
    let is_nearest = resample == ResampleMode::Nearest;
    let crs = if native_preview && !primary.index.is_georeferenced() {
        cogzilla_proj::CrsModel::WGS84
    } else {
        engine.get_or_build_crs(primary)?
    };

    let (cx, cy, step_xx, step_xy, step_yx, step_yy, dlx, dly) = if let Some(aff) = dst_affine {
        let (cx, cy) = aff.forward(0.5 * (w as f64), 0.5 * (h as f64));
        (
            cx,
            cy,
            aff.a,
            aff.d,
            aff.b,
            aff.e,
            aff.a.hypot(aff.d),
            aff.b.hypot(aff.e),
        )
    } else {
        let dlx = (bbox[2] - bbox[0]) / (w as f64);
        let dly = (bbox[3] - bbox[1]) / (h as f64);
        (
            0.5 * (bbox[0] + bbox[2]),
            0.5 * (bbox[1] + bbox[3]),
            dlx,
            0.0,
            0.0,
            dly,
            dlx,
            dly,
        )
    };

    let (ifd_idx, target_rx, target_ry) = if let Some(rpc) = rpc {
        let (rx, ry) = crate::ortho::target_deg_res_for_bbox(dst_crs, bbox, w, h);
        (
            crate::ortho::select_rpc_ifd(&primary.index, &rpc.model, rx, ry, is_nearest),
            rx,
            ry,
        )
    } else if native_preview {
        primary.index.select_preview_ifd(w, h, is_nearest)
    } else if *dst_crs == crs && !crs.is_geographic() {
        // Native projected units already describe the target pixel vectors.
        let (c_step, r_step) = if h <= 1 && w > 1 {
            ((step_xx, step_xy), (step_xx, step_xy))
        } else if w <= 1 && h > 1 {
            ((step_yx, step_yy), (step_yx, step_yy))
        } else {
            ((step_xx, step_xy), (step_yx, step_yy))
        };
        let ifd_idx = primary
            .index
            .select_ifd_for_steps(c_step, r_step, is_nearest);
        (ifd_idx, dlx, dly)
    } else {
        let to_src_crs = |x: f64, y: f64| -> (f64, f64) {
            match *dst_crs {
                cogzilla_proj::CrsModel::WEB_MERCATOR => {
                    cogzilla_proj::tiles::from_3857(&crs, x, y)
                }
                cogzilla_proj::CrsModel::WGS84 => {
                    let lon = if x > 180.0 { x - 360.0 } else { x };
                    crs.from_lonlat_deg_raw(lon, y)
                }
                _ => {
                    let (lon, lat) = dst_crs.to_lonlat_deg_raw(x, y);
                    if lon.is_finite() && lat.is_finite() {
                        crs.from_lonlat_deg_raw(lon, lat)
                    } else {
                        (f64::NAN, f64::NAN)
                    }
                }
            }
        };

        // Estimate target CRS resolution to pick optimal overview IFD.
        // Probe bbox center first; if out of CRS domain (e.g. WorldCRS84Quad z=0/1 on a UTM COG >75°
        // from center), fall back to the raster's own center clamped into bbox, then 4 quadrant probes.
        // Source CRS vectors spanned by one output column and row at `(px, py)`.
        let probe_steps = |px: f64, py: f64| -> ((f64, f64), (f64, f64)) {
            let (s0x, s0y) = to_src_crs(px, py);
            let (s1x, s1y) = to_src_crs(px + step_xx, py + step_xy);
            let (s2x, s2y) = to_src_crs(px + step_yx, py + step_yy);
            let dx1 = if crs.is_geographic() {
                (s1x - s0x + 180.0).rem_euclid(360.0) - 180.0
            } else {
                s1x - s0x
            };
            let dx2 = if crs.is_geographic() {
                (s2x - s0x + 180.0).rem_euclid(360.0) - 180.0
            } else {
                s2x - s0x
            };
            ((dx1, s1y - s0y), (dx2, s2y - s0y))
        };
        let lengths = |(col, row): ((f64, f64), (f64, f64))| -> (f64, f64) {
            (col.0.hypot(col.1), row.0.hypot(row.1))
        };
        let mut steps = probe_steps(cx, cy);
        let (mut target_rx, mut target_ry) = lengths(steps);
        if !target_rx.is_finite() || !target_ry.is_finite() {
            let full = primary.index.full_res();
            let rb = crate::geo::ifd_wgs84_bounds(&crs, full);
            let (mut rcx_raw, rcy_raw) =
                dst_crs.from_lonlat_deg_raw(0.5 * (rb[0] + rb[2]), 0.5 * (rb[1] + rb[3]));
            if dst_crs.is_geographic() && rcx_raw < bbox[0] && rcx_raw + 360.0 <= bbox[2] {
                rcx_raw += 360.0;
            }
            let rcx = rcx_raw.clamp(bbox[0], bbox[2]);
            let rcy = rcy_raw.clamp(bbox[1], bbox[3]);
            let probes = [
                (rcx, rcy),
                (
                    bbox[0] + 0.25 * (bbox[2] - bbox[0]),
                    bbox[1] + 0.25 * (bbox[3] - bbox[1]),
                ),
                (
                    bbox[0] + 0.75 * (bbox[2] - bbox[0]),
                    bbox[1] + 0.25 * (bbox[3] - bbox[1]),
                ),
                (
                    bbox[0] + 0.25 * (bbox[2] - bbox[0]),
                    bbox[1] + 0.75 * (bbox[3] - bbox[1]),
                ),
                (
                    bbox[0] + 0.75 * (bbox[2] - bbox[0]),
                    bbox[1] + 0.75 * (bbox[3] - bbox[1]),
                ),
            ];
            for (px, py) in probes {
                let probe = probe_steps(px, py);
                let (rx, ry) = lengths(probe);
                if rx.is_finite() && ry.is_finite() && rx > 0.0 && ry > 0.0 {
                    steps = probe;
                    target_rx = rx;
                    target_ry = ry;
                    break;
                }
            }
        }
        let (c_step, r_step) = if h <= 1 && w > 1 {
            (steps.0, steps.0)
        } else if w <= 1 && h > 1 {
            (steps.1, steps.1)
        } else {
            steps
        };
        (
            primary
                .index
                .select_ifd_for_steps(c_step, r_step, is_nearest),
            target_rx,
            target_ry,
        )
    };
    Ok((crs, ifd_idx, dlx, dly, target_rx, target_ry))
}

fn is_separable_crs(crs: &CrsModel) -> bool {
    crs.datum_bridge().is_wgs84()
        && matches!(
            crs.projection(),
            Projection::Geographic
                | Projection::WebMercator
                | Projection::WorldMercator
                | Projection::CylindricalEqualArea(_)
        )
}

pub(super) use crate::geo::{dst_to_src_crs, project_dst_to_ifd_uv};

/// Whether both grids share a projected CRS, so no output coordinate needs reprojecting.
fn same_projected_crs(ctx: &crate::geo::DstToIfdUvContext<'_>) -> bool {
    ctx.rpc_ctx.is_none() && !ctx.src_crs.is_geographic() && ctx.dst_crs == ctx.src_crs
}

/// Source center of the output pixel `step` away from the output's `corner`, both in the
/// destination CRS. Unlike [`project_dst_to_ifd_uv`] it keeps exact ties: when `same_projected`,
/// there is no round trip through lon/lat, and the raster's `origin` leaves `corner` before
/// `step` joins it, so no sum is rounded at the size of the coordinates.
fn output_uv(
    ctx: &crate::geo::DstToIfdUvContext<'_>,
    origin: (f64, f64),
    same_projected: bool,
    corner: (f64, f64),
    step: (f64, f64),
) -> (f64, f64) {
    let (x, y) = (corner.0 + step.0, corner.1 + step.1);
    if ctx.rpc_ctx.is_some() || (ctx.gcp_poly.is_some() && !same_projected) {
        return project_dst_to_ifd_uv(ctx, x, y);
    }
    let (dx, dy) = if let Some(poly) = ctx.gcp_poly {
        let (col, row) = poly.crs_to_pixel(x, y);
        return (col - 0.5, row - 0.5);
    } else if same_projected {
        (
            (corner.0 - origin.0) + step.0,
            (corner.1 - origin.1) + step.1,
        )
    } else {
        let (x, y) = dst_to_src_crs(ctx.dst_crs, ctx.src_crs, ctx.lon_domain, x, y);
        if !x.is_finite() || !y.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        (x - origin.0, y - origin.1)
    };
    let a = ctx.crs_to_pixel;
    (a.a * dx + a.b * dy - 0.5, a.d * dx + a.e * dy - 0.5)
}

pub(super) struct BboxGridGeomParams<'a> {
    pub crs: &'a CrsModel,
    pub ifd_idx: usize,
    pub bbox: [f64; 4],
    pub dst_affine: Option<cogzilla_raster::Affine2D>,
    pub dst_crs: &'a CrsModel,
    pub native_preview: bool,
    pub w: usize,
    pub h: usize,
    pub dlx: f64,
    pub dly: f64,
    pub target_rx: f64,
    pub target_ry: f64,
    pub poly_mask: Option<&'a PolygonMask>,
    pub resample: ResampleMode,
    pub halo_out_px: usize,
    pub ortho: &'a OrthoOptions,
    pub rpc_ctx: Option<ResolvedCogRpc>,
}

/// `(min_u, max_u, min_v, max_v)` of an output that samples no source pixel.
const NO_UV_BOUNDS: (f32, f32, f32, f32) = (
    f32::INFINITY,
    f32::NEG_INFINITY,
    f32::INFINITY,
    f32::NEG_INFINITY,
);

pub(super) async fn build_bbox_grid_geom<S: CogBlockStore>(
    engine: &TilerContext<S>,
    admission: &super::core::BboxAdmission,
    primary: &OpenedCog,
    params: BboxGridGeomParams<'_>,
) -> Result<BboxGridGeom, TilerError> {
    let BboxGridGeomParams {
        crs,
        ifd_idx,
        bbox,
        dst_affine,
        dst_crs,
        native_preview,
        w,
        h,
        dlx,
        dly,
        target_rx,
        target_ry,
        poly_mask,
        resample,
        halo_out_px,
        ortho,
        rpc_ctx,
    } = params;
    #[cfg(feature = "zonal")]
    let coverage = || poly_mask.map(|pm| pm.rasterize_all_touched_bits_in_crs(w, h, bbox, dst_crs));
    #[cfg(not(feature = "zonal"))]
    let coverage = || None::<(Vec<u32>, usize)>;
    let ifd = &primary.index.ifds[ifd_idx];
    let dem: Option<Arc<PrefetchedDem>> = prefetch_rpc_dem_for_bbox(
        engine,
        dst_crs,
        bbox,
        rpc_ctx.as_ref(),
        ortho,
        (target_rx, target_ry),
    )
    .await?
    .map(Arc::new);

    let FootprintGridParams {
        direct_grid,
        footprint,
        scale_x_f64,
        scale_y_f64,
        integer_average,
    } = resolve_footprint_grid_params(
        primary,
        ifd,
        crs,
        dst_crs,
        bbox,
        dst_affine,
        dlx,
        dly,
        w,
        h,
        native_preview,
        resample,
        poly_mask.is_some(),
        rpc_ctx.as_ref(),
        target_rx,
        target_ry,
    );
    let (footprint_sx, footprint_sy) = if direct_grid || footprint.is_some() {
        (scale_x_f64 as f32, scale_y_f64 as f32)
    } else {
        (scale_x_f64.max(1e-3) as f32, scale_y_f64.max(1e-3) as f32)
    };

    let is_footprint_mode = resample.is_footprint();
    let (margin_x, margin_y) = if is_footprint_mode {
        (0.5 + 0.5 * footprint_sx, 0.5 + 0.5 * footprint_sy)
    } else {
        (1.0, 1.0)
    };
    let u_limit = (ifd.width as f64 + f64::from(margin_x) - 1.0) as f32;
    let v_limit = (ifd.height as f64 + f64::from(margin_y) - 1.0) as f32;
    // Keep fractional coordinates when their f32 representation selects the same cell;
    // bias f64 half-boundaries by 1e-11 so affine cancellation doesn't drop exact ties.
    const NEAREST_BOUNDARY_EPS: f64 = 1e-11;
    let compact = move |c: f64| {
        let narrow = c as f32;
        if resample == ResampleMode::Nearest {
            let idx = nearest_index_f64(c + NEAREST_BOUNDARY_EPS);
            if nearest_index(narrow) != idx {
                return idx as f32;
            }
        }
        narrow
    };
    let (coord_map, min_u, max_u, min_v, max_v) = if direct_grid {
        let center = |px, src, dst| {
            if resample == ResampleMode::Nearest {
                cogzilla_kernel::render::native_center_f32(px, src, dst)
            } else {
                direct_grid_fractional_center_f64(px, src, dst) as f32
            }
        };
        let u_cols: Vec<f32> = (0..w).map(|px| center(px, ifd.width, w)).collect();
        let v_rows: Vec<f32> = (0..h).map(|py| center(py, ifd.height, h)).collect();
        let min_u = u_cols.first().copied().unwrap_or(0.0);
        let max_u = u_cols.last().copied().unwrap_or(0.0);
        let min_v = v_rows.first().copied().unwrap_or(0.0);
        let max_v = v_rows.last().copied().unwrap_or(0.0);
        (
            BboxCoordMap::Separable { u_cols, v_rows },
            min_u,
            max_u,
            min_v,
            max_v,
        )
    } else {
        // A raster read in its own projected CRS (UTM, LAEA, Albers, LCC, ...) is the plain
        // affine of its grid: no round trip through lon/lat, so exact nearest ties stay exact.
        let same_projected_crs = !crs.is_geographic() && dst_crs == crs;
        let is_separable_fast = dst_affine.is_none()
            && rpc_ctx.is_none()
            && ifd.gcp_poly.is_none()
            && ifd.crs_to_pixel.is_axis_aligned()
            && (same_projected_crs || (is_separable_crs(dst_crs) && is_separable_crs(crs)));
        if is_separable_fast {
            let lon_domain = crs.lon_domain(&ifd.pixel_to_crs, ifd.width);
            let crs_to_pixel = ifd.crs_to_pixel;
            let to_src = |x: f64, y: f64| {
                if same_projected_crs {
                    (x, y)
                } else {
                    dst_to_src_crs(dst_crs, crs, lon_domain, x, y)
                }
            };
            let (origin_x, origin_y) = match dst_crs.projection() {
                Projection::CylindricalEqualArea(cea) => {
                    (cea.false_easting(), cea.false_northing())
                }
                _ => (0.0, 0.0),
            };
            let mut u_cols = vec![f32::NAN; w];
            let mut min_u = f32::INFINITY;
            let mut max_u = f32::NEG_INFINITY;
            for (px, slot) in u_cols.iter_mut().enumerate() {
                let x_coord = bbox[0] + (px as f64 + 0.5) * dlx;
                let (sx, _) = to_src(x_coord, origin_y);
                if sx.is_finite() {
                    let uu = compact(crs_to_pixel.a * sx + crs_to_pixel.c - 0.5);
                    if uu >= -margin_x && uu <= u_limit {
                        *slot = uu;
                        min_u = min_u.min(uu);
                        max_u = max_u.max(uu);
                    }
                }
            }
            let mut v_rows = vec![f32::NAN; h];
            let mut min_v = f32::INFINITY;
            let mut max_v = f32::NEG_INFINITY;
            for (py, slot) in v_rows.iter_mut().enumerate() {
                let y_coord = bbox[3] - (py as f64 + 0.5) * dly;
                let (_, sy) = to_src(origin_x, y_coord);
                if sy.is_finite() {
                    let vv = compact(crs_to_pixel.e * sy + crs_to_pixel.f - 0.5);
                    if vv >= -margin_y && vv <= v_limit {
                        *slot = vv;
                        min_v = min_v.min(vv);
                        max_v = max_v.max(vv);
                    }
                }
            }
            if !min_u.is_finite() || !min_v.is_finite() {
                (min_u, max_u, min_v, max_v) = NO_UV_BOUNDS;
            }
            let coord_map = if let Some((mask_bits, covered)) = coverage() {
                if covered == 0 {
                    (min_u, max_u, min_v, max_v) = NO_UV_BOUNDS;
                }
                BboxCoordMap::SeparableMasked {
                    u_cols,
                    v_rows,
                    mask_bits,
                }
            } else {
                BboxCoordMap::Separable { u_cols, v_rows }
            };
            (coord_map, min_u, max_u, min_v, max_v)
        } else {
            let geos_near_limb = match crs.projection() {
                Projection::Geostationary(p) => {
                    // sin(max limb angle) == a / (a + h)
                    let limb_cos = p.max_limb_angle_rad().sin() + 0.08;
                    let geos_lon0 = p.lon0_deg().to_radians();
                    let sample_near_limb = |x: f64, y: f64| -> bool {
                        let (lon_deg, lat_deg) = match *dst_crs {
                            CrsModel::WEB_MERCATOR => cogzilla_proj::mercator_to_lonlat_deg(x, y),
                            CrsModel::WGS84 => (x, y),
                            _ => dst_crs.to_lonlat_deg_raw(x, y),
                        };
                        if !lon_deg.is_finite() || !lat_deg.is_finite() {
                            return true;
                        }
                        let cos_psi =
                            lat_deg.to_radians().cos() * (lon_deg.to_radians() - geos_lon0).cos();
                        cos_psi < limb_cos
                    };
                    let cx = 0.5 * (bbox[0] + bbox[2]);
                    let cy = 0.5 * (bbox[1] + bbox[3]);
                    sample_near_limb(bbox[0], bbox[1])
                        || sample_near_limb(bbox[2], bbox[1])
                        || sample_near_limb(bbox[0], bbox[3])
                        || sample_near_limb(bbox[2], bbox[3])
                        || sample_near_limb(cx, cy)
                }
                _ => false,
            };
            let full_res = primary.index.full_res();
            let rpc_scale_x = (full_res.width as f64) / (ifd.width.max(1) as f64);
            let rpc_scale_y = (full_res.height as f64) / (ifd.height.max(1) as f64);
            let lon_domain = crs.lon_domain(&ifd.pixel_to_crs, ifd.width);

            let grid2d_fast = if ifd.gcp_poly.is_none()
                && dem.is_none()
                && resample != ResampleMode::Nearest
                && !geos_near_limb
                && !matches!(dst_crs.projection(), Projection::Geostationary(_))
            {
                let uv_ctx = crate::geo::DstToIfdUvContext {
                    dst_crs,
                    src_crs: crs,
                    lon_domain,
                    crs_to_pixel: &ifd.crs_to_pixel,
                    gcp_poly: None,
                    rpc_ctx: rpc_ctx.as_ref(),
                    dem: dem.as_deref(),
                    rpc_scale_x,
                    rpc_scale_y,
                };
                let project_px = |px_f: f64, py_f: f64| {
                    let (x_coord, y_coord) = match dst_affine {
                        Some(aff) => aff.forward(px_f + 0.5, py_f + 0.5),
                        None => (bbox[0] + (px_f + 0.5) * dlx, bbox[3] - (py_f + 0.5) * dly),
                    };
                    project_dst_to_ifd_uv(&uv_ctx, x_coord, y_coord)
                };
                if let Some(grid) = cogzilla_proj::ControlGrid::try_build_at(
                    Default::default(),
                    w,
                    h,
                    ifd.width,
                    ifd.height,
                    project_px,
                ) {
                    let (grid_u, grid_v) = grid.into_knots();
                    use cogzilla_raster::grid::{GRID_CELLS, eval_grid_cell};
                    let cell_x = w as f64 / GRID_CELLS as f64;
                    let cell_y = h as f64 / GRID_CELLS as f64;
                    let accurate_at = |(gx, gy): (usize, usize)| {
                        let (ex_u, ex_v) =
                            project_px((gx as f64 + 0.5) * cell_x, (gy as f64 + 0.5) * cell_y);
                        let (bi_u, bi_v) = eval_grid_cell(&grid_u, &grid_v, gx, gy, 0.5, 0.5);
                        (ex_u - f64::from(bi_u)).abs() <= 0.05
                            && (ex_v - f64::from(bi_v)).abs() <= 0.05
                    };
                    let accurate = if rpc_ctx.is_some() {
                        (0..GRID_CELLS).all(|gy| (0..GRID_CELLS).all(|gx| accurate_at((gx, gy))))
                    } else {
                        [(3, 3), (11, 3), (3, 11), (11, 11)]
                            .into_iter()
                            .all(accurate_at)
                    };
                    if accurate {
                        let (mut min_u, mut max_u, mut min_v, mut max_v) =
                            cogzilla_raster::grid::grid_uv_bounds(&grid_u, &grid_v, w, h);
                        if max_u < -margin_x
                            || min_u > u_limit
                            || max_v < -margin_y
                            || min_v > v_limit
                        {
                            (min_u, max_u, min_v, max_v) = NO_UV_BOUNDS;
                        }
                        let coord_map = if let Some((mask_bits, covered)) = coverage() {
                            if covered == 0 {
                                (min_u, max_u, min_v, max_v) = NO_UV_BOUNDS;
                            }
                            BboxCoordMap::Grid2DMasked {
                                grid_u,
                                grid_v,
                                mask_bits,
                            }
                        } else {
                            BboxCoordMap::Grid2D { grid_u, grid_v }
                        };
                        Some((coord_map, min_u, max_u, min_v, max_v))
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };

            if let Some(res) = grid2d_fast {
                res
            } else {
                let crs = crs.clone();
                let dst_crs = dst_crs.clone();
                let crs_to_pixel = ifd.crs_to_pixel;
                let gcp_poly = ifd.gcp_poly.clone();
                let ifd_width = ifd.width;
                let ifd_height = ifd.height;
                let rpc_ctx = rpc_ctx.clone();
                let dem = dem.clone();
                #[cfg(feature = "zonal")]
                let poly_mask_owned = poly_mask.cloned();
                let build_uv_maps = move |probe: &cogzilla_rt::work::CancelProbe| {
                    #[cfg(feature = "zonal")]
                    let touched_mask: Option<Vec<bool>> = poly_mask_owned
                        .as_ref()
                        .map(|pm| pm.rasterize_all_touched_in_crs(w, h, bbox, &dst_crs));
                    #[cfg(not(feature = "zonal"))]
                    let touched_mask: Option<Vec<bool>> = None;
                    let uv_ctx = crate::geo::DstToIfdUvContext {
                        dst_crs: &dst_crs,
                        src_crs: &crs,
                        lon_domain,
                        crs_to_pixel: &crs_to_pixel,
                        gcp_poly: gcp_poly.as_deref(),
                        rpc_ctx: rpc_ctx.as_ref(),
                        dem: dem.as_deref(),
                        rpc_scale_x,
                        rpc_scale_y,
                    };
                    let dst_to_ifd_uv = |x_coord: f64, y_coord: f64| {
                        project_dst_to_ifd_uv(&uv_ctx, x_coord, y_coord)
                    };
                    let mut u_map = vec![f32::NAN; w * h];
                    let mut v_map = vec![f32::NAN; w * h];
                    let mut min_u = f32::INFINITY;
                    let mut max_u = f32::NEG_INFINITY;
                    let mut min_v = f32::INFINITY;
                    let mut max_v = f32::NEG_INFINITY;
                    let ifd_w_f = ifd_width as f32;
                    let ifd_h_f = ifd_height as f32;

                    const STEP: usize = 16;
                    let gw = w.div_ceil(STEP) + 1;
                    let gh = h.div_ceil(STEP) + 1;
                    let mut grid_u = vec![f64::NAN; gw * gh];
                    let mut grid_v = vec![f64::NAN; gw * gh];
                    let dst_xy = |col: f64, row: f64| -> (f64, f64) {
                        match dst_affine {
                            Some(aff) => aff.forward(col, row),
                            None => (bbox[0] + col * dlx, bbox[3] - row * dly),
                        }
                    };
                    for gy in 0..gh {
                        probe.check()?;
                        let row = (gy * STEP).min(h) as f64;
                        for gx in 0..gw {
                            let col = (gx * STEP).min(w) as f64;
                            let (x_coord, y_coord) = dst_xy(col, row);
                            let (u, v) = dst_to_ifd_uv(x_coord, y_coord);
                            if u.is_finite() && v.is_finite() {
                                grid_u[gy * gw + gx] = u;
                                grid_v[gy * gw + gx] = v;
                            }
                        }
                    }

                    let mid_tol = if rpc_ctx.is_some() { 0.05 } else { 1e-3 };
                    for gy in 0..(gh - 1) {
                        probe.check()?;
                        let y0 = gy * STEP;
                        let y1 = ((gy + 1) * STEP).min(h);
                        if y0 >= y1 {
                            continue;
                        }
                        let inv_dy = 1.0 / ((y1 - y0) as f64);
                        for gx in 0..(gw - 1) {
                            let x0 = gx * STEP;
                            let x1 = ((gx + 1) * STEP).min(w);
                            if x0 >= x1 {
                                continue;
                            }
                            let inv_dx = 1.0 / ((x1 - x0) as f64);
                            let i00 = gy * gw + gx;
                            let (u00, u10, u01, u11) = (
                                grid_u[i00],
                                grid_u[i00 + 1],
                                grid_u[i00 + gw],
                                grid_u[i00 + gw + 1],
                            );
                            let (v00, v10, v01, v11) = (
                                grid_v[i00],
                                grid_v[i00 + 1],
                                grid_v[i00 + gw],
                                grid_v[i00 + gw + 1],
                            );
                            let all_finite = dem.is_none()
                                && u00.is_finite()
                                && u10.is_finite()
                                && u01.is_finite()
                                && u11.is_finite()
                                && v00.is_finite()
                                && v10.is_finite()
                                && v01.is_finite()
                                && v11.is_finite();

                            let mut use_bilinear = all_finite;
                            if all_finite {
                                let cu_min = u00.min(u10).min(u01).min(u11) as f32;
                                let cu_max = u00.max(u10).max(u01).max(u11) as f32;
                                let cv_min = v00.min(v10).min(v01).min(v11) as f32;
                                let cv_max = v00.max(v10).max(v01).max(v11) as f32;
                                let jump_exceeded = (cu_max - cu_min) > 0.35 * ifd_w_f.max(4.0)
                                    || (cv_max - cv_min) > 0.35 * ifd_h_f.max(4.0);
                                if jump_exceeded {
                                    use_bilinear = false;
                                } else {
                                    let (x_sub, y_sub) =
                                        dst_xy(0.5 * (x0 + x1) as f64, 0.5 * (y0 + y1) as f64);
                                    let (mu, mv) = dst_to_ifd_uv(x_sub, y_sub);
                                    let u_bi = 0.25 * (u00 + u10 + u01 + u11);
                                    let v_bi = 0.25 * (v00 + v10 + v01 + v11);
                                    if !mu.is_finite()
                                        || !mv.is_finite()
                                        || (mu - u_bi).abs() > mid_tol
                                        || (mv - v_bi).abs() > mid_tol
                                    {
                                        use_bilinear = false;
                                    } else if cu_max < -margin_x
                                        || cu_min > u_limit
                                        || cv_max < -margin_y
                                        || cv_min > v_limit
                                    {
                                        continue;
                                    }
                                }
                            }

                            for py in y0..y1 {
                                let row_off = py * w;
                                let ty = (py as f64 + 0.5 - y0 as f64) * inv_dy;
                                if use_bilinear {
                                    let ul = u00 + (u01 - u00) * ty;
                                    let ur = u10 + (u11 - u10) * ty;
                                    let vl = v00 + (v01 - v00) * ty;
                                    let vr = v10 + (v11 - v10) * ty;
                                    let du = (ur - ul) * inv_dx;
                                    let dv = (vr - vl) * inv_dx;
                                    let mut u_cur = ul + 0.5 * du;
                                    let mut v_cur = vl + 0.5 * dv;
                                    for px in x0..x1 {
                                        if touched_mask.as_ref().is_none_or(|tm| tm[row_off + px]) {
                                            let (uu, vv) = (compact(u_cur), compact(v_cur));
                                            if uu >= -margin_x
                                                && uu <= u_limit
                                                && vv >= -margin_y
                                                && vv <= v_limit
                                            {
                                                u_map[row_off + px] = uu;
                                                v_map[row_off + px] = vv;
                                                min_u = min_u.min(uu);
                                                max_u = max_u.max(uu);
                                                min_v = min_v.min(vv);
                                                max_v = max_v.max(vv);
                                            }
                                        }
                                        u_cur += du;
                                        v_cur += dv;
                                    }
                                } else {
                                    for px in x0..x1 {
                                        if touched_mask.as_ref().is_some_and(|tm| !tm[row_off + px])
                                        {
                                            continue;
                                        }
                                        let (x_coord, y_coord) =
                                            dst_xy(px as f64 + 0.5, py as f64 + 0.5);
                                        let (u, v) = dst_to_ifd_uv(x_coord, y_coord);
                                        let (uu, vv) = (compact(u), compact(v));
                                        if uu >= -margin_x
                                            && uu <= u_limit
                                            && vv >= -margin_y
                                            && vv <= v_limit
                                        {
                                            u_map[row_off + px] = uu;
                                            v_map[row_off + px] = vv;
                                            min_u = min_u.min(uu);
                                            max_u = max_u.max(uu);
                                            min_v = min_v.min(vv);
                                            max_v = max_v.max(vv);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    Ok((u_map, v_map, min_u, max_u, min_v, max_v))
                };
                let (u_map, v_map, min_u, max_u, min_v, max_v) =
                    if w * h >= 65_536 || poly_mask.is_some() {
                        admission.run(engine, build_uv_maps).await?
                    } else {
                        build_uv_maps(&crate::work::current_cancel_probe())?
                    };
                (
                    BboxCoordMap::Exact2D { u_map, v_map },
                    min_u,
                    max_u,
                    min_v,
                    max_v,
                )
            }
        }
    };

    let empty_but_overlapping = if !min_u.is_finite() {
        check_bbox_intersects_cog(primary, crs, dst_crs, bbox, rpc_ctx.as_ref(), dem.is_some())?;
        true
    } else {
        false
    };

    let same_projected_crs = !crs.is_geographic() && dst_crs == crs;
    // Always projected, never extrapolated: stepping `f32` neighbours outwards drifts across
    // source pixel boundaries, and those samples would fall outside the fetched blocks (#3296).
    let halo_ring = (halo_out_px > 0 && !empty_but_overlapping).then(|| {
        let full_res = primary.index.full_res();
        let lon_domain = crs.lon_domain(&ifd.pixel_to_crs, ifd.width);
        let uv_ctx = crate::geo::DstToIfdUvContext {
            dst_crs,
            src_crs: crs,
            lon_domain,
            crs_to_pixel: &ifd.crs_to_pixel,
            gcp_poly: ifd.gcp_poly.as_deref(),
            rpc_ctx: rpc_ctx.as_ref(),
            dem: dem.as_deref(),
            rpc_scale_x: (full_res.width as f64) / (ifd.width.max(1) as f64),
            rpc_scale_y: (full_res.height as f64) / (ifd.height.max(1) as f64),
        };
        let same_projected = self::same_projected_crs(&uv_ctx);
        let separable_ring = !direct_grid
            && dst_affine.is_none()
            && matches!(
                coord_map,
                BboxCoordMap::Separable { .. } | BboxCoordMap::SeparableMasked { .. }
            );
        let (origin_x, origin_y) = match dst_crs.projection() {
            Projection::CylindricalEqualArea(cea) => (cea.false_easting(), cea.false_northing()),
            _ => (0.0, 0.0),
        };
        let origin = (ifd.pixel_to_crs.c, ifd.pixel_to_crs.f);
        let halo = halo_out_px;
        HaloRingUv::from_fn(w, h, halo, |rx, ry| {
            let col = rx as f64 - halo as f64 + 0.5;
            let row = ry as f64 - halo as f64 + 0.5;
            if direct_grid {
                (
                    compact(col * (ifd.width as f64 / w as f64) - 0.5),
                    compact(row * (ifd.height as f64 / h as f64) - 0.5),
                )
            } else if separable_ring {
                // Match the separable interior's exact f64 arithmetic so nearest ties agree.
                let x_coord = bbox[0] + col * dlx;
                let y_coord = bbox[3] - row * dly;
                let (sx, _) = if same_projected {
                    (x_coord, origin_y)
                } else {
                    dst_to_src_crs(dst_crs, crs, lon_domain, x_coord, origin_y)
                };
                let (_, sy) = if same_projected {
                    (origin_x, y_coord)
                } else {
                    dst_to_src_crs(dst_crs, crs, lon_domain, origin_x, y_coord)
                };
                let u = if sx.is_finite() {
                    compact(ifd.crs_to_pixel.a * sx + ifd.crs_to_pixel.c - 0.5)
                } else {
                    f32::NAN
                };
                let v = if sy.is_finite() {
                    compact(ifd.crs_to_pixel.e * sy + ifd.crs_to_pixel.f - 0.5)
                } else {
                    f32::NAN
                };
                (u, v)
            } else {
                let (corner, step) = match dst_affine {
                    Some(a) => ((a.c, a.f), (a.a * col + a.b * row, a.d * col + a.e * row)),
                    None => ((bbox[0], bbox[3]), (col * dlx, -row * dly)),
                };
                let (u, v) = output_uv(&uv_ctx, origin, same_projected, corner, step);
                (compact(u), compact(v))
            }
        })
    });
    // Fetch every block the projected halo touches, not only those near the interior.
    let in_raster =
        |&&(u, v): &&(f32, f32)| u >= -margin_x && u <= u_limit && v >= -margin_y && v <= v_limit;
    let (mut min_u, mut max_u, mut min_v, mut max_v) = (min_u, max_u, min_v, max_v);
    let mut halo_us = Vec::new();
    for &(u, v) in halo_ring.iter().flat_map(|r| r.uv.iter().filter(in_raster)) {
        (min_u, max_u) = (min_u.min(u), max_u.max(u));
        (min_v, max_v) = (min_v.min(v), max_v.max(v));
        halo_us.push(u);
    }

    let widen_kernel = cogzilla_kernel::kernel_widens(resample, footprint_sx, footprint_sy);
    let integer_average = integer_average.map(|average| {
        let full = primary.index.full_res();
        Arc::new(IntegerAverageGrid {
            average,
            bbox,
            dst_affine,
            dlx,
            dly,
            src_crs: crs.clone(),
            dst_crs: dst_crs.clone(),
            same_projected: rpc_ctx.is_none() && same_projected_crs,
            lon_domain: crs.lon_domain(&ifd.pixel_to_crs, ifd.width),
            crs_to_pixel: ifd.crs_to_pixel,
            origin: (ifd.pixel_to_crs.c, ifd.pixel_to_crs.f),
            gcp_poly: ifd.gcp_poly.clone(),
            rpc_ctx: rpc_ctx.clone(),
            dem: dem.clone(),
            rpc_scale: (
                f64::from(full.width) / f64::from(ifd.width.max(1)),
                f64::from(full.height) / f64::from(ifd.height.max(1)),
            ),
        })
    });
    // The coordinate map may be off by 0.05 pixels (see `accurate_at`), but an integer average
    // reads at the exact place. Fetch what it may touch there.
    let pad = if integer_average.is_some() { 0.1 } else { 0. };
    let bounds = |lo: f32, hi: f32, scale: f32, dim| {
        let (lo, hi) = (lo - pad, hi + pad);
        if empty_but_overlapping {
            (0, 0)
        } else {
            // When `halo_ring` is projected, its extrema are already folded into `min_u..max_v`,
            // so pass 0 spatial halo here to avoid double-padding the block fetch window.
            let fetch_halo = if halo_ring.is_some() { 0 } else { halo_out_px };
            resample.fetch_bounds(
                lo.into(),
                hi.into(),
                scale.into(),
                widen_kernel,
                fetch_halo,
                dim,
            )
        }
    };
    let (c0, c1) = bounds(min_u, max_u, footprint_sx, ifd.width);
    let (r0, r1) = bounds(min_v, max_v, footprint_sy, ifd.height);
    let tx1 = (c1 / ifd.tile_width).min(ifd.tiles_across.saturating_sub(1));
    let tx0 = (c0 / ifd.tile_width).min(tx1);
    let ty1 = (r1 / ifd.tile_height).min(ifd.tiles_down.saturating_sub(1));
    let ty0 = (r0 / ifd.tile_height).min(ty1);
    let hole_cols = if empty_but_overlapping {
        None
    } else {
        match &coord_map {
            BboxCoordMap::Separable { u_cols, .. }
            | BboxCoordMap::SeparableMasked { u_cols, .. } => antimeridian_hole_iter(
                u_cols.iter().chain(&halo_us).copied(),
                f32::is_finite,
                (tx0, tx1),
                ifd.tiles_across,
                ifd.tile_width,
                |u| bounds(u, u, footprint_sx, ifd.width),
            ),
            _ => None,
        }
    };
    Ok(BboxGridGeom {
        direct_grid,
        coord_map,
        halo_ring,
        footprint_sx,
        footprint_sy,
        oblique: footprint.filter(|p| p.oblique() && is_footprint_mode),
        integer_average,
        widen_kernel,
        tx0,
        tx1,
        ty0,
        ty1,
        grid_w: tx1 - tx0 + 1,
        grid_h: ty1 - ty0 + 1,
        hole_cols,
    })
}

#[cfg(test)]
mod tests;
