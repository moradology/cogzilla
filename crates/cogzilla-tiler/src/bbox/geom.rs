//! Coordinate grid geometry construction for bbox and preview renders.

use std::sync::Arc;

use cogzilla_io::OpenedCog;
use cogzilla_kernel::ResampleMode;
use cogzilla_proj::{CrsModel, ElevationSampler};
use cogzilla_zonal::PolygonMask;

use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::error::TilerError;
use crate::ortho::{OrthoOptions, PrefetchedDem, ResolvedCogRpc};

use super::coord_map::BboxCoordMap;

pub(super) struct BboxGridGeom {
    pub(super) coord_map: BboxCoordMap,
    pub(super) footprint_sx: f32,
    pub(super) footprint_sy: f32,
    pub(super) widen_kernel: bool,
    pub(super) tx0: u32,
    pub(super) tx1: u32,
    pub(super) ty0: u32,
    pub(super) ty1: u32,
    pub(super) grid_w: u32,
    pub(super) grid_h: u32,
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
    select_ifd_for_bbox_with_affine(engine, primary, bbox, None, dst_crs, native_preview, w, h)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn select_ifd_for_bbox_with_affine<S: CogBlockStore>(
    engine: &TilerContext<S>,
    primary: &OpenedCog,
    bbox: [f64; 4],
    dst_affine: Option<cogzilla_raster::Affine2D>,
    dst_crs: &cogzilla_proj::CrsModel,
    native_preview: bool,
    w: usize,
    h: usize,
) -> Result<(cogzilla_proj::CrsModel, usize, f64, f64, f64, f64), TilerError> {
    let crs = if native_preview && !primary.index.is_georeferenced {
        cogzilla_proj::CrsModel::Geographic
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

    let (ifd_idx, target_rx, target_ry) = if native_preview {
        let full = primary.index.full_res();
        let rx0 = full.pixel_to_crs.a.hypot(full.pixel_to_crs.d);
        let ry0 = full.pixel_to_crs.b.hypot(full.pixel_to_crs.e);
        let target_rx = rx0 * (full.width as f64) / (w as f64);
        let target_ry = ry0 * (full.height as f64) / (h as f64);
        (primary.index.select_ifd(target_rx, target_ry), target_rx, target_ry)
    } else {
        let to_src_crs = |x: f64, y: f64| -> (f64, f64) {
            match dst_crs {
                cogzilla_proj::CrsModel::Epsg3857 => crs.from_3857(x, y),
                cogzilla_proj::CrsModel::Geographic => {
                    let lon = if x > 180.0 { x - 360.0 } else { x };
                    crs.from_lonlat_deg(lon, y)
                }
                other => {
                    let (lon, lat) = other.to_lonlat_deg(x, y);
                    if lon.is_finite() && lat.is_finite() {
                        crs.from_lonlat_deg(lon, lat)
                    } else {
                        (f64::NAN, f64::NAN)
                    }
                }
            }
        };

        // Estimate target CRS resolution to pick optimal overview IFD.
        // Probe bbox center first; if out of CRS domain (e.g. WorldCRS84Quad z=0/1 on a UTM COG >75°
        // from center), fall back to the raster's own center clamped into bbox, then 4 quadrant probes.
        let probe_res = |px: f64, py: f64| -> (f64, f64) {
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
            let rx = dx1.hypot(s1y - s0y);
            let ry = dx2.hypot(s2y - s0y);
            (rx, ry)
        };
        let (mut target_rx, mut target_ry) = probe_res(cx, cy);
        if !target_rx.is_finite() || !target_ry.is_finite() {
            let full = primary.index.full_res();
            let rb = crs.wgs84_bounds(&full.pixel_to_crs, full.gcp_poly.as_deref(), full.width, full.height);
            let (mut rcx_raw, rcy_raw) =
                dst_crs.from_lonlat_deg(0.5 * (rb[0] + rb[2]), 0.5 * (rb[1] + rb[3]));
            if dst_crs.is_geographic()
                && rcx_raw < bbox[0]
                && rcx_raw + 360.0 <= bbox[2]
            {
                rcx_raw += 360.0;
            }
            let rcx = rcx_raw.clamp(bbox[0], bbox[2]);
            let rcy = rcy_raw.clamp(bbox[1], bbox[3]);
            let probes = [
                (rcx, rcy),
                (bbox[0] + 0.25 * (bbox[2] - bbox[0]), bbox[1] + 0.25 * (bbox[3] - bbox[1])),
                (bbox[0] + 0.75 * (bbox[2] - bbox[0]), bbox[1] + 0.25 * (bbox[3] - bbox[1])),
                (bbox[0] + 0.25 * (bbox[2] - bbox[0]), bbox[1] + 0.75 * (bbox[3] - bbox[1])),
                (bbox[0] + 0.75 * (bbox[2] - bbox[0]), bbox[1] + 0.75 * (bbox[3] - bbox[1])),
            ];
            for (px, py) in probes {
                let (rx, ry) = probe_res(px, py);
                if rx.is_finite() && ry.is_finite() && rx > 0.0 && ry > 0.0 {
                    target_rx = rx;
                    target_ry = ry;
                    break;
                }
            }
        }
        (primary.index.select_ifd(target_rx, target_ry), target_rx, target_ry)
    };
    Ok((crs, ifd_idx, dlx, dly, target_rx, target_ry))
}

fn is_separable_crs(crs: &CrsModel) -> bool {
    matches!(
        crs,
        CrsModel::Geographic
            | CrsModel::Epsg3857
            | CrsModel::WorldMercator
            | CrsModel::CylindricalEqualArea(_)
    )
}

pub(super) use crate::geo::{dst_to_src_crs, project_dst_to_ifd_uv};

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

pub(super) async fn build_bbox_grid_geom<S: CogBlockStore>(
    engine: &TilerContext<S>,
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
    let ifd = &primary.index.ifds[ifd_idx];
    let dem: Option<Arc<PrefetchedDem>> = if rpc_ctx.is_some() {
        if let Some(ref dem_url) = ortho.dem_url {
            let wgs_b = crate::ortho::wgs84_bounds_for_dst_bbox(dst_crs, bbox);
            Some(Arc::new(
                crate::ortho::prefetch_dem_for_wgs84_bounds(
                    engine,
                    dem_url,
                    wgs_b,
                    (target_rx, target_ry),
                    ortho.rpc_height_offset,
                )
                .await?,
            ))
        } else {
            None
        }
    } else {
        None
    };

    let (coord_map, min_u, max_u, min_v, max_v) = if native_preview {
        let sx = (ifd.width as f64) / (w as f64);
        let sy = (ifd.height as f64) / (h as f64);
        let u_cols: Vec<f32> = (0..w).map(|px| ((px as f64 + 0.5) * sx - 0.5) as f32).collect();
        let v_rows: Vec<f32> = (0..h).map(|py| ((py as f64 + 0.5) * sy - 0.5) as f32).collect();
        let min_u = u_cols.first().copied().unwrap_or(0.0);
        let max_u = u_cols.last().copied().unwrap_or(0.0);
        let min_v = v_rows.first().copied().unwrap_or(0.0);
        let max_v = v_rows.last().copied().unwrap_or(0.0);
        (BboxCoordMap::Separable { u_cols, v_rows }, min_u, max_u, min_v, max_v)
    } else {
        let is_separable_fast = dst_affine.is_none()
            && rpc_ctx.is_none()
            && ifd.gcp_poly.is_none()
            && ifd.crs_to_pixel.is_axis_aligned()
            && is_separable_crs(dst_crs)
            && is_separable_crs(crs);
        if is_separable_fast {
            let lon_domain = crs.lon_domain(&ifd.pixel_to_crs, ifd.width);
            let crs_to_pixel = ifd.crs_to_pixel;
            let ifd_w_f = ifd.width as f32;
            let ifd_h_f = ifd.height as f32;
            let (origin_x, origin_y) = match dst_crs {
                CrsModel::CylindricalEqualArea(cea) => (cea.false_easting, cea.false_northing),
                _ => (0.0, 0.0),
            };
            let mut u_cols = vec![f32::NAN; w];
            let mut min_u = f32::INFINITY;
            let mut max_u = f32::NEG_INFINITY;
            for (px, slot) in u_cols.iter_mut().enumerate() {
                let x_coord = bbox[0] + (px as f64 + 0.5) * dlx;
                let (sx, _) = dst_to_src_crs(dst_crs, crs, lon_domain, x_coord, origin_y);
                if sx.is_finite() {
                    let uu = (crs_to_pixel.a * sx + crs_to_pixel.c - 0.5) as f32;
                    if uu >= -1.0 && uu <= ifd_w_f {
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
                let (_, sy) = dst_to_src_crs(dst_crs, crs, lon_domain, origin_x, y_coord);
                if sy.is_finite() {
                    let vv = (crs_to_pixel.e * sy + crs_to_pixel.f - 0.5) as f32;
                    if vv >= -1.0 && vv <= ifd_h_f {
                        *slot = vv;
                        min_v = min_v.min(vv);
                        max_v = max_v.max(vv);
                    }
                }
            }
            if !min_u.is_finite() || !min_v.is_finite() {
                (min_u, max_u, min_v, max_v) =
                    (f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::NEG_INFINITY);
            }
            if let Some(pm) = poly_mask {
                let (mask_bits, covered) = pm.rasterize_all_touched_bits(w, h, bbox, dst_crs);
                if covered == 0 {
                    (min_u, max_u, min_v, max_v) =
                        (f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::NEG_INFINITY);
                }
                (
                    BboxCoordMap::SeparableMasked {
                        u_cols,
                        v_rows,
                        mask_bits,
                    },
                    min_u,
                    max_u,
                    min_v,
                    max_v,
                )
            } else {
                (BboxCoordMap::Separable { u_cols, v_rows }, min_u, max_u, min_v, max_v)
            }
        } else {
            let geos_near_limb = match crs.unshifted() {
                CrsModel::Geostationary(p) => {
                    let limb_cos = (p.a / p.big_h) + 0.08;
                    let sample_near_limb = |x: f64, y: f64| -> bool {
                        let (lon_deg, lat_deg) = match dst_crs {
                            CrsModel::Epsg3857 => cogzilla_proj::mercator_to_lonlat_deg(x, y),
                            CrsModel::Geographic => (x, y),
                            other => other.to_lonlat_deg(x, y),
                        };
                        if !lon_deg.is_finite() || !lat_deg.is_finite() {
                            return true;
                        }
                        let cos_psi =
                            lat_deg.to_radians().cos() * (lon_deg.to_radians() - p.lon0).cos();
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
                && !geos_near_limb
                && !matches!(dst_crs.unshifted(), CrsModel::Geostationary(_))
            {
                let ifd_w_f = ifd.width as f32;
                let ifd_h_f = ifd.height as f32;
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
                let project_px = |px_f: f64, py_f: f64| -> (f32, f32) {
                    let (x_coord, y_coord) = match dst_affine {
                        Some(aff) => aff.forward(px_f + 0.5, py_f + 0.5),
                        None => (bbox[0] + (px_f + 0.5) * dlx, bbox[3] - (py_f + 0.5) * dly),
                    };
                    let (u, v) = project_dst_to_ifd_uv(&uv_ctx, x_coord, y_coord);
                    (u as f32, v as f32)
                };
                let mut grid_u = [0.0f32; 289];
                let mut grid_v = [0.0f32; 289];
                let mut all_finite = true;
                let cell_x = (w as f64) / 16.0;
                let cell_y = (h as f64) / 16.0;
                'grid: for gy in 0..17usize {
                    let py_f = (gy as f64) * cell_y;
                    for gx in 0..17usize {
                        let (uu, vv) = project_px((gx as f64) * cell_x, py_f);
                        if !uu.is_finite() || !vv.is_finite() {
                            all_finite = false;
                            break 'grid;
                        }
                        grid_u[gy * 17 + gx] = uu;
                        grid_v[gy * 17 + gx] = vv;
                    }
                }
                if all_finite {
                    let mut accurate = !cogzilla_proj::grid2d_has_seam_or_curvature(
                        &grid_u,
                        &grid_v,
                        ifd_w_f,
                        ifd_h_f,
                    );
                    if accurate && rpc_ctx.is_some() {
                        let check_subcell =
                            dem.as_deref().is_some_and(|d| d.may_have_subcell_relief());
                        let sample_pts: &[(f64, f64)] = if check_subcell {
                            &[(0.5, 0.5), (0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)]
                        } else {
                            &[(0.5, 0.5)]
                        };
                        'rpc_acc: for gy_i in 0..16usize {
                            for gx_i in 0..16usize {
                                let i00 = gy_i * 17 + gx_i;
                                for &(fx_c, fy_c) in sample_pts {
                                    let (ex_u, ex_v) = project_px(
                                        (gx_i as f64 + fx_c) * cell_x,
                                        (gy_i as f64 + fy_c) * cell_y,
                                    );
                                    let (fx, fy) = (fx_c as f32, fy_c as f32);
                                    let u_top = grid_u[i00] + fx * (grid_u[i00 + 1] - grid_u[i00]);
                                    let u_bot =
                                        grid_u[i00 + 17] + fx * (grid_u[i00 + 18] - grid_u[i00 + 17]);
                                    let bi_u = u_top + fy * (u_bot - u_top);
                                    let v_top = grid_v[i00] + fx * (grid_v[i00 + 1] - grid_v[i00]);
                                    let v_bot =
                                        grid_v[i00 + 17] + fx * (grid_v[i00 + 18] - grid_v[i00 + 17]);
                                    let bi_v = v_top + fy * (v_bot - v_top);
                                    if !ex_u.is_finite()
                                        || !ex_v.is_finite()
                                        || (ex_u - bi_u).abs() > 0.05
                                        || (ex_v - bi_v).abs() > 0.05
                                    {
                                        accurate = false;
                                        break 'rpc_acc;
                                    }
                                }
                            }
                        }
                    } else if accurate {
                        for (gx_i, gy_i) in [(3usize, 3usize), (11, 3), (3, 11), (11, 11)] {
                            let (ex_u, ex_v) =
                                project_px((gx_i as f64 + 0.5) * cell_x, (gy_i as f64 + 0.5) * cell_y);
                            let i00 = gy_i * 17 + gx_i;
                            let bi_u = 0.25
                                * (grid_u[i00]
                                    + grid_u[i00 + 1]
                                    + grid_u[i00 + 17]
                                    + grid_u[i00 + 18]);
                            let bi_v = 0.25
                                * (grid_v[i00]
                                    + grid_v[i00 + 1]
                                    + grid_v[i00 + 17]
                                    + grid_v[i00 + 18]);
                            if !ex_u.is_finite()
                                || !ex_v.is_finite()
                                || (ex_u - bi_u).abs() > 0.05
                                || (ex_v - bi_v).abs() > 0.05
                            {
                                accurate = false;
                                break;
                            }
                        }
                    }
                    if accurate {
                        let mut min_u = f32::INFINITY;
                        let mut max_u = f32::NEG_INFINITY;
                        let mut min_v = f32::INFINITY;
                        let mut max_v = f32::NEG_INFINITY;
                        let mut track = |uu: f32, vv: f32| {
                            min_u = min_u.min(uu);
                            max_u = max_u.max(uu);
                            min_v = min_v.min(vv);
                            max_v = max_v.max(vv);
                        };
                        for gy in 0..16usize {
                            for gx in 0..16usize {
                                track(grid_u[gy * 17 + gx], grid_v[gy * 17 + gx]);
                            }
                        }
                        let tx_end = ((w.saturating_sub(1) as f32) * 16.0 / (w as f32) - 15.0)
                            .clamp(0.0, 1.0);
                        let ty_end = ((h.saturating_sub(1) as f32) * 16.0 / (h as f32) - 15.0)
                            .clamp(0.0, 1.0);
                        for gy in 0..16usize {
                            let (i0, i1) = (gy * 17 + 15, gy * 17 + 16);
                            track(
                                grid_u[i0] + tx_end * (grid_u[i1] - grid_u[i0]),
                                grid_v[i0] + tx_end * (grid_v[i1] - grid_v[i0]),
                            );
                        }
                        for gx in 0..16usize {
                            let (i0, i1) = (15 * 17 + gx, 16 * 17 + gx);
                            track(
                                grid_u[i0] + ty_end * (grid_u[i1] - grid_u[i0]),
                                grid_v[i0] + ty_end * (grid_v[i1] - grid_v[i0]),
                            );
                        }
                        let (c00, c10, c01, c11) = (15 * 17 + 15, 15 * 17 + 16, 16 * 17 + 15, 16 * 17 + 16);
                        let u_t = grid_u[c00] + tx_end * (grid_u[c10] - grid_u[c00]);
                        let u_b = grid_u[c01] + tx_end * (grid_u[c11] - grid_u[c01]);
                        let v_t = grid_v[c00] + tx_end * (grid_v[c10] - grid_v[c00]);
                        let v_b = grid_v[c01] + tx_end * (grid_v[c11] - grid_v[c01]);
                        track(u_t + ty_end * (u_b - u_t), v_t + ty_end * (v_b - v_t));

                        if max_u < -1.0 || min_u > ifd_w_f || max_v < -1.0 || min_v > ifd_h_f {
                            (min_u, max_u, min_v, max_v) = (
                                f32::INFINITY,
                                f32::NEG_INFINITY,
                                f32::INFINITY,
                                f32::NEG_INFINITY,
                            );
                        }
                        if let Some(pm) = poly_mask {
                            let (mask_bits, covered) =
                                pm.rasterize_all_touched_bits(w, h, bbox, dst_crs);
                            if covered == 0 {
                                (min_u, max_u, min_v, max_v) = (
                                    f32::INFINITY,
                                    f32::NEG_INFINITY,
                                    f32::INFINITY,
                                    f32::NEG_INFINITY,
                                );
                            }
                            Some((
                                BboxCoordMap::Grid2DMasked {
                                    grid_u,
                                    grid_v,
                                    mask_bits,
                                },
                                min_u,
                                max_u,
                                min_v,
                                max_v,
                            ))
                        } else {
                            Some((BboxCoordMap::Grid2D { grid_u, grid_v }, min_u, max_u, min_v, max_v))
                        }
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
                let poly_mask_owned = poly_mask.cloned();
                let build_uv_maps = move || {
                    let touched_mask: Option<Vec<bool>> = poly_mask_owned
                        .as_ref()
                        .map(|pm| pm.rasterize_all_touched(w, h, bbox, &dst_crs));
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
                    let check_subcell = dem.as_deref().is_some_and(|d| d.may_have_subcell_relief());
                    let sub_pts: &[(f64, f64)] = if check_subcell {
                        &[(0.5, 0.5), (0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)]
                    } else {
                        &[(0.5, 0.5)]
                    };

                    for gy in 0..(gh - 1) {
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
                            let (u00, u10, u01, u11) =
                                (grid_u[i00], grid_u[i00 + 1], grid_u[i00 + gw], grid_u[i00 + gw + 1]);
                            let (v00, v10, v01, v11) =
                                (grid_v[i00], grid_v[i00 + 1], grid_v[i00 + gw], grid_v[i00 + gw + 1]);
                            let all_finite = u00.is_finite()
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
                                    let mut mid_ok = true;
                                    for &(fx, fy) in sub_pts {
                                        let (x_sub, y_sub) = dst_xy(
                                            (x0 as f64) + fx * ((x1 - x0) as f64),
                                            (y0 as f64) + fy * ((y1 - y0) as f64),
                                        );
                                        let (mu, mv) = dst_to_ifd_uv(x_sub, y_sub);
                                        let u_bi = (1.0 - fy) * ((1.0 - fx) * u00 + fx * u10)
                                            + fy * ((1.0 - fx) * u01 + fx * u11);
                                        let v_bi = (1.0 - fy) * ((1.0 - fx) * v00 + fx * v10)
                                            + fy * ((1.0 - fx) * v01 + fx * v11);
                                        if !mu.is_finite()
                                            || !mv.is_finite()
                                            || (mu - u_bi).abs() > mid_tol
                                            || (mv - v_bi).abs() > mid_tol
                                        {
                                            mid_ok = false;
                                            break;
                                        }
                                    }
                                    if !mid_ok {
                                        use_bilinear = false;
                                    } else if cu_max < -1.0
                                        || cu_min > ifd_w_f
                                        || cv_max < -1.0
                                        || cv_min > ifd_h_f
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
                                            let (uu, vv) = (u_cur as f32, v_cur as f32);
                                            if uu >= -1.0
                                                && uu <= ifd_w_f
                                                && vv >= -1.0
                                                && vv <= ifd_h_f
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
                                        let (uu, vv) = (u as f32, v as f32);
                                        if uu >= -1.0
                                            && uu <= ifd_w_f
                                            && vv >= -1.0
                                            && vv <= ifd_h_f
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
                    (u_map, v_map, min_u, max_u, min_v, max_v)
                };
                let (u_map, v_map, min_u, max_u, min_v, max_v) =
                    if w * h >= 65_536 || poly_mask.is_some() {
                        engine.run_heavy_cpu(build_uv_maps).await
                    } else {
                        build_uv_maps()
                    };
                (BboxCoordMap::Exact2D { u_map, v_map }, min_u, max_u, min_v, max_v)
            }
        }
    };

    let empty_but_overlapping = if !min_u.is_finite() {
        let full = primary.index.full_res();
        if let Some(ref resolved) = rpc_ctx {
            let rb = resolved
                .model
                .wgs84_bounds(full.width, full.height, resolved.base_height);
            let wb = crate::ortho::wgs84_bounds_for_dst_bbox(dst_crs, bbox);
            if !crate::ortho::wgs84_boxes_intersect(rb, wb) {
                return Err(TilerError::NotFound(format!(
                    "request is outside dataset bounds [{:.6}, {:.6}, {:.6}, {:.6}]",
                    rb[0], rb[1], rb[2], rb[3]
                )));
            }
        } else if !crate::geo::tile_box_intersects_cog(crs, full, dst_crs, bbox) {
            let rb = crs.wgs84_bounds(
                &full.pixel_to_crs,
                full.gcp_poly.as_deref(),
                full.width,
                full.height,
            );
            return Err(TilerError::NotFound(format!(
                "request is outside dataset bounds [{:.6}, {:.6}, {:.6}, {:.6}]",
                rb[0], rb[1], rb[2], rb[3]
            )));
        }
        true
    } else {
        false
    };

    let (footprint_sx, footprint_sy) = if native_preview {
        ((ifd.width as f64 / w as f64) as f32, (ifd.height as f64 / h as f64) as f32)
    } else {
        let (ifd_rx, ifd_ry) = if let Some(ref resolved) = rpc_ctx {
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
            if target.is_finite() && src > 0.0 {
                (target / src).max(1e-3) as f32
            } else {
                1.0
            }
        };
        (scale(target_rx, ifd_rx), scale(target_ry, ifd_ry))
    };

    let is_footprint_mode = matches!(
        resample,
        ResampleMode::Average
            | ResampleMode::Mode
            | ResampleMode::Rms
            | ResampleMode::Min
            | ResampleMode::Max
            | ResampleMode::Med
            | ResampleMode::Q1
            | ResampleMode::Q3
            | ResampleMode::Sum
    );
    let max_c = (ifd.width as i32 - 1).max(0);
    let max_r = (ifd.height as i32 - 1).max(0);
    let widen_kernel = resample != ResampleMode::Nearest
        && dst_affine.is_none_or(|a| a.is_axis_aligned())
        && cogzilla_kernel::kernel_widens(resample, footprint_sx, footprint_sy);
    let (c0, c1, r0, r1) = if empty_but_overlapping {
        (0u32, 0u32, 0u32, 0u32)
    } else if widen_kernel {
        let ex = if halo_out_px > 0 {
            ((halo_out_px as f32) * footprint_sx.max(1.0)).ceil() as i32 + 1
        } else {
            0
        };
        let ey = if halo_out_px > 0 {
            ((halo_out_px as f32) * footprint_sy.max(1.0)).ceil() as i32 + 1
        } else {
            0
        };
        let hx = cogzilla_kernel::widened_kernel_radius(resample, footprint_sx).ceil() as i32 + ex;
        let hy = cogzilla_kernel::widened_kernel_radius(resample, footprint_sy).ceil() as i32 + ey;
        (
            (min_u.floor() as i32).saturating_sub(hx).clamp(0, max_c) as u32,
            (max_u.ceil() as i32).saturating_add(hx).clamp(0, max_c) as u32,
            (min_v.floor() as i32).saturating_sub(hy).clamp(0, max_r) as u32,
            (max_v.ceil() as i32).saturating_add(hy).clamp(0, max_r) as u32,
        )
    } else if halo_out_px > 0 {
        let (base_lo, base_hi) = crate::cog::resample_fetch_margin(resample, 0);
        let ex = ((halo_out_px as f32) * footprint_sx.max(1.0)).ceil() as i32 + 1;
        let ey = ((halo_out_px as f32) * footprint_sy.max(1.0)).ceil() as i32 + 1;
        (
            (min_u.floor() as i32).saturating_sub(base_lo + ex).clamp(0, max_c) as u32,
            (max_u.floor() as i32).saturating_add(base_hi + ex).clamp(0, max_c) as u32,
            (min_v.floor() as i32).saturating_sub(base_lo + ey).clamp(0, max_r) as u32,
            (max_v.floor() as i32).saturating_add(base_hi + ey).clamp(0, max_r) as u32,
        )
    } else if resample == ResampleMode::Nearest {
        (
            ((min_u + 0.5).floor() as i32).clamp(0, max_c) as u32,
            ((max_u + 0.5).floor() as i32).clamp(0, max_c) as u32,
            ((min_v + 0.5).floor() as i32).clamp(0, max_r) as u32,
            ((max_v + 0.5).floor() as i32).clamp(0, max_r) as u32,
        )
    } else if is_footprint_mode {
        let (hx, hy) = (0.5 * footprint_sx, 0.5 * footprint_sy);
        (
            ((min_u + 0.5 - hx).floor() as i32).clamp(0, max_c) as u32,
            (((max_u + 0.5 + hx).ceil() as i32) - 1).clamp(0, max_c) as u32,
            ((min_v + 0.5 - hy).floor() as i32).clamp(0, max_r) as u32,
            (((max_v + 0.5 + hy).ceil() as i32) - 1).clamp(0, max_r) as u32,
        )
    } else {
        let (lo, hi) = crate::cog::resample_fetch_margin(resample, 0);
        (
            (min_u.floor() as i32).saturating_sub(lo).clamp(0, max_c) as u32,
            (max_u.floor() as i32).saturating_add(hi).clamp(0, max_c) as u32,
            (min_v.floor() as i32).saturating_sub(lo).clamp(0, max_r) as u32,
            (max_v.floor() as i32).saturating_add(hi).clamp(0, max_r) as u32,
        )
    };
    let tx1 = (c1 / ifd.tile_width).min(ifd.tiles_across.saturating_sub(1));
    let tx0 = (c0 / ifd.tile_width).min(tx1);
    let ty1 = (r1 / ifd.tile_height).min(ifd.tiles_down.saturating_sub(1));
    let ty0 = (r0 / ifd.tile_height).min(ty1);
    Ok(BboxGridGeom {
        coord_map,
        footprint_sx,
        footprint_sy,
        widen_kernel,
        tx0,
        tx1,
        ty0,
        ty1,
        grid_w: tx1 - tx0 + 1,
        grid_h: ty1 - ty0 + 1,
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use cogzilla_io::MemoryByteStore;
    use cogzilla_kernel::ResampleMode;
    use cogzilla_proj::CrsModel;
    use cogzilla_raster::SampleType;
    use cogzilla_tiff::geotiff::{
        GeoTiffGridSpec, GeoTiffWriteOptions, write_geotiff_typed_f32_chw_with_options,
    };
    use cogzilla_zonal::PolygonMask;

    use crate::bbox::coord_map::BboxCoordMap;
    use crate::cog::TilerContext;
    use crate::error::TilerError;
    use crate::ortho::OrthoOptions;

    use super::{
        BboxGridGeomParams, build_bbox_grid_geom, is_separable_crs, select_ifd_for_bbox,
    };

    fn make_cog(
        w: u32,
        h: u32,
        bbox: [f64; 4],
        epsg: u16,
        tile_size: Option<u32>,
        overviews: bool,
    ) -> Vec<u8> {
        let mut raw = Vec::with_capacity((w as usize) * (h as usize) * 4);
        for y in 0..h {
            for x in 0..w {
                let v = (y * w + x) as f32;
                raw.extend_from_slice(&v.to_le_bytes());
            }
        }
        write_geotiff_typed_f32_chw_with_options(
            &raw,
            SampleType::Float32,
            None,
            None,
            |v| v,
            GeoTiffGridSpec {
                width: w,
                height: h,
                bbox,
                epsg,
                return_mask: false,
                options: GeoTiffWriteOptions {
                    tile_size,
                    overviews,
                    ..GeoTiffWriteOptions::default()
                },
            },
        )
        .to_vec()
    }

    async fn open_cog(
        key: &str,
        bytes: Vec<u8>,
    ) -> (TilerContext<MemoryByteStore>, Arc<cogzilla_io::OpenedCog>) {
        let store = MemoryByteStore::new();
        store.insert(key, bytes);
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let cog = ctx.open_cog(key).await.expect("open synthetic COG");
        (ctx, cog)
    }

    #[test]
    fn is_separable_crs_classifies_cylindrical_and_projected_models() {
        assert!(is_separable_crs(&CrsModel::Geographic));
        assert!(is_separable_crs(&CrsModel::Epsg3857));
        assert!(is_separable_crs(&CrsModel::WorldMercator));
        let ease2 = CrsModel::from_epsg(6933).expect("EPSG:6933 CylindricalEqualArea");
        assert!(is_separable_crs(&ease2));

        let utm10n = CrsModel::from_epsg(32610).expect("EPSG:32610 UTM 10N");
        let polar = CrsModel::from_epsg(3413).expect("EPSG:3413 Polar Stereographic");
        let albers = CrsModel::from_epsg(5070).expect("EPSG:5070 Albers");
        assert!(!is_separable_crs(&utm10n));
        assert!(!is_separable_crs(&polar));
        assert!(!is_separable_crs(&albers));
    }

    #[tokio::test]
    async fn select_ifd_for_bbox_overviews_native_preview_and_crs_variants() {
        let bytes = make_cog(64, 64, [0.0, 0.0, 64.0, 64.0], 4326, Some(16), true);
        let (ctx, cog) = open_cog("mem://geom_ov.tif", bytes).await;
        assert!(cog.index.ifds.len() >= 2, "expected overview IFDs");

        // Full resolution -> IFD 0
        let (crs, ifd_fine, dlx, dly, rx, ry) = select_ifd_for_bbox(
            &ctx,
            &cog,
            [0.0, 0.0, 64.0, 64.0],
            &CrsModel::Geographic,
            false,
            64,
            64,
        )
        .expect("fine select_ifd");
        assert_eq!(crs, CrsModel::Geographic);
        assert_eq!(ifd_fine, 0);
        assert!((dlx - 1.0).abs() < 1e-9 && (dly - 1.0).abs() < 1e-9);
        assert!((rx - 1.0).abs() < 1e-6 && (ry - 1.0).abs() < 1e-6);

        // Coarse request -> selects overview IFD (> 0)
        let (_, ifd_coarse, _, _, c_rx, c_ry) = select_ifd_for_bbox(
            &ctx,
            &cog,
            [0.0, 0.0, 64.0, 64.0],
            &CrsModel::Geographic,
            false,
            16,
            16,
        )
        .expect("coarse select_ifd");
        assert!(ifd_coarse > 0, "expected overview IFD, got {ifd_coarse}");
        assert!((c_rx - 4.0).abs() < 1e-6 && (c_ry - 4.0).abs() < 1e-6);

        // Native preview at 16x16 also picks overview and computes rx = 4.0
        let (_, np_ifd, _, _, np_rx, np_ry) = select_ifd_for_bbox(
            &ctx,
            &cog,
            [0.0, 0.0, 64.0, 64.0],
            &CrsModel::Geographic,
            true,
            16,
            16,
        )
        .expect("native preview select_ifd");
        assert!(np_ifd > 0);
        assert!((np_rx - 4.0).abs() < 1e-6 && (np_ry - 4.0).abs() < 1e-6);

        // EPSG:3857 destination CRS
        let (x0, y0) = CrsModel::Epsg3857.from_lonlat_deg(10.0, 10.0);
        let (x1, y1) = CrsModel::Epsg3857.from_lonlat_deg(30.0, 30.0);
        let (_, _, _, _, m_rx, m_ry) = select_ifd_for_bbox(
            &ctx,
            &cog,
            [x0, y0, x1, y1],
            &CrsModel::Epsg3857,
            false,
            32,
            32,
        )
        .expect("3857 select_ifd");
        assert!(m_rx.is_finite() && m_rx > 0.0);
        assert!(m_ry.is_finite() && m_ry > 0.0);

        // Projected non-3857 destination CRS (UTM 31N covers 0..6°E)
        let utm31n = CrsModel::from_epsg(32631).expect("UTM 31N");
        let (ux0, uy0) = utm31n.from_lonlat_deg(1.0, 10.0);
        let (ux1, uy1) = utm31n.from_lonlat_deg(5.0, 14.0);
        let (_, _, _, _, u_rx, u_ry) = select_ifd_for_bbox(
            &ctx,
            &cog,
            [ux0, uy0, ux1, uy1],
            &utm31n,
            false,
            16,
            16,
        )
        .expect("UTM dst select_ifd");
        assert!(u_rx.is_finite() && u_rx > 0.0);
        assert!(u_ry.is_finite() && u_ry > 0.0);
    }

    #[tokio::test]
    async fn select_ifd_for_bbox_antimeridian_wrap_and_utm_out_of_domain_fallback() {
        // 1. Antimeridian wrap: bbox [175, -5, 185, 5] spans 10° across 180°
        let geo_bytes = make_cog(16, 16, [170.0, -10.0, 180.0, 10.0], 4326, None, false);
        let (ctx, geo_cog) = open_cog("mem://antimeridian.tif", geo_bytes).await;
        let (_, _, dlx, dly, rx, ry) = select_ifd_for_bbox(
            &ctx,
            &geo_cog,
            [175.0, -5.0, 185.0, 5.0],
            &CrsModel::Geographic,
            false,
            10,
            10,
        )
        .expect("antimeridian select_ifd");
        assert!((dlx - 1.0).abs() < 1e-9 && (dly - 1.0).abs() < 1e-9);
        // Wrapped dx1 must be ~1.0° (NOT ~359°!)
        assert!((rx - 1.0).abs() < 1e-4, "expected wrapped rx ~1.0, got {rx}");
        assert!((ry - 1.0).abs() < 1e-4, "expected ry ~1.0, got {ry}");

        // 2. UTM 10N (~ -123° lon) queried with global bbox [-180, -60, 180, 60]:
        // center (0, 0) is >75° away from UTM 10N central meridian, forcing raster-center fallback.
        let utm_bytes = make_cog(
            32,
            32,
            [500_000.0, 4_100_000.0, 564_000.0, 4_164_000.0],
            32610,
            None,
            false,
        );
        let (u_ctx, utm_cog) = open_cog("mem://utm10_fallback.tif", utm_bytes).await;
        let (_, _, _, _, u_rx, u_ry) = select_ifd_for_bbox(
            &u_ctx,
            &utm_cog,
            [-180.0, -60.0, 180.0, 60.0],
            &CrsModel::Geographic,
            false,
            64,
            32,
        )
        .expect("UTM out-of-domain center probe fallback");
        assert!(
            u_rx.is_finite() && u_rx > 0.0 && u_ry.is_finite() && u_ry > 0.0,
            "expected finite positive fallback resolution, got ({u_rx}, {u_ry})"
        );
    }

    #[tokio::test]
    async fn build_bbox_grid_geom_native_preview_and_separable_masked_paths() {
        let bytes = make_cog(64, 64, [0.0, 0.0, 64.0, 64.0], 4326, Some(16), false);
        let (ctx, cog) = open_cog("mem://sep_geom.tif", bytes).await;
        let ortho = OrthoOptions::default();

        // 1. Native preview 32x32
        let (crs, ifd_idx, dlx, dly, target_rx, target_ry) = select_ifd_for_bbox(
            &ctx,
            &cog,
            [0.0, 0.0, 64.0, 64.0],
            &CrsModel::Geographic,
            true,
            32,
            32,
        )
        .unwrap();
        let np = build_bbox_grid_geom(
            &ctx,
            &cog,
            BboxGridGeomParams {
                crs: &crs,
                ifd_idx,
                bbox: [0.0, 0.0, 64.0, 64.0],
                dst_affine: None,
                dst_crs: &CrsModel::Geographic,
                native_preview: true,
                w: 32,
                h: 32,
                dlx,
                dly,
                target_rx,
                target_ry,
                poly_mask: None,
                resample: ResampleMode::Nearest,
                halo_out_px: 0,
                ortho: &ortho,
                rpc_ctx: None,
            },
        )
        .await
        .expect("native preview geom");
        assert!((np.footprint_sx - 2.0).abs() < 1e-5);
        assert!((np.footprint_sy - 2.0).abs() < 1e-5);
        match &np.coord_map {
            BboxCoordMap::Separable { u_cols, v_rows } => {
                assert_eq!(u_cols.len(), 32);
                assert_eq!(v_rows.len(), 32);
                assert!((u_cols[0] - 0.5).abs() < 1e-5);
                assert!((u_cols[31] - 62.5).abs() < 1e-5);
            }
            other => panic!("expected Separable for native preview, got {other:?}"),
        }

        // 2. Separable sub-bbox [16, 16, 48, 48] at 32x32 -> covers internal tiles 1..=2
        let sub_bbox = [16.0, 16.0, 48.0, 48.0];
        let (crs, ifd_idx, dlx, dly, target_rx, target_ry) = select_ifd_for_bbox(
            &ctx,
            &cog,
            sub_bbox,
            &CrsModel::Geographic,
            false,
            32,
            32,
        )
        .unwrap();
        let sep = build_bbox_grid_geom(
            &ctx,
            &cog,
            BboxGridGeomParams {
                crs: &crs,
                ifd_idx,
                bbox: sub_bbox,
                dst_affine: None,
                dst_crs: &CrsModel::Geographic,
                native_preview: false,
                w: 32,
                h: 32,
                dlx,
                dly,
                target_rx,
                target_ry,
                poly_mask: None,
                resample: ResampleMode::Nearest,
                halo_out_px: 0,
                ortho: &ortho,
                rpc_ctx: None,
            },
        )
        .await
        .expect("separable sub-bbox geom");
        assert!(matches!(sep.coord_map, BboxCoordMap::Separable { .. }));
        assert_eq!((sep.tx0, sep.tx1, sep.ty0, sep.ty1), (1, 2, 1, 2));
        assert_eq!((sep.grid_w, sep.grid_h), (2, 2));

        // 3. Separable with partial PolygonMask inside sub_bbox
        let (poly_in, _) = PolygonMask::from_geojson(&serde_json::json!({
            "type": "Polygon",
            "coordinates": [[[20.0, 20.0], [30.0, 20.0], [30.0, 30.0], [20.0, 30.0], [20.0, 20.0]]]
        }))
        .expect("polygon mask");
        let masked = build_bbox_grid_geom(
            &ctx,
            &cog,
            BboxGridGeomParams {
                crs: &crs,
                ifd_idx,
                bbox: sub_bbox,
                dst_affine: None,
                dst_crs: &CrsModel::Geographic,
                native_preview: false,
                w: 32,
                h: 32,
                dlx,
                dly,
                target_rx,
                target_ry,
                poly_mask: Some(&poly_in),
                resample: ResampleMode::Nearest,
                halo_out_px: 0,
                ortho: &ortho,
                rpc_ctx: None,
            },
        )
        .await
        .expect("separable masked geom");
        assert!(matches!(masked.coord_map, BboxCoordMap::SeparableMasked { .. }));
        // Pixel (9, 22) -> lon=25.5, lat=25.5 (inside [20..30, 20..30]); pixel (0, 0) -> lon=16.5, lat=47.5 (outside)
        let (u_in, v_in) = masked.coord_map.uv(9, 22, 32, 32);
        let (u_out, v_out) = masked.coord_map.uv(0, 0, 32, 32);
        assert!(u_in.is_finite() && v_in.is_finite(), "inside polygon should be finite");
        assert!(u_out.is_nan() && v_out.is_nan(), "outside polygon should be NaN");

        // 4. Disjoint PolygonMask inside an overlapping bbox -> empty_but_overlapping collapses tile range to (0,0,0,0)
        let (poly_disjoint, _) = PolygonMask::from_geojson(&serde_json::json!({
            "type": "Polygon",
            "coordinates": [[[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0], [0.0, 0.0]]]
        }))
        .expect("disjoint polygon");
        let empty_masked = build_bbox_grid_geom(
            &ctx,
            &cog,
            BboxGridGeomParams {
                crs: &crs,
                ifd_idx,
                bbox: sub_bbox,
                dst_affine: None,
                dst_crs: &CrsModel::Geographic,
                native_preview: false,
                w: 32,
                h: 32,
                dlx,
                dly,
                target_rx,
                target_ry,
                poly_mask: Some(&poly_disjoint),
                resample: ResampleMode::Nearest,
                halo_out_px: 0,
                ortho: &ortho,
                rpc_ctx: None,
            },
        )
        .await
        .expect("disjoint mask inside overlapping bbox should not error");
        assert_eq!((empty_masked.tx0, empty_masked.tx1, empty_masked.ty0, empty_masked.ty1), (0, 0, 0, 0));
    }

    #[tokio::test]
    async fn build_bbox_grid_geom_non_separable_grid2d_and_out_of_bounds_error() {
        let utm_bytes = make_cog(
            32,
            32,
            [500_000.0, 4_100_000.0, 516_000.0, 4_116_000.0],
            32610,
            Some(16),
            false,
        );
        let (ctx, cog) = open_cog("mem://utm_grid2d.tif", utm_bytes).await;
        let ortho = OrthoOptions::default();

        // Compute WGS84 bounds of the UTM raster center
        let utm10 = CrsModel::from_epsg(32610).unwrap();
        let (lon0, lat0) = utm10.to_lonlat_deg(504_000.0, 4_104_000.0);
        let (lon1, lat1) = utm10.to_lonlat_deg(512_000.0, 4_112_000.0);
        let center_bbox = [lon0.min(lon1), lat0.min(lat1), lon0.max(lon1), lat0.max(lat1)];

        let (crs, ifd_idx, dlx, dly, target_rx, target_ry) = select_ifd_for_bbox(
            &ctx,
            &cog,
            center_bbox,
            &CrsModel::Geographic,
            false,
            16,
            16,
        )
        .expect("select_ifd for UTM");
        let geom = build_bbox_grid_geom(
            &ctx,
            &cog,
            BboxGridGeomParams {
                crs: &crs,
                ifd_idx,
                bbox: center_bbox,
                dst_affine: None,
                dst_crs: &CrsModel::Geographic,
                native_preview: false,
                w: 16,
                h: 16,
                dlx,
                dly,
                target_rx,
                target_ry,
                poly_mask: None,
                resample: ResampleMode::Bilinear,
                halo_out_px: 0,
                ortho: &ortho,
                rpc_ctx: None,
            },
        )
        .await
        .expect("UTM -> Geographic Grid2D geom");
        assert!(
            matches!(geom.coord_map, BboxCoordMap::Grid2D { .. }),
            "expected Grid2D for smooth UTM->Geo, got {:?}",
            geom.coord_map
        );
        let (cu, cv) = geom.coord_map.uv(8, 8, 16, 16);
        assert!(
            (cu - 16.0).abs() < 2.0 && (cv - 16.0).abs() < 2.0,
            "expected center UV near (16, 16), got ({cu}, {cv})"
        );

        // Request completely outside UTM raster bounds -> NotFound
        let oob_bbox = [10.0, 10.0, 20.0, 20.0];
        let (crs, ifd_idx, dlx, dly, target_rx, target_ry) = select_ifd_for_bbox(
            &ctx,
            &cog,
            oob_bbox,
            &CrsModel::Geographic,
            false,
            8,
            8,
        )
        .expect("select_ifd OOB");
        let err = build_bbox_grid_geom(
            &ctx,
            &cog,
            BboxGridGeomParams {
                crs: &crs,
                ifd_idx,
                bbox: oob_bbox,
                dst_affine: None,
                dst_crs: &CrsModel::Geographic,
                native_preview: false,
                w: 8,
                h: 8,
                dlx,
                dly,
                target_rx,
                target_ry,
                poly_mask: None,
                resample: ResampleMode::Nearest,
                halo_out_px: 0,
                ortho: &ortho,
                rpc_ctx: None,
            },
        )
        .await
        .err()
        .expect("OOB bbox must fail with NotFound");
        assert!(
            matches!(&err, TilerError::NotFound(m) if m.contains("outside dataset bounds")),
            "expected NotFound outside dataset bounds, got {err:?}"
        );
    }

    #[tokio::test]
    async fn build_bbox_grid_geom_resample_margins_halo_and_widened_kernel() {
        // 64x64 tiled COG with 16x16 internal tiles (4x4 tile grid) over [0, 0, 64, 64].
        // Tile (1, 1) spans source pixels u=[16..32), v=[16..32) -> lon=[16..32), lat=[32..48).
        let bytes = make_cog(64, 64, [0.0, 0.0, 64.0, 64.0], 4326, Some(16), false);
        let (ctx, cog) = open_cog("mem://margins_geom.tif", bytes).await;
        let ortho = OrthoOptions::default();

        // Interior of tile (1, 1) near its edges: [16.5, 32.5, 31.5, 47.5] at 15x15 (1:1 scale)
        let inner_bbox = [16.5, 32.5, 31.5, 47.5];
        let (crs, ifd_idx, dlx, dly, rx, ry) = select_ifd_for_bbox(
            &ctx,
            &cog,
            inner_bbox,
            &CrsModel::Geographic,
            false,
            15,
            15,
        )
        .unwrap();

        let make_params = |resample, halo_out_px| BboxGridGeomParams {
            crs: &crs,
            ifd_idx,
            bbox: inner_bbox,
            dst_affine: None,
            dst_crs: &CrsModel::Geographic,
            native_preview: false,
            w: 15,
            h: 15,
            dlx,
            dly,
            target_rx: rx,
            target_ry: ry,
            poly_mask: None,
            resample,
            halo_out_px,
            ortho: &ortho,
            rpc_ctx: None,
        };

        // Nearest without halo stays strictly inside tile (1, 1)
        let nearest = build_bbox_grid_geom(&ctx, &cog, make_params(ResampleMode::Nearest, 0))
            .await
            .unwrap();
        assert!(!nearest.widen_kernel);
        assert_eq!((nearest.tx0, nearest.tx1, nearest.ty0, nearest.ty1), (1, 1, 1, 1));

        // Lanczos margin (lo=2, hi=3) crosses boundaries into neighboring tiles 0..=2
        let lanczos = build_bbox_grid_geom(&ctx, &cog, make_params(ResampleMode::Lanczos, 0))
            .await
            .unwrap();
        assert_eq!((lanczos.tx0, lanczos.tx1, lanczos.ty0, lanczos.ty1), (0, 2, 0, 2));

        // Nearest with halo_out_px=2 also expands into neighboring tiles 0..=2
        let halo = build_bbox_grid_geom(&ctx, &cog, make_params(ResampleMode::Nearest, 2))
            .await
            .unwrap();
        assert_eq!((halo.tx0, halo.tx1, halo.ty0, halo.ty1), (0, 2, 0, 2));

        // 4x downscale over tile (1, 1) with Bilinear triggers kernel widening
        let tile_bbox = [16.0, 32.0, 32.0, 48.0];
        let (crs, ifd_idx, dlx, dly, rx, ry) = select_ifd_for_bbox(
            &ctx,
            &cog,
            tile_bbox,
            &CrsModel::Geographic,
            false,
            4,
            4,
        )
        .unwrap();
        let widened = build_bbox_grid_geom(
            &ctx,
            &cog,
            BboxGridGeomParams {
                crs: &crs,
                ifd_idx,
                bbox: tile_bbox,
                dst_affine: None,
                dst_crs: &CrsModel::Geographic,
                native_preview: false,
                w: 4,
                h: 4,
                dlx,
                dly,
                target_rx: rx,
                target_ry: ry,
                poly_mask: None,
                resample: ResampleMode::Bilinear,
                halo_out_px: 0,
                ortho: &ortho,
                rpc_ctx: None,
            },
        )
        .await
        .unwrap();
        assert!(widened.widen_kernel, "4x Bilinear downscale should widen kernel");
        assert!((widened.footprint_sx - 4.0).abs() < 1e-4);
        assert_eq!((widened.tx0, widened.tx1, widened.ty0, widened.ty1), (0, 2, 0, 2));

        // Footprint mode (Average) at 4x downscale uses exact footprint bounds without kernel widening
        let avg = build_bbox_grid_geom(
            &ctx,
            &cog,
            BboxGridGeomParams {
                crs: &crs,
                ifd_idx,
                bbox: tile_bbox,
                dst_affine: None,
                dst_crs: &CrsModel::Geographic,
                native_preview: false,
                w: 4,
                h: 4,
                dlx,
                dly,
                target_rx: rx,
                target_ry: ry,
                poly_mask: None,
                resample: ResampleMode::Average,
                halo_out_px: 0,
                ortho: &ortho,
                rpc_ctx: None,
            },
        )
        .await
        .unwrap();
        assert!(!avg.widen_kernel);
        assert_eq!((avg.tx0, avg.tx1, avg.ty0, avg.ty1), (1, 1, 1, 1));
    }
}
