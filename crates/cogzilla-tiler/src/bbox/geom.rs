//! Coordinate grid geometry construction for bbox and preview renders.

use std::sync::Arc;

use cogzilla_io::OpenedCog;
use cogzilla_kernel::ResampleMode;
use cogzilla_proj::ElevationSampler;
use cogzilla_zonal::PolygonMask;

use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::error::TilerError as EngineError;

use super::coord_map::BboxCoordMap;
use super::core::BboxGridGeom;

#[allow(clippy::too_many_arguments)]
pub(super) async fn build_bbox_grid_geom<S: CogBlockStore>(
    engine: &TilerContext<S>,
    primary: &OpenedCog,
    crs: &cogzilla_proj::CrsModel,
    ifd_idx: usize,
    bbox: [f64; 4],
    dst_crs: &cogzilla_proj::CrsModel,
    native_preview: bool,
    w: usize,
    h: usize,
    dlx: f64,
    dly: f64,
    target_rx: f64,
    target_ry: f64,
    poly_mask: Option<&PolygonMask>,
    resample: ResampleMode,
    halo_out_px: usize,
    ortho: &crate::ortho::OrthoOptions,
    rpc_ctx: Option<crate::ortho::ResolvedCogRpc>,
) -> Result<BboxGridGeom, EngineError> {
    let ifd = &primary.index.ifds[ifd_idx];
    let dem: Option<Arc<crate::ortho::PrefetchedDem>> = if rpc_ctx.is_some() {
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

    // Precompute source pixel coordinates `(u, v)`.
    // For native preview (`native_preview == true`), map directly in source pixel space without
    // reprojecting through an axis-aligned WGS84 bbox (matching `rio-tiler`'s `Reader.preview()`).
    // Otherwise use a coarse 16-px projection grid + bilinear interpolation.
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
        let is_separable_fast = rpc_ctx.is_none()
            && ifd.gcp_poly.is_none()
            && ifd.crs_to_pixel.is_axis_aligned()
            && matches!(
                dst_crs,
                cogzilla_proj::CrsModel::Geographic
                    | cogzilla_proj::CrsModel::Epsg3857
                    | cogzilla_proj::CrsModel::WorldMercator
                    | cogzilla_proj::CrsModel::CylindricalEqualArea(_)
            )
            && matches!(
                crs,
                cogzilla_proj::CrsModel::Geographic
                    | cogzilla_proj::CrsModel::Epsg3857
                    | cogzilla_proj::CrsModel::WorldMercator
                    | cogzilla_proj::CrsModel::CylindricalEqualArea(_)
            );
        if is_separable_fast {
            // O(w + h) fast path: zero 2D allocation, zero spawn_blocking overhead, and
            // enables 32 KB `BboxCoordSource::Separable` GPU uploads instead of 128 MB `Exact2D`.
            let wrap_lo = crs.geographic_0_360_min_lon(&ifd.pixel_to_crs, ifd.width);
            let crs_to_pixel = ifd.crs_to_pixel;
            let ifd_w_f = ifd.width as f32;
            let ifd_h_f = ifd.height as f32;
            let to_src_crs = |x: f64, y: f64| -> (f64, f64) {
                let (mut sx, sy) = match dst_crs {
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
                };
                if let Some(lo) = wrap_lo
                    && sx.is_finite()
                    && sx < lo
                {
                    sx += 360.0;
                }
                (sx, sy)
            };
            let (origin_x, origin_y) = match dst_crs {
                cogzilla_proj::CrsModel::CylindricalEqualArea(cea) => {
                    (cea.false_easting, cea.false_northing)
                }
                _ => (0.0, 0.0),
            };
            let mut u_cols = vec![f32::NAN; w];
            let mut min_u = f32::INFINITY;
            let mut max_u = f32::NEG_INFINITY;
            for (px, slot) in u_cols.iter_mut().enumerate() {
                let x_coord = bbox[0] + (px as f64 + 0.5) * dlx;
                let (sx, _) = to_src_crs(x_coord, origin_y);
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
                let (_, sy) = to_src_crs(origin_x, y_coord);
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
                min_u = f32::INFINITY;
                max_u = f32::NEG_INFINITY;
                min_v = f32::INFINITY;
                max_v = f32::NEG_INFINITY;
            }
            if let Some(pm) = poly_mask {
                let (mask_bits, covered) = pm.rasterize_all_touched_bits(w, h, bbox, dst_crs);
                if covered == 0 {
                    min_u = f32::INFINITY;
                    max_u = f32::NEG_INFINITY;
                    min_v = f32::INFINITY;
                    max_v = f32::NEG_INFINITY;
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
            // Try 17x17 coarse Grid2D fast path (2.3 KB vs 128 MB Exact2D!) for curved
            // projections (UTM, Albers, LCC, Polar Stereo) and RPC00B sensor models when all
            // 289 control knots are finite and interior probes verify bilinear error < 0.05 px.
            let geos_near_limb = match crs.unshifted() {
                cogzilla_proj::CrsModel::Geostationary(p) => {
                    let limb_cos = (p.a / p.big_h) + 0.08;
                    let sample_near_limb = |x: f64, y: f64| -> bool {
                        let (lon_deg, lat_deg) = match dst_crs {
                            cogzilla_proj::CrsModel::Epsg3857 => {
                                cogzilla_proj::mercator_to_lonlat_deg(x, y)
                            }
                            cogzilla_proj::CrsModel::Geographic => (x, y),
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
            let grid2d_fast = if ifd.gcp_poly.is_none()
                && !geos_near_limb
                && !matches!(dst_crs.unshifted(), cogzilla_proj::CrsModel::Geostationary(_))
            {
                let wrap_lo = crs.geographic_0_360_min_lon(&ifd.pixel_to_crs, ifd.width);
                let crs_to_pixel = ifd.crs_to_pixel;
                let ifd_w_f = ifd.width as f32;
                let ifd_h_f = ifd.height as f32;
                let full_res = primary.index.full_res();
                let rpc_scale_x = (full_res.width as f64) / (ifd.width.max(1) as f64);
                let rpc_scale_y = (full_res.height as f64) / (ifd.height.max(1) as f64);
                let project_px = |px_f: f64, py_f: f64| -> (f32, f32) {
                    let x = bbox[0] + (px_f + 0.5) * dlx;
                    let y = bbox[3] - (py_f + 0.5) * dly;
                    if let Some(ref resolved) = rpc_ctx {
                        let (lon, lat) = crate::ortho::dst_xy_to_lonlat_deg(dst_crs, x, y);
                        if !lon.is_finite() || !lat.is_finite() {
                            return (f32::NAN, f32::NAN);
                        }
                        let elev = match dem.as_deref() {
                            Some(d) => d.sample_lonlat(lon, lat).unwrap_or(resolved.base_height),
                            None => resolved.base_height,
                        };
                        let (u, v) = resolved.model.forward_to_ifd_uv(
                            lon,
                            lat,
                            elev,
                            rpc_scale_x,
                            rpc_scale_y,
                        );
                        return (u as f32, v as f32);
                    }
                    let (mut sx, sy) = match dst_crs {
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
                    };
                    if let Some(lo) = wrap_lo
                        && sx.is_finite()
                        && sx < lo
                    {
                        sx += 360.0;
                    }
                    if sx.is_finite() && sy.is_finite() {
                        let (col, row) = crs_to_pixel.forward(sx, sy);
                        ((col - 0.5) as f32, (row - 0.5) as f32)
                    } else {
                        (f32::NAN, f32::NAN)
                    }
                };
                let mut grid_u = [0.0f32; 289];
                let mut grid_v = [0.0f32; 289];
                let mut all_finite = true;
                let cell_x = (w as f64) / 16.0;
                let cell_y = (h as f64) / 16.0;
                'grid: for gy in 0..17usize {
                    let py_f = (gy as f64) * cell_y;
                    for gx in 0..17usize {
                        let px_f = (gx as f64) * cell_x;
                        let (uu, vv) = project_px(px_f, py_f);
                        if !uu.is_finite() || !vv.is_finite() {
                            all_finite = false;
                            break 'grid;
                        }
                        grid_u[gy * 17 + gx] = uu;
                        grid_v[gy * 17 + gx] = vv;
                    }
                }
                if all_finite {
                    // Verify curvature / relief accuracy against bilinear interpolation (< 0.05 px).
                    let mut accurate = true;
                    if rpc_ctx.is_some() {
                        let check_subcell = dem.as_deref().is_some_and(|d| d.may_have_subcell_relief());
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
                                    let fx = fx_c as f32;
                                    let fy = fy_c as f32;
                                    let u_top = grid_u[i00] + fx * (grid_u[i00 + 1] - grid_u[i00]);
                                    let u_bot = grid_u[i00 + 17] + fx * (grid_u[i00 + 18] - grid_u[i00 + 17]);
                                    let bi_u = u_top + fy * (u_bot - u_top);
                                    let v_top = grid_v[i00] + fx * (grid_v[i00 + 1] - grid_v[i00]);
                                    let v_bot = grid_v[i00 + 17] + fx * (grid_v[i00 + 18] - grid_v[i00 + 17]);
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
                    } else {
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
                            let i0 = gy * 17 + 15;
                            let i1 = gy * 17 + 16;
                            track(
                                grid_u[i0] + tx_end * (grid_u[i1] - grid_u[i0]),
                                grid_v[i0] + tx_end * (grid_v[i1] - grid_v[i0]),
                            );
                        }
                        for gx in 0..16usize {
                            let i0 = 15 * 17 + gx;
                            let i1 = 16 * 17 + gx;
                            track(
                                grid_u[i0] + ty_end * (grid_u[i1] - grid_u[i0]),
                                grid_v[i0] + ty_end * (grid_v[i1] - grid_v[i0]),
                            );
                        }
                        let c00 = 15 * 17 + 15;
                        let c10 = 15 * 17 + 16;
                        let c01 = 16 * 17 + 15;
                        let c11 = 16 * 17 + 16;
                        let u_t = grid_u[c00] + tx_end * (grid_u[c10] - grid_u[c00]);
                        let u_b = grid_u[c01] + tx_end * (grid_u[c11] - grid_u[c01]);
                        let v_t = grid_v[c00] + tx_end * (grid_v[c10] - grid_v[c00]);
                        let v_b = grid_v[c01] + tx_end * (grid_v[c11] - grid_v[c01]);
                        track(u_t + ty_end * (u_b - u_t), v_t + ty_end * (v_b - v_t));

                        if max_u < -1.0 || min_u > ifd_w_f || max_v < -1.0 || min_v > ifd_h_f {
                            min_u = f32::INFINITY;
                            max_u = f32::NEG_INFINITY;
                            min_v = f32::INFINITY;
                            max_v = f32::NEG_INFINITY;
                        }
                        if let Some(pm) = poly_mask {
                            let (mask_bits, covered) =
                                pm.rasterize_all_touched_bits(w, h, bbox, dst_crs);
                            if covered == 0 {
                                min_u = f32::INFINITY;
                                max_u = f32::NEG_INFINITY;
                                min_v = f32::INFINITY;
                                max_v = f32::NEG_INFINITY;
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
                            Some((
                                BboxCoordMap::Grid2D { grid_u, grid_v },
                                min_u,
                                max_u,
                                min_v,
                                max_v,
                            ))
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
            let build_uv_maps = {
        let crs = crs.clone();
        let dst_crs = dst_crs.clone();
        let wrap_lo = crs.geographic_0_360_min_lon(&ifd.pixel_to_crs, ifd.width);
        let wrap_hi = crs.geographic_neg_180_max_lon(&ifd.pixel_to_crs, ifd.width);
        let crs_to_pixel = ifd.crs_to_pixel;
        let gcp_poly = ifd.gcp_poly.clone();
        let ifd_width = ifd.width;
        let ifd_height = ifd.height;
        let full_res = primary.index.full_res();
        let rpc_scale_x = (full_res.width as f64) / (ifd.width.max(1) as f64);
        let rpc_scale_y = (full_res.height as f64) / (ifd.height.max(1) as f64);
        let rpc_ctx = rpc_ctx.clone();
        let dem = dem.clone();
        let poly_mask = poly_mask.cloned();
        move || {
            let map_crs_to_px = |sx: f64, sy: f64| -> (f64, f64) {
                if let Some(ref poly) = gcp_poly {
                    poly.crs_to_pixel(sx, sy)
                } else {
                    crs_to_pixel.forward(sx, sy)
                }
            };
            let touched_mask: Option<Vec<bool>> = poly_mask
                .as_ref()
                .map(|pm| pm.rasterize_all_touched(w, h, bbox, &dst_crs));
            let to_src_crs = |x: f64, y: f64| -> (f64, f64) {
                let (mut sx, sy) = match &dst_crs {
                    cogzilla_proj::CrsModel::Epsg3857 => crs.from_3857(x, y),
                    cogzilla_proj::CrsModel::Geographic => {
                        let lon = if x > 180.0 {
                            x - 360.0
                        } else if x < -180.0 {
                            x + 360.0
                        } else {
                            x
                        };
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
                };
                if sx.is_finite() {
                    if let Some(lo) = wrap_lo
                        && sx < lo
                    {
                        sx += 360.0;
                    } else if let Some(hi) = wrap_hi
                        && sx > hi
                    {
                        sx -= 360.0;
                    }
                }
                (sx, sy)
            };
            let dst_to_ifd_uv = |x_coord: f64, y_coord: f64| -> (f64, f64) {
                if let Some(ref resolved) = rpc_ctx {
                    let (lon, lat) = crate::ortho::dst_xy_to_lonlat_deg(&dst_crs, x_coord, y_coord);
                    if !lon.is_finite() || !lat.is_finite() {
                        return (f64::NAN, f64::NAN);
                    }
                    let elev = match dem.as_deref() {
                        Some(d) => d.sample_lonlat(lon, lat).unwrap_or(resolved.base_height),
                        None => resolved.base_height,
                    };
                    return resolved.model.forward_to_ifd_uv(
                        lon,
                        lat,
                        elev,
                        rpc_scale_x,
                        rpc_scale_y,
                    );
                }
                let (sx, sy) = to_src_crs(x_coord, y_coord);
                if sx.is_finite() && sy.is_finite() {
                    let (col, row) = map_crs_to_px(sx, sy);
                    (col - 0.5, row - 0.5)
                } else {
                    (f64::NAN, f64::NAN)
                }
            };
            let mut u_map = vec![f32::NAN; w * h];
            let mut v_map = vec![f32::NAN; w * h];
            let mut min_u = f32::INFINITY;
            let mut max_u = f32::NEG_INFINITY;
            let mut min_v = f32::INFINITY;
            let mut max_v = f32::NEG_INFINITY;
            let ifd_w_f = ifd_width as f32;
            let ifd_h_f = ifd_height as f32;

            // Separable 1D fast path: when both dst_crs and src_crs are separable cylindrical/geographic
            // projections and the raster is axis-aligned, u depends only on px and v depends only on py.
            // Uses w + h exact evaluations (faster than a 16-px bilinear grid and 100% exact at every row).
            let is_separable = rpc_ctx.is_none()
                && gcp_poly.is_none()
                && crs_to_pixel.is_axis_aligned()
                && matches!(
                    dst_crs,
                    cogzilla_proj::CrsModel::Geographic
                        | cogzilla_proj::CrsModel::Epsg3857
                        | cogzilla_proj::CrsModel::WorldMercator
                        | cogzilla_proj::CrsModel::CylindricalEqualArea(_)
                )
                && matches!(
                    crs,
                    cogzilla_proj::CrsModel::Geographic
                        | cogzilla_proj::CrsModel::Epsg3857
                        | cogzilla_proj::CrsModel::WorldMercator
                        | cogzilla_proj::CrsModel::CylindricalEqualArea(_)
                );
            if is_separable {
                // Probe separable axes at the destination CRS's origin (0, 0) / (false_easting, false_northing)
                // so a partially overlapping CylindricalEqualArea bbox whose midpoint falls beyond ±y_pole
                // or ±x_max never produces NaN for every column/row.
                let (origin_x, origin_y) = match &dst_crs {
                    cogzilla_proj::CrsModel::CylindricalEqualArea(cea) => {
                        (cea.false_easting, cea.false_northing)
                    }
                    _ => (0.0, 0.0),
                };
                let mut u_cols = vec![f32::NAN; w];
                for px in 0..w {
                    let x_coord = bbox[0] + (px as f64 + 0.5) * dlx;
                    let (sx, _) = to_src_crs(x_coord, origin_y);
                    if sx.is_finite() {
                        let uu = (crs_to_pixel.a * sx + crs_to_pixel.c - 0.5) as f32;
                        if uu >= -1.0 && uu <= ifd_w_f {
                            u_cols[px] = uu;
                        }
                    }
                }
                let mut v_rows = vec![f32::NAN; h];
                for py in 0..h {
                    let y_coord = bbox[3] - (py as f64 + 0.5) * dly;
                    let (_, sy) = to_src_crs(origin_x, y_coord);
                    if sy.is_finite() {
                        let vv = (crs_to_pixel.e * sy + crs_to_pixel.f - 0.5) as f32;
                        if vv >= -1.0 && vv <= ifd_h_f {
                            v_rows[py] = vv;
                        }
                    }
                }
                for py in 0..h {
                    let vv = v_rows[py];
                    if !vv.is_finite() {
                        continue;
                    }
                    let row_off = py * w;
                    if let Some(ref tm) = touched_mask {
                        for px in 0..w {
                            let uu = u_cols[px];
                            if tm[row_off + px] && uu.is_finite() {
                                u_map[row_off + px] = uu;
                                v_map[row_off + px] = vv;
                                min_u = min_u.min(uu);
                                max_u = max_u.max(uu);
                                min_v = min_v.min(vv);
                                max_v = max_v.max(vv);
                            }
                        }
                    } else {
                        for px in 0..w {
                            let uu = u_cols[px];
                            if uu.is_finite() {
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
                return (u_map, v_map, min_u, max_u, min_v, max_v);
            }

            const STEP: usize = 16;
            let gw = w.div_ceil(STEP) + 1;
            let gh = h.div_ceil(STEP) + 1;
            let mut grid_u = vec![f64::NAN; gw * gh];
            let mut grid_v = vec![f64::NAN; gw * gh];
            for gy in 0..gh {
                let py_f = (gy * STEP).min(h) as f64;
                let y_coord = bbox[3] - py_f * dly;
                for gx in 0..gw {
                    let px_f = (gx * STEP).min(w) as f64;
                    let x_coord = bbox[0] + px_f * dlx;
                    let (u, v) = dst_to_ifd_uv(x_coord, y_coord);
                    if u.is_finite() && v.is_finite() {
                        grid_u[gy * gw + gx] = u;
                        grid_v[gy * gw + gx] = v;
                    }
                }
            }

            let mid_tol = if rpc_ctx.is_some() { 0.05 } else { 1e-3 };
            let check_subcell = dem.as_deref().is_some_and(|d| d.may_have_subcell_relief());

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
                    let u00 = grid_u[i00];
                    let u10 = grid_u[i00 + 1];
                    let u01 = grid_u[i00 + gw];
                    let u11 = grid_u[i00 + gw + 1];
                    let v00 = grid_v[i00];
                    let v10 = grid_v[i00 + 1];
                    let v01 = grid_v[i00 + gw];
                    let v11 = grid_v[i00 + gw + 1];
                    let all_finite = u00.is_finite()
                        && u10.is_finite()
                        && u01.is_finite()
                        && u11.is_finite()
                        && v00.is_finite()
                        && v10.is_finite()
                        && v01.is_finite()
                        && v11.is_finite();

                    // Skip entire cell if all 4 corners + midpoint are strictly outside the source image
                    // bounds, and fall back to exact per-pixel projection if the cell has high curvature
                    // (> mid_tol midpoint error) or wraps across the antimeridian / pole in X or Y.
                    let mut use_bilinear = all_finite;
                    if all_finite {
                        let sub_pts: &[(f64, f64)] = if check_subcell {
                            &[(0.5, 0.5), (0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)]
                        } else {
                            &[(0.5, 0.5)]
                        };
                        let mut mid_ok = true;
                        for &(fx, fy) in sub_pts {
                            let x_sub = bbox[0] + ((x0 as f64) + fx * ((x1 - x0) as f64)) * dlx;
                            let y_sub = bbox[3] - ((y0 as f64) + fy * ((y1 - y0) as f64)) * dly;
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
                        } else {
                            let cu_min = u00.min(u10).min(u01).min(u11) as f32;
                            let cu_max = u00.max(u10).max(u01).max(u11) as f32;
                            let cv_min = v00.min(v10).min(v01).min(v11) as f32;
                            let cv_max = v00.max(v10).max(v01).max(v11) as f32;
                            if cu_max < -1.0 || cu_min > ifd_w_f || cv_max < -1.0 || cv_min > ifd_h_f
                            {
                                continue;
                            }
                            if (ifd_width >= 64 && w > STEP * 2 && (cu_max - cu_min) > 0.5 * ifd_w_f)
                                || (ifd_height >= 64
                                    && h > STEP * 2
                                    && (cv_max - cv_min) > 0.5 * ifd_h_f)
                            {
                                use_bilinear = false;
                            }
                        }
                    }

                    for py in y0..y1 {
                        let row_off = py * w;
                        let ty = (py as f64 + 0.5 - y0 as f64) * inv_dy;
                        let lat = bbox[3] - (py as f64 + 0.5) * dly;
                        if use_bilinear {
                            let ul = u00 + (u01 - u00) * ty;
                            let ur = u10 + (u11 - u10) * ty;
                            let vl = v00 + (v01 - v00) * ty;
                            let vr = v10 + (v11 - v10) * ty;
                            let du = (ur - ul) * inv_dx;
                            let dv = (vr - vl) * inv_dx;
                            let mut u_cur = ul + 0.5 * du;
                            let mut v_cur = vl + 0.5 * dv;
                            if let Some(ref tm) = touched_mask {
                                for px in x0..x1 {
                                    if tm[row_off + px] {
                                        let uu = u_cur as f32;
                                        let vv = v_cur as f32;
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
                                    let uu = u_cur as f32;
                                    let vv = v_cur as f32;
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
                                    u_cur += du;
                                    v_cur += dv;
                                }
                            }
                        } else {
                            for px in x0..x1 {
                                let lon = bbox[0] + (px as f64 + 0.5) * dlx;
                                if let Some(ref tm) = touched_mask
                                    && !tm[row_off + px] {
                                        continue;
                                    }
                                let (u, v) = dst_to_ifd_uv(lon, lat);
                                let uu = u as f32;
                                let vv = v as f32;
                                if uu >= -1.0 && uu <= ifd_w_f && vv >= -1.0 && vv <= ifd_h_f {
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
        }
    };
    let (u_map, v_map, min_u, max_u, min_v, max_v) = if w * h >= 65_536 || poly_mask.is_some() {
        engine.run_heavy_cpu(build_uv_maps).await
    } else {
        build_uv_maps()
    };
    (BboxCoordMap::Exact2D { u_map, v_map }, min_u, max_u, min_v, max_v)
    }
    }
    };

    // Empty check: zero source pixel centers mapped into the requested tile/bbox/feature.
    // Only return 404 when the requested bbox genuinely does not intersect the dataset footprint;
    // coarse grids over wide/dateline-spanning polygons whose pixel centers miss narrow edge
    // overlaps still overlap the dataset and should render an empty (all-nodata) 200 image.
    let empty_but_overlapping = if !min_u.is_finite() {
        let full = primary.index.full_res();
        if let Some(ref resolved) = rpc_ctx {
            let rb = resolved.model.wgs84_bounds(full.width, full.height, resolved.base_height);
            let wb = crate::ortho::wgs84_bounds_for_dst_bbox(dst_crs, bbox);
            let overlaps = crate::ortho::wgs84_boxes_intersect(rb, wb);
            if !overlaps {
                return Err(EngineError::NotFound(format!(
                    "request is outside dataset bounds [{:.6}, {:.6}, {:.6}, {:.6}]",
                    rb[0], rb[1], rb[2], rb[3]
                )));
            }
        } else if !crate::helpers::tile_box_intersects_cog(crs, full, dst_crs, bbox) {
            let rb = crs.wgs84_bounds(&full.pixel_to_crs, full.gcp_poly.as_deref(), full.width, full.height);
            return Err(EngineError::NotFound(format!(
                "request is outside dataset bounds [{:.6}, {:.6}, {:.6}, {:.6}]",
                rb[0], rb[1], rb[2], rb[3]
            )));
        }
        true
    } else {
        false
    };

    let (footprint_sx, footprint_sy) = if native_preview {
        (
            (ifd.width as f64 / w as f64) as f32,
            (ifd.height as f64 / h as f64) as f32,
        )
    } else if let Some(ref resolved) = rpc_ctx {
        let full = primary.index.full_res();
        let (rx0, ry0) = resolved.model.nominal_deg_per_px();
        let ifd_rx = rx0 * (full.width as f64) / (ifd.width.max(1) as f64);
        let ifd_ry = ry0 * (full.height as f64) / (ifd.height.max(1) as f64);
        let sx = if target_rx.is_finite() && ifd_rx > 0.0 {
            (target_rx / ifd_rx).max(1e-3) as f32
        } else {
            1.0
        };
        let sy = if target_ry.is_finite() && ifd_ry > 0.0 {
            (target_ry / ifd_ry).max(1e-3) as f32
        } else {
            1.0
        };
        (sx, sy)
    } else {
        let ifd_rx = ifd.pixel_to_crs.a.hypot(ifd.pixel_to_crs.d);
        let ifd_ry = ifd.pixel_to_crs.b.hypot(ifd.pixel_to_crs.e);
        let sx = if target_rx.is_finite() && ifd_rx > 0.0 {
            (target_rx / ifd_rx).max(1e-3) as f32
        } else {
            1.0
        };
        let sy = if target_ry.is_finite() && ifd_ry > 0.0 {
            (target_ry / ifd_ry).max(1e-3) as f32
        } else {
            1.0
        };
        (sx, sy)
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
    // GDAL-style widened kernel when the request shrinks the overview (bilinear/cubic/
    // cubicspline/lanczos): the support grows to `radius * scale` source pixels.
    let widen_kernel = resample != ResampleMode::Nearest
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
        let hx = 0.5 * footprint_sx;
        let hy = 0.5 * footprint_sy;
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
    let grid_w = tx1 - tx0 + 1;
    let grid_h = ty1 - ty0 + 1;
    Ok(BboxGridGeom {
        coord_map,
        footprint_sx,
        footprint_sy,
        widen_kernel,
        tx0,
        tx1,
        ty0,
        ty1,
        grid_w,
        grid_h,
    })
}
