//! Zarr zonal statistics, analytical coverage rasterization, and GPU-accelerated
//! weighted polygon statistics (`PreparedZarrZone`, `compute_zarr_mask_stats`).

use std::collections::BTreeMap;
use std::sync::atomic::Ordering;

use cogzilla_zarr::{
    ArrangedDims, ArrayMeta, SelectedVariable, TemporalCubeGpu, ZarrCaps, ZarrError, ZarrGeo,
    ZarrGrid, ZarrStore,
};
use cogzilla_zonal::{
    COV_EPS, HistDtype, PIXEL_SET_EPS, PixelAreaModel, PolygonMask, RingToPixelOpts, StatsOptions,
    WeightedStatsParams, ZonalGeomKind, compute_weighted_band_stats_with_params,
    compute_weighted_f64_band_stats_with_params, densify_ring_lonlat_to_pixel,
    densify_ring_lonlat_with, lonlat_to_dataset_crs, polygon_total_area_px,
    polygon_union_area_px, lon_period_px, rasterize_exact_coverage, PlanarParts, ring_lon_shifts, wgs84_geographic_cell_area_m2,
    wgs84_radii_and_cos,
};
use serde_json::Value;

use crate::engine_stats::EngineStats;
use crate::gpu::{GpuBackend, try_gpu_weighted_polygon_bands};
use crate::zarr::cache::ZarrCaches;
use crate::zarr::render::{
    ZarrBandSelection, ZarrWindowReadParams, configure_band_source, read_zarr_window,
};

#[derive(Debug, Clone, Copy)]
pub struct ZoneChunkPixel {
    pub lx: usize,
    pub ly: usize,
    pub cov: f64,
    pub weight: f64,
    pub area_m2: f64,
    pub in_pixel_set: bool,
}

#[derive(Debug)]
pub struct ZoneChunkSlot {
    pub tx: u32,
    pub ty: u32,
    pub pixels: Vec<ZoneChunkPixel>,
    pub all_count: usize,
    pub in_set_count: usize,
}

/// Pre-rasterized exact analytical coverage & ellipsoidal area model for a Zarr zonal query,
/// shared between single-slice zonal stats and chunk-amortized zonal timeseries (#797).
#[derive(Debug)]
pub struct PreparedZarrZone {
    pub c0: usize,
    pub r0: usize,
    pub win_w: usize,
    pub win_h: usize,
    pub cov: Vec<f64>,
    pub area_model: PixelAreaModel,
    pub geom_kind: ZonalGeomKind,
    pub total_poly_area_px: Option<f64>,
}

impl PreparedZarrZone {
    pub fn prepare(
        var_meta: &ArrayMeta,
        dims: &ArrangedDims,
        geo: &ZarrGeo,
        mask: &PolygonMask,
        empty_if_outside: bool,
    ) -> Result<Option<Self>, ZarrError> {
        if mask.is_empty() {
            return Ok(None);
        }
        let ifd_w = var_meta.shape[dims.x_axis] as usize;
        let ifd_h = var_meta.shape[dims.y_axis] as usize;

        let mut px_polys: Vec<Vec<Vec<(f64, f64)>>> = Vec::new();
        let mut px_lines: Vec<Vec<(f64, f64)>> = Vec::new();
        let mut px_points: Vec<(f64, f64)> = Vec::new();
        let mut min_c = f64::INFINITY;
        let mut max_c = f64::NEG_INFINITY;
        let mut min_r = f64::INFINITY;
        let mut max_r = f64::NEG_INFINITY;
        let mut win_max_c = f64::NEG_INFINITY;
        let mut win_max_r = f64::NEG_INFINITY;
        let mut include_pt = |c: f64, r: f64, pad_cell: bool| {
            if c.is_finite() && r.is_finite() {
                min_c = min_c.min(c);
                max_c = max_c.max(c);
                min_r = min_r.min(r);
                max_r = max_r.max(r);
                win_max_c = win_max_c.max(if pad_cell { c.floor() + 1.0 } else { c });
                win_max_r = win_max_r.max(if pad_cell { r.floor() + 1.0 } else { r });
            }
        };
        let lon_period = match &geo.grid {
            ZarrGrid::Regular(aff) => lon_period_px(aff, geo.crs.model.is_geographic()),
            _ => None,
        };
        let mut planar = PlanarParts::new(mask.polygons.len(), lon_period);
        let mut parts_area_px = 0.0_f64;
        let project = |poly: &Vec<Vec<(f64, f64)>>, shift: f64| -> Vec<Vec<(f64, f64)>> {
            poly.iter()
                .map(|ring| densify_ring_lonlat_to_pixel_for_zarr(ring, geo, shift, ring.len()))
                .collect()
        };
        for poly in &mask.polygons {
            let shifts = zarr_ring_lon_shifts(poly.first().map(Vec::as_slice).unwrap_or(&[]), geo);
            let copies: Vec<_> = shifts.iter().map(|&shift| project(poly, shift)).collect();
            for &(c, r) in copies.iter().flatten().flatten() {
                include_pt(c, r, false);
            }
            if let Some(first) = copies.first() {
                parts_area_px += polygon_total_area_px(std::slice::from_ref(first));
            }
            planar.add(&shifts, &copies, |shift| project(poly, shift));
            px_polys.extend(copies);
        }
        for line in &mask.lines {
            let shifts = zarr_ring_lon_shifts(line, geo);
            for &shift in &shifts {
                let densified =
                    densify_ring_lonlat_to_pixel_for_zarr(line, geo, shift, line.len());
                for &(c, r) in &densified {
                    include_pt(c, r, true);
                }
                if !densified.is_empty() {
                    px_lines.push(densified);
                }
            }
        }
        for &(lon, lat) in &mask.points {
            if let Some((c, r)) = geo.lonlat_to_pixel(lon, lat) {
                include_pt(c, r, true);
                px_points.push((c, r));
            }
        }

        if !min_c.is_finite()
            || max_c < 0.0
            || max_r < 0.0
            || min_c >= ifd_w as f64
            || min_r >= ifd_h as f64
        {
            if empty_if_outside {
                return Ok(None);
            }
            return Err(ZarrError::OutOfBounds {
                detail: "GeoJSON feature does not intersect Zarr dataset bounds".into(),
            });
        }

        let c0 = (min_c.floor().max(0.0) as usize).min(ifd_w.saturating_sub(1));
        let r0 = (min_r.floor().max(0.0) as usize).min(ifd_h.saturating_sub(1));
        let c1 = (win_max_c.ceil().max(0.0) as usize).min(ifd_w);
        let r1 = (win_max_r.ceil().max(0.0) as usize).min(ifd_h);
        let win_w = c1.saturating_sub(c0).max(1);
        let win_h = r1.saturating_sub(r0).max(1);

        let cov = rasterize_exact_coverage(&px_polys, &px_lines, &px_points, c0, r0, win_w, win_h);
        let geom_kind = if !px_polys.is_empty() {
            ZonalGeomKind::Polygon
        } else if !px_lines.is_empty() {
            ZonalGeomKind::Line
        } else {
            ZonalGeomKind::Point
        };
        let area_model = build_zarr_pixel_area_model(geo, c0, r0, win_w, win_h);
        let total_poly_area_px = (geom_kind == ZonalGeomKind::Polygon).then(|| {
            let polygons_only =
                px_lines.is_empty() && px_points.is_empty() && planar.coverage_matches();
            polygon_union_area_px(
                &planar.polys_px,
                parts_area_px,
                planar.lon_period_px,
                polygons_only.then_some(&cov[..]),
                c0,
                r0,
                win_w,
                win_h,
            )
        });
        Ok(Some(Self {
            c0,
            r0,
            win_w,
            win_h,
            cov,
            area_model,
            geom_kind,
            total_poly_area_px,
        }))
    }

    /// Group covered pixels (`cov > COV_EPS`) by `(tx, ty)` spatial chunk, pruning all
    /// zero-coverage spatial chunks before issuing any chunk fetches.
    pub fn active_chunk_slots(
        &self,
        tile_w: usize,
        tile_h: usize,
        area_weighted: bool,
    ) -> Vec<ZoneChunkSlot> {
        let use_area_w = self.geom_kind == ZonalGeomKind::Polygon
            && area_weighted
            && !self.area_model.is_constant();
        let mut by_chunk: BTreeMap<(u32, u32), Vec<ZoneChunkPixel>> = BTreeMap::new();
        for dy in 0..self.win_h {
            let gy = self.r0 + dy;
            let ty = (gy / tile_h) as u32;
            let ly = gy % tile_h;
            let row_off = dy * self.win_w;
            for dx in 0..self.win_w {
                let c = self.cov[row_off + dx];
                if c <= COV_EPS {
                    continue;
                }
                let gx = self.c0 + dx;
                let tx = (gx / tile_w) as u32;
                let lx = gx % tile_w;
                let area_m2 = if self.geom_kind == ZonalGeomKind::Polygon {
                    c * self.area_model.area_at(dx, dy)
                } else {
                    0.0
                };
                let weight = if use_area_w { area_m2 } else { c };
                let in_pixel_set = c > PIXEL_SET_EPS;
                by_chunk
                    .entry((ty, tx))
                    .or_default()
                    .push(ZoneChunkPixel {
                        lx,
                        ly,
                        cov: c,
                        weight,
                        area_m2,
                        in_pixel_set,
                    });
            }
        }
        by_chunk
            .into_iter()
            .map(|((ty, tx), pixels)| {
                let all_count = pixels.len();
                let in_set_count = pixels.iter().filter(|p| p.in_pixel_set).count();
                ZoneChunkSlot {
                    tx,
                    ty,
                    pixels,
                    all_count,
                    in_set_count,
                }
            })
            .collect()
    }
}

/// Parameters for [`compute_zarr_mask_stats`].
pub struct ZarrMaskStatsParams<'a, Z: ZarrStore> {
    pub gpu_backend: Option<&'a GpuBackend>,
    pub stats: Option<&'a EngineStats>,
    pub caches: &'a ZarrCaches,
    pub store: &'a Z,
    pub sel_var: &'a SelectedVariable<'a>,
    pub geo: &'a ZarrGeo,
    pub selection: &'a ZarrBandSelection,
    pub mask: &'a PolygonMask,
    pub area_weighted: bool,
    pub unscale: bool,
    pub nodata: Option<f64>,
    pub opts: &'a StatsOptions,
    pub empty_if_outside: bool,
    pub temporal_gpu: Option<&'a dyn TemporalCubeGpu>,
}

impl<Z: ZarrStore> std::fmt::Debug for ZarrMaskStatsParams<'_, Z> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ZarrMaskStatsParams")
            .field("area_weighted", &self.area_weighted)
            .field("unscale", &self.unscale)
            .finish_non_exhaustive()
    }
}

/// Compute exact analytical coverage-weighted zonal statistics JSON for one or more Zarr
/// band selections over `mask`, optionally applying a pointwise `expression`.
pub async fn compute_zarr_mask_stats_bands<Z: ZarrStore>(
    params: &ZarrMaskStatsParams<'_, Z>,
    bands: &[(String, ZarrBandSelection)],
    expression: Option<&str>,
) -> Result<Value, ZarrError> {
    let ZarrMaskStatsParams {
        gpu_backend,
        stats,
        caches,
        store,
        sel_var,
        geo,
        mask,
        area_weighted,
        unscale,
        nodata,
        opts,
        empty_if_outside,
        temporal_gpu,
        ..
    } = *params;
    let compiled_exprs = match expression {
        Some(raw) => Some(crate::zarr::ops::compile_zarr_pointwise_expressions(
            raw,
            bands.len(),
        )?),
        None => None,
    };
    let var_name = sel_var.name.as_str();
    let var_meta = sel_var.meta;
    let Some(zone) =
        PreparedZarrZone::prepare(var_meta, &sel_var.dims, geo, mask, empty_if_outside)?
    else {
        if let Some(exprs) = compiled_exprs {
            let mut out = serde_json::Map::with_capacity(exprs.len());
            for (i, (name, _)) in exprs.iter().enumerate() {
                let empty = crate::zonal_native::empty_single_band_stats_json(name, opts);
                if let Some(v) = empty.get("b1") {
                    out.insert(format!("b{}", i + 1), v.clone());
                }
            }
            return Ok(Value::Object(out));
        }
        let mut out = serde_json::Map::with_capacity(bands.len());
        let empty = crate::zonal_native::empty_single_band_stats_json(var_name, opts);
        if let Some(v) = empty.get("b1") {
            for (label, _) in bands {
                out.insert(label.clone(), v.clone());
            }
        }
        return Ok(Value::Object(out));
    };

    let caps = ZarrCaps::from_env();
    let win_len = zone.win_w * zone.win_h;

    if let Some(exprs) = compiled_exprs {
        let mut band_planes: Vec<Vec<f32>> = Vec::with_capacity(bands.len());
        for (_, selection) in bands {
            let wb = read_zarr_window(&ZarrWindowReadParams {
                store,
                caches,
                sel_var,
                selection,
                x0: zone.c0 as u32,
                y0: zone.r0 as u32,
                x1: (zone.c0 + zone.win_w) as u32,
                y1: (zone.r0 + zone.win_h) as u32,
                max_concurrency: 16,
                caps: &caps,
                nodata,
                unscale,
                gpu: temporal_gpu,
            })
            .await?;
            let refs = wb.block_refs();
            let src = configure_band_source(&wb, &refs, var_meta.dtype, unscale, nodata, selection);
            let mut pixels = Vec::with_capacity(win_len);
            for r in zone.r0..zone.r0 + zone.win_h {
                for c in zone.c0..zone.c0 + zone.win_w {
                    pixels.push(src.sample_checked(c as i32, r as i32));
                }
            }
            band_planes.push(pixels);
        }
        let mut expr_opts = opts.clone();
        expr_opts.hist_dtype = Some(HistDtype::Float32);
        let mut out = serde_json::Map::with_capacity(exprs.len());
        for (i, (expr_name, prog)) in exprs.iter().enumerate() {
            let eval_pixels = crate::zarr::ops::eval_zarr_expr_plane(prog, &band_planes, win_len);
            let stat = if zone.geom_kind == ZonalGeomKind::Polygon
                && let Some(gpu) = gpu_backend
            {
                let mut opts_eff = expr_opts.clone();
                opts_eff.area_weighted = area_weighted;
                if let Some(mut vals) = try_gpu_weighted_polygon_bands(
                    gpu,
                    &[(expr_name.as_str(), &eval_pixels)],
                    &zone.cov,
                    zone.win_w,
                    zone.win_h,
                    &zone.area_model,
                    zone.total_poly_area_px,
                    &opts_eff,
                ) && vals.len() == 1
                {
                    if let Some(st) = stats {
                        st.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                    }
                    vals.remove(0)
                } else {
                    compute_weighted_band_stats_with_params(
                        &eval_pixels,
                        &WeightedStatsParams {
                            cov: &zone.cov,
                            win_w: zone.win_w,
                            win_h: zone.win_h,
                            area_model: &zone.area_model,
                            area_weighted,
                            geom_kind: zone.geom_kind,
                            line_len_m: None,
                            total_geom_area_px: zone.total_poly_area_px,
                            description: expr_name,
                            opts: &expr_opts,
                        },
                    )
                }
            } else {
                compute_weighted_band_stats_with_params(
                    &eval_pixels,
                    &WeightedStatsParams {
                        cov: &zone.cov,
                        win_w: zone.win_w,
                        win_h: zone.win_h,
                        area_model: &zone.area_model,
                        area_weighted,
                        geom_kind: zone.geom_kind,
                        line_len_m: None,
                        total_geom_area_px: zone.total_poly_area_px,
                        description: expr_name,
                        opts: &expr_opts,
                    },
                )
            };
            out.insert(format!("b{}", i + 1), stat);
        }
        return Ok(Value::Object(out));
    }

    let mut out = serde_json::Map::with_capacity(bands.len());
    for (label, selection) in bands {
        let wb = read_zarr_window(&ZarrWindowReadParams {
            store,
            caches,
            sel_var,
            selection,
            x0: zone.c0 as u32,
            y0: zone.r0 as u32,
            x1: (zone.c0 + zone.win_w) as u32,
            y1: (zone.r0 + zone.win_h) as u32,
            max_concurrency: 16,
            caps: &caps,
            nodata,
            unscale,
            gpu: temporal_gpu,
        })
        .await?;

        let refs = wb.block_refs();
        let src = configure_band_source(&wb, &refs, var_meta.dtype, unscale, nodata, selection);

        let band_stat = if (var_meta.dtype.needs_f64()
            || (unscale && !var_meta.dtype.is_complex() && var_meta.scale_offset_f64().is_some()))
            && !selection.is_temporal()
        {
            let mut pixels = Vec::with_capacity(win_len);
            for r in zone.r0..zone.r0 + zone.win_h {
                for c in zone.c0..zone.c0 + zone.win_w {
                    pixels.push(src.sample_f64_checked(c as i32, r as i32));
                }
            }
            compute_weighted_f64_band_stats_with_params(
                &pixels,
                &WeightedStatsParams {
                    cov: &zone.cov,
                    win_w: zone.win_w,
                    win_h: zone.win_h,
                    area_model: &zone.area_model,
                    area_weighted,
                    geom_kind: zone.geom_kind,
                    line_len_m: None,
                    total_geom_area_px: zone.total_poly_area_px,
                    description: var_name,
                    opts,
                },
            )
        } else {
            let mut pixels = Vec::with_capacity(win_len);
            for r in zone.r0..zone.r0 + zone.win_h {
                for c in zone.c0..zone.c0 + zone.win_w {
                    pixels.push(src.sample_checked(c as i32, r as i32));
                }
            }
            if zone.geom_kind == ZonalGeomKind::Polygon
                && let Some(gpu) = gpu_backend
            {
                let mut opts_eff = opts.clone();
                opts_eff.area_weighted = area_weighted;
                opts_eff.hist_dtype = opts_eff.hist_dtype.or_else(|| {
                    Some(if selection.is_temporal() {
                        HistDtype::Float64
                    } else {
                        HistDtype::for_sample_type(
                            var_meta.dtype,
                            unscale && src.scale_offset().is_some(),
                        )
                    })
                });
                if let Some(mut vals) = try_gpu_weighted_polygon_bands(
                    gpu,
                    &[(var_name, &pixels)],
                    &zone.cov,
                    zone.win_w,
                    zone.win_h,
                    &zone.area_model,
                    zone.total_poly_area_px,
                    &opts_eff,
                ) && vals.len() == 1
                {
                    if let Some(st) = stats {
                        st.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                    }
                    vals.remove(0)
                } else {
                    compute_weighted_band_stats_with_params(
                        &pixels,
                        &WeightedStatsParams {
                            cov: &zone.cov,
                            win_w: zone.win_w,
                            win_h: zone.win_h,
                            area_model: &zone.area_model,
                            area_weighted,
                            geom_kind: zone.geom_kind,
                            line_len_m: None,
                            total_geom_area_px: zone.total_poly_area_px,
                            description: var_name,
                            opts,
                        },
                    )
                }
            } else {
                compute_weighted_band_stats_with_params(
                    &pixels,
                    &WeightedStatsParams {
                        cov: &zone.cov,
                        win_w: zone.win_w,
                        win_h: zone.win_h,
                        area_model: &zone.area_model,
                        area_weighted,
                        geom_kind: zone.geom_kind,
                        line_len_m: None,
                        total_geom_area_px: zone.total_poly_area_px,
                        description: var_name,
                        opts,
                    },
                )
            }
        };
        out.insert(label.clone(), band_stat);
    }
    Ok(Value::Object(out))
}

/// Compute exact analytical coverage-weighted zonal statistics JSON `{ "b1": ... }` for a Zarr
/// selection over `mask`, dispatching through `cogzilla_tiler::gpu::try_gpu_weighted_polygon_bands`
/// when a hardware GPU backend is available.
pub async fn compute_zarr_mask_stats<Z: ZarrStore>(
    params: &ZarrMaskStatsParams<'_, Z>,
) -> Result<Value, ZarrError> {
    let single = [("b1".to_string(), params.selection.clone())];
    compute_zarr_mask_stats_bands(params, &single, None).await
}

/// Parameters for [`compute_zarr_mask_stats_for_asset`].
pub struct ZarrAssetMaskStatsParams<'a, Z: ZarrStore> {
    pub gpu_backend: Option<&'a GpuBackend>,
    pub stats: Option<&'a EngineStats>,
    pub caches: &'a ZarrCaches,
    pub store: &'a Z,
    pub store_prefix: &'a str,
    pub var_name: &'a str,
    pub meta: &'a ArrayMeta,
    pub dims: &'a ArrangedDims,
    pub geo: &'a ZarrGeo,
    pub pinned: &'a [(usize, u64)],
    pub mask: &'a PolygonMask,
    pub area_weighted: bool,
    pub unscale: bool,
    pub nodata: Option<f64>,
    pub opts: &'a StatsOptions,
}

impl<Z: ZarrStore> std::fmt::Debug for ZarrAssetMaskStatsParams<'_, Z> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ZarrAssetMaskStatsParams")
            .field("store_prefix", &self.store_prefix)
            .field("var_name", &self.var_name)
            .finish_non_exhaustive()
    }
}

/// Convenience wrapper for single-slice Zarr asset polygon statistics.
pub async fn compute_zarr_mask_stats_for_asset<Z: ZarrStore>(
    params: &ZarrAssetMaskStatsParams<'_, Z>,
) -> Result<Value, ZarrError> {
    let ZarrAssetMaskStatsParams {
        gpu_backend,
        stats,
        caches,
        store,
        store_prefix,
        var_name,
        meta,
        dims,
        geo,
        pinned,
        mask,
        area_weighted,
        unscale,
        nodata,
        opts,
    } = *params;
    let sel_var = SelectedVariable {
        name: var_name.to_string(),
        store_prefix: store_prefix.to_string(),
        meta,
        dims: dims.clone(),
        valid_min: None,
        valid_max: None,
    };
    let selection = ZarrBandSelection::Single(pinned.to_vec());
    compute_zarr_mask_stats(&ZarrMaskStatsParams {
        gpu_backend,
        stats,
        caches,
        store,
        sel_var: &sel_var,
        geo,
        selection: &selection,
        mask,
        area_weighted,
        unscale,
        nodata,
        opts,
        empty_if_outside: false,
        temporal_gpu: gpu_backend.and_then(|g| g.temporal_cube_gpu()),
    })
    .await
}

/// Exact WGS84 ellipsoidal ground area (m²) of pixel `[col..col+1, row..row+1]` on any [`ZarrGeo`]
/// by projecting the 4 pixel corners to `(lon, lat)` (with local antimeridian unwrapping) and
/// integrating the planar `(lon_rad, lat_rad)` quad times the local WGS84 metric factor `R_M * R_N * cos(phi)`.
fn wgs84_zarr_quad_area_m2(geo: &ZarrGeo, col: f64, row: f64) -> f64 {
    let corners = [(col, row), (col + 1.0, row), (col + 1.0, row + 1.0), (col, row + 1.0)];
    let mut pts = [(0.0_f64, 0.0_f64); 4];
    for (i, &(c, r)) in corners.iter().enumerate() {
        let (sx, sy) = geo.pixel_to_crs(c, r);
        if !sx.is_finite() || !sy.is_finite() {
            return 0.0;
        }
        let (lon, lat) = geo.crs.model.to_lonlat_deg(sx, sy);
        if !lon.is_finite() || !lat.is_finite() {
            return 0.0;
        }
        pts[i] = (lon, lat);
    }
    let ref_lon = pts[0].0;
    for pt in &mut pts[1..] {
        pt.0 = cogzilla_proj::unwrap_lon_near(pt.0, ref_lon);
    }
    let mean_lat = 0.25 * (pts[0].1 + pts[1].1 + pts[2].1 + pts[3].1);
    let mut twice_area_deg2 = 0.0_f64;
    for i in 0..4 {
        let j = (i + 1) & 3;
        twice_area_deg2 += pts[i].0 * pts[j].1 - pts[j].0 * pts[i].1;
    }
    let area_rad2 = 0.5 * twice_area_deg2.abs() * (std::f64::consts::PI / 180.0).powi(2);
    let (rm, rn, cos_phi) = wgs84_radii_and_cos(mean_lat);
    area_rad2 * rm * rn * cos_phi
}

fn build_zarr_per_cell(
    geo: &ZarrGeo,
    c0: usize,
    r0: usize,
    win_w: usize,
    win_h: usize,
) -> PixelAreaModel {
    let mut vals = Vec::with_capacity(win_w * win_h);
    let mut min_a = f64::INFINITY;
    let mut max_a = 0.0_f64;
    let mut sum_a = 0.0_f64;
    let mut valid = 0usize;
    for dy in 0..win_h {
        let r = (r0 + dy) as f64;
        for dx in 0..win_w {
            let c = (c0 + dx) as f64;
            let a = wgs84_zarr_quad_area_m2(geo, c, r);
            if a > 0.0 {
                min_a = min_a.min(a);
                max_a = max_a.max(a);
                sum_a += a;
                valid += 1;
            }
            vals.push(a);
        }
    }
    if valid == 0 {
        return PixelAreaModel::Constant(0.0);
    }
    let mean_a = sum_a / (valid as f64);
    if max_a > 0.0 && (max_a - min_a) / max_a < 1e-6 {
        return PixelAreaModel::Constant(mean_a);
    }
    PixelAreaModel::PerCell { vals, win_w }
}

/// Build a [`PixelAreaModel`] for any [`ZarrGeo`] grid over `[c0..c0+win_w, r0..r0+win_h)`.
pub fn build_zarr_pixel_area_model(
    geo: &ZarrGeo,
    c0: usize,
    r0: usize,
    win_w: usize,
    win_h: usize,
) -> PixelAreaModel {
    if win_w == 0 || win_h == 0 {
        return PixelAreaModel::Constant(0.0);
    }
    match &geo.grid {
        ZarrGrid::Regular(aff) => PixelAreaModel::build(&geo.crs.model, aff, c0, r0, win_w, win_h),
        ZarrGrid::Rectilinear1D(rect) => {
            if geo.crs.model.is_geographic() {
                let mut col_widths = Vec::with_capacity(win_w);
                let mut min_w = f64::INFINITY;
                let mut max_w = 0.0_f64;
                for dx in 0..win_w {
                    let w = (rect.x.edge(c0 + dx + 1) - rect.x.edge(c0 + dx)).abs();
                    min_w = min_w.min(w);
                    max_w = max_w.max(w);
                    col_widths.push(w);
                }
                let mut row_factors = Vec::with_capacity(win_h);
                let mut min_f = f64::INFINITY;
                let mut max_f = 0.0_f64;
                for dy in 0..win_h {
                    let lat0 = rect.y.edge(r0 + dy);
                    let lat1 = rect.y.edge(r0 + dy + 1);
                    let f = wgs84_geographic_cell_area_m2(0.0, 1.0, lat0, lat1);
                    min_f = min_f.min(f);
                    max_f = max_f.max(f);
                    row_factors.push(f);
                }
                let min_a = min_w * min_f;
                let max_a = max_w * max_f;
                if max_a > 0.0 && (max_a - min_a) / max_a < 1e-6 {
                    return PixelAreaModel::Constant(0.5 * (min_a + max_a));
                }
                return PixelAreaModel::Separable { col_widths, row_factors };
            }
            build_zarr_per_cell(geo, c0, r0, win_w, win_h)
        }
        ZarrGrid::Curvilinear2D(_) => build_zarr_per_cell(geo, c0, r0, win_w, win_h),
    }
}

/// Compute uniform `360°` longitude shifts (`0.0`, `+360.0`, `-360.0`) for a ring against a
/// [`ZarrGeo`] grid without tearing rings that cross `0°` or `±180°`.
pub fn zarr_ring_lon_shifts(ring: &[(f64, f64)], geo: &ZarrGeo) -> Vec<f64> {
    let Some(x_span) = geo.native_x_span() else {
        return vec![0.0];
    };
    ring_lon_shifts(ring, x_span)
}

/// Densify and project a WGS84 `(lon, lat)` ring into native pixel coordinates for any
/// [`ZarrGeo`] grid (`Regular`, `Rectilinear1D`, or `Curvilinear2D`).
pub fn densify_ring_lonlat_to_pixel_for_zarr(
    ring: &[(f64, f64)],
    geo: &ZarrGeo,
    lon_shift_deg: f64,
    total_vertices_hint: usize,
) -> Vec<(f64, f64)> {
    let is_geo_dataset = geo.crs.model.is_geographic();
    if let Some(aff) = geo.regular_affine()
        && let Some(c2p) = aff.invert()
    {
        return densify_ring_lonlat_to_pixel(
            ring,
            &RingToPixelOpts {
                crs: &geo.crs.model,
                crs_to_pixel: &c2p,
                gcp_poly: None,
                is_geo_dataset,
                densify_lonlat: !is_geo_dataset,
                lon_shift_deg,
                total_vertices_hint,
            },
        );
    }
    let is_wgs84_geo = geo.crs.model.is_wgs84_degrees();
    let use_unwrapped = geo.native_x_span().is_some();
    densify_ring_lonlat_with(ring, true, total_vertices_hint, |lon, lat| {
        let (sx, sy) = lonlat_to_dataset_crs(
            &geo.crs.model,
            is_geo_dataset,
            is_wgs84_geo,
            lon_shift_deg,
            lon,
            lat,
        );
        if use_unwrapped {
            geo.crs_to_pixel_unwrapped(sx, sy)
        } else {
            geo.crs_to_pixel(sx, sy)
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_proj::CrsModel;
    use cogzilla_raster::Affine2D;
    use cogzilla_zarr::{RectilinearAxis, RectilinearGrid, ZarrCrs};

    fn test_zarr_geo(crs: CrsModel, grid: ZarrGrid, width: u32, height: u32, bounds: [f64; 4]) -> ZarrGeo {
        ZarrGeo {
            crs: ZarrCrs {
                model: crs,
                epsg: None,
                description: "test".to_string(),
            },
            grid,
            width,
            height,
            bounds,
            x_dim: "x".to_string(),
            y_dim: "y".to_string(),
            lon_0_360: false,
            lon_wrap_shift: 0,
        }
    }

    #[test]
    fn zarr_ring_lon_shifts_handles_0_360_and_projected_grids() {
        let p2c_0_360 = Affine2D {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 0.0,
            e: -1.0,
            f: 90.0,
        };
        let zarr_0_360 = test_zarr_geo(
            CrsModel::Geographic,
            ZarrGrid::Regular(p2c_0_360),
            360,
            180,
            [0.0, -90.0, 360.0, 90.0],
        );

        let west_ring = [(-120.0, 30.0), (-110.0, 30.0), (-110.0, 40.0), (-120.0, 40.0), (-120.0, 30.0)];
        assert_eq!(zarr_ring_lon_shifts(&west_ring, &zarr_0_360), vec![360.0]);

        let prime_meridian_ring = [(-10.0, 10.0), (10.0, 10.0), (10.0, 20.0), (-10.0, 20.0), (-10.0, 10.0)];
        assert_eq!(zarr_ring_lon_shifts(&prime_meridian_ring, &zarr_0_360), vec![0.0, 360.0]);

        let p2c_merc = Affine2D {
            a: 1000.0,
            b: 0.0,
            c: -100_000.0,
            d: 0.0,
            e: -1000.0,
            f: 100_000.0,
        };
        let zarr_merc = test_zarr_geo(
            CrsModel::Epsg3857,
            ZarrGrid::Regular(p2c_merc),
            200,
            200,
            [-100_000.0, -100_000.0, 100_000.0, 100_000.0],
        );
        assert_eq!(zarr_ring_lon_shifts(&west_ring, &zarr_merc), vec![0.0]);
    }

    #[test]
    fn densify_ring_lonlat_to_pixel_for_zarr_matches_cog_grids() {
        let p2c_merc = Affine2D {
            a: 1000.0,
            b: 0.0,
            c: 0.0,
            d: 0.0,
            e: -1000.0,
            f: 6_000_000.0,
        };
        let c2p_merc = p2c_merc.invert().unwrap();
        let ring_merc = [(0.5, 45.0), (1.0, 45.0), (1.0, 45.5), (0.5, 45.5), (0.5, 45.0)];
        let zarr_reg_merc = test_zarr_geo(
            CrsModel::Epsg3857,
            ZarrGrid::Regular(p2c_merc),
            200,
            200,
            [0.0, 5_800_000.0, 200_000.0, 6_000_000.0],
        );
        let cog_pts = densify_ring_lonlat_to_pixel(
            &ring_merc,
            &RingToPixelOpts {
                crs: &CrsModel::Epsg3857,
                crs_to_pixel: &c2p_merc,
                gcp_poly: None,
                is_geo_dataset: false,
                densify_lonlat: true,
                lon_shift_deg: 0.0,
                total_vertices_hint: ring_merc.len(),
            },
        );
        let zarr_reg_pts = densify_ring_lonlat_to_pixel_for_zarr(&ring_merc, &zarr_reg_merc, 0.0, ring_merc.len());
        assert_eq!(cog_pts, zarr_reg_pts);

        let xs: Vec<f64> = (0..10).map(|i| 240.5 + i as f64).collect();
        let ys: Vec<f64> = (0..10).map(|i| 49.5 - i as f64).collect();
        let rect = RectilinearGrid {
            x: RectilinearAxis::from_centers("lon", &xs).unwrap(),
            y: RectilinearAxis::from_centers("lat", &ys).unwrap(),
        };
        let p2c_geo = Affine2D {
            a: 1.0,
            b: 0.0,
            c: 240.0,
            d: 0.0,
            e: -1.0,
            f: 50.0,
        };
        let c2p_geo = p2c_geo.invert().unwrap();
        let zarr_rect = test_zarr_geo(
            CrsModel::Geographic,
            ZarrGrid::Rectilinear1D(rect),
            10,
            10,
            [240.0, 40.0, 250.0, 50.0],
        );
        let geo_ring = [(-118.0, 48.0), (-115.0, 48.0), (-115.0, 44.0), (-118.0, 44.0), (-118.0, 48.0)];
        let cog_geo_pts = densify_ring_lonlat_to_pixel(
            &geo_ring,
            &RingToPixelOpts {
                crs: &CrsModel::Geographic,
                crs_to_pixel: &c2p_geo,
                gcp_poly: None,
                is_geo_dataset: true,
                densify_lonlat: true,
                lon_shift_deg: 360.0,
                total_vertices_hint: geo_ring.len(),
            },
        );
        let zarr_rect_pts = densify_ring_lonlat_to_pixel_for_zarr(&geo_ring, &zarr_rect, 360.0, geo_ring.len());
        assert_eq!(cog_geo_pts.len(), zarr_rect_pts.len());
        for (a, b) in cog_geo_pts.iter().zip(zarr_rect_pts.iter()) {
            assert!((a.0 - b.0).abs() < 1e-9 && (a.1 - b.1).abs() < 1e-9, "mismatch: {a:?} vs {b:?}");
        }
    }
}
