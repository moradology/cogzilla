//! Zarr zonal statistics, analytical coverage rasterization, and GPU-accelerated
//! weighted polygon statistics (`PreparedZarrZone`, `compute_zarr_mask_stats_bands_with_ctx`).

use std::collections::BTreeMap;
use std::sync::atomic::Ordering;

use cogzilla_raster::WorkingMemorySite;
use cogzilla_zarr::{
    ArrangedDims, ArrayMeta, TemporalCubeGpu, ZarrCaps, ZarrError, ZarrGeo,
    ZarrGrid, ZarrStore,
};
use cogzilla_zonal::{
    COV_EPS, HistDtype, PIXEL_SET_EPS, PixelAreaModel, PlanarParts, PolygonMask, PreparedZonalGeom,
    RingToPixelOpts, StatsOptions, WeightedStatsParams, ZonalGeomKind,
    compute_typed_weighted_band_stats, compute_typed_weighted_f64_band_stats,
    densify_ring_lonlat_to_pixel, densify_ring_lonlat_with, lon_period_px, lonlat_to_dataset_crs,
    polygon_total_area_px, polygon_union_area_px, rasterize_exact_coverage, rasterize_lines_and_points_into,
    rasterize_line_geodesic_lengths_m, rasterize_line_geodesic_lengths_m_with, ring_lon_shifts,
    snap_near_int, wgs84_geographic_cell_area_m2, wgs84_lonlat_segment_length_m,
    wgs84_radii_and_cos,
};
use serde_json::Value;

use crate::engine_stats::EngineStats;
use crate::gpu::{GpuBackend, try_gpu_weighted_polygon_bands};
use crate::work::{
    exact_coverage_burn_bytes, exact_cpu_reducer_scratch_bytes, resize_lease_checked,
};
use crate::zarr::ctx::ZarrVarCtx;
use crate::zarr::render::{ZarrBandSelection, configure_band_source};

#[derive(Debug, Clone, Copy)]
pub struct ZoneChunkPixel {
    pub lx: usize,
    pub ly: usize,
    pub cov: f64,
    pub weight: f64,
    pub area_m2: f64,
    pub length_m: f64,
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

/// Pre-rasterized exact analytical coverage & physical geometry measures for a Zarr zonal query,
/// shared between single-slice zonal stats and chunk-amortized zonal timeseries (#797).
#[derive(Debug)]
pub struct PreparedZarrZone {
    pub c0: usize,
    pub r0: usize,
    pub win_w: usize,
    pub win_h: usize,
    pub cov: Vec<f64>,
    pub geom: PreparedZonalGeom,
}

#[inline]
pub(super) fn outside_result(empty_if_outside: bool) -> Result<Option<PreparedZarrZone>, ZarrError> {
    if empty_if_outside {
        Ok(None)
    } else {
        Err(ZarrError::OutOfBounds {
            detail: "GeoJSON feature does not intersect Zarr dataset bounds".into(),
        })
    }
}

type PixelPath = Vec<(f64, f64)>;

pub(super) fn project_lines_and_points(
    mask: &PolygonMask,
    geo: &ZarrGeo,
    mut include_px: impl FnMut(f64, f64),
) -> (Vec<PixelPath>, PixelPath) {
    let mut px_lines = Vec::new();
    let mut px_points = Vec::new();
    for line in &mask.lines {
        let shifts = zarr_ring_lon_shifts(line, geo);
        for &shift in &shifts {
            let densified = project_line_lonlat_to_pixel_for_zarr(line, geo, shift, line.len());
            for &(c, r) in &densified {
                include_px(c, r);
            }
            if !densified.is_empty() {
                px_lines.push(densified);
            }
        }
    }
    for &(lon, lat) in &mask.points {
        if let Some((c, r)) = geo.lonlat_to_pixel(lon, lat) {
            include_px(c, r);
            px_points.push((c, r));
        }
    }

    (px_lines, px_points)
}

impl PreparedZarrZone {
    pub fn prepare(
        var_meta: &ArrayMeta,
        dims: &ArrangedDims,
        geo: &ZarrGeo,
        mask: &PolygonMask,
        empty_if_outside: bool,
    ) -> Result<Option<Self>, ZarrError> {
        Ok(Self::prepare_with_working_mem(var_meta, dims, geo, mask, empty_if_outside, None)?
            .map(|(zone, _)| zone))
    }

    /// Like [`Self::prepare`], but reserves checked peak rasterization working memory from
    /// `working_mem` *before* allocating coverage and geometry buffers, shrinking the returned
    /// [`cogzilla_raster::WorkingMemoryLease`] to the retained zone footprint once built.
    pub fn prepare_with_working_mem(
        var_meta: &ArrayMeta,
        dims: &ArrangedDims,
        geo: &ZarrGeo,
        mask: &PolygonMask,
        empty_if_outside: bool,
        working_mem: Option<&std::sync::Arc<cogzilla_raster::WorkingMemoryBudget>>,
    ) -> Result<Option<(Self, cogzilla_raster::WorkingMemoryLease)>, ZarrError> {
        let mut work_lease = cogzilla_raster::WorkingMemoryLease::inert();
        let zone = Self::prepare_into_lease(
            var_meta,
            dims,
            geo,
            mask,
            empty_if_outside,
            working_mem,
            &mut work_lease,
            0,
        )?;
        Ok(zone.map(|z| (z, work_lease)))
    }

    /// Like [`Self::prepare_with_working_mem`], but grows a caller-owned request-level `work_lease`
    /// above `base_retained_bytes` so multi-feature requests never self-contend into `Busy` (503)
    /// and cleanly report `TooLarge` (413) when the cumulative footprint exceeds the budget.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_into_lease(
        var_meta: &ArrayMeta,
        dims: &ArrangedDims,
        geo: &ZarrGeo,
        mask: &PolygonMask,
        empty_if_outside: bool,
        working_mem: Option<&std::sync::Arc<cogzilla_raster::WorkingMemoryBudget>>,
        work_lease: &mut cogzilla_raster::WorkingMemoryLease,
        base_retained_bytes: u64,
    ) -> Result<Option<Self>, ZarrError> {
        if mask.is_empty() {
            return Ok(None);
        }
        if !mask.polygons.is_empty()
            && let ZarrGrid::Curvilinear2D(curv) = &geo.grid
        {
            let result = crate::zarr::zonal_curvilinear::prepare_curvilinear_into_lease(
                var_meta,
                dims,
                geo,
                curv,
                mask,
                empty_if_outside,
                working_mem,
                work_lease,
                base_retained_bytes,
            );
            if result.is_err() {
                work_lease.shrink_to(base_retained_bytes);
            }
            return result;
        }
        let ifd_w = var_meta.shape[dims.x_axis] as usize;
        let ifd_h = var_meta.shape[dims.y_axis] as usize;

        let mut px_polys: Vec<Vec<Vec<(f64, f64)>>> = Vec::new();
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
        let (px_lines, px_points) =
            project_lines_and_points(mask, geo, |c, r| include_pt(c, r, true));

        if !min_c.is_finite()
            || max_c < 0.0
            || max_r < 0.0
            || min_c >= ifd_w as f64
            || min_r >= ifd_h as f64
        {
            return outside_result(empty_if_outside);
        }

        let c0 = (min_c.floor().max(0.0) as usize).min(ifd_w.saturating_sub(1));
        let r0 = (min_r.floor().max(0.0) as usize).min(ifd_h.saturating_sub(1));
        let c1 = (win_max_c.ceil().max(0.0) as usize).min(ifd_w);
        let r1 = (win_max_r.ceil().max(0.0) as usize).min(ifd_h);
        let win_w = c1.saturating_sub(c0).max(1);
        let win_h = r1.saturating_sub(r0).max(1);

        if let Some(budget) = working_mem {
            resize_lease_checked(
                budget,
                work_lease,
                WorkingMemorySite::NativeZonal,
                exact_coverage_burn_bytes(win_w, win_h)
                    .and_then(|b| base_retained_bytes.checked_add(b)),
            )?;
        }

        let mut cov = rasterize_exact_coverage(&px_polys, &[], &[], c0, r0, win_w, win_h);
        let geom = if !px_polys.is_empty() {
            let area_model = build_zarr_pixel_area_model(geo, c0, r0, win_w, win_h)
                .for_polygon(&px_polys, &cov, [c0, r0], win_w,
                    !px_lines.is_empty() || !px_points.is_empty(), |x, y| {
                        let (sx, sy) = geo.pixel_to_crs(x, y);
                        geo.crs.model.to_lonlat_deg(sx, sy)
                    }).map_err(|e| ZarrError::InvalidSelection { detail: e.to_string() })?;
            let total_area_px = Some(polygon_union_area_px(
                &planar.polys_px,
                parts_area_px,
                planar.lon_period_px,
                planar.coverage_matches().then_some(&cov[..]),
                c0,
                r0,
                win_w,
                win_h,
            ));
            PreparedZonalGeom::Polygon {
                area_model,
                total_area_px,
            }
        } else if !px_lines.is_empty() {
            let line_len_m = rasterize_zarr_line_lengths_m(&px_lines, geo, c0, r0, win_w, win_h)?;
            PreparedZonalGeom::Line { line_len_m }
        } else {
            PreparedZonalGeom::Point
        };
        rasterize_lines_and_points_into(
            &px_lines, &px_points, !px_polys.is_empty(), c0, r0, win_w, win_h, &mut cov,
        );
        let zone = Self {
            c0,
            r0,
            win_w,
            win_h,
            cov,
            geom,
        };
        work_lease.shrink_to(base_retained_bytes.saturating_add(zone.retained_bytes()));
        Ok(Some(zone))
    }

    /// Retained heap bytes held by `self.cov` and any geometry area/length buffer.
    #[inline]
    pub fn retained_bytes(&self) -> u64 {
        let cov_bytes = (self.cov.len() as u64).saturating_mul(8);
        let geom_bytes = match &self.geom {
            PreparedZonalGeom::Polygon { area_model, .. } => match area_model {
                PixelAreaModel::Constant(_) => 0,
                PixelAreaModel::PerRow(vals)
                | PixelAreaModel::Covered { vals, .. }
                | PixelAreaModel::PerCell { vals, .. }
                | PixelAreaModel::Lattice { vals, .. } => (vals.len() as u64).saturating_mul(8),
                PixelAreaModel::Separable {
                    col_widths,
                    row_factors,
                } => (col_widths.len().saturating_add(row_factors.len()) as u64).saturating_mul(8),
            },
            PreparedZonalGeom::Line { line_len_m } => (line_len_m.len() as u64).saturating_mul(8),
            PreparedZonalGeom::Point => 0,
        };
        cov_bytes.saturating_add(geom_bytes)
    }

    /// Estimated CPU weighted-stats scratch bytes (`values + weights` plus radix-sort ping-pong
    /// buffer sized to covered pixels `cov > COV_EPS`: `2 * 24 = 48` bytes/covered pixel when
    /// area/length weighting allocates `(key, cov, weight)` triples, or `2 * 16 = 32` bytes/covered
    /// pixel otherwise).
    pub(crate) fn cpu_stats_scratch_bytes(&self, area_weighted: bool) -> Option<u64> {
        let covered = self.cov.iter().filter(|&&c| c > COV_EPS).count();
        let weighted = area_weighted
            && match &self.geom {
                PreparedZonalGeom::Polygon { area_model, .. } => !area_model.is_constant(),
                PreparedZonalGeom::Line { .. } => true,
                PreparedZonalGeom::Point => false,
            };
        exact_cpu_reducer_scratch_bytes(covered, weighted)
    }

    #[inline]
    pub fn geom_kind(&self) -> ZonalGeomKind {
        self.geom.kind()
    }

    #[inline]
    pub fn total_poly_area_px(&self) -> Option<f64> {
        self.geom.total_poly_area_px()
    }

    #[inline]
    pub fn weighted_params<'a>(
        &'a self,
        area_weighted: bool,
        description: &'a str,
        opts: &'a StatsOptions,
    ) -> WeightedStatsParams<'a> {
        WeightedStatsParams {
            cov: &self.cov,
            win_w: self.win_w,
            win_h: self.win_h,
            geom: self.geom.as_weighted_geom(),
            area_weighted,
            description,
            opts,
        }
    }

    /// Group covered pixels (`cov > COV_EPS`) by `(tx, ty)` spatial chunk, pruning all
    /// zero-coverage spatial chunks before issuing any chunk fetches.
    pub fn active_chunk_slots(
        &self,
        tile_w: usize,
        tile_h: usize,
        area_weighted: bool,
    ) -> Vec<ZoneChunkSlot> {
        let use_area_w = matches!(
            &self.geom,
            PreparedZonalGeom::Polygon { area_model, .. }
                if area_weighted && !area_model.is_constant()
        );
        let mut by_chunk: BTreeMap<(u32, u32), Vec<ZoneChunkPixel>> = BTreeMap::new();
        for dy in 0..self.win_h {
            let gy = self.r0 + dy;
            let ty = (gy / tile_h) as u32;
            let ly = gy % tile_h;
            let row_off = dy * self.win_w;
            for dx in 0..self.win_w {
                let idx = row_off + dx;
                let c = self.cov[idx];
                if c <= COV_EPS {
                    continue;
                }
                let gx = self.c0 + dx;
                let tx = (gx / tile_w) as u32;
                let lx = gx % tile_w;
                let (area_m2, length_m, weight) = match &self.geom {
                    PreparedZonalGeom::Polygon { area_model, .. } => {
                        let a = area_model.covered_area_at(dx, dy, c);
                        (a, 0.0, if use_area_w { a } else { c })
                    }
                    PreparedZonalGeom::Line { line_len_m } => {
                        let lm = line_len_m[idx];
                        (0.0, lm, if area_weighted { lm } else { c })
                    }
                    PreparedZonalGeom::Point => (0.0, 0.0, c),
                };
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
                        length_m,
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

pub(crate) struct ZarrMaskStatsRequest<'a> {
    pub gpu_backend: Option<&'a GpuBackend>,
    pub stats: Option<&'a EngineStats>,
    pub geo: &'a ZarrGeo,
    pub mask: &'a PolygonMask,
    pub area_weighted: bool,
    pub unscale: bool,
    pub nodata: Option<f64>,
    pub opts: &'a StatsOptions,
    pub empty_if_outside: bool,
    pub temporal_gpu: Option<&'a dyn TemporalCubeGpu>,
}

pub(crate) async fn compute_zarr_mask_stats_bands_with_ctx<Z: ZarrStore>(
    ctx: ZarrVarCtx<'_, Z>,
    req: &ZarrMaskStatsRequest<'_>,
    caps: &ZarrCaps,
    bands: &[(String, ZarrBandSelection)],
    expression: Option<&str>,
) -> Result<Value, ZarrError> {
    let sel_var = ctx.sel_var;
    let caches = ctx.caches;
    let ZarrMaskStatsRequest {
        gpu_backend,
        stats,
        geo,
        mask,
        area_weighted,
        unscale,
        nodata,
        opts,
        empty_if_outside,
        temporal_gpu,
    } = *req;
    let compiled_exprs = match expression {
        Some(raw) => Some(crate::zarr::ops::compile_zarr_pointwise_expressions(
            raw,
            bands.len(),
        )?),
        None => None,
    };
    let var_name = sel_var.name.as_str();
    let var_meta = sel_var.meta;
    let Some((zone, mut zone_lease)) = PreparedZarrZone::prepare_with_working_mem(
        var_meta,
        &sel_var.dims,
        geo,
        mask,
        empty_if_outside,
        Some(&caches.working_mem),
    )?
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

    let win_len = zone.win_w * zone.win_h;
    let win_rect = (
        zone.c0 as u32,
        zone.r0 as u32,
        (zone.c0 + zone.win_w) as u32,
        (zone.r0 + zone.win_h) as u32,
    );

    let is_wide_f64 = compiled_exprs.is_none()
        && (var_meta.dtype.needs_f64()
            || (unscale && !var_meta.dtype.is_complex() && var_meta.scale_offset_f64().is_some()));
    let live_planes = if compiled_exprs.is_some() { bands.len().saturating_add(1) } else { 1 };
    let base_bytes = cogzilla_raster::checked_working_bytes(&[
        win_len,
        live_planes,
        if is_wide_f64 { 8 } else { 4 },
    ])
    .and_then(|b| zone.retained_bytes().checked_add(b));
    let with_cpu_bytes = base_bytes
        .and_then(|b| b.checked_add(zone.cpu_stats_scratch_bytes(area_weighted)?));
    let runs_cpu_upfront = is_wide_f64
        || gpu_backend.is_none()
        || !matches!(zone.geom, PreparedZonalGeom::Polygon { .. });
    resize_lease_checked(
        &caches.working_mem,
        &mut zone_lease,
        WorkingMemorySite::NativeZonal,
        if runs_cpu_upfront { with_cpu_bytes } else { base_bytes },
    )?;

    if let Some(exprs) = compiled_exprs {
        let mut band_planes: Vec<Vec<f32>> = Vec::with_capacity(bands.len());
        for (_, selection) in bands {
            let wb = ctx
                .read_window(selection, win_rect, 16, caps, nodata, unscale, temporal_gpu)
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
            let stat = if let PreparedZonalGeom::Polygon {
                area_model,
                total_area_px,
            } = &zone.geom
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
                    area_model,
                    *total_area_px,
                    &opts_eff,
                ) && vals.len() == 1
                {
                    if let Some(st) = stats {
                        st.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                    }
                    vals.remove(0)
                } else {
                    resize_lease_checked(
                        &caches.working_mem,
                        &mut zone_lease,
                        WorkingMemorySite::NativeZonal,
                        with_cpu_bytes,
                    )?;
                    compute_typed_weighted_band_stats(
                        &eval_pixels,
                        &zone.weighted_params(area_weighted, expr_name, &expr_opts),
                    )
                }
            } else {
                compute_typed_weighted_band_stats(
                    &eval_pixels,
                    &zone.weighted_params(area_weighted, expr_name, &expr_opts),
                )
            };
            out.insert(format!("b{}", i + 1), stat);
        }
        return Ok(Value::Object(out));
    }

    let mut out = serde_json::Map::with_capacity(bands.len());
    for (label, selection) in bands {
        let wb = ctx
            .read_window(
                selection,
                win_rect,
                16,
                caps,
                nodata,
                unscale,
                if is_wide_f64 { None } else { temporal_gpu },
            )
            .await?;

        let refs = wb.block_refs();
        let src = configure_band_source(&wb, &refs, var_meta.dtype, unscale, nodata, selection);

        let band_stat = if is_wide_f64 {
            let mut pixels = Vec::with_capacity(win_len);
            for r in zone.r0..zone.r0 + zone.win_h {
                for c in zone.c0..zone.c0 + zone.win_w {
                    pixels.push(src.sample_f64_checked(c as i32, r as i32));
                }
            }
            let mut f64_opts = opts.clone();
            if f64_opts.hist_dtype.is_none() {
                f64_opts.hist_dtype = Some(HistDtype::Float64);
            }
            compute_typed_weighted_f64_band_stats(
                &pixels,
                &zone.weighted_params(area_weighted, var_name, &f64_opts),
            )
        } else {
            let mut pixels = Vec::with_capacity(win_len);
            for r in zone.r0..zone.r0 + zone.win_h {
                for c in zone.c0..zone.c0 + zone.win_w {
                    pixels.push(src.sample_checked(c as i32, r as i32));
                }
            }
            if let PreparedZonalGeom::Polygon {
                area_model,
                total_area_px,
            } = &zone.geom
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
                    area_model,
                    *total_area_px,
                    &opts_eff,
                ) && vals.len() == 1
                {
                    if let Some(st) = stats {
                        st.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                    }
                    vals.remove(0)
                } else {
                    resize_lease_checked(
                        &caches.working_mem,
                        &mut zone_lease,
                        WorkingMemorySite::NativeZonal,
                        with_cpu_bytes,
                    )?;
                    compute_typed_weighted_band_stats(
                        &pixels,
                        &zone.weighted_params(area_weighted, var_name, opts),
                    )
                }
            } else {
                compute_typed_weighted_band_stats(
                    &pixels,
                    &zone.weighted_params(area_weighted, var_name, opts),
                )
            }
        };
        out.insert(label.clone(), band_stat);
    }
    Ok(Value::Object(out))
}

#[inline]
pub(super) fn unwrap_quad_longitudes(pts: &mut [(f64, f64); 4]) {
    let ref_lon = pts[0].0;
    for pt in &mut pts[1..] {
        pt.0 = cogzilla_proj::unwrap_lon_near(pt.0, ref_lon);
    }
}

/// Compute exact analytical coverage-weighted zonal statistics JSON `{ "b1": ... }` for a Zarr
/// selection over `mask`, dispatching through `cogzilla_tiler::gpu::try_gpu_weighted_polygon_bands`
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
    unwrap_quad_longitudes(&mut pts);
    let mean_lat = 0.25 * (pts[0].1 + pts[1].1 + pts[2].1 + pts[3].1);
    let area_rad2 = cogzilla_zonal::ring_signed_area(&pts).abs() * (std::f64::consts::PI / 180.0).powi(2);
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

/// Collect interior parameter crossings `t ∈ (0, 1)` where a CRS segment `p0 -> p1`
/// intersects any rectilinear cell edge in `col_bounds` or `row_bounds`.
fn collect_rectilinear_edge_breaks(
    rect: &cogzilla_zarr::RectilinearGrid,
    p0_crs: (f64, f64),
    p1_crs: (f64, f64),
    col_bounds: (usize, usize),
    row_bounds: (usize, usize),
    t_breaks: &mut Vec<f64>,
) {
    let (sx0, sy0) = p0_crs;
    let (sx1, sy1) = p1_crs;
    let (col_lo, col_hi) = col_bounds;
    let (row_lo, row_hi) = row_bounds;
    t_breaks.clear();
    t_breaks.push(0.0);
    t_breaks.push(1.0);
    let dx = sx1 - sx0;
    let dy = sy1 - sy0;
    if dx != 0.0 {
        let p0 = rect.x.coord_to_pixel(sx0);
        let p1 = rect.x.coord_to_pixel(sx1);
        let lo_i = (p0.min(p1).ceil() as isize).max(col_lo as isize);
        let hi_i = (p0.max(p1).floor() as isize).min(col_hi as isize);
        if lo_i <= hi_i {
            for c in (lo_i as usize)..=(hi_i as usize) {
                let t = (rect.x.edge(c) - sx0) / dx;
                if t > 0.0 && t < 1.0 {
                    t_breaks.push(t);
                }
            }
        }
    }
    if dy != 0.0 {
        let q0 = rect.y.coord_to_pixel(sy0);
        let q1 = rect.y.coord_to_pixel(sy1);
        let lo_i = (q0.min(q1).ceil() as isize).max(row_lo as isize);
        let hi_i = (q0.max(q1).floor() as isize).min(row_hi as isize);
        if lo_i <= hi_i {
            for r in (lo_i as usize)..=(hi_i as usize) {
                let t = (rect.y.edge(r) - sy0) / dy;
                if t > 0.0 && t < 1.0 {
                    t_breaks.push(t);
                }
            }
        }
    }
    t_breaks.sort_unstable_by(|a, b| a.total_cmp(b));
}

/// Project a WGS84 `(lon, lat)` polyline into native pixel coordinates for any [`ZarrGeo`] grid.
///
/// On `Rectilinear1D` grids with unevenly spaced axes, splits each CRS segment directly at every
/// rectilinear cell-edge crossing before mapping to pixel space so pixel-space chords never cut
/// across the wrong cells.
fn project_line_lonlat_to_pixel_for_zarr(
    line: &[(f64, f64)],
    geo: &ZarrGeo,
    lon_shift_deg: f64,
    total_vertices_hint: usize,
) -> Vec<(f64, f64)> {
    let ZarrGrid::Rectilinear1D(rect) = &geo.grid else {
        return densify_ring_lonlat_to_pixel_for_zarr(line, geo, lon_shift_deg, total_vertices_hint);
    };
    if line.len() < 2 {
        return Vec::new();
    }
    let is_geo_dataset = geo.crs.model.is_geographic();
    let is_wgs84_geo = geo.crs.model.is_wgs84_degrees();
    let max_step_deg = if total_vertices_hint > 2048 { 0.1 } else { 0.01 };
    let mut crs_pts: Vec<(f64, f64)> = Vec::with_capacity(line.len());
    let to_crs = |lon: f64, lat: f64| {
        lonlat_to_dataset_crs(&geo.crs.model, is_geo_dataset, is_wgs84_geo, lon_shift_deg, lon, lat)
    };
    for i in 0..line.len() {
        let (x0, y0) = line[i];
        crs_pts.push(to_crs(x0, y0));
        if i + 1 < line.len() {
            let (x1, y1) = line[i + 1];
            let dist = (x1 - x0).hypot(y1 - y0);
            if dist > max_step_deg {
                let segs = ((dist / max_step_deg).ceil() as usize).clamp(1, 64);
                for k in 1..segs {
                    let t = k as f64 / segs as f64;
                    crs_pts.push(to_crs(x0 + t * (x1 - x0), y0 + t * (y1 - y0)));
                }
            }
        }
    }

    let nx = rect.x.centers.len();
    let ny = rect.y.centers.len();
    let map_crs = |sx: f64, sy: f64| -> (f64, f64) {
        if !(sx.is_finite() && sy.is_finite()) {
            return (f64::NAN, f64::NAN);
        }
        (
            snap_near_int(rect.x.coord_to_pixel(sx)),
            snap_near_int(rect.y.coord_to_pixel(sy)),
        )
    };
    let mut out = Vec::with_capacity(crs_pts.len() * 2);
    let mut t_breaks = Vec::with_capacity(64);
    for seg in crs_pts.windows(2) {
        let (sx0, sy0) = seg[0];
        let (sx1, sy1) = seg[1];
        if out.is_empty() {
            out.push(map_crs(sx0, sy0));
        }
        if !(sx0.is_finite() && sy0.is_finite() && sx1.is_finite() && sy1.is_finite()) {
            out.push(map_crs(sx1, sy1));
            continue;
        }
        collect_rectilinear_edge_breaks(
            rect,
            (sx0, sy0),
            (sx1, sy1),
            (0, nx),
            (0, ny),
            &mut t_breaks,
        );
        let dx = sx1 - sx0;
        let dy = sy1 - sy0;
        let mut prev_t = 0.0_f64;
        for &t in &t_breaks[1..] {
            if t - prev_t <= 1e-15 && t < 1.0 {
                continue;
            }
            out.push(map_crs(sx0 + t * dx, sy0 + t * dy));
            prev_t = t;
        }
    }
    out
}

/// Compute per-cell physical WGS84 geodesic line lengths (metres) over
/// `[c0..c0+win_w) × [r0..r0+win_h)` for any [`ZarrGeo`] grid (`Regular`, `Rectilinear1D`,
/// or `Curvilinear2D`).
///
/// On `Rectilinear1D` grids, clips each source segment directly against the rectilinear cell edges
/// in dataset CRS rather than along straight pixel-space chords.
pub fn rasterize_zarr_line_lengths_m(
    lines_px: &[Vec<(f64, f64)>],
    geo: &ZarrGeo,
    c0: usize,
    r0: usize,
    win_w: usize,
    win_h: usize,
) -> Result<Vec<f64>, ZarrError> {
    if let Some(aff) = geo.regular_affine() {
        return rasterize_line_geodesic_lengths_m(lines_px, &geo.crs.model, aff, c0, r0, win_w, win_h)
            .map_err(|e| ZarrError::InvalidSelection {
                detail: e.to_string(),
            });
    }
    if let ZarrGrid::Rectilinear1D(rect) = &geo.grid {
        let mut len_m = vec![0.0_f64; win_w * win_h];
        if win_w == 0 || win_h == 0 || lines_px.is_empty() {
            return Ok(len_m);
        }
        let c0_i = c0 as i64;
        let r0_i = r0 as i64;
        let c1_i = c0_i + win_w as i64;
        let r1_i = r0_i + win_h as i64;
        let mut t_breaks: Vec<f64> = Vec::with_capacity(64);
        for line in lines_px {
            for seg in line.windows(2) {
                let (px0, py0) = seg[0];
                let (px1, py1) = seg[1];
                if !(px0.is_finite() && py0.is_finite() && px1.is_finite() && py1.is_finite()) {
                    continue;
                }
                let sx0 = rect.x.pixel_to_coord(px0);
                let sy0 = rect.y.pixel_to_coord(py0);
                let sx1 = rect.x.pixel_to_coord(px1);
                let sy1 = rect.y.pixel_to_coord(py1);
                if !(sx0.is_finite() && sy0.is_finite() && sx1.is_finite() && sy1.is_finite()) {
                    return Err(ZarrError::InvalidSelection {
                        detail: "non-finite cell-edge coordinate while measuring rectilinear line length"
                            .into(),
                    });
                }
                let dx = sx1 - sx0;
                let dy = sy1 - sy0;
                if dx == 0.0 && dy == 0.0 {
                    continue;
                }
                collect_rectilinear_edge_breaks(
                    rect,
                    (sx0, sy0),
                    (sx1, sy1),
                    (c0, c0 + win_w),
                    (r0, r0 + win_h),
                    &mut t_breaks,
                );
                for k in 0..t_breaks.len() - 1 {
                    let ta = t_breaks[k];
                    let tb = t_breaks[k + 1];
                    if tb - ta <= 1e-15 {
                        continue;
                    }
                    let mid_t = 0.5 * (ta + tb);
                    let mx = sx0 + mid_t * dx;
                    let my = sy0 + mid_t * dy;
                    let snap_cell = |v: f64| -> i64 {
                        let r = v.round();
                        if (v - r).abs() < 1e-12 {
                            r as i64
                        } else {
                            v.floor() as i64
                        }
                    };
                    let c = if px0 == px1 {
                        snap_cell(px0)
                    } else {
                        snap_cell(rect.x.coord_to_pixel(mx))
                    };
                    let r = if py0 == py1 {
                        snap_cell(py0)
                    } else {
                        snap_cell(rect.y.coord_to_pixel(my))
                    };
                    if c >= c0_i && c < c1_i && r >= r0_i && r < r1_i {
                        let idx = (r - r0_i) as usize * win_w + (c - c0_i) as usize;
                        let (lo0, la0) = geo.crs.model.to_lonlat_deg(sx0 + ta * dx, sy0 + ta * dy);
                        let (lo1, la1) = geo.crs.model.to_lonlat_deg(sx0 + tb * dx, sy0 + tb * dy);
                        let seg_m = wgs84_lonlat_segment_length_m(lo0, la0, lo1, la1).map_err(|e| {
                            ZarrError::InvalidSelection {
                                detail: e.to_string(),
                            }
                        })?;
                        len_m[idx] += seg_m;
                    }
                }
            }
        }
        return Ok(len_m);
    }
    rasterize_line_geodesic_lengths_m_with(lines_px, c0, r0, win_w, win_h, |px, py| {
        let (sx, sy) = geo.pixel_to_crs(px, py);
        if !(sx.is_finite() && sy.is_finite()) {
            return (f64::NAN, f64::NAN);
        }
        geo.crs.model.to_lonlat_deg(sx, sy)
    })
    .map_err(|e| ZarrError::InvalidSelection {
        detail: e.to_string(),
    })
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
mod tests;
