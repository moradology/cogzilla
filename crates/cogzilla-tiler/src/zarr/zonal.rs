//! Zarr zonal statistics, analytical coverage rasterization, and GPU-accelerated
//! weighted polygon statistics (`PreparedZarrZone`, `compute_zarr_mask_stats`).

use std::collections::BTreeMap;
use std::sync::atomic::Ordering;

use cogzilla_zarr::{
    ArrangedDims, ArrayMeta, SelectedVariable, TemporalCubeGpu, ZarrCaps, ZarrError, ZarrGeo,
    ZarrStore,
};
use cogzilla_zonal::{
    COV_EPS, HistDtype, PIXEL_SET_EPS, PixelAreaModel, PolygonMask, StatsOptions, ZonalGeomKind,
    compute_f32_band_stats, compute_weighted_band_stats_with_geom,
    compute_weighted_f64_band_stats_with_geom, densify_ring_lonlat_to_pixel_for_zarr,
    polygon_total_area_px, rasterize_exact_coverage, zarr_ring_lon_shifts,
};
use serde_json::{Value, json};

use crate::cog::EngineStats;
use crate::gpu::{GpuBackend, try_gpu_weighted_polygon_bands};
use crate::zarr::cache::ZarrCaches;
use crate::zarr::render::{ZarrBandSelection, configure_band_source, read_zarr_window};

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
        for poly in &mask.polygons {
            let shifts = zarr_ring_lon_shifts(poly.first().map(Vec::as_slice).unwrap_or(&[]), geo);
            for &shift in &shifts {
                let mut rings = Vec::with_capacity(poly.len());
                for ring in poly {
                    let densified =
                        densify_ring_lonlat_to_pixel_for_zarr(ring, geo, shift, ring.len());
                    for &(c, r) in &densified {
                        include_pt(c, r, false);
                    }
                    rings.push(densified);
                }
                px_polys.push(rings);
            }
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
            return Err(ZarrError::NotFound {
                key: "GeoJSON feature does not intersect Zarr dataset bounds".into(),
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
        let area_model = PixelAreaModel::build_zarr(geo, c0, r0, win_w, win_h);
        let total_poly_area_px =
            (geom_kind == ZonalGeomKind::Polygon).then(|| polygon_total_area_px(&px_polys));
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

/// Compute exact analytical coverage-weighted zonal statistics JSON `{ "b1": ... }` for a Zarr
/// selection over `mask`, dispatching through `cogzilla_tiler::gpu::try_gpu_weighted_polygon_bands`
/// when a hardware GPU backend is available.
#[allow(clippy::too_many_arguments)]
pub async fn compute_zarr_mask_stats<Z: ZarrStore>(
    gpu_backend: Option<&GpuBackend>,
    stats: Option<&EngineStats>,
    caches: &ZarrCaches,
    store: &Z,
    sel_var: &SelectedVariable<'_>,
    geo: &ZarrGeo,
    selection: &ZarrBandSelection,
    mask: &PolygonMask,
    area_weighted: bool,
    unscale: bool,
    nodata: Option<f32>,
    opts: &StatsOptions,
    empty_if_outside: bool,
    temporal_gpu: Option<&dyn TemporalCubeGpu>,
) -> Result<Value, ZarrError> {
    let var_name = sel_var.name.as_str();
    let var_meta = sel_var.meta;
    let null_stats = || {
        let mut empty = compute_f32_band_stats(&[], var_name, opts);
        if let Some(o) = empty.as_object_mut() {
            o.insert("area".into(), Value::Null);
        }
        json!({ "b1": empty })
    };
    let Some(zone) =
        PreparedZarrZone::prepare(var_meta, &sel_var.dims, geo, mask, empty_if_outside)?
    else {
        return Ok(null_stats());
    };

    let caps = ZarrCaps::from_env();
    let wb = read_zarr_window(
        store,
        caches,
        sel_var,
        selection,
        zone.c0 as u32,
        zone.r0 as u32,
        (zone.c0 + zone.win_w) as u32,
        (zone.r0 + zone.win_h) as u32,
        16,
        &caps,
        nodata,
        unscale,
        temporal_gpu,
    )
    .await?;

    let refs = wb.block_refs();
    let src = configure_band_source(&wb, &refs, var_meta.dtype, unscale, nodata, selection);

    let b1 = if var_meta.dtype.needs_f64() && !selection.is_temporal() {
        let mut pixels = Vec::with_capacity(zone.win_w * zone.win_h);
        for r in zone.r0..zone.r0 + zone.win_h {
            for c in zone.c0..zone.c0 + zone.win_w {
                pixels.push(src.sample_f64_checked(c as i32, r as i32));
            }
        }
        compute_weighted_f64_band_stats_with_geom(
            &pixels,
            &zone.cov,
            zone.win_w,
            zone.win_h,
            &zone.area_model,
            area_weighted,
            zone.geom_kind,
            None,
            zone.total_poly_area_px,
            var_name,
            opts,
        )
    } else {
        let mut pixels = Vec::with_capacity(zone.win_w * zone.win_h);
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
                return Ok(json!({ "b1": vals.remove(0) }));
            }
        }
        compute_weighted_band_stats_with_geom(
            &pixels,
            &zone.cov,
            zone.win_w,
            zone.win_h,
            &zone.area_model,
            area_weighted,
            zone.geom_kind,
            None,
            zone.total_poly_area_px,
            var_name,
            opts,
        )
    };
    Ok(json!({ "b1": b1 }))
}

/// Convenience wrapper for single-slice Zarr asset polygon statistics.
#[allow(clippy::too_many_arguments)]
pub async fn compute_zarr_mask_stats_for_asset<Z: ZarrStore>(
    gpu_backend: Option<&GpuBackend>,
    stats: Option<&EngineStats>,
    caches: &ZarrCaches,
    store: &Z,
    store_prefix: &str,
    var_name: &str,
    meta: &ArrayMeta,
    dims: &ArrangedDims,
    geo: &ZarrGeo,
    pinned: &[(usize, u64)],
    mask: &PolygonMask,
    area_weighted: bool,
    unscale: bool,
    nodata: Option<f32>,
    opts: &StatsOptions,
) -> Result<Value, ZarrError> {
    let sel_var = SelectedVariable {
        name: var_name.to_string(),
        store_prefix: store_prefix.to_string(),
        meta,
        dims: dims.clone(),
        valid_min: None,
        valid_max: None,
    };
    let selection = ZarrBandSelection::Single(pinned.to_vec());
    compute_zarr_mask_stats(
        gpu_backend,
        stats,
        caches,
        store,
        &sel_var,
        geo,
        &selection,
        mask,
        area_weighted,
        unscale,
        nodata,
        opts,
        false,
        gpu_backend.and_then(|g| g.temporal_cube_gpu()),
    )
    .await
}
