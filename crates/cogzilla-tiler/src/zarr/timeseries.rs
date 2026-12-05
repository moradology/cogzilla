//! Chunk-amortized spatiotemporal timeseries extraction (`timeseries_at_points` and
//! `timeseries_over_zones`) using `cogzilla_zarr::stream_timeseries_chunks` and
//! `cogzilla_zonal::StreamingZonalAcc` (#828, #855).

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use cogzilla_proj::{CrsModel, normalize_geographic_lon};
use cogzilla_zarr::{
    ArrangedDims, ArrayMeta, SelectedVariable, TemporalChunkPlan, TimeseriesTzSlab, ZarrCaps,
    ZarrError, ZarrGeo, ZarrStore, stream_timeseries_chunks,
};
use cogzilla_zonal::{PolygonMask, StatsOptions, StreamingZonalAcc, ZonalGeomKind};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::error::TilerError;
use crate::point_batch::{PointResample, ZarrPointProjection, morton2d};
use crate::zarr::cache::ZarrCaches;
use crate::zarr::render::{ResolvedTemporalAxis, effective_zarr_nodata};
use crate::zarr::store_adapter::zarr_err_to_tiler_err;
use crate::zarr::zonal::{PreparedZarrZone, ZoneChunkSlot};

/// Per-point extracted timeseries values aligned with `TimeseriesPointsOutput::times`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TimeseriesPointSeries {
    pub coordinates: [f64; 2],
    pub values: Vec<Option<f64>>,
}

/// Chunk-amortized point timeseries output.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TimeseriesPointsOutput {
    pub variable: String,
    pub time_dimension: String,
    pub times: Vec<Value>,
    pub series: Vec<TimeseriesPointSeries>,
}

/// Chunk-amortized zonal timeseries output (one per-time stats sequence per input zone).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TimeseriesZonesOutput {
    pub variable: String,
    pub time_dimension: String,
    pub times: Vec<Value>,
    pub zones: Vec<Vec<Value>>,
}

/// Build a [`TemporalChunkPlan`] from a resolved temporal axis.
pub fn build_timeseries_plan(
    meta: &ArrayMeta,
    dims: &ArrangedDims,
    resolved: &ResolvedTemporalAxis,
    nodata: Option<f64>,
    unscale: bool,
) -> Result<Arc<TemporalChunkPlan>, ZarrError> {
    let temporal_slices = cogzilla_zarr::normalize_temporal_slices(
        &resolved.raw_slices,
        cogzilla_zarr::TrendUnit::Step,
        None,
    )?;
    let eff_nodata = effective_zarr_nodata(meta.dtype, nodata);
    let plan = TemporalChunkPlan::new(
        meta,
        dims,
        resolved.time_axis,
        &resolved.pinned,
        &temporal_slices,
        eff_nodata,
        unscale,
    )?;
    Ok(Arc::new(plan))
}

/// Format a slice's time label from `time_labels` (falling back to numeric slice index).
#[inline]
pub fn slice_time_label(labels: &HashMap<usize, Value>, slice_idx: usize) -> Value {
    labels
        .get(&slice_idx)
        .cloned()
        .unwrap_or_else(|| json!(slice_idx))
}

/// Pre-planned spatial chunk slots for one zone geometry across all temporal slabs.
#[derive(Debug)]
pub struct PreparedFeatureSlots {
    pub geom_kind: ZonalGeomKind,
    /// Total union polygon area in native pixels (from [`PreparedZarrZone`]) for
    /// polygon-relative `valid_percent` and `masked_pixels`, matching single-slice stats.
    pub total_poly_area_px: Option<f64>,
    /// `(slab_slot_idx, ZoneChunkSlot)`
    pub slots: Vec<(usize, ZoneChunkSlot)>,
    pub is_empty: bool,
}

/// Parameters for [`prepare_mask_slots`].
#[derive(Debug)]
pub struct ZarrMaskSlotParams<'a> {
    pub meta: &'a ArrayMeta,
    pub dims: &'a ArrangedDims,
    pub geo: &'a ZarrGeo,
    pub mask: &'a PolygonMask,
    pub area_weighted: bool,
    pub empty_if_outside: bool,
    pub tile_w: usize,
    pub tile_h: usize,
}

/// Pre-rasterize a [`PolygonMask`] and merge its active `(tx, ty)` spatial chunks into
/// `active_map` / `active_chunks` so multiple zones share decoded chunks across the entire
/// temporal cube.
pub fn prepare_mask_slots(
    params: &ZarrMaskSlotParams<'_>,
    active_map: &mut BTreeMap<(u32, u32), usize>,
    active_chunks: &mut Vec<(u32, u32)>,
) -> Result<PreparedFeatureSlots, TilerError> {
    let mut lease = cogzilla_raster::WorkingMemoryLease::inert();
    let mut cumulative_retained = 0u64;
    prepare_mask_slots_into_lease(
        params,
        None,
        &mut lease,
        &mut cumulative_retained,
        active_map,
        active_chunks,
    )
}

/// Like [`prepare_mask_slots`], but grows a single request-level [`cogzilla_raster::WorkingMemoryLease`]
/// cumulatively across features (`cumulative_retained + next_feature_peak` during preparation,
/// then shrunk to the updated `cumulative_retained`) so earlier features never self-contend
/// later features into `Busy` (503) and oversized collections cleanly return `TooLarge` (413).
pub(crate) fn prepare_mask_slots_into_lease(
    params: &ZarrMaskSlotParams<'_>,
    working_mem: Option<&Arc<cogzilla_raster::WorkingMemoryBudget>>,
    req_lease: &mut cogzilla_raster::WorkingMemoryLease,
    cumulative_retained: &mut u64,
    active_map: &mut BTreeMap<(u32, u32), usize>,
    active_chunks: &mut Vec<(u32, u32)>,
) -> Result<PreparedFeatureSlots, TilerError> {
    let ZarrMaskSlotParams {
        meta,
        dims,
        geo,
        mask,
        area_weighted,
        empty_if_outside,
        tile_w,
        tile_h,
    } = *params;
    let base = *cumulative_retained;
    let Some(zone) = PreparedZarrZone::prepare_into_lease(
        meta,
        dims,
        geo,
        mask,
        empty_if_outside,
        working_mem,
        req_lease,
        base,
    )
    .map_err(zarr_err_to_tiler_err)?
    else {
        return Ok(PreparedFeatureSlots {
            geom_kind: cogzilla_zonal::geom_kind_for_mask(mask),
            total_poly_area_px: None,
            slots: Vec::new(),
            is_empty: true,
        });
    };
    let covered_pixels = zone
        .cov
        .iter()
        .filter(|&&c| c > cogzilla_zonal::COV_EPS)
        .count();
    let retained_pixels_bytes = cogzilla_raster::checked_working_bytes(&[
        covered_pixels,
        std::mem::size_of::<crate::zarr::zonal::ZoneChunkPixel>(),
    ])
    .ok_or_else(|| {
        if let Some(budget) = working_mem {
            TilerError::Work(budget.reject_too_large_at(
                cogzilla_raster::WorkingMemorySite::NativeZonal,
                u64::MAX,
            ))
        } else {
            TilerError::BadRequest("zone chunk pixel buffer size overflow".into())
        }
    })?;
    if let Some(budget) = working_mem {
        let peak_bytes = base
            .checked_add(zone.retained_bytes())
            .and_then(|b| b.checked_add(retained_pixels_bytes))
            .ok_or_else(|| {
                TilerError::Work(budget.reject_too_large_at(
                    cogzilla_raster::WorkingMemorySite::NativeZonal,
                    u64::MAX,
                ))
            })?;
        crate::work::resize_lease(budget, req_lease, cogzilla_raster::WorkingMemorySite::NativeZonal, peak_bytes)?;
    }
    let geom_kind = zone.geom_kind();
    let total_poly_area_px = zone.total_poly_area_px();
    let chunk_slots = zone.active_chunk_slots(tile_w, tile_h, area_weighted);
    drop(zone);
    let new_retained = base.saturating_add(retained_pixels_bytes);
    req_lease.shrink_to(new_retained);
    *cumulative_retained = new_retained;
    let mut mapped = Vec::with_capacity(chunk_slots.len());
    for cs in chunk_slots {
        let key = (cs.ty, cs.tx);
        let slab_slot = if let Some(&idx) = active_map.get(&key) {
            idx
        } else {
            let idx = active_chunks.len();
            active_chunks.push((cs.tx, cs.ty));
            active_map.insert(key, idx);
            idx
        };
        mapped.push((slab_slot, cs));
    }
    Ok(PreparedFeatureSlots {
        geom_kind,
        total_poly_area_px,
        slots: mapped,
        is_empty: false,
    })
}

/// Parameters for [`prepare_feature_slots`].
#[derive(Debug)]
pub struct ZarrFeatureSlotParams<'a> {
    pub meta: &'a ArrayMeta,
    pub sel_var: &'a SelectedVariable<'a>,
    pub geo: &'a ZarrGeo,
    pub geojson: &'a Value,
    pub coord_crs_model: Option<&'a CrsModel>,
    pub area_weighted: bool,
    pub empty_if_outside: bool,
    pub tile_w: usize,
    pub tile_h: usize,
}

/// GeoJSON convenience wrapper around [`prepare_mask_slots`].
pub fn prepare_feature_slots(
    params: &ZarrFeatureSlotParams<'_>,
    active_map: &mut BTreeMap<(u32, u32), usize>,
    active_chunks: &mut Vec<(u32, u32)>,
) -> Result<PreparedFeatureSlots, TilerError> {
    let ZarrFeatureSlotParams {
        meta,
        sel_var,
        geo,
        geojson,
        coord_crs_model,
        area_weighted,
        empty_if_outside,
        tile_w,
        tile_h,
    } = *params;
    let (mask, _bbox) = PolygonMask::from_geojson_in_crs(geojson, coord_crs_model)
        .map_err(|e| TilerError::BadRequest(e.to_string()))?;
    prepare_mask_slots(
        &ZarrMaskSlotParams {
            meta,
            dims: &sel_var.dims,
            geo,
            mask: &mask,
            area_weighted,
            empty_if_outside,
            tile_w,
            tile_h,
        },
        active_map,
        active_chunks,
    )
}

/// Evaluate exact zonal statistics for one temporal slice `lz` inside `slab`.
pub fn eval_zone_slice_stats(
    feat: &PreparedFeatureSlots,
    slab: &TimeseriesTzSlab,
    plan: &TemporalChunkPlan,
    lz: usize,
    var_name: &str,
    acc: &mut StreamingZonalAcc,
) -> Value {
    acc.reset();
    if feat.is_empty {
        return acc.finalize_json(feat.geom_kind, feat.total_poly_area_px, var_name);
    }
    for (slab_slot, slot) in &feat.slots {
        let Some(bytes) = slab.chunks[*slab_slot].as_deref() else {
            acc.push_masked(slot.all_count, slot.in_set_count);
            continue;
        };
        for px in &slot.pixels {
            let y = plan.decode_sample(bytes, lz, px.ly, px.lx);
            acc.push_with_length(y, px.cov, px.weight, px.area_m2, px.length_m, px.in_pixel_set);
        }
    }
    acc.finalize_json(feat.geom_kind, feat.total_poly_area_px, var_name)
}

/// Parameters for [`timeseries_at_points`].
pub struct ZarrPointsTimeseriesParams<'a> {
    pub store: Arc<dyn ZarrStore>,
    pub caches: &'a ZarrCaches,
    pub store_prefix: String,
    pub var_name: &'a str,
    pub meta: Arc<ArrayMeta>,
    pub dims: &'a ArrangedDims,
    pub geo: &'a ZarrGeo,
    pub resolved: &'a ResolvedTemporalAxis,
    pub points_lonlat: &'a [(f64, f64)],
    pub nodata: Option<f64>,
    pub unscale: bool,
}

impl std::fmt::Debug for ZarrPointsTimeseriesParams<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ZarrPointsTimeseriesParams")
            .field("store_prefix", &self.store_prefix)
            .field("var_name", &self.var_name)
            .finish_non_exhaustive()
    }
}

pub(crate) fn open_timeseries_slab_stream(
    store: Arc<dyn ZarrStore>,
    store_prefix: String,
    meta: Arc<ArrayMeta>,
    plan: Arc<TemporalChunkPlan>,
    active_chunks: Vec<(u32, u32)>,
) -> Result<cogzilla_zarr::reader::TimeseriesSlabStream, TilerError> {
    let caps = ZarrCaps::from_env();
    stream_timeseries_chunks(store, store_prefix, meta, plan, active_chunks, 16, &caps)
        .map_err(zarr_err_to_tiler_err)
}

pub(crate) async fn consume_timeseries_slabs(
    mut stream: cogzilla_zarr::reader::TimeseriesSlabStream,
    caches: &ZarrCaches,
    mut on_slab: impl FnMut(&TimeseriesTzSlab),
) -> Result<(), TilerError> {
    while let Some(slab_res) = stream.next().await {
        let slab = slab_res.map_err(zarr_err_to_tiler_err)?;
        caches.record_timeseries_slab_metrics(&slab);
        on_slab(&slab);
    }
    Ok(())
}

/// Extract chunk-amortized timeseries at one or more WGS84 `(lon, lat)` points.
pub async fn timeseries_at_points(
    params: ZarrPointsTimeseriesParams<'_>,
) -> Result<TimeseriesPointsOutput, TilerError> {
    let ZarrPointsTimeseriesParams {
        store,
        caches,
        store_prefix,
        var_name,
        meta,
        dims,
        geo,
        resolved,
        points_lonlat,
        nodata,
        unscale,
    } = params;
    let plan = build_timeseries_plan(&meta, dims, resolved, nodata, unscale)
        .map_err(zarr_err_to_tiler_err)?;
    let norm_pts: Vec<(f64, f64)> = points_lonlat
        .iter()
        .map(|&(lon, lat)| (normalize_geographic_lon(lon).unwrap_or(f64::NAN), lat))
        .collect();
    let mut prepared = PreparedPointTimeseries::prepare_batch(
        &meta,
        dims,
        geo,
        &norm_pts,
        PointResample::Nearest,
    )?;

    let n_slices = resolved.raw_slices.len();
    let mut times = Vec::with_capacity(n_slices);
    let mut series: Vec<TimeseriesPointSeries> = points_lonlat
        .iter()
        .map(|&(lon, lat)| TimeseriesPointSeries {
            coordinates: [lon, lat],
            values: Vec::with_capacity(n_slices),
        })
        .collect();

    if prepared.active_chunks.is_empty() {
        for &(slice_idx, _) in &resolved.raw_slices {
            times.push(slice_time_label(&resolved.time_labels, slice_idx));
            for s in &mut series {
                s.values.push(None);
            }
        }
    } else {
        let active_chunks = std::mem::take(&mut prepared.active_chunks);
        let stream = open_timeseries_slab_stream(
            store,
            store_prefix,
            meta,
            Arc::clone(&plan),
            active_chunks,
        )?;
        consume_timeseries_slabs(stream, caches, |slab| {
            for s in &slab.slices {
                times.push(slice_time_label(&resolved.time_labels, s.slice_idx));
                for (pt_idx, pc) in prepared.pixel_coords.iter().enumerate() {
                    let val = pc.and_then(|(col_f, row_f)| {
                        let v = prepared.eval_point(slab, &plan, s.lz, col_f, row_f);
                        v.is_finite().then_some(v)
                    });
                    series[pt_idx].values.push(val);
                }
            }
        })
        .await?;
    }

    Ok(TimeseriesPointsOutput {
        variable: var_name.to_string(),
        time_dimension: resolved.time_dim_name.clone(),
        times,
        series,
    })
}

/// Parameters for [`timeseries_over_zones`].
pub struct ZarrZonesTimeseriesParams<'a> {
    pub store: Arc<dyn ZarrStore>,
    pub caches: &'a ZarrCaches,
    pub store_prefix: String,
    pub var_name: &'a str,
    pub meta: Arc<ArrayMeta>,
    pub dims: &'a ArrangedDims,
    pub geo: &'a ZarrGeo,
    pub resolved: &'a ResolvedTemporalAxis,
    pub zones: &'a [PolygonMask],
    pub area_weighted: bool,
    pub nodata: Option<f64>,
    pub unscale: bool,
    pub stats_opts: &'a StatsOptions,
}

impl std::fmt::Debug for ZarrZonesTimeseriesParams<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ZarrZonesTimeseriesParams")
            .field("store_prefix", &self.store_prefix)
            .field("var_name", &self.var_name)
            .finish_non_exhaustive()
    }
}

/// Extract chunk-amortized zonal statistics timeseries over one or more [`PolygonMask`] zones.
pub async fn timeseries_over_zones(
    params: ZarrZonesTimeseriesParams<'_>,
) -> Result<TimeseriesZonesOutput, TilerError> {
    let ZarrZonesTimeseriesParams {
        store,
        caches,
        store_prefix,
        var_name,
        meta,
        dims,
        geo,
        resolved,
        zones,
        area_weighted,
        nodata,
        unscale,
        stats_opts,
    } = params;
    let plan = build_timeseries_plan(&meta, dims, resolved, nodata, unscale)
        .map_err(zarr_err_to_tiler_err)?;
    let mut prepared = PreparedZonesTimeseries::prepare_masks(
        &meta,
        dims,
        geo,
        &plan,
        zones,
        area_weighted,
        Some(&caches.working_mem),
    )?;

    let n_slices = resolved.raw_slices.len();
    let mut times = Vec::with_capacity(n_slices);
    let mut out_zones: Vec<Vec<Value>> = vec![Vec::with_capacity(n_slices); zones.len()];
    let mut acc = StreamingZonalAcc::new();
    let _ = stats_opts;

    if prepared.active_chunks.is_empty() {
        for &(slice_idx, _) in &resolved.raw_slices {
            times.push(slice_time_label(&resolved.time_labels, slice_idx));
            for (zi, feat) in prepared.features_slots.iter().enumerate() {
                acc.reset();
                out_zones[zi].push(acc.finalize_json(
                    feat.geom_kind,
                    feat.total_poly_area_px,
                    var_name,
                ));
            }
        }
    } else {
        let active_chunks = std::mem::take(&mut prepared.active_chunks);
        let stream = open_timeseries_slab_stream(
            store,
            store_prefix,
            meta,
            Arc::clone(&plan),
            active_chunks,
        )?;
        consume_timeseries_slabs(stream, caches, |slab| {
            for s in &slab.slices {
                times.push(slice_time_label(&resolved.time_labels, s.slice_idx));
                for (zi, feat) in prepared.features_slots.iter().enumerate() {
                    out_zones[zi].push(eval_zone_slice_stats(
                        feat, slab, &plan, s.lz, var_name, &mut acc,
                    ));
                }
            }
        })
        .await?;
    }

    Ok(TimeseriesZonesOutput {
        variable: var_name.to_string(),
        time_dimension: resolved.time_dim_name.clone(),
        times,
        zones: out_zones,
    })
}

/// Format a finite `f64` as JSON number or `null` when non-finite.
#[inline]
pub fn f64_to_json(v: f64) -> Value {
    if v.is_finite() {
        json!(v)
    } else {
        Value::Null
    }
}

/// Return `true` when `val` is a GeoJSON Point/MultiPoint (or Feature/FeatureCollection of
/// points) or a bare `{ "coordinates": [...] }` payload.
pub fn is_points_geojson(val: &Value) -> bool {
    if val.get("coordinates").is_some() && val.get("type").is_none() {
        return true;
    }
    match val.get("type").and_then(Value::as_str) {
        Some("Point" | "MultiPoint") => true,
        Some("Feature") => matches!(
            val.get("geometry")
                .and_then(|g| g.get("type"))
                .and_then(Value::as_str),
            Some("Point" | "MultiPoint")
        ),
        Some("FeatureCollection") => val
            .get("features")
            .and_then(Value::as_array)
            .is_some_and(|feats| {
                !feats.is_empty()
                    && feats.iter().all(|f| {
                        let g = f.get("geometry").unwrap_or(f);
                        matches!(
                            g.get("type").and_then(Value::as_str),
                            Some("Point" | "MultiPoint")
                        )
                    })
            }),
        _ => false,
    }
}

/// Pre-planned spatial chunk layout and stencil projection for streaming single-point or
/// multi-point Zarr timeseries extraction (supports `PointResample` nearest/bilinear/cubic).
#[derive(Debug)]
pub struct PreparedPointTimeseries {
    pub proj: ZarrPointProjection,
    pub mode: PointResample,
    pub pixel_coords: Vec<Option<(f64, f64)>>,
    pub active_chunks: Vec<(u32, u32)>,
    pub chunk_to_slot: HashMap<(u32, u32), usize>,
}

impl PreparedPointTimeseries {
    fn from_proj(
        proj: ZarrPointProjection,
        mode: PointResample,
        pixel_coords: Vec<Option<(f64, f64)>>,
        touched_chunks: HashSet<(u32, u32)>,
    ) -> Self {
        let mut active_chunks: Vec<(u32, u32)> = touched_chunks.into_iter().collect();
        active_chunks.sort_unstable_by_key(|&(tx, ty)| (morton2d(tx, ty), ty, tx));
        let chunk_to_slot: HashMap<(u32, u32), usize> = active_chunks
            .iter()
            .enumerate()
            .map(|(i, &coord)| (coord, i))
            .collect();
        Self {
            proj,
            mode,
            pixel_coords,
            active_chunks,
            chunk_to_slot,
        }
    }

    /// Plan a single `(px, py)` point in `coord_crs` (or WGS84 if `None`), returning `NotFound`
    /// when outside the dataset bounds.
    pub fn prepare_single(
        meta: &ArrayMeta,
        dims: &ArrangedDims,
        geo: &ZarrGeo,
        px: f64,
        py: f64,
        coord_crs: Option<u16>,
        mode: PointResample,
    ) -> Result<Self, TilerError> {
        let (lon, lat) = if let Some(epsg) = coord_crs {
            let src_crs = CrsModel::from_epsg(epsg).map_err(|e| {
                TilerError::BadRequest(format!("unsupported coord_crs EPSG:{epsg}: {e}"))
            })?;
            src_crs.to_lonlat_deg(px, py)
        } else {
            (px, py)
        };
        let norm_lon = normalize_geographic_lon(lon)
            .ok_or_else(|| TilerError::NotFound(format!("longitude {px} out of range")))?;

        let proj = ZarrPointProjection::new(meta, dims.x_axis, dims.y_axis, geo)
            .map_err(zarr_err_to_tiler_err)?;
        let Some((col_f, row_f)) = proj.project_lonlat(norm_lon, lat) else {
            return Err(TilerError::NotFound(format!(
                "point ({px}, {py}) outside Zarr dataset bounds"
            )));
        };
        let mut touched_chunks = HashSet::new();
        if !proj.collect_stencil(col_f, row_f, mode, &mut touched_chunks) {
            return Err(TilerError::NotFound(format!(
                "point ({px}, {py}) outside Zarr dataset bounds"
            )));
        }
        Ok(Self::from_proj(
            proj,
            mode,
            vec![Some((col_f, row_f))],
            touched_chunks,
        ))
    }

    /// Plan a batch of normalized WGS84 `(lon, lat)` points; out-of-bounds points yield `None`.
    pub fn prepare_batch(
        meta: &ArrayMeta,
        dims: &ArrangedDims,
        geo: &ZarrGeo,
        lonlat_pts: &[(f64, f64)],
        mode: PointResample,
    ) -> Result<Self, TilerError> {
        let proj = ZarrPointProjection::new(meta, dims.x_axis, dims.y_axis, geo)
            .map_err(zarr_err_to_tiler_err)?;
        let mut pixel_coords: Vec<Option<(f64, f64)>> = Vec::with_capacity(lonlat_pts.len());
        let mut touched_chunks: HashSet<(u32, u32)> = HashSet::new();
        for &(norm_lon, lat) in lonlat_pts {
            if let Some((col_f, row_f)) = proj.project_lonlat(norm_lon, lat)
                && proj.collect_stencil(col_f, row_f, mode, &mut touched_chunks)
            {
                pixel_coords.push(Some((col_f, row_f)));
            } else {
                pixel_coords.push(None);
            }
        }
        Ok(Self::from_proj(proj, mode, pixel_coords, touched_chunks))
    }

    /// Evaluate the stencil for point `idx` at local slice `lz` inside `slab`.
    pub fn eval_point(
        &self,
        slab: &TimeseriesTzSlab,
        plan: &TemporalChunkPlan,
        lz: usize,
        col_f: f64,
        row_f: f64,
    ) -> f64 {
        let tw = self.proj.tile_w as i64;
        let th = self.proj.tile_h as i64;
        self.proj.eval_stencil_f64(col_f, row_f, self.mode, |gx, gy| {
            let tx = (gx / tw) as u32;
            let ty = (gy / th) as u32;
            let Some(&slot) = self.chunk_to_slot.get(&(tx, ty)) else {
                return f64::NAN;
            };
            let Some(bytes) = slab.chunks[slot].as_deref() else {
                return f64::NAN;
            };
            plan.decode_sample(bytes, lz, (gy % th) as usize, (gx % tw) as usize)
        })
    }

    /// Evaluate the single planned point as a JSON value (`number` or `null`).
    pub fn eval_single_json(
        &self,
        slab: &TimeseriesTzSlab,
        plan: &TemporalChunkPlan,
        lz: usize,
    ) -> Value {
        let v = match self.pixel_coords.first().copied().flatten() {
            Some((col_f, row_f)) => self.eval_point(slab, plan, lz, col_f, row_f),
            None => f64::NAN,
        };
        f64_to_json(v)
    }

    /// Evaluate all planned points at slice `lz` as JSON values.
    pub fn eval_batch_json(
        &self,
        slab: &TimeseriesTzSlab,
        plan: &TemporalChunkPlan,
        lz: usize,
    ) -> Vec<Value> {
        let mut row_vals = Vec::with_capacity(self.pixel_coords.len());
        for pc in &self.pixel_coords {
            let v = match *pc {
                Some((col_f, row_f)) => self.eval_point(slab, plan, lz, col_f, row_f),
                None => f64::NAN,
            };
            row_vals.push(f64_to_json(v));
        }
        row_vals
    }
}

/// Pre-planned spatial chunk layout for streaming GeoJSON Feature / FeatureCollection zonal
/// timeseries extraction.
#[derive(Debug)]
pub struct PreparedZonesTimeseries {
    pub is_fc: bool,
    pub features_slots: Vec<PreparedFeatureSlots>,
    pub fc_meta: Vec<(Option<Value>, Value)>,
    pub active_chunks: Vec<(u32, u32)>,
    /// Single request-level working-memory lease covering all retained `ZoneChunkPixel` buffers
    /// across `features_slots`.
    pub(crate) _work_lease: cogzilla_raster::WorkingMemoryLease,
}

impl PreparedZonesTimeseries {
    #[allow(clippy::too_many_arguments)]
    fn prepare_from_masks<'a, I>(
        meta: &ArrayMeta,
        dims: &ArrangedDims,
        geo: &ZarrGeo,
        plan: &TemporalChunkPlan,
        masks: I,
        area_weighted: bool,
        empty_if_outside: bool,
        working_mem: Option<&Arc<cogzilla_raster::WorkingMemoryBudget>>,
        is_fc: bool,
    ) -> Result<Self, TilerError>
    where
        I: IntoIterator<Item = Result<(Cow<'a, PolygonMask>, Option<&'a Value>), TilerError>>,
    {
        let tile_w = (plan.effective_chunk_shape[dims.x_axis] as usize).max(1);
        let tile_h = (plan.effective_chunk_shape[dims.y_axis] as usize).max(1);
        let mut active_map: BTreeMap<(u32, u32), usize> = BTreeMap::new();
        let mut active_chunks: Vec<(u32, u32)> = Vec::new();
        let iter = masks.into_iter();
        let cap = iter.size_hint().0;
        let mut features_slots: Vec<PreparedFeatureSlots> = Vec::with_capacity(cap);
        let mut fc_meta: Vec<(Option<Value>, Value)> =
            Vec::with_capacity(if is_fc { cap } else { 0 });
        let mut req_lease = cogzilla_raster::WorkingMemoryLease::inert();
        let mut cumulative_retained = 0u64;
        for item_res in iter {
            let (mask, feat_opt) = item_res?;
            features_slots.push(prepare_mask_slots_into_lease(
                &ZarrMaskSlotParams {
                    meta,
                    dims,
                    geo,
                    mask: mask.as_ref(),
                    area_weighted,
                    empty_if_outside,
                    tile_w,
                    tile_h,
                },
                working_mem,
                &mut req_lease,
                &mut cumulative_retained,
                &mut active_map,
                &mut active_chunks,
            )?);
            if let Some(feat) = feat_opt {
                fc_meta.push((
                    feat.get("id").cloned(),
                    feat.get("properties").cloned().unwrap_or_else(|| json!({})),
                ));
            }
        }
        Ok(Self {
            is_fc,
            features_slots,
            fc_meta,
            active_chunks,
            _work_lease: req_lease,
        })
    }

    /// Plan a slice of pre-built [`PolygonMask`] zones under a single working-memory lease.
    pub fn prepare_masks(
        meta: &ArrayMeta,
        dims: &ArrangedDims,
        geo: &ZarrGeo,
        plan: &TemporalChunkPlan,
        zones: &[PolygonMask],
        area_weighted: bool,
        working_mem: Option<&Arc<cogzilla_raster::WorkingMemoryBudget>>,
    ) -> Result<Self, TilerError> {
        Self::prepare_from_masks(
            meta,
            dims,
            geo,
            plan,
            zones.iter().map(|m| Ok((Cow::Borrowed(m), None))),
            area_weighted,
            true,
            working_mem,
            false,
        )
    }

    pub fn prepare(
        sel_var: &SelectedVariable<'_>,
        geo: &ZarrGeo,
        plan: &TemporalChunkPlan,
        geojson: &Value,
        coord_crs_model: Option<&CrsModel>,
        area_weighted: bool,
        working_mem: Option<&Arc<cogzilla_raster::WorkingMemoryBudget>>,
    ) -> Result<Self, TilerError> {
        let is_fc = geojson.get("type").and_then(Value::as_str) == Some("FeatureCollection");
        let feats: &[Value] = if is_fc {
            geojson
                .get("features")
                .and_then(Value::as_array)
                .map(Vec::as_slice)
                .ok_or_else(|| {
                    TilerError::BadRequest("GeoJSON FeatureCollection missing 'features'".into())
                })?
        } else {
            std::slice::from_ref(geojson)
        };
        Self::prepare_from_masks(
            sel_var.meta,
            &sel_var.dims,
            geo,
            plan,
            feats.iter().map(|feat| {
                PolygonMask::from_geojson_in_crs(feat, coord_crs_model)
                    .map(|(mask, _bbox)| (Cow::Owned(mask), is_fc.then_some(feat)))
                    .map_err(|e| TilerError::BadRequest(e.to_string()))
            }),
            area_weighted,
            is_fc,
            working_mem,
            is_fc,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_zarr::{
        MemoryStore, TemporalSlabSlice, ZarrHierarchy, resolve_geo, select_variable,
    };

    /// Build a 3D `(time=3, y=4, x=4)` Zarr v3 store with chunk shape `(2, 2, 2)`,
    /// covering WGS84 lon `[0.0, 4.0]` (x centers 0.5..3.5) and lat `[0.0, 4.0]` (y centers 3.5..0.5).
    /// Pixel `(t, row, col)` has value `(t + 1) * 100 + row * 10 + col` as `f32`, except
    /// `(t=1, row=0, col=0)` which is `-9999.0` (the `_FillValue` nodata).
    fn build_3d_zarr_v3_store() -> MemoryStore {
        let mut store = MemoryStore::new();
        store.insert(
            "zarr.json",
            br#"{"zarr_format":3,"node_type":"group","attributes":{}}"#.to_vec(),
        );
        let var_json = br#"{
            "zarr_format": 3,
            "node_type": "array",
            "shape": [3, 4, 4],
            "data_type": "float32",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2, 2]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": -9999.0,
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "dimension_names": ["time", "y", "x"],
            "attributes": {"_FillValue": -9999.0}
        }"#;
        store.insert("temp/zarr.json", var_json.to_vec());

        // Write all 2 * 2 * 2 = 8 chunks (tz in 0..2, ty in 0..2, tx in 0..2).
        for tz in 0usize..2 {
            for ty in 0usize..2 {
                for tx in 0usize..2 {
                    let mut buf = Vec::with_capacity(2 * 2 * 2 * 4);
                    for lt in 0usize..2 {
                        let t = tz * 2 + lt;
                        for ly in 0usize..2 {
                            let row = ty * 2 + ly;
                            for lx in 0usize..2 {
                                let col = tx * 2 + lx;
                                let v: f32 = if t >= 3 || (t == 1 && row == 0 && col == 0) {
                                    -9999.0
                                } else {
                                    ((t + 1) * 100 + row * 10 + col) as f32
                                };
                                buf.extend_from_slice(&v.to_le_bytes());
                            }
                        }
                    }
                    store.insert(format!("temp/c/{tz}/{ty}/{tx}"), buf);
                }
            }
        }

        let time_json = br#"{
            "zarr_format": 3,
            "node_type": "array",
            "shape": [3],
            "data_type": "float64",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [3]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": "NaN",
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "dimension_names": ["time"],
            "attributes": {}
        }"#;
        store.insert("time/zarr.json", time_json.to_vec());
        store.insert(
            "time/c/0",
            [0.0f64, 1.0, 2.0]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        );

        let y_json = br#"{
            "zarr_format": 3,
            "node_type": "array",
            "shape": [4],
            "data_type": "float64",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": "NaN",
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "dimension_names": ["y"],
            "attributes": {"standard_name": "latitude", "units": "degrees_north"}
        }"#;
        store.insert("y/zarr.json", y_json.to_vec());
        store.insert(
            "y/c/0",
            [3.5f64, 2.5, 1.5, 0.5]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        );

        let x_json = br#"{
            "zarr_format": 3,
            "node_type": "array",
            "shape": [4],
            "data_type": "float64",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": "NaN",
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "dimension_names": ["x"],
            "attributes": {"standard_name": "longitude", "units": "degrees_east"}
        }"#;
        store.insert("x/zarr.json", x_json.to_vec());
        store.insert(
            "x/c/0",
            [0.5f64, 1.5, 2.5, 3.5]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        );

        store
    }

    fn make_resolved_temporal_axis() -> ResolvedTemporalAxis {
        let mut time_labels = HashMap::new();
        time_labels.insert(0, json!("2024-01-01T00:00:00Z"));
        time_labels.insert(1, json!("2024-01-02T00:00:00Z"));
        // Intentionally omit index 2 to exercise numeric slice_idx fallback.
        ResolvedTemporalAxis {
            time_axis: 0,
            time_dim_name: "time".to_string(),
            pinned: Vec::new(),
            raw_slices: vec![(0, 0.0), (1, 1.0), (2, 2.0)],
            time_labels,
            cf_time: None,
        }
    }

    fn poly_geojson(minx: f64, miny: f64, maxx: f64, maxy: f64) -> Value {
        json!({
            "type": "Polygon",
            "coordinates": [[
                [minx, miny],
                [maxx, miny],
                [maxx, maxy],
                [minx, maxy],
                [minx, miny]
            ]]
        })
    }

    #[test]
    fn slice_time_label_and_f64_to_json_handle_present_missing_and_non_finite() {
        let mut labels = HashMap::new();
        labels.insert(0, json!("2024-01-01"));
        labels.insert(3, json!(1704067200));
        assert_eq!(slice_time_label(&labels, 0), json!("2024-01-01"));
        assert_eq!(slice_time_label(&labels, 3), json!(1704067200));
        assert_eq!(slice_time_label(&labels, 7), json!(7));

        assert_eq!(f64_to_json(0.0), json!(0.0));
        assert_eq!(f64_to_json(-42.5), json!(-42.5));
        assert_eq!(f64_to_json(f64::NAN), Value::Null);
        assert_eq!(f64_to_json(f64::INFINITY), Value::Null);
        assert_eq!(f64_to_json(f64::NEG_INFINITY), Value::Null);
    }

    #[test]
    fn is_points_geojson_classifies_all_geojson_variants() {
        // Bare coordinates object without "type"
        assert!(is_points_geojson(&json!({"coordinates": [1.0, 2.0]})));
        // Point & MultiPoint
        assert!(is_points_geojson(
            &json!({"type": "Point", "coordinates": [1.0, 2.0]})
        ));
        assert!(is_points_geojson(
            &json!({"type": "MultiPoint", "coordinates": [[1.0, 2.0], [3.0, 4.0]]})
        ));
        // Feature wrapping Point / MultiPoint vs Polygon / missing geometry
        assert!(is_points_geojson(&json!({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [0.0, 0.0]}
        })));
        assert!(is_points_geojson(&json!({
            "type": "Feature",
            "geometry": {"type": "MultiPoint", "coordinates": [[0.0, 0.0]]}
        })));
        assert!(!is_points_geojson(&json!({
            "type": "Feature",
            "geometry": poly_geojson(0.0, 0.0, 1.0, 1.0)
        })));
        assert!(!is_points_geojson(&json!({"type": "Feature"})));

        // FeatureCollection: all points (Feature-wrapped and bare) -> true
        assert!(is_points_geojson(&json!({
            "type": "FeatureCollection",
            "features": [
                {"type": "Feature", "geometry": {"type": "Point", "coordinates": [0.0, 0.0]}},
                {"type": "MultiPoint", "coordinates": [[1.0, 1.0]]}
            ]
        })));
        // FeatureCollection: empty or mixed with Polygon -> false
        assert!(!is_points_geojson(&json!({
            "type": "FeatureCollection",
            "features": []
        })));
        assert!(!is_points_geojson(&json!({
            "type": "FeatureCollection",
            "features": [
                {"type": "Feature", "geometry": {"type": "Point", "coordinates": [0.0, 0.0]}},
                {"type": "Feature", "geometry": poly_geojson(0.0, 0.0, 1.0, 1.0)}
            ]
        })));

        // Non-point geometries and arbitrary values
        assert!(!is_points_geojson(&poly_geojson(0.0, 0.0, 1.0, 1.0)));
        assert!(!is_points_geojson(
            &json!({"type": "LineString", "coordinates": [[0.0, 0.0], [1.0, 1.0]]})
        ));
        assert!(!is_points_geojson(&json!({})));
        assert!(!is_points_geojson(&Value::Null));
    }

    #[tokio::test]
    async fn build_timeseries_plan_succeeds_and_rejects_empty_slices() {
        let store = build_3d_zarr_v3_store();
        let hier = ZarrHierarchy::open(&store).await.unwrap();
        let sel_var = select_variable(&hier, None, Some("temp")).unwrap();
        let resolved = make_resolved_temporal_axis();

        let plan = build_timeseries_plan(
            sel_var.meta,
            &sel_var.dims,
            &resolved,
            Some(-9999.0),
            false,
        )
        .expect("valid plan");
        assert_eq!(plan.time_axis, 0);
        assert_eq!(plan.effective_chunk_shape, vec![2, 2, 2]);
        assert_eq!(plan.nodata, Some(-9999.0));

        // Empty raw_slices must fail normalization
        let mut empty_resolved = resolved.clone();
        empty_resolved.raw_slices.clear();
        assert!(
            build_timeseries_plan(sel_var.meta, &sel_var.dims, &empty_resolved, None, false)
                .is_err()
        );
    }

    #[tokio::test]
    async fn prepare_slots_and_eval_zone_slice_stats_dedup_chunks_and_handle_empty_or_missing() {
        let store = build_3d_zarr_v3_store();
        let hier = ZarrHierarchy::open(&store).await.unwrap();
        let group = hier.group(None).unwrap();
        let sel_var = select_variable(&hier, None, Some("temp")).unwrap();
        let geo = resolve_geo(&store, &group, sel_var.meta).await.unwrap();
        let resolved = make_resolved_temporal_axis();
        let plan = build_timeseries_plan(
            sel_var.meta,
            &sel_var.dims,
            &resolved,
            Some(-9999.0),
            false,
        )
        .unwrap();

        let mut active_map = BTreeMap::new();
        let mut active_chunks = Vec::new();

        // Two polygons both inside chunk (0, 0) covering [0..2, 2..4]
        let f1 = prepare_feature_slots(
            &ZarrFeatureSlotParams {
                meta: sel_var.meta,
                sel_var: &sel_var,
                geo: &geo,
                geojson: &poly_geojson(0.0, 2.0, 2.0, 4.0),
                coord_crs_model: None,
                area_weighted: false,
                empty_if_outside: false,
                tile_w: 2,
                tile_h: 2,
            },
            &mut active_map,
            &mut active_chunks,
        )
        .unwrap();
        assert!(!f1.is_empty);
        assert_eq!(active_chunks, vec![(0, 0)]);

        let f2 = prepare_feature_slots(
            &ZarrFeatureSlotParams {
                meta: sel_var.meta,
                sel_var: &sel_var,
                geo: &geo,
                geojson: &poly_geojson(0.0, 3.0, 1.0, 4.0),
                coord_crs_model: None,
                area_weighted: false,
                empty_if_outside: false,
                tile_w: 2,
                tile_h: 2,
            },
            &mut active_map,
            &mut active_chunks,
        )
        .unwrap();
        assert!(!f2.is_empty);
        // Chunk (0, 0) was reused without duplicating!
        assert_eq!(active_chunks, vec![(0, 0)]);
        assert_eq!(f2.slots[0].0, 0);

        // Outside polygon with empty_if_outside = true -> is_empty: true
        let outside_ok = prepare_feature_slots(
            &ZarrFeatureSlotParams {
                meta: sel_var.meta,
                sel_var: &sel_var,
                geo: &geo,
                geojson: &poly_geojson(50.0, 50.0, 51.0, 51.0),
                coord_crs_model: None,
                area_weighted: false,
                empty_if_outside: true,
                tile_w: 2,
                tile_h: 2,
            },
            &mut active_map,
            &mut active_chunks,
        )
        .unwrap();
        assert!(outside_ok.is_empty);
        assert!(outside_ok.slots.is_empty());

        // Outside polygon with empty_if_outside = false -> NotFound
        let outside_err = prepare_feature_slots(
            &ZarrFeatureSlotParams {
                meta: sel_var.meta,
                sel_var: &sel_var,
                geo: &geo,
                geojson: &poly_geojson(50.0, 50.0, 51.0, 51.0),
                coord_crs_model: None,
                area_weighted: false,
                empty_if_outside: false,
                tile_w: 2,
                tile_h: 2,
            },
            &mut active_map,
            &mut active_chunks,
        );
        assert!(matches!(outside_err, Err(TilerError::NotFound(_))));

        // Invalid GeoJSON -> BadRequest
        let bad_gj = prepare_feature_slots(
            &ZarrFeatureSlotParams {
                meta: sel_var.meta,
                sel_var: &sel_var,
                geo: &geo,
                geojson: &json!({"type": "NotAGeometry"}),
                coord_crs_model: None,
                area_weighted: false,
                empty_if_outside: true,
                tile_w: 2,
                tile_h: 2,
            },
            &mut active_map,
            &mut active_chunks,
        );
        assert!(matches!(bad_gj, Err(TilerError::BadRequest(_))));

        // Evaluate stats against a synthetic slab with missing chunk (None) vs populated chunk
        let mut acc = StreamingZonalAcc::new();
        let empty_slab = TimeseriesTzSlab {
            tz_pos: 0,
            tz: 0,
            slices: vec![TemporalSlabSlice {
                slice_idx: 0,
                lz: 0,
                t_val: 0.0,
                is_last: true,
            }],
            chunks: vec![None],
        };
        let empty_feat_stats = eval_zone_slice_stats(&outside_ok, &empty_slab, &plan, 0, "temp", &mut acc);
        assert_eq!(empty_feat_stats["count"].as_u64(), Some(0));

        let missing_chunk_stats = eval_zone_slice_stats(&f1, &empty_slab, &plan, 0, "temp", &mut acc);
        assert_eq!(missing_chunk_stats["count"].as_u64(), Some(0));

        // Populate chunk (0, 0) at tz=0 with [100, 101, 110, 111] at lz=0
        let chunk_bytes = store.get("temp/c/0/0/0").await.unwrap().unwrap().to_vec();
        let pop_slab = TimeseriesTzSlab {
            tz_pos: 0,
            tz: 0,
            slices: vec![TemporalSlabSlice {
                slice_idx: 0,
                lz: 0,
                t_val: 0.0,
                is_last: true,
            }],
            chunks: vec![Some(chunk_bytes)],
        };
        let pop_stats = eval_zone_slice_stats(&f1, &pop_slab, &plan, 0, "temp", &mut acc);
        assert_eq!(pop_stats["count"].as_f64(), Some(4.0));
        assert_eq!(pop_stats["min"].as_f64(), Some(100.0));
        assert_eq!(pop_stats["max"].as_f64(), Some(111.0));
        assert_eq!(pop_stats["sum"].as_f64(), Some(422.0));
    }

    #[tokio::test]
    async fn prepared_point_timeseries_handles_single_batch_crs_errors_and_eval() {
        let store = build_3d_zarr_v3_store();
        let hier = ZarrHierarchy::open(&store).await.unwrap();
        let group = hier.group(None).unwrap();
        let sel_var = select_variable(&hier, None, Some("temp")).unwrap();
        let geo = resolve_geo(&store, &group, sel_var.meta).await.unwrap();
        let resolved = make_resolved_temporal_axis();
        let plan = build_timeseries_plan(
            sel_var.meta,
            &sel_var.dims,
            &resolved,
            Some(-9999.0),
            false,
        )
        .unwrap();

        // Single point at pixel center (col=0, row=0) -> lon=0.5, lat=3.5
        let single = PreparedPointTimeseries::prepare_single(
            sel_var.meta,
            &sel_var.dims,
            &geo,
            0.5,
            3.5,
            None,
            PointResample::Nearest,
        )
        .unwrap();
        assert_eq!(single.active_chunks, vec![(0, 0)]);
        assert_eq!(single.chunk_to_slot.get(&(0, 0)), Some(&0));

        // Single point via EPSG:3857 reprojection
        let (mx, my) = CrsModel::Epsg3857.from_lonlat_deg(0.5, 3.5);
        let single_3857 = PreparedPointTimeseries::prepare_single(
            sel_var.meta,
            &sel_var.dims,
            &geo,
            mx,
            my,
            Some(3857),
            PointResample::Nearest,
        )
        .unwrap();
        assert_eq!(single_3857.active_chunks, vec![(0, 0)]);

        // Invalid EPSG -> BadRequest
        assert!(matches!(
            PreparedPointTimeseries::prepare_single(
                sel_var.meta,
                &sel_var.dims,
                &geo,
                0.5,
                3.5,
                Some(65534),
                PointResample::Nearest,
            ),
            Err(TilerError::BadRequest(_))
        ));

        // Out-of-bounds point & non-finite longitude -> NotFound
        assert!(matches!(
            PreparedPointTimeseries::prepare_single(
                sel_var.meta,
                &sel_var.dims,
                &geo,
                50.0,
                50.0,
                None,
                PointResample::Nearest,
            ),
            Err(TilerError::NotFound(_))
        ));
        assert!(matches!(
            PreparedPointTimeseries::prepare_single(
                sel_var.meta,
                &sel_var.dims,
                &geo,
                f64::NAN,
                3.5,
                None,
                PointResample::Nearest,
            ),
            Err(TilerError::NotFound(_))
        ));

        // Batch with in-bounds + out-of-bounds + bilinear midpoint
        let batch = PreparedPointTimeseries::prepare_batch(
            sel_var.meta,
            &sel_var.dims,
            &geo,
            &[(0.5, 3.5), (1.0, 3.0), (99.0, 99.0)],
            PointResample::Bilinear,
        )
        .unwrap();
        assert!(batch.pixel_coords[0].is_some());
        assert!(batch.pixel_coords[1].is_some());
        assert!(batch.pixel_coords[2].is_none());

        let chunk_00 = store.get("temp/c/0/0/0").await.unwrap().unwrap().to_vec();
        let slab = TimeseriesTzSlab {
            tz_pos: 0,
            tz: 0,
            slices: vec![TemporalSlabSlice {
                slice_idx: 0,
                lz: 0,
                t_val: 0.0,
                is_last: false,
            }],
            chunks: vec![Some(chunk_00)],
        };
        assert_eq!(single.eval_single_json(&slab, &plan, 0), json!(100.0));
        // At lz=1, pixel (0,0) is nodata (-9999.0) -> null
        assert_eq!(single.eval_single_json(&slab, &plan, 1), Value::Null);

        let batch_vals = batch.eval_batch_json(&slab, &plan, 0);
        assert_eq!(batch_vals.len(), 3);
        assert_eq!(batch_vals[0], json!(100.0));
        // Midpoint of (100, 101, 110, 111) = 105.5
        assert!((batch_vals[1].as_f64().unwrap() - 105.5).abs() < 1e-6);
        assert_eq!(batch_vals[2], Value::Null);

        // Missing chunk yields null
        let missing_slab = TimeseriesTzSlab {
            tz_pos: 0,
            tz: 0,
            slices: Vec::new(),
            chunks: vec![None],
        };
        assert_eq!(single.eval_single_json(&missing_slab, &plan, 0), Value::Null);
    }

    #[tokio::test]
    async fn prepared_zones_timeseries_handles_single_feature_and_feature_collection() {
        let store = build_3d_zarr_v3_store();
        let hier = ZarrHierarchy::open(&store).await.unwrap();
        let group = hier.group(None).unwrap();
        let sel_var = select_variable(&hier, None, Some("temp")).unwrap();
        let geo = resolve_geo(&store, &group, sel_var.meta).await.unwrap();
        let resolved = make_resolved_temporal_axis();
        let plan = build_timeseries_plan(
            sel_var.meta,
            &sel_var.dims,
            &resolved,
            Some(-9999.0),
            false,
        )
        .unwrap();

        // Single polygon (not FeatureCollection)
        let single = PreparedZonesTimeseries::prepare(
            &sel_var,
            &geo,
            &plan,
            &poly_geojson(0.0, 2.0, 2.0, 4.0),
            None,
            false,
            None,
        )
        .unwrap();
        assert!(!single.is_fc);
        assert_eq!(single.features_slots.len(), 1);
        assert!(single.fc_meta.is_empty());
        assert_eq!(single.active_chunks, vec![(0, 0)]);

        // FeatureCollection with 2 in-bounds (one sharing chunk) + 1 outside feature
        let fc = json!({
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "id": "z1",
                    "properties": {"name": "top-left"},
                    "geometry": poly_geojson(0.0, 2.0, 2.0, 4.0)
                },
                {
                    "type": "Feature",
                    "geometry": poly_geojson(2.0, 0.0, 4.0, 2.0)
                },
                {
                    "type": "Feature",
                    "id": 99,
                    "properties": {"name": "outside"},
                    "geometry": poly_geojson(50.0, 50.0, 51.0, 51.0)
                }
            ]
        });
        let prep_fc = PreparedZonesTimeseries::prepare(&sel_var, &geo, &plan, &fc, None, false, None)
            .unwrap();
        assert!(prep_fc.is_fc);
        assert_eq!(prep_fc.features_slots.len(), 3);
        assert!(!prep_fc.features_slots[0].is_empty);
        assert!(!prep_fc.features_slots[1].is_empty);
        assert!(prep_fc.features_slots[2].is_empty);
        assert_eq!(prep_fc.active_chunks, vec![(0, 0), (1, 1)]);
        assert_eq!(prep_fc.fc_meta[0], (Some(json!("z1")), json!({"name": "top-left"})));
        assert_eq!(prep_fc.fc_meta[1], (None, json!({})));
        assert_eq!(prep_fc.fc_meta[2], (Some(json!(99)), json!({"name": "outside"})));

        // FeatureCollection missing 'features' -> BadRequest
        let bad_fc = json!({"type": "FeatureCollection"});
        assert!(matches!(
            PreparedZonesTimeseries::prepare(&sel_var, &geo, &plan, &bad_fc, None, false, None),
            Err(TilerError::BadRequest(_))
        ));
    }

    #[test]
    fn prepared_zones_timeseries_enforces_working_mem_and_holds_lease_1904() {
        use cogzilla_raster::{Affine2D, WorkError, WorkingMemoryBudget};
        use cogzilla_zarr::{ZarrCrs, ZarrGrid};

        let (w, h) = (512usize, 512usize);
        let meta = ArrayMeta::from_v2_value(
            &json!({
                "zarr_format": 2,
                "shape": [2, h, w],
                "chunks": [1, 256, 256],
                "dtype": "<f4",
                "compressor": null,
                "fill_value": "NaN",
                "order": "C",
                "filters": null
            }),
            Some(&json!({ "_ARRAY_DIMENSIONS": ["time", "y", "x"] })),
        )
        .unwrap();
        let dims = ArrangedDims {
            rank: 3,
            x_axis: 2,
            y_axis: 1,
            x_name: Some("x".to_string()),
            y_name: Some("y".to_string()),
            non_spatial: vec![cogzilla_zarr::NonSpatialAxis {
                axis: 0,
                name: Some("time".to_string()),
                len: 2,
            }],
        };
        let geo = ZarrGeo {
            crs: ZarrCrs {
                model: CrsModel::Geographic,
                epsg: Some(4326),
                description: "EPSG:4326".to_string(),
            },
            grid: ZarrGrid::Regular(Affine2D {
                a: 1.0 / (w as f64),
                b: 0.0,
                c: 0.0,
                d: 0.0,
                e: -1.0 / (h as f64),
                f: 1.0,
            }),
            width: w as u32,
            height: h as u32,
            bounds: [0.0, 0.0, 1.0, 1.0],
            x_dim: "x".to_string(),
            y_dim: "y".to_string(),
            lon_0_360: false,
            lon_wrap_shift: 0,
        };
        let sel_var = SelectedVariable {
            name: "temp".to_string(),
            store_prefix: "temp".to_string(),
            meta: &meta,
            dims: dims.clone(),
            valid_min: None,
            valid_max: None,
        };
        let resolved = ResolvedTemporalAxis {
            time_axis: 0,
            time_dim_name: "time".to_string(),
            pinned: Vec::new(),
            raw_slices: vec![(0, 0.0), (1, 1.0)],
            time_labels: HashMap::new(),
            cf_time: None,
        };
        let plan = build_timeseries_plan(&meta, &dims, &resolved, None, false).unwrap();
        let poly = poly_geojson(0.0, 0.0, 1.0, 1.0);

        let expected_retained =
            (w * h * std::mem::size_of::<crate::zarr::zonal::ZoneChunkPixel>()) as u64;
        assert!(expected_retained >= 12 * 1024 * 1024);

        // 1. Over-budget (10 MiB fits 6 MiB rasterization but NOT the ~14 MiB retained ZoneChunkPixel list) -> TooLarge.
        let tight = Arc::new(WorkingMemoryBudget::new(10 * 1024 * 1024));
        let err = PreparedZonesTimeseries::prepare(
            &sel_var,
            &geo,
            &plan,
            &poly,
            None,
            false,
            Some(&tight),
        )
        .unwrap_err();
        assert!(
            matches!(err, TilerError::Work(WorkError::TooLarge { .. })),
            "expected WorkError::TooLarge, got {err:?}"
        );
        assert_eq!(tight.snapshot().live_bytes, 0);

        // 2. Generous budget succeeds and holds the retained ZoneChunkPixel lease until dropped.
        let generous = Arc::new(WorkingMemoryBudget::new(32 * 1024 * 1024));
        let prepared = PreparedZonesTimeseries::prepare(
            &sel_var,
            &geo,
            &plan,
            &poly,
            None,
            false,
            Some(&generous),
        )
        .unwrap();
        assert_eq!(
            generous.snapshot().live_bytes,
            expected_retained,
            "PreparedZonesTimeseries must retain the ZoneChunkPixel lease while alive"
        );
        drop(prepared);
        assert_eq!(generous.snapshot().live_bytes, 0);

        // 3. Multi-feature FeatureCollection where each feature fits singly (~16 MiB peak <= 24 MiB)
        //    but 2 features cumulatively exceed the 24 MiB budget (~30 MiB) -> TooLarge (413), not Busy (503).
        let fc_two = json!({
            "type": "FeatureCollection",
            "features": [
                { "type": "Feature", "id": 1, "properties": {}, "geometry": poly.clone() },
                { "type": "Feature", "id": 2, "properties": {}, "geometry": poly }
            ]
        });
        let mid_budget = Arc::new(WorkingMemoryBudget::new(24 * 1024 * 1024));
        let err_fc = PreparedZonesTimeseries::prepare(
            &sel_var,
            &geo,
            &plan,
            &fc_two,
            None,
            false,
            Some(&mid_budget),
        )
        .unwrap_err();
        assert!(
            matches!(err_fc, TilerError::Work(WorkError::TooLarge { .. })),
            "expected WorkError::TooLarge (not Busy) for oversized multi-feature collection, got {err_fc:?}"
        );
        assert_eq!(mid_budget.snapshot().live_bytes, 0);

        // 4. PreparedZonesTimeseries::prepare_masks enforces identical TooLarge + lease retention.
        let (mask, _) = PolygonMask::from_geojson_in_crs(&poly_geojson(0.0, 0.0, 1.0, 1.0), None)
            .unwrap();
        let err_mask = PreparedZonesTimeseries::prepare_masks(
            &meta,
            &dims,
            &geo,
            &plan,
            std::slice::from_ref(&mask),
            false,
            Some(&tight),
        )
        .unwrap_err();
        assert!(matches!(err_mask, TilerError::Work(WorkError::TooLarge { .. })));
        assert_eq!(tight.snapshot().live_bytes, 0);
        let prep_mask = PreparedZonesTimeseries::prepare_masks(
            &meta,
            &dims,
            &geo,
            &plan,
            &[mask],
            false,
            Some(&generous),
        )
        .unwrap();
        assert_eq!(generous.snapshot().live_bytes, expected_retained);
        drop(prep_mask);
        assert_eq!(generous.snapshot().live_bytes, 0);
    }

    #[tokio::test]
    async fn morton_chunk_ordering_and_point_order_preserved() {
        // 4x2 chunk grid (shape=[2, 4, 8], chunks=[2, 2, 2], lon=[0,8], lat=[0,4]):
        // Morton order [(0,0)=0, (0,1)=2, (1,1)=3, (2,0)=4] differs from both
        // input order [(2,0), (1,1), (0,1), (0,0), (2,0)] and row-major [(0,0), (2,0), (0,1), (1,1)].
        let mut store = MemoryStore::new();
        store.insert(
            "zarr.json",
            br#"{"zarr_format":3,"node_type":"group","attributes":{}}"#.to_vec(),
        );
        store.insert(
            "temp/zarr.json",
            br#"{
                "zarr_format": 3, "node_type": "array", "shape": [2, 4, 8], "data_type": "float32",
                "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2, 2]}},
                "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                "fill_value": "NaN", "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                "dimension_names": ["time", "y", "x"], "attributes": {}
            }"#
            .to_vec(),
        );
        for ty in 0usize..2 {
            for tx in 0usize..4 {
                let mut buf = Vec::with_capacity(2 * 2 * 2 * 4);
                for t in 0usize..2 {
                    for ly in 0usize..2 {
                        let row = ty * 2 + ly;
                        for lx in 0usize..2 {
                            let col = tx * 2 + lx;
                            let v = ((t + 1) * 100 + row * 10 + col) as f32;
                            buf.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                }
                store.insert(format!("temp/c/0/{ty}/{tx}"), buf);
            }
        }
        for (name, len, vals, attrs) in [
            ("time", 2, vec![0.0f64, 1.0], r#"{}"#),
            ("y", 4, vec![3.5, 2.5, 1.5, 0.5], r#"{"standard_name":"latitude"}"#),
            ("x", 8, vec![0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5], r#"{"standard_name":"longitude"}"#),
        ] {
            let meta = format!(
                r#"{{"zarr_format":3,"node_type":"array","shape":[{len}],"data_type":"float64","chunk_grid":{{"name":"regular","configuration":{{"chunk_shape":[{len}]}}}},"chunk_key_encoding":{{"name":"default","configuration":{{"separator":"/"}}}},"fill_value":"NaN","codecs":[{{"name":"bytes","configuration":{{"endian":"little"}}}}],"dimension_names":["{name}"],"attributes":{attrs}}}"#
            );
            store.insert(format!("{name}/zarr.json"), meta.into_bytes());
            store.insert(
                format!("{name}/c/0"),
                vals.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
            );
        }

        let store = Arc::new(store);
        let hier = ZarrHierarchy::open(store.as_ref()).await.unwrap();
        let group = hier.group(None).unwrap();
        let sel_var = select_variable(&hier, None, Some("temp")).unwrap();
        let geo = resolve_geo(store.as_ref(), &group, sel_var.meta).await.unwrap();

        // Points touching chunks (2,0), (1,1), (0,1), (1,0), (0,0), and duplicate (2,0).
        // Morton order [(0,0)=0, (1,0)=1, (0,1)=2, (1,1)=3, (2,0)=4] differs from input order,
        // row-major (ty,tx) [(0,0),(1,0),(2,0),(0,1),(1,1)], and tuple sort (tx,ty) [(0,0),(0,1),(1,0),(1,1),(2,0)].
        let pts = [
            (4.5, 3.5),
            (2.5, 1.5),
            (0.5, 1.5),
            (2.5, 3.5),
            (0.5, 3.5),
            (4.5, 3.5),
        ];
        let prep = PreparedPointTimeseries::prepare_batch(
            sel_var.meta,
            &sel_var.dims,
            &geo,
            &pts,
            PointResample::Nearest,
        )
        .unwrap();
        assert_eq!(prep.active_chunks, vec![(0, 0), (1, 0), (0, 1), (1, 1), (2, 0)]);
        for (slot, &coord) in prep.active_chunks.iter().enumerate() {
            assert_eq!(prep.chunk_to_slot.get(&coord), Some(&slot));
        }

        let resolved = ResolvedTemporalAxis {
            time_axis: 0,
            time_dim_name: "time".into(),
            pinned: Vec::new(),
            raw_slices: vec![(0, 0.0), (1, 1.0)],
            time_labels: HashMap::new(),
            cf_time: None,
        };
        let caches = ZarrCaches::new();
        let out = timeseries_at_points(ZarrPointsTimeseriesParams {
            store: Arc::clone(&store) as Arc<dyn ZarrStore>,
            caches: &caches,
            store_prefix: sel_var.store_prefix.clone(),
            var_name: "temp",
            meta: Arc::new(sel_var.meta.clone()),
            dims: &sel_var.dims,
            geo: &geo,
            resolved: &resolved,
            points_lonlat: &pts,
            nodata: None,
            unscale: false,
        })
        .await
        .unwrap();
        // Values match original input point order: (0,4)=104, (2,2)=122, (2,0)=120, (0,2)=102, (0,0)=100, (0,4)=104
        let t0: Vec<Option<f64>> = out.series.iter().map(|s| s.values[0]).collect();
        let t1: Vec<Option<f64>> = out.series.iter().map(|s| s.values[1]).collect();
        assert_eq!(
            t0,
            vec![Some(104.0), Some(122.0), Some(120.0), Some(102.0), Some(100.0), Some(104.0)]
        );
        assert_eq!(
            t1,
            vec![Some(204.0), Some(222.0), Some(220.0), Some(202.0), Some(200.0), Some(204.0)]
        );
    }

    #[tokio::test]
    async fn timeseries_at_points_extracts_exact_values_and_handles_all_outside() {
        let store = Arc::new(build_3d_zarr_v3_store());
        let hier = ZarrHierarchy::open(store.as_ref()).await.unwrap();
        let group = hier.group(None).unwrap();
        let sel_var = select_variable(&hier, None, Some("temp")).unwrap();
        let geo = resolve_geo(store.as_ref(), &group, sel_var.meta).await.unwrap();
        let resolved = make_resolved_temporal_axis();
        let caches = ZarrCaches::new();

        // Points: (0.5, 3.5) -> row=0, col=0 (nodata at t=1);
        //         (3.5, 0.5) -> row=3, col=3;
        //         (80.0, 80.0) -> outside bounds.
        let out = timeseries_at_points(ZarrPointsTimeseriesParams {
            store: Arc::clone(&store) as Arc<dyn ZarrStore>,
            caches: &caches,
            store_prefix: sel_var.store_prefix.clone(),
            var_name: "temp",
            meta: Arc::new(sel_var.meta.clone()),
            dims: &sel_var.dims,
            geo: &geo,
            resolved: &resolved,
            points_lonlat: &[(0.5, 3.5), (3.5, 0.5), (80.0, 80.0)],
            nodata: Some(-9999.0),
            unscale: false,
        })
        .await
        .unwrap();

        assert_eq!(out.variable, "temp");
        assert_eq!(out.time_dimension, "time");
        assert_eq!(
            out.times,
            vec![
                json!("2024-01-01T00:00:00Z"),
                json!("2024-01-02T00:00:00Z"),
                json!(2),
            ]
        );
        assert_eq!(out.series.len(), 3);
        assert_eq!(out.series[0].coordinates, [0.5, 3.5]);
        assert_eq!(out.series[0].values, vec![Some(100.0), None, Some(300.0)]);
        assert_eq!(out.series[1].values, vec![Some(133.0), Some(233.0), Some(333.0)]);
        assert_eq!(out.series[2].values, vec![None, None, None]);

        // All points outside -> fast path with all None values
        let all_out = timeseries_at_points(ZarrPointsTimeseriesParams {
            store: Arc::clone(&store) as Arc<dyn ZarrStore>,
            caches: &caches,
            store_prefix: sel_var.store_prefix.clone(),
            var_name: "temp",
            meta: Arc::new(sel_var.meta.clone()),
            dims: &sel_var.dims,
            geo: &geo,
            resolved: &resolved,
            points_lonlat: &[(80.0, 80.0), (-50.0, -50.0)],
            nodata: Some(-9999.0),
            unscale: false,
        })
        .await
        .unwrap();
        assert_eq!(all_out.times.len(), 3);
        assert_eq!(all_out.series[0].values, vec![None, None, None]);
        assert_eq!(all_out.series[1].values, vec![None, None, None]);
    }

    #[tokio::test]
    async fn timeseries_over_zones_extracts_exact_zonal_stats_and_handles_all_outside() {
        let store = Arc::new(build_3d_zarr_v3_store());
        let hier = ZarrHierarchy::open(store.as_ref()).await.unwrap();
        let group = hier.group(None).unwrap();
        let sel_var = select_variable(&hier, None, Some("temp")).unwrap();
        let geo = resolve_geo(store.as_ref(), &group, sel_var.meta).await.unwrap();
        let resolved = make_resolved_temporal_axis();
        let caches = ZarrCaches::new();

        let (z_tl, _) =
            PolygonMask::from_geojson_in_crs(&poly_geojson(0.0, 2.0, 2.0, 4.0), None).unwrap();
        let (z_br, _) =
            PolygonMask::from_geojson_in_crs(&poly_geojson(2.0, 0.0, 4.0, 2.0), None).unwrap();
        let (z_out, _) =
            PolygonMask::from_geojson_in_crs(&poly_geojson(50.0, 50.0, 51.0, 51.0), None).unwrap();
        let stats_opts = StatsOptions::default();

        let out = timeseries_over_zones(ZarrZonesTimeseriesParams {
            store: Arc::clone(&store) as Arc<dyn ZarrStore>,
            caches: &caches,
            store_prefix: sel_var.store_prefix.clone(),
            var_name: "temp",
            meta: Arc::new(sel_var.meta.clone()),
            dims: &sel_var.dims,
            geo: &geo,
            resolved: &resolved,
            zones: &[z_tl, z_br, z_out.clone()],
            area_weighted: false,
            nodata: Some(-9999.0),
            unscale: false,
            stats_opts: &stats_opts,
        })
        .await
        .unwrap();

        assert_eq!(out.variable, "temp");
        assert_eq!(out.time_dimension, "time");
        assert_eq!(out.times.len(), 3);
        assert_eq!(out.zones.len(), 3);

        // Top-left zone (rows 0..2, cols 0..2):
        // t=0: [100, 101, 110, 111] -> count 4, sum 422
        assert_eq!(out.zones[0][0]["count"].as_f64(), Some(4.0));
        assert_eq!(out.zones[0][0]["sum"].as_f64(), Some(422.0));
        // t=1: (0,0) is nodata -> [201, 210, 211] -> count 3, min 201, max 211
        assert_eq!(out.zones[0][1]["count"].as_f64(), Some(3.0));
        assert_eq!(out.zones[0][1]["min"].as_f64(), Some(201.0));
        assert_eq!(out.zones[0][1]["max"].as_f64(), Some(211.0));
        // t=2: [300, 301, 310, 311] -> count 4, min 300, max 311
        assert_eq!(out.zones[0][2]["count"].as_f64(), Some(4.0));
        assert_eq!(out.zones[0][2]["min"].as_f64(), Some(300.0));

        // Bottom-right zone (rows 2..4, cols 2..4) at t=0: [122, 123, 132, 133] -> count 4, sum 510
        assert_eq!(out.zones[1][0]["count"].as_f64(), Some(4.0));
        assert_eq!(out.zones[1][0]["sum"].as_f64(), Some(510.0));

        // Outside zone has count 0 at every slice
        for s in 0..3 {
            assert_eq!(out.zones[2][s]["count"].as_u64(), Some(0));
        }

        // All zones outside -> fast path
        let all_out = timeseries_over_zones(ZarrZonesTimeseriesParams {
            store: Arc::clone(&store) as Arc<dyn ZarrStore>,
            caches: &caches,
            store_prefix: sel_var.store_prefix.clone(),
            var_name: "temp",
            meta: Arc::new(sel_var.meta.clone()),
            dims: &sel_var.dims,
            geo: &geo,
            resolved: &resolved,
            zones: &[z_out],
            area_weighted: true,
            nodata: Some(-9999.0),
            unscale: false,
            stats_opts: &stats_opts,
        })
        .await
        .unwrap();
        assert_eq!(all_out.times.len(), 3);
        assert_eq!(all_out.zones[0].len(), 3);
        assert_eq!(all_out.zones[0][0]["count"].as_u64(), Some(0));
    }
}
