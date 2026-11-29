//! Chunk-amortized spatiotemporal timeseries extraction (`timeseries_at_points` and
//! `timeseries_over_zones`) using `cogzilla_zarr::stream_timeseries_chunks` and
//! `cogzilla_zonal::StreamingZonalAcc` (#828, #855).

use std::collections::{BTreeMap, HashMap};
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
    nodata: Option<f32>,
    unscale: bool,
) -> Result<Arc<TemporalChunkPlan>, ZarrError> {
    let temporal_slices = cogzilla_zarr::normalize_temporal_slices(
        &resolved.raw_slices,
        cogzilla_zarr::TrendUnit::Step,
        None,
    )?;
    let eff_nodata = effective_zarr_nodata(meta.dtype, nodata).map(f64::from);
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
pub struct PreparedFeatureSlots {
    pub geom_kind: ZonalGeomKind,
    /// `(slab_slot_idx, ZoneChunkSlot)`
    pub slots: Vec<(usize, ZoneChunkSlot)>,
    pub is_empty: bool,
}

/// Pre-rasterize a [`PolygonMask`] and merge its active `(tx, ty)` spatial chunks into
/// `active_map` / `active_chunks` so multiple zones share decoded chunks across the entire
/// temporal cube.
#[allow(clippy::too_many_arguments)]
pub fn prepare_mask_slots(
    meta: &ArrayMeta,
    dims: &ArrangedDims,
    geo: &ZarrGeo,
    mask: &PolygonMask,
    area_weighted: bool,
    empty_if_outside: bool,
    tile_w: usize,
    tile_h: usize,
    active_map: &mut BTreeMap<(u32, u32), usize>,
    active_chunks: &mut Vec<(u32, u32)>,
) -> Result<PreparedFeatureSlots, TilerError> {
    let Some(zone) = PreparedZarrZone::prepare(meta, dims, geo, mask, empty_if_outside)
        .map_err(zarr_err_to_tiler_err)?
    else {
        return Ok(PreparedFeatureSlots {
            geom_kind: ZonalGeomKind::Polygon,
            slots: Vec::new(),
            is_empty: true,
        });
    };
    let geom_kind = zone.geom_kind;
    let chunk_slots = zone.active_chunk_slots(tile_w, tile_h, area_weighted);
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
        slots: mapped,
        is_empty: false,
    })
}

/// GeoJSON convenience wrapper around [`prepare_mask_slots`].
#[allow(clippy::too_many_arguments)]
pub fn prepare_feature_slots(
    meta: &ArrayMeta,
    sel_var: &SelectedVariable<'_>,
    geo: &ZarrGeo,
    geojson: &Value,
    coord_crs_model: Option<&CrsModel>,
    area_weighted: bool,
    empty_if_outside: bool,
    tile_w: usize,
    tile_h: usize,
    active_map: &mut BTreeMap<(u32, u32), usize>,
    active_chunks: &mut Vec<(u32, u32)>,
) -> Result<PreparedFeatureSlots, TilerError> {
    let (mask, _bbox) = PolygonMask::from_geojson_in_crs(geojson, coord_crs_model)
        .map_err(|e| TilerError::BadRequest(e.to_string()))?;
    prepare_mask_slots(
        meta,
        &sel_var.dims,
        geo,
        &mask,
        area_weighted,
        empty_if_outside,
        tile_w,
        tile_h,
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
        return acc.finalize_json(feat.geom_kind, None, var_name);
    }
    for (slab_slot, slot) in &feat.slots {
        let Some(bytes) = slab.chunks[*slab_slot].as_deref() else {
            acc.push_masked(slot.all_count, slot.in_set_count);
            continue;
        };
        for px in &slot.pixels {
            let y = plan.decode_sample(bytes, lz, px.ly, px.lx);
            acc.push(y, px.cov, px.weight, px.area_m2, px.in_pixel_set);
        }
    }
    acc.finalize_json(feat.geom_kind, None, var_name)
}

/// Extract chunk-amortized timeseries at one or more WGS84 `(lon, lat)` points.
#[allow(clippy::too_many_arguments)]
pub async fn timeseries_at_points(
    store: Arc<dyn ZarrStore>,
    caches: &ZarrCaches,
    store_prefix: String,
    var_name: &str,
    meta: Arc<ArrayMeta>,
    dims: &ArrangedDims,
    geo: &ZarrGeo,
    resolved: &ResolvedTemporalAxis,
    points_lonlat: &[(f64, f64)],
    nodata: Option<f32>,
    unscale: bool,
) -> Result<TimeseriesPointsOutput, TilerError> {
    let plan = build_timeseries_plan(&meta, dims, resolved, nodata, unscale)
        .map_err(zarr_err_to_tiler_err)?;
    let ifd_w = meta.shape[dims.x_axis] as usize;
    let ifd_h = meta.shape[dims.y_axis] as usize;
    let tile_w = (meta.chunk_shape[dims.x_axis] as usize).max(1);
    let tile_h = (meta.chunk_shape[dims.y_axis] as usize).max(1);

    let mut active_map: BTreeMap<(u32, u32), usize> = BTreeMap::new();
    let mut active_chunks: Vec<(u32, u32)> = Vec::new();
    let mut point_slots: Vec<Option<(usize, usize, usize)>> =
        Vec::with_capacity(points_lonlat.len());

    for &(lon, lat) in points_lonlat {
        let slot = normalize_geographic_lon(lon)
            .and_then(|nlon| geo.lonlat_to_pixel(nlon, lat))
            .and_then(|(cf, rf)| {
                if !cf.is_finite() || !rf.is_finite() {
                    return None;
                }
                let col = cf.floor() as isize;
                let row = rf.floor() as isize;
                if col < 0 || row < 0 || col >= ifd_w as isize || row >= ifd_h as isize {
                    return None;
                }
                let col = col as usize;
                let row = row as usize;
                let tx = (col / tile_w) as u32;
                let ty = (row / tile_h) as u32;
                let lx = col % tile_w;
                let ly = row % tile_h;
                let key = (ty, tx);
                let slab_slot = if let Some(&idx) = active_map.get(&key) {
                    idx
                } else {
                    let idx = active_chunks.len();
                    active_chunks.push((tx, ty));
                    active_map.insert(key, idx);
                    idx
                };
                Some((slab_slot, lx, ly))
            });
        point_slots.push(slot);
    }

    let n_slices = resolved.raw_slices.len();
    let mut times = Vec::with_capacity(n_slices);
    let mut series: Vec<TimeseriesPointSeries> = points_lonlat
        .iter()
        .map(|&(lon, lat)| TimeseriesPointSeries {
            coordinates: [lon, lat],
            values: Vec::with_capacity(n_slices),
        })
        .collect();

    if active_chunks.is_empty() {
        for &(slice_idx, _) in &resolved.raw_slices {
            times.push(slice_time_label(&resolved.time_labels, slice_idx));
            for s in &mut series {
                s.values.push(None);
            }
        }
        return Ok(TimeseriesPointsOutput {
            variable: var_name.to_string(),
            time_dimension: resolved.time_dim_name.clone(),
            times,
            series,
        });
    }

    let caps = ZarrCaps::from_env();
    let mut stream = stream_timeseries_chunks(
        store,
        store_prefix,
        meta,
        Arc::clone(&plan),
        active_chunks,
        16,
        &caps,
    )
    .map_err(zarr_err_to_tiler_err)?;

    while let Some(slab_res) = stream.next().await {
        let slab = slab_res.map_err(zarr_err_to_tiler_err)?;
        caches.record_timeseries_slab_metrics(&slab);
        for s in &slab.slices {
            times.push(slice_time_label(&resolved.time_labels, s.slice_idx));
            for (pt_idx, slot_opt) in point_slots.iter().enumerate() {
                let val = slot_opt.and_then(|(slab_slot, lx, ly)| {
                    let bytes = slab.chunks[slab_slot].as_deref()?;
                    let v = plan.decode_sample(bytes, s.lz, ly, lx);
                    v.is_finite().then_some(v)
                });
                series[pt_idx].values.push(val);
            }
        }
    }

    Ok(TimeseriesPointsOutput {
        variable: var_name.to_string(),
        time_dimension: resolved.time_dim_name.clone(),
        times,
        series,
    })
}

/// Extract chunk-amortized zonal statistics timeseries over one or more [`PolygonMask`] zones.
#[allow(clippy::too_many_arguments)]
pub async fn timeseries_over_zones(
    store: Arc<dyn ZarrStore>,
    caches: &ZarrCaches,
    store_prefix: String,
    var_name: &str,
    meta: Arc<ArrayMeta>,
    dims: &ArrangedDims,
    geo: &ZarrGeo,
    resolved: &ResolvedTemporalAxis,
    zones: &[PolygonMask],
    area_weighted: bool,
    nodata: Option<f32>,
    unscale: bool,
    stats_opts: &StatsOptions,
) -> Result<TimeseriesZonesOutput, TilerError> {
    let plan = build_timeseries_plan(&meta, dims, resolved, nodata, unscale)
        .map_err(zarr_err_to_tiler_err)?;
    let tile_w = (meta.chunk_shape[dims.x_axis] as usize).max(1);
    let tile_h = (meta.chunk_shape[dims.y_axis] as usize).max(1);

    let mut active_map: BTreeMap<(u32, u32), usize> = BTreeMap::new();
    let mut active_chunks: Vec<(u32, u32)> = Vec::new();
    let mut prepared: Vec<PreparedFeatureSlots> = Vec::with_capacity(zones.len());
    for mask in zones {
        prepared.push(prepare_mask_slots(
            &meta,
            dims,
            geo,
            mask,
            area_weighted,
            true,
            tile_w,
            tile_h,
            &mut active_map,
            &mut active_chunks,
        )?);
    }

    let n_slices = resolved.raw_slices.len();
    let mut times = Vec::with_capacity(n_slices);
    let mut out_zones: Vec<Vec<Value>> = vec![Vec::with_capacity(n_slices); zones.len()];
    let mut acc = StreamingZonalAcc::new();
    let _ = stats_opts;

    if active_chunks.is_empty() {
        for &(slice_idx, _) in &resolved.raw_slices {
            times.push(slice_time_label(&resolved.time_labels, slice_idx));
            for (zi, feat) in prepared.iter().enumerate() {
                acc.reset();
                out_zones[zi].push(acc.finalize_json(feat.geom_kind, None, var_name));
            }
        }
        return Ok(TimeseriesZonesOutput {
            variable: var_name.to_string(),
            time_dimension: resolved.time_dim_name.clone(),
            times,
            zones: out_zones,
        });
    }

    let caps = ZarrCaps::from_env();
    let mut stream = stream_timeseries_chunks(
        store,
        store_prefix,
        meta,
        Arc::clone(&plan),
        active_chunks,
        16,
        &caps,
    )
    .map_err(zarr_err_to_tiler_err)?;

    while let Some(slab_res) = stream.next().await {
        let slab = slab_res.map_err(zarr_err_to_tiler_err)?;
        caches.record_timeseries_slab_metrics(&slab);
        for s in &slab.slices {
            times.push(slice_time_label(&resolved.time_labels, s.slice_idx));
            for (zi, feat) in prepared.iter().enumerate() {
                out_zones[zi].push(eval_zone_slice_stats(
                    feat, &slab, &plan, s.lz, var_name, &mut acc,
                ));
            }
        }
    }

    Ok(TimeseriesZonesOutput {
        variable: var_name.to_string(),
        time_dimension: resolved.time_dim_name.clone(),
        times,
        zones: out_zones,
    })
}
