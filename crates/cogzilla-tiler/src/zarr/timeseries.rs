//! Chunk-amortized spatiotemporal timeseries extraction (`timeseries_at_points` and
//! `timeseries_over_zones`) using `cogzilla_zarr::stream_timeseries_chunks` and
//! `cogzilla_zonal::StreamingZonalAcc` (#828, #855).

#[allow(unused_imports)]
use std::borrow::Cow;
#[cfg(any(feature = "zonal", test))]
use std::collections::BTreeMap;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

#[cfg(any(test, feature = "zonal"))]
use crate::PolygonMask;
use cogzilla_proj::{CrsModel, normalize_geographic_lon};
#[cfg(any(feature = "zonal", test))]
use cogzilla_zarr::SelectedVariable;
use cogzilla_zarr::{
    ArrangedDims, ArrayMeta, TemporalChunkPlan, TimeseriesTzSlab, ZarrCaps, ZarrError, ZarrGeo,
    ZarrStore, stream_timeseries_chunks_with_probe,
};
#[cfg(feature = "zonal")]
use cogzilla_zonal::{CellWeight, GeomKind, StatsOptions, StreamingZonalAcc, streaming_stats_json};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::error::TilerError;
use crate::point_batch::{PointResample, ZarrPointProjection, morton2d};
use crate::zarr::cache::ZarrCaches;
use crate::zarr::render::{ResolvedTemporalAxis, effective_zarr_nodata};
#[cfg(feature = "zonal")]
use crate::zarr::render_encode::zarr_meta_needs_f64;
use crate::zarr::store_adapter::zarr_err_to_tiler_err;
#[cfg(feature = "zonal")]
use crate::zarr::zonal::{PreparedZarrZone, ZoneChunkSlot};
#[cfg(feature = "zonal")]
use cogzilla_zonal::histogram::HistDtype;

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
#[cfg(feature = "zonal")]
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
#[cfg(feature = "zonal")]
#[derive(Debug)]
pub struct PreparedFeatureSlots {
    pub geom_kind: GeomKind,
    /// Total union polygon area in native pixels (from [`PreparedZarrZone`]) for
    /// polygon-relative `valid_percent` and `masked_pixels`, matching single-slice stats.
    pub total_poly_area_px: Option<f64>,
    /// `(slab_slot_idx, ZoneChunkSlot)`
    pub slots: Vec<(usize, ZoneChunkSlot)>,
    pub is_empty: bool,
}

/// Parameters for [`prepare_mask_slots_into_lease`].
#[cfg(feature = "zonal")]
#[derive(Debug)]
pub(crate) struct ZarrMaskSlotParams<'a> {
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
///
/// Grows a single request-level [`cogzilla_rt::WorkingMemoryLease`] cumulatively across features
/// (`cumulative_retained + next_feature_peak` during preparation, then shrunk to the updated
/// `cumulative_retained`) so earlier features never self-contend later features into `Busy` (503)
/// and oversized collections cleanly return `TooLarge` (413).
///
/// With `keep_zone`, also returns the rasterized zone (`None` outside the grid) and leaves its
/// bytes charged to `req_lease`.
#[cfg(feature = "zonal")]
pub(crate) fn prepare_mask_slots_into_lease(
    params: &ZarrMaskSlotParams<'_>,
    working_mem: Option<&Arc<cogzilla_rt::WorkingMemoryBudget>>,
    req_lease: &mut cogzilla_rt::WorkingMemoryLease,
    cumulative_retained: &mut u64,
    active_map: &mut BTreeMap<(u32, u32), usize>,
    active_chunks: &mut Vec<(u32, u32)>,
    keep_zone: bool,
) -> Result<(PreparedFeatureSlots, Option<PreparedZarrZone>), TilerError> {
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
        let slots = PreparedFeatureSlots {
            geom_kind: cogzilla_zonal::geom_kind_for_mask(mask),
            total_poly_area_px: None,
            slots: Vec::new(),
            is_empty: true,
        };
        return Ok((slots, None));
    };
    let covered_pixels = zone
        .cov()
        .iter()
        .filter(|&&c| c > cogzilla_zonal::COV_EPS)
        .count();
    let retained_pixels_bytes = cogzilla_rt::checked_working_bytes(&[
        covered_pixels,
        std::mem::size_of::<crate::zarr::zonal::ZoneChunkPixel>(),
    ])
    .ok_or_else(|| {
        if let Some(budget) = working_mem {
            TilerError::Work(
                budget.reject_too_large_at(cogzilla_rt::WorkingMemorySite::NativeZonal, u64::MAX),
            )
        } else {
            TilerError::BadRequest("zone chunk pixel buffer size overflow".into())
        }
    })?;
    if let Some(budget) = working_mem {
        let peak_bytes = base
            .checked_add(zone.retained_bytes())
            .and_then(|b| b.checked_add(retained_pixels_bytes))
            .ok_or_else(|| {
                TilerError::Work(
                    budget
                        .reject_too_large_at(cogzilla_rt::WorkingMemorySite::NativeZonal, u64::MAX),
                )
            })?;
        crate::work::resize_lease(
            budget,
            req_lease,
            cogzilla_rt::WorkingMemorySite::NativeZonal,
            peak_bytes,
        )?;
    }
    let geom_kind = zone.geom_kind();
    let total_poly_area_px = zone.total_poly_area_px();
    let chunk_slots = zone.active_chunk_slots(tile_w, tile_h, area_weighted);
    let zone = keep_zone.then_some(zone);
    let zone_bytes = zone.as_ref().map_or(0, PreparedZarrZone::retained_bytes);
    let new_retained = base
        .saturating_add(retained_pixels_bytes)
        .saturating_add(zone_bytes);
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
    let slots = PreparedFeatureSlots {
        geom_kind,
        total_poly_area_px,
        slots: mapped,
        is_empty: false,
    };
    Ok((slots, zone))
}

/// Evaluate exact zonal statistics for one temporal slice `lz` inside `slab`.
#[cfg(feature = "zonal")]
pub fn eval_zone_slice_stats(
    feat: &PreparedFeatureSlots,
    slab: &TimeseriesTzSlab,
    plan: &TemporalChunkPlan,
    lz: usize,
    var_name: &str,
    acc: &mut StreamingZonalAcc,
) -> Value {
    *acc = StreamingZonalAcc::new(feat.geom_kind);
    if feat.is_empty {
        return streaming_stats_json(&acc.finish(feat.total_poly_area_px), var_name);
    }
    for (slab_slot, slot) in &feat.slots {
        let Some(bytes) = slab.chunks[*slab_slot].as_deref() else {
            acc.push_masked(slot.all_count, slot.in_set_count);
            continue;
        };
        for px in &slot.pixels {
            let y = plan.decode_sample(bytes, lz, px.ly, px.lx);
            let _ = acc.push(
                y,
                CellWeight {
                    cov: px.cov,
                    weight: px.weight,
                    area_m2: px.area_m2,
                    length_m: px.length_m,
                },
                px.in_pixel_set,
            );
        }
    }
    streaming_stats_json(&acc.finish(feat.total_poly_area_px), var_name)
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
    stream_timeseries_chunks_with_probe(
        store,
        store_prefix,
        meta,
        plan,
        active_chunks,
        16,
        &caps,
        crate::work::current_cancel_probe(),
    )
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
#[cfg(feature = "zonal")]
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

#[cfg(feature = "zonal")]
impl std::fmt::Debug for ZarrZonesTimeseriesParams<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ZarrZonesTimeseriesParams")
            .field("store_prefix", &self.store_prefix)
            .field("var_name", &self.var_name)
            .finish_non_exhaustive()
    }
}

/// Reject [`StatsOptions`] fields that native-grid, single-variable timeseries cannot apply.
#[cfg(feature = "zonal")]
fn check_timeseries_stats_options(opts: &StatsOptions) -> Result<(), TilerError> {
    let unsupported = [
        ("expressions", opts.expressions.is_some()),
        ("bidx", opts.bidx.as_deref().is_some_and(|b| b != [1])),
        ("dst_crs", opts.dst_crs.is_some()),
        ("width", opts.width.is_some()),
        ("height", opts.height.is_some()),
    ];
    match unsupported.iter().find(|(_, set)| *set) {
        Some((name, _)) => Err(TilerError::BadRequest(format!(
            "StatsOptions::{name} is not supported by timeseries_over_zones"
        ))),
        None => Ok(()),
    }
}

/// One zone's statistics request, applied to every temporal slice.
#[cfg(feature = "zonal")]
struct ZoneStatsRequest<'a> {
    feat: &'a PreparedFeatureSlots,
    /// `None` when the zone does not intersect the grid.
    zone: Option<&'a PreparedZarrZone>,
    plan: &'a TemporalChunkPlan,
    /// Spatial chunk `(width, height)`.
    tile: (usize, usize),
    area_weighted: bool,
    var_name: &'a str,
    opts: &'a StatsOptions,
}

#[cfg(feature = "zonal")]
impl ZoneStatsRequest<'_> {
    /// Full [`StatsOptions`] statistics of slice `lz`, through the same reducer as single-slice
    /// mask statistics. `sample` converts decoded values to the element type that reducer reads,
    /// and `pixels` is scratch space for the zone window.
    fn eval<T: cogzilla_zonal::Sample + Clone>(
        &self,
        slab: Option<&TimeseriesTzSlab>,
        lz: usize,
        pixels: &mut Vec<T>,
        sample: impl Fn(f64) -> T,
    ) -> Result<Value, TilerError> {
        let Some(zone) = self.zone else {
            return outside_zone_stats(
                self.feat.geom_kind,
                self.var_name,
                self.opts,
                sample(f64::NAN),
            );
        };
        pixels.clear();
        pixels.resize(zone.win_w * zone.win_h, sample(f64::NAN));
        for (slab_slot, slot) in &self.feat.slots {
            let Some(bytes) = slab.and_then(|s| s.chunks[*slab_slot].as_deref()) else {
                continue;
            };
            let (x0, y0) = (
                slot.tx as usize * self.tile.0,
                slot.ty as usize * self.tile.1,
            );
            for px in &slot.pixels {
                let idx = (y0 + px.ly - zone.r0) * zone.win_w + (x0 + px.lx - zone.c0);
                pixels[idx] = sample(self.plan.decode_sample(bytes, lz, px.ly, px.lx));
            }
        }
        zone.stats_json(pixels, self.area_weighted, self.var_name, self.opts)
            .map_err(zarr_err_to_tiler_err)
    }
}

/// The engine's empty result, so a zone outside the grid keeps the requested percentile,
/// histogram and category layout. Fails on invalid histogram edges or range.
#[cfg(feature = "zonal")]
fn outside_zone_stats<T: cogzilla_zonal::Sample>(
    geom_kind: GeomKind,
    var_name: &str,
    opts: &StatsOptions,
    nodata: T,
) -> Result<Value, TilerError> {
    let zonal_err = |e: cogzilla_zonal::ZonalError| TilerError::BadRequest(e.to_string());
    let window = cogzilla_zonal::Window {
        col0: 0,
        row0: 0,
        width: 1,
        height: 1,
    };
    let coverage = cogzilla_zonal::Coverage::new(window, vec![0.0]).map_err(zonal_err)?;
    let core = opts.zonal_core();
    let stats = cogzilla_zonal::weighted_stats(
        &[nodata],
        &coverage,
        cogzilla_zonal::ZonalWeights::Point,
        &core,
    )
    .map_err(zonal_err)?;
    let mut out = cogzilla_zonal::BandStats::from_engine(
        stats,
        var_name,
        cogzilla_zonal::StatsFlavor::Zonal,
        &core,
        opts.hist_dtype,
    )
    .to_json();
    if let Some(obj) = out.as_object_mut() {
        crate::polygon_stats::insert_empty_geom_fields(geom_kind, obj);
    }
    Ok(out)
}

/// Extract chunk-amortized zonal statistics timeseries over one or more [`PolygonMask`] zones.
///
/// Each entry carries the same statistics object as single-slice mask statistics, shaped by
/// `stats_opts` (percentiles, histogram, categories). `area_weighted` overrides
/// `stats_opts.area_weighted`.
///
/// # Errors
///
/// [`TilerError::BadRequest`] if `stats_opts` sets `expressions`, `dst_crs`, `width`, `height`
/// or a band other than 1, or requests invalid histogram edges or range.
#[cfg(feature = "zonal")]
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
    check_timeseries_stats_options(stats_opts)?;
    // Histogram validation does not depend on the data: fail before reading any chunk.
    outside_zone_stats(GeomKind::Polygon, var_name, stats_opts, f32::NAN)?;
    let plan = build_timeseries_plan(&meta, dims, resolved, nodata, unscale)
        .map_err(zarr_err_to_tiler_err)?;
    let mut kept = KeptZones::default();
    let mut prepared = PreparedZonesTimeseries::prepare_from_masks(
        &meta,
        dims,
        geo,
        &plan,
        zones.iter().map(|m| Ok((Cow::Borrowed(m), None))),
        area_weighted,
        true,
        Some(&caches.working_mem),
        false,
        Some(&mut kept),
    )?;

    // Slices are evaluated one at a time, sharing one pixel buffer sized to the largest window.
    let wide = zarr_meta_needs_f64(&meta, unscale);
    let (mut max_window, mut reducer_bytes) = (0usize, 0u64);
    for zone in kept.zones.iter().flatten() {
        max_window = max_window.max(zone.cov().len());
        reducer_bytes = reducer_bytes.max(
            zone.cpu_stats_scratch_bytes(area_weighted)
                .unwrap_or(u64::MAX),
        );
    }
    let sample_bytes: u64 = if wide { 8 } else { 4 };
    let scratch = (max_window as u64)
        .saturating_mul(sample_bytes)
        .saturating_add(reducer_bytes);
    crate::work::resize_lease(
        &caches.working_mem,
        &mut prepared._work_lease,
        cogzilla_rt::WorkingMemorySite::NativeZonal,
        kept.retained_bytes.saturating_add(scratch),
    )?;

    // Match the sample type and histogram edge precision of single-slice mask statistics.
    let mut opts = stats_opts.clone();
    if wide {
        opts.hist_dtype.get_or_insert(HistDtype::Float64);
    }
    let active_chunks = std::mem::take(&mut prepared.active_chunks);
    let tile = (
        (plan.effective_chunk_shape[dims.x_axis] as usize).max(1),
        (plan.effective_chunk_shape[dims.y_axis] as usize).max(1),
    );
    let requests: Vec<ZoneStatsRequest<'_>> = prepared
        .features_slots
        .iter()
        .zip(&kept.zones)
        .map(|(feat, zone)| ZoneStatsRequest {
            feat,
            zone: zone.as_ref(),
            plan: &plan,
            tile,
            area_weighted,
            var_name,
            opts: &opts,
        })
        .collect();
    let mut wide_pixels: Vec<f64> = Vec::with_capacity(if wide { max_window } else { 0 });
    let mut pixels: Vec<f32> = Vec::with_capacity(if wide { 0 } else { max_window });
    let mut eval = |req: &ZoneStatsRequest<'_>, slab: Option<&TimeseriesTzSlab>, lz: usize| {
        if wide {
            req.eval(slab, lz, &mut wide_pixels, |v| v)
        } else {
            req.eval(slab, lz, &mut pixels, |v| v as f32)
        }
    };

    let n_slices = resolved.raw_slices.len();
    let mut times = Vec::with_capacity(n_slices);
    let mut out_zones: Vec<Vec<Value>> = vec![Vec::with_capacity(n_slices); zones.len()];

    if active_chunks.is_empty() {
        for &(slice_idx, _) in &resolved.raw_slices {
            times.push(slice_time_label(&resolved.time_labels, slice_idx));
        }
        for (req, series) in requests.iter().zip(&mut out_zones) {
            series.resize(n_slices, eval(req, None, 0)?);
        }
    } else {
        let stream = open_timeseries_slab_stream(
            store,
            store_prefix,
            meta,
            Arc::clone(&plan),
            active_chunks,
        )?;
        let mut failed = None;
        consume_timeseries_slabs(stream, caches, |slab| {
            for s in &slab.slices {
                times.push(slice_time_label(&resolved.time_labels, s.slice_idx));
                for (req, series) in requests.iter().zip(&mut out_zones) {
                    match eval(req, Some(slab), s.lz) {
                        Ok(stats) => series.push(stats),
                        Err(e) => {
                            failed.get_or_insert(e);
                        }
                    }
                }
            }
        })
        .await?;
        if let Some(e) = failed {
            return Err(e);
        }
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
    if v.is_finite() { json!(v) } else { Value::Null }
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
        Some("FeatureCollection") => {
            val.get("features")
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
                })
        }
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
            let src_crs = CrsModel::from_epsg(u32::from(epsg)).map_err(|e| {
                TilerError::BadRequest(format!("unsupported coord_crs EPSG:{epsg}: {e}"))
            })?;
            src_crs.to_lonlat_deg_raw(px, py)
        } else {
            (px, py)
        };
        let norm_lon = normalize_geographic_lon(lon)
            .ok_or_else(|| TilerError::OutOfBounds(format!("longitude {px} out of range")))?;

        let proj = ZarrPointProjection::new(meta, dims.x_axis, dims.y_axis, geo)
            .map_err(zarr_err_to_tiler_err)?;
        let Some((col_f, row_f)) = proj.project_lonlat(norm_lon, lat) else {
            return Err(TilerError::OutOfBounds(format!(
                "point ({px}, {py}) outside Zarr dataset bounds"
            )));
        };
        let mut touched_chunks = HashSet::new();
        if !proj.collect_stencil(col_f, row_f, mode, &mut touched_chunks) {
            return Err(TilerError::OutOfBounds(format!(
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
        self.proj
            .eval_stencil_f64(col_f, row_f, self.mode, |gx, gy| {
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
#[cfg(feature = "zonal")]
#[derive(Debug)]
pub struct PreparedZonesTimeseries {
    pub is_fc: bool,
    pub features_slots: Vec<PreparedFeatureSlots>,
    pub fc_meta: Vec<(Option<Value>, Value)>,
    pub active_chunks: Vec<(u32, u32)>,
    /// Single request-level working-memory lease covering all retained `ZoneChunkPixel` buffers
    /// across `features_slots`.
    pub(crate) _work_lease: cogzilla_rt::WorkingMemoryLease,
}

/// Rasterized zones retained for full per-slice statistics.
#[cfg(feature = "zonal")]
#[derive(Default)]
struct KeptZones {
    /// One entry per mask; `None` outside the grid.
    zones: Vec<Option<PreparedZarrZone>>,
    /// Bytes charged to the request lease for these zones and their pixel slots.
    retained_bytes: u64,
}

#[cfg(feature = "zonal")]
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
        working_mem: Option<&Arc<cogzilla_rt::WorkingMemoryBudget>>,
        is_fc: bool,
        mut kept: Option<&mut KeptZones>,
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
        let mut req_lease = cogzilla_rt::WorkingMemoryLease::inert();
        let mut cumulative_retained = 0u64;
        for item_res in iter {
            let (mask, feat_opt) = item_res?;
            let (slots, zone) = prepare_mask_slots_into_lease(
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
                kept.is_some(),
            )?;
            features_slots.push(slots);
            if let Some(kept) = kept.as_deref_mut() {
                kept.zones.push(zone);
            }
            if let Some(feat) = feat_opt {
                fc_meta.push((
                    feat.get("id").cloned(),
                    feat.get("properties").cloned().unwrap_or_else(|| json!({})),
                ));
            }
        }
        if let Some(kept) = kept {
            kept.retained_bytes = cumulative_retained;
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
        working_mem: Option<&Arc<cogzilla_rt::WorkingMemoryBudget>>,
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
            None,
        )
    }

    pub fn prepare(
        sel_var: &SelectedVariable<'_>,
        geo: &ZarrGeo,
        plan: &TemporalChunkPlan,
        geojson: &Value,
        coord_crs_model: Option<&CrsModel>,
        area_weighted: bool,
        working_mem: Option<&Arc<cogzilla_rt::WorkingMemoryBudget>>,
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
            None,
        )
    }
}

#[cfg(test)]
mod tests;
