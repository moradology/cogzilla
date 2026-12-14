//! Chunk-amortized spatiotemporal timeseries execution and JSON / GeoJSON / NDJSON formatting
//! for single-point, batch-point, and zonal queries (#797).

use std::collections::HashMap;
use std::pin::Pin;
use std::sync::Arc;

use bytes::Bytes;
#[cfg(feature = "zonal")]
use cogzilla_proj::CrsModel;
use cogzilla_zarr::{
    MaybeSend, SelectedVariable, TemporalChunkPlan, TimeseriesTzSlab, ZarrGeo, ZarrStore,
    reader::TimeseriesSlabStream,
};
#[cfg(feature = "zonal")]
use cogzilla_zonal::StreamingZonalAcc;
use futures_util::{Stream, StreamExt};
use serde_json::{Value, json};

use crate::error::TilerError;
use crate::point_batch::PointResample;
use crate::zarr::cache::ZarrCaches;
use crate::zarr::timeseries::{
    PreparedPointTimeseries, consume_timeseries_slabs, open_timeseries_slab_stream,
    slice_time_label,
};
#[cfg(feature = "zonal")]
use crate::zarr::timeseries::{PreparedZonesTimeseries, eval_zone_slice_stats};

/// Boxed streaming NDJSON byte stream produced by timeseries endpoints.
#[cfg(not(target_arch = "wasm32"))]
pub type TimeseriesNdjsonStream =
    Pin<Box<dyn Stream<Item = Result<Bytes, std::io::Error>> + Send + 'static>>;
/// Boxed streaming NDJSON byte stream produced by timeseries endpoints (single-threaded wasm32).
#[cfg(target_arch = "wasm32")]
pub type TimeseriesNdjsonStream =
    Pin<Box<dyn Stream<Item = Result<Bytes, std::io::Error>> + 'static>>;

/// Result of executing a timeseries query: either a full JSON/GeoJSON document or an NDJSON stream.
pub enum TimeseriesOutput {
    Json {
        body: Value,
        content_type: &'static str,
    },
    Ndjson(TimeseriesNdjsonStream),
}

impl std::fmt::Debug for TimeseriesOutput {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Json { content_type, .. } => f
                .debug_struct("Json")
                .field("content_type", content_type)
                .finish_non_exhaustive(),
            Self::Ndjson(_) => f.debug_tuple("Ndjson").field(&"..").finish(),
        }
    }
}

fn stream_timeseries_ndjson<F>(
    slab_stream: TimeseriesSlabStream,
    caches: Arc<ZarrCaches>,
    mut format_slab: F,
) -> TimeseriesOutput
where
    F: FnMut(&TimeseriesTzSlab, &mut String) + MaybeSend + 'static,
{
    let byte_stream = slab_stream.map(move |res| {
        let slab = res.map_err(|e| std::io::Error::other(e.to_string()))?;
        caches.record_timeseries_slab_metrics(&slab);
        let mut out = String::new();
        format_slab(&slab, &mut out);
        Ok(Bytes::from(out))
    });
    TimeseriesOutput::Ndjson(Box::pin(byte_stream))
}

#[inline]
fn eval_points_slice(
    prepared: &PreparedPointTimeseries,
    slab: &TimeseriesTzSlab,
    plan: &TemporalChunkPlan,
    lz: usize,
    is_batch: bool,
) -> Value {
    if is_batch {
        Value::Array(prepared.eval_batch_json(slab, plan, lz))
    } else {
        prepared.eval_single_json(slab, plan, lz)
    }
}

struct PointsTimeseriesExecParams<'a> {
    caches: Arc<ZarrCaches>,
    store: Arc<dyn ZarrStore>,
    sel_var: &'a SelectedVariable<'a>,
    plan: Arc<TemporalChunkPlan>,
    prepared: PreparedPointTimeseries,
    time_dim_name: String,
    time_labels: HashMap<usize, Value>,
    num_slices: usize,
    coords_json: Value,
    is_batch: bool,
    ndjson: bool,
}

/// Upper bound on `num_slices * n_series` entries buffered into a single JSON response body.
/// Larger requests must use NDJSON streaming.
pub const MAX_TIMESERIES_CELLS: usize = 10_000_000;

/// Reject buffered-JSON timeseries requests whose `num_slices * n_series` exceeds
/// [`MAX_TIMESERIES_CELLS`] (saturating, so overflow is also rejected).
fn check_timeseries_cells(num_slices: usize, n_series: usize) -> Result<(), TilerError> {
    let cells = num_slices.saturating_mul(n_series);
    if cells > MAX_TIMESERIES_CELLS {
        return Err(TilerError::LimitExceeded(format!(
            "timeseries response of {n_series} series x {num_slices} slices ({cells} entries) exceeds maximum ({MAX_TIMESERIES_CELLS}); use ndjson streaming or fewer points/slices"
        )));
    }
    Ok(())
}

async fn run_points_ts_impl(
    params: PointsTimeseriesExecParams<'_>,
) -> Result<TimeseriesOutput, TilerError> {
    let PointsTimeseriesExecParams {
        caches,
        store,
        sel_var,
        plan,
        mut prepared,
        time_dim_name,
        time_labels,
        num_slices,
        coords_json,
        is_batch,
        ndjson,
    } = params;
    if !ndjson {
        check_timeseries_cells(num_slices, prepared.pixel_coords.len())?;
    }
    let active_chunks = std::mem::take(&mut prepared.active_chunks);
    let slab_stream = open_timeseries_slab_stream(
        store,
        sel_var.store_prefix.clone(),
        Arc::new(sel_var.meta.clone()),
        Arc::clone(&plan),
        active_chunks,
    )?;
    let val_key = if is_batch { "values" } else { "value" };

    if ndjson {
        return Ok(stream_timeseries_ndjson(
            slab_stream,
            caches,
            move |slab, out| {
                for sl in &slab.slices {
                    let val = eval_points_slice(&prepared, slab, &plan, sl.lz, is_batch);
                    let mut obj = serde_json::Map::with_capacity(4);
                    obj.insert("index".into(), json!(sl.slice_idx));
                    obj.insert("time".into(), slice_time_label(&time_labels, sl.slice_idx));
                    obj.insert("coordinates".into(), coords_json.clone());
                    obj.insert(val_key.into(), val);
                    out.push_str(&Value::Object(obj).to_string());
                    out.push('\n');
                }
            },
        ));
    }

    let mut series = Vec::with_capacity(num_slices);
    consume_timeseries_slabs(slab_stream, &caches, |slab| {
        for sl in &slab.slices {
            let val = eval_points_slice(&prepared, slab, &plan, sl.lz, is_batch);
            let mut obj = serde_json::Map::with_capacity(3);
            obj.insert("index".into(), json!(sl.slice_idx));
            obj.insert("time".into(), slice_time_label(&time_labels, sl.slice_idx));
            obj.insert(val_key.into(), val);
            series.push(Value::Object(obj));
        }
    })
    .await?;
    series.sort_by_key(|item| item["index"].as_u64().unwrap_or(0));

    Ok(TimeseriesOutput::Json {
        body: json!({
            "coordinates": coords_json,
            "variable": sel_var.name,
            "dimension": time_dim_name,
            "band_names": ["b1"],
            "series": series,
        }),
        content_type: "application/json",
    })
}

/// Execute `GET /zarr/timeseries/{lon},{lat}` as either JSON or streaming NDJSON.
#[allow(clippy::too_many_arguments)]
pub async fn run_point_timeseries(
    caches: Arc<ZarrCaches>,
    store: Arc<dyn ZarrStore>,
    sel_var: &SelectedVariable<'_>,
    geo: &ZarrGeo,
    plan: Arc<TemporalChunkPlan>,
    time_dim_name: String,
    time_labels: HashMap<usize, Value>,
    num_slices: usize,
    px: f64,
    py: f64,
    coord_crs: Option<u16>,
    mode: PointResample,
    ndjson: bool,
) -> Result<TimeseriesOutput, TilerError> {
    let prepared = PreparedPointTimeseries::prepare_single(
        sel_var.meta,
        &sel_var.dims,
        geo,
        px,
        py,
        coord_crs,
        mode,
    )?;
    run_points_ts_impl(PointsTimeseriesExecParams {
        caches,
        store,
        sel_var,
        plan,
        prepared,
        time_dim_name,
        time_labels,
        num_slices,
        coords_json: json!([px, py]),
        is_batch: false,
        ndjson,
    })
    .await
}

/// Execute `POST /zarr/timeseries` for a batch of points as either JSON or streaming NDJSON.
#[allow(clippy::too_many_arguments)]
pub async fn run_batch_points_timeseries(
    caches: Arc<ZarrCaches>,
    store: Arc<dyn ZarrStore>,
    sel_var: &SelectedVariable<'_>,
    geo: &ZarrGeo,
    plan: Arc<TemporalChunkPlan>,
    time_dim_name: String,
    time_labels: HashMap<usize, Value>,
    num_slices: usize,
    raw_coords: Vec<[f64; 2]>,
    lonlat_pts: &[(f64, f64)],
    mode: PointResample,
    ndjson: bool,
) -> Result<TimeseriesOutput, TilerError> {
    let prepared =
        PreparedPointTimeseries::prepare_batch(sel_var.meta, &sel_var.dims, geo, lonlat_pts, mode)?;
    run_points_ts_impl(PointsTimeseriesExecParams {
        caches,
        store,
        sel_var,
        plan,
        prepared,
        time_dim_name,
        time_labels,
        num_slices,
        coords_json: json!(raw_coords),
        is_batch: true,
        ndjson,
    })
    .await
}

#[cfg(feature = "zonal")]
fn attach_feature_timeseries(
    obj: &mut serde_json::Map<String, Value>,
    var_name: &str,
    time_dim_name: &str,
    series: Vec<Value>,
    return_geometry: bool,
) {
    if !return_geometry {
        obj.insert("geometry".into(), Value::Null);
    }
    if !obj.get("properties").is_some_and(Value::is_object) {
        obj.insert("properties".into(), json!({}));
    }
    if let Some(props) = obj.get_mut("properties").and_then(Value::as_object_mut) {
        props.insert("variable".into(), json!(var_name));
        props.insert("dimension".into(), json!(time_dim_name));
        props.insert("timeseries".into(), Value::Array(series));
    }
}

/// Execute `POST /zarr/timeseries` for polygon / feature / FeatureCollection zones as either
/// GeoJSON or streaming NDJSON.
#[allow(clippy::too_many_arguments)]
#[cfg(feature = "zonal")]
pub async fn run_zones_timeseries(
    caches: Arc<ZarrCaches>,
    store: Arc<dyn ZarrStore>,
    sel_var: &SelectedVariable<'_>,
    geo: &ZarrGeo,
    coord_crs_model: Option<&CrsModel>,
    plan: Arc<TemporalChunkPlan>,
    time_dim_name: String,
    time_labels: HashMap<usize, Value>,
    num_slices: usize,
    mut geojson: Value,
    area_weighted: bool,
    return_geometry: bool,
    ndjson: bool,
) -> Result<TimeseriesOutput, TilerError> {
    let PreparedZonesTimeseries {
        is_fc,
        features_slots,
        fc_meta,
        active_chunks,
        _work_lease,
    } = PreparedZonesTimeseries::prepare(
        sel_var,
        geo,
        &plan,
        &geojson,
        coord_crs_model,
        area_weighted,
        Some(&caches.working_mem),
    )?;
    if !ndjson {
        check_timeseries_cells(num_slices, features_slots.len())?;
    }
    let slab_stream = open_timeseries_slab_stream(
        store,
        sel_var.store_prefix.clone(),
        Arc::new(sel_var.meta.clone()),
        Arc::clone(&plan),
        active_chunks,
    )?;
    let var_name = sel_var.name.clone();
    let mut acc = StreamingZonalAcc::new(cogzilla_zonal::GeomKind::Polygon);

    if ndjson {
        return Ok(stream_timeseries_ndjson(
            slab_stream,
            caches,
            move |slab, out| {
                let _keep_lease = &_work_lease;
                for sl in &slab.slices {
                    let time_val = slice_time_label(&time_labels, sl.slice_idx);
                    if is_fc {
                        for (fi, feat) in features_slots.iter().enumerate() {
                            let b1 = eval_zone_slice_stats(
                                feat, slab, &plan, sl.lz, &var_name, &mut acc,
                            );
                            let (ref id_opt, ref props) = fc_meta[fi];
                            let mut obj = serde_json::Map::with_capacity(6);
                            obj.insert("index".into(), json!(sl.slice_idx));
                            obj.insert("time".into(), time_val.clone());
                            obj.insert("feature_index".into(), json!(fi));
                            if let Some(id) = id_opt {
                                obj.insert("id".into(), id.clone());
                            }
                            obj.insert("properties".into(), props.clone());
                            obj.insert("statistics".into(), json!({ "b1": b1 }));
                            out.push_str(&Value::Object(obj).to_string());
                            out.push('\n');
                        }
                    } else {
                        let b1 = eval_zone_slice_stats(
                            &features_slots[0],
                            slab,
                            &plan,
                            sl.lz,
                            &var_name,
                            &mut acc,
                        );
                        let line = json!({
                            "index": sl.slice_idx,
                            "time": time_val,
                            "statistics": { "b1": b1 },
                        });
                        out.push_str(&line.to_string());
                        out.push('\n');
                    }
                }
            },
        ));
    }

    let mut per_feature_series: Vec<Vec<Value>> =
        vec![Vec::with_capacity(num_slices); features_slots.len()];
    consume_timeseries_slabs(slab_stream, &caches, |slab| {
        for sl in &slab.slices {
            let time_val = slice_time_label(&time_labels, sl.slice_idx);
            for (fi, feat) in features_slots.iter().enumerate() {
                let b1 = eval_zone_slice_stats(feat, slab, &plan, sl.lz, &var_name, &mut acc);
                per_feature_series[fi].push(json!({
                    "index": sl.slice_idx,
                    "time": time_val.clone(),
                    "statistics": { "b1": b1 },
                }));
            }
        }
    })
    .await?;
    drop((features_slots, _work_lease));
    for ts in &mut per_feature_series {
        ts.sort_by_key(|item| item["index"].as_u64().unwrap_or(0));
    }

    let out_geojson = if is_fc {
        if let Some(feats) = geojson.get_mut("features").and_then(Value::as_array_mut) {
            for (fi, feat) in feats.iter_mut().enumerate() {
                if let Some(obj) = feat.as_object_mut() {
                    attach_feature_timeseries(
                        obj,
                        &var_name,
                        &time_dim_name,
                        std::mem::take(&mut per_feature_series[fi]),
                        return_geometry,
                    );
                }
            }
        }
        geojson
    } else if geojson.get("type").and_then(Value::as_str) == Some("Feature") {
        if let Some(obj) = geojson.as_object_mut() {
            attach_feature_timeseries(
                obj,
                &var_name,
                &time_dim_name,
                std::mem::take(&mut per_feature_series[0]),
                return_geometry,
            );
        }
        geojson
    } else {
        json!({
            "type": "Feature",
            "geometry": if return_geometry { geojson } else { Value::Null },
            "properties": {
                "variable": var_name,
                "dimension": time_dim_name,
                "timeseries": std::mem::take(&mut per_feature_series[0]),
            },
        })
    };

    Ok(TimeseriesOutput::Json {
        body: out_geojson,
        content_type: "application/geo+json",
    })
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
