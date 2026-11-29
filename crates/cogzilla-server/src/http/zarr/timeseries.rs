//! Chunk-amortized `GET /zarr/timeseries/{lon},{lat}` and `POST /zarr/timeseries` handlers (#797).
//!
//! Groups selected `(slice_idx, coord_val)` timesteps by physical temporal chunk `tz = slice_idx / T_c`
//! and streams `tz` slabs monotonically so each unique `(tz, ty, tx)` chunk is fetched and decoded at
//! most once, peak resident memory stays `O(T_c * active_spatial_chunks)`, and `?f=ndjson` /
//! `Accept: application/x-ndjson` responses stream per `tz` chunk via `StreamBody::with_ignore_rtt()`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use bytes::Bytes;
use cogzilla_proj::{CrsModel, normalize_geographic_lon};
use cogzilla_zarr::{
    ArrayMeta, SelectedVariable, TemporalChunkPlan, TrendUnit, ZarrCaps, ZarrError, ZarrGeo,
    ZarrStore, normalize_temporal_slices, resolve_geo, select_variable, stream_timeseries_chunks,
};
use futures_util::StreamExt;
use http_body_util::Full;
use hyper::header::{ACCESS_CONTROL_ALLOW_ORIGIN, CONTENT_TYPE, HeaderValue};
use hyper::{Response, StatusCode};
use serde_json::{Value, json};

use crate::engine::{EngineError, TileEngine};
use crate::stats::PolygonMask;
use crate::stats::point_batch::{PointResample, ZarrPointProjection, morton2d, normalize_batch_coords};
use crate::zonal::{StreamingZonalAcc, ZonalGeomKind};

use super::stats::{PreparedZarrZone, ZoneChunkSlot, resolve_eff_group};
use super::{
    ServerZarrStore, ZarrQuery, open_store_and_hierarchy, record_timeseries_slab_metrics,
    resolve_temporal_axis_and_slices, zarr_err_to_engine_err,
};

fn slice_time_label(labels: &HashMap<usize, Value>, slice_idx: usize) -> Value {
    labels
        .get(&slice_idx)
        .cloned()
        .unwrap_or_else(|| json!(slice_idx))
}

#[inline]
fn f64_to_json(v: f64) -> Value {
    if v.is_finite() {
        json!(v)
    } else {
        Value::Null
    }
}

fn build_timeseries_plan(
    sel_var: &SelectedVariable<'_>,
    q: &ZarrQuery,
    time_axis: usize,
    pinned: &[(usize, u64)],
    raw_slices: &[(usize, f64)],
) -> Result<Arc<TemporalChunkPlan>, ZarrError> {
    let temporal_slices = normalize_temporal_slices(raw_slices, TrendUnit::Step, None)?;
    let plan = TemporalChunkPlan::new(
        sel_var.meta,
        &sel_var.dims,
        time_axis,
        pinned,
        &temporal_slices,
        q.nodata.map(f64::from),
        q.unscale,
    )?;
    Ok(Arc::new(plan))
}

fn validate_timeseries_query(q: &ZarrQuery) -> Result<(), EngineError> {
    if q.temporal_op.is_some() {
        return Err(EngineError::BadRequest(
            "parameter 'temporal_op' is not supported on /zarr/timeseries (returns full per-timestep series)"
                .into(),
        ));
    }
    if q.trend_unit.is_some() {
        return Err(EngineError::BadRequest(
            "parameter 'trend_unit' is not supported on /zarr/timeseries".into(),
        ));
    }
    Ok(())
}

fn ndjson_stream_response<S>(byte_stream: S) -> super::super::Resp
where
    S: futures_util::Stream<Item = Result<Bytes, std::io::Error>> + Send + 'static,
{
    Response::builder()
        .status(StatusCode::OK)
        .header(CONTENT_TYPE, HeaderValue::from_static("application/x-ndjson"))
        .header(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"))
        .body(super::super::RespBody::Stream(
            super::super::StreamBody::new(byte_stream).with_ignore_rtt(),
        ))
        .unwrap()
}

fn json_full_response(val: &Value, content_type: &'static str) -> super::super::Resp {
    Response::builder()
        .status(StatusCode::OK)
        .header(CONTENT_TYPE, HeaderValue::from_static(content_type))
        .header(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"))
        .body(super::super::RespBody::Full(Full::new(Bytes::from(
            val.to_string(),
        ))))
        .unwrap()
}

/// `GET /zarr/timeseries/{lon},{lat}`
pub(super) async fn handle_get_timeseries_point(
    engine: &Arc<TileEngine>,
    q: &ZarrQuery,
    coords: &str,
    accept_hdr: Option<&str>,
) -> Result<super::super::Resp, EngineError> {
    validate_timeseries_query(q)?;
    let ndjson = super::super::statistics::wants_ndjson(accept_hdr, q.format.as_deref());
    let Some((xs, ys)) = coords.split_once(',') else {
        return Err(EngineError::BadRequest(format!(
            "expected /zarr/timeseries/{{lon}},{{lat}}, got {coords:?}"
        )));
    };
    let (Ok(px), Ok(py)) = (xs.trim().parse::<f64>(), ys.trim().parse::<f64>()) else {
        return Err(EngineError::BadRequest(format!(
            "invalid coordinates {coords:?}"
        )));
    };
    if !px.is_finite() || !py.is_finite() {
        return Err(EngineError::BadRequest(format!(
            "coordinates must be finite, got {coords:?}"
        )));
    }
    let mode = PointResample::from_mode(q.resample)?;

    let (store, hierarchy, _validator) = open_store_and_hierarchy(&engine.store, q)
        .await
        .map_err(zarr_err_to_engine_err)?;
    let eff_group = resolve_eff_group(&hierarchy, q);
    let sel_var = select_variable(&hierarchy, eff_group.as_deref(), q.variable.as_deref())
        .map_err(zarr_err_to_engine_err)?;
    let group = hierarchy
        .group(eff_group.as_deref())
        .map_err(zarr_err_to_engine_err)?;
    let geo = resolve_geo(&store, &group, sel_var.meta)
        .await
        .map_err(zarr_err_to_engine_err)?;
    let resolved = resolve_temporal_axis_and_slices(&store, &hierarchy, &group, &sel_var, q, false)
        .await
        .map_err(zarr_err_to_engine_err)?;

    let (norm_lon, lat) = if let Some(epsg) = q.coord_crs {
        let src_crs = CrsModel::from_epsg(epsg).map_err(|e| {
            EngineError::BadRequest(format!("unsupported coord_crs EPSG:{epsg}: {e}"))
        })?;
        let (lon, lat) = src_crs.to_lonlat_deg(px, py);
        (
            normalize_geographic_lon(lon).ok_or_else(|| {
                EngineError::NotFound(format!("longitude {px} out of range"))
            })?,
            lat,
        )
    } else {
        (
            normalize_geographic_lon(px).ok_or_else(|| {
                EngineError::NotFound(format!("longitude {px} out of range"))
            })?,
            py,
        )
    };

    let proj = ZarrPointProjection::new(sel_var.meta, sel_var.dims.x_axis, sel_var.dims.y_axis, &geo)
        .map_err(zarr_err_to_engine_err)?;
    let Some((col_f, row_f)) = proj.project_lonlat(norm_lon, lat) else {
        return Err(EngineError::NotFound(format!(
            "point ({px}, {py}) outside Zarr dataset bounds"
        )));
    };
    let mut touched_chunks = HashSet::new();
    if !proj.collect_stencil(col_f, row_f, mode, &mut touched_chunks) {
        return Err(EngineError::NotFound(format!(
            "point ({px}, {py}) outside Zarr dataset bounds"
        )));
    }

    let mut active_chunks: Vec<(u32, u32)> = touched_chunks.into_iter().collect();
    active_chunks.sort_unstable_by_key(|&(tx, ty)| (morton2d(tx, ty), ty, tx));
    let chunk_to_slot: HashMap<(u32, u32), usize> = active_chunks
        .iter()
        .enumerate()
        .map(|(i, &coord)| (coord, i))
        .collect();

    let plan = build_timeseries_plan(
        &sel_var,
        q,
        resolved.time_axis,
        &resolved.pinned,
        &resolved.raw_slices,
    )
    .map_err(zarr_err_to_engine_err)?;

    let caps = ZarrCaps::from_env();
    let store_arc: Arc<dyn ZarrStore> = Arc::new(store);
    let meta_arc = Arc::new(sel_var.meta.clone());
    let slab_stream = stream_timeseries_chunks(
        store_arc,
        sel_var.store_prefix.clone(),
        meta_arc,
        Arc::clone(&plan),
        active_chunks,
        16,
        &caps,
    )
    .map_err(zarr_err_to_engine_err)?;

    let labels = Arc::new(resolved.time_labels);
    let tw = proj.tile_w as i64;
    let th = proj.tile_h as i64;
    let coord_pair = [px, py];

    if ndjson {
        let byte_stream = slab_stream.map(move |res| {
            let slab = res.map_err(|e| std::io::Error::other(e.to_string()))?;
            record_timeseries_slab_metrics(&slab);
            let mut out = String::new();
            for sl in &slab.slices {
                let v = proj.eval_stencil_f64(col_f, row_f, mode, |gx, gy| {
                    let tx = (gx / tw) as u32;
                    let ty = (gy / th) as u32;
                    let Some(&slot) = chunk_to_slot.get(&(tx, ty)) else {
                        return f64::NAN;
                    };
                    let Some(bytes) = slab.chunks[slot].as_deref() else {
                        return f64::NAN;
                    };
                    plan.decode_sample(bytes, sl.lz, (gy % th) as usize, (gx % tw) as usize)
                });
                let line = json!({
                    "index": sl.slice_idx,
                    "time": slice_time_label(&labels, sl.slice_idx),
                    "coordinates": coord_pair,
                    "value": f64_to_json(v),
                });
                out.push_str(&line.to_string());
                out.push('\n');
            }
            Ok(Bytes::from(out))
        });
        return Ok(ndjson_stream_response(byte_stream));
    }

    let mut series = Vec::with_capacity(resolved.raw_slices.len());
    futures_util::pin_mut!(slab_stream);
    while let Some(res) = slab_stream.next().await {
        let slab = res.map_err(zarr_err_to_engine_err)?;
        record_timeseries_slab_metrics(&slab);
        for sl in &slab.slices {
            let v = proj.eval_stencil_f64(col_f, row_f, mode, |gx, gy| {
                let tx = (gx / tw) as u32;
                let ty = (gy / th) as u32;
                let Some(&slot) = chunk_to_slot.get(&(tx, ty)) else {
                    return f64::NAN;
                };
                let Some(bytes) = slab.chunks[slot].as_deref() else {
                    return f64::NAN;
                };
                plan.decode_sample(bytes, sl.lz, (gy % th) as usize, (gx % tw) as usize)
            });
            series.push(json!({
                "index": sl.slice_idx,
                "time": slice_time_label(&labels, sl.slice_idx),
                "value": f64_to_json(v),
            }));
        }
    }
    series.sort_by_key(|item| item["index"].as_u64().unwrap_or(0));

    let body = json!({
        "coordinates": coord_pair,
        "variable": sel_var.name,
        "dimension": resolved.time_dim_name,
        "band_names": ["b1"],
        "series": series,
    });
    Ok(json_full_response(&body, "application/json"))
}

fn is_points_geojson(val: &Value) -> bool {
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

/// `POST /zarr/timeseries`
pub(super) async fn handle_post_timeseries(
    engine: &Arc<TileEngine>,
    q: &ZarrQuery,
    accept_hdr: Option<&str>,
    body_bytes: Bytes,
) -> Result<super::super::Resp, EngineError> {
    validate_timeseries_query(q)?;
    let ndjson = super::super::statistics::wants_ndjson(accept_hdr, q.format.as_deref());
    if body_bytes.is_empty() {
        return Err(EngineError::BadRequest(
            "expected JSON body with GeoJSON Point/MultiPoint/Polygon/MultiPolygon/Feature/FeatureCollection or {\"coordinates\": [...]}"
                .into(),
        ));
    }
    let body_json: Value = serde_json::from_slice(&body_bytes)
        .map_err(|e| EngineError::BadRequest(format!("invalid JSON body: {e}")))?;

    let (store, hierarchy, _validator) = open_store_and_hierarchy(&engine.store, q)
        .await
        .map_err(zarr_err_to_engine_err)?;
    let eff_group = resolve_eff_group(&hierarchy, q);
    let sel_var = select_variable(&hierarchy, eff_group.as_deref(), q.variable.as_deref())
        .map_err(zarr_err_to_engine_err)?;
    let group = hierarchy
        .group(eff_group.as_deref())
        .map_err(zarr_err_to_engine_err)?;
    let geo = resolve_geo(&store, &group, sel_var.meta)
        .await
        .map_err(zarr_err_to_engine_err)?;
    let resolved = resolve_temporal_axis_and_slices(&store, &hierarchy, &group, &sel_var, q, false)
        .await
        .map_err(zarr_err_to_engine_err)?;

    let coord_crs_model = match q.coord_crs {
        Some(code) => Some(CrsModel::from_epsg(code).map_err(|e| {
            EngineError::BadRequest(format!("unsupported coord_crs EPSG:{code}: {e}"))
        })?),
        None => None,
    };

    let plan = build_timeseries_plan(
        &sel_var,
        q,
        resolved.time_axis,
        &resolved.pinned,
        &resolved.raw_slices,
    )
    .map_err(zarr_err_to_engine_err)?;

    if is_points_geojson(&body_json) {
        return handle_post_timeseries_points(
            store,
            &sel_var,
            &geo,
            q,
            coord_crs_model.as_ref(),
            plan,
            resolved.time_dim_name,
            resolved.time_labels,
            resolved.raw_slices.len(),
            &body_bytes,
            ndjson,
        )
        .await;
    }

    handle_post_timeseries_zones(
        store,
        &sel_var,
        &geo,
        q,
        coord_crs_model.as_ref(),
        plan,
        resolved.time_dim_name,
        resolved.time_labels,
        resolved.raw_slices.len(),
        body_json,
        ndjson,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn handle_post_timeseries_points(
    store: ServerZarrStore,
    sel_var: &SelectedVariable<'_>,
    geo: &ZarrGeo,
    q: &ZarrQuery,
    coord_crs_model: Option<&CrsModel>,
    plan: Arc<TemporalChunkPlan>,
    time_dim_name: String,
    time_labels: HashMap<usize, Value>,
    num_slices: usize,
    body_bytes: &[u8],
    ndjson: bool,
) -> Result<super::super::Resp, EngineError> {
    let mode = PointResample::from_mode(q.resample)?;
    let (raw_coords, body_crs) = super::super::analytics::parse_points_body(body_bytes)?;
    let cfg = crate::config::Config::global();
    let eff_crs = coord_crs_model.or(body_crs.as_ref());
    let lonlat_pts = normalize_batch_coords(&raw_coords, eff_crs, cfg.max_batch_points)?;

    let proj = ZarrPointProjection::new(sel_var.meta, sel_var.dims.x_axis, sel_var.dims.y_axis, geo)
        .map_err(zarr_err_to_engine_err)?;
    let mut pixel_coords: Vec<Option<(f64, f64)>> = Vec::with_capacity(lonlat_pts.len());
    let mut touched_chunks: HashSet<(u32, u32)> = HashSet::new();
    for &(norm_lon, lat) in &lonlat_pts {
        if let Some((col_f, row_f)) = proj.project_lonlat(norm_lon, lat)
            && proj.collect_stencil(col_f, row_f, mode, &mut touched_chunks)
        {
            pixel_coords.push(Some((col_f, row_f)));
        } else {
            pixel_coords.push(None);
        }
    }

    let mut active_chunks: Vec<(u32, u32)> = touched_chunks.into_iter().collect();
    active_chunks.sort_unstable_by_key(|&(tx, ty)| (morton2d(tx, ty), ty, tx));
    let chunk_to_slot: HashMap<(u32, u32), usize> = active_chunks
        .iter()
        .enumerate()
        .map(|(i, &coord)| (coord, i))
        .collect();

    let caps = ZarrCaps::from_env();
    let store_arc: Arc<dyn ZarrStore> = Arc::new(store);
    let meta_arc = Arc::new(sel_var.meta.clone());
    let slab_stream = stream_timeseries_chunks(
        store_arc,
        sel_var.store_prefix.clone(),
        meta_arc,
        Arc::clone(&plan),
        active_chunks,
        16,
        &caps,
    )
    .map_err(zarr_err_to_engine_err)?;

    let labels = Arc::new(time_labels);
    let tw = proj.tile_w as i64;
    let th = proj.tile_h as i64;
    let raw_coords = Arc::new(raw_coords);
    let pixel_coords = Arc::new(pixel_coords);

    if ndjson {
        let byte_stream = slab_stream.map(move |res| {
            let slab = res.map_err(|e| std::io::Error::other(e.to_string()))?;
            record_timeseries_slab_metrics(&slab);
            let mut out = String::new();
            for sl in &slab.slices {
                let mut row_vals = Vec::with_capacity(pixel_coords.len());
                for pc in pixel_coords.iter() {
                    let v = match *pc {
                        Some((col_f, row_f)) => proj.eval_stencil_f64(col_f, row_f, mode, |gx, gy| {
                            let tx = (gx / tw) as u32;
                            let ty = (gy / th) as u32;
                            let Some(&slot) = chunk_to_slot.get(&(tx, ty)) else {
                                return f64::NAN;
                            };
                            let Some(bytes) = slab.chunks[slot].as_deref() else {
                                return f64::NAN;
                            };
                            plan.decode_sample(bytes, sl.lz, (gy % th) as usize, (gx % tw) as usize)
                        }),
                        None => f64::NAN,
                    };
                    row_vals.push(f64_to_json(v));
                }
                let line = json!({
                    "index": sl.slice_idx,
                    "time": slice_time_label(&labels, sl.slice_idx),
                    "coordinates": raw_coords.as_ref(),
                    "values": row_vals,
                });
                out.push_str(&line.to_string());
                out.push('\n');
            }
            Ok(Bytes::from(out))
        });
        return Ok(ndjson_stream_response(byte_stream));
    }

    let mut series = Vec::with_capacity(num_slices);
    futures_util::pin_mut!(slab_stream);
    while let Some(res) = slab_stream.next().await {
        let slab = res.map_err(zarr_err_to_engine_err)?;
        record_timeseries_slab_metrics(&slab);
        for sl in &slab.slices {
            let mut row_vals = Vec::with_capacity(pixel_coords.len());
            for pc in pixel_coords.iter() {
                let v = match *pc {
                    Some((col_f, row_f)) => proj.eval_stencil_f64(col_f, row_f, mode, |gx, gy| {
                        let tx = (gx / tw) as u32;
                        let ty = (gy / th) as u32;
                        let Some(&slot) = chunk_to_slot.get(&(tx, ty)) else {
                            return f64::NAN;
                        };
                        let Some(bytes) = slab.chunks[slot].as_deref() else {
                            return f64::NAN;
                        };
                        plan.decode_sample(bytes, sl.lz, (gy % th) as usize, (gx % tw) as usize)
                    }),
                    None => f64::NAN,
                };
                row_vals.push(f64_to_json(v));
            }
            series.push(json!({
                "index": sl.slice_idx,
                "time": slice_time_label(&labels, sl.slice_idx),
                "values": row_vals,
            }));
        }
    }
    series.sort_by_key(|item| item["index"].as_u64().unwrap_or(0));

    let body = json!({
        "coordinates": raw_coords.as_ref(),
        "variable": sel_var.name,
        "dimension": time_dim_name,
        "band_names": ["b1"],
        "series": series,
    });
    Ok(json_full_response(&body, "application/json"))
}

struct PreparedFeatureSlots {
    geom_kind: ZonalGeomKind,
    /// `(slab_slot_idx, ZoneChunkSlot)`
    slots: Vec<(usize, ZoneChunkSlot)>,
    is_empty: bool,
}

fn prepare_feature_slots(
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
) -> Result<PreparedFeatureSlots, EngineError> {
    let (mask, _bbox) = PolygonMask::from_geojson_in_crs(geojson, coord_crs_model)?;
    let Some(zone) = PreparedZarrZone::prepare(meta, &sel_var.dims, geo, &mask, empty_if_outside)
        .map_err(zarr_err_to_engine_err)?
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

fn eval_zone_slice_stats(
    feat: &PreparedFeatureSlots,
    slab: &cogzilla_zarr::TimeseriesTzSlab,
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

#[allow(clippy::too_many_arguments)]
async fn handle_post_timeseries_zones(
    store: ServerZarrStore,
    sel_var: &SelectedVariable<'_>,
    geo: &ZarrGeo,
    q: &ZarrQuery,
    coord_crs_model: Option<&CrsModel>,
    plan: Arc<TemporalChunkPlan>,
    time_dim_name: String,
    time_labels: HashMap<usize, Value>,
    num_slices: usize,
    mut geojson: Value,
    ndjson: bool,
) -> Result<super::super::Resp, EngineError> {
    let tile_w = (plan.effective_chunk_shape[sel_var.dims.x_axis] as usize).max(1);
    let tile_h = (plan.effective_chunk_shape[sel_var.dims.y_axis] as usize).max(1);
    let is_fc = geojson.get("type").and_then(Value::as_str) == Some("FeatureCollection");

    let mut active_map: BTreeMap<(u32, u32), usize> = BTreeMap::new();
    let mut active_chunks: Vec<(u32, u32)> = Vec::new();
    let mut features_slots: Vec<PreparedFeatureSlots> = Vec::new();
    let mut fc_meta: Vec<(Option<Value>, Value)> = Vec::new();

    if is_fc {
        let feats = geojson
            .get("features")
            .and_then(Value::as_array)
            .ok_or_else(|| EngineError::BadRequest("GeoJSON FeatureCollection missing 'features'".into()))?;
        features_slots.reserve(feats.len());
        fc_meta.reserve(feats.len());
        for feat in feats {
            let prepared = prepare_feature_slots(
                sel_var.meta,
                sel_var,
                geo,
                feat,
                coord_crs_model,
                q.area_weighted,
                true,
                tile_w,
                tile_h,
                &mut active_map,
                &mut active_chunks,
            )?;
            features_slots.push(prepared);
            fc_meta.push((
                feat.get("id").cloned(),
                feat.get("properties").cloned().unwrap_or_else(|| json!({})),
            ));
        }
    } else {
        let prepared = prepare_feature_slots(
            sel_var.meta,
            sel_var,
            geo,
            &geojson,
            coord_crs_model,
            q.area_weighted,
            false,
            tile_w,
            tile_h,
            &mut active_map,
            &mut active_chunks,
        )?;
        features_slots.push(prepared);
    }

    let caps = ZarrCaps::from_env();
    let store_arc: Arc<dyn ZarrStore> = Arc::new(store);
    let meta_arc = Arc::new(sel_var.meta.clone());
    let slab_stream = stream_timeseries_chunks(
        store_arc,
        sel_var.store_prefix.clone(),
        meta_arc,
        Arc::clone(&plan),
        active_chunks,
        16,
        &caps,
    )
    .map_err(zarr_err_to_engine_err)?;

    let labels = Arc::new(time_labels);
    let var_name = sel_var.name.clone();
    let features_slots = Arc::new(features_slots);
    let fc_meta = Arc::new(fc_meta);

    if ndjson {
        let byte_stream = slab_stream.map(move |res| {
            let slab = res.map_err(|e| std::io::Error::other(e.to_string()))?;
            record_timeseries_slab_metrics(&slab);
            let mut acc = StreamingZonalAcc::new();
            let mut out = String::new();
            for sl in &slab.slices {
                let time_val = slice_time_label(&labels, sl.slice_idx);
                if is_fc {
                    for (fi, feat) in features_slots.iter().enumerate() {
                        let b1 = eval_zone_slice_stats(feat, &slab, &plan, sl.lz, &var_name, &mut acc);
                        let (ref id_opt, ref props) = fc_meta[fi];
                        let mut obj = serde_json::Map::new();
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
                        &slab,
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
            Ok(Bytes::from(out))
        });
        return Ok(ndjson_stream_response(byte_stream));
    }

    let mut per_feature_series: Vec<Vec<Value>> =
        vec![Vec::with_capacity(num_slices); features_slots.len()];
    let mut acc = StreamingZonalAcc::new();
    futures_util::pin_mut!(slab_stream);
    while let Some(res) = slab_stream.next().await {
        let slab = res.map_err(zarr_err_to_engine_err)?;
        record_timeseries_slab_metrics(&slab);
        for sl in &slab.slices {
            let time_val = slice_time_label(&labels, sl.slice_idx);
            for (fi, feat) in features_slots.iter().enumerate() {
                let b1 = eval_zone_slice_stats(feat, &slab, &plan, sl.lz, &var_name, &mut acc);
                per_feature_series[fi].push(json!({
                    "index": sl.slice_idx,
                    "time": time_val.clone(),
                    "statistics": { "b1": b1 },
                }));
            }
        }
    }
    for ts in &mut per_feature_series {
        ts.sort_by_key(|item| item["index"].as_u64().unwrap_or(0));
    }

    let out_geojson = if is_fc {
        if let Some(feats) = geojson.get_mut("features").and_then(Value::as_array_mut) {
            for (fi, feat) in feats.iter_mut().enumerate() {
                if let Some(obj) = feat.as_object_mut() {
                    if !q.return_geometry {
                        obj.insert("geometry".into(), Value::Null);
                    }
                    if !obj.get("properties").is_some_and(Value::is_object) {
                        obj.insert("properties".into(), json!({}));
                    }
                    let props = obj.get_mut("properties").unwrap().as_object_mut().unwrap();
                    props.insert("variable".into(), json!(var_name));
                    props.insert("dimension".into(), json!(time_dim_name));
                    props.insert(
                        "timeseries".into(),
                        Value::Array(std::mem::take(&mut per_feature_series[fi])),
                    );
                }
            }
        }
        geojson
    } else if geojson.get("type").and_then(Value::as_str) == Some("Feature") {
        if !q.return_geometry {
            geojson["geometry"] = Value::Null;
        }
        if !geojson.get("properties").is_some_and(Value::is_object) {
            geojson["properties"] = json!({});
        }
        let props = geojson["properties"].as_object_mut().unwrap();
        props.insert("variable".into(), json!(var_name));
        props.insert("dimension".into(), json!(time_dim_name));
        props.insert(
            "timeseries".into(),
            Value::Array(std::mem::take(&mut per_feature_series[0])),
        );
        geojson
    } else {
        let geom = if q.return_geometry {
            geojson
        } else {
            Value::Null
        };
        json!({
            "type": "Feature",
            "geometry": geom,
            "properties": {
                "variable": var_name,
                "dimension": time_dim_name,
                "timeseries": std::mem::take(&mut per_feature_series[0]),
            },
        })
    };

    Ok(json_full_response(&out_geojson, "application/geo+json"))
}
