//! Shared cloud-native zones (`?zones_url=` FlatGeobuf / GeoParquet), `return_geometry=false`,
//! and `Accept: application/x-ndjson` streaming orchestrator across `/cog`, `/stac`,
//! `/mosaicjson`, and `/zarr` `/*/statistics` routes (#731).

use std::collections::HashMap;
use std::sync::Arc;

use bytes::Bytes;
use cogzilla_io::zones::{ZoneCrsInfo, ZoneFeature, ZoneFeatureStream, ZoneSource};
use cogzilla_proj::CrsModel;
use futures_util::stream;
use hyper::header::{ACCESS_CONTROL_ALLOW_ORIGIN, CONTENT_TYPE, HeaderValue};
use hyper::{Response, StatusCode};

use crate::engine::{EngineError, TileEngine};
use crate::stats::{PolygonMask, zone_geometry_to_geojson, zone_value_to_json};

use super::{Resp, RespBody, StreamBody, fc_worker_count, parse_coord_crs_with_epsg};

/// Return `true` when the client requested Newline-Delimited JSON via `Accept` header
/// (`application/x-ndjson` or `application/ndjson`) or `?format=ndjson` / `?f=ndjson`.
pub(super) fn wants_ndjson(accept_header: Option<&str>, format_param: Option<&str>) -> bool {
    if format_param.is_some_and(|f| f.eq_ignore_ascii_case("ndjson")) {
        return true;
    }
    let Some(hdr) = accept_header else {
        return false;
    };
    hdr.split(',').any(|item| {
        let media = item.split(';').next().unwrap_or("").trim();
        media.eq_ignore_ascii_case("application/x-ndjson")
            || media.eq_ignore_ascii_case("application/ndjson")
    })
}

/// Reject ambiguous POST requests that provide both `?zones_url=` and a non-empty body.
pub(super) fn reject_zones_url_with_body(
    zones_url: Option<&str>,
    body: &[u8],
) -> Result<(), EngineError> {
    if zones_url.is_some() && !body.is_empty() {
        return Err(EngineError::BadRequest(
            "cannot specify both 'zones_url' query parameter and a POST GeoJSON body".into(),
        ));
    }
    Ok(())
}

/// Apply `return_geometry=false` or `Accept: application/x-ndjson` formatting to an existing
/// `POST /*/statistics` JSON result (`FeatureCollection` or single `Feature`).
pub(super) fn format_statistics_response(
    mut geojson: serde_json::Value,
    return_geometry: bool,
    ndjson: bool,
    x_assets: Option<&[String]>,
) -> Resp {
    let mut resp = if ndjson {
        let mut out = String::new();
        match geojson.get_mut("features").and_then(|v| v.as_array_mut()) {
            Some(feats) => {
                for feat in feats.drain(..) {
                    append_geojson_feature_ndjson(&mut out, feat, return_geometry);
                }
            }
            None => append_geojson_feature_ndjson(&mut out, geojson, return_geometry),
        }
        Response::builder()
            .status(StatusCode::OK)
            .header(CONTENT_TYPE, HeaderValue::from_static("application/x-ndjson"))
            .header(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"))
            .body(RespBody::Full(http_body_util::Full::new(Bytes::from(out))))
            .unwrap()
    } else {
        if !return_geometry {
            strip_geojson_geometry(&mut geojson);
        }
        Response::builder()
            .status(StatusCode::OK)
            .header(CONTENT_TYPE, HeaderValue::from_static("application/geo+json"))
            .header(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"))
            .body(RespBody::Full(http_body_util::Full::new(Bytes::from(
                geojson.to_string(),
            ))))
            .unwrap()
    };
    if let Some(assets) = x_assets {
        super::attach_x_assets(&mut resp, assets);
    }
    resp
}

fn strip_geojson_geometry(val: &mut serde_json::Value) {
    if let Some(feats) = val.get_mut("features").and_then(|v| v.as_array_mut()) {
        for f in feats {
            if let Some(obj) = f.as_object_mut() {
                obj.insert("geometry".into(), serde_json::Value::Null);
            }
        }
    } else if let Some(obj) = val.as_object_mut()
        && obj.contains_key("geometry")
    {
        obj.insert("geometry".into(), serde_json::Value::Null);
    }
}

fn append_geojson_feature_ndjson(
    out: &mut String,
    mut feat: serde_json::Value,
    return_geometry: bool,
) {
    let id = feat.get("id").cloned();
    let geom = if return_geometry {
        feat.get("geometry").cloned()
    } else {
        None
    };
    let mut stats = serde_json::Value::Null;
    let mut props_map = serde_json::Map::new();
    if let Some(props) = feat.get_mut("properties").and_then(|p| p.as_object_mut()) {
        if let Some(s) = props.remove("statistics") {
            stats = s;
        }
        props_map = std::mem::take(props);
    }
    let mut line = serde_json::Map::new();
    if let Some(id_val) = id
        && !id_val.is_null()
    {
        line.insert("id".into(), id_val);
    }
    if let Some(g) = geom {
        line.insert("geometry".into(), g);
    }
    line.insert("properties".into(), serde_json::Value::Object(props_map));
    line.insert("statistics".into(), stats);
    if let Ok(s) = serde_json::to_string(&serde_json::Value::Object(line)) {
        out.push_str(&s);
        out.push('\n');
    }
}

/// Intersect an optional dataset WGS84 footprint with an optional `?bbox=` (in `?bbox_crs=`,
/// defaulting to WGS84) query filter.
pub(super) fn intersect_dataset_and_query_bbox(
    dataset_wgs84_bounds: Option<[f64; 4]>,
    bbox_param: Option<[f64; 4]>,
    bbox_crs: Option<&CrsModel>,
) -> Result<Option<[f64; 4]>, EngineError> {
    let query_wgs = match bbox_param {
        Some(raw_bbox) => {
            let resolved = super::resolve_input_bbox(raw_bbox, bbox_crs)?;
            Some(super::bbox_to_wgs84(resolved, bbox_crs)?)
        }
        None => None,
    };
    Ok(match (dataset_wgs84_bounds, query_wgs) {
        (Some(ds), Some(qb)) => Some([
            ds[0].max(qb[0]),
            ds[1].max(qb[1]),
            ds[2].min(qb[2]),
            ds[3].min(qb[3]),
        ]),
        (Some(ds), None) => Some(ds),
        (None, Some(qb)) => Some(qb),
        (None, None) => None,
    })
}

/// Resolve the incoming zone coordinate CRS from optional explicit `?coord_crs=` (which takes
/// precedence) or FlatGeobuf / GeoParquet header metadata, plus the query bounding box in that CRS
/// for R-tree / GeoParquet RowGroup spatial pruning.
pub(super) fn resolve_zone_crs_and_bbox(
    explicit_coord_crs: Option<&CrsModel>,
    zone_crs: Option<&ZoneCrsInfo>,
    wgs84_bounds: Option<[f64; 4]>,
    zone_file_bbox: Option<[f64; 4]>,
) -> Result<(Option<CrsModel>, Option<[f64; 4]>), EngineError> {
    let effective_crs: Option<CrsModel> = if let Some(crs) = explicit_coord_crs {
        if crs.is_wgs84_degrees() {
            None
        } else {
            Some(crs.clone())
        }
    } else if let Some(info) = zone_crs {
        match info {
            ZoneCrsInfo::Fgb(meta) => resolve_fgb_meta_crs(meta)?,
            ZoneCrsInfo::GeoParquet(geo_crs) => resolve_geoparquet_crs(geo_crs)?,
        }
    } else {
        None
    };

    let query_bbox = wgs84_bounds.and_then(|wb| {
        if !wb.iter().all(|v| v.is_finite()) {
            return None;
        }
        if wb[2] < wb[0] || wb[3] < wb[1] {
            return Some([f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY]);
        }
        if effective_crs.is_none()
            && zone_crs.is_none()
            && zone_file_bbox
                .is_some_and(|fb| fb[0] < -360.0 || fb[2] > 360.0 || fb[1] < -90.0 || fb[3] > 90.0)
        {
            return None;
        }
        if (wb[2] - wb[0]) >= 359.0 {
            return None;
        }
        match effective_crs.as_ref() {
            None => Some([
                (wb[0] - 1e-6).max(-360.0),
                (wb[1] - 1e-6).max(-90.0),
                (wb[2] + 1e-6).min(360.0),
                (wb[3] + 1e-6).min(90.0),
            ]),
            Some(crs) => {
                // Sample a 5x5 grid over WGS84 bounds to capture projection curvature cleanly.
                let mut xmin = f64::INFINITY;
                let mut ymin = f64::INFINITY;
                let mut xmax = f64::NEG_INFINITY;
                let mut ymax = f64::NEG_INFINITY;
                for iy in 0..=4 {
                    let la = wb[1] + (wb[3] - wb[1]) * (iy as f64) / 4.0;
                    for ix in 0..=4 {
                        let lo = wb[0] + (wb[2] - wb[0]) * (ix as f64) / 4.0;
                        let (x, y) = crs.from_lonlat_deg(lo, la);
                        if !x.is_finite() || !y.is_finite() {
                            return None;
                        }
                        xmin = xmin.min(x);
                        ymin = ymin.min(y);
                        xmax = xmax.max(x);
                        ymax = ymax.max(y);
                    }
                }
                if !xmin.is_finite() || !ymin.is_finite() || xmax <= xmin || ymax <= ymin {
                    None
                } else {
                    let padx = (xmax - xmin) * 0.01;
                    let pady = (ymax - ymin) * 0.01;
                    Some([xmin - padx, ymin - pady, xmax + padx, ymax + pady])
                }
            }
        }
    });

    Ok((effective_crs, query_bbox))
}

fn resolve_geoparquet_crs(
    geo_crs: &cogzilla_parquet::GeoCrs,
) -> Result<Option<CrsModel>, EngineError> {
    if geo_crs.is_wgs84() {
        return Ok(None);
    }
    if let Some(auth) = geo_crs.authority.as_deref()
        && auth.eq_ignore_ascii_case("EPSG")
    {
        if let Some(code_i64) = geo_crs.code
            && let Ok(code) = u16::try_from(code_i64)
        {
            let model = CrsModel::from_epsg(code).map_err(|e| {
                EngineError::BadRequest(format!("unsupported GeoParquet CRS EPSG:{code}: {e}"))
            })?;
            return Ok(if model.is_wgs84_degrees() {
                None
            } else {
                Some(model)
            });
        }
        return Err(EngineError::BadRequest(format!(
            "unsupported GeoParquet CRS {:?}:{:?} (pass ?coord_crs=EPSG:<code>)",
            geo_crs.authority, geo_crs.code
        )));
    }
    if let Some(s) = geo_crs.raw.as_str() {
        if let Ok((model, _)) = parse_coord_crs_with_epsg(s) {
            return Ok(if model.is_wgs84_degrees() {
                None
            } else {
                Some(model)
            });
        }
        if let Ok(code) = s.trim().parse::<u16>() {
            let model = CrsModel::from_epsg(code).map_err(|e| {
                EngineError::BadRequest(format!("unsupported GeoParquet CRS '{s}': {e}"))
            })?;
            return Ok(if model.is_wgs84_degrees() {
                None
            } else {
                Some(model)
            });
        }
    }
    Err(EngineError::BadRequest(
        "GeoParquet contains CRS without a recognized EPSG code; pass ?coord_crs=EPSG:<code>".into(),
    ))
}

fn resolve_fgb_meta_crs(
    meta: &cogzilla_io::zones::ZoneCrsMeta,
) -> Result<Option<CrsModel>, EngineError> {
    let org_is_ogc = meta
        .org
        .as_deref()
        .is_some_and(|o| o.eq_ignore_ascii_case("OGC"));
    if org_is_ogc
        && (meta.code == 84
            || meta
                .name
                .as_deref()
                .is_some_and(|n| n.to_ascii_uppercase().contains("CRS 84") || n.to_ascii_uppercase().contains("CRS84"))
            || meta
                .code_string
                .as_deref()
                .is_some_and(|c| c.to_ascii_uppercase().contains("CRS84")))
    {
        return Ok(None);
    }
    if meta.code > 0 {
        if let Ok(code) = u16::try_from(meta.code) {
            let model = CrsModel::from_epsg(code).map_err(|e| {
                EngineError::BadRequest(format!(
                    "unsupported FlatGeobuf CRS EPSG:{code}: {e}"
                ))
            })?;
            return Ok(if model.is_wgs84_degrees() {
                None
            } else {
                Some(model)
            });
        }
        return Err(EngineError::BadRequest(format!(
            "unsupported FlatGeobuf CRS code {} (pass ?coord_crs=EPSG:<code>)",
            meta.code
        )));
    }
    if let Some(cs) = meta.code_string.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        if let Ok((model, _)) = parse_coord_crs_with_epsg(cs) {
            return Ok(if model.is_wgs84_degrees() {
                None
            } else {
                Some(model)
            });
        }
        if let Ok(code) = cs.parse::<u16>() {
            let model = CrsModel::from_epsg(code).map_err(|e| {
                EngineError::BadRequest(format!("unsupported FlatGeobuf CRS '{cs}': {e}"))
            })?;
            return Ok(if model.is_wgs84_degrees() {
                None
            } else {
                Some(model)
            });
        }
    }
    if let Some(wkt) = meta.wkt.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        if let Some(code) = extract_epsg_from_wkt(wkt) {
            let model = CrsModel::from_epsg(code).map_err(|e| {
                EngineError::BadRequest(format!(
                    "unsupported FlatGeobuf WKT CRS EPSG:{code}: {e}"
                ))
            })?;
            return Ok(if model.is_wgs84_degrees() {
                None
            } else {
                Some(model)
            });
        }
        return Err(EngineError::BadRequest(
            "FlatGeobuf contains WKT CRS without a recognized EPSG code; pass ?coord_crs=EPSG:<code>".into(),
        ));
    }
    Ok(None)
}

fn extract_epsg_from_wkt(wkt: &str) -> Option<u16> {
    // Check outer CRS `ID["EPSG",<code>]` (WKT2) or `AUTHORITY["EPSG","<code>"]` (WKT1) from tail.
    for pat in [r#"ID["EPSG","#, r#"AUTHORITY["EPSG","#] {
        if let Some(pos) = wkt.rfind(pat) {
            let rest = &wkt[pos + pat.len()..];
            let digits: String = rest
                .trim_start_matches(|c: char| c == '"' || c.is_ascii_whitespace())
                .chars()
                .take_while(|c| c.is_ascii_digit())
                .collect();
            if let Ok(code) = digits.parse::<u16>() {
                return Some(code);
            }
        }
    }
    None
}

struct ProcessedZone {
    id: serde_json::Value,
    properties: serde_json::Map<String, serde_json::Value>,
    geometry: Option<serde_json::Value>,
    statistics: serde_json::Value,
}

impl ProcessedZone {
    fn into_geojson_feature(mut self, return_geometry: bool) -> serde_json::Value {
        self.properties.insert("statistics".into(), self.statistics);
        let mut obj = serde_json::Map::new();
        obj.insert("type".into(), serde_json::Value::String("Feature".into()));
        if !self.id.is_null() {
            obj.insert("id".into(), self.id);
        }
        obj.insert(
            "geometry".into(),
            if return_geometry {
                self.geometry.unwrap_or(serde_json::Value::Null)
            } else {
                serde_json::Value::Null
            },
        );
        obj.insert("properties".into(), serde_json::Value::Object(self.properties));
        serde_json::Value::Object(obj)
    }

    fn append_ndjson_line(&self, out: &mut String, return_geometry: bool) {
        let mut line = serde_json::Map::new();
        if !self.id.is_null() {
            line.insert("id".into(), self.id.clone());
        }
        if return_geometry {
            line.insert(
                "geometry".into(),
                self.geometry.clone().unwrap_or(serde_json::Value::Null),
            );
        }
        line.insert(
            "properties".into(),
            serde_json::Value::Object(self.properties.clone()),
        );
        line.insert("statistics".into(), self.statistics.clone());
        if let Ok(s) = serde_json::to_string(&serde_json::Value::Object(line)) {
            out.push_str(&s);
            out.push('\n');
        }
    }
}

async fn process_zone_batch<F, Fut>(
    batch: Vec<ZoneFeature>,
    effective_crs: Option<&CrsModel>,
    return_geometry: bool,
    compute: &Arc<F>,
) -> Result<(Vec<ProcessedZone>, Vec<String>), EngineError>
where
    F: Fn(Arc<PolygonMask>, [f64; 4]) -> Fut + Send + Sync + 'static,
    Fut: std::future::Future<Output = Result<(serde_json::Value, Vec<String>), EngineError>>
        + Send
        + 'static,
{
    let n = batch.len();
    let mut prepped = Vec::with_capacity(n);
    let mut srid_cache: HashMap<u32, Option<CrsModel>> = HashMap::new();
    for (idx, zf) in batch.into_iter().enumerate() {
        let srid_crs: Option<&CrsModel> = if effective_crs.is_some() {
            effective_crs
        } else if let Some(srid) = zf.srid.filter(|&s| s > 0 && s != 4326) {
            if let std::collections::hash_map::Entry::Vacant(e) = srid_cache.entry(srid) {
                let resolved = if let Ok(code) = u16::try_from(srid) {
                    let model = CrsModel::from_epsg(code).map_err(|err| {
                        EngineError::BadRequest(format!(
                            "unsupported zone EWKB SRID EPSG:{code}: {err}"
                        ))
                    })?;
                    (!model.is_wgs84_degrees()).then_some(model)
                } else {
                    return Err(EngineError::BadRequest(format!(
                        "unsupported zone EWKB SRID {srid} (pass ?coord_crs=EPSG:<code>)"
                    )));
                };
                e.insert(resolved);
            }
            srid_cache.get(&srid).and_then(|o| o.as_ref())
        } else {
            None
        };
        let (mask, bbox) = PolygonMask::from_zone_geometry_in_crs(&zf.geometry, srid_crs)
            .map_err(|e| match EngineError::from(e) {
                EngineError::BadRequest(msg) => {
                    EngineError::BadRequest(format!("zone feature[{idx}]: {msg}"))
                }
                other => other,
            })?;
        let geom_json = if return_geometry {
            Some(zone_geometry_to_geojson(&zf.geometry, srid_crs))
        } else {
            None
        };
        let mut props_obj = serde_json::Map::new();
        for (k, v) in zf.properties {
            props_obj.insert(k, zone_value_to_json(&v));
        }
        let id_val = zf
            .id
            .as_ref()
            .map(zone_value_to_json)
            .unwrap_or(serde_json::Value::Null);
        prepped.push((Arc::new(mask), bbox, id_val, props_obj, geom_json));
    }

    let mut stats_slots: Vec<Option<(serde_json::Value, Vec<String>)>> = vec![None; n];
    if n <= 1 {
        for (idx, (mask, bbox, _, _, _)) in prepped.iter().enumerate() {
            let res = compute(mask.clone(), *bbox).await?;
            stats_slots[idx] = Some(res);
        }
    } else {
        let tasks: Arc<Vec<(Arc<PolygonMask>, [f64; 4])>> = Arc::new(
            prepped
                .iter()
                .map(|(m, b, _, _, _)| (m.clone(), *b))
                .collect(),
        );
        let next_idx = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let workers = fc_worker_count(n);
        let mut set = tokio::task::JoinSet::new();
        for _ in 0..workers {
            let tasks_c = tasks.clone();
            let next_c = next_idx.clone();
            let compute_c = compute.clone();
            set.spawn(async move {
                let mut local = Vec::new();
                loop {
                    let i = next_c.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i >= tasks_c.len() {
                        break;
                    }
                    let (ref mask, bbox) = tasks_c[i];
                    let res = compute_c(mask.clone(), bbox).await?;
                    local.push((i, res));
                }
                Ok::<_, EngineError>(local)
            });
        }
        while let Some(joined) = set.join_next().await {
            let worker_res = joined
                .map_err(|e| EngineError::BadRequest(format!("zone worker failed: {e}")))??;
            for (i, res) in worker_res {
                stats_slots[i] = Some(res);
            }
        }
    }

    let mut out = Vec::with_capacity(n);
    let mut x_assets = Vec::new();
    for (idx, (_, _, id, properties, geometry)) in prepped.into_iter().enumerate() {
        let (statistics, used) = stats_slots[idx].take().expect("all batch slots populated");
        if x_assets.is_empty() && !used.is_empty() {
            x_assets = used;
        }
        out.push(ProcessedZone {
            id,
            properties,
            geometry,
            statistics,
        });
    }
    Ok((out, x_assets))
}

struct NdjsonState<F> {
    first_chunk: Option<Bytes>,
    stream: ZoneFeatureStream,
    effective_crs: Option<CrsModel>,
    return_geometry: bool,
    compute: Arc<F>,
    finished: bool,
}

/// Read cloud-native zones from `?zones_url=` (FlatGeobuf `.fgb` with R-tree range pruning or
/// GeoParquet `.parquet` / `.geoparquet` with RowGroup/bbox pruning, returning `501 Not Implemented`
/// for native GeoArrow encodings) and compute zonal statistics across any route family, emitting
/// GeoJSON `FeatureCollection` or streamed `application/x-ndjson`.
#[allow(clippy::too_many_arguments)]
pub(super) async fn execute_zones_statistics<F, Fut>(
    engine: &Arc<TileEngine>,
    zones_url: &str,
    id_field: Option<&str>,
    columns: Option<&[String]>,
    return_geometry: bool,
    explicit_coord_crs: Option<&CrsModel>,
    dataset_wgs84_bounds: Option<[f64; 4]>,
    bbox_param: Option<[f64; 4]>,
    bbox_crs: Option<&CrsModel>,
    ndjson: bool,
    compute: F,
) -> Result<Resp, EngineError>
where
    F: Fn(Arc<PolygonMask>, [f64; 4]) -> Fut + Send + Sync + 'static,
    Fut: std::future::Future<Output = Result<(serde_json::Value, Vec<String>), EngineError>>
        + Send
        + 'static,
{
    let source = engine.store.open_source(zones_url)?;
    let max_bytes = crate::config::Config::global().max_zones_bytes as u64;
    let reader = ZoneSource::open(source, zones_url, max_bytes).await?;
    let intersected_wgs84 =
        intersect_dataset_and_query_bbox(dataset_wgs84_bounds, bbox_param, bbox_crs)?;
    let crs_info = reader.crs_info();
    let zone_file_bbox = reader.file_bbox();
    let (effective_crs, query_bbox) = resolve_zone_crs_and_bbox(
        explicit_coord_crs,
        crs_info.as_ref(),
        intersected_wgs84,
        zone_file_bbox,
    )?;
    let max_feats = super::max_statistics_features();
    let mut zone_stream = reader
        .prepare_query(query_bbox, id_field, columns, max_feats)
        .await?;
    let compute = Arc::new(compute);

    if ndjson {
        // Eagerly compute the first non-empty batch BEFORE committing `200 OK` headers so
        // schema/CRS/raster errors still return accurate 4xx/5xx status codes.
        let mut first_chunk: Option<Bytes> = None;
        let mut x_assets = Vec::new();
        while let Some(batch) = zone_stream.next_batch().await? {
            if batch.is_empty() {
                continue;
            }
            let (processed, used) =
                process_zone_batch(batch, effective_crs.as_ref(), return_geometry, &compute).await?;
            if x_assets.is_empty() && !used.is_empty() {
                x_assets = used;
            }
            let mut text = String::new();
            for pz in &processed {
                pz.append_ndjson_line(&mut text, return_geometry);
            }
            if !text.is_empty() {
                first_chunk = Some(Bytes::from(text));
                break;
            }
        }
        let state = NdjsonState {
            first_chunk,
            stream: zone_stream,
            effective_crs,
            return_geometry,
            compute,
            finished: false,
        };
        let chunk_stream = stream::unfold(state, |mut st| async move {
            if st.finished {
                return None;
            }
            if let Some(chunk) = st.first_chunk.take() {
                return Some((Ok(chunk), st));
            }
            loop {
                match st.stream.next_batch().await {
                    Ok(Some(batch)) => {
                        if batch.is_empty() {
                            continue;
                        }
                        match process_zone_batch(
                            batch,
                            st.effective_crs.as_ref(),
                            st.return_geometry,
                            &st.compute,
                        )
                        .await
                        {
                            Ok((processed, _)) => {
                                let mut text = String::new();
                                for pz in &processed {
                                    pz.append_ndjson_line(&mut text, st.return_geometry);
                                }
                                if !text.is_empty() {
                                    return Some((Ok(Bytes::from(text)), st));
                                }
                            }
                            Err(e) => {
                                st.finished = true;
                                return Some((Err(std::io::Error::other(e.to_string())), st));
                            }
                        }
                    }
                    Ok(None) => return None,
                    Err(e) => {
                        st.finished = true;
                        return Some((Err(std::io::Error::other(e.to_string())), st));
                    }
                }
            }
        });
        let mut resp = Response::builder()
            .status(StatusCode::OK)
            .header(CONTENT_TYPE, HeaderValue::from_static("application/x-ndjson"))
            .header(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"))
            .body(RespBody::Stream(StreamBody::new(chunk_stream)))
            .unwrap();
        super::attach_x_assets(&mut resp, &x_assets);
        Ok(resp)
    } else {
        let mut features = Vec::new();
        let mut x_assets = Vec::new();
        while let Some(batch) = zone_stream.next_batch().await? {
            if batch.is_empty() {
                continue;
            }
            let (processed, used) =
                process_zone_batch(batch, effective_crs.as_ref(), return_geometry, &compute).await?;
            if x_assets.is_empty() && !used.is_empty() {
                x_assets = used;
            }
            for pz in processed {
                features.push(pz.into_geojson_feature(return_geometry));
            }
        }
        let fc = serde_json::json!({
            "type": "FeatureCollection",
            "features": features,
        });
        let mut resp = Response::builder()
            .status(StatusCode::OK)
            .header(CONTENT_TYPE, HeaderValue::from_static("application/geo+json"))
            .header(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"))
            .body(RespBody::Full(http_body_util::Full::new(Bytes::from(
                fc.to_string(),
            ))))
            .unwrap();
        super::attach_x_assets(&mut resp, &x_assets);
        Ok(resp)
    }
}
