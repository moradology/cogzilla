//! Unified vector feature loader supporting GeoParquet, FlatGeobuf, and GeoJSON / GeoJSONSeq
//! for `--aoi` intersection and on-the-fly `burn_zones_to_grid` label rasterization.

use std::collections::BTreeMap;

use cogzilla_io::zones::{ZoneCrsInfo, ZoneFeature, ZoneGeometry, ZoneSource, ZoneValue};
use cogzilla_io::ByteStore;
use cogzilla_proj::CrsModel;
use serde_json::Value;

use crate::MlError;

const DEFAULT_MAX_ZONES_BYTES: u64 = 512 * 1024 * 1024;
const DEFAULT_MAX_FEATURES: usize = 500_000;

/// Load vector features and their CRS from a GeoParquet, FlatGeobuf, or GeoJSON/GeoJSONSeq URI.
pub async fn load_zone_features<S: ByteStore + Clone>(
    store: S,
    uri: &str,
    query_bbox: Option<[f64; 4]>,
    attribute: Option<&str>,
) -> Result<(Vec<ZoneFeature>, CrsModel), MlError> {
    let lower = uri
        .split(['?', '#'])
        .next()
        .unwrap_or(uri)
        .to_ascii_lowercase();
    if lower.ends_with(".geojson") || lower.ends_with(".json") || lower.ends_with(".geojsonl") {
        let rr = store.get_range(uri, 0, DEFAULT_MAX_ZONES_BYTES).await?;
        let text = std::str::from_utf8(&rr.bytes).map_err(|e| {
            MlError::InvalidArgument(format!("GeoJSON {uri:?} is not valid UTF-8: {e}"))
        })?;
        return parse_geojson_features(text, query_bbox);
    }

    let source = ZoneSource::open_with_store(store, uri, DEFAULT_MAX_ZONES_BYTES).await?;
    let crs = resolve_zone_crs(source.crs_info().as_ref());
    let cols: Option<Vec<String>> = attribute.map(|a| vec![a.to_string()]);
    let mut stream = source
        .prepare_query(query_bbox, None, cols.as_deref(), DEFAULT_MAX_FEATURES)
        .await?;
    let mut features = Vec::new();
    while let Some(batch) = stream.next_batch().await? {
        features.extend(batch);
    }
    Ok((features, crs))
}

fn resolve_zone_crs(info: Option<&ZoneCrsInfo>) -> CrsModel {
    if let Some(ci) = info {
        match ci {
            ZoneCrsInfo::Fgb(meta) => {
                if meta.code > 0
                    && meta.code <= i32::from(u16::MAX)
                    && let Ok(crs) = CrsModel::from_epsg(meta.code as u16)
                {
                    return crs;
                }
            }
            ZoneCrsInfo::GeoParquet(gc) => {
                if let Some(code) = gc.code
                    && code > 0
                    && code <= i64::from(u16::MAX)
                    && let Ok(crs) = CrsModel::from_epsg(code as u16)
                {
                    return crs;
                }
                if gc.is_wgs84() {
                    return CrsModel::from_epsg(4326).expect("EPSG:4326");
                }
            }
        }
    }
    CrsModel::from_epsg(4326).expect("EPSG:4326")
}

/// Parse GeoJSON (`FeatureCollection`, `Feature`, or `Geometry`) or GeoJSONSeq (RFC 8142).
pub fn parse_geojson_features(
    text: &str,
    query_bbox: Option<[f64; 4]>,
) -> Result<(Vec<ZoneFeature>, CrsModel), MlError> {
    let crs = CrsModel::from_epsg(4326).expect("EPSG:4326");
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Ok((Vec::new(), crs));
    }

    let mut out = Vec::new();
    if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
        collect_geojson_value(&val, &mut out, query_bbox)?;
    } else {
        // GeoJSONSeq / NDJSON
        for line in trimmed.lines() {
            let l = line.trim().trim_start_matches('\u{001e}');
            if l.is_empty() {
                continue;
            }
            let val: Value = serde_json::from_str(l)?;
            collect_geojson_value(&val, &mut out, query_bbox)?;
        }
    }
    Ok((out, crs))
}

fn collect_geojson_value(
    val: &Value,
    out: &mut Vec<ZoneFeature>,
    query_bbox: Option<[f64; 4]>,
) -> Result<(), MlError> {
    let kind = val.get("type").and_then(Value::as_str).unwrap_or("");
    match kind {
        "FeatureCollection" => {
            if let Some(arr) = val.get("features").and_then(Value::as_array) {
                for f in arr {
                    collect_geojson_value(f, out, query_bbox)?;
                }
            }
        }
        "Feature" => {
            let Some(geom_val) = val.get("geometry") else {
                return Ok(());
            };
            if geom_val.is_null() {
                return Ok(());
            }
            let Some(geom) = parse_geojson_geometry(geom_val) else {
                return Ok(());
            };
            if let Some(qb) = query_bbox
                && let Some(gb) = geom.bbox()
                && !bboxes_intersect(gb, qb)
            {
                return Ok(());
            }
            let mut props = BTreeMap::new();
            if let Some(obj) = val.get("properties").and_then(Value::as_object) {
                for (k, v) in obj {
                    props.insert(k.clone(), json_to_zone_value(v));
                }
            }
            let id = val.get("id").map(json_to_zone_value);
            out.push(ZoneFeature {
                id,
                properties: props,
                geometry: geom,
                srid: Some(4326),
            });
        }
        _ => {
            if let Some(geom) = parse_geojson_geometry(val) {
                if let Some(qb) = query_bbox
                    && let Some(gb) = geom.bbox()
                    && !bboxes_intersect(gb, qb)
                {
                    return Ok(());
                }
                out.push(ZoneFeature {
                    id: Some(ZoneValue::UInt(out.len() as u64)),
                    properties: BTreeMap::new(),
                    geometry: geom,
                    srid: Some(4326),
                });
            }
        }
    }
    Ok(())
}

fn parse_geojson_geometry(v: &Value) -> Option<ZoneGeometry> {
    let ty = v.get("type")?.as_str()?;
    let coords = v.get("coordinates")?;
    match ty {
        "Point" => {
            let a = coords.as_array()?;
            Some(ZoneGeometry::Point([a.first()?.as_f64()?, a.get(1)?.as_f64()?]))
        }
        "Polygon" => Some(ZoneGeometry::Polygon(parse_rings(coords)?)),
        "MultiPolygon" => {
            let arr = coords.as_array()?;
            let mut polys = Vec::with_capacity(arr.len());
            for p in arr {
                polys.push(parse_rings(p)?);
            }
            Some(ZoneGeometry::MultiPolygon(polys))
        }
        _ => None,
    }
}

fn parse_rings(v: &Value) -> Option<Vec<Vec<[f64; 2]>>> {
    let arr = v.as_array()?;
    let mut rings = Vec::with_capacity(arr.len());
    for r in arr {
        let pts_arr = r.as_array()?;
        let mut ring = Vec::with_capacity(pts_arr.len());
        for pt in pts_arr {
            let p = pt.as_array()?;
            ring.push([p.first()?.as_f64()?, p.get(1)?.as_f64()?]);
        }
        rings.push(ring);
    }
    Some(rings)
}

fn json_to_zone_value(v: &Value) -> ZoneValue {
    match v {
        Value::Null => ZoneValue::Null,
        Value::Bool(b) => ZoneValue::Bool(*b),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                ZoneValue::Int(i)
            } else if let Some(u) = n.as_u64() {
                ZoneValue::UInt(u)
            } else {
                ZoneValue::Float(n.as_f64().unwrap_or(0.0))
            }
        }
        Value::String(s) => ZoneValue::String(s.clone()),
        other => ZoneValue::String(other.to_string()),
    }
}

#[inline]
pub fn bboxes_intersect(a: [f64; 4], b: [f64; 4]) -> bool {
    a[0] <= b[2] && a[2] >= b[0] && a[1] <= b[3] && a[3] >= b[1]
}
