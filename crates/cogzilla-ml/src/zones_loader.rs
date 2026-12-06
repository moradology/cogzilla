//! Unified vector feature loader supporting GeoParquet, FlatGeobuf, and GeoJSON / GeoJSONSeq
//! for `--aoi` intersection and on-the-fly `burn_zones_to_grid` label rasterization.

use cogzilla_tiler::parquet::GeoCrsState;
use cogzilla_tiler::zones::{
    ZoneCrsInfo, ZoneFeature, ZoneGeometry, ZoneSource, geojson_str_to_zone_features,
    geojson_value_to_zone_features,
};
use cogzilla_tiler::{ByteStore, CrsModel, extract_geojson_crs};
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
    load_zones(store, uri, |_| Ok(query_bbox), attribute).await
}

/// Sample queries use WGS84, while both the spatial index and geometry use the layer CRS.
pub(crate) async fn load_wgs84_zones<S: ByteStore + Clone>(
    store: S,
    uri: &str,
    bbox: Option<[f64; 4]>,
) -> Result<(Vec<ZoneFeature>, CrsModel), MlError> {
    load_zones(store, uri, |crs| bbox.map(|bb| wgs84_bbox_to_crs(crs, bb)).transpose(), None).await
}

pub(crate) fn wgs84_bbox_to_crs(crs: &CrsModel, bb: [f64; 4]) -> Result<[f64; 4], MlError> {
    if crs.is_wgs84_degrees() {
        return Ok(bb);
    }
    CrsModel::Geographic
        .transform_bbox(crs, bb)
        .ok_or_else(|| MlError::InvalidArgument(format!("cannot project WGS84 bounds {bb:?}")))
}

async fn load_zones<S: ByteStore + Clone>(
    store: S,
    uri: &str,
    query: impl FnOnce(&CrsModel) -> Result<Option<[f64; 4]>, MlError>,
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
        return parse_geojson_with_query(text, query);
    }

    let source = ZoneSource::open_with_store(store, uri, DEFAULT_MAX_ZONES_BYTES).await?;
    let crs = resolve_zone_crs(source.crs_info().as_ref())?;
    let query_bbox = query(&crs)?;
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

fn resolve_zone_crs(info: Option<&ZoneCrsInfo>) -> Result<CrsModel, MlError> {
    if let Some(ci) = info {
        match ci {
            ZoneCrsInfo::Fgb(meta) => {
                if meta.code > 0
                    && meta.code <= i32::from(u16::MAX)
                    && let Ok(crs) = CrsModel::from_epsg(meta.code as u16)
                {
                    return Ok(crs);
                }
            }
            ZoneCrsInfo::GeoParquet(GeoCrsState::DefaultCrs84) => {
                return Ok(CrsModel::from_epsg(4326).expect("EPSG:4326"));
            }
            ZoneCrsInfo::GeoParquet(GeoCrsState::Unknown) => {
                return Err(MlError::InvalidArgument(
                    "GeoParquet geometry column declares an unknown CRS (\"crs\": null); declare a CRS in metadata"
                        .into(),
                ));
            }
            ZoneCrsInfo::GeoParquet(GeoCrsState::Declared(gc)) => {
                if let Some(code) = gc.code
                    && code > 0
                    && code <= i64::from(u16::MAX)
                    && let Ok(crs) = CrsModel::from_epsg(code as u16)
                {
                    return Ok(crs);
                }
                if gc.is_wgs84() {
                    return Ok(CrsModel::from_epsg(4326).expect("EPSG:4326"));
                }
            }
        }
    }
    Ok(CrsModel::from_epsg(4326).expect("EPSG:4326"))
}

/// Parse GeoJSON (`FeatureCollection`, `Feature`, or `Geometry`) or GeoJSONSeq (RFC 8142).
pub fn parse_geojson_features(
    text: &str,
    query_bbox: Option<[f64; 4]>,
) -> Result<(Vec<ZoneFeature>, CrsModel), MlError> {
    parse_geojson_with_query(text, |_| Ok(query_bbox))
}

fn parse_geojson_with_query(
    text: &str,
    query: impl FnOnce(&CrsModel) -> Result<Option<[f64; 4]>, MlError>,
) -> Result<(Vec<ZoneFeature>, CrsModel), MlError> {
    let default_crs = CrsModel::from_epsg(4326).expect("EPSG:4326");
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Ok((Vec::new(), default_crs));
    }

    let (mut out, crs) = if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
        let crs = extract_geojson_crs(&val)
            .map_err(|e| MlError::InvalidArgument(e.to_string()))?
            .unwrap_or(default_crs);
        (geojson_value_to_zone_features(&val)?, crs)
    } else {
        (geojson_str_to_zone_features(trimmed, None)?, default_crs)
    };
    let query_bbox = query(&crs)?;
    out.retain(|f| {
        !matches!(f.geometry, ZoneGeometry::Null)
            && match (query_bbox, f.geometry.bbox()) {
                (Some(qb), Some(gb)) => bboxes_intersect(gb, qb),
                _ => true,
            }
    });
    Ok((out, crs))
}

pub use cogzilla_tiler::bboxes_intersect;

#[cfg(test)]
mod tests;
