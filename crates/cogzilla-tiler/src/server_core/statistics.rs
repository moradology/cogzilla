//! Pure GeoJSON / NDJSON statistics formatting and cloud-native zone stream execution.

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_io::zones::ZoneFeatureStream;
use cogzilla_proj::CrsModel;
use cogzilla_zonal::polygon::PolygonMask;
use futures_util::stream::{self, Stream};

use crate::error::TilerError;
use crate::zonal_ext::{
    ZoneStreamOptions, intersect_wgs84_bounds, open_zone_stream, process_zone_batch,
};

/// Return `true` when the client requested Newline-Delimited JSON via `Accept` header
/// (`application/x-ndjson` or `application/ndjson`) or `?format=ndjson` / `?f=ndjson`.
pub fn wants_ndjson(accept_header: Option<&str>, format_param: Option<&str>) -> bool {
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
pub fn reject_zones_url_with_body(
    zones_url: Option<&str>,
    body: &[u8],
) -> Result<(), TilerError> {
    if zones_url.is_some() && !body.is_empty() {
        return Err(TilerError::BadRequest(
            "cannot specify both 'zones_url' query parameter and a POST GeoJSON body".into(),
        ));
    }
    Ok(())
}

/// Format an existing `POST /*/statistics` GeoJSON value (`FeatureCollection` or single `Feature`)
/// into `(body_bytes, content_type)` honoring `return_geometry` and `ndjson`.
pub fn format_statistics_payload(
    mut geojson: serde_json::Value,
    return_geometry: bool,
    ndjson: bool,
) -> (Bytes, &'static str) {
    if ndjson {
        let mut out = String::new();
        match geojson.get_mut("features").and_then(|v| v.as_array_mut()) {
            Some(feats) => {
                for feat in feats.drain(..) {
                    append_geojson_feature_ndjson(&mut out, feat, return_geometry);
                }
            }
            None => append_geojson_feature_ndjson(&mut out, geojson, return_geometry),
        }
        (Bytes::from(out), "application/x-ndjson")
    } else {
        if !return_geometry {
            strip_geojson_geometry(&mut geojson);
        }
        (Bytes::from(geojson.to_string()), "application/geo+json")
    }
}

pub fn strip_geojson_geometry(val: &mut serde_json::Value) {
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

pub fn append_geojson_feature_ndjson(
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
pub fn intersect_dataset_and_query_bbox(
    dataset_wgs84_bounds: Option<[f64; 4]>,
    bbox_param: Option<[f64; 4]>,
    bbox_crs: Option<&CrsModel>,
) -> Result<Option<[f64; 4]>, TilerError> {
    let query_wgs = match bbox_param {
        Some(raw_bbox) => {
            let resolved = super::parsing::resolve_input_bbox(raw_bbox, bbox_crs)?;
            Some(crate::geo::bbox_to_wgs84(resolved, bbox_crs)?)
        }
        None => None,
    };
    Ok(intersect_wgs84_bounds(dataset_wgs84_bounds, query_wgs))
}

#[cfg(not(target_arch = "wasm32"))]
pub type BoxChunkStream =
    std::pin::Pin<Box<dyn Stream<Item = Result<Bytes, std::io::Error>> + Send>>;

#[cfg(target_arch = "wasm32")]
pub type BoxChunkStream = std::pin::Pin<Box<dyn Stream<Item = Result<Bytes, std::io::Error>>>>;

/// Outcome of executing a `zones_url` statistics request: either a buffered GeoJSON
/// `FeatureCollection` or a live chunked NDJSON byte stream, plus `x_assets`.
pub enum ZonesStatsOutput {
    GeoJson {
        body: Bytes,
        x_assets: Vec<String>,
    },
    NdjsonStream {
        stream: BoxChunkStream,
        x_assets: Vec<String>,
    },
}

impl std::fmt::Debug for ZonesStatsOutput {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::GeoJson { body, x_assets } => f
                .debug_struct("GeoJson")
                .field("body_len", &body.len())
                .field("x_assets", x_assets)
                .finish(),
            Self::NdjsonStream { x_assets, .. } => f
                .debug_struct("NdjsonStream")
                .field("x_assets", x_assets)
                .finish_non_exhaustive(),
        }
    }
}

struct NdjsonState<S: cogzilla_io::ByteStore, F> {
    first_chunk: Option<Bytes>,
    stream: ZoneFeatureStream<S>,
    effective_crs: Option<CrsModel>,
    return_geometry: bool,
    max_workers: usize,
    compute: Arc<F>,
    finished: bool,
}

/// Read cloud-native zones from `source` (`zones_url`) and compute zonal statistics,
/// returning either a buffered GeoJSON `FeatureCollection` or a streamed NDJSON byte stream.
pub async fn execute_zones_statistics_core<S, F, Fut>(
    source: S,
    zones_url: &str,
    stream_opts: &ZoneStreamOptions,
    ndjson: bool,
    compute: Arc<F>,
) -> Result<ZonesStatsOutput, TilerError>
where
    S: cogzilla_io::ByteStore + Send + Sync + 'static,
    F: Fn(Arc<PolygonMask>, [f64; 4]) -> Fut + Send + Sync + 'static,
    Fut: std::future::Future<Output = Result<(serde_json::Value, Vec<String>), TilerError>>
        + Send
        + 'static,
{
    let (mut zone_stream, effective_crs) = open_zone_stream(source, zones_url, stream_opts).await?;
    let return_geometry = stream_opts.return_geometry;
    let max_workers = stream_opts.max_workers;

    if ndjson {
        let mut first_chunk: Option<Bytes> = None;
        let mut x_assets = Vec::new();
        while let Some(batch) = zone_stream.next_batch().await? {
            if batch.is_empty() {
                continue;
            }
            let (processed, used) = process_zone_batch(
                batch,
                effective_crs.as_ref(),
                return_geometry,
                max_workers,
                &compute,
            )
            .await?;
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
            max_workers,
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
                            st.max_workers,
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
        Ok(ZonesStatsOutput::NdjsonStream {
            stream: Box::pin(chunk_stream),
            x_assets,
        })
    } else {
        let mut features = Vec::new();
        let mut x_assets = Vec::new();
        while let Some(batch) = zone_stream.next_batch().await? {
            if batch.is_empty() {
                continue;
            }
            let (processed, used) = process_zone_batch(
                batch,
                effective_crs.as_ref(),
                return_geometry,
                max_workers,
                &compute,
            )
            .await?;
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
        Ok(ZonesStatsOutput::GeoJson {
            body: Bytes::from(fc.to_string()),
            x_assets,
        })
    }
}
