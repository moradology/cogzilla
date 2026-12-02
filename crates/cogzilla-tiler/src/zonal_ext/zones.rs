//! Cloud-native zone stream statistics execution (`zones_url` -> GeoJSON or NDJSON stream).

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_proj::CrsModel;
use cogzilla_zonal::polygon::PolygonMask;
use cogzilla_zonal::zones::ZoneFeatureStream;
use futures_util::stream::{self, Stream};

use crate::error::TilerError;
use crate::plan::dims::resolve_input_bbox;
use crate::zonal_ext::{
    ZoneStreamOptions, intersect_wgs84_bounds, open_zone_stream, process_zone_batch,
};

/// Intersect an optional dataset WGS84 footprint with an optional `?bbox=` (in `?bbox_crs=`,
/// defaulting to WGS84) query filter.
pub fn intersect_dataset_and_query_bbox(
    dataset_wgs84_bounds: Option<[f64; 4]>,
    bbox_param: Option<[f64; 4]>,
    bbox_crs: Option<&CrsModel>,
) -> Result<Option<[f64; 4]>, TilerError> {
    let query_wgs = match bbox_param {
        Some(raw_bbox) => {
            let resolved = resolve_input_bbox(raw_bbox, bbox_crs)?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_io::MemoryByteStore;

    #[test]
    fn intersect_dataset_and_query_bbox_handles_wgs84_projected_and_none() {
        let ds = Some([-10.0, 40.0, -9.0, 41.0]);
        assert_eq!(intersect_dataset_and_query_bbox(ds, None, None).unwrap(), ds);
        assert_eq!(intersect_dataset_and_query_bbox(None, None, None).unwrap(), None);

        let wgs = intersect_dataset_and_query_bbox(ds, Some([-9.5, 40.2, -8.5, 40.8]), None).unwrap();
        assert_eq!(wgs, Some([-9.5, 40.2, -9.0, 40.8]));

        // Projected EPSG:3857 query bbox reprojects to WGS84 and intersects
        let (x0, y0) = cogzilla_proj::mercator::lonlat_deg_to_mercator(-9.8, 40.1);
        let (x1, y1) = cogzilla_proj::mercator::lonlat_deg_to_mercator(-9.2, 40.9);
        let proj = intersect_dataset_and_query_bbox(
            ds,
            Some([x0, y0, x1, y1]),
            Some(&CrsModel::Epsg3857),
        )
        .unwrap()
        .unwrap();
        assert!((proj[0] - (-9.8)).abs() < 1e-3);
        assert!((proj[2] - (-9.2)).abs() < 1e-3);
    }

    #[tokio::test]
    async fn execute_zones_statistics_core_rejects_non_fgb_parquet_and_formats_debug() {
        let store = MemoryByteStore::new();
        store.insert("mem://not_zones.bin", b"not-fgb-or-parquet".to_vec());
        let opts = ZoneStreamOptions::default();
        let compute = Arc::new(|_pm: Arc<PolygonMask>, _bbox: [f64; 4]| async move {
            Ok::<_, TilerError>((serde_json::json!({"b1": {"mean": 7.0}}), vec![]))
        });

        let err = execute_zones_statistics_core(store, "mem://not_zones.bin", &opts, false, compute)
            .await
            .unwrap_err();
        assert!(format!("{err:?}").contains("FlatGeobuf") || format!("{err:?}").contains("GeoParquet"));

        let geo = ZonesStatsOutput::GeoJson {
            body: Bytes::from_static(b"{}"),
            x_assets: vec!["mem://r.tif".into()],
        };
        let dbg_geo = format!("{geo:?}");
        assert!(dbg_geo.contains("GeoJson") && dbg_geo.contains("body_len: 2"));

        let nd = ZonesStatsOutput::NdjsonStream {
            stream: Box::pin(stream::empty()),
            x_assets: vec!["mem://r.tif".into()],
        };
        let dbg_nd = format!("{nd:?}");
        assert!(dbg_nd.contains("NdjsonStream") && dbg_nd.contains("mem://r.tif"));
    }
}
