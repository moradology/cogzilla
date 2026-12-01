//! `/pmtiles/*` cloud-native Raster & Terrain PMTiles v3 HTTP router.
//!
//! Archive opening, directory caching, tile decoding, 3×3 neighbor halo assembly, and
//! kernel/GPU rendering live in `cogzilla_tiler::pmtiles`. This module handles HTTP routing,
//! query/header parsing, ETag caching, and response encoding.

use bytes::Bytes;
use cogzilla_tiler::deps::kernel::{OutputFormat, wrap_raw_f32_as_npy_with_mask};
use cogzilla_tiler::TilerError;
use hyper::StatusCode;

use super::html::append_vary_accept;
use crate::http::array_resolve::{finalize_image_output, geotiff_stage_options};
use crate::http::format::GEOTIFF_CONTENT_TYPE;
use crate::http::query::ParsedQuery;

pub(crate) use cogzilla_tiler::pmtiles::{clear_pmtiles_cache, pmtiles_stats_json};

// ============================================================================
// Semantic Error Mapping
// ============================================================================

fn pmtiles_error_to_response(err: &TilerError) -> super::Resp {
    let mut r = match err {
        TilerError::Shared(inner) => return pmtiles_error_to_response(inner),
        TilerError::RequestTimeout(msg) => {
            crate::http::responses::json_error_resp(StatusCode::GATEWAY_TIMEOUT, msg)
        }
        _ => crate::http::responses::error_to_http_response(err),
    };
    if r.status() == StatusCode::NOT_IMPLEMENTED {
        append_vary_accept(r.headers_mut());
    }
    r
}

fn finalize_pmtiles_output(
    raw_bytes: Bytes,
    content_type: &'static str,
    eff_fmt: OutputFormat,
    out_dim: u32,
    bbox_3857: [f64; 4],
    pq: &ParsedQuery,
) -> Bytes {
    if content_type != GEOTIFF_CONTENT_TYPE
        && matches!(eff_fmt, OutputFormat::Npy)
        && !raw_bytes.starts_with(b"\x93NUMPY")
    {
        let n_px = (out_dim as usize).saturating_mul(out_dim as usize).max(1);
        let bands = (raw_bytes.len() / (n_px * 4)).max(1);
        return wrap_raw_f32_as_npy_with_mask(raw_bytes, bands, out_dim, out_dim, pq.return_mask);
    }
    finalize_image_output(
        raw_bytes,
        content_type,
        eff_fmt,
        false,
        out_dim,
        out_dim,
        bbox_3857,
        3857,
        pq.jpeg_quality,
        pq.return_mask,
        geotiff_stage_options(pq, eff_fmt, content_type, false),
    )
    .0
}

mod routes;
pub(super) use self::routes::handle;

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_tiler::deps::io::IoError;
    use hyper::header::VARY;

    #[test]
    fn pmtiles_error_to_response_preserves_lossless_io_and_tiler_statuses() {
        let cases: Vec<(TilerError, StatusCode, bool)> = vec![
            (
                TilerError::Io(IoError::Fs(std::io::Error::new(
                    std::io::ErrorKind::TimedOut,
                    "upstream timed out",
                ))),
                StatusCode::GATEWAY_TIMEOUT,
                false,
            ),
            (
                TilerError::Io(IoError::HttpStatus {
                    status: 504,
                    url: "https://example.com/a.pmtiles".into(),
                }),
                StatusCode::GATEWAY_TIMEOUT,
                false,
            ),
            (
                TilerError::Io(IoError::HttpStatus {
                    status: 408,
                    url: "https://example.com/a.pmtiles".into(),
                }),
                StatusCode::GATEWAY_TIMEOUT,
                false,
            ),
            (
                TilerError::RequestTimeout("request timed out".into()),
                StatusCode::GATEWAY_TIMEOUT,
                false,
            ),
            (
                TilerError::Shared(std::sync::Arc::new(TilerError::RequestTimeout(
                    "shared request timed out".into(),
                ))),
                StatusCode::GATEWAY_TIMEOUT,
                false,
            ),
            (
                TilerError::PayloadTooLarge("tile payload too large".into()),
                StatusCode::PAYLOAD_TOO_LARGE,
                false,
            ),
            (
                TilerError::BadGateway("upstream 502".into()),
                StatusCode::BAD_GATEWAY,
                false,
            ),
            (
                TilerError::Io(IoError::Transport("connection reset".into())),
                StatusCode::BAD_GATEWAY,
                false,
            ),
            (
                cogzilla_tiler::pmtiles::map_codec_err(cogzilla_tiler::deps::codec::CodecError::Unsupported(
                    "jxl".into(),
                )),
                StatusCode::NOT_IMPLEMENTED,
                true,
            ),
            (
                cogzilla_tiler::pmtiles::map_codec_err(cogzilla_tiler::deps::codec::CodecError::Deflate(
                    "corrupt stream".into(),
                )),
                StatusCode::BAD_GATEWAY,
                false,
            ),
        ];

        for (err, expected_status, expect_vary) in cases {
            let resp = pmtiles_error_to_response(&err);
            assert_eq!(
                resp.status(),
                expected_status,
                "unexpected status for {err:?}"
            );
            if expect_vary {
                assert!(
                    resp.headers().contains_key(VARY),
                    "501 response must include Vary header"
                );
            }
        }
    }

    #[tokio::test]
    async fn pmtiles_info_and_geojson_bounds_and_crs_always_agree() {
        use cogzilla_tiler::deps::pmtiles::{PmTilesBuilder, TileType};
        use cogzilla_tiler::deps::proj::CrsModel;
        use crate::engine::TileEngine;
        use crate::http::geo::reproject_wgs84_bounds;
        use crate::http::router::handle_request;
        use http_body_util::{BodyExt, Full};
        use hyper::{Method, Request};
        use serde_json::{Value, json};
        use std::sync::Arc;

        let expected_wgs84 = [-122.5, 37.5, -122.0, 38.0];
        let mut builder = PmTilesBuilder::new(TileType::Png).with_metadata(json!({
            "name": "sf-bounds-test",
            "bounds": expected_wgs84,
        }));
        builder
            .add_tile(2, 0, 1, vec![0x89, b'P', b'N', b'G'])
            .unwrap();
        let archive_bytes = builder.build().unwrap();

        let path = std::env::temp_dir().join(format!(
            "cogzilla_pmtiles_info_crs_{}.pmtiles",
            std::process::id()
        ));
        std::fs::write(&path, &archive_bytes).unwrap();
        struct CleanFile(std::path::PathBuf);
        impl Drop for CleanFile {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }
        let _guard = CleanFile(path.clone());

        let engine = Arc::new(TileEngine::new(0));
        let url = path.to_str().unwrap();

        let get_json = |uri: String| {
            let engine = engine.clone();
            async move {
                let req = Request::builder()
                    .method(Method::GET)
                    .uri(&uri)
                    .body(Full::new(Bytes::new()))
                    .unwrap();
                let resp = handle_request(engine, req).await.unwrap();
                assert_eq!(resp.status(), StatusCode::OK, "GET {uri}");
                let body = resp.into_body().collect().await.unwrap().to_bytes();
                serde_json::from_slice::<Value>(&body).unwrap()
            }
        };

        let parse_bounds = |v: &Value| -> [f64; 4] {
            let arr = v.as_array().expect("bounds array");
            assert_eq!(arr.len(), 4);
            [
                arr[0].as_f64().unwrap(),
                arr[1].as_f64().unwrap(),
                arr[2].as_f64().unwrap(),
                arr[3].as_f64().unwrap(),
            ]
        };

        let assert_bounds_close = |actual: [f64; 4], expected: [f64; 4], ctx: &str| {
            for i in 0..4 {
                assert!(
                    (actual[i] - expected[i]).abs() < 1e-3,
                    "{ctx}: bounds[{i}] mismatch: actual={actual:?} expected={expected:?}"
                );
            }
        };

        let expected_3857 = reproject_wgs84_bounds(expected_wgs84, &CrsModel::Epsg3857).unwrap();
        let expected_4326 = reproject_wgs84_bounds(expected_wgs84, &CrsModel::Geographic).unwrap();

        let cases: [(&str, &str, [f64; 4]); 3] = [
            ("", "http://www.opengis.net/def/crs/OGC/1.3/CRS84", expected_wgs84),
            ("&crs=EPSG:3857", "http://www.opengis.net/def/crs/EPSG/0/3857", expected_3857),
            ("&crs=EPSG:4326", "http://www.opengis.net/def/crs/EPSG/0/4326", expected_4326),
        ];

        for (qs, expected_crs, expected_bounds) in cases {
            let info = get_json(format!("/pmtiles/info?url={url}{qs}")).await;
            assert_eq!(info["crs"].as_str(), Some(expected_crs), "info crs for '{qs}'");
            assert_bounds_close(parse_bounds(&info["bounds"]), expected_bounds, &format!("info bounds '{qs}'"));
            assert_bounds_close(parse_bounds(&info["wgs84_bounds"]), expected_wgs84, &format!("info wgs84_bounds '{qs}'"));

            let gj = get_json(format!("/pmtiles/info.geojson?url={url}{qs}")).await;
            assert_eq!(gj["type"].as_str(), Some("Feature"));
            assert_bounds_close(parse_bounds(&gj["bbox"]), expected_wgs84, &format!("geojson bbox '{qs}'"));
            let ring = gj["geometry"]["coordinates"][0].as_array().unwrap();
            assert_eq!(ring.len(), 5);
            assert_bounds_close(
                [
                    ring[0][0].as_f64().unwrap(),
                    ring[0][1].as_f64().unwrap(),
                    ring[2][0].as_f64().unwrap(),
                    ring[2][1].as_f64().unwrap(),
                ],
                expected_wgs84,
                &format!("geojson geometry '{qs}'"),
            );
            assert_eq!(gj["properties"]["crs"].as_str(), Some(expected_crs), "geojson properties.crs for '{qs}'");
            assert_bounds_close(
                parse_bounds(&gj["properties"]["bounds"]),
                expected_bounds,
                &format!("geojson properties.bounds '{qs}'"),
            );
            assert_bounds_close(
                parse_bounds(&gj["properties"]["wgs84_bounds"]),
                expected_wgs84,
                &format!("geojson properties.wgs84_bounds '{qs}'"),
            );
        }
    }
}
