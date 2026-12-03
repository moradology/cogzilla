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

pub(crate) use cogzilla_tiler::pmtiles::pmtiles_stats_json;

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

    #[test]
    fn pmtiles_params_invalid_z_is_not_erased_by_subsequent_valid_encoding() {
        use crate::http::query::{FamilyParams, parse_pmtiles_request};

        let parsed = parse_pmtiles_request("z=abc&encoding=terrarium");
        let FamilyParams::PmTiles(pp) = parsed.family else {
            panic!("expected FamilyParams::PmTiles");
        };
        assert_eq!(
            pp.terrain_encoding,
            Some(cogzilla_tiler::deps::pmtiles::TerrainEncoding::Terrarium)
        );
        assert!(pp.encoding_error.is_none());
        assert_eq!(
            pp.z_error.as_deref(),
            Some("invalid zoom parameter z='abc'")
        );
        assert_eq!(pp.first_error(), Some("invalid zoom parameter z='abc'"));

        // Reverse order: invalid encoding followed by valid z preserves encoding_error.
        let parsed_rev = parse_pmtiles_request("encoding=bogus&z=2");
        let FamilyParams::PmTiles(pp_rev) = parsed_rev.family else {
            panic!("expected FamilyParams::PmTiles");
        };
        assert_eq!(pp_rev.z, Some(2));
        assert!(pp_rev.z_error.is_none());
        assert!(
            pp_rev
                .first_error()
                .is_some_and(|e| e.contains("unsupported encoding 'bogus'"))
        );

        // Subsequent valid z overrides an earlier invalid z without affecting encoding.
        let parsed_fixed = parse_pmtiles_request("z=abc&z=2&encoding=terrarium");
        let FamilyParams::PmTiles(pp_fixed) = parsed_fixed.family else {
            panic!("expected FamilyParams::PmTiles");
        };
        assert_eq!(pp_fixed.z, Some(2));
        assert!(pp_fixed.first_error().is_none());
    }

    #[tokio::test]
    async fn pmtiles_http_invalid_z_with_valid_encoding_returns_400() {
        use crate::engine::TileEngine;
        use crate::http::router::handle_request;
        use http_body_util::{BodyExt, Full};
        use hyper::{Method, Request};
        use std::sync::Arc;

        let engine = Arc::new(TileEngine::new(0));
        let req = Request::builder()
            .method(Method::GET)
            .uri("/pmtiles/point/0,0?url=/tmp/unused.pmtiles&z=abc&encoding=terrarium")
            .body(Full::new(Bytes::new()))
            .unwrap();
        let resp = handle_request(engine, req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        let body_str = String::from_utf8_lossy(&body);
        assert!(
            body_str.contains("invalid zoom parameter z='abc'"),
            "expected z parse error in 400 body, got: {body_str}"
        );
    }

    /// Spawn a deterministic local HTTP/1.1 range server with ETag + `If-Match` (`412` on mismatch).
    /// When `swap_target` is `Some((bytes_b, etag_b))`, the first request carrying `If-Match` swaps
    /// the served archive to `(bytes_b, etag_b)` and returns `412 Precondition Failed` (triggering
    /// `IoError::SourceChanged`).
    async fn spawn_swapping_pmtiles_http_server(
        initial_bytes: Vec<u8>,
        initial_etag: &'static str,
        swap_target: Option<(Vec<u8>, &'static str)>,
        delay_first_412_ms: u64,
    ) -> (String, tokio::task::JoinHandle<()>) {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::{Arc, RwLock};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let state = Arc::new(RwLock::new((initial_bytes, initial_etag.to_string())));
        let swap_target = Arc::new(swap_target.map(|(b, e)| (b, e.to_string())));
        let swapped = Arc::new(AtomicBool::new(false));

        let handle = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let state = Arc::clone(&state);
                let swap_target = Arc::clone(&swap_target);
                let swapped = Arc::clone(&swapped);
                tokio::spawn(async move {
                    let mut buf = [0u8; 8192];
                    while let Ok(n) = sock.read(&mut buf).await {
                        if n == 0 {
                            break;
                        }
                        let req = String::from_utf8_lossy(&buf[..n]);
                        let mut lines = req.lines();
                        let mut parts = lines.next().unwrap_or("").split_whitespace();
                        let method = parts.next().unwrap_or("GET");
                        let mut range_hdr: Option<String> = None;
                        let mut if_match_hdr: Option<String> = None;
                        for line in lines {
                            if let Some((k, v)) = line.split_once(':') {
                                if k.trim().eq_ignore_ascii_case("range") {
                                    range_hdr = Some(v.trim().to_string());
                                } else if k.trim().eq_ignore_ascii_case("if-match") {
                                    if_match_hdr = Some(v.trim().to_string());
                                }
                            }
                        }

                        if if_match_hdr.is_some()
                            && let Some((ref bytes_b, ref etag_b)) = *swap_target
                            && !swapped.swap(true, Ordering::SeqCst)
                        {
                            if delay_first_412_ms > 0 {
                                tokio::time::sleep(std::time::Duration::from_millis(
                                    delay_first_412_ms,
                                ))
                                .await;
                            }
                            *state.write().unwrap() = (bytes_b.clone(), etag_b.clone());
                        }

                        let (blob, etag) = {
                            let g = state.read().unwrap();
                            (g.0.clone(), g.1.clone())
                        };

                        if let Some(ref im) = if_match_hdr
                            && im != &etag
                        {
                            let resp = format!(
                                "HTTP/1.1 412 Precondition Failed\r\nETag: {etag}\r\nContent-Length: 0\r\n\r\n"
                            );
                            if sock.write_all(resp.as_bytes()).await.is_err() {
                                break;
                            }
                            continue;
                        }

                        let (hdr, body) = if method == "HEAD" {
                            (
                                format!(
                                    "HTTP/1.1 200 OK\r\nETag: {etag}\r\nContent-Length: {}\r\n\r\n",
                                    blob.len()
                                ),
                                Vec::new(),
                            )
                        } else if let Some(r) = range_hdr {
                            let spec = r.strip_prefix("bytes=").unwrap_or("0-0");
                            let (ss, ee) = spec.split_once('-').unwrap_or(("0", "0"));
                            let s = ss.parse::<usize>().unwrap_or(0);
                            let e = ee
                                .parse::<usize>()
                                .unwrap_or(blob.len().saturating_sub(1))
                                .min(blob.len().saturating_sub(1));
                            let slice = if s <= e && s < blob.len() {
                                blob[s..=e].to_vec()
                            } else {
                                Vec::new()
                            };
                            (
                                format!(
                                    "HTTP/1.1 206 Partial Content\r\nETag: {etag}\r\nContent-Range: bytes {s}-{e}/{}\r\nContent-Length: {}\r\n\r\n",
                                    blob.len(),
                                    slice.len()
                                ),
                                slice,
                            )
                        } else {
                            (
                                format!(
                                    "HTTP/1.1 200 OK\r\nETag: {etag}\r\nContent-Length: {}\r\n\r\n",
                                    blob.len()
                                ),
                                blob,
                            )
                        };

                        if sock.write_all(hdr.as_bytes()).await.is_err()
                            || (!body.is_empty() && sock.write_all(&body).await.is_err())
                        {
                            break;
                        }
                    }
                });
            }
        });
        (format!("http://{addr}/archive.pmtiles"), handle)
    }

    fn make_solid_png(dim: usize, rgba: [u8; 4]) -> Vec<u8> {
        let mut px = Vec::with_capacity(dim * dim * 4);
        for _ in 0..(dim * dim) {
            px.extend_from_slice(&rgba);
        }
        cogzilla_tiler::encode_rgba_output(dim, dim, &px, OutputFormat::Png, true).to_vec()
    }

    fn make_solid_jpeg(dim: usize, rgba: [u8; 4]) -> Vec<u8> {
        let mut px = Vec::with_capacity(dim * dim * 4);
        for _ in 0..(dim * dim) {
            px.extend_from_slice(&rgba);
        }
        cogzilla_tiler::encode_rgba_output(dim, dim, &px, OutputFormat::Jpeg { quality: 90 }, true)
            .to_vec()
    }

    fn make_terrarium_tile_png(dim: usize, elev_m: f64) -> Vec<u8> {
        let v = elev_m + 32_768.0;
        let r = (v / 256.0).floor().clamp(0.0, 255.0) as u8;
        let rem = v - f64::from(r) * 256.0;
        let g = rem.floor().clamp(0.0, 255.0) as u8;
        let b = ((rem - f64::from(g)) * 256.0).round().clamp(0.0, 255.0) as u8;
        make_solid_png(dim, [r, g, b, 255])
    }

    fn make_terrainrgb_tile_png(dim: usize, elev_m: f64) -> Vec<u8> {
        let units = ((elev_m + 10_000.0) * 10.0)
            .round()
            .clamp(0.0, 16_777_215.0) as u32;
        let r = ((units >> 16) & 0xFF) as u8;
        let g = ((units >> 8) & 0xFF) as u8;
        let b = (units & 0xFF) as u8;
        make_solid_png(dim, [r, g, b, 255])
    }

    #[tokio::test]
    async fn pmtiles_http_source_changed_retries_terrain_encoding_and_shared_singleflight() {
        use crate::engine::TileEngine;
        use crate::http::router::handle_request;
        use cogzilla_tiler::deps::pmtiles::{Compression, PmTilesBuilder, TileType};
        use http_body_util::{BodyExt, Full};
        use hyper::{Method, Request, header::CONTENT_TYPE};
        use serde_json::json;
        use std::sync::Arc;

        // Archive A: Terrarium 100m, Archive B: TerrainRGB 500m.
        // Pad metadata slightly or keep normal; open fetches first 16 KiB (header+root+meta),
        // then tile fetch sends If-Match -> server swaps to B and returns 412!
        let mut ba = PmTilesBuilder::new(TileType::Png)
            .with_internal_compression(Compression::None)
            .with_tile_compression(Compression::None)
            .with_metadata(json!({ "encoding": "terrarium" }));
        ba.add_tile(0, 0, 0, make_terrarium_tile_png(16, 100.0))
            .unwrap();
        let bytes_a = ba.build().unwrap();

        let mut bb = PmTilesBuilder::new(TileType::Png)
            .with_internal_compression(Compression::None)
            .with_tile_compression(Compression::None)
            .with_metadata(json!({ "encoding": "terrainrgb" }));
        bb.add_tile(0, 0, 0, make_terrainrgb_tile_png(16, 500.0))
            .unwrap();
        let bytes_b = bb.build().unwrap();

        // 1. Cold B render baseline.
        let (cold_url, cold_srv) =
            spawn_swapping_pmtiles_http_server(bytes_b.clone(), "\"v2\"", None, 0).await;
        let cold_engine = Arc::new(TileEngine::new(0));
        let cold_req = Request::builder()
            .method(Method::GET)
            .uri(format!(
                "/pmtiles/tiles/0/0/0.png?url={cold_url}&rescale=0,1000&colormap_name=viridis"
            ))
            .body(Full::new(Bytes::new()))
            .unwrap();
        let cold_resp = handle_request(cold_engine, cold_req).await.unwrap();
        assert_eq!(cold_resp.status(), StatusCode::OK);
        let cold_bytes = cold_resp.into_body().collect().await.unwrap().to_bytes();
        cold_srv.abort();

        // 2. Swapping A -> B with two concurrent identical requests so one waiter receives
        //    `EngineError::Shared(IoError::SourceChanged)` from `TileCache` singleflight.
        let (swap_url, swap_srv) = spawn_swapping_pmtiles_http_server(
            bytes_a,
            "\"v1\"",
            Some((bytes_b, "\"v2\"")),
            25,
        )
        .await;
        let engine = Arc::new(TileEngine::new(0));
        let uri = format!(
            "/pmtiles/tiles/0/0/0.png?url={swap_url}&rescale=0,1000&colormap_name=viridis"
        );
        let mk_req = || {
            Request::builder()
                .method(Method::GET)
                .uri(&uri)
                .body(Full::new(Bytes::new()))
                .unwrap()
        };
        let (r1, r2) = tokio::join!(
            handle_request(Arc::clone(&engine), mk_req()),
            handle_request(Arc::clone(&engine), mk_req()),
        );
        for (idx, resp) in [r1.unwrap(), r2.unwrap()].into_iter().enumerate() {
            assert_eq!(resp.status(), StatusCode::OK, "request {idx} must succeed");
            assert_eq!(
                resp.headers()
                    .get(CONTENT_TYPE)
                    .and_then(|v| v.to_str().ok()),
                Some("image/png")
            );
            let body = resp.into_body().collect().await.unwrap().to_bytes();
            assert_eq!(
                body, cold_bytes,
                "request {idx}: retried A->B terrain render must match cold B render byte-for-byte"
            );
        }
        swap_srv.abort();
    }

    #[tokio::test]
    async fn pmtiles_http_source_changed_passthrough_png_to_jpeg_rechecks_format() {
        use crate::engine::TileEngine;
        use crate::http::router::handle_request;
        use cogzilla_tiler::deps::pmtiles::{Compression, PmTilesBuilder, TileType};
        use http_body_util::{BodyExt, Full};
        use hyper::{Method, Request, header::CONTENT_TYPE};
        use std::sync::Arc;

        // Archive A: PNG (eligible for zero-decode passthrough on .png).
        let mut ba = PmTilesBuilder::new(TileType::Png)
            .with_internal_compression(Compression::None)
            .with_tile_compression(Compression::None);
        ba.add_tile(0, 0, 0, make_solid_png(16, [255, 0, 0, 255]))
            .unwrap();
        let bytes_a = ba.build().unwrap();

        // Archive B: JPEG (NOT eligible for zero-decode passthrough on .png).
        let jpeg_tile = make_solid_jpeg(16, [0, 0, 255, 255]);
        assert!(jpeg_tile.starts_with(&[0xFF, 0xD8, 0xFF]));
        let mut bb = PmTilesBuilder::new(TileType::Jpeg)
            .with_internal_compression(Compression::None)
            .with_tile_compression(Compression::None);
        bb.add_tile(0, 0, 0, jpeg_tile).unwrap();
        let bytes_b = bb.build().unwrap();

        // Cold B render on .png request.
        let (cold_url, cold_srv) =
            spawn_swapping_pmtiles_http_server(bytes_b.clone(), "\"v2\"", None, 0).await;
        let cold_engine = Arc::new(TileEngine::new(0));
        let cold_req = Request::builder()
            .method(Method::GET)
            .uri(format!("/pmtiles/tiles/0/0/0.png?url={cold_url}"))
            .body(Full::new(Bytes::new()))
            .unwrap();
        let cold_resp = handle_request(cold_engine, cold_req).await.unwrap();
        assert_eq!(cold_resp.status(), StatusCode::OK);
        let cold_bytes = cold_resp.into_body().collect().await.unwrap().to_bytes();
        assert!(cold_bytes.starts_with(b"\x89PNG\r\n\x1a\n"));
        cold_srv.abort();

        // Swap A (PNG) -> B (JPEG) during .png passthrough attempt.
        let (swap_url, swap_srv) = spawn_swapping_pmtiles_http_server(
            bytes_a,
            "\"v1\"",
            Some((bytes_b, "\"v2\"")),
            0,
        )
        .await;
        let engine = Arc::new(TileEngine::new(0));
        let req = Request::builder()
            .method(Method::GET)
            .uri(format!("/pmtiles/tiles/0/0/0.png?url={swap_url}"))
            .body(Full::new(Bytes::new()))
            .unwrap();
        let resp = handle_request(engine, req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(
            resp.headers()
                .get(CONTENT_TYPE)
                .and_then(|v| v.to_str().ok()),
            Some("image/png")
        );
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        assert!(
            body.starts_with(b"\x89PNG\r\n\x1a\n"),
            "must never serve raw JPEG bytes on a .png request after PNG->JPEG archive switch"
        );
        assert_eq!(body, cold_bytes);
        swap_srv.abort();
    }

    #[tokio::test]
    async fn pmtiles_http_point_source_changed_recomputes_zoom_and_encoding() {
        use crate::engine::TileEngine;
        use crate::http::router::handle_request;
        use cogzilla_tiler::deps::pmtiles::{Compression, PmTilesBuilder, TileType};
        use http_body_util::{BodyExt, Full};
        use hyper::{Method, Request};
        use serde_json::{Value, json};
        use std::sync::Arc;

        // Archive A: max_zoom = 0, Terrarium 100 m.
        let mut ba = PmTilesBuilder::new(TileType::Png)
            .with_internal_compression(Compression::None)
            .with_tile_compression(Compression::None)
            .with_metadata(json!({ "encoding": "terrarium" }));
        ba.add_tile(0, 0, 0, make_terrarium_tile_png(8, 100.0))
            .unwrap();
        let bytes_a = ba.build().unwrap();

        // Archive B: max_zoom = 1, TerrainRGB 450 m.
        let mut bb = PmTilesBuilder::new(TileType::Png)
            .with_internal_compression(Compression::None)
            .with_tile_compression(Compression::None)
            .with_metadata(json!({ "encoding": "terrainrgb" }));
        let tile_b = make_terrainrgb_tile_png(8, 450.0);
        for x in 0..2 {
            for y in 0..2 {
                bb.add_tile(1, x, y, tile_b.clone()).unwrap();
            }
        }
        let bytes_b = bb.build().unwrap();

        let (swap_url, swap_srv) = spawn_swapping_pmtiles_http_server(
            bytes_a,
            "\"v1\"",
            Some((bytes_b, "\"v2\"")),
            0,
        )
        .await;
        let engine = Arc::new(TileEngine::new(0));
        let req = Request::builder()
            .method(Method::GET)
            .uri(format!("/pmtiles/point/10,10?url={swap_url}"))
            .body(Full::new(Bytes::new()))
            .unwrap();
        let resp = handle_request(engine, req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        let json_body: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json_body["zoom"].as_u64(), Some(1));
        let elev = json_body["values"][0].as_f64().unwrap();
        assert!(
            (elev - 450.0).abs() < 0.25,
            "expected ~450 m from archive B, got {elev}"
        );
        swap_srv.abort();
    }

    #[tokio::test]
    async fn pmtiles_http_open_root_dir_source_changed_retries_tile_point_and_metadata() {
        use crate::engine::TileEngine;
        use crate::http::router::handle_request;
        use cogzilla_tiler::deps::pmtiles::{
            Compression, DirEntry, PmTilesBuilder, PmTilesHeader, SPECULATIVE_OPEN_BYTES,
            TileType, encode_directory,
        };
        use http_body_util::{BodyExt, Full};
        use hyper::{Method, Request};
        use serde_json::{Value, json};
        use std::sync::Arc;

        // Build archive A whose root directory lies past SPECULATIVE_OPEN_BYTES (16 KiB)
        // so `open_pmtiles` itself issues a second validated GET (If-Match) for the root dir.
        let tile_a = make_terrainrgb_tile_png(8, 100.0);
        let root_dir_a = encode_directory(
            &[DirEntry {
                tile_id: 0,
                offset: 0,
                length: tile_a.len() as u64,
                run_length: 1,
            }],
            Compression::None,
        )
        .unwrap();
        let meta_a = br#"{"name":"archive-a","encoding":"terrainrgb"}"#;
        let root_dir_offset_a = SPECULATIVE_OPEN_BYTES + 4096;
        let meta_offset_a = root_dir_offset_a + root_dir_a.len() as u64;
        let tile_offset_a = meta_offset_a + meta_a.len() as u64;
        let header_a = PmTilesHeader {
            root_dir_offset: root_dir_offset_a,
            root_dir_bytes: root_dir_a.len() as u64,
            json_metadata_offset: meta_offset_a,
            json_metadata_bytes: meta_a.len() as u64,
            leaf_dirs_offset: 0,
            leaf_dirs_bytes: 0,
            tile_data_offset: tile_offset_a,
            tile_data_bytes: tile_a.len() as u64,
            addressed_tiles_count: 1,
            tile_entries_count: 1,
            tile_contents_count: 1,
            clustered: true,
            internal_compression: Compression::None,
            tile_compression: Compression::None,
            tile_type: TileType::Png,
            min_zoom: 0,
            max_zoom: 0,
            min_lon_e7: -180_0000000,
            min_lat_e7: -85_0000000,
            max_lon_e7: 180_0000000,
            max_lat_e7: 85_0000000,
            center_zoom: 0,
            center_lon_e7: 0,
            center_lat_e7: 0,
        };
        let mut bytes_a = header_a.encode().to_vec();
        bytes_a.resize(root_dir_offset_a as usize, 0);
        bytes_a.extend_from_slice(&root_dir_a);
        bytes_a.extend_from_slice(meta_a);
        bytes_a.extend_from_slice(&tile_a);

        // Archive B: distinct name and elevation.
        let tile_b = make_terrainrgb_tile_png(8, 700.0);
        let mut bb = PmTilesBuilder::new(TileType::Png)
            .with_internal_compression(Compression::None)
            .with_tile_compression(Compression::None)
            .with_metadata(json!({ "name": "archive-b", "encoding": "terrainrgb" }));
        bb.add_tile(0, 0, 0, tile_b.clone()).unwrap();
        let bytes_b = bb.build().unwrap();

        // 1. Metadata handler (/pmtiles/info) retries SourceChanged raised inside open_pmtiles.
        let (url_info, srv_info) = spawn_swapping_pmtiles_http_server(
            bytes_a.clone(),
            "\"v1\"",
            Some((bytes_b.clone(), "\"v2\"")),
            0,
        )
        .await;
        let resp_info = handle_request(
            Arc::new(TileEngine::new(0)),
            Request::builder()
                .method(Method::GET)
                .uri(format!("/pmtiles/info?url={url_info}"))
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await
        .unwrap();
        assert_eq!(resp_info.status(), StatusCode::OK);
        let info_json: Value =
            serde_json::from_slice(&resp_info.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        assert_eq!(info_json["name"].as_str(), Some("archive-b"));
        srv_info.abort();

        // 2. Tile handler (/pmtiles/tiles/0/0/0.png) retries SourceChanged raised inside open_pmtiles.
        let (url_tile, srv_tile) = spawn_swapping_pmtiles_http_server(
            bytes_a.clone(),
            "\"v1\"",
            Some((bytes_b.clone(), "\"v2\"")),
            0,
        )
        .await;
        let resp_tile = handle_request(
            Arc::new(TileEngine::new(0)),
            Request::builder()
                .method(Method::GET)
                .uri(format!("/pmtiles/tiles/0/0/0.png?url={url_tile}"))
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await
        .unwrap();
        assert_eq!(resp_tile.status(), StatusCode::OK);
        let got_tile = resp_tile.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(got_tile.as_ref(), tile_b.as_slice());
        srv_tile.abort();

        // 3. Point handler (/pmtiles/point/0,0) retries SourceChanged raised inside open_pmtiles.
        let (url_point, srv_point) = spawn_swapping_pmtiles_http_server(
            bytes_a.clone(),
            "\"v1\"",
            Some((bytes_b.clone(), "\"v2\"")),
            0,
        )
        .await;
        let resp_point = handle_request(
            Arc::new(TileEngine::new(0)),
            Request::builder()
                .method(Method::GET)
                .uri(format!("/pmtiles/point/0,0?url={url_point}"))
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await
        .unwrap();
        assert_eq!(resp_point.status(), StatusCode::OK);
        let pt_json: Value =
            serde_json::from_slice(&resp_point.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        let elev = pt_json["values"][0].as_f64().unwrap();
        assert!(
            (elev - 700.0).abs() < 0.25,
            "expected ~700 m from archive B, got {elev}"
        );
        srv_point.abort();

        // 4. Map HTML handler (/pmtiles/map.html) retries SourceChanged raised inside open_pmtiles.
        let (url_map, srv_map) = spawn_swapping_pmtiles_http_server(
            bytes_a,
            "\"v1\"",
            Some((bytes_b, "\"v2\"")),
            0,
        )
        .await;
        let resp_map = handle_request(
            Arc::new(TileEngine::new(0)),
            Request::builder()
                .method(Method::GET)
                .uri(format!("/pmtiles/map.html?url={url_map}"))
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await
        .unwrap();
        assert_eq!(resp_map.status(), StatusCode::OK);
        srv_map.abort();
    }
}
