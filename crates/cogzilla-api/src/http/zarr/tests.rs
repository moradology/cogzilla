//! Unit tests for `/zarr/*` HTTP status table, caches, query parsing, and render specs.

use super::metadata::require_tms;
use super::query::{parse_output_format, zarr_render_spec_from_query};
use super::render::{encode_zarr_plane, reproject_bbox_between_crs, resolve_zarr_tile_size};
use super::*;
use cogzilla_tiler::CrsModel;
use cogzilla_tiler::OutputFormat;
use cogzilla_tiler::zarr::multiscale_downsample_factor;
use cogzilla_tiler::zarr::render::encode_zarr_npy;
use cogzilla_zarr::SUPPORTED_CODECS;
use http_body_util::BodyExt;
use hyper::{Method, Request, StatusCode};
use std::collections::HashMap;
use std::sync::atomic::Ordering;
use std::time::Duration;

pub(super) async fn zarr_req(
    engine: &Arc<crate::TileEngine>,
    method: Method,
    uri: &str,
    hdr: Option<(&str, &str)>,
    body: Bytes,
) -> (StatusCode, hyper::HeaderMap, Bytes) {
    let mut rb = Request::builder().method(method).uri(uri);
    if let Some((k, v)) = hdr {
        rb = rb.header(k, v);
    }
    let resp = super::super::handle_request(engine.clone(), rb.body(Full::new(body)).unwrap())
        .await
        .unwrap();
    let st = resp.status();
    let hdrs = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (st, hdrs, bytes)
}

pub(super) async fn zarr_get(
    engine: &Arc<crate::TileEngine>,
    uri: &str,
) -> (StatusCode, hyper::HeaderMap, Bytes) {
    zarr_req(engine, Method::GET, uri, None, Bytes::new()).await
}

pub(super) fn read_npy_f32(npy: &[u8]) -> Vec<f32> {
    let start = npy.iter().position(|&b| b == b'\n').unwrap() + 1;
    npy[start..]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

pub(super) async fn spawn_mock_http_server(
    build_routes: impl FnOnce(std::net::SocketAddr) -> HashMap<String, Vec<u8>>,
    etag: Option<&'static str>,
    on_req: impl Fn(&str, &str, Option<(usize, usize)>) + Send + Sync + 'static,
) -> (
    std::net::SocketAddr,
    Arc<HashMap<String, Vec<u8>>>,
    cogzilla_io::test_http::MockHttpServer,
) {
    use cogzilla_io::test_http::{MockHttpServer, MockResponse};
    let routes_out = Arc::new(std::sync::Mutex::new(None));
    let routes_out_c = Arc::clone(&routes_out);
    let srv = MockHttpServer::spawn_with_addr(move |addr| {
        let routes = Arc::new(build_routes(addr));
        *routes_out_c.lock().unwrap() = Some(Arc::clone(&routes));
        move |req| {
            let Some(blob) = routes.get(&req.path) else {
                return MockResponse::status(404, "");
            };
            let resp = if req.method == "HEAD" {
                on_req(&req.method, &req.path, None);
                MockResponse::ok(blob.clone())
            } else if let Some((s, e)) = req.range_span(blob.len()) {
                on_req(&req.method, &req.path, Some((s, e)));
                MockResponse::partial(&blob[s..=e], s, e, blob.len())
            } else {
                on_req(&req.method, &req.path, None);
                MockResponse::ok(blob.clone())
            };
            if let Some(e) = etag {
                resp.header("ETag", format!("\"{e}\""))
            } else {
                resp
            }
        }
    })
    .await;
    let addr = srv.addr();
    let routes = routes_out.lock().unwrap().take().unwrap();
    (addr, routes, srv)
}

use super::test_fixtures::parse_zarr_q;

/// Asserts every single row of #388's failure-to-HTTP-status table: both the status code AND
/// that the JSON `detail` message names the offending thing.
#[test]
fn status_table_covers_every_row_of_issue_388() {
    let cases: Vec<(ZarrError, StatusCode, &str)> = vec![
        (
            ZarrError::NotAZarrStore {
                searched: "zarr.json, .zmetadata, .zgroup, .zarray",
            },
            StatusCode::BAD_REQUEST,
            "zarr.json",
        ),
        (
            ZarrError::NotFound {
                key: "s3://bucket/missing.zarr".into(),
            },
            StatusCode::NOT_FOUND,
            "missing.zarr",
        ),
        (
            ZarrError::OutOfBounds {
                detail: "GeoJSON feature does not intersect Zarr dataset bounds".into(),
            },
            StatusCode::NOT_FOUND,
            "does not intersect Zarr dataset bounds",
        ),
        (
            ZarrError::Forbidden("s3://blocked/store".into()),
            StatusCode::FORBIDDEN,
            "blocked/store",
        ),
        (
            ZarrError::UpstreamRefused {
                key: "s3://private/store".into(),
                status: 403,
            },
            StatusCode::FORBIDDEN,
            "403",
        ),
        (
            ZarrError::UpstreamTimeout {
                key: "https://example.com/zarr.json".into(),
                detail: "timed out".into(),
            },
            StatusCode::GATEWAY_TIMEOUT,
            "zarr.json",
        ),
        (
            ZarrError::UpstreamError {
                key: "https://example.com/c/0/0".into(),
                detail: "truncated".into(),
            },
            StatusCode::BAD_GATEWAY,
            "c/0/0",
        ),
        (
            ZarrError::AmbiguousVariable {
                available: vec!["temp".into(), "precip".into()],
            },
            StatusCode::BAD_REQUEST,
            "precip",
        ),
        (
            ZarrError::SelOutOfRange {
                dim: "time".into(),
                requested: "2025-01-01".into(),
                min: "2000-01-01".into(),
                max: "2000-06-01".into(),
            },
            StatusCode::BAD_REQUEST,
            "2000-06-01",
        ),
        (
            ZarrError::InvalidSel {
                detail: "conflicting sel methods for dimension \"time\"".into(),
            },
            StatusCode::BAD_REQUEST,
            "conflicting",
        ),
        (ZarrError::UnsupportedRank(1), StatusCode::BAD_REQUEST, "1"),
        (
            ZarrError::IrregularGrid {
                dim: "x".into(),
                index: 3,
                detail: "non-uniform spacing".into(),
            },
            StatusCode::BAD_REQUEST,
            "index 3",
        ),
        (
            ZarrError::UnsupportedCrs {
                crs: "polyconic".into(),
                detail: "not modelled".into(),
            },
            StatusCode::BAD_REQUEST,
            "polyconic",
        ),
        (
            ZarrError::UnsupportedCodec {
                codec: "mystery".into(),
                chunk_key: "c/0/0".into(),
                supported: SUPPORTED_CODECS,
            },
            StatusCode::NOT_IMPLEMENTED,
            "zstd",
        ),
        (
            ZarrError::MissingChunk {
                chunk_key: "temp/c/1/2".into(),
            },
            StatusCode::BAD_GATEWAY,
            "temp/c/1/2",
        ),
        (
            ZarrError::Codec {
                codec: "sharding_indexed".into(),
                chunk_key: "data/c/0/0".into(),
                detail: "crc32c mismatch".into(),
            },
            StatusCode::BAD_REQUEST,
            "data/c/0/0",
        ),
        (
            ZarrError::CapExceeded {
                kind: "covering chunk count",
                computed: 512,
                cap: 256,
            },
            StatusCode::PAYLOAD_TOO_LARGE,
            "512",
        ),
    ];
    for (err, expected_status, expected_substr) in cases {
        assert_eq!(
            zarr_error_to_response(&err).status(),
            expected_status,
            "wrong status for {err}"
        );
        assert!(
            err.to_string().contains(expected_substr),
            "message {:?} missing {:?}",
            err.to_string(),
            expected_substr
        );
    }
}

#[tokio::test]
async fn zarr_remote_chunk_cache_singleflights_16_concurrent_misses() {
    let cache = Arc::new(cogzilla_tiler::zarr::ZarrRemoteChunkCache::new(1024 * 1024));
    let fetches = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let handles: Vec<_> = (0..16)
        .map(|_| {
            let (c, f) = (cache.clone(), fetches.clone());
            tokio::spawn(async move {
                c.get_or_fetch("https://example.invalid/store.zarr/elev/0.0", || async {
                    f.fetch_add(1, Ordering::SeqCst);
                    tokio::time::sleep(Duration::from_millis(10)).await;
                    Ok(Some(Bytes::from_static(b"chunk-payload")))
                })
                .await
                .unwrap()
                .unwrap()
            })
        })
        .collect();
    for h in handles {
        assert_eq!(h.await.unwrap(), b"chunk-payload");
    }
    assert_eq!(
        fetches.load(Ordering::SeqCst),
        1,
        "16 concurrent misses must coalesce into 1 upstream fetch"
    );
    assert_eq!(cache.inflight_len(), 0, "idle inflight lock must be pruned");
}

#[test]
fn encode_zarr_npy_writes_valid_header_and_rio_tiler_f32_mask() {
    let plane = [12.5f32, f32::NAN, -3.25, 0.0];
    let with_mask = encode_zarr_npy(&plane, 2, 2, true);
    assert_eq!(
        cogzilla_kernel::f32_npy_shape(&with_mask).unwrap().0,
        vec![2, 2, 2]
    );
    let vals = read_npy_f32(&with_mask);
    assert_eq!(vals[0], 12.5);
    assert!(vals[1].is_nan());
    assert_eq!(&vals[2..4], &[-3.25, 0.0]);
    assert_eq!(&vals[4..8], &[f32::MAX, f32::MIN, f32::MAX, f32::MAX]);

    let no_mask = encode_zarr_npy(&plane, 2, 2, false);
    assert_eq!(
        cogzilla_kernel::f32_npy_shape(&no_mask).unwrap().0,
        vec![1, 2, 2]
    );
    let no_mask_vals = read_npy_f32(&no_mask);
    assert_eq!(no_mask_vals[0], 12.5);
    assert!(no_mask_vals[1].is_nan());
    assert_eq!(&no_mask_vals[2..4], &[-3.25, 0.0]);
}

#[test]
fn multiscale_downsample_factor_handles_cross_crs_mercator_over_epsg4326() {
    let base_res = 1.0 / 128.0;
    let tms = require_tms("WebMercatorQuad").unwrap();
    let f_z10 = multiscale_downsample_factor(
        &CrsModel::WEB_MERCATOR,
        tms.tile_bounds(10, 163, 396, 0.0, 256).unwrap(),
        256,
        &CrsModel::WGS84,
        base_res,
    );
    let f_z5 = multiscale_downsample_factor(
        &CrsModel::WEB_MERCATOR,
        tms.tile_bounds(5, 5, 12, 0.0, 256).unwrap(),
        256,
        &CrsModel::WGS84,
        base_res,
    );
    assert!(f_z10 < 1.0, "expected z10 downsample < 1.0, got {f_z10}");
    assert!(
        f_z5 > 4.0 && f_z5 < 8.0,
        "expected z5 downsample in (4, 8), got {f_z5}"
    );
}

#[test]
fn zarr_query_parses_dst_crs_and_shape_mask() {
    let q = parse_zarr_q(
        "url=file:///tmp/x.zarr&coord_crs=EPSG:4326&dst_crs=EPSG:3857&shape_mask=false",
    );
    assert_eq!(
        (q.coord_crs, q.dst_crs, q.shape_mask),
        (Some(4326), Some(3857), false)
    );

    // Unsupported dst_crs preserves raw EPSG code so handlers return 400 instead of silently falling back.
    let q_bad = parse_zarr_q("dst_crs=EPSG:9999");
    assert_eq!(
        (q_bad.dst_crs, q_bad.shape_mask, q_bad.area_weighted),
        (Some(9999), true, true)
    );

    let q_st = parse_zarr_q(
        "categorical=true&c=10&c=20&p=10&p=90&histogram_bins=5&histogram_range=0,100&area_weighted=false",
    );
    assert!(!q_st.area_weighted);
    let opts =
        crate::http::ogc::build_stats_options(&q_st.common, false).expect("valid stats opts");
    assert!(opts.categorical);
    assert_eq!(
        (
            opts.categories,
            opts.percentiles,
            opts.histogram_bins,
            opts.histogram_range
        ),
        (
            Some(vec![10.0, 20.0]),
            vec![10.0, 90.0],
            5,
            Some((0.0, 100.0))
        )
    );
}

#[test]
fn reproject_bbox_between_crs_handles_4326_to_3857_and_back() {
    let wgs = [-122.5, 37.5, -122.0, 38.0];
    let m = reproject_bbox_between_crs(wgs, &CrsModel::WGS84, &CrsModel::WEB_MERCATOR)
        .expect("4326 -> 3857");
    assert!(m[0] < m[2] && m[1] < m[3] && (m[0] - (-13636637.0)).abs() < 2000.0);
    let back = reproject_bbox_between_crs(m, &CrsModel::WEB_MERCATOR, &CrsModel::WGS84)
        .expect("3857 -> 4326");
    for i in 0..4 {
        assert!(
            (back[i] - wgs[i]).abs() < 1e-4,
            "roundtrip mismatch at {i}: {} vs {}",
            back[i],
            wgs[i]
        );
    }
}

#[tokio::test]
async fn shard_index_cache_deduplicates_concurrent_fetches_and_bounds_memory() {
    let cache = Arc::new(cogzilla_tiler::zarr::ZarrShardIndexCache::new(64));
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let handles: Vec<_> = (0..8)
        .map(|_| {
            let (c, n) = (Arc::clone(&cache), Arc::clone(&calls));
            tokio::spawn(async move {
                c.get_or_fetch("https://example.com/c/0/0#suffix:16", || async move {
                    n.fetch_add(1, Ordering::SeqCst);
                    tokio::time::sleep(Duration::from_millis(15)).await;
                    Ok(Some((Bytes::from(vec![7u8; 16]), 4096)))
                })
                .await
                .unwrap()
            })
        })
        .collect();
    for h in handles {
        let (raw, tot) = h.await.unwrap().unwrap();
        assert_eq!((raw.len(), tot), (16, 4096));
    }
    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "singleflight must collapse 8 callers to 1 fetch"
    );
    for i in 0..6 {
        cache.put(
            Arc::from(format!("k{i}")),
            Bytes::from(vec![i as u8; 16]),
            1024,
        );
    }
    assert!(
        cache.len() <= 4,
        "LRU budget must cap entries to <= 4 (64B / 16B)"
    );
    cache.clear();
    assert!(cache.is_empty());
}

#[test]
fn zarr_render_spec_applies_algorithms_expr_colormap_and_color_formula() {
    let render =
        |qs: &str, plane: &[f32], w: u32, h: u32, bbox: [f64; 4], epsg: u16, fmt: OutputFormat| {
            let q = parse_zarr_q(qs);
            let spec = zarr_render_spec_from_query(&q).unwrap();
            encode_zarr_plane(plane, (w, h), bbox, epsg, &q, &spec, fmt)
        };

    // 1. Unknown algorithm and invalid expression/color_formula must fail validation.
    for bad_qs in [
        "url=/tmp/a.zarr&algorithm=not_an_alg",
        "url=/tmp/a.zarr&expression=b1+b2",
        "url=/tmp/a.zarr&color_formula=NotAFormula 1.0",
        "url=/tmp/a.zarr&colormap={bad_json}",
    ] {
        assert!(
            zarr_render_spec_from_query(&parse_zarr_q(bad_qs)).is_err(),
            "expected error for {bad_qs}"
        );
    }

    // 2. Expression b1*2+5 transforms plane values exactly in .npy output.
    let npy = render(
        "url=/tmp/a.zarr&expression=b1*2+5",
        &[10.0, 20.0, 30.0, 40.0],
        2,
        2,
        [0.0, 0.0, 2.0, 2.0],
        3857,
        OutputFormat::Npy,
    );
    assert_eq!(&read_npy_f32(&npy)[..4], &[25.0, 45.0, 65.0, 85.0]);

    // 3. Slope on a 45-degree ramp (dz/dx = 1.0, dz/dy = 0.0) produces 45.0 deg.
    let ramp: Vec<f32> = (0..9).map(|i| (i % 3) as f32).collect();
    let npy_s = render(
        "url=/tmp/a.zarr&algorithm=slope",
        &ramp,
        3,
        3,
        [0.0, 0.0, 3.0, 3.0],
        3857,
        OutputFormat::Npy,
    );
    assert!((read_npy_f32(&npy_s)[4] - 45.0).abs() < 1e-3);

    // 4. Hillshade, multidirectional_hillshade, and shaded_relief PNG/NPY outputs.
    let png_raw = render(
        "url=/tmp/a.zarr",
        &ramp,
        3,
        3,
        [0.0, 0.0, 3.0, 3.0],
        3857,
        OutputFormat::Png,
    );
    for qs in [
        "url=/tmp/a.zarr&algorithm=hillshade",
        "url=/tmp/a.zarr&algorithm=multidirectional_hillshade",
    ] {
        assert_ne!(
            render(
                qs,
                &ramp,
                3,
                3,
                [0.0, 0.0, 3.0, 3.0],
                3857,
                OutputFormat::Png
            ),
            png_raw,
            "{qs}"
        );
    }
    let sr_qs = "url=/tmp/a.zarr&algorithm=shaded_relief&rescale=0,2&multidirectional=true&blend_intensity=0.7";
    let png_sr = render(
        sr_qs,
        &ramp,
        3,
        3,
        [0.0, 0.0, 3.0, 3.0],
        3857,
        OutputFormat::Png,
    );
    assert!(matches!(png_sr[25], 2 | 6) && png_sr != png_raw);
    let npy_sr = render(
        sr_qs,
        &ramp,
        3,
        3,
        [0.0, 0.0, 3.0, 3.0],
        3857,
        OutputFormat::Npy,
    );
    let npy_sr_hdr =
        std::str::from_utf8(&npy_sr[10..npy_sr.iter().position(|&b| b == b'\n').unwrap() + 1])
            .unwrap();
    assert!(
        npy_sr_hdr.contains("'descr': '|u1'") && npy_sr_hdr.contains("'shape': (4, 3, 3)"),
        "{npy_sr_hdr}"
    );

    // 4b. Curvature on oblique z = 1e-3 * x * y evaluates Gaussian = -1e-6 and scales EPSG:4326 into m^-2.
    let saddle: Vec<f32> = (0..9)
        .map(|i| (1e-3 * (((i % 3) as f64 - 1.0) * 10.0) * ((1.0 - (i / 3) as f64) * 10.0)) as f32)
        .collect();
    let kg_qs =
        "url=/tmp/a.zarr&algorithm=curvature&algorithm_params=%7B%22kind%22%3A%22gaussian%22%7D";
    assert!(
        (read_npy_f32(&render(
            kg_qs,
            &saddle,
            3,
            3,
            [0.0, 0.0, 30.0, 30.0],
            3857,
            OutputFormat::Npy
        ))[4]
            + 1e-6)
            .abs()
            < 1e-8
    );
    let center_kg = read_npy_f32(&render(
        kg_qs,
        &saddle,
        3,
        3,
        [0.0, 0.0, 0.0003, 0.0003],
        4326,
        OutputFormat::Npy,
    ))[4];
    assert!(
        center_kg.abs() > 0.0 && center_kg.abs() < 1e-4,
        "4326 Gaussian={center_kg}"
    );
    assert_eq!(
        &render(
            "url=/tmp/a.zarr&algorithm=curvature",
            &saddle,
            3,
            3,
            [0.0, 0.0, 30.0, 30.0],
            3857,
            OutputFormat::Png
        )[0..4],
        b"\x89PNG"
    );

    // 4c. Roughness and TPI match GDAL 3x3 exact formulas in Zarr.
    let spike = [10.0f32, 12.0, 14.0, 8.0, 25.0, 11.0, 6.0, 9.0, 15.0];
    for (qs, expected) in [
        ("url=/tmp/a.zarr&algorithm=roughness", 19.0f32),
        ("url=/tmp/a.zarr&algorithm=tpi", 14.375f32),
    ] {
        let got = read_npy_f32(&render(
            qs,
            &spike,
            3,
            3,
            [0.0, 0.0, 3.0, 3.0],
            3857,
            OutputFormat::Npy,
        ))[4];
        assert!(
            (got - expected).abs() < 1e-4,
            "{qs}: got={got} want={expected}"
        );
    }

    // 5. Rescaled custom JSON colormap [0, 100] matches direct lookup on [0.0, 255.0].
    let cm_qs =
        "colormap=%7B%220%22%3A%5B255%2C0%2C0%2C255%5D%2C%22255%22%3A%5B0%2C0%2C255%2C255%5D%7D";
    assert_eq!(
        render(
            &format!("url=/tmp/a.zarr&rescale=0,100&{cm_qs}"),
            &[0.0, 100.0],
            2,
            1,
            [0.0, 0.0, 2.0, 1.0],
            3857,
            OutputFormat::Png
        ),
        render(
            &format!("url=/tmp/a.zarr&{cm_qs}"),
            &[0.0, 255.0],
            2,
            1,
            [0.0, 0.0, 2.0, 1.0],
            3857,
            OutputFormat::Png
        ),
    );

    // 6. Color formula modifies rendered PNG bytes.
    assert_ne!(
        render(
            "url=/tmp/a.zarr",
            &[64.0, 128.0],
            2,
            1,
            [0.0, 0.0, 2.0, 1.0],
            3857,
            OutputFormat::Png
        ),
        render(
            "url=/tmp/a.zarr&rescale=0,255&color_formula=Gamma%20RGB%202.0",
            &[64.0, 128.0],
            2,
            1,
            [0.0, 0.0, 2.0, 1.0],
            3857,
            OutputFormat::Png
        ),
    );

    // 7. Terrarium on .npy produces 4-band uint8 (R, G, B, mask) and on .tif produces RGBA GeoTIFF.
    let npy_ter = render(
        "url=/tmp/a.zarr&algorithm=terrarium",
        &[100.0, 200.5],
        2,
        1,
        [0.0, 0.0, 2.0, 1.0],
        3857,
        OutputFormat::Npy,
    );
    let hdr_t = npy_ter.iter().position(|&b| b == b'\n').unwrap() + 1;
    let hdr_str = std::str::from_utf8(&npy_ter[10..hdr_t]).unwrap();
    assert!(
        hdr_str.contains("'|u1'") && hdr_str.contains("(4, 1, 2)"),
        "{hdr_str}"
    );
    assert_eq!(&npy_ter[hdr_t..], &[128, 128, 100, 200, 0, 128, 255, 255]);
    assert_eq!(
        &render(
            "url=/tmp/a.zarr&algorithm=terrarium",
            &[100.0, 200.5],
            2,
            1,
            [0.0, 0.0, 2.0, 1.0],
            3857,
            OutputFormat::RawF32
        )[..2],
        b"II"
    );
}

#[tokio::test]
async fn zarr_error_to_response_redacts_signed_urls_and_credentials() {
    use http_body_util::BodyExt;

    let signed = "https://user:secret@example.com/store.zarr?X-Amz-Signature=TOPSECRET#frag";
    let expected_clean = "https://example.com/store.zarr";

    let cases = vec![
        ZarrError::Forbidden(signed.into()),
        ZarrError::UpstreamRefused {
            key: signed.into(),
            status: 403,
        },
        ZarrError::UpstreamError {
            key: signed.into(),
            detail: format!("failed fetching {signed}"),
        },
        ZarrError::UpstreamTimeout {
            key: signed.into(),
            detail: format!("timeout on {signed}"),
        },
        ZarrError::NotFound { key: signed.into() },
        ZarrError::Io {
            key: signed.into(),
            message: format!("io error reading {signed}"),
        },
        ZarrError::Codec {
            codec: "byte_range".into(),
            chunk_key: signed.into(),
            detail: "overflow".into(),
        },
        ZarrError::InvalidSelection {
            detail: format!("cannot open —{signed}"),
        },
    ];

    for err in cases {
        let resp = zarr_error_to_response(&err);
        let body_bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let body_str = std::str::from_utf8(&body_bytes).unwrap();
        assert!(
            !body_str.contains("TOPSECRET"),
            "HTTP JSON body leaked signature for {err:?}: {body_str}"
        );
        assert!(
            !body_str.contains("secret"),
            "HTTP JSON body leaked password for {err:?}: {body_str}"
        );
        assert!(
            !body_str.contains("X-Amz-Signature"),
            "HTTP JSON body leaked query param for {err:?}: {body_str}"
        );
        let parsed: serde_json::Value = serde_json::from_str(body_str).unwrap();
        let detail = parsed["detail"].as_str().unwrap();
        assert!(
            detail.contains(expected_clean),
            "HTTP JSON detail should preserve clean URL {expected_clean:?}: {detail:?}"
        );
    }
}

#[test]
fn zarr_output_format_quality_tile_size_resample_and_sel_parity() {
    // 1. .f32 / .bin / .raw map to RawF32 + application/octet-stream (not PNG).
    let q_plain = parse_zarr_q("url=/tmp/a.zarr");
    for ext in ["f32", "bin", "raw"] {
        assert_eq!(
            parse_output_format(Some(ext), &q_plain).unwrap(),
            (OutputFormat::RawF32, "application/octet-stream"),
            "ext={ext}"
        );
    }
    assert_eq!(
        parse_output_format(Some("tif"), &q_plain).unwrap(),
        (OutputFormat::RawF32, "image/tiff; application=geotiff")
    );

    // 2. Unknown extension (.gif) returns 400 InvalidSelection instead of falling back to PNG.
    let gif_err = parse_output_format(Some("gif"), &q_plain).unwrap_err();
    assert_eq!(zarr_error_status(&gif_err), StatusCode::BAD_REQUEST);
    let q_gif_fmt = parse_zarr_q("url=/tmp/a.zarr&format=gif");
    let gif_fmt_err = parse_output_format(None, &q_gif_fmt).unwrap_err();
    assert_eq!(zarr_error_status(&gif_fmt_err), StatusCode::BAD_REQUEST);

    // 3. .webp?quality=40 and .jpg?quality=50 honor requested quality; invalid quality returns 400.
    let q_webp40 = parse_zarr_q("url=/tmp/a.zarr&quality=40");
    assert_eq!(
        parse_output_format(Some("webp"), &q_webp40).unwrap(),
        (
            OutputFormat::Webp {
                quality: Some(40.0)
            },
            "image/webp"
        )
    );
    let q_jpg50 = parse_zarr_q("url=/tmp/a.zarr&quality=50");
    assert_eq!(
        parse_output_format(Some("jpg"), &q_jpg50).unwrap(),
        (OutputFormat::Jpeg { quality: 50 }, "image/jpeg")
    );
    let q_bad_qual = parse_zarr_q("url=/tmp/a.zarr&quality=bogus");
    let qual_err = parse_output_format(Some("webp"), &q_bad_qual).unwrap_err();
    assert_eq!(zarr_error_status(&qual_err), StatusCode::BAD_REQUEST);

    // 4. @Nx outside 1..=4 returns 400; @2x takes precedence over tilesize= and scales TMS base_tile_size.
    let err_8x = resolve_zarr_tile_size(&q_plain, "WebMercatorQuad", 256, Some(8)).unwrap_err();
    assert_eq!(zarr_error_status(&err_8x), StatusCode::BAD_REQUEST);
    let err_0x = resolve_zarr_tile_size(&q_plain, "WebMercatorQuad", 256, Some(0)).unwrap_err();
    assert_eq!(zarr_error_status(&err_0x), StatusCode::BAD_REQUEST);
    let q_ts128 = parse_zarr_q("url=/tmp/a.zarr&tilesize=128");
    assert_eq!(
        resolve_zarr_tile_size(&q_ts128, "WebMercatorQuad", 256, Some(2)).unwrap(),
        512
    );
    assert_eq!(
        resolve_zarr_tile_size(&q_ts128, "WebMercatorQuad", 256, None).unwrap(),
        128
    );
    assert_eq!(
        resolve_zarr_tile_size(&q_plain, "Custom512", 512, Some(2)).unwrap(),
        1024
    );

    // 5. Unknown resampling= / resample= returns 400 instead of silently falling back to Nearest.
    for qs in [
        "url=/tmp/a.zarr&resampling=bogus",
        "url=/tmp/a.zarr&resample=bogus",
        "url=/tmp/a.zarr&reproject=bogus",
    ] {
        let err = zarr_render_spec_from_query(&parse_zarr_q(qs)).unwrap_err();
        assert_eq!(zarr_error_status(&err), StatusCode::BAD_REQUEST, "{qs}");
    }

    // 6. sel=a=1,b=2 comma-splitting parity with STAC without breaking ranges or multi-value lists.
    assert_eq!(
        parse_zarr_q("url=/tmp/a.zarr&sel=a=1,b=2").common.zarr_sel,
        vec!["a=1", "b=2"]
    );
    assert_eq!(
        parse_zarr_q("url=/tmp/a.zarr&sel=time=2024-01-01..2024-01-05")
            .common
            .zarr_sel,
        vec!["time=2024-01-01..2024-01-05"]
    );
    assert_eq!(
        parse_zarr_q("url=/tmp/a.zarr&sel=band=1,2").common.zarr_sel,
        vec!["band=1,2"]
    );
}

#[tokio::test]
async fn zarr_http_routes_f32_gif_scale_and_resampling_parity() {
    let dir = std::env::temp_dir().join(format!(
        "cogzilla_zarr_parity_931_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let grid: Vec<f32> = (0..16).map(|i| 10.0 + (i as f32) * 5.0).collect();
    let grid_bytes: Vec<u8> = grid.iter().flat_map(|v| v.to_le_bytes()).collect();
    cogzilla_zarr::fixture::ZarrFixtureBuilder::v2()
        .consolidated(true)
        .lat_lon_f64(&[3.5, 2.5, 1.5, 0.5], &[0.5, 1.5, 2.5, 3.5])
        .array_meta(
            "temp",
            &[4, 4],
            &[4, 4],
            "<f4",
            &["y", "x"],
            serde_json::json!("NaN"),
            serde_json::json!({}),
        )
        .chunk("temp", &[0, 0], grid_bytes)
        .write_to_dir(&dir);

    let url = dir.to_string_lossy().to_string();
    let engine = Arc::new(crate::TileEngine::new(8 * 1024 * 1024));

    // .f32 on preview returns raw little-endian float32 bytes (not PNG).
    let (st, hdrs, body) = zarr_get(&engine, &format!("/zarr/preview/4x4.f32?url={url}")).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(
        hdrs.get(hyper::header::CONTENT_TYPE).unwrap(),
        "application/octet-stream"
    );
    assert_eq!(body.len(), 4 * 4 * 4);
    assert!(!body.starts_with(b"\x89PNG"));
    let got: Vec<f32> = body
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert!((got[0] - 10.0).abs() < 1e-3 && (got[15] - 85.0).abs() < 1e-3);

    // .f32 on tile returns raw float32 bytes (256*256*4) with application/octet-stream.
    let (st_t, hdrs_t, body_t) = zarr_get(
        &engine,
        &format!("/zarr/tiles/WebMercatorQuad/0/0/0.f32?url={url}"),
    )
    .await;
    assert_eq!(st_t, StatusCode::OK);
    assert_eq!(
        hdrs_t.get(hyper::header::CONTENT_TYPE).unwrap(),
        "application/octet-stream"
    );
    assert_eq!(body_t.len(), 256 * 256 * 4);

    // .gif returns 400 on both tiles and preview.
    let (st_gif_t, _, _) = zarr_get(
        &engine,
        &format!("/zarr/tiles/WebMercatorQuad/0/0/0.gif?url={url}"),
    )
    .await;
    assert_eq!(st_gif_t, StatusCode::BAD_REQUEST);
    let (st_gif_p, _, _) = zarr_get(&engine, &format!("/zarr/preview.gif?url={url}")).await;
    assert_eq!(st_gif_p, StatusCode::BAD_REQUEST);

    // @8x returns 400.
    let (st_8x, _, _) = zarr_get(
        &engine,
        &format!("/zarr/tiles/WebMercatorQuad/0/0/0@8x.png?url={url}"),
    )
    .await;
    assert_eq!(st_8x, StatusCode::BAD_REQUEST);

    // Unknown resampling=bogus returns 422 (consistent with /cog/tiles).
    let (st_rs, _, _) = zarr_get(
        &engine,
        &format!("/zarr/tiles/WebMercatorQuad/0/0/0.png?url={url}&resampling=bogus"),
    )
    .await;
    assert_eq!(st_rs, StatusCode::UNPROCESSABLE_ENTITY);

    // .webp?quality=40 and .jpg?quality=50 succeed and differ from higher quality.
    let (st_w40, hdrs_w40, body_w40) = zarr_get(
        &engine,
        &format!("/zarr/preview/32x32.webp?url={url}&rescale=0,100&quality=40"),
    )
    .await;
    assert_eq!(st_w40, StatusCode::OK);
    assert_eq!(
        hdrs_w40.get(hyper::header::CONTENT_TYPE).unwrap(),
        "image/webp"
    );
    let (st_w100, _, body_w100) = zarr_get(
        &engine,
        &format!("/zarr/preview/32x32.webp?url={url}&rescale=0,100&quality=100"),
    )
    .await;
    assert_eq!(st_w100, StatusCode::OK);
    assert_ne!(body_w40, body_w100);

    let (st_j50, hdrs_j50, body_j50) = zarr_get(
        &engine,
        &format!("/zarr/preview/32x32.jpg?url={url}&rescale=0,100&quality=50"),
    )
    .await;
    assert_eq!(st_j50, StatusCode::OK);
    assert_eq!(
        hdrs_j50.get(hyper::header::CONTENT_TYPE).unwrap(),
        "image/jpeg"
    );
    let (st_j95, _, body_j95) = zarr_get(
        &engine,
        &format!("/zarr/preview/32x32.jpg?url={url}&rescale=0,100&quality=95"),
    )
    .await;
    assert_eq!(st_j95, StatusCode::OK);
    assert_ne!(body_j50, body_j95);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn issue_937_zarr_err_to_tiler_err_and_classify_zarr_error_agree() {
    use cogzilla_tiler::zarr::zarr_err_to_tiler_err;

    use cogzilla_tiler::ErrorKind;
    for (kind, status) in [
        (ErrorKind::Corrupt, StatusCode::BAD_REQUEST),
        (ErrorKind::InvalidInput, StatusCode::BAD_REQUEST),
        (ErrorKind::LimitExceeded, StatusCode::PAYLOAD_TOO_LARGE),
        (ErrorKind::Unsupported, StatusCode::NOT_IMPLEMENTED),
        (ErrorKind::NotFound, StatusCode::NOT_FOUND),
    ] {
        let err = ZarrError::StoreFormat {
            key: "refs.parquet".into(),
            kind,
            message: "parquet failure".into(),
        };
        assert_eq!(zarr_error_status(&err), status);
        let adapted = zarr_err_to_tiler_err(err);
        assert_eq!(
            crate::http::responses::error_to_http_response(&adapted).status(),
            status
        );
    }

    type ZarrErrCase<'a> = (fn() -> ZarrError, StatusCode, &'a str);
    let cases: Vec<ZarrErrCase<'_>> = vec![
        (
            || ZarrError::UpstreamTimeout {
                key: "https://example.com/zarr.json".into(),
                detail: "timed out".into(),
            },
            StatusCode::GATEWAY_TIMEOUT,
            "UpstreamTimeout",
        ),
        (
            || ZarrError::Forbidden("s3://blocked/store".into()),
            StatusCode::FORBIDDEN,
            "Forbidden",
        ),
        (
            || ZarrError::UpstreamRefused {
                key: "s3://private/store".into(),
                status: 403,
            },
            StatusCode::FORBIDDEN,
            "UpstreamRefused",
        ),
        (
            || ZarrError::UnsupportedCodec {
                codec: "mystery".into(),
                chunk_key: "c/0/0".into(),
                supported: SUPPORTED_CODECS,
            },
            StatusCode::NOT_IMPLEMENTED,
            "UnsupportedCodec",
        ),
        (
            || ZarrError::UnsupportedOperation {
                detail: "branch lookup".into(),
            },
            StatusCode::NOT_IMPLEMENTED,
            "UnsupportedOperation",
        ),
        (
            || ZarrError::MissingChunk {
                chunk_key: "temp/c/1/2".into(),
            },
            StatusCode::BAD_GATEWAY,
            "MissingChunk",
        ),
        (
            || ZarrError::Codec {
                codec: "zstd".into(),
                chunk_key: "data/c/0/0".into(),
                detail: "crc mismatch".into(),
            },
            StatusCode::BAD_REQUEST,
            "Codec",
        ),
        (
            || ZarrError::Io {
                key: "data/c/0/0".into(),
                message: "connection reset".into(),
            },
            StatusCode::BAD_GATEWAY,
            "Io",
        ),
        (
            || ZarrError::UpstreamError {
                key: "https://example.com/c/0/0".into(),
                detail: "truncated".into(),
            },
            StatusCode::BAD_GATEWAY,
            "UpstreamError",
        ),
        (
            || ZarrError::NotFound {
                key: "s3://bucket/missing.zarr".into(),
            },
            StatusCode::NOT_FOUND,
            "NotFound",
        ),
        (
            || ZarrError::CapExceeded {
                kind: "covering chunk count",
                computed: 512,
                cap: 256,
            },
            StatusCode::PAYLOAD_TOO_LARGE,
            "CapExceeded",
        ),
        (
            || ZarrError::ChunkTooLarge {
                chunk_key: "c/0/0".into(),
                bytes: 999,
                cap: 100,
            },
            StatusCode::PAYLOAD_TOO_LARGE,
            "ChunkTooLarge",
        ),
        (
            || ZarrError::GroupNotFound {
                path: "missing".into(),
            },
            StatusCode::BAD_REQUEST,
            "GroupNotFound",
        ),
        (
            || ZarrError::VariableNotFound {
                requested: "nope".into(),
                available: vec!["temp".into()],
            },
            StatusCode::BAD_REQUEST,
            "VariableNotFound",
        ),
        (
            || ZarrError::InvalidSelection {
                detail: "bad selection".into(),
            },
            StatusCode::BAD_REQUEST,
            "InvalidSelection",
        ),
    ];

    for (mk, expected, label) in cases {
        let direct = classify_zarr_error(&mk()).status();
        let via_tiler =
            crate::http::responses::error_to_http_response(&zarr_err_to_tiler_err(mk())).status();
        assert_eq!(direct, expected, "{label}: classify_zarr_error mismatch");
        assert_eq!(
            via_tiler, expected,
            "{label}: zarr_err_to_tiler_err -> error_to_http_response mismatch"
        );
    }

    // #3518: direct and store-adapted SourceChanged answer alike and both ask for a replay.
    let mk = || ZarrError::SourceChanged { key: "k".into() };
    assert_eq!(classify_zarr_error(&mk()).status(), StatusCode::BAD_GATEWAY);
    for resp in [
        zarr_error_to_response(&mk()),
        crate::http::responses::error_to_full_http_response(
            &cogzilla_tiler::TilerError::Zarr(mk()),
        ),
        crate::http::responses::error_to_full_http_response(&zarr_err_to_tiler_err(mk())),
    ] {
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
        assert!(resp.headers().get("x-cogzilla-retry").is_none());
        assert!(
            resp.extensions()
                .get::<crate::http::responses::RetryOnSourceChanged>()
                .is_some()
        );
    }
}

#[test]
fn issue_937_tiler_err_preserves_upstream_and_not_implemented_statuses() {
    use cogzilla_tiler::IoError;
    use cogzilla_tiler::TilerError;

    let cases: Vec<(TilerError, StatusCode, &str)> = vec![
        (
            TilerError::Upstream("upstream 502".into()),
            StatusCode::BAD_GATEWAY,
            "BadGateway",
        ),
        (
            TilerError::RequestTimeout("upstream timed out".into()),
            StatusCode::REQUEST_TIMEOUT,
            "RequestTimeout",
        ),
        (
            TilerError::NotImplemented("unsupported codec".into()),
            StatusCode::NOT_IMPLEMENTED,
            "NotImplemented",
        ),
        (
            TilerError::NotFound("missing".into()),
            StatusCode::NOT_FOUND,
            "NotFound",
        ),
        (
            TilerError::Io(IoError::Forbidden("ssrf".into())),
            StatusCode::FORBIDDEN,
            "Io(Forbidden)",
        ),
        (
            TilerError::Io(IoError::Fs(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                "timed out",
            ))),
            StatusCode::GATEWAY_TIMEOUT,
            "Io(TimedOut)",
        ),
        (
            TilerError::Shared(Arc::new(TilerError::Upstream("shared 502".into()))),
            StatusCode::BAD_GATEWAY,
            "Shared(BadGateway)",
        ),
    ];

    for (err, expected, label) in cases {
        let resp = crate::http::responses::error_to_http_response(&err);
        assert_eq!(resp.status(), expected, "{label}: unexpected HTTP status");
    }
}

#[tokio::test]
async fn issue_1215_zarr_query_validation_and_bidx_bounds() {
    let dir = std::env::temp_dir().join(format!(
        "cogzilla_zarr_issue_1215_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let i32_bytes = |xs: &[i32]| -> Vec<u8> { xs.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let f32_bytes = |xs: &[f32]| -> Vec<u8> { xs.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let grid: Vec<f32> = (0..16).map(|i| 10.0 + (i as f32) * 5.0).collect();
    let stack: Vec<f32> = (0..48).map(|i| 10.0 + (i as f32) * 2.0).collect();
    cogzilla_zarr::fixture::ZarrFixtureBuilder::v2()
        .consolidated(true)
        .lat_lon_f64(&[3.5, 2.5, 1.5, 0.5], &[0.5, 1.5, 2.5, 3.5])
        .array_meta(
            "band",
            &[3],
            &[3],
            "<i4",
            &["band"],
            serde_json::Value::Null,
            serde_json::json!({}),
        )
        .chunk("band", &[0], i32_bytes(&[1, 2, 3]))
        .array_meta(
            "temp",
            &[4, 4],
            &[4, 4],
            "<f4",
            &["y", "x"],
            serde_json::json!("NaN"),
            serde_json::json!({}),
        )
        .chunk("temp", &[0, 0], f32_bytes(&grid))
        .array_meta(
            "stack",
            &[3, 4, 4],
            &[3, 4, 4],
            "<f4",
            &["band", "y", "x"],
            serde_json::json!("NaN"),
            serde_json::json!({}),
        )
        .chunk("stack", &[0, 0, 0], f32_bytes(&stack))
        .write_to_dir(&dir);

    let url = dir.to_string_lossy().to_string();
    let engine = Arc::new(crate::TileEngine::new(8 * 1024 * 1024));

    // Every invalid query parameter from #1215 must return 422 Unprocessable Entity.
    let invalid_422 = [
        ("colormap_name", "colormap_name=viridiss"),
        ("rescale", "rescale=abc"),
        ("nodata", "nodata=x"),
        ("return_mask", "return_mask=maybe"),
        ("unscale", "unscale=maybe"),
        ("max_size", "max_size=abc"),
        ("buffer", "buffer=abc"),
        ("bidx", "bidx=0"),
        ("resampling", "resampling=bogus"),
        ("algorithm", "algorithm=nope"),
        ("tilesize", "tilesize=abc"),
        ("padding", "padding=999"),
        ("padding", "padding=abc"),
    ];
    for (param, qs) in invalid_422 {
        let uri = format!("/zarr/tiles/WebMercatorQuad/0/0/0.png?url={url}&variable=temp&{qs}");
        let (st, _, body) = zarr_get(&engine, &uri).await;
        assert_eq!(
            st,
            StatusCode::UNPROCESSABLE_ENTITY,
            "expected 422 for {qs}, got {st} with body {}",
            String::from_utf8_lossy(&body)
        );
        let v: Value = serde_json::from_slice(&body).expect("422 body must be JSON");
        assert_eq!(
            v["detail"][0]["loc"],
            json!(["query", param]),
            "expected loc [\"query\", \"{param}\"] for {qs}, got {v}"
        );
    }

    // Out-of-range bidx must return 400 Bad Request (consistent with /cog/tiles).
    for (var, bidx) in [("temp", 99), ("stack", 4)] {
        let uri =
            format!("/zarr/tiles/WebMercatorQuad/0/0/0.png?url={url}&variable={var}&bidx={bidx}");
        let (st, _, body) = zarr_get(&engine, &uri).await;
        assert_eq!(
            st,
            StatusCode::BAD_REQUEST,
            "expected 400 for variable={var}&bidx={bidx}, got {st} with body {}",
            String::from_utf8_lossy(&body)
        );
    }

    // Valid Zarr queries across routes must still succeed with 200 OK.
    let valid_uris = [
        format!(
            "/zarr/tiles/WebMercatorQuad/0/0/0.png?url={url}&variable=temp&colormap_name=viridis&rescale=0,100&nodata=-9999&return_mask=true&unscale=false&buffer=0.5&bidx=1&resampling=bilinear&tilesize=256&padding=16"
        ),
        format!("/zarr/tiles/WebMercatorQuad/0/0/0.png?url={url}&variable=stack&bidx=2"),
        format!(
            "/zarr/preview.png?url={url}&variable=temp&max_size=64&width=32&height=32&dst_crs=EPSG:3857"
        ),
        format!("/zarr/statistics?url={url}&variable=temp&expression=b1*2&p=50"),
        format!("/zarr/point/1.5,1.5?url={url}&variable=temp&coord_crs=EPSG:4326"),
    ];
    for uri in valid_uris {
        let (st, _, body) = zarr_get(&engine, &uri).await;
        assert_eq!(
            st,
            StatusCode::OK,
            "expected 200 for valid Zarr query {uri}, got {st} with body {}",
            String::from_utf8_lossy(&body)
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn zarr_info_and_point_resolve_and_refuse_crs_attrs_issue_1266() {
    use serde_json::{Value, json};

    let base = std::env::temp_dir().join(format!("cogzilla_zarr_crs_1266_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();

    let write_utm_store = |name: &str, group_attrs: Value| -> String {
        let dir = base.join(name);
        let xs: Vec<f64> = (0..4).map(|i| 400_000.0 + (i as f64) * 30.0).collect();
        let ys: Vec<f64> = (0..4).map(|i| 3_800_000.0 - (i as f64) * 30.0).collect();
        let vals: Vec<u8> = (0..16)
            .flat_map(|i| (100.0 + i as f32).to_le_bytes())
            .collect();
        cogzilla_zarr::fixture::ZarrFixtureBuilder::v3()
            .consolidated(true)
            .group_attrs(group_attrs)
            .coord_f64("x", &xs, json!({}))
            .coord_f64("y", &ys, json!({}))
            .array_meta(
                "band",
                &[4, 4],
                &[4, 4],
                "float32",
                &["y", "x"],
                json!("NaN"),
                json!({}),
            )
            .chunk("band", &[0, 0], vals)
            .write_to_dir(&dir);
        dir.to_string_lossy().to_string()
    };

    let engine = Arc::new(crate::TileEngine::new(8 * 1024 * 1024));
    let wkt2_utm11 = r#"PROJCRS["WGS 84 / UTM zone 11N",ID["EPSG",32611]]"#;

    // 1. Valid CRS metadata variants -> 200 with EPSG:32611 and working /zarr/point
    let resolved_cases = [
        ("crs_str", json!({"crs": "EPSG:32611"})),
        ("proj_wkt2", json!({"proj:wkt2": wkt2_utm11})),
        (
            "proj_projjson",
            json!({"proj:projjson": {"type": "ProjectedCRS", "id": {"authority": "EPSG", "code": 32611}}}),
        ),
        ("proj_epsg_str", json!({"proj:epsg": "32611"})),
        ("epsg_str", json!({"epsg": "32611"})),
    ];
    // Compute a WGS84 lon/lat inside the UTM 11N grid (400045, 3799955)
    let (lon, lat) = CrsModel::from_epsg(32611)
        .unwrap()
        .to_lonlat_deg_raw(400_045.0, 3_799_955.0);

    for (name, attrs) in resolved_cases {
        let url = write_utm_store(name, attrs);
        let (st, _, body) = zarr_get(&engine, &format!("/zarr/info?url={url}&variable=band")).await;
        assert_eq!(
            st,
            StatusCode::OK,
            "{name}: expected 200 on /zarr/info, got {st} body={}",
            String::from_utf8_lossy(&body)
        );
        let info: Value = serde_json::from_slice(&body).unwrap();
        let crs_str = info["crs"].as_str().unwrap_or_default();
        assert!(
            crs_str.contains("32611"),
            "{name}: expected EPSG:32611 in /zarr/info, got {info}"
        );

        let (pst, _, pbody) = zarr_get(
            &engine,
            &format!("/zarr/point/{lon:.6},{lat:.6}?url={url}&variable=band"),
        )
        .await;
        assert_eq!(
            pst,
            StatusCode::OK,
            "{name}: expected 200 on /zarr/point, got {pst} body={}",
            String::from_utf8_lossy(&pbody)
        );
    }

    // 2. Uninterpretable CRS attributes & CRS-less UTM store -> 400 naming the attribute
    let refused_cases = [
        (
            "bad_wkt2",
            "proj:wkt2",
            json!({"proj:wkt2": r#"PROJCRS["Custom",CS[Cartesian,2]]"#}),
        ),
        (
            "bad_projjson",
            "proj:projjson",
            json!({"proj:projjson": {"type": "ProjectedCRS", "name": "Custom"}}),
        ),
        (
            "bad_proj_code",
            "proj:code",
            json!({"proj:code": "urn:ogc:def:crs:EPSG::32611"}),
        ),
        (
            "bad_proj_epsg",
            "proj:epsg",
            json!({"proj:epsg": "not-a-code"}),
        ),
        ("bad_crs", "crs", json!({"crs": "custom-crs"})),
        ("no_crs_utm", "missing", json!({})),
    ];
    for (name, expected_attr, attrs) in refused_cases {
        let url = write_utm_store(name, attrs);
        let (st, _, body) = zarr_get(&engine, &format!("/zarr/info?url={url}&variable=band")).await;
        let text = String::from_utf8_lossy(&body);
        assert_eq!(
            st,
            StatusCode::BAD_REQUEST,
            "{name}: expected 400 on /zarr/info, got {st} body={text}"
        );
        assert!(
            text.contains(expected_attr),
            "{name}: expected 400 body to name {expected_attr:?}, got {text}"
        );
    }

    let _ = std::fs::remove_dir_all(&base);
}

/// #3484: an origin timeout while sampling for `rescale=auto` must not become a 400.
#[tokio::test]
async fn auto_rescale_reports_origin_timeout_like_fixed_rescale_3484() {
    use super::test_fixtures::{make_temp_dir, write_geo_zarr_v3_grid};
    use cogzilla_io::test_http::{MockHttpServer, MockResponse};
    let tmp = make_temp_dir("auto_504");
    write_geo_zarr_v3_grid(
        &tmp.0,
        &[-90.0, 90.0],
        &[45.0, -45.0],
        &[0.0, 1.0, 2.0, 3.0],
    );
    let root = tmp.0.clone();
    let srv = MockHttpServer::spawn(move |req| {
        let path = req.path.trim_start_matches('/');
        if path.starts_with("band/c/") {
            return MockResponse::status(504, "");
        }
        match std::fs::read(root.join(path)) {
            Ok(blob) => MockResponse::ok(blob),
            Err(_) => MockResponse::status(404, ""),
        }
    })
    .await;
    let engine = Arc::new(crate::TileEngine::new(1024 * 1024));
    let url = format!("http://{}", srv.addr());
    for (query, expected) in [
        ("rescale=0,250", StatusCode::GATEWAY_TIMEOUT),
        ("rescale=auto", StatusCode::GATEWAY_TIMEOUT),
        ("rescale=auto&bidx=7", StatusCode::BAD_REQUEST),
    ] {
        let uri = format!("/zarr/tiles/WebMercatorQuad/0/0/0.png?url={url}&variable=band&{query}");
        let (status, _, body) = zarr_get(&engine, &uri).await;
        assert_eq!(
            status,
            expected,
            "{query}: {}",
            String::from_utf8_lossy(&body)
        );
    }
}

/// A 1024×1024 global float32 store in one shard of four 512×512 inner chunks, all `value`.
/// The shard exceeds the whole-shard probe, so inner chunks are fetched with `If-Match`.
fn sharded_global_store_3518(value: f32) -> HashMap<String, Vec<u8>> {
    use cogzilla_zarr::fixture::{ZarrFixtureBuilder, shard_bytes};
    let xs: Vec<f64> = (0..1024)
        .map(|i| -180.0 + (f64::from(i) + 0.5) * 360.0 / 1024.0)
        .collect();
    let ys: Vec<f64> = (0..1024)
        .map(|i| 85.0 - (f64::from(i) + 0.5) * 170.0 / 1024.0)
        .collect();
    let inner: Vec<u8> = value.to_le_bytes().repeat(512 * 512);
    let meta = serde_json::json!({
        "zarr_format": 3, "node_type": "array", "data_type": "float32",
        "shape": [1024, 1024], "dimension_names": ["y", "x"], "fill_value": "NaN",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1024, 1024]}},
        "chunk_key_encoding": {"name": "default"},
        "codecs": [{"name": "sharding_indexed", "configuration": {
            "chunk_shape": [512, 512],
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "index_codecs": [{"name": "bytes", "configuration": {"endian": "little"}}]
        }}]
    });
    ZarrFixtureBuilder::v3()
        .consolidated(true)
        .group_attrs(serde_json::json!({"crs": "EPSG:4326"}))
        .coord_f64("x", &xs, serde_json::json!({}))
        .coord_f64("y", &ys, serde_json::json!({}))
        .meta_file("band/zarr.json", meta)
        .raw_file("band/c/0/0", shard_bytes(&[Some(inner.as_slice()); 4]))
        .build_files()
        .into_iter()
        .collect()
}

/// Serve [`sharded_global_store_3518`] with `before`, replacing the shard with `after` under a new
/// `ETag` on each of the first `changes` conditional reads (`412`).
async fn spawn_changing_shard_server_3518(
    before: f32,
    after: f32,
    changes: usize,
) -> (
    String,
    Arc<std::sync::atomic::AtomicUsize>,
    cogzilla_io::test_http::MockHttpServer,
) {
    use cogzilla_io::test_http::{MockHttpServer, MockResponse};
    let old = sharded_global_store_3518(before);
    let new = sharded_global_store_3518(after);
    let changed = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let seen = Arc::clone(&changed);
    let srv = MockHttpServer::spawn(move |req| {
        let key = req.path.trim_start_matches('/');
        let is_shard = key == "band/c/0/0";
        let mut n = seen.load(Ordering::SeqCst);
        let conflict = is_shard && n < changes && req.header("if-match").is_some();
        if conflict {
            n = seen.fetch_add(1, Ordering::SeqCst) + 1;
        }
        let files = if n == 0 { &old } else { &new };
        let Some(blob) = files.get(key) else {
            return MockResponse::status(404, "");
        };
        let resp = if conflict {
            MockResponse::status(412, [])
        } else {
            MockResponse::range_bytes(&req, blob)
        };
        resp.header("ETag", format!("\"v{n}\""))
    })
    .await;
    (srv.url(), changed, srv)
}

/// #3518: a shard that keeps changing through the sharding layer's own retry surfaces
/// `SourceChanged`; the router must then replay the request and serve the new data.
#[tokio::test]
async fn zarr_get_retries_when_shard_changes_mid_read_3518() {
    for route in [
        "/zarr/point/10,10?",
        "/zarr/tiles/WebMercatorQuad/0/0/0.npy?",
        "/zarr/bbox/-20,-20,20,20/16x16.npy?",
        "/zarr/preview.npy?max_size=64&",
        "/zarr/statistics?",
        "/zarr/coverage?",
        "/zarr/wms?service=WMS&version=1.3.0&request=GetFeatureInfo&layers=zarr&query_layers=zarr\
         &styles=&crs=EPSG:4326&bbox=-20,-20,20,20&width=16&height=16&format=image/png&i=8&j=8\
         &info_format=application/json&",
        "/zarr/wms?service=WMS&version=1.3.0&request=GetMap&layers=zarr&styles=&crs=EPSG:4326\
         &bbox=-20,-20,20,20&width=16&height=16&format=image/png&rescale=0,10&",
    ] {
        let get = async |url: &str| {
            let engine = Arc::new(crate::TileEngine::new(1024 * 1024));
            zarr_get(&engine, &format!("{route}url={url}&variable=band")).await
        };
        let (fresh_url, _, _fresh_srv) = spawn_changing_shard_server_3518(7.0, 7.0, 0).await;
        let (fresh_status, _, fresh_body) = get(&fresh_url).await;
        let msg = String::from_utf8_lossy(&fresh_body);
        assert_eq!(fresh_status, StatusCode::OK, "{route}: {msg}");

        let (url, changed, _srv) = spawn_changing_shard_server_3518(1.0, 7.0, 2).await;
        let (status, _, body) = get(&url).await;
        assert_eq!(
            changed.load(Ordering::SeqCst),
            2,
            "{route}: shard never changed"
        );
        assert_eq!(
            status,
            StatusCode::OK,
            "{route}: {}",
            String::from_utf8_lossy(&body)
        );
        assert_eq!(body, fresh_body, "{route}: stale data after retry");
    }
}

/// `resampling=` governs a same-CRS read and `reproject=` a warp, whatever the query order.
/// `OGC:CRS84` is not `EPSG:4326`, so `WorldCRS84Quad` is a warp (#3289).
#[tokio::test]
async fn zarr_tiles_route_resampling_and_reproject_by_crs_3289() {
    let mut wrong = Vec::new();
    let dir = super::test_fixtures::make_temp_dir("resample_route");
    let vals: [f32; 16] = std::array::from_fn(|i| (i * i) as f32);
    let url = super::test_fixtures::write_geo_zarr_v3(&dir.0, &vals);
    let engine = Arc::new(crate::TileEngine::new(4 * 1024 * 1024));
    for (tile, warps) in [
        ("WebMercatorQuad/6/32/31", true),
        ("WorldCRS84Quad/5/32/15", true),
        ("WGS1984Quad/5/32/15", false),
    ] {
        for ext in ["npy", "tif"] {
            let get = async |query: &str| {
                let uri = format!("/zarr/tiles/{tile}.{ext}?url={url}&variable=band&{query}");
                let (status, _, body) = zarr_get(&engine, &uri).await;
                let msg = String::from_utf8_lossy(&body);
                assert_eq!(status, StatusCode::OK, "{uri}: {msg}");
                body
            };
            let nearest = get("resampling=nearest&reproject=nearest").await;
            let bilinear = get("resampling=bilinear&reproject=bilinear").await;
            assert_ne!(
                nearest, bilinear,
                "{tile}.{ext}: fixture cannot tell modes apart"
            );
            let want = if warps { &bilinear } else { &nearest };
            for query in [
                "reproject=bilinear&resampling=nearest",
                "resampling=nearest&reproject=bilinear",
                "reproject=bilinear&resample=nearest",
            ] {
                if get(query).await != *want {
                    wrong.push(format!("{tile}.{ext}?{query}"));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "wrong pixels for {wrong:#?}");
}

/// The other Zarr routes: a window in the source CRS reads with `resampling=`, a warped one with
/// `reproject=`, and vector tiles keep their default unless the governing parameter is set (#3289).
#[tokio::test]
async fn zarr_bbox_preview_and_vector_routes_resampling_by_crs_3289() {
    let dir = super::test_fixtures::make_temp_dir("resample_window");
    let vals: [f32; 16] = std::array::from_fn(|i| (i * i) as f32);
    let url = super::test_fixtures::write_geo_zarr_v3(&dir.0, &vals);
    let engine = Arc::new(crate::TileEngine::new(4 * 1024 * 1024));
    let get = async |route: &str, query: &str| {
        let sep = if route.contains('?') { '&' } else { '?' };
        let uri = format!("/zarr/{route}{sep}url={url}&variable=band&{query}");
        let (status, _, body) = zarr_get(&engine, &uri).await;
        let msg = String::from_utf8_lossy(&body);
        assert_eq!(status, StatusCode::OK, "{uri}: {msg}");
        body
    };
    for (route, warps) in [
        ("bbox/0,0,4,4/16x16.npy", false),
        ("bbox/0,0,4,4/16x16.npy?dst_crs=EPSG:3857", true),
        ("preview/16x16.npy", false),
    ] {
        let nearest = get(route, "resampling=nearest&reproject=nearest").await;
        let bilinear = get(route, "resampling=bilinear&reproject=bilinear").await;
        assert_ne!(nearest, bilinear, "{route}: modes look alike");
        let want = if warps { &bilinear } else { &nearest };
        for query in [
            "reproject=bilinear&resampling=nearest",
            "resampling=nearest&reproject=bilinear",
        ] {
            assert!(get(route, query).await == *want, "{route} {query}");
        }
    }

    // Contour default is bilinear; only the parameter that governs the warp overrides it.
    for (tile, governing, other) in [
        ("WorldCRS84Quad/5/32/15", "reproject", "resampling"),
        ("WGS1984Quad/5/32/15", "resampling", "reproject"),
    ] {
        let route = format!("tiles/{tile}.geojson?algorithm=contours&increment=20");
        let default = get(&route, "").await;
        let bilinear = get(&route, "resampling=bilinear&reproject=bilinear").await;
        let nearest = get(&route, "resampling=nearest&reproject=nearest").await;
        assert_eq!(default, bilinear, "{tile}");
        assert_ne!(default, nearest, "{tile}: modes look alike");
        let ignored = get(&route, &format!("{other}=nearest")).await;
        assert_eq!(ignored, default, "{tile}: {other}= applied");
        let applied = get(&route, &format!("{governing}=nearest")).await;
        assert_eq!(applied, nearest, "{tile}: {governing}= ignored");
    }
}

#[tokio::test]
async fn zarr_feature_route_resampling_by_crs_3289() {
    let dir = super::test_fixtures::make_temp_dir("resample_feature");
    let vals: [f32; 16] = std::array::from_fn(|i| (i * i) as f32);
    let url = super::test_fixtures::write_geo_zarr_v3(&dir.0, &vals);
    let engine = Arc::new(crate::TileEngine::new(4 * 1024 * 1024));
    let polygon = r#"{"type":"Polygon","coordinates":[[[0,0],[4,0],[4,4],[0,4],[0,0]]]}"#;
    for (crs, warps) in [("", false), ("&dst_crs=EPSG:3857", true)] {
        let get = async |query: &str| {
            let uri = format!("/zarr/feature/16x16.npy?url={url}&variable=band{crs}&{query}");
            let body = Bytes::from_static(polygon.as_bytes());
            let (status, _, body) = zarr_req(&engine, Method::POST, &uri, None, body).await;
            let msg = String::from_utf8_lossy(&body);
            assert_eq!(status, StatusCode::OK, "{uri}: {msg}");
            body
        };
        let nearest = get("resampling=nearest&reproject=nearest").await;
        let bilinear = get("resampling=bilinear&reproject=bilinear").await;
        assert_ne!(nearest, bilinear, "{crs}: modes look alike");
        let want = if warps { &bilinear } else { &nearest };
        for query in [
            "reproject=bilinear&resampling=nearest",
            "resampling=nearest&reproject=bilinear",
        ] {
            assert!(get(query).await == *want, "{crs}&{query}");
        }
    }
}

#[tokio::test]
async fn zarr_statistics_route_resampling_by_crs_3289() {
    let dir_geo = super::test_fixtures::make_temp_dir("resample_stats_geo");
    let dir_proj = super::test_fixtures::make_temp_dir("resample_stats_3857");
    let vals: [f32; 16] = std::array::from_fn(|i| (i * i) as f32);
    let url_geo = super::test_fixtures::write_geo_zarr_v3(&dir_geo.0, &vals);
    let band_bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    cogzilla_zarr::fixture::ZarrFixtureBuilder::v3()
        .consolidated(true)
        .group_attrs(serde_json::json!({"crs": "EPSG:3857"}))
        .coord_f64(
            "x",
            &[50_000.0, 150_000.0, 250_000.0, 350_000.0],
            serde_json::json!({}),
        )
        .coord_f64(
            "y",
            &[350_000.0, 250_000.0, 150_000.0, 50_000.0],
            serde_json::json!({}),
        )
        .array_meta(
            "band",
            &[4, 4],
            &[4, 4],
            "float32",
            &["y", "x"],
            serde_json::json!("NaN"),
            serde_json::json!({}),
        )
        .chunk("band", &[0, 0], band_bytes)
        .write_to_dir(&dir_proj.0);
    let url_proj = dir_proj.0.to_string_lossy().to_string();

    let engine = Arc::new(crate::TileEngine::new(4 * 1024 * 1024));
    let polygon =
        r#"{"type":"Polygon","coordinates":[[[0.5,0.5],[3.0,0.5],[3.0,3.0],[0.5,3.0],[0.5,0.5]]]}"#;
    for (label, url, crs, warps) in [
        ("geo_default_wgs84", &url_geo, "", false),
        ("geo_dst_3857", &url_geo, "&dst_crs=EPSG:3857", true),
        ("proj_default_wgs84", &url_proj, "", true),
        ("proj_dst_3857", &url_proj, "&dst_crs=EPSG:3857", false),
    ] {
        let post = async |query: &str| {
            let uri =
                format!("/zarr/statistics?url={url}&variable=band&width=16&height=16{crs}&{query}");
            let body = Bytes::from_static(polygon.as_bytes());
            let (status, _, body) = zarr_req(&engine, Method::POST, &uri, None, body).await;
            let msg = String::from_utf8_lossy(&body);
            assert_eq!(status, StatusCode::OK, "{label} {uri}: {msg}");
            body
        };
        let nearest = post("resampling=nearest&reproject=nearest").await;
        let bilinear = post("resampling=bilinear&reproject=bilinear").await;
        assert_ne!(nearest, bilinear, "{label}: modes look alike");
        let want = if warps { &bilinear } else { &nearest };
        for query in [
            "reproject=bilinear&resampling=nearest",
            "resampling=nearest&reproject=bilinear",
        ] {
            assert_eq!(post(query).await, *want, "{label} {query}");
        }
    }
}

#[tokio::test]
async fn zarr_bbox_and_feature_are_sized_from_the_native_grid_3191() {
    let dir = super::test_fixtures::make_temp_dir("native_sizing_3191");
    // Pixels of 0.1 by 0.05 degrees over (-3, -3, 3, 3).
    let xs: Vec<f64> = (0..60).map(|i| -2.95 + 0.1 * f64::from(i)).collect();
    let ys: Vec<f64> = (0..120).map(|i| 2.975 - 0.05 * f64::from(i)).collect();
    let url = super::test_fixtures::write_geo_zarr_v3_grid(&dir.0, &xs, &ys, &vec![1.0; 60 * 120]);
    let engine = Arc::new(crate::TileEngine::new(4 * 1024 * 1024));
    let polygon = br#"{"type":"Polygon","coordinates":[[[-2.22,-0.95],[0.84,-0.95],[0.84,0.83],[-2.22,0.83],[-2.22,-0.95]]]}"#;
    for (size, height, width) in [
        ("", 36, 31),
        ("width=41&height=13", 13, 41),
        ("width=37", 44, 37),
        ("height=23", 23, 20),
        ("max_size=29", 29, 25),
        ("max_size=3000", 36, 31),
        ("max_size=0", 36, 31),
    ] {
        for (method, route) in [
            (Method::GET, "bbox/-2.22,-0.95,0.84,0.83.npy"),
            (Method::POST, "feature.npy"),
        ] {
            let uri = format!("/zarr/{route}?url={url}&variable=band&{size}");
            let body = if method == Method::POST {
                Bytes::from_static(polygon)
            } else {
                Bytes::new()
            };
            let (status, _, npy) =
                crate::http::test_support::send_req(&engine, method, &uri, &[], body).await;
            assert_eq!(status, StatusCode::OK, "{uri}");
            let shape = cogzilla_raster::parse_npy_header(&npy).unwrap().shape;
            assert_eq!(shape[1..], [height, width], "{uri}");
        }
    }
}

#[tokio::test]
async fn zarr_vector_bbox_is_sized_from_the_native_grid_3191() {
    let dir = super::test_fixtures::make_temp_dir("vector_sizing_3191");
    let xs: Vec<f64> = (0..20).map(|i| 0.05 + 0.1 * f64::from(i)).collect();
    let ys: Vec<f64> = (0..40).map(|i| 1.975 - 0.05 * f64::from(i)).collect();
    let url = super::test_fixtures::write_geo_zarr_v3_grid(&dir.0, &xs, &ys, &vec![1.0; 800]);
    let engine = Arc::new(crate::TileEngine::new(4 * 1024 * 1024));
    let uri = format!(
        "/zarr/bbox/0.5,0.5,1.5,1.5.npy?url={url}&variables=band,band&algorithm=divergence"
    );
    let (status, _, npy) = zarr_get(&engine, &uri).await;
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&npy));
    let shape = cogzilla_raster::parse_npy_header(&npy).unwrap().shape;
    assert_eq!(shape[1..], [20, 10]);
}
