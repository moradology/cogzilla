use super::*;
use crate::http::query::parse_query;

use crate::tile_cache::CachedTile;
use cogzilla_pmtiles::{PmTilesBuilder, PmTilesMetadata, TerrainEncoding, TileType};
use cogzilla_tiler::encode::encode_rgba_output;
use http_body_util::BodyExt;

use hyper::header::ALLOW;
use hyper::header::{ACCESS_CONTROL_ALLOW_ORIGIN, CACHE_CONTROL, CONTENT_TYPE, ETAG};

use std::sync::atomic::Ordering;

use crate::http::test_support::TempTestFile;

struct TempPmTiles;
impl TempPmTiles {
    fn write(tag: &str, bytes: &[u8]) -> TempTestFile {
        TempTestFile::write_bytes(tag, "pmtiles", bytes)
    }
}

fn solid_rgba_png(dim: usize, rgba: [u8; 4]) -> Vec<u8> {
    let mut pixels = Vec::with_capacity(dim * dim * 4);
    for _ in 0..(dim * dim) {
        pixels.extend_from_slice(&rgba);
    }
    encode_rgba_output(dim, dim, &pixels, OutputFormat::Png, true).to_vec()
}

async fn send_req(
    engine: &Arc<TileEngine>,
    method: Method,
    uri: &str,
    if_none_match: Option<&str>,
) -> (StatusCode, hyper::HeaderMap, Bytes) {
    let hdrs: Vec<(&str, &str)> = if_none_match
        .into_iter()
        .map(|v| ("if-none-match", v))
        .collect();
    crate::http::test_support::send_req(engine, method, uri, &hdrs, Bytes::new()).await
}

#[test]
fn require_pmtiles_tms_accepts_web_mercator_and_rejects_others() {
    assert!(require_pmtiles_tms("WebMercatorQuad").is_ok());

    let err_other = require_pmtiles_tms("WorldCRS84Quad").unwrap_err();
    match err_other {
        TilerError::BadRequest(msg) => {
            assert!(
                msg.contains("only support WebMercatorQuad"),
                "unexpected msg: {msg}"
            );
        }
        other => panic!("expected BadRequest, got {other:?}"),
    }

    let err_unknown = require_pmtiles_tms("NonExistentQuad99").unwrap_err();
    match err_unknown {
        TilerError::BadRequest(msg) => {
            assert!(msg.contains("is not supported"), "unexpected msg: {msg}");
        }
        other => panic!("expected BadRequest, got {other:?}"),
    }
}

#[test]
fn attach_optional_meta_respects_include_name_and_skips_none() {
    let meta = PmTilesMetadata {
        name: Some("My Archive".into()),
        description: Some("Synthetic description".into()),
        attribution: Some("Test Attribution".into()),
        vector_layers: Some(json!([{"id": "roads"}])),
        ..PmTilesMetadata::default()
    };

    let mut with_name = json!({"driver": "PMTiles"});
    for (key, value) in optional_meta(&meta, true) {
        with_name[key] = value;
    }
    assert_eq!(with_name["name"], json!("My Archive"));
    assert_eq!(with_name["description"], json!("Synthetic description"));
    assert_eq!(with_name["attribution"], json!("Test Attribution"));
    assert_eq!(with_name["vector_layers"], json!([{"id": "roads"}]));

    let mut without_name = json!({"name": "fallback"});
    for (key, value) in optional_meta(&meta, false) {
        without_name[key] = value;
    }
    assert_eq!(without_name["name"], json!("fallback"));
    assert_eq!(without_name["description"], json!("Synthetic description"));
    assert_eq!(without_name["attribution"], json!("Test Attribution"));
    assert_eq!(without_name["vector_layers"], json!([{"id": "roads"}]));

    let empty_meta = PmTilesMetadata::default();
    let mut untouched = json!({"driver": "PMTiles"});
    for (key, value) in optional_meta(&empty_meta, true) {
        untouched[key] = value;
    }
    assert_eq!(untouched, json!({"driver": "PMTiles"}));
}

#[test]
fn has_explicit_tilesize_detects_all_size_and_scale_keys() {
    for qs in ["tile_size=512", "tilesize=256", "size=128", "scale=2"] {
        let pq = parse_query(Some(qs));
        assert!(pq.has_explicit_tile_size(), "expected true for '{qs}'");
    }
    for qs in ["", "url=foo.pmtiles", "buffer=4&rescale=0,255"] {
        let pq = parse_query((!qs.is_empty()).then_some(qs));
        assert!(!pq.has_explicit_tile_size(), "expected false for '{qs}'");
    }
}

#[tokio::test]
async fn can_zero_decode_passthrough_checks_format_and_all_disqualifiers() {
    let mut png_builder = PmTilesBuilder::new(TileType::Png);
    png_builder
        .add_tile(0, 0, 0, solid_rgba_png(2, [10, 20, 30, 255]))
        .unwrap();
    let png_file = TempPmTiles::write("passthrough_png", &png_builder.build().unwrap());

    let mut mvt_builder = PmTilesBuilder::new(TileType::Mvt)
        .with_metadata(json!({"vector_layers": [{"id": "test", "fields": {}}]}));
    mvt_builder.add_tile(0, 0, 0, vec![0x1a, 0x00]).unwrap();
    let mvt_file = TempPmTiles::write("passthrough_mvt", &mvt_builder.build().unwrap());

    let engine = TileEngine::new(0);
    let png_arch = open_pmtiles(&engine.store, &engine.tiler.pmtiles, &png_file.url())
        .await
        .unwrap();
    let mvt_arch = open_pmtiles(&engine.store, &engine.tiler.pmtiles, &mvt_file.url())
        .await
        .unwrap();

    let empty_pq = parse_query(None);

    let can_zero_decode_passthrough =
        |archive: &OpenedPmTiles,
         scale,
         ext: Option<&str>,
         pq: &ParsedQuery,
         encoding: Option<TerrainEncoding>| {
            passthrough_content_type(
                archive.header.tile_type,
                scale,
                ext.or(pq.format_param.as_deref()),
                pq,
                encoding,
            )
            .is_some()
        };

    // Allowed passthrough cases
    assert!(can_zero_decode_passthrough(
        &png_arch, None, None, &empty_pq, None
    ));
    assert!(can_zero_decode_passthrough(
        &png_arch,
        Some(1),
        Some("png"),
        &empty_pq,
        None
    ));
    assert!(can_zero_decode_passthrough(
        &png_arch,
        None,
        Some("PNG"),
        &empty_pq,
        None
    ));
    assert!(can_zero_decode_passthrough(
        &png_arch,
        None,
        None,
        &parse_query(Some("format=png")),
        None
    ));
    assert!(can_zero_decode_passthrough(
        &mvt_arch, None, None, &empty_pq, None
    ));
    assert!(can_zero_decode_passthrough(
        &mvt_arch,
        None,
        Some("pbf"),
        &empty_pq,
        None
    ));
    assert!(can_zero_decode_passthrough(
        &mvt_arch,
        None,
        Some("mvt"),
        &empty_pq,
        None
    ));

    // Mismatched format
    assert!(!can_zero_decode_passthrough(
        &png_arch,
        None,
        Some("webp"),
        &empty_pq,
        None
    ));
    assert!(!can_zero_decode_passthrough(
        &png_arch,
        None,
        None,
        &parse_query(Some("format=jpeg")),
        None
    ));

    // Scale != 1 disqualifies passthrough
    assert!(!can_zero_decode_passthrough(
        &png_arch,
        Some(2),
        Some("png"),
        &empty_pq,
        None
    ));

    // Terrain encoding param disqualifies passthrough
    assert!(!can_zero_decode_passthrough(
        &png_arch,
        None,
        Some("png"),
        &empty_pq,
        Some(TerrainEncoding::Terrarium)
    ));

    // Each query-level processing option disqualifies passthrough
    let disqualifying_queries = [
        "tile_size=256",
        "tilesize=256",
        "size=256",
        "scale=1",
        "buffer=4",
        "algorithm=hillshade",
        "expression=b1*2",
        "rescale=0,255",
        "colormap_name=viridis",
        "colormap=%7B%220%22%3A%5B0%2C0%2C0%2C255%5D%7D",
        "color_formula=Gamma%20R%201.5",
        "nodata=0",
        "unscale=true",
        "bidx=1",
        "return_mask=false",
        "resampling=bilinear",
        "reproject=cubic",
    ];
    for qs in disqualifying_queries {
        let pq = parse_query(Some(qs));
        assert!(
            !can_zero_decode_passthrough(&png_arch, None, Some("png"), &pq, None),
            "query '{qs}' should disqualify zero-decode passthrough"
        );
    }
}

#[tokio::test]
async fn cached_resp_with_etag_and_finish_cached_tile_handle_200_304_and_errors() {
    let engine = TileEngine::new(0);
    let pq = parse_query(None);
    let payload = Bytes::from_static(b"synthetic-tile-bytes");

    let make_cached = |bytes: Bytes| CachedTile {
        bytes,
        content_type: "image/png",
        etag: None,
        has_failed_assets: false,
        extra_headers: Arc::from([]),
    };

    let meta_200 = PmTileCacheMeta {
        validator: "etag-v1",
        tms_id: "WebMercatorQuad",
        z: 1,
        x: 0,
        y: 0,
        scale_opt: None,
        if_none_match: None,
    };
    let resp_200 =
        finish_cached_tile(&engine, Ok(make_cached(payload.clone())), &meta_200, &pq).unwrap();
    assert_eq!(resp_200.status(), StatusCode::OK);
    assert_eq!(resp_200.headers().get(CONTENT_TYPE).unwrap(), "image/png");
    assert_eq!(
        resp_200.headers().get(ACCESS_CONTROL_ALLOW_ORIGIN).unwrap(),
        "*"
    );
    assert!(resp_200.headers().contains_key(CACHE_CONTROL));
    let etag = resp_200
        .headers()
        .get(ETAG)
        .unwrap()
        .to_str()
        .unwrap()
        .to_owned();
    let body_200 = resp_200.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(body_200, payload);
    assert_eq!(engine.stats.tiles_served.load(Ordering::Relaxed), 1);

    // Matching If-None-Match -> 304 Not Modified with empty body
    let meta_304 = PmTileCacheMeta {
        if_none_match: Some(&etag),
        ..meta_200
    };
    let resp_304 =
        finish_cached_tile(&engine, Ok(make_cached(payload.clone())), &meta_304, &pq).unwrap();
    assert_eq!(resp_304.status(), StatusCode::NOT_MODIFIED);
    assert_eq!(resp_304.headers().get(ETAG).unwrap(), etag.as_str());
    assert_eq!(
        resp_304.headers().get(ACCESS_CONTROL_ALLOW_ORIGIN).unwrap(),
        "*"
    );
    let body_304 = resp_304.into_body().collect().await.unwrap().to_bytes();
    assert!(body_304.is_empty());
    assert_eq!(engine.stats.tiles_served.load(Ordering::Relaxed), 2);

    // Non-matching If-None-Match -> 200 OK
    let meta_miss = PmTileCacheMeta {
        if_none_match: Some("\"different\""),
        ..meta_200
    };
    let resp_miss = finish_cached_tile(&engine, Ok(make_cached(payload)), &meta_miss, &pq).unwrap();
    assert_eq!(resp_miss.status(), StatusCode::OK);

    // Error propagates without incrementing tiles_served
    let before = engine.stats.tiles_served.load(Ordering::Relaxed);
    let err = finish_cached_tile(
        &engine,
        Err(TilerError::NotFound("missing".into())),
        &meta_200,
        &pq,
    )
    .unwrap_err();
    assert!(matches!(err, TilerError::NotFound(_)));
    assert_eq!(engine.stats.tiles_served.load(Ordering::Relaxed), before);
}

#[tokio::test]
async fn handle_rejects_non_get_query_errors_encoding_error_and_unknown_routes() {
    let engine = Arc::new(TileEngine::new(0));

    // Non-GET -> 405 with Allow: GET, HEAD
    let (status, headers, _) = send_req(&engine, Method::POST, "/pmtiles/info", None).await;
    assert_eq!(status, StatusCode::METHOD_NOT_ALLOWED);
    assert_eq!(headers.get(ALLOW).unwrap(), "GET, HEAD");

    // Invalid numeric query parameter -> 422 Unprocessable Entity (unified with /cog, /stac, /zarr, #1682)
    let (status, _, _) = send_req(
        &engine,
        Method::GET,
        "/pmtiles/info?buffer=notanumber",
        None,
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);

    // Encoding errors take precedence even when invalid zoom appears first.
    let (status, _, body) = send_req(
        &engine,
        Method::GET,
        "/pmtiles/info?z=bad&terrain_encoding=bogus",
        None,
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(
        std::str::from_utf8(&body)
            .unwrap()
            .contains("terrain_encoding"),
        "expected terrain_encoding error message"
    );

    // Unknown PMTiles sub-route -> 404 Not Found
    let (status, _, _) = send_req(&engine, Method::GET, "/pmtiles/no/such/route", None).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn handle_bounds_tilejson_wmts_and_map_html_end_to_end() {
    let mut png_builder = PmTilesBuilder::new(TileType::Png).with_metadata(json!({
        "name": "test-raster",
        "description": "synthetic png archive",
        "attribution": "cogzilla-tests",
        "bounds": [-10.0, 40.0, 10.0, 55.0],
        "center": [0.0, 47.5, 2]
    }));
    png_builder
        .add_tile(1, 0, 0, solid_rgba_png(4, [20, 40, 60, 255]))
        .unwrap();
    png_builder
        .add_tile(3, 4, 2, solid_rgba_png(4, [20, 40, 60, 255]))
        .unwrap();
    let png_file = TempPmTiles::write("routes_meta_png", &png_builder.build().unwrap());

    let mut mvt_builder = PmTilesBuilder::new(TileType::Mvt).with_metadata(json!({
        "name": "test-vector",
        "vector_layers": [{"id": "buildings", "fields": {}}]
    }));
    mvt_builder.add_tile(0, 0, 0, vec![0x1a, 0x00]).unwrap();
    let mvt_file = TempPmTiles::write("routes_meta_mvt", &mvt_builder.build().unwrap());

    let engine = Arc::new(TileEngine::new(0));
    let png_url = png_file.url();
    let mvt_url = mvt_file.url();

    // /pmtiles/bounds (default CRS84 and reprojected EPSG:3857)
    let (status, _, body) = send_req(
        &engine,
        Method::GET,
        &format!("/pmtiles/bounds?url={png_url}"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let bounds_doc: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(bounds_doc["bounds"], json!([-10.0, 40.0, 10.0, 55.0]));

    let (status, _, body) = send_req(
        &engine,
        Method::GET,
        &format!("/pmtiles/bounds?url={png_url}&crs=EPSG:3857"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let bounds_3857: Value = serde_json::from_slice(&body).unwrap();
    assert!(bounds_3857["bounds"][0].as_f64().unwrap() < -1_000_000.0);

    // /pmtiles/tilejson.json and explicit TMS
    for uri in [
        format!("/pmtiles/tilejson.json?url={png_url}"),
        format!("/pmtiles/WebMercatorQuad/tilejson.json?url={png_url}"),
    ] {
        let (status, _, body) = send_req(&engine, Method::GET, &uri, None).await;
        assert_eq!(status, StatusCode::OK, "GET {uri}");
        let tj: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(tj["tilejson"], json!("3.0.0"));
        assert_eq!(tj["name"], json!("test-raster"));
        assert_eq!(tj["description"], json!("synthetic png archive"));
        assert_eq!(tj["attribution"], json!("cogzilla-tests"));
        assert_eq!(tj["minzoom"], json!(1));
        assert_eq!(tj["maxzoom"], json!(3));
        let tile_tpl = tj["tiles"][0].as_str().unwrap();
        assert!(
            tile_tpl.contains("/pmtiles/tiles/WebMercatorQuad/{z}/{x}/{y}"),
            "tile_tpl={tile_tpl}"
        );
    }

    // MVT tilejson defaults tile template to .mvt and includes vector_layers
    let (status, _, body) = send_req(
        &engine,
        Method::GET,
        &format!("/pmtiles/tilejson.json?url={mvt_url}"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let mvt_tj: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(mvt_tj["vector_layers"][0]["id"], json!("buildings"));
    assert!(
        mvt_tj["tiles"][0].as_str().unwrap().contains("{y}.mvt"),
        "expected .mvt in MVT tilejson template: {}",
        mvt_tj["tiles"][0]
    );

    // Unsupported TMS on tilejson, WMTS, map.html -> 400
    for bad_uri in [
        format!("/pmtiles/WorldCRS84Quad/tilejson.json?url={png_url}"),
        format!("/pmtiles/WorldCRS84Quad/WMTSCapabilities.xml?url={png_url}"),
        format!("/pmtiles/WorldCRS84Quad/map.html?url={png_url}"),
    ] {
        let (status, _, _) = send_req(&engine, Method::GET, &bad_uri, None).await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "expected 400 for {bad_uri}"
        );
    }

    // WMTSCapabilities.xml rejects inverted minzoom > maxzoom (#1682)
    let (status, _, _) = send_req(
        &engine,
        Method::GET,
        &format!("/pmtiles/WMTSCapabilities.xml?url={png_url}&minzoom=3&maxzoom=1&tile_scale=2"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);

    // WMTSCapabilities.xml with valid minzoom/maxzoom and tile_scale=2
    let (status, headers, body) = send_req(
        &engine,
        Method::GET,
        &format!("/pmtiles/WMTSCapabilities.xml?url={png_url}&minzoom=1&maxzoom=3&tile_scale=2"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(headers.get(CONTENT_TYPE).unwrap(), "application/xml");
    let xml = std::str::from_utf8(&body).unwrap();
    assert!(xml.contains("<Capabilities"));
    assert!(xml.contains("test-raster"));
    assert!(
        xml.contains("@2x.png"),
        "expected @2x.png in WMTS XML: {xml}"
    );

    // map.html embeds the tilejson URL with query string
    let (status, headers, body) = send_req(
        &engine,
        Method::GET,
        &format!("/pmtiles/map.html?url={png_url}"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        headers.get(CONTENT_TYPE).unwrap(),
        "text/html; charset=utf-8"
    );
    let html = std::str::from_utf8(&body).unwrap();
    assert!(html.contains("/pmtiles/WebMercatorQuad/tilejson.json?url="));
}

#[tokio::test]
async fn handle_tile_validation_passthrough_304_and_decoded_paths() {
    let tile_png = solid_rgba_png(4, [100, 150, 200, 255]);
    let mut builder = PmTilesBuilder::new(TileType::Png).with_metadata(json!({
        "name": "tile-path-test"
    }));
    builder.add_tile(1, 0, 0, tile_png.clone()).unwrap();
    let file = TempPmTiles::write("routes_tile", &builder.build().unwrap());
    let url = file.url();
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));

    // Validation errors -> 400
    for bad_uri in [
        format!("/pmtiles/tiles/bad/0/0.png?url={url}"),
        format!("/pmtiles/tiles/1/0/notay.png?url={url}"),
        format!("/pmtiles/tiles/1/0/0@5x.png?url={url}"),
        format!("/pmtiles/tiles/1/0/0@0x.png?url={url}"),
        format!("/pmtiles/tiles/WorldCRS84Quad/1/0/0.png?url={url}"),
    ] {
        let (status, _, _) = send_req(&engine, Method::GET, &bad_uri, None).await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "expected 400 for {bad_uri}"
        );
    }

    // Direct handle_tile guard for out-of-range / non-finite buffer -> BadRequest
    for bad_buf in [-1.0_f32, 300.0_f32, f32::NAN] {
        let mut bad_pq = parse_query(None);
        bad_pq.buffer = bad_buf;
        let err_buf = handle_tile(
            &engine,
            &PmTileRoute {
                url: &url,
                path: "/pmtiles/tiles/1/0/0.png",
                tms_id: "WebMercatorQuad",
                zs: "1",
                xs: "0",
                ys: "0.png",
                raw_query: "",
                if_none_match: None,
            },
            &bad_pq,
            None,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err_buf, TilerError::BadRequest(_)),
            "expected BadRequest for buffer={bad_buf}"
        );
    }

    // Outside archive zoom range -> 404
    let (status, _, _) = send_req(
        &engine,
        Method::GET,
        &format!("/pmtiles/tiles/5/0/0.png?url={url}"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    // Zero-decode passthrough fast path -> exact bytes, ETag, passthrough_hits == 1
    let tile_uri = format!("/pmtiles/tiles/1/0/0.png?url={url}");
    let (status, headers, body) = send_req(&engine, Method::GET, &tile_uri, None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(headers.get(CONTENT_TYPE).unwrap(), "image/png");
    assert_eq!(body.as_ref(), tile_png.as_slice());
    assert_eq!(engine.stats.passthrough_hits.load(Ordering::Relaxed), 1);
    assert_eq!(engine.stats.tiles_served.load(Ordering::Relaxed), 1);
    let etag = headers.get(ETAG).unwrap().to_str().unwrap().to_owned();

    // Repeat with matching If-None-Match -> 304 Not Modified
    let (status, _, body_304) = send_req(&engine, Method::GET, &tile_uri, Some(&etag)).await;
    assert_eq!(status, StatusCode::NOT_MODIFIED);
    assert!(body_304.is_empty());
    assert_eq!(
        engine.stats.http_304_not_modified.load(Ordering::Relaxed),
        1
    );

    let hits_after_304 = engine.stats.passthrough_hits.load(Ordering::Relaxed);
    for (native, encoded, quality) in [
        (TileType::Jpeg, OutputFormat::Jpeg { quality: 90 }, "40"),
        (
            TileType::Webp,
            OutputFormat::Webp {
                quality: Some(75.0),
            },
            "lossless",
        ),
    ] {
        let pixels = [100, 150, 200, 255].repeat(16);
        let source = cogzilla_tiler::encode_rgba_output(4, 4, &pixels, encoded, true);
        let mut builder = PmTilesBuilder::new(native);
        builder.add_tile(1, 0, 0, source.to_vec()).unwrap();
        let file = TempPmTiles::write(native.as_str(), &builder.build().unwrap());
        let uri = format!("/pmtiles/tiles/1/0/0?url={}&quality={quality}", file.url());
        let (status, headers, body) = send_req(&engine, Method::GET, &uri, None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(headers[CONTENT_TYPE], native.content_type().unwrap());
        assert_ne!(body.as_ref(), source.as_ref());
        assert_eq!(
            engine.stats.passthrough_hits.load(Ordering::Relaxed),
            hits_after_304
        );
    }

    // Decoded path: DEM algorithm without terrain_encoding -> 400
    let (status, _, body) = send_req(
        &engine,
        Method::GET,
        &format!("/pmtiles/tiles/1/0/0.png?url={url}&algorithm=hillshade"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(
        std::str::from_utf8(&body)
            .unwrap()
            .contains("requires terrain PMTiles encoding")
    );

    // Decoded path: multi-band bidx (comma-separated and repeated query params) on PNG -> 400
    for bidx_qs in ["bidx=1,2", "bidx=1&bidx=2"] {
        let (status, _, body) = send_req(
            &engine,
            Method::GET,
            &format!("/pmtiles/tiles/1/0/0.png?url={url}&{bidx_qs}"),
            None,
        )
        .await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "expected 400 for {bidx_qs}"
        );
        assert!(
            std::str::from_utf8(&body)
                .unwrap()
                .contains("multi-band bidx"),
            "expected multi-band bidx error for {bidx_qs}, got {:?}",
            std::str::from_utf8(&body)
        );
    }

    // Decoded path: multi-expression on PNG -> 400
    let (status, _, body) = send_req(
        &engine,
        Method::GET,
        &format!("/pmtiles/tiles/1/0/0.png?url={url}&expression=b1;b2"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(
        std::str::from_utf8(&body)
            .unwrap()
            .contains("multi-expression output")
    );

    // Decoded path: rescale=0,255 -> 200 OK with valid PNG bytes
    let (status, headers, body) = send_req(
        &engine,
        Method::GET,
        &format!("/pmtiles/tiles/1/0/0.png?url={url}&rescale=0,255"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(headers.get(CONTENT_TYPE).unwrap(), "image/png");
    assert!(body.starts_with(b"\x89PNG"));
}

#[tokio::test]
async fn handle_point_validation_and_terrarium_elevation_sampling() {
    // Terrarium elevation = (R * 256 + G + B / 256) - 32768.
    // R=128, G=100, B=0 => 32768 + 100 - 32768 = 100.0 m.
    let terrain_png = solid_rgba_png(4, [128, 100, 0, 255]);
    let mut builder = PmTilesBuilder::new(TileType::Png).with_metadata(json!({
        "name": "terrarium-dem",
        "terrain_encoding": "terrarium"
    }));
    builder.add_tile(1, 0, 0, terrain_png).unwrap();
    let file = TempPmTiles::write("routes_point", &builder.build().unwrap());
    let url = file.url();
    let engine = Arc::new(TileEngine::new(0));

    // Malformed coordinate -> 400
    let (status, _, _) = send_req(
        &engine,
        Method::GET,
        &format!("/pmtiles/point/not-a-coord?url={url}"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    // Latitude beyond WebMercator limits -> 404
    let (status, _, _) = send_req(
        &engine,
        Method::GET,
        &format!("/pmtiles/point/0,89.9?url={url}"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    // Valid point inside z=1, x=0, y=0 (lon in [-180, 0], lat in [0, 85.05])
    let (status, _, body) = send_req(
        &engine,
        Method::GET,
        &format!("/pmtiles/point/-90,45?url={url}"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let pt: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(pt["coordinates"], json!([-90.0, 45.0]));
    assert_eq!(pt["band_names"], json!(["b1"]));
    assert_eq!(pt["band_descriptions"], json!(["elevation_m"]));
    assert_eq!(pt["zoom"], json!(1));
    let elev = pt["values"][0].as_f64().expect("finite elevation");
    assert!((elev - 100.0).abs() < 1e-3, "expected ~100.0m, got {elev}");
}

#[tokio::test]
async fn handle_tile_serves_z30_tile_with_tight_e7_bounds() {
    let tile_png = solid_rgba_png(4, [42, 84, 126, 255]);
    let mut builder = PmTilesBuilder::new(TileType::Png).with_metadata(json!({
        "name": "z30-tight-bounds-test"
    }));
    let (z, x, y) = (30u8, 536_870_912u32, 536_870_912u32);
    builder.add_tile(z, x, y, tile_png.clone()).unwrap();
    let file = TempPmTiles::write("routes_tile_z30_tight_bounds", &builder.build().unwrap());
    let url = file.url();
    let engine = Arc::new(TileEngine::new(0));

    // Stored z30 tile with tight E7-rounded bounds must return 200 OK with exact bytes.
    let (status, headers, body) = send_req(
        &engine,
        Method::GET,
        &format!("/pmtiles/tiles/{z}/{x}/{y}.png?url={url}"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(headers.get(CONTENT_TYPE).unwrap(), "image/png");
    assert_eq!(body.as_ref(), tile_png.as_slice());

    // Adjacent boundary-touching z30 neighbor must still return 404 Not Found.
    let (status, _, _) = send_req(
        &engine,
        Method::GET,
        &format!("/pmtiles/tiles/{z}/{}/{y}.png?url={url}", x - 1),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn handle_point_rgb_rgba_mvt_and_filters_issue_1875() {
    // 1. Exact #1875 repro: 3-channel RGB PNG with [100, 150, 200] at 1/1/0, no terrain encoding.
    let mut rgb_px = Vec::with_capacity(4 * 4 * 4);
    for _ in 0..16 {
        rgb_px.extend_from_slice(&[100, 150, 200, 255]);
    }
    let rgb_png = encode_rgba_output(4, 4, &rgb_px, OutputFormat::Png, false).to_vec();
    let mut rgb_builder = PmTilesBuilder::new(TileType::Png).with_metadata(json!({
        "name": "ordinary-rgb"
    }));
    rgb_builder.add_tile(1, 1, 0, rgb_png).unwrap();
    let rgb_file = TempPmTiles::write("routes_point_rgb_1875", &rgb_builder.build().unwrap());
    let rgb_url = rgb_file.url();
    let engine = Arc::new(TileEngine::new(0));

    // Plain RGB point query -> 200 OK with [100, 150, 200]
    let (status, _, body) = send_req(
        &engine,
        Method::GET,
        &format!("/pmtiles/point/45,30?url={rgb_url}"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let pt: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(pt["coordinates"], json!([45.0, 30.0]));
    assert_eq!(pt["values"], json!([100.0, 150.0, 200.0]));
    assert_eq!(pt["band_names"], json!(["b1", "b2", "b3"]));
    assert_eq!(pt["band_descriptions"], json!(["b1", "b2", "b3"]));
    assert_eq!(pt["zoom"], json!(1));

    // bidx filtering on RGB point
    let (status, _, body) = send_req(
        &engine,
        Method::GET,
        &format!("/pmtiles/point/45,30?url={rgb_url}&bidx=3&bidx=1"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let pt_bidx: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(pt_bidx["values"], json!([200.0, 100.0]));
    assert_eq!(pt_bidx["band_names"], json!(["b3", "b1"]));
    assert_eq!(pt_bidx["band_descriptions"], json!(["b3", "b1"]));

    // expression filtering on RGB point
    let (status, _, body) = send_req(
        &engine,
        Method::GET,
        &format!("/pmtiles/point/45,30?url={rgb_url}&expression=(b1%2Bb2%2Bb3)/3"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let pt_expr: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(pt_expr["values"], json!([150.0]));
    assert_eq!(pt_expr["band_names"], json!(["b1"]));
    assert_eq!(pt_expr["band_descriptions"], json!(["(b1+b2+b3)/3"]));

    // nodata filtering on RGB point
    let (status, _, body) = send_req(
        &engine,
        Method::GET,
        &format!("/pmtiles/point/45,30?url={rgb_url}&nodata=150"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let pt_nd: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(pt_nd["values"], json!([100.0, null, 200.0]));

    // Control: terrain_encoding=terrarium still returns elevation in meters
    let (status, _, body) = send_req(
        &engine,
        Method::GET,
        &format!("/pmtiles/point/45,30?url={rgb_url}&terrain_encoding=terrarium"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let pt_terr: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(pt_terr["band_names"], json!(["b1"]));
    assert_eq!(pt_terr["band_descriptions"], json!(["elevation_m"]));
    let elev = pt_terr["values"][0].as_f64().expect("finite elevation");
    assert!(
        (elev - (-7017.21875)).abs() < 1e-3,
        "expected ~-7017.21875, got {elev}"
    );

    // Point outside single-tile archive bounds -> 404 Not Found
    let (status, _, _) = send_req(
        &engine,
        Method::GET,
        &format!("/pmtiles/point/-90,45?url={rgb_url}"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    // Interior sparse hole (1/0/0 absent inside bounds spanning 1/1/0 and 1/0/1) -> 204 No Content
    let mut sparse_builder = PmTilesBuilder::new(TileType::Png);
    let sparse_png = encode_rgba_output(4, 4, &rgb_px, OutputFormat::Png, false).to_vec();
    sparse_builder
        .add_tile(1, 1, 0, sparse_png.clone())
        .unwrap();
    sparse_builder.add_tile(1, 0, 1, sparse_png).unwrap();
    let sparse_file = TempPmTiles::write(
        "routes_point_rgb_sparse_1875",
        &sparse_builder.build().unwrap(),
    );
    let sparse_url = sparse_file.url();
    let (status, _, _) = send_req(
        &engine,
        Method::GET,
        &format!("/pmtiles/point/-90,45?url={sparse_url}"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::NO_CONTENT);

    // 2. RGBA PNG with opaque left half and transparent right half
    let mut rgba_px = Vec::with_capacity(4 * 4 * 4);
    for _y in 0..4 {
        for x in 0..4 {
            if x < 2 {
                rgba_px.extend_from_slice(&[10, 20, 30, 255]);
            } else {
                rgba_px.extend_from_slice(&[10, 20, 30, 0]);
            }
        }
    }
    let rgba_png = encode_rgba_output(4, 4, &rgba_px, OutputFormat::Png, true).to_vec();
    let mut rgba_builder = PmTilesBuilder::new(TileType::Png);
    rgba_builder.add_tile(0, 0, 0, rgba_png).unwrap();
    let rgba_file = TempPmTiles::write("routes_point_rgba_1875", &rgba_builder.build().unwrap());
    let rgba_url = rgba_file.url();

    let (status, _, body) = send_req(
        &engine,
        Method::GET,
        &format!("/pmtiles/point/-90,0?url={rgba_url}"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let pt_opaque: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(pt_opaque["values"], json!([10.0, 20.0, 30.0]));
    assert_eq!(pt_opaque["band_names"], json!(["b1", "b2", "b3"]));

    let (status, _, body) = send_req(
        &engine,
        Method::GET,
        &format!("/pmtiles/point/90,0?url={rgba_url}"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let pt_trans: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(pt_trans["values"], json!([null, null, null]));
    assert_eq!(pt_trans["band_names"], json!(["b1", "b2", "b3"]));

    // 3. MVT vector archive -> 400 Bad Request
    let mut mvt_builder = PmTilesBuilder::new(TileType::Mvt)
        .with_metadata(json!({"vector_layers": [{"id": "test", "fields": {}}]}));
    mvt_builder.add_tile(0, 0, 0, vec![0x1a, 0x00]).unwrap();
    let mvt_file = TempPmTiles::write("routes_point_mvt_1875", &mvt_builder.build().unwrap());
    let mvt_url = mvt_file.url();
    let (status, _, _) = send_req(
        &engine,
        Method::GET,
        &format!("/pmtiles/point/0,0?url={mvt_url}"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}
