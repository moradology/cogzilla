use super::*;
use crate::http::query::parse_query;
use cogzilla_tiler::deps::catalog::catalog::{InMemoryCatalog, MosaicJsonCatalog};
use cogzilla_tiler::deps::kernel::DemAlgorithm;
use http_body_util::{BodyExt, Full};
use hyper::header::{ACCEPT, CONTENT_TYPE, ETAG};

fn empty_resolved_mosaic() -> ResolvedMosaic {
    ResolvedMosaic::Catalog {
        catalog: Arc::new(InMemoryCatalog::new(vec![])),
    }
}

fn empty_mosaicjson_resolved() -> ResolvedMosaic {
    let cat = MosaicJsonCatalog::from_json_str(
        r#"{"mosaicjson":"0.0.3","version":"1.0.0","minzoom":0,"maxzoom":4,"quadkey_zoom":0,"bounds":[-180,-85,180,85],"tiles":{}}"#,
    )
    .expect("valid empty MosaicJSON");
    ResolvedMosaic::MosaicJson(Arc::new(cat))
}

fn default_rgb_style() -> RenderStyle {
    RenderStyle::Rgb {
        bands_1based: [1, 2, 3],
        rescale_min: [0.0; 3],
        rescale_max: [255.0; 3],
    }
}

fn terrain_style() -> RenderStyle {
    RenderStyle::Terrain {
        band_1based: 1,
        algorithm: DemAlgorithm::Terrarium { nodata_height: None },
        math: None,
    }
}

async fn read_resp_bytes(resp: Resp) -> (StatusCode, hyper::HeaderMap, Bytes) {
    let (parts, body) = resp.into_parts();
    let bytes = body.collect().await.map(|c| c.to_bytes()).unwrap_or_default();
    (parts.status, parts.headers, bytes)
}

#[test]
fn prepare_mosaic_pq_cow_borrows_when_unchanged_and_owns_when_rewriting_asset_expr() {
    let pq_none = parse_query(None);
    assert!(matches!(prepare_mosaic_pq_cow(&pq_none).unwrap(), Cow::Borrowed(_)));

    let pq_no_assets = parse_query(Some("expression=b1%2Bb2"));
    assert!(matches!(prepare_mosaic_pq_cow(&pq_no_assets).unwrap(), Cow::Borrowed(_)));

    let pq_bidx_expr = parse_query(Some("assets=red&assets=nir&expression=b1%2Bb2"));
    assert!(matches!(prepare_mosaic_pq_cow(&pq_bidx_expr).unwrap(), Cow::Borrowed(_)));

    let pq_named = parse_query(Some("assets=red&assets=nir&expression=(nir-red)/(nir%2Bred)"));
    let out = prepare_mosaic_pq_cow(&pq_named).unwrap();
    assert!(matches!(out, Cow::Owned(_)));
    let rewritten = out.expr_raw.as_deref().unwrap();
    assert!(!rewritten.contains("nir"));
    assert!(!rewritten.contains("red"));
    assert!(rewritten.contains("b1") && rewritten.contains("b2"));
}

#[test]
fn empty_default_bands_respects_assets_colormap_and_clamp() {
    assert_eq!(empty_default_bands(&parse_query(None)), 3);
    assert_eq!(empty_default_bands(&parse_query(Some("assets=red&assets=nir"))), 2);

    let twenty_assets = (1..=20).map(|i| format!("assets=b{i}")).collect::<Vec<_>>().join("&");
    assert_eq!(empty_default_bands(&parse_query(Some(&twenty_assets))), 16);

    assert_eq!(empty_default_bands(&parse_query(Some("colormap_name=viridis"))), 1);
    assert_eq!(
        empty_default_bands(&parse_query(Some("colormap=%7B%220%22%3A%5B0%2C0%2C0%2C255%5D%7D"))),
        1
    );
    // Explicit bidx takes precedence over colormap-only single-band default.
    assert_eq!(empty_default_bands(&parse_query(Some("bidx=1&colormap_name=viridis"))), 3);
}

#[test]
fn handle_empty_mosaic_tile_errors_when_not_empty_as_200_and_encodes_png_geotiff_and_terrain() {
    let tile = TileCoord { z: 0, x: 0, y: 0 };
    let tile_wgs = [-180.0, -85.05112878, 180.0, 85.05112878];
    let bbox = [-20_037_508.34, -20_037_508.34, 20_037_508.34, 20_037_508.34];
    let pq = parse_query(None);

    // 1. empty_as_200 = false returns NoContent inside bounds and NotFound outside bounds.
    let mj = empty_mosaicjson_resolved();
    let err_spec = EmptyMosaicTileSpec {
        tms: "WebMercatorQuad",
        tile,
        tile_wgs,
        empty_as_200: false,
        fmt: OutputFormat::Png,
        ct: "image/png",
        auto_fmt: false,
        out_dim: 64,
        bbox,
        epsg: 3857,
    };
    let err_in = handle_empty_mosaic_tile(&mj, &err_spec, &default_rgb_style(), &pq, None).unwrap_err();
    assert!(matches!(err_in, EngineError::NoContent), "expected NoContent inside bounds, got {err_in:?}");

    let small_mj = ResolvedMosaic::MosaicJson(Arc::new(
        MosaicJsonCatalog::from_json_str(
            r#"{"mosaicjson":"0.0.3","version":"1.0.0","minzoom":0,"maxzoom":4,"quadkey_zoom":0,"bounds":[0,0,10,10],"tiles":{}}"#,
        )
        .expect("valid bounded MosaicJSON"),
    ));
    let oob_spec = EmptyMosaicTileSpec {
        tile: TileCoord { z: 2, x: 0, y: 0 },
        tile_wgs: [-180.0, 66.5, -90.0, 85.05],
        ..err_spec
    };
    let err_oob = handle_empty_mosaic_tile(&small_mj, &oob_spec, &default_rgb_style(), &pq, None).unwrap_err();
    assert!(matches!(err_oob, EngineError::NotFound(_)), "expected NotFound outside bounds, got {err_oob:?}");

    let cat = empty_resolved_mosaic();

    // 2. empty_as_200 = true with auto_fmt encodes a valid PNG (alpha present).
    let auto_spec = EmptyMosaicTileSpec {
        empty_as_200: true,
        auto_fmt: true,
        ..err_spec
    };
    let (auto_bytes, auto_ct) =
        handle_empty_mosaic_tile(&cat, &auto_spec, &default_rgb_style(), &pq, None).unwrap();
    assert_eq!(auto_ct, "image/png");
    assert!(auto_bytes.starts_with(b"\x89PNG\r\n\x1a\n"));

    // 3. empty_as_200 = true with explicit PNG format encodes a valid PNG.
    let png_spec = EmptyMosaicTileSpec {
        empty_as_200: true,
        auto_fmt: false,
        ..err_spec
    };
    let (png_bytes, png_ct) =
        handle_empty_mosaic_tile(&cat, &png_spec, &default_rgb_style(), &pq, None).unwrap();
    assert_eq!(png_ct, "image/png");
    assert!(png_bytes.starts_with(b"\x89PNG\r\n\x1a\n"));

    // 4. empty_as_200 = true with terrain style (auto_fmt and explicit PNG) produces valid PNG.
    let (terr_auto, terr_auto_ct) =
        handle_empty_mosaic_tile(&cat, &auto_spec, &terrain_style(), &pq, None).unwrap();
    assert!(matches!(terr_auto_ct, "image/png" | "image/jpeg"));
    assert!(!terr_auto.is_empty());

    let (terr_png, terr_png_ct) =
        handle_empty_mosaic_tile(&cat, &png_spec, &terrain_style(), &pq, None).unwrap();
    assert_eq!(terr_png_ct, "image/png");
    assert!(terr_png.starts_with(b"\x89PNG\r\n\x1a\n"));

    // 5. empty_as_200 = true with GeoTIFF output wraps raw f32 into a valid TIFF header.
    let tif_spec = EmptyMosaicTileSpec {
        empty_as_200: true,
        auto_fmt: false,
        fmt: OutputFormat::RawF32,
        ct: "image/tiff; application=geotiff",
        ..err_spec
    };
    let (tif_bytes, tif_ct) =
        handle_empty_mosaic_tile(&cat, &tif_spec, &default_rgb_style(), &pq, None).unwrap();
    assert_eq!(tif_ct, "image/tiff; application=geotiff");
    assert!(
        tif_bytes.starts_with(b"II\x2a\x00") || tif_bytes.starts_with(b"MM\x00\x2a"),
        "expected TIFF magic bytes"
    );
}

#[tokio::test]
async fn render_mosaic_endpoint_tile_validates_endpoint_coords_zoom_and_tms() {
    let engine = Arc::new(TileEngine::new(1024 * 1024));
    engine.register_catalog("empty_cat", Arc::new(InMemoryCatalog::new(vec![])));
    let pq = parse_query(None);

    // Missing ?url= for MosaicJson -> 400 Bad Request.
    let (st, _, body) = read_resp_bytes(
        render_mosaic_endpoint_tile(
            &engine,
            &MosaicEndpoint::MosaicJson { url: None },
            &MosaicTileReq {
                tms: "WebMercatorQuad",
                zs: "0",
                xs: "0",
                ys: "0.png",
                path: "/mosaicjson/tiles/WebMercatorQuad/0/0/0.png",
                raw_query: "",
                last_seg: Some("0.png"),
                if_none_match: None,
            },
            &pq,
        )
        .await,
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    assert!(std::str::from_utf8(&body).unwrap().contains("missing ?url="));

    // Unknown named catalog -> 404 Not Found.
    let (st, _, _) = read_resp_bytes(
        render_mosaic_endpoint_tile(
            &engine,
            &MosaicEndpoint::NamedCatalog { name: "missing_cat".into() },
            &MosaicTileReq {
                tms: "WebMercatorQuad",
                zs: "0",
                xs: "0",
                ys: "0.png",
                path: "/mosaic/missing_cat/tiles/WebMercatorQuad/0/0/0.png",
                raw_query: "",
                last_seg: Some("0.png"),
                if_none_match: None,
            },
            &pq,
        )
        .await,
    )
    .await;
    assert_eq!(st, StatusCode::NOT_FOUND);

    let cat_ep = MosaicEndpoint::NamedCatalog { name: "empty_cat".into() };

    // Invalid coordinate syntax -> 400 Bad Request mentioning prefix.
    let (st, _, body) = read_resp_bytes(
        render_mosaic_endpoint_tile(
            &engine,
            &cat_ep,
            &MosaicTileReq {
                tms: "WebMercatorQuad",
                zs: "notz",
                xs: "0",
                ys: "0.png",
                path: "/mosaic/empty_cat/tiles/WebMercatorQuad/notz/0/0.png",
                raw_query: "",
                last_seg: Some("0.png"),
                if_none_match: None,
            },
            &pq,
        )
        .await,
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    assert!(std::str::from_utf8(&body).unwrap().contains("invalid /mosaic/empty_cat/tiles coordinate path"));

    // Zoom > 30 -> 404 Not Found.
    let (st, _, body) = read_resp_bytes(
        render_mosaic_endpoint_tile(
            &engine,
            &cat_ep,
            &MosaicTileReq {
                tms: "WebMercatorQuad",
                zs: "31",
                xs: "0",
                ys: "0.png",
                path: "/mosaic/empty_cat/tiles/WebMercatorQuad/31/0/0.png",
                raw_query: "",
                last_seg: Some("0.png"),
                if_none_match: None,
            },
            &pq,
        )
        .await,
    )
    .await;
    assert_eq!(st, StatusCode::NOT_FOUND);
    assert!(std::str::from_utf8(&body).unwrap().contains("invalid zoom level z=31"));

    // Unknown TMS -> 404 Not Found.
    let (st, _, body) = read_resp_bytes(
        render_mosaic_endpoint_tile(
            &engine,
            &cat_ep,
            &MosaicTileReq {
                tms: "NoSuchTms",
                zs: "0",
                xs: "0",
                ys: "0.png",
                path: "/mosaic/empty_cat/tiles/NoSuchTms/0/0/0.png",
                raw_query: "",
                last_seg: Some("0.png"),
                if_none_match: None,
            },
            &pq,
        )
        .await,
    )
    .await;
    assert_eq!(st, StatusCode::NOT_FOUND);
    assert!(std::str::from_utf8(&body).unwrap().contains("unknown TileMatrixSet 'NoSuchTms'"));

    // Out-of-range coordinate for non-WebMercator TMS -> 404 Not Found.
    let (st, _, body) = read_resp_bytes(
        render_mosaic_endpoint_tile(
            &engine,
            &cat_ep,
            &MosaicTileReq {
                tms: "WGS1984Quad",
                zs: "0",
                xs: "99",
                ys: "0.png",
                path: "/mosaic/empty_cat/tiles/WGS1984Quad/0/99/0.png",
                raw_query: "",
                last_seg: Some("0.png"),
                if_none_match: None,
            },
            &pq,
        )
        .await,
    )
    .await;
    assert_eq!(st, StatusCode::NOT_FOUND);
    assert!(std::str::from_utf8(&body).unwrap().contains("out of range for TileMatrixSet 'WGS1984Quad'"));
}

#[tokio::test]
async fn render_mosaic_endpoint_tile_empty_catalog_renders_webmercator_other_tms_and_caches() {
    let engine = Arc::new(TileEngine::new(1024 * 1024));
    engine.register_catalog("empty_cat", Arc::new(InMemoryCatalog::new(vec![])));
    let cat_ep = MosaicEndpoint::NamedCatalog { name: "empty_cat".into() };
    let pq = parse_query(None);

    // 1. WebMercatorQuad empty tile returns 200 PNG with ETag and geo headers.
    let wm_req = MosaicTileReq {
        tms: "WebMercatorQuad",
        zs: "0",
        xs: "0",
        ys: "0.png",
        path: "/mosaic/empty_cat/tiles/WebMercatorQuad/0/0/0.png",
        raw_query: "",
        last_seg: Some("0.png"),
        if_none_match: None,
    };
    let (st, hdrs, body) = read_resp_bytes(render_mosaic_endpoint_tile(&engine, &cat_ep, &wm_req, &pq).await).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(hdrs.get(CONTENT_TYPE).unwrap(), "image/png");
    assert!(body.starts_with(b"\x89PNG\r\n\x1a\n"));
    let etag = hdrs.get(ETAG).expect("cached tile should carry ETag").to_str().unwrap().to_string();

    // 2. Conditional GET with matching ETag returns 304 Not Modified from tile cache.
    let wm_req_304 = MosaicTileReq { if_none_match: Some(&etag), ..wm_req };
    let (st304, _, body304) =
        read_resp_bytes(render_mosaic_endpoint_tile(&engine, &cat_ep, &wm_req_304, &pq).await).await;
    assert_eq!(st304, StatusCode::NOT_MODIFIED);
    assert!(body304.is_empty());

    // 3. Auto-format (no extension, no format param) returns 200 PNG.
    let auto_req = MosaicTileReq {
        tms: "WebMercatorQuad",
        zs: "0",
        xs: "0",
        ys: "0",
        path: "/mosaic/empty_cat/tiles/WebMercatorQuad/0/0/0",
        raw_query: "",
        last_seg: Some("0"),
        if_none_match: None,
    };
    let (st_auto, hdrs_auto, body_auto) =
        read_resp_bytes(render_mosaic_endpoint_tile(&engine, &cat_ep, &auto_req, &pq).await).await;
    assert_eq!(st_auto, StatusCode::OK);
    assert_eq!(hdrs_auto.get(CONTENT_TYPE).unwrap(), "image/png");
    assert!(body_auto.starts_with(b"\x89PNG\r\n\x1a\n"));

    // 4. Other TMS (WGS1984Quad) empty tile returns 200 PNG.
    let wgs_req = MosaicTileReq {
        tms: "WGS1984Quad",
        zs: "0",
        xs: "0",
        ys: "0.png",
        path: "/mosaic/empty_cat/tiles/WGS1984Quad/0/0/0.png",
        raw_query: "",
        last_seg: Some("0.png"),
        if_none_match: None,
    };
    let (st_wgs, hdrs_wgs, body_wgs) =
        read_resp_bytes(render_mosaic_endpoint_tile(&engine, &cat_ep, &wgs_req, &pq).await).await;
    assert_eq!(st_wgs, StatusCode::OK);
    assert_eq!(hdrs_wgs.get(CONTENT_TYPE).unwrap(), "image/png");
    assert!(body_wgs.starts_with(b"\x89PNG\r\n\x1a\n"));

    // 5. Invalid tile_size (< 64) fails validation with 400 Bad Request.
    let bad_ts_pq = parse_query(Some("tilesize=32"));
    let (st_bad, _, _) = read_resp_bytes(
        render_mosaic_endpoint_tile(&engine, &cat_ep, &wgs_req, &bad_ts_pq).await,
    )
    .await;
    assert_eq!(st_bad, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn handle_mosaic_statistics_error_paths_and_empty_catalog_geojson() {
    let engine = Arc::new(TileEngine::new(1024 * 1024));
    engine.register_catalog("empty_cat", Arc::new(InMemoryCatalog::new(vec![])));
    let cat_ep = MosaicEndpoint::NamedCatalog { name: "empty_cat".into() };

    // 1. POST with both ?zones_url=... and a non-empty body is rejected with BadRequest.
    let pq_zones = parse_query(Some("zones_url=https://example.com/zones.geojson"));
    let req_both = Request::builder()
        .method(Method::POST)
        .uri("/mosaic/empty_cat/statistics?zones_url=https://example.com/zones.geojson")
        .body(Full::new(Bytes::from_static(br#"{"type":"Polygon","coordinates":[]}"#)))
        .unwrap();
    let err = handle_mosaic_statistics(&engine, &cat_ep, &Method::POST, pq_zones, req_both)
        .await
        .unwrap_err();
    assert!(matches!(err, EngineError::BadRequest(_)), "expected BadRequest, got {err:?}");

    // 2. Missing ?url= for MosaicJson returns BadRequest.
    let req_mj = Request::builder()
        .method(Method::GET)
        .uri("/mosaicjson/statistics")
        .body(Full::new(Bytes::new()))
        .unwrap();
    let err = handle_mosaic_statistics(
        &engine,
        &MosaicEndpoint::MosaicJson { url: None },
        &Method::GET,
        parse_query(None),
        req_mj,
    )
    .await
    .unwrap_err();
    assert!(matches!(err, EngineError::BadRequest(_)), "expected BadRequest, got {err:?}");

    // 3. Unknown named catalog returns NotFound.
    let req_missing = Request::builder()
        .method(Method::GET)
        .uri("/mosaic/does_not_exist/statistics")
        .body(Full::new(Bytes::new()))
        .unwrap();
    let err = handle_mosaic_statistics(
        &engine,
        &MosaicEndpoint::NamedCatalog { name: "does_not_exist".into() },
        &Method::GET,
        parse_query(None),
        req_missing,
    )
    .await
    .unwrap_err();
    assert!(matches!(err, EngineError::NotFound(_)), "expected NotFound, got {err:?}");

    // 4. POST with malformed JSON body returns BadRequest.
    let req_bad_json = Request::builder()
        .method(Method::POST)
        .uri("/mosaic/empty_cat/statistics")
        .body(Full::new(Bytes::from_static(b"{not-valid-json")))
        .unwrap();
    let err = handle_mosaic_statistics(
        &engine,
        &cat_ep,
        &Method::POST,
        parse_query(None),
        req_bad_json,
    )
    .await
    .unwrap_err();
    assert!(matches!(err, EngineError::BadRequest(_)), "expected BadRequest, got {err:?}");

    // 5. POST with valid GeoJSON Feature on empty catalog exercises empty-polygon stats path.
    let feature = serde_json::json!({
        "type": "Feature",
        "id": "zone-1",
        "properties": { "name": "zone-1" },
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]]]
        }
    });
    let req_poly = Request::builder()
        .method(Method::POST)
        .uri("/mosaic/empty_cat/statistics")
        .body(Full::new(Bytes::from(feature.to_string())))
        .unwrap();
    let resp = handle_mosaic_statistics(
        &engine,
        &cat_ep,
        &Method::POST,
        parse_query(None),
        req_poly,
    )
    .await
    .expect("empty catalog polygon stats should succeed");
    let (st, hdrs, body) = read_resp_bytes(resp).await;
    assert_eq!(st, StatusCode::OK);
    assert!(hdrs.get(CONTENT_TYPE).unwrap().to_str().unwrap().contains("json"));
    let val: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(val["type"], "Feature");
    assert_eq!(val["properties"]["name"], "zone-1");
    assert!(val["properties"]["statistics"].is_object());

    // 6. POST FeatureCollection with Accept: application/x-ndjson streams NDJSON lines.
    let fc = serde_json::json!({
        "type": "FeatureCollection",
        "features": [feature]
    });
    let req_ndjson = Request::builder()
        .method(Method::POST)
        .uri("/mosaic/empty_cat/statistics")
        .header(ACCEPT, "application/x-ndjson")
        .body(Full::new(Bytes::from(fc.to_string())))
        .unwrap();
    let resp_nd = handle_mosaic_statistics(
        &engine,
        &cat_ep,
        &Method::POST,
        parse_query(None),
        req_ndjson,
    )
    .await
    .expect("empty catalog NDJSON stats should succeed");
    let (st_nd, hdrs_nd, body_nd) = read_resp_bytes(resp_nd).await;
    assert_eq!(st_nd, StatusCode::OK);
    assert!(hdrs_nd.get(CONTENT_TYPE).unwrap().to_str().unwrap().contains("ndjson"));
    let line: serde_json::Value =
        serde_json::from_str(std::str::from_utf8(&body_nd).unwrap().trim()).unwrap();
    assert_eq!(line["id"], "zone-1");
    assert!(line["statistics"].is_object());
}
