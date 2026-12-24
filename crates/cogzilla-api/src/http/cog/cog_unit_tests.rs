use super::*;

use cogzilla_tiler::SampleType;

use crate::http::test_support::TempTestFile;

struct TempTif;
impl TempTif {
    fn create_wgs84(bounds: [f64; 4], values: &[f64], w: u32, h: u32) -> TempTestFile {
        TempTestFile::write_geotiff("cog", 4326, bounds, 1, SampleType::Uint8, values, w, h)
    }
}

async fn send_req(
    engine: &Arc<TileEngine>,
    method: Method,
    uri: &str,
    body: &[u8],
    headers: &[(&str, &str)],
) -> (StatusCode, hyper::HeaderMap, Bytes) {
    crate::http::test_support::send_req(engine, method, uri, headers, Bytes::copy_from_slice(body))
        .await
}

#[tokio::test]
async fn effective_nodata_override_handles_empty_none_nan_and_mismatch() {
    assert_eq!(effective_nodata_override(&[], None), None);
    assert_eq!(effective_nodata_override(&[], Some(0.0)), Some(0.0));

    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    let tif = TempTif::create_wgs84([-10.0, -10.0, 10.0, 10.0], &[10.0; 16], 4, 4);
    let cogs = open_query_urls(&engine, &[tif.url()], None).await.unwrap();

    // COG without declared nodata: NaN matches (normalized to None), finite value kept.
    assert_eq!(effective_nodata_override(&cogs, None), None);
    assert_eq!(effective_nodata_override(&cogs, Some(f64::NAN)), None);
    assert_eq!(effective_nodata_override(&cogs, Some(0.0)), Some(0.0));
    assert_eq!(
        effective_nodata_override(&cogs, Some(-9999.0)),
        Some(-9999.0)
    );
}

#[tokio::test]
async fn cog_method_not_allowed_returns_405_with_allow_headers() {
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));

    // /cog/statistics allows GET, POST, HEAD.
    let (status, hdrs, _) = send_req(&engine, Method::PUT, "/cog/statistics", b"", &[]).await;
    assert_eq!(status, StatusCode::METHOD_NOT_ALLOWED);
    assert_eq!(
        hdrs.get(hyper::header::ALLOW).and_then(|v| v.to_str().ok()),
        Some("GET, POST, HEAD")
    );

    // POST-only endpoints reject GET with Allow: POST.
    for uri in [
        "/cog/feature",
        "/cog/feature.png",
        "/cog/feature/8x8.png",
        "/cog/points",
        "/cog/profile",
    ] {
        let (status, hdrs, _) = send_req(&engine, Method::GET, uri, b"", &[]).await;
        assert_eq!(
            status,
            StatusCode::METHOD_NOT_ALLOWED,
            "GET {uri} should be 405"
        );
        assert_eq!(
            hdrs.get(hyper::header::ALLOW).and_then(|v| v.to_str().ok()),
            Some("POST")
        );
    }

    // GET/HEAD-only endpoints reject POST with Allow: GET, HEAD.
    for uri in [
        "/cog/info",
        "/cog/info.geojson",
        "/cog/bounds",
        "/cog/validate",
        "/cog/stac",
        "/cog/tiles",
        "/cog/tiles/WebMercatorQuad",
        "/cog/tiles/0/0/0.png",
        "/cog/contours",
        "/cog/point/0,0",
        "/cog/preview",
        "/cog/bbox/0,0,1,1.png",
        "/cog/map",
        "/cog/wms",
        "/cog/viewer",
        "/cog/tilejson.json",
        "/cog/WebMercatorQuad/tilejson.json",
        "/cog/map.html",
        "/cog/WebMercatorQuad/map.html",
        "/cog/WMTSCapabilities.xml",
        "/cog/WebMercatorQuad/WMTSCapabilities.xml",
    ] {
        let (status, hdrs, _) = send_req(&engine, Method::POST, uri, b"", &[]).await;
        assert_eq!(
            status,
            StatusCode::METHOD_NOT_ALLOWED,
            "POST {uri} should be 405"
        );
        assert_eq!(
            hdrs.get(hyper::header::ALLOW).and_then(|v| v.to_str().ok()),
            Some("GET, HEAD")
        );
    }
}

#[tokio::test]
async fn cog_unknown_routes_and_tms_return_expected_errors() {
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));

    // Unknown sub-route returns 404 Not Found.
    let (status, _, _) = send_req(&engine, Method::GET, "/cog/nonexistent", b"", &[]).await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    // Unknown TileMatrixSet returns 422 (via dispatch TMS validation) and NotFound from direct handlers.
    for uri in [
        "/cog/tiles/NoSuchTMS?url=dummy.tif",
        "/cog/NoSuchTMS/WMTSCapabilities.xml?url=dummy.tif",
    ] {
        let (status, _, _) = send_req(&engine, Method::GET, uri, b"", &[]).await;
        assert!(
            matches!(
                status,
                StatusCode::NOT_FOUND | StatusCode::UNPROCESSABLE_ENTITY
            ),
            "GET {uri} expected 404 or 422, got {status}"
        );
    }

    let pq = crate::http::query::parse_query(Some("url=dummy.tif"));
    assert!(matches!(
        handle_cog_tileset(&engine, &pq, "localhost", "", "NoSuchTMS", "url=dummy.tif").await,
        Err(TilerError::NotFound(_))
    ));
    assert!(matches!(
        handle_cog_wmts(
            &engine,
            &pq,
            "localhost",
            "url=dummy.tif",
            Some("NoSuchTMS")
        )
        .await,
        Err(TilerError::NotFound(_))
    ));
}

#[tokio::test]
async fn cog_request_validation_errors_return_400() {
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    let tif = TempTif::create_wgs84([-10.0, -10.0, 10.0, 10.0], &[42.0; 16], 4, 4);
    let url = tif.url();

    for (method, uri, body) in [
        (
            Method::GET,
            format!("/cog/preview/bad_dims?url={url}"),
            &b""[..],
        ),
        (
            Method::GET,
            format!("/cog/bbox/not_a_bbox?url={url}"),
            &b""[..],
        ),
        (
            Method::GET,
            format!("/cog/bbox/not_a_bbox/8x8.png?url={url}"),
            &b""[..],
        ),
        (
            Method::GET,
            format!("/cog/bbox/0,0,1,1/bad_dims?url={url}"),
            &b""[..],
        ),
        (
            Method::POST,
            format!("/cog/feature/bad_dims?url={url}"),
            &b"{}"[..],
        ),
        (
            Method::POST,
            format!("/cog/feature.png?url={url}"),
            &b"not-json"[..],
        ),
        (
            Method::GET,
            format!("/cog/point/not_a_coord?url={url}"),
            &b""[..],
        ),
        (
            Method::GET,
            format!("/cog/tiles/WebMercatorQuad/notz/0/0.png?url={url}"),
            &b""[..],
        ),
        (
            Method::GET,
            format!("/cog/stac?url={url}&with_proj=maybe"),
            &b""[..],
        ),
        (
            Method::GET,
            format!("/cog/stac?url={url}&with_raster=nope"),
            &b""[..],
        ),
        (
            Method::GET,
            format!("/cog/stac?url={url}&with_eo=2"),
            &b""[..],
        ),
        (
            Method::GET,
            format!("/cog/statistics?url={url}&algorithm=shaded_relief"),
            &b""[..],
        ),
        (
            Method::POST,
            format!("/cog/statistics?url={url}&zones_url=zones.fgb"),
            &b"{}"[..],
        ),
    ] {
        let (status, _, _) = send_req(&engine, method.clone(), &uri, body, &[]).await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "{method} {uri} should return 400"
        );
    }
}

#[tokio::test]
async fn cog_html_tilesets_validate_tilejson_and_wmts_endpoints() {
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    let tif = TempTif::create_wgs84([-10.0, -10.0, 10.0, 10.0], &[100.0; 16], 4, 4);
    let url = tif.url();

    for uri in [
        "/cog/map.html?url=test",
        "/cog/WebMercatorQuad/map.html?url=test",
        "/cog/viewer?url=test",
    ] {
        let (status, hdrs, body) = send_req(&engine, Method::GET, uri, b"", &[]).await;
        assert_eq!(status, StatusCode::OK, "GET {uri}");
        assert_eq!(
            hdrs.get(hyper::header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok()),
            Some("text/html; charset=utf-8")
        );
        let html = std::str::from_utf8(&body).unwrap();
        assert!(
            html.contains("/cog/WebMercatorQuad/tilejson.json?url=test"),
            "HTML missing tilejson URL for {uri}"
        );
    }

    // /cog/tiles without url and with url
    for uri in ["/cog/tiles".to_string(), format!("/cog/tiles?url={url}")] {
        let (status, _, body) = send_req(&engine, Method::GET, &uri, b"", &[]).await;
        assert_eq!(status, StatusCode::OK);
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert!(json["tilesets"].as_array().is_some_and(|a| !a.is_empty()));
    }

    // /cog/tiles/WebMercatorQuad with zoom overrides
    let (status, _, body) = send_req(
        &engine,
        Method::GET,
        &format!("/cog/tiles/WebMercatorQuad?url={url}&minzoom=2&maxzoom=6"),
        b"",
        &[],
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let ts: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert!(ts["tileMatrixSetLimits"].is_array());

    // /cog/validate
    let (status, _, body) = send_req(
        &engine,
        Method::GET,
        &format!("/cog/validate?url={url}"),
        b"",
        &[],
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let val: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert!(val.is_object());

    // /cog/tilejson.json & /cog/WebMercatorQuad/tilejson.json
    for uri in [
        format!("/cog/tilejson.json?url={url}"),
        format!("/cog/WebMercatorQuad/tilejson.json?url={url}"),
    ] {
        let (status, _, body) = send_req(&engine, Method::GET, &uri, b"", &[]).await;
        assert_eq!(status, StatusCode::OK);
        let tj: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(tj["tilejson"], "3.0.0");
        assert!(tj["tiles"].as_array().is_some_and(|a| !a.is_empty()));
        assert_eq!(tj["bounds"].as_array().map(Vec::len), Some(4));
    }

    // WMTSCapabilities.xml (both multi-TMS root and explicit TMS)
    for uri in [
        format!("/cog/WMTSCapabilities.xml?url={url}"),
        format!("/cog/WebMercatorQuad/WMTSCapabilities.xml?url={url}"),
    ] {
        let (status, hdrs, body) = send_req(&engine, Method::GET, &uri, b"", &[]).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            hdrs.get(hyper::header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok()),
            Some("application/xml")
        );
        let xml = std::str::from_utf8(&body).unwrap();
        assert!(xml.contains("Capabilities") && xml.contains("WebMercatorQuad"));
    }
}

#[tokio::test]
async fn cog_stac_item_applies_query_overrides_and_returns_geojson() {
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    let tif = TempTif::create_wgs84([-10.0, -10.0, 10.0, 10.0], &[55.0; 16], 4, 4);
    let uri = format!(
        "/cog/stac?url={}&id=item-42&collection=col-1&asset_name=band&asset_roles=data,visual&extensions=https://example.com/ext&datetime=2025-05-01T00:00:00Z&with_proj=false&with_raster=false&with_eo=false",
        tif.url()
    );
    let (status, hdrs, body) = send_req(&engine, Method::GET, &uri, b"", &[]).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        hdrs.get(hyper::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok()),
        Some("application/geo+json")
    );
    let stac: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(stac["type"], "Feature");
    assert_eq!(stac["id"], "item-42");
    assert_eq!(stac["collection"], "col-1");
    assert_eq!(stac["properties"]["datetime"], "2025-05-01T00:00:00Z");
    assert_eq!(
        stac["assets"]["band"]["roles"],
        serde_json::json!(["data", "visual"])
    );
    assert!(
        stac["stac_extensions"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "https://example.com/ext")
    );
}

#[tokio::test]
async fn cog_point_and_statistics_support_etag_and_geojson_bodies() {
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    let tif = TempTif::create_wgs84([-10.0, -10.0, 10.0, 10.0], &[42.0; 16], 4, 4);
    let url = tif.url();

    // /cog/point/0,0
    let (status, _, body) = send_req(
        &engine,
        Method::GET,
        &format!("/cog/point/0,0?url={url}"),
        b"",
        &[],
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let pt: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(pt["coordinates"], serde_json::json!([0.0, 0.0]));
    assert_eq!(pt["values"], serde_json::json!([42.0]));
    assert_eq!(pt["band_names"], pt["band_descriptions"]);

    // GET /cog/statistics emits ETag and honours If-None-Match -> 304 Not Modified.
    let stats_uri = format!("/cog/statistics?url={url}");
    let (status, hdrs, body) = send_req(&engine, Method::GET, &stats_uri, b"", &[]).await;
    assert_eq!(status, StatusCode::OK);
    let stats: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(stats["b1"]["min"], serde_json::json!(42.0));
    assert_eq!(stats["b1"]["max"], serde_json::json!(42.0));
    let etag = hdrs
        .get(hyper::header::ETAG)
        .and_then(|v| v.to_str().ok())
        .expect("ETag header")
        .to_string();
    let (status_304, _, _) = send_req(
        &engine,
        Method::GET,
        &stats_uri,
        b"",
        &[("if-none-match", &etag)],
    )
    .await;
    assert_eq!(status_304, StatusCode::NOT_MODIFIED);

    // POST /cog/statistics with raw Polygon geometry wraps into Feature with statistics.
    let poly = br#"{"type":"Polygon","coordinates":[[[-5,-5],[5,-5],[5,5],[-5,5],[-5,-5]]]}"#;
    let (status, hdrs, body) = send_req(&engine, Method::POST, &stats_uri, poly, &[]).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        hdrs.get(hyper::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok()),
        Some("application/geo+json")
    );
    let feat: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(feat["type"], "Feature");
    assert_eq!(
        feat["properties"]["statistics"]["b1"]["min"],
        serde_json::json!(42.0)
    );

    // POST /cog/statistics with FeatureCollection populates statistics on each feature.
    let fc = br#"{"type":"FeatureCollection","features":[{"type":"Feature","properties":{"name":"a"},"geometry":{"type":"Polygon","coordinates":[[[-5,-5],[5,-5],[5,5],[-5,5],[-5,-5]]]}}]}"#;
    let (status, _, body) = send_req(&engine, Method::POST, &stats_uri, fc, &[]).await;
    assert_eq!(status, StatusCode::OK);
    let fc_resp: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(fc_resp["type"], "FeatureCollection");
    assert_eq!(fc_resp["features"][0]["properties"]["name"], "a");
    assert_eq!(
        fc_resp["features"][0]["properties"]["statistics"]["b1"]["max"],
        serde_json::json!(42.0)
    );
}

#[tokio::test]
async fn cog_preview_bbox_map_feature_render_png_and_oob_tile_returns_404() {
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    let tif = TempTif::create_wgs84([-10.0, -10.0, 10.0, 10.0], &[120.0; 16], 4, 4);
    let url = tif.url();
    const PNG_MAGIC: &[u8] = b"\x89PNG\r\n\x1a\n";

    for uri in [
        format!("/cog/preview.png?url={url}"),
        format!("/cog/preview/8x8.png?url={url}"),
        format!("/cog/bbox/-5,-5,5,5.png?url={url}"),
        format!("/cog/bbox/-5,-5,5,5/8x8.png?url={url}"),
        format!("/cog/map?url={url}&width=8&height=8&f=png"),
    ] {
        let (status, hdrs, body) = send_req(&engine, Method::GET, &uri, b"", &[]).await;
        assert_eq!(status, StatusCode::OK, "GET {uri}");
        assert_eq!(
            hdrs.get(hyper::header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok()),
            Some("image/png")
        );
        assert!(
            body.starts_with(PNG_MAGIC),
            "GET {uri} did not return PNG bytes"
        );
    }

    let poly = br#"{"type":"Feature","properties":{},"geometry":{"type":"Polygon","coordinates":[[[-5,-5],[5,-5],[5,5],[-5,5],[-5,-5]]]}}"#;
    let (status, hdrs, body) = send_req(
        &engine,
        Method::POST,
        &format!("/cog/feature.png?url={url}"),
        poly,
        &[],
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        hdrs.get(hyper::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok()),
        Some("image/png")
    );
    assert!(body.starts_with(PNG_MAGIC));

    // Tile 5/0/0 is in the far northwest corner, completely outside [-10,-10,10,10].
    let (status, _, body) = send_req(
        &engine,
        Method::GET,
        &format!("/cog/tiles/WebMercatorQuad/5/0/0.png?url={url}"),
        b"",
        &[],
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert!(
        std::str::from_utf8(&body)
            .unwrap_or("")
            .contains("outside dataset bounds")
    );
}

async fn viewshed_pixels(se: f64, width: usize, height: usize, radius: usize) -> Vec<u8> {
    use cogzilla_tiff::geotiff::{
        GeoTiffGridSpec, write_geotiff_typed_f64_with_nodata_and_options,
    };
    let bytes = write_geotiff_typed_f64_with_nodata_and_options(
        &[100., 100., 100., se],
        1,
        SampleType::Float32,
        Some(-9999.),
        GeoTiffGridSpec::uncompressed(2, 2, [-0.01, -0.01, 0.01, 0.01], 4326, false),
    );
    let tif = TempTestFile::write_bytes("viewshed", "tif", &bytes);
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    let uri = format!(
        "/cog/viewshed.npy?url={}&lon=0&lat=0&width={width}&height={height}&radius={radius}&refraction=1",
        tif.url()
    );
    let (status, _, body) = send_req(&engine, Method::GET, &uri, b"", &[]).await;
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    let header = cogzilla_raster::parse_npy_header(&body).unwrap();
    assert_eq!(header.shape, [height, width]);
    assert_eq!(header.descr, "|u1");
    body[header.data_offset..].to_vec()
}

#[tokio::test]
async fn cog_viewshed_includes_exact_radius() {
    assert_eq!(
        viewshed_pixels(100., 3, 4, 1000).await,
        [255, 1, 255, 1, 1, 1, 1, 1, 1, 255, 1, 255]
    );
}

#[tokio::test]
async fn cog_viewshed_preserves_declared_nodata() {
    assert_eq!(viewshed_pixels(f64::NAN, 2, 2, 1200).await, [1, 1, 1, 255]);
}

#[tokio::test]
async fn cog_viewshed_route_encodes_and_validates() {
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    let dem: Vec<f64> = (0..256)
        .map(|i| f64::from((i % 16) * 3 + (i / 16) * 2))
        .collect();
    let tif = TempTif::create_wgs84([9.9, 44.9, 10.1, 45.1], &dem, 16, 16);
    let url = tif.url();
    let get = |q: String| {
        let engine = Arc::clone(&engine);
        async move { send_req(&engine, Method::GET, &q, b"", &[]).await }
    };
    let base = format!("url={url}&lon=10&lat=45&width=64&height=64");

    let (s, h, body) = get(format!("/cog/viewshed.png?{base}&radius=5000")).await;
    assert_eq!(s, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    assert_eq!(h["content-type"], "image/png");
    assert_eq!(&body[..8], b"\x89PNG\r\n\x1a\n");

    let (s, h, body) = get(format!(
        "/cog/viewshed.npy?{base}&max_distance=5000&observer_height=10"
    ))
    .await;
    assert_eq!(s, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    assert_eq!(h["content-type"], "application/x-binary");
    assert_eq!(&body[..6], b"\x93NUMPY");
    let data = &body[body.len() - 64 * 64..];
    assert!(
        data.contains(&1) && data.contains(&255) && data.iter().all(|v| matches!(v, 0 | 1 | 255))
    );

    let (s, _, body) = get(format!("/cog/viewshed.tif?{base}&radius=5000")).await;
    assert_eq!((s, &body[..2]), (StatusCode::OK, &b"II"[..]));

    let (s, _, _) = get(format!("/cog/viewshed?url={url}&lon=50&lat=45&radius=5000")).await;
    assert_eq!(s, StatusCode::NOT_FOUND);
    for q in [
        "lon=10&lat=45&radius=5000".to_string(),
        format!("url={url}&lat=45&radius=5000"),
        format!("url={url}&lon=10&radius=5000"),
        format!("url={url}&lon=10&lat=45"),
        format!("url={url}&lon=10&lat=45&radius=500000"),
        "url=/missing.tif&lon=10&lat=45".to_string(),
    ] {
        let (s, _, body) = get(format!("/cog/viewshed.png?{q}")).await;
        assert_eq!(
            s,
            StatusCode::BAD_REQUEST,
            "{q}: {}",
            String::from_utf8_lossy(&body)
        );
    }
}

#[tokio::test]
async fn colormap_2d_paints_two_bands_and_plain_two_band_png_stays_400() {
    let values: Vec<f64> = (0..32).map(|i| f64::from(i % 16) * 6.0).collect();
    let tif = TempTestFile::write_geotiff(
        "bivariate",
        4326,
        [-90.0, -45.0, 90.0, 45.0],
        2,
        SampleType::Float32,
        &values,
        4,
        4,
    );
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    let base = format!(
        "/cog/tiles/WebMercatorQuad/0/0/0.png?url={}&bidx=1&bidx=2",
        tif.url()
    );

    let (status, _, _) = send_req(&engine, Method::GET, &base, b"", &[]).await;
    assert_eq!(
        status,
        StatusCode::BAD_REQUEST,
        "2-band PNG without colormap_2d"
    );

    let uri = format!("{base}&colormap_2d=joshua_stevens&rescale=0,100&rescale=0,100");
    let (status, hdrs, body) = send_req(&engine, Method::GET, &uri, b"", &[]).await;
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    assert_eq!(hdrs[hyper::header::CONTENT_TYPE], "image/png");
    let (w, h, rgba) = cogzilla_codec::decode_png_rgba(&body).unwrap();
    assert_eq!((w, h), (256, 256));
    assert!(rgba.chunks_exact(4).any(|p| p[3] == 255) && rgba.chunks_exact(4).any(|p| p[3] == 0));

    for bad in ["colormap_2d=nope", "colormap_space=hsv"] {
        let (status, _, body) =
            send_req(&engine, Method::GET, &format!("{base}&{bad}"), b"", &[]).await;
        assert_eq!(
            status,
            StatusCode::UNPROCESSABLE_ENTITY,
            "{bad}: {}",
            String::from_utf8_lossy(&body)
        );
    }
    let one = format!(
        "/cog/tiles/WebMercatorQuad/0/0/0.png?url={}&bidx=1&colormap_2d=teal_magenta",
        tif.url()
    );
    assert_eq!(
        send_req(&engine, Method::GET, &one, b"", &[]).await.0,
        StatusCode::BAD_REQUEST
    );

    // A buffered tile is `(256 + 2·buffer)²`; the planes must split at that size.
    let (status, _, body) = send_req(
        &engine,
        Method::GET,
        &format!("{base}&buffer=2&colormap_2d=joshua_stevens"),
        b"",
        &[],
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    let (w, h, buffered) = cogzilla_codec::decode_png_rgba(&body).unwrap();
    assert_eq!((w, h), (260, 260));
    let crop: Vec<u8> = buffered
        .chunks_exact(260 * 4)
        .skip(2)
        .take(256)
        .flat_map(|row| &row[8..8 + 256 * 4])
        .copied()
        .collect();
    let (_, _, plain) = cogzilla_codec::decode_png_rgba(
        &send_req(
            &engine,
            Method::GET,
            &format!("{base}&colormap_2d=joshua_stevens"),
            b"",
            &[],
        )
        .await
        .2,
    )
    .unwrap();
    assert_eq!(
        crop, plain,
        "buffered tile interior matches the unbuffered tile"
    );

    let tif = format!(
        "/cog/tiles/WebMercatorQuad/0/0/0.tif?url={}&bidx=1&bidx=2&colormap_2d=joshua_stevens&rescale=0,100",
        tif.url()
    );
    assert_eq!(
        send_req(&engine, Method::GET, &tif, b"", &[]).await.0,
        StatusCode::BAD_REQUEST
    );
}

#[tokio::test]
async fn vector_field_algorithms_render_uv_tiles() {
    // U = 10 m/s and V = 0 everywhere: a uniform zonal wind.
    let values: Vec<f64> = (0..32).map(|i| if i < 16 { 10.0 } else { 0.0 }).collect();
    let tif = TempTestFile::write_geotiff(
        "uv",
        4326,
        [-90.0, -45.0, 90.0, 45.0],
        2,
        SampleType::Float32,
        &values,
        4,
        4,
    );
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    let tile = |ext: &str, q: &str| {
        format!(
            "/cog/tiles/WebMercatorQuad/0/0/0.{ext}?url={}&{q}",
            tif.url()
        )
    };
    let ok = async |uri: String| {
        let (status, hdrs, body) = send_req(&engine, Method::GET, &uri, b"", &[]).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "{uri}: {}",
            String::from_utf8_lossy(&body)
        );
        (
            hdrs[hyper::header::CONTENT_TYPE]
                .to_str()
                .unwrap()
                .to_owned(),
            body,
        )
    };

    for (alg, planes) in [
        ("divergence", 1),
        ("vorticity", 1),
        ("shear_strain", 1),
        ("wind_png", 2),
    ] {
        let (_, masked) = ok(tile("npy", &format!("algorithm={alg}"))).await;
        let (_, bare) = ok(tile("npy", &format!("algorithm={alg}&return_mask=false"))).await;
        let full = cogzilla_raster::parse_npy_header(&masked).unwrap();
        let data = cogzilla_raster::parse_npy_header(&bare).unwrap();
        assert_eq!(full.shape, [planes + 1, 256, 256], "{alg}");
        assert_eq!(data.shape, [planes, 256, 256], "{alg}");
        assert_eq!(data.descr, "<f4");
        let len = planes * 256 * 256 * 4;
        assert_eq!(masked.len() - full.data_offset, len + 256 * 256 * 4);
        assert!(
            bare[data.data_offset..] == masked[full.data_offset..full.data_offset + len],
            "{alg}"
        );
    }

    for alg in ["divergence", "vorticity", "shear_strain"] {
        let (ct, png) = ok(tile("png", &format!("algorithm={alg}&colormap_name=rdbu"))).await;
        assert_eq!(ct, "image/png");
        assert_eq!(cogzilla_codec::decode_png_rgba(&png).unwrap().0, 256);
    }
    let (_, npy) = ok(tile("npy", "algorithm=vorticity&uv_frame=grid")).await;
    assert!(String::from_utf8_lossy(&npy[..128]).contains("(2, 256, 256)"));

    let (_, png) = ok(tile("png", "algorithm=wind_png")).await;
    let (w, _, rgba) = cogzilla_codec::decode_png_rgba(&png).unwrap();
    assert_eq!(w, 256);
    // Default range [-50, 50]: U = 10 → round(0.6 · 255) = 153, V = 0 → 128.
    assert!(rgba.chunks_exact(4).any(|p| p == [153, 128, 0, 255]));
    assert!(
        rgba.chunks_exact(4)
            .filter(|p| p[3] != 255)
            .all(|p| p == [0, 0, 0, 0])
    );
    let (_, rgb) = ok(tile("png", "algorithm=wind_png&return_mask=false")).await;
    assert_eq!(rgb[25], 2); // PNG IHDR truecolour without alpha
    assert!(
        cogzilla_codec::decode_png_rgba(&rgb)
            .unwrap()
            .2
            .as_chunks::<4>()
            .0
            .contains(&[153, 128, 0, 255])
    );
    let (_, npy) = ok(tile("npy", "algorithm=wind_png")).await;
    let hdr = String::from_utf8_lossy(&npy[..128]);
    assert!(
        hdr.contains("(3, 256, 256)") && hdr.contains("<f4"),
        "{hdr}"
    );

    let status = |uri: String| {
        let engine = &engine;
        async move { send_req(engine, Method::GET, &uri, b"", &[]).await.0 }
    };
    assert_eq!(
        status(tile("png", "algorithm=vorticity&uv_frame=bogus")).await,
        StatusCode::UNPROCESSABLE_ENTITY
    );
    let one = TempTestFile::write_geotiff(
        "u_only",
        4326,
        [-90.0, -45.0, 90.0, 45.0],
        1,
        SampleType::Float32,
        &values[..16],
        4,
        4,
    );
    let one = format!(
        "/cog/tiles/WebMercatorQuad/0/0/0.png?url={}&algorithm=vorticity",
        one.url()
    );
    assert_eq!(status(one).await, StatusCode::BAD_REQUEST);
    assert_eq!(
        status(tile("jpg", "algorithm=wind_png")).await,
        StatusCode::BAD_REQUEST
    );
    assert_eq!(
        status(tile("tif", "algorithm=wind_png&rescale=-50,50")).await,
        StatusCode::BAD_REQUEST
    );
    let utm = format!(
        "/cog/tiles/UTM31WGS84Quad/1/0/0.png?url={}&algorithm=vorticity",
        tif.url()
    );
    assert_eq!(status(utm).await, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn vector_field_grid_uv_rotates_by_source_convergence_in_a_projected_tms() {
    // Grid-relative due "north" (U = 0, V = 10) in UTM 31N, rendered on that same UTM grid: earth
    // (East, North) differs by the source convergence, which is large far from the meridian.
    let values: Vec<f64> = (0..32).map(|i| if i < 16 { 0.0 } else { 10.0 }).collect();
    let tif = TempTestFile::write_geotiff(
        "uv_utm",
        32631,
        [-500.0e3, 3.0e6, 1.5e6, 6.0e6],
        2,
        SampleType::Float32,
        &values,
        4,
        4,
    );
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    let uri = format!(
        "/cog/tiles/UTM31WGS84Quad/1/0/0.npy?url={}&algorithm=wind_png&uv_frame=grid",
        tif.url()
    );
    let (status, _, npy) = send_req(&engine, Method::GET, &uri, b"", &[]).await;
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&npy));
    let data = 10 + u16::from_le_bytes([npy[8], npy[9]]) as usize;
    let plane = |k: usize, p: usize| {
        f32::from_le_bytes(npy[data + 4 * (k * 65536 + p)..][..4].try_into().unwrap())
    };

    let source = cogzilla_tiler::CrsModel::from_epsg(32631).unwrap();
    let cell = 78140.3572602559;
    let mut checked = 0;
    for p in (0..65536).filter(|&p| plane(2, p) > 0.0) {
        let (x, y) = (
            -9501965.72931276 + (p % 256) as f64 * cell + cell / 2.0,
            20003931.4586255 - (p / 256) as f64 * cell - cell / 2.0,
        );
        let gamma = source.local_frame(x, y).unwrap().grid_convergence_rad;
        let (eu, ev) = cogzilla_tiler::rotate_uv_grid_to_earth(0.0, 10.0, gamma);
        assert!(
            (plane(0, p) - eu).abs() < 0.05 && (plane(1, p) - ev).abs() < 0.05,
            "pixel {p}: ({}, {}) vs ({eu}, {ev})",
            plane(0, p),
            plane(1, p)
        );
        checked += usize::from(eu.abs() > 1.0);
    }
    assert!(
        checked > 0,
        "some pixels have a convergence large enough to tell the frames apart"
    );
}

#[tokio::test]
async fn wind_glyphs_render_on_cog_and_stac_and_are_refused_by_statistics() {
    // A 50 kt (25.72 m/s) westerly as one 2-band COG and as two 1-band STAC assets.
    let bounds = [-90.0, -45.0, 90.0, 45.0];
    let values: Vec<f64> = (0..32).map(|i| if i < 16 { 25.72 } else { 0.0 }).collect();
    let uv = TempTestFile::write_geotiff(
        "uv_glyph",
        4326,
        bounds,
        2,
        SampleType::Float32,
        &values,
        4,
        4,
    );
    let u = TempTestFile::write_geotiff(
        "u_glyph",
        4326,
        bounds,
        1,
        SampleType::Float32,
        &values[..16],
        4,
        4,
    );
    let v = TempTestFile::write_geotiff(
        "v_glyph",
        4326,
        bounds,
        1,
        SampleType::Float32,
        &values[16..],
        4,
        4,
    );
    let asset = |f: &TempTestFile| serde_json::json!({ "href": f.path_str(), "type": "image/tiff; application=geotiff" });
    let item = TempTestFile::write_json(
        "uv_item",
        &serde_json::json!({
            "type": "Feature", "stac_version": "1.0.0", "id": "uv",
            "geometry": { "type": "Polygon", "coordinates": [[[-90.0, -45.0], [90.0, -45.0], [90.0, 45.0], [-90.0, 45.0], [-90.0, -45.0]]] },
            "bbox": bounds, "properties": { "datetime": "2025-01-01T00:00:00Z" },
            "assets": { "u": asset(&u), "v": asset(&v) },
        }),
    );
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    let get = async |uri: String| send_req(&engine, Method::GET, &uri, b"", &[]).await;
    for alg in ["wind_barbs", "quiver"] {
        let (st, hdrs, png) = get(format!(
            "/cog/tiles/WebMercatorQuad/1/0/0.png?url={}&algorithm={alg}",
            uv.url()
        ))
        .await;
        assert_eq!(
            st,
            StatusCode::OK,
            "{alg}: {}",
            String::from_utf8_lossy(&png)
        );
        assert_eq!(hdrs[hyper::header::CONTENT_TYPE], "image/png");
        let (w, _, rgba) = cogzilla_codec::decode_png_rgba(&png).unwrap();
        assert_eq!(w, 256);
        assert!(
            rgba.chunks_exact(4).any(|p| p == [0, 0, 0, 255])
                && rgba.chunks_exact(4).any(|p| p == [0, 0, 0, 0]),
            "{alg}"
        );
        let (st, _, stac) = get(format!(
            "/stac/tiles/WebMercatorQuad/1/0/0.png?url={}&assets=u&assets=v&algorithm={alg}",
            item.path_str()
        ))
        .await;
        assert_eq!(
            st,
            StatusCode::OK,
            "{alg}: {}",
            String::from_utf8_lossy(&stac)
        );
        assert_eq!(
            cogzilla_codec::decode_png_rgba(&stac).unwrap().2,
            rgba,
            "{alg}: /stac draws what /cog draws"
        );
        let (st, _, webp) = get(format!(
            "/cog/tiles/WebMercatorQuad/1/0/0.webp?url={}&algorithm={alg}",
            uv.url()
        ))
        .await;
        assert_eq!((st, &webp[8..12]), (StatusCode::OK, &b"WEBP"[..]));
    }
    let tile = |q: &str| format!("/cog/tiles/WebMercatorQuad/1/0/0.png?url={}&{q}", uv.url());
    for bad in [
        tile("algorithm=wind_barbs&algorithm_params=%7B%22spacing%22%3A4%7D"),
        tile("algorithm=wind_barbs&algorithm_params=%7B%22units%22%3A%22mph%22%7D"),
        tile("algorithm=quiver&algorithm_params=%7B%22uv_frame%22%3A%22sideways%22%7D"),
        format!(
            "/cog/tiles/WebMercatorQuad/1/0/0.npy?url={}&algorithm=wind_barbs",
            uv.url()
        ),
        format!(
            "/cog/tiles/WebMercatorQuad/1/0/0.jpg?url={}&algorithm=quiver",
            uv.url()
        ),
        format!("/cog/statistics?url={}&algorithm=wind_barbs", uv.url()),
        format!("/cog/statistics?url={}&algorithm=quiver", uv.url()),
        format!(
            "/stac/statistics?url={}&assets=u&assets=v&algorithm=wind_barbs",
            item.path_str()
        ),
    ] {
        let (st, _, body) = get(bad.clone()).await;
        assert_eq!(
            st,
            StatusCode::BAD_REQUEST,
            "{bad}: {}",
            String::from_utf8_lossy(&body)
        );
    }
    let (st, _, _) = get(tile("algorithm=quiver&algorithm_params=%7B%22units%22%3A%22kt%22%2C%22spacing%22%3A64%2C%22scale%22%3A30%2C%22line_width%22%3A2%7D")).await;
    assert_eq!(st, StatusCode::OK);
}

#[tokio::test]
async fn stac_vector_fields_read_the_selected_band_of_each_asset_and_refuse_mixed_frames() {
    let bounds = [-90.0, -45.0, 90.0, 45.0];
    // Band 1 of each asset is a decoy (a 30 m/s southerly); band 2 is the wind (a 25.72 m/s westerly).
    let plane = |x: f64| vec![x; 16];
    let uv = TempTestFile::write_geotiff(
        "uv_ref",
        4326,
        bounds,
        2,
        SampleType::Float32,
        &[plane(25.72), plane(0.0)].concat(),
        4,
        4,
    );
    let u2 = TempTestFile::write_geotiff(
        "u_two",
        4326,
        bounds,
        2,
        SampleType::Float32,
        &[plane(0.0), plane(25.72)].concat(),
        4,
        4,
    );
    let v2 = TempTestFile::write_geotiff(
        "v_two",
        4326,
        bounds,
        2,
        SampleType::Float32,
        &[plane(30.0), plane(0.0)].concat(),
        4,
        4,
    );
    let item = |name: &str, u: &TempTestFile, v: &TempTestFile, b: [f64; 4]| {
        let asset = |f: &TempTestFile| serde_json::json!({ "href": f.path_str(), "type": "image/tiff; application=geotiff" });
        TempTestFile::write_json(
            name,
            &serde_json::json!({
                "type": "Feature", "stac_version": "1.0.0", "id": name,
                "geometry": { "type": "Polygon", "coordinates": [[[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]], [b[0], b[1]]]] },
                "bbox": b, "properties": { "datetime": "2025-01-01T00:00:00Z" },
                "assets": { "u": asset(u), "v": asset(v) },
            }),
        )
    };
    let multi = item("uv_multi", &u2, &v2, bounds);
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    let get = async |uri: String| send_req(&engine, Method::GET, &uri, b"", &[]).await;
    let png = |body: &Bytes| cogzilla_codec::decode_png_rgba(body).unwrap().2;
    for alg in ["wind_barbs", "quiver"] {
        let (st, _, want) = get(format!(
            "/cog/tiles/WebMercatorQuad/1/0/0.png?url={}&algorithm={alg}",
            uv.url()
        ))
        .await;
        assert_eq!(st, StatusCode::OK);
        let uri = format!(
            "/stac/tiles/WebMercatorQuad/1/0/0.png?url={}&assets=u&assets=v&asset_bidx=u%7C2&asset_bidx=v%7C2&algorithm={alg}",
            multi.path_str()
        );
        let (st, _, got) = get(uri).await;
        assert_eq!(
            st,
            StatusCode::OK,
            "{alg}: {}",
            String::from_utf8_lossy(&got)
        );
        assert_eq!(png(&got), png(&want), "{alg}: band 2 of each asset");
    }

    // Grid-relative components from two UTM zones have no common basis to rotate.
    let utm = [400_000.0, 4_900_000.0, 600_000.0, 5_100_000.0];
    let u31 = TempTestFile::write_geotiff(
        "u31",
        32631,
        utm,
        1,
        SampleType::Float32,
        &plane(10.0),
        4,
        4,
    );
    let v32 =
        TempTestFile::write_geotiff("v32", 32632, utm, 1, SampleType::Float32, &plane(0.0), 4, 4);
    let mixed = item("uv_mixed", &u31, &v32, [-6.0, 40.0, 15.0, 50.0]);
    let tile = |frame: &str| {
        format!(
            "/stac/tiles/WebMercatorQuad/3/4/2.png?url={}&assets=u&assets=v&algorithm=quiver&uv_frame={frame}",
            mixed.path_str()
        )
    };
    let (st, _, body) = get(tile("grid")).await;
    assert_eq!(
        st,
        StatusCode::BAD_REQUEST,
        "{}",
        String::from_utf8_lossy(&body)
    );
    let (st, _, body) = get(tile("earth")).await;
    assert_eq!(st, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
}

#[tokio::test]
async fn colormaps_2d_routes_list_and_draw_legends() {
    let engine = Arc::new(TileEngine::new(1024 * 1024));
    let (status, _, body) = send_req(&engine, Method::GET, "/colorMaps2d", b"", &[]).await;
    assert_eq!(status, StatusCode::OK);
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["colormaps"].as_array().unwrap().len(), 4);

    let (status, hdrs, body) = send_req(
        &engine,
        Method::GET,
        "/colorMaps2d/blue_orange.png?width=32",
        b"",
        &[],
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(hdrs[hyper::header::CONTENT_TYPE], "image/png");
    assert_eq!(cogzilla_codec::decode_png_rgba(&body).unwrap().0, 32);
    assert_eq!(
        send_req(&engine, Method::GET, "/colorMaps2d/viridis.png", b"", &[])
            .await
            .0,
        StatusCode::NOT_FOUND
    );
}

async fn bake_matches_live(
    engine: &Arc<TileEngine>,
    tif: &TempTestFile,
    query: &str,
    format: &str,
) -> Vec<u8> {
    let dir = tempfile::tempdir().unwrap();
    let req = bake::BakeRequest {
        input: tif.url(),
        output: dir.path().join("test.pmtiles"),
        min_zoom: 0,
        max_zoom: 0,
        format: format.into(),
        concurrency: 1,
        query: Some(query.into()),
    };
    bake::bake_cog_pmtiles(engine, &req).await.unwrap();
    let archive = std::fs::read(req.output).unwrap();
    let header = cogzilla_pmtiles::PmTilesHeader::parse(&archive).unwrap();
    let tile = header
        .find_tile(cogzilla_tiler::TileCoord::new(0, 0, 0), |r| {
            Ok(&archive[r.start as usize..r.end as usize])
        })
        .unwrap()
        .unwrap();
    let baked = &archive[tile.range().start as usize..tile.range().end as usize];
    let uri = format!(
        "/cog/tiles/WebMercatorQuad/0/0/0.{format}?url={}&{query}",
        tif.url()
    );
    let (status, _, live) = send_req(engine, Method::GET, &uri, b"", &[]).await;
    assert_eq!(status, StatusCode::OK, "{uri}");
    if format != "png" {
        assert!(baked == live.as_ref(), "{uri}");
        return vec![];
    }
    if query.contains("colormap_2d=") {
        assert!(baked == live.as_ref(), "{uri}");
    }
    let (_, _, rgba) = cogzilla_codec::decode_png_rgba(baked).unwrap();
    assert!(
        rgba == cogzilla_codec::decode_png_rgba(&live).unwrap().2,
        "{uri}"
    );
    rgba
}

#[tokio::test]
async fn bake_return_mask_matches_live_nodata() {
    let tif = TempTif::create_wgs84([-180., -85., 180., 85.], &[0., 7., 7., 7.], 2, 2);
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    for mask in [true, false] {
        let query = format!("nodata=0&return_mask={mask}");
        let rgba = bake_matches_live(&engine, &tif, &query, "png").await;
        let i = (64 * 256 + 64) * 4;
        assert_eq!(&rgba[i..i + 4], &[0, 0, 0, if mask { 0 } else { 255 }]);
        assert!(rgba.as_chunks::<4>().0.contains(&[7, 7, 7, 255]));
        bake_matches_live(&engine, &tif, &query, "webp").await;
        bake_matches_live(&engine, &tif, &query, "jpg").await;
    }
    let empty = TempTif::create_wgs84([-180., -85., 180., 85.], &[0.; 4], 2, 2);
    let rgba = bake_matches_live(&engine, &empty, "nodata=0&return_mask=false", "png").await;
    assert!(rgba.as_chunks::<4>().0.iter().all(|p| *p == [0, 0, 0, 255]));
}

#[tokio::test]
async fn colormap_2d_rejects_scientific_jxl() {
    let tif = TempTestFile::write_geotiff(
        "bivariate_jxl",
        4326,
        [-90., -45., 90., 45.],
        2,
        SampleType::Uint16,
        &[1000., 2000.],
        1,
        1,
    );
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    for route in [
        "tiles/WebMercatorQuad/0/0/0.jxl",
        "preview/4x2.jxl",
        "bbox/-90,-45,90,45/4x2.jxl",
    ] {
        let uri = format!("/cog/{route}?url={}&colormap_2d=blue_orange", tif.url());
        let (status, _, body) = send_req(&engine, Method::GET, &uri, b"", &[]).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{uri}");
        assert!(
            String::from_utf8_lossy(&body).contains("colormap_2d"),
            "{uri}"
        );
    }
}

#[tokio::test]
async fn bake_colormap_2d_matches_live_and_rectangular_outputs() {
    let tif = TempTestFile::write_geotiff(
        "bake2d",
        4326,
        [-90., -45., 90., 45.],
        2,
        SampleType::Uint8,
        &[10., 20.],
        1,
        1,
    );
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    let base = "colormap_2d=blue_orange";
    // Both channels at the lower bound paint neutral grey. A greyscale encoder
    // would preserve the decoded pixels but change the encoded tile.
    let neutral = format!("{base}&rescale=10,255&rescale=20,255");
    let rgba = bake_matches_live(&engine, &tif, &neutral, "png").await;
    assert!(rgba.as_chunks::<4>().0.contains(&[232, 232, 232, 255]));
    bake_matches_live(&engine, &tif, &neutral, "jpg").await;

    for selection in ["", "&bidx=1&bidx=2", "&expression=b1%3Bb2"] {
        for ranges in ["", "&rescale=0,255", "&rescale=0,10&rescale=0,20"] {
            let expected = if ranges.ends_with(",20") {
                [60, 60, 70, 255]
            } else {
                [220, 222, 223, 255]
            };
            let query = format!("{base}{selection}{ranges}");
            let rgba = bake_matches_live(&engine, &tif, &query, "png").await;
            assert_eq!(&rgba[..4], &[0; 4]);
            let i = (128 * 256 + 128) * 4;
            assert_eq!(&rgba[i..i + 4], &expected, "{query}");
            for route in ["preview/4x2.png", "bbox/-90,-45,90,45/4x2.png"] {
                let uri = format!("/cog/{route}?url={}&{query}", tif.url());
                let (status, _, body) = send_req(&engine, Method::GET, &uri, b"", &[]).await;
                assert_eq!(
                    status,
                    StatusCode::OK,
                    "{uri} {}",
                    String::from_utf8_lossy(&body)
                );
                let (w, h, rgba) = cogzilla_codec::decode_png_rgba(&body).unwrap();
                assert_eq!((w, h), (4, 2));
                assert!(
                    rgba.as_chunks::<4>().0.iter().all(|p| *p == expected),
                    "{uri} {rgba:?}"
                );
            }
        }
    }
    let rgba = bake_matches_live(&engine, &tif, &format!("{base}&return_mask=false"), "png").await;
    assert_eq!(&rgba[..4], &[0, 0, 0, 255]);

    let single = TempTif::create_wgs84([-90., -45., 90., 45.], &[10.], 1, 1);
    for (source, extra) in [(&single, ""), (&tif, "&rescale=0,30")] {
        let query = format!("{base}&rescale=0,10&rescale=0,20{extra}");
        for route in [
            "tiles/WebMercatorQuad/0/0/0.png",
            "preview.png",
            "bbox/-90,-45,90,45.png",
        ] {
            let uri = format!("/cog/{route}?url={}&{query}", source.url());
            assert_eq!(
                send_req(&engine, Method::GET, &uri, b"", &[]).await.0,
                StatusCode::BAD_REQUEST,
                "{uri}"
            );
        }
    }
}

fn projected_fixture() -> (TempTestFile, TempTestFile) {
    let bounds = [-106.5, 36., -98.5, 44.];
    let tif = TempTif::create_wgs84(bounds, &[1., 2., 3., 4.], 2, 2);
    let item = TempTestFile::write_json(
        "projected_item",
        &serde_json::json!({
            "type":"Feature","stac_version":"1.0.0","id":"projected","bbox":bounds,
            "geometry":{"type":"Polygon","coordinates":[[[-106.5,36],[-98.5,36],[-98.5,44],[-106.5,44],[-106.5,36]]]},
            "properties":{"datetime":"2025-01-01T00:00:00Z"},
            "assets":{"data":{"href":tif.url(),"type":"image/tiff; application=geotiff"}}
        }),
    );
    (tif, item)
}

#[tokio::test]
async fn cross_utm_maps_sample_directly_projected_center() {
    let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
    let (tif, item) = projected_fixture();
    for route in [
        format!("cog/map?url={}", tif.url()),
        format!("stac/map?url={}&assets=data", item.url()),
    ] {
        let uri = format!(
            "/{route}&bbox=100000,4200000,300000,4600000&bbox-crs=EPSG:32614&crs=EPSG:32613&width=1&height=1&resampling=nearest&f=png&rescale=0,255"
        );
        let (status, _, bytes) = send_req(&engine, Method::GET, &uri, b"", &[]).await;
        assert_eq!(status, StatusCode::OK, "{uri}: {bytes:?}");
        let (w, h, rgba) = cogzilla_codec::decode_png_rgba(&bytes).unwrap();
        assert_eq!((w, h, rgba[0]), (1, 1, 3), "{uri}");
    }
}

#[tokio::test]
async fn cross_utm_feature_keeps_curved_triangle_edge() {
    let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
    let tif = TempTif::create_wgs84([-115., 30., -90., 50.], &[120.; 4], 2, 2);
    let uri = format!(
        "/cog/feature/2x2.png?url={}&coord_crs=EPSG:32614&dst_crs=EPSG:32613&return_mask=true",
        tif.url()
    );
    let body = br#"{"type":"Polygon","coordinates":[[[400000,4100000],[100000,4700000],[100000,4100000],[400000,4100000]]]}"#;
    let (status, _, bytes) = send_req(&engine, Method::POST, &uri, body, &[]).await;
    assert_eq!(status, StatusCode::OK, "{bytes:?}");
    let (w, h, rgba) = cogzilla_codec::decode_png_rgba(&bytes).unwrap();
    assert_eq!((w, h), (2, 2));
    assert_eq!(
        rgba.chunks_exact(4).map(|p| p[3]).collect::<Vec<_>>(),
        [255; 4]
    );
}

#[tokio::test]
async fn projected_statistics_sample_requested_grid() {
    use serde_json::{Value, json};
    let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
    let (tif, item) = projected_fixture();
    let mosaic = TempTestFile::write_json(
        "projected_mosaic",
        &json!({"mosaicjson":"0.0.3","version":"1.0.0","minzoom":0,"maxzoom":4,"quadkey_zoom":0,"bounds":[-106.5,36,-98.5,44],"tiles":{"":[tif.url()]}}),
    );
    let tmp = tempfile::tempdir().unwrap();
    cogzilla_zarr::fixture::ZarrFixtureBuilder::v2()
        .consolidated(true)
        .lat_lon_f64(&[42., 38.], &[-104.5, -100.5])
        .array_meta(
            "v",
            &[2, 2],
            &[2, 2],
            "|u1",
            &["y", "x"],
            json!(0),
            json!({}),
        )
        .chunk("v", &[0, 0], vec![1, 2, 3, 4])
        .write_to_dir(tmp.path());
    let merc = cogzilla_tiler::CrsModel::from_epsg(3857).unwrap();
    let (x, y) = merc.from_lonlat_deg_raw(-105., 37.);
    let (u, v) = merc.from_lonlat_deg_raw(-103., 42.9);
    let body = json!({
        "type":"Feature","properties":{},
        "geometry":{"type":"Polygon","coordinates":[[[x,y],[u,y],[u,v],[x,v],[x,y]]]}
    })
    .to_string();
    // At height 32 the rectangle spans 9 Mercator columns (ceil of 8.31), versus 11 in degrees.
    let uri = format!(
        "/zarr/statistics?url={}&variable=v&coord_crs=EPSG:3857&dst_crs=EPSG:3857&height=32&area_weighted=false",
        tmp.path().display()
    );
    let (status, _, bytes) = send_req(&engine, Method::POST, &uri, body.as_bytes(), &[]).await;
    assert_eq!(status, StatusCode::OK, "{uri}: {bytes:?}");
    let doc: Value = serde_json::from_slice(&bytes).unwrap();
    let band = doc["properties"]["statistics"]
        .as_object()
        .unwrap()
        .values()
        .next()
        .unwrap();
    assert_eq!(band["count"].as_f64(), Some(288.), "{doc}");
    for route in [
        format!("stac/statistics?url={}&assets=data", item.url()),
        format!("mosaicjson/statistics?url={}", mosaic.url()),
        format!("zarr/statistics?url={}&variable=v", tmp.path().display()),
        format!("cog/statistics?url={}", tif.url()),
    ] {
        // The geographic midpoint lies south of 40 degrees, the Mercator midpoint north.
        for (epsg, width, height, sum) in [
            (3857, 1, 1, 1.),
            (4326, 1, 1, 3.),
            (3857, 1, 2, 4.),
            (3857, 2, 1, 2.),
        ] {
            let count = f64::from(width * height);
            let uri = format!(
                "/{route}&coord_crs=EPSG:3857&dst_crs=EPSG:{epsg}&width={width}&height={height}&resampling=nearest&area_weighted=false"
            );
            let (status, _, bytes) =
                send_req(&engine, Method::POST, &uri, body.as_bytes(), &[]).await;
            assert_eq!(status, StatusCode::OK, "{uri}: {bytes:?}");
            let doc: Value = serde_json::from_slice(&bytes).unwrap();
            let stats = &doc["properties"]["statistics"];
            let band = stats.as_object().unwrap().values().next().unwrap();
            for (key, want) in [("count", count), ("sum", sum), ("mean", sum / count)] {
                assert_eq!(band[key].as_f64(), Some(want), "{uri}: {doc}");
            }
        }
    }
}

#[tokio::test]
async fn cog_dem_statistics_size_grid_in_destination_crs() {
    let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
    let (tif, _item) = projected_fixture();
    let body = br#"{"type":"Polygon","coordinates":[[[-105,37],[-103,37],[-103,42.9],[-105,42.9],[-105,37]]]}"#;
    for (epsg, dims, count) in [
        (4326, "max_size=32", 352.),
        (3857, "max_size=32", 288.),
        (3857, "width=10&height=20", 200.),
    ] {
        let uri = format!(
            "/cog/statistics?url={}&algorithm=slope&dst_crs=EPSG:{epsg}&{dims}",
            tif.url()
        );
        let (status, _, bytes) = send_req(&engine, Method::POST, &uri, body, &[]).await;
        assert_eq!(status, StatusCode::OK, "{uri}: {bytes:?}");
        let doc: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            doc["properties"]["statistics"]["b1"]["count"].as_f64(),
            Some(count),
            "{uri}: {doc}"
        );
    }
}

#[tokio::test]
async fn multi_expr_partial_nodata_3147() {
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    let values = [1., 2., 2., 2., 3., 3., 3., 3., 5., 5., 5., 5.];
    let fixture = |bands| {
        TempTestFile::write_geotiff(
            "expr",
            4326,
            [0., 0., 2., 2.],
            bands,
            SampleType::Uint16,
            &values[..4 * bands],
            2,
            2,
        )
    };
    let pair = fixture(2);
    let rgb = fixture(3);
    for (ext, query) in [
        ("npy", "expression=b1;b2"),
        ("npy", "expression=b1/b2;b2"),
        ("npy", "expression=b1%2Bb2"),
        ("npy", "bidx=1&bidx=2"),
        ("png", "expression=b3;b2;b1&rescale=0,10"),
    ] {
        let uri = format!(
            "/cog/bbox/0,0,2,2/2x2.{ext}?url={}&nodata=1&{query}",
            if ext == "png" { rgb.url() } else { pair.url() }
        );
        let (status, _, body) = send_req(&engine, Method::GET, &uri, &[], &[]).await;
        assert_eq!(status, StatusCode::OK, "{uri}");
        if ext == "png" {
            let (_, _, rgba) = cogzilla_codec::decode_png_rgba(&body).unwrap();
            assert_eq!((rgba[3], rgba[7]), (0, 255));
        } else if query.starts_with("bidx") {
            assert_eq!(&body[body.len() - 8..], &[255; 8]);
        } else {
            let hdr = cogzilla_raster::parse_npy_header(&body).unwrap();
            assert_eq!(hdr.shape, [if query.contains(';') { 3 } else { 2 }, 2, 2]);
            if query.contains('/') {
                assert_eq!(hdr.descr, "<f8");
                let mask: Vec<_> = body[hdr.data_offset + 8 * 8..]
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .copied()
                    .map(f64::from_le_bytes)
                    .collect();
                assert_eq!(mask, [f64::MIN, f64::MAX, f64::MAX, f64::MAX]);
                continue;
            }
            assert_eq!(hdr.descr, "<i4");
            let values: Vec<_> = body[hdr.data_offset..]
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(i32::from_le_bytes)
                .collect();
            assert_eq!(
                &values[values.len() - 4..],
                &[i32::MIN, i32::MAX, i32::MAX, i32::MAX],
                "{query}"
            );
            assert_eq!(values[1], if query.contains(';') { 2 } else { 5 });
        }
    }
}

#[tokio::test]
async fn multi_expr_rescaled_tiff_3147() {
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    let tif = TempTestFile::write_geotiff(
        "expr",
        4326,
        [0., 0., 1., 1.],
        3,
        SampleType::Uint8,
        &[9., 3., 11.],
        1,
        1,
    );
    let mosaic = TempTestFile::write_json(
        "expr_mosaic",
        &serde_json::json!({
            "mosaicjson":"0.0.3", "version":"1.0.0","minzoom":0,"maxzoom":12,
            "quadkey_zoom":0,"bounds":[0,0,1,1],"tiles":{"":[tif.url()]}
        }),
    );
    let item = TempTestFile::write_json(
        "expr_item",
        &serde_json::json!({
            "type":"Feature","stac_version":"1.0.0","id":"expr","geometry":null,
            "bbox":[0,0,1,1],"properties":{"datetime":"2025-01-01T00:00:00Z"},
            "assets":{"visual":{"href":tif.url(),"type":"image/tiff; application=geotiff"}},"links":[]
        }),
    );
    for (route, url) in [
        ("cog/bbox/0,0,1,1/1x1", tif.url()),
        ("cog/tiles/WebMercatorQuad/10/512/511", tif.url()),
        ("cog/preview", tif.url()),
        ("cog/feature/1x1", tif.url()),
        ("mosaicjson/bbox/0,0,1,1/1x1", mosaic.url()),
        ("mosaicjson/tiles/WebMercatorQuad/10/512/511", mosaic.url()),
        (
            "stac/bbox/0,0,1,1/1x1",
            format!("{}&assets=visual", item.url()),
        ),
    ] {
        if route.contains("bbox") {
            for (query, alpha) in [("expression=b3;b2;b1", 0), ("bidx=3&bidx=2&bidx=1", 255)] {
                let uri = format!("/{route}.png?url={url}&{query}&rescale=0,12&nodata=9");
                let (status, _, body) = send_req(&engine, Method::GET, &uri, &[], &[]).await;
                assert_eq!(
                    status,
                    StatusCode::OK,
                    "{uri} {}",
                    String::from_utf8_lossy(&body)
                );
                let (_, _, rgba) = cogzilla_codec::decode_png_rgba(&body).unwrap();
                assert_eq!(rgba[3], alpha, "{uri}");
            }
        }
        let uri = format!("/{route}.tif?url={url}&expression=b1/b2;b3&rescale=1,11");
        let (method, payload): (_, &[u8]) = if route.contains("feature") {
            (
                Method::POST,
                br#"{"type":"Polygon","coordinates":[[[0,0],[1,0],[1,1],[0,1],[0,0]]]}"#,
            )
        } else {
            (Method::GET, &[])
        };
        let (status, _, body) = send_req(&engine, method, &uri, payload, &[]).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "{uri} {}",
            String::from_utf8_lossy(&body)
        );
        let index = cogzilla_tiff::parse_cog(&body).unwrap();
        let image = index.full_res();
        assert_eq!(
            (image.sample_type, image.samples_per_pixel),
            (SampleType::Uint8, 2),
            "{uri}"
        );
        assert!(image.mask_ifd.is_some(), "{uri}");
        let offset = image.tile_offsets[0] as usize;
        assert_eq!(body[offset], 51, "{uri}");
        assert_eq!(
            body[image
                .tile_offsets
                .get(1)
                .map_or(offset + 1, |&v| v as usize)],
            255,
            "{uri}"
        );
    }
}

#[tokio::test]
async fn multi_expr_tiff_independent_ranges_3147() {
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    let tif = TempTestFile::write_geotiff(
        "ranges",
        4326,
        [0., 0., 1., 1.],
        2,
        SampleType::Uint16,
        &[10., 20.],
        1,
        1,
    );
    let uri = format!(
        "/cog/bbox/0,0,1,1/1x1.tif?url={}&expression=b1;b2;b1;b2&rescale=0,10&rescale=0,100&rescale=0,50&rescale=20,30&return_mask=false",
        tif.url()
    );
    let (status, _, body) = send_req(&engine, Method::GET, &uri, &[], &[]).await;
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    let index = cogzilla_tiff::parse_cog(&body).unwrap();
    let image = index.full_res();
    assert_eq!(
        (image.sample_type, image.samples_per_pixel),
        (SampleType::Uint8, 4)
    );
    assert!(image.mask_ifd.is_none());
    let offset = image.tile_offsets[0] as usize;
    assert_eq!(&body[offset..offset + 4], &[255, 51, 51, 0]);
}

#[tokio::test]
async fn cog_map_honors_resampling_on_a_user_defined_crs() {
    // Transverse Mercator on a central meridian no EPSG code uses.
    #[rustfmt::skip]
    let keys: [u16; 40] = [
        1, 1, 0, 9,
        1024, 0, 1, 1,
        2048, 0, 1, 4326,
        3072, 0, 1, 32767,
        3075, 0, 1, 1,
        3076, 0, 1, 9001,
        3080, 34736, 1, 0,
        3082, 34736, 1, 1,
        3083, 34736, 1, 2,
        3092, 34736, 1, 3,
    ];
    let params = [-121.5_f64, 500_000.0, 0.0, 0.9996];
    let pixels: Vec<f32> = (0..16).map(|v| (v * v) as f32).collect();
    let tif = cogzilla_tiff::fixture::RawTiffBuilder::new(4, 4)
        .scale_tiepoint(
            [100.0, 100.0, 0.0],
            vec![0.0, 0.0, 0.0, 500_000.0, 4_200_000.0, 0.0],
        )
        .extra_tag(
            34735,
            3,
            40,
            keys.into_iter().flat_map(u16::to_le_bytes).collect(),
        )
        .extra_tag(
            34736,
            12,
            4,
            params.into_iter().flat_map(f64::to_le_bytes).collect(),
        )
        .pixels_f32(&pixels)
        .build();
    let tif = TempTestFile::write_bytes("usercrs", "tif", &tif);
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    let url = tif.url();
    let map = async |query: &str| {
        let uri = format!("/cog/map?url={url}&width=16&height=16&format=npy{query}");
        let (status, _, body) = send_req(&engine, Method::GET, &uri, b"", &[]).await;
        assert_eq!(status, StatusCode::OK, "GET {uri}");
        body
    };

    // The file's own CRS: `resampling` applies.
    let native = map("").await;
    assert!(
        map("&resampling=bilinear").await != native,
        "resampling= ignored"
    );
    assert!(
        map("&reproject=bilinear").await == native,
        "reproject= applied"
    );

    // Another CRS: `reproject` applies.
    let warped = map("&crs=EPSG:4326").await;
    assert!(
        map("&crs=EPSG:4326&resampling=bilinear").await == warped,
        "resampling= applied"
    );
    assert!(
        map("&crs=EPSG:4326&reproject=bilinear").await != warped,
        "reproject= ignored"
    );
}

#[tokio::test]
async fn cog_preview_unscale_applies_with_or_without_georeferencing() {
    use cogzilla_tiff::fixture::RawTiffBuilder;

    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    let px = 100i16.to_le_bytes().repeat(64 * 64);
    // `scale == 0` cannot fold into the rescale bounds and unscales per sample.
    for (scale, unscaled) in [(0.1, 15u8), (0.0, 5)] {
        for georef in [false, true] {
            let mut b = RawTiffBuilder::new(64, 64).bps(16).sample_format(2);
            if georef {
                b = b.geo_4326_bbox([10.0, 40.0, 11.0, 41.0]);
            }
            let tif = TempTestFile::write_bytes(
                "unscale-preview",
                "tif",
                &b.gdal_metadata(format!("<GDALMetadata><Item name=\"SCALE\" sample=\"0\" role=\"scale\">{scale}</Item><Item name=\"OFFSET\" sample=\"0\" role=\"offset\">5</Item></GDALMetadata>"))
                    .pixels_bytes(px.clone())
                    .build(),
            );
            let url = tif.url();
            for (unscale, expected) in [(false, 100u8), (true, unscaled)] {
                let case = format!("georef={georef} scale={scale} unscale={unscale}");
                let uri = format!("/cog/preview.png?url={url}&unscale={unscale}&rescale=0,255");
                let (status, _, body) = send_req(&engine, Method::GET, &uri, b"", &[]).await;
                assert_eq!(status, StatusCode::OK, "{case}");
                let (_, _, rgba) = cogzilla_codec::decode_png_rgba(&body).unwrap();
                assert_eq!(rgba[0], expected, "PNG {case}");

                let uri = format!("/cog/preview.npy?url={url}&unscale={unscale}");
                let (status, _, body) = send_req(&engine, Method::GET, &uri, b"", &[]).await;
                assert_eq!(status, StatusCode::OK, "{case}");
                // Band 1 comes first; the mask band follows it.
                let data = 10 + usize::from(u16::from_le_bytes([body[8], body[9]]));
                let header = String::from_utf8_lossy(&body[10..data]);
                let first = if header.contains("<f4") {
                    f64::from(f32::from_le_bytes(body[data..data + 4].try_into().unwrap()))
                } else if header.contains("<f8") {
                    f64::from_le_bytes(body[data..data + 8].try_into().unwrap())
                } else {
                    assert!(header.contains("<i2"), "{header}");
                    f64::from(i16::from_le_bytes([body[data], body[data + 1]]))
                };
                assert_eq!(first, f64::from(expected), "NPY {case}");
            }
        }
    }
}

#[tokio::test]
async fn cog_map_keeps_aspect_ratio_over_4096() {
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    for (w, h, sized, native) in [
        (10000u32, 5000u32, (1024, 512), (4096, 2048)),
        (5000, 1000, (1024, 205), (4096, 820)),
    ] {
        // Sparse tiles keep the fixture to a few hundred bytes.
        let tiles = (w.div_ceil(512) * h.div_ceil(512)) as usize;
        let tif = cogzilla_tiff::fixture::RawTiffBuilder::new(w, h)
            .tiled(512, 512)
            .geo_projected(32610, 500_000.0, 4_200_000.0, 1.0)
            .tiles_bytes(vec![Vec::new(); tiles])
            .build();
        let tif = TempTestFile::write_bytes("map-aspect", "tif", &tif);
        let url = tif.url();
        for (route, query, expected) in [
            ("preview.png", "", sized),
            ("map", "&f=png", sized),
            ("preview.png", "&max_size=0", native),
            ("map", "&f=png&max_size=0", native),
        ] {
            let uri = format!("/cog/{route}?url={url}{query}");
            let (status, _, body) = send_req(&engine, Method::GET, &uri, b"", &[]).await;
            assert_eq!(status, StatusCode::OK, "{uri}: {body:?}");
            let (out_w, out_h, _) = cogzilla_codec::decode_png_rgba(&body).unwrap();
            assert_eq!((out_w, out_h), expected, "{w}x{h} {uri}");
        }
    }
}

/// An `EPSG:4326` COG is read with `resampling=` on `WGS1984Quad` and warped with `reproject=`
/// on `WorldCRS84Quad`, whose CRS is `OGC:CRS84` (#3289).
#[tokio::test]
async fn cog_tiles_apply_reproject_on_world_crs84_quad_3289() {
    let mut wrong = Vec::new();
    let values: Vec<f64> = (0..16).map(|v| f64::from(v * v)).collect();
    let tif = TempTif::create_wgs84([0.0, 0.0, 4.0, 4.0], &values, 4, 4);
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    let url = tif.url();
    for (tms, warps) in [("WorldCRS84Quad", true), ("WGS1984Quad", false)] {
        let get = async |query: &str| {
            let uri = format!("/cog/tiles/{tms}/5/32/15.npy?url={url}&{query}");
            let (status, _, body) = send_req(&engine, Method::GET, &uri, b"", &[]).await;
            assert_eq!(status, StatusCode::OK, "GET {uri}");
            body
        };
        let nearest = get("resampling=nearest&reproject=nearest").await;
        let bilinear = get("resampling=bilinear&reproject=bilinear").await;
        assert_ne!(nearest, bilinear, "{tms}: fixture cannot tell modes apart");
        let want = if warps { &bilinear } else { &nearest };
        for query in [
            "reproject=bilinear&resampling=nearest",
            "resampling=nearest&reproject=bilinear",
        ] {
            if get(query).await != *want {
                wrong.push(format!("{tms}?{query}"));
            }
        }
    }
    assert!(wrong.is_empty(), "wrong pixels for {wrong:#?}");
}
