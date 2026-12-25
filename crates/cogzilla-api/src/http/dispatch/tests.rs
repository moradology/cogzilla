use super::*;
use hyper::header::{AUTHORIZATION, HeaderMap, WWW_AUTHENTICATE};

#[test]
fn admin_clear_cache_auth_enforces_token_and_stays_open_when_unset() {
    let engine = TileEngine::new(1024 * 1024);
    let dummy_item = Arc::new(cogzilla_tiler::stac_item_from_json(
        &serde_json::json!({"type": "Feature", "id": "sentinel", "assets": {}}),
        "/tmp/sentinel.json",
    ));

    // 1. Token configured: missing / wrong headers return 401 and leave caches intact.
    engine
        .stac_cache
        .insert("k".into(), Arc::clone(&dummy_item));
    let resp_missing = admin_clear_cache_response(&engine, &HeaderMap::new(), Some("s3cr3t"));
    assert_eq!(resp_missing.status(), StatusCode::UNAUTHORIZED);
    assert_eq!(
        resp_missing.headers().get(WWW_AUTHENTICATE).unwrap(),
        "Bearer"
    );
    assert_eq!(
        resp_missing.headers().get(CACHE_CONTROL).unwrap(),
        "no-store"
    );
    assert_eq!(
        engine.stac_cache.len(),
        1,
        "unauthorized request must not clear caches"
    );

    let mut wrong_hdrs = HeaderMap::new();
    wrong_hdrs.insert(AUTHORIZATION, HeaderValue::from_static("Bearer wrong"));
    let resp_wrong = admin_clear_cache_response(&engine, &wrong_hdrs, Some("s3cr3t"));
    assert_eq!(resp_wrong.status(), StatusCode::UNAUTHORIZED);
    assert_eq!(engine.stac_cache.len(), 1);

    let mut prefix_hdrs = HeaderMap::new();
    prefix_hdrs.insert(AUTHORIZATION, HeaderValue::from_static("Bearer s3cr3"));
    assert_eq!(
        admin_clear_cache_response(&engine, &prefix_hdrs, Some("s3cr3t")).status(),
        StatusCode::UNAUTHORIZED
    );

    // 2. Valid Authorization: Bearer <token> returns 200 and clears caches.
    let mut bearer_hdrs = HeaderMap::new();
    bearer_hdrs.insert(AUTHORIZATION, HeaderValue::from_static("Bearer s3cr3t"));
    let resp_bearer = admin_clear_cache_response(&engine, &bearer_hdrs, Some("s3cr3t"));
    assert_eq!(resp_bearer.status(), StatusCode::OK);
    assert!(engine.stac_cache.is_empty());

    // 3. Valid X-Admin-Token: <token> also returns 200 and clears caches.
    engine
        .stac_cache
        .insert("k".into(), Arc::clone(&dummy_item));
    let mut xtok_hdrs = HeaderMap::new();
    xtok_hdrs.insert("x-admin-token", HeaderValue::from_static("s3cr3t"));
    let resp_xtok = admin_clear_cache_response(&engine, &xtok_hdrs, Some("s3cr3t"));
    assert_eq!(resp_xtok.status(), StatusCode::OK);
    assert!(engine.stac_cache.is_empty());

    // 4. Unset token keeps endpoint open for local dev / differential oracle.
    engine.stac_cache.insert("k".into(), dummy_item);
    let resp_open = admin_clear_cache_response(&engine, &HeaderMap::new(), None);
    assert_eq!(resp_open.status(), StatusCode::OK);
    assert!(engine.stac_cache.is_empty());
}

#[tokio::test]
async fn validate_request_query_preserves_status_and_loc_across_message_rewording() {
    use crate::http::query::{QueryErrorKind, QueryParseError};
    use http_body_util::BodyExt;

    let mut pq = query::parse_query(None);
    pq.errors.push(QueryParseError::invalid_value(
        "width",
        "completely reworded diagnostic without any prefix",
    ));
    let resp = validate_request_query(
        &["cog", "preview.png"],
        &pq,
        query::QueryDialect::StandardCogzilla,
        false,
    )
    .unwrap();
    assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(
        body["detail"][0]["loc"],
        serde_json::json!(["query", "width"])
    );
    assert_eq!(
        body["detail"][0]["msg"],
        serde_json::json!("completely reworded diagnostic without any prefix")
    );

    // Unattributed errors (e.g. minzoom > maxzoom or unknown TMS) keep loc=["query"].
    let mut pq_range = query::parse_query(None);
    pq_range.errors.push(QueryParseError::unattributed(
        QueryErrorKind::InvalidRange,
        "reworded range failure",
    ));
    let resp_range = validate_request_query(
        &["cog", "WebMercatorQuad", "tilejson.json"],
        &pq_range,
        query::QueryDialect::StandardCogzilla,
        false,
    )
    .unwrap();
    assert_eq!(resp_range.status(), StatusCode::UNPROCESSABLE_ENTITY);
    let bytes_range = resp_range.into_body().collect().await.unwrap().to_bytes();
    let body_range: serde_json::Value = serde_json::from_slice(&bytes_range).unwrap();
    assert_eq!(body_range["detail"][0]["loc"], serde_json::json!(["query"]));

    // pgSTAC item point route skips expression parameter errors regardless of message wording.
    let mut pq_expr = query::parse_query(None);
    pq_expr.errors.push(QueryParseError::with_kind(
        "expression",
        QueryErrorKind::UnsupportedParam,
        "reworded without the word in quotes",
    ));
    assert!(
        validate_request_query(
            &["stac", "point", "0,0"],
            &pq_expr,
            query::QueryDialect::StrictTiTilerPgStac,
            true
        )
        .is_none()
    );

    // Non-expression errors on pgSTAC item point route still return 400 Bad Request.
    let mut pq_other = query::parse_query(None);
    pq_other.errors.push(QueryParseError::invalid_value(
        "nodata",
        "contains 'expression' as a red herring",
    ));
    let resp_other = validate_request_query(
        &["stac", "point", "0,0"],
        &pq_other,
        query::QueryDialect::StrictTiTilerPgStac,
        true,
    )
    .unwrap();
    assert_eq!(resp_other.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn registered_tile_geotiff_propagates_nodata_tag() {
    use cogzilla_tiff::geotiff::{GeoTiffGridSpec, write_geotiff_typed_f64};
    use cogzilla_tiler::SampleType;
    use http_body_util::{BodyExt, Full};

    let path = std::env::temp_dir().join(format!(
        "cogzilla_dispatch_registered_nodata_{}.tif",
        std::process::id()
    ));
    let tif = write_geotiff_typed_f64(
        &[10.0, 20.0, 30.0, 40.0],
        1,
        SampleType::Int64,
        GeoTiffGridSpec::uncompressed(2, 2, [-10.0, -10.0, 10.0, 10.0], 4326, false),
    );
    std::fs::write(&path, tif.as_ref()).unwrap();

    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    engine.store.register_local("demo_nodata", &path).unwrap();

    let req = Request::builder()
        .method(Method::GET)
        .uri("/tiles/demo_nodata/0/0/0.tif?nodata=9007199254740993&return_mask=false")
        .body(Full::new(Bytes::new()))
        .unwrap();
    let resp = crate::http::router::handle_request(Arc::clone(&engine), req)
        .await
        .unwrap();
    let _ = std::fs::remove_file(&path);

    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.headers().get(hyper::header::CONTENT_TYPE).unwrap(),
        crate::http::format::GEOTIFF_CONTENT_TYPE
    );
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let idx = cogzilla_tiff::parse_cog(&bytes).expect("parse registered tile geotiff");
    assert_eq!(idx.nodata_i64, Some(9_007_199_254_740_993));
}

#[tokio::test]
async fn registered_and_url_tiles_share_nodata_ortho_and_vector_rendering() {
    use crate::http::test_support::{TempTestFile, send_req};
    use cogzilla_tiler::SampleType;

    let scene = TempTestFile::write_geotiff(
        "registered_parity",
        4326,
        [-180., -85., 180., 85.],
        1,
        SampleType::Uint8,
        &[10., 20., 30., 40.],
        2,
        2,
    );
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    engine.store.register_local("scene", &scene.path).unwrap();

    let mut baseline = Bytes::new();
    for (ext, query, status) in [
        ("png", "rescale=0,50", StatusCode::OK),
        ("png", "rescale=0,50&nodata=nan", StatusCode::OK),
        ("png", "rescale=0,50&nodata=10", StatusCode::OK),
        ("tif", "nodata=10&return_mask=false", StatusCode::OK),
        ("png", "rpc=true", StatusCode::BAD_REQUEST),
        (
            "geojson",
            "algorithm=contours&algorithm_params=%7B",
            StatusCode::UNPROCESSABLE_ENTITY,
        ),
        (
            "geojson",
            "algorithm=contours&increment=10&dst_crs=epsg:4326",
            StatusCode::OK,
        ),
    ] {
        let url = format!(
            "/cog/tiles/0/0/0.{ext}?url={}&{query}",
            scene.path.display()
        );
        let registered = format!("/tiles/scene/0/0/0.{ext}?{query}");
        let (url_status, url_headers, body) =
            Box::pin(send_req(&engine, Method::GET, &url, &[], Bytes::new())).await;
        let (reg_status, reg_headers, registered_body) = Box::pin(send_req(
            &engine,
            Method::GET,
            &registered,
            &[],
            Bytes::new(),
        ))
        .await;
        assert_eq!((url_status, reg_status), (status, status), "{query}");
        assert_eq!(
            url_headers.get("content-type"),
            reg_headers.get("content-type")
        );
        assert_eq!(
            url_headers.contains_key("etag"),
            reg_headers.contains_key("etag"),
            "{query}"
        );
        if url_headers.contains_key("etag") {
            for (uri, headers) in [(&url, url_headers), (&registered, reg_headers)] {
                let etag = headers["etag"].to_str().unwrap();
                let (status, _, _) = Box::pin(send_req(
                    &engine,
                    Method::GET,
                    uri,
                    &[("if-none-match", etag)],
                    Bytes::new(),
                ))
                .await;
                assert_eq!(status, StatusCode::NOT_MODIFIED, "{uri}");
            }
        }
        assert!(body == registered_body, "{query}");
        match query {
            "rescale=0,50" => baseline = body,
            "rescale=0,50&nodata=nan" => {
                assert!(body == baseline, "NaN on a COG without nodata is a no-op")
            }
            "rescale=0,50&nodata=10" => assert!(
                body != baseline,
                "the override must mask the pixels with value 10"
            ),
            "rpc=true" => {
                assert!(String::from_utf8_lossy(&body).contains("no valid RPC coefficients"))
            }
            _ => {}
        }
    }
}

mod ogc_regressions {
    use super::*;
    use crate::http::test_support::{TempTestFile, get};
    use cogzilla_tiler::SampleType;

    fn scene() -> TempTestFile {
        TempTestFile::write_geotiff(
            "ogc",
            4326,
            [0., 0., 10., 10.],
            1,
            SampleType::Uint8,
            &[42.; 16],
            4,
            4,
        )
    }

    #[tokio::test]
    async fn wms_exact_nodata_keeps_adjacent_integer_visible() {
        let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
        let tif = TempTestFile::write_geotiff(
            "wms_exact",
            4326,
            [0., 0., 10., 10.],
            1,
            SampleType::Int64,
            &[9_007_199_254_740_992.; 16],
            4,
            4,
        );
        let base = format!(
            "/cog/wms?url={}&version=1.3.0&layers=cog&styles=&crs=CRS:84&bbox=0,0,10,10&width=4&height=4&format=image/png",
            tif.url()
        );
        let point = format!(
            "{base}&request=GetFeatureInfo&info_format=text/plain&query_layers=cog&i=1&j=1"
        );
        let map = format!("{base}&request=GetMap&transparent=true&resampling=nearest");
        let (status, _, original) = get(&engine, &map).await;
        assert_eq!(status, StatusCode::OK);
        for (nodata, expected) in [
            ("9007199254740993", "9007199254740992"),
            ("9007199254740992", "nan"),
        ] {
            let (status, _, body) = get(&engine, &format!("{point}&nodata={nodata}")).await;
            assert_eq!(status, StatusCode::OK, "{body:?}");
            assert_eq!(body, expected);
            let (status, _, png) = get(&engine, &format!("{map}&nodata={nodata}")).await;
            assert_eq!(status, StatusCode::OK, "{png:?}");
            assert_eq!(png == original, expected != "nan", "{nodata}");
        }
    }

    #[tokio::test]
    async fn wms_protocol_errors_are_xml_regardless_of_case() {
        let engine = Arc::new(TileEngine::new(1024 * 1024));
        for key in ["crs", "CrS", "CRS", "c%72s"] {
            let uri = format!(
                "/cog/wms?request=GetMap&version=1.3.0&layers=cog&styles=&{key}=INVALID&bbox=0,0,10,10&width=4&height=4&format=image/png"
            );
            let (status, headers, body) = get(&engine, &uri).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body:?}");
            assert!(headers["content-type"].to_str().unwrap().contains("xml"));
            assert!(
                String::from_utf8_lossy(&body).contains("code=\"InvalidCRS\""),
                "{body:?}"
            );
        }
    }

    #[tokio::test]
    async fn wmts_crs84_corner_follows_advertised_crs() {
        let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
        let tif = scene();
        for (epsg, corner) in [(true, "90 -180"), (false, "-180 90")] {
            let uri = format!(
                "/cog/WorldCRS84Quad/WMTSCapabilities.xml?url={}&use_epsg={epsg}",
                tif.url()
            );
            let (status, _, body) = get(&engine, &uri).await;
            assert_eq!(status, StatusCode::OK, "{body:?}");
            let xml = std::str::from_utf8(&body).unwrap();
            assert_eq!(
                xml.contains("<ows:SupportedCRS>EPSG:4326</ows:SupportedCRS>"),
                epsg
            );
            assert!(xml.contains(&format!("<TopLeftCorner>{corner}</TopLeftCorner>")));
        }
    }

    #[tokio::test]
    async fn wmts_refuses_buffer_and_matches_rendered_grid() {
        let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
        let tif = scene();
        let base = format!(
            "/cog/WebMercatorQuad/WMTSCapabilities.xml?url={}&minzoom=0&maxzoom=0",
            tif.url()
        );
        for query in ["buffer=0.5", "buffer=1&algorithm=hillshade"] {
            assert!(
                get(&engine, &format!("{base}&{query}"))
                    .await
                    .0
                    .is_client_error()
            );
        }
        for (query, size) in [
            ("tile_size=384&buffer=0", 384),
            ("tilesize=128", 128),
            ("scale=2&size=192", 192),
            ("scale=2", 512),
            ("tile_size=128&tile_scale=2", 512),
        ] {
            let (status, _, body) = get(&engine, &format!("{base}&{query}")).await;
            assert_eq!(status, StatusCode::OK, "{body:?}");
            let xml = std::str::from_utf8(&body).unwrap();
            for tag in ["TileWidth", "TileHeight"] {
                assert!(xml.contains(&format!("<{tag}>{size}</{tag}>")), "{query}");
            }
            let denominator: f64 = xml
                .split_once("<ScaleDenominator>")
                .unwrap()
                .1
                .split('<')
                .next()
                .unwrap()
                .parse()
                .unwrap();
            let matrix = cogzilla_tiler::lookup_tms("WebMercatorQuad")
                .unwrap()
                .matrix(0)
                .unwrap();
            assert!(
                (denominator - matrix.scale_denominator * 256.0 / f64::from(size)).abs() < 1e-6
            );
            let template = xml
                .split_once("template=\"")
                .unwrap()
                .1
                .split('"')
                .next()
                .unwrap();
            let path = template[template.find("/cog/tiles/").unwrap()..]
                .replace("{TileMatrix}/{TileCol}/{TileRow}", "0/0/0")
                .replace("&amp;", "&");
            let (status, _, png) = get(&engine, &path).await;
            assert_eq!(status, StatusCode::OK, "{path}: {png:?}");
            assert_eq!(u32::from_be_bytes(png[16..20].try_into().unwrap()), size);
            assert_eq!(u32::from_be_bytes(png[20..24].try_into().unwrap()), size);
        }
    }

    #[tokio::test]
    async fn tilejson_requires_existing_zoom_matrices() {
        let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
        let tif = scene();
        for (path, range) in [
            ("WebMercatorQuad/", "minzoom=25&maxzoom=25"),
            ("", "maxzoom=25"),
            ("", "minzoom=25"),
        ] {
            let uri = format!("/cog/{path}tilejson.json?url={}&{range}", tif.url());
            assert!(get(&engine, &uri).await.0.is_client_error());
        }
        let uri = format!("/cog/tilejson.json?url={}&minzoom=24&maxzoom=24", tif.url());
        assert_eq!(get(&engine, &uri).await.0, StatusCode::OK);
    }

    #[tokio::test]
    async fn partial_coverage_applies_render_options_only_to_bbox() {
        let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
        let tif = scene();
        let uri = format!(
            "/cog/coverage?url={}&subset=Lon(1:8)&subset-crs=EPSG:4326&width=12&height=7&dst_crs=EPSG:3857&rescale=0,50&f=png",
            tif.url()
        );
        let (status, headers, png) = get(&engine, &uri).await;
        assert_eq!(status, StatusCode::OK, "{png:?}");
        assert!(headers["content-crs"].to_str().unwrap().contains("3857"));
        assert_eq!(&png[16..24], &[0, 0, 0, 12, 0, 0, 0, 7]);
    }

    #[tokio::test]
    async fn native_coverage_3179() {
        let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
        let tif = TempTestFile::write_geotiff(
            "utm",
            32633,
            [400000., 4999280., 400960., 5000000.],
            3,
            SampleType::Uint16,
            &[42.; 32 * 24 * 3],
            32,
            24,
        );
        let (status, _, body) = get(&engine, &format!("/cog/coverage?url={}", tif.url())).await;
        assert_eq!(status, StatusCode::OK, "{body:?}");
        let idx = cogzilla_tiff::parse_cog(&body).unwrap();
        assert_eq!(idx.epsg(), Some(32633));
        assert_eq!((idx.full_res().width, idx.full_res().height), (32, 24));
        assert_eq!(
            idx.full_res().pixel_to_crs.forward(0., 0.),
            (400000., 5000000.)
        );
        assert_eq!(
            idx.full_res().pixel_to_crs.forward(32., 24.),
            (400960., 4999280.)
        );
        let (_, _, body) = get(
            &engine,
            &format!("/cog/coverage/domainset?url={}", tif.url()),
        )
        .await;
        let domain: serde_json::Value = serde_json::from_slice(&body).unwrap();
        let grid = &domain["generalGrid"];
        assert!(grid["srsName"].as_str().unwrap().contains("32633"));
        assert_eq!(grid["gridLimits"]["axis"][0]["upperBound"], 31.);
        assert_eq!(grid["gridLimits"]["axis"][1]["upperBound"], 23.);
    }

    #[tokio::test]
    async fn full_zarr_coverage_falls_back_to_wgs84_for_cf_albers() {
        use serde_json::json;
        let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
        let dir = tempfile::tempdir().unwrap();
        cogzilla_zarr::fixture::ZarrFixtureBuilder::v3()
            .consolidated(true)
            .array_meta(
                "gm",
                &[],
                &[],
                "int32",
                &[],
                json!(0),
                json!({
                    "grid_mapping_name": "albers_conical_equal_area",
                    "standard_parallel": [29.5, 45.5],
                    "latitude_of_projection_origin": 23.,
                    "longitude_of_central_meridian": -96.
                }),
            )
            .coord_f64("x", &[-500., 500.], json!({"units":"m"}))
            .coord_f64("y", &[500., -500.], json!({"units":"m"}))
            .array_meta(
                "band",
                &[2, 2],
                &[2, 2],
                "uint8",
                &["y", "x"],
                json!(0),
                json!({"grid_mapping":"gm"}),
            )
            .chunk("band", &[0, 0], vec![42; 4])
            .write_to_dir(dir.path());
        let query = format!("url={}&variable=band", dir.path().display());
        let (_, _, info) = get(&engine, &format!("/zarr/info?{query}")).await;
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&info).unwrap()["crs"],
            "CF:albers_conical_equal_area"
        );
        let (status, _, body) = get(&engine, &format!("/zarr/coverage?{query}")).await;
        assert_eq!(status, StatusCode::OK, "{body:?}");
        let idx = cogzilla_tiff::parse_cog(&body).unwrap();
        assert_eq!(idx.epsg(), Some(4326));
    }

    #[tokio::test]
    async fn zarr_coverage_native_windows_3220() {
        use serde_json::json;
        let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
        let dir = tempfile::tempdir().unwrap();
        cogzilla_zarr::fixture::ZarrFixtureBuilder::v3()
            .consolidated(true)
            .group_attrs(json!({"crs":"EPSG:32633"}))
            .coord_f64(
                "x",
                &std::array::from_fn::<_, 13, _>(|i| 400015. + 30. * i as f64),
                json!({}),
            )
            .coord_f64(
                "y",
                &std::array::from_fn::<_, 9, _>(|i| 4999985. - 30. * i as f64),
                json!({}),
            )
            .array_meta(
                "band",
                &[9, 13],
                &[9, 13],
                "uint8",
                &["y", "x"],
                json!(0),
                json!({}),
            )
            .chunk("band", &[0, 0], vec![42; 117])
            .write_to_dir(dir.path());
        for (params, h, w) in [
            ("subset=E(400060:400240)", 9, 6),
            ("subset=N(4999820:4999940)", 4, 13),
            ("subset=E(400060:400240)&subset=N(4999820:4999940)", 4, 6),
            (
                "bbox=400060,4999820,400240,4999940&bbox-crs=EPSG:32633",
                4,
                6,
            ),
            ("subset=E(400060:400240)&width=5&height=3", 3, 5),
        ] {
            let uri = format!(
                "/zarr/coverage?url={}&variable=band&f=npy&{params}",
                dir.path().display()
            );
            let (status, _, body) = get(&engine, &uri).await;
            assert_eq!(status, StatusCode::OK, "{body:?}");
            let header = String::from_utf8_lossy(&body[..128]);
            assert!(
                header.contains(&format!("(2, {h}, {w})")),
                "{params} {header}"
            );
        }
    }

    /// `(height, width, pixels holding 42)` of a one-band `.npy` coverage (data + mask).
    async fn coverage_shape(engine: &Arc<TileEngine>, uri: &str) -> (usize, usize, usize) {
        let (status, _, body) = get(engine, uri).await;
        assert_eq!(status, StatusCode::OK, "{uri}: {body:?}");
        let data = 10 + usize::from(u16::from_le_bytes([body[8], body[9]]));
        let header = std::str::from_utf8(&body[10..data]).unwrap();
        let shape = header.split_once("(2, ").unwrap().1;
        let (h, shape) = shape.split_once(", ").unwrap();
        let (h, w): (usize, usize) = (
            h.parse().unwrap(),
            shape.split_once(')').unwrap().0.parse().unwrap(),
        );
        // Zarr answers in the source uint8; the COG route answers float32.
        let item = if header.contains("'<f4'") { 4 } else { 1 };
        assert_eq!(body.len() - data, 2 * item * h * w, "{header}");
        let valid = body[data..data + item * h * w]
            .chunks_exact(item)
            .filter(|v| match **v {
                [byte] => byte == 42,
                _ => f32::from_le_bytes([v[0], v[1], v[2], v[3]]) == 42.,
            })
            .count();
        (h, w, valid)
    }

    #[tokio::test]
    async fn zarr_coverage_beyond_store_extent_3312() {
        use serde_json::json;
        let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
        let dir = tempfile::tempdir().unwrap();
        cogzilla_zarr::fixture::ZarrFixtureBuilder::v3()
            .consolidated(true)
            .group_attrs(json!({"crs":"EPSG:4326"}))
            .coord_f64(
                "x",
                &std::array::from_fn::<_, 80, _>(|i| 15. + 0.00253 * (i as f64 + 0.5)),
                json!({}),
            )
            .coord_f64(
                "y",
                &std::array::from_fn::<_, 64, _>(|i| 45.20288 - 0.00317 * (i as f64 + 0.5)),
                json!({}),
            )
            .array_meta(
                "band",
                &[64, 80],
                &[64, 80],
                "uint8",
                &["y", "x"],
                json!(0),
                json!({}),
            )
            .chunk("band", &[0, 0], vec![42; 80 * 64])
            .write_to_dir(dir.path());
        let tif = TempTestFile::write_geotiff(
            "grid3312",
            4326,
            [15., 45., 15.2024, 45.20288],
            1,
            SampleType::Uint8,
            &[42.; 80 * 64],
            80,
            64,
        );
        let zarr = format!(
            "/zarr/coverage?url={}&variable=band&f=npy",
            dir.path().display()
        );
        let cog = format!("/cog/coverage?url={}&f=npy", tif.url());
        let mut failures = Vec::new();
        for params in [
            // Inside, past the east edge, and strictly containing the store.
            "subset=Lon(15.05:15.15)&subset=Lat(45.05:45.15)",
            "subset=Lon(15.1:15.4)",
            "subset=Lon(14:16)&subset=Lat(44:46)",
        ] {
            let (h, w, valid) = coverage_shape(&engine, &format!("{zarr}&{params}")).await;
            let (cog_h, cog_w, cog_valid) =
                coverage_shape(&engine, &format!("{cog}&{params}")).await;
            // The two routes may round a fractional window one pixel apart.
            if w.abs_diff(cog_w) > 1
                || h.abs_diff(cog_h) > 1
                || valid.abs_diff(cog_valid) * 20 > cog_valid
            {
                failures.push(params);
            }
        }
        assert!(failures.is_empty(), "{failures:?}");
        // Past one edge only the width outgrows the store; around it, both sides do.
        let (h, w, _) = coverage_shape(&engine, &format!("{zarr}&subset=Lon(15.1:15.4)")).await;
        assert!(w > 80 && h == 64, "{w}x{h}");
        let around = "subset=Lon(14:16)&subset=Lat(44:46)";
        let (h, w, valid) = coverage_shape(&engine, &format!("{zarr}&{around}")).await;
        assert!(w > 80 && h > 64, "{w}x{h}");
        // The store's footprint, give or take one boundary row and column.
        assert!((80 * 64..=81 * 65).contains(&valid), "{valid}");
        // 11858 native columns: the long side stops at 4096 and the short side follows.
        let (h, w, _) = coverage_shape(&engine, &format!("{zarr}&subset=Lon(0:30)")).await;
        assert_eq!((w, h), (4096, 23));
        // An antimeridian bbox is 2° wide, not 358°: 200 columns of this 0.01° store.
        let east = tempfile::tempdir().unwrap();
        cogzilla_zarr::fixture::ZarrFixtureBuilder::v3()
            .consolidated(true)
            .group_attrs(json!({"crs":"EPSG:4326"}))
            .coord_f64(
                "x",
                &std::array::from_fn::<_, 80, _>(|i| 179. + 0.01 * (i as f64 + 0.5)),
                json!({}),
            )
            .coord_f64(
                "y",
                &std::array::from_fn::<_, 8, _>(|i| 45.08 - 0.01 * (i as f64 + 0.5)),
                json!({}),
            )
            .array_meta(
                "band",
                &[8, 80],
                &[8, 80],
                "uint8",
                &["y", "x"],
                json!(0),
                json!({}),
            )
            .chunk("band", &[0, 0], vec![42; 640])
            .write_to_dir(east.path());
        let uri = format!(
            "/zarr/coverage?url={}&variable=band&f=npy&bbox=179,45,-179,45.08",
            east.path().display()
        );
        let (h, w, _) = coverage_shape(&engine, &uri).await;
        assert_eq!((w, h), (200, 8));
        // Requested sizes are still passed through to /zarr/bbox. The window is square in
        // degrees but the store's pixels are not, so `max_size` keeps the native aspect.
        for (size, expected) in [
            ("width=50&height=20", (50, 20)),
            ("max_size=100", (100, 80)),
        ] {
            for route in [&zarr, &cog] {
                let (h, w, _) = coverage_shape(&engine, &format!("{route}&{around}&{size}")).await;
                assert_eq!((w, h), expected, "{route} {size}");
            }
        }
    }

    #[tokio::test]
    async fn native_zarr_grid_and_point_3179() {
        use serde_json::json;
        let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
        let dir = tempfile::tempdir().unwrap();
        let n = 2758533039058025084_u64;
        cogzilla_zarr::fixture::ZarrFixtureBuilder::v3()
            .consolidated(true)
            .group_attrs(json!({"crs":"EPSG:32633"}))
            .coord_f64("x", &[400015., 400045., 400075.], json!({}))
            .coord_f64("y", &[4999985., 4999955.], json!({}))
            .array_meta(
                "band",
                &[2, 3],
                &[2, 3],
                "uint64",
                &["y", "x"],
                json!(0),
                json!({}),
            )
            .chunk("band", &[0, 0], n.to_le_bytes().repeat(6))
            .write_to_dir(dir.path());
        let query = format!("url={}&variable=band", dir.path().display());
        let (status, _, body) = get(&engine, &format!("/zarr/coverage?{query}")).await;
        assert_eq!(status, StatusCode::OK, "{body:?}");
        let idx = cogzilla_tiff::parse_cog(&body).unwrap();
        assert_eq!(idx.epsg(), Some(32633));
        assert_eq!((idx.full_res().width, idx.full_res().height), (3, 2));
        let (status, _, body) = get(
            &engine,
            &format!("/zarr/point/400045,4999985?{query}&coord_crs=EPSG:32633"),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body:?}");
        let doc: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(doc["values"][0].as_u64(), Some(n), "{doc}");
    }

    #[tokio::test]
    async fn exact_points_3179() {
        let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
        for (format, n) in [
            (2, 9007199254740993_u64),
            (1, 2758533039058025084),
            (1, 3535444036189710857),
            (2, 3535444036189710857),
        ] {
            let tif = TempTestFile::write_bytes(
                "wide",
                "tif",
                &cogzilla_tiff::fixture::GeoTiffBuilder::new(2, 1).build_raw_ifd(
                    1,
                    64,
                    format,
                    &n.to_le_bytes().repeat(2),
                ),
            );
            let item = TempTestFile::write_json(
                "wide_item",
                &serde_json::json!({
                    "type":"Feature","stac_version":"1.0.0","id":"wide","geometry":null,
                    "bbox":[0,0,2,1],"properties":{"datetime":"2024-01-01T00:00:00Z"},"links":[],
                    "assets":{"red":{"href":tif.url(),"type":"image/tiff","roles":["data"]}}
                }),
            );
            let mosaic = TempTestFile::write_json(
                "wide_mosaic",
                &serde_json::json!({
                    "mosaicjson":"0.0.3","version":"1.0.0","minzoom":0,"maxzoom":4,
                    "quadkey_zoom":0,"bounds":[0,0,2,1],"tiles":{"":[tif.url()]}
                }),
            );
            let point = format!("/cog/point/0.5,0.5?url={}", tif.url());
            let wms = format!(
                "/cog/wms?url={}&version=1.3.0&layers=cog&styles=&crs=CRS:84&bbox=0,0,2,1&width=2&height=1&format=image/png&request=GetFeatureInfo&query_layers=cog&i=0&j=0&info_format=",
                tif.url()
            );
            for (uri, path) in [
                (point.clone(), "/values/0"),
                (
                    format!("/stac/point/0.5,0.5?url={}&assets=red", item.url()),
                    "/values/0",
                ),
                (
                    format!("/mosaicjson/point/0.5,0.5?url={}", mosaic.url()),
                    "/assets/0/values/0",
                ),
                (
                    format!("{wms}application/json"),
                    "/features/0/properties/values/0",
                ),
            ] {
                let (status, _, body) = get(&engine, &uri).await;
                assert_eq!(status, StatusCode::OK, "{body:?}");
                let doc: serde_json::Value = serde_json::from_slice(&body).unwrap();
                assert_eq!(doc.pointer(path).unwrap().as_u64(), Some(n), "{doc}");
            }
            let (_, _, text) = get(&engine, &format!("{wms}text/plain")).await;
            assert_eq!(text, n.to_string());
            for option in ["unscale=true", "expression=b1*2"] {
                let (_, _, body) = get(&engine, &format!("{point}&{option}")).await;
                let doc: serde_json::Value = serde_json::from_slice(&body).unwrap();
                assert!(doc["values"][0].is_f64(), "{doc}");
            }
        }
    }
}
