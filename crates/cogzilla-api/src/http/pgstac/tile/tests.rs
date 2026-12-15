use super::*;
use crate::engine::TileEngine;
use std::sync::Arc;

#[tokio::test]
async fn extensionless_mosaic_tile_selects_format_from_coverage() {
    use cogzilla_pgstac::{MosaicItem, PgStacConfig, SearchRecord};
    use cogzilla_tiff::fixture::GeoTiffBuilder;
    use http_body_util::BodyExt;
    use serde_json::json;

    let pg =
        PgStac::new(PgStacConfig::from_connection_string("postgresql://localhost/test").unwrap())
            .unwrap();
    let search = SearchRecord {
        hash: "auto".into(),
        search: json!({}),
        where_clause: None,
        orderby: None,
        lastused: None,
        usecount: None,
        metadata: json!({}),
    };
    let engine = Arc::new(TileEngine::new(1 << 20));
    let coord = TileCoord::new(2, 1, 1);
    let [w, s, e, n] = tile_bounds_3857(coord).to_array();
    for (bands, east, mime, signature) in [
        (1, e + (e - w), "image/jpeg", &[0xff, 0xd8][..]),
        (3, (w + e) / 2.0, "image/png", &b"\x89PNG"[..]),
    ] {
        let file = std::env::temp_dir().join(format!(
            "cogzilla-auto-tile-{}-{bands}.tif",
            std::process::id()
        ));
        let tif = GeoTiffBuilder::new(64, 64)
            .epsg(3857)
            .bounds([w - (e - w), s - (n - s), east, n + (n - s)])
            .build_typed_f64_fn(SampleType::Uint8, bands, |_, _, _| 100.0);
        std::fs::write(&file, tif).unwrap();
        let items = Arc::new(vec![MosaicItem {
            id: "item".into(),
            collection: None,
            bbox: None,
            self_href: None,
            assets: [("data".into(), json!({"href": file}))].into(),
        }]);
        let raw_query = "assets=data&resampling=bilinear";
        let q = crate::http::query::parse_searches_request(raw_query);
        let ctx = Ctx {
            engine: &engine,
            host: "localhost",
            forwarded_prefix: "",
            path: "/searches/auto/tiles/WebMercatorQuad/2/1/1",
            raw_query,
            query_pairs: &q.pairs,
            if_none_match: None,
            only: Some(&items),
        };
        let req = PgTileReq {
            source: MosaicSource::Registered(&search),
            scale: None,
            ext: "",
        };
        let resp = tile(&ctx, &pg, coord, &req, q.common, &q.pairs).await;
        if bands == 1 {
            for (suffix, side) in [
                ("", 256u32),
                ("&buffer=0.5", 257),
                ("&buffer=1", 258),
                ("&buffer=1.5", 259),
                ("&buffer=255.5", 767),
                ("&buffer=256", 768),
            ] {
                let raw = format!("{raw_query}{suffix}");
                let parsed = crate::http::query::parse_searches_request(&raw);
                assert!(
                    crate::http::pgstac::validation::tile_bounds_error(&parsed.pairs).is_none()
                );
                let ctx = Ctx {
                    raw_query: &raw,
                    query_pairs: &parsed.pairs,
                    ..ctx
                };
                let png = PgTileReq { ext: "png", ..req };
                let response = tile(&ctx, &pg, coord, &png, parsed.common, &parsed.pairs).await;
                assert_eq!(response.status(), StatusCode::OK, "{raw}");
                let bytes = response.into_body().collect().await.unwrap().to_bytes();
                assert!(bytes.starts_with(b"\x89PNG\r\n\x1a\n"));
                assert_eq!(&bytes[16..20], side.to_be_bytes(), "{raw}");
                assert_eq!(&bytes[20..24], side.to_be_bytes(), "{raw}");
            }
        }
        std::fs::remove_file(file).unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(resp.headers()["content-type"], mime);
        assert!(
            resp.into_body()
                .collect()
                .await
                .unwrap()
                .to_bytes()
                .starts_with(signature)
        );
    }
}

#[tokio::test]
async fn neighboring_first_tiles_use_declared_or_inferred_dtype_without_opening_the_tail() {
    use bytes::Bytes;
    use cogzilla_io::test_http::{MockHttpServer, MockResponse};
    use cogzilla_pgstac::{MosaicItem, PgStacConfig, SearchRecord};
    use cogzilla_tiff::fixture::GeoTiffBuilder;
    use http_body_util::{BodyExt, Full};
    use hyper::{Method, Request};
    use serde_json::json;
    use std::sync::Mutex;

    let left = TileCoord::new(2, 1, 1);
    let right = TileCoord { x: 2, ..left };
    let [w, s, _, n] = tile_bounds_3857(left).to_array();
    let [_, _, e, _] = tile_bounds_3857(right).to_array();
    let fixture = GeoTiffBuilder::new(32, 16).epsg(3857).bounds([w, s, e, n]);
    let front =
        fixture
            .clone()
            .nodata(Some(0.0))
            .build_typed_f64_fn(
                SampleType::Float32,
                1,
                |_, x, _| if x < 24 { 7.25 } else { 0.0 },
            );
    let precise = 16_777_217.25;
    let wide = fixture.build_typed_f64_fn(SampleType::Float64, 1, |_, _, _| precise);
    let catalog = |urls: &[String]| {
        json!({
            "mosaicjson": "0.0.3", "minzoom": 2, "maxzoom": 2, "quadkey_zoom": 2,
            "bounds": [-180, -85, 180, 85], "tiles": { "03": urls, "12": urls }
        })
    };
    let requests = Arc::new(Mutex::new(Vec::new()));
    let origin = MockHttpServer::spawn_with_addr({
        let requests = Arc::clone(&requests);
        move |addr| {
            let urls = ["front", "wide", "tail"].map(|id| format!("http://{addr}/{id}.tif"));
            let doc = catalog(&urls).to_string().into_bytes();
            move |req| {
                if req.path.ends_with(".tif") {
                    requests.lock().unwrap().push(req.path.clone());
                }
                match req.path.as_str() {
                    "/catalog.json" => {
                        MockResponse::ok(doc.clone()).header("Content-Type", "application/json")
                    }
                    "/front.tif" => MockResponse::range_bytes(&req, &front),
                    "/wide.tif" => MockResponse::range_bytes(&req, &wide),
                    _ => MockResponse::status(404, ""),
                }
            }
        }
    })
    .await;
    let urls = ["front", "wide", "tail"].map(|id| format!("{}/{id}.tif", origin.url()));
    let items = Arc::new(
        urls.iter()
            .enumerate()
            .map(|(i, href)| MosaicItem {
                id: i.to_string(),
                collection: Some("neighbors".into()),
                bbox: None,
                assets: [("data".into(), json!({ "href": href }))].into(),
                self_href: None,
            })
            .collect::<Vec<_>>(),
    );
    let pg = PgStac::new(
        PgStacConfig::from_connection_string(
            "postgresql://postgres@127.0.0.1:1/postgres?sslmode=disable",
        )
        .unwrap(),
    )
    .unwrap();
    let engine = Arc::new(TileEngine::new(16 * 1024 * 1024));
    let mut search = SearchRecord {
        hash: "neighbors".into(),
        search: json!({}),
        where_clause: None,
        orderby: None,
        lastused: None,
        usecount: None,
        metadata: json!({}),
    };

    for (name, default, requested_dtype) in [
        ("inferred", false, None),
        ("request", false, Some("float64")),
        ("declared", true, None),
        ("override", true, Some("float32")),
    ] {
        let mut registration = json!({ "name": name, "catalog": catalog(&urls) });
        search.metadata = json!({});
        if default {
            registration["output_dtype"] = json!("float64");
            search.metadata = json!({"cogzilla": {"output_dtype": "float64"}});
        }
        let register = Request::builder()
            .method(Method::POST)
            .uri("/mosaic/register")
            .header("content-type", "application/json")
            .body(Full::new(Bytes::from(registration.to_string())))
            .unwrap();
        let response = crate::handle_request(Arc::clone(&engine), register)
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        if default {
            let req = Request::builder()
                .uri(format!("/mosaic/{name}/info"))
                .body(Full::new(Bytes::new()))
                .unwrap();
            let info = crate::handle_request(Arc::clone(&engine), req)
                .await
                .unwrap();
            let body = info.into_body().collect().await.unwrap().to_bytes();
            assert_eq!(
                serde_json::from_slice::<serde_json::Value>(&body).unwrap()["output_dtype"],
                "float64"
            );
        }

        let mut routes = vec![format!("/mosaic/{name}"), "/searches/neighbors".into()];
        if !default {
            routes.push("/mosaicjson".into());
        }
        for base in routes {
            for (ext, resampling) in [("npy", "nearest"), ("npy", "bilinear"), ("tif", "nearest")] {
                // Cold sources on each left tile make an accidental tail scan observable.
                engine.store.clear_open_uris();
                engine.sync_tile_cache_epoch();
                for coord in [left, right] {
                    let is_left = coord.x == left.x;
                    let expect_f64 =
                        requested_dtype.map_or(default || !is_left, |dtype| dtype == "float64");
                    let mut query =
                        format!("return_mask=false&resampling={resampling}&reproject={resampling}");
                    let pgstac = base.starts_with("/searches/");
                    if pgstac {
                        query.push_str("&assets=data");
                    }
                    if base == "/mosaicjson" {
                        query.push_str(&format!("&url={}/catalog.json", origin.url()));
                    }
                    if let Some(dtype) = requested_dtype {
                        query.push_str(&format!("&output_dtype={dtype}"));
                    }
                    let path = format!(
                        "{base}/tiles/WebMercatorQuad/{}/{}/{}.{ext}",
                        coord.z, coord.x, coord.y
                    );
                    requests.lock().unwrap().clear();
                    let response = if pgstac {
                        let pairs = super::super::query_pairs(&query);
                        let ctx = Ctx {
                            engine: &engine,
                            host: "localhost",
                            forwarded_prefix: "",
                            path: &path,
                            raw_query: &query,
                            query_pairs: &pairs,
                            if_none_match: None,
                            only: Some(&items),
                        };
                        let req = PgTileReq {
                            source: MosaicSource::Registered(&search),
                            scale: None,
                            ext,
                        };
                        tile(
                            &ctx,
                            &pg,
                            coord,
                            &req,
                            crate::http::query::parse_query(Some(&query)),
                            &pairs,
                        )
                        .await
                    } else {
                        let req = Request::builder()
                            .uri(format!("{path}?{query}"))
                            .body(Full::new(Bytes::new()))
                            .unwrap();
                        crate::handle_request(Arc::clone(&engine), req)
                            .await
                            .unwrap()
                    };
                    let status = response.status();
                    let bytes = response.into_body().collect().await.unwrap().to_bytes();
                    assert_eq!(
                        status,
                        StatusCode::OK,
                        "{path}: {}",
                        String::from_utf8_lossy(&bytes)
                    );
                    let start = if ext == "npy" {
                        let start =
                            10 + usize::from(u16::from_le_bytes(bytes[8..10].try_into().unwrap()));
                        let header = std::str::from_utf8(&bytes[10..start]).unwrap();
                        assert!(
                            header.contains(if expect_f64 { "'<f8'" } else { "'<f4'" }),
                            "{path}: {header}"
                        );
                        start
                    } else {
                        let tif = cogzilla_tiff::parser::parse_cog(&bytes).unwrap();
                        let ifd = tif.full_res();
                        let expected = if expect_f64 {
                            SampleType::Float64
                        } else {
                            SampleType::Float32
                        };
                        assert_eq!(ifd.sample_type, expected, "{path}");
                        ifd.tile_offsets[0] as usize
                    };
                    let pixel = 200;
                    let sample = if expect_f64 {
                        let pos = start + pixel * 8;
                        f64::from_le_bytes(bytes[pos..pos + 8].try_into().unwrap())
                    } else {
                        let pos = start + pixel * 4;
                        f64::from(f32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()))
                    };
                    let expected = if is_left {
                        7.25
                    } else if expect_f64 {
                        precise
                    } else {
                        f64::from(precise as f32)
                    };
                    if resampling == "nearest" {
                        assert_eq!(sample, expected, "{path}");
                    } else {
                        assert!(
                            (sample - expected).abs() < 1e-7,
                            "{path}: got {sample}, expected {expected}"
                        );
                    }
                    let opened = requests.lock().unwrap();
                    assert!(!opened.is_empty());
                    assert!(
                        opened
                            .iter()
                            .all(|path| path == "/front.tif" || (!is_left && path == "/wide.tif")),
                        "{path}: {opened:?}"
                    );
                    assert_eq!(
                        opened.iter().any(|path| path == "/wide.tif"),
                        !is_left,
                        "{path}: {opened:?}"
                    );
                }
            }
        }
    }
}

#[tokio::test]
async fn first_tile_revalidates_only_the_versions_used_to_render_it() {
    use cogzilla_io::{
        CogStore,
        test_http::{MockHttpServer, MockResponse},
    };
    use cogzilla_pgstac::{MosaicItem, PgStacConfig, SearchRecord};
    use cogzilla_tiff::fixture::GeoTiffBuilder;
    use http_body_util::BodyExt;
    use hyper::header::ETAG;
    use serde_json::json;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU8, Ordering};
    use std::time::Duration;

    let coord = TileCoord::new(2, 1, 1);
    let [w, s, e, n] = tile_bounds_3857(coord).to_array();
    let fixture = GeoTiffBuilder::new(8, 8).epsg(3857).bounds([w, s, e, n]);
    let a =
        fixture
            .clone()
            .nodata(Some(0.0))
            .build_typed_f64_fn(
                SampleType::Uint8,
                1,
                |_, x, _| if x < 4 { 7.0 } else { 0.0 },
            );
    let a_outside = fixture
        .clone()
        .bounds([e + 1000.0, s, e + 2000.0, n])
        .build_typed_f64_fn(SampleType::Uint8, 1, |_, _, _| 7.0);
    let a_full = fixture
        .clone()
        .build_typed_f64_fn(SampleType::Uint8, 1, |_, _, _| 31.0);
    let b1 = fixture
        .clone()
        .build_typed_f64_fn(SampleType::Int32, 1, |_, _, _| 16_777_217.0);
    let b2 = fixture
        .clone()
        .build_typed_f64_fn(SampleType::Int32, 1, |_, _, _| 16_777_219.0);
    let c = fixture.build_typed_f64_fn(SampleType::Uint8, 1, |_, _, _| 42.0);
    let a_version = Arc::new(AtomicU8::new(0));
    let b_version = Arc::new(AtomicU8::new(0));
    let requests = Arc::new(Mutex::new(Vec::new()));
    let server = MockHttpServer::spawn({
        let a_version = Arc::clone(&a_version);
        let b_version = Arc::clone(&b_version);
        let requests = Arc::clone(&requests);
        move |request| {
            requests.lock().unwrap().push(request.path.clone());
            let (etag, data) = match request.path.as_str() {
                "/a.tif" => match a_version.load(Ordering::SeqCst) {
                    0 => (r#""a1""#, &a),
                    1 => (r#""a2""#, &a_outside),
                    _ => (r#""a3""#, &a_full),
                },
                "/b.tif" => match b_version.load(Ordering::SeqCst) {
                    0 => (r#""b1""#, &b1),
                    1 => (r#""b2""#, &b2),
                    _ => return MockResponse::status(404, ""),
                },
                "/c.tif" => (r#""c1""#, &c),
                _ => return MockResponse::status(404, ""),
            };
            let response = if request.header("if-none-match") == Some(etag) {
                MockResponse::status(304, "")
            } else {
                MockResponse::range_bytes(&request, data)
            };
            response.header("ETag", etag)
        }
    })
    .await;
    let items = Arc::new(
        ["a", "b", "c"]
            .into_iter()
            .map(|id| MosaicItem {
                id: id.into(),
                collection: Some("test".into()),
                bbox: None,
                assets: [(
                    "data".into(),
                    json!({ "href": format!("{}/{id}.tif", server.url()) }),
                )]
                .into(),
                self_href: None,
            })
            .collect::<Vec<_>>(),
    );
    let pg = PgStac::new(
        PgStacConfig::from_connection_string(
            "postgresql://postgres@127.0.0.1:1/postgres?sslmode=disable",
        )
        .unwrap(),
    )
    .unwrap();
    let search = SearchRecord {
        hash: "first-cache-test".into(),
        search: json!({}),
        where_clause: None,
        orderby: None,
        lastused: None,
        usecount: None,
        metadata: json!({}),
    };
    let read_wide_pixel = |npy: &[u8], pixel: usize| {
        let start = 10 + usize::from(u16::from_le_bytes(npy[8..10].try_into().unwrap()));
        assert!(
            std::str::from_utf8(&npy[10..start])
                .unwrap()
                .contains("<i4")
        );
        let offset = start + 4 * pixel;
        i32::from_le_bytes(npy[offset..offset + 4].try_into().unwrap())
    };
    for resampling in ["nearest", "bilinear"] {
        a_version.store(0, Ordering::SeqCst);
        b_version.store(0, Ordering::SeqCst);
        requests.lock().unwrap().clear();
        let mut store = CogStore::new(4 * 1024 * 1024);
        store.remote_cache_ttl = Duration::ZERO;
        let engine = Arc::new(TileEngine::with_store_and_tile_cache(
            Arc::new(store),
            4 * 1024 * 1024,
        ));
        let query =
            format!("assets=data&return_mask=false&resampling={resampling}&reproject={resampling}");
        let request =
            async |items: &Arc<Vec<MosaicItem>>, if_none_match: Option<&str>, raw_query: &str| {
                let pairs = super::super::query_pairs(raw_query);
                let ctx = Ctx {
                    engine: &engine,
                    host: "localhost",
                    forwarded_prefix: "",
                    path: "/collections/test/tiles/WebMercatorQuad/2/1/1.npy",
                    raw_query,
                    query_pairs: &pairs,
                    if_none_match,
                    only: Some(items),
                };
                let req = PgTileReq {
                    source: MosaicSource::Ephemeral(&search),
                    scale: None,
                    ext: "npy",
                };
                tile(
                    &ctx,
                    &pg,
                    coord,
                    &req,
                    crate::http::query::parse_query(Some(raw_query)),
                    &pairs,
                )
                .await
            };

        let first = request(&items, None, &query).await;
        assert_eq!(first.status(), StatusCode::OK);
        let etag = first.headers()[ETAG].to_str().unwrap().to_owned();
        let npy = first.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(read_wide_pixel(&npy, 0), 7);
        assert_eq!(read_wide_pixel(&npy, 200), 16_777_217);
        assert_eq!(engine.tile_cache.misses.load(Ordering::Relaxed), 1);
        assert!(!requests.lock().unwrap().iter().any(|path| path == "/c.tif"));

        requests.lock().unwrap().clear();
        assert_eq!(
            request(&items, Some(&etag), &query).await.status(),
            StatusCode::NOT_MODIFIED
        );
        let mut checked = std::mem::take(&mut *requests.lock().unwrap());
        checked.sort();
        assert_eq!(checked, ["/a.tif", "/b.tif"]);
        assert_eq!(engine.tile_cache.hits.load(Ordering::Relaxed), 1);

        // The legacy Highest preflight sees the unknown tail. It must not
        // evict the First entry while Highest renders its own tile.
        let highest = format!("{query}&pixel_selection=highest");
        assert_eq!(
            request(&items, None, &highest).await.status(),
            StatusCode::OK
        );
        assert_eq!(
            request(&items, Some(&etag), &query).await.status(),
            StatusCode::NOT_MODIFIED
        );
        assert_eq!(engine.tile_cache.hits.load(Ordering::Relaxed), 2);

        // Invalidating C now evicts the legacy tile, but keeps First warm.
        let tail_uri = format!("{}/c.tif", server.url());
        let tail = engine.store.open_uri(&tail_uri).await.unwrap();
        engine.store.invalidate_uri(&tail_uri, Some(tail.source_id));
        requests.lock().unwrap().clear();
        assert_eq!(
            request(&items, Some(&etag), &query).await.status(),
            StatusCode::NOT_MODIFIED
        );
        assert!(!requests.lock().unwrap().iter().any(|path| path == "/c.tif"));
        assert_eq!(engine.tile_cache.hits.load(Ordering::Relaxed), 3);

        b_version.store(1, Ordering::SeqCst);
        let changed = request(&items, Some(&etag), &query).await;
        assert_eq!(changed.status(), StatusCode::OK);
        let changed_etag = changed.headers()[ETAG].to_str().unwrap().to_owned();
        assert_ne!(changed_etag, etag);
        assert_eq!(
            read_wide_pixel(
                &changed.into_body().collect().await.unwrap().to_bytes(),
                200
            ),
            16_777_219,
        );

        b_version.store(2, Ordering::SeqCst);
        let unavailable = request(&items, Some(&changed_etag), &query).await;
        assert!(unavailable.status().is_client_error() || unavailable.status().is_server_error());
        assert!(!requests.lock().unwrap().iter().any(|path| path == "/c.tif"));
        b_version.store(1, Ordering::SeqCst);

        // A was consulted but supplies no pixels when its georeferencing
        // moves it outside the tile. Its next revision must still miss.
        a_version.store(1, Ordering::SeqCst);
        let outside = request(&items, None, &query).await;
        assert_eq!(outside.status(), StatusCode::OK);
        let outside_etag = outside.headers()[ETAG].to_str().unwrap().to_owned();
        assert_eq!(
            read_wide_pixel(&outside.into_body().collect().await.unwrap().to_bytes(), 0),
            16_777_219,
        );
        a_version.store(2, Ordering::SeqCst);
        let full = request(&items, Some(&outside_etag), &query).await;
        assert_eq!(full.status(), StatusCode::OK);
        let npy = full.into_body().collect().await.unwrap().to_bytes();
        let start = 10 + usize::from(u16::from_le_bytes(npy[8..10].try_into().unwrap()));
        assert!(
            std::str::from_utf8(&npy[10..start])
                .unwrap()
                .contains("|u1")
        );
        assert!(npy[start..].iter().all(|&value| value == 31));

        let reordered = Arc::new(vec![items[2].clone(), items[0].clone(), items[1].clone()]);
        requests.lock().unwrap().clear();
        let reordered = request(&reordered, None, &query).await;
        assert_eq!(reordered.status(), StatusCode::OK);
        let npy = reordered.into_body().collect().await.unwrap().to_bytes();
        let start = 10 + usize::from(u16::from_le_bytes(npy[8..10].try_into().unwrap()));
        assert!(
            std::str::from_utf8(&npy[10..start])
                .unwrap()
                .contains("|u1")
        );
        assert!(npy[start..].iter().all(|&value| value == 42));
        assert!(requests.lock().unwrap().iter().all(|path| path == "/c.tif"));
    }
}

#[test]
fn checked_tile_side_rejects_out_of_range_and_overflowing_scale() {
    assert_eq!(checked_tile_side(None, 256).unwrap(), 256);
    assert_eq!(checked_tile_side(Some(1), 256).unwrap(), 256);
    assert_eq!(checked_tile_side(Some(8), 256).unwrap(), 2048);

    // Zero, >8, huge @999999999x, and wraparound-to-256 (2^24 + 1) must all return 400.
    for bad in [0u32, 9, 16_777_217, 999_999_999, u32::MAX] {
        let resp = checked_tile_side(Some(bad), 256).unwrap_err();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "scale={bad}");
    }
}

#[test]
fn checked_tile_side_respects_max_tilesize() {
    assert_eq!(checked_tile_side_with_max(Some(1), 256, 512).unwrap(), 256);
    assert_eq!(checked_tile_side_with_max(Some(2), 256, 512).unwrap(), 512);
    // @3x = 768 and @8x = 2048 must be rejected when max_tilesize = 512.
    for scale in [3u32, 4, 8] {
        let resp = checked_tile_side_with_max(Some(scale), 256, 512).unwrap_err();
        assert_eq!(
            resp.status(),
            StatusCode::BAD_REQUEST,
            "scale=@{scale}x with max_ts=512"
        );
    }
    // Default tile_size exceeding max_tilesize or 0 must also be rejected.
    assert_eq!(
        checked_tile_side_with_max(None, 1024, 512)
            .unwrap_err()
            .status(),
        StatusCode::BAD_REQUEST
    );
    assert_eq!(
        checked_tile_side_with_max(None, 0, 512)
            .unwrap_err()
            .status(),
        StatusCode::BAD_REQUEST
    );
}

#[tokio::test]
async fn mosaic_selection_geotiff_pgstac_dispersion() {
    use crate::http::pgstac::part::{PartImageSpec, part_image};
    use crate::http::test_support::TempTestFile;
    use cogzilla_pgstac::{MosaicItem, PgStacConfig, SearchRecord};
    use cogzilla_tiler::pgstac_ops::PartSize;
    use http_body_util::BodyExt;
    use serde_json::json;

    let engine = Arc::new(TileEngine::new(1 << 20));
    let pg =
        PgStac::new(PgStacConfig::from_connection_string("postgresql://localhost/test").unwrap())
            .unwrap();
    let search = SearchRecord {
        hash: "dispersion".into(),
        search: json!({}),
        where_clause: None,
        orderby: None,
        lastused: None,
        usecount: None,
        metadata: json!({}),
    };
    let bbox = [0., 0., 1., 1.];
    let files = [1., 2.].map(|v| {
        TempTestFile::write_geotiff("spread", 4326, bbox, 1, SampleType::Uint8, &[v], 1, 1)
    });
    let items = Arc::new(
        files
            .iter()
            .enumerate()
            .map(|(i, f)| MosaicItem {
                id: i.to_string(),
                collection: None,
                bbox: None,
                self_href: None,
                assets: [("data".into(), json!({"href":f.url()}))].into(),
            })
            .collect(),
    );
    let source = MosaicSource::Registered(&search);
    for method in ["stdev", "iqr"] {
        let raw_query = format!("assets=data&pixel_selection={method}&return_mask=false");
        let q = crate::http::query::parse_searches_request(&raw_query);
        let ctx = Ctx {
            engine: &engine,
            host: "localhost",
            forwarded_prefix: "",
            path: "/searches/dispersion/tiles/WebMercatorQuad/9/256/255.tif",
            raw_query: &raw_query,
            query_pairs: &q.pairs,
            if_none_match: None,
            only: Some(&items),
        };
        let req = PgTileReq {
            source,
            scale: None,
            ext: "tif",
        };
        let spec = PartImageSpec {
            source,
            geometry: &crate::pgstac_http::search_meta::bbox_polygon(bbox),
            searched: None,
            bbox,
            mask: None,
            size: PartSize::Query {
                max_size: None,
                width: Some(1),
                height: Some(1),
            },
            ext: Some("tif"),
        };
        for resp in [
            tile(
                &ctx,
                &pg,
                TileCoord::new(9, 256, 255),
                &req,
                q.common.clone(),
                &q.pairs,
            )
            .await,
            part_image(&ctx, &pg, &spec, q.common, &q.pairs).await,
        ] {
            let status = resp.status();
            let bytes = resp.into_body().collect().await.unwrap().to_bytes();
            assert_eq!(status, StatusCode::OK, "{method} {bytes:?}");
            let tif = cogzilla_tiff::parse_cog(&bytes).unwrap();
            let ifd = tif.full_res();
            assert_eq!(ifd.sample_type, SampleType::Float64, "{method}");
            let start = ifd.tile_offsets[0] as usize;
            assert_eq!(
                f64::from_le_bytes(bytes[start..start + 8].try_into().unwrap()),
                0.5,
                "{method}"
            );
        }
    }
}
