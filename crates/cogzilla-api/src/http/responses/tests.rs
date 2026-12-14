use super::*;

#[test]
fn uncached_npy_response_receives_etag_and_304() {
    let engine = TileEngine::new(1024 * 1024);
    let payload = Bytes::from_static(b"\x93NUMPY\x01\x00test");
    let resp = to_http_response(&engine, Ok((payload.clone(), "application/x-npy")), None);
    assert_eq!(resp.status(), StatusCode::OK);
    let etag = resp
        .headers()
        .get(ETAG)
        .expect("uncached NPY response must include an ETag")
        .to_str()
        .unwrap()
        .to_string();
    assert!(etag.starts_with("W/\"cgz-"));
    assert!(resp.headers().contains_key(CACHE_CONTROL));

    let resp_304 = to_http_response(&engine, Ok((payload, "application/x-npy")), Some(&etag));
    assert_eq!(resp_304.status(), StatusCode::NOT_MODIFIED);
    assert_eq!(resp_304.headers().get(ETAG).unwrap(), etag.as_str());
}

#[tokio::test]
async fn uncached_mvt_response_receives_etag_and_304() {
    use http_body_util::BodyExt;

    let engine = TileEngine::new(1024 * 1024);
    let payload = Bytes::from_static(b"\x1a\x04test");
    let ct = "application/vnd.mapbox-vector-tile";

    let resp = to_http_response(&engine, Ok((payload.clone(), ct)), None);
    assert_eq!(resp.status(), StatusCode::OK);
    let etag = resp
        .headers()
        .get(ETAG)
        .expect("MVT response must include an ETag")
        .to_str()
        .unwrap()
        .to_string();
    assert!(etag.starts_with("W/\"cgz-"));
    assert!(resp.headers().contains_key(CACHE_CONTROL));

    let resp_304 = to_http_response(&engine, Ok((payload.clone(), ct)), Some(&etag));
    assert_eq!(resp_304.status(), StatusCode::NOT_MODIFIED);
    assert_eq!(resp_304.headers().get(ETAG).unwrap(), etag.as_str());
    assert!(
        resp_304
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .is_empty()
    );

    let resp_star = to_http_response(&engine, Ok((payload, ct)), Some("*"));
    assert_eq!(resp_star.status(), StatusCode::NOT_MODIFIED);
    assert_eq!(resp_star.headers().get(ETAG).unwrap(), etag.as_str());
    assert!(
        resp_star
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .is_empty()
    );
}

#[tokio::test]
async fn if_none_match_wildcard_returns_304_without_etag() {
    use http_body_util::BodyExt;

    let engine = TileEngine::new(1024 * 1024);
    let payload = Bytes::from_static(br#"{"type":"FeatureCollection","features":[]}"#);

    let resp_star = to_http_response(
        &engine,
        Ok((payload.clone(), "application/geo+json")),
        Some(" * "),
    );
    assert_eq!(resp_star.status(), StatusCode::NOT_MODIFIED);
    assert!(
        resp_star
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .is_empty()
    );

    let resp_miss = to_http_response(
        &engine,
        Ok((payload.clone(), "application/geo+json")),
        Some("\"other\""),
    );
    assert_eq!(resp_miss.status(), StatusCode::OK);
    assert_eq!(
        resp_miss.into_body().collect().await.unwrap().to_bytes(),
        payload
    );
}

#[tokio::test]
async fn cached_tile_with_failed_assets_sets_no_store_and_omits_etag() {
    use crate::tile_cache::{TileHeaders, attach_cached_headers};

    let engine = TileEngine::new(1024 * 1024);

    // Partial tile with failed assets must emit `Cache-Control: no-store` and no `ETag`.
    let mut partial_headers = TileHeaders::new();
    partial_headers.push_assets(&["ok.tif".to_string()]);
    partial_headers.push_failed_assets(&["bad.tif".to_string()]);
    let partial_tile = engine
        .tile_cache
        .get_or_render("mosaic/partial".into(), || async move {
            Ok((
                Bytes::from_static(b"PARTIAL_PNG"),
                "image/png",
                partial_headers,
            ))
        })
        .await
        .unwrap();
    let extra = std::sync::Arc::clone(&partial_tile.extra_headers);
    let partial_failed = partial_tile.has_failed_assets();
    let mut resp = to_http_response_cached(&engine, Ok(partial_tile.clone()), None);
    attach_cached_headers(&mut resp, &extra, partial_failed);

    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(resp.headers().get(CACHE_CONTROL).unwrap(), "no-store");
    assert!(resp.headers().get(ETAG).is_none());
    assert!(resp.headers().contains_key("x-failed-assets"));
    assert!(resp.headers().contains_key("x-assets"));

    // Even with `If-None-Match: *`, a partial tile must not return 304.
    let resp_inm = to_http_response_cached(&engine, Ok(partial_tile), Some("*"));
    assert_eq!(resp_inm.status(), StatusCode::OK);
    assert_eq!(resp_inm.headers().get(CACHE_CONTROL).unwrap(), "no-store");
    assert!(resp_inm.headers().get(ETAG).is_none());

    // Normal tile without failed assets still gets `ETag`, default `Cache-Control`, and 304.
    let mut ok_headers = TileHeaders::new();
    ok_headers.push_assets(&["ok.tif".to_string()]);
    let normal_tile = engine
        .tile_cache
        .get_or_render("mosaic/complete".into(), || async move {
            Ok((Bytes::from_static(b"COMPLETE_PNG"), "image/png", ok_headers))
        })
        .await
        .unwrap();
    let ok_extra = std::sync::Arc::clone(&normal_tile.extra_headers);
    let ok_failed = normal_tile.has_failed_assets();
    let mut normal_resp = to_http_response_cached(&engine, Ok(normal_tile.clone()), None);
    attach_cached_headers(&mut normal_resp, &ok_extra, ok_failed);

    assert_eq!(normal_resp.status(), StatusCode::OK);
    assert_eq!(
        normal_resp.headers().get(CACHE_CONTROL).unwrap(),
        cache_control_header()
    );
    let etag = normal_resp
        .headers()
        .get(ETAG)
        .expect("normal tile must include an ETag")
        .to_str()
        .unwrap()
        .to_string();
    assert!(!normal_resp.headers().contains_key("x-failed-assets"));
    assert!(normal_resp.headers().contains_key("x-assets"));

    let resp_304 = to_http_response_cached(&engine, Ok(normal_tile), Some(&etag));
    assert_eq!(resp_304.status(), StatusCode::NOT_MODIFIED);
    assert_eq!(
        resp_304.headers().get(CACHE_CONTROL).unwrap(),
        cache_control_header()
    );
    assert_eq!(resp_304.headers().get(ETAG).unwrap(), etag.as_str());
}

#[test]
fn work_error_maps_to_413_and_503_with_retry_after_1755() {
    use cogzilla_rt::WorkError;
    let cancelled = error_to_full_http_response(&TilerError::Work(WorkError::Cancelled));
    assert_eq!(cancelled.status().as_u16(), 499);
    assert!(!cancelled.headers().contains_key(hyper::header::RETRY_AFTER));

    let too_large = error_to_full_http_response(&TilerError::Work(WorkError::TooLarge {
        needed: 512,
        limit: 256,
    }));
    assert_eq!(too_large.status(), StatusCode::PAYLOAD_TOO_LARGE);

    let busy = error_to_full_http_response(&TilerError::Work(WorkError::Busy {
        needed: 128,
        available: 64,
        limit: 256,
    }));
    assert_eq!(busy.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(busy.headers().get(hyper::header::RETRY_AFTER).unwrap(), "1");
}

#[test]
fn tagged_binary_response_304_sets_vary_accept_encoding_for_compressible_types_only() {
    let etag = HeaderValue::from_static("\"abc123\"");
    let cc = HeaderValue::from_static("public, max-age=60");

    let resp_bin = tagged_binary_response(
        Bytes::from_static(b"raw-bytes"),
        "application/octet-stream",
        etag.clone(),
        cc.clone(),
        Some("\"abc123\""),
    );
    assert_eq!(resp_bin.status(), StatusCode::NOT_MODIFIED);
    assert_eq!(
        resp_bin
            .headers()
            .get(hyper::header::VARY)
            .and_then(|v| v.to_str().ok()),
        Some("Accept-Encoding")
    );

    let resp_png = tagged_binary_response(
        Bytes::from_static(b"png-bytes"),
        "image/png",
        etag,
        cc,
        Some("\"abc123\""),
    );
    assert_eq!(resp_png.status(), StatusCode::NOT_MODIFIED);
    assert!(resp_png.headers().get(hyper::header::VARY).is_none());

    // Wildcard If-None-Match: * without ETag also emits Vary: Accept-Encoding only for compressible types.
    let resp_wild_json = binary_or_plain_response(
        Bytes::from_static(b"{}"),
        "application/json",
        None,
        Some("*"),
    );
    assert_eq!(resp_wild_json.status(), StatusCode::NOT_MODIFIED);
    assert_eq!(
        resp_wild_json
            .headers()
            .get(hyper::header::VARY)
            .and_then(|v| v.to_str().ok()),
        Some("Accept-Encoding")
    );

    let resp_wild_png = binary_or_plain_response(
        Bytes::from_static(b"png-bytes"),
        "image/png",
        None,
        Some("*"),
    );
    assert_eq!(resp_wild_png.status(), StatusCode::NOT_MODIFIED);
    assert!(resp_wild_png.headers().get(hyper::header::VARY).is_none());
}

#[tokio::test]
async fn cached_tile_and_binary_responses_unify_etag_304_geo_and_partial_headers() {
    use crate::tile_cache::{CachedTile, TileHeaders};
    use http_body_util::BodyExt;
    use std::sync::Arc;

    let engine = TileEngine::new(1024 * 1024);
    let mut hdrs = TileHeaders::new();
    hdrs.push_assets(&["https://example.com/a.tif".to_string()]);
    let tile = CachedTile {
        bytes: Bytes::from_static(b"png-tile"),
        content_type: "image/png",
        etag: Some(HeaderValue::from_static("\"tile-etag\"")),
        has_failed_assets: hdrs.has_failed_assets,
        extra_headers: Arc::from(hdrs.headers),
    };

    // 200 OK gets python_float content-bbox, content-crs, X-Assets, and ETag.
    let mut ok = to_http_response_cached(&engine, Ok(tile.clone()), None);
    attach_geo_headers_formatted(&mut ok, [0.0, 10.0, 20.0, 30.0], Some(4326), false, true);
    assert_eq!(ok.status(), StatusCode::OK);
    assert_eq!(
        ok.headers().get("content-bbox").unwrap(),
        "0.0,10.0,20.0,30.0"
    );
    assert_eq!(
        ok.headers().get("content-crs").unwrap(),
        "<http://www.opengis.net/def/crs/EPSG/0/4326>"
    );
    assert_eq!(
        ok.headers().get("x-assets").unwrap(),
        "https://example.com/a.tif"
    );
    assert_eq!(ok.headers().get(ETAG).unwrap(), "\"tile-etag\"");

    // Matching weak/list If-None-Match -> 304 without content-bbox/content-crs.
    let mut r304 = to_http_response_cached(&engine, Ok(tile), Some("W/\"tile-etag\", \"other\""));
    attach_geo_headers_formatted(&mut r304, [0.0, 10.0, 20.0, 30.0], Some(4326), false, true);
    assert_eq!(r304.status(), StatusCode::NOT_MODIFIED);
    assert!(r304.headers().get("content-bbox").is_none());

    // Partial tile with failed assets bypasses 304, strips ETag, and sets Cache-Control: no-store.
    let mut partial_hdrs = TileHeaders::new();
    partial_hdrs.push_failed_assets(&["https://example.com/bad.tif".to_string()]);
    let partial = to_http_response_cached(
        &engine,
        Ok(CachedTile {
            bytes: Bytes::from_static(b"partial"),
            content_type: "image/png",
            etag: Some(HeaderValue::from_static("\"p\"")),
            has_failed_assets: partial_hdrs.has_failed_assets,
            extra_headers: Arc::from(partial_hdrs.headers),
        }),
        Some("\"p\""),
    );
    assert_eq!(partial.status(), StatusCode::OK);
    assert_eq!(partial.headers().get(CACHE_CONTROL).unwrap(), "no-store");
    assert!(partial.headers().get(ETAG).is_none());
    assert_eq!(
        partial.headers().get("x-failed-assets").unwrap(),
        "https://example.com/bad.tif"
    );

    // cached_binary_response respects custom cache-control, distinct keys, stored validator, and 304.
    let cc = HeaderValue::from_static("public, max-age=120");
    let bin_v1 = cached_binary_response(
        Bytes::from_static(b"zarr"),
        "image/png",
        None,
        Some("v1"),
        cc.clone(),
        None,
    );
    let bin_v2 = cached_binary_response(
        Bytes::from_static(b"zarr"),
        "image/png",
        None,
        Some("v2"),
        cc.clone(),
        None,
    );
    assert_eq!(bin_v1.status(), StatusCode::OK);
    assert_eq!(bin_v1.headers().get(CACHE_CONTROL).unwrap(), &cc);
    let etag_v1 = bin_v1
        .headers()
        .get(ETAG)
        .unwrap()
        .to_str()
        .unwrap()
        .to_owned();
    let etag_v2 = bin_v2
        .headers()
        .get(ETAG)
        .unwrap()
        .to_str()
        .unwrap()
        .to_owned();
    assert_ne!(etag_v1, etag_v2);
    let bin_miss = cached_binary_response(
        Bytes::from_static(b"zarr"),
        "image/png",
        None,
        Some("v1"),
        cc.clone(),
        Some(&etag_v2),
    );
    assert_eq!(bin_miss.status(), StatusCode::OK);
    let bin_304 = cached_binary_response(
        Bytes::from_static(b"zarr"),
        "image/png",
        None,
        Some("v1"),
        cc.clone(),
        Some(&etag_v1),
    );
    assert_eq!(bin_304.status(), StatusCode::NOT_MODIFIED);
    assert!(
        bin_304
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .is_empty()
    );
    let stored = HeaderValue::from_static("\"stored-etag\"");
    let bin_stored = cached_binary_response(
        Bytes::from_static(b"zarr"),
        "image/png",
        Some(stored),
        Some("v1"),
        cc,
        Some("\"stored-etag\""),
    );
    assert_eq!(bin_stored.status(), StatusCode::NOT_MODIFIED);
    assert_eq!(bin_stored.headers().get(ETAG).unwrap(), "\"stored-etag\"");

    // WorldCRS84Quad emits OGC:CRS84 for plain STAC and EPSG:4326 for pgSTAC python-float tiles.
    let pq_empty = crate::http::query::parse_query(None);
    let mk_tile = |etag| CachedTile {
        bytes: Bytes::from_static(b"p"),
        content_type: "image/png",
        etag: Some(HeaderValue::from_static(etag)),
        has_failed_assets: false,
        extra_headers: Arc::from([]),
    };
    let mut stac_crs84 = to_http_response_cached(&engine, Ok(mk_tile("\"e1\"")), None);
    attach_tile_geo_headers_opts(
        &mut stac_crs84,
        "WorldCRS84Quad",
        0,
        0,
        0,
        None,
        TileGeoOpts::from_pq(&pq_empty),
    );
    assert_eq!(
        stac_crs84.headers().get("content-crs").unwrap(),
        "<http://www.opengis.net/def/crs/OGC/0/CRS84>"
    );
    let mut pg_crs84 = to_http_response_cached(&engine, Ok(mk_tile("\"e2\"")), None);
    let mut pg_opts = TileGeoOpts::from_pq(&pq_empty);
    pg_opts.use_python_float = true;
    attach_tile_geo_headers_opts(&mut pg_crs84, "WorldCRS84Quad", 0, 0, 0, None, pg_opts);
    assert_eq!(
        pg_crs84.headers().get("content-crs").unwrap(),
        "<http://www.opengis.net/def/crs/EPSG/0/4326>"
    );
}

#[test]
fn working_mem_rejections_emit_structured_warn_logs_for_tiler_and_zarr() {
    use std::collections::BTreeMap;
    use std::sync::{Arc, Mutex};
    use tracing::field::{Field, Visit};
    use tracing::{Event, Id, Metadata, Subscriber, span};

    type RecordedEvent = (tracing::Level, BTreeMap<String, String>);

    #[derive(Default)]
    struct Capture(Arc<Mutex<Vec<RecordedEvent>>>);

    struct MapVisitor(BTreeMap<String, String>);
    impl Visit for MapVisitor {
        fn record_u64(&mut self, field: &Field, value: u64) {
            self.0.insert(field.name().to_string(), value.to_string());
        }
        fn record_str(&mut self, field: &Field, value: &str) {
            self.0.insert(field.name().to_string(), value.to_string());
        }
        fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
            self.0
                .insert(field.name().to_string(), format!("{value:?}"));
        }
    }

    impl Subscriber for Capture {
        fn enabled(&self, _: &Metadata<'_>) -> bool {
            true
        }
        fn new_span(&self, _: &span::Attributes<'_>) -> Id {
            Id::from_u64(1)
        }
        fn record(&self, _: &Id, _: &span::Record<'_>) {}
        fn record_follows_from(&self, _: &Id, _: &Id) {}
        fn event(&self, event: &Event<'_>) {
            let mut v = MapVisitor(BTreeMap::new());
            event.record(&mut v);
            self.0
                .lock()
                .unwrap()
                .push((*event.metadata().level(), v.0));
        }
        fn enter(&self, _: &Id) {}
        fn exit(&self, _: &Id) {}
    }

    // Hold a second active Dispatch so tracing-core's `has_just_one` flag is false;
    // otherwise parallel tests without a subscriber evaluate `Rebuilder::JustOne`
    // on their own thread and cache `Interest::never()` on newly-registered
    // callsites in `log_working_mem_rejection`.
    struct KeepMultiDispatch;
    impl Subscriber for KeepMultiDispatch {
        fn enabled(&self, _: &Metadata<'_>) -> bool {
            false
        }
        fn new_span(&self, _: &span::Attributes<'_>) -> Id {
            Id::from_u64(1)
        }
        fn record(&self, _: &Id, _: &span::Record<'_>) {}
        fn record_follows_from(&self, _: &Id, _: &Id) {}
        fn event(&self, _: &Event<'_>) {}
        fn enter(&self, _: &Id) {}
        fn exit(&self, _: &Id) {}
    }

    let _multi_dispatch = tracing::subscriber::set_default(KeepMultiDispatch);
    let events = Arc::new(Mutex::new(Vec::new()));
    let subscriber = Capture(Arc::clone(&events));
    tracing::subscriber::with_default(subscriber, || {
        let busy = cogzilla_tiler::WorkError::Busy {
            needed: 500,
            available: 100,
            limit: 1000,
        };
        let too_large = cogzilla_tiler::WorkError::TooLarge {
            needed: 2000,
            limit: 1000,
        };
        // Ensure both callsites are registered and their interest cache rebuilt
        // after `has_just_one` is cleared (covers any concurrent registration
        // already in flight before `_multi_dispatch` + `subscriber` were active).
        let _ = error_to_full_http_response(&TilerError::Work(busy.clone()));
        let _ = error_to_full_http_response(&TilerError::Work(too_large.clone()));
        std::thread::yield_now();
        tracing::callsite::rebuild_interest_cache();
        events.lock().unwrap().clear();

        assert_eq!(
            error_to_full_http_response(&TilerError::Work(busy.clone())).status(),
            StatusCode::SERVICE_UNAVAILABLE
        );
        assert_eq!(
            error_to_full_http_response(&TilerError::Work(too_large)).status(),
            StatusCode::PAYLOAD_TOO_LARGE
        );
        assert_eq!(
            error_to_full_http_response(&TilerError::Work(cogzilla_tiler::WorkError::Cancelled))
                .status(),
            StatusCode::from_u16(499).unwrap()
        );
        assert_eq!(
            crate::http::zarr::zarr_error_to_response(&cogzilla_tiler::ZarrError::Work(busy))
                .status(),
            StatusCode::SERVICE_UNAVAILABLE
        );
    });

    let recorded = events.lock().unwrap();
    assert_eq!(recorded.len(), 3);
    for (level, _) in recorded.iter() {
        assert_eq!(*level, tracing::Level::WARN);
    }
    assert_eq!(
        recorded[0].1.get("reason").map(String::as_str),
        Some("busy")
    );
    assert_eq!(
        recorded[0].1.get("needed_bytes").map(String::as_str),
        Some("500")
    );
    assert_eq!(
        recorded[0].1.get("available_bytes").map(String::as_str),
        Some("100")
    );
    assert_eq!(
        recorded[0].1.get("limit_bytes").map(String::as_str),
        Some("1000")
    );
    assert_eq!(
        recorded[0].1.get("live_bytes").map(String::as_str),
        Some("900")
    );
    assert_eq!(
        recorded[1].1.get("reason").map(String::as_str),
        Some("too_large")
    );
    assert_eq!(
        recorded[1].1.get("needed_bytes").map(String::as_str),
        Some("2000")
    );
    assert_eq!(
        recorded[1].1.get("limit_bytes").map(String::as_str),
        Some("1000")
    );
    assert_eq!(
        recorded[2].1.get("reason").map(String::as_str),
        Some("busy")
    );
    assert_eq!(
        recorded[2].1.get("live_bytes").map(String::as_str),
        Some("900")
    );
}

#[test]
fn breakout_errors_reach_http_with_their_original_kind() {
    use cogzilla_tiler::{IoError, TiffError, TilerError};
    let tiff = |e| TilerError::Io(IoError::Tiff(e));
    for (err, status) in [
        (
            tiff(TiffError::LimitExceeded {
                limit: "tags",
                actual: 5,
                max: 4,
            }),
            StatusCode::PAYLOAD_TOO_LARGE,
        ),
        (
            tiff(TiffError::Unsupported("heterogeneous bands")),
            StatusCode::NOT_IMPLEMENTED,
        ),
        (
            TilerError::Internal("topology".into()),
            StatusCode::INTERNAL_SERVER_ERROR,
        ),
        (
            TilerError::LimitExceeded("vertices".into()),
            StatusCode::PAYLOAD_TOO_LARGE,
        ),
    ] {
        assert_eq!(error_to_full_http_response(&err).status(), status);
    }
}
