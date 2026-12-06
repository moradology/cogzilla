use super::*;
use crate::http::HttpErrorClass;
use cogzilla_tiler::deps::io::CogStore;
use cogzilla_tiler::deps::zarr::SUPPORTED_CODECS;
use http_body_util::BodyExt;

#[test]
fn engine_zarr_registry_register_lookup_and_guarded_unregister() {
    let store = CogStore::new(1024);
    let caches_a = Arc::new(ZarrCaches::new());
    let caches_b = Arc::new(ZarrCaches::new());

    // Before registration, each lookup returns a fresh unshared ZarrCaches instance.
    let before_1 = zarr_caches_for_store(&store);
    let before_2 = zarr_caches_for_store(&store);
    assert!(!Arc::ptr_eq(&before_1, &before_2));

    // Registering binds the store's monotonic ID to caches_a.
    register_engine_zarr_caches(&store, &caches_a);
    let hit = zarr_caches_for_store(&store);
    assert!(Arc::ptr_eq(&hit, &caches_a));

    // Unregistering with a different Arc must leave caches_a intact.
    unregister_engine_zarr_caches(&store, &caches_b);
    assert!(Arc::ptr_eq(&zarr_caches_for_store(&store), &caches_a));

    // Unregistering with the matching Arc removes the binding.
    unregister_engine_zarr_caches(&store, &caches_a);
    let after = zarr_caches_for_store(&store);
    assert!(!Arc::ptr_eq(&after, &caches_a));
}

#[test]
fn engine_zarr_registry_prunes_dropped_weak_entry() {
    let store = CogStore::new(1024);
    let key = store_cache_key(&store);
    let caches = Arc::new(ZarrCaches::new());
    register_engine_zarr_caches(&store, &caches);
    assert!(engine_zarr_registry().contains_key(&key));

    // Dropping the strong Arc leaves a dead Weak; lookup falls back to a fresh cache.
    drop(caches);
    let fallback_1 = zarr_caches_for_store(&store);
    let fallback_2 = zarr_caches_for_store(&store);
    assert!(!Arc::ptr_eq(&fallback_1, &fallback_2));

    // Any unregister call on the same store prunes the dead entry (strong_count == 0).
    let unrelated = Arc::new(ZarrCaches::new());
    unregister_engine_zarr_caches(&store, &unrelated);
    assert!(!engine_zarr_registry().contains_key(&key));
}

#[tokio::test]
async fn record_zarr_cap_refusal_and_response_with_caches() {
    let caches = ZarrCaches::new();
    assert_eq!(zarr_stats_json(&caches)["cap_refusals"], json!(0));

    // Non-cap errors must not increment cap_refusals.
    record_zarr_cap_refusal(&caches, &ZarrError::NotFound { key: "zarr.json".into() });
    record_zarr_cap_refusal(
        &caches,
        &ZarrError::MissingChunk {
            chunk_key: "c/0/0".into(),
        },
    );
    assert_eq!(zarr_stats_json(&caches)["cap_refusals"], json!(0));

    // CapExceeded and ChunkTooLarge both increment cap_refusals.
    record_zarr_cap_refusal(
        &caches,
        &ZarrError::CapExceeded {
            kind: "chunk count",
            computed: 512,
            cap: 256,
        },
    );
    assert_eq!(zarr_stats_json(&caches)["cap_refusals"], json!(1));

    let chunk_err = ZarrError::ChunkTooLarge {
        chunk_key: "https://user:secret@data.example/store.zarr/c/0/0?X-Amz-Signature=deadbeef#frag".into(),
        bytes: 20_000_000,
        cap: 8_000_000,
    };
    record_zarr_cap_refusal(&caches, &chunk_err);
    let resp = zarr_error_to_response(&chunk_err);
    assert_eq!(zarr_stats_json(&caches)["cap_refusals"], json!(2));
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    assert_eq!(
        resp.headers()
            .get(hyper::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok()),
        Some("application/json"),
    );
    let vary = resp
        .headers()
        .get(hyper::header::VARY)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    assert!(vary.contains("Accept"), "expected Vary to include Accept, got {vary:?}");

    let body = resp.into_body().collect().await.unwrap().to_bytes();
    let doc: Value = serde_json::from_slice(&body).unwrap();
    let detail = doc["detail"].as_str().unwrap();
    assert!(detail.contains("20000000") && detail.contains("8000000"));
    assert!(!detail.contains("secret"));
    assert!(!detail.contains("deadbeef"));
    assert!(!detail.contains("#frag"));
}

#[test]
fn redact_zarr_error_detail_scrubs_every_arm() {
    let secret_url = "https://alice:hunter2@storage.example/ds.zarr/c/0/0?token=s3cr3t#sec";
    let secret_msg = "upstream https://bob:pw@proxy.example/x?auth=999 failed";

    let cases: Vec<ZarrError> = vec![
        ZarrError::NotFound { key: secret_url.into() },
        ZarrError::OutOfBounds { detail: secret_msg.into() },
        ZarrError::UpstreamRefused { key: secret_url.into(), status: 403 },
        ZarrError::UpstreamTimeout { key: secret_url.into(), detail: secret_msg.into() },
        ZarrError::UpstreamError { key: secret_url.into(), detail: secret_msg.into() },
        ZarrError::Io { key: secret_url.into(), message: secret_msg.into() },
        ZarrError::Codec { codec: "zstd".into(), chunk_key: secret_url.into(), detail: secret_msg.into() },
        ZarrError::UnsupportedCodec { codec: "lz4".into(), chunk_key: secret_url.into(), supported: SUPPORTED_CODECS },
        ZarrError::ChunkTooLarge { chunk_key: secret_url.into(), bytes: 100, cap: 50 },
        ZarrError::MissingChunk { chunk_key: secret_url.into() },
        ZarrError::Forbidden(secret_url.into()),
    ];

    for err in cases {
        let detail = redact_zarr_error_detail(&err);
        for forbidden in ["hunter2", "s3cr3t", "#sec", "bob:pw", "auth=999"] {
            assert!(
                !detail.contains(forbidden),
                "detail for {err:?} leaked {forbidden:?}: {detail}"
            );
        }
    }
}

#[test]
fn classify_zarr_error_and_status_cover_additional_variants() {
    let json_err = serde_json::from_str::<Value>("not-json").unwrap_err();
    let cases: Vec<(ZarrError, HttpErrorClass, StatusCode)> = vec![
        (ZarrError::GroupNotFound { path: "/grp".into() }, HttpErrorClass::ClientFault, StatusCode::BAD_REQUEST),
        (ZarrError::VariableNotFound { requested: "sst".into(), available: vec!["temp".into()] }, HttpErrorClass::ClientFault, StatusCode::BAD_REQUEST),
        (ZarrError::UnsupportedCalendar { calendar: "360_day".into(), detail: "unsupported".into() }, HttpErrorClass::ClientFault, StatusCode::BAD_REQUEST),
        (ZarrError::UnsupportedSampleType("bool".into()), HttpErrorClass::ClientFault, StatusCode::BAD_REQUEST),
        (ZarrError::UnsupportedVersion(4), HttpErrorClass::ClientFault, StatusCode::BAD_REQUEST),
        (ZarrError::InvalidSelection { detail: "bad range".into() }, HttpErrorClass::ClientFault, StatusCode::BAD_REQUEST),
        (ZarrError::ChunkTooLarge { chunk_key: "c/0".into(), bytes: 10, cap: 5 }, HttpErrorClass::ClientFault, StatusCode::BAD_REQUEST),
        (ZarrError::MissingField { field: "shape" }, HttpErrorClass::ClientFault, StatusCode::BAD_REQUEST),
        (ZarrError::BadField { field: "shape", detail: "empty".into() }, HttpErrorClass::ClientFault, StatusCode::BAD_REQUEST),
        (ZarrError::Json(json_err), HttpErrorClass::ClientFault, StatusCode::BAD_REQUEST),
        (ZarrError::UnsupportedCodecId { field: "compressor.id", codec: "custom".into(), supported: SUPPORTED_CODECS.to_string() }, HttpErrorClass::NotImplemented, StatusCode::NOT_IMPLEMENTED),
        (ZarrError::UnsupportedOperation { detail: "write".into() }, HttpErrorClass::NotImplemented, StatusCode::NOT_IMPLEMENTED),
        (ZarrError::Io { key: "k".into(), message: "eof".into() }, HttpErrorClass::UpstreamFault, StatusCode::BAD_GATEWAY),
    ];

    for (err, want_class, want_status) in cases {
        assert_eq!(classify_zarr_error(&err), want_class, "wrong class for {err:?}");
        assert_eq!(zarr_error_status(&err), want_status, "wrong status for {err:?}");
    }
}
