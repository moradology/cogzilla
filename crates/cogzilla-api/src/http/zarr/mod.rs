//! `/zarr/*` HTTP adapter: shared Zarr caches, unified failure-to-HTTP-status mapping (#388),
//! Prometheus/JSON metrics, and thin route handlers delegating engine work to
//! `cogzilla_tiler::zarr`.

use std::sync::{Arc, OnceLock, Weak};

use bytes::Bytes;
use cogzilla_tiler::deps::io::ByteStore;
use cogzilla_tiler::deps::zarr::ZarrError;
use cogzilla_tiler::zarr::{ZarrByteStore, ZarrCaches};
use dashmap::DashMap;
use http_body_util::Full;
use hyper::{Response, StatusCode};
use serde_json::{Value, json};

use super::html::append_vary_accept;

mod bridge;
mod metadata;
mod query;
mod render;
mod routes;
mod stats;
mod timeseries;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_icechunk_crs;
#[cfg(test)]
mod tests_kerchunk;

pub(crate) use self::bridge::{build_zarr_asset_info_value, zarr_zoom_range};
pub(super) use self::routes::handle;

/// Store adapter bridging local filesystem paths, remote URIs, and Kerchunk/Icechunk virtual
/// stores into [`ZarrStore`] via [`cogzilla_tiler::zarr::ByteStoreZarrAdapter`] (#855).
pub(crate) type ServerZarrStore = cogzilla_tiler::zarr::ByteStoreZarrAdapter<Arc<cogzilla_tiler::deps::io::CogStore>>;

/// Server-backed [`cogzilla_tiler::ZarrReader`] (`DatasetReader`) for `/zarr/*` routes (#869).
pub(super) type ServerZarrReader = cogzilla_tiler::ZarrReader<Arc<cogzilla_tiler::deps::io::CogStore>>;

/// Weak registry mapping each live [`TileEngine`]'s monotonic `CogStore` ID (`ByteStore::store_id`)
/// to its single [`TilerContext::zarr_caches`] instance (#1022).
///
/// This eliminates the old duplicate process-global `static ZarrCaches` while still allowing
/// store-only bridges (`open_zarr_asset`, `zarr_validators_hash`) to route into the owning
/// engine's unified `engine.tiler.zarr_caches`.
fn engine_zarr_registry() -> &'static DashMap<u64, Weak<ZarrCaches>, ahash::RandomState> {
    static REGISTRY: OnceLock<DashMap<u64, Weak<ZarrCaches>, ahash::RandomState>> =
        OnceLock::new();
    REGISTRY.get_or_init(|| DashMap::with_hasher(ahash::RandomState::new()))
}

#[inline]
fn store_cache_key<S: ByteStore>(io: &S) -> u64 {
    io.store_id()
}

pub(crate) fn register_engine_zarr_caches<S: ByteStore>(
    io: &S,
    caches: &Arc<ZarrCaches>,
) {
    engine_zarr_registry().insert(store_cache_key(io), Arc::downgrade(caches));
}

pub(crate) fn unregister_engine_zarr_caches<S: ByteStore>(
    io: &S,
    caches: &Arc<ZarrCaches>,
) {
    let key = store_cache_key(io);
    let target = Arc::downgrade(caches);
    engine_zarr_registry().remove_if(&key, |_, existing| {
        existing.ptr_eq(&target) || existing.strong_count() == 0
    });
}

/// Resolve the unified [`ZarrCaches`] owned by the [`TileEngine`] backing `io`.
///
/// Falls back to a short-lived unshared [`ZarrCaches`] only when called with a standalone
/// store outside any `TileEngine` (e.g., isolated unit tests).
pub(crate) fn zarr_caches_for_store<S: ByteStore>(io: &S) -> Arc<ZarrCaches> {
    let key = store_cache_key(io);
    if let Some(hit) = engine_zarr_registry()
        .get(&key)
        .and_then(|weak| weak.value().upgrade())
    {
        return hit;
    }
    Arc::new(ZarrCaches::new())
}

pub(crate) fn zarr_stats_json(caches: &ZarrCaches) -> Value {
    cogzilla_tiler::zarr::format_zarr_stats_json(&caches.stats())
}

pub(crate) async fn zarr_validators_hash<S: ZarrByteStore>(
    io: &S,
    urls: &[String],
) -> Option<(String, bool)> {
    let caches = zarr_caches_for_store(io);
    cogzilla_tiler::zarr::zarr_validators_hash(io, &caches, urls).await
}

/// Unified failure -> HTTP status table for every `/zarr/*` route (#388).
pub(crate) fn classify_zarr_error(err: &ZarrError) -> super::HttpErrorClass {
    match err {
        ZarrError::NotAZarrStore { .. }
        | ZarrError::GroupNotFound { .. }
        | ZarrError::VariableNotFound { .. }
        | ZarrError::AmbiguousVariable { .. }
        | ZarrError::InvalidSel { .. }
        | ZarrError::SelOutOfRange { .. }
        | ZarrError::UnsupportedCalendar { .. }
        | ZarrError::UnsupportedRank(_)
        | ZarrError::UnsupportedSampleType(_)
        | ZarrError::UnsupportedVersion(_)
        | ZarrError::IrregularGrid { .. }
        | ZarrError::UnsupportedCrs { .. }
        | ZarrError::InvalidSelection { .. }
        | ZarrError::CapExceeded { .. }
        | ZarrError::ChunkTooLarge { .. }
        | ZarrError::MissingField { .. }
        | ZarrError::BadField { .. }
        | ZarrError::Json(_) => super::HttpErrorClass::ClientFault,
        ZarrError::NotFound { .. } | ZarrError::OutOfBounds { .. } => super::HttpErrorClass::NotFound,
        ZarrError::Forbidden(_) | ZarrError::UpstreamRefused { .. } => {
            super::HttpErrorClass::Forbidden
        }
        ZarrError::UpstreamTimeout { .. } => super::HttpErrorClass::UpstreamTimeout,
        ZarrError::UnsupportedCodec { .. }
        | ZarrError::UnsupportedCodecId { .. }
        | ZarrError::UnsupportedOperation { .. } => {
            super::HttpErrorClass::NotImplemented
        }
        ZarrError::MissingChunk { .. }
        | ZarrError::Codec { .. }
        | ZarrError::UpstreamError { .. }
        | ZarrError::Io { .. } => super::HttpErrorClass::UpstreamFault,
        ZarrError::Work(cogzilla_tiler::deps::raster::WorkError::TooLarge { .. }) => {
            super::HttpErrorClass::PayloadTooLarge
        }
        _ => super::HttpErrorClass::Internal,
    }
}

pub(super) fn zarr_error_status(err: &ZarrError) -> StatusCode {
    if matches!(
        err,
        ZarrError::Work(cogzilla_tiler::deps::raster::WorkError::Busy { .. })
    ) {
        return StatusCode::SERVICE_UNAVAILABLE;
    }
    classify_zarr_error(err).status()
}

/// Scrub `?query`, `#fragment`, and `user:pass@` credentials from any URL tokens embedded
/// inside free-form error text.
fn redact_urls_in_text(text: &str) -> String {
    if !text.contains("://") {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(scheme_pos) = rest.find("://") {
        let prefix = &rest[..scheme_pos];
        let scheme_start = prefix
            .char_indices()
            .rfind(|&(_, c)| !(c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.')))
            .map_or(0, |(i, c)| i + c.len_utf8());
        out.push_str(&rest[..scheme_start]);
        let url_slice = &rest[scheme_start..];
        let url_end = url_slice
            .find(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | ')' | ']' | '>' | ','))
            .unwrap_or(url_slice.len());
        let token = &url_slice[..url_end];
        out.push_str(&cogzilla_tiler::deps::io::redact_http_url(token));
        rest = &url_slice[url_end..];
    }
    out.push_str(rest);
    out
}

/// Format a [`ZarrError`] into a safe HTTP JSON `detail` string, ensuring any external URL in
/// `key`, `chunk_key`, or embedded detail text has credentials and query strings stripped (#914).
fn redact_zarr_error_detail(err: &ZarrError) -> String {
    match err {
        ZarrError::NotFound { key } => format!(
            "store or key {:?} not found at origin",
            cogzilla_tiler::deps::io::redact_http_url(key)
        ),
        ZarrError::OutOfBounds { detail } => redact_urls_in_text(detail),
        ZarrError::UpstreamRefused { key, status } => format!(
            "origin refused access to {:?} (HTTP {status})",
            cogzilla_tiler::deps::io::redact_http_url(key)
        ),
        ZarrError::UpstreamTimeout { key, detail } => format!(
            "origin timed out reading {:?}: {}",
            cogzilla_tiler::deps::io::redact_http_url(key),
            redact_urls_in_text(detail)
        ),
        ZarrError::UpstreamError { key, detail } => format!(
            "origin error or truncated response reading {:?}: {}",
            cogzilla_tiler::deps::io::redact_http_url(key),
            redact_urls_in_text(detail)
        ),
        ZarrError::Io { key, message } => format!(
            "store I/O error on key {:?}: {}",
            cogzilla_tiler::deps::io::redact_http_url(key),
            redact_urls_in_text(message)
        ),
        ZarrError::Codec {
            codec,
            chunk_key,
            detail,
        } => format!(
            "codec {codec:?} failed on chunk {:?}: {}",
            cogzilla_tiler::deps::io::redact_http_url(chunk_key),
            redact_urls_in_text(detail)
        ),
        ZarrError::UnsupportedCodec {
            codec,
            chunk_key,
            supported,
        } => format!(
            "unsupported codec {codec:?} on chunk {:?} (supported: {supported})",
            cogzilla_tiler::deps::io::redact_http_url(chunk_key)
        ),
        ZarrError::ChunkTooLarge {
            chunk_key,
            bytes,
            cap,
        } => format!(
            "chunk {:?} decoded size {bytes} exceeds cap {cap} bytes",
            cogzilla_tiler::deps::io::redact_http_url(chunk_key)
        ),
        ZarrError::MissingChunk { chunk_key } => format!(
            "chunk {:?} is missing and array has no fill value",
            cogzilla_tiler::deps::io::redact_http_url(chunk_key)
        ),
        other => redact_urls_in_text(&other.to_string()),
    }
}

pub(super) fn record_zarr_cap_refusal(caches: &ZarrCaches, err: &ZarrError) {
    if matches!(err, ZarrError::CapExceeded { .. } | ZarrError::ChunkTooLarge { .. }) {
        caches.record_cap_refusal();
    }
}

pub(super) fn zarr_error_to_response_with_caches(
    caches: &ZarrCaches,
    err: &ZarrError,
) -> Response<Full<Bytes>> {
    record_zarr_cap_refusal(caches, err);
    zarr_error_to_response(err)
}

pub(super) fn zarr_error_to_response(err: &ZarrError) -> Response<Full<Bytes>> {
    let detail = redact_zarr_error_detail(err);
    let body = serde_json::to_vec(&json!({ "detail": detail })).unwrap_or_default();
    let mut resp = crate::http::request_helpers::plain_full_resp(zarr_error_status(err), Bytes::from(body), "application/json");
    if matches!(
        err,
        ZarrError::Work(cogzilla_tiler::deps::raster::WorkError::Busy { .. })
    ) {
        resp.headers_mut().insert(
            hyper::header::RETRY_AFTER,
            hyper::header::HeaderValue::from_static("1"),
        );
    }
    append_vary_accept(resp.headers_mut());
    resp
}

#[cfg(test)]
mod tests_mod {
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

        let resp = zarr_error_to_response_with_caches(
            &caches,
            &ZarrError::ChunkTooLarge {
                chunk_key: "https://user:secret@data.example/store.zarr/c/0/0?X-Amz-Signature=deadbeef#frag".into(),
                bytes: 20_000_000,
                cap: 8_000_000,
            },
        );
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
    fn redact_urls_in_text_handles_plain_single_multi_and_delimiters() {
        // Fast path without "://" returns text verbatim.
        assert_eq!(redact_urls_in_text("plain error without urls"), "plain error without urls");

        // Credentials, query strings, and fragments stripped inside various delimiters.
        let raw = "failed reading \"https://ak:sk@cdn.example/a.zarr?sig=123#top\" and (s3+https://u:p@bucket.example/b.zarr?token=xyz), <http://host.example/c?k=v>";
        let cleaned = redact_urls_in_text(raw);
        assert!(!cleaned.contains("ak:sk"), "cleaned={cleaned}");
        assert!(!cleaned.contains("sig=123"), "cleaned={cleaned}");
        assert!(!cleaned.contains("#top"), "cleaned={cleaned}");
        assert!(!cleaned.contains("u:p"), "cleaned={cleaned}");
        assert!(!cleaned.contains("token=xyz"), "cleaned={cleaned}");
        assert!(!cleaned.contains("k=v"), "cleaned={cleaned}");
        assert!(cleaned.contains("https://cdn.example/a.zarr"), "cleaned={cleaned}");
        assert!(cleaned.contains("bucket.example/b.zarr"), "cleaned={cleaned}");
        assert!(cleaned.contains("http://host.example/c"), "cleaned={cleaned}");
        // Surrounding punctuation is preserved.
        assert!(cleaned.contains("\"https://cdn.example/a.zarr\""));
        assert!(cleaned.contains("), <http://host.example/c>"));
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
}

#[cfg(test)]
pub(super) mod test_fixtures {
    use super::query::ZarrQuery;
    use serde_json::{Value, json};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    pub(super) struct TempDirGuard(pub(super) PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    pub(super) fn make_temp_dir(tag: &str) -> TempDirGuard {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "cogzilla_zarr_test_{}_{}_{}",
            std::process::id(),
            tag,
            id
        ));
        std::fs::create_dir_all(&dir).unwrap();
        TempDirGuard(dir)
    }

    pub(super) fn parse_zarr_q(qs: &str) -> ZarrQuery {
        let parsed = crate::http::query::parse_zarr_request(qs);
        let crate::http::query::FamilyParams::Zarr(zp) = parsed.family else {
            unreachable!()
        };
        ZarrQuery::from_parts(parsed.common, *zp)
    }

    pub(super) fn zarr_v3_array_meta(
        shape: &[usize],
        dtype: &str,
        dims: &[&str],
        fill: Value,
        attrs: Value,
    ) -> Value {
        json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": shape,
            "data_type": dtype,
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": shape}},
            "chunk_key_encoding": {"name": "default"},
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "fill_value": fill,
            "dimension_names": dims,
            "attributes": attrs
        })
    }

    fn write_f64_le(path: &Path, vals: &[f64]) {
        std::fs::write(path, vals.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    }

    fn write_f32_le(path: &Path, vals: &[f32]) {
        std::fs::write(path, vals.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    }

    /// Write a consolidated EPSG:4326 Zarr v3 store on `(xs, ys)` with 2D `band` (`vals`).
    pub(super) fn write_geo_zarr_v3_grid(dir: &Path, xs: &[f64], ys: &[f64], vals: &[f32]) -> String {
        for sub in ["x/c", "y/c", "band/c/0"] {
            std::fs::create_dir_all(dir.join(sub)).unwrap();
        }
        let root = json!({
            "zarr_format": 3,
            "node_type": "group",
            "attributes": {"crs": "EPSG:4326"},
            "consolidated_metadata": {
                "kind": "inline",
                "metadata": {
                    "x": zarr_v3_array_meta(&[xs.len()], "float64", &["x"], json!("NaN"), json!({})),
                    "y": zarr_v3_array_meta(&[ys.len()], "float64", &["y"], json!("NaN"), json!({})),
                    "band": zarr_v3_array_meta(&[ys.len(), xs.len()], "float32", &["y", "x"], json!("NaN"), json!({})),
                }
            }
        });
        std::fs::write(dir.join("zarr.json"), serde_json::to_vec(&root).unwrap()).unwrap();
        write_f64_le(&dir.join("x/c/0"), xs);
        write_f64_le(&dir.join("y/c/0"), ys);
        write_f32_le(&dir.join("band/c/0/0"), vals);
        dir.to_string_lossy().to_string()
    }

    /// Write a minimal 4×4 geographic (EPSG:4326) Zarr v3 store covering lon [0, 4], lat [0, 4].
    pub(super) fn write_geo_zarr_v3(dir: &Path, vals: &[f32; 16]) -> String {
        write_geo_zarr_v3_grid(dir, &[0.5, 1.5, 2.5, 3.5], &[3.5, 2.5, 1.5, 0.5], vals)
    }

    /// Write a minimal 2×4×4 (time, y, x) geographic Zarr v3 store for temporal_op tests.
    pub(super) fn write_temporal_zarr_v3(dir: &Path) -> String {
        for sub in ["time/c", "x/c", "y/c", "band/c/0/0"] {
            std::fs::create_dir_all(dir.join(sub)).unwrap();
        }
        let times: [i64; 2] = [0, 1];
        let xs: [f64; 4] = [0.5, 1.5, 2.5, 3.5];
        let ys: [f64; 4] = [3.5, 2.5, 1.5, 0.5];
        let vals: Vec<f32> = (0..32).map(|i| i as f32).collect();
        let root = json!({
            "zarr_format": 3,
            "node_type": "group",
            "attributes": {"crs": "EPSG:4326"},
            "consolidated_metadata": {
                "kind": "inline",
                "metadata": {
                    "time": zarr_v3_array_meta(&[2], "int64", &["time"], json!(0), json!({"units": "days since 2024-01-01"})),
                    "x": zarr_v3_array_meta(&[4], "float64", &["x"], json!("NaN"), json!({})),
                    "y": zarr_v3_array_meta(&[4], "float64", &["y"], json!("NaN"), json!({})),
                    "band": zarr_v3_array_meta(&[2, 4, 4], "float32", &["time", "y", "x"], json!("NaN"), json!({})),
                }
            }
        });
        std::fs::write(dir.join("zarr.json"), serde_json::to_vec(&root).unwrap()).unwrap();
        std::fs::write(
            dir.join("time/c/0"),
            times.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
        )
        .unwrap();
        write_f64_le(&dir.join("x/c/0"), &xs);
        write_f64_le(&dir.join("y/c/0"), &ys);
        write_f32_le(&dir.join("band/c/0/0/0"), &vals);
        dir.to_string_lossy().to_string()
    }
}
