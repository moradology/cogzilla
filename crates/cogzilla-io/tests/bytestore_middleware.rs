//! Behavioral, invariant, and edge-case tests for composable `ByteStore` middleware:
//! `AllowlistStore`, `CachedStore`, `LimitedStore`, `CoalescedStore`, `DiskCachedStore`,
//! and `ByteStoreExt`.

#![cfg(all(feature = "native-io", not(target_arch = "wasm32")))]

use std::future::Future;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::Duration;

use bytes::Bytes;
use cogzilla_io::{
    BatchingBudget, ByteStore, ByteStoreExt, CoalesceConfig, ConditionalBytes, DiskBlockCache,
    FreshnessPolicy, IoError, MaybeSend, MemoryByteStore, OriginLimiterPool, RangeResponse,
    RemoteValidator, TileByteReq, UpstreamWaitTracker, UrlAllowlist, scope_upstream_wait,
    with_batching_budget,
};
use tokio::sync::{Notify, oneshot};

static NEXT_TMP_ID: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let id = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("cogzilla_mw_{prefix}_{pid}_{id}"));
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn sample_bytes(len: usize) -> Bytes {
    Bytes::from(
        (0..len)
            .map(|i| ((i.wrapping_mul(37).wrapping_add(11)) & 0xff) as u8)
            .collect::<Vec<u8>>(),
    )
}

// ============================================================================
// 1. AllowlistStore: SSRF / prefix rejection BEFORE hitting inner store
// ============================================================================

#[tokio::test]
async fn allowlist_rejects_forbidden_uris_before_hitting_inner_store() {
    let mem = MemoryByteStore::new();
    mem.insert(
        "https://allowed.example.com/data/scene.tif",
        sample_bytes(512),
    );
    mem.insert(
        "https://allowed.example.com.evil.test/scene.tif",
        sample_bytes(512),
    );
    mem.insert("https://secret.internal/meta", sample_bytes(128));

    let allowlist = UrlAllowlist::new(vec!["https://allowed.example.com/data/".into()], false);
    let store = mem.clone().with_allowlist(allowlist);

    let forbidden_uris = [
        "https://secret.internal/meta",
        "https://allowed.example.com.evil.test/scene.tif",
        "https://allowed.example.com/data/../secret.tif",
        "https://allowed.example.com/data/%2e%2e/secret.tif",
        "https://allowed.example.com/data/sub%2f..%2fsecret.tif",
        "file://evilhost/etc/passwd",
    ];

    for bad in forbidden_uris {
        let err = store
            .get_range(bad, 0, 16)
            .await
            .expect_err("must forbid get_range");
        assert!(matches!(err.root(), IoError::Forbidden(_)), "got {err:?}");

        let err = store
            .get_range_validated(bad, 0, 16, None)
            .await
            .expect_err("must forbid get_range_validated");
        assert!(matches!(err.root(), IoError::Forbidden(_)));

        let err = store
            .get_suffix(bad, 16)
            .await
            .expect_err("must forbid get_suffix");
        assert!(matches!(err.root(), IoError::Forbidden(_)));

        let err = store.get_size(bad).await.expect_err("must forbid get_size");
        assert!(matches!(err.root(), IoError::Forbidden(_)));

        // Even an empty `get_ranges` batch must reject a forbidden URI.
        let err = store
            .get_ranges(bad, &[], 4)
            .await
            .expect_err("must forbid get_ranges");
        assert!(matches!(err.root(), IoError::Forbidden(_)));

        let err = store
            .get_ranges_validated(bad, &[], 4, None)
            .await
            .expect_err("must forbid get_ranges_validated");
        assert!(matches!(err.root(), IoError::Forbidden(_)));

        let err = store
            .get_bytes_capped(bad, 1024)
            .await
            .expect_err("must forbid get_bytes_capped");
        assert!(matches!(err.root(), IoError::Forbidden(_)));

        let err = store
            .list_prefix(bad, 10)
            .await
            .expect_err("must forbid list_prefix");
        assert!(matches!(err.root(), IoError::Forbidden(_)));

        assert_eq!(store.head_validator(bad).await, None);
        assert!(
            !store
                .is_unchanged(
                    bad,
                    &RemoteValidator {
                        etag: Some("\"v1\"".into()),
                        last_modified: None,
                    },
                )
                .await
        );
    }

    // Zero inner requests must have been issued for any forbidden URI.
    assert_eq!(
        mem.requests(),
        0,
        "forbidden URIs must never reach inner store"
    );

    // Allowed URI succeeds normally.
    let resp = store
        .get_range("https://allowed.example.com/data/scene.tif", 0, 64)
        .await
        .expect("allowed URI should succeed");
    assert_eq!(resp.bytes.len(), 64);
    assert_eq!(mem.requests(), 1);
}

// ============================================================================
// 2. CachedStore: zero-copy hits, singleflight dedup, partial get_ranges, validators
// ============================================================================

#[tokio::test]
async fn cached_store_zero_copy_hits_partial_batches_and_validator_refresh() {
    let mem = MemoryByteStore::new();
    let uri = "mem://cache-test/obj.bin";
    let data_v1 = sample_bytes(4096);
    mem.insert(uri, data_v1.clone());

    let store = mem.clone().with_cache(1024 * 1024);

    // First read: miss -> populates cache.
    let r1 = store.get_range(uri, 100, 256).await.expect("r1");
    assert_eq!(r1.bytes.as_ref(), &data_v1[100..356]);
    assert_eq!(mem.requests(), 1);
    assert_eq!(store.misses(), 1);
    assert_eq!(store.hits(), 0);

    // Second read: hit -> zero-copy (exact same buffer pointer!), 0 additional inner requests.
    let r2 = store.get_range(uri, 100, 256).await.expect("r2");
    assert_eq!(
        r2.bytes.as_ptr(),
        r1.bytes.as_ptr(),
        "cached hit must be zero-copy"
    );
    assert_eq!(mem.requests(), 1);
    assert_eq!(store.hits(), 1);

    // Partial hit in get_ranges: slot 0 hits cache (100..356), slot 1 misses (1000..1128).
    let reqs = [
        TileByteReq {
            slot: 0,
            offset: 100,
            len: 256,
        },
        TileByteReq {
            slot: 1,
            offset: 1000,
            len: 128,
        },
    ];
    let batch = store
        .get_ranges(uri, &reqs, 4)
        .await
        .expect("partial batch");
    assert_eq!(
        batch[0].as_ptr(),
        r1.bytes.as_ptr(),
        "slot 0 must hit zero-copy"
    );
    assert_eq!(batch[1].as_ref(), &data_v1[1000..1128]);
    assert_eq!(
        mem.requests(),
        2,
        "only the 1 missing range should hit inner"
    );

    // Second call to get_ranges: 100% cache hit, 0 inner calls!
    let batch2 = store.get_ranges(uri, &reqs, 4).await.expect("warm batch");
    assert_eq!(batch2[0], batch[0]);
    assert_eq!(batch2[1], batch[1]);
    assert_eq!(mem.requests(), 2);

    // Validator check: matching validator hits cache.
    let v1 = RemoteValidator::from_response(&r1).expect("mem etag");
    let r_val_hit = store
        .get_range_validated(uri, 100, 256, Some(&v1))
        .await
        .expect("matching validator hit");
    assert_eq!(r_val_hit.bytes.as_ptr(), r1.bytes.as_ptr());
    assert_eq!(mem.requests(), 2);

    // Mutate underlying object to v2; requesting with v2 must bypass stale v1 cache entry and refresh!
    let data_v2 = Bytes::from(vec![0xAA; 4096]);
    mem.insert(uri, data_v2.clone());
    let fresh_probe = mem.get_range(uri, 0, 1).await.expect("probe v2");
    let v2 = RemoteValidator::from_response(&fresh_probe).expect("v2 etag");
    assert_ne!(v1, v2);
    mem.reset_counters();

    let r_v2 = store
        .get_range_validated(uri, 100, 256, Some(&v2))
        .await
        .expect("v2 refresh");
    assert_eq!(r_v2.bytes.as_ref(), &data_v2[100..356]);
    assert_eq!(
        mem.requests(),
        1,
        "stale v1 entry must miss and refresh for v2"
    );

    // Requesting with old v1 now must fail with SourceChanged (not serve stale data).
    let err = store
        .get_range_validated(uri, 100, 256, Some(&v1))
        .await
        .expect_err("old v1 must fail with SourceChanged");
    assert!(
        matches!(err.root(), IoError::SourceChanged { .. }),
        "got {err:?}"
    );

    // invalidate_uri clears entries cleanly.
    store.invalidate_uri(uri);
    mem.reset_counters();
    let _ = store
        .get_range(uri, 100, 256)
        .await
        .expect("after invalidate");
    assert_eq!(mem.requests(), 1);
}

#[derive(Clone)]
struct BarrierStore {
    inner: MemoryByteStore,
    entered: Arc<Notify>,
    release: Arc<Notify>,
    calls: Arc<AtomicUsize>,
}

impl ByteStore for BarrierStore {
    fn get_range(
        &self,
        uri: &str,
        offset: u64,
        len: u64,
    ) -> impl Future<Output = Result<RangeResponse, IoError>> + MaybeSend {
        let this = self.clone();
        let uri_owned = uri.to_string();
        async move {
            this.calls.fetch_add(1, Ordering::SeqCst);
            this.entered.notify_waiters();
            this.release.notified().await;
            this.inner.get_range(&uri_owned, offset, len).await
        }
    }

    fn get_suffix(
        &self,
        uri: &str,
        suffix_len: u64,
    ) -> impl Future<Output = Result<Option<RangeResponse>, IoError>> + MaybeSend {
        self.inner.get_suffix(uri, suffix_len)
    }

    fn get_size(
        &self,
        uri: &str,
    ) -> impl Future<Output = Result<Option<u64>, IoError>> + MaybeSend {
        self.inner.get_size(uri)
    }

    fn get_bytes_capped(
        &self,
        uri: &str,
        max_bytes: usize,
    ) -> impl Future<Output = Result<Bytes, IoError>> + MaybeSend {
        self.inner.get_bytes_capped(uri, max_bytes)
    }
}

#[tokio::test]
async fn cached_store_singleflight_deduplicates_concurrent_misses() {
    let mem = MemoryByteStore::new();
    let uri = "mem://sf/obj.bin";
    mem.insert(uri, sample_bytes(1024));

    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let calls = Arc::new(AtomicUsize::new(0));
    let barrier = BarrierStore {
        inner: mem,
        entered: Arc::clone(&entered),
        release: Arc::clone(&release),
        calls: Arc::clone(&calls),
    };
    let store = barrier.with_cache(1024 * 1024);

    let mut handles = Vec::new();
    for _ in 0..8 {
        let s = store.clone();
        handles.push(tokio::spawn(async move { s.get_range(uri, 64, 128).await }));
    }

    entered.notified().await;
    tokio::time::sleep(Duration::from_millis(15)).await;
    release.notify_waiters();

    let mut ptrs = Vec::new();
    for h in handles {
        let resp = h.await.expect("join").expect("get_range");
        assert_eq!(resp.bytes.len(), 128);
        ptrs.push(resp.bytes.as_ptr());
    }
    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "8 concurrent misses on the same range must collapse into 1 inner fetch"
    );
    assert!(
        ptrs.windows(2).all(|w| w[0] == w[1]),
        "all singleflight callers must share the exact same zero-copy Bytes buffer"
    );
}

// ============================================================================
// 3. LimitedStore: concurrency bound, AIMD backoff/recovery, origin isolation
// ============================================================================

#[derive(Clone)]
struct ControlledStore {
    inner: MemoryByteStore,
    delay: Duration,
    in_flight: Arc<AtomicUsize>,
    peak_in_flight: Arc<AtomicUsize>,
    fail_429_prefix: Option<String>,
}

impl ByteStore for ControlledStore {
    fn get_range(
        &self,
        uri: &str,
        offset: u64,
        len: u64,
    ) -> impl Future<Output = Result<RangeResponse, IoError>> + MaybeSend {
        let this = self.clone();
        let uri_owned = uri.to_string();
        async move {
            let cur = this.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            this.peak_in_flight.fetch_max(cur, Ordering::SeqCst);
            if !this.delay.is_zero() {
                tokio::time::sleep(this.delay).await;
            }
            this.in_flight.fetch_sub(1, Ordering::SeqCst);
            if this
                .fail_429_prefix
                .as_deref()
                .is_some_and(|p| uri_owned.starts_with(p))
            {
                return Err(IoError::HttpStatus {
                    status: 429,
                    url: uri_owned,
                });
            }
            this.inner.get_range(&uri_owned, offset, len).await
        }
    }

    fn get_suffix(
        &self,
        uri: &str,
        suffix_len: u64,
    ) -> impl Future<Output = Result<Option<RangeResponse>, IoError>> + MaybeSend {
        self.inner.get_suffix(uri, suffix_len)
    }

    fn get_size(
        &self,
        uri: &str,
    ) -> impl Future<Output = Result<Option<u64>, IoError>> + MaybeSend {
        self.inner.get_size(uri)
    }

    fn get_bytes_capped(
        &self,
        uri: &str,
        max_bytes: usize,
    ) -> impl Future<Output = Result<Bytes, IoError>> + MaybeSend {
        self.inner.get_bytes_capped(uri, max_bytes)
    }
}

#[tokio::test]
async fn limited_store_bounds_concurrency_and_isolates_throttled_origins() {
    let mem = MemoryByteStore::new();
    mem.insert("https://origin-a.example/file.bin", sample_bytes(256));
    mem.insert("https://origin-b.example/file.bin", sample_bytes(256));

    let in_flight = Arc::new(AtomicUsize::new(0));
    let peak = Arc::new(AtomicUsize::new(0));
    let controlled = ControlledStore {
        inner: mem,
        delay: Duration::from_millis(15),
        in_flight: Arc::clone(&in_flight),
        peak_in_flight: Arc::clone(&peak),
        fail_429_prefix: Some("https://origin-b.example/".into()),
    };

    let pool = OriginLimiterPool::new(1, 3);
    let store = controlled.with_limiter(pool);

    // 12 concurrent requests to origin-a must never exceed max_limit = 3.
    let mut handles = Vec::new();
    for _ in 0..12 {
        let s = store.clone();
        handles.push(tokio::spawn(async move {
            s.get_range("https://origin-a.example/file.bin", 0, 64)
                .await
        }));
    }
    for h in handles {
        h.await.expect("join").expect("origin-a ok");
    }
    assert!(
        peak.load(Ordering::SeqCst) <= 3,
        "peak concurrency {} exceeded limit 3",
        peak.load(Ordering::SeqCst)
    );
    assert_eq!(store.pool().in_flight(), 0, "no leaked permits");

    // 429 on origin-b backs off origin-b's limiter without touching origin-a.
    let err = store
        .get_range("https://origin-b.example/file.bin", 0, 64)
        .await
        .expect_err("origin-b returns 429");
    assert!(matches!(
        err.root(),
        IoError::HttpStatus { status: 429, .. }
    ));

    let lim_a = store
        .pool()
        .get_origin("https://origin-a.example")
        .expect("origin-a tracked");
    let lim_b = store
        .pool()
        .get_origin("https://origin-b.example")
        .expect("origin-b tracked");
    assert_eq!(
        lim_a.current_limit(),
        3,
        "healthy origin-a must stay at max_limit"
    );
    assert!(
        lim_b.current_limit() < 3 && lim_b.throttle_events() == 1,
        "throttled origin-b must back off"
    );
}

// ============================================================================
// 4. CoalescedStore: cross-request merge, zero-copy slice, EOF/truncation,
//    validator isolation, cancellation abort, active-flight attach, BatchingBudget
// ============================================================================

#[tokio::test]
async fn coalesced_store_merges_concurrent_ranges_zero_copy() {
    let mem = MemoryByteStore::new();
    let uri = "mem://coalesce/tile.bin";
    let payload = sample_bytes(64 * 1024);
    mem.insert(uri, payload.clone());

    let store = mem.clone().with_coalescing(
        CoalesceConfig::fixed(Duration::from_millis(15))
            .with_gap_threshold(4096)
            .with_max_span_bytes(1024 * 1024),
    );

    // 8 concurrent adjacent range reads with 1 KiB gaps -> should coalesce into 1 inner GET!
    let mut handles = Vec::new();
    for i in 0..8u64 {
        let s = store.clone();
        let offset = i * 5120; // 4096 bytes + 1024 gap
        handles.push(tokio::spawn(async move {
            (offset, s.get_range(uri, offset, 4096).await)
        }));
    }

    let mut responses = Vec::new();
    for h in handles {
        let (offset, res) = h.await.expect("join");
        let resp = res.expect("coalesced get_range");
        assert_eq!(
            resp.bytes.as_ref(),
            &payload[offset as usize..(offset + 4096) as usize]
        );
        responses.push((offset, resp));
    }

    assert_eq!(
        mem.requests(),
        1,
        "8 concurrent adjacent ranges must coalesce into 1 inner get_range"
    );

    // Verify zero-copy Bytes::slice: every slice's pointer is at exact `base + offset`!
    responses.sort_by_key(|(off, _)| *off);
    let base_ptr = responses[0].1.bytes.as_ptr() as usize;
    for (offset, resp) in &responses {
        assert_eq!(
            resp.bytes.as_ptr() as usize,
            base_ptr + *offset as usize,
            "coalesced slice at offset {offset} must be a zero-copy subslice of the span"
        );
    }
    assert_eq!(store.pending_batches(), 0);
}

#[tokio::test]
async fn coalesced_store_isolates_distinct_validators() {
    let mem = MemoryByteStore::new();
    let uri = "mem://coalesce-val/obj.bin";
    mem.insert(uri, sample_bytes(8192));
    let probe = mem.get_range(uri, 0, 1).await.expect("probe");
    let v_match = RemoteValidator::from_response(&probe).expect("etag");
    let v_wrong = RemoteValidator {
        etag: Some("\"wrong-etag\"".into()),
        last_modified: None,
    };
    mem.reset_counters();

    let store = mem
        .clone()
        .with_coalescing(CoalesceConfig::fixed(Duration::from_millis(15)));

    let (r_ok, r_err) = tokio::join!(
        store.get_range_validated(uri, 0, 100, Some(&v_match)),
        store.get_range_validated(uri, 100, 100, Some(&v_wrong)),
    );
    assert!(r_ok.is_ok(), "matching validator must succeed");
    assert!(
        matches!(
            r_err.expect_err("wrong validator").root(),
            IoError::SourceChanged { .. }
        ),
        "mismatched validator must fail with SourceChanged without poisoning matching sibling"
    );
    assert_eq!(
        mem.requests(),
        2,
        "distinct validators must not merge into one span"
    );
}

/// Custom store that can inject truncated responses with known or unknown `total_size`.
#[derive(Clone)]
struct TruncatingStore {
    bytes: Bytes,
    total_size: Option<u64>,
}

impl ByteStore for TruncatingStore {
    fn get_range(
        &self,
        _uri: &str,
        _offset: u64,
        _len: u64,
    ) -> impl Future<Output = Result<RangeResponse, IoError>> + MaybeSend {
        let resp = RangeResponse {
            bytes: self.bytes.clone(),
            etag: None,
            last_modified: None,
            total_size: self.total_size,
        };
        async move { Ok(resp) }
    }

    async fn get_suffix(
        &self,
        _uri: &str,
        _suffix_len: u64,
    ) -> Result<Option<RangeResponse>, IoError> {
        Ok(None)
    }

    fn get_size(
        &self,
        _uri: &str,
    ) -> impl Future<Output = Result<Option<u64>, IoError>> + MaybeSend {
        let sz = self.total_size;
        async move { Ok(sz) }
    }

    fn get_bytes_capped(
        &self,
        _uri: &str,
        _max_bytes: usize,
    ) -> impl Future<Output = Result<Bytes, IoError>> + MaybeSend {
        let b = self.bytes.clone();
        async move { Ok(b) }
    }
}

#[tokio::test]
async fn coalesced_store_enforces_eof_and_truncation_invariants() {
    // Case 1: known total_size = 150, span 0..220 returns 150 bytes -> genuine EOF clamp!
    let eof_store = TruncatingStore {
        bytes: sample_bytes(150),
        total_size: Some(150),
    }
    .with_coalescing(CoalesceConfig::fixed(Duration::from_millis(10)));

    let (a, b) = tokio::join!(
        eof_store.get_range("mem://eof", 0, 100),
        eof_store.get_range("mem://eof", 120, 100),
    );
    assert_eq!(a.expect("a").bytes.len(), 100);
    assert_eq!(b.expect("b clamped at EOF").bytes.len(), 30);

    // Case 2: known total_size = 1000, span 0..220 returns only 150 bytes -> mid-file truncation MUST fail!
    let trunc_known = TruncatingStore {
        bytes: sample_bytes(150),
        total_size: Some(1000),
    }
    .with_coalescing(CoalesceConfig::fixed(Duration::from_millis(10)));

    let (a, b) = tokio::join!(
        trunc_known.get_range("mem://trunc-known", 0, 100),
        trunc_known.get_range("mem://trunc-known", 120, 100),
    );
    assert_eq!(a.expect("covered prefix ok").bytes.len(), 100);
    assert!(
        matches!(
            b.expect_err("truncated tail must fail").root(),
            IoError::Transport(_)
        ),
        "mid-file truncation with known total_size must fail with Transport"
    );

    // Case 3: unknown total_size = None, span 0..220 returns only 150 bytes -> MUST fail!
    let trunc_unknown = TruncatingStore {
        bytes: sample_bytes(150),
        total_size: None,
    }
    .with_coalescing(CoalesceConfig::fixed(Duration::from_millis(10)));

    let (_, b) = tokio::join!(
        trunc_unknown.get_range("mem://trunc-unknown", 0, 100),
        trunc_unknown.get_range("mem://trunc-unknown", 120, 100),
    );
    assert!(
        matches!(
            b.expect_err("short unknown-size span must fail").root(),
            IoError::Transport(_)
        ),
        "short span with unknown total_size must fail with Transport"
    );
}

#[derive(Clone)]
struct CancelSpyStore {
    inner: MemoryByteStore,
    started: Arc<Notify>,
    aborted: Arc<AtomicBool>,
    release: Arc<Notify>,
    calls: Arc<AtomicUsize>,
}

struct AbortFlagGuard(Arc<AtomicBool>, bool);
impl Drop for AbortFlagGuard {
    fn drop(&mut self) {
        if !self.1 {
            self.0.store(true, Ordering::SeqCst);
        }
    }
}

impl ByteStore for CancelSpyStore {
    fn get_range(
        &self,
        uri: &str,
        offset: u64,
        len: u64,
    ) -> impl Future<Output = Result<RangeResponse, IoError>> + MaybeSend {
        let this = self.clone();
        let uri_owned = uri.to_string();
        async move {
            this.calls.fetch_add(1, Ordering::SeqCst);
            let mut guard = AbortFlagGuard(Arc::clone(&this.aborted), false);
            this.started.notify_waiters();
            this.release.notified().await;
            guard.1 = true;
            this.inner.get_range(&uri_owned, offset, len).await
        }
    }

    fn get_suffix(
        &self,
        uri: &str,
        suffix_len: u64,
    ) -> impl Future<Output = Result<Option<RangeResponse>, IoError>> + MaybeSend {
        self.inner.get_suffix(uri, suffix_len)
    }

    fn get_size(
        &self,
        uri: &str,
    ) -> impl Future<Output = Result<Option<u64>, IoError>> + MaybeSend {
        self.inner.get_size(uri)
    }

    fn get_bytes_capped(
        &self,
        uri: &str,
        max_bytes: usize,
    ) -> impl Future<Output = Result<Bytes, IoError>> + MaybeSend {
        self.inner.get_bytes_capped(uri, max_bytes)
    }
}

#[tokio::test]
async fn coalesced_store_cancellation_aborts_only_when_last_waiter_drops() {
    let mem = MemoryByteStore::new();
    let uri = "mem://cancel/obj.bin";
    mem.insert(uri, sample_bytes(4096));

    // Part A: cancelling 1 of 2 waiters preserves the in-flight inner fetch for the survivor.
    let started = Arc::new(Notify::new());
    let aborted = Arc::new(AtomicBool::new(false));
    let release = Arc::new(Notify::new());
    let calls = Arc::new(AtomicUsize::new(0));
    let spy = CancelSpyStore {
        inner: mem.clone(),
        started: Arc::clone(&started),
        aborted: Arc::clone(&aborted),
        release: Arc::clone(&release),
        calls: Arc::clone(&calls),
    };
    let store = spy.with_coalescing(CoalesceConfig::fixed(Duration::from_millis(5)));

    let (drop_tx, drop_rx) = oneshot::channel::<()>();
    let s1 = store.clone();
    let t1 = tokio::spawn(async move {
        tokio::select! {
            _ = drop_rx => None,
            r = s1.get_range(uri, 0, 128) => Some(r),
        }
    });
    let s2 = store.clone();
    let t2 = tokio::spawn(async move { s2.get_range(uri, 128, 128).await });

    started.notified().await;
    // Cancel caller 1 while caller 2 is still waiting.
    let _ = drop_tx.send(());
    assert!(t1.await.expect("t1").is_none());
    tokio::time::sleep(Duration::from_millis(10)).await;
    assert!(
        !aborted.load(Ordering::SeqCst),
        "inner fetch must NOT abort while caller 2 is still waiting"
    );

    // Late arrival covered by the active span attaches without a second inner call!
    let s3 = store.clone();
    let t3 = tokio::spawn(async move { s3.get_range(uri, 64, 64).await });
    tokio::time::sleep(Duration::from_millis(5)).await;

    release.notify_waiters();
    assert_eq!(t2.await.expect("t2").expect("t2 ok").bytes.len(), 128);
    assert_eq!(t3.await.expect("t3").expect("t3 ok").bytes.len(), 64);
    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "late arrival must attach to active flight without a 2nd inner GET"
    );

    // Part B: cancelling ALL waiters aborts the in-flight inner fetch immediately.
    let started2 = Arc::new(Notify::new());
    let aborted2 = Arc::new(AtomicBool::new(false));
    let release2 = Arc::new(Notify::new());
    let spy2 = CancelSpyStore {
        inner: mem,
        started: Arc::clone(&started2),
        aborted: Arc::clone(&aborted2),
        release: Arc::clone(&release2),
        calls: Arc::new(AtomicUsize::new(0)),
    };
    let store2 = spy2.with_coalescing(CoalesceConfig::fixed(Duration::from_millis(5)));

    let s_only = store2.clone();
    let handle = tokio::spawn(async move { s_only.get_range(uri, 0, 256).await });
    started2.notified().await;
    handle.abort();
    let _ = handle.await;

    // Wait briefly for the flusher's select! to observe poll_cancelled -> Ready.
    let mut observed = false;
    for _ in 0..50 {
        if aborted2.load(Ordering::SeqCst) {
            observed = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(
        observed,
        "dropping all waiters must abort the in-flight inner fetch"
    );
}

#[tokio::test]
async fn coalesced_store_respects_batching_budget_already_batched() {
    let mem = MemoryByteStore::new();
    let uri = "mem://budget/obj.bin";
    mem.insert(uri, sample_bytes(1024));

    // Configure a long 5-second window; `BatchingBudget::already_batched()` must bypass it!
    let store = mem.with_coalescing(CoalesceConfig::fixed(Duration::from_secs(5)));
    let t0 = std::time::Instant::now();
    let resp = with_batching_budget(
        BatchingBudget::already_batched(),
        store.get_range(uri, 0, 64),
    )
    .await
    .expect("already_batched read");
    assert_eq!(resp.bytes.len(), 64);
    assert!(
        t0.elapsed() < Duration::from_secs(1),
        "BatchingBudget::already_batched() must dispatch immediately without waiting 5s"
    );
}

// ============================================================================
// 5. DiskCachedStore: persistence across restart, partial get_ranges, validator refresh
// ============================================================================

#[derive(Clone, Default)]
struct RevisionStore {
    version: Arc<AtomicUsize>,
    reads: Arc<AtomicUsize>,
    probes: Arc<AtomicUsize>,
    anonymous: bool,
}

impl RevisionStore {
    fn revision(&self) -> RemoteValidator {
        RemoteValidator {
            etag: (!self.anonymous).then(|| format!("v{}", self.version.load(Ordering::SeqCst))),
            last_modified: None,
        }
    }

    fn advance(&self) {
        self.version.fetch_add(1, Ordering::SeqCst);
    }
}

impl ByteStore for RevisionStore {
    async fn get_range(&self, _: &str, _: u64, len: u64) -> Result<RangeResponse, IoError> {
        self.reads.fetch_add(1, Ordering::SeqCst);
        Ok(RangeResponse {
            bytes: vec![self.version.load(Ordering::SeqCst) as u8; len as usize].into(),
            etag: self.revision().etag,
            last_modified: None,
            total_size: Some(16),
        })
    }

    async fn is_unchanged(&self, _: &str, validator: &RemoteValidator) -> bool {
        self.probes.fetch_add(1, Ordering::SeqCst);
        self.revision() == *validator
    }

    async fn get_suffix(&self, _: &str, _: u64) -> Result<Option<RangeResponse>, IoError> {
        unreachable!()
    }
    async fn get_size(&self, _: &str) -> Result<Option<u64>, IoError> {
        unreachable!()
    }
    async fn get_bytes_capped(&self, _: &str, _: usize) -> Result<Bytes, IoError> {
        unreachable!()
    }
}

const OBJ: &str = "mem://revision";
const FIRST: TileByteReq = TileByteReq {
    slot: 0,
    offset: 0,
    len: 2,
};
const NEXT: TileByteReq = TileByteReq {
    slot: 1,
    offset: 2,
    len: 2,
};

async fn disk_read(store: &impl ByteStore, batch: bool) -> Result<Bytes, IoError> {
    if batch {
        Ok(store.get_ranges(OBJ, &[FIRST], 1).await?.remove(0))
    } else {
        Ok(store.get_range(OBJ, 0, 2).await?.bytes)
    }
}

#[tokio::test]
async fn disk_revalidates_unpinned_ranges_and_never_trusts_missing_validators() {
    for batch in [false, true] {
        for anonymous in [false, true] {
            let dir = TempDir::new("revalidate");
            let origin = RevisionStore {
                anonymous,
                ..Default::default()
            };
            let store = origin
                .clone()
                .with_disk_cache(DiskBlockCache::open(&dir.path, 65536).unwrap());
            assert_eq!(store.policy(), &FreshnessPolicy::Revalidate);
            // Seed with a full response, so even the batch path sees origin metadata.
            disk_read(&store, false).await.unwrap();
            store.flush();
            assert_eq!(&disk_read(&store, batch).await.unwrap()[..], &[0, 0]);
            assert_eq!(
                origin.reads.load(Ordering::SeqCst),
                if anonymous { 2 } else { 1 }
            );
            store.flush();
            origin.advance();
            assert_eq!(&disk_read(&store, batch).await.unwrap()[..], &[1, 1]);
            assert_eq!(
                origin.probes.load(Ordering::SeqCst),
                if anonymous { 0 } else { 2 }
            );
            assert_eq!(
                origin.reads.load(Ordering::SeqCst),
                if anonymous { 3 } else { 2 }
            );
        }
    }
}

#[tokio::test]
async fn disk_pins_and_retires_stale_ranges_on_source_changed() {
    for batch in [false, true] {
        let dir = TempDir::new("pins");
        let cache = DiskBlockCache::open(&dir.path, 65536).unwrap();
        let origin = RevisionStore::default();
        let pinned = || {
            origin
                .clone()
                .with_disk_cache_policy(cache.clone(), FreshnessPolicy::Pinned(origin.revision()))
        };
        let old = pinned();
        for _ in 0..2 {
            assert_eq!(&disk_read(&old, batch).await.unwrap()[..], &[0, 0]);
            old.flush();
        }
        assert_eq!(origin.reads.load(Ordering::SeqCst), 1);
        origin.advance();
        assert!(matches!(
            old.get_range_validated(OBJ, 0, 2, Some(&origin.revision()))
                .await,
            Err(IoError::SourceChanged { .. })
        ));
        let current = pinned();
        assert_eq!(&disk_read(&current, batch).await.unwrap()[..], &[1, 1]);
        current.flush();
        assert_eq!(cache.entry_count(), 1);
        // A mismatch on disk followed by a failed conditional origin read.
        assert!(matches!(
            disk_read(&old, batch).await,
            Err(IoError::SourceChanged { .. })
        ));
        assert_eq!(cache.entry_count(), 0);

        disk_read(&current, batch).await.unwrap();
        current.flush();
        origin.advance();
        // The miss in a mixed batch also retires its sibling hit.
        assert!(matches!(
            current.get_ranges(OBJ, &[FIRST, NEXT], 1).await,
            Err(IoError::SourceChanged { .. })
        ));
        assert_eq!(cache.entry_count(), 0);
    }
}

#[tokio::test]
async fn disk_immutable_restart_bypass_and_ttl() {
    use FreshnessPolicy::{BoundedStaleness, Bypass, Immutable};
    for batch in [false, true] {
        let dir = TempDir::new("ttl");
        let origin = RevisionStore {
            anonymous: true,
            ..Default::default()
        };
        let open = || DiskBlockCache::open(&dir.path, 65536).unwrap();
        {
            let store = origin.clone().with_disk_cache_policy(open(), Immutable);
            disk_read(&store, batch).await.unwrap();
            store.flush();
        }
        origin.advance();
        let cache = open();
        let wrap = |policy| origin.clone().with_disk_cache_policy(cache.clone(), policy);
        let bypass = wrap(Bypass);
        let before = bypass.stats();
        assert_eq!(&disk_read(&bypass, batch).await.unwrap()[..], &[1, 1]);
        bypass.get_range(OBJ, 4, 2).await.unwrap();
        bypass.flush();
        assert_eq!(cache.entry_count(), 1);
        assert_eq!(
            (bypass.stats().hits, bypass.stats().misses),
            (before.hits, before.misses)
        );

        for policy in [Immutable, BoundedStaleness(Duration::from_secs(60))] {
            assert_eq!(&disk_read(&wrap(policy), batch).await.unwrap()[..], &[0, 0]);
        }
        assert_eq!(origin.reads.load(Ordering::SeqCst), 3);
        assert_eq!(origin.probes.load(Ordering::SeqCst), 0);
        assert_eq!(
            &disk_read(&wrap(BoundedStaleness(Duration::ZERO)), batch)
                .await
                .unwrap()[..],
            &[1, 1]
        );
        cache.flush();
        assert_eq!(
            &disk_read(&wrap(Immutable), batch).await.unwrap()[..],
            &[1, 1]
        );
    }
}

#[tokio::test]
async fn disk_cached_store_persists_across_reopen_and_refreshes_validators() {
    let tmp = TempDir::new("disk_persist");
    let mem = MemoryByteStore::new();
    let uri = "mem://disk/obj.bin";
    let v1_data = sample_bytes(2048);
    mem.insert(uri, v1_data.clone());

    // First instance populates disk cache and flushes.
    let v1 = {
        let cache = DiskBlockCache::open(&tmp.path, 4 * 1024 * 1024).expect("open disk 1");
        let store = mem.clone().with_disk_cache(cache);
        let r = store
            .get_range(uri, 128, 256)
            .await
            .expect("cold disk read");
        assert_eq!(r.bytes.as_ref(), &v1_data[128..384]);
        assert_eq!(mem.requests(), 1);
        store.flush();
        RemoteValidator::from_response(&r).expect("v1 etag")
    };

    // Second instance reopened on the same directory serves from disk with 0 inner requests!
    mem.reset_counters();
    let cache2 = DiskBlockCache::open(&tmp.path, 4 * 1024 * 1024).expect("open disk 2");
    let store2 = mem.clone().with_disk_cache(cache2);
    let r_hit = store2
        .get_range_validated(uri, 128, 256, Some(&v1))
        .await
        .expect("warm disk hit across restart");
    assert_eq!(r_hit.bytes.as_ref(), &v1_data[128..384]);
    assert_eq!(r_hit.total_size, Some(2048));
    assert_eq!(
        mem.requests(),
        0,
        "reopened DiskCachedStore must hit disk without inner I/O"
    );

    // Update inner object to v2; requesting with v2 must miss stale disk entry and overwrite.
    let v2_data = Bytes::from(vec![0x55; 2048]);
    mem.insert(uri, v2_data.clone());
    let v2 = RemoteValidator::from_response(&mem.get_range(uri, 0, 1).await.expect("probe v2"))
        .expect("v2 etag");
    mem.reset_counters();

    let r_v2 = store2
        .get_range_validated(uri, 128, 256, Some(&v2))
        .await
        .expect("v2 refresh");
    assert_eq!(r_v2.bytes.as_ref(), &v2_data[128..384]);
    assert_eq!(mem.requests(), 1);
    store2.flush();

    // Subsequent v2 read hits the refreshed disk entry!
    let r_v2_hit = store2
        .get_range_validated(uri, 128, 256, Some(&v2))
        .await
        .expect("v2 disk hit");
    assert_eq!(r_v2_hit.bytes.as_ref(), &v2_data[128..384]);
    assert_eq!(mem.requests(), 1);
}

// ============================================================================
// 6. Round 2 invariants: unified cache budget + object singleflight,
//    LimitedStore head_validator/is_unchanged gating, CoalescedStore u64::MAX
//    overflow safety, adaptive sparse/low-RTT bypass, and UpstreamWaitTracker.
// ============================================================================

#[derive(Clone)]
struct ObjectBarrierStore {
    inner: MemoryByteStore,
    entered: Arc<Notify>,
    release: Arc<Notify>,
    object_calls: Arc<AtomicUsize>,
    cond_calls: Arc<AtomicUsize>,
}

impl ByteStore for ObjectBarrierStore {
    fn get_range(
        &self,
        uri: &str,
        offset: u64,
        len: u64,
    ) -> impl Future<Output = Result<RangeResponse, IoError>> + MaybeSend {
        self.inner.get_range(uri, offset, len)
    }

    fn get_suffix(
        &self,
        uri: &str,
        suffix_len: u64,
    ) -> impl Future<Output = Result<Option<RangeResponse>, IoError>> + MaybeSend {
        self.inner.get_suffix(uri, suffix_len)
    }

    fn get_size(
        &self,
        uri: &str,
    ) -> impl Future<Output = Result<Option<u64>, IoError>> + MaybeSend {
        self.inner.get_size(uri)
    }

    fn get_bytes_capped(
        &self,
        uri: &str,
        max_bytes: usize,
    ) -> impl Future<Output = Result<Bytes, IoError>> + MaybeSend {
        let this = self.clone();
        let uri_owned = uri.to_string();
        async move {
            this.object_calls.fetch_add(1, Ordering::SeqCst);
            this.entered.notify_waiters();
            this.release.notified().await;
            this.inner.get_bytes_capped(&uri_owned, max_bytes).await
        }
    }

    fn get_object_conditional(
        &self,
        uri: &str,
        max_bytes: usize,
        _validator: Option<&RemoteValidator>,
    ) -> impl Future<Output = Result<ConditionalBytes, IoError>> + MaybeSend {
        let this = self.clone();
        let uri_owned = uri.to_string();
        async move {
            this.cond_calls.fetch_add(1, Ordering::SeqCst);
            this.entered.notify_waiters();
            this.release.notified().await;
            let bytes = this.inner.get_bytes_capped(&uri_owned, max_bytes).await?;
            Ok(ConditionalBytes::Modified {
                bytes,
                validator: Some(RemoteValidator {
                    etag: Some("\"zmeta-v1\"".into()),
                    last_modified: None,
                }),
            })
        }
    }
}

#[tokio::test]
async fn cached_store_unified_budget_and_singleflight_objects() {
    // Part A: unified budget never exceeds max_bytes across mixed range + object entries.
    let mem = MemoryByteStore::new();
    for i in 0..20 {
        mem.insert(format!("mem://budget/obj-{i}.json"), sample_bytes(512));
    }
    let max_bytes = 4096u64;
    let store = mem.clone().with_cache(max_bytes);
    for i in 0..20 {
        let u = format!("mem://budget/obj-{i}.json");
        let _ = store.get_range(&u, 0, 256).await.expect("range");
        let _ = store.get_bytes_capped(&u, 1024).await.expect("object");
    }
    assert!(
        store.current_bytes() <= max_bytes,
        "unified cache usage {} exceeded max_bytes {}",
        store.current_bytes(),
        max_bytes
    );

    // Part B: singleflight dedup on get_bytes_capped (e.g., cold Zarr `.zmetadata`).
    let meta_mem = MemoryByteStore::new();
    meta_mem.insert(
        "mem://zarr/.zmetadata",
        Bytes::from_static(b"{\"zarr_format\":2}"),
    );
    meta_mem.insert(
        "mem://zarr/zarr.json",
        Bytes::from_static(b"{\"zarr_format\":3}"),
    );

    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let object_calls = Arc::new(AtomicUsize::new(0));
    let cond_calls = Arc::new(AtomicUsize::new(0));
    let barrier = ObjectBarrierStore {
        inner: meta_mem,
        entered: Arc::clone(&entered),
        release: Arc::clone(&release),
        object_calls: Arc::clone(&object_calls),
        cond_calls: Arc::clone(&cond_calls),
    };
    let sf_store = barrier.with_cache(1024 * 1024);

    let mut handles = Vec::new();
    for _ in 0..8 {
        let s = sf_store.clone();
        handles.push(tokio::spawn(async move {
            s.get_bytes_capped("mem://zarr/.zmetadata", 1024).await
        }));
    }
    entered.notified().await;
    tokio::time::sleep(Duration::from_millis(10)).await;
    release.notify_waiters();
    for h in handles {
        assert_eq!(
            h.await.expect("join").expect("ok").as_ref(),
            b"{\"zarr_format\":2}"
        );
    }
    assert_eq!(
        object_calls.load(Ordering::SeqCst),
        1,
        "8 concurrent cold get_bytes_capped calls must collapse into 1 inner fetch"
    );

    // Part C: singleflight dedup on unconditional get_object_conditional.
    let mut cond_handles = Vec::new();
    for _ in 0..8 {
        let s = sf_store.clone();
        cond_handles.push(tokio::spawn(async move {
            s.get_object_conditional("mem://zarr/zarr.json", 1024, None)
                .await
        }));
    }
    entered.notified().await;
    tokio::time::sleep(Duration::from_millis(10)).await;
    release.notify_waiters();
    for h in cond_handles {
        match h.await.expect("join").expect("ok") {
            ConditionalBytes::Modified { bytes, validator } => {
                assert_eq!(bytes.as_ref(), b"{\"zarr_format\":3}");
                assert_eq!(validator.and_then(|v| v.etag), Some("\"zmeta-v1\"".into()));
            }
            ConditionalBytes::NotModified => panic!("expected Modified"),
        }
    }
    assert_eq!(
        cond_calls.load(Ordering::SeqCst),
        1,
        "8 concurrent unconditional get_object_conditional calls must collapse into 1 inner fetch"
    );
}

#[derive(Clone)]
struct HeadSpyStore {
    inner: MemoryByteStore,
    delay: Duration,
    in_flight: Arc<AtomicUsize>,
    peak: Arc<AtomicUsize>,
}

impl ByteStore for HeadSpyStore {
    fn get_range(
        &self,
        uri: &str,
        offset: u64,
        len: u64,
    ) -> impl Future<Output = Result<RangeResponse, IoError>> + MaybeSend {
        self.inner.get_range(uri, offset, len)
    }

    fn get_suffix(
        &self,
        uri: &str,
        suffix_len: u64,
    ) -> impl Future<Output = Result<Option<RangeResponse>, IoError>> + MaybeSend {
        self.inner.get_suffix(uri, suffix_len)
    }

    fn get_size(
        &self,
        uri: &str,
    ) -> impl Future<Output = Result<Option<u64>, IoError>> + MaybeSend {
        self.inner.get_size(uri)
    }

    fn get_bytes_capped(
        &self,
        uri: &str,
        max_bytes: usize,
    ) -> impl Future<Output = Result<Bytes, IoError>> + MaybeSend {
        self.inner.get_bytes_capped(uri, max_bytes)
    }

    fn head_validator(&self, _uri: &str) -> impl Future<Output = Option<String>> + MaybeSend {
        let this = self.clone();
        async move {
            let cur = this.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            this.peak.fetch_max(cur, Ordering::SeqCst);
            tokio::time::sleep(this.delay).await;
            this.in_flight.fetch_sub(1, Ordering::SeqCst);
            Some("\"v1\"".into())
        }
    }

    fn is_unchanged(
        &self,
        _uri: &str,
        _validator: &RemoteValidator,
    ) -> impl Future<Output = bool> + MaybeSend {
        let this = self.clone();
        async move {
            let cur = this.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            this.peak.fetch_max(cur, Ordering::SeqCst);
            tokio::time::sleep(this.delay).await;
            this.in_flight.fetch_sub(1, Ordering::SeqCst);
            true
        }
    }
}

#[tokio::test]
async fn limited_store_gates_head_validator_and_is_unchanged() {
    let in_flight = Arc::new(AtomicUsize::new(0));
    let peak = Arc::new(AtomicUsize::new(0));
    let spy = HeadSpyStore {
        inner: MemoryByteStore::new(),
        delay: Duration::from_millis(12),
        in_flight: Arc::clone(&in_flight),
        peak: Arc::clone(&peak),
    };
    let store = spy.with_limiter(OriginLimiterPool::new(1, 2));
    let uri = "https://head-gate.example/scene.tif";
    let val = RemoteValidator {
        etag: Some("\"v1\"".into()),
        last_modified: None,
    };

    let mut handles = Vec::new();
    for i in 0..8 {
        let s = store.clone();
        let v = val.clone();
        handles.push(tokio::spawn(async move {
            if i % 2 == 0 {
                assert_eq!(s.head_validator(uri).await.as_deref(), Some("\"v1\""));
            } else {
                assert!(s.is_unchanged(uri, &v).await);
            }
        }));
    }
    for h in handles {
        h.await.expect("join");
    }
    assert!(
        peak.load(Ordering::SeqCst) <= 2,
        "head_validator/is_unchanged peak concurrency {} exceeded limit 2",
        peak.load(Ordering::SeqCst)
    );
    assert_eq!(store.pool().in_flight(), 0);
}

#[tokio::test]
async fn coalesced_store_near_u64_max_does_not_wrap_or_panic() {
    let mem = MemoryByteStore::new();
    let uri = "mem://overflow/obj.bin";
    mem.insert(uri, sample_bytes(64));
    let store = mem.with_coalescing(CoalesceConfig::fixed(Duration::from_millis(5)));

    assert!(store.get_range(uri, u64::MAX - 8, 32).await.is_err());
    assert!(
        store
            .get_ranges(
                uri,
                &[TileByteReq {
                    slot: 0,
                    offset: u64::MAX - 2,
                    len: 16
                }],
                4
            )
            .await
            .is_err()
    );
    let resp = store
        .get_range(uri, u64::MAX - 8, 8)
        .await
        .expect("near-u64::MAX past-EOF range must clamp cleanly without panic");
    assert!(resp.bytes.is_empty());

    let batch = store
        .get_ranges(
            uri,
            &[
                TileByteReq {
                    slot: 0,
                    offset: u64::MAX - 8,
                    len: 8,
                },
                TileByteReq {
                    slot: 1,
                    offset: u64::MAX - 2,
                    len: 2,
                },
            ],
            4,
        )
        .await
        .expect("near-u64::MAX get_ranges must not wrap or panic");
    assert_eq!(batch.len(), 2);
    assert!(batch[0].is_empty() && batch[1].is_empty());
}

#[tokio::test]
async fn coalesced_store_adaptive_bypasses_sparse_and_low_rtt_origins() {
    let mem = MemoryByteStore::new();
    let uri = "https://fast-vpc.example/scene.tif";
    mem.insert(uri, sample_bytes(4096));

    // Large 80ms adaptive window: first solo call warms EWMA RTT (< 6ms) and solo_streak;
    // after >= 20ms idle gap, subsequent solo call MUST bypass at 0ms wait (<< 80ms)!
    let store = mem.with_coalescing(CoalesceConfig::adaptive(
        Duration::from_millis(80),
        Duration::from_millis(120),
    ));

    let _ = store.get_range(uri, 0, 64).await.expect("warm origin");
    tokio::time::sleep(Duration::from_millis(25)).await;

    let t0 = std::time::Instant::now();
    let r = store
        .get_range(uri, 64, 64)
        .await
        .expect("sparse low-RTT bypass read");
    assert_eq!(r.bytes.len(), 64);
    assert!(
        t0.elapsed() < Duration::from_millis(30),
        "adaptive sparse/low-RTT origin took {:?}, expected 0ms bypass (<< 80ms window)",
        t0.elapsed()
    );
}

#[tokio::test]
async fn coalesced_and_limited_stores_track_upstream_wait() {
    let mem = MemoryByteStore::new();
    let uri = "https://wait-track.example/scene.tif";
    mem.insert(uri, sample_bytes(1024));

    let delayed = ControlledStore {
        inner: mem,
        delay: Duration::from_millis(20),
        in_flight: Arc::new(AtomicUsize::new(0)),
        peak_in_flight: Arc::new(AtomicUsize::new(0)),
        fail_429_prefix: None,
    };

    // 1. LimitedStore charges wait time to UpstreamWaitTracker.
    let limited = delayed.clone().with_limiter(OriginLimiterPool::new(1, 4));
    let tracker_lim = Arc::new(UpstreamWaitTracker::new());
    scope_upstream_wait(Arc::clone(&tracker_lim), limited.get_range(uri, 0, 64))
        .await
        .expect("limited read");
    assert!(
        tracker_lim.elapsed() >= Duration::from_millis(15),
        "LimitedStore must charge upstream wait, recorded {:?}",
        tracker_lim.elapsed()
    );

    // 2. CoalescedStore charges coalesced receiver wait time to UpstreamWaitTracker.
    let coalesced = delayed.with_coalescing(CoalesceConfig::fixed(Duration::from_millis(5)));
    let tracker_coal = Arc::new(UpstreamWaitTracker::new());
    scope_upstream_wait(Arc::clone(&tracker_coal), coalesced.get_range(uri, 0, 64))
        .await
        .expect("coalesced read");
    assert!(
        tracker_coal.elapsed() >= Duration::from_millis(15),
        "CoalescedStore must charge upstream wait, recorded {:?}",
        tracker_coal.elapsed()
    );
}
