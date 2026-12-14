//! Shared [`ByteStore`] trait conformance test suite (`Part of #1021`).
//!
//! Exercises the core `ByteStore` contract across all native concrete implementations in
//! `cogzilla-io`:
//! - [`MemoryByteStore`] (and `Arc<MemoryByteStore>`)
//! - Local file-backed [`CogStore`] (plain filesystem path, `file://` URI, and `Arc<CogStore>`)
//! - Local file-backed [`CogSource`] (single-object `ByteStore`)
//!
//! Also pins remaining intentional backend discrepancies (e.g. `total_size` on zero-length
//! range reads) so any future harmonization is deliberate.

#![cfg(all(feature = "native-io", not(target_arch = "wasm32")))]

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use cogzilla_io::{
    ByteStore, ByteStoreExt, CoalesceConfig, CogSource, CogStore, DiskBlockCache, IoError,
    MemoryByteStore, OriginLimiterPool, TileByteReq, UrlAllowlist,
};

static NEXT_TMP_ID: AtomicU64 = AtomicU64::new(0);

/// Minimal RAII temp directory without external dependencies.
struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let id = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("cogzilla_{prefix}_{pid}_{id}"));
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// Deterministic payload large enough to exercise multi-range coalescing, interior slices,
/// suffix reads, and capped-read limits without wasting memory or disk I/O.
fn sample_payload(len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| ((i.wrapping_mul(31).wrapping_add(17)) & 0xff) as u8)
        .collect()
}

/// Returns true when `err` represents a missing-object ("not found") error across backends:
/// `IoError::HttpStatus { status: 404, .. }` (in-memory / HTTP) or `IoError::Fs(NotFound)` (local).
fn is_not_found_error(err: &IoError) -> bool {
    match err.root() {
        IoError::HttpStatus { status: 404, .. } => true,
        IoError::Fs(io_err) => io_err.kind() == std::io::ErrorKind::NotFound,
        _ => false,
    }
}

/// Returns true when `err` is `IoError::ResponseTooLarge` (expected uniformly across all
/// `ByteStore` backends when `get_bytes_capped` exceeds `max_bytes`).
fn is_too_large_error(err: &IoError) -> bool {
    matches!(err.root(), IoError::ResponseTooLarge { .. })
}

/// Shared conformance harness for all existing-object `ByteStore` operations.
///
/// Note: `ByteStore` uses RPITIT (`impl Future`) for zero-vtable dispatch, so the harness is
/// generic over `S: ByteStore` rather than `&dyn ByteStore`.
async fn run_bytestore_existing_object_conformance<S: ByteStore>(
    store: &S,
    existing_uri: &str,
    expected: &[u8],
) {
    let total = expected.len() as u64;
    assert!(
        expected.len() >= 128,
        "conformance payload must be at least 128 bytes"
    );

    // 1. get_size() matches expected.len()
    let size = store
        .get_size(existing_uri)
        .await
        .expect("get_size(existing) should succeed");
    assert_eq!(size, Some(total), "get_size() must equal expected.len()");

    // 2. Full range 0..len
    let full = store
        .get_range(existing_uri, 0, total)
        .await
        .expect("full get_range should succeed");
    assert_eq!(full.bytes.as_ref(), expected, "full range bytes mismatch");
    assert_eq!(
        full.total_size,
        Some(total),
        "full range total_size mismatch"
    );

    // 3. Interior slice
    let interior_off = 13usize;
    let interior_len = 77usize;
    let interior = store
        .get_range(existing_uri, interior_off as u64, interior_len as u64)
        .await
        .expect("interior get_range should succeed");
    assert_eq!(
        interior.bytes.as_ref(),
        &expected[interior_off..interior_off + interior_len],
        "interior slice mismatch"
    );
    assert_eq!(interior.total_size, Some(total));

    // 4. Single-byte reads (first, middle, last)
    for &pos in &[0usize, expected.len() / 2, expected.len() - 1] {
        let one = store
            .get_range(existing_uri, pos as u64, 1)
            .await
            .expect("single-byte get_range should succeed");
        assert_eq!(
            one.bytes.as_ref(),
            &expected[pos..pos + 1],
            "single-byte read at offset {pos} mismatch"
        );
    }

    // 5. End-aligned slice
    let tail_len = 32usize;
    let tail_off = expected.len() - tail_len;
    let end_aligned = store
        .get_range(existing_uri, tail_off as u64, tail_len as u64)
        .await
        .expect("end-aligned get_range should succeed");
    assert_eq!(
        end_aligned.bytes.as_ref(),
        &expected[tail_off..],
        "end-aligned slice mismatch"
    );

    // 6. Zero-length read returns empty slice without error
    let zero = store
        .get_range(existing_uri, 10, 0)
        .await
        .expect("zero-length get_range should succeed");
    assert!(
        zero.bytes.is_empty(),
        "zero-length range must return empty bytes"
    );

    // 7. Clamped read starting before EOF and extending past EOF
    let clamp_off = expected.len() - 11;
    let clamped = store
        .get_range(existing_uri, clamp_off as u64, 256)
        .await
        .expect("clamped past-EOF get_range should succeed");
    assert_eq!(
        clamped.bytes.as_ref(),
        &expected[clamp_off..],
        "clamped past-EOF read must truncate cleanly at EOF"
    );

    // 8. Past-EOF reads (at exact EOF and well past EOF) return empty bytes
    let at_eof = store
        .get_range(existing_uri, total, 16)
        .await
        .expect("at-EOF get_range should succeed");
    assert!(at_eof.bytes.is_empty(), "read at EOF must return empty");

    let past_eof = store
        .get_range(existing_uri, total + 100, 32)
        .await
        .expect("past-EOF get_range should succeed");
    assert!(past_eof.bytes.is_empty(), "read past EOF must return empty");

    // 9. get_range_validated with None validator agrees with get_range
    let validated = store
        .get_range_validated(existing_uri, 20, 40, None)
        .await
        .expect("get_range_validated(None) should succeed");
    assert_eq!(validated.bytes.as_ref(), &expected[20..60]);

    // 10. get_suffix (normal, larger-than-file clamped, and zero)
    let suffix = store
        .get_suffix(existing_uri, 24)
        .await
        .expect("get_suffix(24) should succeed")
        .expect("backend should return Some for get_suffix");
    assert_eq!(suffix.bytes.as_ref(), &expected[expected.len() - 24..]);
    assert_eq!(suffix.total_size, Some(total));

    let suffix_clamped = store
        .get_suffix(existing_uri, total + 64)
        .await
        .expect("clamped get_suffix should succeed")
        .expect("backend should return Some for clamped get_suffix");
    assert_eq!(suffix_clamped.bytes.as_ref(), expected);
    assert_eq!(suffix_clamped.total_size, Some(total));

    let suffix_zero = store
        .get_suffix(existing_uri, 0)
        .await
        .expect("get_suffix(0) should succeed");
    if let Some(sz) = suffix_zero {
        assert!(sz.bytes.is_empty(), "get_suffix(0) must return empty bytes");
    }

    // 11. get_ranges (empty batch + out-of-order multi-range batch)
    let empty_batch = store
        .get_ranges(existing_uri, &[], 4)
        .await
        .expect("empty get_ranges should succeed");
    assert!(empty_batch.is_empty());

    let reqs = [
        TileByteReq {
            slot: 0,
            offset: (expected.len() - 16) as u64,
            len: 16,
        },
        TileByteReq {
            slot: 1,
            offset: 5,
            len: 19,
        },
        TileByteReq {
            slot: 2,
            offset: 30,
            len: 12,
        },
        TileByteReq {
            slot: 3,
            offset: 0,
            len: 8,
        },
    ];
    let batch = store
        .get_ranges(existing_uri, &reqs, 2)
        .await
        .expect("multi-range get_ranges should succeed");
    assert_eq!(batch.len(), reqs.len());
    for (req, got) in reqs.iter().zip(&batch) {
        let s = req.offset as usize;
        let e = s + req.len as usize;
        assert_eq!(
            got.as_ref(),
            &expected[s..e],
            "get_ranges slot {} mismatch",
            req.slot
        );
    }

    // 12. get_bytes_capped (exact cap succeeds; cap < len returns ResponseTooLarge)
    let capped_ok = store
        .get_bytes_capped(existing_uri, expected.len())
        .await
        .expect("get_bytes_capped at exact size should succeed");
    assert_eq!(capped_ok.as_ref(), expected);

    let capped_err = store
        .get_bytes_capped(existing_uri, expected.len() - 1)
        .await
        .expect_err("get_bytes_capped below object size must fail");
    assert!(
        is_too_large_error(&capped_err),
        "expected size-limit error for get_bytes_capped, got {capped_err:?}"
    );

    // 13. Repeated reads (including via cloned store) return identical bytes
    let cloned = store.clone();
    assert_eq!(
        store.store_id(),
        cloned.store_id(),
        "store_id() must be preserved across Clone"
    );
    for round in 0..3 {
        let r1 = store
            .get_range(existing_uri, 0, total)
            .await
            .expect("repeated full read should succeed");
        let r2 = cloned
            .get_range(existing_uri, 17, 53)
            .await
            .expect("repeated cloned interior read should succeed");
        assert_eq!(
            r1.bytes.as_ref(),
            expected,
            "repeated full read round {round} drifted"
        );
        assert_eq!(
            r2.bytes.as_ref(),
            &expected[17..70],
            "repeated cloned interior read round {round} drifted"
        );
    }
}

/// Full shared [`ByteStore`] conformance harness covering existing-object reads and
/// missing-object error semantics.
async fn run_bytestore_conformance<S: ByteStore>(
    store: &S,
    existing_uri: &str,
    missing_uri: &str,
    expected: &[u8],
) {
    run_bytestore_existing_object_conformance(store, existing_uri, expected).await;

    // Missing object: get_range, get_suffix, and get_bytes_capped must fail with NotFound / 404.
    let missing_range = store
        .get_range(missing_uri, 0, 16)
        .await
        .expect_err("get_range(missing) must fail");
    assert!(
        is_not_found_error(&missing_range),
        "expected NotFound / 404 for get_range(missing), got {missing_range:?}"
    );

    let missing_suffix = store
        .get_suffix(missing_uri, 16)
        .await
        .expect_err("get_suffix(missing) must fail");
    assert!(
        is_not_found_error(&missing_suffix),
        "expected NotFound / 404 for get_suffix(missing), got {missing_suffix:?}"
    );

    let missing_capped = store
        .get_bytes_capped(missing_uri, 1024)
        .await
        .expect_err("get_bytes_capped(missing) must fail");
    assert!(
        is_not_found_error(&missing_capped),
        "expected NotFound / 404 for get_bytes_capped(missing), got {missing_capped:?}"
    );

    // Missing object get_size() must return Ok(None) uniformly across backends.
    assert_eq!(
        store
            .get_size(missing_uri)
            .await
            .expect("get_size(missing) should return Ok(None)"),
        None,
        "get_size(missing) must return Ok(None)"
    );
}

#[tokio::test]
async fn bytestore_conformance_memory_store() {
    let payload = sample_payload(4096);
    let store = MemoryByteStore::new();
    let existing = "mem://conformance-1021/object.bin";
    let missing = "mem://conformance-1021/does-not-exist.bin";
    store.insert(existing, payload.clone());

    assert_ne!(store.store_id(), 0, "MemoryByteStore must have non-zero ID");
    run_bytestore_conformance(&store, existing, missing, &payload).await;

    // Blanket impl `ByteStore for Arc<T>`
    let arc_store = Arc::new(store);
    run_bytestore_conformance(&arc_store, existing, missing, &payload).await;
}

#[tokio::test]
async fn bytestore_conformance_local_cog_store_path_and_file_uri() {
    let tmp = TempDir::new("bytestore_1021");
    let payload = sample_payload(4096);
    let existing_path = tmp.path().join("object.bin");
    let missing_path = tmp.path().join("missing.bin");
    std::fs::write(&existing_path, &payload).expect("write fixture file");

    let store = CogStore::builder().cache_mb(4).raw_cache_mb(2).build();
    assert_ne!(store.store_id(), 0, "CogStore must have non-zero ID");

    let existing_str = existing_path.to_str().expect("utf8 path");
    let missing_str = missing_path.to_str().expect("utf8 path");
    run_bytestore_conformance(&store, existing_str, missing_str, &payload).await;

    // Also verify `file://` URI scheme and `Arc<CogStore>` blanket impl
    let existing_uri = format!("file://{existing_str}");
    let missing_uri = format!("file://{missing_str}");
    let arc_store = Arc::new(store);
    run_bytestore_conformance(&arc_store, &existing_uri, &missing_uri, &payload).await;
}

#[tokio::test]
async fn bytestore_conformance_local_cog_source() {
    let tmp = TempDir::new("cogsource_1021");
    let payload = sample_payload(2048);
    let existing_path = tmp.path().join("single.bin");
    std::fs::write(&existing_path, &payload).expect("write fixture file");

    let source = CogSource::open_local(&existing_path).expect("open_local CogSource");
    let uri = existing_path.to_str().expect("utf8 path");
    // CogSource is bound to a single already-opened file, so run the existing-object suite.
    run_bytestore_existing_object_conformance(&source, uri, &payload).await;
}

#[tokio::test]
async fn bytestore_conformance_list_prefix_agrees_across_memory_and_local_cog_store() {
    let tmp = TempDir::new("list_prefix_1021");
    let sub = tmp.path().join("refs").join("branch.main");
    std::fs::create_dir_all(&sub).expect("create prefix subdir");

    let names = ["0003.json", "0001.json", "0002.json"];
    let mem = MemoryByteStore::new();
    let mem_prefix = "mem://repo/refs/branch.main";
    for name in names {
        std::fs::write(sub.join(name), b"{}").expect("write prefix item");
        mem.insert(format!("{mem_prefix}/{name}"), b"{}".as_slice());
    }

    let local = CogStore::builder().cache_mb(4).build();
    let local_prefix = sub.to_str().expect("utf8 subdir");

    let mem_all = mem
        .list_prefix(mem_prefix, 10)
        .await
        .expect("MemoryByteStore::list_prefix");
    let local_all = local
        .list_prefix(local_prefix, 10)
        .await
        .expect("CogStore::list_prefix");
    assert_eq!(mem_all, vec!["0001.json", "0002.json", "0003.json"]);
    assert_eq!(
        local_all, mem_all,
        "list_prefix must return identical sorted keys across MemoryByteStore and local CogStore"
    );

    let mem_capped = mem
        .list_prefix(mem_prefix, 2)
        .await
        .expect("MemoryByteStore::list_prefix capped");
    let local_capped = local
        .list_prefix(local_prefix, 2)
        .await
        .expect("CogStore::list_prefix capped");
    assert_eq!(mem_capped, vec!["0001.json", "0002.json"]);
    assert_eq!(
        local_capped, mem_capped,
        "list_prefix max_keys cap must agree across MemoryByteStore and local CogStore"
    );
}

#[tokio::test]
async fn bytestore_backend_discrepancies_are_documented() {
    let tmp = TempDir::new("bytestore_diff_1021");
    let payload = sample_payload(256);
    let existing_path = tmp.path().join("obj.bin");
    let missing_path = tmp.path().join("missing.bin");
    std::fs::write(&existing_path, &payload).expect("write fixture");

    let mem = MemoryByteStore::new();
    mem.insert("mem://obj.bin", payload.clone());
    let local = CogStore::builder().cache_mb(4).build();

    // Harmonized behavior 1: get_size(missing) returns Ok(None) across both MemoryByteStore
    // and local CogStore (matching remote HTTP/S3/GCS/Azure 404 semantics).
    assert_eq!(
        mem.get_size("mem://missing.bin")
            .await
            .expect("mem get_size(missing)"),
        None
    );
    assert_eq!(
        local
            .get_size(missing_path.to_str().expect("utf8 path"))
            .await
            .expect("local CogStore get_size(missing)"),
        None
    );

    // Remaining intentional discrepancy: zero-length get_range reports total_size=Some(len) on
    // MemoryByteStore, whereas CogStore/CogSource short-circuits start >= end with total_size=None.
    let mem_zero = mem
        .get_range("mem://obj.bin", 0, 0)
        .await
        .expect("mem zero-len");
    let local_zero = local
        .get_range(existing_path.to_str().expect("utf8 path"), 0, 0)
        .await
        .expect("local zero-len");
    assert_eq!(mem_zero.total_size, Some(payload.len() as u64));
    assert_eq!(local_zero.total_size, None);

    // Harmonized behavior 2: get_bytes_capped over limit returns IoError::ResponseTooLarge
    // uniformly across MemoryByteStore, CogSource, and local CogStore.
    let mem_too_big = mem
        .get_bytes_capped("mem://obj.bin", payload.len() - 1)
        .await
        .expect_err("mem too large");
    let local_too_big = local
        .get_bytes_capped(
            existing_path.to_str().expect("utf8 path"),
            payload.len() - 1,
        )
        .await
        .expect_err("local too large");
    assert!(matches!(
        mem_too_big.root(),
        IoError::ResponseTooLarge {
            limit,
            actual: Some(actual),
        } if *limit == payload.len() - 1 && *actual == payload.len() as u64
    ));
    assert!(matches!(
        local_too_big.root(),
        IoError::ResponseTooLarge {
            limit,
            actual: Some(actual),
        } if *limit == payload.len() - 1 && *actual == payload.len() as u64
    ));
}

#[tokio::test]
async fn bytestore_conformance_middleware_layers_and_full_stack() {
    let payload = sample_payload(4096);
    let existing = "mem://conformance-mw/object.bin";
    let missing = "mem://conformance-mw/does-not-exist.bin";

    let mem = MemoryByteStore::new();
    mem.insert(existing, payload.clone());

    let allowlist = UrlAllowlist::new(vec!["mem://conformance-mw/".into()], false);

    // Individual layers
    let allowlisted = mem.clone().with_allowlist(allowlist.clone());
    assert_ne!(allowlisted.store_id(), 0);
    run_bytestore_conformance(&allowlisted, existing, missing, &payload).await;

    let cached = mem.clone().with_cache(1024 * 1024);
    assert_ne!(cached.store_id(), 0);
    run_bytestore_conformance(&cached, existing, missing, &payload).await;

    let limited = mem.clone().with_limiter(OriginLimiterPool::new(2, 8));
    assert_ne!(limited.store_id(), 0);
    run_bytestore_conformance(&limited, existing, missing, &payload).await;

    let coalesced_imm = mem.clone().with_coalescing(CoalesceConfig::immediate());
    assert_ne!(coalesced_imm.store_id(), 0);
    run_bytestore_conformance(&coalesced_imm, existing, missing, &payload).await;

    let coalesced_win = mem
        .clone()
        .with_coalescing(CoalesceConfig::fixed(std::time::Duration::from_millis(2)));
    assert_ne!(coalesced_win.store_id(), 0);
    run_bytestore_conformance(&coalesced_win, existing, missing, &payload).await;

    let disk_dir = TempDir::new("disk_mw_1021");
    let disk_cache =
        DiskBlockCache::open(disk_dir.path(), 4 * 1024 * 1024).expect("open disk cache");
    let disk_cached = mem.clone().with_disk_cache(Arc::clone(&disk_cache));
    assert_ne!(disk_cached.store_id(), 0);
    run_bytestore_conformance(&disk_cached, existing, missing, &payload).await;
    disk_cached.flush();
    // Run a second pass over the warm disk cache to verify disk-hit metadata/total_size parity.
    run_bytestore_conformance(&disk_cached, existing, missing, &payload).await;

    // Full composed stack: Allowlist -> Cached -> DiskCached -> Coalesced -> Limited -> MemoryByteStore
    let full_disk_dir = TempDir::new("full_mw_1021");
    let full_disk_cache =
        DiskBlockCache::open(full_disk_dir.path(), 4 * 1024 * 1024).expect("open disk cache");
    let full_stack = mem
        .with_limiter(OriginLimiterPool::new(2, 8))
        .with_coalescing(CoalesceConfig::fixed(std::time::Duration::from_millis(2)))
        .with_disk_cache(full_disk_cache)
        .with_cache(1024 * 1024)
        .with_allowlist(allowlist);
    assert_ne!(full_stack.store_id(), 0);
    run_bytestore_conformance(&full_stack, existing, missing, &payload).await;
}
