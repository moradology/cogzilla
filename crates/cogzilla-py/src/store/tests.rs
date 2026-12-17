use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use super::*;

static NEXT_TMP_ID: AtomicU64 = AtomicU64::new(0);

/// Minimal RAII temp directory without external test dependencies.
struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let id = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("cogzilla_py_{prefix}_{pid}_{id}"));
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

fn block_on<F: Future>(fut: F) -> F::Output {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("tokio current_thread runtime")
        .block_on(fut)
}

/// Deterministic payload large enough to exercise multi-range coalescing, overlapping
/// slices, suffix reads, and capped-read limits without excessive I/O.
fn sample_payload(len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| ((i.wrapping_mul(31).wrapping_add(17)) & 0xff) as u8)
        .collect()
}

fn is_not_found_error(err: &IoError) -> bool {
    match err.root() {
        IoError::HttpStatus { status: 404, .. } => true,
        IoError::Fs(io_err) => io_err.kind() == std::io::ErrorKind::NotFound,
        _ => false,
    }
}

fn is_too_large_error(err: &IoError) -> bool {
    matches!(err.root(), IoError::ResponseTooLarge { .. })
}

fn is_source_changed_error(err: &IoError) -> bool {
    matches!(err.root(), IoError::SourceChanged { .. })
}

/// Shared [`ByteStore`] conformance harness exercised against both [`PyByteStore::Memory`]
/// and [`PyByteStore::Native`] (`Part of #1021`).
async fn run_py_bytestore_conformance(
    store: &PyByteStore,
    existing_uri: &str,
    missing_uri: &str,
    expected: &[u8],
) {
    let total = expected.len() as u64;
    assert!(
        expected.len() >= 128,
        "conformance payload must be at least 128 bytes"
    );

    // 1. store_id() is non-zero and preserved across Clone
    let cloned = store.clone();
    assert_ne!(
        store.store_id(),
        0,
        "PyByteStore::store_id() must forward non-zero ID from inner store"
    );
    assert_eq!(
        store.store_id(),
        cloned.store_id(),
        "store_id() must be preserved across Clone"
    );

    // 2. get_size() for existing & missing objects
    assert_eq!(
        store
            .get_size(existing_uri)
            .await
            .expect("get_size(existing) should succeed"),
        Some(total),
        "get_size() must equal expected.len()"
    );
    assert_eq!(
        store
            .get_size(missing_uri)
            .await
            .expect("get_size(missing) should return Ok(None)"),
        None,
        "get_size(missing) must return Ok(None)"
    );

    // 3. get_range: full range, interior slice, single-byte (first/mid/last), end-aligned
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

    let interior = store
        .get_range(existing_uri, 13, 77)
        .await
        .expect("interior get_range should succeed");
    assert_eq!(interior.bytes.as_ref(), &expected[13..90]);
    assert_eq!(interior.total_size, Some(total));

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

    let tail_off = expected.len() - 32;
    let end_aligned = store
        .get_range(existing_uri, tail_off as u64, 32)
        .await
        .expect("end-aligned get_range should succeed");
    assert_eq!(end_aligned.bytes.as_ref(), &expected[tail_off..]);

    // 4. get_range edge cases: zero-length, past-EOF clamping, at-EOF, well-past-EOF
    let zero = store
        .get_range(existing_uri, 10, 0)
        .await
        .expect("zero-length get_range should succeed");
    assert!(zero.bytes.is_empty(), "zero-length range must return empty");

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

    // 5. get_ranges: empty, single, multi (disjoint, overlapping, out-of-order, zero-length,
    //    and past-EOF clamping)
    let empty_batch = store
        .get_ranges(existing_uri, &[], 4)
        .await
        .expect("empty get_ranges should succeed");
    assert!(empty_batch.is_empty());

    let single_req = [TileByteReq {
        slot: 0,
        offset: 25,
        len: 37,
    }];
    let single_batch = store
        .get_ranges(existing_uri, &single_req, 2)
        .await
        .expect("single get_ranges should succeed");
    assert_eq!(single_batch.len(), 1);
    assert_eq!(single_batch[0].as_ref(), &expected[25..62]);

    let multi_reqs = [
        // Out-of-order tail slice
        TileByteReq {
            slot: 0,
            offset: (expected.len() - 16) as u64,
            len: 16,
        },
        // Overlapping pair (10..40 and 24..60)
        TileByteReq {
            slot: 1,
            offset: 10,
            len: 30,
        },
        TileByteReq {
            slot: 2,
            offset: 24,
            len: 36,
        },
        // Disjoint interior slice
        TileByteReq {
            slot: 3,
            offset: 512,
            len: 64,
        },
        // Zero-length slice
        TileByteReq {
            slot: 4,
            offset: 100,
            len: 0,
        },
        // Past-EOF clamped slice (starts 9 bytes before EOF, requests 64 bytes)
        TileByteReq {
            slot: 5,
            offset: (expected.len() - 9) as u64,
            len: 64,
        },
        // Starting at/past EOF
        TileByteReq {
            slot: 6,
            offset: total + 10,
            len: 16,
        },
        // Start of object (out-of-order)
        TileByteReq {
            slot: 7,
            offset: 0,
            len: 8,
        },
    ];
    let multi_batch = store
        .get_ranges(existing_uri, &multi_reqs, 2)
        .await
        .expect("multi get_ranges should succeed");
    assert_eq!(multi_batch.len(), multi_reqs.len());
    for (req, got) in multi_reqs.iter().zip(&multi_batch) {
        let start = (req.offset as usize).min(expected.len());
        let end = start.saturating_add(req.len as usize).min(expected.len());
        assert_eq!(
            got.as_ref(),
            &expected[start..end],
            "get_ranges slot {} (offset={}, len={}) mismatch",
            req.slot,
            req.offset,
            req.len
        );
    }

    // 6. get_suffix: partial, larger-than-object clamped, zero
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

    // 7. get_range_validated & get_ranges_validated: None, matching, and mismatched validator
    let validated_none = store
        .get_range_validated(existing_uri, 20, 40, None)
        .await
        .expect("get_range_validated(None) should succeed");
    assert_eq!(validated_none.bytes.as_ref(), &expected[20..60]);

    let matching_validator = RemoteValidator::from_response(&full)
        .expect("both MemoryByteStore and local CogStore should return an ETag validator");
    let stale_validator = RemoteValidator {
        etag: Some("\"stale-validator-1021\"".to_string()),
        last_modified: None,
    };

    let validated_ok = store
        .get_range_validated(existing_uri, 20, 40, Some(&matching_validator))
        .await
        .expect("get_range_validated with matching validator should succeed");
    assert_eq!(validated_ok.bytes.as_ref(), &expected[20..60]);

    let validated_err = store
        .get_range_validated(existing_uri, 20, 40, Some(&stale_validator))
        .await
        .expect_err("get_range_validated with mismatched validator must fail");
    assert!(
        is_source_changed_error(&validated_err),
        "expected IoError::SourceChanged, got {validated_err:?}"
    );

    let val_reqs = [
        TileByteReq {
            slot: 0,
            offset: 64,
            len: 32,
        },
        TileByteReq {
            slot: 1,
            offset: 4,
            len: 20,
        },
        TileByteReq {
            slot: 2,
            offset: 16,
            len: 24,
        },
    ];
    let ranges_val_none = store
        .get_ranges_validated(existing_uri, &val_reqs, 2, None)
        .await
        .expect("get_ranges_validated(None) should succeed");
    let ranges_val_ok = store
        .get_ranges_validated(existing_uri, &val_reqs, 2, Some(&matching_validator))
        .await
        .expect("get_ranges_validated with matching validator should succeed");
    assert_eq!(ranges_val_none, ranges_val_ok);
    for (req, got) in val_reqs.iter().zip(&ranges_val_ok) {
        let s = req.offset as usize;
        let e = s + req.len as usize;
        assert_eq!(got.as_ref(), &expected[s..e]);
    }

    let ranges_val_err = store
        .get_ranges_validated(existing_uri, &val_reqs, 2, Some(&stale_validator))
        .await
        .expect_err("get_ranges_validated with mismatched validator must fail");
    assert!(
        is_source_changed_error(&ranges_val_err),
        "expected IoError::SourceChanged for get_ranges_validated, got {ranges_val_err:?}"
    );

    // 8. get_bytes_capped: exact cap succeeds, cap < len returns ResponseTooLarge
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
        "expected IoError::ResponseTooLarge, got {capped_err:?}"
    );

    // 9. Missing object error semantics across all read methods
    let missing_range = store
        .get_range(missing_uri, 0, 16)
        .await
        .expect_err("get_range(missing) must fail");
    assert!(
        is_not_found_error(&missing_range),
        "expected NotFound/404 for get_range(missing), got {missing_range:?}"
    );

    let missing_ranges = store
        .get_ranges(
            missing_uri,
            &[TileByteReq {
                slot: 0,
                offset: 0,
                len: 16,
            }],
            2,
        )
        .await
        .expect_err("get_ranges(missing) must fail");
    assert!(
        is_not_found_error(&missing_ranges),
        "expected NotFound/404 for get_ranges(missing), got {missing_ranges:?}"
    );

    let missing_suffix = store
        .get_suffix(missing_uri, 16)
        .await
        .expect_err("get_suffix(missing) must fail");
    assert!(
        is_not_found_error(&missing_suffix),
        "expected NotFound/404 for get_suffix(missing), got {missing_suffix:?}"
    );

    let missing_capped = store
        .get_bytes_capped(missing_uri, 1024)
        .await
        .expect_err("get_bytes_capped(missing) must fail");
    assert!(
        is_not_found_error(&missing_capped),
        "expected NotFound/404 for get_bytes_capped(missing), got {missing_capped:?}"
    );

    // 10. Repeated reads across Clone return identical bytes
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
            "round {round} full read drifted"
        );
        assert_eq!(
            r2.bytes.as_ref(),
            &expected[17..70],
            "round {round} cloned read drifted"
        );
    }
}

/// Shared [`ByteStore`] hook and [`CogBlockStore`] forwarding conformance harness for
/// [`PyByteStore`].
async fn run_py_zarr_and_block_store_conformance(
    store: &PyByteStore,
    existing_uri: &str,
    missing_uri: &str,
    expected: &[u8],
    expect_native: bool,
) {
    let total = expected.len() as u64;

    // CogBlockStore metadata & missing-object forwarding
    assert_eq!(store.caches_opened_cogs(), expect_native);
    let missing_cog = store
        .open_cog(missing_uri, 1)
        .await
        .expect_err("open_cog(missing) must fail");
    assert!(
        is_not_found_error(&missing_cog),
        "expected NotFound/404 for open_cog(missing), got {missing_cog:?}"
    );

    // ByteStore optional-hook forwarding
    assert_eq!(store.is_local_fs(), expect_native);
    assert!(store.max_open_uris() > 0);
    if !expect_native {
        assert_eq!(store.remote_cache_ttl(), Duration::ZERO);
        assert_eq!(store.head_validator(existing_uri).await, None);
    }

    assert_eq!(
        store
            .get_size(existing_uri)
            .await
            .expect("get_size(existing)"),
        Some(total)
    );
    assert_eq!(
        store
            .get_size(missing_uri)
            .await
            .expect("get_size(missing)"),
        None
    );
}

#[test]
fn py_byte_store_memory_roundtrip() {
    let payload = Bytes::from_static(b"hello cogzilla-py zero-copy store");
    let store = PyByteStore::from_memory_bytes("memory://test.tif", payload.clone());
    block_on(async move {
        assert_eq!(
            store.get_size("memory://test.tif").await.unwrap(),
            Some(payload.len() as u64)
        );
        let range = store.get_range("memory://test.tif", 6, 8).await.unwrap();
        assert_eq!(&range.bytes[..], b"cogzilla");
        let full = store
            .get_bytes_capped("memory://test.tif", 1024)
            .await
            .unwrap();
        assert_eq!(full, payload);
    });
}

#[test]
fn py_byte_store_native_constructs() {
    let cog_store = Arc::new(CogStore::new(16 * 1024 * 1024));
    let store = PyByteStore::Native(Arc::clone(&cog_store));
    assert!(matches!(store, PyByteStore::Native(_)));
}

#[test]
fn py_byte_store_memory_conformance() {
    let payload = sample_payload(4096);
    let existing = "memory://conformance-1021/object.bin";
    let missing = "memory://conformance-1021/missing.bin";

    // 1. Constructed via PyByteStore::from_memory_bytes
    let from_bytes = PyByteStore::from_memory_bytes(existing, Bytes::from(payload.clone()));
    assert!(!matches!(from_bytes, PyByteStore::Native(_)));

    // 2. Constructed directly from MemoryByteStore
    let mem = MemoryByteStore::new();
    mem.insert(existing, payload.clone());
    let expected_mem_id = mem.store_id();
    let from_mem = PyByteStore::Memory(mem);
    assert_eq!(from_mem.store_id(), expected_mem_id);
    assert_ne!(
        from_bytes.store_id(),
        from_mem.store_id(),
        "distinct PyByteStore::Memory instances must have distinct store_ids"
    );

    block_on(async move {
        run_py_bytestore_conformance(&from_bytes, existing, missing, &payload).await;
        run_py_zarr_and_block_store_conformance(&from_bytes, existing, missing, &payload, false)
            .await;

        run_py_bytestore_conformance(&from_mem, existing, missing, &payload).await;
        run_py_zarr_and_block_store_conformance(&from_mem, existing, missing, &payload, false)
            .await;
    });
}

#[test]
fn py_byte_store_native_conformance() {
    let tmp = TempDir::new("bytestore_1021");
    let payload = sample_payload(4096);
    let existing_path = tmp.path().join("object.bin");
    let missing_path = tmp.path().join("missing.bin");
    std::fs::write(&existing_path, &payload).expect("write fixture file");

    let cog_store = Arc::new(CogStore::builder().cache_mb(4).raw_cache_mb(2).build());
    let other_cog_store = Arc::new(CogStore::builder().cache_mb(4).build());
    let store = PyByteStore::Native(Arc::clone(&cog_store));
    let other = PyByteStore::Native(other_cog_store);
    assert!(matches!(store, PyByteStore::Native(_)));
    assert_eq!(store.store_id(), cog_store.store_id());
    assert_ne!(
        store.store_id(),
        other.store_id(),
        "distinct PyByteStore::Native instances must have distinct store_ids"
    );
    assert_eq!(store.remote_cache_ttl(), cog_store.remote_cache_ttl());

    let existing_str = existing_path.to_str().expect("utf8 path").to_string();
    let missing_str = missing_path.to_str().expect("utf8 path").to_string();
    let existing_uri = format!("file://{existing_str}");
    let missing_uri = format!("file://{missing_str}");

    block_on(async move {
        // Plain filesystem path
        run_py_bytestore_conformance(&store, &existing_str, &missing_str, &payload).await;
        run_py_zarr_and_block_store_conformance(
            &store,
            &existing_str,
            &missing_str,
            &payload,
            true,
        )
        .await;

        // file:// URI
        run_py_bytestore_conformance(&store, &existing_uri, &missing_uri, &payload).await;
        run_py_zarr_and_block_store_conformance(
            &store,
            &existing_uri,
            &missing_uri,
            &payload,
            true,
        )
        .await;
    });
}

#[test]
fn py_byte_store_list_prefix_agrees_across_memory_and_native() {
    let tmp = TempDir::new("list_prefix_1021");
    let sub = tmp.path().join("refs").join("branch.main");
    std::fs::create_dir_all(&sub).expect("create prefix subdir");

    let names = ["0003.json", "0001.json", "0002.json"];
    let mem = MemoryByteStore::new();
    let mem_prefix = "memory://repo/refs/branch.main";
    for name in names {
        std::fs::write(sub.join(name), b"{}").expect("write prefix item");
        mem.insert(format!("{mem_prefix}/{name}"), b"{}".as_slice());
    }

    let py_mem = PyByteStore::Memory(mem);
    let py_native = PyByteStore::Native(Arc::new(CogStore::builder().cache_mb(4).build()));
    let local_prefix = sub.to_str().expect("utf8 subdir").to_string();

    block_on(async move {
        let mem_all = py_mem
            .list_prefix(mem_prefix, 10)
            .await
            .expect("PyByteStore::Memory::list_prefix");
        let native_all = py_native
            .list_prefix(&local_prefix, 10)
            .await
            .expect("PyByteStore::Native::list_prefix");
        assert_eq!(mem_all, vec!["0001.json", "0002.json", "0003.json"]);
        assert_eq!(
            native_all, mem_all,
            "list_prefix must agree across PyByteStore::Memory and PyByteStore::Native"
        );

        let mem_capped = py_mem
            .list_prefix(mem_prefix, 2)
            .await
            .expect("PyByteStore::Memory::list_prefix capped");
        let native_capped = py_native
            .list_prefix(&local_prefix, 2)
            .await
            .expect("PyByteStore::Native::list_prefix capped");
        assert_eq!(mem_capped, vec!["0001.json", "0002.json"]);
        assert_eq!(native_capped, mem_capped);
    });
}

#[test]
fn py_byte_store_memory_validator_detects_mutation() {
    let uri = "memory://conformance-1021/mutable.bin";
    let v1 = sample_payload(512);
    let v2: Vec<u8> = sample_payload(512).into_iter().map(|b| b ^ 0x5a).collect();

    let mem = MemoryByteStore::new();
    mem.insert(uri, v1.clone());
    let store = PyByteStore::Memory(mem.clone());

    block_on(async move {
        let resp1 = store.get_range(uri, 0, 64).await.expect("initial read");
        let val1 = RemoteValidator::from_response(&resp1).expect("v1 validator");

        // Mutate underlying entry -> ETag changes
        mem.insert(uri, v2.clone());

        let reqs = [
            TileByteReq {
                slot: 0,
                offset: 0,
                len: 32,
            },
            TileByteReq {
                slot: 1,
                offset: 64,
                len: 48,
            },
        ];
        let err_single = store
            .get_range_validated(uri, 0, 32, Some(&val1))
            .await
            .expect_err("stale validator must fail get_range_validated after mutation");
        assert!(is_source_changed_error(&err_single));

        let err_multi = store
            .get_ranges_validated(uri, &reqs, 2, Some(&val1))
            .await
            .expect_err("stale validator must fail get_ranges_validated after mutation");
        assert!(is_source_changed_error(&err_multi));

        // Re-pinning with the new validator succeeds with v2 bytes
        let resp2 = store.get_range(uri, 0, 32).await.expect("re-read v2");
        let val2 = RemoteValidator::from_response(&resp2).expect("v2 validator");
        assert_ne!(val1, val2);
        let ok_multi = store
            .get_ranges_validated(uri, &reqs, 2, Some(&val2))
            .await
            .expect("fresh validator must succeed");
        assert_eq!(ok_multi[0].as_ref(), &v2[0..32]);
        assert_eq!(ok_multi[1].as_ref(), &v2[64..112]);
    });
}

/// Build a minimal uncompressed single-band uint8 EPSG:4326 GeoTIFF covering `[0, 0, w, h]`.
fn make_minimal_geotiff(width: u32, height: u32, fill: u8) -> Vec<u8> {
    cogzilla_tiff::fixture::GeoTiffBuilder::new(width, height)
        .bounds([0.0, 0.0, width as f64, height as f64])
        .build_u8_planes(&[vec![fill; (width * height) as usize]])
}

/// Regression test for #1996: `PyByteStore::Native::with_nodata` must forward to
/// `CogStore::with_nodata` so the open local file handle and view memoization are preserved.
///
/// Failure mode without the fix: opening local TIFF A, atomically replacing its path on disk
/// with same-layout TIFF B, calling `with_nodata`, and reading a cold block would reopen the
/// path on disk and read TIFF B's pixels using TIFF A's offsets.
#[test]
fn py_byte_store_native_with_nodata_preserves_open_file_handle_after_atomic_replace() {
    let tmp = TempDir::new("with_nodata_1996");
    let path_a = tmp.path().join("scene.tif");
    let path_b = tmp.path().join("scene_replacement.tif");

    let tif_a = make_minimal_geotiff(16, 16, 42);
    let tif_b = make_minimal_geotiff(16, 16, 99);
    assert_eq!(tif_a.len(), tif_b.len(), "TIFF A and B must share layout");
    std::fs::write(&path_a, &tif_a).expect("write TIFF A");
    std::fs::write(&path_b, &tif_b).expect("write TIFF B");

    let cog_store = Arc::new(CogStore::builder().cache_mb(4).raw_cache_mb(2).build());
    let store = PyByteStore::Native(cog_store);
    let uri = path_a.to_str().expect("utf8 path").to_string();
    let cache = Arc::new(SingleflightBlockCache::new(1024 * 1024));
    let raw_cache = Arc::new(RawBlockCache::new(1024 * 1024));

    block_on(async move {
        // 1. Open TIFF A (header/IFD only; block 0 is still cold).
        let cog = store.open_cog(&uri, 1).await.expect("open TIFF A");

        // 2. Atomically replace `scene.tif` on disk with same-layout TIFF B (pixel value 99).
        std::fs::rename(&path_b, &path_a).expect("atomic rename B over A");

        // 3. Create a nodata view via `PyByteStore::with_nodata` and verify memoization.
        let view1 = store.with_nodata(&cog, Some(255.0));
        let view2 = store.with_nodata(&cog, Some(255.0));
        assert!(
            Arc::ptr_eq(&view1, &view2),
            "PyByteStore::Native::with_nodata must memoize views via CogStore::with_nodata"
        );
        assert_eq!(view1.index.nodata_f64, Some(255.0));

        // 4. Read the cold block through `view1`: must read TIFF A's bytes (42) from the
        //    preserved open handle, NOT TIFF B's bytes (99) from the replaced path.
        let blocks = store
            .get_blocks(&cache, &raw_cache, &view1, 0, &[Some(0)])
            .await
            .expect("read cold block from nodata view");
        let tile = blocks[0].as_ref().expect("block 0 present");
        let sample = tile.bands[0].data.sample(0).expect("pixel 0 present");
        assert!(sample.valid, "pixel 42 should be valid with nodata=255");
        assert_eq!(
            tile.bands[0].data.get_f64(0),
            42.0,
            "cold block read via nodata view must read TIFF A's preserved open handle (42), not replaced TIFF B (99)"
        );
    });
}

#[test]
fn py_byte_store_memory_with_nodata_overrides_nodata() {
    let uri = "memory://with_nodata_1996/scene.tif";
    let tif = make_minimal_geotiff(16, 16, 42);
    let store = PyByteStore::from_memory_bytes(uri, Bytes::from(tif));
    let cache = Arc::new(SingleflightBlockCache::new(1024 * 1024));
    let raw_cache = Arc::new(RawBlockCache::new(1024 * 1024));

    block_on(async move {
        let cog = store.open_cog(uri, 1).await.expect("open memory TIFF");
        let view = store.with_nodata(&cog, Some(42.0));
        assert_eq!(view.index.nodata_f64, Some(42.0));

        let blocks = store
            .get_blocks(&cache, &raw_cache, &view, 0, &[Some(0)])
            .await
            .expect("read block from memory nodata view");
        let tile = blocks[0].as_ref().expect("block 0 present");
        let sample = tile.bands[0].data.sample(0).expect("pixel 0 present");
        assert!(
            !sample.valid,
            "pixel 42 must be marked invalid when nodata override is 42.0"
        );
    });
}

/// Shared empty-object (0-byte) conformance harness exercised against both
/// [`PyByteStore::Memory`] and [`PyByteStore::Native`].
async fn run_py_bytestore_empty_object_conformance(store: &PyByteStore, empty_uri: &str) {
    assert_eq!(
        store
            .get_size(empty_uri)
            .await
            .expect("get_size(empty) should succeed"),
        Some(0),
        "empty object get_size() must be Some(0)"
    );

    let zero = store
        .get_range(empty_uri, 0, 0)
        .await
        .expect("get_range(empty, 0, 0) should succeed");
    assert!(zero.bytes.is_empty());

    let short = store
        .get_range(empty_uri, 0, 64)
        .await
        .expect("get_range(empty, 0, 64) should return short empty read");
    assert!(short.bytes.is_empty());

    let past = store
        .get_range(empty_uri, 16, 32)
        .await
        .expect("get_range(empty, 16, 32) past EOF should return empty");
    assert!(past.bytes.is_empty());

    let batch = store
        .get_ranges(
            empty_uri,
            &[
                TileByteReq {
                    slot: 0,
                    offset: 0,
                    len: 0,
                },
                TileByteReq {
                    slot: 1,
                    offset: 0,
                    len: 32,
                },
                TileByteReq {
                    slot: 2,
                    offset: 8,
                    len: 16,
                },
            ],
            2,
        )
        .await
        .expect("get_ranges(empty) should succeed");
    assert_eq!(batch.len(), 3);
    assert!(batch.iter().all(|b| b.is_empty()));

    let suf0 = store
        .get_suffix(empty_uri, 0)
        .await
        .expect("get_suffix(empty, 0) should succeed");
    if let Some(suf0) = suf0 {
        assert!(suf0.bytes.is_empty());
        assert_eq!(suf0.total_size, Some(0));
    }

    let suf16 = store
        .get_suffix(empty_uri, 16)
        .await
        .expect("get_suffix(empty, 16) should succeed")
        .expect("both MemoryByteStore and local CogStore return Some for get_suffix(empty, 16)");
    assert!(suf16.bytes.is_empty());
    assert_eq!(suf16.total_size, Some(0));

    let capped0 = store
        .get_bytes_capped(empty_uri, 0)
        .await
        .expect("get_bytes_capped(empty, 0) should succeed");
    assert!(capped0.is_empty());

    let capped16 = store
        .get_bytes_capped(empty_uri, 16)
        .await
        .expect("get_bytes_capped(empty, 16) should succeed");
    assert!(capped16.is_empty());
}

#[test]
fn py_byte_store_empty_object_conformance() {
    let tmp = TempDir::new("empty_object_1021");
    let empty_path = tmp.path().join("empty.bin");
    std::fs::write(&empty_path, []).expect("write empty file");

    let mem_uri = "memory://conformance-1021/empty.bin";
    let py_mem = PyByteStore::from_memory_bytes(mem_uri, Bytes::new());
    let py_native = PyByteStore::Native(Arc::new(CogStore::builder().cache_mb(4).build()));

    let path_str = empty_path.to_str().expect("utf8 path").to_string();
    let file_uri = format!("file://{path_str}");

    block_on(async move {
        run_py_bytestore_empty_object_conformance(&py_mem, mem_uri).await;
        run_py_bytestore_empty_object_conformance(&py_native, &path_str).await;
        run_py_bytestore_empty_object_conformance(&py_native, &file_uri).await;
    });
}

#[test]
fn tiler_context_with_py_native_store_shares_caches_and_execution_resources() {
    let tmp = TempDir::new("py_native_shared_cache_p8_6");
    let tif_path = tmp.path().join("scene.tif");
    std::fs::write(&tif_path, make_minimal_geotiff(16, 16, 42)).expect("write fixture tif");
    let uri = tif_path.to_str().expect("utf8 path").to_string();

    let cog_store = Arc::new(CogStore::builder().cache_mb(4).raw_cache_mb(2).build());
    let tiler = Arc::new(cogzilla_tiler::TilerContext::new(
        PyByteStore::Native(Arc::clone(&cog_store)),
        0,
    ));

    // Pointer-identity checks: TilerContext<PyByteStore::Native> must share the exact same
    // SingleflightBlockCache, RawBlockCache, heavy_lane_sem, and working_mem as CogStore.
    assert!(
        Arc::ptr_eq(&tiler.block_cache, &cog_store.cache),
        "TilerContext<PyByteStore::Native> must share CogStore's decoded block cache"
    );
    assert!(
        Arc::ptr_eq(&tiler.raw_block_cache, &cog_store.raw_cache),
        "TilerContext<PyByteStore::Native> must share CogStore's raw block cache"
    );
    let (cog_heavy_sem, cog_working_mem, cog_working_mem_configured) = cog_store
        .native_execution_resources()
        .expect("CogStore native_execution_resources");
    let (py_heavy_sem, py_working_mem, py_working_mem_configured) = tiler
        .store
        .native_execution_resources()
        .expect("PyByteStore::Native must delegate native_execution_resources");
    assert!(
        Arc::ptr_eq(&py_heavy_sem, &cog_heavy_sem),
        "PyByteStore::Native must share CogStore's heavy_cpu_sem"
    );
    assert!(
        Arc::ptr_eq(&py_working_mem, &cog_working_mem),
        "PyByteStore::Native must share CogStore's working_mem budget"
    );
    assert!(
        Arc::ptr_eq(&tiler.working_mem, &cog_working_mem),
        "TilerContext<PyByteStore::Native> must adopt CogStore's working_mem budget"
    );
    assert_eq!(py_working_mem_configured, cog_working_mem_configured);

    // End-to-end read -> cache_stats -> clear -> miss proof: Python must not measure or clear
    // an idle cache pair while CogStore populates a separate one.
    block_on(async move {
        let cog = tiler.open_cog(&uri).await.expect("open COG");
        let first = tiler
            .store
            .get_blocks(
                &tiler.block_cache,
                &tiler.raw_block_cache,
                &cog,
                0,
                &[Some(0)],
            )
            .await
            .expect("first block read");
        assert!(first[0].is_some());

        let stats_after_first = tiler.cache_stats();
        assert!(stats_after_first.block_cache_ready_bytes > 0);
        assert_eq!(stats_after_first.block_cache_misses, 1);
        assert_eq!(stats_after_first.block_cache_hits, 0);
        assert_eq!(
            cog_store.cache.exact_ready_bytes(),
            stats_after_first.block_cache_ready_bytes
        );

        let second = tiler
            .store
            .get_blocks(
                &tiler.block_cache,
                &tiler.raw_block_cache,
                &cog,
                0,
                &[Some(0)],
            )
            .await
            .expect("second block read (hit)");
        assert!(second[0].is_some());
        assert_eq!(tiler.cache_stats().block_cache_hits, 1);
        assert_eq!(
            cog_store
                .cache
                .hits
                .load(std::sync::atomic::Ordering::Relaxed),
            1
        );

        tiler.clear_block_caches();
        assert_eq!(tiler.cache_stats().block_cache_ready_bytes, 0);
        assert_eq!(cog_store.cache.exact_ready_bytes(), 0);

        let third = tiler
            .store
            .get_blocks(
                &tiler.block_cache,
                &tiler.raw_block_cache,
                &cog,
                0,
                &[Some(0)],
            )
            .await
            .expect("third block read (miss after clear)");
        assert!(third[0].is_some());
        assert_eq!(tiler.cache_stats().block_cache_misses, 2);
        assert_eq!(
            cog_store
                .cache
                .misses
                .load(std::sync::atomic::Ordering::Relaxed),
            2
        );
    });
}
