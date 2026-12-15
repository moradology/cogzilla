//! [`ByteStore`] trait conformance test suite for [`WasmByteStore`] (`Part of #1021`).
//!
//! Exercises the full `ByteStore` contract against `WasmByteStore` on both its simulated
//! remote layer (`insert_remote`, backed by `MemoryByteStore`) and its `local://` in-memory
//! overlay (`register_local` / `remove_local` / `clear_local`), as well as `Arc<WasmByteStore>`:
//! - `get_range` and `get_ranges` (single, disjoint, adjacent, overlapping, out-of-order,
//!   empty slice, full-object, zero-length, wide-gap multi-span)
//! - `get_suffix` (partial, exact length, larger-than-object clamped, zero)
//! - `get_size`, `RangeResponse::total_size`, and response validators (`etag`, `last_modified`)
//! - Missing object (`404` / `Ok(None)`) semantics
//! - Out-of-bounds / past-EOF clamping and `get_bytes_capped` limits matching `MemoryByteStore`
//! - `get_range_validated` and `get_ranges_validated` with matching vs mismatched/switched
//!   validators (`IoError::SourceChanged`)
//! - Distinct URI isolation, mid-session replacement, local overlay shadowing, `Clone` sharing,
//!   and telemetry invariants

#![cfg(not(target_arch = "wasm32"))]

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_tiler::{ByteStore, IoError, MemoryByteStore, RemoteValidator, TileByteReq};
use cogzilla_wasm::WasmByteStore;

/// Deterministic payload large enough to exercise multi-range coalescing, interior slices,
/// suffix reads, and capped-read limits.
fn sample_payload(len: usize, seed: usize) -> Vec<u8> {
    (0..len)
        .map(|i| ((i.wrapping_mul(31).wrapping_add(seed)) & 0xff) as u8)
        .collect()
}

fn is_not_found_error(err: &IoError) -> bool {
    matches!(err.root(), IoError::HttpStatus { status: 404, .. })
}

fn is_source_changed_error(err: &IoError) -> bool {
    matches!(err.root(), IoError::SourceChanged { .. })
}

fn is_too_large_error(err: &IoError, expected_limit: usize, expected_actual: u64) -> bool {
    matches!(
        err.root(),
        IoError::ResponseTooLarge {
            limit,
            actual: Some(actual),
        } if *limit == expected_limit && *actual == expected_actual
    )
}

/// Shared conformance harness exercising all existing-object `ByteStore` contract invariants.
async fn run_existing_object_conformance<S: ByteStore>(
    store: &S,
    existing_uri: &str,
    expected: &[u8],
) {
    let total = expected.len() as u64;
    assert!(
        expected.len() >= 256,
        "conformance payload must be at least 256 bytes"
    );

    // 1. get_size() matches expected.len()
    let size = store
        .get_size(existing_uri)
        .await
        .expect("get_size(existing) should succeed");
    assert_eq!(size, Some(total), "get_size() must equal expected.len()");

    // 2. Full-object read (0..len)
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
        assert_eq!(one.total_size, Some(total));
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
    assert_eq!(end_aligned.total_size, Some(total));

    // 6. Zero-length reads (at start, interior, EOF, and past EOF)
    for &off in &[0u64, 10, total, total + 50] {
        let zero = store
            .get_range(existing_uri, off, 0)
            .await
            .expect("zero-length get_range should succeed");
        assert!(
            zero.bytes.is_empty(),
            "zero-length range at offset {off} must return empty bytes"
        );
        assert_eq!(zero.total_size, Some(total));
    }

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
    assert_eq!(clamped.total_size, Some(total));

    // 8. Past-EOF reads (at exact EOF, well past EOF, and near u64::MAX without overflow)
    for &(off, len) in &[(total, 16u64), (total + 100, 32), (u64::MAX - 4, 4)] {
        let past = store
            .get_range(existing_uri, off, len)
            .await
            .expect("past-EOF get_range should succeed");
        assert!(
            past.bytes.is_empty(),
            "past-EOF read ({off}, {len}) must return empty bytes"
        );
        assert_eq!(past.total_size, Some(total));
    }

    assert!(matches!(
        store.get_range(existing_uri, u64::MAX - 4, 16).await,
        Err(err) if matches!(err.root(), IoError::InvalidUri(_))
    ));

    // 9. get_range_validated with None and empty validator agrees with get_range
    let validated_none = store
        .get_range_validated(existing_uri, 20, 40, None)
        .await
        .expect("get_range_validated(None) should succeed");
    assert_eq!(validated_none.bytes.as_ref(), &expected[20..60]);

    let empty_val = RemoteValidator::default();
    let validated_empty = store
        .get_range_validated(existing_uri, 20, 40, Some(&empty_val))
        .await
        .expect("get_range_validated(empty) should succeed");
    assert_eq!(validated_empty.bytes.as_ref(), &expected[20..60]);

    // 10. get_suffix (partial, single-byte, exact object size, larger-than-object clamped, zero)
    let suffix = store
        .get_suffix(existing_uri, 24)
        .await
        .expect("get_suffix(24) should succeed")
        .expect("WasmByteStore must return Some for get_suffix");
    assert_eq!(suffix.bytes.as_ref(), &expected[expected.len() - 24..]);
    assert_eq!(suffix.total_size, Some(total));

    let suffix_one = store
        .get_suffix(existing_uri, 1)
        .await
        .expect("get_suffix(1) should succeed")
        .expect("WasmByteStore must return Some for get_suffix(1)");
    assert_eq!(suffix_one.bytes.as_ref(), &expected[expected.len() - 1..]);
    assert_eq!(suffix_one.total_size, Some(total));

    let suffix_exact = store
        .get_suffix(existing_uri, total)
        .await
        .expect("get_suffix(total) should succeed")
        .expect("WasmByteStore must return Some for get_suffix(total)");
    assert_eq!(suffix_exact.bytes.as_ref(), expected);
    assert_eq!(suffix_exact.total_size, Some(total));

    let suffix_clamped = store
        .get_suffix(existing_uri, total + 64)
        .await
        .expect("clamped get_suffix should succeed")
        .expect("WasmByteStore must return Some for clamped get_suffix");
    assert_eq!(suffix_clamped.bytes.as_ref(), expected);
    assert_eq!(suffix_clamped.total_size, Some(total));

    let suffix_zero = store
        .get_suffix(existing_uri, 0)
        .await
        .expect("get_suffix(0) should succeed")
        .expect("WasmByteStore must return Some for get_suffix(0)");
    assert!(
        suffix_zero.bytes.is_empty(),
        "get_suffix(0) must return empty bytes"
    );
    assert_eq!(suffix_zero.total_size, Some(total));

    // 11. get_ranges: empty batch
    let empty_batch = store
        .get_ranges(existing_uri, &[], 4)
        .await
        .expect("empty get_ranges should succeed");
    assert!(empty_batch.is_empty());

    // 12. get_ranges: single range
    let single_req = [TileByteReq {
        slot: 0,
        offset: 42,
        len: 30,
    }];
    let single_batch = store
        .get_ranges(existing_uri, &single_req, 1)
        .await
        .expect("single-item get_ranges should succeed");
    assert_eq!(single_batch.len(), 1);
    assert_eq!(single_batch[0].as_ref(), &expected[42..72]);

    // 13. get_ranges: disjoint, adjacent, overlapping, identical, nested, zero-length, and
    //     out-of-order ranges (output order must match input order)
    let mixed_reqs = [
        // Out-of-order near end
        TileByteReq {
            slot: 0,
            offset: (expected.len() - 16) as u64,
            len: 16,
        },
        // Adjacent pair: [10..26) and [26..42)
        TileByteReq {
            slot: 1,
            offset: 10,
            len: 16,
        },
        TileByteReq {
            slot: 2,
            offset: 26,
            len: 16,
        },
        // Overlapping with [10..26) and [26..42): [18..34)
        TileByteReq {
            slot: 3,
            offset: 18,
            len: 16,
        },
        // Duplicate identical range [18..34)
        TileByteReq {
            slot: 4,
            offset: 18,
            len: 16,
        },
        // Nested strictly inside [18..34): [20..25)
        TileByteReq {
            slot: 5,
            offset: 20,
            len: 5,
        },
        // Zero-length interior range
        TileByteReq {
            slot: 6,
            offset: 50,
            len: 0,
        },
        // Disjoint range at offset 0
        TileByteReq {
            slot: 7,
            offset: 0,
            len: 8,
        },
        // Clamped past-EOF range
        TileByteReq {
            slot: 8,
            offset: (expected.len() - 5) as u64,
            len: 32,
        },
        // Past-EOF range
        TileByteReq {
            slot: 9,
            offset: total + 20,
            len: 10,
        },
    ];
    for max_concurrency in [0usize, 1, 2, 8] {
        let batch = store
            .get_ranges(existing_uri, &mixed_reqs, max_concurrency)
            .await
            .expect("mixed get_ranges should succeed");
        assert_eq!(batch.len(), mixed_reqs.len());
        for (req, got) in mixed_reqs.iter().zip(&batch) {
            let s = (req.offset as usize).min(expected.len());
            let e = s.saturating_add(req.len as usize).min(expected.len());
            assert_eq!(
                got.as_ref(),
                &expected[s..e],
                "get_ranges slot {} (concurrency={max_concurrency}) mismatch",
                req.slot
            );
        }
    }

    // 14. get_ranges: full-object read in a single batch item
    let full_batch = store
        .get_ranges(
            existing_uri,
            &[TileByteReq {
                slot: 0,
                offset: 0,
                len: expected.len() as u32,
            }],
            2,
        )
        .await
        .expect("full-object get_ranges should succeed");
    assert_eq!(full_batch.len(), 1);
    assert_eq!(full_batch[0].as_ref(), expected);

    // 15. get_bytes_capped: exact cap succeeds; cap < len returns ResponseTooLarge
    let capped_ok = store
        .get_bytes_capped(existing_uri, expected.len())
        .await
        .expect("get_bytes_capped at exact size should succeed");
    assert_eq!(capped_ok.as_ref(), expected);

    let capped_over = store
        .get_bytes_capped(existing_uri, expected.len() + 128)
        .await
        .expect("get_bytes_capped above object size should succeed");
    assert_eq!(capped_over.as_ref(), expected);

    let capped_err = store
        .get_bytes_capped(existing_uri, expected.len() - 1)
        .await
        .expect_err("get_bytes_capped below object size must fail");
    assert!(
        is_too_large_error(&capped_err, expected.len() - 1, total),
        "expected ResponseTooLarge, got {capped_err:?}"
    );

    // 16. Repeated reads (including via cloned store) return identical bytes & preserve store_id()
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

/// Full conformance harness covering existing-object reads and missing-object error semantics.
async fn run_full_conformance<S: ByteStore>(
    store: &S,
    existing_uri: &str,
    missing_uri: &str,
    expected: &[u8],
) {
    run_existing_object_conformance(store, existing_uri, expected).await;

    // Missing object: get_range, get_range_validated, get_ranges, get_ranges_validated,
    // get_suffix, and get_bytes_capped must fail with 404.
    let missing_range = store
        .get_range(missing_uri, 0, 16)
        .await
        .expect_err("get_range(missing) must fail");
    assert!(
        is_not_found_error(&missing_range),
        "expected 404 for get_range(missing), got {missing_range:?}"
    );

    let missing_validated = store
        .get_range_validated(missing_uri, 0, 16, None)
        .await
        .expect_err("get_range_validated(missing) must fail");
    assert!(
        is_not_found_error(&missing_validated),
        "expected 404 for get_range_validated(missing), got {missing_validated:?}"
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
        "expected 404 for get_ranges(missing), got {missing_ranges:?}"
    );

    let missing_ranges_val = store
        .get_ranges_validated(
            missing_uri,
            &[TileByteReq {
                slot: 0,
                offset: 0,
                len: 16,
            }],
            2,
            Some(&RemoteValidator {
                etag: Some("\"v1\"".into()),
                last_modified: None,
            }),
        )
        .await
        .expect_err("get_ranges_validated(missing) must fail");
    assert!(
        is_not_found_error(&missing_ranges_val),
        "expected 404 for get_ranges_validated(missing), got {missing_ranges_val:?}"
    );

    // Empty get_ranges short-circuits without hitting the store.
    let missing_empty_batch = store
        .get_ranges(missing_uri, &[], 2)
        .await
        .expect("empty get_ranges(missing) should short-circuit to Ok(vec![])");
    assert!(missing_empty_batch.is_empty());

    let missing_suffix = store
        .get_suffix(missing_uri, 16)
        .await
        .expect_err("get_suffix(missing) must fail");
    assert!(
        is_not_found_error(&missing_suffix),
        "expected 404 for get_suffix(missing), got {missing_suffix:?}"
    );

    let missing_capped = store
        .get_bytes_capped(missing_uri, 1024)
        .await
        .expect_err("get_bytes_capped(missing) must fail");
    assert!(
        is_not_found_error(&missing_capped),
        "expected 404 for get_bytes_capped(missing), got {missing_capped:?}"
    );

    // Missing object get_size() must return Ok(None).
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
async fn wasm_bytestore_conformance_remote_and_arc() {
    let payload = sample_payload(4096, 17);
    let store = WasmByteStore::new();
    let existing = "https://example.test/conformance-1021/object.bin";
    let missing = "https://example.test/conformance-1021/does-not-exist.bin";
    store.insert_remote(existing, payload.clone());

    run_full_conformance(&store, existing, missing, &payload).await;

    let snap = store.snapshot_telemetry();
    assert!(
        snap.cache_misses > 0,
        "remote reads must record cache_misses"
    );
    assert!(
        snap.remote_bytes_fetched > 0,
        "remote reads must record remote_bytes_fetched"
    );

    // Blanket impl `ByteStore for Arc<WasmByteStore>`
    let arc_store = Arc::new(store);
    run_full_conformance(&arc_store, existing, missing, &payload).await;
}

#[tokio::test]
async fn wasm_bytestore_conformance_local_overlay_and_telemetry() {
    let payload = sample_payload(4096, 53);
    let store = WasmByteStore::new();
    let existing = "local://conformance-1021/object.bin";
    let missing = "local://conformance-1021/does-not-exist.bin";
    store.register_local(existing, payload.clone());

    // Run existing-object conformance on the local overlay and verify zero remote telemetry.
    run_existing_object_conformance(&store, existing, &payload).await;
    let snap = store.snapshot_telemetry();
    assert_eq!(
        snap.remote_bytes_fetched, 0,
        "local:// overlay reads must not increment remote_bytes_fetched"
    );
    assert_eq!(
        snap.cache_misses, 0,
        "local:// overlay reads must not increment cache_misses"
    );

    // Full conformance (including missing-object 404/None semantics via fallback to inner store).
    run_full_conformance(&store, existing, missing, &payload).await;
}

#[tokio::test]
async fn wasm_bytestore_wide_gap_multi_span_get_ranges() {
    // Payload larger than DEFAULT_RANGE_GAP_BYTES (64 KiB) so disjoint ranges split into
    // multiple coalesced spans and exercise concurrent span fetching.
    let payload = sample_payload(200_000, 91);
    let store = WasmByteStore::new();
    let remote_uri = "https://example.test/conformance-1021/large.bin";
    let local_uri = "local://conformance-1021/large.bin";
    store.insert_remote(remote_uri, payload.clone());
    store.register_local(local_uri, payload.clone());

    let reqs = [
        TileByteReq {
            slot: 0,
            offset: 180_000,
            len: 1024,
        },
        TileByteReq {
            slot: 1,
            offset: 0,
            len: 512,
        },
        TileByteReq {
            slot: 2,
            offset: 90_000,
            len: 2048,
        },
        TileByteReq {
            slot: 3,
            offset: 512,
            len: 256,
        },
        TileByteReq {
            slot: 4,
            offset: 199_500,
            len: 1000, // clamped at EOF
        },
    ];

    for uri in [remote_uri, local_uri] {
        let got = store
            .get_ranges(uri, &reqs, 3)
            .await
            .expect("wide-gap multi-span get_ranges should succeed");
        assert_eq!(got.len(), reqs.len());
        for (req, slice) in reqs.iter().zip(&got) {
            let s = req.offset as usize;
            let e = (s + req.len as usize).min(payload.len());
            assert_eq!(
                slice.as_ref(),
                &payload[s..e],
                "wide-gap slot {} mismatch for {uri}",
                req.slot
            );
        }
    }
}

#[tokio::test]
async fn wasm_bytestore_validators_and_source_changed() {
    let store = WasmByteStore::new();
    let uri = "https://example.test/conformance-1021/validated.bin";
    let payload_v1 = sample_payload(1024, 11);
    let payload_v2 = sample_payload(1536, 77);
    store.insert_remote(uri, payload_v1.clone());

    // Initial read captures response validator (ETag from MemoryByteStore, Last-Modified None).
    let initial = store
        .get_range(uri, 0, 64)
        .await
        .expect("initial get_range should succeed");
    assert_eq!(initial.bytes.as_ref(), &payload_v1[..64]);
    assert_eq!(initial.total_size, Some(payload_v1.len() as u64));
    assert!(
        initial.etag.is_some(),
        "remote WasmByteStore object must populate etag"
    );
    assert!(initial.last_modified.is_none());

    let v1_validator =
        RemoteValidator::from_response(&initial).expect("validator should be extracted from etag");

    // Matching validator succeeds on both get_range_validated and get_ranges_validated.
    let rr_ok = store
        .get_range_validated(uri, 100, 128, Some(&v1_validator))
        .await
        .expect("get_range_validated with matching validator must succeed");
    assert_eq!(rr_ok.bytes.as_ref(), &payload_v1[100..228]);
    assert_eq!(rr_ok.etag, initial.etag);

    let batch_reqs = [
        TileByteReq {
            slot: 0,
            offset: 200,
            len: 50,
        },
        TileByteReq {
            slot: 1,
            offset: 16,
            len: 32,
        },
        TileByteReq {
            slot: 2,
            offset: 900,
            len: 64,
        },
    ];
    let batch_ok = store
        .get_ranges_validated(uri, &batch_reqs, 2, Some(&v1_validator))
        .await
        .expect("get_ranges_validated with matching validator must succeed");
    assert_eq!(batch_ok.len(), 3);
    assert_eq!(batch_ok[0].as_ref(), &payload_v1[200..250]);
    assert_eq!(batch_ok[1].as_ref(), &payload_v1[16..48]);
    assert_eq!(batch_ok[2].as_ref(), &payload_v1[900..964]);

    // Mismatched ETag validator fails closed with IoError::SourceChanged.
    let wrong_etag = RemoteValidator {
        etag: Some("\"bogus-etag\"".into()),
        last_modified: None,
    };
    let err_single = store
        .get_range_validated(uri, 0, 32, Some(&wrong_etag))
        .await
        .expect_err("mismatched etag must fail get_range_validated");
    assert!(
        is_source_changed_error(&err_single),
        "expected SourceChanged, got {err_single:?}"
    );

    let err_batch = store
        .get_ranges_validated(uri, &batch_reqs, 2, Some(&wrong_etag))
        .await
        .expect_err("mismatched etag must fail get_ranges_validated");
    assert!(
        is_source_changed_error(&err_batch),
        "expected SourceChanged, got {err_batch:?}"
    );

    // Last-Modified-only validator fails closed when response omits Last-Modified.
    let lm_only = RemoteValidator {
        etag: None,
        last_modified: Some("Wed, 21 Oct 2015 07:28:00 GMT".into()),
    };
    let err_lm = store
        .get_ranges_validated(uri, &batch_reqs, 2, Some(&lm_only))
        .await
        .expect_err("missing Last-Modified must fail closed with SourceChanged");
    assert!(
        is_source_changed_error(&err_lm),
        "expected SourceChanged for missing Last-Modified, got {err_lm:?}"
    );

    // Mid-session replacement bumps the ETag: old validator must now fail with SourceChanged,
    // while newly fetched validator succeeds and observes v2 bytes.
    store.insert_remote(uri, payload_v2.clone());

    let err_switched_single = store
        .get_range_validated(uri, 0, 32, Some(&v1_validator))
        .await
        .expect_err("stale validator after replacement must fail get_range_validated");
    assert!(
        is_source_changed_error(&err_switched_single),
        "expected SourceChanged after replacement, got {err_switched_single:?}"
    );

    let err_switched_batch = store
        .get_ranges_validated(uri, &batch_reqs, 2, Some(&v1_validator))
        .await
        .expect_err("stale validator after replacement must fail get_ranges_validated");
    assert!(
        is_source_changed_error(&err_switched_batch),
        "expected SourceChanged after replacement, got {err_switched_batch:?}"
    );

    let refreshed = store
        .get_range(uri, 0, 64)
        .await
        .expect("unvalidated read after replacement must succeed");
    assert_eq!(refreshed.bytes.as_ref(), &payload_v2[..64]);
    assert_eq!(refreshed.total_size, Some(payload_v2.len() as u64));
    assert_ne!(refreshed.etag, initial.etag, "replacement must rotate etag");

    let v2_validator =
        RemoteValidator::from_response(&refreshed).expect("v2 validator must be present");
    let batch_v2 = store
        .get_ranges_validated(uri, &batch_reqs, 2, Some(&v2_validator))
        .await
        .expect("get_ranges_validated with refreshed validator must succeed");
    assert_eq!(batch_v2[0].as_ref(), &payload_v2[200..250]);
    assert_eq!(batch_v2[1].as_ref(), &payload_v2[16..48]);
    assert_eq!(batch_v2[2].as_ref(), &payload_v2[900..964]);
}

#[tokio::test]
async fn wasm_bytestore_distinct_uris_isolation_replacement_and_overlay_shadowing() {
    let store = WasmByteStore::new();
    let cloned = store.clone();

    let uri_a = "https://example.test/isolation/a.bin";
    let uri_b = "https://example.test/isolation/b.bin";
    let local_a = "local://isolation/a.bin";
    let local_b = "local://isolation/b.bin";

    let bytes_a1 = sample_payload(512, 3);
    let bytes_a2 = sample_payload(768, 9);
    let bytes_b = sample_payload(300, 41);
    let bytes_local_a1 = sample_payload(400, 67);
    let bytes_local_a2 = sample_payload(256, 83);
    let bytes_local_b = sample_payload(600, 101);

    store.insert_remote(uri_a, bytes_a1.clone());
    store.insert_remote(uri_b, bytes_b.clone());
    store.register_local(local_a, bytes_local_a1.clone());
    store.register_local(local_b, bytes_local_b.clone());

    // Distinct URIs return their own exact payloads and sizes.
    assert_eq!(
        store.get_bytes_capped(uri_a, 4096).await.unwrap().as_ref(),
        bytes_a1.as_slice()
    );
    assert_eq!(
        store.get_bytes_capped(uri_b, 4096).await.unwrap().as_ref(),
        bytes_b.as_slice()
    );
    assert_eq!(
        store
            .get_bytes_capped(local_a, 4096)
            .await
            .unwrap()
            .as_ref(),
        bytes_local_a1.as_slice()
    );
    assert_eq!(
        store
            .get_bytes_capped(local_b, 4096)
            .await
            .unwrap()
            .as_ref(),
        bytes_local_b.as_slice()
    );

    // Mid-session replacement of uri_a updates uri_a (including via cloned handle) without
    // affecting uri_b or local overlays.
    store.insert_remote(uri_a, bytes_a2.clone());
    assert_eq!(
        cloned.get_size(uri_a).await.unwrap(),
        Some(bytes_a2.len() as u64)
    );
    assert_eq!(
        cloned.get_bytes_capped(uri_a, 4096).await.unwrap().as_ref(),
        bytes_a2.as_slice()
    );
    assert_eq!(
        cloned.get_bytes_capped(uri_b, 4096).await.unwrap().as_ref(),
        bytes_b.as_slice()
    );

    // Mid-session replacement of local_a updates local_a without affecting local_b.
    store.register_local(local_a, bytes_local_a2.clone());
    assert_eq!(
        cloned.get_size(local_a).await.unwrap(),
        Some(bytes_local_a2.len() as u64)
    );
    assert_eq!(
        cloned
            .get_bytes_capped(local_a, 4096)
            .await
            .unwrap()
            .as_ref(),
        bytes_local_a2.as_slice()
    );
    assert_eq!(
        cloned
            .get_bytes_capped(local_b, 4096)
            .await
            .unwrap()
            .as_ref(),
        bytes_local_b.as_slice()
    );

    // Local overlay shadows a remote URI of the same name; remove_local restores the remote.
    let shadow_bytes = sample_payload(333, 199);
    store.register_local(uri_b, shadow_bytes.clone());
    assert_eq!(
        store.get_size(uri_b).await.unwrap(),
        Some(shadow_bytes.len() as u64)
    );
    assert_eq!(
        store.get_bytes_capped(uri_b, 4096).await.unwrap().as_ref(),
        shadow_bytes.as_slice()
    );
    let removed = store.remove_local(uri_b);
    assert_eq!(removed.as_deref(), Some(shadow_bytes.as_slice()));
    assert_eq!(
        store.get_size(uri_b).await.unwrap(),
        Some(bytes_b.len() as u64)
    );
    assert_eq!(
        store.get_bytes_capped(uri_b, 4096).await.unwrap().as_ref(),
        bytes_b.as_slice()
    );

    // clear_local removes all local overlays while preserving remote objects.
    store.clear_local();
    assert_eq!(store.get_size(local_a).await.unwrap(), None);
    assert_eq!(store.get_size(local_b).await.unwrap(), None);
    assert!(is_not_found_error(
        &store.get_range(local_a, 0, 8).await.unwrap_err()
    ));
    assert_eq!(
        store.get_bytes_capped(uri_a, 4096).await.unwrap().as_ref(),
        bytes_a2.as_slice()
    );
}

#[tokio::test]
async fn wasm_bytestore_empty_object_and_memory_store_edge_parity() {
    let payload = sample_payload(256, 29);
    let uri = "https://example.test/parity/obj.bin";
    let local_uri = "local://parity/obj.bin";
    let empty_uri = "https://example.test/parity/empty.bin";
    let empty_local_uri = "local://parity/empty.bin";

    let mem = MemoryByteStore::new();
    mem.insert(uri, payload.clone());
    mem.insert(empty_uri, Bytes::new());

    let wasm = WasmByteStore::new();
    wasm.insert_remote(uri, payload.clone());
    wasm.register_local(local_uri, payload.clone());
    wasm.insert_remote(empty_uri, Bytes::new());
    wasm.register_local(empty_local_uri, Bytes::new());

    // Empty (0-byte) object semantics agree across MemoryByteStore, WasmByteStore remote, and local.
    for (label, got_size, got_r0, got_r10, got_s0, got_s10, got_cap0) in [
        (
            "MemoryByteStore",
            mem.get_size(empty_uri).await.unwrap(),
            mem.get_range(empty_uri, 0, 0).await.unwrap(),
            mem.get_range(empty_uri, 0, 10).await.unwrap(),
            mem.get_suffix(empty_uri, 0).await.unwrap().unwrap(),
            mem.get_suffix(empty_uri, 10).await.unwrap().unwrap(),
            mem.get_bytes_capped(empty_uri, 0).await.unwrap(),
        ),
        (
            "WasmByteStore(remote)",
            wasm.get_size(empty_uri).await.unwrap(),
            wasm.get_range(empty_uri, 0, 0).await.unwrap(),
            wasm.get_range(empty_uri, 0, 10).await.unwrap(),
            wasm.get_suffix(empty_uri, 0).await.unwrap().unwrap(),
            wasm.get_suffix(empty_uri, 10).await.unwrap().unwrap(),
            wasm.get_bytes_capped(empty_uri, 0).await.unwrap(),
        ),
        (
            "WasmByteStore(local)",
            wasm.get_size(empty_local_uri).await.unwrap(),
            wasm.get_range(empty_local_uri, 0, 0).await.unwrap(),
            wasm.get_range(empty_local_uri, 0, 10).await.unwrap(),
            wasm.get_suffix(empty_local_uri, 0).await.unwrap().unwrap(),
            wasm.get_suffix(empty_local_uri, 10).await.unwrap().unwrap(),
            wasm.get_bytes_capped(empty_local_uri, 0).await.unwrap(),
        ),
    ] {
        assert_eq!(got_size, Some(0), "{label}: empty get_size");
        assert!(got_r0.bytes.is_empty(), "{label}: empty get_range(0, 0)");
        assert_eq!(got_r0.total_size, Some(0), "{label}: empty r0 total_size");
        assert!(got_r10.bytes.is_empty(), "{label}: empty get_range(0, 10)");
        assert_eq!(got_r10.total_size, Some(0), "{label}: empty r10 total_size");
        assert!(got_s0.bytes.is_empty(), "{label}: empty get_suffix(0)");
        assert_eq!(got_s0.total_size, Some(0), "{label}: empty s0 total_size");
        assert!(got_s10.bytes.is_empty(), "{label}: empty get_suffix(10)");
        assert_eq!(got_s10.total_size, Some(0), "{label}: empty s10 total_size");
        assert!(got_cap0.is_empty(), "{label}: empty get_bytes_capped(0)");
    }

    // Side-by-side clamping / past-EOF / zero-length / suffix parity with MemoryByteStore.
    let edge_ranges = [
        (0u64, 0u64),
        (10, 0),
        (256, 0),
        (240, 64),
        (256, 16),
        (1000, 32),
        (u64::MAX - 2, 2),
    ];
    for (off, len) in edge_ranges {
        let m = mem.get_range(uri, off, len).await.unwrap();
        let wr = wasm.get_range(uri, off, len).await.unwrap();
        let wl = wasm.get_range(local_uri, off, len).await.unwrap();
        assert_eq!(wr.bytes, m.bytes, "remote bytes mismatch at ({off}, {len})");
        assert_eq!(
            wr.total_size, m.total_size,
            "remote total_size mismatch at ({off}, {len})"
        );
        assert_eq!(wl.bytes, m.bytes, "local bytes mismatch at ({off}, {len})");
        assert_eq!(
            wl.total_size, m.total_size,
            "local total_size mismatch at ({off}, {len})"
        );
    }

    for (off, len) in [(u64::MAX - 2, 16), (u64::MAX, 1)] {
        assert!(matches!(
            mem.get_range(uri, off, len).await,
            Err(err) if matches!(err.root(), IoError::InvalidUri(_))
        ));
        assert!(matches!(
            wasm.get_range(uri, off, len).await,
            Err(err) if matches!(err.root(), IoError::InvalidUri(_))
        ));
        assert!(matches!(
            wasm.get_range(local_uri, off, len).await,
            Err(err) if matches!(err.root(), IoError::InvalidUri(_))
        ));
    }

    for suffix_len in [0u64, 1, 32, 256, 1024] {
        let m = mem.get_suffix(uri, suffix_len).await.unwrap().unwrap();
        let wr = wasm.get_suffix(uri, suffix_len).await.unwrap().unwrap();
        let wl = wasm
            .get_suffix(local_uri, suffix_len)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(wr.bytes, m.bytes, "remote suffix({suffix_len}) mismatch");
        assert_eq!(wr.total_size, m.total_size);
        assert_eq!(wl.bytes, m.bytes, "local suffix({suffix_len}) mismatch");
        assert_eq!(wl.total_size, m.total_size);
    }

    // Documented backend contract: WasmByteStore does not support list_prefix (returns Unsupported).
    let list_err = wasm
        .list_prefix("https://example.test/parity", 10)
        .await
        .expect_err("WasmByteStore::list_prefix should return Unsupported");
    assert!(
        matches!(list_err.root(), IoError::Unsupported(_)),
        "expected IoError::Unsupported for list_prefix, got {list_err:?}"
    );
}
