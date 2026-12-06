---
title: HTTP range coalescing, EOF truncation, and local file replacement
kind: invariant
crates:
  - cogzilla-io
paths:
  - crates/cogzilla-io/src/byte_store.rs
  - crates/cogzilla-io/src/backend.rs
  - crates/cogzilla-io/src/coalescer
  - crates/cogzilla-io/src/store.rs
enforced_by:
  - crates/cogzilla-io/src/byte_store/tests.rs::get_ranges_rejects_known_total_truncation_and_honors_eof_1685
  - crates/cogzilla-io/src/byte_store/tests.rs::explicit_suffix_range_and_validator_matching_1401
  - crates/cogzilla-io/src/byte_store/tests.rs::ignored_range_200_cap_bounds_small_and_large_requests_1383
  - crates/cogzilla-io/src/coalescer/tests.rs::coalesces_concurrent_adjacent_ranges_and_prunes_pending_slot
  - crates/cogzilla-io/src/coalescer/tests.rs::coalescer_aborts_inflight_range_get_when_all_callers_cancel
  - crates/cogzilla-io/src/coalescer/tests.rs::local_file_atomic_replacement_never_coalesces_stale_fd_1660
---

# HTTP range coalescing, EOF truncation, and local file replacement

`cogzilla-io` coalesces both intra-request and cross-request byte ranges to minimize cloud RTTs and egress. Subtle bugs here corrupt decoded tiles or hang callers without failing simple single-range tests.

## Invariants

1. **Known vs. unknown `total_size` truncation:** When a coalesced span returns fewer bytes than requested:
   - If `total_size` is known and the span hits true EOF, trailing slices are clamped cleanly; mid-file truncation must be rejected as an error.
   - If `total_size` is unknown, a short coalesced span must be rejected rather than silently returning truncated slices.
2. **HTTP 200 fallback cap:** When an origin ignores `Range:` and responds with `200 OK`, the body read must stay bounded by the configured cap for both small and large requests.
3. **Suffix ranges and validators:** Explicit suffix range requests (`bytes=-N`, used by Zarr v3 sharded reads) must preserve ETag/validator matching.
4. **Cancellation propagation:** When every caller waiting on a coalesced in-flight range cancels, the underlying origin GET must be aborted and its pending slot pruned.
5. **Atomic local file replacement:** Replacing a local file via rename must never coalesce reads across the old and new file descriptors.

## Verify

```bash
cargo test -p cogzilla-io --locked
```

For targeted coalescer / byte-store checks:

```bash
cargo test -p cogzilla-io byte_store::tests --locked
cargo test -p cogzilla-io coalescer::tests --locked
```
