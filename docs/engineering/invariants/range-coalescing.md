---
title: HTTP range coalescing, EOF truncation, and cancellation (native & WASM)
kind: invariant
crates:
  - cogzilla-io
  - cogzilla-wasm
  - cogzilla-tiler
paths:
  - crates/cogzilla-tiler/src/metatile.rs
  - crates/cogzilla-io/src/byte_store.rs
  - crates/cogzilla-io/src/backend.rs
  - crates/cogzilla-io/src/coalescer
  - crates/cogzilla-io/src/coalescer.rs
  - crates/cogzilla-io/src/middleware/coalesce.rs
  - crates/cogzilla-io/src/retry.rs
  - crates/cogzilla-io/src/proj_grids.rs
  - crates/cogzilla-io/src/store/block_fetch.rs
  - crates/cogzilla-io/src/store/uri.rs
  - crates/cogzilla-io/src/store.rs
  - crates/cogzilla-wasm/src/coalescer.rs
  - crates/cogzilla-wasm/src/coalescer/tests.rs
  - crates/cogzilla-wasm/src/store.rs
  - crates/cogzilla-wasm/src/store/backend_wasm.rs
  - examples/wasm-demo/shared-fetch-pool.js
  - examples/wasm-demo/worker.js
  - examples/wasm-demo/worker-pool.js
  - packages/cogzilla-wasm/src/index.js
  - packages/cogzilla-wasm/src/shared-fetch-pool.js
enforced_by:
  - crates/cogzilla-tiler/src/bbox/geom/tests.rs::metatile_overview_threshold_on_adjacent_reprojected_grids
  - crates/cogzilla-tiler/src/metatile.rs::already_batched_skips_metatile_collection_wait
  - crates/cogzilla-tiler/src/metatile.rs::different_overview_keys_and_incompatible_widened_grids_stay_separate
  - crates/cogzilla-io/src/byte_store/tests.rs::get_ranges_rejects_known_total_truncation_and_honors_eof_1685
  - crates/cogzilla-io/src/byte_store/tests.rs::explicit_suffix_range_and_validator_matching_1401
  - crates/cogzilla-io/src/byte_store/tests.rs::ignored_range_200_cap_bounds_small_and_large_requests_1383
  - crates/cogzilla-io/src/coalescer/tests.rs::coalesces_concurrent_adjacent_ranges_and_prunes_pending_slot
  - crates/cogzilla-io/src/coalescer/tests.rs::coalescer_aborts_inflight_range_get_when_all_callers_cancel
  - crates/cogzilla-io/src/coalescer/tests.rs::streamed_prefix_and_late_join_do_not_wait_for_chunked_tail
  - crates/cogzilla-io/src/coalescer/tests.rs::masked_block_is_decoded_while_siblings_alpha_bytes_are_outstanding
  - crates/cogzilla-io/src/coalescer/tests.rs::classified_partial_body_validates_before_publishing_and_checks_tail
  - crates/cogzilla-io/src/coalescer/tests.rs::active_prefix_requires_matching_generation_validator_and_live_waiters
  - crates/cogzilla-io/src/store/tests.rs::coalesces_remote_masked_tiles_across_block_requests
  - crates/cogzilla-io/src/store/tests.rs::concurrent_multi_range_uri_reads_preserve_order_empty_ranges_and_eof
  - crates/cogzilla-io/src/coalescer/tests.rs::local_file_atomic_replacement_never_coalesces_stale_fd_1660
  - crates/cogzilla-io/src/coalescer/tests.rs::batching_budget_caps_initial_and_live_adaptive_deadlines
  - crates/cogzilla-io/src/coalescer/tests.rs::already_batched_dispatches_without_advancing_time
  - crates/cogzilla-io/src/coalescer/tests.rs::adaptive_defaults_and_disable
  - crates/cogzilla-io/src/coalescer/tests.rs::adaptive_bypasses_sparse_idle_and_coalesces_staggered_bursts
  - crates/cogzilla-io/src/coalescer/tests.rs::adaptive_window_extends_on_near_deadline_arrival_and_caps_at_max_window
  - crates/cogzilla-io/src/coalescer/tests.rs::uri_coalescer_tracks_upstream_wait_on_delayed_get
  - crates/cogzilla-io/src/store/tests.rs::byte_store_validated_ranges_use_configured_gap_and_span
  - crates/cogzilla-io/tests/bytestore_middleware.rs::coalesced_store_merges_concurrent_ranges_zero_copy
  - crates/cogzilla-io/tests/bytestore_middleware.rs::coalesced_store_isolates_distinct_validators
  - crates/cogzilla-io/tests/bytestore_middleware.rs::coalesced_store_enforces_eof_and_truncation_invariants
  - crates/cogzilla-io/tests/bytestore_middleware.rs::coalesced_store_cancellation_aborts_only_when_last_waiter_drops
  - crates/cogzilla-io/tests/bytestore_middleware.rs::coalesced_store_respects_batching_budget_already_batched
  - crates/cogzilla-io/tests/bytestore_middleware.rs::coalesced_store_near_u64_max_does_not_wrap_or_panic
  - crates/cogzilla-io/tests/bytestore_middleware.rs::coalesced_store_adaptive_bypasses_sparse_and_low_rtt_origins
  - crates/cogzilla-io/tests/bytestore_middleware.rs::coalesced_and_limited_stores_track_upstream_wait
  - crates/cogzilla-io/tests/bytestore_middleware.rs::invalidation_retires_coalesced_gets_through_the_middleware_stack
  - crates/cogzilla-io/tests/bytestore_middleware.rs::retired_generation_drop_keeps_its_successor_joinable
  - crates/cogzilla-wasm/src/coalescer/tests.rs::coalescing_near_u64_max_does_not_wrap_or_panic_1665
  - crates/cogzilla-wasm/src/store/tests.rs::invalidation_reaches_the_transport_hook_from_every_entry_point_3513
  - crates/cogzilla-wasm/src/store/tests.rs::invalidation_hook_follows_its_transport_3513
  - crates/cogzilla-wasm/src/engine/tests.rs::source_change_found_while_rendering_reaches_the_transport_hook_3513
  - packages/cogzilla-wasm/test/shared-fetch-pool.test.mjs
  - packages/cogzilla-wasm/test/package.test.mjs
  - examples/wasm-demo/test_worker_pool_telemetry.mjs
  - examples/wasm-demo/test_fetch_response.mjs
  - examples/wasm-demo/test_shared_fetch_pool.mjs
  - benches/wasm/test_fetch_pool_adversarial.mjs
  - crates/cogzilla-io/src/retry/tests.rs::truncated_or_mismatched_206_is_rejected_on_single_range_reads_3086
  - crates/cogzilla-io/src/retry/tests.rs::cleanly_framed_short_chunked_206_is_rejected_3086
  - crates/cogzilla-io/src/retry/tests.rs::truncated_206_on_suffix_whole_and_s3_reads_is_rejected_3086
  - crates/cogzilla-io/src/retry/tests.rs::truncated_206_never_enters_the_range_cache_3086
  - crates/cogzilla-io/src/retry/tests.rs::range_requests_ask_for_identity_encoding_3086
  - crates/cogzilla-io/src/retry/tests.rs::whole_get_rejects_anything_but_a_complete_206_3086
  - crates/cogzilla-io/src/retry/tests.rs::coalesced_cloud_read_serves_slices_covered_by_a_shorter_206_3086
  - crates/cogzilla-io/src/proj_grids/tests.rs::grid_206_must_be_complete_or_clamped_at_eof_3086
  - unenforced
---

# HTTP range coalescing, EOF truncation, and cancellation

Both native (`cogzilla-io`) and browser (`cogzilla-wasm`) coalescers merge concurrent and adjacent byte ranges into fewer HTTP fetches to minimize cloud RTTs and egress. Both share span-merging logic via `cogzilla_io::internal::coalesce_ranges` and must preserve consistent EOF and cancellation semantics.

> Note: `enforced_by` includes `unenforced` because the browser-side `SpanFlight` / JS `AbortController` abort behavior in `cogzilla-wasm` is `wasm32`-only and is not yet covered by native `cargo test`.

## Shared contracts

1. **Known vs. unknown `total_size` truncation:**
   - When `total_size` is known and a coalesced span hits true EOF, trailing slices clamp cleanly; mid-file truncation must be rejected as an error (#1685).
   - When `total_size` is unknown, a short coalesced span must be rejected rather than silently returning truncated slices.
2. **Overflow-safe span merging:** Offsets near `u64::MAX` must not wrap or panic; both native and WASM merge paths go through `cogzilla_io::internal::coalesce_ranges` (#1665).

## Native / Server (`cogzilla-io`)

1. **HTTP 200 fallback cap:** When an origin ignores `Range:` and responds with `200 OK`, the body read must stay bounded by the configured cap for both small and large requests (#1383).
2. **Suffix ranges and validators:** Explicit suffix range requests (`bytes=-N`, used by Zarr v3 sharded reads) must preserve ETag/validator matching (#1401).
3. **Cancellation propagation:** When every caller waiting on a coalesced in-flight range cancels, the underlying origin GET must be aborted and its pending slot pruned.
4. **Atomic local file replacement:** Replacing a local file via rename must never coalesce reads across the old and new file descriptors (#1660).
5. **Configured `ByteStore` range coalescing:** `CogStore`'s `ByteStore` range methods (`get_ranges` / `get_ranges_validated`) honour `COGZILLA_RANGE_*` gap, span, and coalesce-window settings.
6. **Default-on adaptive server window, sparse bypass, cold span cap, and cancel pruning:** The server defaults to an adaptive `3 ms` / `10 ms` sliding window (`COGZILLA_RANGE_COALESCE_MS=3`, `COGZILLA_RANGE_COALESCE_MAX_MS=10`; library `CogStore::new()` stays `0 ms`). Per-origin telemetry bypasses quiet solo streams (`>= 20 ms` idle) and `< 6 ms` low-RTT origins at 0 ms wait, caps cold tracked origins (`ewma_rtt_us == 0`) to `2 MiB` spans until warm, prunes `tx.is_closed()` waiters on enqueue, and charges coalesced URI/indexed receiver waits to `upstream_wait`.
7. **Active spans and streaming delivery.** A covered read can attach immediately to an active span for the same object generation and validator. A native HTTP 206 can publish complete interior slices once the headers establish the requested extent and validator. The final slice waits for body framing to complete. A valid shorter 206 serves covered slices and applies the usual EOF rules to the rest. After publishing an interior slice, a transient body read error can replay the GET for outstanding waiters only under a strong ETag pin. Satisfying or cancelling one waiter preserves the GET while another waiter needs bytes.
8. **One batching budget across schedulers.** Native range reads attach to compatible active spans immediately. Each pending batch honors the earliest scoped `BatchingBudget` deadline of its callers, including late arrivals. Metatile row renders use `already_batched()` so downstream misses dispatch without another intentional wait. Only a mergeable arrival can extend the idle window, up to the absolute deadline. A saturated wire span or item/byte threshold flushes the batch.
9. **Invalidation starts a new generation.** A read that starts after `ByteStore::invalidate_source` or `invalidate_all_sources` returns must not join a pending batch or active span from before it. `CoalescedStore` detaches the URI's registry entry, so unrelated URIs keep coalescing and no generation map can grow. Wrappers forward the call to the inner store before retiring their own state, otherwise a read in the wrapper's new generation could cache bytes from an old inner GET (#3483).
10. **Buffered 206 reads are complete or fail (#3086).** A native ranged or suffix read with no streaming sink must deliver a body matching its `Content-Range`, and that range must cover the request, clamped at a known total. An unknown total (`bytes a-b/*`) is no evidence of EOF, so a bounded request needs every byte. Without `Content-Range`, a ranged body must have the requested length. A whole-object GET accepts only `bytes 0-(total-1)/total`. `ProjGridStore` applies the same checks. Failures happen before the bytes can be returned or cached. A coalesced S3, GCS, or Azure flight is the exception to request coverage only: it accepts a shorter `Content-Range` with a matching body, and contract 7 applies when slicing per waiter.
11. **Range requests address identity bytes (#3086).** Native range GETs send `Accept-Encoding: identity` so an origin or proxy does not apply offsets to a compressed representation.

The COG tile handler enables dynamic metatiles when `COGZILLA_DYNAMIC_METATILE_MS` is positive (milliseconds, default `0`, maximum `100`). Single-source 8-bit PNG, JPEG, and WebP requests qualify when the style needs a halo, GPU acceleration is available, or the source affine has rotation or shear. Auto-format, 16-bit PNG, user-buffered tiles, variable-width matrices, vertical shifts, and external RPC DEMs use the individual tile path. Adjacent requests can share an RGBA strip across formats when both the individual tiles and the widened strip select the same overview. Isolated tiles skip the timer. An enclosing batching deadline caps the collection window, including when a later caller shortens it.

## WASM (`cogzilla-wasm` & `examples/wasm-demo/shared-fetch-pool.js`)

1. **Abort only when the last live waiter cancels:** `SpanFlight.live_waiters` tracks how many tiles share a merged span. `release_one(cancelled=true)` must call `AbortController.abort()` only when the count hits zero—aborting on the first cancel starves neighbouring viewport tiles sharing that span, while never aborting leaks network fetches for obsolete tiles.
2. **Prune cancelled callers before dispatch:** Callers cancelled during the batch window must be removed before building merged spans so they neither widen a span nor keep an unneeded merge alive; `WaiterState::Cancelled` must never be promoted to `Ready`.
3. **Disjoint wire spans & oversized isolation:** Wave-packer splitting partitions merged ranges into strictly disjoint wire spans (zero duplicate bytes over the wire) and keeps individual requests exceeding `maxSpanBytes` isolated on the single-fetch path.
4. **Strong ETag identity for split reassembly:** Reassembling an item across multiple split wire spans requires a matching strong `ETag` (rejecting weak `W/` tags and `Last-Modified`-only responses). Missing strong ETags fall back to a plain single GET and disable future splitting for that URL; mismatched strong ETags invalidate the URL and fall back to a `cache: 'reload'` GET.
5. **Per-origin 6-socket hedge budget:** Speculative header and stalled-body hedges count active flights plus active hedges per origin against `MAX_ORIGIN_CONNECTIONS` (6), and retryable hedge HTTP errors (`429` / `5xx`) never abort a live primary.
6. **Invalidation reaches the JS pool (#3513):** `WasmByteStore::invalidate_uri`, `invalidate_all`, and `mark_prefix_needs_reload` call the transport's invalidation hook before they retire Rust state, so no later read can join an older `SharedFetchPool` fetch. Any transport that shares fetches must install the hook next to `set_fetch` (`set_fetch_invalidation((scope, url) => pool.handleInvalidation(scope, url))`; the demo worker posts `proxy_fetch_invalidate`). The hook must not call back into WASM. `clear_caches` reports `all` and carries the hook to the new store.
     `set_fetch` clears the hook, so install the hook after it.
   - Invalidated fetches keep running for their current callers. They leave every join path (exact, covering span, reload, pending batch), are never cached, and cannot remove or detach a successor when they settle.
   - Requests that have not dispatched yet are retired too (`queueDelayMs`, pending batch, preflight gate). They later run isolated: no cache reads or writes, no joining or being joined, and no changes to URL metadata. A new wait before dispatch must keep honoring `request.retired`.
   - A `cache: "reload"` GET is not reported, because the pool retires the URL when that request arrives. This keeps concurrent workers sharing one reload GET. A reload `HEAD` bypasses the pool, so it is reported.

## Verify

```bash
cargo test -p cogzilla-io --locked
RUST_MIN_STACK=8388608 cargo test -p cogzilla-wasm --locked coalescing
node --test examples/wasm-demo/test_shared_fetch_pool.mjs
node --test packages/cogzilla-wasm/test/shared-fetch-pool.test.mjs
node benches/wasm/test_fetch_pool_adversarial.mjs
```
