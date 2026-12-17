---
title: WorkingMemoryBudget leases, reclaimer eviction, and Busy vs. TooLarge accounting
kind: invariant
crates:
  - cogzilla-rt
  - cogzilla-tiler
paths:
  - crates/cogzilla-rt/src/work.rs
  - crates/cogzilla-rt/src/work/tests.rs
  - crates/cogzilla-tiler/src/work.rs
enforced_by:
  - crates/cogzilla-rt/src/work/tests.rs::budget_acquire_grow_shrink_split_and_drop_invariants
  - crates/cogzilla-rt/src/work/tests.rs::budget_concurrent_reservations_never_exceed_limit_or_leak
  - crates/cogzilla-rt/src/work/tests.rs::checked_working_bytes_handles_normal_and_overflow
  - crates/cogzilla-rt/src/work/tests.rs::per_site_denials_track_busy_too_large_growth_and_match_aggregates
  - crates/cogzilla-rt/src/work/tests.rs::reclaimer_evicts_idle_leases_before_returning_busy
---

# `WorkingMemoryBudget` leases, reclaimer eviction, and `Busy` vs. `TooLarge` accounting

Heavy decode, resample, pansharpen, temporal compositing, and zonal pipelines share `WorkingMemoryBudget` in [crates/cogzilla-rt/src/work.rs](../../../crates/cogzilla-rt/src/work.rs) so concurrent bursts shed load cleanly instead of OOM-killing the process. See [cooperative-cancel-probe.md](cooperative-cancel-probe.md) for lease release on cancellation.

## Invariants

1. **Distinguish `WorkError::TooLarge` from `WorkError::Busy`:** A single reservation exceeding `limit_bytes` (or overflowing `checked_working_bytes`) must return `TooLarge`, while a reservation within `limit_bytes` blocked by live leases returns `Busy`. Never conflate permanent size rejection with transient concurrency pressure.
2. **Evict idle optional leases via reclaimers before returning `Busy`:** `try_acquire_at` must invoke registered reclaimers to free idle optional leases before failing with `Busy` (yielding `rejected_busy == 0` when reclamation succeeds). Duplicate `register_reclaimer` calls for the same callback must be no-ops.
3. **Zero-leak accounting and per-site denial parity:** Concurrent acquire, grow, shrink, split, and drop operations must never exceed `limit_bytes` or leak `live_bytes()` on drop. The sum of per-site `WorkingMemoryDenialSnapshot` counters (`busy`, `too_large`) must always equal aggregate `rejected_busy` and `rejected_too_large`.
4. **Overflow-safe sizing:** Always compute reservation sizes with `checked_working_bytes(&dims)` and record overflow via `reject_too_large_at` rather than wrapping or saturating arithmetic.
5. **Single authoritative budget across `CogStore`, `TilerContext`, Zarr, PMTiles, and Python:** `TilerContext::with_caches_and_gpu` resolves `CogBlockStore::native_execution_resources()` (delegated by `PyByteStore::Native` and `Arc<T>`) and propagates the store's `working_mem` and `heavy_cpu_sem` (`heavy_lane_sem`) into `TilerContext`, `ZarrCaches`, and `PmTilesState` (including `new_decoded_only`), ensuring Python contexts and `TileEngine::with_store*` share the exact same budget and heavy-CPU lane rather than allocating idle shadow budgets.

## Verify

```bash
RUST_MIN_STACK=8388608 cargo test -p cogzilla-rt --locked --lib work::tests
```
