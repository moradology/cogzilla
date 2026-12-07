---
title: Cooperative CancelProbe checkpoints, lease release, and singleflight isolation
kind: invariant
crates:
  - cogzilla-rt
  - cogzilla-io
  - cogzilla-catalog
  - cogzilla-tiler
  - cogzilla-zarr
  - cogzilla-parquet
paths:
  - crates/cogzilla-rt/src/work.rs
  - crates/cogzilla-io/src/cancellation.rs
  - crates/cogzilla-catalog/src/zones.rs
  - crates/cogzilla-tiler/src/work.rs
  - crates/cogzilla-tiler/src/auto_rescale/mod.rs
  - crates/cogzilla-tiler/src/mosaic/fold.rs
  - crates/cogzilla-tiler/src/zarr/store_adapter/ranges.rs
  - crates/cogzilla-zarr/src/reader.rs
  - crates/cogzilla-parquet/src/file.rs
enforced_by:
  - crates/cogzilla-parquet/src/file/tests.rs::cancelled_page_decode_releases_row_group_projection
  - crates/cogzilla-tiler/src/analytics/sample/tests.rs::sample_mosaic_matrix_aborts_on_cancelled_asset_instead_of_partial_success
  - crates/cogzilla-tiler/src/auto_rescale/tests.rs::cancelled_leader_releases_waiting_sampler
  - crates/cogzilla-tiler/src/mosaic/composite_ops/tests.rs::cancelled_mosaic_fold_releases_admitted_scene
  - crates/cogzilla-tiler/src/pgstac_ops/stats_ops/tests.rs::resolve_empty_stats_descriptions_propagates_fatal_cancelled_open
  - crates/cogzilla-tiler/src/pmtiles/render/tests.rs::assemble_grid_aborts_immediately_when_neighbor_is_cancelled
  - crates/cogzilla-tiler/src/zarr/ctx/tests.rs::cancellation_after_first_chunk_fetch_releases_window_lease
  - crates/cogzilla-tiler/src/zarr/store_adapter/tests.rs::range_flight_owner_cancellation_is_not_published_to_live_followers
---

# Cooperative `CancelProbe` checkpoints, lease release, and singleflight isolation

Long-running compute and I/O pipelines across `cogzilla-tiler`, `cogzilla-zarr`, `cogzilla-parquet`, and `cogzilla-zonal` share cooperative `CancelProbe` checkpoints defined in [crates/cogzilla-io/src/cancellation.rs](../../../crates/cogzilla-io/src/cancellation.rs) (#2557).

## Invariants

1. **Never swallow `Cancelled` as partial success or missing data:**
   - Mosaic sampling, empty-stats description resolution, and PMTiles 3×3 halo assembly must abort immediately on `Cancelled` rather than treating the cancelled scene, asset, or neighbor tile as missing/skippable.
2. **Release working-memory and admission leases on cancellation:**
   - Inner decode/fold/chunk loops (Parquet row-group projection, mosaic scene fold, Zarr chunk window fetch) must probe `CancelProbe` and drop admitted memory/concurrency leases immediately when cancelled.
3. **Leader cancellation must never hang or poison live singleflight followers:**
   - In `auto_rescale`, cancelling the singleflight leader must wake/hand off to waiting samplers instead of deadlocking them.
   - In Zarr range flights (`store_adapter`), an owner's cancellation error must never be published to live followers sharing the same flight.
4. **Preserve `WorkError` / `Cancelled` across crate error boundaries:**
   - Cross-crate error conversions (`TilerError` ↔ `ZarrError` / `IoError` / `ParquetError`) must preserve cancellation and work-budget variants rather than flattening them into generic I/O or corrupt-data errors.

## Verify

```bash
RUST_MIN_STACK=8388608 cargo test -p cogzilla-parquet --locked cancelled_page_decode
RUST_MIN_STACK=8388608 cargo test -p cogzilla-tiler --locked --features mosaic,zarr,pmtiles,pgstac cancelled
```
