---
title: Zarr v2 vs. v3 fill_value and nodata semantics
kind: invariant
crates:
  - cogzilla-zarr
  - cogzilla-server
paths:
  - crates/cogzilla-zarr/src/reader.rs
  - crates/cogzilla-zarr/src/reader/tests.rs
  - crates/cogzilla-zarr/tests/zarr_logical_window_oracle.rs
  - crates/cogzilla-server/tests/zarr_suite/zarr_api.rs
enforced_by:
  - crates/cogzilla-zarr/src/reader/tests.rs::zarr_v3_unwritten_chunk_materializes_valid_storage_fill_1878
  - crates/cogzilla-zarr/src/reader/tests.rs::zarr_v3_storage_fill_value_does_not_mask_written_zeros
  - crates/cogzilla-zarr/tests/zarr_logical_window_oracle.rs::zarr_v3_plain_fill_value_stays_valid_while_v2_fill_value_masks_missing_chunk
  - crates/cogzilla-server/tests/zarr_suite/zarr_api.rs::zarr_v3_fill_value_not_nodata_1276
---

# Zarr v2 vs. v3 `fill_value` and nodata semantics

Zarr v2 and Zarr v3 assign opposite validity semantics to `fill_value`. Sharing a single "fill → nodata" path silently masks valid pixels in v3 or exposes invalid pixels in v2. See [docs/zarr-integration.md](../../zarr-integration.md) for overall Zarr format support.

## Invariants

1. **Zarr v3 storage `fill_value` is valid data, not nodata:** Unwritten v3 chunks and missing shard inner chunks materialize the storage `fill_value` as valid pixels. Masking occurs only via CF `_FillValue`, `missing_value`, `valid_range`, an explicit `nodata` override, or `NaN` (#1878).
2. **Written samples matching v3 `fill_value` stay valid:** A written `0` (or other value equal to the storage fill) must never be masked unless CF metadata declares it as nodata (#1276).
3. **Zarr v2 `fill_value` is CF nodata:** Missing chunks in v2 arrays are invalid/masked, so v2 and v3 must keep distinct missing-chunk validity logic.
4. **Lazy fill materialization:** Do not eagerly decode the fill value or allocate full padded tiles for edge chunks—materialize the fill lazily only when an absent chunk is encountered.

## Verify

```bash
RUST_MIN_STACK=8388608 cargo test -p cogzilla-zarr --locked fill
RUST_MIN_STACK=8388608 cargo test -p cogzilla-server --test zarr_suite --locked zarr_v3_fill_value_not_nodata_1276
```
