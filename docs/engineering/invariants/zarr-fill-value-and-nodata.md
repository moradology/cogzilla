---
title: Zarr v2 vs. v3 fill_value and nodata semantics
kind: invariant
crates:
  - cogzilla-zarr
  - cogzilla-server
  - cogzilla-tiler
paths:
  - crates/cogzilla-zarr/src/fill.rs
  - crates/cogzilla-zarr/src/geo.rs
  - crates/cogzilla-zarr/src/meta.rs
  - crates/cogzilla-tiler/src/zarr/tests.rs
  - crates/cogzilla-zarr/src/reader.rs
  - crates/cogzilla-zarr/src/reader/tests.rs
  - crates/cogzilla-zarr/tests/zarr_logical_window_oracle.rs
  - crates/cogzilla-server/tests/zarr_suite/zarr_api.rs
enforced_by:
  - crates/cogzilla-zarr/src/codecs/tests.rs::storage_hex_fill_must_match_declared_precision
  - crates/cogzilla-zarr/src/reader/tests.rs::v2_null_fill_numeric_zero_3006
  - crates/cogzilla-zarr/src/reader/tests.rs::v2_null_fill_respects_cf_masks_3006
  - crates/cogzilla-tiler/src/zarr/tests.rs::zarr_v2_null_fill_sparse_axes_and_data_3006
  - crates/cogzilla-zarr/src/reader/tests.rs::zarr_v3_unwritten_chunk_materializes_valid_storage_fill_1878
  - crates/cogzilla-zarr/src/reader/tests.rs::zarr_v3_storage_fill_value_does_not_mask_written_zeros
  - crates/cogzilla-zarr/tests/zarr_logical_window_oracle.rs::zarr_v3_plain_fill_value_stays_valid_while_v2_fill_value_masks_missing_chunk
  - crates/cogzilla-server/tests/zarr_suite/zarr_api.rs::zarr_v3_fill_value_not_nodata_1276
---

# Zarr v2 vs. v3 `fill_value` and nodata semantics

Cogzilla interprets storage fill and pixel validity separately. The version and the presence of a non-null fill determine how an unwritten chunk is read. See [docs/zarr-integration.md](../../zarr-integration.md) for overall Zarr format support.

## Invariants

1. **Zarr v3 storage `fill_value` is valid data, not nodata:** [Zarr v3 requires a storage fill](https://zarr-specs.readthedocs.io/en/latest/v3/core/index.html#fill-value). Unwritten v3 chunks and missing shard inner chunks materialize the storage `fill_value` as valid pixels. Masking occurs only via CF `_FillValue`, `missing_value`, `valid_range`, an explicit `nodata` override, or `NaN` (#1878).
2. **Written samples matching v3 `fill_value` stay valid:** A written `0` (or other value equal to the storage fill) must never be masked unless CF metadata declares it as nodata (#1276).
3. **Explicit v2 fill** — CF reads mask unwritten chunks and written samples matching a non-null storage `fill_value`, including explicit zero.
4. **Null v2 fill** — The [v2 specification](https://zarr-specs.readthedocs.io/en/latest/v2/v2.0.html#chunks) leaves these missing chunks undefined. For compatibility with zarr-python 3.4.2, which omits all-zero chunks by default, read missing numeric coordinates and data as packed zero (#3006). Apply the same CF masks and scaling as for a written zero. Keep the declared fill absent so zero stays valid unless independently masked. This fallback excludes string coordinates.
5. **Lazy fill materialization:** Do not eagerly decode the fill value or allocate full padded tiles for edge chunks—materialize the fill lazily only when an absent chunk is encountered.
6. **Hexadecimal storage fills** require 4, 8 or 16 hex digits for float16, float32 or float64 respectively. Complex fills use the width of each component. CF `missing_value` lists can contain sentinels of different precisions.

## Verify

```bash
RUST_MIN_STACK=8388608 cargo test -p cogzilla-zarr --locked fill
RUST_MIN_STACK=8388608 cargo test -p cogzilla-tiler --lib --locked -- zarr_v2_null_fill
RUST_MIN_STACK=8388608 cargo test -p cogzilla-server --test zarr_suite --locked zarr_v3_fill_value_not_nodata_1276
```
