---
title: ML chip atomic output cleanup and continue_on_error parity
kind: invariant
crates:
  - cogzilla-ml
paths:
  - crates/cogzilla-ml/src/chip.rs
  - crates/cogzilla-ml/src/chip/tests.rs
  - crates/cogzilla-ml/tests/end_to_end.rs
enforced_by:
  - crates/cogzilla-ml/src/chip/tests.rs::run_chip_webdataset_tar_atomic_write_and_overwrite_leave_no_part_or_tmp_files
  - crates/cogzilla-ml/src/chip/tests.rs::run_chip_webdataset_tar_error_cleans_up_part_file_and_preserves_existing_shard
  - crates/cogzilla-ml/src/chip/tests.rs::run_chip_webdataset_tar_drop_cancels_cleanly_and_unlinks_part_file
  - crates/cogzilla-ml/src/chip/tests.rs::write_dir_patch_atomic_write_overwrite_and_failure_cleanup
  - crates/cogzilla-ml/src/chip/tests.rs::run_pipe_with_store_honors_continue_on_error
  - crates/cogzilla-ml/tests/end_to_end.rs::patch_error_includes_patch_id_and_modality_and_continue_on_error_records_failures
---

# ML chip atomic output cleanup and `continue_on_error` parity

`cogzilla-ml chip` and `cogzilla-ml pipe` stream large training datasets where partial shards, leaked temp files, or inconsistent failure handling silently corrupt downstream ML loaders.

## Invariants

1. **Atomic shard & patch writes with zero leaked `.part`/`.tmp` files:** WebDataset `.tar` shards and directory-mode outputs (`SafeTensorsDir`, GeoTIFF) must write to staging files and rename atomically on completion. On error, failed rename, or future drop/cancellation, staging `.part`/`.tmp.*` files must be unlinked and any previously completed shard left intact.
2. **`continue_on_error` parity across `chip` and `pipe` (#2582):** Both `run_chip_with_store` and `run_pipe_with_store` must abort on patch evaluation errors when `continue_on_error = false`, and record failed patches (preserving `patch_id` and modality context) while still emitting valid patches when `continue_on_error = true`.
3. **Caller `ByteStore` propagation & catalog reuse (#2553):** `open_mosaic_catalog` must pass the caller's `ByteStore` into `GeoparquetCatalog::open` (never open an unconfigured default store) and reuse cached static URI-backed catalogs across patches.

## Verify

```bash
RUST_MIN_STACK=8388608 cargo test -p cogzilla-ml --locked chip::tests
RUST_MIN_STACK=8388608 cargo test -p cogzilla-ml --locked --test end_to_end continue_on_error
```
