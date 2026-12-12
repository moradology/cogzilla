---
title: ML chip atomic output cleanup and continue_on_error parity
kind: invariant
crates:
  - cogzilla-ml
paths:
  - crates/cogzilla-ml/src/chip.rs
  - crates/cogzilla-ml/src/chip/tests.rs
  - crates/cogzilla-ml/src/manifest.rs
  - crates/cogzilla-ml/src/manifest/tests.rs
  - crates/cogzilla-ml/tests/end_to_end.rs
enforced_by:
  - crates/cogzilla-ml/src/manifest/tests.rs::write_atomic_creates_exact_bytes_and_leaves_no_temp_files
  - crates/cogzilla-ml/src/manifest/tests.rs::write_atomic_overwrites_existing_file_atomically_without_stray_temps
  - crates/cogzilla-ml/src/manifest/tests.rs::write_atomic_failure_preserves_existing_target_and_cleans_up_temp
  - crates/cogzilla-ml/src/manifest/tests.rs::write_atomic_concurrent_writers_do_not_collide_or_leak_temps
  - crates/cogzilla-ml/src/chip/tests.rs::run_chip_webdataset_tar_atomic_write_and_overwrite_leave_no_part_or_tmp_files
  - crates/cogzilla-ml/src/chip/tests.rs::run_chip_webdataset_tar_error_cleans_up_part_file_and_preserves_existing_shard
  - crates/cogzilla-ml/src/chip/tests.rs::run_chip_webdataset_tar_drop_cancels_cleanly_and_unlinks_part_file
  - crates/cogzilla-ml/src/chip/tests.rs::write_dir_patch_atomic_write_overwrite_and_failure_cleanup
  - crates/cogzilla-ml/src/chip/tests.rs::run_pipe_with_store_honors_continue_on_error
  - crates/cogzilla-ml/tests/end_to_end.rs::patch_error_includes_patch_id_and_modality_and_continue_on_error_records_failures
---

# ML chip atomic output cleanup and `continue_on_error` parity

`cogzilla-ml` (`manifest`, `chip`, `pipe`, `stitch`, `stats`) writes manifests, shards, patches, and stitched rasters where partial files, torn concurrent writes, leaked temps, or inconsistent failure handling silently corrupt downstream ML loaders.

## Invariants

1. **Shared `TempFileGuard` / `write_atomic` primitive (`manifest.rs`) with zero leaked `.part`/`.tmp` files:** All artifact writers (manifests, WebDataset `.tar` shards, `SafeTensorsDir`/GeoTIFF patches, stitched outputs, stats JSON) must stage via `manifest::TempFileGuard::sibling` (`File::create_new` on `<ext>.<suffix>.<pid>.<seq>`, falling back to `part` when extensionless) and publish via `rename`. Bind `TempFileGuard` before the `File` handle so `File` drops/closes before `TempFileGuard::drop` unlinks on error, rename failure, or future cancellation; concurrent writers to the same target must never collide or produce torn bytes, and failures must leave any existing target intact.
2. **`continue_on_error` parity across `chip` and `pipe` (#2582):** Both `run_chip_with_store` and `run_pipe_with_store` must abort on patch evaluation errors when `continue_on_error = false`, and record failed patches (preserving `patch_id` and modality context) while still emitting valid patches when `continue_on_error = true`.
3. **Caller `ByteStore` propagation & catalog reuse (#2553):** `open_mosaic_catalog` must pass the caller's `ByteStore` into `GeoparquetCatalog::open` (never open an unconfigured default store) and reuse cached static URI-backed catalogs across patches.

## Verify

```bash
RUST_MIN_STACK=8388608 cargo test -p cogzilla-ml --locked manifest::tests
RUST_MIN_STACK=8388608 cargo test -p cogzilla-ml --locked chip::tests
RUST_MIN_STACK=8388608 cargo test -p cogzilla-ml --locked --test end_to_end continue_on_error
```
