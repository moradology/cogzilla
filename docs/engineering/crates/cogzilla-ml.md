---
title: cogzilla-ml
kind: crate
crates:
  - cogzilla-ml
paths:
  - crates/cogzilla-ml
---

# `cogzilla-ml`

Standalone, zero-unsafe GeoAI CLI (`cogzilla-ml` binary) for raster chip extraction, stitching, and tensor export to SafeTensors and WebDataset `.tar`. It owns chip selection and ordering, Hann-blended stitching, Morton sharding, and local SafeTensors framing. It does not own raster decoding or reprojection; those come from `cogzilla-tiler`.

## Module map

- `src/main.rs` — CLI entrypoint; `Commands` enum and clap argument definitions
- `src/lib.rs` — library root, `MlError`, and the doctest example
- `src/chip.rs` (+ `chip/tests.rs`) — patch selection, ordering, SafeTensors/sidecar encoding, tar writing
- `src/stitch.rs` (+ `stitch/tests.rs`) — `BlendMode`, `StitchConfig`, Hann weights, patch loading
- `src/recipe.rs` (+ `recipe/tests.rs`) — recipe parsing
- `src/manifest.rs` (+ `manifest/tests.rs`) — manifest generation
- `src/sample.rs` (+ `sample/tests.rs`) — sampling
- `src/stats.rs` (+ `stats/tests.rs`) — statistics over patches
- `src/inspect.rs` (+ `inspect/tests.rs`) — inspection of produced artifacts
- `src/morton.rs` (+ `morton/tests.rs`) — `morton2d`, `parse_shard_spec`
- `src/tensor.rs` (+ `tensor/tests.rs`) — `encode_safetensors` / `decode_safetensors`, WebDataset framing
- `src/zones_loader.rs` (+ `zones_loader/tests.rs`) — zone geometry loading (parquet input)
- `tests/end_to_end.rs` — CLI end-to-end tests

## Key types and entrypoints

- `ChipConfig`, `ChipFormat` (`chip.rs`) — chip extraction configuration and output format
- `select_and_order_patches` (`chip.rs`) — patch selection and ordering
- `encode_modality_safetensors`, `encode_label_safetensors` (`chip.rs`) — tensor encoding
- `write_patch_to_tar` (`chip.rs`) — WebDataset tar output
- `StitchConfig`, `BlendMode`, `StitchOutputFormat` (`stitch.rs`) — stitching configuration
- `load_stitch_patches`, `hann_weight_1d` (`stitch.rs`) — stitching primitives
- `encode_safetensors`, `decode_safetensors` (`tensor.rs`) — SafeTensors framing
- `parse_shard_spec`, `morton2d` (`morton.rs`) — shard addressing
- `MlError` (`lib.rs`) — crate error type

## Related invariants

- [ML chip atomic output cleanup and continue_on_error parity](../invariants/ml-chip-atomic-output-and-error-handling.md)
- [Parquet untrusted-input bounds and pre-allocation checks](../invariants/parquet-untrusted-input-bounds.md)

## Verify

```bash
cargo test -p cogzilla-ml
```
