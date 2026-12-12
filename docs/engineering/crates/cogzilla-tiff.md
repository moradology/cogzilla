---
title: cogzilla-tiff
kind: crate
crates:
  - cogzilla-tiff
paths:
  - crates/cogzilla-tiff
---

# `cogzilla-tiff`

Owns the `#![forbid(unsafe_code)]` TIFF/BigTIFF/COG container layer: header and IFD parsing (buffer and sparse range fetch), tag and GeoKey interpretation, tile/strip addressing, typed block decode via `cogzilla-codec`, GCP/RPC metadata, and GeoTIFF/COG writers. It does NOT implement compression codecs (that is `cogzilla-codec`) or the shared sample/affine vocabulary (that is `cogzilla-raster`).

## Module map

- `src/lib.rs` — crate root and re-exports (`parse_cog`, `CogIndex`, `TiffError`)
- `src/parser.rs` — `parse_cog`, `parse_cog_sparse`, `parse_cog_sparse_batch`, `parse_gdal_nodata` (`parser/tests.rs`)
- `src/types.rs` — `CogIndex`, `IfdMeta`, `MaskIfdMeta`, `TileLocation`, `TiffError` (`types/tests.rs`)
- `src/tags.rs` — TIFF tag constants and parsing helpers
- `src/block.rs` — `TiffBlock`, `DecodedTiffBand`, mask/validity sidecar planning (`block/tests.rs`)
- `src/geotiff.rs` — GeoTIFF/COG writers (`try_write_geotiff*`, `encode_geotiff_*`); `src/geotiff/` holds `writer_tests.rs`, `golden_tests.rs`, `retype_tests.rs`, `cog_compressed_tests.rs`
- `src/gcp.rs` — GCP tiepoint parsing (`fit_gcps` re-export)
- `src/rpc.rs` — RPC tag 50844 and `_rpc.txt` parsing (`rpc/tests.rs`)
- `src/gdal_meta.rs` — GDAL metadata XML (`gdal_meta/tests.rs`)
- `src/fixture.rs` — test fixtures, compiled under `test` or `test-util`
- `tests/checked_block_read_and_write_validation_1229.rs` — integration test
- `tests/codec_parity.rs` — repo-only parity test (excluded from the published package)

## Key types and entrypoints

- `parse_cog(&[u8]) -> CogIndex` — parse a COG/BigTIFF from a contiguous buffer
- `parse_cog_sparse` / `parse_cog_sparse_batch` — parse from byte-range fetches
- `CogIndex::block(ifd, (col,row), BandIndex)` — checked tile/strip lookup returning `TiffBlock`
- `TiffBlock::decode_from_slice` — typed decode into `DecodedTiffBand`
- `IfdMeta::tile` — compressed tile byte range (`TileLocation`)
- `CogIndex::epsg` — EPSG from GeoKeys
- `geotiff::try_write_geotiff_with_options`, `geotiff::try_write_geotiff_tiled_with_options`, `GeoTiffWriteOptions` — writers
- `geotiff::encode_geotiff_f32`, `encode_geotiff_rgba`, `encode_geotiff_from_f32_npy` — in-memory encoders
- `rpc::parse_rpc_tag_50844`, `rpc::parse_rpc_rpb` — RPC parsing

## Related invariants

- [TIFF/BigTIFF parser hostile-input bounds and multi-page IFD classification](../invariants/tiff-parser-hostile-ifd-and-multipage.md)
- [Nodata and validity mask precision across raster, kernel, and GeoTIFF](../invariants/raster-nodata-mask-precision.md)
- [Crate dependency boundaries and ratchets](../invariants/crate-boundaries.md)

## Verify

```bash
RUST_MIN_STACK=8388608 cargo test -p cogzilla-tiff --locked
```
