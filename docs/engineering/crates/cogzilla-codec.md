---
title: cogzilla-codec
kind: crate
crates:
  - cogzilla-codec
paths:
  - crates/cogzilla-codec
---

# `cogzilla-codec`

Owns byte-level decompression and compression (Deflate/Gzip, Zstd, Brotli, LZW, PackBits), image codecs (PNG, JPEG, WebP, JPEG-XL, LERC), TIFF predictors, varints, and checked typed block decoding from a `BlockLayout`. It does NOT parse TIFF/COG containers or IFDs (that is `cogzilla-tiff`), and does not own sample-type or affine vocabulary (that is `cogzilla-raster`).

## Module map

- `src/lib.rs` — `CompressionCodec`, `CodecError` (→ `ErrorKind`), `inflate_into`, `zstd_into`, `decompress_zstd_limited`, thread-local codec state and scratch
- `src/block.rs` — `decode_block`, `BlockDecodeOptions`, `DecodedBlock`, `DecodedBlockBand` (`block/tests.rs`)
- `src/layout.rs` — `BlockLayout`, `MaskBlockLayout`, `Compression`, `Predictor`, `PlanarConfig`, `ByteOrder`, `YCbCrParams`
- `src/predictor/` — `mod.rs` plus `pred1.rs`, `pred2.rs`, `pred3.rs`; f16 helpers
- `src/lzw.rs` — adapter for `tifflzw`
- `src/png.rs` — `decode_png_image`, `decode_png_rgba` via `pnjet`
- `src/jpeg420.rs` — libjpeg-exact sequential YCbCr 4:2:0 decode for any scan layout and component IDs; other streams fall back to `zune-jpeg` (`jpeg420/tests.rs`)
- `src/jxl.rs` — JPEG-XL decode (feature `jxl`)
- `src/unshuffle.rs` — byte-unshuffle for predictor/shuffled blocks
- `src/varint.rs` — protobuf-style `encode_varint_u64` / `decode_varint_u64` (`varint/tests.rs`)
- `tests/checked_decode_block_1263.rs`, `tests/jpeg_2995.rs`, `tests/jpeg_3342.rs`, `tests/lerc_compat_1179.rs` — integration tests

## Key types and entrypoints

- `decode_block` — checked typed block decode with nodata, returns `DecodedBlock`
- `decode_tile` / `decode_tile_rows` / `decode_mask_tile` — low-level tile and mask decoding
- `CompressionCodec` — unified `compress` / `decompress(data, max_bytes)` with size caps
- `inflate_to_vec`, `zstd_to_vec`, `decompress_gzip_limited`, `decompress_brotli_limited` — bounded decompression
- `decode_image`, `decode_jpeg_image`, `decode_webp_image`, `decode_terrain_tile` — image and DEM tile decoding
- `with_codec_scratch` — reusable thread-local byte scratch buffer
- `CodecError` — error type; `kind()` maps to `ErrorKind::{Corrupt, Unsupported, LimitExceeded}`
- Feature flags: `deflate`, `zstd`, `brotli`, `jpeg`, `webp`, `jxl`, `lerc`, `c-codecs` (libdeflater/zstd-sys/libwebp, non-wasm)

## Decode completion

Use `CompressionCodec::decode_exact` for a known output length and `decompress` for a bounded, variable-length stream. A complete Zstd decode drains every frame, verifies each declared checksum, and enforces one byte budget across frames. `decode_prefix` returns a `DecodedPrefix` only when all requested leading bytes are available. On `None`, fetch the complete payload. Checksummed Zstd frames require that full read.

`TileDecodeMode::Unmasked` preserves the samples returned by the LERC decoder. The other modes apply intrinsic LERC validity even when they skip alpha masking.

## Related invariants

- [Float predictor NaN and zero-stat canonicalization across scalar and SIMD](../invariants/codec-float-predictor-nan-canonicalization.md)
- [Nodata and validity mask precision across raster, kernel, and GeoTIFF](../invariants/raster-nodata-mask-precision.md)

## Verify

```bash
RUST_MIN_STACK=16777216 cargo test -p cogzilla-codec --locked
```
