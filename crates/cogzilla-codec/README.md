# cogzilla-codec

Raster tile decompression and general-purpose compression codecs for the [Cogzilla](https://github.com/moradology/cogzilla) workspace.

Provides unified Deflate/Gzip, Zstd, Brotli, LZW, PackBits, JPEG, PNG, WebP, LERC, and JPEG-XL decoding, TIFF horizontal/floating-point predictors, and protobuf varint helpers without depending on a container parser.

## Main Public Entry Points

- `CompressionCodec` (`compress`, `decompress`) — unified compression/decompression API with `CodecError` reporting.
- `decode_block`, `BlockDecodeOptions`, `DecodedBlock`, `DecodedBlockBand` — checked typed raster block decoding with bounds, nodata, and predictor handling.
- `decode_tile`, `decode_tile_rows`, `decode_mask_tile`, `BlockLayout`, `MaskBlockLayout` — decode compressed TIFF/raster tiles, strips, and internal masks into typed band buffers.
- `decode_image`, `decode_png_image`, `decode_jpeg_image`, `decode_webp_image`, `decode_terrain_tile` — PNG, JPEG, WebP, and elevation-encoded terrain tile decoding.
- `inflate_into`, `zstd_into`, `brotli_to_vec`, `with_codec_scratch` — low-level stream decompression and reusable thread-local scratch buffers.
- `encode_varint_u64` / `decode_varint_u64` — protobuf-compatible varint encoding helpers.

## Installation

```sh
cargo add cogzilla-codec
```

For a pure-Rust build with no C compiler required (also suitable for `wasm32-unknown-unknown`):

```sh
cargo add cogzilla-codec --no-default-features --features all-pure
```

Requires Rust **1.88+**.

## Usage

```rust
use cogzilla_codec::{CompressionCodec, decode_varint_u64, encode_varint_u64};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut buf = Vec::new();
    encode_varint_u64(300, &mut buf);
    let mut pos = 0;
    assert_eq!(decode_varint_u64(&buf, &mut pos), Ok(300));

    let compressed = CompressionCodec::Deflate.compress(b"cogzilla-tile-payload", 6)?;
    let restored = CompressionCodec::Deflate.decompress(&compressed, 64)?;
    assert_eq!(restored, b"cogzilla-tile-payload");
    Ok(())
}
```

## Features & Toolchain Requirements

- `default` = `["all-pure", "c-codecs", "jxl-encode"]`
- `jxl-encode` — enables JPEG XL encoding via `jxlite`.
- `c-codecs` — enables C-accelerated `libdeflater`, `zstd-sys`, and `libwebp-sys` on non-WASM targets (**requires a C compiler**).
- `all-pure` — enables all pure-Rust codecs: `deflate` (`flate2`), `zstd` (`blosc-decode`), `brotli`, `jpeg` (`zune-jpeg`), `webp` (`image-webp`), `jxl` (`jxl-oxide`/`jxl-render`), and `lerc` (`lerc-core`/`lerc-reader`).
- Individual format features (`deflate`, `zstd`, `brotli`, `jpeg`, `webp`, `jxl`, `lerc`) can be selected with `--no-default-features` for minimal pure-Rust builds.

## Pre-1.0 Compatibility

`cogzilla-codec` is in the `0.x` pre-1.0 release series. Public APIs and feature sets may change between minor `0.x` releases; pin to a minor series (for example `0.14`) and review release notes on upgrade.

## Links

- Documentation: https://docs.rs/cogzilla-codec
- Repository: https://github.com/moradology/cogzilla
- License: [MIT](https://github.com/moradology/cogzilla/blob/main/LICENSE)
