# cogzilla-tiff

Zero-unsafe Cloud Optimized GeoTIFF (COG), BigTIFF, GeoKeys, GCP, and RPC metadata parser and GeoTIFF/COG writer for [Cogzilla](https://github.com/moradology/cogzilla).

Parses Classic TIFF and BigTIFF headers, IFD chains, internal transparency masks, and geospatial metadata from contiguous buffers or sparse async range fetches, and provides checked block descriptors and a GeoTIFF/COG writer.

## Main Public Entry Points

- `parse_cog`, `HeaderBytes::parse`, `CogIndex`, `IfdMeta`, `TiffError` — parse TIFF/BigTIFF/COG metadata from slices or sparse range fetches.
- `CogIndex::block`, `TiffBlock`, `TiffBlock::decode_from_slice`, `DecodedTiffBand` — checked tile/strip lookup and typed sample decoding.
- `CogIndex::epsg`, `GeoKeys`, `MaskIfdMeta`, `fit_gcps`, `RpcCoeffs` — CRS, mask IFD, GCP, and RPC metadata access.
- `geotiff::try_write_geotiff`, `geotiff::try_write_geotiff_with_options`, `geotiff::try_write_geotiff_affine_with_options`, `geotiff::try_write_geotiff_tiled_with_options`, `geotiff::GeoTiffWriteOptions` — write uncompressed, DEFLATE, or ZSTD GeoTIFFs/COGs.
- `geotiff::encode_geotiff_rgba`, `geotiff::encode_geotiff_f32` — convenience GeoTIFF encoders.

## Installation

```sh
cargo add cogzilla-tiff
```

For a pure-Rust build with no C compiler required (also suitable for `wasm32-unknown-unknown`):

```sh
cargo add cogzilla-tiff --no-default-features --features full-codecs,writer
```

Requires Rust **1.88+**.

## Usage

The example also requires `cargo add cogzilla-raster`.

```rust
use cogzilla_raster::{BandIndex, SampleValue};
use cogzilla_tiff::geotiff::encode_geotiff_f32;
use cogzilla_tiff::parse_cog;

fn main() -> Result<(), cogzilla_tiff::TiffError> {
    let values: [f32; 4] = [10.0, 20.0, 30.0, 40.0];
    let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let tiff = encode_geotiff_f32(2, 2, &raw, [0.0, 0.0, 2.0, 2.0], 4326, false);

    let index = parse_cog(&tiff)?;
    assert_eq!(index.epsg(), Some(4326));
    let block = index
        .block(0, (0, 0), BandIndex::new(1).unwrap())?
        .expect("populated tile");
    let decoded = block.decode_from_slice(&tiff)?;
    let first = decoded.sample(0).expect("pixel (0, 0)");
    assert!(first.valid);
    assert_eq!(first.value, SampleValue::F32(10.0));
    Ok(())
}
```

## Features & Toolchain Requirements

- `default` = `["c-codecs", "full-codecs", "writer"]`
- `c-codecs` — enables C-accelerated Deflate/Zstd/WebP decoding via `cogzilla-codec/c-codecs` (**requires a C compiler** on non-WASM targets).
- `full-codecs` — enables all pure-Rust codecs (`deflate`, `zstd`, `brotli`, `jpeg`, `webp`, `jxl`, `lerc`) via `cogzilla-codec/all-pure`.
- `writer` — enables the GeoTIFF encoders and the `bytes` dependency.
- `--no-default-features` keeps parsing and core decoding without the writer or optional codecs. Enable `deflate`, `zstd`, `jpeg` or `webp` individually as needed.

Zstd encoding requires `zstd` and `c-codecs` on a native target. Convenience writers fall back to Deflate, then to uncompressed output. Use `options.require_compression()?` or a `try_write_geotiff_*` writer to require the requested codec.

## Pre-1.0 Compatibility

`cogzilla-tiff` is in the `0.x` pre-1.0 release series. Public APIs may change between minor `0.x` releases; pin to a minor series (for example `0.14`) when embedding.

## Links

- Documentation: https://docs.rs/cogzilla-tiff
- Repository: https://github.com/moradology/cogzilla
- License: [MIT](https://github.com/moradology/cogzilla/blob/main/LICENSE)
