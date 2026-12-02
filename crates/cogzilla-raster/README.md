# cogzilla-raster

Format-agnostic raster vocabulary shared across all [Cogzilla](https://github.com/moradology/cogzilla) crates.

`cogzilla-raster` has zero runtime dependencies so TIFF, Zarr, codec, projection, kernel, I/O, GPU, and server crates share one canonical definition of pixel sample types, 2D geotransforms, bounding boxes, SIMD-aligned decoded band slabs, and algorithm descriptors.

## Main Public Entry Points

- `SampleType` (`from_numpy_name`, `bytes_per_sample`, `FromStr`) — pixel data types (`Uint8`..`Float64`, complex types).
- `Affine2D` (`from_gdal`, `to_gdal`, `forward`, `invert`) — 2D pixel-to-CRS affine transforms.
- `Bounds`, `Size`, `PixelWindow`, `ValueRange`, `ByteRange`, `BandIndex`, `Crs` — strongly typed spatial and byte-range primitives.
- `BandData`, `BandData::sample`, `BandValidity`, `Sample`, `SampleValue`, `AlignedF32Slab`, `DecodedBand`, `DecodedTile` — 64-byte SIMD-aligned decoded raster storage and checked sample access.
- `TileCoord`, `tile_bounds_3857`, `lonlat_deg_to_mercator`, `mercator_to_lonlat_deg` — Web Mercator (`EPSG:3857`) helpers.
- `GeoKeys`, `GcpPoly`, `fit_gcps`, `RpcCoeffs` — GeoTIFF georeferencing metadata structures.
- `DemAlgorithm`, `CurvatureKind`, `OpennessKind`, `ComplexMode`, `SpeckleAlgorithm`, `PansharpenMethod`, `TemporalOp` — shared processing descriptors.

## Installation

```sh
cargo add cogzilla-raster
```

Requires Rust **1.88+**.

## Usage

```rust
use std::str::FromStr;
use cogzilla_raster::{Affine2D, SampleType};

let gt = [500_000.0, 10.0, 0.0, 4_500_000.0, 0.0, -10.0];
let affine = Affine2D::from_gdal(gt);
assert_eq!(affine.to_gdal(), gt);
assert_eq!(affine.forward(0.5, 0.5), (500_005.0, 4_499_995.0));

let dtype = SampleType::from_str("uint16")?;
assert_eq!(dtype, SampleType::Uint16);
assert_eq!(dtype.bytes_per_sample(), 2);
# Ok::<(), cogzilla_raster::ParseEnumError>(())
```

## Features & Toolchain Requirements

- **No Cargo features**: pure Rust with zero external dependencies.
- **No native C toolchain required**: works out of the box on native targets and `wasm32-unknown-unknown`.

## Pre-1.0 Compatibility

`cogzilla-raster` is in the `0.x` pre-1.0 release series. Public types and traits may evolve between minor `0.x` versions; pin to a minor series (for example `0.14`) when embedding.

## Links

- Documentation: https://docs.rs/cogzilla-raster
- Repository: https://github.com/moradology/cogzilla
- License: [MIT](https://github.com/moradology/cogzilla/blob/main/LICENSE)
