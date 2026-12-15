# cogzilla-raster

Format-agnostic raster vocabulary shared across all [Cogzilla](https://github.com/moradology/cogzilla) crates.

`cogzilla-raster` re-exports spatial primitives from `pure-proj-core` and `pure-proj-sensor` so TIFF, Zarr, codec, projection, kernel, I/O, GPU, and server crates share one canonical definition of pixel sample types, 2D geotransforms, bounding boxes, SIMD-aligned decoded band slabs, and algorithm descriptors.

Resolve `GeoKeys` through `cogzilla_proj::CrsModel::from_geokeys`. Projection
errors including `GeoKeyError` live in `cogzilla-proj`. Raster's `fit_gcps`
returns the sensor library's static error message on invalid input.

## Main Public Entry Points

- **Sample types & transforms**: `SampleType` (`from_numpy_name`, `bytes_per_sample`, `FromStr`), `Affine2D` (`from_gdal`, `to_gdal`, `forward`, `invert`, `matches_grid`), `DEFAULT_SUBPIXEL_TOLERANCE`, `ParseEnumError`.
- **Spatial & range vocabulary**: `Bounds`, `Size`, `PixelWindow`, `ValueRange`, `ByteRange`, `BandIndex`, `Crs`, `bboxes_intersect`.
- **Aligned raster slabs & checked samples**: `BandData` (`sample`), `BandValidity`, `Sample`, `SampleValue`, `AlignedF32Slab`, `DecodedBand`, `DecodedTile`, `BlockStats`.
- **Web Mercator (`EPSG:3857`)**: `TileCoord`, `tile_bounds_3857`, `tile_ground_dxy_3857`, `lonlat_deg_to_mercator`, `lonlat_deg_to_mercator_checked`, `mercator_to_lonlat_deg`.
- **Georeferencing**: `GeoKeys`, `GcpPoly`, `GcpFit`, `fit_gcps`, `RpcCoeffs`, `is_geographic_epsg`.
- **Algorithm descriptors**: `DemAlgorithm`, `CurvatureKind`, `OpennessKind`, `ComplexMode`, `SpeckleAlgorithm`, `PansharpenMethod`, `PansharpenParams`, `TemporalOp`.
- **Numeric utilities**: `is_valid_mask_sample`, `retype_value_with_mask`, `exact_i64_from_f64`, `exact_u64_from_f64`, `f32_npy_shape`.

## Installation

```sh
cargo add cogzilla-raster
```

Requires Rust **1.88+**.

## Usage

```rust
use std::str::FromStr;
use cogzilla_raster::{
    Affine2D, BandData, SampleType, SampleValue, TileCoord, tile_bounds_3857,
};

fn main() -> Result<(), cogzilla_raster::ParseEnumError> {
    let gt = [500_000.0, 10.0, 0.0, 4_500_000.0, 0.0, -10.0];
    let affine = Affine2D::from_gdal(gt);
    assert_eq!(affine.to_gdal(), gt);
    assert_eq!(affine.forward(0.5, 0.5), (500_005.0, 4_499_995.0));
    let inv = affine.invert().expect("non-singular transform");
    assert_eq!(inv.forward(500_005.0, 4_499_995.0), (0.5, 0.5));

    let dtype = SampleType::from_str("uint16")?;
    assert_eq!(dtype, SampleType::Uint16);
    assert_eq!(dtype.bytes_per_sample(), 2);

    let world = tile_bounds_3857(TileCoord::new(0, 0, 0));
    assert!(world.min_x < world.max_x && world.min_y < world.max_y);

    let band = BandData::U16 {
        data: vec![10, 0, 25].into_boxed_slice(),
        nodata: Some(0),
    };
    let s0 = band.sample(0).expect("index 0 in bounds");
    assert_eq!(s0.value, SampleValue::U16(10));
    assert!(s0.valid);
    assert!(!band.sample(1).expect("index 1 in bounds").valid);
    Ok(())
}
```

## Features & Toolchain Requirements

- The optional `geojson` feature enables `serde_json`. Spatial types come from `pure-proj-core` and `pure-proj-sensor` in every configuration.
- **No native C toolchain required**: works out of the box on native targets and `wasm32-unknown-unknown`.

## Pre-1.0 Compatibility

`cogzilla-raster` is in the `0.x` pre-1.0 release series. Public types and traits may evolve between minor `0.x` versions; pin to a minor series (for example `0.14`) when embedding.

## Links

- Documentation: https://docs.rs/cogzilla-raster
- Repository: https://github.com/moradology/cogzilla
- License: [MIT](https://github.com/moradology/cogzilla/blob/main/LICENSE)
