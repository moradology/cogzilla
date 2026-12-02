# cogzilla-zonal

Exact analytical (`exactextract`-style) scanline zonal statistics, band statistics, deterministic histograms, streaming vector zone sources, and `GeoBox` vector label burning for [Cogzilla](https://github.com/moradology/cogzilla).

Computes unweighted and sub-pixel fractional-coverage / ellipsoidal-area-weighted raster reductions and burns FlatGeobuf/GeoParquet/GeoJSON vector zones onto raster grids for analytics and GeoAI label generation.

## Main Public Entry Points

- `BandStats`, `StatsOptions`, `compute_f64_band_stats`, `compute_f32_band_stats`, `compute_exact_grid_polygon_stats`, `PolygonMask`, `quantile_linear_type7` — band and polygon zonal statistics.
- `BandHistogram`, `Binner`, `AscendingBins` — linear and custom-edge histogram builders.
- `zones`, `ZoneSource`, `ZoneFeature`, `ZoneGeometry`, `FgbZoneSource`, `GeoparquetZoneSource` *(requires `parquet`)* — streaming spatial-index vector zone readers.
- `burn_zones_to_grid`, `burn_zone_iter_to_grid`, `BurnMode`, `BurnedLabels` — vector-to-raster mask, class-ID, instance-ID, and fractional-coverage burning.

## Installation

```sh
cargo add cogzilla-zonal
```

For a pure-Rust / `wasm32-unknown-unknown` build without native Tokio I/O:

```sh
cargo add cogzilla-zonal --no-default-features --features parquet
```

Requires Rust **1.88+**.

## Usage

```rust
use std::collections::BTreeMap;
use cogzilla_proj::CrsModel;
use cogzilla_raster::Affine2D;
use cogzilla_zonal::{
    BurnMode, BurnedLabels, StatsOptions, ZoneFeature, ZoneGeometry,
    burn_zones_to_grid, compute_f64_band_stats, quantile_linear_type7,
};

let sorted = [10.0, 20.0, 30.0, 40.0];
assert_eq!(quantile_linear_type7(&sorted, 0.5), 25.0);

let stats = compute_f64_band_stats(&[10.0, 20.0, f64::NAN, 30.0], "b1", &StatsOptions::default());
assert_eq!(stats["mean"], 20.0);
assert_eq!(stats["valid_pixels"], 3);

let zone = ZoneFeature {
    id: None,
    properties: BTreeMap::new(),
    geometry: ZoneGeometry::Polygon(vec![vec![
        [0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0], [0.0, 0.0],
    ]]),
    srid: None,
};
let affine = Affine2D { a: 1.0, b: 0.0, c: 0.0, d: 0.0, e: -1.0, f: 2.0 };
let burned = burn_zones_to_grid(
    &CrsModel::Geographic,
    affine,
    2,
    2,
    &[zone],
    &CrsModel::Geographic,
    BurnMode::Constant { fill_value: 1, background: 0, all_touched: false },
).unwrap();
assert_eq!(burned, BurnedLabels::I32 { data: vec![1, 1, 1, 1], width: 2, height: 2 });
```

## Features & Toolchain Requirements

- `default` = `["native-io", "parquet"]`
- `native-io` — enables `cogzilla-io/native-io` for remote/local async zone fetching.
- `parquet` — enables `GeoparquetZoneSource` via `cogzilla-parquet`.
- `test-util` — enables test helper utilities.
- Disable `native-io` for `wasm32` or pure in-memory computation without native I/O dependencies.

## Pre-1.0 Compatibility

`cogzilla-zonal` is in the `0.x` pre-1.0 release series. Public APIs may change between minor `0.x` releases; pin to a minor series (for example `0.14`) when embedding.

## Links

- Documentation: https://docs.rs/cogzilla-zonal
- Repository: https://github.com/moradology/cogzilla
- License: [MIT](https://github.com/moradology/cogzilla/blob/main/LICENSE)
