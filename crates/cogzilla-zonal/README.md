# cogzilla-zonal

Exact analytical (`exactextract`-style) scanline zonal statistics, band statistics, deterministic histograms, streaming vector zone sources, and `GeoBox` vector label burning for [Cogzilla](https://github.com/moradology/cogzilla).

Computes unweighted and sub-pixel fractional-coverage / ellipsoidal-area-weighted raster reductions and burns FlatGeobuf/GeoParquet/GeoJSON vector zones onto raster grids for analytics and GeoAI label generation.

## Main Public Entry Points

- **Band & tile statistics**: `BandStats`, `BandStatsAcc`, `BandStatsFinalize`, `TileTransformParams`, `TileStrideWindow`, `StatsOptions`, `compute_f64_band_stats`, `compute_f32_band_stats`, `compute_weighted_step_band_stats`, `quantile_linear_type7`.
- **Exact polygon & coverage-weighted zonal statistics**: `PolygonMask`, `WeightedStatsParams`, `compute_weighted_band_stats_with_params`, `compute_weighted_f64_band_stats_with_params`, `compute_exact_grid_polygon_stats`, `compute_exact_grid_polygon_stats_in_crs`, `StreamingZonalAcc`.
- **Histograms**: `BandHistogram`, `Binner`, `AscendingBins` — linear and custom-edge histogram builders.
- **Streaming zone sources**: `zones`, `ZoneSource`, `ZoneFeature`, `ZoneGeometry`, `FgbZoneSource`, `GeoparquetZoneSource` *(requires `parquet`)* — streaming spatial-index vector zone readers.
- **Vector-to-raster label burning**: `burn_zones_to_grid`, `burn_zone_iter_to_grid`, `BurnMode`, `BurnedLabels` — mask, class-ID, instance-ID, and fractional-coverage burning.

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
    BandStats, BurnMode, BurnedLabels, StatCount, StatScalar, StatsOptions, ZoneFeature,
    ZoneGeometry, burn_zones_to_grid, compute_weighted_step_band_stats, quantile_linear_type7,
};

let values = [10.0, 20.0, f64::NAN, 30.0];
let coverage = [1.0_f32, 0.5, 1.0, 0.5];
let stats: BandStats =
    compute_weighted_step_band_stats(&values, &coverage, "b1", &StatsOptions::default());
assert_eq!(stats.mean, Some(17.5));
assert_eq!(stats.sum, 35.0);
assert!(matches!(stats.min, Some(StatScalar::F64(10.0))));
assert!(matches!(stats.max, Some(StatScalar::F64(30.0))));
assert!(matches!(stats.valid_pixels, StatCount::Float(3.0)));
assert!(matches!(stats.masked_pixels, StatCount::Float(1.0)));

let sorted = [10.0, 20.0, 30.0, 40.0];
assert_eq!(quantile_linear_type7(&sorted, 0.5), 25.0);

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
