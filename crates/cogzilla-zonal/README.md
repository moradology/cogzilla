# cogzilla-zonal

Cogzilla's zonal statistics adapters combine the `exactcover` engine with CRS transforms,
GeoJSON geometry and raster band types. They compute fractional polygon coverage,
area-weighted statistics and histograms, and burn vector zones onto raster grids.

## Main Public Entry Points

- **Band & tile statistics**: `BandStats`, `BandStatsAcc`, `BandStatsFinalize`, `TileTransformParams`, `TileStrideWindow`, `StatsOptions`, `compute_f64_band_stats`, `compute_f32_band_stats`, `compute_f32_band_stats_typed`, `compute_weighted_step_band_stats`, `quantile_linear_type7`.
- **Exact polygon & coverage-weighted zonal statistics**: `PolygonMask`, `CoreStatsOptions`, `weighted_stats`, `ZonalWeights`, `compute_exact_grid_polygon_stats`, `compute_exact_grid_polygon_stats_in_crs`, `StreamingZonalAcc`.
- **Histograms**: `BandHistogram`, `HistogramSpec`, `Histogram`, `bin_edges`, `bin_of`.
- **Zone value types**: `ZoneFeature`, `ZoneGeometry`, `ZoneValue` — pure feature types; the streaming FlatGeobuf/GeoParquet readers live in `cogzilla-catalog::zones`.
- **Vector-to-raster label burning**: `burn_zones_to_grid`, `burn_zone_iter_to_grid`, `BurnMode`, `BurnedLabels` — mask, class-ID, instance-ID, and fractional-coverage burning.

## Installation

```sh
cargo add cogzilla-zonal
```

The crate is pure, IO-free compute and builds for `wasm32-unknown-unknown` unchanged.

Requires Rust **1.88+**.

## Usage

Run `cargo add cogzilla-proj cogzilla-raster` for the grid and projection types in this example.

```rust
use cogzilla_proj::CrsModel;
use cogzilla_raster::Affine2D;
use cogzilla_zonal::{
    BandStats, BurnMode, BurnedLabels, StatCount, StatScalar, StatsOptions, ZoneFeature,
    ZoneGeometry, burn_zones_to_grid, compute_weighted_step_band_stats, quantile_linear_type7,
};

fn main() {
    // Typed coverage-weighted BandStats over a 2x2 synthetic raster with one NaN pixel.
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
    assert_eq!(stats.to_json()["description"], "b1");

    let sorted = [10.0, 20.0, 30.0, 40.0];
    assert_eq!(quantile_linear_type7(&sorted, 0.5), 25.0);

    let zone = ZoneFeature::new(ZoneGeometry::Polygon(vec![vec![
        [0.0, 0.0],
        [2.0, 0.0],
        [2.0, 2.0],
        [0.0, 2.0],
        [0.0, 0.0],
    ]]));
    let affine = Affine2D { a: 1.0, b: 0.0, c: 0.0, d: 0.0, e: -1.0, f: 2.0 };
    let burned = burn_zones_to_grid(
        &CrsModel::WGS84,
        affine,
        2,
        2,
        &[zone],
        &CrsModel::WGS84,
        BurnMode::Constant { fill_value: 1, background: 0, all_touched: false },
    ).unwrap();
    assert_eq!(burned, BurnedLabels::I32 { data: vec![1, 1, 1, 1], width: 2, height: 2 });
}
```

## Features & Toolchain Requirements

No Cargo features; the crate has no I/O dependencies.

## Pre-1.0 Compatibility

`cogzilla-zonal` is in the `0.x` pre-1.0 release series. Public APIs may change between minor `0.x` releases; pin to a minor series (for example `0.14`) when embedding.

## Links

- Documentation: https://docs.rs/cogzilla-zonal
- Repository: https://github.com/moradology/cogzilla
- License: [MIT](https://github.com/moradology/cogzilla/blob/main/LICENSE)
