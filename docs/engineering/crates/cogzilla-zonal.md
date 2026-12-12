---
title: cogzilla-zonal
kind: crate
crates:
  - cogzilla-zonal
paths:
  - crates/cogzilla-zonal
---

# `cogzilla-zonal`

Owns exact analytical zonal statistics (exactextract-style scanline coverage), band and tile statistics, histograms, streaming vector zone sources (FlatGeobuf and GeoParquet), and GeoBox vector label burning. It does not read raster tiles (that lives in `cogzilla-tiff` and `cogzilla-io`), and it does not own HTTP or endpoint shaping (see `cogzilla-tiler`).

## Module map

- `src/band_stats.rs` — `BandStats`, accumulators, quantiles, tile stride windows; tests in `src/band_stats/`
- `src/reducers.rs` — exact grid-polygon and weighted reducers, `StreamingZonalAcc`; tests in `src/reducers/tests.rs`
- `src/coverage.rs` — polygon-to-pixel coverage, geodesic length and area helpers
- `src/polygon.rs` — `PolygonMask`, GeoJSON zone output; tests in `src/polygon/tests.rs`
- `src/polygon_area.rs` — polygon area computation (crate-private)
- `src/histogram.rs` — bin builders and binners; tests in `src/histogram/tests.rs`
- `src/burn.rs` — `burn_zones_to_grid` GeoBox label burning; tests in `src/burn/tests.rs`
- `src/zones.rs` — `ZoneSource`, `FgbZoneSource`, `DefaultZoneStore`, feature streams; tests in `src/zones/`
- `src/zones_parquet.rs` — `GeoparquetZoneSource` and WKB parsing (`parquet` feature); tests in `src/zones_parquet/`
- `src/zone_types.rs` — shared zone value and geometry types
- `src/crs.rs` — EPSG coordinate-reference parsing
- `src/error.rs` — `ZonalError` and `ErrorKind`; tests in `src/error/tests.rs`
- `tests/` — integration suites (`zonal_exact_coverage_oracle.rs`, `zonal_math.rs`)

## Key types and entrypoints

- `compute_exact_grid_polygon_stats` (and `_in_crs` variants) — exact zonal stats per polygon
- `compute_weighted_band_stats_with_params` — coverage-weighted band stats
- `StreamingZonalAcc` — streaming accumulator for zone-by-zone reduction
- `BandStats`, `StatsOptions`, `compute_f32_band_stats` / `compute_f64_band_stats` — band summaries
- `quantile_linear_type7` — percentile computation
- `PolygonMask`, `zone_geometry_to_geojson` — zone masks and output
- `ZoneSource`, `FgbZoneSource`, `GeoparquetZoneSource` — streaming zone inputs
- `burn_zones_to_grid` — GeoBox vector rasterisation for labels
- `ZonalError` — crate error type

## Related invariants

- [Multipart zonal area union semantics across grid, native, and Zarr pipelines](../invariants/zonal-multipart-union-area.md)
- [Zonal label rasterization merge modes, occupancy tracking, and instance IDs](../invariants/zonal-label-burn-and-merge-modes.md)

## Verify

```bash
cargo test -p cogzilla-zonal
```
