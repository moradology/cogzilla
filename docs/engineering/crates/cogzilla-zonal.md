---
title: cogzilla-zonal
kind: crate
crates:
  - cogzilla-zonal
paths:
  - crates/cogzilla-zonal
---

# `cogzilla-zonal`

[exactcover](https://github.com/moradology/exactcover) owns rasterization, coverage and reducers. This crate connects them to Cogzilla grids, CRS transforms and band data.

## Module map

- `src/lib.rs` exports coverage and histogram functions.
- `src/crs.rs` handles CRS-aware operations.
- `src/band_stats.rs` adapts band statistics.
- `src/zone_types.rs` exposes zone geometry and values.
- `src/segment.rs` handles segment operations.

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
