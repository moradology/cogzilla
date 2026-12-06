---
title: Longitude domain wrapping and half-cell antimeridian clamping
kind: invariant
crates:
  - cogzilla-proj
paths:
  - crates/cogzilla-proj/src/crs.rs
  - crates/cogzilla-proj/src/crs
enforced_by:
  - crates/cogzilla-proj/src/crs/tests.rs::lon_domain_matches_between_pixel_to_crs_and_crs_to_pixel
  - crates/cogzilla-proj/src/crs/tests.rs::geographic_0_360_wraps_western_hemisphere
  - crates/cogzilla-proj/src/crs/tests.rs::west_antimeridian_neg190_geographic_raster_wraps_eastern_hemisphere_tiles
  - crates/cogzilla-proj/src/crs/tests.rs::shifted_global_grid_wraps_to_native_column
---

# Longitude domain wrapping and half-cell antimeridian clamping

Tile, bbox, point, Zarr, and statistics paths all rely on `LonDomain` in [crates/cogzilla-proj/src/crs.rs](../../../crates/cogzilla-proj/src/crs.rs) to map queries onto geographic rasters spanning `[-180, 180]`, `[0, 360]`, or shifted domains.

## Invariants

1. **Pixel-centered global grids clamp at the antimeridian instead of wrapping:** On a global 0.25° grid spanning `[-180.125, 179.875]`, a query at `179.96°` must clamp to `179.875 - ε` via the half-cell clamp rather than wrapping ±360° into column `0`, which creates a visible antimeridian seam (#862).
2. **Forward and inverse derivations must agree:** `lon_domain` (from `pixel_to_crs`) and `lon_domain_from_crs_to_pixel` (from `crs_to_pixel`) must produce identical `LonDomain` values for the same raster.
3. **Only geographic and rotated-pole CRSs have a longitude domain:** Projected CRSs must return `LonDomain::NONE`; wrapping projected meter coordinates by `360` is always invalid.
4. **Wrap only out-of-range longitudes:** On `[0, 360]` or `[-360, 0]` rasters, coordinates already inside the native grid extent (for example `[min_lon, 0)` on a shifted grid) must stay in their native column without wrapping.

## Verify

```bash
RUST_MIN_STACK=8388608 cargo test -p cogzilla-proj --locked --lib crs::tests
```
