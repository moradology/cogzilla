---
title: Multipart zonal area union semantics across grid, native, and Zarr pipelines
kind: invariant
crates:
  - cogzilla-zonal
  - cogzilla-tiler
  - cogzilla-server
paths:
  - crates/cogzilla-zonal/src/lib.rs
  - crates/cogzilla-tiler/src/zonal_native.rs
  - crates/cogzilla-tiler/src/zarr/zonal.rs
  - crates/cogzilla-server/tests/cog_suite/geometry_union_coverage.rs
enforced_by:
  - crates/cogzilla-server/tests/cog_suite/geometry_union_coverage.rs::overlapping_parts_count_once_inside_and_outside_the_raster
  - crates/cogzilla-tiler/src/zarr/zonal/tests.rs::zones_across_the_uneven_seam_count_once_3281
  - crates/cogzilla-tiler/src/zarr/zonal/tests.rs::uneven_rectilinear_coverage_is_area_proportional_3281
  - crates/cogzilla-tiler/src/zarr/zonal/tests.rs::overlapping_parts_share_full_cell_areas_3281
  - crates/cogzilla-server/tests/cog_suite/geometry_union_coverage.rs::overlapping_parts_crossing_the_seam_of_a_0_360_raster_count_once
---

# Multipart zonal area union semantics across grid, native, and Zarr pipelines

MultiPolygon geometries with overlapping parts or antimeridian-wrapping parts must measure union area once—not sum part areas—and agree across all three zonal pipelines.

## Invariants

1. **Union, never sum:** `polygon_union_area_px` counts overlapping MultiPolygon parts once both inside and outside the raster window, with `parts_area_px` as a strict upper bound (`min(union, parts_area_px)`).
2. **Reuse `window_cov` only when valid:** Precomputed window coverage may stand in for the union only when `PlanarParts::coverage_matches()` holds (no shifted copies), the parts lie inside the window, and the window is at most one longitude turn wide on periodic grids; otherwise re-rasterize over the parts' own extent so antimeridian copies are not double-counted.
3. **Integral-period longitude folding:** Parts separated by a 360° turn fold together only when `lon_period_px` is an exact integer number of columns; fractional periods are not folded.
4. **Bounded union work:** Each part contributes at most 8 turn copies and the union grid caps at `2048²` cells; beyond those limits the approximation stays clamped within `[one part's area, parts_area_px]`.
5. **Keep all three pipelines in lockstep:** `exactcover/src/reducers.rs`, `cogzilla-tiler/src/zonal_native.rs`, and `cogzilla-tiler/src/zarr/zonal.rs` share the same `polygon_union_area_px` gating—update all three together so COG and Zarr routes return identical statistics.
6. **Measure uneven Zarr axes between cell edges:** Zonal coverage and its ground mapping use `coord_to_cell` / `cell_to_coord`, which are linear from edge to edge. `coord_to_pixel` is linear between centres and only for resampling (#3281). A global uneven axis is one turn of whole cells, so it folds like a regular grid. Fully covered cells take their exact area, column width times row area per degree, however many parts cover them.

## Verify

The [upstream tests](https://github.com/moradology/exactcover/tree/main/src/coverage) run in the library repository.

```bash
# In the exactcover checkout at the revision in Cogzilla Cargo.lock
RUST_MIN_STACK=16777216 cargo test --lib union_area
# In the Cogzilla checkout
RUST_MIN_STACK=8388608 cargo test -p cogzilla-server --locked --test cog_suite geometry_union_coverage
```
