---
title: Multipart zonal area union semantics across grid, native, and Zarr pipelines
kind: invariant
crates:
  - cogzilla-zonal
  - cogzilla-tiler
  - cogzilla-server
paths:
  - crates/cogzilla-zonal/src/coverage.rs
  - crates/cogzilla-zonal/src/coverage/tests.rs
  - crates/cogzilla-zonal/src/reducers.rs
  - crates/cogzilla-tiler/src/zonal_native.rs
  - crates/cogzilla-tiler/src/zarr/zonal.rs
  - crates/cogzilla-server/tests/cog_suite/geometry_union_coverage.rs
enforced_by:
  - crates/cogzilla-zonal/src/coverage/tests.rs::union_area_counts_overlap_once_inside_the_window
  - crates/cogzilla-zonal/src/coverage/tests.rs::union_area_counts_overlap_once_outside_the_window
  - crates/cogzilla-zonal/src/coverage/tests.rs::union_area_single_part_uses_the_parts_area
  - crates/cogzilla-zonal/src/coverage/tests.rs::union_area_folds_parts_a_turn_apart_on_a_periodic_grid
  - crates/cogzilla-zonal/src/coverage/tests.rs::union_area_bounds_copies_for_a_multi_turn_part
  - crates/cogzilla-server/tests/cog_suite/geometry_union_coverage.rs::overlapping_parts_count_once_inside_and_outside_the_raster
  - crates/cogzilla-server/tests/cog_suite/geometry_union_coverage.rs::overlapping_parts_crossing_the_seam_of_a_0_360_raster_count_once
---

# Multipart zonal area union semantics across grid, native, and Zarr pipelines

MultiPolygon geometries with overlapping parts or antimeridian-wrapping parts must measure union area once—not sum part areas—and agree across all three zonal pipelines.

## Invariants

1. **Union, never sum:** `polygon_union_area_px` counts overlapping MultiPolygon parts once both inside and outside the raster window, with `parts_area_px` as a strict upper bound (`min(union, parts_area_px)`).
2. **Reuse `window_cov` only when valid:** Precomputed window coverage may stand in for the union only when `PlanarParts::coverage_matches()` holds (no shifted copies), the parts lie inside the window, and the window is at most one longitude turn wide on periodic grids; otherwise re-rasterize over the parts' own extent so antimeridian copies are not double-counted.
3. **Integral-period longitude folding:** Parts separated by a 360° turn fold together only when `lon_period_px` is an exact integer number of columns; fractional periods are not folded.
4. **Bounded union work:** Each part contributes at most 8 turn copies and the union grid caps at `2048²` cells; beyond those limits the approximation stays clamped within `[one part's area, parts_area_px]`.
5. **Keep all three pipelines in lockstep:** `cogzilla-zonal/src/reducers.rs`, `cogzilla-tiler/src/zonal_native.rs`, and `cogzilla-tiler/src/zarr/zonal.rs` share the same `polygon_union_area_px` gating—update all three together so COG and Zarr routes return identical statistics.

## Verify

```bash
RUST_MIN_STACK=8388608 cargo test -p cogzilla-zonal --locked --lib union_area
RUST_MIN_STACK=8388608 cargo test -p cogzilla-server --locked --test cog_suite geometry_union_coverage
```
