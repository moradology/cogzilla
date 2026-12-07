---
title: Zonal label rasterization merge modes, occupancy tracking, and instance IDs
kind: invariant
crates:
  - cogzilla-zonal
paths:
  - crates/cogzilla-zonal/src/burn.rs
  - crates/cogzilla-zonal/src/burn/tests.rs
enforced_by:
  - crates/cogzilla-zonal/src/burn/tests.rs::merge_modes_and_first_with_class_equal_to_background
  - crates/cogzilla-zonal/src/burn/tests.rs::multipolygon_and_nested_geometry_collection_share_instance_id
  - crates/cogzilla-zonal/src/burn/tests.rs::error_guards_nan_negative_allocation_singular_and_hole_preservation
  - crates/cogzilla-zonal/src/burn/tests.rs::burn_zone_iter_streaming_and_antimeridian
  - crates/cogzilla-zonal/src/burn/tests.rs::multi_hole_polygon_and_overlapping_zones_fractional_and_instance_merge
---

# Zonal label rasterization merge modes, occupancy tracking, and instance IDs

`burn_zones_to_grid` and `burn_zone_iter` in [crates/cogzilla-zonal/src/burn.rs](../../../crates/cogzilla-zonal/src/burn.rs) rasterize vector features into class-ID, instance-ID, and fractional-coverage label masks (used by `cogzilla-ml` chipping and zonal analytics).

## Invariants

1. **`BurnMerge::First` tracks occupancy separately from `background`:** When feature 1 writes a class value equal to `background` (e.g. class `0` with `background = 0`), overlapping pixels from feature 2 must NOT overwrite feature 1—occupancy cannot be inferred by checking `pixel == background`.
2. **All parts of a `MultiPolygon` or nested `GeometryCollection` share one `InstanceId`:** Disjoint polygon parts and nested `GeometryCollection` members (polygons + points) belonging to one feature emit the same 1-based instance ID, with `0` reserved for uncovered pixels.
3. **Subpixel coverage mode semantics:** Center-pixel mode misses subpixel polygons that do not cover a pixel center, `all_touched` captures any touched pixel, and exact fractional mode preserves true subpixel area while respecting polygon holes and antimeridian wrapping.
4. **Reject invalid transforms and hostile inputs before allocating:** Singular affines, `NaN`/non-finite coordinates, and negative/overflowing dimensions must return typed errors rather than panicking or allocating.

## Verify

```bash
RUST_MIN_STACK=8388608 cargo test -p cogzilla-zonal --locked --lib burn::tests
```
