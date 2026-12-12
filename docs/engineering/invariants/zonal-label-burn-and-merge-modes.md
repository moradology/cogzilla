---
title: Zonal label rasterization merge modes, occupancy tracking, and instance IDs
kind: invariant
crates:
  - cogzilla-zonal
paths:
  - crates/cogzilla-zonal/src/crs.rs
enforced_by:
  - unenforced
---

# Zonal label rasterization merge modes, occupancy tracking, and instance IDs

`burn_zones_to_grid` and `burn_zone_iter` in [exactcover/src/burn.rs](https://github.com/moradology/exactcover/blob/main/src/burn.rs) rasterize vector features into class-ID, instance-ID, and fractional-coverage label masks (used by `cogzilla-ml` chipping and zonal analytics).

## Invariants

1. **`BurnMerge::First` tracks occupancy separately from `background`:** When feature 1 writes a class value equal to `background` (e.g. class `0` with `background = 0`), overlapping pixels from feature 2 must NOT overwrite feature 1—occupancy cannot be inferred by checking `pixel == background`.
2. **All parts of a `MultiPolygon` or nested `GeometryCollection` share one `InstanceId`:** Disjoint polygon parts and nested `GeometryCollection` members (polygons + points) belonging to one feature emit the same 1-based instance ID, with `0` reserved for uncovered pixels.
3. **Subpixel coverage mode semantics:** Center-pixel mode misses subpixel polygons that do not cover a pixel center, `all_touched` captures any touched pixel, and exact fractional mode preserves true subpixel area while respecting polygon holes and antimeridian wrapping.
4. **Reject invalid transforms and hostile inputs before allocating:** Singular affines, `NaN`/non-finite coordinates, and negative/overflowing dimensions must return typed errors rather than panicking or allocating.

## Verify

The [upstream tests](https://github.com/moradology/exactcover/tree/main/src/burn) run in the library repository.

```bash
# In the exactcover checkout at the revision in Cogzilla Cargo.lock
RUST_MIN_STACK=16777216 cargo test --lib burn
```
