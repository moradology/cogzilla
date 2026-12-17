---
title: cogzilla-proj
kind: crate
crates:
  - cogzilla-proj
paths:
  - crates/cogzilla-proj
---

# `cogzilla-proj`

[pure-proj](https://github.com/moradology/pure-proj) owns EPSG lookup, projection math, parsing, geodesics and sensor models. This crate adapts those primitives to Cogzilla rendering.

## Module map

- `src/lib.rs` re-exports the spatial vocabulary.
- `src/crs_bridge.rs` translates between Cogzilla and upstream models.
- `src/plan.rs` builds coordinate plans and adaptive grids.
- `src/zoom.rs` selects resolution and zoom levels.

## Key types and entrypoints

- `CrsModel::from_epsg` / `from_user_str` — resolve a CRS from an EPSG code or string
- `CrsModel::transform_point` / `to_lonlat_deg_raw` — transform to and from WGS84 lon/lat
- `parse_coord_crs_with_epsg`, `extract_epsg_from_wkt` — WKT and EPSG extraction
- `validate_wkt_against_epsg` — checks declared WKT parameters against an EPSG definition
- `lookup_epsg` / `EpsgDef` — built-in EPSG projection definitions
- `CoordPlan`, `RpcPlanSpec`, `fill_adaptive_grid`, `AdaptiveGridConfig` — tile and bbox reprojection plans
- `geodesic_inverse`, `geodesic_direct`, `unwrap_lon_near` — WGS84 geodesic solvers
- `fit_gcps`, `gcp_pixel_to_crs`, `gcp_crs_to_pixel` — GCP fit and evaluation
- `RpcModel`, `ElevationSampler` — RPC orthorectification inputs

## Related invariants

- [Longitude domain wrapping and half-cell antimeridian clamping](../invariants/proj-antimeridian-lon-wrapping.md)
- [PROJJSON CRS parameter extraction and unit normalization](../invariants/proj-projjson-crs-units.md)
- [WKT and PROJ4 CRS parsing validation and rejection invariants](../invariants/proj-wkt-and-proj4-parsing.md)
- [WASM binary size budget, monomorphization outlining, and wasm-split gating](../invariants/wasm-binary-size-budget-and-split.md)

## Verify

```bash
cargo test -p cogzilla-proj --all-features
```
