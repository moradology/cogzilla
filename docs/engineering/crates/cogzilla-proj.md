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
- `edge_bounds` re-exports `pure_proj::edge_bounds`, which accumulates raster edge-walk bounding boxes and seam crossings.
- `src/plan.rs` builds coordinate plans and adaptive grids.
- `src/zoom.rs` selects resolution and zoom levels.

## Key types and entrypoints

- `CrsModel::from_epsg` / `from_user_str` / `from_wkt` — resolve a CRS from an EPSG code, string, or WKT
- `CrsModel::transformer_to` / `from_lonlat_deg_raw` / `to_lonlat_deg_raw` — transform between CRSs and WGS84 lon/lat
- `wkt::extract_epsg`, `wkt::DeclaredCrs` — WKT EPSG extraction and declared CRS validation
- `epsg_codes` — built-in EPSG projection code list
- `CoordPlan`, `RpcPlanSpec`, `fill_adaptive_grid`, `AdaptiveGridConfig` — tile and bbox reprojection plans
- `geodesic_inverse`, `geodesic_direct`, `unwrap_lon_near` — WGS84 geodesic solvers
- `fit_gcps`, `GcpPoly` — GCP fit and evaluation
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
