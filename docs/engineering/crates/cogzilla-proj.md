---
title: cogzilla-proj
kind: crate
crates:
  - cogzilla-proj
paths:
  - crates/cogzilla-proj
---

# `cogzilla-proj`

Owns CRS identity (EPSG, WKT, PROJJSON parsing and validation), closed-form projections, ellipsoid and Helmert datum math, WGS84 geodesics, GCP and RPC warps, and reprojection grid plans. Does not own raster I/O or tile-grid indexing; `cogzilla-tms` and `cogzilla-kernel` depend on it, not the reverse.

## Module map

- `src/crs.rs` — `CrsModel` (central CRS type), `ProjError`, `LonDomain`
- `src/parse.rs` — EPSG, URI, and WKT parse entrypoints
- `src/wkt.rs` — WKT and declared-parameter validation against EPSG or model
- `src/epsg.rs`, `src/epsg_def.rs`, `src/epsg_table.rs` — built-in EPSG definitions and lookup
- `src/epsg_extended.rs`, `src/epsg_extended_table.rs` — extended EPSG table
- `src/projjson.rs` — PROJJSON extraction (behind the `projjson` feature)
- `src/projection_spec.rs` — projection method and parameter spec (private)
- `src/datum.rs`, `src/ellipsoid.rs` — Helmert datum shifts and ellipsoids
- `src/geodesic.rs` — WGS84 forward and inverse geodesics
- `src/plan.rs` — `CoordPlan` and adaptive reprojection grids
- `src/gcp.rs` — GCP polynomial fit and warps
- `src/rpc.rs` — RPC sensor model and elevation sampler
- `src/zoom.rs` — zoom helpers (private)

## Key types and entrypoints

- `CrsModel::from_epsg` / `from_user_str` — resolve a CRS from an EPSG code or string
- `CrsModel::transform_point` / `to_lonlat_deg` — transform to and from WGS84 lon/lat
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
