---
title: PROJJSON CRS parameter extraction and unit normalization
kind: invariant
crates:
  - cogzilla-proj
  - cogzilla-zarr
  - cogzilla-tiler
paths:
  - crates/cogzilla-proj/src/projjson.rs
  - crates/cogzilla-zarr/src/crs.rs
  - crates/cogzilla-tiler/src/zonal_ext/stream.rs
  - crates/cogzilla-tiler/src/zonal_ext/stream/tests.rs
enforced_by:
  - crates/cogzilla-tiler/src/zonal_ext/stream/tests.rs::geoparquet_projjson_foot_unit_parameters_are_converted_to_metres
  - crates/cogzilla-tiler/src/zonal_ext/stream/tests.rs::resolve_zone_crs_distinguishes_default_unknown_crs84_and_projected
---

# PROJJSON CRS parameter extraction and unit normalization

Both Zarr (`cogzilla-zarr`) and GeoParquet zonal streaming (`cogzilla-tiler`) validate declared PROJJSON CRSs against `CrsModel`. Divergent per-crate PROJJSON parsers previously dropped linear unit conversions on GeoParquet (#2589).

## Invariants

1. **Single PROJJSON extractor across all callers:** Always extract `DeclaredCrsParams` via `cogzilla_proj::extract_params_from_projjson` in [crates/cogzilla-proj/src/projjson.rs](../../../crates/cogzilla-proj/src/projjson.rs)—never add a separate PROJJSON parser in `cogzilla-zarr` or `cogzilla-tiler`.
2. **Normalize linear and angular units before CRS comparison (#2589):** Convert linear parameters (such as false easting/northing in US survey feet on EPSG:2230) to metres via `projjson_unit_to_metres` and angular parameters to degrees via `projjson_unit_to_degrees` before comparing against an EPSG `CrsModel`. Identical raw numeric values mislabelled as metres must still fail validation.
3. **Distinguish omitted GeoParquet CRS from explicit `"crs": null`:** An omitted GeoParquet CRS (`GeoCrsState::DefaultCrs84`) resolves to WGS84 (`None`), whereas explicit `"crs": null` (`GeoCrsState::Unknown`) must return `TilerError::BadRequest` unless the caller provides an explicit `coord_crs` override.

## Verify

```bash
RUST_MIN_STACK=8388608 cargo test -p cogzilla-tiler --locked zonal_ext::stream::tests
RUST_MIN_STACK=8388608 cargo test -p cogzilla-zarr --locked crs::tests
```
