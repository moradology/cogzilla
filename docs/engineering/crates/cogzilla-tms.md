---
title: cogzilla-tms
kind: crate
crates:
  - cogzilla-tms
paths:
  - crates/cogzilla-tms
---

# `cogzilla-tms`

Owns the 13 built-in OGC TileMatrixSet 2.0 definitions, lon/lat and WGS84-bbox to tile-index mapping, `GeoBox` target raster grids, and automatic WGS84 UTM zone selection. Does not own coordinate transforms (it delegates to `CrsModel` in `cogzilla-proj`) or any pixel, render, or encode work.

## Module map

- `src/tms.rs` — `TmsDef`, `TileMatrixDef`, `ALL_TMS`, lookup functions, `TileRangeIter`
- `src/geobox.rs` — `GeoBox` construction from TMS tiles, bboxes, or affines
- `src/utm.rs` — `auto_utm_epsg` zone selection
- `src/error.rs` — `TmsError`, `ErrorKind`
- `src/lib.rs` — crate-root re-exports and the operation-to-type map

## Key types and entrypoints

- `TmsDef::by_id` — look up a TileMatrixSet by ID (for example `"WebMercatorQuad"`)
- `TmsDef::tile_at` — lon/lat and zoom to tile `(x, y)`
- `TmsDef::tiles_covering_wgs84` — tile range covering a WGS84 bbox
- `tile_origin_span`, `get_tms_def_json` — tile-origin math and JSON export
- `GeoBox`, `GeoBox::from_tms_tile` — target raster grid for a tile
- `DEFAULT_MAX_GEOBOX_DIM`, `SUBPIXEL_TOLERANCE` — size cap and tolerance constants used by `GeoBox`
- `auto_utm_epsg` — picks the UTM EPSG code for a lon/lat point
- `TmsError` — validation and construction errors

## Verify

```bash
cargo test -p cogzilla-tms
```
