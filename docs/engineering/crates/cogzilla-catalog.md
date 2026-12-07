---
title: cogzilla-catalog
kind: crate
crates:
  - cogzilla-catalog
paths:
  - crates/cogzilla-catalog
---

# `cogzilla-catalog`

Owns scene and mosaic catalog indexing, STAC-GeoParquet partition querying, CQL2 filter parsing and evaluation, datetime interval parsing, and pixel-coverage early exit. It does not read raster pixels (that lives in `cogzilla-raster` and `cogzilla-codec`) and does not own pgSTAC SQL (see `cogzilla-pgstac`).

## Module map

- `src/catalog.rs` — `SceneCatalog` trait, `InMemoryCatalog`, `MosaicJsonCatalog`, query and scene types
- `src/catalog/tests.rs` — catalog unit tests
- `src/coverage.rs` — `SampleGrid`, `Coverage`, WKB decode and envelope helpers
- `src/cql2.rs` — CQL2-Text and CQL2-JSON entry points
- `src/cql2/text.rs` — CQL2-Text parser
- `src/cql2/eval.rs` — per-scene CQL2 evaluation
- `src/cql2/cql2_text_vectors.json` — shared CQL2-Text conformance vectors
- `src/datetime.rs` — proleptic-Gregorian ISO-8601 interval parsing (`DatetimeRange`)
- `src/geoparquet/` — `GeoparquetCatalog`, partition listing, row-group pruning, decode
  - `src/geoparquet/query.rs` — extent queries (`query_geoparquet_extents`)
  - `src/geoparquet/partitions.rs` — partition discovery
  - `src/geoparquet/decode.rs` — decoded column to row values
  - `src/geoparquet/test_fixtures.rs` — fixtures behind `test-fixtures`
- `src/lib.rs` — public re-exports; `geoparquet` is gated on `native-io` and non-WASM
- `tests/` — integration tests (`geoparquet_pruning_1021.rs`, `scene_catalog_conformance.rs`)

## Key types and entrypoints

- `SceneCatalog` — async query trait over scene footprints in `EPSG:3857`
- `InMemoryCatalog`, `MosaicJsonCatalog` — in-process backends with front-to-back priority ordering
- `GeoparquetCatalog<S: ByteStore>` — partitioned STAC-GeoParquet backend (`native-io`)
- `CatalogQuery`, `CatalogScene`, `SceneEntry` — query input and resolved multi-asset scene output
- `load_catalog_json_file` / `load_catalog_json_str` — MosaicJSON and STAC JSON loaders
- `DatetimeRange`, `parse_iso_datetime_bounds_ns` — datetime filter parsing
- `SampleGrid`, `Coverage` — pixel-coverage tracking for early exit
- `cql2` module — parse and evaluate CQL2 filters for pruning and per-scene checks

## Related invariants

- [Cooperative CancelProbe checkpoints, lease release, and singleflight isolation](../invariants/cooperative-cancel-probe.md)
- [MosaicJSON and STAC scene selection parity across routes](../invariants/mosaic-selection.md)

## Verify

```bash
cargo test -p cogzilla-catalog
```
