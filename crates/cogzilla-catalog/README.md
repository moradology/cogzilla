# cogzilla-catalog

STAC and mosaic spatial catalog indexing, partitioned STAC-GeoParquet querying, OGC CQL2-Text/JSON filtering, and pixel-coverage scene selection for [Cogzilla](https://github.com/moradology/cogzilla).

Provides the shared `SceneCatalog` trait and in-memory, MosaicJSON, and STAC-GeoParquet catalog backends used by `cogzilla-tiler`, `cogzilla-pgstac`, `cogzilla-api`, and `cogzilla-ml`.

## Main Public Entry Points

- `SceneCatalog`, `InMemoryCatalog`, `MosaicJsonCatalog`, `SceneEntry`, `CatalogScene`, `CatalogQuery` — spatial scene indexing and priority-ordered querying in `EPSG:3857`.
- `GeoparquetCatalog` *(requires `native-io` and `parquet` on non-WASM)* — partitioned STAC-GeoParquet catalog with row-group pruning.
- `cql2` & `DatetimeRange` — OGC CQL2-Text and CQL2-JSON filter parsing, pruning, and per-scene evaluation.
- `SampleGrid` & `Coverage` — pixel-coverage early-exit tracking for mosaic scene selection.

## Installation

```sh
cargo add cogzilla-catalog
```

For a pure-Rust or `wasm32-unknown-unknown` build without native Tokio I/O or C codecs:

```sh
cargo add cogzilla-catalog --no-default-features --features parquet,brotli
```

Requires Rust **1.88+**.

## Usage

```rust
use cogzilla_catalog::{
    InMemoryCatalog, SampleGrid, SceneCatalog, SceneEntry,
};

let catalog = InMemoryCatalog::new(vec![
    SceneEntry { uri: "s3://bucket/a.tif".into(), bbox_3857: [0.0, 0.0, 100.0, 100.0], priority: 1 },
    SceneEntry { uri: "s3://bucket/b.tif".into(), bbox_3857: [50.0, 50.0, 150.0, 150.0], priority: 2 },
]);
let hits = catalog.query_bbox_3857(60.0, 60.0, 80.0, 80.0);
assert_eq!(hits, vec!["s3://bucket/b.tif", "s3://bucket/a.tif"]);

let grid = SampleGrid::for_image(256, 256, true).unwrap();
assert_eq!(grid.cols, 256 * 5);
assert_eq!(grid.rows, 256 * 5);
```

## Features & Toolchain Requirements

- `default` = `["native-io", "c-codecs", "brotli", "parquet", "zones"]`
- `native-io` — enables `cogzilla-io/native-io`, `tokio`, and `ahash`.
- `parquet` — enables Parquet row-group pruning and the native `GeoparquetCatalog` backend.
- `c-codecs` — enables C-accelerated Deflate/Zstd codecs via `cogzilla-codec/c-codecs` (**requires a C compiler** on non-WASM targets).
- `brotli` — enables Brotli in the codec layer and in Parqour when `parquet` is enabled.
- `test-fixtures` — exposes helper fixtures for integration tests.
- Disable `native-io` and `c-codecs` for a pure-Rust / `wasm32` build.

## Pre-1.0 Compatibility

`cogzilla-catalog` is in the `0.x` pre-1.0 release series. Public APIs may change between minor `0.x` releases; pin to a minor series (for example `0.14`) when embedding.

## Links

- Documentation: https://docs.rs/cogzilla-catalog
- Repository: https://github.com/moradology/cogzilla
- License: [MIT](https://github.com/moradology/cogzilla/blob/main/LICENSE)
