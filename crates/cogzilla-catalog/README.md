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
cargo add cogzilla-catalog --no-default-features --features browser-parquet,brotli
```

Requires Rust **1.88+**.

## Usage

```rust
use cogzilla_catalog::{
    InMemoryCatalog, SampleGrid, SceneCatalog, SceneEntry,
};

fn main() {
    let catalog = InMemoryCatalog::new(vec![
        SceneEntry { uri: "s3://bucket/a.tif".into(), bbox_3857: [0.0, 0.0, 100.0, 100.0], priority: 1 },
        SceneEntry { uri: "s3://bucket/b.tif".into(), bbox_3857: [50.0, 50.0, 150.0, 150.0], priority: 2 },
    ]);
    let hits = catalog.query_bbox_3857(60.0, 60.0, 80.0, 80.0);
    assert_eq!(hits, vec!["s3://bucket/b.tif", "s3://bucket/a.tif"]);

    let grid = SampleGrid::for_image(256, 256, true).unwrap();
    assert_eq!(grid.cols, 256 * 5);
    assert_eq!(grid.rows, 256 * 5);
}
```

## GeoParquet filter semantics

For a repeated leaf such as `"scores.list.element"`, a scene matches if the complete CQL2 filter is true for at least one entry. The same entry must satisfy both sides of an `AND`. Nested lists flatten within each scene. Multiple repeated paths expand side by side, with NULL padding for shorter paths.

- `scores IS NULL` tests the list itself. An empty list is present.
- `"scores.list.element" IS NULL` matches a NULL element. Empty and NULL lists supply no entries.
- `bbox IS NULL` and `geometry IS NULL` test the stored values independently. Computing a scene extent from WKB leaves a NULL bbox unchanged for filtering.

## Features & Toolchain Requirements

- `default` = `["native-io", "c-codecs", "brotli", "parquet", "zones"]`
- `native-io` — enables `cogzilla-io/native-io`, `tokio`, and `ahash`.
- `parquet` — enables Parquet row-group pruning and the native `GeoparquetCatalog` backend.
- `c-codecs` — enables C-accelerated Deflate/Zstd codecs via `cogzilla-codec/c-codecs` (**requires a C compiler** on non-WASM targets).
- `brotli` — enables Brotli in the codec layer and in Parqour when `parquet` is enabled.
- `zones` — enables the FlatGeobuf and GeoParquet zone readers with `cogzilla-zonal` and `parquet`.
- `browser-parquet` — enables the GeoParquet catalog on `wasm32` with `parquet` and Tokio synchronization.
- `test-util` and `test-fixtures` — enable `parquet` and expose `parquet_fixture` for integration tests.
- Disable `native-io` and `c-codecs` for a pure-Rust / `wasm32` build.

## Pre-1.0 Compatibility

`cogzilla-catalog` is in the `0.x` pre-1.0 release series. Public APIs may change between minor `0.x` releases; pin to a minor series (for example `0.14`) when embedding.

## Links

- Documentation: https://docs.rs/cogzilla-catalog
- Repository: https://github.com/moradology/cogzilla
- License: [MIT](https://github.com/moradology/cogzilla/blob/main/LICENSE)
