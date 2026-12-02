# cogzilla-parquet

Minimal, pure-Rust, IO-free ranged Apache Parquet reader and writer for [Cogzilla](https://github.com/moradology/cogzilla).

Built for Kerchunk Parquet reference stores and STAC-GeoParquet catalogs without pulling in the heavy `arrow` / `parquet` / `thrift` dependency trees. Supports 1-RTT speculative footer reads, row-group statistics pruning, nested `STRUCT` / `MAP` columns, and `UNCOMPRESSED`, `SNAPPY`, `GZIP`, `BROTLI`, and `ZSTD` pages.

## Main Public Entry Points

- `ParquetFile::from_slice`, `ParquetFile::project_row_group`, `RowGroupProjection`, `ProjectedColumn` — high-level in-memory Parquet open and multi-column row-group projection.
- `parse_footer_from_tail`, `parse_footer_with_fetch`, `footer_tail_range`, `FileMetaData` — ranged footer parsing over arbitrary async or sync byte sources.
- `plan_row_group_leaves`, `decode_column_chunk`, `decode_row_group_leaves`, `TypedValues` — column byte-range planning and decoding.
- `parse_geo_metadata`, `GeoParquetMeta`, `find_bbox_cols`, `extract_rg_bbox_stat`, `aggregate_rg_bounds` — GeoParquet metadata and row-group bounding-box statistics pruning.
- `writer::write_parquet`, `writer::WriteColumn`, `writer::WriteColumnData`, `writer::ParquetWriterOptions` — minimal Parquet writer for fixtures and manifests.

## Installation

```sh
cargo add cogzilla-parquet
```

To omit Brotli decompression:

```sh
cargo add cogzilla-parquet --no-default-features
```

Requires Rust **1.88+**.

## Usage

```rust
use cogzilla_parquet::writer::{
    ParquetWriterOptions, WriteColumn, WriteColumnData, write_parquet,
};
use cogzilla_parquet::{ParquetFile, TypedValues};

let cols = [WriteColumn::required(
    "id",
    WriteColumnData::Int64(vec![Some(1), Some(2)]),
)];
let bytes = write_parquet(&cols, &ParquetWriterOptions::default())?;

let file = ParquetFile::from_slice(&bytes)?;
assert_eq!(file.metadata().num_rows, 2);

let proj = file.project_row_group(0, &[&["id"]])?;
let id_col = proj.column(&["id"]).expect("projected id column");
let range = id_col.range();
let decoded = id_col.decode(&bytes[range.start as usize..range.end as usize])?;
assert!(matches!(decoded.values, TypedValues::Int64(ref v) if v == &[1, 2]));
# Ok::<(), cogzilla_parquet::ParquetError>(())
```

## Features & Toolchain Requirements

- `default` = `["brotli"]`
- `brotli` — enables Brotli page decompression via `cogzilla-codec/brotli`.
- `test-util` — exposes test helper utilities.
- **No native C toolchain required**: pure Rust by default; works on native targets and `wasm32-unknown-unknown`.

## Pre-1.0 Compatibility

`cogzilla-parquet` is in the `0.x` pre-1.0 release series. Public APIs may change between minor `0.x` releases; pin to a minor series (for example `0.14`) when embedding.

## Links

- Documentation: https://docs.rs/cogzilla-parquet
- Repository: https://github.com/moradology/cogzilla
- License: [MIT](https://github.com/moradology/cogzilla/blob/main/LICENSE)
