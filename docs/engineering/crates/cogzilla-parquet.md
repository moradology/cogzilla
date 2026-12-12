---
title: cogzilla-parquet
kind: crate
crates:
  - cogzilla-parquet
paths:
  - crates/cogzilla-parquet
---

# `cogzilla-parquet`

Owns a minimal, IO-free Parquet reader (footer, row-group planning, column decode) and a small writer for fixtures and Kerchunk/STAC-GeoParquet inputs. It does not own network fetching (callers supply bytes or an async fetcher) or the full Arrow/Parquet feature set (nested/dictionary edge cases beyond the listed encodings are rejected).

## Module map

- `src/lib.rs` — footer tail range, row-group leaf planning, `decode_row_group_leaves*`
- `src/file.rs` — `ParquetFile`, `RowGroupProjection`, `ProjectedColumn`
- `src/metadata.rs` — `FileMetaData`, schema, column byte ranges, statistics
- `src/compact.rs` — Thrift `TCompactProtocol` reader/writer for footers and page headers
- `src/encoding.rs` — PLAIN / RLE / dictionary / DELTA decoders, `decode_column_chunk`
- `src/geoparquet.rs` — `parse_geo_metadata`, bbox column discovery and row-group bounds
- `src/writer.rs` — `write_parquet`, `WriteColumn`, `ParquetWriterOptions`
- `src/fixture.rs` — generated fixture helpers
- `src/tests.rs`, `src/*/tests.rs`, `src/metadata/*_tests.rs` — unit tests
- `tests/` — integration tests (GeoParquet CRS state, row-group projection, types/nulls)

## Key types and entrypoints

- `ParquetFile::from_slice` — open an in-memory file; `project_row_group` for columns
- `footer_tail_range` / `SPECULATIVE_FOOTER_BYTES` — 1-RTT suffix read planning
- `parse_footer_from_tail`, `parse_footer_with_fetch` — footer parsing (sync / async fetch)
- `FileMetaData::column_byte_range` — `[start, end)` for a column chunk
- `plan_row_group_leaves`, `decode_row_group_leaves` — batch planning and decoding
- `decode_column_chunk` → `DecodedColumn` / `TypedValues`
- `parse_geo_metadata`, `GeoParquetMeta`, `aggregate_rg_bounds` — GeoParquet metadata
- `writer::write_parquet` — minimal writer

## Related invariants

- [Cooperative CancelProbe checkpoints, lease release, and singleflight isolation](../invariants/cooperative-cancel-probe.md)
- [Parquet untrusted-input bounds and pre-allocation checks](../invariants/parquet-untrusted-input-bounds.md)

## Verify

```bash
RUST_MIN_STACK=8388608 cargo test -p cogzilla-parquet --locked
```
