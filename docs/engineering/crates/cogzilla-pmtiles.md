---
title: cogzilla-pmtiles
kind: crate
crates:
  - cogzilla-pmtiles
paths:
  - crates/cogzilla-pmtiles
---

# `cogzilla-pmtiles`

Owns the PMTiles v3 format: header parsing/encoding, root and leaf directory decoding, Hilbert tile-ID mapping, JSON metadata, and an in-memory archive builder. It does not own any I/O: callers supply sync or async range-read callbacks, and HTTP, filesystem, and runtime choices stay outside the crate.

## Module map

- `src/header.rs` — 127-byte v3 header parse/encode, bounds, compression, tile type
- `src/directory.rs` — root/leaf directory decode/encode, `lookup_entry`, `resolve_tile`
- `src/hilbert.rs` — `zxy_to_tile_id`, `tile_id_to_zxy`, `zoom_base_tile_id`
- `src/metadata.rs` — `PmTilesMetadata`, terrain encoding detection, size caps
- `src/writer.rs` — `PmTilesBuilder` (clustered archive assembly)
- `src/tests.rs`, `src/*/tests.rs` — unit tests
- `tests/async_lookup.rs`, `tests/checked_lookup_1261.rs` — async and checked lookup integration tests

## Key types and entrypoints

- `PmTilesHeader::parse` / `encode` — header codec
- `PmTilesHeader::find_tile` — checked sync lookup via range callback
- `PmTilesHeader::find_tile_async` — async variant of the same lookup
- `TileDescriptor` and `TileDescriptor::decode_payload` — tile range and bounded decompression
- `parse_directory`, `encode_directory`, `lookup_tile_step` — low-level directory access
- `PmTilesMetadata::from_compressed` — JSON metadata with `MAX_METADATA_BYTES` cap
- `PmTilesBuilder` — build archives in memory
- `compress_pmtiles_bytes` / `decompress_pmtiles_bytes` — bounded payload codecs
- `PmTilesError`, `LookupError` — error types

## Related invariants

- [Cache generation linearizability and scoped invalidation](../invariants/cache-generation-and-invalidation.md)

## Verify

```bash
cargo test -p cogzilla-pmtiles --locked
```
