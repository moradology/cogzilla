---
title: cogzilla-pgstac
kind: crate
crates:
  - cogzilla-pgstac
paths:
  - crates/cogzilla-pgstac
---

# `cogzilla-pgstac`

Owns the async PostgreSQL client for pgSTAC: connection pooling, rustls TLS verification, bounded TTL caches, pgSTAC SQL for search and item queries, and mosaic item href validation. It does not own HTTP routing or response shaping (those live in `cogzilla-api`), and it does not own catalog indexing logic (see `cogzilla-catalog`).

## Module map

- `src/lib.rs` — `PgStac` client, search compilation and caching, item and geometry queries, error types
- `src/config.rs` — `PgStacConfig` and `LeanMode`; tests in `src/config/tests.rs`
- `src/tls.rs` — `TlsVerify` and rustls root setup; tests in `src/tls/tests.rs`
- `src/lean.rs` — lean-mode response handling; tests in `src/lean/tests.rs`
- `src/coverage.rs` — `SampleGrid` for pixel-coverage selection; tests in `src/coverage/tests.rs`
- `src/tests.rs` — client-level tests (cache TTL and size env handling, search identity)
- `testdata/` — CA and leaf PEM fixtures for TLS tests

## Key types and entrypoints

- `PgStac` — the client; `PgStac::new(PgStacConfig)` builds the pool
- `PgStacConfig`, `LeanMode`, `TlsVerify` — connection and behaviour configuration
- `compile_search` / `compile_search_cached` — compile a STAC search to pgSTAC SQL
- `register_search` / `register_search_cached` — store a search and return its hash
- `get_search` / `list_searches` — read stored searches
- `items_for_geometry`, `items_for_search_geometry`, `items_for_pixels`, `items_for_search_pixels` — item selection for tiles
- `get_collection` / `get_collection_cached`, `get_item` / `get_item_cached` — cached metadata reads
- `MosaicItem`, `SearchRecord`, `SearchLimits` — mosaic and search data types
- `PgStacError`, `Lookup` — error and lookup outcome types
- `canonical_json` — stable serialisation used for search identity hashing

## Related invariants

- [pgSTAC search cache identity and read-only compilation](../invariants/pgstac-search-cache-identity.md)

## Verify

```bash
cargo test -p cogzilla-pgstac
```
