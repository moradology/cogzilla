---
title: cogzilla-api
kind: crate
crates:
  - cogzilla-api
paths:
  - crates/cogzilla-api
---

# `cogzilla-api`

Owns the TiTiler-compatible HTTP surface: routing, request parsing, response shaping, engine state, tile caching, and AIMD admission control. It does not own tile math or dataset decoding (delegated to `cogzilla-tiler`), and it does not bind a socket; that is `cogzilla-server` or an embedder.

## Module map

- `src/http/` — request dispatch, router, per-format handlers (cog, zarr, stac, mosaic, pmtiles, wms, ogc, statistics, analytics)
- `src/api/` — OGC/WMTS/WMS, TileJSON, metadata, HTML viewer, OpenAPI docs
- `src/pgstac_http/` — TiTiler-pgSTAC query parsing and search/mosaic response shaping *(feature `pgstac`)*
- `src/engine.rs` — `TileEngine` state, bounded doc caches, MosaicJSON cache entries
- `src/config/` and `src/config.rs` — env/CLI config and `boot_engine`
- `src/tile_cache.rs` — rendered-tile cache with ETag and singleflight
- `src/aimd.rs` — class-aware AIMD admission limiter
- `src/stac.rs`, `src/stats/` — STAC item loading, asset specs, auto-rescale and stats HTML
- `src/openapi.rs`, `src/landing.html` — OpenAPI document and landing page
- `src/service.rs` — `tower_service::Service` impl *(feature `tower`)*
- `src/http/test_support.rs`, `src/tests.rs` — shared test helpers

## Key types and entrypoints

- `Api` / `Api::handle` — top-level HTTP handler
- `handle_request`, `handle_bytes_request` — raw `hyper` and buffered-bytes dispatch
- `TileEngine` — per-engine state; `with_admin_token`, `with_public_url`, `with_trust_proxy_headers`
- `boot_engine`, `Config`, `CliOverrides`, `EngineBootConfig` — boot from env/CLI
- `TileCache`, `CachedTile` — rendered-tile cache
- `AimdLimiter`, `AimdPermit`, `WorkloadClass` — admission control
- `SceneCatalog`, `MosaicJsonCatalog`, `InMemoryCatalog` — mosaic catalogs

## Related invariants

- [Cache generation linearizability and scoped invalidation](../invariants/cache-generation-and-invalidation.md)
- [HTTP AIMD admission measures local work, not origin latency](../invariants/http-aimd-admission-control.md)
- [HTML UI security headers, pinned CDN SRI hashes, and disable-html-ui toggle](../invariants/http-html-security-headers-and-sri.md)
- [MosaicJSON and STAC scene selection parity across routes](../invariants/mosaic-selection.md)
- [pgSTAC search cache identity and read-only compilation](../invariants/pgstac-search-cache-identity.md)
- [Crate dependency boundaries and ratchets](../invariants/crate-boundaries.md)

## Verify

```bash
cargo test -p cogzilla-api
```
