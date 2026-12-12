---
title: cogzilla-server
kind: crate
crates:
  - cogzilla-server
paths:
  - crates/cogzilla-server
---

# `cogzilla-server`

Owns the standalone HTTP/1.1 + HTTP/2 binary: TCP listener, graceful shutdown, per-connection write timeouts, allocator tuning, and CLI entry. It does not own any endpoint logic; routes and rendering come from `cogzilla-api` and `cogzilla-tiler`, which it re-exports.

## Module map

- `src/main.rs`, `src/main/tests.rs` — binary entry, CLI parsing, boot
- `src/lib.rs` — re-exports `cogzilla_api` surface plus listener helpers
- `src/http_server.rs`, `src/http_server/tests.rs` — `serve`, `serve_listener`, `serve_listener_with_shutdown`
- `src/http_server/write_timeout.rs` — per-connection write timeout
- `src/alloc_tune.rs`, `src/alloc_tune/tests.rs` — allocator tuning (mimalloc)
- `src/tests.rs` — crate-level tests

## Key types and entrypoints

- `serve_listener_with_shutdown` — main embed point: engine + `TcpListener` + shutdown future
- `serve`, `serve_listener` — listener variants without explicit shutdown
- `TileEngine`, `boot_engine`, `Config` — re-exported from `cogzilla-api`
- `http` module — re-exports `cogzilla_api::http::*` and listener helpers

## Related invariants

- [Cache generation linearizability and scoped invalidation](../invariants/cache-generation-and-invalidation.md)
- [Crate dependency boundaries and ratchets](../invariants/crate-boundaries.md)
- [GPU device health gating and clean CPU fallback](../invariants/gpu-health-and-cpu-fallback.md)
- [HTTP AIMD admission measures local work, not origin latency](../invariants/http-aimd-admission-control.md)
- [HTML UI security headers, pinned CDN SRI hashes, and disable-html-ui toggle](../invariants/http-html-security-headers-and-sri.md)
- [MosaicJSON and STAC scene selection parity across routes](../invariants/mosaic-selection.md)
- [RPC and DEM-assisted orthorectification precedence, security, and cache invalidation](../invariants/tiler-rpc-dem-ortho.md)
- [Zarr v2 vs. v3 fill_value and nodata semantics](../invariants/zarr-fill-value-and-nodata.md)
- [Multipart zonal area union semantics across grid, native, and Zarr pipelines](../invariants/zonal-multipart-union-area.md)

## Verify

```bash
cargo test -p cogzilla-server
```
