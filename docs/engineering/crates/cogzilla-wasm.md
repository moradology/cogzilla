---
title: cogzilla-wasm
kind: crate
crates:
  - cogzilla-wasm
paths:
  - crates/cogzilla-wasm
---

# `cogzilla-wasm`

Browser/WASM rendering front end: `fetch()`-backed byte stores, a single-threaded render engine, and `wasm_bindgen` entrypoints. It owns request coalescing, range caching, option parsing, and the cancelable render registry. It does not own decoding, overview selection, algorithms, or mosaic compositing; those route through `cogzilla-tiler`.

## Module map

- `src/lib.rs` — crate root; re-exports the public API and holds the inline `browser_bindings` module (`#[wasm_bindgen]` entrypoints) and the cancelable render registry
- `src/engine.rs` (+ `engine/tests.rs`) — `WasmEngine`: COG, multi-COG, mosaic, and Zarr render dispatch over `TilerContext`
- `src/store.rs` — `WasmByteStore` and telemetry; wraps `FetchByteStore` on wasm32, `MemoryByteStore` on native
- `src/store/backend_wasm.rs` — browser `fetch()` backend (wasm32 only)
- `src/store/backend_native.rs` — native backend used by parity and unit tests
- `src/store/cog.rs` — COG block-store adapter
- `src/coalescer.rs` (+ `coalescer/tests.rs`) — single-flight `Promise` coalescing for concurrent tile fetches
- `src/range_cache.rs` (+ `range_cache/tests.rs`) — `CompressedRangeCache` for compressed byte ranges
- `src/options.rs` (+ `options/tests.rs`) — render/Zarr option parsing, `build_render_plan`, `resolve_tile_geobox`, `resolve_render_style`
- `src/export.rs` (+ `export/tests.rs`, `export/fidelity_tests.rs`) — `encode_cog_buffer` and export pixel limits
- `src/cancel_registry_tests.rs` — ordering tests for the cancel registry
- `tests/parity.rs` — parity against native `cogzilla-tiler` output
- `tests/bytestore_conformance.rs` — `ByteStore` conformance checks

## Key types and entrypoints

- `WasmEngine` (`engine.rs`) — core render engine shared by wasm32 bindings and native tests
- `WasmError` (`engine.rs`) — error type returned by engine calls
- `WasmByteStore` (`store.rs`) — byte store with `local://` in-memory overlay and telemetry
- `StoreTelemetrySnapshot` (`store.rs`) — hit/miss and remote-bytes counters
- `CoalescerConfig` (`coalescer.rs`) — coalescing tuning
- `CompressedRangeCache` (`range_cache.rs`) — default budget `DEFAULT_COMPRESSED_RANGE_CACHE_BYTES`
- `RenderOptions`, `ZarrRenderOptions` (`options.rs`) — request-side options
- `build_render_plan`, `parse_colormap`, `parse_resample` (`options.rs`) — option-to-plan helpers
- `encode_cog_buffer`, `CogExportRequest` (`export.rs`) — COG export path
- `browser_bindings` (`lib.rs`) — `#[wasm_bindgen]` surface; cancel by `request_id`

## Related invariants

- [Crate dependency boundaries and ratchets](../invariants/crate-boundaries.md)
- [WASM binary size budget, monomorphization outlining, and wasm-split gating](../invariants/wasm-binary-size-budget-and-split.md)
- [WASM cancelable render registry ordering and ID reuse](../invariants/wasm-cancelable-render-registry.md)
- [HTTP range coalescing, EOF truncation, and cancellation (native & WASM)](../invariants/range-coalescing.md)

## Verify

```bash
cargo test -p cogzilla-wasm
```
