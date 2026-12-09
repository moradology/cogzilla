---
title: WASM streaming GPU tile rendering
kind: invariant
crates:
  - cogzilla-wasm
paths:
  - examples/wasm-demo/streaming-gpu.js
  - examples/wasm-demo/streaming-viewport.js
  - examples/wasm-demo/cogzilla-custom-layer.js
  - examples/wasm-demo/worker.js
  - examples/wasm-demo/worker-pool.js
enforced_by:
  - benches/wasm/test_streaming_gpu.mjs
---

# WASM streaming GPU tile rendering

Pass `strategy: 'streaming-gpu'` or `'auto'` to `CogzillaStripLayer` to probe the source and render options on load. The default strategy is `'strip'`. The probe checks the compiled codecs, source grids, predictors, masks and selected kernel across the overview pyramid.

| Probe result | Examples | Rendering |
| --- | --- | --- |
| Tier 1 | RGB, single-band rescale, pointwise NDVI on aligned COGs | Emit RGBA rows as their source planes and masks arrive. |
| Tier 2 | Supported DEM hillshade, slope and SAR neighborhood filters | The WASM kernel retains neighboring rows and flushes its trailing rows at tile completion. |
| Tier 3 | Unsupported codecs, horizon, global stretch without a rescale hint, unaligned sources | Use the existing CPU-warped strip layer. Mesh projection failures also select this path. |

The worker pool admits at most six simultaneous tile-data ranges. Reserve all of a strip's planes together. Adjacent tiles in the same source row share a range when each plane's gap is at most 32 KiB. A tile needing less than 72% of its rows keeps independent ranges so the worker can cancel its tail.

Always use `cache: 'no-store'` for these GETs. Chromium's HTTP disk-cache lock can serialize concurrent ranges against the same URL. Feed the response body directly into per-tile sessions, skipping gaps. For compression tag 8, native DEFLATE supplies predictor-encoded bytes to WASM. The session handles predictor reversal, masks and rendering for both decoder paths.

When a native decoder reaches the last needed row, call `outReader.cancel().catch(() => {})` inside the drain loop before breaking. This releases a writer blocked on backpressure. Abort stale fetches and cancel the registered render IDs before freeing sessions. [Render registry lifetime](wasm-cancelable-render-registry.md)

The layer pins the coarsest IFD textures. During refinement it draws fine tiles into a private color and stencil framebuffer, then draws overview pixels only where the fine pass left stencil zero. Transparent fine pixels therefore expose the basemap at any layer opacity. The texture budget includes the pinned overview, fine tiles, and the compositing texture. Contexts without stencil bits use CPU-warped strips. Each transferred RGBA batch updates its native-grid texture with `texSubImage2D`. On the projected mesh, `u_loadedV = loadedRows / drawHeight` clips fragments below the uploaded prefix, leaving the overview visible during refinement and camera movement.

Compare both strategies at the same viewport using the [custom-layer demo](../../../examples/wasm-demo/custom-layer-demo.html). Switching strategy clears engine caches. **First draw** measures source initialization through the first draw with visible raster coverage. The status shows the strategy that actually rendered, including fallback.
