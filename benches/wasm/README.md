# WASM Benchmarks & Binary Inspection (`benches/wasm`)

Zero-dependency empirical benchmark and binary-inspection tooling for `cogzilla-wasm` (Issue [#1327](https://github.com/moradology/cogzilla/issues/1327)).

## 1. Build the `wasm-bindgen` Web Package

```bash
cargo build --target wasm32-unknown-unknown --release --locked -p cogzilla-wasm
wasm-bindgen --target web --out-dir /tmp/cogzilla-wasm-bench-pkg \
  target/wasm32-unknown-unknown/release/cogzilla_wasm.wasm
```

## 2. Inspect Generated `.wasm` Binary (`inspect_wasm.py`)

Parses the WASM binary directly (Python 3 stdlib only; optionally enriches with `twiggy` when installed) and reports raw/gzip/brotli sizes, section sizes, memory limits, host imports, static instruction site histograms (`simd128`, `relaxed-simd`, `call_indirect`, `unreachable`, `memory.grow`, scalar `f32`/`f64`, `i64`), and top largest functions:

```bash
# Inspect and save baseline JSON
python3 benches/wasm/inspect_wasm.py \
  /tmp/cogzilla-wasm-bench-pkg/cogzilla_wasm_bg.wasm \
  --json /tmp/wasm_inspect_base.json

# Compare candidate against baseline with CI budgets
python3 benches/wasm/inspect_wasm.py \
  /tmp/cogzilla-wasm-bench-pkg/cogzilla_wasm_bg.wasm \
  --compare /tmp/wasm_inspect_base.json \
  --max-raw-bytes 10000000 \
  --max-gzip-bytes 3000000
```

Run its unit tests:

```bash
python3 -m unittest discover -s benches/wasm -p 'test_*.py' -v
```

## 3. Cross-Engine Throughput, Startup & Memory Benchmark (`bench_wasm.mjs`)

Runs out of the box on **Node.js (V8)**, **Bun (JavaScriptCore)**, or **Deno (V8)** using self-contained synthetic tiled EPSG:3857 GeoTIFFs (and optionally real fixtures in `benches/fixtures/` via `--fixtures-dir`):

```bash
# Node.js (V8) — record baseline
node benches/wasm/bench_wasm.mjs \
  --pkg /tmp/cogzilla-wasm-bench-pkg \
  --json /tmp/wasm_bench_base.json

# Compare after an optimization (optionally including real fixtures)
node benches/wasm/bench_wasm.mjs \
  --pkg /tmp/cogzilla-wasm-bench-pkg \
  --fixtures-dir benches/fixtures \
  --compare /tmp/wasm_bench_base.json

# Run under Bun (JSC) or Deno (V8)
bun benches/wasm/bench_wasm.mjs --pkg /tmp/cogzilla-wasm-bench-pkg
deno run --allow-read benches/wasm/bench_wasm.mjs --pkg /tmp/cogzilla-wasm-bench-pkg
```

### What `bench_wasm.mjs` Measures
- **Cold startup**: `WebAssembly.compile` vs `init()` instantiation latency.
- **Linear memory**: Initial, post-register, and peak `WebAssembly.Memory` size (bytes + 64 KiB pages) and observed growth events.
- **Host–WASM interop**: `cache_stats()` latency (µs/call) and `register_local_cog()` throughput (MiB/s).
- **Warm-cache tile render**: Resampling (`bilinear`, `cubic`), DEM `hillshade`, OKLab `shaded_relief` (`blend_intensity=0` vs `0.6` A/B pair), `horizon` cast shadows, Expression VM (`10*log10(b1)` vs `db` preset A/B pair), and 4-scene mosaic (`lowest`).
- **Cold-decode tile render**: Deflate + Predictor 2/3 decode (plus Zstd/LZW P3 when `--fixtures-dir` is passed).

### 3. Browser-to-Origin Viewport I/O Benchmark (`bench_wasm_io.mjs`)

Replays cold 4×4 viewports, warm repeats, one-tile pan & return, and rapid pan/zoom bursts against a local counting HTTP origin with controllable latency (`--rtt-ms`) and browser-accurate CORS preflight (`OPTIONS`) simulation for both a COG (`mercator_4k_zstd_p3.tif`) and a self-contained sharded Zarr v3 fixture (`#1382`):

```bash
node benches/wasm/bench_wasm_io.mjs \
  --pkg examples/wasm-demo/pkg \
  --fixtures-dir benches/fixtures \
  --rtt-ms 25 \
  --cross-origin \
  --json /tmp/wasm_io_baseline.json
```

Baseline (`main`, Node 24.15.0 / V8 13.6, `rtt=25ms`, `cross_origin=true`):

| Dataset | Scenario | TTFT | Total / p95 | GET (meta / data) | OPTIONS | Origin Bytes | WASM Bytes |
|---|---|---:|---:|---|---:|---:|---:|
| COG (`mercator_4k_zstd_p3.tif`) | `cold_4x4` | 96.9 ms | 245.8 ms | 13 (1 / 12) | 0 | 10.35 MiB | 10.35 MiB |
| COG | `warm_4x4` | 61.6 ms | 61.6 ms | 0 | 0 | 0 B | — |
| COG | `pan_+1x` | 54.6 ms | 131.5 ms | 4 | 0 | 2.54 MiB | — |
| COG | `pan_return` | 65.1 ms | 65.1 ms | 0 | 0 | 0 B | — |
| COG | `rapid_pan_zoom` | — | p95 147.0 ms | 20 (0 / 20) | 0 | 15.37 MiB | 15.50 MiB |
| Sharded Zarr v3 (`1024²`, 2×2 shards) | `cold_4x4` | 120.4 ms | 215.4 ms | 35 (9 / 26) | **4** | 1.56 MiB | 1.56 MiB |
| Sharded Zarr v3 | `warm_4x4` | 80.8 ms | 80.8 ms | 0 | 0 | 0 B | — |
| Sharded Zarr v3 | `pan_+1x` | 62.3 ms | 112.0 ms | 4 | 0 | 228.4 KiB | — |
| Sharded Zarr v3 | `pan_return` | 92.2 ms | 92.2 ms | 0 | 0 | 0 B | — |
| Sharded Zarr v3 | `rapid_pan_zoom` | — | p95 107.2 ms | 36 (6 / 30) | **4** | 1.77 MiB | 1.79 MiB |

## 4. Zero-Copy Tile Views & Batched Viewport Benchmark (`bench_wasm_1323.mjs`)

Benchmarks Issue [#1323](https://github.com/moradology/cogzilla/issues/1323) across 16-tile (4×4), 32-tile (8×4), and 64-tile (8×8) viewports against 2048×2048 tiled EPSG:3857 GeoTIFFs (64 distinct 256×256 internal compressed tiles), comparing owned per-tile exports (`render_tile_rgba_with_handle_cancelable` / `render_tile_with_handle_cancelable`), zero-copy linear-memory views (`WasmTileView`), and batched viewport rendering (`WasmTileBatch` via `render_tiles_batch_with_handle*`, both zero-gather-copy per-slot `tile_view(i)` and contiguous arena `payload_view()`), plus `Cache-Control: no-store` HTTP range revalidation:

```bash
node benches/wasm/bench_wasm_1323.mjs \
  --pkg /tmp/cogzilla-wasm-bench-pkg \
  --json /tmp/wasm_bench_1323.json

# Run WASM zero-copy, memory.grow() detachment, .free() safety, and batch cancellation tests:
node --test benches/wasm/test_*.mjs
```
