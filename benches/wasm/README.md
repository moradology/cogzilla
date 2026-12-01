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
