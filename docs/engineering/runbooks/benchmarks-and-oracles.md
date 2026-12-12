---
title: Benchmarks, differential oracles, and WASM builds
kind: runbook
paths:
  - .cargo/config.toml
  - benches/COGMARK.md
  - benches/titiler_diff_oracle.py
  - benches/zarr_parity_oracle.py
  - benches/projection_oracle.py
  - benches/corpus_fuzzer.py
  - .github/workflows/corpus-fuzzer.yml
  - scripts/build-wasm.sh
  - .github/workflows/pages.yml
---

# Benchmarks, differential oracles, and WASM builds

## Build flags and CPU tuning

- [.cargo/config.toml](../../../.cargo/config.toml) sets `-C target-cpu=native` for local builds and benchmarks.
- Override with `RUSTFLAGS=""` whenever you need portable binaries or want to match CI caching behavior in [.github/workflows/ci.yml](../../../.github/workflows/ci.yml).

## Benchmarks

- Local throughput & latency suite: see [benches/COGMARK.md](../../../benches/COGMARK.md) and [docs/benchmarks.md](../../benchmarks.md).
- GPU benchmarks (wgpu Metal/Vulkan): see [docs/gpu-benchmarks.md](../../gpu-benchmarks.md).
- Remote S3 benchmark methodology: see [benches/S3_BENCHMARK.md](../../../benches/S3_BENCHMARK.md).

A `perf(...)` PR should add or point to the benchmark case that proves its claim.
Give the case ID, command and control. Use the `run-bench` label for a full PR
run or dispatch COGMark on the branch to select a group and budget.

```sh
python3 benches/run_suite.py --list
python3 benches/run_suite.py --group cache --group zarr --deterministic-only --max-seconds 120 --output /tmp/suite.json
python3 benches/check_ratchet.py --results /tmp/suite.json --ratchet benches/ratchet.json
```

The budget stops new sections from starting. Build fixtures as described in
[COGMark](../../../benches/COGMARK.md) for COG timings. Build the simd128
package with `bash scripts/build-wasm.sh simd128` to include its size locally.
Timing rows on shared runners are informational. Before tagging a release,
run the full suite on the exact main commit (all groups, no time budget,
deterministic-only off). Publication checks that commit's successful run.

Tighten improved entries in [ratchet.json](../../../benches/ratchet.json).
To accept a worse value, wider tolerance, or removal, edit the entry and
append a waiver with `benchmark_id`, `metric`, numeric `old_value` and
`new_value`, a specific `reason`, and integer `pr`. For tolerance changes
use the old and new percentages. For removals use `null` as the new value.
PR CI checks the diff and preserves waiver history. Waivers never suppress
measurement failures against the current baseline.

Regenerate [benchmarks.md](../../benchmarks.md) with
`python3 benches/render_benchmarks_md.py`. The default inputs are the committed
smoke counters and kernel timings. Pass result files and `--output report.md` to render other runs.

## Differential parity oracles

Before claiming a TiTiler, GDAL, or Zarr behavior difference is intentional, check [docs/titiler-divergences.md](../../titiler-divergences.md) and run the relevant oracle script under `benches/`:

- TiTiler HTTP parity: [benches/titiler_diff_oracle.py](../../../benches/titiler_diff_oracle.py)
- Zarr parity: [benches/zarr_parity_oracle.py](../../../benches/zarr_parity_oracle.py)
- GDAL / resampler / projection oracles: [benches/gdal_oracle.py](../../../benches/gdal_oracle.py), [benches/gdal_resampler_oracle.py](../../../benches/gdal_resampler_oracle.py), [benches/projection_oracle.py](../../../benches/projection_oracle.py)
- Real-world COG/Zarr corpus fuzzer & semantic shrinker: [benches/corpus_fuzzer.py](../../../benches/corpus_fuzzer.py) (workflow: [.github/workflows/corpus-fuzzer.yml](../../../.github/workflows/corpus-fuzzer.yml))
- The workspace test job reuses its debug server to check GeoTIFF point samples against PROJ. Run `uv run --no-project --python 3.12 --with rasterio==1.5.2 --with numpy==2.5.5 --with httpx==0.28.1 benches/projection_oracle.py --cogzilla-bin target/debug/cogzilla-server` after building the server. Only EPSG 9311 may explicitly refuse an unsupported CRS.
- Oracle helper unit tests: `python3 -m unittest benches/test_oracle_lib.py benches/test_corpus_fuzzer.py -v`

### Parquet and GeoParquet

Use a checkout of Parqour at the revision in Cogzilla’s `Cargo.lock`. The [Parquet oracle](../../../benches/parquet_reference_oracle.py) runs its v2 dump example with `--locked` and compares catalog queries against DuckDB. Generate the external checkout’s lockfile once if absent.

```sh
export PARQOUR_DIR="${PARQOUR_DIR:-$PWD/../parqour}"
test -f "$PARQOUR_DIR/Cargo.lock" || cargo generate-lockfile --manifest-path "$PARQOUR_DIR/Cargo.toml"
uv run --with numpy --with pyarrow --with duckdb python benches/parquet_reference_oracle.py
```

### Real-world COG/Zarr corpus fuzzer

`benches/corpus_fuzzer.py` fingerprints local or public STAC COG/Zarr datasets by their structural feature signatures, greedily selects the most diverse subset, runs differential checks (including optional `--check-cpu-vs-gpu`), and shrinks any failure into a self-contained 64x64 GeoTIFF or 2-chunk Zarr fixture with `.regression.json` metadata:

```bash
# Offline unit tests (no network or GDAL/Zarr packages required)
python3 -m unittest benches/test_corpus_fuzzer.py -v

# Local corpus discovery + differential checks against a running cogzilla-server
python3 benches/corpus_fuzzer.py \
  --local-dir benches/fixtures \
  --cogzilla-url http://127.0.0.1:8080 \
  --shrink-dir benches/results/corpus_shrunk \
  --json-out benches/results/corpus_fuzzer_report.json
```

## WASM demo build

Dual-target build (`simd128` + scalar fallback, matching [.github/workflows/pages.yml](../../../.github/workflows/pages.yml)):

```bash
bash scripts/build-wasm.sh dual
```
