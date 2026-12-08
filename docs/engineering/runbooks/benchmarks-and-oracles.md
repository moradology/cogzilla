---
title: Benchmarks, differential oracles, and WASM builds
kind: runbook
paths:
  - .cargo/config.toml
  - benches/COGMARK.md
  - benches/titiler_diff_oracle.py
  - benches/zarr_parity_oracle.py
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

## Differential parity oracles

Before claiming a TiTiler, GDAL, or Zarr behavior difference is intentional, check [docs/titiler-divergences.md](../../titiler-divergences.md) and run the relevant oracle script under `benches/`:

- TiTiler HTTP parity: [benches/titiler_diff_oracle.py](../../../benches/titiler_diff_oracle.py)
- Zarr parity: [benches/zarr_parity_oracle.py](../../../benches/zarr_parity_oracle.py)
- GDAL / resampler / projection oracles: [benches/gdal_oracle.py](../../../benches/gdal_oracle.py), [benches/gdal_resampler_oracle.py](../../../benches/gdal_resampler_oracle.py), [benches/projection_oracle.py](../../../benches/projection_oracle.py)
- Real-world COG/Zarr corpus fuzzer & semantic shrinker: [benches/corpus_fuzzer.py](../../../benches/corpus_fuzzer.py) (workflow: [.github/workflows/corpus-fuzzer.yml](../../../.github/workflows/corpus-fuzzer.yml))
- Oracle helper unit tests: `python3 -m unittest benches/test_oracle_lib.py benches/test_corpus_fuzzer.py -v`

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
