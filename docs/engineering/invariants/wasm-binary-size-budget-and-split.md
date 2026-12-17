---
title: WASM binary size budget, monomorphization outlining, and wasm-split gating
kind: invariant
crates:
  - cogzilla-wasm
  - cogzilla-kernel
  - cogzilla-proj
paths:
  - crates/cogzilla-wasm/Cargo.toml
  - crates/cogzilla-wasm/src/lib.rs
  - scripts/build-wasm.sh
  - benches/wasm/inspect_wasm.py
  - .github/workflows/ci.yml
enforced_by:
  - .github/workflows/ci.yml::inspect_wasm.py
  - benches/wasm/inspect_wasm.py
---

# WASM binary size budget, monomorphization outlining, and `wasm-split` gating

`cogzilla-wasm` runs in browsers where download and TurboFan compile latency scale directly with `.wasm` size. CI enforces hard raw and gzip byte caps on the `simd128` build (#2623, #2629, #2642).

## Invariants

1. **Stay under the CI binary size budget:** `benches/wasm/inspect_wasm.py` enforces `--max-raw-bytes 7500000` and `--max-gzip-bytes 3000000` on the `simd128` build in [.github/workflows/ci.yml](../../../.github/workflows/ci.yml), matching `benches/ratchet.json` (#3080, #3343). Avoid pulling heavy unconditional dependencies into `cogzilla-wasm/Cargo.toml`.
2. **Outline cold fallbacks and projected CRS arms on `wasm32` (#2623):** Keep cold scalar fallbacks (`cogzilla-kernel`: `sample_bilinear_outlined`, `encode_single_rows`, `sample_band_row`) and heavy projected CRS arms (`cogzilla-proj`: `from_3857_projected`, `from_lonlat_deg_projected`) outlined on `wasm32` so generic monomorphization does not bloat `.wasm` while preserving SIMD128 inner loops and inline `Epsg3857`/`Geographic`/`WorldMercator` fast paths.
3. **Preserve `wasm-split` module boundaries (#2629, #2642):** Keep `split_points.rs` and `operations.rs` feature-gated symmetrically behind `#[cfg_attr(feature = "wasm-split", ...)]` (and optional features like `export-cog`) so both split (`wasm-split-cli`) and non-split builds compile cleanly.

## Verify

```bash
bash scripts/build-wasm.sh simd128 /tmp/cogzilla-wasm-ci-pkg
python3 benches/wasm/inspect_wasm.py /tmp/cogzilla-wasm-ci-pkg/cogzilla_wasm_bg.wasm \
  --no-external-tools --max-raw-bytes 7500000 --max-gzip-bytes 3000000
```
