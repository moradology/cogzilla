---
title: Statistics f64 scale/offset precision, raw nodata order, and expression tile semantics
kind: invariant
crates:
  - cogzilla-tiler
paths:
  - crates/cogzilla-tiler/src/statistics/mod.rs
  - crates/cogzilla-tiler/src/statistics/cpu.rs
  - crates/cogzilla-tiler/src/statistics/expr.rs
  - crates/cogzilla-tiler/src/statistics/options.rs
  - crates/cogzilla-tiler/src/statistics/cpu/tests.rs
  - crates/cogzilla-tiler/src/statistics/expr/tests.rs
enforced_by:
  - crates/cogzilla-tiler/src/statistics/cpu/tests.rs::unscale_high_precision_f64_scale_offset_preserves_exact_f64_with_or_without_gpu
  - crates/cogzilla-tiler/src/statistics/expr/tests.rs::unscale_applies_per_band_scale_offset_after_raw_nodata_check
  - crates/cogzilla-tiler/src/statistics/expr/tests.rs::where_expression_receives_nan_on_missing_nodata_and_empty_tiles
  - crates/cogzilla-tiler/src/statistics/expr/tests.rs::constant_expression_evaluates_on_empty_and_all_nodata_tiles
  - crates/cogzilla-tiler/src/statistics/options/tests.rs::compile_stats_parts_and_options_reject_excess_parts_spatial_ops_and_bad_algorithms
---

# Statistics `f64` scale/offset precision, raw nodata order, and expression tile semantics

`/statistics` fast paths (both CPU and GPU) in `crates/cogzilla-tiler/src/statistics/` must preserve exact `f64` unscaling and TiTiler-compatible expression evaluation on nodata/empty tiles.

## Invariants

1. **Gate `f32` fast paths on `scale_offset_needs_f64` (#1654, #2017):** Whenever `scale != f64::from(scale as f32)` or `offset != f64::from(offset as f32)`, both CPU and GPU statistics paths must take the exact `f64` path (and `band_hist_dtype` must choose `Float64` histogram edges) so cancellation cases like `2^24 * (1 + 2^-24) - 2^24 == 1.0` never collapse to `0.0` in `f32`.
2. **Check raw nodata *before* applying `unscale`:** Nodata comparison happens on the raw decoded sample; per-band `scale` and `offset` are applied only to valid samples.
3. **Evaluate `where` and constant expressions on missing/all-nodata tiles:** Do not blindly skip missing or all-nodata tiles for expression stats—`where(...)` must receive `NaN` for missing/nodata inputs (allowing fallback branches to produce valid values), and constant expressions must still evaluate over empty/all-nodata tiles.
4. **Reject unsupported expression forms up front:** `compile_stats_parts` must reject spatial/focal ops, bad algorithms, and excess expression parts before reading tiles.

## Verify

```bash
RUST_MIN_STACK=8388608 cargo test -p cogzilla-tiler --locked --lib statistics::
```
