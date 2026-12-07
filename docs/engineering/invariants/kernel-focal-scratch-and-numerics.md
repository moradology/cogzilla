---
title: Focal expression thread-local scratch cap and numerical cancellation invariants
kind: invariant
crates:
  - cogzilla-kernel
paths:
  - crates/cogzilla-kernel/src/expr_focal.rs
  - crates/cogzilla-kernel/src/expr_focal/tests.rs
enforced_by:
  - crates/cogzilla-kernel/src/expr_focal/tests.rs::focal_scratch_releases_oversized_buffers_after_wide_eval_1686
  - crates/cogzilla-kernel/src/expr_focal/tests.rs::focal_scratch_reuse_across_varying_sizes_has_no_stale_state
  - crates/cogzilla-kernel/src/expr_focal/tests.rs::focal_std_avoids_catastrophic_cancellation_on_large_offsets
  - crates/cogzilla-kernel/src/expr_focal/tests.rs::sobel_differences_opposing_large_taps_before_adding
  - crates/cogzilla-kernel/src/expr_focal/tests.rs::sobel_nan_propagation_respects_stencil_weights
---

# Focal expression thread-local scratch cap and numerical cancellation invariants

Spatial expression ops (`FocalMean`, `FocalStd`, `Dx`, `Dy`, `Grad`, Gil-Werman min/max) in [crates/cogzilla-kernel/src/expr_focal.rs](../../../crates/cogzilla-kernel/src/expr_focal.rs) reuse thread-local scratch buffers on hot tile paths while handling high-offset DEM/reflectance rasters.

## Invariants

1. **Release oversized thread-local `FOCAL_SCRATCH` buffers (#1686):** After a wide/large evaluation whose scratch exceeds `MAX_FOCAL_SCRATCH_BYTES`, the thread-local buffers must be dropped (`retained_bytes() == 0`) so worker threads do not permanently pin large allocations. Normal tile-sized calls stay retained for zero-alloc reuse and must never leak stale values across varying sizes.
2. **Avoid catastrophic cancellation on high-offset rasters:**
   - `FocalStd` must never use unshifted `E[x²] - E[x]²`: constant high-offset planes (`1_000_000.0`, `-50_000.0`) must yield exact `0.0`, and `100_000 ± 1` must match the `f64` oracle.
   - Sobel `Dx`, `Dy`, and `Grad` must difference opposing taps *before* summing so equal large taps (e.g. `2^54`) cancel cleanly rather than swamping unit differences.
3. **Stencil-weight-accurate `NaN` propagation:** Center `NaN` propagates to `Dx`, `Dy`, and `Grad`; `Dx` ignores N/S taps (`pos 1, 7`) and `Dy` ignores W/E taps (`pos 3, 5`).

## Verify

```bash
RUST_MIN_STACK=16777216 cargo test -p cogzilla-kernel --locked --lib expr_focal::tests
```
