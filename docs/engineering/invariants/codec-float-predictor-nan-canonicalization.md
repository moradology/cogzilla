---
title: Float predictor NaN and zero-stat canonicalization across scalar and SIMD
kind: invariant
crates:
  - cogzilla-codec
paths:
  - crates/cogzilla-codec/src/predictor/mod.rs
  - crates/cogzilla-codec/src/predictor/simd_ops.rs
  - crates/cogzilla-codec/src/predictor/pred1.rs
  - crates/cogzilla-codec/src/predictor/pred2.rs
  - crates/cogzilla-codec/src/predictor/pred3.rs
  - crates/cogzilla-codec/src/predictor/tests.rs
enforced_by:
  - crates/cogzilla-codec/src/predictor/tests.rs::float_predictors_canonicalize_nan_in_simd_lanes_and_tail
  - crates/cogzilla-codec/src/predictor/tests.rs::predictor1_signaling_nan_preserves_extrema_and_zero_stats_are_canonical
---

# Float predictor NaN and zero-stat canonicalization across scalar and SIMD

TIFF/COG float predictor reconstruction (predictors 1, 2, and 3) runs across scalar, NEON, and AVX2 paths and must produce bit-identical pixels and block statistics regardless of SIMD width or odd tile widths.

## Invariants

1. **Canonical `NaN` in every SIMD lane and scalar tail:** Any `NaN` payload (e.g. `0x7fc12345`), including in odd-width SIMD tails (widths 17, 33), must decode to canonical `f32::NAN` bits across predictors 1, 2, and 3.
2. **Signaling `NaN`s are quieted and excluded from extrema:** A signaling `NaN` (e.g. `0x7f800001`) must decode to canonical `NaN` without polluting block min/max extrema.
3. **Canonical `±0.0` in block stats:** `finalize_stats` normalizes `-0.0` extrema to `+0.0` bits so scalar and SIMD reductions agree bit-for-bit.
4. **Byte-for-byte SIMD/scalar parity:** Reconstructed buffers from SIMD and scalar paths must match identically across odd widths and multi-band layouts.

## Verify

```bash
RUST_MIN_STACK=16777216 cargo test -p cogzilla-codec --locked predictor::tests
```
