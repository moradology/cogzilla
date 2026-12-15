---
title: cogzilla-gpu
kind: crate
crates:
  - cogzilla-gpu
paths:
  - crates/cogzilla-gpu
---

# `cogzilla-gpu`

Owns the optional wgpu (Metal, Vulkan, DX12) compute path: adapter and device setup, the CPU-vs-GPU dispatch policy, command coalescing and 3D batching, GPU resample, colormap, band-math, mosaic, stats, temporal, and JPEG kernels, and VRAM slab caches. Does not own the CPU fallback pipeline, which callers select, and is not compiled for `wasm32`.

## Module map

- `src/context.rs`, `src/context/tests.rs` — `GpuContext`, adapter selection, `GpuOptions`
- `src/policy.rs`, `src/policy/tests.rs` — `DispatchPolicy`, `PolicyOverride`, `GPU_POLICY_ENV`
- `src/coalesce.rs` — `GpuCoalescer`, heterogeneous micro-batcher
- `src/batch.rs` — `GpuTileBatcher`, homogeneous 3D batches
- `src/resample.rs`, `src/colormap.rs`, `src/expr.rs` — GPU resample, colormap, and band-math bytecode
- `src/mosaic.rs` — `GpuMosaicCompositor`
- `src/stats.rs`, `src/weighted_stats.rs`, `src/temporal.rs` — band stats, zonal stats, and temporal reductions
- `src/jpeg.rs` — `GpuJpegEncoder`, fused VRAM-to-DCT encoding
- `src/cache.rs` — `GpuSlabCache` and related slab caches
- `src/shaders.rs`, `src/wgpu_util.rs` — shader wiring and wgpu helpers
- `src/wire_modes.rs` — test-only check that Rust mode constants match the WGSL
- `src/parity_tests.rs`, `src/tests.rs` — CPU and GPU parity tests

## Key types and entrypoints

- `GpuOptions::from_env()` reads `COGZILLA_GPU_INDEX` (zero-based) and warns on malformed values. `GpuContext::new` uses the supplied options. `new_default()` uses defaults and ignores the environment.
- `DispatchPolicy`, `PolicyOverride` — startup-calibrated CPU-vs-GPU decision
- `GpuCoalescer`, `CoalescedJob` — mixed-job submission batching
- `GpuTileBatcher` — homogeneous tile batches
- `GpuMosaicCompositor` — GPU mosaic compositing
- `GpuStatsReducer`, `GpuWeightedStatsReducer`, `GpuTemporalReducer` — reductions
- `GpuSlabCache`, `GpuMultiBandCache` — LRU VRAM residency
- `GpuJpegEncoder` — VRAM-to-JPEG encoding
- `GpuError`, `ErrorKind` — initialization and execution errors

## Related invariants

- [GPU device health gating and clean CPU fallback](../invariants/gpu-health-and-cpu-fallback.md)

## Verify

```bash
# Needs a native hardware wgpu adapter; software adapters are opt-in via COGZILLA_ALLOW_SOFTWARE_GPU=1.
cargo test -p cogzilla-gpu
```
