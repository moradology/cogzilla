---
title: GPU device health gating and clean CPU fallback
kind: invariant
crates:
  - cogzilla-gpu
  - cogzilla-tiler
  - cogzilla-server
paths:
  - crates/cogzilla-gpu/src/context.rs
  - crates/cogzilla-gpu/src/context/tests.rs
  - crates/cogzilla-gpu/src/coalesce.rs
  - crates/cogzilla-gpu/src/wgpu_util.rs
  - crates/cogzilla-tiler/src/gpu_backend/mod.rs
enforced_by:
  - crates/cogzilla-gpu/src/context/tests.rs::uncaptured_error_marks_context_unhealthy_without_panicking
  - crates/cogzilla-gpu/src/context/tests.rs::device_destroy_marks_context_unhealthy_and_coalescer_returns_err
  - crates/cogzilla-gpu/src/context/tests.rs::gpu_health_preserves_first_error_on_subsequent_marks
---

# GPU device health gating and clean CPU fallback

`cogzilla-gpu` accelerates rendering on Metal/Vulkan while preserving silent CPU fallback when no hardware GPU is available or a device fails at runtime. See [docs/gpu-benchmarks.md](../../gpu-benchmarks.md) for GPU performance benchmarks.

## Invariants

1. **Uncaptured `wgpu` errors must never panic:** Without `on_uncaptured_error`, `wgpu`'s default handler panics—which aborts the server under `panic=abort`. All device/pipeline creation must go through `GpuContext::new` so errors and device-lost callbacks route into `GpuHealth`.
2. **Health is sticky and preserves the first root cause:** `GpuHealth.first_error` uses a `OnceLock` and cannot be reset. Subsequent errors never overwrite the first failure; recovery requires creating a new `GpuContext`.
3. **Every submit path must gate on `check_healthy()` or use `GpuCoalescer`:** After `device.destroy()`, `GpuCoalescer::submit` must return `Err(GpuError::DeviceLost(_))` so callers fall back to CPU rather than hanging on `map_async`.
4. **Admit `cogzilla-tiler` dispatches through `GpuBackend::admit()` + `decide_at_load()` (#2596):** Every tiler GPU entry point must acquire a `GpuTicket` (health check + `InFlightGuard`) and pass `ticket.active()` to `decide_at_load` (or `decide_for_next_arrival` when probing), never hand-computing `DispatchRequest::in_flight`, so policy units (`active.saturating_sub(1) / 32`) cannot drift across call sites.
5. **Software adapters are opt-in:** Lavapipe/llvmpipe adapters are excluded unless `GpuOptions::allow_software` or `COGZILLA_ALLOW_SOFTWARE_GPU` is enabled, so GPU-less hosts return `NoAdapter` instead of slow software emulation.
6. **GPU tests silently skip without an adapter:** Set `COGZILLA_REQUIRE_GPU=1` (plus `COGZILLA_ALLOW_SOFTWARE_GPU=1` on Lavapipe) when verifying GPU changes so a missing adapter fails loudly instead of reporting green.

## Verify

```bash
COGZILLA_REQUIRE_GPU=1 COGZILLA_ALLOW_SOFTWARE_GPU=1 RUST_MIN_STACK=8388608 \
  cargo test -p cogzilla-gpu --locked context::tests
```
