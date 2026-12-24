---
title: GPU device health gating and clean CPU fallback
kind: invariant
crates:
  - cogzilla-gpu
  - cogzilla-tiler
  - cogzilla-server
  - cogzilla-zarr
paths:
  - crates/cogzilla-gpu/src/context.rs
  - crates/cogzilla-gpu/src/context/tests.rs
  - crates/cogzilla-gpu/src/coalesce.rs
  - crates/cogzilla-gpu/src/wgpu_util.rs
  - crates/cogzilla-tiler/src/gpu_backend/*.rs
  - crates/cogzilla-tiler/src/gpu_backend/tests/conformance.rs
  - crates/cogzilla-gpu/src/shaders/*.wgsl
  - crates/cogzilla-zarr/src/reader.rs
enforced_by:
  - crates/cogzilla-tiler/src/gpu_backend/tests/conformance.rs::cpu_conformance_controls
  - crates/cogzilla-tiler/src/gpu_backend/tests/conformance.rs::live_gpu_conformance
  - crates/cogzilla-tiler/src/gpu_backend/tests/conformance.rs::semantic_boundaries
  - crates/cogzilla-tiler/src/gpu_backend/tests/conformance.rs::temporal_decline_precedes_narrowing
  - crates/cogzilla-tiler/src/gpu_backend/tests/conformance.rs::semantic_fallback_preserves_health
  - crates/cogzilla-tiler/src/gpu_backend/tests/advanced_parity.rs::commit4_zarr_temporal_streaming_gpu_vs_cpu_parity
  - crates/cogzilla-tiler/src/gpu_backend/tests/advanced_parity.rs::zarr_temporal_device_loss_falls_back_to_cpu_and_is_counted
  - crates/cogzilla-tiler/src/gpu_backend/tests/advanced_parity.rs::zarr_temporal_session_is_counted_in_flight_3539
  - crates/cogzilla-zarr/src/reader/tests.rs::temporal_gpu_failure_falls_back_to_cpu_unless_cancelled_3474
  - crates/cogzilla-zarr/src/reader/tests.rs::temporal_gpu_fallback_reads_one_shard_revision_3474
  - crates/cogzilla-gpu/src/layout_reflection_tests.rs::all_composed_wgsl_shaders_pass_naga_validator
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
4. **Admit `cogzilla-tiler` dispatches through `GpuBackend::admit()` + `decide_at_load()` (#2596):** Every tiler GPU entry point must acquire a `GpuTicket` (health check + `InFlightGuard`) and pass `ticket.active()` to `decide_at_load` (or `decide_for_next_arrival` when probing), never hand-computing `DispatchRequest::in_flight`, so policy units (`active.saturating_sub(1) / 32`) cannot drift across call sites. A Zarr temporal session holds its ticket from `start_session` until `finish_grid` returns or the session is dropped, including while it waits for chunk reads (#3539).
5. **Software adapters are opt-in:** Lavapipe/llvmpipe adapters are excluded unless `GpuOptions::allow_software` or `COGZILLA_ALLOW_SOFTWARE_GPU` is enabled, so GPU-less hosts return `NoAdapter` instead of slow software emulation.
6. **GPU tests silently skip without an adapter:** Set `COGZILLA_REQUIRE_GPU=1` (and `COGZILLA_REQUIRE_GPU_CONFORMANCE=1` for live tiler conformance parity) (plus `COGZILLA_ALLOW_SOFTWARE_GPU=1` on Lavapipe) when verifying GPU changes so a missing adapter fails loudly instead of reporting green (#3307).
7. **Check semantic eligibility before dispatch.** Even under `PolicyOverride::Always`, an unsupported input must return control to the CPU path. Record the reason in `GpuBackend::fallback_snapshot().fallbacks[reason.index()]`. Leave `GpuHealth`, the first device error and cost-policy counters unchanged. The next eligible request can use the same device.
8. **A masked colormapped PNG never changes a colour (`lut_supports_lossless_indexed_nodata`, #3269, #3307, #3328):** An indexed PNG with nodata spends one of its 256 slots on transparency, which `NodataPalette::from_rgb` frees by merging the closest adjacent pair. CPU tile and DEM renderers and GPU `styled_pixel_output_for_lut` (`lut_supports_indexed_u8`, used by `gpu_backend/tile.rs` and `gpu_backend/mosaic.rs`) use indexed output only when the LUT has identical neighbours, so GPU `PLTE`/`tRNS` matches CPU bit-for-bit. Other color LUTs are written as RGBA8 with the exact LUT entries. Grayscale LUTs are written as L/LA on CPU and by `encode_indexed_u8_png`, and route through `Rgba8` in GPU dispatch.
9. **A Zarr temporal GPU failure restarts the window on CPU (#3474):** Errors from `TemporalGpuSession` are the only ones retried. The reader checks the cancel probe, then reads every chunk again with a new shard snapshot. Source, decode and cancellation errors return unchanged. The tiler session records the `GpuFallbackReason`.

## Numerical domains

The [eligibility checks](../../../crates/cogzilla-tiler/src/gpu_backend/eligibility.rs) use decoded block extrema for render jobs and inspect the supplied arrays for direct reductions. These checks cover known input risks. They cannot bound every intermediate of an arbitrary expression.

| Family | GPU domain and boundary behavior |
| --- | --- |
| Tile, bbox, RGB and terrain | Use f32 slabs with representable scale and offset, raster dimensions up to 2²³ and at most eight bands. Single-band nearest and bilinear allow full-range rescaling. Terrain and speckle limit sample magnitude to 2⁴⁶ for unscaled squared terms. Missing singleton-axis halos stay missing. |
| Resampling | Nearest, bilinear, cubic and Lanczos are mapped explicitly. Fixed-tap jobs decline widening. Widened jobs accept effective scales through 4. Cubic ignores inactive taps and falls back on missing contributing taps. Signed f32 kernels accept a valid share within 10⁻⁶ of half. The f64 threshold remains exact. |
| Expressions and filters | Require translatable pointwise bytecode and compatible color formulas. Native trig declines large angles at 10⁷ in source bounds or literals. Brovey and weighted injection divide only for positive pseudo-PAN. Gamma-MAP treats values within four f32 machine epsilons relative to the upper threshold as point targets. |
| Statistics | Unscaled variance uses the 2⁴⁶ bound. Weighted reductions require finite coverage in [0, 1], finite nonnegative row areas up to 2²⁴ and sample magnitude up to 2⁷⁰. A power-of-two scale protects centered moments. The host restores units after the f64 residual-mean correction. |
| Mosaic | Accept 2–32 scenes. Multi-band medoid distances use the unscaled square bound. Standard deviation scales before squaring. IQR interpolates differences of symmetric order statistics. |
| Zarr temporal | Check original timestamps before session creation. Require finite magnitudes up to 2⁴⁶. Slopes also require exact f32 timestamps with nonzero magnitudes at least 10⁻¹². A decline selects CPU accumulation before reading the first chunk. Streaming GPU batches convert prior moments to the new scale before merging. |

The semantic reasons exported to metrics are `precision_domain_exceeded`, `dynamic_range_risk`, `unsupported_spec` and `unsupported_resample`. Existing hard band and scene caps retain the `unsupported` label.

## Verify

```bash
export COGZILLA_REQUIRE_GPU=1 RUST_MIN_STACK=16777216
# Also set COGZILLA_ALLOW_SOFTWARE_GPU=1 on Lavapipe.
cargo test -p cogzilla-gpu --locked
cargo test -p cogzilla-tiler --features gpu --lib gpu_impl --locked
```
