# cogzilla-gpu

Optional `wgpu` (Metal, Vulkan, DX12) GPU compute acceleration backend for [Cogzilla](https://github.com/moradology/cogzilla).

Provides hardware-accelerated raster resampling, fused colormap/band-math/DEM/SAR compute pipelines, multi-scene mosaic compositing, histogram/zonal reductions, and VRAM-to-DCT JPEG encoding. Higher-level crates (`cogzilla-tiler`, `cogzilla-api`, `cogzilla-server`, `cogzilla-ml`) gate this crate behind an opt-in `gpu` feature with automatic CPU fallback.

## Main Public Entry Points

- `GpuContext`, `GpuOptions`, `GpuAdapterInfo` — shared `wgpu` device/queue lifecycle (`GpuContext::new` takes explicit options, and `GpuOptions::from_env()` loads CLI settings).
- `GpuCoalescer`, `GpuTileBatcher` — heterogeneous command-buffer micro-batcher and 3D homogeneous tile batcher.
- `DispatchPolicy`, `PolicyOverride`, `DispatchRequest` — startup-calibrated CPU-vs-GPU dispatch cost model (`COGZILLA_GPU_POLICY=auto|always|never`).
- Modules: `coalesce`, `batch`, `resample`, `colormap`, `expr`, `mosaic`, `stats`, `weighted_stats`, `temporal`, `cache`, `jpeg`.

## Installation

```sh
cargo add cogzilla-gpu
```

Requires Rust **1.88+** and a native graphics backend (Metal on macOS, Vulkan on Linux/Windows, or DX12 on Windows).

## Usage

```rust
use cogzilla_gpu::{GPU_POLICY_ENV, GpuOptions, PolicyOverride};

let policy = PolicyOverride::from_lookup(&|key| {
    (key == GPU_POLICY_ENV).then(|| "auto".to_string())
});
assert_eq!(policy, PolicyOverride::Auto);

let opts = GpuOptions::default();
assert!(opts.adapter_index.is_none());
```

To initialize a live GPU device when hardware is available:

```rust,no_run
use cogzilla_gpu::{GpuContext, GpuOptions};

let ctx = GpuContext::new(GpuOptions::default())?;
println!("GPU adapter: {}", ctx.info.name);
# Ok::<(), cogzilla_gpu::GpuError>(())
```

On headless Linux, software adapters such as Mesa Lavapipe are filtered out by default.
To opt in, set `COGZILLA_ALLOW_SOFTWARE_GPU=1` and pass `GpuOptions::from_env()` to
`GpuContext::new`, or pass `GpuOptions { allow_software: true, ..Default::default() }`.

The first uncaptured error or device-loss callback permanently marks that context
unhealthy. `check_healthy()` then returns `GpuError::DeviceLost` with the first cause.
Fall back to CPU on initialization or calibration failure. To resume GPU work after
device loss, create a new `GpuContext`.

## Features & Toolchain Requirements

- **No optional Cargo features**: compiling `cogzilla-gpu` always enables the full `wgpu` compute backend.
- **Native targets only**: not compiled for `wasm32-unknown-unknown`. Downstream workspace crates gate it behind their `gpu` feature so CPU-only and WASM builds never pull in `wgpu`.

## Pre-1.0 Compatibility

`cogzilla-gpu` is in the `0.x` pre-1.0 release series. Public APIs and shader pipeline interfaces may change between minor `0.x` releases; pin to a minor series (for example `0.14`) when embedding.

## Links

- Documentation: https://docs.rs/cogzilla-gpu
- Repository: https://github.com/moradology/cogzilla
- License: [MIT](https://github.com/moradology/cogzilla/blob/main/LICENSE)
