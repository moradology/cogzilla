# GPU Acceleration & Sustained Workload Benchmarks

`cogzilla-server` builds with `wgpu` GPU acceleration enabled by default (`default = ["gpu", "pgstac"]`, with the `gpu` feature adding **+1.94 MiB** to the stripped release binary: `10.13 MiB` vs `8.19 MiB` CPU-only, with zero bundled C/CUDA libraries). At startup, `GpuBackend` auto-detects hardware Vulkan or Metal adapters, rejects software renderers (`llvmpipe`/SwiftShader), calibrates its `DispatchPolicy` against the adapter's measured dispatch floor, and falls back silently to CPU if no hardware GPU is present or if `COGZILLA_GPU_POLICY=never` is set. `cogzilla-lambda` stays strictly CPU-only (`default-features = false`, zero GPU crates).

## Architecture & Continuous Batching

All tile, preview, bbox, crop, feature, and `/cog/statistics` / `/stac/statistics` GPU renders flow through `GpuCoalescer` ([coalesce.rs](../crates/cogzilla-gpu/src/coalesce.rs)) using a depth-2 double-buffered ring:

- **Continuous micro-batching (`GpuCoalescer`)**: Heterogeneously packs concurrent `Colormap`, `Terrain` (Horn hillshade/slope/aspect/Terrarium/TerrainRGB), `Expr`, `Rgb`, `SarRgb`, `ExprRgb`, `MultiBandF32`, and `ExprRgbF32` jobs into shared `CommandEncoder` submits, eliminating the per-tile dispatch floor (~84 µs on Vulkan RTX 3090 Ti, ~1.5 ms on Metal M5).
- **1-pass fused outputs**: `CoalescedJob::WithJpeg` chains 4:2:0 YCbCr + 8×8 FDCT + quantization directly onto any RGBA8 job in the same `CommandEncoder` (zero RGBA8 readback or re-upload); `CoalescedJob::WithStats` chains the 3-stage `stats.wgsl` reducer directly onto any `RawF32` job (~12 KB readback instead of 16–64 MB).
- **Coordinate compression**: `BboxCoordSource` avoids 128 MB `Exact2D` coordinate uploads via 1D `Separable` (32 KB at `4096²`), 17×17 `Grid2D` for curved CRSs like UTM/Albers/LCC (2.3 KB), and zero-new-binding 1-bit `SeparableMasked` / `Grid2DMasked` polygon masks (2 MB at `4096²`).
- **Standalone single-submit reducers**: Large multi-megabyte operations — `GpuWeightedStatsReducer` (exact analytical coverage & ellipsoidal area-weighted polygon stats + fused `weighted_expr.wgsl` VM), `GpuMosaicCompositor` (multi-scene pixel selection + fused RGB → GPU JPEG with persistent `scene_buf`), and fallback `GpuJpegEncoder` — batch all bands/expressions of a request into 1 GPU submit behind their own mutexes.

---

## Hardware & Threading

All benchmarks in this document were measured on two hardware configurations (no hostnames):

| Configuration | CPU | GPU | API / Memory Model |
| :--- | :--- | :--- | :--- |
| **Linux x86-64 workstation** | AMD Ryzen Threadripper 3960X (`24 cores / 48 threads`) | NVIDIA GeForce RTX 3090 Ti (`24 GiB`) | Vulkan 1.4 (`wgpu`), discrete PCIe, measured dispatch floor `50.0 µs` |
| **macOS arm64 laptop** | Apple M5 (`10-core CPU`: 4P + 6E, `16 GiB` unified RAM) | Apple M5 GPU (`10-core GPU`) | Metal (`wgpu`), unified memory, measured dispatch floor `1,518.8 µs` |

- **CPU threading:** In the **Concurrency Scaling** tables, `1 client` reflects **1 busy CPU core** (single-threaded per-request render); `4`–`128 clients` scale across **all available CPU cores** (`24C/48T` on Threadripper 3960X, `10 cores` on Apple M5). In the **Targeted Single-Endpoint Highlights** table, every CPU baseline is a **single-request (`1 core`)** measurement unless noted otherwise.

## Performance Scaling Overview

<p align="center">
  <img src="../assets/bench-concurrency-overload.png" alt="cogzilla vs TiTiler 2.4 throughput and latency scaling on 256x256 RGB Bilinear PNG and 512x512 RGB Lanczos3 JPEG across Apple M5 and Threadripper 3960X" width="100%" />
</p>

<p align="center">
  <img src="../assets/bench-workload-contention.png" alt="GPU acceleration across heavy single-request endpoints (1-core CPU vs Apple M5 Metal vs RTX 3090 Ti Vulkan), sustained soak p50 latency, and live HTTP AIMD overload goodput and latency" width="100%" />
</p>

*(Reproduce all charts with zero global installs via `uv run benches/plot_benchmarks.py`.)*

---

## Sustained Realistic Map-Server Soak (`e2e_realistic_workload_bench`)

Measured as **3-run medians** at commit `3787b88` (`main`, post-PR #571 separable SIMD Lanczos3 + PR #576 recalibrated `DispatchPolicy`) using [e2e_realistic_workload_bench.rs](../crates/cogzilla-server/examples/e2e_realistic_workload_bench.rs) against the real `TileEngine` with a tiled `2048×2048` 3-band F32 GeoTIFF COG on disk, **encoded-tile cache disabled** (so every request executes a full render + encode), and a 726-tile `z=9..12` Web Mercator viewport pool.

Traffic mix in Scenarios 1–3: **40%** `512×512` RGB Lanczos3 JPEG (`q=85`), **25%** `256×256` DEM Horn Hillshade Lanczos3 PNG, **20%** `512×512` NDVI Expression Cubic + Viridis PNG, **15%** `256×256` Single-band Lanczos3 + Viridis PNG.

### Linux x86-64: Threadripper 3960X (`24C/48T`) + NVIDIA GeForce RTX 3090 Ti (`24 GiB`, Vulkan, `floor = 50.0 µs`)

#### Sustained Mixed Map Traffic (`8s` each, 3× medians)
| Workload | CPU-Only (`24C/48T`) | GPU `auto` (Continuous Batching) | Throughput Speedup |
| :--- | :--- | :--- | ---: |
| **Pan & Zoom** (16 clients, 0–6 ms jitter) | 2,215 req/s (p50=2.8, p95=6.8, p99=9.2 ms) | **2,560 req/s** (p50=**2.3**, p95=**4.4**, p99=**9.1 ms**) | **1.2×** |
| **Mixed Tile Flood** (32 clients, 0 ms think) | 8,400 req/s (p50=3.0, p95=9.0, p99=12.2 ms) | **11,197 req/s** (p50=**2.5**, p95=**5.1**, p99=**12.1 ms**) | **1.3×** |

#### Live Tiles + Heavy Analytics Contention (12 live tile clients + 2 heavy `2048²` clients, `8s`, 3× medians)
| Stream | CPU-Only (`24C/48T`) | GPU `auto` (Continuous Batching) | Speedup |
| :--- | :--- | :--- | ---: |
| **Live Tiles** (12 clients, 2 ms pacing) | 1,828 req/s (p50=2.8, p95=6.9, p99=8.9 ms) | **2,183 req/s** (p50=**2.4**, p95=**5.3**, p99=**9.2 ms**) | **1.2×** |
| **Heavy Analytics** (`2048²` bbox/stats + `1024²` zonal) | 7 req/s (p50=237.7, p95=549.9, p99=556.1 ms) | **45 req/s** (p50=**46.4**, p95=**84.5**, p99=**87.1 ms**) | **6.7×** |

#### Concurrency Scaling (`512×512` RGB Lanczos3 JPEG, `4s` each, 3× medians)
| Concurrency | CPU-Only (`1 core` at c=1 → `24C/48T`) | GPU `auto` | TiTiler 2.4 (`48` workers) | `cogzilla` vs TiTiler |
| :--- | :--- | :--- | :--- | ---: |
| **1 client (1 core CPU)** | **349 req/s** (p50=2.6, p99=8.1 ms) | **349 req/s** (p50=2.6, p99=8.2 ms) | 12.9 req/s (p50=89.0 ms) | **27.1×** |
| **4 clients** | **1,381 req/s** (p50=2.6, p99=8.2 ms) | **1,386 req/s** (p50=2.6, p99=8.2 ms) | 44.8 req/s (p50=91.6 ms) | **30.8×** |
| **16 clients** | **5,299 req/s** (p50=2.7, p99=8.7 ms) | **5,310 req/s** (p50=2.6, p99=8.7 ms) | 155.6 req/s (p50=101.1 ms) | **34.1×** |
| **32 clients** | **7,908 req/s** (p50=4.2, p99=12.8 ms) | **7,874 req/s** (p50=4.2, p99=13.0 ms) | 239.9 req/s (p50=129.6 ms) | **33.0×** |

- **Coalescer & Cache Telemetry**: **72,021** coalesced jobs across **23,053** batches (avg batch = `3.12`, max = `22`); single-band slab cache hit rate **99.8%**. With `DispatchPolicy` recalibrated for separable AVX2+FMA Lanczos3, `512²` RGB tiles stay on CPU (`7,908 req/s`) while DEM Horn hillshade and heavy `2048²` analytics offload to RTX 3090 Ti (**6.7×** faster).

---

### macOS arm64: Apple M5 (`10C CPU / 10C GPU`, Metal, unified memory, `floor = 1,518.8 µs`)

#### Sustained Mixed Map Traffic (`8s` each, 3× medians)
| Workload | CPU-Only (`10 cores`) | GPU `auto` (Continuous Batching) | Notes |
| :--- | :--- | :--- | :--- |
| **Pan & Zoom** (16 clients, 0–6 ms jitter) | **2,586 req/s** (p50=2.1, p95=4.0, p99=5.7 ms) | 1,952 req/s (p50=2.2, p95=12.4, p99=16.5 ms) | DEM Horn offloaded to Metal (`1.5 ms` floor) |
| **Mixed Tile Flood** (32 clients, 0 ms think) | **3,770 req/s** (p50=2.5, p95=40.0, p99=58.4 ms) | 3,256 req/s (p50=7.9, p95=24.4, p99=31.1 ms) | Tighter p99 (`31.1` vs `58.4 ms`) under flood |

#### Live Tiles + Heavy Analytics Contention (12 live tile clients + 2 heavy `2048²` clients, `8s`, 3× medians)
| Stream | CPU-Only (`10 cores`) | GPU `auto` (Continuous Batching) | Speedup |
| :--- | :--- | :--- | ---: |
| **Live Tiles** (12 clients, 2 ms pacing) | **1,958 req/s** (p50=2.7, p95=5.0, p99=7.4 ms) | 1,355 req/s (p50=2.3, p95=24.1, p99=28.5 ms) | — |
| **Heavy Analytics** (`2048²` bbox/stats + `1024²` zonal) | 11 req/s (p50=120.2, p95=404.0, p99=503.7 ms) | **56 req/s** (p50=**34.6**, p95=**52.5**, p99=**62.6 ms**) | **5.2×** |

#### Concurrency Scaling (`512×512` RGB Lanczos3 JPEG, `4s` each, 3× medians)
| Concurrency | CPU-Only (`1 core` at c=1 → `10 cores`) | GPU `auto` | TiTiler 2.4 (`10` workers) | `cogzilla` vs TiTiler |
| :--- | :--- | :--- | :--- | ---: |
| **1 client (1 core CPU)** | **675 req/s** (p50=1.3, p99=3.9 ms) | **669 req/s** (p50=1.4, p99=3.9 ms) | 26.2 req/s (p50=42.1 ms) | **25.8×** |
| **4 clients** | **2,063 req/s** (p50=1.8, p99=5.1 ms) | **1,963 req/s** (p50=1.8, p99=5.3 ms) | 72.7 req/s (p50=57.2 ms) | **28.4×** |
| **16 clients** | **3,321 req/s** (p50=3.1, p99=19.7 ms) | **3,230 req/s** (p50=3.1, p99=21.5 ms) | 99.5 req/s (p50=166.9 ms) | **33.4×** |
| **32 clients** | **3,288 req/s** (p50=3.1, p99=56.5 ms) | **3,200 req/s** (p50=3.1, p99=57.8 ms) | 103.8 req/s (p50=309.7 ms) | **31.7×** |

- **Coalescer & Cache Telemetry**: **23,118** coalesced jobs across **4,280** batches (avg batch = `5.40`, max = `28`); single-band slab cache hit rate **99.6%**.

---

## Targeted Single-Endpoint Highlights (vs. 1-Core CPU Baseline)

Each ratio compares a single GPU request against the same single request on **1 CPU core** of the same machine (Threadripper 3960X for RTX 3090 Ti; Apple M5 CPU for Apple M5 GPU):

| Endpoint / Workload | RTX 3090 Ti (Vulkan) | Apple M5 (Metal) |
| :--- | ---: | ---: |
| `4096²` `/cog/preview` single-band stats (`Separable`) | **0.59 ms** (**1,476.7×** vs 1-core CPU) | — |
| `4096²` UTM EPSG:32610 → WGS84 single stats (`Grid2D`) | **1.33 ms** (**702.5×** vs 1-core CPU) | **8.93 ms** (**42.5×** vs 1-core CPU) |
| `4096²` `/cog/bbox` RGB Lanczos3 JPEG (`Separable`) | **32.26 ms** (**405.3×** vs 1-core CPU) | **56.53 ms** (**85.7×** vs 1-core CPU) |
| `2048²` 4-band F32 `/cog/statistics` (coalesced 1-submit) | **1.37 ms** (**424.5×** vs 1-core CPU) | **5.28 ms** (**47.7×** vs 1-core CPU) |
| `4096²` polygon-masked single stats (1-bit `SeparableMasked`) | **4.36 ms** (**85.5×** vs 1-core CPU) | **7.64 ms** (**23.6×** vs 1-core CPU) |
| `2048²` exact ellipsoidal area-weighted 4-band zonal stats (`cogzilla-zonal`) | **36.29 ms** (**9.4×** vs 1-core CPU) | **17.66 ms** (**5.8×** vs 1-core CPU) |
| `2048²` exact weighted 3× expr (`NDVI;NDWI;EVI`) zonal stats (1-pass GPU VM) | **37.98 ms** (**7.8×** vs 1-core CPU) | **21.19 ms** (**4.6×** vs 1-core CPU) |
| `2048² × 12` styled Median mosaic → JPEG (1-pass fused GPU JPEG) | **31.12 ms** (**7.7×** vs 1-core CPU) | **33.12 ms** (**4.4×** vs 1-core CPU) |
| `2048² × 8 × RGB` Median mosaic → JPEG (1-pass fused RGB → GPU JPEG) | **103.84 ms** (**3.6×** vs 1-core CPU) | **125.71 ms** (**5.4×** vs 1-core CPU) |

---

## Chaos, Torture & Hard-Limit Testing

Adversarial stress testing via [gpu_torture_test.rs](../crates/cogzilla-server/examples/gpu_torture_test.rs) (plus breaking-point and round-3 stress suites run in PRs #345, #348, and #349) surfaced **5 real production failure modes** and established hard operational limits on both Metal (M5) and Vulkan (RTX 3090 Ti):

### Failure Modes Caught & Fixed
1. **Coalescer staging-buffer crash on concurrent `4096²` bursts** *(fixed in PR #348)*: `16` concurrent `4096²` RawRgba jobs (`1 GiB`) exceeded `wgpu`'s `512 MiB` `max_buffer_size` inside `cogzilla-gpu-coalescer`, panicking the background worker thread permanently. Fixed via `CoalescedJob::estimated_staging_and_slot_bytes()`, per-job rejection to CPU, and 1-slot `deferred` batch splitting capped at `min(max_buffer_size/2, 256 MiB)` (all `16/16` now complete in `1.00–1.19 s` with the coalescer alive).
2. **Orphaned-job queue storm on client disconnect** *(fixed in PR #345)*: Dropping ~32,000 futures mid-flight at 1–3 ms timeouts previously left dead jobs draining through `GpuCoalescer`'s unbounded channel for 5+ seconds. Fixed with `GpuCoalescer::submit_cancellable` + RAII `CancelOnDrop` (discards cancelled requests before GPU encoding) and bounded `COGZILLA_GPU_MAX_QUEUED=4096`.
3. **256–2,048 client Tokio async-worker starvation** *(fixed in PRs #345, #348)*: Previously, crossing `max_in_flight × 32` shed tiles to synchronous CPU rendering directly on Tokio's async worker threads, pinning `p95` at `5,000+ ms`. Raising `policy.max_in_flight = 128` (`4,096` coalesced async GPU jobs) eliminated runtime starvation up to 2,048+ concurrent clients.
4. **Mosaic `in_flight` unit mismatch** *(fixed in PR #345)*: `try_composite_mosaic_*` passed raw `in_flight` instead of `in_flight / 32`, locking Mosaic out of the GPU whenever ≥4 tiles were active.
5. **Noisy-neighbor startup floor calibration** *(fixed in PR #345)*: Switched `GpuProfile::calibrate` from median-of-5 to p20-of-7 so a transient GPU spike at boot no longer permanently inflates `dispatch_floor_us`.

### Verified Torture Results (Post-Fix)

| Adversarial Test | RTX 3090 Ti (Vulkan) | Apple M5 (Metal) |
| :--- | :--- | :--- |
| **Degenerate geometry (`1×1`, `1×4096`, `4096×1`, `333×777`), `[0,0]` rescale, all-NaN, 768 MiB mosaic** | Survived (clean fallback) | Survived (clean fallback) |
| **Mid-flight cancel storm (64 tasks, 1–3 ms timeouts, 4s)** | Survived (`2,295` ok, `34,830` dropped cleanly) | Survived (`957` ok, `35,339` dropped cleanly) |
| **Slab-cache thrashing (12–24 distinct COGs, ~1.15 GiB, 5s)** | `6,153–13,199` tiles, `201–436` evictions, 0 OOM | `3,959–4,305` tiles, `505–961` evictions, 0 OOM |
| **256-client flood (5s)** | **4,655 req/s** (`p50=53.7`, `p95=63.1`, `max=104.9 ms`) | **1,560 req/s** (`p50=177.7`, `p95=197.8`, `max=218.4 ms`) |
| **512-client flood (5s)** | **4,109 req/s** (`p50=124.6`, `p95=147.3`, `max=168.3 ms`) | **1,606 req/s** (`p50=344.0`, `p95=377.5`, `max=399.7 ms`) |
| **2,048-client flood (5s)** | **6,144 req/s** (`p50=318.4`, `p95=392.2`, `max=727.9 ms`) | **3,351 req/s** (`p50=609.6`, `p95=659.9`, `max=681.4 ms`) |
| **16× concurrent `4096²` RawRgba (`1 GiB` burst)** | **16/16 ok, 0 err** (`1,000 ms`, coalescer alive) | **16/16 ok, 0 err** (`1,193 ms`, coalescer alive) |
| **Cross-subsystem chaos (64 tile + 4× `4096²` + 4× zonal + 4× mosaic RGB JPEG, 8s)** | `1,518` tiles, `78` `4096²`, `131` zonals, `74` GPU mosaics (`0` fallbacks) | `1,098` tiles, `62` `4096²`, `49` zonals, `35` GPU mosaics (`0` fallbacks) |
| **Adversarial stats (all-NaN, 1-px, const, `-0.0`, `1e-40`, `±1e30`, disjoint hist)** | Survived | Survived |
| **327-op `CustomExprRgb`, deep nesting, 3× `GpuBackend` init/drop** | Survived (0 diffs) | Survived (0 diffs, `100.5 ms` lifecycle) |
| **VRAM delta across 83,473 GPU jobs** | `19,116 → 19,125 MiB` (**+9 MiB / 0 leak**) | Unified memory, 0 leak |

### Known Hard Limits
- **Single-buffer `512 MiB` adapter limit**: Default `wgpu` Metal/Vulkan `max_buffer_size` and `max_storage_buffer_binding_size` are `512 MiB`. Single jobs requiring `> 256 MiB` staging or `> 512 MiB` storage cleanly fall back to CPU.
- **Extreme concurrency (`> 4,096` concurrent uncached jobs)**: Built-in HTTP **AIMD concurrency limiting** (`AimdLimiter`, enabled by default) automatically adapts the concurrency cap to the Little's Law knee (`limit* ≈ throughput × target_rtt`) and sheds excess traffic with HTTP `429 Too Many Requests` (`Retry-After: 1`) in `< 1 ms`, preventing Tokio worker starvation on both CPU-only and GPU servers.
- **`+Inf` expression overflow**: Expressions overflowing to `±Inf` (e.g. `1e38 * 1e38`) are masked as transparent (`!is_finite_f32`) on GPU, whereas CPU `render_expr` only masks `is_nan()` (clamping `+Inf` to opaque `255`).

---

## Adaptive AIMD Concurrency Limiting (`429 Too Many Requests`)

Live HTTP overload benchmarks via [e2e_aimd_overload_bench.rs](../crates/cogzilla-server/examples/e2e_aimd_overload_bench.rs) (`serve_listener` on `127.0.0.1:0`, `512×512` RGB Lanczos3 JPEG across `10,291` unique tiles, zero tile cache, target RTT `100 ms`, concurrent `/healthz` probes every `100 ms`). Heavy non-Nearest CPU RGB renders (`≥ 256²`) run on `tokio::task::spawn_blocking` so Tokio's async I/O workers remain free to answer `/healthz` and shed `429`s even when all CPU cores are saturated.

| Host & Backend | Clients | AIMD | `200 OK` Goodput | `200 OK` p50 | `200 OK` p99 | `429` Shed (p50) | `/healthz` p99 | Converged `limit` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Apple M5 CPU-only (10 cores)** | 128 | OFF | 3,657.4 req/s | 10.9 ms | 290.3 ms | 0 | 33.4 ms | — |
| **Apple M5 CPU-only (10 cores)** | 128 | **ON** | **3,619.2 req/s** | **5.5 ms (2.0×)** | **97.5 ms (3.0×)** | 27,324 (**1.8 ms**) | **16.8 ms** | `17` |
| **Apple M5 GPU `auto` (Metal)** | 256 | OFF | 3,711.8 req/s | 26.3 ms | 448.9 ms | 0 | 148.8 ms | — |
| **Apple M5 GPU `auto` (Metal)** | 256 | **ON** | **3,508.0 req/s** | **10.5 ms (2.5×)** | **181.0 ms (2.5×)** | 43,355 (**3.4 ms**) | **40.1 ms** | `32` |
| **Threadripper 3960X CPU-only (24C/48T)** | 128 | OFF | 7,934.2 req/s | 17.1 ms | 33.4 ms | 0 | 2.8 ms | — |
| **Threadripper 3960X CPU-only (24C/48T)** | 128 | **ON** | **7,834.3 req/s** | **17.4 ms** | **33.8 ms** | 0 | **1.9 ms** | `258` |
| **RTX 3090 Ti + 3960X (Vulkan, 24 GiB)** | 256 | OFF | 8,034.0 req/s | 35.2 ms | 69.9 ms | 0 | 3.2 ms | — |
| **RTX 3090 Ti + 3960X (Vulkan, 24 GiB)** | 256 | **ON** | **7,675.1 req/s** | **26.9 ms (1.3×)** | **56.8 ms (1.2×)** | 24,644 (**0.3 ms**) | **2.5 ms** | `194` |

> **Configuration & Telemetry**: Enabled by default (`COGZILLA_AIMD=off` disables; `COGZILLA_AIMD_TARGET_MS=150`, `COGZILLA_AIMD_MIN_LIMIT`, `COGZILLA_AIMD_MAX_LIMIT=4096`). `/healthz`, `/metrics`, and `OPTIONS` bypass admission control; `4xx` responses call `permit.ignore_rtt()`. Exported in `/metrics` as `cogzilla_aimd_limit`, `cogzilla_aimd_in_flight`, and `cogzilla_aimd_rejected_429_total`.

> **Why AIMD instead of hybrid GPU+CPU work-stealing**: Empirical hill-climbing (`K = 0, 1, 2, 4, 8` CPU helpers stealing from the GPU queue) showed `K = 0` is the global optimum on both hosts — on Apple M5 unified memory, `K = 8` lost **12.8%** throughput to memory-bandwidth contention; on RTX 3090 Ti, `K = 8` blew `p99` up **4.3×** (`42.1 → 180.5 ms`) via CPU stragglers. Pure GPU for heavy work + pure CPU for sub-crossover work + AIMD `429` admission control achieves optimal throughput and tail latency on both CPU-only and GPU deployments.

---

## Mixed-Load Bulk Isolation Ablation & 24-Worker TiTiler 2.5 Comparison

Measured on Linux x86-64 (Threadripper 3960X + RTX 3090 Ti `24 GiB`, Vulkan), with each server pinned to the same 24-thread slice (`taskset -c 0-11,24-35`, 12 physical cores) and a 6-process `aiohttp` load generator on the isolated 24-thread slice (`12-23,36-47`) against a local HTTP COG origin (`satellite_utm10n_rgb_zstd_p3.tif` + `mercator_4k_zstd_p3.tif`).

### Ablation: Eliminating the High-RAM Tile Collapse (`4096 MiB identity`, `--tile-cache-mb 0`, `COGZILLA_AIMD=on`)

Prior to bulk isolation, raising `COGZILLA_MAX_WORKING_MEM_MB` from `512 MiB` to `4096 MiB` admitted unbounded concurrent `4096²` `.npy` exports (`192 MiB` GPU readbacks + `256 MiB` `.npy` + `256 MiB` gzip buffers) into the shared FIFO GPU coalescer and `heavy_lane_sem`, collapsing interactive `512²` tile goodput from `28,164 RPS` down to `432 RPS` (`p99 = 431 ms`). Each fix was measured one by one:

| Ablation Stage | Tile RPS | Tile `p99` | Tile `429` | `4096npy` RPS | GPU `qw_p99` | VRAM | Anon PSS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline (`main`)** | `432` | `431.1 ms` | `519,557` | `7.8` | `≤500 ms` | `1,271 MiB` | `1,930 MiB` |
| **+ Fix A** (early bulk bulkhead + async GPU bbox wait) | `3,947` (`9.1×`) | `178.9 ms` | `555,288` | `4.9` | `≤250 ms` | `1,143 MiB` | `687 MiB` |
| **+ Fix B1** (interactive/bulk coalescer + dedicated bulk frame) | `12,903` (`30×`) | `130.7 ms` | `0` | `5.6` | `≤250 ms` | `535 MiB` | `1,709 MiB` |
| **+ Fix C** (exact `.npy` mask + `16 MiB` gzip cap/bulkhead) | `13,584` (`31×`) | `128.9 ms` | `0` | `5.6` | `≤250 ms` | `527 MiB` | `2,688 MiB` |
| **+ Fix B2 / Wave 2** (`Grid2D` 256-row strips + direct `.npy`, `AIMD=off`) | `22,355` (`51.7×`) | `35.5 ms` | `0` | `3.4` | `≤50 ms` | `303 MiB` | `3,238 MiB` |
| **+ Wave 3** (`p95`-ratio AIMD + pooled `.npy` buffers, `AIMD=on`) | **`20,218`** (**`46.8×`**) | **`34.4 ms`** (**`12.5×`**) | `22,771` | `2.8` | **`≤50 ms`** | **`335 MiB`** | **`1,198 MiB`** |

> **What we ruled out**: Sweeping `MIMALLOC_PURGE_DELAY` (`10` vs. `5000` vs. `-1`, zero purging / `6.2 GiB` PSS) did not eliminate the Tile `429` ratchet — isolating the true culprit as AIMD reacting to sub-1% (`p99.7`) tail jitter at `20k+` RPS. Switching AIMD backoff to require `≥ 5%` slow completions in the `100 ms` window (`p95 > target_ms`) recovered `20,218 RPS` (`p99 = 34.4 ms`) with `COGZILLA_AIMD=on` while keeping `MIMALLOC_PURGE_DELAY=10` for tight RSS.

### RAM-Envelope Scaling (`COGZILLA_AIMD=on`, 512-Client Mixed Torture Flood)

| RAM Profile (`wm` / `cache` / `tile-cache`) | Encoding | Tile RPS | Tile `p99` | Tile `429` | `2048png` RPS (`p99`) | `4096npy` RPS | VRAM |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Small (`512 / 128 / 0 MiB`)** | `gzip` / `identity` | `21,879` / `23,012` | `33.6` / `31.3 ms` | `7,347` / `0` | `18.7` / `17.6` (`139 ms`) | `1.2` / `1.3` | `335 MiB` |
| **Medium (`1024 / 512 / 128 MiB`)** | `gzip` / `identity` | **`33,249` / `34,929`** | **`13.5` / `13.1 ms`** | **`0` / `0`** | `18.0` / `19.9` (`120 ms`) | **`5.4` / `5.4`** | **`267 MiB`** |
| **Large (`4096 / 1024 / 512 MiB`)** | `gzip` / `identity` | **`32,214` / `31,665`** | **`13.9` / `14.0 ms`** | **`0` / `0`** | `12.7` / `11.6` (**`99.7 ms`**) | **`5.5` / `5.8`** | **`267 MiB`** |

### Head-to-Head: Tuned 24-Worker TiTiler 2.5 vs. Single-Process Cogzilla

TiTiler 2.5.0 (`rio-tiler 9.4.16`, `rasterio 1.5.2`) launched with `uvicorn --workers 24 --loop uvloop --http httptools --no-access-log --backlog 2048` and full production GDAL tuning (`GDAL_CACHEMAX=200`, `VSI_CACHE=TRUE`, `VSI_CACHE_SIZE=512MB`, `GDAL_HTTP_MULTIPLEX=YES`, `GDAL_HTTP_MERGE_CONSECUTIVE_RANGES=YES`, `GDAL_BAND_BLOCK_CACHE=HASHSET`, `GDAL_DISABLE_READDIR_ON_OPEN=EMPTY_DIR`) on the identical 24-thread CPU slice (`0-11,24-35`):

| Scenario / Metric | TiTiler 2.5 (24 workers) | Cogzilla-GPU (live, `--tile-cache-mb 0`) | Cogzilla-GPU (`--tile-cache-mb 512`) |
| :--- | ---: | ---: | ---: |
| **Pure `256²` PNG** (256 conc) | `380.8 RPS` (`p99 3,384 ms`) | **`24,559 RPS`** (`p99 23.9 ms`, **64.5×**) | **`79,569 RPS`** (`p99 3.5 ms`, **209×**) |
| **Pure `512²` PNG** (256 conc) | `155.4 RPS` (`p99 7,673 ms`) | **`50,657 RPS`** (`p99 9.3 ms`, **326×**) | **`79,242 RPS`** (`p99 3.9 ms`, **510×**) |
| **Pure `2048²` PNG** (48 conc) | `10.9 RPS` (`p99 7,881 ms`) | **`138.4 RPS`** (`p99 48.3 ms`, **12.7×**) | **`141.2 RPS`** (`p99 46.4 ms`, **13.0×**) |
| **Pure `4096²` `.npy`** (16 conc) | `4.8 RPS` (`1,227 MB/s`, `p99 4,756 ms`) | **`8.1 RPS`** (**`2,075 MB/s`**, `p99 1,585 ms`) | **`8.1 RPS`** (**`2,071 MB/s`**, `p99 1,574 ms`) |
| **Mixed Torture `tile_512`** (512 conc) | `71.4 RPS` (`p99 16,549 ms`) | **`28,192 RPS`** (`p99 84.7 ms`, **395×**) | **`35,916 RPS`** (`p99 13.2 ms`, **503×**) |
| **Mixed Torture `npy_4096`** (512 conc) | `0.0 RPS` (`8.4 MB/s`, 24 timeouts) | **`4.5 RPS`** (**`1,158.5 MB/s`**, `0` timeouts) | **`6.7 RPS`** (**`1,715.8 MB/s`**, `0` timeouts) |
| **Cold Boot / Procs / Open FDs** | `2.37 s` / `26` procs / `2,100` FDs | **`0.50 s`** / **`1` proc** / **`68` FDs** | **`0.50 s`** / **`1` proc** / **`68` FDs** |
| **Idle / Peak / Post-Burst Anon PSS** | `3.2 GiB` / **`26.5 GiB`** / `26.5 GiB` | **`50 MiB`** / **`3.9 GiB`** / `3.0 GiB` | **`50 MiB`** / `5.7 GiB` / `5.7 GiB` |
| **Peak RSS / Peak GPU VRAM** | **`29.0 GiB`** / `0 MiB` | **`4.2 GiB`** / **`239 MiB`** | `6.0 GiB` / **`207 MiB`** |

---

## What These Numbers Do and Don't Say

- **Compute & encode ceiling, not S3 latency**: The soak runs against a local tiled GeoTIFF with warmed decoded blocks in `CogStore`. On cold S3 reads, network I/O and TIFF decompression (DEFLATE/LZW/Zstd) remain on CPU and will dominate single-request latency until blocks enter the cache.
- **Encoded-tile cache was disabled**: Production deployments with `--tile-cache-mb` serve repeat tiles directly from memory without touching CPU or GPU; these numbers measure cache-miss rendering capacity.
- **Tail latency isolation under mixed load**: With `GpuCoalescer` depth-2 pipelining, running heavy `2048²` bbox/stats/zonal jobs concurrently keeps live tile p99 at **19.6 ms** on RTX 3090 Ti (vs `254.2 ms` CPU) and **73.8 ms** on M5 (vs `321.5 ms` CPU).
- **When CPU stays faster**: Very small cold Bilinear single-band tiles on high-dispatch-floor GPUs (like Metal's ~1.5 ms floor) and stacks exceeding the adapter's `max_storage_buffer_binding_size` / `max_buffer_size` are automatically routed to CPU by `DispatchPolicy` and buffer-size guards.
- **CPU-vs-GPU parity verification**: Nightly CI (`.github/workflows/diff-oracle.yml`) runs on GPU-less Ubuntu runners with `--cpu-only`. Full CPU-vs-GPU parity (`--check-cpu-vs-gpu`) is run locally on hardware Metal/Vulkan GPUs (see Reproducing below).

## Reproducing

```bash
# Run the sustained 4-scenario soak benchmark (CPU vs GPU)
cargo run --release -p cogzilla-server --example e2e_realistic_workload_bench

# Verify CPU-vs-GPU parity across the adversarial differential oracle (requires a hardware GPU)
benches/.venv/bin/python benches/adversarial_diff_oracle.py --check-cpu-vs-gpu --cogzilla-bin target/release/cogzilla-server

# Pin a specific GPU on multi-GPU Linux hosts
COGZILLA_GPU_INDEX=0 cargo run --release -p cogzilla-server --example e2e_realistic_workload_bench

# Disable GPU at runtime on any server binary
COGZILLA_GPU_POLICY=never cogzilla-server --bind 127.0.0.1:8080
```
