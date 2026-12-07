# GPU benchmarks

When a hardware Vulkan or Metal adapter is present, `cogzilla-server` can render some tiles on the GPU. It checks for a GPU at startup, ignores software renderers, measures how expensive a GPU call is on that machine, and uses the GPU only for work where that pays off. With no GPU it silently uses the CPU. You can force the CPU with `COGZILLA_GPU_POLICY=never`. The GPU code adds under 2 MiB to the server binary, and `cogzilla-lambda` never includes it.

These are the results from the v0.15 run. Method, hardware and statistics are the same as in [benchmarks.md](benchmarks.md#methodology-and-scientific-controls).

## Setup

- Commit `c1152078`, 2026-12-07, N=5 fresh-process trials with the order of the two settings rotated each trial; median with p25–p75 in brackets.
- GPU: NVIDIA RTX 3090 Ti over Vulkan. CPU: AMD Threadripper 3960X, 24 cores / 48 threads, all of it available to both settings.
- The only difference between the two columns is `COGZILLA_GPU_POLICY=auto` (GPU allowed) versus `never` (CPU only). Local satellite fixture, warm cache, 32 clients, 8 seconds per run, tile-cache off.

<p align="center">
  <img src="../assets/bench-gpu-vs-cpu.png" alt="RTX 3090 Ti Vulkan against 48-thread Threadripper CPU on 512 by 512 JPEG and band-math tiles" width="100%" />
</p>

## Results

| Workload (512² tiles) | CPU only | GPU `auto` | Difference |
| :--- | ---: | ---: | :--- |
| RGB Lanczos3 JPEG | 4,307 (4,300–4,328) req/s, p99 11.6 ms | 4,322 (4,312–4,331) req/s, p99 11.6 ms | **no difference** |
| Band-math expression (`(b1-b2)/(b1+b2)`) with viridis colors, PNG | 4,807 (4,777–4,816) req/s, p99 9.9 ms | **7,412** (7,404–7,425) req/s, p99 8.8 ms | **1.5× throughput, p50 3.6 vs 6.8 ms** |

Memory (steady resident size): JPEG 253 MiB on CPU against 710 MiB with the GPU; expression 223 MiB against 780 MiB. The GPU setting costs roughly 450–560 MiB of extra memory for the Vulkan driver and buffers, whether or not the GPU wins.

## Where the GPU wins, and where it does not

- **It wins on compute-heavy per-pixel work.** Band math (a formula evaluated for every pixel) is 1.5× faster here, even though this CPU has 48 threads.
- **It does not win on JPEG tiles at this size.** The CPU JPEG path is already fast, and a 48-thread CPU keeps up with the GPU exactly. If you do not need the GPU for something else, `COGZILLA_GPU_POLICY=never` saves about 457–558 MiB on this workload.
- **A smaller CPU should benefit more.** The GPU's advantage comes from the same work being done by fewer CPU cores, so it should matter more on hosts with fewer cores than this 48-thread machine. This run did not test that; the CPU was never restricted.
- **Terrain, large mosaics and big analytics requests** are the other places the GPU is designed to help (hillshade, slope, `2048²` statistics and mosaic compositing are batched into shared GPU submissions). They were **not re-measured at this commit**, so no numbers are claimed here. Earlier measurements were taken on older commits and have been removed rather than mixed with these.
- **Apple Silicon (Metal) was not re-run** for this release.

## What was left out

The harness also includes a `2048²` crop test. In this run almost every request in it returned an error on both CPU and GPU settings (about 347,000 non-`200` responses against roughly 15 successful requests per second), so it measures error handling, not rendering (it hit the bulk-export limit and returned non-`200` statuses). It is excluded from the chart and from this page, and is in `gpu.json` for anyone who wants to look at why.

## Reproducing

```bash
cargo build --release -p cogzilla-server
python3 benches/v015_bench_suite.py --suite gpu --trials 5     # writes benches/results/v0.15-thales/gpu.json
python3 benches/plot_benchmarks.py                             # redraws assets/bench-gpu-vs-cpu.png

# Pin a specific GPU on a multi-GPU Linux host
COGZILLA_GPU_INDEX=0 cogzilla-server --bind 127.0.0.1:8080
```

The batching design (how concurrent tiles share one GPU submission) is described in [architecture.md](architecture.md) and the `cogzilla-gpu` crate; the GPU settings are in [configuration.md](configuration.md).
