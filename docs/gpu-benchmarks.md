# GPU benchmarks

When a hardware Vulkan or Metal adapter is present, `cogzilla-server` can render some tiles on the GPU. It checks for a GPU at startup, ignores software renderers, measures how expensive a GPU call is on that machine, and uses the GPU only for work where that pays off. With no GPU it silently uses the CPU. You can force the CPU with `COGZILLA_GPU_POLICY=never`. The GPU code adds under 2 MiB to the server binary, and `cogzilla-lambda` never includes it.

These are the results from the v0.15 run. Method, hardware and statistics are the same as in [benchmarks.md](benchmarks-v0.15.md#methodology-and-scientific-controls).

## Setup

- Commit `0bd6a5dc`, 2026-12-07, N=5 fresh-process trials with the order of the two settings rotated each trial; median with p25–p75 in brackets.
- GPU: NVIDIA RTX 3090 Ti over Vulkan. CPU: AMD Threadripper 3960X, 24 cores / 48 threads, all of it available to both settings.
- The only difference between the two columns is `COGZILLA_GPU_POLICY=auto` (GPU allowed) versus `never` (CPU only). Local satellite fixture, warm cache, 32 clients, 8 seconds per run, tile-cache off.

<p align="center">
  <img src="../assets/bench-gpu-vs-cpu.png" alt="RTX 3090 Ti Vulkan against 48-thread Threadripper CPU on 512 by 512 JPEG and band-math tiles" width="100%" />
</p>

## Results

| Workload | CPU only | GPU `auto` | Difference |
| :--- | ---: | ---: | :--- |
| 512² RGB Lanczos3 JPEG | 4,332 (4,323–4,343) req/s, p99 11.5 ms | 4,345 (4,344–4,348) req/s, p99 11.5 ms | **no difference** |
| 512² Band-math expression (`(b1-b2)/(b1+b2)`) with viridis colors, PNG | 4,818 (4,800–4,841) req/s, p99 10.0 ms | **7,399** (7,358–7,409) req/s, p99 8.9 ms | **1.5× throughput, p50 3.6 vs 6.8 ms** |
| 2048² RGB Lanczos3 `/bbox` JPEG (`c=8`, `COGZILLA_MAX_BULK_EXPORTS=0`) | 31 (31–31) req/s, p99 263.5 ms | 31 (31–31) req/s, p99 264.8 ms | **no difference** (CPU export path) |

Memory (steady resident size): JPEG 261 MiB on CPU against 715 MiB with the GPU; expression 225 MiB against 771 MiB; 2048² `/bbox` 550 MiB against 998 MiB. The GPU setting costs roughly 450–550 MiB of extra memory for the Vulkan driver and buffers, whether or not the GPU wins.

## Where the GPU wins, and where it does not

- **It wins on compute-heavy per-pixel work.** Band math (a formula evaluated for every pixel) is 1.5× faster here, even though this CPU has 48 threads.
- **It does not win on JPEG tiles or `/bbox` crops at these sizes.** The CPU JPEG path is already fast, and a 48-thread CPU keeps up with the GPU; `/bbox` exports stay on the CPU path. If you do not need the GPU for something else, `COGZILLA_GPU_POLICY=never` saves about 450–550 MiB on these workloads.
- **A smaller CPU should benefit more.** The GPU's advantage comes from the same work being done by fewer CPU cores, so it should matter more on hosts with fewer cores than this 48-thread machine. This run did not test that; the CPU was never restricted.
- **Terrain, large mosaics and big analytics requests** are the other places the GPU is designed to help (hillshade, slope, `2048²` statistics and mosaic compositing are batched into shared GPU submissions). They were **not re-measured at this commit**, so no numbers are claimed here. Earlier measurements were taken on older commits and have been removed rather than mixed with these.
- **Apple Silicon (Metal) was not re-run** for this release.

## Reproducing

```bash
cargo build --release -p cogzilla-server
python3 benches/v015_bench_suite.py --suite gpu --trials 5     # writes benches/results/v0.15-thales/gpu.json
python3 benches/plot_benchmarks.py                             # redraws assets/bench-gpu-vs-cpu.png

# Pin a specific GPU on a multi-GPU Linux host
COGZILLA_GPU_INDEX=0 cogzilla-server --bind 127.0.0.1:8080
```

The batching design (how concurrent tiles share one GPU submission) is described in [architecture.md](architecture.md) and the `cogzilla-gpu` crate; the GPU settings are in [configuration.md](configuration.md).
