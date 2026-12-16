# Benchmarks (v0.17)

How `cogzilla` was measured against TiTiler, what the numbers are, and where it is only close or slower. Everything here comes from the raw results in [`benches/results/v0.17-thales/`](../benches/results/v0.17-thales/), and the charts in `assets/bench-*.png` are drawn from the same files. GPU results are also summarized in [gpu-benchmarks.md](gpu-benchmarks.md).

## Methodology and scientific controls

- **One commit, one machine.** Commit `ffc7d6f6`, run on `2026-12-16` on a Linux x86-64 host: AMD Ryzen Threadripper 3960X 24-Core Processor (48 threads) and an NVIDIA RTX 3090 Ti, rustc 1.100.1 (20ddd0171 2026-11-25), `oha 1.17.0`, Python 3.12.16.
- **Baseline.** TiTiler 2.5.0 (`titiler.core` + `titiler.xarray`) with rasterio 1.5.2 and zarr 3.4.2, run under `uvicorn` (10 workers in cloud runs, one worker per core in scaling runs), using the GDAL cache settings from [`benches/s3_bench.py`](../benches/s3_bench.py).
- **Repeats.** N=5 trials. Each trial starts a **fresh server process**, and variant order rotates every trial.
- **Cold means cold.** For the real-cloud runs the encoded-tile cache and disk cache are off (`--tile-cache-mb 0 --disk-cache-mb 0`, empty cache directory).
- **Statistics.** Tables show the median with the p25–p75 range in brackets. Points whose IQR exceeds 5% of the median are flagged noisy (`*`) in the charts.

## 1. Real cloud I/O

<p align="center">
  <img src="../assets/bench-io-cold-remote.png" alt="Cold first view and pan on real public S3 COGs, Google ARCO-ERA5 Zarr v2 and AlphaEarth S3 Zarr v3, with 0 ms and 3 ms request merging against TiTiler 2.5" width="100%" />
</p>

**First 4×4 view, milliseconds.**

| Dataset | `cogzilla` 0 ms | `cogzilla` 3 ms | TiTiler 2.5 |
| :--- | ---: | ---: | ---: |
| Sentinel-2 B08 (S3, COG) | 903 (837–1,020) | 947 (913–962) | 1,432 (1,257–1,433) |
| Sentinel-2 TCI (S3, COG) | 923 (896–934) | 880 (812–1,008) | 1,745 (1,697–1,923) |
| USGS 3DEP DEM (S3, COG) | 942 (873–1,164) | 1,025 (937–1,153) | 1,889 (1,845–2,056) |
| Copernicus DEM 30 m (S3, COG) | 2,394 (2,350–2,607) | 2,529 (2,470–4,000) | 2,970 (2,744–3,086) |
| Google ARCO-ERA5 (GCS, Zarr v2) | 458 (447–469) | 476 (461–508) | 1,727 (1,624–1,885) |
| AlphaEarth Mosaic (S3, sharded Zarr v3) | 1,666 (1,619–1,734) | 1,616 (1,564–1,709) | 38,926 (38,010–40,273) |
| NOAA GFS (HTTPS, sharded Zarr v3) | 959 (794–1,220) | 818 (816–838) | `500` (`obstore`) |

**Pan right (8 tiles), milliseconds.**

| Dataset | `cogzilla` 0 ms | `cogzilla` 3 ms | TiTiler 2.5 |
| :--- | ---: | ---: | ---: |
| Sentinel-2 B08 (S3, COG) | 204 (203–209) | 121 (119–170) | 568 (559–616) |
| Sentinel-2 TCI (S3, COG) | 223 (220–238) | 253 (199–298) | 666 (644–858) |
| USGS 3DEP DEM (S3, COG) | 509 (399–618) | 428 (367–557) | 1,151 (1,124–1,166) |
| Copernicus DEM 30 m (S3, COG) | 5,216 (3,585–5,350) | 3,600 (3,351–4,413) | 3,541 (2,393–3,659) |
| Google ARCO-ERA5 (GCS, Zarr v2) | 35 (33–36) | 34 (34–39) | 765 (753–782) |
| AlphaEarth Mosaic (S3, sharded Zarr v3) | 680 (623–723) | 666 (610–695) | 8,115 (6,881–8,270) |
| NOAA GFS (HTTPS, sharded Zarr v3) | 452 (239–459) | 446 (316–470) | `500` (`obstore`) |

**Peak RSS (MiB) and total server CPU-seconds (view + pan).**

| Dataset | `cogzilla` 0 ms (RSS / CPU) | `cogzilla` 3 ms (RSS / CPU) | TiTiler 2.5 (RSS / CPU) |
| :--- | ---: | ---: | ---: |
| Sentinel-2 B08 (S3, COG) | 94 MiB / 0.12 s | 91 MiB / 0.11 s | 2,057 MiB / 3.36 s |
| Sentinel-2 TCI (S3, COG) | 98 MiB / 0.16 s | 93 MiB / 0.15 s | 2,064 MiB / 2.98 s |
| USGS 3DEP DEM (S3, COG) | 96 MiB / 0.15 s | 99 MiB / 0.15 s | 2,104 MiB / 6.43 s |
| Copernicus DEM 30 m (S3, COG) | 146 MiB / 0.18 s | 145 MiB / 0.19 s | 2,151 MiB / 3.21 s |
| Google ARCO-ERA5 (GCS, Zarr v2) | 48 MiB / 0.16 s | 48 MiB / 0.14 s | 2,349 MiB / 5.24 s |
| AlphaEarth Mosaic (S3, sharded Zarr v3) | 274 MiB / 0.45 s | 259 MiB / 0.42 s | 10,516 MiB / 19.50 s |
| NOAA GFS (HTTPS, sharded Zarr v3) | 64 MiB / 0.04 s | 66 MiB / 0.05 s | — |

## 2. Core scaling (warm tiles, 1 to 48 threads)

<p align="center">
  <img src="../assets/bench-concurrency-overload.png" alt="Throughput, median latency, CPU cost per 1,000 tiles and memory for cogzilla and TiTiler 2.5 as cores scale from 1 to 48" width="100%" />
</p>

| Workload | Cores | `cogzilla` req/s | TiTiler 2.5 req/s | Speedup | CPU-s / 1k (`cz` vs `tt`) | Steady RSS (`cz` vs `tt`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 256² RGB Bilinear PNG | 1 | 504 | 26 | **19.1×** | 2.0 vs 37.9 | 105 vs 258 MiB |
| 256² RGB Bilinear PNG | 4 | 2,044 | 98 | **20.8×** | 1.9 vs 40.0 | 125 vs 1,301 MiB |
| 256² RGB Bilinear PNG | 16 | 7,184 | 325 | **22.1×** | 2.0 vs 43.6 | 187 vs 3,556 MiB |
| 256² RGB Bilinear PNG | 48 | 10,636 | 537 | **19.8×** | 2.5 vs 53.3 | 269 vs 9,122 MiB |
| 512² RGB Lanczos3 JPEG | 1 | 175 | 29 | **6.1×** | 5.6 vs 35.0 | 95 vs 257 MiB |
| 512² RGB Lanczos3 JPEG | 4 | 604 | 96 | **6.3×** | 5.3 vs 40.3 | 142 vs 1,296 MiB |
| 512² RGB Lanczos3 JPEG | 16 | 2,122 | 272 | **7.8×** | 5.9 vs 52.8 | 241 vs 3,584 MiB |
| 512² RGB Lanczos3 JPEG | 48 | 3,691 | 255 | **14.5×** | 7.7 vs 111.5 | 273 vs 9,208 MiB |

## 3. Overload control (AIMD) and tuning knobs

<p align="center">
  <img src="../assets/bench-aimd-knobs.png" alt="Open-loop overload protection on vs off from 300 to 1,800 req/s, throughput and memory against the cache-size setting, and the working-memory cap" width="100%" />
</p>

| Offered rate (4 cores) | AIMD on `200 OK` p99 (ms) | AIMD off `200 OK` p99 (ms) | Reduction | AIMD on `/healthz` p99 (ms) |
| :--- | ---: | ---: | ---: | ---: |
| 300 req/s | 6.7 (6.5–7.2) | 7.3 (6.6–8.2) | **1.1×** | 0.3 |
| 600 req/s | 97.2 (96.9–99.4) | 401.7 (259.7–450.5) | **4.1×** | 1.2 |
| 900 req/s | 97.4 (96.9–97.7) | 1,049.5 (1,045.2–1,091.2) | **10.8×** | 1.9 |
| 1,200 req/s | 97.1 (97.1–98.6) | 1,023.0 (954.5–1,061.6) | **10.5×** | 1.6 |
| 1,800 req/s | 97.3 (96.7–99.3) | 967.2 (937.5–974.7) | **9.9×** | 1.5 |

## 4. GPU (Vulkan, RTX 3090 Ti) vs CPU (48-thread Threadripper)

<p align="center">
  <img src="../assets/bench-gpu-vs-cpu.png" alt="RTX 3090 Ti Vulkan against 48-thread Threadripper CPU on 512 by 512 JPEG, band-math tiles, and 2048 by 2048 bbox exports" width="100%" />
</p>

| Workload | CPU (`gpu=never`) req/s | GPU (`gpu=auto`) req/s | Speedup | p99 (`CPU` vs `GPU`) |
| :--- | ---: | ---: | ---: | ---: |
| 512² RGB Lanczos3 JPEG | 3,689 | 3,699 | **1.00×** | 13.2 vs 13.3 ms |
| 512² Band-Math Expression PNG | 4,113 | 6,527 | **1.59×** | 11.6 vs 10.7 ms |
| 2048² bbox JPEG | 29 | 29 | **1.01×** | 280.2 vs 280.2 ms |
