# Benchmarks

How `cogzilla` was measured against TiTiler, what the numbers are, and where it is only close or slower. Everything here comes from the raw results in [`benches/results/v0.15-thales/`](../benches/results/v0.15-thales/), and the charts are drawn from the same files. GPU results are in [gpu-benchmarks.md](gpu-benchmarks.md).

## Methodology and scientific controls

- **One commit, one machine.** Commit `c1152078`, run on 2026-12-07 on a Linux x86-64 host: AMD Ryzen Threadripper 3960X (24 cores / 48 threads) and an NVIDIA RTX 3090 Ti, kernel 7.2.15, Rust 1.100.1, `oha` 1.17.0, Python 3.12.16. No numbers from other commits or machines are mixed in.
- **Baseline.** TiTiler 2.5.0 (`titiler.core`, and `titiler.xarray` for Zarr) with rasterio 1.5.2, run under `uvicorn` (10 workers in the cloud runs, one worker per core in the scaling runs), using the GDAL cache settings from [`benches/s3_bench.py`](../benches/s3_bench.py).
- **Repeats.** N=5 trials. Each trial starts a **fresh server process**, and the order of the servers rotates every trial so that drift in the machine does not favour one of them.
- **Cold means cold.** For the real-cloud runs the encoded-tile cache and disk cache are off (`--tile-cache-mb 0 --disk-cache-mb 0`, empty cache directory) and the process is new, so every byte comes from the network.
- **Statistics.** Tables show the median with the p25–p75 range in brackets. A point is marked noisy in the raw JSON when that range is wider than 5% of the median. Real-network runs are noisier than local runs, and several cloud rows are noisy.
- **What was counted.** Request counts and bytes come from `cogzilla`'s own `/stats` counters. TiTiler has no equivalent counter in this harness, so TiTiler rows only have time, memory and CPU. Memory is resident set size summed over the whole process tree (TiTiler runs several workers; `cogzilla` is one process).
- **Network.** The cloud runs use anonymous access to public data (`AWS_NO_SIGN_REQUEST=YES`), from one host, over the internet. Absolute times depend on that host's connection.

Reproduce (needs `oha`, the Python packages listed at the top of each script, and a release build of `cogzilla-server`):

```bash
cargo build --release -p cogzilla-server
python3 benches/generate_fixtures.py && python3 benches/generate_zarr_fixtures.py   # local test data
python3 benches/v015_bench_suite.py --suite cpu,aimd,knobs,gpu --trials 5          # writes benches/results/v0.15-thales/
python3 benches/v015_real_cloud_io.py --trials 5                                   # needs network; run on a fast host
python3 benches/plot_benchmarks.py                                                 # redraws assets/bench-*.png
```

## 1. Real cloud I/O

<p align="center">
  <img src="../assets/bench-io-cold-remote.png" alt="Cold first view and pan on real public S3 COGs, Google ARCO-ERA5 Zarr v2 and AlphaEarth S3 Zarr v3, with 0 ms and 3 ms request merging against TiTiler 2.5" width="100%" />
</p>

**What was run.** For each dataset a new server shows a cold 4×4 view (16 tiles requested at once) and then pans right (8 more tiles). `cogzilla` was run with request merging off (0 ms) and on (3 ms, `COGZILLA_RANGE_COALESCE_MS=3`); merging combines nearby range requests that arrive within that window. COGs are at zoom 11, ARCO-ERA5 / NOAA GFS Zarr at zoom 4, and AlphaEarth S3 Zarr v3 at zoom 12. TiTiler 2.5 (`titiler.xarray` / `obstore`) returns `500` on NOAA GFS (`data.dynamical.org` serves `zarr.json` without `Content-Length`; see [titiler-divergences.md](titiler-divergences.md#114-chunked--missing-content-length-https-zarr-v3-stores)), so AlphaEarth on AWS S3 provides the head-to-head Zarr v3 baseline.

**First 4×4 view, milliseconds.**

| Dataset | `cogzilla` 0 ms | `cogzilla` 3 ms | TiTiler 2.5 |
| :--- | ---: | ---: | ---: |
| Sentinel-2 B08 (S3, COG) | 1,257 (1,068–1,325) | 1,085 (1,075–1,172) | 1,492 (1,320–1,589) |
| Sentinel-2 TCI (S3, COG) | 1,507 (1,338–1,704) | 1,229 (1,131–1,301) | 1,962 (1,740–2,314) |
| USGS 3DEP DEM (S3, COG) | 1,150 (1,139–1,255) | 1,186 (1,163–1,230) | 2,651 (2,211–3,451) |
| Copernicus DEM 30 m (S3, COG) | 2,712 (2,229–3,265) | 2,458 (2,445–2,470) | 2,678 (2,654–2,908) |
| Google ARCO-ERA5 (GCS, Zarr v2) | 658 (655–663) | 656 (652–851) | 1,963 (1,784–2,061) |
| AlphaEarth Mosaic (S3, sharded Zarr v3) | 20,475 (20,212–22,683) | 22,033 (20,942–22,411) | 51,726 (42,044–52,675) |
| NOAA GFS (HTTPS, sharded Zarr v3) | 1,604 (1,599–1,744) | 1,626 (1,613–1,642) | `500` (`obstore`) |

**Pan right (8 tiles), milliseconds.**

| Dataset | `cogzilla` 0 ms | `cogzilla` 3 ms | TiTiler 2.5 |
| :--- | ---: | ---: | ---: |
| Sentinel-2 B08 (S3, COG) | 255 (196–258) | 202 (184–205) | 718 (710–767) |
| Sentinel-2 TCI (S3, COG) | 364 (265–408) | 262 (219–270) | 736 (723–910) |
| USGS 3DEP DEM (S3, COG) | 555 (515–748) | 651 (576–802) | 1,605 (1,572–2,095) |
| Copernicus DEM 30 m (S3, COG) | 3,311 (1,935–4,003) | 4,628 (2,076–4,664) | 3,111 (1,605–4,288) |
| Google ARCO-ERA5 (GCS, Zarr v2) | 41 (38–41) | 40 (40–41) | 795 (602–958) |
| AlphaEarth Mosaic (S3, sharded Zarr v3) | 24,589 (22,783–25,358) | 24,115 (23,027–25,307) | 9,135 (8,305–9,510) |
| NOAA GFS (HTTPS, sharded Zarr v3) | 752 (724–811) | 795 (522–814) | `500` (`obstore`) |

**Origin range requests for the first view (`cogzilla` only; TiTiler's are not counted in this harness).**

| Dataset | `cogzilla` 0 ms | `cogzilla` 3 ms |
| :--- | ---: | ---: |
| Sentinel-2 B08 (S3, COG) | 13 (12–13) | 10 (9–11) |
| Sentinel-2 TCI (S3, COG) | 13 (11–14) | 10 (9–11) |
| USGS 3DEP DEM (S3, COG) | 10 (10–11) | 9 (9–10) |
| Copernicus DEM 30 m (S3, COG) | 8 (8–8) | 8 (8–8) |
| Google ARCO-ERA5 (GCS, Zarr v2) | 13 (13–13) | 13 (13–13) |
| AlphaEarth Mosaic (S3, sharded Zarr v3) | 294 (293–295) | 296 (295–297) |
| NOAA GFS (HTTPS, sharded Zarr v3) | 15 (15–15) | 15 (15–15) |

**MiB fetched for the first view (`cogzilla` only).**

| Dataset | `cogzilla` 0 ms | `cogzilla` 3 ms |
| :--- | ---: | ---: |
| Sentinel-2 B08 (S3, COG) | 6.24 (6.24–6.24) | 6.24 (6.24–6.24) |
| Sentinel-2 TCI (S3, COG) | 8.93 (8.93–8.93) | 8.93 (8.93–8.93) |
| USGS 3DEP DEM (S3, COG) | 9.02 (9.01–9.02) | 9.02 (9.02–9.02) |
| Copernicus DEM 30 m (S3, COG) | 13.21 (13.21–13.21) | 13.21 (13.21–13.21) |
| Google ARCO-ERA5 (GCS, Zarr v2) | 2.29 (2.29–2.29) | 2.29 (2.29–2.29) |
| AlphaEarth Mosaic (S3, sharded Zarr v3) | 542.4 (540.5–544.5) | 548.5 (546.7–549.4) |
| NOAA GFS (HTTPS, sharded Zarr v3) | 9.36 (9.36–9.36) | 9.36 (9.36–9.36) |

**Peak memory, MiB, for the view and pan together.**

| Dataset | `cogzilla` 0 ms | `cogzilla` 3 ms | TiTiler 2.5 |
| :--- | ---: | ---: | ---: |
| Sentinel-2 B08 (S3, COG) | 78 (72–79) | 77 (76–81) | 2,079 (2,045–2,098) |
| Sentinel-2 TCI (S3, COG) | 86 (85–88) | 82 (80–88) | 2,095 (2,073–2,100) |
| USGS 3DEP DEM (S3, COG) | 94 (92–95) | 94 (94–98) | 2,140 (2,119–2,143) |
| Copernicus DEM 30 m (S3, COG) | 140 (134–141) | 141 (138–142) | 2,132 (2,128–2,137) |
| Google ARCO-ERA5 (GCS, Zarr v2) | 62 (60–64) | 74 (72–80) | 2,394 (2,391–2,399) |
| AlphaEarth Mosaic (S3, sharded Zarr v3) | 536 (534–541) | 541 (539–545) | 10,973 (10,750–11,100) |
| NOAA GFS (HTTPS, sharded Zarr v3) | 159 (148–163) | 158 (150–174) | `500` (`obstore`) |

**Server CPU-seconds for the view and pan together.**

| Dataset | `cogzilla` 0 ms | `cogzilla` 3 ms | TiTiler 2.5 |
| :--- | ---: | ---: | ---: |
| Sentinel-2 B08 (S3, COG) | 0.11 (0.11–0.11) | 0.11 (0.11–0.11) | 3.16 (2.97–3.34) |
| Sentinel-2 TCI (S3, COG) | 0.15 (0.15–0.15) | 0.14 (0.14–0.14) | 2.65 (2.65–2.72) |
| USGS 3DEP DEM (S3, COG) | 0.13 (0.13–0.14) | 0.14 (0.13–0.14) | 6.42 (6.24–6.52) |
| Copernicus DEM 30 m (S3, COG) | 0.17 (0.16–0.17) | 0.17 (0.17–0.17) | 2.57 (2.54–2.72) |
| Google ARCO-ERA5 (GCS, Zarr v2) | 0.25 (0.25–0.25) | 0.25 (0.24–0.25) | 4.42 (4.41–4.43) |
| AlphaEarth Mosaic (S3, sharded Zarr v3) | 7.82 (7.74–7.88) | 7.82 (7.75–7.84) | 16.68 (16.61–16.82) |
| NOAA GFS (HTTPS, sharded Zarr v3) | 0.37 (0.36–0.37) | 0.36 (0.34–0.37) | `500` (`obstore`) |

**Reading it.**

- On the Sentinel-2 and USGS 3DEP COGs, `cogzilla` is 1.4–2.2× faster on the first view (3 ms setting) and 2.5–3.6× faster on the pan, using 77–94 MiB where TiTiler's workers use about 2.0–2.1 GiB, and 0.11–0.15 CPU-seconds where TiTiler uses 2.65–6.42.
- On ARCO-ERA5 (Zarr v2) the first view is 3.0× faster and the pan is about 20× faster: it needs no network requests at all, because the view already fetched every chunk the pan touches.
- On AlphaEarth Mosaic (64-band sharded GeoZarr v3 on S3), `cogzilla` is **2.5× faster** on the cold viewport (`20.5 s` vs `51.7 s`), uses **2.1× less CPU** (`7.8 s` vs `16.7 s`), and uses **20.5× less RAM** (`536 MiB` vs `10.7 GiB`). On the subsequent pan, TiTiler is faster (`9.1 s` vs `24.6 s`) because its 10 workers retain ~10.7 GiB of decoded chunks in memory, whereas `cogzilla` stays bounded at `536 MiB` and re-fetches chunks evicted from its default cache.
- A 3 ms merging window cut the number of origin requests on the Sentinel-2 files from about 13 to about 10 and made the first view 14–18% faster. On the other datasets it made no useful difference, which is why it is off by default.

## 2. CPU and core scaling

<p align="center">
  <img src="../assets/bench-concurrency-overload.png" alt="Throughput, median latency, CPU cost per 1,000 tiles and memory for cogzilla and TiTiler 2.5 as cores scale from 1 to 48" width="100%" />
</p>

**What was run.** A 3-band 8-bit UTM satellite fixture on local disk, tiles drawn at random from zooms 11–13, caches warm (this is the best case: no network). The server was pinned to 1, 4, 16 or 48 cores with `taskset`, and TiTiler was given the same number of workers. `oha` drove 8 seconds of load with 4 clients at 1 core and 32 clients otherwise. `cogzilla` ran with the GPU off.

**256² RGB Bilinear PNG.**

| Cores | `cogzilla` req/s | TiTiler req/s | Ratio | p50 ms (c / T) | CPU-s per 1k (c / T) | RSS MiB (c / T) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **587 (587–588)** | 28 (28–28) | 20.9× | 8.0 / 134.0 | 1.7 / 35.6 | 92 / 263 |
| 4 | **2,298 (2,290–2,301)** | 98 (97–99) | 23.5× | 13.9 / 328.6 | 1.7 / 39.3 | 112 / 1,313 |
| 16 | **9,147 (8,994–9,219)** | 375 (373–378) | 24.4× | 3.5 / 40.1 | 1.7 / 39.1 | 154 / 3,597 |
| 48 | **12,283 (12,256–12,285)** | 556 (554–562) | 22.1× | 2.6 / 42.5 | 2.2 / 49.6 | 201 / 9,284 (9.1 GiB) |

**512² RGB Lanczos3 JPEG.**

| Cores | `cogzilla` req/s | TiTiler req/s | Ratio | p50 ms (c / T) | CPU-s per 1k (c / T) | RSS MiB (c / T) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **214 (213–215)** | 30 (29–30) | 7.2× | 19.9 / 127.9 | 4.6 / 33.5 | 88 / 268 |
| 4 | **721 (717–725)** | 99 (98–100) | 7.3× | 45.8 / 64.1 | 4.4 / 39.6 | 128 / 1,300 |
| 16 | **2,546 (2,546–2,552)** | 311 (308–311) | 8.2× | 12.8 / 58.4 | 5.0 / 48.1 | 225 / 3,630 |
| 48 | **4,312 (4,304–4,325)** | 325 (324–326) | 13.2× | 7.8 / 86.4 | 6.5 / 91.8 | 262 / 9,368 (9.1 GiB) |

**Reading it.**

- `cogzilla` uses about 2–7 CPU-seconds per 1,000 tiles; TiTiler uses 33–92. That gap is the whole story behind the throughput gap.
- Memory: at 48 cores `cogzilla` holds 201 MiB (PNG) and 262 MiB (JPEG) while TiTiler's 48 workers hold 9.1 GiB each (9,284 and 9,368 MiB), 36–46× less summed worker RSS. Counting PSS (which does not double-count pages shared between workers) the ratio is about 23–31× less at 48 hardware threads.
- Scaling is not linear. PNG throughput goes from 587 req/s on one core to 12,283 on 48 (21×), and JPEG from 214 to 4,312 (20×). Going from 16 to 48 cores adds 34% for PNG (JPEG scales 69% from 16 to 48 threads). The 48 threads are 24 physical cores with two threads each, and the load generator shares the machine.

## 3. Memory, overload and resource knobs

<p align="center">
  <img src="../assets/bench-aimd-knobs.png" alt="Open-loop overload protection on vs off from 300 to 1,800 req/s, throughput and memory against the cache-size setting, and the working-memory cap" width="100%" />
</p>

### Overload protection (AIMD)

A 4-core `cogzilla` serves 512² Lanczos3 JPEG tiles from a pool of 5,104 unique tiles (`z=11..15`, preventing singleflight collisions) while an open-loop load generator drives offered arrival rates from 300 to 1,800 req/s (about 0.4× to 2.6× the 4-core render ceiling of ~683 req/s). Protection is `COGZILLA_AIMD=on` with an 80 ms latency target and a minimum limit of 4. Served req/s counts only `200` responses; `429`/`503` are counted as rejected.

| Offered req/s | Protection | Served req/s | Rejected (`429`/`503`) | p50 ms | p99 ms | `/healthz` p99 ms | Peak RSS MiB |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 300 | off | 300 | 0.0% | 4.9 | 5.3 (5.3–5.4) | 0.2 | 108 |
| 300 | on | 300 | 0.0% | 4.9 | 5.6 (5.3–5.6) | 0.6 | 112 |
| 600 | off | 600 | 0.0% | 5.1 | 11.2 (11.2–11.4) | 1.1 | 125 |
| 600 | on | 600 | 0.0% | 5.1 | 11.2 (11.1–11.2) | 1.2 | 123 |
| 900 | off | 685 | 0.0% | 731.6 | 774.5 (765.4–788.8) | 2.0 | 183 |
| 900 | on | 682 | 23.5% | 72.8 | **91.7** (91.7–93.6) | 1.6 | 141 |
| 1,200 | off | 681 | 0.0% | 739.0 | 778.1 (774.4–780.0) | 1.5 | 178 |
| 1,200 | on | 679 | 42.6% | 71.5 | **95.8** (94.6–96.5) | 1.1 | 137 |
| 1,800 | off | 683 | 0.0% | 744.9 | 773.4 (767.2–776.0) | 1.4 | 181 |
| 1,800 | on | 679 | 61.9% | 72.7 | **92.8** (91.3–93.3) | 1.1 | 137 |

- Up to 600 req/s (below the ~683 req/s 4-core ceiling), protection changes nothing: zero rejections and identical latency.
- From 900 to 1,800 req/s, the unprotected server queues excess work until p99 reaches 773–778 ms and peak RSS climbs to 178–183 MiB. With AIMD on, the server sustains **99.4–99.8%** of maximum goodput (`679–682 req/s`), holds `200 OK` p99 at **92–96 ms** (**8.1–8.4× lower**), keeps `/healthz` p99 at **1.1–1.6 ms**, trims peak RSS by ~42 MiB (`137–141 MiB`), and sheds the exact excess fraction (`23.5%`, `42.6%`, `61.9%`).
- **Workload-class isolation:** Under a simultaneous flood of 24 concurrent `1024²` `/cog/bbox` renders (`Heavy` lane) alongside `150 req/s` of interactive `/cog/tiles` (`Tile` lane), `aimd_on` shed **58.4%** of excess `Heavy` requests while shedding **0.0%** of interactive tiles (`149.9 req/s`, p99 `16.2 ms`, `/healthz` p99 `2.0 ms`) and completing the same number of heavy exports (`257` vs `256`).

### `--cache-mb`

The decoded-block cache, swept on 8 cores with the 256² PNG workload at 32 clients.

| `--cache-mb` | req/s | p50 ms | Steady RSS MiB |
| ---: | ---: | ---: | ---: |
| 0 | 2,112 (2,079–2,124) | 14.6 | 179 |
| 16 | 2,304 (2,300–2,305) | 13.5 | 175 |
| 64 | 4,655 (4,651–4,660) | 6.9 | 127 |
| 256 | 4,673 (4,671–4,692) | 6.9 | 126 |

Once the cache holds the working set (64 MiB here) throughput more than doubles and steady memory is lower, not higher, because the server stops re-decoding and re-allocating. This fixture is small; size the cache to your own hot data.

### `COGZILLA_MAX_WORKING_MEM_MB`

A hard cap on transient working memory used by in-flight requests, tested with 8 clients sending 2048² Lanczos3 crops for 6 seconds (`COGZILLA_MAX_BULK_EXPORTS=0` so only the memory cap applies).

| `COGZILLA_MAX_WORKING_MEM_MB` | Requests served (`200`) | Requests refused (`413`/`503`) | Peak RSS MiB |
| ---: | ---: | ---: | ---: |
| 64 | 0 | 496,636 | 21 |
| 256 | 48 | 327,234 | 255 |
| 1024 | 136 | 0 | 492 |

At 64 MiB the cap is smaller than one 2048² request, so every request is refused before allocation (`413`) and peak RSS stays at 21 MiB. At 256 MiB, `cogzilla` admits concurrent exports up to the ceiling (48 served, peak RSS 255 MiB) and sheds excess load with `503`. At 1024 MiB, all 136 requests complete with zero rejections (peak RSS 492 MiB).

### Request merging on a local 25 ms-RTT origin

One cold 4×4 view against a zero-copy local origin with 25 ms of added latency (full per-fixture results in `benches/results/v0.15-thales/io.json`):

| `COGZILLA_RANGE_COALESCE_MS` | Cold view ms | Origin requests | Egress KiB |
| ---: | ---: | ---: | ---: |
| 0 | 88 | 8 | 14,621 |
| 1 | 95 | 7 | 14,621 |
| 3 | 95 | 8 | 14,621 |
| 5 | 90 | 7 | 14,621 |

On the controlled 25 ms-RTT fixtures (`io.json`), `cogzilla` is **4.3–15.5× faster** than TiTiler on cold 4×4 COG viewports (`76–95 ms` vs `403–1,331 ms`) with **4.5–9.2× fewer** origin requests and **3.0–4.8× less** egress, and **4.0× faster** on Zarr v2 (`355 ms` vs `1,438 ms`, `12.1×` fewer requests). Merging made little difference on this single-band-block local fixture because the view already needed only 7–8 requests; the benefit in section 1 appears on real COGs with many small adjacent reads.

## 4. Honest caveats: where we are close or slower

- **Network-bound cloud reads.** On the Copernicus DEM (the slowest source from this host) the first view is 2,458 ms (3 ms) / 2,712 ms (0 ms) against TiTiler's 2,678 ms, and the pan is 4,628 ms (3 ms) / 3,311 ms (0 ms; p25–p75 1,935–4,003 ms) against 3,111 ms. The spread is very wide, so this is a tie (TiTiler's fetched bytes were not measured; the wait for the network dominates). `cogzilla` still uses 141 MiB against 2.0–2.1 GiB.
- **Merging is not always faster.** On the 3DEP pan the 3 ms setting was slower than 0 ms (651 against 555 ms), and on Copernicus the pans are inside the noise.
- **Local tests are a best case.** Section 2 has no network and a warm cache. Quote the cloud section for first-view latency.
- **Rejecting load is a policy choice.** See the overload section: protection trades rejected requests for bounded latency.
- **GPU is not a universal win.** On 512² Lanczos3 JPEG and 2048² `/bbox` JPEG exports, GPU `auto` matches the 48-thread CPU and adds ~450–550 MiB of additional process RSS ([gpu-benchmarks.md](gpu-benchmarks.md)).
- **Not measured at this commit.** GCS/Azure/HTTP behaviour other than the datasets above, Apple Silicon, small cloud instances, and Zarr v3 against a TiTiler baseline. Earlier results for those were removed rather than mixed with these.
- **Pixel agreement.** Output is the same picture as TiTiler, not the same bytes; see [titiler-divergences.md](titiler-divergences.md).
