<p align="center">
  <img src="assets/cogzilla.gif" alt="cogzilla" width="100%" />
</p>

# `cogzilla`

[![CI](https://github.com/moradology/cogzilla/actions/workflows/ci.yml/badge.svg)](https://github.com/moradology/cogzilla/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/moradology/cogzilla)](https://github.com/moradology/cogzilla/releases/latest)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**A COG, STAC, MosaicJSON & Zarr tile server and WebAssembly renderer that speaks TiTiler's API, without GDAL.** Written in Rust. Point your map client at a new base URL—or try the **[live serverless WASM demo](https://moradology.github.io/cogzilla/)** directly in your browser.

## Benchmarks

Measured against TiTiler 2.5.0 on a 24-core / 48-thread Threadripper 3960X + RTX 3090 Ti (see [the v0.15 report](docs/benchmarks-v0.15.md) for full methodology, hardware details, raw JSON results, and caveats).

| Workload | `cogzilla` | TiTiler 2.5 | Speedup |
| :--- | ---: | ---: | :--- |
| **Cold S3 COGs** (Sentinel-2 TCI / USGS 3DEP, 4×4 view & pan) | **1.2 s** view / **262–651 ms** pan | 2.0–2.7 s view / 736–1,605 ms pan | **1.6–2.2× faster views, 2.5–2.8× faster pans** |
| **Cold GCS Zarr v2 / S3 Zarr v3** (ARCO-ERA5 / AlphaEarth) | **658 ms** / **20.5 s** view | 1,963 ms / 51.7 s view | **2.5–3.0× faster views, 21–39× less RAM** |
| **Warm 256² RGB Bilinear PNG** (48 threads) | **12,283 req/s** (2.2 CPU-s/1k) | 556 req/s (49.6 CPU-s/1k) | **22× throughput, 23× less CPU** |
| **Warm 512² RGB Lanczos3 JPEG** (48 threads) | **4,312 req/s** (6.5 CPU-s/1k) | 325 req/s (91.8 CPU-s/1k) | **13× throughput, 14× less CPU** |
| **Memory under load** (cold cloud / 48-thread warm) | **62–536 MiB** / **201–262 MiB** | 2.0–10.7 GiB / 9.1 GiB | **15–46× less RAM** |

### Lean cloud I/O

`cogzilla` coalesces range reads, deduplicates in-flight fetches across concurrent tiles, and batches remote misses across requests. The server defaults to a 3 ms adaptive window with a 10 ms maximum. Set `COGZILLA_RANGE_COALESCE_MS=0` to disable it, the default for `CogStore::new()`. On public S3/GCS datasets, first views are 1.4–3.0× faster and pans are 2.5–20× faster, using 15–32× less memory and 15–49× less CPU.

<p align="center">
  <img src="assets/bench-io-cold-remote.png" alt="Cold first view and pan on real public S3 COGs, Google ARCO-ERA5 Zarr v2 and AlphaEarth S3 Zarr v3 against TiTiler 2.5" width="100%" />
</p>

### Fast native CPU rendering

Tiles are decoded, reprojected, resampled, and encoded in native Rust with no Python or GDAL in the request path. Rendering costs 2–7 CPU-seconds per 1,000 tiles (vs 33–92 for TiTiler) and scales cleanly across cores: from 587 to 12,283 PNG tiles/s between 1 and 48 threads.

<p align="center">
  <img src="assets/bench-concurrency-overload.png" alt="Throughput, median latency, CPU cost per 1,000 tiles and memory for cogzilla and TiTiler 2.5 as cores scale from 1 to 48" width="100%" />
</p>

### Flat memory and bounded tail latency

Because `cogzilla` runs as a single process with shared caches, memory stays predictable instead of multiplying per worker. Under overload, built-in AIMD admission control sheds excess traffic with `429` before queues build up—at 1,800 req/s on 4 cores (~2.6× capacity), it keeps `200 OK` p99 at **93 ms** vs **773 ms** (**8.3× lower**), holds `/healthz` p99 at **1.1 ms**, and sustains 99.4% of peak goodput. `--cache-mb` and `COGZILLA_MAX_WORKING_MEM_MB` let you tune cache footprint and in-flight working memory directly.

<p align="center">
  <img src="assets/bench-aimd-knobs.png" alt="Open-loop overload protection on vs off from 300 to 1,800 req/s, throughput and memory against the cache-size setting, and the working-memory cap" width="100%" />
</p>

<details>
<summary><strong>GPU acceleration (Vulkan / Metal)</strong>: 1.5× faster on band math, automatic CPU fallback</summary>

When a hardware GPU is available, `cogzilla-server` automatically offloads compute-heavy shaders and falls back to CPU otherwise. On an RTX 3090 Ti vs 48 CPU threads, 512² band-math PNGs jump from 4,818 to **7,399 req/s** (**1.5×**), while 512² JPEG tiles and 2048² `/bbox` exports match the 48-thread CPU. See [docs/gpu-benchmarks.md](docs/gpu-benchmarks.md) for full results and memory trade-offs.

<p align="center">
  <img src="assets/bench-gpu-vs-cpu.png" alt="RTX 3090 Ti Vulkan against 48-thread Threadripper CPU on 512 by 512 JPEG, band-math tiles, and 2048 by 2048 bbox exports" width="100%" />
</p>
</details>

<p align="center">
  <img src="assets/terrain-gallery.jpg" alt="Mt. Rainier rendered six ways by cogzilla: colormapped elevation, hillshade, slope, aspect, Terrarium RGB and Mapbox Terrain-RGB" width="100%" />
</p>

*Mt. Rainier from the public Copernicus 30 m DEM on S3—rendered on the fly as elevation, hillshade, slope, aspect, Terrarium, and Mapbox Terrain-RGB.*

## Try the demo

- **In your browser (zero backend):** Open the **[live WebAssembly demo](https://moradology.github.io/cogzilla/)** to decode COGs, sharded Zarr v3, STAC mosaics, and terrain algorithms directly from cloud buckets.
- **Locally with Docker:**

```bash
docker run --rm -p 8080:8080 ghcr.io/moradology/cogzilla:0.16.0
```

Then open <http://localhost:8080> for built-in Sentinel-2, Mt. Rainier 3D terrain, `/stac` expression, and click-to-inspect `/point` demos—or paste your own COG URL.

<p align="center">
  <img src="assets/demo-page.jpg" alt="The cogzilla demo page: Mt. Rainier in 3D with a sidebar of demos and a tile-time readout" width="100%" />
</p>

## Install & use

Request tiles from any COG over HTTP, S3, GCS, or Azure Blob:

```text
GET http://localhost:8080/cog/tiles/WebMercatorQuad/{z}/{x}/{y}.png?url=s3://your-bucket/your.tif
```

Prebuilt Linux/macOS binaries and **AWS Lambda** zips ([deploy guide](deploy/lambda/README.md)) are on the [releases page](https://github.com/moradology/cogzilla/releases/latest). Cargo installs from crates.io are planned for the CLI release wave. To build both binaries from this checkout:

```bash
cargo build --release --locked -p cogzilla-server -p cogzilla-ml
```

See [`crates/cogzilla-server/README.md`](crates/cogzilla-server/README.md) and [`crates/cogzilla-ml/README.md`](crates/cogzilla-ml/README.md) for feature flags and portable source builds (`RUSTFLAGS=""` overrides `.cargo/config.toml`'s `target-cpu=native`).

### Embed as a library

#### Rust

Mount the same routes directly inside your own `axum` or `tower` app via [`cogzilla-api`](crates/cogzilla-api/README.md):

```toml
[dependencies]
cogzilla-api = { version = "0.16", features = ["tower"] }
```

#### Python

Install the optional `xarray` extra with `pip install 'cogzilla[xarray]'` to use `.to_xarray()`.
This example reads a preview with up to 1024 pixels on the longest side.

```python
import cogzilla

data = cogzilla.open_cog(url).read().to_xarray()
```

Reader options are keyword-only. Use `bands=1` for one band or `bands=[1, 2, 3]`
for several. Band numbers start at 1. For example, `reader.render(bands=1,
resampling="nearest", colormap="viridis")` renders a single band.
Use `max_scenes` to cap catalog searches and mosaics.

#### JavaScript / WASM

Render a PNG tile in the browser with [`@cogzilla/wasm`](packages/cogzilla-wasm/README.md).

```js
import { createRenderer } from '@cogzilla/wasm';

const renderer = await createRenderer();
const cog = await renderer.openCog(url);
const tile = { z: 0, x: 0, y: 0 };
const png = await cog.renderTile(tile);
renderer.dispose();
```

## What it does

- **TiTiler-compatible API:** `/cog` (tiles, WMS, viewer, previews, crops, point/profile, statistics), `/stac`, `/mosaicjson`, `/mosaic` (STAC-GeoParquet), `/zarr` (Zarr v2/v3, sharding, Icechunk, Kerchunk, GeoZarr/OME-Zarr), `/pmtiles`, `/algorithms`, `/colorMaps`, `/tileMatrixSets`, and optional [pgSTAC](docs/api.md#pgstac).
- **Formats & projections:** All 8 numeric + complex SAR dtypes; DEFLATE, ZSTD, LZW, LERC, JPEG, JPEG XL, and WebP; 3,280+ EPSG CRSs in pure Rust.
- **On-the-fly rendering:** Rescaling, all 211 `rio-tiler` colormaps, all 15 GDAL resampling methods, band-math expressions, terrain algorithms (hillshade, slope, aspect, contours, Terrarium/Terrain-RGB), and automatic `wgpu` GPU acceleration (Vulkan/Metal) with CPU fallback.
- **Cloud & runtimes:** S3, GCS, Azure Blob, and HTTP using standard GDAL env vars. Builds as a native server, AWS Lambda, browser WASM renderer, GeoAI CLI, or Python package—with RAM/disk caches, AIMD overload protection, `ETag`s, and Prometheus metrics.

## Coming from TiTiler

Point your client at the new base URL. Routes pass 1,462 live differential checks against TiTiler 2.4.1, `titiler.xarray`, and `titiler.mosaic` nightly. Unsupported options return `400`/`422` rather than being silently ignored; intentional improvements and differences are listed in [docs/titiler-divergences.md](docs/titiler-divergences.md). If you need custom Python readers/algorithms or [not-yet-implemented pgSTAC options](docs/api.md#not-there-yet), stick with TiTiler.

> **Public internet deployment:** Set `COGZILLA_ALLOWED_URL_PREFIXES`. By default the server opens any `url=` it is given, including local paths.

## Standalone crates

The format, codec, and math building blocks under `cogzilla` live in their own repositories. Each is a standalone Rust crate with no GDAL or PROJ dependency, and you can use any of them without the tile server.

| Crate | Layer | What it does |
| :--- | :--- | :--- |
| [`pure-proj`](https://github.com/moradology/pure-proj) | Projections | Pure-Rust CRS engine: 4,000+ EPSG codes, WKT/PROJJSON, closed-form projections, geodesics, Helmert shifts, RPC and GCP sensor models |
| [`cog-header`](https://github.com/moradology/cog-header) | Formats | Sans-IO, codec-free TIFF / BigTIFF / COG header and IFD parser with GeoKeys, GCPs, RPC00B, and GDAL metadata |
| [`zarr-virtual`](https://github.com/moradology/zarr-virtual) | Formats | Sans-IO, read-only Icechunk v1/v2 and Kerchunk v1 virtual Zarr stores |
| [`parqour`](https://github.com/moradology/parqour) | Formats | Minimal sans-IO ranged Apache Parquet reader with GeoParquet bbox pruning; no arrow/parquet/thrift |
| [`tifflzw`](https://github.com/moradology/tifflzw) | Codecs | Fast, zero-dependency TIFF LZW decoder hardened against hostile input |
| [`deltiff`](https://github.com/moradology/deltiff) | Codecs | SIMD TIFF Predictor 2/3 (horizontal and floating-point differencing) plus byte-plane shuffle/unshuffle |
| [`blosc-decode`](https://github.com/moradology/blosc-decode) | Codecs | Safe Blosc 1.x decoder (blosclz, lz4, zlib, zstd) with shuffle/bitshuffle |
| [`jxlite`](https://github.com/moradology/jxlite) | Codecs | Zero-dependency JPEG XL Modular lossless and near-lossless encoder |
| [`pnjet`](https://github.com/moradology/pnjet) | Codecs | Fast, bounded PNG encoder/decoder with SIMD row filtering and libdeflater/zlib-rs backends |
| [`rastermath`](https://github.com/moradology/rastermath) | Rendering | Band-math expression parser, SIMD bytecode VM, focal ops, and a stable opcode IR for GPU backends |
| [`cmaps`](https://github.com/moradology/cmaps) | Rendering | 211 built-in colormaps, precomputed 256-entry RGBA LUTs, and rio-color style color formulas |
| [`isoline`](https://github.com/moradology/isoline) | Vector | Watertight marching-squares contours, nested isobands, GDAL-style polygonize, and direct MVT encoding |
| [`exactcover`](https://github.com/moradology/exactcover) | Vector | Exact (exactextract-style) sub-pixel polygon coverage, authalic area weighting, zonal stats, and rasterization |

## Documentation

| | |
| :--- | :--- |
| [API](docs/api.md) | Every route and parameter, pgSTAC support, example requests, and live demo links |
| [Intentional divergences from TiTiler](docs/titiler-divergences.md) | Where `cogzilla` deliberately improves on or diverges from TiTiler 2.4.1 / GDAL |
| [Running and configuring](docs/configuration.md) | Flags, cache sizing, GPU/AIMD tuning, cloud credentials, pgSTAC, and operational endpoints |
| [HA Docker Compose + NGINX](examples/ha-nginx/README.md) | Two-node cluster with consistent-hash routing on `?url=` and automatic failover |
| [AWS Lambda](deploy/lambda/README.md) | One-command deploy script, SAM template, and Terraform snippet |
| [Benchmarks](docs/benchmarks-v0.15.md) | Method, raw results and honest caveats for every number above |
| [GPU benchmarks](docs/gpu-benchmarks.md) | RTX 3090 Ti Vulkan against the 48-thread CPU, and how GPU batching works |
| [How it works](docs/architecture.md) | Why there is no GDAL, the 21-crate workspace graph, `DatasetReader`, CI boundary checks, and pipeline stages |
| [Glossary & naming conventions](docs/glossary.md) | Canonical vocabulary (block/tile/strip, slab, window, store, source, bounds, CRS/GeoBox) and public type suffix rules |
| [Cache architecture](docs/cache-tiers.md) | Tier 0–2 block/tile caches, Zarr/PMTiles/catalog/GPU caches, freshness, and invalidation |
| [Zarr integration](docs/zarr-integration.md) | Zarr v2/v3, sharding, Icechunk, Kerchunk JSON/Parquet, curvilinear grids, and safety caps |
| [Releasing](docs/releasing.md) | Version bumps, tagging, crates.io Trusted Publishing, dry-runs, and partial-release recovery |
| [Security policy](SECURITY.md) | Supported versions, private vulnerability reporting, and deployment hardening |

## Acknowledgements

`cogzilla` stands on the shoulders of the open-source cloud-native geospatial community:

- **[TiTiler](https://github.com/developmentseed/titiler)** and **[rio-tiler](https://github.com/cogeotiff/rio-tiler)** (Development Seed, Vincent Sarago, and contributors) for designing the dynamic COG/STAC/Zarr tile-server API, colormaps, and conventions that `cogzilla` implements and tests against.
- **[GDAL](https://gdal.org/)**, **[PROJ](https://proj.org/)**, **[Zarr](https://zarr.dev/)**, **[STAC](https://stacspec.org/)**, **[PMTiles](https://github.com/protomaps/PMTiles)**, and **[MapLibre](https://maplibre.org/)** for the open formats, projection definitions, and web mapping ecosystem that make cloud-native geospatial possible.

## License

[MIT](LICENSE) — see [NOTICE](NOTICE) for third-party library, colormap (`rio-tiler`), and EPSG/PROJ attributions.

This software is based in part on the work of the Independent JPEG Group.
