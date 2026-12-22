<p align="center">
  <img src="assets/cogzilla.gif" alt="cogzilla" width="680" />
</p>

<h1 align="center">cogzilla</h1>

<p align="center">
  <strong>A fast map tile server for COG, STAC, MosaicJSON and Zarr that speaks TiTiler's API, without GDAL.</strong><br />
  Written in Rust. Runs as a server, on AWS Lambda, or entirely in the browser.
</p>

<p align="center">
  <a href="https://github.com/moradology/cogzilla/actions/workflows/ci.yml"><img src="https://github.com/moradology/cogzilla/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="https://github.com/moradology/cogzilla/releases/latest"><img src="https://img.shields.io/github/v/release/moradology/cogzilla" alt="Release" /></a>
  <a href="https://crates.io/crates/cogzilla-server"><img src="https://img.shields.io/crates/v/cogzilla-server" alt="crates.io" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License: MIT" /></a>
</p>

<p align="center">
  <a href="https://moradology.github.io/cogzilla/"><strong>Live demo</strong></a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#coming-from-titiler">Coming from TiTiler</a> ·
  <a href="docs/api.md">API</a> ·
  <a href="#documentation">Docs</a>
</p>

<p align="center">
  <img src="assets/terrain-gallery.jpg" alt="Mt. Rainier rendered six ways by cogzilla: colormapped elevation, hillshade, slope, aspect, Terrarium RGB and Mapbox Terrain-RGB" width="100%" />
</p>

<p align="center"><em>Mt. Rainier six ways, rendered on request from the public Copernicus 30 m DEM on S3.</em></p>

- **Drop-in for TiTiler.** Keep your map client and change the base URL.
- **Fast.** Up to 20× TiTiler's throughput on warm tiles, and 1.2–24× faster first views on cold cloud data.
- **Small.** One process and 15–49× less memory than TiTiler in the same tests.
- **Self-contained.** Formats, projections and rendering are built in, so there's no GDAL, PROJ or Python to install.

## Quick start

Start the server with Docker:

```bash
docker run --rm -p 8080:8080 ghcr.io/moradology/cogzilla:0.18.0
```

Open <http://localhost:8080> for a demo page with Sentinel-2 imagery, 3D terrain and a box for your own COG. To use it from a map client, request tiles from any COG on HTTP, S3, GCS or Azure Blob:

```text
http://localhost:8080/cog/tiles/WebMercatorQuad/{z}/{x}/{y}.png?url=s3://your-bucket/your.tif
```

> [!WARNING]
> By default the server opens any `url=` it's given, including local paths. Set [`COGZILLA_ALLOWED_URL_PREFIXES`](docs/configuration.md) before exposing it to the internet.

<p align="center">
  <img src="assets/demo-page.jpg" alt="The cogzilla demo page: Mt. Rainier in 3D with a sidebar of demos and a tile-time readout" width="800" />
</p>

Nothing to install? The [live demo](https://moradology.github.io/cogzilla/) runs the same renderer as WebAssembly and reads COGs, Zarr and STAC mosaics straight from cloud buckets.

### Other ways to install

| | |
| :--- | :--- |
| **Cargo** | `cargo install --locked cogzilla-server` (see the [server README](crates/cogzilla-server/README.md) for feature flags) |
| **Binaries** | Linux and macOS builds on the [releases page](https://github.com/moradology/cogzilla/releases/latest) |
| **AWS Lambda** | Prebuilt zips, with a [deploy script, SAM template and Terraform module](deploy/lambda/README.md) |
| **ML chips** | `cargo install --locked cogzilla-ml` for the [chip extraction CLI](crates/cogzilla-ml/README.md) |
| **From source** | `cargo build --release --locked -p cogzilla-server` |

Source builds target your own CPU. Set `RUSTFLAGS=""` to build a binary you can run on other machines.

## What it does

| | |
| :--- | :--- |
| **Sources** | COG, STAC, MosaicJSON, STAC-GeoParquet, PMTiles, Zarr v2/v3 (sharding, Icechunk, Kerchunk, GeoZarr, OME-Zarr) and optional [pgSTAC](docs/api.md#pgstac) |
| **Endpoints** | Tiles, WMS, previews, crops, points and profiles, statistics, and a built-in viewer |
| **Rendering** | Rescaling, band math, all 211 `rio-tiler` colormaps and all 15 GDAL resampling methods |
| **Terrain** | Hillshade, slope, aspect, contours, Terrarium and Terrain-RGB |
| **Formats** | All 8 numeric types plus complex SAR, with DEFLATE, ZSTD, LZW, LERC, JPEG, JPEG XL and WebP |
| **Projections** | 3,280+ projected EPSG codes in pure Rust |
| **Storage** | S3, GCS, Azure Blob and HTTP, configured with the usual GDAL environment variables |
| **Operations** | RAM and disk caches, overload protection, `ETag`s, Prometheus metrics, and GPU rendering on Vulkan or Metal with CPU fallback |

## Coming from TiTiler

Point your client at the new base URL. A nightly run makes 1,269 comparisons against live TiTiler 2.4.1, `titiler.xarray` and `titiler.mosaic`. Where the two differ on purpose, [the divergences page](docs/titiler-divergences.md) says how and why. Options that aren't supported return `400` or `422`, so nothing is silently ignored.

Stick with TiTiler if you need custom Python readers or algorithms, a format GDAL reads and `cogzilla` doesn't, or one of the [pgSTAC options that aren't there yet](docs/api.md#not-there-yet).

## Benchmarks

Measured against TiTiler 2.5.0 on a 24-core (48-thread) Threadripper 3960X. The [v0.17 report](docs/benchmarks-v0.17.md) has the method, the raw results and the cases where `cogzilla` is only close.

| Workload | `cogzilla` | TiTiler 2.5 | Difference |
| :--- | ---: | ---: | :--- |
| Warm 256² PNG tiles, 48 threads | **10,636 req/s** | 537 req/s | **20× throughput** |
| Warm 512² JPEG tiles, 48 threads | **3,691 req/s** | 255 req/s | **14.5× throughput** |
| Cold Sentinel-2 view on S3 (COG) | **0.88 s** | 1.75 s | **2.0× faster** |
| Cold ERA5 view on GCS (Zarr v2) | **0.48 s** | 1.73 s | **3.6× faster** |
| Cold AlphaEarth view on S3 (Zarr v3) | **1.6 s** | 38.9 s | **24× faster** |
| Peak memory, cold cloud reads | **48–259 MiB** | 2.0–10.3 GiB | **15–49× less** |
| Memory at 48 threads, warm tiles | **269–273 MiB** | 9.1–9.2 GiB | **34× less** |

A view is a 4×4 block of tiles.

### Cloud reads

`cogzilla` merges nearby range reads and shares in-flight fetches between tiles. On the six datasets both servers could read, first views were 1.2–24× faster. Panning was 2.6–22× faster on five of them and about even on the sixth, Copernicus DEM. The server waits up to 3 ms to batch reads from different requests, and `COGZILLA_RANGE_COALESCE_MS=0` turns that off.

<p align="center">
  <img src="assets/bench-io-cold-remote.png" alt="Cold first view and pan on real public S3 COGs, Google ARCO-ERA5 Zarr v2 and AlphaEarth S3 Zarr v3 against TiTiler 2.5" width="100%" />
</p>

### Rendering

Each request is decoded, reprojected, resampled and encoded in native code. A thousand tiles cost 2–8 CPU-seconds, against 35–112 for TiTiler, and PNG throughput grows from 504 tiles/s on one thread to 10,636 on 48.

<p align="center">
  <img src="assets/bench-concurrency-overload.png" alt="Throughput, median latency, CPU cost per 1,000 tiles and memory for cogzilla and TiTiler 2.5 as cores scale from 1 to 48" width="100%" />
</p>

<details>
<summary><strong>Overload protection:</strong> p99 stays at 97 ms when traffic is 3× what the server can handle</summary>

When requests arrive faster than they can be served, `cogzilla` turns the excess away with `429` before a queue builds up. At 1,800 req/s on 4 cores, successful requests had a p99 of **97 ms**, against **967 ms** with protection off, and `/healthz` stayed at **1.5 ms**. Use `--cache-mb` and `COGZILLA_MAX_WORKING_MEM_MB` to set how much memory goes to caches and to work in progress.

<p align="center">
  <img src="assets/bench-aimd-knobs.png" alt="Open-loop overload protection on vs off from 300 to 1,800 req/s, throughput and memory against the cache-size setting, and the working-memory cap" width="100%" />
</p>

</details>

<details>
<summary><strong>GPU rendering:</strong> 1.6× faster band math on an RTX 3090 Ti</summary>

`cogzilla-server` sends compute-heavy work to a GPU when it finds one. Against 48 CPU threads, an RTX 3090 Ti raised 512² band-math PNGs from 4,113 to **6,527 req/s**. JPEG tiles and 2048² exports ran at the same speed on both. See the [GPU benchmarks](docs/gpu-benchmarks.md) for details and memory trade-offs.

<p align="center">
  <img src="assets/bench-gpu-vs-cpu.png" alt="RTX 3090 Ti Vulkan against 48-thread Threadripper CPU on 512 by 512 JPEG, band-math tiles, and 2048 by 2048 bbox exports" width="100%" />
</p>

</details>

## Use it as a library

### Rust

[`cogzilla-api`](crates/cogzilla-api/README.md) mounts the same routes inside your own `axum` or `tower` app:

```toml
[dependencies]
cogzilla-api = { version = "0.18", features = ["tower"] }
```

### Python

The Python package isn't on PyPI yet. Install it from a checkout with a Rust toolchain:

```bash
pip install './crates/cogzilla-py[xarray]'
```

```python
import cogzilla

reader = cogzilla.open_cog(url)
data = reader.read().to_xarray()  # a preview, up to 1024 pixels on the long side
png = reader.render(bands=1, resampling="nearest", colormap="viridis")
```

Reader options are keyword-only, and band numbers start at 1. Pass `bands=[1, 2, 3]` for several bands, and `max_scenes` to cap catalog searches and mosaics.

### JavaScript

[`@cogzilla/wasm`](packages/cogzilla-wasm/README.md) renders tiles in the browser with no server. It isn't on npm yet, so build it from `packages/cogzilla-wasm`:

```js
import { createRenderer } from '@cogzilla/wasm';

const renderer = await createRenderer();
const cog = await renderer.openCog(url);
const png = await cog.renderTile({ z: 0, x: 0, y: 0 });
renderer.dispose();
```

## Standalone crates

The formats, codecs and math underneath `cogzilla` are separate Rust crates. None of them needs GDAL or PROJ, and you can use each one without the tile server.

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

**Using it**

| | |
| :--- | :--- |
| [API](docs/api.md) | Every route and parameter, with example requests and live demo links |
| [Configuration](docs/configuration.md) | Flags, caches, GPU and overload tuning, cloud credentials and pgSTAC |
| [Differences from TiTiler](docs/titiler-divergences.md) | Where `cogzilla` departs from TiTiler and GDAL on purpose |
| [Zarr](docs/zarr-integration.md) | Zarr v2/v3, sharding, Icechunk, Kerchunk, curvilinear grids and safety limits |

**Running it**

| | |
| :--- | :--- |
| [AWS Lambda](deploy/lambda/README.md) | Deploy script, SAM template and Terraform module |
| [High availability](examples/ha-nginx/README.md) | Two nodes behind NGINX with consistent hashing and automatic failover |
| [Security policy](SECURITY.md) | Supported versions, private reporting and deployment hardening |

**How it works**

| | |
| :--- | :--- |
| [Architecture](docs/architecture.md) | Why there's no GDAL, the pipeline, and how the 21 crates fit together |
| [Caches](docs/cache-tiers.md) | Every cache tier, plus freshness and invalidation |
| [Benchmarks](docs/benchmarks-v0.17.md) | Method, raw results and caveats, with separate [GPU results](docs/gpu-benchmarks.md) |
| [Glossary](docs/glossary.md) | Vocabulary and naming rules used in the code |
| [Releasing](docs/releasing.md) | Version bumps, tagging and publishing to crates.io |

## Acknowledgements

`cogzilla` builds on years of work by the open-source geospatial community:

- **[TiTiler](https://github.com/developmentseed/titiler)** and **[rio-tiler](https://github.com/cogeotiff/rio-tiler)** (Development Seed, Vincent Sarago, and contributors) for designing the dynamic COG/STAC/Zarr tile-server API, colormaps, and conventions that `cogzilla` implements and tests against.
- **[GDAL](https://gdal.org/)**, **[PROJ](https://proj.org/)**, **[Zarr](https://zarr.dev/)**, **[STAC](https://stacspec.org/)**, **[PMTiles](https://github.com/protomaps/PMTiles)**, and **[MapLibre](https://maplibre.org/)** for the open formats, projection definitions, and web mapping ecosystem that make cloud-native geospatial possible.

## License

[MIT](LICENSE). See [NOTICE](NOTICE) for third-party library, colormap (`rio-tiler`), and EPSG/PROJ attributions.

This software is based in part on the work of the Independent JPEG Group.
