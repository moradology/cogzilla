<p align="center">
  <img src="assets/cogzilla.gif" alt="cogzilla" width="100%" />
</p>

# `cogzilla`

[![CI](https://github.com/moradology/cogzilla/actions/workflows/ci.yml/badge.svg)](https://github.com/moradology/cogzilla/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/moradology/cogzilla)](https://github.com/moradology/cogzilla/releases/latest)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**A COG, STAC, MosaicJSON & Zarr tile server that speaks TiTiler's API, without GDAL.** Written in Rust. Point your map client at a new base URL and keep everything else.

## Benchmarks at a glance

Every number below comes from one commit (`c1152078`) on one machine (AMD Threadripper 3960X, 24 cores / 48 threads, plus an RTX 3090 Ti), measured against TiTiler 2.5.0. Each cell is the median of 5 interleaved runs with the middle-half spread (p25–p75) in brackets. Cold cloud rows use a fresh process with empty caches; warm local CPU, GPU and AIMD rows use a pre-warmed block cache and `--tile-cache-mb 0`. Method, raw data and the places we are close or slower are in [docs/benchmarks.md](docs/benchmarks.md).

| What we measured | `cogzilla` | TiTiler 2.5 | Result |
| :--- | ---: | ---: | :--- |
| **Cold real S3 COGs**: first 4×4 view and pan, Sentinel-2 TCI / USGS 3DEP (3 ms request merging, opt-in via `COGZILLA_RANGE_COALESCE_MS=3`) | view **1,229** [1,131–1,301] / **1,186** [1,163–1,230] ms; pan **262** / **651** ms | view 1,962 / 2,651 ms; pan 736 / 1,605 ms | **1.6–2.2× faster views, 2.5–2.8× faster pans** |
| **Cold real cloud Zarr v2**: Google ARCO-ERA5 on GCS, first 4×4 view and pan (0 ms merging, the default) | view **658** [655–663] ms; pan **41** [38–41] ms | view 1,963 ms; pan 795 ms | **3.0× faster view, about 20× faster pan** |
| **Warm 256² RGB Bilinear PNG**, 48 cores | **12,283** req/s, **2.2** CPU-s per 1k tiles | 556 req/s, 49.6 CPU-s per 1k | **22× the throughput, 23× less CPU per tile** |
| **Warm 512² RGB Lanczos3 JPEG**, 48 cores | **4,312** req/s, **6.5** CPU-s per 1k tiles | 325 req/s, 91.8 CPU-s per 1k | **13× the throughput, 14× less CPU per tile** |
| **Memory under load** | 201–262 MiB (48 cores); 62–141 MiB (real cloud cold, datasets with a TiTiler baseline; 158–159 MiB on NOAA GFS) | 9.1 GiB (48 cores); 2.0–2.3 GiB (real cloud cold, datasets with a TiTiler baseline) | **about 36–46× (summed worker RSS) less** at 48 cores |
| **Overload**: 256 clients on 4 cores, p99 latency of served requests, protection on vs off | **104** ms with protection on | 361 ms with protection off (`cogzilla`, not TiTiler) | **3.5× lower tail**; trade-off: AIMD sheds 98.5% of excess attempts and holds goodput at 640 req/s (unprotected p99 361 ms) |
| **GPU band math** (512² expression PNG, RTX 3090 Ti vs 48-thread CPU) | **7,412** req/s with GPU | 4,807 req/s CPU only (`cogzilla`, not TiTiler) | **1.5× throughput** |

The last two rows compare `cogzilla` with itself (feature on vs off), not with TiTiler.

### Why I/O stays lean

The slowest part of a tile server on cloud data is waiting for the network. `cogzilla` asks for fewer, larger pieces of a file, shares in-flight downloads between requests so the same bytes are never fetched twice, and can optionally merge nearby requests that arrive within a few milliseconds (`COGZILLA_RANGE_COALESCE_MS`). On real public data, first views are 1.4–3.0× faster and later pans 2.5–20× faster. The Copernicus DEM bucket is the exception: the network dominates and both servers are about equal ([details](docs/benchmarks.md#4-honest-caveats-where-we-are-close-or-slower)).

<p align="center">
  <img src="assets/bench-io-cold-remote.png" alt="Cold first view and pan on real public S3 COGs, Google ARCO-ERA5 Zarr v2 and NOAA GFS Zarr v3: cogzilla with 0 ms and 3 ms request merging against TiTiler 2.5" width="100%" />
</p>

### Why CPU stays fast

Every tile is decoded, resampled and encoded in native Rust code with no Python or GDAL in the request path, and results for neighbouring tiles share work. A tile costs about 2–7 CPU-seconds per 1,000 tiles instead of 33–92, and adding cores keeps adding throughput: from 1 to 48 hardware threads `cogzilla` goes from 587 to 12,283 PNG tiles per second.

<p align="center">
  <img src="assets/bench-concurrency-overload.png" alt="Throughput, median latency, CPU cost per 1,000 tiles and memory for cogzilla and TiTiler 2.5 as cores scale from 1 to 48" width="100%" />
</p>

### Why memory and tail latency stay flat

`cogzilla` is one process whose memory use is set by its caches, while TiTiler runs one worker per core and each worker holds its own copy of everything. When more requests arrive than the server can finish, an adaptive limit (AIMD) turns the excess away early with `429` instead of queueing it, so requests that are accepted stay fast. Two settings bound memory: `--cache-mb` limits the block cache and `COGZILLA_MAX_WORKING_MEM_MB` limits transient working-memory reservations (neither is a cap on total OS RSS).

<p align="center">
  <img src="assets/bench-aimd-knobs.png" alt="Open-loop overload protection on vs off from 300 to 1,800 req/s, throughput and memory against the cache-size setting, and the working-memory cap" width="100%" />
</p>

<details>
<summary><strong>GPU (Vulkan / Metal)</strong>: where it helps and where the CPU already matches it</summary>

The GPU is used automatically when a hardware adapter is found, and the server falls back to the CPU otherwise. On this host it speeds up band-math tiles by 1.5× and matches the 48-thread CPU on 512² JPEG tiles and 2048² `/bbox` crops; it also adds ~450–550 MiB of additional process RSS. Full results in [docs/gpu-benchmarks.md](docs/gpu-benchmarks.md).

<p align="center">
  <img src="assets/bench-gpu-vs-cpu.png" alt="RTX 3090 Ti Vulkan against 48-thread Threadripper CPU on 512 by 512 JPEG and band-math tiles" width="100%" />
</p>
</details>

<p align="center">
  <img src="assets/terrain-gallery.jpg" alt="Mt. Rainier rendered six ways by cogzilla: colormapped elevation, hillshade, slope, aspect, Terrarium RGB and Mapbox Terrain-RGB" width="100%" />
</p>

Mt. Rainier from the public Copernicus 30 m DEM on S3, six ways from one file: colormapped elevation, hillshade, slope, aspect, and the Terrarium and Mapbox Terrain-RGB encodings that drive 3D terrain in MapLibre. Nothing is pre-rendered: every tile is resampled, shaded, colormapped and encoded when it is requested.

## Try the demo

One command, no data to download and no account:

```bash
docker run --rm -p 8080:8080 ghcr.io/moradology/cogzilla:0.14.0
```

Then open <http://localhost:8080>.

<p align="center">
  <img src="assets/demo-page.jpg" alt="The cogzilla demo page: Mt. Rainier in 3D with a sidebar of demos and a tile-time readout" width="100%" />
</p>

The server's own front page is the demo. It has one-click maps of public data (Mt. Rainier as hillshade, slope, aspect, 3D terrain, and a custom JSON colormap; Sentinel-2 true colour, NDVI, 3-file algebraic EVI, and live `/stac` false-color IR + `color_formula` & NDWI expression demos), click-to-inspect `/cog/point` & `/stac/point` sampling, a box for your own COG URL, and a readout of how long each tile took. The first view of an area waits on S3; after that, tiles like the ones above render in a few milliseconds from cached blocks.

## Use it

Request tiles from any COG over HTTP, S3, GCS or Azure Blob:

```text
GET http://localhost:8080/cog/tiles/WebMercatorQuad/{z}/{x}/{y}.png?url=s3://your-bucket/your.tif
```

Prebuilt binaries for Linux and macOS (x86_64 and arm64) and ready-to-deploy **AWS Lambda** zips (see the [AWS Lambda deploy guide](deploy/lambda/README.md)) are on the [releases page](https://github.com/moradology/cogzilla/releases/latest).

### Install with Cargo

Both CLI packages are published to crates.io (requires **Rust 1.88+** and a C compiler):

```bash
# HTTP tile server (installs binary `cogzilla-server`; default features: gpu, pgstac)
cargo install --locked cogzilla-server

# Slim server build without GPU or pgSTAC
cargo install --locked --no-default-features cogzilla-server

# Standalone GeoAI ML CLI (installs binary `cogzilla-ml`; default features: c-codecs, mozjpeg)
cargo install --locked cogzilla-ml

# Pure-Rust codec build of `cogzilla-ml` (drops C codecs/MozJPEG; still needs a C compiler for `ring` TLS)
cargo install --locked --no-default-features cogzilla-ml
```

Quick smoke checks after installation:

```bash
cogzilla-server --version
cogzilla-server --help
cogzilla-server --print-config

cogzilla-ml --version
cogzilla-ml --help
cogzilla-ml inspect /path/to/local-or-remote.tif --json
```

**Native build prerequisites:** Default builds of `cogzilla-server` and `cogzilla-ml` compile `ring` TLS and the C-accelerated codecs (`c-codecs` / `mozjpeg`, plus `mimalloc` for `cogzilla-server`), which require a C compiler (Linux, macOS, or Windows). Installing `nasm` on x86/x86_64 enables MozJPEG SIMD assembly and falls back to scalar C when absent. Library crates such as `cogzilla-codec`, `cogzilla-kernel`, `cogzilla-tiff`, `cogzilla-zarr`, and `cogzilla-tiler` also support pure-Rust builds with `--no-default-features` (no C compiler or `nasm` required). See [`crates/cogzilla-server/README.md`](crates/cogzilla-server/README.md) and [`crates/cogzilla-ml/README.md`](crates/cogzilla-ml/README.md) for full feature matrices.

**Building from a source checkout:** Run `cargo build --release -p cogzilla-server` (or `-p cogzilla-lambda`, `-p cogzilla-ml`). Note that [`.cargo/config.toml`](.cargo/config.toml) sets `-C target-cpu=native` for local workspace builds, so binaries built from a checkout are tuned to the build host and are **not portable** to older CPUs; for portable binaries, override `RUSTFLAGS=""` (or set an explicit `-C target-cpu=...`) or build via the `Dockerfile`.

## Embed as a library

The HTTP layer is a normal Rust crate, so you can mount the same routes inside your own `axum` or `tower` app instead of running a separate server:

```toml
[dependencies]
cogzilla-api = "0.14"
```

See [`crates/cogzilla-api`](crates/cogzilla-api/README.md) for the `Api` and `TileEngine` entry points and slim feature sets (no GPU, no pgSTAC).

## What it does

- **TiTiler's routes**: `/cog` (including `/cog/wms` & `/cog/viewer`), `/stac`, `/mosaicjson`, `/mosaic` (STAC-GeoParquet), `/zarr` (Zarr v2 & v3, sharding, Icechunk, Kerchunk JSON/Parquet, Blosc/zstd/gzip/zlib/lz4/pcodec, CF `grid_mapping` & time `sel`, GeoZarr/OME-Zarr multiscales), `/pmtiles`, `/algorithms` (35 algorithms), `/colorMaps`, `/tileMatrixSets`, and optional [pgSTAC](docs/api.md#pgstac) (`/searches`, `/collections`), with tiles, TileJSON, WMTS, WMS, previews, crops, point/profile queries, OGC Maps, and statistics.
- **Any COG**: all eight numeric types plus complex SAR types, DEFLATE, ZSTD, LZW, LERC (`LERC`, `LERC_DEFLATE`, `LERC_ZSTD`), JPEG, JPEG XL, and WebP compression, and sources in 3,280+ EPSG coordinate systems (UTM, state plane, national Lambert and Albers grids, polar grids, LAEA Europe, World Mercator `3395`, EASE-Grid 2.0 Global `6933`, Equal Earth `8857`, and MODIS sinusoidal).
- **Rendering per request**: rescaling, all 211 `rio-tiler` colormaps, all 15 GDAL resampling methods, band math (`expression=` or presets such as `ndvi`), multi-file composites and mosaics, plus automatic `wgpu` GPU acceleration (Metal/Vulkan) with silent CPU fallback.
- **Terrain**: hillshade, multidirectional hillshade, shaded relief, slope, aspect, curvature, TRI/roughness/TPI, sky-view factor, openness, cast shadows, and vector contours/isobands/polygonize, plus Terrarium and Terrain-RGB tiles for 3D maps.
- **Cloud storage**: S3, GCS, Azure Blob and plain HTTP, configured with the same environment variables as GDAL.
- **Operations & runtimes**: a 23-crate Rust workspace that builds a server, an AWS Lambda function, a browser (WASM) renderer, a GeoAI command-line tool and Python bindings. None of them need GDAL or Python at runtime. It also has RAM and disk caches, automatic overload protection, `ETag` and `Cache-Control` headers, and Prometheus metrics.

## Coming from TiTiler

Change the base URL. The `/cog`, `/stac`, `/mosaicjson`, `/zarr`, `/algorithms`, `/colorMaps` and `/tileMatrixSets` routes pass 1,462 live comparison checks against TiTiler 2.4.1, `titiler.xarray` and `titiler.mosaic` (plus 297 self-checks, run nightly). Outputs are the same picture, not necessarily the same bytes.

`cogzilla` is not a general replacement. Its [pgSTAC support](docs/api.md#pgstac) covers titiler-pgstac's search, collection and item routes with [some options still missing](docs/api.md#not-there-yet), it has no custom Python algorithms or readers, and it only reads GeoTIFFs in the [coordinate systems it can place exactly](docs/api.md#coordinate-systems). For anything else, use TiTiler. A TiTiler option that `cogzilla` does not implement returns a `400` or `422` rather than being ignored; intentional differences are documented in [docs/titiler-divergences.md](docs/titiler-divergences.md) and [docs/api.md](docs/api.md#notes-on-titiler-compatibility).

**Running it on the public internet?** Set `COGZILLA_ALLOWED_URL_PREFIXES`. By default the server opens any `url=` it is given, including local paths.

## Documentation

| | |
| :--- | :--- |
| [API](docs/api.md) | Every route and parameter, pgSTAC support, example requests, and live demo links |
| [Intentional divergences from TiTiler](docs/titiler-divergences.md) | Where `cogzilla` deliberately improves on or diverges from TiTiler 2.4.1 / GDAL |
| [Running and configuring](docs/configuration.md) | Flags, cache sizing, GPU/AIMD tuning, cloud credentials, pgSTAC, and operational endpoints |
| [HA Docker Compose + NGINX](examples/ha-nginx/README.md) | Two-node cluster with consistent-hash routing on `?url=` and automatic failover |
| [AWS Lambda](deploy/lambda/README.md) | One-command deploy script, SAM template, and Terraform snippet |
| [Benchmarks](docs/benchmarks.md) | Method, raw results and honest caveats for every number above |
| [GPU benchmarks](docs/gpu-benchmarks.md) | RTX 3090 Ti Vulkan against the 48-thread CPU, and how GPU batching works |
| [How it works](docs/architecture.md) | Why there is no GDAL, the 23-crate workspace graph, `DatasetReader`, CI boundary checks, and pipeline stages |
| [Glossary & naming conventions](docs/glossary.md) | Canonical vocabulary (block/tile/strip, slab, window, store, source, bounds, CRS/GeoBox) and public type suffix rules |
| [Cache architecture](docs/cache-tiers.md) | Tier 0–2 block/tile caches, Zarr/PMTiles/catalog/GPU caches, freshness, and invalidation |
| [Zarr integration](docs/zarr-integration.md) | Zarr v2/v3, sharding, Icechunk, Kerchunk JSON/Parquet, curvilinear grids, and safety caps |
| [Releasing](docs/releasing.md) | Version bumps, tagging, crates.io Trusted Publishing, dry-runs, and partial-release recovery |
| [Security policy](SECURITY.md) | Supported versions, private vulnerability reporting, and deployment hardening |

## License

[MIT](LICENSE) — see [NOTICE](NOTICE) for third-party library, colormap (`rio-tiler`), and EPSG/PROJ attributions.

This software is based in part on the work of the Independent JPEG Group.
