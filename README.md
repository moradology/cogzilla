<p align="center">
  <img src="assets/cogzilla.gif" alt="cogzilla" width="100%" />
</p>

# `cogzilla`

[![CI](https://github.com/moradology/cogzilla/actions/workflows/ci.yml/badge.svg)](https://github.com/moradology/cogzilla/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/moradology/cogzilla)](https://github.com/moradology/cogzilla/releases/latest)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**A COG, STAC, MosaicJSON & Zarr tile server that speaks TiTiler's API, without GDAL.** Written in Rust. Point your map client at a new base URL and keep everything else.

| Against TiTiler 2.4 / `titiler.xarray` (CPU-only, encoded-tile cache off) | `cogzilla` | TiTiler (`10w`) | Gain & source |
| :--- | ---: | ---: | :--- |
| **Cold 4×4 COG viewport** (16 tiles, 25 ms S3 RTT, 4 fixtures) | **80–86 ms** (`7–35` reqs) | 261–318 ms (`42–108` reqs) | **3.1–3.7× faster, 3–6× fewer reqs** ([25 ms blobstore](docs/benchmarks.md#cold-remote-blobstore-25-ms-s3gcs-rtt-cog--zarr)) |
| **Cold 4×4 COG viewport** *(opt-in `COALESCE_MS=1`)* | **78–87 ms** (`2–17` reqs) | 261–318 ms (`42–108` reqs) | **3.0–3.9× faster, 6–32× fewer reqs** ([25 ms blobstore](docs/benchmarks.md#cold-remote-blobstore-25-ms-s3gcs-rtt-cog--zarr)) |
| **Interactive COG pan** (8 edge tiles, 25 ms RTT, 4 fixtures) | **8–78 ms** (`0–6` reqs) | 88–242 ms (`13–34` reqs) | **up to 30× faster, 2.5–9.3× less egress** ([25 ms blobstore](docs/benchmarks.md#cold-remote-blobstore-25-ms-s3gcs-rtt-cog--zarr)) |
| **Cold 4×4 Remote Zarr v2** viewport / pan (25 ms RTT, vs `titiler.xarray`) | **31 reqs / 80 ms pan** | 160 reqs / 193 ms pan | **5.2× fewer reqs, 2.4× faster pan** ([Zarr blobstore](docs/benchmarks.md#remote-zarr-v2--zarr-v3-sharded-25-ms-blobstore-rtt)) |
| CPU per 1,000 tiles, cold miss (real S3 COGs, Apple M5) | **13.2 CPU-s** | 56.0 CPU-s | **4.3× less** ([S3](docs/benchmarks.md#real-cogs-on-s3)) |
| CPU per 1,000 tiles, cached blocks (real S3 COGs, Apple M5) | **1.7 CPU-s** | 55.3 CPU-s | **32× less** ([S3](docs/benchmarks.md#real-cogs-on-s3)) |
| Warm `256²` Mercator PNG over HTTP (Apple M5 `10C` / Linux `4 vCPU`, `c=32`) | **13,195 / 3,363 req/s** | 180 / 85 req/s | **73.4× / 39.8×** ([COGMARK](docs/benchmarks.md#local-fixtures-warm-cache)) |
| Warm `256²` RGB Bilinear PNG over HTTP (3960X `48T` / M5 `10C`) | **7,622 / 8,427 req/s** | 952 / 419 req/s | **8–20×** ([core scaling](docs/benchmarks.md#live-http-core--worker-scaling-cogzilla-vs-titiler-24)) |
| Warm `512²` RGB Lanczos3 JPEG (`c=32`, 3960X `48T` / M5 `10C`) | **7,908 / 5,502 req/s** | 240 / 104 req/s | **33–53×** ([core scaling](docs/benchmarks.md#live-http-core--worker-scaling-cogzilla-vs-titiler-24)) |
| Reprojected UTM RGB / STAC band-math tile (M5, 1 core, warm) | **1.17 / 0.96 ms** | 50.30 / 44.64 ms | **43× / 46.5×** ([diff oracle](docs/benchmarks.md#live-titiler-24-differential-oracle-endpoint-latency--parity)) |
| GeoJSON polygon statistics / 3-asset STAC point (M5, 1 core, warm) | **1.49 / 0.24 ms** | 111.95 / 18.00 ms | **75× / 75.6×** ([diff oracle](docs/benchmarks.md#live-titiler-24-differential-oracle-endpoint-latency--parity)) |
| Memory at idle (M5, 1 process vs 10 TiTiler workers) | **4 MiB** | 1,112 MiB | **278× less** ([S3](docs/benchmarks.md#real-cogs-on-s3)) |

The wins are **not** just on already-cached data. On cold remote blobstore reads (`25 ms` S3/GCS RTT), `cogzilla` cuts viewport latency **3–4×**, origin HTTP requests **3–32×**, and cloud egress **2.5–9.3×** through single-process shared singleflight, `32 KiB` range-gap coalescing with L2 gap-block stashing, exponential IFD prefetch, 1-RTT Zarr v3 suffix reads (`Range: bytes=-N`), and opt-in cross-request range coalescing (`COGZILLA_RANGE_COALESCE_MS=1`). For CPU capacity planning behind a CDN on uncached misses, budget with the **4.3×** CPU row; the larger **20–73×** throughput multiples need the block cache to hold your working set. Full tables, commit SHAs, hardware specs, reproduction commands (`benches/cogmark`, `benches/titiler_diff_oracle.py`, `e2e_realistic_workload_bench`), and caveats are in [docs/benchmarks.md](docs/benchmarks.md) and [docs/gpu-benchmarks.md](docs/gpu-benchmarks.md).

<p align="center">
  <img src="assets/bench-concurrency-overload.png" alt="cogzilla vs TiTiler 2.4 throughput and latency scaling on 256x256 RGB Bilinear PNG and 512x512 RGB Lanczos3 JPEG across Apple M5 and Threadripper 3960X" width="100%" />
</p>

<details>
<summary><strong>GPU Acceleration (wgpu Metal &amp; Vulkan) &amp; Live HTTP AIMD Overload Protection</strong></summary>
<p align="center">
  <img src="assets/bench-workload-contention.png" alt="GPU acceleration across heavy single-request endpoints, sustained soak p50 latency, and live HTTP AIMD overload goodput and latency" width="100%" />
</p>
</details>

<details>
<summary><strong>Cloud Storage Caching — Real S3 COGs &amp; Verified GDAL Range-Request Behavior</strong></summary>
<p align="center">
  <img src="assets/bench-s3-cache-scaling.png" alt="Real S3 COGs measured cold miss vs warm cache CPU cost and controlled HTTP Range origin verification" width="100%" />
</p>
</details>

<p align="center">
  <img src="assets/terrain-gallery.jpg" alt="Mt. Rainier rendered six ways by cogzilla: colormapped elevation, hillshade, slope, aspect, Terrarium RGB and Mapbox Terrain-RGB" width="100%" />
</p>

Mt. Rainier from the public Copernicus 30 m DEM on S3, six ways from one file: colormapped elevation, hillshade, slope, aspect, and the Terrarium and Mapbox Terrain-RGB encodings that drive 3D terrain in MapLibre. Nothing is pre-rendered: every tile is resampled, shaded, colormapped and encoded when it is requested — measured at **3,372 hillshade tiles/s** (`9.3 ms` median, `19.5 ms` p99 at `c=32`, encoded-tile cache off) on an Apple M5 once source blocks are cached ([terrain benchmark](docs/benchmarks.md#terrain-rendering-throughput)).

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

Prebuilt binaries for Linux and macOS (x86_64 and arm64) and native **AWS Lambda** `bootstrap` zips (`provided.al2023`, arm64 & x86_64 — see the [AWS Lambda deploy guide](deploy/lambda/README.md)) are on the [releases page](https://github.com/moradology/cogzilla/releases/latest).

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

## What it does

- **TiTiler's routes**: `/cog` (including `/cog/wms` & `/cog/viewer`), `/stac`, `/mosaicjson`, `/mosaic` (STAC-GeoParquet), `/zarr` (Zarr v2 & v3, sharding, Icechunk, Kerchunk JSON/Parquet, Blosc/zstd/gzip/zlib/lz4/pcodec, CF `grid_mapping` & time `sel`, GeoZarr/OME-Zarr multiscales), `/pmtiles`, `/algorithms` (35 algorithms), `/colorMaps`, `/tileMatrixSets`, and optional [pgSTAC](docs/api.md#pgstac) (`/searches`, `/collections`), with tiles, TileJSON, WMTS, WMS, previews, crops, point/profile queries, OGC Maps, and statistics.
- **Any COG**: all eight numeric types plus complex SAR types, DEFLATE, ZSTD, LZW, LERC (`LERC`, `LERC_DEFLATE`, `LERC_ZSTD`), JPEG, JPEG XL, and WebP compression, and sources in 3,280+ EPSG coordinate systems (UTM, state plane, national Lambert and Albers grids, polar grids, LAEA Europe, World Mercator `3395`, EASE-Grid 2.0 Global `6933`, Equal Earth `8857`, and MODIS sinusoidal).
- **Rendering per request**: rescaling, all 211 `rio-tiler` colormaps, all 15 GDAL resampling methods, band math (`expression=` or presets such as `ndvi`), multi-file composites and mosaics, plus automatic `wgpu` GPU acceleration (Metal/Vulkan) with silent CPU fallback.
- **Terrain**: hillshade, multidirectional hillshade, shaded relief, slope, aspect, curvature, TRI/roughness/TPI, sky-view factor, openness, cast shadows, and vector contours/isobands/polygonize, plus Terrarium and Terrain-RGB tiles for 3D maps.
- **Cloud storage**: S3, GCS, Azure Blob and plain HTTP, configured with the same environment variables as GDAL.
- **Operations & runtimes**: a 22-crate modular Rust workspace (`cogzilla-tiler` core facade powering the embeddable `cogzilla-api` HTTP library, `cogzilla-server`, `cogzilla-lambda`, `cogzilla-wasm` browser/WASM renderer, `cogzilla-ml` GeoAI CLI, and `cogzilla-py` Python bindings with NumPy/DLPack/Arrow C Stream) with no GDAL or Python required at runtime, multi-tier RAM/disk caching, lock-free AIMD admission control, `ETag` and `Cache-Control` headers, and Prometheus metrics.

## Coming from TiTiler

Change the base URL. The `/cog`, `/stac`, `/mosaicjson`, `/zarr`, `/algorithms`, `/colorMaps`, and `/tileMatrixSets` routes pass **1,462** live reference-compared differential checks against pinned TiTiler 2.4.1 (`rio-tiler 9.4.14`), `titiler.xarray`, and `titiler.mosaic` (**193** in `benches/titiler_diff_oracle.py` + **1,269** in `benches/adversarial_diff_oracle.py`), plus **297** structural/self-checked cases (**1,759** total in nightly CI). Outputs are the same picture, not necessarily the same bytes.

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
| [Benchmarks](docs/benchmarks.md) | Where each number comes from and what it does not show |
| [GPU benchmarks](docs/gpu-benchmarks.md) | Metal/Vulkan GPU continuous batching and sustained map-server soak benchmarks |
| [How it works](docs/architecture.md) | Why there is no GDAL, the 22-crate workspace graph, `DatasetReader`, CI boundary checks, and pipeline stages |
| [Glossary & naming conventions](docs/glossary.md) | Canonical vocabulary (block/tile/strip, slab, window, store, source, bounds, CRS/GeoBox) and public type suffix rules |
| [Cache architecture](docs/cache-tiers.md) | Tier 0–2 block/tile caches, Zarr/PMTiles/catalog/GPU caches, freshness, and invalidation |
| [Zarr integration](docs/zarr-integration.md) | Zarr v2/v3, sharding, Icechunk, Kerchunk JSON/Parquet, curvilinear grids, and safety caps |
| [Releasing](docs/releasing.md) | Version bumps, tagging, crates.io Trusted Publishing, dry-runs, and partial-release recovery |
| [Security policy](SECURITY.md) | Supported versions, private vulnerability reporting, and deployment hardening |

## License

[MIT](LICENSE) — see [NOTICE](NOTICE) for third-party library, colormap (`rio-tiler`), and EPSG/PROJ attributions.

This software is based in part on the work of the Independent JPEG Group.
