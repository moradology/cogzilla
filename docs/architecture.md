# How `cogzilla` works

## Why no GDAL?

GDAL reads hundreds of formats in thousands of projections, and it is very good at that. A cloud-native raster tile and analytics engine needs a focused subset: Cloud Optimized GeoTIFFs, Zarr v2/v3 (including Icechunk and Kerchunk virtual stores), PMTiles v3, STAC/GeoParquet catalogs, a handful of codecs, and the projections satellite imagery actually ships in. `cogzilla` implements that subset in pure Rust (plus optional `libdeflate`, `zstd`, and `libwebp` C codecs on native targets), which lets each stage be specialized: a TIFF parser that opens a local file in about a microsecond, closed-form projection math, and decode, resample, band math, and encode fused into a single SIMD or `wgpu` GPU pass.

The cost is scope. If your data is in an unsupported format or projection outside the supported list, use TiTiler.

## Pipeline stages

1. **Reading (`cogzilla-tiff`, `cogzilla-zarr`, `cogzilla-parquet`, `cogzilla-pmtiles`, `cogzilla-io`).** Local COGs open via `mmap` in ~1–2 µs; remote COGs open with a single speculative 128 KiB Range GET, and PMTiles v3 archives open in a single 16 KiB Range GET. Adjacent remote byte ranges within `COGZILLA_RANGE_GAP_KB` (default `32` KiB) are coalesced into one GET, with optional cross-request coalescing (`COGZILLA_RANGE_COALESCE_MS`). S3, GCS, and Azure Blob requests are signed natively and gated by a throttle-only AIMD upstream limiter (`COGZILLA_MAX_UPSTREAM_FETCHES`). Decoded and compressed blocks are served through the multi-tier cache hierarchy documented in [cache-tiers.md](cache-tiers.md).
2. **Decoding (`cogzilla-codec`, `cogzilla-zarr`).** DEFLATE, ZSTD, LZW, LERC (`LERC`, `LERC_DEFLATE`, `LERC_ZSTD`), JPEG, JPEG XL, and WebP compression with NEON/AVX2 TIFF predictors 1, 2, and 3; plus Zarr v2/v3 codecs (`blosc`, `lz4`, `zstd`, `gzip`, `zlib`, `shuffle`/`bitshuffle`, `transpose`, `pcodec`, scientific filters, and v3 `sharding_indexed`). All eight GDAL numeric types plus complex SAR types (`CInt16`, `CInt32`, `CFloat32`, `CFloat64`) are supported, with `uint8` and `uint16` stored in compact native slabs. Empty all-nodata blocks are flagged at decode, and WebMercator-aligned JPEG/WebP COGs and unstyled PMTiles tiles bypass decode/encode via zero-decode pass-through.
3. **Projecting (`cogzilla-proj`, `cogzilla-tms`).** Closed-form `f64` math covering 3,280+ projected EPSG codes and 270+ geographic codes generated from PROJ's database and checked against PROJ to a millimetre, plus GCP polynomial fitting and RPC00B sensor-model orthorectification (with optional live DEM sampling). Unsupported projections or datums are refused with `400` rather than drawn out of place (see [api.md](api.md#coordinate-systems)). `cogzilla-tms` provides all 13 OGC TileMatrixSets, `GeoBox`, and UTM grid math.
4. **Rendering & analytics (`cogzilla-tiler`, `cogzilla-kernel`, `cogzilla-gpu`, `cogzilla-zonal`).** Rendering happens in **`cogzilla-tiler`**, not in the HTTP server. `cogzilla-tiler` plans overviews, coordinates block/chunk fetches through `DatasetReader`, dispatches heavy workloads to `cogzilla-gpu` (`wgpu` Metal/Vulkan via `GpuCoalescer`) or CPU SIMD kernels in `cogzilla-kernel` (all 15 GDAL resampling methods, 35 algorithms, band-math bytecode VM, 211 `rio-tiler` colormaps, and PNG/JPEG/WebP/GeoTIFF/`.npy`/raw float encoders), and runs exact analytical scanline zonal statistics via `cogzilla-zonal`. Every frontend (`cogzilla-server`, `cogzilla-lambda`, `cogzilla-wasm`, `cogzilla-ml`, `cogzilla-py`) is a thin adapter over `cogzilla-tiler`.

## Workspace layering (20 crates + `cogmark`)

The workspace is organized into six layers with strictly downward dependencies:

```mermaid
flowchart TD
    L5["Layer 5: Frontends & Runtimes<br/>cogzilla-server · cogzilla-lambda · cogzilla-wasm · cogzilla-ml · cogzilla-py"]
    L4["Layer 4: Core Tiler Engine<br/>cogzilla-tiler (DatasetReader, planning, GPU/CPU dispatch, rendering, analytics)"]
    L3["Layer 3: Storage & Spatial Catalogs<br/>cogzilla-io · cogzilla-catalog · cogzilla-pgstac"]
    L2["Layer 2: Compute, Zarr & Zonal<br/>cogzilla-kernel · cogzilla-gpu · cogzilla-zarr · cogzilla-zonal"]
    L1["Layer 1: Formats, Codecs & Projections (IO-free)<br/>cogzilla-tiff · cogzilla-codec · cogzilla-proj · cogzilla-tms · cogzilla-parquet · cogzilla-pmtiles"]
    L0["Layer 0: Foundation Vocabulary<br/>cogzilla-raster"]

    L5 --> L4
    L5 --> L3
    L4 --> L3
    L4 --> L2
    L3 --> L1
    L2 --> L1
    L1 --> L0
```

### Layer 0 — Foundation vocabulary
- **`crates/cogzilla-raster`**: Zero-dependency format-agnostic raster vocabulary (`SampleType`, `Affine2D`, `DemAlgorithm`) shared across every crate in the workspace.

### Layer 1 — IO-free formats, codecs & projections
- **`crates/cogzilla-tiff`**: Zero-unsafe Classic/BigTIFF and GeoKey parser with compact IFD index, GCP polynomial fitting, RPC00B tag/sidecar parsing, and GDAL metadata support (tiled or stripped).
- **`crates/cogzilla-codec`**: Raster block decompression and encoding codecs (DEFLATE, LZW, Zstd, JPEG, WebP, JPEG XL, LERC, PNG, NEON/AVX2 predictors 1/2/3, and per-block nodata statistics). Supports pure-Rust builds (`--no-default-features`) for `wasm32`.
- **`crates/cogzilla-proj`**: Zero-unsafe CRS, generated EPSG table, ellipsoid/geodesic math, Helmert datum shifts, Web Mercator/UTM/Albers/LCC/LAEA/Polar/Oblique/Geostationary/Sinusoidal projections, and RPC projection engine.
- **`crates/cogzilla-tms`**: Zero-unsafe OGC Tile Matrix Set (all 13 `morecantile` TMS definitions), `GeoBox`, and UTM grid math.
- **`crates/cogzilla-parquet`**: Minimal pure-Rust ranged Apache Parquet reader for Kerchunk Parquet virtual Zarr stores and STAC-GeoParquet catalogs.
- **`crates/cogzilla-pmtiles`**: Pure-Rust, IO-free PMTiles v3 header/directory parser, Hilbert curve mapper, and writer.

### Layer 2 — Compute, Zarr & zonal engines
- **`crates/cogzilla-kernel`**: Fused SIMD (NEON / AVX2) raster resampling (all 15 GDAL methods including widened downsampling kernels), rescaling, band-math bytecode VM, all 211 `rio-tiler` colormaps, terrain algorithms, and PNG/JPEG/WebP/GeoTIFF/`.npy`/raw float encoders.
- **`crates/cogzilla-gpu`**: Optional `wgpu` (Metal/Vulkan) GPU compute backend — continuous micro-batching (`GpuCoalescer`), VRAM slab caches, fused terrain/expression/colormap/mosaic pipelines, GPU JPEG DCT, and single-submit band/weighted-zonal statistics reducers.
- **`crates/cogzilla-zarr`**: Pure-Rust Zarr v2 and v3 array metadata, chunk addressing, codec pipelines (Blosc, Zstd, LZ4, gzip, scientific filters, `pcodec`, v3 sharding), regular/rectilinear/curvilinear georeferencing, CF time decoding, and Icechunk/Kerchunk virtual stores (see [zarr-integration.md](zarr-integration.md)).
- **`crates/cogzilla-zonal`**: Exact analytical scanline coverage-weighted and WGS84 ellipsoidal area-weighted zonal statistics, band statistics, histograms, and `GeoBox` vector rasterization.

### Layer 3 — Storage & spatial catalogs
- **`crates/cogzilla-io`**: Async range-read storage backends (`mmap` local files, HTTP/HTTPS, S3 SigV4, GCS OAuth2/HMAC, Azure SharedKey/SAS/Managed Identity), range coalescing, throttle-only AIMD upstream limiter, SSRF allowlist (`COGZILLA_ALLOWED_URL_PREFIXES`), and the RAM/disk block caches (`SingleflightBlockCache`, `RawBlockCache`, `DiskBlockCache`). Also provides `FetchByteStore` on `wasm32`.
- **`crates/cogzilla-catalog`**: STAC, MosaicJSON, and serverless STAC-GeoParquet spatial catalog indexing, RowGroup pruning, and pure-Rust OGC CQL2 text/JSON filtering.
- **`crates/cogzilla-pgstac`**: Lightweight async PostgreSQL client (`deadpool-postgres` + `tokio-postgres-rustls`) for querying pgSTAC catalogs, lean item lookup, CQL2 filter conversion, and TTL caches backing `/searches` and `/collections`.

### Layer 4 — Core tiling & dataset engine
- **`crates/cogzilla-tiler`**: The central library where dataset reading, overview planning, tile/bbox/preview/feature rendering, multi-COG & mosaic compositing, RPC orthorectification, vector contour/isoband/polygonize extraction, 35-algorithm registry, auto-rescale sketching, Zarr/PMTiles orchestration, GPU/CPU dispatch, and zonal statistics actually live. Compiles both natively (with optional `gpu` feature) and to `wasm32` (`default-features = false`).

### Layer 5 — Frontends & runtimes
- **`crates/cogzilla-server`**: High-performance `hyper` HTTP/1.1 & HTTP/2 tile server and CLI (`--bind`, `--cache-mb`, `--print-config`, etc.), AIMD HTTP admission control, `TileCache`, OpenAPI schema, and landing page. Default features: `["gpu", "pgstac"]`.
- **`crates/cogzilla-lambda`**: Native CPU-only AWS Lambda (`provided.al2023`, API Gateway & ALB) serverless runtime adapter wrapping `cogzilla-server` with `default-features = false`.
- **`crates/cogzilla-wasm`**: Serverless browser/WebAssembly (`cdylib` + `rlib`) COG and Zarr tile renderer powered directly by `cogzilla-tiler` and `cogzilla-io`'s `FetchByteStore` (with `wasm32` `+simd128`).
- **`crates/cogzilla-ml`**: Standalone zero-unsafe GeoAI CLI (`inspect`, `sample`, `chip`, `pipe`, `stats`, `stitch`) for Morton-ordered raster patch sampling, multi-modality chip extraction, and ML tensor export over COG, Zarr, STAC, and STAC-GeoParquet datasets.
- **`crates/cogzilla-py`**: GIL-free Python bindings (PyO3 ABI3 `py39+`) exposing `cogzilla-tiler` readers, `GeoBox`, zonal statistics, and zero-copy NumPy, DLPack (`__dlpack__`), and Arrow C Stream (`__arrow_c_stream__`) buffers.

### Benchmarks
- **`benches/cogmark`**: End-to-end tile rendering and HTTP serving benchmark harness (`BM-01`–`BM-11`) and GDAL parity checks.

## `DatasetReader` abstraction

All dataset access in `cogzilla-tiler` unifies behind the zero-vtable RPITIT [`DatasetReader`](../crates/cogzilla-tiler/src/reader.rs) trait (`pub trait DatasetReader: MaybeSend + MaybeSync`), which compiles cleanly for both multi-threaded native Tokio (`Send + Sync`) and single-threaded `wasm32` (`!Send`):

- **`CogReader<S>`** (`cogzilla-tiler/src/cog_reader.rs`): Single Cloud Optimized GeoTIFF with zero-copy contiguous `(C, H, W)` reads.
- **`MultiCogReader<S>`** (`cogzilla-tiler/src/multi_cog.rs`): Multi-file band stacks (e.g. Landsat RGB or SAR VV+VH) across aligned or mixed grids.
- **`ZarrReader<S>`** (`cogzilla-tiler/src/zarr/reader.rs`): Zarr v2/v3, sharded, Icechunk, and Kerchunk virtual stores over any `ZarrByteStore`.
- **`StacReader<S, Z>`** and **`StacMultiEpochReader<S>`** (`cogzilla-tiler/src/stac/reader.rs`): Format-polymorphic single-item (COG + Zarr) and multi-epoch (`t1`..`t4`) STAC readers.
- **`MosaicReader<S, C>`** and **`MosaicDiffReader<S, C>`** (`cogzilla-tiler/src/mosaic/reader.rs`): Spatial mosaic compositing and 2–4 temporal window differencing over any `SceneCatalog` (MosaicJSON, STAC FeatureCollection, STAC-GeoParquet).
- **`Arc<R>`** blanket impl and `cogzilla-py`'s **`AnyReader`** enum wrapper for dynamic Python reader dispatch.

## Related documentation

- [Cache architecture & freshness](cache-tiers.md)
- [Zarr v2/v3, Icechunk & Kerchunk integration](zarr-integration.md)
- [Running and configuring](configuration.md)
- [API reference](api.md)
