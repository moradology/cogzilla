# How `cogzilla` works

## Why no GDAL?

GDAL reads hundreds of formats in thousands of projections, and it is very good at that. A cloud-native raster tile and analytics engine needs a focused subset: Cloud Optimized GeoTIFFs, Zarr v2/v3 (including Icechunk and Kerchunk virtual stores), PMTiles v3, STAC/GeoParquet catalogs, a handful of codecs, and the projections satellite imagery actually ships in. `cogzilla` implements that subset in pure Rust (plus optional `libdeflate`, `zstd`, and `libwebp` C codecs on native targets), which lets each stage be specialized: a TIFF parser that opens a local file in about a microsecond, closed-form projection math, and decode, resample, band math, and encode fused into a single SIMD or `wgpu` GPU pass.

The cost is scope. If your data is in an unsupported format or projection outside the supported list, use TiTiler.

## Pipeline stages

1. **Reading (`cogzilla-tiff`, `cogzilla-zarr`, `parqour` (external), `cogzilla-pmtiles`, `cogzilla-io`).** Local COGs open via `mmap` in ~1–2 µs; remote COGs open with a single speculative 128 KiB Range GET, and PMTiles v3 archives open in a single 16 KiB Range GET. Adjacent remote byte ranges within `COGZILLA_RANGE_GAP_KB` (default `32` KiB) are coalesced into one GET, with adaptive cross-request batching on the server (3 ms window, 10 ms maximum). Setting `COGZILLA_RANGE_COALESCE_MS=0` disables batching, the default for `CogStore::new()`. S3, GCS, and Azure Blob requests are signed natively and gated by a throttle-only AIMD upstream limiter (`COGZILLA_MAX_UPSTREAM_FETCHES`). Decoded and compressed blocks are served through the multi-tier cache hierarchy documented in [cache-tiers.md](cache-tiers.md).
2. **Decoding (`cogzilla-codec`, `cogzilla-zarr`).** DEFLATE, ZSTD, LZW, LERC (`LERC`, `LERC_DEFLATE`, `LERC_ZSTD`), JPEG, JPEG XL, and WebP compression with NEON/AVX2 TIFF predictors 1, 2, and 3; plus Zarr v2/v3 codecs (`blosc`, `lz4`, `zstd`, `gzip`, `zlib`, `shuffle`/`bitshuffle`, `transpose`, `pcodec`, scientific filters, and v3 `sharding_indexed`). All eight GDAL numeric types plus complex SAR types (`CInt16`, `CInt32`, `CFloat32`, `CFloat64`) are supported, with `uint8` and `uint16` stored in compact native slabs. Empty all-nodata blocks are flagged at decode, and WebMercator-aligned JPEG/WebP COGs and unstyled PMTiles tiles bypass decode/encode via zero-decode pass-through.
3. **Projecting (`cogzilla-proj`, `cogzilla-tms`).** Closed-form `f64` math covering 3,280+ projected EPSG codes and 270+ geographic codes generated from PROJ's database and checked against PROJ to a millimetre, plus GCP polynomial fitting and RPC00B sensor-model orthorectification (with optional live DEM sampling). Unsupported projections or datums are refused with `400` rather than drawn out of place (see [api.md](api.md#coordinate-systems)). `cogzilla-tms` provides all 13 OGC TileMatrixSets, `GeoBox`, and UTM grid math.
4. **Rendering & analytics (`cogzilla-tiler`, `cogzilla-kernel`, `cogzilla-tiff`, `cogzilla-gpu`, `cogzilla-zonal`).** Rendering happens in **`cogzilla-tiler`**, not in the HTTP layer. `cogzilla-tiler` plans overviews, coordinates block/chunk fetches through `DatasetReader`, dispatches heavy workloads to `cogzilla-gpu` (`wgpu` Metal/Vulkan via `GpuCoalescer`) or CPU SIMD kernels in `cogzilla-kernel` (all 15 GDAL resampling methods, 35 algorithms, band-math bytecode VM, 211 `rio-tiler` colormaps, `vector` contour/isoband/polygonize/MVT extraction, and PNG/JPEG/WebP/`.npy`/raw float encoders), writes GeoTIFF outputs via `cogzilla-tiff`, and runs exact analytical scanline zonal statistics via `cogzilla-zonal`. Every frontend (`cogzilla-api` powering `cogzilla-server` and `cogzilla-lambda`, plus `cogzilla-wasm`, `cogzilla-ml`, and `cogzilla-py`) is a thin adapter over `cogzilla-tiler`.

## Workspace layering (21 crates + `cogmark`)

The workspace is organized into six layers with strictly downward dependencies:

```mermaid
flowchart TD
    L5B["Layer 5b: HTTP Binaries<br/>cogzilla-server · cogzilla-lambda"]
    L5A["Layer 5a: Embeddable API & Language/CLI Frontends<br/>cogzilla-api · cogzilla-wasm · cogzilla-ml · cogzilla-py"]
    L4["Layer 4: Core Tiler Facade<br/>cogzilla-tiler (DatasetReader, planning, GPU/CPU dispatch, rendering, analytics)"]
    L3["Layer 3: Storage & Catalogs<br/>cogzilla-io · cogzilla-catalog · cogzilla-pgstac"]
    L2["Layer 2: Compute, Zarr & Zonal (IO-free)<br/>cogzilla-kernel · cogzilla-gpu · cogzilla-zarr · cogzilla-zonal"]
    L1["Layer 1: Formats, Codecs & Projections (IO-free)<br/>cogzilla-codec · cogzilla-tiff · cogzilla-proj · cogzilla-tms · cogzilla-pmtiles"]
    L0["Layer 0: Foundation Vocabulary & Primitives<br/>cogzilla-rt · cogzilla-raster"]

    L5B --> L5A
    L5A --> L4
    L5A -. "optional pgstac" .-> L3
    L4 --> L3
    L4 --> L2
    L3 --> L2
    L3 --> L1
    L2 --> L1
    L2 --> L0
    L1 --> L0
```

### Layer 0 — Foundation vocabulary & primitives
- **`crates/cogzilla-rt`**: Zero-dependency runtime primitives (`ErrorKind`, `WorkingMemoryBudget`, `WorkingMemoryLease`, `WorkError`, `MaybeSend`, `MaybeSync`, `BoxFuture`, telemetry histograms, URI/text/fs helpers) shared across the workspace.
- **`crates/cogzilla-raster`**: Format-agnostic raster vocabulary built on `pure-proj-core` and `pure-proj-sensor` (`SampleType`, `Affine2D`, `Bounds`, `Size`, `Crs`, `GeoKeys`, `GcpPoly`, `RpcCoeffs`, `DemAlgorithm`, `slab` pixel buffers, and `mercator`/`TileCoord`) shared across every crate in the workspace.

### Layer 1 — IO-free formats, codecs & projections
- **`crates/cogzilla-codec`**: Raster block decompression and image encoding codecs with granular per-format features (`deflate`, `zstd`, `brotli`, `jpeg`, `webp`, `jxl`, `lerc`, grouped as `all-pure` for pure-Rust/`wasm32` builds plus optional native `c-codecs`), NEON/AVX2 predictors 1/2/3, and per-block nodata statistics. Uses `deltiff` for predictor kernels, `tifflzw` for LZW, `pnjet` for PNG and optional `jxlite` for JPEG XL encoding.
- **`crates/cogzilla-tiff`**: Zero-unsafe Classic/BigTIFF and GeoTIFF parser **and writer** (`geotiff.rs`, moved from `cogzilla-kernel`) with compact IFD index, GeoKey/GCP/RPC00B tag and sidecar parsing, and GDAL metadata support (tiled or stripped). Adapts sparse headers from `cog-header` to raster metadata and delegates block decoding to `cogzilla-codec`.
- **`crates/cogzilla-proj`**: Zero-unsafe CRS math, generated EPSG table, ellipsoid/geodesic math, Helmert datum shifts, Web Mercator/UTM/Albers/LCC/LAEA/Polar/Oblique/Geostationary/Sinusoidal projections, RPC projection engine, and reprojection plans. Uses `pure-proj` for the CRS engine and owns tile reprojection plans and zoom estimates.
- **`crates/cogzilla-tms`**: Zero-unsafe OGC Tile Matrix Set (all 13 `morecantile` TMS definitions), `GeoBox`, and UTM grid math.
- **`parqour`** (external crate, `git = moradology/parqour`): Minimal pure-Rust ranged Apache Parquet reader for Kerchunk Parquet virtual Zarr stores, STAC-GeoParquet catalogs, and GeoParquet zone tables.
- **`crates/cogzilla-pmtiles`**: Pure-Rust, IO-free PMTiles v3 header/directory parser, Hilbert curve mapper, and writer.

### Layer 2 — Compute, Zarr & zonal engines (IO-free)
- **`crates/cogzilla-kernel`**: Fused SIMD (NEON / AVX2) raster resampling (all 15 GDAL methods including widened downsampling kernels), rescaling, band-math bytecode VM, all 211 `rio-tiler` colormaps, terrain algorithms, PNG/JPEG/WebP/`.npy`/raw float image encoders, and `vector` extraction (`contours`, `isobands`, `polygonize`, `mvt`). Integrates `rastermath` expressions, `cmaps` palettes, `pnjet` PNG encoding and optional `isoline` vector extraction.
- **`crates/cogzilla-gpu`**: Optional `wgpu` (Metal/Vulkan) GPU compute backend — continuous micro-batching (`GpuCoalescer`), VRAM slab caches, fused terrain/expression/colormap/mosaic pipelines, GPU JPEG DCT, and single-submit band/weighted-zonal statistics reducers.
- **`crates/cogzilla-zarr`**: Pure-Rust Zarr v2 and v3 array metadata, chunk addressing, codec pipelines (Blosc, Zstd, LZ4, gzip, scientific filters, `pcodec`, v3 sharding), regular/rectilinear/curvilinear georeferencing, CF time decoding, and Icechunk/Kerchunk virtual stores. Uses `blosc-decode` for Blosc and `zarr-virtual` for reference resolution (see [zarr-integration.md](zarr-integration.md)).
- **`crates/cogzilla-zonal`**: Exact analytical scanline coverage-weighted and WGS84 ellipsoidal area-weighted zonal statistics, band statistics, histograms, `GeoBox` vector rasterization, and the pure `ZoneFeature`/`ZoneGeometry` value types. Callers describe raster grids with `GridDesc`. The adapters pass coverage, reduction and burn operations to `exactcover`.

### Layer 3 — Storage & spatial catalogs
- **`crates/cogzilla-io`**: Async range-read storage backends (`mmap` local files, HTTP/HTTPS, S3 SigV4, GCS OAuth2/HMAC, Azure SharedKey/SAS/Managed Identity), range coalescing, throttle-only AIMD upstream limiter, SSRF allowlist (`COGZILLA_ALLOWED_URL_PREFIXES`), and the RAM/disk block caches (`SingleflightBlockCache`, `RawBlockCache`, `DiskBlockCache`). Also provides `FetchByteStore` on `wasm32`.
- **`crates/cogzilla-catalog`**: Spatial catalog indexing (`SceneCatalog`, `InMemoryCatalog`, `MosaicJsonCatalog`), generic `GeoparquetCatalog<S: ByteStore>` with RowGroup pruning, pure-Rust OGC CQL2 text/JSON filtering, and pixel-coverage early-exit tracking (`coverage`), and the streaming FlatGeobuf/GeoParquet zone readers (`zones`, `zones_parquet`: `ZoneSource`, `FgbZoneSource`, `GeoparquetZoneSource`).
- **`crates/cogzilla-pgstac`**: Pure async PostgreSQL/pgSTAC client (`deadpool-postgres` + `tokio-postgres-rustls`) for querying pgSTAC catalogs, lean item lookup, CQL2 filter conversion, and TTL caches. All HTTP request/response shaping lives in `cogzilla-api`.

### Layer 4 — Core tiling & dataset facade
- **`crates/cogzilla-tiler`**: The single top-level facade for all frontends (`cogzilla-api`, `cogzilla-py`, and `cogzilla-wasm` have zero direct lower-crate dependencies; `cogzilla-ml` uses `parqour` for reads, Apache `parquet` for manifest writes and `cogzilla-tiff` for stitched output). Houses modular `DatasetReader` implementations, overview planning, tile/bbox/preview/feature rendering, multi-COG & mosaic compositing, RPC orthorectification, vector contour/isoband/polygonize extraction, 35-algorithm registry, auto-rescale sketching, Zarr/PMTiles orchestration, GPU/CPU dispatch, and zonal statistics. Optional format features (`zarr`, `pmtiles`, `stac`, `mosaic`, `parquet`) plus `native` and `gpu` let consumers compile minimal native or `wasm32` (`default-features = false`) builds.

### Layer 5 — Frontends & runtimes
- **`crates/cogzilla-api`**: Embeddable TiTiler-compatible HTTP API library (`Api`, `TileEngine`, router, `TileCache`, AIMD HTTP admission control, OpenAPI schema, landing page, and pgSTAC HTTP routes). Supports direct `hyper` dispatch via `Api::handle` and an optional `tower` feature (`tower_service::Service`) for mounting inside `axum` or `tower` services. Default features: `["gpu", "pgstac"]`.
- **`crates/cogzilla-server`**: Slim CLI and `hyper` HTTP/1.1 & HTTP/2 listener binary (`--bind`, `--cache-mb`, `--print-config`, graceful shutdown, `mimalloc`) wrapping `cogzilla-api`. Default features: `["gpu", "pgstac"]`.
- **`crates/cogzilla-lambda`**: Native CPU-only AWS Lambda (`provided.al2023`, API Gateway & ALB) serverless runtime adapter depending directly on `cogzilla-api` with `default-features = false` (no `cogzilla-server` dependency).
- **`crates/cogzilla-wasm`**: Serverless browser/WebAssembly (`cdylib` + `rlib`) COG and Zarr tile renderer powered directly by `cogzilla-tiler` (with `wasm32` `+simd128`).
- **`crates/cogzilla-ml`**: Standalone zero-unsafe GeoAI CLI (`inspect`, `sample`, `chip`, `pipe`, `stats`, `stitch`) built on `cogzilla-tiler` for Morton-ordered raster patch sampling, multi-modality chip extraction, and ML tensor export over COG, Zarr, STAC, and STAC-GeoParquet datasets.
- **`crates/cogzilla-py`**: GIL-free Python bindings (PyO3 ABI3 `py39+`) built on `cogzilla-tiler` exposing readers, `GeoBox`, zonal statistics, and zero-copy NumPy, DLPack (`__dlpack__`), and Arrow C Stream (`__arrow_c_stream__`) buffers.

### Benchmarks
- **`benches/cogmark`**: End-to-end tile rendering and HTTP serving benchmark harness (`BM-01`–`BM-11`) and GDAL parity checks.

## Migrating from the 0.15 workspace

The extraction changes public Rust imports. Treat incompatible imports and type changes as a minor-version migration during 0.x development. The existing 0.15.0 archives remain unchanged. Until the independent packages are published, use the source revisions in the workspace lockfile for local testing.

| Previous API | Replacement | Consumer change |
| --- | --- | --- |
| `cogzilla_lz4::decompress_into` | `blosc_decode::lz4::decompress_into` | Use the `blosc-decode` package with default features disabled for raw LZ4 blocks. Keep the destination buffer and handle its new error type. |
| `cogzilla_parquet` | `parqour` | Select the compression features used by the files. Use `ParquetFile::from_slice`, `decode_slice` and `take_required` for in-memory reads. Ranged consumers supply a memory pool and cancellation policy. |
| `ExprProgram` and `ExprStage` | `Program`, `PointwiseProgram` and `SpatialProgram` | Use `PointwiseProgram::compile("b1 + b2")` for scalar or row evaluation. Handle `CompileError` and pass a reusable `&mut expr_vm::RowScratch` between the input and output of `eval_row`. |
| Parquet writer and fixtures | Apache `parquet` for production writes | The ML manifest writer demonstrates the production path. Catalog fixture builders are test helpers. |
| `vector::march_contours` and `march_isobands` | `NodeGrid::contours` and `isobands` | Choose pixel centers or vertices explicitly when constructing the grid. |
| `vector::polygonize_grid` and `encode_mvt_tile` | `CellGrid::polygonize` and `mvt::encode_tile` | Construct the grid or MVT layers first and propagate errors. |

Consumers can keep importing shared spatial types, expression instructions and statistics through Cogzilla. A new version of a re-exported type can break downstream builds if the application also depends directly on a different version of the library. Run the [independent consumer](engineering/runbooks/local-testing-and-fixtures.md) when changing these pins. A rastermath wire version change also requires reviewing shader dispatch, operand encoding and CPU/GPU parity.

## Automated CI boundary checks

Crate layering and API hygiene are enforced automatically in CI:

- **Dependency allow-list & ratchets ([`scripts/check_crate_boundaries.py`](../scripts/check_crate_boundaries.py) + [`scripts/crate_boundaries.json`](../scripts/crate_boundaries.json))**:
  - **`allowed_edges`**: validates every workspace-internal normal dependency from `cargo metadata` against an explicit allow-list. Removing an edge is always allowed; adding a new edge fails CI until explicitly reviewed and added to `crate_boundaries.json`.
  - **Architectural ratchets** (counts may only stay equal or decrease):
    - `frontend_direct_lower_crate_deps` (`0`): ensures frontends never add unapproved direct dependencies on lower crates outside `cogzilla-tiler`, `cogzilla-api`, optional `cogzilla-pgstac`, and `cogzilla-ml`'s explicit `cogzilla-tiff` edge. External dependencies are outside this workspace ratchet.
    - `url_vocab_in_lib_signatures` (`0`): blocks HTTP/URL routing parameters (`host: &str`, `raw_query`, `segs: &[&str]`, `forwarded_prefix`) from leaking into core library crates.
    - `cogstore_in_non_io_signatures`: bounds non-test public signatures outside `cogzilla-io` that reference `CogStore` directly rather than generic `ByteStore` abstractions.
- **Visibility hygiene**: `#![warn(unreachable_pub)]` is enabled across all 17 library crates to prevent internal helpers from leaking into public crate surfaces.

## `DatasetReader` abstraction

All dataset access in `cogzilla-tiler` unifies behind the zero-vtable RPITIT [`DatasetReader`](../crates/cogzilla-tiler/src/reader.rs) trait (`pub trait DatasetReader: MaybeSend + MaybeSync`), which compiles cleanly for both multi-threaded native Tokio (`Send + Sync`) and single-threaded `wasm32` (`!Send`):

- **`CogReader<S>`** (`cogzilla-tiler/src/cog_reader.rs`): Single Cloud Optimized GeoTIFF with zero-copy contiguous `(C, H, W)` reads.
- **`MultiCogReader<S>`** (`cogzilla-tiler/src/multi_cog.rs`): Multi-file band stacks (e.g. Landsat RGB or SAR VV+VH) across aligned or mixed grids.
- **`ZarrReader<S>`** (`cogzilla-tiler/src/zarr/reader.rs`): Zarr v2/v3, sharded, Icechunk, and Kerchunk virtual stores over any `ByteStore`.
- **`StacReader<S, Z>`** and **`StacMultiEpochReader<S>`** (`cogzilla-tiler/src/stac/reader.rs`): Format-polymorphic single-item (COG + Zarr) and multi-epoch (`t1`..`t4`) STAC readers.
- **`MosaicReader<S, C>`** and **`MosaicDiffReader<S, C>`** (`cogzilla-tiler/src/mosaic/reader.rs`): Spatial mosaic compositing and 2–4 temporal window differencing over any `SceneCatalog` (MosaicJSON, STAC FeatureCollection, STAC-GeoParquet).
- **`Arc<R>`** blanket impl and `cogzilla_tiler::Dataset<S>` enum wrapper for dynamic reader dispatch (used directly by `cogzilla-py`).

## Interactive vs. bulk isolation & GPU strip pipelining

Under mixed map traffic (thousands of `256²`/`512²` interactive tiles per second alongside `2048²` PNG and `4096²` float32 `.npy` bulk exports), memory capacity must be decoupled from bulk CPU/GPU concurrency so that **giving the server more RAM strictly improves performance** rather than admitting an unbounded bulk flood that head-of-line blocks tiles:

1. **Early bulk-export bulkhead (`COGZILLA_MAX_BULK_EXPORTS`)**: Large bbox/mosaic renders (`w × h > 1024 × 1024`, keeping `1024²` `/preview`s unthrottled) acquire one nonblocking count permit per outer request (nested mosaic scene fan-outs inherit the outer permit via a task-local scope), bounding concurrent 2K/4K exports independently of `COGZILLA_MAX_WORKING_MEM_MB`.
2. **Async GPU bbox wait (`prepare → await → finish`)**: Large GPU bbox exports prepare their owned job under `heavy_lane_sem` + `cpu_render_sem`, release **both** CPU permits while asynchronously awaiting the cancellable coalescer oneshot, and reacquire permits only for final encoding or CPU fallback.
3. **Interactive/bulk GPU coalescer isolation**: `GpuCoalescer` classifies jobs by staging size (`< 8 MiB` interactive — keeping `512²` tiles and `1024²` RGBA in the fast interactive lane — vs. `≥ 8 MiB` bulk), never mixes interactive and bulk jobs in the same GPU batch, prioritizes interactive tiles (with anti-starvation every 4 interactive batches when bulk is dispatchable), and for `ring_depth ≥ 2` isolates bulk readbacks to a single dedicated ring frame (`depth - 1`) whenever interactive traffic is active (within `5 ms`). Under pure bulk traffic with no interactive arrivals, bulk jobs batch across all free ring frames for full throughput.
4. **256-row GPU strip chunking + direct-into-`.npy` assembly**: Unwidened `> 16 MiB` float32 readbacks (`Separable1D`, `Exact2D`, and non-`Nearest` cell-aligned `Grid2D` 17×17 bilinear control grids using `height / 16` rows per strip, pre-validated zero-copy per strip) are dispatched in bounded strips (`12 MiB` for 3-band `4096×256` instead of `192 MiB`) reusing the same cached VRAM slab, yielding to interactive tiles between strips. Eligible multiband `.npy` exports without continuous alpha scatter strips directly into a single pre-sized `.npy` output buffer (LRU, `5 s` idle-expiring, working-memory-charged pool via `COGZILLA_BULK_BUF_POOL` on `spawn_blocking`) with cache-hot IEEE-754 mask generation.
5. **Exact `.npy` mask accounting & bulk compression isolation**: Working-memory estimation charges the true `4 B/px` (`f32`) / `8 B/px` (`f64`) `.npy` mask plane width, while `COGZILLA_MAX_COMPRESS_BYTES` (default `16 MiB`, binary payloads only so large GeoJSON still compresses) and `COGZILLA_MAX_BULK_COMPRESS` (default `2`) prevent `256 MiB` `.npy` responses from allocating duplicate `256 MiB` gzip buffers on the shared heavy CPU lane.
6. **`p95`-ratio AIMD backoff**: At high concurrency (`> 16` in flight), `AimdLimiter` tracks `(total, slow)` in a single atomic `u64` sample-count rolling window (rolling every 20 completions or on idle `> 1 s`, so sparse multi-second slow completions still accumulate) and triggers `×0.85` backoff on `≥ 5%` slow completions (`p95 > target_ms`) or an acute `≥ 50%`-slow burst (`≥ 4` slow).

## Regenerating the EPSG tables

[pure-proj](https://github.com/moradology/pure-proj) owns the generator, the core and extended Rust tables, and their PROJ reference CSVs. Update the pinned pyproj environment there and follow its Oracle workflow. Review the printed `SHIFTED_GCS` list against `pure-proj/core/src/geotiff.rs` before updating the dependency.

The [EPSG check](../.github/workflows/epsg-table-check.yml) runs the locked dependency's table tests and Cogzilla projection tests weekly, on manual dispatch and on PRs labeled `check-epsg-table`. For end-to-end checks use [the projection oracle](engineering/runbooks/benchmarks-and-oracles.md).

## Related documentation

- [Glossary & naming conventions](glossary.md)
- [Cache architecture & freshness](cache-tiers.md)
- [Zarr v2/v3, Icechunk & Kerchunk integration](zarr-integration.md)
- [Running and configuring](configuration.md)
- [API reference](api.md)
