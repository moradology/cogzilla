---
title: Workspace crates map
kind: index
paths:
  - Cargo.toml
  - scripts/crate_boundaries.json
---

# Workspace crates map

Internal engineering map of all 21 workspace crates in `cogzilla`. For dependency layering rules and ratchets, see [docs/architecture.md](../architecture.md), [crate-boundaries.md](invariants/crate-boundaries.md), and [scripts/crate_boundaries.json](../../scripts/crate_boundaries.json).

The external [Blosc decoder](https://github.com/moradology/blosc-decode) owns LZ4 decoding and [parqour](https://github.com/moradology/parqour) owns Parquet reads. See the [architecture](../architecture.md) for the other extracted libraries.

## Core primitives & codecs

| Crate | Role |
| :--- | :--- |
| [cogzilla-rt](crates/cogzilla-rt.md) | Runtime primitives (`WorkingMemoryBudget`, `CancelProbe`, `LocalFileIdentity`, URI/text/telemetry) |
| [cogzilla-raster](crates/cogzilla-raster.md) | Core raster types (`DataType`, `Affine2D`, `TileCoord`, masks, band/pixel utilities) |
| [cogzilla-codec](crates/cogzilla-codec.md) | Image/tile compression codecs (DEFLATE, ZSTD, LZW, LERC, JPEG, JPEG XL, WebP, float predictors) |
| [cogzilla-tiff](crates/cogzilla-tiff.md) | Pure-Rust TIFF/BigTIFF/GeoTIFF/COG parser, IFD reader, and GeoTIFF writer |

## Projection, grids, kernels & GPU

| Crate | Role |
| :--- | :--- |
| [cogzilla-proj](crates/cogzilla-proj.md) | Pure-Rust CRS/EPSG engine (3,280+ EPSG codes, PROJJSON, `LonDomain`, transforms) |
| [cogzilla-tms](crates/cogzilla-tms.md) | OGC Tile Matrix Sets (13 built-in TMSs), `GeoBox` grid algebra, UTM zone selection |
| [cogzilla-kernel](crates/cogzilla-kernel.md) | Resampling (15 GDAL methods), terrain/hillshade/contours, colormaps, band math, statistics |
| [cogzilla-gpu](crates/cogzilla-gpu.md) | `wgpu` Metal/Vulkan compute acceleration with sticky health gating and CPU fallback |

## Storage I/O & formats

| Crate | Role |
| :--- | :--- |
| [cogzilla-io](crates/cogzilla-io.md) | `ByteStore`, `CogStore`, HTTP/S3/GCS/Azure range coalescing, singleflight, block/disk caches |
| [cogzilla-pmtiles](crates/cogzilla-pmtiles.md) | Pure-Rust IO-free PMTiles v3 parser, Hilbert tile-ID mapper, and builder |
| [cogzilla-zarr](crates/cogzilla-zarr.md) | Zarr v2/v3, sharding, Icechunk, Kerchunk JSON/Parquet, CF `grid_mapping` & `sel=` |

## Catalogs & zonal analytics

| Crate | Role |
| :--- | :--- |
| [cogzilla-catalog](crates/cogzilla-catalog.md) | STAC, MosaicJSON, and STAC-GeoParquet catalog resolution and scene indexing |
| [cogzilla-pgstac](crates/cogzilla-pgstac.md) | PostgreSQL/pgSTAC client, search registration, compiled search/item/plan caches |
| [cogzilla-zonal](crates/cogzilla-zonal.md) | Polygon/MultiPolygon rasterization, union-area coverage, and zonal statistical reducers |

## Engine & frontends

| Crate | Role |
| :--- | :--- |
| [cogzilla-tiler](crates/cogzilla-tiler.md) | Core tile/crop/preview/point/statistics/mosaic/Zarr orchestration engine (`DatasetReader`) |
| [cogzilla-api](crates/cogzilla-api.md) | Transport-agnostic HTTP router, TiTiler API handlers, `TileEngine`, `TileCache`, AIMD admission |
| [cogzilla-server](crates/cogzilla-server.md) | Standalone HTTP server binary (`hyper`/`tokio`), CLI config, demo UI, integration suites |
| [cogzilla-lambda](crates/cogzilla-lambda.md) | AWS Lambda (`provided.al2023`) HTTP adapter around `cogzilla-api` |
| [cogzilla-wasm](crates/cogzilla-wasm.md) | Browser WASM/SIMD128 tile renderer, cancelable render registry, and range coalescer |
| [cogzilla-py](crates/cogzilla-py.md) | PyO3 Python bindings (`cogzilla`) for COGs, Zarr, zonal stats, and `PyByteStore` |
| [cogzilla-ml](crates/cogzilla-ml.md) | Standalone GeoAI ML CLI (`inspect`, chipping/sampling pipelines) |
