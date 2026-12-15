# Glossary & Naming Conventions

This page defines `cogzilla`'s canonical domain vocabulary and public type naming rules so contributors and library users can predict what a type or function does from its name.

New public APIs should follow these conventions in code review. Existing types that predate this guide are migrated incrementally per crate rather than in a single breaking rename.

## Canonical Vocabulary

### Block vs. Tile vs. Strip

| Term | Meaning | Where it lives |
|---|---|---|
| **Block** | One internal compressed/decoded storage unit inside a GeoTIFF IFD (whether tiled or stripped) or a Zarr chunk once adapted to the render core. | `cogzilla-tiff`, `cogzilla-io` (`BlockKey`, `SingleflightBlockCache`), `cogzilla-raster` (`BlockStats`) |
| **Strip** | Either a row-major TIFF strip (`RowsPerStrip` layout, normalized to a block index during decoding) or a horizontal row-slice used for bounded-memory GPU readback (`256`-row strip chunking). | `cogzilla-tiff`, `cogzilla-gpu` |
| **Tile** | A map-pyramid output cell addressed by `(z, x, y)` in a TileMatrixSet (`TileCoord`), or an encoded tile payload stored inside a PMTiles archive. | `cogzilla-raster` (`TileCoord`), `cogzilla-tms` (`TmsDef`), `cogzilla-pmtiles`, `cogzilla-tiler` |

**Rule of thumb:** use *block* for source storage units, *chunk* for native Zarr storage units, *strip* for TIFF strip layout or GPU row-chunked readback, and *tile* for map-grid outputs and PMTiles payloads.

### Slab

A contiguous, flat memory buffer holding decoded or staged raster samples (never a compressed byte stream):

- **Decoded block slab** (`AlignedF32Slab`, `BandData` in `cogzilla-raster`): 64-byte SIMD-aligned CPU pixel buffer for one decoded band block.
- **GPU texture/buffer slab** (`GpuSlab`, `GpuMultiBandSlab` in `cogzilla-gpu`): VRAM-resident staging buffer cached by `GpuSlabCache` / `GpuMultiBandCache`.
- **Zarr time-chunk slab** (`TemporalSlabSlice`, `TimeseriesTzSlab` in `cogzilla-zarr`): contiguous `(T, Y, X)` or `(T, Z)` slice assembled for single-pass temporal reductions.

### Window

Always qualify what kind of window is meant when ambiguity is possible:

- **Pixel window** (`PixelWindow` in `cogzilla-raster`, re-exported by `cogzilla-zarr`, `TileStrideWindow` in `cogzilla-zonal`, `OpenedCog::block_indices_for_window` in `cogzilla-io`): half-open pixel rectangle `[x0..x1, y0..y1]` in source IFD or array pixel coordinates.
- **Temporal window** (`TemporalWindowRequest` in `cogzilla-zarr`, `MosaicDiffReader` epochs in `cogzilla-tiler`): time range or ordered slice sequence over which a temporal reduction or diff is evaluated.
- **Mosaic / spatial read area** (`GeoBox` in `cogzilla-tms`, `PolygonMask` in `cogzilla-zonal`). A `GeoBox` defines the target raster grid. A `PolygonMask` stores zone geometry in WGS84 and retains the input bounds in the source CRS (`raw_bbox`).

### Store

- **`ByteStore`** (`cogzilla-io`): target-portable async byte-range trait implemented by `MemoryByteStore`, `FetchByteStore` (`wasm32`), and `CogStore` (native). Prefer generic `S: ByteStore` in library signatures outside `cogzilla-io`.
- **`ZarrStore`** (`cogzilla-zarr`): key/range async store trait for Zarr v2/v3 hierarchies (`MemoryStore`, `FsStore`, `KerchunkStore`, `IcechunkStore`, `VirtualZarrStore`).
- **`CogStore`** (`cogzilla-io`, native `native-io`): high-level cached storage client combining URI allowlisting, cloud/local backends, AIMD concurrency limiting, range coalescing, and L1/L2/disk caches.

### Source

- **`CogSource`** (`cogzilla-io`): low-level byte-range backend for a single opened object (local `mmap` file or remote HTTP/S3/GCS/Azure resource).
- **`BandSource`** (`cogzilla-kernel`): zero-copy view over decoded band blocks, nodata rules, and scale/offset metadata consumed by resampling and rendering kernels.
- **`ZoneSource`** (`cogzilla-catalog`): streaming vector feature reader (`FgbZoneSource`, `GeoparquetZoneSource`) yielding `ZoneFeature` geometries for zonal statistics and label burning.

### Bounds / BBox

- Always ordered **`[min_x, min_y, max_x, max_y]`** (equivalently `[west, south, east, north]` in geographic coordinates).
- Always make the coordinate space explicit in names and docs: suffix `_wgs84` (or `lonlat`) for `EPSG:4326` / `OGC:CRS84` degrees, `_3857` for Web Mercator meters, or `_native` / `_crs` for the dataset's native CRS.
- Prefer `cogzilla_raster::Bounds` over bare `[f64; 4]` in new public APIs where ergonomic.

### CRS / GeoBox / Affine2D

- **`Crs` / `CrsModel`** (`cogzilla-raster` / `cogzilla-proj`). `Crs` identifies a coordinate reference system with `Crs::Epsg(u32)`, `Crs::Wkt(String)` or `Crs::Proj4(String)`. `CrsModel` resolves the projection and transforms points to and from WGS84 and other CRSs.
- **`Affine2D`** (`cogzilla-raster`): 6-parameter 2D affine geotransform mapping pixel `(col, row)` coordinates to CRS `(x, y)` coordinates (`x = a*col + b*row + c`, `y = d*col + e*row + f`).
- **`GeoBox`** (`cogzilla-tms`): a complete target raster grid specification combining `(crs: CrsModel, affine: Affine2D, width: u32, height: u32)` — the canonical input to `DatasetReader::read` and `DatasetReader::render`.

---

## Type Suffix Rules

Use these suffixes consistently for new public types across the workspace:

| Suffix | Lifecycle & Role | Conventions | Examples |
|---|---|---|---|
| **`*Config`** | Long-lived process, client, pool, or engine startup configuration. | Built once at initialization (often from env/CLI/builder); not mutated per request. | `PgStacConfig`, `S3Config`, `GcsConfig`, `AzureConfig`, `AdaptiveGridConfig`, `ShardingConfig` |
| **`*Opts`** | Optional per-call tuning knobs and flags passed to library APIs. | Must implement `Default`. Callers can override individual fields with builder methods or struct update syntax. | `ReadOpts`, `PointOpts`, `ZarrOpenOpts` |
| **`*Plan`** | Computed execution artifact derived from inputs + dataset metadata. | Produced by a planning step before I/O or rendering; captures resolved grids, overviews, or chunk schedules. | `CoordPlan`, `RenderPlan`, `TemporalChunkPlan` |
| **`*Request`** / **`*Params`** | Wire/API input payload or parsed query parameters. | Use `*Request` for a self-contained operation payload (internal or HTTP) and `*Params` for grouped algorithm/query parameter bundles. | `TileRequest`, `ChunkWindowRequest`, `WeightedStatsRequest`, `LuptonParams`, `TemporalParams` |
| **`*Spec`** | Declarative user specification describing *what* to select, style, or extract (not *how* to execute it). | Value object describing intent (assets, dimensions, contours, RPC setup, codecs). | `SelDimSpec`, `RpcPlanSpec`, `CodecSpec`, `ContourExtractSpec` |

### Additional naming guidelines

- **Legacy `*Options` types**: older public types (such as `StatsOptions`, `OrthoOptions`, `GpuOptions`, `GeoparquetOptions`) use `*Options`. New per-call option structs should use `*Opts`; existing `*Options` types can be aligned when their crate's public API is next revised.
- **Spelling**: prefer `GeoParquet` in prose and new PascalCase identifiers (avoid mixing `GeoParquet*` and `Geoparquet*` in new code).
- **Context parameter name**: name `TilerContext` parameters `ctx` consistently across `cogzilla-tiler` and frontends.
- **Standard traits**: implement `FromStr` / `Display` for string-backed enums, `Default` for `*Opts` and `*Config` where sensible, and `ErrorKind` classification on crate error enums.

## Related documentation

- [How `cogzilla` works (architecture & crate layering)](architecture.md)
- [Cache architecture & freshness](cache-tiers.md)
- [Running and configuring](configuration.md)
- [API reference](api.md)
