# Cache Architecture & Freshness

`cogzilla` runs a single shared process with explicit, bounded in-process caches across every storage and compute layer. This document describes the caches that actually exist on `main`, their tier names (matching [configuration.md](configuration.md) and [the v0.15 benchmarks](benchmarks-v0.15.md)), sizing knobs, eviction rules, freshness semantics, and invalidation hooks.

## Raster block & tile cache tiers

A tile or analytics request flows through four tiers before reaching upstream cloud storage:

| Tier | Name / Struct | Holds | Default cap | Config knob(s) | Scope & persistence |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Tier 0** | Encoded-tile micro-cache (`TileCache`) | Final encoded HTTP tile payloads (`.png`, `.jpg`, `.webp`, `.tif`, `.npy`, `.f32`) + in-flight singleflight deduplication | `0 MiB` *(singleflight only, no retention)* | `--tile-cache-mb`, `COGZILLA_TILE_CACHE_MB` | Process RAM, LRU, cleared on restart; bypassed for local filesystem Zarr tiles so chunk-only writes take effect immediately |
| **Tier 1** | Decoded block cache (`SingleflightBlockCache`) | Decoded COG blocks (`u8`/`u16` native compact slabs, `f32`/`f64` slabs) + singleflight deduplication | `256 MiB` | `--cache-mb`, `COGZILLA_CACHE_MB` | Process RAM, LRU, remote & local COGs |
| **Tier 1.5** | Compressed-in-RAM block cache (`RawBlockCache`) | Raw compressed remote COG block bytes (`>= 2×` compression ratio) & unrequested IFD blocks bridged inside coalesced spans (`COGZILLA_RANGE_GAP_KB`) | `cache_mb / 2` in `CogStore` (`128 MiB` at default `256 MiB`; `32 MiB` in standalone `TilerContext::new`) | Derived from `--cache-mb` / `COGZILLA_CACHE_MB` | Process RAM, LRU, remote COGs only |
| **Tier 2** | Persistent compressed-block disk cache (`DiskBlockCache`) | Raw compressed remote COG blocks as CRC32-checked `*.cgz` files keyed by `SHA-256(uri, ifd_idx, tile_idx)` | `0 MiB` *(disabled)* | `--disk-cache-dir` / `COGZILLA_DISK_CACHE_DIR`, `--disk-cache-mb` / `COGZILLA_DISK_CACHE_MB` | Local NVMe/disk, LRU, survives restarts, remote COGs only |

### Lookup flow on a remote COG block miss

1. **Tier 0 (`TileCache`):** If `--tile-cache-mb > 0` and an exact parameter + validator key hits, return the encoded response bytes immediately. Even at `0 MiB`, concurrent identical tile requests collapse via singleflight so only one render runs.
2. **Tier 1 (`SingleflightBlockCache`):** Look up the decoded block. Concurrent misses for the same `(cog_id, ifd_idx, tile_idx)` collapse into one leader; waiters receive the decoded slab directly.
3. **Tier 1.5 (`RawBlockCache`):** On a Tier 1 miss, check compressed bytes in RAM. A hit decodes locally with zero network I/O and promotes into Tier 1.
4. **Tier 2 (`DiskBlockCache`):** On a Tier 1.5 miss (when `--disk-cache-mb > 0`), check the in-memory disk index (zero syscalls on a miss) and read+verify the CRC32-checked `*.cgz` file on the blocking pool. On checksum/read error, the file is deleted and treated as a miss (fail-open).
5. **Origin Range GET (`CogStore`):** Fetch the compressed bytes from HTTP/S3/GCS/Azure (coalescing nearby blocks within `COGZILLA_RANGE_GAP_KB`, default `32 KiB`). The server also batches concurrent misses using a 3 ms idle window by default. `COGZILLA_RANGE_COALESCE_MAX_MS` caps the total hold time (default 10 ms, clamped between the idle window and 50 ms when enabled). Set `COGZILLA_RANGE_COALESCE_MS=0` to disable cross-request batching, the default for `CogStore::new()`. Bridged unrequested blocks are stashed into Tier 1.5; fetched blocks are decoded into Tier 1, stashed into Tier 1.5 if compressible (`>= 2×`), and asynchronously queued to Tier 2 (never blocking the response).

Local COGs are read via positioned `pread` (`seek_read` on Windows) directly through the OS page cache (safe against in-place truncation without `SIGBUS`), so they populate Tier 1 (decoded blocks) and skip Tier 1.5 and Tier 2.

The standalone `DiskCachedStore` middleware also uses `DiskBlockCache` for byte ranges.
It defaults to `FreshnessPolicy::Revalidate`. Unpinned hits require origin confirmation
and entries without a validator require a fresh read. Use `with_disk_cache_policy`
to choose `Immutable`, `Pinned`, `BoundedStaleness`, or `Bypass` explicitly.

## Complete inventory of process caches

Beyond the four COG block/tile tiers above, `cogzilla` maintains dedicated bounded caches for metadata, catalogs, Zarr, PMTiles, expressions, GPU VRAM, and pgSTAC:

| Subsystem | Cache(s) | Bound / TTL | Notes |
| :--- | :--- | :--- | :--- |
| **Open COG headers** | `CogStore` open-URI map (`cog_cache`) | `COGZILLA_MAX_OPEN_URIS` (default `4,096` LRU); `COGZILLA_CACHE_TTL_SECS` (default `5 s`) | Local files validate `stat(len, mtime, inode)` on every open; remote files revalidate conditionally (`If-None-Match` / `If-Modified-Since`) after TTL. |
| **Auto-rescale sketches** | `AutoRescaleCache` | `4,096` cached sketches (singleflight) | Caches overview-backed `rescale=auto` / `p<lo>,p<hi>` percentile bounds per dataset + validator so tiles pay zero repeated overview reads. |
| **STAC items** | `TileEngine::stac_cache` & `CatalogCaches` | `60 s` remote TTL; local `stat` check | Caches parsed STAC Item JSON documents by URI. |
| **MosaicJSON** | `TileEngine::mosaicjson_cache` & `CatalogCaches` | Bounded in-process map with validator metadata | Caches parsed MosaicJSON documents and quadkey spatial indexes. |
| **STAC-GeoParquet** | `TileEngine::geoparquet_cache` & `CatalogCaches` | `60 s` remote TTL; local `stat` check (recursive partition/manifest listing for local Hive directories) | Caches opened GeoParquet footers, RowGroup bounding boxes, partition indexes, and per-catalog tile query caches. |
| **Zarr** | `ZarrCaches` (`ZarrHierarchyCache`, `ZarrRefCache`, `ZarrRemoteChunkCache`, `ZarrShardIndexCache`) + `KerchunkParquetStore` caches | `ZarrHierarchyCache` (`COGZILLA_MAX_OPEN_URIS`, one slot per store + cached `ZarrGeo`/BVH tables); `144 MiB` total by default (`--zarr-cache-mb`, `COGZILLA_ZARR_CACHE_MB`; `0` disables) split `64 MiB` raw `ZarrRemoteChunkCache`, `64 MiB` decoded chunks, and `16 MiB` `ZarrShardIndexCache`; `ZarrRefCache` (immutable tags + TTL-bounded Icechunk branches); Kerchunk Parquet `256` footers / `32` RowGroups | Consolidated local Zarr stores validate root metadata `stat(len, mtime, ino)` on open; unconsolidated local Zarr stores also `stat`-check per-array and subgroup metadata (`zarr.json` / `.zarray` / `.zattrs` / `.zgroup`). Local Zarr tiles bypass Tier-0 `TileCache` retention (singleflight still applies) and read chunks directly from the OS page cache, so chunk-only writes take effect immediately. After `COGZILLA_CACHE_TTL_SECS`, remote stores revalidate root metadata via `HEAD`, and each cached chunk, shard, and coordinate array via a conditional `GET` on its next use. |
| **PMTiles (×3)** | `PmTilesArchiveCache`, `PmTilesLeafDirCache`, `PmTilesDecodedTileCache` | Archive header/root dir cache; `80 MiB` total by default (`--pmtiles-cache-mb`, `COGZILLA_PMTILES_CACHE_MB`; `0` disables) split `16 MiB` leaf-directory LRU + singleflight and `64 MiB` decoded-tile LRU + singleflight | Stores header/root dir, decompressed leaf directories, and decoded raster/terrain tiles with validator-folded ETags. |
| **GPU VRAM slabs** | `GpuSlabCache` & `GpuMultiBandCache` (`cogzilla-tiler/src/gpu_backend`) | `256 MiB` default per cache (when `gpu` feature & hardware adapter active) | Keeps decoded single-band and multi-band `f32` slabs resident in GPU VRAM across tile requests to avoid repeated CPU→GPU uploads. |
| **pgSTAC** | `cogzilla-pgstac` search and item-list TTL caches | `TITILER_PGSTAC_CACHE_TTL` (default `300 s`), `TITILER_PGSTAC_CACHE_MAXSIZE` (default `512`), `TITILER_PGSTAC_CACHE_DISABLE` | Caches compiled search plans and reference lookups per process. |
| **pgSTAC lean lookup** | Time partitions and pixel results | `COGZILLA_PGSTAC_PARTITION_TTL` (default `5 s`, capped by the ordinary TTL) | Each cache measures TTL from insertion. Set to zero to bypass both, or call `clear_partitions()` to retire both immediately while keeping compiled plans. |
| **Compiled expressions** | `cogzilla-tiler/src/style/resolve.rs` expression cache | Two independent 512-entry LRUs (up to 1,024 programs combined). One keys on expression text for the default operation budget, the other on budget and text for elevated budgets. | Avoids re-parsing/re-compiling repeated `expression=` query strings. |

## Freshness, ETags & HTTP `Cache-Control`

- **Local files** (COGs via both `?url=` and `--dataset` / `--scene`, plus Zarr stores, STAC, and GeoParquet) are checked via `stat(len, mtime[, inode])` on open; overwrites, appends, array resizes, and in-place local Zarr chunk-only writes take effect immediately (unconsolidated local Zarr stores `stat`-check per-array metadata on open, and local Zarr tiles on `/zarr/tiles` and `/stac/tiles` bypass Tier-0 `TileCache` retention so chunk-only writes never serve stale tiles or stale ETags). In-place COG truncations return an error cleanly instead of crashing (`pread` never raises `SIGBUS`), and deleted files return `404`. For tear-free updates under concurrent traffic, replace files via atomic rename (`mv`) rather than writing in place.
- **Remote HTTP/S3/GCS/Azure sources** remain warm with zero upstream metadata requests for `COGZILLA_CACHE_TTL_SECS` (default `5 s`; `0` revalidates every request). Once expired, origins with `ETag`/`Last-Modified` are conditionally revalidated (`304 Not Modified` renews the TTL without re-reading), and validator-less origins expire. Remote COG range GETs also check validators (`If-Match`) and invalidate+retry once on mid-read version change so a tile never mixes two file versions.
- **Response headers:** Raster responses emit weak validator-folded `ETag` headers (`W/"..."`, shared across identity/gzip/brotli encodings) and send `Cache-Control: public, max-age=<N>` from `COGZILLA_CACHE_CONTROL_MAX_AGE` (default `3600`; `0` emits `no-cache`), with an optional `/zarr/*`-specific override `COGZILLA_CACHE_CONTROL_MAX_AGE_ZARR`. Weak ETags support conditional `GET` revalidation via `If-None-Match` (`304 Not Modified`), and do not support `If-Match`, `If-Range`, or byte-range resumption through a CDN.

## Manual invalidation & observability

- **`POST /admin/clear-cache`**: Calls `TileEngine::clear_caches` to synchronously flush open-URI headers, Tier 1 (`SingleflightBlockCache`), Tier 1.5 (`RawBlockCache`), Tier 0 (`TileCache`), `AutoRescaleCache`, tiler COG/catalog caches, GPU VRAM slab caches, STAC, MosaicJSON, STAC-GeoParquet catalog caches, Zarr caches, PMTiles caches, and pgSTAC TTL caches. Protect this endpoint in production by setting `COGZILLA_ADMIN_TOKEN` (enforces `Authorization: Bearer <token>` or `X-Admin-Token: <token>` in constant time).
- **`GET /stats` & `GET /metrics`**: Expose live JSON and Prometheus hit/miss/byte/eviction counters for Tier 0, Tier 1, Tier 1.5, Tier 2 disk cache, Zarr, PMTiles, GPU slabs, and pgSTAC caches.
