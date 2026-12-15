# Zarr integration (`crates/cogzilla-zarr` + `/zarr/*`)

Zarr v2, Zarr v3, Icechunk (`v1` & `v2`), and Kerchunk (JSON & Parquet) virtual store support is implemented in `crates/cogzilla-zarr`, orchestrated by `crates/cogzilla-tiler/src/zarr/`, and exposed under `/zarr/*` (and format-polymorphic `/stac/*`) in `cogzilla-server`, `cogzilla-wasm`, `cogzilla-ml`, and `cogzilla-py`.

## Architecture

There is no parallel render pipeline. Decoded Zarr chunks enter `cogzilla-kernel` through the same `BandSource` seam that COGs use, `ZarrReader<S>` implements `DatasetReader` alongside `CogReader<S>`, and polygon statistics reuse `cogzilla-zonal` (`PolygonMask`) verbatim.

- **Metadata & hierarchy (`lib.rs`, `hierarchy.rs`, `store.rs`):** Unified `ArrayMeta` and `GroupMeta` across Zarr v2 (`.zarray` / `.zattrs` / `.zmetadata`) and v3 (`zarr.json`, including inline `consolidated_metadata`). Single-GET consolidated open with fallback to unconsolidated group walking.
- **Codecs & sharding (`codecs.rs`, `codec_primitives.rs`, `scientific.rs`, `sharding.rs`):** Stage-planned reverse-order codec pipelines supporting `bytes`, `transpose`, Fortran order (`order_f`), `gzip`/`zlib` (`libdeflater` / `flate2`), `zstd` (`zstd-sys` / `ruzstd`), pure-Rust `lz4`, `shuffle`/`bitshuffle`, Blosc 1.x via the external `blosc-decode` crate (`blosclz`, `lz4`, `lz4hc`, `zstd`, `zlib`), scientific filters (`bitround`, `quantize`, `fixedscaleoffset`, `delta`, `astype` across bare and `numcodecs.*` v3 names), pure-Rust `pcodec` (`pco`), complex types (`complex64`, `complex128`), and v3 `sharding_indexed` (1-RTT `Range: bytes=-N` suffix reads with CRC32C verification and `ZarrShardIndexCache`).
- **Virtual stores — Icechunk & Kerchunk (`virtual_store.rs`, `icechunk.rs`, `kerchunk.rs`, and `crates/cogzilla-tiler/src/zarr/kerchunk_parquet.rs`):**
  - `VirtualChunkResolver` + `ChunkLocation` keep `cogzilla-zarr` IO-free while batching external chunk byte ranges through `cogzilla-io` (with `COGZILLA_ALLOWED_URL_PREFIXES` and remote-to-local SSRF enforcement).
  - **Icechunk (`icechunk.rs`):** Pure-Rust, `#![forbid(unsafe_code)]` reader for Icechunk v1 & v2 repositories (`?snapshot=`, `?branch=`, `?tag=`), decoding Zstd-compressed `Snapshot`, `Manifest`, and v2 `Repo` FlatBuffer tables lazily (fetching only overlapping manifests, bounded by `COGZILLA_ZARR_MAX_MANIFEST_BYTES`, default `32 MiB`) and resolving inline, native `chunks/<id>`, and `virtual_chunk_containers` references.
  - **Kerchunk v1 JSON (`kerchunk.rs`):** Reads fsspec `ReferenceFileSystem` (`version: 1`) manifests into `KerchunkStore`, serving NetCDF-4 / HDF5 / GeoTIFF-backed virtual Zarr datasets without `libhdf5`.
  - **Kerchunk / VirtualiZarr Parquet (`crates/cogzilla-tiler/src/zarr/kerchunk_parquet.rs` + external `parqour`):** Opens partitioned Parquet reference stores (`.zmetadata` + `<var>/refs.<N>.parq`) with zero Parquet reads at open, fetching only the single RowGroup and projected `(path, offset, size, raw)` columns needed for each requested chunk.
- **Georeferencing & selection (`crs.rs`, `geo.rs`, `curvilinear.rs`, `select.rs`, `sel.rs`, `multiscales.rs`, `temporal.rs`):** CF `grid_mapping` / GeoZarr `proj:code` / WKT `AUTHORITY` CRS resolution (default EPSG:4326 when absent), three-tier grid dispatch:
  1. `regular` (`Affine2D`): fast closed-form path for uniformly spaced 1D axes (with `0..360` longitude normalization);
  2. `rectilinear` (`Rectilinear1D`): strictly monotonic ascending or descending non-uniform 1D axes (Gaussian latitudes, stretched ocean/depth grids) via half-cell boundary extrapolation, sign-aware `O(log N)` binary search, separable `O(W+H)` coordinate planning, and per-cell WGS84 zonal area weights;
  3. `curvilinear` (`Curvilinear2D`): 2D `(lon(y, x), lat(y, x))` swath grids discovered via CF `coordinates` attributes or CF axis/standard_name/fallback names, accelerated by a cached `16×16` patch AABB + 3D unit-sphere BVH, `NaN`/fill-margin quad filtering, polar/wide-span 3D tangent-plane evaluation, and Jacobian-guarded damped Newton-Raphson / Levenberg-Marquardt bilinear quad inversion (with `±180°` antimeridian and `0..360°` unwrapping).
  Non-monotonic 1D coordinates fail explicitly with `IrregularGrid` (`400`) naming the offending dimension and index.
- **Coordinate selection, pyramids & temporal reductions (`select.rs`, `sel.rs`, `multiscales.rs`, `temporal.rs`):** `variable`/`variables`/`group`, `sel=dim=value` (with `nearest::` / `pad::` / `backfill::`, range slices `start..end`, and CF calendar time decoding), OME-Zarr (`MultiscalePyramid::discover` supports NGFF 0.4 `attributes.multiscales` and NGFF 0.5 `attributes.ome.multiscales` with direct level arrays or subgroup layouts and `coordinateTransformations` scale/translation; geographic tile rendering still requires georeferenced X/Y coordinates) and GeoZarr (`layout[].asset` / `datasets[].path` subgroup layouts) `multiscales` overview selection, and streaming `temporal_op` cube reductions.
- **Safety caps & caching (`crates/cogzilla-zarr/src/reader.rs`, `crates/cogzilla-tiler/src/zarr/cache.rs`, `crates/cogzilla-api/src/http/zarr/`):**
  - Pre-fetch safety caps loaded from environment variables:
    - `COGZILLA_ZARR_MAX_CHUNKS_PER_REQUEST` (default `256`)
    - `COGZILLA_ZARR_MAX_DECODED_WINDOW_BYTES` (default `268435456` / 256 MiB)
    - `COGZILLA_ZARR_MAX_COORD_BYTES` (default `67108864` / 64 MiB combined across 2D curvilinear `(lat, lon)` arrays)
    - `COGZILLA_ZARR_MAX_TIMESERIES_CHUNKS` (default `4096` for `/zarr/timeseries`)
    - `COGZILLA_ZARR_MAX_MANIFEST_BYTES` (default `33554432` / 32 MiB for Icechunk manifests)
  - Bounded `ZarrCaches` (`ZarrHierarchyCache` with cached `ZarrGeo`/BVH tables, `ZarrRefCache` for Icechunk tags/branches, `64 MiB` raw + `64 MiB` decoded `ZarrRemoteChunkCache` and `16 MiB` `ZarrShardIndexCache` by default, configurable via `COGZILLA_ZARR_CACHE_MB` / `--zarr-cache-mb`), local `stat` / remote `HEAD` TTL revalidation (`COGZILLA_CACHE_TTL_SECS`), validator-folded ETags, `COGZILLA_CACHE_CONTROL_MAX_AGE_ZARR`, shared `TileCache`, and Prometheus `cogzilla_zarr_*` metrics (see [cache-tiers.md](cache-tiers.md)).

## Endpoints

All `/zarr/*` endpoints are documented in OpenAPI (`/openapi.json`, `/docs`) and [`docs/api.md`](api.md#zarr-zarr):

- Metadata & introspection: `/zarr/info`, `/zarr/info.geojson`, `/zarr/bounds`, `/zarr/validate`, `/zarr/dataset/`, `/zarr/dataset/keys`, `/zarr/dataset/dict`, `/zarr/dataset/dimensions`, `/zarr/dataset/coordinates/{name}`
- Tiles & maps: `/zarr/tiles`, `/zarr/tiles/{tms}`, `/zarr/tiles/{tms}/{z}/{x}/{y}[@scale][.{ext}]`, `/zarr/{tms}/tilejson.json`, `/zarr/{tms}/map.html`, `/zarr/{tms}/WMTSCapabilities.xml`
- With the default `WebMercatorQuad` tile matrix set, use `/zarr/tiles/{z}/{x}/{y}[@scale][.{ext}]`, `/zarr/tilejson.json`, `/zarr/map.html` or `/zarr/WMTSCapabilities.xml`.
- Extraction, stats & timeseries: `/zarr/point/{lon},{lat}`, `POST /zarr/points`, `POST /zarr/profile`, `/zarr/preview[/{w}x{h}][.{ext}]`, `/zarr/bbox/{minx},{miny},{maxx},{maxy}[/{w}x{h}][.{ext}]`, `GET /zarr/statistics`, `POST /zarr/statistics`, `GET /zarr/timeseries/{lon},{lat}`, `POST /zarr/timeseries`, `GET /zarr/contours`, `POST /zarr/feature[/{w}x{h}][.{ext}]`

## Verification

- Deterministic fixtures: `benches/generate_zarr_fixtures.py` (`benches/fixtures/zarr`)
- Unit & integration tests: `crates/cogzilla-zarr` + `crates/cogzilla-server/tests/zarr_suite/zarr_api.rs` (including byte-identical tile parity and exact polygon statistics parity against the GeoTIFF twin)
- Live parity oracle: `benches/zarr_parity_oracle.py`
- Benchmark harness: `benches/zarr_bench.py`
