---
title: cogzilla-tiler
kind: crate
crates:
  - cogzilla-tiler
paths:
  - crates/cogzilla-tiler
---

# `cogzilla-tiler`

Owns dataset reading, tile rendering, orthorectification, vector extraction, zonal statistics, and optional GPU acceleration. It does not own HTTP routing, admission control, or caching of rendered responses; those live in `cogzilla-api`.

## Module map

- `src/cog/` and `src/cog_reader.rs` — single COG open, read, and XYZ tile rendering
- `src/multi_cog.rs` — co-registered multi-asset COG stacks (RGB, SAR)
- `src/zarr/` — Zarr v2/v3 cube reader, selection, timeseries, zonal, kerchunk
- `src/stac/` — STAC item and multi-epoch readers, native assets, colormaps
- `src/mosaic/` — catalog-backed streaming mosaics, bitemporal, composite, GPU path
- `src/pgstac_ops/` — pgSTAC-backed tile, point, stats, and algorithm operations
- `src/pmtiles/` — PMTiles archive reader and render, with its own cache
- `src/plan/` — `RenderPlan` construction (grid, tile, stack, temporal, dims)
- `src/bbox/` — arbitrary-CRS bbox render, previews, exact f64 arrays
- `src/output/` and `src/encode.rs` — output retyping, product and finalize, PNG/WebP/NPY/GeoTIFF encoding
- `src/style/` — rescale, colormaps, colour formulas (paint)
- `src/statistics/`, `src/band_stats.rs`, `src/zonal_ext/`, `src/zonal_grid/`, `src/zonal_native/` — statistics and zonal pipelines
- `src/auto_rescale/`, `src/analytics/`, `src/profile.rs`, `src/point_batch/` — rescale bounds, point and profile sampling
- `src/algorithms/`, `src/algorithm_math/` — DEM and raster algorithm registry and params
- `src/ortho/`, `src/vector.rs`, `src/contours.rs` — RPC orthorectification and vector extraction
- `src/gpu_backend/`, `src/gpu_zonal/`, `src/gpu_stub.rs` — wgpu backend (stub when `gpu` is off)
- `src/context.rs`, `src/reader.rs`, `src/options.rs`, `src/error.rs` — runtime context, `DatasetReader` trait, options, errors

## Key types and entrypoints

- `DatasetReader` (`src/reader.rs`) — RPITIT trait; `read` returns a typed `(C,H,W)` buffer, `render` returns encoded output
- `CogReader`, `MultiCogReader`, `ZarrReader`, `StacReader`, `MosaicReader` — concrete readers, feature-gated
- `TilerContext` (`src/context.rs`) — stores, caches, and runtime config; `render_tile_with_ortho`, `render_tiles_batch`
- `RenderPlan`, `RenderStyle`, `TileRequest` — render inputs
- `EncodedOutput`, `encode::encode_rgba_output` — encoded result
- `GpuBackend` — opt-in `gpu` acceleration
- `ALGORITHMS`, `AlgorithmId` — algorithm registry

## Related invariants

- [Cache generation linearizability and scoped invalidation](../invariants/cache-generation-and-invalidation.md)
- [Cooperative CancelProbe checkpoints, lease release, and singleflight isolation](../invariants/cooperative-cancel-probe.md)
- [Crate dependency boundaries and ratchets](../invariants/crate-boundaries.md)
- [GPU device health gating and clean CPU fallback](../invariants/gpu-health-and-cpu-fallback.md)
- [HTTP range coalescing, EOF truncation, and cancellation (native & WASM)](../invariants/range-coalescing.md)
- [MosaicJSON and STAC scene selection parity across routes](../invariants/mosaic-selection.md)
- [Nodata and validity mask precision across raster, kernel, and GeoTIFF](../invariants/raster-nodata-mask-precision.md)
- [WorkingMemoryBudget leases, reclaimer eviction, and Busy vs. TooLarge accounting](../invariants/working-memory-budget.md)
- [PROJJSON CRS parameter extraction and unit normalization](../invariants/proj-projjson-crs-units.md)
- [Statistics f64 scale/offset precision, raw nodata order, and expression tile semantics](../invariants/statistics-f64-unscale-and-expr-nodata.md)
- [RPC and DEM-assisted orthorectification precedence, security, and cache invalidation](../invariants/tiler-rpc-dem-ortho.md)
- [Zarr v2 vs. v3 fill_value and nodata semantics](../invariants/zarr-fill-value-and-nodata.md)
- [Zarr coordinate selection index order and nearest tie-breaking](../invariants/zarr-sel-index-and-tie-breaking.md)
- [Multipart zonal area union semantics across grid, native, and Zarr pipelines](../invariants/zonal-multipart-union-area.md)

## Verify

```bash
cargo test -p cogzilla-tiler --features mosaic,zarr
```
