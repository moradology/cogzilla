---
title: cogzilla-raster
kind: crate
crates:
  - cogzilla-raster
paths:
  - crates/cogzilla-raster
---

# `cogzilla-raster`

Owns the format-agnostic raster vocabulary shared by every cogzilla crate: sample types, the 2D affine, bounds/windows/ranges, Web Mercator tile math, georef/GCP/RPC types, DEM/SAR/pansharpen/temporal descriptors, decoded-band slabs, and GPU-shared stat types. It does NOT parse or decode any file format, does no I/O (apart from the local file-identity helper), and does no reprojection.

## Module map

- `src/lib.rs` — crate root: `SampleType`, `Affine2D`, mask/validity helpers, `.npy` header parsing, `ErrorKind`, `DecodeMask`, GPU stat types
- `src/vocab.rs` — `Bounds`, `Size`, `PixelWindow`, `ValueRange`, `ByteRange`, `BandIndex`, `Crs`, `LonSpan`
- `src/mercator.rs` — `TileCoord`, EPSG:3857 tile bounds and lon/lat conversions
- `src/georef.rs` — `GeoKeys`, GCP fitting (`fit_gcps`), `RpcCoeffs`, geographic EPSG checks
- `src/slab.rs` — `BandData`, `DecodedBand`, `DecodedTile`, `AlignedF32Slab` (64-byte aligned)
- `src/dem.rs` — `DemAlgorithm`, `CurvatureKind`, `OpennessKind`
- `src/speckle.rs`, `src/pansharpen.rs`, `src/temporal.rs` — SAR/fusion/temporal op descriptors
- `src/coord_scale.rs` — coordinate scaling helpers
- `src/text.rs` — percent-encoding, XML escape, path normalization
- `src/uri.rs`, `src/wkb.rs`, `src/geojson.rs` (feature `geojson`), `src/flatbuffers.rs` — encoding/URI helpers
- `src/datetime.rs`, `src/env_parse.rs`, `src/hash.rs` — parsing and hashing utilities
- `src/fs_identity.rs` — `LocalFileIdentity`
- `src/work.rs` — `WorkingMemoryBudget`, `WorkingMemoryLease`, `checked_working_bytes`
- `src/telemetry.rs` — doc-hidden telemetry hooks
- `src/tests.rs`, `src/*/tests.rs` — unit tests; `tests/checked_samples_and_ranges_1262.rs` — integration test

## Key types and entrypoints

- `SampleType` — pixel dtype; `bytes_per_sample`, `row_bytes`, `numpy_name`, `storable_range`, `needs_f64`
- `Affine2D` — `from_gdal`/`to_gdal`, `forward`, `invert`, `matches_grid`, `pixel_offset_of`
- `BandData` / `DecodedBand` / `DecodedTile` — decoded samples; `BandData::sample` returns checked `Sample` with validity
- `parse_npy_header`, `f32_npy_shape` — NumPy `.npy` header inspection
- `is_valid_mask_sample`, `retype_value_with_mask`, `exact_i64_from_f64`, `exact_u64_from_f64` — mask and exact-conversion rules
- `TileCoord`, `tile_bounds_3857`, `lonlat_deg_to_mercator_checked` — Web Mercator math
- `fit_gcps`, `GcpPoly`, `GeoKeys`, `RpcCoeffs` — georeferencing metadata
- `DemAlgorithm`, `ComplexMode`, `PansharpenParams`, `TemporalOp` — processing descriptors
- `WorkingMemoryBudget` — working-memory accounting for decode/resample paths
- `GpuBandStats`, `GpuWeightedBandStats`, `GpuPixelSelection` — stat/mosaic wire types shared with `cogzilla-gpu`

## Related invariants

- [Nodata and validity mask precision across raster, kernel, and GeoTIFF](../invariants/raster-nodata-mask-precision.md)
- [WorkingMemoryBudget leases, reclaimer eviction, and Busy vs. TooLarge accounting](../invariants/working-memory-budget.md)
- [Crate dependency boundaries and ratchets](../invariants/crate-boundaries.md)

## Verify

```bash
RUST_MIN_STACK=8388608 cargo test -p cogzilla-raster --locked
```
