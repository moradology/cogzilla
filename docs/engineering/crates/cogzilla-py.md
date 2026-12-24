---
title: cogzilla-py
kind: crate
crates:
  - cogzilla-py
paths:
  - crates/cogzilla-py
---

# `cogzilla-py`

PyO3 (ABI3 py39+) bindings that expose Cogzilla readers, rasters, GeoBox, zonal statistics, and tables to Python. It owns the GIL-free async bridge, fork-safe context state, and the zero-copy NumPy, DLPack, and Arrow C Stream interchange. It does not own decoding or statistics logic; those live in `cogzilla-tiler`.

## Module map

- `src/lib.rs` — `#[pymodule] _cogzilla` registration, `colormaps()`, `resampling_modes()`
- `src/context.rs` (+ `context/tests.rs`) — `Context`; fork-safe runtime and store ownership via `ForkSafe<T>`; `run_gil_free`, which every async wait goes through so that signals such as Ctrl-C interrupt it
- `src/store.rs` (+ `store/tests.rs`) — store construction exposed to Python
- `src/readers.rs` (+ `readers/tests.rs`) — `DatasetReader`, `CogReader`, `ZarrReader`, `StacReader`, `MosaicReader`, `Catalog`
- `src/raster.rs` (+ `raster/tests.rs`) — `RasterArray`
- `src/geobox.rs` (+ `geobox/tests.rs`) — `GeoBox`
- `src/zonal.rs` (+ `zonal/tests.rs`) — zonal statistics entrypoints
- `src/table.rs` (+ `table/tests.rs`) — tabular result types
- `src/error.rs` (+ `error/tests.rs`) — `CogzillaError` and subclasses
- `src/ffi_buffer.rs` — `Arc<RasterBuffer>` to NumPy and buffer-to-`Bytes` conversions (the `unsafe` boundary)
- `src/dlpack.rs` (+ `dlpack/tests.rs`) — `DLManagedTensor` export
- `src/arrow_ffi.rs` (+ `arrow_ffi/tests.rs`) — Arrow C Stream import and export
- `python/cogzilla/__init__.py` — public Python re-exports and fork-safety docs
- `python/cogzilla/_cogzilla.pyi` — type stubs for the native module
- `tests/*.py` — pytest suites (arrow stream, DLPack, reader statistics, coherence)

## Key types and entrypoints

- `Context` (`context.rs`) — owns the Tokio runtime, HTTP pool, and store; rebuilt lazily after `os.fork()`
- `DatasetReader` and its subclasses (`readers.rs`) — open datasets and read windows
- `RasterArray` (`raster.rs`) — raster result with zero-copy NumPy view
- `GeoBox` (`geobox.rs`) — geospatial box type
- `zonal` (`zonal.rs`) — zonal reducers over vector geometries
- `CogzillaError` and subclasses (`error.rs`) — Python exception hierarchy
- `colormaps()`, `resampling_modes()` (`lib.rs`) — enumerations exposed to Python

## Related invariants

- [Crate dependency boundaries and ratchets](../invariants/crate-boundaries.md)
- [Python exception hierarchy and core ErrorKind mapping alignment](../invariants/py-error-mapping-and-hierarchy.md)
- [Multipart zonal area union semantics across grid, native, and Zarr pipelines](../invariants/zonal-multipart-union-area.md)
- [Nodata and validity mask precision across raster, kernel, and GeoTIFF](../invariants/raster-nodata-mask-precision.md)

## Verify

```bash
cargo test -p cogzilla-py
```
