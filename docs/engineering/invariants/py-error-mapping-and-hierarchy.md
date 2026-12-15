---
title: Python exception hierarchy and core ErrorKind mapping alignment
kind: invariant
crates:
  - cogzilla-py
  - cogzilla-tiler
  - cogzilla-io
  - cogzilla-zarr
paths:
  - crates/cogzilla-py/src/error.rs
  - crates/cogzilla-py/src/error/tests.rs
enforced_by:
  - crates/cogzilla-py/src/error/tests.rs::exception_hierarchy_and_tiler_error_mapping
  - crates/cogzilla-py/src/error/tests.rs::io_error_all_variants_and_nested_shared_unwrap
  - crates/cogzilla-py/src/error/tests.rs::zarr_error_all_variants_mapping
  - crates/cogzilla-py/src/error/tests.rs::tiler_error_kind_aligns_with_python_exception_mapping
  - crates/cogzilla-py/src/error/tests.rs::tms_and_catalog_error_mapping
---

# Python exception hierarchy and core `ErrorKind` mapping alignment

`cogzilla-py` translates domain errors from `cogzilla-tiler`, `cogzilla-io`, `cogzilla-zarr`, `cogzilla-tms`, and `cogzilla-catalog` into typed Python subclasses of `CogzillaError` in [crates/cogzilla-py/src/error.rs](../../../crates/cogzilla-py/src/error.rs). Adding or changing variants in core error enums can silently break Python callers catching specific subclasses.

## Invariants

1. **Recursively unwrap `Shared` singleflight errors:** `TilerError::Shared(Arc<...>)` and `IoError::Shared` (via `err.root()`) must unwrap completely before classification so cached/singleflight failures raise the same Python subclass as direct failures.
2. **Distinguish spatial `OutOfBoundsError` from missing-asset `NotFoundError`.** Missing store keys such as `/data/outside/zarr.json` map to `NotFoundError`, whether received as `ZarrError::NotFound` or forwarded as `TilerError::NotFound`. For tiler and catalog messages, require a spatial subject and a bounds phrase (`outside`, `out of bounds`, or `out of range`). Zarr uses `OutOfBounds` and `SelOutOfRange` for typed spatial errors. Only the legacy point, tile, bounding box and longitude diagnostics in `ZarrError::NotFound` also map to `OutOfBoundsError`. Never classify a key by substring alone.
3. **Preserve `ErrorKind` → Python subclass alignment across all crates:** Core `ErrorKind` maps consistently (`OutOfBounds` → `OutOfBoundsError`, `NotFound` → `NotFoundError`, `InvalidInput` → `BadRequestError`, `Unsupported` → `UnsupportedError`, `LimitExceeded` → `LimitError`, `Timeout` → `TimeoutError`, `Forbidden`/`Upstream`/`Io` → `IoError`), while keeping explicit overrides (`TilerError::Proj`/`Tms` → `BadRequestError`, `ZarrError::NotAZarrStore`/`IrregularGrid` → `CogzillaError`, `EngineIoError::UpstreamTimeout`/`RangeNotSupported` → `IoError`).

## Verify

```bash
RUST_MIN_STACK=8388608 cargo test -p cogzilla-py --locked --lib error::tests
```
