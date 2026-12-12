---
title: Crate dependency boundaries and ratchets
kind: invariant
crates:
  - cogzilla-api
  - cogzilla-tiler
  - cogzilla-server
  - cogzilla-lambda
  - cogzilla-wasm
  - cogzilla-py
paths:
  - Cargo.toml
  - scripts/crate_boundaries.json
  - scripts/check_crate_boundaries.py
  - crates/*/Cargo.toml
enforced_by:
  - scripts/check_crate_boundaries.py
  - scripts/crate_boundaries.json
---

# Crate dependency boundaries and ratchets

Cogzilla enforces its workspace layering in CI rather than by convention. Never restate the allowed edge list in prose—the machine-checked source of truth is [scripts/crate_boundaries.json](../../../scripts/crate_boundaries.json), validated against `cargo metadata` by [scripts/check_crate_boundaries.py](../../../scripts/check_crate_boundaries.py).

## When this matters

- Adding or removing any workspace dependency in `crates/*/Cargo.toml`.
- Moving shared logic between frontend crates (`cogzilla-server`, `cogzilla-lambda`, `cogzilla-wasm`, `cogzilla-py`, `cogzilla-ml`, `cogzilla-api`) and core engine crates (`cogzilla-tiler`, `cogzilla-io`, `cogzilla-raster`, etc.).
- Checking whether an existing dependency edge is an intentional permanent allowance or a ratchet slated for removal.

## Rules

1. Consult [docs/architecture.md](../../architecture.md) for the layering rationale and [scripts/crate_boundaries.json](../../../scripts/crate_boundaries.json) for the current permitted edges and ratchets.
2. If you intentionally introduce a new cross-crate edge, update [scripts/crate_boundaries.json](../../../scripts/crate_boundaries.json) in the same PR with justification—do not bypass the check.
3. If you remove a ratcheted edge, tighten the ratchet in [scripts/crate_boundaries.json](../../../scripts/crate_boundaries.json) in the same PR.

## Projection dependencies

Raster, codec and TIFF share geometry through `pure-proj-core` and
`pure-proj-sensor`. Resolve GeoKeys with `CrsModel::from_geokeys` in the
projection layer. The boundary check uses the locked Cargo tree across all
targets and features to catch direct and transitive normal dependencies on
the full `pure-proj` engine. This requires access to the private dependencies
on the first run.

## Verify

```bash
python3 scripts/check_crate_boundaries.py
```
