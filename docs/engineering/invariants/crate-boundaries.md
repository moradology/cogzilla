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

## Verify

```bash
python3 scripts/check_crate_boundaries.py
```
