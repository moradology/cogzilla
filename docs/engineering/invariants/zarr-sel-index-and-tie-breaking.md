---
title: Zarr coordinate selection index order and nearest tie-breaking
kind: invariant
crates:
  - cogzilla-zarr
paths:
  - crates/cogzilla-zarr/src/sel.rs
  - crates/cogzilla-zarr/src/sel/tests.rs
enforced_by:
  - crates/cogzilla-zarr/src/sel/tests.rs::sel_pad_backfill_follow_index_order_and_nearest_prefers_larger_label_1877
---

# Zarr coordinate selection index order and `nearest` tie-breaking

`sel=` coordinate selection in `cogzilla-zarr` must match xarray/pandas index-order semantics on both ascending and descending coordinate axes (for example, north-to-south latitude arrays or reverse-chronological time axes).

## Invariants

1. **`pad`/`ffill` and `backfill`/`bfill` follow array index order, not numeric order:** "Previous" means the preceding *index* in the coordinate array, not the smaller numeric label. On `[30, 20, 10]`, `pad::25` selects index `0` (`30`), not index `1` (`20`), across `Int64`, `Uint64`, `f64`, and decoded CF time axes.
2. **Directional `pad`/`backfill` use exact ordered comparisons (no `coord_tol`):** On `f64` axes at large magnitude (e.g. `[1e12, 1e12 + 1.0]` at `1e12 + 0.75` or `[1e12 - 1.0, 1e12, 1e12 + 1.0]` at `1e12`), `pad`/`ffill`/`backfill`/`bfill` compare directly with `<=` / `>=` without `coord_tol` so they neither skip an exact hit nor cross to the wrong side when `coord_tol` spans a full grid step.
3. **`nearest` tie-breaking prefers the larger label — except IEEE-754 false ties:**
   - True equidistant ties pick the larger label regardless of storage order (#1877), including `Uint64` midpoints above `2^53` (`9_007_199_254_740_992` vs `...994` at `...993`, which must not round through `f64`).
   - When `(v - target).abs()` rounds equally in `f64` for two *same-side* labels (e.g. `[-1e20, 0.0, 1.0]` at `-1e19`), `nearest` must pick the strictly closer label (`0.0`), not the larger label (`1.0`).
4. **Out-of-range queries return `ZarrError::SelOutOfRange`:** Queries outside `[min, max]` must error for `pad`, `backfill`, and `nearest` on both ascending and descending axes rather than clamping to an endpoint.

## Verify

```bash
RUST_MIN_STACK=8388608 cargo test -p cogzilla-zarr --locked sel_pad_backfill
```
