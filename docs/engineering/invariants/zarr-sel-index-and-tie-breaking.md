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

1. **`pad`/`ffill` and `backfill`/`bfill` follow array index order, not numeric order:** "Previous" means the preceding *index* in the coordinate array, not the smaller numeric label. On `[30, 20, 10]`, `pad::25` selects index `0` (`30`), not index `1` (`20`).
2. **Exact matches beat tolerance:** For `pad`/`ffill`/`backfill`, an exact coordinate hit wins even when `coord_tol` spans a full grid step.
3. **`nearest` tie-breaking prefers the larger label:** When a query falls equidistant between two coordinate labels, `nearest` must choose the larger label (#1877) rather than the first index.

## Verify

```bash
RUST_MIN_STACK=8388608 cargo test -p cogzilla-zarr --locked sel_pad_backfill
```
