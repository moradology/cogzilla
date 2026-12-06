---
title: Cache generation linearizability and scoped invalidation
kind: invariant
crates:
  - cogzilla-io
  - cogzilla-tiler
  - cogzilla-server
paths:
  - docs/cache-tiers.md
  - crates/cogzilla-server/tests/http_suite/cache_generation_linearizability_oracle.rs
  - crates/cogzilla-server/tests/http_suite/scoped_invalidation_1224.rs
enforced_by:
  - crates/cogzilla-server/tests/http_suite/cache_generation_linearizability_oracle.rs
  - crates/cogzilla-server/tests/http_suite/scoped_invalidation_1224.rs
---

# Cache generation linearizability and scoped invalidation

For the full cache tier inventory, lookup order, and observability metrics, see [docs/cache-tiers.md](../../cache-tiers.md). This note covers the concurrency invariants that are easiest to break when modifying cache keys, singleflight, or invalidation endpoints.

## Invariants

1. **Generation linearizability:** An in-flight fill that started *before* a cache invalidation must never populate the cache under a post-invalidation generation and resurrect stale bytes/metadata.
2. **Scoped invalidation completeness:** Invalidating a dataset URI must clear all derived layers for that URI (metadata/IFD, decoded/compressed blocks, encoded tiles) without evicting unrelated URIs.
3. **Key completeness:** Any request parameter that changes rendered output (band math, colormap, rescaling, nodata, resampling, algorithm params, format) must participate in the encoded-tile cache key.

## Verify

```bash
RUST_MIN_STACK=8388608 cargo test -p cogzilla-server --test http_suite cache_generation_linearizability --locked
RUST_MIN_STACK=8388608 cargo test -p cogzilla-server --test http_suite scoped_invalidation --locked
```
