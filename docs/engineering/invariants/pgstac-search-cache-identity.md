---
title: pgSTAC search cache identity and read-only compilation
kind: invariant
crates:
  - cogzilla-pgstac
  - cogzilla-api
paths:
  - crates/cogzilla-pgstac/src/lib.rs
  - crates/cogzilla-pgstac/src/tests.rs
  - crates/cogzilla-api/src/http/pgstac/collections.rs
  - crates/cogzilla-api/src/pgstac_http/mosaic_meta.rs
enforced_by:
  - crates/cogzilla-pgstac/src/tests.rs::issue_1704_typed_search_and_item_cache_namespaces_cannot_collide
  - crates/cogzilla-pgstac/src/tests.rs::issue_1704_w2_compiled_item_cache_keys_include_where_clause_and_orderby
  - crates/cogzilla-server/tests/pgstac_api.rs::issue_1269_search_register_auth_size_limit_and_readonly_collections
---

# pgSTAC search cache identity and read-only compilation

Registered `pgstac.searches` mosaics, ephemeral compiled searches (collections/CQL2), and registered-derived searches can share identical hash strings and must never collide in item, search, or plan caches (#1704).

## Invariants

1. **Typed cache namespaces prevent cross-mode collisions (#1704):** `ItemSearchKey::Registered` and `ItemSearchKey::Compiled` (plus `ItemCacheNamespace` splitting geometry vs. pixels) must remain distinct variants so a registered mosaic and an ephemeral collection search with the same hash never share cached item lists.
2. **Compiled keys include effective SQL, not only hash (#1704):** `CompiledSearchIdentity` must include `where_clause`, `orderby`, and `canonical_json(search)` so identical hashes with different `ORDER BY` directions (`ASC` vs. `DESC`) or filters never collide. `PlanCacheKey` wraps the same `CompiledSearchIdentity`.
3. **Separate compiled and registered-derived search cache variants:** `SearchCacheKey::Compiled` and `SearchCacheKey::RegisteredDerived` are distinct variants keyed by canonical JSON of both `search` and `metadata`, preventing caller-supplied string key collisions.
4. **Ephemeral compilation never writes `pgstac.searches` (#1269):** `compile_search` sets `pgstac.readonly = true` in the transaction before `search_query`, and `register_search` returns `PgStacError::ReadOnly` (`403 Forbidden`) when readonly mode is active.

## Verify

```bash
RUST_MIN_STACK=8388608 cargo test -p cogzilla-pgstac --locked issue_1704
# DB-gated route test (silently skips if COGZILLA_TEST_DATABASE_URL is unset):
COGZILLA_TEST_DATABASE_URL=postgresql://username:password@127.0.0.1:5432/postgis \
  RUST_MIN_STACK=8388608 cargo test -p cogzilla-server --locked --test pgstac_api issue_1269
```
