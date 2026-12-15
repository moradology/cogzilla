---
title: Cache generation linearizability and scoped invalidation
kind: invariant
crates:
  - cogzilla-api
  - cogzilla-io
  - cogzilla-pmtiles
  - cogzilla-tiler
  - cogzilla-server
  - cogzilla-wasm
paths:
  - docs/cache-tiers.md
  - crates/cogzilla-api/src/tile_cache.rs
  - crates/cogzilla-io/src/budget/epoch_gate.rs
  - crates/cogzilla-io/src/cache.rs
  - crates/cogzilla-io/src/store.rs
  - crates/cogzilla-server/tests/http_suite/cache_generation_linearizability_oracle.rs
  - crates/cogzilla-server/tests/http_suite/scoped_invalidation_1224.rs
  - crates/cogzilla-server/tests/pmtiles_api.rs
  - crates/cogzilla-api/src/http/pgstac/bitemporal.rs
  - crates/cogzilla-tiler/src/pgstac_ops/bitemporal_ops.rs
  - crates/cogzilla-wasm/src/range_cache.rs
enforced_by:
  - crates/cogzilla-server/tests/http_suite/cache_generation_linearizability_oracle.rs::cache_generation_linearizability_412_range_and_inflight_invalidation
  - crates/cogzilla-server/tests/http_suite/scoped_invalidation_1224.rs::validatorless_uri_invalidation_preserves_unrelated_tiles_and_bounds_block_cache_1224
  - crates/cogzilla-server/tests/http_suite/scoped_invalidation_1224.rs::scoped_invalidation_drops_auto_rescale_sketches_of_the_source
  - crates/cogzilla-server/tests/http_suite/scoped_invalidation_1224.rs::overwritten_source_evicts_tile_requested_with_escaped_key
  - crates/cogzilla-server/tests/pmtiles_api.rs::pmtiles_s3_revalidation_overwrite_same_layout_updates_seen_and_unseen_tiles_and_info
  - crates/cogzilla-server/tests/pmtiles_api.rs::pmtiles_s3_revalidation_overwrite_smaller_root_only_archive
  - crates/cogzilla-server/tests/pmtiles_api.rs::pmtiles_s3_mid_ttl_if_match_412_reopens_and_updates_etag
  - crates/cogzilla-api/src/http/pgstac/bitemporal/tests.rs::temporal_tile_moved_asset_href_misses_stale_composite
  - crates/cogzilla-tiler/src/pgstac_ops/bitemporal_ops/tests.rs::temporal_window_cache_sig_distinguishes_hrefs_order_and_boundaries
  - crates/cogzilla-wasm/src/range_cache/tests.rs::retired_inflight_fetch_cannot_publish_after_128_uri_churn_2965
---

# Cache generation linearizability and scoped invalidation

For the full cache tier inventory, lookup order, and observability metrics, see [docs/cache-tiers.md](../../cache-tiers.md). This note covers the concurrency and eviction invariants across `CogStore`, `BlockCache`, and `TileCache`.

## Invariants

1. **Zero cross-block tear on `412 Precondition Failed`:** When a tile spans both a cached block from Generation A and uncached blocks whose origin Range GET returns `412` after mutation to Generation B, the server must re-read cleanly so every pixel in the response belongs to Generation B (never a Gen A + Gen B mix).
2. **Late Gen A completion must never clobber Gen B or break `If-None-Match`:** If an in-flight Gen A read already captured valid `206` bytes before a scoped invalidation and Gen B renders first, releasing Gen A to finish (`200 OK`) must never overwrite Gen B in `TileCache`. Subsequent `If-None-Match: A` must serve `200 OK` (Gen B, warm hit) and `If-None-Match: B` must serve `304 Not Modified` (warm hit).
3. **Validator-less TTL expiry stays scoped and leak-free (#1224):** Repeated TTL expirations on a validator-less HTTP source (no `ETag`/`Last-Modified`) must never evict unrelated URIs from `TileCache` and must not leak orphaned old-`dataset_id` blocks in `BlockCache`.
4. **Scoped invalidation clears every derived artifact and URL-escaped key:** Invalidating a URI must evict its cached tiles (including requests made with URL-escaped query keys), handle, CRS model, auto-rescale sketches, GPU slabs, and raw/decoded blocks without flushing unrelated URIs.
5. **Singleflight epoch gating via `cogzilla_io::EpochGate` and `SourceEpochGate` (#2618, #2965):** Singleflighting caches (`SingleflightLruCache`, Zarr, PMTiles) must share `EpochGate` in [epoch_gate.rs](../../../crates/cogzilla-io/src/budget/epoch_gate.rs) rather than rolling custom epoch locks. Preserve lock order `publish_lock (read/write) -> stripe mutex -> map shard`, keep `publish_*`/`clear_with` closures synchronous with no re-entry, never `.await` under `publish_lock`, and keep warm hits off `publish_lock`. Per-source range caches (`cogzilla-wasm`'s `CompressedRangeCache`) must use `SourceEpochGate` per-source generation handles so capacity eviction drops resident bytes without ever restoring a retired in-flight fetch's authority to publish.
6. **pgSTAC tile keys sign resolved asset hrefs (#2772):** A pgSTAC tile cache key must cover every scene's ordered, resolved asset hrefs, not only item IDs, so an item whose asset moves to another URL (even one already resident and fresh) misses the old composite. Temporal keys (`temporal_window_cache_sig`) length-prefix every field and count every list so no scene, asset, or window boundary can collide.

## PMTiles archive revalidation

1. **Same-layout & shrinking overwrites must drop stale directory offsets:** Overwriting a remote PMTiles archive (including shrinking a leaf-directory archive to a smaller root-only archive) must revalidate via `Range: bytes=0-0` on TTL expiry and drop stale leaf offsets so unseen tiles return `200`/`404` (never `416`/`502`).
2. **Mid-TTL `412` reopens the archive and refreshes validators:** An `If-Match` `412` on an unseen tile before TTL expiry must trigger `SourceChanged` reopen so `/pmtiles/info` and previously cached tiles serve the new pixels and updated `ETag`.

## Verify

```bash
RUST_MIN_STACK=8388608 cargo test -p cogzilla-api --lib --locked moved_asset_href
RUST_MIN_STACK=8388608 cargo test -p cogzilla-tiler --lib --locked temporal_window_cache_sig
RUST_MIN_STACK=8388608 cargo test -p cogzilla-server --test http_suite cache_generation_linearizability --locked
RUST_MIN_STACK=8388608 cargo test -p cogzilla-server --test http_suite scoped_invalidation --locked
RUST_MIN_STACK=8388608 cargo test -p cogzilla-server --test pmtiles_api pmtiles_s3_ --locked
```
