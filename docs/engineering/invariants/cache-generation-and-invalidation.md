---
title: Cache generation linearizability and scoped invalidation
kind: invariant
crates:
  - cogzilla-api
  - cogzilla-io
  - cogzilla-pgstac
  - cogzilla-pmtiles
  - cogzilla-zarr
  - cogzilla-tiler
  - cogzilla-server
  - cogzilla-wasm
paths:
  - docs/cache-tiers.md
  - crates/cogzilla-api/src/engine.rs
  - crates/cogzilla-api/src/http/finalize.rs
  - crates/cogzilla-api/src/tile_cache.rs
  - crates/cogzilla-io/src/budget/epoch_gate.rs
  - crates/cogzilla-io/src/disk_cache.rs
  - crates/cogzilla-io/src/middleware/disk_cache.rs
  - crates/cogzilla-pgstac/src/lean.rs
  - crates/cogzilla-pgstac/src/lib.rs
  - crates/cogzilla-zarr/src/reader.rs
  - crates/cogzilla-zarr/src/sharding.rs
  - crates/cogzilla-zarr/src/virtual_bridge.rs
  - crates/cogzilla-tiler/src/zarr/cache/geo.rs
  - crates/cogzilla-tiler/src/zarr/kerchunk_parquet.rs
  - crates/cogzilla-tiler/src/zarr/store_adapter/adapter.rs
  - crates/cogzilla-tiler/src/zarr/store_adapter/store.rs
  - crates/cogzilla-tiler/src/zarr/store_open.rs
  - crates/cogzilla-io/src/cache.rs
  - crates/cogzilla-io/src/store.rs
  - crates/cogzilla-server/tests/http_suite/cache_generation_linearizability_oracle.rs
  - crates/cogzilla-server/tests/http_suite/scoped_invalidation_1224.rs
  - crates/cogzilla-server/tests/pmtiles_api.rs
  - crates/cogzilla-api/src/http/pgstac/bitemporal.rs
  - crates/cogzilla-tiler/src/pgstac_ops/bitemporal_ops.rs
  - crates/cogzilla-wasm/src/range_cache.rs
enforced_by:
  - crates/cogzilla-io/src/disk_cache/tests.rs::restart_sweeps_reused_pid_and_instance_but_preserves_live_sibling
  - crates/cogzilla-io/tests/bytestore_middleware.rs::disk_revalidates_unpinned_ranges_and_never_trusts_missing_validators
  - crates/cogzilla-io/tests/bytestore_middleware.rs::disk_pins_and_retires_stale_ranges_on_source_changed
  - crates/cogzilla-io/tests/bytestore_middleware.rs::disk_immutable_restart_bypass_and_ttl
  - crates/cogzilla-io/tests/bytestore_middleware.rs::disk_keeps_ranges_when_revalidation_fails_3515
  - crates/cogzilla-io/src/middleware/limiter.rs::permit_timeout_during_freshness_probe_is_an_error_3515
  - crates/cogzilla-io/src/store/tests.rs::mounted_store_probe_failure_is_not_a_change_3515
  - crates/cogzilla-tiler/src/pmtiles/io/tests.rs::failed_revalidation_retires_only_changed_or_gone_archives_3515
  - crates/cogzilla-tiler/src/pmtiles/io/tests.rs::waiters_share_a_failed_archive_revalidation_3515
  - crates/cogzilla-pgstac/src/lean/tests.rs::partition_expiry_and_invalidation_preserve_the_compiled_plan
  - crates/cogzilla-pgstac/src/lean/tests.rs::issue_2955_zero_partition_ttl_discovers_on_every_walk
  - crates/cogzilla-zarr/src/reader/tests.rs::cached_temporal_plane_never_sits_beside_newer_shard_revision_3517
  - crates/cogzilla-zarr/src/reader/tests.rs::cached_temporal_plane_tracks_every_time_shard_3517
  - crates/cogzilla-zarr/src/reader/tests.rs::unvalidated_shard_is_never_split_across_temporal_passes_3517
  - crates/cogzilla-zarr/src/virtual_bridge/tests.rs::icechunk_manifest_validator_survives_bridge_and_window_decode
  - crates/cogzilla-tiler/src/zarr/store_adapter/tests.rs::external_icechunk_reads_capture_the_target_etag
  - crates/cogzilla-tiler/src/zarr/store_open/tests.rs::local_coordinate_chunk_rewrite_updates_geo_without_metadata_change_3472
  - crates/cogzilla-tiler/src/zarr/store_open/tests.rs::local_kerchunk_rewrite_rereads_external_targets_at_the_same_offsets_3472
  - crates/cogzilla-tiler/src/zarr/kerchunk_parquet/tests.rs::parquet_refs_rewrite_rereads_external_targets_at_the_same_offsets_3472
  - crates/cogzilla-tiler/src/zarr/kerchunk_parquet/tests.rs::source_changed_and_revalidation_never_reuse_a_refs_generation_3472
  - crates/cogzilla-tiler/src/zarr/kerchunk_parquet/tests.rs::footer_eviction_invalidates_cached_external_reads_3472
  - crates/cogzilla-server/tests/http_suite/cache_generation_linearizability_oracle.rs::cache_generation_linearizability_412_range_and_inflight_invalidation
  - crates/cogzilla-server/tests/http_suite/scoped_invalidation_1224.rs::validatorless_uri_invalidation_preserves_unrelated_tiles_and_bounds_block_cache_1224
  - crates/cogzilla-server/tests/http_suite/scoped_invalidation_1224.rs::scoped_invalidation_drops_auto_rescale_sketches_of_the_source
  - crates/cogzilla-server/tests/http_suite/scoped_invalidation_1224.rs::overwritten_source_evicts_tile_requested_with_escaped_key
  - crates/cogzilla-server/tests/http_suite/scoped_invalidation_1224.rs::scoped_invalidation_keeps_multi_source_tiles_that_never_read_the_uri_3480
  - crates/cogzilla-server/tests/http_suite/scoped_invalidation_1224.rs::scoped_invalidation_only_detaches_stac_renders_that_read_the_uri_3480
  - crates/cogzilla-server/tests/http_suite/scoped_invalidation_1224.rs::scoped_invalidation_late_stac_render_cannot_replace_newer_tile_3480
  - crates/cogzilla-api/src/tile_cache/tests.rs::evict_uris_scopes_tiles_and_flights_by_their_source_uris_3480
  - crates/cogzilla-api/src/tile_cache/tests.rs::evict_for_unverified_uris_matches_source_lists_of_ready_tiles_only_3480
  - crates/cogzilla-api/src/tile_cache/tests.rs::evict_uris_matches_source_lists_of_versioned_tiles_3480
  - crates/cogzilla-api/src/http/request_helpers/tests.rs::mixed_freshness_check_keeps_tiles_of_fresh_sources_3480
  - crates/cogzilla-api/src/http/mosaic_bitemporal/tests.rs::temporal_tile_stays_cached_when_first_selection_skips_scenes_3480
  - crates/cogzilla-io/src/store/tests.rs::raw_cache_invalidation_only_fences_in_flight_blocks_of_that_source_3480
  - crates/cogzilla-io/src/store/tests.rs::invalidate_uri_reaches_mounted_scheme_store_3512
  - crates/cogzilla-io/src/store/tests.rs::clear_open_uris_reaches_every_mounted_store_3512
  - crates/cogzilla-io/src/store/tests.rs::invalidation_terminates_on_mutually_mounted_stores_3512
  - crates/cogzilla-io/src/cache/tests.rs::raw_cache_fences_fetches_per_dataset_without_tracking_retired_ones_3480
  - crates/cogzilla-io/src/cache/tests.rs::raw_cache_prunes_finished_fetches_without_losing_live_ones_3480
  - crates/cogzilla-io/src/coalescer/tests.rs::gap_stash_is_fenced_only_by_its_own_source_3480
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
5. **Singleflight epoch gating via `cogzilla_io::EpochGate` and `SourceEpochGate` (#2618, #2965):** Singleflighting caches (`SingleflightLruCache`, Zarr, PMTiles) must share `EpochGate` in [epoch_gate.rs](../../../crates/cogzilla-io/src/budget/epoch_gate.rs) rather than rolling custom epoch locks. Preserve lock order `publish_lock (read/write) -> stripe mutex -> map shard`, keep `publish_*`/`clear_with` closures synchronous with no re-entry, never `.await` under `publish_lock`, and keep warm hits off `publish_lock`. Per-source range caches (`cogzilla-wasm`'s `CompressedRangeCache` and `RawBlockCache`, keyed by `dataset_id`) must use `SourceEpochGate` per-source generation handles so capacity eviction drops resident bytes without ever restoring a retired in-flight fetch's authority to publish.
6. **pgSTAC tile keys sign resolved asset hrefs (#2772):** A pgSTAC tile cache key must cover every scene's ordered, resolved asset hrefs, not only item IDs, so an item whose asset moves to another URL (even one already resident and fresh) misses the old composite. Temporal keys (`temporal_window_cache_sig`) length-prefix every field and count every list so no scene, asset, or window boundary can collide.
7. **Invalidating one source keeps work for the others (#3480):** `RawBlockCache::evict_dataset` retires only that dataset's in-flight fetches; `clear` retires all of them. A tile outside `/cog/` survives `TileCache::evict_uris` only if its `TileKey::scoped` list, held by the in-flight slot and the ready entry, names every URI whose change could alter the bytes under its key (manifest URL, resolved assets, DEM, sidecars) and none was invalidated. An unscoped key means unknown, so any invalidation evicts the tile and detaches its render. Checking several sources evicts by the ones that changed or failed, never by one confirmed fresh. A source whose freshness is unknown evicts only ready tiles that name it and recorded no COG versions, so a route that may skip listed scenes (`first` selection) must record its reads and list them with `TileKey::scoped_with_reads`, or the skipped scenes evict its tile on every request. Once cached, such a tile depends on the COGs it read plus its other listed sources (manifest, DEM). Leave the key unscoped for `/datasets/` and `/tiles/`, for reference or virtual Zarr stores and STAC items that select a Zarr asset, and for `first`-selection catalog mosaics, which can query more scenes mid-render.
8. **Invalidation reaches mounted stores first (#3512):** `CogStore::invalidate_uri(uri, None)` invalidates the scheme or fallback store serving `uri`, and `clear_open_uris` invalidates all of them, before the `CogStore` retires its own state and bumps `invalidation_epoch`. Call into mounted stores with no map or flight lock held, and stop re-entry, since stores can be mounted on each other. `Some(id)` retirements stay local.
9. **Browser invalidation reaches the JS fetch pool (#3513):** `WasmByteStore` reports each invalidation to the installed transport so `SharedFetchPool` detaches its older fetches. See WASM item 6 in [range-coalescing.md](range-coalescing.md).

## Persistent ranges and source revisions

`DiskCachedStore` defaults to `Revalidate`. A caller pin must match the cached
revision. Without a pin, the origin must confirm the cached validator. Missing
validators require a fresh read, including for unpinned batches that return only
bytes. A successful probe pins any remaining batch misses to that revision.
A failed conditional read retires stale entries, including partial batch hits,
by generation so a newer replacement survives.

`Immutable` requires explicit opt-in. `Pinned` requires a nonempty source revision.
`BoundedStaleness` measures age from the persisted insertion time, even after a
restart. Zero TTL forces a refresh. `Bypass` leaves the disk cache untouched.
Records without an insertion timestamp are misses. Startup sweeps abandoned
temporary files before registering the new instance, including on PID reuse.

Icechunk reads must keep manifest checksums attached to the logical key through
range translation and batched window decoding. A bare resolved location omits
the checksum. Use the manifest store's conditional reads and propagate
`SourceChanged` when the external object no longer matches.

## Failed freshness checks

A failed check is not a change (#3481, #3515). `CogStore`, PMTiles archives, and
`DiskCachedStore` drop a cached copy only if the origin reports a change or
`IoError::retires_cached_source` holds (changed, `404`, `410`, `412`, `416`). After any other error
(5xx, 429, `401`/`403`, timeouts) they return the error, keep the copy, and leave its TTL
expired so the next request probes again. For COGs and PMTiles, requests queued behind the failed probe
share its error. `ByteStore::is_unchanged` implementations and wrappers must return a
failed probe as `Err`, never `Ok(false)`.

Kerchunk references carry no checksum, so cached target bytes are keyed on the
manifest's revision: the root revision for JSON, plus the refs generation for
Parquet. Every refs generation comes from one process-wide sequence, and evicting a
partition's footer advances it because the evicted validator can no longer be
compared. Rewriting a target without its manifest is not detected.

A cached temporal tile records the revision of every shard it was reduced from
(#3517). Before a window combines it with another tile, their revisions of each
shared shard must match, or the tile is reduced again. Present shards without
validators match only if one pass read both tiles. If a later pass must read such
a shard again, it starts a new snapshot and reduces every tile that uses the shard.

Local Zarr revisions cover metadata only. Never cache values derived from their
coordinate chunks.

## pgSTAC partition discovery

Compiled predicates and ordering use the [search plan identity](pgstac-search-cache-identity.md)
and the ordinary plan TTL. Partition snapshots use the effective predicate and
walk direction. Their TTL defaults to five seconds and is capped by the plan TTL.
`COGZILLA_PGSTAC_PARTITION_TTL=0` bypasses discovery and lean pixel result caching.
`PgStac::clear_partitions()` retires both caches, including in-flight loads,
while retaining compiled plans. An empty discovery result yields no runs.
Only non-time-ordered searches use the unbounded run.

## PMTiles archive revalidation

1. **Same-layout & shrinking overwrites must drop stale directory offsets:** Overwriting a remote PMTiles archive (including shrinking a leaf-directory archive to a smaller root-only archive) must revalidate via `Range: bytes=0-0` on TTL expiry and drop stale leaf offsets so unseen tiles return `200`/`404` (never `416`/`502`).
2. **Mid-TTL `412` reopens the archive and refreshes validators:** An `If-Match` `412` on an unseen tile before TTL expiry must trigger `SourceChanged` reopen so `/pmtiles/info` and previously cached tiles serve the new pixels and updated `ETag`.

## Opt-in HTTP Diagnostics & CDN Safety

1. **Per-request diagnostics are opt-in and never stored in `CachedTile`:** `COGZILLA_DIAGNOSTICS_HEADERS=1` (or `TileEngine::with_diagnostics_headers(true)`) emits request-local `X-Cogzilla-Cache` (`hit`/`follow`/`lead`/`bypass`), `Server-Timing: flight;dur=...` (when singleflight wait is nonzero, alongside the always-emitted `total;dur=...`), and leader-only `X-Cogzilla-Render` / `X-Cogzilla-GPU` on routes that supply a leader `ExecutionReceipt` (MosaicJSON and pgSTAC leaders currently emit `X-Cogzilla-Cache: lead` without render/GPU headers until per-scene mosaic receipts are wired). Followers and warm hits never fabricate render/GPU headers.
2. **No downstream CDN replay:** Whenever per-request diagnostics headers are emitted, `finalize::headers_with_diagnostics` forces `Cache-Control: no-store` (including on `304 Not Modified` responses) so shared proxies cannot replay one client's `X-Cogzilla-Cache: lead` / `X-Cogzilla-Render` headers to subsequent clients.

## Verify

```bash
RUST_MIN_STACK=8388608 cargo test -p cogzilla-io --test bytestore_middleware --locked disk_
RUST_MIN_STACK=8388608 cargo test -p cogzilla-pgstac --lib --locked partition_
RUST_MIN_STACK=8388608 cargo test -p cogzilla-zarr --lib --locked icechunk_manifest_validator
RUST_MIN_STACK=8388608 cargo test -p cogzilla-zarr --lib --locked 3517
RUST_MIN_STACK=8388608 cargo test -p cogzilla-io --lib --locked 3480
RUST_MIN_STACK=8388608 cargo test -p cogzilla-api --lib --locked moved_asset_href
RUST_MIN_STACK=8388608 cargo test -p cogzilla-api --lib --locked tile_cache
RUST_MIN_STACK=8388608 cargo test -p cogzilla-api --lib --locked 3480
RUST_MIN_STACK=8388608 cargo test -p cogzilla-tiler --lib --locked 3472
RUST_MIN_STACK=8388608 cargo test -p cogzilla-tiler --lib --locked temporal_window_cache_sig
RUST_MIN_STACK=8388608 cargo test -p cogzilla-server --test http_suite cache_generation_linearizability --locked
RUST_MIN_STACK=8388608 cargo test -p cogzilla-server --test http_suite scoped_invalidation --locked
RUST_MIN_STACK=8388608 cargo test -p cogzilla-server --test pmtiles_api pmtiles_s3_ --locked
```
