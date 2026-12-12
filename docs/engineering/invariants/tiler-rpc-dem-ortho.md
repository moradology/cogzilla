---
title: RPC and DEM-assisted orthorectification precedence, security, and cache invalidation
kind: invariant
crates:
  - cogzilla-tiler
  - cogzilla-server
paths:
  - crates/cogzilla-tiler/src/ortho.rs
  - crates/cogzilla-tiler/src/ortho/tests.rs
  - crates/cogzilla-server/tests/rpc_dem_ortho_787.rs
enforced_by:
  - crates/cogzilla-server/tests/rpc_dem_ortho_787.rs::dual_georef_prefers_geotransform_unless_rpc_true
  - crates/cogzilla-server/tests/rpc_dem_ortho_787.rs::degenerate_zero_scale_rpc_returns_400_and_validate_warns
  - crates/cogzilla-server/tests/rpc_dem_ortho_787.rs::dem_url_enforces_allowed_url_prefixes_403
  - crates/cogzilla-server/tests/rpc_dem_ortho_787.rs::cog_and_mosaic_tiles_with_local_dem_url_invalidate_tile_cache_on_replace_1303
  - crates/cogzilla-server/tests/rpc_dem_ortho_787.rs::cog_tiles_with_http_dem_url_revalidates_after_ttl_and_busts_tile_cache_1303
  - crates/cogzilla-server/tests/rpc_dem_ortho_787.rs::live_dem_assisted_ortho_slope_and_steep_relief_subdivision
  - crates/cogzilla-tiler/src/ortho/tests.rs::rpc_ortho_render_preserves_asymmetric_pixel_orientation
---

# RPC and DEM-assisted orthorectification precedence, security, and cache invalidation

On-the-fly RPC orthorectification (TIFF tag `50844`, `GDAL_METADATA` tag `42112`, STAC `rpc` properties, `.rpb` sidecars, and `dem_url=`) spans `cogzilla-tiler/src/ortho.rs`, `UrlAllowlist`, and `TileCache` (#787, #1303).

## Invariants

1. **GeoTransform beats RPC unless explicitly opted in:** When a COG carries both a GeoTransform and RPC coefficients, the GeoTransform must be used unless `rpc=true` (or explicit ortho options) is requested.
2. **`dem_url=` must enforce `COGZILLA_ALLOWED_URL_PREFIXES`:** A disallowed `dem_url=` must return `403 Forbidden`; never bypass `UrlAllowlist` on secondary DEM fetches.
3. **DEM mutation must bust ortho `TileCache` entries (#1303):** Replacing a local `dem_url` file or mutating an HTTP `dem_url` after TTL expiry must invalidate cached ortho tiles across both `/cog` and `/mosaic` routes.
4. **Reject degenerate RPCs cleanly:** Zero-scale or singular RPC coefficients must return `400 Bad Request` (never `NaN`/panic) and surface a warning on `/validate`.
5. **Preserve orientation and steep-relief accuracy:** DEM-assisted ortho must preserve asymmetric pixel orientation and subdivide steep-relief cells rather than linearizing across large elevation changes.

## Verify

```bash
RUST_MIN_STACK=8388608 cargo test -p cogzilla-tiler --locked --lib ortho::tests
RUST_MIN_STACK=8388608 cargo test -p cogzilla-server --locked --test rpc_dem_ortho_787
```
