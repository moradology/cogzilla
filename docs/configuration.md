# Running and configuring `cogzilla`

## Building and running

```bash
cargo build --release -p cogzilla-server

./target/release/cogzilla-server \
  --bind 127.0.0.1:8080 \
  --cache-mb 1024 \
  --dataset dem=/path/to/dem.tif \
  --scene landsat=/path/to/SR_B4.TIF,/path/to/SR_B3.TIF,/path/to/SR_B2.TIF \
  --scene sar=/path/to/OPERA_VV.tif,/path/to/OPERA_VH.tif
```

| Flag | Default | Meaning |
| :--- | :--- | :--- |
| `--bind` | `127.0.0.1:8080` | Listen address. The Docker image fixes this to `0.0.0.0:8080`; remap the port with `-p`. |
| `--cache-mb` | `256` | Decoded-block cache size in MiB (Tier 1, RAM; overrides `COGZILLA_CACHE_MB`). Also sizes the Tier 1.5 compressed-in-RAM `RawBlockCache` to `cache_mb / 2` — see [cache-tiers.md](cache-tiers.md) and [the cache note](benchmarks.md#3-memory-overload-and-resource-knobs). |
| `--tile-cache-mb` | `0` | Optional encoded-tile LRU micro-cache in MiB (Tier 0, RAM; overrides `COGZILLA_TILE_CACHE_MB`; `0` keeps request-level singleflight deduplication enabled with no retention). |
| `--zarr-cache-mb` | `144` | Total Zarr byte-cache budget in MiB (overrides `COGZILLA_ZARR_CACHE_MB`): 1/9 shard indexes, the rest split evenly between raw compressed and decoded chunks (`16` + `64` + `64` MiB at the default). `0` disables Zarr chunk and shard-index retention. |
| `--pmtiles-cache-mb` | `80` | Total PMTiles byte-cache budget in MiB (overrides `COGZILLA_PMTILES_CACHE_MB`): 1/5 leaf directories, 4/5 decoded tiles (`16` + `64` MiB at the default). `0` disables both caches. |
| `--disk-cache-dir` | | Directory for persistent compressed-block cache (Tier 2, local disk/NVMe; overrides `COGZILLA_DISK_CACHE_DIR`). |
| `--disk-cache-mb` | `0` | Maximum Tier 2 disk cache size in MiB (overrides `COGZILLA_DISK_CACHE_MB`; `0` disables Tier 2). |
| `--dataset name=path` | | Pre-register a local COG, served at `/tiles/{name}/{z}/{x}/{y}`. Repeatable. |
| `--scene name=a.tif,b.tif[,c.tif]` | | Pre-register a multi-file scene (for example Landsat RGB or SAR VV+VH). Repeatable. |
| `--mosaic name=path` | | Pre-register a spatial mosaic catalog — MosaicJSON, STAC `FeatureCollection`, JSON scene array, or STAC-GeoParquet (`.parquet`/`.geoparquet`, JSON partition manifest, Hive-partitioned prefix, or Apache Iceberg `metadata.json`) — served at `/mosaic/{name}/tiles/{tms}/{z}/{x}/{y}`. Repeatable; overrides `COGZILLA_MOSAIC`. |
| `--trust-proxy-headers` | `false` | Honor `X-Forwarded-Host`, `X-Forwarded-Proto`, and `X-Forwarded-Prefix` when building absolute links in TileJSON, WMTS, WMS, OGC API, and HTML responses (overrides `COGZILLA_TRUST_PROXY_HEADERS`). Only enable behind a trusted reverse proxy that strips or overwrites client-supplied `X-Forwarded-*` headers. |
| `--public-url URL` | | Fixed public base URL (for example `https://tiles.example.com` or `https://tiles.example.com/prefix`) overriding `Host` and `X-Forwarded-*` headers in generated links (overrides `COGZILLA_PUBLIC_URL`). |
| `--disable-html-ui` | `false` | Disable all HTML UI pages (`/`, `/index.html`, `/docs`, `/api.html`, `*/map.html`, `*/viewer`, and `?f=html` representations), returning `404 Not Found` while keeping `/openapi.json`, `/healthz`, and all raster/API endpoints active (overrides `COGZILLA_DISABLE_HTML_UI`). Useful for API-only deployments or air-gapped networks without outbound CDN access. |
| `--print-config` | `false` | Print the effective server configuration (showing whether each setting came from `default`, `env`, or `flag`) plus any parse/no-op warnings on stderr, then exit. |

`--dataset`, `--scene`, and `--mosaic` are optional: the `/cog`, `/stac`, `/mosaicjson`, `/zarr`, and `/pmtiles` routes open any `url=` on demand. Precedence for settings that have both a CLI flag and an environment variable is strictly **CLI flag > environment variable > default**.

## Configuration

S3, GCS, Azure, and HTTP behavior is set through the same environment variables GDAL and the cloud SDKs use, so an existing TiTiler deployment's settings mostly carry over. Run `cogzilla-server --print-config` to inspect the active server configuration at any time.

| Variable | Purpose |
| :--- | :--- |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN` | Static or temporary credentials. |
| `AWS_PROFILE`, `AWS_SHARED_CREDENTIALS_FILE` | Credentials from a shared credentials file. |
| `AWS_CONTAINER_CREDENTIALS_RELATIVE_URI`, `AWS_CONTAINER_CREDENTIALS_FULL_URI`, `AWS_CONTAINER_AUTHORIZATION_TOKEN`, `AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE` | ECS task roles and EKS Pod Identity container credentials (reads `_FILE` when the plain token variable is unset). |
| `AWS_WEB_IDENTITY_TOKEN_FILE`, `AWS_ROLE_ARN`, `AWS_ROLE_SESSION_NAME`, `AWS_STS_REGIONAL_ENDPOINTS`, `AWS_ENDPOINT_URL_STS` | EKS IRSA web-identity credentials via STS `AssumeRoleWithWebIdentity` (with optional custom STS endpoint), cached to `Expiration` ahead of EC2 IMDSv2. |
| (none) | EC2 instance roles (IMDSv2) are picked up automatically when earlier providers are unset. Set `AWS_EC2_METADATA_DISABLED=true` to skip the instance lookup. |
| `AWS_NO_SIGN_REQUEST=YES` | Send unsigned requests, for public buckets. |
| `AWS_REQUEST_PAYER=requester` | Access requester-pays buckets. |
| `AWS_REGION`, `AWS_DEFAULT_REGION` | Default region. A bucket in another region is discovered from S3's redirect and remembered. |
| `AWS_ENDPOINT_URL`, `AWS_S3_ENDPOINT`, `AWS_HTTPS`, `AWS_VIRTUAL_HOSTING=FALSE` | S3-compatible stores (MinIO, Ceph, and so on) and path-style addressing. |
| `SSL_CERT_FILE`, `AWS_CA_BUNDLE`, `CURL_CA_BUNDLE`, `REQUESTS_CA_BUNDLE` | Additional PEM root CA bundle file(s) trusted by outbound HTTPS clients (both S3/cloud and public HTTP origins) alongside the compiled-in web roots — required for S3-compatible stores or HTTP origins signed by a private or corporate CA. Duplicate paths are loaded once; unreadable or invalid PEM files log a warning on stderr without aborting startup. |
| `GDAL_HTTP_MAX_RETRY` (or `AWS_MAX_ATTEMPTS`) | Retries for transient failures. Default 3. |
| `GDAL_HTTP_CONNECTTIMEOUT`, `GDAL_HTTP_TIMEOUT` | Connect timeout (default 10 s) and per-read timeout (default 30 s). Since 0.1.2. |
| `GDAL_HTTP_BEARER`, `GDAL_HTTP_USERPWD`, `GDAL_HTTP_HEADERS`, `GDAL_HTTP_HEADER_FILE` | Custom HTTP auth/headers for `http(s)://` origins. Only attached when `COGZILLA_ALLOWED_URL_PREFIXES` is explicitly set so credentials cannot be leaked to arbitrary hosts. |
| `COGZILLA_CACHE_MB` | Decoded-block cache size in MiB (Tier 1, RAM; default `256`; overridden by `--cache-mb`). |
| `COGZILLA_TILE_CACHE_MB` | Encoded-tile LRU micro-cache size in MiB (Tier 0, RAM; default `0`; overridden by `--tile-cache-mb`). |
| `COGZILLA_ZARR_CACHE_MB` | Total Zarr byte-cache budget in MiB (default `144`; `0` disables; overridden by `--zarr-cache-mb`). Split 1/9 shard indexes and 8/9 chunks, the chunks half raw compressed and half decoded. |
| `COGZILLA_PMTILES_CACHE_MB` | Total PMTiles byte-cache budget in MiB (default `80`; `0` disables; overridden by `--pmtiles-cache-mb`). Split 1/5 leaf directories and 4/5 decoded tiles. |
| `COGZILLA_DISK_CACHE_DIR`, `COGZILLA_DISK_CACHE_MB` | Tier 2 persistent compressed-block disk cache directory and cap in MiB (default `0` = disabled; overridden by `--disk-cache-dir` / `--disk-cache-mb`). |
| `COGZILLA_MAX_WORKING_MEM_MB` | Process-wide transient working-memory budget in MiB (`0` disables the cap / unlimited). When unset, auto-sizes from detected RAM (`AWS_LAMBDA_FUNCTION_MEMORY_SIZE`, then on Linux the tightest cgroup v2 `memory.max` / cgroup v1 `memory.limit_in_bytes` ancestor or `/proc/meminfo` `MemTotal`): `headroom = ram - (cache_mb + tile_cache_mb + zarr_cache_mb + pmtiles_cache_mb + 32 MiB)` (Tier 1.5 `RawBlockCache` at `cache_mb / 2` is deliberately uncounted and shares the remaining half of `headroom`), `floor = clamp(ram / 4, 64 MiB, 256 MiB).min(max(headroom, 32 MiB))`, `budget = clamp(headroom / 2, floor, 16 GiB)`. On non-Linux hosts (macOS / Windows) without `AWS_LAMBDA_FUNCTION_MEMORY_SIZE`, falls back to a fixed `2 GiB` (`2048 MiB`). Requests whose estimated working set exceeds the total budget fail with `413 Payload Too Large`; when concurrent requests temporarily exhaust the budget, new heavy requests fail with `503 Service Unavailable` and `Retry-After: 1`. |
| `COGZILLA_MAX_BULK_EXPORTS` | Early nonblocking concurrency bulkhead for large bbox/mosaic exports (`w × h > 1024 × 1024`, leaving `1024²` `/preview`s and `1024²` mosaics unthrottled), independent of `COGZILLA_MAX_WORKING_MEM_MB`. Nested mosaic sub-renders inherit the outer request's single permit. Defaults to `(cores / 3).clamp(2, 4)` (`0` disables the count bulkhead; positive values clamped to Tokio's semaphore limit). Excess bulk exports fail fast with `503 Service Unavailable` and `Retry-After: 1`. |
| `COGZILLA_BULK_BUF_POOL` | Maximum number of reusable large (`≥ 64 MiB`, matched within +25% size class, capped at `512 MiB` aggregate and ≤ 1/4 of `COGZILLA_MAX_WORKING_MEM_MB`) direct-into-`.npy` backing buffers retained in the process-wide LRU pool (`0` disables pooling; default `2`). Retained buffers are charged to `COGZILLA_MAX_WORKING_MEM_MB` while pooled and automatically expire after `5 s` idle. |
| `COGZILLA_MAX_COMPRESS_BYTES` | Maximum uncompressed binary HTTP response body size (e.g. `.npy`, `application/octet-stream`, uncompressed TIFF) eligible for in-memory gzip/Brotli compression (default `16 MiB`; `0` disables the cap). Text/JSON/GeoJSON/SVG/HTML responses are exempt so large GeoJSON payloads still compress; oversized binary payloads are served identity with `Vary: Accept-Encoding`. |
| `COGZILLA_MAX_BULK_COMPRESS` | Nonblocking concurrency limit for in-memory HTTP compression of `≥ 1 MiB` payloads (default `2`, minimum `1`, clamped to Tokio's semaphore limit). When all slots are busy, compression is skipped gracefully and the response is served identity without returning `503`. |
| `COGZILLA_MOSAIC` | Pre-registered spatial mosaic catalogs as comma-separated `name=path` entries (overridden by `--mosaic`). Startup catalogs are protected from HTTP `POST /mosaic/register` overwrites and `DELETE /mosaic/{name}` (`403`) unless `COGZILLA_ALLOW_OVERWRITE_STARTUP_MOSAICS=true`. |
| `COGZILLA_ALLOW_OVERWRITE_STARTUP_MOSAICS` | Set to `true` or `1` to allow HTTP `POST /mosaic/register` and `DELETE /mosaic/{name}` to overwrite or remove startup `--mosaic` / `COGZILLA_MOSAIC` catalogs (default `false`). |
| `COGZILLA_MAX_REGISTERED_MOSAIC_BYTES` | Maximum cumulative memory bytes held by dynamically registered mosaic catalogs via `POST /mosaic/register` (default `67108864` / 64 MiB; requests exceeding the cap return `507 Insufficient Storage`). |
| `COGZILLA_ADMIN_TOKEN` | Optional secret protecting `POST /admin/clear-cache`, `POST /mosaic/register`, `DELETE /mosaic/{name}`, and `POST /searches/register` (unless `COGZILLA_ALLOW_PUBLIC_SEARCH_REGISTER=true`) via `Authorization: Bearer <token>` or `X-Admin-Token: <token>` (constant-time compare; open when unset for local development — **set it on any server exposed to untrusted callers**). |
| `COGZILLA_TRUST_PROXY_HEADERS` | Honor `X-Forwarded-Host`, `X-Forwarded-Proto`, and `X-Forwarded-Prefix` when constructing absolute URLs in TileJSON, WMTS, WMS, OGC API, and HTML responses (default `false`; overridden by `--trust-proxy-headers`). Safe by default: when `false`, forged `X-Forwarded-*` headers are ignored and responses whose links depend on `Host` emit `Vary: Host`. When `true`, responses emit `Vary: Host, X-Forwarded-Host, X-Forwarded-Proto, X-Forwarded-Prefix` (merged with `Accept` / `Accept-Encoding`) so shared caches cannot be poisoned across hosts or prefixes. |
| `COGZILLA_PUBLIC_URL` | Optional fixed public base URL (for example `https://tiles.example.com` or `https://tiles.example.com/prefix`; overridden by `--public-url`). When set, all generated TileJSON, WMTS, WMS, OGC API, and viewer links use this fixed base URL regardless of request `Host` or `X-Forwarded-*` headers, and no host-based `Vary` tokens are added — ideal behind CDNs and shared proxy caches. |
| `COGZILLA_DISABLE_HTML_UI` | Set to `true` or `1` to disable all HTML UI pages (`/`, `/index.html`, `/docs`, `/api.html`, `*/map.html`, `*/viewer`, and `?f=html` representations), returning `404 Not Found` while keeping `/openapi.json`, `/healthz`, JSON landing pages (`/?f=json` / `Accept: application/json`), and all raster/API endpoints active (default `false`; overridden by `--disable-html-ui`). |
| `COGZILLA_MAX_TILESIZE` | Maximum allowed `?tilesize=` / `?tile_size=` dimension in pixels (default `2048`, clamped to `64..=4096`). |
| `COGZILLA_MAX_UPSTREAM_FETCHES` | Maximum concurrent S3/GCS/Azure/HTTP range requests **per origin** (host, or cloud bucket + endpoint; default 64). Backs off automatically on explicit throttling (`429`, `503` with `Retry-After`) or timeouts (AIMD, floor 4) without affecting unrelated origins, and recovers on clean responses. |
| `COGZILLA_MAX_UPSTREAM_ORIGINS` | Maximum number of distinct upstream origins tracked in the per-origin limiter pool before evicting the least-recently-used idle origin (default 1024). |
| `COGZILLA_UPSTREAM_PERMIT_TIMEOUT_SECS` | Maximum time in seconds to wait for a saturated origin's concurrency permit before failing with `504 Gateway Timeout` (default 30). |
| `COGZILLA_UPSTREAM_FETCH_DEADLINE_SECS` | Total wall-clock deadline in seconds for a single upstream fetch (including retries and streaming body reads), cutting off slow trickle origins with `504 Gateway Timeout` (default `max(60, GDAL_HTTP_TIMEOUT)`). |
| `COGZILLA_RANGE_GAP_KB` | Maximum byte gap (in KiB) merged when coalescing nearby remote COG block ranges into a single Range GET (default `32`, max `1024`). `32 KiB` bridges COG tile leaders and tight row gaps with ~0–5% byte overhead; any unrequested IFD blocks bridged inside a coalesced span are stashed into the Tier 1.5 compressed-in-RAM `RawBlockCache` automatically. Operators on fast in-region S3/GCS/Azure links may raise this to `64`–`256` to trade extra bytes for even fewer GETs on band-interleaved COGs. |
| `COGZILLA_RANGE_COALESCE_MS` | Cross-request remote range coalescing window in milliseconds (default `0` = off, max `25`). Set to `1` or `2` on single-node servers or HA clusters with consistent hashing / HTTP/2 stickiness to merge concurrent TMS viewport misses for adjacent blocks into 2×–8× fewer blobstore GETs. Leave at `0` behind round-robin load balancers or on ultra-low-RTT (<5 ms) local object stores where sparse arrivals would pay the window wait without coalescing. |
| `COGZILLA_ALLOWED_URL_PREFIXES` | Comma-separated prefixes that a `url=` (or STAC item, MosaicJSON document, mosaic scene, or `stac_api_url`) must start with, for example `https://copernicus-dem-30m.s3.amazonaws.com/,s3://my-bucket/public/`. Anything else, including local paths, gets `403`. `file:///path` and `file://localhost/path` are normalized to `/path` before matching. Unset by default, which allows every location the process can reach: **set it on any server exposed to the public internet.** Startup `--dataset` and `--scene` files are exempt. HTTP redirects are checked against the allowlist on every hop, so a redirect from an allowed host to a disallowed target is refused with `403`. |
| `COGZILLA_ALLOWLIST_RESOLVE_SYMLINKS` | Set to `1` or `true` to canonicalize local paths (resolving symlinks) before checking `COGZILLA_ALLOWED_URL_PREFIXES`, refusing symlinks inside an allowed directory that point outside it (default off). |
| `COGZILLA_CACHE_TTL_SECS` | Remote source cache revalidation TTL in seconds (default `5`; `0` revalidates on every request). Within the TTL, warm reads make zero upstream requests; once elapsed, origins with `ETag`/`Last-Modified` are conditionally revalidated (`If-None-Match`/`If-Modified-Since` → `304`) and validator-less origins expire. For remote Zarr stores, a changed root metadata validator (`zarr.json` / `.zmetadata` / Kerchunk manifest) bypasses cached metadata, chunks, shard indexes, geo lookups, and derived tiles, so responses never pair a new ETag with stale pixels. While the root validator is unchanged, each chunk, shard, and coordinate array is revalidated on its first use after the TTL: cached bytes are kept if the object's strong `ETag` is unchanged, and the object is read again if it was overwritten in place or has no strong `ETag`. Chunks referenced by a Kerchunk manifest are not revalidated; after overwriting them in place, update the manifest or call `POST /admin/clear-cache`. Local files are always validated via `stat(len, mtime, inode)` on open. |
| `COGZILLA_MAX_STATISTICS_FEATURES` | Maximum features accepted in a `POST /*/statistics` `FeatureCollection` or matched via `zones_url=` (default `10000`; `0` disables the count cap, while the 16 MiB body cap, `COGZILLA_MAX_ZONES_BYTES`, and per-feature window/block limits still apply). Features are evaluated in parallel. |
| `COGZILLA_MAX_ZONES_BYTES` | Maximum cumulative bytes read from an external `zones_url=` FlatGeobuf / GeoParquet file per request (default `134217728` / 128 MiB; `0` disables the byte cap). Requests exceeding the limit fail with `400` (or abort mid-stream on NDJSON). |
| `COGZILLA_MAX_BATCH_POINTS` | Maximum coordinates accepted per `POST /*/points` request (default `100000`; `0` disables the count cap). |
| `COGZILLA_MAX_BATCH_BLOCKS` | Maximum distinct raster blocks or Zarr chunks touched per batch point/profile request, enforced from metadata before reading any data (default `512`; `0` disables). |
| `COGZILLA_BODY_TIMEOUT_SECS` | Maximum time in seconds to read a `POST` request body before aborting with `408 Request Timeout` (default `30`; `0` disables the timeout). Bodies exceeding 16 MiB are rejected with `413 Content Too Large`. |
| `COGZILLA_MAX_OPEN_URIS` | Maximum cached opened-COG headers (and Zarr store hierarchies) in memory (default `4096`, LRU-evicted). |
| `COGZILLA_ZARR_MAX_CHUNKS_PER_REQUEST` | Maximum covering Zarr chunks a single `/zarr/*` request may fan out to, checked from metadata before issuing any upstream GET (default `256`). |
| `COGZILLA_ZARR_MAX_DECODED_WINDOW_BYTES` | Maximum total decoded bytes across covering Zarr chunks in a single `/zarr/*` request, checked before fetching (default `268435456` / 256 MiB). |
| `COGZILLA_ZARR_MAX_COORD_BYTES` | Maximum combined decoded bytes for 2D curvilinear `(lat, lon)` coordinate arrays (default `67108864` / 64 MiB). |
| `COGZILLA_ZARR_MAX_TIMESERIES_CHUNKS` | Maximum total unique `(tz, ty, tx)` chunks permitted for `/zarr/timeseries` (default `4096`). |
| `COGZILLA_ZARR_MAX_MANIFEST_BYTES` | Maximum Icechunk manifest payload size in bytes (default `33554432` / 32 MiB, accepted range `1024..=536870912`). |
| `COGZILLA_CACHE_CONTROL_MAX_AGE_ZARR` | Optional `/zarr/*` override for `Cache-Control: public, max-age=<N>` seconds; falls back to `COGZILLA_CACHE_CONTROL_MAX_AGE` (default `3600`; `0` emits `no-cache`). Set a lower value (e.g. `60`) for actively appended Zarr stores; `/zarr/*` ETags also fold in the store's metadata validator so revalidation after an append returns `200` with fresh bytes instead of `304`. |
| `COGZILLA_CACHE_CONTROL_MAX_AGE` | `Cache-Control: public, max-age=<N>` seconds on tile responses, `/zarr/*` raster responses (unless overridden by `COGZILLA_CACHE_CONTROL_MAX_AGE_ZARR`), and what a `GET` of a pgSTAC route finds, the list of searches apart (default `3600`; `0` emits `no-cache`). All tile responses also emit weak `ETag` (`W/"..."`) headers that support conditional `GET` with `If-None-Match` (`304 Not Modified`), but not `If-Match`, `If-Range`, or byte-range resumption through a CDN. |
| `GS_OAUTH2_ACCESS_TOKEN`, `GOOGLE_OAUTH_ACCESS_TOKEN`, `GOOGLE_APPLICATION_CREDENTIALS`, `GS_ACCESS_KEY_ID`, `GS_SECRET_ACCESS_KEY`, `GS_NO_SIGN_REQUEST`, `GS_USER_PROJECT`, `GS_ENDPOINT_URL`, `STORAGE_EMULATOR_HOST`, `GCE_METADATA_DISABLED` | Google Cloud Storage (`gs://`, `/vsigs/`) auth: static OAuth2 token, service-account JSON key exchange (RS256 JWT cached to expiry), S3-compatible HMAC keys (SigV4), or GCE/GKE/Cloud Run metadata server fallback (disable with `GCE_METADATA_DISABLED=true`); plus requester-pays project and emulator/custom endpoint override. |
| `AZURE_STORAGE_CONNECTION_STRING`, `AZURE_STORAGE_ACCOUNT`, `AZURE_STORAGE_ENDPOINT`, `AZURE_STORAGE_SAS_TOKEN`, `AZURE_STORAGE_ACCESS_KEY`, `AZURE_STORAGE_ACCESS_TOKEN`, `AZURE_CLIENT_ID`, `AZURE_NO_SIGN_REQUEST`, `AZURE_IMDS_DISABLED`, `AZURE_IMDS_ENDPOINT`, `IDENTITY_ENDPOINT`, `IDENTITY_HEADER`, `MSI_ENDPOINT`, `MSI_SECRET` | Azure Blob (`az://`, `abfs[s]://`, `/vsiaz/`) auth: portal connection string, SAS token, Bearer token, SharedKey HMAC-SHA256 signing, or Azure Managed Identity (IMDS / `MSI_ENDPOINT` / `IDENTITY_ENDPOINT`, cached to `expires_on`). Set `AZURE_IMDS_DISABLED=true` to skip the IMDS lookup. |
| `COGZILLA_GPU_POLICY` | GPU dispatch policy: `auto` (default, startup-calibrated crossover with silent CPU fallback if no hardware Metal/Vulkan adapter is found), `always` (prefer GPU when supported), or `never` (disable GPU completely). |
| `COGZILLA_GPU_INDEX` | Explicit 0-based hardware GPU adapter index (default `0`). |
| `COGZILLA_GPU_COALESCE_US`, `COGZILLA_GPU_RING_DEPTH`, `COGZILLA_GPU_MAX_QUEUED` | `GpuCoalescer` tuning: micro-batch coalesce window in µs, continuous ring-buffer depth (default 2 unified / 3 discrete), and max queued GPU jobs (default `4096`). |
| `COGZILLA_AIMD`, `COGZILLA_AIMD_TARGET_MS`, `COGZILLA_AIMD_MIN_LIMIT`, `COGZILLA_AIMD_MAX_LIMIT` | HTTP AIMD admission control (`429 Too Many Requests` overload shedding): set `COGZILLA_AIMD=off` to disable. Tracks **local server saturation** (request work/queueing time excluding upstream S3/GCS/Azure/HTTP origin I/O waits) against `COGZILLA_AIMD_TARGET_MS` (default `150` ms) so slow remote origins do not shrink concurrency while local CPUs are idle, and recovers smoothly back toward the initial limit over idle windows. Defaults: **CPU-only hosts** start at `(cores * 8).clamp(32, 256)` with floor `(cores * 4).clamp(16, 64)` (on 4 vCPUs: initial `32`, floor `16`); **GPU hosts** start at `256` with floor `32`; max concurrency ceiling defaults to `4096`. The limit applies to requests that are using the server. Tile and metadata requests that are only waiting on an origin may exceed it: up to 4× the initial limit can be in flight while the server is idle, and that extra room closes as running requests reach half the limit. `cogzilla_aimd_waiting` in `/metrics` counts the waiting ones, and `COGZILLA_AIMD_MAX_LIMIT` caps all of them. Control-plane routes (`/healthz`, `/readyz`, `/metrics`, `/stats`, `/admin/clear-cache`, `/searches`, `/searches/list`) and `OPTIONS` bypass AIMD. |
| `COGZILLA_SHUTDOWN_TIMEOUT_SECS` | Maximum seconds to wait for in-flight HTTP connections to drain on `SIGINT`/`SIGTERM` before forcing exit (default `15`). |
| `COGZILLA_GIT_SHA` | Optional git commit SHA (≥ 7 hex characters) baked into container builds and surfaced in server build metadata. |
| `RUST_LOG` | Log level, for example `info` (the default) or `cogzilla_api=debug` for per-request structured access logs (`request_id`, `method`, `path`, `status`, `dur_ms`). `5xx` failures are always logged at `warn`, and every response carries `X-Request-Id` (echoing a valid caller header or generating one). |

### Built-in safety limits

In addition to the configurable environment variables above, `cogzilla` enforces the following fixed safety caps to prevent unbounded memory or metadata fan-out:

| Limit | Value | When hit (client response / behavior) |
| :--- | :--- | :--- |
| Working-memory reserve threshold | `8 MiB` | Requests with estimated working memory `< 8 MiB` (such as standard 256×256 and 512×512 tiles) bypass `COGZILLA_MAX_WORKING_MEM_MB` admission so normal tile traffic is not shed by heavy `/bbox`, `/feature`, or `/statistics` bursts. |
| Working-memory overload retry hint | `Retry-After: 1` | Returned on `503 Service Unavailable` when concurrent requests temporarily exhaust `COGZILLA_MAX_WORKING_MEM_MB`. |
| `FeatureCollection` `/statistics` busy retries | `2` retries / feature | When a parallel feature worker hits working-memory exhaustion, parallelism is throttled and the feature is retried up to `2` times before returning `503 Service Unavailable` (`Retry-After: 1`). |
| Zarr unconsolidated hierarchy node cap | `4,096` nodes | `400 Bad Request` (`{"detail": "..."}`) during unconsolidated directory-walk discovery. |
| Zarr unconsolidated hierarchy metadata cap | `64 MiB` | `400 Bad Request` (`{"detail": "..."}`) when cumulative raw metadata during unconsolidated discovery exceeds 64 MiB. |
| Zarr implicit time-slice cap | `65,536` slices | `400 Bad Request` (`{"detail": "..."}`) when an implicit coordinate-free time axis exceeds 65,536 slices. |
| `f64` `First` mosaic working-set cap | `512 MiB` | `400 Bad Request` (`{"detail": "..."}`); reduce output width, height, or band count. |
| Mosaic / pgSTAC pixel-selection working cap | `512 MiB` | `400 Bad Request` (`{"detail": "..."}`) for pixel-selection accumulators exceeding 512 MiB. |
| Mosaic / pgSTAC held-scene buffer cap | `256 MiB` | `400 Bad Request` (`{"detail": "..."}`) for stateful selections (`median`, `percentile`, `medoid`, etc.) holding > 256 MiB of scene buffers. |
| Mosaic wide-dtype prescan scene cap | `63` additional scenes | No error; up to 63 scenes after the first (64 total, 8 concurrent opens) are probed when inferring widened output sample types (`f32`/`f64`/`u16` PNG). |
| Thread-local scratch retention trims | `8 MiB` (expression VM), `4 MiB` (focal / encoder) | No client error; thread-local scratch buffers exceeding these thresholds are dropped after the render rather than retained in TLS. |

### pgSTAC database

The `/searches` and `/collections` routes need a [pgSTAC](https://github.com/stac-utils/pgstac) database. They are off, and answer `503`, until one is configured with the same variables titiler-pgstac 2 and later read. No connection is opened until the first request that needs one, so a database that is down does not stop the server from starting or from serving `/cog` and `/stac`.

| Variable | Purpose |
| :--- | :--- |
| `DATABASE_URL` | A `postgresql://user:password@host:port/dbname` URL. Takes precedence over the variables below. |
| `PGHOST`, `PGPORT`, `PGUSER`, `PGPASSWORD`, `PGDATABASE` | The libpq variables. pgSTAC support turns on when `PGHOST` or `PGDATABASE` is set. |
| `DATABASE_URL` parameters | The URL's query, or a libpq `keyword=value` string, may carry `sslmode`, `sslrootcert`, `options`, `application_name`, `connect_timeout`, `channel_binding`, `target_session_attrs` and the keepalive settings. `options` are kept and the search path is added after them. Client certificates (`sslcert`, `sslkey`) and the other libpq parameters are not supported and are refused by name. |
| `PGSSLMODE` (or `sslmode=` in the URL) | `disable`, `prefer` (the default), `require`, `verify-ca` and `verify-full`, with libpq's meanings. `prefer` and `require` encrypt without checking the server's certificate, except that `require` checks the certificate's chain once a root certificate file is configured. `verify-ca` checks the chain; `verify-full` checks the chain and that the certificate is for the host being connected to. |
| `PGSSLROOTCERT` (or `sslrootcert=` in the URL) | PEM file of certificate authorities the chain is checked against. Without it `verify-full` uses the public web roots, which a managed database's private authority is usually not in, and `verify-ca` is refused: with no host name checked, those roots would vouch for any certificate holder. `system` means the public web roots and needs `verify-full`. |
| `DB_MAX_CONN_SIZE` | Largest number of open connections. Default 10. |
| `PGSTAC_SEARCH_PATH` | Schemas searched for pgSTAC's functions and tables. Default `pgstac,public`. |
| `TITILER_PGSTAC_CACHE_TTL`, `TITILER_PGSTAC_CACHE_MAXSIZE`, `TITILER_PGSTAC_CACHE_DISABLE` | The per-process cache of item lists and search lookups, with titiler-pgstac's names and defaults (300 seconds, 512 entries, enabled). |
| `COGZILLA_PGSTAC_LEAN` | How the items of a tile or image are listed. `auto` (the default) uses the [lean lookup](api.md#the-lean-item-lookup) on the pgSTAC release lines it has been run on (0.9 and 0.10) and pgSTAC's `geojsonsearch` on any other; `on` uses the lean lookup on every version; `off` always uses `geojsonsearch`. A request can choose for itself with `item_lookup=lean` or `item_lookup=geojsonsearch`. |
| `COGZILLA_ALLOW_PUBLIC_SEARCH_REGISTER` | Set to `true` or `1` to allow unauthenticated `POST /searches/register` even when `COGZILLA_ADMIN_TOKEN` is configured (default `false`: when `COGZILLA_ADMIN_TOKEN` is set, `POST /searches/register` requires `Authorization: Bearer <token>` or `X-Admin-Token: <token>` and returns `401` otherwise; when `COGZILLA_ADMIN_TOKEN` is unset, `POST /searches/register` is open for local development). |
| `COGZILLA_MAX_SEARCH_REGISTER_BYTES` | Maximum request body size in bytes accepted by `POST /searches/register` (default `1048576` / 1 MiB, well under the global 16 MiB POST body cap; oversized bodies return `413 Payload Too Large`). |

The database role needs to read the `pgstac` schema and execute its functions. Only `POST /searches/register` writes a row to `pgstac.searches` (and requires `COGZILLA_ADMIN_TOKEN` whenever configured, unless `COGZILLA_ALLOW_PUBLIC_SEARCH_REGISTER=true` is set; leave `COGZILLA_ADMIN_TOKEN` set on any server exposed to untrusted callers). The `/collections/{id}` mosaic routes and temporal-window queries compile their searches read-only (`pgstac.readonly = true`) and cache them in bounded process memory without inserting rows into `pgstac.searches`. For registered `/searches/{id}` routes, pgSTAC's `geojsonsearch` updates that table's use counters when invoked, so a role without write access to `pgstac.searches` needs pgSTAC's read-only mode switched on. The lean lookup reads the `items` table directly and never writes to `pgstac.searches`. Connections are opened with `max_parallel_workers_per_gather=0`: every query here is a short index lookup, and starting parallel workers costs more than the query.

Operational endpoints: `GET /` for the landing page with demo maps, `GET /healthz` for liveness, `GET /readyz` for readiness (verifies pgSTAC connectivity when configured, returning `503` if unreachable), `GET /stats` for JSON counters (including GPU and pgSTAC pool/cache telemetry), `GET /metrics` for Prometheus exposition, `POST /admin/clear-cache` to synchronously flush open-URI, block, tile, GPU slab, STAC, MosaicJSON, STAC-GeoParquet, Zarr, PMTiles, and pgSTAC TTL caches, `POST /mosaic/register` and `DELETE /mosaic/{name}` for dynamic catalog / STAC-API search registration and removal (requiring `Content-Type: application/json` on `POST` and `COGZILLA_ADMIN_TOKEN` when configured), and `GET /docs` with `GET /openapi.json` for the route list.

### High availability & consistent hashing

Behind a round-robin load balancer, `N` replicas of `cogzilla` each cache duplicate copies of the same COG blocks and split a single browser's 16-tile viewport across multiple pods. Routing requests with **consistent hashing on the `url` query parameter** turns `N` replicas into an **`N×` aggregate Tier 1 / Tier 1.5 block cache** (see [cache-tiers.md](cache-tiers.md)), preserves cross-request singleflight deduplication, and lets you safely enable `COGZILLA_RANGE_COALESCE_MS=1` (2×–8× fewer blobstore GETs on interactive TMS viewports).

For a ready-to-run two-node Docker Compose stack with NGINX consistent hashing and automatic failover, see [examples/ha-nginx/](../examples/ha-nginx/README.md).

- **NGINX:**
  ```nginx
  upstream cogzilla_pool {
      hash $arg_url consistent;
      server cogzilla-0:8080 max_fails=2 fail_timeout=5s;
      server cogzilla-1:8080 max_fails=2 fail_timeout=5s;
      keepalive 128;
  }
  ```
- **Kubernetes `ingress-nginx`:**
  ```yaml
  nginx.ingress.kubernetes.io/upstream-hash-by: "$arg_url"
  ```
- **Envoy / Istio (`DestinationRule`):** set `lb_policy: MAGLEV` (or `RING_HASH`) with `hash_policy: [{ query_parameter: { name: url } }]` (in Istio: `loadBalancer.consistentHash.httpQueryParameterName: url`).
- **HAProxy:** `balance url_param url` with `hash-type consistent` and `option httpchk GET /healthz`.
- **Single-file / global basemap skew:** if most traffic hits a single global COG rather than a multi-scene catalog, hash on a spatial super-tile key (e.g. `(url, z, floor(x/4), floor(y/4))`) or use `ingress-nginx`'s `upstream-hash-by-subset` so traffic spreads across pods while keeping 4×4 viewports local.
- **AWS ALB:** ALB does not natively hash on query parameters; enable ALB cookie stickiness to keep each browser's HTTP/2 viewport on one pod, or place a lightweight NGINX/Envoy layer in front for full cluster-wide `url` cache sharding.

Note that consistent-hash routing on the request URL (such as the `hash $arg_url consistent;` setup in [examples/ha-nginx/](../examples/ha-nginx/README.md)) does not co-locate underlying asset block cache hits across requests for pgSTAC searches, GeoParquet mosaics, or multi-asset STAC items: the hashed request URL identifies the search, mosaic, or item endpoint rather than the individual asset URLs resolved at tile time, so requests sharing underlying assets may still route to different replicas.
