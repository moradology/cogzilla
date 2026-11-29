# High-Availability `cogzilla` with NGINX Consistent Hashing

A minimal two-node `cogzilla` cluster behind NGINX using **Ketama consistent hashing (`hash $cogzilla_hash_key consistent;`)** on the `url` query parameter.

## Why consistent hashing?

Behind a round-robin load balancer, `N` replicas cache duplicate copies of the same COG/Zarr blocks and split a browser's 16-tile viewport across multiple nodes. Consistent hashing on `?url=` gives you:

- **`N×` aggregate L1/L2 block cache** (two `512 MiB` nodes act as a `1 GiB` distributed cache).
- **Cluster-wide singleflight deduplication** (no duplicate cold header/block/chunk fetches across replicas).
- **Safe `COGZILLA_RANGE_COALESCE_MS=1`** (concurrent viewport tiles for the same dataset land on the same replica, merging adjacent blobstore range GETs `2×–8×`).
- **Automatic failover**: if a node goes down, NGINX retries immediately on the surviving node (`proxy_next_upstream`) and only remaps that node's keys.

## Quick start

```bash
cd examples/ha-nginx
docker compose up -d
```

To run against a locally built image from this repository instead of GHCR:

```bash
docker build -t cogzilla:local ../..
COGZILLA_IMAGE=cogzilla:local docker compose up -d
```

## Verify consistent hashing & failover

1. **Same dataset `url=` always hits the same backend** (check `X-Cogzilla-Upstream`):

   ```bash
   for x in 10 11 12 13; do
     curl -sI "http://localhost:8080/cog/info?url=https://example.com/scene-a.tif&probe=$x" \
       | grep -i x-cogzilla-upstream
   done
   ```

   All four requests return the **exact same upstream IP**. Try a second dataset URL (`scene-b.tif`, `scene-c.tif`, ...) and you will see keys spread across both replicas.

2. **Zero-downtime failover** — stop one replica and repeat:

   ```bash
   docker compose stop cogzilla-1
   curl -sI "http://localhost:8080/healthz" | grep -iE "HTTP/|x-cogzilla-upstream"
   docker compose start cogzilla-1
   ```

## Configuration

Override defaults with environment variables or a local `.env` file:

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `COGZILLA_IMAGE` | `ghcr.io/moradology/cogzilla:0.14.0` | `cogzilla` container image |
| `NGINX_PORT` | `8080` | Host port exposed by NGINX |
| `COGZILLA_CACHE_MB` | `512` | Per-node decoded + L2 compressed block cache (MiB) |
| `COGZILLA_TILE_CACHE_MB` | `128` | Per-node encoded HTTP tile cache (MiB) |
| `COGZILLA_RANGE_COALESCE_MS` | `1` | Cross-request range coalescing window (ms) |
| `COGZILLA_RANGE_GAP_KB` | `32` | Max gap bridged between adjacent byte ranges (KiB) |
| `COGZILLA_ALLOWED_URL_PREFIXES` | *(empty)* | **Set in production** to restrict allowed `url=` prefixes |

## Live public demo tracking `main` (Watchtower + Tailscale Funnel)

To run a self-updating public demo that tracks `ghcr.io/moradology/cogzilla:main` with zero-downtime rolling restarts and an SSRF-safe `COGZILLA_ALLOWED_URL_PREFIXES` allowlist covering all built-in public demo buckets:

```bash
cd examples/ha-nginx
docker compose -f docker-compose.yml -f docker-compose.live-demo.yml up -d
```

Watchtower polls GHCR every 5 minutes (`WATCHTOWER_INTERVAL_SECS=300`) and performs a rolling restart of `cogzilla-1` then `cogzilla-2` whenever `main` publishes a new image.

To publish it as a zero-cost HTTPS endpoint via **Tailscale Funnel**:

```bash
tailscale funnel --bg 8080
```

## Scaling beyond 2 nodes

Add `cogzilla-3` (reusing `<<: *cogzilla-common`) in `docker-compose.yml` and add `server cogzilla-3:8080 max_fails=2 fail_timeout=10s;` to `upstream cogzilla_pool` in `nginx.conf`. For single hot-key basemaps that saturate one replica, see the spatial-sharding recipe in [docs/configuration.md](../../docs/configuration.md#high-availability--consistent-hashing).
