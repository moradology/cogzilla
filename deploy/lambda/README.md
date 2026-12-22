# Deploying `cogzilla` on AWS Lambda

`cogzilla-lambda` runs natively on AWS Lambda (`provided.al2023`, `arm64` Graviton2) as a ~10 MiB `.zip` with ~15–25 ms cold starts, automatic binary tile encoding (`PNG`/`WebP`/`JPEG`/`f32`), and warm-container reuse of the decoded block cache, S3 TLS pool, and `/tmp` disk cache.

## Option 1: One-command deploy (no Rust, Docker, or SAM needed)

Use a configured AWS CLI with `--invoked-via-function-url` support, `jq` for environment updates and `curl` for release downloads.

```bash
# Public demo (downloads the latest arm64 release zip, creates IAM role + Function URL)
./deploy/lambda/deploy.sh --region us-west-2

# Private S3 bucket + URL allowlist (recommended for production)
./deploy/lambda/deploy.sh \
  --region us-west-2 \
  --bucket my-cogs-bucket \
  --allow-prefixes "s3://my-cogs-bucket/,https://my-cogs-bucket.s3.amazonaws.com/"
```

When it finishes, open the printed Function URL in your browser to see the interactive demo page immediately.

Updates preserve unrelated environment variables such as `AWS_REQUEST_PAYER`. The script sets the cache settings, cache-control max age and `RUST_LOG` on each deployment. Omit `--allow-prefixes` to keep an existing allowlist or pass `--allow-prefixes ""` to clear it. The script checks both public invocation permissions on every deployment and preserves IAM authentication on existing URLs.

To tear it down:

```bash
./deploy/lambda/deploy.sh --region us-west-2 --destroy
```

## Option 2: AWS SAM

Download the prebuilt arm64 zip from the [releases page](https://github.com/moradology/cogzilla/releases/latest) and deploy with [template.yaml](template.yaml):

```bash
VERSION=0.18.0
mkdir -p dist
curl -fL "https://github.com/moradology/cogzilla/releases/download/v${VERSION}/cogzilla-lambda-v${VERSION}-aarch64-unknown-linux-gnu.zip" \
  -o dist/cogzilla-lambda-aarch64.zip

sam deploy \
  --template-file deploy/lambda/template.yaml \
  --stack-name cogzilla \
  --capabilities CAPABILITY_IAM \
  --resolve-s3 \
  --parameter-overrides 'AllowedUrlPrefixes=s3://my-cogs-bucket/'
```

## Option 3: Terraform (ready-to-use module, with optional CloudFront CDN)

A complete module lives in [deploy/lambda/terraform/](terraform/) (IAM role, optional private S3 `s3:GetObject` policy, Lambda `provided.al2023` arm64, Function URL with CORS, and optional CloudFront CDN).

This checkout requires Terraform 1.5+ and AWS provider 6.28.0+ for URL-scoped invocation permissions. Automatic downloads use `curl` and track the release version and architecture. For a local `zip_path`, Terraform uses SHA-256 to detect changes to the ZIP contents at the same path.

The following example pins the released module. To use changes from this checkout, point `source` at the local module directory instead.

```hcl
module "cogzilla" {
  source = "github.com/moradology/cogzilla//deploy/lambda/terraform?ref=v0.18.0"

  cogzilla_version     = "v0.18.0"
  s3_bucket_arns       = ["arn:aws:s3:::my-cogs-bucket"]
  allowed_url_prefixes = ["s3://my-cogs-bucket/"]
  enable_cloudfront    = true # optional CDN in front of the Function URL
}

output "tile_endpoint" {
  value = coalesce(module.cogzilla.cloudfront_url, module.cogzilla.function_url)
}
```

Or run it standalone from a checkout:

```bash
cd deploy/lambda/terraform
terraform init
terraform apply \
  -var='s3_bucket_arns=["arn:aws:s3:::my-cogs-bucket"]' \
  -var='allowed_url_prefixes=["s3://my-cogs-bucket/"]' \
  -var='enable_cloudfront=true'
```

The module downloads the matching `cogzilla-lambda-v0.18.0-aarch64-unknown-linux-gnu.zip` automatically (or pass `zip_path = "/path/to/bootstrap.zip"` to use a local build). Tear down with `terraform destroy`.

When `enable_cloudfront = true`, the distribution attaches:
- A `viewer-request` CloudFront Function ([cloudfront_forwarded_headers.js](terraform/cloudfront_forwarded_headers.js)) and origin request policy that copy the viewer `Host` into `X-Forwarded-Host` and forward `X-Forwarded-Host` + `X-Forwarded-Proto` to Lambda without overriding the origin `Host` header, so, with proxy header trust enabled, TileJSON and OGC links point back to CloudFront (or any custom CNAME alias) instead of the raw Lambda Function URL.
- A cache policy that whitelists `Accept` in both the cache key and origin request, preserving content negotiation (for example, `GET /colorMaps/viridis` returning `application/json`, `image/png`, or `text/html` as separate cached variants).

## Configuration

| Env Variable | Default | Purpose |
| :--- | :--- | :--- |
| `COGZILLA_CACHE_MB` | `256` | In-memory decoded block cache (tier 1, RAM). Persists across warm invocations. |
| `COGZILLA_DISK_CACHE_MB` | `0` | Optional compressed-block cache in `/tmp` (tier 2). Set to `256` for warm-start reuse. |
| `COGZILLA_TILE_CACHE_MB` | `0` | Optional encoded-tile LRU micro-cache in RAM (`0` = singleflight dedup only). |
| `COGZILLA_ZARR_CACHE_MB` | `144` | Total Zarr byte-cache budget in MiB (`0` disables; set to `0` on COG-only Lambdas to reclaim headroom). |
| `COGZILLA_PMTILES_CACHE_MB` | `80` | Total PMTiles byte-cache budget in MiB (`0` disables; set to `0` on COG-only Lambdas to reclaim headroom). |
| `COGZILLA_ALLOWED_URL_PREFIXES` | *(open)* | Comma-separated URL prefixes (`s3://bucket/,https://...`). **Set this on public endpoints.** |
| `COGZILLA_TRUST_PROXY_HEADERS` | `false` | Honor forwarded host, scheme, and prefix for generated links. Enable only behind a proxy that replaces client-supplied forwarded headers. |
| `COGZILLA_PUBLIC_URL` | Unset | Fixed public base URL including the full path prefix. Overrides stage and forwarded headers for generated links. |
| `COGZILLA_CACHE_CONTROL_MAX_AGE` | `3600` | `Cache-Control: public, max-age=<N>` header for CloudFront/CDN caching. |
| `COGZILLA_MOSAIC` | | Optional `name=/path/to/catalog.json` pre-loaded at cold start. |

### Stage prefixes

When the public API Gateway path includes a named stage such as `/prod`, Lambda strips it for routing and restores it in generated links, including TileJSON and the OpenAPI link in `/docs`. This works with default settings. The stage takes precedence over `X-Forwarded-Prefix` even when proxy headers are trusted.

For a proxy that exposes an additional path, set the full base, for example `COGZILLA_PUBLIC_URL=https://maps.example.com/tiles/prod`. With no public stage (including `$default`, Function URLs, and custom domains that hide the stage), a trusted proxy can supply `X-Forwarded-Prefix` directly.

## Production Tips

- **Put CloudFront in front of the Function URL:** `cogzilla` emits weak `ETag` (`W/"..."`) and `Cache-Control` headers and honors conditional `GET` with `If-None-Match` (`304 Not Modified`), so CloudFront absorbs repeat map pans for pennies (note: weak ETags do not support `If-Match`, `If-Range`, or byte-range resumption through a CDN).
- **Deploy in the same AWS region as your S3 bucket:** keeps uncached S3 range GETs at ~2–5 ms instead of cross-region latency, and avoids cross-region data transfer fees.
- **Memory sizing:** Lambda allocates CPU linearly with RAM (`1,769 MiB` = 1 full vCPU, `3,008 MiB` = ~2 vCPUs). `1,769 MiB` with `COGZILLA_CACHE_MB=256` is the sweet spot for cost and tile latency.
- **Building locally for Lambda:** `RUSTFLAGS="-C target-cpu=neoverse-n1" cargo lambda build --release --arm64 --output-format zip -p cogzilla-lambda` (via [`cargo-lambda`](https://www.cargo-lambda.info/)). Prebuilt release zips already compile with `neoverse-n1` (Graviton2+ baseline: ARMv8.1 LSE atomics, CRC32, DotProd, AES) on `arm64` and `x86-64-v3` (AVX2/FMA) on `x86_64`.
