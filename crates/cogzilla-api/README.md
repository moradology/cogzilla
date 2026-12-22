# cogzilla-api

TiTiler-compatible HTTP API library for [Cogzilla](https://github.com/moradology/cogzilla).

Shared by `cogzilla-server` (standalone HTTP/1.1 + HTTP/2 server), `cogzilla-lambda` (AWS Lambda API Gateway / ALB adapter), and custom Rust embedders. Exposes COG, Zarr, STAC, mosaic, OGC Tiles/WMS/WMTS, PMTiles, and OpenAPI routes over `hyper` requests, with an optional `tower-service` adapter for mounting inside `axum` or `tower` apps.

## Main Public Entry Points

- `Api` (`Api::new`, `Api::handle`, `Api::engine`) — embeddable HTTP router facade (implements `tower_service::Service` when the `tower` feature is enabled).
- `TileEngine` (`TileEngine::new`, `boot_engine`, `EngineBootConfig`, `EngineStats`) — stateful tile engine owning stores, caches, catalogs, and optional GPU/pgSTAC backends.
- `Config` & `CliOverrides` — environment-variable and CLI configuration resolution.
- `handle_request`, `handle_bytes_request`, `TileCache`, `AimdLimiter`, `openapi`.

## Installation & Feature Configurations

### Default (GPU + pgSTAC)

```toml
[dependencies]
cogzilla-api = "0.18"
```

Enables `default = ["gpu", "pgstac", "avif-encode", "jxl-encode"]` (pulls in `cogzilla-tiler/gpu` and `cogzilla-pgstac`).

### Slim downstream configurations

- **Slim HTTP API** (no GPU / `wgpu`, no `pgstac` / Postgres):

```toml
[dependencies]
cogzilla-api = { version = "0.18", default-features = false }
```

- **Slim `axum` / `tower` embedder** (no GPU, no `pgstac`, enables `tower_service::Service` on `Api`):

```toml
[dependencies]
cogzilla-api = { version = "0.18", default-features = false, features = ["tower"] }
```

Requires Rust **1.88+** and a Tokio runtime (`rt`, `time`, `net`).

Multiple `Api` / `TileEngine` instances can be embedded in the same process with independent per-engine request and administration policies (`TileEngine::with_admin_token`, `with_disable_html_ui`, `with_trust_proxy_headers`, `with_public_url`).

## Usage

Mount two independent `Api` instances in Axum routers. The example sends in-process requests to `/healthz`, checks each router’s HTML policy, and renders a PNG through the tile route using a temporary local GeoTIFF. [Runnable source](examples/embedded_axum.rs)

```bash
cargo run -p cogzilla-api --example embedded_axum --locked
```

The example forwards Axum requests to `Api::handle` with the default features. With the optional `tower` feature enabled, mount the same instance directly with `let app: axum::Router = axum::Router::new().fallback_service(api);`.

```rust
use std::sync::Arc;
use cogzilla_api::{Api, TileEngine};
use http_body_util::Empty;
use bytes::Bytes;

let engine = Arc::new(TileEngine::new(16 * 1024 * 1024));
let api = Api::new(engine);

let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
let req = hyper::Request::builder()
    .uri("/healthz")
    .body(Empty::<Bytes>::new())
    .unwrap();
let resp = rt.block_on(api.handle(req));
assert_eq!(resp.status(), hyper::StatusCode::OK);
```

## Features & Toolchain Requirements

- `default` = `["gpu", "pgstac", "avif-encode", "jxl-encode"]`
- `gpu` — enables `cogzilla-tiler/gpu` (`wgpu` Metal/Vulkan/DX12 acceleration).
- `pgstac` — enables `cogzilla-pgstac` dynamic pgSTAC mosaic endpoints.
- `tower` — implements `tower_service::Service<hyper::Request<B>>` for `Api`.
- Always enables `cogzilla-tiler` with `native` (`c-codecs` + `mozjpeg`) and the `zarr`, `pmtiles` and `mosaic` features, so building **requires a C compiler**. On x86/x86_64, optional `nasm` enables MozJPEG SIMD assembly. MozJPEG falls back to scalar C when it is absent.

## Pre-1.0 Compatibility

`cogzilla-api` is in the `0.x` pre-1.0 release series. HTTP library types and configuration structs may change between minor `0.x` releases; pin to a minor series (for example `0.16`) when embedding.

## Links

- Documentation: https://docs.rs/cogzilla-api
- Repository: https://github.com/moradology/cogzilla
- License: [MIT](https://github.com/moradology/cogzilla/blob/main/LICENSE)
