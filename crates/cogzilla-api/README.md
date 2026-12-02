# cogzilla-api

TiTiler-compatible HTTP API library for [Cogzilla](https://github.com/moradology/cogzilla).

Shared by `cogzilla-server` (standalone HTTP/1.1 + HTTP/2 server), `cogzilla-lambda` (AWS Lambda API Gateway / ALB adapter), and custom Rust embedders. Exposes COG, Zarr, STAC, mosaic, OGC Tiles/WMS/WMTS, PMTiles, and OpenAPI routes over `hyper` requests, with an optional `tower-service` adapter for mounting inside `axum` or `tower` apps.

## Main Public Entry Points

- `Api` (`Api::new`, `Api::handle`, `Api::engine`) — embeddable HTTP router facade (implements `tower_service::Service` when the `tower` feature is enabled).
- `TileEngine` (`TileEngine::new`, `boot_engine`, `EngineBootConfig`, `EngineStats`) — stateful tile engine owning stores, caches, catalogs, and optional GPU/pgSTAC backends.
- `Config` & `CliOverrides` — environment-variable and CLI configuration resolution.
- `handle_request`, `handle_bytes_request`, `TileCache`, `AimdLimiter`, `openapi`.

## Installation

```sh
cargo add cogzilla-api
```

To embed inside an `axum` or `tower` service without GPU or pgSTAC dependencies:

```sh
cargo add cogzilla-api --no-default-features --features tower
```

Requires Rust **1.88+** and a Tokio runtime (`rt-multi-thread`, `time`, `io`).

## Usage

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

- `default` = `["gpu", "pgstac"]`
- `gpu` — enables `cogzilla-tiler/gpu` (`wgpu` Metal/Vulkan/DX12 acceleration).
- `pgstac` — enables `cogzilla-pgstac` dynamic pgSTAC mosaic endpoints.
- `tower` — implements `tower_service::Service<hyper::Request<B>>` for `Api`.
- Always enables `cogzilla-tiler` with `native` (`c-codecs` + `mozjpeg`) and `server-compat`, so building **requires a C compiler** (and `nasm` on x86/x86_64 for MozJPEG).

## Pre-1.0 Compatibility

`cogzilla-api` is in the `0.x` pre-1.0 release series. HTTP library types and configuration structs may change between minor `0.x` releases; pin to a minor series (for example `0.14`) when embedding.

## Links

- Documentation: https://docs.rs/cogzilla-api
- Repository: https://github.com/moradology/cogzilla
- License: [MIT](https://github.com/moradology/cogzilla/blob/main/LICENSE)
