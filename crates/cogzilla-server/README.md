# cogzilla-server

High-performance HTTP/1.1 + HTTP/2 dynamic COG, Zarr, STAC, mosaic, and PMTiles tile server powered by `cogzilla-api` and [Cogzilla](https://github.com/moradology/cogzilla).

Ships a ready-to-run TiTiler-compatible server binary using `mimalloc` and `hyper`, and re-exports the `cogzilla-api` library surface alongside TCP listener helpers (`serve`, `serve_listener`, `serve_listener_with_shutdown`).

## Main Entry Points

- **Binary**: `cogzilla-server` (`--bind`, `--cache-mb`, `--tile-cache-mb`, `--zarr-cache-mb`, `--pmtiles-cache-mb`, `--disk-cache-dir`, `--disk-cache-mb`, `--dataset`, `--scene`, `--mosaic`, `--public-url`, `--trust-proxy-headers`, `--disable-html-ui`, `--print-config`).
- **Library**: `serve`, `serve_listener`, `serve_listener_with_shutdown`, plus re-exports of `TileEngine`, `Config`, `CliOverrides`, `boot_engine`, and `handle_request` from `cogzilla-api`.

## Installation

Install the `cogzilla-server` binary with its locked dependency graph:

```sh
cargo install --locked cogzilla-server
```

Slim build without GPU (`wgpu`) or pgSTAC support (retains all COG/Zarr/STAC/PMTiles routes and C codecs):

```sh
cargo install --locked --no-default-features cogzilla-server
```

Or add as a library dependency:

```sh
cargo add cogzilla-server
```

Requires **Rust 1.88+** on Linux, macOS, or Windows with a C compiler (see [Features & Toolchain Requirements](#features--toolchain-requirements)).

## Usage

Verify the installed binary and inspect effective configuration without binding a port:

```sh
cogzilla-server --version
cogzilla-server --help
cogzilla-server --print-config
```

Start the tile server locally and check `/healthz`:

```sh
cogzilla-server --bind 127.0.0.1:8080 --cache-mb 256
# In another terminal:
curl http://127.0.0.1:8080/healthz
```

Library example (binding an ephemeral port with graceful shutdown):

```rust,no_run
use std::sync::Arc;
use cogzilla_server::{TileEngine, serve_listener_with_shutdown};
use tokio::net::TcpListener;

async fn run() -> Result<(), Box<dyn std::error::Error>> {
    let engine = Arc::new(TileEngine::new(64 * 1024 * 1024));
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let shutdown = async { let _ = tokio::signal::ctrl_c().await; };
    serve_listener_with_shutdown(engine, listener, shutdown).await?;
    Ok(())
}
```

## Features & Toolchain Requirements

- **MSRV**: Rust **1.88+** (`--locked` uses the published `Cargo.lock`).
- **Installed binary**: `cogzilla-server`
- `default` = `["gpu", "pgstac"]`
- `gpu` — enables `cogzilla-api/gpu` (`wgpu` Metal/Vulkan/DX12 acceleration).
- `pgstac` — enables `cogzilla-api/pgstac` dynamic pgSTAC mosaic endpoints.
- **Native build tools**: Always builds `mimalloc`, `c-codecs` (`libdeflate`, `zstd`, `libwebp`), `mozjpeg`, and `ring` TLS (even with `--no-default-features`), which **require a C compiler**. Installing `nasm` on x86/x86_64 enables MozJPEG SIMD assembly and falls back to scalar C when absent.

## Pre-1.0 Compatibility

`cogzilla-server` is in the `0.x` pre-1.0 release series. CLI flags, environment variables, and library re-exports may change between minor `0.x` releases; install with `--locked` or pin to a minor series (for example `0.14`).

## Links

- Documentation: https://docs.rs/cogzilla-server
- Repository: https://github.com/moradology/cogzilla
- License: [MIT](https://github.com/moradology/cogzilla/blob/main/LICENSE)
