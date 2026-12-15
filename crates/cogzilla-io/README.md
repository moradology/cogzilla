# cogzilla-io

Async range-read storage backends (HTTP/2, S3, GCS, Azure Blob, local `mmap`), request coalescing, adaptive AIMD concurrency limiting, and multi-tier byte/disk caching for [Cogzilla](https://github.com/moradology/cogzilla).

Powers zero-copy remote and local Cloud Optimized GeoTIFF (COG) and object-store reads across `cogzilla-tiler`, `cogzilla-catalog`, and `cogzilla-server`, with a target-portable `ByteStore` trait that also supports `wasm32`.

## Main Public Entry Points

- `ByteStore` & `MemoryByteStore` — target-portable async byte-range storage trait and in-memory implementation (`FetchByteStore` on `wasm32`).
- `CogStore` & `CogStoreBuilder` *(requires `native-io`)* — high-level COG/object store with URI allowlist enforcement, HTTP/S3/GCS/Azure + local `mmap` backends, range coalescing, and L1/L2/disk caching.
- `OpenedCog`, `OpenedCog::block_indices_for_window` — parsed COG handle and pixel-window to TIFF block-index mapping. Use `CogStore::blocks_for_window` to fetch the decoded blocks directly.
- `UrlAllowlist` — prefix-based SSRF/path allowlist (`COGZILLA_ALLOWED_URL_PREFIXES` or explicit prefixes).
- `open_cog_with_store`, `fetch_cog_blocks_with_store`, `SingleflightBlockCache`, `DiskBlockCache`.

## Installation

```sh
cargo add cogzilla-io
```

For `wasm32-unknown-unknown` or minimal target-portable builds without Tokio/reqwest:

```sh
cargo add cogzilla-io --no-default-features
```

Requires Rust **1.88+**.

## Usage

For this example, run `cargo add tokio --features rt`.

```rust
use cogzilla_io::{ByteStore, MemoryByteStore, strip_file_uri_prefix};

fn main() {
    assert_eq!(
        strip_file_uri_prefix("file:///data/scene.tif"),
        Ok(Some("/data/scene.tif"))
    );

    let store = MemoryByteStore::new();
    store.insert("mem://scene.tif", b"II*\0hello".as_slice());

    let rt = tokio::runtime::Builder::new_current_thread().build().unwrap();
    let resp = rt.block_on(store.get_range("mem://scene.tif", 4, 5)).unwrap();
    assert_eq!(&resp.bytes[..], b"hello");
}
```

## Features & Toolchain Requirements

- `default` = `["native-io", "full-codecs"]`
- `native-io` — enables Tokio, `reqwest` (rustls), `ring`, `dashmap`, and cloud-signing backends. Requires a Tokio runtime with `rt-multi-thread`, `time`, and `io` drivers enabled for `CogStore` and `DiskBlockCache`. Note: `ring` compiles C/assembly on native targets (**requires a C compiler**).
- `full-codecs` — enables `cogzilla-codec/all-pure` for all pure-Rust tile codecs.
- Disable default features (`--no-default-features`) for `wasm32` (`FetchByteStore`) or pure in-memory `ByteStore` usage.
- Call `DiskBlockCache::flush()` during graceful shutdown when using a disk cache.

## Pre-1.0 Compatibility

`cogzilla-io` is in the `0.x` pre-1.0 release series. Public APIs and builder methods may change between minor `0.x` releases; pin to a minor series (for example `0.14`) when embedding.

## Links

- Documentation: https://docs.rs/cogzilla-io
- Repository: https://github.com/moradology/cogzilla
- License: [MIT](https://github.com/moradology/cogzilla/blob/main/LICENSE)
