# cogzilla-ml

Standalone, zero-unsafe Rust GeoAI CLI and library for cloud-native satellite ML chip extraction, tensor export, and prediction stitching, powered by [Cogzilla](https://github.com/moradology/cogzilla).

Extracts aligned multi-modal raster chips directly from remote COGs, Zarr stores, STAC items, and STAC-GeoParquet catalogs into 64-byte-aligned SafeTensors, streaming WebDataset `.tar` shards, or GeoTIFFs without GDAL or Python runtime overhead.

## CLI Subcommands

- `cogzilla-ml inspect` — inspect remote or local COG, Zarr, STAC Item, or STAC-GeoParquet datasets.
- `cogzilla-ml sample` — generate Morton-ordered `GeoBox` patch manifests (GeoParquet v1.1 or JSONL).
- `cogzilla-ml chip` — extract aligned multi-modal ML chips to WebDataset `.tar`, SafeTensors, or GeoTIFF.
- `cogzilla-ml pipe` — stream zero-disk WebDataset `.tar` chips straight to `stdout`.
- `cogzilla-ml stats` — compute streaming Welford per-channel normalization stats and label class weights.
- `cogzilla-ml stitch` — stitch overlapping prediction patches into a COG or vectorized GeoParquet/GeoJSON.

## Main Library Entry Points

- `tensor` (`encode_safetensors`, `decode_safetensors`, `SafeTensorDtype`, `TensorEntry`, `TarWriter`) — zero-unsafe 64-byte-aligned SafeTensors and POSIX UStar/PAX `.tar` framing.
- `morton` (`morton2d`, `patch_morton_key`, `SplitMix64`, `parse_shard_spec`, `belongs_to_shard`) — spatial locality ordering and deterministic sharding.
- `inspect`, `sample`, `chip`, `stats`, `stitch`, `manifest`, `recipe`, `zones_loader`, `MlError`.

## Installation

Install the `cogzilla-ml` binary with its locked dependency graph:

```sh
cargo install --locked cogzilla-ml
```

Slim build with pure-Rust codecs (drops `c-codecs` and `mozjpeg`/`nasm`; still requires a C compiler for `ring` TLS):

```sh
cargo install --locked --no-default-features cogzilla-ml
```

With opt-in `wgpu` GPU acceleration:

```sh
cargo install --locked --features gpu cogzilla-ml
```

Or add as a library dependency:

```sh
cargo add cogzilla-ml
```

Requires **Rust 1.88+** on Linux, macOS, or Windows with a C compiler (see [Features & Toolchain Requirements](#features--toolchain-requirements)).

## Usage

Verify the installed binary and inspect a local or remote raster:

```sh
cogzilla-ml --version
cogzilla-ml --help
cogzilla-ml inspect https://example.com/scene.tif --json
```

Library example (SafeTensors framing and Morton spatial ordering):

```rust
use std::collections::BTreeMap;
use cogzilla_ml::morton::{morton2d, parse_shard_spec};
use cogzilla_ml::tensor::{SafeTensorDtype, TensorEntry, decode_safetensors, encode_safetensors};

let key = morton2d(3, 5);
assert!(key > 0);
assert_eq!(parse_shard_spec("0/4").unwrap(), (0, 4));

let payload: [f32; 4] = [1.0, 2.0, 3.0, 4.0];
let bytes: Vec<u8> = payload.iter().flat_map(|v| v.to_le_bytes()).collect();
let encoded = encode_safetensors(
    &[TensorEntry {
        name: "image",
        dtype: SafeTensorDtype::F32,
        shape: &[1, 2, 2],
        data: &bytes,
    }],
    &BTreeMap::new(),
)?;
let decoded = decode_safetensors(&encoded)?;
assert_eq!(decoded.tensors["image"].1, vec![1, 2, 2]);
# Ok::<(), cogzilla_ml::tensor::TensorError>(())
```

## Features & Toolchain Requirements

- **MSRV**: Rust **1.88+** (`--locked` uses the published `Cargo.lock`).
- **Installed binary**: `cogzilla-ml`
- `default` = `["c-codecs", "mozjpeg"]`
- `c-codecs` — enables C-accelerated Deflate/Zstd/WebP via `cogzilla-tiler/c-codecs` (**requires a C compiler**).
- `mozjpeg` — enables MozJPEG SIMD encoding via `cogzilla-tiler/mozjpeg` (**requires a C compiler**; installing `nasm` on x86/x86_64 enables SIMD assembly and falls back to scalar C when absent).
- `gpu` *(opt-in)* — enables `cogzilla-tiler/gpu` (`wgpu` Metal/Vulkan/DX12 acceleration).
- `--no-default-features` — uses pure-Rust Deflate/Zstd/WebP/JPEG codecs (`cogzilla-tiler/full-codecs`) and requires no `nasm` or C codec libraries, though `ring` TLS still requires a C compiler.

## Pre-1.0 Compatibility

`cogzilla-ml` is in the `0.x` pre-1.0 release series. CLI flags and library modules may change between minor `0.x` releases; install with `--locked` or pin to a minor series (for example `0.14`).

## Links

- Documentation: https://docs.rs/cogzilla-ml
- Repository: https://github.com/moradology/cogzilla
- License: [MIT](https://github.com/moradology/cogzilla/blob/main/LICENSE)
