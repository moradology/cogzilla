# cogzilla-zarr

Pure-Rust Zarr v2 and v3 hierarchy, metadata, sharding, codec pipeline, georeferencing, and chunk-window reader for [Cogzilla](https://github.com/moradology/cogzilla).

Supports Zarr v2 (`.zarray`/`.zattrs`/`.zmetadata`), Zarr v3 (`zarr.json`, `sharding_indexed`, `consolidated_metadata`), multiscale pyramids, virtual reference stores (`KerchunkStore`, `IcechunkStore`), N-D `sel=` coordinate selection, and streaming temporal reductions.

## Main Public Entry Points

- `ZarrArray::open` & `ZarrArray::read_window` — high-level array handle with exact pixel-window reads and native 64-bit coordinate labels.
- `ZarrHierarchy::open`, `ArrayMeta`, `GroupView`, `MultiscalePyramid` — Zarr v2/v3 metadata and hierarchy inspection.
- `ZarrStore`, `MemoryStore`, `FsStore`, `KerchunkStore`, `IcechunkStore` — pluggable async chunk stores and virtual manifests.
- `decode_chunk_bytes`, `ShardingConfig`, `ShardIndexCache`, `SUPPORTED_CODECS` — Zarr v2/v3 codec pipeline (`blosc`, `zstd`, `zlib`, `gzip`, `lz4`, `shuffle`, `bitshuffle`, `fletcher32`, `crc32c`, `fixedscaleoffset`, `delta`, `astype`, `quantize`, `bitround`, `pcodec`, `vlen-utf8`).
- `resolve_crs`, `resolve_geo`, `ZarrGrid`, `RectilinearGrid`, `CurvilinearGrid2D`, `parse_sel_params`, `ZarrCaps`.

## Installation

```sh
cargo add cogzilla-zarr
```

For a pure-Rust build with no C compiler required (also suitable for `wasm32-unknown-unknown`):

```sh
cargo add cogzilla-zarr --no-default-features --features brotli,pcodec
```

Requires Rust **1.88+**.

## Usage

```rust
use cogzilla_zarr::{
    MemoryStore, OpenMode, SelMethod, ZarrCaps, ZarrHierarchy, ZarrNode, ZarrVersion,
    parse_sel_params,
};

let mut store = MemoryStore::new();
store.insert(
    "zarr.json",
    br#"{
        "zarr_format": 3,
        "node_type": "array",
        "shape": [4, 16, 16],
        "data_type": "float32",
        "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [1, 16, 16] } },
        "chunk_key_encoding": { "name": "default" },
        "fill_value": "NaN",
        "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
        "dimension_names": ["time", "y", "x"]
    }"#,
);

let rt = tokio::runtime::Builder::new_current_thread().build().unwrap();
let hierarchy = rt.block_on(ZarrHierarchy::open(&store)).unwrap();
assert_eq!(hierarchy.version, ZarrVersion::V3);
assert_eq!(hierarchy.open_mode, OpenMode::V3RootArray);
assert!(matches!(hierarchy.nodes.get(""), Some(ZarrNode::Array(meta)) if meta.shape == [4, 16, 16]));

let sel = parse_sel_params(&["time=nearest::2024-01-15".to_string()]).unwrap();
assert_eq!(sel[0].dim, "time");
assert_eq!(sel[0].method, SelMethod::Nearest);

let caps = ZarrCaps::default();
assert!(caps.max_chunks_per_request > 0);
```

## Features & Toolchain Requirements

- `default` = `["c-codecs", "native-io", "brotli", "pcodec"]`
- `c-codecs` — enables C-accelerated Deflate/Zstd codecs via `cogzilla-codec/c-codecs` (**requires a C compiler** on non-WASM targets).
- `native-io` — enables Tokio support for filesystem/async concurrency (disable for `wasm32`).
- `brotli` — enables Brotli decompression.
- `pcodec` — enables `pco` numerical codec support.
- Disable `c-codecs` (and `native-io` for WASM) for a 100% pure-Rust build.

## Pre-1.0 Compatibility

`cogzilla-zarr` is in the `0.x` pre-1.0 release series. Public APIs may change between minor `0.x` releases; pin to a minor series (for example `0.14`) when embedding.

## Links

- Documentation: https://docs.rs/cogzilla-zarr
- Repository: https://github.com/moradology/cogzilla
- License: [MIT](https://github.com/moradology/cogzilla/blob/main/LICENSE)
