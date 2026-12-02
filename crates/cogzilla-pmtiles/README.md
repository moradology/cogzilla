# cogzilla-pmtiles

Pure-Rust, IO-free PMTiles v3 parser, Hilbert curve tile-ID mapper, directory decoder, and archive builder for [Cogzilla](https://github.com/moradology/cogzilla).

Decodes PMTiles v3 headers, root/leaf directories, and tile payloads over arbitrary byte slices or async range-read stores without tying callers to a specific HTTP or filesystem runtime.

## Main Public Entry Points

- `PmTilesHeader::parse`, `PmTilesHeader::find_tile`, `PmTilesHeader::find_tile_async` — header parsing and checked root/leaf directory lookup.
- `parse_directory`, `lookup_tile_step`, `TileLookupStep` — low-level directory decoding and single-step lookup state machine.
- `zxy_to_tile_id`, `tile_id_to_zxy` — Hilbert curve `(z, x, y)` ↔ `tile_id` mapping.
- `PmTilesBuilder`, `TileType`, `Compression` — in-memory PMTiles v3 archive writer.

## Installation

```sh
cargo add cogzilla-pmtiles
```

For a pure-Rust build with no C compiler required (also suitable for `wasm32-unknown-unknown`):

```sh
cargo add cogzilla-pmtiles --no-default-features
```

Requires Rust **1.88+**.

## Usage

```rust
use cogzilla_pmtiles::{
    Compression, PmTilesBuilder, PmTilesHeader, TileLookupStep, TileType,
    lookup_tile_step, parse_directory, zxy_to_tile_id,
};

let mut builder = PmTilesBuilder::new(TileType::Png)
    .with_internal_compression(Compression::None)
    .with_tile_compression(Compression::None);
builder.add_tile(0, 0, 0, b"tile-bytes".to_vec())?;
let archive = builder.build()?;

let hdr = PmTilesHeader::parse(&archive)?;
let root = parse_directory(
    &archive[hdr.root_dir_offset as usize..(hdr.root_dir_offset + hdr.root_dir_bytes) as usize],
    hdr.internal_compression,
)?;
let TileLookupStep::Tile { start, end } =
    lookup_tile_step(&hdr, &root, zxy_to_tile_id(0, 0, 0)?)?
else {
    unreachable!("tile (0, 0, 0) is in the root directory");
};
assert_eq!(&archive[start as usize..end as usize], b"tile-bytes");
# Ok::<(), cogzilla_pmtiles::PmTilesError>(())
```

## Features & Toolchain Requirements

- `default` = `["c-codecs"]`
- `c-codecs` — enables C-accelerated gzip/zstd directory and tile decompression via `cogzilla-codec/c-codecs` (**requires a C compiler** on non-WASM targets).
- Disable default features (`--no-default-features`) for a 100% pure-Rust build using `flate2`, `ruzstd`, and `brotli`.

## Pre-1.0 Compatibility

`cogzilla-pmtiles` is in the `0.x` pre-1.0 release series. Public APIs may change between minor `0.x` releases; pin to a minor series (for example `0.14`) when embedding.

## Links

- Documentation: https://docs.rs/cogzilla-pmtiles
- Repository: https://github.com/moradology/cogzilla
- License: [MIT](https://github.com/moradology/cogzilla/blob/main/LICENSE)
