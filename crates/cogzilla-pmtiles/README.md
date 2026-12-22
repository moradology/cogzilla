# cogzilla-pmtiles

PMTiles v3 parser, Hilbert curve tile-ID mapper, directory decoder, and archive builder for [Cogzilla](https://github.com/moradology/cogzilla).

Decodes PMTiles v3 headers, root/leaf directories, and tile payloads over arbitrary byte slices or async range-read stores without tying callers to a specific HTTP or filesystem runtime.

Parsing and in-memory archive construction require no I/O. `PmTilesStreamWriter`
uses `std::io` with a caller-supplied spill store (by default `std::fs::File`).

## Main Public Entry Points

- **Header & bounds**: `PmTilesHeader` (`parse`, `encode`, `wgs84_bounds`, `center`, `tile_within_bounds`, `point_within_bounds`), `Compression`, `TileType`, `xyz_wgs84_bounds`, `PMTILES_HEADER_LEN`, `SPECULATIVE_OPEN_BYTES`.
- **Checked tile lookup**: `PmTilesHeader::find_tile`, `PmTilesHeader::find_tile_async`, `TileDescriptor` (`range`, `compression`, `tile_type`, `decode_payload`), `LookupError`.
- **Low-level directories & codecs**: `DirEntry`, `DirLookup`, `TileLookupStep`, `parse_directory`, `parse_uncompressed_directory`, `encode_directory`, `lookup_entry`, `lookup_tile_step`, `resolve_tile`, `compress_pmtiles_bytes`, `decompress_pmtiles_bytes`.
- **Hilbert curve mapping**: `zxy_to_tile_id`, `tile_id_to_zxy`, `zoom_base_tile_id`.
- **Metadata & archive writing**: `PmTilesMetadata` (`from_compressed`, `from_json_bytes`), `TerrainEncoding`, `PmTilesBuilder`, `PmTilesError`.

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

Run `cargo add serde_json` for the metadata macro in this example.

```rust
use cogzilla_pmtiles::{
    Compression, PmTilesBuilder, PmTilesHeader, PmTilesMetadata, TerrainEncoding, TileCoord, TileType,
    tile_id_to_zxy, zxy_to_tile_id,
};

fn main() -> Result<(), cogzilla_pmtiles::PmTilesError> {
    let mut builder = PmTilesBuilder::new(TileType::Png)
        .with_internal_compression(Compression::None)
        .with_tile_compression(Compression::None)
        .with_metadata(serde_json::json!({
            "name": "demo-dem",
            "encoding": "terrarium",
        }));
    builder.add_tile(0, 0, 0, b"tile-bytes".to_vec())?;
    let archive = builder.build()?;

    let hdr = PmTilesHeader::parse(&archive)?;
    let meta_slice = &archive[hdr.json_metadata_offset as usize
        ..(hdr.json_metadata_offset + hdr.json_metadata_bytes) as usize];
    let meta = PmTilesMetadata::from_compressed(meta_slice, hdr.internal_compression)?;
    assert_eq!(meta.terrain_encoding, Some(TerrainEncoding::Terrarium));

    let tile = hdr
        .find_tile(TileCoord::new(0, 0, 0), |range| {
            Ok(&archive[range.start as usize..range.end as usize])
        })?
        .expect("tile (0, 0, 0) exists");
    let raw = &archive[tile.range().start as usize..tile.range().end as usize];
    assert_eq!(tile.decode_payload(raw, 1024)?, b"tile-bytes");

    let id = zxy_to_tile_id(4, 5, 3)?;
    assert_eq!(tile_id_to_zxy(id)?, (4, 5, 3));
    Ok(())
}
```

## Features & Toolchain Requirements

- `default` = `["c-codecs"]`
- `c-codecs` — enables C-accelerated gzip/zstd directory and tile decompression via `cogzilla-codec/c-codecs` (**requires a C compiler** on non-WASM targets).
- Disable default features (`--no-default-features`) for a 100% pure-Rust build using `flate2`, `blosc-decode`, and `brotli`.

## Pre-1.0 Compatibility

`cogzilla-pmtiles` is in the `0.x` pre-1.0 release series. Public APIs may change between minor `0.x` releases; pin to a minor series (for example `0.14`) when embedding.

## Links

- Documentation: https://docs.rs/cogzilla-pmtiles
- Repository: https://github.com/moradology/cogzilla
- License: [MIT](https://github.com/moradology/cogzilla/blob/main/LICENSE)
