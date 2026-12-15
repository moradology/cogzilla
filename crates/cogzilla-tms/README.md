# cogzilla-tms

Zero-unsafe OGC Tile Matrix Set (TMS) 2.0 definitions, `GeoBox` target raster grids, and automatic UTM zone selection for [Cogzilla](https://github.com/moradology/cogzilla).

Provides all 13 built-in OGC TileMatrixSets (including `WebMercatorQuad`, `WorldCRS84Quad`, `WGS1984Quad`, `WorldMercatorWGS84Quad`, and polar/national grids) plus `GeoBox` pixel-grid algebra used across `cogzilla-tiler`, `cogzilla-ml`, and `cogzilla-api`.

## Main Public Entry Points

- `TmsDef::by_id`, `TmsDef::tile_at`, `TmsDef::tiles_covering_wgs84` — built-in OGC TMS lookup and tile-index math.
- `GeoBox` (`from_tms_tile`, `from_bbox`, `window`, `window_of`) — target raster grid construction and sub-windowing.
- Re-exports `CrsModel` (from `cogzilla-proj`) and `Affine2D` (from `cogzilla-raster`) at the crate root.

## Installation

```sh
cargo add cogzilla-tms
```

Requires Rust **1.88+**.

## Usage

```rust
use cogzilla_tms::{GeoBox, TmsDef};

fn main() -> Result<(), cogzilla_tms::TmsError> {
    let tms = TmsDef::by_id("WebMercatorQuad")?;
    assert_eq!(tms.tile_at(-122.4194, 37.7749, 4), Some((2, 6)));

    let gbox = GeoBox::from_tms_tile(tms, 0, 0, 0, None)?;
    assert_eq!((gbox.width, gbox.height), (256, 256));
    assert_eq!(gbox.epsg, Some(3857));
    Ok(())
}
```

## Features & Toolchain Requirements

- **No Cargo features**: pure Rust, zero-unsafe, no C dependencies.
- **No native C toolchain required**: compiles cleanly on native targets and `wasm32-unknown-unknown`.

## Pre-1.0 Compatibility

`cogzilla-tms` is in the `0.x` pre-1.0 release series. Public APIs may change between minor `0.x` releases; pin to a minor series (for example `0.14`) when embedding.

## Links

- Documentation: https://docs.rs/cogzilla-tms
- Repository: https://github.com/moradology/cogzilla
- License: [MIT](https://github.com/moradology/cogzilla/blob/main/LICENSE)
