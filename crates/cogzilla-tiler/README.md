# cogzilla-tiler

Core dataset reading, tile rendering, orthorectification, vector extraction, zonal statistics, and optional GPU acceleration engine for [Cogzilla](https://github.com/moradology/cogzilla).

Unifies Cloud Optimized GeoTIFFs, multi-asset COG stacks, Zarr v2/v3 cubes, STAC items, streaming scene mosaics, and PMTiles behind the `DatasetReader` trait with dual `read` (typed `(C, H, W)` `RasterBuffer`) and `render` (fused SIMD/GPU + zero-decode passthrough) execution paths.

## Main Public Entry Points

- `DatasetReader` (`read`, `render`, `point`, `info`) — unified async dataset interface.
- `CogReader`, `MultiCogReader`, `ZarrReader` *(feature `zarr`)*, `StacReader` / `StacMultiEpochReader` *(feature `stac`)*, `MosaicReader` / `MosaicDiffReader` *(feature `mosaic`)* — dataset readers.
- `TilerContext`, `CogStore`, `ByteStore`, `GeoBox`, `CrsModel`, `ReadOpts`, `RenderPlan`, `RenderStyle`, `EncodedOutput`, `RasterBuffer`, `RasterMask`.
- `compute_dataset_zone_stats`, `compute_dataset_polygon_stats`, `burn_zones_to_geobox` — dataset-level zonal statistics and label burning.
- `OrthoOptions`, `contours`, `ContourExtractSpec`, `march_isobands`, `polygonize_grid`, `pmtiles` *(feature `pmtiles`)*, `GpuBackend` *(feature `gpu`)*.

## Installation

```sh
cargo add cogzilla-tiler
```

For a slim pure-Rust build (no C codecs, no MozJPEG, suitable for `wasm32-unknown-unknown` or C-free environments):

```sh
cargo add cogzilla-tiler --no-default-features --features full-codecs,zarr,pmtiles,stac,mosaic
```

To opt into native `wgpu` GPU acceleration:

```sh
cargo add cogzilla-tiler --features gpu
```

Requires Rust **1.88+**.

## Usage

```rust,no_run
use std::sync::Arc;
use cogzilla_tiler::{
    CogReader, CogStore, CrsModel, DatasetReader, GeoBox, ReadOpts, RenderPlan, TilerContext,
};

async fn demo() -> Result<(), cogzilla_tiler::TilerError> {
    let store = CogStore::new(64 * 1024 * 1024);
    let ctx = Arc::new(TilerContext::from_cog_store(store));
    let reader = CogReader::open(ctx, "https://example.com/scene.tif").await?;
    let info = reader.info();
    let geobox = GeoBox::from_bbox(info.bounds_wgs84, CrsModel::Geographic, 256, 256).unwrap();
    let buf = reader.read(&geobox, &ReadOpts::default()).await?;
    println!("read {} bands ({}x{})", buf.bands(), buf.width(), buf.height());
    let tile = reader.render(&geobox, &RenderPlan::default()).await?;
    println!("rendered {} bytes ({})", tile.bytes.len(), tile.content_type);
    Ok(())
}
```

See also the runnable examples in `crates/cogzilla-tiler/examples/` (`cog_reader`, `zarr_reader`, `stac_reader`, `mosaic_reader`).

## Features & Toolchain Requirements

- `default` = `["native", "zarr", "pmtiles", "stac", "mosaic"]`
- `native` = `["native-io", "c-codecs", "mozjpeg", "full-codecs"]`
- `c-codecs` — C-accelerated Deflate/Zstd/WebP (**requires a C compiler**).
- `mozjpeg` — MozJPEG SIMD encoder (**requires a C compiler and `nasm`** on x86/x86_64).
- `native-io` — Tokio/DashMap async I/O and concurrent caches (expects a Tokio `rt-multi-thread` + `time` + `io` runtime; disable for `wasm32`).
- `full-codecs` — enables all pure-Rust codecs across `cogzilla-codec`, `cogzilla-tiff`, `cogzilla-kernel`, `cogzilla-zarr`, and `cogzilla-parquet`.
- Format features: `zarr`, `pmtiles`, `stac`, `mosaic`, `parquet`, `server-compat`.
- `gpu` *(opt-in)* — enables `cogzilla-gpu` (`wgpu` Metal/Vulkan/DX12).

## Pre-1.0 Compatibility

`cogzilla-tiler` is in the `0.x` pre-1.0 release series. Public APIs and feature combinations may change between minor `0.x` releases; pin to a minor series (for example `0.14`) when embedding.

## Links

- Documentation: https://docs.rs/cogzilla-tiler
- Repository: https://github.com/moradology/cogzilla
- License: [MIT](https://github.com/moradology/cogzilla/blob/main/LICENSE)
