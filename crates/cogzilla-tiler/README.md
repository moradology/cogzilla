# cogzilla-tiler

Core dataset reading, tile rendering, orthorectification, vector extraction, zonal statistics, and optional GPU acceleration engine for [Cogzilla](https://github.com/moradology/cogzilla).

Unifies Cloud Optimized GeoTIFFs, multi-asset COG stacks, Zarr v2/v3 cubes, STAC items, streaming scene mosaics, and PMTiles behind the `DatasetReader` trait with dual `read` (typed `(C, H, W)` `RasterBuffer`) and `render` (fused SIMD/GPU + zero-decode passthrough) execution paths.

## Main Public Entry Points

- `DatasetReader` (`read`, `render`, `point`, `try_info`, `info`) — unified async dataset interface.
- `CogReader`, `MultiCogReader`, `ZarrReader` *(feature `zarr`)*, `StacReader` / `StacMultiEpochReader` *(feature `stac`)*, `MosaicReader` / `MosaicDiffReader` *(feature `mosaic`)* — dataset readers.
- `TilerContext`, `CogStore`, `ByteStore`, `GeoBox`, `CrsModel`, `ReadOpts`, `RenderPlan`, `RenderStyle`, `EncodedOutput`, `RasterBuffer`, `RasterMask`.
- `compute_dataset_zone_stats`, `compute_dataset_polygon_stats`, `burn_zones_to_geobox` — dataset-level zonal statistics and label burning.
- `OrthoOptions`, `contours`, `ContourExtractSpec`, `march_isobands`, `polygonize_grid`, `pmtiles` *(feature `pmtiles`)*, `GpuBackend` *(feature `gpu`)*.

## Installation & Feature Configurations

### Default (full native stack)

```toml
[dependencies]
cogzilla-tiler = "0.16"
```

Enables `default = ["native", "zarr", "pmtiles", "stac", "mosaic", "zones", "zonal", "parquet", "vector", "expr-vm", "writer", "jxl-encode"]`, where `native = ["native-io", "c-codecs", "mozjpeg", "full-codecs", "vector", "expr-vm", "writer"]`.

### Slim downstream configurations

Choose the smallest feature set your application needs:

- **Slim native COG-only** (Tokio/HTTP/local I/O, pure-Rust core codecs, no Zarr/PMTiles/STAC/mosaic/GPU):

```toml
[dependencies]
cogzilla-tiler = { version = "0.16", default-features = false, features = ["native-io", "full-codecs"] }
```

  `full-codecs` supports compressed inputs and JPEG and WebP output without C codec libraries. `native-io` enables TLS through `ring`, which still requires a C compiler. Bare `--no-default-features` supports uncompressed COGs with PNG image output.

- **Minimal pure-Rust / `wasm32`-compatible core** (COG reading/rendering with caller-supplied `ByteStore`, no Tokio, no C codecs, no optional format crates):

```toml
[dependencies]
cogzilla-tiler = { version = "0.16", default-features = false }
```

  To include all pure-Rust codecs and formats without `native-io` or C codecs:

```toml
[dependencies]
cogzilla-tiler = { version = "0.16", default-features = false, features = ["full-codecs", "zarr", "pmtiles", "stac", "mosaic", "zones", "zonal", "parquet"] }
```

- **Opt-in GPU acceleration** (`wgpu` Metal/Vulkan/DX12):

```toml
[dependencies]
cogzilla-tiler = { version = "0.16", features = ["gpu"] }
```

Requires Rust **1.88+**.

## Usage

Build a tiled GeoTIFF in a `MemoryByteStore`, inspect `CogReader::try_info()`, read an 8×8 window, and render a 256×256 Web Mercator PNG tile. [Runnable source](examples/read_and_render_cog.rs)

```bash
cargo run -p cogzilla-tiler --example read_and_render_cog --locked
```

Use `try_info()` when the next operation needs WGS84 bounds. A COG with an unsupported CRS returns `TilerError::Proj`. A COG without georeferencing returns `TilerError::BadRequest`. Zarr resolves its grid during open, so unsupported CRS declarations and invalid coordinate axes can fail before a reader is returned.

```rust,no_run
use std::sync::Arc;
use cogzilla_tiler::{
    CogReader, CogStore, CrsModel, DatasetReader, GeoBox, ReadOpts, RenderPlan, TilerContext,
};

async fn demo() -> Result<(), cogzilla_tiler::TilerError> {
    let store = CogStore::new(64 * 1024 * 1024);
    let ctx = Arc::new(TilerContext::from_cog_store(store));
    let reader = CogReader::open(ctx, "https://example.com/scene.tif").await?;
    let info = reader.try_info()?;
    let geobox = GeoBox::from_bbox(info.bounds_wgs84, CrsModel::WGS84, 256, 256).unwrap();
    let buf = reader.read(&geobox, &ReadOpts::default()).await?;
    println!("read {} bands ({}x{})", buf.bands(), buf.width(), buf.height());
    let tile = reader.render(&geobox, &RenderPlan::default()).await?;
    println!("rendered {} bytes ({})", tile.bytes.len(), tile.content_type);
    Ok(())
}
```

See also the runnable examples in `crates/cogzilla-tiler/examples/` (`cog_reader`, `zarr_reader`, `stac_reader`, `mosaic_reader`).

## Features & Toolchain Requirements

- `default` = `["native", "zarr", "pmtiles", "stac", "mosaic", "zones", "zonal", "parquet", "vector", "expr-vm", "writer", "jxl-encode"]`
- `native` = `["native-io", "c-codecs", "mozjpeg", "full-codecs", "vector", "expr-vm", "writer"]`
- `c-codecs` — C-accelerated Deflate/Zstd/WebP (**requires a C compiler**).
- `mozjpeg` — MozJPEG SIMD encoder (requires a C compiler, with optional `nasm` for x86/x86_64 SIMD).
- `native-io` — Tokio/DashMap async I/O and concurrent caches (expects a Tokio `rt-multi-thread` + `time` + `net` runtime; disable for `wasm32`).
- `full-codecs` — enables all pure-Rust codecs across `cogzilla-codec`, `cogzilla-tiff`, `cogzilla-kernel`, `cogzilla-zarr`, and `parqour`.
- `zonal` enables polygon masks, dataset statistics, and zonal reducers. `zones` adds catalog-backed zone sources.
- Format features: `zarr`, `pmtiles`, `stac`, `mosaic`, `parquet`.
- `gpu` *(opt-in)* — enables `cogzilla-gpu` (`wgpu` Metal/Vulkan/DX12).

## Pre-1.0 Compatibility

`cogzilla-tiler` is in the `0.x` pre-1.0 release series. Public APIs and feature combinations may change between minor `0.x` releases; pin to a minor series (for example `0.14`) when embedding.

## Links

- Documentation: https://docs.rs/cogzilla-tiler
- Repository: https://github.com/moradology/cogzilla
- License: [MIT](https://github.com/moradology/cogzilla/blob/main/LICENSE)
