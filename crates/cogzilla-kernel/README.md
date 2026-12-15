# cogzilla-kernel

SIMD raster resampling, band-math expression VM, colormaps, DEM terrain algorithms, SAR filters, and fast image/numeric tile encoders for [Cogzilla](https://github.com/moradology/cogzilla).

Serves as Cogzilla's format-agnostic CPU render core: anything that produces decoded raster blocks (`BandData` / `DecodedBand` via `BandSource`, or in-memory `f32` arrays) can be resampled, styled, and encoded here.

## Main Public Entry Points

- **In-memory array rendering & numeric encoding**: `render_f32_array`, `render_f32_array_to_size`, `encode_f32_array`, `ArrayEncoding` (`RawF32`, `RawF64`, `NpyF32`, `NpyF64`).
- **Tile renderers over `BandSource`**: `render_single_band`, `render_rgb_bands`, `render_sar_rgb`, `render_lupton_rgb`.
- **Band-math expression VM & spectral indices**: `Program`, `PointwiseProgram`, `SpatialProgram`, `SpatialOp`, `render_expr_vm`, `point_expr`, `SpectralExpr`, `render_bandmath` (`render_bandmath1`..`render_bandmath4`).
- **DEM terrain, horizons & SAR filters**: `render_terrain_tile`, `render_dem_algorithm`, `eval_horizon_plane`, `eval_shaded_relief_horizon_plane`, `render_speckle_tile`, `render_complex_tile`, `render_complex_coherence_tile`.
- **Styling, colormaps & output formats**: `SingleBandStyle`, `RgbStyle`, `ResampleMode`, `OutputFormat`, `ColormapName`, `ColormapLut`, `CustomColormap`, `ColorFormula`, `pixel_selection::Selection`.
- **Raster-to-vector & MVT encoding**: `vector::NodeGrid::contours`, `vector::NodeGrid::isobands`, `vector::CellGrid::polygonize`, `vector::mvt::encode_tile`.

## Installation

```sh
cargo add cogzilla-kernel
```

For a pure-Rust build without C codecs or MozJPEG (suitable for `wasm32-unknown-unknown` or environments without `cc`/`nasm`):

```sh
cargo add cogzilla-kernel --no-default-features --features full-codecs,expr-vm,vector
```

Requires Rust **1.88+**.

## Usage

```rust
use cogzilla_kernel::{ColormapName, SingleBandStyle, render_f32_array};

let (width, height) = (64, 32);
let data: Vec<f32> = (0..(width * height))
    .map(|i| (i % width) as f32)
    .collect();
let style = SingleBandStyle::default()
    .rescale(0.0, 63.0)
    .colormap(ColormapName::Viridis);
let png = render_f32_array(&data, width, height, &style)?;
assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
# Ok::<(), Box<dyn std::error::Error>>(())
```

## Features & Toolchain Requirements

- `default` = `["c-codecs", "mozjpeg", "full-codecs", "jpeg-encode", "webp-encode", "avif-encode", "jxl-encode", "vector", "expr-vm"]`
- `c-codecs` — C-accelerated `libdeflater` and `libwebp-sys` (**requires a C compiler**).
- `mozjpeg` — MozJPEG SIMD encoder (requires a C compiler, with optional `nasm` for x86/x86_64 SIMD).
- `expr-vm` enables `Program` and `vector` enables `vector::*`.
- `avif-encode` and `jxl-encode` enable AVIF and JPEG XL output on non-WASM targets.
- Native `c-codecs` supports lossy and lossless WebP. The pure-Rust `webp-encode` fallback (including WASM) always writes lossless VP8L and ignores quality.
- `full-codecs` — enables pure-Rust `cogzilla-codec/all-pure`, `jpeg-encode` (`jpeg-encoder`), and `webp-encode` (`image-webp`).
- Disable default features and enable `full-codecs` (or `jpeg-encode`/`webp-encode`) for a pure-Rust build with no C/NASM toolchain.

## Pre-1.0 Compatibility

`cogzilla-kernel` is in the `0.x` pre-1.0 release series. Public APIs and styling structs may change between minor `0.x` releases; pin to a minor series (for example `0.14`) when embedding.

## Links

- Documentation: https://docs.rs/cogzilla-kernel
- Repository: https://github.com/moradology/cogzilla
- License: [MIT](https://github.com/moradology/cogzilla/blob/main/LICENSE)
