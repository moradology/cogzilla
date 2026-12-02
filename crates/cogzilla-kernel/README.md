# cogzilla-kernel

SIMD raster resampling, band-math expression VM, colormaps, DEM terrain algorithms, SAR filters, and fast image/numeric tile encoders for [Cogzilla](https://github.com/moradology/cogzilla).

Serves as Cogzilla's format-agnostic CPU render core: anything that produces decoded raster blocks (`cogzilla-tiff`, `cogzilla-zarr`, or in-memory `f32` arrays) can be resampled, styled, and encoded here.

## Main Public Entry Points

- `render_f32_array`, `render_f32_array_to_size` — render dense 2D `f32` arrays directly to PNG, WebP, JPEG, or raw RGBA.
- `encode_f32_array` & `ArrayEncoding` — encode dense 2D `f32` arrays to numeric outputs (`RawF32`, `RawF64`, `NpyF32`, `NpyF64`).
- `render_single_band`, `render_rgb_bands`, `render_sar_rgb`, `render_lupton_rgb` — tile renderers over `BandSource`.
- `ExprProgram`, `render_expr_vm`, `SpectralExpr`, `render_bandmath` — TiTiler-compatible band-math expression VM and built-in spectral indices.
- `render_terrain_tile`, `render_dem_algorithm`, `render_speckle_tile`, `render_complex_tile` — DEM derivatives and SAR speckle/complex processors.
- `SingleBandStyle`, `RgbStyle`, `ResampleMode`, `OutputFormat`, `ColormapName`, `ColormapLut`, `CustomColormap`, `ColorFormula` — styling and encoding configuration.
- `vector::march_isobands`, `vector::polygonize_grid` — isoline contour and polygon extraction.

## Installation

```sh
cargo add cogzilla-kernel
```

For a pure-Rust build without C codecs or MozJPEG (suitable for `wasm32-unknown-unknown` or environments without `cc`/`nasm`):

```sh
cargo add cogzilla-kernel --no-default-features --features full-codecs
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

- `default` = `["c-codecs", "mozjpeg", "full-codecs", "jpeg-encode", "webp-encode"]`
- `c-codecs` — C-accelerated `libdeflater` and `libwebp-sys` (**requires a C compiler**).
- `mozjpeg` — MozJPEG SIMD encoder (**requires a C compiler and `nasm`** on x86/x86_64).
- `full-codecs` — enables pure-Rust `cogzilla-codec/all-pure`, `jpeg-encode` (`jpeg-encoder`), and `webp-encode` (`image-webp`).
- Disable default features and enable `full-codecs` (or `jpeg-encode`/`webp-encode`) for a pure-Rust build with no C/NASM toolchain.

## Pre-1.0 Compatibility

`cogzilla-kernel` is in the `0.x` pre-1.0 release series. Public APIs and styling structs may change between minor `0.x` releases; pin to a minor series (for example `0.14`) when embedding.

## Links

- Documentation: https://docs.rs/cogzilla-kernel
- Repository: https://github.com/moradology/cogzilla
- License: [MIT](https://github.com/moradology/cogzilla/blob/main/LICENSE)
