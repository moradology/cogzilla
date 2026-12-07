---
title: cogzilla-kernel
kind: crate
crates:
  - cogzilla-kernel
paths:
  - crates/cogzilla-kernel
---

# `cogzilla-kernel`

Owns CPU raster rendering: band-source sampling and resampling, band-math expression compile and VM, colormaps and color formulas, DEM, terrain, and horizon derivatives, SAR and pansharpen kernels, vector contours, isobands, and MVT, and direct PNG, JPEG, WebP, and NPY encoders. Does not own source-format decoding (`cogzilla-codec`, `cogzilla-raster`), CRS math (`cogzilla-proj`), or GPU dispatch (`cogzilla-gpu` consumes kernel types).

## Module map

- `src/source.rs` — `BandSource`: decoded blocks, nodata, and scale and offset
- `src/render.rs`, `src/render/` — tile renderers: `single_band.rs`, `rgb.rs`, `expr.rs`, `array.rs`, `horizon.rs`, `speckle.rs`, `pansharpen.rs`, `complex.rs`, `npy.rs`, `scalar_color.rs`, `stencil.rs`, `support.rs`, `widened.rs`
- `src/bandmath.rs` — built-in spectral indices (`SpectralExpr`)
- `src/expr_ast.rs`, `src/expr_ops.rs`, `src/expr_vm.rs` (+ `expr_vm/scalar.rs`) — band-math AST, ops, and VM
- `src/expr_focal.rs` — focal (spatial) expression stages
- `src/point_expr.rs` — point-wise expression evaluation
- `src/colormap.rs`, `src/colormap_catalog.rs` — colormap LUTs and catalog
- `src/color_formula.rs` — rio-color formulas
- `src/vector/` — `contours.rs`, `isobands.rs`, `polygonize.rs`, `mvt.rs`
- `src/png_fast.rs`, `src/jpeg_fast.rs`, `src/webp_fast.rs` — direct encoders
- `src/pixel_selection.rs` — mosaic pixel selection
- `src/simd_f32.rs` — SIMD f32 helpers

## Key types and entrypoints

- `render_f32_array`, `render_f32_array_to_size`, `encode_f32_array` — in-memory grids to PNG/WebP/JPEG or numeric arrays
- `render_single_band`, `render_rgb_bands`, `render_lupton_rgb` — tile renderers
- `render_bandmath`, `render_expr_vm` — expression-driven renderers
- `ExprProgram` — compiled band-math expression
- `SpectralExpr` — built-in indices such as NDVI and EVI
- `BandSource`, `ResampleMode` — input sampling with nodata handling
- `ColormapName`, `ColormapLut`, `ColorFormula` — color styling
- `vector::march_contours`, `vector::encode_mvt_tile` — vector outputs

## Related invariants

- [Focal expression thread-local scratch cap and numerical cancellation invariants](../invariants/kernel-focal-scratch-and-numerics.md)
- [Nodata and validity mask precision across raster, kernel, and GeoTIFF](../invariants/raster-nodata-mask-precision.md)
- [WASM binary size budget, monomorphization outlining, and wasm-split gating](../invariants/wasm-binary-size-budget-and-split.md)

## Verify

```bash
cargo test -p cogzilla-kernel
```
