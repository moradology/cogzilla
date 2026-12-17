#![warn(missing_debug_implementations, unreachable_pub)]
#![cfg_attr(not(test), warn(clippy::unwrap_used, clippy::expect_used))]

//! Raster resampling, band-math expression VM, colormaps, DEM shading, and tile encoders.
//!
//! # Public Entry Points
//!
//! Most callers interact with `cogzilla-kernel` through six groups of top-level exports:
//!
//! - **In-memory array rendering & numeric encoding**: [`render_f32_array`] and
//!   [`render_f32_array_to_size`] render arbitrary non-square `f32` grids directly to visual
//!   formats (PNG, WebP, JPEG, `RawRgba`) with zero georeferencing or tile-grid boilerplate;
//!   [`encode_f32_array`] encodes dense 2D `f32` arrays to numeric formats ([`ArrayEncoding`]:
//!   `RawF32`, `RawF64`, `NpyF32`, `NpyF64`).
//! - **Band input & coordinate types**: [`BandSource`] wraps decoded tile/strip blocks, nodata
//!   handling, and scale/offset metadata for zero-copy sampling. Foundation types
//!   ([`CoordPlan`], [`TileCoord`], [`CrsModel`], [`Affine2D`], [`DecodedBand`], [`BandData`],
//!   [`BlockStats`], [`AlignedF32Slab`], [`CodecError`]) are re-exported at the crate root so
//!   callers only need `cogzilla-kernel` in `Cargo.toml`.
//! - **Tile renderers (`render_*`)**:
//!   - Single-band: [`render_single_band`]
//!   - Multi-band RGB / SAR / astronomical: [`render_rgb_bands`], [`render_sar_rgb`],
//!     [`render_lupton_rgb`]
//!   - Spectral indices & arbitrary expressions: [`render_bandmath`], [`render_bandmath1`],
//!     [`render_bandmath2`], [`render_bandmath3`], [`render_bandmath4`], [`render_expr_vm`]
//!   - Terrain & DEM derivatives: [`render_terrain_tile`], [`render_dem_algorithm`]
//!   - SAR speckle & complex data: [`render_speckle_tile`], [`render_complex_tile`],
//!     [`render_complex_coherence_tile`]
//! - **Expression VM & band math**: [`Program`] compiles TiTiler-compatible band-math
//!   expressions into a [`PointwiseProgram`] (scanline-vectorized and per-pixel evaluation) or a
//!   [`SpatialProgram`] (with [`SpatialOp`] focal stages); [`point_expr`] evaluates numexpr
//!   expressions on single pixels; [`SpectralExpr`] provides built-in spectral indices.
//! - **Styling, colormaps & output formats**: [`SingleBandStyle`], [`RgbStyle`],
//!   [`ResampleMode`], [`OutputFormat`], [`ColormapName`], [`ColormapLut`],
//!   [`CustomColormapLookup`], and [`ColorFormula`].
//! - **Direct encoders**: [`encode_rgba_tile`], [`encode_grey_rgba_tile`], [`empty_tile_bytes`],
//!   [`encode_npy_typed`], [`encode_npy_typed_f64`], plus the low-level codec modules
//!   [`png_fast`], [`jpeg_fast`], and [`webp_fast`].
//!
//! Additional lower-level resampling, stencil, horizon, and NPY helpers are re-exported at the
//! crate root for callers building custom rendering pipelines.
//!
//! # Where to Find Common Operations
//!
//! | Operation | Where to find it |
//! |---|---|
//! | Render an in-memory `f32` grid to PNG/WebP/JPEG or encode numeric arrays | [`render_f32_array`], [`render_f32_array_to_size`], [`encode_f32_array`], [`ArrayEncoding`], [`SingleBandStyle`] |
//! | Render single-band, RGB, or astronomical Lupton tiles | [`render_single_band`], [`render_rgb_bands`], [`render_lupton_rgb`], [`RgbStyle`], [`LuptonParams`] |
//! | Compile & evaluate band-math expressions | [`Program`], [`PointwiseProgram`], [`SpatialOp`], [`render_expr_vm`], [`point_expr`] |
//! | Compute built-in spectral indices (NDVI, EVI, …) | [`SpectralExpr`], [`render_bandmath`] |
//! | Render DEM terrain, hillshade, & horizon/sky-view derivatives | [`render_terrain_tile`], [`render_dem_algorithm`], [`DemAlgorithm`], [`eval_horizon_plane`], [`eval_shaded_relief_horizon_plane`], [`HorizonPlaneGrid`] |
//! | Filter SAR speckle, project complex SAR/InSAR, & pansharpen | [`render_speckle_tile`], [`render_sar_rgb`], [`render_complex_tile`], [`render_complex_coherence_tile`], [`pansharpen_scanline`], [`PansharpenMethod`] |
//! | Apply colormaps, LUTs, and `rio-color` formulas | [`ColormapName`], [`ColormapLut`], [`CustomColormapLookup`], [`ColorFormula`] |
//! | Resample decoded tile blocks with nodata/scale | [`BandSource`], [`ResampleMode`], [`sample_general`], [`sample_f64_general`] |
//! | Encode RGBA or typed NumPy `.npy` outputs | [`encode_rgba_tile`], [`encode_npy_typed`], [`OutputFormat`], [`png_fast`], [`jpeg_fast`], [`webp_fast`] |
//! | Extract isoline contours, filled isobands, polygons, & MVT tiles | [`vector::NodeGrid`], [`vector::CellGrid`], [`vector::mvt::Layer`], [`vector::mvt::encode_tile`], [`pixel_selection::Selection`] |
//!
//! # Example: Render an in-memory `f32` array to PNG
//!
//! ```
//! use cogzilla_kernel::*;
//!
//! let (width, height) = (64, 32);
//! let data: Vec<f32> = (0..(width * height))
//!     .map(|i| (i % width) as f32)
//!     .collect();
//! let style = SingleBandStyle::default()
//!     .rescale(0.0, 63.0)
//!     .colormap(ColormapName::Viridis);
//! let png = render_f32_array(&data, width, height, &style)?;
//! assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Example: Band-math expression VM & colormaps
//!
//! ```
//! # #[cfg(feature = "expr-vm")]
//! # {
//! use std::str::FromStr;
//! use cogzilla_kernel::{ColormapName, ColorFormula, PointwiseProgram, SpectralExpr};
//!
//! let ndvi = PointwiseProgram::compile("(b2 - b1) / (b2 + b1)")?;
//! let val = ndvi.eval_by_band_number(&[0.2, 0.6]);
//! assert!((val - 0.5).abs() < 1e-6);
//!
//! let preset = SpectralExpr::from_str("ndvi")?;
//! assert!((preset.eval_slice(&[0.6, 0.2]) - 0.5).abs() < 1e-6);
//!
//! let cmap = ColormapName::from_str("viridis")?;
//! let rgb = cmap.lut().rgb()[128];
//! assert_ne!(rgb, [0, 0, 0]);
//!
//! let formula = ColorFormula::parse("Gamma RGB 1.5")?;
//! let [r, g, b] = formula.apply(rgb);
//! assert!(r >= rgb[0] && g >= rgb[1] && b >= rgb[2]);
//! # }
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Example: Marching-squares contours & discrete polygonization
//!
//! ```
//! # #[cfg(feature = "vector")]
//! # {
//! use cogzilla_kernel::vector::{CellGrid, NodeGrid};
//!
//! // Simple 3x3 elevation ramp from 0.0 to 2.0 across [0, 3] x [0, 3].
//! let elev = NodeGrid::pixel_centers(
//!     [0.0, 0.0, 3.0, 3.0],
//!     3,
//!     3,
//!     &[0.0, 1.0, 2.0, 0.0, 1.0, 2.0, 0.0, 1.0, 2.0],
//! )?;
//! let contours = elev.contours(&[0.5, 1.5])?;
//! assert_eq!(contours.len(), 2);
//! assert!(contours.iter().all(|c| !c.lines.is_empty()));
//!
//! let classes = CellGrid::new([0.0, 0.0, 2.0, 2.0], 2, 2, &[1.0, 1.0, 2.0, 2.0])?;
//! let polys = classes.polygonize()?;
//! assert_eq!(polys.len(), 2);
//! assert_eq!(polys[0].class, 1);
//! assert_eq!(polys[1].class, 2);
//! # }
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

pub mod avif;
pub(crate) mod bandmath;
#[doc(hidden)]
mod cmaps_compat;
pub use cmaps_compat::{color_formula, colormap, colormap_catalog, oklab};
mod custom_colormap;
#[cfg(feature = "expr-vm")]
mod rastermath_compat;
#[cfg(feature = "expr-vm")]
pub use rastermath_compat::{expr_ast, expr_focal, expr_vm};
pub mod colormap2d;
pub mod jpeg_fast;
pub mod jxl;
pub(crate) mod math_fast;
pub mod pixel_selection;
pub mod png_fast;
#[cfg(feature = "expr-vm")]
pub mod point_expr;
pub mod render;
#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
pub(crate) mod simd_f32;
pub mod source;
#[cfg(feature = "vector")]
pub mod vector;
pub mod webp_fast;

pub use bytes::Bytes;
pub use cogzilla_codec::{AlignedF32Slab, BandData, BlockStats, CodecError, DecodedBand};
pub use cogzilla_proj::{Affine2D, CoordPlan, CrsModel, TileCoord};

pub use bandmath::{SpectralExpr, fast_db_from_power};
pub use cogzilla_raster::{TerrainOverflow, TerrainRgbSpec, TerrainRounding, TerrariumSpec};
pub use color_formula::ColorFormula;
pub use colormap::{
    ColormapKeys, ColormapLut, ColormapName, ColormapSpace, CustomColormap, CustomColormapLookup,
};
pub use colormap_catalog::{COLORMAP_CATALOG_NAMES, parse_catalog_name};
pub use colormap2d::{
    Colormap2d, Colormap2dName, Lut2d, colorize_bivariate_rgba, render_legend_png,
};
#[cfg(feature = "expr-vm")]
pub use expr_focal::SpatialOp;
#[cfg(feature = "expr-vm")]
pub use expr_vm::{
    Arithmetic, Backend, Band, CompileError, CompileOptions, EvalError, OpBudget, PointwiseProgram,
    Precision, Program, SpatialProgram,
};
pub use jpeg_fast::{
    try_encode_jpeg_gray, try_encode_jpeg_rgb, try_encode_jpeg_rgba, try_encode_jpeg_rgba_as,
};
#[cfg(feature = "expr-vm")]
pub use render::render_expr_vm;
pub use render::{
    ArrayEncoding, BarbShape, ComplexMode, CurvatureKind, DEFAULT_GLYPH_LINE_WIDTH,
    DEFAULT_GLYPH_SPACING, DEFAULT_QUIVER_SCALE, DEFAULT_WIND_PNG_RANGE, DemAlgorithm,
    DemPlaneGrid, DemStencil3x3, FootprintAxis, GLYPH_SPACING_RANGE, GlyphKind, GlyphStyle,
    GlyphVector, HorizonModulateParams, HorizonPlaneGrid, JxlIntent, KNOTS_PER_MPS, LuptonParams,
    MAX_BARB_KNOTS, MIN_GLYPH_HALO, OpennessKind, OutputFormat, PansharpenMethod, PansharpenParams,
    ResampleMode, RgbStyle, ScalarColorizer, ShadedReliefStyle, SingleBandStyle, SpeckleAlgorithm,
    SpeedUnits, UvFrame, VectorAlgorithm, WidenedSampler, apply_speckle_post_planes, barb_shape,
    barb_staff_bearing_deg, checked_bilinear, checked_cubic, colorize_f32_plane_rgba,
    compute_kinematics, coord_plan_scale, dem_gradient, empty_terrain_tile_bytes, empty_tile_bytes,
    encode_contours_rgb_f64, encode_f32_array, encode_grey_rgba_tile, encode_npy_exact_i64,
    encode_npy_exact_i64_masked, encode_npy_exact_u64, encode_npy_exact_u64_masked,
    encode_npy_f32_header, encode_npy_header, encode_npy_typed, encode_npy_typed_f64,
    encode_npy_typed_f64_with, encode_npy_typed_f64_with_alpha, encode_rgba_tile,
    encode_terrain_pixel, encode_terrain_plane_rgba, encode_terrain_rgb, encode_terrarium_rgb,
    eval_coherence_plane, eval_dem_scalar_plane, eval_dem_stencil, eval_horizon_plane,
    eval_horizon_plane_with_clean, eval_shaded_relief_horizon_plane, eval_shaded_relief_pixel,
    eval_shaded_relief_plane, eval_shaded_relief_plane_rgba, eval_tpi_windowed, exact_coord_scale,
    f32_npy_shape, footprint_cells, formula_levels, grid_coord_scale, is_valid_mask_sample,
    kernel_widens, lowpass_pan_box_into, lupton_rgb_f32, lupton_rgb_u8, nearest_index,
    nearest_index_f64, npy_descr, oklab_modulate_rgb, oklab_modulate_rgb_horizon,
    pack_wind_png_rgba, pansharpen_hpm_strip, pansharpen_pixel, pansharpen_scanline,
    project_complex, project_complex_f64, quiver_bearing_deg, render_bandmath, render_bandmath1,
    render_bandmath2, render_bandmath3, render_bandmath4, render_complex_coherence_tile,
    render_complex_tile, render_dem_algorithm, render_f32_array, render_f32_array_to_size,
    render_lupton_rgb, render_rgb_bands, render_rgb_bands_strict, render_sar_rgb,
    render_single_band, render_speckle_tile, render_terrain_tile, render_wind_glyphs, rescale_byte,
    retype_f32_npy, retype_f32_npy_in_place_with, retype_f32_npy_with, retype_value_with_mask,
    rotate_uv_grid_to_earth, rotate_uv_grid_to_earth_sin_cos, safe_rescale_denom,
    sample_bands_into, sample_complex_f64_general_scaled, sample_complex_general_scaled,
    sample_complex_pair_scaled, sample_cubic, sample_f64_general, sample_f64_kernel_widened,
    sample_f64_scaled, sample_general, sample_general_scaled, sample_general_unwidened,
    sample_kernel_widened, sample_single_band_into, separable_axes, separable_coord_scale,
    speckle_filter_plane, speckle_filter_plane_f64_cropped, speckle_filter_plane_into,
    speckle_filter_unpadded, terrain_missing_planes, terrain_missing_rgba, terrain_sample_f32,
    terrain_sample_rgba, widened_kernel_radius, wrap_raw_f32_as_npy,
    wrap_raw_f32_as_npy_with_alpha_mask, wrap_raw_f32_as_npy_with_mask, write_terrain_plane_rgba,
};
pub use render::{checked_bilinear_on_axis, checked_cubic_on_axis};
pub use source::{
    BandSource, BandSourceError, alpha_full_opaque, apply_continuous_alpha_to_rgba,
    band_math_nan_to_num, band_math_nan_to_num_f64, copy_band_data_rect_to_f32,
    copy_band_data_rect_to_f32_with_f64_scale, copy_band_data_rect_to_f32_with_f64_scale_scalar,
    copy_band_data_rect_to_f64, has_intermediate_alpha, sample_alpha_weighted,
};
#[cfg(feature = "expr-vm")]
pub use source::{band_math_blocks, band_math_blocks_with_f64_scale};

#[cfg(test)]
mod standard_traits_tests;
#[cfg(test)]
mod wasm32_boundary_tests;
