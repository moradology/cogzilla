#![warn(missing_debug_implementations, unreachable_pub)]
#![cfg_attr(not(test), warn(clippy::unwrap_used, clippy::expect_used))]

//! Raster resampling, band-math expression VM, colormaps, DEM shading, and tile encoders.
//!
//! # Public Entry Points
//!
//! Most callers interact with `cogzilla-kernel` through five groups of top-level exports:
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
//! - **Expression VM & band math**: [`ExprProgram`] compiles TiTiler-compatible band-math
//!   expressions (including [`ExprStage`] / [`SpatialOp`] focal stages) for scanline-vectorized
//!   and point evaluation; [`SpectralExpr`] provides built-in spectral indices.
//! - **Styling, colormaps & output formats**: [`SingleBandStyle`], [`RgbStyle`],
//!   [`ResampleMode`], [`OutputFormat`], [`ColormapName`], [`ColormapLut`], [`CustomColormap`],
//!   and [`ColorFormula`].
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
//! | Compile & evaluate band-math expressions | [`ExprProgram`], [`ExprStage`], [`SpatialOp`], [`render_expr_vm`], [`point_expr`] |
//! | Compute built-in spectral indices (NDVI, EVI, …) | [`SpectralExpr`], [`render_bandmath`], [`bandmath`] |
//! | Render DEM terrain, hillshade, & horizon/sky-view derivatives | [`render_terrain_tile`], [`render_dem_algorithm`], [`DemAlgorithm`], [`eval_horizon_plane`], [`eval_shaded_relief_horizon_plane`], [`HorizonPlaneGrid`] |
//! | Filter SAR speckle, project complex SAR/InSAR, & pansharpen | [`render_speckle_tile`], [`render_sar_rgb`], [`render_complex_tile`], [`render_complex_coherence_tile`], [`pansharpen_scanline`], [`PansharpenMethod`] |
//! | Apply colormaps, LUTs, and `rio-color` formulas | [`ColormapName`], [`ColormapLut`], [`CustomColormap`], [`ColorFormula`] |
//! | Resample decoded tile blocks with nodata/scale | [`BandSource`], [`ResampleMode`], [`sample_general`], [`sample_f64_general`] |
//! | Encode RGBA or typed NumPy `.npy` outputs | [`encode_rgba_tile`], [`encode_npy_typed`], [`OutputFormat`], [`png_fast`], [`jpeg_fast`], [`webp_fast`] |
//! | Extract isoline contours, filled isobands, polygons, & MVT tiles | [`vector::march_contours`], [`vector::march_isobands`], [`vector::polygonize_grid`], [`vector::encode_mvt_tile`], [`pixel_selection::Selection`] |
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
//! use std::str::FromStr;
//! use cogzilla_kernel::{ColormapName, ColorFormula, ExprProgram, SpectralExpr};
//!
//! let ndvi = ExprProgram::compile("(b2 - b1) / (b2 + b1)")?;
//! let val = ndvi.eval_by_band(&[0.2, 0.6]);
//! assert!((val - 0.5).abs() < 1e-6);
//!
//! let preset = SpectralExpr::from_str("ndvi")?;
//! assert!((preset.eval_slice(&[0.6, 0.2]) - 0.5).abs() < 1e-6);
//!
//! let cmap = ColormapName::from_str("viridis")?;
//! let rgb = cmap.lut().rgb[128];
//! assert_ne!(rgb, [0, 0, 0]);
//!
//! let formula = ColorFormula::parse("Gamma RGB 1.5")?;
//! let (r, g, b) = formula.apply_rgb(rgb[0], rgb[1], rgb[2]);
//! assert!(r >= rgb[0] && g >= rgb[1] && b >= rgb[2]);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Example: Marching-squares contours & discrete polygonization
//!
//! ```
//! use cogzilla_kernel::vector::{ContourGrid, march_contours, polygonize_grid};
//!
//! // Simple 3x3 elevation ramp from 0.0 to 2.0 across [0, 3] x [0, 3].
//! let elev = ContourGrid::from_pixel_centers(
//!     [0.0, 0.0, 3.0, 3.0],
//!     3,
//!     3,
//!     vec![0.0, 1.0, 2.0, 0.0, 1.0, 2.0, 0.0, 1.0, 2.0],
//! )?;
//! let contours = march_contours(&elev, &[0.5, 1.5], 0)?;
//! assert_eq!(contours.len(), 2);
//! assert!(contours.iter().all(|c| !c.lines.is_empty()));
//!
//! let classes = ContourGrid::from_pixel_centers(
//!     [0.0, 0.0, 2.0, 2.0],
//!     2,
//!     2,
//!     vec![1.0, 1.0, 2.0, 2.0],
//! )?;
//! let polys = polygonize_grid(&classes, 0)?;
//! assert_eq!(polys.len(), 2);
//! assert_eq!(polys[0].value, 1);
//! assert_eq!(polys[1].value, 2);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

pub mod bandmath;
pub mod color_formula;
pub mod colormap;
pub mod colormap_catalog;
pub mod expr_ast;
pub mod expr_focal;
pub mod expr_ops;
pub mod expr_vm;
pub mod jpeg_fast;
pub mod pixel_selection;
pub mod png_fast;
pub mod point_expr;
pub mod render;
#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
pub(crate) mod simd_f32;
pub mod source;
pub mod vector;
pub mod webp_fast;

pub use bytes::Bytes;
pub use cogzilla_codec::{AlignedF32Slab, BandData, BlockStats, CodecError, DecodedBand};
pub use cogzilla_proj::{Affine2D, CoordPlan, CrsModel, TileCoord};

pub use bandmath::{SpectralExpr, fast_db_from_power};
pub use color_formula::ColorFormula;
pub use colormap::{ColormapLut, ColormapName, CustomColormap};
pub use colormap_catalog::try_catalog_lut;
pub use expr_focal::SpatialOp;
pub use expr_vm::{
    ExprArithmetic, ExprCapabilities, ExprPrecision, ExprProgram, ExprStage, OpBudget,
};
pub use jpeg_fast::{
    try_encode_jpeg_gray, try_encode_jpeg_rgb, try_encode_jpeg_rgba, try_encode_jpeg_rgba_as,
};
pub use render::{
    checked_bilinear, checked_cubic, footprint_cells, nearest_index, nearest_index_f64,
    ArrayEncoding, ComplexMode, CurvatureKind, DemAlgorithm, DemStencil3x3, LuptonParams,
    OpennessKind, OutputFormat, PansharpenMethod, PansharpenParams, ResampleMode, RgbStyle,
    ScalarColorizer, SingleBandStyle, SpeckleAlgorithm, apply_speckle_post_planes,
    colorize_f32_plane_rgba, coord_plan_scale, formula_levels, rescale_byte,
    encode_f32_array, eval_coherence_plane, exact_coord_scale, grid_coord_scale, project_complex,
    project_complex_f64, render_complex_coherence_tile, render_complex_tile, render_f32_array,
    render_f32_array_to_size, sample_complex_f64_general_scaled, sample_complex_general_scaled,
    sample_complex_pair_scaled, separable_coord_scale, empty_tile_bytes, encode_npy_f32_header,
    encode_npy_exact_i64, encode_npy_exact_u64, encode_npy_header, encode_npy_typed,
    encode_npy_typed_f64, encode_npy_typed_f64_with, encode_npy_typed_f64_with_alpha, f32_npy_shape,
    is_valid_mask_sample, retype_f32_npy, retype_f32_npy_with, retype_value_with_mask,
    encode_grey_rgba_tile, encode_rgba_tile, encode_terrain_pixel, encode_terrain_plane_rgba,
    encode_terrain_rgb, encode_terrarium_rgb, dem_gradient, eval_dem_scalar_plane,
    eval_dem_stencil, eval_horizon_plane, eval_horizon_plane_with_clean,
    eval_shaded_relief_horizon_plane, eval_shaded_relief_pixel, eval_shaded_relief_plane,
    eval_shaded_relief_plane_rgba, DemPlaneGrid, HorizonModulateParams, HorizonPlaneGrid,
    ShadedReliefStyle,
    eval_tpi_windowed, lupton_rgb_f32, lupton_rgb_u8, npy_descr, oklab_modulate_rgb,
    oklab_modulate_rgb_horizon, lowpass_pan_box_into, pansharpen_hpm_strip, pansharpen_pixel,
    pansharpen_scanline, render_bandmath, render_bandmath1, render_bandmath2, render_bandmath3,
    render_bandmath4, render_dem_algorithm, render_expr_vm, render_lupton_rgb, render_rgb_bands,
    render_sar_rgb, render_single_band, render_speckle_tile, render_terrain_tile,
    empty_terrain_tile_bytes, terrain_missing_planes, terrain_missing_rgba, terrain_sample_f32,
    terrain_sample_rgba, write_terrain_plane_rgba, safe_rescale_denom, sample_cubic, kernel_widens, sample_f64_general, sample_f64_kernel_widened, sample_f64_scaled,
    sample_general, sample_general_scaled, sample_general_unwidened, sample_kernel_widened,
    speckle_filter_plane, speckle_filter_plane_f64_cropped, speckle_filter_plane_into,
    speckle_filter_unpadded, widened_kernel_radius, wrap_raw_f32_as_npy, WidenedSampler,
    separable_axes, wrap_raw_f32_as_npy_with_alpha_mask, wrap_raw_f32_as_npy_with_mask,
};
pub use source::{
    BandSource, BandSourceError, alpha_full_opaque, apply_continuous_alpha_to_rgba,
    band_math_blocks, band_math_nan_to_num, band_math_nan_to_num_f64, copy_band_data_rect_to_f32,
    copy_band_data_rect_to_f64,
    has_intermediate_alpha,
};

#[cfg(test)]
mod standard_traits_tests {
    use super::*;
    use crate::expr_ast::ParseOptions;
    use crate::pixel_selection::Selection;

    #[test]
    fn named_enums_display_and_from_str_roundtrip() {
        for expr in [
            SpectralExpr::Db,
            SpectralExpr::SarRgb,
            SpectralExpr::NormalizedDiff,
            SpectralExpr::Savi,
            SpectralExpr::Ratio,
            SpectralExpr::Diff,
            SpectralExpr::Evi,
            SpectralExpr::Evi2,
            SpectralExpr::Msavi,
            SpectralExpr::Rvi,
            SpectralExpr::Bsi,
        ] {
            assert_eq!(expr.to_string().parse::<SpectralExpr>().unwrap(), expr);
        }
        assert!("bogus".parse::<SpectralExpr>().unwrap_err().to_string().contains("ndvi"));

        for cm in [
            ColormapName::Viridis,
            ColormapName::Magma,
            ColormapName::Plasma,
            ColormapName::Inferno,
            ColormapName::Turbo,
            ColormapName::Terrain,
            ColormapName::Coolwarm,
            ColormapName::Ndvi,
        ] {
            assert_eq!(cm.to_string().parse::<ColormapName>().unwrap(), cm);
        }
        assert_eq!(ColormapName::Grayscale.to_string(), "grayscale");
        assert!("not_a_colormap".parse::<ColormapName>().unwrap_err().to_string().contains("viridis"));

        for sel in [
            Selection::First,
            Selection::Highest,
            Selection::Lowest,
            Selection::Mean,
            Selection::Median,
            Selection::Stdev,
            Selection::Count,
            Selection::LastBandLow,
            Selection::LastBandHigh,
            Selection::Percentile(90),
            Selection::Iqr,
            Selection::Medoid,
            Selection::QualityHigh,
            Selection::QualityLow,
        ] {
            assert_eq!(sel.to_string().parse::<Selection>().unwrap(), sel);
        }
        assert!("bogus".parse::<Selection>().unwrap_err().to_string().contains("median"));

        for rm in [
            ResampleMode::Nearest,
            ResampleMode::Bilinear,
            ResampleMode::Cubic,
            ResampleMode::CubicSpline,
            ResampleMode::Lanczos,
            ResampleMode::Average,
            ResampleMode::Mode,
            ResampleMode::Gauss,
            ResampleMode::Rms,
            ResampleMode::Min,
            ResampleMode::Max,
            ResampleMode::Med,
            ResampleMode::Q1,
            ResampleMode::Q3,
            ResampleMode::Sum,
        ] {
            assert_eq!(rm.to_string().parse::<ResampleMode>().unwrap(), rm);
        }
        assert!("bogus".parse::<ResampleMode>().unwrap_err().to_string().contains("bilinear"));

        for fmt in [
            OutputFormat::Png,
            OutputFormat::Webp { quality: Some(82.0) },
            OutputFormat::Jpeg { quality: 85 },
            OutputFormat::RawF32,
            OutputFormat::RawF64,
            OutputFormat::Npy,
            OutputFormat::NpyF64,
            OutputFormat::RawRgba,
        ] {
            assert_eq!(fmt.to_string().parse::<OutputFormat>().unwrap(), fmt);
        }
        assert!("bogus".parse::<OutputFormat>().unwrap_err().to_string().contains("png"));

        // Case-insensitivity, whitespace trimming, and canonical aliases across all four enums.
        assert_eq!(" NEAR ".parse::<ResampleMode>().unwrap(), ResampleMode::Nearest);
        assert_eq!("Linear".parse::<ResampleMode>().unwrap(), ResampleMode::Bilinear);
        assert_eq!("AVG".parse::<ResampleMode>().unwrap(), ResampleMode::Average);
        assert_eq!("Median".parse::<ResampleMode>().unwrap(), ResampleMode::Med);
        assert_eq!("CubicSpline".parse::<ResampleMode>().unwrap(), ResampleMode::CubicSpline);

        assert_eq!(" VIRIDIS ".parse::<ColormapName>().unwrap(), ColormapName::Viridis);
        assert_eq!("NDVI".parse::<ColormapName>().unwrap(), ColormapName::Ndvi);
        assert_eq!("grey".parse::<ColormapName>().unwrap(), "gray".parse::<ColormapName>().unwrap());

        assert_eq!(" JPG ".parse::<OutputFormat>().unwrap(), OutputFormat::Jpeg { quality: 85 });
        assert_eq!("PNG".parse::<OutputFormat>().unwrap(), OutputFormat::Png);

        assert_eq!(" Highest ".parse::<Selection>().unwrap(), Selection::Highest);
        assert_eq!("std".parse::<Selection>().unwrap(), Selection::Stdev);
        assert_eq!("STD".parse::<Selection>().unwrap(), Selection::Stdev);
        assert_eq!("PERCENTILE_25".parse::<Selection>().unwrap(), Selection::Percentile(25));
        assert_eq!("QualityHigh".parse::<Selection>().unwrap(), Selection::QualityHigh);

        // Verify typed error values implement std::error::Error.
        fn assert_error<E: std::error::Error + std::fmt::Debug + std::fmt::Display>(_: &E) {}
        assert_error(&"bogus".parse::<ResampleMode>().unwrap_err());
        assert_error(&"bogus".parse::<ColormapName>().unwrap_err());
        assert_error(&"bogus".parse::<OutputFormat>().unwrap_err());
        assert_error(&"bogus".parse::<Selection>().unwrap_err());
    }

    #[test]
    fn debug_and_default_on_kernel_handles() {
        let lut_dbg = format!("{:?}", ColormapName::Viridis.lut());
        assert!(lut_dbg.contains("ColormapLut"));

        let blocks = [None];
        let src = BandSource::new(256, 256, 256, 256, 0, 0, 1, 1, &blocks);
        let src_dbg = format!("{src:?}");
        assert!(src_dbg.contains("BandSource"));
        assert!(src_dbg.contains("ifd_w: 256"));

        assert_eq!(ParseOptions::default(), ParseOptions::expr_vm());

        let sb = SingleBandStyle::default()
            .rescale(-1.0, 1.0)
            .colormap(ColormapName::Viridis)
            .resample(ResampleMode::Cubic)
            .format(OutputFormat::Webp { quality: Some(80.0) });
        assert_eq!(sb.rescale_min, -1.0);
        assert_eq!(sb.rescale_max, 1.0);
        assert_eq!(sb.colormap, ColormapName::Viridis);
        assert_eq!(sb.resample, ResampleMode::Cubic);
        assert_eq!(sb.format, OutputFormat::Webp { quality: Some(80.0) });

        let rgb = RgbStyle::default()
            .rescale(0.0, 3000.0)
            .resample(ResampleMode::Lanczos)
            .format(OutputFormat::Jpeg { quality: 90 });
        assert_eq!(rgb.rescale_min, [0.0; 3]);
        assert_eq!(rgb.rescale_max, [3000.0; 3]);
        assert_eq!(rgb.resample, ResampleMode::Lanczos);
        assert_eq!(rgb.format, OutputFormat::Jpeg { quality: 90 });
    }
}
