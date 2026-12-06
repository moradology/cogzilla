//! Typed output product classification and legal `(RenderStyle, TilerOutputFormat)` gate (SM-1).
//!
//! Rejects incompatible style/format pairs upfront before any I/O or decoding.

use cogzilla_kernel::OutputFormat;
use cogzilla_tiff::geotiff::GeoTiffWriteOptions;

use crate::error::TilerError;
use crate::plan::{RenderStyle, TilerOutputFormat};

/// Validated output product pairing a legal [`TilerOutputFormat`] with a [`RenderStyle`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum ValidatedProduct {
    /// Visual raster image (PNG, JPEG, WebP, or raw RGBA).
    Visual(OutputFormat),
    /// Automatic visual format selection (opaque -> JPEG, transparent -> PNG).
    AutoVisual,
    /// Numeric float / NPY array (`RawF32`, `RawF64`, `Npy`, `NpyF64`).
    Numeric(OutputFormat),
    /// Typed GeoTIFF raster output.
    GeoTiff(GeoTiffWriteOptions),
    /// Mapbox Vector Tile output.
    VectorMvt,
    /// GeoJSON FeatureCollection output.
    VectorGeoJson,
}

impl ValidatedProduct {
    /// Validate that `style` and `format` form a legal product combination.
    pub(crate) fn classify(
        style: &RenderStyle,
        format: &TilerOutputFormat,
    ) -> Result<Self, TilerError> {
        if let RenderStyle::Pansharpen { band_count, .. } = style
            && !matches!(band_count, 4 | 5)
        {
            return Err(TilerError::BadRequest(format!(
                "pansharpen requires 4 or 5 bands, got {band_count}"
            )));
        }
        if let RenderStyle::Dem {
            math: Some(prog), ..
        } = style
            && prog.used_bands.is_empty()
        {
            return Err(TilerError::BadRequest(
                "a terrain algorithm's expression must read a band".into(),
            ));
        }
        let is_vector_style = matches!(style, RenderStyle::Vector { .. });
        let reject_multiband_visual = || -> Option<TilerError> {
            match style {
                RenderStyle::MultiBand { bands_1based } => Some(TilerError::BadRequest(format!(
                    "unsupported bidx count {} for visual image output (expected 1 or 3 bands; use .tif, .npy, or .f32)",
                    bands_1based.len()
                ))),
                RenderStyle::ExprMulti { progs } => Some(TilerError::BadRequest(format!(
                    "unsupported expression count {} for visual image output (expected 1 or 3; use .tif, .npy, or .f32)",
                    progs.len()
                ))),
                _ => None,
            }
        };

        match format {
            TilerOutputFormat::Mvt => {
                if !is_vector_style {
                    return Err(TilerError::BadRequest(
                        "MVT output format requires RenderStyle::Vector".into(),
                    ));
                }
                Ok(Self::VectorMvt)
            }
            TilerOutputFormat::GeoJson => {
                if !is_vector_style {
                    return Err(TilerError::BadRequest(
                        "GeoJSON output format requires RenderStyle::Vector".into(),
                    ));
                }
                Ok(Self::VectorGeoJson)
            }
            TilerOutputFormat::GeoTiff(opts) => {
                if is_vector_style {
                    return Err(TilerError::BadRequest(
                        "vector style requires MVT or GeoJSON output format".into(),
                    ));
                }
                Ok(Self::GeoTiff(*opts))
            }
            TilerOutputFormat::Auto => {
                if is_vector_style {
                    return Err(TilerError::BadRequest(
                        "vector style requires MVT or GeoJSON output format".into(),
                    ));
                }
                if let Some(err) = reject_multiband_visual() {
                    return Err(err);
                }
                Ok(Self::AutoVisual)
            }
            TilerOutputFormat::Raster(fmt) => {
                if is_vector_style {
                    return Err(TilerError::BadRequest(
                        "vector style requires MVT or GeoJSON output format".into(),
                    ));
                }
                if matches!(
                    fmt,
                    OutputFormat::RawF32
                        | OutputFormat::RawF64
                        | OutputFormat::Npy
                        | OutputFormat::NpyF64
                ) {
                    Ok(Self::Numeric(*fmt))
                } else {
                    if let Some(err) = reject_multiband_visual() {
                        return Err(err);
                    }
                    Ok(Self::Visual(*fmt))
                }
            }
        }
    }
}

#[cfg(test)]
mod tests;
