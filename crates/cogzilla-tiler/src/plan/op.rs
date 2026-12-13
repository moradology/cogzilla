//! Single-source-of-truth operation metadata for [`crate::plan::RenderStyle`].

use crate::shims::ExprProgram;
use cogzilla_kernel::{ColormapName, OutputFormat, SpectralExpr};

use crate::plan::RenderStyle;

impl RenderStyle {
    /// Reject [`RenderStyle::Vector`] on raster-only rendering paths.
    #[inline]
    pub fn ensure_raster(&self) -> Result<(), crate::error::TilerError> {
        if matches!(self, Self::Vector { .. }) {
            return Err(crate::error::TilerError::BadRequest(
                "vector style must be handled by the vector extraction path".into(),
            ));
        }
        Ok(())
    }

    /// Output band count (`3` for RGB/Terrain/SarRgb/Pansharpen, `N` for multi-band, `1` otherwise).
    #[inline]
    pub fn output_bands(&self) -> usize {
        match self {
            Self::Rgb { .. }
            | Self::SarRgb { .. }
            | Self::LuptonRgb { .. }
            | Self::Pansharpen { .. }
            | Self::Terrain { .. }
            | Self::ExprRgb { .. } => 3,
            Self::Dem { algorithm, .. } => algorithm.output_channels(),
            Self::MultiBand { bands_1based } => bands_1based.len().max(1),
            Self::ExprMulti { progs } => progs.len().max(1),
            Self::Speckle {
                post, bands_1based, ..
            } => {
                if matches!(post, Some(SpectralExpr::SarRgb)) {
                    3
                } else if post.is_some() {
                    1
                } else {
                    bands_1based.len().max(1)
                }
            }
            Self::SingleBand { .. }
            | Self::Spectral { .. }
            | Self::ExprVm { .. }
            | Self::Complex { .. }
            | Self::ComplexCoherence { .. }
            | Self::Vector { .. } => 1,
        }
    }

    /// Extra destination pixels around each side needed for spatial neighbourhood stencils
    /// (excluding pansharpen HPM halo, matching `halo_out_px` / `halo_out_px_for_pixel_size`).
    #[inline]
    pub(crate) fn halo_out_px_opt(&self, pixel_size_m: Option<f64>) -> usize {
        match self {
            Self::Dem {
                algorithm, math, ..
            }
            | Self::Terrain {
                algorithm, math, ..
            } => {
                let base = match pixel_size_m {
                    Some(px) => algorithm.halo_pixels_for_pixel_size(px) as usize,
                    None => algorithm.halo_pixels() as usize,
                };
                base + math.as_ref().map_or(0, ExprProgram::halo_pixels)
            }
            Self::Speckle { algorithm, .. } => algorithm.halo_pixels(),
            Self::ComplexCoherence { window, .. } => usize::from(window / 2),
            Self::ExprVm { prog, .. } => prog.halo_pixels(),
            Self::ExprRgb { progs, .. } => progs
                .iter()
                .map(ExprProgram::halo_pixels)
                .max()
                .unwrap_or(0),
            Self::ExprMulti { progs } => progs
                .iter()
                .map(ExprProgram::halo_pixels)
                .max()
                .unwrap_or(0),
            _ => 0,
        }
    }

    /// Extra destination pixels around each side needed for spatial neighbourhood stencils
    /// (`Dem`, `Speckle`, `ComplexCoherence`, or `Expr*` with focal/gradient operators).
    #[inline]
    pub fn halo_out_px(&self) -> usize {
        self.halo_out_px_opt(None)
    }

    /// Extra destination pixels around each side after resolving world-space DEM parameters
    /// (such as `Tpi { radius_m: Some(_) }`) against `pixel_size_m`.
    #[inline]
    pub fn halo_out_px_for_pixel_size(&self, pixel_size_m: f64) -> usize {
        self.halo_out_px_opt(Some(pixel_size_m))
    }

    /// Internal algorithmic halo in pixels required for stencil/focal/horizon/speckle/pansharpen
    /// stages before cropping back to the exact `GeoBox` dimensions.
    #[inline]
    pub fn halo_pixels(&self, pixel_size_m: f64) -> usize {
        match self {
            Self::Pansharpen { params, .. } => params.hpm_halo(),
            Self::Vector { math, .. } => math.as_ref().map_or(0, ExprProgram::halo_pixels),
            other => other.halo_out_px_opt(Some(pixel_size_m)),
        }
    }

    /// Returns `true` when `unscale` must be applied per-sample in `BandSource` (rather than
    /// being zero-cost folded into `SingleBand`/`Rgb` rescale bounds): raw float output (`.npy`),
    /// DEM algorithms, terrain encodings, spectral indices, SAR dB, and custom band-math expressions.
    #[inline]
    pub fn needs_source_unscale(&self, format: OutputFormat) -> bool {
        matches!(
            format,
            OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64
        ) || !matches!(self, Self::SingleBand { .. } | Self::Rgb { .. })
    }

    /// Whether this style draws one value per pixel under the grayscale map: a grey picture.
    #[inline]
    pub fn draws_one_grey_band(&self) -> bool {
        match self {
            Self::SingleBand {
                colormap: ColormapName::Grayscale,
                ..
            }
            | Self::Complex {
                colormap: ColormapName::Grayscale,
                ..
            }
            | Self::ComplexCoherence {
                colormap: ColormapName::Grayscale,
                ..
            }
            | Self::Spectral {
                colormap: ColormapName::Grayscale,
                ..
            }
            | Self::ExprVm {
                colormap: ColormapName::Grayscale,
                ..
            }
            | Self::Dem {
                colormap: ColormapName::Grayscale,
                ..
            } => true,
            Self::Speckle {
                post,
                bands_1based,
                colormap: ColormapName::Grayscale,
                ..
            } => {
                !matches!(post, Some(SpectralExpr::SarRgb))
                    && (post.is_some() || bands_1based.len() == 1)
            }
            _ => false,
        }
    }

    /// Visit every 1-based source band referenced by this operation in logical order (zero alloc).
    ///
    /// Constant expressions visit zero bands.
    pub(crate) fn try_visit_source_bands<E>(
        &self,
        mut visit: impl FnMut(u16) -> Result<(), E>,
    ) -> Result<(), E> {
        match self {
            Self::Dem {
                math: Some(prog), ..
            }
            | Self::Terrain {
                math: Some(prog), ..
            }
            | Self::Vector {
                math: Some(prog), ..
            }
            | Self::ExprVm { prog, .. } => {
                for &b in &prog.used_bands {
                    visit(b)?;
                }
            }
            Self::SingleBand { band_1based, .. }
            | Self::Dem {
                band_1based,
                math: None,
                ..
            }
            | Self::Terrain {
                band_1based,
                math: None,
                ..
            }
            | Self::Vector {
                band_1based,
                math: None,
                ..
            }
            | Self::Complex { band_1based, .. } => {
                visit(*band_1based)?;
            }
            Self::Spectral {
                expr, bands_1based, ..
            } => {
                for &b in &bands_1based[..expr.required_bands()] {
                    visit(b)?;
                }
            }
            Self::SarRgb { bands_1based, .. } | Self::ComplexCoherence { bands_1based, .. } => {
                visit(bands_1based[0])?;
                visit(bands_1based[1])?;
            }
            Self::Rgb { bands_1based, .. } | Self::LuptonRgb { bands_1based, .. } => {
                for &b in bands_1based {
                    visit(b)?;
                }
            }
            Self::Pansharpen {
                bands_1based,
                band_count,
                ..
            } => {
                for &b in &bands_1based[..usize::from(*band_count).min(bands_1based.len())] {
                    visit(b)?;
                }
            }
            Self::ExprRgb { progs, .. } => {
                for prog in progs {
                    for &b in &prog.used_bands {
                        visit(b)?;
                    }
                }
            }
            Self::ExprMulti { progs } => {
                for prog in progs {
                    for &b in &prog.used_bands {
                        visit(b)?;
                    }
                }
            }
            Self::MultiBand { bands_1based } | Self::Speckle { bands_1based, .. } => {
                for &b in bands_1based {
                    visit(b)?;
                }
            }
        }
        Ok(())
    }
}
