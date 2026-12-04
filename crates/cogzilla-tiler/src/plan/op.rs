//! Single-source-of-truth operation metadata shared across [`crate::plan::RenderStyle`] and
//! [`crate::cog::BandRequest`] (SM-1).
//!
//! Both public enums remain 100% source-compatible for downstream crates, while arity, halo
//! radius, unscale eligibility, grayscale detection, and source-band visitation are defined once.

use cogzilla_kernel::{
    ColormapName, DemAlgorithm, ExprProgram, OutputFormat, PansharpenParams, SpeckleAlgorithm,
    SpectralExpr,
};

use crate::cog::BandRequest;
use crate::plan::RenderStyle;

/// Zero-allocation borrowed operation view over either [`RenderStyle`] or [`BandRequest`].
#[derive(Debug, Clone, Copy)]
pub(crate) enum StyleOpView<'a> {
    Single {
        band_1based: u16,
        colormap: ColormapName,
    },
    Rgb {
        bands_1based: [u16; 3],
    },
    Spectral {
        expr: SpectralExpr,
        bands_1based: [u16; 4],
        colormap: ColormapName,
    },
    SarRgb {
        bands_1based: [u16; 2],
    },
    LuptonRgb {
        bands_1based: [u16; 3],
    },
    Expr {
        prog: &'a ExprProgram,
        colormap: ColormapName,
    },
    ExprRgb {
        progs: &'a [ExprProgram; 3],
    },
    ExprMulti {
        progs: &'a [ExprProgram],
    },
    MultiBand {
        bands_1based: &'a [u16],
    },
    Dem {
        band_1based: u16,
        algorithm: DemAlgorithm,
        colormap: ColormapName,
        math: Option<&'a ExprProgram>,
    },
    Terrain {
        band_1based: u16,
        algorithm: DemAlgorithm,
        math: Option<&'a ExprProgram>,
    },
    Speckle {
        bands_1based: &'a [u16],
        algorithm: SpeckleAlgorithm,
        post: Option<SpectralExpr>,
        colormap: ColormapName,
    },
    Complex {
        band_1based: u16,
        colormap: ColormapName,
    },
    ComplexCoherence {
        bands_1based: [u16; 2],
        window: u8,
        colormap: ColormapName,
    },
    Pansharpen {
        bands_1based: [u16; 5],
        band_count: u8,
        params: PansharpenParams,
    },
    Vector {
        band_1based: u16,
        math: Option<&'a ExprProgram>,
    },
}

impl<'a> StyleOpView<'a> {
    #[inline]
    pub(crate) fn from_style(style: &'a RenderStyle) -> Self {
        match style {
            RenderStyle::SingleBand {
                band_1based,
                colormap,
                ..
            } => Self::Single {
                band_1based: *band_1based,
                colormap: *colormap,
            },
            RenderStyle::Rgb { bands_1based, .. } => Self::Rgb {
                bands_1based: *bands_1based,
            },
            RenderStyle::Spectral {
                expr,
                bands_1based,
                colormap,
                ..
            } => Self::Spectral {
                expr: *expr,
                bands_1based: *bands_1based,
                colormap: *colormap,
            },
            RenderStyle::SarRgb { bands_1based, .. } => Self::SarRgb {
                bands_1based: *bands_1based,
            },
            RenderStyle::LuptonRgb { bands_1based, .. } => Self::LuptonRgb {
                bands_1based: *bands_1based,
            },
            RenderStyle::ExprVm { prog, colormap, .. } => Self::Expr {
                prog,
                colormap: *colormap,
            },
            RenderStyle::ExprRgb { progs, .. } => Self::ExprRgb { progs },
            RenderStyle::ExprMulti { progs } => Self::ExprMulti { progs },
            RenderStyle::MultiBand { bands_1based } => Self::MultiBand { bands_1based },
            RenderStyle::Dem {
                band_1based,
                algorithm,
                colormap,
                math,
                ..
            } => Self::Dem {
                band_1based: *band_1based,
                algorithm: *algorithm,
                colormap: *colormap,
                math: math.as_ref(),
            },
            RenderStyle::Terrain {
                band_1based,
                algorithm,
                math,
            } => Self::Terrain {
                band_1based: *band_1based,
                algorithm: *algorithm,
                math: math.as_ref(),
            },
            RenderStyle::Speckle {
                bands_1based,
                algorithm,
                post,
                colormap,
                ..
            } => Self::Speckle {
                bands_1based,
                algorithm: *algorithm,
                post: *post,
                colormap: *colormap,
            },
            RenderStyle::Complex {
                band_1based,
                colormap,
                ..
            } => Self::Complex {
                band_1based: *band_1based,
                colormap: *colormap,
            },
            RenderStyle::ComplexCoherence {
                bands_1based,
                window,
                colormap,
                ..
            } => Self::ComplexCoherence {
                bands_1based: *bands_1based,
                window: *window,
                colormap: *colormap,
            },
            RenderStyle::Pansharpen {
                bands_1based,
                band_count,
                params,
                ..
            } => Self::Pansharpen {
                bands_1based: *bands_1based,
                band_count: *band_count,
                params: *params,
            },
            RenderStyle::Vector {
                band_1based, math, ..
            } => Self::Vector {
                band_1based: *band_1based,
                math: math.as_ref(),
            },
        }
    }

    #[inline]
    pub(crate) fn from_band_request(req: &'a BandRequest) -> Self {
        match req {
            BandRequest::Single {
                band_1based,
                colormap,
                ..
            } => Self::Single {
                band_1based: *band_1based,
                colormap: *colormap,
            },
            BandRequest::Rgb { bands_1based, .. } => Self::Rgb {
                bands_1based: *bands_1based,
            },
            BandRequest::Spectral {
                expr,
                bands_1based,
                colormap,
                ..
            } => Self::Spectral {
                expr: *expr,
                bands_1based: *bands_1based,
                colormap: *colormap,
            },
            BandRequest::SarRgb { bands_1based, .. } => Self::SarRgb {
                bands_1based: *bands_1based,
            },
            BandRequest::LuptonRgb { bands_1based, .. } => Self::LuptonRgb {
                bands_1based: *bands_1based,
            },
            BandRequest::CustomExpr { prog, colormap, .. } => Self::Expr {
                prog,
                colormap: *colormap,
            },
            BandRequest::CustomExprRgb { progs, .. } => Self::ExprRgb { progs },
            BandRequest::CustomExprMulti { progs } => Self::ExprMulti { progs },
            BandRequest::MultiBand { bands_1based } => Self::MultiBand { bands_1based },
            BandRequest::Dem {
                band_1based,
                algorithm,
                colormap,
                math,
                ..
            } => Self::Dem {
                band_1based: *band_1based,
                algorithm: *algorithm,
                colormap: *colormap,
                math: math.as_ref(),
            },
            BandRequest::Terrain {
                band_1based,
                algorithm,
                math,
            } => Self::Terrain {
                band_1based: *band_1based,
                algorithm: *algorithm,
                math: math.as_ref(),
            },
            BandRequest::Speckle {
                bands_1based,
                algorithm,
                post,
                colormap,
                ..
            } => Self::Speckle {
                bands_1based,
                algorithm: *algorithm,
                post: *post,
                colormap: *colormap,
            },
            BandRequest::Complex {
                band_1based,
                colormap,
                ..
            } => Self::Complex {
                band_1based: *band_1based,
                colormap: *colormap,
            },
            BandRequest::ComplexCoherence {
                bands_1based,
                window,
                colormap,
                ..
            } => Self::ComplexCoherence {
                bands_1based: *bands_1based,
                window: *window,
                colormap: *colormap,
            },
            BandRequest::Pansharpen {
                bands_1based,
                band_count,
                params,
                ..
            } => Self::Pansharpen {
                bands_1based: *bands_1based,
                band_count: *band_count,
                params: *params,
            },
        }
    }

    /// Output band count (`3` for RGB/Terrain/SarRgb/Pansharpen, `N` for multi-band, `1` otherwise).
    #[inline]
    pub(crate) fn output_bands(self) -> usize {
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
            Self::Single { .. }
            | Self::Spectral { .. }
            | Self::Expr { .. }
            | Self::Complex { .. }
            | Self::ComplexCoherence { .. }
            | Self::Vector { .. } => 1,
        }
    }

    /// Extra destination pixels around each side needed for spatial neighbourhood stencils
    /// (excluding pansharpen HPM halo, matching `halo_out_px` / `halo_out_px_for_pixel_size`).
    #[inline]
    pub(crate) fn halo_out_px(self, pixel_size_m: Option<f64>) -> usize {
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
                base + math.map_or(0, ExprProgram::halo_pixels)
            }
            Self::Speckle { algorithm, .. } => algorithm.halo_pixels(),
            Self::ComplexCoherence { window, .. } => usize::from(window / 2),
            Self::Expr { prog, .. } => prog.halo_pixels(),
            Self::ExprRgb { progs } => progs.iter().map(ExprProgram::halo_pixels).max().unwrap_or(0),
            Self::ExprMulti { progs } => {
                progs.iter().map(ExprProgram::halo_pixels).max().unwrap_or(0)
            }
            _ => 0,
        }
    }

    /// Full algorithmic halo including pansharpen HPM and vector math halos.
    #[inline]
    pub(crate) fn halo_pixels(self, pixel_size_m: f64) -> usize {
        match self {
            Self::Pansharpen { params, .. } => params.hpm_halo(),
            Self::Vector { math, .. } => math.map_or(0, ExprProgram::halo_pixels),
            other => other.halo_out_px(Some(pixel_size_m)),
        }
    }

    /// Returns `true` when `unscale` must be applied per-sample rather than folded into rescale bounds.
    #[inline]
    pub(crate) fn needs_source_unscale(self, format: OutputFormat) -> bool {
        matches!(
            format,
            OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64
        ) || !matches!(self, Self::Single { .. } | Self::Rgb { .. })
    }

    /// Whether this operation draws one scalar value per pixel under the grayscale map.
    #[inline]
    pub(crate) fn draws_one_grey_band(self) -> bool {
        match self {
            Self::Single {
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
            | Self::Expr {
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
        self,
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
            | Self::Expr { prog, .. } => {
                for &b in &prog.used_bands {
                    visit(b)?;
                }
            }
            Self::Single { band_1based, .. }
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
            }
            | Self::Complex { band_1based, .. } => {
                visit(band_1based)?;
            }
            Self::Spectral {
                expr, bands_1based, ..
            } => {
                for &b in &bands_1based[..expr.required_bands()] {
                    visit(b)?;
                }
            }
            Self::SarRgb { bands_1based } | Self::ComplexCoherence { bands_1based, .. } => {
                visit(bands_1based[0])?;
                visit(bands_1based[1])?;
            }
            Self::Rgb { bands_1based } | Self::LuptonRgb { bands_1based } => {
                for b in bands_1based {
                    visit(b)?;
                }
            }
            Self::Pansharpen {
                bands_1based,
                band_count,
                ..
            } => {
                for &b in &bands_1based[..usize::from(band_count).min(bands_1based.len())] {
                    visit(b)?;
                }
            }
            Self::ExprRgb { progs } => {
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
