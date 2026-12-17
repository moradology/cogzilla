//! Private synchronous post-composite RGBA painting & finalization pipeline shared across
//! materialized-plane renderers (`mixed_grid`, `mosaic/reader`, and subsequent Phase 7 routes;
//! #3364).

use cogzilla_kernel::{
    ColorFormula, ColormapName, CustomColormapLookup, DemAlgorithm, LuptonParams, SpectralExpr,
};

use crate::encode::{
    RgbValidity, apply_post_rgba_color_formula, paint_lupton_planes_rgba, paint_rgb_planes_rgba,
    paint_sar_power_planes_rgba, paint_terrain_plane_rgba,
};

/// How materialized `f32` planes are painted into `RGBA8` before finalization.
pub(crate) enum PostPaint<'a> {
    /// Single scalar plane through [`cogzilla_kernel::ScalarColorizer`] (handles `MapAfterFormula`
    /// and palette alpha internally).
    Scalar {
        rescale: (f32, f32),
        colormap: ColormapName,
        custom_lut: Option<&'a CustomColormapLookup>,
        color_formula: Option<&'a ColorFormula>,
        return_mask: bool,
    },
    /// Inline spectral index evaluation -> [`cogzilla_kernel::ScalarColorizer`] without
    /// materializing an intermediate `f32` plane.
    SpectralInline {
        expr: &'a SpectralExpr,
        rescale: (f32, f32),
        colormap: ColormapName,
        custom_lut: Option<&'a CustomColormapLookup>,
        color_formula: Option<&'a ColorFormula>,
        return_mask: bool,
    },
    /// Three-band linear RGB rescale with explicit [`RgbValidity`].
    Rgb {
        lo: [f32; 3],
        hi: [f32; 3],
        validity: RgbValidity,
    },
    /// Two-band SAR linear power -> dB -> RGB inline.
    SarPower { lo: [f32; 3], hi: [f32; 3] },
    /// Pre-derived three-band `[vv_db, vh_db, vv_db - vh_db]` SAR planes -> RGB.
    #[cfg(feature = "mosaic")]
    SarDb { lo: [f32; 3], hi: [f32; 3] },
    /// Three-band Lupton asinh RGB stretch.
    Lupton(&'a LuptonParams),
    /// Single-band elevation -> terrain RGB (`Terrarium` / `TerrainRgb`).
    /// When `defer_nodata_fill` is `true`, missing pixels stay `[0; 4]` so an outer mosaic
    /// encoder (`encode_mosaic_rgba_format`) applies `nodata_height` fill after `color_formula`.
    Terrain {
        algorithm: DemAlgorithm,
        color_formula: Option<&'a ColorFormula>,
        defer_nodata_fill: bool,
    },
}

/// Post-RGBA finalization step consumed at most once after painting.
#[derive(Clone, Copy)]
pub(crate) enum PostFinish<'a> {
    /// Formula and any terrain nodata fill were already applied (or not requested).
    Complete,
    /// Apply post-RGBA [`ColorFormula`] (skipping transparent pixels) and optional terrain fill.
    Rgba {
        formula: Option<&'a ColorFormula>,
        terrain_fill: Option<[u8; 4]>,
    },
}

/// Synchronous, non-generic post-composite picture painter (#3364).
pub(crate) struct PostCompositePicture<'a> {
    pub(crate) planes: &'a [&'a [f32]],
    pub(crate) alpha: Option<&'a [u8]>,
    pub(crate) npix: usize,
    pub(crate) paint: PostPaint<'a>,
    pub(crate) finish: PostFinish<'a>,
}

impl PostCompositePicture<'_> {
    /// Allocate a zero-initialized `RGBA8` canvas, execute the single `PostPaint` kernel, and
    /// apply `PostFinish` exactly once.
    #[cfg(any(feature = "mosaic", feature = "zarr"))]
    #[inline(never)]
    pub(crate) fn paint_rgba(self) -> Vec<u8> {
        let mut rgba = vec![0u8; self.npix * 4];
        self.paint_into(&mut rgba);
        rgba
    }

    /// Paint into a caller-provided zero-initialized `RGBA8` buffer (`rgba.len() == npix * 4`)
    /// and apply `PostFinish` exactly once.
    #[inline(never)]
    pub(crate) fn paint_into(self, rgba: &mut [u8]) {
        debug_assert_eq!(rgba.len(), self.npix * 4);
        match self.paint {
            PostPaint::Scalar {
                rescale,
                colormap,
                custom_lut,
                color_formula,
                return_mask,
            } => {
                let colorizer = cogzilla_kernel::ScalarColorizer::new(
                    rescale,
                    colormap,
                    custom_lut,
                    color_formula,
                )
                .with_palette_alpha(return_mask);
                #[cfg(feature = "mosaic")]
                crate::encode::paint_scalar_plane_rgba(
                    rgba,
                    &self.planes[0][..self.npix],
                    self.alpha,
                    &colorizer,
                );
                #[cfg(not(feature = "mosaic"))]
                {
                    debug_assert!(self.alpha.is_none());
                    colorizer.colorize_into(rgba, &self.planes[0][..self.npix]);
                }
            }
            PostPaint::SpectralInline {
                expr,
                rescale,
                colormap,
                custom_lut,
                color_formula,
                return_mask,
            } => {
                let nb = expr.required_bands().min(self.planes.len());
                let colorizer = cogzilla_kernel::ScalarColorizer::new(
                    rescale,
                    colormap,
                    custom_lut,
                    color_formula,
                )
                .with_palette_alpha(return_mask);
                let mut vals = [0.0f32; 4];
                for (i, dst) in rgba.chunks_exact_mut(4).enumerate() {
                    let mut nan = false;
                    for j in 0..nb {
                        let v = self.planes[j][i];
                        if v.is_nan() {
                            nan = true;
                            break;
                        }
                        vals[j] = v;
                    }
                    if !nan {
                        let out_v = expr.eval_slice(&vals[..nb]);
                        dst.copy_from_slice(&colorizer.rgba(out_v));
                    }
                }
            }
            PostPaint::Rgb { lo, hi, validity } => {
                paint_rgb_planes_rgba(
                    rgba,
                    [self.planes[0], self.planes[1], self.planes[2]],
                    lo,
                    hi,
                    self.alpha,
                    validity,
                );
            }
            PostPaint::SarPower { lo, hi } => {
                paint_sar_power_planes_rgba(
                    rgba,
                    self.planes[0],
                    self.planes[1],
                    lo,
                    hi,
                    self.alpha,
                );
            }
            #[cfg(feature = "mosaic")]
            PostPaint::SarDb { lo, hi } => {
                crate::encode::paint_sar_rgb_planes_rgba(
                    rgba,
                    [self.planes[0], self.planes[1], self.planes[2]],
                    lo,
                    hi,
                    self.alpha,
                );
            }
            PostPaint::Lupton(params) => {
                paint_lupton_planes_rgba(
                    rgba,
                    [self.planes[0], self.planes[1], self.planes[2]],
                    params,
                    self.alpha,
                );
            }
            PostPaint::Terrain {
                algorithm,
                color_formula,
                defer_nodata_fill,
            } => {
                if defer_nodata_fill {
                    cogzilla_kernel::write_terrain_plane_rgba(
                        rgba,
                        &self.planes[0][..self.npix],
                        self.alpha,
                        algorithm,
                        [0; 4],
                    );
                } else {
                    paint_terrain_plane_rgba(
                        rgba,
                        &self.planes[0][..self.npix],
                        self.alpha,
                        algorithm,
                        color_formula,
                    );
                }
            }
        }
        if let PostFinish::Rgba {
            formula,
            terrain_fill,
        } = self.finish
        {
            apply_post_rgba_color_formula(rgba, formula, terrain_fill);
        }
    }
}
