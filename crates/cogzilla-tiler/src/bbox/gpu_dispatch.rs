//! Unified GPU dispatch for bbox renders (fused stats, raw f32/npy, and styled RGBA).

use std::cell::Cell;

use crate::shims::ExprProgram;
use bytes::Bytes;
use cogzilla_kernel::{
    BandSource, ColorFormula, ColormapName, CustomColormapLookup, DemAlgorithm, OutputFormat,
    RgbStyle, SingleBandStyle, SpeckleAlgorithm, SpectralExpr,
};

use crate::gpu::{
    BboxCoordSource, DecodeMask, GpuBackend, GpuBboxBands, GpuBboxOutput, GpuBboxResult,
    MultiBandCacheKey, PreparedGpuBboxJob, SlabCacheKey,
};
use crate::plan::RenderStyle;

use super::sampler::BboxSampler;

pub(super) struct GpuBboxDispatcher<'a> {
    pub gpu: &'a GpuBackend,
    pub sampler: &'a BboxSampler<'a>,
    pub coords: BboxCoordSource<'a>,
    pub primary_id: u64,
    pub asset_ids: &'a [u64],
    pub asset_decode_masks: &'a [DecodeMask],
    pub ifd_idx: usize,
    pub decode_mask: DecodeMask,
    pub format: OutputFormat,
    pub return_mask: bool,
    pub custom_lut: Option<&'a CustomColormapLookup>,
    pub color_formula: Option<&'a ColorFormula>,
    pub attempted: Cell<bool>,
}

impl<'a> GpuBboxDispatcher<'a> {
    pub(super) fn fallback_decision(&self) -> crate::dispatch::GpuDecision {
        if self.attempted.get() {
            crate::dispatch::GpuDecision::Declined
        } else {
            crate::dispatch::GpuDecision::NotAttempted
        }
    }
    fn single_band_key(&self, b1: u16) -> (u64, u16, DecodeMask) {
        if self.sampler.num_cogs > 1 {
            let slot = (b1.saturating_sub(1) as usize).min(self.asset_ids.len().saturating_sub(1));
            let mask = self
                .asset_decode_masks
                .get(slot)
                .copied()
                .unwrap_or(self.decode_mask);
            (self.asset_ids[slot], 0, mask)
        } else {
            (self.primary_id, b1.saturating_sub(1), self.decode_mask)
        }
    }

    fn mb_key(&self, b1s: &[u16], srcs: &[BandSource<'_>]) -> Option<MultiBandCacheKey> {
        (self.sampler.num_cogs == 1)
            .then(|| {
                GpuBackend::multiband_key(
                    self.primary_id,
                    self.ifd_idx,
                    self.decode_mask,
                    b1s,
                    srcs,
                )
            })
            .flatten()
    }

    fn with_single_src<R>(
        &self,
        b1: u16,
        f: impl FnOnce(Option<SlabCacheKey>, &BandSource<'_>) -> Option<R>,
    ) -> Option<R> {
        let refs = self.sampler.band_refs(b1);
        let src = self.sampler.make_src(&refs);
        let (cid, b0, decode_mask) = self.single_band_key(b1);
        f(
            GpuBackend::cog_slab_key(cid, self.ifd_idx, decode_mask, b0, &src),
            &src,
        )
    }

    fn with_band_srcs<R>(
        &self,
        b1s: &[u16],
        f: impl FnOnce(Option<MultiBandCacheKey>, &[BandSource<'_>]) -> Option<R>,
    ) -> Option<R> {
        let ref_vecs: Vec<_> = b1s.iter().map(|&b| self.sampler.band_refs(b)).collect();
        let srcs: Vec<_> = ref_vecs.iter().map(|r| self.sampler.make_src(r)).collect();
        f(self.mb_key(b1s, &srcs), &srcs)
    }

    fn render(&self, bands: &GpuBboxBands<'_>, out: &GpuBboxOutput<'_>) -> Option<GpuBboxResult> {
        self.attempted.set(true);
        self.gpu.try_render_bbox(self.coords, bands, out)
    }

    fn prepare(
        &self,
        bands: &GpuBboxBands<'_>,
        out: &GpuBboxOutput<'_>,
    ) -> Option<PreparedGpuBboxJob> {
        self.attempted.set(true);
        self.gpu.prepare_bbox_job(self.coords, bands, out)
    }

    fn dispatch_single(&self, b1: u16, out: &GpuBboxOutput<'_>) -> Option<GpuBboxResult> {
        self.with_single_src(b1, |cache_key, src| {
            self.render(&GpuBboxBands::Single { cache_key, src }, out)
        })
    }

    fn dispatch_expr(&self, prog: &ExprProgram, out: &GpuBboxOutput<'_>) -> Option<GpuBboxResult> {
        self.with_band_srcs(&prog.used_bands, |cache_key, srcs| {
            self.render(
                &GpuBboxBands::Expr {
                    cache_key,
                    srcs,
                    prog,
                },
                out,
            )
        })
    }

    fn dispatch_expr_rgb(
        &self,
        progs: &[ExprProgram; 3],
        out: &GpuBboxOutput<'_>,
    ) -> Option<GpuBboxResult> {
        let mut unique_bands: Vec<u16> = Vec::new();
        for prog in progs {
            for &b in &prog.used_bands {
                if !unique_bands.contains(&b) {
                    unique_bands.push(b);
                }
            }
        }
        if !GpuBackend::supports_band_count(unique_bands.len()) {
            return None;
        }
        self.with_band_srcs(&unique_bands, |cache_key, srcs| {
            self.render(
                &GpuBboxBands::ExprRgb {
                    cache_key,
                    unique_bands: &unique_bands,
                    srcs,
                    progs,
                },
                out,
            )
        })
    }

    fn dispatch_dem(
        &self,
        band_1based: u16,
        algorithm: DemAlgorithm,
        dx_m: f32,
        dy_m: f32,
        math: Option<&ExprProgram>,
        out: &GpuBboxOutput<'_>,
    ) -> Option<GpuBboxResult> {
        match math {
            None => self.with_single_src(band_1based, |cache_key, src| {
                self.render(
                    &GpuBboxBands::Dem {
                        cache_key,
                        src,
                        algorithm,
                        dx_m,
                        dy_m,
                    },
                    out,
                )
            }),
            Some(prog) => self.with_band_srcs(&prog.used_bands, |cache_key, srcs| {
                self.render(
                    &GpuBboxBands::DemFromExpr {
                        cache_key,
                        srcs,
                        prog,
                        algorithm,
                        dx_m,
                        dy_m,
                    },
                    out,
                )
            }),
        }
    }

    fn dispatch_terrain(
        &self,
        band_1based: u16,
        algorithm: DemAlgorithm,
        math: Option<&ExprProgram>,
        out: &GpuBboxOutput<'_>,
    ) -> Option<GpuBboxResult> {
        match math {
            None => self.with_single_src(band_1based, |cache_key, src| {
                self.render(
                    &GpuBboxBands::Terrain {
                        cache_key,
                        src,
                        algorithm,
                    },
                    out,
                )
            }),
            Some(prog) => self.with_band_srcs(&prog.used_bands, |cache_key, srcs| {
                self.render(
                    &GpuBboxBands::TerrainFromExpr {
                        cache_key,
                        srcs,
                        prog,
                        algorithm,
                    },
                    out,
                )
            }),
        }
    }

    fn dispatch_spectral(
        &self,
        expr: SpectralExpr,
        b1s: &[u16],
        out: &GpuBboxOutput<'_>,
    ) -> Option<GpuBboxResult> {
        self.with_band_srcs(b1s, |cache_key, srcs| {
            self.render(
                &GpuBboxBands::Spectral {
                    cache_key,
                    srcs,
                    expr,
                },
                out,
            )
        })
    }

    fn dispatch_speckle(
        &self,
        b1s: &[u16],
        algorithm: SpeckleAlgorithm,
        post: Option<SpectralExpr>,
        out: &GpuBboxOutput<'_>,
    ) -> Option<GpuBboxResult> {
        self.with_band_srcs(b1s, |cache_key, srcs| {
            self.render(
                &GpuBboxBands::Speckle {
                    cache_key,
                    srcs,
                    algorithm,
                    post,
                },
                out,
            )
        })
    }

    fn dispatch_pansharpen(
        &self,
        bands_1based: &[u16; 5],
        band_count: u8,
        out: &GpuBboxOutput<'_>,
    ) -> Option<GpuBboxResult> {
        let count = usize::from(band_count);
        let ms_count = count.saturating_sub(1);
        let pan_b1 = bands_1based[count - 1];
        let pan_refs = self.sampler.band_refs(pan_b1);
        let pan_src = self.sampler.make_src(&pan_refs);
        let (pan_cog_id, pan_band0, pan_decode_mask) = self.single_band_key(pan_b1);
        self.with_band_srcs(&bands_1based[..ms_count], |ms_cache_key, ms_srcs| {
            self.render(
                &GpuBboxBands::Pansharpen {
                    ms_cache_key,
                    ms_srcs,
                    pan_cog_id,
                    pan_ifd_idx: self.ifd_idx,
                    pan_decode_mask,
                    pan_band0,
                    pan_src: &pan_src,
                },
                out,
            )
        })
    }

    fn single_style(&self, rescale: (f32, f32), colormap: ColormapName) -> SingleBandStyle {
        SingleBandStyle {
            rescale_min: rescale.0,
            rescale_max: rescale.1,
            colormap,
            resample: self.sampler.resample,
            format: self.format,
        }
    }

    fn rgb_style(&self, rescale_min: [f32; 3], rescale_max: [f32; 3]) -> RgbStyle {
        RgbStyle {
            rescale_min,
            rescale_max,
            resample: self.sampler.resample,
            format: self.format,
        }
    }

    pub(super) fn try_prepare_f32(&self, bands: &RenderStyle) -> Option<PreparedGpuBboxJob> {
        let f32_out = GpuBboxOutput::F32 {
            resample: self.sampler.resample,
        };
        match bands {
            RenderStyle::SingleBand { band_1based, .. } => self
                .with_single_src(*band_1based, |cache_key, src| {
                    self.prepare(&GpuBboxBands::Single { cache_key, src }, &f32_out)
                }),
            RenderStyle::Rgb {
                require_all_valid: false,
                bands_1based,
                ..
            } => self.with_band_srcs(bands_1based, |cache_key, srcs| {
                self.prepare(&GpuBboxBands::MultiBand { cache_key, srcs }, &f32_out)
            }),
            RenderStyle::MultiBand { bands_1based } if (1..=8).contains(&bands_1based.len()) => {
                self.with_band_srcs(bands_1based, |cache_key, srcs| {
                    self.prepare(&GpuBboxBands::MultiBand { cache_key, srcs }, &f32_out)
                })
            }
            RenderStyle::Dem {
                band_1based,
                algorithm,
                math,
                ..
            } => {
                let dem = self.sampler.resolve_dem(*algorithm);
                if dem.algorithm.is_colorized_rgba() {
                    return None;
                }
                if let Some(prog) = math.as_ref() {
                    self.with_band_srcs(&prog.used_bands, |cache_key, srcs| {
                        self.prepare(
                            &GpuBboxBands::DemFromExpr {
                                cache_key,
                                srcs,
                                prog,
                                algorithm: dem.algorithm,
                                dx_m: dem.dx_m,
                                dy_m: dem.dy_m,
                            },
                            &f32_out,
                        )
                    })
                } else {
                    self.with_single_src(*band_1based, |cache_key, src| {
                        self.prepare(
                            &GpuBboxBands::Dem {
                                cache_key,
                                src,
                                algorithm: dem.algorithm,
                                dx_m: dem.dx_m,
                                dy_m: dem.dy_m,
                            },
                            &f32_out,
                        )
                    })
                }
            }
            _ => None,
        }
    }

    pub(super) fn try_prepare_rgba(&self, bands: &RenderStyle) -> Option<PreparedGpuBboxJob> {
        match bands {
            RenderStyle::SingleBand {
                band_1based,
                rescale,
                colormap,
            } => {
                let rgb_lut = GpuBackend::resolve_styled_rgb_lut(
                    *colormap,
                    self.custom_lut,
                    self.color_formula,
                )?;
                let style = self.single_style(*rescale, *colormap);
                let out = GpuBboxOutput::StyledLut {
                    style: &style,
                    rgb_lut: &rgb_lut,
                    return_mask: self.return_mask,
                };
                self.with_single_src(*band_1based, |cache_key, src| {
                    self.prepare(&GpuBboxBands::Single { cache_key, src }, &out)
                })
            }
            RenderStyle::Rgb {
                require_all_valid: false,
                bands_1based,
                rescale_min,
                rescale_max,
            } if self.custom_lut.is_none() => {
                let style = self.rgb_style(*rescale_min, *rescale_max);
                let out = GpuBboxOutput::StyledRgb {
                    style: &style,
                    color_formula: self.color_formula,
                    return_mask: self.return_mask,
                };
                self.with_band_srcs(bands_1based, |cache_key, srcs| {
                    self.prepare(
                        &GpuBboxBands::Rgb {
                            cache_key,
                            srcs: srcs.try_into().ok()?,
                        },
                        &out,
                    )
                })
            }
            _ => None,
        }
    }

    pub(super) fn try_f32(&self, bands: &RenderStyle) -> Option<Bytes> {
        let f32_out = GpuBboxOutput::F32 {
            resample: self.sampler.resample,
        };
        let res = match bands {
            RenderStyle::SingleBand { band_1based, .. } => {
                self.dispatch_single(*band_1based, &f32_out)
            }
            RenderStyle::Dem {
                band_1based,
                algorithm,
                rescale,
                colormap,
                math,
            } => {
                let dem = self.sampler.resolve_dem(*algorithm);
                if dem.algorithm.is_colorized_rgba() {
                    GpuBackend::resolve_styled_rgb_lut(*colormap, self.custom_lut, None).and_then(
                        |rgb_lut| {
                            let style = self.single_style(*rescale, *colormap);
                            let sr_out = GpuBboxOutput::ShadedReliefF32 {
                                style: &style,
                                rgb_lut: &rgb_lut,
                            };
                            self.dispatch_dem(
                                *band_1based,
                                dem.algorithm,
                                dem.dx_m,
                                dem.dy_m,
                                math.as_ref(),
                                &sr_out,
                            )
                        },
                    )
                } else {
                    self.dispatch_dem(
                        *band_1based,
                        dem.algorithm,
                        dem.dx_m,
                        dem.dy_m,
                        math.as_ref(),
                        &f32_out,
                    )
                }
            }
            RenderStyle::Terrain {
                band_1based,
                algorithm,
                math,
            } if self.custom_lut.is_none() && self.color_formula.is_none() => {
                self.dispatch_terrain(*band_1based, *algorithm, math.as_ref(), &f32_out)
            }
            RenderStyle::ExprVm { prog, .. } => self.dispatch_expr(prog, &f32_out),
            RenderStyle::Spectral {
                expr, bands_1based, ..
            } => self.dispatch_spectral(*expr, &bands_1based[..expr.required_bands()], &f32_out),
            RenderStyle::Rgb {
                require_all_valid: false,
                bands_1based,
                ..
            } => self.with_band_srcs(bands_1based, |cache_key, srcs| {
                self.render(&GpuBboxBands::MultiBand { cache_key, srcs }, &f32_out)
            }),
            RenderStyle::LuptonRgb {
                bands_1based,
                params,
            } if self.custom_lut.is_none() => {
                self.with_band_srcs(bands_1based, |cache_key, srcs| {
                    let arr: &[BandSource<'_>; 3] = srcs.try_into().ok()?;
                    self.render(
                        &GpuBboxBands::Rgb {
                            cache_key,
                            srcs: arr,
                        },
                        &GpuBboxOutput::LuptonF32 {
                            params,
                            resample: self.sampler.resample,
                        },
                    )
                })
            }
            RenderStyle::MultiBand { bands_1based }
                if !bands_1based.is_empty() && bands_1based.len() <= 8 =>
            {
                self.with_band_srcs(bands_1based, |cache_key, srcs| {
                    self.render(&GpuBboxBands::MultiBand { cache_key, srcs }, &f32_out)
                })
            }
            // The RGB shader intersects validity. Preserve independent samples
            // for unmasked numeric output via the CPU path.
            RenderStyle::ExprRgb { progs, .. } if self.return_mask => {
                self.dispatch_expr_rgb(progs, &f32_out)
            }
            RenderStyle::Speckle {
                bands_1based,
                algorithm,
                post,
                ..
            } if !bands_1based.is_empty() && bands_1based.len() <= 8 => {
                self.dispatch_speckle(bands_1based, *algorithm, *post, &f32_out)
            }
            RenderStyle::Pansharpen {
                bands_1based,
                band_count,
                params,
                ms_resample,
                ..
            } => self.dispatch_pansharpen(
                bands_1based,
                *band_count,
                &GpuBboxOutput::PansharpenF32 {
                    params,
                    ms_resample: *ms_resample,
                    pan_resample: self.sampler.resample,
                },
            ),
            _ => None,
        };
        res.and_then(GpuBboxResult::into_bytes)
    }

    pub(super) fn try_rgba(&self, bands: &RenderStyle) -> Option<Bytes> {
        let with_lut =
            |rescale: (f32, f32),
             colormap: ColormapName,
             lut_cf: Option<&ColorFormula>,
             f: &dyn Fn(&GpuBboxOutput<'_>) -> Option<GpuBboxResult>| {
                GpuBackend::resolve_styled_rgb_lut(colormap, self.custom_lut, lut_cf).and_then(
                    |rgb_lut| {
                        let style = self.single_style(rescale, colormap);
                        f(&GpuBboxOutput::StyledLut {
                            style: &style,
                            rgb_lut: &rgb_lut,
                            return_mask: self.return_mask,
                        })
                    },
                )
            };
        let styled_rgb = |min: [f32; 3], max: [f32; 3]| {
            let style = self.rgb_style(min, max);
            move |f: &dyn Fn(&GpuBboxOutput<'_>) -> Option<GpuBboxResult>| {
                f(&GpuBboxOutput::StyledRgb {
                    style: &style,
                    color_formula: self.color_formula,
                    return_mask: self.return_mask,
                })
            }
        };
        let res = match bands {
            RenderStyle::SingleBand {
                band_1based,
                rescale,
                colormap,
            } => with_lut(*rescale, *colormap, self.color_formula, &|out| {
                self.dispatch_single(*band_1based, out)
            }),
            RenderStyle::Dem {
                band_1based,
                algorithm,
                rescale,
                colormap,
                math,
            } => {
                let dem = self.sampler.resolve_dem(*algorithm);
                let resolved = dem.algorithm;
                let (dx_m, dy_m) = (dem.dx_m, dem.dy_m);
                let lut_cf = (!resolved.is_colorized_rgba())
                    .then_some(self.color_formula)
                    .flatten();
                GpuBackend::resolve_styled_rgb_lut(*colormap, self.custom_lut, lut_cf).and_then(
                    |rgb_lut| {
                        let style = self.single_style(*rescale, *colormap);
                        let out_spec = if resolved.is_colorized_rgba() {
                            GpuBboxOutput::StyledShadedRelief {
                                style: &style,
                                rgb_lut: &rgb_lut,
                                color_formula: self.color_formula,
                                return_mask: self.return_mask,
                            }
                        } else {
                            GpuBboxOutput::StyledLut {
                                style: &style,
                                rgb_lut: &rgb_lut,
                                return_mask: self.return_mask,
                            }
                        };
                        self.dispatch_dem(
                            *band_1based,
                            resolved,
                            dx_m,
                            dy_m,
                            math.as_ref(),
                            &out_spec,
                        )
                    },
                )
            }
            RenderStyle::Terrain {
                band_1based,
                algorithm,
                math,
            } if self.custom_lut.is_none() && self.color_formula.is_none() => self
                .dispatch_terrain(
                    *band_1based,
                    *algorithm,
                    math.as_ref(),
                    &GpuBboxOutput::StyledTerrain {
                        resample: self.sampler.resample,
                        format: self.format,
                        return_mask: self.return_mask,
                    },
                ),
            RenderStyle::ExprVm {
                prog,
                rescale,
                colormap,
            } => with_lut(*rescale, *colormap, self.color_formula, &|out| {
                self.dispatch_expr(prog, out)
            }),
            RenderStyle::ExprRgb {
                progs,
                rescale_min,
                rescale_max,
            } if self.custom_lut.is_none() => {
                styled_rgb(*rescale_min, *rescale_max)(&|out| self.dispatch_expr_rgb(progs, out))
            }
            RenderStyle::Rgb {
                require_all_valid: false,
                bands_1based,
                rescale_min,
                rescale_max,
            } if self.custom_lut.is_none() => styled_rgb(*rescale_min, *rescale_max)(&|out| {
                self.with_band_srcs(bands_1based, |cache_key, srcs| {
                    let arr: &[BandSource<'_>; 3] = srcs.try_into().ok()?;
                    self.render(
                        &GpuBboxBands::Rgb {
                            cache_key,
                            srcs: arr,
                        },
                        out,
                    )
                })
            }),
            RenderStyle::SarRgb {
                bands_1based,
                rescale_min,
                rescale_max,
            } if self.custom_lut.is_none() => styled_rgb(*rescale_min, *rescale_max)(&|out| {
                self.with_band_srcs(bands_1based, |cache_key, srcs| {
                    let arr: &[BandSource<'_>; 2] = srcs.try_into().ok()?;
                    self.render(
                        &GpuBboxBands::SarRgb {
                            cache_key,
                            srcs: arr,
                        },
                        out,
                    )
                })
            }),
            RenderStyle::LuptonRgb {
                bands_1based,
                params,
            } if self.custom_lut.is_none() => {
                self.with_band_srcs(bands_1based, |cache_key, srcs| {
                    let arr: &[BandSource<'_>; 3] = srcs.try_into().ok()?;
                    self.render(
                        &GpuBboxBands::Rgb {
                            cache_key,
                            srcs: arr,
                        },
                        &GpuBboxOutput::StyledLuptonRgb {
                            params,
                            resample: self.sampler.resample,
                            format: self.format,
                            color_formula: self.color_formula,
                            return_mask: self.return_mask,
                        },
                    )
                })
            }
            RenderStyle::Spectral {
                expr,
                bands_1based,
                rescale,
                colormap,
            } => with_lut(*rescale, *colormap, self.color_formula, &|out| {
                self.dispatch_spectral(*expr, &bands_1based[..expr.required_bands()], out)
            }),
            RenderStyle::Speckle {
                bands_1based,
                algorithm,
                post,
                rescale_min,
                rescale_max,
                colormap,
            } if !bands_1based.is_empty() && bands_1based.len() <= 8 => {
                let out_3 = matches!(post, Some(SpectralExpr::SarRgb))
                    || (post.is_none() && bands_1based.len() >= 3);
                let out_1 = post.is_some() && !out_3 || (post.is_none() && bands_1based.len() == 1);
                if out_1 {
                    with_lut(
                        (rescale_min[0], rescale_max[0]),
                        *colormap,
                        self.color_formula,
                        &|out| self.dispatch_speckle(bands_1based, *algorithm, *post, out),
                    )
                } else if out_3 && self.custom_lut.is_none() {
                    styled_rgb(*rescale_min, *rescale_max)(&|out| {
                        self.dispatch_speckle(bands_1based, *algorithm, *post, out)
                    })
                } else {
                    None
                }
            }
            RenderStyle::Pansharpen {
                bands_1based,
                band_count,
                params,
                ms_resample,
                rescale_min,
                rescale_max,
            } if self.custom_lut.is_none() => self.dispatch_pansharpen(
                bands_1based,
                *band_count,
                &GpuBboxOutput::StyledPansharpen {
                    params,
                    ms_resample: *ms_resample,
                    pan_resample: self.sampler.resample,
                    rescale_min: *rescale_min,
                    rescale_max: *rescale_max,
                    format: self.format,
                    color_formula: self.color_formula,
                    return_mask: self.return_mask,
                },
            ),
            _ => None,
        };
        res.and_then(GpuBboxResult::into_bytes)
    }
}
