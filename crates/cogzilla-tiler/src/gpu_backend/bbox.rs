//! Bbox dispatch entrypoint and single-band bbox GPU rendering.

use bytes::Bytes;
use cogzilla_gpu::{CoalescedJob, CoalescedOutput, GpuPixelOutput, pack_rgb_lut};
use cogzilla_kernel::{BandSource, OutputFormat, ResampleMode};

use super::*;

impl GpuBackend {
    pub(super) fn prepare_bbox_single_band(
        &self,
        cache_key: Option<SlabCacheKey>,
        coords: BboxCoordSource<'_>,
        src: &BandSource<'_>,
        out: StyledOutput<'_>,
        active: usize,
    ) -> Option<(CoalescedJob, GpuPixelOutput, usize, usize)> {
        let gpu_mode = self.resolve_eligible(GpuEligibility::resample_widened(
            out.style.resample,
            &coords,
        ))?;
        let (dst_w, dst_h, coord_upload_bytes) = coords.dims_and_upload_bytes()?;
        if dst_w == 0 || dst_h == 0 {
            return None;
        }
        let out_kind =
            styled_pixel_output_for_lut(out.style.format, out.return_mask, false, out.rgb_lut)?;
        let readback_bytes = match out_kind {
            GpuPixelOutput::IndexedU8 => dst_w * dst_h,
            GpuPixelOutput::Rgba8 => dst_w * dst_h * 4,
        };
        let (slab, base_col, base_row) = self.gate_and_resolve_single_band(
            cache_key,
            src,
            PolicyGate {
                op: gpu_mode.to_policy_op(),
                dst_pixels: dst_w * dst_h,
                coord_upload_bytes,
                readback_bytes,
                active,
            },
        )?;
        let lut_u32 = pack_rgb_lut(out.rgb_lut);
        let plan = to_owned_plan(
            coords,
            super::local_base(base_col, src.origin().col),
            super::local_base(base_row, src.origin().row),
        );
        Some((
            CoalescedJob::Colormap {
                slab,
                plan,
                mode: gpu_mode,
                rescale_min: out.style.rescale_min,
                rescale_max: out.style.rescale_max,
                lut_u32,
                output: out_kind.into(),
            },
            out_kind,
            dst_w,
            dst_h,
        ))
    }

    /// Unified GPU bbox/tile/crop render entry point across all band shapes and output modes.
    ///
    /// Replaces the 18 per-(band-shape × output-mode) `try_render_bbox_*` entry points with one
    /// `(bands, out)` dispatch table. Every filled cell delegates to its specialized fused GPU
    /// kernel; unfilled cells return `None` to fall back cleanly to the CPU path.
    pub(crate) fn try_render_bbox(
        &self,
        coords: BboxCoordSource<'_>,
        bands: &GpuBboxBands<'_>,
        out: &GpuBboxOutput<'_>,
    ) -> Option<GpuBboxResult> {
        match bands {
            GpuBboxBands::Single { cache_key, src } => match out {
                GpuBboxOutput::StyledLut {
                    style,
                    rgb_lut,
                    return_mask,
                } => self
                    .try_render_bbox_single_band_with_lut(
                        *cache_key,
                        coords,
                        src,
                        StyledOutput {
                            style,
                            rgb_lut,
                            return_mask: *return_mask,
                        },
                    )
                    .map(GpuBboxResult::Bytes),
                GpuBboxOutput::F32 { resample } => self
                    .try_render_bbox_single_band_f32(*cache_key, coords, src, *resample)
                    .map(GpuBboxResult::Bytes),
                GpuBboxOutput::Stats {
                    resample,
                    num_bins,
                    hist_range,
                    percentiles,
                } => self
                    .try_render_bbox_single_band_stats(
                        *cache_key,
                        coords,
                        src,
                        BboxStatsSpec {
                            resample: *resample,
                            num_bins: *num_bins,
                            hist_range: *hist_range,
                            percentiles,
                        },
                    )
                    .map(|s| GpuBboxResult::Stats(s.into())),
                _ => None,
            },
            GpuBboxBands::Dem { .. } | GpuBboxBands::DemFromExpr { .. } => {
                let (input, dem) = match bands {
                    GpuBboxBands::Dem {
                        cache_key,
                        src,
                        algorithm,
                        dx_m,
                        dy_m,
                    } => (
                        super::dem_terrain::DemInput::Single {
                            cache_key: *cache_key,
                            src,
                        },
                        DemTileParams {
                            algorithm: *algorithm,
                            pixel_size_x_m: *dx_m,
                            pixel_size_y_m: *dy_m,
                        },
                    ),
                    GpuBboxBands::DemFromExpr {
                        cache_key,
                        srcs,
                        prog,
                        algorithm,
                        dx_m,
                        dy_m,
                    } => (
                        super::dem_terrain::DemInput::Expr(ExprBands {
                            cache_key: *cache_key,
                            srcs,
                            prog,
                        }),
                        DemTileParams {
                            algorithm: *algorithm,
                            pixel_size_x_m: *dx_m,
                            pixel_size_y_m: *dy_m,
                        },
                    ),
                    _ => unreachable!(),
                };
                match out {
                    GpuBboxOutput::StyledLut {
                        style,
                        rgb_lut,
                        return_mask,
                    } => self
                        .try_render_bbox_dem_styled(
                            input,
                            coords,
                            dem,
                            StyledDemOutput {
                                styled: StyledOutput {
                                    style,
                                    rgb_lut,
                                    return_mask: *return_mask,
                                },
                                color_formula: None,
                            },
                        )
                        .map(GpuBboxResult::Bytes),
                    GpuBboxOutput::StyledShadedRelief {
                        style,
                        rgb_lut,
                        color_formula,
                        return_mask,
                    } => self
                        .try_render_bbox_dem_styled(
                            input,
                            coords,
                            dem,
                            StyledDemOutput {
                                styled: StyledOutput {
                                    style,
                                    rgb_lut,
                                    return_mask: *return_mask,
                                },
                                color_formula: *color_formula,
                            },
                        )
                        .map(GpuBboxResult::Bytes),
                    GpuBboxOutput::ShadedReliefF32 { style, rgb_lut } => self
                        .try_render_bbox_dem_shaded_relief_f32_input(
                            input, coords, dem, style, rgb_lut,
                        )
                        .map(GpuBboxResult::Bytes),
                    GpuBboxOutput::F32 { resample } => self
                        .try_render_bbox_dem_f32_input(input, coords, dem, *resample)
                        .map(GpuBboxResult::Bytes),
                    GpuBboxOutput::Stats {
                        resample,
                        num_bins,
                        hist_range,
                        percentiles,
                    } => self
                        .try_render_bbox_dem_stats_input(
                            input,
                            coords,
                            dem,
                            BboxStatsSpec {
                                resample: *resample,
                                num_bins: *num_bins,
                                hist_range: *hist_range,
                                percentiles,
                            },
                        )
                        .map(|s| GpuBboxResult::Stats(s.into())),
                    _ => None,
                }
            }
            GpuBboxBands::Terrain { .. } | GpuBboxBands::TerrainFromExpr { .. } => {
                let (input, algorithm) = match bands {
                    GpuBboxBands::Terrain {
                        cache_key,
                        src,
                        algorithm,
                    } => (
                        super::dem_terrain::DemInput::Single {
                            cache_key: *cache_key,
                            src,
                        },
                        *algorithm,
                    ),
                    GpuBboxBands::TerrainFromExpr {
                        cache_key,
                        srcs,
                        prog,
                        algorithm,
                    } => (
                        super::dem_terrain::DemInput::Expr(ExprBands {
                            cache_key: *cache_key,
                            srcs,
                            prog,
                        }),
                        *algorithm,
                    ),
                    _ => unreachable!(),
                };
                match out {
                    GpuBboxOutput::StyledTerrain {
                        resample,
                        format,
                        return_mask,
                    } => self
                        .try_render_bbox_terrain_input(
                            input,
                            coords,
                            TerrainOutputParams {
                                algorithm,
                                resample: *resample,
                                format: *format,
                            },
                            *return_mask,
                        )
                        .map(GpuBboxResult::Bytes),
                    GpuBboxOutput::F32 { resample } => self
                        .try_render_bbox_terrain_f32_input(input, coords, algorithm, *resample)
                        .map(GpuBboxResult::Bytes),
                    _ => None,
                }
            }
            GpuBboxBands::Spectral {
                cache_key,
                srcs,
                expr,
            } => match out {
                GpuBboxOutput::StyledLut {
                    style,
                    rgb_lut,
                    return_mask,
                } => self
                    .try_render_bbox_spectral_with_lut(
                        *cache_key,
                        coords,
                        srcs,
                        *expr,
                        StyledOutput {
                            style,
                            rgb_lut,
                            return_mask: *return_mask,
                        },
                    )
                    .map(GpuBboxResult::Bytes),
                GpuBboxOutput::F32 { resample } => self
                    .try_render_bbox_spectral_f32(*cache_key, coords, srcs, *expr, *resample)
                    .map(GpuBboxResult::Bytes),
                GpuBboxOutput::Stats {
                    resample,
                    num_bins,
                    hist_range,
                    percentiles,
                } => self
                    .try_render_bbox_spectral_stats(
                        *cache_key,
                        coords,
                        srcs,
                        *expr,
                        BboxStatsSpec {
                            resample: *resample,
                            num_bins: *num_bins,
                            hist_range: *hist_range,
                            percentiles,
                        },
                    )
                    .map(|s| GpuBboxResult::Stats(s.into())),
                _ => None,
            },
            GpuBboxBands::Expr {
                cache_key,
                srcs,
                prog,
            } => {
                let expr_bands = ExprBands {
                    cache_key: *cache_key,
                    srcs,
                    prog,
                };
                match out {
                    GpuBboxOutput::StyledLut {
                        style,
                        rgb_lut,
                        return_mask,
                    } => self
                        .try_render_bbox_expr_with_lut(
                            coords,
                            expr_bands,
                            StyledOutput {
                                style,
                                rgb_lut,
                                return_mask: *return_mask,
                            },
                        )
                        .map(GpuBboxResult::Bytes),
                    GpuBboxOutput::F32 { resample } => self
                        .try_render_bbox_expr_f32(*cache_key, coords, srcs, prog, *resample)
                        .map(GpuBboxResult::Bytes),
                    GpuBboxOutput::Stats {
                        resample,
                        num_bins,
                        hist_range,
                        percentiles,
                    } => self
                        .try_render_bbox_expr_stats(
                            coords,
                            expr_bands,
                            BboxStatsSpec {
                                resample: *resample,
                                num_bins: *num_bins,
                                hist_range: *hist_range,
                                percentiles,
                            },
                        )
                        .map(|s| GpuBboxResult::Stats(s.into())),
                    _ => None,
                }
            }
            GpuBboxBands::Rgb { cache_key, srcs } => match out {
                GpuBboxOutput::StyledRgb {
                    style,
                    color_formula,
                    return_mask,
                } => self
                    .try_render_bbox_rgb(
                        *cache_key,
                        coords,
                        srcs,
                        RgbRenderOpts {
                            style,
                            lupton: None,
                            color_formula: *color_formula,
                        },
                        *return_mask,
                    )
                    .map(GpuBboxResult::Bytes),
                GpuBboxOutput::StyledLuptonRgb {
                    params,
                    resample,
                    format,
                    color_formula,
                    return_mask,
                } => self
                    .try_render_bbox_lupton_rgb(
                        *cache_key,
                        coords,
                        srcs,
                        LuptonRenderOpts {
                            params,
                            resample: *resample,
                            format: *format,
                            color_formula: *color_formula,
                            return_mask: *return_mask,
                        },
                    )
                    .map(GpuBboxResult::Bytes),
                GpuBboxOutput::LuptonF32 { params, resample } => self
                    .try_render_bbox_lupton_rgb_f32(*cache_key, coords, srcs, params, *resample)
                    .map(GpuBboxResult::Bytes),
                _ => None,
            },
            GpuBboxBands::SarRgb { cache_key, srcs } => match out {
                GpuBboxOutput::StyledRgb {
                    style,
                    color_formula,
                    return_mask,
                } => self
                    .try_render_bbox_sar_rgb(
                        *cache_key,
                        coords,
                        srcs,
                        RgbRenderOpts {
                            style,
                            lupton: None,
                            color_formula: *color_formula,
                        },
                        *return_mask,
                    )
                    .map(GpuBboxResult::Bytes),
                _ => None,
            },
            GpuBboxBands::ExprRgb {
                cache_key,
                unique_bands,
                srcs,
                progs,
            } => {
                let expr_rgb = ExprRgbBands {
                    cache_key: *cache_key,
                    unique_bands,
                    srcs,
                    progs,
                };
                match out {
                    GpuBboxOutput::StyledRgb {
                        style,
                        color_formula,
                        return_mask,
                    } => self
                        .try_render_bbox_expr_rgb(
                            coords,
                            expr_rgb,
                            RgbRenderOpts {
                                style,
                                lupton: None,
                                color_formula: *color_formula,
                            },
                            *return_mask,
                        )
                        .map(GpuBboxResult::Bytes),
                    GpuBboxOutput::F32 { resample } => self
                        .try_render_bbox_expr_rgb_f32(coords, expr_rgb, *resample)
                        .map(GpuBboxResult::Bytes),
                    _ => None,
                }
            }
            GpuBboxBands::MultiBand { cache_key, srcs } => match out {
                GpuBboxOutput::F32 { resample } => self
                    .try_render_bbox_multiband_f32(*cache_key, coords, srcs, *resample)
                    .map(GpuBboxResult::Bytes),
                _ => None,
            },
            GpuBboxBands::Speckle {
                cache_key,
                srcs,
                algorithm,
                post,
            } => {
                let spec = SpeckleFilterSpec {
                    algorithm: *algorithm,
                    post: *post,
                };
                match out {
                    GpuBboxOutput::StyledLut {
                        style,
                        rgb_lut,
                        return_mask,
                    } => self
                        .try_render_bbox_speckle_with_lut(
                            *cache_key,
                            coords,
                            srcs,
                            spec,
                            StyledOutput {
                                style,
                                rgb_lut,
                                return_mask: *return_mask,
                            },
                        )
                        .map(GpuBboxResult::Bytes),
                    GpuBboxOutput::StyledRgb {
                        style,
                        color_formula,
                        return_mask,
                    } => self
                        .try_render_bbox_speckle_rgb(
                            *cache_key,
                            coords,
                            srcs,
                            spec,
                            RgbRenderOpts {
                                style,
                                lupton: None,
                                color_formula: *color_formula,
                            },
                            *return_mask,
                        )
                        .map(GpuBboxResult::Bytes),
                    GpuBboxOutput::F32 { resample } => self
                        .try_render_bbox_speckle_f32(*cache_key, coords, srcs, spec, *resample)
                        .map(GpuBboxResult::Bytes),
                    GpuBboxOutput::Stats {
                        resample,
                        num_bins,
                        hist_range,
                        percentiles,
                    } => self
                        .try_render_bbox_speckle_stats(
                            *cache_key,
                            coords,
                            srcs,
                            spec,
                            BboxStatsSpec {
                                resample: *resample,
                                num_bins: *num_bins,
                                hist_range: *hist_range,
                                percentiles,
                            },
                        )
                        .map(|s| GpuBboxResult::Stats(s.into())),
                    _ => None,
                }
            }
            GpuBboxBands::Pansharpen {
                ms_cache_key,
                ms_srcs,
                pan_cog_id,
                pan_ifd_idx,
                pan_decode_mask,
                pan_band0,
                pan_src,
            } => {
                let (
                    params,
                    ms_resample,
                    pan_resample,
                    rescale_min,
                    rescale_max,
                    format,
                    color_formula,
                    return_mask,
                ) = match out {
                    GpuBboxOutput::StyledPansharpen {
                        params,
                        ms_resample,
                        pan_resample,
                        rescale_min,
                        rescale_max,
                        format,
                        color_formula,
                        return_mask,
                    } => (
                        params,
                        *ms_resample,
                        *pan_resample,
                        *rescale_min,
                        *rescale_max,
                        *format,
                        *color_formula,
                        *return_mask,
                    ),
                    GpuBboxOutput::PansharpenF32 {
                        params,
                        ms_resample,
                        pan_resample,
                    } => (
                        params,
                        *ms_resample,
                        *pan_resample,
                        [0.0; 3],
                        [1.0; 3],
                        OutputFormat::RawF32,
                        None,
                        false,
                    ),
                    _ => return None,
                };
                self.try_render_pansharpen_dual(&PansharpenDualRequest {
                    ms_cache_key: *ms_cache_key,
                    ms_coords: coords,
                    ms_srcs,
                    pan_cog_id: *pan_cog_id,
                    pan_ifd_idx: *pan_ifd_idx,
                    pan_decode_mask: *pan_decode_mask,
                    pan_band0: *pan_band0,
                    pan_coords: coords,
                    pan_src,
                    params,
                    ms_resample,
                    pan_resample,
                    rescale_min,
                    rescale_max,
                    format,
                    color_formula,
                    return_mask,
                })
                .map(GpuBboxResult::Bytes)
            }
        }
    }

    /// Single-band GPU render with an explicit 256-entry RGB LUT (supporting `CustomColormapLookup`
    /// and zero-cost `ColorFormula` folding).
    pub(super) fn try_render_bbox_single_band_with_lut(
        &self,
        cache_key: Option<SlabCacheKey>,
        coords: BboxCoordSource<'_>,
        src: &BandSource<'_>,
        out: StyledOutput<'_>,
    ) -> Option<Bytes> {
        let ticket = self.admit()?;
        let active = ticket.active();
        let (job, out_kind, dst_w, dst_h) =
            self.prepare_bbox_single_band(cache_key, coords, src, out, active)?;
        self.submit_styled(job, out_kind, (dst_w, dst_h), out)
    }

    /// Prepare an owned GPU job for ALL supported `(GpuBboxBands, GpuBboxOutput)` combinations
    /// so callers of any size can drop borrowed samplers and CPU permits before awaiting GPU
    /// execution via [`Self::await_prepared_bbox_job`] (#3403).
    pub(crate) fn prepare_bbox_job(
        &self,
        coords: BboxCoordSource<'_>,
        bands: &GpuBboxBands<'_>,
        out: &GpuBboxOutput<'_>,
    ) -> Option<PreparedGpuBboxJob> {
        let active = self.in_flight().saturating_add(1);
        let styled_post = |out_kind,
                           dst_w,
                           dst_h,
                           style: &SingleBandStyle,
                           rgb_lut: &[[u8; 3]; 256],
                           return_mask| {
            match out_kind {
                GpuPixelOutput::IndexedU8 => PreparedGpuBboxPost::StyledIndexed {
                    dst_w,
                    dst_h,
                    rgb_lut: Box::new(*rgb_lut),
                },
                GpuPixelOutput::Rgba8 => PreparedGpuBboxPost::Rgba {
                    dst_w,
                    dst_h,
                    format: style.format,
                    return_mask,
                },
            }
        };
        match (bands, out) {
            (GpuBboxBands::Single { cache_key, src }, GpuBboxOutput::F32 { resample }) => {
                let job =
                    self.prepare_bbox_single_band_f32(*cache_key, coords, src, *resample, active)?;
                Some(PreparedGpuBboxJob {
                    job,
                    post: PreparedGpuBboxPost::RawF32,
                })
            }
            (
                GpuBboxBands::Single { cache_key, src },
                GpuBboxOutput::StyledLut {
                    style,
                    rgb_lut,
                    return_mask,
                },
            ) => {
                let (job, out_kind, dst_w, dst_h) = self.prepare_bbox_single_band(
                    *cache_key,
                    coords,
                    src,
                    StyledOutput {
                        style,
                        rgb_lut,
                        return_mask: *return_mask,
                    },
                    active,
                )?;
                Some(PreparedGpuBboxJob {
                    job,
                    post: styled_post(out_kind, dst_w, dst_h, style, rgb_lut, *return_mask),
                })
            }
            (GpuBboxBands::MultiBand { cache_key, srcs }, GpuBboxOutput::F32 { resample }) => {
                let job =
                    self.prepare_bbox_multiband_f32(*cache_key, coords, srcs, *resample, active)?;
                Some(PreparedGpuBboxJob {
                    job,
                    post: PreparedGpuBboxPost::RawF32,
                })
            }
            (GpuBboxBands::Dem { .. } | GpuBboxBands::DemFromExpr { .. }, out) => {
                let (input, dem) = match bands {
                    GpuBboxBands::Dem {
                        cache_key,
                        src,
                        algorithm,
                        dx_m,
                        dy_m,
                    } => (
                        super::dem_terrain::DemInput::Single {
                            cache_key: *cache_key,
                            src,
                        },
                        DemTileParams {
                            algorithm: *algorithm,
                            pixel_size_x_m: *dx_m,
                            pixel_size_y_m: *dy_m,
                        },
                    ),
                    GpuBboxBands::DemFromExpr {
                        cache_key,
                        srcs,
                        prog,
                        algorithm,
                        dx_m,
                        dy_m,
                    } => (
                        super::dem_terrain::DemInput::Expr(ExprBands {
                            cache_key: *cache_key,
                            srcs,
                            prog,
                        }),
                        DemTileParams {
                            algorithm: *algorithm,
                            pixel_size_x_m: *dx_m,
                            pixel_size_y_m: *dy_m,
                        },
                    ),
                    _ => unreachable!(),
                };
                match out {
                    GpuBboxOutput::F32 { resample } => {
                        let job =
                            self.prepare_bbox_dem_f32_input(input, coords, dem, *resample, active)?;
                        Some(PreparedGpuBboxJob {
                            job,
                            post: PreparedGpuBboxPost::RawF32,
                        })
                    }
                    GpuBboxOutput::ShadedReliefF32 { style, rgb_lut } => {
                        let job = self.prepare_bbox_dem_shaded_relief_f32_input(
                            input, coords, dem, style, rgb_lut, active,
                        )?;
                        Some(PreparedGpuBboxJob {
                            job,
                            post: PreparedGpuBboxPost::RawF32,
                        })
                    }
                    GpuBboxOutput::StyledLut {
                        style,
                        rgb_lut,
                        return_mask,
                    } => {
                        let (job, out_kind, dst_w, dst_h) = self.prepare_bbox_dem_input(
                            input,
                            coords,
                            dem,
                            StyledDemOutput {
                                styled: StyledOutput {
                                    style,
                                    rgb_lut,
                                    return_mask: *return_mask,
                                },
                                color_formula: None,
                            },
                            active,
                        )?;
                        Some(PreparedGpuBboxJob {
                            job,
                            post: styled_post(out_kind, dst_w, dst_h, style, rgb_lut, *return_mask),
                        })
                    }
                    GpuBboxOutput::StyledShadedRelief {
                        style,
                        rgb_lut,
                        color_formula,
                        return_mask,
                    } => {
                        let (job, out_kind, dst_w, dst_h) = self.prepare_bbox_dem_input(
                            input,
                            coords,
                            dem,
                            StyledDemOutput {
                                styled: StyledOutput {
                                    style,
                                    rgb_lut,
                                    return_mask: *return_mask,
                                },
                                color_formula: *color_formula,
                            },
                            active,
                        )?;
                        Some(PreparedGpuBboxJob {
                            job,
                            post: styled_post(out_kind, dst_w, dst_h, style, rgb_lut, *return_mask),
                        })
                    }
                    _ => None,
                }
            }
            (GpuBboxBands::Terrain { .. } | GpuBboxBands::TerrainFromExpr { .. }, out) => {
                let (input, algorithm) = match bands {
                    GpuBboxBands::Terrain {
                        cache_key,
                        src,
                        algorithm,
                    } => (
                        super::dem_terrain::DemInput::Single {
                            cache_key: *cache_key,
                            src,
                        },
                        *algorithm,
                    ),
                    GpuBboxBands::TerrainFromExpr {
                        cache_key,
                        srcs,
                        prog,
                        algorithm,
                    } => (
                        super::dem_terrain::DemInput::Expr(ExprBands {
                            cache_key: *cache_key,
                            srcs,
                            prog,
                        }),
                        *algorithm,
                    ),
                    _ => unreachable!(),
                };
                match out {
                    GpuBboxOutput::StyledTerrain {
                        resample,
                        format,
                        return_mask,
                    } => {
                        let (job, dst_w, dst_h) = self.prepare_bbox_terrain_input(
                            input,
                            coords,
                            TerrainOutputParams {
                                algorithm,
                                resample: *resample,
                                format: *format,
                            },
                            active,
                        )?;
                        Some(PreparedGpuBboxJob {
                            job,
                            post: PreparedGpuBboxPost::Rgba {
                                dst_w,
                                dst_h,
                                format: *format,
                                return_mask: *return_mask,
                            },
                        })
                    }
                    GpuBboxOutput::F32 { resample } => {
                        let job = self.prepare_bbox_terrain_f32_input(
                            input, coords, algorithm, *resample, active,
                        )?;
                        Some(PreparedGpuBboxJob {
                            job,
                            post: PreparedGpuBboxPost::RawF32,
                        })
                    }
                    _ => None,
                }
            }
            (
                GpuBboxBands::Spectral {
                    cache_key,
                    srcs,
                    expr,
                },
                out,
            ) => {
                let instrs = Self::compile_spectral_to_gpu(*expr)?;
                match out {
                    GpuBboxOutput::StyledLut {
                        style,
                        rgb_lut,
                        return_mask,
                    } => {
                        let (job, out_kind, dst_w, dst_h) = self.prepare_bbox_instrs(
                            *cache_key,
                            coords,
                            srcs,
                            &instrs,
                            StyledOutput {
                                style,
                                rgb_lut,
                                return_mask: *return_mask,
                            },
                            active,
                        )?;
                        Some(PreparedGpuBboxJob {
                            job,
                            post: styled_post(out_kind, dst_w, dst_h, style, rgb_lut, *return_mask),
                        })
                    }
                    GpuBboxOutput::F32 { resample } => {
                        let job = self.prepare_bbox_instrs_f32(
                            *cache_key, coords, srcs, &instrs, *resample, active,
                        )?;
                        Some(PreparedGpuBboxJob {
                            job,
                            post: PreparedGpuBboxPost::RawF32,
                        })
                    }
                    _ => None,
                }
            }
            (
                GpuBboxBands::Expr {
                    cache_key,
                    srcs,
                    prog,
                },
                out,
            ) => {
                let instrs = self.resolve_eligible(GpuEligibility::expr(prog))?;
                match out {
                    GpuBboxOutput::StyledLut {
                        style,
                        rgb_lut,
                        return_mask,
                    } => {
                        let (job, out_kind, dst_w, dst_h) = self.prepare_bbox_instrs(
                            *cache_key,
                            coords,
                            srcs,
                            &instrs,
                            StyledOutput {
                                style,
                                rgb_lut,
                                return_mask: *return_mask,
                            },
                            active,
                        )?;
                        Some(PreparedGpuBboxJob {
                            job,
                            post: styled_post(out_kind, dst_w, dst_h, style, rgb_lut, *return_mask),
                        })
                    }
                    GpuBboxOutput::F32 { resample } => {
                        let job = self.prepare_bbox_instrs_f32(
                            *cache_key, coords, srcs, &instrs, *resample, active,
                        )?;
                        Some(PreparedGpuBboxJob {
                            job,
                            post: PreparedGpuBboxPost::RawF32,
                        })
                    }
                    _ => None,
                }
            }
            (
                GpuBboxBands::Rgb { cache_key, srcs },
                GpuBboxOutput::StyledRgb {
                    style,
                    color_formula,
                    return_mask,
                },
            ) => {
                let (job, dst_w, dst_h) = self.prepare_bbox_rgb(
                    *cache_key,
                    coords,
                    srcs,
                    RgbRenderOpts {
                        style,
                        lupton: None,
                        color_formula: *color_formula,
                    },
                    active,
                )?;
                Some(PreparedGpuBboxJob {
                    job,
                    post: PreparedGpuBboxPost::Rgba {
                        dst_w,
                        dst_h,
                        format: style.format,
                        return_mask: *return_mask,
                    },
                })
            }
            (
                GpuBboxBands::Rgb { cache_key, srcs },
                GpuBboxOutput::StyledLuptonRgb {
                    params,
                    resample,
                    format,
                    color_formula,
                    return_mask,
                },
            ) => {
                let style = RgbStyle {
                    rescale_min: params.minimum,
                    rescale_max: [0.0; 3],
                    resample: *resample,
                    format: *format,
                };
                let (job, dst_w, dst_h) = self.prepare_bbox_rgb(
                    *cache_key,
                    coords,
                    srcs,
                    RgbRenderOpts {
                        style: &style,
                        lupton: Some(params),
                        color_formula: *color_formula,
                    },
                    active,
                )?;
                Some(PreparedGpuBboxJob {
                    job,
                    post: PreparedGpuBboxPost::Rgba {
                        dst_w,
                        dst_h,
                        format: *format,
                        return_mask: *return_mask,
                    },
                })
            }
            (
                GpuBboxBands::Rgb { cache_key, srcs },
                GpuBboxOutput::LuptonF32 { params, resample },
            ) => {
                let job = self.prepare_bbox_lupton_rgb_f32(
                    *cache_key, coords, srcs, params, *resample, active,
                )?;
                Some(PreparedGpuBboxJob {
                    job,
                    post: PreparedGpuBboxPost::RawF32,
                })
            }
            (
                GpuBboxBands::SarRgb { cache_key, srcs },
                GpuBboxOutput::StyledRgb {
                    style,
                    color_formula,
                    return_mask,
                },
            ) => {
                let (job, dst_w, dst_h) = self.prepare_bbox_sar_rgb(
                    *cache_key,
                    coords,
                    srcs,
                    RgbRenderOpts {
                        style,
                        lupton: None,
                        color_formula: *color_formula,
                    },
                    active,
                )?;
                Some(PreparedGpuBboxJob {
                    job,
                    post: PreparedGpuBboxPost::Rgba {
                        dst_w,
                        dst_h,
                        format: style.format,
                        return_mask: *return_mask,
                    },
                })
            }
            (
                GpuBboxBands::ExprRgb {
                    cache_key,
                    unique_bands,
                    srcs,
                    progs,
                },
                out,
            ) => {
                let expr_rgb = ExprRgbBands {
                    cache_key: *cache_key,
                    unique_bands,
                    srcs,
                    progs,
                };
                match out {
                    GpuBboxOutput::StyledRgb {
                        style,
                        color_formula,
                        return_mask,
                    } => {
                        let (job, dst_w, dst_h) = self.prepare_bbox_expr_rgb(
                            coords,
                            expr_rgb,
                            RgbRenderOpts {
                                style,
                                lupton: None,
                                color_formula: *color_formula,
                            },
                            active,
                        )?;
                        Some(PreparedGpuBboxJob {
                            job,
                            post: PreparedGpuBboxPost::Rgba {
                                dst_w,
                                dst_h,
                                format: style.format,
                                return_mask: *return_mask,
                            },
                        })
                    }
                    GpuBboxOutput::F32 { resample } => {
                        let job =
                            self.prepare_bbox_expr_rgb_f32(coords, expr_rgb, *resample, active)?;
                        Some(PreparedGpuBboxJob {
                            job,
                            post: PreparedGpuBboxPost::RawF32,
                        })
                    }
                    _ => None,
                }
            }
            (
                GpuBboxBands::Speckle {
                    cache_key,
                    srcs,
                    algorithm,
                    post,
                },
                out,
            ) => {
                let spec = SpeckleFilterSpec {
                    algorithm: *algorithm,
                    post: *post,
                };
                match out {
                    GpuBboxOutput::StyledLut {
                        style,
                        rgb_lut,
                        return_mask,
                    } => {
                        let (job, out_kind, dst_w, dst_h) = self.prepare_bbox_speckle_lut(
                            *cache_key,
                            coords,
                            srcs,
                            spec,
                            StyledOutput {
                                style,
                                rgb_lut,
                                return_mask: *return_mask,
                            },
                            active,
                        )?;
                        Some(PreparedGpuBboxJob {
                            job,
                            post: styled_post(out_kind, dst_w, dst_h, style, rgb_lut, *return_mask),
                        })
                    }
                    GpuBboxOutput::StyledRgb {
                        style,
                        color_formula,
                        return_mask,
                    } => {
                        let (job, dst_w, dst_h) = self.prepare_bbox_speckle_rgb(
                            *cache_key,
                            coords,
                            srcs,
                            spec,
                            RgbRenderOpts {
                                style,
                                lupton: None,
                                color_formula: *color_formula,
                            },
                            active,
                        )?;
                        Some(PreparedGpuBboxJob {
                            job,
                            post: PreparedGpuBboxPost::Rgba {
                                dst_w,
                                dst_h,
                                format: style.format,
                                return_mask: *return_mask,
                            },
                        })
                    }
                    GpuBboxOutput::F32 { resample } => {
                        let (job, _, _) = self.prepare_bbox_speckle_f32(
                            *cache_key, coords, srcs, spec, *resample, active,
                        )?;
                        Some(PreparedGpuBboxJob {
                            job,
                            post: PreparedGpuBboxPost::RawF32,
                        })
                    }
                    _ => None,
                }
            }
            (
                GpuBboxBands::Pansharpen {
                    ms_cache_key,
                    ms_srcs,
                    pan_cog_id,
                    pan_ifd_idx,
                    pan_decode_mask,
                    pan_band0,
                    pan_src,
                },
                out,
            ) => {
                let (
                    params,
                    ms_resample,
                    pan_resample,
                    rescale_min,
                    rescale_max,
                    format,
                    color_formula,
                    return_mask,
                ) = match out {
                    GpuBboxOutput::StyledPansharpen {
                        params,
                        ms_resample,
                        pan_resample,
                        rescale_min,
                        rescale_max,
                        format,
                        color_formula,
                        return_mask,
                    } => (
                        params,
                        *ms_resample,
                        *pan_resample,
                        *rescale_min,
                        *rescale_max,
                        *format,
                        *color_formula,
                        *return_mask,
                    ),
                    GpuBboxOutput::PansharpenF32 {
                        params,
                        ms_resample,
                        pan_resample,
                    } => (
                        params,
                        *ms_resample,
                        *pan_resample,
                        [0.0; 3],
                        [1.0; 3],
                        OutputFormat::RawF32,
                        None,
                        false,
                    ),
                    _ => return None,
                };
                self.prepare_pansharpen_dual(
                    &PansharpenDualRequest {
                        ms_cache_key: *ms_cache_key,
                        ms_coords: coords,
                        ms_srcs,
                        pan_cog_id: *pan_cog_id,
                        pan_ifd_idx: *pan_ifd_idx,
                        pan_decode_mask: *pan_decode_mask,
                        pan_band0: *pan_band0,
                        pan_coords: coords,
                        pan_src,
                        params,
                        ms_resample,
                        pan_resample,
                        rescale_min,
                        rescale_max,
                        format,
                        color_formula,
                        return_mask,
                    },
                    active,
                )
            }
            _ => None,
        }
    }

    pub(super) fn prepare_bbox_single_band_f32(
        &self,
        cache_key: Option<SlabCacheKey>,
        coords: BboxCoordSource<'_>,
        src: &BandSource<'_>,
        resample: ResampleMode,
        active: usize,
    ) -> Option<CoalescedJob> {
        let gpu_mode =
            self.resolve_eligible(GpuEligibility::resample_widened(resample, &coords))?;
        let (dst_w, dst_h, coord_upload_bytes) = coords.dims_and_upload_bytes()?;
        if dst_w == 0 || dst_h == 0 {
            return None;
        }
        let (slab, base_col, base_row) = self.gate_and_resolve_single_band(
            cache_key,
            src,
            PolicyGate {
                op: gpu_mode.to_policy_op(),
                dst_pixels: dst_w * dst_h,
                coord_upload_bytes,
                readback_bytes: dst_w * dst_h * 4,
                active,
            },
        )?;
        let plan = to_owned_plan(
            coords,
            super::local_base(base_col, src.origin().col),
            super::local_base(base_row, src.origin().row),
        );
        Some(CoalescedJob::Colormap {
            slab,
            plan,
            mode: gpu_mode,
            rescale_min: 0.0,
            rescale_max: 1.0,
            lut_u32: [0u32; 256],
            output: CoalescedOutput::RawF32,
        })
    }

    /// Attempt GPU-accelerated raw `f32` single-band resampling for `.npy`, `.tif`, `.f32`,
    /// and multi-scene mosaic scene fetches across `Separable`, `Grid2D`, and `Exact2D`.
    pub(super) fn try_render_bbox_single_band_f32(
        &self,
        cache_key: Option<SlabCacheKey>,
        coords: BboxCoordSource<'_>,
        src: &BandSource<'_>,
        resample: ResampleMode,
    ) -> Option<Bytes> {
        let ticket = self.admit()?;
        let active = ticket.active();
        let job = self.prepare_bbox_single_band_f32(cache_key, coords, src, resample, active)?;
        let raw = self.submit_coalesced_sync(job, cogzilla_gpu::WorkClass::Auto)?;
        Some(Bytes::from(raw))
    }
}

#[cfg(test)]
mod tests;
