//! Bbox dispatch entrypoint and single-band bbox GPU rendering.

use cogzilla_gpu::{CoalescedJob, CoalescedOutput, GpuPixelOutput, pack_rgb_lut};
use cogzilla_kernel::{BandSource, OutputFormat, ResampleMode};

use super::dem_terrain::DemInput;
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
        let out_kind =
            styled_pixel_output_for_lut(out.style.format, out.return_mask, false, out.rgb_lut)?;
        let (slab, plan, dst_w, dst_h) = self.resolve_single_band_plan(
            cache_key,
            coords,
            src,
            gpu_mode.to_policy_op(),
            bytes_per_pixel(out_kind),
            active,
        )?;
        Some((
            CoalescedJob::Colormap {
                slab,
                plan,
                mode: gpu_mode,
                rescale_min: out.style.rescale_min,
                rescale_max: out.style.rescale_max,
                lut_u32: pack_rgb_lut(out.rgb_lut),
                output: out_kind.into(),
            },
            out_kind,
            dst_w,
            dst_h,
        ))
    }

    fn resolve_single_band_plan(
        &self,
        cache_key: Option<SlabCacheKey>,
        coords: BboxCoordSource<'_>,
        src: &BandSource<'_>,
        op: GpuOp,
        readback_bpp: usize,
        active: usize,
    ) -> Option<(Arc<GpuSlab>, OwnedCoordPlan, usize, usize)> {
        let (dst_w, dst_h, coord_upload_bytes) = coords.dims_and_upload_bytes()?;
        if dst_w == 0 || dst_h == 0 {
            return None;
        }
        let gate = PolicyGate {
            op,
            dst_pixels: dst_w * dst_h,
            coord_upload_bytes,
            readback_bytes: dst_w * dst_h * readback_bpp,
            active,
        };
        let (slab, plan) = self.gate_and_resolve_single_band(cache_key, coords, src, gate)?;
        Some((slab, plan, dst_w, dst_h))
    }

    /// Prepare an owned GPU job for ALL supported `(GpuBboxBands, GpuBboxOutput)` combinations
    /// so callers of any size can drop borrowed samplers and CPU permits before awaiting GPU
    /// execution via [`Self::await_prepared_bbox_job`] (#3403). Unsupported combinations return
    /// `None` to fall back cleanly to the CPU path.
    pub(crate) fn prepare_bbox_job(
        &self,
        coords: BboxCoordSource<'_>,
        bands: &GpuBboxBands<'_>,
        out: &GpuBboxOutput<'_>,
    ) -> Option<PreparedGpuBboxJob> {
        let active = self.in_flight().saturating_add(1);
        let raw_f32 = |job| PreparedGpuBboxJob {
            job,
            post: PreparedGpuBboxPost::RawF32,
        };
        let rgba = |(job, dst_w, dst_h), format, return_mask| PreparedGpuBboxJob {
            job,
            post: PreparedGpuBboxPost::Rgba {
                dst_w,
                dst_h,
                format,
                return_mask,
            },
        };
        let styled = |(job, out_kind, dst_w, dst_h), out: StyledOutput<'_>| match out_kind {
            GpuPixelOutput::IndexedU8 => PreparedGpuBboxJob {
                job,
                post: PreparedGpuBboxPost::StyledIndexed {
                    dst_w,
                    dst_h,
                    rgb_lut: Box::new(*out.rgb_lut),
                },
            },
            GpuPixelOutput::Rgba8 => rgba((job, dst_w, dst_h), out.style.format, out.return_mask),
        };
        let rgb_opts = |style, color_formula| RgbRenderOpts {
            style,
            lupton: None,
            color_formula,
        };
        // `StyledLut` is the one output shared by the single-band, DEM, expression and speckle arms.
        let lut_out = match *out {
            GpuBboxOutput::StyledLut {
                style,
                rgb_lut,
                return_mask,
            }
            | GpuBboxOutput::StyledShadedRelief {
                style,
                rgb_lut,
                return_mask,
                ..
            } => Some(StyledOutput {
                style,
                rgb_lut,
                return_mask,
            }),
            _ => None,
        };
        match (bands, out) {
            (&GpuBboxBands::Single { cache_key, src }, &GpuBboxOutput::F32 { resample }) => self
                .prepare_bbox_single_band_f32(cache_key, coords, src, resample, active)
                .map(raw_f32),
            (&GpuBboxBands::Single { cache_key, src }, GpuBboxOutput::StyledLut { .. }) => {
                let out = lut_out?;
                self.prepare_bbox_single_band(cache_key, coords, src, out, active)
                    .map(|job| styled(job, out))
            }
            (&GpuBboxBands::MultiBand { cache_key, srcs }, &GpuBboxOutput::F32 { resample }) => {
                self.prepare_bbox_multiband_f32(cache_key, coords, srcs, resample, active)
                    .map(raw_f32)
            }
            (GpuBboxBands::Dem { .. } | GpuBboxBands::DemFromExpr { .. }, out) => {
                let (input, algorithm, pixel_size_x_m, pixel_size_y_m) = match *bands {
                    GpuBboxBands::Dem {
                        cache_key,
                        src,
                        algorithm,
                        dx_m,
                        dy_m,
                    } => (DemInput::Single { cache_key, src }, algorithm, dx_m, dy_m),
                    GpuBboxBands::DemFromExpr {
                        cache_key,
                        srcs,
                        prog,
                        algorithm,
                        dx_m,
                        dy_m,
                    } => {
                        let expr = ExprBands {
                            cache_key,
                            srcs,
                            prog,
                        };
                        (DemInput::Expr(expr), algorithm, dx_m, dy_m)
                    }
                    _ => unreachable!(),
                };
                let dem = DemTileParams {
                    algorithm,
                    pixel_size_x_m,
                    pixel_size_y_m,
                };
                match *out {
                    GpuBboxOutput::F32 { resample } => self
                        .prepare_bbox_dem_f32_input(input, coords, dem, resample, active)
                        .map(raw_f32),
                    GpuBboxOutput::ShadedReliefF32 { style, rgb_lut } => self
                        .prepare_bbox_dem_shaded_relief_f32_input(
                            input, coords, dem, style, rgb_lut, active,
                        )
                        .map(raw_f32),
                    GpuBboxOutput::StyledLut { .. } | GpuBboxOutput::StyledShadedRelief { .. } => {
                        let out_lut = lut_out?;
                        let color_formula = match *out {
                            GpuBboxOutput::StyledShadedRelief { color_formula, .. } => {
                                color_formula
                            }
                            _ => None,
                        };
                        let dem_out = StyledDemOutput {
                            styled: out_lut,
                            color_formula,
                        };
                        self.prepare_bbox_dem_input(input, coords, dem, dem_out, active)
                            .map(|job| styled(job, out_lut))
                    }
                    _ => None,
                }
            }
            (GpuBboxBands::Terrain { .. } | GpuBboxBands::TerrainFromExpr { .. }, out) => {
                let (input, algorithm) = match *bands {
                    GpuBboxBands::Terrain {
                        cache_key,
                        src,
                        algorithm,
                    } => (DemInput::Single { cache_key, src }, algorithm),
                    GpuBboxBands::TerrainFromExpr {
                        cache_key,
                        srcs,
                        prog,
                        algorithm,
                    } => {
                        let expr = ExprBands {
                            cache_key,
                            srcs,
                            prog,
                        };
                        (DemInput::Expr(expr), algorithm)
                    }
                    _ => unreachable!(),
                };
                match *out {
                    GpuBboxOutput::StyledTerrain {
                        resample,
                        format,
                        return_mask,
                    } => {
                        let terrain = TerrainOutputParams {
                            algorithm,
                            resample,
                            format,
                        };
                        self.prepare_bbox_terrain_input(input, coords, terrain, active)
                            .map(|job| rgba(job, format, return_mask))
                    }
                    GpuBboxOutput::F32 { resample } => self
                        .prepare_bbox_terrain_f32_input(input, coords, algorithm, resample, active)
                        .map(raw_f32),
                    _ => None,
                }
            }
            (GpuBboxBands::Spectral { .. } | GpuBboxBands::Expr { .. }, out) => {
                let (cache_key, srcs, instrs) = match *bands {
                    GpuBboxBands::Spectral {
                        cache_key,
                        srcs,
                        expr,
                    } => (cache_key, srcs, Self::compile_spectral_to_gpu(expr)?),
                    GpuBboxBands::Expr {
                        cache_key,
                        srcs,
                        prog,
                    } => {
                        let instrs = self.resolve_eligible(GpuEligibility::expr(prog))?;
                        (cache_key, srcs, instrs)
                    }
                    _ => unreachable!(),
                };
                match *out {
                    GpuBboxOutput::StyledLut { .. } => {
                        let out = lut_out?;
                        self.prepare_bbox_instrs(cache_key, coords, srcs, &instrs, out, active)
                            .map(|job| styled(job, out))
                    }
                    GpuBboxOutput::F32 { resample } => self
                        .prepare_bbox_instrs_f32(cache_key, coords, srcs, &instrs, resample, active)
                        .map(raw_f32),
                    _ => None,
                }
            }
            (
                &GpuBboxBands::Rgb { cache_key, srcs },
                &GpuBboxOutput::StyledRgb {
                    style,
                    color_formula,
                    return_mask,
                },
            ) => {
                let opts = rgb_opts(style, color_formula);
                self.prepare_bbox_rgb(cache_key, coords, srcs, opts, active)
                    .map(|job| rgba(job, style.format, return_mask))
            }
            (
                &GpuBboxBands::Rgb { cache_key, srcs },
                &GpuBboxOutput::StyledLuptonRgb {
                    params,
                    resample,
                    format,
                    color_formula,
                    return_mask,
                },
            ) => {
                let opts = RgbRenderOpts {
                    style: &lupton_rgb_style(params, resample, format),
                    lupton: Some(params),
                    color_formula,
                };
                self.prepare_bbox_rgb(cache_key, coords, srcs, opts, active)
                    .map(|job| rgba(job, format, return_mask))
            }
            (
                &GpuBboxBands::Rgb { cache_key, srcs },
                &GpuBboxOutput::LuptonF32 { params, resample },
            ) => self
                .prepare_bbox_lupton_rgb_f32(cache_key, coords, srcs, params, resample, active)
                .map(raw_f32),
            (
                &GpuBboxBands::SarRgb { cache_key, srcs },
                &GpuBboxOutput::StyledRgb {
                    style,
                    color_formula,
                    return_mask,
                },
            ) => {
                let opts = rgb_opts(style, color_formula);
                self.prepare_bbox_sar_rgb(cache_key, coords, srcs, opts, active)
                    .map(|job| rgba(job, style.format, return_mask))
            }
            (
                &GpuBboxBands::ExprRgb {
                    cache_key,
                    unique_bands,
                    srcs,
                    progs,
                },
                out,
            ) => {
                let expr_rgb = ExprRgbBands {
                    cache_key,
                    unique_bands,
                    srcs,
                    progs,
                };
                match *out {
                    GpuBboxOutput::StyledRgb {
                        style,
                        color_formula,
                        return_mask,
                    } => {
                        let opts = rgb_opts(style, color_formula);
                        self.prepare_bbox_expr_rgb(coords, expr_rgb, opts, active)
                            .map(|job| rgba(job, style.format, return_mask))
                    }
                    GpuBboxOutput::F32 { resample } => self
                        .prepare_bbox_expr_rgb_f32(coords, expr_rgb, resample, active)
                        .map(raw_f32),
                    _ => None,
                }
            }
            (
                &GpuBboxBands::Speckle {
                    cache_key,
                    srcs,
                    algorithm,
                    post,
                },
                out,
            ) => {
                let spec = SpeckleFilterSpec { algorithm, post };
                match *out {
                    GpuBboxOutput::StyledLut { .. } => {
                        let out = lut_out?;
                        self.prepare_bbox_speckle_lut(cache_key, coords, srcs, spec, out, active)
                            .map(|job| styled(job, out))
                    }
                    GpuBboxOutput::StyledRgb {
                        style,
                        color_formula,
                        return_mask,
                    } => {
                        let opts = rgb_opts(style, color_formula);
                        self.prepare_bbox_speckle_rgb(cache_key, coords, srcs, spec, opts, active)
                            .map(|job| rgba(job, style.format, return_mask))
                    }
                    GpuBboxOutput::F32 { resample } => self
                        .prepare_bbox_speckle_f32(cache_key, coords, srcs, spec, resample, active)
                        .map(|(job, _, _)| raw_f32(job)),
                    _ => None,
                }
            }
            (
                &GpuBboxBands::Pansharpen {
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
                let req = |params, ms_resample, pan_resample, format| PansharpenDualRequest {
                    ms_cache_key,
                    ms_coords: coords,
                    ms_srcs,
                    pan_cog_id,
                    pan_ifd_idx,
                    pan_decode_mask,
                    pan_band0,
                    pan_coords: coords,
                    pan_src,
                    params,
                    ms_resample,
                    pan_resample,
                    rescale_min: [0.0; 3],
                    rescale_max: [1.0; 3],
                    format,
                    color_formula: None,
                    return_mask: false,
                };
                let req = match *out {
                    GpuBboxOutput::StyledPansharpen {
                        params,
                        ms_resample,
                        pan_resample,
                        rescale_min,
                        rescale_max,
                        format,
                        color_formula,
                        return_mask,
                    } => PansharpenDualRequest {
                        rescale_min,
                        rescale_max,
                        color_formula,
                        return_mask,
                        ..req(params, ms_resample, pan_resample, format)
                    },
                    GpuBboxOutput::PansharpenF32 {
                        params,
                        ms_resample,
                        pan_resample,
                    } => req(params, ms_resample, pan_resample, OutputFormat::RawF32),
                    _ => return None,
                };
                self.prepare_pansharpen_dual(&req, active)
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
        let op = gpu_mode.to_policy_op();
        let (slab, plan, _, _) =
            self.resolve_single_band_plan(cache_key, coords, src, op, 4, active)?;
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
}

#[cfg(test)]
mod tests;
