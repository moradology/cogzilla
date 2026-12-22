//! DEM, shaded relief, and terrain GPU rendering.

use bytes::Bytes;
use cogzilla_gpu::{
    CoalescedJob, CoalescedOutput, GpuColormapMode, GpuOp, GpuPixelOutput, pack_rgb_lut,
};
use cogzilla_kernel::{BandSource, ColormapName, DemAlgorithm, ResampleMode, SingleBandStyle};

use super::*;

pub(super) enum DemInput<'a> {
    Single {
        cache_key: Option<SlabCacheKey>,
        src: &'a BandSource<'a>,
    },
    Expr(ExprBands<'a>),
}

struct TerrainJobSpec {
    mode: GpuColormapMode,
    alg: DemAlgorithm,
    pixel_size_x_m: f32,
    pixel_size_y_m: f32,
    rescale_min: f32,
    rescale_max: f32,
    lut_u32: [u32; 256],
    formula: Option<cogzilla_gpu::GpuColorFormula>,
    output: CoalescedOutput,
}

fn terrain_lut(alg: DemAlgorithm) -> [u32; 256] {
    if alg.is_contours() {
        pack_rgb_lut(ColormapName::Terrain.lut().rgb_table())
    } else {
        [0u32; 256]
    }
}

impl GpuBackend {
    fn build_terrain_job(
        &self,
        input: DemInput<'_>,
        coords: BboxCoordSource<'_>,
        op: GpuOp,
        readback_bytes_per_px: usize,
        active: usize,
        spec: TerrainJobSpec,
    ) -> Option<(CoalescedJob, usize, usize)> {
        self.require(GpuEligibility::terrain(
            spec.alg,
            spec.pixel_size_x_m,
            spec.pixel_size_y_m,
        ))?;
        let (dst_w, dst_h, coord_upload_bytes) = coords.dims_and_upload_bytes()?;
        if dst_w == 0 || dst_h == 0 {
            return None;
        }
        let gate = PolicyGate {
            op,
            dst_pixels: dst_w * dst_h,
            coord_upload_bytes,
            readback_bytes: dst_w * dst_h * readback_bytes_per_px,
            active,
        };
        let TerrainJobSpec {
            mode,
            alg,
            pixel_size_x_m,
            pixel_size_y_m,
            rescale_min,
            rescale_max,
            lut_u32,
            formula,
            output,
        } = spec;
        let job = match input {
            DemInput::Single { cache_key, src } => {
                let (slab, base_col, base_row) =
                    self.gate_and_resolve_single_band(cache_key, src, gate)?;
                let plan = to_owned_plan(
                    coords,
                    super::local_base(base_col, src.origin().col),
                    super::local_base(base_row, src.origin().row),
                );
                CoalescedJob::Terrain {
                    slab,
                    plan,
                    mode,
                    alg,
                    pixel_size_x_m,
                    pixel_size_y_m,
                    rescale_min,
                    rescale_max,
                    lut_u32,
                    formula,
                    output,
                }
            }
            DemInput::Expr(expr) => {
                self.resolve_eligible(GpuEligibility::bands(expr.srcs.len()))?;
                let instrs = self.resolve_eligible(GpuEligibility::expr(expr.prog))?;
                self.require(GpuEligibility::expression(&instrs, expr.srcs))?;
                let (slab, base_col, base_row) =
                    self.gate_and_resolve_multiband(expr.cache_key, expr.srcs, gate)?;
                let plan = to_owned_plan(
                    coords,
                    super::local_base(base_col, expr.srcs[0].origin().col),
                    super::local_base(base_row, expr.srcs[0].origin().row),
                );
                CoalescedJob::TerrainFromExpr {
                    slab,
                    plan,
                    mode,
                    instrs,
                    alg,
                    pixel_size_x_m,
                    pixel_size_y_m,
                    rescale_min,
                    rescale_max,
                    lut_u32,
                    formula,
                    output,
                }
            }
        };
        Some((job, dst_w, dst_h))
    }

    pub(super) fn prepare_bbox_dem_input(
        &self,
        input: DemInput<'_>,
        coords: BboxCoordSource<'_>,
        dem: DemTileParams,
        out: StyledDemOutput<'_>,
        active: usize,
    ) -> Option<(CoalescedJob, GpuPixelOutput, usize, usize)> {
        let style = out.styled.style;
        let gpu_mode =
            self.resolve_eligible(GpuEligibility::resample_fixed(style.resample, &coords))?;
        let gpu_alg = dem
            .algorithm
            .resolve_for_pixel_size(0.5 * (dem.pixel_size_x_m as f64 + dem.pixel_size_y_m as f64));
        if gpu_alg.is_pointwise_terrain() {
            return None;
        }
        let out_kind = styled_pixel_output_for_lut(
            style.format,
            out.styled.return_mask,
            gpu_alg.is_colorized_rgba(),
            out.styled.rgb_lut,
        )?;
        let gpu_formula = if gpu_alg.is_colorized_rgba() && out.color_formula.is_some() {
            Some(self.resolve_eligible(GpuEligibility::color_formula(out.color_formula))?)
        } else {
            None
        };
        let bpp = match out_kind {
            GpuPixelOutput::IndexedU8 => 1,
            GpuPixelOutput::Rgba8 => 4,
        };
        let (job, dst_w, dst_h) = self.build_terrain_job(
            input,
            coords,
            GpuOp::dem(gpu_alg, gpu_mode),
            bpp,
            active,
            TerrainJobSpec {
                mode: gpu_mode,
                alg: gpu_alg,
                pixel_size_x_m: dem.pixel_size_x_m,
                pixel_size_y_m: dem.pixel_size_y_m,
                rescale_min: style.rescale_min,
                rescale_max: style.rescale_max,
                lut_u32: pack_rgb_lut(out.styled.rgb_lut),
                formula: gpu_formula,
                output: out_kind.into(),
            },
        )?;
        Some((job, out_kind, dst_w, dst_h))
    }

    pub(super) fn try_render_bbox_dem_styled(
        &self,
        input: DemInput<'_>,
        coords: BboxCoordSource<'_>,
        dem: DemTileParams,
        out: StyledDemOutput<'_>,
    ) -> Option<Bytes> {
        let ticket = self.admit()?;
        let active = ticket.active();
        let (job, out_kind, dst_w, dst_h) =
            self.prepare_bbox_dem_input(input, coords, dem, out, active)?;
        self.submit_styled(job, out_kind, (dst_w, dst_h), out.styled)
    }

    pub(super) fn prepare_bbox_dem_shaded_relief_f32_input(
        &self,
        input: DemInput<'_>,
        coords: BboxCoordSource<'_>,
        dem: DemTileParams,
        style: &SingleBandStyle,
        rgb_lut: &[[u8; 3]; 256],
        active: usize,
    ) -> Option<CoalescedJob> {
        if !matches!(dem.algorithm, DemAlgorithm::ShadedRelief { .. }) {
            return None;
        }
        let gpu_mode =
            self.resolve_eligible(GpuEligibility::resample_fixed(style.resample, &coords))?;
        let op = GpuOp::dem(dem.algorithm, gpu_mode);
        let (job, _, _) = self.build_terrain_job(
            input,
            coords,
            op,
            12,
            active,
            TerrainJobSpec {
                mode: gpu_mode,
                alg: dem.algorithm,
                pixel_size_x_m: dem.pixel_size_x_m,
                pixel_size_y_m: dem.pixel_size_y_m,
                rescale_min: style.rescale_min,
                rescale_max: style.rescale_max,
                lut_u32: pack_rgb_lut(rgb_lut),
                formula: None,
                output: CoalescedOutput::RawF32,
            },
        )?;
        Some(job)
    }

    pub(super) fn try_render_bbox_dem_shaded_relief_f32_input(
        &self,
        input: DemInput<'_>,
        coords: BboxCoordSource<'_>,
        dem: DemTileParams,
        style: &SingleBandStyle,
        rgb_lut: &[[u8; 3]; 256],
    ) -> Option<Bytes> {
        let ticket = self.admit()?;
        let active = ticket.active();
        let job = self
            .prepare_bbox_dem_shaded_relief_f32_input(input, coords, dem, style, rgb_lut, active)?;
        self.submit_coalesced_sync(job, cogzilla_gpu::WorkClass::Auto)
            .map(Bytes::from)
    }

    pub(super) fn prepare_bbox_terrain_input(
        &self,
        input: DemInput<'_>,
        coords: BboxCoordSource<'_>,
        terrain: TerrainOutputParams,
        active: usize,
    ) -> Option<(CoalescedJob, usize, usize)> {
        let gpu_mode =
            self.resolve_eligible(GpuEligibility::resample_fixed(terrain.resample, &coords))?;
        if !terrain.algorithm.is_pointwise_terrain() || !is_rgba_format(terrain.format) {
            return None;
        }
        self.build_terrain_job(
            input,
            coords,
            GpuOp::dem(terrain.algorithm, gpu_mode),
            4,
            active,
            TerrainJobSpec {
                mode: gpu_mode,
                alg: terrain.algorithm,
                pixel_size_x_m: 30.0,
                pixel_size_y_m: 30.0,
                rescale_min: 0.0,
                rescale_max: 255.0,
                lut_u32: terrain_lut(terrain.algorithm),
                formula: None,
                output: CoalescedOutput::Rgba8,
            },
        )
    }

    pub(super) fn try_render_bbox_terrain_input(
        &self,
        input: DemInput<'_>,
        coords: BboxCoordSource<'_>,
        terrain: TerrainOutputParams,
        return_mask: bool,
    ) -> Option<Bytes> {
        let ticket = self.admit()?;
        let active = ticket.active();
        let (job, dst_w, dst_h) =
            self.prepare_bbox_terrain_input(input, coords, terrain, active)?;
        self.submit_rgba(job, dst_w, dst_h, terrain.format, return_mask)
    }

    pub(super) fn prepare_bbox_terrain_f32_input(
        &self,
        input: DemInput<'_>,
        coords: BboxCoordSource<'_>,
        algorithm: DemAlgorithm,
        resample: ResampleMode,
        active: usize,
    ) -> Option<CoalescedJob> {
        let gpu_mode = self.resolve_eligible(GpuEligibility::resample_fixed(resample, &coords))?;
        if !algorithm.is_pointwise_terrain() {
            return None;
        }
        let (job, _, _) = self.build_terrain_job(
            input,
            coords,
            GpuOp::dem(algorithm, gpu_mode),
            12,
            active,
            TerrainJobSpec {
                mode: gpu_mode,
                alg: algorithm,
                pixel_size_x_m: 30.0,
                pixel_size_y_m: 30.0,
                rescale_min: 0.0,
                rescale_max: 255.0,
                lut_u32: terrain_lut(algorithm),
                formula: None,
                output: CoalescedOutput::RawF32,
            },
        )?;
        Some(job)
    }

    pub(super) fn try_render_bbox_terrain_f32_input(
        &self,
        input: DemInput<'_>,
        coords: BboxCoordSource<'_>,
        algorithm: DemAlgorithm,
        resample: ResampleMode,
    ) -> Option<Bytes> {
        let ticket = self.admit()?;
        let active = ticket.active();
        let job =
            self.prepare_bbox_terrain_f32_input(input, coords, algorithm, resample, active)?;
        self.submit_coalesced_sync(job, cogzilla_gpu::WorkClass::Auto)
            .map(Bytes::from)
    }

    pub(super) fn prepare_bbox_dem_f32_input(
        &self,
        input: DemInput<'_>,
        coords: BboxCoordSource<'_>,
        dem: DemTileParams,
        resample: ResampleMode,
        active: usize,
    ) -> Option<CoalescedJob> {
        let gpu_mode = self.resolve_eligible(GpuEligibility::resample_fixed(resample, &coords))?;
        let gpu_alg = dem
            .algorithm
            .resolve_for_pixel_size(0.5 * (dem.pixel_size_x_m as f64 + dem.pixel_size_y_m as f64));
        if gpu_alg.is_pointwise_terrain() || gpu_alg.output_channels() != 1 {
            return None;
        }
        let (job, _, _) = self.build_terrain_job(
            input,
            coords,
            GpuOp::dem(gpu_alg, gpu_mode),
            4,
            active,
            TerrainJobSpec {
                mode: gpu_mode,
                alg: gpu_alg,
                pixel_size_x_m: dem.pixel_size_x_m,
                pixel_size_y_m: dem.pixel_size_y_m,
                rescale_min: 0.0,
                rescale_max: 255.0,
                lut_u32: [0u32; 256],
                formula: None,
                output: CoalescedOutput::RawF32,
            },
        )?;
        Some(job)
    }

    pub(super) fn try_render_bbox_dem_f32_input(
        &self,
        input: DemInput<'_>,
        coords: BboxCoordSource<'_>,
        dem: DemTileParams,
        resample: ResampleMode,
    ) -> Option<Bytes> {
        let ticket = self.admit()?;
        let active = ticket.active();
        let job = self.prepare_bbox_dem_f32_input(input, coords, dem, resample, active)?;
        self.submit_coalesced_sync(job, cogzilla_gpu::WorkClass::Auto)
            .map(Bytes::from)
    }

    #[cfg(test)]
    pub(super) fn try_render_bbox_dem_with_lut(
        &self,
        cache_key: Option<SlabCacheKey>,
        coords: BboxCoordSource<'_>,
        src: &BandSource<'_>,
        dem: DemTileParams,
        out: StyledOutput<'_>,
    ) -> Option<Bytes> {
        self.try_render_bbox_dem_styled(
            DemInput::Single { cache_key, src },
            coords,
            dem,
            StyledDemOutput {
                styled: out,
                color_formula: None,
            },
        )
    }

    #[cfg(test)]
    pub(super) fn try_render_bbox_dem_shaded_relief(
        &self,
        cache_key: Option<SlabCacheKey>,
        coords: BboxCoordSource<'_>,
        src: &BandSource<'_>,
        dem: DemTileParams,
        out: StyledDemOutput<'_>,
    ) -> Option<Bytes> {
        self.try_render_bbox_dem_styled(DemInput::Single { cache_key, src }, coords, dem, out)
    }

    #[cfg(test)]
    pub(super) fn try_render_bbox_dem_shaded_relief_f32(
        &self,
        cache_key: Option<SlabCacheKey>,
        coords: BboxCoordSource<'_>,
        src: &BandSource<'_>,
        dem: DemTileParams,
        style: &SingleBandStyle,
        rgb_lut: &[[u8; 3]; 256],
    ) -> Option<Bytes> {
        self.try_render_bbox_dem_shaded_relief_f32_input(
            DemInput::Single { cache_key, src },
            coords,
            dem,
            style,
            rgb_lut,
        )
    }

    #[cfg(test)]
    pub(super) fn try_render_bbox_terrain(
        &self,
        cache_key: Option<SlabCacheKey>,
        coords: BboxCoordSource<'_>,
        src: &BandSource<'_>,
        terrain: TerrainOutputParams,
        return_mask: bool,
    ) -> Option<Bytes> {
        self.try_render_bbox_terrain_input(
            DemInput::Single { cache_key, src },
            coords,
            terrain,
            return_mask,
        )
    }

    #[cfg(test)]
    pub(super) fn try_render_bbox_terrain_f32(
        &self,
        cache_key: Option<SlabCacheKey>,
        coords: BboxCoordSource<'_>,
        src: &BandSource<'_>,
        algorithm: DemAlgorithm,
        resample: ResampleMode,
    ) -> Option<Bytes> {
        self.try_render_bbox_terrain_f32_input(
            DemInput::Single { cache_key, src },
            coords,
            algorithm,
            resample,
        )
    }

    #[cfg(test)]
    pub(super) fn try_render_bbox_dem_f32(
        &self,
        cache_key: Option<SlabCacheKey>,
        coords: BboxCoordSource<'_>,
        src: &BandSource<'_>,
        dem: DemTileParams,
        resample: ResampleMode,
    ) -> Option<Bytes> {
        self.try_render_bbox_dem_f32_input(
            DemInput::Single { cache_key, src },
            coords,
            dem,
            resample,
        )
    }
}
