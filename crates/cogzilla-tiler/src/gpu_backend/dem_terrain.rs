//! DEM, shaded relief, and terrain GPU rendering.

use bytes::Bytes;
use cogzilla_gpu::{
    CoalescedJob, CoalescedOutput, GpuColormapMode, GpuOp, GpuPixelOutput, SlabKey, pack_rgb_lut,
};
use cogzilla_kernel::{BandSource, ColormapName, DemAlgorithm, ResampleMode, SingleBandStyle};

use super::*;

enum DemInput<'a> {
    Single {
        cache_key: Option<SlabKey>,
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
        pack_rgb_lut(&ColormapName::Terrain.lut().rgb)
    } else {
        [0u32; 256]
    }
}

fn terrain_policy_op(gpu_mode: GpuColormapMode) -> GpuOp {
    match gpu_mode {
        GpuColormapMode::Lanczos3 => GpuOp::ResampleLanczos3,
        _ => GpuOp::DemTerrainRgbCubic,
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
                let plan = to_owned_plan(coords, base_col as f32, base_row as f32);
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
                if expr.srcs.is_empty() || expr.srcs.len() > 8 {
                    return None;
                }
                let instrs = Self::compile_expr_to_gpu(expr.prog).ok()?;
                let (slab, base_col, base_row) =
                    self.gate_and_resolve_multiband(expr.cache_key, expr.srcs, gate)?;
                let plan = to_owned_plan(coords, base_col as f32, base_row as f32);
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

    fn prepare_bbox_dem_inner(
        &self,
        input: DemInput<'_>,
        coords: BboxCoordSource<'_>,
        dem: DemTileParams,
        out: StyledDemOutput<'_>,
        active: usize,
    ) -> Option<(CoalescedJob, GpuPixelOutput, usize, usize)> {
        let style = out.styled.style;
        let gpu_mode = map_resample_on(style.resample, &coords)?;
        let gpu_alg = dem
            .algorithm
            .resolve_for_pixel_size(0.5 * (dem.pixel_size_x_m as f64 + dem.pixel_size_y_m as f64));
        if gpu_alg.is_pointwise_terrain() {
            return None;
        }
        gpu_alg.gpu_mode()?;
        let out_kind = styled_pixel_output_for_lut(
            style.format,
            out.styled.return_mask,
            gpu_alg.is_colorized_rgba(),
            out.styled.rgb_lut,
        )?;
        let gpu_formula = if gpu_alg.is_colorized_rgba() && out.color_formula.is_some() {
            Some(Self::translate_color_formula(out.color_formula)?)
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
            dem_policy_op(gpu_alg, gpu_mode),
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

    pub(super) fn prepare_bbox_dem(
        &self,
        cache_key: Option<SlabKey>,
        coords: BboxCoordSource<'_>,
        src: &BandSource<'_>,
        dem: DemTileParams,
        out: StyledDemOutput<'_>,
        active: usize,
    ) -> Option<(CoalescedJob, GpuPixelOutput, usize, usize)> {
        self.prepare_bbox_dem_inner(DemInput::Single { cache_key, src }, coords, dem, out, active)
    }

    pub(super) fn prepare_bbox_dem_from_expr(
        &self,
        coords: BboxCoordSource<'_>,
        expr: ExprBands<'_>,
        dem: DemTileParams,
        out: StyledDemOutput<'_>,
        active: usize,
    ) -> Option<(CoalescedJob, GpuPixelOutput, usize, usize)> {
        self.prepare_bbox_dem_inner(DemInput::Expr(expr), coords, dem, out, active)
    }

    /// DEM numpy-gradient GPU render with an explicit 256-entry RGB LUT (supporting `CustomColormap`
    /// and zero-cost `ColorFormula` folding).
    pub(super) fn try_render_bbox_dem_with_lut(
        &self,
        cache_key: Option<SlabKey>,
        coords: BboxCoordSource<'_>,
        src: &BandSource<'_>,
        dem: DemTileParams,
        out: StyledOutput<'_>,
    ) -> Option<Bytes> {
        self.try_render_bbox_dem_shaded_relief(
            cache_key,
            coords,
            src,
            dem,
            StyledDemOutput {
                styled: out,
                color_formula: None,
            },
        )
    }

    pub(super) fn try_render_bbox_dem_shaded_relief(
        &self,
        cache_key: Option<SlabKey>,
        coords: BboxCoordSource<'_>,
        src: &BandSource<'_>,
        dem: DemTileParams,
        out: StyledDemOutput<'_>,
    ) -> Option<Bytes> {
        let (active, _guard) = self.enter_in_flight();
        let (job, out_kind, dst_w, dst_h) =
            self.prepare_bbox_dem(cache_key, coords, src, dem, out, active)?;
        self.submit_styled(job, out_kind, (dst_w, dst_h), out.styled)
    }

    pub(super) fn try_render_bbox_dem_from_expr_with_lut(
        &self,
        coords: BboxCoordSource<'_>,
        expr: ExprBands<'_>,
        dem: DemTileParams,
        out: StyledDemOutput<'_>,
    ) -> Option<Bytes> {
        let (active, _guard) = self.enter_in_flight();
        let (job, out_kind, dst_w, dst_h) =
            self.prepare_bbox_dem_from_expr(coords, expr, dem, out, active)?;
        self.submit_styled(job, out_kind, (dst_w, dst_h), out.styled)
    }

    fn try_render_bbox_dem_shaded_relief_f32_inner(
        &self,
        input: DemInput<'_>,
        coords: BboxCoordSource<'_>,
        dem: DemTileParams,
        style: &SingleBandStyle,
        rgb_lut: &[[u8; 3]; 256],
    ) -> Option<Bytes> {
        if !matches!(dem.algorithm, DemAlgorithm::ShadedRelief { .. }) {
            return None;
        }
        let gpu_mode = map_resample_on(style.resample, &coords)?;
        let op = match gpu_mode {
            GpuColormapMode::Lanczos3 => GpuOp::DemHornLanczos3,
            _ => GpuOp::DemHornCubic,
        };
        let (active, _guard) = self.enter_in_flight();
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
        self.coalescer.submit(job).ok().map(Bytes::from)
    }

    pub(super) fn try_render_bbox_dem_shaded_relief_f32(
        &self,
        cache_key: Option<SlabKey>,
        coords: BboxCoordSource<'_>,
        src: &BandSource<'_>,
        dem: DemTileParams,
        style: &SingleBandStyle,
        rgb_lut: &[[u8; 3]; 256],
    ) -> Option<Bytes> {
        self.try_render_bbox_dem_shaded_relief_f32_inner(
            DemInput::Single { cache_key, src },
            coords,
            dem,
            style,
            rgb_lut,
        )
    }

    pub(super) fn try_render_bbox_dem_from_expr_shaded_relief_f32(
        &self,
        coords: BboxCoordSource<'_>,
        expr: ExprBands<'_>,
        dem: DemTileParams,
        style: &SingleBandStyle,
        rgb_lut: &[[u8; 3]; 256],
    ) -> Option<Bytes> {
        self.try_render_bbox_dem_shaded_relief_f32_inner(
            DemInput::Expr(expr),
            coords,
            dem,
            style,
            rgb_lut,
        )
    }

    fn prepare_bbox_terrain_inner(
        &self,
        input: DemInput<'_>,
        coords: BboxCoordSource<'_>,
        terrain: TerrainOutputParams,
        active: usize,
    ) -> Option<(CoalescedJob, usize, usize)> {
        let gpu_mode = map_resample_on(terrain.resample, &coords)?;
        if !terrain.algorithm.is_pointwise_terrain() || !is_rgba_format(terrain.format) {
            return None;
        }
        self.build_terrain_job(
            input,
            coords,
            terrain_policy_op(gpu_mode),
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

    pub(super) fn prepare_bbox_terrain(
        &self,
        cache_key: Option<SlabKey>,
        coords: BboxCoordSource<'_>,
        src: &BandSource<'_>,
        terrain: TerrainOutputParams,
        active: usize,
    ) -> Option<(CoalescedJob, usize, usize)> {
        self.prepare_bbox_terrain_inner(DemInput::Single { cache_key, src }, coords, terrain, active)
    }

    pub(super) fn prepare_bbox_terrain_from_expr(
        &self,
        coords: BboxCoordSource<'_>,
        expr: ExprBands<'_>,
        terrain: TerrainOutputParams,
        active: usize,
    ) -> Option<(CoalescedJob, usize, usize)> {
        self.prepare_bbox_terrain_inner(DemInput::Expr(expr), coords, terrain, active)
    }

    /// Attempt GPU-accelerated Terrarium / TerrainRGB / Contours rendering for `/cog/preview` & `/cog/bbox`
    /// (sync, for `spawn_blocking` callers).
    pub(super) fn try_render_bbox_terrain(
        &self,
        cache_key: Option<SlabKey>,
        coords: BboxCoordSource<'_>,
        src: &BandSource<'_>,
        terrain: TerrainOutputParams,
        return_mask: bool,
    ) -> Option<Bytes> {
        let (active, _guard) = self.enter_in_flight();
        let (job, dst_w, dst_h) =
            self.prepare_bbox_terrain(cache_key, coords, src, terrain, active)?;
        self.submit_rgba(job, dst_w, dst_h, terrain.format, return_mask)
    }

    pub(super) fn try_render_bbox_terrain_from_expr(
        &self,
        coords: BboxCoordSource<'_>,
        expr: ExprBands<'_>,
        terrain: TerrainOutputParams,
        return_mask: bool,
    ) -> Option<Bytes> {
        let (active, _guard) = self.enter_in_flight();
        let (job, dst_w, dst_h) =
            self.prepare_bbox_terrain_from_expr(coords, expr, terrain, active)?;
        self.submit_rgba(job, dst_w, dst_h, terrain.format, return_mask)
    }

    fn try_render_bbox_terrain_f32_inner(
        &self,
        input: DemInput<'_>,
        coords: BboxCoordSource<'_>,
        algorithm: DemAlgorithm,
        resample: ResampleMode,
    ) -> Option<Bytes> {
        let gpu_mode = map_resample_on(resample, &coords)?;
        if !algorithm.is_pointwise_terrain() {
            return None;
        }
        let (active, _guard) = self.enter_in_flight();
        let (job, _, _) = self.build_terrain_job(
            input,
            coords,
            terrain_policy_op(gpu_mode),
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
        self.coalescer.submit(job).ok().map(Bytes::from)
    }

    pub(super) fn try_render_bbox_terrain_f32(
        &self,
        cache_key: Option<SlabKey>,
        coords: BboxCoordSource<'_>,
        src: &BandSource<'_>,
        algorithm: DemAlgorithm,
        resample: ResampleMode,
    ) -> Option<Bytes> {
        self.try_render_bbox_terrain_f32_inner(
            DemInput::Single { cache_key, src },
            coords,
            algorithm,
            resample,
        )
    }

    pub(super) fn try_render_bbox_terrain_from_expr_f32(
        &self,
        coords: BboxCoordSource<'_>,
        expr: ExprBands<'_>,
        algorithm: DemAlgorithm,
        resample: ResampleMode,
    ) -> Option<Bytes> {
        self.try_render_bbox_terrain_f32_inner(DemInput::Expr(expr), coords, algorithm, resample)
    }

    fn try_render_bbox_dem_f32_inner(
        &self,
        input: DemInput<'_>,
        coords: BboxCoordSource<'_>,
        dem: DemTileParams,
        resample: ResampleMode,
    ) -> Option<Bytes> {
        let gpu_mode = map_resample_on(resample, &coords)?;
        let gpu_alg = dem
            .algorithm
            .resolve_for_pixel_size(0.5 * (dem.pixel_size_x_m as f64 + dem.pixel_size_y_m as f64));
        if gpu_alg.is_pointwise_terrain() || gpu_alg.output_channels() != 1 {
            return None;
        }
        gpu_alg.gpu_mode()?;
        let (active, _guard) = self.enter_in_flight();
        let (job, _, _) = self.build_terrain_job(
            input,
            coords,
            dem_policy_op(gpu_alg, gpu_mode),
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
        self.coalescer.submit(job).ok().map(Bytes::from)
    }

    /// Attempt GPU-accelerated raw `f32` DEM Horn 3×3 (`Hillshade` / `Slope` / `Aspect`)
    /// evaluation for `.npy`, `.tif`, `.f32`, and mosaic routes.
    pub(super) fn try_render_bbox_dem_f32(
        &self,
        cache_key: Option<SlabKey>,
        coords: BboxCoordSource<'_>,
        src: &BandSource<'_>,
        dem: DemTileParams,
        resample: ResampleMode,
    ) -> Option<Bytes> {
        self.try_render_bbox_dem_f32_inner(
            DemInput::Single { cache_key, src },
            coords,
            dem,
            resample,
        )
    }

    pub(super) fn try_render_bbox_dem_from_expr_f32(
        &self,
        coords: BboxCoordSource<'_>,
        expr: ExprBands<'_>,
        dem: DemTileParams,
        resample: ResampleMode,
    ) -> Option<Bytes> {
        self.try_render_bbox_dem_f32_inner(DemInput::Expr(expr), coords, dem, resample)
    }
}
