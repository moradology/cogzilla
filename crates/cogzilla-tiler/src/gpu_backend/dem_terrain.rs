//! DEM, shaded relief, and terrain GPU rendering.


use bytes::Bytes;
use cogzilla_gpu::{
    CoalescedJob, CoalescedOutput,
    GpuColormapMode, GpuOp, GpuPixelOutput,
    MultiBandSlabKey, SlabKey, pack_rgb_lut,
};
use cogzilla_kernel::{
    BandSource, ColorFormula, ColormapName, DemAlgorithm, ExprProgram, OutputFormat, ResampleMode, SingleBandStyle,
};

use super::*;

impl GpuBackend {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_bbox_dem(
        &self,
        cache_key: Option<SlabKey>,
        coords: BboxCoordSource<'_>,
        src: &BandSource<'_>,
        alg: DemAlgorithm,
        pixel_size_x_m: f32,
        pixel_size_y_m: f32,
        style: &SingleBandStyle,
        rgb_lut: &[[u8; 3]; 256],
        color_formula: Option<&ColorFormula>,
        return_mask: bool,
        active: usize,
    ) -> Option<(CoalescedJob, GpuPixelOutput, usize, usize)> {
        let gpu_mode = map_resample_on(style.resample, &coords)?;
        let (dst_w, dst_h, coord_upload_bytes) = coords.dims_and_upload_bytes()?;
        if dst_w == 0 || dst_h == 0 {
            return None;
        }
        let gpu_alg = alg.resolve_for_pixel_size(0.5 * (pixel_size_x_m as f64 + pixel_size_y_m as f64));
        if gpu_alg.is_pointwise_terrain() {
            return None;
        }
        gpu_alg.gpu_mode()?;
        let out_kind = styled_pixel_output(style.format, return_mask, gpu_alg.is_colorized_rgba())?;
        let gpu_formula = if gpu_alg.is_colorized_rgba() && color_formula.is_some() {
            Some(Self::translate_color_formula(color_formula)?)
        } else {
            None
        };
        let readback_bytes = match out_kind {
            GpuPixelOutput::IndexedU8 => dst_w * dst_h,
            GpuPixelOutput::Rgba8 => dst_w * dst_h * 4,
        };
        let op = dem_policy_op(gpu_alg, gpu_mode);
        let (slab, base_col, base_row) = self.gate_and_resolve_single_band(
            cache_key,
            src,
            op,
            dst_w * dst_h,
            coord_upload_bytes,
            readback_bytes,
            active,
        )?;
        let lut_u32 = pack_rgb_lut(rgb_lut);
        let plan = to_owned_plan(coords, base_col as f32, base_row as f32);
        Some((
            CoalescedJob::Terrain {
                slab,
                plan,
                mode: gpu_mode,
                alg: gpu_alg,
                pixel_size_x_m,
                pixel_size_y_m,
                rescale_min: style.rescale_min,
                rescale_max: style.rescale_max,
                lut_u32,
                formula: gpu_formula,
                output: out_kind.into(),
            },
            out_kind,
            dst_w,
            dst_h,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_bbox_dem_from_expr(
        &self,
        cache_key: Option<MultiBandSlabKey>,
        coords: BboxCoordSource<'_>,
        srcs: &[BandSource<'_>],
        prog: &ExprProgram,
        alg: DemAlgorithm,
        pixel_size_x_m: f32,
        pixel_size_y_m: f32,
        style: &SingleBandStyle,
        rgb_lut: &[[u8; 3]; 256],
        color_formula: Option<&ColorFormula>,
        return_mask: bool,
        active: usize,
    ) -> Option<(CoalescedJob, GpuPixelOutput, usize, usize)> {
        let gpu_mode = map_resample_on(style.resample, &coords)?;
        let (dst_w, dst_h, coord_upload_bytes) = coords.dims_and_upload_bytes()?;
        if dst_w == 0 || dst_h == 0 || srcs.is_empty() || srcs.len() > 8 {
            return None;
        }
        let gpu_alg = alg.resolve_for_pixel_size(0.5 * (pixel_size_x_m as f64 + pixel_size_y_m as f64));
        if gpu_alg.is_pointwise_terrain() {
            return None;
        }
        gpu_alg.gpu_mode()?;
        let instrs = Self::compile_expr_to_gpu(prog)?;
        let out_kind = styled_pixel_output(style.format, return_mask, gpu_alg.is_colorized_rgba())?;
        let gpu_formula = if gpu_alg.is_colorized_rgba() && color_formula.is_some() {
            Some(Self::translate_color_formula(color_formula)?)
        } else {
            None
        };
        let readback_bytes = match out_kind {
            GpuPixelOutput::IndexedU8 => dst_w * dst_h,
            GpuPixelOutput::Rgba8 => dst_w * dst_h * 4,
        };
        let op = dem_policy_op(gpu_alg, gpu_mode);
        let (slab, base_col, base_row) = self.gate_and_resolve_multiband(
            cache_key,
            srcs,
            op,
            dst_w * dst_h,
            coord_upload_bytes,
            readback_bytes,
            active,
        )?;
        let lut_u32 = pack_rgb_lut(rgb_lut);
        let plan = to_owned_plan(coords, base_col as f32, base_row as f32);
        Some((
            CoalescedJob::TerrainFromExpr {
                slab,
                plan,
                mode: gpu_mode,
                instrs,
                alg: gpu_alg,
                pixel_size_x_m,
                pixel_size_y_m,
                rescale_min: style.rescale_min,
                rescale_max: style.rescale_max,
                lut_u32,
                formula: gpu_formula,
                output: out_kind.into(),
            },
            out_kind,
            dst_w,
            dst_h,
        ))
    }

    /// DEM numpy-gradient GPU render with an explicit 256-entry RGB LUT (supporting `CustomColormap`
    /// and zero-cost `ColorFormula` folding).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_render_bbox_dem_with_lut(
        &self,
        cache_key: Option<SlabKey>,
        coords: BboxCoordSource<'_>,
        src: &BandSource<'_>,
        alg: DemAlgorithm,
        pixel_size_x_m: f32,
        pixel_size_y_m: f32,
        style: &SingleBandStyle,
        rgb_lut: &[[u8; 3]; 256],
        return_mask: bool,
    ) -> Option<Bytes> {
        let (active, _guard) = self.enter_in_flight();
        let (job, out_kind, dst_w, dst_h) = self.prepare_bbox_dem(
            cache_key,
            coords,
            src,
            alg,
            pixel_size_x_m,
            pixel_size_y_m,
            style,
            rgb_lut,
            None,
            return_mask,
            active,
        )?;
        self.submit_styled(job, out_kind, dst_w, dst_h, style, rgb_lut, return_mask)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_render_bbox_dem_shaded_relief(
        &self,
        cache_key: Option<SlabKey>,
        coords: BboxCoordSource<'_>,
        src: &BandSource<'_>,
        alg: DemAlgorithm,
        pixel_size_x_m: f32,
        pixel_size_y_m: f32,
        style: &SingleBandStyle,
        rgb_lut: &[[u8; 3]; 256],
        color_formula: Option<&ColorFormula>,
        return_mask: bool,
    ) -> Option<Bytes> {
        let (active, _guard) = self.enter_in_flight();
        let (job, out_kind, dst_w, dst_h) = self.prepare_bbox_dem(
            cache_key,
            coords,
            src,
            alg,
            pixel_size_x_m,
            pixel_size_y_m,
            style,
            rgb_lut,
            color_formula,
            return_mask,
            active,
        )?;
        self.submit_styled(job, out_kind, dst_w, dst_h, style, rgb_lut, return_mask)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_render_bbox_dem_from_expr_with_lut(
        &self,
        cache_key: Option<MultiBandSlabKey>,
        coords: BboxCoordSource<'_>,
        srcs: &[BandSource<'_>],
        prog: &ExprProgram,
        alg: DemAlgorithm,
        pixel_size_x_m: f32,
        pixel_size_y_m: f32,
        style: &SingleBandStyle,
        rgb_lut: &[[u8; 3]; 256],
        color_formula: Option<&ColorFormula>,
        return_mask: bool,
    ) -> Option<Bytes> {
        let (active, _guard) = self.enter_in_flight();
        let (job, out_kind, dst_w, dst_h) = self.prepare_bbox_dem_from_expr(
            cache_key,
            coords,
            srcs,
            prog,
            alg,
            pixel_size_x_m,
            pixel_size_y_m,
            style,
            rgb_lut,
            color_formula,
            return_mask,
            active,
        )?;
        self.submit_styled(job, out_kind, dst_w, dst_h, style, rgb_lut, return_mask)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_render_bbox_dem_shaded_relief_f32(
        &self,
        cache_key: Option<SlabKey>,
        coords: BboxCoordSource<'_>,
        src: &BandSource<'_>,
        alg: DemAlgorithm,
        pixel_size_x_m: f32,
        pixel_size_y_m: f32,
        style: &SingleBandStyle,
        rgb_lut: &[[u8; 3]; 256],
    ) -> Option<Bytes> {
        if !matches!(alg, DemAlgorithm::ShadedRelief { .. }) {
            return None;
        }
        let gpu_mode = map_resample_on(style.resample, &coords)?;
        let (dst_w, dst_h, coord_upload_bytes) = coords.dims_and_upload_bytes()?;
        if dst_w == 0 || dst_h == 0 {
            return None;
        }
        let op = match gpu_mode {
            GpuColormapMode::Lanczos3 => GpuOp::DemHornLanczos3,
            _ => GpuOp::DemHornCubic,
        };
        let (active, _guard) = self.enter_in_flight();
        let (slab, base_col, base_row) = self.gate_and_resolve_single_band(
            cache_key,
            src,
            op,
            dst_w * dst_h,
            coord_upload_bytes,
            dst_w * dst_h * 12,
            active,
        )?;
        let plan = to_owned_plan(coords, base_col as f32, base_row as f32);
        let raw = self
            .coalescer
            .submit(CoalescedJob::Terrain {
                slab,
                plan,
                mode: gpu_mode,
                alg,
                pixel_size_x_m,
                pixel_size_y_m,
                rescale_min: style.rescale_min,
                rescale_max: style.rescale_max,
                lut_u32: pack_rgb_lut(rgb_lut),
                formula: None,
                output: CoalescedOutput::RawF32,
            })
            .ok()?;
        Some(Bytes::from(raw))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_render_bbox_dem_from_expr_shaded_relief_f32(
        &self,
        cache_key: Option<MultiBandSlabKey>,
        coords: BboxCoordSource<'_>,
        srcs: &[BandSource<'_>],
        prog: &ExprProgram,
        alg: DemAlgorithm,
        pixel_size_x_m: f32,
        pixel_size_y_m: f32,
        style: &SingleBandStyle,
        rgb_lut: &[[u8; 3]; 256],
    ) -> Option<Bytes> {
        if !matches!(alg, DemAlgorithm::ShadedRelief { .. }) || srcs.is_empty() || srcs.len() > 8 {
            return None;
        }
        let instrs = Self::compile_expr_to_gpu(prog)?;
        let gpu_mode = map_resample_on(style.resample, &coords)?;
        let (dst_w, dst_h, coord_upload_bytes) = coords.dims_and_upload_bytes()?;
        if dst_w == 0 || dst_h == 0 {
            return None;
        }
        let op = match gpu_mode {
            GpuColormapMode::Lanczos3 => GpuOp::DemHornLanczos3,
            _ => GpuOp::DemHornCubic,
        };
        let (active, _guard) = self.enter_in_flight();
        let (slab, base_col, base_row) = self.gate_and_resolve_multiband(
            cache_key,
            srcs,
            op,
            dst_w * dst_h,
            coord_upload_bytes,
            dst_w * dst_h * 12,
            active,
        )?;
        let plan = to_owned_plan(coords, base_col as f32, base_row as f32);
        let raw = self
            .coalescer
            .submit(CoalescedJob::TerrainFromExpr {
                slab,
                plan,
                mode: gpu_mode,
                instrs,
                alg,
                pixel_size_x_m,
                pixel_size_y_m,
                rescale_min: style.rescale_min,
                rescale_max: style.rescale_max,
                lut_u32: pack_rgb_lut(rgb_lut),
                formula: None,
                output: CoalescedOutput::RawF32,
            })
            .ok()?;
        Some(Bytes::from(raw))
    }


    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_bbox_terrain(
        &self,
        cache_key: Option<SlabKey>,
        coords: BboxCoordSource<'_>,
        src: &BandSource<'_>,
        algorithm: DemAlgorithm,
        resample: ResampleMode,
        format: OutputFormat,
        active: usize,
    ) -> Option<(CoalescedJob, usize, usize)> {
        let gpu_mode = map_resample_on(resample, &coords)?;
        if !algorithm.is_pointwise_terrain() || !is_rgba_format(format) {
            return None;
        }
        let (dst_w, dst_h, coord_upload_bytes) = coords.dims_and_upload_bytes()?;
        if dst_w == 0 || dst_h == 0 {
            return None;
        }
        let op = match gpu_mode {
            GpuColormapMode::Lanczos3 => GpuOp::ResampleLanczos3,
            _ => GpuOp::DemTerrainRgbCubic,
        };
        let (slab, base_col, base_row) = self.gate_and_resolve_single_band(
            cache_key,
            src,
            op,
            dst_w * dst_h,
            coord_upload_bytes,
            dst_w * dst_h * 4,
            active,
        )?;
        let plan = to_owned_plan(coords, base_col as f32, base_row as f32);
        let lut_u32 = if algorithm.is_contours() {
            pack_rgb_lut(&ColormapName::Terrain.lut().rgb)
        } else {
            [0u32; 256]
        };
        Some((
            CoalescedJob::Terrain {
                slab,
                plan,
                mode: gpu_mode,
                alg: algorithm,
                pixel_size_x_m: 30.0,
                pixel_size_y_m: 30.0,
                rescale_min: 0.0,
                rescale_max: 255.0,
                lut_u32,
                formula: None,
                output: CoalescedOutput::Rgba8,
            },
            dst_w,
            dst_h,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_bbox_terrain_from_expr(
        &self,
        cache_key: Option<MultiBandSlabKey>,
        coords: BboxCoordSource<'_>,
        srcs: &[BandSource<'_>],
        prog: &ExprProgram,
        algorithm: DemAlgorithm,
        resample: ResampleMode,
        format: OutputFormat,
        active: usize,
    ) -> Option<(CoalescedJob, usize, usize)> {
        let gpu_mode = map_resample_on(resample, &coords)?;
        if !algorithm.is_pointwise_terrain() || !is_rgba_format(format) || srcs.is_empty() || srcs.len() > 8 {
            return None;
        }
        let instrs = Self::compile_expr_to_gpu(prog)?;
        let (dst_w, dst_h, coord_upload_bytes) = coords.dims_and_upload_bytes()?;
        if dst_w == 0 || dst_h == 0 {
            return None;
        }
        let op = match gpu_mode {
            GpuColormapMode::Lanczos3 => GpuOp::ResampleLanczos3,
            _ => GpuOp::DemTerrainRgbCubic,
        };
        let (slab, base_col, base_row) = self.gate_and_resolve_multiband(
            cache_key,
            srcs,
            op,
            dst_w * dst_h,
            coord_upload_bytes,
            dst_w * dst_h * 4,
            active,
        )?;
        let plan = to_owned_plan(coords, base_col as f32, base_row as f32);
        let lut_u32 = if algorithm.is_contours() {
            pack_rgb_lut(&ColormapName::Terrain.lut().rgb)
        } else {
            [0u32; 256]
        };
        Some((
            CoalescedJob::TerrainFromExpr {
                slab,
                plan,
                mode: gpu_mode,
                instrs,
                alg: algorithm,
                pixel_size_x_m: 30.0,
                pixel_size_y_m: 30.0,
                rescale_min: 0.0,
                rescale_max: 255.0,
                lut_u32,
                formula: None,
                output: CoalescedOutput::Rgba8,
            },
            dst_w,
            dst_h,
        ))
    }

    /// Attempt GPU-accelerated Terrarium / TerrainRGB / Contours rendering for `/cog/preview` & `/cog/bbox`
    /// (sync, for `spawn_blocking` callers).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_render_bbox_terrain(
        &self,
        cache_key: Option<SlabKey>,
        coords: BboxCoordSource<'_>,
        src: &BandSource<'_>,
        algorithm: DemAlgorithm,
        resample: ResampleMode,
        format: OutputFormat,
        return_mask: bool,
    ) -> Option<Bytes> {
        let (active, _guard) = self.enter_in_flight();
        let (job, dst_w, dst_h) = self.prepare_bbox_terrain(
            cache_key,
            coords,
            src,
            algorithm,
            resample,
            format,
            active,
        )?;
        self.submit_terrain_rgba(job, algorithm, dst_w, dst_h, format, return_mask)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_render_bbox_terrain_from_expr(
        &self,
        cache_key: Option<MultiBandSlabKey>,
        coords: BboxCoordSource<'_>,
        srcs: &[BandSource<'_>],
        prog: &ExprProgram,
        algorithm: DemAlgorithm,
        resample: ResampleMode,
        format: OutputFormat,
        return_mask: bool,
    ) -> Option<Bytes> {
        let (active, _guard) = self.enter_in_flight();
        let (job, dst_w, dst_h) = self.prepare_bbox_terrain_from_expr(
            cache_key, coords, srcs, prog, algorithm, resample, format, active,
        )?;
        self.submit_terrain_rgba(job, algorithm, dst_w, dst_h, format, return_mask)
    }

    /// `submit_rgba` for a pointwise terrain job: a `Terrarium` / `TerrainRgb` picture is
    /// encoded by [`crate::encode::encode_terrain_rgba_output`], which keeps the colour the
    /// shader wrote under masked pixels.
    fn submit_terrain_rgba(
        &self,
        job: CoalescedJob,
        algorithm: DemAlgorithm,
        dst_w: usize,
        dst_h: usize,
        format: OutputFormat,
        return_mask: bool,
    ) -> Option<Bytes> {
        if !algorithm.is_terrain_rgb_encoding() {
            return self.submit_rgba(job, dst_w, dst_h, format, return_mask);
        }
        let raw = self.submit_rgba(job, dst_w, dst_h, OutputFormat::RawRgba, return_mask)?;
        Some(crate::encode::encode_terrain_rgba_output(algorithm, dst_w, dst_h, &raw, format, return_mask))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_render_bbox_terrain_f32(
        &self,
        cache_key: Option<SlabKey>,
        coords: BboxCoordSource<'_>,
        src: &BandSource<'_>,
        algorithm: DemAlgorithm,
        resample: ResampleMode,
    ) -> Option<Bytes> {
        let gpu_mode = map_resample_on(resample, &coords)?;
        if !algorithm.is_pointwise_terrain() {
            return None;
        }
        let (dst_w, dst_h, coord_upload_bytes) = coords.dims_and_upload_bytes()?;
        if dst_w == 0 || dst_h == 0 {
            return None;
        }
        let op = match gpu_mode {
            GpuColormapMode::Lanczos3 => GpuOp::ResampleLanczos3,
            _ => GpuOp::DemTerrainRgbCubic,
        };
        let (active, _guard) = self.enter_in_flight();
        let (slab, base_col, base_row) = self.gate_and_resolve_single_band(
            cache_key,
            src,
            op,
            dst_w * dst_h,
            coord_upload_bytes,
            dst_w * dst_h * 12,
            active,
        )?;
        let plan = to_owned_plan(coords, base_col as f32, base_row as f32);
        let lut_u32 = if algorithm.is_contours() {
            pack_rgb_lut(&ColormapName::Terrain.lut().rgb)
        } else {
            [0u32; 256]
        };
        let raw = self
            .coalescer
            .submit(CoalescedJob::Terrain {
                slab,
                plan,
                mode: gpu_mode,
                alg: algorithm,
                pixel_size_x_m: 30.0,
                pixel_size_y_m: 30.0,
                rescale_min: 0.0,
                rescale_max: 255.0,
                lut_u32,
                formula: None,
                output: CoalescedOutput::RawF32,
            })
            .ok()?;
        Some(Bytes::from(raw))
    }


    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_render_bbox_terrain_from_expr_f32(
        &self,
        cache_key: Option<MultiBandSlabKey>,
        coords: BboxCoordSource<'_>,
        srcs: &[BandSource<'_>],
        prog: &ExprProgram,
        algorithm: DemAlgorithm,
        resample: ResampleMode,
    ) -> Option<Bytes> {
        let gpu_mode = map_resample_on(resample, &coords)?;
        if !algorithm.is_pointwise_terrain() || srcs.is_empty() || srcs.len() > 8 {
            return None;
        }
        let instrs = Self::compile_expr_to_gpu(prog)?;
        let (dst_w, dst_h, coord_upload_bytes) = coords.dims_and_upload_bytes()?;
        if dst_w == 0 || dst_h == 0 {
            return None;
        }
        let op = match gpu_mode {
            GpuColormapMode::Lanczos3 => GpuOp::ResampleLanczos3,
            _ => GpuOp::DemTerrainRgbCubic,
        };
        let (active, _guard) = self.enter_in_flight();
        let (slab, base_col, base_row) = self.gate_and_resolve_multiband(
            cache_key,
            srcs,
            op,
            dst_w * dst_h,
            coord_upload_bytes,
            dst_w * dst_h * 12,
            active,
        )?;
        let plan = to_owned_plan(coords, base_col as f32, base_row as f32);
        let lut_u32 = if algorithm.is_contours() {
            pack_rgb_lut(&ColormapName::Terrain.lut().rgb)
        } else {
            [0u32; 256]
        };
        let raw = self
            .coalescer
            .submit(CoalescedJob::TerrainFromExpr {
                slab,
                plan,
                mode: gpu_mode,
                instrs,
                alg: algorithm,
                pixel_size_x_m: 30.0,
                pixel_size_y_m: 30.0,
                rescale_min: 0.0,
                rescale_max: 255.0,
                lut_u32,
                formula: None,
                output: CoalescedOutput::RawF32,
            })
            .ok()?;
        Some(Bytes::from(raw))
    }


    /// Attempt GPU-accelerated raw `f32` DEM Horn 3×3 (`Hillshade` / `Slope` / `Aspect`)
    /// evaluation for `.npy`, `.tif`, `.f32`, and mosaic routes.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_render_bbox_dem_f32(
        &self,
        cache_key: Option<SlabKey>,
        coords: BboxCoordSource<'_>,
        src: &BandSource<'_>,
        alg: DemAlgorithm,
        pixel_size_x_m: f32,
        pixel_size_y_m: f32,
        resample: ResampleMode,
    ) -> Option<Bytes> {
        let gpu_mode = map_resample_on(resample, &coords)?;
        let gpu_alg = alg.resolve_for_pixel_size(0.5 * (pixel_size_x_m as f64 + pixel_size_y_m as f64));
        if gpu_alg.is_pointwise_terrain() || gpu_alg.output_channels() != 1 {
            return None;
        }
        gpu_alg.gpu_mode()?;
        let (dst_w, dst_h, coord_upload_bytes) = coords.dims_and_upload_bytes()?;
        if dst_w == 0 || dst_h == 0 {
            return None;
        }
        let op = dem_policy_op(gpu_alg, gpu_mode);
        let (active, _guard) = self.enter_in_flight();
        let (slab, base_col, base_row) = self.gate_and_resolve_single_band(
            cache_key,
            src,
            op,
            dst_w * dst_h,
            coord_upload_bytes,
            dst_w * dst_h * 4,
            active,
        )?;
        let plan = to_owned_plan(coords, base_col as f32, base_row as f32);
        let raw = self
            .coalescer
            .submit(CoalescedJob::Terrain {
                slab,
                plan,
                mode: gpu_mode,
                alg: gpu_alg,
                pixel_size_x_m,
                pixel_size_y_m,
                rescale_min: 0.0,
                rescale_max: 255.0,
                lut_u32: [0u32; 256],
                formula: None,
                output: CoalescedOutput::RawF32,
            })
            .ok()?;
        Some(Bytes::from(raw))
    }


    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_render_bbox_dem_from_expr_f32(
        &self,
        cache_key: Option<MultiBandSlabKey>,
        coords: BboxCoordSource<'_>,
        srcs: &[BandSource<'_>],
        prog: &ExprProgram,
        alg: DemAlgorithm,
        pixel_size_x_m: f32,
        pixel_size_y_m: f32,
        resample: ResampleMode,
    ) -> Option<Bytes> {
        let gpu_mode = map_resample_on(resample, &coords)?;
        let gpu_alg = alg.resolve_for_pixel_size(0.5 * (pixel_size_x_m as f64 + pixel_size_y_m as f64));
        if gpu_alg.is_pointwise_terrain()
            || gpu_alg.output_channels() != 1
            || srcs.is_empty()
            || srcs.len() > 8
        {
            return None;
        }
        gpu_alg.gpu_mode()?;
        let instrs = Self::compile_expr_to_gpu(prog)?;
        let (dst_w, dst_h, coord_upload_bytes) = coords.dims_and_upload_bytes()?;
        if dst_w == 0 || dst_h == 0 {
            return None;
        }
        let op = dem_policy_op(gpu_alg, gpu_mode);
        let (active, _guard) = self.enter_in_flight();
        let (slab, base_col, base_row) = self.gate_and_resolve_multiband(
            cache_key,
            srcs,
            op,
            dst_w * dst_h,
            coord_upload_bytes,
            dst_w * dst_h * 4,
            active,
        )?;
        let plan = to_owned_plan(coords, base_col as f32, base_row as f32);
        let raw = self
            .coalescer
            .submit(CoalescedJob::TerrainFromExpr {
                slab,
                plan,
                mode: gpu_mode,
                instrs,
                alg: gpu_alg,
                pixel_size_x_m,
                pixel_size_y_m,
                rescale_min: 0.0,
                rescale_max: 255.0,
                lut_u32: [0u32; 256],
                formula: None,
                output: CoalescedOutput::RawF32,
            })
            .ok()?;
        Some(Bytes::from(raw))
    }


}
