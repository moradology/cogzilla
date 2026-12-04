//! DEM, shaded relief, and terrain GPU rendering.


use bytes::Bytes;
use cogzilla_gpu::{
    CoalescedJob, CoalescedOutput,
    GpuColormapMode, GpuOp, GpuPixelOutput,
    SlabKey, pack_rgb_lut,
};
use cogzilla_kernel::{
    BandSource, ColormapName, DemAlgorithm, ResampleMode, SingleBandStyle,
};

use super::*;

impl GpuBackend {
    pub(super) fn prepare_bbox_dem(
        &self,
        cache_key: Option<SlabKey>,
        coords: BboxCoordSource<'_>,
        src: &BandSource<'_>,
        dem: DemTileParams,
        out: StyledDemOutput<'_>,
        active: usize,
    ) -> Option<(CoalescedJob, GpuPixelOutput, usize, usize)> {
        let style = out.styled.style;
        let gpu_mode = map_resample_on(style.resample, &coords)?;
        let (dst_w, dst_h, coord_upload_bytes) = coords.dims_and_upload_bytes()?;
        if dst_w == 0 || dst_h == 0 {
            return None;
        }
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
        let readback_bytes = match out_kind {
            GpuPixelOutput::IndexedU8 => dst_w * dst_h,
            GpuPixelOutput::Rgba8 => dst_w * dst_h * 4,
        };
        let op = dem_policy_op(gpu_alg, gpu_mode);
        let (slab, base_col, base_row) = self.gate_and_resolve_single_band(
            cache_key,
            src,
            PolicyGate {
                op,
                dst_pixels: dst_w * dst_h,
                coord_upload_bytes,
                readback_bytes,
                active,
            },
        )?;
        let lut_u32 = pack_rgb_lut(out.styled.rgb_lut);
        let plan = to_owned_plan(coords, base_col as f32, base_row as f32);
        Some((
            CoalescedJob::Terrain {
                slab,
                plan,
                mode: gpu_mode,
                alg: gpu_alg,
                pixel_size_x_m: dem.pixel_size_x_m,
                pixel_size_y_m: dem.pixel_size_y_m,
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

    pub(super) fn prepare_bbox_dem_from_expr(
        &self,
        coords: BboxCoordSource<'_>,
        expr: ExprBands<'_>,
        dem: DemTileParams,
        out: StyledDemOutput<'_>,
        active: usize,
    ) -> Option<(CoalescedJob, GpuPixelOutput, usize, usize)> {
        let style = out.styled.style;
        let gpu_mode = map_resample_on(style.resample, &coords)?;
        let (dst_w, dst_h, coord_upload_bytes) = coords.dims_and_upload_bytes()?;
        if dst_w == 0 || dst_h == 0 || expr.srcs.is_empty() || expr.srcs.len() > 8 {
            return None;
        }
        let gpu_alg = dem
            .algorithm
            .resolve_for_pixel_size(0.5 * (dem.pixel_size_x_m as f64 + dem.pixel_size_y_m as f64));
        if gpu_alg.is_pointwise_terrain() {
            return None;
        }
        gpu_alg.gpu_mode()?;
        let instrs = Self::compile_expr_to_gpu(expr.prog).ok()?;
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
        let readback_bytes = match out_kind {
            GpuPixelOutput::IndexedU8 => dst_w * dst_h,
            GpuPixelOutput::Rgba8 => dst_w * dst_h * 4,
        };
        let op = dem_policy_op(gpu_alg, gpu_mode);
        let (slab, base_col, base_row) = self.gate_and_resolve_multiband(
            expr.cache_key,
            expr.srcs,
            PolicyGate {
                op,
                dst_pixels: dst_w * dst_h,
                coord_upload_bytes,
                readback_bytes,
                active,
            },
        )?;
        let lut_u32 = pack_rgb_lut(out.styled.rgb_lut);
        let plan = to_owned_plan(coords, base_col as f32, base_row as f32);
        Some((
            CoalescedJob::TerrainFromExpr {
                slab,
                plan,
                mode: gpu_mode,
                instrs,
                alg: gpu_alg,
                pixel_size_x_m: dem.pixel_size_x_m,
                pixel_size_y_m: dem.pixel_size_y_m,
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
    pub(super) fn try_render_bbox_dem_with_lut(
        &self,
        cache_key: Option<SlabKey>,
        coords: BboxCoordSource<'_>,
        src: &BandSource<'_>,
        dem: DemTileParams,
        out: StyledOutput<'_>,
    ) -> Option<Bytes> {
        let (active, _guard) = self.enter_in_flight();
        let (job, out_kind, dst_w, dst_h) = self.prepare_bbox_dem(
            cache_key,
            coords,
            src,
            dem,
            StyledDemOutput {
                styled: out,
                color_formula: None,
            },
            active,
        )?;
        self.submit_styled(job, out_kind, (dst_w, dst_h), out)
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

    pub(super) fn try_render_bbox_dem_shaded_relief_f32(
        &self,
        cache_key: Option<SlabKey>,
        coords: BboxCoordSource<'_>,
        src: &BandSource<'_>,
        dem: DemTileParams,
        style: &SingleBandStyle,
        rgb_lut: &[[u8; 3]; 256],
    ) -> Option<Bytes> {
        if !matches!(dem.algorithm, DemAlgorithm::ShadedRelief { .. }) {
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
            PolicyGate {
                op,
                dst_pixels: dst_w * dst_h,
                coord_upload_bytes,
                readback_bytes: dst_w * dst_h * 12,
                active,
            },
        )?;
        let plan = to_owned_plan(coords, base_col as f32, base_row as f32);
        let raw = self
            .coalescer
            .submit(CoalescedJob::Terrain {
                slab,
                plan,
                mode: gpu_mode,
                alg: dem.algorithm,
                pixel_size_x_m: dem.pixel_size_x_m,
                pixel_size_y_m: dem.pixel_size_y_m,
                rescale_min: style.rescale_min,
                rescale_max: style.rescale_max,
                lut_u32: pack_rgb_lut(rgb_lut),
                formula: None,
                output: CoalescedOutput::RawF32,
            })
            .ok()?;
        Some(Bytes::from(raw))
    }

    pub(super) fn try_render_bbox_dem_from_expr_shaded_relief_f32(
        &self,
        coords: BboxCoordSource<'_>,
        expr: ExprBands<'_>,
        dem: DemTileParams,
        style: &SingleBandStyle,
        rgb_lut: &[[u8; 3]; 256],
    ) -> Option<Bytes> {
        if !matches!(dem.algorithm, DemAlgorithm::ShadedRelief { .. })
            || expr.srcs.is_empty()
            || expr.srcs.len() > 8
        {
            return None;
        }
        let instrs = Self::compile_expr_to_gpu(expr.prog).ok()?;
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
            expr.cache_key,
            expr.srcs,
            PolicyGate {
                op,
                dst_pixels: dst_w * dst_h,
                coord_upload_bytes,
                readback_bytes: dst_w * dst_h * 12,
                active,
            },
        )?;
        let plan = to_owned_plan(coords, base_col as f32, base_row as f32);
        let raw = self
            .coalescer
            .submit(CoalescedJob::TerrainFromExpr {
                slab,
                plan,
                mode: gpu_mode,
                instrs,
                alg: dem.algorithm,
                pixel_size_x_m: dem.pixel_size_x_m,
                pixel_size_y_m: dem.pixel_size_y_m,
                rescale_min: style.rescale_min,
                rescale_max: style.rescale_max,
                lut_u32: pack_rgb_lut(rgb_lut),
                formula: None,
                output: CoalescedOutput::RawF32,
            })
            .ok()?;
        Some(Bytes::from(raw))
    }

    pub(super) fn prepare_bbox_terrain(
        &self,
        cache_key: Option<SlabKey>,
        coords: BboxCoordSource<'_>,
        src: &BandSource<'_>,
        terrain: TerrainOutputParams,
        active: usize,
    ) -> Option<(CoalescedJob, usize, usize)> {
        let gpu_mode = map_resample_on(terrain.resample, &coords)?;
        if !terrain.algorithm.is_pointwise_terrain() || !is_rgba_format(terrain.format) {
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
            PolicyGate {
                op,
                dst_pixels: dst_w * dst_h,
                coord_upload_bytes,
                readback_bytes: dst_w * dst_h * 4,
                active,
            },
        )?;
        let plan = to_owned_plan(coords, base_col as f32, base_row as f32);
        let lut_u32 = if terrain.algorithm.is_contours() {
            pack_rgb_lut(&ColormapName::Terrain.lut().rgb)
        } else {
            [0u32; 256]
        };
        Some((
            CoalescedJob::Terrain {
                slab,
                plan,
                mode: gpu_mode,
                alg: terrain.algorithm,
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

    pub(super) fn prepare_bbox_terrain_from_expr(
        &self,
        coords: BboxCoordSource<'_>,
        expr: ExprBands<'_>,
        terrain: TerrainOutputParams,
        active: usize,
    ) -> Option<(CoalescedJob, usize, usize)> {
        let gpu_mode = map_resample_on(terrain.resample, &coords)?;
        if !terrain.algorithm.is_pointwise_terrain()
            || !is_rgba_format(terrain.format)
            || expr.srcs.is_empty()
            || expr.srcs.len() > 8
        {
            return None;
        }
        let instrs = Self::compile_expr_to_gpu(expr.prog).ok()?;
        let (dst_w, dst_h, coord_upload_bytes) = coords.dims_and_upload_bytes()?;
        if dst_w == 0 || dst_h == 0 {
            return None;
        }
        let op = match gpu_mode {
            GpuColormapMode::Lanczos3 => GpuOp::ResampleLanczos3,
            _ => GpuOp::DemTerrainRgbCubic,
        };
        let (slab, base_col, base_row) = self.gate_and_resolve_multiband(
            expr.cache_key,
            expr.srcs,
            PolicyGate {
                op,
                dst_pixels: dst_w * dst_h,
                coord_upload_bytes,
                readback_bytes: dst_w * dst_h * 4,
                active,
            },
        )?;
        let plan = to_owned_plan(coords, base_col as f32, base_row as f32);
        let lut_u32 = if terrain.algorithm.is_contours() {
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
                alg: terrain.algorithm,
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
            PolicyGate {
                op,
                dst_pixels: dst_w * dst_h,
                coord_upload_bytes,
                readback_bytes: dst_w * dst_h * 12,
                active,
            },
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

    pub(super) fn try_render_bbox_terrain_from_expr_f32(
        &self,
        coords: BboxCoordSource<'_>,
        expr: ExprBands<'_>,
        algorithm: DemAlgorithm,
        resample: ResampleMode,
    ) -> Option<Bytes> {
        let gpu_mode = map_resample_on(resample, &coords)?;
        if !algorithm.is_pointwise_terrain() || expr.srcs.is_empty() || expr.srcs.len() > 8 {
            return None;
        }
        let instrs = Self::compile_expr_to_gpu(expr.prog).ok()?;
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
            expr.cache_key,
            expr.srcs,
            PolicyGate {
                op,
                dst_pixels: dst_w * dst_h,
                coord_upload_bytes,
                readback_bytes: dst_w * dst_h * 12,
                active,
            },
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
    pub(super) fn try_render_bbox_dem_f32(
        &self,
        cache_key: Option<SlabKey>,
        coords: BboxCoordSource<'_>,
        src: &BandSource<'_>,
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
        let (dst_w, dst_h, coord_upload_bytes) = coords.dims_and_upload_bytes()?;
        if dst_w == 0 || dst_h == 0 {
            return None;
        }
        let op = dem_policy_op(gpu_alg, gpu_mode);
        let (active, _guard) = self.enter_in_flight();
        let (slab, base_col, base_row) = self.gate_and_resolve_single_band(
            cache_key,
            src,
            PolicyGate {
                op,
                dst_pixels: dst_w * dst_h,
                coord_upload_bytes,
                readback_bytes: dst_w * dst_h * 4,
                active,
            },
        )?;
        let plan = to_owned_plan(coords, base_col as f32, base_row as f32);
        let raw = self
            .coalescer
            .submit(CoalescedJob::Terrain {
                slab,
                plan,
                mode: gpu_mode,
                alg: gpu_alg,
                pixel_size_x_m: dem.pixel_size_x_m,
                pixel_size_y_m: dem.pixel_size_y_m,
                rescale_min: 0.0,
                rescale_max: 255.0,
                lut_u32: [0u32; 256],
                formula: None,
                output: CoalescedOutput::RawF32,
            })
            .ok()?;
        Some(Bytes::from(raw))
    }

    pub(super) fn try_render_bbox_dem_from_expr_f32(
        &self,
        coords: BboxCoordSource<'_>,
        expr: ExprBands<'_>,
        dem: DemTileParams,
        resample: ResampleMode,
    ) -> Option<Bytes> {
        let gpu_mode = map_resample_on(resample, &coords)?;
        let gpu_alg = dem
            .algorithm
            .resolve_for_pixel_size(0.5 * (dem.pixel_size_x_m as f64 + dem.pixel_size_y_m as f64));
        if gpu_alg.is_pointwise_terrain()
            || gpu_alg.output_channels() != 1
            || expr.srcs.is_empty()
            || expr.srcs.len() > 8
        {
            return None;
        }
        gpu_alg.gpu_mode()?;
        let instrs = Self::compile_expr_to_gpu(expr.prog).ok()?;
        let (dst_w, dst_h, coord_upload_bytes) = coords.dims_and_upload_bytes()?;
        if dst_w == 0 || dst_h == 0 {
            return None;
        }
        let op = dem_policy_op(gpu_alg, gpu_mode);
        let (active, _guard) = self.enter_in_flight();
        let (slab, base_col, base_row) = self.gate_and_resolve_multiband(
            expr.cache_key,
            expr.srcs,
            PolicyGate {
                op,
                dst_pixels: dst_w * dst_h,
                coord_upload_bytes,
                readback_bytes: dst_w * dst_h * 4,
                active,
            },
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
                pixel_size_x_m: dem.pixel_size_x_m,
                pixel_size_y_m: dem.pixel_size_y_m,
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
