//! Bbox dispatch entrypoint and single-band bbox GPU rendering.


use bytes::Bytes;
use cogzilla_gpu::{
    CoalescedJob, CoalescedOutput, GpuPixelOutput, SlabKey, pack_rgb_lut,
};
use cogzilla_kernel::{BandSource, OutputFormat, ResampleMode};

use super::*;

impl GpuBackend {
    pub(super) fn prepare_bbox_single_band(
        &self,
        cache_key: Option<SlabKey>,
        coords: BboxCoordSource<'_>,
        src: &BandSource<'_>,
        out: StyledOutput<'_>,
        active: usize,
    ) -> Option<(CoalescedJob, GpuPixelOutput, usize, usize)> {
        let gpu_mode = map_resample_on_widened(out.style.resample, &coords)?;
        let (dst_w, dst_h, coord_upload_bytes) = coords.dims_and_upload_bytes()?;
        if dst_w == 0 || dst_h == 0 {
            return None;
        }
        let out_kind = styled_pixel_output_for_lut(out.style.format, out.return_mask, false, out.rgb_lut)?;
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
        let plan = to_owned_plan(coords, base_col as f32, base_row as f32);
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
        match (bands, out) {
            (
                GpuBboxBands::Single { cache_key, src },
                GpuBboxOutput::StyledLut {
                    style,
                    rgb_lut,
                    return_mask,
                },
            ) => self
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
            (GpuBboxBands::Single { cache_key, src }, GpuBboxOutput::F32 { resample }) => self
                .try_render_bbox_single_band_f32(*cache_key, coords, src, *resample)
                .map(GpuBboxResult::Bytes),
            (
                GpuBboxBands::Single { cache_key, src },
                GpuBboxOutput::Stats {
                    resample,
                    num_bins,
                    hist_range,
                    percentiles,
                },
            ) => self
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
                .map(GpuBboxResult::Stats),
            (
                GpuBboxBands::Dem {
                    cache_key,
                    src,
                    algorithm,
                    dx_m,
                    dy_m,
                },
                GpuBboxOutput::StyledLut {
                    style,
                    rgb_lut,
                    return_mask,
                },
            ) => self
                .try_render_bbox_dem_with_lut(
                    *cache_key,
                    coords,
                    src,
                    DemTileParams {
                        algorithm: *algorithm,
                        pixel_size_x_m: *dx_m,
                        pixel_size_y_m: *dy_m,
                    },
                    StyledOutput {
                        style,
                        rgb_lut,
                        return_mask: *return_mask,
                    },
                )
                .map(GpuBboxResult::Bytes),
            (
                GpuBboxBands::Dem {
                    cache_key,
                    src,
                    algorithm,
                    dx_m,
                    dy_m,
                },
                GpuBboxOutput::StyledShadedRelief {
                    style,
                    rgb_lut,
                    color_formula,
                    return_mask,
                },
            ) => self
                .try_render_bbox_dem_shaded_relief(
                    *cache_key,
                    coords,
                    src,
                    DemTileParams {
                        algorithm: *algorithm,
                        pixel_size_x_m: *dx_m,
                        pixel_size_y_m: *dy_m,
                    },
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
            (
                GpuBboxBands::Dem {
                    cache_key,
                    src,
                    algorithm,
                    dx_m,
                    dy_m,
                },
                GpuBboxOutput::ShadedReliefF32 { style, rgb_lut },
            ) => self
                .try_render_bbox_dem_shaded_relief_f32(
                    *cache_key,
                    coords,
                    src,
                    DemTileParams {
                        algorithm: *algorithm,
                        pixel_size_x_m: *dx_m,
                        pixel_size_y_m: *dy_m,
                    },
                    style,
                    rgb_lut,
                )
                .map(GpuBboxResult::Bytes),
            (
                GpuBboxBands::Dem {
                    cache_key,
                    src,
                    algorithm,
                    dx_m,
                    dy_m,
                },
                GpuBboxOutput::F32 { resample },
            ) => self
                .try_render_bbox_dem_f32(
                    *cache_key,
                    coords,
                    src,
                    DemTileParams {
                        algorithm: *algorithm,
                        pixel_size_x_m: *dx_m,
                        pixel_size_y_m: *dy_m,
                    },
                    *resample,
                )
                .map(GpuBboxResult::Bytes),
            (
                GpuBboxBands::Dem {
                    cache_key,
                    src,
                    algorithm,
                    dx_m,
                    dy_m,
                },
                GpuBboxOutput::Stats {
                    resample,
                    num_bins,
                    hist_range,
                    percentiles,
                },
            ) => self
                .try_render_bbox_dem_stats(
                    *cache_key,
                    coords,
                    src,
                    DemTileParams {
                        algorithm: *algorithm,
                        pixel_size_x_m: *dx_m,
                        pixel_size_y_m: *dy_m,
                    },
                    BboxStatsSpec {
                        resample: *resample,
                        num_bins: *num_bins,
                        hist_range: *hist_range,
                        percentiles,
                    },
                )
                .map(GpuBboxResult::Stats),
            (
                GpuBboxBands::DemFromExpr {
                    cache_key,
                    srcs,
                    prog,
                    algorithm,
                    dx_m,
                    dy_m,
                },
                GpuBboxOutput::StyledLut {
                    style,
                    rgb_lut,
                    return_mask,
                },
            ) => self
                .try_render_bbox_dem_from_expr_with_lut(
                    coords,
                    ExprBands {
                        cache_key: *cache_key,
                        srcs,
                        prog,
                    },
                    DemTileParams {
                        algorithm: *algorithm,
                        pixel_size_x_m: *dx_m,
                        pixel_size_y_m: *dy_m,
                    },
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
            (
                GpuBboxBands::DemFromExpr {
                    cache_key,
                    srcs,
                    prog,
                    algorithm,
                    dx_m,
                    dy_m,
                },
                GpuBboxOutput::StyledShadedRelief {
                    style,
                    rgb_lut,
                    color_formula,
                    return_mask,
                },
            ) => self
                .try_render_bbox_dem_from_expr_with_lut(
                    coords,
                    ExprBands {
                        cache_key: *cache_key,
                        srcs,
                        prog,
                    },
                    DemTileParams {
                        algorithm: *algorithm,
                        pixel_size_x_m: *dx_m,
                        pixel_size_y_m: *dy_m,
                    },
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
            (
                GpuBboxBands::DemFromExpr {
                    cache_key,
                    srcs,
                    prog,
                    algorithm,
                    dx_m,
                    dy_m,
                },
                GpuBboxOutput::ShadedReliefF32 { style, rgb_lut },
            ) => self
                .try_render_bbox_dem_from_expr_shaded_relief_f32(
                    coords,
                    ExprBands {
                        cache_key: *cache_key,
                        srcs,
                        prog,
                    },
                    DemTileParams {
                        algorithm: *algorithm,
                        pixel_size_x_m: *dx_m,
                        pixel_size_y_m: *dy_m,
                    },
                    style,
                    rgb_lut,
                )
                .map(GpuBboxResult::Bytes),
            (
                GpuBboxBands::DemFromExpr {
                    cache_key,
                    srcs,
                    prog,
                    algorithm,
                    dx_m,
                    dy_m,
                },
                GpuBboxOutput::F32 { resample },
            ) => self
                .try_render_bbox_dem_from_expr_f32(
                    coords,
                    ExprBands {
                        cache_key: *cache_key,
                        srcs,
                        prog,
                    },
                    DemTileParams {
                        algorithm: *algorithm,
                        pixel_size_x_m: *dx_m,
                        pixel_size_y_m: *dy_m,
                    },
                    *resample,
                )
                .map(GpuBboxResult::Bytes),
            (
                GpuBboxBands::DemFromExpr {
                    cache_key,
                    srcs,
                    prog,
                    algorithm,
                    dx_m,
                    dy_m,
                },
                GpuBboxOutput::Stats {
                    resample,
                    num_bins,
                    hist_range,
                    percentiles,
                },
            ) => self
                .try_render_bbox_dem_from_expr_stats(
                    coords,
                    ExprBands {
                        cache_key: *cache_key,
                        srcs,
                        prog,
                    },
                    DemTileParams {
                        algorithm: *algorithm,
                        pixel_size_x_m: *dx_m,
                        pixel_size_y_m: *dy_m,
                    },
                    BboxStatsSpec {
                        resample: *resample,
                        num_bins: *num_bins,
                        hist_range: *hist_range,
                        percentiles,
                    },
                )
                .map(GpuBboxResult::Stats),
            (
                GpuBboxBands::Terrain {
                    cache_key,
                    src,
                    algorithm,
                },
                GpuBboxOutput::StyledTerrain {
                    resample,
                    format,
                    return_mask,
                },
            ) => self
                .try_render_bbox_terrain(
                    *cache_key,
                    coords,
                    src,
                    TerrainOutputParams {
                        algorithm: *algorithm,
                        resample: *resample,
                        format: *format,
                    },
                    *return_mask,
                )
                .map(GpuBboxResult::Bytes),
            (
                GpuBboxBands::Terrain {
                    cache_key,
                    src,
                    algorithm,
                },
                GpuBboxOutput::F32 { resample },
            ) => self
                .try_render_bbox_terrain_f32(
                    *cache_key, coords, src, *algorithm, *resample,
                )
                .map(GpuBboxResult::Bytes),
            (
                GpuBboxBands::TerrainFromExpr {
                    cache_key,
                    srcs,
                    prog,
                    algorithm,
                },
                GpuBboxOutput::StyledTerrain {
                    resample,
                    format,
                    return_mask,
                },
            ) => self
                .try_render_bbox_terrain_from_expr(
                    coords,
                    ExprBands {
                        cache_key: *cache_key,
                        srcs,
                        prog,
                    },
                    TerrainOutputParams {
                        algorithm: *algorithm,
                        resample: *resample,
                        format: *format,
                    },
                    *return_mask,
                )
                .map(GpuBboxResult::Bytes),
            (
                GpuBboxBands::TerrainFromExpr {
                    cache_key,
                    srcs,
                    prog,
                    algorithm,
                },
                GpuBboxOutput::F32 { resample },
            ) => self
                .try_render_bbox_terrain_from_expr_f32(
                    coords,
                    ExprBands {
                        cache_key: *cache_key,
                        srcs,
                        prog,
                    },
                    *algorithm,
                    *resample,
                )
                .map(GpuBboxResult::Bytes),
            (
                GpuBboxBands::Spectral {
                    cache_key,
                    srcs,
                    expr,
                },
                GpuBboxOutput::StyledLut {
                    style,
                    rgb_lut,
                    return_mask,
                },
            ) => self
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
            (
                GpuBboxBands::Spectral {
                    cache_key,
                    srcs,
                    expr,
                },
                GpuBboxOutput::F32 { resample },
            ) => self
                .try_render_bbox_spectral_f32(*cache_key, coords, srcs, *expr, *resample)
                .map(GpuBboxResult::Bytes),
            (
                GpuBboxBands::Spectral {
                    cache_key,
                    srcs,
                    expr,
                },
                GpuBboxOutput::Stats {
                    resample,
                    num_bins,
                    hist_range,
                    percentiles,
                },
            ) => self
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
                .map(GpuBboxResult::Stats),
            (
                GpuBboxBands::Expr {
                    cache_key,
                    srcs,
                    prog,
                },
                GpuBboxOutput::StyledLut {
                    style,
                    rgb_lut,
                    return_mask,
                },
            ) => self
                .try_render_bbox_expr_with_lut(
                    coords,
                    ExprBands {
                        cache_key: *cache_key,
                        srcs,
                        prog,
                    },
                    StyledOutput {
                        style,
                        rgb_lut,
                        return_mask: *return_mask,
                    },
                )
                .map(GpuBboxResult::Bytes),
            (
                GpuBboxBands::Expr {
                    cache_key,
                    srcs,
                    prog,
                },
                GpuBboxOutput::F32 { resample },
            ) => self
                .try_render_bbox_expr_f32(*cache_key, coords, srcs, prog, *resample)
                .map(GpuBboxResult::Bytes),
            (
                GpuBboxBands::Expr {
                    cache_key,
                    srcs,
                    prog,
                },
                GpuBboxOutput::Stats {
                    resample,
                    num_bins,
                    hist_range,
                    percentiles,
                },
            ) => self
                .try_render_bbox_expr_stats(
                    coords,
                    ExprBands {
                        cache_key: *cache_key,
                        srcs,
                        prog,
                    },
                    BboxStatsSpec {
                        resample: *resample,
                        num_bins: *num_bins,
                        hist_range: *hist_range,
                        percentiles,
                    },
                )
                .map(GpuBboxResult::Stats),
            (
                GpuBboxBands::Rgb { cache_key, srcs },
                GpuBboxOutput::StyledRgb {
                    style,
                    color_formula,
                    return_mask,
                },
            ) => self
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
            (
                GpuBboxBands::Rgb { cache_key, srcs },
                GpuBboxOutput::StyledLuptonRgb {
                    params,
                    resample,
                    format,
                    color_formula,
                    return_mask,
                },
            ) => self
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
            (
                GpuBboxBands::Rgb { cache_key, srcs },
                GpuBboxOutput::LuptonF32 { params, resample },
            ) => self
                .try_render_bbox_lupton_rgb_f32(*cache_key, coords, srcs, params, *resample)
                .map(GpuBboxResult::Bytes),
            (
                GpuBboxBands::SarRgb { cache_key, srcs },
                GpuBboxOutput::StyledRgb {
                    style,
                    color_formula,
                    return_mask,
                },
            ) => self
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
            (
                GpuBboxBands::ExprRgb {
                    cache_key,
                    unique_bands,
                    srcs,
                    progs,
                },
                GpuBboxOutput::StyledRgb {
                    style,
                    color_formula,
                    return_mask,
                },
            ) => self
                .try_render_bbox_expr_rgb(
                    coords,
                    ExprRgbBands {
                        cache_key: *cache_key,
                        unique_bands,
                        srcs,
                        progs,
                    },
                    RgbRenderOpts {
                        style,
                        lupton: None,
                        color_formula: *color_formula,
                    },
                    *return_mask,
                )
                .map(GpuBboxResult::Bytes),
            (
                GpuBboxBands::ExprRgb {
                    cache_key,
                    unique_bands,
                    srcs,
                    progs,
                },
                GpuBboxOutput::F32 { resample },
            ) => self
                .try_render_bbox_expr_rgb_f32(
                    coords,
                    ExprRgbBands {
                        cache_key: *cache_key,
                        unique_bands,
                        srcs,
                        progs,
                    },
                    *resample,
                )
                .map(GpuBboxResult::Bytes),
            (
                GpuBboxBands::MultiBand { cache_key, srcs },
                GpuBboxOutput::F32 { resample },
            ) => self
                .try_render_bbox_multiband_f32(*cache_key, coords, srcs, *resample)
                .map(GpuBboxResult::Bytes),
            (
                GpuBboxBands::Speckle {
                    cache_key,
                    srcs,
                    algorithm,
                    post,
                },
                GpuBboxOutput::StyledLut {
                    style,
                    rgb_lut,
                    return_mask,
                },
            ) => self
                .try_render_bbox_speckle_with_lut(
                    *cache_key,
                    coords,
                    srcs,
                    SpeckleFilterSpec {
                        algorithm: *algorithm,
                        post: *post,
                    },
                    StyledOutput {
                        style,
                        rgb_lut,
                        return_mask: *return_mask,
                    },
                )
                .map(GpuBboxResult::Bytes),
            (
                GpuBboxBands::Speckle {
                    cache_key,
                    srcs,
                    algorithm,
                    post,
                },
                GpuBboxOutput::StyledRgb {
                    style,
                    color_formula,
                    return_mask,
                },
            ) => self
                .try_render_bbox_speckle_rgb(
                    *cache_key,
                    coords,
                    srcs,
                    SpeckleFilterSpec {
                        algorithm: *algorithm,
                        post: *post,
                    },
                    RgbRenderOpts {
                        style,
                        lupton: None,
                        color_formula: *color_formula,
                    },
                    *return_mask,
                )
                .map(GpuBboxResult::Bytes),
            (
                GpuBboxBands::Speckle {
                    cache_key,
                    srcs,
                    algorithm,
                    post,
                },
                GpuBboxOutput::F32 { resample },
            ) => self
                .try_render_bbox_speckle_f32(
                    *cache_key,
                    coords,
                    srcs,
                    SpeckleFilterSpec {
                        algorithm: *algorithm,
                        post: *post,
                    },
                    *resample,
                )
                .map(GpuBboxResult::Bytes),
            (
                GpuBboxBands::Speckle {
                    cache_key,
                    srcs,
                    algorithm,
                    post,
                },
                GpuBboxOutput::Stats {
                    resample,
                    num_bins,
                    hist_range,
                    percentiles,
                },
            ) => self
                .try_render_bbox_speckle_stats(
                    *cache_key,
                    coords,
                    srcs,
                    SpeckleFilterSpec {
                        algorithm: *algorithm,
                        post: *post,
                    },
                    BboxStatsSpec {
                        resample: *resample,
                        num_bins: *num_bins,
                        hist_range: *hist_range,
                        percentiles,
                    },
                )
                .map(GpuBboxResult::Stats),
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
                GpuBboxOutput::StyledPansharpen {
                    params,
                    ms_resample,
                    pan_resample,
                    rescale_min,
                    rescale_max,
                    format,
                    color_formula,
                    return_mask,
                },
            ) => self
                .try_render_pansharpen_dual(&PansharpenDualRequest {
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
                    ms_resample: *ms_resample,
                    pan_resample: *pan_resample,
                    rescale_min: *rescale_min,
                    rescale_max: *rescale_max,
                    format: *format,
                    color_formula: *color_formula,
                    return_mask: *return_mask,
                })
                .map(GpuBboxResult::Bytes),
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
                GpuBboxOutput::PansharpenF32 {
                    params,
                    ms_resample,
                    pan_resample,
                },
            ) => self
                .try_render_pansharpen_dual(&PansharpenDualRequest {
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
                    ms_resample: *ms_resample,
                    pan_resample: *pan_resample,
                    rescale_min: [0.0; 3],
                    rescale_max: [1.0; 3],
                    format: OutputFormat::RawF32,
                    color_formula: None,
                    return_mask: false,
                })
                .map(GpuBboxResult::Bytes),
            // Unfilled combinations fall back cleanly to the CPU path.
            _ => None,
        }
    }

    /// Single-band GPU render with an explicit 256-entry RGB LUT (supporting `CustomColormap`
    /// and zero-cost `ColorFormula` folding).
    pub(super) fn try_render_bbox_single_band_with_lut(
        &self,
        cache_key: Option<SlabKey>,
        coords: BboxCoordSource<'_>,
        src: &BandSource<'_>,
        out: StyledOutput<'_>,
    ) -> Option<Bytes> {
        let (active, _guard) = self.enter_in_flight();
        let (job, out_kind, dst_w, dst_h) =
            self.prepare_bbox_single_band(cache_key, coords, src, out, active)?;
        self.submit_styled(job, out_kind, (dst_w, dst_h), out)
    }

    /// Prepare an owned GPU job for the hot async bbox paths (SingleBand/MultiBand Float32 and
    /// SingleBand/RGB styled visual) so callers can drop CPU/heavy permits before awaiting GPU
    /// execution. Returns `None` for styles not yet split into prepare/await/finish (which fall
    /// back to [`Self::try_render_bbox`]).
    pub(crate) fn prepare_bbox_job(
        &self,
        coords: BboxCoordSource<'_>,
        bands: &GpuBboxBands<'_>,
        out: &GpuBboxOutput<'_>,
    ) -> Option<PreparedGpuBboxJob> {
        let active = self.in_flight().saturating_add(1);
        match (bands, out) {
            (GpuBboxBands::Single { cache_key, src }, GpuBboxOutput::F32 { resample }) => {
                let job = self.prepare_bbox_single_band_f32(*cache_key, coords, src, *resample, active)?;
                Some(PreparedGpuBboxJob {
                    job,
                    post: PreparedGpuBboxPost::RawF32,
                })
            }
            (GpuBboxBands::MultiBand { cache_key, srcs }, GpuBboxOutput::F32 { resample }) => {
                let job = self.prepare_bbox_multiband_f32(*cache_key, coords, srcs, *resample, active)?;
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
                let post = match out_kind {
                    GpuPixelOutput::IndexedU8 => PreparedGpuBboxPost::StyledIndexed {
                        dst_w,
                        dst_h,
                        rgb_lut: Box::new(**rgb_lut),
                    },
                    GpuPixelOutput::Rgba8 => PreparedGpuBboxPost::Rgba {
                        dst_w,
                        dst_h,
                        format: style.format,
                        return_mask: *return_mask,
                    },
                };
                Some(PreparedGpuBboxJob { job, post })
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
            _ => None,
        }
    }

    pub(super) fn prepare_bbox_single_band_f32(
        &self,
        cache_key: Option<SlabKey>,
        coords: BboxCoordSource<'_>,
        src: &BandSource<'_>,
        resample: ResampleMode,
        active: usize,
    ) -> Option<CoalescedJob> {
        let gpu_mode = map_resample_on_widened(resample, &coords)?;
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
        let plan = to_owned_plan(coords, base_col as f32, base_row as f32);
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
        cache_key: Option<SlabKey>,
        coords: BboxCoordSource<'_>,
        src: &BandSource<'_>,
        resample: ResampleMode,
    ) -> Option<Bytes> {
        let (active, _guard) = self.enter_in_flight();
        let job = self.prepare_bbox_single_band_f32(cache_key, coords, src, resample, active)?;
        let raw = self.submit_coalesced_sync(job)?;
        Some(Bytes::from(raw))
    }


}
