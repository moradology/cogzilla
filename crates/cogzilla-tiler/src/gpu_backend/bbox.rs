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

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_codec::{AlignedF32Slab, BandData, BlockStats, DecodedBand};
    use cogzilla_gpu::{GpuColormapMode, OwnedCoordPlan};
    use cogzilla_kernel::{ColormapName, DemAlgorithm, LuptonParams, RgbStyle, SingleBandStyle};

    fn make_f32_band(w: u32, h: u32, fill: impl Fn(u32, u32) -> f32) -> DecodedBand {
        let mut slab = AlignedF32Slab::filled((w * h) as usize, 0.0);
        let dst = slab.as_mut_slice();
        let mut min = f32::INFINITY;
        let mut max = f32::NEG_INFINITY;
        let mut any_nodata = false;
        let mut any_valid = false;
        for y in 0..h {
            for x in 0..w {
                let v = fill(x, y);
                if v.is_nan() {
                    any_nodata = true;
                } else {
                    any_valid = true;
                    min = min.min(v);
                    max = max.max(v);
                }
                dst[(y * w + x) as usize] = v;
            }
        }
        DecodedBand {
            data: BandData::F32(slab),
            width: w,
            height: h,
            stats: BlockStats {
                all_nodata: !any_valid,
                no_nodata: !any_nodata,
                min: if any_valid { min } else { 0.0 },
                max: if any_valid { max } else { 0.0 },
            },
        }
    }

    fn default_single_style(format: OutputFormat, resample: ResampleMode) -> SingleBandStyle {
        SingleBandStyle {
            rescale_min: 0.0,
            rescale_max: 255.0,
            colormap: ColormapName::Viridis,
            resample,
            format,
        }
    }

    fn default_rgb_style(format: OutputFormat, resample: ResampleMode) -> RgbStyle {
        RgbStyle {
            rescale_min: [0.0; 3],
            rescale_max: [255.0; 3],
            resample,
            format,
        }
    }

    #[test]
    fn bbox_coord_source_dims_and_upload_bytes_exact() {
        let u = [0.5f32, 1.5, 2.5, 3.5, 4.5];
        let v = [0.5f32, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5];
        assert_eq!(
            BboxCoordSource::Separable { u: &u, v: &v }.dims_and_upload_bytes(),
            Some((5, 7, 0))
        );
        assert_eq!(
            BboxCoordSource::Separable { u: &[], v: &v }.dims_and_upload_bytes(),
            Some((0, 7, 0))
        );

        let grid = [0.0f32; 289];
        assert_eq!(
            BboxCoordSource::Grid2D {
                dst_w: 16,
                dst_h: 12,
                grid_u: &grid,
                grid_v: &grid,
            }
            .dims_and_upload_bytes(),
            Some((16, 12, 0))
        );

        // Exact2D: 4 * 3 = 12 pixels -> 12 * 8 = 96 upload bytes; under-length rejected.
        let exact_ok = vec![0.0f32; 12];
        let exact_short = vec![0.0f32; 11];
        assert_eq!(
            BboxCoordSource::Exact2D {
                dst_w: 4,
                dst_h: 3,
                u_map: &exact_ok,
                v_map: &exact_ok,
            }
            .dims_and_upload_bytes(),
            Some((4, 3, 96))
        );
        assert_eq!(
            BboxCoordSource::Exact2D {
                dst_w: 4,
                dst_h: 3,
                u_map: &exact_short,
                v_map: &exact_ok,
            }
            .dims_and_upload_bytes(),
            None
        );
        assert_eq!(
            BboxCoordSource::Exact2D {
                dst_w: 4,
                dst_h: 3,
                u_map: &exact_ok,
                v_map: &exact_short,
            }
            .dims_and_upload_bytes(),
            None
        );

        // SeparableMasked: 5 * 7 = 35 pixels -> ceil(35 / 32) = 2 u32 words -> 8 bytes.
        let mask_ok = [u32::MAX; 2];
        let mask_short = [u32::MAX; 1];
        assert_eq!(
            BboxCoordSource::SeparableMasked {
                u: &u,
                v: &v,
                mask_bits: &mask_ok,
            }
            .dims_and_upload_bytes(),
            Some((5, 7, 8))
        );
        assert_eq!(
            BboxCoordSource::SeparableMasked {
                u: &u,
                v: &v,
                mask_bits: &mask_short,
            }
            .dims_and_upload_bytes(),
            None
        );

        // Grid2DMasked: 8 * 4 = 32 pixels -> exactly 1 u32 word -> 4 bytes.
        let mask_1 = [u32::MAX; 1];
        assert_eq!(
            BboxCoordSource::Grid2DMasked {
                dst_w: 8,
                dst_h: 4,
                grid_u: &grid,
                grid_v: &grid,
                mask_bits: &mask_1,
            }
            .dims_and_upload_bytes(),
            Some((8, 4, 4))
        );
        assert_eq!(
            BboxCoordSource::Grid2DMasked {
                dst_w: 8,
                dst_h: 5, // 40 pixels -> needs 2 words
                grid_u: &grid,
                grid_v: &grid,
                mask_bits: &mask_1,
            }
            .dims_and_upload_bytes(),
            None
        );
    }

    #[test]
    fn map_resample_on_widened_guards_modes_and_shrink_ratios() {
        let u_1x: Vec<f32> = (0..16).map(|i| i as f32 + 0.5).collect();
        let u_2x: Vec<f32> = (0..16).map(|i| i as f32 * 2.0 + 0.5).collect();
        let u_5x: Vec<f32> = (0..16).map(|i| i as f32 * 5.0 + 0.5).collect();

        let coords_1x = BboxCoordSource::Separable { u: &u_1x, v: &u_1x };
        let coords_2x = BboxCoordSource::Separable { u: &u_2x, v: &u_2x };
        let coords_5x = BboxCoordSource::Separable { u: &u_5x, v: &u_5x };

        assert_eq!(coords_1x.scale(), (1.0, 1.0));
        assert_eq!(coords_2x.scale(), (2.0, 2.0));
        assert_eq!(coords_5x.scale(), (5.0, 5.0));

        // Supported modes at 1x and 2x (<= MAX_GPU_WIDEN_SCALE = 4.0) map cleanly.
        for (mode, expected) in [
            (ResampleMode::Nearest, GpuColormapMode::Nearest),
            (ResampleMode::Bilinear, GpuColormapMode::Bilinear),
            (ResampleMode::Cubic, GpuColormapMode::Cubic),
            (ResampleMode::Lanczos, GpuColormapMode::Lanczos3),
        ] {
            assert_eq!(map_resample_on_widened(mode, &coords_1x), Some(expected));
            assert_eq!(map_resample_on_widened(mode, &coords_2x), Some(expected));
        }

        // At 5x shrink (> MAX_GPU_WIDEN_SCALE), convolution modes fall back to CPU (`None`),
        // while Nearest still stays on GPU.
        assert_eq!(
            map_resample_on_widened(ResampleMode::Nearest, &coords_5x),
            Some(GpuColormapMode::Nearest)
        );
        for mode in [ResampleMode::Bilinear, ResampleMode::Cubic, ResampleMode::Lanczos] {
            assert_eq!(
                map_resample_on_widened(mode, &coords_5x),
                None,
                "expected {mode:?} at 5x shrink to fall back to CPU"
            );
        }

        // Unsupported aggregation resampling modes always return None even at 1x scale.
        for unsupported in [
            ResampleMode::Average,
            ResampleMode::Mode,
            ResampleMode::Max,
            ResampleMode::Min,
            ResampleMode::Med,
            ResampleMode::Q1,
            ResampleMode::Q3,
            ResampleMode::Sum,
            ResampleMode::Rms,
        ] {
            assert_eq!(
                map_resample_on_widened(unsupported, &coords_1x),
                None,
                "expected {unsupported:?} to be unsupported on GPU"
            );
        }
    }

    #[test]
    fn styled_pixel_output_for_lut_routes_indexed_rgba_and_unsupported_formats() {
        let viridis = &ColormapName::Viridis.lut().rgb;
        assert_eq!(
            styled_pixel_output_for_lut(OutputFormat::Png, true, false, viridis),
            Some(GpuPixelOutput::IndexedU8)
        );
        assert_eq!(
            styled_pixel_output_for_lut(OutputFormat::Png, false, false, viridis),
            Some(GpuPixelOutput::Rgba8)
        );
        assert_eq!(
            styled_pixel_output_for_lut(OutputFormat::Png, true, true, viridis),
            Some(GpuPixelOutput::Rgba8)
        );
        assert_eq!(
            styled_pixel_output_for_lut(OutputFormat::RawRgba, true, false, viridis),
            Some(GpuPixelOutput::Rgba8)
        );
        assert_eq!(
            styled_pixel_output_for_lut(OutputFormat::Jpeg { quality: 85 }, true, false, viridis),
            Some(GpuPixelOutput::Rgba8)
        );
        assert_eq!(
            styled_pixel_output_for_lut(
                OutputFormat::Webp {
                    quality: Some(80.0),
                },
                true,
                false,
                viridis,
            ),
            Some(GpuPixelOutput::Rgba8)
        );
        for non_rgba in [OutputFormat::RawF32, OutputFormat::Npy] {
            assert_eq!(
                styled_pixel_output_for_lut(non_rgba, true, false, viridis),
                None,
                "expected {non_rgba:?} to return None"
            );
        }

        // Grayscale LUT routes through Rgba8 even for masked PNG so CPU L/LA parity is preserved.
        let grayscale: [[u8; 3]; 256] = std::array::from_fn(|i| [i as u8, i as u8, i as u8]);
        assert_eq!(
            styled_pixel_output_for_lut(OutputFormat::Png, true, false, &grayscale),
            Some(GpuPixelOutput::Rgba8)
        );
    }

    #[test]
    fn to_owned_plan_shifts_all_variants_by_slab_base_offset() {
        let u = [256.5f32, 257.5, 258.5];
        let v = [512.25f32, 513.25];
        match to_owned_plan(BboxCoordSource::Separable { u: &u, v: &v }, 256.0, 512.0) {
            OwnedCoordPlan::Separable1D { u: ou, v: ov } => {
                assert_eq!(ou, vec![0.5, 1.5, 2.5]);
                assert_eq!(ov, vec![0.25, 1.25]);
            }
            other => panic!("expected Separable1D, got {other:?}"),
        }

        let mask = [0b1010_1100u32];
        match to_owned_plan(
            BboxCoordSource::SeparableMasked {
                u: &u,
                v: &v,
                mask_bits: &mask,
            },
            256.0,
            512.0,
        ) {
            OwnedCoordPlan::SeparableMasked {
                dst_w,
                dst_h,
                uv_packed,
                mask_bits,
            } => {
                assert_eq!((dst_w, dst_h), (3, 2));
                assert_eq!(uv_packed, vec![0.5, 1.5, 2.5, 0.25, 1.25]);
                assert_eq!(mask_bits, vec![0b1010_1100u32]);
            }
            other => panic!("expected SeparableMasked, got {other:?}"),
        }

        let grid_u = [300.0f32; 289];
        let grid_v = [600.0f32; 289];
        match to_owned_plan(
            BboxCoordSource::Grid2D {
                dst_w: 8,
                dst_h: 6,
                grid_u: &grid_u,
                grid_v: &grid_v,
            },
            256.0,
            512.0,
        ) {
            OwnedCoordPlan::Grid2D {
                dst_w,
                dst_h,
                grid_u: gu,
                grid_v: gv,
            } => {
                assert_eq!((dst_w, dst_h), (8, 6));
                assert_eq!(gu[0], 44.0);
                assert_eq!(gu[288], 44.0);
                assert_eq!(gv[0], 88.0);
                assert_eq!(gv[288], 88.0);
            }
            other => panic!("expected Grid2D, got {other:?}"),
        }

        let u_map = [260.0f32, 261.0, 262.0, 263.0];
        let v_map = [520.0f32, 521.0, 522.0, 523.0];
        match to_owned_plan(
            BboxCoordSource::Exact2D {
                dst_w: 2,
                dst_h: 2,
                u_map: &u_map,
                v_map: &v_map,
            },
            256.0,
            512.0,
        ) {
            OwnedCoordPlan::Exact2D {
                dst_w,
                dst_h,
                u: ou,
                v: ov,
            } => {
                assert_eq!((dst_w, dst_h), (2, 2));
                assert_eq!(ou, vec![4.0, 5.0, 6.0, 7.0]);
                assert_eq!(ov, vec![8.0, 9.0, 10.0, 11.0]);
            }
            other => panic!("expected Exact2D, got {other:?}"),
        }
    }

    #[test]
    fn gpu_bbox_result_accessors_extract_matching_variant() {
        let b = GpuBboxResult::Bytes(Bytes::from_static(b"ok"));
        assert_eq!(b.into_bytes(), Some(Bytes::from_static(b"ok")));

        let b2 = GpuBboxResult::Bytes(Bytes::from_static(b"ok"));
        assert!(b2.into_stats().is_none());

        let stats = GpuBandStats {
            total_pixels: 4,
            valid_pixels: 4,
            masked_pixels: 0,
            valid_percent: 100.0,
            min: Some(1.0),
            max: Some(10.0),
            mean: Some(5.5),
            sum: 22.0,
            std: Some(2.5),
            median: Some(5.5),
            majority: None,
            minority: None,
            unique_bins: 4,
            percentiles: vec![],
            hist_counts: vec![],
            hist_edges: vec![],
        };
        let s = GpuBboxResult::Stats(stats.clone());
        let extracted = s.into_stats().expect("expected Stats");
        assert_eq!(extracted.valid_pixels, 4);
        assert_eq!(extracted.sum, 22.0);

        let s2 = GpuBboxResult::Stats(stats);
        assert!(s2.into_bytes().is_none());
    }

    #[test]
    fn prepare_bbox_single_band_and_f32_guards_and_job_shape() {
        let Some(gpu) = GpuBackend::try_init_test(64 * 1024 * 1024) else {
            eprintln!("skipping GPU bbox prepare guard test (no adapter)");
            return;
        };

        let band = make_f32_band(32, 32, |x, y| (x + y * 2) as f32);
        let refs = [Some(&band)];
        let src = BandSource::new(64, 64, 32, 32, 1, 1, 1, 1, &refs);
        let u: Vec<f32> = (0..16).map(|i| 32.5 + i as f32).collect();
        let v: Vec<f32> = (0..12).map(|i| 32.5 + i as f32).collect();
        let u_5x: Vec<f32> = (0..8).map(|i| 32.5 + i as f32 * 5.0).collect();
        let lut = &ColormapName::Viridis.lut().rgb;

        // 1. Zero width / zero height -> None.
        let style_rgba = default_single_style(OutputFormat::RawRgba, ResampleMode::Bilinear);
        let out_rgba = StyledOutput {
            style: &style_rgba,
            rgb_lut: lut,
            return_mask: true,
        };
        assert!(
            gpu.prepare_bbox_single_band(
                None,
                BboxCoordSource::Separable { u: &[], v: &v },
                &src,
                out_rgba,
                1,
            )
            .is_none()
        );
        assert!(
            gpu.prepare_bbox_single_band(
                None,
                BboxCoordSource::Separable { u: &u, v: &[] },
                &src,
                out_rgba,
                1,
            )
            .is_none()
        );
        assert!(
            gpu.prepare_bbox_single_band_f32(
                None,
                BboxCoordSource::Separable { u: &[], v: &v },
                &src,
                ResampleMode::Nearest,
                1,
            )
            .is_none()
        );

        // 2. Unsupported resample mode -> None.
        let style_avg = default_single_style(OutputFormat::RawRgba, ResampleMode::Average);
        assert!(
            gpu.prepare_bbox_single_band(
                None,
                BboxCoordSource::Separable { u: &u, v: &v },
                &src,
                StyledOutput {
                    style: &style_avg,
                    rgb_lut: lut,
                    return_mask: true,
                },
                1,
            )
            .is_none()
        );
        assert!(
            gpu.prepare_bbox_single_band_f32(
                None,
                BboxCoordSource::Separable { u: &u, v: &v },
                &src,
                ResampleMode::Average,
                1,
            )
            .is_none()
        );

        // 3. Shrink > MAX_GPU_WIDEN_SCALE with Bilinear -> None; Nearest succeeds.
        assert!(
            gpu.prepare_bbox_single_band_f32(
                None,
                BboxCoordSource::Separable { u: &u_5x, v: &u_5x },
                &src,
                ResampleMode::Bilinear,
                1,
            )
            .is_none()
        );
        assert!(
            gpu.prepare_bbox_single_band_f32(
                None,
                BboxCoordSource::Separable { u: &u_5x, v: &u_5x },
                &src,
                ResampleMode::Nearest,
                1,
            )
            .is_some()
        );

        // 4. Unsupported output format for styled single-band -> None.
        let style_npy = default_single_style(OutputFormat::Npy, ResampleMode::Nearest);
        assert!(
            gpu.prepare_bbox_single_band(
                None,
                BboxCoordSource::Separable { u: &u, v: &v },
                &src,
                StyledOutput {
                    style: &style_npy,
                    rgb_lut: lut,
                    return_mask: true,
                },
                1,
            )
            .is_none()
        );

        // 5. Under-length Exact2D -> None.
        let short = [32.5f32; 4];
        assert!(
            gpu.prepare_bbox_single_band(
                None,
                BboxCoordSource::Exact2D {
                    dst_w: 4,
                    dst_h: 4,
                    u_map: &short,
                    v_map: &short,
                },
                &src,
                out_rgba,
                1,
            )
            .is_none()
        );

        // 6. Valid styled RawRgba -> Rgba8 with exact shifted plan coords and packed LUT.
        let (job, out_kind, dst_w, dst_h) = gpu
            .prepare_bbox_single_band(
                None,
                BboxCoordSource::Separable { u: &u, v: &v },
                &src,
                out_rgba,
                1,
            )
            .expect("expected valid RawRgba job");
        assert_eq!(out_kind, GpuPixelOutput::Rgba8);
        assert_eq!((dst_w, dst_h), (16, 12));
        match job {
            CoalescedJob::Colormap {
                plan,
                mode,
                rescale_min,
                rescale_max,
                lut_u32,
                output,
                ..
            } => {
                assert_eq!(mode, GpuColormapMode::Bilinear);
                assert_eq!(rescale_min, 0.0);
                assert_eq!(rescale_max, 255.0);
                assert_eq!(lut_u32, pack_rgb_lut(lut));
                assert_eq!(output, CoalescedOutput::Rgba8);
                match plan {
                    OwnedCoordPlan::Separable1D { u: pu, v: pv } => {
                        assert_eq!(pu[0], 0.5);
                        assert_eq!(pv[0], 0.5);
                    }
                    other => panic!("expected Separable1D, got {other:?}"),
                }
            }
            other => panic!("expected Colormap job, got {other:?}"),
        }

        // 7. Valid styled masked PNG with smooth LUT -> IndexedU8.
        let style_png = default_single_style(OutputFormat::Png, ResampleMode::Nearest);
        let (_, png_kind, _, _) = gpu
            .prepare_bbox_single_band(
                None,
                BboxCoordSource::Separable { u: &u, v: &v },
                &src,
                StyledOutput {
                    style: &style_png,
                    rgb_lut: lut,
                    return_mask: true,
                },
                1,
            )
            .expect("expected valid PNG job");
        assert_eq!(png_kind, GpuPixelOutput::IndexedU8);

        // 8. Valid single-band f32 job -> CoalescedOutput::RawF32.
        let f32_job = gpu
            .prepare_bbox_single_band_f32(
                None,
                BboxCoordSource::Separable { u: &u, v: &v },
                &src,
                ResampleMode::Cubic,
                1,
            )
            .expect("expected valid RawF32 job");
        match f32_job {
            CoalescedJob::Colormap { mode, output, .. } => {
                assert_eq!(mode, GpuColormapMode::Cubic);
                assert_eq!(output, CoalescedOutput::RawF32);
            }
            other => panic!("expected Colormap RawF32 job, got {other:?}"),
        }
    }

    #[test]
    fn try_render_bbox_unfilled_cells_and_prepare_bbox_job_variants() {
        let Some(gpu) = GpuBackend::try_init_test(64 * 1024 * 1024) else {
            eprintln!("skipping GPU bbox dispatch table test (no adapter)");
            return;
        };

        let band = make_f32_band(16, 16, |x, y| (x * 8 + y * 4) as f32);
        let refs = [Some(&band)];
        let src = BandSource::new(16, 16, 16, 16, 0, 0, 1, 1, &refs);
        let rgb_srcs = [
            BandSource::new(16, 16, 16, 16, 0, 0, 1, 1, &refs),
            BandSource::new(16, 16, 16, 16, 0, 0, 1, 1, &refs),
            BandSource::new(16, 16, 16, 16, 0, 0, 1, 1, &refs),
        ];
        let u: Vec<f32> = (0..8).map(|i| i as f32 + 0.5).collect();
        let v: Vec<f32> = (0..8).map(|i| i as f32 + 0.5).collect();
        let coords = BboxCoordSource::Separable { u: &u, v: &v };

        let style_rgba = default_single_style(OutputFormat::RawRgba, ResampleMode::Nearest);
        let style_png = default_single_style(OutputFormat::Png, ResampleMode::Nearest);
        let rgb_style = default_rgb_style(OutputFormat::RawRgba, ResampleMode::Nearest);
        let lut = &ColormapName::Viridis.lut().rgb;
        let gray_lut: [[u8; 3]; 256] = std::array::from_fn(|i| [i as u8; 3]);
        let lupton = LuptonParams::default();

        // Unfilled (bands, out) cells in try_render_bbox must return None cleanly.
        let single_bands = GpuBboxBands::Single {
            cache_key: None,
            src: &src,
        };
        let rgb_bands = GpuBboxBands::Rgb {
            cache_key: None,
            srcs: &rgb_srcs,
        };
        let multi_bands = GpuBboxBands::MultiBand {
            cache_key: None,
            srcs: &rgb_srcs,
        };
        let terrain_bands = GpuBboxBands::Terrain {
            cache_key: None,
            src: &src,
            algorithm: DemAlgorithm::Terrarium {
                nodata_height: None,
            },
        };

        assert!(
            gpu.try_render_bbox(
                coords,
                &single_bands,
                &GpuBboxOutput::StyledRgb {
                    style: &rgb_style,
                    color_formula: None,
                    return_mask: true,
                },
            )
            .is_none()
        );
        assert!(
            gpu.try_render_bbox(
                coords,
                &single_bands,
                &GpuBboxOutput::StyledTerrain {
                    resample: ResampleMode::Nearest,
                    format: OutputFormat::Png,
                    return_mask: true,
                },
            )
            .is_none()
        );
        assert!(
            gpu.try_render_bbox(
                coords,
                &single_bands,
                &GpuBboxOutput::LuptonF32 {
                    params: &lupton,
                    resample: ResampleMode::Nearest,
                },
            )
            .is_none()
        );
        assert!(
            gpu.try_render_bbox(
                coords,
                &rgb_bands,
                &GpuBboxOutput::StyledLut {
                    style: &style_rgba,
                    rgb_lut: lut,
                    return_mask: true,
                },
            )
            .is_none()
        );
        assert!(
            gpu.try_render_bbox(
                coords,
                &rgb_bands,
                &GpuBboxOutput::F32 {
                    resample: ResampleMode::Nearest,
                },
            )
            .is_none()
        );
        assert!(
            gpu.try_render_bbox(
                coords,
                &multi_bands,
                &GpuBboxOutput::StyledLut {
                    style: &style_rgba,
                    rgb_lut: lut,
                    return_mask: true,
                },
            )
            .is_none()
        );
        assert!(
            gpu.try_render_bbox(
                coords,
                &terrain_bands,
                &GpuBboxOutput::Stats {
                    resample: ResampleMode::Nearest,
                    num_bins: 10,
                    hist_range: None,
                    percentiles: &[],
                },
            )
            .is_none()
        );

        // prepare_bbox_job: verify all 4 supported arms + post variants + unsupported fallback.
        let prep_f32 = gpu
            .prepare_bbox_job(
                coords,
                &single_bands,
                &GpuBboxOutput::F32 {
                    resample: ResampleMode::Nearest,
                },
            )
            .expect("Single+F32 should prepare");
        assert!(matches!(prep_f32.post, PreparedGpuBboxPost::RawF32));

        let prep_multi = gpu
            .prepare_bbox_job(
                coords,
                &multi_bands,
                &GpuBboxOutput::F32 {
                    resample: ResampleMode::Nearest,
                },
            )
            .expect("MultiBand+F32 should prepare");
        assert!(matches!(prep_multi.post, PreparedGpuBboxPost::RawF32));

        let prep_indexed = gpu
            .prepare_bbox_job(
                coords,
                &single_bands,
                &GpuBboxOutput::StyledLut {
                    style: &style_png,
                    rgb_lut: lut,
                    return_mask: true,
                },
            )
            .expect("Single+StyledLut(Png,Viridis) should prepare");
        assert!(matches!(
            prep_indexed.post,
            PreparedGpuBboxPost::StyledIndexed {
                dst_w: 8,
                dst_h: 8,
                ..
            }
        ));

        let prep_gray_png = gpu
            .prepare_bbox_job(
                coords,
                &single_bands,
                &GpuBboxOutput::StyledLut {
                    style: &style_png,
                    rgb_lut: &gray_lut,
                    return_mask: true,
                },
            )
            .expect("Single+StyledLut(Png,Gray) should prepare as Rgba");
        assert!(matches!(
            prep_gray_png.post,
            PreparedGpuBboxPost::Rgba {
                dst_w: 8,
                dst_h: 8,
                format: OutputFormat::Png,
                return_mask: true,
            }
        ));

        let prep_rgb = gpu
            .prepare_bbox_job(
                coords,
                &rgb_bands,
                &GpuBboxOutput::StyledRgb {
                    style: &rgb_style,
                    color_formula: None,
                    return_mask: true,
                },
            )
            .expect("Rgb+StyledRgb should prepare");
        assert!(matches!(
            prep_rgb.post,
            PreparedGpuBboxPost::Rgba {
                dst_w: 8,
                dst_h: 8,
                format: OutputFormat::RawRgba,
                return_mask: true,
            }
        ));

        // Styles not split into prepare_bbox_job return None (handled by try_render_bbox).
        assert!(
            gpu.prepare_bbox_job(
                coords,
                &single_bands,
                &GpuBboxOutput::Stats {
                    resample: ResampleMode::Nearest,
                    num_bins: 10,
                    hist_range: None,
                    percentiles: &[],
                },
            )
            .is_none()
        );
        assert!(
            gpu.prepare_bbox_job(
                coords,
                &terrain_bands,
                &GpuBboxOutput::StyledTerrain {
                    resample: ResampleMode::Nearest,
                    format: OutputFormat::Png,
                    return_mask: true,
                },
            )
            .is_none()
        );
    }

    #[test]
    fn try_render_bbox_single_band_f32_matches_cpu_with_nodata_and_mask() {
        let Some(gpu) = GpuBackend::try_init_test(64 * 1024 * 1024) else {
            eprintln!("skipping GPU bbox f32 parity test (no adapter)");
            return;
        };

        // 32x32 linear plane v(x, y) = 10 + 2*x + 5*y, placed at block offset (tx0=1, ty0=2)
        // so base_col = 32, base_row = 64. Diagonal pixels (x == y) are nodata (NaN).
        let band = make_f32_band(32, 32, |x, y| {
            if x == y {
                f32::NAN
            } else {
                10.0 + 2.0 * x as f32 + 5.0 * y as f32
            }
        });
        let refs = [Some(&band)];
        let src = BandSource::new(96, 128, 32, 32, 1, 2, 1, 1, &refs);

        let dst_w = 16usize;
        let dst_h = 16usize;
        let u: Vec<f32> = (0..dst_w).map(|i| 32.0 + i as f32).collect();
        let v: Vec<f32> = (0..dst_h).map(|i| 64.0 + i as f32).collect();
        let bands = GpuBboxBands::Single {
            cache_key: None,
            src: &src,
        };

        // 1. Nearest raw f32 via unified try_render_bbox entrypoint.
        let raw = gpu
            .try_render_bbox(
                BboxCoordSource::Separable { u: &u, v: &v },
                &bands,
                &GpuBboxOutput::F32 {
                    resample: ResampleMode::Nearest,
                },
            )
            .and_then(GpuBboxResult::into_bytes)
            .expect("GPU single-band f32 render should succeed");
        assert_eq!(raw.len(), dst_w * dst_h * 4);

        for py in 0..dst_h {
            for px in 0..dst_w {
                let off = (py * dst_w + px) * 4;
                let got = f32::from_le_bytes(raw[off..off + 4].try_into().unwrap());
                if px == py {
                    assert!(got.is_nan(), "expected NaN at nodata ({px}, {py}), got {got}");
                } else {
                    let expected = 10.0 + 2.0 * px as f32 + 5.0 * py as f32;
                    assert!(
                        (got - expected).abs() < 1e-4,
                        "mismatch at ({px}, {py}): got {got}, expected {expected}"
                    );
                }
            }
        }

        // 2. SeparableMasked with 1-bit checkerboard polygon mask: masked-out pixels must be NaN.
        let mut mask_bits = vec![0u32; (dst_w * dst_h).div_ceil(32)];
        for py in 0..dst_h {
            for px in 0..dst_w {
                if (px + py) % 2 == 0 {
                    let idx = py * dst_w + px;
                    mask_bits[idx / 32] |= 1u32 << (idx % 32);
                }
            }
        }
        let masked_raw = gpu
            .try_render_bbox(
                BboxCoordSource::SeparableMasked {
                    u: &u,
                    v: &v,
                    mask_bits: &mask_bits,
                },
                &bands,
                &GpuBboxOutput::F32 {
                    resample: ResampleMode::Nearest,
                },
            )
            .and_then(GpuBboxResult::into_bytes)
            .expect("GPU masked single-band f32 render should succeed");
        assert_eq!(masked_raw.len(), dst_w * dst_h * 4);

        for py in 0..dst_h {
            for px in 0..dst_w {
                let off = (py * dst_w + px) * 4;
                let got = f32::from_le_bytes(masked_raw[off..off + 4].try_into().unwrap());
                let in_mask = (px + py) % 2 == 0;
                if !in_mask || px == py {
                    assert!(
                        got.is_nan(),
                        "expected NaN at ({px}, {py}) (in_mask={in_mask}), got {got}"
                    );
                } else {
                    let expected = 10.0 + 2.0 * px as f32 + 5.0 * py as f32;
                    assert!(
                        (got - expected).abs() < 1e-4,
                        "masked mismatch at ({px}, {py}): got {got}, expected {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn try_render_bbox_single_band_styled_rgba_and_stats_match_cpu() {
        let Some(gpu) = GpuBackend::try_init_test(64 * 1024 * 1024) else {
            eprintln!("skipping GPU bbox styled RGBA + stats parity test (no adapter)");
            return;
        };

        let band = make_f32_band(16, 16, |x, y| {
            if x == 0 && y == 0 || x == 15 && y == 15 {
                f32::NAN
            } else {
                (y * 16 + x) as f32
            }
        });
        let refs = [Some(&band)];
        let src = BandSource::new(16, 16, 16, 16, 0, 0, 1, 1, &refs);
        let u: Vec<f32> = (0..16).map(|i| i as f32).collect();
        let v: Vec<f32> = (0..16).map(|i| i as f32).collect();
        let coords = BboxCoordSource::Separable { u: &u, v: &v };
        let bands = GpuBboxBands::Single {
            cache_key: None,
            src: &src,
        };

        // 1. Styled RawRgba parity against CPU Viridis LUT + nodata alpha=0.
        let style = default_single_style(OutputFormat::RawRgba, ResampleMode::Nearest);
        let lut = &ColormapName::Viridis.lut().rgb;
        let rgba = gpu
            .try_render_bbox(
                coords,
                &bands,
                &GpuBboxOutput::StyledLut {
                    style: &style,
                    rgb_lut: lut,
                    return_mask: true,
                },
            )
            .and_then(GpuBboxResult::into_bytes)
            .expect("GPU styled RawRgba render should succeed");
        assert_eq!(rgba.len(), 16 * 16 * 4);

        let mut max_channel_diff = 0i32;
        for py in 0..16usize {
            for px in 0..16usize {
                let off = (py * 16 + px) * 4;
                if (px == 0 && py == 0) || (px == 15 && py == 15) {
                    assert_eq!(rgba[off + 3], 0, "nodata pixel ({px}, {py}) must have alpha 0");
                } else {
                    assert_eq!(rgba[off + 3], 255, "valid pixel ({px}, {py}) must have alpha 255");
                    let ci = py * 16 + px;
                    for ch in 0..3 {
                        let diff = (i32::from(rgba[off + ch]) - i32::from(lut[ci][ch])).abs();
                        max_channel_diff = max_channel_diff.max(diff);
                    }
                }
            }
        }
        assert!(
            max_channel_diff <= 1,
            "styled RawRgba max channel diff {max_channel_diff} > 1"
        );

        // 2. Styled PNG emits valid PNG signature via IndexedU8 path.
        let style_png = default_single_style(OutputFormat::Png, ResampleMode::Nearest);
        let png = gpu
            .try_render_bbox(
                coords,
                &bands,
                &GpuBboxOutput::StyledLut {
                    style: &style_png,
                    rgb_lut: lut,
                    return_mask: true,
                },
            )
            .and_then(GpuBboxResult::into_bytes)
            .expect("GPU styled PNG render should succeed");
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"), "expected valid PNG header");

        // 3. Fused GPU Stats parity via try_render_bbox: values 1..=254 (254 valid pixels).
        let stats = gpu
            .try_render_bbox(
                coords,
                &bands,
                &GpuBboxOutput::Stats {
                    resample: ResampleMode::Nearest,
                    num_bins: 10,
                    hist_range: None,
                    percentiles: &[50.0],
                },
            )
            .and_then(GpuBboxResult::into_stats)
            .expect("GPU single-band stats should succeed");
        assert_eq!(stats.valid_pixels, 254);
        assert_eq!(stats.masked_pixels, 2);
        assert_eq!(stats.min, Some(1.0));
        assert_eq!(stats.max, Some(254.0));
        // Sum of 1..=254 = 254 * 255 / 2 = 32385, mean = 127.5.
        assert!((stats.sum - 32385.0).abs() < 1e-2, "sum={}", stats.sum);
        let mean = stats.mean.expect("expected mean");
        assert!((mean - 127.5).abs() < 1e-3, "mean={mean}");
    }
}
