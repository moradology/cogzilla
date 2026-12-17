//! Shared GPU request/result types, coordinate source wrappers, and (on GPU builds)
//! band stitching helpers.
//!
//! Compiled unconditionally as `crate::gpu_types` in both `gpu` and non-`gpu` (`wasm32` /
//! CPU-only) builds so request/result types can never drift between `gpu_backend` and `gpu_stub`.

use crate::shims::{ExprOp, ExprProgram};
use bytes::Bytes;
use cogzilla_kernel::{
    BandSource, ColorFormula, ColormapName, DemAlgorithm, LuptonParams, OutputFormat,
    PansharpenParams, ResampleMode, RgbStyle, SingleBandStyle, SpeckleAlgorithm, SpectralExpr,
};
#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
use cogzilla_proj::CoordPlan;

pub use cogzilla_raster::DecodeMask;

/// Backend-independent GPU scheduling class hint propagated from request admission (#3391).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum GpuWorkClass {
    #[default]
    Auto,
    #[allow(dead_code)]
    Interactive,
    Bulk,
}

impl GpuWorkClass {
    /// Classify a GPU render from its pixel count, bulk-export permit, and ambient bulk-export
    /// scope (single source of truth across bbox, mixed-grid, pansharpen, and Zarr; #3403).
    #[inline]
    pub(crate) fn for_render(pixels: usize, has_bulk_permit: bool) -> Self {
        if has_bulk_permit
            || pixels > crate::context::BULK_EXPORT_PIXEL_THRESHOLD as usize
            || crate::context::in_bulk_export_scope()
        {
            Self::Bulk
        } else {
            Self::Auto
        }
    }
}

#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
impl GpuWorkClass {
    #[inline]
    pub(crate) const fn into_gpu(self) -> cogzilla_gpu::WorkClass {
        match self {
            Self::Auto => cogzilla_gpu::WorkClass::Auto,
            Self::Interactive => cogzilla_gpu::WorkClass::Interactive,
            Self::Bulk => cogzilla_gpu::WorkClass::Bulk,
        }
    }
}

/// Opaque VRAM single-band slab cache key.
///
/// Carries a `cogzilla_gpu::SlabKey` on GPU builds and is zero-sized otherwise, so the
/// request/result types stay identical across builds without naming GPU wire types.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SlabCacheKey {
    #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
    pub(crate) raw: cogzilla_gpu::SlabKey,
}

/// Opaque VRAM multi-band slab cache key (see [`SlabCacheKey`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MultiBandCacheKey {
    #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
    pub(crate) raw: cogzilla_gpu::MultiBandSlabKey,
}

/// Complete TiTiler-compatible band statistics reduced on the GPU, as plain data.
///
/// Converted from `cogzilla_gpu::GpuBandStats` inside the GPU backend only.
#[derive(Debug, Clone)]
pub struct ReducedBandStats {
    pub total_pixels: usize,
    pub valid_pixels: usize,
    pub masked_pixels: usize,
    pub valid_percent: f64,
    pub min: Option<f64>,
    pub max: Option<f64>,
    pub mean: Option<f64>,
    pub sum: f64,
    pub std: Option<f64>,
    pub median: Option<f64>,
    pub majority: Option<f64>,
    pub minority: Option<f64>,
    pub unique_bins: usize,
    pub percentiles: Vec<(f64, Option<f64>)>,
    pub hist_counts: Vec<u64>,
    pub hist_edges: Vec<f64>,
}

/// Coverage-/area-weighted zonal statistics reduced on the GPU, as plain data.
///
/// Converted from `cogzilla_gpu::GpuWeightedBandStats` inside the GPU backend only.
#[derive(Debug, Clone)]
pub struct ReducedWeightedBandStats {
    pub valid_pixels: usize,
    pub masked_pixels: usize,
    pub count_cov: f64,
    pub sum_cov: f64,
    pub w_total: f64,
    pub area_valid_m2: f64,
    pub min: f64,
    pub max: f64,
    pub mean: f64,
    pub std: f64,
    pub median: f64,
    pub majority: f64,
    pub minority: f64,
    pub unique_bins: usize,
    pub percentiles: Vec<(f64, f64)>,
    pub hist_counts: Vec<f64>,
    pub hist_edges: Vec<f64>,
}

/// Structured reason why an [`ExprProgram`] cannot be translated to GPU WGSL VM bytecode
/// and must fall back to CPU evaluation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GpuExprFallback {
    /// Expression references more distinct bands than the GPU multi-band slab supports (max 8).
    TooManyBands { count: usize, max: usize },
    /// Expression contains spatial neighborhood stages requiring a halo (`halo_pixels() > 0`).
    SpatialHalo { halo_pixels: usize },
    /// Expression has no bytecode instructions.
    EmptyProgram,
    /// Expression exceeds the GPU VM instruction buffer limit (max 256).
    TooManyOps { count: usize, max: usize },
    /// Expression contains a VM opcode without a GPU WGSL implementation (e.g. `IsFinite`,
    /// `IsNan`, `IsInf`, `Median`, `Std`, `Var`, `LoadStage`).
    UnsupportedOp(ExprOp),
    /// Compiled without the `gpu` Cargo feature.
    GpuDisabled,
}

/// Coordinate mapping passed from `stats::bbox` or `TileEngine` into `GpuBackend`.
#[derive(Debug, Clone, Copy)]
pub enum BboxCoordSource<'a> {
    /// Separable 1D axes (used by `/cog/preview` native previews & WebMercator/EPSG:4326 tiles).
    Separable { u: &'a [f32], v: &'a [f32] },
    /// 17×17 coarse bilinear warp grid (used by projected UTM/Albers/LCC/Polar tiles & bboxes).
    Grid2D {
        dst_w: usize,
        dst_h: usize,
        grid_u: &'a [f32; 289],
        grid_v: &'a [f32; 289],
    },
    /// Per-pixel 2D coordinate maps (used by extreme-curvature CRSs & GCP rasters).
    Exact2D {
        dst_w: usize,
        dst_h: usize,
        u_map: &'a [f32],
        v_map: &'a [f32],
    },
    /// Separable 1D axes + 1-bit-per-pixel polygon mask (64× smaller than `Exact2D`!).
    SeparableMasked {
        u: &'a [f32],
        v: &'a [f32],
        mask_bits: &'a [u32],
    },
    /// 17×17 coarse warp grid + 1-bit-per-pixel polygon mask (64× smaller than `Exact2D`!).
    Grid2DMasked {
        dst_w: usize,
        dst_h: usize,
        grid_u: &'a [f32; 289],
        grid_v: &'a [f32; 289],
        mask_bits: &'a [u32],
    },
}

#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
impl<'a> BboxCoordSource<'a> {
    pub(crate) fn from_coord_plan<const N: usize>(plan: &'a CoordPlan<N>) -> Self {
        match plan {
            CoordPlan::Separable1D { u, v, .. } => Self::Separable {
                u: u.as_slice(),
                v: v.as_slice(),
            },
            CoordPlan::Grid2D(grid) => {
                let (grid_u, grid_v) = grid.knots();
                Self::Grid2D {
                    dst_w: N,
                    dst_h: N,
                    grid_u,
                    grid_v,
                }
            }
            CoordPlan::Exact2D { u, v, .. } => Self::Exact2D {
                dst_w: N,
                dst_h: N,
                u_map: &u[..],
                v_map: &v[..],
            },
        }
    }

    /// Source pixels per output pixel, as `cogzilla_kernel::coord_plan_scale` estimates it.
    pub(crate) fn scale(&self) -> (f32, f32) {
        match *self {
            Self::Separable { u, v } | Self::SeparableMasked { u, v, .. } => {
                cogzilla_kernel::separable_coord_scale(u, v)
            }
            Self::Grid2D {
                dst_w,
                dst_h,
                grid_u,
                grid_v,
            }
            | Self::Grid2DMasked {
                dst_w,
                dst_h,
                grid_u,
                grid_v,
                ..
            } => cogzilla_kernel::grid_coord_scale(grid_u, grid_v, dst_w, dst_h),
            Self::Exact2D {
                dst_w,
                dst_h,
                u_map,
                v_map,
            } => cogzilla_kernel::exact_coord_scale(u_map, v_map, dst_w, dst_h),
        }
    }

    pub(crate) fn dims_and_upload_bytes(&self) -> Option<(usize, usize, usize)> {
        match *self {
            Self::Separable { u, v } => Some((u.len(), v.len(), 0)),
            Self::Grid2D { dst_w, dst_h, .. } => Some((dst_w, dst_h, 0)),
            Self::Exact2D {
                dst_w,
                dst_h,
                u_map,
                v_map,
            } => {
                if u_map.len() < dst_w * dst_h || v_map.len() < dst_w * dst_h {
                    return None;
                }
                Some((dst_w, dst_h, dst_w * dst_h * 8))
            }
            Self::SeparableMasked { u, v, mask_bits } => {
                let dst_w = u.len();
                let dst_h = v.len();
                let need = (dst_w * dst_h).div_ceil(32);
                if mask_bits.len() < need {
                    return None;
                }
                Some((dst_w, dst_h, need * 4))
            }
            Self::Grid2DMasked {
                dst_w,
                dst_h,
                mask_bits,
                ..
            } => {
                let need = (dst_w * dst_h).div_ceil(32);
                if mask_bits.len() < need {
                    return None;
                }
                Some((dst_w, dst_h, need * 4))
            }
        }
    }
}

/// Compute the stitched slab geometry `(base_col, base_row, width, height)` for a `BandSource`.
#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
pub fn stitch_band_source_geom(src: &BandSource<'_>) -> Option<(u32, u32, u32, u32)> {
    let base_col = src.tx0().checked_mul(src.tile_w())?;
    let base_row = src.ty0().checked_mul(src.tile_h())?;
    let max_w = (src.ifd_w().max(0) as u32).saturating_sub(base_col);
    let max_h = (src.ifd_h().max(0) as u32).saturating_sub(base_row);
    let w = src.grid_w().saturating_mul(src.tile_w()).min(max_w);
    let h = src.grid_h().saturating_mul(src.tile_h()).min(max_h);
    if w == 0 || h == 0 || (w as u64) * (h as u64) > 64 * 1024 * 1024 {
        return None;
    }
    Some((base_col, base_row, w, h))
}

/// Stitch any single- or multi-block `BandSource` (`F32`, `U16`, `U8`, `RgbU8Channel`,
/// sparse blocks, nodata override, scale/offset) directly into a caller-provided `out` slice
/// (e.g. a `mapped_at_creation` GPU buffer) using block-wise hoisted SIMD-friendly loops.
#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
pub fn stitch_band_source_into(src: &BandSource<'_>, w: u32, h: u32, out: &mut [f32]) {
    let w_us = w as usize;
    let h_us = h as usize;
    let th = src.tile_h() as usize;
    if w_us == 0 || h_us == 0 || th == 0 {
        return;
    }
    let strip_elems = th * w_us;
    for (gy, strip) in out[..w_us * h_us].chunks_mut(strip_elems).enumerate() {
        if gy >= src.grid_h() as usize {
            strip.fill(f32::NAN);
            continue;
        }
        stitch_band_row_strip(src, w_us, gy, strip);
    }
}

/// Parallel block-row wrapper around `stitch_band_source_into`: when a single band spans
/// multiple block rows (`grid_h >= 2`) and `w * h >= 524_288`, stitches disjoint horizontal
/// block-row strips in parallel via `std::thread::scope` directly into `out`.
#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
pub fn stitch_band_source_into_parallel(src: &BandSource<'_>, w: u32, h: u32, out: &mut [f32]) {
    let w_us = w as usize;
    let h_us = h as usize;
    let th = src.tile_h() as usize;
    if src.grid_h() >= 2 && w_us * h_us >= 524_288 && th > 0 {
        let strip_elems = th * w_us;
        std::thread::scope(|s| {
            for (gy, strip) in out[..w_us * h_us].chunks_mut(strip_elems).enumerate() {
                if gy >= src.grid_h() as usize {
                    strip.fill(f32::NAN);
                    continue;
                }
                s.spawn(move || {
                    stitch_band_row_strip(src, w_us, gy, strip);
                });
            }
        });
    } else {
        stitch_band_source_into(src, w, h, out);
    }
}

#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
fn stitch_band_row_strip(src: &BandSource<'_>, w_us: usize, gy: usize, strip: &mut [f32]) {
    let tw = src.tile_w() as usize;
    let th = src.tile_h() as usize;
    let strip_rows = strip.len() / w_us;
    let max_rows = strip_rows.min(th);

    let row_blocks =
        &src.blocks()[gy * (src.grid_w() as usize)..(gy + 1) * (src.grid_w() as usize)];
    let all_full = (src.grid_w() as usize * tw == w_us)
        && (max_rows == th)
        && row_blocks.iter().all(|b| {
            b.is_some_and(|blk| {
                !blk.stats.all_nodata && blk.width as usize == tw && blk.height as usize == th
            })
        });
    if !all_full {
        strip.fill(f32::NAN);
    }

    for (gx, &blk_opt) in row_blocks.iter().enumerate() {
        let dst_x0 = gx * tw;
        if dst_x0 >= w_us {
            break;
        }
        let max_cols = (w_us - dst_x0).min(tw);
        let Some(blk) = blk_opt else {
            continue;
        };
        if blk.stats.all_nodata {
            continue;
        }
        let copy_h = max_rows.min(blk.height as usize);
        let copy_w = max_cols.min(blk.width as usize);
        cogzilla_kernel::copy_band_data_rect_to_f32_with_f64_scale_scalar(
            &blk.data,
            tw,
            0,
            0,
            copy_w,
            copy_h,
            strip,
            w_us,
            dst_x0,
            0,
            src.nodata_override_scalar(),
            src.scale_offset_f64(),
            false,
        );
    }
}

/// Stitch any single- or multi-block `BandSource` into a newly allocated contiguous `Vec<f32>`.
#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
pub fn stitch_band_source(src: &BandSource<'_>) -> Option<(Vec<f32>, u32, u32, u32, u32)> {
    let (base_col, base_row, w, h) = stitch_band_source_geom(src)?;
    let mut out = vec![0.0f32; (w as usize) * (h as usize)];
    stitch_band_source_into(src, w, h, &mut out);
    Some((out, base_col, base_row, w, h))
}

/// Input planes for `GpuBackend::try_composite_mosaic`.
#[derive(Debug)]
pub enum MosaicCompositeInput<'a> {
    /// Single band across `2..=32` aligned scenes.
    Single(&'a [&'a [f32]]),
    /// `B` bands × `2..=32` aligned scenes.
    Bands(&'a [Vec<&'a [f32]>]),
    /// 3 RGB bands × `2..=32` aligned scenes.
    Rgb(&'a [&'a [&'a [f32]]; 3]),
}

/// Desired output mode for `GpuBackend::try_composite_mosaic`.
#[derive(Debug)]
pub enum MosaicCompositeOutput {
    /// Raw reduced `f32` plane(s).
    F32,
    /// Fused single-band rescale + colormap to PNG / WebP / JPEG / RawRgba.
    Styled {
        rescale: (f32, f32),
        colormap: ColormapName,
        format: OutputFormat,
        return_mask: bool,
    },
    /// Fused 3-band RGB per-channel rescale to JPEG / PNG / WebP / RawRgba.
    RgbStyled {
        rescale_min: [f32; 3],
        rescale_max: [f32; 3],
        format: OutputFormat,
        return_mask: bool,
    },
}

/// Request descriptor for `GpuBackend::try_composite_mosaic`.
#[derive(Debug)]
pub struct MosaicCompositeRequest<'a> {
    pub width: u32,
    pub height: u32,
    pub input: MosaicCompositeInput<'a>,
    pub method: cogzilla_kernel::pixel_selection::Selection,
    pub output: MosaicCompositeOutput,
}

/// Output produced by `GpuBackend::try_composite_mosaic`.
#[derive(Debug)]
pub enum MosaicCompositeResult {
    F32(Vec<f32>),
    F32Bands(Vec<Vec<f32>>),
    Bytes(Bytes),
}

impl MosaicCompositeResult {
    pub fn into_f32(self) -> Option<Vec<f32>> {
        match self {
            Self::F32(v) => Some(v),
            _ => None,
        }
    }

    pub fn into_f32_bands(self) -> Option<Vec<Vec<f32>>> {
        match self {
            Self::F32Bands(v) => Some(v),
            _ => None,
        }
    }

    pub fn into_bytes(self) -> Option<Bytes> {
        match self {
            Self::Bytes(b) => Some(b),
            _ => None,
        }
    }
}

/// Identity descriptor for a Zarr array slice + freshness validator + longitude-wrap state,
/// used to derive collision-free GPU [`SlabCacheKey`] / [`MultiBandCacheKey`] values.
#[cfg(feature = "zarr")]
#[derive(Clone, Debug)]
pub struct ZarrGpuSourceKey<'a> {
    pub store_url: &'a str,
    pub store_validator: &'a str,
    pub array_path: &'a str,
    pub pinned_slices: &'a [(usize, u64)],
    pub temporal_axis: Option<usize>,
    pub temporal_op: Option<cogzilla_zarr::TemporalOp>,
    pub temporal_params: Option<cogzilla_zarr::TemporalParams>,
    pub temporal_slices: &'a [cogzilla_zarr::TemporalSlice],
    pub unscale: bool,
    pub lon_wrap_shift: u32,
    pub nodata_override: Option<cogzilla_raster::ScalarValue>,
}

/// Band shape + resolved source planes for `GpuBackend::try_render_bbox`.
#[derive(Debug)]
pub enum GpuBboxBands<'a> {
    Single {
        cache_key: Option<SlabCacheKey>,
        src: &'a BandSource<'a>,
    },
    Dem {
        cache_key: Option<SlabCacheKey>,
        src: &'a BandSource<'a>,
        algorithm: DemAlgorithm,
        dx_m: f32,
        dy_m: f32,
    },
    DemFromExpr {
        cache_key: Option<MultiBandCacheKey>,
        srcs: &'a [BandSource<'a>],
        prog: &'a ExprProgram,
        algorithm: DemAlgorithm,
        dx_m: f32,
        dy_m: f32,
    },
    Terrain {
        cache_key: Option<SlabCacheKey>,
        src: &'a BandSource<'a>,
        algorithm: DemAlgorithm,
    },
    TerrainFromExpr {
        cache_key: Option<MultiBandCacheKey>,
        srcs: &'a [BandSource<'a>],
        prog: &'a ExprProgram,
        algorithm: DemAlgorithm,
    },
    Spectral {
        cache_key: Option<MultiBandCacheKey>,
        srcs: &'a [BandSource<'a>],
        expr: SpectralExpr,
    },
    Expr {
        cache_key: Option<MultiBandCacheKey>,
        srcs: &'a [BandSource<'a>],
        prog: &'a ExprProgram,
    },
    Rgb {
        cache_key: Option<MultiBandCacheKey>,
        srcs: &'a [BandSource<'a>; 3],
    },
    SarRgb {
        cache_key: Option<MultiBandCacheKey>,
        srcs: &'a [BandSource<'a>; 2],
    },
    ExprRgb {
        cache_key: Option<MultiBandCacheKey>,
        unique_bands: &'a [u16],
        srcs: &'a [BandSource<'a>],
        progs: &'a [ExprProgram; 3],
    },
    MultiBand {
        cache_key: Option<MultiBandCacheKey>,
        srcs: &'a [BandSource<'a>],
    },
    Speckle {
        cache_key: Option<MultiBandCacheKey>,
        srcs: &'a [BandSource<'a>],
        algorithm: SpeckleAlgorithm,
        post: Option<SpectralExpr>,
    },
    Pansharpen {
        ms_cache_key: Option<MultiBandCacheKey>,
        ms_srcs: &'a [BandSource<'a>],
        pan_cog_id: u64,
        pan_ifd_idx: usize,
        pan_decode_mask: DecodeMask,
        pan_band0: u16,
        pan_src: &'a BandSource<'a>,
    },
}

/// Desired output mode for `GpuBackend::try_render_bbox`.
#[derive(Debug)]
pub enum GpuBboxOutput<'a> {
    /// Styled single-band / DEM / Spectral / Expr output via a resolved 256-entry RGB LUT.
    StyledLut {
        style: &'a SingleBandStyle,
        rgb_lut: &'a [[u8; 3]; 256],
        return_mask: bool,
    },
    /// Styled `ShadedRelief` output with pre-OKLab hypsometric LUT and post-OKLab `ColorFormula`.
    StyledShadedRelief {
        style: &'a SingleBandStyle,
        rgb_lut: &'a [[u8; 3]; 256],
        color_formula: Option<&'a ColorFormula>,
        return_mask: bool,
    },
    /// Raw 3-plane `f32` `ShadedRelief` output for `.npy` / `.f32`.
    ShadedReliefF32 {
        style: &'a SingleBandStyle,
        rgb_lut: &'a [[u8; 3]; 256],
    },
    /// Styled RGB / SAR-RGB / Expr-RGB output with optional color formula.
    StyledRgb {
        style: &'a RgbStyle,
        color_formula: Option<&'a ColorFormula>,
        return_mask: bool,
    },
    /// Styled Lupton `asinh` RGB stretch with optional post-stretch `ColorFormula`.
    StyledLuptonRgb {
        params: &'a LuptonParams,
        resample: ResampleMode,
        format: OutputFormat,
        color_formula: Option<&'a ColorFormula>,
        return_mask: bool,
    },
    /// Raw 3-plane `f32` Lupton `asinh` RGB stretch for `.npy` / `.f32`.
    LuptonF32 {
        params: &'a LuptonParams,
        resample: ResampleMode,
    },
    /// Styled dual-`CoordPlan` pansharpening (`Brovey`, `Ihs`, `Weighted`) with optional `ColorFormula`.
    StyledPansharpen {
        params: &'a PansharpenParams,
        ms_resample: ResampleMode,
        pan_resample: ResampleMode,
        rescale_min: [f32; 3],
        rescale_max: [f32; 3],
        format: OutputFormat,
        color_formula: Option<&'a ColorFormula>,
        return_mask: bool,
    },
    /// Raw 3-plane `f32` dual-`CoordPlan` pansharpening for `.npy` / `.f32` / statistics.
    PansharpenF32 {
        params: &'a PansharpenParams,
        ms_resample: ResampleMode,
        pan_resample: ResampleMode,
    },
    /// Styled Terrain (Terrarium / TerrainRGB / Contours) output.
    StyledTerrain {
        resample: ResampleMode,
        format: OutputFormat,
        return_mask: bool,
    },
    /// Raw `f32` plane(s) for `.npy`, `.tif`, `.f32`, or multi-scene mosaic fetches.
    F32 { resample: ResampleMode },
    /// 1-pass fused GPU resampling + band statistics / histogram / percentiles.
    Stats {
        resample: ResampleMode,
        num_bins: usize,
        hist_range: Option<(f64, f64)>,
        percentiles: &'a [f64],
    },
}

/// Output produced by `GpuBackend::try_render_bbox`.
#[derive(Debug)]
pub enum GpuBboxResult {
    Bytes(Bytes),
    Stats(ReducedBandStats),
}

impl GpuBboxResult {
    pub fn into_bytes(self) -> Option<Bytes> {
        match self {
            Self::Bytes(b) => Some(b),
            _ => None,
        }
    }

    pub fn into_stats(self) -> Option<ReducedBandStats> {
        match self {
            Self::Stats(s) => Some(s),
            _ => None,
        }
    }
}

/// Shared polygon coverage, area-weighting, histogram, and percentile parameters for
/// `GpuBackend::try_reduce_weighted_zonal_stats` and
/// `GpuBackend::try_reduce_weighted_zonal_expr_stats`.
#[derive(Debug, Clone, Copy)]
pub struct WeightedZonalConfig<'a> {
    pub covs: &'a [f32],
    pub win_w: usize,
    pub row_areas: &'a [f32],
    pub area_weighted: bool,
    pub cov_eps: f32,
    pub pixel_set_eps: f32,
    pub num_bins: usize,
    pub hist_range: Option<(f64, f64)>,
    pub percentiles: &'a [f64],
}

/// Dual-`CoordPlan` pansharpening request for `GpuBackend::try_render_pansharpen_dual`.
#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
#[derive(Debug, Clone, Copy)]
pub(crate) struct PansharpenDualRequest<'a> {
    pub ms_cache_key: Option<MultiBandCacheKey>,
    pub ms_coords: BboxCoordSource<'a>,
    pub ms_srcs: &'a [BandSource<'a>],
    pub pan_cog_id: u64,
    pub pan_ifd_idx: usize,
    pub pan_decode_mask: DecodeMask,
    pub pan_band0: u16,
    pub pan_coords: BboxCoordSource<'a>,
    pub pan_src: &'a BandSource<'a>,
    pub params: &'a PansharpenParams,
    pub ms_resample: ResampleMode,
    pub pan_resample: ResampleMode,
    pub rescale_min: [f32; 3],
    pub rescale_max: [f32; 3],
    pub format: OutputFormat,
    pub color_formula: Option<&'a ColorFormula>,
    pub return_mask: bool,
}

/// Already-sampled 3-band `f32` planes and output options for
/// `GpuBackend::try_eval_lupton_rgb_planes`.
#[derive(Debug, Clone, Copy)]
pub struct LuptonPlanesRequest<'a> {
    pub planes: [&'a [f32]; 3],
    pub w: usize,
    pub h: usize,
    pub params: &'a LuptonParams,
    pub format: OutputFormat,
    pub color_formula: Option<&'a ColorFormula>,
    pub return_mask: bool,
}

/// Single-band COG slab-cache identity `(cog_id, ifd_idx, band0)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CogBandSourceId {
    pub cog_id: u64,
    pub ifd_idx: usize,
    pub band0: u16,
}

/// Multi-band COG slab-cache identity `(cog_id, ifd_idx, bands_1based)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CogMultiBandSourceId<'a> {
    pub cog_id: u64,
    pub ifd_idx: usize,
    pub bands_1based: &'a [u16],
}

/// Algorithm, optional post-filter expression, and styling for `GpuBackend::try_render_speckle`.
#[derive(Debug, Clone, Copy)]
pub struct SpeckleTileSpec<'a> {
    pub algorithm: SpeckleAlgorithm,
    pub post: Option<SpectralExpr>,
    pub single_style: &'a SingleBandStyle,
    pub rgb_style: Option<&'a RgbStyle>,
}

/// DEM algorithm and pixel spacing for GPU DEM tile/bbox rendering.
#[derive(Debug, Clone, Copy)]
pub struct DemTileParams {
    pub algorithm: DemAlgorithm,
    pub pixel_size_x_m: f32,
    pub pixel_size_y_m: f32,
}

impl DemTileParams {
    /// Construct isotropic DEM parameters (`pixel_size_x_m == pixel_size_y_m`).
    #[inline]
    pub const fn isotropic(algorithm: DemAlgorithm, pixel_size_m: f32) -> Self {
        Self {
            algorithm,
            pixel_size_x_m: pixel_size_m,
            pixel_size_y_m: pixel_size_m,
        }
    }
}

/// Pointwise terrain algorithm, resampling mode, and output format for GPU terrain rendering.
#[derive(Debug, Clone, Copy)]
pub struct TerrainOutputParams {
    pub algorithm: DemAlgorithm,
    pub resample: ResampleMode,
    pub format: OutputFormat,
}
