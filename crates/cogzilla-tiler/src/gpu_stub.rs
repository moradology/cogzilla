//! Zero-cost CPU-only stub for `crate::gpu_backend` compiled when `--no-default-features`
//! disables the `gpu` Cargo feature (#458).
//!
//! Because `GpuBackend::try_init` always returns `None` and every method is `#[inline(always)]`
//! returning `None`, LLVM dead-code-eliminates every GPU attempt branch in CPU-only builds.
//! All request/result types are shared unconditionally from [`crate::gpu_types`] so they can
//! never drift from `gpu_backend`.

use std::sync::Arc;

use crate::shims::ExprProgram;
use bytes::Bytes;
use cogzilla_kernel::{
    BandSource, ColorFormula, ColormapName, CustomColormapLookup, LuptonParams, OutputFormat,
    ResampleMode, RgbStyle, SingleBandStyle, SpectralExpr,
};
use cogzilla_proj::CoordPlan;

pub use crate::gpu_types::*;

/// Stub GPU cache statistics returned by [`StubSlabCache::stats`].
#[derive(Clone, Copy, Debug, Default)]
pub struct StubCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub used_bytes: usize,
    pub max_bytes: usize,
}

/// Stub GPU slab cache (never populated in CPU-only builds).
#[derive(Debug, Default)]
pub struct StubSlabCache;

impl StubSlabCache {
    #[inline(always)]
    pub fn clear(&self) {}

    #[inline(always)]
    pub fn evict_dataset(&self, _dataset_id: u64) {}

    #[inline(always)]
    pub fn evict_cog_dataset(&self, _owner_id: u64) {}

    #[inline(always)]
    pub fn stats(&self) -> StubCacheStats {
        StubCacheStats::default()
    }
}

/// Zero-cost CPU-only stub for `PreparedGpuBboxJob`.
pub(crate) struct PreparedGpuBboxJob;

/// Zero-cost CPU-only stub for `CompletedGpuBboxJob`.
pub(crate) struct CompletedGpuBboxJob;

impl CompletedGpuBboxJob {
    #[inline(always)]
    pub(crate) fn is_pre_encoded_npy(&self) -> bool {
        false
    }
}

/// CPU-only stub for `GpuBackend`: [`Self::try_init`] always returns `None`.
#[derive(Debug, Default)]
pub struct GpuBackend {
    pub slab_cache: StubSlabCache,
    pub multi_slab_cache: StubSlabCache,
}

/// Longest a caller that needs a GPU answer now waits for initialization (unused without GPU).
pub const DEFAULT_GPU_INIT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);

/// CPU-only stub for the GPU backend slot: always empty, so GPU branches compile away.
#[derive(Clone, Debug, Default)]
pub struct GpuSlot;

impl GpuSlot {
    #[inline(always)]
    pub fn none() -> Self {
        Self
    }

    #[inline(always)]
    pub fn ready(_backend: Arc<GpuBackend>) -> Self {
        Self
    }

    #[inline(always)]
    pub fn get(&self) -> Option<&Arc<GpuBackend>> {
        None
    }

    #[inline(always)]
    pub fn as_deref(&self) -> Option<&GpuBackend> {
        None
    }

    #[inline(always)]
    pub fn cloned(&self) -> Option<Arc<GpuBackend>> {
        None
    }

    #[inline(always)]
    pub fn is_some(&self) -> bool {
        false
    }

    #[inline(always)]
    pub fn is_none(&self) -> bool {
        true
    }

    #[inline(always)]
    pub fn is_pending(&self) -> bool {
        false
    }

    #[inline(always)]
    pub fn wait(&self, _timeout: std::time::Duration) -> Option<&Arc<GpuBackend>> {
        None
    }

    #[inline(always)]
    pub fn wait_unless_stalled(&self, _stall: std::time::Duration) -> Option<&Arc<GpuBackend>> {
        None
    }

    #[inline(always)]
    pub fn get_mut(&mut self) -> Option<&mut Arc<GpuBackend>> {
        None
    }

    #[inline(always)]
    pub fn take(&mut self) -> Option<Arc<GpuBackend>> {
        None
    }
}

impl From<Option<Arc<GpuBackend>>> for GpuSlot {
    #[inline(always)]
    fn from(_backend: Option<Arc<GpuBackend>>) -> Self {
        Self
    }
}

impl GpuBackend {
    #[inline(always)]
    pub fn try_init(_slab_cache_bytes: usize) -> Option<Arc<Self>> {
        None
    }

    #[inline(always)]
    pub fn init_in_background(_slab_cache_bytes: usize) -> GpuSlot {
        GpuSlot
    }

    #[inline(always)]
    pub fn set_policy_always(&mut self) {}

    #[inline(always)]
    pub fn in_flight(&self) -> usize {
        0
    }

    #[inline(always)]
    pub(crate) fn supports_band_count(_n: usize) -> bool {
        false
    }

    #[inline(always)]
    pub fn resolve_styled_rgb_lut(
        _colormap: ColormapName,
        _custom_lut: Option<&CustomColormapLookup>,
        _color_formula: Option<&ColorFormula>,
    ) -> Option<[[u8; 3]; 256]> {
        None
    }

    #[inline(always)]
    pub(crate) fn cog_slab_key(
        _cog_id: u64,
        _ifd_idx: usize,
        _decode_mask: DecodeMask,
        _band0: u16,
        _src: &BandSource<'_>,
    ) -> Option<SlabCacheKey> {
        None
    }

    #[cfg(feature = "zarr")]
    #[inline(always)]
    pub(crate) fn zarr_slab_key(
        _zarr: &ZarrGpuSourceKey<'_>,
        _band0: u16,
        _src: &BandSource<'_>,
    ) -> Option<SlabCacheKey> {
        None
    }

    #[inline(always)]
    pub(crate) fn multiband_key(
        _cog_id: u64,
        _ifd_idx: usize,
        _decode_mask: DecodeMask,
        _bands_1based: &[u16],
        _srcs: &[BandSource<'_>],
    ) -> Option<MultiBandCacheKey> {
        None
    }

    #[cfg(feature = "zarr")]
    #[inline(always)]
    pub(crate) fn zarr_multiband_key(
        _zarr: &ZarrGpuSourceKey<'_>,
        _bands_1based: &[u16],
        _srcs: &[BandSource<'_>],
    ) -> Option<MultiBandCacheKey> {
        None
    }

    #[inline(always)]
    pub fn encode_rgba_output(
        &self,
        dst_w: usize,
        dst_h: usize,
        rgba: &[u8],
        format: OutputFormat,
        return_mask: bool,
    ) -> Bytes {
        crate::encode::encode_rgba_output(dst_w, dst_h, rgba, format, return_mask)
    }

    #[inline(always)]
    #[allow(dead_code)]
    pub(crate) fn try_render_bbox(
        &self,
        _coords: BboxCoordSource<'_>,
        _bands: &GpuBboxBands<'_>,
        _out: &GpuBboxOutput<'_>,
    ) -> Option<GpuBboxResult> {
        None
    }

    #[inline(always)]
    pub fn try_composite_mosaic(
        &self,
        _req: &MosaicCompositeRequest<'_>,
    ) -> Option<MosaicCompositeResult> {
        None
    }

    #[inline(always)]
    pub fn try_render_single_band_batch(
        &self,
        _source_id: CogBandSourceId,
        _tile_size: usize,
        _tile_uvs: &[(&[f32], &[f32], cogzilla_proj::PlanOrigin)],
        _src: &BandSource<'_>,
        _style: &SingleBandStyle,
    ) -> Option<Vec<Bytes>> {
        None
    }

    #[inline(always)]
    pub fn try_reduce_f32_stats(
        &self,
        _pixels: &[f32],
        _nodata: Option<f64>,
        _num_bins: usize,
        _hist_range: Option<(f64, f64)>,
        _percentiles: &[f64],
    ) -> Option<ReducedBandStats> {
        None
    }

    #[inline(always)]
    pub fn try_reduce_weighted_zonal_stats(
        &self,
        _bands: &[&[f32]],
        _cfg: &WeightedZonalConfig<'_>,
    ) -> Option<Vec<ReducedWeightedBandStats>> {
        None
    }

    #[inline(always)]
    #[cfg(any(test, feature = "zonal"))]
    pub(crate) fn try_reduce_weighted_zonal_expr_stats(
        &self,
        _band_ids: &[u16],
        _raw_bands: &[&[f32]],
        _progs: &[&ExprProgram],
        _cfg: &WeightedZonalConfig<'_>,
    ) -> Option<Vec<ReducedWeightedBandStats>> {
        None
    }

    #[inline(always)]
    #[cfg_attr(not(feature = "zarr"), allow(dead_code))]
    pub(crate) async fn try_render_single_band_with_key<const N: usize>(
        &self,
        _cache_key: Option<SlabCacheKey>,
        _plan: &CoordPlan<N>,
        _src: &BandSource<'_>,
        _style: &SingleBandStyle,
    ) -> Option<Bytes> {
        None
    }

    #[inline(always)]
    #[cfg_attr(not(feature = "zarr"), allow(dead_code))]
    pub(crate) async fn try_render_single_band_f32_with_key<const N: usize>(
        &self,
        _cache_key: Option<SlabCacheKey>,
        _plan: &CoordPlan<N>,
        _src: &BandSource<'_>,
        _resample: ResampleMode,
    ) -> Option<Bytes> {
        None
    }

    #[inline(always)]
    pub async fn try_render_single_band<const N: usize>(
        &self,
        _source_id: CogBandSourceId,
        _plan: &CoordPlan<N>,
        _src: &BandSource<'_>,
        _style: &SingleBandStyle,
    ) -> Option<Bytes> {
        None
    }

    #[inline(always)]
    pub async fn try_render_dem<const N: usize>(
        &self,
        _source_id: Option<CogBandSourceId>,
        _plan: &CoordPlan<N>,
        _src: &BandSource<'_>,
        _dem: DemTileParams,
        _style: &SingleBandStyle,
    ) -> Option<Bytes> {
        None
    }

    #[inline(always)]
    pub(crate) async fn try_render_dem_from_expr<const N: usize>(
        &self,
        _cache_key: Option<MultiBandCacheKey>,
        _plan: &CoordPlan<N>,
        _srcs: &[BandSource<'_>],
        _prog: &ExprProgram,
        _dem: DemTileParams,
        _style: &SingleBandStyle,
    ) -> Option<Bytes> {
        None
    }

    #[inline(always)]
    pub async fn try_render_terrain<const N: usize>(
        &self,
        _source_id: Option<CogBandSourceId>,
        _plan: &CoordPlan<N>,
        _src: &BandSource<'_>,
        _terrain: TerrainOutputParams,
    ) -> Option<Bytes> {
        None
    }

    #[inline(always)]
    pub(crate) async fn try_render_terrain_from_expr<const N: usize>(
        &self,
        _cache_key: Option<MultiBandCacheKey>,
        _plan: &CoordPlan<N>,
        _srcs: &[BandSource<'_>],
        _prog: &ExprProgram,
        _terrain: TerrainOutputParams,
    ) -> Option<Bytes> {
        None
    }

    #[inline(always)]
    pub fn try_eval_lupton_rgb_planes(&self, _req: &LuptonPlanesRequest<'_>) -> Option<Bytes> {
        None
    }

    #[inline(always)]
    pub async fn try_render_spectral<const N: usize>(
        &self,
        _source_id: CogMultiBandSourceId<'_>,
        _plan: &CoordPlan<N>,
        _srcs: &[BandSource<'_>],
        _expr: SpectralExpr,
        _style: &SingleBandStyle,
    ) -> Option<Bytes> {
        None
    }

    #[inline(always)]
    pub async fn try_render_expr<const N: usize>(
        &self,
        _cog_id: u64,
        _ifd_idx: usize,
        _plan: &CoordPlan<N>,
        _srcs: &[BandSource<'_>],
        _prog: &ExprProgram,
        _style: &SingleBandStyle,
    ) -> Option<Bytes> {
        None
    }

    #[inline(always)]
    pub async fn try_render_rgb<const N: usize>(
        &self,
        _cog_id: u64,
        _ifd_idx: usize,
        _bands_1based: [u16; 3],
        _plan: &CoordPlan<N>,
        _srcs: &[BandSource<'_>; 3],
        _style: &RgbStyle,
    ) -> Option<Bytes> {
        None
    }

    #[inline(always)]
    pub async fn try_render_lupton_rgb<const N: usize>(
        &self,
        _source_id: CogMultiBandSourceId<'_>,
        _plan: &CoordPlan<N>,
        _srcs: &[BandSource<'_>; 3],
        _params: &LuptonParams,
        _resample: ResampleMode,
        _format: OutputFormat,
    ) -> Option<Bytes> {
        None
    }

    #[inline(always)]
    pub async fn try_render_sar_rgb<const N: usize>(
        &self,
        _cog_id: u64,
        _ifd_idx: usize,
        _bands_1based: [u16; 2],
        _plan: &CoordPlan<N>,
        _srcs: &[BandSource<'_>; 2],
        _style: &RgbStyle,
    ) -> Option<Bytes> {
        None
    }

    #[inline(always)]
    pub async fn try_render_speckle<const N: usize>(
        &self,
        _source_id: CogMultiBandSourceId<'_>,
        _plan: &CoordPlan<N>,
        _srcs: &[BandSource<'_>],
        _spec: &SpeckleTileSpec<'_>,
    ) -> Option<Bytes> {
        None
    }

    #[inline(always)]
    pub(crate) async fn try_eval_lupton_rgb_planes_async(
        &self,
        _req: &crate::gpu_types::LuptonPlanesRequest<'_>,
        _work_class: crate::gpu_types::GpuWorkClass,
        _working_mem: &Arc<cogzilla_rt::WorkingMemoryBudget>,
    ) -> Option<Bytes> {
        None
    }

    #[inline(always)]
    pub(crate) fn prepare_bbox_job(
        &self,
        _coords: BboxCoordSource<'_>,
        _bands: &GpuBboxBands<'_>,
        _out: &GpuBboxOutput<'_>,
    ) -> Option<PreparedGpuBboxJob> {
        None
    }

    #[inline(always)]
    pub(crate) async fn await_prepared_bbox_job(
        &self,
        _prepared: PreparedGpuBboxJob,
        _direct_npy_mask: Option<bool>,
        _work_class: crate::gpu_types::GpuWorkClass,
        _admission_guard: Option<Arc<dyn std::any::Any + Send + Sync>>,
    ) -> Option<CompletedGpuBboxJob> {
        None
    }

    #[inline(always)]
    pub(crate) fn finish_prepared_bbox_job(
        &self,
        _completed: CompletedGpuBboxJob,
        _working_mem: &Arc<cogzilla_rt::WorkingMemoryBudget>,
    ) -> Bytes {
        Bytes::new()
    }

    #[cfg(feature = "zarr")]
    #[inline(always)]
    pub fn temporal_cube_gpu(&self) -> Option<&dyn cogzilla_zarr::TemporalCubeGpu> {
        None
    }
}
