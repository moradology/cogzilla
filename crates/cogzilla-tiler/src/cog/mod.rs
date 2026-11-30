//! Core COG tiler context, tile request types, and tile rendering pipeline.

mod context;
mod passthrough;
mod render;
#[cfg(test)]
mod tests;

use std::sync::Arc;
use std::sync::atomic::AtomicU64;

use bytes::Bytes;
use cogzilla_io::{OpenedCog, RawBlockCache, SingleflightBlockCache};
use cogzilla_kernel::{
    ColormapName, ComplexMode, DemAlgorithm, ExprProgram, LuptonParams, OutputFormat,
    PansharpenParams, ResampleMode, SpeckleAlgorithm, SpectralExpr,
};
use cogzilla_proj::{CoordPlan, CrsModel, TileCoord};

use crate::block_store::CogBlockStore;
use cogzilla_io::SyncMap;

#[derive(Debug, Clone)]
pub enum BandRequest {
    Single {
        band_1based: u16,
        rescale: (f32, f32),
        colormap: ColormapName,
    },
    Rgb {
        bands_1based: [u16; 3],
        rescale_min: [f32; 3],
        rescale_max: [f32; 3],
    },
    Spectral {
        expr: SpectralExpr,
        bands_1based: [u16; 4],
        rescale: (f32, f32),
        colormap: ColormapName,
    },
    SarRgb {
        bands_1based: [u16; 2],
        rescale_min: [f32; 3],
        rescale_max: [f32; 3],
    },
    LuptonRgb {
        bands_1based: [u16; 3],
        params: LuptonParams,
    },
    CustomExpr {
        prog: ExprProgram,
        rescale: (f32, f32),
        colormap: ColormapName,
    },
    CustomExprRgb {
        progs: [ExprProgram; 3],
        rescale_min: [f32; 3],
        rescale_max: [f32; 3],
    },
    Terrain {
        band_1based: u16,
        algorithm: DemAlgorithm,
        /// Band math in place of `band_1based`, as for [`BandRequest::Dem`].
        math: Option<ExprProgram>,
    },
    Dem {
        band_1based: u16,
        algorithm: DemAlgorithm,
        rescale: (f32, f32),
        colormap: ColormapName,
        /// Band math the algorithm reads in place of `band_1based`: an expression's first
        /// output, as rio-tiler gives a terrain algorithm the expression's results.
        math: Option<ExprProgram>,
    },
    /// Arbitrary N-band semicolon-separated custom expressions (e.g. 2-band or 4..=15-band)
    /// for scientific `.tif`/`.npy`/`.npz`/`.f32` output.
    CustomExprMulti {
        progs: Vec<ExprProgram>,
    },
    /// Multi-resolution pansharpening over `[R, G, B, PAN]` (`4` bands) or `[R, G, B, NIR, PAN]` (`5` bands).
    Pansharpen {
        bands_1based: [u16; 5],
        band_count: u8,
        params: PansharpenParams,
        ms_resample: ResampleMode,
        rescale_min: [f32; 3],
        rescale_max: [f32; 3],
    },
    /// Arbitrary N-band selection (e.g. 2-band or 4..=15-band) for scientific `.tif`/`.npy`/`.f32` output.
    MultiBand {
        bands_1based: Vec<u16>,
    },
    /// Spatial window SAR speckle filter (`lee`, `refined_lee`, `gamma_map`) optionally composed with `SpectralExpr`.
    Speckle {
        bands_1based: Vec<u16>,
        algorithm: SpeckleAlgorithm,
        post: Option<SpectralExpr>,
        rescale_min: [f32; 3],
        rescale_max: [f32; 3],
        colormap: ColormapName,
    },
    /// Native complex SAR (`CInt16`/`CInt32`/`CFloat32`/`CFloat64`) projection with Cartesian `(re, im)` interpolation.
    Complex {
        band_1based: u16,
        mode: ComplexMode,
        rescale: (f32, f32),
        colormap: ColormapName,
    },
    /// Two-band interferometric complex SAR coherence `|∑ z1·conj(z2)| / √(∑|z1|²·∑|z2|²)`.
    ComplexCoherence {
        bands_1based: [u16; 2],
        window: u8,
        rescale: (f32, f32),
        colormap: ColormapName,
    },
}

impl BandRequest {
    /// Output band count of this request (`3` for RGB/Terrain/SarRgb, `N` for multi-band, `1` otherwise).
    pub fn output_bands(&self) -> usize {
        match self {
            Self::Rgb { .. }
            | Self::SarRgb { .. }
            | Self::LuptonRgb { .. }
            | Self::Pansharpen { .. }
            | Self::Terrain { .. }
            | Self::CustomExprRgb { .. } => 3,
            Self::Dem { algorithm, .. } => algorithm.output_channels(),
            Self::MultiBand { bands_1based } => bands_1based.len().max(1),
            Self::CustomExprMulti { progs } => progs.len().max(1),
            Self::Speckle {
                post, bands_1based, ..
            } => {
                if matches!(post, Some(SpectralExpr::SarRgb)) {
                    3
                } else if post.is_some() {
                    1
                } else {
                    bands_1based.len().max(1)
                }
            }
            _ => 1,
        }
    }

    /// Extra destination pixels around each side needed for spatial neighbourhood stencils
    /// (`Dem`, `Speckle`, `ComplexCoherence`, or `CustomExpr*` with focal/gradient operators).
    pub fn halo_out_px(&self) -> usize {
        match self {
            Self::Dem { algorithm, math, .. } | Self::Terrain { algorithm, math, .. } => {
                algorithm.halo_pixels() as usize + math.as_ref().map_or(0, ExprProgram::halo_pixels)
            }
            Self::Speckle { algorithm, .. } => algorithm.halo_pixels(),
            Self::ComplexCoherence { window, .. } => (*window as usize) / 2,
            Self::CustomExpr { prog, .. } => prog.halo_pixels(),
            Self::CustomExprRgb { progs, .. } => {
                progs.iter().map(ExprProgram::halo_pixels).max().unwrap_or(0)
            }
            Self::CustomExprMulti { progs } => {
                progs.iter().map(ExprProgram::halo_pixels).max().unwrap_or(0)
            }
            _ => 0,
        }
    }

    /// Extra destination pixels around each side after resolving world-space DEM parameters
    /// (such as `Tpi { radius_m: Some(_) }`) against `pixel_size_m`.
    pub fn halo_out_px_for_pixel_size(&self, pixel_size_m: f64) -> usize {
        match self {
            Self::Dem { algorithm, math, .. } | Self::Terrain { algorithm, math, .. } => {
                algorithm.halo_pixels_for_pixel_size(pixel_size_m) as usize
                    + math.as_ref().map_or(0, ExprProgram::halo_pixels)
            }
            _ => self.halo_out_px(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct TileRequest {
    pub tile: TileCoord,
    pub tile_size: u32,
    pub bands: BandRequest,
    pub resample: ResampleMode,
    pub format: OutputFormat,
    pub unscale: bool,
}

/// Zero-copy internal XYZ tile dispatch parameters operating directly on [`crate::plan::RenderStyle`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct TileDispatch<'a> {
    pub tile: TileCoord,
    pub tile_size: u32,
    pub style: &'a crate::plan::RenderStyle,
    pub resample: ResampleMode,
    pub format: OutputFormat,
    pub unscale: bool,
}

/// Returns `true` when `?unscale=true` must be applied per-sample in `BandSource` (rather than
/// being zero-cost folded into `Single`/`Rgb` rescale bounds): raw float output (`.npy`), DEM
/// algorithms, terrain encodings, spectral indices, SAR dB, and custom band-math expressions.
#[inline]
pub fn needs_source_unscale(bands: &BandRequest, format: OutputFormat) -> bool {
    matches!(
        format,
        OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64
    ) || !matches!(bands, BandRequest::Single { .. } | BandRequest::Rgb { .. })
}

/// Whether `bands` draws one value per pixel under the grayscale map: a grey picture.
pub fn draws_one_grey_band(bands: &BandRequest) -> bool {
    match bands {
        BandRequest::Single { colormap: ColormapName::Grayscale, .. }
        | BandRequest::Complex { colormap: ColormapName::Grayscale, .. }
        | BandRequest::ComplexCoherence { colormap: ColormapName::Grayscale, .. }
        | BandRequest::Spectral { colormap: ColormapName::Grayscale, .. }
        | BandRequest::CustomExpr { colormap: ColormapName::Grayscale, .. }
        | BandRequest::Dem { colormap: ColormapName::Grayscale, .. } => true,
        BandRequest::Speckle {
            post,
            bands_1based,
            colormap: ColormapName::Grayscale,
            ..
        } => !matches!(post, Some(SpectralExpr::SarRgb)) && (post.is_some() || bands_1based.len() == 1),
        _ => false,
    }
}

/// Wrap raw band-major little-endian `f32` tile bytes into the requested float output format
/// (`RawF32`, `Npy`, `RawF64`, or `NpyF64`) so float64 requests on multi-COG/mosaic paths never
/// fall through to RGBA8.
pub fn format_float_tile(raw_f32: Bytes, bands: usize, tile_size: u32, fmt: OutputFormat) -> Bytes {
    match fmt {
        OutputFormat::Npy => cogzilla_kernel::wrap_raw_f32_as_npy_with_mask(
            raw_f32,
            bands,
            tile_size,
            tile_size,
            true,
        ),
        OutputFormat::RawF64 => {
            let mut out = bytes::BytesMut::with_capacity(raw_f32.len() * 2);
            for chunk in raw_f32.chunks_exact(4) {
                let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as f64;
                out.extend_from_slice(&v.to_le_bytes());
            }
            out.freeze()
        }
        OutputFormat::NpyF64 => {
            let vals: Vec<f64> = raw_f32
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64)
                .collect();
            cogzilla_kernel::encode_npy_typed_f64(
                &vals,
                bands,
                tile_size as usize,
                tile_size as usize,
                cogzilla_raster::SampleType::Float64,
                None,
                true,
            )
        }
        _ => raw_f32,
    }
}

#[derive(Debug, Default)]
pub struct EngineStats {
    pub tiles_served: AtomicU64,
    pub empty_short_circuits: AtomicU64,
    pub passthrough_hits: AtomicU64,
    pub http_304_not_modified: AtomicU64,
    pub gpu_dispatches: AtomicU64,
}

/// Shared catalog & STAC metadata caches held on [`TilerContext<S>`] (#856).
pub struct CatalogCaches {
    pub stac_cache: SyncMap<String, Arc<crate::stac::StacItem>>,
    pub mosaicjson_cache: SyncMap<String, Arc<cogzilla_catalog::MosaicJsonCatalog>>,
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    pub geoparquet_cache: SyncMap<String, Arc<cogzilla_catalog::GeoparquetCatalog>>,
}

impl std::fmt::Debug for CatalogCaches {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut s = f.debug_struct("CatalogCaches");
        s.field("stac_len", &self.stac_cache.len())
            .field("mosaicjson_len", &self.mosaicjson_cache.len());
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        s.field("geoparquet_len", &self.geoparquet_cache.len());
        s.finish_non_exhaustive()
    }
}

impl Default for CatalogCaches {
    fn default() -> Self {
        Self::new()
    }
}

impl CatalogCaches {
    pub fn new() -> Self {
        Self {
            stac_cache: SyncMap::new(),
            mosaicjson_cache: SyncMap::new(),
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            geoparquet_cache: SyncMap::new(),
        }
    }
}

/// Shared execution context for `cogzilla-tiler` readers (`CogReader<S>`, `MultiCogReader<S>`,
/// `ZarrReader<S>`, `StacReader<S>`, and `MosaicReader<S, C>`).
pub struct TilerContext<S: CogBlockStore> {
    pub store: S,
    pub block_cache: Arc<SingleflightBlockCache>,
    pub raw_block_cache: Arc<RawBlockCache>,
    cog_cache: SyncMap<String, Arc<OpenedCog>>,
    crs_cache: SyncMap<u64, Arc<CrsModel>>,
    next_cog_id: AtomicU64,
    pub auto_rescale_cache: Arc<crate::auto_rescale::AutoRescaleCache>,
    pub zarr_caches: Arc<crate::zarr::ZarrCaches>,
    pub pmtiles: Arc<crate::pmtiles::PmTilesState>,
    pub stats: Arc<EngineStats>,
    pub gpu: Option<Arc<crate::gpu::GpuBackend>>,
    pub catalog_caches: Arc<CatalogCaches>,
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    cpu_render_sem: Arc<tokio::sync::Semaphore>,
}

impl<S: CogBlockStore> std::fmt::Debug for TilerContext<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TilerContext")
            .field("opened_cogs", &self.cog_cache.len())
            .field("cached_crs", &self.crs_cache.len())
            .field("has_gpu", &self.gpu.is_some())
            .field("stats", &self.stats)
            .finish_non_exhaustive()
    }
}

/// Run a synchronous CPU-heavy closure via `tokio::task::block_in_place` when `should_offload` is
/// true and we are on a multi-threaded Tokio worker thread. Falls back to inline execution inside
/// a `tokio::task::LocalSet`, non-worker threads, `wasm32`, or `!native-io`.
#[inline]
pub fn block_in_place_if_multithread<R>(should_offload: bool, f: impl FnOnce() -> R) -> R {
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    {
        if should_offload
            && tokio::runtime::Handle::try_current()
                .is_ok_and(|h| h.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread)
        {
            let mut f = Some(f);
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                tokio::task::block_in_place(|| f.take().map(|func| func()))
            }));
            match res {
                Ok(Some(val)) => return val,
                Ok(None) => unreachable!("closure taken once inside block_in_place"),
                Err(payload) => {
                    if let Some(func) = f.take() {
                        // `tokio::task::block_in_place` panicked before invoking `f`
                        // (for example inside a `LocalSet` or `Handle::enter` on a non-worker
                        // thread). Fall back to running `f` inline.
                        return func();
                    }
                    std::panic::resume_unwind(payload);
                }
            }
        }
    }
    #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
    let _ = should_offload;
    f()
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub fn default_cpu_render_permits() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
}

/// Run a synchronous CPU tile render gated by `sem` on native multi-threaded Tokio runtimes.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[inline]
pub async fn run_cpu_render_with_semaphore<R>(
    sem: &tokio::sync::Semaphore,
    n: usize,
    resample: ResampleMode,
    f: impl FnOnce() -> R,
) -> R {
    let heavy = n > 256 || !matches!(resample, ResampleMode::Nearest | ResampleMode::Bilinear);
    if !heavy {
        return f();
    }
    let _permit = sem.acquire().await.ok();
    block_in_place_if_multithread(true, f)
}

impl<S: CogBlockStore> TilerContext<S> {
    /// Configure the maximum number of concurrent heavy CPU tile renders for this context.
    /// Clamped to at least 1 permit.
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    pub fn with_cpu_render_permits(mut self, permits: usize) -> Self {
        self.cpu_render_sem = Arc::new(tokio::sync::Semaphore::new(permits.max(1)));
        self
    }

    /// Access this context's CPU tile render concurrency semaphore.
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    pub fn cpu_render_semaphore(&self) -> &Arc<tokio::sync::Semaphore> {
        &self.cpu_render_sem
    }

    /// Run a synchronous CPU tile render, gating concurrent renders to this context's
    /// `cpu_render_semaphore` on native multi-threaded Tokio runtimes and running inline on
    /// `wasm32` / `!native-io`.
    #[inline]
    pub async fn run_cpu_render<R>(
        &self,
        n: usize,
        resample: ResampleMode,
        f: impl FnOnce() -> R,
    ) -> R {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            run_cpu_render_with_semaphore(&self.cpu_render_sem, n, resample, f).await
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            let _ = (n, resample);
            f()
        }
    }
}

/// Resampling kernel support margin `(lo, hi)` in source pixels relative to
/// `[floor(min), floor(max)]`.
pub fn resample_fetch_margin(resample: ResampleMode, halo_out_px: usize) -> (i32, i32) {
    let (lo, hi) = match resample {
        ResampleMode::Nearest => (0, 0),
        ResampleMode::Bilinear => (0, 1),
        ResampleMode::Cubic | ResampleMode::CubicSpline | ResampleMode::Gauss => (1, 2),
        ResampleMode::Lanczos => (2, 3),
        // Footprint modes (Average/Mode/Rms/Min/Max/Med/Q1/Q3/Sum) use exact footprint bounds in
        // `render_bbox_impl` and `tile_fetch_range_for_plan`.
        _ => (1, 2),
    };
    if halo_out_px > 0 {
        let extra = (halo_out_px as i32) + 1;
        (lo + extra, hi + extra)
    } else {
        (lo, hi)
    }
}

/// Compute the inclusive source tile range `(tx0, tx1, ty0, ty1)` required to sample `plan`
/// under `resample` (using `coord_plan_scale` for footprint modes, widened kernels, and
/// multi-pixel `halo_out_px` extrapolation across internal COG block boundaries).
pub fn tile_fetch_range_for_plan<const N: usize>(
    plan: &CoordPlan<N>,
    resample: ResampleMode,
    halo_out_px: usize,
    ifd: &cogzilla_tiff::IfdMeta,
) -> (u32, u32, u32, u32) {
    let is_footprint = matches!(
        resample,
        ResampleMode::Average
            | ResampleMode::Mode
            | ResampleMode::Rms
            | ResampleMode::Min
            | ResampleMode::Max
            | ResampleMode::Med
            | ResampleMode::Q1
            | ResampleMode::Q3
            | ResampleMode::Sum
    );
    let (sx, sy) = if is_footprint || resample != ResampleMode::Nearest || halo_out_px > 0 {
        cogzilla_kernel::coord_plan_scale(plan)
    } else {
        (1.0, 1.0)
    };
    let widened = if is_footprint || resample == ResampleMode::Nearest {
        None
    } else {
        cogzilla_kernel::kernel_widens(resample, sx, sy).then_some((sx, sy))
    };
    let (pad_lo_x, pad_hi_x, pad_lo_y, pad_hi_y) = if is_footprint {
        let hx = (0.5 * sx).ceil().max(1.0) as i32;
        let hy = (0.5 * sy).ceil().max(1.0) as i32;
        if halo_out_px > 0 {
            let ex = ((halo_out_px as f32) * sx.max(1.0)).ceil() as i32 + 1;
            let ey = ((halo_out_px as f32) * sy.max(1.0)).ceil() as i32 + 1;
            (hx + ex, hx + ex + 1, hy + ey, hy + ey + 1)
        } else {
            (hx, hx + 1, hy, hy + 1)
        }
    } else if let Some((sx, sy)) = widened {
        // GDAL-style widened kernel: the support grows to `radius * scale` source pixels.
        let hx = cogzilla_kernel::widened_kernel_radius(resample, sx).ceil().max(1.0) as i32;
        let hy = cogzilla_kernel::widened_kernel_radius(resample, sy).ceil().max(1.0) as i32;
        if halo_out_px > 0 {
            let ex = ((halo_out_px as f32) * sx.max(1.0)).ceil() as i32 + 1;
            let ey = ((halo_out_px as f32) * sy.max(1.0)).ceil() as i32 + 1;
            (hx + ex, hx + ex + 1, hy + ey, hy + ey + 1)
        } else {
            (hx, hx + 1, hy, hy + 1)
        }
    } else if halo_out_px > 1 {
        let (lo, hi) = resample_fetch_margin(resample, 0);
        let (sx, sy) = cogzilla_kernel::coord_plan_scale(plan);
        let ex = ((halo_out_px as f32) * sx.max(1.0)).ceil() as i32 + 1;
        let ey = ((halo_out_px as f32) * sy.max(1.0)).ceil() as i32 + 1;
        (lo + ex, hi + ex, lo + ey, hi + ey)
    } else {
        let (lo, hi) = resample_fetch_margin(resample, halo_out_px);
        (lo, hi, lo, hi)
    };
    if pad_lo_x > 0 || pad_hi_x > 1 || pad_lo_y > 0 || pad_hi_y > 1 {
        // CoordPlan::src_pixel_bounds() is the exact bilinear footprint [floor(min), floor(max)+1].
        let extra_lo_x = pad_lo_x;
        let extra_hi_x = (pad_hi_x - 1).max(0);
        let extra_lo_y = pad_lo_y;
        let extra_hi_y = (pad_hi_y - 1).max(0);
        let (c0, c1, r0, r1) = plan.src_pixel_bounds();
        let d_tx0 = (c0.saturating_sub(extra_lo_x).max(0) as u32) / ifd.tile_width;
        let d_tx1 = ((c1.saturating_add(extra_hi_x).max(0) as u32) / ifd.tile_width)
            .min(ifd.tiles_across.saturating_sub(1));
        let d_ty0 = (r0.saturating_sub(extra_lo_y).max(0) as u32) / ifd.tile_height;
        let d_ty1 = ((r1.saturating_add(extra_hi_y).max(0) as u32) / ifd.tile_height)
            .min(ifd.tiles_down.saturating_sub(1));
        (d_tx0, d_tx1, d_ty0, d_ty1)
    } else {
        plan.src_tile_range(ifd.tile_width, ifd.tile_height, ifd.tiles_across, ifd.tiles_down)
    }
}

#[cfg(all(test, feature = "native-io", not(target_arch = "wasm32")))]
mod runtime_tests {
    use std::sync::atomic::Ordering;

    use super::*;
    use cogzilla_io::MemoryByteStore;

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn run_heavy_cpu_inside_local_set_does_not_panic() {
        let ctx = TilerContext::new(MemoryByteStore::new(), 1024 * 1024);
        let local = tokio::task::LocalSet::new();
        let out = local
            .run_until(async {
                let direct = ctx.run_heavy_cpu(|| 42u32).await;
                let spawned = tokio::task::spawn_local(async move {
                    ctx.run_heavy_cpu(|| 100u32).await
                })
                .await
                .expect("spawn_local task must not panic");
                direct + spawned
            })
            .await;
        assert_eq!(out, 142);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn block_in_place_propagates_closure_panic() {
        let res = std::panic::catch_unwind(|| {
            block_in_place_if_multithread(true, || -> u32 {
                panic!("inner closure panic");
            })
        });
        assert!(res.is_err(), "panic inside closure must still propagate");
    }

    #[tokio::test]
    async fn distinct_tiler_contexts_isolate_cpu_semaphore_and_pmtiles_state() {
        let ctx_a = TilerContext::new(MemoryByteStore::new(), 1024 * 1024)
            .with_cpu_render_permits(1);
        let ctx_b = TilerContext::new(MemoryByteStore::new(), 1024 * 1024)
            .with_cpu_render_permits(3);

        assert_eq!(ctx_a.cpu_render_semaphore().available_permits(), 1);
        assert_eq!(ctx_b.cpu_render_semaphore().available_permits(), 3);
        assert!(!Arc::ptr_eq(
            ctx_a.cpu_render_semaphore(),
            ctx_b.cpu_render_semaphore()
        ));

        // Exhausting ctx_a's permit must not block ctx_b's heavy render.
        let _held = ctx_a
            .cpu_render_semaphore()
            .acquire()
            .await
            .expect("acquire ctx_a permit");
        assert_eq!(ctx_a.cpu_render_semaphore().available_permits(), 0);
        let val = ctx_b.run_cpu_render(512, ResampleMode::Cubic, || 77u32).await;
        assert_eq!(val, 77);
        assert_eq!(ctx_b.cpu_render_semaphore().available_permits(), 3);

        // PMTiles state is also independent per TilerContext.
        assert!(!Arc::ptr_eq(&ctx_a.pmtiles, &ctx_b.pmtiles));
        ctx_a
            .pmtiles
            .metrics
            .tiles_fetched
            .fetch_add(5, Ordering::Relaxed);
        assert_eq!(
            ctx_a.pmtiles.metrics.tiles_fetched.load(Ordering::Relaxed),
            5
        );
        assert_eq!(
            ctx_b.pmtiles.metrics.tiles_fetched.load(Ordering::Relaxed),
            0
        );
    }
}
