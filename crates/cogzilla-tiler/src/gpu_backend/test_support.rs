use super::*;
use cogzilla_codec::{AlignedF32Slab, BandData, BlockStats, DecodedBand};

/// Drive `fut` to completion on its own thread, so sync and `#[tokio::test]` callers can share
/// the blocking render helpers below.
fn block_on<F: Future<Output: Send> + Send>(fut: F) -> F::Output {
    let run = || {
        let runtime = tokio::runtime::Builder::new_current_thread().build();
        runtime.unwrap().block_on(fut)
    };
    std::thread::scope(|s| s.spawn(run).join().unwrap())
}

pub(super) fn separable<'a>(u: &'a [f32], v: &'a [f32]) -> BboxCoordSource<'a> {
    BboxCoordSource::Separable { u, v }
}

pub(super) fn single_band<'a>(
    cache_key: Option<SlabCacheKey>,
    src: &'a BandSource<'a>,
) -> GpuBboxBands<'a> {
    GpuBboxBands::Single { cache_key, src }
}

pub(super) fn f32_out(resample: ResampleMode) -> GpuBboxOutput<'static> {
    GpuBboxOutput::F32 { resample }
}

/// Colormapped output with an alpha mask.
pub(super) fn styled_lut<'a>(
    style: &'a SingleBandStyle,
    rgb_lut: &'a [[u8; 3]; 256],
) -> GpuBboxOutput<'a> {
    GpuBboxOutput::StyledLut {
        style,
        rgb_lut,
        return_mask: true,
    }
}

/// CPU reference sample with the same kernel scale on both axes.
pub(super) fn cpu_sample(
    src: &BandSource<'_>,
    u: f32,
    v: f32,
    scale: f32,
    mode: ResampleMode,
) -> f32 {
    cogzilla_kernel::sample_general_scaled(src, u, v, scale, scale, mode)
}

/// [`cpu_sample`] of every band at one source coordinate.
pub(super) fn cpu_bands<const B: usize>(
    srcs: &[BandSource<'_>; B],
    u: f32,
    v: f32,
    scale: f32,
    mode: ResampleMode,
) -> [f32; B] {
    srcs.each_ref()
        .map(|src| cpu_sample(src, u, v, scale, mode))
}

/// `n` evenly spaced source coordinates over `4.0..250.0`.
pub(super) fn ramp_coords(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| 4.0 + (i as f32 / n as f32) * 246.0)
        .collect()
}

/// Largest difference over the first three channels of two pixels.
pub(super) fn rgb_diff(a: &[u8], b: &[u8]) -> i32 {
    (0..3)
        .map(|c| (a[c] as i32 - b[c] as i32).abs())
        .max()
        .unwrap()
}

pub(super) fn f32_at(bytes: &[u8], offset: usize) -> f32 {
    f32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

/// Single-block, no-nodata U16 band filled from `f(x, y)`.
pub(super) fn u16_band(
    w: u32,
    h: u32,
    min: f32,
    max: f32,
    f: impl Fn(u32, u32) -> u16,
) -> DecodedBand {
    let data = (0..h)
        .flat_map(|y| (0..w).map(move |x| (x, y)))
        .map(|(x, y)| f(x, y));
    DecodedBand {
        width: w,
        height: h,
        data: BandData::U16 {
            data: data.collect(),
            nodata: None,
        },
        stats: BlockStats {
            all_nodata: false,
            no_nodata: true,
            min,
            max,
        },
    }
}

/// Single-block f32 band filled from `f(x, y)`, with the given stats.
pub(super) fn f32_band(
    w: u32,
    h: u32,
    no_nodata: bool,
    min: f32,
    max: f32,
    f: impl Fn(u32, u32) -> f32,
) -> DecodedBand {
    let mut slab = AlignedF32Slab::filled((w * h) as usize, 0.0);
    for (i, dst) in slab.as_mut_slice().iter_mut().enumerate() {
        *dst = f(i as u32 % w, i as u32 / w);
    }
    DecodedBand {
        width: w,
        height: h,
        data: BandData::F32(slab),
        stats: BlockStats {
            all_nodata: false,
            no_nodata,
            min,
            max,
        },
    }
}

/// Stats over the valid values; `None` marks a nodata pixel.
pub(super) fn valid_stats(values: impl Iterator<Item = Option<f32>>) -> BlockStats {
    let (mut min, mut max) = (f32::INFINITY, f32::NEG_INFINITY);
    let mut all_valid = true;
    for value in values {
        match value {
            Some(v) => (min, max) = (min.min(v), max.max(v)),
            None => all_valid = false,
        }
    }
    let any_valid = min <= max;
    BlockStats {
        all_nodata: !any_valid,
        no_nodata: all_valid,
        min: if any_valid { min } else { 0.0 },
        max: if any_valid { max } else { 0.0 },
    }
}

pub(super) fn make_f32_band(w: u32, h: u32, vals: &[f32]) -> DecodedBand {
    let mut slab = AlignedF32Slab::new_uninit((w * h) as usize);
    slab.as_mut_slice().copy_from_slice(vals);
    DecodedBand {
        width: w,
        height: h,
        data: BandData::F32(slab),
        stats: valid_stats(vals.iter().map(|&v| v.is_finite().then_some(v))),
    }
}

/// `(largest channel difference, PSNR in dB, pixels valid on only one side)`.
pub(super) fn rgba_diff(gpu_rgba: &[u8], cpu_rgba: &[u8]) -> (u8, f64, usize) {
    let mut max_diff = 0u8;
    let mut mse = 0.0f64;
    let mut mask_mismatches = 0usize;
    for i in (0..gpu_rgba.len()).step_by(4) {
        if (gpu_rgba[i + 3] > 0) != (cpu_rgba[i + 3] > 0) {
            mask_mismatches += 1;
        }
        for c in 0..4 {
            let d = gpu_rgba[i + c].abs_diff(cpu_rgba[i + c]);
            max_diff = max_diff.max(d);
            let df = f64::from(gpu_rgba[i + c]) - f64::from(cpu_rgba[i + c]);
            mse += df * df;
        }
    }
    mse /= gpu_rgba.len() as f64;
    let psnr = if mse == 0.0 {
        99.0
    } else {
        10.0 * (255.0f64 * 255.0 / mse).log10()
    };
    (max_diff, psnr, mask_mismatches)
}

pub(super) fn decode_f32_le(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(4).map(|c| f32_at(c, 0)).collect()
}

pub(super) fn dem_bands<'a>(
    cache_key: Option<SlabCacheKey>,
    src: &'a BandSource<'a>,
    dem: DemTileParams,
) -> GpuBboxBands<'a> {
    GpuBboxBands::Dem {
        cache_key,
        src,
        algorithm: dem.algorithm,
        dx_m: dem.pixel_size_x_m,
        dy_m: dem.pixel_size_y_m,
    }
}

pub(super) struct TestGpuBackend {
    pub(super) gpu: Arc<GpuBackend>,
    // Hold either a shared read guard (for normal parallel parity tests) or an exclusive
    // write guard (for tests that clear/assert on process-global `slab_cache` /
    // `multi_slab_cache` state) for the full lifetime of the test handle.
    _read: Option<tokio::sync::RwLockReadGuard<'static, ()>>,
    _write: Option<tokio::sync::RwLockWriteGuard<'static, ()>>,
}

impl std::ops::Deref for TestGpuBackend {
    type Target = GpuBackend;

    fn deref(&self) -> &Self::Target {
        &self.gpu
    }
}

impl GpuBackend {
    /// Blocking render through the production prepare, await and finish steps.
    pub(super) fn render_bbox(
        &self,
        coords: BboxCoordSource<'_>,
        bands: &GpuBboxBands<'_>,
        out: &GpuBboxOutput<'_>,
    ) -> Option<Bytes> {
        let prepared = self.prepare_bbox_job(coords, bands, out)?;
        let completed =
            block_on(self.await_prepared_bbox_job(prepared, None, GpuWorkClass::Auto, None))?;
        let working_mem = Arc::new(cogzilla_rt::WorkingMemoryBudget::new(0));
        Some(self.finish_prepared_bbox_job(completed, &working_mem))
    }

    /// Statistics over the raw `f32` render of `bands`.
    pub(super) fn render_bbox_stats(
        &self,
        coords: BboxCoordSource<'_>,
        bands: &GpuBboxBands<'_>,
        resample: ResampleMode,
        num_bins: usize,
        percentiles: &[f64],
    ) -> Option<cogzilla_gpu::GpuBandStats> {
        let raw = self.render_bbox(coords, bands, &f32_out(resample))?;
        let mut stats = self.stats.lock().unwrap();
        let reduced = stats.reduce_f32(&decode_f32_le(&raw), None, num_bins, None, percentiles);
        Some(reduced.unwrap())
    }

    pub(super) fn render_pansharpen(&self, req: &PansharpenDualRequest<'_>) -> Option<Bytes> {
        let working_mem = Arc::new(cogzilla_rt::WorkingMemoryBudget::new(0));
        block_on(self.try_render_pansharpen_dual_async(req, GpuWorkClass::Auto, &working_mem))
    }

    pub(super) fn try_init_test_fresh(slab_cache_bytes: usize) -> Option<Arc<Self>> {
        match Self::try_init(slab_cache_bytes) {
            Some(gpu) => Some(gpu),
            None => {
                if cogzilla_gpu::gpu_required_by_env() {
                    panic!(
                        "COGZILLA_REQUIRE_GPU is set, but GpuBackend::try_init returned None (no GPU adapter)"
                    );
                }
                None
            }
        }
    }

    fn shared_always_backend(slab_cache_bytes: usize) -> Option<Arc<Self>> {
        // Reuse the single process-wide `PolicyOverride::Always` GPU backend across all
        // non-destructive parity tests so software Vulkan drivers (Mesa Lavapipe) only
        // create ONE Vulkan device for the entire test binary and never skip GPU parity
        // due to slow-runner calibration heuristics.
        static SHARED_ALWAYS: std::sync::OnceLock<Option<Arc<GpuBackend>>> =
            std::sync::OnceLock::new();
        SHARED_ALWAYS
            .get_or_init(|| Self::try_init_always_fresh(slab_cache_bytes.max(64 * 1024 * 1024)))
            .clone()
    }

    fn shared_cache_lock() -> &'static tokio::sync::RwLock<()> {
        static GPU_SLAB_CACHE_TEST_LOCK: std::sync::OnceLock<tokio::sync::RwLock<()>> =
            std::sync::OnceLock::new();
        GPU_SLAB_CACHE_TEST_LOCK.get_or_init(|| tokio::sync::RwLock::new(()))
    }

    pub(super) fn try_init_test(slab_cache_bytes: usize) -> Option<TestGpuBackend> {
        Self::try_init_always(slab_cache_bytes)
    }

    pub(super) async fn try_init_test_async(slab_cache_bytes: usize) -> Option<TestGpuBackend> {
        Self::try_init_always_async(slab_cache_bytes).await
    }

    pub(super) fn try_init_always_fresh(slab_cache_bytes: usize) -> Option<Arc<Self>> {
        let mut backend = Arc::try_unwrap(Self::try_init_test_fresh(slab_cache_bytes)?).ok()?;
        backend.policy.override_mode = PolicyOverride::Always;
        Some(Arc::new(backend))
    }

    pub(super) fn try_init_always(slab_cache_bytes: usize) -> Option<TestGpuBackend> {
        let gpu = Self::shared_always_backend(slab_cache_bytes)?;
        let guard = Self::shared_cache_lock().blocking_read();
        Some(TestGpuBackend {
            gpu,
            _read: Some(guard),
            _write: None,
        })
    }

    pub(super) async fn try_init_always_async(slab_cache_bytes: usize) -> Option<TestGpuBackend> {
        let gpu = Self::shared_always_backend(slab_cache_bytes)?;
        let guard = Self::shared_cache_lock().read().await;
        Some(TestGpuBackend {
            gpu,
            _read: Some(guard),
            _write: None,
        })
    }

    pub(super) fn try_init_test_exclusive(slab_cache_bytes: usize) -> Option<TestGpuBackend> {
        let gpu = Self::shared_always_backend(slab_cache_bytes)?;
        let guard = Self::shared_cache_lock().blocking_write();
        gpu.slab_cache.clear();
        gpu.multi_slab_cache.clear();
        Some(TestGpuBackend {
            gpu,
            _read: None,
            _write: Some(guard),
        })
    }

    pub(super) async fn try_init_always_exclusive_async(
        slab_cache_bytes: usize,
    ) -> Option<TestGpuBackend> {
        let gpu = Self::shared_always_backend(slab_cache_bytes)?;
        let guard = Self::shared_cache_lock().write().await;
        gpu.slab_cache.clear();
        gpu.multi_slab_cache.clear();
        Some(TestGpuBackend {
            gpu,
            _read: None,
            _write: Some(guard),
        })
    }
}
