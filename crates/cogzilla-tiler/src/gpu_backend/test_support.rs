use super::*;

/// Drive `fut` to completion on its own thread, so sync and `#[tokio::test]` callers can share
/// the blocking render helpers below.
fn block_on<F: Future<Output: Send> + Send>(fut: F) -> F::Output {
    let run = || {
        let runtime = tokio::runtime::Builder::new_current_thread().build();
        runtime.unwrap().block_on(fut)
    };
    std::thread::scope(|s| s.spawn(run).join().unwrap())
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

    /// Fused resample + statistics: the raw `f32` job for `bands` with a statistics post-pass.
    pub(super) fn render_bbox_stats(
        &self,
        coords: BboxCoordSource<'_>,
        bands: &GpuBboxBands<'_>,
        resample: ResampleMode,
        num_bins: usize,
        percentiles: &[f64],
    ) -> Option<cogzilla_gpu::GpuBandStats> {
        let (dst_w, dst_h, _) = coords.dims_and_upload_bytes()?;
        let prepared = self.prepare_bbox_job(coords, bands, &GpuBboxOutput::F32 { resample })?;
        let raw =
            block_on(self.submit_coalesced_async(prepared.job.with_stats(None, num_bins, None)))?;
        Some(cogzilla_gpu::decode_stats_readback(
            &raw,
            dst_w * dst_h,
            num_bins,
            None,
            percentiles,
        ))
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
