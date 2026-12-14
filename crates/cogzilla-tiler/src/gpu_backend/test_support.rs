use super::{Arc, GpuBackend, PolicyOverride};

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
