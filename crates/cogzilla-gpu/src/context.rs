use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use thiserror::Error;

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum GpuError {
    #[error("no suitable hardware GPU adapter found (index={requested_index:?})")]
    NoAdapter { requested_index: Option<usize> },
    #[error("failed to request GPU device: {0}")]
    RequestDevice(#[from] wgpu::RequestDeviceError),
    #[error("GPU buffer map failed: {0}")]
    BufferMap(String),
    #[error("invalid dimensions: {0}")]
    InvalidDimensions(String),
    #[error("unsupported GPU mode: {0}")]
    Unsupported(String),
    #[error("GPU device lost or unhealthy: {0}")]
    DeviceLost(String),
    #[error("GPU device error: {0}")]
    DeviceError(String),
}

/// Shared health state for a [`GpuContext`] and all pipelines/coalescers attached to it.
///
/// Flipped to unhealthy by `wgpu`'s `on_uncaptured_error` and `set_device_lost_callback`
/// handlers so subsequent GPU operations fail fast and fall back to CPU cleanly.
#[derive(Debug)]
pub(crate) struct GpuHealth {
    healthy: AtomicBool,
    last_error: Mutex<Option<String>>,
}

impl GpuHealth {
    pub(crate) fn new() -> Self {
        Self {
            healthy: AtomicBool::new(true),
            last_error: Mutex::new(None),
        }
    }

    #[inline]
    pub(crate) fn is_healthy(&self) -> bool {
        self.healthy.load(Ordering::Acquire)
    }

    pub(crate) fn last_error(&self) -> Option<String> {
        self.last_error
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub(crate) fn mark_unhealthy(&self, reason: impl Into<String>) {
        let msg = reason.into();
        let first = {
            let mut guard = self.last_error.lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_none() {
                *guard = Some(msg.clone());
                true
            } else {
                false
            }
        };
        if first {
            eprintln!("[cogzilla-gpu] mark_unhealthy: {msg}");
        }
        self.healthy.store(false, Ordering::Release);
    }

    #[inline]
    pub(crate) fn check(&self) -> Result<(), GpuError> {
        if self.is_healthy() {
            Ok(())
        } else {
            Err(GpuError::DeviceLost(
                self.last_error()
                    .unwrap_or_else(|| "GPU device marked unhealthy".into()),
            ))
        }
    }
}

fn env_truthy(var: &str) -> bool {
    matches!(
        std::env::var(var)
            .ok()
            .as_deref()
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref(),
        Some("1" | "true" | "yes")
    )
}

/// Returns `true` when `COGZILLA_REQUIRE_GPU` is set to a truthy value (`1`, `true`, `yes`).
///
/// GPU parity tests call this so that CI jobs expecting a Vulkan/Lavapipe or hardware GPU fail
/// loudly instead of silently returning early when adapter initialization fails.
pub fn gpu_required_by_env() -> bool {
    env_truthy("COGZILLA_REQUIRE_GPU")
}

#[cfg(test)]
pub(crate) fn test_gpu_context(test_name: &str) -> Option<GpuContext> {
    match GpuContext::new_default() {
        Ok(ctx) => Some(ctx),
        Err(e) => {
            if gpu_required_by_env() {
                panic!(
                    "COGZILLA_REQUIRE_GPU is set, but GPU initialization failed in {test_name}: {e}"
                );
            }
            eprintln!("skipping {test_name} (no GPU adapter): {e}");
            None
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct GpuOptions {
    /// Explicit 0-based hardware adapter index (overrides `COGZILLA_GPU_INDEX`).
    pub adapter_index: Option<usize>,
    /// Allow software fallback adapters (e.g. llvmpipe/lavapipe) if no hardware GPU is found.
    /// Also enabled when `COGZILLA_ALLOW_SOFTWARE_GPU` is truthy (`1`, `true`, `yes`).
    pub allow_software: bool,
}

#[derive(Debug, Clone)]
pub struct GpuAdapterInfo {
    pub index: usize,
    pub name: String,
    pub backend: wgpu::Backend,
    pub device_type: wgpu::DeviceType,
    pub driver: String,
    pub driver_info: String,
    /// True on Apple Silicon / integrated GPUs where CPU and GPU share physical memory.
    pub unified_memory: bool,
}

impl GpuAdapterInfo {
    /// Returns `true` when this adapter is a CPU/software rasterizer (e.g. Mesa Lavapipe).
    #[inline]
    pub fn is_software(&self) -> bool {
        self.device_type == wgpu::DeviceType::Cpu
    }

    fn from_wgpu(index: usize, info: &wgpu::AdapterInfo) -> Self {
        let unified_memory = info.device_type == wgpu::DeviceType::IntegratedGpu
            && info.backend == wgpu::Backend::Metal;
        Self {
            index,
            name: info.name.clone(),
            backend: info.backend,
            device_type: info.device_type,
            driver: info.driver.clone(),
            driver_info: info.driver_info.clone(),
            unified_memory,
        }
    }
}

/// Shared `wgpu` device, queue, and adapter metadata.
pub struct GpuContext {
    pub device: Arc<wgpu::Device>,
    pub queue: Arc<wgpu::Queue>,
    pub info: GpuAdapterInfo,
    health: Arc<GpuHealth>,
    poller: Arc<crate::wgpu_util::GpuCompletionPoller>,
}

impl std::fmt::Debug for GpuContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuContext")
            .field("info", &self.info)
            .field("healthy", &self.health.is_healthy())
            .finish_non_exhaustive()
    }
}

/// Serializes `wgpu` instance creation, adapter enumeration, and device requests across threads.
///
/// Concurrent Vulkan instance/device creation can deadlock inside NVIDIA's Vulkan driver
/// (`[vkrt]` / `[vkps]` / `[vkcf]` internal locks; see issue #2018).
static GPU_INIT_LOCK: Mutex<()> = Mutex::new(());

impl GpuContext {
    /// Enumerate available GPU adapters (hardware adapters first, excluding software CPU renderers
    /// unless `allow_software` is true).
    pub fn list_adapters(allow_software: bool) -> Vec<GpuAdapterInfo> {
        let _init_guard = GPU_INIT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let instance = Self::create_instance();
        Self::enumerate_hardware(&instance, allow_software)
            .into_iter()
            .enumerate()
            .map(|(i, a)| GpuAdapterInfo::from_wgpu(i, &a.get_info()))
            .collect()
    }

    fn create_instance() -> wgpu::Instance {
        let backends = wgpu::Backends::METAL | wgpu::Backends::VULKAN | wgpu::Backends::DX12;
        wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends,
            ..Default::default()
        })
    }

    fn enumerate_hardware(instance: &wgpu::Instance, allow_software: bool) -> Vec<wgpu::Adapter> {
        let mut adapters: Vec<wgpu::Adapter> = instance
            .enumerate_adapters(wgpu::Backends::METAL | wgpu::Backends::VULKAN | wgpu::Backends::DX12)
            .into_iter()
            .filter(|a| {
                let dt = a.get_info().device_type;
                allow_software || dt != wgpu::DeviceType::Cpu
            })
            .collect();
        // Prefer DiscreteGpu and IntegratedGpu ahead of VirtualGpu / Other / Cpu.
        adapters.sort_by_key(|a| match a.get_info().device_type {
            wgpu::DeviceType::DiscreteGpu => 0,
            wgpu::DeviceType::IntegratedGpu => 1,
            wgpu::DeviceType::VirtualGpu => 2,
            wgpu::DeviceType::Other => 3,
            wgpu::DeviceType::Cpu => 4,
        });
        adapters
    }

    /// Initialize a `GpuContext` using `options` (or `COGZILLA_GPU_INDEX` env var if set).
    pub fn new(options: GpuOptions) -> Result<Self, GpuError> {
        let requested_index = options.adapter_index.or_else(|| {
            std::env::var("COGZILLA_GPU_INDEX")
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
        });

        let allow_software = options.allow_software || env_truthy("COGZILLA_ALLOW_SOFTWARE_GPU");
        let chosen_idx = requested_index.unwrap_or(0);

        let (device, queue, info) = {
            let _init_guard = GPU_INIT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let instance = Self::create_instance();
            let adapters = Self::enumerate_hardware(&instance, allow_software);
            let adapter = adapters
                .into_iter()
                .nth(chosen_idx)
                .ok_or(GpuError::NoAdapter {
                    requested_index: Some(chosen_idx),
                })?;

            let info = GpuAdapterInfo::from_wgpu(chosen_idx, &adapter.get_info());
            let adapter_limits = adapter.limits();

            // Request generous storage buffer limits (up to 512 MiB per binding if supported)
            // so 4096x4096+ f32 slabs and outputs fit comfortably.
            let limits = wgpu::Limits {
                max_storage_buffer_binding_size: adapter_limits
                    .max_storage_buffer_binding_size
                    .min(512 * 1024 * 1024),
                max_buffer_size: adapter_limits.max_buffer_size.min(512 * 1024 * 1024),
                ..wgpu::Limits::default()
            };

            let (device, queue) = pollster::block_on(adapter.request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("cogzilla-gpu-device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: limits,
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            ))?;
            (device, queue, info)
        };

        let health = Arc::new(GpuHealth::new());
        {
            let h = Arc::clone(&health);
            device.on_uncaptured_error(Box::new(move |err| {
                h.mark_unhealthy(format!("uncaptured wgpu error: {err}"));
            }));
        }
        {
            let h = Arc::clone(&health);
            device.set_device_lost_callback(move |reason, msg| {
                h.mark_unhealthy(format!("wgpu device lost ({reason:?}): {msg}"));
            });
        }

        let device = Arc::new(device);
        let poller = crate::wgpu_util::GpuCompletionPoller::try_new(
            Arc::clone(&device),
            Arc::clone(&health),
            info.is_software(),
        )?;

        Ok(Self {
            device,
            queue: Arc::new(queue),
            info,
            health,
            poller,
        })
    }

    /// Shared per-device completion poller driving `Maintain::Poll` for in-flight `map_async`s.
    #[inline]
    pub(crate) fn poller(&self) -> Arc<crate::wgpu_util::GpuCompletionPoller> {
        Arc::clone(&self.poller)
    }

    /// Convenience constructor using default options (`COGZILLA_GPU_INDEX` if set, else adapter 0).
    pub fn new_default() -> Result<Self, GpuError> {
        Self::new(GpuOptions::default())
    }

    /// Returns `true` while no uncaptured `wgpu` error or device-lost event has occurred.
    #[inline]
    pub fn is_healthy(&self) -> bool {
        self.health.is_healthy()
    }

    /// Returns the first recorded `wgpu` error or device-lost reason, if the context is unhealthy.
    pub fn last_error(&self) -> Option<String> {
        self.health.last_error()
    }

    /// Returns `Ok(())` if the device is healthy, or `Err(GpuError::DeviceLost(_))` otherwise.
    #[inline]
    pub fn check_healthy(&self) -> Result<(), GpuError> {
        self.health.check()
    }

    /// Mark this GPU context unhealthy so subsequent GPU dispatches fail fast and fall back to CPU.
    pub fn mark_unhealthy(&self, reason: impl Into<String>) {
        self.health.mark_unhealthy(reason);
    }

    /// Block until all currently queued device callbacks (including error/lost callbacks) settle.
    pub fn poll_wait(&self) {
        self.device.poll(wgpu::Maintain::Wait);
    }

    #[inline]
    pub(crate) fn health_handle(&self) -> Arc<GpuHealth> {
        Arc::clone(&self.health)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coalesce::{CoalescedJob, CoalescedOutput, GpuCoalescer, OwnedCoordPlan};
    use crate::colormap::GpuColormapMode;
    use crate::resample::GpuSlab;

    #[test]
    fn uncaptured_error_marks_context_unhealthy_without_panicking() {
        let Some(ctx) = test_gpu_context("uncaptured_error_marks_context_unhealthy_without_panicking") else {
            return;
        };
        assert!(ctx.is_healthy());
        assert!(ctx.last_error().is_none());

        // Trigger a wgpu validation error outside any error scope (oversized buffer).
        // Without on_uncaptured_error, wgpu's default handler panics (and aborts under panic=abort).
        let oversized = ctx.device.limits().max_buffer_size.saturating_add(4096);
        let _bad = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test-oversized-uncaptured"),
            size: oversized,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        ctx.device.poll(wgpu::Maintain::Wait);

        assert!(
            !ctx.is_healthy(),
            "uncaptured wgpu error must mark GpuContext unhealthy"
        );
        assert!(
            ctx.last_error().is_some(),
            "uncaptured wgpu error must record last_error"
        );
        let err = ctx.check_healthy().unwrap_err();
        assert!(
            matches!(err, GpuError::DeviceLost(_)),
            "expected DeviceLost, got {err:?}"
        );
    }

    #[test]
    fn checked_buffer_allocation_catches_oversized_buffer_without_tripping_uncaptured_error() {
        let Some(ctx) = test_gpu_context("checked_buffer_allocation_catches_oversized_buffer_without_tripping_uncaptured_error") else {
            return;
        };
        assert!(ctx.is_healthy());

        let oversized = ctx.device.limits().max_buffer_size.saturating_add(4096);
        let err = crate::wgpu_util::create_buffer_checked(
            &ctx.device,
            &wgpu::BufferDescriptor {
                label: Some("test-oversized-scoped"),
                size: oversized,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            },
        )
        .unwrap_err();
        assert!(
            matches!(err, GpuError::DeviceError(_)),
            "expected DeviceError from error scope, got {err:?}"
        );
        assert!(
            ctx.is_healthy(),
            "scoped allocation error must not trip on_uncaptured_error"
        );
    }

    #[test]
    fn device_destroy_marks_context_unhealthy_and_coalescer_returns_err() {
        let Some(ctx) = test_gpu_context("device_destroy_marks_context_unhealthy_and_coalescer_returns_err") else {
            return;
        };
        let coalescer = GpuCoalescer::new(&ctx, 4, 0);
        let data = vec![0.5f32; 16];
        let slab = Arc::new(GpuSlab::upload(&ctx.device, &data, 4, 4, 4).unwrap());
        let plan = OwnedCoordPlan::Separable1D {
            u: vec![0.0, 1.0, 2.0, 3.0],
            v: vec![0.0, 1.0, 2.0, 3.0],
        };

        // Sanity check: renders cleanly while healthy.
        let ok = coalescer
            .submit(CoalescedJob::Colormap {
                slab: Arc::clone(&slab),
                plan: plan.clone(),
                mode: GpuColormapMode::Nearest,
                rescale_min: 0.0,
                rescale_max: 1.0,
                lut_u32: [0xFF00_00FF; 256],
                output: CoalescedOutput::Rgba8,
            })
            .unwrap();
        assert_eq!(ok.len(), 4 * 4 * 4);

        // Destroy the wgpu device. Must not panic/abort, must mark unhealthy, and subsequent
        // submissions must return Err so callers can fall back to CPU cleanly.
        ctx.device.destroy();
        ctx.device.poll(wgpu::Maintain::Wait);
        assert!(
            !ctx.is_healthy(),
            "device.destroy() must mark GpuContext unhealthy via device-lost callback"
        );

        let err = coalescer
            .submit(CoalescedJob::Colormap {
                slab,
                plan,
                mode: GpuColormapMode::Nearest,
                rescale_min: 0.0,
                rescale_max: 1.0,
                lut_u32: [0xFF00_00FF; 256],
                output: CoalescedOutput::Rgba8,
            })
            .unwrap_err();
        assert!(
            matches!(err, GpuError::DeviceLost(_)),
            "expected DeviceLost after device.destroy(), got {err:?}"
        );
    }

    #[test]
    fn gpu_health_initial_state_and_transitions() {
        let health = GpuHealth::new();
        assert!(health.is_healthy());
        assert!(health.last_error().is_none());
        assert!(health.check().is_ok());

        health.mark_unhealthy("uncaptured validation error");
        assert!(!health.is_healthy());
        assert_eq!(
            health.last_error().as_deref(),
            Some("uncaptured validation error")
        );

        let err = health.check().unwrap_err();
        assert_eq!(err.kind(), crate::ErrorKind::Internal);
        assert!(
            matches!(&err, GpuError::DeviceLost(msg) if msg == "uncaptured validation error"),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn gpu_health_preserves_first_error_on_subsequent_marks() {
        let health = GpuHealth::new();
        health.mark_unhealthy("root cause");
        health.mark_unhealthy("secondary failure");

        assert!(!health.is_healthy());
        assert_eq!(health.last_error().as_deref(), Some("root cause"));
        let err = health.check().unwrap_err();
        assert!(err.to_string().contains("root cause"));
    }

    #[test]
    fn gpu_health_recovers_from_poisoned_mutex() {
        let health = Arc::new(GpuHealth::new());
        let h_clone = Arc::clone(&health);
        let handle = std::thread::spawn(move || {
            let _guard = h_clone.last_error.lock().unwrap();
            panic!("intentional panic to poison last_error mutex");
        });
        assert!(handle.join().is_err());

        // All GpuHealth operations must recover cleanly from the poisoned mutex.
        assert!(health.is_healthy());
        assert!(health.last_error().is_none());
        assert!(health.check().is_ok());

        health.mark_unhealthy("after poison");
        assert!(!health.is_healthy());
        assert_eq!(health.last_error().as_deref(), Some("after poison"));
        let err = health.check().unwrap_err();
        assert!(matches!(err, GpuError::DeviceLost(ref msg) if msg == "after poison"));
    }

    #[test]
    fn gpu_options_default_and_custom_fields() {
        let defaults = GpuOptions::default();
        assert_eq!(defaults.adapter_index, None);
        assert!(!defaults.allow_software);

        let custom = GpuOptions {
            adapter_index: Some(1),
            allow_software: true,
        };
        let cloned = custom.clone();
        assert_eq!(cloned.adapter_index, Some(1));
        assert!(cloned.allow_software);
        assert!(format!("{cloned:?}").contains("allow_software: true"));
    }

    #[test]
    fn gpu_adapter_info_is_software_for_every_device_type() {
        let make_info = |device_type| GpuAdapterInfo {
            index: 0,
            name: "test-adapter".into(),
            backend: wgpu::Backend::Vulkan,
            device_type,
            driver: "test-driver".into(),
            driver_info: "1.0".into(),
            unified_memory: false,
        };

        assert!(make_info(wgpu::DeviceType::Cpu).is_software());
        assert!(!make_info(wgpu::DeviceType::DiscreteGpu).is_software());
        assert!(!make_info(wgpu::DeviceType::IntegratedGpu).is_software());
        assert!(!make_info(wgpu::DeviceType::VirtualGpu).is_software());
        assert!(!make_info(wgpu::DeviceType::Other).is_software());
    }

    #[test]
    fn gpu_adapter_info_from_wgpu_sets_unified_memory_only_for_metal_integrated() {
        let make_raw = |device_type, backend| wgpu::AdapterInfo {
            name: "Adapter".into(),
            vendor: 0x106B,
            device: 1,
            device_type,
            driver: "drv".into(),
            driver_info: "drv-info".into(),
            backend,
        };

        let apple = GpuAdapterInfo::from_wgpu(
            0,
            &make_raw(wgpu::DeviceType::IntegratedGpu, wgpu::Backend::Metal),
        );
        assert!(apple.unified_memory);
        assert!(!apple.is_software());
        assert_eq!(apple.index, 0);
        assert_eq!(apple.name, "Adapter");
        assert_eq!(apple.driver, "drv");
        assert_eq!(apple.driver_info, "drv-info");

        let discrete_metal = GpuAdapterInfo::from_wgpu(
            1,
            &make_raw(wgpu::DeviceType::DiscreteGpu, wgpu::Backend::Metal),
        );
        assert!(!discrete_metal.unified_memory);

        let igpu_vulkan = GpuAdapterInfo::from_wgpu(
            2,
            &make_raw(wgpu::DeviceType::IntegratedGpu, wgpu::Backend::Vulkan),
        );
        assert!(!igpu_vulkan.unified_memory);

        let lavapipe =
            GpuAdapterInfo::from_wgpu(3, &make_raw(wgpu::DeviceType::Cpu, wgpu::Backend::Vulkan));
        assert!(!lavapipe.unified_memory);
        assert!(lavapipe.is_software());
    }

    #[test]
    fn gpu_init_lock_serializes_concurrent_init_calls() {
        use std::sync::Barrier;
        use std::sync::atomic::AtomicUsize;

        const THREADS: usize = 4;
        let barrier = Arc::new(Barrier::new(THREADS));
        let in_critical = Arc::new(AtomicUsize::new(0));
        let max_concurrent = Arc::new(AtomicUsize::new(0));

        let handles: Vec<_> = (0..THREADS)
            .map(|_| {
                let barrier = Arc::clone(&barrier);
                let in_critical = Arc::clone(&in_critical);
                let max_concurrent = Arc::clone(&max_concurrent);
                std::thread::spawn(move || {
                    barrier.wait();
                    let _guard = GPU_INIT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
                    let active = in_critical.fetch_add(1, Ordering::SeqCst) + 1;
                    max_concurrent.fetch_max(active, Ordering::SeqCst);
                    std::thread::sleep(std::time::Duration::from_millis(5));
                    in_critical.fetch_sub(1, Ordering::SeqCst);
                })
            })
            .collect();

        for h in handles {
            h.join().expect("worker thread must not panic");
        }
        assert_eq!(
            max_concurrent.load(Ordering::SeqCst),
            1,
            "GPU_INIT_LOCK must serialize concurrent callers"
        );
    }

    #[test]
    fn concurrent_gpu_context_new_default_serializes_cleanly() {
        use std::sync::Barrier;

        let Some(_probe) = test_gpu_context("concurrent_gpu_context_new_default_serializes_cleanly")
        else {
            return;
        };

        const THREADS: usize = 4;
        let barrier = Arc::new(Barrier::new(THREADS));
        let handles: Vec<_> = (0..THREADS)
            .map(|_| {
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    barrier.wait();
                    let ctx = GpuContext::new_default()
                        .expect("concurrent GpuContext::new_default must succeed");
                    assert!(ctx.is_healthy());
                })
            })
            .collect();

        for h in handles {
            h.join().expect("concurrent GpuContext init thread must not panic");
        }
    }
}
