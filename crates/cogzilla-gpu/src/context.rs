use std::sync::{Arc, Mutex, OnceLock};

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
    first_error: OnceLock<String>,
}

impl GpuHealth {
    pub(crate) fn new() -> Self {
        Self {
            first_error: OnceLock::new(),
        }
    }

    #[inline]
    pub(crate) fn is_healthy(&self) -> bool {
        self.first_error.get().is_none()
    }

    pub(crate) fn last_error(&self) -> Option<String> {
        self.first_error.get().cloned()
    }

    pub(crate) fn mark_unhealthy(&self, reason: impl Into<String>) {
        let msg = reason.into();
        if self.first_error.set(msg.clone()).is_ok() {
            eprintln!("[cogzilla-gpu] mark_unhealthy: {msg}");
        }
    }

    #[inline]
    pub(crate) fn check(&self) -> Result<(), GpuError> {
        match self.first_error.get() {
            Some(msg) => Err(GpuError::DeviceLost(msg.clone())),
            None => Ok(()),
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
mod tests;
