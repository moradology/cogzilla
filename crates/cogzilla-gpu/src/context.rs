#![warn(missing_docs)]

//! GPU configuration, adapter selection and device lifecycle.

use std::sync::{Arc, Mutex, OnceLock};

use cogzilla_raster::env_parse::parse_bool_str;
use thiserror::Error;

/// Adapter, device, or compute failure.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum GpuError {
    /// No eligible adapter matched the requested index.
    #[error("no suitable hardware GPU adapter found (index={requested_index:?})")]
    NoAdapter {
        /// Requested position in the ranked adapter list.
        requested_index: Option<usize>,
    },
    /// The driver declined device creation.
    #[error("failed to request GPU device: {0}")]
    RequestDevice(String),
    /// A GPU buffer could not be mapped.
    #[error("GPU buffer map failed: {0}")]
    BufferMap(String),
    /// Input dimensions are invalid for this dispatch.
    #[error("invalid dimensions: {0}")]
    InvalidDimensions(String),
    /// The requested operation is unsupported.
    #[error("unsupported GPU mode: {0}")]
    Unsupported(String),
    /// The context has recorded a device loss or other fatal error.
    #[error("GPU device lost or unhealthy: {0}")]
    DeviceLost(String),
    /// The device reported an error.
    #[error("GPU device error: {0}")]
    DeviceError(String),
    /// The coalescer submission queue is at capacity.
    #[error("coalescer queue full")]
    QueueFull,
    /// The coalescer worker has shut down or exited.
    #[error("coalescer worker unavailable")]
    WorkerUnavailable,
    /// The coalescer reply channel closed before delivering a result.
    #[error("coalescer reply dropped")]
    ReplyClosed,
    /// The job was cancelled before GPU submission.
    #[error("coalescer job cancelled")]
    Cancelled,
}

impl From<wgpu::RequestDeviceError> for GpuError {
    fn from(err: wgpu::RequestDeviceError) -> Self {
        Self::RequestDevice(err.to_string())
    }
}

/// Shared health state for a [`GpuContext`] and all pipelines/coalescers attached to it.
///
/// Flipped to unhealthy by `wgpu`'s `on_uncaptured_error` and `set_device_lost_callback`
/// handlers so subsequent GPU operations fail fast and fall back to CPU cleanly.
type WakeCallback = Box<dyn Fn() + Send + Sync>;

/// RAII guard unregistering a [`GpuHealth`] wake callback on drop so dropped coalescers do not
/// leak callbacks or keep channel senders alive (#3356).
pub(crate) struct GpuHealthWakeGuard {
    health: Arc<GpuHealth>,
    id: u64,
}

impl Drop for GpuHealthWakeGuard {
    fn drop(&mut self) {
        let mut guard = self.health.wakers.lock().unwrap_or_else(|e| e.into_inner());
        guard.retain(|(id, _)| *id != self.id);
    }
}

pub(crate) struct GpuHealth {
    first_error: OnceLock<String>,
    next_wake_id: std::sync::atomic::AtomicU64,
    wakers: Mutex<Vec<(u64, WakeCallback)>>,
}

impl std::fmt::Debug for GpuHealth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuHealth")
            .field("first_error", &self.first_error)
            .finish_non_exhaustive()
    }
}

impl GpuHealth {
    pub(crate) fn new() -> Self {
        Self {
            first_error: OnceLock::new(),
            next_wake_id: std::sync::atomic::AtomicU64::new(1),
            wakers: Mutex::new(Vec::new()),
        }
    }

    /// Register a nonblocking callback invoked immediately on the first unhealthy transition
    /// (or right away if already unhealthy) so parked ring workers wake without waiting for
    /// `recv_timeout` (#3356). Dropping the returned guard removes the registration.
    pub(crate) fn register_wake(
        self: &Arc<Self>,
        f: impl Fn() + Send + Sync + 'static,
    ) -> GpuHealthWakeGuard {
        let id = self
            .next_wake_id
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if self.first_error.get().is_some() {
            f();
            return GpuHealthWakeGuard {
                health: Arc::clone(self),
                id,
            };
        }
        let mut guard = self.wakers.lock().unwrap_or_else(|e| e.into_inner());
        if self.first_error.get().is_some() {
            drop(guard);
            f();
        } else {
            guard.push((id, Box::new(f)));
        }
        GpuHealthWakeGuard {
            health: Arc::clone(self),
            id,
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
            let callbacks: Vec<WakeCallback> = {
                let mut guard = self.wakers.lock().unwrap_or_else(|e| e.into_inner());
                guard.drain(..).map(|(_, cb)| cb).collect()
            };
            for wake in callbacks {
                wake();
            }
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

/// Returns `true` when `COGZILLA_REQUIRE_GPU` is set to a truthy value (`1`, `true`, `yes`, `on`).
///
/// GPU parity tests call this so that CI jobs expecting a Vulkan/Lavapipe or hardware GPU fail
/// loudly instead of silently returning early when adapter initialization fails.
pub fn gpu_required_by_env() -> bool {
    GpuOptions::from_env().require_gpu
}

/// Adapter selection, dispatch policy and scheduling for one GPU context.
#[derive(Debug, Clone, Default)]
pub struct GpuOptions {
    /// Explicit 0-based hardware adapter index.
    pub adapter_index: Option<usize>,
    /// Allow software fallback adapters (e.g. llvmpipe/lavapipe) if no hardware GPU is found.
    pub allow_software: bool,
    /// Report adapter initialization failures in callers that normally skip GPU work.
    pub require_gpu: bool,
    /// Override the calibrated CPU/GPU dispatch decision.
    pub policy: crate::PolicyOverride,
    /// Override the coalescer constructor's burst window in microseconds.
    pub coalesce_us: Option<u64>,
    /// In-flight submission slots, clamped to 1 through 4. Defaults to 2 on unified memory, 3 elsewhere.
    pub ring_depth: Option<usize>,
    /// Pending job limit, with a floor of one full batch. Defaults to 4096.
    pub max_queued: Option<usize>,
}

impl GpuOptions {
    /// Read adapter, dispatch and queue settings from the process environment.
    pub fn from_env() -> Self {
        Self::from_lookup(&|key| std::env::var(key).ok())
    }

    fn from_lookup(get: &dyn Fn(&str) -> Option<String>) -> Self {
        let enabled = |key| {
            get(key)
                .as_deref()
                .and_then(parse_bool_str)
                .unwrap_or(false)
        };
        Self {
            adapter_index: get("COGZILLA_GPU_INDEX").and_then(|s| {
                s.trim().parse().inspect_err(|_| {
                    eprintln!("cogzilla-gpu: warning: COGZILLA_GPU_INDEX={s:?} ignored (expected a nonnegative integer, using default adapter)");
                }).ok()
            }),
            allow_software: enabled("COGZILLA_ALLOW_SOFTWARE_GPU"),
            require_gpu: enabled("COGZILLA_REQUIRE_GPU"),
            policy: crate::PolicyOverride::from_lookup(get),
            coalesce_us: get("COGZILLA_GPU_COALESCE_US").and_then(|s| s.parse().ok()),
            ring_depth: get("COGZILLA_GPU_RING_DEPTH").and_then(|s| s.parse().ok()),
            max_queued: get("COGZILLA_GPU_MAX_QUEUED").and_then(|s| s.parse().ok()),
        }
    }
}

/// Driver-reported properties of an eligible adapter.
#[derive(Debug, Clone)]
pub struct GpuAdapterInfo {
    /// Zero-based position in the ranked adapter list.
    pub index: usize,
    /// Device name reported by the driver.
    pub name: String,
    /// Graphics API used for compute submissions.
    pub backend: wgpu::Backend,
    /// Hardware class or software rasterizer classification.
    pub device_type: wgpu::DeviceType,
    /// Driver name.
    pub driver: String,
    /// Additional driver version and implementation information.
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
    pub(crate) options: GpuOptions,
    /// Device used to create compute resources.
    pub device: Arc<wgpu::Device>,
    /// Queue used to submit work to this device.
    pub queue: Arc<wgpu::Queue>,
    /// Properties of the selected adapter.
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
        wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        })
    }

    fn enumerate_hardware(instance: &wgpu::Instance, allow_software: bool) -> Vec<wgpu::Adapter> {
        let mut adapters: Vec<wgpu::Adapter> = pollster::block_on(instance.enumerate_adapters(
            wgpu::Backends::METAL | wgpu::Backends::VULKAN | wgpu::Backends::DX12,
        ))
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

    /// Initialize a `GpuContext` using the supplied options.
    pub fn new(options: GpuOptions) -> Result<Self, GpuError> {
        let chosen_idx = options.adapter_index.unwrap_or(0);
        let allow_software = options.allow_software;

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
                max_storage_buffers_per_shader_stage: adapter_limits
                    .max_storage_buffers_per_shader_stage
                    .min(16),
                ..wgpu::Limits::default()
            };

            let (device, queue) =
                pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                    label: Some("cogzilla-gpu-device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: limits,
                    experimental_features: wgpu::ExperimentalFeatures::disabled(),
                    memory_hints: wgpu::MemoryHints::Performance,
                    trace: wgpu::Trace::Off,
                    default_queue: wgpu::QueueDescriptor::default(),
                }))?;
            (device, queue, info)
        };

        let health = Arc::new(GpuHealth::new());
        {
            let h = Arc::clone(&health);
            device.on_uncaptured_error(Arc::new(move |err| {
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
            options,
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

    /// Convenience constructor using library defaults.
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
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
    }

    #[inline]
    pub(crate) fn health_handle(&self) -> Arc<GpuHealth> {
        Arc::clone(&self.health)
    }
}

#[cfg(test)]
mod tests;
#[cfg(test)]
pub(crate) use tests::test_gpu_context;
