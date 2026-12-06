//! Shared `wgpu` bind-group-layout, pipeline, mapped-slab, readback, and rescale helpers.

use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::context::{GpuError, GpuHealth};

#[inline]
pub(crate) fn bgl_uniform(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

#[inline]
pub(crate) fn bgl_storage_ro(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

#[inline]
pub(crate) fn bgl_storage_rw(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// Build a `wgpu::BindGroup` binding consecutive slots `0..N` to the entire buffers in `buffers`.
#[inline]
pub(crate) fn create_bind_group_buffers<const N: usize>(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::BindGroupLayout,
    buffers: [&wgpu::Buffer; N],
) -> wgpu::BindGroup {
    let entries: [wgpu::BindGroupEntry<'_>; N] = std::array::from_fn(|i| wgpu::BindGroupEntry {
        binding: i as u32,
        resource: buffers[i].as_entire_binding(),
    });
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &entries,
    })
}

/// Create a compute pipeline with default compilation options and no pipeline cache.
#[inline]
pub(crate) fn create_compute_pipeline(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    entry_point: &str,
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        module,
        entry_point: Some(entry_point),
        compilation_options: Default::default(),
        cache: None,
    })
}

/// Record a single compute pass binding `bind_group` at slot 0 and dispatching `workgroups`.
#[inline]
pub(crate) fn encode_compute_pass(
    encoder: &mut wgpu::CommandEncoder,
    label: &str,
    pipeline: &wgpu::ComputePipeline,
    bind_group: &wgpu::BindGroup,
    workgroups: (u32, u32, u32),
) {
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some(label),
        timestamp_writes: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bind_group, &[]);
    pass.dispatch_workgroups(workgroups.0, workgroups.1, workgroups.2);
}

/// Create an unmapped `wgpu::Buffer` with the given byte size and usage.
#[inline]
pub(crate) fn create_buf(
    device: &wgpu::Device,
    label: &str,
    size: u64,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
    })
}

/// Create an unmapped `UNIFORM | COPY_DST` buffer sized for `T`.
#[inline]
pub(crate) fn create_uniform_buf<T>(device: &wgpu::Device, label: &str) -> wgpu::Buffer {
    create_buf(
        device,
        label,
        std::mem::size_of::<T>() as u64,
        wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    )
}

/// Declarative specification for a growable/shrinkable GPU storage buffer.
#[derive(Clone, Copy)]
pub(crate) struct BufSpec {
    pub(crate) label: &'static str,
    pub(crate) elem_bytes: usize,
    pub(crate) min_bytes: usize,
    pub(crate) usage: wgpu::BufferUsages,
    pub(crate) max_retained: usize,
}

impl BufSpec {
    pub(crate) fn alloc(self, device: &wgpu::Device, elems: usize) -> wgpu::Buffer {
        let bytes = elems.saturating_mul(self.elem_bytes).max(self.min_bytes);
        create_buf(device, self.label, bytes as u64, self.usage)
    }

    pub(crate) fn new_shrinkable(self, device: &wgpu::Device) -> ShrinkableBuffer<wgpu::Buffer> {
        ShrinkableBuffer::new(self.alloc(device, self.max_retained), self.max_retained)
    }

    pub(crate) fn grow_exact(
        self,
        device: &wgpu::Device,
        buf: &mut ShrinkableBuffer<wgpu::Buffer>,
        elems: usize,
    ) -> Result<(), GpuError> {
        buf.grow_to(elems, |cap| {
            with_error_scopes(device, || self.alloc(device, cap))
        })
    }

    pub(crate) fn grow_pow2(
        self,
        device: &wgpu::Device,
        buf: &mut ShrinkableBuffer<wgpu::Buffer>,
        elems: usize,
        max_elems: Option<usize>,
    ) -> Result<(), GpuError> {
        if elems <= buf.capacity() {
            return Ok(());
        }
        let mut next_cap = elems.next_power_of_two();
        if let Some(limit) = max_elems {
            next_cap = next_cap.min(limit);
        }
        buf.grow_to(next_cap.max(elems), |cap| {
            with_error_scopes(device, || self.alloc(device, cap))
        })
    }

    pub(crate) fn shrink(self, device: &wgpu::Device, buf: &mut ShrinkableBuffer<wgpu::Buffer>) {
        buf.shrink_to(self.max_retained, |cap| {
            with_error_scopes(device, || self.alloc(device, cap))
        });
    }
}

/// Safe denominator for `[min, max]` linear rescaling — delegates to
/// [`cogzilla_raster::safe_rescale_denom`] for exact CPU/GPU parity.
#[inline]
pub(crate) fn safe_range(min: f32, max: f32) -> f32 {
    cogzilla_raster::safe_rescale_denom(min, max)
}

/// `(255.0 / safe_range, 254.0 / safe_range)` for RGBA8 / IndexedU8 GPU rescale uniforms.
#[inline]
pub(crate) fn safe_inv_ranges(min: f32, max: f32) -> (f32, f32) {
    let r = safe_range(min, max);
    (255.0 / r, 254.0 / r)
}

/// `[255.0 / safe_range(min[c], max[c]), ..., 0.0]` for 3-channel RGB rescale uniforms.
#[inline]
pub(crate) fn rgb_inv_255(min: [f32; 3], max: [f32; 3]) -> [f32; 4] {
    [
        255.0 / safe_range(min[0], max[0]),
        255.0 / safe_range(min[1], max[1]),
        255.0 / safe_range(min[2], max[2]),
        0.0,
    ]
}

/// Serializes `wgpu` error-scope push/pop sequences across threads sharing a `wgpu::Device`
/// so concurrent buffer allocations or unmaps never interleave scopes and attribute one caller's
/// error to another. Map waits, polling, and user callbacks always run outside this lock.
static ERROR_SCOPE_LOCK: Mutex<()> = Mutex::new(());

/// Run `f` inside `OutOfMemory` and `Validation` `wgpu` error scopes so allocation or
/// validation failures return `Err(GpuError::DeviceError(_))` instead of triggering
/// `on_uncaptured_error`.
pub(crate) fn with_error_scopes<T>(
    device: &wgpu::Device,
    f: impl FnOnce() -> T,
) -> Result<T, GpuError> {
    let _scope_guard = ERROR_SCOPE_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    device.push_error_scope(wgpu::ErrorFilter::Validation);
    let out = f();
    let val_err = pollster::block_on(device.pop_error_scope());
    let oom_err = pollster::block_on(device.pop_error_scope());
    drop(_scope_guard);
    if let Some(err) = oom_err.or(val_err) {
        return Err(GpuError::DeviceError(err.to_string()));
    }
    Ok(out)
}

/// Create a `wgpu::Buffer` wrapped in `OutOfMemory` and `Validation` error scopes.
pub(crate) fn create_buffer_checked(
    device: &wgpu::Device,
    desc: &wgpu::BufferDescriptor<'_>,
) -> Result<wgpu::Buffer, GpuError> {
    with_error_scopes(device, || device.create_buffer(desc))
}

/// Build `(output, staging)` buffer descriptors for `words` 32-bit words.
fn output_pair_descriptors<'a>(
    words: usize,
    labels: (&'a str, &'a str),
) -> (wgpu::BufferDescriptor<'a>, wgpu::BufferDescriptor<'a>) {
    let size = (words.max(1) * std::mem::size_of::<u32>()) as u64;
    (
        wgpu::BufferDescriptor {
            label: Some(labels.0),
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        },
        wgpu::BufferDescriptor {
            label: Some(labels.1),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        },
    )
}

/// Matched `(output, staging)` GPU buffer pair grown and shrunk atomically together.
pub(crate) struct OutputPair {
    pub(crate) output: wgpu::Buffer,
    pub(crate) staging: wgpu::Buffer,
}

impl OutputPair {
    /// Create an initial `(output, staging)` pair directly on `device` (startup allocation).
    pub(crate) fn new_unchecked(
        device: &wgpu::Device,
        words: usize,
        labels: (&str, &str),
    ) -> Self {
        let (out_desc, staging_desc) = output_pair_descriptors(words, labels);
        Self {
            output: device.create_buffer(&out_desc),
            staging: device.create_buffer(&staging_desc),
        }
    }

    /// Create a matched `(output, staging)` buffer pair with separate checked allocations,
    /// returning both handles only after both allocations succeed.
    pub(crate) fn new_checked(
        device: &wgpu::Device,
        words: usize,
        labels: (&str, &str),
    ) -> Result<Self, GpuError> {
        let (out_desc, staging_desc) = output_pair_descriptors(words, labels);
        let output = create_buffer_checked(device, &out_desc)?;
        let staging = create_buffer_checked(device, &staging_desc)?;
        Ok(Self { output, staging })
    }
}

/// Capacity-tracked growable and idle-shrinkable GPU buffer (or paired buffers via [`OutputPair`]).
///
/// Allocates replacements before committing so failed growth propagates `Err` leaving the live
/// allocation intact, and failed best-effort shrink preserves the oversized allocation until a
/// subsequent idle shrink succeeds.
pub(crate) struct ShrinkableBuffer<T> {
    inner: T,
    capacity: usize,
}

impl<T> ShrinkableBuffer<T> {
    pub(crate) const fn new(inner: T, capacity: usize) -> Self {
        Self { inner, capacity }
    }

    #[inline]
    pub(crate) const fn capacity(&self) -> usize {
        self.capacity
    }

    #[inline]
    pub(crate) const fn get(&self) -> &T {
        &self.inner
    }

    #[inline]
    pub(crate) fn get_mut(&mut self) -> &mut T {
        &mut self.inner
    }

    /// Grow to `target` capacity if `target > self.capacity`, allocating before replacing.
    pub(crate) fn grow_to(
        &mut self,
        target: usize,
        alloc: impl FnOnce(usize) -> Result<T, GpuError>,
    ) -> Result<(), GpuError> {
        if target > self.capacity {
            let fresh = alloc(target)?;
            self.inner = fresh;
            self.capacity = target;
        }
        Ok(())
    }

    /// Best-effort shrink to `retained` capacity if `self.capacity > retained`.
    /// Returns `true` when the allocation was replaced.
    pub(crate) fn shrink_to(
        &mut self,
        retained: usize,
        alloc: impl FnOnce(usize) -> Result<T, GpuError>,
    ) -> bool {
        if self.capacity > retained
            && let Ok(fresh) = alloc(retained)
        {
            self.inner = fresh;
            self.capacity = retained;
            true
        } else {
            false
        }
    }
}

/// Number of consecutive completions without oversized demand before reclaiming oversized
/// transient GPU buffers (avoids `vkAllocateMemory`/`vkFreeMemory` thrashing during active bursts).
pub(crate) const IDLE_SHRINK_COMPLETIONS: u32 = 64;

/// 64-completion hysteresis tracker for oversized transient GPU buffers.
///
/// Counts consecutive completions where buffers remain above their steady-state retention cap
/// without oversized demand; resets immediately on any oversized use or once buffers are back
/// within cap. Returns `true` on the `IDLE_SHRINK_COMPLETIONS`-th consecutive idle completion
/// (and resets its counter) so the caller can reallocate down to steady-state caps.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct IdleShrinkTracker {
    idle_completions: u32,
}

impl IdleShrinkTracker {
    pub(crate) const fn new() -> Self {
        Self {
            idle_completions: 0,
        }
    }

    /// Record one completion. Returns `true` iff oversized buffers should be reclaimed now.
    pub(crate) fn record_completion(&mut self, is_oversized: bool, used_oversized: bool) -> bool {
        if !is_oversized || used_oversized {
            self.idle_completions = 0;
            return false;
        }
        self.idle_completions = self.idle_completions.saturating_add(1);
        if self.idle_completions >= IDLE_SHRINK_COMPLETIONS {
            self.idle_completions = 0;
            true
        } else {
            false
        }
    }

    #[cfg(test)]
    pub(crate) const fn idle_completions(&self) -> u32 {
        self.idle_completions
    }
}

/// RAII unmap guard declared BEFORE `get_mapped_range()` so Rust drops `BufferView` first and
/// unconditionally unmaps the staging buffer even if a readback callback panics/unwinds (#1666).
pub(crate) struct UnmapGuard<'a>(pub(crate) &'a wgpu::Buffer);

impl Drop for UnmapGuard<'_> {
    fn drop(&mut self) {
        self.0.unmap();
    }
}

/// Best-effort unmap of a staging buffer on error/timeout recovery paths without triggering
/// uncaptured `wgpu` validation errors if the buffer was already unmapped or destroyed.
pub(crate) fn safe_unmap(device: &wgpu::Device, buf: &wgpu::Buffer) {
    let _scope_guard = ERROR_SCOPE_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    device.push_error_scope(wgpu::ErrorFilter::Validation);
    buf.unmap();
    let _ = pollster::block_on(device.pop_error_scope());
}

/// Allocate a `STORAGE` buffer of `total_elems` `f32`s with `mapped_at_creation: true`,
/// enforcing adapter `max_buffer_size` and `max_storage_buffer_binding_size`, and invoke `fill`
/// directly on the mapped slice before unmapping.
pub(crate) fn create_mapped_f32_storage<F>(
    device: &wgpu::Device,
    label: &str,
    total_elems: usize,
    fill: F,
) -> Result<wgpu::Buffer, GpuError>
where
    F: FnOnce(&mut [f32]) -> Result<(), GpuError>,
{
    let byte_size = total_elems
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| GpuError::InvalidDimensions(format!("{label} byte size overflow")))?
        as u64;
    let limits = device.limits();
    let max_bytes = limits
        .max_buffer_size
        .min(limits.max_storage_buffer_binding_size as u64);
    if byte_size > max_bytes {
        return Err(GpuError::InvalidDimensions(format!(
            "{label} {byte_size} B exceeds adapter limit {max_bytes} B"
        )));
    }
    let buffer = create_buffer_checked(
        device,
        &wgpu::BufferDescriptor {
            label: Some(label),
            size: byte_size,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: true,
        },
    )?;
    let res = {
        let _unmap = UnmapGuard(&buffer);
        let mut mapped = buffer.slice(..).get_mapped_range_mut();
        let dst: &mut [f32] = bytemuck::cast_slice_mut(&mut mapped);
        fill(dst)
    };
    res?;
    Ok(buffer)
}

/// Default hardware readback timeout (30 s).
pub(crate) const HARDWARE_READBACK_TIMEOUT: Duration = Duration::from_secs(30);
/// Default software-rasterizer (e.g. Mesa Lavapipe) readback timeout (120 s).
pub(crate) const SOFTWARE_READBACK_TIMEOUT: Duration = Duration::from_secs(120);

const POLL_INITIAL_BACKOFF: Duration = Duration::from_micros(100);
const POLL_MAX_BACKOFF: Duration = Duration::from_millis(1);
const WAIT_HEALTH_SLICE: Duration = Duration::from_millis(50);

struct PollerState {
    pending: usize,
    /// Bumped whenever a new map registers so backoff resets immediately.
    generation: u64,
    shutdown: bool,
}

/// Single per-device completion worker that drives `wgpu::Device::poll(Maintain::Poll)`
/// only while at least one `map_async` readback is pending.
///
/// Why this exists instead of per-call `device.poll(Maintain::Wait)`:
/// - `Maintain::Wait` and `Maintain::WaitForSubmissionIndex` hold `wgpu-core`'s fence read lock
///   against submit-side write locks (and Metal's HAL sleeps 1 ms per unsuccessful check),
///   serializing unrelated GPU work and burning CPU across concurrent callers.
/// - Parking indefinitely on a `Condvar` when `pending == 0` costs 0% CPU when idle, while
///   waking immediately on map registration and polling with bounded interruptible backoff
///   keeps single-request latency low without busy-spinning.
///
/// ## Deferred Optimization Note (Future PR 2 — Multi-Slot GPU Ring Scheduler)
///
/// We intentionally keep non-coalesced renderers (`GpuTileBatcher`, `GpuMosaicRenderer`,
/// `GpuJpegEncoder`, `GpuWeightedStatsReducer`, `GpuStatsReducer`) at depth 1 for now.
/// If end-to-end tile-server benchmarks later prove that depth-1 submission actually starves
/// the GPU (after network I/O, decompression, and PNG/WebP encoding), implement pipelining
/// with these constraints (learned from PR #1591 review + hardware profiling):
/// 1. **Start with `GpuTileBatcher` only** — leave mosaic, JPEG, and weighted stats at depth 1
///    until each earns its device/staging memory (depth 3 across all 4 pools costs ≥72 MiB before
///    growth). Keep standalone statistics on `GpuStatsReducer::reduce_f32(&[f32], …)` directly
///    (do NOT route standalone stats through `GpuCoalescer`, which adds a 4–16 MiB copy and
///    grows tile staging buffers).
/// 2. **Share compiled pipelines and allocate extra batch slots lazily under contention**,
///    selecting an already-sized free slot (avoid blind free-list rotation that grows every slot)
///    and charging retained capacity against a per-device scratch budget.
/// 3. **Use targeted FIFO waiter handoff** — when a slot returns, grant it directly to the oldest
///    queued waiter and wake only that waiter. Do NOT use `notify_all()` (thundering herd on
///    64-thread Vulkan saturation) and do NOT mechanically swap `notify_all()` -> `notify_one()`
///    on a ticketed queue (can stall if the wrong ticket wakes).
/// 4. **Resolve `COGZILLA_GPU_RING_DEPTH` once at initialization** (`1..=4` clamp, update config
///    docs + workspace duplicate-reader guard).
/// 5. **Benchmark gate:** compare `main` vs completion-poller-only vs batch-ring on both Vulkan
///    and Metal, gating on **CPU time per completed call** alongside p99 latency.
pub(crate) struct GpuCompletionPoller {
    device: Arc<wgpu::Device>,
    health: Arc<GpuHealth>,
    timeout: Duration,
    state: Arc<(Mutex<PollerState>, Condvar)>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

/// RAII registration keeping `GpuCompletionPoller` active while a `map_async` is in flight.
///
/// State transitions (`0 = idle`, `1 = active`, `2 = released`) are serialized under
/// `self.state`'s mutex so a synchronous `map_async` callback racing with `activate()` can
/// never underflow `PollerState::pending` or leave it permanently incremented.
pub(crate) struct PendingMapGuard {
    state: Arc<(Mutex<PollerState>, Condvar)>,
    phase: AtomicU8,
}

impl PendingMapGuard {
    const IDLE: u8 = 0;
    const ACTIVE: u8 = 1;
    const RELEASED: u8 = 2;

    fn new_inactive(state: Arc<(Mutex<PollerState>, Condvar)>) -> Arc<Self> {
        Arc::new(Self {
            state,
            phase: AtomicU8::new(Self::IDLE),
        })
    }

    /// Increment `pending` and wake the poller once `map_async` has been installed.
    /// If the callback already fired and called `release()` before activation, this is a no-op.
    pub(crate) fn activate(&self) {
        if self.phase.load(Ordering::Acquire) != Self::IDLE {
            return;
        }
        let (lock, cv) = &*self.state;
        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
        if self
            .phase
            .compare_exchange(Self::IDLE, Self::ACTIVE, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            st.pending = st.pending.saturating_add(1);
            st.generation = st.generation.wrapping_add(1);
            cv.notify_one();
        }
    }

    /// Decrement the pending count early (from the `map_async` callback OR on waiter timeout/loss).
    pub(crate) fn release(&self) {
        if self.phase.load(Ordering::Acquire) == Self::RELEASED {
            return;
        }
        let (lock, _cv) = &*self.state;
        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
        let prev = self.phase.swap(Self::RELEASED, Ordering::AcqRel);
        if prev == Self::ACTIVE {
            st.pending = st.pending.saturating_sub(1);
        }
    }
}

impl Drop for PendingMapGuard {
    fn drop(&mut self) {
        self.release();
    }
}

impl GpuCompletionPoller {
    pub(crate) fn try_new(
        device: Arc<wgpu::Device>,
        health: Arc<GpuHealth>,
        is_software: bool,
    ) -> Result<Arc<Self>, GpuError> {
        let timeout = if is_software {
            SOFTWARE_READBACK_TIMEOUT
        } else {
            HARDWARE_READBACK_TIMEOUT
        };
        let state = Arc::new((
            Mutex::new(PollerState {
                pending: 0,
                generation: 0,
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let worker_device = Arc::clone(&device);
        let worker_state = Arc::clone(&state);
        let worker = std::thread::Builder::new()
            .name("cogzilla-gpu-poller".into())
            .spawn(move || {
                let (lock, cv) = &*worker_state;
                let mut backoff = POLL_INITIAL_BACKOFF;
                let mut last_gen = 0u64;
                loop {
                    let should_poll = {
                        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                        while st.pending == 0 && !st.shutdown {
                            st = cv.wait(st).unwrap_or_else(|e| e.into_inner());
                            backoff = POLL_INITIAL_BACKOFF;
                        }
                        if st.shutdown {
                            break;
                        }
                        if st.generation != last_gen {
                            last_gen = st.generation;
                            backoff = POLL_INITIAL_BACKOFF;
                        }
                        st.pending > 0
                    };
                    if should_poll {
                        worker_device.poll(wgpu::Maintain::Poll);
                    }
                    let st = lock.lock().unwrap_or_else(|e| e.into_inner());
                    if st.shutdown {
                        break;
                    }
                    if st.pending > 0 && st.generation == last_gen {
                        let _ = cv.wait_timeout(st, backoff);
                        backoff = (backoff * 2).min(POLL_MAX_BACKOFF);
                    }
                }
            })
            .map_err(|e| {
                GpuError::DeviceError(format!("failed to spawn GPU completion poller thread: {e}"))
            })?;

        Ok(Arc::new(Self {
            device,
            health,
            timeout,
            state,
            worker: Mutex::new(Some(worker)),
        }))
    }

    #[inline]
    pub(crate) fn timeout(&self) -> Duration {
        self.timeout
    }

    /// Create an inactive guard to pass into a `map_async` callback; call `guard.activate()`
    /// immediately AFTER `slice.map_async(...)` so the first poll cannot race ahead of registration.
    pub(crate) fn prepare_pending(&self) -> Arc<PendingMapGuard> {
        PendingMapGuard::new_inactive(Arc::clone(&self.state))
    }

    /// Map `slice` for reading, driving progress via the shared completion poller with
    /// deadline + device-health checks.
    pub(crate) fn wait_map_async_with_timeout(
        &self,
        slice: &wgpu::BufferSlice<'_>,
        timeout: Duration,
    ) -> Result<(), GpuError> {
        self.health.check()?;
        let guard = self.prepare_pending();
        let cb_guard = Arc::clone(&guard);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            cb_guard.release();
            let _ = tx.send(res);
        });
        guard.activate();
        let res = Self::wait_map_rx(&rx, timeout, &self.health);
        // Always release on exit so a timed-out/lost waiter never leaves `pending > 0`
        // while the callback's Arc clone is still held by wgpu.
        guard.release();
        res
    }
}

/// Classified outcome of waiting on a `map_async` completion channel.
#[derive(Debug)]
pub(crate) enum MapWaitError {
    Timeout(Duration),
    Map(wgpu::BufferAsyncError),
    CallbackDropped,
    DeviceLost(GpuError),
}

impl MapWaitError {
    pub(crate) fn into_gpu_error(self) -> GpuError {
        match self {
            Self::Timeout(timeout) => {
                GpuError::BufferMap(format!("GPU staging readback timed out after {timeout:?}"))
            }
            Self::Map(e) => GpuError::BufferMap(e.to_string()),
            Self::CallbackDropped => {
                GpuError::BufferMap("GPU map_async callback dropped before completion".into())
            }
            Self::DeviceLost(e) => e,
        }
    }
}

impl GpuCompletionPoller {
    /// Wait on a `map_async` completion channel with deadline + device-health checks,
    /// returning a structured [`MapWaitError`] for telemetry classification.
    pub(crate) fn wait_map_rx_classified(
        rx: &mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
        timeout: Duration,
        health: &GpuHealth,
    ) -> Result<(), MapWaitError> {
        let deadline = Instant::now() + timeout;
        loop {
            health.check().map_err(MapWaitError::DeviceLost)?;
            match rx.try_recv() {
                Ok(Ok(())) => {
                    health.check().map_err(MapWaitError::DeviceLost)?;
                    return Ok(());
                }
                Ok(Err(e)) => {
                    health.check().map_err(MapWaitError::DeviceLost)?;
                    return Err(MapWaitError::Map(e));
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    health.check().map_err(MapWaitError::DeviceLost)?;
                    return Err(MapWaitError::CallbackDropped);
                }
                Err(mpsc::TryRecvError::Empty) => {}
            }
            let now = Instant::now();
            if now >= deadline {
                return Err(MapWaitError::Timeout(timeout));
            }
            let wait = (deadline - now).min(WAIT_HEALTH_SLICE);
            match rx.recv_timeout(wait) {
                Ok(Ok(())) => {
                    // Recheck health after wake so explicit device teardown racing with
                    // map completion cannot reach `get_mapped_range()` on a destroyed buffer.
                    health.check().map_err(MapWaitError::DeviceLost)?;
                    return Ok(());
                }
                Ok(Err(e)) => {
                    health.check().map_err(MapWaitError::DeviceLost)?;
                    return Err(MapWaitError::Map(e));
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    health.check().map_err(MapWaitError::DeviceLost)?;
                    return Err(MapWaitError::CallbackDropped);
                }
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
            }
        }
    }

    /// Wait on a `map_async` completion channel with deadline + device-health checks.
    pub(crate) fn wait_map_rx(
        rx: &mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
        timeout: Duration,
        health: &GpuHealth,
    ) -> Result<(), GpuError> {
        Self::wait_map_rx_classified(rx, timeout, health).map_err(MapWaitError::into_gpu_error)
    }

    /// Synchronously map `staging_buf[..byte_len]` for reading via the shared completion poller,
    /// invoke `f` on the mapped bytes, and unmap the buffer before returning.
    ///
    /// On timeout, device loss, or map error, the staging buffer is best-effort unmapped and
    /// replaced with a freshly allocated buffer so a still-running submission can never satisfy
    /// a subsequent request's `map_async` on the old buffer.
    pub(crate) fn readback_staging<R>(
        &self,
        staging_buf: &mut wgpu::Buffer,
        byte_len: u64,
        f: impl FnOnce(&[u8]) -> R,
    ) -> Result<R, GpuError> {
        let map_res = {
            let slice = staging_buf.slice(..byte_len);
            self.wait_map_async_with_timeout(&slice, self.timeout)
        };
        if let Err(e) = map_res {
            retire_staging_buffer(&self.device, staging_buf, &self.health);
            return Err(e);
        }
        // RAII unmap guard declared BEFORE `mapped` so Rust drops `BufferView` first and then
        // unconditionally unmaps `staging_buf` even if `f(&mapped)` panics/unwinds (#1666).
        let _unmap = UnmapGuard(staging_buf);
        let out = {
            let slice = staging_buf.slice(..byte_len);
            let mapped = slice.get_mapped_range();
            f(&mapped)
        };
        drop(_unmap);
        Ok(out)
    }
}

/// Best-effort unmap and replace a timed-out or failed staging buffer with a fresh allocation
/// of identical size/usage so an in-flight GPU submission can never satisfy a future request's
/// `map_async` on the retired buffer. If replacement allocation fails (OOM/device loss), the
/// old buffer is destroyed and the context is marked unhealthy so no future call can copy into
/// a destroyed handle.
pub(crate) fn retire_staging_buffer(
    device: &wgpu::Device,
    staging_buf: &mut wgpu::Buffer,
    health: &GpuHealth,
) {
    let size = staging_buf.size();
    let usage = staging_buf.usage();
    safe_unmap(device, staging_buf);
    if let Ok(fresh) = create_buffer_checked(
        device,
        &wgpu::BufferDescriptor {
            label: Some("cogzilla-staging-replacement"),
            size,
            usage,
            mapped_at_creation: false,
        },
    ) {
        *staging_buf = fresh;
    } else {
        staging_buf.destroy();
        health.mark_unhealthy("GPU staging buffer replacement allocation failed");
    }
}

impl Drop for GpuCompletionPoller {
    fn drop(&mut self) {
        {
            let (lock, cv) = &*self.state;
            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
            st.shutdown = true;
            cv.notify_all();
        }
        if let Some(handle) = self
            .worker
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            && handle.thread().id() != std::thread::current().id()
        {
            let _ = handle.join();
        }
    }
}

/// Unpack 4-byte-padded `IndexedU8` GPU output rows into tightly packed `dst_w * dst_h` bytes
/// (single-copy `to_vec()` when `dst_w % 4 == 0`).
pub(crate) fn unpack_indexed_u8(raw: &[u8], dst_w: usize, dst_h: usize, words_per_row: usize) -> Vec<u8> {
    if dst_w.is_multiple_of(4) {
        raw[..dst_w * dst_h].to_vec()
    } else {
        let row_bytes = words_per_row * 4;
        let mut out = Vec::with_capacity(dst_w * dst_h);
        for py in 0..dst_h {
            let start = py * row_bytes;
            out.extend_from_slice(&raw[start..start + dst_w]);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wait_map_rx_times_out_when_pending_through_deadline() {
        let health = GpuHealth::new();
        let (_tx, rx) = mpsc::channel();
        let start = Instant::now();
        let err = GpuCompletionPoller::wait_map_rx(&rx, Duration::from_millis(60), &health)
            .expect_err("pending map must time out");
        assert!(matches!(err, GpuError::BufferMap(_)), "got {err:?}");
        assert!(start.elapsed() >= Duration::from_millis(50));
    }

    #[test]
    fn wait_map_rx_fails_fast_on_device_loss_while_waiting() {
        let health = Arc::new(GpuHealth::new());
        let (_tx, rx) = mpsc::channel();
        let h = Arc::clone(&health);
        let killer = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(25));
            h.mark_unhealthy("simulated device loss");
        });
        let start = Instant::now();
        let err = GpuCompletionPoller::wait_map_rx(&rx, Duration::from_secs(5), &health)
            .expect_err("device loss must abort waiter");
        killer.join().unwrap();
        assert!(matches!(err, GpuError::DeviceLost(_)), "got {err:?}");
        assert!(
            start.elapsed() < Duration::from_secs(1),
            "device loss took too long to wake waiter: {:?}",
            start.elapsed()
        );
    }

    #[test]
    fn pending_map_guard_handles_late_callback_after_drop() {
        let state = Arc::new((
            Mutex::new(PollerState {
                pending: 0,
                generation: 0,
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let guard = PendingMapGuard::new_inactive(Arc::clone(&state));
        guard.activate();
        assert_eq!(state.0.lock().unwrap().pending, 1);
        let late_cb_guard = Arc::clone(&guard);
        // Simulate waiter timing out / cancelling and releasing the guard first.
        guard.release();
        assert_eq!(state.0.lock().unwrap().pending, 0);
        // Late callback fires afterwards and calls release() + drops: must stay at 0 without underflow.
        late_cb_guard.release();
        drop(late_cb_guard);
        drop(guard);
        assert_eq!(state.0.lock().unwrap().pending, 0);

        // Synchronous callback releasing before activate() must leave pending at 0.
        let sync_guard = PendingMapGuard::new_inactive(Arc::clone(&state));
        sync_guard.release();
        sync_guard.activate();
        assert_eq!(state.0.lock().unwrap().pending, 0);
    }

    #[test]
    fn wait_map_rx_classified_distinguishes_all_outcomes() {
        let health = GpuHealth::new();

        // Ok
        let (tx, rx) = mpsc::channel();
        tx.send(Ok(())).unwrap();
        assert!(
            GpuCompletionPoller::wait_map_rx_classified(&rx, Duration::from_millis(50), &health)
                .is_ok()
        );

        // Map error
        let (tx, rx) = mpsc::channel();
        tx.send(Err(wgpu::BufferAsyncError)).unwrap();
        let err =
            GpuCompletionPoller::wait_map_rx_classified(&rx, Duration::from_millis(50), &health)
                .expect_err("map error must fail");
        assert!(matches!(err, MapWaitError::Map(_)), "got {err:?}");

        // Callback dropped
        let (tx, rx) = mpsc::channel::<Result<(), wgpu::BufferAsyncError>>();
        drop(tx);
        let err =
            GpuCompletionPoller::wait_map_rx_classified(&rx, Duration::from_millis(50), &health)
                .expect_err("dropped callback must fail");
        assert!(matches!(err, MapWaitError::CallbackDropped), "got {err:?}");

        // Timeout
        let (_tx, rx) = mpsc::channel();
        let err =
            GpuCompletionPoller::wait_map_rx_classified(&rx, Duration::from_millis(20), &health)
                .expect_err("pending channel must time out");
        assert!(matches!(err, MapWaitError::Timeout(_)), "got {err:?}");

        // Device lost
        let lost_health = GpuHealth::new();
        lost_health.mark_unhealthy("simulated lost");
        let (tx, rx) = mpsc::channel();
        tx.send(Ok(())).unwrap();
        let err = GpuCompletionPoller::wait_map_rx_classified(
            &rx,
            Duration::from_millis(50),
            &lost_health,
        )
        .expect_err("unhealthy device must fail even with ready callback");
        assert!(matches!(err, MapWaitError::DeviceLost(_)), "got {err:?}");
    }

    fn staging_buffer_with_bytes(ctx: &crate::context::GpuContext, data: &[u8]) -> wgpu::Buffer {
        let len = data.len() as u64;
        let src = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("unmap-guard-test-src"),
            size: len,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let staging_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("unmap-guard-test-staging"),
            size: len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        ctx.queue.write_buffer(&src, 0, data);
        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("unmap-guard-test-copy"),
            });
        encoder.copy_buffer_to_buffer(&src, 0, &staging_buf, 0, len);
        ctx.queue.submit([encoder.finish()]);
        staging_buf
    }

    #[test]
    fn readback_staging_unmaps_buffer_on_callback_panic_1666() {
        let Some(ctx) = crate::context::test_gpu_context(
            "readback_staging_unmaps_buffer_on_callback_panic_1666",
        ) else {
            return;
        };
        let poller = ctx.poller();
        let expected = vec![0xA5u8; 64];
        let mut staging_buf = staging_buffer_with_bytes(&ctx, &expected);

        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = poller.readback_staging(&mut staging_buf, expected.len() as u64, |mapped| {
                assert_eq!(mapped, expected.as_slice());
                panic!("intentional readback callback panic (#1666)");
            });
        }));
        assert!(panicked.is_err(), "callback panic must unwind out of readback_staging");

        // If UnmapGuard failed to drop BufferView first and unmap `staging_buf` during unwind,
        // this immediate re-map on the same buffer would fail or poison the device.
        let reread = poller
            .readback_staging(&mut staging_buf, expected.len() as u64, |mapped| {
                mapped.to_vec()
            })
            .expect("staging_buf must be cleanly unmapped after callback panic");
        assert_eq!(reread, expected);
        ctx.check_healthy()
            .expect("UnmapGuard unwind must not trigger any wgpu validation error");
    }

    #[test]
    fn readback_staging_normal_and_early_error_unmap_without_double_unmap_1666() {
        let Some(ctx) = crate::context::test_gpu_context(
            "readback_staging_normal_and_early_error_unmap_without_double_unmap_1666",
        ) else {
            return;
        };
        let poller = ctx.poller();
        let expected = vec![0x5Au8; 64];
        let mut staging_buf = staging_buffer_with_bytes(&ctx, &expected);

        // Early error return from the user closure must still unmap cleanly once.
        let early: Result<Vec<u8>, &'static str> = poller
            .readback_staging(&mut staging_buf, expected.len() as u64, |mapped| {
                if mapped.first() == Some(&0x5A) {
                    return Err("early-return");
                }
                Ok(mapped.to_vec())
            })
            .expect("readback_staging itself must succeed");
        assert_eq!(early, Err("early-return"));

        // Two consecutive normal readbacks verify single unmap per call with no double-unmap.
        for _ in 0..2 {
            let reread = poller
                .readback_staging(&mut staging_buf, expected.len() as u64, |mapped| {
                    mapped.to_vec()
                })
                .expect("repeated readback must succeed cleanly");
            assert_eq!(reread, expected);
        }
        ctx.check_healthy()
            .expect("repeated readbacks must not trigger any wgpu validation error");
    }

    #[test]
    fn shrinkable_buffer_grow_and_shrink_invariants() {
        let mut buf = ShrinkableBuffer::new("init", 64);

        // No-op when target <= capacity (allocator must not be called).
        buf.grow_to(64, |_| panic!("must not allocate when already at capacity"))
            .unwrap();
        assert_eq!((*buf.get(), buf.capacity()), ("init", 64));

        // Failed grow leaves existing value and capacity intact.
        let err = buf
            .grow_to(256, |_| Err(GpuError::DeviceError("oom".into())))
            .expect_err("failed grow must propagate error");
        assert!(matches!(err, GpuError::DeviceError(_)));
        assert_eq!((*buf.get(), buf.capacity()), ("init", 64));

        // Successful grow commits value and capacity together.
        buf.grow_to(256, |cap| {
            assert_eq!(cap, 256);
            Ok("grown")
        })
        .unwrap();
        assert_eq!((*buf.get(), buf.capacity()), ("grown", 256));

        // Failed shrink is best-effort and preserves oversized value + capacity.
        assert!(!buf.shrink_to(64, |_| Err(GpuError::DeviceError("oom".into()))));
        assert_eq!((*buf.get(), buf.capacity()), ("grown", 256));

        // Successful shrink replaces value and resets capacity.
        assert!(buf.shrink_to(64, |cap| {
            assert_eq!(cap, 64);
            Ok("shrunk")
        }));
        assert_eq!((*buf.get(), buf.capacity()), ("shrunk", 64));

        // No-op shrink when already at or below retained cap.
        assert!(!buf.shrink_to(64, |_| panic!("must not shrink when <= retained")));
    }
}
