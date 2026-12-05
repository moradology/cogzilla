//! Hardware GPU backend (`wgpu`) for COG/Zarr tile, bbox, mosaic, and statistics acceleration.

mod bbox;
mod dem_terrain;
mod expr_translate;
mod init;
mod mosaic;
mod speckle_rgb;
mod stats;
mod tile;
#[cfg(test)]
mod tests;

pub use crate::gpu_types::*;
pub use init::InitSlot;
use std::hash::{BuildHasher as _, Hasher as _};
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use bytes::Bytes;

// Compile-time seam contract: pin that `GpuInstr` keeps the exact 4-field 16-byte layout
// mirrored by `gpu_types::GpuInstr` in non-GPU builds (the other three re-exports are shared
// directly from `cogzilla-raster` so they cannot drift).
const _: () = {
    let _assert_size: [u8; 16] = [0; std::mem::size_of::<GpuInstr>()];
    let _check_fields = |ins: GpuInstr| -> (u32, u32, f32, u32) {
        (ins.opcode, ins.imm_u32, ins.imm_f32, ins._pad)
    };
    let _ = _check_fields;
};
use cogzilla_gpu::{
    CoalescedJob, DispatchPolicy, DispatchReason, DispatchRequest, GpuCoalescer, GpuColormapMode,
    GpuContext, GpuError, GpuJpegEncoder, GpuMosaicCompositor, GpuMultiBandCache, GpuOp,
    GpuPixelOutput, GpuSlab, GpuSlabCache, GpuStatsReducer, GpuTemporalGrid, GpuTemporalReducer,
    GpuTileBatcher, GpuWeightedStatsReducer, JpegDctPipeline, OwnedCoordPlan, PolicyOverride,
    StatsPipeline,
};
use cogzilla_kernel::png_fast::{
    encode_filtered_png, encode_indexed_png, filter_sub_ga_row, filter_sub_u8_row,
};
use cogzilla_kernel::{
    BandSource, ColorFormula, ColormapName, CustomColormap, ExprProgram,
    LuptonParams, OutputFormat, ResampleMode, RgbStyle, SingleBandStyle, SpeckleAlgorithm,
    SpectralExpr, encode_rgba_tile,
};
#[cfg(test)]
use cogzilla_kernel::DemAlgorithm;

/// Cost-policy dispatch gate inputs shared by single-band and multi-band slab resolution.
#[derive(Debug, Clone, Copy)]
pub(super) struct PolicyGate {
    pub op: GpuOp,
    pub dst_pixels: usize,
    pub coord_upload_bytes: usize,
    pub readback_bytes: usize,
    pub active: usize,
}

/// Styled single-band output configuration (style, resolved 256-entry RGB LUT, and alpha-mask flag).
#[derive(Debug, Clone, Copy)]
pub(super) struct StyledOutput<'a> {
    pub style: &'a SingleBandStyle,
    pub rgb_lut: &'a [[u8; 3]; 256],
    pub return_mask: bool,
}

/// Styled DEM output configuration adding an optional post-OKLab `ColorFormula`.
#[derive(Debug, Clone, Copy)]
pub(super) struct StyledDemOutput<'a> {
    pub styled: StyledOutput<'a>,
    pub color_formula: Option<&'a ColorFormula>,
}

/// Multi-band expression source bundle `(cache_key, srcs, prog)`.
#[derive(Debug, Clone, Copy)]
pub(super) struct ExprBands<'a> {
    pub cache_key: Option<MultiBandSlabKey>,
    pub srcs: &'a [BandSource<'a>],
    pub prog: &'a ExprProgram,
}

/// Multi-band 3-expression RGB source bundle `(cache_key, unique_bands, srcs, progs)`.
#[derive(Debug, Clone, Copy)]
pub(super) struct ExprRgbBands<'a> {
    pub cache_key: Option<MultiBandSlabKey>,
    pub unique_bands: &'a [u16],
    pub srcs: &'a [BandSource<'a>],
    pub progs: &'a [ExprProgram; 3],
}

/// Resampling, histogram, and percentile parameters for fused GPU bbox statistics.
#[derive(Debug, Clone, Copy)]
pub(super) struct BboxStatsSpec<'a> {
    pub resample: ResampleMode,
    pub num_bins: usize,
    pub hist_range: Option<(f64, f64)>,
    pub percentiles: &'a [f64],
}

/// Speckle filter algorithm and optional post-filter spectral expression.
#[derive(Debug, Clone, Copy)]
pub(super) struct SpeckleFilterSpec {
    pub algorithm: SpeckleAlgorithm,
    pub post: Option<SpectralExpr>,
}

/// RGB style and optional fused `ColorFormula` / Lupton stretch parameters.
#[derive(Debug, Clone, Copy)]
pub(super) struct RgbRenderOpts<'a> {
    pub style: &'a RgbStyle,
    pub lupton: Option<&'a LuptonParams>,
    pub color_formula: Option<&'a ColorFormula>,
}

/// Lupton `asinh` RGB bbox output parameters.
#[derive(Debug, Clone, Copy)]
pub(super) struct LuptonRenderOpts<'a> {
    pub params: &'a LuptonParams,
    pub resample: ResampleMode,
    pub format: OutputFormat,
    pub color_formula: Option<&'a ColorFormula>,
    pub return_mask: bool,
}


/// Reason [`DispatchPolicy::decide`] declined GPU offload in favor of CPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum GpuPolicyDeclineReason {
    PolicyForcedCpu = 0,
    QueueBackpressure = 1,
    CpuFasterOrBelowMargin = 2,
}

impl GpuPolicyDeclineReason {
    pub const ALL: [Self; 3] = [
        Self::PolicyForcedCpu,
        Self::QueueBackpressure,
        Self::CpuFasterOrBelowMargin,
    ];

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PolicyForcedCpu => "policy_forced_cpu",
            Self::QueueBackpressure => "queue_backpressure",
            Self::CpuFasterOrBelowMargin => "cpu_faster_or_below_margin",
        }
    }

    #[inline]
    pub(crate) fn from_dispatch_reason(reason: DispatchReason) -> Option<Self> {
        match reason {
            DispatchReason::PolicyForcedCpu => Some(Self::PolicyForcedCpu),
            DispatchReason::QueueBackpressure => Some(Self::QueueBackpressure),
            DispatchReason::CpuFasterOrBelowMargin => Some(Self::CpuFasterOrBelowMargin),
            DispatchReason::PolicyForcedGpu
            | DispatchReason::GpuFasterByMargin
            | DispatchReason::SizeThresholdMet
            | DispatchReason::BelowSizeThreshold => None,
        }
    }
}

/// Classified reason a [`GpuBackend`] path fell back to CPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum GpuFallbackReason {
    Unhealthy = 0,
    BelowSizeThreshold = 1,
    Unsupported = 2,
    InvalidDimensions = 3,
    BufferMap = 4,
    DeviceLost = 5,
    DeviceError = 6,
    WorkerReplyClosed = 7,
    LockPoisoned = 8,
    QueueFull = 9,
    WorkerUnavailable = 10,
    Other = 11,
}

impl GpuFallbackReason {
    pub const ALL: [Self; 12] = [
        Self::Unhealthy,
        Self::BelowSizeThreshold,
        Self::Unsupported,
        Self::InvalidDimensions,
        Self::BufferMap,
        Self::DeviceLost,
        Self::DeviceError,
        Self::WorkerReplyClosed,
        Self::LockPoisoned,
        Self::QueueFull,
        Self::WorkerUnavailable,
        Self::Other,
    ];

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unhealthy => "unhealthy",
            Self::BelowSizeThreshold => "below_size_threshold",
            Self::Unsupported => "unsupported",
            Self::InvalidDimensions => "invalid_dimensions",
            Self::BufferMap => "buffer_map",
            Self::DeviceLost => "device_lost",
            Self::DeviceError => "device_error",
            Self::WorkerReplyClosed => "worker_reply_closed",
            Self::LockPoisoned => "lock_poisoned",
            Self::QueueFull => "queue_full",
            Self::WorkerUnavailable => "worker_unavailable",
            Self::Other => "other",
        }
    }

    #[inline]
    pub(crate) fn from_gpu_error(err: &GpuError) -> Self {
        match err {
            GpuError::InvalidDimensions(_) => Self::InvalidDimensions,
            GpuError::Unsupported(_) => Self::Unsupported,
            GpuError::BufferMap(msg) => {
                if msg == "coalescer queue full" {
                    Self::QueueFull
                } else if msg == "coalescer shut down" || msg == "coalescer worker exited" {
                    Self::WorkerUnavailable
                } else if msg.starts_with("coalescer reply dropped") {
                    Self::WorkerReplyClosed
                } else {
                    Self::BufferMap
                }
            }
            GpuError::DeviceLost(_) => Self::DeviceLost,
            GpuError::DeviceError(_) => Self::DeviceError,
            _ => Self::Other,
        }
    }
}

/// Lock-free snapshot of [`GpuBackend`] policy declines and classified fallback counts.
#[derive(Debug, Clone, Copy, Default)]
pub struct GpuFallbackSnapshot {
    pub policy_declines: [u64; 3],
    pub fallbacks: [u64; 12],
}

/// Optional GPU acceleration backend owned by `TileEngine` when built with `--features gpu`.
pub struct GpuBackend {
    pub ctx: GpuContext,
    pub policy: DispatchPolicy,
    pub slab_cache: GpuSlabCache,
    pub multi_slab_cache: GpuMultiBandCache,
    pub coalescer: GpuCoalescer,
    mosaic: Mutex<GpuMosaicCompositor>,
    batcher: Mutex<GpuTileBatcher>,
    jpeg: Mutex<GpuJpegEncoder>,
    stats: Mutex<GpuStatsReducer>,
    weighted_stats: Mutex<GpuWeightedStatsReducer>,
    temporal: Arc<Mutex<GpuTemporalReducer>>,
    in_flight: AtomicUsize,
    policy_declines: [AtomicU64; 3],
    fallbacks: [AtomicU64; 12],
}

impl std::fmt::Debug for GpuBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuBackend")
            .field("policy", &self.policy)
            .field("in_flight", &self.in_flight.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

impl GpuBackend {
    /// Whether `count` stacked input bands satisfies the GPU multi-band slab limit (`1..=8`).
    #[inline]
    pub(crate) fn supports_band_count(count: usize) -> bool {
        GpuEligibility::bands(count).is_ok()
    }

    /// Number of GPU tile/render operations currently executing.
    #[inline]
    pub fn in_flight(&self) -> usize {
        self.in_flight.load(Ordering::Relaxed)
    }

    /// Returns `true` while the underlying `wgpu` device has not suffered an uncaptured error
    /// or device-lost event. When `false`, all GPU render paths immediately return `None` to
    /// fall back to CPU.
    #[inline]
    pub fn is_healthy(&self) -> bool {
        self.ctx.is_healthy()
    }

    /// Lock-free snapshot of GPU policy decline and fallback counters for `/metrics`.
    pub fn fallback_snapshot(&self) -> GpuFallbackSnapshot {
        GpuFallbackSnapshot {
            policy_declines: std::array::from_fn(|i| self.policy_declines[i].load(Ordering::Relaxed)),
            fallbacks: std::array::from_fn(|i| self.fallbacks[i].load(Ordering::Relaxed)),
        }
    }

    #[inline]
    pub(super) fn record_fallback(&self, reason: GpuFallbackReason) {
        self.fallbacks[reason.index()].fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub(super) fn decide_gpu(&self, req: &DispatchRequest) -> bool {
        let decision = self.policy.decide(req);
        if !decision.use_gpu {
            if decision.reason == DispatchReason::BelowSizeThreshold {
                self.record_fallback(GpuFallbackReason::BelowSizeThreshold);
            } else if let Some(reason) =
                GpuPolicyDeclineReason::from_dispatch_reason(decision.reason)
            {
                self.policy_declines[reason.index()].fetch_add(1, Ordering::Relaxed);
            }
        }
        decision.use_gpu
    }

    /// Deterministic policy gate for operations whose GPU vs CPU outputs differ in
    /// representation (`Stats`, `WeightedStats`, `Jpeg`), delegated directly to
    /// [`DispatchPolicy::decide`] so cutoffs live in one place and stay independent of
    /// calibration and transient queue load.
    #[inline]
    pub(super) fn decide_deterministic_gpu(
        &self,
        op: GpuOp,
        dst_pixels: usize,
        batch_size: usize,
    ) -> bool {
        self.decide_gpu(&DispatchRequest {
            op,
            dst_pixels,
            upload_bytes: 0,
            readback_bytes: 0,
            batch_size,
            in_flight: 0,
        })
    }

    #[inline]
    pub(super) fn map_gpu_result<T>(&self, res: Result<T, GpuError>) -> Option<T> {
        match res {
            Ok(v) => Some(v),
            Err(e) => {
                self.record_fallback(GpuFallbackReason::from_gpu_error(&e));
                None
            }
        }
    }

    #[inline]
    pub(super) fn lock_or_fallback<'a, T>(
        &self,
        mutex: &'a Mutex<T>,
    ) -> Option<std::sync::MutexGuard<'a, T>> {
        match mutex.lock() {
            Ok(guard) => Some(guard),
            Err(_) => {
                self.record_fallback(GpuFallbackReason::LockPoisoned);
                None
            }
        }
    }
}

pub(crate) enum PreparedGpuBboxPost {
    RawF32,
    Rgba {
        dst_w: usize,
        dst_h: usize,
        format: OutputFormat,
        return_mask: bool,
    },
    StyledIndexed {
        dst_w: usize,
        dst_h: usize,
        rgb_lut: Box<[[u8; 3]; 256]>,
    },
}

/// Owned GPU bbox job prepared under CPU permits so the caller can drop CPU/heavy permits
/// before asynchronously awaiting the coalescer result.
pub(crate) struct PreparedGpuBboxJob {
    pub(super) job: CoalescedJob,
    pub(super) post: PreparedGpuBboxPost,
}

pub(crate) enum CompletedGpuBboxPost {
    RawF32,
    PreEncodedNpy,
    Rgba {
        dst_w: usize,
        dst_h: usize,
        format: OutputFormat,
        return_mask: bool,
    },
    StyledIndexed {
        dst_w: usize,
        dst_h: usize,
        rgb_lut: Box<[[u8; 3]; 256]>,
    },
    JpegCoeffs {
        dst_w: usize,
        dst_h: usize,
        quality: u8,
    },
}

/// Readback payload returned by [`GpuBackend::await_prepared_bbox_job`], ready for CPU encoding.
pub(crate) struct CompletedGpuBboxJob {
    pub(super) raw: Vec<u8>,
    pub(super) post: CompletedGpuBboxPost,
}

impl CompletedGpuBboxJob {
    #[inline]
    pub(crate) fn is_pre_encoded_npy(&self) -> bool {
        matches!(self.post, CompletedGpuBboxPost::PreEncodedNpy)
    }
}

struct PooledNpyEntry {
    buf: Vec<u8>,
    _lease: cogzilla_raster::WorkingMemoryLease,
    returned_at: std::time::Instant,
}

/// Process-wide reusable buffer pool for large (>= 64 MiB) direct-into-`.npy` allocations.
/// Each retained buffer is charged to the owning [`cogzilla_raster::WorkingMemoryBudget`] via a
/// `WorkingMemoryLease`, expires after 5 s idle, and uses LRU eviction so odd sizes never wedge
/// the pool or cause OOM in tight containers.
fn bulk_npy_pool() -> &'static Arc<std::sync::Mutex<Vec<PooledNpyEntry>>> {
    static POOL: std::sync::OnceLock<Arc<std::sync::Mutex<Vec<PooledNpyEntry>>>> =
        std::sync::OnceLock::new();
    POOL.get_or_init(|| Arc::new(std::sync::Mutex::new(Vec::new())))
}

fn bulk_npy_pool_max_cached() -> usize {
    static MAX_CACHED: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX_CACHED.get_or_init(|| {
        std::env::var("COGZILLA_BULK_BUF_POOL")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(2)
    })
}

const MAX_POOLED_NPY_TOTAL_BYTES: usize = 512 * 1024 * 1024;
const POOLED_NPY_IDLE_TTL: std::time::Duration = std::time::Duration::from_secs(5);

/// Immediately drop all idle pooled `.npy` buffers (releasing their `WorkingMemoryLease`s)
/// when an unrelated request encounters working-memory pressure. Returns bytes freed.
fn drain_bulk_npy_pool() -> usize {
    let mut freed = 0usize;
    if let Ok(mut pool) = bulk_npy_pool().lock() {
        for entry in pool.drain(..) {
            freed = freed.saturating_add(entry.buf.capacity());
        }
    }
    freed
}

fn bulk_npy_pool_reclaimer() -> &'static Arc<dyn Fn() -> usize + Send + Sync> {
    static RECLAIMER: std::sync::OnceLock<Arc<dyn Fn() -> usize + Send + Sync>> =
        std::sync::OnceLock::new();
    RECLAIMER.get_or_init(|| Arc::new(drain_bulk_npy_pool))
}

/// Wake the single lazy OS-thread reaper so idle pooled `.npy` buffers and their
/// `WorkingMemoryLease`s are released promptly after [`POOLED_NPY_IDLE_TTL`], regardless of
/// whether the response was dropped inside a Tokio runtime or on a plain OS thread.
fn notify_npy_pool_reaper() {
    static REAPER: std::sync::OnceLock<Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>> =
        std::sync::OnceLock::new();
    let signal = REAPER.get_or_init(|| {
        let pair = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
        let bg_pair = Arc::clone(&pair);
        let bg_pool = Arc::clone(bulk_npy_pool());
        let _ = std::thread::Builder::new()
            .name("cogzilla-npy-reaper".into())
            .spawn(move || {
                let (lock, cvar) = &*bg_pair;
                loop {
                    let next_wait = {
                        let mut g = match bg_pool.lock() {
                            Ok(g) => g,
                            Err(p) => p.into_inner(),
                        };
                        let now = std::time::Instant::now();
                        purge_expired_pool_entries(&mut g, now);
                        g.iter()
                            .map(|e| {
                                POOLED_NPY_IDLE_TTL
                                    .saturating_sub(now.saturating_duration_since(e.returned_at))
                            })
                            .min()
                    };
                    let mut pending = match lock.lock() {
                        Ok(g) => g,
                        Err(p) => p.into_inner(),
                    };
                    if *pending {
                        *pending = false;
                        continue;
                    }
                    match next_wait {
                        Some(dur) => {
                            let (guard, _) = cvar
                                .wait_timeout(
                                    pending,
                                    dur.max(std::time::Duration::from_millis(10)),
                                )
                                .unwrap_or_else(|e| e.into_inner());
                            drop(guard);
                        }
                        None => {
                            let guard = cvar.wait(pending).unwrap_or_else(|e| e.into_inner());
                            drop(guard);
                        }
                    }
                }
            });
        pair
    });
    if let Ok(mut pending) = signal.0.lock() {
        *pending = true;
        signal.1.notify_one();
    }
}

fn purge_expired_pool_entries(pool: &mut Vec<PooledNpyEntry>, now: std::time::Instant) {
    pool.retain(|e| now.saturating_duration_since(e.returned_at) < POOLED_NPY_IDLE_TTL);
}

fn checkout_bulk_npy_buf(out_len: usize) -> Vec<u8> {
    let popped = if bulk_npy_pool_max_cached() > 0
        && out_len >= 64 * 1024 * 1024
        && let Ok(mut pool) = bulk_npy_pool().lock()
    {
        let now = std::time::Instant::now();
        purge_expired_pool_entries(&mut pool, now);
        // Match within a bounded size class (+25% max slack) so a 64 MiB request never checks out
        // and retains a 256 MiB backing allocation.
        let max_cap = out_len.saturating_add(out_len / 4);
        pool.iter()
            .position(|e| e.buf.capacity() >= out_len && e.buf.capacity() <= max_cap)
            .map(|pos| pool.swap_remove(pos).buf)
    } else {
        None
    };
    // Resize outside the pool mutex so zero-filling never blocks other checkouts/returns.
    if let Some(mut buf) = popped {
        if buf.len() != out_len {
            buf.resize(out_len, 0);
        }
        return buf;
    }
    vec![0u8; out_len]
}

struct PooledNpyBytes {
    buf: Vec<u8>,
    pool: Arc<std::sync::Mutex<Vec<PooledNpyEntry>>>,
    working_mem: Arc<cogzilla_raster::WorkingMemoryBudget>,
    max_cached: usize,
}

impl AsRef<[u8]> for PooledNpyBytes {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        &self.buf
    }
}

impl Drop for PooledNpyBytes {
    fn drop(&mut self) {
        if self.max_cached == 0 {
            return;
        }
        let buf = std::mem::take(&mut self.buf);
        let cap = buf.capacity();
        // Only retain if within size bounds AND the working-memory budget can comfortably hold
        // the idle buffer (at most 1/4 of a finite budget) — charging its lease while pooled.
        let budget_limit = self.working_mem.limit_bytes();
        let fits_budget = budget_limit == u64::MAX || (cap as u64) <= budget_limit / 4;
        if !(64 * 1024 * 1024..=MAX_POOLED_NPY_TOTAL_BYTES).contains(&cap) || !fits_budget {
            return;
        }
        let Some(lease) = self.working_mem.try_acquire_optional(cap as u64) else {
            return;
        };
        if let Ok(mut pool) = self.pool.lock() {
            let now = std::time::Instant::now();
            purge_expired_pool_entries(&mut pool, now);
            // LRU eviction: drop oldest entries until count and total-byte caps fit.
            while pool.len() >= self.max_cached
                || pool
                    .iter()
                    .map(|e| e.buf.capacity())
                    .sum::<usize>()
                    .saturating_add(cap)
                    > MAX_POOLED_NPY_TOTAL_BYTES
            {
                if let Some((oldest_idx, _)) = pool
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, e)| e.returned_at)
                {
                    pool.swap_remove(oldest_idx);
                } else {
                    break;
                }
            }
            if pool.len() < self.max_cached
                && pool
                    .iter()
                    .map(|e| e.buf.capacity())
                    .sum::<usize>()
                    .saturating_add(cap)
                    <= MAX_POOLED_NPY_TOTAL_BYTES
            {
                pool.push(PooledNpyEntry {
                    buf,
                    _lease: lease,
                    returned_at: now,
                });
                drop(pool);
                self.working_mem
                    .register_reclaimer(Arc::clone(bulk_npy_pool_reclaimer()));
                notify_npy_pool_reaper();
            }
        }
    }
}

struct InFlightGuard<'a>(&'a AtomicUsize);
impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

fn map_resample(mode: ResampleMode) -> Option<GpuColormapMode> {
    match mode {
        ResampleMode::Nearest => Some(GpuColormapMode::Nearest),
        ResampleMode::Bilinear => Some(GpuColormapMode::Bilinear),
        ResampleMode::Cubic => Some(GpuColormapMode::Cubic),
        ResampleMode::Lanczos => Some(GpuColormapMode::Lanczos3),
        _ => None,
    }
}

/// Maximum post-overview GDAL kernel scale eligible for widened GPU shading (up to 24 taps per
/// axis for Lanczos3, fitting in the shader's precomputed 32-tap 1D horizontal weight buffer).
/// Larger shrink ratios stay on the CPU path.
const MAX_GPU_WIDEN_SCALE: f32 = cogzilla_gpu::MAX_GPU_WIDENED_SCALE;

/// Maximum stacked multi-band count supported by GPU slabs and expression/speckle shaders.
pub(super) const MAX_GPU_BANDS: usize = cogzilla_kernel::expr_vm::GPU_MAX_BANDS;
/// Minimum and maximum aligned scene counts supported by `mosaic.wgsl`.
pub(super) const MIN_GPU_MOSAIC_SCENES: usize = 2;
pub(super) const MAX_GPU_MOSAIC_SCENES: usize = 32;

/// Structured reason a request is ineligible for GPU offload before [`DispatchPolicy`] routing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum GpuEligibilityError {
    UnsupportedResample(ResampleMode),
    ScaleExceedsCap { scale_x: f32, scale_y: f32, max: f32 },
    KernelWidensFixedTap { scale_x: f32, scale_y: f32 },
    BandCountOutOfRange { count: usize, max: usize },
    MosaicScenesOutOfRange { count: usize, min: usize, max: usize },
    UnsupportedColorFormula,
    ExprFallback(GpuExprFallback),
}

/// Validated and translated inputs produced by [`GpuEligibility::check`].
#[derive(Debug, Default)]
pub(super) struct EligibleGpuInputs {
    pub(super) mode: Option<GpuColormapMode>,
    pub(super) formula: Option<cogzilla_gpu::GpuColorFormula>,
    pub(super) instrs: Option<Vec<cogzilla_gpu::GpuInstr>>,
}

/// Declarative GPU eligibility gate unifying hard shader caps and translation preconditions:
/// resample mode & widened (`<= 4.0`) vs fixed-tap scale caps, band count (`1..=8`), mosaic scene
/// count (`2..=32`), [`ColorFormula`] LUT+saturation compatibility, and expression VM compilation.
#[derive(Debug, Default)]
pub(super) struct GpuEligibility<'a> {
    pub(super) resample: Option<(ResampleMode, &'a BboxCoordSource<'a>, bool)>,
    pub(super) bands: Option<usize>,
    pub(super) color_formula: Option<&'a cogzilla_kernel::ColorFormula>,
    pub(super) expr: Option<&'a cogzilla_kernel::ExprProgram>,
}

impl<'a> GpuEligibility<'a> {
    pub(super) fn check(self) -> Result<EligibleGpuInputs, GpuEligibilityError> {
        let mut out = EligibleGpuInputs::default();

        if let Some((mode, coords, widened)) = self.resample {
            let gpu_mode =
                map_resample(mode).ok_or(GpuEligibilityError::UnsupportedResample(mode))?;
            if mode != ResampleMode::Nearest {
                let (sx, sy) = coords.scale();
                if widened {
                    let eff = cogzilla_kernel::render::gdal_kernel_scale(sx)
                        .max(cogzilla_kernel::render::gdal_kernel_scale(sy));
                    if eff > MAX_GPU_WIDEN_SCALE {
                        return Err(GpuEligibilityError::ScaleExceedsCap {
                            scale_x: sx,
                            scale_y: sy,
                            max: MAX_GPU_WIDEN_SCALE,
                        });
                    }
                } else if cogzilla_kernel::kernel_widens(mode, sx, sy) {
                    return Err(GpuEligibilityError::KernelWidensFixedTap {
                        scale_x: sx,
                        scale_y: sy,
                    });
                }
            }
            out.mode = Some(gpu_mode);
        }

        if let Some(count) = self.bands
            && (count == 0 || count > MAX_GPU_BANDS)
        {
            return Err(GpuEligibilityError::BandCountOutOfRange {
                count,
                max: MAX_GPU_BANDS,
            });
        }

        if let Some(cf) = self.color_formula {
            let (lut_opt, saturation) = cf
                .as_lut_then_saturation()
                .ok_or(GpuEligibilityError::UnsupportedColorFormula)?;
            let rgb_lut =
                lut_opt.map(|(r, g, b)| cogzilla_gpu::GpuColorFormula::pack_rgb_luts(r, g, b));
            out.formula = Some(cogzilla_gpu::GpuColorFormula {
                rgb_lut,
                saturation,
            });
        }

        if let Some(prog) = self.expr {
            let instrs = GpuBackend::compile_expr_to_gpu(prog)
                .map_err(GpuEligibilityError::ExprFallback)?;
            out.instrs = Some(instrs);
        }

        Ok(out)
    }

    #[inline]
    pub(super) fn resample_widened(
        mode: ResampleMode,
        coords: &'a BboxCoordSource<'a>,
    ) -> Result<GpuColormapMode, GpuEligibilityError> {
        Self {
            resample: Some((mode, coords, true)),
            ..Self::default()
        }
        .check()
        .and_then(|ok| ok.mode.ok_or(GpuEligibilityError::UnsupportedResample(mode)))
    }

    #[inline]
    pub(super) fn resample_fixed(
        mode: ResampleMode,
        coords: &'a BboxCoordSource<'a>,
    ) -> Result<GpuColormapMode, GpuEligibilityError> {
        Self {
            resample: Some((mode, coords, false)),
            ..Self::default()
        }
        .check()
        .and_then(|ok| ok.mode.ok_or(GpuEligibilityError::UnsupportedResample(mode)))
    }

    #[inline]
    pub(super) fn bands(count: usize) -> Result<(), GpuEligibilityError> {
        Self {
            bands: Some(count),
            ..Self::default()
        }
        .check()
        .map(|_| ())
    }

    #[inline]
    pub(super) fn mosaic_scenes(count: usize) -> Result<(), GpuEligibilityError> {
        if !(MIN_GPU_MOSAIC_SCENES..=MAX_GPU_MOSAIC_SCENES).contains(&count) {
            return Err(GpuEligibilityError::MosaicScenesOutOfRange {
                count,
                min: MIN_GPU_MOSAIC_SCENES,
                max: MAX_GPU_MOSAIC_SCENES,
            });
        }
        Ok(())
    }

    #[inline]
    pub(super) fn color_formula(
        cf: Option<&'a cogzilla_kernel::ColorFormula>,
    ) -> Result<cogzilla_gpu::GpuColorFormula, GpuEligibilityError> {
        match cf {
            None => Ok(cogzilla_gpu::GpuColorFormula {
                rgb_lut: None,
                saturation: None,
            }),
            Some(formula) => Self {
                color_formula: Some(formula),
                ..Self::default()
            }
            .check()
            .and_then(|ok| ok.formula.ok_or(GpuEligibilityError::UnsupportedColorFormula)),
        }
    }

    #[inline]
    pub(super) fn expr(
        prog: &'a cogzilla_kernel::ExprProgram,
    ) -> Result<Vec<cogzilla_gpu::GpuInstr>, GpuEligibilityError> {
        Self {
            expr: Some(prog),
            ..Self::default()
        }
        .check()
        .and_then(|ok| {
            ok.instrs
                .ok_or(GpuEligibilityError::ExprFallback(GpuExprFallback::EmptyProgram))
        })
    }
}

fn is_rgba_format(format: OutputFormat) -> bool {
    matches!(
        format,
        OutputFormat::Png
            | OutputFormat::Webp { .. }
            | OutputFormat::Jpeg { .. }
            | OutputFormat::RawRgba
    )
}

/// True iff the 256-entry colormap LUT can be emitted via `IndexedU8` (`max(1, floor(t * 255))`).
/// - Grayscale routes through `Rgba8` (CPU emits unmerged L/LA PNG).
/// - When `nodata_merged == 1` (including qualitative colormaps like `accent`), `max(1, v)` is
///   bit-for-bit identical to CPU `nodata_index(v, 1)`.
/// - When `nodata_merged > 1`, `max(1, v)` differs by `-1` bin for `1 <= v < nodata_merged`;
///   allow smooth ramps (`Viridis`, `Plasma`, `Terrain`, `Ndvi`) where adjacent bins differ
///   slightly, and route discrete palettes with a sharp jump before `nodata_merged` through
///   `Rgba8` to prevent class-boundary color shifts (#1684).
fn lut_supports_indexed_u8(rgb: &[[u8; 3]; 256]) -> bool {
    let is_grayscale = rgb.iter().all(|c| c[0] == c[1] && c[1] == c[2]);
    if is_grayscale {
        return false;
    }
    let nodata_merged = cogzilla_kernel::colormap::build_nodata_plte(rgb).1;
    if nodata_merged == 1 {
        return true;
    }
    !rgb[..usize::from(nodata_merged)].windows(2).any(|w| {
        w[0][0]
            .abs_diff(w[1][0])
            .max(w[0][1].abs_diff(w[1][1]))
            .max(w[0][2].abs_diff(w[1][2]))
            > 8
    })
}

fn styled_pixel_output(
    format: OutputFormat,
    return_mask: bool,
    force_rgba: bool,
) -> Option<GpuPixelOutput> {
    match format {
        OutputFormat::Png if return_mask && !force_rgba => Some(GpuPixelOutput::IndexedU8),
        OutputFormat::Png
        | OutputFormat::Webp { .. }
        | OutputFormat::Jpeg { .. }
        | OutputFormat::RawRgba => Some(GpuPixelOutput::Rgba8),
        _ => None,
    }
}

fn styled_pixel_output_for_lut(
    format: OutputFormat,
    return_mask: bool,
    force_rgba: bool,
    rgb: &[[u8; 3]; 256],
) -> Option<GpuPixelOutput> {
    styled_pixel_output(format, return_mask, force_rgba || !lut_supports_indexed_u8(rgb))
}

fn build_plte_nodata(rgb: &[[u8; 3]; 256]) -> [u8; 768] {
    cogzilla_kernel::colormap::build_nodata_plte(rgb).0
}

fn encode_indexed_u8_png(idx_bytes: &[u8], width: u32, height: u32, rgb: &[[u8; 3]; 256]) -> Bytes {
    let w = width as usize;
    let h = height as usize;
    let plte = build_plte_nodata(rgb);
    if rgb.iter().all(|c| c[0] == c[1] && c[1] == c[2]) {
        // Grayscale LUT: emit PNG L (color_type=0) when opaque or LA (color_type=4) when any
        // nodata pixel is present, matching CPU/TiTiler's L/LA PNG mode instead of palette `P`.
        let all_opaque = !idx_bytes.contains(&0);
        if all_opaque {
            let mut row_l = vec![0u8; w];
            let mut filtered = vec![0u8; h * (1 + w)];
            for py in 0..h {
                let src_row = &idx_bytes[py * w..(py + 1) * w];
                for (px, &idx) in src_row.iter().enumerate() {
                    row_l[px] = plte[idx as usize * 3];
                }
                let dst_row = &mut filtered[py * (1 + w)..(py + 1) * (1 + w)];
                filter_sub_u8_row(&row_l, dst_row);
            }
            return encode_filtered_png(width, height, 0, &filtered);
        }
        let mut row_ga = vec![0u8; w * 2];
        let mut filtered = vec![0u8; h * (1 + w * 2)];
        for py in 0..h {
            let src_row = &idx_bytes[py * w..(py + 1) * w];
            for (px, &idx) in src_row.iter().enumerate() {
                if idx == 0 {
                    row_ga[px * 2] = 0;
                    row_ga[px * 2 + 1] = 0;
                } else {
                    row_ga[px * 2] = plte[idx as usize * 3];
                    row_ga[px * 2 + 1] = 255;
                }
            }
            let dst_row = &mut filtered[py * (1 + w * 2)..(py + 1) * (1 + w * 2)];
            filter_sub_ga_row(&row_ga, dst_row);
        }
        return encode_filtered_png(width, height, 4, &filtered);
    }
    let mut filtered = vec![0u8; h * (1 + w)];
    for py in 0..h {
        let src_row = &idx_bytes[py * w..(py + 1) * w];
        let dst_row = &mut filtered[py * (1 + w)..(py + 1) * (1 + w)];
        filter_sub_u8_row(src_row, dst_row);
    }
    let trns = [0u8];
    encode_indexed_png(width, height, &plte, Some(&trns), &filtered)
}


fn to_owned_plan(coords: BboxCoordSource<'_>, bc: f32, br: f32) -> OwnedCoordPlan {
    match coords {
        BboxCoordSource::Separable { u, v } => OwnedCoordPlan::Separable1D {
            u: u.iter().map(|&x| x - bc).collect(),
            v: v.iter().map(|&y| y - br).collect(),
        },
        BboxCoordSource::Grid2D {
            dst_w,
            dst_h,
            grid_u,
            grid_v,
        } => {
            let mut gu = [0.0f32; 289];
            let mut gv = [0.0f32; 289];
            for i in 0..289 {
                gu[i] = grid_u[i] - bc;
                gv[i] = grid_v[i] - br;
            }
            OwnedCoordPlan::Grid2D {
                dst_w,
                dst_h,
                grid_u: gu,
                grid_v: gv,
            }
        }
        BboxCoordSource::Exact2D {
            dst_w,
            dst_h,
            u_map,
            v_map,
        } => {
            let n = dst_w * dst_h;
            let shift_slice = |src: &[f32], delta: f32| -> Vec<f32> {
                if delta == 0.0 {
                    return src.to_vec();
                }
                let mut out = vec![0.0f32; src.len()];
                if src.len() >= 256 * 256 {
                    let threads = std::thread::available_parallelism()
                        .map(|p| p.get().clamp(2, 8))
                        .unwrap_or(4);
                    let chunk = src.len().div_ceil(threads);
                    std::thread::scope(|s| {
                        for (dst_c, src_c) in out.chunks_mut(chunk).zip(src.chunks(chunk)) {
                            s.spawn(move || {
                                for (d, &v) in dst_c.iter_mut().zip(src_c.iter()) {
                                    *d = v - delta;
                                }
                            });
                        }
                    });
                } else {
                    for (d, &v) in out.iter_mut().zip(src.iter()) {
                        *d = v - delta;
                    }
                }
                out
            };
            let (u, v) = if n >= 256 * 256 {
                std::thread::scope(|s| {
                    let hu = s.spawn(|| shift_slice(&u_map[..n], bc));
                    let v = shift_slice(&v_map[..n], br);
                    (hu.join().unwrap_or_else(|_| shift_slice(&u_map[..n], bc)), v)
                })
            } else {
                (shift_slice(&u_map[..n], bc), shift_slice(&v_map[..n], br))
            };
            OwnedCoordPlan::Exact2D { dst_w, dst_h, u, v }
        }
        BboxCoordSource::SeparableMasked { u, v, mask_bits } => {
            let dst_w = u.len();
            let dst_h = v.len();
            let need = (dst_w * dst_h).div_ceil(32);
            let mut uv_packed = Vec::with_capacity(dst_w + dst_h);
            uv_packed.extend(u.iter().map(|&x| x - bc));
            uv_packed.extend(v.iter().map(|&y| y - br));
            OwnedCoordPlan::SeparableMasked {
                dst_w,
                dst_h,
                uv_packed,
                mask_bits: mask_bits[..need].to_vec(),
            }
        }
        BboxCoordSource::Grid2DMasked {
            dst_w,
            dst_h,
            grid_u,
            grid_v,
            mask_bits,
        } => {
            let need = (dst_w * dst_h).div_ceil(32);
            let mut uv_packed = Vec::with_capacity(578);
            uv_packed.extend(grid_u.iter().map(|&x| x - bc));
            uv_packed.extend(grid_v.iter().map(|&y| y - br));
            OwnedCoordPlan::Grid2DMasked {
                dst_w,
                dst_h,
                uv_packed,
                mask_bits: mask_bits[..need].to_vec(),
            }
        }
    }
}

#[inline]
fn zarr_hash_state() -> ahash::RandomState {
    ahash::RandomState::with_seeds(
        0x517c_c1b7_2722_0a95,
        0x9e37_79b9_7f4a_7c15,
        0xbf58_476d_1ce4_e5b9,
        0x94d0_49bb_1331_11eb,
    )
}

#[inline]
fn canonical_f32_bits(v: f32) -> u32 {
    if v.is_nan() {
        f32::NAN.to_bits()
    } else if v == 0.0 {
        0.0f32.to_bits()
    } else {
        v.to_bits()
    }
}

#[inline]
fn canonical_f64_bits(v: f64) -> u64 {
    if v.is_nan() {
        f64::NAN.to_bits()
    } else if v == 0.0 {
        0.0f64.to_bits()
    } else {
        v.to_bits()
    }
}

fn hash_band_overrides(h: &mut impl std::hash::Hasher, src: &BandSource<'_>) {
    if let Some(nd) = src.nodata_override() {
        h.write_u8(1);
        h.write_u64(canonical_f64_bits(nd));
    } else {
        h.write_u8(0);
    }
    if let Some((sc, off)) = src.scale_offset() {
        h.write_u8(1);
        h.write_u32(canonical_f32_bits(sc));
        h.write_u32(canonical_f32_bits(off));
    } else {
        h.write_u8(0);
    }
}

fn fold_cog_overrides(cog_id: u64, srcs: &[&BandSource<'_>]) -> u64 {
    if srcs
        .iter()
        .all(|s| s.nodata_override().is_none() && s.scale_offset().is_none())
    {
        return cog_id;
    }
    let mut h = zarr_hash_state().build_hasher();
    h.write_u64(0x434F_475F_4F56_5231);
    h.write_u64(cog_id);
    h.write_usize(srcs.len());
    for s in srcs {
        hash_band_overrides(&mut h, s);
    }
    h.finish()
}

#[cfg(feature = "zarr")]
fn zarr_dataset_id(zarr: &ZarrGpuSourceKey<'_>, srcs: &[&BandSource<'_>]) -> u64 {
    let mut h = zarr_hash_state().build_hasher();
    h.write_u64(0x5A41_5252_5F4B_4559);
    h.write_usize(zarr.store_url.len());
    h.write(zarr.store_url.as_bytes());
    h.write_usize(zarr.store_validator.len());
    h.write(zarr.store_validator.as_bytes());
    h.write_usize(zarr.array_path.len());
    h.write(zarr.array_path.as_bytes());
    h.write_u32(zarr.lon_wrap_shift);
    if let Some(nd) = zarr.nodata_override {
        h.write_u8(1);
        h.write_u64(canonical_f64_bits(nd));
    } else {
        h.write_u8(0);
    }
    h.write_usize(zarr.pinned_slices.len());
    for &(axis, idx) in zarr.pinned_slices {
        h.write_usize(axis);
        h.write_u64(idx);
    }
    if let Some(axis) = zarr.temporal_axis {
        h.write_u8(1);
        h.write_usize(axis);
    } else {
        h.write_u8(0);
    }
    if let Some(op) = zarr.temporal_op {
        h.write_u8(1);
        h.write(op.as_str().as_bytes());
    } else {
        h.write_u8(0);
    }
    if let Some(params) = zarr.temporal_params {
        h.write_u8(1);
        if let Some(t) = params.threshold {
            h.write_u8(1);
            h.write_u64(canonical_f64_bits(t));
        } else {
            h.write_u8(0);
        }
        h.write_usize(params.max_theil_sen_slices);
        if let Some(omega) = params.harmonic_omega {
            h.write_u8(1);
            h.write_u64(canonical_f64_bits(omega));
        } else {
            h.write_u8(0);
        }
    } else {
        h.write_u8(0);
    }
    h.write_u8(u8::from(zarr.unscale));
    h.write_usize(zarr.temporal_slices.len());
    for sl in zarr.temporal_slices {
        h.write_usize(sl.slice_idx);
        h.write_u64(canonical_f64_bits(sl.t_val));
        h.write_u8(u8::from(sl.is_last));
    }
    h.write_usize(srcs.len());
    for s in srcs {
        hash_band_overrides(&mut h, s);
    }
    h.finish()
}

fn source_slab_key(
    cog_id: u64,
    ifd_idx: usize,
    decode_mask: DecodeMask,
    band0: u16,
    src: &BandSource<'_>,
) -> Option<SlabKey> {
    GpuBackend::cog_slab_key(cog_id, ifd_idx, decode_mask, band0, src)
}


#[cfg(test)]
struct TestGpuBackend {
    gpu: Arc<GpuBackend>,
    // Hold either a shared read guard (for normal parallel parity tests) or an exclusive
    // write guard (for tests that clear/assert on process-global `slab_cache` /
    // `multi_slab_cache` state) for the full lifetime of the test handle.
    _read: Option<tokio::sync::RwLockReadGuard<'static, ()>>,
    _write: Option<tokio::sync::RwLockWriteGuard<'static, ()>>,
}

#[cfg(test)]
impl std::ops::Deref for TestGpuBackend {
    type Target = GpuBackend;

    fn deref(&self) -> &Self::Target {
        &self.gpu
    }
}

/// Longest a caller that needs a GPU answer now waits for initialization before using CPU.
pub const DEFAULT_GPU_INIT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);

/// The one worker that runs every GPU init in this process, one at a time. A child forked
/// (e.g. by Python `os.fork`) gets a fresh worker: the parent's thread did not survive the fork,
/// and its lock may have been held, so the inherited one is left untouched.
fn gpu_init_worker() -> &'static init::InitWorker {
    static WORKER: cogzilla_io::fork_safe::ForkSafeStatic<init::InitWorker> =
        cogzilla_io::fork_safe::ForkSafeStatic::new();
    WORKER.get_or_init(|| init::InitWorker::new(DEFAULT_GPU_INIT_TIMEOUT))
}

/// A context's GPU backend: empty while the background init runs (or when there is no GPU),
/// set once when it finishes. Clones share the slot.
pub type GpuSlot = InitSlot<Arc<GpuBackend>>;

impl GpuBackend {
    #[cfg(test)]
    fn try_init_test_fresh(slab_cache_bytes: usize) -> Option<Arc<Self>> {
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

    #[cfg(test)]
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

    #[cfg(test)]
    fn shared_cache_lock() -> &'static tokio::sync::RwLock<()> {
        static GPU_SLAB_CACHE_TEST_LOCK: std::sync::OnceLock<tokio::sync::RwLock<()>> =
            std::sync::OnceLock::new();
        GPU_SLAB_CACHE_TEST_LOCK.get_or_init(|| tokio::sync::RwLock::new(()))
    }

    #[cfg(test)]
    fn try_init_test(slab_cache_bytes: usize) -> Option<TestGpuBackend> {
        Self::try_init_always(slab_cache_bytes)
    }

    #[cfg(test)]
    async fn try_init_test_async(slab_cache_bytes: usize) -> Option<TestGpuBackend> {
        Self::try_init_always_async(slab_cache_bytes).await
    }

    #[cfg(test)]
    fn try_init_always_fresh(slab_cache_bytes: usize) -> Option<Arc<Self>> {
        let mut backend = Arc::try_unwrap(Self::try_init_test_fresh(slab_cache_bytes)?).ok()?;
        backend.policy.override_mode = PolicyOverride::Always;
        Some(Arc::new(backend))
    }

    #[cfg(test)]
    fn try_init_always(slab_cache_bytes: usize) -> Option<TestGpuBackend> {
        let gpu = Self::shared_always_backend(slab_cache_bytes)?;
        let guard = Self::shared_cache_lock().blocking_read();
        Some(TestGpuBackend {
            gpu,
            _read: Some(guard),
            _write: None,
        })
    }

    #[cfg(test)]
    async fn try_init_always_async(slab_cache_bytes: usize) -> Option<TestGpuBackend> {
        let gpu = Self::shared_always_backend(slab_cache_bytes)?;
        let guard = Self::shared_cache_lock().read().await;
        Some(TestGpuBackend {
            gpu,
            _read: Some(guard),
            _write: None,
        })
    }

    #[cfg(test)]
    fn try_init_test_exclusive(slab_cache_bytes: usize) -> Option<TestGpuBackend> {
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

    #[cfg(test)]
    async fn try_init_always_exclusive_async(slab_cache_bytes: usize) -> Option<TestGpuBackend> {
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

    /// Initialize GPU context + calibrated `DispatchPolicy` if a hardware GPU is available and
    /// `COGZILLA_GPU_POLICY != never`, waiting for the answer.
    ///
    /// Waits while inits make progress and gives up once the 10 s init timeout passes
    /// without any; returns `None` at once when the init in flight has stalled that long, so a
    /// wedged driver costs CPU fallback, not a hang. Prefer [`Self::init_in_background`] where
    /// the caller can start on CPU: it does not wait and never discards a slow init.
    pub fn try_init(slab_cache_bytes: usize) -> Option<Arc<Self>> {
        if PolicyOverride::from_env() == PolicyOverride::Never {
            return None;
        }
        gpu_init_worker().run_with_timeout(DEFAULT_GPU_INIT_TIMEOUT, Self::init_job(slab_cache_bytes))
    }

    /// Queue GPU init and return at once. The returned slot is empty until init finishes, then
    /// holds the backend (or stays empty when there is no GPU); nothing is discarded for being
    /// slow.
    pub fn init_in_background(slab_cache_bytes: usize) -> GpuSlot {
        if PolicyOverride::from_env() == PolicyOverride::Never {
            return GpuSlot::none();
        }
        gpu_init_worker().start(Self::init_job(slab_cache_bytes))
    }

    /// Device creation runs on the shared GPU init thread, one at a time (concurrent Vulkan
    /// device creation can deadlock the NVIDIA driver, #2018). Calibration and pipeline builds,
    /// most of the init time, then finish on their own thread, as they did before, so the next
    /// device can start and inits finish as fast as when each engine had its own init thread.
    fn init_job(slab_cache_bytes: usize) -> impl FnOnce(init::Fill<Arc<Self>>) + Send + 'static {
        move |fill| {
            let ctx = match gpu_init_worker().with_device_lifecycle(GpuContext::new_default) {
                Ok(c) => c,
                Err(e) => {
                    tracing::info!("GPU backend disabled (no hardware adapter): {e}");
                    return;
                }
            };
            let finish = move || fill.set(Some(Self::from_context(ctx, slab_cache_bytes)));
            if let Err(e) = std::thread::Builder::new()
                .name("cogzilla-gpu-init-pipelines".into())
                .spawn(finish)
            {
                tracing::warn!("failed to spawn GPU init thread ({e}); falling back to CPU");
            }
        }
    }

    fn from_context(ctx: GpuContext, slab_cache_bytes: usize) -> Arc<Self> {
        let mut policy = DispatchPolicy::calibrate(&ctx);
        // `GpuCoalescer` packs up to 32 concurrent jobs per batch asynchronously (without
        // blocking Tokio worker threads), so allow up to 128 coalesced batches (4,096 concurrent
        // requests) before shedding load to synchronous CPU fallback.
        policy.max_in_flight = 128;
        tracing::info!(
            adapter = %ctx.info.name,
            backend = ?ctx.info.backend,
            index = ctx.info.index,
            unified_memory = ctx.info.unified_memory,
            floor_us = policy.profile.dispatch_floor_us,
            upload_gb_s = policy.profile.upload_gb_s,
            readback_gb_s = policy.profile.readback_gb_s,
            override_mode = ?policy.override_mode,
            "cogzilla GPU backend initialized"
        );
        let coalesce_us = if ctx.info.unified_memory { 400 } else { 250 };
        let jpeg_pipeline = Arc::new(JpegDctPipeline::new(&ctx.device));
        let stats_pipeline = Arc::new(StatsPipeline::new(&ctx.device));
        let coalescer = GpuCoalescer::with_shared_pipelines(
            &ctx,
            32,
            coalesce_us,
            Arc::clone(&jpeg_pipeline),
            Arc::clone(&stats_pipeline),
        );
        let mosaic = Mutex::new(GpuMosaicCompositor::new(&ctx));
        let batcher = Mutex::new(GpuTileBatcher::new(&ctx));
        let jpeg = Mutex::new(GpuJpegEncoder::with_pipeline(&ctx, jpeg_pipeline));
        let stats = Mutex::new(GpuStatsReducer::with_pipeline(&ctx, stats_pipeline));
        let weighted_stats = Mutex::new(GpuWeightedStatsReducer::new(&ctx));
        let temporal = Arc::new(Mutex::new(GpuTemporalReducer::new(&ctx)));
        Arc::new(Self {
            ctx,
            policy,
            slab_cache: GpuSlabCache::new(slab_cache_bytes),
            multi_slab_cache: GpuMultiBandCache::new(slab_cache_bytes),
            coalescer,
            mosaic,
            batcher,
            jpeg,
            stats,
            weighted_stats,
            temporal,
            in_flight: AtomicUsize::new(0),
            policy_declines: std::array::from_fn(|_| AtomicU64::new(0)),
            fallbacks: std::array::from_fn(|_| AtomicU64::new(0)),
        })
    }

    /// Force GPU dispatch regardless of heuristic crossover thresholds (useful for parity tests).
    pub fn set_policy_always(&mut self) {
        self.policy.override_mode = PolicyOverride::Always;
    }

    /// Build a cache key for a single-COG `GpuSlab` (folding any `scale_offset` / `nodata_override`
    /// into `dataset_id` and preserving full 32-bit `tx0`/`ty0`/`grid_w`/`grid_h`).
    pub(crate) fn cog_slab_key(
        cog_id: u64,
        ifd_idx: usize,
        decode_mask: DecodeMask,
        band0: u16,
        src: &BandSource<'_>,
    ) -> Option<SlabKey> {
        if src.grid_w() == 0 || src.grid_h() == 0 || ifd_idx > u16::MAX as usize {
            return None;
        }
        Some(SlabKey {
            domain: SlabKey::DOMAIN_COG,
            dataset_id: fold_cog_overrides(cog_id, &[src]),
            ifd_idx: ifd_idx as u16,
            decode_mask,
            band: band0,
            tx: src.tx0(),
            ty: src.ty0(),
            grid_w: src.grid_w(),
            grid_h: src.grid_h(),
        })
    }

    /// Build a collision-free cache key for a Zarr `GpuSlab` keyed on store URL, validator,
    /// array path, slice selection, `lon_wrap_shift`, `scale_offset`, `nodata_override`, and
    /// full 32-bit chunk window.
    #[cfg(feature = "zarr")]
    pub(crate) fn zarr_slab_key(
        zarr: &ZarrGpuSourceKey<'_>,
        band0: u16,
        src: &BandSource<'_>,
    ) -> Option<SlabKey> {
        if src.grid_w() == 0 || src.grid_h() == 0 {
            return None;
        }
        Some(SlabKey {
            domain: SlabKey::DOMAIN_ZARR,
            dataset_id: zarr_dataset_id(zarr, &[src]),
            ifd_idx: 0,
            decode_mask: DecodeMask::Apply,
            band: band0,
            tx: src.tx0(),
            ty: src.ty0(),
            grid_w: src.grid_w(),
            grid_h: src.grid_h(),
        })
    }

    /// Resolve `(Arc<GpuSlab>, base_col, base_row)` for either a single-block flat `f32` source
    /// (zero-copy upload with edge-chunk `(valid_w, valid_h)` clamping) or a stitched multi-block
    /// / `U8` / `U16` neighborhood.
    fn resolve_source_slab(
        &self,
        key: Option<SlabKey>,
        warm: Option<Arc<GpuSlab>>,
        src: &BandSource<'_>,
    ) -> Option<(Arc<GpuSlab>, u32, u32)> {
        if !self.ctx.is_healthy() {
            self.record_fallback(GpuFallbackReason::Unhealthy);
            return None;
        }
        if let Some((slice, base_col, base_row, stride)) = src.single_block_flat() {
            let blk = src.blocks().first().and_then(|b| *b)?;
            let max_w = (src.ifd_w().max(0) as u32).saturating_sub(base_col);
            let max_h = (src.ifd_h().max(0) as u32).saturating_sub(base_row);
            let width = blk.width.min(stride as u32).min(max_w);
            let height = blk.height.min((slice.len() / stride) as u32).min(max_h);
            if width == 0 || height == 0 {
                return None;
            }
            let slab = match warm {
                Some(s) => s,
                None => {
                    if let Some(k) = key {
                        self.map_gpu_result(self.slab_cache.get_or_upload(
                            k,
                            slice,
                            width,
                            height,
                            stride as u32,
                            &self.ctx.device,
                        ))?
                    } else {
                        Arc::new(self.map_gpu_result(GpuSlab::upload(
                            &self.ctx.device,
                            slice,
                            width,
                            height,
                            stride as u32,
                        ))?)
                    }
                }
            };
            return Some((slab, base_col, base_row));
        }

        let (bc, br, w, h) = stitch_band_source_geom(src)?;
        if let Some(s) = warm {
            return Some((s, bc, br));
        }
        let slab = Arc::new(self.map_gpu_result(GpuSlab::from_mapped_fill(
            &self.ctx.device,
            w,
            h,
            w,
            |dst| {
                stitch_band_source_into_parallel(src, w, h, dst);
                Ok(())
            },
        ))?);
        if let Some(k) = key {
            self.slab_cache.insert(k, Arc::clone(&slab));
        }
        Some((slab, bc, br))
    }

    fn estimate_upload_bytes(warm: &Option<Arc<GpuSlab>>, src: &BandSource<'_>) -> usize {
        if warm.is_some() {
            return 0;
        }
        if let Some((slice, _, _, _)) = src.single_block_flat() {
            return std::mem::size_of_val(slice);
        }
        let w = (src.grid_w() * src.tile_w()) as usize;
        let h = (src.grid_h() * src.tile_h()) as usize;
        w.saturating_mul(h).saturating_mul(std::mem::size_of::<f32>())
    }

    #[inline]
    fn enter_in_flight(&self) -> (usize, InFlightGuard<'_>) {
        let active = self.in_flight.fetch_add(1, Ordering::Relaxed) + 1;
        (active, InFlightGuard(&self.in_flight))
    }

    fn gate_and_resolve_single_band(
        &self,
        cache_key: Option<SlabKey>,
        src: &BandSource<'_>,
        gate: PolicyGate,
    ) -> Option<(Arc<GpuSlab>, u32, u32)> {
        if !self.ctx.is_healthy() {
            self.record_fallback(GpuFallbackReason::Unhealthy);
            return None;
        }
        let warm_slab = cache_key.and_then(|k| self.slab_cache.get(&k));
        let upload_bytes = Self::estimate_upload_bytes(&warm_slab, src) + gate.coord_upload_bytes;
        if !self.decide_gpu(&DispatchRequest {
            op: gate.op,
            dst_pixels: gate.dst_pixels,
            upload_bytes,
            readback_bytes: gate.readback_bytes,
            batch_size: gate.active.min(32),
            in_flight: (gate.active - 1) / 32,
        }) {
            return None;
        }
        self.resolve_source_slab(cache_key, warm_slab, src)
    }

    fn gate_and_resolve_multiband(
        &self,
        cache_key: Option<MultiBandSlabKey>,
        srcs: &[BandSource<'_>],
        gate: PolicyGate,
    ) -> Option<(Arc<cogzilla_gpu::GpuMultiBandSlab>, u32, u32)> {
        if !self.ctx.is_healthy() {
            self.record_fallback(GpuFallbackReason::Unhealthy);
            return None;
        }
        // Hard shader cap (`1..=8` bands) enforced BEFORE `decide_gpu` so even
        // `PolicyOverride::Always` cannot dispatch unsupported band counts.
        if GpuEligibility::bands(srcs.len()).is_err() {
            self.record_fallback(GpuFallbackReason::Unsupported);
            return None;
        }
        let warm_slab = cache_key.and_then(|k| self.multi_slab_cache.get(&k));
        let band_upload_bytes: usize = if warm_slab.is_some() {
            0
        } else {
            srcs.iter()
                .map(|s| Self::estimate_upload_bytes(&None, s))
                .sum()
        };
        if !self.decide_gpu(&DispatchRequest {
            op: gate.op,
            dst_pixels: gate.dst_pixels,
            upload_bytes: band_upload_bytes + gate.coord_upload_bytes,
            readback_bytes: gate.readback_bytes,
            batch_size: gate.active.min(32),
            in_flight: (gate.active - 1) / 32,
        }) {
            return None;
        }
        self.resolve_multiband_slab(cache_key, warm_slab, srcs)
    }

    pub(super) fn submit_coalesced_sync(
        &self,
        job: impl Into<cogzilla_gpu::CoalescedSubmission>,
    ) -> Option<Vec<u8>> {
        if !self.ctx.is_healthy() {
            self.record_fallback(GpuFallbackReason::Unhealthy);
            return None;
        }
        self.map_gpu_result(self.coalescer.submit(job))
    }

    pub(crate) async fn await_prepared_bbox_job(
        &self,
        prepared: PreparedGpuBboxJob,
        direct_npy_mask: Option<bool>,
    ) -> Option<CompletedGpuBboxJob> {
        let (_active, _guard) = self.enter_in_flight();
        match prepared.post {
            PreparedGpuBboxPost::Rgba {
                dst_w,
                dst_h,
                format,
                return_mask,
            } => {
                if let Some(quality) = self.fused_jpeg_quality(dst_w, dst_h, format) {
                    let coeffs = self
                        .submit_coalesced_async(prepared.job.with_jpeg(quality))
                        .await?;
                    return Some(CompletedGpuBboxJob {
                        raw: coeffs,
                        post: CompletedGpuBboxPost::JpegCoeffs {
                            dst_w,
                            dst_h,
                            quality,
                        },
                    });
                }
                let raw = self.submit_coalesced_async(prepared.job).await?;
                Some(CompletedGpuBboxJob {
                    raw,
                    post: CompletedGpuBboxPost::Rgba {
                        dst_w,
                        dst_h,
                        format,
                        return_mask,
                    },
                })
            }
            PreparedGpuBboxPost::StyledIndexed {
                dst_w,
                dst_h,
                rgb_lut,
            } => {
                let raw = self.submit_coalesced_async(prepared.job).await?;
                Some(CompletedGpuBboxJob {
                    raw,
                    post: CompletedGpuBboxPost::StyledIndexed {
                        dst_w,
                        dst_h,
                        rgb_lut,
                    },
                })
            }
            PreparedGpuBboxPost::RawF32 => {
                const BULK_STRIP_THRESHOLD_BYTES: usize = 16 * 1024 * 1024;
                const DEFAULT_BULK_STRIP_ROWS: usize = 256;
                match prepared.job {
                    CoalescedJob::MultiBandF32 { slab, plan, mode } => {
                        let (dst_w, dst_h) = plan.dst_dims();
                        let nb = slab.num_bands as usize;
                        let plane_bytes = dst_w.saturating_mul(dst_h).saturating_mul(4);
                        let total_bytes = plane_bytes.saturating_mul(nb);
                        let strip_rows = match &plan {
                            OwnedCoordPlan::Grid2D { .. }
                                if dst_h >= 256 && dst_h.is_multiple_of(16) =>
                            {
                                dst_h / 16
                            }
                            _ => DEFAULT_BULK_STRIP_ROWS,
                        };
                        if total_bytes > BULK_STRIP_THRESHOLD_BYTES
                            && dst_h > strip_rows
                            && plan.all_strips_unwidened(mode, strip_rows)
                        {
                            let row_bytes = dst_w * 4;
                            if let Some(return_mask) = direct_npy_mask {
                                let out_bands = if return_mask { nb + 1 } else { nb };
                                let hdr = cogzilla_kernel::encode_npy_f32_header(
                                    out_bands,
                                    dst_h as u32,
                                    dst_w as u32,
                                );
                                let hdr_len = hdr.len();
                                let out_len = hdr_len + out_bands * plane_bytes;
                                // Checkout a pre-faulted buffer from the bulk pool (or allocate on
                                // a blocking thread) so 65k page faults never stall Tokio workers.
                                let mut out = tokio::task::spawn_blocking(move || {
                                    let mut buf = checkout_bulk_npy_buf(out_len);
                                    buf[..hdr_len].copy_from_slice(&hdr);
                                    buf
                                })
                                .await
                                .ok()?;
                                let mut y0 = 0usize;
                                while y0 < dst_h {
                                    let y1 = (y0 + strip_rows).min(dst_h);
                                    let strip_h = y1 - y0;
                                    let strip_plan = plan.slice_rows(y0, y1)?;
                                    let strip_raw = self
                                        .submit_coalesced_async(CoalescedJob::MultiBandF32 {
                                            slab: Arc::clone(&slab),
                                            plan: strip_plan,
                                            mode,
                                        })
                                        .await?;
                                    let strip_plane_bytes = strip_h * row_bytes;
                                    if strip_raw.len() != strip_plane_bytes * nb {
                                        return None;
                                    }
                                    // Scatter bands + compute cache-hot mask on a blocking thread
                                    // so Tokio async workers stay 100% non-blocking for tiles.
                                    out = tokio::task::spawn_blocking(move || {
                                        let valid_le = 255.0f32.to_le_bytes();
                                        let zero_le = 0.0f32.to_le_bytes();
                                        for b in 0..nb {
                                            let src_off = b * strip_plane_bytes;
                                            let dst_off =
                                                hdr_len + b * plane_bytes + y0 * row_bytes;
                                            out[dst_off..dst_off + strip_plane_bytes]
                                                .copy_from_slice(
                                                    &strip_raw[src_off..src_off + strip_plane_bytes],
                                                );
                                        }
                                        if return_mask {
                                            let mask_dst_off =
                                                hdr_len + nb * plane_bytes + y0 * row_bytes;
                                            let mask_slice = &mut out
                                                [mask_dst_off..mask_dst_off + strip_plane_bytes];
                                            for (px, dst_slot) in
                                                mask_slice.chunks_exact_mut(4).enumerate()
                                            {
                                                let px_off = px * 4;
                                                let mut any_valid = false;
                                                for b in 0..nb {
                                                    let off = b * strip_plane_bytes + px_off;
                                                    let bits = u32::from_le_bytes([
                                                        strip_raw[off],
                                                        strip_raw[off + 1],
                                                        strip_raw[off + 2],
                                                        strip_raw[off + 3],
                                                    ]);
                                                    if (bits & 0x7f80_0000) != 0x7f80_0000 {
                                                        any_valid = true;
                                                        break;
                                                    }
                                                }
                                                dst_slot.copy_from_slice(if any_valid {
                                                    &valid_le
                                                } else {
                                                    &zero_le
                                                });
                                            }
                                        }
                                        out
                                    })
                                    .await
                                    .ok()?;
                                    y0 = y1;
                                }
                                return Some(CompletedGpuBboxJob {
                                    raw: out,
                                    post: CompletedGpuBboxPost::PreEncodedNpy,
                                });
                            }
                            let mut full_raw = vec![0u8; total_bytes];
                            let mut y0 = 0usize;
                            while y0 < dst_h {
                                let y1 = (y0 + strip_rows).min(dst_h);
                                let strip_h = y1 - y0;
                                let strip_plan = plan.slice_rows(y0, y1)?;
                                let strip_raw = self
                                    .submit_coalesced_async(CoalescedJob::MultiBandF32 {
                                        slab: Arc::clone(&slab),
                                        plan: strip_plan,
                                        mode,
                                    })
                                    .await?;
                                let strip_plane_bytes = strip_h * row_bytes;
                                if strip_raw.len() != strip_plane_bytes * nb {
                                    return None;
                                }
                                for b in 0..nb {
                                    let src_off = b * strip_plane_bytes;
                                    let dst_off = b * plane_bytes + y0 * row_bytes;
                                    full_raw[dst_off..dst_off + strip_plane_bytes].copy_from_slice(
                                        &strip_raw[src_off..src_off + strip_plane_bytes],
                                    );
                                }
                                y0 = y1;
                            }
                            return Some(CompletedGpuBboxJob {
                                raw: full_raw,
                                post: CompletedGpuBboxPost::RawF32,
                            });
                        }
                        let raw = self
                            .submit_coalesced_async(CoalescedJob::MultiBandF32 { slab, plan, mode })
                            .await?;
                        Some(CompletedGpuBboxJob {
                            raw,
                            post: CompletedGpuBboxPost::RawF32,
                        })
                    }
                    CoalescedJob::Colormap {
                        slab,
                        plan,
                        mode,
                        rescale_min,
                        rescale_max,
                        lut_u32,
                        output: cogzilla_gpu::CoalescedOutput::RawF32,
                    } => {
                        let (dst_w, dst_h) = plan.dst_dims();
                        let total_bytes = dst_w.saturating_mul(dst_h).saturating_mul(4);
                        let strip_rows = match &plan {
                            OwnedCoordPlan::Grid2D { .. }
                                if dst_h >= 256 && dst_h.is_multiple_of(16) =>
                            {
                                dst_h / 16
                            }
                            _ => DEFAULT_BULK_STRIP_ROWS,
                        };
                        if total_bytes > BULK_STRIP_THRESHOLD_BYTES
                            && dst_h > strip_rows
                            && plan.all_strips_unwidened(mode, strip_rows)
                        {
                            let mut full_raw = Vec::with_capacity(total_bytes);
                            let mut y0 = 0usize;
                            while y0 < dst_h {
                                let y1 = (y0 + strip_rows).min(dst_h);
                                let strip_plan = plan.slice_rows(y0, y1)?;
                                let strip_raw = self
                                    .submit_coalesced_async(CoalescedJob::Colormap {
                                        slab: Arc::clone(&slab),
                                        plan: strip_plan,
                                        mode,
                                        rescale_min,
                                        rescale_max,
                                        lut_u32,
                                        output: cogzilla_gpu::CoalescedOutput::RawF32,
                                    })
                                    .await?;
                                full_raw.extend_from_slice(&strip_raw);
                                y0 = y1;
                            }
                            return Some(CompletedGpuBboxJob {
                                raw: full_raw,
                                post: CompletedGpuBboxPost::RawF32,
                            });
                        }
                        let raw = self
                            .submit_coalesced_async(CoalescedJob::Colormap {
                                slab,
                                plan,
                                mode,
                                rescale_min,
                                rescale_max,
                                lut_u32,
                                output: cogzilla_gpu::CoalescedOutput::RawF32,
                            })
                            .await?;
                        Some(CompletedGpuBboxJob {
                            raw,
                            post: CompletedGpuBboxPost::RawF32,
                        })
                    }
                    other => {
                        let raw = self.submit_coalesced_async(other).await?;
                        Some(CompletedGpuBboxJob {
                            raw,
                            post: CompletedGpuBboxPost::RawF32,
                        })
                    }
                }
            }
        }
    }

    pub(crate) fn finish_prepared_bbox_job(
        &self,
        completed: CompletedGpuBboxJob,
        working_mem: &Arc<cogzilla_raster::WorkingMemoryBudget>,
    ) -> Bytes {
        match completed.post {
            CompletedGpuBboxPost::RawF32 => Bytes::from(completed.raw),
            CompletedGpuBboxPost::PreEncodedNpy => {
                let max_cached = bulk_npy_pool_max_cached();
                if max_cached > 0 && completed.raw.capacity() >= 64 * 1024 * 1024 {
                    Bytes::from_owner(PooledNpyBytes {
                        buf: completed.raw,
                        pool: Arc::clone(bulk_npy_pool()),
                        working_mem: Arc::clone(working_mem),
                        max_cached,
                    })
                } else {
                    Bytes::from(completed.raw)
                }
            }
            CompletedGpuBboxPost::Rgba {
                dst_w,
                dst_h,
                format,
                return_mask,
            } => {
                if format == OutputFormat::RawRgba {
                    Bytes::from(completed.raw)
                } else {
                    self.encode_rgba_output(dst_w, dst_h, &completed.raw, format, return_mask)
                }
            }
            CompletedGpuBboxPost::StyledIndexed {
                dst_w,
                dst_h,
                rgb_lut,
            } => encode_indexed_u8_png(&completed.raw, dst_w as u32, dst_h as u32, &rgb_lut),
            CompletedGpuBboxPost::JpegCoeffs {
                dst_w,
                dst_h,
                quality,
            } => Bytes::from(cogzilla_gpu::huffman_encode_coeffs(
                &completed.raw,
                dst_w as u32,
                dst_h as u32,
                quality,
            )),
        }
    }

    async fn submit_coalesced_async(
        &self,
        job: impl Into<cogzilla_gpu::CoalescedSubmission>,
    ) -> Option<Vec<u8>> {
        if !self.ctx.is_healthy() {
            self.record_fallback(GpuFallbackReason::Unhealthy);
            return None;
        }
        struct CancelOnDrop(Arc<std::sync::atomic::AtomicBool>);
        impl Drop for CancelOnDrop {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }
        let cancelled = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let _cancel_guard = CancelOnDrop(Arc::clone(&cancelled));
        let (tx, rx) = tokio::sync::oneshot::channel();
        self.map_gpu_result(self.coalescer.submit_cancellable(
            job,
            cancelled,
            move |res| {
                let _ = tx.send(res);
            },
        ))?;
        match rx.await {
            Ok(res) => self.map_gpu_result(res),
            Err(_) => {
                self.record_fallback(GpuFallbackReason::WorkerReplyClosed);
                None
            }
        }
    }

    /// Resolve the effective 256-entry RGB LUT for any single-band, DEM, CustomExpr, or Spectral
    /// GPU render, supporting opaque rescaled `CustomColormap` and zero-cost `ColorFormula`
    /// folding (all `Gamma` / `Sigmoidal` / `Saturation` / `Brightness` / `Contrast` ops folded
    /// in ~1 µs on 256 LUT entries instead of millions of pixels).
    pub fn resolve_styled_rgb_lut(
        colormap: ColormapName,
        custom_lut: Option<&CustomColormap>,
        color_formula: Option<&ColorFormula>,
    ) -> Option<[[u8; 3]; 256]> {
        match custom_lut {
            None => {
                // Match TiTiler / rio-tiler CPU rule: apply `color_formula` to the rescaled
                // grayscale byte `[i, i, i]` BEFORE looking up the built-in colormap.
                let base = colormap.lut().rgb;
                if let Some(cf) = color_formula {
                    let mut out = [[0u8; 3]; 256];
                    for (i, slot) in out.iter_mut().enumerate() {
                        let (r, _, _) = cf.apply_rgb(i as u8, i as u8, i as u8);
                        *slot = base[r as usize];
                    }
                    Some(out)
                } else {
                    Some(base)
                }
            }
            Some(CustomColormap::Discrete {
                lut,
                extra,
                direct_lookup: false,
            }) if extra.is_empty() && lut.rgba_u32.iter().all(|&p| (p >> 24) == 255) => {
                let mut rgb = lut.rgb;
                if let Some(cf) = color_formula {
                    for entry in &mut rgb {
                        let (r, g, b) = cf.apply_rgb(entry[0], entry[1], entry[2]);
                        *entry = [r, g, b];
                    }
                }
                Some(rgb)
            }
            Some(_) => None,
        }
    }

    /// Encode an RGBA8 image buffer, routing `.jpg` outputs through `GpuJpegEncoder`
    /// (WGSL 4:2:0 YCbCr + 8×8 FDCT + Annex K Huffman) via `DispatchPolicy(GpuOp::Jpeg)`.
    pub fn encode_rgba_output(
        &self,
        dst_w: usize,
        dst_h: usize,
        rgba: &[u8],
        format: OutputFormat,
        return_mask: bool,
    ) -> Bytes {
        if let OutputFormat::Jpeg { quality } = format
            && self.ctx.is_healthy()
            && dst_w > 0
            && dst_h > 0
            && dst_w <= 65535
            && dst_h <= 65535
            && self.decide_deterministic_gpu(GpuOp::Jpeg, dst_w.saturating_mul(dst_h), 1)
            && let Ok(mut enc) = self.jpeg.lock()
            && let Ok(jpg) = enc.encode_rgba8(rgba, dst_w as u32, dst_h as u32, quality)
        {
            return Bytes::from(jpg);
        }
        crate::encode::encode_rgba_output(dst_w, dst_h, rgba, format, return_mask)
    }

    /// Non-recording query used when estimating readback bytes before the primary dispatch gate.
    fn would_use_fused_jpeg(&self, dst_w: usize, dst_h: usize, format: OutputFormat) -> bool {
        if !matches!(format, OutputFormat::Jpeg { .. })
            || dst_w == 0
            || dst_h == 0
            || dst_w > 65535
            || dst_h > 65535
        {
            return false;
        }
        self.policy
            .decide(&DispatchRequest {
                op: GpuOp::Jpeg,
                dst_pixels: dst_w.saturating_mul(dst_h),
                upload_bytes: 0,
                readback_bytes: 0,
                batch_size: 1,
                in_flight: 0,
            })
            .use_gpu
    }

    fn fused_jpeg_quality(&self, dst_w: usize, dst_h: usize, format: OutputFormat) -> Option<u8> {
        if let OutputFormat::Jpeg { quality } = format
            && dst_w > 0
            && dst_h > 0
            && dst_w <= 65535
            && dst_h <= 65535
            && self.decide_deterministic_gpu(GpuOp::Jpeg, dst_w.saturating_mul(dst_h), 1)
        {
            return Some(quality);
        }
        None
    }

    fn submit_rgba(
        &self,
        job: CoalescedJob,
        dst_w: usize,
        dst_h: usize,
        format: OutputFormat,
        return_mask: bool,
    ) -> Option<Bytes> {
        if let Some(quality) = self.fused_jpeg_quality(dst_w, dst_h, format) {
            let coeffs = self.submit_coalesced_sync(job.with_jpeg(quality))?;
            return Some(Bytes::from(cogzilla_gpu::huffman_encode_coeffs(
                &coeffs,
                dst_w as u32,
                dst_h as u32,
                quality,
            )));
        }
        let raw = self.submit_coalesced_sync(job)?;
        Some(if format == OutputFormat::RawRgba {
            Bytes::from(raw)
        } else {
            self.encode_rgba_output(dst_w, dst_h, &raw, format, return_mask)
        })
    }

    async fn submit_rgba_async(
        &self,
        job: CoalescedJob,
        dst_w: usize,
        dst_h: usize,
        format: OutputFormat,
        return_mask: bool,
    ) -> Option<Bytes> {
        if let Some(quality) = self.fused_jpeg_quality(dst_w, dst_h, format) {
            let coeffs = self
                .submit_coalesced_async(job.with_jpeg(quality))
                .await?;
            return Some(Bytes::from(cogzilla_gpu::huffman_encode_coeffs(
                &coeffs,
                dst_w as u32,
                dst_h as u32,
                quality,
            )));
        }
        let raw = self.submit_coalesced_async(job).await?;
        Some(if format == OutputFormat::RawRgba {
            Bytes::from(raw)
        } else {
            self.encode_rgba_output(dst_w, dst_h, &raw, format, return_mask)
        })
    }

    fn submit_styled(
        &self,
        job: CoalescedJob,
        out_kind: GpuPixelOutput,
        dst_dims: (usize, usize),
        out: StyledOutput<'_>,
    ) -> Option<Bytes> {
        if out_kind == GpuPixelOutput::Rgba8 {
            return self.submit_rgba(job, dst_dims.0, dst_dims.1, out.style.format, out.return_mask);
        }
        let raw = self.submit_coalesced_sync(job)?;
        Some(self.finish_styled_output(raw, out_kind, dst_dims, out))
    }

    async fn submit_styled_async(
        &self,
        job: CoalescedJob,
        out_kind: GpuPixelOutput,
        dst_dims: (usize, usize),
        out: StyledOutput<'_>,
    ) -> Option<Bytes> {
        if out_kind == GpuPixelOutput::Rgba8 {
            return self
                .submit_rgba_async(job, dst_dims.0, dst_dims.1, out.style.format, out.return_mask)
                .await;
        }
        let raw = self.submit_coalesced_async(job).await?;
        Some(self.finish_styled_output(raw, out_kind, dst_dims, out))
    }

    fn finish_styled_output(
        &self,
        raw: Vec<u8>,
        out_kind: GpuPixelOutput,
        (dst_w, dst_h): (usize, usize),
        out: StyledOutput<'_>,
    ) -> Bytes {
        match out_kind {
            GpuPixelOutput::IndexedU8 => {
                encode_indexed_u8_png(&raw, dst_w as u32, dst_h as u32, out.rgb_lut)
            }
            GpuPixelOutput::Rgba8 => {
                if out.style.format == OutputFormat::RawRgba {
                    Bytes::from(raw)
                } else {
                    self.encode_rgba_output(dst_w, dst_h, &raw, out.style.format, out.return_mask)
                }
            }
        }
    }

    /// Build a cache key for a single-COG multi-band `GpuMultiBandSlab` when all band sources
    /// share identical tile-grid geometry (folding any per-band `scale_offset` / `nodata_override`
    /// into `dataset_id` and preserving full 32-bit `tx0`/`ty0`/`grid_w`/`grid_h`).
    pub(crate) fn multiband_key(
        cog_id: u64,
        ifd_idx: usize,
        decode_mask: DecodeMask,
        bands_1based: &[u16],
        srcs: &[BandSource<'_>],
    ) -> Option<MultiBandSlabKey> {
        if GpuEligibility::bands(srcs.len()).is_err()
            || bands_1based.len() != srcs.len()
            || ifd_idx > u16::MAX as usize
        {
            return None;
        }
        let s0 = &srcs[0];
        if s0.grid_w() == 0 || s0.grid_h() == 0 {
            return None;
        }
        for s in srcs {
            if s.tx0() != s0.tx0()
                || s.ty0() != s0.ty0()
                || s.grid_w() != s0.grid_w()
                || s.grid_h() != s0.grid_h()
                || s.tile_w() != s0.tile_w()
                || s.tile_h() != s0.tile_h()
            {
                return None;
            }
        }
        let mut bands = [0u16; 8];
        for (i, &b) in bands_1based.iter().enumerate() {
            bands[i] = b;
        }
        let src_refs: Vec<&BandSource<'_>> = srcs.iter().collect();
        Some(MultiBandSlabKey {
            domain: SlabKey::DOMAIN_COG,
            dataset_id: fold_cog_overrides(cog_id, &src_refs),
            ifd_idx: ifd_idx as u16,
            decode_mask,
            num_bands: srcs.len() as u8,
            bands,
            tx: s0.tx0(),
            ty: s0.ty0(),
            grid_w: s0.grid_w(),
            grid_h: s0.grid_h(),
        })
    }

    /// Build a collision-free cache key for a Zarr multi-band `GpuMultiBandSlab`.
    #[cfg(feature = "zarr")]
    pub(crate) fn zarr_multiband_key(
        zarr: &ZarrGpuSourceKey<'_>,
        bands_1based: &[u16],
        srcs: &[BandSource<'_>],
    ) -> Option<MultiBandSlabKey> {
        if GpuEligibility::bands(srcs.len()).is_err() || bands_1based.len() != srcs.len() {
            return None;
        }
        let s0 = &srcs[0];
        if s0.grid_w() == 0 || s0.grid_h() == 0 {
            return None;
        }
        for s in srcs {
            if s.tx0() != s0.tx0()
                || s.ty0() != s0.ty0()
                || s.grid_w() != s0.grid_w()
                || s.grid_h() != s0.grid_h()
                || s.tile_w() != s0.tile_w()
                || s.tile_h() != s0.tile_h()
            {
                return None;
            }
        }
        let mut bands = [0u16; 8];
        for (i, &b) in bands_1based.iter().enumerate() {
            bands[i] = b;
        }
        let src_refs: Vec<&BandSource<'_>> = srcs.iter().collect();
        Some(MultiBandSlabKey {
            domain: SlabKey::DOMAIN_ZARR,
            dataset_id: zarr_dataset_id(zarr, &src_refs),
            ifd_idx: 0,
            decode_mask: DecodeMask::Apply,
            num_bands: srcs.len() as u8,
            bands,
            tx: s0.tx0(),
            ty: s0.ty0(),
            grid_w: s0.grid_w(),
            grid_h: s0.grid_h(),
        })
    }

    /// Attempt GPU-accelerated built-in `SpectralExpr` tile rendering across all `CoordPlan`
    /// variants (`Separable1D`, `Grid2D` 17×17 UTM/Albers/LCC, and `Exact2D`).
    /// Resolve `(Arc<GpuMultiBandSlab>, base_col, base_row)` from `multi_slab_cache` (lock-free on
    /// warm hit) or stitch + upload via `self.expr` on a cold miss.
    fn resolve_multiband_slab(
        &self,
        cache_key: Option<MultiBandSlabKey>,
        warm_slab: Option<Arc<cogzilla_gpu::GpuMultiBandSlab>>,
        srcs: &[BandSource<'_>],
    ) -> Option<(Arc<cogzilla_gpu::GpuMultiBandSlab>, u32, u32)> {
        if !self.ctx.is_healthy() {
            self.record_fallback(GpuFallbackReason::Unhealthy);
            return None;
        }
        if let Some(slab) = warm_slab {
            let (bc, br, _, _) = stitch_band_source_geom(&srcs[0])?;
            return Some((slab, bc, br));
        }
        let (base_col, base_row, w, h) = stitch_band_source_geom(&srcs[0])?;
        for src in &srcs[1..] {
            if stitch_band_source_geom(src)? != (base_col, base_row, w, h) {
                return None;
            }
        }
        let plane = (w as usize) * (h as usize);
        let slab = Arc::new(self.map_gpu_result(
            cogzilla_gpu::GpuMultiBandSlab::from_mapped_fill(
                &self.ctx.device,
                srcs.len(),
                w,
                h,
                w,
                |dst| {
                    if srcs.len() >= 2 && plane >= 262_144 {
                        std::thread::scope(|s| {
                            for (src, plane_dst) in srcs.iter().zip(dst.chunks_exact_mut(plane)) {
                                s.spawn(move || {
                                    stitch_band_source_into(src, w, h, plane_dst);
                                });
                            }
                        });
                    } else {
                        for (src, plane_dst) in srcs.iter().zip(dst.chunks_exact_mut(plane)) {
                            stitch_band_source_into(src, w, h, plane_dst);
                        }
                    }
                    Ok(())
                },
            ),
        )?);
        if let Some(k) = cache_key {
            self.multi_slab_cache.insert(k, Arc::clone(&slab));
        }
        Some((slab, base_col, base_row))
    }

}
