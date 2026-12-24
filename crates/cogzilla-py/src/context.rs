//! `os.fork()`-safe PID-keyed Tokio runtime and shared [`PyContext`].
//!
//! PyTorch `DataLoader(num_workers > 0)` forks Python processes on Linux/macOS by default.
//! Dropping an inherited Tokio `Runtime` or `reqwest` HTTP pool in a child process would close
//! the parent's shared kqueue/epoll descriptors or deadlock waiting on dead worker threads, and
//! sharing a parent's [`DiskBlockCache`] directory across N forked children would cause races and
//! N× disk amplification. Moreover, locking an inherited `Mutex` before checking the owning PID
//! would deadlock permanently if another parent thread held that mutex across `fork()`.
//!
//! `ForkSafe<T>` checks the owning PID atomically *before* touching any `Mutex`. On mismatch
//! after `os.fork()`, it allocates a fresh child-owned slot with a brand-new unlocked `Mutex` and
//! abandons (leaks) the inherited pre-fork slot without locking or dropping it. Dropping an
//! inherited `ForkSafe<T>` in a child process likewise checks the owning PID atomically and
//! abandons pre-fork handles without locking or dropping them.
//!
//! **Best practice for PyTorch `DataLoader`:** prefer `multiprocessing_context="spawn"` (or
//! construct `Context` and open readers inside `worker_init_fn`) so each worker starts with a
//! clean address space and independent cache budget.

use std::future::Future;
use std::path::PathBuf;
use std::sync::atomic::{AtomicPtr, AtomicU32, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use cogzilla_tiler::{CogStore, DiskBlockCache, TilerContext};
use parking_lot::Mutex;
#[cfg(not(feature = "gpu"))]
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use tokio::sync::OnceCell;

use crate::error::CogzillaError;
use crate::store::PyByteStore;

struct PidSlot<T> {
    pid: AtomicU32,
    state: T,
}

/// Fork-safe PID-keyed state container.
///
/// Checks the owning PID atomically before acquiring any `Mutex`, and checks the owning PID in
/// `Drop` before reclaiming the slot. Pre-fork slots inherited by a child process are never
/// locked and never dropped (intentionally leaked), preventing deadlocks on parent-held locks
/// and fd/thread corruption when dropping inherited Tokio runtimes or HTTP pools.
pub(crate) struct ForkSafe<T> {
    slot: AtomicPtr<PidSlot<T>>,
}

// SAFETY: slots share their state by reference and are freed only with exclusive access in Drop.
unsafe impl<T: Send> Send for ForkSafe<T> {}
// SAFETY: shared access to the slot requires its state to be thread-safe.
unsafe impl<T: Send + Sync> Sync for ForkSafe<T> {}

impl<T> ForkSafe<T> {
    fn from_state(state: T) -> Self {
        let slot = Box::into_raw(Box::new(PidSlot {
            pid: AtomicU32::new(std::process::id()),
            state,
        }));
        Self {
            slot: AtomicPtr::new(slot),
        }
    }

    /// Return the [`PidSlot`] owned by the current process.
    ///
    /// If `os.fork()` occurred since this container was created or last accessed, allocates a
    /// fresh child-owned slot with a new unlocked `Mutex` and swaps it in without touching or
    /// dropping the inherited slot.
    fn current_slot(&self) -> &PidSlot<T>
    where
        T: Default,
    {
        let current_pid = std::process::id();
        loop {
            let ptr = self.slot.load(Ordering::Acquire);
            // SAFETY: `self.slot` is always initialized to a valid non-null `Box<PidSlot<T>>`.
            // Slots are never freed while `self` is alive (pre-fork slots are leaked on swap, and
            // the active slot is only freed in `Drop` under `&mut self`).
            let slot = unsafe { &*ptr };
            if slot.pid.load(Ordering::Relaxed) == current_pid {
                return slot;
            }
            let fresh = Box::into_raw(Box::new(PidSlot {
                pid: AtomicU32::new(current_pid),
                state: T::default(),
            }));
            match self
                .slot
                .compare_exchange(ptr, fresh, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => {
                    // Inherited `ptr` is intentionally leaked (never locked, never dropped).
                    // SAFETY: `fresh` was just allocated via `Box::into_raw` and published.
                    return unsafe { &*fresh };
                }
                Err(_) => {
                    // Another thread in this child process already installed a child-owned slot.
                    // SAFETY: `fresh` was allocated in this process and never published.
                    unsafe { drop(Box::from_raw(fresh)) };
                }
            }
        }
    }

    /// Current PID recorded by the active slot (lock-free; useful for diagnostics and tests).
    pub(crate) fn owner_pid(&self) -> u32 {
        let ptr = self.slot.load(Ordering::Acquire);
        // SAFETY: See `current_slot`.
        unsafe { (*ptr).pid.load(Ordering::Relaxed) }
    }

    #[cfg(test)]
    pub(crate) fn simulate_fork_pid(&self) {
        let ptr = self.slot.load(Ordering::Acquire);
        // SAFETY: See `current_slot`.
        unsafe { (*ptr).pid.fetch_add(1, Ordering::Relaxed) };
    }
}

type SyncHandle<T> = ForkSafe<Mutex<Option<T>>>;

impl<T> SyncHandle<T> {
    fn new(value: T) -> Self {
        Self::from_state(Mutex::new(Some(value)))
    }

    /// Return the current process's value, lazily initializing it via `init` after `os.fork()`.
    pub(crate) fn get_or_init<E>(&self, init: impl FnOnce() -> Result<T, E>) -> Result<T, E>
    where
        T: Clone,
    {
        let slot = self.current_slot();
        let mut guard = slot.state.lock();
        if let Some(ref val) = *guard {
            return Ok(val.clone());
        }
        let fresh = init()?;
        *guard = Some(fresh.clone());
        Ok(fresh)
    }

    #[cfg(test)]
    pub(crate) fn lock_active_slot_for_test(&self) -> parking_lot::MutexGuard<'_, Option<T>> {
        let ptr = self.slot.load(Ordering::Acquire);
        // SAFETY: See `current_slot`.
        unsafe { (*ptr).state.lock() }
    }
}

pub(crate) type AsyncHandle<T> = ForkSafe<OnceCell<T>>;

impl<T> AsyncHandle<T> {
    pub(crate) fn initialized(value: T) -> Self {
        Self::from_state(OnceCell::new_with(Some(value)))
    }

    pub(crate) fn cell(&self) -> &OnceCell<T> {
        &self.current_slot().state
    }
}

impl<T> Drop for ForkSafe<T> {
    fn drop(&mut self) {
        let ptr = *self.slot.get_mut();
        if !ptr.is_null() {
            // SAFETY: `&mut self` guarantees exclusive ownership of `self.slot`, and `ptr` was
            // allocated via `Box::into_raw`.
            let pid = unsafe { (*ptr).pid.load(Ordering::Relaxed) };
            if pid == std::process::id() {
                // Created in this process: safe to drop normally.
                // SAFETY: `ptr` is uniquely owned by `self` and owned by the current process.
                unsafe { drop(Box::from_raw(ptr)) };
            }
            // Otherwise `ptr` was inherited across `fork()` from a parent process: intentionally
            // leak it without locking or dropping so the child cannot deadlock on parent-held
            // mutexes or corrupt parent Tokio/reqwest/disk-cache file descriptors.
        }
    }
}

/// PID-keyed Tokio runtime wrapper that safely survives `os.fork()`.
pub struct ForkSafeRuntime {
    state: SyncHandle<Arc<tokio::runtime::Runtime>>,
}

impl ForkSafeRuntime {
    pub fn new() -> Result<Self, String> {
        let rt = Self::build_runtime()?;
        Ok(Self {
            state: SyncHandle::new(Arc::new(rt)),
        })
    }

    fn build_runtime() -> Result<tokio::runtime::Runtime, String> {
        tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .thread_name("cogzilla-py-rt")
            .build()
            .map_err(|e| format!("failed to initialize Tokio runtime: {e}"))
    }

    /// Return a handle to the current process's Tokio runtime.
    /// If `os.fork()` occurred since creation, abandons the inherited handle without locking or
    /// dropping it and initializes a fresh runtime in the child process.
    pub fn handle(&self) -> Result<Arc<tokio::runtime::Runtime>, String> {
        self.state
            .get_or_init(|| Ok(Arc::new(Self::build_runtime()?)))
    }

    /// Run `fut` to completion on the current process's Tokio runtime.
    pub fn block_on<F: Future>(&self, fut: F) -> Result<F::Output, String> {
        let rt = self.handle()?;
        Ok(rt.block_on(fut))
    }

    /// Current PID recorded by this runtime (useful for diagnostics and tests).
    pub fn owner_pid(&self) -> u32 {
        self.state.owner_pid()
    }
}

/// How long a call waits before, and between, checks for pending Python signals.
const SIGNAL_CHECK_INTERVAL: Duration = Duration::from_millis(100);

/// Run `fut` on `rt` from a thread detached from Python, giving up if a signal handler raises.
///
/// Signals are checked between `block_on` calls, not inside one: a Python handler may itself call
/// into Cogzilla, and Tokio panics on a nested `block_on`. A call that completes within the first
/// interval never attaches to Python.
fn block_on_interruptible<F: Future>(rt: &tokio::runtime::Runtime, fut: F) -> PyResult<F::Output> {
    // Declared before `fut` so that an abandoned future is dropped inside the runtime context.
    let _enter = rt.enter();
    let mut fut = std::pin::pin!(fut);
    loop {
        let step =
            rt.block_on(async { tokio::time::timeout(SIGNAL_CHECK_INTERVAL, fut.as_mut()).await });
        if let Ok(output) = step {
            return Ok(output);
        }
        // Unlike `attach`, `try_attach` does not panic if Python cannot be attached to.
        if let Some(checked) = Python::try_attach(|py| py.check_signals()) {
            checked?;
        }
    }
}

type PidTilerState = Arc<TilerContext<PyByteStore>>;

/// Shared execution context holding block caches, connection pools, optional tier-2 disk cache,
/// and a `fork()`-safe Tokio runtime.
#[derive(Clone)]
pub struct ContextInner {
    pub cache_bytes: usize,
    pub disk_cache_dir: Option<PathBuf>,
    pub disk_cache_bytes: u64,
    pub gpu: bool,
    pub runtime: Arc<ForkSafeRuntime>,
    /// PID-keyed `Arc<TilerContext<PyByteStore>>` so forked children also get a fresh HTTP
    /// connection pool / store rather than sharing pre-fork sockets or locks (#3404).
    tiler_state: Arc<SyncHandle<PidTilerState>>,
}

impl ContextInner {
    pub fn new(
        cache_mb: usize,
        disk_cache_dir: Option<PathBuf>,
        disk_cache_mb: u64,
        gpu: bool,
    ) -> Result<Self, String> {
        let cache_bytes = cache_mb.max(1).saturating_mul(1024 * 1024);
        let disk_cache_bytes = disk_cache_mb.saturating_mul(1024 * 1024);
        let runtime = Arc::new(ForkSafeRuntime::new()?);
        let tiler = Self::build_tiler(
            cache_bytes,
            disk_cache_dir.as_deref(),
            disk_cache_bytes,
            gpu,
        )?;
        Ok(Self {
            cache_bytes,
            disk_cache_dir,
            disk_cache_bytes,
            gpu,
            runtime,
            tiler_state: Arc::new(SyncHandle::new(tiler)),
        })
    }

    fn build_tiler(
        cache_bytes: usize,
        disk_cache_dir: Option<&std::path::Path>,
        disk_cache_bytes: u64,
        gpu: bool,
    ) -> Result<Arc<TilerContext<PyByteStore>>, String> {
        #[cfg(not(feature = "gpu"))]
        if gpu {
            return Err(
                "gpu=True requires cogzilla-py to be built with the 'gpu' Cargo feature"
                    .to_string(),
            );
        }
        let mut cog_store = CogStore::new(cache_bytes);
        if let Some(dir) = disk_cache_dir
            && disk_cache_bytes > 0
        {
            let disk = DiskBlockCache::open(dir, disk_cache_bytes)
                .map_err(|e| format!("failed to open disk cache at {}: {e}", dir.display()))?;
            cog_store = cog_store.with_disk_cache(disk);
        }
        let py_store = PyByteStore::Native(Arc::new(cog_store));
        let tiler = if gpu {
            TilerContext::new(py_store, cache_bytes)
        } else {
            TilerContext::new_with_gpu(py_store, cache_bytes, cogzilla_tiler::GpuSlot::none())
        };
        // An init still running (e.g. a cold shader cache) is kept: the context starts on CPU
        // and switches to the GPU when it finishes. Pending is read first: once it reads false,
        // the slot's value is final.
        #[cfg(feature = "gpu")]
        if gpu && !tiler.gpu.is_pending() && tiler.gpu.is_none() {
            return Err(
                "gpu=True requested, but no compatible GPU adapter could be initialized"
                    .to_string(),
            );
        }
        Ok(Arc::new(tiler))
    }

    #[cfg(test)]
    pub(crate) fn simulate_fork_pid(&self) {
        self.runtime.state.simulate_fork_pid();
        self.tiler_state.simulate_fork_pid();
    }

    /// Return the current process's `Arc<TilerContext<PyByteStore>>`, automatically rebuilding
    /// after `os.fork()` with tier-2 disk caching disabled in child processes (#3404).
    pub fn tiler(&self) -> Result<Arc<TilerContext<PyByteStore>>, String> {
        self.tiler_state
            .get_or_init(|| Self::build_tiler(self.cache_bytes, None, 0, self.gpu))
    }

    /// Run an async future to completion while releasing the Python GIL (`py.detach`).
    ///
    /// If a Python signal handler raises during the wait (`KeyboardInterrupt` on Ctrl-C), `fut`
    /// is dropped and that exception is returned as is.
    pub fn run_gil_free<F, T, E>(
        &self,
        py: Python<'_>,
        fut: F,
        map_err: impl FnOnce(E) -> PyErr,
    ) -> PyResult<T>
    where
        F: Future<Output = Result<T, E>> + Send,
        T: Send,
        E: Send,
    {
        let rt = Arc::clone(&self.runtime);
        let res = py.detach(move || {
            let rt = rt.handle().map_err(CogzillaError::new_err)?;
            block_on_interruptible(&rt, fut)
        })?;
        res.map_err(map_err)
    }
}

static DEFAULT_CONTEXT: OnceLock<ContextInner> = OnceLock::new();

/// Lazily initialized process-wide default [`ContextInner`] used when `ctx=None`.
pub fn default_context() -> PyResult<ContextInner> {
    if let Some(ctx) = DEFAULT_CONTEXT.get() {
        return Ok(ctx.clone());
    }
    let built = ContextInner::new(512, None, 0, false).map_err(CogzillaError::new_err)?;
    let _ = DEFAULT_CONTEXT.set(built.clone());
    Ok(DEFAULT_CONTEXT.get().cloned().unwrap_or(built))
}

/// Resolve an optional Python `Context` argument to a [`ContextInner`].
pub fn resolve_context(ctx: Option<&PyContext>) -> PyResult<ContextInner> {
    match ctx {
        Some(c) => Ok(c.inner.clone()),
        None => default_context(),
    }
}

/// Shared Cogzilla execution context (block caches, connection pools, `os.fork()`-safe runtime).
///
/// Fork safety & PyTorch `DataLoader` best practices:
/// - After `os.fork()`, child processes lazily rebuild a fresh Tokio runtime, HTTP connection
///   pool, and `CogStore` with the shared tier-2 `DiskBlockCache` disabled (preventing multi-worker
///   cache races and N× disk amplification), and readers opened before `fork()` lazily re-open
///   against the child's fresh context.
/// - For PyTorch `DataLoader(num_workers > 0)`, prefer `multiprocessing_context="spawn"` (or open
///   `Context` / readers inside `worker_init_fn`) so each worker starts with a clean address space
///   and independent cache configuration.
#[pyclass(module = "cogzilla", name = "Context")]
#[derive(Clone)]
pub struct PyContext {
    pub inner: ContextInner,
}

#[pymethods]
impl PyContext {
    #[new]
    #[pyo3(signature = (cache_mb=512, disk_cache_dir=None, disk_cache_mb=0, gpu=false))]
    fn new(
        cache_mb: usize,
        disk_cache_dir: Option<PathBuf>,
        disk_cache_mb: u64,
        gpu: bool,
    ) -> PyResult<Self> {
        #[cfg(not(feature = "gpu"))]
        if gpu {
            return Err(PyValueError::new_err(
                "gpu=True requires cogzilla-py to be built with the 'gpu' Cargo feature",
            ));
        }
        let inner = ContextInner::new(cache_mb, disk_cache_dir, disk_cache_mb, gpu)
            .map_err(CogzillaError::new_err)?;
        Ok(Self { inner })
    }

    /// In-memory block cache capacity in MiB.
    #[getter]
    fn cache_mb(&self) -> usize {
        self.inner.cache_bytes / (1024 * 1024)
    }

    /// Whether GPU acceleration was requested.
    #[getter]
    fn gpu(&self) -> bool {
        self.inner.gpu
    }

    /// Explicit idempotent close hook for lifecycle parity with context managers.
    fn close(&self) {}

    fn __enter__(slf: Py<Self>) -> Py<Self> {
        slf
    }

    #[pyo3(signature = (_exc_type=None, _exc_value=None, _traceback=None))]
    fn __exit__(
        &self,
        _exc_type: Option<&Bound<'_, PyAny>>,
        _exc_value: Option<&Bound<'_, PyAny>>,
        _traceback: Option<&Bound<'_, PyAny>>,
    ) -> bool {
        self.close();
        false
    }

    fn __repr__(&self) -> String {
        format!(
            "Context(cache_mb={}, disk_cache_mb={}, gpu={})",
            self.cache_mb(),
            self.inner.disk_cache_bytes / (1024 * 1024),
            self.inner.gpu
        )
    }
}

#[cfg(test)]
mod tests;
