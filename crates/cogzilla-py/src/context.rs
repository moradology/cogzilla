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

use cogzilla_tiler::{CogStore, DiskBlockCache, TilerContext};
use parking_lot::Mutex;
#[cfg(not(feature = "gpu"))]
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::error::CogzillaError;
use crate::store::PyByteStore;

struct PidSlot<T> {
    pid: AtomicU32,
    state: Mutex<Option<T>>,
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

// SAFETY: `PidSlot<T>` holds an `AtomicU32` and a `Mutex<Option<T>>`, which are `Send + Sync`
// whenever `T: Send`. `ForkSafe<T>` only shares `&PidSlot<T>` while alive and only frees a slot
// in `Drop` when `&mut self` guarantees exclusive access and the slot belongs to the current PID.
unsafe impl<T: Send> Send for ForkSafe<T> {}
// SAFETY: See `Send` impl above.
unsafe impl<T: Send> Sync for ForkSafe<T> {}

impl<T> ForkSafe<T> {
    pub(crate) fn new(value: T) -> Self {
        let slot = Box::into_raw(Box::new(PidSlot {
            pid: AtomicU32::new(std::process::id()),
            state: Mutex::new(Some(value)),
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
    fn current_slot(&self) -> &PidSlot<T> {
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
                state: Mutex::new(None),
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

    /// Return the current process's value without initializing or touching any inherited pre-fork
    /// lock. Returns `None` if `os.fork()` occurred and no child value has been installed yet.
    pub(crate) fn try_get_current(&self) -> Option<T>
    where
        T: Clone,
    {
        let current_pid = std::process::id();
        let ptr = self.slot.load(Ordering::Acquire);
        // SAFETY: See `current_slot`.
        let slot = unsafe { &*ptr };
        if slot.pid.load(Ordering::Relaxed) != current_pid {
            return None;
        }
        slot.state.lock().clone()
    }

    /// Install a freshly built value for the current process (or return the value already
    /// installed by a racing thread in the same process).
    pub(crate) fn install_current(&self, value: T) -> T
    where
        T: Clone,
    {
        let slot = self.current_slot();
        let mut guard = slot.state.lock();
        if let Some(ref existing) = *guard {
            return existing.clone();
        }
        *guard = Some(value.clone());
        value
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

    #[cfg(test)]
    pub(crate) fn lock_active_slot_for_test(&self) -> parking_lot::MutexGuard<'_, Option<T>> {
        let ptr = self.slot.load(Ordering::Acquire);
        // SAFETY: See `current_slot`.
        unsafe { (*ptr).state.lock() }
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
    state: ForkSafe<Arc<tokio::runtime::Runtime>>,
}

impl ForkSafeRuntime {
    pub fn new() -> Result<Self, String> {
        let rt = Self::build_runtime()?;
        Ok(Self {
            state: ForkSafe::new(Arc::new(rt)),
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
        self.state.get_or_init(|| Ok(Arc::new(Self::build_runtime()?)))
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

type PidTilerState = (Arc<CogStore>, Arc<TilerContext<PyByteStore>>);

/// Shared execution context holding block caches, connection pools, optional tier-2 disk cache,
/// and a `fork()`-safe Tokio runtime.
#[derive(Clone)]
pub struct ContextInner {
    pub cache_bytes: usize,
    pub disk_cache_dir: Option<PathBuf>,
    pub disk_cache_bytes: u64,
    pub gpu: bool,
    pub runtime: Arc<ForkSafeRuntime>,
    /// PID-keyed `(Arc<CogStore>, Arc<TilerContext<PyByteStore>>)` so forked children also
    /// get a fresh HTTP connection pool / store rather than sharing pre-fork sockets or locks.
    tiler_state: Arc<ForkSafe<PidTilerState>>,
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
        let (cog_store, tiler) =
            Self::build_tiler(cache_bytes, disk_cache_dir.as_deref(), disk_cache_bytes, gpu)?;
        Ok(Self {
            cache_bytes,
            disk_cache_dir,
            disk_cache_bytes,
            gpu,
            runtime,
            tiler_state: Arc::new(ForkSafe::new((cog_store, tiler))),
        })
    }

    fn build_tiler(
        cache_bytes: usize,
        disk_cache_dir: Option<&std::path::Path>,
        disk_cache_bytes: u64,
        gpu: bool,
    ) -> Result<(Arc<CogStore>, Arc<TilerContext<PyByteStore>>), String> {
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
        let cog_store = Arc::new(cog_store);
        let py_store = PyByteStore::native(Arc::clone(&cog_store));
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
        let tiler = Arc::new(tiler);
        Ok((cog_store, tiler))
    }

    /// Return the current process's `(Arc<CogStore>, Arc<TilerContext<PyByteStore>>)`,
    /// automatically rebuilding after `os.fork()`.
    ///
    /// In forked child processes, the shared tier-2 [`DiskBlockCache`] is disabled so N forked
    /// workers (e.g. PyTorch `DataLoader`) never race on or delete each other's cache files or
    /// multiply disk usage by N.
    pub fn current_tiler(&self) -> Result<(Arc<CogStore>, Arc<TilerContext<PyByteStore>>), String> {
        self.tiler_state
            .get_or_init(|| Self::build_tiler(self.cache_bytes, None, 0, self.gpu))
    }

    #[cfg(test)]
    pub(crate) fn simulate_fork_pid(&self) {
        self.runtime.state.simulate_fork_pid();
        self.tiler_state.simulate_fork_pid();
    }

    pub fn tiler(&self) -> Result<Arc<TilerContext<PyByteStore>>, String> {
        Ok(self.current_tiler()?.1)
    }

    pub fn cog_store(&self) -> Result<Arc<CogStore>, String> {
        Ok(self.current_tiler()?.0)
    }

    /// Run an async future to completion while releasing the Python GIL (`py.allow_threads`).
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
        let res = py.detach(move || rt.block_on(fut));
        match res {
            Ok(Ok(val)) => Ok(val),
            Ok(Err(e)) => Err(map_err(e)),
            Err(rt_err) => Err(CogzillaError::new_err(rt_err)),
        }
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
#[pyclass(name = "Context")]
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
        disk_cache_dir: Option<String>,
        disk_cache_mb: u64,
        gpu: bool,
    ) -> PyResult<Self> {
        #[cfg(not(feature = "gpu"))]
        if gpu {
            return Err(PyValueError::new_err(
                "gpu=True requires cogzilla-py to be built with the 'gpu' Cargo feature",
            ));
        }
        let dir = disk_cache_dir.map(PathBuf::from);
        let inner =
            ContextInner::new(cache_mb, dir, disk_cache_mb, gpu).map_err(CogzillaError::new_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn cache_mb(&self) -> usize {
        self.inner.cache_bytes / (1024 * 1024)
    }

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
mod tests {
    use super::*;

    #[test]
    fn fork_safe_runtime_tracks_pid_and_executes() {
        let rt = ForkSafeRuntime::new().expect("rt");
        assert_eq!(rt.owner_pid(), std::process::id());
        let val = rt.block_on(async { 40usize + 2 }).expect("block_on");
        assert_eq!(val, 42);
    }

    #[test]
    fn fork_safe_runtime_rebuilds_on_simulated_pid_mismatch() {
        let rt = ForkSafeRuntime::new().expect("rt");
        // Simulate a child process after os.fork() by mutating recorded PID.
        rt.state.simulate_fork_pid();
        let val = rt.block_on(async { 99u32 }).expect("rebuild after fork");
        assert_eq!(val, 99);
        assert_eq!(rt.owner_pid(), std::process::id());
    }

    #[test]
    fn fork_safe_survives_locked_parent_mutex_and_child_drop() {
        use std::sync::atomic::AtomicBool;

        struct DropFlag(Arc<AtomicBool>);
        impl Drop for DropFlag {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
            }
        }

        // 1. Even if a parent thread held the mutex at fork(), child access must not deadlock
        //    and must rebuild fresh state without touching or dropping the inherited slot.
        let rt = ForkSafeRuntime::new().expect("rt");
        let leaked_guard = rt.state.lock_active_slot_for_test();
        rt.state.simulate_fork_pid();
        // Keep the old slot's mutex permanently locked (simulating a dead parent thread).
        std::mem::forget(leaked_guard);

        let val = rt
            .block_on(async { 123u32 })
            .expect("child runtime must not deadlock on parent-held mutex");
        assert_eq!(val, 123);
        assert_eq!(rt.owner_pid(), std::process::id());

        // 2. Dropping an inherited ForkSafe<T> in a child process must never run T::drop
        //    and must never touch a parent-held mutex.
        let dropped = Arc::new(AtomicBool::new(false));
        let cell = ForkSafe::new(DropFlag(Arc::clone(&dropped)));
        let cell_guard = cell.lock_active_slot_for_test();
        cell.simulate_fork_pid();
        std::mem::forget(cell_guard);
        drop(cell);
        assert!(
            !dropped.load(Ordering::SeqCst),
            "dropping an inherited pre-fork slot in a child must not drop inner state"
        );

        // 3. Dropping a same-process ForkSafe<T> must drop inner state normally.
        let dropped_same = Arc::new(AtomicBool::new(false));
        let cell_same = ForkSafe::new(DropFlag(Arc::clone(&dropped_same)));
        drop(cell_same);
        assert!(
            dropped_same.load(Ordering::SeqCst),
            "dropping a same-process slot must drop inner state normally"
        );
    }

    #[test]
    fn context_fork_rebuilds_tiler_and_disables_disk_cache() {
        let dir = std::env::temp_dir().join(format!(
            "cogzilla_py_ctx_fork_disk_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("create disk cache dir");

        let ctx = ContextInner::new(16, Some(dir.clone()), 4, false).expect("context");
        let (store_before, tiler_before) = ctx.current_tiler().expect("tiler before fork");
        assert!(
            store_before.disk_cache.is_some(),
            "parent context must enable DiskBlockCache when disk_cache_dir and disk_cache_mb > 0"
        );

        // Simulate os.fork() in child process.
        ctx.simulate_fork_pid();

        let (store_after, tiler_after) = ctx.current_tiler().expect("tiler after fork");
        assert!(
            !Arc::ptr_eq(&store_before, &store_after),
            "forked child must rebuild a fresh CogStore"
        );
        assert!(
            !Arc::ptr_eq(&tiler_before, &tiler_after),
            "forked child must rebuild a fresh TilerContext"
        );
        assert!(
            store_after.disk_cache.is_none(),
            "forked child must disable shared DiskBlockCache to prevent cross-worker races"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn context_gpu_false_disables_tiler_gpu() {
        let ctx = ContextInner::new(16, None, 0, false).expect("cpu context");
        assert!(!ctx.gpu);
        let tiler = ctx.tiler().expect("tiler");
        assert!(tiler.gpu.is_none());
    }

    #[cfg(not(feature = "gpu"))]
    #[test]
    fn context_gpu_true_without_feature_is_rejected() {
        let err = ContextInner::new(16, None, 0, true)
            .err()
            .expect("gpu=true must fail without gpu feature");
        assert!(err.contains("gpu"), "unexpected error: {err}");

        Python::initialize();
        Python::attach(|py| {
            let py_err = PyContext::new(16, None, 0, true)
                .err()
                .expect("PyContext(gpu=True) must raise ValueError without gpu feature");
            assert!(py_err.is_instance_of::<PyValueError>(py));
        });
    }
}
