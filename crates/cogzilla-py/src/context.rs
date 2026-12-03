//! `os.fork()`-safe PID-keyed Tokio runtime and shared [`PyContext`] (zero `unsafe`).
//!
//! PyTorch `DataLoader(num_workers > 0)` forks Python processes on Linux/macOS by default.
//! Dropping an inherited Tokio `Runtime` or `reqwest` HTTP pool in a child process would close
//! the parent's shared kqueue/epoll descriptors or deadlock waiting on dead worker threads, and
//! sharing a parent's [`DiskBlockCache`] directory across N forked children would cause races and
//! N× disk amplification.
//!
//! [`ForkSafeRuntime`] and [`ContextInner`] track the owning PID and, on mismatch after
//! `os.fork()`, `std::mem::forget` the inherited pre-fork handles without dropping them, then
//! lazily initialize a fresh child-local Tokio runtime, `CogStore`, HTTP connection pool, and
//! `TilerContext` with the shared tier-2 [`DiskBlockCache`] disabled.
//!
//! **Best practice for PyTorch `DataLoader`:** prefer `multiprocessing_context="spawn"` (or
//! construct `Context` and open readers inside `worker_init_fn`) so each worker starts with a
//! clean address space and independent cache budget.

use std::future::Future;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

use cogzilla_tiler::{CogStore, DiskBlockCache, TilerContext};
use parking_lot::Mutex;
#[cfg(not(feature = "gpu"))]
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::error::CogzillaError;
use crate::store::PyByteStore;

struct RuntimeState {
    pid: u32,
    rt: Option<Arc<tokio::runtime::Runtime>>,
}

/// PID-keyed Tokio runtime wrapper that safely survives `os.fork()`.
pub struct ForkSafeRuntime {
    state: Mutex<RuntimeState>,
}

impl ForkSafeRuntime {
    pub fn new() -> Result<Self, String> {
        let rt = Self::build_runtime()?;
        Ok(Self {
            state: Mutex::new(RuntimeState {
                pid: std::process::id(),
                rt: Some(Arc::new(rt)),
            }),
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
    /// If `os.fork()` occurred since creation, forgets the inherited handle without dropping it
    /// and initializes a fresh runtime in the child process.
    pub fn handle(&self) -> Result<Arc<tokio::runtime::Runtime>, String> {
        let current_pid = std::process::id();
        let mut guard = self.state.lock();
        if guard.pid != current_pid {
            // Leak the inherited pre-fork `Arc<Runtime>` so the child never closes parent
            // kqueue/epoll file descriptors or joins dead pre-fork threads.
            if let Some(old_rt) = guard.rt.take() {
                std::mem::forget(old_rt);
            }
            let fresh = Arc::new(Self::build_runtime()?);
            guard.pid = current_pid;
            guard.rt = Some(Arc::clone(&fresh));
            return Ok(fresh);
        }
        if let Some(ref rt) = guard.rt {
            return Ok(Arc::clone(rt));
        }
        let fresh = Arc::new(Self::build_runtime()?);
        guard.rt = Some(Arc::clone(&fresh));
        Ok(fresh)
    }

    /// Run `fut` to completion on the current process's Tokio runtime.
    pub fn block_on<F: Future>(&self, fut: F) -> Result<F::Output, String> {
        let rt = self.handle()?;
        Ok(rt.block_on(fut))
    }

    /// Current PID recorded by this runtime (useful for diagnostics and tests).
    pub fn owner_pid(&self) -> u32 {
        self.state.lock().pid
    }
}

type PidTilerState = (u32, Arc<CogStore>, Arc<TilerContext<PyByteStore>>);

/// Shared execution context holding block caches, connection pools, optional tier-2 disk cache,
/// and a `fork()`-safe Tokio runtime.
#[derive(Clone)]
pub struct ContextInner {
    pub cache_bytes: usize,
    pub disk_cache_dir: Option<PathBuf>,
    pub disk_cache_bytes: u64,
    pub gpu: bool,
    pub runtime: Arc<ForkSafeRuntime>,
    /// PID-keyed `(pid, Arc<CogStore>, Arc<TilerContext<PyByteStore>>)` so forked children also
    /// get a fresh HTTP connection pool / store rather than sharing pre-fork sockets.
    tiler_state: Arc<Mutex<PidTilerState>>,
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
        let pid = std::process::id();
        Ok(Self {
            cache_bytes,
            disk_cache_dir,
            disk_cache_bytes,
            gpu,
            runtime,
            tiler_state: Arc::new(Mutex::new((pid, cog_store, tiler))),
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
            TilerContext::new_with_gpu(py_store, cache_bytes, None)
        };
        #[cfg(feature = "gpu")]
        if gpu && tiler.gpu.is_none() {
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
        let pid = std::process::id();
        let mut guard = self.tiler_state.lock();
        if guard.0 != pid {
            let (cog_store, tiler) = Self::build_tiler(self.cache_bytes, None, 0, self.gpu)?;
            let old = std::mem::replace(&mut *guard, (pid, Arc::clone(&cog_store), Arc::clone(&tiler)));
            // Avoid dropping pre-fork reqwest/tokio pools or DiskBlockCache handles in a forked child.
            std::mem::forget(old);
            return Ok((cog_store, tiler));
        }
        Ok((Arc::clone(&guard.1), Arc::clone(&guard.2)))
    }

    #[cfg(test)]
    pub(crate) fn simulate_fork_pid(&self) {
        {
            let mut rt_guard = self.runtime.state.lock();
            rt_guard.pid = rt_guard.pid.wrapping_add(1);
        }
        {
            let mut tiler_guard = self.tiler_state.lock();
            tiler_guard.0 = tiler_guard.0.wrapping_add(1);
        }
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
        {
            // Simulate a child process after os.fork() by mutating recorded PID.
            let mut guard = rt.state.lock();
            guard.pid = guard.pid.wrapping_add(1);
        }
        let val = rt.block_on(async { 99u32 }).expect("rebuild after fork");
        assert_eq!(val, 99);
        assert_eq!(rt.owner_pid(), std::process::id());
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
