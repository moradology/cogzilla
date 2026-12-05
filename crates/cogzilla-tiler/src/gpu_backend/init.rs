//! Background GPU initialization.
//!
//! Init jobs start on one worker thread, one at a time, so concurrent engines queue behind a
//! single in-flight init instead of each spawning a thread and racing the driver (#2018). An
//! engine picks its backend up from an [`InitSlot`] whenever the init finishes, so a slow init
//! (e.g. a cold shader cache) is never thrown away. Waits are bounded, and return at once when
//! the job in flight has already run that long (a wedged driver), without spawning anything.
//! While it looks wedged, new inits are refused (their slots resolve to "no GPU") rather than
//! queued behind it.

use std::collections::VecDeque;
use std::panic::AssertUnwindSafe;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant};

type InitJob = Box<dyn FnOnce() + Send + 'static>;

struct QueueState {
    jobs: VecDeque<InitJob>,
    running: bool,
    /// When the job now on the worker started.
    busy_since: Option<Instant>,
    /// Last time a job started or a slot resolved.
    progress_at: Option<Instant>,
}

/// Serial init queue drained by one lazily spawned worker thread.
pub(crate) struct InitWorker {
    state: Mutex<QueueState>,
    /// Serializes device creation with teardown of abandoned backends.
    device_lifecycle: Mutex<()>,
    /// Signalled (under `state`) whenever a slot resolves.
    resolved: Condvar,
    /// How long the job in flight may run before the worker counts as stalled.
    stall_after: Duration,
}

impl InitWorker {
    pub(crate) const fn new(stall_after: Duration) -> Self {
        Self {
            state: Mutex::new(QueueState {
                jobs: VecDeque::new(),
                running: false,
                busy_since: None,
                progress_at: None,
            }),
            device_lifecycle: Mutex::new(()),
            resolved: Condvar::new(),
            stall_after,
        }
    }

    fn lock(&self) -> MutexGuard<'_, QueueState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(crate) fn with_device_lifecycle<T>(&self, f: impl FnOnce() -> T) -> T {
        let _guard = self
            .device_lifecycle
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        f()
    }

    #[cfg(test)]
    pub(crate) fn queued(&self) -> usize {
        self.lock().jobs.len()
    }

    /// Whether the job now running has run for `timeout` already (the driver looks wedged).
    fn stalled(st: &QueueState, timeout: Duration) -> bool {
        st.busy_since.is_some_and(|t| t.elapsed() >= timeout)
    }

    fn submit(&'static self, job: InitJob) {
        let mut st = self.lock();
        if Self::stalled(&st, self.stall_after) {
            drop(st);
            tracing::warn!("GPU backend initialization stalled; not queueing another, using CPU");
            // Dropping the unrun job (outside the lock) resolves its slot as "no GPU".
            drop(job);
            return;
        }
        st.jobs.push_back(job);
        if st.running {
            return;
        }
        st.running = true;
        let spawned = std::thread::Builder::new()
            .name("cogzilla-gpu-init".into())
            .spawn(move || self.drain());
        if let Err(e) = spawned {
            st.running = false;
            let dropped = std::mem::take(&mut st.jobs);
            drop(st);
            tracing::warn!("failed to spawn GPU init thread ({e}); falling back to CPU");
            // Dropping an unrun job resolves its slot as "no GPU".
            drop(dropped);
        }
    }

    fn drain(&'static self) {
        loop {
            let job = {
                let mut st = self.lock();
                let Some(job) = st.jobs.pop_front() else {
                    st.running = false;
                    st.busy_since = None;
                    return;
                };
                st.busy_since = Some(Instant::now());
                st.progress_at = st.busy_since;
                job
            };
            if std::panic::catch_unwind(AssertUnwindSafe(job)).is_err() {
                tracing::warn!("GPU backend initialization panicked; falling back to CPU");
            }
        }
    }

    /// Queue `init` and return its slot at once. `init` runs on the worker thread and fills the
    /// slot through its [`Fill`]; it may move the `Fill` to another thread to finish there, which
    /// frees the worker for the next job. The slot resolves when the `Fill` is set or dropped.
    pub(crate) fn start<T, F>(&'static self, init: F) -> InitSlot<T>
    where
        T: Send + Sync + 'static,
        F: FnOnce(Fill<T>) + Send + 'static,
    {
        let cell = Arc::new(SlotCell {
            value: OnceLock::new(),
            resolved: AtomicBool::new(false),
            worker: Some(self),
        });
        let mut fill = Fill { cell: Some(Arc::clone(&cell)), ran: false };
        self.submit(Box::new(move || {
            if !fill.abandoned() {
                fill.ran = true;
                init(fill);
            }
        }));
        InitSlot(cell)
    }

    /// [`Self::start`] `init` and wait for its value (see [`InitSlot::wait_unless_stalled`]).
    /// Returns `None` on stall or panic, and at once (without queueing) when the init in flight
    /// has already run for `timeout`.
    pub(crate) fn run_with_timeout<T, F>(&'static self, timeout: Duration, init: F) -> Option<T>
    where
        T: Send + Sync + 'static,
        F: FnOnce(Fill<T>) + Send + 'static,
    {
        if Self::stalled(&self.lock(), timeout) {
            tracing::warn!(
                timeout_secs = timeout.as_secs_f64(),
                "GPU backend initialization already in flight and stalled; falling back to CPU"
            );
            return None;
        }
        let mut slot = self.start(init);
        if slot.wait_unless_stalled(timeout).is_none() && slot.is_pending() {
            tracing::warn!(
                timeout_secs = timeout.as_secs_f64(),
                "GPU backend initialization timed out; falling back to CPU"
            );
        }
        slot.take()
    }
}

struct SlotCell<T> {
    value: OnceLock<T>,
    resolved: AtomicBool,
    worker: Option<&'static InitWorker>,
}

/// Write end of a pending [`InitSlot`]. Resolves the slot when set or dropped (also when the
/// job is dropped unrun or unwinds), releasing its reference before waking waiters so they can
/// take the slot back.
pub(crate) struct Fill<T> {
    cell: Option<Arc<SlotCell<T>>>,
    /// The init ran. Only then does resolving count as progress: a job refused or skipped
    /// unrun says nothing about a stalled worker.
    ran: bool,
}

impl<T> Fill<T> {
    /// Every other holder dropped the slot: nobody wants the value.
    pub(crate) fn abandoned(&self) -> bool {
        self.cell.as_ref().is_none_or(|c| Arc::strong_count(c) == 1)
    }

    pub(crate) fn set(self, value: Option<T>) {
        if let (Some(value), Some(cell)) = (value, self.cell.as_ref()) {
            let _ = cell.value.set(value);
        }
    }
}

impl<T> Drop for Fill<T> {
    fn drop(&mut self) {
        let Some(cell) = self.cell.take() else {
            return;
        };
        let Some(worker) = cell.worker else {
            cell.resolved.store(true, Ordering::Release);
            return;
        };
        // Release the fill's reference under the queue lock so a waiter can take the slot
        // as soon as it observes resolution. Teardown can join GPU threads, so it must leave
        // the queue available for new submissions and timed waits.
        let mut guard = worker.lock();
        if self.ran {
            guard.progress_at = Some(Instant::now());
        }
        cell.resolved.store(true, Ordering::Release);
        let abandoned = Arc::into_inner(cell).and_then(|cell| cell.value.into_inner());
        drop(guard);
        worker.resolved.notify_all();

        if let Some(value) = abandoned {
            // Device creation and destruction must not overlap (NVIDIA Vulkan, #2018).
            worker.with_device_lifecycle(|| drop(value));
        }
    }
}

/// A value that may arrive later from a background init: empty until then, set at most once.
///
/// Clones share the slot. [`Self::get`] is a single atomic load, cheap enough for every request.
pub struct InitSlot<T>(Arc<SlotCell<T>>);

impl<T> InitSlot<T> {
    fn resolved(value: Option<T>) -> Self {
        let cell = OnceLock::new();
        if let Some(v) = value {
            let _ = cell.set(v);
        }
        Self(Arc::new(SlotCell {
            value: cell,
            resolved: AtomicBool::new(true),
            worker: None,
        }))
    }

    /// A slot that will never be filled.
    pub fn none() -> Self {
        Self::resolved(None)
    }

    /// A slot that is already filled.
    pub fn ready(value: T) -> Self {
        Self::resolved(Some(value))
    }

    /// The value, if the init has finished and produced one.
    #[inline]
    pub fn get(&self) -> Option<&T> {
        self.0.value.get()
    }

    #[inline]
    pub fn is_some(&self) -> bool {
        self.get().is_some()
    }

    #[inline]
    pub fn is_none(&self) -> bool {
        self.get().is_none()
    }

    /// Whether the init is still queued or running.
    pub fn is_pending(&self) -> bool {
        !self.0.resolved.load(Ordering::Acquire)
    }

    /// Wait up to `timeout` for a pending init to finish, then return the value. Returns at
    /// once when the init in flight has already run for `timeout` (the driver looks stalled).
    pub fn wait(&self, timeout: Duration) -> Option<&T> {
        if let Some(worker) = self.0.worker {
            let guard = worker.lock();
            if !InitWorker::stalled(&guard, timeout) {
                let _ = worker
                    .resolved
                    .wait_timeout_while(guard, timeout, |_| self.is_pending())
                    .unwrap_or_else(PoisonError::into_inner);
            }
        }
        self.get()
    }

    /// Wait for a pending init to finish, however long the inits queued ahead of it take, but
    /// give up once `stall` passes with no init starting or finishing (a wedged driver).
    pub fn wait_unless_stalled(&self, stall: Duration) -> Option<&T> {
        if let Some(worker) = self.0.worker {
            let start = Instant::now();
            let mut guard = worker.lock();
            while self.is_pending() {
                let quiet = guard.progress_at.map_or(start, |t| t.max(start)).elapsed();
                if quiet >= stall {
                    break;
                }
                guard = worker
                    .resolved
                    .wait_timeout(guard, stall - quiet)
                    .unwrap_or_else(PoisonError::into_inner)
                    .0;
            }
        }
        self.get()
    }

    /// Mutable access when this handle is the slot's only owner.
    pub fn get_mut(&mut self) -> Option<&mut T> {
        Arc::get_mut(&mut self.0)?.value.get_mut()
    }

    /// Move the value out when this handle is the slot's only owner.
    pub fn take(&mut self) -> Option<T> {
        Arc::get_mut(&mut self.0)?.value.take()
    }
}

impl<T: Clone> InitSlot<T> {
    pub fn cloned(&self) -> Option<T> {
        self.get().cloned()
    }
}

impl<U: ?Sized> InitSlot<Arc<U>> {
    #[inline]
    pub fn as_deref(&self) -> Option<&U> {
        self.get().map(|v| &**v)
    }
}

impl<T> Clone for InitSlot<T> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl<T> Default for InitSlot<T> {
    fn default() -> Self {
        Self::none()
    }
}

impl<T> From<Option<T>> for InitSlot<T> {
    fn from(value: Option<T>) -> Self {
        Self::resolved(value)
    }
}

impl<T> std::fmt::Debug for InitSlot<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let state = if self.is_some() {
            "ready"
        } else if self.is_pending() {
            "pending"
        } else {
            "none"
        };
        f.write_str(state)
    }
}
