//! Task-local wall-clock tracker for upstream network I/O waits.
//!
//! Allows callers (such as admission controllers or telemetry hooks) to distinguish time spent
//! waiting on remote origins (HTTP/S3/GCS/Azure range GETs, retries, upstream limiter queues, and
//! remote singleflight/coalescer waits) from local compute saturation (CPU decode, resampling,
//! encoding, or blocking-pool/GPU queueing).
//!
//! Concurrent overlapping waits (for example, parallel range GETs via `JoinSet` or `join_all`
//! sharing the same tracker) are merged into their non-overlapping wall-clock union via an
//! active-depth counter so `N` parallel 250 ms fetches count as 250 ms, not `N × 250 ms`.

use std::future::Future;
use std::sync::Arc;
use std::time::{Duration, Instant};

use parking_lot::Mutex;

#[derive(Debug, Default)]
struct WaitState {
    active: usize,
    started: Option<Instant>,
    total: Duration,
    finished: bool,
}

/// Told when a request starts and stops waiting on upstream I/O, so an admission controller can
/// tell requests that are using the server from requests that are only waiting on an origin.
///
/// Called with the tracker's lock held: implementations must not block or call back into it.
pub trait UpstreamWaitObserver: std::fmt::Debug + Send + Sync {
    /// The request now has at least one upstream wait open.
    fn wait_started(&self);
    /// The request has no upstream wait open any more.
    fn wait_ended(&self);
}

/// Accumulates non-overlapping wall-clock time spent waiting on upstream network I/O for a
/// single logical request.
#[derive(Debug, Default)]
pub struct UpstreamWaitTracker {
    state: Mutex<WaitState>,
    observer: Option<Arc<dyn UpstreamWaitObserver>>,
}

impl UpstreamWaitTracker {
    /// Create a new zeroed tracker.
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a tracker that reports the start and end of each wait to `observer`.
    pub fn with_observer(observer: Arc<dyn UpstreamWaitObserver>) -> Self {
        Self {
            observer: Some(observer),
            ..Self::default()
        }
    }

    /// Mark the start of an upstream I/O wait interval.
    #[inline]
    pub fn enter(&self) {
        let mut st = self.state.lock();
        if st.active == 0 {
            st.started = Some(Instant::now());
            if !st.finished
                && let Some(observer) = &self.observer
            {
                observer.wait_started();
            }
        }
        st.active = st.active.saturating_add(1);
    }

    /// Mark the end of an upstream I/O wait interval.
    #[inline]
    pub fn exit(&self) {
        let mut st = self.state.lock();
        st.active = st.active.saturating_sub(1);
        if st.active == 0
            && let Some(started) = st.started.take()
        {
            st.total += started.elapsed();
            if !st.finished
                && let Some(observer) = &self.observer
            {
                observer.wait_ended();
            }
        }
    }

    /// Close the tracker when its request ends and return the total wait, like [`Self::elapsed`].
    ///
    /// A cancelled request can leave a fetch task behind that still holds the tracker. Its open wait
    /// is reported as ended here, and the observer hears nothing after this.
    pub fn finish(&self) -> Duration {
        let mut st = self.state.lock();
        if !st.finished
            && st.started.is_some()
            && let Some(observer) = &self.observer
        {
            observer.wait_ended();
        }
        st.finished = true;
        st.total + st.started.map_or(Duration::ZERO, |s| s.elapsed())
    }

    /// Return total accumulated non-overlapping upstream wait duration so far (including any
    /// currently open wait interval).
    #[inline]
    pub fn elapsed(&self) -> Duration {
        let st = self.state.lock();
        let mut total = st.total;
        if st.active > 0
            && let Some(started) = st.started
        {
            total += started.elapsed();
        }
        total
    }
}

/// RAII guard that closes an upstream I/O wait interval on drop (cancel-safe).
#[derive(Debug)]
pub struct UpstreamWaitGuard {
    tracker: Option<Arc<UpstreamWaitTracker>>,
}

impl Drop for UpstreamWaitGuard {
    fn drop(&mut self) {
        if let Some(tracker) = self.tracker.take() {
            tracker.exit();
        }
    }
}

tokio::task_local! {
    static CURRENT_TRACKER: Arc<UpstreamWaitTracker>;
}

/// Run `fut` with `tracker` installed as the task-local [`UpstreamWaitTracker`].
pub fn scope_upstream_wait<F: Future>(
    tracker: Arc<UpstreamWaitTracker>,
    fut: F,
) -> impl Future<Output = F::Output> {
    CURRENT_TRACKER.scope(tracker, fut)
}

/// Run `fut` with `tracker` installed if `Some`, or directly if `None`.
pub async fn maybe_scope_upstream_wait<F: Future>(
    tracker: Option<Arc<UpstreamWaitTracker>>,
    fut: F,
) -> F::Output {
    match tracker {
        Some(t) => CURRENT_TRACKER.scope(t, fut).await,
        None => fut.await,
    }
}

/// Return the currently installed task-local [`UpstreamWaitTracker`], if any.
#[inline]
pub fn current_upstream_wait_tracker() -> Option<Arc<UpstreamWaitTracker>> {
    CURRENT_TRACKER.try_with(Arc::clone).ok()
}

/// Begin an upstream I/O wait interval on the current task's tracker, if one is installed.
///
/// Zero-cost when no tracker is installed (returns an inert guard).
#[inline]
pub fn track_upstream_wait() -> UpstreamWaitGuard {
    let tracker = current_upstream_wait_tracker();
    if let Some(ref t) = tracker {
        t.enter();
    }
    UpstreamWaitGuard { tracker }
}

/// Lock a mutex that its holder keeps across an upstream fetch, counting the time queued behind
/// that holder as an upstream wait. An uncontended lock records nothing.
pub async fn lock_tracking_upstream_wait<T>(
    mutex: &tokio::sync::Mutex<T>,
) -> tokio::sync::MutexGuard<'_, T> {
    if let Ok(guard) = mutex.try_lock() {
        return guard;
    }
    let _upstream_wait = track_upstream_wait();
    mutex.lock().await
}

#[cfg(test)]
mod tests;
