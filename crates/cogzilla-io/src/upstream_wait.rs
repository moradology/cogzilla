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
mod tests {
    use super::*;

    #[tokio::test]
    async fn overlapping_waits_count_union_not_sum() {
        let tracker = Arc::new(UpstreamWaitTracker::new());
        scope_upstream_wait(Arc::clone(&tracker), async {
            let f1 = async {
                let _g = track_upstream_wait();
                tokio::time::sleep(Duration::from_millis(60)).await;
            };
            let f2 = async {
                let _g = track_upstream_wait();
                tokio::time::sleep(Duration::from_millis(60)).await;
            };
            let f3 = async {
                let _g = track_upstream_wait();
                tokio::time::sleep(Duration::from_millis(60)).await;
            };
            tokio::join!(f1, f2, f3);
        })
        .await;
        let waited = tracker.elapsed();
        assert!(
            waited >= Duration::from_millis(45) && waited < Duration::from_millis(130),
            "expected union ~60ms (not 180ms), got {waited:?}"
        );
    }

    #[tokio::test]
    async fn sequential_waits_accumulate_and_exclude_non_wait_gaps() {
        let tracker = Arc::new(UpstreamWaitTracker::new());
        scope_upstream_wait(Arc::clone(&tracker), async {
            {
                let _g = track_upstream_wait();
                tokio::time::sleep(Duration::from_millis(30)).await;
            }
            // Local work gap (not tracked)
            tokio::time::sleep(Duration::from_millis(40)).await;
            {
                let _g = track_upstream_wait();
                tokio::time::sleep(Duration::from_millis(30)).await;
            }
        })
        .await;
        let waited = tracker.elapsed();
        assert!(
            waited >= Duration::from_millis(45) && waited < Duration::from_millis(95),
            "expected ~60ms (excluding 40ms gap), got {waited:?}"
        );
    }

    #[test]
    fn guard_outside_scope_is_inert() {
        let _g = track_upstream_wait();
        assert!(current_upstream_wait_tracker().is_none());
    }

    #[test]
    fn unbalanced_exit_saturates_and_nested_enter_exit_tracks_correctly() {
        let tracker = UpstreamWaitTracker::new();
        assert_eq!(tracker.elapsed(), Duration::ZERO);

        // Exiting without entering must saturate cleanly without panicking.
        tracker.exit();
        tracker.exit();
        assert_eq!(tracker.elapsed(), Duration::ZERO);

        // Nested enter/exit keeps interval open until depth returns to 0.
        tracker.enter();
        tracker.enter();
        let live = tracker.elapsed();
        tracker.exit();
        let still_open = tracker.elapsed();
        assert!(still_open >= live);
        tracker.exit();
        let closed = tracker.elapsed();
        assert!(closed >= still_open);
        // After closing, repeated elapsed() calls stay constant.
        assert_eq!(tracker.elapsed(), closed);
    }

    #[derive(Debug, Default)]
    struct CountingObserver {
        started: std::sync::atomic::AtomicUsize,
        ended: std::sync::atomic::AtomicUsize,
    }

    impl CountingObserver {
        fn counts(&self) -> (usize, usize) {
            let get = |c: &std::sync::atomic::AtomicUsize| c.load(std::sync::atomic::Ordering::SeqCst);
            (get(&self.started), get(&self.ended))
        }
    }

    impl UpstreamWaitObserver for CountingObserver {
        fn wait_started(&self) {
            self.started.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
        fn wait_ended(&self) {
            self.ended.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
    }

    #[test]
    fn observer_hears_each_merged_wait_once_and_nothing_after_finish() {
        let obs = Arc::new(CountingObserver::default());
        let tracker = UpstreamWaitTracker::with_observer(obs.clone());
        tracker.enter();
        tracker.enter();
        tracker.exit();
        assert_eq!(obs.counts(), (1, 0), "overlapping waits are one wait");
        tracker.exit();
        assert_eq!(obs.counts(), (1, 1));

        // A request cancelled mid-fetch: `finish` ends its wait, and the late exit is ignored.
        tracker.enter();
        tracker.finish();
        assert_eq!(obs.counts(), (2, 2));
        tracker.exit();
        tracker.enter();
        assert_eq!(obs.counts(), (2, 2));
    }

    #[tokio::test]
    async fn only_a_contended_lock_counts_as_an_upstream_wait() {
        let mutex = tokio::sync::Mutex::new(());
        let tracker = Arc::new(UpstreamWaitTracker::new());
        scope_upstream_wait(Arc::clone(&tracker), async {
            drop(lock_tracking_upstream_wait(&mutex).await);
            assert_eq!(tracker.elapsed(), Duration::ZERO);

            let held = mutex.lock().await;
            let release = async {
                tokio::time::sleep(Duration::from_millis(40)).await;
                drop(held);
            };
            let (_guard, ()) = tokio::join!(lock_tracking_upstream_wait(&mutex), release);
        })
        .await;
        assert!(tracker.elapsed() >= Duration::from_millis(30));
    }

    #[tokio::test]
    async fn maybe_scope_and_nested_scopes_isolate_trackers() {
        let none_res = maybe_scope_upstream_wait(None, async {
            assert!(current_upstream_wait_tracker().is_none());
            let _g = track_upstream_wait();
            42
        })
        .await;
        assert_eq!(none_res, 42);

        let outer = Arc::new(UpstreamWaitTracker::new());
        let inner = Arc::new(UpstreamWaitTracker::new());
        maybe_scope_upstream_wait(Some(Arc::clone(&outer)), async {
            assert!(Arc::ptr_eq(&current_upstream_wait_tracker().unwrap(), &outer));
            scope_upstream_wait(Arc::clone(&inner), async {
                assert!(Arc::ptr_eq(&current_upstream_wait_tracker().unwrap(), &inner));
                let _g = track_upstream_wait();
            })
            .await;
            // Outer tracker is restored after inner scope exits.
            assert!(Arc::ptr_eq(&current_upstream_wait_tracker().unwrap(), &outer));
        })
        .await;
        assert_eq!(outer.elapsed(), Duration::ZERO);
    }
}
