//! Per-request upstream I/O wait tracking (#1212).
//!
//! Tracks the exact wall-clock **union** of active upstream network waits (and remote singleflight
//! waits) inside a scoped async HTTP request so HTTP admission control (`cogzilla-api::aimd`)
//! measures local server saturation rather than origin round-trip latency.

use std::future::Future;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

#[derive(Debug, Default)]
struct WaitState {
    active: usize,
    span_start: Option<Instant>,
    total: Duration,
}

/// Tracks the wall-clock union of active upstream wait spans for a single HTTP request.
#[derive(Debug, Default)]
pub struct UpstreamWaitTracker {
    state: Mutex<WaitState>,
}

impl UpstreamWaitTracker {
    /// Create a new empty tracker for an incoming request.
    pub fn new() -> Self {
        Self::default()
    }

    /// Begin an upstream wait span; paired with [`UpstreamWaitGuard::drop`].
    pub fn enter(self: &Arc<Self>) -> UpstreamWaitGuard {
        let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if st.active == 0 {
            st.span_start = Some(Instant::now());
        }
        st.active += 1;
        UpstreamWaitGuard {
            tracker: Arc::clone(self),
        }
    }

    /// Total wall-clock duration spent waiting on upstream I/O so far.
    pub fn elapsed(&self) -> Duration {
        let st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let live = st.span_start.map_or(Duration::ZERO, |t0| t0.elapsed());
        st.total.saturating_add(live)
    }
}

/// RAII guard that closes an active upstream wait span on drop (including cancellation).
#[derive(Debug)]
pub struct UpstreamWaitGuard {
    tracker: Arc<UpstreamWaitTracker>,
}

impl Drop for UpstreamWaitGuard {
    fn drop(&mut self) {
        let mut st = self
            .tracker
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        st.active = st.active.saturating_sub(1);
        if st.active == 0
            && let Some(t0) = st.span_start.take()
        {
            st.total = st.total.saturating_add(t0.elapsed());
        }
    }
}

tokio::task_local! {
    static CURRENT_UPSTREAM_WAIT: Arc<UpstreamWaitTracker>;
}

/// Run `fut` with `tracker` installed as the task-local upstream wait accumulator.
pub async fn scope_upstream_wait<F: Future>(
    tracker: Arc<UpstreamWaitTracker>,
    fut: F,
) -> F::Output {
    CURRENT_UPSTREAM_WAIT.scope(tracker, fut).await
}

/// Enter an upstream wait span on the current request's tracker, if any.
/// Returns `None` outside a [`scope_upstream_wait`] scope (zero overhead).
#[inline]
pub fn enter_upstream_wait() -> Option<UpstreamWaitGuard> {
    CURRENT_UPSTREAM_WAIT
        .try_with(UpstreamWaitTracker::enter)
        .ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn overlapping_waits_measure_wall_clock_union_not_sum() {
        let tracker = Arc::new(UpstreamWaitTracker::new());
        let t_ref = Arc::clone(&tracker);
        scope_upstream_wait(tracker, async move {
            let f1 = async {
                let _g = enter_upstream_wait();
                tokio::time::sleep(Duration::from_millis(60)).await;
            };
            let f2 = async {
                let _g = enter_upstream_wait();
                tokio::time::sleep(Duration::from_millis(60)).await;
            };
            tokio::join!(f1, f2);
        })
        .await;
        let waited = t_ref.elapsed();
        assert!(
            waited >= Duration::from_millis(45) && waited < Duration::from_millis(110),
            "expected ~60ms union (not ~120ms sum), got {waited:?}"
        );
    }
}
