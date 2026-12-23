use super::*;
use cogzilla_tiler::{UpstreamWaitObserver, UpstreamWaitTracker, scope_upstream_wait};
use futures_util::FutureExt;
use std::pin::pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use tokio::sync::oneshot;

#[derive(Debug, Default)]
struct Waits {
    started: AtomicUsize,
    ended: AtomicUsize,
}

impl Waits {
    fn tracked() -> (Arc<Self>, Arc<UpstreamWaitTracker>) {
        let waits = Arc::new(Self::default());
        let tracker = UpstreamWaitTracker::with_observer(waits.clone());
        (waits, Arc::new(tracker))
    }

    fn counts(&self) -> (usize, usize) {
        let count = |n: &AtomicUsize| n.load(Ordering::SeqCst);
        (count(&self.started), count(&self.ended))
    }
}

impl UpstreamWaitObserver for Waits {
    fn wait_started(&self) {
        self.started.fetch_add(1, Ordering::SeqCst);
    }

    fn wait_ended(&self) {
        self.ended.fetch_add(1, Ordering::SeqCst);
    }
}

#[tokio::test]
async fn pgstac_wait_covers_suspension_but_not_work_or_cache_hits_3479() {
    let (waits, tracker) = Waits::tracked();
    let hit = track_pgstac_wait(async { waits.counts() });
    let during = scope_upstream_wait(Arc::clone(&tracker), hit).await;
    assert_eq!((during, waits.counts()), ((0, 0), (0, 0)), "a cache hit");

    let (answer, rows) = oneshot::channel::<()>();
    let miss = track_pgstac_wait(async {
        let before = waits.counts();
        rows.await.unwrap();
        (before, waits.counts())
    });
    let mut miss = pin!(scope_upstream_wait(tracker, miss));
    assert!(miss.as_mut().now_or_never().is_none());
    assert_eq!(waits.counts(), (1, 0), "suspended on Postgres");
    answer.send(()).unwrap();
    // The wait was not open while the call ran, before or after it was suspended.
    assert_eq!(miss.as_mut().now_or_never(), Some(((0, 0), (1, 1))));
    assert_eq!(waits.counts(), (1, 1));
}

#[tokio::test]
async fn nested_and_cancelled_pgstac_waits_close_once_3479() {
    let (waits, tracker) = Waits::tracked();
    let nested = |rows: oneshot::Receiver<()>| {
        let call = track_pgstac_wait(track_pgstac_wait(async {
            rows.await.unwrap();
            waits.counts()
        }));
        Box::pin(scope_upstream_wait(Arc::clone(&tracker), call))
    };

    let (answer, rows) = oneshot::channel();
    let mut call = nested(rows);
    assert!(call.as_mut().now_or_never().is_none());
    assert_eq!(waits.counts(), (1, 0), "nested waits are one wait");
    answer.send(()).unwrap();
    assert_eq!(call.as_mut().now_or_never(), Some((1, 1)));

    let (_answer, rows) = oneshot::channel();
    let mut call = nested(rows);
    assert!(call.as_mut().now_or_never().is_none());
    assert_eq!(waits.counts(), (2, 1));
    drop(call);
    assert_eq!(waits.counts(), (2, 2), "cancelling closes the wait");
}
