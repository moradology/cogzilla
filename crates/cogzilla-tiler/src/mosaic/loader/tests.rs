use std::cell::RefCell;
use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::task::{Context, Poll, Waker};

use super::OrderedLoads;

struct GateState {
    ready: bool,
    waker: Option<Waker>,
}

#[derive(Clone)]
struct GateHandle(Rc<RefCell<GateState>>);

impl GateHandle {
    fn new() -> Self {
        Self(Rc::new(RefCell::new(GateState {
            ready: false,
            waker: None,
        })))
    }

    fn release(&self) {
        let mut st = self.0.borrow_mut();
        st.ready = true;
        if let Some(w) = st.waker.take() {
            w.wake();
        }
    }
}

struct TrackedRead {
    id: usize,
    gate: GateHandle,
    polled: bool,
    first_polls: Arc<AtomicUsize>,
    drops: Arc<AtomicUsize>,
}

impl Future for TrackedRead {
    type Output = usize;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        if !self.polled {
            self.polled = true;
            self.first_polls.fetch_add(1, Ordering::SeqCst);
        }
        let mut st = self.gate.0.borrow_mut();
        if st.ready {
            Poll::Ready(self.id)
        } else {
            st.waker = Some(cx.waker().clone());
            Poll::Pending
        }
    }
}

impl Drop for TrackedRead {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::SeqCst);
    }
}

#[tokio::test]
async fn ordered_loads_preserves_order_respects_lowered_bound_and_drops_on_cancel() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let gates: Vec<GateHandle> = (0..5).map(|_| GateHandle::new()).collect();
            let constructed = Arc::new(AtomicUsize::new(0));
            let first_polls = Arc::new(AtomicUsize::new(0));
            let drops = Arc::new(AtomicUsize::new(0));

            let mut loader = OrderedLoads::new((0..5).map(|id| {
                constructed.fetch_add(1, Ordering::SeqCst);
                TrackedRead {
                    id,
                    gate: gates[id].clone(),
                    polled: false,
                    first_polls: Arc::clone(&first_polls),
                    drops: Arc::clone(&drops),
                }
            }));

            // Construction admits nothing.
            assert_eq!(constructed.load(Ordering::SeqCst), 0);

            // Complete rear items (1, 2) BEFORE head (0) — delivery must stay strictly ordered.
            gates[1].release();
            gates[2].release();

            let next0 = tokio::task::spawn_local({
                let g0 = gates[0].clone();
                async move {
                    tokio::task::yield_now().await;
                    g0.release();
                }
            });
            assert_eq!(loader.next(3).await, Some(0));
            next0.await.unwrap();
            assert_eq!(constructed.load(Ordering::SeqCst), 3);
            assert_eq!(first_polls.load(Ordering::SeqCst), 3);
            // Futures 0, 1, and 2 have all completed and been dropped (1 and 2 are buffered
            // outputs inside FuturesOrdered).
            assert_eq!(drops.load(Ordering::SeqCst), 3);

            // Lowering `ahead` to 1 while items 1 and 2 are already buffered
            // must drain item 1 without admitting item 3.
            assert_eq!(loader.next(1).await, Some(1));
            assert_eq!(constructed.load(Ordering::SeqCst), 3);

            // Pull item 2 with ahead=2 -> admits item 3 (still gated), delivers 2.
            assert_eq!(loader.next(2).await, Some(2));
            assert_eq!(constructed.load(Ordering::SeqCst), 4);
            assert_eq!(drops.load(Ordering::SeqCst), 3);

            // Dropping the loader while item 3 is in-flight releases its future/lease
            // immediately and never constructs item 4.
            drop(loader);
            assert_eq!(drops.load(Ordering::SeqCst), 4);
            assert_eq!(constructed.load(Ordering::SeqCst), 4);
        })
        .await;
}
