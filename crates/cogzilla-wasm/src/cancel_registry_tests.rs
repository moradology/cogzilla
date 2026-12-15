use std::future::Future;
use std::task::{Context, Poll, Waker};

use crate::cancel_registry::ActiveRenderRegistry;

#[test]
fn immediate_cancel_same_tick_reuse_and_cancel_biased_select_1664() {
    let reg = ActiveRenderRegistry::new();
    let mut cx = Context::from_waker(Waker::noop());

    // 1. Synchronous registration: cancel BEFORE first poll must return true and abort.
    let mut f_imm = Box::pin(
        reg.start(
            1,
            futures_util::future::pending::<Result<u32, &'static str>>(),
            || "aborted",
        )
        .expect("initial registration must succeed"),
    );
    assert_eq!(reg.active_len(), 1);
    assert!(reg.cancel(1), "cancel before first poll must succeed");
    assert!(
        !reg.cancel(1),
        "second cancel for same id must return false"
    );
    assert_eq!(reg.active_len(), 0);
    assert_eq!(f_imm.as_mut().poll(&mut cx), Poll::Ready(Err("aborted")));
    drop(f_imm);

    // 2. Same-tick request_id reuse after cancel, BEFORE repolling the old future.
    let mut f1 = Box::pin(
        reg.start(
            7,
            futures_util::future::pending::<Result<u32, &'static str>>(),
            || "aborted",
        )
        .unwrap(),
    );
    assert!(matches!(f1.as_mut().poll(&mut cx), Poll::Pending));
    // Live duplicate must still be rejected.
    assert!(
        reg.start(
            7,
            futures_util::future::pending::<Result<u32, &'static str>>(),
            || "aborted"
        )
        .is_err()
    );
    assert!(reg.cancel(7));
    assert!(!reg.cancel(7));

    // Reuse id 7 immediately without polling f1.
    let mut f2 = Box::pin(
        reg.start(
            7,
            futures_util::future::pending::<Result<u32, &'static str>>(),
            || "aborted",
        )
        .expect("same-tick reuse after cancel must succeed"),
    );
    assert!(matches!(f2.as_mut().poll(&mut cx), Poll::Pending));
    assert_eq!(reg.active_len(), 1);

    // Repoll and drop f1 (runs old CancelGuard::drop): must NOT remove f2.
    assert_eq!(f1.as_mut().poll(&mut cx), Poll::Ready(Err("aborted")));
    drop(f1);
    assert_eq!(reg.active_len(), 1);
    assert!(reg.cancel(7), "f2 must remain registered and cancelable");
    assert_eq!(f2.as_mut().poll(&mut cx), Poll::Ready(Err("aborted")));
    drop(f2);
    assert_eq!(reg.active_len(), 0);

    // 3. Simultaneous readiness: cancel_fut must beat an already-ready render future.
    let mut f_ready = Box::pin(
        reg.start(
            9,
            std::future::ready(Ok::<u32, &'static str>(42)),
            || "aborted",
        )
        .unwrap(),
    );
    assert!(reg.cancel(9));
    assert_eq!(
        f_ready.as_mut().poll(&mut cx),
        Poll::Ready(Err("aborted")),
        "cancelled render must reject with abort even when inner future is ready"
    );
    drop(f_ready);
    assert_eq!(reg.active_len(), 0);
}

#[test]
fn metadata_fetch_id_is_scoped_to_its_poll_and_restored_after_reentry() {
    use crate::cancel_registry::current_request_id;

    let reg = ActiveRenderRegistry::new();
    let inner = reg
        .start(
            2,
            async {
                assert_eq!(current_request_id(), Some(2));
                Ok(())
            },
            || "aborted",
        )
        .unwrap();
    let mut outer = Box::pin(
        reg.start(
            1,
            async {
                assert_eq!(current_request_id(), Some(1));
                inner.await?;
                assert_eq!(current_request_id(), Some(1));
                std::future::pending::<Result<(), &str>>().await
            },
            || "aborted",
        )
        .unwrap(),
    );
    let mut cx = Context::from_waker(Waker::noop());
    assert_eq!(current_request_id(), None);
    assert_eq!(outer.as_mut().poll(&mut cx), Poll::Pending);
    assert_eq!(current_request_id(), None);
    assert!(reg.cancel(1));
    assert_eq!(outer.as_mut().poll(&mut cx), Poll::Ready(Err("aborted")));
    assert_eq!(current_request_id(), None);
    assert_eq!(reg.active_len(), 0);
}
