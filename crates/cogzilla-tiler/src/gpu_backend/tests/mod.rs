mod advanced_parity;
mod bbox_receipts_and_validity;
mod conformance;
mod core;
mod diff_fuzz;
mod render_modes;
mod stats_and_terrain;

use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use super::init::InitWorker;

type Gate = Arc<(Mutex<bool>, Condvar)>;

fn gate() -> Gate {
    Arc::new((Mutex::new(false), Condvar::new()))
}

fn wait_gate(gate: &Gate) {
    let (lock, cvar) = &**gate;
    let mut released = lock.lock().unwrap_or_else(|e| e.into_inner());
    while !*released {
        released = cvar.wait(released).unwrap_or_else(|e| e.into_inner());
    }
}

fn release_gate(gate: &Gate) {
    let (lock, cvar) = &**gate;
    *lock.lock().unwrap_or_else(|e| e.into_inner()) = true;
    cvar.notify_all();
}

#[test]
fn run_with_init_timeout_returns_some_when_init_finishes_in_time() {
    static WORKER: InitWorker = InitWorker::new(Duration::from_secs(10));
    let result = WORKER.run_with_timeout(Duration::from_secs(1), |fill| fill.set(Some(42u32)));
    assert_eq!(result, Some(42));
}

#[test]
fn run_with_init_timeout_returns_none_promptly_when_init_stalls() {
    static WORKER: InitWorker = InitWorker::new(Duration::from_secs(10));
    let gate = gate();
    let gate_worker = Arc::clone(&gate);

    let start = Instant::now();
    let result = WORKER.run_with_timeout(Duration::from_millis(50), move |fill| {
        wait_gate(&gate_worker);
        fill.set(Some(42u32));
    });
    let elapsed = start.elapsed();

    assert_eq!(result, None);
    assert!(
        elapsed >= Duration::from_millis(40) && elapsed < Duration::from_secs(1),
        "expected prompt timeout near 50ms, elapsed={elapsed:?}"
    );

    // Release the stalled worker thread so it exits cleanly.
    release_gate(&gate);
}

#[test]
fn run_with_init_timeout_second_caller_behind_stalled_init_returns_without_queueing() {
    static WORKER: InitWorker = InitWorker::new(Duration::from_millis(50));
    let gate = gate();

    // First caller stalls inside init.
    let gate_first = Arc::clone(&gate);
    let first = WORKER.run_with_timeout(Duration::from_millis(50), move |fill| {
        wait_gate(&gate_first);
        fill.set(Some(1u32));
    });
    assert_eq!(first, None);

    // The init in flight has run longer than the second caller's timeout, so the second caller
    // uses CPU at once and queues nothing behind the stalled init.
    let start = Instant::now();
    let second = WORKER.run_with_timeout(Duration::from_millis(20), |fill| fill.set(Some(2u32)));
    let elapsed = start.elapsed();

    assert_eq!(second, None);
    assert!(
        elapsed < Duration::from_millis(20),
        "second caller should not wait behind a stalled init, elapsed={elapsed:?}"
    );
    assert_eq!(
        WORKER.queued(),
        0,
        "second caller must not queue another init"
    );

    // A background start is refused too: its slot resolves to no GPU instead of waiting forever.
    let background = WORKER.start(|fill| fill.set(Some(3u32)));
    assert!(!background.is_pending() && background.is_none());
    assert_eq!(
        WORKER.queued(),
        0,
        "a stalled worker must not queue background inits"
    );

    release_gate(&gate);
}

#[test]
fn run_with_init_timeout_returns_none_when_init_panics() {
    static WORKER: InitWorker = InitWorker::new(Duration::from_secs(10));
    let start = Instant::now();
    let result: Option<u32> = WORKER.run_with_timeout(Duration::from_secs(5), |_| {
        panic!("simulated GPU driver panic during init");
    });
    let elapsed = start.elapsed();

    assert_eq!(result, None);
    assert!(
        elapsed < Duration::from_secs(1),
        "panicking init should return None immediately, elapsed={elapsed:?}"
    );
    // The init thread survives the panic.
    assert_eq!(
        WORKER.run_with_timeout(Duration::from_secs(5), |fill| fill.set(Some(7u32))),
        Some(7)
    );
}

#[test]
fn background_init_finishing_late_is_kept_and_later_callers_share_its_thread() {
    static WORKER: InitWorker = InitWorker::new(Duration::from_secs(10));
    let gate = gate();
    let gate_first = Arc::clone(&gate);

    let start = Instant::now();
    let mut first = WORKER.start(move |fill| {
        wait_gate(&gate_first);
        fill.set(Some((std::thread::current().id(), 1u32)));
    });
    let later: Vec<_> = (2..5u32)
        .map(|i| WORKER.start(move |fill| fill.set(Some((std::thread::current().id(), i)))))
        .collect();
    assert!(
        start.elapsed() < Duration::from_millis(40),
        "start must not block"
    );
    assert!(first.is_pending() && first.is_none());
    assert!(
        later.iter().all(|s| s.is_pending()),
        "later inits queue behind the first"
    );

    // A short wait gives up without discarding anything.
    assert!(first.wait(Duration::from_millis(20)).is_none());
    release_gate(&gate);

    let (thread, value) = *first
        .wait(Duration::from_secs(5))
        .expect("late init must be kept");
    assert_eq!(value, 1);
    for (slot, want) in later.iter().zip(2..) {
        let (t, v) = *slot
            .wait(Duration::from_secs(5))
            .expect("queued init must run");
        assert_eq!(
            (t, v),
            (thread, want),
            "all inits run on the one init thread"
        );
    }
    // The init thread released the slot before waking waiters, so its owner can take it.
    assert_eq!(first.take().map(|(_, v)| v), Some(1));
}

#[test]
fn failed_calibration_waits_for_device_lifecycle_before_returning() {
    use super::{GpuBackend, GpuContext, GpuError, gpu_init_worker};
    use std::sync::mpsc::{RecvTimeoutError, channel, sync_channel};

    let worker = gpu_init_worker();
    let Ok(ctx) =
        worker.with_device_lifecycle(|| GpuContext::new(cogzilla_gpu::GpuOptions::from_env()))
    else {
        assert!(
            !cogzilla_gpu::gpu_required_by_env(),
            "GPU initialization failed"
        );
        return;
    };
    ctx.mark_unhealthy("lost before calibration");
    let (started, ready) = sync_channel(0);
    let (finished, result) = channel();
    let during_creation = worker.with_device_lifecycle(|| {
        std::thread::spawn(move || {
            started.send(()).unwrap();
            finished
                .send(GpuBackend::from_context(ctx, 0).err())
                .unwrap();
        });
        ready.recv_timeout(Duration::from_secs(5)).unwrap();
        result.recv_timeout(Duration::from_millis(50))
    });
    assert!(matches!(during_creation, Err(RecvTimeoutError::Timeout)));
    assert!(matches!(
        result.recv_timeout(Duration::from_secs(5)).unwrap(),
        Some(GpuError::DeviceLost(msg)) if msg.contains("lost before calibration")
    ));
}

#[test]
fn abandoned_delegated_init_serializes_teardown_with_next_device_creation() {
    use std::sync::mpsc::{RecvTimeoutError, Sender, channel};

    struct Backend(Sender<()>, Gate);
    impl Drop for Backend {
        fn drop(&mut self) {
            let _ = self.0.send(());
            wait_gate(&self.1);
        }
    }

    static WORKER: InitWorker = InitWorker::new(Duration::from_secs(10));
    let timeout = Duration::from_secs(5);
    let (finish_tx, finish_rx) = channel();
    let (creation_tx, creation_rx) = channel();
    let (teardown_tx, teardown_rx) = channel();
    let creation_gate = gate();
    let teardown_gate = gate();
    let first = WORKER.start(move |fill| {
        assert!(finish_tx.send(fill).is_ok());
    });
    let delegated = finish_rx.recv_timeout(timeout).unwrap();
    drop(first);

    let in_creation = Arc::clone(&creation_gate);
    let next = WORKER.start(move |fill| {
        WORKER.with_device_lifecycle(|| {
            creation_tx.send(()).unwrap();
            wait_gate(&in_creation);
        });
        fill.set(Some(42u32));
    });
    creation_rx.recv_timeout(timeout).unwrap();

    let in_teardown = Arc::clone(&teardown_gate);
    let finisher =
        std::thread::spawn(move || delegated.set(Some(Backend(teardown_tx, in_teardown))));
    let during_creation = teardown_rx.recv_timeout(Duration::from_millis(50));
    release_gate(&creation_gate);
    let after_creation = if during_creation == Ok(()) {
        during_creation
    } else {
        teardown_rx.recv_timeout(timeout)
    };

    // Wait on the next slot from a separate thread so the test can release a blocked destructor.
    let (ready_tx, ready_rx) = channel();
    let waiter = std::thread::spawn(move || ready_tx.send(next.wait(timeout).copied()).ok());
    let next_value = ready_rx.recv_timeout(Duration::from_secs(1));
    release_gate(&teardown_gate);
    finisher.join().unwrap();
    waiter.join().unwrap();

    assert_eq!(during_creation, Err(RecvTimeoutError::Timeout));
    assert_eq!(after_creation, Ok(()));
    assert_eq!(next_value, Ok(Some(42)));
}
