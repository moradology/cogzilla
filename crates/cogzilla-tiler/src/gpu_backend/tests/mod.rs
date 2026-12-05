mod advanced_parity;
mod core;
mod diff_fuzz;
mod render_modes;
mod stats_and_terrain;

use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use super::run_with_init_timeout;

#[test]
fn run_with_init_timeout_returns_some_when_init_finishes_in_time() {
    let result = run_with_init_timeout(Duration::from_secs(1), || 42u32);
    assert_eq!(result, Some(42));
}

#[test]
fn run_with_init_timeout_returns_none_promptly_when_init_stalls() {
    let gate = Arc::new((Mutex::new(false), Condvar::new()));
    let gate_worker = Arc::clone(&gate);

    let start = Instant::now();
    let result = run_with_init_timeout(Duration::from_millis(50), move || {
        let (lock, cvar) = &*gate_worker;
        let mut released = lock.lock().unwrap_or_else(|e| e.into_inner());
        while !*released {
            released = cvar.wait(released).unwrap_or_else(|e| e.into_inner());
        }
        42u32
    });
    let elapsed = start.elapsed();

    assert_eq!(result, None);
    assert!(
        elapsed >= Duration::from_millis(40) && elapsed < Duration::from_secs(1),
        "expected prompt timeout near 50ms, elapsed={elapsed:?}"
    );

    // Release the stalled worker thread so it exits cleanly.
    let (lock, cvar) = &*gate;
    *lock.lock().unwrap_or_else(|e| e.into_inner()) = true;
    cvar.notify_all();
}

#[test]
fn run_with_init_timeout_second_caller_blocked_on_stalled_lock_also_times_out() {
    let init_lock = Arc::new(Mutex::new(()));
    let gate = Arc::new((Mutex::new(false), Condvar::new()));

    // First caller stalls while holding the shared init lock.
    let lock_first = Arc::clone(&init_lock);
    let gate_first = Arc::clone(&gate);
    let first = run_with_init_timeout(Duration::from_millis(50), move || {
        let _guard = lock_first.lock().unwrap_or_else(|e| e.into_inner());
        let (lock, cvar) = &*gate_first;
        let mut released = lock.lock().unwrap_or_else(|e| e.into_inner());
        while !*released {
            released = cvar.wait(released).unwrap_or_else(|e| e.into_inner());
        }
        1u32
    });
    assert_eq!(first, None);

    // Second caller attempts to acquire the same lock inside the timeout wrapper and must
    // also time out promptly rather than hanging forever.
    let lock_second = Arc::clone(&init_lock);
    let start = Instant::now();
    let second = run_with_init_timeout(Duration::from_millis(50), move || {
        let _guard = lock_second.lock().unwrap_or_else(|e| e.into_inner());
        2u32
    });
    let elapsed = start.elapsed();

    assert_eq!(second, None);
    assert!(
        elapsed < Duration::from_secs(1),
        "second caller should time out promptly, elapsed={elapsed:?}"
    );

    let (lock, cvar) = &*gate;
    *lock.lock().unwrap_or_else(|e| e.into_inner()) = true;
    cvar.notify_all();
}

#[test]
fn run_with_init_timeout_returns_none_when_init_panics() {
    let start = Instant::now();
    let result: Option<u32> = run_with_init_timeout(Duration::from_secs(5), || {
        panic!("simulated GPU driver panic during init");
    });
    let elapsed = start.elapsed();

    assert_eq!(result, None);
    assert!(
        elapsed < Duration::from_secs(1),
        "panicking init should return None immediately, elapsed={elapsed:?}"
    );
}
