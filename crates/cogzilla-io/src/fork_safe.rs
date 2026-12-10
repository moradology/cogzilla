//! Lock-free PID-keyed `'static` cell that safely survives `fork()`.
//!
//! Checks the current process ID atomically before touching any inner lock. After `fork()`, a
//! child process swaps in a freshly initialized `T` and intentionally leaks the inherited pre-fork
//! allocation without locking or dropping it.

use std::marker::PhantomData;
use std::sync::atomic::{AtomicPtr, Ordering};

struct PidEntry<T> {
    pid: u32,
    value: T,
}

#[inline]
fn current_pid() -> u32 {
    #[cfg(not(target_arch = "wasm32"))]
    {
        std::process::id()
    }
    #[cfg(target_arch = "wasm32")]
    {
        0
    }
}

/// Process-owned `'static` singleton that replaces itself lazily after `fork()`.
#[allow(missing_debug_implementations)]
pub struct ForkSafeStatic<T> {
    active: AtomicPtr<PidEntry<T>>,
    _marker: PhantomData<T>,
}

// SAFETY: `ForkSafeStatic<T>` publishes a leaked `T` and hands out shared `&'static T`
// references concurrently across threads, which is sound whenever `T: Send + Sync`.
unsafe impl<T: Send + Sync> Sync for ForkSafeStatic<T> {}
// SAFETY: Moving `ForkSafeStatic<T>` across threads transfers ownership of the atomic
// pointer to a `PidEntry<T>`, which is sound whenever `T: Send + Sync`.
unsafe impl<T: Send + Sync> Send for ForkSafeStatic<T> {}

impl<T: Send + Sync> ForkSafeStatic<T> {
    #[allow(clippy::new_without_default)] // `const`, for statics.
    pub const fn new() -> Self {
        Self {
            active: AtomicPtr::new(std::ptr::null_mut()),
            _marker: PhantomData,
        }
    }

    /// Return the current process's `&'static T`, initializing a fresh instance if uninitialized
    /// or if the owning PID changed across `fork()`.
    pub fn get_or_init(&'static self, mut init: impl FnMut() -> T) -> &'static T {
        let pid = current_pid();
        loop {
            let ptr = self.active.load(Ordering::Acquire);
            if !ptr.is_null() {
                // SAFETY: `self.active` only ever holds null or a leaked `Box<PidEntry<T>>`
                // valid for `'static`.
                let entry = unsafe { &*ptr };
                if entry.pid == pid {
                    return &entry.value;
                }
            }
            let fresh = Box::into_raw(Box::new(PidEntry { pid, value: init() }));
            match self
                .active
                .compare_exchange(ptr, fresh, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => {
                    // Any previous non-null `ptr` belonged to a pre-fork parent process and is
                    // intentionally leaked without locking or dropping its internal locks.
                    // SAFETY: `fresh` was just published and is never freed.
                    return unsafe { &(*fresh).value };
                }
                Err(_) => {
                    // Another thread in this process won the race; drop our unpublished box.
                    // SAFETY: `fresh` was allocated in this process and never published.
                    unsafe { drop(Box::from_raw(fresh)) };
                }
            }
        }
    }
}

#[cfg(all(test, unix, feature = "native-io"))]
mod tests;

#[cfg(test)]
mod unit_tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn get_or_init_reinitializes_when_owning_pid_changes() {
        static CELL: ForkSafeStatic<usize> = ForkSafeStatic::new();
        static INIT_CALLS: AtomicUsize = AtomicUsize::new(0);

        let first: &'static usize =
            CELL.get_or_init(|| INIT_CALLS.fetch_add(1, Ordering::SeqCst) + 1);
        let first_again: &'static usize =
            CELL.get_or_init(|| INIT_CALLS.fetch_add(1, Ordering::SeqCst) + 1);
        assert_eq!(*first, 1);
        assert!(std::ptr::eq(first, first_again));
        assert_eq!(INIT_CALLS.load(Ordering::SeqCst), 1);

        // Simulate a post-fork child process observing a stale parent PID in `active`.
        let prev_ptr = CELL.active.load(Ordering::Acquire);
        assert!(!prev_ptr.is_null());
        // SAFETY: Test owns `CELL` exclusively at this point; mutating `pid` simulates
        // inheriting a pre-fork `PidEntry` created under a different PID.
        unsafe {
            (*prev_ptr).pid = current_pid().wrapping_add(1);
        }

        let second: &'static usize =
            CELL.get_or_init(|| INIT_CALLS.fetch_add(1, Ordering::SeqCst) + 1);
        let second_again: &'static usize =
            CELL.get_or_init(|| INIT_CALLS.fetch_add(1, Ordering::SeqCst) + 1);
        assert_eq!(*second, 2);
        assert!(!std::ptr::eq(first, second));
        assert!(std::ptr::eq(second, second_again));
        assert_eq!(INIT_CALLS.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn get_or_init_is_race_safe_across_threads() {
        use std::sync::{Arc, Barrier};

        static CELL: ForkSafeStatic<u64> = ForkSafeStatic::new();
        static INIT_ENTERED: AtomicUsize = AtomicUsize::new(0);
        const THREADS: usize = 4;

        let barrier = Arc::new(Barrier::new(THREADS));
        let handles: Vec<_> = (0..THREADS)
            .map(|i| {
                let b = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    let v = CELL.get_or_init(|| {
                        INIT_ENTERED.fetch_add(1, Ordering::SeqCst);
                        // Hold all racing threads inside `init` until every thread has entered,
                        // guaranteeing multiple threads race on `compare_exchange` and exercise
                        // the loser drop path.
                        b.wait();
                        100 + i as u64
                    });
                    (v as *const u64 as usize, *v)
                })
            })
            .collect();
        let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        assert_eq!(
            INIT_ENTERED.load(Ordering::SeqCst),
            THREADS,
            "all threads must have entered the racing initializer concurrently"
        );
        let first = results[0];
        for r in &results[1..] {
            assert_eq!(
                *r, first,
                "all threads must observe the same published &'static value"
            );
        }
    }
}
