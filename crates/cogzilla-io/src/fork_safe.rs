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
            let fresh = Box::into_raw(Box::new(PidEntry {
                pid,
                value: init(),
            }));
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
mod tests {
    use std::sync::mpsc;

    use crate::s3::bucket_region_cache;

    #[test]
    fn bucket_region_cache_survives_fork_while_parent_holds_shard_lock() {
        // SAFETY: Standard POSIX libc symbols for Unix fork regression test.
        unsafe extern "C" {
            fn fork() -> std::ffi::c_int;
            fn waitpid(
                pid: std::ffi::c_int,
                status: *mut std::ffi::c_int,
                options: std::ffi::c_int,
            ) -> std::ffi::c_int;
            fn alarm(seconds: std::ffi::c_uint) -> std::ffi::c_uint;
            fn _exit(status: std::ffi::c_int) -> !;
        }

        let key = "fork-safe-region-test-bucket";
        bucket_region_cache().insert(key.to_string(), "us-west-2".to_string());

        let (locked_tx, locked_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let holder = std::thread::spawn(move || {
            bucket_region_cache().with_shard_write_lock_for_test(key, || {
                locked_tx.send(()).unwrap();
                let _ = release_rx.recv();
            });
        });

        // Wait until the parent thread holds the DashMap shard write lock.
        locked_rx.recv().unwrap();

        // SAFETY: Child only uses fork-safe `bucket_region_cache()` and `_exit`.
        let pid = unsafe { fork() };
        assert!(pid >= 0, "fork() failed");
        if pid == 0 {
            // SAFETY: Set a 5-second watchdog so any deadlock fails loudly via SIGALRM.
            unsafe { alarm(5) };
            if bucket_region_cache().get(key).is_some() {
                // SAFETY: Child must start with a fresh process-owned cache.
                unsafe { _exit(2) };
            }
            bucket_region_cache().insert(key.to_string(), "eu-central-1".to_string());
            if bucket_region_cache().get(key).as_deref() != Some("eu-central-1") {
                // SAFETY: Immediate child termination.
                unsafe { _exit(3) };
            }
            // SAFETY: Immediate child termination without running parent atexit handlers.
            unsafe { _exit(0) };
        }

        let mut status: std::ffi::c_int = 0;
        // SAFETY: `pid > 0` is the child returned by `fork()`.
        let waited = unsafe { waitpid(pid, &mut status, 0) };
        let _ = release_tx.send(());
        holder.join().unwrap();

        assert_eq!(waited, pid, "waitpid failed");
        let exited = (status & 0x7f) == 0;
        let code = (status >> 8) & 0xff;
        assert!(
            exited && code == 0,
            "child failed or deadlocked under held S3 region cache lock (raw status={status})"
        );
        assert_eq!(
            bucket_region_cache().get(key).as_deref(),
            Some("us-west-2"),
            "parent cache must remain intact after child exits"
        );
    }
}
