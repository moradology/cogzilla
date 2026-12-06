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
mod tests;
