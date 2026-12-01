//! Decodes the chunks of one read on several threads, under a process-wide CPU budget.
//!
//! The budget is the number of CPUs. Every read that is decoding counts against it, whether it
//! runs inline or with helpers, and the CPUs left over are shared evenly between the reads
//! decoding at that moment. A read never waits for helpers: with none free it decodes on its
//! own thread, exactly as it did before this module existed. So an idle process spreads one
//! large read over every core, five concurrent reads on ten CPUs get one helper each, and a
//! process whose workers are all busy decoding hands out no helpers at all.

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use std::{
    sync::{
        Mutex, PoisonError,
        atomic::{AtomicUsize, Ordering},
    },
    thread,
};

/// Reads below this many decoded bytes are decoded inline: starting threads costs more than it
/// saves. Measured on 16-chunk zstd windows: no gain at 256 KiB, 2.3x at 4 MiB.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
const PARALLEL_MIN_BYTES: usize = 1024 * 1024;

/// Reads currently inside [`decode_parallel`], each on its own thread.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
static CALLERS: AtomicUsize = AtomicUsize::new(0);

/// Helper threads currently lent to reads.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
static HELPERS: AtomicUsize = AtomicUsize::new(0);

/// Returns the number of helper threads currently lent to decodes in this process.
pub fn decode_threads_in_use() -> usize {
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    {
        HELPERS.load(Ordering::Relaxed)
    }
    #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
    {
        0
    }
}

/// Runs `f` over `items` using the calling thread plus any helper threads the budget allows.
/// Results are returned in input order. `work_bytes` is the decoded size of the whole call.
pub(crate) fn decode_parallel<T: Send, R: Send>(
    items: Vec<T>,
    work_bytes: usize,
    f: impl Fn(T) -> R + Sync,
) -> Vec<R> {
    // Held for the whole call, so a read decoding inline counts against the budget too.
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    let _caller = Caller::enter();
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    if items.len() > 1 && work_bytes >= PARALLEL_MIN_BYTES {
        let helpers = Helpers::acquire(items.len() - 1);
        if helpers.0 > 0 {
            return decode_with_helpers(items, &f, helpers.0);
        }
    }
    #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
    let _ = work_bytes;
    items.into_iter().map(f).collect()
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
struct Caller;

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl Caller {
    fn enter() -> Self {
        CALLERS.fetch_add(1, Ordering::Relaxed);
        Self
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl Drop for Caller {
    fn drop(&mut self) {
        CALLERS.fetch_sub(1, Ordering::Relaxed);
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
struct Helpers(usize);

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
static CPU_BUDGET: std::sync::OnceLock<usize> = std::sync::OnceLock::new();

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl Helpers {
    /// Takes up to `limit` helpers from what the budget has left, without waiting.
    fn acquire(limit: usize) -> Self {
        let budget = *CPU_BUDGET
            .get_or_init(|| thread::available_parallelism().map_or(1, |n| n.get()));
        let mut lent = HELPERS.load(Ordering::Relaxed);
        loop {
            let helpers = helper_share(budget, CALLERS.load(Ordering::Relaxed), lent, limit);
            if helpers == 0 {
                return Self(0);
            }
            match HELPERS.compare_exchange_weak(
                lent,
                lent + helpers,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Self(helpers),
                Err(current) => lent = current,
            }
        }
    }
}

/// How many helpers one read may take: its even share of the CPUs that no read is decoding
/// on, capped by what it can use (`limit`) and by what is not already lent. Sharing evenly
/// stops one read taking every idle CPU and leaving the others to compete with its helpers.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
fn helper_share(budget: usize, callers: usize, lent: usize, limit: usize) -> usize {
    let callers = callers.max(1);
    let idle = budget.saturating_sub(callers);
    limit.min(idle / callers).min(idle.saturating_sub(lent))
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl Drop for Helpers {
    fn drop(&mut self) {
        if self.0 > 0 {
            HELPERS.fetch_sub(self.0, Ordering::Relaxed);
        }
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
fn decode_with_helpers<T: Send, R: Send>(
    items: Vec<T>,
    f: &(impl Fn(T) -> R + Sync),
    helpers: usize,
) -> Vec<R> {
    // One worker claims each slot. The mutex lets a slot hold values that are only Send.
    let slots: Vec<_> = items
        .into_iter()
        .map(|item| Mutex::new((Some(item), None)))
        .collect();
    let next = AtomicUsize::new(0);
    let work = || {
        while let Some(slot) = slots.get(next.fetch_add(1, Ordering::Relaxed)) {
            let item = slot
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .0
                .take()
                .unwrap_or_else(|| unreachable!("a worker already claimed this decode slot"));
            let result = f(item);
            slot.lock().unwrap_or_else(PoisonError::into_inner).1 = Some(result);
        }
    };

    // The calling thread works alongside its helpers and is not handed back to the async
    // runtime: that would let the runtime start more decodes than the budget counts.
    thread::scope(|scope| {
        let handles: Vec<_> = (0..helpers)
            .filter_map(|_| thread::Builder::new().spawn_scoped(scope, work).ok())
            .collect();
        work();
        for handle in handles {
            if let Err(payload) = handle.join() {
                std::panic::resume_unwind(payload);
            }
        }
    });

    slots
        .into_iter()
        .map(|slot| {
            slot.into_inner()
                .unwrap_or_else(PoisonError::into_inner)
                .1
                .unwrap_or_else(|| unreachable!("a worker left this decode slot unfinished"))
        })
        .collect()
}

#[cfg(test)]
pub(crate) static TEST_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

#[cfg(test)]
mod tests {
    use std::{
        cell::Cell,
        sync::{
            Barrier,
            atomic::{AtomicUsize, Ordering},
        },
        thread,
        time::Duration,
    };

    use super::{TEST_LOCK, decode_parallel, decode_threads_in_use};

    #[test]
    fn decode_parallel_preserves_order_and_runs_every_item() {
        let _test = TEST_LOCK.blocking_lock();
        for count in [1, 2, 7, 1000] {
            let items = (0..count).map(Cell::new).collect();
            let expected: Vec<_> = (0..count).map(|value| Cell::new(value * 2)).collect();
            let results = decode_parallel(items, usize::MAX, |item| Cell::new(item.get() * 2));
            assert_eq!(results, expected);
        }
    }

    #[test]
    fn decode_parallel_runs_inline_below_threshold() {
        let _test = TEST_LOCK.blocking_lock();
        let caller = thread::current().id();
        let results = decode_parallel(vec![(); 7], 1, |_| thread::current().id());
        assert_eq!(results, vec![caller; 7]);
    }

    #[test]
    fn decode_parallel_never_exceeds_the_budget() {
        let _test = TEST_LOCK.blocking_lock();
        let parallelism = thread::available_parallelism().map_or(1, |n| n.get());

        // One read alone gets helpers, and never more than the budget minus itself.
        let max_observed = AtomicUsize::new(0);
        decode_parallel(vec![(); 4 * parallelism], usize::MAX, |_| {
            max_observed.fetch_max(decode_threads_in_use(), Ordering::Relaxed);
            thread::sleep(Duration::from_millis(5));
        });
        let alone = max_observed.into_inner();
        assert!(alone < parallelism);
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        if parallelism > 1 {
            assert!(alone > 0);
        }

        // Many reads at once: callers plus helpers never exceed callers plus the budget.
        let callers = 4 * parallelism;
        let ready = Barrier::new(callers);
        let max_observed = AtomicUsize::new(0);
        thread::scope(|scope| {
            for _ in 0..callers {
                scope.spawn(|| {
                    ready.wait();
                    decode_parallel(vec![(); parallelism], usize::MAX, |_| {
                        max_observed.fetch_max(decode_threads_in_use(), Ordering::Relaxed);
                        thread::sleep(Duration::from_millis(20));
                    });
                });
            }
        });
        assert!(max_observed.into_inner() < parallelism);
        assert_eq!(decode_threads_in_use(), 0);
    }

    #[test]
    fn decode_parallel_lends_no_helpers_when_every_cpu_is_already_decoding() {
        let _test = TEST_LOCK.blocking_lock();
        let parallelism = thread::available_parallelism().map_or(1, |n| n.get());
        let inside = Barrier::new(parallelism + 1);
        let release = Barrier::new(parallelism + 1);
        thread::scope(|scope| {
            // As many single-chunk reads as there are CPUs, all in the middle of decoding.
            for _ in 0..parallelism {
                scope.spawn(|| {
                    decode_parallel(vec![()], usize::MAX, |()| {
                        inside.wait();
                        release.wait();
                    });
                });
            }
            inside.wait();
            let caller = thread::current().id();
            let ran_on = decode_parallel(vec![(); 8], usize::MAX, |()| thread::current().id());
            release.wait();
            assert_eq!(ran_on, vec![caller; 8]);
        });
        assert_eq!(decode_threads_in_use(), 0);
    }

    #[test]
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    fn helper_share_splits_idle_cpus_evenly() {
        use super::helper_share;

        // (budget, reads decoding, helpers already lent, items - 1) -> helpers
        assert_eq!(
            helper_share(10, 1, 0, 63),
            9,
            "one read takes every idle CPU"
        );
        assert_eq!(
            helper_share(10, 1, 0, 3),
            3,
            "but no more than it has items for"
        );
        assert_eq!(helper_share(10, 2, 0, 63), 4);
        assert_eq!(helper_share(10, 5, 0, 63), 1);
        assert_eq!(helper_share(10, 5, 4, 63), 1);
        assert_eq!(helper_share(10, 5, 5, 63), 0, "nothing left to lend");
        assert_eq!(helper_share(10, 6, 0, 63), 0, "under one idle CPU per read");
        assert_eq!(helper_share(10, 10, 0, 63), 0);
        assert_eq!(helper_share(10, 40, 0, 63), 0);
        assert_eq!(helper_share(1, 1, 0, 63), 0);
    }

    #[test]
    fn decode_parallel_releases_permits_on_panic() {
        let _test = TEST_LOCK.blocking_lock();
        let result = std::panic::catch_unwind(|| {
            decode_parallel(vec![0, 1], usize::MAX, |value| {
                assert_ne!(value, 1, "decode panic");
            });
        });
        let panic = result.unwrap_err();
        assert!(
            panic
                .downcast_ref::<String>()
                .unwrap()
                .contains("decode panic")
        );
        assert_eq!(decode_threads_in_use(), 0);
    }
}
