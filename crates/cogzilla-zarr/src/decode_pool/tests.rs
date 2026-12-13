use std::{
    cell::Cell,
    sync::{
        Barrier,
        atomic::{AtomicUsize, Ordering},
    },
    thread,
    time::Duration,
};

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use super::DecodeClass;
use super::{DecodeWork, decode_parallel, decode_threads_in_use};

/// Work large enough for every helper the budget offers.
const LARGE: DecodeWork = DecodeWork {
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    bytes: usize::MAX,
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    class: DecodeClass::FastCodec,
};
const SMALL: DecodeWork = DecodeWork {
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    bytes: 1,
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    class: DecodeClass::EntropyCoded,
};

#[test]
#[cfg(all(feature = "native-io", not(target_arch = "wasm32"), panic = "unwind"))]
fn setup_unwind_returns_unassigned_helpers() {
    let _test = TEST_LOCK.blocking_lock();
    if super::budget() < 2 {
        return;
    }
    // A zero-sized input fits. Allocating one mutex slot per element overflows.
    let result = std::panic::catch_unwind(|| decode_parallel(vec![(); usize::MAX], LARGE, |()| ()));
    assert!(result.is_err());
    assert_eq!(decode_threads_in_use(), 0);
}

#[test]
fn decode_parallel_preserves_order_and_runs_every_item() {
    let _test = TEST_LOCK.blocking_lock();
    for count in [1, 2, 7, 1000] {
        let items = (0..count).map(Cell::new).collect();
        let expected: Vec<_> = (0..count).map(|value| Cell::new(value * 2)).collect();
        let results = decode_parallel(items, LARGE, |item| Cell::new(item.get() * 2));
        assert_eq!(results, expected);
    }
}

#[test]
fn decode_parallel_runs_inline_below_threshold() {
    let _test = TEST_LOCK.blocking_lock();
    let caller = thread::current().id();
    let results = decode_parallel(vec![(); 7], SMALL, |_| thread::current().id());
    assert_eq!(results, vec![caller; 7]);
}

#[test]
fn decode_parallel_never_exceeds_the_budget() {
    let _test = TEST_LOCK.blocking_lock();
    let parallelism = thread::available_parallelism().map_or(1, |n| n.get());

    // One read alone gets helpers, and never more than the budget minus itself.
    let max_observed = AtomicUsize::new(0);
    decode_parallel(vec![(); 4 * parallelism], LARGE, |_| {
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
                decode_parallel(vec![(); parallelism], LARGE, |_| {
                    max_observed.fetch_max(decode_threads_in_use(), Ordering::Relaxed);
                    thread::sleep(Duration::from_millis(20));
                });
            });
        }
    });
    assert!(max_observed.into_inner() < parallelism);
    assert_eq!(decode_threads_in_use(), 0);
}

/// One read is lent every idle CPU, then as many reads as fill the budget start decoding.
/// The budget is callers plus helpers, so the first read's helpers must stand down: each
/// may finish the chunk it is on and at most one more it had already claimed. The first
/// read's chunks wait for the budget to fill, so nothing here depends on timing.
#[test]
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
fn concurrent_reads_never_hold_more_than_the_budget() {
    use std::{sync::atomic::AtomicBool, time::Instant};

    let _test = TEST_LOCK.blocking_lock();
    let budget = thread::available_parallelism().map_or(1, |n| n.get());
    if budget < 2 {
        return;
    }
    let late_reads = budget - 1;
    let items = 20 * budget;
    let full = AtomicBool::new(false);
    let first_done = AtomicBool::new(false);
    let helper_chunks_while_full = AtomicUsize::new(0);
    let inside = Barrier::new(late_reads + 1);
    let release = Barrier::new(late_reads + 1);
    let within_budget_while_first_read_ran = thread::scope(|scope| {
        let first = scope.spawn(|| {
            let caller = thread::current().id();
            let results = decode_parallel((0..items).collect(), LARGE, |item| {
                if thread::current().id() != caller && full.load(Ordering::SeqCst) {
                    helper_chunks_while_full.fetch_add(1, Ordering::SeqCst);
                }
                while !full.load(Ordering::SeqCst) {
                    thread::sleep(Duration::from_micros(200));
                }
                thread::sleep(Duration::from_millis(1));
                item
            });
            first_done.store(true, Ordering::SeqCst);
            results
        });
        let deadline = Instant::now() + Duration::from_secs(10);
        while decode_threads_in_use() < budget - 1 {
            assert!(
                Instant::now() < deadline,
                "the first read was lent no helpers"
            );
            thread::yield_now();
        }

        for _ in 0..late_reads {
            scope.spawn(|| {
                decode_parallel(vec![()], LARGE, |()| {
                    inside.wait();
                    release.wait();
                });
            });
        }
        inside.wait();
        // `budget` reads are now decoding on their own threads.
        full.store(true, Ordering::SeqCst);
        let mut within_budget = false;
        while !first_done.load(Ordering::SeqCst) {
            if decode_threads_in_use() == 0 {
                within_budget = !first_done.load(Ordering::SeqCst);
                break;
            }
            thread::yield_now();
        }
        assert_eq!(first.join().unwrap(), (0..items).collect::<Vec<_>>());
        release.wait();
        within_budget
    });
    assert!(
        within_budget_while_first_read_ran,
        "helpers were still running when the first read finished"
    );
    let chunks = helper_chunks_while_full.into_inner();
    assert!(
        chunks < budget,
        "helpers decoded {chunks} chunks with every CPU already decoding (budget {budget})"
    );
    assert_eq!(decode_threads_in_use(), 0);
}

#[test]
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
fn helpers_wanted_needs_enough_bytes_for_each_thread() {
    use super::helpers_wanted;
    use crate::CodecSpec;

    const KIB: usize = 1024;
    let codec = |name: &str| CodecSpec {
        name: name.into(),
        configuration: serde_json::Value::Null,
    };
    let plain = [codec("bytes")];
    let zstd = [codec("bytes"), codec("zstd")];
    let lz4 = [codec("bytes"), codec("lz4")];
    let blosc = [codec("blosc")];
    let wanted = |codecs: &[CodecSpec], chunks, chunk_bytes, callers, cpu_budget| {
        helpers_wanted(
            chunks,
            DecodeWork::new(codecs, chunks, chunk_bytes),
            callers,
            cpu_budget,
        )
    };

    assert_eq!(
        wanted(&zstd, 1, 64 * 1024 * KIB, 1, 48),
        0,
        "one chunk decodes inline"
    );
    // Low load (1 caller on 48 CPUs): 256x256 f32 chunks (two- and four-chunk tile reads).
    assert_eq!(wanted(&plain, 2, 256 * KIB, 1, 48), 0);
    assert_eq!(wanted(&lz4, 2, 256 * KIB, 1, 48), 0);
    assert_eq!(wanted(&blosc, 2, 256 * KIB, 1, 48), 1);
    assert_eq!(wanted(&zstd, 2, 256 * KIB, 1, 48), 1);
    assert_eq!(wanted(&[codec("numcodecs.zlib")], 2, 256 * KIB, 1, 48), 1);
    assert_eq!(wanted(&plain, 4, 256 * KIB, 1, 48), 3);
    assert_eq!(wanted(&zstd, 4, 256 * KIB, 1, 48), 3);
    assert_eq!(
        wanted(&zstd, 4, 128 * KIB - 1, 1, 48),
        0,
        "under the threshold"
    );

    // Concurrent load-aware policy:
    // - Plain bytes-only decodes <= 4 MiB inline once > 2 callers are decoding.
    assert_eq!(wanted(&plain, 4, 256 * KIB, 3, 48), 0);
    assert_eq!(wanted(&plain, 16, 256 * KIB, 3, 48), 0);
    assert_eq!(wanted(&plain, 16, 256 * KIB, 1, 48), 15);
    // - Blosc raises from 512 KiB to 1 MiB once > 4 callers are decoding.
    assert_eq!(wanted(&blosc, 2, 256 * KIB, 5, 48), 0);
    assert_eq!(wanted(&blosc, 4, 256 * KIB, 5, 48), 3);
    // - Under high pressure (>= budget/4 = 12 callers on 48 CPUs), <= 1 MiB decodes inline.
    assert_eq!(wanted(&zstd, 2, 256 * KIB, 12, 48), 0);
    assert_eq!(wanted(&zstd, 4, 256 * KIB, 12, 48), 0);
    assert_eq!(wanted(&zstd, 8, 256 * KIB, 12, 48), 7);

    // Many small chunks share the threads their bytes pay for.
    assert_eq!(wanted(&zstd, 64, 16 * KIB, 1, 48), 3);
    assert_eq!(wanted(&zstd, 64, 1024 * KIB, 1, 48), 63);
    assert_eq!(
        wanted(&zstd, usize::MAX, usize::MAX, 1, 48),
        usize::MAX / (256 * KIB) - 1
    );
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
                decode_parallel(vec![()], LARGE, |()| {
                    inside.wait();
                    release.wait();
                });
            });
        }
        inside.wait();
        let caller = thread::current().id();
        let ran_on = decode_parallel(vec![(); 8], LARGE, |()| thread::current().id());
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
        decode_parallel(vec![0, 1], LARGE, |value| {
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

pub(crate) static TEST_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
