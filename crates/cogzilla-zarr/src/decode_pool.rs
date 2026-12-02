//! Decodes the chunks of one read on several threads, under a process-wide CPU budget.
//!
//! The budget is the number of CPUs, and it bounds the threads decoding at one moment: the
//! reads that are decoding (each on its caller's thread) plus the helper threads lent to them.
//! A read never waits: it always decodes on its own thread, exactly as it did before this
//! module existed, and takes helpers only from what the budget has left, split evenly between
//! the reads decoding at that moment. Helpers are held for as long as the budget has room for
//! them and no longer: before each chunk a helper checks the budget again and stops if reads
//! that arrived after it was lent have filled it. So an idle process spreads one large read
//! over every core, five concurrent reads on ten CPUs get one helper each, and a process whose
//! workers are all decoding runs no helpers at all, whichever read got there first.
//!
//! The budget counts Zarr decodes only. It does not see the other CPU work of the process.

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use std::{
    cell::Cell,
    sync::{
        Mutex, PoisonError,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    thread,
};

use crate::CodecSpec;

/// Reads below this many decoded bytes are decoded inline: starting a thread costs more than
/// it saves. Measured with 256x256 `f32` chunks (256 KiB each) stored uncompressed: a
/// two-chunk read gains nothing from a helper once a few reads run at once, a four-chunk read
/// gains at every load.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
const PARALLEL_MIN_BYTES: usize = 1024 * 1024;

/// The same threshold for chunks behind an entropy coder, which decode several times slower
/// per byte. Measured with the same chunks under zstd: a helper pays from two chunks up.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
const PARALLEL_MIN_BYTES_ENTROPY_CODED: usize = 512 * 1024;

/// Decoded bytes a read must have for each thread it uses, itself included.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
const MIN_BYTES_PER_THREAD: usize = 256 * 1024;

/// Decoded bytes below which a plain bytes-only chain decodes inline once multiple reads
/// are already decoding (`callers > 2`), preserving single-reader parallelism on large raw
/// windows while avoiding thread churn under concurrent load.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
const PARALLEL_MIN_BYTES_RAW_CONCURRENT: usize = 4 * 1024 * 1024;

/// Minimum decoded chunk bytes before splitting a single Blosc chunk across helper threads
/// when its sub-codec is entropy-coded (`zstd`, `zlib`).
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
const BLOSC_PARALLEL_MIN_BYTES_ENTROPY: usize = 1024 * 1024;

/// Minimum decoded chunk bytes before splitting a single Blosc chunk across helper threads
/// when its sub-codec is fast (`lz4`, `blosclz`).
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
const BLOSC_PARALLEL_MIN_BYTES_FAST: usize = 2 * 1024 * 1024;

/// Minimum independent Blosc blocks required to fan out a single chunk.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
const BLOSC_PARALLEL_MIN_BLOCKS: usize = 4;

/// Normal helper cap for multi-block chunks.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
const BLOSC_MAX_HELPERS: usize = 3;

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
const BLOSC_IDLE_LARGE_MAX_HELPERS: usize = 7;

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
const BLOSC_IDLE_LARGE_BYTES: usize = 8 * 1024 * 1024;

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
thread_local! {
    /// True while running inside a helper thread spawned by [`decode_parallel`] or
    /// [`decode_blosc_blocks_parallel`], preventing nested helper fan-out.
    static IN_DECODE_HELPER: Cell<bool> = const { Cell::new(false) };
    static IN_DECODE_CALLER: Cell<bool> = const { Cell::new(false) };
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
struct HelperThreadGuard(bool);

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl HelperThreadGuard {
    fn enter() -> Self {
        let prev = IN_DECODE_HELPER.with(|c| c.replace(true));
        Self(prev)
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl Drop for HelperThreadGuard {
    fn drop(&mut self) {
        IN_DECODE_HELPER.with(|c| c.set(self.0));
    }
}

/// Coarse codec classification for helper-thread eligibility.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(
    not(all(feature = "native-io", not(target_arch = "wasm32"))),
    allow(dead_code)
)]
pub(crate) enum DecodeClass {
    /// No compression codecs (only `bytes`/`endian` or empty chain).
    BytesOnly,
    /// Standalone entropy codec (`zstd`, `gzip`, `zlib`).
    EntropyCoded,
    /// Blosc container wrapping a compressed sub-codec (e.g. `zstd`, `zlib`, `lz4`, `lz4hc`).
    BloscCompressed,
    /// Standalone fast codec (`lz4`) or other codec chains.
    FastCodec,
}

/// The size of one read's decode: what decides whether helper threads are worth starting.
#[derive(Debug, Clone, Copy)]
#[cfg_attr(
    not(all(feature = "native-io", not(target_arch = "wasm32"))),
    allow(dead_code)
)]
pub(crate) struct DecodeWork {
    /// Decoded bytes of all the chunks together.
    pub(crate) bytes: usize,
    /// Coarse codec class governing the inline-vs-helper threshold.
    pub(crate) class: DecodeClass,
}

impl DecodeWork {
    /// `chunks` chunks of `chunk_bytes` decoded bytes each, stored through `codecs`.
    pub(crate) fn new(codecs: &[CodecSpec], chunks: usize, chunk_bytes: usize) -> Self {
        let mut has_entropy = false;
        let mut has_blosc = false;
        let mut has_non_bytes = false;

        for codec in codecs {
            let name = crate::codecs::canonical_codec_name(&codec.name);
            match name {
                "bytes" | "endian" => {}
                "zstd" | "gzip" | "zlib" => {
                    has_entropy = true;
                    has_non_bytes = true;
                }
                "blosc" => {
                    has_non_bytes = true;
                    let cname = codec
                        .configuration
                        .get("cname")
                        .and_then(|v| v.as_str())
                        .unwrap_or("lz4");
                    if cname != "none" {
                        has_blosc = true;
                    }
                }
                _ => {
                    has_non_bytes = true;
                }
            }
        }

        let class = if has_entropy {
            DecodeClass::EntropyCoded
        } else if has_blosc {
            DecodeClass::BloscCompressed
        } else if !has_non_bytes {
            DecodeClass::BytesOnly
        } else {
            DecodeClass::FastCodec
        };

        Self {
            bytes: chunks.saturating_mul(chunk_bytes),
            class,
        }
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[repr(align(64))]
struct CachePadded<T>(T);

/// Reads currently inside [`decode_parallel`], each decoding on its own thread.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
static DECODING: CachePadded<AtomicUsize> = CachePadded(AtomicUsize::new(0));

/// Helper threads currently alive.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
static HELPERS: CachePadded<AtomicUsize> = CachePadded(AtomicUsize::new(0));

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
static CPU_BUDGET: std::sync::OnceLock<usize> = std::sync::OnceLock::new();

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
fn budget() -> usize {
    *CPU_BUDGET.get_or_init(|| thread::available_parallelism().map_or(1, |n| n.get()))
}

/// Returns the number of helper threads currently decoding in this process.
pub fn decode_threads_in_use() -> usize {
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    {
        HELPERS.0.load(Ordering::Relaxed)
    }
    #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
    {
        0
    }
}

/// Runs `f` over `items` using the calling thread plus any helper threads the budget allows.
/// Results are returned in input order.
pub(crate) fn decode_parallel<T: Send, R: Send>(
    items: Vec<T>,
    work: DecodeWork,
    f: impl Fn(T) -> R + Sync,
) -> Vec<R> {
    // Held for the whole call, so a read decoding inline counts against the budget too.
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    let _caller = Caller::enter();
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    if !IN_DECODE_HELPER.with(Cell::get) {
        let callers = DECODING.0.load(Ordering::Relaxed).max(1);
        let wanted = helpers_wanted(items.len(), work, callers, budget());
        if wanted > 0 {
            let helpers = acquire_helpers(wanted);
            if helpers.remaining > 0 {
                return decode_with_helpers(items, &f, helpers);
            }
        }
    }
    #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
    let _ = work;
    items.into_iter().map(f).collect()
}

/// How many helpers a read of `items` chunks can use given current decode pressure (`callers`)
/// and CPU `budget`: one per chunk beyond the caller's, no more threads than leaves each
/// [`MIN_BYTES_PER_THREAD`], and inline when the load-aware threshold is not met.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
fn helpers_wanted(items: usize, work: DecodeWork, callers: usize, cpu_budget: usize) -> usize {
    if items < 2 {
        return 0;
    }
    let high_pressure = callers >= (cpu_budget / 4).max(4);
    let min_bytes = match work.class {
        DecodeClass::BytesOnly => {
            if callers > 2 {
                PARALLEL_MIN_BYTES_RAW_CONCURRENT + 1
            } else {
                PARALLEL_MIN_BYTES
            }
        }
        DecodeClass::EntropyCoded => {
            if high_pressure {
                PARALLEL_MIN_BYTES + 1
            } else {
                PARALLEL_MIN_BYTES_ENTROPY_CODED
            }
        }
        DecodeClass::BloscCompressed => {
            if high_pressure {
                PARALLEL_MIN_BYTES + 1
            } else if callers <= 4 {
                PARALLEL_MIN_BYTES_ENTROPY_CODED
            } else {
                PARALLEL_MIN_BYTES
            }
        }
        DecodeClass::FastCodec => {
            if high_pressure {
                PARALLEL_MIN_BYTES + 1
            } else {
                PARALLEL_MIN_BYTES
            }
        }
    };
    if work.bytes < min_bytes {
        return 0;
    }
    (items - 1).min((work.bytes / MIN_BYTES_PER_THREAD).saturating_sub(1))
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub(crate) struct Caller(bool);

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl Caller {
    pub(crate) fn enter() -> Self {
        let register = !IN_DECODE_HELPER.with(Cell::get)
            && !IN_DECODE_CALLER.with(|state| state.replace(true));
        if register {
            DECODING.0.fetch_add(1, Ordering::Relaxed);
        }
        Self(register)
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl Drop for Caller {
    fn drop(&mut self) {
        if self.0 {
            DECODING.0.fetch_sub(1, Ordering::Relaxed);
            IN_DECODE_CALLER.with(|state| state.set(false));
        }
    }
}

/// Takes up to `limit` helpers from what the budget has left, without waiting.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
fn acquire_helpers(limit: usize) -> HelperReservation {
    let mut lent = HELPERS.0.load(Ordering::Relaxed);
    loop {
        let helpers = helper_share(budget(), DECODING.0.load(Ordering::Relaxed), lent, limit);
        if helpers == 0 {
            return HelperReservation { remaining: 0 };
        }
        match HELPERS.0.compare_exchange_weak(
            lent,
            lent + helpers,
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(_) => return HelperReservation { remaining: helpers },
            Err(current) => lent = current,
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

/// Owns every reserved place in `HELPERS` until it is transferred to an individual [`Helper`].
/// If setup unwinds before threads are spawned, any untransferred balance is returned on drop.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
struct HelperReservation {
    remaining: usize,
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl Iterator for HelperReservation {
    type Item = Helper;

    fn next(&mut self) -> Option<Helper> {
        self.remaining = self.remaining.checked_sub(1)?;
        Some(Helper { retired: false })
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl Drop for HelperReservation {
    fn drop(&mut self) {
        if self.remaining > 0 {
            HELPERS.0.fetch_sub(self.remaining, Ordering::Relaxed);
        }
    }
}

/// One helper thread's place in the budget, given back when the thread stops.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
struct Helper {
    retired: bool,
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl Helper {
    /// Gives this helper's place back if the reads decoding now, plus the helpers alive, are
    /// more than the budget. Only as many helpers retire as it takes to get back under it.
    fn retire_if_over_budget(&mut self) -> bool {
        let mut lent = HELPERS.0.load(Ordering::Relaxed);
        while lent > 0 && DECODING.0.load(Ordering::Relaxed) + lent > budget() {
            match HELPERS.0.compare_exchange_weak(
                lent,
                lent - 1,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    self.retired = true;
                    return true;
                }
                Err(current) => lent = current,
            }
        }
        false
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl Drop for Helper {
    fn drop(&mut self) {
        if !self.retired {
            HELPERS.0.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
fn decode_with_helpers<T: Send, R: Send>(
    items: Vec<T>,
    f: &(impl Fn(T) -> R + Sync),
    helpers: HelperReservation,
) -> Vec<R> {
    // One worker claims each slot. The mutex lets a slot hold values that are only Send.
    let slots: Vec<_> = items
        .into_iter()
        .map(|item| Mutex::new((Some(item), None)))
        .collect();
    let next = AtomicUsize::new(0);
    let work = |mut helper: Option<Helper>| {
        loop {
            // The caller always carries on: a retired helper's chunks are left to it.
            if let Some(helper) = &mut helper
                && helper.retire_if_over_budget()
            {
                return;
            }
            let Some(slot) = slots.get(next.fetch_add(1, Ordering::Relaxed)) else {
                return;
            };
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
        // Each place in the budget is owned by `HelperReservation` and transferred into a
        // `Helper` guard before its thread exists, so a thread that panics, or that the OS
        // refuses to start, still gives it back. A helper that does not start is simply absent:
        // the caller decodes what it would have.
        let handles: Vec<_> = helpers
            .filter_map(|helper| {
                thread::Builder::new()
                    .spawn_scoped(scope, || {
                        let _guard = HelperThreadGuard::enter();
                        work(Some(helper));
                    })
                    .ok()
            })
            .collect();
        {
            // A window already distributing chunks owns this parallel level on the caller too.
            let _guard = (!handles.is_empty()).then(HelperThreadGuard::enter);
            work(None);
        }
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

/// How many helpers a single multi-block Blosc chunk may request given `nblocks`, decoded
/// `nbytes`, whether the sub-codec is entropy-coded (`zstd`/`zlib`), and current `callers`.
///
/// Only fans out when the machine is lightly loaded (`callers <= 2`) and the chunk is large
/// enough to amortize scoped threads. A single root with a large chunk can use eight lanes.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
fn blosc_helpers_wanted(nblocks: usize, nbytes: usize, is_entropy: bool, callers: usize) -> usize {
    if nblocks < BLOSC_PARALLEL_MIN_BLOCKS || callers > 2 {
        return 0;
    }
    let min_bytes = if is_entropy || callers == 1 {
        BLOSC_PARALLEL_MIN_BYTES_ENTROPY
    } else {
        BLOSC_PARALLEL_MIN_BYTES_FAST
    };
    if nbytes < min_bytes {
        return 0;
    }
    // Give every lane at least two blocks in the eight-lane case.
    let cap = if callers == 1
        && nbytes >= BLOSC_IDLE_LARGE_BYTES
        && nblocks >= 2 * (BLOSC_IDLE_LARGE_MAX_HELPERS + 1)
    {
        BLOSC_IDLE_LARGE_MAX_HELPERS
    } else {
        BLOSC_MAX_HELPERS
    };
    (nblocks - 1)
        .min((nbytes / MIN_BYTES_PER_THREAD).saturating_sub(1))
        .min(cap)
}

/// Decode independent Blosc blocks of a single chunk into disjoint `blocksize` slices of `out`,
/// lending threads from the process-wide decode budget when cores
/// are idle and running inline otherwise (including under high concurrency, nested helpers, or
/// on `wasm32`).
pub(crate) fn decode_blosc_blocks_parallel<S, E>(
    out: &mut [u8],
    blocksize: usize,
    is_entropy: bool,
    make_scratch: impl Fn() -> S + Sync,
    decode_block: impl Fn(usize, &mut [u8], &mut S) -> Result<(), E> + Sync,
) -> Result<(), E>
where
    E: Send,
{
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    let _caller = Caller::enter();
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    {
        let in_helper = IN_DECODE_HELPER.with(Cell::get);
        let nblocks = out.len().div_ceil(blocksize);
        if !in_helper && nblocks >= BLOSC_PARALLEL_MIN_BLOCKS {
            let callers = DECODING.0.load(Ordering::Relaxed).max(1);
            let wanted = blosc_helpers_wanted(nblocks, out.len(), is_entropy, callers);
            if wanted > 0 {
                let helpers = acquire_helpers(wanted);
                if helpers.remaining > 0 {
                    return decode_blosc_blocks_with_helpers(
                        out,
                        blocksize,
                        &make_scratch,
                        &decode_block,
                        helpers,
                    );
                }
            }
        }
    }
    #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
    let _ = is_entropy;

    let mut scratch = make_scratch();
    for (j, out_block) in out.chunks_mut(blocksize).enumerate() {
        decode_block(j, out_block, &mut scratch)?;
    }
    Ok(())
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
fn decode_blosc_blocks_with_helpers<S, E: Send>(
    out: &mut [u8],
    blocksize: usize,
    make_scratch: &(impl Fn() -> S + Sync),
    decode_block: &(impl Fn(usize, &mut [u8], &mut S) -> Result<(), E> + Sync),
    helpers: HelperReservation,
) -> Result<(), E> {
    let queue = Mutex::new(out.chunks_mut(blocksize).enumerate());
    let first_err: Mutex<Option<(usize, E)>> = Mutex::new(None);
    let failed = AtomicBool::new(false);

    let work = |mut helper: Option<Helper>| {
        let mut scratch = make_scratch();
        loop {
            if failed.load(Ordering::Relaxed) {
                return;
            }
            if let Some(helper) = &mut helper
                && helper.retire_if_over_budget()
            {
                return;
            }
            let next = queue
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .next();
            let Some((j, out_block)) = next else {
                return;
            };
            if let Err(err) = decode_block(j, out_block, &mut scratch) {
                failed.store(true, Ordering::Relaxed);
                let mut slot = first_err.lock().unwrap_or_else(PoisonError::into_inner);
                // The queue assigned every smaller index before this one.
                if slot.as_ref().is_none_or(|(index, _)| j < *index) {
                    *slot = Some((j, err));
                }
                return;
            }
        }
    };

    thread::scope(|scope| {
        let handles: Vec<_> = helpers
            .filter_map(|helper| {
                thread::Builder::new()
                    .spawn_scoped(scope, || {
                        let _guard = HelperThreadGuard::enter();
                        work(Some(helper));
                    })
                    .ok()
            })
            .collect();
        work(None);
        for handle in handles {
            if let Err(payload) = handle.join() {
                std::panic::resume_unwind(payload);
            }
        }
    });

    if let Some((_, err)) = first_err
        .into_inner()
        .unwrap_or_else(PoisonError::into_inner)
    {
        Err(err)
    } else {
        Ok(())
    }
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

    use super::{
        DecodeClass, DecodeWork, TEST_LOCK, decode_blosc_blocks_parallel, decode_parallel,
        decode_threads_in_use,
    };
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    use super::{BLOSC_MAX_HELPERS, HelperThreadGuard, blosc_helpers_wanted};

    /// Work large enough for every helper the budget offers.
    const LARGE: DecodeWork = DecodeWork {
        bytes: usize::MAX,
        class: DecodeClass::FastCodec,
    };
    const SMALL: DecodeWork = DecodeWork {
        bytes: 1,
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
        let result =
            std::panic::catch_unwind(|| decode_parallel(vec![(); usize::MAX], LARGE, |()| ()));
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
                assert!(Instant::now() < deadline, "the first read was lent no helpers");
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
        assert_eq!(wanted(&zstd, 4, 128 * KIB - 1, 1, 48), 0, "under the threshold");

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

    #[test]
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    fn blosc_helpers_wanted_respects_thresholds_load_and_cap() {
        // Below block count or byte threshold -> inline.
        assert_eq!(blosc_helpers_wanted(3, 4 * 1024 * 1024, true, 1), 0);
        assert_eq!(blosc_helpers_wanted(4, 512 * 1024, true, 1), 0);
        assert_eq!(blosc_helpers_wanted(4, 1024 * 1024, false, 1), 3);
        assert_eq!(blosc_helpers_wanted(4, 1024 * 1024, false, 2), 0);
        assert_eq!(blosc_helpers_wanted(32, 8 * 1024 * 1024, false, 1), 7);
        assert_eq!(blosc_helpers_wanted(32, 8 * 1024 * 1024, true, 2), 3);
        assert_eq!(blosc_helpers_wanted(8, 8 * 1024 * 1024, true, 1), 3);
        // Entropy-coded 1 MiB (4 blocks) and fast-coded 2 MiB (8 blocks) fan out up to cap (3).
        assert_eq!(blosc_helpers_wanted(4, 1024 * 1024, true, 1), 3);
        assert_eq!(blosc_helpers_wanted(8, 2 * 1024 * 1024, false, 1), 3);
        assert_eq!(blosc_helpers_wanted(16, 4 * 1024 * 1024, true, 1), BLOSC_MAX_HELPERS);
        assert_eq!(blosc_helpers_wanted(16, 4 * 1024 * 1024, false, 2), BLOSC_MAX_HELPERS);
        // Under concurrent load (callers > 2) -> always inline.
        assert_eq!(blosc_helpers_wanted(16, 4 * 1024 * 1024, true, 3), 0);
        assert_eq!(blosc_helpers_wanted(16, 4 * 1024 * 1024, false, 8), 0);
    }

    #[test]
    fn decode_blosc_blocks_parallel_preserves_data_errors_and_permits() {
        let _test = TEST_LOCK.blocking_lock();
        let bsize = 256 * 1024;
        let mut out = vec![0u8; bsize * 16];
        decode_blosc_blocks_parallel(
            &mut out,
            bsize,
            true,
            || 0usize,
            |j, dst, scratch| -> Result<(), &'static str> {
                *scratch += 1;
                dst.fill((j as u8).wrapping_mul(17).wrapping_add(3));
                Ok(())
            },
        )
        .unwrap();
        for (j, blk) in out.chunks_exact(bsize).enumerate() {
            let expected = (j as u8).wrapping_mul(17).wrapping_add(3);
            assert!(blk.iter().all(|&b| b == expected), "block {j} mismatch");
        }
        assert_eq!(decode_threads_in_use(), 0);

        // Error in a middle block propagates cleanly and releases all helper permits.
        let mut out_err = vec![0u8; bsize * 16];
        let err = decode_blosc_blocks_parallel(
            &mut out_err,
            bsize,
            true,
            || (),
            |j, dst, _| -> Result<(), &'static str> {
                if j == 7 {
                    return Err("corrupt block 7");
                }
                dst.fill(1);
                Ok(())
            },
        )
        .unwrap_err();
        assert_eq!(err, "corrupt block 7");
        assert_eq!(decode_threads_in_use(), 0);
    }

    #[test]
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    fn decode_blosc_blocks_parallel_suppresses_nested_helper_fanout() {
        let _test = TEST_LOCK.blocking_lock();
        let _guard = HelperThreadGuard::enter();
        let caller_tid = thread::current().id();
        let bsize = 256 * 1024;
        let mut out = vec![0u8; bsize * 8];
        decode_blosc_blocks_parallel(
            &mut out,
            bsize,
            true,
            || (),
            |_, dst, _| -> Result<(), ()> {
                assert_eq!(
                    thread::current().id(),
                    caller_tid,
                    "nested helper must decode Blosc blocks inline"
                );
                dst.fill(42);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(decode_threads_in_use(), 0);
    }

    #[test]
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    fn caller_enter_is_reentrant_and_ignores_helpers() {
        let _test = TEST_LOCK.blocking_lock();
        assert_eq!(super::DECODING.0.load(Ordering::Relaxed), 0);
        {
            let _outer = super::Caller::enter();
            assert_eq!(super::DECODING.0.load(Ordering::Relaxed), 1);
            {
                let _nested = super::Caller::enter();
                assert_eq!(
                    super::DECODING.0.load(Ordering::Relaxed),
                    1,
                    "nested Caller::enter must not double-count DECODING"
                );
            }
            assert_eq!(super::DECODING.0.load(Ordering::Relaxed), 1);
        }
        assert_eq!(super::DECODING.0.load(Ordering::Relaxed), 0);
    }

    #[test]
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    fn decode_blosc_blocks_parallel_returns_lowest_block_error_deterministically() {
        let _test = TEST_LOCK.blocking_lock();
        if super::budget() < 2 {
            return;
        }
        let bsize = 256 * 1024;
        let mut out = vec![0u8; bsize * 8];
        let block1_failed = std::sync::atomic::AtomicBool::new(false);
        let err = decode_blosc_blocks_parallel(
            &mut out,
            bsize,
            true,
            || (),
            |j, dst, _| -> Result<(), usize> {
                if j == 0 {
                    // Wait briefly so another worker can fail block 1 first.
                    for _ in 0..200 {
                        if block1_failed.load(Ordering::Acquire) {
                            break;
                        }
                        thread::sleep(Duration::from_millis(1));
                    }
                    return Err(0);
                }
                if j == 1 {
                    block1_failed.store(true, Ordering::Release);
                    return Err(1);
                }
                dst.fill(1);
                Ok(())
            },
        )
        .unwrap_err();
        assert_eq!(err, 0, "must return lowest logical block index error");
        assert_eq!(decode_threads_in_use(), 0);
        assert_eq!(super::DECODING.0.load(Ordering::Relaxed), 0);
    }
}
