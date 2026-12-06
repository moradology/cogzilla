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
    sync::{
        Mutex, PoisonError,
        atomic::{AtomicUsize, Ordering},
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

/// Coarse codec classification for helper-thread eligibility.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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
pub(crate) struct DecodeWork {
    /// Decoded bytes of all the chunks together.
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    pub(crate) bytes: usize,
    /// Coarse codec class governing the inline-vs-helper threshold.
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    pub(crate) class: DecodeClass,
}

impl DecodeWork {
    /// `chunks` chunks of `chunk_bytes` decoded bytes each, stored through `codecs`.
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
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

    /// On non-`native-io` or `wasm32` targets, decoding is always inline.
    #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
    pub(crate) fn new(_codecs: &[CodecSpec], _chunks: usize, _chunk_bytes: usize) -> Self {
        Self {}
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
    {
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
struct Caller;

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl Caller {
    fn enter() -> Self {
        DECODING.0.fetch_add(1, Ordering::Relaxed);
        Self
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl Drop for Caller {
    fn drop(&mut self) {
        DECODING.0.fetch_sub(1, Ordering::Relaxed);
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
                    .spawn_scoped(scope, || work(Some(helper)))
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
mod tests;
