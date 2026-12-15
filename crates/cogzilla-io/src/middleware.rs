//! Composable, zero-vtable RPITIT [`ByteStore`] middleware decorators.
//!
//! Stack any combination of middleware around a custom [`ByteStore`] implementation without
//! dynamic dispatch (`Box<dyn Future>` / `dyn ByteStore`) or implementing `CogBlockStore`:
//!
//! - [`AllowlistStore`] *(all targets)* — enforces [`UrlAllowlist`] before any inner I/O.
//! - [`CachedStore`] *(all targets)* — in-memory byte-budgeted LRU cache with per-key
//!   singleflight deduplication and zero-copy [`bytes::Bytes`] hits.
//! - [`LimitedStore`] *(`native-io`)* — per-origin AIMD concurrency limiting via
//!   [`OriginLimiterPool`].
//! - [`CoalescedStore`] *(`native-io`)* — cross-request and multi-range coalescing with
//!   active-flight attachment, EOF truncation checks, validator isolation, and cancellation abort.
//! - [`DiskCachedStore`] *(`native-io`)* — persistent crash-safe tier-2 disk cache backed by
//!   [`DiskBlockCache`].
//! - [`ByteStoreExt`] — ergonomic chaining trait (`.with_allowlist(...)`, `.with_cache(...)`,
//!   `.with_coalescing(...)`, `.with_limiter(...)`, `.with_disk_cache(...)`).

use std::sync::atomic::{AtomicU64, Ordering};

use crate::allowlist::UrlAllowlist;
use crate::byte_store::ByteStore;

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use crate::disk_cache::DiskBlockCache;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use crate::limiter::OriginLimiterPool;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use std::sync::Arc;

mod allowlist;
mod cache;
mod coalesce;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
mod disk_cache;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
mod limiter;

pub use allowlist::AllowlistStore;
pub use cache::CachedStore;
pub use coalesce::{CoalesceConfig, CoalescedStore};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub use disk_cache::{DiskCachedStore, FreshnessPolicy, Revision};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub use limiter::LimitedStore;

/// Process-unique counter for middleware store IDs (disjoint from `CogStore` and `MemoryByteStore`).
static NEXT_MIDDLEWARE_STORE_ID: AtomicU64 = AtomicU64::new(1 << 61);

#[inline]
pub(crate) fn next_middleware_store_id() -> u64 {
    NEXT_MIDDLEWARE_STORE_ID.fetch_add(1, Ordering::Relaxed)
}

/// Ergonomic chaining extension trait for stacking [`ByteStore`] middleware layers.
///
/// Recommended stacking order (outermost to innermost):
/// `AllowlistStore` -> `CachedStore` -> `DiskCachedStore` -> `CoalescedStore` -> `LimitedStore` -> `inner`,
/// built from the inside out:
///
/// ```no_run
/// # #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
/// # fn example() {
/// use cogzilla_io::{
///     ByteStoreExt, CoalesceConfig, MemoryByteStore, OriginLimiterPool, UrlAllowlist,
/// };
///
/// let store = MemoryByteStore::new()
///     .with_limiter(OriginLimiterPool::new(4, 32))
///     .with_coalescing(CoalesceConfig::default())
///     .with_cache(64 * 1024 * 1024)
///     .with_allowlist(UrlAllowlist::new(vec!["mem://allowed/".into()], false));
/// let _ = store;
/// # }
/// ```
pub trait ByteStoreExt: ByteStore + Sized {
    /// Enforce `allowlist` before every URI operation on `self`.
    fn with_allowlist(self, allowlist: UrlAllowlist) -> AllowlistStore<Self> {
        AllowlistStore::new(self, allowlist)
    }

    /// Add an in-memory byte-budgeted singleflight LRU cache in front of `self`.
    fn with_cache(self, max_bytes: u64) -> CachedStore<Self> {
        CachedStore::new(self, max_bytes)
    }

    /// Add per-origin AIMD concurrency limiting in front of `self`.
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    fn with_limiter(self, pool: OriginLimiterPool) -> LimitedStore<Self> {
        LimitedStore::new(self, pool)
    }

    /// Add range coalescing in front of `self` (cross-request + multi-range on native,
    /// intra-request multi-range on `wasm32` / `--no-default-features`).
    fn with_coalescing(self, config: CoalesceConfig) -> CoalescedStore<Self> {
        CoalescedStore::new(self, config)
    }

    /// Add a persistent tier-2 [`DiskBlockCache`] in front of `self`.
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    fn with_disk_cache(self, cache: Arc<DiskBlockCache>) -> DiskCachedStore<Self> {
        DiskCachedStore::new(self, cache)
    }

    /// Add a persistent range cache with an explicit freshness contract.
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    fn with_disk_cache_policy(
        self,
        cache: Arc<DiskBlockCache>,
        policy: FreshnessPolicy,
    ) -> DiskCachedStore<Self> {
        DiskCachedStore::with_policy(self, cache, policy)
    }
}

impl<S: ByteStore> ByteStoreExt for S {}

#[cfg(test)]
mod portable_tests {
    use std::future::Future;
    use std::pin::pin;
    use std::task::{Context, Poll, Waker};

    use super::*;
    use crate::{IoError, MemoryByteStore};

    fn poll_ready<F: Future>(fut: F) -> F::Output {
        let mut fut = pin!(fut);
        let waker = Waker::noop();
        let mut cx = Context::from_waker(waker);
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(out) => out,
            Poll::Pending => panic!("expected immediately ready future in portable test"),
        }
    }

    #[test]
    fn portable_allowlist_and_cached_store_work_without_native_io() {
        let mem = MemoryByteStore::new();
        mem.insert("https://ok.example/a.bin", b"0123456789abcdef".as_slice());
        mem.insert("https://evil.example/b.bin", b"secret".as_slice());

        let store = mem
            .clone()
            .with_cache(4096)
            .with_allowlist(UrlAllowlist::new(vec!["https://ok.example/".into()], false));

        // Forbidden URI rejected before touching cache or inner store.
        let err = poll_ready(store.get_range("https://evil.example/b.bin", 0, 6))
            .expect_err("must reject forbidden URI");
        assert!(matches!(err.root(), IoError::Forbidden(_)));
        let err_trav = poll_ready(store.get_range("https://ok.example/../b.bin", 0, 6))
            .expect_err("must reject traversal URI");
        assert!(matches!(err_trav.root(), IoError::Forbidden(_)));
        assert_eq!(mem.requests(), 0);

        // Allowed URI populates cache on miss, then serves zero-copy hit.
        let r1 = poll_ready(store.get_range("https://ok.example/a.bin", 4, 8))
            .expect("first allowed read");
        assert_eq!(&r1.bytes[..], b"456789ab");
        assert_eq!(mem.requests(), 1);

        let r2 = poll_ready(store.get_range("https://ok.example/a.bin", 4, 8))
            .expect("second allowed read");
        assert_eq!(r2.bytes.as_ptr(), r1.bytes.as_ptr());
        assert_eq!(mem.requests(), 1);

        // Portable CoalescedStore merges adjacent get_ranges into 1 inner fetch even without native-io.
        mem.reset_counters();
        let coalesced = mem
            .clone()
            .with_coalescing(CoalesceConfig::immediate().with_gap_threshold(16));
        let reqs = [
            crate::TileByteReq {
                slot: 0,
                offset: 0,
                len: 4,
            },
            crate::TileByteReq {
                slot: 1,
                offset: 8,
                len: 4,
            },
        ];
        let batch = poll_ready(coalesced.get_ranges("https://ok.example/a.bin", &reqs, 4))
            .expect("portable coalesced get_ranges");
        assert_eq!(&batch[0][..], b"0123");
        assert_eq!(&batch[1][..], b"89ab");
        assert_eq!(mem.requests(), 1);
    }
}
