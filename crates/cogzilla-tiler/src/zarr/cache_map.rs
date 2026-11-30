//! Internal lock-free/mutex map, monotonic timestamp, and singleflight lock primitives for Zarr caches.

//! `wasm32`-clean with `Instant` TTL checks gated off `wasm32`):
//! 1. [`ZarrRefCache`]: Icechunk immutable snapshot ID + TTL-bounded mutable branch/tag cache.
//! 2. [`ZarrHierarchyCache`]: `ByteBudget`/`EvictTarget`-bounded + singleflight-deduplicated store
//!    hierarchy + virtual store + per-validator [`ZarrGeoCache`].
//! 3. [`ZarrGeoCache`]: per-store-validator resolved `Arc<ZarrGeo>` (1D `Rectilinear1D` tables and
//!    2D `CurvilinearGrid2D` 16x16-patch BVH spatial indexes) keyed by `(group_path, variable)`.
//! 4. [`ZarrRemoteChunkCache`]: 128 MiB `ByteBudget`/`EvictTarget`-bounded + singleflight remote
//!    chunk & byte-range cache + `size_cache` (up to 8,192 entries).
//! 5. [`ZarrShardIndexCache`]: 16 MiB `ByteBudget`/`EvictTarget`-bounded + singleflight cache
//!    dedicated to Zarr v3 `sharding_indexed` footers + `total_size`.

use std::borrow::Borrow;
use std::hash::Hash;
use std::sync::Arc;
use std::time::Duration;



/// Target-agnostic monotonic timestamp (`std::time::Instant` on native, no-op on `wasm32`
/// where `Instant::now()` panics at runtime).
#[derive(Clone, Copy, Debug)]
pub struct Timestamp {
    #[cfg(not(target_arch = "wasm32"))]
    inner: std::time::Instant,
}

impl Timestamp {
    #[inline]
    pub fn now() -> Self {
        Self {
            #[cfg(not(target_arch = "wasm32"))]
            inner: std::time::Instant::now(),
        }
    }

    #[inline]
    pub fn elapsed(&self) -> Duration {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.inner.elapsed()
        }
        #[cfg(target_arch = "wasm32")]
        {
            Duration::ZERO
        }
    }
}

/// Target-agnostic concurrent map supporting iteration, `remove_if`, and `retain` for `EvictTarget`.
pub(super) struct ZarrMap<K, V> {
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    inner: dashmap::DashMap<K, V, ahash::RandomState>,
    #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
    inner: std::sync::RwLock<std::collections::HashMap<K, V>>,
}

impl<K: Eq + Hash, V> Default for ZarrMap<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: Eq + Hash, V> ZarrMap<K, V> {
    pub(super) fn new() -> Self {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            Self {
                inner: dashmap::DashMap::with_hasher(ahash::RandomState::new()),
            }
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            Self {
                inner: std::sync::RwLock::new(std::collections::HashMap::new()),
            }
        }
    }

    pub(super) fn len(&self) -> usize {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            self.inner.len()
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            self.inner.read().map(|g| g.len()).unwrap_or(0)
        }
    }

    pub(super) fn clear(&self) {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            self.inner.clear();
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            if let Ok(mut g) = self.inner.write() {
                g.clear();
            }
        }
    }

    pub(super) fn insert(&self, key: K, val: V) -> Option<V> {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            self.inner.insert(key, val)
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            self.inner
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .insert(key, val)
        }
    }

    pub(super) fn remove<Q>(&self, key: &Q) -> Option<(K, V)>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            self.inner.remove(key)
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            self.inner
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .remove_entry(key)
        }
    }

    pub(super) fn remove_if<Q>(&self, key: &Q, pred: impl FnOnce(&K, &V) -> bool) -> Option<(K, V)>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            self.inner.remove_if(key, pred)
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            let mut g = self.inner.write().unwrap_or_else(|e| e.into_inner());
            let should_remove = g.get_key_value(key).is_some_and(|(k, v)| pred(k, v));
            if should_remove {
                g.remove_entry(key)
            } else {
                None
            }
        }
    }

    pub(super) fn with_value<Q, R>(&self, key: &Q, f: impl FnOnce(&V) -> R) -> Option<R>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            self.inner.get(key).map(|r| f(r.value()))
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            self.inner.read().ok().and_then(|g| g.get(key).map(f))
        }
    }

    pub(super) fn with_value_mut<Q, R>(&self, key: &Q, f: impl FnOnce(&mut V) -> R) -> Option<R>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            self.inner.get_mut(key).map(|mut r| f(r.value_mut()))
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            self.inner
                .write()
                .ok()
                .and_then(|mut g| g.get_mut(key).map(f))
        }
    }

    pub(super) fn get_or_insert_with(&self, key: K, f: impl FnOnce() -> V) -> V
    where
        V: Clone,
    {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            self.inner.entry(key).or_insert_with(f).value().clone()
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            if let Ok(g) = self.inner.read()
                && let Some(v) = g.get(&key)
            {
                return v.clone();
            }
            let mut g = self.inner.write().unwrap_or_else(|e| e.into_inner());
            g.entry(key).or_insert_with(f).clone()
        }
    }

    pub(super) fn collect_candidates<T>(&self, mut f: impl FnMut(&K, &V) -> T) -> Vec<T> {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            self.inner
                .iter()
                .map(|item| f(item.key(), item.value()))
                .collect()
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            self.inner
                .read()
                .map(|g| g.iter().map(|(k, v)| f(k, v)).collect())
                .unwrap_or_default()
        }
    }

    pub(super) fn retain(&self, mut f: impl FnMut(&K, &mut V) -> bool) {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            self.inner.retain(|k, v| f(k, v));
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            if let Ok(mut g) = self.inner.write() {
                g.retain(|k, v| f(k, v));
            }
        }
    }
}

/// Target-agnostic singleflight async lock (`tokio::sync::Mutex` on native-io, no-op on wasm32).
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub(crate) type FlightLock = Arc<tokio::sync::Mutex<()>>;
#[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
pub(crate) type FlightLock = Arc<()>;

#[inline]
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub(super) fn new_flight_lock() -> FlightLock {
    Arc::new(tokio::sync::Mutex::new(()))
}

#[inline]
#[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
pub(super) fn new_flight_lock() -> FlightLock {
    Arc::new(())
}

