#![forbid(unsafe_code)]
//! Target-agnostic concurrent hash map (`DashMap` + `ahash` on `native-io`, `RwLock<HashMap>`
//! fallback on `!native-io` / `wasm32` so `getrandom` is never pulled into WASM bundles).
//!
//! Poisoned locks on the `RwLock` fallback consistently recover the inner map via
//! `.unwrap_or_else(|e| e.into_inner())`.

use std::borrow::Borrow;
use std::hash::Hash;

/// Target-agnostic concurrent hash map.
pub struct SyncMap<K, V> {
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    inner: dashmap::DashMap<K, V, ahash::RandomState>,
    #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
    inner: std::sync::RwLock<std::collections::HashMap<K, V>>,
}

impl<K: Eq + Hash, V> std::fmt::Debug for SyncMap<K, V> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        let len = self.inner.len();
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        let len = self.inner.read().map(|g| g.len()).unwrap_or(0);
        f.debug_struct("SyncMap")
            .field("len", &len)
            .finish_non_exhaustive()
    }
}

impl<K: Eq + Hash, V> Default for SyncMap<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: Eq + Hash, V> SyncMap<K, V> {
    pub fn new() -> Self {
        Self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            inner: dashmap::DashMap::with_hasher(ahash::RandomState::new()),
            #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
            inner: std::sync::RwLock::new(std::collections::HashMap::new()),
        }
    }

    pub fn with_capacity(cap: usize) -> Self {
        Self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            inner: dashmap::DashMap::with_capacity_and_hasher(cap, ahash::RandomState::new()),
            #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
            inner: std::sync::RwLock::new(std::collections::HashMap::with_capacity(cap)),
        }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            self.inner.len()
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            self.inner.read().unwrap_or_else(|e| e.into_inner()).len()
        }
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn clear(&self) {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            self.inner.clear();
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            self.inner.write().unwrap_or_else(|e| e.into_inner()).clear();
        }
    }

    #[inline(always)]
    pub fn contains_key<Q>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            self.inner.contains_key(key)
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            self.inner
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .contains_key(key)
        }
    }

    #[inline(always)]
    pub fn get_cloned<Q>(&self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
        V: Clone,
    {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            self.inner.get(key).map(|r| r.value().clone())
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            self.inner
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .get(key)
                .cloned()
        }
    }

    #[inline(always)]
    pub fn with_value<Q, R>(&self, key: &Q, f: impl FnOnce(&V) -> R) -> Option<R>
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
            self.inner
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .get(key)
                .map(f)
        }
    }

    #[inline(always)]
    pub fn with_value_mut<Q, R>(&self, key: &Q, f: impl FnOnce(&mut V) -> R) -> Option<R>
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
                .unwrap_or_else(|e| e.into_inner())
                .get_mut(key)
                .map(f)
        }
    }

    #[inline(always)]
    pub fn insert(&self, key: K, value: V) -> Option<V> {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            self.inner.insert(key, value)
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            self.inner
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .insert(key, value)
        }
    }

    #[inline(always)]
    pub fn remove<Q>(&self, key: &Q) -> Option<(K, V)>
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

    #[inline(always)]
    pub fn remove_if<Q>(&self, key: &Q, pred: impl FnOnce(&K, &V) -> bool) -> Option<(K, V)>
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
            let mut guard = self.inner.write().unwrap_or_else(|e| e.into_inner());
            let should_remove = guard.get_key_value(key).is_some_and(|(k, v)| pred(k, v));
            if should_remove {
                guard.remove_entry(key)
            } else {
                None
            }
        }
    }

    pub fn get_or_insert_with(&self, key: K, f: impl FnOnce() -> V) -> V
    where
        V: Clone,
    {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            self.inner.entry(key).or_insert_with(f).value().clone()
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            {
                let guard = self.inner.read().unwrap_or_else(|e| e.into_inner());
                if let Some(v) = guard.get(&key) {
                    return v.clone();
                }
            }
            let mut guard = self.inner.write().unwrap_or_else(|e| e.into_inner());
            guard.entry(key).or_insert_with(f).clone()
        }
    }

    #[inline(always)]
    pub fn acquire_or_insert<R>(
        &self,
        key: K,
        on_occupied: impl FnOnce(&V) -> R,
        make_vacant: impl FnOnce() -> (V, R),
    ) -> R {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            use dashmap::mapref::entry::Entry;
            match self.inner.entry(key) {
                Entry::Occupied(occ) => on_occupied(occ.get()),
                Entry::Vacant(vac) => {
                    let (v, res) = make_vacant();
                    vac.insert(v);
                    res
                }
            }
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            use std::collections::hash_map::Entry;
            let mut guard = self.inner.write().unwrap_or_else(|e| e.into_inner());
            match guard.entry(key) {
                Entry::Occupied(occ) => on_occupied(occ.get()),
                Entry::Vacant(vac) => {
                    let (v, res) = make_vacant();
                    vac.insert(v);
                    res
                }
            }
        }
    }

    pub fn entry_or_insert_with<R>(
        &self,
        key: K,
        init: impl FnOnce() -> V,
        f: impl FnOnce(&V, bool) -> R,
    ) -> R {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            match self.inner.entry(key) {
                dashmap::mapref::entry::Entry::Occupied(o) => f(o.get(), false),
                dashmap::mapref::entry::Entry::Vacant(v) => {
                    let r = v.insert(init());
                    f(&r, true)
                }
            }
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            let mut guard = self.inner.write().unwrap_or_else(|e| e.into_inner());
            match guard.entry(key) {
                std::collections::hash_map::Entry::Occupied(o) => f(o.get(), false),
                std::collections::hash_map::Entry::Vacant(v) => {
                    let r = v.insert(init());
                    f(r, true)
                }
            }
        }
    }

    pub fn retain(&self, mut f: impl FnMut(&K, &mut V) -> bool) {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            self.inner.retain(|k, v| f(k, v));
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            self.inner
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .retain(|k, v| f(k, v));
        }
    }

    pub fn for_each(&self, mut f: impl FnMut(&K, &V)) {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            for item in self.inner.iter() {
                f(item.key(), item.value());
            }
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            let guard = self.inner.read().unwrap_or_else(|e| e.into_inner());
            for (k, v) in guard.iter() {
                f(k, v);
            }
        }
    }

    pub fn collect_candidates<T>(&self, mut f: impl FnMut(&K, &V) -> T) -> Vec<T> {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            self.inner
                .iter()
                .map(|item| f(item.key(), item.value()))
                .collect()
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            let guard = self.inner.read().unwrap_or_else(|e| e.into_inner());
            guard.iter().map(|(k, v)| f(k, v)).collect()
        }
    }

    /// Visit all `(K, V)` pairs and return the key with the minimum score (used for bounded LRU eviction).
    pub fn find_min_by_key<B: Ord>(&self, mut key_fn: impl FnMut(&V) -> B) -> Option<K>
    where
        K: Clone,
    {
        let mut best: Option<(K, B)> = None;
        self.for_each(|k, v| {
            let score = key_fn(v);
            if best.as_ref().is_none_or(|(_, b)| score < *b) {
                best = Some((k.clone(), score));
            }
        });
        best.map(|(k, _)| k)
    }
}
