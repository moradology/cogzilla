//! Target-agnostic concurrent hash map (`DashMap` + `ahash` on `native-io`, `RwLock<HashMap>`
//! fallback on `!native-io` / `wasm32` so `getrandom` is never pulled into WASM bundles).

use std::borrow::Borrow;
use std::hash::Hash;

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub struct ConcurrentMap<K, V> {
    inner: dashmap::DashMap<K, V, ahash::RandomState>,
}

#[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
pub struct ConcurrentMap<K, V> {
    inner: std::sync::RwLock<std::collections::HashMap<K, V>>,
}

impl<K: Eq + Hash, V> Default for ConcurrentMap<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: Eq + Hash, V> ConcurrentMap<K, V> {
    pub fn new() -> Self {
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
                .ok()
                .and_then(|g| g.get(key).cloned())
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
            if let Ok(g) = self.inner.read()
                && let Some(v) = g.get(&key)
            {
                return v.clone();
            }
            let mut g = self.inner.write().unwrap_or_else(|e| e.into_inner());
            g.entry(key).or_insert_with(f).clone()
        }
    }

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
            let mut g = self.inner.write().unwrap_or_else(|e| e.into_inner());
            let should_remove = g.get_key_value(key).is_some_and(|(k, v)| pred(k, v));
            if should_remove {
                g.remove_entry(key)
            } else {
                None
            }
        }
    }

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
                .map(|g| g.contains_key(key))
                .unwrap_or(false)
        }
    }

    pub fn len(&self) -> usize {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            self.inner.len()
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            self.inner.read().map(|g| g.len()).unwrap_or(0)
        }
    }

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
            if let Ok(mut g) = self.inner.write() {
                g.clear();
            }
        }
    }

    /// Visit all `(K, V)` pairs and return the result of a fold/reduction (used for bounded LRU eviction).
    pub fn find_min_by_key<B: Ord>(&self, mut key_fn: impl FnMut(&V) -> B) -> Option<K>
    where
        K: Clone,
    {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            let mut best: Option<(K, B)> = None;
            for entry in &self.inner {
                let score = key_fn(entry.value());
                if best.as_ref().is_none_or(|(_, b)| score < *b) {
                    best = Some((entry.key().clone(), score));
                }
            }
            best.map(|(k, _)| k)
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            let g = self.inner.read().ok()?;
            let mut best: Option<(K, B)> = None;
            for (k, v) in g.iter() {
                let score = key_fn(v);
                if best.as_ref().is_none_or(|(_, b)| score < *b) {
                    best = Some((k.clone(), score));
                }
            }
            best.map(|(k, _)| k)
        }
    }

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
            self.inner.read().ok().and_then(|g| g.get(key).map(f))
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
            let mut g = self.inner.write().unwrap_or_else(|e| e.into_inner());
            match g.entry(key) {
                std::collections::hash_map::Entry::Occupied(o) => f(o.get(), false),
                std::collections::hash_map::Entry::Vacant(v) => {
                    let r = v.insert(init());
                    f(r, true)
                }
            }
        }
    }
}
