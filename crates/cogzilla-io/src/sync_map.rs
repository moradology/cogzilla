#![forbid(unsafe_code)]
//! Target-agnostic concurrent hash map (`DashMap` + `ahash` on `native-io`, lock-free
//! `RefCell<FxHashMap>` on single-threaded `wasm32`, and `RwLock<FxHashMap>` fallback on
//! `!native-io` / threaded `wasm32`, so `getrandom` is never pulled into WASM bundles).
//!
//! Poisoned locks on the `RwLock` fallback consistently recover the inner map via
//! `.unwrap_or_else(|e| e.into_inner())`.

use std::borrow::Borrow;
use std::hash::Hash;

/// Target-agnostic concurrent hash map.
pub struct SyncMap<K, V> {
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    inner: dashmap::DashMap<K, V, ahash::RandomState>,
    #[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
    inner: std::cell::RefCell<rustc_hash::FxHashMap<K, V>>,
    #[cfg(all(
        not(all(feature = "native-io", not(target_arch = "wasm32"))),
        not(all(target_arch = "wasm32", not(target_feature = "atomics")))
    ))]
    inner: std::sync::RwLock<rustc_hash::FxHashMap<K, V>>,
}

impl<K: Eq + Hash, V> std::fmt::Debug for SyncMap<K, V> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        let len = self.inner.len();
        #[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
        let len = self.inner.try_borrow().map(|g| g.len()).unwrap_or(0);
        #[cfg(all(
            not(all(feature = "native-io", not(target_arch = "wasm32"))),
            not(all(target_arch = "wasm32", not(target_feature = "atomics")))
        ))]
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
            #[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
            inner: std::cell::RefCell::new(rustc_hash::FxHashMap::default()),
            #[cfg(all(
                not(all(feature = "native-io", not(target_arch = "wasm32"))),
                not(all(target_arch = "wasm32", not(target_feature = "atomics")))
            ))]
            inner: std::sync::RwLock::new(rustc_hash::FxHashMap::default()),
        }
    }

    pub fn with_capacity(cap: usize) -> Self {
        Self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            inner: dashmap::DashMap::with_capacity_and_hasher(cap, ahash::RandomState::new()),
            #[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
            inner: std::cell::RefCell::new(rustc_hash::FxHashMap::with_capacity_and_hasher(
                cap,
                Default::default(),
            )),
            #[cfg(all(
                not(all(feature = "native-io", not(target_arch = "wasm32"))),
                not(all(target_arch = "wasm32", not(target_feature = "atomics")))
            ))]
            inner: std::sync::RwLock::new(rustc_hash::FxHashMap::with_capacity_and_hasher(
                cap,
                Default::default(),
            )),
        }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            self.inner.len()
        }
        #[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
        {
            self.inner.borrow().len()
        }
        #[cfg(all(
            not(all(feature = "native-io", not(target_arch = "wasm32"))),
            not(all(target_arch = "wasm32", not(target_feature = "atomics")))
        ))]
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
        #[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
        {
            self.inner.borrow_mut().clear();
        }
        #[cfg(all(
            not(all(feature = "native-io", not(target_arch = "wasm32"))),
            not(all(target_arch = "wasm32", not(target_feature = "atomics")))
        ))]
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
        #[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
        {
            self.inner.borrow().contains_key(key)
        }
        #[cfg(all(
            not(all(feature = "native-io", not(target_arch = "wasm32"))),
            not(all(target_arch = "wasm32", not(target_feature = "atomics")))
        ))]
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
        #[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
        {
            self.inner.borrow().get(key).cloned()
        }
        #[cfg(all(
            not(all(feature = "native-io", not(target_arch = "wasm32"))),
            not(all(target_arch = "wasm32", not(target_feature = "atomics")))
        ))]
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
        #[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
        {
            self.inner.borrow().get(key).map(f)
        }
        #[cfg(all(
            not(all(feature = "native-io", not(target_arch = "wasm32"))),
            not(all(target_arch = "wasm32", not(target_feature = "atomics")))
        ))]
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
        #[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
        {
            self.inner.borrow_mut().get_mut(key).map(f)
        }
        #[cfg(all(
            not(all(feature = "native-io", not(target_arch = "wasm32"))),
            not(all(target_arch = "wasm32", not(target_feature = "atomics")))
        ))]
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
        #[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
        {
            self.inner.borrow_mut().insert(key, value)
        }
        #[cfg(all(
            not(all(feature = "native-io", not(target_arch = "wasm32"))),
            not(all(target_arch = "wasm32", not(target_feature = "atomics")))
        ))]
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
        #[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
        {
            self.inner.borrow_mut().remove_entry(key)
        }
        #[cfg(all(
            not(all(feature = "native-io", not(target_arch = "wasm32"))),
            not(all(target_arch = "wasm32", not(target_feature = "atomics")))
        ))]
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
        #[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
        {
            let mut guard = self.inner.borrow_mut();
            let should_remove = guard.get_key_value(key).is_some_and(|(k, v)| pred(k, v));
            if should_remove {
                guard.remove_entry(key)
            } else {
                None
            }
        }
        #[cfg(all(
            not(all(feature = "native-io", not(target_arch = "wasm32"))),
            not(all(target_arch = "wasm32", not(target_feature = "atomics")))
        ))]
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
        #[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
        {
            self.inner.borrow_mut().entry(key).or_insert_with(f).clone()
        }
        #[cfg(all(
            not(all(feature = "native-io", not(target_arch = "wasm32"))),
            not(all(target_arch = "wasm32", not(target_feature = "atomics")))
        ))]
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
        #[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
        {
            use std::collections::hash_map::Entry;
            let mut guard = self.inner.borrow_mut();
            match guard.entry(key) {
                Entry::Occupied(occ) => on_occupied(occ.get()),
                Entry::Vacant(vac) => {
                    let (v, res) = make_vacant();
                    vac.insert(v);
                    res
                }
            }
        }
        #[cfg(all(
            not(all(feature = "native-io", not(target_arch = "wasm32"))),
            not(all(target_arch = "wasm32", not(target_feature = "atomics")))
        ))]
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
        #[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
        {
            let mut guard = self.inner.borrow_mut();
            match guard.entry(key) {
                std::collections::hash_map::Entry::Occupied(o) => f(o.get(), false),
                std::collections::hash_map::Entry::Vacant(v) => {
                    let r = v.insert(init());
                    f(r, true)
                }
            }
        }
        #[cfg(all(
            not(all(feature = "native-io", not(target_arch = "wasm32"))),
            not(all(target_arch = "wasm32", not(target_feature = "atomics")))
        ))]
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
        #[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
        {
            self.inner.borrow_mut().retain(|k, v| f(k, v));
        }
        #[cfg(all(
            not(all(feature = "native-io", not(target_arch = "wasm32"))),
            not(all(target_arch = "wasm32", not(target_feature = "atomics")))
        ))]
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
        #[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
        {
            let guard = self.inner.borrow();
            for (k, v) in guard.iter() {
                f(k, v);
            }
        }
        #[cfg(all(
            not(all(feature = "native-io", not(target_arch = "wasm32"))),
            not(all(target_arch = "wasm32", not(target_feature = "atomics")))
        ))]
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
        #[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
        {
            let guard = self.inner.borrow();
            guard.iter().map(|(k, v)| f(k, v)).collect()
        }
        #[cfg(all(
            not(all(feature = "native-io", not(target_arch = "wasm32"))),
            not(all(target_arch = "wasm32", not(target_feature = "atomics")))
        ))]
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn basic_crud_and_debug_format() {
        let map: SyncMap<String, u32> = SyncMap::default();
        assert!(map.is_empty());
        assert_eq!(map.len(), 0);
        assert!(!map.contains_key("a"));
        assert_eq!(map.get_cloned("a"), None);

        assert_eq!(map.insert("a".to_string(), 10), None);
        assert_eq!(map.insert("b".to_string(), 20), None);
        assert_eq!(map.insert("a".to_string(), 15), Some(10));
        assert!(!map.is_empty());
        assert_eq!(map.len(), 2);
        assert!(map.contains_key("a"));
        assert_eq!(map.get_cloned("a"), Some(15));
        assert_eq!(map.get_cloned("b"), Some(20));

        let dbg = format!("{map:?}");
        assert!(dbg.contains("SyncMap"));
        assert!(dbg.contains("len: 2"));

        assert_eq!(map.remove("a"), Some(("a".to_string(), 15)));
        assert_eq!(map.remove("a"), None);
        assert_eq!(map.len(), 1);

        map.clear();
        assert!(map.is_empty());
        assert_eq!(map.len(), 0);
    }

    #[test]
    fn with_value_and_with_value_mut_operate_in_place() {
        let map: SyncMap<&str, Vec<u32>> = SyncMap::with_capacity(4);
        assert_eq!(map.with_value("k", |v| v.len()), None);
        assert_eq!(map.with_value_mut("k", |v| v.push(1)), None);

        map.insert("k", vec![1, 2]);
        assert_eq!(map.with_value("k", |v| v.len()), Some(2));
        let new_len = map.with_value_mut("k", |v| {
            v.push(3);
            v.len()
        });
        assert_eq!(new_len, Some(3));
        assert_eq!(map.get_cloned("k"), Some(vec![1, 2, 3]));
    }

    #[test]
    fn remove_if_respects_predicate() {
        let map: SyncMap<&str, u32> = SyncMap::new();
        map.insert("keep", 1);
        map.insert("drop", 2);

        assert_eq!(map.remove_if("missing", |_, _| true), None);
        assert_eq!(map.remove_if("keep", |_, v| *v == 99), None);
        assert!(map.contains_key("keep"));

        assert_eq!(map.remove_if("drop", |k, v| *k == "drop" && *v == 2), Some(("drop", 2)));
        assert!(!map.contains_key("drop"));
        assert_eq!(map.len(), 1);
    }

    #[test]
    fn entry_helpers_invoke_closures_only_when_needed() {
        let map: SyncMap<&str, u32> = SyncMap::new();
        let init_calls = AtomicUsize::new(0);

        // get_or_insert_with
        let v1 = map.get_or_insert_with("a", || {
            init_calls.fetch_add(1, Ordering::Relaxed);
            42
        });
        let v2 = map.get_or_insert_with("a", || {
            init_calls.fetch_add(1, Ordering::Relaxed);
            99
        });
        assert_eq!(v1, 42);
        assert_eq!(v2, 42);
        assert_eq!(init_calls.load(Ordering::Relaxed), 1);

        // acquire_or_insert
        let vacant_res = map.acquire_or_insert(
            "b",
            |_| panic!("should not be occupied"),
            || (100, "inserted"),
        );
        assert_eq!(vacant_res, "inserted");
        let occ_res = map.acquire_or_insert(
            "b",
            |v| *v + 1,
            || panic!("should not be vacant"),
        );
        assert_eq!(occ_res, 101);

        // entry_or_insert_with
        let (val, created) = map.entry_or_insert_with("c", || 7, |v, is_new| (*v, is_new));
        assert_eq!((val, created), (7, true));
        let (val2, created2) = map.entry_or_insert_with(
            "c",
            || panic!("init must not run on occupied key"),
            |v, is_new| (*v, is_new),
        );
        assert_eq!((val2, created2), (7, false));
    }

    #[test]
    fn retain_for_each_collect_candidates_and_find_min_by_key() {
        let map: SyncMap<u32, u32> = SyncMap::new();
        assert_eq!(map.find_min_by_key(|v| *v), None);

        for i in 1..=6u32 {
            map.insert(i, i * 10);
        }
        assert_eq!(map.find_min_by_key(|v| *v), Some(1));

        // Retain even keys and double their values.
        map.retain(|k, v| {
            if k % 2 == 0 {
                *v *= 2;
                true
            } else {
                false
            }
        });
        assert_eq!(map.len(), 3);
        assert_eq!(map.find_min_by_key(|v| *v), Some(2));

        let mut sum = 0u32;
        map.for_each(|_, v| sum += *v);
        assert_eq!(sum, 40 + 80 + 120);

        let mut pairs = map.collect_candidates(|k, v| (*k, *v));
        pairs.sort_unstable();
        assert_eq!(pairs, vec![(2, 40), (4, 80), (6, 120)]);
    }

    #[test]
    fn concurrent_threads_insert_and_deduplicate_cleanly() {
        let map: Arc<SyncMap<u32, u32>> = Arc::new(SyncMap::new());
        let created_count = Arc::new(AtomicUsize::new(0));
        let mut handles = Vec::new();
        for t in 0..4u32 {
            let m = Arc::clone(&map);
            let c = Arc::clone(&created_count);
            handles.push(std::thread::spawn(move || {
                for k in 0..64u32 {
                    m.entry_or_insert_with(
                        k,
                        || t,
                        |_, created| {
                            if created {
                                c.fetch_add(1, Ordering::Relaxed);
                            }
                        },
                    );
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(map.len(), 64);
        assert_eq!(created_count.load(Ordering::Relaxed), 64);
    }
}
