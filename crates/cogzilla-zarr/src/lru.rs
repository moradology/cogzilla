//! Small, zero-dependency, exact-LRU bounded map for synchronous caches inside `cogzilla-zarr`.

use std::borrow::Borrow;
use std::collections::{BTreeMap, HashMap};
use std::hash::Hash;

#[derive(Debug)]
pub(crate) struct BoundedLruCache<K, V> {
    map: HashMap<K, (V, u64)>,
    order: BTreeMap<u64, K>,
    clock: u64,
    cap: usize,
}

impl<K: Eq + Hash + Clone, V> BoundedLruCache<K, V> {
    pub(crate) fn new(cap: usize) -> Self {
        Self {
            map: HashMap::new(),
            order: BTreeMap::new(),
            clock: 0,
            cap: cap.max(1),
        }
    }

    #[inline]
    fn tick(&mut self) -> u64 {
        self.clock = self.clock.wrapping_add(1);
        self.clock
    }

    pub(crate) fn get<Q>(&mut self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: Eq + Hash + ?Sized,
    {
        let (owned_key, old_stamp) = {
            let (k, (_, stamp)) = self.map.get_key_value(key)?;
            (k.clone(), *stamp)
        };
        let new_stamp = self.tick();
        self.order.remove(&old_stamp);
        self.order.insert(new_stamp, owned_key);
        let (val, stamp) = self.map.get_mut(key)?;
        *stamp = new_stamp;
        Some(val)
    }

    pub(crate) fn insert(&mut self, key: K, value: V) {
        if self.map.contains_key(&key) {
            let new_stamp = self.tick();
            if let Some((slot_val, old_stamp)) = self.map.get_mut(&key) {
                let prev = *old_stamp;
                *slot_val = value;
                *old_stamp = new_stamp;
                self.order.remove(&prev);
                self.order.insert(new_stamp, key);
            }
            return;
        }
        while self.map.len() >= self.cap {
            let Some((_, oldest_key)) = self.order.pop_first() else {
                break;
            };
            self.map.remove(&oldest_key);
        }
        let stamp = self.tick();
        self.order.insert(stamp, key.clone());
        self.map.insert(key, (value, stamp));
    }

    pub(crate) fn insert_if_absent(&mut self, key: K, value: V) {
        if self.map.contains_key(&key) {
            return;
        }
        self.insert(key, value);
    }

    pub(crate) fn remove<Q>(&mut self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: Eq + Hash + ?Sized,
    {
        let (val, stamp) = self.map.remove(key)?;
        self.order.remove(&stamp);
        Some(val)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_lru_promotes_on_get_and_evicts_coldest() {
        let mut lru = BoundedLruCache::new(3);
        lru.insert("a".to_string(), 1);
        lru.insert("b".to_string(), 2);
        lru.insert("c".to_string(), 3);
        // Promote "a" so "b" becomes the coldest entry.
        assert_eq!(lru.get("a"), Some(&1));
        // Duplicate insert_if_absent does not overwrite.
        lru.insert_if_absent("a".to_string(), 99);
        assert_eq!(lru.get("a"), Some(&1));
        // Inserting "d" evicts "b".
        lru.insert("d".to_string(), 4);
        assert_eq!(lru.get("b"), None);
        assert_eq!(lru.get("a"), Some(&1));
        assert_eq!(lru.get("c"), Some(&3));
        assert_eq!(lru.get("d"), Some(&4));
        // Remove cleans map and order.
        assert_eq!(lru.remove("c"), Some(3));
        assert_eq!(lru.get("c"), None);
    }
}
