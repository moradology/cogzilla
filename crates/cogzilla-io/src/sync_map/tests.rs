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
