use super::*;
use std::collections::HashMap;
use crate::fixture::{
    IcechunkArraySpec as TestArraySpec, IcechunkTestChunk as TestChunk,
    build_icechunk_manifest, build_icechunk_snapshot as build_test_snapshot,
};
use crate::hierarchy::MemoryStore;
use crate::store::RangeWithValidator;

fn build_test_manifest(id: [u8; 12], node_id: [u8; 8], chunks: &[TestChunk]) -> Vec<u8> {
    build_icechunk_manifest(id, &[(node_id, chunks)])
}

#[test]
fn crockford_base32_matches_icechunk_initial_snapshot_id() {
    let initial = [
        0x0b, 0x1c, 0xc8, 0xd6, 0x78, 0x75, 0x80, 0xf0, 0xe3, 0x3a, 0x65, 0x34,
    ];
    assert_eq!(encode_crockford(&initial), "1CECHNKREP0F1RSTCMT0");
}

#[test]
fn validates_ref_tokens_and_mutual_exclusion() {
    assert!(IcechunkRef::from_parts(Some("ABC"), Some("main"), None).is_err());
    assert!(IcechunkRef::from_parts(None, Some("a"), Some("b")).is_err());
    assert!(IcechunkRef::from_parts(None, Some("../../etc"), None).is_err());
    assert!(IcechunkRef::from_parts(None, None, Some("v1/foo")).is_err());
    assert!(IcechunkRef::from_parts(Some("snap%201"), None, None).is_err());
    assert_eq!(
        IcechunkRef::from_parts(None, Some("dev"), None).unwrap(),
        IcechunkRef::Branch("dev".into())
    );
}

#[cfg(feature = "c-codecs")]
#[tokio::test]
async fn array_zarr_json_round_trips_through_the_store() {
    let snap_id = [1; 12];
    let snapshot = build_test_snapshot(
        snap_id,
        br#"{"attributes":{}}"#,
        &[TestArraySpec {
            node_id: [1; 8],
            path: "/temp".into(),
            zarr_json: serde_json::to_vec(&serde_json::json!({
                "data_type": "int16",
                "codecs": [
                    {"name": "bytes", "configuration": {"endian": "little"}},
                    {"name": "zstd", "configuration": {"level": 3, "checksum": false}}
                ],
                "fill_value": -9,
                "chunk_key_encoding": {"name": "default", "configuration": {"separator": "."}}
            }))
            .unwrap(),
            shape: vec![(4, 2), (6, 2)],
            dim_names: vec!["lat".into(), "lon".into()],
            manifests: vec![],
        }],
    );
    let snap_id = encode_crockford(&snap_id);
    let mut backing = MemoryStore::new();
    backing.insert(format!("snapshots/{snap_id}"), snapshot);
    let store = IcechunkStore::open(Arc::new(backing), &IcechunkRef::Snapshot(snap_id))
        .await
        .unwrap();

    let bytes = store.get("temp/zarr.json").await.unwrap().unwrap();
    let actual = ArrayMeta::from_v3(&bytes).unwrap();
    let hierarchy = store.hierarchy();
    let expected = hierarchy.array("temp").unwrap();
    assert_eq!(actual.codecs, expected.codecs);
    assert_eq!(actual.fill_value, expected.fill_value);
    assert_eq!(actual.chunk_key, expected.chunk_key);
    assert_eq!(actual.shape, expected.shape);
    assert_eq!(actual.chunk_shape, expected.chunk_shape);
    assert_eq!(actual.dtype, expected.dtype);
    assert_eq!(actual.dimension_names, expected.dimension_names);

    let document: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(document["zarr_format"], 3);
    assert_eq!(document["node_type"], "array");
}

#[tokio::test]
async fn icechunk_time_travel_lazy_manifests_and_vcc_security() {
    let snap_t0 = [1u8; 12];
    let snap_t1 = [2u8; 12];
    let snap_t0_id = encode_crockford(&snap_t0);
    let snap_t1_id = encode_crockford(&snap_t1);

    let man_t0 = [10u8; 12];
    let man_t1_left = [11u8; 12];
    let man_t1_right = [12u8; 12];
    let man_t0_id = encode_crockford(&man_t0);
    let man_t1_left_id = encode_crockford(&man_t1_left);
    let man_t1_right_id = encode_crockford(&man_t1_right);

    let native_chunk = [20u8; 12];
    let native_chunk_id = encode_crockford(&native_chunk);

    let node_temp = [0xA1u8; 8];
    let arr_meta = serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [4, 4],
        "data_type": "float32",
        "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [2, 2] } },
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "dimension_names": ["lat", "lon"],
        "fill_value": "NaN"
    });
    let arr_meta_bytes = serde_json::to_vec(&arr_meta).unwrap();

    let s0_bytes = build_test_snapshot(
        snap_t0,
        br#"{"attributes":{}}"#,
        &[TestArraySpec {
            node_id: node_temp,
            path: "/temp".into(),
            zarr_json: arr_meta_bytes.clone(),
            shape: vec![(4, 2), (4, 2)],
            dim_names: vec!["lat".into(), "lon".into()],
            manifests: vec![(man_t0, vec![(0, 2), (0, 2)])],
        }],
    );
    let s1_bytes = build_test_snapshot(
        snap_t1,
        br#"{"attributes":{}}"#,
        &[TestArraySpec {
            node_id: node_temp,
            path: "/temp".into(),
            zarr_json: arr_meta_bytes,
            shape: vec![(4, 2), (4, 2)],
            dim_names: vec!["lat".into(), "lon".into()],
            manifests: vec![
                (man_t1_left, vec![(0, 2), (0, 1)]),
                (man_t1_right, vec![(0, 2), (1, 2)]),
            ],
        }],
    );

    let inline_t0: Vec<u8> = [10.0f32; 4].iter().flat_map(|v| v.to_le_bytes()).collect();
    let native_t1: Vec<u8> = [99.0f32; 4].iter().flat_map(|v| v.to_le_bytes()).collect();

    let mut mem = MemoryStore::new();
    mem.insert("config.yaml", b"virtual_chunk_containers:\n  - url_prefix: https://allowed.example/\n".to_vec());
    // t0 snapshot pinned by tag v1.0; branch.main has old seq & newer lex-first seq!
    mem.insert(format!("snapshots/{snap_t0_id}"), s0_bytes);
    mem.insert(format!("snapshots/{snap_t1_id}"), s1_bytes);
    mem.insert(
        format!("manifests/{man_t0_id}"),
        build_test_manifest(man_t0, node_temp, &[TestChunk::Inline(vec![0, 0], inline_t0.clone())]),
    );
    mem.insert(
        format!("manifests/{man_t1_left_id}"),
        build_test_manifest(
            man_t1_left,
            node_temp,
            &[TestChunk::Native(vec![0, 0], native_chunk, 128, 16)],
        ),
    );
    mem.insert(
        format!("manifests/{man_t1_right_id}"),
        build_test_manifest(
            man_t1_right,
            node_temp,
            &[TestChunk::Virtual(vec![0, 1], "https://evil.example/secret.bin".into(), 0, 16)],
        ),
    );
    let mut blob = vec![0u8; 200];
    blob[128..144].copy_from_slice(&native_t1);
    mem.insert(format!("chunks/{native_chunk_id}"), blob);

    // Icechunk inverted sequence keys: lex-first wins!
    mem.insert(
        "refs/branch.main/00000001.json",
        format!(r#"{{"snapshot":"{snap_t1_id}"}}"#).into_bytes(),
    );
    mem.insert(
        "refs/branch.main/00000002.json",
        format!(r#"{{"snapshot":"{snap_t0_id}"}}"#).into_bytes(),
    );
    mem.insert(
        "refs/tag.v1.0/ref.json",
        format!(r#"{{"snapshot":"{snap_t0_id}"}}"#).into_bytes(),
    );

    let backing = Arc::new(mem);

    // Open tag=v1.0 -> reads inline t0 value (10.0)
    let store_tag = IcechunkStore::open(
        Arc::clone(&backing) as Arc<dyn ZarrStore>,
        &IcechunkRef::Tag("v1.0".into()),
    )
    .await
    .unwrap();
    assert_eq!(store_tag.snapshot_id(), snap_t0_id);
    let c0 = store_tag.get("temp/c/0/0").await.unwrap().unwrap();
    assert_eq!(c0, inline_t0);

    // Open default (branch=main) -> picks lex-first 00000001.json = t1!
    let before = backing.get_count();
    let store_main = IcechunkStore::open(
        Arc::clone(&backing) as Arc<dyn ZarrStore>,
        &IcechunkRef::Default,
    )
    .await
    .unwrap();
    assert_eq!(store_main.snapshot_id(), snap_t1_id);
    // Only man_t1_left must be fetched when querying [0, 0] (man_t1_right pruned by extents!)
    let c1 = store_main.get("temp/c/0/0").await.unwrap().unwrap();
    assert_eq!(c1, native_t1);
    let gets_used = backing.get_count() - before;
    // Must NOT fetch man_t1_right!
    assert!(gets_used <= 6, "unexpectedly eager manifest reads: {gets_used}");

    // Querying [0, 1] hits unauthorized virtual chunk container -> Forbidden!
    let err = store_main.get("temp/c/0/1").await.unwrap_err();
    assert!(matches!(err, ZarrError::Forbidden(_)));
}

#[test]
fn vcc_prefix_matching_enforces_boundaries_and_rejects_traversal() {
    // Boundary matching
    assert!(vcc_prefix_matches("s3://bucket", "s3://bucket/a.tif"));
    assert!(vcc_prefix_matches("s3://bucket/", "s3://bucket/a.tif"));
    assert!(vcc_prefix_matches("s3://bucket", "s3://bucket"));
    assert!(vcc_prefix_matches("https://cdn.example/data", "https://cdn.example/data?sig=abc%2Fdef"));
    assert!(vcc_prefix_matches("https://cdn.example/data", "https://cdn.example/data#frag"));

    // Sibling bucket / host confusion must be rejected
    assert!(!vcc_prefix_matches("s3://bucket", "s3://bucket-other/a.tif"));
    assert!(!vcc_prefix_matches("https://cdn.example", "https://cdn.example.evil.test/a.tif"));

    // Dot-segment and percent-encoded traversal must be rejected
    assert!(!vcc_prefix_matches("s3://bucket", "s3://bucket/../other/a.tif"));
    assert!(!vcc_prefix_matches("s3://bucket", "s3://bucket/sub/../../other/a.tif"));
    assert!(!vcc_prefix_matches("s3://bucket", "s3://bucket/%2e%2e/other/a.tif"));
    assert!(!vcc_prefix_matches("s3://bucket", "s3://bucket/%252e%252e/other/a.tif"));
    assert!(!vcc_prefix_matches("s3://bucket", "s3://bucket/..\\other\\a.tif"));
}

#[tokio::test]
async fn icechunk_rejects_oversized_native_and_virtual_chunk_lengths() {
    let node_temp: [u8; 8] = [0xAA, 0xBB, 0xCC, 0xDD, 0x11, 0x22, 0x33, 0x44];
    let man_id: [u8; 12] = [0x21; 12];
    let snap_id: [u8; 12] = [0x31; 12];
    let native_cid: [u8; 12] = [0x41; 12];
    let snap_id_str = encode_crockford(&snap_id);
    let man_id_str = encode_crockford(&man_id);
    let native_cid_str = encode_crockford(&native_cid);
    let huge_len = (MAX_DECODED_CHUNK_BYTES as u64) + 1;

    let arr_meta = serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [4, 4],
        "data_type": "float32",
        "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [2, 2] } },
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "dimension_names": ["lat", "lon"],
        "fill_value": "NaN"
    });
    let arr_meta_bytes = serde_json::to_vec(&arr_meta).unwrap();

    let mut mem = MemoryStore::new();
    mem.insert(
        "config.yaml",
        b"virtual_chunk_containers:\n  - url_prefix: https://allowed.example/\n".to_vec(),
    );
    mem.insert(
        format!("snapshots/{snap_id_str}"),
        build_test_snapshot(
            snap_id,
            br#"{"attributes":{}}"#,
            &[TestArraySpec {
                node_id: node_temp,
                path: "/temp".into(),
                zarr_json: arr_meta_bytes,
                shape: vec![(4, 2), (4, 2)],
                dim_names: vec!["lat".into(), "lon".into()],
                manifests: vec![(man_id, vec![(0, 2), (0, 2)])],
            }],
        ),
    );
    mem.insert(
        format!("manifests/{man_id_str}"),
        build_test_manifest(
            man_id,
            node_temp,
            &[
                TestChunk::Native(vec![0, 0], native_cid, 0, huge_len),
                TestChunk::Virtual(
                    vec![0, 1],
                    "https://allowed.example/blob.bin".into(),
                    0,
                    huge_len,
                ),
            ],
        ),
    );
    mem.insert(
        "refs/branch.main/00000001.json",
        format!(r#"{{"snapshot":"{snap_id_str}"}}"#).into_bytes(),
    );

    let backing = Arc::new(mem);
    let store = IcechunkStore::open(
        Arc::clone(&backing) as Arc<dyn ZarrStore>,
        &IcechunkRef::Default,
    )
    .await
    .unwrap();

    // Native get + get_range + synthetic __icechunk_native__ key must reject oversized length.
    let err = store.get("temp/c/0/0").await.unwrap_err();
    assert!(matches!(err, ZarrError::ChunkTooLarge { .. }), "{err:?}");
    let err = store.get_range("temp/c/0/0", 0, huge_len).await.unwrap_err();
    assert!(matches!(err, ZarrError::ChunkTooLarge { .. }), "{err:?}");
    let err = store
        .get(&format!("__icechunk_native__/{native_cid_str}/0/{huge_len}"))
        .await
        .unwrap_err();
    assert!(matches!(err, ZarrError::ChunkTooLarge { .. }), "{err:?}");

    // Virtual get + get_range + get_external_ranges must reject oversized length.
    let err = store.get("temp/c/0/1").await.unwrap_err();
    assert!(matches!(err, ZarrError::ChunkTooLarge { .. }), "{err:?}");
    let err = store.get_range("temp/c/0/1", 0, huge_len).await.unwrap_err();
    assert!(matches!(err, ZarrError::ChunkTooLarge { .. }), "{err:?}");
    let err = store
        .get_external_ranges("https://allowed.example/blob.bin", &[(0, huge_len)])
        .await
        .unwrap_err();
    assert!(matches!(err, ZarrError::ChunkTooLarge { .. }), "{err:?}");
}

#[tokio::test]
async fn icechunk_sharded_array_caches_shard_index_via_get_range() {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::sharding::read_sharded_inner_chunk;
    use crate::{ShardIndexCache, ShardingConfig, read_chunk_window};

    struct CachingCountingBacking {
        inner: MemoryStore,
        range_cache: Mutex<HashMap<(String, u64, u64), Vec<u8>>>,
        index_range: (u64, u64),
        index_range_misses: AtomicUsize,
        range_misses: AtomicUsize,
        range_with_validator_calls: AtomicUsize,
    }

    impl ZarrStore for CachingCountingBacking {
        fn get<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
            self.inner.get(key)
        }
        fn get_range<'a>(
            &'a self,
            key: &'a str,
            start: u64,
            end: u64,
        ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
            let cache_key = (key.to_string(), start, end);
            if let Some(hit) = self.range_cache.lock().unwrap().get(&cache_key).cloned() {
                return Box::pin(async move { Ok(Some(hit)) });
            }
            self.range_misses.fetch_add(1, Ordering::Relaxed);
            if (start, end) == self.index_range {
                self.index_range_misses.fetch_add(1, Ordering::Relaxed);
            }
            Box::pin(async move {
                let fetched = self.inner.get_range(key, start, end).await?;
                if let Some(ref bytes) = fetched {
                    self.range_cache
                        .lock()
                        .unwrap()
                        .insert(cache_key, bytes.clone());
                }
                Ok(fetched)
            })
        }
        fn get_range_with_validator<'a>(
            &'a self,
            key: &'a str,
            start: u64,
            end: u64,
        ) -> BoxFuture<'a, Result<Option<RangeWithValidator>, ZarrError>> {
            self.range_with_validator_calls
                .fetch_add(1, Ordering::Relaxed);
            Box::pin(async move {
                Ok(self
                    .inner
                    .get_range(key, start, end)
                    .await?
                    .map(|b| (b, Some("etag-1".to_string()))))
            })
        }
        fn list_dir<'a>(
            &'a self,
            prefix: &'a str,
        ) -> BoxFuture<'a, Result<Option<Vec<String>>, ZarrError>> {
            self.inner.list_dir(prefix)
        }
        fn list_prefix_objects<'a>(
            &'a self,
            prefix: &'a str,
            max_keys: usize,
        ) -> BoxFuture<'a, Result<Option<Vec<String>>, ZarrError>> {
            self.inner.list_prefix_objects(prefix, max_keys)
        }
    }

    let node_temp: [u8; 8] = [0x12; 8];
    let snap_id: [u8; 12] = [0x22; 12];
    let man_id: [u8; 12] = [0x32; 12];
    let native_cid: [u8; 12] = [0x42; 12];
    let snap_id_str = encode_crockford(&snap_id);
    let man_id_str = encode_crockford(&man_id);
    let native_cid_str = encode_crockford(&native_cid);

    let arr_meta = serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [1, 4],
        "data_type": "float32",
        "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [1, 4] } },
        "chunk_key_encoding": { "name": "default", "configuration": { "separator": "/" } },
        "fill_value": "NaN",
        "codecs": [{
            "name": "sharding_indexed",
            "configuration": {
                "chunk_shape": [1, 2],
                "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
                "index_codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
                "index_location": "end"
            }
        }],
        "dimension_names": ["y", "x"]
    });
    let arr_meta_bytes = serde_json::to_vec(&arr_meta).unwrap();

    let mut shard_bytes = Vec::new();
    for v in [10.0f32, 20.0, 30.0, 40.0] {
        shard_bytes.extend_from_slice(&v.to_le_bytes());
    }
    // Shard index at end: two 8-byte inner chunks at offsets 0 and 8.
    shard_bytes.extend_from_slice(&0u64.to_le_bytes());
    shard_bytes.extend_from_slice(&8u64.to_le_bytes());
    shard_bytes.extend_from_slice(&8u64.to_le_bytes());
    shard_bytes.extend_from_slice(&8u64.to_le_bytes());

    let prefix_pad = 32u64;
    let mut blob = vec![0xAAu8; prefix_pad as usize];
    blob.extend_from_slice(&shard_bytes);
    blob.extend_from_slice(&[0xBBu8; 16]);

    let mut mem = MemoryStore::new();
    mem.insert(
        format!("snapshots/{snap_id_str}"),
        build_test_snapshot(
            snap_id,
            br#"{"attributes":{}}"#,
            &[TestArraySpec {
                node_id: node_temp,
                path: "/temp".into(),
                zarr_json: arr_meta_bytes.clone(),
                shape: vec![(1, 1), (4, 4)],
                dim_names: vec!["y".into(), "x".into()],
                manifests: vec![(man_id, vec![(0, 1), (0, 1)])],
            }],
        ),
    );
    mem.insert(
        format!("manifests/{man_id_str}"),
        build_test_manifest(
            man_id,
            node_temp,
            &[TestChunk::Native(
                vec![0, 0],
                native_cid,
                prefix_pad,
                shard_bytes.len() as u64,
            )],
        ),
    );
    mem.insert(format!("chunks/{native_cid_str}"), blob);
    mem.insert(
        "refs/branch.main/00000001.json",
        format!(r#"{{"snapshot":"{snap_id_str}"}}"#).into_bytes(),
    );

    let index_range = (prefix_pad + 16, prefix_pad + shard_bytes.len() as u64);
    let backing = Arc::new(CachingCountingBacking {
        inner: mem,
        range_cache: Mutex::new(HashMap::new()),
        index_range,
        index_range_misses: AtomicUsize::new(0),
        range_misses: AtomicUsize::new(0),
        range_with_validator_calls: AtomicUsize::new(0),
    });
    let store = IcechunkStore::open(
        Arc::clone(&backing) as Arc<dyn ZarrStore>,
        &IcechunkRef::Default,
    )
    .await
    .unwrap();

    let meta = ArrayMeta::from_v3(&arr_meta_bytes).unwrap();
    let scfg = ShardingConfig::from_meta(&meta).unwrap().unwrap();

    // First read populates the shard index + first inner chunk in the backing range cache.
    let idx1 = ShardIndexCache::new();
    let c0 = read_sharded_inner_chunk(store.as_ref(), "temp", &meta, &scfg, &idx1, &[0, 0])
        .await
        .unwrap()
        .expect("first inner chunk");
    assert_eq!(
        c0,
        [10.0f32, 20.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>()
    );
    assert_eq!(backing.range_with_validator_calls.load(Ordering::Relaxed), 0);
    assert_eq!(backing.index_range_misses.load(Ordering::Relaxed), 1);
    let misses_after_first = backing.range_misses.load(Ordering::Relaxed);
    assert_eq!(misses_after_first, 2); // 1 shard index tail + 1 inner chunk

    // Second read with a fresh ShardIndexCache must hit the backing range cache (0 new misses).
    let idx2 = ShardIndexCache::new();
    let c0_again = read_sharded_inner_chunk(store.as_ref(), "temp", &meta, &scfg, &idx2, &[0, 0])
        .await
        .unwrap()
        .expect("second read");
    assert_eq!(c0_again, c0);
    assert_eq!(backing.range_misses.load(Ordering::Relaxed), misses_after_first);
    assert_eq!(backing.index_range_misses.load(Ordering::Relaxed), 1);
    assert_eq!(backing.range_with_validator_calls.load(Ordering::Relaxed), 0);

    // Parallel reads through read_chunk_window (which uses get_shard_index_tail) also
    // reuse the cached shard index without calling get_range_with_validator.
    let (w1, w2) = tokio::join!(
        read_chunk_window(store.as_ref(), "temp", &meta, 0, 0, 4, 1),
        read_chunk_window(store.as_ref(), "temp", &meta, 0, 0, 4, 1),
    );
    assert_eq!(w1.unwrap().blocks[1].as_ref().unwrap().data.get_f32(1), 40.0);
    assert_eq!(w2.unwrap().blocks[0].as_ref().unwrap().data.get_f32(0), 10.0);
    assert_eq!(backing.range_with_validator_calls.load(Ordering::Relaxed), 0);
    assert_eq!(backing.index_range_misses.load(Ordering::Relaxed), 1);
}
