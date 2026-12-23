use super::*;
use crate::codec_primitives::crc32c;

fn minimal_sharding_cfg(chunks_per_shard: Vec<u64>) -> ShardingConfig {
    ShardingConfig {
        inner_chunk_shape: vec![1; chunks_per_shard.len()],
        chunks_per_shard,
        inner_codecs: vec![CodecSpec {
            name: "bytes".into(),
            configuration: Value::Null,
        }],
        index_codecs: vec![CodecSpec {
            name: "bytes".into(),
            configuration: Value::Null,
        }],
        index_location: IndexLocation::End,
    }
}

#[tokio::test]
async fn five_index_checksums_and_inner_index_bounds() {
    use serde_json::json;
    let mut codecs = vec![json!({"name":"bytes","configuration":{"endian":"little"}})];
    let mut index: Vec<_> = [0u64, 1].into_iter().flat_map(u64::to_le_bytes).collect();
    for _ in 0..5 {
        codecs.push(json!({"name":"crc32c"}));
        index.extend_from_slice(&crc32c(&index).to_le_bytes());
    }
    let meta = ArrayMeta::from_v3_value(&json!({
        "zarr_format":3, "node_type":"array", "data_type":"uint8", "shape":[1,1],
        "chunk_grid":{"name":"regular","configuration":{"chunk_shape":[1,1]}},
        "fill_value":0,
        "codecs":[{"name":"sharding_indexed","configuration":{
            "chunk_shape":[1,1], "codecs":["bytes"], "index_codecs":codecs
        }}]
    }))
    .unwrap();
    let cfg = ShardingConfig::from_meta(&meta).unwrap().unwrap();
    assert_eq!(
        ShardIndex::parse(&cfg, &index, "s").unwrap().entries,
        [Some((0, 1))]
    );
    let mut store = crate::MemoryStore::new();
    store.insert("c/0/0", [vec![42], index.clone()].concat());
    let cache = ShardIndexCache::new();
    assert_eq!(
        read_sharded_inner_chunk(&store, "", &meta, &cfg, &cache, &[0, 0])
            .await
            .unwrap(),
        Some(vec![42])
    );
    for idx in [&[0, 0, 7][..], &[0], &[1, 0], &[0, 1]] {
        assert!(matches!(
            read_sharded_inner_chunk(&store, "", &meta, &cfg, &cache, idx).await,
            Err(ZarrError::InvalidSelection { .. })
        ));
    }
    index[16] ^= 1;
    for end in (20..36).step_by(4) {
        let crc = crc32c(&index[..end]);
        index[end..end + 4].copy_from_slice(&crc.to_le_bytes());
    }
    assert!(ShardIndex::parse(&cfg, &index, "s").is_err());
}

#[test]
fn shard_index_rejects_overflowing_inner_chunk_count() {
    let cfg = minimal_sharding_cfg(vec![1u64 << 33, 1u64 << 33]);
    assert_eq!(cfg.checked_inner_chunk_count(), None);
    let err = cfg.index_encoded_bytes("c/0/0").unwrap_err();
    assert!(
        matches!(err, ZarrError::Codec { ref detail, .. } if detail.contains("overflow")),
        "expected overflow error, got {err:?}"
    );
}

#[test]
fn shard_index_rejects_oversized_index_bytes() {
    let count = (MAX_DECODED_CHUNK_BYTES as u64 / 16) + 1;
    let expected_bytes = (count * 16) as usize;
    let cfg = minimal_sharding_cfg(vec![count]);
    let err = cfg.index_encoded_bytes("c/0").unwrap_err();
    assert!(
        matches!(
            err,
            ZarrError::ChunkTooLarge {
                bytes,
                cap: MAX_DECODED_CHUNK_BYTES,
                ..
            } if bytes == expected_bytes
        ),
        "expected ChunkTooLarge for oversized shard index, got {err:?}"
    );
}

#[test]
fn shard_index_parse_rejects_oversized_inner_chunk_nbytes() {
    let cfg = minimal_sharding_cfg(vec![1]);
    let mut raw = Vec::with_capacity(16);
    raw.extend_from_slice(&0u64.to_le_bytes());
    raw.extend_from_slice(&((MAX_DECODED_CHUNK_BYTES as u64) + 1).to_le_bytes());
    let err = ShardIndex::parse(&cfg, &raw, "c/0").unwrap_err();
    assert!(
        matches!(
            err,
            ZarrError::ChunkTooLarge {
                cap: MAX_DECODED_CHUNK_BYTES,
                ..
            }
        ),
        "expected ChunkTooLarge for oversized inner chunk nbytes, got {err:?}"
    );
}

fn build_two_chunk_shard(chunk0: &[u8], chunk1: &[u8], swapped_layout: bool) -> Vec<u8> {
    // Equal-length shard with two 8-byte inner chunks + 32-byte trailing index.
    // Normal layout: chunk0 at 0..8, chunk1 at 8..16.
    // Swapped layout: chunk1 at 0..8, chunk0 at 8..16.
    assert_eq!(chunk0.len(), 8);
    assert_eq!(chunk1.len(), 8);
    let mut buf = Vec::with_capacity(48);
    if !swapped_layout {
        buf.extend_from_slice(chunk0);
        buf.extend_from_slice(chunk1);
        // index entry 0 -> (0, 8), entry 1 -> (8, 8)
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&8u64.to_le_bytes());
        buf.extend_from_slice(&8u64.to_le_bytes());
        buf.extend_from_slice(&8u64.to_le_bytes());
    } else {
        buf.extend_from_slice(chunk1);
        buf.extend_from_slice(chunk0);
        // index entry 0 -> (8, 8), entry 1 -> (0, 8)
        buf.extend_from_slice(&8u64.to_le_bytes());
        buf.extend_from_slice(&8u64.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&8u64.to_le_bytes());
    }
    buf
}

#[tokio::test]
async fn shard_replacement_between_index_and_payload_detects_mismatch_and_returns_consistent_chunk()
{
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::hierarchy::BoxFuture;

    struct GatedShardStore {
        state: Mutex<(String, Vec<u8>)>,
        next_revs: Mutex<Vec<(String, Vec<u8>)>>,
        tail_reads: AtomicUsize,
        range_mismatches: AtomicUsize,
        /// Automatically swap to the next revision on the first payload read after index read.
        swap_on_payload: bool,
    }

    impl GatedShardStore {
        fn maybe_swap(&self) {
            if !self.swap_on_payload {
                return;
            }
            let mut q = self.next_revs.lock().unwrap();
            if !q.is_empty() {
                let next = q.remove(0);
                *self.state.lock().unwrap() = next;
            }
        }
    }

    impl ZarrStore for GatedShardStore {
        fn get<'a>(&'a self, _key: &'a str) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
            Box::pin(async { Ok(None) })
        }

        fn get_suffix_with_size_and_validator<'a>(
            &'a self,
            _key: &'a str,
            suffix_bytes: u64,
        ) -> BoxFuture<'a, Result<Option<crate::store::SuffixWithSizeAndValidator>, ZarrError>>
        {
            Box::pin(async move {
                self.tail_reads.fetch_add(1, Ordering::SeqCst);
                let (rev, bytes) = self.state.lock().unwrap().clone();
                let total = bytes.len() as u64;
                let start = total.saturating_sub(suffix_bytes) as usize;
                Ok(Some((bytes[start..].to_vec(), total, Some(rev))))
            })
        }

        fn get_range_validated<'a>(
            &'a self,
            key: &'a str,
            start: u64,
            end: u64,
            validator: Option<&'a str>,
        ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
            let key = key.to_string();
            let expected = validator.map(str::to_string);
            Box::pin(async move {
                // Simulate shard replacement gated between index fetch and payload fetch.
                self.maybe_swap();
                let (rev, bytes) = self.state.lock().unwrap().clone();
                if let Some(ref exp) = expected
                    && *exp != rev
                {
                    self.range_mismatches.fetch_add(1, Ordering::SeqCst);
                    return Err(ZarrError::SourceChanged { key });
                }
                Ok(Some(bytes[start as usize..end as usize].to_vec()))
            })
        }
    }

    let v1_c0: Vec<u8> = [1.0f32, 2.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let v1_c1: Vec<u8> = [3.0f32, 4.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let v2_c0: Vec<u8> = [10.0f32, 20.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let v2_c1: Vec<u8> = [30.0f32, 40.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();

    let shard_v1 = build_two_chunk_shard(&v1_c0, &v1_c1, false);
    let shard_v2 = build_two_chunk_shard(&v2_c0, &v2_c1, true);
    assert_eq!(
        shard_v1.len(),
        shard_v2.len(),
        "shards must be equal length"
    );

    let cfg = ShardingConfig {
        inner_chunk_shape: vec![1, 2],
        chunks_per_shard: vec![1, 2],
        inner_codecs: vec![CodecSpec {
            name: "bytes".into(),
            configuration: serde_json::json!({ "endian": "little" }),
        }],
        index_codecs: vec![CodecSpec {
            name: "bytes".into(),
            configuration: serde_json::json!({ "endian": "little" }),
        }],
        index_location: IndexLocation::End,
    };
    let meta = crate::fixture::sharded_row_meta(4, "end");

    // 1. Single replacement between index and payload read (batch path):
    //    First payload attempt detects revision mismatch -> retries with v2 index -> returns v2_c0
    //    (NOT v2_c1 from reading offset 0..8 using v1's stale index!).
    let store = GatedShardStore {
        state: Mutex::new(("rev-1".into(), shard_v1.clone())),
        next_revs: Mutex::new(vec![("rev-2".into(), shard_v2.clone())]),
        tail_reads: AtomicUsize::new(0),
        range_mismatches: AtomicUsize::new(0),
        swap_on_payload: true,
    };
    let index_cache = ShardIndexCache::new();
    let (batch, _) =
        fetch_sharded_raw_batch_with_meta(&store, "", &meta, &cfg, &index_cache, &[vec![0, 0]], 4)
            .await
            .expect(
                "bounded retry after revision mismatch should succeed with consistent v2 chunk",
            );
    assert_eq!(store.range_mismatches.load(Ordering::SeqCst), 1);
    assert_eq!(store.tail_reads.load(Ordering::SeqCst), 2);
    let (raw, _) = batch[0].as_ref().expect("inner chunk present");
    assert_eq!(
        raw, &v2_c0,
        "must return consistent v2 inner chunk 0, never v1 index applied to swapped v2 bytes"
    );

    // 2. Single-chunk path (`read_sharded_inner_chunk`) also detects and recovers cleanly.
    let store_single = GatedShardStore {
        state: Mutex::new(("rev-1".into(), shard_v1.clone())),
        next_revs: Mutex::new(vec![("rev-2".into(), shard_v2.clone())]),
        tail_reads: AtomicUsize::new(0),
        range_mismatches: AtomicUsize::new(0),
        swap_on_payload: true,
    };
    let index_cache_single = ShardIndexCache::new();
    let got =
        read_sharded_inner_chunk(&store_single, "", &meta, &cfg, &index_cache_single, &[0, 0])
            .await
            .expect("single-chunk read should recover on bounded retry")
            .expect("chunk present");
    assert_eq!(store_single.range_mismatches.load(Ordering::SeqCst), 1);
    assert_eq!(got, v2_c0);

    // 3. Continuous mutation across both attempts surfaces `ZarrError::SourceChanged` instead
    //    of returning mixed bytes.
    let store_thrash = GatedShardStore {
        state: Mutex::new(("rev-1".into(), shard_v1)),
        next_revs: Mutex::new(vec![
            ("rev-2".into(), shard_v2.clone()),
            ("rev-3".into(), shard_v2),
        ]),
        tail_reads: AtomicUsize::new(0),
        range_mismatches: AtomicUsize::new(0),
        swap_on_payload: true,
    };
    let index_cache_thrash = ShardIndexCache::new();
    let err = fetch_sharded_raw_batch_with_meta(
        &store_thrash,
        "",
        &meta,
        &cfg,
        &index_cache_thrash,
        &[vec![0, 0]],
        4,
    )
    .await
    .expect_err("persistent mismatch must surface SourceChanged");
    assert!(
        matches!(err, ZarrError::SourceChanged { .. }),
        "expected SourceChanged, got {err:?}"
    );
}

struct CountingShardStore {
    inner: crate::hierarchy::MemoryStore,
    full_gets: std::sync::atomic::AtomicUsize,
    footer_gets: std::sync::Mutex<Vec<(String, u64)>>,
    payload_range_gets: std::sync::Mutex<Vec<(String, u64, u64)>>,
}

impl CountingShardStore {
    fn new(inner: crate::hierarchy::MemoryStore) -> Self {
        Self {
            inner,
            full_gets: std::sync::atomic::AtomicUsize::new(0),
            footer_gets: std::sync::Mutex::new(Vec::new()),
            payload_range_gets: std::sync::Mutex::new(Vec::new()),
        }
    }

    fn full_get_count(&self) -> usize {
        self.full_gets.load(std::sync::atomic::Ordering::SeqCst)
    }

    fn footer_gets(&self) -> Vec<(String, u64)> {
        self.footer_gets.lock().unwrap().clone()
    }

    fn payload_range_gets(&self) -> Vec<(String, u64, u64)> {
        self.payload_range_gets.lock().unwrap().clone()
    }
}

impl ZarrStore for CountingShardStore {
    fn get<'a>(
        &'a self,
        key: &'a str,
    ) -> crate::hierarchy::BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        self.full_gets
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        self.inner.get(key)
    }

    fn get_range<'a>(
        &'a self,
        key: &'a str,
        start: u64,
        end: u64,
    ) -> crate::hierarchy::BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        self.payload_range_gets
            .lock()
            .unwrap()
            .push((key.to_string(), start, end));
        self.inner.get_range(key, start, end)
    }

    fn size<'a>(
        &'a self,
        key: &'a str,
    ) -> crate::hierarchy::BoxFuture<'a, Result<Option<u64>, ZarrError>> {
        self.inner.size(key)
    }

    fn get_suffix_with_size_and_validator<'a>(
        &'a self,
        key: &'a str,
        suffix_bytes: u64,
    ) -> crate::hierarchy::BoxFuture<
        'a,
        Result<Option<crate::store::SuffixWithSizeAndValidator>, ZarrError>,
    > {
        self.footer_gets
            .lock()
            .unwrap()
            .push((key.to_string(), suffix_bytes));
        self.inner
            .get_suffix_with_size_and_validator(key, suffix_bytes)
    }

    fn get_shard_index_tail<'a>(
        &'a self,
        key: &'a str,
        index_bytes: u64,
        demanded_chunks: usize,
        total_inner_chunks: usize,
        uncompressed_shard_bytes: u64,
    ) -> crate::hierarchy::BoxFuture<'a, Result<Option<crate::store::ShardIndexTail>, ZarrError>>
    {
        self.footer_gets
            .lock()
            .unwrap()
            .push((key.to_string(), index_bytes));
        self.inner.get_shard_index_tail(
            key,
            index_bytes,
            demanded_chunks,
            total_inner_chunks,
            uncompressed_shard_bytes,
        )
    }
}

fn build_four_chunk_sharded_fixture()
-> (CountingShardStore, ArrayMeta, ShardingConfig, [[f32; 4]; 4]) {
    let expected: [[f32; 4]; 4] = [
        [1.0, 2.0, 3.0, 4.0],
        [10.0, 20.0, 30.0, 40.0],
        [100.0, 200.0, 300.0, 400.0],
        [1000.0, 2000.0, 3000.0, 4000.0],
    ];
    let meta_bytes = serde_json::to_vec(&serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [4, 4],
        "data_type": "float32",
        "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [4, 4] } },
        "chunk_key_encoding": { "name": "default", "configuration": { "separator": "/" } },
        "fill_value": "NaN",
        "codecs": [{
            "name": "sharding_indexed",
            "configuration": {
                "chunk_shape": [2, 2],
                "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
                "index_codecs": [
                    { "name": "bytes", "configuration": { "endian": "little" } },
                    { "name": "crc32c" }
                ],
                "index_location": "end"
            }
        }],
        "dimension_names": ["y", "x"]
    }))
    .unwrap();
    let meta = ArrayMeta::from_v3(&meta_bytes).unwrap();
    let cfg = ShardingConfig::from_meta(&meta)
        .unwrap()
        .expect("sharding_indexed config");

    let mut shard = Vec::new();
    let mut index = Vec::with_capacity(4 * 16 + 4);
    for chunk_vals in &expected {
        let offset = shard.len() as u64;
        for &v in chunk_vals {
            shard.extend_from_slice(&v.to_le_bytes());
        }
        let nbytes = (chunk_vals.len() * std::mem::size_of::<f32>()) as u64;
        index.extend_from_slice(&offset.to_le_bytes());
        index.extend_from_slice(&nbytes.to_le_bytes());
    }
    let checksum = crc32c(&index);
    index.extend_from_slice(&checksum.to_le_bytes());
    shard.extend_from_slice(&index);

    let mut mem = crate::hierarchy::MemoryStore::new();
    mem.insert(format!("arr/{}", meta.chunk_key(&[0, 0])), shard);
    (CountingShardStore::new(mem), meta, cfg, expected)
}

fn decode_f32_le(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect()
}

#[tokio::test]
async fn single_shard_then_batched_lookup_issues_exactly_one_shard_footer_get() {
    let (store, meta, cfg, expected) = build_four_chunk_sharded_fixture();
    let index_cache = ShardIndexCache::new();
    let shard_key = "arr/c/0/0".to_string();
    let index_bytes = cfg.index_encoded_bytes(&shard_key).unwrap();

    // 1. Single-shard inner-chunk lookup populates the shared ShardIndexCache with one footer GET.
    let single = read_sharded_inner_chunk(&store, "arr", &meta, &cfg, &index_cache, &[0, 0])
        .await
        .expect("single inner-chunk lookup should succeed")
        .expect("inner chunk [0, 0] present");
    assert_eq!(decode_f32_le(&single), expected[0]);
    assert_eq!(store.full_get_count(), 0);
    assert_eq!(store.footer_gets(), vec![(shard_key.clone(), index_bytes)]);
    assert_eq!(store.payload_range_gets(), vec![(shard_key.clone(), 0, 16)]);

    // 2. Follow-up batched lookup in the same shard hits the cached index (still 1 footer GET total).
    let (batch, _) = fetch_sharded_raw_batch_with_meta(
        &store,
        "arr",
        &meta,
        &cfg,
        &index_cache,
        &[vec![0, 1], vec![1, 0], vec![1, 1]],
        4,
    )
    .await
    .expect("batched lookup should succeed");
    assert_eq!(batch.len(), 3);
    for (slot, want) in batch.iter().zip(&expected[1..]) {
        let (raw, label) = slot.as_ref().expect("inner chunk present");
        let decoded = decode_sharded_inner_chunk(&meta, &cfg, raw, label).unwrap();
        assert_eq!(decode_f32_le(&decoded), *want);
    }

    assert_eq!(store.full_get_count(), 0);
    assert_eq!(
        store.footer_gets(),
        vec![(shard_key.clone(), index_bytes)],
        "single-shard + batched lookup must issue exactly one shard-footer GET"
    );
    assert_eq!(
        store.payload_range_gets(),
        vec![
            (shard_key.clone(), 0, 16),
            (shard_key.clone(), 16, 32),
            (shard_key.clone(), 32, 48),
            (shard_key, 48, 64),
        ]
    );
}

#[tokio::test]
async fn batched_then_single_shard_lookup_issues_exactly_one_shard_footer_get() {
    let (store, meta, cfg, expected) = build_four_chunk_sharded_fixture();
    let index_cache = ShardIndexCache::new();
    let shard_key = "arr/c/0/0".to_string();
    let index_bytes = cfg.index_encoded_bytes(&shard_key).unwrap();

    // 1. Batched multi-chunk lookup populates the shared ShardIndexCache with one footer GET.
    let (batch, _) = fetch_sharded_raw_batch_with_meta(
        &store,
        "arr",
        &meta,
        &cfg,
        &index_cache,
        &[vec![0, 0], vec![0, 1], vec![1, 0]],
        4,
    )
    .await
    .expect("batched lookup should succeed");
    assert_eq!(batch.len(), 3);
    for (slot, want) in batch.iter().zip(&expected[..3]) {
        let (raw, label) = slot.as_ref().expect("inner chunk present");
        let decoded = decode_sharded_inner_chunk(&meta, &cfg, raw, label).unwrap();
        assert_eq!(decode_f32_le(&decoded), *want);
    }
    assert_eq!(store.full_get_count(), 0);
    assert_eq!(store.footer_gets(), vec![(shard_key.clone(), index_bytes)]);
    assert_eq!(
        store.payload_range_gets(),
        vec![
            (shard_key.clone(), 0, 16),
            (shard_key.clone(), 16, 32),
            (shard_key.clone(), 32, 48),
        ]
    );

    // 2. Follow-up single-shard inner-chunk lookup hits the cached index (still 1 footer GET total).
    let single = read_sharded_inner_chunk(&store, "arr", &meta, &cfg, &index_cache, &[1, 1])
        .await
        .expect("single inner-chunk lookup should succeed")
        .expect("inner chunk [1, 1] present");
    assert_eq!(decode_f32_le(&single), expected[3]);

    assert_eq!(store.full_get_count(), 0);
    assert_eq!(
        store.footer_gets(),
        vec![(shard_key.clone(), index_bytes)],
        "batched + single-shard lookup must issue exactly one shard-footer GET"
    );
    assert_eq!(
        store.payload_range_gets(),
        vec![
            (shard_key.clone(), 0, 16),
            (shard_key.clone(), 16, 32),
            (shard_key.clone(), 32, 48),
            (shard_key, 48, 64),
        ]
    );
}

#[tokio::test]
async fn shard_index_rejects_entries_overlapping_index_for_start_and_end_locations() {
    let build_meta = |index_location: &str| {
        let meta = crate::fixture::sharded_row_meta(4, index_location);
        let cfg = ShardingConfig::from_meta(&meta).unwrap().unwrap();
        (meta, cfg)
    };

    // 1. IndexLocation::End: 16 bytes payload + 32 bytes index = 48 bytes total.
    // Entry 0 is valid [0..8), entry 1 is [12..20) which overlaps end index [16..48).
    let (meta_end, cfg_end) = build_meta("end");
    let mut shard_end = vec![0u8; 16];
    shard_end.extend_from_slice(&0u64.to_le_bytes());
    shard_end.extend_from_slice(&8u64.to_le_bytes());
    shard_end.extend_from_slice(&12u64.to_le_bytes());
    shard_end.extend_from_slice(&8u64.to_le_bytes());

    let mut store_end = crate::MemoryStore::new();
    store_end.insert("arr/c/0/0", shard_end);
    let err_end = read_sharded_inner_chunk(
        &store_end,
        "arr",
        &meta_end,
        &cfg_end,
        &ShardIndexCache::new(),
        &[0, 1],
    )
    .await
    .unwrap_err();
    assert!(
        matches!(err_end, ZarrError::Codec { ref detail, .. } if detail.contains("overlaps end shard index")),
        "expected end-index overlap error, got {err_end:?}"
    );

    // 2. IndexLocation::Start: 32 bytes index [0..32) + 16 bytes payload [32..48).
    // Entry 0 is [28..36) which overlaps start index [0..32), entry 1 is valid [40..48).
    let (meta_start, cfg_start) = build_meta("start");
    let mut shard_start = Vec::new();
    shard_start.extend_from_slice(&28u64.to_le_bytes());
    shard_start.extend_from_slice(&8u64.to_le_bytes());
    shard_start.extend_from_slice(&40u64.to_le_bytes());
    shard_start.extend_from_slice(&8u64.to_le_bytes());
    shard_start.extend_from_slice(&[0u8; 16]);

    let mut store_start = crate::MemoryStore::new();
    store_start.insert("arr/c/0/0", shard_start);
    let err_start = read_sharded_inner_chunk(
        &store_start,
        "arr",
        &meta_start,
        &cfg_start,
        &ShardIndexCache::new(),
        &[0, 0],
    )
    .await
    .unwrap_err();
    assert!(
        matches!(err_start, ZarrError::Codec { ref detail, .. } if detail.contains("overlaps start shard index")),
        "expected start-index overlap error, got {err_start:?}"
    );
}

#[test]
fn shard_index_cache_fifo_bounds_and_remove_cleans_queue() {
    let cache = ShardIndexCache::with_capacity(2);
    {
        let mut g = cache.indices.write().unwrap();
        g.insert("a".into(), None);
        g.insert("b".into(), None);
        assert_eq!(g.map.len(), 2);
        // Removing "a" and reinserting it puts "a" at the back so "b" is now oldest.
        g.remove("a");
        g.insert("a".into(), None);
        g.insert("c".into(), None);
        assert_eq!(g.map.len(), 2);
        assert!(g.get("b").is_none(), "oldest key 'b' must be evicted");
        assert!(g.get("a").is_some(), "reinserted key 'a' must survive");
        assert!(g.get("c").is_some());
    }
}

#[tokio::test]
async fn evicted_shard_index_can_be_read_again() {
    let cfg = minimal_sharding_cfg(vec![1]);
    let cache = ShardIndexCache::with_capacity(1);
    let mut store = crate::MemoryStore::new();
    let index = [0u64, 1].into_iter().flat_map(u64::to_le_bytes);
    store.insert(
        "shard",
        std::iter::once(42).chain(index).collect::<Vec<_>>(),
    );

    let first = cache
        .get_or_fetch(&store, "shard", &cfg)
        .await
        .unwrap()
        .unwrap();
    assert!(
        cache
            .get_or_fetch(&store, "missing", &cfg)
            .await
            .unwrap()
            .is_none()
    );
    let again = cache
        .get_or_fetch(&store, "shard", &cfg)
        .await
        .unwrap()
        .unwrap();
    assert!(!Arc::ptr_eq(&first, &again));
    assert_eq!(again.entries, [Some((0, 1))]);
    assert_eq!(cache.indices.read().unwrap().map.len(), 1);
}

mod recursive {
    use super::*;
    use crate::codecs::{PlaneSlicePlan, max_decoded_bytes_per_sample};
    use crate::{ChunkWindowRequest, MemoryStore, ZarrCaps, decode_chunk_bytes};
    use serde_json::json;

    fn shard(shape: &[u64], codecs: Value) -> Value {
        json!({"name":"sharding_indexed","configuration":{
            "chunk_shape":shape, "codecs":codecs,
            "index_codecs":[{"name":"bytes","configuration":{"endian":"little"}}]
        }})
    }

    fn meta(shape: &[u64], codecs: Value) -> ArrayMeta {
        ArrayMeta::from_v3_value(&json!({
            "zarr_format":3, "node_type":"array", "data_type":"uint8", "shape":shape,
            "chunk_grid":{"name":"regular","configuration":{"chunk_shape":shape}},
            "fill_value":42, "codecs":codecs
        }))
        .unwrap()
    }

    fn index(words: &[u64]) -> Vec<u8> {
        words.iter().copied().flat_map(u64::to_le_bytes).collect()
    }

    #[tokio::test]
    async fn nested_read_ranges_only_the_requested_inner_shard() {
        let leaf = shard(&[1, 1], json!(["bytes"]));
        let outer = shard(&[1, 2], json!([leaf]));
        let meta = meta(&[1, 4], json!([outer]));
        let cfg = ShardingConfig::from_meta(&meta).unwrap().unwrap();
        assert!(
            PlaneSlicePlan::try_compile(
                &meta,
                &cfg.inner_chunk_shape,
                &cfg.inner_codecs,
                0,
                1,
                &[],
                "k"
            )
            .unwrap()
            .is_none()
        );
        // Invalid first inner shard must not be fetched or decoded.
        let raw = [
            vec![99, 8],
            index(&[0, 1, u64::MAX, u64::MAX]),
            index(&[0, 1, 1, 33]),
        ]
        .concat();
        let mut store = MemoryStore::new();
        store.insert("c/0/0", raw);
        let store = CountingShardStore::new(store);
        let cache = ShardIndexCache::new();
        for _ in 0..2 {
            let got = read_sharded_inner_chunk(&store, "", &meta, &cfg, &cache, &[0, 1])
                .await
                .unwrap();
            assert_eq!(got, Some(vec![8, 42]));
        }
        assert_eq!(store.full_get_count(), 0);
        assert_eq!(store.footer_gets(), [("c/0/0".into(), 32)]);
        assert_eq!(
            store.payload_range_gets(),
            [("c/0/0".into(), 1, 34), ("c/0/0".into(), 1, 34)]
        );
    }

    #[test]
    fn shard_geometry_uses_transposed_dimensions() {
        let transpose = json!({"name":"transpose","configuration":{"order":[1,0]}});
        let valid = shard(&[3, 1], json!(["bytes"]));
        let m = meta(&[2, 3], json!([transpose, valid]));
        assert!(ShardingConfig::from_meta(&m).unwrap().is_none());
        let raw = [vec![1, 2, 3, 4, 5, 6], index(&[0, 3, 3, 3])].concat();
        assert_eq!(
            decode_chunk_bytes(&m, &raw, "k").unwrap(),
            [1, 2, 3, 4, 5, 6]
        );
        for shape in [vec![2, 1], vec![3], vec![0, 2]] {
            let invalid = shard(&shape, json!(["bytes"]));
            let m = meta(&[2, 3], json!([transpose, invalid]));
            assert!(matches!(
                max_decoded_bytes_per_sample(&m),
                Err(ZarrError::BadField {
                    field: "sharding_indexed.configuration.chunk_shape",
                    ..
                })
            ));
        }
    }

    #[test]
    fn depth_limit_counts_ranged_outer_stage() {
        let mut chain = json!(["bytes"]);
        let mut raw = vec![5];
        for depth in 1..=17 {
            chain = json!([shard(&[1, 1], chain)]);
            raw.extend(index(&[0, raw.len() as u64]));
            if depth < 16 {
                continue;
            }
            let m = meta(&[1, 1], chain.clone());
            if depth == 16 {
                assert!(m.stage_plan.is_some());
                assert_eq!(decode_chunk_bytes(&m, &raw, "k").unwrap(), [5]);
            } else {
                assert!(
                    ShardingConfig::from_meta(&m)
                        .unwrap_err()
                        .to_string()
                        .contains("depth")
                );
                assert!(
                    decode_chunk_bytes(&m, &raw, "k")
                        .unwrap_err()
                        .to_string()
                        .contains("depth")
                );
            }
        }
    }

    #[test]
    fn malformed_shard_chains_fail_during_planning() {
        let leaf = shard(&[1, 1], json!(["bytes"]));
        let mut cases = vec![
            json!(["bytes", leaf]),
            json!([leaf, "bytes"]),
            json!([leaf, leaf]),
            json!(["zstd", leaf]),
            json!([leaf,{"name":"transpose","configuration":{"order":[1,0]}}]),
            json!([shard(&[1, 1], json!(["bytes", "bytes"]))]),
            json!([shard(&[1, 1], json!([]))]),
        ];
        for bad in [
            json!({"index_location":"middle"}),
            json!({"index_codecs":["bytes"]}),
            json!({"index_codecs":[{"name":"bytes","configuration":{"endian":"wrong"}}]}),
            json!({"index_codecs":[{"name":"bytes","configuration":{"endian":"big"}},"gzip"]}),
            json!({"index_codecs":["crc32c",{"name":"bytes","configuration":{"endian":"big"}}]}),
        ] {
            let mut inner = leaf.clone();
            inner["configuration"]
                .as_object_mut()
                .unwrap()
                .extend(bad.as_object().unwrap().clone());
            cases.push(json!([shard(&[1, 1], json!([inner]))]));
            cases.push(json!([inner, "crc32c"]));
        }
        for chain in cases {
            let m = meta(&[2, 2], chain);
            assert!(m.stage_plan.is_none());
            assert!(max_decoded_bytes_per_sample(&m).is_err(), "{:?}", m.codecs);
        }
    }

    #[test]
    fn buffered_shards_validate_ranges_checksums_and_missing_fill() {
        for location in ["start", "end"] {
            let mut codec = shard(&[1, 1], json!(["bytes"]));
            codec["configuration"]["index_location"] = json!(location);
            let mut m = meta(&[1, 1], json!([codec]));
            assert!(decode_chunk_bytes(&m, &[0; 15], "k").is_err());
            for (off, len, detail) in [
                (1, 1, "overlaps"),
                (17, 1, "exceeds"),
                (u64::MAX - 1, 3, "overflows"),
            ] {
                let entry = index(&[off, len]);
                let raw = if location == "start" {
                    [entry, vec![0]].concat()
                } else {
                    [vec![0], entry].concat()
                };
                let err = decode_chunk_bytes(&m, &raw, "k").unwrap_err();
                assert!(err.to_string().contains(detail), "{err}");
            }
            assert!(matches!(
                decode_chunk_bytes(&m, &index(&[0, MAX_DECODED_CHUNK_BYTES as u64 + 1]), "k"),
                Err(ZarrError::ChunkTooLarge { .. })
            ));
            assert_eq!(decode_chunk_bytes(&m, &[255; 16], "k").unwrap(), [42]);
            m.fill_value = None;
            m.fill_value_typed = None;
            assert!(matches!(
                decode_chunk_bytes(&m, &[255; 16], "k"),
                Err(ZarrError::MissingChunk { .. })
            ));
            codec["configuration"]["index_codecs"]
                .as_array_mut()
                .unwrap()
                .push(json!("crc32c"));
            let m = meta(&[1, 1], json!([codec]));
            let raw = [vec![255; 16], vec![0; 4]].concat();
            assert!(
                decode_chunk_bytes(&m, &raw, "k")
                    .unwrap_err()
                    .to_string()
                    .contains("crc32c")
            );
        }
    }

    #[tokio::test]
    async fn nested_widening_and_index_sizes_checked_before_fetch() {
        let wide = shard(
            &[1, 1],
            json!([
                {"name":"astype","configuration":{"encode_dtype":"<u8"}},
                {"name":"bytes","configuration":{"endian":"big"}}
            ]),
        );
        let nested = shard(&[2, 2], json!([wide]));
        let store = CountingShardStore::new(MemoryStore::new());
        for (chain, expected) in [(json!([nested]), 32), (json!([nested, "zstd"]), 128)] {
            let m = meta(&[4, 4], chain);
            assert_eq!(max_decoded_bytes_per_sample(&m).unwrap(), 8);
            let caps = ZarrCaps {
                max_decoded_window_bytes: expected - 1,
                ..Default::default()
            };
            let err = ChunkWindowRequest::new("", &m, 0, 0, 1, 1)
                .with_caps(caps)
                .read_chunk_window(&store)
                .await
                .unwrap_err();
            assert!(
                matches!(err, ZarrError::CapExceeded {computed,..} if computed == expected),
                "{err}"
            );
        }
        assert_eq!(store.full_get_count(), 0);
        assert!(store.footer_gets().is_empty());
        let huge = 1 << 28;
        // Oversized shard index (2^28 entries * 16 bytes > 128 MiB) is rejected at plan time.
        let huge_index = meta(
            &[1, huge],
            json!([shard(&[1, 1], json!(["bytes"])), "gzip"]),
        );
        assert!(matches!(
            max_decoded_bytes_per_sample(&huge_index),
            Err(ZarrError::ChunkTooLarge { .. })
        ));
        // Unwritten chunks > 128 MiB must still open for metadata preflight and fill-only reads,
        // and reject only when decoding a written payload.
        let huge_unwritten = meta(&[1, huge], json!([shard(&[1, huge], json!(["bytes"]))]));
        assert!(
            ShardingConfig::from_meta(&huge_unwritten)
                .unwrap()
                .is_some()
        );
        assert_eq!(max_decoded_bytes_per_sample(&huge_unwritten).unwrap(), 1);
        let huge_wrapped = meta(
            &[1, huge],
            json!([shard(&[1, huge], json!(["bytes"])), "gzip"]),
        );
        assert_eq!(max_decoded_bytes_per_sample(&huge_wrapped).unwrap(), 1);
        assert!(matches!(
            decode_chunk_bytes(&huge_wrapped, &[], "k"),
            Err(ZarrError::ChunkTooLarge { .. })
        ));
    }

    #[test]
    fn nested_and_aliased_shard_decompression_shares_budget() {
        // Build a 1-entry inner shard padded with 40 MiB of zeros, gzip-compressed to ~40 KiB,
        // then alias 4 outer shard entries to that same compressed payload (4 * 40 MiB = 160 MiB
        // > MAX_DECODED_CHUNK_BYTES = 128 MiB). The shared decompression budget must reject it.
        let mut inner_shard = vec![0u8; 40 * 1024 * 1024];
        // Valid 1-entry inner shard: 4-byte u32 payload at offset 0, followed by 16-byte index at end.
        inner_shard[..4].copy_from_slice(&42u32.to_le_bytes());
        let tail = inner_shard.len() - 16;
        inner_shard[tail..tail + 8].copy_from_slice(&0u64.to_le_bytes());
        inner_shard[tail + 8..tail + 16].copy_from_slice(&4u64.to_le_bytes());
        let compressed = cogzilla_codec::CompressionCodec::Gzip
            .compress(&inner_shard, 1)
            .unwrap();
        let mut outer = compressed.clone();
        let clen = compressed.len() as u64;
        for _ in 0..4 {
            outer.extend_from_slice(&0u64.to_le_bytes());
            outer.extend_from_slice(&clen.to_le_bytes());
        }
        let inner = shard(&[1, 1], json!(["bytes"]));
        let m = meta(
            &[1, 4],
            json!([shard(&[1, 1], json!([inner, "gzip"])), "crc32c"]),
        );
        let crc = crc32c::crc32c(&outer);
        outer.extend_from_slice(&crc.to_le_bytes());
        let err = decode_chunk_bytes(&m, &outer, "bomb").unwrap_err();
        assert!(
            matches!(
                err,
                ZarrError::Codec { .. } | ZarrError::ChunkTooLarge { .. }
            ),
            "expected budget rejection, got {err:?}"
        );
    }
}

#[test]
fn batch_revisions_agree_in_either_completion_order_3473() {
    let fetch = |present, validator: Option<&str>, replaced: Option<Option<&str>>| ShardFetchMeta {
        present,
        validator: validator.map(Into::into),
        replaced: replaced.map(|stale| stale.map(Into::into)),
    };
    let reload = |from, to| fetch(true, Some(to), Some(Some(from)));
    let absent = fetch(false, None, None);
    let unversioned = fetch(true, None, None);
    let cases = [
        (
            "same version",
            fetch(true, Some("a"), None),
            fetch(true, Some("a"), None),
            true,
        ),
        ("both absent", absent.clone(), absent.clone(), true),
        (
            "both unversioned",
            unversioned.clone(),
            unversioned.clone(),
            true,
        ),
        (
            "reload to one version",
            reload("a", "b"),
            reload("a", "b"),
            true,
        ),
        (
            "reload to two versions",
            reload("a", "b"),
            reload("a", "c"),
            false,
        ),
        (
            "replaced, same validator",
            fetch(true, Some("a"), None),
            reload("a", "a"),
            false,
        ),
        (
            "replaced, no validator",
            unversioned.clone(),
            fetch(true, None, Some(None)),
            false,
        ),
        ("absent then written", absent, unversioned, false),
    ];
    let mut wrong = Vec::new();
    for (name, a, b, consistent) in cases {
        for (order, first, second) in [("forward", &a, &b), ("reverse", &b, &a)] {
            let batch = |m: &ShardFetchMeta| FxHashMap::from_iter([("s".to_string(), m.clone())]);
            let mut revisions = FxHashMap::default();
            check_batch_revisions(&mut revisions, &batch(first)).unwrap();
            let before = revisions.clone();
            // A shard first seen in a rejected batch must not be recorded either.
            let mut next = batch(second);
            next.insert("other".into(), fetch(true, Some("x"), None));
            let result = check_batch_revisions(&mut revisions, &next);
            if result.is_ok() != consistent {
                wrong.push(format!("{name} ({order}): {result:?}"));
            } else if !consistent && revisions != before {
                wrong.push(format!("{name} ({order}): revisions changed on error"));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}
