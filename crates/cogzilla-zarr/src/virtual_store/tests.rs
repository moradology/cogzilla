use super::*;
use crate::codecs::hdf5_fletcher32;
use crate::hierarchy::MemoryStore;
use crate::reader::read_chunk_window;
use crate::{ArrayMeta, ChunkKeyEncoding, CodecSpec, Endianness, ZarrVersion};
use cogzilla_raster::SampleType;
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};

struct MapResolver {
    map: HashMap<String, ChunkLocation>,
}

impl VirtualChunkResolver for MapResolver {
    fn resolve_chunk<'a>(
        &'a self,
        key: &'a str,
    ) -> BoxFuture<'a, Result<Option<ChunkLocation>, ZarrError>> {
        let loc = self.map.get(key).cloned();
        Box::pin(async move { Ok(loc) })
    }
}

struct CountingRangeStore {
    inner: MemoryStore,
    external_calls: AtomicUsize,
    remote: bool,
}

impl ZarrStore for CountingRangeStore {
    fn get<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        self.inner.get(key)
    }
    fn get_range<'a>(
        &'a self,
        key: &'a str,
        start: u64,
        end: u64,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        self.inner.get_range(key, start, end)
    }
    fn is_remote_store(&self) -> bool {
        self.remote
    }
    fn get_external_ranges<'a>(
        &'a self,
        uri: &'a str,
        ranges: &'a [(u64, u64)],
    ) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, ZarrError>> {
        Box::pin(async move {
            self.check_external_uri(uri)?;
            self.external_calls.fetch_add(1, Ordering::Relaxed);
            self.inner.get_external_ranges(uri, ranges).await
        })
    }
}

fn run_async<F: std::future::Future>(fut: F) -> F::Output {
    tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap()
        .block_on(fut)
}

#[test]
fn virtual_resolver_batches_external_ranges_decodes_fletcher32_and_blocks_ssrf() {
    // Build a synthetic NetCDF4-like blob holding 2 fletcher32-protected 2x2 f32 chunks back-to-back.
    let vals0: [f32; 4] = [1.0, 2.0, 3.0, 4.0];
    let vals1: [f32; 4] = [10.0, 20.0, 30.0, 40.0];
    let mk_f32_fletcher = |vs: [f32; 4]| {
        let mut raw: Vec<u8> = vs.iter().flat_map(|v| v.to_le_bytes()).collect();
        let sum = hdf5_fletcher32(&raw);
        raw.extend_from_slice(&sum.to_le_bytes());
        raw
    };
    let c0 = mk_f32_fletcher(vals0);
    let c1 = mk_f32_fletcher(vals1);
    let c2_inline = mk_f32_fletcher([5.0, 6.0, 7.0, 8.0]);
    let c3_whole = mk_f32_fletcher([50.0, 60.0, 70.0, 80.0]);

    let mut nc_blob = Vec::new();
    nc_blob.extend_from_slice(&c0);
    nc_blob.extend_from_slice(&c1);

    let mut mem = MemoryStore::new();
    let ext_uri: Arc<str> = Arc::from("https://data.example/granule.nc");
    mem.insert(ext_uri.as_ref(), nc_blob);
    let whole_uri: Arc<str> = Arc::from("https://data.example/chunk3.bin");
    mem.insert(whole_uri.as_ref(), c3_whole);

    let mut map = HashMap::new();
    map.insert(
        "var/0.0".into(),
        ChunkLocation::ByteRange {
            uri: Arc::clone(&ext_uri),
            offset: 0,
            length: c0.len() as u64,
        },
    );
    map.insert(
        "var/0.1".into(),
        ChunkLocation::ByteRange {
            uri: Arc::clone(&ext_uri),
            offset: c0.len() as u64,
            length: c1.len() as u64,
        },
    );
    map.insert("var/1.0".into(), ChunkLocation::Inline(c2_inline));
    map.insert(
        "var/1.1".into(),
        ChunkLocation::WholeObject {
            uri: Arc::clone(&whole_uri),
        },
    );

    let counting = CountingRangeStore {
        inner: mem,
        external_calls: AtomicUsize::new(0),
        remote: true,
    };
    let vstore = VirtualZarrStore::new(counting, MapResolver { map }, true);

    let meta = ArrayMeta {
        version: ZarrVersion::V2,
        shape: vec![4, 4],
        chunk_shape: vec![2, 2],
        dtype: SampleType::Float32,
        string_dtype: None,
        endianness: Endianness::Little,
        fill_value: Some(f64::NAN),
        fill_value_typed: None,
        codecs: vec![CodecSpec {
            name: "fletcher32".into(),
            configuration: serde_json::Value::Null,
        }],
        chunk_key: ChunkKeyEncoding::V2 { separator: '.' },
        dimension_names: None,
        attributes: BTreeMap::new(),
        unreadable: None,
        cf_unsigned: false,
        stage_plan: None,
    };

    let blocks = run_async(read_chunk_window(&vstore, "var", &meta, 0, 0, 4, 4)).unwrap();
    assert_eq!(blocks.blocks.len(), 4);
    assert_eq!(blocks.blocks[0].as_ref().unwrap().data.get_f32(0), 1.0);
    assert_eq!(blocks.blocks[1].as_ref().unwrap().data.get_f32(3), 40.0);
    assert_eq!(blocks.blocks[2].as_ref().unwrap().data.get_f32(0), 5.0);
    assert_eq!(blocks.blocks[3].as_ref().unwrap().data.get_f32(3), 80.0);
    // Both ByteRange refs to granule.nc collapsed into a single batched get_external_ranges call!
    assert_eq!(vstore.inner.external_calls.load(Ordering::Relaxed), 1);

    // Remote manifest targeting file:///etc/passwd or /etc/passwd -> Forbidden with 0 fetches.
    for evil in [
        "file:///etc/passwd",
        "/etc/passwd",
        "../secret.nc",
        "ftp://bad/x",
    ] {
        let mut bad_map = HashMap::new();
        bad_map.insert(
            "var/0.0".into(),
            ChunkLocation::ByteRange {
                uri: Arc::from(evil),
                offset: 0,
                length: 16,
            },
        );
        let err = run_async(fetch_chunk_payloads(
            &VirtualZarrStore::new(MemoryStore::new(), MapResolver { map: bad_map }, true),
            &["var/0.0".to_string()],
            false,
            4,
        ))
        .unwrap_err();
        assert!(
            matches!(err, ZarrError::Forbidden(_)),
            "expected Forbidden for {evil}, got {err:?}"
        );
    }
}

#[test]
fn missing_virtual_target_returns_error_even_with_fill_value_while_absent_key_fills() {
    // 1. MemoryStore: ByteRange and WholeObject references whose target does not exist must
    //    return UpstreamError naming the chunk key, target URI, and reason even when has_fill=true.
    let mut map = HashMap::new();
    map.insert(
        "var/0.0".into(),
        ChunkLocation::ByteRange {
            uri: Arc::from("https://data.example/missing_granule.nc"),
            offset: 0,
            length: 16,
        },
    );
    map.insert(
        "var/0.1".into(),
        ChunkLocation::WholeObject {
            uri: Arc::from("https://data.example/missing_whole.bin"),
        },
    );
    let vstore = VirtualZarrStore::new(MemoryStore::new(), MapResolver { map }, true);

    let err_range = run_async(fetch_chunk_payloads(
        &vstore,
        &["var/0.0".to_string()],
        true,
        4,
    ))
    .unwrap_err();
    let msg_range = err_range.to_string();
    assert!(
        matches!(err_range, ZarrError::UpstreamError { .. }),
        "expected UpstreamError for missing ByteRange target, got {err_range:?}"
    );
    assert!(
        msg_range.contains("var/0.0"),
        "missing chunk key: {msg_range}"
    );
    assert!(
        msg_range.contains("missing_granule.nc"),
        "missing target URI: {msg_range}"
    );
    assert!(
        msg_range.to_ascii_lowercase().contains("not found"),
        "missing reason: {msg_range}"
    );

    let err_whole = run_async(fetch_chunk_payloads(
        &vstore,
        &["var/0.1".to_string()],
        true,
        4,
    ))
    .unwrap_err();
    let msg_whole = err_whole.to_string();
    assert!(
        matches!(err_whole, ZarrError::UpstreamError { .. }),
        "expected UpstreamError for missing WholeObject target, got {err_whole:?}"
    );
    assert!(
        msg_whole.contains("var/0.1"),
        "missing chunk key: {msg_whole}"
    );
    assert!(
        msg_whole.contains("missing_whole.bin"),
        "missing target URI: {msg_whole}"
    );
    assert!(
        msg_whole.to_ascii_lowercase().contains("not found"),
        "missing reason: {msg_whole}"
    );

    // 2. A chunk key with NO reference in the manifest is genuinely absent -> Ok(None) (fill).
    let absent = run_async(fetch_chunk_payloads(
        &vstore,
        &["var/1.1".to_string()],
        true,
        4,
    ))
    .unwrap();
    assert_eq!(absent, vec![None]);

    // 3. FsStore + KerchunkStore: missing local target file returns UpstreamError naming
    //    chunk key, target path, and ENOENT / OS error, both via fetch_chunk_payloads and get().
    let tmp = std::env::temp_dir().join(format!(
        "cogzilla_zarr_missing_target_{}",
        std::process::id()
    ));
    let _ = std::fs::create_dir_all(&tmp);
    let manifest_path = tmp.join("refs.json");
    let manifest = serde_json::json!({
        "version": 1,
        "refs": {
            ".zgroup": r#"{"zarr_format":2}"#,
            "temp/.zarray": r#"{"zarr_format":2,"shape":[4,4],"chunks":[2,2],"dtype":"<f4","fill_value":"NaN","order":"C","compressor":null}"#,
            "temp/0.0": ["./does_not_exist.nc", 0, 16],
            "temp/0.1": ["./does_not_exist_whole.bin"]
        }
    });
    let manifest_bytes = serde_json::to_vec(&manifest).unwrap();
    let kc = crate::KerchunkStore::from_json_bytes(
        crate::FsStore::new(&tmp),
        manifest_path.to_str().unwrap(),
        &manifest_bytes,
    )
    .unwrap();

    for (key, needle) in [
        ("temp/0.0", "does_not_exist.nc"),
        ("temp/0.1", "does_not_exist_whole.bin"),
    ] {
        let err = run_async(fetch_chunk_payloads(&kc, &[key.to_string()], true, 4)).unwrap_err();
        let msg = err.to_string();
        assert!(
            matches!(err, ZarrError::UpstreamError { .. }),
            "expected UpstreamError for {key}, got {err:?}"
        );
        assert!(msg.contains(key), "missing chunk key in {msg}");
        assert!(msg.contains(needle), "missing target path in {msg}");

        let get_err = run_async(kc.get(key)).unwrap_err();
        let get_msg = get_err.to_string();
        assert!(
            matches!(get_err, ZarrError::UpstreamError { .. }),
            "expected UpstreamError from get({key}), got {get_err:?}"
        );
        assert!(get_msg.contains(key), "missing chunk key in {get_msg}");
        assert!(get_msg.contains(needle), "missing target path in {get_msg}");
    }

    // Absent key in KerchunkStore returns Ok(None) (fill value).
    assert_eq!(run_async(kc.get("temp/1.1")).unwrap(), None);
    assert_eq!(
        run_async(fetch_chunk_payloads(
            &kc,
            &["temp/1.1".to_string()],
            true,
            4
        ))
        .unwrap(),
        vec![None]
    );
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn virtual_wrappers_route_mid_object_shards_ignore_decoys_and_preserve_native_validators() {
    use crate::sharding::{ShardIndexCache, ShardingConfig, read_sharded_inner_chunk};

    fn build_shard(c0: [f32; 2], c1: [f32; 2], extra_gap: usize) -> Vec<u8> {
        let mut buf = Vec::new();
        let b0: Vec<u8> = c0.iter().flat_map(|v| v.to_le_bytes()).collect();
        let b1: Vec<u8> = c1.iter().flat_map(|v| v.to_le_bytes()).collect();
        let off0 = 0u64;
        buf.extend_from_slice(&b0);
        buf.resize(buf.len() + extra_gap, 0xAA);
        let off1 = buf.len() as u64;
        buf.extend_from_slice(&b1);
        // 2-entry shard index at end: (offset, nbytes) as u64 LE pairs
        for (off, len) in [(off0, b0.len() as u64), (off1, b1.len() as u64)] {
            buf.extend_from_slice(&off.to_le_bytes());
            buf.extend_from_slice(&len.to_le_bytes());
        }
        buf
    }

    let real_shard = build_shard([101.0, 102.0], [201.0, 202.0], 0);
    let decoy_shard = build_shard([-999.0, -998.0], [-997.0, -996.0], 16);
    let native_shard = build_shard([301.0, 302.0], [401.0, 402.0], 0);
    let inline_shard = build_shard([501.0, 502.0], [601.0, 602.0], 0);
    let index_bytes = 32u64;

    let prefix_pad = 73u64;
    let suffix_pad = 111usize;
    let mut container = vec![0x55u8; prefix_pad as usize];
    container.extend_from_slice(&real_shard);
    container.extend(std::iter::repeat_n(0x66u8, suffix_pad));

    let ext_uri: Arc<str> = Arc::from("https://data.example/packed_shards.bin");

    struct ValidatedCountingStore {
        inner: MemoryStore,
        validator: String,
        external_calls: AtomicUsize,
    }

    impl ZarrStore for ValidatedCountingStore {
        fn get<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
            self.inner.get(key)
        }
        fn get_range<'a>(
            &'a self,
            key: &'a str,
            start: u64,
            end: u64,
        ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
            self.inner.get_range(key, start, end)
        }
        fn get_range_with_validator<'a>(
            &'a self,
            key: &'a str,
            start: u64,
            end: u64,
        ) -> BoxFuture<'a, Result<Option<RangeWithValidator>, ZarrError>> {
            let val = self.validator.clone();
            Box::pin(async move {
                Ok(self
                    .inner
                    .get_range(key, start, end)
                    .await?
                    .map(|b| (b, Some(val))))
            })
        }
        fn get_range_validated<'a>(
            &'a self,
            key: &'a str,
            start: u64,
            end: u64,
            validator: Option<&'a str>,
        ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
            if let Some(v) = validator
                && v != self.validator
            {
                let k = key.to_string();
                return Box::pin(async move { Err(ZarrError::SourceChanged { key: k }) });
            }
            self.inner.get_range(key, start, end)
        }
        fn size<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<u64>, ZarrError>> {
            self.inner.size(key)
        }
        fn get_suffix_with_size_and_validator<'a>(
            &'a self,
            key: &'a str,
            suffix_bytes: u64,
        ) -> BoxFuture<'a, Result<Option<SuffixWithSizeAndValidator>, ZarrError>> {
            let val = self.validator.clone();
            Box::pin(async move {
                Ok(self
                    .inner
                    .get_suffix_with_size(key, suffix_bytes)
                    .await?
                    .map(|(raw, total)| (raw, total, Some(val))))
            })
        }
        fn get_ranges_for_key_validated<'a>(
            &'a self,
            key: &'a str,
            ranges: &'a [(u64, u64)],
            validator: Option<&'a str>,
        ) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, ZarrError>> {
            if let Some(v) = validator
                && v != self.validator
            {
                let k = key.to_string();
                return Box::pin(async move { Err(ZarrError::SourceChanged { key: k }) });
            }
            self.inner.get_ranges_for_key(key, ranges)
        }
        fn get_external_ranges<'a>(
            &'a self,
            uri: &'a str,
            ranges: &'a [(u64, u64)],
        ) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, ZarrError>> {
            Box::pin(async move {
                self.external_calls.fetch_add(1, Ordering::Relaxed);
                self.inner.get_external_ranges(uri, ranges).await
            })
        }
        fn is_remote_store(&self) -> bool {
            true
        }
    }

    let mut mem = MemoryStore::new();
    // Decoy bytes planted directly at the logical shard key!
    mem.insert("arr/c/0/0", decoy_shard);
    // Native (un-virtualized) shard in the backing store.
    mem.insert("arr/c/0/1", native_shard.clone());
    // External container holding the real shard mid-object.
    mem.insert(ext_uri.as_ref(), container);

    let mut map = HashMap::new();
    map.insert(
        "arr/c/0/0".into(),
        ChunkLocation::ByteRange {
            uri: Arc::clone(&ext_uri),
            offset: prefix_pad,
            length: real_shard.len() as u64,
        },
    );
    map.insert(
        "arr/c/0/2".into(),
        ChunkLocation::Inline(inline_shard.clone()),
    );

    let backing = ValidatedCountingStore {
        inner: mem,
        validator: "rev-1".into(),
        external_calls: AtomicUsize::new(0),
    };
    let vstore = VirtualZarrStore::new(backing, MapResolver { map }, true);

    let meta_bytes = serde_json::to_vec(&serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [1, 12],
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
    }))
    .unwrap();
    let meta = ArrayMeta::from_v3(&meta_bytes).unwrap();
    let scfg = ShardingConfig::from_meta(&meta).unwrap().unwrap();

    // 1. Virtual mid-object shard: slice-relative size & logical tail coordinates, None validator.
    assert_eq!(
        run_async(vstore.size("arr/c/0/0")).unwrap(),
        Some(real_shard.len() as u64)
    );
    let tail = run_async(vstore.get_shard_index_tail("arr/c/0/0", index_bytes, 2, 2, 16))
        .unwrap()
        .expect("virtual shard tail");
    assert_eq!(tail.total_size, real_shard.len() as u64);
    assert_eq!(tail.start, real_shard.len() as u64 - index_bytes);
    assert_eq!(tail.start + tail.raw.len() as u64, real_shard.len() as u64);
    assert_eq!(tail.validator, None);

    // Per-URI batching preserved for multiple ranges on the virtual shard.
    let calls_before = vstore.inner.external_calls.load(Ordering::Relaxed);
    let batched = run_async(vstore.get_ranges_for_key("arr/c/0/0", &[(0, 8), (8, 8)])).unwrap();
    assert_eq!(
        vstore.inner.external_calls.load(Ordering::Relaxed) - calls_before,
        1
    );
    assert_eq!(batched[0].as_deref(), Some(&real_shard[0..8]));
    assert_eq!(batched[1].as_deref(), Some(&real_shard[8..16]));

    // Full sharded decode through read_chunk_window reads REAL embedded shard, NOT decoy!
    let blocks = run_async(read_chunk_window(&vstore, "arr", &meta, 0, 0, 12, 1)).unwrap();
    assert_eq!(blocks.blocks[0].as_ref().unwrap().data.get_f32(0), 101.0);
    assert_eq!(blocks.blocks[0].as_ref().unwrap().data.get_f32(1), 102.0);
    assert_eq!(blocks.blocks[1].as_ref().unwrap().data.get_f32(0), 201.0);
    assert_eq!(blocks.blocks[1].as_ref().unwrap().data.get_f32(1), 202.0);
    assert_eq!(blocks.blocks[2].as_ref().unwrap().data.get_f32(0), 301.0);
    assert_eq!(blocks.blocks[3].as_ref().unwrap().data.get_f32(0), 401.0);
    assert_eq!(blocks.blocks[4].as_ref().unwrap().data.get_f32(0), 501.0);
    assert_eq!(blocks.blocks[5].as_ref().unwrap().data.get_f32(0), 601.0);

    // 2. Native (un-virtualized) shard path preserves validators and SourceChanged rejection.
    let native_tail = run_async(vstore.get_shard_index_tail("arr/c/0/1", index_bytes, 1, 2, 16))
        .unwrap()
        .expect("native shard tail");
    assert_eq!(native_tail.total_size, native_shard.len() as u64);
    assert_eq!(native_tail.validator.as_deref(), Some("rev-1"));

    let (_, val) = run_async(vstore.get_range_with_validator("arr/c/0/1", 0, 8))
        .unwrap()
        .unwrap();
    assert_eq!(val.as_deref(), Some("rev-1"));

    let stale_err =
        run_async(vstore.get_range_validated("arr/c/0/1", 0, 8, Some("rev-0"))).unwrap_err();
    assert!(matches!(stale_err, ZarrError::SourceChanged { .. }));
    let stale_batch_err =
        run_async(vstore.get_ranges_for_key_validated("arr/c/0/1", &[(0, 8)], Some("rev-0")))
            .unwrap_err();
    assert!(matches!(stale_batch_err, ZarrError::SourceChanged { .. }));

    // 3. Inline shard local slicing & tail coordinates.
    assert_eq!(
        run_async(vstore.size("arr/c/0/2")).unwrap(),
        Some(inline_shard.len() as u64)
    );
    let inline_tail = run_async(vstore.get_shard_index_tail("arr/c/0/2", index_bytes, 1, 2, 16))
        .unwrap()
        .expect("inline shard tail");
    assert_eq!(inline_tail.total_size, inline_shard.len() as u64);
    assert_eq!(inline_tail.start, inline_shard.len() as u64 - index_bytes);
    assert_eq!(inline_tail.validator, None);

    // 4. KerchunkStore mid-object shard with decoy bytes in backing store.
    let kc_manifest = serde_json::json!({
        "version": 1,
        "refs": {
            "arr/c/0/0": [ext_uri.as_ref(), prefix_pad, real_shard.len()]
        }
    });
    let kc = crate::KerchunkStore::from_json_bytes(
        vstore.inner,
        "https://data.example/refs.json",
        &serde_json::to_vec(&kc_manifest).unwrap(),
    )
    .unwrap();
    assert_eq!(
        run_async(kc.size("arr/c/0/0")).unwrap(),
        Some(real_shard.len() as u64)
    );
    let kc_tail = run_async(kc.get_shard_index_tail("arr/c/0/0", index_bytes, 1, 2, 16))
        .unwrap()
        .expect("kerchunk shard tail");
    assert_eq!(kc_tail.total_size, real_shard.len() as u64);
    assert_eq!(kc_tail.start, real_shard.len() as u64 - index_bytes);
    assert_eq!(kc_tail.validator, None);
    let idx_cache = ShardIndexCache::new();
    let decoded_inner = run_async(read_sharded_inner_chunk(
        &kc,
        "arr",
        &meta,
        &scfg,
        &idx_cache,
        &[0, 0],
    ))
    .unwrap()
    .expect("kerchunk inner chunk");
    assert_eq!(
        decoded_inner,
        [101.0f32, 102.0f32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>()
    );
}

#[test]
fn fetch_chunk_payloads_does_not_double_resolve_store_key() {
    let mut mem = MemoryStore::new();
    mem.insert("B", b"backing-bytes-at-B".to_vec());

    let mut map = HashMap::new();
    map.insert("A".into(), ChunkLocation::StoreKey("B".into()));
    map.insert(
        "B".into(),
        ChunkLocation::Inline(b"inline-decoy-at-B".to_vec()),
    );

    let vstore = VirtualZarrStore::new(mem, MapResolver { map }, false);

    let got = run_async(fetch_chunk_payloads(
        &vstore,
        &["A".to_string(), "B".to_string()],
        false,
        4,
    ))
    .unwrap();
    assert_eq!(got[0].as_deref(), Some(b"backing-bytes-at-B".as_slice()));
    assert_eq!(got[1].as_deref(), Some(b"inline-decoy-at-B".as_slice()));

    // Direct get("A") must also read backing "B", not re-resolve "B" to inline decoy.
    assert_eq!(
        run_async(vstore.get("A")).unwrap().as_deref(),
        Some(b"backing-bytes-at-B".as_slice())
    );
    assert_eq!(
        run_async(vstore.get("B")).unwrap().as_deref(),
        Some(b"inline-decoy-at-B".as_slice())
    );
}

#[test]
fn store_byte_range_enforces_base_overflow_and_nonzero_base_stale_validator() {
    struct ValidatedInner {
        inner: MemoryStore,
        validator: String,
        range_with_validator_calls: AtomicUsize,
    }

    impl ZarrStore for ValidatedInner {
        fn get<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
            self.inner.get(key)
        }
        fn get_range<'a>(
            &'a self,
            key: &'a str,
            start: u64,
            end: u64,
        ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
            self.inner.get_range(key, start, end)
        }
        fn get_range_with_validator<'a>(
            &'a self,
            key: &'a str,
            start: u64,
            end: u64,
        ) -> BoxFuture<'a, Result<Option<RangeWithValidator>, ZarrError>> {
            self.range_with_validator_calls
                .fetch_add(1, Ordering::Relaxed);
            let val = self.validator.clone();
            Box::pin(async move {
                Ok(self
                    .inner
                    .get_range(key, start, end)
                    .await?
                    .map(|b| (b, Some(val))))
            })
        }
        fn get_range_validated<'a>(
            &'a self,
            key: &'a str,
            start: u64,
            end: u64,
            validator: Option<&'a str>,
        ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
            if let Some(v) = validator
                && v != self.validator
            {
                let k = key.to_string();
                return Box::pin(async move { Err(ZarrError::SourceChanged { key: k }) });
            }
            self.inner.get_range(key, start, end)
        }
        fn get_ranges_for_key_validated<'a>(
            &'a self,
            key: &'a str,
            ranges: &'a [(u64, u64)],
            validator: Option<&'a str>,
        ) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, ZarrError>> {
            if let Some(v) = validator
                && v != self.validator
            {
                let k = key.to_string();
                return Box::pin(async move { Err(ZarrError::SourceChanged { key: k }) });
            }
            self.inner.get_ranges_for_key(key, ranges)
        }
    }

    let mut mem = MemoryStore::new();
    // 10-byte prefix + 8-byte native slice "ABCDEFGH" + 6-byte suffix.
    mem.insert("chunks/cid0", b"0123456789ABCDEFGHzzzzzz".to_vec());
    let backing = ValidatedInner {
        inner: mem,
        validator: "rev-2".into(),
        range_with_validator_calls: AtomicUsize::new(0),
    };

    let target = ChunkTarget::StoreByteRange {
        key: "chunks/cid0".into(),
        offset: 10,
        length: 8,
    };

    // StoreByteRange falls through to cached get_range (no validator) so content-addressed
    // Icechunk chunks do not bypass ByteStoreZarrAdapter's chunk cache and coalescing.
    let (bytes, val) = run_async(fetch_target_range_with_validator(
        &backing,
        &backing,
        "arr/c/0/0",
        target.clone(),
        2,
        6,
    ))
    .unwrap()
    .unwrap();
    assert_eq!(bytes, b"CDEF");
    assert_eq!(val, None);
    assert_eq!(
        backing.range_with_validator_calls.load(Ordering::Relaxed),
        0
    );

    let ok = run_async(fetch_target_range_validated(
        &backing,
        &backing,
        "arr/c/0/0",
        target.clone(),
        2,
        6,
        Some("rev-2"),
    ))
    .unwrap();
    assert_eq!(ok.as_deref(), Some(b"CDEF".as_slice()));

    // Stale validator rejected on single non-empty range, single zero-byte range, AND batch ranges.
    let stale_single = run_async(fetch_target_range_validated(
        &backing,
        &backing,
        "arr/c/0/0",
        target.clone(),
        2,
        6,
        Some("rev-1"),
    ))
    .unwrap_err();
    assert!(matches!(stale_single, ZarrError::SourceChanged { .. }));

    let stale_zero = run_async(fetch_target_range_validated(
        &backing,
        &backing,
        "arr/c/0/0",
        target.clone(),
        3,
        3,
        Some("rev-1"),
    ))
    .unwrap_err();
    assert!(matches!(stale_zero, ZarrError::SourceChanged { .. }));

    let stale_batch = run_async(fetch_target_ranges_for_key_validated(
        &backing,
        &backing,
        "arr/c/0/0",
        target.clone(),
        &[(0, 4), (4, 4)],
        Some("rev-1"),
    ))
    .unwrap_err();
    assert!(matches!(stale_batch, ZarrError::SourceChanged { .. }));

    // Matching validator on batch ranges returns offset-translated slices.
    let ok_batch = run_async(fetch_target_ranges_for_key_validated(
        &backing,
        &backing,
        "arr/c/0/0",
        target,
        &[(0, 4), (4, 4)],
        Some("rev-2"),
    ))
    .unwrap();
    assert_eq!(
        ok_batch,
        vec![Some(b"ABCD".to_vec()), Some(b"EFGH".to_vec())]
    );

    // Overflowing base + length rejected upfront even for a small subrange or size().
    let overflow_target = ChunkTarget::StoreByteRange {
        key: "chunks/cid0".into(),
        offset: u64::MAX - 1,
        length: 4,
    };
    assert!(matches!(
        run_async(fetch_target_range(
            &backing,
            &backing,
            "arr/c/0/0",
            overflow_target.clone(),
            0,
            1,
        )),
        Err(ZarrError::Codec { ref codec, .. }) if codec == "byte_range"
    ));
    assert!(matches!(
        run_async(fetch_target_size(
            &backing,
            &backing,
            "arr/c/0/0",
            overflow_target,
        )),
        Err(ZarrError::Codec { ref codec, .. }) if codec == "byte_range"
    ));
}

#[test]
fn kerchunk_whole_object_shard_fetches_once_and_reuses_cached_object() {
    use std::sync::Mutex;

    use crate::sharding::read_sharded_inner_chunk;
    use crate::{ArrayMeta, ShardIndexCache, ShardingConfig, read_chunk_window};

    struct CachingWholeObjectStore {
        inner: MemoryStore,
        object_cache: Mutex<HashMap<String, Vec<u8>>>,
        object_fetches: Arc<AtomicUsize>,
        range_fetches: Arc<AtomicUsize>,
    }

    impl ZarrStore for CachingWholeObjectStore {
        fn get<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
            self.inner.get(key)
        }
        fn get_range<'a>(
            &'a self,
            key: &'a str,
            start: u64,
            end: u64,
        ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
            self.inner.get_range(key, start, end)
        }
        fn is_remote_store(&self) -> bool {
            true
        }
        fn get_external_ranges<'a>(
            &'a self,
            uri: &'a str,
            ranges: &'a [(u64, u64)],
        ) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, ZarrError>> {
            self.range_fetches.fetch_add(1, Ordering::Relaxed);
            self.inner.get_external_ranges(uri, ranges)
        }
        fn get_external_object<'a>(
            &'a self,
            uri: &'a str,
            max_bytes: usize,
        ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
            if let Some(cached) = self.object_cache.lock().unwrap().get(uri).cloned() {
                return Box::pin(async move { Ok(Some(cached)) });
            }
            self.object_fetches.fetch_add(1, Ordering::Relaxed);
            let uri_owned = uri.to_string();
            Box::pin(async move {
                let fetched = self
                    .inner
                    .get_external_object(&uri_owned, max_bytes)
                    .await?;
                if let Some(ref bytes) = fetched {
                    self.object_cache
                        .lock()
                        .unwrap()
                        .insert(uri_owned, bytes.clone());
                }
                Ok(fetched)
            })
        }
    }

    let build_shard = |a: [f32; 2], b: [f32; 2]| -> Vec<u8> {
        let mut s = Vec::new();
        for v in a {
            s.extend_from_slice(&v.to_le_bytes());
        }
        for v in b {
            s.extend_from_slice(&v.to_le_bytes());
        }
        s.extend_from_slice(&0u64.to_le_bytes());
        s.extend_from_slice(&8u64.to_le_bytes());
        s.extend_from_slice(&8u64.to_le_bytes());
        s.extend_from_slice(&8u64.to_le_bytes());
        s
    };

    let shard_bytes = build_shard([11.0, 12.0], [21.0, 22.0]);
    let shard_uri = "https://data.example/shards/c_0_0.bin";
    let mut mem = MemoryStore::new();
    mem.insert(shard_uri, shard_bytes);

    let object_fetches = Arc::new(AtomicUsize::new(0));
    let range_fetches = Arc::new(AtomicUsize::new(0));
    let backing = CachingWholeObjectStore {
        inner: mem,
        object_cache: Mutex::new(HashMap::new()),
        object_fetches: Arc::clone(&object_fetches),
        range_fetches: Arc::clone(&range_fetches),
    };

    let kc_manifest = serde_json::json!({
        "version": 1,
        "refs": {
            "arr/c/0/0": [shard_uri]
        }
    });
    let kc = crate::KerchunkStore::from_json_bytes(
        backing,
        "https://data.example/refs.json",
        &serde_json::to_vec(&kc_manifest).unwrap(),
    )
    .unwrap();

    let meta_bytes = serde_json::to_vec(&serde_json::json!({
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
    }))
    .unwrap();
    let meta = ArrayMeta::from_v3(&meta_bytes).unwrap();
    let scfg = ShardingConfig::from_meta(&meta).unwrap().unwrap();

    let idx_cache = ShardIndexCache::new();
    let c0 = run_async(read_sharded_inner_chunk(
        &kc,
        "arr",
        &meta,
        &scfg,
        &idx_cache,
        &[0, 0],
    ))
    .unwrap()
    .expect("first inner chunk");
    assert_eq!(
        c0,
        [11.0f32, 12.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>()
    );
    // First inner chunk downloads the whole object once and slices index + payload from cache.
    assert_eq!(object_fetches.load(Ordering::Relaxed), 1);
    assert_eq!(range_fetches.load(Ordering::Relaxed), 0);

    // Subsequent inner chunk (single-range path) makes 0 additional requests.
    let c1 = run_async(read_sharded_inner_chunk(
        &kc,
        "arr",
        &meta,
        &scfg,
        &idx_cache,
        &[0, 1],
    ))
    .unwrap()
    .expect("second inner chunk");
    assert_eq!(
        c1,
        [21.0f32, 22.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>()
    );
    assert_eq!(object_fetches.load(Ordering::Relaxed), 1);
    assert_eq!(range_fetches.load(Ordering::Relaxed), 0);

    // Batched read_chunk_window (get_ranges_for_key path) also makes 0 additional requests.
    let blocks = run_async(read_chunk_window(&kc, "arr", &meta, 0, 0, 4, 1)).unwrap();
    assert_eq!(blocks.blocks[0].as_ref().unwrap().data.get_f32(0), 11.0);
    assert_eq!(blocks.blocks[1].as_ref().unwrap().data.get_f32(1), 22.0);
    assert_eq!(object_fetches.load(Ordering::Relaxed), 1);
    assert_eq!(range_fetches.load(Ordering::Relaxed), 0);
}

#[test]
fn sixty_four_chunk_window_decodes_in_four_coalesced_batches() {
    let uri: Arc<str> = Arc::from("https://data.example/chunks");
    let mut mem = MemoryStore::new();
    mem.insert(uri.as_ref(), (0u8..64).collect::<Vec<_>>());
    let map = (0..64)
        .map(|i| {
            (
                format!("v/{}.{}", i / 8, i % 8),
                ChunkLocation::ByteRange {
                    uri: uri.clone(),
                    offset: i,
                    length: 1,
                },
            )
        })
        .collect();
    let inner = CountingRangeStore {
        inner: mem,
        external_calls: AtomicUsize::new(0),
        remote: true,
    };
    let store = VirtualZarrStore::new(inner, MapResolver { map }, true);
    let meta = ArrayMeta::from_v2(br#"{"zarr_format":2,"shape":[8,8],"chunks":[1,1],"dtype":"|u1","compressor":null,"filters":null,"fill_value":null,"order":"C"}"#, None).unwrap();
    let blocks = run_async(
        crate::ChunkWindowRequest::new("v", &meta, 0, 0, 8, 8)
            .with_concurrency(64)
            .read_chunk_window(&store),
    )
    .unwrap();
    for i in 0..64 {
        assert_eq!(blocks.sample_f64_checked(i % 8, i / 8), f64::from(i));
    }
    assert_eq!(store.inner.external_calls.load(Ordering::Relaxed), 4);
}
