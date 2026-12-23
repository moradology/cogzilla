use super::*;
use cogzilla_catalog::parquet_fixture::raw_writer::{
    Column, ColumnData, Values, WriterOptions, write_parquet,
};
use cogzilla_zarr::codecs::hdf5_fletcher32;
use cogzilla_zarr::hierarchy::MemoryStore;
use cogzilla_zarr::reader::read_chunk_window;
use parqour::CompressionCodec;
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};

fn run_async<F: std::future::Future>(fut: F) -> F::Output {
    tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap()
        .block_on(fut)
}

fn build_one_ref_parquet(uri: &str, len: i64) -> Vec<u8> {
    let unset = ("", 0, 0, None);
    build_two_rg_parquet(&[(uri, 0, len, None), unset, unset, unset])
}

/// `.zmetadata` of a parquet reference store holding one 2x2 float32 array `v` in one chunk.
fn single_var_zmetadata() -> Vec<u8> {
    let zmeta = serde_json::json!({
        "zarr_consolidated_format": 1,
        "record_size": 10,
        "metadata": {
            ".zgroup": { "zarr_format": 2 },
            "v/.zarray": {
                "zarr_format": 2,
                "shape": [2, 2],
                "chunks": [2, 2],
                "dtype": "<f4",
                "compressor": null,
                "fill_value": "NaN",
                "order": "C",
                "filters": null
            }
        }
    });
    serde_json::to_vec(&zmeta).unwrap()
}

fn build_two_rg_parquet(rows: &[(&str, i64, i64, Option<&[u8]>)]) -> Vec<u8> {
    // 2 rows per row group, 2 row groups -> 4 rows total (demonstrates RowGroup skipping!)
    assert_eq!(rows.len(), 4);
    let cols = vec![
        Column::new(
            "path",
            ColumnData::Utf8(Values::Optional(
                rows.iter()
                    .map(|r| (!r.0.is_empty()).then(|| r.0.to_string()))
                    .collect(),
            )),
        ),
        Column::new(
            "offset",
            ColumnData::Int64(Values::Required(rows.iter().map(|r| r.1).collect())),
        ),
        Column::new(
            "size",
            ColumnData::Int64(Values::Required(rows.iter().map(|r| r.2).collect())),
        ),
        Column::new(
            "raw",
            ColumnData::Binary(Values::Optional(
                rows.iter().map(|r| r.3.map(|b| b.to_vec())).collect(),
            )),
        ),
    ];
    let opts = WriterOptions::default()
        .with_compression(CompressionCodec::Zstd)
        .with_row_group_size(2);
    write_parquet(&cols, &opts).unwrap()
}

struct CountingStore {
    inner: MemoryStore,
    remote: bool,
    range_calls: AtomicUsize,
    suffix_calls: AtomicUsize,
}

impl ZarrStore for CountingStore {
    fn get<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        self.inner.get(key)
    }
    fn get_range<'a>(
        &'a self,
        key: &'a str,
        start: u64,
        end: u64,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        self.range_calls.fetch_add(1, Ordering::Relaxed);
        self.inner.get_range(key, start, end)
    }
    fn size<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<u64>, ZarrError>> {
        self.inner.size(key)
    }
    fn get_suffix_with_size<'a>(
        &'a self,
        key: &'a str,
        suffix_bytes: u64,
    ) -> BoxFuture<'a, Result<Option<(Vec<u8>, u64)>, ZarrError>> {
        self.suffix_calls.fetch_add(1, Ordering::Relaxed);
        self.inner.get_suffix_with_size(key, suffix_bytes)
    }
    fn get_ranges_for_key<'a>(
        &'a self,
        key: &'a str,
        ranges: &'a [(u64, u64)],
    ) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, ZarrError>> {
        self.range_calls.fetch_add(1, Ordering::Relaxed);
        self.inner.get_ranges_for_key(key, ranges)
    }
    fn get_ranges_for_key_validated<'a>(
        &'a self,
        key: &'a str,
        ranges: &'a [(u64, u64)],
        _validator: Option<&'a str>,
    ) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, ZarrError>> {
        self.get_ranges_for_key(key, ranges)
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
            self.inner.get_external_ranges(uri, ranges).await
        })
    }
    fn get_external_object<'a>(
        &'a self,
        uri: &'a str,
        max_bytes: usize,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        Box::pin(async move {
            self.check_external_uri(uri)?;
            self.inner.get_external_object(uri, max_bytes).await
        })
    }
}

#[test]
fn parquet_ref_store_reads_single_row_group_lazily_and_decodes_virtual_chunks() {
    let mk_chunk = |vals: [f32; 4]| {
        let mut raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        raw.extend_from_slice(&hdf5_fletcher32(&raw).to_le_bytes());
        cogzilla_codec::compress_zlib(&raw).unwrap()
    };
    let c0 = mk_chunk([1.0, 2.0, 3.0, 4.0]);
    let c2_inline = mk_chunk([5.0, 6.0, 7.0, 8.0]);
    let c3_whole = mk_chunk([9.0, 10.0, 11.0, 12.0]);

    let parq_bytes = build_two_rg_parquet(&[
        ("https://cdn.example/granule.nc", 0, c0.len() as i64, None),
        ("", 0, 0, None),             // sparse missing chunk c1
        ("", 0, 0, Some(&c2_inline)), // inline chunk c2 (row group 1!)
        ("./extra.bin", 0, 0, None),  // WholeObject relative URI c3 (row group 1!)
    ]);

    let zmeta = serde_json::json!({
        "zarr_consolidated_format": 1,
        "record_size": 4,
        "metadata": {
            ".zgroup": { "zarr_format": 2 },
            "sst/.zarray": {
                "zarr_format": 2,
                "shape": [4, 4],
                "chunks": [2, 2],
                "dtype": "<f4",
                "fill_value": "NaN",
                "order": "C",
                "dimension_separator": ".",
                "filters": [{"id": "fletcher32"}],
                "compressor": {"id": "zlib", "level": 6}
            }
        }
    });
    let zmeta_bytes = serde_json::to_vec(&zmeta).unwrap();

    let mut mem = MemoryStore::new();
    mem.insert(".zmetadata", zmeta_bytes.clone());
    mem.insert("sst/refs.0.parq", parq_bytes);
    mem.insert("https://cdn.example/granule.nc", c0);
    mem.insert("https://cdn.example/dir/extra.bin", c3_whole);

    let counting = CountingStore {
        inner: mem,
        remote: true,
        range_calls: AtomicUsize::new(0),
        suffix_calls: AtomicUsize::new(0),
    };
    let pstore = ParquetRefStore::from_zmetadata_bytes(
        counting,
        "https://cdn.example/dir/store.parq",
        &zmeta_bytes,
    )
    .unwrap();

    // Reading ONLY bottom half (sst/1.0 and sst/1.1 -> flat indices 2 & 3 -> RowGroup 1 ONLY!)
    let meta = pstore.hierarchy().array("sst").unwrap();
    let wb = run_async(read_chunk_window(&pstore, "sst", meta, 0, 2, 4, 4)).unwrap();
    assert_eq!(wb.blocks.len(), 2);
    assert_eq!(wb.blocks[0].as_ref().unwrap().data.get_f32(0), 5.0);
    assert_eq!(wb.blocks[1].as_ref().unwrap().data.get_f32(3), 12.0);
    // 1 suffix footer read + 1 get_ranges_for_key call for RowGroup 1 ONLY (RowGroup 0 untouched,
    // and sst/1.1 hit cached RowGroup 1 with 0 extra reads)!
    assert_eq!(pstore.inner.suffix_calls.load(Ordering::Relaxed), 1);
    assert_eq!(pstore.inner.range_calls.load(Ordering::Relaxed), 1);
}

#[test]
fn parquet_ref_store_blocks_remote_local_ssrf() {
    let parq_bytes = build_one_ref_parquet("file:///etc/passwd", 16);
    let zmeta = serde_json::json!({
        "zarr_consolidated_format": 1,
        "record_size": 4,
        "metadata": {
            "a/.zarray": {
                "zarr_format": 2, "shape": [4, 4], "chunks": [2, 2],
                "dtype": "<f4", "fill_value": "NaN", "order": "C"
            }
        }
    });
    let zmeta_bytes = serde_json::to_vec(&zmeta).unwrap();
    let mut mem = MemoryStore::new();
    mem.insert("a/refs.0.parq", parq_bytes);
    let pstore = ParquetRefStore::from_zmetadata_bytes(
        CountingStore {
            inner: mem,
            remote: true,
            range_calls: AtomicUsize::new(0),
            suffix_calls: AtomicUsize::new(0),
        },
        "https://example.com/store.parq",
        &zmeta_bytes,
    )
    .unwrap();
    let meta = pstore.hierarchy().array("a").unwrap();
    let err = run_async(read_chunk_window(&pstore, "a", meta, 0, 0, 2, 2))
        .err()
        .unwrap();
    assert!(matches!(err, ZarrError::Forbidden(_)), "{err}");
}

struct MutableCountingStore {
    objects: Mutex<HashMap<String, Vec<u8>>>,
    validators: Mutex<HashMap<String, String>>,
    suffix_calls: AtomicUsize,
    range_calls: AtomicUsize,
}

impl MutableCountingStore {
    fn new() -> Self {
        Self {
            objects: Mutex::new(HashMap::new()),
            validators: Mutex::new(HashMap::new()),
            suffix_calls: AtomicUsize::new(0),
            range_calls: AtomicUsize::new(0),
        }
    }

    fn put(&self, key: &str, bytes: Vec<u8>, validator: Option<&str>) {
        self.objects.lock().unwrap().insert(key.to_string(), bytes);
        let mut vals = self.validators.lock().unwrap();
        match validator {
            Some(v) => {
                vals.insert(key.to_string(), v.to_string());
            }
            None => {
                vals.remove(key);
            }
        }
    }
}

#[derive(Clone)]
struct SharedMutableStore(Arc<MutableCountingStore>);

impl ParquetKeyValidator for MutableCountingStore {
    fn probe_key<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Option<String>> {
        let trimmed = key.trim_start_matches('/').to_string();
        Box::pin(async move { self.validators.lock().unwrap().get(&trimmed).cloned() })
    }
}

impl ZarrStore for SharedMutableStore {
    fn get<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        let k = key.trim_start_matches('/').to_string();
        Box::pin(async move { Ok(self.0.objects.lock().unwrap().get(&k).cloned()) })
    }

    fn get_range<'a>(
        &'a self,
        key: &'a str,
        start: u64,
        end: u64,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        let k = key.trim_start_matches('/').to_string();
        Box::pin(async move {
            self.0.range_calls.fetch_add(1, Ordering::Relaxed);
            let guard = self.0.objects.lock().unwrap();
            let Some(data) = guard.get(&k) else {
                return Ok(None);
            };
            Ok(Some(data[start as usize..end as usize].to_vec()))
        })
    }

    fn get_suffix_with_size<'a>(
        &'a self,
        key: &'a str,
        suffix_bytes: u64,
    ) -> BoxFuture<'a, Result<Option<(Vec<u8>, u64)>, ZarrError>> {
        let k = key.trim_start_matches('/').to_string();
        Box::pin(async move {
            self.0.suffix_calls.fetch_add(1, Ordering::Relaxed);
            let guard = self.0.objects.lock().unwrap();
            let Some(data) = guard.get(&k) else {
                return Ok(None);
            };
            let total = data.len() as u64;
            let start = total.saturating_sub(suffix_bytes) as usize;
            Ok(Some((data[start..].to_vec(), total)))
        })
    }

    fn get_suffix_with_size_and_validator<'a>(
        &'a self,
        key: &'a str,
        suffix_bytes: u64,
    ) -> BoxFuture<'a, Result<Option<cogzilla_zarr::store::SuffixWithSizeAndValidator>, ZarrError>>
    {
        let k = key.trim_start_matches('/').to_string();
        Box::pin(async move {
            self.0.suffix_calls.fetch_add(1, Ordering::Relaxed);
            let guard = self.0.objects.lock().unwrap();
            let Some(data) = guard.get(&k) else {
                return Ok(None);
            };
            let val = self.0.validators.lock().unwrap().get(&k).cloned();
            let total = data.len() as u64;
            let start = total.saturating_sub(suffix_bytes) as usize;
            Ok(Some((data[start..].to_vec(), total, val)))
        })
    }

    fn get_ranges_for_key<'a>(
        &'a self,
        key: &'a str,
        ranges: &'a [(u64, u64)],
    ) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, ZarrError>> {
        let k = key.trim_start_matches('/').to_string();
        let ranges_owned = ranges.to_vec();
        Box::pin(async move {
            self.0.range_calls.fetch_add(1, Ordering::Relaxed);
            let guard = self.0.objects.lock().unwrap();
            let Some(data) = guard.get(&k) else {
                return Ok(vec![None; ranges_owned.len()]);
            };
            Ok(ranges_owned
                .into_iter()
                .map(|(off, len)| Some(data[off as usize..(off + len) as usize].to_vec()))
                .collect())
        })
    }

    fn get_ranges_for_key_validated<'a>(
        &'a self,
        key: &'a str,
        ranges: &'a [(u64, u64)],
        _validator: Option<&'a str>,
    ) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, ZarrError>> {
        self.get_ranges_for_key(key, ranges)
    }

    fn is_remote_store(&self) -> bool {
        true
    }

    fn get_external_ranges<'a>(
        &'a self,
        uri: &'a str,
        ranges: &'a [(u64, u64)],
    ) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, ZarrError>> {
        let u = uri.to_string();
        let ranges_owned = ranges.to_vec();
        Box::pin(async move {
            let guard = self.0.objects.lock().unwrap();
            let Some(data) = guard.get(&u) else {
                return Ok(vec![None; ranges_owned.len()]);
            };
            Ok(ranges_owned
                .into_iter()
                .map(|(off, len)| Some(data[off as usize..(off + len) as usize].to_vec()))
                .collect())
        })
    }
}

#[test]
fn parquet_ref_store_revalidates_changed_refs_and_drops_footer_and_row_groups() {
    let mk_chunk =
        |val: f32| -> Vec<u8> { [val; 4].iter().flat_map(|v| v.to_le_bytes()).collect() };
    let chunk_10 = mk_chunk(10.0);
    let chunk_200 = mk_chunk(200.0);

    let parq_v1 = build_two_rg_parquet(&[
        (
            "https://cdn.example/data_10.bin",
            0,
            chunk_10.len() as i64,
            None,
        ),
        ("", 0, 0, None),
        ("", 0, 0, None),
        ("", 0, 0, None),
    ]);
    let parq_v2 = build_two_rg_parquet(&[
        (
            "https://cdn.example/data_200.bin",
            0,
            chunk_200.len() as i64,
            None,
        ),
        ("", 0, 0, None),
        ("", 0, 0, None),
        ("", 0, 0, None),
    ]);

    let zmeta = serde_json::json!({
        "zarr_consolidated_format": 1,
        "record_size": 4,
        "metadata": {
            ".zgroup": { "zarr_format": 2 },
            "v/.zarray": {
                "zarr_format": 2,
                "shape": [4, 4],
                "chunks": [2, 2],
                "dtype": "<f4",
                "fill_value": "NaN",
                "order": "C",
                "dimension_separator": ".",
                "filters": null,
                "compressor": null
            }
        }
    });
    let zmeta_bytes = serde_json::to_vec(&zmeta).unwrap();

    let backing = Arc::new(MutableCountingStore::new());
    backing.put(".zmetadata", zmeta_bytes.clone(), Some("meta-v1"));
    backing.put("v/refs.0.parq", parq_v1, Some("refs-v1"));
    backing.put("https://cdn.example/data_10.bin", chunk_10, Some("d10"));
    backing.put("https://cdn.example/data_200.bin", chunk_200, Some("d200"));

    let kv: Arc<dyn ParquetKeyValidator> = Arc::clone(&backing) as Arc<dyn ParquetKeyValidator>;
    let pstore = ParquetRefStore::from_zmetadata_bytes(
        SharedMutableStore(Arc::clone(&backing)),
        "https://cdn.example/store.parq",
        &zmeta_bytes,
    )
    .unwrap()
    .with_key_validator(kv);

    let gen0 = pstore.refs_generation();
    let meta = pstore.hierarchy().array("v").unwrap();
    let wb1 = run_async(read_chunk_window(&pstore, "v", meta, 0, 0, 2, 2)).unwrap();
    assert_eq!(wb1.blocks[0].as_ref().unwrap().data.get_f32(0), 10.0);
    assert_eq!(backing.suffix_calls.load(Ordering::Relaxed), 1);
    assert_eq!(backing.range_calls.load(Ordering::Relaxed), 1);
    assert_eq!(pstore.refs_generation(), gen0);

    // Unchanged validator keeps cached footer and row groups with zero extra reads.
    assert!(!run_async(pstore.revalidate_refs()));
    assert_eq!(pstore.refs_generation(), gen0);
    let wb1_cached = run_async(read_chunk_window(&pstore, "v", meta, 0, 0, 2, 2)).unwrap();
    assert_eq!(wb1_cached.blocks[0].as_ref().unwrap().data.get_f32(0), 10.0);
    assert_eq!(backing.suffix_calls.load(Ordering::Relaxed), 1);
    assert_eq!(backing.range_calls.load(Ordering::Relaxed), 1);

    // Replace v/refs.0.parq in place without touching .zmetadata.
    backing.put("v/refs.0.parq", parq_v2.clone(), Some("refs-v2"));
    assert!(run_async(pstore.revalidate_refs()));
    let gen1 = pstore.refs_generation();
    assert!(gen1 > gen0);

    let wb2 = run_async(read_chunk_window(&pstore, "v", meta, 0, 0, 2, 2)).unwrap();
    assert_eq!(wb2.blocks[0].as_ref().unwrap().data.get_f32(0), 200.0);
    assert_eq!(backing.suffix_calls.load(Ordering::Relaxed), 2);
    assert_eq!(backing.range_calls.load(Ordering::Relaxed), 2);

    // Missing validator on a loaded partition conservatively invalidates it on revalidate.
    backing.put("v/refs.0.parq", parq_v2, None);
    assert!(run_async(pstore.revalidate_refs()));
    assert!(pstore.refs_generation() > gen1);
}

#[tokio::test]
async fn parquet_ref_store_generation_advance_between_lookup_and_insert_does_not_poison_next_gen() {
    use std::collections::HashMap;
    use std::sync::Mutex;

    struct DecodedCachingStore {
        inner: Arc<MutableCountingStore>,
        decoded: Mutex<HashMap<String, Arc<cogzilla_zarr::ValidatedChunkEntry>>>,
        pause_range: Mutex<Option<(Arc<tokio::sync::Notify>, Arc<tokio::sync::Notify>)>>,
    }

    impl ZarrStore for DecodedCachingStore {
        fn has_decoded_chunk_cache(&self) -> bool {
            true
        }

        fn get_decoded_chunk_at(
            &self,
            key: &str,
            _token: cogzilla_zarr::DecodedChunkToken,
        ) -> Option<Arc<cogzilla_zarr::ValidatedChunkEntry>> {
            self.decoded.lock().unwrap().get(key).cloned()
        }

        fn put_decoded_chunk_at(
            &self,
            key: &str,
            _token: cogzilla_zarr::DecodedChunkToken,
            entry: Arc<cogzilla_zarr::ValidatedChunkEntry>,
        ) {
            self.decoded.lock().unwrap().insert(key.to_string(), entry);
        }

        fn get<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
            let inner = Arc::clone(&self.inner);
            let key = key.to_string();
            Box::pin(async move { SharedMutableStore(inner).get(&key).await })
        }

        fn get_suffix_with_size<'a>(
            &'a self,
            key: &'a str,
            suffix_bytes: u64,
        ) -> BoxFuture<'a, Result<Option<(Vec<u8>, u64)>, ZarrError>> {
            let inner = Arc::clone(&self.inner);
            let key = key.to_string();
            Box::pin(async move {
                SharedMutableStore(inner)
                    .get_suffix_with_size(&key, suffix_bytes)
                    .await
            })
        }

        fn get_ranges_for_key<'a>(
            &'a self,
            key: &'a str,
            ranges: &'a [(u64, u64)],
        ) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, ZarrError>> {
            let inner = Arc::clone(&self.inner);
            let key = key.to_string();
            let ranges = ranges.to_vec();
            let gate = self.pause_range.lock().unwrap().take();
            Box::pin(async move {
                let out = SharedMutableStore(inner)
                    .get_ranges_for_key(&key, &ranges)
                    .await?;
                if let Some((entered, release)) = gate {
                    entered.notify_one();
                    release.notified().await;
                }
                Ok(out)
            })
        }

        fn get_ranges_for_key_validated<'a>(
            &'a self,
            key: &'a str,
            ranges: &'a [(u64, u64)],
            _validator: Option<&'a str>,
        ) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, ZarrError>> {
            self.get_ranges_for_key(key, ranges)
        }
    }

    let chunk_v1: Vec<u8> = [1.0f32; 4].iter().flat_map(|v| v.to_le_bytes()).collect();
    let chunk_v2: Vec<u8> = [99.0f32; 4].iter().flat_map(|v| v.to_le_bytes()).collect();

    let parq_v1 = build_one_ref_parquet("https://cdn.example/c1.bin", chunk_v1.len() as i64);
    let parq_v2 = build_one_ref_parquet("https://cdn.example/c2.bin", chunk_v2.len() as i64);
    let zmeta_bytes = single_var_zmetadata();

    let backing = Arc::new(MutableCountingStore::new());
    backing.put(".zmetadata", zmeta_bytes.clone(), Some("meta-v1"));
    backing.put("v/refs.0.parq", parq_v1, Some("refs-v1"));
    backing.put("https://cdn.example/c1.bin", chunk_v1.clone(), Some("c1"));
    backing.put("https://cdn.example/c2.bin", chunk_v2.clone(), Some("c2"));

    let entered = Arc::new(tokio::sync::Notify::new());
    let release = Arc::new(tokio::sync::Notify::new());

    let wrapper = DecodedCachingStore {
        inner: Arc::clone(&backing),
        decoded: Mutex::new(HashMap::new()),
        pause_range: Mutex::new(Some((Arc::clone(&entered), Arc::clone(&release)))),
    };
    let kv: Arc<dyn ParquetKeyValidator> = Arc::clone(&backing) as Arc<dyn ParquetKeyValidator>;
    let pstore = Arc::new(
        ParquetRefStore::from_zmetadata_bytes(
            wrapper,
            "https://cdn.example/store.parq",
            &zmeta_bytes,
        )
        .unwrap()
        .with_key_validator(kv),
    );

    // 1. Capture gen-0 token before lookup; start gen-0 resolution which pauses inside row-group load.
    let tok0 = pstore.decoded_chunk_token();
    let gen0 = pstore.refs_generation();
    assert_eq!(
        tok0.refs_generation,
        Some(cogzilla_zarr::RefsGeneration(gen0))
    );
    assert!(pstore.get_decoded_chunk_at("v/0.0", tok0).is_none());

    let p_task = Arc::clone(&pstore);
    let resolve_v1 = tokio::spawn(async move { p_task.resolve_chunk("v/0.0").await.unwrap() });
    entered.notified().await;

    // 2. While gen-0 row-group load is paused, replace partition and advance generation.
    backing.put("v/refs.0.parq", parq_v2, Some("refs-v2"));
    assert!(pstore.revalidate_refs().await);
    let gen1 = pstore.refs_generation();
    assert!(gen1 > gen0);
    let tok1 = pstore.decoded_chunk_token();
    assert_eq!(
        tok1.refs_generation,
        Some(cogzilla_zarr::RefsGeneration(gen1))
    );

    // 3. Release paused gen-0 row-group load and attempt stale gen-0 decoded-chunk insert.
    release.notify_one();
    let loc_v1 = resolve_v1.await.unwrap().expect("gen-0 location");
    assert!(
        matches!(loc_v1, ChunkLocation::ByteRange { ref uri, .. } if uri.as_ref() == "https://cdn.example/c1.bin")
    );
    pstore.put_decoded_chunk_at(
        "v/0.0",
        tok0,
        Arc::new(cogzilla_zarr::ValidatedChunkEntry::unvalidated(chunk_v1)),
    );

    // 4. Generation-1 decoded cache MUST NOT be poisoned by gen-0 data, and row-group cache
    //    MUST NOT have cached the stale gen-0 row group!
    assert!(
        pstore.get_decoded_chunk_at("v/0.0", tok1).is_none(),
        "gen-0 insert must not poison gen-1 decoded chunk cache"
    );
    assert!(pstore.get_decoded_chunk("v/0.0").is_none());

    let loc_v2 = pstore
        .resolve_chunk("v/0.0")
        .await
        .unwrap()
        .expect("gen-1 location");
    assert!(
        matches!(loc_v2, ChunkLocation::ByteRange { ref uri, .. } if uri.as_ref() == "https://cdn.example/c2.bin"),
        "gen-1 resolve must see c2.bin, not stale gen-0 row group: {loc_v2:?}"
    );
}

#[tokio::test]
async fn parquet_ref_store_detects_replacement_between_footer_and_row_group_io_1703() {
    use std::sync::atomic::AtomicBool;

    struct SwapAfterFooterStore {
        state: Mutex<(String, Vec<u8>)>,
        next_state: Mutex<Option<(String, Vec<u8>)>>,
        swapped: AtomicBool,
    }

    impl ZarrStore for SwapAfterFooterStore {
        fn get<'a>(&'a self, _key: &'a str) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
            Box::pin(async { Ok(None) })
        }

        fn get_suffix_with_size_and_validator<'a>(
            &'a self,
            _key: &'a str,
            suffix_bytes: u64,
        ) -> BoxFuture<
            'a,
            Result<Option<cogzilla_zarr::store::SuffixWithSizeAndValidator>, ZarrError>,
        > {
            Box::pin(async move {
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
                // Replace Parquet file between footer read and row-group I/O without any
                // manual generation bump or `revalidate_refs()` call.
                if let Some(next) = self.next_state.lock().unwrap().take() {
                    *self.state.lock().unwrap() = next;
                    self.swapped.store(true, Ordering::SeqCst);
                }
                let (rev, bytes) = self.state.lock().unwrap().clone();
                if let Some(ref exp) = expected
                    && *exp != rev
                {
                    return Err(ZarrError::SourceChanged { key });
                }
                Ok(Some(bytes[start as usize..end as usize].to_vec()))
            })
        }
    }

    let parq_v1 = build_one_ref_parquet("https://cdn.example/c1.bin", 16);
    let parq_v2 = build_one_ref_parquet("https://cdn.example/c2.bin", 16);
    let zmeta_bytes = single_var_zmetadata();

    let store = SwapAfterFooterStore {
        state: Mutex::new(("parq-v1".to_string(), parq_v1)),
        next_state: Mutex::new(Some(("parq-v2".to_string(), parq_v2))),
        swapped: AtomicBool::new(false),
    };
    let pstore = ParquetRefStore::from_zmetadata_bytes(
        store,
        "https://cdn.example/store.parq",
        &zmeta_bytes,
    )
    .unwrap();

    // First resolve reads v1 footer, then v1->v2 swap happens right before row-group I/O:
    // must detect revision change cleanly via `ZarrError::SourceChanged`!
    let gen0 = pstore.refs_generation();
    let err = pstore
        .resolve_chunk("v/0.0")
        .await
        .expect_err("replacement between footer and row-group I/O must return SourceChanged");
    assert!(
        matches!(err, ZarrError::SourceChanged { .. }),
        "got {err:?}"
    );
    assert!(pstore.refs_generation() > gen0);

    // Next resolve re-reads v2 footer + v2 row-group cleanly.
    let loc_v2 = pstore
        .resolve_chunk("v/0.0")
        .await
        .unwrap()
        .expect("v2 loc");
    assert!(
        matches!(loc_v2, ChunkLocation::ByteRange { ref uri, .. } if uri.as_ref() == "https://cdn.example/c2.bin"),
        "expected v2 target after SourceChanged eviction, got {loc_v2:?}"
    );
}

#[tokio::test]
async fn parquet_ref_store_handles_head_only_validator_when_range_206_omits_etag() {
    // Simulates an HTTP origin/proxy that emits `ETag` on `HEAD` (`probe_key`) but omits
    // `ETag` on `206 Partial Content` responses. If `ParquetRefStore` copied the `HEAD`-only
    // validator into `CachedFooter.validator`, follow-up validated range reads would fail
    // closed with `ZarrError::SourceChanged`. Revalidation discards the unversioned footer.
    struct HeadOnlyEtagStore {
        state: Mutex<(String, Vec<u8>)>,
    }

    impl ParquetKeyValidator for HeadOnlyEtagStore {
        fn probe_key<'a>(&'a self, _key: &'a str) -> BoxFuture<'a, Option<String>> {
            Box::pin(async move { Some(self.state.lock().unwrap().0.clone()) })
        }
    }

    #[derive(Clone)]
    struct SharedHeadOnly(Arc<HeadOnlyEtagStore>);

    impl ZarrStore for SharedHeadOnly {
        fn get<'a>(&'a self, _key: &'a str) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
            Box::pin(async { Ok(None) })
        }

        fn get_suffix_with_size_and_validator<'a>(
            &'a self,
            _key: &'a str,
            suffix_bytes: u64,
        ) -> BoxFuture<
            'a,
            Result<Option<cogzilla_zarr::store::SuffixWithSizeAndValidator>, ZarrError>,
        > {
            Box::pin(async move {
                let bytes = self.0.state.lock().unwrap().1.clone();
                let total = bytes.len() as u64;
                let start = total.saturating_sub(suffix_bytes) as usize;
                // 206 Partial Content omits ETag -> validator is None.
                Ok(Some((bytes[start..].to_vec(), total, None)))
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
            let fail_closed = validator.is_some();
            Box::pin(async move {
                if fail_closed {
                    return Err(ZarrError::SourceChanged { key });
                }
                let bytes = self.0.state.lock().unwrap().1.clone();
                Ok(Some(bytes[start as usize..end as usize].to_vec()))
            })
        }

        fn get_ranges_for_key_validated<'a>(
            &'a self,
            key: &'a str,
            ranges: &'a [(u64, u64)],
            validator: Option<&'a str>,
        ) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, ZarrError>> {
            let key = key.to_string();
            let ranges = ranges.to_vec();
            let fail_closed = validator.is_some();
            Box::pin(async move {
                if fail_closed {
                    return Err(ZarrError::SourceChanged { key });
                }
                let bytes = self.0.state.lock().unwrap().1.clone();
                Ok(ranges
                    .into_iter()
                    .map(|(off, len)| Some(bytes[off as usize..(off + len) as usize].to_vec()))
                    .collect())
            })
        }
    }

    let parq_v1 = build_one_ref_parquet("https://cdn.example/h1.bin", 16);
    let parq_v2 = build_one_ref_parquet("https://cdn.example/h2.bin", 16);
    let zmeta_bytes = single_var_zmetadata();

    let backing = Arc::new(HeadOnlyEtagStore {
        state: Mutex::new(("e:\"v1\"".to_string(), parq_v1)),
    });
    let kv: Arc<dyn ParquetKeyValidator> = Arc::clone(&backing) as Arc<dyn ParquetKeyValidator>;
    let pstore = ParquetRefStore::from_zmetadata_bytes(
        SharedHeadOnly(Arc::clone(&backing)),
        "https://cdn.example/store.parq",
        &zmeta_bytes,
    )
    .unwrap()
    .with_key_validator(kv);

    // Initial resolve succeeds without sending a HEAD-only validator on 206 range reads.
    let loc_v1 = pstore
        .resolve_chunk("v/0.0")
        .await
        .unwrap()
        .expect("v1 loc");
    assert!(
        matches!(loc_v1, ChunkLocation::ByteRange { ref uri, .. } if uri.as_ref() == "https://cdn.example/h1.bin"),
        "expected v1 target, got {loc_v1:?}"
    );

    // Because the 206 suffix response omitted a validator, the cached footer is unversioned
    // (never stitched to a separate HEAD ETag), so revalidate_refs conservatively evicts it.
    let gen0 = pstore.refs_generation();
    assert!(pstore.revalidate_refs().await);
    assert!(pstore.refs_generation() > gen0);

    // Replace partition + HEAD validator -> next resolve fetches v2 cleanly.
    *backing.state.lock().unwrap() = ("e:\"v2\"".to_string(), parq_v2);
    let loc_v2 = pstore
        .resolve_chunk("v/0.0")
        .await
        .unwrap()
        .expect("v2 loc");
    assert!(
        matches!(loc_v2, ChunkLocation::ByteRange { ref uri, .. } if uri.as_ref() == "https://cdn.example/h2.bin"),
        "expected v2 target after revalidation, got {loc_v2:?}"
    );
}

#[tokio::test]
async fn parquet_ref_store_preserves_reference_holes_without_exposing_physical_decoys() {
    // Array `v` has shape [4, 8] and chunks [2, 2] -> 2x4 = 8 chunks (flat indices 0..8),
    // record_size = 4 -> refs.0.parq covers chunks 0..4, refs.1.parq covers chunks 4..8.
    // Partition 0 exists: row 0 is inline, row 1 is a NULL reference hole.
    // Partition 1 is absent: chunks 4..8 (`v/1.0`, ...) must still fall back to StoreKey.
    let parq_0 = build_two_rg_parquet(&[
        ("", 0, 0, Some(b"real-chunk-0")),
        ("", 0, 0, None),
        ("", 0, 0, None),
        ("", 0, 0, None),
    ]);
    let zmeta = serde_json::json!({
        "zarr_consolidated_format": 1,
        "record_size": 4,
        "metadata": {
            ".zgroup": { "zarr_format": 2 },
            "v/.zarray": {
                "zarr_format": 2,
                "shape": [4, 8],
                "chunks": [2, 2],
                "dtype": "<f4",
                "compressor": null,
                "fill_value": "NaN",
                "order": "C",
                "filters": null
            }
        }
    });
    let zmeta_bytes = serde_json::to_vec(&zmeta).unwrap();

    let mut mem = MemoryStore::new();
    mem.insert("v/refs.0.parq", parq_0);
    // Plant physical decoy at the hole key `v/0.1` (row 1 of existing refs.0.parq).
    mem.insert("v/0.1", b"physical-decoy-at-hole".to_vec());
    // Plant real backing chunk at `v/1.0` (flat index 4 -> partition 1 missing -> fallback).
    mem.insert("v/1.0", b"missing-partition-fallback".to_vec());

    let pstore =
        ParquetRefStore::from_zmetadata_bytes(mem, "/tmp/fake.parq", &zmeta_bytes).unwrap();

    // Row 0 -> inline payload.
    assert_eq!(
        pstore.get("v/0.0").await.unwrap().as_deref(),
        Some(b"real-chunk-0".as_slice())
    );

    // Row 1 -> Parquet reference hole (None), must NOT expose physical decoy at `v/0.1`!
    assert_eq!(pstore.get("v/0.1").await.unwrap(), None);
    assert_eq!(pstore.size("v/0.1").await.unwrap(), None);
    assert_eq!(pstore.get_range("v/0.1", 0, 4).await.unwrap(), None);
    assert_eq!(
        pstore.get_ranges_for_key("v/0.1", &[(0, 4)]).await.unwrap(),
        vec![None]
    );

    // Row 4 (`v/1.0`) -> missing partition `refs.1.parq` keeps explicit backing-store fallback!
    assert_eq!(
        pstore.get("v/1.0").await.unwrap().as_deref(),
        Some(b"missing-partition-fallback".as_slice())
    );
}

#[tokio::test]
async fn parquet_ref_store_clear_during_decode_cannot_refill_cleared_cache_1986() {
    let mem = cogzilla_io::MemoryByteStore::new();
    let zmeta = serde_json::json!({
        "zarr_consolidated_format": 1,
        "metadata": {
            ".zgroup": { "zarr_format": 2 },
            "v/.zarray": {
                "zarr_format": 2, "shape": [2, 2], "chunks": [2, 2],
                "dtype": "<f4", "compressor": null, "fill_value": 0.0,
                "order": "C", "filters": null
            },
            "v/.zattrs": { "_ARRAY_DIMENSIONS": ["y", "x"] }
        },
        "record_size": 4
    });
    let zmeta_bytes = serde_json::to_vec(&zmeta).unwrap();
    let caches = Arc::new(crate::zarr::ZarrCaches::default());
    let adapter = crate::zarr::store_adapter::ByteStoreZarrAdapter::from_url(
        "https://example.test/parq",
        mem,
        Arc::clone(&caches),
    )
    .unwrap();
    let pstore =
        ParquetRefStore::from_zmetadata_bytes(adapter, "https://example.test/parq", &zmeta_bytes)
            .unwrap();

    // Capture token before clear; clear decoded cache with unchanged refs_generation.
    let pre_clear_tok = pstore.decoded_chunk_token();
    caches.decoded_chunks.clear();
    pstore.put_decoded_chunk_at(
        "v/0.0",
        pre_clear_tok,
        Arc::new(cogzilla_zarr::ValidatedChunkEntry::unvalidated(
            b"STALE_PARQ".to_vec(),
        )),
    );
    assert!(
        pstore.get_decoded_chunk("v/0.0").is_none(),
        "ParquetRefStore must respect inner decoded_chunks clear_epoch even when refs_generation is unchanged"
    );

    // Post-clear token publishes normally.
    let post_clear_tok = pstore.decoded_chunk_token();
    assert_ne!(pre_clear_tok.clear_epoch, post_clear_tok.clear_epoch);
    pstore.put_decoded_chunk_at(
        "v/0.0",
        post_clear_tok,
        Arc::new(cogzilla_zarr::ValidatedChunkEntry::unvalidated(
            b"FRESH_PARQ".to_vec(),
        )),
    );
    assert_eq!(
        pstore
            .get_decoded_chunk("v/0.0")
            .as_deref()
            .map(|e| e.payload.as_slice()),
        Some(b"FRESH_PARQ".as_slice())
    );
}

#[test]
fn parquet_bridge_preserves_store_and_work_errors() {
    use cogzilla_rt::{ErrorKind as K, WorkError};
    use parqour::{MemoryError, ParquetError as E};
    for (source, kind) in [
        (
            E::Corrupt {
                stage: parqour::Stage::Footer,
                msg: "truncated".into(),
            },
            K::Corrupt,
        ),
        (
            E::Unsupported(parqour::Unsupported::EncryptedFooter),
            K::Unsupported,
        ),
        (E::InvalidInput("bad range".into()), K::InvalidInput),
        (E::LimitExceeded("page".into()), K::LimitExceeded),
        (
            E::UnknownColumn {
                path: vec!["url".into()],
            },
            K::NotFound,
        ),
    ] {
        let detail = source.to_string();
        let err = parquet_err("refs", source);
        assert_eq!(err.kind(), kind);
        assert!(
            matches!(err, ZarrError::StoreFormat { key, message, .. } if key == "refs" && message == detail)
        );
    }
    let err = parquet_err("refs", E::Memory(MemoryError::too_large(8, 4)));
    assert_eq!(err.kind(), K::LimitExceeded);
    assert!(matches!(
        err,
        ZarrError::Work(WorkError::TooLarge {
            needed: 8,
            limit: 4
        })
    ));
    let err = parquet_err("refs", E::Memory(MemoryError::busy(3, 4)));
    assert_eq!(err.kind(), K::LimitExceeded);
    assert!(matches!(
        err,
        ZarrError::Work(WorkError::Busy {
            needed: 3,
            available: 0,
            limit: 4
        })
    ));
    let err = parquet_err("refs", E::Cancelled);
    assert_eq!(err.kind(), K::Cancelled);
    assert!(matches!(err, ZarrError::Work(WorkError::Cancelled)));
}

/// A rewritten `refs.<N>.parq` leaves `.zmetadata`, and so the root revision, unchanged.
#[cfg(feature = "native-io")]
#[tokio::test]
async fn parquet_refs_rewrite_rereads_external_targets_at_the_same_offsets_3472() {
    use crate::zarr::{cache::ZarrCaches, store_open::open_store_and_hierarchy_url};
    use cogzilla_io::test_http::{MockHttpServer, MockResponse};

    let files = Arc::new(Mutex::new(HashMap::<String, (Vec<u8>, u32)>::new()));
    let data_requests = Arc::new(AtomicUsize::new(0));
    let (served, counter) = (Arc::clone(&files), Arc::clone(&data_requests));
    let srv = MockHttpServer::spawn(move |req| {
        counter.fetch_add(usize::from(req.path == "/data.bin"), Ordering::Relaxed);
        match served.lock().unwrap().get(&req.path) {
            Some((body, version)) => {
                MockResponse::range_bytes(&req, body).header("ETag", format!("\"{version}\""))
            }
            None => MockResponse::status(404, ""),
        }
    })
    .await;
    let refs = build_one_ref_parquet(&format!("{}/data.bin", srv.url()), 16);
    let guard = crate::zarr::store_open::tests::TempDirGuard::new("parquet_refs_rewrite");
    let dir = &guard.0;
    std::fs::create_dir_all(dir.join("v")).unwrap();
    std::fs::write(dir.join(".zmetadata"), single_var_zmetadata()).unwrap();

    let mut store = cogzilla_io::CogStore::new(1024 * 1024);
    store.remote_cache_ttl = std::time::Duration::ZERO;
    let remote = format!("{}/s.parq", srv.url());
    let put = |path: &str, body: Vec<u8>, version| {
        files.lock().unwrap().insert(path.into(), (body, version));
    };
    put("/s.parq/.zmetadata", single_var_zmetadata(), 0);

    for url in [dir.to_str().unwrap(), remote.as_str()] {
        let caches = Arc::new(ZarrCaches::default());
        for version in [1u8, 2] {
            put("/data.bin", vec![version; 16], version.into());
            put("/s.parq/v/refs.0.parq", refs.clone(), version.into());
            // Same content with a new inode or mtime, as an atomic rewrite would leave.
            std::fs::write(dir.join("tmp"), &refs).unwrap();
            std::fs::rename(dir.join("tmp"), dir.join("v/refs.0.parq")).unwrap();
            let mut requests = Vec::new();
            for _ in 0..2 {
                let (adapter, _, _) = open_store_and_hierarchy_url(&store, &caches, url)
                    .await
                    .unwrap();
                let got = adapter.get("v/0.0").await.unwrap().unwrap();
                assert_eq!(got, [version; 16], "{url}");
                requests.push(data_requests.load(Ordering::Relaxed));
            }
            assert_eq!(
                requests[0], requests[1],
                "{url}: refetched unchanged target"
            );
        }
    }
}

const REFS_BASE: &str = "https://origin.example/s.parq";
const REFS_DATA: &str = "https://origin.example/data.bin";

/// Write `version` to the external target and rewrite partition `file_idx` pointing at it.
fn put_refs_version(origin: &cogzilla_io::MemoryByteStore, file_idx: usize, version: u8) {
    let row = (REFS_DATA, 0, 16, None);
    origin.insert(REFS_DATA, vec![version; 16]);
    origin.insert(
        format!("{REFS_BASE}/v/refs.{file_idx}.parq"),
        build_two_rg_parquet(&[row; 4]),
    );
}

/// Store of a 4-chunk array `v` whose adapter caches external reads per refs generation.
fn scoped_ref_store(
    origin: &cogzilla_io::MemoryByteStore,
    record_size: u64,
) -> ParquetRefStore<ByteStoreZarrAdapter<cogzilla_io::MemoryByteStore>> {
    use crate::zarr::cache::{OpenId, ZarrCaches, ZarrRootRevision, ZarrSourceRevision};
    let zmeta = serde_json::json!({
        "zarr_consolidated_format": 1,
        "record_size": record_size,
        "metadata": {
            ".zgroup": { "zarr_format": 2 },
            "v/.zarray": {
                "zarr_format": 2, "shape": [4, 4], "chunks": [2, 2], "dtype": "<f4",
                "fill_value": "NaN", "order": "C", "filters": null, "compressor": null
            }
        }
    });
    let adapter =
        ByteStoreZarrAdapter::from_url(REFS_BASE, origin.clone(), Arc::new(ZarrCaches::default()))
            .unwrap()
            .with_revision(&ZarrSourceRevision::Root(ZarrRootRevision::Memory(OpenId(
                0,
            ))))
            .uncached_ranges();
    let validator = Arc::new(adapter.clone());
    ParquetRefStore::from_zmetadata_bytes(adapter, REFS_BASE, &serde_json::to_vec(&zmeta).unwrap())
        .unwrap()
        .with_key_validator(validator)
        .scope_external_reads()
}

#[tokio::test]
async fn source_changed_and_revalidation_never_reuse_a_refs_generation_3472() {
    let origin = cogzilla_io::MemoryByteStore::new();
    put_refs_version(&origin, 0, 1);
    let store = scoped_ref_store(&origin, 4);
    let opened = store.refs_generation();
    assert_eq!(store.get("v/0.0").await.unwrap().unwrap(), [1; 16]);

    // `v/1.0` is in a row group not read yet, so its read finds the replaced partition.
    put_refs_version(&origin, 0, 2);
    let err = store.get("v/1.0").await.unwrap_err();
    assert!(matches!(err, ZarrError::SourceChanged { .. }), "{err:?}");
    let recovered = store.refs_generation();
    assert!(recovered > opened);
    assert_eq!(store.get("v/1.0").await.unwrap().unwrap(), [2; 16]);

    put_refs_version(&origin, 0, 3);
    assert!(store.revalidate_refs().await);
    assert!(store.refs_generation() > recovered);
    assert_eq!(store.get("v/1.0").await.unwrap().unwrap(), [3; 16]);
}

#[tokio::test]
async fn footer_eviction_invalidates_cached_external_reads_3472() {
    let origin = cogzilla_io::MemoryByteStore::new();
    for file_idx in 0..3 {
        put_refs_version(&origin, file_idx, 1);
    }
    let mut store = scoped_ref_store(&origin, 1);
    store.footers = Mutex::new(BoundedCache::new(2));
    let opened = store.refs_generation();
    for key in ["v/0.0", "v/0.1", "v/0.0"] {
        assert_eq!(store.get(key).await.unwrap().unwrap(), [1; 16]);
    }
    assert_eq!(store.refs_generation(), opened, "cache at capacity");

    assert_eq!(store.get("v/1.0").await.unwrap().unwrap(), [1; 16]);
    assert!(store.refs_generation() > opened, "evicted a footer");

    // The evicted partition has no cached footer left for revalidation to compare, so
    // `revalidate_refs` retires any external bytes that may have been cached without a validator.
    put_refs_version(&origin, 0, 2);
    assert!(store.revalidate_refs().await);
    assert_eq!(store.get("v/0.0").await.unwrap().unwrap(), [2; 16]);
}

#[tokio::test]
async fn batch_footer_eviction_retires_untracked_and_tracks_later_partitions_3472() {
    use cogzilla_zarr::reader::read_chunk_window;

    let origin = cogzilla_io::MemoryByteStore::new();
    let val_bytes = |v: f32| [v; 4].map(f32::to_le_bytes).concat();
    let row = (REFS_DATA, 0, 16, None);
    origin.insert(REFS_DATA, val_bytes(1.0));
    let keys = ["v/0.0", "v/0.1", "v/1.0", "v/1.1"];
    for file_idx in 0..keys.len() {
        origin.insert(
            format!("{REFS_BASE}/v/refs.{file_idx}.parq"),
            build_two_rg_parquet(&[row; 4]),
        );
    }

    let mut store = scoped_ref_store(&origin, 1);
    // Capacity 2 across 4 partitions resolved in one batch: regardless of HashMap iteration order,
    // at least 2 positive footers are evicted during resolution before external reads execute.
    store.footers = Mutex::new(BoundedCache::new(2));
    let meta = store.hierarchy().array("v").unwrap().clone();
    let w1 = read_chunk_window(&store, "v", &meta, 0, 0, 4, 4)
        .await
        .unwrap();
    for i in 0..4 {
        assert_eq!(w1.blocks[i].as_ref().unwrap().data.get_f32(0), 1.0);
    }
    assert!(
        store.evicted_positive_footer.load(Ordering::Acquire),
        "batch must have evicted positive footers"
    );

    // Pick a partition whose footer was evicted during the batch (guaranteed by capacity 2 < 4).
    let evicted_idx = (0..keys.len())
        .find(|i| {
            store
                .footers
                .lock()
                .unwrap()
                .get(&format!("v/refs.{i}.parq"))
                .is_none()
        })
        .expect("at least one positive footer must be evicted");

    // Rewrite only that evicted partition and the external target at the same URI/offsets.
    // Revalidation must retire both untracked external bytes and cached row groups.
    origin.insert(REFS_DATA, val_bytes(2.0));
    origin.insert(
        format!("{REFS_BASE}/v/refs.{evicted_idx}.parq"),
        build_two_rg_parquet(&[row; 4]),
    );
    assert!(store.revalidate_refs().await);
    assert_eq!(
        store.get(keys[evicted_idx]).await.unwrap().unwrap(),
        val_bytes(2.0)
    );
}
