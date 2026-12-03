//! Virtual Zarr chunk-resolution seam (`ChunkLocation` + `VirtualChunkResolver`).
//!
//! Keeps `cogzilla-zarr` completely free of HTTP/S3/filesystem transport dependencies: manifests
//! (Kerchunk JSON/Parquet, Icechunk, etc.) resolve a logical chunk key into [`ChunkLocation`],
//! and batched range fetching flows through [`ZarrStore::get_external_ranges`] -> `cogzilla-io`.

use std::collections::BTreeMap;
use std::sync::Arc;

use futures_util::stream::{self, StreamExt};

use crate::ZarrError;
use crate::codec_primitives::MAX_DECODED_CHUNK_BYTES;
pub use crate::store::{
    ChunkLocation, VirtualChunkResolver, is_local_or_non_remote_uri,
};
use crate::store::{BoxFuture, ZarrStore};

/// Construct an error for a virtual chunk reference that exists in the manifest but whose target
/// cannot be read (e.g. HTTP 404, ENOENT, I/O failure, or `Ok(None)` from a backing store).
///
/// Preserves specific upstream/policy error variants (`Forbidden`, `UpstreamRefused`, `UpstreamTimeout`,
/// `ChunkTooLarge`, `CapExceeded`, `UnsupportedOperation`, `Codec`) so HTTP status codes remain
/// accurate, while wrapping missing-target / I/O / upstream failures into a
/// [`ZarrError::UpstreamError`] that names the chunk key, target path/URL, and upstream reason.
pub fn virtual_target_error(
    chunk_key: &str,
    target: &str,
    err: Option<ZarrError>,
) -> ZarrError {
    match err {
        None => ZarrError::UpstreamError {
            key: chunk_key.to_string(),
            detail: format!(
                "virtual chunk target {target:?} not found (missing referenced object)"
            ),
        },
        Some(ZarrError::NotFound { .. }) => ZarrError::UpstreamError {
            key: chunk_key.to_string(),
            detail: format!("virtual chunk target {target:?} not found"),
        },
        Some(ZarrError::Io { message, .. }) => ZarrError::UpstreamError {
            key: chunk_key.to_string(),
            detail: format!("failed to read virtual chunk target {target:?}: {message}"),
        },
        Some(ZarrError::UpstreamError { detail, .. }) => ZarrError::UpstreamError {
            key: chunk_key.to_string(),
            detail: format!("failed to read virtual chunk target {target:?}: {detail}"),
        },
        Some(other) => other,
    }
}

/// Fetch raw chunk payloads for `keys` in caller order.
///
/// - **Native fast path:** when `store.virtual_resolver()` is `None`, reads directly via
///   `store.get(key)` with zero `ChunkLocation` allocations or URI grouping.
/// - **Virtual path:** resolves all chunk keys via `VirtualChunkResolver`, satisfies `Inline`
///   payloads immediately, enforces `store.check_external_uri` + `MAX_DECODED_CHUNK_BYTES` once
///   per unique URI, and batches `ByteRange` reads per external URI through
///   `store.get_external_ranges` so `cogzilla-io` coalesces adjacent chunks.
pub fn fetch_chunk_payloads<'a>(
    store: &'a dyn ZarrStore,
    keys: &'a [String],
    has_fill: bool,
    max_concurrency: usize,
) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, ZarrError>> {
    Box::pin(async move {
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        let concurrency = max_concurrency.max(1);

        type SlotChunk = (usize, Option<Vec<u8>>);
        type RangeGroupItem = (usize, u64, u64, String);

        // Zero-overhead native Zarr fast path.
        let Some(resolver) = store.virtual_resolver() else {
            let fetched: Vec<Result<SlotChunk, ZarrError>> =
                stream::iter(0..keys.len())
                    .map(|slot| async move {
                        let key = &keys[slot];
                        let Some(raw) = store.get(key).await? else {
                            if has_fill {
                                return Ok((slot, None));
                            }
                            return Err(ZarrError::MissingChunk {
                                chunk_key: key.clone(),
                            });
                        };
                        Ok((slot, Some(raw)))
                    })
                    .buffer_unordered(concurrency)
                    .collect()
                    .await;
            let mut out = vec![None; keys.len()];
            for item in fetched {
                let (slot, bytes) = item?;
                out[slot] = bytes;
            }
            return Ok(out);
        };

        // Virtual path: resolve chunk locations in one deduplicated batch first.
        let resolved = resolver.resolve_chunks(keys).await?;

        let mut out: Vec<Option<Vec<u8>>> = vec![None; keys.len()];
        let mut store_gets: Vec<(usize, String, String)> = Vec::new();
        let mut whole_gets: Vec<(usize, Arc<str>, String)> = Vec::new();
        let mut range_groups: BTreeMap<Arc<str>, Vec<RangeGroupItem>> = BTreeMap::new();

        for (slot, loc_opt) in resolved.into_iter().enumerate() {
            let orig_key = &keys[slot];
            let Some(loc) = loc_opt else {
                if !has_fill {
                    return Err(ZarrError::MissingChunk {
                        chunk_key: orig_key.clone(),
                    });
                }
                continue;
            };
            match loc {
                ChunkLocation::Inline(bytes) => {
                    out[slot] = Some(bytes);
                }
                ChunkLocation::StoreKey(k) => {
                    store_gets.push((slot, k, orig_key.clone()));
                }
                ChunkLocation::WholeObject { uri } => {
                    store.check_external_uri(&uri)?;
                    whole_gets.push((slot, uri, orig_key.clone()));
                }
                ChunkLocation::ByteRange {
                    uri,
                    offset,
                    length,
                } => {
                    if length > MAX_DECODED_CHUNK_BYTES as u64 {
                        return Err(ZarrError::ChunkTooLarge {
                            chunk_key: orig_key.clone(),
                            bytes: usize::try_from(length).unwrap_or(usize::MAX),
                            cap: MAX_DECODED_CHUNK_BYTES,
                        });
                    }
                    if offset.checked_add(length).is_none() {
                        return Err(ZarrError::Codec {
                            codec: "byte_range".into(),
                            chunk_key: orig_key.clone(),
                            detail: format!("virtual byte range {offset}+{length} overflows u64"),
                        });
                    }
                    if !range_groups.contains_key(&uri) {
                        store.check_external_uri(&uri)?;
                    }
                    range_groups
                        .entry(uri)
                        .or_default()
                        .push((slot, offset, length, orig_key.clone()));
                }
            }
        }

        if !store_gets.is_empty() {
            let res: Vec<Result<SlotChunk, ZarrError>> = stream::iter(store_gets)
                .map(|(slot, k, orig_key)| async move {
                    match store.get(&k).await {
                        Ok(Some(raw)) => Ok((slot, Some(raw))),
                        Ok(None) => {
                            if has_fill {
                                Ok((slot, None))
                            } else {
                                Err(ZarrError::MissingChunk {
                                    chunk_key: orig_key,
                                })
                            }
                        }
                        Err(ZarrError::UpstreamError { key, detail }) if key == k && k != orig_key => {
                            Err(ZarrError::UpstreamError {
                                key: orig_key,
                                detail,
                            })
                        }
                        Err(err) => Err(err),
                    }
                })
                .buffer_unordered(concurrency)
                .collect()
                .await;
            for item in res {
                let (slot, bytes) = item?;
                out[slot] = bytes;
            }
        }

        if !whole_gets.is_empty() {
            let res: Vec<Result<SlotChunk, ZarrError>> = stream::iter(whole_gets)
                .map(|(slot, uri, orig_key)| async move {
                    match store
                        .get_external_object(&uri, MAX_DECODED_CHUNK_BYTES)
                        .await
                    {
                        Ok(Some(raw)) => Ok((slot, Some(raw))),
                        Ok(None) => Err(virtual_target_error(&orig_key, &uri, None)),
                        Err(err) => Err(virtual_target_error(&orig_key, &uri, Some(err))),
                    }
                })
                .buffer_unordered(concurrency)
                .collect()
                .await;
            for item in res {
                let (slot, bytes) = item?;
                out[slot] = bytes;
            }
        }

        if !range_groups.is_empty() {
            let batches: Vec<Result<Vec<SlotChunk>, ZarrError>> =
                stream::iter(range_groups)
                    .map(|(uri, items)| async move {
                        let reqs: Vec<(u64, u64)> = items.iter().map(|&(_, o, l, _)| (o, l)).collect();
                        let payloads = match store.get_external_ranges(&uri, &reqs).await {
                            Ok(p) => p,
                            Err(err) => {
                                let first_key = items
                                    .first()
                                    .map(|(_, _, _, k)| k.as_str())
                                    .unwrap_or("");
                                return Err(virtual_target_error(first_key, &uri, Some(err)));
                            }
                        };
                        if payloads.len() != items.len() {
                            return Err(ZarrError::Io {
                                key: uri.to_string(),
                                message: format!(
                                    "external range fetch returned {} items, expected {}",
                                    payloads.len(),
                                    items.len()
                                ),
                            });
                        }
                        let mut pairs = Vec::with_capacity(items.len());
                        for ((slot, _, _, orig_key), payload_opt) in
                            items.into_iter().zip(payloads)
                        {
                            match payload_opt {
                                Some(bytes) => pairs.push((slot, Some(bytes))),
                                None => {
                                    return Err(virtual_target_error(&orig_key, &uri, None));
                                }
                            }
                        }
                        Ok(pairs)
                    })
                    .buffer_unordered(concurrency)
                    .collect()
                    .await;
            for item in batches {
                for (slot, bytes) in item? {
                    out[slot] = bytes;
                }
            }
        }

        Ok(out)
    })
}

/// Helper adapter attaching a [`VirtualChunkResolver`] to any underlying [`ZarrStore`].
pub struct VirtualZarrStore<S, R> {
    pub inner: S,
    pub resolver: R,
    pub remote: bool,
}

impl<S, R> std::fmt::Debug for VirtualZarrStore<S, R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VirtualZarrStore")
            .field("remote", &self.remote)
            .finish_non_exhaustive()
    }
}

impl<S, R> VirtualZarrStore<S, R> {
    pub fn new(inner: S, resolver: R, remote: bool) -> Self {
        Self {
            inner,
            resolver,
            remote,
        }
    }
}

impl<S: ZarrStore, R: VirtualChunkResolver> ZarrStore for VirtualZarrStore<S, R> {
    fn has_decoded_chunk_cache(&self) -> bool {
        self.inner.has_decoded_chunk_cache()
    }

    fn decoded_chunk_generation(&self) -> u64 {
        self.inner.decoded_chunk_generation()
    }

    fn get_decoded_chunk(&self, key: &str) -> Option<Arc<Vec<u8>>> {
        self.inner.get_decoded_chunk(key)
    }

    fn get_decoded_chunk_at(&self, key: &str, generation: u64) -> Option<Arc<Vec<u8>>> {
        self.inner.get_decoded_chunk_at(key, generation)
    }

    fn put_decoded_chunk(&self, key: &str, bytes: Arc<Vec<u8>>) {
        self.inner.put_decoded_chunk(key, bytes);
    }

    fn put_decoded_chunk_at(&self, key: &str, generation: u64, bytes: Arc<Vec<u8>>) {
        self.inner.put_decoded_chunk_at(key, generation, bytes);
    }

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

    fn size<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<u64>, ZarrError>> {
        self.inner.size(key)
    }

    fn get_suffix_with_size<'a>(
        &'a self,
        key: &'a str,
        suffix_bytes: u64,
    ) -> BoxFuture<'a, Result<Option<(Vec<u8>, u64)>, ZarrError>> {
        self.inner.get_suffix_with_size(key, suffix_bytes)
    }

    fn list_dir<'a>(
        &'a self,
        prefix: &'a str,
    ) -> BoxFuture<'a, Result<Option<Vec<String>>, ZarrError>> {
        self.inner.list_dir(prefix)
    }

    fn virtual_resolver(&self) -> Option<&dyn VirtualChunkResolver> {
        Some(&self.resolver)
    }

    fn is_remote_store(&self) -> bool {
        self.remote || self.inner.is_remote_store()
    }

    fn check_external_uri(&self, uri: &str) -> Result<(), ZarrError> {
        if self.is_remote_store() && is_local_or_non_remote_uri(uri) {
            return Err(ZarrError::Forbidden(uri.to_string()));
        }
        self.inner.check_external_uri(uri)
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

#[cfg(test)]
mod tests {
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
        for evil in ["file:///etc/passwd", "/etc/passwd", "../secret.nc", "ftp://bad/x"] {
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
        assert!(msg_range.contains("var/0.0"), "missing chunk key: {msg_range}");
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
        assert!(msg_whole.contains("var/0.1"), "missing chunk key: {msg_whole}");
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
            let err = run_async(fetch_chunk_payloads(&kc, &[key.to_string()], true, 4))
                .unwrap_err();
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
            run_async(fetch_chunk_payloads(&kc, &["temp/1.1".to_string()], true, 4)).unwrap(),
            vec![None]
        );
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
