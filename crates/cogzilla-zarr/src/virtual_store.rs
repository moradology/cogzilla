//! Virtual Zarr chunk-resolution seam (`ChunkLocation` + `VirtualChunkResolver`).
//!
//! Keeps `cogzilla-zarr` completely free of HTTP/S3/filesystem transport dependencies: manifests
//! (Kerchunk JSON/Parquet, Icechunk, etc.) resolve a logical chunk key into [`ChunkLocation`],
//! and batched range fetching flows through [`ZarrStore::get_external_ranges`] -> `cogzilla-io`.

use std::collections::BTreeMap;
use std::sync::Arc;

use futures_util::stream::{self, StreamExt};

use crate::ZarrError;
use crate::codecs::MAX_DECODED_CHUNK_BYTES;
use crate::hierarchy::{BoxFuture, ZarrStore};

/// Resolved backing location of a logical Zarr chunk key (or shard object).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChunkLocation {
    /// Normal Zarr store key relative to the store root.
    StoreKey(String),
    /// Inline bytes embedded directly inside a manifest (`base64:` / small literal strings).
    Inline(Vec<u8>),
    /// Inline bytes paired with an HDF5-style `filter_mask` (e.g. `u32::MAX` for raw pre-filled
    /// sparse chunk bytes that bypass the dataset's compression/checksum pipeline).
    FilteredInline { bytes: Vec<u8>, filter_mask: u32 },
    /// Byte slice `[offset .. offset + length)` inside an external URI or local path.
    ByteRange {
        uri: Arc<str>,
        offset: u64,
        length: u64,
    },
    /// Byte slice `[offset .. offset + length)` inside an external URI or local path with a
    /// per-chunk HDF5 `filter_mask` (bit `i == 1` indicates filter `i` was bypassed for this chunk).
    FilteredByteRange {
        uri: Arc<str>,
        offset: u64,
        length: u64,
        filter_mask: u32,
    },
    /// Entire external object (`[uri]` reference in Kerchunk v1).
    WholeObject { uri: Arc<str> },
}

/// Raw fetched chunk payload paired with an optional per-chunk HDF5 `filter_mask` (`0` = apply all
/// declared filters).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkPayload {
    pub bytes: Vec<u8>,
    pub filter_mask: u32,
}

/// Async resolver translating logical Zarr keys (e.g. `"temp/0.0"` or `"0/c/0/0"`) into
/// [`ChunkLocation`]s.
pub trait VirtualChunkResolver: Send + Sync {
    fn resolve_chunk<'a>(
        &'a self,
        key: &'a str,
    ) -> BoxFuture<'a, Result<Option<ChunkLocation>, ZarrError>>;

    /// Batch resolution hook allowing stores (e.g. Kerchunk Parquet, Icechunk) to deduplicate
    /// footer/manifest/row-group reads across all keys in a single window fetch.
    fn resolve_chunks<'a>(
        &'a self,
        keys: &'a [String],
    ) -> BoxFuture<'a, Result<Vec<Option<ChunkLocation>>, ZarrError>> {
        Box::pin(async move {
            let fetched: Vec<Result<(usize, Option<ChunkLocation>), ZarrError>> =
                stream::iter(0..keys.len())
                    .map(|slot| async move {
                        let loc = self.resolve_chunk(&keys[slot]).await?;
                        Ok((slot, loc))
                    })
                    .buffer_unordered(16)
                    .collect()
                    .await;
            let mut out = vec![None; keys.len()];
            for item in fetched {
                let (slot, loc) = item?;
                out[slot] = loc;
            }
            Ok(out)
        })
    }
}

/// Returns `true` if `uri` is NOT an explicit remote/VSI protocol URI (covering `file://`,
/// bare filesystem paths, relative paths, or unknown schemes like `ftp://`).
///
/// Remote virtual manifests must NEVER resolve targets pointing to local files or `file://` URIs
/// even when `COGZILLA_ALLOWED_URL_PREFIXES` is unset.
pub fn is_local_or_non_remote_uri(uri: &str) -> bool {
    let trimmed = uri.trim();
    !(trimmed.starts_with("http://")
        || trimmed.starts_with("https://")
        || trimmed.starts_with("s3://")
        || trimmed.starts_with("gs://")
        || trimmed.starts_with("az://")
        || trimmed.starts_with("abfs://")
        || trimmed.starts_with("abfss://")
        || trimmed.starts_with("/vsicurl/")
        || trimmed.starts_with("/vsis3/")
        || trimmed.starts_with("/vsigs/")
        || trimmed.starts_with("/vsiaz/"))
}

/// Normalize a local path or `file://` URI into a plain OS path string.
/// Returns `Err` for non-local `file://host/...` URIs.
pub(crate) fn local_path_from_uri(uri: &str) -> Result<&str, ZarrError> {
    if let Some(rest) = uri.strip_prefix("file://") {
        if rest.starts_with("localhost/") {
            Ok(&rest["localhost".len()..])
        } else if rest == "localhost" {
            Ok("/")
        } else if rest.starts_with('/') {
            Ok(rest)
        } else {
            Err(ZarrError::UpstreamRefused {
                key: uri.to_string(),
                status: 403,
            })
        }
    } else {
        Ok(uri)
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
        let payloads =
            fetch_chunk_payloads_with_filter_mask(store, keys, has_fill, max_concurrency).await?;
        Ok(payloads
            .into_iter()
            .map(|opt| opt.map(|p| p.bytes))
            .collect())
    })
}

/// Fetch raw chunk payloads paired with per-chunk `filter_mask` bits for `keys` in caller order.
pub fn fetch_chunk_payloads_with_filter_mask<'a>(
    store: &'a dyn ZarrStore,
    keys: &'a [String],
    has_fill: bool,
    max_concurrency: usize,
) -> BoxFuture<'a, Result<Vec<Option<ChunkPayload>>, ZarrError>> {
    Box::pin(async move {
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        let concurrency = max_concurrency.max(1);

        // Zero-overhead native Zarr fast path.
        let Some(resolver) = store.virtual_resolver() else {
            let fetched: Vec<Result<(usize, Option<ChunkPayload>), ZarrError>> =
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
                        Ok((
                            slot,
                            Some(ChunkPayload {
                                bytes: raw,
                                filter_mask: 0,
                            }),
                        ))
                    })
                    .buffer_unordered(concurrency)
                    .collect()
                    .await;
            let mut out = vec![None; keys.len()];
            for item in fetched {
                let (slot, payload) = item?;
                out[slot] = payload;
            }
            return Ok(out);
        };

        // Virtual path: resolve chunk locations in one deduplicated batch first.
        let resolved = resolver.resolve_chunks(keys).await?;

        let mut out: Vec<Option<ChunkPayload>> = vec![None; keys.len()];
        let mut store_gets: Vec<(usize, String, String)> = Vec::new();
        let mut whole_gets: Vec<(usize, Arc<str>, String)> = Vec::new();
        let mut range_groups: BTreeMap<Arc<str>, Vec<(usize, u64, u64, u32, String)>> =
            BTreeMap::new();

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
                    out[slot] = Some(ChunkPayload {
                        bytes,
                        filter_mask: 0,
                    });
                }
                ChunkLocation::FilteredInline { bytes, filter_mask } => {
                    out[slot] = Some(ChunkPayload { bytes, filter_mask });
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
                    queue_byte_range(
                        store,
                        &mut range_groups,
                        slot,
                        uri,
                        offset,
                        length,
                        0,
                        orig_key,
                    )?;
                }
                ChunkLocation::FilteredByteRange {
                    uri,
                    offset,
                    length,
                    filter_mask,
                } => {
                    queue_byte_range(
                        store,
                        &mut range_groups,
                        slot,
                        uri,
                        offset,
                        length,
                        filter_mask,
                        orig_key,
                    )?;
                }
            }
        }

        if !store_gets.is_empty() {
            let res: Vec<Result<(usize, Option<ChunkPayload>), ZarrError>> = stream::iter(store_gets)
                .map(|(slot, k, orig_key)| async move {
                    let Some(raw) = store.get(&k).await? else {
                        if has_fill {
                            return Ok((slot, None));
                        }
                        return Err(ZarrError::MissingChunk {
                            chunk_key: orig_key,
                        });
                    };
                    Ok((
                        slot,
                        Some(ChunkPayload {
                            bytes: raw,
                            filter_mask: 0,
                        }),
                    ))
                })
                .buffer_unordered(concurrency)
                .collect()
                .await;
            for item in res {
                let (slot, payload) = item?;
                out[slot] = payload;
            }
        }

        if !whole_gets.is_empty() {
            let res: Vec<Result<(usize, Option<ChunkPayload>), ZarrError>> = stream::iter(whole_gets)
                .map(|(slot, uri, orig_key)| async move {
                    let Some(raw) = store
                        .get_external_object(&uri, MAX_DECODED_CHUNK_BYTES)
                        .await?
                    else {
                        if has_fill {
                            return Ok((slot, None));
                        }
                        return Err(ZarrError::MissingChunk {
                            chunk_key: orig_key,
                        });
                    };
                    Ok((
                        slot,
                        Some(ChunkPayload {
                            bytes: raw,
                            filter_mask: 0,
                        }),
                    ))
                })
                .buffer_unordered(concurrency)
                .collect()
                .await;
            for item in res {
                let (slot, payload) = item?;
                out[slot] = payload;
            }
        }

        if !range_groups.is_empty() {
            let batches: Vec<Result<Vec<(usize, Option<ChunkPayload>)>, ZarrError>> =
                stream::iter(range_groups)
                    .map(|(uri, items)| async move {
                        let reqs: Vec<(u64, u64)> =
                            items.iter().map(|&(_, o, l, _, _)| (o, l)).collect();
                        let payloads = store.get_external_ranges(&uri, &reqs).await?;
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
                        for ((slot, _, _, filter_mask, orig_key), payload_opt) in
                            items.into_iter().zip(payloads)
                        {
                            match payload_opt {
                                Some(bytes) => pairs.push((
                                    slot,
                                    Some(ChunkPayload { bytes, filter_mask }),
                                )),
                                None if has_fill => pairs.push((slot, None)),
                                None => {
                                    return Err(ZarrError::MissingChunk {
                                        chunk_key: orig_key,
                                    });
                                }
                            }
                        }
                        Ok(pairs)
                    })
                    .buffer_unordered(concurrency)
                    .collect()
                    .await;
            for item in batches {
                for (slot, payload) in item? {
                    out[slot] = payload;
                }
            }
        }

        Ok(out)
    })
}

#[allow(clippy::too_many_arguments)]
fn queue_byte_range(
    store: &dyn ZarrStore,
    range_groups: &mut BTreeMap<Arc<str>, Vec<(usize, u64, u64, u32, String)>>,
    slot: usize,
    uri: Arc<str>,
    offset: u64,
    length: u64,
    filter_mask: u32,
    orig_key: &str,
) -> Result<(), ZarrError> {
    if length > MAX_DECODED_CHUNK_BYTES as u64 {
        return Err(ZarrError::ChunkTooLarge {
            chunk_key: orig_key.to_string(),
            bytes: usize::try_from(length).unwrap_or(usize::MAX),
            cap: MAX_DECODED_CHUNK_BYTES,
        });
    }
    if offset.checked_add(length).is_none() {
        return Err(ZarrError::Codec {
            codec: "byte_range".into(),
            chunk_key: orig_key.to_string(),
            detail: format!("virtual byte range {offset}+{length} overflows u64"),
        });
    }
    if !range_groups.contains_key(&uri) {
        store.check_external_uri(&uri)?;
    }
    range_groups.entry(uri).or_default().push((
        slot,
        offset,
        length,
        filter_mask,
        orig_key.to_string(),
    ));
    Ok(())
}

/// Helper adapter attaching a [`VirtualChunkResolver`] to any underlying [`ZarrStore`].
pub struct VirtualZarrStore<S, R> {
    pub inner: S,
    pub resolver: R,
    pub remote: bool,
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
            return Err(ZarrError::UpstreamRefused {
                key: uri.to_string(),
                status: 403,
            });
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
            codecs: vec![CodecSpec {
                name: "fletcher32".into(),
                configuration: serde_json::Value::Null,
            }],
            chunk_key: ChunkKeyEncoding::V2 { separator: '.' },
            dimension_names: None,
            attributes: BTreeMap::new(),
            order_f: false,
        };

        let blocks = run_async(read_chunk_window(&vstore, "var", &meta, 0, 0, 4, 4)).unwrap();
        assert_eq!(blocks.blocks.len(), 4);
        assert_eq!(blocks.blocks[0].as_ref().unwrap().data.get_f32(0), 1.0);
        assert_eq!(blocks.blocks[1].as_ref().unwrap().data.get_f32(3), 40.0);
        assert_eq!(blocks.blocks[2].as_ref().unwrap().data.get_f32(0), 5.0);
        assert_eq!(blocks.blocks[3].as_ref().unwrap().data.get_f32(3), 80.0);
        // Both ByteRange refs to granule.nc collapsed into a single batched get_external_ranges call!
        assert_eq!(vstore.inner.external_calls.load(Ordering::Relaxed), 1);

        // Remote manifest targeting file:///etc/passwd or /etc/passwd -> 403 UpstreamRefused with 0 fetches.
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
                matches!(err, ZarrError::UpstreamRefused { status: 403, .. }),
                "expected 403 for {evil}, got {err:?}"
            );
        }
    }
}
