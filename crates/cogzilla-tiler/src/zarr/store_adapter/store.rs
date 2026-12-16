use super::*;
use cogzilla_zarr::store::{ExternalRead, ExternalResponse, RangeWithValidator};

fn prefix_validator_key(uri: &str, revision: Option<&ZarrSourceRevision>) -> String {
    let scope = revision.map(ZarrSourceRevision::cache_scope_key);
    scoped_cache_key(uri, scope.as_deref())
}

fn external_response(
    bytes: Bytes,
    total_size: Option<u64>,
    revision: RemoteValidator,
) -> ExternalResponse {
    let last_modified_secs = revision
        .last_modified
        .as_deref()
        .and_then(|s| httpdate::parse_http_date(s).ok())
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_secs());
    ExternalResponse {
        bytes: bytes.to_vec(),
        total_size,
        validator: revision.etag.or(revision.last_modified),
        last_modified_secs,
    }
}

#[cfg(feature = "parquet")]
impl<S: ByteStore> crate::zarr::kerchunk_parquet::ParquetKeyValidator for ByteStoreZarrAdapter<S> {
    fn probe_key<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Option<String>> {
        let trimmed = key.trim_start_matches('/');
        match self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            Self::Local { fs, .. } => {
                let path = fs.root().join(trimmed);
                Box::pin(async move { local_path_stamp(&path) })
            }
            Self::ByteStore {
                base_uri, store, ..
            } => {
                let uri = format!("{base_uri}/{trimmed}");
                let store = store.clone();
                Box::pin(async move { store.head_validator(&uri).await })
            }
            Self::Virtual(_) => Box::pin(async { None }),
        }
    }
}

impl<S: ByteStore> ZarrStore for ByteStoreZarrAdapter<S> {
    fn has_decoded_chunk_cache(&self) -> bool {
        match self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            Self::Local { .. } => false,
            Self::ByteStore { caches, .. } => caches.decoded_chunks.is_enabled(),
            Self::Virtual(vs) => vs.has_decoded_chunk_cache(),
        }
    }

    fn decoded_chunk_token(&self) -> DecodedChunkToken {
        match self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            Self::Local { .. } => DecodedChunkToken::default(),
            Self::ByteStore { caches, .. } => DecodedChunkToken {
                clear_epoch: caches.decoded_chunks.clear_epoch(),
                refs_generation: None,
            },
            Self::Virtual(vs) => vs.decoded_chunk_token(),
        }
    }

    fn get_decoded_chunk_at(
        &self,
        key: &str,
        token: DecodedChunkToken,
    ) -> Option<Arc<ValidatedChunkEntry>> {
        match self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            Self::Local { .. } => None,
            Self::ByteStore {
                base_uri,
                caches,
                revision,
                ..
            } => {
                if caches.decoded_chunks.clear_epoch() != token.clear_epoch {
                    return None;
                }
                let uri = format!("{base_uri}/{}", key.trim_start_matches('/'));
                let scope = revision.as_deref().map(ZarrSourceRevision::cache_scope_key);
                let cache_key = scoped_cache_key(&uri, scope.as_deref());
                caches.decoded_chunks.get(&cache_key)
            }
            Self::Virtual(vs) => vs.get_decoded_chunk_at(key, token),
        }
    }

    fn put_decoded_chunk_at(
        &self,
        key: &str,
        token: DecodedChunkToken,
        entry: Arc<ValidatedChunkEntry>,
    ) {
        match self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            Self::Local { .. } => {}
            Self::ByteStore {
                base_uri,
                caches,
                revision,
                ..
            } => {
                let uri = format!("{base_uri}/{}", key.trim_start_matches('/'));
                let scope = revision.as_deref().map(ZarrSourceRevision::cache_scope_key);
                let cache_key = scoped_cache_key(&uri, scope.as_deref());
                caches
                    .decoded_chunks
                    .put_if_epoch(Arc::from(cache_key), entry, token.clear_epoch);
            }
            Self::Virtual(vs) => vs.put_decoded_chunk_at(key, token, entry),
        }
    }

    fn claim_decoded_chunks_at<'a>(
        &'a self,
        keys: &[String],
        token: DecodedChunkToken,
    ) -> Option<Vec<cogzilla_zarr::DecodedChunkClaim<'a>>> {
        match self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            Self::Local { .. } => None,
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            Self::ByteStore {
                base_uri,
                caches,
                revision,
                ..
            } => {
                if !caches.decoded_chunks.is_enabled() {
                    return None;
                }
                let scope = revision.as_deref().map(ZarrSourceRevision::cache_scope_key);
                let group = scoped_cache_key(base_uri, scope.as_deref());
                let scoped_keys: Vec<Arc<str>> = keys
                    .iter()
                    .map(|key| {
                        let uri = format!("{base_uri}/{}", key.trim_start_matches('/'));
                        Arc::from(scoped_cache_key(&uri, scope.as_deref()))
                    })
                    .collect();
                caches
                    .decoded_chunks
                    .claim_many(&group, &scoped_keys, token.clear_epoch)
            }
            #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
            Self::ByteStore { .. } => None,
            Self::Virtual(vs) => vs.claim_decoded_chunks_at(keys, token),
        }
    }

    fn get<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        Box::pin(async move { Ok(self.get_with_validator(key).await?.map(|(bytes, _)| bytes)) })
    }

    fn get_with_validator<'a>(
        &'a self,
        key: &'a str,
    ) -> BoxFuture<'a, Result<Option<RangeWithValidator>, ZarrError>> {
        match self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            Self::Local { fs, .. } => fs.get_with_validator(key),
            Self::ByteStore {
                base_uri,
                store,
                caches,
                revision,
                cache_policy,
                ..
            } => {
                let uri = format!("{base_uri}/{}", key.trim_start_matches('/'));
                let root_scope = revision.as_deref().map(ZarrSourceRevision::root_scope_key);
                let generation = revision
                    .as_deref()
                    .map_or(0, ZarrSourceRevision::data_generation_u64);
                let cache_key = scoped_cache_key(&uri, root_scope.as_deref());
                let store = store.clone();
                let caches = Arc::clone(caches);
                let key_owned = key.to_string();
                let bypass_cache = *cache_policy == AdapterCachePolicy::BypassObjectGet
                    || is_mutable_icechunk_ref_key(key);
                Box::pin(async move {
                    let read = |known: Option<RemoteValidator>| async move {
                        match store
                            .get_object_conditional(
                                &uri,
                                cogzilla_zarr::MAX_DECODED_CHUNK_BYTES,
                                known.as_ref(),
                            )
                            .await
                        {
                            Ok(response) => Ok(Some(response)),
                            Err(err) => map_io_err(key_owned, err),
                        }
                    };
                    let result = if bypass_cache {
                        match read(None).await? {
                            Some(cogzilla_io::ConditionalBytes::Modified { bytes, validator }) => {
                                Some((bytes.to_vec(), validator))
                            }
                            Some(cogzilla_io::ConditionalBytes::NotModified) => {
                                return Err(ZarrError::UpstreamError {
                                    key: key.to_string(),
                                    detail: "304 Not Modified for an unconditional read".into(),
                                });
                            }
                            None => None,
                        }
                    } else {
                        caches
                            .remote_chunks
                            .get_or_revalidate(&cache_key, generation, read)
                            .await?
                    };
                    Ok(result.map(|(bytes, validator)| {
                        let token = validator.and_then(|v| {
                            encode_remote_validator(v.etag.as_deref(), v.last_modified.as_deref())
                        });
                        (bytes, token)
                    }))
                })
            }
            Self::Virtual(vs) => vs.get_with_validator(key),
        }
    }

    fn get_resolved_store_key<'a>(
        &'a self,
        key: &'a str,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        match self {
            Self::Virtual(vs) => vs.get_resolved_store_key(key),
            _ => self.get(key),
        }
    }

    fn get_range<'a>(
        &'a self,
        key: &'a str,
        start: u64,
        end: u64,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        self.get_range_validated(key, start, end, None)
    }

    fn get_range_with_validator<'a>(
        &'a self,
        key: &'a str,
        start: u64,
        end: u64,
    ) -> BoxFuture<'a, Result<Option<cogzilla_zarr::store::RangeWithValidator>, ZarrError>> {
        match self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            Self::Local { fs, .. } => fs.get_range_with_validator(key, start, end),
            Self::ByteStore {
                base_uri, store, ..
            } => {
                let uri = format!("{base_uri}/{}", key.trim_start_matches('/'));
                let store = store.clone();
                let key_owned = key.to_string();
                Box::pin(async move {
                    if start >= end {
                        return Ok(Some((Vec::new(), None)));
                    }
                    match store
                        .get_range_validated(&uri, start, end.saturating_sub(start), None)
                        .await
                    {
                        Ok(rr) => {
                            let val = encode_remote_validator(
                                rr.etag.as_deref(),
                                rr.last_modified.as_deref(),
                            );
                            Ok(Some((rr.bytes.to_vec(), val)))
                        }
                        Err(err) => map_io_err(key_owned, err),
                    }
                })
            }
            Self::Virtual(vs) => vs.get_range_with_validator(key, start, end),
        }
    }

    fn get_range_validated<'a>(
        &'a self,
        key: &'a str,
        start: u64,
        end: u64,
        validator: Option<&'a str>,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        match self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            Self::Local { fs, .. } => fs.get_range_validated(key, start, end, validator),
            Self::ByteStore {
                base_uri,
                store,
                caches,
                revision,
                cache_policy,
                ..
            } => {
                let uri = join_uri(base_uri, key);
                let revision = revision.clone();
                let store = store.clone();
                let caches = Arc::clone(caches);
                let validator_owned = validator.map(str::to_string);
                let key_owned = key.to_string();
                let bypass_cache = *cache_policy == AdapterCachePolicy::BypassRangeAndIndex;
                Box::pin(async move {
                    if start >= end {
                        return Ok(Some(Vec::new()));
                    }
                    if bypass_cache {
                        let remote_val =
                            validator_owned.as_deref().and_then(decode_remote_validator);
                        return match store
                            .get_range_validated(
                                &uri,
                                start,
                                end.saturating_sub(start),
                                remote_val.as_ref(),
                            )
                            .await
                        {
                            Ok(rr) => Ok(Some(rr.bytes.to_vec())),
                            Err(err) => map_io_err(key_owned, err),
                        };
                    }
                    let mut res = fetch_ranges_or_invalidate(
                        &store,
                        &caches,
                        &uri,
                        revision.as_deref(),
                        &[(start, end - start)],
                        validator_owned.as_deref(),
                    )
                    .await?;
                    Ok(res.pop().flatten())
                })
            }
            Self::Virtual(vs) => vs.get_range_validated(key, start, end, validator),
        }
    }

    fn size<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<u64>, ZarrError>> {
        match self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            Self::Local { fs, .. } => fs.size(key),
            Self::ByteStore {
                base_uri,
                store,
                caches,
                revision,
                cache_policy,
                ..
            } => {
                let uri = format!("{base_uri}/{}", key.trim_start_matches('/'));
                let full_scope = revision.as_deref().map(ZarrSourceRevision::cache_scope_key);
                let cache_key = scoped_cache_key(&uri, full_scope.as_deref());
                let store = store.clone();
                let caches = Arc::clone(caches);
                let key_owned = key.to_string();
                let bypass_cache = *cache_policy == AdapterCachePolicy::BypassRangeAndIndex;
                Box::pin(async move {
                    if bypass_cache {
                        return match store.get_size(&uri).await {
                            Ok(size) => Ok(size),
                            Err(err) => map_io_err(key_owned, err),
                        };
                    }
                    caches
                        .remote_chunks
                        .get_or_fetch_size(&cache_key, || async {
                            match store.get_size(&uri).await {
                                Ok(size) => Ok(size),
                                Err(err) => map_io_err(key_owned, err),
                            }
                        })
                        .await
                })
            }
            Self::Virtual(vs) => vs.size(key),
        }
    }

    fn get_shard_index_prefix<'a>(
        &'a self,
        key: &'a str,
        index_bytes: u64,
    ) -> BoxFuture<'a, Result<Option<cogzilla_zarr::store::ShardIndexPrefix>, ZarrError>> {
        match self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            Self::Local { fs, .. } => fs.get_shard_index_prefix(key, index_bytes),
            Self::Virtual(vs) => vs.get_shard_index_prefix(key, index_bytes),
            Self::ByteStore {
                base_uri,
                store,
                caches,
                revision,
                ..
            } => Box::pin(async move {
                let uri = join_uri(base_uri, key);
                let validators = &caches.decoded_chunks.prefix_validators;
                let epoch = validators.clear_epoch();
                let response = match store.get_range_validated(&uri, 0, index_bytes, None).await {
                    Ok(rr) => {
                        let validator = encode_remote_validator(
                            rr.etag.as_deref(),
                            rr.last_modified.as_deref(),
                        );
                        // A fresh index must never be checked against an earlier revision's
                        // cached size, even if the origin omitted the Content-Range total.
                        let size = match rr.total_size {
                            Some(n) => Some(n),
                            None => store
                                .get_size(&uri)
                                .await
                                .or_else(|e| map_io_err(key.into(), e))?,
                        };
                        Ok(Some((rr.bytes.to_vec(), size, validator)))
                    }
                    // Native HTTP rejects an ignored Range whose body exceeds the requested
                    // length. Retry as a capped whole-object GET, retaining its own validator.
                    Err(e) if matches!(e.root(), IoError::RangeNotSupported { .. }) => {
                        Ok(self.uncached().get_with_validator(key).await?.map(
                            |(bytes, validator)| {
                                let size = bytes.len() as u64;
                                (bytes, Some(size), validator)
                            },
                        ))
                    }
                    Err(e) => map_io_err(key.into(), e),
                }?;
                // A different request can hit a decoded sibling without reading its index.
                // All raw-cache policies allow decoded hits, so record the revision for each.
                if caches.decoded_chunks.is_enabled() {
                    let token = match &response {
                        Some((_, _, Some(v))) => Bytes::copy_from_slice(v.as_bytes()),
                        Some(_) => Bytes::from_static(b"unvalidated"),
                        None => Bytes::from_static(b"missing"),
                    };
                    validators.put_if_epoch(
                        Arc::from(prefix_validator_key(&uri, revision.as_deref())),
                        token,
                        1,
                        epoch,
                    );
                }
                Ok(response)
            }),
        }
    }

    fn shard_prefix_matches(&self, key: &str, validator: Option<&str>) -> bool {
        match self {
            Self::ByteStore {
                base_uri,
                caches,
                revision,
                ..
            } => {
                let uri = join_uri(base_uri, key);
                caches
                    .decoded_chunks
                    .prefix_validators
                    .get(&prefix_validator_key(&uri, revision.as_deref()))
                    .is_some_and(|token| {
                        token.as_ref() == validator.unwrap_or("unvalidated").as_bytes()
                    })
            }
            Self::Virtual(vs) => vs.shard_prefix_matches(key, validator),
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            Self::Local { .. } => true,
        }
    }

    fn get_suffix_with_size<'a>(
        &'a self,
        key: &'a str,
        suffix_bytes: u64,
    ) -> BoxFuture<'a, Result<Option<(Vec<u8>, u64)>, ZarrError>> {
        Box::pin(async move {
            Ok(self
                .get_suffix_with_size_and_validator(key, suffix_bytes)
                .await?
                .map(|(raw, total_size, _)| (raw, total_size)))
        })
    }

    fn get_suffix_with_size_and_validator<'a>(
        &'a self,
        key: &'a str,
        suffix_bytes: u64,
    ) -> BoxFuture<'a, Result<Option<cogzilla_zarr::store::SuffixWithSizeAndValidator>, ZarrError>>
    {
        match self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            Self::Local { fs, .. } => fs.get_suffix_with_size_and_validator(key, suffix_bytes),
            Self::ByteStore {
                base_uri,
                store,
                caches,
                revision,
                cache_policy,
                ..
            } => {
                let uri = format!("{base_uri}/{}", key.trim_start_matches('/'));
                #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
                let full_scope = revision.as_deref().map(ZarrSourceRevision::cache_scope_key);
                #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
                let cache_key = scoped_suffix_cache_key(&uri, full_scope.as_deref(), suffix_bytes);
                #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
                let size_key = scoped_cache_key(&uri, full_scope.as_deref());
                #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
                let revision = revision.clone();
                let store = store.clone();
                let caches = Arc::clone(caches);
                let key_owned = key.to_string();
                let bypass_cache = *cache_policy == AdapterCachePolicy::BypassRangeAndIndex;
                Box::pin(async move {
                    if bypass_cache {
                        return match fetch_suffix_with_size_retry(
                            &store,
                            &uri,
                            suffix_bytes,
                            suffix_bytes,
                            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
                            None,
                        )
                        .await
                        {
                            Ok(Some(f)) => Ok(Some((f.bytes.to_vec(), f.total_size, f.validator))),
                            Ok(None) => Ok(None),
                            Err(err) => map_io_err(key_owned, err),
                        };
                    }
                    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
                    {
                        Ok(resolve_or_claim_shard_tail_flight(
                            &store,
                            &caches,
                            &uri,
                            key_owned,
                            revision.as_deref(),
                            suffix_bytes,
                            None,
                        )
                        .await?
                        .map(|(tail, _start, total_size, validator)| {
                            // A speculative winner may broadcast a wider tail; slice the exact
                            // trailing `suffix_bytes` footer.
                            let keep = (tail.len() as u64).min(suffix_bytes) as usize;
                            (tail[tail.len() - keep..].to_vec(), total_size, validator)
                        }))
                    }
                    #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
                    caches
                        .shard_indexes
                        .get_or_fetch_with_validator(&cache_key, || async {
                            let size_epoch = caches.remote_chunks.size_clear_epoch();
                            match store.get_suffix(&uri, suffix_bytes).await {
                                Ok(Some(rr)) => {
                                    if let Some(total_size) = rr.total_size {
                                        caches.remote_chunks.record_size_if_epoch(
                                            &size_key,
                                            Some(total_size),
                                            size_epoch,
                                        );
                                        let val = encode_remote_validator(
                                            rr.etag.as_deref(),
                                            rr.last_modified.as_deref(),
                                        );
                                        return Ok(Some((rr.bytes, total_size, val)));
                                    }
                                }
                                Ok(None) => {}
                                Err(err) => return map_io_err(key_owned.clone(), err),
                            }
                            let Some(total_size) = caches
                                .remote_chunks
                                .get_or_fetch_size(&size_key, || async {
                                    match store.get_size(&uri).await {
                                        Ok(sz) => Ok(sz),
                                        Err(err) => map_io_err(key_owned.clone(), err),
                                    }
                                })
                                .await?
                            else {
                                return Ok(None);
                            };
                            let start = total_size.saturating_sub(suffix_bytes);
                            match store
                                .get_range_validated(
                                    &uri,
                                    start,
                                    total_size.saturating_sub(start),
                                    None,
                                )
                                .await
                            {
                                Ok(rr) => {
                                    let val = encode_remote_validator(
                                        rr.etag.as_deref(),
                                        rr.last_modified.as_deref(),
                                    );
                                    Ok(Some((rr.bytes, total_size, val)))
                                }
                                Err(err) => map_io_err(key_owned, err),
                            }
                        })
                        .await
                })
            }
            Self::Virtual(vs) => vs.get_suffix_with_size_and_validator(key, suffix_bytes),
        }
    }

    fn get_shard_index_tail<'a>(
        &'a self,
        key: &'a str,
        index_bytes: u64,
        demanded_chunks: usize,
        total_inner_chunks: usize,
        uncompressed_shard_bytes: u64,
    ) -> BoxFuture<'a, Result<Option<cogzilla_zarr::ShardIndexTail>, ZarrError>> {
        match self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            Self::Local { fs, .. } => fs.get_shard_index_tail(
                key,
                index_bytes,
                demanded_chunks,
                total_inner_chunks,
                uncompressed_shard_bytes,
            ),
            Self::ByteStore {
                #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
                base_uri,
                #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
                store,
                #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
                caches,
                #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
                revision,
                ..
            } => {
                #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
                let (uri, revision, store, caches) = (
                    format!("{base_uri}/{}", key.trim_start_matches('/')),
                    revision.clone(),
                    store.clone(),
                    Arc::clone(caches),
                );
                let key_owned = key.to_string();
                Box::pin(async move {
                    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
                    {
                        Ok(resolve_or_claim_shard_tail_flight(
                            &store,
                            &caches,
                            &uri,
                            key_owned,
                            revision.as_deref(),
                            index_bytes,
                            Some(SpeculativeTailParams {
                                demanded_chunks,
                                total_inner_chunks,
                                uncompressed_shard_bytes,
                            }),
                        )
                        .await?
                        .map(|(bytes, start, total_size, validator)| {
                            cogzilla_zarr::ShardIndexTail {
                                raw: bytes.to_vec(),
                                start,
                                total_size,
                                validator,
                            }
                        }))
                    }

                    #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
                    {
                        let Some((raw, total_size, validator)) = self
                            .get_suffix_with_size_and_validator(&key_owned, index_bytes)
                            .await?
                        else {
                            return Ok(None);
                        };
                        let start = total_size.saturating_sub(raw.len() as u64);
                        Ok(Some(cogzilla_zarr::ShardIndexTail {
                            raw,
                            start,
                            total_size,
                            validator,
                        }))
                    }
                })
            }
            Self::Virtual(vs) => vs.get_shard_index_tail(
                key,
                index_bytes,
                demanded_chunks,
                total_inner_chunks,
                uncompressed_shard_bytes,
            ),
        }
    }

    fn get_ranges_for_key<'a>(
        &'a self,
        key: &'a str,
        ranges: &'a [(u64, u64)],
    ) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, ZarrError>> {
        self.get_ranges_for_key_validated(key, ranges, None)
    }

    fn get_ranges_for_key_validated<'a>(
        &'a self,
        key: &'a str,
        ranges: &'a [(u64, u64)],
        validator: Option<&'a str>,
    ) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, ZarrError>> {
        match self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            Self::Local { fs, .. } => fs.get_ranges_for_key_validated(key, ranges, validator),
            Self::ByteStore {
                base_uri,
                store,
                caches,
                revision,
                cache_policy,
                ..
            } => {
                let uri = join_uri(base_uri, key);
                let store = store.clone();
                let caches = Arc::clone(caches);
                let revision = revision.clone();
                let validator_owned = validator.map(str::to_string);
                let bypass_cache = *cache_policy == AdapterCachePolicy::BypassRangeAndIndex;
                Box::pin(async move {
                    if bypass_cache {
                        if ranges.is_empty() {
                            return Ok(Vec::new());
                        }
                        let remote_val =
                            validator_owned.as_deref().and_then(decode_remote_validator);
                        let mut out: Vec<Option<Vec<u8>>> = vec![None; ranges.len()];
                        let mut reqs: Vec<(usize, u64, u64)> = Vec::new();
                        for (idx, &(start, len)) in ranges.iter().enumerate() {
                            if len == 0 {
                                out[idx] = Some(Vec::new());
                                continue;
                            }
                            if start.checked_add(len).is_none() {
                                return Err(byte_range_overflow_err(&uri, start, len));
                            }
                            reqs.push((idx, start, len));
                        }
                        if reqs.is_empty() {
                            return Ok(out);
                        }
                        let fetch_reqs: Vec<(u64, u64)> =
                            reqs.iter().map(|&(_, s, l)| (s, l)).collect();
                        return match fetch_ranges_validated(
                            &store,
                            &uri,
                            &fetch_reqs,
                            remote_val.as_ref(),
                        )
                        .await
                        {
                            Ok(fetched) => {
                                for ((idx, _, _), data) in reqs.into_iter().zip(fetched) {
                                    out[idx] = Some(data.to_vec());
                                }
                                Ok(out)
                            }
                            Err(err) => map_range_fetch_err(&uri, true, ranges.len(), err),
                        };
                    }
                    fetch_ranges_or_invalidate(
                        &store,
                        &caches,
                        &uri,
                        revision.as_deref(),
                        ranges,
                        validator_owned.as_deref(),
                    )
                    .await
                })
            }
            Self::Virtual(vs) => vs.get_ranges_for_key_validated(key, ranges, validator),
        }
    }

    fn list_dir<'a>(
        &'a self,
        prefix: &'a str,
    ) -> BoxFuture<'a, Result<Option<Vec<String>>, ZarrError>> {
        match self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            Self::Local { fs, .. } => fs.list_dir(prefix),
            Self::ByteStore { .. } => Box::pin(async { Ok(None) }),
            Self::Virtual(vs) => vs.list_dir(prefix),
        }
    }

    fn list_prefix_objects<'a>(
        &'a self,
        prefix: &'a str,
        max_keys: usize,
    ) -> BoxFuture<'a, Result<Option<Vec<String>>, ZarrError>> {
        match self {
            Self::Virtual(s) => s.list_prefix_objects(prefix, max_keys),
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            Self::Local { fs, .. } => fs.list_prefix_objects(prefix, max_keys),
            Self::ByteStore {
                base_uri, store, ..
            } => {
                let p = prefix.trim_start_matches('/');
                let uri_prefix = if p.is_empty() {
                    format!("{base_uri}/")
                } else {
                    format!("{base_uri}/{p}")
                };
                let store = store.clone();
                Box::pin(async move {
                    match store.list_prefix(&uri_prefix, max_keys).await {
                        Ok(list) => Ok(Some(list)),
                        Err(IoError::Unsupported(d)) => {
                            Err(ZarrError::UnsupportedOperation { detail: d })
                        }
                        Err(e) => map_io_err(cogzilla_io::redact_http_url(&uri_prefix), e),
                    }
                })
            }
        }
    }

    fn virtual_resolver(&self) -> Option<&dyn cogzilla_zarr::VirtualChunkResolver> {
        match self {
            Self::Virtual(vs) => vs.virtual_resolver(),
            _ => None,
        }
    }

    fn is_remote_store(&self) -> bool {
        matches!(
            self,
            Self::ByteStore {
                is_remote: true,
                ..
            }
        )
    }

    fn has_remote_origin(&self) -> bool {
        match self {
            Self::Virtual(vs) => vs.has_remote_origin(),
            _ => self.is_remote_store(),
        }
    }

    fn check_external_uri(&self, uri: &str) -> Result<(), ZarrError> {
        if self.has_remote_origin() && cogzilla_zarr::is_local_or_non_remote_uri(uri) {
            return Err(ZarrError::Forbidden(cogzilla_io::redact_http_url(uri)));
        }
        if cogzilla_io::check_uri_allowed(uri).is_err() {
            return Err(ZarrError::Forbidden(cogzilla_io::redact_http_url(uri)));
        }
        if let Self::Virtual(vs) = self {
            vs.check_external_uri(uri)?;
        }
        Ok(())
    }

    fn get_external_with_validator<'a>(
        &'a self,
        uri: &'a str,
        request: ExternalRead,
    ) -> BoxFuture<'a, Result<Option<ExternalResponse>, ZarrError>> {
        Box::pin(async move {
            self.check_external_uri(uri)?;
            let store = match self {
                #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
                Self::Local { fs, store, .. } => {
                    if !is_remote_zarr_uri(uri) {
                        return fs.get_external_with_validator(uri, request).await;
                    }
                    store
                }
                Self::ByteStore { store, .. } => store,
                Self::Virtual(vs) => return vs.get_external_with_validator(uri, request).await,
            };
            // Icechunk checksums are raw origin ETags. Read the target directly,
            // without joining the repository root or consulting a byte-only cache.
            let response = match request {
                ExternalRead::Whole { max_bytes } => {
                    return match store.get_object_conditional(uri, max_bytes, None).await {
                        Ok(cogzilla_io::ConditionalBytes::Modified { bytes, validator }) => {
                            let total = bytes.len() as u64;
                            Ok(Some(external_response(
                                bytes,
                                Some(total),
                                validator.unwrap_or_default(),
                            )))
                        }
                        Ok(cogzilla_io::ConditionalBytes::NotModified) => {
                            Err(ZarrError::UpstreamError {
                                key: cogzilla_io::redact_http_url(uri),
                                detail: "304 Not Modified for an unconditional read".into(),
                            })
                        }
                        Err(err) => map_io_err_external(uri.to_string(), err),
                    };
                }
                ExternalRead::Range { offset, len } => store.get_range(uri, offset, len).await,
                ExternalRead::Suffix(n) => match store.get_suffix(uri, n).await {
                    Ok(Some(response)) => Ok(response),
                    Ok(None) => {
                        return Err(ZarrError::UnsupportedOperation {
                            detail: "external suffix read unavailable".into(),
                        });
                    }
                    Err(err) => Err(err),
                },
            };
            match response {
                Ok(r) => Ok(Some(external_response(
                    r.bytes,
                    r.total_size,
                    RemoteValidator {
                        etag: r.etag,
                        last_modified: r.last_modified,
                    },
                ))),
                Err(err) => map_io_err_external(uri.to_string(), err),
            }
        })
    }

    fn get_external_ranges<'a>(
        &'a self,
        uri: &'a str,
        ranges: &'a [(u64, u64)],
    ) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, ZarrError>> {
        match self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            Self::Local {
                fs, store, caches, ..
            } => {
                let store = store.clone();
                let caches = Arc::clone(caches);
                Box::pin(async move {
                    self.check_external_uri(uri)?;
                    if is_remote_zarr_uri(uri) {
                        store_get_ranges(&store, &caches, uri, None, ranges, false).await
                    } else {
                        fs.get_external_ranges(uri, ranges).await
                    }
                })
            }
            Self::ByteStore {
                store,
                caches,
                revision,
                ..
            } => {
                let store = store.clone();
                let caches = Arc::clone(caches);
                let revision = revision.clone();
                Box::pin(async move {
                    self.check_external_uri(uri)?;
                    store_get_ranges(&store, &caches, uri, revision.as_deref(), ranges, false).await
                })
            }
            Self::Virtual(vs) => vs.get_external_ranges(uri, ranges),
        }
    }

    fn get_external_suffix_with_size<'a>(
        &'a self,
        uri: &'a str,
        n: u64,
    ) -> BoxFuture<'a, Result<Option<cogzilla_zarr::store::SuffixWithSize>, ZarrError>> {
        Box::pin(async move {
            self.check_external_uri(uri)?;
            if n > cogzilla_zarr::MAX_DECODED_CHUNK_BYTES as u64 {
                return Err(ZarrError::ChunkTooLarge {
                    chunk_key: uri.to_string(),
                    bytes: usize::try_from(n).unwrap_or(usize::MAX),
                    cap: cogzilla_zarr::MAX_DECODED_CHUNK_BYTES,
                });
            }
            let store = match self {
                #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
                Self::Local { fs, store, .. } => {
                    if !is_remote_zarr_uri(uri) {
                        return fs.get_external_suffix_with_size(uri, n).await;
                    }
                    store
                }
                Self::ByteStore { store, .. } => store,
                Self::Virtual(vs) => return vs.get_external_suffix_with_size(uri, n).await,
            };
            if n == 0 {
                return match store.get_size(uri).await {
                    Ok(size) => Ok(size.map(|size| (Vec::new(), size))),
                    Err(e) => map_io_err(uri.into(), e),
                };
            }
            match fetch_suffix_with_size_retry(
                store,
                uri,
                n,
                n,
                #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
                None,
            )
            .await
            {
                Ok(tail) => Ok(tail.map(|f| (f.bytes.to_vec(), f.total_size))),
                Err(e) => map_io_err(uri.into(), e),
            }
        })
    }

    fn get_external_object<'a>(
        &'a self,
        uri: &'a str,
        max_bytes: usize,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        match self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            Self::Local {
                fs, store, caches, ..
            } => {
                let store = store.clone();
                let caches = Arc::clone(caches);
                Box::pin(async move {
                    self.check_external_uri(uri)?;
                    if is_remote_zarr_uri(uri) {
                        store_get_object(&store, &caches, uri, None, max_bytes).await
                    } else {
                        fs.get_external_object(uri, max_bytes).await
                    }
                })
            }
            Self::ByteStore {
                store,
                caches,
                revision,
                ..
            } => {
                let store = store.clone();
                let caches = Arc::clone(caches);
                let revision = revision.clone();
                Box::pin(async move {
                    self.check_external_uri(uri)?;
                    store_get_object(&store, &caches, uri, revision.as_deref(), max_bytes).await
                })
            }
            Self::Virtual(vs) => vs.get_external_object(uri, max_bytes),
        }
    }
}
