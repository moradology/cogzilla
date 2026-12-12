use super::*;

pub(super) fn join_uri(base_uri: &str, key: &str) -> String {
    format!("{base_uri}/{}", key.trim_start_matches('/'))
}

/// Build `TileByteReq`s from `(offset, len)` ranges, rejecting `u64` overflow and `len > u32::MAX`.
fn tile_byte_reqs(uri: &str, ranges: &[(u64, u64)]) -> Result<Vec<TileByteReq>, IoError> {
    ranges
        .iter()
        .enumerate()
        .map(|(slot, &(offset, len))| {
            if offset.checked_add(len).is_none() {
                return Err(IoError::InvalidUri(format!(
                    "byte range {offset}+{len} overflows u64 for {}",
                    cogzilla_io::redact_http_url(uri)
                )));
            }
            let len32 = u32::try_from(len).map_err(|_| IoError::ResponseTooLarge {
                limit: usize::try_from(u32::MAX).unwrap_or(usize::MAX),
                actual: Some(len),
            })?;
            Ok(TileByteReq {
                slot,
                offset,
                len: len32,
            })
        })
        .collect()
}

pub(super) async fn fetch_ranges_validated<S: ByteStore>(
    store: &S,
    uri: &str,
    ranges: &[(u64, u64)],
    validator: Option<&RemoteValidator>,
) -> Result<Vec<Bytes>, IoError> {
    let reqs = tile_byte_reqs(uri, ranges)?;
    store.get_ranges_validated(uri, &reqs, 16, validator).await
}

fn fill_range_slots(out: &mut [Option<Vec<u8>>], slots: &[usize], raw: Vec<u8>) {
    if let Some((&last, rest)) = slots.split_last() {
        for &s in rest {
            out[s] = Some(raw.clone());
        }
        out[last] = Some(raw);
    }
}

pub(super) fn byte_range_overflow_err(uri: &str, start: u64, len: u64) -> ZarrError {
    ZarrError::Codec {
        codec: "byte_range".into(),
        chunk_key: cogzilla_io::redact_http_url(uri),
        detail: format!("byte range {start}+{len} overflows u64"),
    }
}

/// True when `err` is a cooperative cancellation of the calling request.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub(super) fn is_cancelled_io_err(err: &IoError) -> bool {
    matches!(
        err.root(),
        IoError::Work(cogzilla_rt::WorkError::Cancelled)
    )
}

pub(super) fn map_range_fetch_err(
    uri: &str,
    allow_not_found: bool,
    len: usize,
    err: IoError,
) -> Result<Vec<Option<Vec<u8>>>, ZarrError> {
    let redacted = cogzilla_io::redact_http_url(uri);
    let mapped = if allow_not_found {
        map_io_err::<Vec<u8>>(redacted, err)
    } else {
        map_io_err_external::<Vec<u8>>(redacted, err)
    };
    match mapped {
        Ok(None) => Ok(vec![None; len]),
        Err(e) => Err(e),
        Ok(Some(_)) => unreachable!(),
    }
}

pub(super) async fn fetch_ranges_or_invalidate<S: ByteStore>(
    store: &S,
    caches: &ZarrCaches,
    uri: &str,
    revision: Option<&ZarrSourceRevision>,
    ranges: &[(u64, u64)],
    validator: Option<&str>,
) -> Result<Vec<Option<Vec<u8>>>, ZarrError> {
    match store_get_ranges_validated(store, caches, uri, revision, ranges, true, validator).await {
        Ok(out) => Ok(out),
        Err(err @ ZarrError::SourceChanged { .. }) => {
            caches.shard_indexes.remove_uri(uri);
            let full_scope = revision.map(ZarrSourceRevision::cache_scope_key);
            let size_key = scoped_cache_key(uri, full_scope.as_deref());
            caches.remote_chunks.remove_size(&size_key);
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            {
                let whole_key = scoped_whole_shard_cache_key(uri, revision, validator);
                caches.remote_chunks.remove(&whole_key);
            }
            Err(err)
        }
        Err(err) => Err(err),
    }
}

pub(super) async fn store_get_ranges<S: ByteStore>(
    store: &S,
    caches: &ZarrCaches,
    uri: &str,
    revision: Option<&ZarrSourceRevision>,
    ranges: &[(u64, u64)],
    allow_not_found: bool,
) -> Result<Vec<Option<Vec<u8>>>, ZarrError> {
    store_get_ranges_validated(store, caches, uri, revision, ranges, allow_not_found, None).await
}

async fn store_get_ranges_validated<S: ByteStore>(
    store: &S,
    caches: &ZarrCaches,
    uri: &str,
    revision: Option<&ZarrSourceRevision>,
    ranges: &[(u64, u64)],
    allow_not_found: bool,
    validator: Option<&str>,
) -> Result<Vec<Option<Vec<u8>>>, ZarrError> {
    if ranges.is_empty() {
        return Ok(Vec::new());
    }
    let remote_val = validator.and_then(decode_remote_validator);
    let combined_scope = combine_cache_scope(revision, validator);
    let cache_scope = combined_scope.as_deref();
    let mut out: Vec<Option<Vec<u8>>> = vec![None; ranges.len()];

    // Deduplicate exact non-empty (start, len) ranges while preserving caller output slots.
    let mut unique_ranges: Vec<(u64, u64, Arc<str>, Vec<usize>)> = Vec::with_capacity(ranges.len());
    let mut range_to_unique: rustc_hash::FxHashMap<(u64, u64), usize> =
        rustc_hash::FxHashMap::with_capacity_and_hasher(ranges.len(), Default::default());
    for (idx, &(start, len)) in ranges.iter().enumerate() {
        if len == 0 {
            out[idx] = Some(Vec::new());
            continue;
        }
        let end = start
            .checked_add(len)
            .ok_or_else(|| byte_range_overflow_err(uri, start, len))?;
        if let Some(&u_idx) = range_to_unique.get(&(start, len)) {
            unique_ranges[u_idx].3.push(idx);
        } else {
            let u_idx = unique_ranges.len();
            range_to_unique.insert((start, len), u_idx);
            let cache_key: Arc<str> =
                Arc::from(scoped_range_cache_key(uri, cache_scope, start, end));
            unique_ranges.push((start, len, cache_key, vec![idx]));
        }
    }

    if unique_ranges.is_empty() {
        return Ok(out);
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    {
        use crate::zarr::cache::RangeClaim;
        let stripe_key = scoped_cache_key(uri, cache_scope);
        let mut pending: Vec<usize> = (0..unique_ranges.len()).collect();

        while !pending.is_empty() {
            let keys: Vec<Arc<str>> = pending
                .iter()
                .map(|&u| Arc::clone(&unique_ranges[u].2))
                .collect();
            let claims = caches.remote_chunks.claim_many(&stripe_key, &keys);

            let mut owned = Vec::new();
            let mut followers = Vec::new();

            for (&u_idx, claim) in pending.iter().zip(claims) {
                match claim {
                    RangeClaim::Hit(bytes) => {
                        fill_range_slots(&mut out, &unique_ranges[u_idx].3, bytes.to_vec());
                    }
                    RangeClaim::Owner(flight) => owned.push((u_idx, flight)),
                    RangeClaim::Follower(rx) => followers.push((u_idx, rx)),
                }
            }

            // Submit ALL newly owned misses in ONE coalesced batch BEFORE awaiting followers.
            if !owned.is_empty() {
                let reqs: Vec<(u64, u64)> = owned
                    .iter()
                    .map(|(u, _)| (unique_ranges[*u].0, unique_ranges[*u].1))
                    .collect();
                match fetch_ranges_validated(store, uri, &reqs, remote_val.as_ref()).await
                {
                    Ok(fetched) => {
                        if fetched.len() != owned.len() {
                            let err = Arc::new(IoError::Fs(std::io::Error::new(
                                std::io::ErrorKind::UnexpectedEof,
                                format!(
                                    "get_ranges returned {} items for {} requested ranges",
                                    fetched.len(),
                                    owned.len()
                                ),
                            )));
                            for (_, flight) in owned {
                                flight.finish_err(Arc::clone(&err));
                            }
                            return Err(ZarrError::Io {
                                key: cogzilla_io::redact_http_url(uri),
                                message: err.to_string(),
                            });
                        }
                        for ((u_idx, flight), data) in owned.into_iter().zip(fetched) {
                            let expected_len = unique_ranges[u_idx].1;
                            if data.len() as u64 != expected_len {
                                let err = Arc::new(IoError::Fs(std::io::Error::new(
                                    std::io::ErrorKind::UnexpectedEof,
                                    format!(
                                        "range response length mismatch: got {} bytes, expected {expected_len}",
                                        data.len()
                                    ),
                                )));
                                flight.finish_err(Arc::clone(&err));
                                return Err(ZarrError::Io {
                                    key: cogzilla_io::redact_http_url(uri),
                                    message: err.to_string(),
                                });
                            }
                            // Retention boundary: create one tight Bytes allocation so caching a
                            // child slice never pins a multi-MiB coalesced span response in RAM.
                            let compact = Bytes::copy_from_slice(&data);
                            let raw = compact.to_vec();
                            flight.finish_ok(compact);
                            fill_range_slots(&mut out, &unique_ranges[u_idx].3, raw);
                        }
                    }
                    Err(err) => {
                        if allow_not_found && is_not_found_io_err(&err) {
                            for (_, flight) in owned {
                                flight.finish_missing();
                            }
                            // Leave these slots as None so callers distinguish missing objects.
                        } else if is_cancelled_io_err(&err) {
                            // Cancellation is private to this caller: drop the guards
                            // unpublished so healthy followers re-claim and retry.
                            drop(owned);
                            return map_range_fetch_err(uri, allow_not_found, ranges.len(), err);
                        } else {
                            let shared_err = Arc::new(err);
                            for (_, flight) in owned {
                                flight.finish_err(Arc::clone(&shared_err));
                            }
                            return map_range_fetch_err(
                                uri,
                                allow_not_found,
                                ranges.len(),
                                IoError::Shared(shared_err),
                            );
                        }
                    }
                }
            }

            // Await any joined follower flights; if an owner was cancelled before publishing,
            // re-queue those ranges for another claim pass.
            let mut retry = Vec::new();
            for (u_idx, rx) in followers {
                match wait_for_publication(rx).await {
                    Some(Ok(Some(bytes))) => {
                        fill_range_slots(&mut out, &unique_ranges[u_idx].3, bytes.to_vec());
                    }
                    Some(Ok(None)) => {
                        if !allow_not_found {
                            return Err(ZarrError::UpstreamError {
                                key: cogzilla_io::redact_http_url(uri),
                                detail: "HTTP 404 Not Found".to_string(),
                            });
                        }
                        // Missing object/range — leave slots as None.
                    }
                    Some(Err(shared_err)) => {
                        return map_range_fetch_err(
                            uri,
                            allow_not_found,
                            ranges.len(),
                            IoError::Shared(shared_err),
                        );
                    }
                    None => {
                        // Owner was dropped/cancelled before publishing: re-claim cleanly.
                        retry.push(u_idx);
                    }
                }
            }

            pending = retry;
        }
        Ok(out)
    }

    #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
    {
        let mut misses: Vec<usize> = Vec::new();
        for (u_idx, (_, _, cache_key, slots)) in unique_ranges.iter().enumerate() {
            if let Some(hit) = caches.remote_chunks.get(cache_key) {
                fill_range_slots(&mut out, slots, hit.to_vec());
            } else {
                misses.push(u_idx);
            }
        }
        if !misses.is_empty() {
            let remote_epoch = caches.remote_chunks.clear_epoch();
            let reqs: Vec<(u64, u64)> = misses
                .iter()
                .map(|&u| (unique_ranges[u].0, unique_ranges[u].1))
                .collect();
            match fetch_ranges_validated(store, uri, &reqs, remote_val.as_ref()).await
            {
                Ok(fetched) => {
                    for (u_idx, data) in misses.into_iter().zip(fetched) {
                        let compact = Bytes::copy_from_slice(&data);
                        let raw = compact.to_vec();
                        caches.remote_chunks.put_if_epoch(
                            Arc::clone(&unique_ranges[u_idx].2),
                            compact,
                            remote_epoch,
                        );
                        fill_range_slots(&mut out, &unique_ranges[u_idx].3, raw);
                    }
                }
                Err(err) => {
                    return map_range_fetch_err(uri, allow_not_found, ranges.len(), err);
                }
            }
        }
        Ok(out)
    }
}

pub(super) async fn store_get_object<S: ByteStore>(
    store: &S,
    caches: &ZarrCaches,
    uri: &str,
    revision: Option<&ZarrSourceRevision>,
    max_bytes: usize,
) -> Result<Option<Vec<u8>>, ZarrError> {
    let scope = revision.map(ZarrSourceRevision::cache_scope_key);
    let cache_key = scoped_cache_key(uri, scope.as_deref());
    caches
        .remote_chunks
        .get_or_fetch(&cache_key, || async {
            match store.get_bytes_capped(uri, max_bytes).await {
                Ok(bytes) => Ok(Some(bytes)),
                Err(err) => map_io_err_external(cogzilla_io::redact_http_url(uri), err),
            }
        })
        .await
}
