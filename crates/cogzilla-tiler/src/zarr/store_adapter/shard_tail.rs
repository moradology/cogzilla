use super::*;

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub(super) const SPECULATIVE_MAX_BYTES: u64 = 256 * 1024;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub(super) const SPECULATIVE_INFLIGHT_BUDGET: u64 = 1024 * 1024;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
const SMALL_UNCOMPRESSED_SHARD_CAP: u64 = 2 * 1024 * 1024;

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[derive(Clone, Copy)]
pub(super) struct SpeculativeTailParams {
    pub(super) demanded_chunks: usize,
    pub(super) total_inner_chunks: usize,
    pub(super) uncompressed_shard_bytes: u64,
}

pub(super) fn is_not_found_io_err(err: &IoError) -> bool {
    matches!(err.root(), IoError::HttpStatus { status: 404, .. })
        || matches!(err.root(), IoError::Fs(e) if e.kind() == std::io::ErrorKind::NotFound)
}

/// Await a singleflight publication. Inspects the current watch value before awaiting;
/// published `Ok(None)` and `Err` both complete the call, and only channel closure without
/// publication returns `None` so the caller restarts election.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub(super) async fn wait_for_publication<T: Clone>(
    mut rx: tokio::sync::watch::Receiver<Option<T>>,
) -> Option<T> {
    loop {
        if let Some(res) = rx.borrow().clone() {
            return Some(res);
        }
        if rx.changed().await.is_err() {
            return rx.borrow().clone();
        }
    }
}

/// Pack `(total_size, start, validator, tail_bytes)` as one revision-owned record so speculative
/// tails can never be paired with a different revision's validator (#1703).
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
fn pack_speculative_tail(
    tail: &[u8],
    start: u64,
    total_size: u64,
    validator: Option<&str>,
) -> Bytes {
    let val_bytes = validator.map(str::as_bytes);
    let val_len_u32 = val_bytes
        .and_then(|b| u32::try_from(b.len()).ok())
        .filter(|&n| n < u32::MAX);
    let extra = val_len_u32.map_or(0, |n| n as usize);
    let mut packed = Vec::with_capacity(20 + extra + tail.len());
    packed.extend_from_slice(&total_size.to_le_bytes());
    packed.extend_from_slice(&start.to_le_bytes());
    match (val_bytes, val_len_u32) {
        (Some(vb), Some(n)) => {
            packed.extend_from_slice(&n.to_le_bytes());
            packed.extend_from_slice(vb);
        }
        _ => packed.extend_from_slice(&u32::MAX.to_le_bytes()),
    }
    packed.extend_from_slice(tail);
    Bytes::from(packed)
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
fn cached_speculative_tail(
    caches: &ZarrCaches,
    uri: &str,
    revision: Option<&ZarrSourceRevision>,
    index_bytes: u64,
    expected_total_size: u64,
    expected_validator: Option<&str>,
) -> Option<(Bytes, u64, Option<String>)> {
    let packed = caches
        .remote_chunks
        .get(&scoped_whole_shard_cache_key(
            uri,
            revision,
            expected_validator,
        ))?;
    if packed.len() < 20 {
        return None;
    }
    let rec_total = u64::from_le_bytes(packed[0..8].try_into().ok()?);
    let start = u64::from_le_bytes(packed[8..16].try_into().ok()?);
    let val_tag = u32::from_le_bytes(packed[16..20].try_into().ok()?);
    let (rec_validator, payload_offset) = if val_tag == u32::MAX {
        (None, 20usize)
    } else {
        let vlen = usize::try_from(val_tag).ok()?;
        let vend = 20usize.checked_add(vlen)?;
        if vend > packed.len() {
            return None;
        }
        let vstr = std::str::from_utf8(&packed[20..vend]).ok()?;
        (Some(vstr.to_string()), vend)
    };
    if rec_total != expected_total_size || rec_validator.as_deref() != expected_validator {
        return None;
    }
    let payload = packed.slice(payload_offset..);
    if start.checked_add(payload.len() as u64) == Some(rec_total)
        && (payload.len() as u64) >= index_bytes
    {
        Some((payload, start, rec_validator))
    } else {
        None
    }
}

pub(super) struct SuffixFetch {
    pub(super) bytes: Bytes,
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    pub(super) start: u64,
    pub(super) total_size: u64,
    pub(super) validator: Option<String>,
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    pub(super) from_suffix: bool,
}

/// Fetch the trailing bytes of `uri` via one suffix GET of `probe_bytes`, falling back to fresh
/// `size + range` for `index_bytes` when suffix ranges are unsupported or omit `total_size`.
/// Retries once on `total_size`/length disagreement; a second disagreement returns
/// `IoError::SourceChanged`.
pub(super) async fn fetch_suffix_with_size_retry<S: ZarrByteStore>(
    store: &S,
    uri: &str,
    probe_bytes: u64,
    index_bytes: u64,
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    credit: Option<crate::zarr::cache::SpeculativeCreditGuard<'_>>,
) -> Result<Option<SuffixFetch>, IoError> {
    let suffix_res = {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        let _credit = credit;
        store.zarr_fetch_suffix_with_meta(uri, probe_bytes).await
    };
    match suffix_res {
        Ok(Some(rr)) => {
            if let Some(total_size) = rr.total_size {
                #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
                let start = total_size.saturating_sub(rr.bytes.len() as u64);
                let validator =
                    encode_remote_validator(rr.etag.as_deref(), rr.last_modified.as_deref());
                return Ok(Some(SuffixFetch {
                    bytes: rr.bytes,
                    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
                    start,
                    total_size,
                    validator,
                    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
                    from_suffix: true,
                }));
            }
        }
        Ok(None) => {}
        Err(err) if is_not_found_io_err(&err) => return Ok(None),
        Err(err) => return Err(err),
    }
    for attempt in 0..2 {
        let total_size = match store.zarr_fetch_size(uri).await {
            Ok(Some(sz)) => sz,
            Ok(None) => return Ok(None),
            Err(err) if is_not_found_io_err(&err) => return Ok(None),
            Err(err) => return Err(err),
        };
        let start = total_size.saturating_sub(index_bytes);
        let expected_len = total_size.saturating_sub(start);
        let rr = match store
            .zarr_fetch_range_with_meta(uri, start, total_size, None)
            .await
        {
            Ok(rr) => rr,
            Err(err) if is_not_found_io_err(&err) => return Ok(None),
            Err(err) => return Err(err),
        };
        let total_ok = rr.total_size.is_none_or(|actual| actual == total_size);
        let len_ok = rr.bytes.len() as u64 == expected_len;
        if !total_ok || !len_ok {
            if attempt == 0 {
                continue;
            }
            return Err(IoError::SourceChanged {
                url: uri.to_string(),
            });
        }
        let validator = encode_remote_validator(rr.etag.as_deref(), rr.last_modified.as_deref());
        return Ok(Some(SuffixFetch {
            bytes: rr.bytes,
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            start,
            total_size,
            validator,
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            from_suffix: false,
        }));
    }
    Err(IoError::SourceChanged {
        url: uri.to_string(),
    })
}

/// Keep using a shard index from before the last TTL expiry if its shard has not changed since.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
async fn renew_shard_index<S: ZarrByteStore>(
    store: &S,
    caches: &ZarrCaches,
    uri: &str,
    index_key: &Arc<str>,
    generation: u64,
    flight: &crate::zarr::cache::OwnedTailFlight<'_>,
) {
    if caches
        .shard_indexes
        .get_confirmed(index_key, generation)
        .is_some()
    {
        return;
    }
    if let Some((index, total_size, token)) = caches.shard_indexes.get_with_validator(index_key)
        && let Some(validator) = strong_validator(token.as_deref())
        && store.zarr_is_unchanged(uri, &validator).await
    {
        flight.put_index_if_fresh(Arc::clone(index_key), index, total_size, token);
    }
}

/// Unified singleflight election, TTL-generation renewal, speculative tail probing, and
/// `size+range` fallback shared by `get_suffix_with_size_and_validator` and
/// `get_shard_index_tail` (#1628, #1966).
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub(super) async fn resolve_or_claim_shard_tail_flight<S: ZarrByteStore>(
    store: &S,
    caches: &ZarrCaches,
    uri: &str,
    key_owned: String,
    revision: Option<&ZarrSourceRevision>,
    index_bytes: u64,
    speculative: Option<SpeculativeTailParams>,
) -> Result<Option<(Bytes, u64, u64, Option<String>)>, ZarrError> {
    use crate::zarr::cache::{TailClaim, TailFlightOutcome};

    let full_scope = revision.map(ZarrSourceRevision::cache_scope_key);
    let root_scope = revision.map(ZarrSourceRevision::root_scope_key);
    let generation = revision.map_or(0, ZarrSourceRevision::data_generation_u64);
    let size_key = scoped_cache_key(uri, full_scope.as_deref());
    let canonical_key: Arc<str> =
        Arc::from(scoped_suffix_cache_key(uri, full_scope.as_deref(), index_bytes));
    let index_key: Arc<str> =
        Arc::from(scoped_suffix_cache_key(uri, root_scope.as_deref(), index_bytes));

    let resolve_confirmed = |footer: Bytes, total_size: u64, validator: Option<String>| {
        if speculative.is_some()
            && let Some((tail, start, tail_val)) = cached_speculative_tail(
                caches,
                uri,
                revision,
                index_bytes,
                total_size,
                validator.as_deref(),
            )
        {
            return (tail, start, total_size, tail_val);
        }
        let start = total_size.saturating_sub(footer.len() as u64);
        (footer, start, total_size, validator)
    };

    loop {
        if let Some((footer, total_size, validator)) =
            caches.shard_indexes.get_confirmed(&index_key, generation)
        {
            return Ok(Some(resolve_confirmed(footer, total_size, validator)));
        }

        match caches.shard_indexes.claim_tail_flight(&canonical_key) {
            TailClaim::Owner(flight) => {
                let flight = flight.confirming(generation);
                let remote_epoch = caches.remote_chunks.clear_epoch();
                let size_epoch = caches.remote_chunks.size_clear_epoch();
                renew_shard_index(store, caches, uri, &index_key, generation, &flight).await;

                let outcome: TailFlightOutcome = if let Some((footer, total_size, validator)) =
                    caches.shard_indexes.get_confirmed(&index_key, generation)
                {
                    Ok(Some(resolve_confirmed(footer, total_size, validator)))
                } else {
                    let (probe_bytes, credit, array_size_hint_key) = if let Some(spec) = speculative
                    {
                        let hint_key = uri
                            .rsplit_once("/c/")
                            .or_else(|| uri.rsplit_once('/'))
                            .map(|(prefix, _)| {
                                let base = format!("{prefix}/#shard_size_hint");
                                scoped_cache_key(&base, root_scope.as_deref())
                            });
                        let known_or_hint_sz =
                            caches.remote_chunks.cached_size(&size_key).or_else(|| {
                                hint_key
                                    .as_deref()
                                    .and_then(|k| caches.remote_chunks.cached_size(k))
                            });
                        let desired_probe = if let Some(known_sz) = known_or_hint_sz {
                            if known_sz <= SPECULATIVE_MAX_BYTES {
                                known_sz.max(index_bytes)
                            } else {
                                index_bytes
                            }
                        } else if (spec.uncompressed_shard_bytes <= SMALL_UNCOMPRESSED_SHARD_CAP
                            && spec.demanded_chunks >= 1)
                            || (spec.demanded_chunks >= 4
                                && spec.total_inner_chunks > 0
                                && spec.demanded_chunks.saturating_mul(4)
                                    >= spec.total_inner_chunks)
                        {
                            SPECULATIVE_MAX_BYTES.saturating_add(index_bytes)
                        } else {
                            index_bytes
                        };
                        let extra = desired_probe.saturating_sub(index_bytes);
                        let credit = (extra > 0)
                            .then(|| {
                                caches
                                    .shard_indexes
                                    .try_reserve_speculative(extra, SPECULATIVE_INFLIGHT_BUDGET)
                            })
                            .flatten();
                        let probe_bytes = if credit.is_some() {
                            desired_probe
                        } else {
                            index_bytes
                        };
                        (probe_bytes, credit, hint_key)
                    } else {
                        (index_bytes, None, None)
                    };

                    match fetch_suffix_with_size_retry(store, uri, probe_bytes, index_bytes, credit)
                        .await
                    {
                        Ok(Some(SuffixFetch {
                            bytes,
                            start,
                            total_size,
                            validator,
                            from_suffix,
                        })) => {
                            if flight.is_fresh() {
                                caches.remote_chunks.record_size_if_epoch(
                                    &size_key,
                                    Some(total_size),
                                    size_epoch,
                                );
                                if from_suffix
                                    && let Some(ref hint_key) = array_size_hint_key
                                {
                                    caches.remote_chunks.record_size_if_epoch(
                                        hint_key,
                                        Some(total_size),
                                        size_epoch,
                                    );
                                }
                                // Write packed speculative record BEFORE the footer so concurrent
                                // readers hitting shard_indexes immediately see the matching tail.
                                if (bytes.len() as u64) > index_bytes
                                    && (bytes.len() as u64)
                                        <= SPECULATIVE_MAX_BYTES.saturating_add(index_bytes)
                                {
                                    let packed = pack_speculative_tail(
                                        &bytes,
                                        start,
                                        total_size,
                                        validator.as_deref(),
                                    );
                                    caches.remote_chunks.put_if_epoch(
                                        Arc::from(scoped_whole_shard_cache_key(
                                            uri,
                                            revision,
                                            validator.as_deref(),
                                        )),
                                        packed,
                                        remote_epoch,
                                    );
                                }
                                // Copy only the complete compact footer into durable shard_indexes
                                // so it never pins a wider speculative payload buffer or caches a
                                // transiently truncated shard.
                                if (bytes.len() as u64) >= index_bytes {
                                    let footer_start = bytes.len() - index_bytes as usize;
                                    let compact_footer =
                                        Bytes::copy_from_slice(&bytes[footer_start..]);
                                    flight.put_index_if_fresh(
                                        Arc::clone(&index_key),
                                        compact_footer,
                                        total_size,
                                        validator.clone(),
                                    );
                                }
                            }
                            Ok(Some((bytes, start, total_size, validator)))
                        }
                        Ok(None) => Ok(None),
                        Err(err) => Err(Arc::new(err)),
                    }
                };

                if let Err(shared) = &outcome
                    && is_cancelled_io_err(shared)
                {
                    // Cancellation is private to this caller: drop the flight unpublished
                    // so healthy followers restart the election.
                    drop(flight);
                    return map_io_err(key_owned, IoError::Shared(Arc::clone(shared)));
                }
                flight.finish(outcome.clone());
                return match outcome {
                    Ok(val) => Ok(val),
                    Err(shared) => map_io_err(key_owned, IoError::Shared(shared)),
                };
            }
            TailClaim::Follower(rx) => match wait_for_publication(rx).await {
                Some(Ok(val)) => return Ok(val),
                Some(Err(shared)) => return map_io_err(key_owned, IoError::Shared(shared)),
                // Owner cancelled before completing: restart election.
                None => continue,
            },
        }
    }
}
