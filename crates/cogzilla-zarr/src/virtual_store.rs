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
use crate::store::{
    BoxFuture, RangeWithValidator, ShardIndexTail, SuffixWithSize, SuffixWithSizeAndValidator,
    ZarrStore,
};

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
                    match store.get_resolved_store_key(&k).await {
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

/// Resolved target for single-key [`ZarrStore`] reads through a virtual wrapper.
///
/// Extends [`ChunkLocation`] with [`Self::StoreByteRange`] so stores that pack logical chunks
/// into slices of backing-store keys (such as Icechunk native chunks under `chunks/{id}`) share
/// the same offset-translated range, suffix, shard-tail, and batched-range logic as external
/// virtual chunks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChunkTarget {
    /// Normal key in the backing store.
    StoreKey(String),
    /// Byte slice `[offset .. offset + length)` inside an immutable backing-store key (such as
    /// content-addressed Icechunk `chunks/{id}` objects). Read helpers treat the slice as
    /// immutable when omitting validator capture on `get_range_with_validator` / suffix reads.
    StoreByteRange {
        key: String,
        offset: u64,
        length: u64,
    },
    /// Inline bytes embedded directly inside a manifest.
    Inline(Vec<u8>),
    /// Byte slice `[offset .. offset + length)` inside an external URI.
    ExternalByteRange {
        uri: Arc<str>,
        offset: u64,
        length: u64,
    },
    /// Entire external object.
    ExternalWholeObject { uri: Arc<str> },
}

impl From<ChunkLocation> for ChunkTarget {
    fn from(loc: ChunkLocation) -> Self {
        match loc {
            ChunkLocation::StoreKey(k) => Self::StoreKey(k),
            ChunkLocation::Inline(b) => Self::Inline(b),
            ChunkLocation::ByteRange {
                uri,
                offset,
                length,
            } => Self::ExternalByteRange {
                uri,
                offset,
                length,
            },
            ChunkLocation::WholeObject { uri } => Self::ExternalWholeObject { uri },
        }
    }
}

fn translate_slice_range(
    logical_key: &str,
    base_offset: u64,
    slice_len: u64,
    start: u64,
    end: u64,
) -> Result<(u64, u64), ZarrError> {
    if base_offset.checked_add(slice_len).is_none() {
        return Err(ZarrError::Codec {
            codec: "byte_range".into(),
            chunk_key: logical_key.to_string(),
            detail: format!("virtual byte range {base_offset}+{slice_len} overflows u64"),
        });
    }
    if start > end || end > slice_len {
        return Err(ZarrError::Io {
            key: logical_key.to_string(),
            message: format!("range {start}..{end} out of bounds for len {slice_len}"),
        });
    }
    let req_len = end - start;
    if req_len > MAX_DECODED_CHUNK_BYTES as u64 {
        return Err(ZarrError::ChunkTooLarge {
            chunk_key: logical_key.to_string(),
            bytes: usize::try_from(req_len).unwrap_or(usize::MAX),
            cap: MAX_DECODED_CHUNK_BYTES,
        });
    }
    let abs_start = base_offset + start;
    let abs_end = base_offset + end;
    Ok((abs_start, abs_end))
}

fn translate_slice_ranges(
    logical_key: &str,
    base_offset: u64,
    slice_len: u64,
    ranges: &[(u64, u64)],
) -> Result<Vec<(u64, u64)>, ZarrError> {
    let mut out = Vec::with_capacity(ranges.len());
    for &(rel_off, len) in ranges {
        let rel_end = rel_off.checked_add(len).ok_or_else(|| ZarrError::Io {
            key: logical_key.to_string(),
            message: format!("range {rel_off}+{len} overflows u64"),
        })?;
        let (abs_start, _) =
            translate_slice_range(logical_key, base_offset, slice_len, rel_off, rel_end)?;
        out.push((abs_start, len));
    }
    Ok(out)
}

fn slice_inline(logical_key: &str, bytes: &[u8], start: u64, end: u64) -> Result<Vec<u8>, ZarrError> {
    let len = bytes.len() as u64;
    if start > end || end > len {
        return Err(ZarrError::Io {
            key: logical_key.to_string(),
            message: format!("range {start}..{end} out of bounds for len {len}"),
        });
    }
    Ok(bytes[start as usize..end as usize].to_vec())
}

fn slice_inline_ranges(
    logical_key: &str,
    bytes: &[u8],
    ranges: &[(u64, u64)],
) -> Result<Vec<Option<Vec<u8>>>, ZarrError> {
    let mut out = Vec::with_capacity(ranges.len());
    for &(off, len) in ranges {
        let end = off.checked_add(len).ok_or_else(|| ZarrError::Io {
            key: logical_key.to_string(),
            message: format!("range {off}+{len} overflows u64"),
        })?;
        out.push(Some(slice_inline(logical_key, bytes, off, end)?));
    }
    Ok(out)
}

fn validate_range_batch_payloads(
    logical_key: &str,
    target: &str,
    expected_len: usize,
    payloads: Vec<Option<Vec<u8>>>,
) -> Result<Vec<Option<Vec<u8>>>, ZarrError> {
    if payloads.len() != expected_len {
        return Err(ZarrError::Io {
            key: target.to_string(),
            message: format!(
                "external range fetch returned {} items, expected {expected_len}",
                payloads.len()
            ),
        });
    }
    let mut out = Vec::with_capacity(expected_len);
    for payload_opt in payloads {
        match payload_opt {
            Some(bytes) => out.push(Some(bytes)),
            None => return Err(virtual_target_error(logical_key, target, None)),
        }
    }
    Ok(out)
}

async fn fetch_single_external_range(
    outer: &dyn ZarrStore,
    logical_key: &str,
    uri: &str,
    abs_start: u64,
    req_len: u64,
) -> Result<Vec<u8>, ZarrError> {
    outer.check_external_uri(uri)?;
    if req_len > MAX_DECODED_CHUNK_BYTES as u64 {
        return Err(ZarrError::ChunkTooLarge {
            chunk_key: logical_key.to_string(),
            bytes: usize::try_from(req_len).unwrap_or(usize::MAX),
            cap: MAX_DECODED_CHUNK_BYTES,
        });
    }
    if abs_start.checked_add(req_len).is_none() {
        return Err(ZarrError::Codec {
            codec: "byte_range".into(),
            chunk_key: logical_key.to_string(),
            detail: format!("virtual byte range {abs_start}+{req_len} overflows u64"),
        });
    }
    if req_len == 0 {
        return Ok(Vec::new());
    }
    let payloads = outer
        .get_external_ranges(uri, &[(abs_start, req_len)])
        .await
        .map_err(|err| virtual_target_error(logical_key, uri, Some(err)))?;
    let mut validated = validate_range_batch_payloads(logical_key, uri, 1, payloads)?;
    Ok(validated.pop().flatten().unwrap_or_default())
}

/// Validate `(offset, len)` range spans for `u64` overflow when a key is absent.
pub fn check_ranges_overflow(logical_key: &str, ranges: &[(u64, u64)]) -> Result<(), ZarrError> {
    for &(offset, len) in ranges {
        if offset.checked_add(len).is_none() {
            return Err(ZarrError::Io {
                key: logical_key.to_string(),
                message: format!("range {offset}+{len} overflows u64"),
            });
        }
    }
    Ok(())
}

/// Shared [`ZarrStore::get`] implementation for a resolved [`ChunkTarget`].
pub async fn fetch_target_get(
    outer: &dyn ZarrStore,
    inner: &dyn ZarrStore,
    logical_key: &str,
    target: ChunkTarget,
) -> Result<Option<Vec<u8>>, ZarrError> {
    match target {
        ChunkTarget::Inline(bytes) => Ok(Some(bytes)),
        ChunkTarget::StoreKey(k) => inner.get(&k).await,
        ChunkTarget::StoreByteRange {
            key,
            offset,
            length,
        } => {
            let (abs_start, abs_end) =
                translate_slice_range(logical_key, offset, length, 0, length)?;
            if length == 0 {
                return Ok(Some(Vec::new()));
            }
            match inner.get_range(&key, abs_start, abs_end).await {
                Ok(Some(raw)) => Ok(Some(raw)),
                Ok(None) => Err(virtual_target_error(logical_key, &key, None)),
                Err(err) => Err(virtual_target_error(logical_key, &key, Some(err))),
            }
        }
        ChunkTarget::ExternalWholeObject { uri } => {
            outer.check_external_uri(&uri)?;
            match outer.get_external_object(&uri, MAX_DECODED_CHUNK_BYTES).await {
                Ok(Some(raw)) => Ok(Some(raw)),
                Ok(None) => Err(virtual_target_error(logical_key, &uri, None)),
                Err(err) => Err(virtual_target_error(logical_key, &uri, Some(err))),
            }
        }
        ChunkTarget::ExternalByteRange {
            uri,
            offset,
            length,
        } => {
            let (abs_start, _) = translate_slice_range(logical_key, offset, length, 0, length)?;
            Ok(Some(
                fetch_single_external_range(outer, logical_key, &uri, abs_start, length).await?,
            ))
        }
    }
}

/// Shared [`ZarrStore::size`] implementation for a resolved [`ChunkTarget`].
pub async fn fetch_target_size(
    outer: &dyn ZarrStore,
    inner: &dyn ZarrStore,
    logical_key: &str,
    target: ChunkTarget,
) -> Result<Option<u64>, ZarrError> {
    match target {
        ChunkTarget::Inline(bytes) => Ok(Some(bytes.len() as u64)),
        ChunkTarget::StoreKey(k) => inner.size(&k).await,
        ChunkTarget::StoreByteRange { offset, length, .. } => {
            if offset.checked_add(length).is_none() {
                return Err(ZarrError::Codec {
                    codec: "byte_range".into(),
                    chunk_key: logical_key.to_string(),
                    detail: format!("virtual byte range {offset}+{length} overflows u64"),
                });
            }
            Ok(Some(length))
        }
        ChunkTarget::ExternalByteRange {
            uri,
            offset,
            length,
        } => {
            outer.check_external_uri(&uri)?;
            if offset.checked_add(length).is_none() {
                return Err(ZarrError::Codec {
                    codec: "byte_range".into(),
                    chunk_key: logical_key.to_string(),
                    detail: format!("virtual byte range {offset}+{length} overflows u64"),
                });
            }
            Ok(Some(length))
        }
        ChunkTarget::ExternalWholeObject { uri } => fetch_target_get(
            outer,
            inner,
            logical_key,
            ChunkTarget::ExternalWholeObject { uri },
        )
        .await
        .map(|opt| opt.map(|b| b.len() as u64)),
    }
}

/// Shared [`ZarrStore::get_range`] implementation for a resolved [`ChunkTarget`].
pub async fn fetch_target_range(
    outer: &dyn ZarrStore,
    inner: &dyn ZarrStore,
    logical_key: &str,
    target: ChunkTarget,
    start: u64,
    end: u64,
) -> Result<Option<Vec<u8>>, ZarrError> {
    match target {
        ChunkTarget::Inline(bytes) => Ok(Some(slice_inline(logical_key, &bytes, start, end)?)),
        ChunkTarget::StoreKey(k) => inner.get_range(&k, start, end).await,
        ChunkTarget::StoreByteRange {
            key,
            offset,
            length,
        } => {
            let (abs_start, abs_end) =
                translate_slice_range(logical_key, offset, length, start, end)?;
            if abs_start == abs_end {
                return Ok(Some(Vec::new()));
            }
            match inner.get_range(&key, abs_start, abs_end).await {
                Ok(Some(raw)) => Ok(Some(raw)),
                Ok(None) => Err(virtual_target_error(logical_key, &key, None)),
                Err(err) => Err(virtual_target_error(logical_key, &key, Some(err))),
            }
        }
        ChunkTarget::ExternalByteRange {
            uri,
            offset,
            length,
        } => {
            let (abs_start, abs_end) =
                translate_slice_range(logical_key, offset, length, start, end)?;
            Ok(Some(
                fetch_single_external_range(
                    outer,
                    logical_key,
                    &uri,
                    abs_start,
                    abs_end - abs_start,
                )
                .await?,
            ))
        }
        ChunkTarget::ExternalWholeObject { uri } => {
            if start > end {
                return Err(ZarrError::Io {
                    key: logical_key.to_string(),
                    message: format!("invalid byte range {start}..{end}"),
                });
            }
            let req_len = end - start;
            if req_len > MAX_DECODED_CHUNK_BYTES as u64 {
                return Err(ZarrError::ChunkTooLarge {
                    chunk_key: logical_key.to_string(),
                    bytes: usize::try_from(req_len).unwrap_or(usize::MAX),
                    cap: MAX_DECODED_CHUNK_BYTES,
                });
            }
            let Some(all) = fetch_target_get(
                outer,
                inner,
                logical_key,
                ChunkTarget::ExternalWholeObject { uri },
            )
            .await?
            else {
                return Ok(None);
            };
            Ok(Some(slice_inline(logical_key, &all, start, end)?))
        }
    }
}

/// Shared [`ZarrStore::get_range_with_validator`] implementation for a resolved [`ChunkTarget`].
pub async fn fetch_target_range_with_validator(
    outer: &dyn ZarrStore,
    inner: &dyn ZarrStore,
    logical_key: &str,
    target: ChunkTarget,
    start: u64,
    end: u64,
) -> Result<Option<RangeWithValidator>, ZarrError> {
    match target {
        ChunkTarget::StoreKey(k) => inner.get_range_with_validator(&k, start, end).await,
        other => Ok(fetch_target_range(outer, inner, logical_key, other, start, end)
            .await?
            .map(|b| (b, None))),
    }
}

/// Shared [`ZarrStore::get_range_validated`] implementation for a resolved [`ChunkTarget`].
pub async fn fetch_target_range_validated(
    outer: &dyn ZarrStore,
    inner: &dyn ZarrStore,
    logical_key: &str,
    target: ChunkTarget,
    start: u64,
    end: u64,
    validator: Option<&str>,
) -> Result<Option<Vec<u8>>, ZarrError> {
    match target {
        ChunkTarget::StoreKey(k) => inner.get_range_validated(&k, start, end, validator).await,
        ChunkTarget::StoreByteRange {
            key,
            offset,
            length,
        } => {
            let (abs_start, abs_end) =
                translate_slice_range(logical_key, offset, length, start, end)?;
            match inner
                .get_range_validated(&key, abs_start, abs_end, validator)
                .await
            {
                Ok(Some(raw)) => Ok(Some(raw)),
                Ok(None) => Err(virtual_target_error(logical_key, &key, None)),
                Err(err) => Err(virtual_target_error(logical_key, &key, Some(err))),
            }
        }
        other => fetch_target_range(outer, inner, logical_key, other, start, end).await,
    }
}

/// Shared [`ZarrStore::get_suffix_with_size`] implementation for a resolved [`ChunkTarget`].
pub async fn fetch_target_suffix_with_size(
    outer: &dyn ZarrStore,
    inner: &dyn ZarrStore,
    logical_key: &str,
    target: ChunkTarget,
    suffix_bytes: u64,
) -> Result<Option<SuffixWithSize>, ZarrError> {
    match target {
        ChunkTarget::StoreKey(k) => inner.get_suffix_with_size(&k, suffix_bytes).await,
        ChunkTarget::Inline(bytes) => {
            let total = bytes.len() as u64;
            let start = total.saturating_sub(suffix_bytes) as usize;
            Ok(Some((bytes[start..].to_vec(), total)))
        }
        ChunkTarget::StoreByteRange { length, .. }
        | ChunkTarget::ExternalByteRange { length, .. } => {
            let rel_start = length.saturating_sub(suffix_bytes);
            let raw =
                fetch_target_range(outer, inner, logical_key, target, rel_start, length).await?;
            Ok(raw.map(|b| (b, length)))
        }
        ChunkTarget::ExternalWholeObject { uri } => {
            let Some(all) = fetch_target_get(
                outer,
                inner,
                logical_key,
                ChunkTarget::ExternalWholeObject { uri },
            )
            .await?
            else {
                return Ok(None);
            };
            let total = all.len() as u64;
            let start = total.saturating_sub(suffix_bytes) as usize;
            Ok(Some((all[start..].to_vec(), total)))
        }
    }
}

/// Shared [`ZarrStore::get_suffix_with_size_and_validator`] implementation for a resolved
/// [`ChunkTarget`].
pub async fn fetch_target_suffix_with_size_and_validator(
    outer: &dyn ZarrStore,
    inner: &dyn ZarrStore,
    logical_key: &str,
    target: ChunkTarget,
    suffix_bytes: u64,
) -> Result<Option<SuffixWithSizeAndValidator>, ZarrError> {
    match target {
        ChunkTarget::StoreKey(k) => {
            inner
                .get_suffix_with_size_and_validator(&k, suffix_bytes)
                .await
        }
        other => Ok(
            fetch_target_suffix_with_size(outer, inner, logical_key, other, suffix_bytes)
                .await?
                .map(|(raw, total)| (raw, total, None)),
        ),
    }
}

/// Shared [`ZarrStore::get_shard_index_tail`] implementation for a resolved [`ChunkTarget`].
#[allow(clippy::too_many_arguments)]
pub async fn fetch_target_shard_index_tail(
    outer: &dyn ZarrStore,
    inner: &dyn ZarrStore,
    logical_key: &str,
    target: ChunkTarget,
    index_bytes: u64,
    demanded_chunks: usize,
    total_inner_chunks: usize,
    uncompressed_shard_bytes: u64,
) -> Result<Option<ShardIndexTail>, ZarrError> {
    match target {
        ChunkTarget::StoreKey(k) => {
            inner
                .get_shard_index_tail(
                    &k,
                    index_bytes,
                    demanded_chunks,
                    total_inner_chunks,
                    uncompressed_shard_bytes,
                )
                .await
        }
        other => {
            let Some((raw, total_size, validator)) = fetch_target_suffix_with_size_and_validator(
                outer,
                inner,
                logical_key,
                other,
                index_bytes,
            )
            .await?
            else {
                return Ok(None);
            };
            let start = total_size.saturating_sub(raw.len() as u64);
            Ok(Some(ShardIndexTail {
                raw,
                start,
                total_size,
                validator,
            }))
        }
    }
}

/// Shared [`ZarrStore::get_ranges_for_key`] implementation for a resolved [`ChunkTarget`].
pub async fn fetch_target_ranges_for_key(
    outer: &dyn ZarrStore,
    inner: &dyn ZarrStore,
    logical_key: &str,
    target: ChunkTarget,
    ranges: &[(u64, u64)],
) -> Result<Vec<Option<Vec<u8>>>, ZarrError> {
    match target {
        ChunkTarget::StoreKey(k) => inner.get_ranges_for_key(&k, ranges).await,
        ChunkTarget::Inline(bytes) => slice_inline_ranges(logical_key, &bytes, ranges),
        ChunkTarget::StoreByteRange {
            key,
            offset,
            length,
        } => {
            if ranges.is_empty() {
                return Ok(Vec::new());
            }
            let translated = translate_slice_ranges(logical_key, offset, length, ranges)?;
            let payloads = inner
                .get_ranges_for_key(&key, &translated)
                .await
                .map_err(|err| virtual_target_error(logical_key, &key, Some(err)))?;
            validate_range_batch_payloads(logical_key, &key, ranges.len(), payloads)
        }
        ChunkTarget::ExternalByteRange {
            uri,
            offset,
            length,
        } => {
            outer.check_external_uri(&uri)?;
            if ranges.is_empty() {
                return Ok(Vec::new());
            }
            let translated = translate_slice_ranges(logical_key, offset, length, ranges)?;
            let payloads = outer
                .get_external_ranges(&uri, &translated)
                .await
                .map_err(|err| virtual_target_error(logical_key, &uri, Some(err)))?;
            validate_range_batch_payloads(logical_key, &uri, ranges.len(), payloads)
        }
        ChunkTarget::ExternalWholeObject { uri } => {
            outer.check_external_uri(&uri)?;
            if ranges.is_empty() {
                return Ok(Vec::new());
            }
            for &(off, len) in ranges {
                if len > MAX_DECODED_CHUNK_BYTES as u64 {
                    return Err(ZarrError::ChunkTooLarge {
                        chunk_key: logical_key.to_string(),
                        bytes: usize::try_from(len).unwrap_or(usize::MAX),
                        cap: MAX_DECODED_CHUNK_BYTES,
                    });
                }
                if off.checked_add(len).is_none() {
                    return Err(ZarrError::Io {
                        key: logical_key.to_string(),
                        message: format!("range {off}+{len} overflows u64"),
                    });
                }
            }
            let Some(all) = fetch_target_get(
                outer,
                inner,
                logical_key,
                ChunkTarget::ExternalWholeObject { uri },
            )
            .await?
            else {
                return Ok(vec![None; ranges.len()]);
            };
            slice_inline_ranges(logical_key, &all, ranges)
        }
    }
}

/// Shared [`ZarrStore::get_ranges_for_key_validated`] implementation for a resolved
/// [`ChunkTarget`].
pub async fn fetch_target_ranges_for_key_validated(
    outer: &dyn ZarrStore,
    inner: &dyn ZarrStore,
    logical_key: &str,
    target: ChunkTarget,
    ranges: &[(u64, u64)],
    validator: Option<&str>,
) -> Result<Vec<Option<Vec<u8>>>, ZarrError> {
    match target {
        ChunkTarget::StoreKey(k) => {
            inner
                .get_ranges_for_key_validated(&k, ranges, validator)
                .await
        }
        ChunkTarget::StoreByteRange {
            key,
            offset,
            length,
        } => {
            if ranges.is_empty() {
                return Ok(Vec::new());
            }
            let translated = translate_slice_ranges(logical_key, offset, length, ranges)?;
            let payloads = inner
                .get_ranges_for_key_validated(&key, &translated, validator)
                .await
                .map_err(|err| virtual_target_error(logical_key, &key, Some(err)))?;
            validate_range_batch_payloads(logical_key, &key, ranges.len(), payloads)
        }
        other => fetch_target_ranges_for_key(outer, inner, logical_key, other, ranges).await,
    }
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

/// Implement the 10 resolved-read [`ZarrStore`] methods by delegating to a private
/// `self.prepare_read(key)` hook returning `(&dyn ZarrStore, &str, impl Future<Output = Result<Option<ChunkTarget>, ZarrError>>)`.
#[doc(hidden)]
#[macro_export]
macro_rules! impl_resolved_reads {
    () => {
        fn get<'a>(
            &'a self,
            key: &'a str,
        ) -> $crate::hierarchy::BoxFuture<'a, Result<Option<Vec<u8>>, $crate::ZarrError>> {
            let (backing, logical_key, target_fut) = self.prepare_read(key);
            Box::pin(async move {
                let Some(target) = target_fut.await? else {
                    return Ok(None);
                };
                $crate::virtual_store::fetch_target_get(self, backing, logical_key, target).await
            })
        }

        fn get_range<'a>(
            &'a self,
            key: &'a str,
            start: u64,
            end: u64,
        ) -> $crate::hierarchy::BoxFuture<'a, Result<Option<Vec<u8>>, $crate::ZarrError>> {
            let (backing, logical_key, target_fut) = self.prepare_read(key);
            Box::pin(async move {
                let Some(target) = target_fut.await? else {
                    return Ok(None);
                };
                $crate::virtual_store::fetch_target_range(
                    self,
                    backing,
                    logical_key,
                    target,
                    start,
                    end,
                )
                .await
            })
        }

        fn get_range_with_validator<'a>(
            &'a self,
            key: &'a str,
            start: u64,
            end: u64,
        ) -> $crate::hierarchy::BoxFuture<
            'a,
            Result<Option<$crate::store::RangeWithValidator>, $crate::ZarrError>,
        > {
            let (backing, logical_key, target_fut) = self.prepare_read(key);
            Box::pin(async move {
                let Some(target) = target_fut.await? else {
                    return Ok(None);
                };
                $crate::virtual_store::fetch_target_range_with_validator(
                    self,
                    backing,
                    logical_key,
                    target,
                    start,
                    end,
                )
                .await
            })
        }

        fn get_range_validated<'a>(
            &'a self,
            key: &'a str,
            start: u64,
            end: u64,
            validator: Option<&'a str>,
        ) -> $crate::hierarchy::BoxFuture<'a, Result<Option<Vec<u8>>, $crate::ZarrError>> {
            let (backing, logical_key, target_fut) = self.prepare_read(key);
            Box::pin(async move {
                let Some(target) = target_fut.await? else {
                    return Ok(None);
                };
                $crate::virtual_store::fetch_target_range_validated(
                    self,
                    backing,
                    logical_key,
                    target,
                    start,
                    end,
                    validator,
                )
                .await
            })
        }

        fn size<'a>(
            &'a self,
            key: &'a str,
        ) -> $crate::hierarchy::BoxFuture<'a, Result<Option<u64>, $crate::ZarrError>> {
            let (backing, logical_key, target_fut) = self.prepare_read(key);
            Box::pin(async move {
                let Some(target) = target_fut.await? else {
                    return Ok(None);
                };
                $crate::virtual_store::fetch_target_size(self, backing, logical_key, target).await
            })
        }

        fn get_suffix_with_size<'a>(
            &'a self,
            key: &'a str,
            suffix_bytes: u64,
        ) -> $crate::hierarchy::BoxFuture<
            'a,
            Result<Option<$crate::store::SuffixWithSize>, $crate::ZarrError>,
        > {
            let (backing, logical_key, target_fut) = self.prepare_read(key);
            Box::pin(async move {
                let Some(target) = target_fut.await? else {
                    return Ok(None);
                };
                $crate::virtual_store::fetch_target_suffix_with_size(
                    self,
                    backing,
                    logical_key,
                    target,
                    suffix_bytes,
                )
                .await
            })
        }

        fn get_suffix_with_size_and_validator<'a>(
            &'a self,
            key: &'a str,
            suffix_bytes: u64,
        ) -> $crate::hierarchy::BoxFuture<
            'a,
            Result<Option<$crate::store::SuffixWithSizeAndValidator>, $crate::ZarrError>,
        > {
            let (backing, logical_key, target_fut) = self.prepare_read(key);
            Box::pin(async move {
                let Some(target) = target_fut.await? else {
                    return Ok(None);
                };
                $crate::virtual_store::fetch_target_suffix_with_size_and_validator(
                    self,
                    backing,
                    logical_key,
                    target,
                    suffix_bytes,
                )
                .await
            })
        }

        fn get_shard_index_tail<'a>(
            &'a self,
            key: &'a str,
            index_bytes: u64,
            demanded_chunks: usize,
            total_inner_chunks: usize,
            uncompressed_shard_bytes: u64,
        ) -> $crate::hierarchy::BoxFuture<
            'a,
            Result<Option<$crate::store::ShardIndexTail>, $crate::ZarrError>,
        > {
            let (backing, logical_key, target_fut) = self.prepare_read(key);
            Box::pin(async move {
                let Some(target) = target_fut.await? else {
                    return Ok(None);
                };
                $crate::virtual_store::fetch_target_shard_index_tail(
                    self,
                    backing,
                    logical_key,
                    target,
                    index_bytes,
                    demanded_chunks,
                    total_inner_chunks,
                    uncompressed_shard_bytes,
                )
                .await
            })
        }

        fn get_ranges_for_key<'a>(
            &'a self,
            key: &'a str,
            ranges: &'a [(u64, u64)],
        ) -> $crate::hierarchy::BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, $crate::ZarrError>> {
            let (backing, logical_key, target_fut) = self.prepare_read(key);
            Box::pin(async move {
                let Some(target) = target_fut.await? else {
                    $crate::virtual_store::check_ranges_overflow(logical_key, ranges)?;
                    return Ok(vec![None; ranges.len()]);
                };
                $crate::virtual_store::fetch_target_ranges_for_key(
                    self,
                    backing,
                    logical_key,
                    target,
                    ranges,
                )
                .await
            })
        }

        fn get_ranges_for_key_validated<'a>(
            &'a self,
            key: &'a str,
            ranges: &'a [(u64, u64)],
            validator: Option<&'a str>,
        ) -> $crate::hierarchy::BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, $crate::ZarrError>> {
            let (backing, logical_key, target_fut) = self.prepare_read(key);
            Box::pin(async move {
                let Some(target) = target_fut.await? else {
                    $crate::virtual_store::check_ranges_overflow(logical_key, ranges)?;
                    return Ok(vec![None; ranges.len()]);
                };
                $crate::virtual_store::fetch_target_ranges_for_key_validated(
                    self,
                    backing,
                    logical_key,
                    target,
                    ranges,
                    validator,
                )
                .await
            })
        }
    };
}

impl<S: ZarrStore, R: VirtualChunkResolver> VirtualZarrStore<S, R> {
    fn prepare_read<'a>(
        &'a self,
        key: &'a str,
    ) -> (
        &'a dyn ZarrStore,
        &'a str,
        impl std::future::Future<Output = Result<Option<ChunkTarget>, ZarrError>> + 'a,
    ) {
        (
            &self.inner,
            key,
            async move {
                match self.resolver.resolve_chunk(key).await? {
                    Some(loc) => Ok(Some(ChunkTarget::from(loc))),
                    None => Ok(Some(ChunkTarget::StoreKey(key.to_string()))),
                }
            },
        )
    }
}

/// Delegate orthogonal [`ZarrStore`] pass-through capability groups (`decoded_cache`,
/// `resolved_key`, `listing`, `external_io`) to an inner store field.
#[doc(hidden)]
#[macro_export]
macro_rules! impl_store_forwarding {
    ($field:ident; $($group:ident),+ $(,)?) => {
        $($crate::impl_store_forwarding!(@group $field; $group);)+
    };
    (@group $field:ident; decoded_cache) => {
        fn has_decoded_chunk_cache(&self) -> bool { self.$field.has_decoded_chunk_cache() }
        fn decoded_chunk_token(&self) -> $crate::DecodedChunkToken { self.$field.decoded_chunk_token() }
        fn get_decoded_chunk_at(
            &self,
            key: &str,
            token: $crate::DecodedChunkToken,
        ) -> Option<std::sync::Arc<$crate::ValidatedChunkEntry>> {
            self.$field.get_decoded_chunk_at(key, token)
        }
        fn put_decoded_chunk_at(
            &self,
            key: &str,
            token: $crate::DecodedChunkToken,
            entry: std::sync::Arc<$crate::ValidatedChunkEntry>,
        ) {
            self.$field.put_decoded_chunk_at(key, token, entry);
        }
    };
    (@group $field:ident; resolved_key) => {
        fn get_resolved_store_key<'a>(
            &'a self,
            key: &'a str,
        ) -> $crate::BoxFuture<'a, Result<Option<Vec<u8>>, $crate::ZarrError>> {
            self.$field.get(key)
        }
    };
    (@group $field:ident; listing) => {
        fn list_dir<'a>(
            &'a self,
            prefix: &'a str,
        ) -> $crate::BoxFuture<'a, Result<Option<Vec<String>>, $crate::ZarrError>> {
            self.$field.list_dir(prefix)
        }
        fn list_prefix_objects<'a>(
            &'a self,
            prefix: &'a str,
            max_keys: usize,
        ) -> $crate::BoxFuture<'a, Result<Option<Vec<String>>, $crate::ZarrError>> {
            self.$field.list_prefix_objects(prefix, max_keys)
        }
    };
    (@group $field:ident; external_io) => {
        fn is_remote_store(&self) -> bool { self.$field.is_remote_store() }
        fn check_external_uri(&self, uri: &str) -> Result<(), $crate::ZarrError> {
            self.$field.check_external_uri(uri)
        }
        fn get_external_ranges<'a>(
            &'a self,
            uri: &'a str,
            ranges: &'a [(u64, u64)],
        ) -> $crate::BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, $crate::ZarrError>> {
            self.$field.get_external_ranges(uri, ranges)
        }
        fn get_external_object<'a>(
            &'a self,
            uri: &'a str,
            max_bytes: usize,
        ) -> $crate::BoxFuture<'a, Result<Option<Vec<u8>>, $crate::ZarrError>> {
            self.$field.get_external_object(uri, max_bytes)
        }
    };
}

impl<S: ZarrStore, R: VirtualChunkResolver> ZarrStore for VirtualZarrStore<S, R> {
    crate::impl_store_forwarding!(inner; decoded_cache, resolved_key, listing);
    crate::impl_resolved_reads!();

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
        map.insert("arr/c/0/2".into(), ChunkLocation::Inline(inline_shard.clone()));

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
        let native_tail =
            run_async(vstore.get_shard_index_tail("arr/c/0/1", index_bytes, 1, 2, 16))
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
        let inline_tail =
            run_async(vstore.get_shard_index_tail("arr/c/0/2", index_bytes, 1, 2, 16))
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
        let decoded_inner =
            run_async(read_sharded_inner_chunk(&kc, "arr", &meta, &scfg, &idx_cache, &[0, 0]))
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
        map.insert("B".into(), ChunkLocation::Inline(b"inline-decoy-at-B".to_vec()));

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
        assert_eq!(backing.range_with_validator_calls.load(Ordering::Relaxed), 0);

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
                    let fetched = self.inner.get_external_object(&uri_owned, max_bytes).await?;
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
        let c0 = run_async(read_sharded_inner_chunk(&kc, "arr", &meta, &scfg, &idx_cache, &[0, 0]))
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
        let c1 = run_async(read_sharded_inner_chunk(&kc, "arr", &meta, &scfg, &idx_cache, &[0, 1]))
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
}
