use super::OpenedCog;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use crate::backend::CogSource;
use crate::backend::IoError;
use crate::byte_store::ByteStore;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use cogzilla_tiff::parse_cog_sparse;
use cogzilla_tiff::{CogIndex, SparseParseResult, TiffError, parse_cog_sparse_batch};

pub const INITIAL_HEADER_FETCH_BYTES: u64 = 128 * 1024;

/// Reuse the strip when the first remote read already contains the whole object.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub(super) fn prefetched_single_strip(index: &CogIndex, response: &crate::RangeResponse) -> Option<bytes::Bytes> {
    let len = response.bytes.len() as u64;
    if response.total_size != Some(len) || len > INITIAL_HEADER_FETCH_BYTES {
        return None;
    }
    let [ifd] = &index.ifds[..] else { return None };
    if !ifd.is_stripped || ifd.mask_ifd.is_some() || !ifd.extra_samples.is_empty() {
        return None;
    }
    let ([offset], [count]) = (&ifd.tile_offsets[..], &ifd.tile_byte_counts[..]) else { return None };
    let start = usize::try_from(*offset).ok()?;
    let end = start.checked_add(*count as usize)?;
    (*count != 0 && end <= response.bytes.len()).then(|| response.bytes.slice(start..end))
}

/// Maximum cumulative bytes fetched during incremental TIFF header/IFD discovery
/// (`open_cog_with_store` and `CogStore` remote open).
pub const MAX_HEADER_DISCOVERY_BYTES: u64 = 32 * 1024 * 1024;
/// Maximum incremental range-fetch iterations permitted during TIFF header/IFD discovery
/// (`open_cog_with_store` and `CogStore` remote open).
pub const MAX_HEADER_DISCOVERY_ITERS: u32 = 64;

/// Incrementally parse a local COG header via `pread`, without memory-mapping the file
/// (eliminating `SIGBUS` if the file is truncated in place) and without reading the entire file
/// into RAM.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub(super) fn parse_local_cog(source: &CogSource) -> Result<CogIndex, IoError> {
    const MIN_SEEK_WINDOW: u64 = 32 * 1024;

    let first_chunk = source
        .read_local_up_to(0, INITIAL_HEADER_FETCH_BYTES)?
        .ok_or_else(|| IoError::Tiff(TiffError::Corrupt("expected local COG source")))?;
    let mut total_fetched = first_chunk.len() as u64;
    let mut chunks: Vec<(u64, Vec<u8>)> = vec![(0, first_chunk)];
    let mut header_fetches = 0u32;

    loop {
        match parse_cog_sparse(&chunks) {
            Ok(idx) => return Ok(idx),
            Err(TiffError::NeedRange { offset, end }) => {
                let needed_len = end.saturating_sub(offset);
                if needed_len > MAX_HEADER_DISCOVERY_BYTES {
                    return Err(IoError::LimitExceeded {
                        what: "TIFF header/IFD bytes",
                        limit: MAX_HEADER_DISCOVERY_BYTES,
                        actual: needed_len,
                    });
                }
                header_fetches += 1;
                if header_fetches > MAX_HEADER_DISCOVERY_ITERS {
                    return Err(IoError::LimitExceeded {
                        what: "TIFF header incremental range fetches",
                        limit: MAX_HEADER_DISCOVERY_ITERS as u64,
                        actual: header_fetches as u64,
                    });
                }
                let extend_idx = chunks.iter().position(|(base, data)| {
                    let cend = base.saturating_add(data.len() as u64);
                    *base <= offset && offset <= cend && end > cend
                });
                let seek_window =
                    (MIN_SEEK_WINDOW << header_fetches.min(5)).min(1024 * 1024);
                let (fetch_start, fetch_end) = if let Some(idx) = extend_idx {
                    let cend = chunks[idx]
                        .0
                        .saturating_add(chunks[idx].1.len() as u64);
                    let want_end = end.max(cend.saturating_add(seek_window));
                    (cend, want_end)
                } else {
                    let want_end = end.max(offset.saturating_add(seek_window));
                    (offset, want_end)
                };
                let fetch_len = fetch_end.saturating_sub(fetch_start);
                let next_total = total_fetched.saturating_add(fetch_len);
                if next_total > MAX_HEADER_DISCOVERY_BYTES {
                    return Err(IoError::LimitExceeded {
                        what: "TIFF header/IFD bytes",
                        limit: MAX_HEADER_DISCOVERY_BYTES,
                        actual: next_total,
                    });
                }
                let more = source
                    .read_local_up_to(fetch_start, fetch_len)?
                    .unwrap_or_default();
                if more.is_empty() || fetch_start.saturating_add(more.len() as u64) < end {
                    return Err(IoError::Tiff(TiffError::NeedMoreBytes {
                        required: end,
                        available: fetch_start.saturating_add(more.len() as u64),
                    }));
                }
                total_fetched = total_fetched.saturating_add(more.len() as u64);
                if let Some(idx) = extend_idx {
                    chunks[idx].1.extend_from_slice(&more);
                } else {
                    chunks.push((fetch_start, more));
                }
            }
            Err(e) => return Err(IoError::Tiff(e)),
        }
    }
}

/// Insert a newly fetched `(start, bytes)` chunk into a sorted, non-overlapping, non-adjacent
/// chunk list, merging any overlapping or touching chunks into one contiguous `Vec<u8>` so
/// `Backing::Sparse` never re-requests an extent that straddles two chunks.
fn merge_sparse_chunk(chunks: &mut Vec<(u64, Vec<u8>)>, start: u64, data: &[u8]) {
    if data.is_empty() {
        return;
    }
    let end = start.saturating_add(data.len() as u64);
    // Find first chunk that overlaps or touches `[start, end]`.
    let mut i = 0;
    while i < chunks.len() {
        let cend = chunks[i].0.saturating_add(chunks[i].1.len() as u64);
        if cend >= start {
            break;
        }
        i += 1;
    }
    // Check if the chunk at `i` is strictly after `end` (no overlap/touch).
    if i == chunks.len() || chunks[i].0 > end {
        chunks.insert(i, (start, data.to_vec()));
        return;
    }
    // Merge all chunks `[i..j)` that overlap or touch `[start, end]`.
    let mut j = i;
    let mut merged_start = start.min(chunks[i].0);
    let mut merged_end = end;
    while j < chunks.len() && chunks[j].0 <= merged_end {
        let cend = chunks[j].0.saturating_add(chunks[j].1.len() as u64);
        merged_start = merged_start.min(chunks[j].0);
        merged_end = merged_end.max(cend);
        j += 1;
    }
    // Fast path: pure append to the single chunk `chunks[i]`.
    if j == i + 1 && chunks[i].0 == merged_start {
        let cur_end = chunks[i].0.saturating_add(chunks[i].1.len() as u64);
        if start <= cur_end && end > cur_end {
            let skip = (cur_end - start) as usize;
            chunks[i].1.extend_from_slice(&data[skip..]);
        }
        return;
    }
    // General merge of 2+ chunks + new slice.
    let mut buf = vec![0u8; (merged_end - merged_start) as usize];
    for (base, bytes) in &chunks[i..j] {
        let dst_off = (*base - merged_start) as usize;
        buf[dst_off..dst_off + bytes.len()].copy_from_slice(bytes);
    }
    let new_off = (start - merged_start) as usize;
    buf[new_off..new_off + data.len()].copy_from_slice(data);
    chunks.splice(i..j, std::iter::once((merged_start, buf)));
}

/// Subtract already-resident coverage in sorted `chunks` from `[start, end)`.
fn subtract_resident_ranges(
    chunks: &[(u64, Vec<u8>)],
    mut start: u64,
    end: u64,
    out: &mut Vec<(u64, u64)>,
) {
    if start >= end {
        return;
    }
    for (base, data) in chunks {
        let cend = base.saturating_add(data.len() as u64);
        if cend <= start {
            continue;
        }
        if *base >= end {
            break;
        }
        if *base > start {
            out.push((start, *base));
        }
        start = cend;
        if start >= end {
            return;
        }
    }
    if start < end {
        out.push((start, end));
    }
}

/// Check if `[start, end)` is fully covered by one contiguous chunk in `chunks`.
fn is_range_covered(chunks: &[(u64, Vec<u8>)], start: u64, end: u64) -> bool {
    chunks
        .iter()
        .any(|(base, data)| *base <= start && base.saturating_add(data.len() as u64) >= end)
}

/// Coalesce sorted `(start, end)` ranges separated by `<= gap` (up to `max_span`).
fn coalesce_discovery_spans(
    mut ranges: Vec<(u64, u64)>,
    gap: u64,
    max_span: u64,
) -> Vec<(u64, u64)> {
    if ranges.is_empty() {
        return ranges;
    }
    ranges.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());
    for (s, e) in ranges {
        if s >= e {
            continue;
        }
        if let Some(last) = merged.last_mut() {
            let new_end = last.1.max(e);
            if s <= last.1.saturating_add(gap) && new_end.saturating_sub(last.0) <= max_span {
                last.1 = new_end;
                continue;
            }
        }
        merged.push((s, e));
    }
    merged
}

/// Incrementally parse a COG header from an initial chunk at offset 0, discovering ALL
/// currently-knowable missing IFD/tag ranges in each wave via `parse_cog_sparse_batch`
/// and fetching them concurrently via `fetch_more(start, end)`.
pub(super) async fn parse_cog_with_growing_header<F, Fut>(
    first_chunk: Vec<u8>,
    fetch_more: F,
) -> Result<CogIndex, IoError>
where
    F: Fn(u64, u64) -> Fut,
    Fut: std::future::Future<Output = Result<bytes::Bytes, IoError>>,
{
    use futures_util::stream::{self, StreamExt};

    const MIN_SEEK_WINDOW: u64 = 32 * 1024;
    const WAVE_COALESCE_GAP: u64 = 64 * 1024;
    const WAVE_MAX_SPAN: u64 = 2 * 1024 * 1024;
    const WAVE_CONCURRENCY: usize = 8;
    const MAX_HEADER_DISCOVERY_SPANS_PER_WAVE: usize = 128;
    const MAX_HEADER_DISCOVERY_TOTAL_SPANS: usize = 256;

    let mut total_fetched = first_chunk.len() as u64;
    let mut chunks: Vec<(u64, Vec<u8>)> = vec![(0, first_chunk)];
    let mut header_waves = 0u32;
    let mut total_header_spans = 0usize;

    loop {
        match parse_cog_sparse_batch(&chunks) {
            Ok(SparseParseResult::Complete(idx)) => return Ok(*idx),
            Ok(SparseParseResult::NeedsRanges(mut mandatory)) => {
                mandatory.sort_unstable();
                mandatory.dedup();
                for &(offset, end) in &mandatory {
                    let needed_len = end.saturating_sub(offset);
                    if needed_len > MAX_HEADER_DISCOVERY_BYTES {
                        return Err(IoError::LimitExceeded {
                            what: "TIFF header/IFD bytes",
                            limit: MAX_HEADER_DISCOVERY_BYTES,
                            actual: needed_len,
                        });
                    }
                }
                header_waves += 1;
                if header_waves > MAX_HEADER_DISCOVERY_ITERS {
                    return Err(IoError::LimitExceeded {
                        what: "TIFF header incremental range fetches",
                        limit: MAX_HEADER_DISCOVERY_ITERS as u64,
                        actual: header_waves as u64,
                    });
                }

                // Subtract resident bytes from mandatory ranges first.
                let mut exact_missing = Vec::with_capacity(mandatory.len());
                for &(s, e) in &mandatory {
                    subtract_resident_ranges(&chunks, s, e, &mut exact_missing);
                }
                if exact_missing.is_empty() {
                    return Err(IoError::Tiff(TiffError::Corrupt(
                        "TIFF header discovery made no progress",
                    )));
                }

                // Apply bounded lookahead: exponentially growing window for single-range growth
                // (preserving classic growing-header behavior), or modest 32 KiB lookahead only on
                // small directory probes (<= 4 KiB) when fetching a multi-range batch.
                let seek_window = (MIN_SEEK_WINDOW << header_waves.min(5)).min(1024 * 1024);
                let expanded: Vec<(u64, u64)> = exact_missing
                    .iter()
                    .map(|&(s, e)| {
                        let len = e.saturating_sub(s);
                        if exact_missing.len() == 1 {
                            (s, e.max(s.saturating_add(seek_window)))
                        } else if len <= 4096 {
                            (s, e.max(s.saturating_add(MIN_SEEK_WINDOW)))
                        } else {
                            (s, e)
                        }
                    })
                    .collect();

                // Coalesce nearby expanded spans, then clip again against resident chunks so we
                // never re-fetch already-resident bytes.
                let coalesced_expanded =
                    coalesce_discovery_spans(expanded, WAVE_COALESCE_GAP, WAVE_MAX_SPAN);
                let mut spans = Vec::with_capacity(coalesced_expanded.len());
                for (s, e) in coalesced_expanded {
                    subtract_resident_ranges(&chunks, s, e, &mut spans);
                }

                // Reserve aggregate discovery byte budget BEFORE launching the wave.
                let planned_bytes: u64 = spans
                    .iter()
                    .fold(0u64, |acc, &(s, e)| acc.saturating_add(e.saturating_sub(s)));
                if total_fetched.saturating_add(planned_bytes) > MAX_HEADER_DISCOVERY_BYTES {
                    // Fall back to exact un-expanded missing ranges before failing the 32 MiB cap.
                    spans = coalesce_discovery_spans(exact_missing, 0, WAVE_MAX_SPAN);
                    let exact_bytes: u64 = spans
                        .iter()
                        .fold(0u64, |acc, &(s, e)| acc.saturating_add(e.saturating_sub(s)));
                    let next_total = total_fetched.saturating_add(exact_bytes);
                    if next_total > MAX_HEADER_DISCOVERY_BYTES {
                        return Err(IoError::LimitExceeded {
                            what: "TIFF header/IFD bytes",
                            limit: MAX_HEADER_DISCOVERY_BYTES,
                            actual: next_total,
                        });
                    }
                }

                // Cap total GETs per wave and across all waves so hostile files with scattered
                // out-of-line tags cannot amplify header discovery into thousands of HTTP requests.
                if spans.len() > MAX_HEADER_DISCOVERY_SPANS_PER_WAVE {
                    return Err(IoError::LimitExceeded {
                        what: "TIFF header/IFD ranges per wave",
                        limit: MAX_HEADER_DISCOVERY_SPANS_PER_WAVE as u64,
                        actual: spans.len() as u64,
                    });
                }
                let next_total_spans = total_header_spans.saturating_add(spans.len());
                if next_total_spans > MAX_HEADER_DISCOVERY_TOTAL_SPANS {
                    return Err(IoError::LimitExceeded {
                        what: "TIFF header/IFD total range fetches",
                        limit: MAX_HEADER_DISCOVERY_TOTAL_SPANS as u64,
                        actual: next_total_spans as u64,
                    });
                }
                total_header_spans = next_total_spans;

                // Fetch all spans in this wave concurrently (direct await for 1 span).
                if spans.len() == 1 {
                    let (fetch_start, fetch_end) = spans[0];
                    let more = fetch_more(fetch_start, fetch_end).await?;
                    total_fetched = total_fetched.saturating_add(more.len() as u64);
                    merge_sparse_chunk(&mut chunks, fetch_start, &more);
                } else {
                    let fetch_ref = &fetch_more;
                    let fetched: Vec<Result<(u64, bytes::Bytes), IoError>> = stream::iter(spans)
                        .map(|(fetch_start, fetch_end)| async move {
                            let more = fetch_ref(fetch_start, fetch_end).await?;
                            Ok((fetch_start, more))
                        })
                        .buffer_unordered(WAVE_CONCURRENCY)
                        .collect()
                        .await;
                    for res in fetched {
                        let (fetch_start, more) = res?;
                        total_fetched = total_fetched.saturating_add(more.len() as u64);
                        merge_sparse_chunk(&mut chunks, fetch_start, &more);
                    }
                }

                // Verify every mandatory range requested by `parse_cog_sparse_batch` is now covered.
                for &(offset, end) in &mandatory {
                    if !is_range_covered(&chunks, offset, end) {
                        let available = chunks
                            .iter()
                            .filter(|(b, _)| *b <= offset)
                            .map(|(b, d)| b.saturating_add(d.len() as u64))
                            .max()
                            .unwrap_or(0);
                        return Err(IoError::Tiff(TiffError::NeedMoreBytes {
                            required: end,
                            available,
                        }));
                    }
                }
            }
            Err(e) => return Err(IoError::Tiff(e)),
        }
    }
}

/// Open a COG from any [`ByteStore`] (native or `wasm32`) via a speculative 128 KiB header read
/// and incremental sparse range fetches (`parse_cog_sparse`).
pub async fn open_cog_with_store<S: ByteStore>(
    store: &S,
    uri: &str,
    id: u64,
) -> Result<OpenedCog, IoError> {
    let first_resp = store.get_range(uri, 0, INITIAL_HEADER_FETCH_BYTES).await?;
    open_cog_from_header(store, uri, id, first_resp).await
}

/// Finish opening a COG after the caller has inspected the initial HTTP response.
pub async fn open_cog_from_header<S: ByteStore>(
    store: &S,
    uri: &str,
    id: u64,
    first_resp: crate::RangeResponse,
) -> Result<OpenedCog, IoError> {
    let validator = if first_resp.etag.is_some() || first_resp.last_modified.is_some() {
        Some(crate::backend::RemoteValidator {
            etag: first_resp.etag,
            last_modified: first_resp.last_modified,
        })
    } else {
        None
    };

    let validator_ref = validator.as_ref();
    let index = parse_cog_with_growing_header(
        first_resp.bytes.to_vec(),
        |fetch_start, fetch_end| async move {
            Ok(store
                .get_range_validated(
                    uri,
                    fetch_start,
                    fetch_end.saturating_sub(fetch_start),
                    validator_ref,
                )
                .await?
                .bytes)
        },
    )
    .await?;

    Ok(OpenedCog::from_index(id, uri, index).with_validator(validator))
}
