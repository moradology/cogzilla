//! Byte-bounded LRU cache for compressed HTTP byte-range spans (`#1385`).
//!
//! Stores compressed `206 Partial Content` spans (including multi-block coalesced spans from
//! [`crate::coalescer`]) keyed by `(uri, start..end)` and satisfies subsequent exact or covered
//! sub-range reads via O(1) zero-copy [`Bytes::slice`] with zero origin GETs.
//!
//! Automatically invalidates cached spans for a URI whenever a newer `ETag` or `Last-Modified`
//! validator is observed.

use std::collections::VecDeque;

use bytes::Bytes;
use cogzilla_tiler::{RangeResponse, RemoteValidator};
use rustc_hash::FxHashMap;

/// Default byte budget for the compressed-range reuse cache (16 MiB).
pub const DEFAULT_COMPRESSED_RANGE_CACHE_BYTES: usize = 16 * 1024 * 1024;

#[derive(Clone)]
struct CachedSpan {
    id: u64,
    uri: String,
    start: u64,
    end: u64, // exclusive
    total_size: Option<u64>,
    etag: Option<String>,
    last_modified: Option<String>,
    bytes: Bytes,
}

impl CachedSpan {
    fn matches_validator(&self, validator: Option<&RemoteValidator>) -> bool {
        let Some(v) = validator else {
            return true;
        };
        if let Some(ref want_etag) = v.etag
            && self.etag.as_deref() != Some(want_etag.as_str())
        {
            return false;
        }
        if let Some(ref want_lm) = v.last_modified
            && self.last_modified.as_deref() != Some(want_lm.as_str())
        {
            return false;
        }
        true
    }
}

/// Per-URI resident generation and its cached byte spans.
///
/// Storing the active `(etag, last_modified)` generation alongside its spans guarantees that
/// version metadata and cached spans can never drift out of sync during eviction or insertion,
/// and treats `(None, None)` as a distinct generation so tagged/untagged transitions invalidate
/// stale overlapping bytes in either direction.
struct UriEntry {
    version: (Option<String>, Option<String>),
    /// Latest fetch epoch that confirmed `version`; prevents an older in-flight
    /// request from clobbering a newer generation that finished first.
    version_epoch: u64,
    spans: Vec<CachedSpan>,
}

/// Bounded high-water mark table of recently evicted/invalidated/oversized URI epochs so
/// a late-completing older fetch cannot repopulate a URI after its last span is evicted.
const MAX_RECENT_EPOCHS: usize = 64;

/// Byte-bounded LRU cache of compressed HTTP range spans.
pub struct CompressedRangeCache {
    max_bytes: usize,
    used_bytes: usize,
    next_id: u64,
    next_epoch: u64,
    /// Per-URI resident generation and cached spans (typically 1..64 spans per active dataset).
    by_uri: FxHashMap<String, UriEntry>,
    /// Epoch barrier bumped on `clear()` so pre-clear in-flight fetches cannot repopulate (#1665).
    clear_epoch: u64,
    /// Bounded recent `(uri, version_epoch)` tombstones surviving LRU eviction or oversized skips.
    recent_epochs: VecDeque<(String, u64)>,
    /// FIFO/LRU eviction queue of `(id, uri)` entries.
    lru: VecDeque<(u64, String)>,
    hits: u64,
    evictions: u64,
    invalidations: u64,
}

impl Default for CompressedRangeCache {
    fn default() -> Self {
        Self::new(DEFAULT_COMPRESSED_RANGE_CACHE_BYTES)
    }
}

impl CompressedRangeCache {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            used_bytes: 0,
            next_id: 1,
            next_epoch: 1,
            clear_epoch: 0,
            by_uri: FxHashMap::default(),
            recent_epochs: VecDeque::new(),
            lru: VecDeque::new(),
            hits: 0,
            evictions: 0,
            invalidations: 0,
        }
    }

    fn recent_epoch(&self, uri: &str) -> Option<u64> {
        self.recent_epochs
            .iter()
            .find(|(u, _)| u == uri)
            .map(|(_, ep)| *ep)
    }

    fn record_recent_epoch(&mut self, uri: &str, epoch: u64) {
        if let Some(pos) = self.recent_epochs.iter().position(|(u, _)| u == uri)
            && let Some((u, prev)) = self.recent_epochs.remove(pos)
        {
            self.recent_epochs.push_back((u, prev.max(epoch)));
            return;
        }
        if self.recent_epochs.len() >= MAX_RECENT_EPOCHS {
            self.recent_epochs.pop_front();
        }
        self.recent_epochs.push_back((uri.to_string(), epoch));
    }

    /// Issue a monotonic fetch epoch when starting an origin range request.
    ///
    /// Pass the returned epoch to [`Self::insert_for_fetch`] when the request finishes so a
    /// late-completing response from an older request cannot overwrite a newer generation.
    pub fn begin_fetch(&mut self) -> u64 {
        let ep = self.next_epoch;
        self.next_epoch = self.next_epoch.wrapping_add(1).max(1);
        ep
    }

    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    pub fn hits(&self) -> u64 {
        self.hits
    }

    pub fn evictions(&self) -> u64 {
        self.evictions
    }

    pub fn invalidations(&self) -> u64 {
        self.invalidations
    }

    pub fn set_max_bytes(&mut self, max_bytes: usize) {
        self.max_bytes = max_bytes;
        if max_bytes == 0 {
            self.clear();
        } else {
            self.evict_to_fit(0);
        }
    }

    pub fn clear(&mut self) {
        self.clear_epoch = self.next_epoch;
        self.next_epoch = self.next_epoch.wrapping_add(1).max(1);
        self.by_uri.clear();
        self.recent_epochs.clear();
        self.lru.clear();
        self.used_bytes = 0;
    }

    fn remove_uri_spans(&mut self, uri: &str) {
        if let Some(entry) = self.by_uri.remove(uri) {
            for s in entry.spans {
                self.used_bytes = self.used_bytes.saturating_sub(s.bytes.len());
                self.invalidations += 1;
            }
            self.lru.retain(|(_, u)| u != uri);
        }
    }

    pub fn invalidate_uri(&mut self, uri: &str) {
        self.remove_uri_spans(uri);
        // Advance a per-URI epoch barrier so any in-flight request started before this
        // invalidation cannot re-publish stale bytes after returning (#1820).
        let barrier = self.next_epoch;
        self.next_epoch = self.next_epoch.wrapping_add(1).max(1);
        self.record_recent_epoch(uri, barrier);
    }

    /// Look up `[offset, offset + len)` in any cached span for `uri` matching `validator`.
    pub fn get(
        &mut self,
        uri: &str,
        offset: u64,
        len: u64,
        validator: Option<&RemoteValidator>,
    ) -> Option<RangeResponse> {
        if self.max_bytes == 0 || len == 0 {
            return None;
        }
        let end = offset.checked_add(len)?;
        let entry = self.by_uri.get_mut(uri)?;
        let found = entry.spans.iter_mut().find(|s| {
            s.start <= offset && end <= s.end && s.matches_validator(validator)
        })?;

        let rel_start = usize::try_from(offset - found.start).ok()?;
        let rel_end = usize::try_from(end - found.start).ok()?;
        if rel_end > found.bytes.len() {
            return None;
        }
        let resp = RangeResponse {
            bytes: found.bytes.slice(rel_start..rel_end),
            etag: found.etag.clone(),
            last_modified: found.last_modified.clone(),
            total_size: found.total_size,
        };
        // Advance `found.id` so earlier queue markers for this span become stale and are
        // skipped by `evict_to_fit`, giving true LRU ordering.
        let hit_id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1);
        found.id = hit_id;
        let hit_uri = found.uri.clone();
        self.hits += 1;
        self.lru.push_back((hit_id, hit_uri));
        self.maybe_compact_lru();
        Some(resp)
    }

    /// Insert a fetched compressed span `[start, start + bytes.len())` into the cache.
    pub fn insert(&mut self, uri: &str, start: u64, resp: &RangeResponse) {
        let fetch_epoch = self.begin_fetch();
        self.insert_for_fetch(uri, start, resp, fetch_epoch);
    }

    /// Insert a fetched compressed span produced by a request that started at `fetch_epoch`.
    ///
    /// If a newer request (`version_epoch > fetch_epoch`) has already published a different
    /// validator for `uri`, this stale completion is ignored so unpinned lookups never move
    /// backward to an older generation.
    pub fn insert_for_fetch(
        &mut self,
        uri: &str,
        start: u64,
        resp: &RangeResponse,
        fetch_epoch: u64,
    ) {
        if fetch_epoch < self.clear_epoch {
            return;
        }
        // Always check generation changes first so even an oversized or empty response invalidates
        // stale spans from an older generation of the same URI (including tagged <-> untagged).
        if self.recent_epoch(uri).is_some_and(|ep| fetch_epoch < ep) {
            return;
        }
        let incoming = (resp.etag.clone(), resp.last_modified.clone());
        if let Some(entry) = self.by_uri.get_mut(uri) {
            if entry.version == incoming {
                entry.version_epoch = entry.version_epoch.max(fetch_epoch);
            } else if fetch_epoch < entry.version_epoch {
                return;
            } else {
                self.remove_uri_spans(uri);
            }
        }

        let len = resp.bytes.len();
        if self.max_bytes == 0 || len == 0 || len > self.max_bytes {
            if self.max_bytes > 0 {
                self.record_recent_epoch(uri, fetch_epoch);
            }
            return;
        }
        let Some(end) = start.checked_add(len as u64) else {
            return;
        };

        // Avoid storing duplicate identical span within the same resident generation.
        if let Some(entry) = self.by_uri.get(uri)
            && entry.spans.iter().any(|s| s.start == start && s.end == end)
        {
            return;
        }

        self.evict_to_fit(len);
        if self.used_bytes > self.max_bytes - len {
            return;
        }

        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1);
        let span = CachedSpan {
            id,
            uri: uri.to_string(),
            start,
            end,
            total_size: resp.total_size,
            etag: resp.etag.clone(),
            last_modified: resp.last_modified.clone(),
            bytes: resp.bytes.clone(),
        };
        self.used_bytes += len;
        let entry = self.by_uri.entry(uri.to_string()).or_insert_with(|| UriEntry {
            version: incoming,
            version_epoch: fetch_epoch,
            spans: Vec::new(),
        });
        entry.spans.push(span);
        self.lru.push_back((id, uri.to_string()));
    }

    fn evict_to_fit(&mut self, incoming_bytes: usize) {
        let target_used = self.max_bytes.saturating_sub(incoming_bytes);
        while self.used_bytes > target_used {
            let Some((id, uri)) = self.lru.pop_front() else {
                break;
            };
            let mut remove_uri = false;
            if let Some(entry) = self.by_uri.get_mut(&uri) {
                if let Some(pos) = entry.spans.iter().position(|s| s.id == id) {
                    let removed = entry.spans.swap_remove(pos);
                    self.used_bytes = self.used_bytes.saturating_sub(removed.bytes.len());
                    self.evictions += 1;
                }
                remove_uri = entry.spans.is_empty();
            }
            if remove_uri
                && let Some(evicted) = self.by_uri.remove(&uri)
            {
                self.record_recent_epoch(&uri, evicted.version_epoch);
            }
        }
    }

    /// Prune stale queue markers when repeated `get()` hits cause `self.lru` to outgrow the live
    /// span set, keeping queue memory O(live spans).
    fn maybe_compact_lru(&mut self) {
        if self.lru.len() <= 256 {
            return;
        }
        let live: usize = self.by_uri.values().map(|e| e.spans.len()).sum();
        if self.lru.len() <= live.saturating_mul(4).max(256) {
            return;
        }
        let by_uri = &self.by_uri;
        self.lru.retain(|(id, uri)| {
            by_uri
                .get(uri)
                .is_some_and(|e| e.spans.iter().any(|s| s.id == *id))
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_resp(data: &[u8], etag: Option<&str>) -> RangeResponse {
        RangeResponse {
            bytes: Bytes::copy_from_slice(data),
            etag: etag.map(str::to_string),
            last_modified: None,
            total_size: Some(10_000),
        }
    }

    fn mk_resp_full(
        data: &[u8],
        etag: Option<&str>,
        last_modified: Option<&str>,
        total_size: Option<u64>,
    ) -> RangeResponse {
        RangeResponse {
            bytes: Bytes::copy_from_slice(data),
            etag: etag.map(str::to_string),
            last_modified: last_modified.map(str::to_string),
            total_size,
        }
    }

    #[test]
    fn default_cache_starts_empty_with_16mib_budget() {
        let cache = CompressedRangeCache::default();
        assert_eq!(cache.max_bytes(), DEFAULT_COMPRESSED_RANGE_CACHE_BYTES);
        assert_eq!(cache.used_bytes(), 0);
        assert_eq!(cache.hits(), 0);
        assert_eq!(cache.evictions(), 0);
        assert_eq!(cache.invalidations(), 0);
    }

    #[test]
    fn covering_subrange_slice_returns_exact_bytes() {
        let mut cache = CompressedRangeCache::new(1024);
        let span: Vec<u8> = (0..100u8).collect();
        cache.insert("https://ex/a.tif", 500, &mk_resp(&span, Some("\"v1\"")));

        let sub = cache
            .get(
                "https://ex/a.tif",
                520,
                10,
                Some(&RemoteValidator {
                    etag: Some("\"v1\"".into()),
                    last_modified: None,
                }),
            )
            .expect("subrange hit");
        assert_eq!(&sub.bytes[..], &span[20..30]);
        assert_eq!(sub.etag.as_deref(), Some("\"v1\""));
        assert_eq!(sub.total_size, Some(10_000));
        assert_eq!(cache.hits(), 1);
    }

    #[test]
    fn exact_prefix_suffix_and_out_of_bounds_subrange_semantics() {
        let mut cache = CompressedRangeCache::new(1024);
        let data: Vec<u8> = (10..60u8).collect(); // len 50 at [100, 150)
        cache.insert("u", 100, &mk_resp(&data, None));

        // Exact full range
        let full = cache.get("u", 100, 50, None).unwrap();
        assert_eq!(&full.bytes[..], &data[..]);

        // Prefix, suffix, single-byte interior
        assert_eq!(&cache.get("u", 100, 1, None).unwrap().bytes[..], &[10]);
        assert_eq!(&cache.get("u", 149, 1, None).unwrap().bytes[..], &[59]);
        assert_eq!(&cache.get("u", 125, 5, None).unwrap().bytes[..], &data[25..30]);
        assert_eq!(cache.hits(), 4);

        // Misses: 1 byte before start, 1 byte past end, unknown URI, zero len, overflow
        assert!(cache.get("u", 99, 10, None).is_none());
        assert!(cache.get("u", 145, 6, None).is_none());
        assert!(cache.get("u", 100, 51, None).is_none());
        assert!(cache.get("other", 100, 10, None).is_none());
        assert!(cache.get("u", 100, 0, None).is_none());
        assert!(cache.get("u", u64::MAX, 1, None).is_none());
        assert_eq!(cache.hits(), 4);
    }

    #[test]
    fn zero_capacity_empty_oversized_and_overflow_inserts_are_noops() {
        let mut zero = CompressedRangeCache::new(0);
        zero.insert("u", 0, &mk_resp(&[1, 2, 3, 4], None));
        assert_eq!(zero.used_bytes(), 0);
        assert!(zero.get("u", 0, 4, None).is_none());

        let mut cache = CompressedRangeCache::new(16);
        cache.insert("u", 0, &mk_resp(&[7; 8], None));
        assert_eq!(cache.used_bytes(), 8);

        // Empty insert ignored
        cache.insert("u", 8, &mk_resp(&[], None));
        assert_eq!(cache.used_bytes(), 8);

        // Oversized insert (> max_bytes) rejected without evicting existing entry
        cache.insert("u", 100, &mk_resp(&[9; 17], None));
        assert_eq!(cache.used_bytes(), 8);
        assert_eq!(cache.evictions(), 0);
        assert!(cache.get("u", 0, 8, None).is_some());

        // Start + len overflow ignored
        cache.insert("u", u64::MAX - 2, &mk_resp(&[5; 4], None));
        assert_eq!(cache.used_bytes(), 8);

        // Exact max_bytes insert succeeds and evicts prior entry
        cache.insert("u", 200, &mk_resp(&[3; 16], None));
        assert_eq!(cache.used_bytes(), 16);
        assert_eq!(cache.evictions(), 1);
        assert!(cache.get("u", 0, 8, None).is_none());
        assert_eq!(&cache.get("u", 200, 16, None).unwrap().bytes[..], &[3; 16]);
    }

    #[test]
    fn etag_change_invalidates_stale_spans_for_that_uri_only() {
        let mut cache = CompressedRangeCache::new(1024);
        cache.insert("https://ex/a.tif", 0, &mk_resp(&[1, 2, 3, 4], Some("\"v1\"")));
        cache.insert("https://ex/b.tif", 0, &mk_resp(&[9, 8, 7, 6], Some("\"b1\"")));

        cache.insert("https://ex/a.tif", 10, &mk_resp(&[5, 6, 7, 8], Some("\"v2\"")));
        assert!(cache.get("https://ex/a.tif", 0, 4, None).is_none());
        assert_eq!(
            &cache.get("https://ex/a.tif", 10, 4, None).unwrap().bytes[..],
            &[5, 6, 7, 8]
        );
        assert_eq!(
            &cache.get("https://ex/b.tif", 0, 4, None).unwrap().bytes[..],
            &[9, 8, 7, 6]
        );
        assert_eq!(cache.invalidations(), 1);
    }

    #[test]
    fn last_modified_and_validator_matching_semantics() {
        let mut cache = CompressedRangeCache::new(1024);
        cache.insert(
            "u",
            0,
            &mk_resp_full(&[1, 2, 3, 4], Some("\"e1\""), Some("Mon, 01 Jan 2026 00:00:00 GMT"), Some(500)),
        );
        cache.insert(
            "u",
            10,
            &mk_resp_full(&[5, 6, 7, 8], Some("\"e1\""), Some("Mon, 01 Jan 2026 00:00:00 GMT"), Some(500)),
        );

        // Both etag and last_modified match
        let both_ok = RemoteValidator {
            etag: Some("\"e1\"".into()),
            last_modified: Some("Mon, 01 Jan 2026 00:00:00 GMT".into()),
        };
        let hit = cache.get("u", 0, 4, Some(&both_ok)).unwrap();
        assert_eq!(hit.last_modified.as_deref(), Some("Mon, 01 Jan 2026 00:00:00 GMT"));

        // Mismatched etag or mismatched last_modified misses
        let bad_etag = RemoteValidator {
            etag: Some("\"e2\"".into()),
            last_modified: Some("Mon, 01 Jan 2026 00:00:00 GMT".into()),
        };
        assert!(cache.get("u", 0, 4, Some(&bad_etag)).is_none());

        let bad_lm = RemoteValidator {
            etag: Some("\"e1\"".into()),
            last_modified: Some("Tue, 02 Jan 2026 00:00:00 GMT".into()),
        };
        assert!(cache.get("u", 0, 4, Some(&bad_lm)).is_none());

        // Changing last_modified on insert invalidates both prior spans for "u"
        cache.insert(
            "u",
            20,
            &mk_resp_full(&[9, 9, 9, 9], Some("\"e1\""), Some("Tue, 02 Jan 2026 00:00:00 GMT"), Some(500)),
        );
        assert_eq!(cache.invalidations(), 2);
        assert_eq!(cache.used_bytes(), 4);
        assert!(cache.get("u", 0, 4, None).is_none());
        assert!(cache.get("u", 10, 4, None).is_none());
        assert!(cache.get("u", 20, 4, None).is_some());

        // Cached span without etag does not match request requiring an etag
        cache.insert("no_val", 0, &mk_resp(&[1, 2], None));
        let want_etag = RemoteValidator {
            etag: Some("\"e1\"".into()),
            last_modified: None,
        };
        assert!(cache.get("no_val", 0, 2, Some(&want_etag)).is_none());
        assert!(cache.get("no_val", 0, 2, None).is_some());
    }

    #[test]
    fn lru_eviction_bounds_memory_usage() {
        let mut cache = CompressedRangeCache::new(100);
        cache.insert("u", 0, &mk_resp(&[1u8; 40], None));
        cache.insert("u", 40, &mk_resp(&[2u8; 40], None));
        cache.insert("u", 80, &mk_resp(&[3u8; 40], None)); // evicts 0..40

        assert_eq!(cache.used_bytes(), 80);
        assert_eq!(cache.evictions(), 1);
        assert!(cache.get("u", 0, 40, None).is_none());
        assert!(cache.get("u", 40, 40, None).is_some());
        assert!(cache.get("u", 80, 40, None).is_some());
    }

    #[test]
    fn lru_eviction_respects_recency_and_multi_entry_eviction() {
        let mut cache = CompressedRangeCache::new(100);
        cache.insert("a", 0, &mk_resp(&[1u8; 30], None));
        cache.insert("b", 0, &mk_resp(&[2u8; 30], None));
        cache.insert("c", 0, &mk_resp(&[3u8; 30], None));
        assert_eq!(cache.used_bytes(), 90);

        // Touch "a" so order from LRU -> MRU becomes: b, c, a.
        assert!(cache.get("a", 0, 30, None).is_some());

        // Inserting 30 bytes requires evicting 1 entry; true LRU must evict "b" (not "a").
        cache.insert("d", 0, &mk_resp(&[4u8; 30], None));
        assert_eq!(cache.used_bytes(), 90);
        assert_eq!(cache.evictions(), 1);
        assert!(cache.get("b", 0, 30, None).is_none());
        assert!(cache.get("c", 0, 30, None).is_some());
        assert!(cache.get("a", 0, 30, None).is_some());
        assert!(cache.get("d", 0, 30, None).is_some());

        // Order from LRU -> MRU is now: c, a, d. Inserting 70 bytes must evict "c" and "a",
        // leaving only "d" (30 B) + "e" (70 B) = 100 B.
        cache.insert("e", 0, &mk_resp(&[5u8; 70], None));
        assert_eq!(cache.used_bytes(), 100);
        assert_eq!(cache.evictions(), 3);
        assert!(cache.get("c", 0, 30, None).is_none());
        assert!(cache.get("a", 0, 30, None).is_none());
        assert!(cache.get("d", 0, 30, None).is_some());
        assert!(cache.get("e", 0, 70, None).is_some());

        // Repeated hot reads must compact stale markers so the LRU queue stays bounded.
        for _ in 0..500 {
            assert!(cache.get("e", 0, 70, None).is_some());
        }
        assert!(cache.lru.len() <= 256, "stale LRU markers were not compacted: {}", cache.lru.len());
    }

    #[test]
    fn duplicate_span_insert_is_ignored_without_double_counting_bytes() {
        let mut cache = CompressedRangeCache::new(100);
        cache.insert("u", 10, &mk_resp(&[1, 2, 3, 4], None));
        assert_eq!(cache.used_bytes(), 4);

        // Same (uri, start, end) is deduplicated; original bytes remain
        cache.insert("u", 10, &mk_resp(&[9, 9, 9, 9], None));
        assert_eq!(cache.used_bytes(), 4);
        assert_eq!(&cache.get("u", 10, 4, None).unwrap().bytes[..], &[1, 2, 3, 4]);

        // Different span on the same URI is stored alongside
        cache.insert("u", 10, &mk_resp(&[5, 6, 7, 8, 9, 10], None));
        assert_eq!(cache.used_bytes(), 10);
        assert_eq!(&cache.get("u", 10, 6, None).unwrap().bytes[..], &[5, 6, 7, 8, 9, 10]);
    }

    #[test]
    fn invalidate_uri_fences_pre_invalidation_inflight_insert_1820() {
        let mut cache = CompressedRangeCache::new(128);
        let stale_epoch = cache.begin_fetch();
        cache.invalidate_uri("u1");
        cache.insert_for_fetch("u1", 0, &mk_resp(&[0xAA; 10], Some("\"v1\"")), stale_epoch);
        assert!(
            cache.get("u1", 0, 10, None).is_none(),
            "stale pre-invalidation fetch must not repopulate u1"
        );
        let fresh_epoch = cache.begin_fetch();
        cache.insert_for_fetch("u1", 0, &mk_resp(&[0xBB; 10], Some("\"v2\"")), fresh_epoch);
        assert_eq!(
            cache.get("u1", 0, 10, None).unwrap().bytes.as_ref(),
            &[0xBB; 10]
        );
    }

    #[test]
    fn set_max_bytes_clear_and_invalidate_uri_maintain_accounting() {
        let mut cache = CompressedRangeCache::new(120);
        cache.insert("u1", 0, &mk_resp(&[1; 40], Some("\"v1\"")));
        cache.insert("u1", 40, &mk_resp(&[2; 40], Some("\"v1\"")));
        cache.insert("u2", 0, &mk_resp(&[3; 40], Some("\"v2\"")));
        assert_eq!(cache.used_bytes(), 120);

        // Shrink budget to 80 -> evicts 1 span (40 bytes)
        cache.set_max_bytes(80);
        assert_eq!(cache.max_bytes(), 80);
        assert_eq!(cache.used_bytes(), 80);
        assert_eq!(cache.evictions(), 1);

        // Explicit invalidate_uri on u1
        cache.invalidate_uri("u1");
        assert_eq!(cache.used_bytes(), 40);
        assert_eq!(cache.invalidations(), 1);
        assert!(cache.get("u1", 40, 40, None).is_none());
        assert!(cache.get("u2", 0, 40, None).is_some());

        // Invalidating unknown URI is a no-op
        cache.invalidate_uri("nonexistent");
        assert_eq!(cache.invalidations(), 1);
        assert_eq!(cache.used_bytes(), 40);

        // Grow budget retains existing spans
        cache.set_max_bytes(200);
        assert_eq!(cache.max_bytes(), 200);
        assert_eq!(cache.used_bytes(), 40);
        assert!(cache.get("u2", 0, 40, None).is_some());

        // set_max_bytes(0) clears everything
        cache.set_max_bytes(0);
        assert_eq!(cache.max_bytes(), 0);
        assert_eq!(cache.used_bytes(), 0);
        assert!(cache.get("u2", 0, 40, None).is_none());

        // Re-enable and verify clear()
        cache.set_max_bytes(100);
        cache.insert("u3", 0, &mk_resp(&[7; 20], None));
        assert_eq!(cache.used_bytes(), 20);
        cache.clear();
        assert_eq!(cache.used_bytes(), 0);
        assert!(cache.get("u3", 0, 20, None).is_none());
    }

    #[test]
    fn oversized_response_with_new_etag_invalidates_stale_spans() {
        let mut cache = CompressedRangeCache::new(8);
        cache.insert("https://ex/a.tif", 0, &mk_resp(&[1, 2, 3, 4], Some("\"v1\"")));
        assert!(cache.get("https://ex/a.tif", 0, 4, None).is_some());

        // 9-byte response exceeds 8-byte budget, but still carries ETag "v2" -> must invalidate "v1".
        cache.insert("https://ex/a.tif", 0, &mk_resp(&[9u8; 9], Some("\"v2\"")));
        assert!(cache.get("https://ex/a.tif", 0, 4, None).is_none());
        assert_eq!(cache.used_bytes(), 0);
        assert_eq!(cache.invalidations(), 1);
    }

    #[test]
    fn etag_churn_and_eviction_keep_bookkeeping_bounded() {
        let mut cache = CompressedRangeCache::new(1);
        for i in 0..50 {
            let tag = format!("\"v{i}\"");
            cache.insert("https://ex/rot.tif", 0, &mk_resp(&[i as u8], Some(&tag)));
        }
        assert_eq!(cache.used_bytes(), 1);
        assert_eq!(cache.lru.len(), 1);

        for i in 0..50 {
            let uri = format!("https://ex/{i}.tif");
            cache.insert(&uri, 0, &mk_resp(&[i as u8], Some("\"v1\"")));
        }
        assert_eq!(cache.used_bytes(), 1);
        assert_eq!(cache.by_uri.len(), 1);
    }

    #[test]
    fn exact_capacity_eviction_preserves_version_and_invalidates_on_v2() {
        // Reproduces #1623: 1-span cache with A(v1) -> B(v1) -> B(v2) on one URI.
        let mut cache = CompressedRangeCache::new(4);
        let uri = "https://ex/gen.tif";
        cache.insert(uri, 0, &mk_resp(&[1, 1, 1, 1], Some("\"v1\"")));
        // Evicts A(v1) and inserts B(v1) at exact capacity.
        cache.insert(uri, 4, &mk_resp(&[2, 2, 2, 2], Some("\"v1\"")));
        assert_eq!(cache.used_bytes(), 4);
        assert_eq!(cache.get(uri, 4, 4, None).unwrap().bytes.as_ref(), &[2, 2, 2, 2]);

        // Now B(v2) arrives for the exact same offset: must invalidate B(v1) and store B(v2).
        cache.insert(uri, 4, &mk_resp(&[9, 9, 9, 9], Some("\"v2\"")));
        assert_eq!(cache.used_bytes(), 4);
        assert_eq!(cache.get(uri, 4, 4, None).unwrap().bytes.as_ref(), &[9, 9, 9, 9]);
        let v2 = RemoteValidator {
            etag: Some("\"v2\"".to_string()),
            last_modified: None,
        };
        assert_eq!(cache.get(uri, 4, 4, Some(&v2)).unwrap().bytes.as_ref(), &[9, 9, 9, 9]);
        let v1 = RemoteValidator {
            etag: Some("\"v1\"".to_string()),
            last_modified: None,
        };
        assert!(cache.get(uri, 4, 4, Some(&v1)).is_none());
    }

    #[test]
    fn tagged_and_untagged_transitions_invalidate_overlapping_spans_in_both_orders() {
        let mut cache = CompressedRangeCache::new(32);
        let uri = "https://ex/mix.tif";

        // Tagged -> untagged overlapping span must invalidate tagged span.
        cache.insert(uri, 0, &mk_resp(&[1, 2, 3, 4, 5, 6, 7, 8], Some("\"v1\"")));
        cache.insert(uri, 2, &mk_resp(&[9, 9, 9, 9], None));
        assert!(cache.get(uri, 0, 2, None).is_none());
        assert_eq!(cache.get(uri, 2, 4, None).unwrap().bytes.as_ref(), &[9, 9, 9, 9]);

        // Untagged -> tagged overlapping span must invalidate untagged span.
        cache.insert(uri, 4, &mk_resp(&[7, 7, 7, 7], Some("\"v2\"")));
        assert!(cache.get(uri, 2, 2, None).is_none());
        assert_eq!(cache.get(uri, 4, 4, None).unwrap().bytes.as_ref(), &[7, 7, 7, 7]);
    }

    #[test]
    fn late_older_fetch_cannot_clobber_newer_generation_1626() {
        let mut cache = CompressedRangeCache::new(64);
        let uri = "https://ex/race.tif";

        let ep_old = cache.begin_fetch();
        let ep_new = cache.begin_fetch();

        // Newer fetch finishes first and publishes v2.
        cache.insert_for_fetch(uri, 0, &mk_resp(&[2, 2, 2, 2], Some("\"v2\"")), ep_new);
        assert_eq!(cache.get(uri, 0, 4, None).unwrap().bytes.as_ref(), &[2, 2, 2, 2]);

        // Older fetch finishes last with v1: must NOT overwrite v2 or move unpinned lookups back!
        cache.insert_for_fetch(uri, 0, &mk_resp(&[1, 1, 1, 1], Some("\"v1\"")), ep_old);
        assert_eq!(cache.get(uri, 0, 4, None).unwrap().bytes.as_ref(), &[2, 2, 2, 2]);
        let v1 = RemoteValidator {
            etag: Some("\"v1\"".to_string()),
            last_modified: None,
        };
        assert!(cache.get(uri, 0, 4, Some(&v1)).is_none());

        // A duplicate, empty, or oversized response still confirms the resident generation (#2375).
        for confirmation in [&[2][..], &[], &[2; 5]] {
            let mut cache = CompressedRangeCache::new(4);
            cache.insert(uri, 0, &mk_resp(&[2], Some("v2")));
            let stale = cache.begin_fetch();
            cache.insert(uri, 0, &mk_resp(confirmation, Some("v2")));
            cache.insert_for_fetch(uri, 0, &mk_resp(&[1], Some("v1")), stale);
            assert_eq!(cache.get(uri, 0, 1, None).unwrap().bytes.as_ref(), &[2]);
        }

        // An empty response with a new ETag also fences out older in-flight v1 responses.
        let mut cache = CompressedRangeCache::new(4);
        let stale = cache.begin_fetch();
        cache.insert(uri, 0, &mk_resp(&[], Some("v2")));
        cache.insert_for_fetch(uri, 0, &mk_resp(&[1], Some("v1")), stale);
        assert!(cache.get(uri, 0, 1, None).is_none());
    }

    #[test]
    fn clear_rejects_late_pre_clear_insert_for_fetch_1665() {
        let mut cache = CompressedRangeCache::new(64);
        let uri = "https://ex/cleared.tif";

        let ep_pre = cache.begin_fetch();
        cache.clear();
        // Late response from pre-clear fetch must be ignored; cache stays empty.
        cache.insert_for_fetch(uri, 0, &mk_resp(&[1, 2, 3, 4], Some("\"v1\"")), ep_pre);
        assert_eq!(cache.used_bytes(), 0);
        assert!(cache.get(uri, 0, 4, None).is_none());

        // Post-clear fetch succeeds cleanly.
        let ep_post = cache.begin_fetch();
        cache.insert_for_fetch(uri, 0, &mk_resp(&[5, 6, 7, 8], Some("\"v2\"")), ep_post);
        assert_eq!(cache.used_bytes(), 4);
        assert_eq!(cache.get(uri, 0, 4, None).unwrap().bytes.as_ref(), &[5, 6, 7, 8]);
    }

    #[test]
    fn insert_for_fetch_overflow_is_noop_and_preserves_state_1665() {
        let mut cache = CompressedRangeCache::new(64);
        let uri = "https://ex/overflow.tif";

        let ep_seed = cache.begin_fetch();
        cache.insert_for_fetch(uri, 0, &mk_resp(&[1, 2, 3, 4], Some("\"v1\"")), ep_seed);
        assert_eq!(cache.used_bytes(), 4);

        // Overflowing range ends on insert_for_fetch and get must neither panic nor corrupt state.
        let ep_ovf = cache.begin_fetch();
        cache.insert_for_fetch(uri, u64::MAX, &mk_resp(&[9], Some("\"v1\"")), ep_ovf);
        cache.insert_for_fetch(uri, u64::MAX - 2, &mk_resp(&[9, 9, 9, 9], Some("\"v1\"")), ep_ovf);

        assert_eq!(cache.used_bytes(), 4);
        assert!(cache.get(uri, u64::MAX, 1, None).is_none());
        assert!(cache.get(uri, 1, u64::MAX, None).is_none());
        assert_eq!(cache.get(uri, 0, 4, None).unwrap().bytes.as_ref(), &[1, 2, 3, 4]);
    }

    #[test]
    fn multiple_clears_reject_all_pre_clear_fetches_1665() {
        let mut cache = CompressedRangeCache::new(64);
        let uri = "https://ex/multi-clear.tif";

        let ep0 = cache.begin_fetch();
        cache.clear();
        let ep1 = cache.begin_fetch();
        cache.clear();
        let ep2 = cache.begin_fetch();

        cache.insert_for_fetch(uri, 0, &mk_resp(&[1, 1], Some("\"v0\"")), ep0);
        cache.insert_for_fetch(uri, 0, &mk_resp(&[2, 2], Some("\"v1\"")), ep1);
        assert_eq!(cache.used_bytes(), 0);
        assert!(cache.get(uri, 0, 2, None).is_none());

        cache.insert_for_fetch(uri, 0, &mk_resp(&[3, 3], Some("\"v2\"")), ep2);
        assert_eq!(cache.used_bytes(), 2);
        assert_eq!(cache.get(uri, 0, 2, None).unwrap().bytes.as_ref(), &[3, 3]);
    }
}
