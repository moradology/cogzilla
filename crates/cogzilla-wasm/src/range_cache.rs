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
mod tests;
