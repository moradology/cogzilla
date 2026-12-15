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
use cogzilla_tiler::{RangeResponse, RemoteValidator, SourceEpochGate, SourceFetchHandle};
use rustc_hash::FxHashMap;

/// Default byte budget for the compressed-range reuse cache (16 MiB).
pub const DEFAULT_COMPRESSED_RANGE_CACHE_BYTES: usize = 16 * 1024 * 1024;

/// Generation-bound handle for an in-flight range fetch of a specific URI.
pub type RangeFetchHandle = SourceFetchHandle<String>;

#[derive(Clone)]
struct CachedSpan {
    id: u64,
    uri: String,
    start: u64,
    end: u64, // exclusive
    total_size: Option<u64>,
    bytes: Bytes,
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

impl UriEntry {
    fn matches_validator(&self, validator: Option<&RemoteValidator>) -> bool {
        let Some(v) = validator else {
            return true;
        };
        if let Some(ref want_etag) = v.etag
            && self.version.0.as_deref() != Some(want_etag.as_str())
        {
            return false;
        }
        if let Some(ref want_lm) = v.last_modified
            && self.version.1.as_deref() != Some(want_lm.as_str())
        {
            return false;
        }
        true
    }
}

/// Byte-bounded LRU cache of compressed HTTP range spans.
pub struct CompressedRangeCache {
    max_bytes: usize,
    used_bytes: usize,
    next_id: u64,
    /// Per-URI resident generation and cached spans (typically 1..64 spans per active dataset).
    by_uri: FxHashMap<String, UriEntry>,
    /// Per-source generation gate decoupling cache residency from publication authority (#2965).
    /// Capacity eviction drops resident bytes in `by_uri` without ever dropping in-flight
    /// handles' epoch barriers, and requires no bounded tombstone table.
    epoch_gate: SourceEpochGate<String>,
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
            by_uri: FxHashMap::default(),
            epoch_gate: SourceEpochGate::new(),
            lru: VecDeque::new(),
            hits: 0,
            evictions: 0,
            invalidations: 0,
        }
    }

    /// Issue a generation-bound fetch handle when starting an origin range request for `uri`.
    ///
    /// Pass the returned handle to [`Self::insert_for_fetch`] when the request finishes so a
    /// late-completing response from an older or invalidated request cannot overwrite a newer
    /// generation even after unbounded cache churn (#2965).
    pub fn begin_fetch(&mut self, uri: &str) -> RangeFetchHandle {
        self.epoch_gate.begin_fetch(uri.to_string())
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
        self.epoch_gate.clear();
        self.by_uri.clear();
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
        // Retire all pre-invalidation in-flight fetches for `uri` via the per-source
        // generation gate without touching unrelated URIs (#1820, #2965).
        self.epoch_gate.invalidate(&uri.to_string());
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
        if !entry.matches_validator(validator) {
            return None;
        }
        let found = entry
            .spans
            .iter_mut()
            .find(|s| s.start <= offset && end <= s.end)?;

        let rel_start = usize::try_from(offset - found.start).ok()?;
        let rel_end = usize::try_from(end - found.start).ok()?;
        if rel_end > found.bytes.len() {
            return None;
        }
        let resp = RangeResponse {
            bytes: found.bytes.slice(rel_start..rel_end),
            etag: entry.version.0.clone(),
            last_modified: entry.version.1.clone(),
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
        let handle = self.begin_fetch(uri);
        self.insert_for_fetch(uri, start, resp, &handle);
    }

    /// Insert a fetched compressed span produced by a request carrying `handle`.
    ///
    /// If `handle` was retired by [`Self::clear`] or [`Self::invalidate_uri`], or if a newer
    /// request has already published/confirmed a generation for `uri`, this stale completion is
    /// ignored so unpinned lookups never move backward to an older generation.
    pub fn insert_for_fetch(
        &mut self,
        uri: &str,
        start: u64,
        resp: &RangeResponse,
        handle: &RangeFetchHandle,
    ) {
        if handle.key().as_str() != uri || !self.epoch_gate.is_valid(handle) {
            return;
        }
        let fetch_epoch = handle.epoch();
        let len = resp.bytes.len();
        let Some(end) = start.checked_add(len as u64) else {
            return;
        };
        // Check generation changes before the size budget so even an oversized or empty response
        // invalidates stale spans from an older generation of the same URI (including tagged <->
        // untagged) and fences out older in-flight handles.
        let incoming = (resp.etag.clone(), resp.last_modified.clone());
        if let Some(entry) = self.by_uri.get_mut(uri) {
            if entry.version == incoming {
                entry.version_epoch = entry.version_epoch.max(fetch_epoch);
                self.epoch_gate.record_publish(handle);
            } else if fetch_epoch < entry.version_epoch
                || !self.epoch_gate.is_latest_or_equal(handle)
            {
                return;
            } else {
                self.remove_uri_spans(uri);
                self.epoch_gate.record_publish(handle);
            }
        } else if !self.epoch_gate.is_latest_or_equal(handle) {
            return;
        } else if self.max_bytes > 0 {
            self.epoch_gate.record_publish(handle);
        }

        if self.max_bytes == 0 || len == 0 || len > self.max_bytes {
            return;
        }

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
            bytes: resp.bytes.clone(),
        };
        self.used_bytes += len;
        let entry = self
            .by_uri
            .entry(uri.to_string())
            .or_insert_with(|| UriEntry {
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
            if remove_uri {
                self.by_uri.remove(&uri);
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
