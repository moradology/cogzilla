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

/// Byte-bounded LRU cache of compressed HTTP range spans.
pub struct CompressedRangeCache {
    max_bytes: usize,
    used_bytes: usize,
    next_id: u64,
    /// Per-URI cached spans (typically 1..64 spans per active dataset).
    by_uri: FxHashMap<String, Vec<CachedSpan>>,
    /// Latest observed `(etag, last_modified)` per URI for stale-version invalidation.
    versions: FxHashMap<String, (Option<String>, Option<String>)>,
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
            versions: FxHashMap::default(),
            lru: VecDeque::new(),
            hits: 0,
            evictions: 0,
            invalidations: 0,
        }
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
        self.by_uri.clear();
        self.versions.clear();
        self.lru.clear();
        self.used_bytes = 0;
    }

    pub fn invalidate_uri(&mut self, uri: &str) {
        if let Some(spans) = self.by_uri.remove(uri) {
            for s in spans {
                self.used_bytes = self.used_bytes.saturating_sub(s.bytes.len());
                self.invalidations += 1;
            }
        }
        self.versions.remove(uri);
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
        let spans = self.by_uri.get(uri)?;
        let found = spans.iter().find(|s| {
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
        let hit_id = found.id;
        let hit_uri = found.uri.clone();
        self.hits += 1;
        // Refresh LRU position lazily by pushing a newer marker (stale markers are skipped on evict)
        self.lru.push_back((hit_id, hit_uri));
        Some(resp)
    }

    /// Insert a fetched compressed span `[start, start + bytes.len())` into the cache.
    pub fn insert(
        &mut self,
        uri: &str,
        start: u64,
        resp: &RangeResponse,
    ) {
        let len = resp.bytes.len();
        if self.max_bytes == 0 || len == 0 || len > self.max_bytes {
            return;
        }
        let Some(end) = start.checked_add(len as u64) else {
            return;
        };

        // Check validator change for this URI -> invalidate stale spans if changed
        let has_validator = resp.etag.is_some() || resp.last_modified.is_some();
        if has_validator {
            let incoming = (resp.etag.clone(), resp.last_modified.clone());
            if let Some(prev) = self.versions.get(uri)
                && prev != &incoming
            {
                self.invalidate_uri(uri);
            }
            self.versions.insert(uri.to_string(), incoming);
        }

        // Avoid storing duplicate identical span
        if let Some(spans) = self.by_uri.get(uri)
            && spans.iter().any(|s| s.start == start && s.end == end)
        {
            return;
        }

        self.evict_to_fit(len);
        if self.used_bytes + len > self.max_bytes {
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
        self.by_uri.entry(uri.to_string()).or_default().push(span);
        self.lru.push_back((id, uri.to_string()));
    }

    fn evict_to_fit(&mut self, incoming_bytes: usize) {
        while self.used_bytes.saturating_add(incoming_bytes) > self.max_bytes {
            let Some((id, uri)) = self.lru.pop_front() else {
                break;
            };
            let mut remove_uri = false;
            if let Some(spans) = self.by_uri.get_mut(&uri) {
                if let Some(pos) = spans.iter().position(|s| s.id == id) {
                    let removed = spans.swap_remove(pos);
                    self.used_bytes = self.used_bytes.saturating_sub(removed.bytes.len());
                    self.evictions += 1;
                }
                remove_uri = spans.is_empty();
            }
            if remove_uri {
                self.by_uri.remove(&uri);
            }
        }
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
        assert_eq!(cache.hits(), 1);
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
}
