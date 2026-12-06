use cogzilla_io::SingleflightLruCache;
use std::sync::Arc;
use std::time::Duration;

use super::{MAX_ZARR_REF_CACHE_ENTRIES, Timestamp};

#[derive(Clone)]
struct CachedZarrRef {
    snapshot_id: String,
    fetched_at: Timestamp,
    immutable: bool,
}

impl std::fmt::Debug for CachedZarrRef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CachedZarrRef")
            .field("snapshot_id", &self.snapshot_id)
            .field("immutable", &self.immutable)
            .finish_non_exhaustive()
    }
}

impl CachedZarrRef {
    fn is_fresh(&self, is_remote: bool, ttl: Duration) -> bool {
        self.immutable || (is_remote && ttl > Duration::ZERO && self.fetched_at.elapsed() < ttl)
    }
}

/// Bounded LRU cache of resolved Icechunk snapshot IDs for snapshot refs and TTL-bounded tag and
/// branch refs, deduplicated per ref key via [`SingleflightLruCache`].
pub struct ZarrRefCache {
    inner: SingleflightLruCache<CachedZarrRef>,
}

impl Default for ZarrRefCache {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for ZarrRefCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ZarrRefCache")
            .field("len", &self.inner.len())
            .finish_non_exhaustive()
    }
}

impl ZarrRefCache {
    pub fn new() -> Self {
        Self::with_capacity(MAX_ZARR_REF_CACHE_ENTRIES)
    }

    pub(crate) fn with_capacity(max_entries: usize) -> Self {
        Self {
            inner: SingleflightLruCache::new(max_entries.max(1) as u64),
        }
    }

    pub fn len(&self) -> usize {
        self.inner.len()
    }

    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    pub fn get_fresh(&self, key: &str, is_remote: bool, ttl: Duration) -> Option<String> {
        self.inner
            .get(key)
            .filter(|e| e.is_fresh(is_remote, ttl))
            .map(|e| e.snapshot_id)
    }

    pub fn insert(&self, key: String, snapshot_id: String, immutable: bool) {
        self.inner.put(
            Arc::from(key),
            CachedZarrRef {
                snapshot_id,
                fetched_at: Timestamp::now(),
                immutable,
            },
            1,
        );
    }

    pub async fn get_or_try_resolve<E, F, Fut>(
        &self,
        key: &str,
        is_remote: bool,
        ttl: Duration,
        immutable: bool,
        resolve: F,
    ) -> Result<String, E>
    where
        F: FnOnce() -> Fut,
        Fut: std::future::Future<Output = Result<String, E>>,
    {
        if !immutable && (!is_remote || ttl.is_zero()) {
            return resolve().await;
        }
        match self
            .inner
            .get_or_try_refresh(
                key,
                |_, _| 1,
                |e| e.is_fresh(is_remote, ttl),
                |_| async move {
                    Ok(Some(CachedZarrRef {
                        snapshot_id: resolve().await?,
                        fetched_at: Timestamp::now(),
                        immutable,
                    }))
                },
            )
            .await?
        {
            Some(entry) => Ok(entry.snapshot_id),
            None => unreachable!("get_or_try_refresh always wraps resolved ref in Some"),
        }
    }

    pub fn clear(&self) {
        self.inner.clear();
    }
}
