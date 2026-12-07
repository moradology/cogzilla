use cogzilla_io::{EntryBudget, StampedMapEvictTarget, SyncMap};
use cogzilla_zarr::{ZarrHierarchy, ZarrStore};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use super::{Timestamp, ZarrGeoCache, ZarrRootRevision, ZarrSourceRevision};

/// Cached opened Zarr hierarchy + optional layered virtual store + per-revision [`ZarrGeoCache`].
pub(crate) struct CachedZarrStore {
    pub(crate) hierarchy: Arc<ZarrHierarchy>,
    pub(crate) virtual_store: Option<Arc<dyn ZarrStore>>,
    pub(crate) parquet_revalidator:
        Option<Arc<dyn super::ParquetRefsRevalidator>>,
    pub(crate) revision: ZarrSourceRevision,
    pub(crate) geo_cache: Arc<ZarrGeoCache>,
    pub(crate) fetched_at: Timestamp,
    pub(crate) last_used: AtomicU64,
}

impl std::fmt::Debug for CachedZarrStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CachedZarrStore")
            .field("revision", &self.revision)
            .field("has_virtual_store", &self.virtual_store.is_some())
            .field("geo_cache", &self.geo_cache)
            .finish_non_exhaustive()
    }
}

pub(crate) type HierarchyFlightGuard<'a> = cogzilla_io::EpochFlight<'a, String>;

/// `EntryBudget`/`EvictTarget`-bounded + singleflight-deduplicated Zarr hierarchy cache.
pub struct ZarrHierarchyCache {
    map: SyncMap<String, CachedZarrStore>,
    /// Serializes miss-path epoch-checked publication against `clear()` without touching the
    /// warm hit path (#1663).
    epoch_gate: cogzilla_io::EpochGate<String>,
    budget: EntryBudget,
}

impl std::fmt::Debug for ZarrHierarchyCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ZarrHierarchyCache")
            .field("len", &self.map.len())
            .finish_non_exhaustive()
    }
}

impl Default for ZarrHierarchyCache {
    fn default() -> Self {
        Self::new()
    }
}

impl ZarrHierarchyCache {
    pub fn new() -> Self {
        Self {
            map: SyncMap::new(),
            epoch_gate: cogzilla_io::EpochGate::new(),
            budget: EntryBudget::new(crate::block_store::DEFAULT_MAX_OPEN_URIS as u64),
        }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.map.len()
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.map.len() == 0
    }

    #[inline(always)]
    pub fn inflight_len(&self) -> usize {
        self.epoch_gate.inflight_len()
    }

    #[inline(always)]
    pub(crate) fn clear_epoch(&self) -> u64 {
        self.epoch_gate.epoch()
    }

    pub fn clear(&self) {
        self.epoch_gate.clear_with(|| self.map.clear());
    }

    /// Remove a single cached hierarchy entry by store URL without flushing unrelated stores (#1686).
    #[inline]
    pub fn remove(&self, url: &str) {
        self.map.remove(url);
    }

    /// Return whether a cached hierarchy entry exists for `url`.
    #[inline]
    pub fn contains(&self, url: &str) -> bool {
        self.map.with_value(url, |_| ()).is_some()
    }

    pub(crate) fn insert_if_epoch(
        &self,
        expected_epoch: u64,
        key: String,
        entry: CachedZarrStore,
        max_entries: usize,
    ) -> bool {
        self.epoch_gate
            .publish_if(expected_epoch, || self.insert_and_evict(key, entry, max_entries))
            .is_some()
    }

    pub(crate) async fn lock_inflight(&self, url: &str) -> HierarchyFlightGuard<'_> {
        self.epoch_gate.lock_flight(&url.to_string()).await
    }

    pub(crate) fn commit_revalidated_refs<R>(
        &self,
        url: &str,
        expected_root: &ZarrRootRevision,
        reval: &Arc<dyn super::ParquetRefsRevalidator>,
        on_commit: impl FnOnce(&mut CachedZarrStore) -> R,
    ) -> Option<R> {
        self.get_mut_if(url, |entry| {
            if entry.revision.root() != Some(expected_root)
                || !entry
                    .parquet_revalidator
                    .as_ref()
                    .is_some_and(|cur| Arc::ptr_eq(cur, reval))
            {
                return None;
            }
            let revision = ZarrSourceRevision::ParquetRefs {
                root: expected_root.clone(),
                refs_generation: cogzilla_zarr::RefsGeneration(reval.refs_generation()),
            };
            if entry.revision != revision {
                entry.revision = revision;
                #[cfg_attr(target_arch = "wasm32", allow(clippy::arc_with_non_send_sync))]
                {
                    entry.geo_cache = Arc::new(ZarrGeoCache::default());
                }
            }
            self.touch(entry);
            Some(on_commit(entry))
        })
    }

    #[inline(always)]
    pub(crate) fn touch(&self, entry: &CachedZarrStore) {
        self.budget.touch_hit(&entry.last_used);
    }

    #[inline(always)]
    pub(crate) fn next_stamp(&self) -> u64 {
        self.budget.touch()
    }

    pub(crate) fn get_if<R>(&self, key: &str, f: impl FnOnce(&CachedZarrStore) -> Option<R>) -> Option<R> {
        self.map.with_value(key, f)?
    }

    pub(crate) fn get_mut_if<R>(
        &self,
        key: &str,
        f: impl FnOnce(&mut CachedZarrStore) -> Option<R>,
    ) -> Option<R> {
        self.map.with_value_mut(key, f)?
    }

    pub(crate) fn insert_and_evict(&self, key: String, entry: CachedZarrStore, max_entries: usize) {
        let stamp = entry.last_used.load(Ordering::Relaxed);
        self.budget.set_limit(max_entries as u64);
        self.map.insert(key, entry);
        let target = StampedMapEvictTarget::count_bounded(&self.map, |e| &e.last_used);
        self.budget
            .evict_after_insert(&target, || self.map.len() as u64, stamp);
    }

    pub fn geo_cache_for(
        &self,
        url: &str,
        revision: &ZarrSourceRevision,
    ) -> Option<Arc<ZarrGeoCache>> {
        if let ZarrSourceRevision::Icechunk { snapshot_id, .. } = revision {
            let hkey = format!("{url}#snap:{snapshot_id}");
            return self
                .map
                .with_value(&hkey, |entry| {
                    (entry.revision == *revision).then(|| Arc::clone(&entry.geo_cache))
                })
                .flatten();
        }
        self.map
            .with_value(url, |entry| {
                (entry.revision == *revision).then(|| Arc::clone(&entry.geo_cache))
            })
            .flatten()
    }

    pub(crate) fn hierarchy_for(
        &self,
        url: &str,
        revision: &ZarrSourceRevision,
    ) -> Option<Arc<ZarrHierarchy>> {
        let key = match revision {
            ZarrSourceRevision::Icechunk { snapshot_id, .. } => format!("{url}#snap:{snapshot_id}"),
            _ => url.to_string(),
        };
        self.map
            .with_value(&key, |entry| {
                (entry.revision == *revision).then(|| Arc::clone(&entry.hierarchy))
            })
            .flatten()
    }

    pub(crate) fn update_hierarchy_if_revision(
        &self,
        url: &str,
        revision: &ZarrSourceRevision,
        hierarchy: Arc<ZarrHierarchy>,
    ) {
        let key = match revision {
            ZarrSourceRevision::Icechunk { snapshot_id, .. } => format!("{url}#snap:{snapshot_id}"),
            _ => url.to_string(),
        };
        let _ = self.map.with_value_mut(&key, |entry| {
            if entry.revision == *revision {
                entry.hierarchy = hierarchy;
            }
        });
    }

    pub(crate) fn cached_remote_root_object(&self, url: &str) -> Option<super::RootObject> {
        self.map
            .with_value(url, |entry| match entry.revision.root() {
                Some(super::ZarrRootRevision::Remote { object, .. }) => Some(*object),
                _ => None,
            })
            .flatten()
    }
}
