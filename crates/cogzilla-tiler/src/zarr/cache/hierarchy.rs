use cogzilla_io::{EntryBudget, StampedMapEvictTarget, SyncMap};
use cogzilla_zarr::{ZarrHierarchy, ZarrStore};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use cogzilla_io::ByteStore;
use cogzilla_zarr::RefsGeneration;

use super::{DataGeneration, Timestamp, ZarrGeoCache, ZarrRootRevision, ZarrSourceRevision};
use crate::zarr::store_adapter::ByteStoreZarrAdapter;

static STORE_GENERATION_SEQ: AtomicU64 = AtomicU64::new(1);

/// Next process-unique sequence number for [`OpenId`](super::OpenId)s and
/// [`DataGeneration`]s.
#[inline]
pub(crate) fn next_store_generation() -> u64 {
    STORE_GENERATION_SEQ.fetch_add(1, Ordering::Relaxed)
}

/// What a [`CachedZarrStore`] entry is backed by. Each variant carries exactly the state its
/// [`ZarrSourceRevision`] is derived from, so a revalidator without a Parquet revision, or a
/// mutable data generation over a virtual store, cannot be represented.
pub(crate) enum CachedSource {
    /// Icechunk snapshot store (content-addressed; never rotates in place).
    Icechunk {
        store: Arc<dyn ZarrStore>,
        snapshot_id: Arc<str>,
        config_digest: Option<Arc<str>>,
    },
    /// Kerchunk JSON manifest (local or remote) identified by its root revision.
    KerchunkJson {
        store: Arc<dyn ZarrStore>,
        root: ZarrRootRevision,
    },
    /// Kerchunk Parquet reference store whose partitions revalidate independently of the root.
    ParquetRefs {
        store: Arc<dyn ZarrStore>,
        revalidator: Arc<dyn super::ParquetRefsRevalidator>,
        root: ZarrRootRevision,
        refs_generation: RefsGeneration,
    },
    /// Plain local filesystem Zarr store identified by its root validator.
    #[cfg_attr(
        not(all(feature = "native-io", not(target_arch = "wasm32"))),
        allow(dead_code)
    )]
    LocalRoot(ZarrRootRevision),
    /// Plain byte-store Zarr whose data generation advances on every TTL renewal (#1703).
    Mutable {
        root: ZarrRootRevision,
        data_generation: DataGeneration,
    },
}

impl CachedSource {
    /// Virtual source for a store opened over a root, Parquet-backed when `revalidator` is set.
    pub(crate) fn virtual_over_root(
        store: Arc<dyn ZarrStore>,
        revalidator: Option<Arc<dyn super::ParquetRefsRevalidator>>,
        root: ZarrRootRevision,
    ) -> Self {
        match revalidator {
            Some(revalidator) => Self::ParquetRefs {
                store,
                refs_generation: RefsGeneration(revalidator.refs_generation()),
                revalidator,
                root,
            },
            None => Self::KerchunkJson { store, root },
        }
    }

    pub(crate) fn revision(&self) -> ZarrSourceRevision {
        match self {
            Self::Icechunk {
                snapshot_id,
                config_digest,
                ..
            } => ZarrSourceRevision::Icechunk {
                snapshot_id: Arc::clone(snapshot_id),
                config_digest: config_digest.clone(),
            },
            Self::KerchunkJson { root, .. } | Self::LocalRoot(root) => {
                ZarrSourceRevision::Root(root.clone())
            }
            Self::ParquetRefs {
                root,
                refs_generation,
                ..
            } => ZarrSourceRevision::ParquetRefs {
                root: root.clone(),
                refs_generation: *refs_generation,
            },
            Self::Mutable {
                root,
                data_generation,
            } => ZarrSourceRevision::Mutable {
                root: root.clone(),
                data_generation: *data_generation,
            },
        }
    }

    /// Allocation-free `self.revision() == *rev`.
    pub(crate) fn revision_eq(&self, rev: &ZarrSourceRevision) -> bool {
        match (self, rev) {
            (
                Self::Icechunk {
                    snapshot_id: a,
                    config_digest: ad,
                    ..
                },
                ZarrSourceRevision::Icechunk {
                    snapshot_id: b,
                    config_digest: bd,
                },
            ) => a == b && ad == bd,
            (
                Self::KerchunkJson { root, .. } | Self::LocalRoot(root),
                ZarrSourceRevision::Root(b),
            ) => root == b,
            (
                Self::ParquetRefs {
                    root,
                    refs_generation,
                    ..
                },
                ZarrSourceRevision::ParquetRefs {
                    root: b,
                    refs_generation: bg,
                },
            ) => root == b && refs_generation == bg,
            (
                Self::Mutable {
                    root,
                    data_generation,
                },
                ZarrSourceRevision::Mutable {
                    root: b,
                    data_generation: bg,
                },
            ) => root == b && data_generation == bg,
            _ => false,
        }
    }

    pub(crate) fn root(&self) -> Option<&ZarrRootRevision> {
        match self {
            Self::Icechunk { .. } => None,
            Self::KerchunkJson { root, .. }
            | Self::ParquetRefs { root, .. }
            | Self::LocalRoot(root)
            | Self::Mutable { root, .. } => Some(root),
        }
    }

    pub(crate) fn virtual_store(&self) -> Option<&Arc<dyn ZarrStore>> {
        match self {
            Self::Icechunk { store, .. }
            | Self::KerchunkJson { store, .. }
            | Self::ParquetRefs { store, .. } => Some(store),
            Self::LocalRoot(_) | Self::Mutable { .. } => None,
        }
    }
}

#[cfg_attr(target_arch = "wasm32", allow(clippy::arc_with_non_send_sync))]
fn fresh_geo_cache() -> Arc<ZarrGeoCache> {
    Arc::new(ZarrGeoCache::default())
}

/// Cached opened Zarr hierarchy + its [`CachedSource`] + per-revision [`ZarrGeoCache`].
///
/// `source` only advances through the `on_*` transitions, which replace `geo_cache` whenever the
/// derived revision moves, so coordinates are never served from a previous revision.
pub(crate) struct CachedZarrStore {
    pub(crate) hierarchy: Arc<ZarrHierarchy>,
    source: CachedSource,
    geo_cache: Arc<ZarrGeoCache>,
    pub(crate) mount_id: Option<u64>,
    pub(crate) fetched_at: Timestamp,
    pub(crate) last_used: AtomicU64,
}

impl std::fmt::Debug for CachedZarrStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CachedZarrStore")
            .field("revision", &self.source.revision())
            .field("has_virtual_store", &self.source.virtual_store().is_some())
            .field("geo_cache", &self.geo_cache)
            .finish_non_exhaustive()
    }
}

impl CachedZarrStore {
    pub(crate) fn new(hierarchy: Arc<ZarrHierarchy>, source: CachedSource, stamp: u64) -> Self {
        Self {
            hierarchy,
            source,
            geo_cache: fresh_geo_cache(),
            mount_id: None,
            fetched_at: Timestamp::now(),
            last_used: AtomicU64::new(stamp),
        }
    }

    pub(crate) fn with_mount_id(mut self, mount_id: Option<u64>) -> Self {
        self.mount_id = mount_id;
        self
    }

    #[inline]
    pub(crate) fn revision(&self) -> ZarrSourceRevision {
        self.source.revision()
    }

    #[inline]
    pub(crate) fn root(&self) -> Option<&ZarrRootRevision> {
        self.source.root()
    }

    #[inline]
    pub(crate) fn source(&self) -> &CachedSource {
        &self.source
    }

    #[cfg(test)]
    pub(crate) fn geo_cache(&self) -> &Arc<ZarrGeoCache> {
        &self.geo_cache
    }

    pub(crate) fn parquet_revalidator(&self) -> Option<&Arc<dyn super::ParquetRefsRevalidator>> {
        match &self.source {
            CachedSource::ParquetRefs { revalidator, .. } => Some(revalidator),
            _ => None,
        }
    }

    /// Store handle for this entry: the virtual store, or `adapter` scoped to `revision`
    /// (which must be `self.revision()`).
    fn out_store<S: ByteStore>(
        &self,
        adapter: &ByteStoreZarrAdapter<S>,
        revision: &ZarrSourceRevision,
    ) -> ByteStoreZarrAdapter<S> {
        match self.source.virtual_store() {
            Some(vs) => ByteStoreZarrAdapter::Virtual(Arc::clone(vs)),
            None => adapter.with_revision(revision),
        }
    }

    /// `(out_store, hierarchy, revision)` cache-hit triple, deriving the revision once.
    pub(crate) fn hit<S: ByteStore>(
        &self,
        adapter: &ByteStoreZarrAdapter<S>,
    ) -> (
        ByteStoreZarrAdapter<S>,
        Arc<ZarrHierarchy>,
        ZarrSourceRevision,
    ) {
        let revision = self.revision();
        (
            self.out_store(adapter, &revision),
            Arc::clone(&self.hierarchy),
            revision,
        )
    }

    /// Root revalidated after TTL expiry: refresh `fetched_at` and, for [`CachedSource::Mutable`],
    /// advance the data generation and rotate the geo cache (#1703). Returns `true` iff the
    /// revision advanced.
    pub(crate) fn on_ttl_expiry(&mut self) -> bool {
        self.fetched_at = Timestamp::now();
        let CachedSource::Mutable {
            data_generation, ..
        } = &mut self.source
        else {
            return false;
        };
        *data_generation = DataGeneration(next_store_generation());
        self.geo_cache = fresh_geo_cache();
        true
    }

    /// Parquet references revalidated by `reval`: adopt its current refs generation, rotating
    /// the geo cache iff it moved. Returns `true` iff the revision advanced; a non-Parquet entry
    /// or a different revalidator is left untouched.
    pub(crate) fn on_refs_revalidated(
        &mut self,
        reval: &Arc<dyn super::ParquetRefsRevalidator>,
    ) -> bool {
        let CachedSource::ParquetRefs {
            revalidator,
            refs_generation,
            ..
        } = &mut self.source
        else {
            return false;
        };
        if !Arc::ptr_eq(revalidator, reval) {
            return false;
        }
        let next = RefsGeneration(reval.refs_generation());
        if *refs_generation == next {
            return false;
        }
        *refs_generation = next;
        self.geo_cache = fresh_geo_cache();
        true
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
            .publish_if(expected_epoch, || {
                self.insert_and_evict(key, entry, max_entries)
            })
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
            if entry.root() != Some(expected_root)
                || !entry
                    .parquet_revalidator()
                    .is_some_and(|cur| Arc::ptr_eq(cur, reval))
            {
                return None;
            }
            entry.on_refs_revalidated(reval);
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

    pub(crate) fn get_if<R>(
        &self,
        key: &str,
        f: impl FnOnce(&CachedZarrStore) -> Option<R>,
    ) -> Option<R> {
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
                    entry
                        .source
                        .revision_eq(revision)
                        .then(|| Arc::clone(&entry.geo_cache))
                })
                .flatten();
        }
        self.map
            .with_value(url, |entry| {
                entry
                    .source
                    .revision_eq(revision)
                    .then(|| Arc::clone(&entry.geo_cache))
            })
            .flatten()
    }

    pub(crate) fn cached_remote_root_object(&self, url: &str) -> Option<super::RootObject> {
        self.map
            .with_value(url, |entry| match entry.root() {
                Some(super::ZarrRootRevision::Remote { object, .. }) => Some(*object),
                _ => None,
            })
            .flatten()
    }
}
