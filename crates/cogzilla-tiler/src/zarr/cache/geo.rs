use cogzilla_io::{EntryBudget, StampedMapEvictTarget, SyncMap};
use cogzilla_zarr::{
    ArrayMeta, GroupView, MultiscalePyramid, ZarrError, ZarrGeo, ZarrHierarchy, ZarrStore,
    resolve_geo,
};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use super::{MAX_ZARR_GEO_CACHE_ENTRIES, ZarrCaches, ZarrSourceRevision};

struct ZarrGeoEntry {
    value: Arc<ZarrGeo>,
    last_used: AtomicU64,
}

/// Per-store-validator bounded LRU cache of resolved [`ZarrGeo`] (1D rectilinear lookup tables
/// and 2D curvilinear 16x16-patch BVH spatial indexes, #820) keyed by `(group_path, variable)`.
pub struct ZarrGeoCache {
    map: SyncMap<(String, String), ZarrGeoEntry>,
    pub(super) epoch_guard: crate::epoch_guard::EpochGuard<(String, String)>,
    /// Per-store-validator cache of discovered [`MultiscalePyramid`] keyed by `variable.unwrap_or("")` (#956).
    pub(super) multiscales: SyncMap<String, Option<Arc<MultiscalePyramid>>>,
    budget: EntryBudget,
}

impl Default for ZarrGeoCache {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for ZarrGeoCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ZarrGeoCache")
            .field("len", &self.map.len())
            .finish_non_exhaustive()
    }
}

impl ZarrGeoCache {
    pub fn new() -> Self {
        Self::with_capacity(MAX_ZARR_GEO_CACHE_ENTRIES)
    }

    pub(crate) fn with_capacity(max_entries: usize) -> Self {
        Self {
            map: SyncMap::new(),
            epoch_guard: crate::epoch_guard::EpochGuard::new(),
            multiscales: SyncMap::new(),
            budget: EntryBudget::new(max_entries.max(1) as u64),
        }
    }

    #[cfg(test)]
    pub(crate) fn inflight_len(&self) -> usize {
        self.epoch_guard.inflight_len()
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.len() == 0
    }

    pub(crate) fn clear_epoch(&self) -> u64 {
        self.epoch_guard.epoch()
    }

    pub fn clear(&self) {
        self.epoch_guard.clear_with(|| {
            self.map.clear();
            self.multiscales.clear();
        });
    }

    fn enroll_with_epoch(&self, key: (String, String)) -> (u64, cogzilla_io::FlightLockGuard<'_, (String, String)>) {
        self.epoch_guard.enroll(key)
    }

    pub(crate) fn get(&self, key: &(String, String)) -> Option<Arc<ZarrGeo>> {
        self.map.with_value(key, |entry| {
            self.budget.touch_hit(&entry.last_used);
            Arc::clone(&entry.value)
        })
    }

    pub(crate) fn insert_if_epoch(&self, expected_epoch: u64, key: (String, String), value: Arc<ZarrGeo>) -> bool {
        let Some(stamp) = self.epoch_guard.publish_if_epoch(expected_epoch, || {
            let stamp = self.budget.touch();
            self.map.insert(key, ZarrGeoEntry { value, last_used: AtomicU64::new(stamp) });
            stamp
        }) else {
            return false;
        };
        let target = StampedMapEvictTarget::count_bounded(&self.map, |e| &e.last_used);
        self.budget
            .evict_after_insert(&target, || self.map.len() as u64, stamp);
        true
    }

    pub(crate) fn insert_multiscale_if_epoch(&self, expected_epoch: u64, var_key: String, value: Option<Arc<MultiscalePyramid>>) {
        self.epoch_guard.publish_exclusive_if_epoch(expected_epoch, || {
            if self.multiscales.len() < MAX_ZARR_GEO_CACHE_ENTRIES {
                self.multiscales.insert(var_key, value);
            }
        });
    }

    #[cfg(test)]
    pub(crate) fn insert(&self, key: (String, String), value: Arc<ZarrGeo>) {
        self.insert_if_epoch(self.clear_epoch(), key, value);
    }
}

impl ZarrCaches {
    /// Discover and cache the root [`MultiscalePyramid`] for `(url, revision, variable)`.
    /// Caches negative (`None`) results too so non-multiscale stores skip re-walking root attrs.
    pub(crate) fn discover_multiscale_cached(
        &self,
        url: Option<&str>,
        revision: &ZarrSourceRevision,
        hierarchy: &ZarrHierarchy,
        variable: Option<&str>,
    ) -> Option<Arc<MultiscalePyramid>> {
        let var_key = variable.unwrap_or("");
        if let Some(gc) = url.and_then(|u| self.hierarchies.geo_cache_for(u, revision)) {
            if let Some(hit) = gc.multiscales.with_value(var_key, Clone::clone) {
                return hit;
            }
            let start_epoch = gc.clear_epoch();
            let discovered = hierarchy
                .group(None)
                .ok()
                .and_then(|root_g| MultiscalePyramid::discover(hierarchy, &root_g, variable).ok().flatten())
                .map(Arc::new);
            gc.insert_multiscale_if_epoch(start_epoch, var_key.to_string(), discovered.clone());
            return discovered;
        }
        hierarchy
            .group(None)
            .ok()
            .and_then(|root_g| MultiscalePyramid::discover(hierarchy, &root_g, variable).ok().flatten())
            .map(Arc::new)
    }

    /// Resolve [`ZarrGeo`] for `(group_path, variable)` using the per-store `ZarrGeoCache`
    /// inside `ZarrHierarchyCache` so 1D rectilinear tables and 2D curvilinear 16x16-patch
    /// BVHs are built once per store validator.
    pub(crate) async fn resolve_geo_cached<Z: ZarrStore>(
        &self,
        params: &ZarrGeoResolveParams<'_, Z>,
    ) -> Result<Arc<ZarrGeo>, ZarrError> {
        let ZarrGeoResolveParams {
            url,
            revision,
            store,
            group,
            group_path,
            variable,
            meta,
        } = *params;
        let Some(gc) = url.and_then(|u| self.hierarchies.geo_cache_for(u, revision)) else {
            self.metrics
                .geo_cache_misses
                .fetch_add(1, Ordering::Relaxed);
            return Ok(Arc::new(resolve_geo(store, group, meta).await?));
        };
        let key = (
            group_path.unwrap_or("").trim_matches('/').to_string(),
            variable.to_string(),
        );
        if let Some(hit) = gc.get(&key) {
            self.metrics.geo_cache_hits.fetch_add(1, Ordering::Relaxed);
            return Ok(hit);
        }
        let (start_epoch, _guard) = loop {
            let (epoch, mut guard) = gc.enroll_with_epoch(key.clone());
            guard.acquire().await;
            if let Some(hit) = gc.get(&key) {
                self.metrics.geo_cache_hits.fetch_add(1, Ordering::Relaxed);
                return Ok(hit);
            }
            if gc.clear_epoch() == epoch {
                break (epoch, guard);
            }
        };
        self.metrics
            .geo_cache_misses
            .fetch_add(1, Ordering::Relaxed);
        let resolved = resolve_geo(store, group, meta).await;
        match resolved {
            Ok(geo) => {
                let arc = Arc::new(geo);
                gc.insert_if_epoch(start_epoch, key, Arc::clone(&arc));
                Ok(arc)
            }
            Err(e) => Err(e),
        }
    }
}

/// Parameters for [`ZarrCaches::resolve_geo_cached`].
pub(crate) struct ZarrGeoResolveParams<'a, Z: ZarrStore> {
    pub(crate) url: Option<&'a str>,
    pub(crate) revision: &'a ZarrSourceRevision,
    pub(crate) store: &'a Z,
    pub(crate) group: &'a GroupView<'a>,
    pub(crate) group_path: Option<&'a str>,
    pub(crate) variable: &'a str,
    pub(crate) meta: &'a ArrayMeta,
}

impl<Z: ZarrStore> std::fmt::Debug for ZarrGeoResolveParams<'_, Z> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ZarrGeoResolveParams")
            .field("url", &self.url)
            .field("group_path", &self.group_path)
            .field("variable", &self.variable)
            .finish_non_exhaustive()
    }
}
