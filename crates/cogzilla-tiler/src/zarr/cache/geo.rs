use cogzilla_io::{EntryBudget, StampedMapEvictTarget, SyncMap};
use cogzilla_zarr::{
    ArrayMeta, CoordValues, GroupView, MultiscalePyramid, ZarrError, ZarrGeo, ZarrHierarchy,
    ZarrStore, read_coord_1d_values, resolve_geo,
};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use super::{MAX_ZARR_GEO_CACHE_ENTRIES, ZarrCaches, ZarrSourceRevision};

/// Maximum estimated memory size of a single 1-D coordinate array cached in [`ZarrGeoCache`].
const MAX_CACHED_COORD_1D_BYTES: usize = 16 * 1024 * 1024;
/// Aggregate byte cap for all 1-D coordinate arrays cached in a single [`ZarrGeoCache`].
const MAX_CACHED_COORD_1D_TOTAL_BYTES: usize = 32 * 1024 * 1024;

struct ZarrGeoEntry {
    value: Arc<ZarrGeo>,
    last_used: AtomicU64,
}

/// Per-store-validator bounded LRU cache of resolved [`ZarrGeo`] (1D rectilinear lookup tables
/// and 2D curvilinear 16x16-patch BVH spatial indexes, #820) keyed by `(group_path, variable)`.
pub struct ZarrGeoCache {
    map: SyncMap<(String, String), ZarrGeoEntry>,
    pub(super) epoch_gate: cogzilla_io::EpochGate<(String, String)>,
    /// Per-store-validator cache of discovered [`MultiscalePyramid`] keyed by `variable.unwrap_or("")` (#956).
    pub(super) multiscales: SyncMap<String, Option<Arc<MultiscalePyramid>>>,
    /// Per-store-validator singleflighted cache of decoded 1-D non-spatial coordinate arrays
    /// (e.g. `time`, `band`, `init_time`, `lead_time`) keyed by array prefix.
    pub(super) coord_1d: SyncMap<String, Arc<CoordValues>>,
    coord_1d_bytes: AtomicUsize,
    /// Per-generation overlay of probed `V3Unlistable` hierarchies keyed by `var_path`.
    /// Scoped to [`ZarrGeoCache`] so TTL expiry automatically invalidates child metadata,
    /// concurrent variable probes never overwrite one another, and the base hierarchy remains
    /// unmutated for implicit variable selection.
    pub(super) probed_vars: SyncMap<String, Option<Arc<ZarrHierarchy>>>,
    pub(super) coord_gate: cogzilla_io::EpochGate<String>,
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
            epoch_gate: cogzilla_io::EpochGate::new(),
            multiscales: SyncMap::new(),
            coord_1d: SyncMap::new(),
            coord_1d_bytes: AtomicUsize::new(0),
            probed_vars: SyncMap::new(),
            coord_gate: cogzilla_io::EpochGate::new(),
            budget: EntryBudget::new(max_entries.max(1) as u64),
        }
    }

    #[cfg(test)]
    pub(crate) fn inflight_len(&self) -> usize {
        self.epoch_gate.inflight_len()
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.len() == 0
    }

    pub(crate) fn clear_epoch(&self) -> u64 {
        self.epoch_gate.epoch()
    }

    pub fn clear(&self) {
        self.epoch_gate.clear_with(|| {
            self.map.clear();
            self.multiscales.clear();
        });
        self.coord_gate.clear_with(|| {
            self.coord_1d.clear();
        });
    }

    pub(crate) fn get(&self, key: &(String, String)) -> Option<Arc<ZarrGeo>> {
        self.map.with_value(key, |entry| {
            self.budget.touch_hit(&entry.last_used);
            Arc::clone(&entry.value)
        })
    }

    pub(crate) fn insert_if_epoch(
        &self,
        expected_epoch: u64,
        key: (String, String),
        value: Arc<ZarrGeo>,
    ) -> bool {
        let Some(stamp) = self.epoch_gate.publish_if(expected_epoch, || {
            let stamp = self.budget.touch();
            self.map.insert(
                key,
                ZarrGeoEntry {
                    value,
                    last_used: AtomicU64::new(stamp),
                },
            );
            stamp
        }) else {
            return false;
        };
        let target = StampedMapEvictTarget::count_bounded(&self.map, |e| &e.last_used);
        self.budget
            .evict_after_insert(&target, || self.map.len() as u64, stamp);
        true
    }

    pub(crate) fn insert_multiscale_if_epoch(
        &self,
        expected_epoch: u64,
        var_key: String,
        value: Option<Arc<MultiscalePyramid>>,
    ) {
        self.epoch_gate.publish_exclusive_if(expected_epoch, || {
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
                .and_then(|root_g| {
                    MultiscalePyramid::discover(hierarchy, &root_g, variable)
                        .ok()
                        .flatten()
                })
                .map(Arc::new);
            gc.insert_multiscale_if_epoch(start_epoch, var_key.to_string(), discovered.clone());
            return discovered;
        }
        hierarchy
            .group(None)
            .ok()
            .and_then(|root_g| {
                MultiscalePyramid::discover(hierarchy, &root_g, variable)
                    .ok()
                    .flatten()
            })
            .map(Arc::new)
    }

    /// Cache for values derived from coordinate chunks, or `None` when they must be read afresh.
    ///
    /// Local mutable stores only track metadata mtimes, so they bypass coordinate caching to
    /// observe in-place coordinate chunk replacements immediately.
    fn coord_cache_for(
        &self,
        url: Option<&str>,
        revision: &ZarrSourceRevision,
    ) -> Option<Arc<ZarrGeoCache>> {
        url.filter(|u| !u.is_empty() && !revision.is_local_mutable())
            .and_then(|u| self.hierarchies.geo_cache_for(u, revision))
    }

    /// Resolve [`ZarrGeo`] for `(group_path, variable)` using the per-store `ZarrGeoCache`
    /// inside `ZarrHierarchyCache` so 1D rectilinear tables and 2D curvilinear 16x16-patch
    /// BVHs are built once per store validator. Local mutable stores bypass the cache.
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
        let Some(gc) = self.coord_cache_for(url, revision) else {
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
        let flight = loop {
            let flight = gc.epoch_gate.lock_flight(&key).await;
            if let Some(hit) = gc.get(&key) {
                self.metrics.geo_cache_hits.fetch_add(1, Ordering::Relaxed);
                return Ok(hit);
            }
            if gc.epoch_gate.epoch() == flight.epoch() {
                break flight;
            }
        };
        let start_epoch = flight.epoch();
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

    /// Singleflight and persist [`ZarrHierarchy::probe_variable`] for unconsolidated, unlistable
    /// stores so concurrent cold tiles and subsequent pan tiles reuse the probed variable and
    /// sibling coordinate metadata without re-issuing upstream GETs (including 404 probes).
    pub(crate) async fn ensure_variable_probed_cached<Z: ZarrStore>(
        &self,
        url: Option<&str>,
        revision: &ZarrSourceRevision,
        store: &Z,
        hierarchy: Arc<ZarrHierarchy>,
        group_path: Option<&str>,
        variable: Option<&str>,
    ) -> Result<Arc<ZarrHierarchy>, ZarrError> {
        if !hierarchy.is_unlistable() {
            return Ok(hierarchy);
        }
        let Some(var_name) = variable.map(str::trim).filter(|s| !s.is_empty()) else {
            return Ok(hierarchy);
        };
        let group_norm = group_path.unwrap_or("").trim_matches('/');
        let var_path = if group_norm.is_empty() {
            var_name.to_string()
        } else {
            format!("{group_norm}/{var_name}")
        };
        if hierarchy.array(&var_path).is_some() {
            return Ok(hierarchy);
        }
        let gc_opt = url
            .filter(|u| !u.is_empty())
            .and_then(|u| self.hierarchies.geo_cache_for(u, revision));
        let Some(gc) = gc_opt else {
            let mut probed = (*hierarchy).clone();
            return if probed.probe_variable(store, group_path, var_name).await? {
                Ok(Arc::new(probed))
            } else {
                Ok(hierarchy)
            };
        };
        if let Some(hit) = gc.probed_vars.with_value(&var_path, Clone::clone) {
            return Ok(hit.unwrap_or(hierarchy));
        }
        let probe_key = format!("#probe:{var_path}");
        let flight = gc.coord_gate.lock_flight(&probe_key).await;
        if let Some(hit) = gc.probed_vars.with_value(&var_path, Clone::clone) {
            return Ok(hit.unwrap_or(hierarchy));
        }
        let start_epoch = flight.epoch();
        let mut probed = (*hierarchy).clone();
        let found = probed.probe_variable(store, group_path, var_name).await?;
        let updated = found.then(|| Arc::new(probed));
        gc.coord_gate.publish_exclusive_if(start_epoch, || {
            if gc.probed_vars.len() < MAX_ZARR_GEO_CACHE_ENTRIES {
                gc.probed_vars.insert(var_path, updated.clone());
            }
        });
        Ok(updated.unwrap_or(hierarchy))
    }

    /// Read and cache a 1-D Zarr coordinate array (e.g. `time`, `band`, `init_time`, `lead_time`)
    /// per `(url, revision, coord_prefix)` with singleflight deduplication.
    pub(crate) async fn read_coord_1d_cached<Z: ZarrStore>(
        &self,
        url: Option<&str>,
        revision: &ZarrSourceRevision,
        store: &Z,
        coord_prefix: &str,
        coord_meta: &ArrayMeta,
    ) -> Result<Arc<CoordValues>, ZarrError> {
        let Some(gc) = self.coord_cache_for(url, revision) else {
            return Ok(Arc::new(
                read_coord_1d_values(store, coord_prefix, coord_meta).await?,
            ));
        };
        if let Some(hit) = gc.coord_1d.with_value(coord_prefix, Arc::clone) {
            return Ok(hit);
        }
        let key = coord_prefix.to_string();
        let flight = loop {
            let flight = gc.coord_gate.lock_flight(&key).await;
            if let Some(hit) = gc.coord_1d.with_value(coord_prefix, Arc::clone) {
                return Ok(hit);
            }
            if gc.coord_gate.epoch() == flight.epoch() {
                break flight;
            }
        };
        let start_epoch = flight.epoch();
        let vals = Arc::new(read_coord_1d_values(store, coord_prefix, coord_meta).await?);
        let est = coord_values_est_bytes(&vals);
        if est <= MAX_CACHED_COORD_1D_BYTES {
            gc.coord_gate.publish_exclusive_if(start_epoch, || {
                if gc.coord_1d.len() < MAX_ZARR_GEO_CACHE_ENTRIES
                    && gc
                        .coord_1d_bytes
                        .load(Ordering::Relaxed)
                        .saturating_add(est)
                        <= MAX_CACHED_COORD_1D_TOTAL_BYTES
                    && !gc.coord_1d.contains_key(&key)
                {
                    gc.coord_1d_bytes.fetch_add(est, Ordering::Relaxed);
                    gc.coord_1d.insert(key, Arc::clone(&vals));
                }
            });
        }
        Ok(vals)
    }
}

fn coord_values_est_bytes(vals: &CoordValues) -> usize {
    match vals {
        CoordValues::Numeric(v) => v.len().saturating_mul(8),
        CoordValues::Int64(v) => v.len().saturating_mul(8),
        CoordValues::Uint64(v) => v.len().saturating_mul(8),
        CoordValues::MaskedInteger(v) => v.len().saturating_mul(24),
        CoordValues::String(v) => v
            .iter()
            .map(|s| s.len().saturating_add(std::mem::size_of::<String>()))
            .fold(0usize, usize::saturating_add),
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
