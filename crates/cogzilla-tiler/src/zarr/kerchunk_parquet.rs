//! Pure-Rust VirtualiZarr / Kerchunk Parquet reference store reader (`#713`).
//!
//! Opens partitioned Kerchunk Parquet stores (`.zmetadata` with optional `"record_size"` +
//! `<var>/refs.<N>.parq` or `refs.<N>.parq`) via `parqour`, resolving chunks lazily:
//! - Opening reads only `.zmetadata` (0 Parquet files fetched up front).
//! - Resolving a chunk maps its C-order grid coordinate to `(file_idx, row_in_file)`, reads the
//!   Parquet footer in 1 suffix Range GET (cached), binary-searches the single containing RowGroup,
//!   fetches ONLY the projected `(path, offset, size, raw)` column ranges for that RowGroup via
//!   [`ZarrStore::get_ranges_for_key_validated`], and caches decoded RowGroup locations for nearby tile chunks.

use std::collections::VecDeque;
#[cfg(not(target_arch = "wasm32"))]
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use parqour::{DecodeOptions, ParquetError, ParquetFile, ReadError};
use rustc_hash::FxHashMap;
#[cfg(target_arch = "wasm32")]
use rustc_hash::FxHashSet;

#[cfg(target_arch = "wasm32")]
type ParquetKeyMap<K, V> = FxHashMap<K, V>;
#[cfg(not(target_arch = "wasm32"))]
type ParquetKeyMap<K, V> = HashMap<K, V>;

#[cfg(target_arch = "wasm32")]
type ParquetStrSet = FxHashSet<String>;
#[cfg(not(target_arch = "wasm32"))]
type ParquetStrSet = HashSet<String>;
use serde_json::Value;

use cogzilla_zarr::hierarchy::{
    BoxFuture, MaybeSend, MaybeSync, ZarrHierarchy, ZarrNode, ZarrStore,
};
use cogzilla_zarr::kerchunk::resolve_target_uri;
use cogzilla_zarr::virtual_store::{ChunkLocation, ChunkTarget, VirtualChunkResolver};
use cogzilla_zarr::{ChunkKeyEncoding, ZarrError};

use super::cache::ParquetRefsRevalidator;
use super::store_adapter::ByteStoreZarrAdapter;
pub use super::store_open::is_kerchunk_parquet_store;

pub const DEFAULT_PARQUET_RECORD_SIZE: u64 = 100_000;
const MAX_CACHED_FOOTERS: usize = 256;
const MAX_CACHED_ROW_GROUPS: usize = 32;

/// Async freshness probe for individual Kerchunk Parquet partition keys (`refs.<N>.parq`).
///
/// Implementations return `Some(validator)` when the partition exists with a comparable freshness
/// token (e.g. local `(mtime_ns, len, ino)` stamp or remote `ETag`/`Last-Modified`/`Content-Length`
/// tuple), or `None` when the partition does not exist or cannot be validated.
pub trait ParquetKeyValidator: MaybeSend + MaybeSync {
    fn probe_key<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Option<String>>;
}

#[derive(Debug, Clone)]
struct VarGrid {
    chunk_counts: Vec<u64>,
    key_encoding: ChunkKeyEncoding,
}

#[derive(Clone)]
struct CachedFooter {
    parq_key: String,
    validator: Option<String>,
    file: ParquetFile,
    rg_row_starts: Vec<u64>,
}

struct BoundedCache<K, V> {
    cap: usize,
    order: VecDeque<K>,
    map: ParquetKeyMap<K, V>,
}

impl<K: Eq + std::hash::Hash + Clone, V: Clone> BoundedCache<K, V> {
    fn new(cap: usize) -> Self {
        Self {
            cap: cap.max(1),
            order: VecDeque::new(),
            map: ParquetKeyMap::default(),
        }
    }

    fn get(&self, key: &K) -> Option<V> {
        self.map.get(key).cloned()
    }

    /// Insert `val`, returning the entry evicted to make room for it.
    fn insert(&mut self, key: K, val: V) -> Option<V> {
        if let std::collections::hash_map::Entry::Occupied(mut e) = self.map.entry(key.clone()) {
            e.insert(val);
            return None;
        }
        let mut evicted = None;
        while self.map.len() >= self.cap
            && let Some(old) = self.order.pop_front()
        {
            evicted = self.map.remove(&old);
        }
        self.order.push_back(key.clone());
        self.map.insert(key, val);
        evicted
    }

    fn retain_keys(&mut self, mut keep: impl FnMut(&K) -> bool) {
        self.map.retain(|k, _| keep(k));
        self.order.retain(|k| self.map.contains_key(k));
    }

    fn entries_snapshot(&self) -> Vec<(K, V)> {
        self.map
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect()
    }
}

type CachedRowGroupEntries = Arc<Vec<Option<ChunkLocation>>>;
type RowGroupCache = BoundedCache<(String, Option<String>, usize), CachedRowGroupEntries>;

/// Virtual Zarr v2 store backed by Kerchunk Parquet partition files (`refs.<N>.parq`).
pub struct ParquetRefStore<S> {
    inner: S,
    pub(super) working_mem: Option<Arc<cogzilla_rt::WorkingMemoryBudget>>,
    manifest_uri: String,
    record_size: u64,
    zmetadata_raw: Vec<u8>,
    hierarchy: ZarrHierarchy,
    /// Sorted descending by variable prefix length so nested paths match longest prefix first.
    vars: Vec<(String, VarGrid)>,
    footers: Mutex<BoundedCache<String, Option<Arc<CachedFooter>>>>,
    row_groups: Mutex<RowGroupCache>,
    key_validator: Option<Arc<dyn ParquetKeyValidator>>,
    /// Advances on invalidation (`revalidate_refs` / `SourceChanged`) and footer eviction; keys
    /// cached external target bytes and decoded chunks.
    generation: Arc<AtomicU64>,
    /// Advances only on true invalidation (`revalidate_refs` / `SourceChanged`), so footer
    /// capacity eviction during a multi-partition batch does not prevent later footers in the same
    /// batch from caching their freshness validators.
    invalidation_gen: AtomicU64,
    /// Set whenever a loaded `Some(_)` footer is evicted by capacity pressure, so the next
    /// [`Self::revalidate_refs`] retires external bytes that may have been cached for an evicted
    /// partition after its validator was dropped.
    evicted_positive_footer: AtomicBool,
    publish_lock: RwLock<()>,
}

impl<S> std::fmt::Debug for ParquetRefStore<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ParquetRefStore")
            .field("manifest_uri", &self.manifest_uri)
            .field("record_size", &self.record_size)
            .field("vars", &self.vars.len())
            .finish_non_exhaustive()
    }
}

/// Process-global monotonic sequence for Parquet reference generations so reopening after a
/// hierarchy eviction can never collide with an earlier `ParquetRefStore` instance's revision.
/// Every generation comes from [`next_refs_generation`], so no two transitions share one.
static PARQUET_REFS_GENERATION_SEQ: AtomicU64 = AtomicU64::new(1);

fn next_refs_generation() -> u64 {
    PARQUET_REFS_GENERATION_SEQ.fetch_add(1, Ordering::Relaxed)
}

impl<S: ZarrStore> ParquetRefStore<S> {
    /// Construct a [`ParquetRefStore`] from an already-fetched `.zmetadata` JSON payload.
    pub fn from_zmetadata_bytes(
        inner: S,
        manifest_uri: &str,
        zmetadata_bytes: &[u8],
    ) -> Result<Self, ZarrError> {
        let cons_val: Value = serde_json::from_slice(zmetadata_bytes)?;
        let record_size = match cons_val.get("record_size") {
            Some(Value::Number(n)) => n.as_u64().filter(|&v| v > 0).ok_or(ZarrError::BadField {
                field: "record_size",
                detail: format!("record_size must be a positive integer, got {n}"),
            })?,
            Some(other) => {
                return Err(ZarrError::BadField {
                    field: "record_size",
                    detail: format!("record_size must be a positive integer, got {other}"),
                });
            }
            None => DEFAULT_PARQUET_RECORD_SIZE,
        };

        let meta_map = cons_val
            .get("metadata")
            .and_then(Value::as_object)
            .ok_or(ZarrError::MissingField { field: "metadata" })?;
        let hierarchy =
            ZarrHierarchy::from_v2_meta_entries(meta_map.iter().map(|(k, v)| (k.as_str(), v)))?;

        let mut vars = Vec::new();
        for (path, node) in &hierarchy.nodes {
            if let ZarrNode::Array(meta) = node {
                let chunk_counts: Vec<u64> = meta
                    .shape
                    .iter()
                    .zip(&meta.chunk_shape)
                    .map(|(&s, &c)| if s == 0 { 0 } else { s.div_ceil(c.max(1)) })
                    .collect();
                vars.push((
                    path.clone(),
                    VarGrid {
                        chunk_counts,
                        key_encoding: meta.chunk_key.clone(),
                    },
                ));
            }
        }
        vars.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));

        Ok(Self {
            inner,
            manifest_uri: manifest_uri.to_string(),
            working_mem: None,
            record_size,
            zmetadata_raw: zmetadata_bytes.to_vec(),
            hierarchy,
            vars,
            footers: Mutex::new(BoundedCache::new(MAX_CACHED_FOOTERS)),
            row_groups: Mutex::new(BoundedCache::new(MAX_CACHED_ROW_GROUPS)),
            key_validator: None,
            generation: Arc::new(AtomicU64::new(next_refs_generation())),
            invalidation_gen: AtomicU64::new(0),
            evicted_positive_footer: AtomicBool::new(false),
            publish_lock: RwLock::new(()),
        })
    }

    /// Attach a per-partition freshness validator probe so [`Self::revalidate_refs`] can detect
    /// replaced `refs.<N>.parq` files without requiring `.zmetadata` to change.
    pub fn with_key_validator(mut self, validator: Arc<dyn ParquetKeyValidator>) -> Self {
        self.key_validator = Some(validator);
        self
    }

    /// Monotonic generation bumped whenever a cached `refs.<N>.parq` partition is found to have
    /// changed, or its footer is evicted so that a later change could not be detected.
    pub fn refs_generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    /// Move to a never-used generation. Callers hold `publish_lock` exclusively, or shared with
    /// the `footers` lock, so concurrent bumps cannot publish out of order.
    fn bump_refs_generation(&self) -> u64 {
        let next = next_refs_generation();
        self.generation.store(next, Ordering::Release);
        next
    }

    /// Record a real partition invalidation (`revalidate_refs` or `SourceChanged`): rejects any
    /// pre-invalidation footer/row-group loads and retires cached external target bytes.
    fn bump_invalidation(&self) {
        self.invalidation_gen.fetch_add(1, Ordering::AcqRel);
        self.bump_refs_generation();
    }

    /// Cache `footer` unless an invalidation occurred after `pinned_invalidation_gen`.
    ///
    /// Evicting a loaded footer drops the validator that [`Self::revalidate_refs`] compares, so
    /// bytes cached under the current generation could no longer be invalidated: retire them
    /// without bumping `invalidation_gen`, so later partitions in the same batch still record
    /// their validators.
    fn cache_footer(
        &self,
        key: &str,
        footer: Option<Arc<CachedFooter>>,
        pinned_invalidation_gen: u64,
    ) {
        let _publish_guard = self.publish_lock.read().unwrap_or_else(|e| e.into_inner());
        let mut footers = self.footers.lock().unwrap_or_else(|e| e.into_inner());
        if self.invalidation_gen.load(Ordering::Acquire) == pinned_invalidation_gen
            && let Some(Some(_)) = footers.insert(key.to_string(), footer)
        {
            self.evicted_positive_footer.store(true, Ordering::Release);
            self.bump_refs_generation();
        }
    }

    /// Revalidate every cached `refs.<N>.parq` partition against the backing store.
    ///
    /// For any partition whose validator changed (or whose validator could not be verified),
    /// drops its cached footer and decoded row groups and increments [`Self::refs_generation`].
    /// Returns `true` if any cached partition was invalidated.
    pub async fn revalidate_refs(&self) -> bool {
        let Some(kv) = &self.key_validator else {
            return false;
        };
        let snapshot = self
            .footers
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entries_snapshot();
        let mut stale: ParquetStrSet = ParquetStrSet::default();
        let mut drop_negatives: ParquetStrSet = ParquetStrSet::default();
        for (parq_key, footer) in snapshot {
            match footer.as_ref() {
                Some(f) => {
                    if f.validator.is_none() || kv.probe_key(&parq_key).await != f.validator {
                        stale.insert(parq_key);
                    }
                }
                None => {
                    if kv.probe_key(&parq_key).await.is_some() {
                        stale.insert(parq_key);
                    } else {
                        // Drop cached misses so validator-less backends re-check on next lookup
                        // without spuriously bumping store generation when nothing changed.
                        drop_negatives.insert(parq_key);
                    }
                }
            }
        }

        if stale.is_empty()
            && drop_negatives.is_empty()
            && !self.evicted_positive_footer.load(Ordering::Acquire)
        {
            return false;
        }

        let _publish_guard = self.publish_lock.write().unwrap_or_else(|e| e.into_inner());
        let had_eviction = self.evicted_positive_footer.swap(false, Ordering::AcqRel);
        if !stale.is_empty() || !drop_negatives.is_empty() {
            self.footers
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .retain_keys(|k| !stale.contains(k) && !drop_negatives.contains(k));
        }
        if stale.is_empty() && !had_eviction {
            return false;
        }
        if had_eviction {
            // A positive footer was evicted, so its `(parq_key, None, rg_idx)` row groups could
            // otherwise survive on validatorless backends; drop all cached row groups alongside
            // retiring the generation.
            self.row_groups
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .retain_keys(|_| false);
        } else if !stale.is_empty() {
            self.row_groups
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .retain_keys(|(k, _, _)| !stale.contains(k));
        }
        self.bump_invalidation();
        true
    }

    pub fn hierarchy(&self) -> &ZarrHierarchy {
        &self.hierarchy
    }

    pub fn record_size(&self) -> u64 {
        self.record_size
    }

    fn split_chunk_key(&self, key: &str) -> Option<(&str, &VarGrid, Vec<u64>)> {
        let trimmed = key.trim_start_matches('/');
        for (prefix, grid) in &self.vars {
            let rel = if prefix.is_empty() {
                if trimmed.starts_with('.') {
                    continue;
                }
                trimmed
            } else if let Some(rest) = trimmed.strip_prefix(prefix.as_str()) {
                let Some(rest) = rest.strip_prefix('/') else {
                    continue;
                };
                rest
            } else {
                continue;
            };
            if let Some(coords) =
                parse_chunk_coords(rel, &grid.key_encoding, grid.chunk_counts.len())
            {
                return Some((prefix.as_str(), grid, coords));
            }
        }
        None
    }

    async fn load_footer(
        &self,
        candidates: &[String],
        pinned_gen: u64,
    ) -> Result<Option<Arc<CachedFooter>>, ZarrError> {
        for cand in candidates {
            if let Some(entry) = self
                .footers
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(cand)
            {
                if entry.is_some() {
                    return Ok(entry);
                }
                continue;
            }
            let Some((tail, file_size, suffix_validator)) = self
                .inner
                .get_suffix_with_size_and_validator(cand, ParquetFile::TAIL_HINT)
                .await?
            else {
                self.cache_footer(cand, None, pinned_gen);
                continue;
            };
            // Only attach a validator captured atomically on the suffix range response itself.
            // Never stitch a separate post-read `HEAD` ETag onto suffix bytes: if the object was
            // replaced between the suffix read and `HEAD`, revision A's footer would be cached
            // under revision B's ETag and `revalidate_refs()` would never evict it. When the
            // suffix response omits a validator, store the entry as unversioned (`None`) so
            // follow-up range reads do not send an unverified `If-Match` and `revalidate_refs()`
            // conservatively evicts it on revalidation.
            let range_validator_ref = suffix_validator.as_deref();
            let file = ParquetFile::open_with(&tail, file_size, |ranges| async move {
                let mut out = Vec::with_capacity(ranges.len());
                for r in ranges {
                    let bytes = self
                        .inner
                        .get_range_validated(cand, r.start, r.end, range_validator_ref)
                        .await?
                        .ok_or_else(|| ZarrError::Io {
                            key: cand.clone(),
                            message: "Parquet file disappeared while reading extended footer"
                                .into(),
                        })?;
                    out.push(bytes);
                }
                Ok::<_, ZarrError>(out)
            })
            .await
            .map_err(|e| match e {
                ReadError::Fetch(e) => e,
                ReadError::Parquet(e) => parquet_err(cand, e),
            })?;

            let row_groups = file.metadata().row_groups();
            let mut rg_row_starts = Vec::with_capacity(row_groups.len());
            let mut acc = 0u64;
            for rg in row_groups {
                rg_row_starts.push(acc);
                acc = acc.saturating_add(rg.num_rows());
            }

            let entry = Arc::new(CachedFooter {
                parq_key: cand.clone(),
                validator: suffix_validator,
                file,
                rg_row_starts,
            });
            self.cache_footer(cand, Some(Arc::clone(&entry)), pinned_gen);
            return Ok(Some(entry));
        }

        Ok(None)
    }

    async fn load_row_group(
        &self,
        footer: &CachedFooter,
        rg_idx: usize,
        pinned_gen: u64,
    ) -> Result<Arc<Vec<Option<ChunkLocation>>>, ZarrError> {
        let cache_key = (footer.parq_key.clone(), footer.validator.clone(), rg_idx);
        if let Some(hit) = self
            .row_groups
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&cache_key)
        {
            return Ok(hit);
        }

        let meta = footer.file.metadata();
        let rg = meta.row_groups().get(rg_idx).ok_or_else(|| ZarrError::Io {
            key: footer.parq_key.clone(),
            message: format!("row group {rg_idx} out of range"),
        })?;
        let n_rows = usize::try_from(rg.num_rows()).map_err(|_| ZarrError::Io {
            key: footer.parq_key.clone(),
            message: format!("row group {rg_idx} row count overflows usize"),
        })?;
        if n_rows == 0 {
            return Ok(Arc::new(Vec::new()));
        }

        let path_leaf = meta
            .leaf_by_path(&["path"])
            .or_else(|| meta.leaf_by_path(&["url"]))
            .map(|l| l.leaf_index());
        let offset_leaf = meta.leaf_by_path(&["offset"]).map(|l| l.leaf_index());
        let size_leaf = meta.leaf_by_path(&["size"]).map(|l| l.leaf_index());
        let raw_leaf = meta.leaf_by_path(&["raw"]).map(|l| l.leaf_index());

        let leaf_indices: Vec<usize> = [path_leaf, offset_leaf, size_leaf, raw_leaf]
            .into_iter()
            .flatten()
            .collect();
        let probe = crate::work::current_cancel_probe();
        probe.check()?;
        let pool = cogzilla_io::parquet_bridge::memory_pool(self.working_mem.as_ref());
        let admitted = footer
            .file
            .plan(rg_idx, &leaf_indices)
            .and_then(|plan| plan.admit(&pool))
            .map_err(|er| parquet_err(&footer.parq_key, er))?;
        let planned_leaves: Vec<usize> = admitted.leaves().collect();
        let ranges: Vec<(u64, u64)> = admitted
            .ranges()
            .map(parqour::ByteRange::to_offset_len)
            .collect();
        let fetched = if ranges.is_empty() {
            Vec::new()
        } else {
            match self
                .inner
                .get_ranges_for_key_validated(
                    &footer.parq_key,
                    &ranges,
                    footer.validator.as_deref(),
                )
                .await
            {
                Ok(f) => f,
                Err(ZarrError::SourceChanged { key }) => {
                    let _publish_guard =
                        self.publish_lock.write().unwrap_or_else(|e| e.into_inner());
                    self.footers
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .retain_keys(|k| k != &footer.parq_key);
                    self.row_groups
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .retain_keys(|(k, _, _)| k != &footer.parq_key);
                    self.bump_invalidation();
                    return Err(ZarrError::SourceChanged { key });
                }
                Err(err) => return Err(err),
            }
        };
        let raw_chunks: Vec<&[u8]> = planned_leaves
            .iter()
            .zip(fetched.iter())
            .map(|(&leaf, opt)| {
                opt.as_deref().ok_or_else(|| ZarrError::Io {
                    key: footer.parq_key.clone(),
                    message: format!("missing column chunk {:?}", meta.leaves()[leaf].path()),
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let cancel = cogzilla_io::parquet_bridge::cancel_fn(probe);
        let mut decoded = admitted
            .decode(&raw_chunks, &DecodeOptions::new().with_cancel(&cancel))
            .map_err(|er| parquet_err(&footer.parq_key, er))?;

        let path_col = path_leaf.and_then(|li| decoded.take(li));
        let offsets = match offset_leaf.and_then(|li| decoded.take(li)) {
            Some(dc) => Some(
                dc.read::<Vec<Option<i64>>>()
                    .map_err(|e| parquet_err(&footer.parq_key, e))?,
            ),
            None => None,
        };
        let sizes = match size_leaf.and_then(|li| decoded.take(li)) {
            Some(dc) => Some(
                dc.read::<Vec<Option<i64>>>()
                    .map_err(|e| parquet_err(&footer.parq_key, e))?,
            ),
            None => None,
        };
        let raw_col = raw_leaf.and_then(|li| decoded.take(li));

        if path_col.is_none() && raw_col.is_none() {
            // No path or inline-raw column present: avoid allocating `n_rows` empty entries (#1688).
            return Ok(Arc::new(Vec::new()));
        }

        let mut path_iter = match path_col.as_ref() {
            Some(dc) => Some(
                dc.iter_flat_str()
                    .map_err(|e| parquet_err(&footer.parq_key, e))?,
            ),
            None => None,
        };
        let mut raw_iter = match raw_col.as_ref() {
            Some(dc) => Some(
                dc.iter_flat_bytes()
                    .map_err(|e| parquet_err(&footer.parq_key, e))?,
            ),
            None => None,
        };

        let mut uri_interner: ParquetKeyMap<String, Arc<str>> = ParquetKeyMap::default();
        let mut locations = Vec::with_capacity(n_rows);
        for i in 0..n_rows {
            let p_opt = match path_iter.as_mut() {
                Some(it) => match it.next() {
                    Some(res) => res.map_err(|e| parquet_err(&footer.parq_key, e))?,
                    None => None,
                },
                None => None,
            };
            let off = offsets
                .as_deref()
                .and_then(|v| v.get(i))
                .and_then(|o| *o)
                .unwrap_or(0);
            let sz = sizes
                .as_deref()
                .and_then(|v| v.get(i))
                .and_then(|o| *o)
                .unwrap_or(0);
            let r_opt = raw_iter.as_mut().and_then(Iterator::next).flatten();

            if off < 0 || sz < 0 {
                return Err(ZarrError::BadField {
                    field: "parquet_refs",
                    detail: format!("negative offset/size ({off}, {sz}) in {}", footer.parq_key),
                });
            }

            let loc = if let Some(p) = p_opt.filter(|s| !s.is_empty()) {
                let resolved = resolve_target_uri(&self.manifest_uri, p)?;
                let uri = if let Some(u) = uri_interner.get(&resolved) {
                    Arc::clone(u)
                } else {
                    let a: Arc<str> = Arc::from(resolved.as_str());
                    uri_interner.insert(resolved, Arc::clone(&a));
                    a
                };
                if sz > 0 {
                    Some(ChunkLocation::ByteRange {
                        uri,
                        offset: off as u64,
                        length: sz as u64,
                    })
                } else {
                    Some(ChunkLocation::WholeObject { uri })
                }
            } else {
                r_opt.map(|bytes| ChunkLocation::Inline(bytes.to_vec()))
            };
            locations.push(loc);
        }

        let arc = Arc::new(locations);
        {
            let _publish_guard = self.publish_lock.read().unwrap_or_else(|e| e.into_inner());
            if self.invalidation_gen.load(Ordering::Acquire) == pinned_gen {
                self.row_groups
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(cache_key, Arc::clone(&arc));
            }
        }
        Ok(arc)
    }
}

impl<S: cogzilla_io::ByteStore> ParquetRefStore<ByteStoreZarrAdapter<S>> {
    /// Key the adapter's cached external reads on [`Self::refs_generation`].
    pub(super) fn scope_external_reads(mut self) -> Self {
        self.inner
            .track_refs_generation(Arc::clone(&self.generation));
        self
    }
}

impl<S: ZarrStore> VirtualChunkResolver for ParquetRefStore<S> {
    fn resolve_chunk<'a>(
        &'a self,
        key: &'a str,
    ) -> BoxFuture<'a, Result<Option<ChunkLocation>, ZarrError>> {
        Box::pin(async move {
            let single = [key.to_string()];
            let mut out = self.resolve_chunks(&single).await?;
            Ok(out.pop().flatten())
        })
    }

    fn resolve_chunks<'a>(
        &'a self,
        keys: &'a [String],
    ) -> BoxFuture<'a, Result<Vec<Option<ChunkLocation>>, ZarrError>> {
        Box::pin(async move {
            let mut out: Vec<Option<ChunkLocation>> = vec![None; keys.len()];
            // Map each requested key to (candidates, row_in_file).
            let mut file_groups: ParquetKeyMap<Vec<String>, Vec<(usize, u64)>> =
                ParquetKeyMap::default();
            for (slot, key) in keys.iter().enumerate() {
                let Some((var_prefix, grid, coords)) = self.split_chunk_key(key) else {
                    continue;
                };
                let mut flat = 0u64;
                let mut in_bounds = true;
                for (&idx, &dim_chunks) in coords.iter().zip(&grid.chunk_counts) {
                    if idx >= dim_chunks {
                        in_bounds = false;
                        break;
                    }
                    flat = flat
                        .checked_mul(dim_chunks)
                        .and_then(|v| v.checked_add(idx))
                        .ok_or_else(|| ZarrError::BadField {
                            field: "chunk_index",
                            detail: format!("flat chunk index overflow for {key}"),
                        })?;
                }
                if !in_bounds {
                    continue;
                }
                let file_idx = flat / self.record_size;
                let row_in_file = flat % self.record_size;
                let candidates = if var_prefix.is_empty() {
                    vec![
                        format!("refs.{file_idx}.parq"),
                        format!("refs.{file_idx}.parquet"),
                    ]
                } else {
                    vec![
                        format!("{var_prefix}/refs.{file_idx}.parq"),
                        format!("{var_prefix}/refs.{file_idx}.parquet"),
                    ]
                };
                file_groups
                    .entry(candidates)
                    .or_default()
                    .push((slot, row_in_file));
            }

            // Pin `invalidation_gen` once for this resolution batch so concurrent
            // `revalidate_refs()` / `SourceChanged` cannot allow pre-invalidation footers or
            // row-groups to publish after invalidation (#1703), while footer capacity eviction
            // during the batch still allows later partitions to cache their freshness validators.
            let pinned_gen = self.invalidation_gen.load(Ordering::Acquire);

            // Deduplicate footer loads per distinct partition file, then group slots by (footer, rg_idx).
            for (candidates, slots) in file_groups {
                let Some(footer) = self.load_footer(&candidates, pinned_gen).await? else {
                    for (slot, _) in slots {
                        out[slot] = Some(ChunkLocation::StoreKey(
                            keys[slot].trim_start_matches('/').to_string(),
                        ));
                    }
                    continue;
                };
                let total_rows: u64 = footer
                    .file
                    .metadata()
                    .row_groups()
                    .iter()
                    .map(|rg| rg.num_rows())
                    .sum();
                let mut by_rg: FxHashMap<usize, Vec<(usize, usize)>> = FxHashMap::default();
                for (slot, row_in_file) in slots {
                    if row_in_file >= total_rows {
                        continue;
                    }
                    let rg_idx = footer
                        .rg_row_starts
                        .partition_point(|&start| start <= row_in_file)
                        .saturating_sub(1);
                    let local_row = (row_in_file - footer.rg_row_starts[rg_idx]) as usize;
                    by_rg.entry(rg_idx).or_default().push((slot, local_row));
                }
                for (rg_idx, rg_slots) in by_rg {
                    let locs = self.load_row_group(&footer, rg_idx, pinned_gen).await?;
                    for (slot, local_row) in rg_slots {
                        out[slot] = locs.get(local_row).cloned().flatten();
                    }
                }
            }

            Ok(out)
        })
    }
}

impl<S: ZarrStore> ParquetRefStore<S> {
    fn prepare_read<'a>(
        &'a self,
        key: &'a str,
    ) -> (
        &'a dyn ZarrStore,
        &'a str,
        impl std::future::Future<Output = Result<Option<ChunkTarget>, ZarrError>> + 'a,
    ) {
        let trimmed = key.trim_start_matches('/');
        (&self.inner, trimmed, self.resolve_target(trimmed))
    }

    async fn resolve_target(&self, trimmed: &str) -> Result<Option<ChunkTarget>, ZarrError> {
        if trimmed == ".zmetadata" {
            return Ok(Some(ChunkTarget::Inline(self.zmetadata_raw.clone())));
        }
        if self.split_chunk_key(trimmed).is_some() {
            // Recognized chunk key: a missing partition already returns `Some(StoreKey(trimmed))`
            // from `resolve_chunk`; `None` means an explicit Parquet reference hole (fill value)
            // and must NOT fall back to any physical decoy at `trimmed` in `self.inner`.
            return Ok(self.resolve_chunk(trimmed).await?.map(ChunkTarget::from));
        }
        Ok(Some(ChunkTarget::StoreKey(trimmed.to_string())))
    }
}

impl<S: ZarrStore> ZarrStore for ParquetRefStore<S> {
    fn has_decoded_chunk_cache(&self) -> bool {
        self.inner.has_decoded_chunk_cache()
    }

    fn decoded_chunk_token(&self) -> cogzilla_zarr::DecodedChunkToken {
        let mut tok = self.inner.decoded_chunk_token();
        tok.refs_generation = Some(cogzilla_zarr::RefsGeneration(self.refs_generation()));
        tok
    }

    fn get_decoded_chunk_at(
        &self,
        key: &str,
        token: cogzilla_zarr::DecodedChunkToken,
    ) -> Option<Arc<cogzilla_zarr::ValidatedChunkEntry>> {
        let cogzilla_zarr::RefsGeneration(generation) = token.refs_generation?;
        if self.refs_generation() != generation {
            return None;
        }
        let scoped = format!("parqgen/{generation}/{key}");
        let inner_token = cogzilla_zarr::DecodedChunkToken {
            clear_epoch: token.clear_epoch,
            refs_generation: None,
        };
        self.inner.get_decoded_chunk_at(&scoped, inner_token)
    }

    fn put_decoded_chunk_at(
        &self,
        key: &str,
        token: cogzilla_zarr::DecodedChunkToken,
        entry: Arc<cogzilla_zarr::ValidatedChunkEntry>,
    ) {
        let Some(cogzilla_zarr::RefsGeneration(generation)) = token.refs_generation else {
            return;
        };
        let _publish_guard = self.publish_lock.read().unwrap_or_else(|e| e.into_inner());
        if self.refs_generation() != generation {
            return;
        }
        let scoped = format!("parqgen/{generation}/{key}");
        let inner_token = cogzilla_zarr::DecodedChunkToken {
            clear_epoch: token.clear_epoch,
            refs_generation: None,
        };
        self.inner.put_decoded_chunk_at(&scoped, inner_token, entry);
    }

    cogzilla_zarr::impl_store_forwarding!(inner; resolved_key, listing, external_io);
    cogzilla_zarr::impl_resolved_reads!();

    fn virtual_resolver(&self) -> Option<&dyn VirtualChunkResolver> {
        Some(self)
    }
}

impl<S: ZarrStore> ParquetRefsRevalidator for ParquetRefStore<S> {
    fn revalidate_refs<'a>(&'a self) -> BoxFuture<'a, bool> {
        Box::pin(ParquetRefStore::revalidate_refs(self))
    }

    fn refs_generation(&self) -> u64 {
        ParquetRefStore::refs_generation(self)
    }
}

fn parse_chunk_coords(rel: &str, enc: &ChunkKeyEncoding, rank: usize) -> Option<Vec<u64>> {
    if rel.is_empty() {
        return None;
    }
    match enc {
        ChunkKeyEncoding::V2 { separator } => {
            if rank == 0 {
                return (rel == "0").then(Vec::new);
            }
            let parts: Vec<&str> = rel.split(*separator).collect();
            if parts.len() != rank {
                return None;
            }
            parts.into_iter().map(|p| p.parse::<u64>().ok()).collect()
        }
        ChunkKeyEncoding::Default { separator } => {
            if rank == 0 {
                return (rel == "c").then(Vec::new);
            }
            let prefix = format!("c{separator}");
            let rest = rel.strip_prefix(&prefix)?;
            let parts: Vec<&str> = rest.split(*separator).collect();
            if parts.len() != rank {
                return None;
            }
            parts.into_iter().map(|p| p.parse::<u64>().ok()).collect()
        }
    }
}

fn parquet_err(key: &str, err: ParquetError) -> ZarrError {
    if let Some(w) = cogzilla_io::parquet_bridge::work_error(&err) {
        return ZarrError::Work(w);
    }
    ZarrError::StoreFormat {
        kind: cogzilla_io::parquet_bridge::error_kind(err.kind()),
        key: key.to_string(),
        message: err.to_string(),
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
