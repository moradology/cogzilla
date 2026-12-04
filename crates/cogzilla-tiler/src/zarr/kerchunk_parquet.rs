//! Pure-Rust VirtualiZarr / Kerchunk Parquet reference store reader (`#713`).
//!
//! Opens partitioned Kerchunk Parquet stores (`.zmetadata` with optional `"record_size"` +
//! `<var>/refs.<N>.parq` or `refs.<N>.parq`) via `cogzilla-parquet`, resolving chunks lazily:
//! - Opening reads only `.zmetadata` (0 Parquet files fetched up front).
//! - Resolving a chunk maps its C-order grid coordinate to `(file_idx, row_in_file)`, reads the
//!   Parquet footer in 1 suffix Range GET (cached), binary-searches the single containing RowGroup,
//!   fetches ONLY the projected `(path, offset, size, raw)` column ranges for that RowGroup via
//!   [`ZarrStore::get_ranges_for_key`], and caches decoded RowGroup locations for nearby tile chunks.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use cogzilla_parquet::{
    ParquetError, SPECULATIVE_FOOTER_BYTES, decode_row_group_leaves, parse_footer_with_fetch,
    plan_row_group_leaves,
};
use serde_json::Value;

use cogzilla_zarr::hierarchy::{BoxFuture, MaybeSend, MaybeSync, ZarrHierarchy, ZarrNode, ZarrStore};
use cogzilla_zarr::kerchunk::resolve_target_uri;
use cogzilla_zarr::store::{
    RangeWithValidator, ShardIndexTail, SuffixWithSize, SuffixWithSizeAndValidator,
};
use cogzilla_zarr::virtual_store::{
    ChunkLocation, ChunkTarget, VirtualChunkResolver, fetch_target_get, fetch_target_range,
    fetch_target_range_validated, fetch_target_range_with_validator, fetch_target_ranges_for_key,
    fetch_target_ranges_for_key_validated, fetch_target_shard_index_tail, fetch_target_size,
    fetch_target_suffix_with_size, fetch_target_suffix_with_size_and_validator,
};
use cogzilla_zarr::{ChunkKeyEncoding, ZarrError};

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

/// Internal revalidation hook stored alongside a cached [`ParquetRefStore`] in `ZarrHierarchyCache`.
pub(crate) trait ParquetRefsRevalidator: MaybeSend + MaybeSync {
    fn revalidate_refs<'a>(&'a self) -> BoxFuture<'a, bool>;
    fn refs_generation(&self) -> u64;
}

#[derive(Debug, Clone)]
struct VarGrid {
    chunk_counts: Vec<u64>,
    key_encoding: ChunkKeyEncoding,
}

#[derive(Clone)]
struct CachedFooter {
    parq_key: String,
    file_size: u64,
    validator: Option<String>,
    meta: Arc<cogzilla_parquet::FileMetaData>,
    rg_row_starts: Vec<u64>,
}

#[derive(Clone)]
struct CachedFooterEntry {
    validator: Option<String>,
    footer: Option<Arc<CachedFooter>>,
}

struct BoundedCache<K, V> {
    cap: usize,
    order: VecDeque<K>,
    map: HashMap<K, V>,
}

impl<K: Eq + std::hash::Hash + Clone, V: Clone> BoundedCache<K, V> {
    fn new(cap: usize) -> Self {
        Self {
            cap: cap.max(1),
            order: VecDeque::new(),
            map: HashMap::new(),
        }
    }

    fn get(&self, key: &K) -> Option<V> {
        self.map.get(key).cloned()
    }

    fn insert(&mut self, key: K, val: V) {
        if let std::collections::hash_map::Entry::Occupied(mut e) = self.map.entry(key.clone()) {
            e.insert(val);
            return;
        }
        while self.map.len() >= self.cap
            && let Some(old) = self.order.pop_front()
        {
            self.map.remove(&old);
        }
        self.order.push_back(key.clone());
        self.map.insert(key, val);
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
    manifest_uri: String,
    record_size: u64,
    zmetadata_raw: Vec<u8>,
    hierarchy: ZarrHierarchy,
    /// Sorted descending by variable prefix length so nested paths match longest prefix first.
    vars: Vec<(String, VarGrid)>,
    footers: Mutex<BoundedCache<String, CachedFooterEntry>>,
    row_groups: Mutex<RowGroupCache>,
    key_validator: Option<Arc<dyn ParquetKeyValidator>>,
    generation: AtomicU64,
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
        let hierarchy = ZarrHierarchy::from_v2_meta_entries(
            meta_map.iter().map(|(k, v)| (k.as_str(), v)),
        )?;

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
            record_size,
            zmetadata_raw: zmetadata_bytes.to_vec(),
            hierarchy,
            vars,
            footers: Mutex::new(BoundedCache::new(MAX_CACHED_FOOTERS)),
            row_groups: Mutex::new(BoundedCache::new(MAX_CACHED_ROW_GROUPS)),
            key_validator: None,
            generation: AtomicU64::new(0),
            publish_lock: RwLock::new(()),
        })
    }

    /// Attach a per-partition freshness validator probe so [`Self::revalidate_refs`] can detect
    /// replaced `refs.<N>.parq` files without requiring `.zmetadata` to change.
    pub fn with_key_validator(mut self, validator: Arc<dyn ParquetKeyValidator>) -> Self {
        self.key_validator = Some(validator);
        self
    }

    /// Monotonic generation bumped whenever [`Self::revalidate_refs`] invalidates one or more
    /// cached `refs.<N>.parq` partition files.
    pub fn refs_generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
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
        if snapshot.is_empty() {
            return false;
        }

        let mut stale: HashSet<String> = HashSet::new();
        for (parq_key, entry) in snapshot {
            let cur = kv.probe_key(&parq_key).await;
            let unchanged = if entry.footer.is_some() {
                entry.validator.is_some() && cur == entry.validator
            } else {
                cur.is_none()
            };
            if !unchanged {
                stale.insert(parq_key);
            }
        }

        if stale.is_empty() {
            return false;
        }

        let _publish_guard = self.publish_lock.write().unwrap_or_else(|e| e.into_inner());
        self.footers
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain_keys(|k| !stale.contains(k));
        self.row_groups
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain_keys(|(k, _, _)| !stale.contains(k));
        self.generation.fetch_add(1, Ordering::AcqRel);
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
            if let Some(coords) = parse_chunk_coords(rel, &grid.key_encoding, grid.chunk_counts.len())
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
        let mut misses = Vec::with_capacity(candidates.len());
        {
            let guard = self.footers.lock().unwrap_or_else(|e| e.into_inner());
            for cand in candidates {
                match guard.get(cand) {
                    Some(CachedFooterEntry {
                        footer: Some(cached),
                        ..
                    }) => return Ok(Some(cached)),
                    Some(CachedFooterEntry { footer: None, .. }) => {}
                    None => misses.push(cand.clone()),
                }
            }
        }

        for cand in misses {
            let Some((tail, file_size, suffix_validator)) = self
                .inner
                .get_suffix_with_size_and_validator(&cand, SPECULATIVE_FOOTER_BYTES)
                .await?
            else {
                let miss_validator = if let Some(kv) = &self.key_validator {
                    kv.probe_key(&cand).await
                } else {
                    None
                };
                let _publish_guard = self.publish_lock.read().unwrap_or_else(|e| e.into_inner());
                if self.refs_generation() == pinned_gen {
                    self.footers
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(
                            cand,
                            CachedFooterEntry {
                                validator: miss_validator,
                                footer: None,
                            },
                        );
                }
                continue;
            };
            // Only attach a validator captured atomically on the suffix range response itself.
            // Never stitch a separate post-read `HEAD` ETag onto suffix bytes: if the object was
            // replaced between the suffix read and `HEAD`, revision A's footer would be cached
            // under revision B's ETag and `revalidate_refs()` would never evict it. When the
            // suffix response omits a validator, store the entry as unversioned (`None`) so
            // follow-up range reads do not send an unverified `If-Match` and `revalidate_refs()`
            // conservatively evicts it on revalidation.
            let range_validator = suffix_validator;
            let entry_validator = range_validator.clone();
            let range_validator_ref = range_validator.as_deref();
            let meta = parse_footer_with_fetch(
                &tail,
                file_size,
                |offset, length| {
                    let cand_ref = &cand;
                    async move {
                        self.inner
                            .get_range_validated(
                                cand_ref,
                                offset,
                                offset + length,
                                range_validator_ref,
                            )
                            .await?
                            .ok_or_else(|| ZarrError::Io {
                                key: cand_ref.clone(),
                                message: "Parquet file disappeared while reading extended footer"
                                    .into(),
                            })
                    }
                },
                |e| parquet_err(&cand, e),
            )
            .await?;

            let mut rg_row_starts = Vec::with_capacity(meta.row_groups.len());
            let mut acc = 0u64;
            for rg in &meta.row_groups {
                rg_row_starts.push(acc);
                acc = acc.saturating_add(rg.num_rows.max(0) as u64);
            }

            let entry = Arc::new(CachedFooter {
                parq_key: cand.clone(),
                file_size,
                validator: range_validator,
                meta: Arc::new(meta),
                rg_row_starts,
            });
            {
                let _publish_guard = self.publish_lock.read().unwrap_or_else(|e| e.into_inner());
                if self.refs_generation() == pinned_gen {
                    self.footers
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(
                            cand,
                            CachedFooterEntry {
                                validator: entry_validator,
                                footer: Some(Arc::clone(&entry)),
                            },
                        );
                }
            }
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

        let rg = footer
            .meta
            .row_groups
            .get(rg_idx)
            .ok_or_else(|| ZarrError::Io {
                key: footer.parq_key.clone(),
                message: format!("row group {rg_idx} out of range"),
            })?;
        let n_rows = rg.num_rows.max(0) as usize;
        if n_rows == 0 {
            return Ok(Arc::new(Vec::new()));
        }

        let path_leaf = footer
            .meta
            .leaf_by_path(&["path"])
            .or_else(|| footer.meta.leaf_by_path(&["url"]))
            .map(|l| l.leaf_index);
        let offset_leaf = footer.meta.leaf_by_path(&["offset"]).map(|l| l.leaf_index);
        let size_leaf = footer.meta.leaf_by_path(&["size"]).map(|l| l.leaf_index);
        let raw_leaf = footer.meta.leaf_by_path(&["raw"]).map(|l| l.leaf_index);

        let leaf_indices: Vec<usize> = [path_leaf, offset_leaf, size_leaf, raw_leaf]
            .into_iter()
            .flatten()
            .collect();
        let planned = plan_row_group_leaves(&footer.meta, rg_idx, footer.file_size, &leaf_indices)
            .map_err(|er| parquet_err(&footer.parq_key, er))?;
        let ranges: Vec<(u64, u64)> = planned.iter().map(|p| (p.offset, p.length)).collect();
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
                    self.generation.fetch_add(1, Ordering::AcqRel);
                    return Err(ZarrError::SourceChanged { key });
                }
                Err(err) => return Err(err),
            }
        };
        let raw_chunks: Vec<&[u8]> = planned
            .iter()
            .zip(fetched.iter())
            .map(|(p, opt)| {
                opt.as_deref().ok_or_else(|| ZarrError::Io {
                    key: footer.parq_key.clone(),
                    message: format!("missing column chunk {:?}", footer.meta.leaves[p.leaf_index].path),
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut decoded = decode_row_group_leaves(&footer.meta, rg_idx, &planned, &raw_chunks)
            .map_err(|er| parquet_err(&footer.parq_key, er))?;

        let paths = match path_leaf.and_then(|li| decoded.remove(&li)) {
            Some(dc) => Some(
                dc.into_flat_strings()
                    .map_err(|e| parquet_err(&footer.parq_key, e))?,
            ),
            None => None,
        };
        let offsets = match offset_leaf.and_then(|li| decoded.remove(&li)) {
            Some(dc) => Some(
                dc.into_flat_i64()
                    .map_err(|e| parquet_err(&footer.parq_key, e))?,
            ),
            None => None,
        };
        let sizes = match size_leaf.and_then(|li| decoded.remove(&li)) {
            Some(dc) => Some(
                dc.into_flat_i64()
                    .map_err(|e| parquet_err(&footer.parq_key, e))?,
            ),
            None => None,
        };
        let raws = match raw_leaf.and_then(|li| decoded.remove(&li)) {
            Some(dc) => Some(
                dc.take_flat_bytes()
                    .map_err(|e| parquet_err(&footer.parq_key, e))?,
            ),
            None => None,
        };

        if paths.is_none() && raws.is_none() {
            // No path or inline-raw column present: avoid allocating `n_rows` empty entries (#1688).
            return Ok(Arc::new(Vec::new()));
        }

        let mut uri_interner: HashMap<String, Arc<str>> = HashMap::new();
        let mut locations = Vec::with_capacity(n_rows);
        for i in 0..n_rows {
            let p_opt = paths.as_deref().and_then(|v| v.get(i)).and_then(|o| o.as_deref());
            let off = offsets.as_deref().and_then(|v| v.get(i)).and_then(|o| *o).unwrap_or(0);
            let sz = sizes.as_deref().and_then(|v| v.get(i)).and_then(|o| *o).unwrap_or(0);
            let r_opt = raws.as_deref().and_then(|v| v.get(i)).and_then(|o| o.as_ref());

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
                r_opt.map(|bytes| ChunkLocation::Inline(bytes.clone()))
            };
            locations.push(loc);
        }

        let arc = Arc::new(locations);
        {
            let _publish_guard = self.publish_lock.read().unwrap_or_else(|e| e.into_inner());
            if self.refs_generation() == pinned_gen {
                self.row_groups
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(cache_key, Arc::clone(&arc));
            }
        }
        Ok(arc)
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
            let mut file_groups: HashMap<Vec<String>, Vec<(usize, u64)>> = HashMap::new();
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

            // Pin `refs_generation()` once for this resolution batch so concurrent
            // `revalidate_refs()` cannot allow generation-N footers/row-groups to publish under
            // generation-(N+1) (#1703).
            let pinned_gen = self.refs_generation();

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
                    .meta
                    .row_groups
                    .iter()
                    .map(|rg| rg.num_rows.max(0) as u64)
                    .sum();
                let mut by_rg: HashMap<usize, Vec<(usize, usize)>> = HashMap::new();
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

    fn decoded_chunk_generation(&self) -> u64 {
        self.refs_generation()
    }

    fn get_decoded_chunk(&self, key: &str) -> Option<Arc<Vec<u8>>> {
        self.get_decoded_chunk_at(key, self.refs_generation())
    }

    fn get_decoded_chunk_at(&self, key: &str, generation: u64) -> Option<Arc<Vec<u8>>> {
        let scoped = format!("parqgen/{generation}/{key}");
        self.inner.get_decoded_chunk(&scoped)
    }

    fn put_decoded_chunk(&self, key: &str, bytes: Arc<Vec<u8>>) {
        let generation = self.refs_generation();
        self.put_decoded_chunk_at(key, generation, bytes);
    }

    fn put_decoded_chunk_at(&self, key: &str, generation: u64, bytes: Arc<Vec<u8>>) {
        let _publish_guard = self.publish_lock.read().unwrap_or_else(|e| e.into_inner());
        if self.refs_generation() != generation {
            return;
        }
        let scoped = format!("parqgen/{generation}/{key}");
        self.inner.put_decoded_chunk(&scoped, bytes);
    }

    fn get<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        let trimmed = key.trim_start_matches('/');
        Box::pin(async move {
            let Some(target) = self.resolve_target(trimmed).await? else {
                return Ok(None);
            };
            fetch_target_get(self, &self.inner, trimmed, target).await
        })
    }

    fn get_resolved_store_key<'a>(
        &'a self,
        key: &'a str,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        self.inner.get(key)
    }

    fn get_range<'a>(
        &'a self,
        key: &'a str,
        start: u64,
        end: u64,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        let trimmed = key.trim_start_matches('/');
        Box::pin(async move {
            let Some(target) = self.resolve_target(trimmed).await? else {
                return Ok(None);
            };
            fetch_target_range(self, &self.inner, trimmed, target, start, end).await
        })
    }

    fn get_range_with_validator<'a>(
        &'a self,
        key: &'a str,
        start: u64,
        end: u64,
    ) -> BoxFuture<'a, Result<Option<RangeWithValidator>, ZarrError>> {
        let trimmed = key.trim_start_matches('/');
        Box::pin(async move {
            let Some(target) = self.resolve_target(trimmed).await? else {
                return Ok(None);
            };
            fetch_target_range_with_validator(self, &self.inner, trimmed, target, start, end).await
        })
    }

    fn get_range_validated<'a>(
        &'a self,
        key: &'a str,
        start: u64,
        end: u64,
        validator: Option<&'a str>,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        let trimmed = key.trim_start_matches('/');
        Box::pin(async move {
            let Some(target) = self.resolve_target(trimmed).await? else {
                return Ok(None);
            };
            fetch_target_range_validated(self, &self.inner, trimmed, target, start, end, validator)
                .await
        })
    }

    fn size<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<u64>, ZarrError>> {
        let trimmed = key.trim_start_matches('/');
        Box::pin(async move {
            let Some(target) = self.resolve_target(trimmed).await? else {
                return Ok(None);
            };
            fetch_target_size(self, &self.inner, trimmed, target).await
        })
    }

    fn get_suffix_with_size<'a>(
        &'a self,
        key: &'a str,
        suffix_bytes: u64,
    ) -> BoxFuture<'a, Result<Option<SuffixWithSize>, ZarrError>> {
        let trimmed = key.trim_start_matches('/');
        Box::pin(async move {
            let Some(target) = self.resolve_target(trimmed).await? else {
                return Ok(None);
            };
            fetch_target_suffix_with_size(self, &self.inner, trimmed, target, suffix_bytes).await
        })
    }

    fn get_suffix_with_size_and_validator<'a>(
        &'a self,
        key: &'a str,
        suffix_bytes: u64,
    ) -> BoxFuture<'a, Result<Option<SuffixWithSizeAndValidator>, ZarrError>> {
        let trimmed = key.trim_start_matches('/');
        Box::pin(async move {
            let Some(target) = self.resolve_target(trimmed).await? else {
                return Ok(None);
            };
            fetch_target_suffix_with_size_and_validator(
                self,
                &self.inner,
                trimmed,
                target,
                suffix_bytes,
            )
            .await
        })
    }

    fn get_shard_index_tail<'a>(
        &'a self,
        key: &'a str,
        index_bytes: u64,
        demanded_chunks: usize,
        total_inner_chunks: usize,
        uncompressed_shard_bytes: u64,
    ) -> BoxFuture<'a, Result<Option<ShardIndexTail>, ZarrError>> {
        let trimmed = key.trim_start_matches('/');
        Box::pin(async move {
            let Some(target) = self.resolve_target(trimmed).await? else {
                return Ok(None);
            };
            fetch_target_shard_index_tail(
                self,
                &self.inner,
                trimmed,
                target,
                index_bytes,
                demanded_chunks,
                total_inner_chunks,
                uncompressed_shard_bytes,
            )
            .await
        })
    }

    fn get_ranges_for_key<'a>(
        &'a self,
        key: &'a str,
        ranges: &'a [(u64, u64)],
    ) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, ZarrError>> {
        let trimmed = key.trim_start_matches('/');
        Box::pin(async move {
            let Some(target) = self.resolve_target(trimmed).await? else {
                cogzilla_zarr::virtual_store::check_ranges_overflow(trimmed, ranges)?;
                return Ok(vec![None; ranges.len()]);
            };
            fetch_target_ranges_for_key(self, &self.inner, trimmed, target, ranges).await
        })
    }

    fn get_ranges_for_key_validated<'a>(
        &'a self,
        key: &'a str,
        ranges: &'a [(u64, u64)],
        validator: Option<&'a str>,
    ) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, ZarrError>> {
        let trimmed = key.trim_start_matches('/');
        Box::pin(async move {
            let Some(target) = self.resolve_target(trimmed).await? else {
                cogzilla_zarr::virtual_store::check_ranges_overflow(trimmed, ranges)?;
                return Ok(vec![None; ranges.len()]);
            };
            fetch_target_ranges_for_key_validated(
                self,
                &self.inner,
                trimmed,
                target,
                ranges,
                validator,
            )
            .await
        })
    }

    fn list_dir<'a>(
        &'a self,
        prefix: &'a str,
    ) -> BoxFuture<'a, Result<Option<Vec<String>>, ZarrError>> {
        self.inner.list_dir(prefix)
    }

    fn list_prefix_objects<'a>(
        &'a self,
        prefix: &'a str,
        max_keys: usize,
    ) -> BoxFuture<'a, Result<Option<Vec<String>>, ZarrError>> {
        self.inner.list_prefix_objects(prefix, max_keys)
    }

    fn virtual_resolver(&self) -> Option<&dyn VirtualChunkResolver> {
        Some(self)
    }

    fn is_remote_store(&self) -> bool {
        self.inner.is_remote_store()
    }

    fn check_external_uri(&self, uri: &str) -> Result<(), ZarrError> {
        self.inner.check_external_uri(uri)
    }

    fn get_external_ranges<'a>(
        &'a self,
        uri: &'a str,
        ranges: &'a [(u64, u64)],
    ) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, ZarrError>> {
        self.inner.get_external_ranges(uri, ranges)
    }

    fn get_external_object<'a>(
        &'a self,
        uri: &'a str,
        max_bytes: usize,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        self.inner.get_external_object(uri, max_bytes)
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

/// Returns `true` when `.zmetadata` (either `"record_size"` key or `.parq`/`.parquet` store path)
/// represents a Kerchunk Parquet store rather than a plain object-per-chunk Zarr v2 store.
pub fn is_kerchunk_parquet_store(store_uri: &str, zmetadata_bytes: &[u8]) -> bool {
    let base = store_uri
        .split(['?', '#'])
        .next()
        .unwrap_or(store_uri)
        .trim_end_matches('/')
        .to_ascii_lowercase();
    if base.ends_with(".parq") || base.ends_with(".parquet") {
        return true;
    }
    if let Ok(val) = serde_json::from_slice::<Value>(zmetadata_bytes) {
        return val.get("record_size").is_some();
    }
    false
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
    ZarrError::Io {
        key: key.to_string(),
        message: err.to_string(),
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use cogzilla_parquet::CompressionCodec;
    use cogzilla_parquet::writer::{
        ParquetWriterOptions, WriteColumn, WriteColumnData, write_parquet,
    };
    use cogzilla_zarr::codecs::hdf5_fletcher32;
    use cogzilla_zarr::hierarchy::MemoryStore;
    use cogzilla_zarr::reader::read_chunk_window;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn run_async<F: std::future::Future>(fut: F) -> F::Output {
        tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap()
            .block_on(fut)
    }

    fn build_two_rg_parquet(rows: &[(&str, i64, i64, Option<&[u8]>)]) -> Vec<u8> {
        // 2 rows per row group, 2 row groups -> 4 rows total (demonstrates RowGroup skipping!)
        assert_eq!(rows.len(), 4);
        let cols = vec![
            WriteColumn::optional(
                "path",
                WriteColumnData::Utf8(
                    rows.iter()
                        .map(|r| (!r.0.is_empty()).then(|| r.0.to_string()))
                        .collect(),
                ),
            ),
            WriteColumn::required(
                "offset",
                WriteColumnData::Int64(rows.iter().map(|r| Some(r.1)).collect()),
            ),
            WriteColumn::required(
                "size",
                WriteColumnData::Int64(rows.iter().map(|r| Some(r.2)).collect()),
            ),
            WriteColumn::optional(
                "raw",
                WriteColumnData::Binary(rows.iter().map(|r| r.3.map(|b| b.to_vec())).collect()),
            ),
        ];
        let opts = ParquetWriterOptions {
            compression: CompressionCodec::Zstd,
            row_group_size: 2,
            ..Default::default()
        };
        write_parquet(&cols, &opts).unwrap()
    }

    struct CountingStore {
        inner: MemoryStore,
        remote: bool,
        range_calls: AtomicUsize,
        suffix_calls: AtomicUsize,
    }

    impl ZarrStore for CountingStore {
        fn get<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
            self.inner.get(key)
        }
        fn get_range<'a>(
            &'a self,
            key: &'a str,
            start: u64,
            end: u64,
        ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
            self.range_calls.fetch_add(1, Ordering::Relaxed);
            self.inner.get_range(key, start, end)
        }
        fn size<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<u64>, ZarrError>> {
            self.inner.size(key)
        }
        fn get_suffix_with_size<'a>(
            &'a self,
            key: &'a str,
            suffix_bytes: u64,
        ) -> BoxFuture<'a, Result<Option<(Vec<u8>, u64)>, ZarrError>> {
            self.suffix_calls.fetch_add(1, Ordering::Relaxed);
            self.inner.get_suffix_with_size(key, suffix_bytes)
        }
        fn get_ranges_for_key<'a>(
            &'a self,
            key: &'a str,
            ranges: &'a [(u64, u64)],
        ) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, ZarrError>> {
            self.range_calls.fetch_add(1, Ordering::Relaxed);
            self.inner.get_ranges_for_key(key, ranges)
        }
        fn get_ranges_for_key_validated<'a>(
            &'a self,
            key: &'a str,
            ranges: &'a [(u64, u64)],
            _validator: Option<&'a str>,
        ) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, ZarrError>> {
            self.get_ranges_for_key(key, ranges)
        }

        fn is_remote_store(&self) -> bool {
            self.remote
        }
        fn get_external_ranges<'a>(
            &'a self,
            uri: &'a str,
            ranges: &'a [(u64, u64)],
        ) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, ZarrError>> {
            Box::pin(async move {
                self.check_external_uri(uri)?;
                self.inner.get_external_ranges(uri, ranges).await
            })
        }
        fn get_external_object<'a>(
            &'a self,
            uri: &'a str,
            max_bytes: usize,
        ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
            Box::pin(async move {
                self.check_external_uri(uri)?;
                self.inner.get_external_object(uri, max_bytes).await
            })
        }
    }

    #[test]
    fn parquet_ref_store_reads_single_row_group_lazily_and_decodes_virtual_chunks() {
        let mk_chunk = |vals: [f32; 4]| {
            let mut raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            raw.extend_from_slice(&hdf5_fletcher32(&raw).to_le_bytes());
            cogzilla_codec::compress_zlib(&raw).unwrap()
        };
        let c0 = mk_chunk([1.0, 2.0, 3.0, 4.0]);
        let c2_inline = mk_chunk([5.0, 6.0, 7.0, 8.0]);
        let c3_whole = mk_chunk([9.0, 10.0, 11.0, 12.0]);

        let parq_bytes = build_two_rg_parquet(&[
            ("https://cdn.example/granule.nc", 0, c0.len() as i64, None),
            ("", 0, 0, None), // sparse missing chunk c1
            ("", 0, 0, Some(&c2_inline)), // inline chunk c2 (row group 1!)
            ("./extra.bin", 0, 0, None), // WholeObject relative URI c3 (row group 1!)
        ]);

        let zmeta = serde_json::json!({
            "zarr_consolidated_format": 1,
            "record_size": 4,
            "metadata": {
                ".zgroup": { "zarr_format": 2 },
                "sst/.zarray": {
                    "zarr_format": 2,
                    "shape": [4, 4],
                    "chunks": [2, 2],
                    "dtype": "<f4",
                    "fill_value": "NaN",
                    "order": "C",
                    "dimension_separator": ".",
                    "filters": [{"id": "fletcher32"}],
                    "compressor": {"id": "zlib", "level": 6}
                }
            }
        });
        let zmeta_bytes = serde_json::to_vec(&zmeta).unwrap();

        let mut mem = MemoryStore::new();
        mem.insert(".zmetadata", zmeta_bytes.clone());
        mem.insert("sst/refs.0.parq", parq_bytes);
        mem.insert("https://cdn.example/granule.nc", c0);
        mem.insert("https://cdn.example/dir/extra.bin", c3_whole);

        let counting = CountingStore {
            inner: mem,
            remote: true,
            range_calls: AtomicUsize::new(0),
            suffix_calls: AtomicUsize::new(0),
        };
        let pstore = ParquetRefStore::from_zmetadata_bytes(
            counting,
            "https://cdn.example/dir/store.parq",
            &zmeta_bytes,
        )
        .unwrap();

        // Reading ONLY bottom half (sst/1.0 and sst/1.1 -> flat indices 2 & 3 -> RowGroup 1 ONLY!)
        let meta = pstore.hierarchy().array("sst").unwrap();
        let wb = run_async(read_chunk_window(&pstore, "sst", meta, 0, 2, 4, 4)).unwrap();
        assert_eq!(wb.blocks.len(), 2);
        assert_eq!(wb.blocks[0].as_ref().unwrap().data.get_f32(0), 5.0);
        assert_eq!(wb.blocks[1].as_ref().unwrap().data.get_f32(3), 12.0);
        // 1 suffix footer read + 1 get_ranges_for_key call for RowGroup 1 ONLY (RowGroup 0 untouched,
        // and sst/1.1 hit cached RowGroup 1 with 0 extra reads)!
        assert_eq!(pstore.inner.suffix_calls.load(Ordering::Relaxed), 1);
        assert_eq!(pstore.inner.range_calls.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn parquet_ref_store_blocks_remote_local_ssrf() {
        let parq_bytes = build_two_rg_parquet(&[
            ("file:///etc/passwd", 0, 16, None),
            ("", 0, 0, None),
            ("", 0, 0, None),
            ("", 0, 0, None),
        ]);
        let zmeta = serde_json::json!({
            "zarr_consolidated_format": 1,
            "record_size": 4,
            "metadata": {
                "a/.zarray": {
                    "zarr_format": 2, "shape": [4, 4], "chunks": [2, 2],
                    "dtype": "<f4", "fill_value": "NaN", "order": "C"
                }
            }
        });
        let zmeta_bytes = serde_json::to_vec(&zmeta).unwrap();
        let mut mem = MemoryStore::new();
        mem.insert("a/refs.0.parq", parq_bytes);
        let pstore = ParquetRefStore::from_zmetadata_bytes(
            CountingStore {
                inner: mem,
                remote: true,
                range_calls: AtomicUsize::new(0),
                suffix_calls: AtomicUsize::new(0),
            },
            "https://example.com/store.parq",
            &zmeta_bytes,
        )
        .unwrap();
        let meta = pstore.hierarchy().array("a").unwrap();
        let err = run_async(read_chunk_window(&pstore, "a", meta, 0, 0, 2, 2))
            .err()
            .unwrap();
        assert!(matches!(err, ZarrError::Forbidden(_)), "{err}");
    }

    struct MutableCountingStore {
        objects: Mutex<HashMap<String, Vec<u8>>>,
        validators: Mutex<HashMap<String, String>>,
        suffix_calls: AtomicUsize,
        range_calls: AtomicUsize,
    }

    impl MutableCountingStore {
        fn new() -> Self {
            Self {
                objects: Mutex::new(HashMap::new()),
                validators: Mutex::new(HashMap::new()),
                suffix_calls: AtomicUsize::new(0),
                range_calls: AtomicUsize::new(0),
            }
        }

        fn put(&self, key: &str, bytes: Vec<u8>, validator: Option<&str>) {
            self.objects
                .lock()
                .unwrap()
                .insert(key.to_string(), bytes);
            let mut vals = self.validators.lock().unwrap();
            match validator {
                Some(v) => {
                    vals.insert(key.to_string(), v.to_string());
                }
                None => {
                    vals.remove(key);
                }
            }
        }
    }

    #[derive(Clone)]
    struct SharedMutableStore(Arc<MutableCountingStore>);

    impl ParquetKeyValidator for MutableCountingStore {
        fn probe_key<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Option<String>> {
            let trimmed = key.trim_start_matches('/').to_string();
            Box::pin(async move { self.validators.lock().unwrap().get(&trimmed).cloned() })
        }
    }

    impl ZarrStore for SharedMutableStore {
        fn get<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
            let k = key.trim_start_matches('/').to_string();
            Box::pin(async move { Ok(self.0.objects.lock().unwrap().get(&k).cloned()) })
        }

        fn get_range<'a>(
            &'a self,
            key: &'a str,
            start: u64,
            end: u64,
        ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
            let k = key.trim_start_matches('/').to_string();
            Box::pin(async move {
                self.0.range_calls.fetch_add(1, Ordering::Relaxed);
                let guard = self.0.objects.lock().unwrap();
                let Some(data) = guard.get(&k) else {
                    return Ok(None);
                };
                Ok(Some(data[start as usize..end as usize].to_vec()))
            })
        }

        fn get_suffix_with_size<'a>(
            &'a self,
            key: &'a str,
            suffix_bytes: u64,
        ) -> BoxFuture<'a, Result<Option<(Vec<u8>, u64)>, ZarrError>> {
            let k = key.trim_start_matches('/').to_string();
            Box::pin(async move {
                self.0.suffix_calls.fetch_add(1, Ordering::Relaxed);
                let guard = self.0.objects.lock().unwrap();
                let Some(data) = guard.get(&k) else {
                    return Ok(None);
                };
                let total = data.len() as u64;
                let start = total.saturating_sub(suffix_bytes) as usize;
                Ok(Some((data[start..].to_vec(), total)))
            })
        }

        fn get_suffix_with_size_and_validator<'a>(
            &'a self,
            key: &'a str,
            suffix_bytes: u64,
        ) -> BoxFuture<
            'a,
            Result<Option<cogzilla_zarr::store::SuffixWithSizeAndValidator>, ZarrError>,
        > {
            let k = key.trim_start_matches('/').to_string();
            Box::pin(async move {
                self.0.suffix_calls.fetch_add(1, Ordering::Relaxed);
                let guard = self.0.objects.lock().unwrap();
                let Some(data) = guard.get(&k) else {
                    return Ok(None);
                };
                let val = self.0.validators.lock().unwrap().get(&k).cloned();
                let total = data.len() as u64;
                let start = total.saturating_sub(suffix_bytes) as usize;
                Ok(Some((data[start..].to_vec(), total, val)))
            })
        }

        fn get_ranges_for_key<'a>(
            &'a self,
            key: &'a str,
            ranges: &'a [(u64, u64)],
        ) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, ZarrError>> {
            let k = key.trim_start_matches('/').to_string();
            let ranges_owned = ranges.to_vec();
            Box::pin(async move {
                self.0.range_calls.fetch_add(1, Ordering::Relaxed);
                let guard = self.0.objects.lock().unwrap();
                let Some(data) = guard.get(&k) else {
                    return Ok(vec![None; ranges_owned.len()]);
                };
                Ok(ranges_owned
                    .into_iter()
                    .map(|(off, len)| Some(data[off as usize..(off + len) as usize].to_vec()))
                    .collect())
            })
        }

        fn get_ranges_for_key_validated<'a>(
            &'a self,
            key: &'a str,
            ranges: &'a [(u64, u64)],
            _validator: Option<&'a str>,
        ) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, ZarrError>> {
            self.get_ranges_for_key(key, ranges)
        }

        fn is_remote_store(&self) -> bool {
            true
        }

        fn get_external_ranges<'a>(
            &'a self,
            uri: &'a str,
            ranges: &'a [(u64, u64)],
        ) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, ZarrError>> {
            let u = uri.to_string();
            let ranges_owned = ranges.to_vec();
            Box::pin(async move {
                let guard = self.0.objects.lock().unwrap();
                let Some(data) = guard.get(&u) else {
                    return Ok(vec![None; ranges_owned.len()]);
                };
                Ok(ranges_owned
                    .into_iter()
                    .map(|(off, len)| Some(data[off as usize..(off + len) as usize].to_vec()))
                    .collect())
            })
        }
    }

    #[test]
    fn parquet_ref_store_revalidates_changed_refs_and_drops_footer_and_row_groups() {
        let mk_chunk = |val: f32| -> Vec<u8> {
            [val; 4].iter().flat_map(|v| v.to_le_bytes()).collect()
        };
        let chunk_10 = mk_chunk(10.0);
        let chunk_200 = mk_chunk(200.0);

        let parq_v1 = build_two_rg_parquet(&[
            ("https://cdn.example/data_10.bin", 0, chunk_10.len() as i64, None),
            ("", 0, 0, None),
            ("", 0, 0, None),
            ("", 0, 0, None),
        ]);
        let parq_v2 = build_two_rg_parquet(&[
            ("https://cdn.example/data_200.bin", 0, chunk_200.len() as i64, None),
            ("", 0, 0, None),
            ("", 0, 0, None),
            ("", 0, 0, None),
        ]);

        let zmeta = serde_json::json!({
            "zarr_consolidated_format": 1,
            "record_size": 4,
            "metadata": {
                ".zgroup": { "zarr_format": 2 },
                "v/.zarray": {
                    "zarr_format": 2,
                    "shape": [4, 4],
                    "chunks": [2, 2],
                    "dtype": "<f4",
                    "fill_value": "NaN",
                    "order": "C",
                    "dimension_separator": ".",
                    "filters": null,
                    "compressor": null
                }
            }
        });
        let zmeta_bytes = serde_json::to_vec(&zmeta).unwrap();

        let backing = Arc::new(MutableCountingStore::new());
        backing.put(".zmetadata", zmeta_bytes.clone(), Some("meta-v1"));
        backing.put("v/refs.0.parq", parq_v1, Some("refs-v1"));
        backing.put("https://cdn.example/data_10.bin", chunk_10, Some("d10"));
        backing.put("https://cdn.example/data_200.bin", chunk_200, Some("d200"));

        let kv: Arc<dyn ParquetKeyValidator> = Arc::clone(&backing) as Arc<dyn ParquetKeyValidator>;
        let pstore = ParquetRefStore::from_zmetadata_bytes(
            SharedMutableStore(Arc::clone(&backing)),
            "https://cdn.example/store.parq",
            &zmeta_bytes,
        )
        .unwrap()
        .with_key_validator(kv);

        let meta = pstore.hierarchy().array("v").unwrap();
        let wb1 = run_async(read_chunk_window(&pstore, "v", meta, 0, 0, 2, 2)).unwrap();
        assert_eq!(wb1.blocks[0].as_ref().unwrap().data.get_f32(0), 10.0);
        assert_eq!(backing.suffix_calls.load(Ordering::Relaxed), 1);
        assert_eq!(backing.range_calls.load(Ordering::Relaxed), 1);
        assert_eq!(pstore.refs_generation(), 0);

        // Unchanged validator keeps cached footer and row groups with zero extra reads.
        assert!(!run_async(pstore.revalidate_refs()));
        assert_eq!(pstore.refs_generation(), 0);
        let wb1_cached = run_async(read_chunk_window(&pstore, "v", meta, 0, 0, 2, 2)).unwrap();
        assert_eq!(wb1_cached.blocks[0].as_ref().unwrap().data.get_f32(0), 10.0);
        assert_eq!(backing.suffix_calls.load(Ordering::Relaxed), 1);
        assert_eq!(backing.range_calls.load(Ordering::Relaxed), 1);

        // Replace v/refs.0.parq in place without touching .zmetadata.
        backing.put("v/refs.0.parq", parq_v2.clone(), Some("refs-v2"));
        assert!(run_async(pstore.revalidate_refs()));
        assert_eq!(pstore.refs_generation(), 1);

        let wb2 = run_async(read_chunk_window(&pstore, "v", meta, 0, 0, 2, 2)).unwrap();
        assert_eq!(wb2.blocks[0].as_ref().unwrap().data.get_f32(0), 200.0);
        assert_eq!(backing.suffix_calls.load(Ordering::Relaxed), 2);
        assert_eq!(backing.range_calls.load(Ordering::Relaxed), 2);

        // Missing validator on a loaded partition conservatively invalidates it on revalidate.
        backing.put("v/refs.0.parq", parq_v2, None);
        assert!(run_async(pstore.revalidate_refs()));
        assert_eq!(pstore.refs_generation(), 2);
    }

    #[tokio::test]
    async fn parquet_ref_store_generation_advance_between_lookup_and_insert_does_not_poison_next_gen()
    {
        use std::collections::HashMap;
        use std::sync::Mutex;

        struct DecodedCachingStore {
            inner: Arc<MutableCountingStore>,
            decoded: Mutex<HashMap<String, Arc<Vec<u8>>>>,
            pause_range: Mutex<Option<(Arc<tokio::sync::Notify>, Arc<tokio::sync::Notify>)>>,
        }

        impl ZarrStore for DecodedCachingStore {
            fn has_decoded_chunk_cache(&self) -> bool {
                true
            }

            fn get_decoded_chunk(&self, key: &str) -> Option<Arc<Vec<u8>>> {
                self.decoded.lock().unwrap().get(key).cloned()
            }

            fn put_decoded_chunk(&self, key: &str, bytes: Arc<Vec<u8>>) {
                self.decoded.lock().unwrap().insert(key.to_string(), bytes);
            }

            fn get<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
                let inner = Arc::clone(&self.inner);
                let key = key.to_string();
                Box::pin(async move { SharedMutableStore(inner).get(&key).await })
            }

            fn get_suffix_with_size<'a>(
                &'a self,
                key: &'a str,
                suffix_bytes: u64,
            ) -> BoxFuture<'a, Result<Option<(Vec<u8>, u64)>, ZarrError>> {
                let inner = Arc::clone(&self.inner);
                let key = key.to_string();
                Box::pin(async move {
                    SharedMutableStore(inner)
                        .get_suffix_with_size(&key, suffix_bytes)
                        .await
                })
            }

            fn get_ranges_for_key<'a>(
                &'a self,
                key: &'a str,
                ranges: &'a [(u64, u64)],
            ) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, ZarrError>> {
                let inner = Arc::clone(&self.inner);
                let key = key.to_string();
                let ranges = ranges.to_vec();
                let gate = self.pause_range.lock().unwrap().take();
                Box::pin(async move {
                    let out = SharedMutableStore(inner)
                        .get_ranges_for_key(&key, &ranges)
                        .await?;
                    if let Some((entered, release)) = gate {
                        entered.notify_one();
                        release.notified().await;
                    }
                    Ok(out)
                })
            }

            fn get_ranges_for_key_validated<'a>(
                &'a self,
                key: &'a str,
                ranges: &'a [(u64, u64)],
                _validator: Option<&'a str>,
            ) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, ZarrError>> {
                self.get_ranges_for_key(key, ranges)
            }
        }

        let chunk_v1: Vec<u8> = [1.0f32; 4].iter().flat_map(|v| v.to_le_bytes()).collect();
        let chunk_v2: Vec<u8> = [99.0f32; 4].iter().flat_map(|v| v.to_le_bytes()).collect();

        let parq_v1 = build_two_rg_parquet(&[
            ("https://cdn.example/c1.bin", 0, chunk_v1.len() as i64, None),
            ("", 0, 0, None),
            ("", 0, 0, None),
            ("", 0, 0, None),
        ]);
        let parq_v2 = build_two_rg_parquet(&[
            ("https://cdn.example/c2.bin", 0, chunk_v2.len() as i64, None),
            ("", 0, 0, None),
            ("", 0, 0, None),
            ("", 0, 0, None),
        ]);
        let zmeta = serde_json::json!({
            "zarr_consolidated_format": 1,
            "record_size": 10,
            "metadata": {
                ".zgroup": { "zarr_format": 2 },
                "v/.zarray": {
                    "zarr_format": 2,
                    "shape": [2, 2],
                    "chunks": [2, 2],
                    "dtype": "<f4",
                    "compressor": null,
                    "fill_value": "NaN",
                    "order": "C",
                    "filters": null
                }
            }
        });
        let zmeta_bytes = serde_json::to_vec(&zmeta).unwrap();

        let backing = Arc::new(MutableCountingStore::new());
        backing.put(".zmetadata", zmeta_bytes.clone(), Some("meta-v1"));
        backing.put("v/refs.0.parq", parq_v1, Some("refs-v1"));
        backing.put("https://cdn.example/c1.bin", chunk_v1.clone(), Some("c1"));
        backing.put("https://cdn.example/c2.bin", chunk_v2.clone(), Some("c2"));

        let entered = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());

        let wrapper = DecodedCachingStore {
            inner: Arc::clone(&backing),
            decoded: Mutex::new(HashMap::new()),
            pause_range: Mutex::new(Some((Arc::clone(&entered), Arc::clone(&release)))),
        };
        let kv: Arc<dyn ParquetKeyValidator> = Arc::clone(&backing) as Arc<dyn ParquetKeyValidator>;
        let pstore = Arc::new(
            ParquetRefStore::from_zmetadata_bytes(
                wrapper,
                "https://cdn.example/store.parq",
                &zmeta_bytes,
            )
            .unwrap()
            .with_key_validator(kv),
        );

        // 1. Capture gen-0 before lookup; start gen-0 resolution which pauses inside row-group load.
        let gen0 = pstore.decoded_chunk_generation();
        assert_eq!(gen0, 0);
        assert!(pstore.get_decoded_chunk_at("v/0.0", gen0).is_none());

        let p_task = Arc::clone(&pstore);
        let resolve_v1 = tokio::spawn(async move { p_task.resolve_chunk("v/0.0").await.unwrap() });
        entered.notified().await;

        // 2. While gen-0 row-group load is paused, replace partition and advance generation to 1.
        backing.put("v/refs.0.parq", parq_v2, Some("refs-v2"));
        assert!(pstore.revalidate_refs().await);
        assert_eq!(pstore.refs_generation(), 1);

        // 3. Release paused gen-0 row-group load and attempt stale gen-0 decoded-chunk insert.
        release.notify_one();
        let loc_v1 = resolve_v1.await.unwrap().expect("gen-0 location");
        assert!(matches!(loc_v1, ChunkLocation::ByteRange { ref uri, .. } if uri.as_ref() == "https://cdn.example/c1.bin"));
        pstore.put_decoded_chunk_at("v/0.0", gen0, Arc::new(chunk_v1));

        // 4. Generation-1 decoded cache MUST NOT be poisoned by gen-0 data, and row-group cache
        //    MUST NOT have cached the stale gen-0 row group!
        assert!(
            pstore.get_decoded_chunk_at("v/0.0", 1).is_none(),
            "gen-0 insert must not poison gen-1 decoded chunk cache"
        );
        assert!(pstore.get_decoded_chunk("v/0.0").is_none());

        let loc_v2 = pstore.resolve_chunk("v/0.0").await.unwrap().expect("gen-1 location");
        assert!(
            matches!(loc_v2, ChunkLocation::ByteRange { ref uri, .. } if uri.as_ref() == "https://cdn.example/c2.bin"),
            "gen-1 resolve must see c2.bin, not stale gen-0 row group: {loc_v2:?}"
        );
    }

    #[tokio::test]
    async fn parquet_ref_store_detects_replacement_between_footer_and_row_group_io_1703() {
        use std::sync::atomic::AtomicBool;

        struct SwapAfterFooterStore {
            state: Mutex<(String, Vec<u8>)>,
            next_state: Mutex<Option<(String, Vec<u8>)>>,
            swapped: AtomicBool,
        }

        impl ZarrStore for SwapAfterFooterStore {
            fn get<'a>(&'a self, _key: &'a str) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
                Box::pin(async { Ok(None) })
            }

            fn get_suffix_with_size_and_validator<'a>(
                &'a self,
                _key: &'a str,
                suffix_bytes: u64,
            ) -> BoxFuture<
                'a,
                Result<Option<cogzilla_zarr::store::SuffixWithSizeAndValidator>, ZarrError>,
            > {
                Box::pin(async move {
                    let (rev, bytes) = self.state.lock().unwrap().clone();
                    let total = bytes.len() as u64;
                    let start = total.saturating_sub(suffix_bytes) as usize;
                    Ok(Some((bytes[start..].to_vec(), total, Some(rev))))
                })
            }

            fn get_range_validated<'a>(
                &'a self,
                key: &'a str,
                start: u64,
                end: u64,
                validator: Option<&'a str>,
            ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
                let key = key.to_string();
                let expected = validator.map(str::to_string);
                Box::pin(async move {
                    // Replace Parquet file between footer read and row-group I/O without any
                    // manual generation bump or `revalidate_refs()` call.
                    if let Some(next) = self.next_state.lock().unwrap().take() {
                        *self.state.lock().unwrap() = next;
                        self.swapped.store(true, Ordering::SeqCst);
                    }
                    let (rev, bytes) = self.state.lock().unwrap().clone();
                    if let Some(ref exp) = expected
                        && *exp != rev
                    {
                        return Err(ZarrError::SourceChanged { key });
                    }
                    Ok(Some(bytes[start as usize..end as usize].to_vec()))
                })
            }
        }

        let parq_v1 = build_two_rg_parquet(&[
            ("https://cdn.example/c1.bin", 0, 16, None),
            ("", 0, 0, None),
            ("", 0, 0, None),
            ("", 0, 0, None),
        ]);
        let parq_v2 = build_two_rg_parquet(&[
            ("https://cdn.example/c2.bin", 0, 16, None),
            ("", 0, 0, None),
            ("", 0, 0, None),
            ("", 0, 0, None),
        ]);
        let zmeta = serde_json::json!({
            "zarr_consolidated_format": 1,
            "record_size": 10,
            "metadata": {
                ".zgroup": { "zarr_format": 2 },
                "v/.zarray": {
                    "zarr_format": 2,
                    "shape": [2, 2],
                    "chunks": [2, 2],
                    "dtype": "<f4",
                    "compressor": null,
                    "fill_value": "NaN",
                    "order": "C",
                    "filters": null
                }
            }
        });
        let zmeta_bytes = serde_json::to_vec(&zmeta).unwrap();

        let store = SwapAfterFooterStore {
            state: Mutex::new(("parq-v1".to_string(), parq_v1)),
            next_state: Mutex::new(Some(("parq-v2".to_string(), parq_v2))),
            swapped: AtomicBool::new(false),
        };
        let pstore = ParquetRefStore::from_zmetadata_bytes(
            store,
            "https://cdn.example/store.parq",
            &zmeta_bytes,
        )
        .unwrap();

        // First resolve reads v1 footer, then v1->v2 swap happens right before row-group I/O:
        // must detect revision change cleanly via `ZarrError::SourceChanged`!
        let err = pstore
            .resolve_chunk("v/0.0")
            .await
            .expect_err("replacement between footer and row-group I/O must return SourceChanged");
        assert!(matches!(err, ZarrError::SourceChanged { .. }), "got {err:?}");
        assert_eq!(pstore.refs_generation(), 1);

        // Next resolve re-reads v2 footer + v2 row-group cleanly.
        let loc_v2 = pstore.resolve_chunk("v/0.0").await.unwrap().expect("v2 loc");
        assert!(
            matches!(loc_v2, ChunkLocation::ByteRange { ref uri, .. } if uri.as_ref() == "https://cdn.example/c2.bin"),
            "expected v2 target after SourceChanged eviction, got {loc_v2:?}"
        );
    }

    #[tokio::test]
    async fn parquet_ref_store_handles_head_only_validator_when_range_206_omits_etag() {
        // Simulates an HTTP origin/proxy that emits `ETag` on `HEAD` (`probe_key`) but omits
        // `ETag` on `206 Partial Content` responses. If `ParquetRefStore` copied the `HEAD`-only
        // validator into `CachedFooter.validator`, follow-up validated range reads would fail
        // closed with `ZarrError::SourceChanged`. Meanwhile `revalidate_refs()` must still use
        // the `HEAD` validator to detect partition replacement.
        struct HeadOnlyEtagStore {
            state: Mutex<(String, Vec<u8>)>,
        }

        impl ParquetKeyValidator for HeadOnlyEtagStore {
            fn probe_key<'a>(&'a self, _key: &'a str) -> BoxFuture<'a, Option<String>> {
                Box::pin(async move { Some(self.state.lock().unwrap().0.clone()) })
            }
        }

        #[derive(Clone)]
        struct SharedHeadOnly(Arc<HeadOnlyEtagStore>);

        impl ZarrStore for SharedHeadOnly {
            fn get<'a>(&'a self, _key: &'a str) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
                Box::pin(async { Ok(None) })
            }

            fn get_suffix_with_size_and_validator<'a>(
                &'a self,
                _key: &'a str,
                suffix_bytes: u64,
            ) -> BoxFuture<
                'a,
                Result<Option<cogzilla_zarr::store::SuffixWithSizeAndValidator>, ZarrError>,
            > {
                Box::pin(async move {
                    let bytes = self.0.state.lock().unwrap().1.clone();
                    let total = bytes.len() as u64;
                    let start = total.saturating_sub(suffix_bytes) as usize;
                    // 206 Partial Content omits ETag -> validator is None.
                    Ok(Some((bytes[start..].to_vec(), total, None)))
                })
            }

            fn get_range_validated<'a>(
                &'a self,
                key: &'a str,
                start: u64,
                end: u64,
                validator: Option<&'a str>,
            ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
                let key = key.to_string();
                let fail_closed = validator.is_some();
                Box::pin(async move {
                    if fail_closed {
                        return Err(ZarrError::SourceChanged { key });
                    }
                    let bytes = self.0.state.lock().unwrap().1.clone();
                    Ok(Some(bytes[start as usize..end as usize].to_vec()))
                })
            }

            fn get_ranges_for_key_validated<'a>(
                &'a self,
                key: &'a str,
                ranges: &'a [(u64, u64)],
                validator: Option<&'a str>,
            ) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, ZarrError>> {
                let key = key.to_string();
                let ranges = ranges.to_vec();
                let fail_closed = validator.is_some();
                Box::pin(async move {
                    if fail_closed {
                        return Err(ZarrError::SourceChanged { key });
                    }
                    let bytes = self.0.state.lock().unwrap().1.clone();
                    Ok(ranges
                        .into_iter()
                        .map(|(off, len)| Some(bytes[off as usize..(off + len) as usize].to_vec()))
                        .collect())
                })
            }
        }

        let parq_v1 = build_two_rg_parquet(&[
            ("https://cdn.example/h1.bin", 0, 16, None),
            ("", 0, 0, None),
            ("", 0, 0, None),
            ("", 0, 0, None),
        ]);
        let parq_v2 = build_two_rg_parquet(&[
            ("https://cdn.example/h2.bin", 0, 16, None),
            ("", 0, 0, None),
            ("", 0, 0, None),
            ("", 0, 0, None),
        ]);
        let zmeta = serde_json::json!({
            "zarr_consolidated_format": 1,
            "record_size": 10,
            "metadata": {
                ".zgroup": { "zarr_format": 2 },
                "v/.zarray": {
                    "zarr_format": 2,
                    "shape": [2, 2],
                    "chunks": [2, 2],
                    "dtype": "<f4",
                    "compressor": null,
                    "fill_value": "NaN",
                    "order": "C",
                    "filters": null
                }
            }
        });
        let zmeta_bytes = serde_json::to_vec(&zmeta).unwrap();

        let backing = Arc::new(HeadOnlyEtagStore {
            state: Mutex::new(("e:\"v1\"".to_string(), parq_v1)),
        });
        let kv: Arc<dyn ParquetKeyValidator> = Arc::clone(&backing) as Arc<dyn ParquetKeyValidator>;
        let pstore = ParquetRefStore::from_zmetadata_bytes(
            SharedHeadOnly(Arc::clone(&backing)),
            "https://cdn.example/store.parq",
            &zmeta_bytes,
        )
        .unwrap()
        .with_key_validator(kv);

        // Initial resolve succeeds without sending a HEAD-only validator on 206 range reads.
        let loc_v1 = pstore.resolve_chunk("v/0.0").await.unwrap().expect("v1 loc");
        assert!(
            matches!(loc_v1, ChunkLocation::ByteRange { ref uri, .. } if uri.as_ref() == "https://cdn.example/h1.bin"),
            "expected v1 target, got {loc_v1:?}"
        );

        // Because the 206 suffix response omitted a validator, the cached footer is unversioned
        // (never stitched to a separate HEAD ETag), so revalidate_refs conservatively evicts it.
        assert!(pstore.revalidate_refs().await);
        assert_eq!(pstore.refs_generation(), 1);

        // Replace partition + HEAD validator -> next resolve fetches v2 cleanly.
        *backing.state.lock().unwrap() = ("e:\"v2\"".to_string(), parq_v2);
        let loc_v2 = pstore.resolve_chunk("v/0.0").await.unwrap().expect("v2 loc");
        assert!(
            matches!(loc_v2, ChunkLocation::ByteRange { ref uri, .. } if uri.as_ref() == "https://cdn.example/h2.bin"),
            "expected v2 target after revalidation, got {loc_v2:?}"
        );
    }

    #[tokio::test]
    async fn parquet_ref_store_preserves_reference_holes_without_exposing_physical_decoys() {
        // Array `v` has shape [4, 8] and chunks [2, 2] -> 2x4 = 8 chunks (flat indices 0..8),
        // record_size = 4 -> refs.0.parq covers chunks 0..4, refs.1.parq covers chunks 4..8.
        // Partition 0 exists: row 0 is inline, row 1 is a NULL reference hole.
        // Partition 1 is absent: chunks 4..8 (`v/1.0`, ...) must still fall back to StoreKey.
        let parq_0 = build_two_rg_parquet(&[
            ("", 0, 0, Some(b"real-chunk-0")),
            ("", 0, 0, None),
            ("", 0, 0, None),
            ("", 0, 0, None),
        ]);
        let zmeta = serde_json::json!({
            "zarr_consolidated_format": 1,
            "record_size": 4,
            "metadata": {
                ".zgroup": { "zarr_format": 2 },
                "v/.zarray": {
                    "zarr_format": 2,
                    "shape": [4, 8],
                    "chunks": [2, 2],
                    "dtype": "<f4",
                    "compressor": null,
                    "fill_value": "NaN",
                    "order": "C",
                    "filters": null
                }
            }
        });
        let zmeta_bytes = serde_json::to_vec(&zmeta).unwrap();

        let mut mem = MemoryStore::new();
        mem.insert("v/refs.0.parq", parq_0);
        // Plant physical decoy at the hole key `v/0.1` (row 1 of existing refs.0.parq).
        mem.insert("v/0.1", b"physical-decoy-at-hole".to_vec());
        // Plant real backing chunk at `v/1.0` (flat index 4 -> partition 1 missing -> fallback).
        mem.insert("v/1.0", b"missing-partition-fallback".to_vec());

        let pstore = ParquetRefStore::from_zmetadata_bytes(
            mem,
            "/tmp/fake.parq",
            &zmeta_bytes,
        )
        .unwrap();

        // Row 0 -> inline payload.
        assert_eq!(
            pstore.get("v/0.0").await.unwrap().as_deref(),
            Some(b"real-chunk-0".as_slice())
        );

        // Row 1 -> Parquet reference hole (None), must NOT expose physical decoy at `v/0.1`!
        assert_eq!(pstore.get("v/0.1").await.unwrap(), None);
        assert_eq!(pstore.size("v/0.1").await.unwrap(), None);
        assert_eq!(pstore.get_range("v/0.1", 0, 4).await.unwrap(), None);
        assert_eq!(
            pstore.get_ranges_for_key("v/0.1", &[(0, 4)]).await.unwrap(),
            vec![None]
        );

        // Row 4 (`v/1.0`) -> missing partition `refs.1.parq` keeps explicit backing-store fallback!
        assert_eq!(
            pstore.get("v/1.0").await.unwrap().as_deref(),
            Some(b"missing-partition-fallback".as_slice())
        );
    }
}
