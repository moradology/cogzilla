//! Pure-Rust VirtualiZarr / Kerchunk Parquet reference store reader (`#713`).
//!
//! Opens partitioned Kerchunk Parquet stores (`.zmetadata` with optional `"record_size"` +
//! `<var>/refs.<N>.parq` or `refs.<N>.parq`) via `cogzilla-parquet`, resolving chunks lazily:
//! - Opening reads only `.zmetadata` (0 Parquet files fetched up front).
//! - Resolving a chunk maps its C-order grid coordinate to `(file_idx, row_in_file)`, reads the
//!   Parquet footer in 1 suffix Range GET (cached), binary-searches the single containing RowGroup,
//!   fetches ONLY the projected `(path, offset, size, raw)` column ranges for that RowGroup via
//!   [`ZarrStore::get_ranges_for_key`], and caches decoded RowGroup locations for nearby tile chunks.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

use cogzilla_parquet::{
    FooterParse, ParquetError, SPECULATIVE_FOOTER_BYTES, decode_column_chunk, parse_footer_from_tail,
};
use serde_json::Value;

use crate::codecs::MAX_DECODED_CHUNK_BYTES;
use crate::hierarchy::{BoxFuture, ZarrHierarchy, ZarrNode, ZarrStore};
use crate::kerchunk::resolve_target_uri;
use crate::virtual_store::{ChunkLocation, VirtualChunkResolver};
use crate::{ChunkKeyEncoding, ZarrError};

pub const DEFAULT_PARQUET_RECORD_SIZE: u64 = 100_000;
const MAX_CACHED_FOOTERS: usize = 256;
const MAX_CACHED_ROW_GROUPS: usize = 32;

#[derive(Debug, Clone)]
struct VarGrid {
    chunk_counts: Vec<u64>,
    key_encoding: ChunkKeyEncoding,
}

#[derive(Clone)]
struct CachedFooter {
    parq_key: String,
    file_size: u64,
    meta: Arc<cogzilla_parquet::FileMetaData>,
    rg_row_starts: Vec<u64>,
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
}

/// Virtual Zarr v2 store backed by Kerchunk Parquet partition files (`refs.<N>.parq`).
pub struct ParquetRefStore<S> {
    inner: S,
    manifest_uri: String,
    record_size: u64,
    zmetadata_raw: Vec<u8>,
    hierarchy: ZarrHierarchy,
    /// Sorted descending by variable prefix length so nested paths match longest prefix first.
    vars: Vec<(String, VarGrid)>,
    footers: Mutex<BoundedCache<String, Option<Arc<CachedFooter>>>>,
    row_groups: Mutex<BoundedCache<(String, usize), Arc<Vec<Option<ChunkLocation>>>>>,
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
        })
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

    async fn load_footer(&self, candidates: &[String]) -> Result<Option<Arc<CachedFooter>>, ZarrError> {
        let mut misses = Vec::with_capacity(candidates.len());
        {
            let guard = self.footers.lock().unwrap();
            for cand in candidates {
                match guard.get(cand) {
                    Some(Some(cached)) => return Ok(Some(cached)),
                    Some(None) => {}
                    None => misses.push(cand.clone()),
                }
            }
        }

        for cand in misses {
            let Some((tail, file_size)) = self
                .inner
                .get_suffix_with_size(&cand, SPECULATIVE_FOOTER_BYTES)
                .await?
            else {
                self.footers.lock().unwrap().insert(cand, None);
                continue;
            };
            let meta = match parse_footer_from_tail(&tail, file_size).map_err(|e| parquet_err(&cand, e))?
            {
                FooterParse::Complete(m) => m,
                FooterParse::NeedBytes { offset, length } => {
                    let meta_bytes = self
                        .inner
                        .get_range(&cand, offset, offset + length)
                        .await?
                        .ok_or_else(|| ZarrError::Io {
                            key: cand.clone(),
                            message: "Parquet file disappeared while reading extended footer".into(),
                        })?;
                    cogzilla_parquet::parse_file_metadata(&meta_bytes)
                        .map_err(|e| parquet_err(&cand, e))?
                }
            };

            let mut rg_row_starts = Vec::with_capacity(meta.row_groups.len());
            let mut acc = 0u64;
            for rg in &meta.row_groups {
                rg_row_starts.push(acc);
                acc = acc.saturating_add(rg.num_rows.max(0) as u64);
            }

            let entry = Arc::new(CachedFooter {
                parq_key: cand.clone(),
                file_size,
                meta: Arc::new(meta),
                rg_row_starts,
            });
            self.footers
                .lock()
                .unwrap()
                .insert(cand, Some(Arc::clone(&entry)));
            return Ok(Some(entry));
        }

        Ok(None)
    }

    async fn load_row_group(
        &self,
        footer: &CachedFooter,
        rg_idx: usize,
    ) -> Result<Arc<Vec<Option<ChunkLocation>>>, ZarrError> {
        let cache_key = (footer.parq_key.clone(), rg_idx);
        if let Some(hit) = self.row_groups.lock().unwrap().get(&cache_key) {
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
            .or_else(|| footer.meta.leaf_by_path(&["url"]));
        let offset_leaf = footer.meta.leaf_by_path(&["offset"]);
        let size_leaf = footer.meta.leaf_by_path(&["size"]);
        let raw_leaf = footer.meta.leaf_by_path(&["raw"]);

        let mut want_cols: Vec<(&cogzilla_parquet::LeafColumn, usize)> = Vec::with_capacity(4);
        let mut ranges: Vec<(u64, u64)> = Vec::with_capacity(4);
        for leaf in [path_leaf, offset_leaf, size_leaf, raw_leaf]
            .into_iter()
            .flatten()
        {
            if let Some(cm) = rg
                .columns
                .get(leaf.leaf_index)
                .and_then(|cc| cc.meta_data.as_ref())
            {
                let (s, e) = cm
                    .byte_range(footer.file_size)
                    .map_err(|er| parquet_err(&footer.parq_key, er))?;
                want_cols.push((leaf, ranges.len()));
                ranges.push((s, e.saturating_sub(s)));
            }
        }

        let fetched = if ranges.is_empty() {
            Vec::new()
        } else {
            self.inner
                .get_ranges_for_key(&footer.parq_key, &ranges)
                .await?
        };

        let decode_col = |leaf_opt: Option<&cogzilla_parquet::LeafColumn>| -> Result<Option<cogzilla_parquet::DecodedColumn>, ZarrError> {
            let Some(leaf) = leaf_opt else {
                return Ok(None);
            };
            let Some(&(_, slot)) = want_cols.iter().find(|(l, _)| l.leaf_index == leaf.leaf_index)
            else {
                return Ok(None);
            };
            let bytes = fetched
                .get(slot)
                .and_then(|o| o.as_deref())
                .ok_or_else(|| ZarrError::Io {
                    key: footer.parq_key.clone(),
                    message: format!("missing column chunk {:?}", leaf.path),
                })?;
            let cm = rg.columns[leaf.leaf_index]
                .meta_data
                .as_ref()
                .ok_or_else(|| ZarrError::Io {
                    key: footer.parq_key.clone(),
                    message: "missing Parquet ColumnMetaData".into(),
                })?;
            decode_column_chunk(leaf, cm, bytes)
                .map(Some)
                .map_err(|er| parquet_err(&footer.parq_key, er))
        };

        let paths = match decode_col(path_leaf)? {
            Some(dc) => dc
                .into_flat_strings()
                .map_err(|e| parquet_err(&footer.parq_key, e))?,
            None => vec![None; n_rows],
        };
        let offsets = match decode_col(offset_leaf)? {
            Some(dc) => dc
                .into_flat_i64()
                .map_err(|e| parquet_err(&footer.parq_key, e))?,
            None => vec![None; n_rows],
        };
        let sizes = match decode_col(size_leaf)? {
            Some(dc) => dc
                .into_flat_i64()
                .map_err(|e| parquet_err(&footer.parq_key, e))?,
            None => vec![None; n_rows],
        };
        let raws = match decode_col(raw_leaf)? {
            Some(dc) => dc
                .into_flat_bytes()
                .map_err(|e| parquet_err(&footer.parq_key, e))?,
            None => vec![None; n_rows],
        };

        let mut uri_interner: HashMap<String, Arc<str>> = HashMap::new();
        let mut locations = Vec::with_capacity(n_rows);
        for i in 0..n_rows {
            let p_opt = paths.get(i).and_then(|o| o.as_deref());
            let off = offsets.get(i).and_then(|o| *o).unwrap_or(0);
            let sz = sizes.get(i).and_then(|o| *o).unwrap_or(0);
            let r_opt = raws.get(i).and_then(|o| o.as_ref());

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
        self.row_groups
            .lock()
            .unwrap()
            .insert(cache_key, Arc::clone(&arc));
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

            // Deduplicate footer loads per distinct partition file, then group slots by (footer, rg_idx).
            for (candidates, slots) in file_groups {
                let Some(footer) = self.load_footer(&candidates).await? else {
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
                    let locs = self.load_row_group(&footer, rg_idx).await?;
                    for (slot, local_row) in rg_slots {
                        out[slot] = locs.get(local_row).cloned().flatten();
                    }
                }
            }

            Ok(out)
        })
    }
}

impl<S: ZarrStore> ZarrStore for ParquetRefStore<S> {
    fn get<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        let trimmed = key.trim_start_matches('/');
        Box::pin(async move {
            if trimmed == ".zmetadata" {
                return Ok(Some(self.zmetadata_raw.clone()));
            }
            if let Some(loc) = self.resolve_chunk(trimmed).await? {
                return match loc {
                    ChunkLocation::Inline(b) | ChunkLocation::FilteredInline { bytes: b, .. } => {
                        Ok(Some(b))
                    }
                    ChunkLocation::StoreKey(k) => self.inner.get(&k).await,
                    ChunkLocation::WholeObject { uri } => {
                        self.inner.check_external_uri(&uri)?;
                        self.inner
                            .get_external_object(&uri, MAX_DECODED_CHUNK_BYTES)
                            .await
                    }
                    ChunkLocation::ByteRange {
                        uri,
                        offset,
                        length,
                    }
                    | ChunkLocation::FilteredByteRange {
                        uri,
                        offset,
                        length,
                        ..
                    } => {
                        self.inner.check_external_uri(&uri)?;
                        let mut res = self
                            .inner
                            .get_external_ranges(&uri, &[(offset, length)])
                            .await?;
                        Ok(res.pop().flatten())
                    }
                };
            }
            self.inner.get(trimmed).await
        })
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codecs::hdf5_fletcher32;
    use crate::hierarchy::MemoryStore;
    use crate::reader::read_chunk_window;
    use cogzilla_parquet::compact::{CompactType, CompactWriter};
    use cogzilla_parquet::{CompressionCodec, Encoding, PARQUET_MAGIC, PhysicalType, Repetition};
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
        let mut file = Vec::from(*PARQUET_MAGIC);
        let mut rgs_meta = Vec::new();

        for rg_slice in rows.chunks(2) {
            let mut cols_meta = Vec::new();

            // col 0: path (OPTIONAL BYTE_ARRAY, ZSTD, PLAIN)
            let p_off = file.len() as i64;
            let p_page = encode_opt_bytes_page(
                &rg_slice
                    .iter()
                    .map(|r| if r.0.is_empty() { None } else { Some(r.0.as_bytes()) })
                    .collect::<Vec<_>>(),
            );
            file.extend_from_slice(&p_page.0);
            cols_meta.push((PhysicalType::ByteArray, "path", p_off, p_page.1, p_page.2));

            // col 1: offset (REQUIRED INT64, ZSTD, PLAIN)
            let o_off = file.len() as i64;
            let o_page = encode_req_i64_page(&[rg_slice[0].1, rg_slice[1].1]);
            file.extend_from_slice(&o_page.0);
            cols_meta.push((PhysicalType::Int64, "offset", o_off, o_page.1, o_page.2));

            // col 2: size (REQUIRED INT64, ZSTD, PLAIN)
            let s_off = file.len() as i64;
            let s_page = encode_req_i64_page(&[rg_slice[0].2, rg_slice[1].2]);
            file.extend_from_slice(&s_page.0);
            cols_meta.push((PhysicalType::Int64, "size", s_off, s_page.1, s_page.2));

            // col 3: raw (OPTIONAL BYTE_ARRAY, ZSTD, PLAIN)
            let r_off = file.len() as i64;
            let r_page = encode_opt_bytes_page(&[rg_slice[0].3, rg_slice[1].3]);
            file.extend_from_slice(&r_page.0);
            cols_meta.push((PhysicalType::ByteArray, "raw", r_off, r_page.1, r_page.2));

            rgs_meta.push(cols_meta);
        }

        let mut fmd = CompactWriter::new();
        let mut fl = 0;
        fmd.write_i32_field(&mut fl, 1, 2);
        fmd.write_field_hdr(&mut fl, 2, CompactType::List);
        fmd.write_list_header(CompactType::Struct, 5);
        let mut sl = 0;
        fmd.write_str_field(&mut sl, 4, "schema");
        fmd.write_i32_field(&mut sl, 5, 4);
        fmd.write_stop();
        for (name, pt, rep) in [
            ("path", PhysicalType::ByteArray, Repetition::Optional),
            ("offset", PhysicalType::Int64, Repetition::Required),
            ("size", PhysicalType::Int64, Repetition::Required),
            ("raw", PhysicalType::ByteArray, Repetition::Optional),
        ] {
            let mut sl = 0;
            fmd.write_i32_field(&mut sl, 1, pt as i32);
            fmd.write_i32_field(&mut sl, 3, rep as i32);
            fmd.write_str_field(&mut sl, 4, name);
            fmd.write_stop();
        }
        fmd.write_i64_field(&mut fl, 3, 4);
        fmd.write_field_hdr(&mut fl, 4, CompactType::List);
        fmd.write_list_header(CompactType::Struct, rgs_meta.len());
        for rg_cols in &rgs_meta {
            let mut rl = 0;
            fmd.write_field_hdr(&mut rl, 1, CompactType::List);
            fmd.write_list_header(CompactType::Struct, rg_cols.len());
            for &(pt, name, off, uncomp, comp) in rg_cols {
                let mut cc = 0;
                fmd.write_i64_field(&mut cc, 2, off);
                fmd.write_field_hdr(&mut cc, 3, CompactType::Struct);
                let mut cm = 0;
                fmd.write_i32_field(&mut cm, 1, pt as i32);
                fmd.write_field_hdr(&mut cm, 2, CompactType::List);
                fmd.write_list_header(CompactType::I32, 1);
                fmd.write_i32(Encoding::Plain as i32);
                fmd.write_field_hdr(&mut cm, 3, CompactType::List);
                fmd.write_list_header(CompactType::Binary, 1);
                fmd.write_binary(name.as_bytes());
                fmd.write_i32_field(&mut cm, 4, CompressionCodec::Zstd as i32);
                fmd.write_i64_field(&mut cm, 5, 2);
                fmd.write_i64_field(&mut cm, 6, uncomp as i64);
                fmd.write_i64_field(&mut cm, 7, comp as i64);
                fmd.write_i64_field(&mut cm, 9, off);
                fmd.write_stop();
                fmd.write_stop();
            }
            fmd.write_i64_field(&mut rl, 2, 128);
            fmd.write_i64_field(&mut rl, 3, 2);
            fmd.write_stop();
        }
        fmd.write_stop();

        file.extend_from_slice(&fmd.buf);
        file.extend_from_slice(&(fmd.buf.len() as u32).to_le_bytes());
        file.extend_from_slice(PARQUET_MAGIC);
        file
    }

    fn encode_req_i64_page(vals: &[i64]) -> (Vec<u8>, usize, usize) {
        let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let comp = cogzilla_codec::compress_zstd(&raw, 3).unwrap();
        wrap_v1_page(vals.len(), &raw, &comp)
    }

    fn encode_opt_bytes_page(vals: &[Option<&[u8]>]) -> (Vec<u8>, usize, usize) {
        let mut raw = Vec::new();
        let mut bits = 0u8;
        for (i, v) in vals.iter().enumerate() {
            if v.is_some() {
                bits |= 1 << i;
            }
        }
        let def_rle = [0x03u8, bits]; // bit-packed 1 group = 8 values
        raw.extend_from_slice(&(def_rle.len() as u32).to_le_bytes());
        raw.extend_from_slice(&def_rle);
        for v in vals.iter().flatten() {
            raw.extend_from_slice(&(v.len() as u32).to_le_bytes());
            raw.extend_from_slice(v);
        }
        let comp = cogzilla_codec::compress_zstd(&raw, 3).unwrap();
        wrap_v1_page(vals.len(), &raw, &comp)
    }

    fn wrap_v1_page(num_values: usize, raw: &[u8], comp: &[u8]) -> (Vec<u8>, usize, usize) {
        let mut hdr = CompactWriter::new();
        let mut last = 0;
        hdr.write_i32_field(&mut last, 1, 0);
        hdr.write_i32_field(&mut last, 2, raw.len() as i32);
        hdr.write_i32_field(&mut last, 3, comp.len() as i32);
        hdr.write_field_hdr(&mut last, 5, CompactType::Struct);
        let mut dh = 0;
        hdr.write_i32_field(&mut dh, 1, num_values as i32);
        hdr.write_i32_field(&mut dh, 2, Encoding::Plain as i32);
        hdr.write_i32_field(&mut dh, 3, Encoding::Rle as i32);
        hdr.write_i32_field(&mut dh, 4, Encoding::Rle as i32);
        hdr.write_stop();
        hdr.write_stop();
        let mut page = hdr.buf;
        page.extend_from_slice(comp);
        let clen = page.len();
        (page, raw.len(), clen)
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
        assert!(matches!(err, ZarrError::UpstreamRefused { status: 403, .. }), "{err}");
    }
}
