//! Zarr v3 `sharding_indexed` codec support (#366).
//!
//! Parses the `sharding_indexed` configuration, fetches only the shard index byte range (caching
//! parsed indices across neighbouring chunks), verifies optional `crc32c`, and fetches only the
//! exact inner-chunk byte ranges through [`ZarrStore::get_range`].

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, RwLock};

use futures_util::stream::{self, StreamExt};
use serde_json::Value;

use crate::codec_primitives::MAX_DECODED_CHUNK_BYTES;
use crate::codecs::decode_chunk_with_shape;
use crate::store::ZarrStore;
use crate::{ArrayMeta, CodecSpec, Endianness, ZarrError};

const EMPTY_SENTINEL: u64 = u64::MAX;

/// Where the shard index sits inside a shard object.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndexLocation {
    Start,
    End,
}

/// Parsed configuration of a Zarr v3 `sharding_indexed` codec.
#[derive(Debug, Clone)]
pub struct ShardingConfig {
    /// Inner chunk shape (divides the outer shard `meta.chunk_shape`).
    pub inner_chunk_shape: Vec<u64>,
    /// Number of inner chunks per shard along each dimension.
    pub chunks_per_shard: Vec<u64>,
    /// Codec chain for each inner chunk.
    pub inner_codecs: Vec<CodecSpec>,
    /// Codec chain for the shard index itself (`bytes` + optional `crc32c`).
    pub index_codecs: Vec<CodecSpec>,
    pub index_location: IndexLocation,
}

impl ShardingConfig {
    /// Inspect `meta.codecs` and parse `sharding_indexed` if present.
    pub fn from_meta(meta: &ArrayMeta) -> Result<Option<Self>, ZarrError> {
        let Some((shard_pos, spec)) = meta
            .codecs
            .iter()
            .enumerate()
            .find(|(_, c)| c.name == "sharding_indexed")
        else {
            return Ok(None);
        };
        if meta.codecs.len() > 1 {
            let others: Vec<&str> = meta
                .codecs
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != shard_pos)
                .map(|(_, c)| c.name.as_str())
                .collect();
            return Err(ZarrError::UnsupportedOperation {
                detail: format!(
                    "outer codecs around sharding_indexed are not supported: {others:?}"
                ),
            });
        }
        let cfg = &spec.configuration;
        let inner_chunk_shape = cfg
            .get("chunk_shape")
            .and_then(Value::as_array)
            .ok_or(ZarrError::MissingField {
                field: "sharding_indexed.configuration.chunk_shape",
            })?
            .iter()
            .map(|v| {
                v.as_u64().ok_or_else(|| ZarrError::BadField {
                    field: "sharding_indexed.configuration.chunk_shape",
                    detail: format!("{v} is not a non-negative integer"),
                })
            })
            .collect::<Result<Vec<u64>, _>>()?;

        if inner_chunk_shape.len() != meta.chunk_shape.len() {
            return Err(ZarrError::BadField {
                field: "sharding_indexed.configuration.chunk_shape",
                detail: format!(
                    "inner chunk rank {} != shard rank {}",
                    inner_chunk_shape.len(),
                    meta.chunk_shape.len()
                ),
            });
        }

        let mut chunks_per_shard = Vec::with_capacity(inner_chunk_shape.len());
        for (&shard_d, &inner_d) in meta.chunk_shape.iter().zip(&inner_chunk_shape) {
            if inner_d == 0 || !shard_d.is_multiple_of(inner_d) {
                return Err(ZarrError::BadField {
                    field: "sharding_indexed.configuration.chunk_shape",
                    detail: format!(
                        "shard dimension {shard_d} is not divisible by inner chunk dimension {inner_d}"
                    ),
                });
            }
            chunks_per_shard.push(shard_d / inner_d);
        }

        let inner_codecs = parse_codec_list(cfg.get("codecs"), "sharding_indexed.codecs")?;
        let require_inner_endian = !meta.is_string() && meta.dtype.bytes_per_sample() > 1;
        for c in &inner_codecs {
            if c.name == "bytes" {
                crate::parse_bytes_codec_endian(
                    &c.configuration,
                    require_inner_endian,
                    "sharding_indexed.codecs[].configuration.endian",
                )?;
            }
        }
        let index_codecs =
            parse_codec_list(cfg.get("index_codecs"), "sharding_indexed.index_codecs")?;
        for c in &index_codecs {
            if c.name == "bytes" {
                // Shard index entries are always uint64 (offset, nbytes) pairs, so byte order
                // always matters.
                crate::parse_bytes_codec_endian(
                    &c.configuration,
                    true,
                    "sharding_indexed.index_codecs[].configuration.endian",
                )?;
            }
        }

        let index_location = match cfg.get("index_location").and_then(Value::as_str) {
            None | Some("end") => IndexLocation::End,
            Some("start") => IndexLocation::Start,
            Some(other) => {
                return Err(ZarrError::BadField {
                    field: "sharding_indexed.configuration.index_location",
                    detail: format!("unexpected index_location {other:?}"),
                });
            }
        };

        Ok(Some(Self {
            inner_chunk_shape,
            chunks_per_shard,
            inner_codecs,
            index_codecs,
            index_location,
        }))
    }

    /// Checked total number of inner chunks in one shard (`None` on u64/usize overflow).
    pub fn checked_inner_chunk_count(&self) -> Option<usize> {
        let prod = self
            .chunks_per_shard
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d))?;
        usize::try_from(prod).ok()
    }

    /// Total number of inner chunks in one shard (saturates to `usize::MAX` on overflow).
    pub fn inner_chunk_count(&self) -> usize {
        self.checked_inner_chunk_count().unwrap_or(usize::MAX)
    }

    /// Fixed byte size of the encoded shard index on disk (supports `bytes` + optional `crc32c`),
    /// capped at [`MAX_DECODED_CHUNK_BYTES`].
    pub fn index_encoded_bytes(&self, shard_key: &str) -> Result<u64, ZarrError> {
        let count_u64 = self
            .chunks_per_shard
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| ZarrError::Codec {
                codec: "sharding_indexed".into(),
                chunk_key: shard_key.into(),
                detail: "shard inner chunk count overflow".into(),
            })?;
        let base = count_u64.checked_mul(16).ok_or_else(|| ZarrError::Codec {
            codec: "sharding_indexed".into(),
            chunk_key: shard_key.into(),
            detail: "shard index size overflow".into(),
        })?;
        let mut extra = 0u64;
        for c in &self.index_codecs {
            match c.name.as_str() {
                "bytes" => {}
                "crc32c" => {
                    extra = extra.checked_add(4).ok_or_else(|| ZarrError::Codec {
                        codec: "sharding_indexed".into(),
                        chunk_key: shard_key.into(),
                        detail: "shard index size overflow".into(),
                    })?;
                }
                other => {
                    return Err(ZarrError::Codec {
                        codec: "sharding_indexed".into(),
                        chunk_key: shard_key.into(),
                        detail: format!("unsupported shard index codec {other:?}"),
                    });
                }
            }
        }
        let total = base.checked_add(extra).ok_or_else(|| ZarrError::Codec {
            codec: "sharding_indexed".into(),
            chunk_key: shard_key.into(),
            detail: "shard index size overflow".into(),
        })?;
        if total > MAX_DECODED_CHUNK_BYTES as u64 {
            return Err(ZarrError::ChunkTooLarge {
                chunk_key: shard_key.into(),
                bytes: usize::try_from(total).unwrap_or(usize::MAX),
                cap: MAX_DECODED_CHUNK_BYTES,
            });
        }
        Ok(total)
    }

    fn index_endian(&self) -> Endianness {
        self.index_codecs
            .iter()
            .find(|c| c.name == "bytes")
            .and_then(|c| c.configuration.get("endian").and_then(Value::as_str))
            .map(|e| {
                if e == "big" {
                    Endianness::Big
                } else {
                    Endianness::Little
                }
            })
            .unwrap_or(Endianness::Little)
    }

}

/// Parsed shard index: `(offset, nbytes)` per inner chunk (`None` for empty sentinel holes),
/// paired with the optional shard object revision validator captured when the index was read.
#[derive(Debug, Clone)]
pub struct ShardIndex {
    pub entries: Vec<Option<(u64, u64)>>,
    pub validator: Option<String>,
}

impl ShardIndex {
    pub fn parse(
        cfg: &ShardingConfig,
        raw: &[u8],
        shard_key: &str,
    ) -> Result<Self, ZarrError> {
        let expected_len_u64 = cfg.index_encoded_bytes(shard_key)?;
        let expected_len =
            usize::try_from(expected_len_u64).map_err(|_| ZarrError::ChunkTooLarge {
                chunk_key: shard_key.into(),
                bytes: usize::MAX,
                cap: MAX_DECODED_CHUNK_BYTES,
            })?;
        if raw.len() != expected_len {
            return Err(ZarrError::Codec {
                codec: "sharding_indexed".into(),
                chunk_key: shard_key.into(),
                detail: format!(
                    "shard index length {} != expected {expected_len}",
                    raw.len()
                ),
            });
        }

        let mut payload = raw;
        for codec in cfg.index_codecs.iter().rev() {
            if codec.name == "crc32c" {
                payload = (crate::codecs::Checksum::Crc32c { prefix: false }).verify(payload, shard_key)?;
            }
        }

        let endian = cfg.index_endian();
        let count = cfg.checked_inner_chunk_count().ok_or_else(|| ZarrError::Codec {
            codec: "sharding_indexed".into(),
            chunk_key: shard_key.into(),
            detail: "shard inner chunk count overflow".into(),
        })?;
        if count.checked_mul(16) != Some(payload.len()) {
            return Err(ZarrError::Codec {
                codec: "sharding_indexed".into(),
                chunk_key: shard_key.into(),
                detail: format!("decoded shard index has {} bytes for {count} entries", payload.len()),
            });
        }
        let mut entries = Vec::new();
        entries.try_reserve_exact(count).map_err(|_| ZarrError::CapExceeded {
            kind: "shard index entries",
            computed: count.saturating_mul(std::mem::size_of::<Option<(u64, u64)>>()),
            cap: MAX_DECODED_CHUNK_BYTES,
        })?;
        for &[off_bytes, len_bytes] in payload.as_chunks::<8>().0.as_chunks::<2>().0 {
            let (off, len) = match endian {
                Endianness::Little => (u64::from_le_bytes(off_bytes), u64::from_le_bytes(len_bytes)),
                Endianness::Big => (u64::from_be_bytes(off_bytes), u64::from_be_bytes(len_bytes)),
            };
            if off == EMPTY_SENTINEL && len == EMPTY_SENTINEL {
                entries.push(None);
            } else {
                if len > MAX_DECODED_CHUNK_BYTES as u64 {
                    return Err(ZarrError::ChunkTooLarge {
                        chunk_key: shard_key.into(),
                        bytes: usize::try_from(len).unwrap_or(usize::MAX),
                        cap: MAX_DECODED_CHUNK_BYTES,
                    });
                }
                entries.push(Some((off, len)));
            }
        }
        Ok(Self {
            entries,
            validator: None,
        })
    }
}

const DEFAULT_MAX_SHARD_INDICES: usize = 256;

#[derive(Debug)]
struct BoundedShardIndices {
    map: HashMap<String, Option<Arc<ShardIndex>>>,
    order: VecDeque<String>,
    cap: usize,
}

impl BoundedShardIndices {
    fn get(&self, key: &str) -> Option<&Option<Arc<ShardIndex>>> {
        self.map.get(key)
    }

    fn insert(&mut self, key: String, value: Option<Arc<ShardIndex>>) {
        if let Some(slot) = self.map.get_mut(&key) {
            *slot = value;
            return;
        }
        while self.map.len() >= self.cap && let Some(oldest) = self.order.pop_front() {
            self.map.remove(&oldest);
        }
        self.order.push_back(key.clone());
        self.map.insert(key, value);
    }

    fn remove(&mut self, key: &str) {
        if self.map.remove(key).is_some() && let Some(pos) = self.order.iter().position(|k| k == key) {
            self.order.remove(pos);
        }
    }
}

/// Bounded FIFO thread-safe cache of parsed shard indices keyed by shard store key.
#[derive(Debug)]
pub struct ShardIndexCache {
    indices: RwLock<BoundedShardIndices>,
}

impl Default for ShardIndexCache {
    fn default() -> Self { Self::new() }
}

impl ShardIndexCache {
    pub fn new() -> Self { Self::with_capacity(DEFAULT_MAX_SHARD_INDICES) }

    pub fn with_capacity(cap: usize) -> Self {
        Self { indices: RwLock::new(BoundedShardIndices { map: HashMap::new(), order: VecDeque::new(), cap: cap.max(1) }) }
    }

    /// Evict a cached shard index (e.g. after detecting a concurrent shard replacement).
    pub fn remove(&self, shard_key: &str) {
        if let Ok(mut guard) = self.indices.write() {
            guard.remove(shard_key);
        }
    }

    fn parse_validate_and_cache(
        &self,
        shard_key: &str,
        cfg: &ShardingConfig,
        raw_index: &[u8],
        total_size_opt: Option<u64>,
        validator: Option<String>,
    ) -> Result<Arc<ShardIndex>, ZarrError> {
        let mut parsed_idx = ShardIndex::parse(cfg, raw_index, shard_key)?;
        parsed_idx.validator = validator;
        let parsed = Arc::new(parsed_idx);
        let index_bytes = raw_index.len() as u64;
        // Bounds-check every inner chunk range against the shard object size and index region
        // before caching (#386).
        for (i, entry) in parsed.entries.iter().enumerate() {
            let Some(&(off, len)) = entry.as_ref() else {
                continue;
            };
            let end = off.checked_add(len).ok_or_else(|| ZarrError::Codec {
                codec: "sharding_indexed".into(),
                chunk_key: shard_key.into(),
                detail: format!("shard index entry {i} byte range overflows u64"),
            })?;
            if let Some(total_size) = total_size_opt {
                if end > total_size {
                    return Err(ZarrError::Codec {
                        codec: "sharding_indexed".into(),
                        chunk_key: shard_key.into(),
                        detail: format!(
                            "shard index entry {i} range {off}..{end} exceeds shard size {total_size}"
                        ),
                    });
                }
                if len > 0 && cfg.index_location == IndexLocation::End {
                    let index_start =
                        total_size.checked_sub(index_bytes).ok_or_else(|| ZarrError::Codec {
                            codec: "sharding_indexed".into(),
                            chunk_key: shard_key.into(),
                            detail: format!(
                                "shard size {total_size} smaller than index size {index_bytes}"
                            ),
                        })?;
                    if end > index_start {
                        return Err(ZarrError::Codec {
                            codec: "sharding_indexed".into(),
                            chunk_key: shard_key.into(),
                            detail: format!(
                                "shard index entry {i} range {off}..{end} overlaps end shard index {index_start}..{total_size}"
                            ),
                        });
                    }
                }
            }
            if len > 0 && cfg.index_location == IndexLocation::Start && off < index_bytes {
                return Err(ZarrError::Codec {
                    codec: "sharding_indexed".into(),
                    chunk_key: shard_key.into(),
                    detail: format!(
                        "shard index entry {i} range {off}..{end} overlaps start shard index 0..{index_bytes}"
                    ),
                });
            }
        }
        if let Ok(mut guard) = self.indices.write() {
            guard.insert(shard_key.to_string(), Some(Arc::clone(&parsed)));
        }
        Ok(parsed)
    }

    /// Fetch (or return cached) parsed shard index for `shard_key` together with its optional
    /// revision validator. Returns `Ok(None)` if the entire shard object does not exist in `store`.
    pub async fn get_or_fetch(
        &self,
        store: &dyn ZarrStore,
        shard_key: &str,
        cfg: &ShardingConfig,
    ) -> Result<Option<Arc<ShardIndex>>, ZarrError> {
        if let Ok(guard) = self.indices.read()
            && let Some(cached) = guard.get(shard_key)
        {
            return Ok(cached.clone());
        }

        let index_bytes = cfg.index_encoded_bytes(shard_key)?;
        let (raw_opt, known_total_size, validator) = match cfg.index_location {
            IndexLocation::Start => match store
                .get_range_with_validator(shard_key, 0, index_bytes)
                .await?
            {
                Some((raw, val)) => (Some(raw), None, val),
                None => (None, None, None),
            },
            IndexLocation::End => {
                match store
                    .get_suffix_with_size_and_validator(shard_key, index_bytes)
                    .await?
                {
                    Some((raw, total_size, val)) => {
                        if total_size < index_bytes {
                            return Err(ZarrError::Codec {
                                codec: "sharding_indexed".into(),
                                chunk_key: shard_key.into(),
                                detail: format!(
                                    "shard size {total_size} smaller than index size {index_bytes}"
                                ),
                            });
                        }
                        (Some(raw), Some(total_size), val)
                    }
                    None => (None, None, None),
                }
            }
        };

        let Some(raw) = raw_opt else {
            if let Ok(mut guard) = self.indices.write() {
                guard.insert(shard_key.to_string(), None);
            }
            return Ok(None);
        };

        let total_size_opt = match known_total_size {
            Some(sz) => Some(sz),
            None => store.size(shard_key).await?,
        };
        let parsed = self.parse_validate_and_cache(shard_key, cfg, &raw, total_size_opt, validator)?;
        Ok(Some(parsed))
    }
}

/// Fetch and decode a single inner chunk from a sharded v3 array using ranged reads.
///
/// Returns `Ok(None)` if the shard or inner chunk is an unwritten hole (and `fill_value` is set).
pub async fn read_sharded_inner_chunk(
    store: &dyn ZarrStore,
    array_prefix: &str,
    meta: &ArrayMeta,
    cfg: &ShardingConfig,
    index_cache: &ShardIndexCache,
    inner_idx: &[u64],
) -> Result<Option<Vec<u8>>, ZarrError> {
    fetch_sharded_inner_chunk_raw(store, array_prefix, meta, cfg, index_cache, inner_idx)
        .await?
        .map(|(raw, key)| decode_sharded_inner_chunk(meta, cfg, &raw, &key))
        .transpose()
}

pub(crate) async fn fetch_sharded_inner_chunk_raw(
    store: &dyn ZarrStore,
    array_prefix: &str,
    meta: &ArrayMeta,
    cfg: &ShardingConfig,
    index_cache: &ShardIndexCache,
    inner_idx: &[u64],
) -> Result<Option<(Vec<u8>, String)>, ZarrError> {
    let mut batch = fetch_sharded_raw_batch(
        store,
        array_prefix,
        meta,
        cfg,
        index_cache,
        &[inner_idx.to_vec()],
        1,
    )
    .await?;
    Ok(batch.pop().flatten())
}

/// Per-shard revision metadata observed during [`fetch_sharded_raw_batch_with_meta`].
#[derive(Debug, Clone)]
pub(crate) struct ShardFetchMeta {
    pub(crate) validator: Option<String>,
    pub(crate) replaced: bool,
}

/// Group an admitted list of N-D inner-chunk coordinates by physical shard, resolve each unique
/// shard index once in parallel (up to `max_concurrency`), and fetch all needed inner-chunk byte
/// ranges per shard via a single [`ZarrStore::get_ranges_for_key`] call.
///
/// Output slots correspond 1-to-1 with `inner_indices`. Unwritten shards or sentinel holes yield
/// `Ok(None)` when `meta.fill_value.is_some()` and `Err(ZarrError::MissingChunk)` otherwise.
/// A payload promised by a valid shard index that returns `None` from the store is always an
/// error, even when `fill_value` is configured.
pub(crate) async fn fetch_sharded_raw_batch(
    store: &dyn ZarrStore,
    array_prefix: &str,
    meta: &ArrayMeta,
    cfg: &ShardingConfig,
    index_cache: &ShardIndexCache,
    inner_indices: &[Vec<u64>],
    max_concurrency: usize,
) -> Result<Vec<Option<(Vec<u8>, String)>>, ZarrError> {
    let (out, _) = fetch_sharded_raw_batch_with_meta(
        store,
        array_prefix,
        meta,
        cfg,
        index_cache,
        inner_indices,
        max_concurrency,
    )
    .await?;
    Ok(out)
}

/// Like [`fetch_sharded_raw_batch`], also returning per-shard revision metadata (`validator` and
/// whether a `SourceChanged` retry occurred) so callers can keep warm decoded-chunk hits
/// consistent with cold sibling fetches from the same shard.
pub(crate) async fn fetch_sharded_raw_batch_with_meta(
    store: &dyn ZarrStore,
    array_prefix: &str,
    meta: &ArrayMeta,
    cfg: &ShardingConfig,
    index_cache: &ShardIndexCache,
    inner_indices: &[Vec<u64>],
    max_concurrency: usize,
) -> Result<(Vec<Option<(Vec<u8>, String)>>, HashMap<String, ShardFetchMeta>), ZarrError> {
    if inner_indices.is_empty() {
        return Ok((Vec::new(), HashMap::new()));
    }

    let prefix = array_prefix.trim_matches('/');
    let mut shard_pos: HashMap<String, usize> = HashMap::new();
    // Per shard: list of (flat_idx, local_idx, caller_slots)
    struct ShardItem {
        flat: usize,
        local_idx: Vec<u64>,
        slots: Vec<usize>,
    }
    struct ShardGroup {
        shard_key: String,
        items: Vec<ShardItem>,
        flat_to_item: HashMap<usize, usize>,
    }
    let mut groups: Vec<ShardGroup> = Vec::new();

    for (slot, inner_idx) in inner_indices.iter().enumerate() {
        let ndim = inner_idx.len();
        if ndim != meta.rank() || ndim != cfg.inner_chunk_shape.len() || ndim != cfg.chunks_per_shard.len() {
            return Err(ZarrError::InvalidSelection {
                detail: format!("invalid shard index rank {ndim} for shape {:?}", meta.shape),
            });
        }
        let mut shard_idx = Vec::with_capacity(ndim);
        let mut local_idx = Vec::with_capacity(ndim);
        for (axis, (&idx_d, &cps)) in inner_idx.iter().zip(&cfg.chunks_per_shard).enumerate() {
            let inner = cfg.inner_chunk_shape[axis];
            if inner == 0 || cps == 0 || idx_d >= meta.shape[axis].div_ceil(inner) {
                return Err(ZarrError::InvalidSelection {
                    detail: format!("inner chunk index {idx_d} out of bounds on axis {axis}"),
                });
            }
            shard_idx.push(idx_d / cps);
            local_idx.push(idx_d % cps);
        }

        let rel_shard_key = meta.chunk_key(&shard_idx);
        let shard_key = if prefix.is_empty() {
            rel_shard_key
        } else {
            format!("{prefix}/{rel_shard_key}")
        };

        // Flat C-order index into shard index table
        let mut flat = 0usize;
        for (&loc, &cps) in local_idx.iter().zip(&cfg.chunks_per_shard) {
            let cps_usize = usize::try_from(cps).map_err(|_| ZarrError::Codec {
                codec: "sharding_indexed".into(),
                chunk_key: shard_key.clone(),
                detail: "shard inner chunk index overflow".into(),
            })?;
            let loc_usize = usize::try_from(loc).map_err(|_| ZarrError::Codec {
                codec: "sharding_indexed".into(),
                chunk_key: shard_key.clone(),
                detail: "shard inner chunk index overflow".into(),
            })?;
            flat = flat
                .checked_mul(cps_usize)
                .and_then(|v| v.checked_add(loc_usize))
                .ok_or_else(|| ZarrError::Codec {
                    codec: "sharding_indexed".into(),
                    chunk_key: shard_key.clone(),
                    detail: "shard inner chunk flat index overflow".into(),
                })?;
        }

        let g_idx = match shard_pos.get(&shard_key).copied() {
            Some(i) => i,
            None => {
                let i = groups.len();
                shard_pos.insert(shard_key.clone(), i);
                groups.push(ShardGroup {
                    shard_key,
                    items: Vec::new(),
                    flat_to_item: HashMap::new(),
                });
                i
            }
        };
        let group = &mut groups[g_idx];
        if let Some(&item_idx) = group.flat_to_item.get(&flat) {
            group.items[item_idx].slots.push(slot);
        } else {
            let item_idx = group.items.len();
            group.flat_to_item.insert(flat, item_idx);
            group.items.push(ShardItem {
                flat,
                local_idx,
                slots: vec![slot],
            });
        }
    }

    let has_fill = meta.has_fill_value();
    let concurrency = max_concurrency.max(1);
    let total_inner_chunks = cfg.inner_chunk_count();
    let uncompressed_shard_bytes = meta
        .chunk_shape
        .iter()
        .try_fold(meta.dtype.bytes_per_sample() as u64, |acc, &d| {
            acc.checked_mul(d)
        })
        .unwrap_or(u64::MAX);
    type DeliveredInnerChunk = (Vec<usize>, Vec<u8>, String);
    type ShardBatchOutcome = (String, ShardFetchMeta, Vec<DeliveredInnerChunk>);
    let shard_results: Vec<Result<ShardBatchOutcome, ZarrError>> =
        stream::iter(groups)
            .map(|group| async move {
                for attempt in 0..2 {
                    let mut tail_buf: Option<crate::ShardIndexTail> = None;
                    let shard_index_opt = if cfg.index_location == IndexLocation::End {
                        if let Ok(guard) = index_cache.indices.read()
                            && let Some(cached) = guard.get(&group.shard_key)
                        {
                            cached.clone()
                        } else {
                            let index_bytes = cfg.index_encoded_bytes(&group.shard_key)?;
                            match store
                                .get_shard_index_tail(
                                    &group.shard_key,
                                    index_bytes,
                                    group.items.len(),
                                    total_inner_chunks,
                                    uncompressed_shard_bytes,
                                )
                                .await?
                            {
                                None => {
                                    if let Ok(mut guard) = index_cache.indices.write() {
                                        guard.insert(group.shard_key.clone(), None);
                                    }
                                    None
                                }
                                Some(tail) => {
                                    if tail.total_size < index_bytes
                                        || (tail.raw.len() as u64) < index_bytes
                                    {
                                        return Err(ZarrError::Codec {
                                            codec: "sharding_indexed".into(),
                                            chunk_key: group.shard_key.clone(),
                                            detail: format!(
                                                "shard tail ({} bytes, total {}) smaller than index size {index_bytes}",
                                                tail.raw.len(),
                                                tail.total_size
                                            ),
                                        });
                                    }
                                    let idx_start = tail.raw.len() - index_bytes as usize;
                                    let parsed = index_cache.parse_validate_and_cache(
                                        &group.shard_key,
                                        cfg,
                                        &tail.raw[idx_start..],
                                        Some(tail.total_size),
                                        tail.validator.clone(),
                                    )?;
                                    if (tail.raw.len() as u64) > index_bytes {
                                        tail_buf = Some(tail);
                                    }
                                    Some(parsed)
                                }
                            }
                        }
                    } else {
                        index_cache
                            .get_or_fetch(store, &group.shard_key, cfg)
                            .await?
                    };

                    let Some(shard_index) = shard_index_opt else {
                        return if has_fill {
                            Ok((
                                group.shard_key,
                                ShardFetchMeta {
                                    validator: None,
                                    replaced: attempt > 0,
                                },
                                Vec::new(),
                            ))
                        } else {
                            Err(ZarrError::MissingChunk {
                                chunk_key: group.shard_key,
                            })
                        };
                    };
                    let shard_validator = shard_index.validator.clone();

                    let mut delivered = Vec::with_capacity(group.items.len());
                    let mut ranges: Vec<(u64, u64)> = Vec::new();
                    let mut active: Vec<(Vec<usize>, Vec<u64>, u64)> = Vec::new();
                    for item in &group.items {
                        let Some((offset, nbytes)) =
                            shard_index.entries.get(item.flat).copied().flatten()
                        else {
                            if has_fill {
                                continue;
                            }
                            return Err(ZarrError::MissingChunk {
                                chunk_key: format!("{}#{:?}", group.shard_key, item.local_idx),
                            });
                        };
                        if nbytes > MAX_DECODED_CHUNK_BYTES as u64 {
                            return Err(ZarrError::ChunkTooLarge {
                                chunk_key: format!("{}#{:?}", group.shard_key, item.local_idx),
                                bytes: usize::try_from(nbytes).unwrap_or(usize::MAX),
                                cap: MAX_DECODED_CHUNK_BYTES,
                            });
                        }
                        let end = offset.checked_add(nbytes).ok_or_else(|| ZarrError::Codec {
                            codec: "sharding_indexed".into(),
                            chunk_key: group.shard_key.clone(),
                            detail: "inner chunk byte range overflow".into(),
                        })?;

                        // Fast 1-RTT path: fulfill directly if wholly covered by the speculative tail.
                        if let Some(ref tail) = tail_buf
                            && offset >= tail.start
                            && end <= tail.start.saturating_add(tail.raw.len() as u64)
                        {
                            let rel_s = (offset - tail.start) as usize;
                            let rel_e = (end - tail.start) as usize;
                            delivered.push((
                                item.slots.clone(),
                                tail.raw[rel_s..rel_e].to_vec(),
                                format!("{}#{:?}", group.shard_key, item.local_idx),
                            ));
                            continue;
                        }

                        ranges.push((offset, nbytes));
                        active.push((item.slots.clone(), item.local_idx.clone(), nbytes));
                    }

                    if ranges.is_empty() {
                        return Ok((
                            group.shard_key,
                            ShardFetchMeta {
                                validator: shard_validator,
                                replaced: attempt > 0,
                            },
                            delivered,
                        ));
                    }

                    let fetched = match store
                        .get_ranges_for_key_validated(
                            &group.shard_key,
                            &ranges,
                            shard_validator.as_deref(),
                        )
                        .await
                    {
                        Ok(f) => f,
                        Err(ZarrError::SourceChanged { .. }) if attempt == 0 => {
                            index_cache.remove(&group.shard_key);
                            continue;
                        }
                        Err(err) => return Err(err),
                    };
                    if fetched.len() != active.len() {
                        return Err(ZarrError::Io {
                            key: group.shard_key,
                            message: format!(
                                "get_ranges_for_key returned {} results for {} requested ranges",
                                fetched.len(),
                                active.len()
                            ),
                        });
                    }

                    for ((slots, local_idx, expected_len), raw_opt) in
                        active.into_iter().zip(fetched)
                    {
                        // A payload promised by a valid shard index that disappears is an error
                        // even when `fill_value` is configured.
                        let Some(raw_inner) = raw_opt else {
                            return Err(ZarrError::MissingChunk {
                                chunk_key: group.shard_key,
                            });
                        };
                        if raw_inner.len() as u64 != expected_len {
                            return Err(ZarrError::Io {
                                key: format!("{}#{:?}", group.shard_key, local_idx),
                                message: format!(
                                    "inner chunk range length mismatch: got {} bytes, expected {expected_len}",
                                    raw_inner.len()
                                ),
                            });
                        }
                        delivered.push((
                            slots,
                            raw_inner,
                            format!("{}#{:?}", group.shard_key, local_idx),
                        ));
                    }
                    return Ok((
                        group.shard_key,
                        ShardFetchMeta {
                            validator: shard_validator,
                            replaced: attempt > 0,
                        },
                        delivered,
                    ));
                }
                Err(ZarrError::SourceChanged {
                    key: group.shard_key,
                })
            })
            .buffer_unordered((concurrency / 4).max(1))
            .collect()
            .await;

    let mut out: Vec<Option<(Vec<u8>, String)>> = vec![None; inner_indices.len()];
    let mut shard_meta: HashMap<String, ShardFetchMeta> = HashMap::with_capacity(shard_results.len());
    for res in shard_results {
        let (shard_key, smeta, items) = res?;
        shard_meta.insert(shard_key, smeta);
        for (slots, raw_inner, label) in items {
            if let Some((last, rest)) = slots.split_last() {
                for &s in rest {
                    out[s] = Some((raw_inner.clone(), label.clone()));
                }
                out[*last] = Some((raw_inner, label));
            }
        }
    }
    Ok((out, shard_meta))
}

pub(crate) fn decode_sharded_inner_chunk(
    meta: &ArrayMeta,
    cfg: &ShardingConfig,
    raw: &[u8],
    key: &str,
) -> Result<Vec<u8>, ZarrError> {
    decode_chunk_with_shape(meta, &cfg.inner_chunk_shape, &cfg.inner_codecs, raw, key)
}

fn parse_codec_list(val: Option<&Value>, field: &'static str) -> Result<Vec<CodecSpec>, ZarrError> {
    let arr = val
        .and_then(Value::as_array)
        .ok_or(ZarrError::MissingField { field })?;
    let mut out = Vec::with_capacity(arr.len());
    for c in arr {
        if let Some(name) = c.as_str() {
            out.push(CodecSpec {
                name: name.to_string(),
                configuration: Value::Null,
            });
        } else {
            let name = c
                .get("name")
                .and_then(Value::as_str)
                .ok_or(ZarrError::MissingField { field })?;
            out.push(CodecSpec {
                name: name.to_string(),
                configuration: c.get("configuration").cloned().unwrap_or(Value::Null),
            });
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec_primitives::crc32c;

    fn minimal_sharding_cfg(chunks_per_shard: Vec<u64>) -> ShardingConfig {
        ShardingConfig {
            inner_chunk_shape: vec![1; chunks_per_shard.len()],
            chunks_per_shard,
            inner_codecs: vec![CodecSpec {
                name: "bytes".into(),
                configuration: Value::Null,
            }],
            index_codecs: vec![CodecSpec {
                name: "bytes".into(),
                configuration: Value::Null,
            }],
            index_location: IndexLocation::End,
        }
    }

    #[tokio::test]
    async fn five_index_checksums_and_inner_index_bounds() {
        use serde_json::json;
        let mut codecs = vec![json!({"name":"bytes","configuration":{"endian":"little"}})];
        let mut index: Vec<_> = [0u64, 1].into_iter().flat_map(u64::to_le_bytes).collect();
        for _ in 0..5 {
            codecs.push(json!({"name":"crc32c"}));
            index.extend_from_slice(&crc32c(&index).to_le_bytes());
        }
        let meta = ArrayMeta::from_v3_value(&json!({
            "zarr_format":3, "node_type":"array", "data_type":"uint8", "shape":[1,1],
            "chunk_grid":{"name":"regular","configuration":{"chunk_shape":[1,1]}},
            "codecs":[{"name":"sharding_indexed","configuration":{
                "chunk_shape":[1,1], "codecs":["bytes"], "index_codecs":codecs
            }}]
        })).unwrap();
        let cfg = ShardingConfig::from_meta(&meta).unwrap().unwrap();
        assert_eq!(ShardIndex::parse(&cfg, &index, "s").unwrap().entries, [Some((0, 1))]);
        let mut store = crate::MemoryStore::new();
        store.insert("c/0/0", [vec![42], index.clone()].concat());
        let cache = ShardIndexCache::new();
        assert_eq!(read_sharded_inner_chunk(&store, "", &meta, &cfg, &cache, &[0, 0]).await.unwrap(), Some(vec![42]));
        for idx in [&[0, 0, 7][..], &[0], &[1, 0], &[0, 1]] {
            assert!(matches!(
                read_sharded_inner_chunk(&store, "", &meta, &cfg, &cache, idx).await,
                Err(ZarrError::InvalidSelection { .. })
            ));
        }
        index[16] ^= 1;
        for end in (20..36).step_by(4) {
            let crc = crc32c(&index[..end]);
            index[end..end + 4].copy_from_slice(&crc.to_le_bytes());
        }
        assert!(ShardIndex::parse(&cfg, &index, "s").is_err());
    }

    #[test]
    fn shard_index_rejects_overflowing_inner_chunk_count() {
        let cfg = minimal_sharding_cfg(vec![1u64 << 33, 1u64 << 33]);
        assert_eq!(cfg.checked_inner_chunk_count(), None);
        let err = cfg.index_encoded_bytes("c/0/0").unwrap_err();
        assert!(
            matches!(err, ZarrError::Codec { ref detail, .. } if detail.contains("overflow")),
            "expected overflow error, got {err:?}"
        );
    }

    #[test]
    fn shard_index_rejects_oversized_index_bytes() {
        let count = (MAX_DECODED_CHUNK_BYTES as u64 / 16) + 1;
        let expected_bytes = (count * 16) as usize;
        let cfg = minimal_sharding_cfg(vec![count]);
        let err = cfg.index_encoded_bytes("c/0").unwrap_err();
        assert!(
            matches!(
                err,
                ZarrError::ChunkTooLarge {
                    bytes,
                    cap: MAX_DECODED_CHUNK_BYTES,
                    ..
                } if bytes == expected_bytes
            ),
            "expected ChunkTooLarge for oversized shard index, got {err:?}"
        );
    }

    #[test]
    fn shard_index_parse_rejects_oversized_inner_chunk_nbytes() {
        let cfg = minimal_sharding_cfg(vec![1]);
        let mut raw = Vec::with_capacity(16);
        raw.extend_from_slice(&0u64.to_le_bytes());
        raw.extend_from_slice(&((MAX_DECODED_CHUNK_BYTES as u64) + 1).to_le_bytes());
        let err = ShardIndex::parse(&cfg, &raw, "c/0").unwrap_err();
        assert!(
            matches!(
                err,
                ZarrError::ChunkTooLarge {
                    cap: MAX_DECODED_CHUNK_BYTES,
                    ..
                }
            ),
            "expected ChunkTooLarge for oversized inner chunk nbytes, got {err:?}"
        );
    }

    fn build_two_chunk_shard(
        chunk0: &[u8],
        chunk1: &[u8],
        swapped_layout: bool,
    ) -> Vec<u8> {
        // Equal-length shard with two 8-byte inner chunks + 32-byte trailing index.
        // Normal layout: chunk0 at 0..8, chunk1 at 8..16.
        // Swapped layout: chunk1 at 0..8, chunk0 at 8..16.
        assert_eq!(chunk0.len(), 8);
        assert_eq!(chunk1.len(), 8);
        let mut buf = Vec::with_capacity(48);
        if !swapped_layout {
            buf.extend_from_slice(chunk0);
            buf.extend_from_slice(chunk1);
            // index entry 0 -> (0, 8), entry 1 -> (8, 8)
            buf.extend_from_slice(&0u64.to_le_bytes());
            buf.extend_from_slice(&8u64.to_le_bytes());
            buf.extend_from_slice(&8u64.to_le_bytes());
            buf.extend_from_slice(&8u64.to_le_bytes());
        } else {
            buf.extend_from_slice(chunk1);
            buf.extend_from_slice(chunk0);
            // index entry 0 -> (8, 8), entry 1 -> (0, 8)
            buf.extend_from_slice(&8u64.to_le_bytes());
            buf.extend_from_slice(&8u64.to_le_bytes());
            buf.extend_from_slice(&0u64.to_le_bytes());
            buf.extend_from_slice(&8u64.to_le_bytes());
        }
        buf
    }

    #[tokio::test]
    async fn shard_replacement_between_index_and_payload_detects_mismatch_and_returns_consistent_chunk()
    {
        use std::sync::Mutex;
        use std::sync::atomic::{AtomicUsize, Ordering};

        use crate::hierarchy::BoxFuture;

        struct GatedShardStore {
            state: Mutex<(String, Vec<u8>)>,
            next_revs: Mutex<Vec<(String, Vec<u8>)>>,
            tail_reads: AtomicUsize,
            range_mismatches: AtomicUsize,
            /// Automatically swap to the next revision on the first payload read after index read.
            swap_on_payload: bool,
        }

        impl GatedShardStore {
            fn maybe_swap(&self) {
                if !self.swap_on_payload {
                    return;
                }
                let mut q = self.next_revs.lock().unwrap();
                if !q.is_empty() {
                    let next = q.remove(0);
                    *self.state.lock().unwrap() = next;
                }
            }
        }

        impl ZarrStore for GatedShardStore {
            fn get<'a>(&'a self, _key: &'a str) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
                Box::pin(async { Ok(None) })
            }

            fn get_suffix_with_size_and_validator<'a>(
                &'a self,
                _key: &'a str,
                suffix_bytes: u64,
            ) -> BoxFuture<'a, Result<Option<crate::store::SuffixWithSizeAndValidator>, ZarrError>> {
                Box::pin(async move {
                    self.tail_reads.fetch_add(1, Ordering::SeqCst);
                    let (rev, bytes) = self.state.lock().unwrap().clone();
                    let total = bytes.len() as u64;
                    let start = total.saturating_sub(suffix_bytes) as usize;
                    Ok(Some((bytes[start..].to_vec(), total, Some(rev))))
                })
            }

            fn get_shard_index_tail<'a>(
                &'a self,
                key: &'a str,
                index_bytes: u64,
                _demanded_chunks: usize,
                _total_inner_chunks: usize,
                _uncompressed_shard_bytes: u64,
            ) -> BoxFuture<'a, Result<Option<crate::store::ShardIndexTail>, ZarrError>> {
                Box::pin(async move {
                    let Some((raw, total_size, validator)) = self
                        .get_suffix_with_size_and_validator(key, index_bytes)
                        .await?
                    else {
                        return Ok(None);
                    };
                    let start = total_size.saturating_sub(raw.len() as u64);
                    Ok(Some(crate::store::ShardIndexTail {
                        raw,
                        start,
                        total_size,
                        validator,
                    }))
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
                    // Simulate shard replacement gated between index fetch and payload fetch.
                    self.maybe_swap();
                    let (rev, bytes) = self.state.lock().unwrap().clone();
                    if let Some(ref exp) = expected
                        && *exp != rev
                    {
                        self.range_mismatches.fetch_add(1, Ordering::SeqCst);
                        return Err(ZarrError::SourceChanged { key });
                    }
                    Ok(Some(bytes[start as usize..end as usize].to_vec()))
                })
            }
        }

        let v1_c0: Vec<u8> = [1.0f32, 2.0].into_iter().flat_map(f32::to_le_bytes).collect();
        let v1_c1: Vec<u8> = [3.0f32, 4.0].into_iter().flat_map(f32::to_le_bytes).collect();
        let v2_c0: Vec<u8> = [10.0f32, 20.0].into_iter().flat_map(f32::to_le_bytes).collect();
        let v2_c1: Vec<u8> = [30.0f32, 40.0].into_iter().flat_map(f32::to_le_bytes).collect();

        let shard_v1 = build_two_chunk_shard(&v1_c0, &v1_c1, false);
        let shard_v2 = build_two_chunk_shard(&v2_c0, &v2_c1, true);
        assert_eq!(shard_v1.len(), shard_v2.len(), "shards must be equal length");

        let cfg = ShardingConfig {
            inner_chunk_shape: vec![1, 2],
            chunks_per_shard: vec![1, 2],
            inner_codecs: vec![CodecSpec {
                name: "bytes".into(),
                configuration: serde_json::json!({ "endian": "little" }),
            }],
            index_codecs: vec![CodecSpec {
                name: "bytes".into(),
                configuration: serde_json::json!({ "endian": "little" }),
            }],
            index_location: IndexLocation::End,
        };
        let meta_bytes = serde_json::to_vec(&serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [1, 4],
            "data_type": "float32",
            "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [1, 4] } },
            "chunk_key_encoding": { "name": "default", "configuration": { "separator": "/" } },
            "fill_value": "NaN",
            "codecs": [{
                "name": "sharding_indexed",
                "configuration": {
                    "chunk_shape": [1, 2],
                    "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
                    "index_codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
                    "index_location": "end"
                }
            }],
            "dimension_names": ["y", "x"]
        }))
        .unwrap();
        let meta = ArrayMeta::from_v3(&meta_bytes).unwrap();

        // 1. Single replacement between index and payload read (batch path):
        //    First payload attempt detects revision mismatch -> retries with v2 index -> returns v2_c0
        //    (NOT v2_c1 from reading offset 0..8 using v1's stale index!).
        let store = GatedShardStore {
            state: Mutex::new(("rev-1".into(), shard_v1.clone())),
            next_revs: Mutex::new(vec![("rev-2".into(), shard_v2.clone())]),
            tail_reads: AtomicUsize::new(0),
            range_mismatches: AtomicUsize::new(0),
            swap_on_payload: true,
        };
        let index_cache = ShardIndexCache::new();
        let batch = fetch_sharded_raw_batch(
            &store,
            "",
            &meta,
            &cfg,
            &index_cache,
            &[vec![0, 0]],
            4,
        )
        .await
        .expect("bounded retry after revision mismatch should succeed with consistent v2 chunk");
        assert_eq!(store.range_mismatches.load(Ordering::SeqCst), 1);
        assert_eq!(store.tail_reads.load(Ordering::SeqCst), 2);
        let (raw, _) = batch[0].as_ref().expect("inner chunk present");
        assert_eq!(
            raw, &v2_c0,
            "must return consistent v2 inner chunk 0, never v1 index applied to swapped v2 bytes"
        );

        // 2. Single-chunk path (`read_sharded_inner_chunk`) also detects and recovers cleanly.
        let store_single = GatedShardStore {
            state: Mutex::new(("rev-1".into(), shard_v1.clone())),
            next_revs: Mutex::new(vec![("rev-2".into(), shard_v2.clone())]),
            tail_reads: AtomicUsize::new(0),
            range_mismatches: AtomicUsize::new(0),
            swap_on_payload: true,
        };
        let index_cache_single = ShardIndexCache::new();
        let got = read_sharded_inner_chunk(
            &store_single,
            "",
            &meta,
            &cfg,
            &index_cache_single,
            &[0, 0],
        )
        .await
        .expect("single-chunk read should recover on bounded retry")
        .expect("chunk present");
        assert_eq!(store_single.range_mismatches.load(Ordering::SeqCst), 1);
        assert_eq!(got, v2_c0);

        // 3. Continuous mutation across both attempts surfaces `ZarrError::SourceChanged` instead
        //    of returning mixed bytes.
        let store_thrash = GatedShardStore {
            state: Mutex::new(("rev-1".into(), shard_v1)),
            next_revs: Mutex::new(vec![
                ("rev-2".into(), shard_v2.clone()),
                ("rev-3".into(), shard_v2),
            ]),
            tail_reads: AtomicUsize::new(0),
            range_mismatches: AtomicUsize::new(0),
            swap_on_payload: true,
        };
        let index_cache_thrash = ShardIndexCache::new();
        let err = fetch_sharded_raw_batch(
            &store_thrash,
            "",
            &meta,
            &cfg,
            &index_cache_thrash,
            &[vec![0, 0]],
            4,
        )
        .await
        .expect_err("persistent mismatch must surface SourceChanged");
        assert!(
            matches!(err, ZarrError::SourceChanged { .. }),
            "expected SourceChanged, got {err:?}"
        );
    }

    struct CountingShardStore {
        inner: crate::hierarchy::MemoryStore,
        full_gets: std::sync::atomic::AtomicUsize,
        footer_gets: std::sync::Mutex<Vec<(String, u64)>>,
        payload_range_gets: std::sync::Mutex<Vec<(String, u64, u64)>>,
    }

    impl CountingShardStore {
        fn new(inner: crate::hierarchy::MemoryStore) -> Self {
            Self {
                inner,
                full_gets: std::sync::atomic::AtomicUsize::new(0),
                footer_gets: std::sync::Mutex::new(Vec::new()),
                payload_range_gets: std::sync::Mutex::new(Vec::new()),
            }
        }

        fn full_get_count(&self) -> usize {
            self.full_gets.load(std::sync::atomic::Ordering::SeqCst)
        }

        fn footer_gets(&self) -> Vec<(String, u64)> {
            self.footer_gets.lock().unwrap().clone()
        }

        fn payload_range_gets(&self) -> Vec<(String, u64, u64)> {
            self.payload_range_gets.lock().unwrap().clone()
        }
    }

    impl ZarrStore for CountingShardStore {
        fn get<'a>(
            &'a self,
            key: &'a str,
        ) -> crate::hierarchy::BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
            self.full_gets
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.inner.get(key)
        }

        fn get_range<'a>(
            &'a self,
            key: &'a str,
            start: u64,
            end: u64,
        ) -> crate::hierarchy::BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
            self.payload_range_gets
                .lock()
                .unwrap()
                .push((key.to_string(), start, end));
            self.inner.get_range(key, start, end)
        }

        fn size<'a>(
            &'a self,
            key: &'a str,
        ) -> crate::hierarchy::BoxFuture<'a, Result<Option<u64>, ZarrError>> {
            self.inner.size(key)
        }

        fn get_suffix_with_size_and_validator<'a>(
            &'a self,
            key: &'a str,
            suffix_bytes: u64,
        ) -> crate::hierarchy::BoxFuture<
            'a,
            Result<Option<crate::store::SuffixWithSizeAndValidator>, ZarrError>,
        > {
            self.footer_gets
                .lock()
                .unwrap()
                .push((key.to_string(), suffix_bytes));
            self.inner
                .get_suffix_with_size_and_validator(key, suffix_bytes)
        }

        fn get_shard_index_tail<'a>(
            &'a self,
            key: &'a str,
            index_bytes: u64,
            demanded_chunks: usize,
            total_inner_chunks: usize,
            uncompressed_shard_bytes: u64,
        ) -> crate::hierarchy::BoxFuture<'a, Result<Option<crate::store::ShardIndexTail>, ZarrError>>
        {
            self.footer_gets
                .lock()
                .unwrap()
                .push((key.to_string(), index_bytes));
            self.inner.get_shard_index_tail(
                key,
                index_bytes,
                demanded_chunks,
                total_inner_chunks,
                uncompressed_shard_bytes,
            )
        }
    }

    fn build_four_chunk_sharded_fixture() -> (CountingShardStore, ArrayMeta, ShardingConfig, [[f32; 4]; 4]) {
        let expected: [[f32; 4]; 4] = [
            [1.0, 2.0, 3.0, 4.0],
            [10.0, 20.0, 30.0, 40.0],
            [100.0, 200.0, 300.0, 400.0],
            [1000.0, 2000.0, 3000.0, 4000.0],
        ];
        let meta_bytes = serde_json::to_vec(&serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [4, 4],
            "data_type": "float32",
            "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [4, 4] } },
            "chunk_key_encoding": { "name": "default", "configuration": { "separator": "/" } },
            "fill_value": "NaN",
            "codecs": [{
                "name": "sharding_indexed",
                "configuration": {
                    "chunk_shape": [2, 2],
                    "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
                    "index_codecs": [
                        { "name": "bytes", "configuration": { "endian": "little" } },
                        { "name": "crc32c" }
                    ],
                    "index_location": "end"
                }
            }],
            "dimension_names": ["y", "x"]
        }))
        .unwrap();
        let meta = ArrayMeta::from_v3(&meta_bytes).unwrap();
        let cfg = ShardingConfig::from_meta(&meta)
            .unwrap()
            .expect("sharding_indexed config");

        let mut shard = Vec::new();
        let mut index = Vec::with_capacity(4 * 16 + 4);
        for chunk_vals in &expected {
            let offset = shard.len() as u64;
            for &v in chunk_vals {
                shard.extend_from_slice(&v.to_le_bytes());
            }
            let nbytes = (chunk_vals.len() * std::mem::size_of::<f32>()) as u64;
            index.extend_from_slice(&offset.to_le_bytes());
            index.extend_from_slice(&nbytes.to_le_bytes());
        }
        let checksum = crc32c(&index);
        index.extend_from_slice(&checksum.to_le_bytes());
        shard.extend_from_slice(&index);

        let mut mem = crate::hierarchy::MemoryStore::new();
        mem.insert(format!("arr/{}", meta.chunk_key(&[0, 0])), shard);
        (CountingShardStore::new(mem), meta, cfg, expected)
    }

    fn decode_f32_le(bytes: &[u8]) -> Vec<f32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes(*chunk))
            .collect()
    }

    #[tokio::test]
    async fn single_shard_then_batched_lookup_issues_exactly_one_shard_footer_get() {
        let (store, meta, cfg, expected) = build_four_chunk_sharded_fixture();
        let index_cache = ShardIndexCache::new();
        let shard_key = "arr/c/0/0".to_string();
        let index_bytes = cfg.index_encoded_bytes(&shard_key).unwrap();

        // 1. Single-shard inner-chunk lookup populates the shared ShardIndexCache with one footer GET.
        let single = read_sharded_inner_chunk(&store, "arr", &meta, &cfg, &index_cache, &[0, 0])
            .await
            .expect("single inner-chunk lookup should succeed")
            .expect("inner chunk [0, 0] present");
        assert_eq!(decode_f32_le(&single), expected[0]);
        assert_eq!(store.full_get_count(), 0);
        assert_eq!(store.footer_gets(), vec![(shard_key.clone(), index_bytes)]);
        assert_eq!(
            store.payload_range_gets(),
            vec![(shard_key.clone(), 0, 16)]
        );

        // 2. Follow-up batched lookup in the same shard hits the cached index (still 1 footer GET total).
        let batch = fetch_sharded_raw_batch(
            &store,
            "arr",
            &meta,
            &cfg,
            &index_cache,
            &[vec![0, 1], vec![1, 0], vec![1, 1]],
            4,
        )
        .await
        .expect("batched lookup should succeed");
        assert_eq!(batch.len(), 3);
        for (slot, want) in batch.iter().zip(&expected[1..]) {
            let (raw, label) = slot.as_ref().expect("inner chunk present");
            let decoded = decode_sharded_inner_chunk(&meta, &cfg, raw, label).unwrap();
            assert_eq!(decode_f32_le(&decoded), *want);
        }

        assert_eq!(store.full_get_count(), 0);
        assert_eq!(
            store.footer_gets(),
            vec![(shard_key.clone(), index_bytes)],
            "single-shard + batched lookup must issue exactly one shard-footer GET"
        );
        assert_eq!(
            store.payload_range_gets(),
            vec![
                (shard_key.clone(), 0, 16),
                (shard_key.clone(), 16, 32),
                (shard_key.clone(), 32, 48),
                (shard_key, 48, 64),
            ]
        );
    }

    #[tokio::test]
    async fn batched_then_single_shard_lookup_issues_exactly_one_shard_footer_get() {
        let (store, meta, cfg, expected) = build_four_chunk_sharded_fixture();
        let index_cache = ShardIndexCache::new();
        let shard_key = "arr/c/0/0".to_string();
        let index_bytes = cfg.index_encoded_bytes(&shard_key).unwrap();

        // 1. Batched multi-chunk lookup populates the shared ShardIndexCache with one footer GET.
        let batch = fetch_sharded_raw_batch(
            &store,
            "arr",
            &meta,
            &cfg,
            &index_cache,
            &[vec![0, 0], vec![0, 1], vec![1, 0]],
            4,
        )
        .await
        .expect("batched lookup should succeed");
        assert_eq!(batch.len(), 3);
        for (slot, want) in batch.iter().zip(&expected[..3]) {
            let (raw, label) = slot.as_ref().expect("inner chunk present");
            let decoded = decode_sharded_inner_chunk(&meta, &cfg, raw, label).unwrap();
            assert_eq!(decode_f32_le(&decoded), *want);
        }
        assert_eq!(store.full_get_count(), 0);
        assert_eq!(store.footer_gets(), vec![(shard_key.clone(), index_bytes)]);
        assert_eq!(
            store.payload_range_gets(),
            vec![
                (shard_key.clone(), 0, 16),
                (shard_key.clone(), 16, 32),
                (shard_key.clone(), 32, 48),
            ]
        );

        // 2. Follow-up single-shard inner-chunk lookup hits the cached index (still 1 footer GET total).
        let single = read_sharded_inner_chunk(&store, "arr", &meta, &cfg, &index_cache, &[1, 1])
            .await
            .expect("single inner-chunk lookup should succeed")
            .expect("inner chunk [1, 1] present");
        assert_eq!(decode_f32_le(&single), expected[3]);

        assert_eq!(store.full_get_count(), 0);
        assert_eq!(
            store.footer_gets(),
            vec![(shard_key.clone(), index_bytes)],
            "batched + single-shard lookup must issue exactly one shard-footer GET"
        );
        assert_eq!(
            store.payload_range_gets(),
            vec![
                (shard_key.clone(), 0, 16),
                (shard_key.clone(), 16, 32),
                (shard_key.clone(), 32, 48),
                (shard_key, 48, 64),
            ]
        );
    }

    #[tokio::test]
    async fn shard_index_rejects_entries_overlapping_index_for_start_and_end_locations() {
        let build_meta = |index_location: &str| {
            let meta_bytes = serde_json::to_vec(&serde_json::json!({
                "zarr_format": 3,
                "node_type": "array",
                "shape": [1, 4],
                "data_type": "float32",
                "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [1, 4] } },
                "chunk_key_encoding": { "name": "default", "configuration": { "separator": "/" } },
                "fill_value": "NaN",
                "codecs": [{
                    "name": "sharding_indexed",
                    "configuration": {
                        "chunk_shape": [1, 2],
                        "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
                        "index_codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
                        "index_location": index_location
                    }
                }]
            }))
            .unwrap();
            let meta = ArrayMeta::from_v3(&meta_bytes).unwrap();
            let cfg = ShardingConfig::from_meta(&meta).unwrap().unwrap();
            (meta, cfg)
        };

        // 1. IndexLocation::End: 16 bytes payload + 32 bytes index = 48 bytes total.
        // Entry 0 is valid [0..8), entry 1 is [12..20) which overlaps end index [16..48).
        let (meta_end, cfg_end) = build_meta("end");
        let mut shard_end = vec![0u8; 16];
        shard_end.extend_from_slice(&0u64.to_le_bytes());
        shard_end.extend_from_slice(&8u64.to_le_bytes());
        shard_end.extend_from_slice(&12u64.to_le_bytes());
        shard_end.extend_from_slice(&8u64.to_le_bytes());

        let mut store_end = crate::MemoryStore::new();
        store_end.insert("arr/c/0/0", shard_end);
        let err_end = read_sharded_inner_chunk(
            &store_end,
            "arr",
            &meta_end,
            &cfg_end,
            &ShardIndexCache::new(),
            &[0, 1],
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err_end, ZarrError::Codec { ref detail, .. } if detail.contains("overlaps end shard index")),
            "expected end-index overlap error, got {err_end:?}"
        );

        // 2. IndexLocation::Start: 32 bytes index [0..32) + 16 bytes payload [32..48).
        // Entry 0 is [28..36) which overlaps start index [0..32), entry 1 is valid [40..48).
        let (meta_start, cfg_start) = build_meta("start");
        let mut shard_start = Vec::new();
        shard_start.extend_from_slice(&28u64.to_le_bytes());
        shard_start.extend_from_slice(&8u64.to_le_bytes());
        shard_start.extend_from_slice(&40u64.to_le_bytes());
        shard_start.extend_from_slice(&8u64.to_le_bytes());
        shard_start.extend_from_slice(&[0u8; 16]);

        let mut store_start = crate::MemoryStore::new();
        store_start.insert("arr/c/0/0", shard_start);
        let err_start = read_sharded_inner_chunk(
            &store_start,
            "arr",
            &meta_start,
            &cfg_start,
            &ShardIndexCache::new(),
            &[0, 0],
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err_start, ZarrError::Codec { ref detail, .. } if detail.contains("overlaps start shard index")),
            "expected start-index overlap error, got {err_start:?}"
        );
    }

    #[test]
    fn shard_index_cache_fifo_bounds_and_remove_cleans_queue() {
        let cache = ShardIndexCache::with_capacity(2);
        {
            let mut g = cache.indices.write().unwrap();
            g.insert("a".into(), None);
            g.insert("b".into(), None);
            assert_eq!(g.map.len(), 2);
            // Removing "a" and reinserting it puts "a" at the back so "b" is now oldest.
            g.remove("a");
            g.insert("a".into(), None);
            g.insert("c".into(), None);
            assert_eq!(g.map.len(), 2);
            assert!(g.get("b").is_none(), "oldest key 'b' must be evicted");
            assert!(g.get("a").is_some(), "reinserted key 'a' must survive");
            assert!(g.get("c").is_some());
        }
    }
}
