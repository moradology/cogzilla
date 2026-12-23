//! Zarr v3 `sharding_indexed` codec support (#366).
//!
//! Parses the `sharding_indexed` configuration, fetches only the shard index byte range (caching
//! parsed indices across neighbouring chunks), verifies optional `crc32c`, and fetches only the
//! exact inner-chunk byte ranges through [`ZarrStore::get_range`]. Nested and wrapped shards
//! use the same index parser and bounds checks on a complete in-memory buffer.

use std::collections::{BTreeSet, VecDeque};
use std::sync::{Arc, RwLock};

use futures_util::stream::{self, StreamExt};
use rustc_hash::{FxHashMap, FxHashSet};
use serde_json::Value;

use crate::codec_primitives::MAX_DECODED_CHUNK_BYTES;
use crate::codecs::decode_chunk_with_shape;
use crate::error::{chunk_too_large, codec_err};
use crate::store::ZarrStore;
use crate::{ArrayMeta, CodecSpec, Endianness, ZarrError};

fn shard_err(shard_key: &str, detail: impl Into<String>) -> ZarrError {
    codec_err("sharding_indexed", shard_key, detail)
}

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
    /// Return the ranged-read layout only when the shard is the entire outer pipeline.
    /// Wrapped shards must run through the full chunk decoder in codec order.
    pub fn from_meta(meta: &ArrayMeta) -> Result<Option<Self>, ZarrError> {
        let cfg = Self::parse(meta)?;
        if meta.is_string() {
            crate::codecs::validate_string_shards(meta)?;
        } else if let Some(inner) = &cfg {
            crate::codecs::StagePlan::resolve(
                meta,
                &inner.inner_chunk_shape,
                &inner.inner_codecs,
                "",
            )?;
        } else if meta.codecs.iter().any(|c| c.name == "sharding_indexed") {
            crate::codecs::StagePlan::resolve(meta, &meta.chunk_shape, &meta.codecs, "")?;
        }
        Ok(cfg)
    }

    pub(crate) fn parse(meta: &ArrayMeta) -> Result<Option<Self>, ZarrError> {
        match meta.codecs.as_slice() {
            [spec] if spec.name == "sharding_indexed" => {
                Self::parse_stage(spec, &meta.chunk_shape, 0).map(Some)
            }
            _ => Ok(None),
        }
    }

    pub(crate) fn parse_stage(
        spec: &CodecSpec,
        shape: &[u64],
        depth: usize,
    ) -> Result<Self, ZarrError> {
        const MAX_SHARD_DEPTH: usize = 16;
        if depth >= MAX_SHARD_DEPTH {
            return Err(ZarrError::BadField {
                field: "sharding_indexed.codecs",
                detail: format!("sharding depth exceeds {MAX_SHARD_DEPTH}"),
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

        if inner_chunk_shape.len() != shape.len() {
            return Err(ZarrError::BadField {
                field: "sharding_indexed.configuration.chunk_shape",
                detail: format!(
                    "inner chunk rank {} != shard rank {}",
                    inner_chunk_shape.len(),
                    shape.len()
                ),
            });
        }

        let mut chunks_per_shard = Vec::with_capacity(inner_chunk_shape.len());
        for (&shard_d, &inner_d) in shape.iter().zip(&inner_chunk_shape) {
            if shard_d == 0 || inner_d == 0 || !shard_d.is_multiple_of(inner_d) {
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
        let index_codecs =
            parse_codec_list(cfg.get("index_codecs"), "sharding_indexed.index_codecs")?;
        let Some((bytes, _)) = index_codecs.split_first().filter(|(first, rest)| {
            first.name == "bytes" && rest.iter().all(|c| c.name == "crc32c")
        }) else {
            return Err(ZarrError::BadField {
                field: "sharding_indexed.index_codecs",
                detail: "expected bytes followed by optional crc32c checksums".into(),
            });
        };
        // Index offsets and lengths are always uint64.
        crate::parse_bytes_codec_endian(
            &bytes.configuration,
            true,
            "sharding_indexed.index_codecs[].configuration.endian",
        )?;

        crate::meta::validate_v3_codec_order(&index_codecs, "")?;
        let index_location = match cfg.get("index_location") {
            None => IndexLocation::End,
            Some(v) if v == "end" => IndexLocation::End,
            Some(v) if v == "start" => IndexLocation::Start,
            Some(other) => {
                return Err(ZarrError::BadField {
                    field: "sharding_indexed.configuration.index_location",
                    detail: format!("unexpected index_location {other:?}"),
                });
            }
        };

        let cfg = Self {
            inner_chunk_shape,
            chunks_per_shard,
            inner_codecs,
            index_codecs,
            index_location,
        };
        cfg.index_encoded_bytes("")?;
        Ok(cfg)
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
            .ok_or_else(|| shard_err(shard_key, "shard inner chunk count overflow"))?;
        let base = count_u64
            .checked_mul(16)
            .ok_or_else(|| shard_err(shard_key, "shard index size overflow"))?;
        let mut extra = 0u64;
        for c in &self.index_codecs {
            match c.name.as_str() {
                "bytes" => {}
                "crc32c" => {
                    extra = extra
                        .checked_add(4)
                        .ok_or_else(|| shard_err(shard_key, "shard index size overflow"))?;
                }
                other => {
                    return Err(shard_err(
                        shard_key,
                        format!("unsupported shard index codec {other:?}"),
                    ));
                }
            }
        }
        let total = base
            .checked_add(extra)
            .ok_or_else(|| shard_err(shard_key, "shard index size overflow"))?;
        if total > MAX_DECODED_CHUNK_BYTES as u64 {
            return Err(chunk_too_large(
                shard_key,
                usize::try_from(total).unwrap_or(usize::MAX),
                MAX_DECODED_CHUNK_BYTES,
            ));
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
    pub fn parse(cfg: &ShardingConfig, raw: &[u8], shard_key: &str) -> Result<Self, ZarrError> {
        let expected_len_u64 = cfg.index_encoded_bytes(shard_key)?;
        let expected_len = usize::try_from(expected_len_u64)
            .map_err(|_| chunk_too_large(shard_key, usize::MAX, MAX_DECODED_CHUNK_BYTES))?;
        if raw.len() != expected_len {
            return Err(shard_err(
                shard_key,
                format!(
                    "shard index length {} != expected {expected_len}",
                    raw.len()
                ),
            ));
        }

        let mut payload = raw;
        for codec in cfg.index_codecs.iter().rev() {
            if codec.name == "crc32c" {
                payload = (crate::codecs::Checksum::Crc32c { prefix: false })
                    .verify(payload, shard_key)?;
            }
        }

        let endian = cfg.index_endian();
        let count = cfg
            .checked_inner_chunk_count()
            .ok_or_else(|| shard_err(shard_key, "shard inner chunk count overflow"))?;
        if count.checked_mul(16) != Some(payload.len()) {
            return Err(shard_err(
                shard_key,
                format!(
                    "decoded shard index has {} bytes for {count} entries",
                    payload.len()
                ),
            ));
        }
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(count)
            .map_err(|_| ZarrError::CapExceeded {
                kind: "shard index entries",
                computed: count.saturating_mul(std::mem::size_of::<Option<(u64, u64)>>()),
                cap: MAX_DECODED_CHUNK_BYTES,
            })?;
        for &[off_bytes, len_bytes] in payload.as_chunks::<8>().0.as_chunks::<2>().0 {
            let (off, len) = match endian {
                Endianness::Little => {
                    (u64::from_le_bytes(off_bytes), u64::from_le_bytes(len_bytes))
                }
                Endianness::Big => (u64::from_be_bytes(off_bytes), u64::from_be_bytes(len_bytes)),
            };
            if off == EMPTY_SENTINEL && len == EMPTY_SENTINEL {
                entries.push(None);
            } else {
                if len > MAX_DECODED_CHUNK_BYTES as u64 {
                    return Err(chunk_too_large(
                        shard_key,
                        usize::try_from(len).unwrap_or(usize::MAX),
                        MAX_DECODED_CHUNK_BYTES,
                    ));
                }
                entries.push(Some((off, len)));
            }
        }
        Ok(Self {
            entries,
            validator: None,
        })
    }

    fn validate_ranges(
        &self,
        cfg: &ShardingConfig,
        total_size_opt: Option<u64>,
        shard_key: &str,
    ) -> Result<(), ZarrError> {
        let index_bytes = cfg.index_encoded_bytes(shard_key)?;
        // Bounds-check every inner chunk range against the shard object size and index region
        // before use (#386).
        for (i, entry) in self.entries.iter().enumerate() {
            let Some(&(off, len)) = entry.as_ref() else {
                continue;
            };
            let end = off.checked_add(len).ok_or_else(|| {
                shard_err(
                    shard_key,
                    format!("shard index entry {i} byte range overflows u64"),
                )
            })?;
            if let Some(total_size) = total_size_opt {
                if end > total_size {
                    return Err(shard_err(
                        shard_key,
                        format!(
                            "shard index entry {i} range {off}..{end} exceeds shard size {total_size}"
                        ),
                    ));
                }
                if len > 0 && cfg.index_location == IndexLocation::End {
                    let index_start = total_size.checked_sub(index_bytes).ok_or_else(|| {
                        shard_err(
                            shard_key,
                            format!(
                                "shard size {total_size} smaller than index size {index_bytes}"
                            ),
                        )
                    })?;
                    if end > index_start {
                        return Err(shard_err(
                            shard_key,
                            format!(
                                "shard index entry {i} range {off}..{end} overlaps end shard index {index_start}..{total_size}"
                            ),
                        ));
                    }
                }
            }
            if len > 0 && cfg.index_location == IndexLocation::Start && off < index_bytes {
                return Err(shard_err(
                    shard_key,
                    format!(
                        "shard index entry {i} range {off}..{end} overlaps start shard index 0..{index_bytes}"
                    ),
                ));
            }
        }
        Ok(())
    }

    pub(crate) fn from_buffer(
        cfg: &ShardingConfig,
        shard: &[u8],
        key: &str,
    ) -> Result<Self, ZarrError> {
        crate::codecs::check_chunk_bytes(shard.len(), key)?;
        let size = cfg.index_encoded_bytes(key)? as usize;
        let tail = shard.len().checked_sub(size).ok_or_else(|| {
            shard_err(
                key,
                format!("shard size {} smaller than index size {size}", shard.len()),
            )
        })?;
        let raw = match cfg.index_location {
            IndexLocation::Start => &shard[..size],
            IndexLocation::End => &shard[tail..],
        };
        let index = Self::parse(cfg, raw, key)?;
        index.validate_ranges(cfg, Some(shard.len() as u64), key)?;
        Ok(index)
    }
}

const DEFAULT_MAX_SHARD_INDICES: usize = 256;

#[derive(Debug)]
pub(crate) struct BoundedFifoCache<V> {
    map: FxHashMap<String, V>,
    order: VecDeque<String>,
    cap: usize,
}

impl<V> BoundedFifoCache<V> {
    pub(crate) fn new(cap: usize) -> Self {
        Self {
            map: FxHashMap::default(),
            order: VecDeque::new(),
            cap: cap.max(1),
        }
    }

    pub(crate) fn get(&self, key: &str) -> Option<&V> {
        self.map.get(key)
    }

    pub(crate) fn insert(&mut self, key: String, value: V) {
        if let Some(slot) = self.map.get_mut(&key) {
            *slot = value;
            return;
        }
        while self.map.len() >= self.cap
            && let Some(oldest) = self.order.pop_front()
        {
            self.map.remove(&oldest);
        }
        self.order.push_back(key.clone());
        self.map.insert(key, value);
    }

    pub(crate) fn remove(&mut self, key: &str) {
        if self.map.remove(key).is_some()
            && let Some(pos) = self.order.iter().position(|k| k == key)
        {
            self.order.remove(pos);
        }
    }
}

/// Bounded FIFO thread-safe cache of parsed shard indices keyed by shard store key.
#[derive(Debug)]
pub struct ShardIndexCache {
    indices: RwLock<BoundedFifoCache<Option<Arc<ShardIndex>>>>,
}

impl Default for ShardIndexCache {
    fn default() -> Self {
        Self::new()
    }
}

impl ShardIndexCache {
    /// Cache up to 256 shard indices per window.
    pub fn new() -> Self {
        Self::with_capacity(DEFAULT_MAX_SHARD_INDICES)
    }

    /// Cache up to `cap` entries (minimum one), including missing shards.
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            indices: RwLock::new(BoundedFifoCache::new(cap)),
        }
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
        parsed.validate_ranges(cfg, total_size_opt, shard_key)?;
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
        Ok(self
            .get_or_fetch_with_payload(store, shard_key, cfg)
            .await?
            .0)
    }

    async fn get_or_fetch_with_payload(
        &self,
        store: &dyn ZarrStore,
        shard_key: &str,
        cfg: &ShardingConfig,
    ) -> Result<(Option<Arc<ShardIndex>>, Option<Vec<u8>>), ZarrError> {
        if let Ok(guard) = self.indices.read()
            && let Some(cached) = guard.get(shard_key)
        {
            return Ok((cached.clone(), None));
        }

        let index_bytes = cfg.index_encoded_bytes(shard_key)?;
        let response = match cfg.index_location {
            IndexLocation::Start => store.get_shard_index_prefix(shard_key, index_bytes).await?,
            IndexLocation::End => store
                .get_suffix_with_size_and_validator(shard_key, index_bytes)
                .await?
                .map(|(raw, total, val)| (raw, Some(total), val)),
        };
        let Some((raw, total_size, validator)) = response else {
            if let Ok(mut guard) = self.indices.write() {
                guard.insert(shard_key.to_string(), None);
            }
            return Ok((None, None));
        };
        if let Some(size) = total_size
            && size < index_bytes
        {
            return Err(shard_err(
                shard_key,
                format!("shard size {size} smaller than index size {index_bytes}"),
            ));
        }
        if cfg.index_location == IndexLocation::Start
            && raw.len() as u64 > index_bytes
            && total_size == Some(raw.len() as u64)
        {
            // Range was ignored. Serve payloads from this response and avoid caching an
            // index that would require unsupported range requests on subsequent reads.
            let mut parsed = ShardIndex::from_buffer(cfg, &raw, shard_key)?;
            parsed.validator = validator;
            return Ok((Some(Arc::new(parsed)), Some(raw)));
        }
        let parsed = self.parse_validate_and_cache(shard_key, cfg, &raw, total_size, validator)?;
        Ok((Some(parsed), None))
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
    let (mut batch, _) = fetch_sharded_raw_batch_with_meta(
        store,
        array_prefix,
        meta,
        cfg,
        index_cache,
        &[inner_idx.to_vec()],
        1,
    )
    .await?;
    batch
        .pop()
        .flatten()
        .map(|(raw, key)| decode_sharded_inner_chunk(meta, cfg, &raw, &key))
        .transpose()
}

/// Per-shard revision metadata observed during [`fetch_sharded_raw_batch_with_meta`].
#[derive(Debug, Clone)]
pub(crate) struct ShardFetchMeta {
    /// Whether the shard object exists. An absent shard and one without a validator both have
    /// `validator: None`.
    pub(crate) present: bool,
    pub(crate) validator: Option<String>,
    /// Validator of the superseded index when the shard was replaced during this fetch.
    pub(crate) replaced: Option<Option<String>>,
}

/// The version of a shard that earlier batches of one read were served from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ShardRevision {
    pub(crate) present: bool,
    pub(crate) validator: Option<String>,
    /// The shard changed without changing its validator, so an equal validator proves nothing.
    pub(crate) same_validator_replaced: bool,
}

impl From<&ShardFetchMeta> for ShardRevision {
    fn from(meta: &ShardFetchMeta) -> Self {
        Self {
            present: meta.present,
            validator: meta.validator.clone(),
            same_validator_replaced: meta.replaced.as_ref() == Some(&meta.validator),
        }
    }
}

impl ShardRevision {
    fn agrees_with(&self, other: &Self) -> bool {
        self.present == other.present
            && self.validator == other.validator
            && !self.same_validator_replaced
            && !other.same_validator_replaced
    }

    /// Whether separate reads of this version can be matched. A present shard without a validator
    /// may change unnoticed.
    fn is_verifiable(&self) -> bool {
        !self.same_validator_replaced && (self.validator.is_some() || !self.present)
    }
}

/// Every shard version that contributed to one cached temporal tile.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TileShards {
    /// Identifies the [`ShardSnapshot`] behind the tile. An unverifiable shard is read by one pass
    /// per snapshot, so tiles sharing this stay usable together even without validators.
    pub(crate) read: Arc<()>,
    pub(crate) revisions: Vec<(String, ShardRevision)>,
}

impl TileShards {
    pub(crate) fn byte_len(&self) -> usize {
        self.revisions
            .iter()
            .map(|entry| {
                let (key, revision) = entry;
                size_of_val(entry) + key.len() + revision.validator.as_ref().map_or(0, String::len)
            })
            .sum()
    }
}

/// Shard indices and versions seen while reducing one temporal window.
#[derive(Default)]
pub(crate) struct ShardSnapshot {
    pub(crate) indices: ShardIndexCache,
    pub(crate) revisions: FxHashMap<String, ShardRevision>,
    pub(crate) read: Arc<()>,
}

impl ShardSnapshot {
    /// Choose which `held` tiles the next pass must reduce again, along with new tiles that read
    /// `pending` shards. Starts a new snapshot if that pass would reread an unverifiable shard.
    ///
    /// Two versions in the cache do not show which is current, so a conflict rejects every tile
    /// that uses the shard, except tiles this snapshot already read. Tiles linked by an
    /// unverifiable shard are only consistent when one pass reads them all.
    pub(crate) fn plan_reread(
        &mut self,
        held: &[(usize, Arc<TileShards>)],
        pending: &[String],
    ) -> BTreeSet<usize> {
        let mut seen: FxHashMap<&str, (&Arc<()>, &ShardRevision)> = self
            .revisions
            .iter()
            .map(|(key, revision)| (key.as_str(), (&self.read, revision)))
            .collect();
        let mut unverifiable: FxHashSet<&str> = FxHashSet::default();
        let mut conflicts: FxHashSet<&str> = FxHashSet::default();
        for (_, tile) in held {
            for (key, revision) in &tile.revisions {
                let (read, prior) = *seen.entry(key).or_insert((&tile.read, revision));
                if !prior.is_verifiable() || !revision.is_verifiable() {
                    unverifiable.insert(key);
                }
                if !Arc::ptr_eq(read, &tile.read)
                    && !(prior.agrees_with(revision) && prior.is_verifiable())
                {
                    conflicts.insert(key);
                }
            }
        }

        let mut reread = BTreeSet::new();
        let mut touched: FxHashSet<&str> = pending.iter().map(String::as_str).collect();
        loop {
            let before = reread.len();
            for (slot, tile) in held {
                let current = Arc::ptr_eq(&tile.read, &self.read);
                let mut keys = tile.revisions.iter().map(|(key, _)| key.as_str());
                if !reread.contains(slot)
                    && keys.any(|key| {
                        (!current && conflicts.contains(key))
                            || (touched.contains(key) && unverifiable.contains(key))
                    })
                {
                    reread.insert(*slot);
                    touched.extend(tile.revisions.iter().map(|(key, _)| key.as_str()));
                }
            }
            if reread.len() == before {
                break;
            }
        }
        let rereads_unverifiable = touched.iter().any(|&key| {
            let revision = self.revisions.get(key);
            revision.is_some_and(|revision| !revision.is_verifiable())
        });
        if rereads_unverifiable {
            *self = Self::default();
        }
        reread
    }
}

/// Verify that separate raw batches never publish different versions of one shard.
///
/// The result does not depend on the order in which batches complete. Concurrent fetches that all
/// gave up one stale index for the same new version agree. `revisions` is unchanged on error, so
/// a caller that keeps reading cannot adopt the conflicting version.
pub(crate) fn check_batch_revisions(
    revisions: &mut FxHashMap<String, ShardRevision>,
    observed: &FxHashMap<String, ShardFetchMeta>,
) -> Result<(), ZarrError> {
    let mut unseen = Vec::new();
    for (key, meta) in observed {
        let next = ShardRevision::from(meta);
        match revisions.get(key) {
            Some(prior) if !prior.agrees_with(&next) => {
                return Err(ZarrError::SourceChanged { key: key.clone() });
            }
            Some(_) => {}
            None => unseen.push((key.clone(), next)),
        }
    }
    revisions.extend(unseen);
    Ok(())
}

/// Raw inner-chunk payload returned by [`fetch_sharded_raw_batch_with_meta_and_prefix`].
pub(crate) struct ShardedRawChunk {
    pub(crate) raw: Vec<u8>,
    pub(crate) key: String,
    /// When `Some(full_len)`, `raw` is a bounded prefix of an inner chunk whose full on-disk
    /// compressed length is `full_len`. When `None`, `raw` is the full inner chunk.
    pub(crate) full_compressed_len: Option<u64>,
}

/// Group an admitted list of N-D inner-chunk coordinates by physical shard, resolve each unique
/// shard index once in parallel (up to `max_concurrency`), and fetch all needed inner-chunk byte
/// ranges per shard via a single [`ZarrStore::get_ranges_for_key_validated`] call.
///
/// Output slots correspond 1-to-1 with `inner_indices`. Unwritten shards or sentinel holes yield
/// `Ok(None)` when `meta.fill_value.is_some()` and `Err(ZarrError::MissingChunk)` otherwise.
/// A payload promised by a valid shard index that returns `None` from the store is always an
/// error, even when `fill_value` is configured.
///
/// Also returns per-shard revision metadata (`validator` and whether a `SourceChanged` retry
/// occurred) so callers can keep warm decoded-chunk hits consistent with cold sibling fetches
/// from the same shard.
pub(crate) async fn fetch_sharded_raw_batch_with_meta(
    store: &dyn ZarrStore,
    array_prefix: &str,
    meta: &ArrayMeta,
    cfg: &ShardingConfig,
    index_cache: &ShardIndexCache,
    inner_indices: &[Vec<u64>],
    max_concurrency: usize,
) -> Result<
    (
        Vec<Option<(Vec<u8>, String)>>,
        FxHashMap<String, ShardFetchMeta>,
    ),
    ZarrError,
> {
    let (chunks, meta_map) = fetch_sharded_raw_batch_with_meta_and_prefix(
        store,
        array_prefix,
        meta,
        cfg,
        index_cache,
        inner_indices,
        max_concurrency,
        None,
    )
    .await?;
    let out = chunks
        .into_iter()
        .map(|opt| opt.map(|c| (c.raw, c.key)))
        .collect();
    Ok((out, meta_map))
}

/// Like [`fetch_sharded_raw_batch_with_meta`], optionally narrowing each remote inner-chunk range
/// fetch to `max_prefix_bytes` when that saves at least half the inner chunk's compressed bytes.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn fetch_sharded_raw_batch_with_meta_and_prefix(
    store: &dyn ZarrStore,
    array_prefix: &str,
    meta: &ArrayMeta,
    cfg: &ShardingConfig,
    index_cache: &ShardIndexCache,
    inner_indices: &[Vec<u64>],
    max_concurrency: usize,
    max_prefix_bytes: Option<u64>,
) -> Result<
    (
        Vec<Option<ShardedRawChunk>>,
        FxHashMap<String, ShardFetchMeta>,
    ),
    ZarrError,
> {
    if inner_indices.is_empty() {
        return Ok((Vec::new(), FxHashMap::default()));
    }

    let prefix = array_prefix.trim_matches('/');
    let mut shard_pos: FxHashMap<String, usize> = FxHashMap::default();
    // Per shard: list of (flat_idx, local_idx, caller_slots)
    struct ShardItem {
        flat: usize,
        local_idx: Vec<u64>,
        slots: Vec<usize>,
    }
    struct ShardGroup {
        shard_key: String,
        items: Vec<ShardItem>,
        flat_to_item: FxHashMap<usize, usize>,
    }
    let mut groups: Vec<ShardGroup> = Vec::new();

    for (slot, inner_idx) in inner_indices.iter().enumerate() {
        let ndim = inner_idx.len();
        if ndim != meta.rank()
            || ndim != cfg.inner_chunk_shape.len()
            || ndim != cfg.chunks_per_shard.len()
        {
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
            let cps_usize = usize::try_from(cps)
                .map_err(|_| shard_err(&shard_key, "shard inner chunk index overflow"))?;
            let loc_usize = usize::try_from(loc)
                .map_err(|_| shard_err(&shard_key, "shard inner chunk index overflow"))?;
            flat = flat
                .checked_mul(cps_usize)
                .and_then(|v| v.checked_add(loc_usize))
                .ok_or_else(|| shard_err(&shard_key, "shard inner chunk flat index overflow"))?;
        }

        let g_idx = match shard_pos.get(&shard_key).copied() {
            Some(i) => i,
            None => {
                let i = groups.len();
                shard_pos.insert(shard_key.clone(), i);
                groups.push(ShardGroup {
                    shard_key,
                    items: Vec::new(),
                    flat_to_item: FxHashMap::default(),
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
    type DeliveredInnerChunk = (Vec<usize>, Vec<u8>, String, Option<u64>);
    type ShardBatchOutcome = (String, ShardFetchMeta, Vec<DeliveredInnerChunk>);
    let shard_results: Vec<Result<ShardBatchOutcome, ZarrError>> =
        stream::iter(groups)
            .map(|group| async move {
                let mut replaced = None;
                loop {
                    let mut payload_buf = None;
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
                                        return Err(shard_err(
                                            &group.shard_key,
                                            format!(
                                                "shard tail ({} bytes, total {}) smaller than index size {index_bytes}",
                                                tail.raw.len(),
                                                tail.total_size
                                            ),
                                        ));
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
                                        payload_buf = Some((tail.start, tail.raw));
                                    }
                                    Some(parsed)
                                }
                            }
                        }
                    } else {
                        let (index, payload) = index_cache
                            .get_or_fetch_with_payload(store, &group.shard_key, cfg)
                            .await?;
                        payload_buf = payload.map(|raw| (0, raw));
                        index
                    };

                    let Some(shard_index) = shard_index_opt else {
                        return if has_fill {
                            Ok((
                                group.shard_key,
                                ShardFetchMeta {
                                    present: false,
                                    validator: None,
                                    replaced,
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

                    type ActiveRange = (Vec<usize>, Vec<u64>, u64, Option<u64>);
                    let mut delivered = Vec::with_capacity(group.items.len());
                    let mut ranges: Vec<(u64, u64)> = Vec::new();
                    let mut active: Vec<ActiveRange> = Vec::new();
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
                            return Err(chunk_too_large(
                                &format!("{}#{:?}", group.shard_key, item.local_idx),
                                usize::try_from(nbytes).unwrap_or(usize::MAX),
                                MAX_DECODED_CHUNK_BYTES,
                            ));
                        }
                        let end = offset.checked_add(nbytes).ok_or_else(|| {
                            shard_err(&group.shard_key, "inner chunk byte range overflow")
                        })?;

                        // The index read may already cover the payload (tail or whole shard).
                        if let Some((start, ref raw)) = payload_buf
                            && offset >= start
                            && end <= start.saturating_add(raw.len() as u64)
                        {
                            let rel_s = (offset - start) as usize;
                            let rel_e = (end - start) as usize;
                            delivered.push((
                                item.slots.clone(),
                                raw[rel_s..rel_e].to_vec(),
                                format!("{}#{:?}", group.shard_key, item.local_idx),
                                None,
                            ));
                            continue;
                        }

                        // Sub-chunk prefix fetch: when a 2-D PlaneSlicePlan only needs a leading
                        // prefix and narrowing saves at least half of a >=256 KiB inner chunk,
                        // fetch only [offset..offset+cap) instead of the entire multi-band chunk.
                        const MIN_PREFIX_SAVINGS_CHUNK_BYTES: u64 = 256 * 1024;
                        let (fetch_len, full_len) = match max_prefix_bytes {
                            Some(cap)
                                if cap > 0
                                    && nbytes >= MIN_PREFIX_SAVINGS_CHUNK_BYTES
                                    && cap < nbytes / 2 =>
                            {
                                (cap, Some(nbytes))
                            }
                            _ => (nbytes, None),
                        };
                        ranges.push((offset, fetch_len));
                        active.push((item.slots.clone(), item.local_idx.clone(), fetch_len, full_len));
                    }

                    if ranges.is_empty() {
                        return Ok((
                            group.shard_key,
                            ShardFetchMeta {
                                present: true,
                                validator: shard_validator,
                                replaced,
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
                        Err(err @ ZarrError::SourceChanged { .. }) => {
                            if let Ok(mut cache) = index_cache.indices.write()
                                && let Some(Some(cached)) = cache.get(&group.shard_key)
                                && Arc::ptr_eq(cached, &shard_index)
                            {
                                cache.remove(&group.shard_key);
                            }
                            if replaced.is_some() {
                                return Err(err);
                            }
                            replaced = Some(shard_validator);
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

                    for ((slots, local_idx, expected_len, full_len), raw_opt) in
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
                            full_len,
                        ));
                    }
                    return Ok((
                        group.shard_key,
                        ShardFetchMeta {
                            present: true,
                            validator: shard_validator,
                            replaced,
                        },
                        delivered,
                    ));
                }
            })
            .buffer_unordered(concurrency)
            .collect()
            .await;

    let mut out: Vec<Option<ShardedRawChunk>> = (0..inner_indices.len()).map(|_| None).collect();
    let mut shard_meta: FxHashMap<String, ShardFetchMeta> =
        FxHashMap::with_capacity_and_hasher(shard_results.len(), Default::default());
    for res in shard_results {
        let (shard_key, smeta, items) = res?;
        shard_meta.insert(shard_key, smeta);
        for (slots, raw_inner, label, full_len) in items {
            if let Some((last, rest)) = slots.split_last() {
                for &s in rest {
                    out[s] = Some(ShardedRawChunk {
                        raw: raw_inner.clone(),
                        key: label.clone(),
                        full_compressed_len: full_len,
                    });
                }
                out[*last] = Some(ShardedRawChunk {
                    raw: raw_inner,
                    key: label,
                    full_compressed_len: full_len,
                });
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
mod tests;
