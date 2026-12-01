//! Zarr v3 `sharding_indexed` codec support (#366).
//!
//! Parses the `sharding_indexed` configuration, fetches only the shard index byte range (caching
//! parsed indices across neighbouring chunks), verifies optional `crc32c`, and fetches only the
//! exact inner-chunk byte ranges through [`ZarrStore::get_range`].

use std::collections::HashMap;
use std::sync::{Arc, RwLock};

use serde_json::Value;

use crate::codec_primitives::{MAX_DECODED_CHUNK_BYTES, crc32c};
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
        let Some(spec) = meta.codecs.iter().find(|c| c.name == "sharding_indexed") else {
            return Ok(None);
        };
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
        let index_codecs =
            parse_codec_list(cfg.get("index_codecs"), "sharding_indexed.index_codecs")?;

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

    fn has_crc32c(&self) -> bool {
        self.index_codecs.iter().any(|c| c.name == "crc32c")
    }
}

/// Parsed shard index: `(offset, nbytes)` per inner chunk (`None` for empty sentinel holes).
#[derive(Debug, Clone)]
pub struct ShardIndex {
    pub entries: Vec<Option<(u64, u64)>>,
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

        let payload = if cfg.has_crc32c() {
            let Some((body, crc_bytes)) = raw.split_last_chunk::<4>() else {
                return Err(ZarrError::Codec {
                    codec: "sharding_indexed".into(),
                    chunk_key: shard_key.into(),
                    detail: format!("truncated shard index crc32c ({} < 4 bytes)", raw.len()),
                });
            };
            let expected_crc = u32::from_le_bytes(*crc_bytes);
            let actual_crc = crc32c(body);
            if actual_crc != expected_crc {
                return Err(ZarrError::Codec {
                    codec: "sharding_indexed".into(),
                    chunk_key: shard_key.into(),
                    detail: format!(
                        "shard index crc32c mismatch (expected 0x{expected_crc:08x}, got 0x{actual_crc:08x})"
                    ),
                });
            }
            body
        } else {
            raw
        };

        let endian = cfg.index_endian();
        let count = cfg.checked_inner_chunk_count().ok_or_else(|| ZarrError::Codec {
            codec: "sharding_indexed".into(),
            chunk_key: shard_key.into(),
            detail: "shard inner chunk count overflow".into(),
        })?;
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
        Ok(Self { entries })
    }
}

/// Thread-safe cache of parsed shard indices keyed by shard store key.
#[derive(Debug, Default)]
pub struct ShardIndexCache {
    indices: RwLock<HashMap<String, Option<Arc<ShardIndex>>>>,
}

impl ShardIndexCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Fetch (or return cached) parsed shard index for `shard_key`.
    /// Returns `Ok(None)` if the entire shard object does not exist in `store`.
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
        let (raw_opt, known_total_size) = match cfg.index_location {
            IndexLocation::Start => (store.get_range(shard_key, 0, index_bytes).await?, None),
            IndexLocation::End => {
                match store.get_suffix_with_size(shard_key, index_bytes).await? {
                    Some((raw, total_size)) => {
                        if total_size < index_bytes {
                            return Err(ZarrError::Codec {
                                codec: "sharding_indexed".into(),
                                chunk_key: shard_key.into(),
                                detail: format!(
                                    "shard size {total_size} smaller than index size {index_bytes}"
                                ),
                            });
                        }
                        (Some(raw), Some(total_size))
                    }
                    None => (None, None),
                }
            }
        };

        let Some(raw) = raw_opt else {
            if let Ok(mut guard) = self.indices.write() {
                guard.insert(shard_key.to_string(), None);
            }
            return Ok(None);
        };

        let parsed = Arc::new(ShardIndex::parse(cfg, &raw, shard_key)?);
        // Bounds-check every inner chunk range against the shard object size before caching (#386).
        let total_size_opt = match known_total_size {
            Some(sz) => Some(sz),
            None => store.size(shard_key).await?,
        };
        if let Some(total_size) = total_size_opt {
            for (i, entry) in parsed.entries.iter().enumerate() {
                if let Some((off, len)) = entry {
                    let end = off.checked_add(*len).ok_or_else(|| ZarrError::Codec {
                        codec: "sharding_indexed".into(),
                        chunk_key: shard_key.into(),
                        detail: format!("shard index entry {i} byte range overflows u64"),
                    })?;
                    if end > total_size {
                        return Err(ZarrError::Codec {
                            codec: "sharding_indexed".into(),
                            chunk_key: shard_key.into(),
                            detail: format!(
                                "shard index entry {i} range {off}..{end} exceeds shard size {total_size}"
                            ),
                        });
                    }
                }
            }
        }
        if let Ok(mut guard) = self.indices.write() {
            guard.insert(shard_key.to_string(), Some(Arc::clone(&parsed)));
        }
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
    let ndim = inner_idx.len();
    let mut shard_idx = Vec::with_capacity(ndim);
    let mut local_idx = Vec::with_capacity(ndim);
    for (&idx_d, &cps) in inner_idx.iter().zip(&cfg.chunks_per_shard) {
        shard_idx.push(idx_d / cps);
        local_idx.push(idx_d % cps);
    }

    let rel_shard_key = meta.chunk_key(&shard_idx);
    let prefix = array_prefix.trim_matches('/');
    let shard_key = if prefix.is_empty() {
        rel_shard_key
    } else {
        format!("{prefix}/{rel_shard_key}")
    };

    let Some(shard_index) = index_cache.get_or_fetch(store, &shard_key, cfg).await? else {
        return if meta.fill_value.is_some() {
            Ok(None)
        } else {
            Err(ZarrError::MissingChunk {
                chunk_key: shard_key,
            })
        };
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
    let Some((offset, nbytes)) = shard_index.entries.get(flat).copied().flatten() else {
        return if meta.fill_value.is_some() {
            Ok(None)
        } else {
            Err(ZarrError::MissingChunk {
                chunk_key: format!("{shard_key}#{local_idx:?}"),
            })
        };
    };

    if nbytes > MAX_DECODED_CHUNK_BYTES as u64 {
        return Err(ZarrError::ChunkTooLarge {
            chunk_key: format!("{shard_key}#{local_idx:?}"),
            bytes: usize::try_from(nbytes).unwrap_or(usize::MAX),
            cap: MAX_DECODED_CHUNK_BYTES,
        });
    }
    let end = offset.checked_add(nbytes).ok_or_else(|| ZarrError::Codec {
        codec: "sharding_indexed".into(),
        chunk_key: shard_key.clone(),
        detail: "inner chunk byte range overflow".into(),
    })?;
    let Some(raw_inner) = store.get_range(&shard_key, offset, end).await? else {
        return Err(ZarrError::MissingChunk {
            chunk_key: shard_key,
        });
    };

    Ok(Some((raw_inner, format!("{shard_key}#{local_idx:?}"))))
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
}
