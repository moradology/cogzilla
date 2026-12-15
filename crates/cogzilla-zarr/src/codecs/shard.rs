//! Full-buffer decoding for nested shards and shards wrapped in other codecs.
use super::*;
use crate::sharding::{ShardIndex, ShardingConfig};
use stage_layout::{chunk_elements, invalid_shard_order, parse_transpose_order};

/// Each index entry describes a rectangular C-order subarray, not necessarily a
/// contiguous slice. Copy one innermost row at a time. All dimensions are positive
/// and their product is bounded by the checked output size.
fn assemble<T: Default + Clone>(
    cfg: &ShardingConfig,
    raw: &[u8],
    key: &str,
    width: usize,
    mut decode: impl FnMut(Option<&[u8]>) -> Result<Vec<T>, ZarrError>,
) -> Result<Vec<T>, ZarrError> {
    let index = ShardIndex::from_buffer(cfg, raw, key)?;
    let inner_len = chunk_elements(&cfg.inner_chunk_shape).saturating_mul(width);
    let len = inner_len.saturating_mul(index.entries.len());
    check_chunk_bytes(len.saturating_mul(size_of::<T>()), key)?;
    let row_len = cfg.inner_chunk_shape.last().copied().unwrap_or(1) as usize * width;
    // A one-entry shard needs no scatter. Avoid stacking a full output
    // allocation at every level of an equal-shape nested chain.
    let mut out = Vec::new();
    for (flat, entry) in index.entries.into_iter().enumerate() {
        // from_buffer checked every range (including overflow and index overlap).
        let payload = entry.map(|(off, n)| &raw[off as usize..(off + n) as usize]);
        let mut chunk = decode(payload)?;
        if chunk.len() != inner_len {
            return Err(ZarrError::Codec {
                codec: "sharding_indexed".into(),
                chunk_key: key.into(),
                detail: format!("inner chunk {flat} length {} != {inner_len}", chunk.len()),
            });
        }
        if inner_len == len {
            return Ok(chunk);
        }
        if flat == 0 {
            out.resize(len, T::default());
        }
        for (row, src) in chunk.chunks_exact_mut(row_len).enumerate() {
            // Unflatten both the grid coordinate and the local row into shard strides.
            let mut grid = flat;
            let mut local = row * (row_len / width);
            let mut stride = width;
            let mut dest = 0;
            for (&n, &d) in cfg
                .chunks_per_shard
                .iter()
                .zip(&cfg.inner_chunk_shape)
                .rev()
            {
                let (n, d) = (n as usize, d as usize);
                dest += ((grid % n) * d + local % d) * stride;
                stride *= n * d;
                grid /= n;
                local /= d;
            }
            out[dest..dest + row_len].swap_with_slice(src);
        }
    }
    Ok(out)
}

pub(super) fn decode_numeric(
    meta: &ArrayMeta,
    cfg: &ShardingConfig,
    inner: &StagePlan,
    dtype: SampleType,
    raw: &[u8],
    key: &str,
    decompress_budget: &mut usize,
) -> Result<Vec<u8>, ZarrError> {
    assemble(cfg, raw, key, dtype.bytes_per_sample(), |payload| {
        if let Some(bytes) = payload {
            return decode_plan(meta, inner, bytes, key, decompress_budget);
        }
        // zarr-python carries the original fill scalar through resolve_metadata.
        // Cast it into the shard dtype, then let outer filters decode it normally.
        let (sample, len) = crate::reader::encode_storage_fill_sample_bytes(meta, meta.dtype)
            .ok_or_else(|| ZarrError::MissingChunk {
                chunk_key: key.into(),
            })?;
        let stored = meta.stored_dtype()?;
        let sample = &sample[..len];
        let cast;
        let fill = if dtype == stored {
            sample
        } else {
            cast = scientific::decode_astype(sample, stored, native_endian(), dtype, key)?;
            &cast
        };
        Ok(fill.repeat(chunk_elements(&cfg.inner_chunk_shape)))
    })
}

// String coordinates use a variable-width serializer outside the numeric StagePlan.
pub(super) struct StringShard {
    config: ShardingConfig,
    inner: Option<Box<Self>>,
    transposes: Vec<(Vec<u64>, Vec<usize>)>,
    filters: Vec<StageOp>,
}

pub(crate) fn validate_string_shards(meta: &ArrayMeta) -> Result<(), ZarrError> {
    StringShard::compile(&meta.chunk_shape, &meta.codecs, 0, "").map(drop)
}

impl StringShard {
    pub(super) fn compile(
        shape: &[u64],
        codecs: &[CodecSpec],
        depth: usize,
        key: &str,
    ) -> Result<Option<Self>, ZarrError> {
        let Some(pos) = codecs.iter().position(|c| c.name == "sharding_indexed") else {
            if depth > 0 {
                let Some((serializer, filters)) = codecs.split_first() else {
                    return Err(invalid_shard_order());
                };
                if serializer.name == "bytes" {
                    crate::parse_bytes_codec_endian(
                        &serializer.configuration,
                        false,
                        "sharding_indexed.codecs[].configuration.endian",
                    )?;
                } else if canonical_codec_name(&serializer.name) != "vlen-utf8" {
                    return Err(invalid_shard_order());
                }
                for filter in filters {
                    let name = canonical_codec_name(&filter.name);
                    if name != "crc32c" {
                        Compressor::from_canonical_name(name, filter, key)?;
                    }
                }
            }
            return Ok(None);
        };
        let mut shape = shape.to_vec();
        let mut transposes = Vec::new();
        for codec in &codecs[..pos] {
            if codec.name != "transpose" {
                return Err(invalid_shard_order());
            }
            let order = parse_transpose_order(&codec.configuration, shape.len(), key)?;
            let next = order.iter().map(|&ax| shape[ax]).collect();
            transposes.push((shape, order));
            shape = next;
        }
        let mut config = ShardingConfig::parse_stage(&codecs[pos], &shape, depth)?;
        let inner = Self::compile(
            &config.inner_chunk_shape,
            &config.inner_codecs,
            depth + 1,
            key,
        )?
        .map(Box::new);
        if inner.is_some() {
            config.inner_codecs.clear();
        }
        let mut filters = Vec::new();
        for codec in &codecs[pos + 1..] {
            filters.push(match canonical_codec_name(&codec.name) {
                "crc32c" => StageOp::Checksum(Checksum::Crc32c { prefix: false }),
                name => StageOp::Decompress(Compressor::from_canonical_name(name, codec, key)?),
            });
        }
        Ok(Some(Self {
            config,
            inner,
            transposes,
            filters,
        }))
    }

    pub(super) fn decode(
        &self,
        meta: &ArrayMeta,
        raw: &[u8],
        key: &str,
        decompress_budget: &mut usize,
    ) -> Result<Vec<String>, ZarrError> {
        let mut buf = Cow::Borrowed(raw);
        for filter in self.filters.iter().rev() {
            match filter {
                StageOp::Checksum(c) => match &mut buf {
                    Cow::Borrowed(slice) => *slice = c.verify(slice, key)?,
                    Cow::Owned(vec) => c.strip(vec, key)?,
                },
                StageOp::Decompress(comp) => {
                    buf = Cow::Owned(decompress_bytes_stage(
                        *comp,
                        &buf,
                        None,
                        decompress_budget,
                        key,
                    )?)
                }
                _ => unreachable!(),
            }
        }
        let cfg = &self.config;
        let count = chunk_elements(&cfg.inner_chunk_shape);
        let mut total = 0usize;
        let mut out = assemble(cfg, &buf, key, 1, |payload| {
            let values = match payload {
                Some(bytes) => match &self.inner {
                    Some(plan) => plan.decode(meta, bytes, key, decompress_budget)?,
                    None => decode_string_leaf(
                        meta,
                        &cfg.inner_codecs,
                        bytes,
                        key,
                        count,
                        count,
                        decompress_budget,
                    )?,
                },
                None => {
                    let fill =
                        meta.storage_fill_string()
                            .ok_or_else(|| ZarrError::MissingChunk {
                                chunk_key: key.into(),
                            })?;
                    check_chunk_bytes(total.saturating_add(fill.len().saturating_mul(count)), key)?;
                    vec![fill.to_owned(); count]
                }
            };
            for value in &values {
                total = check_chunk_bytes(total.saturating_add(value.len()), key)?;
            }
            Ok(values)
        })?;
        for (shape, order) in self.transposes.iter().rev() {
            out = untranspose(&out, shape, order, 1, key)?;
        }
        Ok(out)
    }
}
