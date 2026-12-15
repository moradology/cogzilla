//! Numeric codec planning in encode order. Decode and plane slicing share this plan.
#![deny(clippy::cast_possible_truncation, clippy::cast_sign_loss)]

use super::*;
use std::sync::Arc;

#[derive(Debug, Clone)]
pub(super) enum StageOp {
    Checksum(Checksum),
    Decompress(Compressor),
    Shuffle(Option<usize>),
    BitShuffle(Option<usize>),
    Bytes,
    Transpose {
        order: Vec<usize>,
        input_shape: Arc<[u64]>,
    },
    BitRound,
    Quantize,
    FixedScaleOffset {
        scale: f64,
        offset: f64,
    },
    Delta,
    AsType,
    Pcodec,
}

#[derive(Debug, Clone)]
pub(super) struct StageLayout {
    pub(super) itemsize: usize,
    pub(super) shape: Arc<[u64]>,
    pub(super) op: StageOp,
    pub(super) logical_dtype: SampleType,
    pub(super) logical_endian: Endianness,
    pub(super) wire_dtype: SampleType,
    pub(super) endian: Endianness,
    pub(super) wire_bytes: usize,
    pub(super) decoded_size: Option<usize>,
}

/// Immutable numeric codec plan shared by metadata clones. The snapshot also
/// guards against stale plans when callers modify public metadata fields.
#[derive(Debug, Clone)]
pub struct StagePlan {
    shape: Arc<[u64]>,
    dtype: SampleType,
    endian: Endianness,
    version: ZarrVersion,
    codecs: Vec<CodecSpec>,
    pub(super) logical_bytes: usize,
    pub(super) stages: Vec<StageLayout>,
    pub(super) max_itemsize: usize,
    max_bytes: usize,
}

impl StagePlan {
    pub(super) fn check_size(&self, key: &str) -> Result<(), ZarrError> {
        check_chunk_bytes(self.max_bytes, key).map(drop)
    }

    pub(crate) fn for_array(meta: &ArrayMeta, key: &str) -> Result<Arc<Self>, ZarrError> {
        match crate::ShardingConfig::parse(meta)? {
            Some(cfg) => Self::resolve(meta, &cfg.inner_chunk_shape, &cfg.inner_codecs, key),
            None => Self::resolve(meta, &meta.chunk_shape, &meta.codecs, key),
        }
    }

    pub(crate) fn resolve(
        meta: &ArrayMeta,
        shape: &[u64],
        codecs: &[CodecSpec],
        key: &str,
    ) -> Result<Arc<Self>, ZarrError> {
        if let Some(plan) = &meta.stage_plan
            && plan.version == meta.version
            && plan.dtype == meta.stored_dtype()?
            && plan.endian == meta.endianness
            && plan.shape.as_ref() == shape
            && plan.codecs == codecs
        {
            return Ok(plan.clone());
        }
        let field = if meta.codecs.iter().any(|c| c.name == "sharding_indexed") {
            "sharding_indexed.codecs[].configuration.endian"
        } else {
            "codecs[].configuration.endian"
        };
        Self::compile(meta, shape, codecs, key, field).map(Arc::new)
    }

    fn compile(
        meta: &ArrayMeta,
        chunk_shape: &[u64],
        codecs: &[CodecSpec],
        chunk_key: &str,
        endian_field: &'static str,
    ) -> Result<Self, ZarrError> {
        let mut cur_dtype = meta.stored_dtype()?;
        let mut cur_endian = meta.endianness;
        let shape: Arc<[u64]> = chunk_shape.into();
        let mut cur_shape = shape.clone();
        let dtype = cur_dtype;
        let mut max_itemsize = dtype.bytes_per_sample();
        // All supported array filters preserve the number of elements.
        let elements = chunk_elements(chunk_shape);
        let mut cur_bytes = elements.saturating_mul(max_itemsize);
        let logical_bytes = cur_bytes;
        let mut checksum_bytes = 0usize;
        let mut variable_size = false;
        let mut stages = Vec::with_capacity(codecs.len());

        for codec in codecs {
            let decoded_size = (!variable_size).then_some(cur_bytes.saturating_add(checksum_bytes));
            let logical_dtype = cur_dtype;
            let logical_endian = cur_endian;
            let mut wire_dtype = cur_dtype;
            let mut wire_endian = cur_endian;

            let op = match canonical_codec_name(&codec.name) {
                "crc32c" => {
                    checksum_bytes += 4;
                    StageOp::Checksum(Checksum::crc32c(meta, codec, chunk_key)?)
                }
                "fletcher32" => {
                    checksum_bytes += 4;
                    StageOp::Checksum(Checksum::Fletcher32)
                }
                name @ ("shuffle" | "bitshuffle") => {
                    let elem_size = codec
                        .configuration
                        .get("elementsize")
                        .and_then(Value::as_u64)
                        .map(|v| {
                            usize::try_from(v).map_err(|_| ZarrError::Codec {
                                codec: codec.name.clone(),
                                chunk_key: chunk_key.into(),
                                detail: format!("elementsize {v} exceeds address space"),
                            })
                        })
                        .transpose()?;
                    if name == "bitshuffle" {
                        StageOp::BitShuffle(elem_size)
                    } else {
                        StageOp::Shuffle(
                            elem_size.or((meta.version == ZarrVersion::V2).then_some(4)),
                        )
                    }
                }
                "bytes" => {
                    wire_endian = crate::parse_bytes_codec_endian(
                        &codec.configuration,
                        cur_dtype.bytes_per_sample() > 1,
                        endian_field,
                    )?;
                    StageOp::Bytes
                }
                "transpose" => {
                    let order =
                        parse_transpose_order(&codec.configuration, cur_shape.len(), chunk_key)?;
                    let input_shape = cur_shape;
                    cur_shape = order.iter().map(|&ax| input_shape[ax]).collect();
                    StageOp::Transpose { order, input_shape }
                }
                "bitround" => {
                    wire_dtype = scientific::bitround_wire_dtype(
                        &codec.configuration,
                        cur_dtype,
                        meta.version == ZarrVersion::V2,
                        chunk_key,
                    )?;
                    StageOp::BitRound
                }
                "quantize" => {
                    let (wd, we) = scientific::parse_quantize_config(
                        &codec.configuration,
                        cur_dtype,
                        cur_endian,
                        chunk_key,
                    )?;
                    wire_dtype = wd;
                    wire_endian = we;
                    StageOp::Quantize
                }
                "fixedscaleoffset" => {
                    let fso = scientific::parse_fixedscaleoffset_config(
                        &codec.configuration,
                        cur_dtype,
                        cur_endian,
                        chunk_key,
                    )?;
                    wire_dtype = fso.wire_dtype;
                    wire_endian = fso.wire_endian;
                    StageOp::FixedScaleOffset {
                        scale: fso.scale,
                        offset: fso.offset,
                    }
                }
                "delta" => {
                    let (wd, we) = scientific::parse_delta_config(
                        &codec.configuration,
                        cur_dtype,
                        cur_endian,
                        chunk_key,
                    )?;
                    wire_dtype = wd;
                    wire_endian = we;
                    StageOp::Delta
                }
                "astype" => {
                    let (wd, we) = scientific::parse_astype_config(
                        &codec.configuration,
                        cur_dtype,
                        chunk_key,
                    )?;
                    wire_dtype = wd;
                    wire_endian = we;
                    StageOp::AsType
                }
                "pcodec" => {
                    scientific::validate_pcodec_dtype(cur_dtype, chunk_key)?;
                    StageOp::Pcodec
                }
                name => {
                    StageOp::Decompress(Compressor::from_canonical_name(name, codec, chunk_key)?)
                }
            };

            variable_size |= matches!(op, StageOp::Decompress(_) | StageOp::Pcodec);
            let itemsize = wire_dtype.bytes_per_sample();
            max_itemsize = max_itemsize.max(itemsize);
            let wire_bytes = elements.saturating_mul(itemsize);
            stages.push(StageLayout {
                shape: cur_shape.clone(),
                itemsize,
                op,
                logical_dtype,
                logical_endian,
                wire_dtype,
                endian: wire_endian,
                wire_bytes,
                decoded_size,
            });
            cur_dtype = wire_dtype;
            cur_endian = wire_endian;
            cur_bytes = wire_bytes;
        }

        Ok(Self {
            shape,
            dtype,
            endian: meta.endianness,
            version: meta.version,
            codecs: codecs.to_vec(),
            logical_bytes,
            stages,
            max_itemsize,
            max_bytes: elements.saturating_mul(max_itemsize),
        })
    }
}

// Oversized chunks may be unwritten. Retain the overflow sentinel for
// metadata preflight, then reject it before allocating any decode buffers.
pub(super) fn chunk_elements(shape: &[u64]) -> usize {
    shape
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(usize::try_from(d).ok()?))
        .unwrap_or(usize::MAX)
}

pub(super) fn check_chunk_bytes(bytes: usize, key: &str) -> Result<usize, ZarrError> {
    if bytes > MAX_DECODED_CHUNK_BYTES {
        return Err(ZarrError::ChunkTooLarge {
            chunk_key: key.into(),
            bytes,
            cap: MAX_DECODED_CHUNK_BYTES,
        });
    }
    Ok(bytes)
}

fn parse_transpose_order(
    cfg: &Value,
    ndim: usize,
    chunk_key: &str,
) -> Result<Vec<usize>, ZarrError> {
    let Some(order_val) = cfg.get("order") else {
        return Err(ZarrError::Codec {
            codec: "transpose".into(),
            chunk_key: chunk_key.into(),
            detail: "missing transpose configuration.order".into(),
        });
    };
    if let Some(s) = order_val.as_str() {
        return match s {
            "C" => Ok((0..ndim).collect()),
            "F" => Ok((0..ndim).rev().collect()),
            other => Err(ZarrError::Codec {
                codec: "transpose".into(),
                chunk_key: chunk_key.into(),
                detail: format!("invalid transpose order string {other:?}"),
            }),
        };
    }
    let arr = order_val.as_array().ok_or_else(|| ZarrError::Codec {
        codec: "transpose".into(),
        chunk_key: chunk_key.into(),
        detail: "transpose order must be an array of axis indices".into(),
    })?;
    if arr.len() != ndim {
        return Err(ZarrError::Codec {
            codec: "transpose".into(),
            chunk_key: chunk_key.into(),
            detail: format!("transpose order len {} != chunk ndim {ndim}", arr.len()),
        });
    }
    let mut order = Vec::with_capacity(ndim);
    let mut seen = vec![false; ndim];
    for v in arr {
        let ax = v
            .as_u64()
            .and_then(|axis| usize::try_from(axis).ok())
            .ok_or_else(|| ZarrError::Codec {
                codec: "transpose".into(),
                chunk_key: chunk_key.into(),
                detail: format!("invalid axis {v}"),
            })?;
        if ax >= ndim || seen[ax] {
            return Err(ZarrError::Codec {
                codec: "transpose".into(),
                chunk_key: chunk_key.into(),
                detail: format!("invalid or duplicate axis {ax} for ndim {ndim}"),
            });
        }
        seen[ax] = true;
        order.push(ax);
    }
    Ok(order)
}
