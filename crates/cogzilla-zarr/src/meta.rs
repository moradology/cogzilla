use crate::dtype::parse_v2_string_dtype;
use crate::fill::{
    apply_cf_unsigned, cf_scalar_f64, decode_cf_fill_attr, decode_complex_fill_value,
    decode_complex_fill_values_list, decode_fill_values_list, decode_storage_fill_value,
    is_complex_dtype, parse_cf_unsigned, push_unique_complex, push_unique_f64,
    reinterpret_unsigned_f64, validate_cf_fill_attrs,
};
use crate::{
    Endianness, SampleType, StorageFillValue, StringDtype, ZarrError, parse_v2_dtype,
    parse_v3_dtype,
};
#[cfg(doc)]
use crate::{
    ShardingConfig, ZarrArray, decode_chunk_bytes, parse_sel_params, resolve_crs, resolve_geo,
};
use serde_json::Value;
use std::collections::BTreeMap;

/// Which revision of the Zarr specification a store was written to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZarrVersion {
    V2,
    V3,
}

/// One entry of a Zarr v2/v3 codec or filter chain, preserving its name and JSON configuration
/// for [`decode_chunk_bytes`] and [`ShardingConfig`].
#[derive(Debug, Clone, PartialEq)]
pub struct CodecSpec {
    pub name: String,
    pub configuration: Value,
}

const V2_CODEC_IDS: &[&str] = &[
    "blosc",
    "zstd",
    "zlib",
    "gzip",
    #[cfg(feature = "brotli")]
    "brotli",
    "lz4",
    "shuffle",
    "bitshuffle",
    "fletcher32",
    "crc32c",
    "fixedscaleoffset",
    "delta",
    "astype",
    "quantize",
    "bitround",
    "pcodec",
    "vlen-utf8",
];

impl CodecSpec {
    fn from_v3(value: &Value) -> Result<Self, ZarrError> {
        // v3 allows a bare string as shorthand for a codec with no configuration.
        if let Some(name) = value.as_str() {
            return Ok(CodecSpec {
                name: name.to_string(),
                configuration: Value::Null,
            });
        }
        let name = value
            .get("name")
            .and_then(Value::as_str)
            .ok_or(ZarrError::MissingField {
                field: "codecs[].name",
            })?;
        Ok(CodecSpec {
            name: name.to_string(),
            configuration: value.get("configuration").cloned().unwrap_or(Value::Null),
        })
    }

    /// v2 keeps `compressor` and `filters` as numcodecs objects with an `id` rather than a `name`.
    /// An id without a decoder is the `Err` side of the inner result: the codec named as the
    /// store names it, and why it cannot be read.
    fn from_v2(
        value: &Value,
        field: &'static str,
    ) -> Result<Result<Self, (Self, UnreadableArray)>, ZarrError> {
        let id = value.get("id").ok_or(ZarrError::MissingField { field })?;
        let configuration = value.clone();
        match id.as_str().filter(|name| V2_CODEC_IDS.contains(name)) {
            Some(name) => Ok(Ok(CodecSpec {
                name: name.to_string(),
                configuration,
            })),
            None => Ok(Err((
                CodecSpec {
                    name: id.as_str().map_or_else(|| id.to_string(), str::to_string),
                    configuration,
                },
                match id.as_str() {
                    // A string id names a codec this build lacks (501); any other type is
                    // malformed metadata (400).
                    Some(_) => UnreadableArray::unsupported_codec(field, id.to_string()),
                    None => UnreadableArray::bad_field(
                        field,
                        format!("codec id must be a string, got {id}"),
                    ),
                },
            ))),
        }
    }
}

/// How a chunk's grid index becomes a key in the store.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChunkKeyEncoding {
    /// v2, and v3's `v2` encoding: the indices joined by a separator, `0.1.2`.
    V2 { separator: char },
    /// v3's `default` encoding: a `c` prefix then the indices, `c/0/1/2`.
    Default { separator: char },
}

impl ChunkKeyEncoding {
    /// The key for one chunk, relative to the array's own prefix in the store.
    ///
    /// A zero-dimensional array has the single key `0` under the v2 encoding and `c` under the
    /// default one, which is what both specifications require.
    pub fn key(&self, index: &[u64]) -> String {
        match self {
            ChunkKeyEncoding::V2 { separator } => {
                if index.is_empty() {
                    return "0".to_string();
                }
                join(index, *separator)
            }
            ChunkKeyEncoding::Default { separator } => {
                if index.is_empty() {
                    return "c".to_string();
                }
                format!("c{separator}{}", join(index, *separator))
            }
        }
    }
}

fn join(index: &[u64], separator: char) -> String {
    let mut out = String::with_capacity(index.len() * 4);
    for (i, v) in index.iter().enumerate() {
        if i > 0 {
            out.push(separator);
        }
        out.push_str(itoa(*v).as_str());
    }
    out
}

fn itoa(v: u64) -> String {
    v.to_string()
}

/// Everything needed to address and decode one Zarr array, from either specification version.
#[derive(Debug, Clone)]
pub struct ArrayMeta {
    pub version: ZarrVersion,
    /// Array shape, slowest-varying dimension first.
    pub shape: Vec<u64>,
    /// Chunk shape, same order as [`ArrayMeta::shape`].
    pub chunk_shape: Vec<u64>,
    pub dtype: SampleType,
    /// Present only on non-numeric string coordinate arrays (`|S<N>`, `<U<N>`, `|O`+`vlen-utf8`, v3 `string`).
    pub string_dtype: Option<StringDtype>,
    pub endianness: Endianness,
    /// Declared scalar storage fill. V2 numeric arrays with `fill_value: null` keep
    /// `None` here and read unwritten samples as zero without masking written zeros.
    pub fill_value: Option<f64>,
    /// Typed storage `fill_value` parsed once from `.zarray` / `zarr.json` (preserving exact
    /// 64-bit integer fill values above `2^53` without secondary metadata re-reads).
    pub fill_value_typed: Option<StorageFillValue>,
    /// Codec chain in encode order, outermost last. Numeric v2 arrays use the v3 chain shape.
    pub codecs: Vec<CodecSpec>,
    pub chunk_key: ChunkKeyEncoding,
    /// v3 `dimension_names`, or the `_ARRAY_DIMENSIONS` attribute that xarray writes in v2. This is
    /// what lets dimension selectors (such as [`ZarrArray::select_coord`] or [`parse_sel_params`])
    /// name a dimension.
    pub dimension_names: Option<Vec<Option<String>>>,
    /// `.zattrs` in v2, the `attributes` object in v3. Carries CF and GeoZarr georeferencing
    /// consumed by [`resolve_crs`] and [`resolve_geo`].
    pub attributes: BTreeMap<String, Value>,
    /// Set on an array whose metadata (v2 codec chain, unsupported data type, or undecodable CF
    /// fill attributes) cannot be decoded. The array is still listed in the hierarchy so one
    /// unreadable array does not block opening the rest of the store, and every read or
    /// selection returns this error through [`ArrayMeta::require_readable`].
    pub unreadable: Option<Box<UnreadableArray>>,
    /// True when a signed integer stored dtype (`int8`, `int16`, `int32`, `int64`) was
    /// bit-reinterpreted as unsigned (`uint8`, `uint16`, `uint32`, `uint64`) via the CF
    /// `_Unsigned = "true"` / `true` attribute. Wire codecs still decode using
    /// [`ArrayMeta::stored_dtype`], while sample decoding and nodata comparisons use the
    /// unsigned [`ArrayMeta::dtype`].
    pub cf_unsigned: bool,
    /// Cached numeric chunk plan. Set to `None` when constructing metadata manually.
    pub stage_plan: Option<std::sync::Arc<crate::codecs::StagePlan>>,
}

/// Why a listed array cannot be decoded: the metadata field and what is wrong with its value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnreadableArray {
    pub field: &'static str,
    pub detail: String,
    pub cause: UnreadableCause,
}

/// Classifies the failure reported by [`ArrayMeta::require_readable`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UnreadableCause {
    BadField,
    UnsupportedDtype(String),
    UnsupportedCodec(String),
    UnsupportedOperation,
}

fn note_unreadable(
    unreadable: &mut Option<Box<UnreadableArray>>,
    reason: impl FnOnce() -> UnreadableArray,
) {
    unreadable.get_or_insert_with(|| Box::new(reason()));
}

impl UnreadableArray {
    pub(super) fn bad_field(field: &'static str, detail: String) -> Self {
        Self {
            field,
            detail,
            cause: UnreadableCause::BadField,
        }
    }

    fn unsupported_codec(field: &'static str, codec: String) -> Self {
        Self {
            field,
            detail: format!(
                "unsupported codec id {codec} (accepted ids: {})",
                V2_CODEC_IDS.join(", ")
            ),
            cause: UnreadableCause::UnsupportedCodec(codec),
        }
    }

    fn unsupported_dtype(field: &'static str, dtype_name: String) -> Self {
        Self {
            field,
            detail: format!("unsupported data type {dtype_name}"),
            cause: UnreadableCause::UnsupportedDtype(dtype_name),
        }
    }

    fn unsupported_operation(field: &'static str, detail: String) -> Self {
        Self {
            field,
            detail,
            cause: UnreadableCause::UnsupportedOperation,
        }
    }
}

impl ArrayMeta {
    /// Parse a v2 array from its `.zarray`, with `.zattrs` if the store has one.
    /// See [`Self::from_v2_value`] for the codec chain and accepted IDs.
    pub fn from_v2(zarray: &[u8], zattrs: Option<&[u8]>) -> Result<Self, ZarrError> {
        let meta = Self::from_v2_listed(zarray, zattrs)?;
        meta.require_readable()?;
        Ok(meta)
    }

    /// [`Self::from_v2`] for opening a hierarchy: see [`Self::from_v2_value_listed`].
    pub fn from_v2_listed(zarray: &[u8], zattrs: Option<&[u8]>) -> Result<Self, ZarrError> {
        let v: Value = serde_json::from_slice(zarray)?;
        let attrs_val = match zattrs {
            Some(bytes) => Some(serde_json::from_slice::<Value>(bytes)?),
            None => None,
        };
        Self::from_v2_value_listed(&v, attrs_val.as_ref())
    }

    /// The error every read of this array returns, if its metadata (codec chain, data type,
    /// chunk layout/key encoding, storage transformers, or CF fill attributes) cannot be decoded.
    pub fn require_readable(&self) -> Result<(), ZarrError> {
        match self.unreadable.as_deref() {
            None => Ok(()),
            Some(why) => Err(match &why.cause {
                UnreadableCause::BadField => ZarrError::BadField {
                    field: why.field,
                    detail: why.detail.clone(),
                },
                UnreadableCause::UnsupportedDtype(name) => {
                    ZarrError::UnsupportedSampleType(name.clone())
                }
                UnreadableCause::UnsupportedCodec(codec) => ZarrError::UnsupportedCodecId {
                    field: why.field,
                    codec: codec.clone(),
                    supported: V2_CODEC_IDS.join(", "),
                },
                UnreadableCause::UnsupportedOperation => ZarrError::UnsupportedOperation {
                    detail: why.detail.clone(),
                },
            }),
        }
    }

    /// Parse a v2 array from already-parsed JSON values (used by `.zmetadata` consolidation).
    /// V2 metadata is accepted when it converts to the v3 codec chain. String arrays retain their
    /// filters and compressor chain. Accepted IDs are `blosc`, `zstd`, `zlib`, `gzip`, `lz4`,
    /// `shuffle`, `bitshuffle`, `fletcher32`, `crc32c`, `fixedscaleoffset`, `delta`, `astype`,
    /// `quantize`, `bitround`, `pcodec`, `vlen-utf8`, and `brotli` with the `brotli` feature.
    pub fn from_v2_value(v: &Value, zattrs: Option<&Value>) -> Result<Self, ZarrError> {
        let meta = Self::from_v2_value_listed(v, zattrs)?;
        meta.require_readable()?;
        Ok(meta)
    }

    /// [`Self::from_v2_value`], except that a codec chain with no v3 conversion (an id outside
    /// the accepted list, or codecs out of order) does not fail the parse. The array comes back
    /// with [`ArrayMeta::unreadable`] set, so that one such variable does not make the rest of
    /// its store unopenable; reading it returns the error `from_v2_value` would have. This is
    /// what a v3 array with an unknown codec name does. Every other rule still fails here.
    pub fn from_v2_value_listed(v: &Value, zattrs: Option<&Value>) -> Result<Self, ZarrError> {
        if let Some(value) = v.get("zarr_format")
            && value.as_u64() != Some(2)
        {
            return Err(ZarrError::BadField {
                field: "zarr_format",
                detail: format!("expected integer 2, got {value}"),
            });
        }
        let shape = u64_vec(v, "shape")?;
        let chunk_shape = u64_vec(v, "chunks")?;
        validate_shape_and_chunks(&shape, &chunk_shape)?;
        let order_f = match v.get("order") {
            None => false,
            Some(value) if value.as_str() == Some("C") => false,
            Some(value) if value.as_str() == Some("F") => true,
            Some(value) => {
                return Err(ZarrError::BadField {
                    field: "order",
                    detail: format!("expected \"C\" or \"F\", got {value}"),
                });
            }
        };
        let separator = match v.get("dimension_separator") {
            None => '.',
            Some(value) if value.as_str() == Some(".") => '.',
            Some(value) if value.as_str() == Some("/") => '/',
            Some(value) => {
                return Err(ZarrError::BadField {
                    field: "dimension_separator",
                    detail: format!("expected \".\" or \"/\", got {value}"),
                });
            }
        };
        let (mut codecs, bytes_index, codec_error) = parse_v2_codecs(v)?;
        let mut unreadable = None;

        let dtype_val = v
            .get("dtype")
            .ok_or(ZarrError::MissingField { field: "dtype" })?;
        let (dtype, string_dtype, endianness) = match dtype_val {
            Value::Array(_) => {
                note_unreadable(&mut unreadable, || {
                    UnreadableArray::unsupported_dtype("dtype", dtype_val.to_string())
                });
                (SampleType::Uint8, None, Endianness::Little)
            }
            Value::String(dtype_str) => match parse_v2_string_dtype(dtype_str, &codecs) {
                Ok(Some(sd)) => {
                    let end = match &sd {
                        StringDtype::FixedUtf32 { endianness, .. } => *endianness,
                        _ => Endianness::Little,
                    };
                    (SampleType::Uint8, Some(sd), end)
                }
                Err(ZarrError::UnsupportedSampleType(name)) => {
                    note_unreadable(&mut unreadable, || {
                        UnreadableArray::unsupported_dtype("dtype", name)
                    });
                    (SampleType::Uint8, None, Endianness::Little)
                }
                Err(other) => return Err(other),
                Ok(None) => match parse_v2_dtype(dtype_str) {
                    Err(ZarrError::UnsupportedSampleType(name)) => {
                        note_unreadable(&mut unreadable, || {
                            UnreadableArray::unsupported_dtype("dtype", name)
                        });
                        (SampleType::Uint8, None, Endianness::Little)
                    }
                    Err(other) => return Err(other),
                    Ok((dt, end)) => {
                        let one_byte = dt.bytes_per_sample() == 1;
                        match dtype_str.as_bytes().first() {
                            Some(b'<' | b'>') => {}
                            Some(b'|') if one_byte => {}
                            _ => {
                                return Err(ZarrError::BadField {
                                    field: "dtype",
                                    detail: format!(
                                        "expected '<' or '>' (or '|' for b1, i1 and u1), got {dtype_str:?}"
                                    ),
                                });
                            }
                        }
                        for codec in &mut codecs {
                            if let Value::Object(configuration) = &mut codec.configuration {
                                configuration.remove("id");
                            }
                        }
                        // An unreadable chain is kept as the store states it: there is nothing to convert.
                        let bytes_index = bytes_index.filter(|_| codec_error.is_none());
                        let order_f = order_f && codec_error.is_none();
                        if let Some(index) = bytes_index {
                            // The serialized dtype is the one the last array-to-array codec encodes to.
                            // When that codec declares an explicit byte order (even if the array dtype is
                            // 1-byte `|u1` widened via `astype` to `>i2`), it wins over the array dtype's.
                            let wire_end_override =
                                codecs[..index].iter().rev().find_map(|codec| {
                                    let keys: &[&str] = match codec.name.as_str() {
                                        "fixedscaleoffset" | "delta" | "quantize" => {
                                            &["astype", "dtype"]
                                        }
                                        "astype" => &["encode_dtype"],
                                        _ => return None,
                                    };
                                    keys.iter().find_map(|key| {
                                        let dtype = codec.configuration.get(key)?.as_str()?;
                                        let (_, endian) = crate::parse_codec_dtype(dtype).ok()?;
                                        Some(
                                            endian.unwrap_or_else(crate::scientific::native_endian),
                                        )
                                    })
                                });
                            let configuration = match wire_end_override {
                                Some(wire_end) => {
                                    let endian = match wire_end {
                                        Endianness::Little => "little",
                                        Endianness::Big => "big",
                                    };
                                    serde_json::json!({ "endian": endian })
                                }
                                None if one_byte => Value::Null,
                                None => {
                                    let endian = match end {
                                        Endianness::Little => "little",
                                        Endianness::Big => "big",
                                    };
                                    serde_json::json!({ "endian": endian })
                                }
                            };
                            codecs.insert(
                                index,
                                CodecSpec {
                                    name: "bytes".into(),
                                    configuration,
                                },
                            );
                        }
                        if order_f && shape.len() > 1 {
                            let order: Vec<_> = (0..shape.len()).rev().collect();
                            codecs.insert(
                                0,
                                CodecSpec {
                                    name: "transpose".into(),
                                    configuration: serde_json::json!({ "order": order }),
                                },
                            );
                        }
                        (dt, None, end)
                    }
                },
            },
            other => {
                return Err(ZarrError::BadField {
                    field: "dtype",
                    detail: format!("expected dtype string or structured dtype array, got {other}"),
                });
            }
        };

        let attributes = zattrs.map(object_map).unwrap_or_default();
        // xarray records dimension names in v2 stores under this attribute.
        let dimension_names = match attributes.get("_ARRAY_DIMENSIONS") {
            Some(Value::Array(a)) => {
                if a.len() != shape.len() {
                    return Err(ZarrError::BadField {
                        field: "_ARRAY_DIMENSIONS",
                        detail: format!(
                            "_ARRAY_DIMENSIONS length {} does not match array rank {}",
                            a.len(),
                            shape.len()
                        ),
                    });
                }
                Some(a.iter().map(|n| n.as_str().map(str::to_string)).collect())
            }
            _ => None,
        };

        let mut meta = ArrayMeta {
            version: ZarrVersion::V2,
            shape,
            chunk_shape,
            dtype,
            string_dtype,
            endianness,
            fill_value: None,
            fill_value_typed: None,
            codecs,
            chunk_key: ChunkKeyEncoding::V2 { separator },
            dimension_names,
            attributes,
            unreadable,
            cf_unsigned: false,
            stage_plan: None,
        }
        .finalize_cf(v.get("fill_value"))?;
        // CF needs the actual dtype failure, even when an earlier codec error wins for reads.
        meta.unreadable = codec_error.or(meta.unreadable);
        Ok(meta)
    }

    /// Parse a v3 array from its `zarr.json`.
    pub fn from_v3(zarr_json: &[u8]) -> Result<Self, ZarrError> {
        let v: Value = serde_json::from_slice(zarr_json)?;
        Self::from_v3_value(&v)
    }

    /// Parse a v3 array from an already-parsed JSON value (used by v3 consolidated metadata).
    pub fn from_v3_value(v: &Value) -> Result<Self, ZarrError> {
        let meta = Self::from_v3_value_listed(v)?;
        meta.require_readable()?;
        Ok(meta)
    }

    /// [`Self::from_v3_value`], except that an array with an unsupported `data_type` (including
    /// extension/object-form types such as `fixed_length_utf32` or `numpy.datetime64`) or an
    /// undecodable CF `_FillValue` / `missing_value` attribute does not fail opening the whole
    /// store. The array comes back with [`ArrayMeta::unreadable`] set, and reading or selecting
    /// it returns the error `from_v3_value` would have.
    pub fn from_v3_value_listed(v: &Value) -> Result<Self, ZarrError> {
        match v.get("zarr_format").and_then(Value::as_u64) {
            Some(3) | None => {}
            Some(other) => return Err(ZarrError::UnsupportedVersion(other)),
        }
        // zarr_virtual rejects every non-empty transformer list. Handle those here
        // so optional entries can be skipped and required ones only block this array.
        let mut unreadable = None;
        let mut validation_input = std::borrow::Cow::Borrowed(v);
        if let Some(Value::Array(entries)) = v.get("storage_transformers")
            && !entries.is_empty()
        {
            for (index, entry) in entries.iter().enumerate() {
                let invalid = |reason: &str| ZarrError::BadField {
                    field: "storage_transformers",
                    detail: format!("entry {index}: {reason}"),
                };
                let object = entry
                    .as_object()
                    .ok_or_else(|| invalid("expected an object"))?;
                let name = object
                    .get("name")
                    .and_then(Value::as_str)
                    .filter(|name| !name.is_empty())
                    .ok_or_else(|| invalid("expected a non-empty string name"))?;
                if object.get("configuration").is_some_and(|v| !v.is_object()) {
                    return Err(invalid("expected an object configuration"));
                }
                match object.get("must_understand") {
                    Some(Value::Bool(false)) => continue,
                    Some(Value::Bool(true)) | None => {}
                    Some(_) => return Err(invalid("expected a boolean must_understand")),
                }
                note_unreadable(&mut unreadable, || {
                    UnreadableArray::unsupported_operation(
                        "storage_transformers",
                        format!("unsupported storage_transformers entry {name:?}"),
                    )
                });
            }
            validation_input.to_mut()["storage_transformers"] = Value::Array(Vec::new());
        }
        if let Err(err) = zarr_virtual::validate_v3_array(&validation_input) {
            let msg = err.to_string();
            let listable_unsupported = err.kind() == zarr_virtual::ErrorKind::Unsupported
                && (msg.contains("unsupported chunk_grid:")
                    || msg.contains("unsupported chunk_key_encoding:"));
            if !listable_unsupported {
                return Err(map_v3_validation_error(err));
            }
            // `validate_v3_array` already validated zarr_format, node_type, unknown extensions,
            // storage_transformers, shape, and data_type before stopping at chunk_grid /
            // chunk_key_encoding; still enforce mandatory fill_value presence here.
            if v.get("fill_value").is_none() {
                return Err(ZarrError::MissingField {
                    field: "fill_value",
                });
            }
        }
        let shape = u64_vec(v, "shape")?;
        let dtype_val = v
            .get("data_type")
            .ok_or(ZarrError::MissingField { field: "data_type" })?;
        let (dtype, string_dtype) = match dtype_val {
            Value::String(raw_dtype) => {
                if raw_dtype == "string" {
                    (SampleType::Uint8, Some(StringDtype::VlenUtf8))
                } else {
                    match parse_v3_dtype(raw_dtype) {
                        Ok(dt) => (dt, None),
                        Err(ZarrError::UnsupportedSampleType(name)) => {
                            note_unreadable(&mut unreadable, || {
                                UnreadableArray::unsupported_dtype("data_type", name)
                            });
                            (SampleType::Uint8, None)
                        }
                        Err(other) => return Err(other),
                    }
                }
            }
            Value::Object(obj) => {
                let name =
                    obj.get("name")
                        .and_then(Value::as_str)
                        .ok_or(ZarrError::MissingField {
                            field: "data_type.name",
                        })?;
                note_unreadable(&mut unreadable, || {
                    UnreadableArray::unsupported_dtype("data_type", name.to_string())
                });
                (SampleType::Uint8, None)
            }
            other => {
                return Err(ZarrError::BadField {
                    field: "data_type",
                    detail: format!("expected data_type string or extension object, got {other}"),
                });
            }
        };

        let grid = v.get("chunk_grid").ok_or(ZarrError::MissingField {
            field: "chunk_grid",
        })?;
        let chunk_grid_name = match grid.get("name") {
            None => {
                return Err(ZarrError::MissingField {
                    field: "chunk_grid.name",
                });
            }
            Some(Value::String(s)) => s.as_str(),
            Some(other) => {
                return Err(ZarrError::BadField {
                    field: "chunk_grid.name",
                    detail: format!("expected chunk_grid.name string, got {other}"),
                });
            }
        };
        let chunk_shape = if chunk_grid_name == "regular" {
            let cs = grid
                .get("configuration")
                .map(|c| u64_vec(c, "chunk_shape"))
                .transpose()?
                .ok_or(ZarrError::MissingField {
                    field: "chunk_grid.configuration.chunk_shape",
                })?;
            validate_shape_and_chunks(&shape, &cs)?;
            cs
        } else {
            note_unreadable(&mut unreadable, || {
                UnreadableArray::unsupported_operation(
                    "chunk_grid.name",
                    format!(
                        "unsupported chunk_grid {chunk_grid_name:?} (only \"regular\" is supported)"
                    ),
                )
            });
            grid.get("configuration")
                .and_then(|c| u64_vec(c, "chunk_shape").ok())
                .filter(|cs| cs.len() == shape.len() && cs.iter().all(|&d| d > 0))
                .unwrap_or_else(|| shape.iter().map(|&d| d.max(1)).collect())
        };

        let mut codecs = Vec::new();
        if let Some(list) = v.get("codecs").and_then(Value::as_array) {
            for c in list {
                codecs.push(CodecSpec::from_v3(c)?);
            }
        }
        // v3 states byte order in the `bytes` codec rather than in the dtype.
        let endianness = v3_endianness(&codecs)?;

        let chunk_key = match v.get("chunk_key_encoding") {
            None | Some(Value::Null) => ChunkKeyEncoding::Default { separator: '/' },
            Some(Value::String(name)) => match name.as_str() {
                "v2" => ChunkKeyEncoding::V2 { separator: '.' },
                "default" => ChunkKeyEncoding::Default { separator: '/' },
                other => {
                    note_unreadable(&mut unreadable, || {
                        UnreadableArray::unsupported_operation(
                            "chunk_key_encoding.name",
                            format!(
                                "unsupported chunk_key_encoding {other:?} (supported: \"default\", \"v2\")"
                            ),
                        )
                    });
                    ChunkKeyEncoding::Default { separator: '/' }
                }
            },
            Some(enc) => {
                let name = match enc.get("name") {
                    None => {
                        return Err(ZarrError::MissingField {
                            field: "chunk_key_encoding.name",
                        });
                    }
                    Some(Value::String(s)) => s.as_str(),
                    Some(other) => {
                        return Err(ZarrError::BadField {
                            field: "chunk_key_encoding.name",
                            detail: format!("expected chunk_key_encoding.name string, got {other}"),
                        });
                    }
                };
                match name {
                    "v2" => ChunkKeyEncoding::V2 {
                        separator: parse_v3_separator(enc, '.')?,
                    },
                    "default" => ChunkKeyEncoding::Default {
                        separator: parse_v3_separator(enc, '/')?,
                    },
                    other => {
                        note_unreadable(&mut unreadable, || {
                            UnreadableArray::unsupported_operation(
                                "chunk_key_encoding.name",
                                format!(
                                    "unsupported chunk_key_encoding {other:?} (supported: \"default\", \"v2\")"
                                ),
                            )
                        });
                        ChunkKeyEncoding::Default { separator: '/' }
                    }
                }
            }
        };

        let dimension_names = match v.get("dimension_names") {
            None | Some(Value::Null) => None,
            Some(Value::Array(a)) => {
                if a.len() != shape.len() {
                    return Err(ZarrError::BadField {
                        field: "dimension_names",
                        detail: format!(
                            "dimension_names length {} does not match array rank {}",
                            a.len(),
                            shape.len()
                        ),
                    });
                }
                let mut names = Vec::with_capacity(a.len());
                for item in a {
                    match item {
                        Value::Null => names.push(None),
                        Value::String(s) => names.push(Some(s.clone())),
                        other => {
                            return Err(ZarrError::BadField {
                                field: "dimension_names",
                                detail: format!(
                                    "expected string or null in dimension_names, got {other}"
                                ),
                            });
                        }
                    }
                }
                Some(names)
            }
            Some(other) => {
                return Err(ZarrError::BadField {
                    field: "dimension_names",
                    detail: format!("expected array or null for dimension_names, got {other}"),
                });
            }
        };

        let attributes = v.get("attributes").map(object_map).unwrap_or_default();
        let dimension_names =
            dimension_names.or_else(|| parse_v3_legacy_array_dimensions(&attributes, shape.len()));
        ArrayMeta {
            version: ZarrVersion::V3,
            shape,
            chunk_shape,
            dtype,
            string_dtype,
            endianness,
            fill_value: None,
            fill_value_typed: None,
            codecs,
            chunk_key,
            dimension_names,
            attributes,
            unreadable,
            cf_unsigned: false,
            stage_plan: None,
        }
        .finalize_cf(v.get("fill_value"))
    }

    /// Convert an already-parsed Zarr v3 [`zarr_virtual::ArrayMeta`] without re-parsing JSON.
    pub(crate) fn from_zv_v3(meta: &zarr_virtual::ArrayMeta) -> Result<Self, ZarrError> {
        let shape = meta.shape.clone();
        let chunk_shape = meta.chunk_shape.clone();
        validate_shape_and_chunks(&shape, &chunk_shape)?;

        let mut unreadable = None;
        let (dtype, string_dtype) = if meta.data_type == "string" {
            (SampleType::Uint8, Some(StringDtype::VlenUtf8))
        } else {
            match parse_v3_dtype(&meta.data_type) {
                Ok(dt) => (dt, None),
                Err(ZarrError::UnsupportedSampleType(name)) => {
                    note_unreadable(&mut unreadable, || {
                        UnreadableArray::unsupported_dtype("data_type", name)
                    });
                    (SampleType::Uint8, None)
                }
                Err(other) => return Err(other),
            }
        };

        let codecs: Vec<CodecSpec> = meta
            .codecs
            .iter()
            .map(|c| CodecSpec {
                name: c.name.clone(),
                configuration: c.configuration.clone(),
            })
            .collect();
        let endianness = v3_endianness(&codecs)?;

        let chunk_key = match meta.chunk_key {
            zarr_virtual::ChunkKeyEncoding::V2 { separator } => ChunkKeyEncoding::V2 { separator },
            zarr_virtual::ChunkKeyEncoding::Default { separator } => {
                ChunkKeyEncoding::Default { separator }
            }
            _ => {
                return Err(ZarrError::UnsupportedOperation {
                    detail: "unsupported chunk_key_encoding".into(),
                });
            }
        };

        let attributes = meta.attributes.clone();
        let dimension_names = meta
            .dimension_names
            .clone()
            .or_else(|| parse_v3_legacy_array_dimensions(&attributes, shape.len()));

        ArrayMeta {
            version: ZarrVersion::V3,
            shape,
            chunk_shape,
            dtype,
            string_dtype,
            endianness,
            fill_value: None,
            fill_value_typed: None,
            codecs,
            chunk_key,
            dimension_names,
            attributes,
            unreadable,
            cf_unsigned: false,
            stage_plan: None,
        }
        .finalize_cf(meta.fill_value.as_ref())
    }

    fn finalize_cf(mut self, raw_fill_value: Option<&Value>) -> Result<Self, ZarrError> {
        if self.unsupported_dtype().is_none() {
            let cf_u = parse_cf_unsigned(&self.attributes)?;
            let (dt, unsigned) = apply_cf_unsigned(self.dtype, self.string_dtype.as_ref(), cf_u)?;
            self.dtype = dt;
            self.cf_unsigned = unsigned;
            if let Some(dtype) = &self.string_dtype {
                if let Some(raw) = raw_fill_value.filter(|v| !v.is_null()) {
                    self.fill_value_typed =
                        Some(crate::fill::decode_string_fill_value(dtype, raw).map_err(
                            |detail| ZarrError::BadField {
                                field: "fill_value",
                                detail,
                            },
                        )?);
                }
            } else {
                if let Err(why) =
                    validate_cf_fill_attrs(&self.attributes, self.dtype, self.endianness)
                {
                    note_unreadable(&mut self.unreadable, || why);
                }
                if let Some(fv) = raw_fill_value {
                    self.fill_value_typed = decode_storage_fill_value(
                        fv,
                        self.dtype,
                        self.endianness,
                        self.cf_unsigned,
                    )
                    .map_err(|detail| ZarrError::BadField {
                        field: "fill_value",
                        detail,
                    })?;
                    self.fill_value = self
                        .fill_value_typed
                        .as_ref()
                        .and_then(StorageFillValue::as_scalar_f64);
                }
            }
        }
        if self.unreadable.is_none() && !self.is_string() {
            // Preserve listing of arrays with unsupported codecs or malformed
            // shards. Their specific errors are reported when selected for reading.
            match crate::codecs::StagePlan::for_array(&self, "") {
                Ok(plan) => self.stage_plan = Some(plan),
                Err(
                    e @ ZarrError::BadField {
                        field: "codecs[].configuration.endian",
                        ..
                    },
                ) => return Err(e),
                Err(_) => {}
            }
        }
        Ok(self)
    }

    /// True when the array declares a storage `fill_value` (scalar, complex or string).
    #[inline]
    pub fn has_fill_value(&self) -> bool {
        self.fill_value_typed.is_some() || self.fill_value.is_some()
    }

    // The v2 spec leaves null-fill holes undefined. Match zarr-python 3 by
    // supplying numeric zero without declaring it as a CF nodata sentinel.
    pub(crate) fn can_fill_missing_chunk(&self) -> bool {
        self.has_fill_value() || (self.version == ZarrVersion::V2 && !self.is_string())
    }

    /// Decoded storage fill label for missing string coordinate chunks.
    pub fn storage_fill_string(&self) -> Option<&str> {
        match &self.fill_value_typed {
            Some(StorageFillValue::String(label)) => Some(label),
            _ => None,
        }
    }

    /// Complex `(re, im)` storage `fill_value`, falling back to `(fill_value, 0.0)` for manually
    /// constructed [`ArrayMeta`] fixtures.
    #[inline]
    pub fn storage_fill_complex(&self) -> Option<(f64, f64)> {
        self.fill_value_typed
            .as_ref()
            .filter(|v| !matches!(v, StorageFillValue::String(_)))
            .map(StorageFillValue::as_complex)
            .or_else(|| self.fill_value.map(|re| (re, 0.0)))
    }

    /// Exact signed 64-bit storage `fill_value` (preserving values with `|v| >= 2^53`), falling
    /// back to `fill_value` for manually constructed [`ArrayMeta`] fixtures.
    #[inline]
    pub fn storage_fill_i64(&self) -> Option<i64> {
        self.fill_value_typed
            .as_ref()
            .and_then(StorageFillValue::as_i64)
            .or_else(|| {
                self.fill_value
                    .and_then(cogzilla_raster::exact_i64_from_f64)
            })
    }

    /// Exact unsigned 64-bit storage `fill_value` (preserving values `>= 2^53` up to `u64::MAX`),
    /// falling back to `fill_value` for manually constructed [`ArrayMeta`] fixtures.
    #[inline]
    pub fn storage_fill_u64(&self) -> Option<u64> {
        self.fill_value_typed
            .as_ref()
            .and_then(StorageFillValue::as_u64)
            .or_else(|| {
                self.fill_value
                    .and_then(cogzilla_raster::exact_u64_from_f64)
            })
    }

    /// Number of chunks along each dimension, rounding up: the last chunk of a dimension may hang
    /// off the end of the array and is truncated when read.
    pub fn chunks_per_dim(&self) -> Vec<u64> {
        self.shape
            .iter()
            .zip(&self.chunk_shape)
            .map(|(&n, &c)| if c == 0 { 0 } else { n.div_ceil(c) })
            .collect()
    }

    /// Checked total number of chunks the array would have if every one were written, returning
    /// `None` if the product overflows `u64`.
    pub fn checked_chunk_count(&self) -> Option<u64> {
        let dims = self.chunks_per_dim();
        if dims.contains(&0) {
            return Some(0);
        }
        dims.into_iter().try_fold(1u64, u64::checked_mul)
    }

    /// Total number of chunks the array would have if every one were written, saturating at
    /// `u64::MAX` on overflow.
    ///
    /// This value is informational only; allocation and traversal paths must use
    /// [`Self::checked_chunk_count`] or bounded windows and never trust a saturated count as
    /// tractable.
    pub fn chunk_count(&self) -> u64 {
        self.checked_chunk_count().unwrap_or(u64::MAX)
    }

    /// The store key for one chunk, relative to the array prefix.
    pub fn chunk_key(&self, index: &[u64]) -> String {
        self.chunk_key.key(index)
    }

    /// Rank of the array. cogzilla renders 2D and N-D (>= 2) arrays; anything < 2 is refused.
    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    /// True if this array stores strings rather than numeric raster samples.
    pub fn is_string(&self) -> bool {
        self.string_dtype.is_some()
    }

    /// Numeric sample type for renderable data / numeric coordinate arrays; rejects string arrays
    /// and arrays with an unreadable data type.
    pub fn numeric_dtype(&self) -> Result<SampleType, ZarrError> {
        self.require_readable()?;
        if self.string_dtype.is_some() {
            return Err(ZarrError::UnsupportedSampleType(self.dtype_label()));
        }
        Ok(self.dtype)
    }

    /// Underlying wire sample type before CF `_Unsigned` bit-reinterpretation, used by codec
    /// pipelines (`pcodec`, `delta`, `astype`, etc.) that decode the stored representation.
    pub fn stored_dtype(&self) -> Result<SampleType, ZarrError> {
        let dt = self.numeric_dtype()?;
        if !self.cf_unsigned {
            return Ok(dt);
        }
        Ok(match dt {
            SampleType::Uint8 => SampleType::Int8,
            SampleType::Uint16 => SampleType::Int16,
            SampleType::Uint32 => SampleType::Int32,
            SampleType::Uint64 => SampleType::Int64,
            other => other,
        })
    }

    fn unsupported_dtype(&self) -> Option<&str> {
        match &self.unreadable.as_deref()?.cause {
            UnreadableCause::UnsupportedDtype(name) => Some(name),
            _ => None,
        }
    }

    /// Human-readable dtype string (preserves `"|S8"`, `"<U12"`, `"string"` on string arrays,
    /// and the unsupported dtype name on unreadable arrays).
    pub fn dtype_label(&self) -> String {
        if let Some(dtype_name) = self.unsupported_dtype() {
            return dtype_name.to_string();
        }
        match &self.string_dtype {
            Some(sd) => sd.label(),
            None => self.dtype.numpy_name().to_string(),
        }
    }

    /// Check the rank before any work is done, so the refusal is cheap and explicit.
    pub fn require_renderable_rank(&self) -> Result<(), ZarrError> {
        let r = self.rank();
        if r >= 2 {
            Ok(())
        } else {
            Err(ZarrError::UnsupportedRank(r))
        }
    }

    /// Primary effective nodata value for written samples.
    ///
    /// Resolution order depends on the Zarr format version:
    /// - **Zarr v2**: CF `_FillValue` attribute, then the first CF `missing_value` attribute,
    ///   then `.zarray`'s storage `fill_value` (in v2, xarray stores CF `_FillValue` in
    ///   `.zarray`'s `fill_value`).
    /// - **Zarr v3**: CF `_FillValue` attribute, then the first CF `missing_value` attribute.
    ///   The mandatory `zarr.json` storage `fill_value` (which `zarr-python` defaults to `0` for
    ///   integers) is **not** treated as nodata unless declared via a CF attribute; it supplies
    ///   valid fill samples for unwritten/absent chunks (and missing inner chunks in a shard)
    ///   unless masked by CF `_FillValue`/`missing_value`, `valid_range`, a request nodata
    ///   override, or `NaN`. Non-finite float samples (`NaN`) are still naturally masked as
    ///   invalid during rendering, statistics, and point sampling regardless of this return value.
    ///
    #[inline]
    fn reinterpret_cf_f64(&self, v: f64) -> f64 {
        if self.cf_unsigned {
            reinterpret_unsigned_f64(v, self.dtype)
        } else {
            v
        }
    }

    fn collect_nodata<T>(
        &self,
        storage_fallback: Option<T>,
        decode_one: impl Fn(&Value) -> Option<T>,
        decode_list: impl Fn(&Value) -> Vec<T>,
        push_unique: impl Fn(&mut Vec<T>, T),
    ) -> Vec<T> {
        let mut out = Vec::new();
        if let Some(v) = self
            .attributes
            .get("_FillValue")
            .and_then(&decode_one)
            .or(storage_fallback)
        {
            push_unique(&mut out, v);
        }
        if let Some(mv) = self.attributes.get("missing_value") {
            for v in decode_list(mv) {
                push_unique(&mut out, v);
            }
        }
        out
    }

    /// When CF `_Unsigned = "true"` reinterpreted a signed integer dtype as unsigned, negative
    /// sentinel values are bit-reinterpreted to the unsigned type of the same width.
    /// Complex sentinels are available through [`Self::complex_nodata_values`].
    pub fn effective_nodata(&self) -> Option<f64> {
        if self.dtype.is_complex() {
            return None;
        }
        let storage_fallback = matches!(self.version, ZarrVersion::V2)
            .then_some(self.fill_value)
            .flatten();
        self.attributes
            .get("_FillValue")
            .and_then(|v| {
                decode_cf_fill_attr(v, self.dtype, self.endianness)
                    .ok()
                    .flatten()
            })
            .map(|v| self.reinterpret_cf_f64(v))
            .or_else(|| {
                self.attributes
                    .get("missing_value")
                    .and_then(|v| decode_fill_values_list(v, self.dtype, self.endianness).ok())
                    .and_then(|list| list.into_iter().next())
                    .map(|v| self.reinterpret_cf_f64(v))
            })
            .or(storage_fallback)
    }

    /// All nodata sentinel values that mask written pixels in this array.
    ///
    /// - **Zarr v2**: CF `_FillValue` (or `.zarray`'s storage `fill_value` when `_FillValue` is
    ///   absent) **plus** every value declared in CF `missing_value` (scalar or JSON array).
    /// - **Zarr v3**: CF `_FillValue` (when present) **plus** every value declared in CF
    ///   `missing_value` (scalar or JSON array). `zarr.json`'s storage `fill_value` is **not**
    ///   included because in Zarr v3 it is mandatory and only defines unwritten/absent chunk
    ///   materialization (see [`Self::effective_nodata`]).
    ///
    /// Values are deduplicated and bit-reinterpreted under `_Unsigned = "true"` when applicable.
    /// Complex arrays expose their sentinels through [`Self::complex_nodata_values`].
    pub fn nodata_values(&self) -> Vec<f64> {
        if self.dtype.is_complex() {
            return Vec::new();
        }
        let storage_fallback = matches!(self.version, ZarrVersion::V2)
            .then_some(self.fill_value)
            .flatten();
        self.collect_nodata(
            storage_fallback,
            |v| {
                decode_cf_fill_attr(v, self.dtype, self.endianness)
                    .ok()
                    .flatten()
                    .map(|x| self.reinterpret_cf_f64(x))
            },
            |v| {
                decode_fill_values_list(v, self.dtype, self.endianness)
                    .unwrap_or_default()
                    .into_iter()
                    .map(|x| self.reinterpret_cf_f64(x))
                    .collect()
            },
            push_unique_f64,
        )
    }

    /// All complex `(re, im)` nodata sentinel values that mask written pixels in a complex array.
    ///
    /// - **Zarr v2**: CF `_FillValue` (or `.zarray`'s storage `fill_value` when `_FillValue` is
    ///   absent) **plus** every complex value declared in CF `missing_value`.
    /// - **Zarr v3**: CF `_FillValue` (when present) **plus** every complex value declared in CF
    ///   `missing_value`. `zarr.json`'s storage `fill_value` is **not** included unless also
    ///   declared via a CF attribute.
    ///
    /// Returns an empty list for non-complex dtypes.
    pub fn complex_nodata_values(&self) -> Vec<(f64, f64)> {
        if !is_complex_dtype(self.dtype) {
            return Vec::new();
        }
        let storage_fallback = matches!(self.version, ZarrVersion::V2)
            .then(|| self.storage_fill_complex())
            .flatten();
        self.collect_nodata(
            storage_fallback,
            |v| {
                decode_complex_fill_value(v, self.dtype, self.endianness)
                    .ok()
                    .flatten()
            },
            |v| decode_complex_fill_values_list(v, self.dtype, self.endianness).unwrap_or_default(),
            push_unique_complex,
        )
    }

    /// CF `scale_factor` and `add_offset` in `f64` precision if either is non-identity.
    pub fn scale_offset_f64(&self) -> Option<(f64, f64)> {
        let scale = cf_scalar_f64(self.attributes.get("scale_factor")).unwrap_or(1.0);
        let offset = cf_scalar_f64(self.attributes.get("add_offset")).unwrap_or(0.0);
        if scale != 1.0 || offset != 0.0 {
            Some((scale, offset))
        } else {
            None
        }
    }

    /// CF `scale_factor` and `add_offset` if either is non-identity.
    pub fn scale_offset(&self) -> Option<(f32, f32)> {
        let scale = cf_scalar_f64(self.attributes.get("scale_factor")).unwrap_or(1.0) as f32;
        let offset = cf_scalar_f64(self.attributes.get("add_offset")).unwrap_or(0.0) as f32;
        if scale != 1.0 || offset != 0.0 {
            Some((scale, offset))
        } else {
            None
        }
    }
}

#[derive(PartialEq, PartialOrd)]
enum CodecKind {
    ArrayToArray,
    ArrayToBytes,
    ByteToByte,
}

impl CodecSpec {
    fn kind(&self) -> CodecKind {
        match crate::codecs::canonical_codec_name(&self.name) {
            "transpose" | "fixedscaleoffset" | "delta" | "astype" | "quantize" | "bitround" => {
                CodecKind::ArrayToArray
            }
            "bytes" | "pcodec" | "vlen-utf8" | "sharding_indexed" => CodecKind::ArrayToBytes,
            _ => CodecKind::ByteToByte,
        }
    }
}

/// In encode order, only the serializer changes the representation from array to bytes.
pub(crate) fn validate_v3_codec_order(
    codecs: &[CodecSpec],
    chunk_key: &str,
) -> Result<(), ZarrError> {
    let mut serialized = false;
    for codec in codecs {
        match codec.kind() {
            CodecKind::ArrayToArray if !serialized => {}
            CodecKind::ArrayToBytes if !serialized => serialized = true,
            CodecKind::ByteToByte if serialized => {}
            _ => return Err(ZarrError::Codec {
                codec: codec.name.clone(),
                chunk_key: chunk_key.into(),
                detail: "invalid v3 codec order: expected array filters, exactly one array-to-bytes codec, then byte filters".into(),
            }),
        }
    }
    if !serialized {
        return Err(ZarrError::Codec {
            codec: "codecs".into(),
            chunk_key: chunk_key.into(),
            detail: "missing v3 array-to-bytes codec".into(),
        });
    }
    Ok(())
}

type ParsedV2Codecs = (Vec<CodecSpec>, Option<usize>, Option<Box<UnreadableArray>>);

/// The v2 `filters` then `compressor` as one chain, the index at which the `bytes` codec belongs
/// (`None` when an array-to-bytes codec is already there), and the first reason the chain cannot
/// be converted, if any. With a reason, the chain is still returned in full for listing.
fn parse_v2_codecs(v: &Value) -> Result<ParsedV2Codecs, ZarrError> {
    let filters = match v.get("filters") {
        None | Some(Value::Null) => &[][..],
        Some(Value::Array(filters)) => filters.as_slice(),
        Some(value) => {
            return Err(ZarrError::BadField {
                field: "filters",
                detail: format!("expected null or an array, got {value}"),
            });
        }
    };
    let compressor = v
        .get("compressor")
        .filter(|value| !value.is_null())
        .map(|value| ("compressor.id", value));
    let mut codecs = Vec::new();
    let mut bytes_index = Some(0);
    let mut last_kind = CodecKind::ArrayToArray;
    let mut unreadable = None;
    for (field, value) in filters
        .iter()
        .map(|value| ("filters[].id", value))
        .chain(compressor)
    {
        let codec = match CodecSpec::from_v2(value, field)? {
            Ok(codec) => codec,
            Err((codec, why)) => {
                note_unreadable(&mut unreadable, || why);
                codecs.push(codec);
                continue;
            }
        };
        let kind = codec.kind();
        if kind < last_kind || (kind == last_kind && kind == CodecKind::ArrayToBytes) {
            note_unreadable(&mut unreadable, || {
                UnreadableArray::bad_field(field, format!("codec {:?} is out of order", codec.name))
            });
        }
        match kind {
            CodecKind::ArrayToArray => bytes_index = Some(codecs.len() + 1),
            CodecKind::ArrayToBytes => bytes_index = None,
            CodecKind::ByteToByte => {}
        }
        last_kind = kind;
        codecs.push(codec);
    }
    Ok((codecs, bytes_index, unreadable))
}

fn u64_vec(v: &Value, field: &'static str) -> Result<Vec<u64>, ZarrError> {
    let arr = v
        .get(field)
        .and_then(Value::as_array)
        .ok_or(ZarrError::MissingField { field })?;
    if arr.len() > 16 {
        return Err(ZarrError::BadField {
            field,
            detail: format!("dimension count {} exceeds sanity limit 16", arr.len()),
        });
    }
    arr.iter()
        .map(|x| {
            x.as_u64().ok_or(ZarrError::BadField {
                field,
                detail: format!("{x} is not a non-negative integer"),
            })
        })
        .collect()
}

fn validate_shape_and_chunks(shape: &[u64], chunk_shape: &[u64]) -> Result<(), ZarrError> {
    if shape.len() != chunk_shape.len() {
        return Err(ZarrError::BadField {
            field: "chunks",
            detail: format!(
                "chunk_shape rank {} != array shape rank {}",
                chunk_shape.len(),
                shape.len()
            ),
        });
    }
    for (ax, (&s, &c)) in shape.iter().zip(chunk_shape).enumerate() {
        if s > 0 && c == 0 {
            return Err(ZarrError::BadField {
                field: "chunks",
                detail: format!("chunk dimension {ax} is 0 for non-empty axis of size {s}"),
            });
        }
    }
    Ok(())
}

pub(super) fn object_map(v: &Value) -> BTreeMap<String, Value> {
    v.as_object()
        .map(|m| m.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
        .unwrap_or_default()
}

fn map_v3_validation_error(err: zarr_virtual::Error) -> ZarrError {
    let detail = err.to_string();
    if err.kind() == zarr_virtual::ErrorKind::InvalidMetadata {
        if detail.contains("field dimension_names:") {
            return ZarrError::BadField {
                field: "dimension_names",
                detail,
            };
        }
        if detail.contains("field chunk_key_encoding: separator") {
            return ZarrError::BadField {
                field: "chunk_key_encoding.configuration.separator",
                detail,
            };
        }
        if detail.contains("required field fill_value is missing") {
            return ZarrError::MissingField {
                field: "fill_value",
            };
        }
        return ZarrError::BadField {
            field: "zarr.json",
            detail,
        };
    }
    ZarrError::from(err)
}

/// Parse and validate `chunk_key_encoding.configuration.separator` for Zarr v3 `"default"` and
/// `"v2"` encodings. Only exact `"/"` and `"."` are permitted per the Zarr v3 specification.
fn parse_v3_separator(enc: &Value, default: char) -> Result<char, ZarrError> {
    let Some(cfg) = enc.get("configuration") else {
        return Ok(default);
    };
    if cfg.is_null() {
        return Ok(default);
    }
    let Some(obj) = cfg.as_object() else {
        return Err(ZarrError::BadField {
            field: "chunk_key_encoding.configuration",
            detail: format!("expected object for chunk_key_encoding.configuration, got {cfg}"),
        });
    };
    let Some(sep_val) = obj.get("separator") else {
        return Ok(default);
    };
    match sep_val {
        Value::String(s) if s == "/" => Ok('/'),
        Value::String(s) if s == "." => Ok('.'),
        other => Err(ZarrError::BadField {
            field: "chunk_key_encoding.configuration.separator",
            detail: format!("expected \"/\" or \".\", got {other}"),
        }),
    }
}

// Read the declared order for CF fill decoding. The stage plan checks whether
// the wire type requires an explicit order, including after dtype changes.
fn v3_endianness(codecs: &[CodecSpec]) -> Result<Endianness, ZarrError> {
    codecs
        .iter()
        .find(|c| c.name == "bytes")
        .map(|c| parse_bytes_codec_endian(&c.configuration, false, "codecs[].configuration.endian"))
        .unwrap_or(Ok(Endianness::Little))
}

/// Parse and validate the `"endian"` field of a Zarr v3 `bytes` codec configuration.
///
/// When `require_endian` is true (multi-byte dtypes, including the `uint64` shard index), an
/// explicit `"little"` or `"big"` string is required; missing or `null` `"endian"` is rejected.
/// When `require_endian` is false (1-byte dtypes like `uint8`/`int8`/`bool`), omitted `"endian"`
/// defaults to [`Endianness::Little`], while explicit `null` or any string other than `"little"`
/// or `"big"` is rejected with [`ZarrError::BadField`].
pub(crate) fn parse_bytes_codec_endian(
    cfg: &Value,
    require_endian: bool,
    field: &'static str,
) -> Result<Endianness, ZarrError> {
    match cfg.get("endian") {
        Some(Value::String(s)) if s == "little" => Ok(Endianness::Little),
        Some(Value::String(s)) if s == "big" => Ok(Endianness::Big),
        None if !require_endian => Ok(Endianness::Little),
        None => Err(ZarrError::BadField {
            field,
            detail: "missing required \"endian\" (\"little\" or \"big\") for multi-byte data type"
                .into(),
        }),
        Some(other) => Err(ZarrError::BadField {
            field,
            detail: format!("expected \"little\" or \"big\", got {other}"),
        }),
    }
}

/// Parse xarray's legacy `attributes["_ARRAY_DIMENSIONS"]` hint for Zarr v3 arrays whose
/// top-level `dimension_names` field is omitted or `null`.
///
/// Only accepts a non-empty, rank-matched array of distinct, non-empty strings; any malformed
/// hint (non-string elements, empty strings, duplicates, wrong rank, or rank-0) is ignored in
/// full so a corrupt attribute can never silently re-bind or transpose spatial axes.
fn parse_v3_legacy_array_dimensions(
    attributes: &BTreeMap<String, Value>,
    rank: usize,
) -> Option<Vec<Option<String>>> {
    if rank == 0 {
        return None;
    }
    let arr = attributes.get("_ARRAY_DIMENSIONS")?.as_array()?;
    if arr.len() != rank {
        return None;
    }
    let mut out = Vec::with_capacity(rank);
    let mut seen = std::collections::HashSet::with_capacity(rank);
    for item in arr {
        let s = item.as_str()?;
        if s.is_empty() || !seen.insert(s) {
            return None;
        }
        out.push(Some(s.to_string()));
    }
    Some(out)
}
