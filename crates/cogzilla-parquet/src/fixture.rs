//! Declarative Apache Parquet file builder for test fixtures.
//!
//! Gated behind `#[cfg(any(test, feature = "test-util"))]` so production builds
//! incur zero extra code size. Covers nested schemas (`STRUCT`, `MAP`, `bbox`),
//! multi-row-group padding and byte-range reporting, per-chunk statistics overrides
//! (legacy v1, v2, NaN count, or omitted), `ColumnOrder` control, `DataPageV2`
//! RLE-dictionary pages, and raw pre-encoded chunk passthrough.

use std::collections::BTreeMap;

use crate::ParquetError;
use crate::compact::{CompactType, CompactWriter};
use crate::metadata::{
    ColumnOrder, CompressionCodec, Encoding, LogicalType, PARQUET_MAGIC, PhysicalType, Repetition,
    TimeUnit,
};
use crate::writer::{
    WriteColumnData, compress_page, encode_scalar_chunk_for_fixture, wrap_data_page_v1,
};

/// Result of [`Fixture::finish`]: `(parquet_file_bytes, row_group_byte_spans)`.
///
/// Each span `(start, end)` is a half-open byte range covering that row group's
/// encoded column chunks (excluding inter-row-group and pre-footer padding).
pub type FixtureOutput = (Vec<u8>, Vec<(usize, usize)>);

/// Declarative Parquet schema node (either a leaf column or a nested group).
#[derive(Debug, Clone)]
pub struct Node {
    name: String,
    repetition: Repetition,
    kind: NodeKind,
    logical_type: Option<LogicalType>,
    converted_type: Option<i32>,
    type_length: Option<i32>,
}

#[derive(Debug, Clone)]
enum NodeKind {
    Leaf(PhysicalType),
    Group(Vec<Node>),
}

impl Node {
    /// Create a leaf column schema element.
    pub fn leaf(
        name: impl Into<String>,
        repetition: Repetition,
        physical_type: PhysicalType,
    ) -> Self {
        Self {
            name: name.into(),
            repetition,
            kind: NodeKind::Leaf(physical_type),
            logical_type: None,
            converted_type: None,
            type_length: None,
        }
    }

    /// Create a nested group schema element whose `num_children` is derived from `children.len()`.
    pub fn group(
        name: impl Into<String>,
        repetition: Repetition,
        children: Vec<Node>,
    ) -> Self {
        Self {
            name: name.into(),
            repetition,
            kind: NodeKind::Group(children),
            logical_type: None,
            converted_type: None,
            type_length: None,
        }
    }

    /// Attach a Parquet `LogicalType` annotation (Thrift `SchemaElement` field 10).
    pub fn logical(mut self, logical_type: LogicalType) -> Self {
        self.logical_type = Some(logical_type);
        self
    }

    /// Attach a legacy Parquet `ConvertedType` integer tag (Thrift `SchemaElement` field 6).
    pub fn converted(mut self, converted_type: i32) -> Self {
        self.converted_type = Some(converted_type);
        self
    }

    /// Set `type_length` for `FIXED_LEN_BYTE_ARRAY` leaves (Thrift `SchemaElement` field 2).
    pub fn type_length(mut self, type_length: i32) -> Self {
        self.type_length = Some(type_length);
        self
    }

    /// Standard GeoParquet v1.1 `REQUIRED` `bbox` struct (`xmin`, `ymin`, `xmax`, `ymax` as `REQUIRED DOUBLE`).
    pub fn bbox() -> Self {
        Self::group(
            "bbox",
            Repetition::Required,
            vec![
                Self::leaf("xmin", Repetition::Required, PhysicalType::Double),
                Self::leaf("ymin", Repetition::Required, PhysicalType::Double),
                Self::leaf("xmax", Repetition::Required, PhysicalType::Double),
                Self::leaf("ymax", Repetition::Required, PhysicalType::Double),
            ],
        )
    }

    /// STAC-GeoParquet `MAP`-shaped `assets` column:
    /// `OPTIONAL assets / REPEATED key_value / { REQUIRED key, OPTIONAL value / REQUIRED href }`.
    pub fn assets_map() -> Self {
        Self::group(
            "assets",
            Repetition::Optional,
            vec![Self::group(
                "key_value",
                Repetition::Repeated,
                vec![
                    Self::leaf("key", Repetition::Required, PhysicalType::ByteArray),
                    Self::group(
                        "value",
                        Repetition::Optional,
                        vec![Self::leaf(
                            "href",
                            Repetition::Required,
                            PhysicalType::ByteArray,
                        )],
                    ),
                ],
            )],
        )
    }

    /// STAC-GeoParquet `STRUCT`-shaped `assets` column where each named asset has a `REQUIRED href` leaf.
    pub fn assets_struct(asset_names: &[&str]) -> Self {
        let children = asset_names
            .iter()
            .map(|&name| {
                Self::group(
                    name,
                    Repetition::Required,
                    vec![Self::leaf(
                        "href",
                        Repetition::Required,
                        PhysicalType::ByteArray,
                    )],
                )
            })
            .collect();
        Self::group("assets", Repetition::Required, children)
    }
}

/// Per-column-chunk statistics override for [`Chunk::with_stats`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StatsOverride {
    /// Omit the Thrift `Statistics` struct completely.
    None,
    /// Compute v2 statistics automatically from the chunk values (scalar chunks only).
    Auto,
    /// Emit legacy v1 `Statistics` using deprecated fields 1 (`max`) and 2 (`min`).
    Legacy {
        /// Optional legacy `min` bytes (Thrift field 2).
        min: Option<Vec<u8>>,
        /// Optional legacy `max` bytes (Thrift field 1).
        max: Option<Vec<u8>>,
        /// Optional `null_count` (Thrift field 3).
        null_count: Option<i64>,
    },
    /// Emit v2 `Statistics` using fields 5 (`max_value`), 6 (`min_value`), 3 (`null_count`), and 9 (`nan_count`).
    V2 {
        /// Optional v2 `min_value` bytes (Thrift field 6).
        min: Option<Vec<u8>>,
        /// Optional v2 `max_value` bytes (Thrift field 5).
        max: Option<Vec<u8>>,
        /// Optional `null_count` (Thrift field 3).
        null_count: Option<i64>,
        /// Optional `nan_count` (Thrift field 9).
        nan_count: Option<i64>,
    },
}

/// Control over footer field 7 (`column_orders`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ColumnOrders {
    /// Emit `ColumnOrder::TypeDefinedOrder` for every leaf column (default).
    TypeDefined,
    /// Omit `column_orders` from `FileMetaData`.
    Omit,
    /// Emit explicit per-leaf `ColumnOrder` entries (length must match leaf count).
    Explicit(Vec<ColumnOrder>),
}

/// Pre-encoded column chunk bytes passed directly into [`Chunk::raw`].
///
/// Offsets are relative to the start of `bytes`, which must contain all page headers and payloads.
#[derive(Debug, Clone)]
pub struct RawChunk {
    /// Complete encoded page stream (headers + payloads). Compressed size is `bytes.len()`.
    pub bytes: Vec<u8>,
    /// Compression codec recorded in `ColumnMetaData`.
    pub codec: CompressionCodec,
    /// Encodings list recorded in `ColumnMetaData`.
    pub encodings: Vec<Encoding>,
    /// Number of values recorded in `ColumnMetaData.num_values`.
    pub num_values: usize,
    /// Total uncompressed size recorded in `ColumnMetaData.total_uncompressed_size`.
    pub uncompressed_size: usize,
    /// Offset of the first data page relative to `bytes[0]`.
    pub data_offset: usize,
    /// Optional offset of the dictionary page relative to `bytes[0]`.
    pub dictionary_offset: Option<usize>,
}

/// Column chunk input for one leaf in a row group.
#[derive(Debug, Clone)]
pub struct Chunk {
    kind: ChunkKind,
    stats: StatsOverride,
    codec: Option<CompressionCodec>,
}

#[derive(Debug, Clone)]
enum ChunkKind {
    Plain(WriteColumnData),
    MapStrings(Vec<Vec<String>>),
    DictV2Bytes(Vec<Vec<u8>>),
    Raw(RawChunk),
}

impl Chunk {
    /// Encode a scalar leaf as a `PLAIN` `DataPage` v1. Defaults to [`StatsOverride::Auto`].
    pub fn plain(data: WriteColumnData) -> Self {
        Self {
            kind: ChunkKind::Plain(data),
            stats: StatsOverride::Auto,
            codec: None,
        }
    }

    /// Encode four `REQUIRED DOUBLE` bbox leaf chunks (`xmin`, `ymin`, `xmax`, `ymax`).
    pub fn bbox_chunks(boxes: &[[f64; 4]]) -> [Self; 4] {
        std::array::from_fn(|axis| {
            let vals: Vec<Option<f64>> = boxes.iter().map(|b| Some(b[axis])).collect();
            Self::plain(WriteColumnData::Float64(vals))
        })
    }

    /// Encode a repeated `MAP` string leaf (one slice of strings per logical row).
    /// Defaults to [`StatsOverride::None`].
    pub fn map_strings<R, S>(rows: &[R]) -> Self
    where
        R: AsRef<[S]>,
        S: AsRef<str>,
    {
        let owned = rows
            .iter()
            .map(|r| r.as_ref().iter().map(|s| s.as_ref().to_owned()).collect())
            .collect();
        Self {
            kind: ChunkKind::MapStrings(owned),
            stats: StatsOverride::None,
            codec: None,
        }
    }

    /// Encode a `REQUIRED BYTE_ARRAY` leaf as a `PLAIN` `DictionaryPage` followed by a
    /// `DataPageV2` using `RLE_DICTIONARY`. Defaults to [`StatsOverride::None`].
    pub fn dict_v2_bytes<B: AsRef<[u8]>>(values: &[B]) -> Self {
        let owned = values.iter().map(|b| b.as_ref().to_vec()).collect();
        Self {
            kind: ChunkKind::DictV2Bytes(owned),
            stats: StatsOverride::None,
            codec: None,
        }
    }

    /// Pass pre-encoded column chunk bytes straight into the file assembler.
    /// Defaults to [`StatsOverride::None`].
    pub fn raw(raw: RawChunk) -> Self {
        Self {
            kind: ChunkKind::Raw(raw),
            stats: StatsOverride::None,
            codec: None,
        }
    }

    /// Override the statistics written to `ColumnMetaData` for this chunk.
    pub fn with_stats(mut self, stats: StatsOverride) -> Self {
        self.stats = stats;
        self
    }

    /// Override the compression codec used for this chunk (instead of [`Fixture::codec`]).
    pub fn with_codec(mut self, codec: CompressionCodec) -> Self {
        self.codec = Some(codec);
        self
    }
}

/// Multi-row-group Parquet test-fixture assembler.
#[derive(Debug, Clone)]
pub struct Fixture {
    fields: Vec<Node>,
    row_groups: Vec<(usize, Vec<Chunk>)>,
    /// Compression codec for generated chunks (default [`CompressionCodec::Uncompressed`]).
    pub codec: CompressionCodec,
    /// Footer `key_value_metadata` entries (e.g., `"geo"`).
    pub metadata: BTreeMap<String, String>,
    /// Zero-byte padding inserted between consecutive row groups (default `0`).
    pub padding_between: usize,
    /// Zero-byte padding inserted after the last row group and before `FileMetaData` (default `0`).
    pub padding_before_footer: usize,
    /// Footer `column_orders` mode (default [`ColumnOrders::TypeDefined`]).
    pub column_orders: ColumnOrders,
}

impl Fixture {
    /// Start a new fixture with top-level schema `fields`.
    pub fn new(fields: Vec<Node>) -> Self {
        Self {
            fields,
            row_groups: Vec::new(),
            codec: CompressionCodec::Uncompressed,
            metadata: BTreeMap::new(),
            padding_between: 0,
            padding_before_footer: 0,
            column_orders: ColumnOrders::TypeDefined,
        }
    }

    /// Append a row group with `num_rows` logical rows and one [`Chunk`] per schema leaf in preorder.
    pub fn push_row_group(&mut self, num_rows: usize, chunks: Vec<Chunk>) -> &mut Self {
        self.row_groups.push((num_rows, chunks));
        self
    }

    /// Serialize the fixture into a spec-compliant Parquet buffer and per-row-group byte spans.
    pub fn finish(self) -> Result<FixtureOutput, ParquetError> {
        if self.fields.is_empty() {
            return Err(ParquetError::Format(
                "fixture schema must contain at least one field".into(),
            ));
        }

        let (schema_elems, leaves) = flatten_schema(&self.fields);
        if leaves.is_empty() {
            return Err(ParquetError::Format(
                "fixture schema must contain at least one leaf column".into(),
            ));
        }

        if let ColumnOrders::Explicit(ref orders) = self.column_orders
            && orders.len() != leaves.len()
        {
            return Err(ParquetError::Format(format!(
                "explicit column_orders length {} != leaf count {}",
                orders.len(),
                leaves.len()
            )));
        }

        let mut file = Vec::from(*PARQUET_MAGIC);
        let mut rg_metas: Vec<WrittenRowGroup> = Vec::with_capacity(self.row_groups.len());
        let mut rg_spans: Vec<(usize, usize)> = Vec::with_capacity(self.row_groups.len());
        let mut total_rows = 0i64;

        for (rg_idx, (num_rows, chunks)) in self.row_groups.into_iter().enumerate() {
            if chunks.len() != leaves.len() {
                return Err(ParquetError::Format(format!(
                    "row group {rg_idx} chunk count {} != leaf count {}",
                    chunks.len(),
                    leaves.len()
                )));
            }
            if rg_idx > 0 && self.padding_between > 0 {
                file.resize(file.len() + self.padding_between, 0u8);
            }
            let rg_start = file.len();
            let mut written_chunks = Vec::with_capacity(leaves.len());
            let mut rg_uncomp_total = 0i64;

            for (leaf, chunk) in leaves.iter().zip(chunks) {
                let encoded = encode_chunk(leaf, num_rows, chunk, self.codec, &mut file)?;
                rg_uncomp_total = rg_uncomp_total.saturating_add(encoded.total_uncompressed_size);
                written_chunks.push(encoded);
            }

            let rg_end = file.len();
            rg_spans.push((rg_start, rg_end));
            let nr_i64 = i64::try_from(num_rows).map_err(|_| {
                ParquetError::Format(format!("row group {rg_idx} row count overflows i64"))
            })?;
            total_rows = total_rows.saturating_add(nr_i64);
            rg_metas.push(WrittenRowGroup {
                chunks: written_chunks,
                total_byte_size: rg_uncomp_total,
                num_rows: nr_i64,
            });
        }

        if self.padding_before_footer > 0 {
            file.resize(file.len() + self.padding_before_footer, 0u8);
        }

        let footer = encode_footer(
            &schema_elems,
            &leaves,
            &rg_metas,
            total_rows,
            &self.metadata,
            &self.column_orders,
        )?;
        let footer_len = u32::try_from(footer.len())
            .map_err(|_| ParquetError::Format("footer metadata length overflows u32".into()))?;
        file.extend_from_slice(&footer);
        file.extend_from_slice(&footer_len.to_le_bytes());
        file.extend_from_slice(PARQUET_MAGIC);

        Ok((file, rg_spans))
    }
}

struct FlatSchemaElem {
    name: String,
    physical_type: Option<PhysicalType>,
    type_length: Option<i32>,
    repetition: Option<Repetition>,
    num_children: Option<i32>,
    converted_type: Option<i32>,
    logical_type: Option<LogicalType>,
}

struct FlatLeaf {
    path: Vec<String>,
    physical_type: PhysicalType,
    type_length: Option<i32>,
    max_def_level: u16,
    max_rep_level: u16,
    /// Definition level of ancestors strictly before the first `Repeated` group
    /// (used for empty repeated collections like empty MAPs).
    empty_rep_def_level: u16,
    logical_type: Option<LogicalType>,
    converted_type: Option<i32>,
}

impl FlatLeaf {
    fn is_unsigned_int(&self) -> bool {
        matches!(
            self.logical_type,
            Some(LogicalType::Integer {
                is_signed: false,
                ..
            })
        ) || matches!(self.converted_type, Some(11..=14))
    }

    fn has_non_lexicographic_byte_order(&self) -> bool {
        matches!(
            self.logical_type,
            Some(LogicalType::Decimal { .. } | LogicalType::Float16)
        ) || self.converted_type == Some(5)
    }
}

fn flatten_schema(fields: &[Node]) -> (Vec<FlatSchemaElem>, Vec<FlatLeaf>) {
    let mut elems = Vec::new();
    let mut leaves = Vec::new();
    elems.push(FlatSchemaElem {
        name: "schema".to_string(),
        physical_type: None,
        type_length: None,
        repetition: None,
        num_children: Some(fields.len() as i32),
        converted_type: None,
        logical_type: None,
    });
    let mut path = Vec::new();
    for field in fields {
        walk_node(field, &mut path, 0, 0, None, &mut elems, &mut leaves);
    }
    (elems, leaves)
}

fn walk_node(
    node: &Node,
    path: &mut Vec<String>,
    def_level: u16,
    rep_level: u16,
    empty_rep_def: Option<u16>,
    elems: &mut Vec<FlatSchemaElem>,
    leaves: &mut Vec<FlatLeaf>,
) {
    let next_empty_rep_def = match (empty_rep_def, node.repetition) {
        (Some(d), _) => Some(d),
        (None, Repetition::Repeated) => Some(def_level),
        (None, _) => None,
    };
    let next_def = match node.repetition {
        Repetition::Required => def_level,
        Repetition::Optional | Repetition::Repeated => def_level + 1,
    };
    let next_rep = match node.repetition {
        Repetition::Repeated => rep_level + 1,
        Repetition::Required | Repetition::Optional => rep_level,
    };
    path.push(node.name.clone());

    match &node.kind {
        NodeKind::Leaf(pt) => {
            elems.push(FlatSchemaElem {
                name: node.name.clone(),
                physical_type: Some(*pt),
                type_length: node.type_length,
                repetition: Some(node.repetition),
                num_children: None,
                converted_type: node.converted_type,
                logical_type: node.logical_type,
            });
            leaves.push(FlatLeaf {
                path: path.clone(),
                physical_type: *pt,
                type_length: node.type_length,
                max_def_level: next_def,
                max_rep_level: next_rep,
                empty_rep_def_level: next_empty_rep_def.unwrap_or(0),
                logical_type: node.logical_type,
                converted_type: node.converted_type,
            });
        }
        NodeKind::Group(children) => {
            elems.push(FlatSchemaElem {
                name: node.name.clone(),
                physical_type: None,
                type_length: None,
                repetition: Some(node.repetition),
                num_children: Some(children.len() as i32),
                converted_type: node.converted_type,
                logical_type: node.logical_type,
            });
            for child in children {
                walk_node(
                    child,
                    path,
                    next_def,
                    next_rep,
                    next_empty_rep_def,
                    elems,
                    leaves,
                );
            }
        }
    }

    path.pop();
}

struct WrittenChunk {
    codec: CompressionCodec,
    encodings: Vec<Encoding>,
    num_values: i64,
    total_uncompressed_size: i64,
    total_compressed_size: i64,
    data_page_offset: i64,
    dict_page_offset: Option<i64>,
    stats: Option<RenderedStats>,
}

struct WrittenRowGroup {
    chunks: Vec<WrittenChunk>,
    total_byte_size: i64,
    num_rows: i64,
}

enum RenderedStats {
    Legacy {
        min: Option<Vec<u8>>,
        max: Option<Vec<u8>>,
        null_count: Option<i64>,
    },
    V2 {
        min: Option<Vec<u8>>,
        max: Option<Vec<u8>>,
        null_count: Option<i64>,
        nan_count: Option<i64>,
    },
}

fn resolve_stats(
    override_mode: StatsOverride,
    auto_stats: Option<RenderedStats>,
    col_path: &[String],
) -> Result<Option<RenderedStats>, ParquetError> {
    match override_mode {
        StatsOverride::None => Ok(None),
        StatsOverride::Auto => auto_stats.map(Some).ok_or_else(|| {
            ParquetError::Format(format!(
                "StatsOverride::Auto is not supported for non-scalar chunk '{}'",
                col_path.join(".")
            ))
        }),
        StatsOverride::Legacy {
            min,
            max,
            null_count,
        } => Ok(Some(RenderedStats::Legacy {
            min,
            max,
            null_count,
        })),
        StatsOverride::V2 {
            min,
            max,
            null_count,
            nan_count,
        } => Ok(Some(RenderedStats::V2 {
            min,
            max,
            null_count,
            nan_count,
        })),
    }
}

fn to_i64(val: usize, label: &str) -> Result<i64, ParquetError> {
    i64::try_from(val).map_err(|_| ParquetError::Format(format!("{label} overflows i64")))
}

fn bit_width_for(max_val: u16) -> u8 {
    if max_val == 0 {
        0
    } else {
        (u16::BITS - max_val.leading_zeros()) as u8
    }
}

/// Encode a Parquet V1 length-prefixed RLE stream for definition or repetition levels.
fn encode_rle_levels(levels: &[u8], out: &mut Vec<u8>) {
    let mut rle = Vec::new();
    let mut i = 0usize;
    while i < levels.len() {
        let v = levels[i];
        let mut run = 1usize;
        while i + run < levels.len() && levels[i + run] == v {
            run += 1;
        }
        cogzilla_codec::encode_varint_u64((run as u64) << 1, &mut rle);
        rle.push(v);
        i += run;
    }
    out.extend_from_slice(&(rle.len() as u32).to_le_bytes());
    out.extend_from_slice(&rle);
}

fn encode_chunk(
    leaf: &FlatLeaf,
    num_rows: usize,
    chunk: Chunk,
    default_codec: CompressionCodec,
    file: &mut Vec<u8>,
) -> Result<WrittenChunk, ParquetError> {
    let codec = chunk.codec.unwrap_or(default_codec);
    match chunk.kind {
        ChunkKind::Plain(data) => {
            encode_plain_chunk(leaf, num_rows, &data, chunk.stats, codec, file)
        }
        ChunkKind::MapStrings(rows) => {
            encode_map_strings_chunk(leaf, num_rows, &rows, chunk.stats, codec, file)
        }
        ChunkKind::DictV2Bytes(values) => {
            encode_dict_v2_bytes_chunk(leaf, num_rows, &values, chunk.stats, codec, file)
        }
        ChunkKind::Raw(raw) => encode_raw_chunk(leaf, raw, chunk.stats, file),
    }
}

fn validate_plain_type(leaf: &FlatLeaf, data: &WriteColumnData) -> Result<(), ParquetError> {
    let ok = matches!(
        (data, leaf.physical_type),
        (WriteColumnData::Bool(_), PhysicalType::Boolean)
            | (WriteColumnData::Int32(_), PhysicalType::Int32)
            | (WriteColumnData::Int64(_), PhysicalType::Int64)
            | (WriteColumnData::Float32(_), PhysicalType::Float)
            | (WriteColumnData::Float64(_), PhysicalType::Double)
            | (WriteColumnData::Utf8(_), PhysicalType::ByteArray)
            | (
                WriteColumnData::Binary(_),
                PhysicalType::ByteArray | PhysicalType::FixedLenByteArray
            )
    );
    if !ok {
        return Err(ParquetError::Format(format!(
            "plain chunk data does not match schema physical type {:?} for '{}'",
            leaf.physical_type,
            leaf.path.join(".")
        )));
    }
    Ok(())
}

fn encode_plain_chunk(
    leaf: &FlatLeaf,
    num_rows: usize,
    data: &WriteColumnData,
    stats_override: StatsOverride,
    codec: CompressionCodec,
    file: &mut Vec<u8>,
) -> Result<WrittenChunk, ParquetError> {
    if leaf.max_rep_level > 0 {
        return Err(ParquetError::Format(format!(
            "Chunk::plain cannot encode repeated leaf '{}'",
            leaf.path.join(".")
        )));
    }
    if data.len() != num_rows {
        return Err(ParquetError::Format(format!(
            "column '{}' length {} != row group num_rows {num_rows}",
            leaf.path.join("."),
            data.len()
        )));
    }
    validate_plain_type(leaf, data)?;

    // Fast path: top-level required/optional scalar that delegates directly to writer.rs.
    if leaf.max_def_level <= 1 && leaf.physical_type != PhysicalType::FixedLenByteArray {
        let base_off = to_i64(file.len(), "data_page_offset")?;
        let enc = encode_scalar_chunk_for_fixture(data, leaf.max_def_level == 1, codec)?;
        file.extend_from_slice(&enc.bytes);

        let (min_val, max_val) = if leaf.has_non_lexicographic_byte_order() {
            (None, None)
        } else if leaf.is_unsigned_int() {
            compute_unsigned_min_max(data)
        } else {
            (enc.min_value, enc.max_value)
        };
        let auto = RenderedStats::V2 {
            min: min_val,
            max: max_val,
            null_count: Some(enc.null_count),
            nan_count: enc.nan_count,
        };
        let stats = resolve_stats(stats_override, Some(auto), &leaf.path)?;
        return Ok(WrittenChunk {
            codec,
            encodings: vec![Encoding::Plain, Encoding::Rle],
            num_values: enc.num_values,
            total_uncompressed_size: enc.total_uncompressed_size,
            total_compressed_size: enc.total_compressed_size,
            data_page_offset: base_off,
            dict_page_offset: None,
            stats,
        });
    }

    // Nested optional scalar (max_def_level > 1) or FixedLenByteArray.
    encode_general_plain_chunk(leaf, data, stats_override, codec, file)
}

fn compute_unsigned_min_max(data: &WriteColumnData) -> (Option<Vec<u8>>, Option<Vec<u8>>) {
    match data {
        WriteColumnData::Int32(vals) => {
            let mut mn: Option<u32> = None;
            let mut mx: Option<u32> = None;
            for &v in vals.iter().flatten() {
                let u = v as u32;
                mn = Some(mn.map_or(u, |m| m.min(u)));
                mx = Some(mx.map_or(u, |m| m.max(u)));
            }
            (
                mn.map(|v| v.to_le_bytes().to_vec()),
                mx.map(|v| v.to_le_bytes().to_vec()),
            )
        }
        WriteColumnData::Int64(vals) => {
            let mut mn: Option<u64> = None;
            let mut mx: Option<u64> = None;
            for &v in vals.iter().flatten() {
                let u = v as u64;
                mn = Some(mn.map_or(u, |m| m.min(u)));
                mx = Some(mx.map_or(u, |m| m.max(u)));
            }
            (
                mn.map(|v| v.to_le_bytes().to_vec()),
                mx.map(|v| v.to_le_bytes().to_vec()),
            )
        }
        _ => (None, None),
    }
}

fn encode_nested_float<T: Copy, const N: usize>(
    vals: &[Option<T>],
    raw: &mut Vec<u8>,
    to_le: fn(T) -> [u8; N],
    is_finite: fn(T) -> bool,
    is_nan: fn(T) -> bool,
    min_fn: fn(T, T) -> T,
    max_fn: fn(T, T) -> T,
) -> (i64, i64, Option<Vec<u8>>, Option<Vec<u8>>) {
    let mut null_count = 0i64;
    let mut nans = 0i64;
    let mut mn: Option<T> = None;
    let mut mx: Option<T> = None;
    let mut saw_non_finite = false;
    for &opt in vals {
        match opt {
            Some(v) => {
                raw.extend_from_slice(&to_le(v));
                if is_finite(v) {
                    mn = Some(mn.map_or(v, |m| min_fn(m, v)));
                    mx = Some(mx.map_or(v, |m| max_fn(m, v)));
                } else {
                    if is_nan(v) {
                        nans += 1;
                    }
                    saw_non_finite = true;
                }
            }
            None => null_count += 1,
        }
    }
    if saw_non_finite {
        (null_count, nans, None, None)
    } else {
        (
            null_count,
            nans,
            mn.map(|v| to_le(v).to_vec()),
            mx.map(|v| to_le(v).to_vec()),
        )
    }
}

fn encode_nested_bytes<T: AsRef<[u8]>>(
    vals: &[Option<T>],
    raw: &mut Vec<u8>,
    suppress_bounds: bool,
) -> (i64, Option<Vec<u8>>, Option<Vec<u8>>) {
    let mut null_count = 0i64;
    let mut mn: Option<&[u8]> = None;
    let mut mx: Option<&[u8]> = None;
    for opt in vals {
        match opt {
            Some(v) => {
                let b = v.as_ref();
                raw.extend_from_slice(&(b.len() as u32).to_le_bytes());
                raw.extend_from_slice(b);
                if !suppress_bounds {
                    mn = Some(mn.map_or(b, |m| m.min(b)));
                    mx = Some(mx.map_or(b, |m| m.max(b)));
                }
            }
            None => null_count += 1,
        }
    }
    (null_count, mn.map(|b| b.to_vec()), mx.map(|b| b.to_vec()))
}

fn encode_general_plain_chunk(
    leaf: &FlatLeaf,
    data: &WriteColumnData,
    stats_override: StatsOverride,
    codec: CompressionCodec,
    file: &mut Vec<u8>,
) -> Result<WrittenChunk, ParquetError> {
    let max_def = u8::try_from(leaf.max_def_level).map_err(|_| {
        ParquetError::Format(format!(
            "max_def_level {} exceeds u8 for '{}'",
            leaf.max_def_level,
            leaf.path.join(".")
        ))
    })?;
    let mut raw = Vec::new();
    let mut null_count = 0i64;
    let mut nan_count: Option<i64> = None;
    let min_value: Option<Vec<u8>>;
    let max_value: Option<Vec<u8>>;
    let suppress_byte_bounds = leaf.has_non_lexicographic_byte_order();

    let write_defs = |present: &[bool], out: &mut Vec<u8>| {
        if max_def > 0 {
            let absent_level = max_def - 1;
            let levels: Vec<u8> = present
                .iter()
                .map(|&p| if p { max_def } else { absent_level })
                .collect();
            encode_rle_levels(&levels, out);
        }
    };

    match data {
        WriteColumnData::Binary(vals) if leaf.physical_type == PhysicalType::FixedLenByteArray => {
            let expected_len = leaf
                .type_length
                .and_then(|n| usize::try_from(n).ok())
                .filter(|&n| n > 0)
                .ok_or_else(|| {
                    ParquetError::Format(format!(
                        "FIXED_LEN_BYTE_ARRAY '{}' requires positive type_length",
                        leaf.path.join(".")
                    ))
                })?;
            let present: Vec<bool> = vals.iter().map(Option::is_some).collect();
            write_defs(&present, &mut raw);
            let mut mn: Option<&[u8]> = None;
            let mut mx: Option<&[u8]> = None;
            for opt in vals {
                match opt {
                    Some(b) => {
                        if b.len() != expected_len {
                            return Err(ParquetError::Format(format!(
                                "FIXED_LEN_BYTE_ARRAY '{}' element len {} != type_length {expected_len}",
                                leaf.path.join("."),
                                b.len()
                            )));
                        }
                        raw.extend_from_slice(b);
                        if !suppress_byte_bounds {
                            mn = Some(mn.map_or(b.as_slice(), |m| m.min(b.as_slice())));
                            mx = Some(mx.map_or(b.as_slice(), |m| m.max(b.as_slice())));
                        }
                    }
                    None => {
                        if max_def == 0 {
                            return Err(ParquetError::Format(format!(
                                "null value in REQUIRED column '{}'",
                                leaf.path.join(".")
                            )));
                        }
                        null_count += 1;
                    }
                }
            }
            min_value = mn.map(|b| b.to_vec());
            max_value = mx.map(|b| b.to_vec());
        }
        WriteColumnData::Float64(vals) => {
            let present: Vec<bool> = vals.iter().map(Option::is_some).collect();
            write_defs(&present, &mut raw);
            let (nc, nans, mn, mx) = encode_nested_float(
                vals,
                &mut raw,
                f64::to_le_bytes,
                f64::is_finite,
                f64::is_nan,
                f64::min,
                f64::max,
            );
            null_count = nc;
            nan_count = Some(nans);
            min_value = mn;
            max_value = mx;
        }
        WriteColumnData::Float32(vals) => {
            let present: Vec<bool> = vals.iter().map(Option::is_some).collect();
            write_defs(&present, &mut raw);
            let (nc, nans, mn, mx) = encode_nested_float(
                vals,
                &mut raw,
                f32::to_le_bytes,
                f32::is_finite,
                f32::is_nan,
                f32::min,
                f32::max,
            );
            null_count = nc;
            nan_count = Some(nans);
            min_value = mn;
            max_value = mx;
        }
        WriteColumnData::Int32(vals) => {
            let present: Vec<bool> = vals.iter().map(Option::is_some).collect();
            write_defs(&present, &mut raw);
            for &opt in vals {
                match opt {
                    Some(v) => raw.extend_from_slice(&v.to_le_bytes()),
                    None => null_count += 1,
                }
            }
            if leaf.is_unsigned_int() {
                (min_value, max_value) = compute_unsigned_min_max(data);
            } else {
                min_value = vals.iter().flatten().copied().min().map(|v| v.to_le_bytes().to_vec());
                max_value = vals.iter().flatten().copied().max().map(|v| v.to_le_bytes().to_vec());
            }
        }
        WriteColumnData::Int64(vals) => {
            let present: Vec<bool> = vals.iter().map(Option::is_some).collect();
            write_defs(&present, &mut raw);
            for &opt in vals {
                match opt {
                    Some(v) => raw.extend_from_slice(&v.to_le_bytes()),
                    None => null_count += 1,
                }
            }
            if leaf.is_unsigned_int() {
                (min_value, max_value) = compute_unsigned_min_max(data);
            } else {
                min_value = vals.iter().flatten().copied().min().map(|v| v.to_le_bytes().to_vec());
                max_value = vals.iter().flatten().copied().max().map(|v| v.to_le_bytes().to_vec());
            }
        }
        WriteColumnData::Bool(vals) => {
            let present: Vec<bool> = vals.iter().map(Option::is_some).collect();
            write_defs(&present, &mut raw);
            let mut bit_idx = 0usize;
            let mut cur = 0u8;
            let mut mn: Option<bool> = None;
            let mut mx: Option<bool> = None;
            for &opt in vals {
                match opt {
                    Some(b) => {
                        if b {
                            cur |= 1u8 << (bit_idx & 7);
                        }
                        bit_idx += 1;
                        if (bit_idx & 7) == 0 {
                            raw.push(cur);
                            cur = 0;
                        }
                        mn = Some(mn.map_or(b, |m| m & b));
                        mx = Some(mx.map_or(b, |m| m | b));
                    }
                    None => null_count += 1,
                }
            }
            if (bit_idx & 7) != 0 {
                raw.push(cur);
            }
            min_value = mn.map(|b| vec![u8::from(b)]);
            max_value = mx.map(|b| vec![u8::from(b)]);
        }
        WriteColumnData::Utf8(vals) => {
            let present: Vec<bool> = vals.iter().map(Option::is_some).collect();
            write_defs(&present, &mut raw);
            (null_count, min_value, max_value) =
                encode_nested_bytes(vals, &mut raw, suppress_byte_bounds);
        }
        WriteColumnData::Binary(vals) => {
            let present: Vec<bool> = vals.iter().map(Option::is_some).collect();
            write_defs(&present, &mut raw);
            (null_count, min_value, max_value) =
                encode_nested_bytes(vals, &mut raw, suppress_byte_bounds);
        }
        WriteColumnData::BboxStruct(_) => {
            return Err(ParquetError::Format(
                "use Chunk::bbox_chunks for bbox struct columns".into(),
            ));
        }
    }

    let data_page_offset = to_i64(file.len(), "data_page_offset")?;
    let comp = compress_page(&raw, codec, 3)?;
    let (page, _, total_comp) = wrap_data_page_v1(raw.len(), &comp, data.len(), Encoding::Plain);
    let hdr_len = total_comp - comp.len();
    file.extend_from_slice(&page);

    let auto = RenderedStats::V2 {
        min: min_value,
        max: max_value,
        null_count: Some(null_count),
        nan_count,
    };
    let stats = resolve_stats(stats_override, Some(auto), &leaf.path)?;

    Ok(WrittenChunk {
        codec,
        encodings: vec![Encoding::Plain, Encoding::Rle],
        num_values: to_i64(data.len(), "num_values")?,
        total_uncompressed_size: to_i64(hdr_len + raw.len(), "total_uncompressed_size")?,
        total_compressed_size: to_i64(total_comp, "total_compressed_size")?,
        data_page_offset,
        dict_page_offset: None,
        stats,
    })
}

fn encode_map_strings_chunk(
    leaf: &FlatLeaf,
    num_rows: usize,
    rows: &[Vec<String>],
    stats_override: StatsOverride,
    codec: CompressionCodec,
    file: &mut Vec<u8>,
) -> Result<WrittenChunk, ParquetError> {
    if leaf.physical_type != PhysicalType::ByteArray {
        return Err(ParquetError::Format(format!(
            "Chunk::map_strings requires ByteArray leaf, got {:?} for '{}'",
            leaf.physical_type,
            leaf.path.join(".")
        )));
    }
    if leaf.max_rep_level == 0 || leaf.max_def_level == 0 {
        return Err(ParquetError::Format(format!(
            "Chunk::map_strings requires repeated leaf, got rep={} def={} for '{}'",
            leaf.max_rep_level,
            leaf.max_def_level,
            leaf.path.join(".")
        )));
    }
    if rows.len() != num_rows {
        return Err(ParquetError::Format(format!(
            "map column '{}' row count {} != row group num_rows {num_rows}",
            leaf.path.join("."),
            rows.len()
        )));
    }
    let max_def = u8::try_from(leaf.max_def_level).map_err(|_| {
        ParquetError::Format(format!(
            "max_def_level {} exceeds u8 for '{}'",
            leaf.max_def_level,
            leaf.path.join(".")
        ))
    })?;
    let empty_map_def = u8::try_from(leaf.empty_rep_def_level).map_err(|_| {
        ParquetError::Format(format!(
            "empty_rep_def_level {} exceeds u8 for '{}'",
            leaf.empty_rep_def_level,
            leaf.path.join(".")
        ))
    })?;

    let mut reps = Vec::new();
    let mut defs = Vec::new();
    let mut raw_vals = Vec::new();
    for row in rows {
        if row.is_empty() {
            reps.push(0u8);
            defs.push(empty_map_def);
        } else {
            for (ei, s) in row.iter().enumerate() {
                reps.push(u8::from(ei > 0));
                defs.push(max_def);
                let b = s.as_bytes();
                raw_vals.extend_from_slice(&(b.len() as u32).to_le_bytes());
                raw_vals.extend_from_slice(b);
            }
        }
    }

    let mut raw = Vec::new();
    encode_rle_levels(&reps, &mut raw);
    encode_rle_levels(&defs, &mut raw);
    raw.extend_from_slice(&raw_vals);

    let data_page_offset = to_i64(file.len(), "data_page_offset")?;
    let comp = compress_page(&raw, codec, 3)?;
    let (page, _, total_comp) = wrap_data_page_v1(raw.len(), &comp, reps.len(), Encoding::Plain);
    let hdr_len = total_comp - comp.len();
    file.extend_from_slice(&page);

    let stats = resolve_stats(stats_override, None, &leaf.path)?;

    Ok(WrittenChunk {
        codec,
        encodings: vec![Encoding::Plain, Encoding::Rle],
        num_values: to_i64(reps.len(), "num_values")?,
        total_uncompressed_size: to_i64(hdr_len + raw.len(), "total_uncompressed_size")?,
        total_compressed_size: to_i64(total_comp, "total_compressed_size")?,
        data_page_offset,
        dict_page_offset: None,
        stats,
    })
}

fn encode_dict_v2_bytes_chunk(
    leaf: &FlatLeaf,
    num_rows: usize,
    values: &[Vec<u8>],
    stats_override: StatsOverride,
    codec: CompressionCodec,
    file: &mut Vec<u8>,
) -> Result<WrittenChunk, ParquetError> {
    if leaf.physical_type != PhysicalType::ByteArray
        || leaf.max_def_level != 0
        || leaf.max_rep_level != 0
    {
        return Err(ParquetError::Format(format!(
            "Chunk::dict_v2_bytes requires REQUIRED top-level ByteArray leaf for '{}'",
            leaf.path.join(".")
        )));
    }
    if values.len() != num_rows {
        return Err(ParquetError::Format(format!(
            "dict_v2_bytes column '{}' length {} != row group num_rows {num_rows}",
            leaf.path.join("."),
            values.len()
        )));
    }

    let dict_off = to_i64(file.len(), "dict_page_offset")?;

    // 1. DictionaryPage (PLAIN)
    let mut dict_raw = Vec::new();
    for v in values {
        dict_raw.extend_from_slice(&(v.len() as u32).to_le_bytes());
        dict_raw.extend_from_slice(v);
    }
    let dict_comp = compress_page(&dict_raw, codec, 3)?;
    let mut dhdr = CompactWriter::new();
    let mut l = 0i16;
    dhdr.write_i32_field(&mut l, 1, 2); // DICTIONARY_PAGE
    dhdr.write_i32_field(&mut l, 2, dict_raw.len() as i32);
    dhdr.write_i32_field(&mut l, 3, dict_comp.len() as i32);
    dhdr.write_field_hdr(&mut l, 7, CompactType::Struct);
    let mut dl = 0i16;
    dhdr.write_i32_field(&mut dl, 1, values.len() as i32);
    dhdr.write_i32_field(&mut dl, 2, Encoding::Plain as i32);
    dhdr.write_stop();
    dhdr.write_stop();
    let dict_hdr_len = dhdr.buf.len();
    file.extend_from_slice(&dhdr.buf);
    file.extend_from_slice(&dict_comp);

    // 2. DataPageV2 (RLE_DICTIONARY) with bit-width sufficient for 0..values.len()
    let data_off = to_i64(file.len(), "data_page_offset")?;
    let max_idx = values.len().saturating_sub(1);
    let bw = bit_width_for(u16::try_from(max_idx).map_err(|_| {
        ParquetError::Format("dict_v2_bytes supports at most 65536 values per chunk".into())
    })?)
    .max(1);
    let mut val_raw = Vec::new();
    val_raw.push(bw);
    let mut i = 0usize;
    while i < values.len() {
        let count = (values.len() - i).min(8);
        // Bit-packed group of 8 values: header = (1 << 1) | 1 = 0x03
        val_raw.push(0x03);
        let mut bit_buf = 0u64;
        let mut bits_in_buf = 0u32;
        for k in 0..8 {
            let idx = if k < count { (i + k) as u64 } else { 0u64 };
            bit_buf |= idx << bits_in_buf;
            bits_in_buf += u32::from(bw);
            while bits_in_buf >= 8 {
                val_raw.push((bit_buf & 0xff) as u8);
                bit_buf >>= 8;
                bits_in_buf -= 8;
            }
        }
        if bits_in_buf > 0 {
            val_raw.push((bit_buf & 0xff) as u8);
        }
        i += count;
    }

    let is_compressed = codec != CompressionCodec::Uncompressed;
    let val_comp = if is_compressed {
        compress_page(&val_raw, codec, 3)?
    } else {
        val_raw.clone()
    };

    let mut ph = CompactWriter::new();
    let mut pl = 0i16;
    ph.write_i32_field(&mut pl, 1, 3); // DATA_PAGE_V2
    ph.write_i32_field(&mut pl, 2, val_raw.len() as i32);
    ph.write_i32_field(&mut pl, 3, val_comp.len() as i32);
    ph.write_field_hdr(&mut pl, 8, CompactType::Struct);
    let mut v2 = 0i16;
    ph.write_i32_field(&mut v2, 1, values.len() as i32); // num_values
    ph.write_i32_field(&mut v2, 2, 0); // num_nulls
    ph.write_i32_field(&mut v2, 3, values.len() as i32); // num_rows
    ph.write_i32_field(&mut v2, 4, Encoding::RleDictionary as i32);
    ph.write_i32_field(&mut v2, 5, 0); // def_levels_byte_len
    ph.write_i32_field(&mut v2, 6, 0); // rep_levels_byte_len
    ph.write_bool_field(&mut v2, 7, is_compressed);
    ph.write_stop();
    ph.write_stop();
    let v2_hdr_len = ph.buf.len();
    file.extend_from_slice(&ph.buf);
    file.extend_from_slice(&val_comp);

    let total_comp = (file.len() as i64) - dict_off;
    let total_uncomp = to_i64(
        dict_hdr_len + dict_raw.len() + v2_hdr_len + val_raw.len(),
        "total_uncompressed_size",
    )?;
    let stats = resolve_stats(stats_override, None, &leaf.path)?;

    Ok(WrittenChunk {
        codec,
        encodings: vec![Encoding::RleDictionary, Encoding::Plain],
        num_values: to_i64(values.len(), "num_values")?,
        total_uncompressed_size: total_uncomp,
        total_compressed_size: total_comp,
        data_page_offset: data_off,
        dict_page_offset: Some(dict_off),
        stats,
    })
}

fn encode_raw_chunk(
    leaf: &FlatLeaf,
    raw: RawChunk,
    stats_override: StatsOverride,
    file: &mut Vec<u8>,
) -> Result<WrittenChunk, ParquetError> {
    if !raw.bytes.is_empty() {
        if raw.data_offset >= raw.bytes.len() {
            return Err(ParquetError::Format(format!(
                "raw chunk '{}' data_offset {} must be < bytes len {}",
                leaf.path.join("."),
                raw.data_offset,
                raw.bytes.len()
            )));
        }
        match raw.dictionary_offset {
            Some(d_off) => {
                if d_off != 0 || d_off >= raw.data_offset {
                    return Err(ParquetError::Format(format!(
                        "raw chunk '{}' dictionary_offset {d_off} must be 0 and < data_offset {}",
                        leaf.path.join("."),
                        raw.data_offset
                    )));
                }
            }
            None => {
                if raw.data_offset != 0 {
                    return Err(ParquetError::Format(format!(
                        "raw chunk '{}' without dictionary must start at data_offset 0 (got {})",
                        leaf.path.join("."),
                        raw.data_offset
                    )));
                }
            }
        }
    }

    let base = file.len();
    file.extend_from_slice(&raw.bytes);
    let data_page_offset = to_i64(base + raw.data_offset, "data_page_offset")?;
    let dict_page_offset = match raw.dictionary_offset {
        Some(d_off) => Some(to_i64(base + d_off, "dict_page_offset")?),
        None => None,
    };
    let stats = resolve_stats(stats_override, None, &leaf.path)?;

    Ok(WrittenChunk {
        codec: raw.codec,
        encodings: if raw.encodings.is_empty() {
            vec![Encoding::Plain]
        } else {
            raw.encodings
        },
        num_values: to_i64(raw.num_values, "num_values")?,
        total_uncompressed_size: to_i64(raw.uncompressed_size, "total_uncompressed_size")?,
        total_compressed_size: to_i64(raw.bytes.len(), "total_compressed_size")?,
        data_page_offset,
        dict_page_offset,
        stats,
    })
}

fn write_logical_type(fmd: &mut CompactWriter, lt: &LogicalType) -> Result<(), ParquetError> {
    let mut l = 0i16;
    match lt {
        LogicalType::String => {
            fmd.write_field_hdr(&mut l, 1, CompactType::Struct);
            fmd.write_stop();
        }
        LogicalType::Map => {
            fmd.write_field_hdr(&mut l, 2, CompactType::Struct);
            fmd.write_stop();
        }
        LogicalType::List => {
            fmd.write_field_hdr(&mut l, 3, CompactType::Struct);
            fmd.write_stop();
        }
        LogicalType::Enum => {
            fmd.write_field_hdr(&mut l, 4, CompactType::Struct);
            fmd.write_stop();
        }
        LogicalType::Decimal { scale, precision } => {
            fmd.write_field_hdr(&mut l, 5, CompactType::Struct);
            let mut dl = 0i16;
            fmd.write_i32_field(&mut dl, 1, *scale);
            fmd.write_i32_field(&mut dl, 2, *precision);
            fmd.write_stop();
        }
        LogicalType::Date => {
            fmd.write_field_hdr(&mut l, 6, CompactType::Struct);
            fmd.write_stop();
        }
        LogicalType::Time {
            is_adjusted_to_utc,
            unit,
        } => {
            fmd.write_field_hdr(&mut l, 7, CompactType::Struct);
            write_time_or_timestamp(fmd, *is_adjusted_to_utc, *unit);
            fmd.write_stop();
        }
        LogicalType::Timestamp {
            is_adjusted_to_utc,
            unit,
        } => {
            fmd.write_field_hdr(&mut l, 8, CompactType::Struct);
            write_time_or_timestamp(fmd, *is_adjusted_to_utc, *unit);
            fmd.write_stop();
        }
        LogicalType::Integer {
            bit_width,
            is_signed,
        } => {
            fmd.write_field_hdr(&mut l, 10, CompactType::Struct);
            let mut il = 0i16;
            fmd.write_field_hdr(&mut il, 1, CompactType::Byte);
            fmd.buf.push(*bit_width as u8);
            fmd.write_bool_field(&mut il, 2, *is_signed);
            fmd.write_stop();
        }
        LogicalType::Unknown => {
            fmd.write_field_hdr(&mut l, 11, CompactType::Struct);
            fmd.write_stop();
        }
        LogicalType::Json => {
            fmd.write_field_hdr(&mut l, 12, CompactType::Struct);
            fmd.write_stop();
        }
        LogicalType::Bson => {
            fmd.write_field_hdr(&mut l, 13, CompactType::Struct);
            fmd.write_stop();
        }
        LogicalType::Uuid => {
            fmd.write_field_hdr(&mut l, 14, CompactType::Struct);
            fmd.write_stop();
        }
        LogicalType::Float16 => {
            fmd.write_field_hdr(&mut l, 15, CompactType::Struct);
            fmd.write_stop();
        }
        LogicalType::Other => {
            return Err(ParquetError::Unsupported(
                "cannot serialize LogicalType::Other".into(),
            ));
        }
    }
    fmd.write_stop();
    Ok(())
}

fn write_time_or_timestamp(fmd: &mut CompactWriter, is_adjusted_to_utc: bool, unit: TimeUnit) {
    let mut ts = 0i16;
    fmd.write_bool_field(&mut ts, 1, is_adjusted_to_utc);
    fmd.write_field_hdr(&mut ts, 2, CompactType::Struct);
    let mut ul = 0i16;
    let unit_field = match unit {
        TimeUnit::Millis => 1,
        TimeUnit::Micros => 2,
        TimeUnit::Nanos => 3,
    };
    fmd.write_field_hdr(&mut ul, unit_field, CompactType::Struct);
    fmd.write_stop(); // Millis/Micros/Nanos {}
    fmd.write_stop(); // TimeUnit
}

fn encode_footer(
    schema_elems: &[FlatSchemaElem],
    leaves: &[FlatLeaf],
    row_groups: &[WrittenRowGroup],
    total_rows: i64,
    metadata: &BTreeMap<String, String>,
    column_orders: &ColumnOrders,
) -> Result<Vec<u8>, ParquetError> {
    let mut fmd = CompactWriter::new();
    let mut fl = 0i16;

    // Field 1: version = 2
    fmd.write_i32_field(&mut fl, 1, 2);

    // Field 2: schema
    fmd.write_field_hdr(&mut fl, 2, CompactType::List);
    fmd.write_list_header(CompactType::Struct, schema_elems.len());
    for elem in schema_elems {
        let mut sl = 0i16;
        if let Some(pt) = elem.physical_type {
            fmd.write_i32_field(&mut sl, 1, pt as i32);
        }
        if let Some(tl) = elem.type_length {
            fmd.write_i32_field(&mut sl, 2, tl);
        }
        if let Some(rep) = elem.repetition {
            fmd.write_i32_field(&mut sl, 3, rep as i32);
        }
        fmd.write_str_field(&mut sl, 4, &elem.name);
        if let Some(nc) = elem.num_children {
            fmd.write_i32_field(&mut sl, 5, nc);
        }
        if let Some(ct) = elem.converted_type {
            fmd.write_i32_field(&mut sl, 6, ct);
        }
        if let Some(ref lt) = elem.logical_type {
            fmd.write_field_hdr(&mut sl, 10, CompactType::Struct);
            write_logical_type(&mut fmd, lt)?;
        }
        fmd.write_stop();
    }

    // Field 3: num_rows
    fmd.write_i64_field(&mut fl, 3, total_rows);

    // Field 4: row_groups
    fmd.write_field_hdr(&mut fl, 4, CompactType::List);
    fmd.write_list_header(CompactType::Struct, row_groups.len());
    for rg in row_groups {
        let mut rl = 0i16;
        fmd.write_field_hdr(&mut rl, 1, CompactType::List);
        fmd.write_list_header(CompactType::Struct, rg.chunks.len());
        for (leaf, ch) in leaves.iter().zip(&rg.chunks) {
            let mut cc = 0i16;
            fmd.write_i64_field(&mut cc, 2, ch.dict_page_offset.unwrap_or(ch.data_page_offset));
            fmd.write_field_hdr(&mut cc, 3, CompactType::Struct);
            let mut cm = 0i16;
            fmd.write_i32_field(&mut cm, 1, leaf.physical_type as i32);
            fmd.write_field_hdr(&mut cm, 2, CompactType::List);
            fmd.write_list_header(CompactType::I32, ch.encodings.len());
            for &enc in &ch.encodings {
                fmd.write_i32(enc as i32);
            }
            fmd.write_field_hdr(&mut cm, 3, CompactType::List);
            fmd.write_list_header(CompactType::Binary, leaf.path.len());
            for seg in &leaf.path {
                fmd.write_binary(seg.as_bytes());
            }
            fmd.write_i32_field(&mut cm, 4, ch.codec as i32);
            fmd.write_i64_field(&mut cm, 5, ch.num_values);
            fmd.write_i64_field(&mut cm, 6, ch.total_uncompressed_size);
            fmd.write_i64_field(&mut cm, 7, ch.total_compressed_size);
            fmd.write_i64_field(&mut cm, 9, ch.data_page_offset);
            if let Some(d_off) = ch.dict_page_offset {
                fmd.write_i64_field(&mut cm, 11, d_off);
            }
            if let Some(ref st) = ch.stats {
                fmd.write_field_hdr(&mut cm, 12, CompactType::Struct);
                let mut sl = 0i16;
                match st {
                    RenderedStats::Legacy {
                        min,
                        max,
                        null_count,
                    } => {
                        if let Some(mx) = max {
                            fmd.write_binary_field(&mut sl, 1, mx);
                        }
                        if let Some(mn) = min {
                            fmd.write_binary_field(&mut sl, 2, mn);
                        }
                        if let Some(nc) = null_count {
                            fmd.write_i64_field(&mut sl, 3, *nc);
                        }
                    }
                    RenderedStats::V2 {
                        min,
                        max,
                        null_count,
                        nan_count,
                    } => {
                        if let Some(nc) = null_count {
                            fmd.write_i64_field(&mut sl, 3, *nc);
                        }
                        if let Some(mx) = max {
                            fmd.write_binary_field(&mut sl, 5, mx);
                        }
                        if let Some(mn) = min {
                            fmd.write_binary_field(&mut sl, 6, mn);
                        }
                        if let Some(nan) = nan_count {
                            fmd.write_i64_field(&mut sl, 9, *nan);
                        }
                    }
                }
                fmd.write_stop(); // Statistics
            }
            fmd.write_stop(); // ColumnMetaData
            fmd.write_stop(); // ColumnChunk
        }
        fmd.write_i64_field(&mut rl, 2, rg.total_byte_size);
        fmd.write_i64_field(&mut rl, 3, rg.num_rows);
        fmd.write_stop(); // RowGroup
    }

    // Field 5: key_value_metadata
    if !metadata.is_empty() {
        fmd.write_field_hdr(&mut fl, 5, CompactType::List);
        fmd.write_list_header(CompactType::Struct, metadata.len());
        for (k, v) in metadata {
            let mut kl = 0i16;
            fmd.write_str_field(&mut kl, 1, k);
            fmd.write_str_field(&mut kl, 2, v);
            fmd.write_stop();
        }
    }

    // Field 6: created_by
    fmd.write_str_field(&mut fl, 6, "cogzilla-parquet-fixture");

    // Field 7: column_orders
    match column_orders {
        ColumnOrders::TypeDefined => {
            fmd.write_field_hdr(&mut fl, 7, CompactType::List);
            fmd.write_list_header(CompactType::Struct, leaves.len());
            for _ in leaves {
                let mut co = 0i16;
                fmd.write_field_hdr(&mut co, 1, CompactType::Struct);
                fmd.write_stop();
                fmd.write_stop();
            }
        }
        ColumnOrders::Omit => {}
        ColumnOrders::Explicit(orders) => {
            fmd.write_field_hdr(&mut fl, 7, CompactType::List);
            fmd.write_list_header(CompactType::Struct, orders.len());
            for order in orders {
                match order {
                    ColumnOrder::TypeDefinedOrder => {
                        let mut co = 0i16;
                        fmd.write_field_hdr(&mut co, 1, CompactType::Struct);
                        fmd.write_stop();
                        fmd.write_stop();
                    }
                    ColumnOrder::Undefined => {
                        fmd.write_stop();
                    }
                }
            }
        }
    }

    fmd.write_stop();
    Ok(fmd.buf)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ParquetFile, TypedValues, decode_column_chunk};

    #[test]
    fn nested_map_bbox_padding_and_stats_overrides_roundtrip() {
        let mut fixture = Fixture::new(vec![
            Node::bbox(),
            Node::leaf("ts", Repetition::Optional, PhysicalType::Int64).logical(
                LogicalType::Timestamp {
                    is_adjusted_to_utc: true,
                    unit: TimeUnit::Millis,
                },
            ),
            Node::leaf("uid", Repetition::Required, PhysicalType::FixedLenByteArray)
                .type_length(16)
                .logical(LogicalType::Uuid),
            Node::leaf("geom", Repetition::Required, PhysicalType::ByteArray),
            Node::assets_map(),
        ]);
        fixture.codec = CompressionCodec::Zstd;
        fixture.padding_between = 4096;
        fixture.padding_before_footer = 4096;
        fixture
            .metadata
            .insert("geo".into(), r#"{"version":"1.1.0"}"#.into());

        let uuid0 = [1u8; 16].to_vec();
        let uuid1 = [2u8; 16].to_vec();
        let mut rg0 = Vec::new();
        rg0.extend(Chunk::bbox_chunks(&[[-10.0, -5.0, 10.0, 5.0]]));
        rg0.push(Chunk::plain(WriteColumnData::Int64(vec![Some(1_700_000_000_000)])));
        rg0.push(Chunk::plain(WriteColumnData::Binary(vec![Some(uuid0.clone())])));
        rg0.push(Chunk::dict_v2_bytes(&[b"wkb-rg0".as_slice()]));
        rg0.push(Chunk::map_strings(&[["thumb", "visual"]]));
        rg0.push(Chunk::map_strings(&[["https://a/t.tif", "https://a/v.tif"]]));
        fixture.push_row_group(1, rg0);

        let mut rg1 = Vec::new();
        let [bx0, bx1, bx2, bx3] = Chunk::bbox_chunks(&[[20.0, 10.0, 30.0, 20.0]]);
        rg1.push(bx0.with_stats(StatsOverride::None));
        rg1.push(bx1.with_stats(StatsOverride::Legacy {
            min: Some(10.0f64.to_le_bytes().to_vec()),
            max: Some(10.0f64.to_le_bytes().to_vec()),
            null_count: Some(0),
        }));
        rg1.push(bx2);
        rg1.push(bx3);
        rg1.push(Chunk::plain(WriteColumnData::Int64(vec![None])));
        rg1.push(Chunk::plain(WriteColumnData::Binary(vec![Some(uuid1.clone())])));
        rg1.push(Chunk::dict_v2_bytes(&[b"wkb-rg1".as_slice()]));
        rg1.push(Chunk::map_strings(&[["visual"]]));
        rg1.push(Chunk::map_strings(&[["https://b/v.tif"]]));
        fixture.push_row_group(1, rg1);

        let (bytes, spans) = fixture.finish().unwrap();
        assert_eq!(spans.len(), 2);
        assert!(spans[1].0 >= spans[0].1 + 4096);

        let file = ParquetFile::from_slice(&bytes).unwrap();
        let meta = file.metadata();
        assert_eq!(meta.num_rows, 2);
        assert_eq!(meta.row_groups.len(), 2);
        assert_eq!(
            meta.leaf_by_path(&["ts"]).unwrap().logical_type,
            Some(LogicalType::Timestamp {
                is_adjusted_to_utc: true,
                unit: TimeUnit::Millis,
            })
        );
        assert_eq!(
            meta.leaf_by_path(&["uid"]).unwrap().logical_type,
            Some(LogicalType::Uuid)
        );

        // RG1 xmin has omitted stats; ymin has legacy stats.
        let rg1_xmin = meta.row_groups[1].columns[0].meta_data.as_ref().unwrap();
        assert!(rg1_xmin.statistics.is_none());
        let rg1_ymin = meta.row_groups[1].columns[1].meta_data.as_ref().unwrap();
        assert!(rg1_ymin.statistics.as_ref().unwrap().is_legacy_min_max);

        // Decode dict_v2_bytes geom in RG0.
        let geom_leaf = meta.leaf_by_path(&["geom"]).unwrap();
        let geom_cm = meta.row_groups[0].columns[geom_leaf.leaf_index]
            .meta_data
            .as_ref()
            .unwrap();
        let (s, e) = geom_cm.byte_range(bytes.len() as u64).unwrap();
        let dec = decode_column_chunk(geom_leaf, geom_cm, &bytes[s as usize..e as usize]).unwrap();
        assert_eq!(dec.take_flat_bytes().unwrap(), vec![Some(b"wkb-rg0".to_vec())]);

        // Decode UUID16 in RG1.
        let uid_leaf = meta.leaf_by_path(&["uid"]).unwrap();
        let uid_cm = meta.row_groups[1].columns[uid_leaf.leaf_index]
            .meta_data
            .as_ref()
            .unwrap();
        let (s, e) = uid_cm.byte_range(bytes.len() as u64).unwrap();
        let dec = decode_column_chunk(uid_leaf, uid_cm, &bytes[s as usize..e as usize]).unwrap();
        assert_eq!(dec.take_flat_bytes().unwrap(), vec![Some(uuid1)]);

        // Decode MAP keys in RG0.
        let key_leaf = meta.leaf_by_path(&["assets", "key_value", "key"]).unwrap();
        let key_cm = meta.row_groups[0].columns[key_leaf.leaf_index]
            .meta_data
            .as_ref()
            .unwrap();
        let (s, e) = key_cm.byte_range(bytes.len() as u64).unwrap();
        let dec = decode_column_chunk(key_leaf, key_cm, &bytes[s as usize..e as usize]).unwrap();
        assert!(matches!(dec.values, TypedValues::ByteArray(ref v) if v.len() == 2));
    }

    #[test]
    fn explicit_undefined_column_orders_and_unsigned_auto_stats() {
        let mut fixture = Fixture::new(vec![
            Node::leaf("u", Repetition::Required, PhysicalType::Int64)
                .converted(14)
                .logical(LogicalType::Integer {
                    bit_width: 64,
                    is_signed: false,
                }),
        ]);
        fixture.column_orders = ColumnOrders::Explicit(vec![ColumnOrder::Undefined]);
        fixture.push_row_group(
            2,
            vec![Chunk::plain(WriteColumnData::Int64(vec![
                Some(1),
                Some(u64::MAX as i64),
            ]))],
        );

        let (bytes, _) = fixture.finish().unwrap();
        let file = ParquetFile::from_slice(&bytes).unwrap();
        assert_eq!(file.metadata().column_order(0), ColumnOrder::Undefined);
        let st = file.metadata().row_groups[0].columns[0]
            .meta_data
            .as_ref()
            .unwrap()
            .statistics
            .as_ref()
            .unwrap();
        // Unsigned ordering puts 1 as min and u64::MAX as max (not -1 as min).
        assert_eq!(st.min_value.as_deref(), Some(&1u64.to_le_bytes()[..]));
        assert_eq!(st.max_value.as_deref(), Some(&u64::MAX.to_le_bytes()[..]));
    }
}
