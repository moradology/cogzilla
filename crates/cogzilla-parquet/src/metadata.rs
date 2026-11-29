//! Apache Parquet metadata structures parsed via `TCompactProtocol`.

use std::collections::HashMap;

use crate::ParquetError;
use crate::compact::{CompactReader, CompactType};

pub const PARQUET_MAGIC: &[u8; 4] = b"PAR1";
pub const MAX_FOOTER_METADATA_BYTES: usize = 64 * 1024 * 1024;
pub const SPECULATIVE_FOOTER_BYTES: u64 = 65536;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PhysicalType {
    Boolean = 0,
    Int32 = 1,
    Int64 = 2,
    Int96 = 3,
    Float = 4,
    Double = 5,
    ByteArray = 6,
    FixedLenByteArray = 7,
}

impl PhysicalType {
    fn from_i32(v: i32) -> Result<Self, ParquetError> {
        match v {
            0 => Ok(Self::Boolean),
            1 => Ok(Self::Int32),
            2 => Ok(Self::Int64),
            3 => Ok(Self::Int96),
            4 => Ok(Self::Float),
            5 => Ok(Self::Double),
            6 => Ok(Self::ByteArray),
            7 => Ok(Self::FixedLenByteArray),
            other => Err(ParquetError::Unsupported(format!(
                "Parquet physical type {other}"
            ))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompressionCodec {
    Uncompressed = 0,
    Snappy = 1,
    Gzip = 2,
    Brotli = 4,
    Zstd = 6,
}

impl CompressionCodec {
    fn from_i32(v: i32) -> Result<Self, ParquetError> {
        match v {
            0 => Ok(Self::Uncompressed),
            1 => Ok(Self::Snappy),
            2 => Ok(Self::Gzip),
            4 => Ok(Self::Brotli),
            6 => Ok(Self::Zstd),
            other => Err(ParquetError::Unsupported(format!(
                "Parquet compression codec {other}"
            ))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Encoding {
    Plain = 0,
    PlainDictionary = 2,
    Rle = 3,
    BitPacked = 4,
    DeltaBinaryPacked = 5,
    DeltaLengthByteArray = 6,
    DeltaByteArray = 7,
    RleDictionary = 8,
}

impl Encoding {
    fn from_i32(v: i32) -> Result<Self, ParquetError> {
        match v {
            0 => Ok(Self::Plain),
            2 => Ok(Self::PlainDictionary),
            3 => Ok(Self::Rle),
            4 => Ok(Self::BitPacked),
            5 => Ok(Self::DeltaBinaryPacked),
            6 => Ok(Self::DeltaLengthByteArray),
            7 => Ok(Self::DeltaByteArray),
            8 => Ok(Self::RleDictionary),
            other => Err(ParquetError::Unsupported(format!(
                "Parquet encoding {other}"
            ))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Repetition {
    Required = 0,
    Optional = 1,
    Repeated = 2,
}

impl Repetition {
    fn from_i32(v: i32) -> Result<Self, ParquetError> {
        match v {
            0 => Ok(Self::Required),
            1 => Ok(Self::Optional),
            2 => Ok(Self::Repeated),
            other => Err(ParquetError::Thrift(format!(
                "invalid Parquet repetition type {other}"
            ))),
        }
    }
}

/// Parquet `LogicalType` union parsed from `SchemaElement.logicalType` (Thrift field 10).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogicalType {
    String,
    Map,
    List,
    Enum,
    Decimal { scale: i32, precision: i32 },
    Date,
    Time,
    Timestamp,
    Integer { bit_width: u8, is_signed: bool },
    Unknown,
    Json,
    Bson,
    Uuid,
    Float16,
    Other,
}

#[derive(Debug, Clone)]
pub struct SchemaElement {
    pub name: String,
    pub physical_type: Option<PhysicalType>,
    pub type_length: Option<i32>,
    pub repetition: Option<Repetition>,
    pub num_children: Option<i32>,
    pub converted_type: Option<i32>,
    pub logical_type: Option<LogicalType>,
}

/// Flattened leaf descriptor built from `FileMetaData.schema`, tracking exact repetition and
/// definition depths so nested STRUCT / MAP / LIST columns decode cleanly row-by-row.
#[derive(Debug, Clone)]
pub struct LeafColumn {
    pub leaf_index: usize,
    pub path: Vec<String>,
    pub physical_type: PhysicalType,
    pub type_length: Option<i32>,
    pub max_def_level: u16,
    pub max_rep_level: u16,
    pub converted_type: Option<i32>,
    pub logical_type: Option<LogicalType>,
}

#[derive(Debug, Clone, Default)]
pub struct ColumnStats {
    pub min_value: Option<Vec<u8>>,
    pub max_value: Option<Vec<u8>>,
    pub null_count: Option<i64>,
}

#[derive(Debug, Clone)]
pub struct ColumnMetaData {
    pub physical_type: PhysicalType,
    pub encodings: Vec<Encoding>,
    pub path_in_schema: Vec<String>,
    pub codec: CompressionCodec,
    pub num_values: i64,
    pub total_uncompressed_size: i64,
    pub total_compressed_size: i64,
    pub data_page_offset: i64,
    pub index_page_offset: Option<i64>,
    pub dictionary_page_offset: Option<i64>,
    pub statistics: Option<ColumnStats>,
}

impl ColumnMetaData {
    /// Byte span `[start, end)` needed to read all pages (dictionary + data) of this column chunk.
    pub fn byte_range(&self, file_size: u64) -> Result<(u64, u64), ParquetError> {
        if self.data_page_offset < 0 || self.total_compressed_size < 0 {
            return Err(ParquetError::Format(
                "negative Parquet column offset or compressed size".into(),
            ));
        }
        let mut start = self.data_page_offset as u64;
        if let Some(dict_off) = self.dictionary_page_offset
            && dict_off > 0
            && (dict_off as u64) < start
        {
            start = dict_off as u64;
        }
        let len = self.total_compressed_size as u64;
        let end = start
            .checked_add(len)
            .ok_or_else(|| ParquetError::Format("Parquet column byte range overflow".into()))?
            .min(file_size);
        Ok((start, end))
    }
}

#[derive(Debug, Clone)]
pub struct ColumnChunkMetaData {
    pub file_path: Option<String>,
    pub file_offset: i64,
    pub meta_data: Option<ColumnMetaData>,
}

#[derive(Debug, Clone)]
pub struct RowGroupMetaData {
    pub columns: Vec<ColumnChunkMetaData>,
    pub total_byte_size: i64,
    pub num_rows: i64,
}

#[derive(Debug, Clone)]
pub struct FileMetaData {
    pub version: i32,
    pub schema: Vec<SchemaElement>,
    pub leaves: Vec<LeafColumn>,
    pub num_rows: i64,
    pub row_groups: Vec<RowGroupMetaData>,
    pub key_value_metadata: HashMap<String, String>,
}

impl FileMetaData {
    pub fn leaf_by_path(&self, path: &[&str]) -> Option<&LeafColumn> {
        self.leaves.iter().find(|leaf| {
            leaf.path.len() == path.len()
                && leaf.path.iter().zip(path).all(|(a, b)| a == b)
        })
    }
}

/// Outcome of inspecting a suffix tail of a Parquet file.
pub enum FooterParse {
    Complete(FileMetaData),
    NeedBytes { offset: u64, length: u64 },
}

/// Parse a Parquet `FileMetaData` from a suffix slice `tail` ending at `file_size`.
pub fn parse_footer_from_tail(tail: &[u8], file_size: u64) -> Result<FooterParse, ParquetError> {
    if file_size < 12 {
        return Err(ParquetError::Format(format!(
            "Parquet file too small ({file_size} bytes)"
        )));
    }
    if tail.len() < 8 {
        return Err(ParquetError::Format("Parquet tail buffer < 8 bytes".into()));
    }
    if &tail[tail.len() - 4..] != PARQUET_MAGIC {
        return Err(ParquetError::Format(
            "missing trailing PAR1 magic bytes".into(),
        ));
    }
    let meta_len = u32::from_le_bytes(
        tail[tail.len() - 8..tail.len() - 4]
            .try_into()
            .unwrap(),
    ) as usize;
    if meta_len == 0 || meta_len > MAX_FOOTER_METADATA_BYTES {
        return Err(ParquetError::Format(format!(
            "invalid Parquet footer length {meta_len} bytes"
        )));
    }
    let needed_tail = meta_len
        .checked_add(8)
        .ok_or_else(|| ParquetError::Format("footer length overflow".into()))?;
    if (needed_tail as u64) > file_size {
        return Err(ParquetError::Format(format!(
            "Parquet footer length {needed_tail} exceeds file size {file_size}"
        )));
    }
    if tail.len() < needed_tail {
        return Ok(FooterParse::NeedBytes {
            offset: file_size - needed_tail as u64,
            length: meta_len as u64,
        });
    }
    let meta_slice = &tail[tail.len() - needed_tail..tail.len() - 8];
    let meta = parse_file_metadata(meta_slice)?;
    Ok(FooterParse::Complete(meta))
}

pub fn parse_file_metadata(bytes: &[u8]) -> Result<FileMetaData, ParquetError> {
    let mut r = CompactReader::new(bytes);
    let mut version = 0i32;
    let mut schema = Vec::new();
    let mut num_rows = 0i64;
    let mut row_groups = Vec::new();
    let mut kv = HashMap::new();

    let mut last = 0i16;
    while let Some((fid, wire)) = r.read_field_header(&mut last)? {
        match (fid, wire) {
            (1, CompactType::I32) => version = r.read_i32()?,
            (2, CompactType::List) => {
                let (elem, count) = r.read_list_header()?;
                if elem != CompactType::Struct {
                    return Err(ParquetError::Thrift("schema list must contain structs".into()));
                }
                schema.reserve(count.min(4096));
                for _ in 0..count {
                    schema.push(read_schema_element(&mut r)?);
                }
            }
            (3, CompactType::I64) => num_rows = r.read_i64()?,
            (4, CompactType::List) => {
                let (elem, count) = r.read_list_header()?;
                if elem != CompactType::Struct {
                    return Err(ParquetError::Thrift("row_groups must contain structs".into()));
                }
                row_groups.reserve(count.min(4096));
                for _ in 0..count {
                    row_groups.push(read_row_group(&mut r)?);
                }
            }
            (5, CompactType::List) => {
                let (elem, count) = r.read_list_header()?;
                if elem != CompactType::Struct {
                    return Err(ParquetError::Thrift(
                        "key_value_metadata must contain structs".into(),
                    ));
                }
                for _ in 0..count {
                    let (k, v) = read_key_value(&mut r)?;
                    if let Some(val) = v {
                        kv.insert(k, val);
                    }
                }
            }
            (_, w) => r.skip_value(w)?,
        }
    }

    let leaves = build_leaves(&schema)?;
    Ok(FileMetaData {
        version,
        schema,
        leaves,
        num_rows,
        row_groups,
        key_value_metadata: kv,
    })
}

fn read_schema_element(r: &mut CompactReader<'_>) -> Result<SchemaElement, ParquetError> {
    let mut last = 0i16;
    let mut name = String::new();
    let mut physical_type = None;
    let mut type_length = None;
    let mut repetition = None;
    let mut num_children = None;
    let mut converted_type = None;
    let mut logical_type = None;

    while let Some((fid, wire)) = r.read_field_header(&mut last)? {
        match (fid, wire) {
            (1, CompactType::I32) => physical_type = Some(PhysicalType::from_i32(r.read_i32()?)?),
            (2, CompactType::I32) => type_length = Some(r.read_i32()?),
            (3, CompactType::I32) => repetition = Some(Repetition::from_i32(r.read_i32()?)?),
            (4, CompactType::Binary) => name = r.read_string()?,
            (5, CompactType::I32) => num_children = Some(r.read_i32()?),
            (6, CompactType::I32) => converted_type = Some(r.read_i32()?),
            (10, CompactType::Struct) => logical_type = Some(read_logical_type(r)?),
            (_, w) => r.skip_value(w)?,
        }
    }

    Ok(SchemaElement {
        name,
        physical_type,
        type_length,
        repetition,
        num_children,
        converted_type,
        logical_type,
    })
}

fn read_logical_type(r: &mut CompactReader<'_>) -> Result<LogicalType, ParquetError> {
    let mut last = 0i16;
    let mut out = LogicalType::Other;
    while let Some((fid, wire)) = r.read_field_header(&mut last)? {
        match (fid, wire) {
            (1, CompactType::Struct) => {
                r.skip_value(CompactType::Struct)?;
                out = LogicalType::String;
            }
            (2, CompactType::Struct) => {
                r.skip_value(CompactType::Struct)?;
                out = LogicalType::Map;
            }
            (3, CompactType::Struct) => {
                r.skip_value(CompactType::Struct)?;
                out = LogicalType::List;
            }
            (4, CompactType::Struct) => {
                r.skip_value(CompactType::Struct)?;
                out = LogicalType::Enum;
            }
            (5, CompactType::Struct) => {
                let mut dl = 0i16;
                let mut scale = 0i32;
                let mut precision = 0i32;
                while let Some((df, dw)) = r.read_field_header(&mut dl)? {
                    match (df, dw) {
                        (1, CompactType::I32) => scale = r.read_i32()?,
                        (2, CompactType::I32) => precision = r.read_i32()?,
                        (_, w) => r.skip_value(w)?,
                    }
                }
                out = LogicalType::Decimal { scale, precision };
            }
            (6, CompactType::Struct) => {
                r.skip_value(CompactType::Struct)?;
                out = LogicalType::Date;
            }
            (7, CompactType::Struct) => {
                r.skip_value(CompactType::Struct)?;
                out = LogicalType::Time;
            }
            (8, CompactType::Struct) => {
                r.skip_value(CompactType::Struct)?;
                out = LogicalType::Timestamp;
            }
            (10, CompactType::Struct) => {
                let mut il = 0i16;
                let mut bit_width = 32u8;
                let mut is_signed = true;
                while let Some((inf, inw)) = r.read_field_header(&mut il)? {
                    match (inf, inw) {
                        (1, CompactType::Byte) => bit_width = r.read_u8()?,
                        (2, CompactType::BoolTrue) => is_signed = true,
                        (2, CompactType::BoolFalse) => is_signed = false,
                        (_, w) => r.skip_value(w)?,
                    }
                }
                out = LogicalType::Integer {
                    bit_width,
                    is_signed,
                };
            }
            (11, CompactType::Struct) => {
                r.skip_value(CompactType::Struct)?;
                out = LogicalType::Unknown;
            }
            (12, CompactType::Struct) => {
                r.skip_value(CompactType::Struct)?;
                out = LogicalType::Json;
            }
            (13, CompactType::Struct) => {
                r.skip_value(CompactType::Struct)?;
                out = LogicalType::Bson;
            }
            (14, CompactType::Struct) => {
                r.skip_value(CompactType::Struct)?;
                out = LogicalType::Uuid;
            }
            (15, CompactType::Struct) => {
                r.skip_value(CompactType::Struct)?;
                out = LogicalType::Float16;
            }
            (_, w) => r.skip_value(w)?,
        }
    }
    Ok(out)
}

fn read_key_value(r: &mut CompactReader<'_>) -> Result<(String, Option<String>), ParquetError> {
    let mut last = 0i16;
    let mut key = String::new();
    let mut val = None;
    while let Some((fid, wire)) = r.read_field_header(&mut last)? {
        match (fid, wire) {
            (1, CompactType::Binary) => key = r.read_string()?,
            (2, CompactType::Binary) => val = Some(r.read_string()?),
            (_, w) => r.skip_value(w)?,
        }
    }
    Ok((key, val))
}

fn read_row_group(r: &mut CompactReader<'_>) -> Result<RowGroupMetaData, ParquetError> {
    let mut last = 0i16;
    let mut columns = Vec::new();
    let mut total_byte_size = 0i64;
    let mut num_rows = 0i64;

    while let Some((fid, wire)) = r.read_field_header(&mut last)? {
        match (fid, wire) {
            (1, CompactType::List) => {
                let (elem, count) = r.read_list_header()?;
                if elem != CompactType::Struct {
                    return Err(ParquetError::Thrift("columns must contain structs".into()));
                }
                columns.reserve(count.min(4096));
                for _ in 0..count {
                    columns.push(read_column_chunk(r)?);
                }
            }
            (2, CompactType::I64) => total_byte_size = r.read_i64()?,
            (3, CompactType::I64) => num_rows = r.read_i64()?,
            (_, w) => r.skip_value(w)?,
        }
    }

    Ok(RowGroupMetaData {
        columns,
        total_byte_size,
        num_rows,
    })
}

fn read_column_chunk(r: &mut CompactReader<'_>) -> Result<ColumnChunkMetaData, ParquetError> {
    let mut last = 0i16;
    let mut file_path = None;
    let mut file_offset = 0i64;
    let mut meta_data = None;
    while let Some((fid, wire)) = r.read_field_header(&mut last)? {
        match (fid, wire) {
            (1, CompactType::Binary) => file_path = Some(r.read_string()?),
            (2, CompactType::I64) => file_offset = r.read_i64()?,
            (3, CompactType::Struct) => meta_data = Some(read_column_metadata(r)?),
            (_, w) => r.skip_value(w)?,
        }
    }
    Ok(ColumnChunkMetaData {
        file_path,
        file_offset,
        meta_data,
    })
}

fn read_column_metadata(r: &mut CompactReader<'_>) -> Result<ColumnMetaData, ParquetError> {
    let mut last = 0i16;
    let mut physical_type = PhysicalType::ByteArray;
    let mut encodings = Vec::new();
    let mut path_in_schema = Vec::new();
    let mut codec = CompressionCodec::Uncompressed;
    let mut num_values = 0i64;
    let mut total_uncompressed_size = 0i64;
    let mut total_compressed_size = 0i64;
    let mut data_page_offset = 0i64;
    let mut index_page_offset = None;
    let mut dictionary_page_offset = None;
    let mut statistics = None;

    while let Some((fid, wire)) = r.read_field_header(&mut last)? {
        match (fid, wire) {
            (1, CompactType::I32) => physical_type = PhysicalType::from_i32(r.read_i32()?)?,
            (2, CompactType::List) => {
                let (elem, count) = r.read_list_header()?;
                if elem != CompactType::I32 {
                    return Err(ParquetError::Thrift("encodings list must be I32".into()));
                }
                for _ in 0..count {
                    encodings.push(Encoding::from_i32(r.read_i32()?)?);
                }
            }
            (3, CompactType::List) => {
                let (elem, count) = r.read_list_header()?;
                if elem != CompactType::Binary {
                    return Err(ParquetError::Thrift("path_in_schema must be Binary".into()));
                }
                for _ in 0..count {
                    path_in_schema.push(r.read_string()?);
                }
            }
            (4, CompactType::I32) => codec = CompressionCodec::from_i32(r.read_i32()?)?,
            (5, CompactType::I64) => num_values = r.read_i64()?,
            (6, CompactType::I64) => total_uncompressed_size = r.read_i64()?,
            (7, CompactType::I64) => total_compressed_size = r.read_i64()?,
            (9, CompactType::I64) => data_page_offset = r.read_i64()?,
            (10, CompactType::I64) => index_page_offset = Some(r.read_i64()?),
            (11, CompactType::I64) => dictionary_page_offset = Some(r.read_i64()?),
            (12, CompactType::Struct) => statistics = Some(read_statistics(r)?),
            (_, w) => r.skip_value(w)?,
        }
    }

    Ok(ColumnMetaData {
        physical_type,
        encodings,
        path_in_schema,
        codec,
        num_values,
        total_uncompressed_size,
        total_compressed_size,
        data_page_offset,
        index_page_offset,
        dictionary_page_offset,
        statistics,
    })
}

fn read_statistics(r: &mut CompactReader<'_>) -> Result<ColumnStats, ParquetError> {
    let mut last = 0i16;
    let mut old_max = None;
    let mut old_min = None;
    let mut max_value = None;
    let mut min_value = None;
    let mut null_count = None;

    while let Some((fid, wire)) = r.read_field_header(&mut last)? {
        match (fid, wire) {
            (1, CompactType::Binary) => old_max = Some(r.read_binary()?.to_vec()),
            (2, CompactType::Binary) => old_min = Some(r.read_binary()?.to_vec()),
            (3, CompactType::I64) => null_count = Some(r.read_i64()?),
            (5, CompactType::Binary) => max_value = Some(r.read_binary()?.to_vec()),
            (6, CompactType::Binary) => min_value = Some(r.read_binary()?.to_vec()),
            (_, w) => r.skip_value(w)?,
        }
    }

    Ok(ColumnStats {
        min_value: min_value.or(old_min),
        max_value: max_value.or(old_max),
        null_count,
    })
}

/// DFS traversal of `FileMetaData.schema` computing exact `(max_def_level, max_rep_level)` per leaf.
fn build_leaves(schema: &[SchemaElement]) -> Result<Vec<LeafColumn>, ParquetError> {
    if schema.is_empty() {
        return Ok(Vec::new());
    }
    let mut idx = 0usize;
    let mut leaves = Vec::new();
    let root_children = schema[0].num_children.unwrap_or(0).max(0) as usize;
    idx += 1;
    let mut path = Vec::new();
    for _ in 0..root_children {
        visit_schema_node(schema, &mut idx, 0, 0, &mut path, &mut leaves)?;
    }
    Ok(leaves)
}

fn visit_schema_node(
    schema: &[SchemaElement],
    idx: &mut usize,
    def_depth: u16,
    rep_depth: u16,
    path: &mut Vec<String>,
    leaves: &mut Vec<LeafColumn>,
) -> Result<(), ParquetError> {
    let elem = schema
        .get(*idx)
        .ok_or_else(|| ParquetError::Format("truncated Parquet schema tree".into()))?;
    *idx += 1;

    let (d, r) = match elem.repetition.unwrap_or(Repetition::Required) {
        Repetition::Required => (def_depth, rep_depth),
        Repetition::Optional => (def_depth + 1, rep_depth),
        Repetition::Repeated => (def_depth + 1, rep_depth + 1),
    };
    path.push(elem.name.clone());

    if let Some(n_kids) = elem.num_children
        && n_kids > 0
    {
        for _ in 0..(n_kids as usize) {
            visit_schema_node(schema, idx, d, r, path, leaves)?;
        }
    } else if let Some(ptype) = elem.physical_type {
        let leaf_index = leaves.len();
        leaves.push(LeafColumn {
            leaf_index,
            path: path.clone(),
            physical_type: ptype,
            type_length: elem.type_length,
            max_def_level: d,
            max_rep_level: r,
            converted_type: elem.converted_type,
            logical_type: elem.logical_type,
        });
    }

    path.pop();
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PageType {
    DataPage = 0,
    IndexPage = 1,
    DictionaryPage = 2,
    DataPageV2 = 3,
}

#[derive(Debug, Clone)]
pub enum PageHeaderKind {
    Data {
        num_values: usize,
        encoding: Encoding,
    },
    Dictionary {
        num_values: usize,
        encoding: Encoding,
    },
    DataV2 {
        num_values: usize,
        encoding: Encoding,
        def_levels_byte_len: usize,
        rep_levels_byte_len: usize,
        is_compressed: bool,
    },
    Other,
}

#[derive(Debug, Clone)]
pub struct PageHeader {
    pub page_type: PageType,
    pub uncompressed_page_size: usize,
    pub compressed_page_size: usize,
    pub kind: PageHeaderKind,
}

pub fn read_page_header(bytes: &[u8]) -> Result<(PageHeader, usize), ParquetError> {
    let mut r = CompactReader::new(bytes);
    let mut page_type = PageType::DataPage;
    let mut uncompressed_page_size = 0i32;
    let mut compressed_page_size = 0i32;
    let mut data_hdr = None;
    let mut dict_hdr = None;
    let mut v2_hdr = None;

    let mut last = 0i16;
    while let Some((fid, wire)) = r.read_field_header(&mut last)? {
        match (fid, wire) {
            (1, CompactType::I32) => {
                page_type = match r.read_i32()? {
                    0 => PageType::DataPage,
                    1 => PageType::IndexPage,
                    2 => PageType::DictionaryPage,
                    3 => PageType::DataPageV2,
                    other => {
                        return Err(ParquetError::Unsupported(format!(
                            "Parquet page type {other}"
                        )));
                    }
                };
            }
            (2, CompactType::I32) => uncompressed_page_size = r.read_i32()?,
            (3, CompactType::I32) => compressed_page_size = r.read_i32()?,
            (5, CompactType::Struct) => data_hdr = Some(read_data_page_header(&mut r)?),
            (7, CompactType::Struct) => dict_hdr = Some(read_dict_page_header(&mut r)?),
            (8, CompactType::Struct) => v2_hdr = Some(read_data_page_header_v2(&mut r)?),
            (_, w) => r.skip_value(w)?,
        }
    }

    if uncompressed_page_size < 0 || compressed_page_size < 0 {
        return Err(ParquetError::Format("negative Parquet page size".into()));
    }
    let kind = match page_type {
        PageType::DataPage => {
            let (num_values, encoding) = data_hdr.ok_or_else(|| {
                ParquetError::Format("missing data_page_header in DATA_PAGE".into())
            })?;
            PageHeaderKind::Data {
                num_values,
                encoding,
            }
        }
        PageType::DictionaryPage => {
            let (num_values, encoding) = dict_hdr.ok_or_else(|| {
                ParquetError::Format("missing dictionary_page_header".into())
            })?;
            PageHeaderKind::Dictionary {
                num_values,
                encoding,
            }
        }
        PageType::DataPageV2 => v2_hdr.ok_or_else(|| {
            ParquetError::Format("missing data_page_header_v2 in DATA_PAGE_V2".into())
        })?,
        PageType::IndexPage => PageHeaderKind::Other,
    };

    Ok((
        PageHeader {
            page_type,
            uncompressed_page_size: uncompressed_page_size as usize,
            compressed_page_size: compressed_page_size as usize,
            kind,
        },
        r.pos(),
    ))
}

fn read_data_page_header(r: &mut CompactReader<'_>) -> Result<(usize, Encoding), ParquetError> {
    let mut last = 0i16;
    let mut num_values = 0i32;
    let mut encoding = Encoding::Plain;
    while let Some((fid, wire)) = r.read_field_header(&mut last)? {
        match (fid, wire) {
            (1, CompactType::I32) => num_values = r.read_i32()?,
            (2, CompactType::I32) => encoding = Encoding::from_i32(r.read_i32()?)?,
            (_, w) => r.skip_value(w)?,
        }
    }
    Ok((num_values.max(0) as usize, encoding))
}

fn read_dict_page_header(r: &mut CompactReader<'_>) -> Result<(usize, Encoding), ParquetError> {
    let mut last = 0i16;
    let mut num_values = 0i32;
    let mut encoding = Encoding::Plain;
    while let Some((fid, wire)) = r.read_field_header(&mut last)? {
        match (fid, wire) {
            (1, CompactType::I32) => num_values = r.read_i32()?,
            (2, CompactType::I32) => encoding = Encoding::from_i32(r.read_i32()?)?,
            (_, w) => r.skip_value(w)?,
        }
    }
    Ok((num_values.max(0) as usize, encoding))
}

fn read_data_page_header_v2(r: &mut CompactReader<'_>) -> Result<PageHeaderKind, ParquetError> {
    let mut last = 0i16;
    let mut num_values = 0i32;
    let mut encoding = Encoding::Plain;
    let mut def_len = 0i32;
    let mut rep_len = 0i32;
    let mut is_compressed = true;
    while let Some((fid, wire)) = r.read_field_header(&mut last)? {
        match (fid, wire) {
            (1, CompactType::I32) => num_values = r.read_i32()?,
            (4, CompactType::I32) => encoding = Encoding::from_i32(r.read_i32()?)?,
            (5, CompactType::I32) => def_len = r.read_i32()?,
            (6, CompactType::I32) => rep_len = r.read_i32()?,
            (7, CompactType::BoolTrue) => is_compressed = true,
            (7, CompactType::BoolFalse) => is_compressed = false,
            (_, w) => r.skip_value(w)?,
        }
    }
    Ok(PageHeaderKind::DataV2 {
        num_values: num_values.max(0) as usize,
        encoding,
        def_levels_byte_len: def_len.max(0) as usize,
        rep_levels_byte_len: rep_len.max(0) as usize,
        is_compressed,
    })
}
