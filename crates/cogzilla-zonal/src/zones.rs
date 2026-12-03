#![forbid(unsafe_code)]
//! Pure-Rust, zero-`unsafe`, ranged FlatGeobuf (`.fgb`) & GeoParquet (`.parquet`/`.geoparquet`)
//! zone readers over `CogSource` (#731, #784).
//!
//! Fetches only the header/footer + intersecting spatial index nodes / RowGroups + projected
//! columns using [`coalesce_ranges`], enforcing `COGZILLA_MAX_ZONES_BYTES` across every read.

use std::collections::BTreeMap;

use bytes::Bytes;

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use cogzilla_io::CogSource;
use cogzilla_io::{ByteStore, IoError, RemoteValidator, TileByteReq, coalesce_ranges};
pub use crate::zone_types::{
    DefaultZoneStore, ZoneFeature, ZoneGeometry, ZoneReadMetrics, ZoneValue,
};
#[cfg(feature = "parquet")]
use crate::zones_parquet::{GeoparquetFeatureStream, GeoparquetZoneSource};

const MAGIC_FGB_V3: &[u8; 7] = b"fgb\x03fgb";
const MAGIC_PARQUET: &[u8; 4] = b"PAR1";
const INITIAL_PREFIX_LEN: u64 = 64 * 1024;
const MAX_HEADER_BYTES: u64 = 16 * 1024 * 1024;
const NODE_BYTES: usize = 40;
const LEAF_BATCH_TARGET_FEATURES: usize = 64;
const LEAF_BATCH_MAX_BYTES: u64 = 4 * 1024 * 1024;

/// FlatGeobuf column data types matching `header.fbs::ColumnType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ColumnType {
    Byte = 0,
    UByte = 1,
    Bool = 2,
    Short = 3,
    UShort = 4,
    Int = 5,
    UInt = 6,
    Long = 7,
    ULong = 8,
    Float = 9,
    Double = 10,
    String = 11,
    Json = 12,
    DateTime = 13,
    Binary = 14,
}

impl ColumnType {
    fn from_u8(v: u8) -> Option<Self> {
        Some(match v {
            0 => Self::Byte,
            1 => Self::UByte,
            2 => Self::Bool,
            3 => Self::Short,
            4 => Self::UShort,
            5 => Self::Int,
            6 => Self::UInt,
            7 => Self::Long,
            8 => Self::ULong,
            9 => Self::Float,
            10 => Self::Double,
            11 => Self::String,
            12 => Self::Json,
            13 => Self::DateTime,
            14 => Self::Binary,
            _ => return None,
        })
    }
}

/// FlatGeobuf geometry type codes matching `header.fbs::GeometryType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum GeometryType {
    Unknown = 0,
    Point = 1,
    LineString = 2,
    Polygon = 3,
    MultiPoint = 4,
    MultiLineString = 5,
    MultiPolygon = 6,
    GeometryCollection = 7,
}

impl GeometryType {
    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Point,
            2 => Self::LineString,
            3 => Self::Polygon,
            4 => Self::MultiPoint,
            5 => Self::MultiLineString,
            6 => Self::MultiPolygon,
            7 => Self::GeometryCollection,
            _ => Self::Unknown,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZoneColumn {
    pub name: String,
    pub col_type: u8,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZoneCrsMeta {
    pub org: Option<String>,
    pub code: i32,
    pub name: Option<String>,
    pub wkt: Option<String>,
    pub code_string: Option<String>,
}

#[derive(Debug, Clone)]
pub struct ZoneHeader {
    pub name: Option<String>,
    pub envelope: Option<[f64; 4]>,
    pub geometry_type: GeometryType,
    pub columns: Vec<ZoneColumn>,
    pub features_count: u64,
    pub index_node_size: u16,
    pub crs: Option<ZoneCrsMeta>,
    pub index_offset: u64,
    pub features_offset: u64,
    pub total_size: Option<u64>,
}

/// Format-agnostic zone CRS metadata across FlatGeobuf and GeoParquet.
#[derive(Debug, Clone)]
pub enum ZoneCrsInfo {
    Fgb(ZoneCrsMeta),
    #[cfg(feature = "parquet")]
    GeoParquet(cogzilla_parquet::GeoCrsState),
}

fn is_fgb_uri(uri: &str) -> bool {
    let base = uri.split(['?', '#']).next().unwrap_or(uri).trim();
    base.to_ascii_lowercase().ends_with(".fgb")
}

fn is_geoparquet_uri(uri: &str) -> bool {
    #[cfg(feature = "parquet")]
    {
        cogzilla_parquet::is_geoparquet_path(uri)
    }
    #[cfg(not(feature = "parquet"))]
    {
        let base = uri.split(['?', '#']).next().unwrap_or(uri).trim().to_ascii_lowercase();
        base.ends_with(".parquet") || base.ends_with(".geoparquet") || base.ends_with(".parq")
    }
}

use cogzilla_raster::bboxes_intersect;

// ============================================================================
// Pure-Rust, zero-`unsafe`, bounds-checked FlatBuffers reader helpers
// ============================================================================

#[inline]
fn read_array_at<const N: usize>(buf: &[u8], offset: usize, err: &str) -> Result<[u8; N], IoError> {
    let end = offset
        .checked_add(N)
        .ok_or_else(|| IoError::InvalidZone(err.into()))?;
    buf.get(offset..end)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| IoError::InvalidZone(err.into()))
}

#[derive(Clone, Copy)]
struct FbTable<'a> {
    buf: &'a [u8],
    pos: usize,
    vtable: usize,
    vtable_len: usize,
}

impl<'a> FbTable<'a> {
    fn root(buf: &'a [u8]) -> Result<Self, IoError> {
        if buf.len() < 8 {
            return Err(IoError::InvalidZone(
                "FlatBuffers payload truncated before root offset".into(),
            ));
        }
        let root_off = u32::from_le_bytes(read_array_at::<4>(
            buf,
            0,
            "FlatBuffers payload truncated before root offset",
        )?) as usize;
        Self::at(buf, root_off)
    }

    fn at(buf: &'a [u8], pos: usize) -> Result<Self, IoError> {
        let soff_bytes = pos
            .checked_add(4)
            .and_then(|end| buf.get(pos..end))
            .and_then(|s| <[u8; 4]>::try_from(s).ok())
            .ok_or_else(|| {
                IoError::InvalidZone(format!(
                    "FlatBuffers table offset {pos} out of bounds ({})",
                    buf.len()
                ))
            })?;
        let soff = i32::from_le_bytes(soff_bytes);
        let vtable_isize = (pos as isize).checked_sub(soff as isize).ok_or_else(|| {
            IoError::InvalidZone("FlatBuffers vtable offset underflow".into())
        })?;
        let vtable = usize::try_from(vtable_isize).map_err(|_| {
            IoError::InvalidZone("FlatBuffers vtable before buffer start".into())
        })?;
        if vtable.checked_add(4).is_none_or(|end| end > buf.len()) {
            return Err(IoError::InvalidZone(
                "FlatBuffers vtable header out of bounds".into(),
            ));
        }
        let vtable_len = u16::from_le_bytes(read_array_at::<2>(
            buf,
            vtable,
            "FlatBuffers vtable header out of bounds",
        )?) as usize;
        if vtable_len < 4 || vtable.checked_add(vtable_len).is_none_or(|end| end > buf.len()) {
            return Err(IoError::InvalidZone(
                "FlatBuffers vtable length out of bounds".into(),
            ));
        }
        Ok(Self {
            buf,
            pos,
            vtable,
            vtable_len,
        })
    }

    fn field_pos(&self, slot: usize) -> Option<usize> {
        let entry = 4 + slot * 2;
        if entry + 2 > self.vtable_len {
            return None;
        }
        let voff = self
            .buf
            .get(self.vtable + entry..self.vtable + entry + 2)
            .and_then(|s| <[u8; 2]>::try_from(s).ok())
            .map(u16::from_le_bytes)? as usize;
        if voff == 0 {
            return None;
        }
        let p = self.pos.checked_add(voff)?;
        (p < self.buf.len()).then_some(p)
    }

    fn get_u8(&self, slot: usize, default: u8) -> Result<u8, IoError> {
        let Some(p) = self.field_pos(slot) else {
            return Ok(default);
        };
        self.buf
            .get(p)
            .copied()
            .ok_or_else(|| IoError::InvalidZone("FlatBuffers u8 out of bounds".into()))
    }

    fn get_bool(&self, slot: usize, default: bool) -> Result<bool, IoError> {
        Ok(self.get_u8(slot, u8::from(default))? != 0)
    }

    fn get_u16(&self, slot: usize, default: u16) -> Result<u16, IoError> {
        let Some(p) = self.field_pos(slot) else {
            return Ok(default);
        };
        Ok(u16::from_le_bytes(read_array_at::<2>(
            self.buf,
            p,
            "FlatBuffers u16 out of bounds",
        )?))
    }

    fn get_i32(&self, slot: usize, default: i32) -> Result<i32, IoError> {
        let Some(p) = self.field_pos(slot) else {
            return Ok(default);
        };
        Ok(i32::from_le_bytes(read_array_at::<4>(
            self.buf,
            p,
            "FlatBuffers i32 out of bounds",
        )?))
    }

    fn get_u64(&self, slot: usize, default: u64) -> Result<u64, IoError> {
        let Some(p) = self.field_pos(slot) else {
            return Ok(default);
        };
        Ok(u64::from_le_bytes(read_array_at::<8>(
            self.buf,
            p,
            "FlatBuffers u64 out of bounds",
        )?))
    }

    fn follow_uoffset(&self, slot: usize) -> Result<Option<usize>, IoError> {
        let Some(p) = self.field_pos(slot) else {
            return Ok(None);
        };
        let off = u32::from_le_bytes(read_array_at::<4>(
            self.buf,
            p,
            "FlatBuffers uoffset out of bounds",
        )?) as usize;
        let target = p
            .checked_add(off)
            .ok_or_else(|| IoError::InvalidZone("FlatBuffers uoffset overflow".into()))?;
        if target > self.buf.len() {
            return Err(IoError::InvalidZone(
                "FlatBuffers indirect offset out of bounds".into(),
            ));
        }
        Ok(Some(target))
    }

    fn get_str(&self, slot: usize) -> Result<Option<String>, IoError> {
        let Some(target) = self.follow_uoffset(slot)? else {
            return Ok(None);
        };
        let len = u32::from_le_bytes(read_array_at::<4>(
            self.buf,
            target,
            "FlatBuffers string length out of bounds",
        )?) as usize;
        let bytes = self
            .buf
            .get(target + 4..target + 4 + len)
            .ok_or_else(|| IoError::InvalidZone("FlatBuffers string payload out of bounds".into()))?;
        let s = std::str::from_utf8(bytes)
            .map_err(|_| IoError::InvalidZone("FlatBuffers string is not valid UTF-8".into()))?;
        Ok(Some(s.to_string()))
    }

    fn get_table(&self, slot: usize) -> Result<Option<FbTable<'a>>, IoError> {
        let Some(target) = self.follow_uoffset(slot)? else {
            return Ok(None);
        };
        Self::at(self.buf, target).map(Some)
    }

    fn get_bytes_vec(&self, slot: usize) -> Result<Option<&'a [u8]>, IoError> {
        let Some(target) = self.follow_uoffset(slot)? else {
            return Ok(None);
        };
        let len = u32::from_le_bytes(read_array_at::<4>(
            self.buf,
            target,
            "FlatBuffers byte vector length out of bounds",
        )?) as usize;
        let end = target + 4 + len;
        let slice = self
            .buf
            .get(target + 4..end)
            .ok_or_else(|| IoError::InvalidZone("FlatBuffers byte vector payload out of bounds".into()))?;
        Ok(Some(slice))
    }

    fn get_u32_vec(&self, slot: usize) -> Result<Vec<u32>, IoError> {
        let Some(target) = self.follow_uoffset(slot)? else {
            return Ok(Vec::new());
        };
        let len = u32::from_le_bytes(read_array_at::<4>(
            self.buf,
            target,
            "FlatBuffers u32 vec len out of bounds",
        )?) as usize;
        let byte_len = len
            .checked_mul(4)
            .ok_or_else(|| IoError::InvalidZone("FlatBuffers u32 vec overflow".into()))?;
        let slice = self
            .buf
            .get(target + 4..target + 4 + byte_len)
            .ok_or_else(|| IoError::InvalidZone("FlatBuffers u32 vec payload out of bounds".into()))?;
        Ok(slice
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes)
            .collect())
    }

    fn get_f64_vec(&self, slot: usize) -> Result<Vec<f64>, IoError> {
        let Some(target) = self.follow_uoffset(slot)? else {
            return Ok(Vec::new());
        };
        let len = u32::from_le_bytes(read_array_at::<4>(
            self.buf,
            target,
            "FlatBuffers f64 vec len out of bounds",
        )?) as usize;
        let byte_len = len
            .checked_mul(8)
            .ok_or_else(|| IoError::InvalidZone("FlatBuffers f64 vec overflow".into()))?;
        let slice = self
            .buf
            .get(target + 4..target + 4 + byte_len)
            .ok_or_else(|| IoError::InvalidZone("FlatBuffers f64 vec payload out of bounds".into()))?;
        Ok(slice
            .as_chunks::<8>()
            .0
            .iter()
            .copied()
            .map(f64::from_le_bytes)
            .collect())
    }

    fn get_table_vec(&self, slot: usize) -> Result<Vec<FbTable<'a>>, IoError> {
        let Some(target) = self.follow_uoffset(slot)? else {
            return Ok(Vec::new());
        };
        let len = u32::from_le_bytes(read_array_at::<4>(
            self.buf,
            target,
            "FlatBuffers table vec len out of bounds",
        )?) as usize;
        let elem_bytes = len
            .checked_mul(4)
            .ok_or_else(|| IoError::InvalidZone("FlatBuffers table vec overflow".into()))?;
        let base = target + 4;
        let elem_slice = base
            .checked_add(elem_bytes)
            .and_then(|end| self.buf.get(base..end))
            .ok_or_else(|| {
                IoError::InvalidZone("FlatBuffers table vector offsets out of bounds".into())
            })?;
        let mut out = Vec::with_capacity(len);
        for (i, rel_bytes) in elem_slice.as_chunks::<4>().0.iter().copied().enumerate() {
            let elem_pos = base + i * 4;
            let rel = u32::from_le_bytes(rel_bytes) as usize;
            let tbl_pos = elem_pos
                .checked_add(rel)
                .ok_or_else(|| IoError::InvalidZone("FlatBuffers element offset overflow".into()))?;
            out.push(Self::at(self.buf, tbl_pos)?);
        }
        Ok(out)
    }
}

// ============================================================================
// Packed Hilbert R-Tree layout helpers
// ============================================================================

/// Compute `(start_node_idx, end_node_idx)` per level from root (`[0]`) down to leaves (`[last]`).
///
/// Follows the FlatGeobuf `PackedRTree::generateLevelBounds` specification (`do { ... } while (n > 1)`),
/// which always emits at least two levels (a root level and a leaf level) even when `num_items == 1`.
pub fn packed_rtree_level_bounds(num_items: u64, node_size: u16) -> Vec<(u64, u64)> {
    if num_items == 0 || node_size == 0 {
        return Vec::new();
    }
    let b = u64::from(node_size.max(2));
    let mut counts = Vec::new();
    let mut n = num_items;
    counts.push(n);
    loop {
        n = n.div_ceil(b);
        counts.push(n);
        if n <= 1 {
            break;
        }
    }
    counts.reverse(); // Top-down: root (1) .. leaves (num_items)
    let mut bounds = Vec::with_capacity(counts.len());
    let mut off = 0u64;
    for c in counts {
        bounds.push((off, off + c));
        off += c;
    }
    bounds
}

fn parse_columns(tables: &[FbTable<'_>]) -> Result<Vec<ZoneColumn>, IoError> {
    let mut cols = Vec::with_capacity(tables.len());
    for t in tables {
        let name = t.get_str(0)?.unwrap_or_default();
        let col_type = t.get_u8(1, ColumnType::String as u8)?;
        cols.push(ZoneColumn { name, col_type });
    }
    Ok(cols)
}

fn parse_header_bytes(
    hdr_buf: &[u8],
    index_offset: u64,
    total_size: Option<u64>,
) -> Result<ZoneHeader, IoError> {
    let tbl = FbTable::root(hdr_buf)?;
    let name = tbl.get_str(0)?;
    let env_vec = tbl.get_f64_vec(1)?;
    let envelope = (env_vec.len() >= 4).then(|| [env_vec[0], env_vec[1], env_vec[2], env_vec[3]]);
    let geometry_type = GeometryType::from_u8(tbl.get_u8(2, 0)?);
    let _has_z = tbl.get_bool(3, false)?;
    let _has_m = tbl.get_bool(4, false)?;
    let _has_t = tbl.get_bool(5, false)?;
    let _has_tm = tbl.get_bool(6, false)?;
    let col_tables = tbl.get_table_vec(7)?;
    let columns = parse_columns(&col_tables)?;
    let features_count = tbl.get_u64(8, 0)?;
    let index_node_size = tbl.get_u16(9, 16)?;
    let crs = if let Some(ct) = tbl.get_table(10)? {
        Some(ZoneCrsMeta {
            org: ct.get_str(0)?,
            code: ct.get_i32(1, 0)?,
            name: ct.get_str(2)?,
            wkt: ct.get_str(4)?,
            code_string: ct.get_str(5)?,
        })
    } else {
        None
    };

    let tree_nodes = packed_rtree_level_bounds(features_count, index_node_size)
        .last()
        .map_or(0u64, |&(_, end)| end);
    let features_offset = index_offset
        .checked_add(tree_nodes.saturating_mul(NODE_BYTES as u64))
        .ok_or_else(|| IoError::InvalidZone("FlatGeobuf tree size overflow".into()))?;

    Ok(ZoneHeader {
        name,
        envelope,
        geometry_type,
        columns,
        features_count,
        index_node_size,
        crs,
        index_offset,
        features_offset,
        total_size,
    })
}

fn parse_properties(
    raw: &[u8],
    columns: &[ZoneColumn],
) -> Result<BTreeMap<String, ZoneValue>, IoError> {
    let mut map = BTreeMap::new();
    let mut pos = 0usize;
    while pos + 2 <= raw.len() {
        let col_idx =
            u16::from_le_bytes(read_array_at::<2>(raw, pos, "truncated property index")?) as usize;
        pos += 2;
        let col = columns.get(col_idx).ok_or_else(|| {
            IoError::InvalidZone(format!(
                "property column index {col_idx} out of bounds ({})",
                columns.len()
            ))
        })?;
        let ty = ColumnType::from_u8(col.col_type).ok_or_else(|| {
            IoError::InvalidZone(format!("unknown FlatGeobuf column type {}", col.col_type))
        })?;
        let val = match ty {
            ColumnType::Byte => {
                let b = *raw
                    .get(pos)
                    .ok_or_else(|| IoError::InvalidZone("truncated Byte property".into()))?;
                pos += 1;
                ZoneValue::Int(i64::from(b as i8))
            }
            ColumnType::UByte => {
                let b = *raw
                    .get(pos)
                    .ok_or_else(|| IoError::InvalidZone("truncated UByte property".into()))?;
                pos += 1;
                ZoneValue::UInt(u64::from(b))
            }
            ColumnType::Bool => {
                let b = *raw
                    .get(pos)
                    .ok_or_else(|| IoError::InvalidZone("truncated Bool property".into()))?;
                pos += 1;
                ZoneValue::Bool(b != 0)
            }
            ColumnType::Short => {
                let b = read_array_at::<2>(raw, pos, "truncated Short property")?;
                pos += 2;
                ZoneValue::Int(i64::from(i16::from_le_bytes(b)))
            }
            ColumnType::UShort => {
                let b = read_array_at::<2>(raw, pos, "truncated UShort property")?;
                pos += 2;
                ZoneValue::UInt(u64::from(u16::from_le_bytes(b)))
            }
            ColumnType::Int => {
                let b = read_array_at::<4>(raw, pos, "truncated Int property")?;
                pos += 4;
                ZoneValue::Int(i64::from(i32::from_le_bytes(b)))
            }
            ColumnType::UInt => {
                let b = read_array_at::<4>(raw, pos, "truncated UInt property")?;
                pos += 4;
                ZoneValue::UInt(u64::from(u32::from_le_bytes(b)))
            }
            ColumnType::Long => {
                let b = read_array_at::<8>(raw, pos, "truncated Long property")?;
                pos += 8;
                ZoneValue::Int(i64::from_le_bytes(b))
            }
            ColumnType::ULong => {
                let b = read_array_at::<8>(raw, pos, "truncated ULong property")?;
                pos += 8;
                ZoneValue::UInt(u64::from_le_bytes(b))
            }
            ColumnType::Float => {
                let b = read_array_at::<4>(raw, pos, "truncated Float property")?;
                pos += 4;
                ZoneValue::Float(f64::from(f32::from_le_bytes(b)))
            }
            ColumnType::Double => {
                let b = read_array_at::<8>(raw, pos, "truncated Double property")?;
                pos += 8;
                ZoneValue::Float(f64::from_le_bytes(b))
            }
            ColumnType::String | ColumnType::DateTime => {
                let len =
                    u32::from_le_bytes(read_array_at::<4>(raw, pos, "truncated String len")?)
                        as usize;
                pos += 4;
                let sbytes = raw
                    .get(pos..pos + len)
                    .ok_or_else(|| IoError::InvalidZone("truncated String value".into()))?;
                pos += len;
                let s = std::str::from_utf8(sbytes)
                    .map_err(|_| IoError::InvalidZone("non-UTF8 String property".into()))?;
                ZoneValue::String(s.to_string())
            }
            ColumnType::Json => {
                let len =
                    u32::from_le_bytes(read_array_at::<4>(raw, pos, "truncated Json len")?)
                        as usize;
                pos += 4;
                let sbytes = raw
                    .get(pos..pos + len)
                    .ok_or_else(|| IoError::InvalidZone("truncated Json value".into()))?;
                pos += len;
                let s = std::str::from_utf8(sbytes)
                    .map_err(|_| IoError::InvalidZone("non-UTF8 Json property".into()))?;
                ZoneValue::Json(s.to_string())
            }
            ColumnType::Binary => {
                let len =
                    u32::from_le_bytes(read_array_at::<4>(raw, pos, "truncated Binary len")?)
                        as usize;
                pos += 4;
                if pos.checked_add(len).is_none_or(|e| e > raw.len()) {
                    return Err(IoError::InvalidZone("truncated Binary property".into()));
                }
                pos += len;
                ZoneValue::Null
            }
        };
        map.insert(col.name.clone(), val);
    }
    Ok(map)
}

fn split_xy_pairs(xy: &[f64]) -> Vec<[f64; 2]> {
    xy.chunks_exact(2).map(|c| [c[0], c[1]]).collect()
}

fn split_rings(xy: &[f64], ends: &[u32]) -> Result<Vec<Vec<[f64; 2]>>, IoError> {
    let pts = split_xy_pairs(xy);
    if ends.is_empty() {
        return Ok(if pts.is_empty() { Vec::new() } else { vec![pts] });
    }
    let mut rings = Vec::with_capacity(ends.len());
    let mut start = 0usize;
    for &end_u32 in ends {
        let end = end_u32 as usize;
        if end < start || end > pts.len() {
            return Err(IoError::InvalidZone(format!(
                "invalid FlatGeobuf geometry ring end {end} (len {})",
                pts.len()
            )));
        }
        rings.push(pts[start..end].to_vec());
        start = end;
    }
    Ok(rings)
}

fn parse_geometry(tbl: FbTable<'_>, default_type: GeometryType, depth: usize) -> Result<ZoneGeometry, IoError> {
    if depth > 8 {
        return Err(IoError::InvalidZone(
            "FlatGeobuf nested geometry depth exceeds limit".into(),
        ));
    }
    let gtype = {
        let raw_t = tbl.get_u8(6, 0)?;
        if raw_t == 0 {
            default_type
        } else {
            GeometryType::from_u8(raw_t)
        }
    };
    let ends = tbl.get_u32_vec(0)?;
    let xy = tbl.get_f64_vec(1)?;
    let parts = tbl.get_table_vec(7)?;

    match gtype {
        GeometryType::Point => {
            if xy.len() < 2 {
                Ok(ZoneGeometry::Null)
            } else {
                Ok(ZoneGeometry::Point([xy[0], xy[1]]))
            }
        }
        GeometryType::MultiPoint => Ok(ZoneGeometry::MultiPoint(split_xy_pairs(&xy))),
        GeometryType::LineString => Ok(ZoneGeometry::LineString(split_xy_pairs(&xy))),
        GeometryType::MultiLineString => Ok(ZoneGeometry::MultiLineString(split_rings(&xy, &ends)?)),
        GeometryType::Polygon => Ok(ZoneGeometry::Polygon(split_rings(&xy, &ends)?)),
        GeometryType::MultiPolygon => {
            if !parts.is_empty() {
                let mut polys = Vec::with_capacity(parts.len());
                for pt in parts {
                    match parse_geometry(pt, GeometryType::Polygon, depth + 1)? {
                        ZoneGeometry::Polygon(rings) => polys.push(rings),
                        ZoneGeometry::Null => {}
                        _ => {
                            return Err(IoError::InvalidZone(
                                "unexpected part type inside FlatGeobuf MultiPolygon".into(),
                            ));
                        }
                    }
                }
                Ok(ZoneGeometry::MultiPolygon(polys))
            } else if !xy.is_empty() {
                Ok(ZoneGeometry::MultiPolygon(vec![split_rings(&xy, &ends)?]))
            } else {
                Ok(ZoneGeometry::MultiPolygon(Vec::new()))
            }
        }
        GeometryType::GeometryCollection => {
            let mut geoms = Vec::with_capacity(parts.len());
            for pt in parts {
                geoms.push(parse_geometry(pt, GeometryType::Unknown, depth + 1)?);
            }
            Ok(ZoneGeometry::GeometryCollection(geoms))
        }
        GeometryType::Unknown => {
            if !parts.is_empty() {
                let mut geoms = Vec::with_capacity(parts.len());
                for pt in parts {
                    geoms.push(parse_geometry(pt, GeometryType::Unknown, depth + 1)?);
                }
                Ok(ZoneGeometry::GeometryCollection(geoms))
            } else if !ends.is_empty() || xy.len() >= 6 {
                Ok(ZoneGeometry::Polygon(split_rings(&xy, &ends)?))
            } else if xy.len() >= 2 {
                Ok(ZoneGeometry::Point([xy[0], xy[1]]))
            } else {
                Ok(ZoneGeometry::Null)
            }
        }
    }
}

fn parse_feature_bytes(
    feat_buf: &[u8],
    header: &ZoneHeader,
    id_field: Option<&str>,
) -> Result<ZoneFeature, IoError> {
    let tbl = FbTable::root(feat_buf)?;
    let geom = match tbl.get_table(0)? {
        Some(gt) => parse_geometry(gt, header.geometry_type, 0)?,
        None => ZoneGeometry::Null,
    };
    let feat_cols_tbls = tbl.get_table_vec(2)?;
    let cols_owned: Option<Vec<ZoneColumn>> = if !feat_cols_tbls.is_empty() {
        Some(parse_columns(&feat_cols_tbls)?)
    } else {
        None
    };
    let cols: &[ZoneColumn] = cols_owned.as_deref().unwrap_or(&header.columns);
    let properties = match tbl.get_bytes_vec(1)? {
        Some(raw_props) => parse_properties(raw_props, cols)?,
        None => BTreeMap::new(),
    };
    let id = id_field.and_then(|f| properties.get(f).cloned());
    Ok(ZoneFeature {
        id,
        properties,
        geometry: geom,
        srid: None,
    })
}

/// Unified cloud-native zone source dispatching FlatGeobuf (`.fgb`) and GeoParquet
/// (`.parquet` / `.geoparquet` / `.parq` / `PAR1` magic bytes).
#[allow(clippy::large_enum_variant)]
pub enum ZoneSource<S: ByteStore = DefaultZoneStore> {
    Fgb(FgbZoneSource<S>),
    #[cfg(feature = "parquet")]
    Geoparquet(GeoparquetZoneSource<S>),
}

impl<S: ByteStore> std::fmt::Debug for ZoneSource<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Fgb(s) => f.debug_tuple("ZoneSource::Fgb").field(s).finish(),
            #[cfg(feature = "parquet")]
            Self::Geoparquet(s) => f.debug_tuple("ZoneSource::Geoparquet").field(s).finish(),
        }
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl ZoneSource<CogSource> {
    /// Open a cloud-native zone source by URI extension or magic-byte sniffing.
    pub async fn open(
        source: CogSource,
        uri: &str,
        max_zones_bytes: u64,
    ) -> Result<Self, IoError> {
        Self::open_with_store(source, uri, max_zones_bytes).await
    }
}

impl<S: ByteStore> ZoneSource<S> {
    /// Open a cloud-native zone source from any [`ByteStore`] by URI extension or magic-byte sniffing.
    pub async fn open_with_store(
        store: S,
        uri: &str,
        max_zones_bytes: u64,
    ) -> Result<Self, IoError> {
        if is_geoparquet_uri(uri) {
            #[cfg(feature = "parquet")]
            {
                return GeoparquetZoneSource::open_with_store(store, uri, max_zones_bytes)
                    .await
                    .map(Self::Geoparquet);
            }
            #[cfg(not(feature = "parquet"))]
            {
                return Err(IoError::InvalidZone(
                    "GeoParquet zone support requires the `parquet` feature".into(),
                ));
            }
        }
        if is_fgb_uri(uri) {
            return FgbZoneSource::open_with_store(store, uri, max_zones_bytes)
                .await
                .map(Self::Fgb);
        }

        // Extensionless or presigned URL: sniff magic bytes via 1-RTT 64 KiB prefix read.
        let cap = if max_zones_bytes > 0 {
            max_zones_bytes
        } else {
            u64::MAX
        };
        let initial_end = INITIAL_PREFIX_LEN.min(cap);
        if initial_end < 12 {
            return Err(IoError::InvalidZone(format!(
                "max_zones_bytes ({max_zones_bytes}) too small to sniff zone header"
            )));
        }
        let rr = store.get_range(uri, 0, initial_end).await?;
        let bytes_read = rr.bytes.len() as u64;
        if max_zones_bytes > 0 && bytes_read > max_zones_bytes {
            return Err(IoError::InvalidZone(format!(
                "zone file read ({bytes_read} B) exceeds max_zones_bytes ({max_zones_bytes} B)"
            )));
        }
        let validator = (rr.etag.is_some() || rr.last_modified.is_some()).then(|| RemoteValidator {
            etag: rr.etag.clone(),
            last_modified: rr.last_modified.clone(),
        });
        let prefix = rr.bytes;
        if prefix.len() >= 4 && &prefix[0..4] == MAGIC_PARQUET {
            #[cfg(feature = "parquet")]
            {
                if rr.total_size.is_some_and(|tot| tot <= prefix.len() as u64) {
                    return GeoparquetZoneSource::open_from_full_prefix(
                        store,
                        uri.to_string(),
                        prefix,
                        validator,
                        max_zones_bytes,
                        bytes_read,
                        1,
                    )
                    .await
                    .map(Self::Geoparquet);
                }
                return GeoparquetZoneSource::open_with_budget(
                    store,
                    uri,
                    max_zones_bytes,
                    bytes_read,
                    1,
                    validator,
                )
                .await
                .map(Self::Geoparquet);
            }
            #[cfg(not(feature = "parquet"))]
            {
                return Err(IoError::InvalidZone(
                    "GeoParquet zone support requires the `parquet` feature".into(),
                ));
            }
        }
        if prefix.len() >= 12 && &prefix[0..7] == MAGIC_FGB_V3 {
            return FgbZoneSource::open_from_prefix(
                store,
                uri.to_string(),
                prefix,
                validator,
                rr.total_size,
                bytes_read,
                max_zones_bytes,
            )
            .await
            .map(Self::Fgb);
        }
        Err(IoError::InvalidZone(
            "zones_url is neither FlatGeobuf v3 nor GeoParquet (PAR1)".into(),
        ))
    }

    pub fn crs_info(&self) -> Option<ZoneCrsInfo> {
        match self {
            Self::Fgb(fgb) => fgb.header().crs.clone().map(ZoneCrsInfo::Fgb),
            #[cfg(feature = "parquet")]
            Self::Geoparquet(pq) => pq.geo_crs_state().cloned().map(ZoneCrsInfo::GeoParquet),
        }
    }

    pub fn file_bbox(&self) -> Option<[f64; 4]> {
        match self {
            Self::Fgb(fgb) => fgb.header().envelope,
            #[cfg(feature = "parquet")]
            Self::Geoparquet(pq) => pq.file_bbox(),
        }
    }

    pub fn metrics(&self) -> ZoneReadMetrics {
        match self {
            Self::Fgb(fgb) => fgb.metrics(),
            #[cfg(feature = "parquet")]
            Self::Geoparquet(pq) => pq.metrics(),
        }
    }

    pub async fn prepare_query(
        self,
        query_bbox: Option<[f64; 4]>,
        id_field: Option<&str>,
        columns: Option<&[String]>,
        max_features: usize,
    ) -> Result<ZoneFeatureStream<S>, IoError> {
        match self {
            Self::Fgb(fgb) => fgb
                .prepare_query_with_columns(query_bbox, id_field, columns, max_features)
                .await
                .map(ZoneFeatureStream::Fgb),
            #[cfg(feature = "parquet")]
            Self::Geoparquet(pq) => pq
                .prepare_query(query_bbox, id_field, columns, max_features)
                .await
                .map(ZoneFeatureStream::Geoparquet),
        }
    }
}

/// Format-agnostic async batch stream of zone features across FlatGeobuf and GeoParquet.
#[allow(clippy::large_enum_variant)]
pub enum ZoneFeatureStream<S: ByteStore = DefaultZoneStore> {
    Fgb(FgbFeatureStream<S>),
    #[cfg(feature = "parquet")]
    Geoparquet(GeoparquetFeatureStream<S>),
}

impl<S: ByteStore> std::fmt::Debug for ZoneFeatureStream<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Fgb(s) => f.debug_tuple("ZoneFeatureStream::Fgb").field(s).finish(),
            #[cfg(feature = "parquet")]
            Self::Geoparquet(s) => f.debug_tuple("ZoneFeatureStream::Geoparquet").field(s).finish(),
        }
    }
}

impl<S: ByteStore> ZoneFeatureStream<S> {
    pub fn metrics(&self) -> ZoneReadMetrics {
        match self {
            Self::Fgb(s) => s.metrics(),
            #[cfg(feature = "parquet")]
            Self::Geoparquet(s) => s.metrics(),
        }
    }

    pub fn matched_count_hint(&self) -> Option<usize> {
        match self {
            Self::Fgb(s) => s.matched_count_hint(),
            #[cfg(feature = "parquet")]
            Self::Geoparquet(s) => s.matched_count_hint(),
        }
    }

    pub async fn next_batch(&mut self) -> Result<Option<Vec<ZoneFeature>>, IoError> {
        match self {
            Self::Fgb(s) => s.next_batch().await,
            #[cfg(feature = "parquet")]
            Self::Geoparquet(s) => s.next_batch().await,
        }
    }
}

/// Ranged FlatGeobuf `.fgb` reader backed by any [`ByteStore`].
pub struct FgbZoneSource<S: ByteStore = DefaultZoneStore> {
    store: S,
    uri: String,
    header: ZoneHeader,
    prefix: Bytes,
    validator: Option<RemoteValidator>,
    max_zones_bytes: u64,
    metrics: ZoneReadMetrics,
}

impl<S: ByteStore> std::fmt::Debug for FgbZoneSource<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FgbZoneSource")
            .field("uri", &self.uri)
            .field("max_zones_bytes", &self.max_zones_bytes)
            .field("metrics", &self.metrics)
            .finish_non_exhaustive()
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl FgbZoneSource<CogSource> {
    /// Open and validate the FlatGeobuf header using a single 64 KiB prefix range read.
    pub async fn open(
        source: CogSource,
        uri: &str,
        max_zones_bytes: u64,
    ) -> Result<Self, IoError> {
        Self::open_with_store(source, uri, max_zones_bytes).await
    }
}

impl<S: ByteStore> FgbZoneSource<S> {
    /// Open and validate the FlatGeobuf header from any [`ByteStore`] using a single 64 KiB prefix range read.
    pub async fn open_with_store(
        store: S,
        uri: &str,
        max_zones_bytes: u64,
    ) -> Result<Self, IoError> {
        if is_geoparquet_uri(uri) {
            return Err(IoError::InvalidZone(
                "expected FlatGeobuf (.fgb) source; use ZoneSource::open for GeoParquet".into(),
            ));
        }

        let mut bytes_read = 0u64;
        let cap = if max_zones_bytes > 0 {
            max_zones_bytes
        } else {
            u64::MAX
        };
        let initial_end = INITIAL_PREFIX_LEN.min(cap);
        if initial_end < 12 {
            return Err(IoError::InvalidZone(format!(
                "max_zones_bytes ({max_zones_bytes}) too small to read FlatGeobuf header"
            )));
        }
        let rr = store.get_range(uri, 0, initial_end).await?;
        bytes_read = bytes_read.saturating_add(rr.bytes.len() as u64);
        if max_zones_bytes > 0 && bytes_read > max_zones_bytes {
            return Err(IoError::InvalidZone(format!(
                "zone file read ({bytes_read} B) exceeds max_zones_bytes ({max_zones_bytes} B)"
            )));
        }

        let validator = (rr.etag.is_some() || rr.last_modified.is_some()).then(|| RemoteValidator {
            etag: rr.etag.clone(),
            last_modified: rr.last_modified.clone(),
        });

        Self::open_from_prefix(
            store,
            uri.to_string(),
            rr.bytes,
            validator,
            rr.total_size,
            bytes_read,
            max_zones_bytes,
        )
        .await
    }

    pub(crate) async fn open_from_prefix(
        store: S,
        uri: String,
        mut prefix: Bytes,
        validator: Option<RemoteValidator>,
        total_size: Option<u64>,
        mut bytes_read: u64,
        max_zones_bytes: u64,
    ) -> Result<Self, IoError> {
        if prefix.len() >= 4 && &prefix[0..4] == MAGIC_PARQUET {
            return Err(IoError::InvalidZone(
                "expected FlatGeobuf (.fgb) magic bytes, got PAR1; use ZoneSource::open for GeoParquet".into(),
            ));
        }
        if prefix.len() < 12 || &prefix[0..7] != MAGIC_FGB_V3 {
            return Err(IoError::InvalidZone(
                "zones_url does not start with FlatGeobuf v3 magic header".into(),
            ));
        }

        let header_size = u32::from_le_bytes(read_array_at::<4>(
            &prefix,
            8,
            "zones_url does not start with FlatGeobuf v3 magic header",
        )?) as u64;
        if !(4..=MAX_HEADER_BYTES).contains(&header_size) {
            return Err(IoError::InvalidZone(format!(
                "invalid FlatGeobuf header size {header_size}"
            )));
        }
        let index_offset = 12u64 + header_size;
        if max_zones_bytes > 0 && index_offset > max_zones_bytes {
            return Err(IoError::InvalidZone(format!(
                "FlatGeobuf header ({index_offset} B) exceeds max_zones_bytes ({max_zones_bytes} B)"
            )));
        }
        let mut range_requests = 1usize;
        if (prefix.len() as u64) < index_offset {
            let start = prefix.len() as u64;
            let len = index_offset.saturating_sub(start);
            let extra = store
                .get_range_validated(&uri, start, len, validator.as_ref())
                .await?;
            bytes_read = bytes_read.saturating_add(extra.bytes.len() as u64);
            range_requests += 1;
            if max_zones_bytes > 0 && bytes_read > max_zones_bytes {
                return Err(IoError::InvalidZone(format!(
                    "zone read ({bytes_read} B) exceeds max_zones_bytes ({max_zones_bytes} B)"
                )));
            }
            let mut combined = Vec::with_capacity(prefix.len() + extra.bytes.len());
            combined.extend_from_slice(&prefix);
            combined.extend_from_slice(&extra.bytes);
            prefix = Bytes::from(combined);
            if (prefix.len() as u64) < index_offset {
                return Err(IoError::InvalidZone("truncated FlatGeobuf header".into()));
            }
        }

        let header = parse_header_bytes(&prefix[12..index_offset as usize], index_offset, total_size)?;
        Ok(Self {
            store,
            uri,
            header,
            prefix,
            validator,
            max_zones_bytes,
            metrics: ZoneReadMetrics {
                bytes_read,
                range_requests,
            },
        })
    }

    pub fn header(&self) -> &ZoneHeader {
        &self.header
    }

    pub fn metrics(&self) -> ZoneReadMetrics {
        self.metrics
    }

    /// Read byte range `[start, end)` either from the already-fetched 64 KiB `prefix` or via
    /// [`ByteStore::get_range_validated`], enforcing `COGZILLA_MAX_ZONES_BYTES`.
    async fn read_range(&mut self, start: u64, end: u64) -> Result<Bytes, IoError> {
        if start >= end {
            return Ok(Bytes::new());
        }
        let plen = self.prefix.len() as u64;
        if end <= plen {
            return Ok(self.prefix.slice(start as usize..end as usize));
        }
        let need = end - start;
        if self.max_zones_bytes > 0
            && self.metrics.bytes_read.saturating_add(need) > self.max_zones_bytes
        {
            return Err(IoError::InvalidZone(format!(
                "zone source read exceeds max_zones_bytes ({} B)",
                self.max_zones_bytes
            )));
        }
        let rr = self
            .store
            .get_range_validated(&self.uri, start, need, self.validator.as_ref())
            .await?;
        self.metrics.bytes_read = self.metrics.bytes_read.saturating_add(rr.bytes.len() as u64);
        self.metrics.range_requests += 1;
        if self.max_zones_bytes > 0 && self.metrics.bytes_read > self.max_zones_bytes {
            return Err(IoError::InvalidZone(format!(
                "zone source read ({} B) exceeds max_zones_bytes ({} B)",
                self.metrics.bytes_read, self.max_zones_bytes
            )));
        }
        Ok(rr.bytes)
    }

    /// Query matching features intersecting optional `query_bbox` (in the `.fgb`'s CRS), validating
    /// `id_field` against the schema and enforcing `max_features` on the **post-R-tree** matches.
    pub async fn prepare_query(
        self,
        query_bbox: Option<[f64; 4]>,
        id_field: Option<&str>,
        max_features: usize,
    ) -> Result<FgbFeatureStream<S>, IoError> {
        self.prepare_query_with_columns(query_bbox, id_field, None, max_features)
            .await
    }

    pub(crate) async fn prepare_query_with_columns(
        mut self,
        query_bbox: Option<[f64; 4]>,
        id_field: Option<&str>,
        columns: Option<&[String]>,
        max_features: usize,
    ) -> Result<FgbFeatureStream<S>, IoError> {
        if let Some(field) = id_field
            && !self.header.columns.iter().any(|c| c.name == field)
        {
            let avail: Vec<&str> = self.header.columns.iter().map(|c| c.name.as_str()).collect();
            return Err(IoError::InvalidZone(format!(
                "id_field '{field}' does not exist in FlatGeobuf columns {avail:?}"
            )));
        }
        let col_filter = if let Some(wanted) = columns {
            let avail: Vec<&str> = self.header.columns.iter().map(|c| c.name.as_str()).collect();
            for req in wanted {
                if !self.header.columns.iter().any(|c| &c.name == req) {
                    return Err(IoError::InvalidZone(format!(
                        "column '{req}' does not exist in FlatGeobuf columns {avail:?}"
                    )));
                }
            }
            Some(wanted.to_vec())
        } else {
            None
        };

        if let (Some(qb), Some(env)) = (query_bbox, self.header.envelope)
            && !bboxes_intersect(qb, env)
        {
            return Ok(FgbFeatureStream::empty(
                self,
                id_field.map(str::to_string),
                col_filter,
            ));
        }

        let n_feats = self.header.features_count;
        if self.header.index_node_size > 0 && n_feats > 0 {
            let levels = packed_rtree_level_bounds(n_feats, self.header.index_node_size);
            let b = u64::from(self.header.index_node_size.max(2));
            let leaf_lvl = levels.len() - 1;
            let (_leaves_start, leaves_end) = levels[leaf_lvl];

            // Active node index intervals within the current tree level `[start_node .. end_node)`
            let mut intervals: Vec<(u64, u64)> = vec![levels[0]];

            for lvl in 0..=leaf_lvl {
                let (lvl_start, lvl_end) = levels[lvl];
                let is_leaf = lvl == leaf_lvl;
                // Fetch intersecting node spans (+1 lookahead leaf when leaves so we always know feature end offsets!)
                let mut reqs: Vec<TileByteReq> = Vec::with_capacity(intervals.len());
                for (id, &(s, e)) in intervals.iter().enumerate() {
                    let fetch_e = if is_leaf { e.min(leaves_end).max(s) } else { e };
                    let extra_one = u64::from(is_leaf && fetch_e < leaves_end);
                    let node_start_byte = self.header.index_offset + s * (NODE_BYTES as u64);
                    let node_bytes = ((fetch_e - s + extra_one) as usize) * NODE_BYTES;
                    reqs.push(TileByteReq {
                        slot: id,
                        offset: node_start_byte,
                        len: node_bytes as u32,
                    });
                }

                let spans = coalesce_ranges(reqs, 32 * 1024, 4 * 1024 * 1024);
                let mut loaded_nodes: std::collections::HashMap<u64, ([f64; 4], u64)> =
                    std::collections::HashMap::new();

                for span in spans {
                    let bytes = self.read_range(span.start, span.end).await?;
                    for item in span.items {
                        let rel = (item.offset - span.start) as usize;
                        let slice = bytes.get(rel..rel + item.len as usize).ok_or_else(|| {
                            IoError::InvalidZone("truncated FlatGeobuf R-tree node range".into())
                        })?;
                        let first_node = (item.offset - self.header.index_offset) / (NODE_BYTES as u64);
                        for (k, chunk) in slice.as_chunks::<NODE_BYTES>().0.iter().enumerate() {
                            let idx = first_node + (k as u64);
                            let (words, _) = chunk.as_chunks::<8>();
                            let minx = f64::from_le_bytes(words[0]);
                            let miny = f64::from_le_bytes(words[1]);
                            let maxx = f64::from_le_bytes(words[2]);
                            let maxy = f64::from_le_bytes(words[3]);
                            let off = u64::from_le_bytes(words[4]);
                            loaded_nodes.insert(idx, ([minx, miny, maxx, maxy], off));
                        }
                    }
                }

                if !is_leaf {
                    let (next_start, next_end) = levels[lvl + 1];
                    let mut next_intervals: Vec<(u64, u64)> = Vec::new();
                    for &(s, e) in &intervals {
                        for node_idx in s..e.min(lvl_end) {
                            let Some(&(bbox, _)) = loaded_nodes.get(&node_idx) else {
                                continue;
                            };
                            if let Some(qb) = query_bbox
                                && !bboxes_intersect(bbox, qb)
                            {
                                continue;
                            }
                            let k = node_idx - lvl_start;
                            let cs = next_start + k * b;
                            let ce = (next_start + (k + 1) * b).min(next_end);
                            if cs < ce {
                                if let Some(last) = next_intervals.last_mut()
                                    && cs <= last.1
                                {
                                    last.1 = last.1.max(ce);
                                } else {
                                    next_intervals.push((cs, ce));
                                }
                            }
                        }
                    }
                    if next_intervals.is_empty() {
                        return Ok(FgbFeatureStream::empty(
                            self,
                            id_field.map(str::to_string),
                            col_filter,
                        ));
                    }
                    intervals = next_intervals;
                } else {
                    // Leaf level: emit matched feature spans `(abs_start, Option<abs_end>)`
                    let mut feat_spans: Vec<(u64, Option<u64>)> = Vec::new();
                    for &(s, e) in &intervals {
                        for leaf_idx in s..e.min(leaves_end) {
                            let Some(&(bbox, rel_off)) = loaded_nodes.get(&leaf_idx) else {
                                continue;
                            };
                            if let Some(qb) = query_bbox
                                && !bboxes_intersect(bbox, qb)
                            {
                                continue;
                            }
                            let abs_start = self.header.features_offset + rel_off;
                            let abs_end = if leaf_idx + 1 < leaves_end {
                                loaded_nodes
                                    .get(&(leaf_idx + 1))
                                    .map(|&(_, next_rel)| self.header.features_offset + next_rel)
                            } else {
                                self.header.total_size
                            };
                            feat_spans.push((abs_start, abs_end));
                        }
                    }
                    if max_features > 0 && feat_spans.len() > max_features {
                        return Err(IoError::InvalidZone(format!(
                            "matching zones ({}) exceed max_features limit ({max_features})",
                            feat_spans.len()
                        )));
                    }
                    return Ok(FgbFeatureStream::indexed(
                        self,
                        id_field.map(str::to_string),
                        col_filter,
                        feat_spans,
                    ));
                }
            }
            Ok(FgbFeatureStream::empty(
                self,
                id_field.map(str::to_string),
                col_filter,
            ))
        } else {
            // Unindexed `.fgb` (`index_node_size == 0`) — sequential stream from `features_offset`.
            Ok(FgbFeatureStream::sequential(
                self,
                id_field.map(str::to_string),
                col_filter,
                query_bbox,
                max_features,
            ))
        }
    }
}

enum StreamPlan {
    Empty,
    Indexed {
        spans: Vec<(u64, Option<u64>)>,
        cursor: usize,
    },
    Sequential {
        offset: u64,
        query_bbox: Option<[f64; 4]>,
        max_features: usize,
        yielded: usize,
    },
}

/// Async batch stream of matched FlatGeobuf features.
pub struct FgbFeatureStream<S: ByteStore = DefaultZoneStore> {
    reader: FgbZoneSource<S>,
    id_field: Option<String>,
    columns_filter: Option<Vec<String>>,
    plan: StreamPlan,
}

impl<S: ByteStore> std::fmt::Debug for FgbFeatureStream<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FgbFeatureStream")
            .field("reader", &self.reader)
            .field("id_field", &self.id_field)
            .finish_non_exhaustive()
    }
}

impl<S: ByteStore> FgbFeatureStream<S> {
    fn empty(
        reader: FgbZoneSource<S>,
        id_field: Option<String>,
        columns_filter: Option<Vec<String>>,
    ) -> Self {
        Self {
            reader,
            id_field,
            columns_filter,
            plan: StreamPlan::Empty,
        }
    }

    fn indexed(
        reader: FgbZoneSource<S>,
        id_field: Option<String>,
        columns_filter: Option<Vec<String>>,
        spans: Vec<(u64, Option<u64>)>,
    ) -> Self {
        let plan = if spans.is_empty() {
            StreamPlan::Empty
        } else {
            StreamPlan::Indexed { spans, cursor: 0 }
        };
        Self {
            reader,
            id_field,
            columns_filter,
            plan,
        }
    }

    fn sequential(
        reader: FgbZoneSource<S>,
        id_field: Option<String>,
        columns_filter: Option<Vec<String>>,
        query_bbox: Option<[f64; 4]>,
        max_features: usize,
    ) -> Self {
        let off = reader.header.features_offset;
        Self {
            reader,
            id_field,
            columns_filter,
            plan: StreamPlan::Sequential {
                offset: off,
                query_bbox,
                max_features,
                yielded: 0,
            },
        }
    }

    pub fn header(&self) -> &ZoneHeader {
        self.reader.header()
    }

    pub fn metrics(&self) -> ZoneReadMetrics {
        self.reader.metrics()
    }

    pub fn matched_count_hint(&self) -> Option<usize> {
        match &self.plan {
            StreamPlan::Empty => Some(0),
            StreamPlan::Indexed { spans, .. } => Some(spans.len()),
            StreamPlan::Sequential { .. } => None,
        }
    }

    /// Fetch and decode the next batch of matching features (`None` when exhausted).
    pub async fn next_batch(&mut self) -> Result<Option<Vec<ZoneFeature>>, IoError> {
        let out = self.next_batch_inner().await?;
        if let (Some(filter), Some(feats)) = (self.columns_filter.as_ref(), out.as_ref()) {
            let mut filtered = Vec::with_capacity(feats.len());
            for f in feats {
                let mut f2 = f.clone();
                f2.properties.retain(|k, _| filter.iter().any(|c| c == k));
                filtered.push(f2);
            }
            return Ok(Some(filtered));
        }
        Ok(out)
    }

    async fn next_batch_inner(&mut self) -> Result<Option<Vec<ZoneFeature>>, IoError> {
        match &mut self.plan {
            StreamPlan::Empty => Ok(None),
            StreamPlan::Indexed { spans, cursor } => {
                if *cursor >= spans.len() {
                    return Ok(None);
                }
                let batch_end = (*cursor + LEAF_BATCH_TARGET_FEATURES).min(spans.len());
                let slice = &spans[*cursor..batch_end];
                *cursor = batch_end;

                let mut reqs = Vec::with_capacity(slice.len());
                let mut tail_unknown = Vec::new();
                for (i, &(s, e_opt)) in slice.iter().enumerate() {
                    if let Some(e) = e_opt
                        && e > s
                    {
                        reqs.push(TileByteReq {
                            slot: i,
                            offset: s,
                            len: (e - s).min(64 * 1024 * 1024) as u32,
                        });
                    } else {
                        tail_unknown.push((i, s));
                    }
                }

                let mut raw_feats: Vec<Option<Bytes>> = vec![None; slice.len()];
                if !reqs.is_empty() {
                    for cspan in coalesce_ranges(reqs, 64 * 1024, LEAF_BATCH_MAX_BYTES) {
                        let bytes = self.reader.read_range(cspan.start, cspan.end).await?;
                        for item in cspan.items {
                            let rel = (item.offset - cspan.start) as usize;
                            let end = rel + item.len as usize;
                            if end > bytes.len() {
                                return Err(IoError::InvalidZone(
                                    "truncated FlatGeobuf feature bytes".into(),
                                ));
                            }
                            raw_feats[item.slot] = Some(bytes.slice(rel..end));
                        }
                    }
                }
                for (i, s) in tail_unknown {
                    let probe_len = 64 * 1024u64;
                    let end_probe = match self.reader.header.total_size {
                        Some(tot) => tot.min(s + probe_len),
                        None => s + probe_len,
                    };
                    let head = self.reader.read_range(s, end_probe).await?;
                    if head.len() < 4 {
                        return Err(IoError::InvalidZone(
                            "truncated trailing FlatGeobuf feature".into(),
                        ));
                    }
                    let flen = u32::from_le_bytes(read_array_at::<4>(
                        &head,
                        0,
                        "truncated trailing FlatGeobuf feature",
                    )?) as u64;
                    let need = 4 + flen;
                    if (head.len() as u64) >= need {
                        raw_feats[i] = Some(head.slice(..need as usize));
                    } else {
                        let rest = self
                            .reader
                            .read_range(s + head.len() as u64, s + need)
                            .await?;
                        let mut full = Vec::with_capacity(need as usize);
                        full.extend_from_slice(&head);
                        full.extend_from_slice(&rest);
                        raw_feats[i] = Some(Bytes::from(full));
                    }
                }

                let mut out = Vec::with_capacity(slice.len());
                for raw_opt in raw_feats {
                    let Some(raw) = raw_opt else { continue };
                    if raw.len() < 4 {
                        return Err(IoError::InvalidZone(
                            "FlatGeobuf feature shorter than 4-byte length prefix".into(),
                        ));
                    }
                    let flen = u32::from_le_bytes(read_array_at::<4>(
                        &raw,
                        0,
                        "FlatGeobuf feature shorter than 4-byte length prefix",
                    )?) as usize;
                    if 4 + flen > raw.len() {
                        return Err(IoError::InvalidZone(
                            "FlatGeobuf feature payload truncated".into(),
                        ));
                    }
                    out.push(parse_feature_bytes(
                        &raw[4..4 + flen],
                        &self.reader.header,
                        self.id_field.as_deref(),
                    )?);
                }
                Ok(Some(out))
            }
            StreamPlan::Sequential {
                offset,
                query_bbox,
                max_features,
                yielded,
            } => {
                let mut batch = Vec::new();
                while batch.len() < LEAF_BATCH_TARGET_FEATURES {
                    let end = match self.reader.header.total_size {
                        Some(tot) => {
                            if *offset >= tot {
                                break;
                            }
                            tot.min(*offset + 1024 * 1024)
                        }
                        None => *offset + 1024 * 1024,
                    };
                    let buf = self.reader.read_range(*offset, end).await?;
                    if buf.is_empty() {
                        break;
                    }
                    let mut pos = 0usize;
                    let mut advanced_any = false;
                    while pos + 4 <= buf.len() {
                        let flen = u32::from_le_bytes(read_array_at::<4>(
                            &buf,
                            pos,
                            "truncated FlatGeobuf sequential feature length",
                        )?) as usize;
                        if flen < 4 {
                            return Err(IoError::InvalidZone(
                                "invalid FlatGeobuf sequential feature length".into(),
                            ));
                        }
                        if pos + 4 + flen > buf.len() {
                            if !advanced_any {
                                let abs_end = *offset + 4 + (flen as u64);
                                let full = self.reader.read_range(*offset, abs_end).await?;
                                if full.len() < 4 + flen {
                                    return Err(IoError::InvalidZone(
                                        "truncated FlatGeobuf sequential feature".into(),
                                    ));
                                }
                                let feat = parse_feature_bytes(
                                    &full[4..4 + flen],
                                    &self.reader.header,
                                    self.id_field.as_deref(),
                                )?;
                                *offset = abs_end;
                                let keep = match (*query_bbox, feat.geometry.bbox()) {
                                    (Some(qb), Some(fb)) => bboxes_intersect(qb, fb),
                                    (Some(_), None) => false,
                                    (None, _) => true,
                                };
                                if keep {
                                    *yielded += 1;
                                    if *max_features > 0 && *yielded > *max_features {
                                        return Err(IoError::InvalidZone(format!(
                                            "matching zones exceed max_features limit ({max_features})"
                                        )));
                                    }
                                    batch.push(feat);
                                }
                                advanced_any = true;
                            }
                            break;
                        }
                        let feat = parse_feature_bytes(
                            &buf[pos + 4..pos + 4 + flen],
                            &self.reader.header,
                            self.id_field.as_deref(),
                        )?;
                        pos += 4 + flen;
                        *offset += 4 + (flen as u64);
                        advanced_any = true;
                        let keep = match (*query_bbox, feat.geometry.bbox()) {
                            (Some(qb), Some(fb)) => bboxes_intersect(qb, fb),
                            (Some(_), None) => false,
                            (None, _) => true,
                        };
                        if keep {
                            *yielded += 1;
                            if *max_features > 0 && *yielded > *max_features {
                                return Err(IoError::InvalidZone(format!(
                                    "matching zones exceed max_features limit ({max_features})"
                                )));
                            }
                            batch.push(feat);
                            if batch.len() >= LEAF_BATCH_TARGET_FEATURES {
                                break;
                            }
                        }
                    }
                    if !advanced_any || (buf.len() as u64) < (end - *offset + pos as u64) {
                        break;
                    }
                }
                if batch.is_empty() {
                    Ok(None)
                } else {
                    Ok(Some(batch))
                }
            }
        }
    }
}

// ============================================================================
// Canonical GeoJSON / GeoJSONSeq -> ZoneFeature / ZoneGeometry / ZoneValue
// ============================================================================

const MAX_GEOJSON_GEOM_DEPTH: usize = 8;

/// Convert a [`serde_json::Value`] into a typed [`ZoneValue`].
///
/// Non-finite or out-of-range numeric values map to [`ZoneValue::Null`].
pub fn json_to_zone_value(val: &serde_json::Value) -> ZoneValue {
    match val {
        serde_json::Value::Null => ZoneValue::Null,
        serde_json::Value::Bool(b) => ZoneValue::Bool(*b),
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                ZoneValue::Int(i)
            } else if let Some(u) = n.as_u64() {
                ZoneValue::UInt(u)
            } else if let Some(f) = n.as_f64().filter(|f| f.is_finite()) {
                ZoneValue::Float(f)
            } else {
                ZoneValue::Null
            }
        }
        serde_json::Value::String(s) => ZoneValue::String(s.clone()),
        other => ZoneValue::String(other.to_string()),
    }
}

fn parse_json_xy_pair(v: &serde_json::Value) -> Option<[f64; 2]> {
    let arr = v.as_array()?;
    if arr.len() < 2 {
        return None;
    }
    let x = arr[0].as_f64()?;
    let y = arr[1].as_f64()?;
    (x.is_finite() && y.is_finite()).then_some([x, y])
}

fn parse_json_xy_ring(v: &serde_json::Value) -> Vec<[f64; 2]> {
    v.as_array()
        .map(|a| a.iter().filter_map(parse_json_xy_pair).collect())
        .unwrap_or_default()
}

fn parse_json_xy_rings(v: &serde_json::Value) -> Vec<Vec<[f64; 2]>> {
    v.as_array()
        .map(|a| a.iter().map(parse_json_xy_ring).collect())
        .unwrap_or_default()
}

fn json_to_zone_geometry_depth(geom: &serde_json::Value, depth: usize) -> ZoneGeometry {
    if depth > MAX_GEOJSON_GEOM_DEPTH {
        return ZoneGeometry::Null;
    }
    let Some(obj) = geom.as_object() else {
        return ZoneGeometry::Null;
    };
    let gtype = obj.get("type").and_then(|v| v.as_str()).unwrap_or("");
    let coords = obj.get("coordinates");
    match gtype {
        "Point" => coords
            .and_then(parse_json_xy_pair)
            .map(ZoneGeometry::Point)
            .unwrap_or(ZoneGeometry::Null),
        "MultiPoint" => coords
            .map(|c| ZoneGeometry::MultiPoint(parse_json_xy_ring(c)))
            .unwrap_or(ZoneGeometry::Null),
        "LineString" => coords
            .map(|c| ZoneGeometry::LineString(parse_json_xy_ring(c)))
            .unwrap_or(ZoneGeometry::Null),
        "MultiLineString" => coords
            .map(|c| ZoneGeometry::MultiLineString(parse_json_xy_rings(c)))
            .unwrap_or(ZoneGeometry::Null),
        "Polygon" => coords
            .map(|c| ZoneGeometry::Polygon(parse_json_xy_rings(c)))
            .unwrap_or(ZoneGeometry::Null),
        "MultiPolygon" => coords
            .and_then(|c| c.as_array())
            .map(|polys| {
                ZoneGeometry::MultiPolygon(polys.iter().map(parse_json_xy_rings).collect())
            })
            .unwrap_or(ZoneGeometry::Null),
        "GeometryCollection" => obj
            .get("geometries")
            .and_then(|g| g.as_array())
            .map(|geoms| {
                ZoneGeometry::GeometryCollection(
                    geoms
                        .iter()
                        .map(|g| json_to_zone_geometry_depth(g, depth + 1))
                        .collect(),
                )
            })
            .unwrap_or(ZoneGeometry::Null),
        _ => ZoneGeometry::Null,
    }
}

/// Convert a GeoJSON geometry object (all 7 RFC 7946 geometry types) into a [`ZoneGeometry`].
pub fn json_to_zone_geometry(geom: &serde_json::Value) -> ZoneGeometry {
    json_to_zone_geometry_depth(geom, 0)
}

fn parse_geojson_feature(val: &serde_json::Value, fallback_id: Option<ZoneValue>) -> ZoneFeature {
    let geometry = val
        .get("geometry")
        .map(json_to_zone_geometry)
        .unwrap_or(ZoneGeometry::Null);
    let mut properties = BTreeMap::new();
    if let Some(map) = val.get("properties").and_then(|p| p.as_object()) {
        for (k, v) in map {
            properties.insert(k.clone(), json_to_zone_value(v));
        }
    }
    let id = val.get("id").map(json_to_zone_value).or(fallback_id);
    ZoneFeature {
        id,
        properties,
        geometry,
        srid: None,
    }
}

/// Convert a parsed GeoJSON value (`FeatureCollection`, `Feature`, or bare `Geometry`) into
/// [`ZoneFeature`]s.
pub fn geojson_value_to_zone_features(
    val: &serde_json::Value,
) -> Result<Vec<ZoneFeature>, IoError> {
    let mut out = Vec::new();
    match val.get("type").and_then(|v| v.as_str()) {
        Some("FeatureCollection") => {
            let feats = val
                .get("features")
                .and_then(|v| v.as_array())
                .ok_or_else(|| {
                    IoError::InvalidZone("FeatureCollection missing 'features' array".into())
                })?;
            out.reserve(feats.len());
            for (idx, f) in feats.iter().enumerate() {
                out.push(parse_geojson_feature(f, Some(ZoneValue::UInt(idx as u64))));
            }
        }
        Some("Feature") => {
            out.push(parse_geojson_feature(val, None));
        }
        Some(_) => {
            out.push(ZoneFeature {
                id: None,
                properties: BTreeMap::new(),
                geometry: json_to_zone_geometry(val),
                srid: None,
            });
        }
        None => {
            return Err(IoError::InvalidZone(
                "GeoJSON object missing 'type' field".into(),
            ));
        }
    }
    Ok(out)
}

/// Parse GeoJSON (`FeatureCollection`, `Feature`, or bare `Geometry`) or GeoJSONSeq / NDJSON
/// (RFC 8142, optional `\u{001e}` record separator) into [`ZoneFeature`]s, optionally filtering
/// by `query_bbox`.
pub fn geojson_str_to_zone_features(
    text: &str,
    query_bbox: Option<[f64; 4]>,
) -> Result<Vec<ZoneFeature>, IoError> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
        geojson_value_to_zone_features(&val)?
    } else {
        let mut seq = Vec::new();
        for line in trimmed.lines() {
            let l = line.trim().trim_start_matches('\u{001e}');
            if l.is_empty() {
                continue;
            }
            let val: serde_json::Value = serde_json::from_str(l)
                .map_err(|e| IoError::InvalidZone(format!("invalid GeoJSONSeq line: {e}")))?;
            seq.extend(geojson_value_to_zone_features(&val)?);
        }
        seq
    };
    if let Some(qb) = query_bbox {
        out.retain(|f| f.geometry.bbox().is_some_and(|gb| bboxes_intersect(gb, qb)));
    }
    Ok(out)
}

/// Minimal in-memory FlatGeobuf v3 + packed Hilbert R-tree writer helper for tests (available to
/// downstream integration tests via `cogzilla_zonal::zones::test_fgb_builder` when the `test-util`
/// feature is enabled).
#[cfg(any(test, feature = "test-util"))]
pub mod test_fgb_builder {
    use super::*;

    // Standard bottom-up FlatBuffer table encoder (`data written right-to-left`).
    fn finish_fb_with_table<F>(build: F) -> Vec<u8>
    where
        F: FnOnce(&mut RevFb) -> usize,
    {
        let mut r = RevFb { buf: Vec::new() };
        let root = build(&mut r);
        r.finish(root)
    }

    struct RevFb {
        // Stores bytes in reverse order; `finish` reverses once or builds from back!
        // Simpler: hold chunks or grow from end of a vec using a cursor! Even cleaner: just store `tail: Vec<u8>` reversed at the end!
        buf: Vec<u8>,
    }

    impl RevFb {
        fn cur_off(&self) -> usize {
            self.buf.len()
        }

        fn align(&mut self, a: usize) {
            while !self.buf.len().is_multiple_of(a) {
                self.buf.push(0);
            }
        }

        fn write_bytes_rev(&mut self, b: &[u8]) {
            for &byte in b.iter().rev() {
                self.buf.push(byte);
            }
        }

        fn pad_to_align_after(&mut self, payload_len: usize, align: usize) {
            let rem = (self.buf.len() + payload_len) % align;
            if rem != 0 {
                for _ in 0..(align - rem) {
                    self.buf.push(0);
                }
            }
        }

        fn push_str(&mut self, s: &str) -> usize {
            self.pad_to_align_after(s.len() + 1, 4);
            self.buf.push(0); // null terminator
            self.write_bytes_rev(s.as_bytes());
            self.write_bytes_rev(&(s.len() as u32).to_le_bytes());
            self.cur_off()
        }

        fn push_bytes_vec(&mut self, b: &[u8]) -> usize {
            self.pad_to_align_after(b.len(), 4);
            self.write_bytes_rev(b);
            self.write_bytes_rev(&(b.len() as u32).to_le_bytes());
            self.cur_off()
        }

        fn push_u32_vec(&mut self, vals: &[u32]) -> usize {
            self.align(4);
            for v in vals.iter().rev() {
                self.write_bytes_rev(&v.to_le_bytes());
            }
            self.write_bytes_rev(&(vals.len() as u32).to_le_bytes());
            self.cur_off()
        }

        fn push_f64_vec(&mut self, vals: &[f64]) -> usize {
            self.align(8);
            for v in vals.iter().rev() {
                self.write_bytes_rev(&v.to_le_bytes());
            }
            self.write_bytes_rev(&(vals.len() as u32).to_le_bytes());
            self.cur_off()
        }

        fn push_offset_vec(&mut self, targets: &[usize]) -> usize {
            // Each element at `pos` stores `pos_from_end - target` as u32
            self.align(4);
            for &t in targets.iter().rev() {
                let elem_off = self.cur_off() + 4;
                let rel = (elem_off - t) as u32;
                self.write_bytes_rev(&rel.to_le_bytes());
            }
            self.write_bytes_rev(&(targets.len() as u32).to_le_bytes());
            self.cur_off()
        }

        fn push_table(&mut self, num_slots: usize, fields: &[(usize, TableField)]) -> usize {
            // Write fields in reverse, recording vtable relative offsets from table start!
            let mut slot_voffs = vec![0u16; num_slots];
            let mut bytes_written_for_fields = Vec::<u8>::new();
            let mut cur_rel = 4usize;
            for &(slot, f) in fields {
                slot_voffs[slot] = cur_rel as u16;
                match f {
                    TableField::U8(v) => {
                        bytes_written_for_fields.push(v);
                        cur_rel += 1;
                    }
                    TableField::U16(v) => {
                        bytes_written_for_fields.extend_from_slice(&v.to_le_bytes());
                        cur_rel += 2;
                    }
                    TableField::I32(v) => {
                        bytes_written_for_fields.extend_from_slice(&v.to_le_bytes());
                        cur_rel += 4;
                    }
                    TableField::U64(v) => {
                        bytes_written_for_fields.extend_from_slice(&v.to_le_bytes());
                        cur_rel += 8;
                    }
                    TableField::Offset(_) => {
                        // Placeholder 4 bytes; we patch relative offset after pushing vtable!
                        bytes_written_for_fields.extend_from_slice(&0u32.to_le_bytes());
                        cur_rel += 4;
                    }
                }
            }
            // Push vtable FIRST (at higher offset in reverse -> lower offset in final file? No: wait!
            // If table_pos - soffset = vtable_pos, then vtable MUST be at LOWER offset than table, i.e., pushed AFTER table in RevFb!)
            // Wait: if we push vtable AFTER table in RevFb, then soffset is positive (`table_pos - vtable_pos`).
            // Even simpler: compute vtable_len = 4 + num_slots * 2; write field bytes, patch offsets right now knowing exact cur_off!
            self.align(4);
            let tbl_end = self.cur_off();
            let tbl_len = 4 + bytes_written_for_fields.len();
            let tbl_start = tbl_end + tbl_len;
            // Patch TableField::Offset slots inside `bytes_written_for_fields`!
            let mut rel_cursor = 4usize;
            for &(_, f) in fields {
                match f {
                    TableField::U8(_) => rel_cursor += 1,
                    TableField::U16(_) => rel_cursor += 2,
                    TableField::I32(_) => rel_cursor += 4,
                    TableField::U64(_) => rel_cursor += 8,
                    TableField::Offset(target) => {
                        let field_off_in_rev = tbl_start - rel_cursor;
                        let uoff = (field_off_in_rev - target) as u32;
                        bytes_written_for_fields[rel_cursor - 4..rel_cursor]
                            .copy_from_slice(&uoff.to_le_bytes());
                        rel_cursor += 4;
                    }
                }
            }
            // Write fields in reverse so table_start..tbl_end matches forward order
            self.write_bytes_rev(&bytes_written_for_fields);
            let vtable_len = (4 + num_slots * 2) as u16;
            // vtable will sit right before tbl_start in the final forward layout (pushed right after soffset -> soffset = 4 + vtable_len? No, soffset = +vtable_len!)
            //Wait: in final forward layout, `vtable` is at index `vt_idx` and `table` is at `tbl_idx = vt_idx + vtable_len`, so `table - soffset = vtable` => `soffset = +(vtable_len as i32)`!
            let soff = (vtable_len as i32).to_le_bytes();
            self.write_bytes_rev(&soff);
            let tbl_pos = self.cur_off();
            // Now push vtable immediately after (which puts it immediately BEFORE tbl_pos in final reversed file!)
            let mut vt = Vec::with_capacity(vtable_len as usize);
            vt.extend_from_slice(&vtable_len.to_le_bytes());
            vt.extend_from_slice(&(tbl_len as u16).to_le_bytes());
            for s in slot_voffs {
                vt.extend_from_slice(&s.to_le_bytes());
            }
            self.write_bytes_rev(&vt);
            tbl_pos
        }

        fn finish(mut self, root: usize) -> Vec<u8> {
            let root_uoff = (self.cur_off() + 4 - root) as u32;
            self.write_bytes_rev(&root_uoff.to_le_bytes());
            self.buf.reverse();
            self.buf
        }
    }

    #[derive(Clone, Copy)]
    enum TableField {
        U8(u8),
        U16(u16),
        I32(i32),
        U64(u64),
        Offset(usize),
    }

    /// Input polygon feature tuple for [`build_polygon_fgb`]: `(bbox, rings, properties)`.
    pub type PolygonFgbFeature = ([f64; 4], Vec<Vec<[f64; 2]>>, BTreeMap<String, ZoneValue>);

    /// Encode a size-prefixed FlatGeobuf file with Polygon / MultiPolygon features, typed columns,
    /// optional CRS EPSG/WKT, and optional packed Hilbert R-tree spatial index (`index_node_size > 0`).
    pub fn build_polygon_fgb(
        features: &[PolygonFgbFeature],
        columns: &[(&str, ColumnType)],
        epsg: Option<i32>,
        wkt: Option<&str>,
        index_node_size: u16,
    ) -> Vec<u8> {
        let mut encoded_feats: Vec<([f64; 4], Vec<u8>)> = Vec::with_capacity(features.len());
        let mut global_env = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];

        for (bbox, rings, props) in features {
            for k in 0..2 {
                global_env[k] = global_env[k].min(bbox[k]);
                global_env[k + 2] = global_env[k + 2].max(bbox[k + 2]);
            }
            let mut prop_bytes = Vec::new();
            for (c_idx, (cname, ctype)) in columns.iter().enumerate() {
                if let Some(val) = props.get(*cname) {
                    prop_bytes.extend_from_slice(&(c_idx as u16).to_le_bytes());
                    match (ctype, val) {
                        (ColumnType::Int, ZoneValue::Int(v)) => {
                            prop_bytes.extend_from_slice(&(*v as i32).to_le_bytes());
                        }
                        (ColumnType::Long, ZoneValue::Int(v)) => {
                            prop_bytes.extend_from_slice(&v.to_le_bytes());
                        }
                        (ColumnType::Double, ZoneValue::Float(v)) => {
                            prop_bytes.extend_from_slice(&v.to_le_bytes());
                        }
                        (ColumnType::String, ZoneValue::String(s)) => {
                            prop_bytes.extend_from_slice(&(s.len() as u32).to_le_bytes());
                            prop_bytes.extend_from_slice(s.as_bytes());
                        }
                        _ => {}
                    }
                }
            }
            let mut xy = Vec::new();
            let mut ends = Vec::new();
            let mut running = 0u32;
            for r in rings {
                for &[x, y] in r {
                    xy.push(x);
                    xy.push(y);
                }
                running += r.len() as u32;
                ends.push(running);
            }
            let f_buf = finish_fb_with_table(|r| {
                let ends_off = (rings.len() > 1).then(|| r.push_u32_vec(&ends));
                let xy_off = r.push_f64_vec(&xy);
                let mut gfields = Vec::new();
                if let Some(eo) = ends_off {
                    gfields.push((0, TableField::Offset(eo)));
                }
                gfields.push((1, TableField::Offset(xy_off)));
                gfields.push((6, TableField::U8(GeometryType::Polygon as u8)));
                let geom_tbl = r.push_table(8, &gfields);
                let prop_off = (!prop_bytes.is_empty()).then(|| r.push_bytes_vec(&prop_bytes));
                let mut ffields = vec![(0, TableField::Offset(geom_tbl))];
                if let Some(po) = prop_off {
                    ffields.push((1, TableField::Offset(po)));
                }
                r.push_table(3, &ffields)
            });
            let mut prefixed = Vec::with_capacity(4 + f_buf.len());
            prefixed.extend_from_slice(&(f_buf.len() as u32).to_le_bytes());
            prefixed.extend_from_slice(&f_buf);
            encoded_feats.push((*bbox, prefixed));
        }

        // Build Header FlatBuffer
        let hdr_buf = finish_fb_with_table(|r| {
            let name_off = r.push_str("zones");
            let env_off = (!features.is_empty()).then(|| r.push_f64_vec(&global_env));
            let mut col_offs = Vec::with_capacity(columns.len());
            for &(cname, ctype) in columns {
                let cn = r.push_str(cname);
                let ct = r.push_table(
                    2,
                    &[(0, TableField::Offset(cn)), (1, TableField::U8(ctype as u8))],
                );
                col_offs.push(ct);
            }
            let cols_vec = r.push_offset_vec(&col_offs);
            let crs_tbl = if epsg.is_some() || wkt.is_some() {
                let org_off = epsg.map(|_| r.push_str("EPSG"));
                let wkt_off = wkt.map(|w| r.push_str(w));
                let mut cf = Vec::new();
                if let Some(oo) = org_off {
                    cf.push((0, TableField::Offset(oo)));
                }
                if let Some(code) = epsg {
                    cf.push((1, TableField::I32(code)));
                }
                if let Some(wo) = wkt_off {
                    cf.push((4, TableField::Offset(wo)));
                }
                Some(r.push_table(6, &cf))
            } else {
                None
            };
            let mut hf = vec![
                (0, TableField::Offset(name_off)),
                (2, TableField::U8(GeometryType::Polygon as u8)),
                (7, TableField::Offset(cols_vec)),
                (8, TableField::U64(features.len() as u64)),
                (9, TableField::U16(index_node_size)),
            ];
            if let Some(eo) = env_off {
                hf.push((1, TableField::Offset(eo)));
            }
            if let Some(ct) = crs_tbl {
                hf.push((10, TableField::Offset(ct)));
            }
            r.push_table(11, &hf)
        });

        let mut out = Vec::new();
        out.extend_from_slice(MAGIC_FGB_V3);
        out.push(0x01);
        out.extend_from_slice(&(hdr_buf.len() as u32).to_le_bytes());
        out.extend_from_slice(&hdr_buf);

        if index_node_size > 0 && !encoded_feats.is_empty() {
            let levels = packed_rtree_level_bounds(encoded_feats.len() as u64, index_node_size);
            let b = usize::from(index_node_size.max(2));
            let Some(&(leaf_start, total_nodes_u64)) = levels.last() else {
                unreachable!("packed_rtree_level_bounds is non-empty for non-empty features");
            };
            let total_nodes = total_nodes_u64 as usize;
            let mut nodes: Vec<([f64; 4], u64)> = vec![([0.0; 4], 0); total_nodes];
            let mut rel_off = 0u64;
            for (i, (bbox, bytes)) in encoded_feats.iter().enumerate() {
                nodes[leaf_start as usize + i] = (*bbox, rel_off);
                rel_off += bytes.len() as u64;
            }
            for lvl in (0..levels.len() - 1).rev() {
                let (ps, pe) = levels[lvl];
                let (cs, ce) = levels[lvl + 1];
                for k in 0..(pe - ps) as usize {
                    let c0 = (cs as usize) + k * b;
                    let c1 = ((cs as usize) + (k + 1) * b).min(ce as usize);
                    let mut pb = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
                    for child in &nodes[c0..c1] {
                        pb[0] = pb[0].min(child.0[0]);
                        pb[1] = pb[1].min(child.0[1]);
                        pb[2] = pb[2].max(child.0[2]);
                        pb[3] = pb[3].max(child.0[3]);
                    }
                    nodes[ps as usize + k] = (pb, c0 as u64);
                }
            }
            for (bbox, off) in nodes {
                for v in bbox {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                out.extend_from_slice(&off.to_le_bytes());
            }
        }

        for (_, fbytes) in encoded_feats {
            out.extend_from_slice(&fbytes);
        }
        out
    }
}

#[cfg(all(test, feature = "native-io", not(target_arch = "wasm32")))]
mod tests {
    use super::test_fgb_builder::build_polygon_fgb;
    use super::*;

    #[tokio::test]
    async fn indexed_fgb_prunes_non_intersecting_subtrees_out_of_10000_features() {
        let mut feats = Vec::with_capacity(10_000);
        for i in 0..10_000usize {
            let gx = (i % 100) as f64;
            let gy = (i / 100) as f64;
            let bbox = [gx, gy, gx + 0.8, gy + 0.8];
            let ring = vec![
                [bbox[0], bbox[1]],
                [bbox[2], bbox[1]],
                [bbox[2], bbox[3]],
                [bbox[0], bbox[3]],
                [bbox[0], bbox[1]],
            ];
            let mut props = BTreeMap::new();
            props.insert("parcel_id".into(), ZoneValue::String(format!("P-{i:05}")));
            props.insert("area_ha".into(), ZoneValue::Float((i as f64) * 0.5));
            feats.push((bbox, vec![ring], props));
        }
        let fgb_bytes = build_polygon_fgb(
            &feats,
            &[
                ("parcel_id", ColumnType::String),
                ("area_ha", ColumnType::Double),
            ],
            Some(4326),
            None,
            16,
        );

        let tmp = std::env::temp_dir().join(format!("fgb_rtree_10k_{}.fgb", std::process::id()));
        std::fs::write(&tmp, &fgb_bytes).unwrap();
        let src = CogSource::open_local(&tmp).unwrap();
        let reader = FgbZoneSource::open(src, &tmp.to_string_lossy(), 128 * 1024 * 1024)
            .await
            .unwrap();
        assert_eq!(reader.header().features_count, 10_000);
        assert_eq!(reader.header().index_node_size, 16);

        // Missing id_field must fail immediately before reading features.
        let src_err = CogSource::open_local(&tmp).unwrap();
        let reader_err = FgbZoneSource::open(src_err, &tmp.to_string_lossy(), 128 * 1024 * 1024)
            .await
            .unwrap();
        assert!(reader_err
            .prepare_query(Some([0.0, 0.0, 2.0, 2.0]), Some("no_such_col"), 0)
            .await
            .is_err());

        // Query small corner [0.1..1.5, 0.1..1.5] -> only 4 cells intersect!
        let mut stream = reader
            .prepare_query(Some([0.1, 0.1, 1.5, 1.5]), Some("parcel_id"), 100)
            .await
            .unwrap();
        assert_eq!(stream.matched_count_hint(), Some(4));
        let mut matched = Vec::new();
        while let Some(batch) = stream.next_batch().await.unwrap() {
            matched.extend(batch);
        }
        assert_eq!(matched.len(), 4);
        assert!(matches!(matched[0].id, Some(ZoneValue::String(_))));
        // Bytes read must be a small fraction of total file size!
        assert!(
            stream.metrics().bytes_read < (fgb_bytes.len() as u64) / 4,
            "expected R-tree pruning, read {} / {} bytes",
            stream.metrics().bytes_read,
            fgb_bytes.len()
        );

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn packed_rtree_level_bounds_matches_fgb_spec() {
        assert_eq!(packed_rtree_level_bounds(0, 16), vec![]);
        assert_eq!(packed_rtree_level_bounds(1, 0), vec![]);
        // Single-feature tree still has a root level and a leaf level (2 nodes = 80 bytes).
        assert_eq!(packed_rtree_level_bounds(1, 16), vec![(0, 1), (1, 2)]);
        assert_eq!(packed_rtree_level_bounds(2, 16), vec![(0, 1), (1, 3)]);
        assert_eq!(packed_rtree_level_bounds(16, 16), vec![(0, 1), (1, 17)]);
        assert_eq!(
            packed_rtree_level_bounds(17, 16),
            vec![(0, 1), (1, 3), (3, 20)]
        );
        assert_eq!(
            packed_rtree_level_bounds(256, 16),
            vec![(0, 1), (1, 17), (17, 273)]
        );
        assert_eq!(
            packed_rtree_level_bounds(257, 16),
            vec![(0, 1), (1, 3), (3, 20), (20, 277)]
        );
    }

    #[tokio::test]
    async fn single_feature_indexed_unindexed_and_two_feature_indexed_fgb() {
        let ring0 = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]];
        let ring1 = vec![[2.0, 2.0], [3.0, 2.0], [3.0, 3.0], [2.0, 3.0], [2.0, 2.0]];
        let mut props0 = BTreeMap::new();
        props0.insert("zone_id".into(), ZoneValue::Int(42));
        let mut props1 = BTreeMap::new();
        props1.insert("zone_id".into(), ZoneValue::Int(99));

        // 1. 1-feature indexed FGB (default index_node_size = 16)
        let fgb_1_idx = build_polygon_fgb(
            &[([0.0, 0.0, 1.0, 1.0], vec![ring0.clone()], props0.clone())],
            &[("zone_id", ColumnType::Int)],
            Some(4326),
            None,
            16,
        );
        let tmp_1_idx =
            std::env::temp_dir().join(format!("fgb_1_indexed_{}.fgb", std::process::id()));
        std::fs::write(&tmp_1_idx, &fgb_1_idx).unwrap();
        let src = CogSource::open_local(&tmp_1_idx).unwrap();
        let reader = FgbZoneSource::open(src, &tmp_1_idx.to_string_lossy(), 1024 * 1024)
            .await
            .unwrap();
        assert_eq!(reader.header().features_count, 1);
        assert_eq!(reader.header().index_node_size, 16);
        assert_eq!(
            reader.header().features_offset,
            reader.header().index_offset + 2 * (NODE_BYTES as u64)
        );
        let mut stream = reader
            .prepare_query(None, Some("zone_id"), 10)
            .await
            .unwrap();
        assert_eq!(stream.matched_count_hint(), Some(1));
        let batch = stream.next_batch().await.unwrap().unwrap();
        assert_eq!(batch.len(), 1);
        assert_eq!(batch[0].id, Some(ZoneValue::Int(42)));
        assert!(stream.next_batch().await.unwrap().is_none());

        // Non-intersecting bbox on 1-feature indexed FGB returns empty stream.
        let src_miss = CogSource::open_local(&tmp_1_idx).unwrap();
        let reader_miss = FgbZoneSource::open(src_miss, &tmp_1_idx.to_string_lossy(), 1024 * 1024)
            .await
            .unwrap();
        let mut miss_stream = reader_miss
            .prepare_query(Some([10.0, 10.0, 11.0, 11.0]), Some("zone_id"), 10)
            .await
            .unwrap();
        assert_eq!(miss_stream.matched_count_hint(), Some(0));
        assert!(miss_stream.next_batch().await.unwrap().is_none());
        let _ = std::fs::remove_file(&tmp_1_idx);

        // 2. 1-feature unindexed FGB (SPATIAL_INDEX=NO)
        let fgb_1_noidx = build_polygon_fgb(
            &[([0.0, 0.0, 1.0, 1.0], vec![ring0.clone()], props0.clone())],
            &[("zone_id", ColumnType::Int)],
            Some(4326),
            None,
            0,
        );
        let tmp_1_noidx =
            std::env::temp_dir().join(format!("fgb_1_unindexed_{}.fgb", std::process::id()));
        std::fs::write(&tmp_1_noidx, &fgb_1_noidx).unwrap();
        let src = CogSource::open_local(&tmp_1_noidx).unwrap();
        let reader = FgbZoneSource::open(src, &tmp_1_noidx.to_string_lossy(), 1024 * 1024)
            .await
            .unwrap();
        assert_eq!(reader.header().features_offset, reader.header().index_offset);
        let mut stream = reader
            .prepare_query(None, Some("zone_id"), 10)
            .await
            .unwrap();
        let batch = stream.next_batch().await.unwrap().unwrap();
        assert_eq!(batch.len(), 1);
        assert_eq!(batch[0].id, Some(ZoneValue::Int(42)));
        let _ = std::fs::remove_file(&tmp_1_noidx);

        // 3. 2-feature indexed FGB
        let fgb_2_idx = build_polygon_fgb(
            &[
                ([0.0, 0.0, 1.0, 1.0], vec![ring0], props0),
                ([2.0, 2.0, 3.0, 3.0], vec![ring1], props1),
            ],
            &[("zone_id", ColumnType::Int)],
            Some(4326),
            None,
            16,
        );
        let tmp_2_idx =
            std::env::temp_dir().join(format!("fgb_2_indexed_{}.fgb", std::process::id()));
        std::fs::write(&tmp_2_idx, &fgb_2_idx).unwrap();
        let src = CogSource::open_local(&tmp_2_idx).unwrap();
        let reader = FgbZoneSource::open(src, &tmp_2_idx.to_string_lossy(), 1024 * 1024)
            .await
            .unwrap();
        assert_eq!(reader.header().features_count, 2);
        assert_eq!(
            reader.header().features_offset,
            reader.header().index_offset + 3 * (NODE_BYTES as u64)
        );
        let mut stream = reader
            .prepare_query(Some([2.1, 2.1, 2.9, 2.9]), Some("zone_id"), 10)
            .await
            .unwrap();
        let batch = stream.next_batch().await.unwrap().unwrap();
        assert_eq!(batch.len(), 1);
        assert_eq!(batch[0].id, Some(ZoneValue::Int(99)));
        let _ = std::fs::remove_file(&tmp_2_idx);

        // 4. Real GDAL/pyogrio-generated 1-feature indexed FGB (SPATIAL_INDEX=YES, box(0,0,1,1), zone_id=42)
        const GDAL_ONE_FEATURE_INDEXED_FGB: &[u8] = &[
            0x66, 0x67, 0x62, 0x03, 0x66, 0x67, 0x62, 0x01, 0xa4, 0x00, 0x00, 0x00, 0x20, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x16, 0x00, 0x20, 0x00, 0x08, 0x00, 0x0c, 0x00, 0x07, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x14, 0x00, 0x16, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x03, 0x48, 0x00, 0x00, 0x00, 0x1c, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00,
            0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
            0x44, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xf0, 0x3f,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xf0, 0x3f, 0x00, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00,
            0x6f, 0x6e, 0x65, 0x00, 0x00, 0x00, 0x0e, 0x00, 0x10, 0x00, 0x08, 0x00, 0x07, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x0c, 0x00, 0x0e, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x05, 0x08, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x07, 0x00, 0x00, 0x00, 0x7a, 0x6f, 0x6e, 0x65, 0x5f, 0x69, 0x64, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xf0, 0x3f, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xf0, 0x3f,
            0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xf0, 0x3f,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xf0, 0x3f, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x8c, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x08, 0x00, 0x0c, 0x00,
            0x04, 0x00, 0x08, 0x00, 0x08, 0x00, 0x00, 0x00, 0x1c, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00,
            0x06, 0x00, 0x00, 0x00, 0x00, 0x00, 0x2a, 0x00, 0x00, 0x00, 0x00, 0x00, 0x08, 0x00, 0x08, 0x00,
            0x00, 0x00, 0x04, 0x00, 0x08, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x0a, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xf0, 0x3f, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xf0, 0x3f, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xf0, 0x3f,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xf0, 0x3f,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xf0, 0x3f, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        ];
        let tmp_gdal =
            std::env::temp_dir().join(format!("fgb_1_gdal_indexed_{}.fgb", std::process::id()));
        std::fs::write(&tmp_gdal, GDAL_ONE_FEATURE_INDEXED_FGB).unwrap();
        let src = CogSource::open_local(&tmp_gdal).unwrap();
        let reader = FgbZoneSource::open(src, &tmp_gdal.to_string_lossy(), 1024 * 1024)
            .await
            .unwrap();
        assert_eq!(reader.header().features_count, 1);
        assert_eq!(reader.header().index_node_size, 16);
        assert_eq!(reader.header().index_offset, 176);
        assert_eq!(reader.header().features_offset, 256);
        let mut stream = reader
            .prepare_query(Some([0.25, 0.25, 0.75, 0.75]), Some("zone_id"), 10)
            .await
            .unwrap();
        assert_eq!(stream.matched_count_hint(), Some(1));
        let batch = stream.next_batch().await.unwrap().unwrap();
        assert_eq!(batch.len(), 1);
        assert_eq!(batch[0].id, Some(ZoneValue::Int(42)));
        assert_eq!(batch[0].geometry.bbox(), Some([0.0, 0.0, 1.0, 1.0]));
        assert!(stream.next_batch().await.unwrap().is_none());
        let _ = std::fs::remove_file(&tmp_gdal);
    }

    #[tokio::test]
    async fn unindexed_fgb_and_parquet_501() {
        let ring = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]];
        let mut props = BTreeMap::new();
        props.insert("fid".into(), ZoneValue::Int(7));
        let fgb_bytes = build_polygon_fgb(
            &[([0.0, 0.0, 1.0, 1.0], vec![ring], props)],
            &[("fid", ColumnType::Int)],
            Some(32610),
            None,
            0, // unindexed!
        );
        let tmp = std::env::temp_dir().join(format!("fgb_unindexed_{}.fgb", std::process::id()));
        std::fs::write(&tmp, &fgb_bytes).unwrap();
        let src = CogSource::open_local(&tmp).unwrap();
        let reader = FgbZoneSource::open(src, &tmp.to_string_lossy(), 1024 * 1024)
            .await
            .unwrap();
        assert_eq!(reader.header().crs.as_ref().unwrap().code, 32610);
        let mut stream = reader.prepare_query(None, Some("fid"), 10).await.unwrap();
        let b = stream.next_batch().await.unwrap().unwrap();
        assert_eq!(b.len(), 1);
        assert_eq!(b[0].id, Some(ZoneValue::Int(7)));
        let _ = std::fs::remove_file(&tmp);
    }

    #[cfg(feature = "parquet")]
    #[tokio::test]
    async fn geoparquet_wkb_all_types_id_coercion_pruning_and_geoarrow_501() {
        use crate::zones_parquet::test_parquet_builder::{
            GeoParquetBuildConfig, RowSpec, TestColKind, build_geoparquet, encode_wkb,
            encode_wkb_opts,
        };
        use crate::zones_parquet::wkb_to_zone_geometry;
        use cogzilla_parquet::CompressionCodec;

        // 1. WKB decoder coverage: all 7 OGC types + ISO Z/M/ZM + EWKB + XDR + NaN/empty -> Null
        let pt = ZoneGeometry::Point([10.5, -45.25]);
        let mp = ZoneGeometry::MultiPoint(vec![[1.0, 2.0], [3.0, 4.0]]);
        let ls = ZoneGeometry::LineString(vec![[0.0, 0.0], [2.0, 2.0]]);
        let mls = ZoneGeometry::MultiLineString(vec![
            vec![[0.0, 0.0], [1.0, 1.0]],
            vec![[2.0, 2.0], [3.0, 3.0]],
        ]);
        let poly = ZoneGeometry::Polygon(vec![vec![
            [0.0, 0.0],
            [4.0, 0.0],
            [4.0, 4.0],
            [0.0, 4.0],
            [0.0, 0.0],
        ]]);
        let mpoly = ZoneGeometry::MultiPolygon(vec![vec![vec![
            [5.0, 5.0],
            [6.0, 5.0],
            [6.0, 6.0],
            [5.0, 6.0],
            [5.0, 5.0],
        ]]]);
        let gc = ZoneGeometry::GeometryCollection(vec![pt.clone(), ls.clone(), poly.clone()]);

        for g in [&pt, &mp, &ls, &mls, &poly, &mpoly, &gc] {
            for &little in &[true, false] {
                for &iso in &[false, true] {
                    let wkb = encode_wkb_opts(g, little, true, true, Some(32610), iso);
                    let (dec, srid) = wkb_to_zone_geometry(&wkb).unwrap();
                    assert_eq!(&dec, g);
                    assert_eq!(srid, Some(32610));
                }
            }
        }
        // NaN POINT EMPTY & empty ring-less polygon -> ZoneGeometry::Null
        let nan_pt = encode_wkb(&ZoneGeometry::Null, true, None);
        assert_eq!(wkb_to_zone_geometry(&nan_pt).unwrap().0, ZoneGeometry::Null);
        let empty_poly = encode_wkb(&ZoneGeometry::Polygon(vec![]), true, None);
        assert_eq!(
            wkb_to_zone_geometry(&empty_poly).unwrap().0,
            ZoneGeometry::Null
        );
        // Bounds-check guard against malicious huge vertex count in truncated WKB
        let mut bad_wkb = vec![1u8];
        bad_wkb.extend_from_slice(&2u32.to_le_bytes()); // LineString
        bad_wkb.extend_from_slice(&1_000_000u32.to_le_bytes());
        assert!(wkb_to_zone_geometry(&bad_wkb).is_err());

        // 2. Multi-RowGroup GeoParquet with ZSTD RLE_DICTIONARY DataPageV2, UUID/UInt id_field, & RowGroup pruning
        let geo_json = r#"{"version":"1.1.0","primary_column":"geometry","columns":{"geometry":{"encoding":"WKB","geometry_types":["Polygon"],"covering":{"bbox":{"xmin":["bbox","xmin"],"ymin":["bbox","ymin"],"xmax":["bbox","xmax"],"ymax":["bbox","ymax"]}}}}}"#.to_string();

        let uuid_str = "550e8400-e29b-41d4-a716-446655440000";
        let rg0 = vec![RowSpec {
            wkb: encode_wkb(&poly, true, None),
            bbox: Some([0.0, 0.0, 4.0, 4.0]),
            props: BTreeMap::from([
                ("uid".into(), ZoneValue::UInt(42)),
                ("uuid".into(), ZoneValue::String(uuid_str.into())),
                ("meta".into(), ZoneValue::Json(r#"{"k":1}"#.into())),
            ]),
        }];
        let rg1 = vec![RowSpec {
            wkb: encode_wkb(&mpoly, true, None),
            bbox: Some([50.0, 50.0, 60.0, 60.0]),
            props: BTreeMap::from([
                ("uid".into(), ZoneValue::UInt(99)),
                (
                    "uuid".into(),
                    ZoneValue::String("00000000-0000-0000-0000-000000000001".into()),
                ),
                ("meta".into(), ZoneValue::Json(r#"{"k":2}"#.into())),
            ]),
        }];

        let (pq_bytes, _spans) = build_geoparquet(
            &[rg0, rg1],
            &[
                ("uid", TestColKind::Int64 { signed: false }),
                ("uuid", TestColKind::Uuid16),
                ("meta", TestColKind::Json),
            ],
            &GeoParquetBuildConfig {
                geom_col: "geometry",
                geo_json: Some(geo_json),
                include_bbox_cols: true,
                codec: CompressionCodec::Zstd,
                use_dict_v2_for_geom: true,
                pad_between_row_groups: 0,
            },
        );
        let pq_tmp = std::env::temp_dir().join(format!("zones_test_{}.parquet", std::process::id()));
        std::fs::write(&pq_tmp, &pq_bytes).unwrap();
        let src = CogSource::open_local(&pq_tmp).unwrap();
        let zsrc = ZoneSource::open(src, &pq_tmp.to_string_lossy(), 128 * 1024 * 1024)
            .await
            .unwrap();
        let mut stream = zsrc
            .prepare_query(
                Some([0.5, 0.5, 1.5, 1.5]),
                Some("uuid"),
                Some(&["uid".to_string()]),
                100,
            )
            .await
            .unwrap();
        let batch = stream.next_batch().await.unwrap().unwrap();
        assert_eq!(batch.len(), 1);
        assert_eq!(batch[0].id, Some(ZoneValue::String(uuid_str.into())));
        assert_eq!(batch[0].properties.get("uid"), Some(&ZoneValue::UInt(42)));
        assert!(!batch[0].properties.contains_key("meta"));
        assert!(stream.next_batch().await.unwrap().is_none());
        let _ = std::fs::remove_file(&pq_tmp);

        // 3. Native GeoArrow encoding returns IoError::Unsupported -> HTTP 501
        let geoarrow_json = r#"{"version":"1.1.0","primary_column":"geometry","columns":{"geometry":{"encoding":"geoarrow.polygon","geometry_types":["Polygon"]}}}"#.to_string();
        let (ga_bytes, _) = build_geoparquet(
            &[vec![RowSpec {
                wkb: vec![],
                bbox: None,
                props: BTreeMap::new(),
            }]],
            &[],
            &GeoParquetBuildConfig {
                geom_col: "geometry",
                geo_json: Some(geoarrow_json),
                include_bbox_cols: false,
                codec: CompressionCodec::Uncompressed,
                use_dict_v2_for_geom: false,
                pad_between_row_groups: 0,
            },
        );
        let ga_tmp = std::env::temp_dir().join(format!("zones_ga_{}.parquet", std::process::id()));
        std::fs::write(&ga_tmp, &ga_bytes).unwrap();
        let ga_src = CogSource::open_local(&ga_tmp).unwrap();
        let err = ZoneSource::open(ga_src, &ga_tmp.to_string_lossy(), 1024 * 1024)
            .await
            .err()
            .unwrap();
        let _ = std::fs::remove_file(&ga_tmp);
        assert!(matches!(err, IoError::Unsupported(_)), "got {err:?}");

        // 4. Extensionless PAR1 magic sniff, SNAPPY + Plain, COGZILLA_MAX_ZONES_BYTES & max_features
        let (snappy_bytes, _) = build_geoparquet(
            &[vec![
                RowSpec {
                    wkb: encode_wkb(&poly, true, None),
                    bbox: None,
                    props: BTreeMap::from([
                        ("i32".into(), ZoneValue::Int(-7)),
                        ("flag".into(), ZoneValue::Bool(true)),
                        ("area".into(), ZoneValue::Float(12.5)),
                    ]),
                },
                RowSpec {
                    wkb: encode_wkb(&pt, true, None),
                    bbox: None,
                    props: BTreeMap::from([
                        ("i32".into(), ZoneValue::Int(8)),
                        ("flag".into(), ZoneValue::Bool(false)),
                        ("area".into(), ZoneValue::Float(1.25)),
                    ]),
                },
            ]],
            &[
                ("i32", TestColKind::Int32 { signed: true }),
                ("flag", TestColKind::Bool),
                ("area", TestColKind::Double),
            ],
            &GeoParquetBuildConfig {
                geom_col: "geometry",
                geo_json: None,
                include_bbox_cols: false,
                codec: CompressionCodec::Snappy,
                use_dict_v2_for_geom: false,
                pad_between_row_groups: 0,
            },
        );
        let extless_tmp =
            std::env::temp_dir().join(format!("zones_extless_{}", std::process::id()));
        std::fs::write(&extless_tmp, &snappy_bytes).unwrap();
        // Tiny max_zones_bytes triggers InvalidZone
        let tiny_src = CogSource::open_local(&extless_tmp).unwrap();
        assert!(matches!(
            ZoneSource::open(tiny_src, &extless_tmp.to_string_lossy(), 32)
                .await
                .err()
                .unwrap(),
            IoError::InvalidZone(_)
        ));
        let ok_src = CogSource::open_local(&extless_tmp).unwrap();
        let z2 = ZoneSource::open(ok_src, &extless_tmp.to_string_lossy(), 1024 * 1024)
            .await
            .unwrap();
        let mut s2 = z2.prepare_query(None, Some("i32"), None, 1).await.unwrap();
        // 2 rows > max_features=1 -> InvalidZone
        assert!(matches!(s2.next_batch().await, Err(IoError::InvalidZone(_))));
        let ok_src2 = CogSource::open_local(&extless_tmp).unwrap();
        let z3 = ZoneSource::open(ok_src2, &extless_tmp.to_string_lossy(), 1024 * 1024)
            .await
            .unwrap();
        let mut s3 = z3.prepare_query(None, Some("i32"), None, 10).await.unwrap();
        let b3 = s3.next_batch().await.unwrap().unwrap();
        assert_eq!(b3.len(), 2);
        assert_eq!(b3[0].id, Some(ZoneValue::Int(-7)));
        assert_eq!(b3[0].properties.get("flag"), Some(&ZoneValue::Bool(true)));
        assert_eq!(b3[1].properties.get("area"), Some(&ZoneValue::Float(1.25)));
        let _ = std::fs::remove_file(&extless_tmp);
    }

    #[cfg(feature = "parquet")]
    #[tokio::test]
    async fn memory_byte_store_reads_fgb_and_geoparquet_zones() {
        use cogzilla_io::MemoryByteStore;
        use crate::zones_parquet::test_parquet_builder::{
            GeoParquetBuildConfig, RowSpec, TestColKind, build_geoparquet, encode_wkb,
        };
        use cogzilla_parquet::CompressionCodec;

        let store = MemoryByteStore::new();

        // 1. FlatGeobuf via ZoneSource::<MemoryByteStore>::open_with_store
        let mut feats = Vec::new();
        for i in 0..8usize {
            let x0 = (i as f64) * 1.0;
            let ring = vec![
                [x0, 0.0],
                [x0 + 0.8, 0.0],
                [x0 + 0.8, 0.8],
                [x0, 0.8],
                [x0, 0.0],
            ];
            let mut props = BTreeMap::new();
            props.insert("zone_id".into(), ZoneValue::String(format!("Z-{i}")));
            feats.push(([x0, 0.0, x0 + 0.8, 0.8], vec![ring], props));
        }
        let fgb_bytes = build_polygon_fgb(
            &feats,
            &[("zone_id", ColumnType::String)],
            Some(4326),
            None,
            4,
        );
        store.insert("mem://zones/test.fgb", fgb_bytes);
        let z_fgb = ZoneSource::<MemoryByteStore>::open_with_store(
            store.clone(),
            "mem://zones/test.fgb",
            1024 * 1024,
        )
        .await
        .unwrap();
        let mut s_fgb = z_fgb
            .prepare_query(Some([0.0, 0.0, 2.5, 2.5]), Some("zone_id"), None, 100)
            .await
            .unwrap();
        let mut fgb_ids = Vec::new();
        while let Some(batch) = s_fgb.next_batch().await.unwrap() {
            for f in batch {
                fgb_ids.push(f.id);
            }
        }
        assert_eq!(fgb_ids.len(), 3, "expected 3 FGB features intersecting [0..2.5]");
        assert!(store.requests() >= 1);

        // 2. GeoParquet via ZoneSource::<MemoryByteStore>::open_with_store (exercises 1-RTT get_suffix)
        store.reset_counters();
        let poly = ZoneGeometry::Polygon(vec![vec![
            [0.0, 0.0],
            [2.0, 0.0],
            [2.0, 2.0],
            [0.0, 2.0],
            [0.0, 0.0],
        ]]);
        let (pq_bytes, _) = build_geoparquet(
            &[vec![RowSpec {
                wkb: encode_wkb(&poly, true, None),
                bbox: Some([0.0, 0.0, 2.0, 2.0]),
                props: BTreeMap::from([("id".into(), ZoneValue::Int(42))]),
            }]],
            &[("id", TestColKind::Int32 { signed: true })],
            &GeoParquetBuildConfig {
                geom_col: "geometry",
                geo_json: None,
                include_bbox_cols: true,
                codec: CompressionCodec::Uncompressed,
                use_dict_v2_for_geom: false,
                pad_between_row_groups: 0,
            },
        );
        store.insert("mem://zones/test.parquet", pq_bytes);
        let z_pq = ZoneSource::<MemoryByteStore>::open_with_store(
            store.clone(),
            "mem://zones/test.parquet",
            1024 * 1024,
        )
        .await
        .unwrap();
        // Single 1-RTT suffix read opens small GeoParquet footer!
        assert_eq!(store.requests(), 1);
        let mut s_pq = z_pq
            .prepare_query(Some([0.5, 0.5, 1.5, 1.5]), Some("id"), None, 10)
            .await
            .unwrap();
        let batch = s_pq.next_batch().await.unwrap().unwrap();
        assert_eq!(batch.len(), 1);
        assert_eq!(batch[0].id, Some(ZoneValue::Int(42)));
    }
}

#[cfg(test)]
mod geojson_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn json_to_zone_geometry_parses_all_seven_types() {
        assert_eq!(
            json_to_zone_geometry(&json!({"type": "Point", "coordinates": [1.0, 2.0, 3.0]})),
            ZoneGeometry::Point([1.0, 2.0])
        );
        assert_eq!(
            json_to_zone_geometry(&json!({
                "type": "MultiPoint",
                "coordinates": [[1.0, 2.0], [3.0, 4.0]]
            })),
            ZoneGeometry::MultiPoint(vec![[1.0, 2.0], [3.0, 4.0]])
        );
        assert_eq!(
            json_to_zone_geometry(&json!({
                "type": "LineString",
                "coordinates": [[0.0, 0.0], [5.0, 5.0]]
            })),
            ZoneGeometry::LineString(vec![[0.0, 0.0], [5.0, 5.0]])
        );
        assert_eq!(
            json_to_zone_geometry(&json!({
                "type": "MultiLineString",
                "coordinates": [[[0.0, 0.0], [1.0, 1.0]], [[2.0, 2.0], [3.0, 3.0]]]
            })),
            ZoneGeometry::MultiLineString(vec![
                vec![[0.0, 0.0], [1.0, 1.0]],
                vec![[2.0, 2.0], [3.0, 3.0]],
            ])
        );
        assert_eq!(
            json_to_zone_geometry(&json!({
                "type": "Polygon",
                "coordinates": [[[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 0.0]]]
            })),
            ZoneGeometry::Polygon(vec![vec![[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 0.0]]])
        );
        assert_eq!(
            json_to_zone_geometry(&json!({
                "type": "MultiPolygon",
                "coordinates": [
                    [[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0]]],
                    [[[2.0, 2.0], [3.0, 2.0], [3.0, 3.0], [2.0, 2.0]]]
                ]
            })),
            ZoneGeometry::MultiPolygon(vec![
                vec![vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0]]],
                vec![vec![[2.0, 2.0], [3.0, 2.0], [3.0, 3.0], [2.0, 2.0]]],
            ])
        );
        assert_eq!(
            json_to_zone_geometry(&json!({
                "type": "GeometryCollection",
                "geometries": [
                    {"type": "Point", "coordinates": [1.0, 2.0]},
                    {"type": "LineString", "coordinates": [[0.0, 0.0], [1.0, 1.0]]}
                ]
            })),
            ZoneGeometry::GeometryCollection(vec![
                ZoneGeometry::Point([1.0, 2.0]),
                ZoneGeometry::LineString(vec![[0.0, 0.0], [1.0, 1.0]]),
            ])
        );
        assert_eq!(json_to_zone_geometry(&json!(null)), ZoneGeometry::Null);
        assert_eq!(
            json_to_zone_geometry(&json!({"type": "Unknown", "coordinates": [0.0, 0.0]})),
            ZoneGeometry::Null
        );
        assert_eq!(
            json_to_zone_geometry(&json!({"type": "Point", "coordinates": [1.0]})),
            ZoneGeometry::Null
        );
    }

    #[test]
    fn json_to_zone_value_handles_all_scalars_and_non_finite() {
        assert_eq!(json_to_zone_value(&json!(null)), ZoneValue::Null);
        assert_eq!(json_to_zone_value(&json!(true)), ZoneValue::Bool(true));
        assert_eq!(json_to_zone_value(&json!(-42)), ZoneValue::Int(-42));
        assert_eq!(
            json_to_zone_value(&json!(u64::MAX)),
            ZoneValue::UInt(u64::MAX)
        );
        assert_eq!(json_to_zone_value(&json!(3.25)), ZoneValue::Float(3.25));
        assert_eq!(
            json_to_zone_value(&json!("forest")),
            ZoneValue::String("forest".into())
        );
        assert_eq!(
            json_to_zone_value(&json!([1, 2])),
            ZoneValue::String("[1,2]".into())
        );
        // Non-finite floats cannot be constructed as valid JSON numbers in serde_json;
        // verify our guard maps null/non-finite placeholders to Null rather than 0.0.
        assert!(serde_json::Number::from_f64(f64::NAN).is_none());
        assert!(serde_json::Number::from_f64(f64::INFINITY).is_none());
        assert_eq!(
            json_to_zone_value(&serde_json::Value::from(f64::NAN)),
            ZoneValue::Null
        );
        assert_eq!(
            json_to_zone_value(&serde_json::Value::from(f64::INFINITY)),
            ZoneValue::Null
        );
    }

    #[test]
    fn geojson_value_and_seq_parsing_and_bbox_filter() {
        let fc = json!({
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "id": "a",
                    "properties": {"class": 1},
                    "geometry": {"type": "Point", "coordinates": [0.5, 0.5]}
                },
                {
                    "type": "Feature",
                    "properties": {"class": 2},
                    "geometry": {"type": "Point", "coordinates": [10.0, 10.0]}
                }
            ]
        });
        let feats = geojson_value_to_zone_features(&fc).unwrap();
        assert_eq!(feats.len(), 2);
        assert_eq!(feats[0].id, Some(ZoneValue::String("a".into())));
        assert_eq!(feats[1].id, Some(ZoneValue::UInt(1)));

        // GeoJSONSeq (RFC 8142 with RS \u{001e}) + query_bbox filter
        let seq = "\u{001e}{\"type\":\"Feature\",\"id\":1,\"properties\":{},\"geometry\":{\"type\":\"Point\",\"coordinates\":[0.5,0.5]}}\n\
                   \u{001e}{\"type\":\"Feature\",\"id\":2,\"properties\":{},\"geometry\":{\"type\":\"Point\",\"coordinates\":[20.0,20.0]}}\n";
        let filtered = geojson_str_to_zone_features(seq, Some([0.0, 0.0, 1.0, 1.0])).unwrap();
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].id, Some(ZoneValue::Int(1)));

        // Malformed GeoJSON returns InvalidZone
        assert!(matches!(
            geojson_value_to_zone_features(&json!({})),
            Err(IoError::InvalidZone(_))
        ));
        assert!(matches!(
            geojson_value_to_zone_features(&json!({"type": "FeatureCollection"})),
            Err(IoError::InvalidZone(_))
        ));
    }

    #[cfg(feature = "parquet")]
    #[tokio::test]
    async fn geoparquet_zones_rejects_20000_deep_schema_with_invalid_zone_and_stays_alive() {
        use cogzilla_io::MemoryByteStore;
        use cogzilla_parquet::compact::{CompactType, CompactWriter};
        use cogzilla_parquet::{CompressionCodec, PARQUET_MAGIC, PhysicalType, Repetition};

        use crate::zones_parquet::test_parquet_builder::{
            GeoParquetBuildConfig, RowSpec, TestColKind, build_geoparquet, encode_wkb,
        };

        // Issue #1181: build a ~60 KB Parquet footer with a 20,000-element deeply nested schema chain.
        let chain_len = 20_000usize;
        let mut fmd = CompactWriter::new();
        let mut fl = 0i16;
        fmd.write_i32_field(&mut fl, 1, 2);
        fmd.write_field_hdr(&mut fl, 2, CompactType::List);
        fmd.write_list_header(CompactType::Struct, chain_len + 1);
        for _ in 0..chain_len {
            let mut sl = 0i16;
            fmd.write_i32_field(&mut sl, 5, 1);
            fmd.write_stop();
        }
        let mut sl = 0i16;
        fmd.write_i32_field(&mut sl, 1, PhysicalType::ByteArray as i32);
        fmd.write_i32_field(&mut sl, 3, Repetition::Optional as i32);
        fmd.write_str_field(&mut sl, 4, "geometry");
        fmd.write_stop();
        fmd.write_i64_field(&mut fl, 3, 0);
        fmd.write_stop();

        let meta_bytes = fmd.buf;
        let mut deep_pq = Vec::with_capacity(12 + meta_bytes.len());
        deep_pq.extend_from_slice(PARQUET_MAGIC);
        deep_pq.extend_from_slice(&meta_bytes);
        deep_pq.extend_from_slice(&(meta_bytes.len() as u32).to_le_bytes());
        deep_pq.extend_from_slice(PARQUET_MAGIC);

        let store = MemoryByteStore::new();
        store.insert("mem://zones/deep_schema.parquet", deep_pq);

        let err = ZoneSource::<MemoryByteStore>::open_with_store(
            store.clone(),
            "mem://zones/deep_schema.parquet",
            1024 * 1024,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err, IoError::InvalidZone(_)),
            "expected IoError::InvalidZone (HTTP 400), got {err:?}"
        );

        // Verify a valid GeoParquet zone file still opens cleanly afterward.
        let poly = ZoneGeometry::Polygon(vec![vec![
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
            [0.0, 0.0],
        ]]);
        let (ok_pq, _) = build_geoparquet(
            &[vec![RowSpec {
                wkb: encode_wkb(&poly, true, None),
                bbox: Some([0.0, 0.0, 1.0, 1.0]),
                props: BTreeMap::from([("id".into(), ZoneValue::Int(1))]),
            }]],
            &[("id", TestColKind::Int32 { signed: true })],
            &GeoParquetBuildConfig {
                geom_col: "geometry",
                geo_json: None,
                include_bbox_cols: true,
                codec: CompressionCodec::Uncompressed,
                use_dict_v2_for_geom: false,
                pad_between_row_groups: 0,
            },
        );
        store.insert("mem://zones/ok.parquet", ok_pq);
        let src = ZoneSource::<MemoryByteStore>::open_with_store(
            store,
            "mem://zones/ok.parquet",
            1024 * 1024,
        )
        .await
        .unwrap();
        let mut stream = src.prepare_query(None, Some("id"), None, 10).await.unwrap();
        let batch = stream.next_batch().await.unwrap().unwrap();
        assert_eq!(batch.len(), 1);
    }
}

#[cfg(test)]
mod zones_unit_tests {
    use super::*;
    use serde_json::json;

    // ------------------------------------------------------------------------
    // Independent minimal FlatBuffers encoder for unit-testing FbTable,
    // parse_geometry, parse_header_bytes, and parse_feature_bytes.
    // ------------------------------------------------------------------------

    fn make_single_table_fb(slots: &[(usize, &[u8])]) -> Vec<u8> {
        let num_slots = slots.iter().map(|(s, _)| *s + 1).max().unwrap_or(0);
        let vtable_len = 4 + num_slots * 2;
        let mut field_bytes = Vec::new();
        let mut voffs = vec![0u16; num_slots];
        let mut cur_rel = 4usize;
        for &(slot, data) in slots {
            voffs[slot] = cur_rel as u16;
            field_bytes.extend_from_slice(data);
            cur_rel += data.len();
        }
        let table_len = cur_rel;
        let vtable_pos = 4usize;
        let table_pos = vtable_pos + vtable_len;
        let mut buf = Vec::new();
        buf.extend_from_slice(&(table_pos as u32).to_le_bytes());
        buf.extend_from_slice(&(vtable_len as u16).to_le_bytes());
        buf.extend_from_slice(&(table_len as u16).to_le_bytes());
        for v in voffs {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf.extend_from_slice(&(vtable_len as i32).to_le_bytes());
        buf.extend_from_slice(&field_bytes);
        buf
    }

    /// Forward-layout FlatBuffers builder for multi-table / vector payloads.
    struct FwdFb {
        buf: Vec<u8>,
    }

    enum FwdField {
        U8(u8),
        U16(u16),
        I32(i32),
        U64(u64),
    }

    impl FwdFb {
        fn new() -> Self {
            Self {
                buf: vec![0, 0, 0, 0], // placeholder root uoffset
            }
        }

        fn align(&mut self, a: usize) {
            while !self.buf.len().is_multiple_of(a) {
                self.buf.push(0);
            }
        }

        fn add_str_raw(&mut self, bytes: &[u8]) -> usize {
            self.align(4);
            let pos = self.buf.len();
            self.buf.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
            self.buf.extend_from_slice(bytes);
            self.buf.push(0);
            pos
        }

        fn add_bytes_vec(&mut self, bytes: &[u8]) -> usize {
            self.align(4);
            let pos = self.buf.len();
            self.buf.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
            self.buf.extend_from_slice(bytes);
            pos
        }

        fn add_u32_vec(&mut self, vals: &[u32]) -> usize {
            self.align(4);
            let pos = self.buf.len();
            self.buf.extend_from_slice(&(vals.len() as u32).to_le_bytes());
            for v in vals {
                self.buf.extend_from_slice(&v.to_le_bytes());
            }
            pos
        }

        fn add_f64_vec(&mut self, vals: &[f64]) -> usize {
            self.align(8);
            let pos = self.buf.len();
            self.buf.extend_from_slice(&(vals.len() as u32).to_le_bytes());
            for v in vals {
                self.buf.extend_from_slice(&v.to_le_bytes());
            }
            pos
        }

        fn add_table_vec_with<F>(&mut self, count: usize, f: F) -> usize
        where
            F: FnOnce(&mut Self) -> Vec<usize>,
        {
            self.align(4);
            let vec_pos = self.buf.len();
            self.buf.extend_from_slice(&(count as u32).to_le_bytes());
            let elems_start = self.buf.len();
            self.buf.resize(elems_start + count * 4, 0);
            let targets = f(self);
            assert_eq!(targets.len(), count);
            for (i, target) in targets.into_iter().enumerate() {
                let elem_pos = elems_start + i * 4;
                let rel = (target - elem_pos) as u32;
                self.buf[elem_pos..elem_pos + 4].copy_from_slice(&rel.to_le_bytes());
            }
            vec_pos
        }

        /// Reserve a table with `num_slots`, emit scalar fields and 4-byte placeholders for
        /// `ref_slots`, then invoke `build_children` to allocate targets after the table and
        /// patch their uoffsets.
        fn add_table_with_refs(
            &mut self,
            num_slots: usize,
            scalars: &[(usize, FwdField)],
            ref_slots: &[usize],
            build_children: impl FnOnce(&mut Self) -> Vec<usize>,
        ) -> usize {
            self.align(4);
            let vtable_pos = self.buf.len();
            let vtable_len = 4 + num_slots * 2;
            let mut voffs = vec![0u16; num_slots];
            let mut body = Vec::new();
            let mut cur_rel = 4usize;

            for &(slot, ref val) in scalars {
                voffs[slot] = cur_rel as u16;
                match val {
                    FwdField::U8(v) => {
                        body.push(*v);
                        cur_rel += 1;
                    }
                    FwdField::U16(v) => {
                        body.extend_from_slice(&v.to_le_bytes());
                        cur_rel += 2;
                    }
                    FwdField::I32(v) => {
                        body.extend_from_slice(&v.to_le_bytes());
                        cur_rel += 4;
                    }
                    FwdField::U64(v) => {
                        body.extend_from_slice(&v.to_le_bytes());
                        cur_rel += 8;
                    }
                }
            }

            let mut ref_field_rels = Vec::with_capacity(ref_slots.len());
            for &slot in ref_slots {
                voffs[slot] = cur_rel as u16;
                ref_field_rels.push(cur_rel);
                body.extend_from_slice(&0u32.to_le_bytes());
                cur_rel += 4;
            }

            let table_len = cur_rel;
            self.buf.extend_from_slice(&(vtable_len as u16).to_le_bytes());
            self.buf.extend_from_slice(&(table_len as u16).to_le_bytes());
            for v in voffs {
                self.buf.extend_from_slice(&v.to_le_bytes());
            }
            let table_pos = self.buf.len();
            assert_eq!(table_pos - vtable_pos, vtable_len);
            self.buf.extend_from_slice(&(vtable_len as i32).to_le_bytes());
            self.buf.extend_from_slice(&body);

            let targets = build_children(self);
            assert_eq!(targets.len(), ref_field_rels.len());
            for (rel, target) in ref_field_rels.into_iter().zip(targets) {
                let field_pos = table_pos + rel;
                let uoff = (target - field_pos) as u32;
                self.buf[field_pos..field_pos + 4].copy_from_slice(&uoff.to_le_bytes());
            }
            table_pos
        }

        fn finish(mut self, root_pos: usize) -> Vec<u8> {
            self.buf[0..4].copy_from_slice(&(root_pos as u32).to_le_bytes());
            self.buf
        }
    }

    // ------------------------------------------------------------------------
    // GeoJSON / GeoJSONSeq parsing, ID resolution, bbox filtering, errors
    // ------------------------------------------------------------------------

    #[test]
    fn geojson_feature_collection_empty_returns_empty_vec() {
        let fc = json!({"type": "FeatureCollection", "features": []});
        let feats = geojson_value_to_zone_features(&fc).unwrap();
        assert!(feats.is_empty());
    }

    #[test]
    fn geojson_feature_with_explicit_string_id_preserves_id() {
        let feat = json!({
            "type": "Feature",
            "id": "parcel-42",
            "properties": {"crop": "wheat", "acres": 12.5},
            "geometry": {"type": "Point", "coordinates": [1.0, 2.0]}
        });
        let feats = geojson_value_to_zone_features(&feat).unwrap();
        assert_eq!(feats.len(), 1);
        assert_eq!(feats[0].id, Some(ZoneValue::String("parcel-42".into())));
        assert_eq!(
            feats[0].properties.get("crop"),
            Some(&ZoneValue::String("wheat".into()))
        );
        assert_eq!(
            feats[0].properties.get("acres"),
            Some(&ZoneValue::Float(12.5))
        );
    }

    #[test]
    fn geojson_standalone_feature_without_id_has_none_id() {
        let feat = json!({
            "type": "Feature",
            "properties": {"name": "alpha"},
            "geometry": {"type": "Point", "coordinates": [0.0, 0.0]}
        });
        let feats = geojson_value_to_zone_features(&feat).unwrap();
        assert_eq!(feats.len(), 1);
        assert_eq!(feats[0].id, None);
    }

    #[test]
    fn geojson_feature_collection_omitted_id_falls_back_to_index() {
        let fc = json!({
            "type": "FeatureCollection",
            "features": [
                {"type": "Feature", "properties": {}, "geometry": {"type": "Point", "coordinates": [0.0, 0.0]}},
                {"type": "Feature", "properties": {}, "geometry": {"type": "Point", "coordinates": [1.0, 1.0]}},
                {"type": "Feature", "properties": {}, "geometry": {"type": "Point", "coordinates": [2.0, 2.0]}}
            ]
        });
        let feats = geojson_value_to_zone_features(&fc).unwrap();
        assert_eq!(feats[0].id, Some(ZoneValue::UInt(0)));
        assert_eq!(feats[1].id, Some(ZoneValue::UInt(1)));
        assert_eq!(feats[2].id, Some(ZoneValue::UInt(2)));
    }

    #[test]
    fn geojson_feature_collection_explicit_null_id_yields_zone_value_null() {
        let fc = json!({
            "type": "FeatureCollection",
            "features": [
                {"type": "Feature", "id": null, "properties": {}, "geometry": {"type": "Point", "coordinates": [0.0, 0.0]}}
            ]
        });
        let feats = geojson_value_to_zone_features(&fc).unwrap();
        assert_eq!(feats[0].id, Some(ZoneValue::Null));
    }

    #[test]
    fn geojson_feature_collection_integer_id_yields_int() {
        let fc = json!({
            "type": "FeatureCollection",
            "features": [
                {"type": "Feature", "id": -7, "properties": {}, "geometry": {"type": "Point", "coordinates": [0.0, 0.0]}}
            ]
        });
        let feats = geojson_value_to_zone_features(&fc).unwrap();
        assert_eq!(feats[0].id, Some(ZoneValue::Int(-7)));
    }

    #[test]
    fn geojson_feature_null_or_missing_properties_yields_empty_map() {
        let f_null = json!({"type": "Feature", "properties": null, "geometry": null});
        let f_missing = json!({"type": "Feature", "geometry": null});
        assert!(geojson_value_to_zone_features(&f_null).unwrap()[0].properties.is_empty());
        assert!(geojson_value_to_zone_features(&f_missing).unwrap()[0].properties.is_empty());
    }

    #[test]
    fn geojson_feature_missing_geometry_yields_null_geometry() {
        let feat = json!({"type": "Feature", "properties": {"a": 1}});
        let feats = geojson_value_to_zone_features(&feat).unwrap();
        assert_eq!(feats[0].geometry, ZoneGeometry::Null);
    }

    #[test]
    fn geojson_bare_polygon_geometry_wraps_as_single_feature() {
        let geom = json!({
            "type": "Polygon",
            "coordinates": [[[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0], [0.0, 0.0]]]
        });
        let feats = geojson_value_to_zone_features(&geom).unwrap();
        assert_eq!(feats.len(), 1);
        assert_eq!(feats[0].id, None);
        assert!(feats[0].properties.is_empty());
        assert_eq!(feats[0].geometry.bbox(), Some([0.0, 0.0, 2.0, 2.0]));
    }

    #[test]
    fn geojson_value_rejects_non_array_features_field() {
        let bad = json!({"type": "FeatureCollection", "features": {"not": "an array"}});
        assert!(matches!(
            geojson_value_to_zone_features(&bad),
            Err(IoError::InvalidZone(_))
        ));
    }

    #[test]
    fn geojson_str_empty_or_whitespace_returns_empty_vec() {
        assert!(geojson_str_to_zone_features("", None).unwrap().is_empty());
        assert!(geojson_str_to_zone_features("   \n\t  \n", None).unwrap().is_empty());
    }

    #[test]
    fn geojson_str_parses_plain_ndjson_without_record_separators() {
        let ndjson = "{\"type\":\"Feature\",\"id\":\"f1\",\"properties\":{},\"geometry\":{\"type\":\"Point\",\"coordinates\":[1.0,2.0]}}\n\
                      \n\
                      {\"type\":\"Feature\",\"id\":\"f2\",\"properties\":{},\"geometry\":{\"type\":\"Point\",\"coordinates\":[3.0,4.0]}}\n";
        let feats = geojson_str_to_zone_features(ndjson, None).unwrap();
        assert_eq!(feats.len(), 2);
        assert_eq!(feats[0].id, Some(ZoneValue::String("f1".into())));
        assert_eq!(feats[1].id, Some(ZoneValue::String("f2".into())));
    }

    #[test]
    fn geojson_str_bbox_filter_keeps_boundary_touching_feature() {
        let fc = r#"{
            "type": "FeatureCollection",
            "features": [
                {"type": "Feature", "id": "touching_edge", "properties": {}, "geometry": {"type": "Polygon", "coordinates": [[[1.0, 0.0], [2.0, 0.0], [2.0, 1.0], [1.0, 1.0], [1.0, 0.0]]]}},
                {"type": "Feature", "id": "disjoint", "properties": {}, "geometry": {"type": "Polygon", "coordinates": [[[1.001, 0.0], [2.0, 0.0], [2.0, 1.0], [1.001, 1.0], [1.001, 0.0]]]}}
            ]
        }"#;
        let kept = geojson_str_to_zone_features(fc, Some([0.0, 0.0, 1.0, 1.0])).unwrap();
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].id, Some(ZoneValue::String("touching_edge".into())));
    }

    #[test]
    fn geojson_str_bbox_filter_excludes_null_geometry() {
        let fc = r#"{
            "type": "FeatureCollection",
            "features": [
                {"type": "Feature", "id": "null_geom", "properties": {}, "geometry": null},
                {"type": "Feature", "id": "valid", "properties": {}, "geometry": {"type": "Point", "coordinates": [0.5, 0.5]}}
            ]
        }"#;
        let kept = geojson_str_to_zone_features(fc, Some([0.0, 0.0, 1.0, 1.0])).unwrap();
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].id, Some(ZoneValue::String("valid".into())));
    }

    #[test]
    fn geojson_str_rejects_corrupt_json() {
        assert!(matches!(
            geojson_str_to_zone_features("{not valid json", None),
            Err(IoError::InvalidZone(_))
        ));
    }

    #[test]
    fn geojson_str_rejects_corrupt_ndjson_line() {
        let bad_seq = "{\"type\":\"Feature\",\"properties\":{},\"geometry\":{\"type\":\"Point\",\"coordinates\":[0,0]}}\n{bad}\n";
        assert!(matches!(
            geojson_str_to_zone_features(bad_seq, None),
            Err(IoError::InvalidZone(_))
        ));
    }

    #[test]
    fn geojson_geometry_polygon_preserves_exterior_and_hole_rings() {
        let poly = json!({
            "type": "Polygon",
            "coordinates": [
                [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [0.0, 0.0]],
                [[2.0, 2.0], [8.0, 2.0], [8.0, 8.0], [2.0, 8.0], [2.0, 2.0]]
            ]
        });
        match json_to_zone_geometry(&poly) {
            ZoneGeometry::Polygon(rings) => {
                assert_eq!(rings.len(), 2);
                assert_eq!(rings[0].len(), 5);
                assert_eq!(rings[1].len(), 5);
                assert_eq!(rings[1][0], [2.0, 2.0]);
            }
            other => panic!("expected Polygon, got {other:?}"),
        }
    }

    #[test]
    fn geojson_geometry_collection_respects_max_nesting_depth() {
        // Depth 8 leaf Point succeeds; depth 9 leaf Point truncates to Null.
        let mut at_8 = json!({"type": "Point", "coordinates": [1.0, 2.0]});
        for _ in 0..8 {
            at_8 = json!({"type": "GeometryCollection", "geometries": [at_8]});
        }
        let mut cur = json_to_zone_geometry(&at_8);
        for _ in 0..8 {
            cur = match cur {
                ZoneGeometry::GeometryCollection(mut v) => v.remove(0),
                other => panic!("expected GeometryCollection, got {other:?}"),
            };
        }
        assert_eq!(cur, ZoneGeometry::Point([1.0, 2.0]));

        let at_9 = json!({"type": "GeometryCollection", "geometries": [at_8]});
        let mut cur9 = json_to_zone_geometry(&at_9);
        for _ in 0..9 {
            cur9 = match cur9 {
                ZoneGeometry::GeometryCollection(mut v) => v.remove(0),
                other => panic!("expected GeometryCollection, got {other:?}"),
            };
        }
        assert_eq!(cur9, ZoneGeometry::Null);
    }

    #[test]
    fn geojson_geometry_missing_coordinates_returns_null() {
        assert_eq!(
            json_to_zone_geometry(&json!({"type": "Polygon"})),
            ZoneGeometry::Null
        );
        assert_eq!(
            json_to_zone_geometry(&json!({"type": "MultiPolygon"})),
            ZoneGeometry::Null
        );
        assert_eq!(
            json_to_zone_geometry(&json!({"type": "GeometryCollection"})),
            ZoneGeometry::Null
        );
    }

    #[test]
    fn geojson_geometry_non_numeric_coordinates_are_filtered_out() {
        let ls = json!({
            "type": "LineString",
            "coordinates": [[1.0, 2.0], ["bad", 3.0], [4.0], [5.0, 6.0]]
        });
        assert_eq!(
            json_to_zone_geometry(&ls),
            ZoneGeometry::LineString(vec![[1.0, 2.0], [5.0, 6.0]])
        );
    }

    #[test]
    fn json_to_zone_value_serializes_nested_object_to_string() {
        let obj = json!({"a": 1});
        assert_eq!(json_to_zone_value(&obj), ZoneValue::String("{\"a\":1}".into()));
    }

    // ------------------------------------------------------------------------
    // URI detection & enum conversions
    // ------------------------------------------------------------------------

    #[test]
    fn is_fgb_uri_matches_case_insensitive_with_query_and_fragment() {
        assert!(is_fgb_uri("https://example.com/zones.fgb"));
        assert!(is_fgb_uri("s3://bucket/ZONES.FGB?X-Amz-Signature=abc#frag"));
        assert!(!is_fgb_uri("https://example.com/zones.parquet"));
        assert!(!is_fgb_uri("https://example.com/zones.fgb.gz"));
    }

    #[test]
    fn is_geoparquet_uri_matches_supported_extensions() {
        assert!(is_geoparquet_uri("s3://bucket/zones.parquet"));
        assert!(is_geoparquet_uri("https://example.com/zones.GEOPARQUET?sig=1"));
        assert!(is_geoparquet_uri("/tmp/zones.parq"));
        assert!(!is_geoparquet_uri("/tmp/zones.fgb"));
    }

    #[test]
    fn column_type_from_u8_maps_all_15_variants() {
        let expected = [
            (0, ColumnType::Byte),
            (1, ColumnType::UByte),
            (2, ColumnType::Bool),
            (3, ColumnType::Short),
            (4, ColumnType::UShort),
            (5, ColumnType::Int),
            (6, ColumnType::UInt),
            (7, ColumnType::Long),
            (8, ColumnType::ULong),
            (9, ColumnType::Float),
            (10, ColumnType::Double),
            (11, ColumnType::String),
            (12, ColumnType::Json),
            (13, ColumnType::DateTime),
            (14, ColumnType::Binary),
        ];
        for (code, variant) in expected {
            assert_eq!(ColumnType::from_u8(code), Some(variant));
        }
        assert_eq!(ColumnType::from_u8(15), None);
        assert_eq!(ColumnType::from_u8(255), None);
    }

    #[test]
    fn geometry_type_from_u8_maps_all_variants() {
        assert_eq!(GeometryType::from_u8(0), GeometryType::Unknown);
        assert_eq!(GeometryType::from_u8(1), GeometryType::Point);
        assert_eq!(GeometryType::from_u8(2), GeometryType::LineString);
        assert_eq!(GeometryType::from_u8(3), GeometryType::Polygon);
        assert_eq!(GeometryType::from_u8(4), GeometryType::MultiPoint);
        assert_eq!(GeometryType::from_u8(5), GeometryType::MultiLineString);
        assert_eq!(GeometryType::from_u8(6), GeometryType::MultiPolygon);
        assert_eq!(GeometryType::from_u8(7), GeometryType::GeometryCollection);
        assert_eq!(GeometryType::from_u8(99), GeometryType::Unknown);
    }

    #[test]
    fn packed_rtree_level_bounds_clamps_node_size_one_to_two() {
        // With node_size=1 clamped to b=2: 4 leaves -> 2 parents -> 1 root => 7 nodes total.
        assert_eq!(
            packed_rtree_level_bounds(4, 1),
            vec![(0, 1), (1, 3), (3, 7)]
        );
    }

    // ------------------------------------------------------------------------
    // FbTable bounds-checking & error paths
    // ------------------------------------------------------------------------

    #[test]
    fn fb_table_root_rejects_buffer_shorter_than_8_bytes() {
        assert!(matches!(
            FbTable::root(&[0u8; 7]),
            Err(IoError::InvalidZone(_))
        ));
    }

    #[test]
    fn fb_table_at_rejects_out_of_bounds_offset() {
        let buf = [0u8; 16];
        assert!(matches!(
            FbTable::at(&buf, 14),
            Err(IoError::InvalidZone(_))
        ));
    }

    #[test]
    fn fb_table_at_rejects_vtable_before_buffer_start() {
        // table at pos=4 with soffset=+100 => vtable_isize = -96 < 0
        let mut buf = vec![0u8; 12];
        buf[0..4].copy_from_slice(&4u32.to_le_bytes());
        buf[4..8].copy_from_slice(&100i32.to_le_bytes());
        assert!(matches!(FbTable::root(&buf), Err(IoError::InvalidZone(_))));
    }

    #[test]
    fn fb_table_at_rejects_vtable_length_below_4() {
        // vtable at pos=4 with vtable_len=2 (< 4), table at pos=8 with soffset=4
        let mut buf = vec![0u8; 16];
        buf[0..4].copy_from_slice(&8u32.to_le_bytes());
        buf[4..6].copy_from_slice(&2u16.to_le_bytes());
        buf[8..12].copy_from_slice(&4i32.to_le_bytes());
        assert!(matches!(FbTable::root(&buf), Err(IoError::InvalidZone(_))));
    }

    #[test]
    fn fb_table_at_rejects_vtable_extending_past_buffer_end() {
        let mut buf = vec![0u8; 16];
        buf[0..4].copy_from_slice(&8u32.to_le_bytes());
        buf[4..6].copy_from_slice(&64u16.to_le_bytes()); // 4 + 64 > 16
        buf[8..12].copy_from_slice(&4i32.to_le_bytes());
        assert!(matches!(FbTable::root(&buf), Err(IoError::InvalidZone(_))));
    }

    #[test]
    fn fb_table_get_str_rejects_invalid_utf8() {
        let mut fb = FwdFb::new();
        let root = fb.add_table_with_refs(1, &[], &[0], |f| {
            vec![f.add_str_raw(&[0xff, 0xfe])]
        });
        let bytes = fb.finish(root);
        let tbl = FbTable::root(&bytes).unwrap();
        assert!(matches!(tbl.get_str(0), Err(IoError::InvalidZone(_))));
    }

    #[test]
    fn fb_table_missing_slot_returns_default_value() {
        let bytes = make_single_table_fb(&[(0, &[7u8])]);
        let tbl = FbTable::root(&bytes).unwrap();
        assert_eq!(tbl.get_u8(0, 0).unwrap(), 7);
        assert_eq!(tbl.get_u8(1, 99).unwrap(), 99);
        assert_eq!(tbl.get_u16(2, 16).unwrap(), 16);
        assert_eq!(tbl.get_i32(3, -5).unwrap(), -5);
        assert_eq!(tbl.get_u64(4, 123).unwrap(), 123);
        assert!(!tbl.get_bool(5, false).unwrap());
    }

    // ------------------------------------------------------------------------
    // FlatGeobuf binary property decoding (all 15 ColumnTypes + errors)
    // ------------------------------------------------------------------------

    fn col(name: &str, ty: ColumnType) -> ZoneColumn {
        ZoneColumn {
            name: name.into(),
            col_type: ty as u8,
        }
    }

    #[test]
    fn parse_properties_decodes_signed_integers() {
        let cols = [
            col("b", ColumnType::Byte),
            col("s", ColumnType::Short),
            col("i", ColumnType::Int),
            col("l", ColumnType::Long),
        ];
        let mut raw = Vec::new();
        raw.extend_from_slice(&0u16.to_le_bytes());
        raw.push((-12i8) as u8);
        raw.extend_from_slice(&1u16.to_le_bytes());
        raw.extend_from_slice(&(-1234i16).to_le_bytes());
        raw.extend_from_slice(&2u16.to_le_bytes());
        raw.extend_from_slice(&(-100_000i32).to_le_bytes());
        raw.extend_from_slice(&3u16.to_le_bytes());
        raw.extend_from_slice(&(-9_000_000_000i64).to_le_bytes());

        let props = parse_properties(&raw, &cols).unwrap();
        assert_eq!(props.get("b"), Some(&ZoneValue::Int(-12)));
        assert_eq!(props.get("s"), Some(&ZoneValue::Int(-1234)));
        assert_eq!(props.get("i"), Some(&ZoneValue::Int(-100_000)));
        assert_eq!(props.get("l"), Some(&ZoneValue::Int(-9_000_000_000)));
    }

    #[test]
    fn parse_properties_decodes_unsigned_integers() {
        let cols = [
            col("ub", ColumnType::UByte),
            col("us", ColumnType::UShort),
            col("ui", ColumnType::UInt),
            col("ul", ColumnType::ULong),
        ];
        let mut raw = Vec::new();
        raw.extend_from_slice(&0u16.to_le_bytes());
        raw.push(250u8);
        raw.extend_from_slice(&1u16.to_le_bytes());
        raw.extend_from_slice(&65_000u16.to_le_bytes());
        raw.extend_from_slice(&2u16.to_le_bytes());
        raw.extend_from_slice(&4_000_000_000u32.to_le_bytes());
        raw.extend_from_slice(&3u16.to_le_bytes());
        raw.extend_from_slice(&u64::MAX.to_le_bytes());

        let props = parse_properties(&raw, &cols).unwrap();
        assert_eq!(props.get("ub"), Some(&ZoneValue::UInt(250)));
        assert_eq!(props.get("us"), Some(&ZoneValue::UInt(65_000)));
        assert_eq!(props.get("ui"), Some(&ZoneValue::UInt(4_000_000_000)));
        assert_eq!(props.get("ul"), Some(&ZoneValue::UInt(u64::MAX)));
    }

    #[test]
    fn parse_properties_decodes_bool_zero_and_nonzero() {
        let cols = [col("f", ColumnType::Bool), col("t", ColumnType::Bool)];
        let mut raw = Vec::new();
        raw.extend_from_slice(&0u16.to_le_bytes());
        raw.push(0);
        raw.extend_from_slice(&1u16.to_le_bytes());
        raw.push(42);
        let props = parse_properties(&raw, &cols).unwrap();
        assert_eq!(props.get("f"), Some(&ZoneValue::Bool(false)));
        assert_eq!(props.get("t"), Some(&ZoneValue::Bool(true)));
    }

    #[test]
    fn parse_properties_decodes_float_and_double() {
        let cols = [col("f32", ColumnType::Float), col("f64", ColumnType::Double)];
        let mut raw = Vec::new();
        raw.extend_from_slice(&0u16.to_le_bytes());
        raw.extend_from_slice(&1.5f32.to_le_bytes());
        raw.extend_from_slice(&1u16.to_le_bytes());
        raw.extend_from_slice(&(-2.25f64).to_le_bytes());
        let props = parse_properties(&raw, &cols).unwrap();
        assert_eq!(props.get("f32"), Some(&ZoneValue::Float(1.5)));
        assert_eq!(props.get("f64"), Some(&ZoneValue::Float(-2.25)));
    }

    #[test]
    fn parse_properties_decodes_string_datetime_and_json() {
        let cols = [
            col("name", ColumnType::String),
            col("ts", ColumnType::DateTime),
            col("meta", ColumnType::Json),
        ];
        let mut raw = Vec::new();
        raw.extend_from_slice(&0u16.to_le_bytes());
        raw.extend_from_slice(&5u32.to_le_bytes());
        raw.extend_from_slice(b"north");
        raw.extend_from_slice(&1u16.to_le_bytes());
        raw.extend_from_slice(&10u32.to_le_bytes());
        raw.extend_from_slice(b"2026-01-01");
        raw.extend_from_slice(&2u16.to_le_bytes());
        raw.extend_from_slice(&7u32.to_le_bytes());
        raw.extend_from_slice(b"{\"k\":1}");

        let props = parse_properties(&raw, &cols).unwrap();
        assert_eq!(props.get("name"), Some(&ZoneValue::String("north".into())));
        assert_eq!(props.get("ts"), Some(&ZoneValue::String("2026-01-01".into())));
        assert_eq!(props.get("meta"), Some(&ZoneValue::Json("{\"k\":1}".into())));
    }

    #[test]
    fn parse_properties_decodes_binary_as_null_and_advances_cursor() {
        let cols = [col("blob", ColumnType::Binary), col("after", ColumnType::Int)];
        let mut raw = Vec::new();
        raw.extend_from_slice(&0u16.to_le_bytes());
        raw.extend_from_slice(&3u32.to_le_bytes());
        raw.extend_from_slice(&[0xde, 0xad, 0xbe]);
        raw.extend_from_slice(&1u16.to_le_bytes());
        raw.extend_from_slice(&77i32.to_le_bytes());

        let props = parse_properties(&raw, &cols).unwrap();
        assert_eq!(props.get("blob"), Some(&ZoneValue::Null));
        assert_eq!(props.get("after"), Some(&ZoneValue::Int(77)));
    }

    #[test]
    fn parse_properties_rejects_out_of_bounds_column_index() {
        let cols = [col("only", ColumnType::Int)];
        let raw = 5u16.to_le_bytes();
        assert!(matches!(
            parse_properties(&raw, &cols),
            Err(IoError::InvalidZone(_))
        ));
    }

    #[test]
    fn parse_properties_rejects_unknown_column_type() {
        let cols = [ZoneColumn {
            name: "mystery".into(),
            col_type: 99,
        }];
        let raw = 0u16.to_le_bytes();
        assert!(matches!(
            parse_properties(&raw, &cols),
            Err(IoError::InvalidZone(_))
        ));
    }

    #[test]
    fn parse_properties_rejects_truncated_fixed_width_payload() {
        let cols = [col("big", ColumnType::Double)];
        let mut raw = Vec::new();
        raw.extend_from_slice(&0u16.to_le_bytes());
        raw.extend_from_slice(&[0u8; 4]); // needs 8 bytes
        assert!(matches!(
            parse_properties(&raw, &cols),
            Err(IoError::InvalidZone(_))
        ));
    }

    #[test]
    fn parse_properties_rejects_non_utf8_string_property() {
        let cols = [col("bad_str", ColumnType::String)];
        let mut raw = Vec::new();
        raw.extend_from_slice(&0u16.to_le_bytes());
        raw.extend_from_slice(&2u32.to_le_bytes());
        raw.extend_from_slice(&[0xff, 0xfe]);
        assert!(matches!(
            parse_properties(&raw, &cols),
            Err(IoError::InvalidZone(_))
        ));
    }

    #[test]
    fn parse_properties_rejects_truncated_binary_payload() {
        let cols = [col("blob", ColumnType::Binary)];
        let mut raw = Vec::new();
        raw.extend_from_slice(&0u16.to_le_bytes());
        raw.extend_from_slice(&10u32.to_le_bytes());
        raw.extend_from_slice(&[1, 2, 3]);
        assert!(matches!(
            parse_properties(&raw, &cols),
            Err(IoError::InvalidZone(_))
        ));
    }

    // ------------------------------------------------------------------------
    // FlatGeobuf geometry decoding (split_xy_pairs, split_rings, parse_geometry)
    // ------------------------------------------------------------------------

    #[test]
    fn split_xy_pairs_ignores_trailing_odd_coordinate() {
        assert_eq!(split_xy_pairs(&[1.0, 2.0, 3.0, 4.0, 5.0]), vec![[1.0, 2.0], [3.0, 4.0]]);
    }

    #[test]
    fn split_rings_empty_ends_wraps_all_points_into_single_ring() {
        let rings = split_rings(&[0.0, 0.0, 1.0, 0.0, 1.0, 1.0], &[]).unwrap();
        assert_eq!(rings, vec![vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]]);
        assert!(split_rings(&[], &[]).unwrap().is_empty());
    }

    #[test]
    fn split_rings_splits_multiple_rings_by_cumulative_ends() {
        let xy = [0.0, 0.0, 4.0, 0.0, 4.0, 4.0, 1.0, 1.0, 2.0, 1.0, 2.0, 2.0];
        let rings = split_rings(&xy, &[3, 6]).unwrap();
        assert_eq!(rings.len(), 2);
        assert_eq!(rings[0], vec![[0.0, 0.0], [4.0, 0.0], [4.0, 4.0]]);
        assert_eq!(rings[1], vec![[1.0, 1.0], [2.0, 1.0], [2.0, 2.0]]);
    }

    #[test]
    fn split_rings_rejects_decreasing_ring_end() {
        let xy = [0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0];
        assert!(matches!(
            split_rings(&xy, &[3, 2]),
            Err(IoError::InvalidZone(_))
        ));
    }

    #[test]
    fn split_rings_rejects_ring_end_past_point_count() {
        let xy = [0.0, 0.0, 1.0, 0.0];
        assert!(matches!(
            split_rings(&xy, &[3]),
            Err(IoError::InvalidZone(_))
        ));
    }

    fn build_geom_fb(gtype: u8, xy: &[f64], ends: &[u32]) -> Vec<u8> {
        let mut fb = FwdFb::new();
        let mut ref_slots = Vec::new();
        if !ends.is_empty() {
            ref_slots.push(0);
        }
        if !xy.is_empty() {
            ref_slots.push(1);
        }
        let scalars = if gtype != 0 {
            vec![(6, FwdField::U8(gtype))]
        } else {
            vec![]
        };
        let root = fb.add_table_with_refs(8, &scalars, &ref_slots, |f| {
            let mut targets = Vec::new();
            if !ends.is_empty() {
                targets.push(f.add_u32_vec(ends));
            }
            if !xy.is_empty() {
                targets.push(f.add_f64_vec(xy));
            }
            targets
        });
        fb.finish(root)
    }

    #[test]
    fn parse_geometry_decodes_point_and_empty_point_as_null() {
        let pt_buf = build_geom_fb(GeometryType::Point as u8, &[12.5, -3.25], &[]);
        let pt = parse_geometry(FbTable::root(&pt_buf).unwrap(), GeometryType::Unknown, 0).unwrap();
        assert_eq!(pt, ZoneGeometry::Point([12.5, -3.25]));

        let empty_buf = build_geom_fb(GeometryType::Point as u8, &[], &[]);
        let empty =
            parse_geometry(FbTable::root(&empty_buf).unwrap(), GeometryType::Unknown, 0).unwrap();
        assert_eq!(empty, ZoneGeometry::Null);
    }

    #[test]
    fn parse_geometry_decodes_multipoint_and_linestring() {
        let mp_buf = build_geom_fb(GeometryType::MultiPoint as u8, &[1.0, 2.0, 3.0, 4.0], &[]);
        assert_eq!(
            parse_geometry(FbTable::root(&mp_buf).unwrap(), GeometryType::Unknown, 0).unwrap(),
            ZoneGeometry::MultiPoint(vec![[1.0, 2.0], [3.0, 4.0]])
        );

        let ls_buf = build_geom_fb(GeometryType::LineString as u8, &[0.0, 0.0, 5.0, 5.0], &[]);
        assert_eq!(
            parse_geometry(FbTable::root(&ls_buf).unwrap(), GeometryType::Unknown, 0).unwrap(),
            ZoneGeometry::LineString(vec![[0.0, 0.0], [5.0, 5.0]])
        );
    }

    #[test]
    fn parse_geometry_decodes_multilinestring() {
        let mls_buf = build_geom_fb(
            GeometryType::MultiLineString as u8,
            &[0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0],
            &[2, 4],
        );
        assert_eq!(
            parse_geometry(FbTable::root(&mls_buf).unwrap(), GeometryType::Unknown, 0).unwrap(),
            ZoneGeometry::MultiLineString(vec![
                vec![[0.0, 0.0], [1.0, 1.0]],
                vec![[2.0, 2.0], [3.0, 3.0]],
            ])
        );
    }

    #[test]
    fn parse_geometry_decodes_multipolygon_from_parts() {
        let mut fb = FwdFb::new();
        let root = fb.add_table_with_refs(
            8,
            &[(6, FwdField::U8(GeometryType::MultiPolygon as u8))],
            &[7],
            |f| {
                let parts_vec = f.add_table_vec_with(2, |f2| {
                    let p0 = f2.add_table_with_refs(
                        8,
                        &[(6, FwdField::U8(GeometryType::Polygon as u8))],
                        &[1],
                        |f3| vec![f3.add_f64_vec(&[0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0])],
                    );
                    let p1 = f2.add_table_with_refs(
                        8,
                        &[(6, FwdField::U8(GeometryType::Polygon as u8))],
                        &[1],
                        |f3| vec![f3.add_f64_vec(&[2.0, 2.0, 3.0, 2.0, 3.0, 3.0, 2.0, 2.0])],
                    );
                    vec![p0, p1]
                });
                vec![parts_vec]
            },
        );
        let bytes = fb.finish(root);
        let geom = parse_geometry(FbTable::root(&bytes).unwrap(), GeometryType::Unknown, 0).unwrap();
        match geom {
            ZoneGeometry::MultiPolygon(polys) => {
                assert_eq!(polys.len(), 2);
                assert_eq!(polys[0][0][0], [0.0, 0.0]);
                assert_eq!(polys[1][0][0], [2.0, 2.0]);
            }
            other => panic!("expected MultiPolygon, got {other:?}"),
        }
    }

    #[test]
    fn parse_geometry_rejects_non_polygon_part_inside_multipolygon() {
        let mut fb = FwdFb::new();
        let root = fb.add_table_with_refs(
            8,
            &[(6, FwdField::U8(GeometryType::MultiPolygon as u8))],
            &[7],
            |f| {
                let parts_vec = f.add_table_vec_with(1, |f2| {
                    let pt = f2.add_table_with_refs(
                        8,
                        &[(6, FwdField::U8(GeometryType::Point as u8))],
                        &[1],
                        |f3| vec![f3.add_f64_vec(&[1.0, 2.0])],
                    );
                    vec![pt]
                });
                vec![parts_vec]
            },
        );
        let bytes = fb.finish(root);
        assert!(matches!(
            parse_geometry(FbTable::root(&bytes).unwrap(), GeometryType::Unknown, 0),
            Err(IoError::InvalidZone(_))
        ));
    }

    #[test]
    fn parse_geometry_decodes_multipolygon_from_flat_xy_and_empty() {
        let flat = build_geom_fb(
            GeometryType::MultiPolygon as u8,
            &[0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0],
            &[],
        );
        assert_eq!(
            parse_geometry(FbTable::root(&flat).unwrap(), GeometryType::Unknown, 0).unwrap(),
            ZoneGeometry::MultiPolygon(vec![vec![vec![
                [0.0, 0.0],
                [1.0, 0.0],
                [1.0, 1.0],
                [0.0, 0.0],
            ]]])
        );

        let empty = build_geom_fb(GeometryType::MultiPolygon as u8, &[], &[]);
        assert_eq!(
            parse_geometry(FbTable::root(&empty).unwrap(), GeometryType::Unknown, 0).unwrap(),
            ZoneGeometry::MultiPolygon(Vec::new())
        );
    }

    #[test]
    fn parse_geometry_inherits_header_default_type_when_raw_type_is_zero() {
        let buf = build_geom_fb(0, &[3.0, 4.0], &[]);
        let geom = parse_geometry(FbTable::root(&buf).unwrap(), GeometryType::Point, 0).unwrap();
        assert_eq!(geom, ZoneGeometry::Point([3.0, 4.0]));
    }

    #[test]
    fn parse_geometry_unknown_type_infers_geometry_from_xy_count() {
        let pt_buf = build_geom_fb(0, &[1.0, 2.0], &[]);
        assert_eq!(
            parse_geometry(FbTable::root(&pt_buf).unwrap(), GeometryType::Unknown, 0).unwrap(),
            ZoneGeometry::Point([1.0, 2.0])
        );

        let poly_buf = build_geom_fb(0, &[0.0, 0.0, 1.0, 0.0, 1.0, 1.0], &[]);
        assert_eq!(
            parse_geometry(FbTable::root(&poly_buf).unwrap(), GeometryType::Unknown, 0).unwrap(),
            ZoneGeometry::Polygon(vec![vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]])
        );

        let empty_buf = build_geom_fb(0, &[], &[]);
        assert_eq!(
            parse_geometry(FbTable::root(&empty_buf).unwrap(), GeometryType::Unknown, 0).unwrap(),
            ZoneGeometry::Null
        );
    }

    #[test]
    fn parse_geometry_rejects_depth_exceeding_8() {
        let pt_buf = build_geom_fb(GeometryType::Point as u8, &[0.0, 0.0], &[]);
        assert!(matches!(
            parse_geometry(FbTable::root(&pt_buf).unwrap(), GeometryType::Unknown, 9),
            Err(IoError::InvalidZone(_))
        ));
    }

    // ------------------------------------------------------------------------
    // FlatGeobuf header & feature parsing
    // ------------------------------------------------------------------------

    #[test]
    fn parse_header_bytes_extracts_crs_metadata_and_envelope() {
        let mut fb = FwdFb::new();
        let root = fb.add_table_with_refs(
            11,
            &[
                (2, FwdField::U8(GeometryType::Polygon as u8)),
                (8, FwdField::U64(4)),
                (9, FwdField::U16(16)),
            ],
            &[0, 1, 10],
            |f| {
                let name = f.add_str_raw(b"parcels");
                let env = f.add_f64_vec(&[-10.0, 20.0, 30.0, 40.0]);
                let crs = f.add_table_with_refs(
                    6,
                    &[(1, FwdField::I32(32610))],
                    &[0, 2, 4, 5],
                    |f2| {
                        vec![
                            f2.add_str_raw(b"EPSG"),
                            f2.add_str_raw(b"WGS 84 / UTM zone 10N"),
                            f2.add_str_raw(b"PROJCS[\"UTM10N\"]"),
                            f2.add_str_raw(b"EPSG:32610"),
                        ]
                    },
                );
                vec![name, env, crs]
            },
        );
        let hdr_bytes = fb.finish(root);
        let hdr = parse_header_bytes(&hdr_bytes, 100, Some(500)).unwrap();
        assert_eq!(hdr.name.as_deref(), Some("parcels"));
        assert_eq!(hdr.envelope, Some([-10.0, 20.0, 30.0, 40.0]));
        assert_eq!(hdr.geometry_type, GeometryType::Polygon);
        assert_eq!(hdr.features_count, 4);
        assert_eq!(hdr.index_node_size, 16);
        assert_eq!(hdr.index_offset, 100);
        // 4 features with node_size=16 => 1 root + 4 leaves = 5 nodes * 40 bytes = 200 bytes.
        assert_eq!(hdr.features_offset, 300);
        let crs = hdr.crs.expect("CRS metadata should be parsed");
        assert_eq!(crs.org.as_deref(), Some("EPSG"));
        assert_eq!(crs.code, 32610);
        assert_eq!(crs.name.as_deref(), Some("WGS 84 / UTM zone 10N"));
        assert_eq!(crs.wkt.as_deref(), Some("PROJCS[\"UTM10N\"]"));
        assert_eq!(crs.code_string.as_deref(), Some("EPSG:32610"));
    }

    #[test]
    fn parse_feature_bytes_missing_geometry_yields_null_geometry() {
        let feat_bytes = make_single_table_fb(&[]);
        let header = ZoneHeader {
            name: None,
            envelope: None,
            geometry_type: GeometryType::Polygon,
            columns: vec![],
            features_count: 1,
            index_node_size: 0,
            crs: None,
            index_offset: 0,
            features_offset: 0,
            total_size: None,
        };
        let feat = parse_feature_bytes(&feat_bytes, &header, None).unwrap();
        assert_eq!(feat.geometry, ZoneGeometry::Null);
        assert_eq!(feat.id, None);
        assert!(feat.properties.is_empty());
    }

    #[test]
    fn parse_feature_bytes_per_feature_columns_override_header_columns() {
        let mut raw_props = Vec::new();
        raw_props.extend_from_slice(&0u16.to_le_bytes());
        raw_props.extend_from_slice(&99i32.to_le_bytes());

        let mut fb = FwdFb::new();
        let root = fb.add_table_with_refs(3, &[], &[1, 2], |f| {
            let props_vec = f.add_bytes_vec(&raw_props);
            let cols_vec = f.add_table_vec_with(1, |f2| {
                let c0 = f2.add_table_with_refs(
                    2,
                    &[(1, FwdField::U8(ColumnType::Int as u8))],
                    &[0],
                    |f3| vec![f3.add_str_raw(b"local_id")],
                );
                vec![c0]
            });
            vec![props_vec, cols_vec]
        });
        let feat_bytes = fb.finish(root);

        let header = ZoneHeader {
            name: None,
            envelope: None,
            geometry_type: GeometryType::Point,
            columns: vec![col("header_col", ColumnType::String)],
            features_count: 1,
            index_node_size: 0,
            crs: None,
            index_offset: 0,
            features_offset: 0,
            total_size: None,
        };
        let feat = parse_feature_bytes(&feat_bytes, &header, Some("local_id")).unwrap();
        assert_eq!(feat.id, Some(ZoneValue::Int(99)));
        assert_eq!(feat.properties.get("local_id"), Some(&ZoneValue::Int(99)));
        assert!(!feat.properties.contains_key("header_col"));
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod fgb_stream_unit_tests {
    use cogzilla_io::MemoryByteStore;

    use super::test_fgb_builder::{PolygonFgbFeature, build_polygon_fgb};
    use super::*;

    fn unit_square_feature(x0: f64, y0: f64, id: i64, label: &str) -> PolygonFgbFeature {
        let bbox = [x0, y0, x0 + 1.0, y0 + 1.0];
        let ring = vec![
            [x0, y0],
            [x0 + 1.0, y0],
            [x0 + 1.0, y0 + 1.0],
            [x0, y0 + 1.0],
            [x0, y0],
        ];
        let mut props = BTreeMap::new();
        props.insert("id".into(), ZoneValue::Int(id));
        props.insert("label".into(), ZoneValue::String(label.into()));
        (bbox, vec![ring], props)
    }

    fn default_cols() -> &'static [(&'static str, ColumnType)] {
        &[("id", ColumnType::Int), ("label", ColumnType::String)]
    }

    #[tokio::test]
    async fn fgb_source_rejects_bad_magic_bytes() {
        let store = MemoryByteStore::new();
        store.insert("mem://bad.fgb", b"NOT_A_FLATGEOBUF_FILE".to_vec());
        let err = FgbZoneSource::open_with_store(store, "mem://bad.fgb", 1024 * 1024)
            .await
            .unwrap_err();
        assert!(matches!(err, IoError::InvalidZone(_)));
    }

    #[tokio::test]
    async fn fgb_source_rejects_parquet_uri() {
        let store = MemoryByteStore::new();
        store.insert("mem://zones.parquet", b"PAR1xxxxPAR1".to_vec());
        let err = FgbZoneSource::open_with_store(store, "mem://zones.parquet", 1024 * 1024)
            .await
            .unwrap_err();
        assert!(matches!(err, IoError::InvalidZone(_)));
    }

    #[tokio::test]
    async fn fgb_source_rejects_par1_magic_bytes() {
        let store = MemoryByteStore::new();
        store.insert("mem://disguised.fgb", b"PAR1xxxxxxxxxxxx".to_vec());
        let err = FgbZoneSource::open_with_store(store, "mem://disguised.fgb", 1024 * 1024)
            .await
            .unwrap_err();
        assert!(matches!(err, IoError::InvalidZone(_)));
    }

    #[tokio::test]
    async fn fgb_source_rejects_max_zones_bytes_below_12() {
        let fgb = build_polygon_fgb(
            &[unit_square_feature(0.0, 0.0, 1, "a")],
            default_cols(),
            Some(4326),
            None,
            16,
        );
        let store = MemoryByteStore::new();
        store.insert("mem://small_cap.fgb", fgb);
        let err = FgbZoneSource::open_with_store(store, "mem://small_cap.fgb", 11)
            .await
            .unwrap_err();
        assert!(matches!(err, IoError::InvalidZone(_)));
    }

    #[tokio::test]
    async fn fgb_source_rejects_invalid_header_size_below_4() {
        let mut raw = Vec::new();
        raw.extend_from_slice(MAGIC_FGB_V3);
        raw.push(0x01);
        raw.extend_from_slice(&2u32.to_le_bytes()); // header_size = 2 < 4
        raw.extend_from_slice(&[0u8; 16]);
        let store = MemoryByteStore::new();
        store.insert("mem://bad_hdr_sz.fgb", raw);
        let err = FgbZoneSource::open_with_store(store, "mem://bad_hdr_sz.fgb", 1024 * 1024)
            .await
            .unwrap_err();
        assert!(matches!(err, IoError::InvalidZone(_)));
    }

    #[tokio::test]
    async fn fgb_source_rejects_header_exceeding_max_zones_bytes() {
        let fgb = build_polygon_fgb(
            &[unit_square_feature(0.0, 0.0, 1, "a")],
            default_cols(),
            Some(4326),
            None,
            16,
        );
        let store = MemoryByteStore::new();
        store.insert("mem://hdr_cap.fgb", fgb);
        // Cap is >= 12 so initial sniff runs, but smaller than 12 + header_size.
        let err = FgbZoneSource::open_with_store(store, "mem://hdr_cap.fgb", 20)
            .await
            .unwrap_err();
        assert!(matches!(err, IoError::InvalidZone(_)));
    }

    #[tokio::test]
    async fn fgb_source_column_projection_retains_only_requested_columns() {
        let fgb = build_polygon_fgb(
            &[unit_square_feature(0.0, 0.0, 7, "forest")],
            default_cols(),
            Some(4326),
            None,
            16,
        );
        let store = MemoryByteStore::new();
        store.insert("mem://proj.fgb", fgb);
        let src = FgbZoneSource::open_with_store(store, "mem://proj.fgb", 1024 * 1024)
            .await
            .unwrap();
        let mut stream = src
            .prepare_query_with_columns(None, Some("id"), Some(&["label".to_string()]), 10)
            .await
            .unwrap();
        let batch = stream.next_batch().await.unwrap().unwrap();
        assert_eq!(batch.len(), 1);
        assert_eq!(batch[0].id, Some(ZoneValue::Int(7)));
        assert_eq!(
            batch[0].properties.get("label"),
            Some(&ZoneValue::String("forest".into()))
        );
        assert!(!batch[0].properties.contains_key("id"));
    }

    #[tokio::test]
    async fn fgb_source_rejects_unknown_column_in_projection() {
        let fgb = build_polygon_fgb(
            &[unit_square_feature(0.0, 0.0, 1, "a")],
            default_cols(),
            Some(4326),
            None,
            16,
        );
        let store = MemoryByteStore::new();
        store.insert("mem://bad_col.fgb", fgb);
        let src = FgbZoneSource::open_with_store(store, "mem://bad_col.fgb", 1024 * 1024)
            .await
            .unwrap();
        let err = src
            .prepare_query_with_columns(None, None, Some(&["nonexistent".to_string()]), 10)
            .await
            .unwrap_err();
        assert!(matches!(err, IoError::InvalidZone(_)));
    }

    #[tokio::test]
    async fn fgb_source_disjoint_envelope_returns_empty_immediately() {
        let fgb = build_polygon_fgb(
            &[unit_square_feature(0.0, 0.0, 1, "a")],
            default_cols(),
            Some(4326),
            None,
            16,
        );
        let store = MemoryByteStore::new();
        store.insert("mem://disjoint.fgb", fgb);
        let src = FgbZoneSource::open_with_store(store.clone(), "mem://disjoint.fgb", 1024 * 1024)
            .await
            .unwrap();
        let reqs_after_open = store.requests();
        let mut stream = src
            .prepare_query(Some([50.0, 50.0, 60.0, 60.0]), Some("id"), 10)
            .await
            .unwrap();
        assert_eq!(stream.matched_count_hint(), Some(0));
        assert_eq!(store.requests(), reqs_after_open);
        assert!(stream.next_batch().await.unwrap().is_none());
    }

    #[tokio::test]
    async fn fgb_source_boundary_touching_bbox_keeps_feature() {
        let fgb = build_polygon_fgb(
            &[
                unit_square_feature(0.0, 0.0, 1, "touch"),
                unit_square_feature(5.0, 5.0, 2, "far"),
            ],
            default_cols(),
            Some(4326),
            None,
            16,
        );
        let store = MemoryByteStore::new();
        store.insert("mem://touch.fgb", fgb);
        let src = FgbZoneSource::open_with_store(store, "mem://touch.fgb", 1024 * 1024)
            .await
            .unwrap();
        // Shares exact corner (1.0, 1.0) with feature 1.
        let mut stream = src
            .prepare_query(Some([1.0, 1.0, 2.0, 2.0]), Some("id"), 10)
            .await
            .unwrap();
        let batch = stream.next_batch().await.unwrap().unwrap();
        assert_eq!(batch.len(), 1);
        assert_eq!(batch[0].id, Some(ZoneValue::Int(1)));
    }

    #[tokio::test]
    async fn fgb_source_indexed_max_features_exceeded_returns_invalid_zone() {
        let feats = [
            unit_square_feature(0.0, 0.0, 1, "a"),
            unit_square_feature(2.0, 0.0, 2, "b"),
            unit_square_feature(4.0, 0.0, 3, "c"),
        ];
        let fgb = build_polygon_fgb(&feats, default_cols(), Some(4326), None, 16);
        let store = MemoryByteStore::new();
        store.insert("mem://max_feats.fgb", fgb);
        let src = FgbZoneSource::open_with_store(store, "mem://max_feats.fgb", 1024 * 1024)
            .await
            .unwrap();
        let err = src.prepare_query(None, Some("id"), 2).await.unwrap_err();
        assert!(matches!(err, IoError::InvalidZone(_)));
    }

    #[tokio::test]
    async fn fgb_source_indexed_max_features_exact_match_succeeds() {
        let feats = [
            unit_square_feature(0.0, 0.0, 1, "a"),
            unit_square_feature(2.0, 0.0, 2, "b"),
        ];
        let fgb = build_polygon_fgb(&feats, default_cols(), Some(4326), None, 16);
        let store = MemoryByteStore::new();
        store.insert("mem://exact_max.fgb", fgb);
        let src = FgbZoneSource::open_with_store(store, "mem://exact_max.fgb", 1024 * 1024)
            .await
            .unwrap();
        let mut stream = src.prepare_query(None, Some("id"), 2).await.unwrap();
        let batch = stream.next_batch().await.unwrap().unwrap();
        assert_eq!(batch.len(), 2);
    }

    #[tokio::test]
    async fn fgb_source_empty_file_yields_none() {
        let fgb = build_polygon_fgb(&[], default_cols(), Some(4326), None, 16);
        let store = MemoryByteStore::new();
        store.insert("mem://empty.fgb", fgb);
        let src = FgbZoneSource::open_with_store(store, "mem://empty.fgb", 1024 * 1024)
            .await
            .unwrap();
        assert_eq!(src.header().features_count, 0);
        let mut stream = src.prepare_query(None, Some("id"), 10).await.unwrap();
        assert!(stream.next_batch().await.unwrap().is_none());
    }

    #[tokio::test]
    async fn fgb_source_indexed_streams_multiple_batches_above_64_features() {
        let feats: Vec<_> = (0..70)
            .map(|i| unit_square_feature((i as f64) * 2.0, 0.0, i as i64, "cell"))
            .collect();
        let fgb = build_polygon_fgb(&feats, default_cols(), Some(4326), None, 16);
        let store = MemoryByteStore::new();
        store.insert("mem://batch70.fgb", fgb);
        let src = FgbZoneSource::open_with_store(store, "mem://batch70.fgb", 1024 * 1024)
            .await
            .unwrap();
        let mut stream = src.prepare_query(None, Some("id"), 0).await.unwrap();
        assert_eq!(stream.matched_count_hint(), Some(70));
        let b1 = stream.next_batch().await.unwrap().unwrap();
        let b2 = stream.next_batch().await.unwrap().unwrap();
        assert_eq!(b1.len(), 64);
        assert_eq!(b2.len(), 6);
        assert!(stream.next_batch().await.unwrap().is_none());
    }

    #[tokio::test]
    async fn fgb_source_unindexed_bbox_filter_skips_disjoint_features() {
        let feats = [
            unit_square_feature(0.0, 0.0, 10, "hit"),
            unit_square_feature(10.0, 10.0, 20, "miss"),
            unit_square_feature(1.0, 0.0, 30, "touch"),
        ];
        let fgb = build_polygon_fgb(&feats, default_cols(), Some(4326), None, 0);
        let store = MemoryByteStore::new();
        store.insert("mem://unindexed_bbox.fgb", fgb);
        let src = FgbZoneSource::open_with_store(store, "mem://unindexed_bbox.fgb", 1024 * 1024)
            .await
            .unwrap();
        let mut stream = src
            .prepare_query(Some([0.5, 0.5, 1.0, 1.0]), Some("id"), 10)
            .await
            .unwrap();
        assert_eq!(stream.matched_count_hint(), None);
        let batch = stream.next_batch().await.unwrap().unwrap();
        let ids: Vec<_> = batch.iter().map(|f| f.id.clone()).collect();
        assert_eq!(ids, vec![Some(ZoneValue::Int(10)), Some(ZoneValue::Int(30))]);
        assert!(stream.next_batch().await.unwrap().is_none());
    }

    #[tokio::test]
    async fn fgb_source_unindexed_max_features_exceeded_returns_invalid_zone() {
        let feats = [
            unit_square_feature(0.0, 0.0, 1, "a"),
            unit_square_feature(2.0, 0.0, 2, "b"),
        ];
        let fgb = build_polygon_fgb(&feats, default_cols(), Some(4326), None, 0);
        let store = MemoryByteStore::new();
        store.insert("mem://unindexed_max.fgb", fgb);
        let src = FgbZoneSource::open_with_store(store, "mem://unindexed_max.fgb", 1024 * 1024)
            .await
            .unwrap();
        let mut stream = src.prepare_query(None, Some("id"), 1).await.unwrap();
        assert!(matches!(stream.next_batch().await, Err(IoError::InvalidZone(_))));
    }

    #[tokio::test]
    async fn fgb_source_polygon_with_hole_roundtrips_through_stream() {
        let exterior = vec![[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [0.0, 0.0]];
        let hole = vec![[3.0, 3.0], [7.0, 3.0], [7.0, 7.0], [3.0, 7.0], [3.0, 3.0]];
        let mut props = BTreeMap::new();
        props.insert("id".into(), ZoneValue::Int(5));
        let fgb = build_polygon_fgb(
            &[([0.0, 0.0, 10.0, 10.0], vec![exterior.clone(), hole.clone()], props)],
            &[("id", ColumnType::Int)],
            Some(4326),
            None,
            16,
        );
        let store = MemoryByteStore::new();
        store.insert("mem://hole.fgb", fgb);
        let src = FgbZoneSource::open_with_store(store, "mem://hole.fgb", 1024 * 1024)
            .await
            .unwrap();
        let mut stream = src.prepare_query(None, Some("id"), 10).await.unwrap();
        let batch = stream.next_batch().await.unwrap().unwrap();
        assert_eq!(batch[0].geometry, ZoneGeometry::Polygon(vec![exterior, hole]));
    }

    #[tokio::test]
    async fn zone_source_extensionless_sniffs_fgb_magic_bytes() {
        let fgb = build_polygon_fgb(
            &[unit_square_feature(0.0, 0.0, 42, "sniffed")],
            default_cols(),
            Some(3857),
            Some("PROJCS[\"WebMercator\"]"),
            16,
        );
        let store = MemoryByteStore::new();
        store.insert("mem://presigned/object_without_ext", fgb);
        let zsrc = ZoneSource::open_with_store(
            store,
            "mem://presigned/object_without_ext",
            1024 * 1024,
        )
        .await
        .unwrap();
        assert_eq!(zsrc.file_bbox(), Some([0.0, 0.0, 1.0, 1.0]));
        match zsrc.crs_info() {
            Some(ZoneCrsInfo::Fgb(meta)) => {
                assert_eq!(meta.code, 3857);
                assert_eq!(meta.wkt.as_deref(), Some("PROJCS[\"WebMercator\"]"));
            }
            other => panic!("expected FGB CRS info, got {other:?}"),
        }
        let mut stream = zsrc.prepare_query(None, Some("id"), None, 10).await.unwrap();
        let batch = stream.next_batch().await.unwrap().unwrap();
        assert_eq!(batch.len(), 1);
        assert_eq!(batch[0].id, Some(ZoneValue::Int(42)));
    }

    #[tokio::test]
    async fn zone_source_extensionless_rejects_unknown_magic_bytes() {
        let store = MemoryByteStore::new();
        store.insert("mem://presigned/unknown", b"RANDOM_GARBAGE_BYTES_1234".to_vec());
        let err = ZoneSource::open_with_store(store, "mem://presigned/unknown", 1024 * 1024)
            .await
            .unwrap_err();
        assert!(matches!(err, IoError::InvalidZone(_)));
    }

    #[tokio::test]
    async fn zone_source_extensionless_rejects_max_zones_bytes_below_12() {
        let fgb = build_polygon_fgb(
            &[unit_square_feature(0.0, 0.0, 1, "a")],
            default_cols(),
            Some(4326),
            None,
            16,
        );
        let store = MemoryByteStore::new();
        store.insert("mem://presigned/tiny_cap", fgb);
        let err = ZoneSource::open_with_store(store, "mem://presigned/tiny_cap", 8)
            .await
            .unwrap_err();
        assert!(matches!(err, IoError::InvalidZone(_)));
    }
}
