#![forbid(unsafe_code)]
//! Pure-Rust, zero-`unsafe`, ranged FlatGeobuf (`.fgb`) & GeoParquet (`.parquet`/`.geoparquet`)
//! zone readers over `CogSource` (#731, #784).
//!
//! Fetches only the header/footer + intersecting spatial index nodes / RowGroups + projected
//! columns using [`coalesce_ranges`], enforcing `COGZILLA_MAX_ZONES_BYTES` across every read.

use std::collections::BTreeMap;

use bytes::Bytes;

use crate::zones_parquet::{GeoparquetFeatureStream, GeoparquetZoneSource};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use cogzilla_io::CogSource;
use cogzilla_io::internal::coalesce_ranges;
use cogzilla_io::{ByteStore, IoError, RemoteValidator, TileByteReq};
pub use cogzilla_zonal::zone_types::{ZoneFeature, ZoneGeometry, ZoneReadMetrics, ZoneValue};

/// Default [`cogzilla_io::ByteStore`] for `ZoneSource`, `FgbZoneSource`, and
/// `GeoparquetZoneSource`: [`CogSource`] on `native-io` and
/// [`cogzilla_io::MemoryByteStore`] otherwise.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub type DefaultZoneStore = CogSource;
/// Default [`cogzilla_io::ByteStore`] for `ZoneSource`, `FgbZoneSource`, and
/// `GeoparquetZoneSource`: `CogSource` on `native-io` and
/// [`cogzilla_io::MemoryByteStore`] otherwise.
#[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
pub type DefaultZoneStore = cogzilla_io::MemoryByteStore;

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
    fn from_u8(v: u8) -> Result<Self, FbError> {
        Ok(match v {
            0 => Self::Unknown,
            1 => Self::Point,
            2 => Self::LineString,
            3 => Self::Polygon,
            4 => Self::MultiPoint,
            5 => Self::MultiLineString,
            6 => Self::MultiPolygon,
            7 => Self::GeometryCollection,
            _ => {
                return Err(FbError::new(format!(
                    "unsupported FlatGeobuf geometry type {v}"
                )));
            }
        })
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
    GeoParquet(parqour::geoparquet::GeoCrsState),
}

fn is_fgb_uri(uri: &str) -> bool {
    let base = uri.split(['?', '#']).next().unwrap_or(uri).trim();
    base.to_ascii_lowercase().ends_with(".fgb")
}

fn is_geoparquet_uri(uri: &str) -> bool {
    cogzilla_rt::uri::is_geoparquet_path(uri)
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

use cogzilla_raster::flatbuffers::{FbError, FbTable};

fn fb_to_io(err: FbError) -> IoError {
    IoError::InvalidZone(err.into_detail())
}

// ============================================================================
// Packed Hilbert R-Tree layout helpers
// ============================================================================

/// Compute `(start_node_idx, end_node_idx)` per level from root (`[0]`) down to leaves (`[last]`).
///
/// Follows the FlatGeobuf `PackedRTree::generateLevelBounds` specification (`do { ... } while (n > 1)`),
/// which always emits at least two levels (a root level and a leaf level) even when `num_items == 1`.
/// Errors when the total node count overflows `u64` (a header claiming close to `u64::MAX` features).
pub fn packed_rtree_level_bounds(
    num_items: u64,
    node_size: u16,
) -> Result<Vec<(u64, u64)>, IoError> {
    if num_items == 0 || node_size == 0 {
        return Ok(Vec::new());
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
        let end = off
            .checked_add(c)
            .ok_or_else(|| IoError::InvalidZone("FlatGeobuf tree size overflow".into()))?;
        bounds.push((off, end));
        off = end;
    }
    Ok(bounds)
}

fn parse_columns(tables: &[FbTable<'_>]) -> Result<Vec<ZoneColumn>, FbError> {
    let mut cols = Vec::with_capacity(tables.len());
    for t in tables {
        let name = t.get_string(0)?.unwrap_or_default();
        let col_type = t.get_u8(1, ColumnType::Byte as u8)?;
        cols.push(ZoneColumn { name, col_type });
    }
    Ok(cols)
}

fn parse_header_bytes(
    hdr_buf: &[u8],
    index_offset: u64,
    total_size: Option<u64>,
) -> Result<ZoneHeader, IoError> {
    let (name, envelope, geometry_type, columns, features_count, index_node_size, crs) =
        (|| -> Result<_, FbError> {
            let tbl = FbTable::root(hdr_buf)?;
            let name = tbl.get_string(0)?;
            let env_vec = tbl.get_f64_vec(1)?;
            let envelope =
                (env_vec.len() >= 4).then(|| [env_vec[0], env_vec[1], env_vec[2], env_vec[3]]);
            let geometry_type = GeometryType::from_u8(tbl.get_u8(2, GeometryType::Unknown as u8)?)?;
            let _has_z = tbl.get_bool(3, false)?;
            let _has_m = tbl.get_bool(4, false)?;
            let _has_t = tbl.get_bool(5, false)?;
            let _has_tm = tbl.get_bool(6, false)?;
            let columns = parse_columns(&tbl.get_table_vec(7)?)?;
            let features_count = tbl.get_u64(8, 0)?;
            let index_node_size = tbl.get_u16(9, 16)?;
            let crs = if let Some(ct) = tbl.get_table(10)? {
                Some(ZoneCrsMeta {
                    org: ct.get_string(0)?,
                    code: ct.get_i32(1, 0)?,
                    name: ct.get_string(2)?,
                    wkt: ct.get_string(4)?,
                    code_string: ct.get_string(5)?,
                })
            } else {
                None
            };
            Ok((
                name,
                envelope,
                geometry_type,
                columns,
                features_count,
                index_node_size,
                crs,
            ))
        })()
        .map_err(fb_to_io)?;

    let tree_nodes = packed_rtree_level_bounds(features_count, index_node_size)?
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

/// Bounds-checked `raw[pos..pos + len]` for untrusted length prefixes (#2830).
fn checked_slice<'a>(
    raw: &'a [u8],
    pos: usize,
    len: usize,
    what: &str,
) -> Result<&'a [u8], IoError> {
    pos.checked_add(len)
        .and_then(|end| raw.get(pos..end))
        .ok_or_else(|| IoError::InvalidZone(format!("truncated {what}")))
}

/// Byte offset and length of R-tree nodes `[s, s + count)` (#2830).
fn rtree_node_request(index_offset: u64, s: u64, count: u64) -> Result<(u64, u32), IoError> {
    let node = NODE_BYTES as u64;
    let err = || IoError::InvalidZone("FlatGeobuf R-tree node range overflows".into());
    let start = s
        .checked_mul(node)
        .and_then(|b| index_offset.checked_add(b))
        .ok_or_else(err)?;
    let len = count
        .checked_mul(node)
        .and_then(|b| u32::try_from(b).ok())
        .ok_or_else(err)?;
    start.checked_add(u64::from(len)).ok_or_else(err)?;
    Ok((start, len))
}

/// Absolute feature offset `features_offset + rel` (#2830).
fn feature_abs_offset(features_offset: u64, rel: u64) -> Result<u64, IoError> {
    features_offset
        .checked_add(rel)
        .ok_or_else(|| IoError::InvalidZone("FlatGeobuf feature offset overflows".into()))
}

/// Join a probed head and a follow-up read into exactly `need` bytes, rejecting
/// short reads. Allocation is sized from bytes actually read, never from the
/// untrusted length prefix (#2830).
fn assemble_tail_feature(head: &[u8], rest: &[u8], need: u64) -> Result<Bytes, IoError> {
    let have = head.len() as u64 + rest.len() as u64;
    if have < need {
        return Err(IoError::InvalidZone(
            "truncated trailing FlatGeobuf feature".into(),
        ));
    }
    let mut full = Vec::with_capacity(head.len() + rest.len());
    full.extend_from_slice(head);
    full.extend_from_slice(rest);
    full.truncate(need as usize);
    Ok(Bytes::from(full))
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
                let len = u32::from_le_bytes(read_array_at::<4>(raw, pos, "truncated String len")?)
                    as usize;
                pos += 4;
                let sbytes = checked_slice(raw, pos, len, "String value")?;
                pos += len;
                let s = std::str::from_utf8(sbytes)
                    .map_err(|_| IoError::InvalidZone("non-UTF8 String property".into()))?;
                ZoneValue::String(s.to_string())
            }
            ColumnType::Json => {
                let len = u32::from_le_bytes(read_array_at::<4>(raw, pos, "truncated Json len")?)
                    as usize;
                pos += 4;
                let sbytes = checked_slice(raw, pos, len, "Json value")?;
                pos += len;
                let s = std::str::from_utf8(sbytes)
                    .map_err(|_| IoError::InvalidZone("non-UTF8 Json property".into()))?;
                ZoneValue::Json(s.to_string())
            }
            ColumnType::Binary => {
                let len = u32::from_le_bytes(read_array_at::<4>(raw, pos, "truncated Binary len")?)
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

fn split_xy_pairs(xy: &[f64]) -> Result<&[[f64; 2]], IoError> {
    let (pairs, tail) = xy.as_chunks::<2>();
    if !tail.is_empty() {
        return Err(IoError::InvalidZone("odd FlatGeobuf xy length".into()));
    }
    Ok(pairs)
}

fn split_rings(pts: &[[f64; 2]], ends: &[u32]) -> Result<Vec<Vec<[f64; 2]>>, IoError> {
    if ends.is_empty() {
        return Ok(if pts.is_empty() {
            Vec::new()
        } else {
            vec![pts.to_vec()]
        });
    }
    let mut rings = Vec::with_capacity(ends.len());
    let mut start = 0usize;
    for &end_u32 in ends {
        let end = end_u32 as usize;
        if end <= start || end > pts.len() {
            return Err(IoError::InvalidZone(format!(
                "invalid FlatGeobuf geometry ring end {end} (len {})",
                pts.len()
            )));
        }
        rings.push(pts[start..end].to_vec());
        start = end;
    }
    if start != pts.len() {
        return Err(IoError::InvalidZone(
            "FlatGeobuf ring ends do not cover all points".into(),
        ));
    }
    Ok(rings)
}

/// Total geometry tables parsed per feature; FlatBuffers offsets may alias, so a tiny buffer
/// could otherwise expand exponentially through `parts`.
const MAX_GEOMETRY_NODES: usize = 262_144;

fn parse_geometry(
    tbl: FbTable<'_>,
    default_type: GeometryType,
    depth: usize,
    budget: &mut usize,
) -> Result<ZoneGeometry, IoError> {
    if *budget == 0 {
        return Err(IoError::InvalidZone(
            "FlatGeobuf feature exceeds geometry node limit".into(),
        ));
    }
    *budget -= 1;
    if depth > 8 {
        return Err(IoError::InvalidZone(
            "FlatGeobuf nested geometry depth exceeds limit".into(),
        ));
    }
    let raw_type = tbl
        .get_u8(6, GeometryType::Unknown as u8)
        .map_err(fb_to_io)?;
    let gtype = match GeometryType::from_u8(raw_type).map_err(fb_to_io)? {
        GeometryType::Unknown => default_type,
        ty => ty,
    };
    let ends = tbl.get_u32_vec(0).map_err(fb_to_io)?;
    let xy = tbl.get_f64_vec(1).map_err(fb_to_io)?;
    let pts = split_xy_pairs(&xy)?;
    let parts = tbl.get_table_vec(7).map_err(fb_to_io)?;

    match gtype {
        GeometryType::Point => Ok(pts
            .first()
            .copied()
            .map_or(ZoneGeometry::Null, ZoneGeometry::Point)),
        GeometryType::MultiPoint => Ok(ZoneGeometry::MultiPoint(pts.to_vec())),
        GeometryType::LineString => Ok(ZoneGeometry::LineString(pts.to_vec())),
        GeometryType::MultiLineString => {
            Ok(ZoneGeometry::MultiLineString(split_rings(pts, &ends)?))
        }
        GeometryType::Polygon => Ok(ZoneGeometry::Polygon(split_rings(pts, &ends)?)),
        GeometryType::MultiPolygon => {
            if !parts.is_empty() {
                let mut polys = Vec::with_capacity(parts.len());
                for pt in parts {
                    match parse_geometry(pt, GeometryType::Polygon, depth + 1, budget)? {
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
            } else if !pts.is_empty() || !ends.is_empty() {
                Ok(ZoneGeometry::MultiPolygon(vec![split_rings(pts, &ends)?]))
            } else {
                Ok(ZoneGeometry::MultiPolygon(Vec::new()))
            }
        }
        GeometryType::GeometryCollection => {
            let mut geoms = Vec::with_capacity(parts.len());
            for pt in parts {
                geoms.push(parse_geometry(
                    pt,
                    GeometryType::Unknown,
                    depth + 1,
                    budget,
                )?);
            }
            Ok(ZoneGeometry::GeometryCollection(geoms))
        }
        GeometryType::Unknown => {
            if !parts.is_empty() {
                let mut geoms = Vec::with_capacity(parts.len());
                for pt in parts {
                    geoms.push(parse_geometry(
                        pt,
                        GeometryType::Unknown,
                        depth + 1,
                        budget,
                    )?);
                }
                Ok(ZoneGeometry::GeometryCollection(geoms))
            } else if !ends.is_empty() || pts.len() >= 3 {
                Ok(ZoneGeometry::Polygon(split_rings(pts, &ends)?))
            } else if let Some(&point) = pts.first() {
                Ok(ZoneGeometry::Point(point))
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
    let tbl = FbTable::root(feat_buf).map_err(fb_to_io)?;
    let mut budget = MAX_GEOMETRY_NODES;
    let geom = match tbl.get_table(0).map_err(fb_to_io)? {
        Some(gt) => parse_geometry(gt, header.geometry_type, 0, &mut budget)?,
        None => ZoneGeometry::Null,
    };
    let feat_cols_tbls = tbl.get_table_vec(2).map_err(fb_to_io)?;
    let cols_owned: Option<Vec<ZoneColumn>> = if !feat_cols_tbls.is_empty() {
        Some(parse_columns(&feat_cols_tbls).map_err(fb_to_io)?)
    } else {
        None
    };
    let cols: &[ZoneColumn] = cols_owned.as_deref().unwrap_or(&header.columns);
    let properties = match tbl.get_bytes_vec(1).map_err(fb_to_io)? {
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
    Geoparquet(GeoparquetZoneSource<S>),
}

impl<S: ByteStore> std::fmt::Debug for ZoneSource<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Fgb(s) => f.debug_tuple("ZoneSource::Fgb").field(s).finish(),
            Self::Geoparquet(s) => f.debug_tuple("ZoneSource::Geoparquet").field(s).finish(),
        }
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl ZoneSource<CogSource> {
    /// Open a cloud-native zone source by URI extension or magic-byte sniffing.
    pub async fn open(source: CogSource, uri: &str, max_zones_bytes: u64) -> Result<Self, IoError> {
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
            {
                return GeoparquetZoneSource::open_with_store(store, uri, max_zones_bytes)
                    .await
                    .map(Self::Geoparquet);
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
        let validator =
            (rr.etag.is_some() || rr.last_modified.is_some()).then(|| RemoteValidator {
                etag: rr.etag.clone(),
                last_modified: rr.last_modified.clone(),
            });
        let prefix = rr.bytes;
        if prefix.len() >= 4 && &prefix[0..4] == MAGIC_PARQUET {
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
            Self::Geoparquet(pq) => pq.geo_crs_state().cloned().map(ZoneCrsInfo::GeoParquet),
        }
    }

    pub fn file_bbox(&self) -> Option<[f64; 4]> {
        match self {
            Self::Fgb(fgb) => fgb.header().envelope,
            Self::Geoparquet(pq) => pq.file_bbox(),
        }
    }

    pub fn metrics(&self) -> ZoneReadMetrics {
        match self {
            Self::Fgb(fgb) => fgb.metrics(),
            Self::Geoparquet(pq) => pq.metrics(),
        }
    }

    pub async fn prepare_query(
        self,
        spatial_filter: impl Into<SpatialFilter>,
        id_field: Option<&str>,
        columns: Option<&[String]>,
        max_features: usize,
    ) -> Result<ZoneFeatureStream<S>, IoError> {
        let spatial_filter = spatial_filter.into();
        match self {
            Self::Fgb(fgb) => fgb
                .prepare_query_with_columns(spatial_filter, id_field, columns, max_features)
                .await
                .map(ZoneFeatureStream::Fgb),
            Self::Geoparquet(pq) => pq
                .prepare_query(spatial_filter, id_field, columns, max_features)
                .await
                .map(ZoneFeatureStream::Geoparquet),
        }
    }
}

/// Spatial bounding-box filter for streaming zone queries.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum SpatialFilter {
    /// No spatial restriction.
    #[default]
    Unrestricted,
    /// Intersect features against `[min_x, min_y, max_x, max_y]`.
    Bounds([f64; 4]),
    /// Provably empty spatial intersection; yields no features after source/column validation.
    Empty,
}

impl From<Option<[f64; 4]>> for SpatialFilter {
    fn from(bbox: Option<[f64; 4]>) -> Self {
        match bbox {
            Some(b) => Self::Bounds(b),
            None => Self::Unrestricted,
        }
    }
}

/// Format-agnostic async batch stream of zone features across FlatGeobuf and GeoParquet.
#[allow(clippy::large_enum_variant)]
pub enum ZoneFeatureStream<S: ByteStore = DefaultZoneStore> {
    Fgb(FgbFeatureStream<S>),
    Geoparquet(GeoparquetFeatureStream<S>),
}

impl<S: ByteStore> std::fmt::Debug for ZoneFeatureStream<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Fgb(s) => f.debug_tuple("ZoneFeatureStream::Fgb").field(s).finish(),
            Self::Geoparquet(s) => f
                .debug_tuple("ZoneFeatureStream::Geoparquet")
                .field(s)
                .finish(),
        }
    }
}

impl<S: ByteStore> ZoneFeatureStream<S> {
    pub fn metrics(&self) -> ZoneReadMetrics {
        match self {
            Self::Fgb(s) => s.metrics(),
            Self::Geoparquet(s) => s.metrics(),
        }
    }

    pub fn matched_count_hint(&self) -> Option<usize> {
        match self {
            Self::Fgb(s) => s.matched_count_hint(),
            Self::Geoparquet(s) => s.matched_count_hint(),
        }
    }

    pub async fn next_batch(&mut self) -> Result<Option<Vec<ZoneFeature>>, IoError> {
        match self {
            Self::Fgb(s) => s.next_batch().await,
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
    pub async fn open(source: CogSource, uri: &str, max_zones_bytes: u64) -> Result<Self, IoError> {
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

        let validator =
            (rr.etag.is_some() || rr.last_modified.is_some()).then(|| RemoteValidator {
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

        let header =
            parse_header_bytes(&prefix[12..index_offset as usize], index_offset, total_size)?;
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
        self.metrics.bytes_read = self
            .metrics
            .bytes_read
            .saturating_add(rr.bytes.len() as u64);
        self.metrics.range_requests += 1;
        if self.max_zones_bytes > 0 && self.metrics.bytes_read > self.max_zones_bytes {
            return Err(IoError::InvalidZone(format!(
                "zone source read ({} B) exceeds max_zones_bytes ({} B)",
                self.metrics.bytes_read, self.max_zones_bytes
            )));
        }
        Ok(rr.bytes)
    }

    /// Query matching features matching `spatial_filter` (in the `.fgb`'s CRS), validating
    /// `id_field` against the schema and enforcing `max_features` on the **post-R-tree** matches.
    pub async fn prepare_query(
        self,
        spatial_filter: impl Into<SpatialFilter>,
        id_field: Option<&str>,
        max_features: usize,
    ) -> Result<FgbFeatureStream<S>, IoError> {
        self.prepare_query_with_columns(spatial_filter.into(), id_field, None, max_features)
            .await
    }

    pub(crate) async fn prepare_query_with_columns(
        mut self,
        spatial_filter: impl Into<SpatialFilter>,
        id_field: Option<&str>,
        columns: Option<&[String]>,
        max_features: usize,
    ) -> Result<FgbFeatureStream<S>, IoError> {
        let spatial_filter = spatial_filter.into();
        if let Some(field) = id_field
            && !self.header.columns.iter().any(|c| c.name == field)
        {
            let avail: Vec<&str> = self
                .header
                .columns
                .iter()
                .map(|c| c.name.as_str())
                .collect();
            return Err(IoError::InvalidZone(format!(
                "id_field '{field}' does not exist in FlatGeobuf columns {avail:?}"
            )));
        }
        let col_filter = if let Some(wanted) = columns {
            let avail: Vec<&str> = self
                .header
                .columns
                .iter()
                .map(|c| c.name.as_str())
                .collect();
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

        let query_bbox = match spatial_filter {
            SpatialFilter::Empty => {
                return Ok(FgbFeatureStream::empty(
                    self,
                    id_field.map(str::to_string),
                    col_filter,
                ));
            }
            SpatialFilter::Unrestricted => None,
            SpatialFilter::Bounds(qb) => Some(qb),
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
            let levels = packed_rtree_level_bounds(n_feats, self.header.index_node_size)?;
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
                    let (node_start_byte, node_bytes) =
                        rtree_node_request(self.header.index_offset, s, fetch_e - s + extra_one)?;
                    reqs.push(TileByteReq {
                        slot: id,
                        offset: node_start_byte,
                        len: node_bytes,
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
                        let first_node =
                            (item.offset - self.header.index_offset) / (NODE_BYTES as u64);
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
                            let abs_start =
                                feature_abs_offset(self.header.features_offset, rel_off)?;
                            let abs_end = if leaf_idx + 1 < leaves_end {
                                loaded_nodes
                                    .get(&(leaf_idx + 1))
                                    .map(|&(_, next_rel)| {
                                        feature_abs_offset(self.header.features_offset, next_rel)
                                    })
                                    .transpose()?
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
                        Some(tot) => tot.min(s.saturating_add(probe_len)),
                        None => s.saturating_add(probe_len),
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
                        let end = s.checked_add(need).ok_or_else(|| {
                            IoError::InvalidZone("FlatGeobuf feature end overflows".into())
                        })?;
                        let rest = self.reader.read_range(s + head.len() as u64, end).await?;
                        raw_feats[i] = Some(assemble_tail_feature(&head, &rest, need)?);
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
                *cursor = batch_end;
                Ok(Some(out))
            }
            StreamPlan::Sequential {
                offset,
                query_bbox,
                max_features,
                yielded,
            } => {
                let mut next_offset = *offset;
                let mut next_yielded = *yielded;
                let mut batch = Vec::new();
                while batch.len() < LEAF_BATCH_TARGET_FEATURES {
                    let window_start = next_offset;
                    let end = window_start
                        .saturating_add(1024 * 1024)
                        .min(self.reader.header.total_size.unwrap_or(u64::MAX));
                    let buf = self.reader.read_range(window_start, end).await?;
                    if buf.is_empty() {
                        break;
                    }
                    let short_read = (buf.len() as u64) < end - window_start;
                    let mut remaining = &buf[..];
                    while !remaining.is_empty() && batch.len() < LEAF_BATCH_TARGET_FEATURES {
                        // Retry a split prefix from the record boundary in the next window.
                        if !short_read && remaining.len() < 4 && next_offset != window_start {
                            break;
                        }
                        let flen = u32::from_le_bytes(read_array_at::<4>(
                            remaining,
                            0,
                            "truncated FlatGeobuf sequential feature length",
                        )?) as usize;
                        if flen < 4 {
                            return Err(IoError::InvalidZone(
                                "invalid FlatGeobuf sequential feature length".into(),
                            ));
                        }
                        let record_end = next_offset + 4 + flen as u64;
                        let full;
                        let payload =
                            if let Some((payload, tail)) = remaining[4..].split_at_checked(flen) {
                                remaining = tail;
                                payload
                            } else {
                                full = self.reader.read_range(next_offset, record_end).await?;
                                remaining = &[];
                                full.get(4..)
                                    .and_then(|bytes| bytes.get(..flen))
                                    .ok_or_else(|| {
                                        IoError::InvalidZone(
                                            "truncated FlatGeobuf sequential feature".into(),
                                        )
                                    })?
                            };
                        let feat = parse_feature_bytes(
                            payload,
                            &self.reader.header,
                            self.id_field.as_deref(),
                        )?;
                        next_offset = record_end;
                        if let Some(qb) = *query_bbox
                            && !feat
                                .geometry
                                .bbox()
                                .is_some_and(|fb| bboxes_intersect(qb, fb))
                        {
                            continue;
                        }
                        next_yielded += 1;
                        if *max_features > 0 && next_yielded > *max_features {
                            return Err(IoError::InvalidZone(format!(
                                "matching zones exceed max_features limit ({max_features})"
                            )));
                        }
                        batch.push(feat);
                    }
                    if short_read {
                        break;
                    }
                }
                *offset = next_offset;
                *yielded = next_yielded;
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

/// Convert a GeoJSON geometry object (all 7 RFC 7946 geometry types) into a [`ZoneGeometry`].
pub fn json_to_zone_geometry(geom: &serde_json::Value) -> ZoneGeometry {
    use cogzilla_raster::geojson::{
        GeoJsonError, GeoJsonKind, GeoJsonLimits, GeoJsonMode, GeoJsonVisitor,
        walk_geojson_geometry,
    };

    enum Frame {
        Point(Option<[f64; 2]>),
        MultiPoint(Vec<[f64; 2]>),
        LineString(Vec<[f64; 2]>),
        MultiLineString(Vec<Vec<[f64; 2]>>),
        Polygon(Vec<Vec<[f64; 2]>>),
        MultiPolygon(Vec<Vec<Vec<[f64; 2]>>>),
        GeometryCollection(Vec<ZoneGeometry>),
    }

    #[derive(Default)]
    struct Builder {
        stack: Vec<Frame>,
        root: Option<ZoneGeometry>,
    }

    impl Builder {
        fn finish_node(&mut self, geom: ZoneGeometry) {
            if let Some(Frame::GeometryCollection(children)) = self.stack.last_mut() {
                children.push(geom);
            } else {
                self.root = Some(geom);
            }
        }
    }

    impl GeoJsonVisitor for Builder {
        type Error = GeoJsonError;

        fn on_null(&mut self) -> Result<(), GeoJsonError> {
            self.finish_node(ZoneGeometry::Null);
            Ok(())
        }

        fn begin_geometry(&mut self, kind: GeoJsonKind, count: usize) -> Result<(), GeoJsonError> {
            let frame = match kind {
                GeoJsonKind::Point => Frame::Point(None),
                GeoJsonKind::MultiPoint => Frame::MultiPoint(Vec::new()),
                GeoJsonKind::LineString => Frame::LineString(Vec::new()),
                GeoJsonKind::MultiLineString => Frame::MultiLineString(Vec::with_capacity(count)),
                GeoJsonKind::Polygon => Frame::Polygon(Vec::with_capacity(count)),
                GeoJsonKind::MultiPolygon => Frame::MultiPolygon(Vec::with_capacity(count)),
                GeoJsonKind::GeometryCollection => {
                    Frame::GeometryCollection(Vec::with_capacity(count))
                }
            };
            self.stack.push(frame);
            Ok(())
        }

        fn begin_ring(&mut self, _len: usize) -> Result<(), GeoJsonError> {
            if let Some(Frame::Polygon(rings)) = self.stack.last_mut() {
                rings.push(Vec::new());
            }
            Ok(())
        }

        fn on_xy(&mut self, xy: [f64; 2]) -> Result<(), GeoJsonError> {
            match self.stack.last_mut() {
                Some(Frame::Point(slot)) => *slot = Some(xy),
                Some(Frame::MultiPoint(pts) | Frame::LineString(pts)) => pts.push(xy),
                Some(Frame::Polygon(rings)) => {
                    if let Some(ring) = rings.last_mut() {
                        ring.push(xy);
                    }
                }
                _ => {}
            }
            Ok(())
        }

        fn end_geometry(&mut self, _kind: GeoJsonKind) -> Result<(), GeoJsonError> {
            let Some(frame) = self.stack.pop() else {
                return Ok(());
            };
            match frame {
                Frame::LineString(pts) => {
                    if let Some(Frame::MultiLineString(lines)) = self.stack.last_mut() {
                        lines.push(pts);
                    } else {
                        self.finish_node(ZoneGeometry::LineString(pts));
                    }
                }
                Frame::Polygon(rings) => {
                    if let Some(Frame::MultiPolygon(polys)) = self.stack.last_mut() {
                        polys.push(rings);
                    } else {
                        self.finish_node(ZoneGeometry::Polygon(rings));
                    }
                }
                Frame::Point(slot) => {
                    self.finish_node(slot.map_or(ZoneGeometry::Null, ZoneGeometry::Point));
                }
                Frame::MultiPoint(pts) => self.finish_node(ZoneGeometry::MultiPoint(pts)),
                Frame::MultiLineString(ls) => self.finish_node(ZoneGeometry::MultiLineString(ls)),
                Frame::MultiPolygon(ps) => self.finish_node(ZoneGeometry::MultiPolygon(ps)),
                Frame::GeometryCollection(gs) => {
                    self.finish_node(ZoneGeometry::GeometryCollection(gs));
                }
            }
            Ok(())
        }
    }

    let mut builder = Builder::default();
    let limits = GeoJsonLimits {
        max_node_depth: MAX_GEOJSON_GEOM_DEPTH,
        max_collection_levels: None,
        max_leaves: None,
    };
    let _ = walk_geojson_geometry(geom, GeoJsonMode::Lenient, limits, &mut builder);
    builder.root.unwrap_or(ZoneGeometry::Null)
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
    } else if trimmed.contains('\u{001e}') {
        // RFC 8142 GeoJSON text sequences frame each record with ASCII RS (0x1E),
        // allowing multiline pretty-printed JSON records.
        let mut seq = Vec::new();
        for record in trimmed.split('\u{001e}') {
            let rec = record.trim();
            if rec.is_empty() {
                continue;
            }
            let val: serde_json::Value = serde_json::from_str(rec)
                .map_err(|e| IoError::InvalidZone(format!("invalid GeoJSONSeq record: {e}")))?;
            seq.extend(geojson_value_to_zone_features(&val)?);
        }
        seq
    } else {
        let mut seq = Vec::new();
        for line in trimmed.lines() {
            let l = line.trim();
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
/// downstream integration tests via `cogzilla_catalog::zones::test_fgb_builder` when the `test-util`
/// feature is enabled).
#[cfg(any(test, feature = "test-util"))]
pub mod test_fgb_builder;

#[cfg(all(test, feature = "native-io", not(target_arch = "wasm32")))]
mod tests;

#[cfg(test)]
mod overflow_regression_tests {
    //! Regression tests for #2830: unchecked arithmetic on untrusted FlatGeobuf fields.
    use super::*;
    use cogzilla_raster::flatbuffers::{FbBuilder, FbField};

    #[test]
    fn aliased_geometry_collection_parts_hit_node_budget() {
        let mut b = FbBuilder::new();
        let ty = FbField::U8(GeometryType::GeometryCollection as u8);
        let mut cur = b.push_table(8, &[(6, ty)]);
        // 8 nested levels, each aliasing the previous table 16 times: 16^8 parses unbounded.
        for _ in 0..8 {
            let vec = b.push_offset_vec(&[cur; 16]);
            cur = b.push_table(8, &[(6, ty), (7, FbField::Offset(vec))]);
        }
        let buf = b.finish(cur);
        let tbl = FbTable::root(&buf).unwrap();
        let mut budget = MAX_GEOMETRY_NODES;
        let err = parse_geometry(tbl, GeometryType::Unknown, 0, &mut budget).unwrap_err();
        assert!(err.to_string().contains("node limit"), "{err}");
    }

    #[test]
    fn checked_slice_rejects_overflowing_and_huge_lengths() {
        let raw = [0u8; 16];
        assert!(checked_slice(&raw, 8, usize::MAX, "String value").is_err());
        assert!(checked_slice(&raw, usize::MAX, 1, "Json value").is_err());
        assert!(checked_slice(&raw, 4, u32::MAX as usize, "String value").is_err());
        assert_eq!(checked_slice(&raw, 4, 8, "x").unwrap().len(), 8);
    }

    #[test]
    fn rtree_node_request_rejects_overflow() {
        assert!(rtree_node_request(u64::MAX - 10, 1, 1).is_err());
        assert!(rtree_node_request(0, u64::MAX / 2, 1).is_err());
        // Length that does not fit in u32 must be rejected, not truncated.
        let too_many = (u64::from(u32::MAX) / NODE_BYTES as u64) + 1;
        assert!(rtree_node_request(0, 0, too_many).is_err());
        assert!(rtree_node_request(0, 0, u64::MAX).is_err());
        assert_eq!(
            rtree_node_request(100, 2, 3).unwrap(),
            (100 + 2 * NODE_BYTES as u64, 3 * NODE_BYTES as u32)
        );
    }

    #[test]
    fn feature_abs_offset_rejects_overflow() {
        assert!(feature_abs_offset(u64::MAX, 1).is_err());
        assert!(feature_abs_offset(1, u64::MAX).is_err());
        assert_eq!(feature_abs_offset(10, 5).unwrap(), 15);
    }

    #[test]
    fn assemble_tail_feature_rejects_short_reads_for_huge_prefix() {
        // Length prefix claims ~4 GiB; source only delivered a handful of bytes.
        let head = [0xFFu8, 0xFF, 0xFF, 0xFF, 1, 2];
        let need = 4 + u64::from(u32::MAX);
        assert!(assemble_tail_feature(&head, &[3, 4], need).is_err());
        assert!(assemble_tail_feature(&head, &[], 7).is_err());
        let ok = assemble_tail_feature(&head, &[3, 4, 5], 8).unwrap();
        assert_eq!(&ok[..], &[0xFF, 0xFF, 0xFF, 0xFF, 1, 2, 3, 4]);
    }

    #[test]
    fn parse_properties_rejects_huge_string_and_json_prefixes() {
        for ty in [ColumnType::String, ColumnType::Json] {
            let cols = vec![ZoneColumn {
                name: "c".into(),
                col_type: ty as u8,
            }];
            let mut raw = 0u16.to_le_bytes().to_vec();
            raw.extend_from_slice(&u32::MAX.to_le_bytes());
            raw.extend_from_slice(b"abc");
            assert!(parse_properties(&raw, &cols).is_err());
        }
    }
}

#[cfg(test)]
mod geojson_tests;

#[cfg(test)]
mod zones_unit_tests;

#[cfg(all(test, not(target_arch = "wasm32")))]
mod fgb_stream_unit_tests;
