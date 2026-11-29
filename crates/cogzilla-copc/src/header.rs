//! LAS 1.4 header, VLR/EVLR table, LAZ `22204`, OGC WKT `2112`, and COPC v1.0 `info` VLR parser.

use cogzilla_proj::{ParsedWktCrs, parse_wkt_crs};
use serde::Serialize;

use crate::CopcError;

pub const LAS_HEADER_SIZE: usize = 375;
pub const VLR_HEADER_SIZE: usize = 54;
pub const EVLR_HEADER_SIZE: usize = 60;
pub const COPC_INFO_VLR_SIZE: usize = 160;
pub const SPECULATIVE_OPEN_BYTES: u64 = 128 * 1024;

pub const COPC_USER_ID: &str = "copc";
pub const COPC_INFO_RECORD_ID: u16 = 1;
pub const COPC_HIERARCHY_RECORD_ID: u16 = 1000;
pub const LASZIP_USER_ID: &str = "laszip encoded";
pub const LASZIP_RECORD_ID: u16 = 22204;
pub const OGC_WKT_USER_ID: &str = "LASF_Projection";
pub const OGC_WKT_RECORD_ID: u16 = 2112;

const MAX_VLRS_SANITY: u32 = 16_384;
const MAX_WKT_BYTES: usize = 1024 * 1024;
const MAX_LAZ_VLR_BYTES: usize = 64 * 1024;

#[inline]
fn read_u16_le(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

#[inline]
fn read_u32_le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline]
fn read_u64_le(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}

#[inline]
fn read_f64_le(b: &[u8], off: usize) -> f64 {
    f64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}

fn trim_las_str(raw: &[u8]) -> String {
    let end = raw.iter().position(|&c| c == 0).unwrap_or(raw.len());
    String::from_utf8_lossy(&raw[..end]).trim().to_string()
}

/// Parsed LAS 1.4 public header block (375 bytes).
#[derive(Debug, Clone, Serialize)]
pub struct LasHeader {
    pub version_major: u8,
    pub version_minor: u8,
    pub system_identifier: String,
    pub generating_software: String,
    pub header_size: u16,
    pub offset_to_point_data: u32,
    pub num_vlrs: u32,
    /// Base Point Data Record Format (`6`, `7`, or `8` for COPC v1.0).
    pub point_data_format: u8,
    pub is_compressed: bool,
    pub point_data_record_length: u16,
    pub x_scale: f64,
    pub y_scale: f64,
    pub z_scale: f64,
    pub x_offset: f64,
    pub y_offset: f64,
    pub z_offset: f64,
    pub max_x: f64,
    pub min_x: f64,
    pub max_y: f64,
    pub min_y: f64,
    pub max_z: f64,
    pub min_z: f64,
    pub start_of_first_evlr: u64,
    pub num_evlrs: u32,
    pub point_count: u64,
}

impl LasHeader {
    pub fn parse(buf: &[u8]) -> Result<Self, CopcError> {
        if buf.len() < LAS_HEADER_SIZE {
            return Err(CopcError::InvalidHeader(format!(
                "LAS 1.4 header truncated: expected at least {LAS_HEADER_SIZE} bytes, got {}",
                buf.len()
            )));
        }
        if &buf[0..4] != b"LASF" {
            return Err(CopcError::InvalidHeader(
                "missing 'LASF' signature".into(),
            ));
        }
        let version_major = buf[24];
        let version_minor = buf[25];
        if version_major != 1 || version_minor != 4 {
            return Err(CopcError::UnsupportedFormat(format!(
                "COPC requires LAS 1.4, got {version_major}.{version_minor}"
            )));
        }
        let system_identifier = trim_las_str(&buf[26..58]);
        let generating_software = trim_las_str(&buf[58..90]);
        let header_size = read_u16_le(buf, 94);
        if (header_size as usize) < LAS_HEADER_SIZE {
            return Err(CopcError::InvalidHeader(format!(
                "LAS 1.4 header_size {header_size} < {LAS_HEADER_SIZE}"
            )));
        }
        let offset_to_point_data = read_u32_le(buf, 96);
        if offset_to_point_data < u32::from(header_size) {
            return Err(CopcError::InvalidHeader(format!(
                "offset_to_point_data ({offset_to_point_data}) < header_size ({header_size})"
            )));
        }
        let num_vlrs = read_u32_le(buf, 100);
        if num_vlrs > MAX_VLRS_SANITY {
            return Err(CopcError::InvalidHeader(format!(
                "num_vlrs {num_vlrs} exceeds sanity cap {MAX_VLRS_SANITY}"
            )));
        }
        let raw_pdrf = buf[104];
        let is_compressed = (raw_pdrf & 0x80) != 0;
        let point_data_format = raw_pdrf & 0x3F;
        if !is_compressed {
            return Err(CopcError::UnsupportedFormat(
                "COPC requires LAZ-compressed point format (high bit 0x80 not set)".into(),
            ));
        }
        if !matches!(point_data_format, 6..=8) {
            return Err(CopcError::UnsupportedFormat(format!(
                "COPC v1.0 supports only PDRF 6, 7, or 8 (got {point_data_format})"
            )));
        }
        let point_data_record_length = read_u16_le(buf, 105);
        let min_len = match point_data_format {
            6 => 30,
            7 => 36,
            8 => 38,
            _ => unreachable!(),
        };
        if point_data_record_length < min_len {
            return Err(CopcError::InvalidHeader(format!(
                "point_data_record_length {point_data_record_length} < minimum {min_len} for PDRF {point_data_format}"
            )));
        }
        let legacy_count = u64::from(read_u32_le(buf, 107));
        let x_scale = read_f64_le(buf, 131);
        let y_scale = read_f64_le(buf, 139);
        let z_scale = read_f64_le(buf, 147);
        let x_offset = read_f64_le(buf, 155);
        let y_offset = read_f64_le(buf, 163);
        let z_offset = read_f64_le(buf, 171);
        for (name, val) in [
            ("x_scale", x_scale),
            ("y_scale", y_scale),
            ("z_scale", z_scale),
        ] {
            if !val.is_finite() || val <= 0.0 {
                return Err(CopcError::InvalidHeader(format!(
                    "invalid LAS {name}: {val}"
                )));
            }
        }
        for (name, val) in [
            ("x_offset", x_offset),
            ("y_offset", y_offset),
            ("z_offset", z_offset),
        ] {
            if !val.is_finite() {
                return Err(CopcError::InvalidHeader(format!(
                    "non-finite LAS {name}: {val}"
                )));
            }
        }
        let max_x = read_f64_le(buf, 179);
        let min_x = read_f64_le(buf, 187);
        let max_y = read_f64_le(buf, 195);
        let min_y = read_f64_le(buf, 203);
        let max_z = read_f64_le(buf, 211);
        let min_z = read_f64_le(buf, 219);
        for val in [min_x, max_x, min_y, max_y, min_z, max_z] {
            if !val.is_finite() {
                return Err(CopcError::InvalidHeader(
                    "LAS header contains non-finite coordinate bounds".into(),
                ));
            }
        }
        if min_x > max_x || min_y > max_y || min_z > max_z {
            return Err(CopcError::InvalidHeader(
                "LAS header bounds are inverted (min > max)".into(),
            ));
        }

        let start_of_first_evlr = read_u64_le(buf, 235);
        let num_evlrs = read_u32_le(buf, 243);
        let extended_point_count = read_u64_le(buf, 247);
        let point_count = if extended_point_count > 0 {
            extended_point_count
        } else {
            legacy_count
        };

        Ok(Self {
            version_major,
            version_minor,
            system_identifier,
            generating_software,
            header_size,
            offset_to_point_data,
            num_vlrs,
            point_data_format,
            is_compressed,
            point_data_record_length,
            x_scale,
            y_scale,
            z_scale,
            x_offset,
            y_offset,
            z_offset,
            max_x,
            min_x,
            max_y,
            min_y,
            max_z,
            min_z,
            start_of_first_evlr,
            num_evlrs,
            point_count,
        })
    }

    pub fn extra_bytes_len(&self) -> u16 {
        let base = match self.point_data_format {
            6 => 30,
            7 => 36,
            8 => 38,
            _ => 30,
        };
        self.point_data_record_length.saturating_sub(base)
    }
}

/// Parsed COPC v1.0 `info` VLR (`user_id = "copc"`, `record_id = 1`, 160 bytes).
#[derive(Debug, Clone, Serialize)]
pub struct CopcInfo {
    pub center_x: f64,
    pub center_y: f64,
    pub center_z: f64,
    pub halfsize: f64,
    pub spacing: f64,
    pub root_hier_offset: u64,
    pub root_hier_size: u64,
    pub gpstime_minimum: f64,
    pub gpstime_maximum: f64,
}

impl CopcInfo {
    pub fn parse(buf: &[u8]) -> Result<Self, CopcError> {
        if buf.len() < COPC_INFO_VLR_SIZE {
            return Err(CopcError::InvalidVlr(format!(
                "COPC info VLR truncated: expected {COPC_INFO_VLR_SIZE} bytes, got {}",
                buf.len()
            )));
        }
        let center_x = read_f64_le(buf, 0);
        let center_y = read_f64_le(buf, 8);
        let center_z = read_f64_le(buf, 16);
        let halfsize = read_f64_le(buf, 24);
        let spacing = read_f64_le(buf, 32);
        let root_hier_offset = read_u64_le(buf, 40);
        let root_hier_size = read_u64_le(buf, 48);
        let gpstime_minimum = read_f64_le(buf, 56);
        let gpstime_maximum = read_f64_le(buf, 64);
        if !center_x.is_finite()
            || !center_y.is_finite()
            || !center_z.is_finite()
            || !halfsize.is_finite()
            || halfsize <= 0.0
            || !spacing.is_finite()
            || spacing <= 0.0
        {
            return Err(CopcError::InvalidVlr(
                "COPC info VLR has non-finite or non-positive octree geometry".into(),
            ));
        }
        if root_hier_size == 0 || !root_hier_size.is_multiple_of(32) {
            return Err(CopcError::InvalidVlr(format!(
                "COPC root_hier_size ({root_hier_size}) must be a non-zero multiple of 32"
            )));
        }
        Ok(Self {
            center_x,
            center_y,
            center_z,
            halfsize,
            spacing,
            root_hier_offset,
            root_hier_size,
            gpstime_minimum,
            gpstime_maximum,
        })
    }
}

/// Parsed VLR/EVLR header metadata.
#[derive(Debug, Clone)]
pub struct VlrHeader {
    pub user_id: String,
    pub record_id: u16,
    pub data_offset: u64,
    pub data_len: u64,
    pub description: String,
}

/// Complete COPC file header + VLR metadata parsed from a prefix read.
#[derive(Debug, Clone)]
pub struct CopcHeaderMetadata {
    pub las: LasHeader,
    pub copc_info: CopcInfo,
    pub laz_vlr_bytes: Vec<u8>,
    pub wkt_crs: Option<String>,
    pub parsed_crs: Option<ParsedWktCrs>,
    pub vlrs: Vec<VlrHeader>,
}

/// Outcome of parsing a speculative prefix buffer `[0, N)`.
pub enum PrefixParseResult {
    /// Need at least `required_bytes` bytes from offset `0` to finish reading the VLR block.
    NeedMorePrefix(u64),
    /// Header + VLRs parsed; `root_hier_bytes` is `Some` when the root hierarchy page
    /// was already captured inside the speculative prefix (1-RTT open!).
    Parsed {
        meta: Box<CopcHeaderMetadata>,
        root_hier_bytes: Option<Vec<u8>>,
    },
}

/// Parse LAS 1.4 header, VLRs (`copc` info `1`, `laszip encoded` `22204`, `LASF_Projection` `2112`),
/// and optionally extract the root octree hierarchy page if it lies within `prefix`.
pub fn parse_copc_prefix(prefix: &[u8]) -> Result<PrefixParseResult, CopcError> {
    let las = LasHeader::parse(prefix)?;
    let mut cursor = usize::from(las.header_size);
    let mut vlrs = Vec::with_capacity(las.num_vlrs.min(64) as usize);

    let mut copc_info: Option<CopcInfo> = None;
    let mut laz_vlr_bytes: Option<Vec<u8>> = None;
    let mut wkt_crs: Option<String> = None;

    for idx in 0..las.num_vlrs {
        if cursor.saturating_add(VLR_HEADER_SIZE) > prefix.len() {
            let need = (las.offset_to_point_data as u64).max((cursor + VLR_HEADER_SIZE) as u64);
            return Ok(PrefixParseResult::NeedMorePrefix(need));
        }
        let user_id = trim_las_str(&prefix[cursor + 2..cursor + 18]);
        let record_id = read_u16_le(prefix, cursor + 18);
        let record_len = u64::from(read_u16_le(prefix, cursor + 20));
        let description = trim_las_str(&prefix[cursor + 22..cursor + 54]);
        let data_start = cursor + VLR_HEADER_SIZE;
        let data_end = data_start.saturating_add(record_len as usize);
        if data_end > prefix.len() {
            let need = (las.offset_to_point_data as u64).max(data_end as u64);
            return Ok(PrefixParseResult::NeedMorePrefix(need));
        }
        let payload = &prefix[data_start..data_end];
        if idx == 0 {
            if user_id != COPC_USER_ID || record_id != COPC_INFO_RECORD_ID {
                return Err(CopcError::InvalidVlr(format!(
                    "first VLR must be ('copc', 1), got ('{user_id}', {record_id})"
                )));
            }
            copc_info = Some(CopcInfo::parse(payload)?);
        } else if user_id == LASZIP_USER_ID && record_id == LASZIP_RECORD_ID {
            if payload.len() > MAX_LAZ_VLR_BYTES {
                return Err(CopcError::InvalidVlr(
                    "LAZ 22204 VLR exceeds maximum size".into(),
                ));
            }
            laz_vlr_bytes = Some(payload.to_vec());
        } else if user_id == OGC_WKT_USER_ID && record_id == OGC_WKT_RECORD_ID {
            if payload.len() > MAX_WKT_BYTES {
                return Err(CopcError::InvalidVlr(
                    "OGC WKT 2112 VLR exceeds maximum size".into(),
                ));
            }
            let s = trim_las_str(payload);
            if !s.is_empty() {
                wkt_crs = Some(s);
            }
        }
        vlrs.push(VlrHeader {
            user_id,
            record_id,
            data_offset: data_start as u64,
            data_len: record_len,
            description,
        });
        cursor = data_end;
    }

    let copc_info = copc_info.ok_or_else(|| {
        CopcError::InvalidVlr("missing required COPC info VLR ('copc', 1)".into())
    })?;
    let laz_vlr_bytes = laz_vlr_bytes.ok_or_else(|| {
        CopcError::InvalidVlr("missing required LAZ VLR ('laszip encoded', 22204)".into())
    })?;

    let parsed_crs = match wkt_crs.as_deref() {
        Some(wkt) => Some(
            parse_wkt_crs(wkt)
                .map_err(|e| CopcError::UnsupportedCrs(e.to_string()))?,
        ),
        None => None,
    };

    let root_hier_bytes = copc_info
        .root_hier_offset
        .checked_add(copc_info.root_hier_size)
        .filter(|&end| end <= prefix.len() as u64)
        .map(|end| prefix[copc_info.root_hier_offset as usize..end as usize].to_vec());

    Ok(PrefixParseResult::Parsed {
        meta: Box::new(CopcHeaderMetadata {
            las,
            copc_info,
            laz_vlr_bytes,
            wkt_crs,
            parsed_crs,
            vlrs,
        }),
        root_hier_bytes,
    })
}
