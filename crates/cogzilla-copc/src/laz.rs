//! Safe wrapper over `laz = "0.14"` for decoding COPC LAS 1.4 PDRF 6/7/8 layered chunks
//! directly from `(offset, byte_size)` byte slices without reading a file-level chunk table.

use std::io::Cursor;

use laz::record::{LayeredPointRecordDecompressor, RecordDecompressor};
use laz::LazVlr;

use crate::CopcError;
use crate::header::LasHeader;

const MAX_POINTS_PER_CHUNK: usize = 5_000_000;

/// Decoded COPC point with CRS `(x, y)` and elevation `z_m` normalized to metres.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CopcPoint {
    pub x: f64,
    pub y: f64,
    /// Elevation in **metres** (`(Z_int * z_scale + z_offset) * z_unit_metres`).
    pub z_m: f64,
    pub intensity: u16,
    pub return_number: u8,
    pub number_of_returns: u8,
    pub classification: u8,
}

/// Parse and validate the LAZ `22204` VLR payload for COPC layered chunk decoding.
pub fn parse_laz_vlr(vlr_bytes: &[u8]) -> Result<LazVlr, CopcError> {
    if vlr_bytes.len() < 2 {
        return Err(CopcError::LazDecode("LAZ 22204 VLR truncated".into()));
    }
    let compressor_raw = u16::from_le_bytes([vlr_bytes[0], vlr_bytes[1]]);
    if compressor_raw != 3 {
        return Err(CopcError::UnsupportedFormat(format!(
            "COPC requires LayeredChunked LAZ compressor (3), got {compressor_raw}"
        )));
    }
    let mut cur = Cursor::new(vlr_bytes);
    let vlr = LazVlr::read_from(&mut cur)
        .map_err(|e| CopcError::LazDecode(format!("invalid LAZ 22204 VLR: {e}")))?;
    Ok(vlr)
}

/// Decode a single COPC LAZ 1.4 layered chunk (`PDRF 6, 7, or 8` + optional extra bytes)
/// into [`CopcPoint`]s with double-precision CRS coordinates and Z normalized to metres.
pub fn decode_copc_chunk(
    chunk_bytes: &[u8],
    point_count: usize,
    header: &LasHeader,
    laz_vlr: &LazVlr,
    z_unit_metres: f64,
) -> Result<Vec<CopcPoint>, CopcError> {
    if point_count == 0 {
        return Ok(Vec::new());
    }
    if point_count > MAX_POINTS_PER_CHUNK {
        return Err(CopcError::SizeCapExceeded {
            kind: "chunk_points",
            limit: MAX_POINTS_PER_CHUNK as u64,
            actual: point_count as u64,
        });
    }
    if !z_unit_metres.is_finite() || z_unit_metres <= 0.0 {
        return Err(CopcError::UnsupportedCrs(format!(
            "invalid z_unit_metres: {z_unit_metres}"
        )));
    }

    let mut decomp = LayeredPointRecordDecompressor::new(Cursor::new(chunk_bytes));
    decomp
        .set_fields_from(laz_vlr.items())
        .map_err(|e| CopcError::LazDecode(format!("LAZ field setup failed: {e}")))?;

    let rec_size = decomp.record_size();
    if rec_size < 30 {
        return Err(CopcError::LazDecode(format!(
            "LAZ record_size {rec_size} < 30 bytes for PDRF {}",
            header.point_data_format
        )));
    }

    let mut buf = vec![0u8; rec_size];
    let mut out = Vec::with_capacity(point_count);
    for idx in 0..point_count {
        decomp.decompress_next(&mut buf).map_err(|e| {
            CopcError::LazDecode(format!(
                "LAZ chunk decode failed at point {idx}/{point_count}: {e}"
            ))
        })?;
        let x_int = i32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
        let y_int = i32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]);
        let z_int = i32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]);
        let intensity = u16::from_le_bytes([buf[12], buf[13]]);
        let bit_fields = buf[14];
        let return_number = bit_fields & 0x0F;
        let number_of_returns = (bit_fields >> 4) & 0x0F;
        let classification = buf[16];

        let x = f64::from(x_int) * header.x_scale + header.x_offset;
        let y = f64::from(y_int) * header.y_scale + header.y_offset;
        let z_m = (f64::from(z_int) * header.z_scale + header.z_offset) * z_unit_metres;

        out.push(CopcPoint {
            x,
            y,
            z_m,
            intensity,
            return_number,
            number_of_returns,
            classification,
        });
    }
    Ok(out)
}
