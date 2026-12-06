//! Safe, zero-allocation Thrift `TCompactProtocol` decoder for Parquet footers and page headers.

use crate::ParquetError;

/// CompactProtocol wire field types (low 4 bits of field header).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum CompactType {
    Stop = 0,
    BoolTrue = 1,
    BoolFalse = 2,
    Byte = 3,
    I16 = 4,
    I32 = 5,
    I64 = 6,
    Double = 7,
    Binary = 8,
    List = 9,
    Set = 10,
    Map = 11,
    Struct = 12,
}

impl CompactType {
    pub fn from_nibble(n: u8) -> Result<Self, ParquetError> {
        match n & 0x0f {
            0 => Ok(Self::Stop),
            1 => Ok(Self::BoolTrue),
            2 => Ok(Self::BoolFalse),
            3 => Ok(Self::Byte),
            4 => Ok(Self::I16),
            5 => Ok(Self::I32),
            6 => Ok(Self::I64),
            7 => Ok(Self::Double),
            8 => Ok(Self::Binary),
            9 => Ok(Self::List),
            10 => Ok(Self::Set),
            11 => Ok(Self::Map),
            12 => Ok(Self::Struct),
            other => Err(ParquetError::Thrift(format!(
                "invalid CompactProtocol wire type {other}"
            ))),
        }
    }
}

/// Bounds-checked slice cursor for Thrift `TCompactProtocol`.
#[derive(Debug)]
pub struct CompactReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> CompactReader<'a> {
    pub fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    #[inline]
    pub fn pos(&self) -> usize {
        self.pos
    }

    #[inline]
    pub fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    #[inline]
    pub fn read_u8(&mut self) -> Result<u8, ParquetError> {
        let b = *self
            .buf
            .get(self.pos)
            .ok_or_else(|| ParquetError::Thrift("unexpected EOF reading byte".into()))?;
        self.pos += 1;
        Ok(b)
    }

    #[inline]
    pub fn read_bytes(&mut self, len: usize) -> Result<&'a [u8], ParquetError> {
        let end = self
            .pos
            .checked_add(len)
            .filter(|&e| e <= self.buf.len())
            .ok_or_else(|| {
                ParquetError::Thrift(format!(
                    "unexpected EOF reading {len} bytes at offset {}",
                    self.pos
                ))
            })?;
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    pub fn read_varint_u64(&mut self) -> Result<u64, ParquetError> {
        cogzilla_codec::decode_varint_u64(self.buf, &mut self.pos).map_err(|e| match e {
            cogzilla_codec::VarintError::UnexpectedEof => {
                ParquetError::Thrift(format!("unexpected EOF reading varint at offset {}", self.pos))
            }
            cogzilla_codec::VarintError::Overflow => {
                ParquetError::Thrift("varint overflows u64".into())
            }
            other => ParquetError::Thrift(format!("invalid varint at offset {}: {other:?}", self.pos)),
        })
    }

    #[inline]
    pub fn read_varint_u32(&mut self) -> Result<u32, ParquetError> {
        let v = self.read_varint_u64()?;
        u32::try_from(v).map_err(|_| ParquetError::Thrift("varint overflows u32".into()))
    }

    #[inline]
    pub fn read_i16(&mut self) -> Result<i16, ParquetError> {
        let v = self.read_i32()?;
        i16::try_from(v).map_err(|_| ParquetError::Thrift("zigzag i16 overflow".into()))
    }

    #[inline]
    pub fn read_i32(&mut self) -> Result<i32, ParquetError> {
        let u = self.read_varint_u32()?;
        Ok(((u >> 1) as i32) ^ (-((u & 1) as i32)))
    }

    #[inline]
    pub fn read_i64(&mut self) -> Result<i64, ParquetError> {
        let u = self.read_varint_u64()?;
        Ok(((u >> 1) as i64) ^ (-((u & 1) as i64)))
    }

    #[inline]
    pub fn read_f64(&mut self) -> Result<f64, ParquetError> {
        let raw = self.read_bytes(8)?;
        let arr: [u8; 8] = raw
            .try_into()
            .map_err(|_| ParquetError::Thrift("unexpected EOF reading f64".into()))?;
        Ok(f64::from_le_bytes(arr))
    }

    pub fn read_binary(&mut self) -> Result<&'a [u8], ParquetError> {
        let len = self.read_varint_u32()? as usize;
        self.read_bytes(len)
    }

    pub fn read_string(&mut self) -> Result<String, ParquetError> {
        let raw = self.read_binary()?;
        std::str::from_utf8(raw)
            .map(|s| s.to_string())
            .map_err(|e| ParquetError::Thrift(format!("invalid UTF-8 string: {e}")))
    }

    /// Read the next struct field header. Returns `Ok(None)` on `Stop` (`0x00`), otherwise
    /// `Ok(Some((field_id, wire_type)))`.
    pub fn read_field_header(
        &mut self,
        last_field_id: &mut i16,
    ) -> Result<Option<(i16, CompactType)>, ParquetError> {
        let hdr = self.read_u8()?;
        if hdr == 0 {
            return Ok(None);
        }
        let wire = CompactType::from_nibble(hdr)?;
        if wire == CompactType::Stop {
            return Err(ParquetError::Thrift(format!(
                "invalid CompactProtocol field header 0x{hdr:02x} with Stop wire type"
            )));
        }
        let delta = (hdr >> 4) as i16;
        let field_id = if delta == 0 {
            self.read_i16()?
        } else {
            last_field_id
                .checked_add(delta)
                .ok_or_else(|| ParquetError::Thrift("field id overflow".into()))?
        };
        *last_field_id = field_id;
        Ok(Some((field_id, wire)))
    }

    /// Read a `LIST` or `SET` header, returning `(elem_wire_type, count)`.
    pub fn read_list_header(&mut self) -> Result<(CompactType, usize), ParquetError> {
        let b = self.read_u8()?;
        let elem = CompactType::from_nibble(b)?;
        if elem == CompactType::Stop {
            return Err(ParquetError::Thrift(
                "invalid CompactProtocol list/set element type Stop (0)".into(),
            ));
        }
        let n = (b >> 4) as usize;
        let count = if n == 15 {
            self.read_varint_u32()? as usize
        } else {
            n
        };
        if count > self.remaining() {
            return Err(ParquetError::Thrift(format!(
                "list/set element count {count} exceeds remaining {} bytes",
                self.remaining()
            )));
        }
        Ok((elem, count))
    }

    /// Read a `MAP` header, returning `(key_type, val_type, count)`.
    pub fn read_map_header(&mut self) -> Result<(CompactType, CompactType, usize), ParquetError> {
        let count = self.read_varint_u32()? as usize;
        if count == 0 {
            return Ok((CompactType::Stop, CompactType::Stop, 0));
        }
        let kv = self.read_u8()?;
        let k = CompactType::from_nibble(kv >> 4)?;
        let v = CompactType::from_nibble(kv & 0x0f)?;
        if k == CompactType::Stop || v == CompactType::Stop {
            return Err(ParquetError::Thrift(
                "invalid CompactProtocol map key/value type Stop (0)".into(),
            ));
        }
        if count > self.remaining() / 2 {
            return Err(ParquetError::Thrift(format!(
                "map entry count {count} exceeds remaining {} bytes",
                self.remaining()
            )));
        }
        Ok((k, v, count))
    }

    /// Skip a value of `wire_type` (with bounded recursion depth).
    pub fn skip_value(&mut self, wire_type: CompactType) -> Result<(), ParquetError> {
        self.skip_value_depth(wire_type, 0)
    }

    fn skip_container_elem(
        &mut self,
        elem_type: CompactType,
        depth: u8,
    ) -> Result<(), ParquetError> {
        match elem_type {
            CompactType::BoolTrue | CompactType::BoolFalse => {
                let _ = self.read_u8()?;
                Ok(())
            }
            other => self.skip_value_depth(other, depth),
        }
    }

    fn skip_value_depth(&mut self, wire_type: CompactType, depth: u8) -> Result<(), ParquetError> {
        if depth > 32 {
            return Err(ParquetError::Thrift("Thrift nesting depth limit exceeded".into()));
        }
        match wire_type {
            CompactType::Stop => {
                return Err(ParquetError::Thrift(
                    "cannot skip CompactProtocol Stop type".into(),
                ));
            }
            CompactType::BoolTrue | CompactType::BoolFalse => {}
            CompactType::Byte => {
                let _ = self.read_u8()?;
            }
            CompactType::I16 => {
                let _ = self.read_i16()?;
            }
            CompactType::I32 => {
                let _ = self.read_i32()?;
            }
            CompactType::I64 => {
                let _ = self.read_i64()?;
            }
            CompactType::Double => {
                let _ = self.read_bytes(8)?;
            }
            CompactType::Binary => {
                let _ = self.read_binary()?;
            }
            CompactType::List | CompactType::Set => {
                let (elem, count) = self.read_list_header()?;
                for _ in 0..count {
                    self.skip_container_elem(elem, depth + 1)?;
                }
            }
            CompactType::Map => {
                let (k, v, count) = self.read_map_header()?;
                for _ in 0..count {
                    self.skip_container_elem(k, depth + 1)?;
                    self.skip_container_elem(v, depth + 1)?;
                }
            }
            CompactType::Struct => {
                let mut last = 0i16;
                while let Some((_, w)) = self.read_field_header(&mut last)? {
                    self.skip_value_depth(w, depth + 1)?;
                }
            }
        }
        Ok(())
    }
}

/// Minimal `TCompactProtocol` writer used across workspace unit tests for building spec-compliant
/// Parquet test fixtures without external `arrow`/`parquet` dependencies.
#[doc(hidden)]
#[derive(Debug)]
pub struct CompactWriter {
    pub buf: Vec<u8>,
}

impl Default for CompactWriter {
    fn default() -> Self {
        Self::new()
    }
}

impl CompactWriter {
    pub fn new() -> Self {
        Self { buf: Vec::new() }
    }

    pub fn write_varint_u64(&mut self, v: u64) {
        cogzilla_codec::encode_varint_u64(v, &mut self.buf);
    }

    pub fn write_field_hdr(&mut self, last_id: &mut i16, id: i16, wire: CompactType) {
        let delta = i32::from(id) - i32::from(*last_id);
        if (1..=15).contains(&delta) {
            self.buf.push(((delta as u8) << 4) | (wire as u8));
        } else {
            self.buf.push(wire as u8);
            self.write_i16(id);
        }
        *last_id = id;
    }

    pub fn write_stop(&mut self) {
        self.buf.push(0);
    }

    pub fn write_bool_field(&mut self, last_id: &mut i16, id: i16, v: bool) {
        self.write_field_hdr(
            last_id,
            id,
            if v {
                CompactType::BoolTrue
            } else {
                CompactType::BoolFalse
            },
        );
    }

    pub fn write_i16(&mut self, v: i16) {
        self.write_i32(v as i32);
    }

    pub fn write_i32(&mut self, v: i32) {
        let zz = ((v << 1) ^ (v >> 31)) as u32;
        self.write_varint_u64(zz as u64);
    }

    pub fn write_i64(&mut self, v: i64) {
        let zz = ((v << 1) ^ (v >> 63)) as u64;
        self.write_varint_u64(zz);
    }

    pub fn write_i32_field(&mut self, last_id: &mut i16, id: i16, v: i32) {
        self.write_field_hdr(last_id, id, CompactType::I32);
        self.write_i32(v);
    }

    pub fn write_i64_field(&mut self, last_id: &mut i16, id: i16, v: i64) {
        self.write_field_hdr(last_id, id, CompactType::I64);
        self.write_i64(v);
    }

    pub fn write_binary(&mut self, b: &[u8]) {
        self.write_varint_u64(b.len() as u64);
        self.buf.extend_from_slice(b);
    }

    pub fn write_binary_field(&mut self, last_id: &mut i16, id: i16, b: &[u8]) {
        self.write_field_hdr(last_id, id, CompactType::Binary);
        self.write_binary(b);
    }

    pub fn write_str_field(&mut self, last_id: &mut i16, id: i16, s: &str) {
        self.write_binary_field(last_id, id, s.as_bytes());
    }

    pub fn write_list_header(&mut self, elem: CompactType, len: usize) {
        if len < 15 {
            self.buf.push(((len as u8) << 4) | (elem as u8));
        } else {
            self.buf.push(0xf0 | (elem as u8));
            self.write_varint_u64(len as u64);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::*;
    use crate::metadata::{PARQUET_MAGIC, parse_footer_from_tail};

    #[test]
    fn full_field_id_delta_spans_i16_range() {
        let mut writer = CompactWriter::new();
        let mut last = i16::MAX;
        writer.write_field_hdr(&mut last, i16::MIN, CompactType::I32);
        assert_eq!(writer.buf, [0x05, 0xff, 0xff, 0x03]);
    }

    /// Build a minimal Parquet file wrapping `meta_bytes` as the Thrift footer.
    fn wrap_parquet_footer(meta_bytes: &[u8]) -> Vec<u8> {
        let mut file = Vec::with_capacity(12 + meta_bytes.len());
        file.extend_from_slice(PARQUET_MAGIC);
        file.extend_from_slice(meta_bytes);
        file.extend_from_slice(&(meta_bytes.len() as u32).to_le_bytes());
        file.extend_from_slice(PARQUET_MAGIC);
        file
    }

    #[test]
    fn rejects_list_and_set_with_stop_or_invalid_elem_type() {
        // Empty list with Stop element type (0x00)
        let mut r = CompactReader::new(&[0x00]);
        assert!(matches!(r.read_list_header(), Err(ParquetError::Thrift(_))));

        // 4_294_967_295-element list with Stop element type
        let huge_stop_list = [0xf0, 0xff, 0xff, 0xff, 0xff, 0x0f];
        let mut r = CompactReader::new(&huge_stop_list);
        assert!(matches!(r.read_list_header(), Err(ParquetError::Thrift(_))));

        // Invalid element wire types 13, 14, 15
        for nibble in 13u8..=15 {
            let buf = [nibble];
            let mut r = CompactReader::new(&buf);
            assert!(matches!(r.read_list_header(), Err(ParquetError::Thrift(_))));
        }

        // Skipping LIST and SET with Stop element type and u32::MAX count fails immediately
        for container in [CompactType::List, CompactType::Set] {
            let start = Instant::now();
            let mut r = CompactReader::new(&huge_stop_list);
            let res = r.skip_value(container);
            assert!(matches!(res, Err(ParquetError::Thrift(_))));
            assert!(start.elapsed() < Duration::from_millis(50));
        }
    }

    #[test]
    fn rejects_list_and_set_count_exceeding_remaining() {
        // Valid element types (Byte, I32, Struct, BoolFalse) with u32::MAX count
        for elem in [
            CompactType::Byte,
            CompactType::I32,
            CompactType::Struct,
            CompactType::BoolFalse,
        ] {
            let buf = [0xf0 | (elem as u8), 0xff, 0xff, 0xff, 0xff, 0x0f];
            let mut r = CompactReader::new(&buf);
            assert!(matches!(r.read_list_header(), Err(ParquetError::Thrift(_))));

            for container in [CompactType::List, CompactType::Set] {
                let start = Instant::now();
                let mut r = CompactReader::new(&buf);
                let res = r.skip_value(container);
                assert!(matches!(res, Err(ParquetError::Thrift(_))));
                assert!(start.elapsed() < Duration::from_millis(50));
            }
        }

        // Inline count 3 with only 2 remaining bytes fails
        let mut r = CompactReader::new(&[0x33, 0x01, 0x02]);
        assert!(matches!(r.read_list_header(), Err(ParquetError::Thrift(_))));

        // Inline count 3 with 3 remaining bytes succeeds
        let mut r = CompactReader::new(&[0x33, 0x01, 0x02, 0x03]);
        assert_eq!(r.read_list_header().unwrap(), (CompactType::Byte, 3));
    }

    #[test]
    fn empty_map_succeeds_and_invalid_or_oversized_maps_fail() {
        // Empty map (count == 0, no key/val type byte) succeeds per Thrift Compact Protocol spec
        let mut r = CompactReader::new(&[0x00]);
        assert_eq!(
            r.read_map_header().unwrap(),
            (CompactType::Stop, CompactType::Stop, 0)
        );
        let mut r = CompactReader::new(&[0x00]);
        r.skip_value(CompactType::Map).unwrap();
        assert_eq!(r.remaining(), 0);

        // Non-empty map with Stop key or Stop value fails
        for kv_byte in [0x00u8, 0x03, 0x30] {
            let buf = [0x01, kv_byte, 0x00, 0x00];
            let mut r = CompactReader::new(&buf);
            assert!(matches!(r.read_map_header(), Err(ParquetError::Thrift(_))));
        }

        // u32::MAX map with Stop key/val types fails immediately
        let huge_stop_map = [0xff, 0xff, 0xff, 0xff, 0x0f, 0x00];
        let start = Instant::now();
        let mut r = CompactReader::new(&huge_stop_map);
        assert!(matches!(
            r.skip_value(CompactType::Map),
            Err(ParquetError::Thrift(_))
        ));
        assert!(start.elapsed() < Duration::from_millis(50));

        // Non-empty map with invalid key/val wire type nibbles (13..=15) fails
        for nibble in 13u8..=15 {
            let bad_key = [0x01, (nibble << 4) | 3, 0x00, 0x00];
            let mut r = CompactReader::new(&bad_key);
            assert!(matches!(r.read_map_header(), Err(ParquetError::Thrift(_))));
            let bad_val = [0x01, (3 << 4) | nibble, 0x00, 0x00];
            let mut r = CompactReader::new(&bad_val);
            assert!(matches!(r.read_map_header(), Err(ParquetError::Thrift(_))));
        }

        // Valid key/val types with u32::MAX count fails immediately
        for kv_byte in [
            ((CompactType::Byte as u8) << 4) | (CompactType::Byte as u8),
            ((CompactType::I32 as u8) << 4) | (CompactType::Struct as u8),
            ((CompactType::BoolFalse as u8) << 4) | (CompactType::BoolTrue as u8),
        ] {
            let buf = [0xff, 0xff, 0xff, 0xff, 0x0f, kv_byte];
            let start = Instant::now();
            let mut r = CompactReader::new(&buf);
            assert!(matches!(
                r.skip_value(CompactType::Map),
                Err(ParquetError::Thrift(_))
            ));
            assert!(start.elapsed() < Duration::from_millis(50));
        }

        // 1-entry map requires at least 2 remaining bytes (1 key + 1 value)
        let mut r = CompactReader::new(&[0x01, 0x33, 0xaa]);
        assert!(matches!(r.read_map_header(), Err(ParquetError::Thrift(_))));

        // Valid 1-entry map with Bool key and Byte value skips cleanly and consumes both bytes
        let mut r = CompactReader::new(&[0x01, 0x23, 0x01, 0x42]);
        r.skip_value(CompactType::Map).unwrap();
        assert_eq!(r.remaining(), 0);
    }

    #[test]
    fn rejects_field_header_with_stop_wire_type() {
        let mut r = CompactReader::new(&[0x10]);
        let mut last = 0i16;
        assert!(matches!(
            r.read_field_header(&mut last),
            Err(ParquetError::Thrift(_))
        ));
    }

    #[test]
    fn end_to_end_20_byte_parquet_footer_dos_fails_immediately() {
        // Exact 20-byte Parquet file from issue #1182:
        // 4B "PAR1" + 8B Thrift footer (unknown field 9 LIST of Stop, count = u32::MAX, Stop)
        // + 4B footer_len (8) + 4B "PAR1".
        let meta = [0x99, 0xf0, 0xff, 0xff, 0xff, 0xff, 0x0f, 0x00];
        let file = wrap_parquet_footer(&meta);
        assert_eq!(file.len(), 20);

        let start = Instant::now();
        let err = parse_footer_from_tail(&file, file.len() as u64).unwrap_err();
        assert!(matches!(err, ParquetError::Thrift(_)));
        assert!(start.elapsed() < Duration::from_millis(50));

        // Same for unknown SET field (wire type 10 = 0x0a) and valid elem type (Byte = 3)
        for meta in [
            [0x9a, 0xf0, 0xff, 0xff, 0xff, 0xff, 0x0f, 0x00], // SET of Stop, u32::MAX
            [0x9a, 0xf3, 0xff, 0xff, 0xff, 0xff, 0x0f, 0x00], // SET of Byte, u32::MAX
            [0x99, 0xfc, 0xff, 0xff, 0xff, 0xff, 0x0f, 0x00], // LIST of Struct, u32::MAX
            [0x29, 0xfc, 0xff, 0xff, 0xff, 0xff, 0x0f, 0x00], // field 2 (schema) LIST of Struct, u32::MAX
            [0x9b, 0xff, 0xff, 0xff, 0xff, 0x0f, 0x00, 0x00], // MAP of Stop/Stop, u32::MAX
            [0x9b, 0xff, 0xff, 0xff, 0xff, 0x0f, 0x33, 0x00], // MAP of Byte/Byte, u32::MAX
        ] {
            let file = wrap_parquet_footer(&meta);
            let start = Instant::now();
            let err = parse_footer_from_tail(&file, file.len() as u64).unwrap_err();
            assert!(matches!(err, ParquetError::Thrift(_)));
            assert!(start.elapsed() < Duration::from_millis(50));
        }
    }
}
