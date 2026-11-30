//! Unsigned LEB128 varint encoding and decoding (Protobuf / Parquet / PMTiles / MVT).

/// Error returned when decoding an unsigned LEB128 varint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum VarintError {
    /// Input ended before the terminating byte (MSB == 0).
    UnexpectedEof,
    /// Value exceeded the target integer bit width (e.g., > 64 bits or > 32 bits).
    Overflow,
}

impl std::fmt::Display for VarintError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnexpectedEof => f.write_str("unexpected EOF while decoding varint"),
            Self::Overflow => f.write_str("varint overflow"),
        }
    }
}

impl std::error::Error for VarintError {}

/// Encode an unsigned `u64` as LEB128 varint bytes, appending to `out`.
#[inline(always)]
pub fn encode_varint_u64(mut v: u64, out: &mut Vec<u8>) {
    while v >= 0x80 {
        out.push(((v as u8) & 0x7F) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

/// Encode an unsigned `u32` as LEB128 varint bytes, appending to `out`.
#[inline(always)]
pub fn encode_varint_u32(v: u32, out: &mut Vec<u8>) {
    encode_varint_u64(u64::from(v), out);
}

/// Decode an unsigned LEB128 `u64` varint from `buf` starting at `*pos`, advancing `*pos`.
/// Rejects truncated streams and 10th-byte overflow (`b > 1`).
#[inline]
pub fn decode_varint_u64(buf: &[u8], pos: &mut usize) -> Result<u64, VarintError> {
    let mut out = 0u64;
    let mut shift = 0u32;
    for step in 0..10 {
        let Some(&b) = buf.get(*pos) else {
            return Err(VarintError::UnexpectedEof);
        };
        *pos += 1;
        if step == 9 && b > 1 {
            return Err(VarintError::Overflow);
        }
        out |= u64::from(b & 0x7F) << shift;
        if (b & 0x80) == 0 {
            return Ok(out);
        }
        shift += 7;
    }
    Err(VarintError::Overflow)
}

/// Decode an unsigned LEB128 `u32` varint from `buf` starting at `*pos`, advancing `*pos`.
/// Rejects truncated streams and 5th-byte overflow (`b > 0x0F`).
#[inline]
pub fn decode_varint_u32(buf: &[u8], pos: &mut usize) -> Result<u32, VarintError> {
    let mut out = 0u32;
    let mut shift = 0u32;
    for step in 0..5 {
        let Some(&b) = buf.get(*pos) else {
            return Err(VarintError::UnexpectedEof);
        };
        *pos += 1;
        if step == 4 && b > 0x0F {
            return Err(VarintError::Overflow);
        }
        out |= u32::from(b & 0x7F) << shift;
        if (b & 0x80) == 0 {
            return Ok(out);
        }
        shift += 7;
    }
    Err(VarintError::Overflow)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_u64_and_u32() {
        for &v in &[0u64, 1, 127, 128, 300, u32::MAX as u64, u64::MAX] {
            let mut buf = Vec::new();
            encode_varint_u64(v, &mut buf);
            let mut pos = 0;
            assert_eq!(decode_varint_u64(&buf, &mut pos), Ok(v));
            assert_eq!(pos, buf.len());
        }
        for &v in &[0u32, 1, 127, 128, 300, u32::MAX] {
            let mut buf = Vec::new();
            encode_varint_u32(v, &mut buf);
            let mut pos = 0;
            assert_eq!(decode_varint_u32(&buf, &mut pos), Ok(v));
            assert_eq!(pos, buf.len());
        }
    }

    #[test]
    fn rejects_eof_and_overflow() {
        let mut pos = 0;
        assert_eq!(decode_varint_u64(&[0x80], &mut pos), Err(VarintError::UnexpectedEof));
        let mut pos = 0;
        assert_eq!(
            decode_varint_u64(&[0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x02], &mut pos),
            Err(VarintError::Overflow)
        );
        let mut pos = 0;
        assert_eq!(decode_varint_u32(&[0x80], &mut pos), Err(VarintError::UnexpectedEof));
        let mut pos = 0;
        assert_eq!(
            decode_varint_u32(&[0x80, 0x80, 0x80, 0x80, 0x10], &mut pos),
            Err(VarintError::Overflow)
        );
    }
}
