//! Unsigned LEB128 varint encoding and decoding (Protobuf / Parquet / PMTiles / MVT).

/// Error returned when decoding an unsigned LEB128 varint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum VarintError {
    /// Input ended before the terminating byte (MSB == 0).
    UnexpectedEof,
    /// Value exceeded 64 bits.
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

#[cfg(test)]
mod tests;
