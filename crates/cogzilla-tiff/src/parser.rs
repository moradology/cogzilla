//! TIFF / BigTIFF / COG header parsing, delegated to the external `cog-header` crate.
//!
//! `cog-header` is a sans-IO, codec-free parser with its own copy of the small TIFF vocabulary
//! types; each entry point here parses with it and converts the result into cogzilla's typed
//! [`CogIndex`] (see [`crate::convert`]).
//!
//! - [`parse_cog`] parses a contiguous prefix (or a whole in-memory file).
//! - [`HeaderBytes`] accumulates sparse header fetches (e.g. non-COG remote GeoTIFFs whose IFDs
//!   live near the end of the file) and reports every currently-knowable missing byte range in
//!   one [`HeaderParse::Incomplete`], so remote callers can fetch them in a single wave.

use cog_header as ch;
use cogzilla_raster::ByteRange;

use crate::convert::{cog_index, tiff_error};
use crate::types::{CogIndex, TiffError};

pub mod gtg;

/// Parse a TIFF/BigTIFF header, all overview IFDs, GeoKeys, and tile offset tables
/// from a prefix slice (e.g., `mmap` slice or in-memory buffer).
///
/// If an IFD or tag array lies beyond `bytes.len()`, returns `Err(TiffError::NeedMoreBytes { required, .. })`.
pub fn parse_cog(bytes: &[u8]) -> Result<CogIndex, TiffError> {
    let index = ch::parse_cog(bytes).map_err(tiff_error)?;
    cog_index(&index, || {
        read_tiepoints(
            |start, end| bytes.get(usize::try_from(start).ok()?..usize::try_from(end).ok()?),
            &index,
        )
    })
}

/// Outcome of [`HeaderBytes::parse`].
#[derive(Debug)]
pub enum HeaderParse {
    /// Every needed byte was resident.
    Complete(Box<CogIndex>),
    /// Fetch these ranges, [`HeaderBytes::insert`] them, and parse again. Never empty; sorted,
    /// disjoint, non-adjacent, and never overlapping resident bytes.
    Incomplete(Vec<ByteRange>),
}

/// Sparse TIFF header bytes fetched so far, keyed by file offset.
///
/// Chunks are kept sorted and coalesced: inserting bytes that overlap or touch a resident chunk
/// merges them, so a read spanning two fetches always resolves from one contiguous slice.
#[derive(Debug, Clone, Default)]
pub struct HeaderBytes {
    /// Sorted by offset; no two chunks overlap or touch; none is empty.
    chunks: Vec<(u64, Vec<u8>)>,
}

impl HeaderBytes {
    /// An empty buffer.
    pub const fn new() -> Self {
        Self { chunks: Vec::new() }
    }

    /// A buffer holding `bytes` read from file offset `offset` (typically a speculative prefix).
    pub fn with_chunk(offset: u64, bytes: Vec<u8>) -> Self {
        let mut out = Self::new();
        if !bytes.is_empty() && offset.checked_add(bytes.len() as u64).is_some() {
            out.chunks.push((offset, bytes));
        }
        out
    }

    /// Add `bytes` read from file offset `offset`. Bytes already resident are kept (the file is
    /// assumed immutable); bytes past `u64::MAX` are dropped.
    pub fn insert(&mut self, offset: u64, bytes: &[u8]) {
        let max_len = usize::try_from(u64::MAX - offset).unwrap_or(usize::MAX);
        let bytes = &bytes[..bytes.len().min(max_len)];
        if bytes.is_empty() {
            return;
        }
        let end = offset + bytes.len() as u64;
        let lo = self
            .chunks
            .partition_point(|(base, data)| base + (data.len() as u64) < offset);
        let hi = self.chunks.partition_point(|(base, _)| *base <= end);
        if lo == hi {
            self.chunks.insert(lo, (offset, bytes.to_vec()));
            return;
        }
        if hi - lo == 1 {
            let (base, data) = &mut self.chunks[lo];
            let chunk_end = *base + data.len() as u64;
            if offset >= *base {
                if end > chunk_end {
                    // Pure append to one resident chunk.
                    data.extend_from_slice(&bytes[(chunk_end - offset) as usize..]);
                }
                return;
            }
        }
        let start = offset.min(self.chunks[lo].0);
        let (last_base, last) = &self.chunks[hi - 1];
        let merged_end = end.max(last_base + last.len() as u64);
        let mut merged = vec![0u8; (merged_end - start) as usize];
        let at = (offset - start) as usize;
        merged[at..at + bytes.len()].copy_from_slice(bytes);
        // Resident bytes win over the new slice where they overlap.
        for (base, data) in self.chunks.drain(lo..hi) {
            let at = (base - start) as usize;
            merged[at..at + data.len()].copy_from_slice(&data);
        }
        self.chunks.insert(lo, (start, merged));
    }

    /// Total resident bytes.
    pub fn resident_len(&self) -> u64 {
        self.chunks.iter().map(|(_, d)| d.len() as u64).sum()
    }

    /// End offset of the resident run containing `offset`, or `offset` itself when it is not
    /// resident (used to report how far a short fetch got).
    pub fn resident_end_from(&self, offset: u64) -> u64 {
        let i = self.chunks.partition_point(|(base, _)| *base <= offset);
        match i.checked_sub(1).map(|i| &self.chunks[i]) {
            Some((base, data)) if base + data.len() as u64 >= offset => base + data.len() as u64,
            _ => offset,
        }
    }

    /// `true` when every byte of `range` is resident.
    pub fn contains(&self, range: ByteRange) -> bool {
        range.is_empty() || self.get(range.start, range.end).is_some()
    }

    /// The parts of `range` that are not resident, in ascending order.
    pub fn missing(&self, range: ByteRange) -> Vec<ByteRange> {
        let mut out = Vec::new();
        let mut cur = range.start;
        let first = self
            .chunks
            .partition_point(|(base, data)| base + data.len() as u64 <= cur);
        for (base, data) in &self.chunks[first..] {
            if *base >= range.end {
                break;
            }
            if *base > cur {
                out.extend(ByteRange::from_start_end(cur, *base));
            }
            cur = cur.max(base + data.len() as u64);
        }
        if cur < range.end {
            out.extend(ByteRange::from_start_end(cur, range.end));
        }
        out
    }

    /// Resident bytes `[start, end)`, if they lie in one (coalesced) chunk.
    fn get(&self, start: u64, end: u64) -> Option<&[u8]> {
        let i = self.chunks.partition_point(|(base, _)| *base <= start);
        let (base, data) = self.chunks.get(i.checked_sub(1)?)?;
        let s = usize::try_from(start - base).ok()?;
        let e = usize::try_from(end.checked_sub(*base)?).ok()?;
        data.get(s..e)
    }

    /// Parse the header, IFDs and out-of-line tag arrays from the resident bytes.
    ///
    /// Each round reports every range knowable from what is resident (all missing tag arrays of
    /// resident IFDs, plus the next IFD), so a typical COG completes in one or two rounds.
    /// Never returns [`TiffError::NeedMoreBytes`] / [`TiffError::NeedRange`].
    pub fn parse(&self) -> Result<HeaderParse, TiffError> {
        let mut buf = ch::HeaderBuffer::new();
        for (offset, data) in &self.chunks {
            buf.insert(*offset, data);
        }
        match buf.parse(&ch::ParseLimits::default()).map_err(tiff_error)? {
            ch::Parse::Complete(index) => {
                let index = cog_index(&index, || read_tiepoints(|s, e| self.get(s, e), &index))?;
                Ok(HeaderParse::Complete(Box::new(index)))
            }
            ch::Parse::Incomplete(ranges) => Ok(HeaderParse::Incomplete(
                ranges
                    .into_iter()
                    .filter_map(|r| ByteRange::from_start_end(r.start(), r.end()))
                    .collect(),
            )),
        }
    }
}

/// Read the full-resolution IFD's `ModelTiepoint` array (tag 33922) from resident bytes.
///
/// Only `DOUBLE` and `FLOAT` encodings are read; anything else returns `None` (the caller then
/// falls back to the best-fit affine).
fn read_tiepoints<'a>(
    get: impl Fn(u64, u64) -> Option<&'a [u8]>,
    index: &ch::CogIndex,
) -> Option<Vec<f64>> {
    let little = index.byte_order() == ch::ByteOrder::Little;
    let big_tiff = index.variant() == ch::TiffVariant::Big;
    let u16_at = |b: &[u8]| {
        let a = [b[0], b[1]];
        if little {
            u16::from_le_bytes(a)
        } else {
            u16::from_be_bytes(a)
        }
    };
    let u32_at = |b: &[u8]| {
        let a = [b[0], b[1], b[2], b[3]];
        if little {
            u32::from_le_bytes(a)
        } else {
            u32::from_be_bytes(a)
        }
    };
    let u64_at = |b: &[u8]| {
        let a: [u8; 8] = b[..8].try_into().ok()?;
        Some(if little {
            u64::from_le_bytes(a)
        } else {
            u64::from_be_bytes(a)
        })
    };
    let ifd = index.full_res().offset();
    let (count_len, entry_len, inline_len) = if big_tiff { (8, 20, 8) } else { (2, 12, 4) };
    let n_entries = if big_tiff {
        u64_at(get(ifd, ifd.checked_add(8)?)?)?
    } else {
        u64::from(u16_at(get(ifd, ifd.checked_add(2)?)?))
    };
    let entries_start = ifd.checked_add(count_len)?;
    let entries = get(
        entries_start,
        entries_start.checked_add(n_entries.checked_mul(entry_len)?)?,
    )?;
    let entry = entries
        .chunks_exact(entry_len as usize)
        .find(|e| u16_at(e) == ch::tags::TAG_MODEL_TIEPOINT)?;
    let field_type = u16_at(&entry[2..]);
    let (count, value) = if big_tiff {
        (u64_at(&entry[4..])?, &entry[12..20])
    } else {
        (u64::from(u32_at(&entry[4..])), &entry[8..12])
    };
    let elem = match field_type {
        ch::tags::TYPE_DOUBLE => 8u64,
        ch::tags::TYPE_FLOAT => 4,
        _ => return None,
    };
    let len = count.checked_mul(elem)?;
    let data = if len <= inline_len {
        value.get(..usize::try_from(len).ok()?)?
    } else {
        let at = if big_tiff {
            u64_at(value)?
        } else {
            u64::from(u32_at(value))
        };
        get(at, at.checked_add(len)?)?
    };
    Some(if elem == 8 {
        data.chunks_exact(8)
            .filter_map(|c| u64_at(c).map(f64::from_bits))
            .collect()
    } else {
        data.chunks_exact(4)
            .map(|c| f64::from(f32::from_bits(u32_at(c))))
            .collect()
    })
}

/// Parse a `GDAL_NODATA` string with GDAL `atof` semantics.
///
/// - Truncates at the first embedded NUL byte and skips leading whitespace.
/// - Accepts optional leading `+` or `-`.
/// - Recognizes case-insensitive `nan`, `inf`, and `infinity` prefixes (provided the
///   immediately following byte is not ASCII alphabetic, so words like `"info"` are not
///   misread as infinity).
/// - Otherwise scans the longest leading decimal floating-point prefix
///   `[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?` (rolling back an incomplete exponent with
///   no digits, matching C `strtod`).
/// - Returns `None` when the string is empty or has no numeric prefix (e.g. `"none"`).
pub fn parse_gdal_nodata(raw: &str) -> Option<f64> {
    let trimmed = raw.split('\0').next().unwrap_or(raw).trim_start();
    if trimmed.is_empty() {
        return None;
    }

    let bytes = trimmed.as_bytes();
    let (neg, sign_len) = match bytes[0] {
        b'-' => (true, 1usize),
        b'+' => (false, 1usize),
        _ => (false, 0usize),
    };
    let rbytes = &bytes[sign_len..];
    if rbytes.is_empty() {
        return None;
    }

    let starts_keyword = |kw: &[u8]| -> bool {
        rbytes
            .get(..kw.len())
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case(kw))
            && rbytes
                .get(kw.len())
                .is_none_or(|b| !b.is_ascii_alphabetic())
    };

    if starts_keyword(b"nan") {
        return Some(f64::NAN);
    }
    if starts_keyword(b"infinity") || starts_keyword(b"inf") {
        return Some(if neg {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        });
    }

    let mut i = 0usize;
    let mut has_digits = false;

    while i < rbytes.len() && rbytes[i].is_ascii_digit() {
        has_digits = true;
        i += 1;
    }
    if i < rbytes.len() && rbytes[i] == b'.' {
        i += 1;
        while i < rbytes.len() && rbytes[i].is_ascii_digit() {
            has_digits = true;
            i += 1;
        }
    }
    if !has_digits {
        return None;
    }

    if i < rbytes.len() && matches!(rbytes[i], b'e' | b'E') {
        let mut j = i + 1;
        if j < rbytes.len() && matches!(rbytes[j], b'+' | b'-') {
            j += 1;
        }
        let exp_digits_start = j;
        while j < rbytes.len() && rbytes[j].is_ascii_digit() {
            j += 1;
        }
        if j > exp_digits_start {
            i = j;
        }
    }

    trimmed[..sign_len + i].parse::<f64>().ok()
}

/// Read the original `GDAL_NODATA` text when rewriting a TIFF without changing dtype.
#[cfg(feature = "writer")]
pub(crate) fn read_nodata_tag(bytes: &[u8]) -> Result<Option<String>, TiffError> {
    Ok(ch::parse_cog(bytes)
        .map_err(tiff_error)?
        .nodata()
        .map(|n| n.raw().to_owned()))
}

#[cfg(test)]
mod tests;
