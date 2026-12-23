//! TIFF / BigTIFF / COG header parsing, delegated to the external `cog-header` crate.
//!
//! `cog-header` is a sans-IO, codec-free parser with its own copy of the small TIFF vocabulary
//! types; each entry point here parses with it and converts the result into cogzilla's typed
//! [`CogIndex`].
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
    let mut index = cog_index(index)?;
    if let Some(range) = ghost_range(&index) {
        index.known_incompatible_edition =
            incompatible_edition(&bytes[range.start as usize..range.end as usize]);
    }
    Ok(index)
}

// Never fetch a large gap for a TIFF with a distant first directory.
fn ghost_range(index: &CogIndex) -> Option<ByteRange> {
    let start = if index.is_bigtiff { 16 } else { 8 };
    (start < index.main_ifd_offset && index.main_ifd_offset <= start + 4096).then_some(ByteRange {
        start,
        end: index.main_ifd_offset,
    })
}

fn incompatible_edition(bytes: &[u8]) -> bool {
    bytes.starts_with(b"GDAL_STRUCTURAL_METADATA_SIZE=")
        && bytes
            .split(|&b| b == b'\n')
            .any(|line| line.trim_ascii() == b"KNOWN_INCOMPATIBLE_EDITION=YES")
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
    buf: ch::HeaderBuffer,
}

impl HeaderBytes {
    /// An empty buffer.
    pub const fn new() -> Self {
        Self {
            buf: ch::HeaderBuffer::new(),
        }
    }

    /// A buffer holding `bytes` read from file offset `offset` (typically a speculative prefix).
    ///
    /// Returns an error if the span exceeds addressable memory (for example on 32-bit/WASM targets).
    pub fn with_chunk(offset: u64, bytes: Vec<u8>) -> Result<Self, TiffError> {
        let mut buf = ch::HeaderBuffer::new();
        buf.insert(offset, bytes).map_err(tiff_error)?;
        Ok(Self { buf })
    }

    /// Add `bytes` read from file offset `offset`. Bytes already resident are kept (the file is
    /// assumed immutable); returns an error if the span cannot be represented in memory.
    pub fn insert(&mut self, offset: u64, bytes: &[u8]) -> Result<(), TiffError> {
        self.buf.insert(offset, bytes).map_err(tiff_error)
    }

    /// Total resident bytes.
    pub fn resident_len(&self) -> u64 {
        self.buf.resident_len()
    }

    /// End offset of the resident run containing `offset`, or `offset` itself when it is not
    /// resident (used to report how far a short fetch got).
    pub fn resident_end_from(&self, offset: u64) -> u64 {
        self.buf.resident_end_from(offset)
    }

    /// `true` when every byte of `range` is resident.
    pub fn contains(&self, range: ByteRange) -> bool {
        match ch::ByteRange::from_start_end(range.start, range.end) {
            Some(r) => self.buf.contains(r),
            None => true,
        }
    }

    /// The parts of `range` that are not resident, in ascending order.
    pub fn missing(&self, range: ByteRange) -> Vec<ByteRange> {
        let Some(r) = ch::ByteRange::from_start_end(range.start, range.end) else {
            return Vec::new();
        };
        self.buf
            .missing(r)
            .into_iter()
            .filter_map(|m| ByteRange::from_start_end(m.start(), m.end()))
            .collect()
    }

    /// Parse the header, IFDs and out-of-line tag arrays from the resident bytes.
    ///
    /// Each round reports every range knowable from what is resident (all missing tag arrays of
    /// resident IFDs, plus the next IFD), so a typical COG completes in one or two rounds.
    /// Never returns [`TiffError::NeedMoreBytes`] / [`TiffError::NeedRange`].
    pub fn parse(&self) -> Result<HeaderParse, TiffError> {
        match self.buf.parse().map_err(tiff_error)? {
            ch::Parse::Complete(index) => {
                let mut index = cog_index(index)?;
                if let Some(range) = ghost_range(&index)
                    && let Some(span) = ch::ByteRange::from_start_end(range.start, range.end)
                {
                    let Some(bytes) = self.buf.get(span) else {
                        return Ok(HeaderParse::Incomplete(self.missing(range)));
                    };
                    index.known_incompatible_edition = incompatible_edition(bytes);
                }
                Ok(HeaderParse::Complete(Box::new(index)))
            }
            ch::Parse::Incomplete(ranges) => Ok(HeaderParse::Incomplete(
                ranges
                    .into_iter()
                    // The store adds its own read-ahead. Only the required prefix
                    // must be present when a speculative IFD read crosses EOF.
                    .filter_map(|r| ByteRange::from_start_end(r.start(), r.required_end()))
                    .collect(),
            )),
        }
    }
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
