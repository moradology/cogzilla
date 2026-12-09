//! TIFF / BigTIFF / COG header parsing, delegated to the external `cog-header` crate.
//!
//! `cog-header` is a sans-IO, codec-free parser with its own copy of the small TIFF vocabulary
//! types; each entry point here parses with it and converts the result into cogzilla's typed
//! [`CogIndex`] (see [`crate::convert`]).

use crate::convert::{cog_index, tiff_error};
use crate::types::{CogIndex, TiffError};

pub mod gtg;

/// Parse a TIFF/BigTIFF header, all overview IFDs, GeoKeys, and tile offset tables
/// from a prefix slice (e.g., `mmap` slice or in-memory buffer).
///
/// If an IFD or tag array lies beyond `bytes.len()`, returns `Err(TiffError::NeedMoreBytes { required, .. })`.
pub fn parse_cog(bytes: &[u8]) -> Result<CogIndex, TiffError> {
    cog_header::parse_cog(bytes)
        .map(cog_index)
        .map_err(tiff_error)
}

/// Parse a TIFF/BigTIFF from a set of sparse `(file_offset, bytes)` chunks (e.g. non-COG remote
/// GeoTIFFs whose IFDs live near the end of the file).
///
/// Returns `Err(TiffError::NeedRange { offset, end })` whenever a needed IFD or out-of-line tag
/// array is not covered by any chunk in `chunks`, allowing the caller to jump directly to `offset`
/// with a bounded HTTP Range request instead of reading the intervening pixel data.
pub fn parse_cog_sparse(chunks: &[(u64, Vec<u8>)]) -> Result<CogIndex, TiffError> {
    cog_header::parse_cog_sparse(chunks)
        .map(cog_index)
        .map_err(tiff_error)
}

/// Result of a multi-range sans-IO sparse TIFF/BigTIFF parse pass.
///
/// Unlike [`parse_cog_sparse`] (which stops at the first missing byte range),
/// [`parse_cog_sparse_batch`] walks every currently-resident IFD directory and collects ALL
/// currently-knowable missing out-of-line tag ranges (plus the next nonresident IFD head) in one
/// pass so remote callers can fetch them in a single parallel/coalesced HTTP wave.
#[derive(Debug)]
pub enum SparseParseResult {
    Complete(Box<CogIndex>),
    NeedsRanges(Vec<(u64, u64)>),
}

/// Multi-range sans-IO sparse TIFF/BigTIFF parser.
pub fn parse_cog_sparse_batch(chunks: &[(u64, Vec<u8>)]) -> Result<SparseParseResult, TiffError> {
    Ok(match cog_header::parse_cog_sparse_batch(chunks).map_err(tiff_error)? {
        cog_header::SparseParseResult::Complete(index) => {
            SparseParseResult::Complete(Box::new(cog_index(*index)))
        }
        cog_header::SparseParseResult::NeedsRanges(ranges) => {
            SparseParseResult::NeedsRanges(ranges)
        }
    })
}

/// Parse a `GDAL_NODATA` string with GDAL `atof` semantics.
pub use cog_header::parse_gdal_nodata;

/// Read the original GDAL_NODATA text when rewriting a TIFF without changing dtype.
#[cfg(feature = "writer")]
pub(crate) fn read_nodata_tag(bytes: &[u8], index: &CogIndex) -> Result<Option<String>, TiffError> {
    use cogzilla_codec::ByteOrder;
    let byte_order = match index.byte_order {
        ByteOrder::Little => cog_header::ByteOrder::Little,
        ByteOrder::Big => cog_header::ByteOrder::Big,
    };
    cog_header::read_nodata_tag_at(bytes, byte_order, index.main_ifd_offset, index.is_bigtiff)
        .map_err(tiff_error)
}
