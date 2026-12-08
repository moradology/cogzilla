//! Multi-grid PROJ GeoTIFF (GTG) layouts (#789): every grid IFD, whether chained from the
//! header or nested through `SubIFDs` (tag 330), parsed as its own single-image index.
//!
//! Unlike [`super::parse_cog`], nothing here treats later IFDs as overviews: each grid keeps
//! its own geotransform, GeoKeys, and `GDAL_METADATA`, and nesting is reported via `parent`.

use super::{
    Backing, CogParseState, finalize_cog_index, finalize_single_ifd, decode_ifd_tags,
    parse_ifd_entries, parse_tiff_header,
};
use crate::tags::TAG_SUB_IFDS;
use crate::types::{CogIndex, TiffError};

/// Upper bound on grid IFDs in one file (chained plus nested).
const MAX_GRID_IFDS: usize = 4096;

/// One grid image of a GTG file.
#[derive(Debug, Clone)]
pub struct GridIfd {
    /// Single-IFD index for this grid (its own georeference, GeoKeys, band metadata, nodata).
    pub index: CogIndex,
    /// Raw `GDAL_METADATA` XML of this IFD.
    pub gdal_metadata: Option<String>,
    /// Position in the returned list of the grid whose `SubIFDs` contain this one.
    pub parent: Option<usize>,
}

/// Parse every grid IFD of a TIFF prefix: the top-level chain in file order, each followed
/// by its `SubIFDs` subtree (depth first). Reduced-resolution (`NewSubfileType & 1`) and mask
/// (`& 4`) IFDs are skipped.
///
/// Returns [`TiffError::NeedMoreBytes`] when `bytes` stops short of the metadata, so callers
/// reading over a network can retry with a longer prefix.
pub fn parse_grid_ifds(bytes: &[u8]) -> Result<Vec<GridIfd>, TiffError> {
    let header = parse_tiff_header(Backing::Contiguous(bytes))?;
    let reader = header.reader;
    let mut out: Vec<GridIfd> = Vec::new();
    let mut visited: Vec<u64> = Vec::new();
    // (ifd offset, parent, follow the next-IFD chain)
    let mut stack: Vec<(u64, Option<usize>, bool)> = vec![(header.first_ifd, None, true)];
    while let Some((offset, parent, chain)) = stack.pop() {
        if offset == 0 {
            continue;
        }
        if visited.contains(&offset) {
            return Err(TiffError::Corrupt("cyclic IFD chain"));
        }
        if visited.len() >= MAX_GRID_IFDS {
            return Err(TiffError::Corrupt("too many grid IFDs"));
        }
        visited.push(offset);
        let (entries, next) = parse_ifd_entries(&reader, offset, header.is_bigtiff)?;
        let sub_ifds: Vec<u64> = match entries.iter().find(|e| e.tag == TAG_SUB_IFDS) {
            Some(e) => e.read_typed_vec::<u64>(&reader)?,
            None => Vec::new(),
        };
        // Chained siblings come after this grid's subtree.
        if chain {
            stack.push((next, parent, true));
        }
        let mut state = CogParseState::new();
        let raw = decode_ifd_tags(&reader, &entries, &mut state, true, None)?;
        if raw.subfile_type & 5 != 0 {
            continue;
        }
        let gdal_metadata = raw.gdal_metadata_xml.clone();
        finalize_single_ifd(reader.bo, offset, raw, &mut state)?;
        let index = finalize_cog_index(reader.bo, header.is_bigtiff, offset, state)?;
        let me = out.len();
        out.push(GridIfd { index, gdal_metadata, parent });
        for &sub in sub_ifds.iter().rev() {
            stack.push((sub, Some(me), false));
        }
    }
    if out.is_empty() {
        return Err(TiffError::Corrupt("no grid IFDs found"));
    }
    Ok(out)
}

#[cfg(test)]
mod tests;
