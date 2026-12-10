//! Multi-grid PROJ GeoTIFF (GTG) layouts (#789), parsed by `cog-header` and converted to
//! cogzilla's typed [`CogIndex`].

use crate::convert::{cog_index, tiff_error};
use crate::types::{CogIndex, TiffError};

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
    cog_header::parse_grids(bytes, &cog_header::ParseLimits::default())
        .map_err(tiff_error)?
        .into_iter()
        .map(|g| {
            // Grid IFDs are affine-only in cogzilla (no GCP warp), so tiepoints are never needed.
            Ok(GridIfd {
                index: cog_index(g.index(), || None)?,
                gdal_metadata: g.gdal_metadata().map(str::to_owned),
                parent: g.parent(),
            })
        })
        .collect()
}
