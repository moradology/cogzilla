//! Multi-COG / STAC grid compatibility and validation helpers.

use std::sync::Arc;

use cogzilla_io::OpenedCog;
use cogzilla_tiff::{CogIndex, IfdMeta};

use crate::error::TilerError;

/// Check whether two affine geotransforms define the exact same pixel grid in pixel coordinates:
/// identical linear pixel basis (`M_a⁻¹ * M_b ≈ I` within
/// [`cogzilla_raster::DEFAULT_SUBPIXEL_TOLERANCE`]) and coincident origin
/// (`|Δcol|, |Δrow| <= 1e-6` pixels), including rotated or sheared grids and independent of
/// absolute CRS origin coordinates.
pub fn affines_match(a: &cogzilla_raster::Affine2D, b: &cogzilla_raster::Affine2D) -> bool {
    a.matches_grid(b, cogzilla_raster::DEFAULT_SUBPIXEL_TOLERANCE)
}

/// Check whether two `GeoKeys` describe the same CRS (falling back to full equality for
/// user-defined GeoTIFF codes `32767`).
pub fn geo_keys_match(a: &cogzilla_tiff::GeoKeys, b: &cogzilla_tiff::GeoKeys) -> bool {
    if a.model_type != b.model_type
        || a.projected_cs_type != b.projected_cs_type
        || a.geographic_type != b.geographic_type
    {
        return false;
    }
    if a.projected_cs_type.is_none()
        || a.projected_cs_type == Some(32767)
        || a.geographic_type == Some(32767)
    {
        return a == b;
    }
    true
}

/// Compare the selected IFD layout and the transform used by `IfdMeta::pixel_to_crs_pt`.
pub(crate) fn same_source_grid(
    a: &CogIndex,
    left: &IfdMeta,
    b: &CogIndex,
    right: &IfdMeta,
) -> bool {
    geo_keys_match(&a.geo_keys, &b.geo_keys)
        && a.rpc == b.rpc
        && a.has_geo_transform() == b.has_geo_transform()
        && left.width == right.width
        && left.height == right.height
        && left.tile_width == right.tile_width
        && left.tile_height == right.tile_height
        && left.tiles_across == right.tiles_across
        && left.tiles_down == right.tiles_down
        && match (&left.gcp_poly, &right.gcp_poly) {
            (None, None) => affines_match(&left.pixel_to_crs, &right.pixel_to_crs),
            (left, right) => left == right,
        }
}

/// Fast check whether all COGs in a multi-COG / STAC composite share the exact same base
/// dimensions, tile grid, overview count, CRS, and geotransform across all IFDs (allowing the
/// single-grid fast path).
pub fn cogs_share_base_grid(cogs: &[Arc<OpenedCog>]) -> bool {
    let Some((primary, others)) = cogs.split_first() else {
        return true;
    };
    let base = &primary.index;
    others.iter().all(|c| {
        !base.ifds.is_empty()
            && c.index.ifds.len() == base.ifds.len()
            && c.index
                .ifds
                .iter()
                .zip(base.ifds.iter())
                .all(|(other, primary)| same_source_grid(&c.index, other, base, primary))
    })
}

/// Verify that all secondary COGs in a multi-COG / STAC composite share the exact same overview
/// index, image dimensions, internal tile grid, CRS, and geotransform as `cogs[0]` so `BandSource`
/// never reads OOB or misregisters pixels.
pub fn validate_multi_cog_grid(cogs: &[Arc<OpenedCog>], ifd_idx: usize) -> Result<(), TilerError> {
    if cogs.len() <= 1 {
        return Ok(());
    }
    let primary = &cogs[0].index;
    for (k, c) in cogs.iter().enumerate().skip(1) {
        let Some(other) = c.index.ifds.get(ifd_idx) else {
            return Err(TilerError::BadRequest(format!(
                "multi-COG asset #{k} has {} overviews, fewer than primary asset (need IFD {ifd_idx})",
                c.index.ifds.len()
            )));
        };
        if !primary
            .ifds
            .get(ifd_idx)
            .is_some_and(|p| same_source_grid(&c.index, other, primary, p))
        {
            return Err(TilerError::BadRequest(format!(
                "multi-COG asset #{k} grid does not match primary asset at IFD {ifd_idx}"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
