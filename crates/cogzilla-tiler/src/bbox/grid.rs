//! Multi-COG / STAC grid compatibility and validation helpers.

use std::sync::Arc;

use cogzilla_io::OpenedCog;

use crate::error::TilerError;

/// Subpixel tolerance (in pixels) for multi-COG affine grid equivalence, independent of absolute
/// CRS origin coordinates.
pub(crate) const GRID_SUBPIXEL_TOLERANCE: f64 = cogzilla_raster::DEFAULT_SUBPIXEL_TOLERANCE;

/// Check whether two affine geotransforms define the exact same pixel grid in pixel coordinates:
/// identical linear pixel basis (`M_a⁻¹ * M_b ≈ I` within
/// [`cogzilla_raster::DEFAULT_SUBPIXEL_TOLERANCE`]) and coincident origin
/// (`|Δcol|, |Δrow| <= 1e-6` pixels), including rotated or sheared grids and independent of
/// absolute CRS origin coordinates.
pub fn affines_match(a: &cogzilla_raster::Affine2D, b: &cogzilla_raster::Affine2D) -> bool {
    a.matches_grid(b, GRID_SUBPIXEL_TOLERANCE)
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

fn ifd_grids_match(o: &cogzilla_tiff::IfdMeta, p: &cogzilla_tiff::IfdMeta) -> bool {
    o.width == p.width
        && o.height == p.height
        && o.tile_width == p.tile_width
        && o.tile_height == p.tile_height
        && o.tiles_across == p.tiles_across
        && o.tiles_down == p.tiles_down
        && affines_match(&o.pixel_to_crs, &p.pixel_to_crs)
        && o.gcp_poly == p.gcp_poly
}

/// Fast check whether all COGs in a multi-COG / STAC composite share the exact same base
/// dimensions, tile grid, overview count, CRS, and geotransform across all IFDs (allowing the
/// single-grid fast path).
pub fn cogs_share_base_grid(cogs: &[Arc<OpenedCog>]) -> bool {
    if cogs.len() <= 1 {
        return true;
    }
    let p_gk = &cogs[0].index.geo_keys;
    let p_rpc = &cogs[0].index.rpc;
    let n_ifds = cogs[0].index.ifds.len();
    cogs.iter().skip(1).all(|c| {
        if c.index.ifds.len() != n_ifds
            || !geo_keys_match(&c.index.geo_keys, p_gk)
            || &c.index.rpc != p_rpc
            || c.index.has_geo_transform != cogs[0].index.has_geo_transform
        {
            return false;
        }
        (0..n_ifds).all(|idx| {
            let p = &cogs[0].index.ifds[idx];
            let o = &c.index.ifds[idx];
            ifd_grids_match(o, p)
        })
    })
}

/// Verify that all secondary COGs in a multi-COG / STAC composite share the exact same overview
/// index, image dimensions, internal tile grid, CRS, and geotransform as `cogs[0]` so `BandSource`
/// never reads OOB or misregisters pixels.
pub fn validate_multi_cog_grid(
    cogs: &[Arc<OpenedCog>],
    ifd_idx: usize,
) -> Result<(), TilerError> {
    if cogs.len() <= 1 {
        return Ok(());
    }
    let primary_ifd = &cogs[0].index.ifds[ifd_idx];
    let primary_gk = &cogs[0].index.geo_keys;
    for (k, c) in cogs.iter().enumerate().skip(1) {
        if !geo_keys_match(&c.index.geo_keys, primary_gk) {
            return Err(TilerError::BadRequest(format!(
                "multi-COG asset #{k} CRS does not match primary asset"
            )));
        }
        let Some(other) = c.index.ifds.get(ifd_idx) else {
            return Err(TilerError::BadRequest(format!(
                "multi-COG asset #{k} has {} overviews, fewer than primary asset (need IFD {ifd_idx})",
                c.index.ifds.len()
            )));
        };
        if !ifd_grids_match(other, primary_ifd) {
            return Err(TilerError::BadRequest(format!(
                "multi-COG asset #{k} grid ({}x{}, tile {}x{}) does not match primary ({}x{}, tile {}x{})",
                other.width,
                other.height,
                other.tile_width,
                other.tile_height,
                primary_ifd.width,
                primary_ifd.height,
                primary_ifd.tile_width,
                primary_ifd.tile_height
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
