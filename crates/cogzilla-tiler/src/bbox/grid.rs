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
            o.width == p.width
                && o.height == p.height
                && o.tile_width == p.tile_width
                && o.tile_height == p.tile_height
                && o.tiles_across == p.tiles_across
                && o.tiles_down == p.tiles_down
                && affines_match(&o.pixel_to_crs, &p.pixel_to_crs)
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
        if other.width != primary_ifd.width
            || other.height != primary_ifd.height
            || other.tile_width != primary_ifd.tile_width
            || other.tile_height != primary_ifd.tile_height
            || other.tiles_across != primary_ifd.tiles_across
            || other.tiles_down != primary_ifd.tiles_down
            || !affines_match(&other.pixel_to_crs, &primary_ifd.pixel_to_crs)
        {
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
mod tests {
    use std::sync::Arc;

    use cogzilla_io::{MemoryByteStore, OpenedCog};
    use cogzilla_raster::{Affine2D, SampleType};
    use cogzilla_tiff::GeoKeys;
    use cogzilla_tiff::geotiff::{GeoTiffGridSpec, GeoTiffWriteOptions, write_geotiff_typed_f32_chw_with_options};

    use crate::cog::TilerContext;

    use super::{affines_match, cogs_share_base_grid, geo_keys_match, validate_multi_cog_grid};

    async fn open_mem_cog(uri: &str, w: u32, h: u32, bbox: [f64; 4], epsg: u16) -> Arc<OpenedCog> {
        let raw = vec![0u8; (w * h * 4) as usize];
        let bytes = write_geotiff_typed_f32_chw_with_options(
            &raw,
            SampleType::Float32,
            None,
            None,
            |v| v,
            GeoTiffGridSpec {
                width: w,
                height: h,
                bbox,
                epsg,
                return_mask: false,
                options: GeoTiffWriteOptions::default(),
            },
        )
        .to_vec();
        let store = MemoryByteStore::new();
        store.insert(uri, bytes);
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        ctx.open_cog(uri).await.unwrap()
    }

    #[test]
    fn geo_keys_match_handles_standard_and_user_defined_codes() {
        let epsg4326 = GeoKeys {
            model_type: Some(2),
            geographic_type: Some(4326),
            ..GeoKeys::default()
        };
        let epsg3857 = GeoKeys {
            model_type: Some(1),
            projected_cs_type: Some(3857),
            ..GeoKeys::default()
        };
        assert!(geo_keys_match(&epsg4326, &epsg4326));
        assert!(geo_keys_match(&epsg3857, &epsg3857));
        assert!(!geo_keys_match(&epsg4326, &epsg3857));

        // User-defined projected CS (32767) requires full equality
        let mut custom_a = GeoKeys {
            model_type: Some(1),
            projected_cs_type: Some(32767),
            ..GeoKeys::default()
        };
        let mut custom_b = custom_a.clone();
        assert!(geo_keys_match(&custom_a, &custom_b));
        custom_a.nat_origin_long = Some(10.0);
        custom_b.nat_origin_long = Some(11.0);
        assert!(!geo_keys_match(&custom_a, &custom_b));
    }

    #[tokio::test]
    async fn cogs_share_base_grid_and_validate_multi_cog_grid_detect_mismatches() {
        let a = open_mem_cog("mem://a.tif", 16, 16, [0.0, 0.0, 1.0, 1.0], 4326).await;
        let b = open_mem_cog("mem://b.tif", 16, 16, [0.0, 0.0, 1.0, 1.0], 4326).await;
        let diff_size = open_mem_cog("mem://c.tif", 8, 8, [0.0, 0.0, 1.0, 1.0], 4326).await;
        let diff_crs = open_mem_cog(
            "mem://d.tif",
            16,
            16,
            [0.0, 0.0, 1000.0, 1000.0],
            3857,
        )
        .await;

        // Single COG always shares grid with itself
        assert!(cogs_share_base_grid(std::slice::from_ref(&a)));
        assert!(validate_multi_cog_grid(std::slice::from_ref(&a), 0).is_ok());

        // Identical grid matches
        assert!(cogs_share_base_grid(&[a.clone(), b.clone()]));
        assert!(validate_multi_cog_grid(&[a.clone(), b], 0).is_ok());

        // Different dimensions rejected
        assert!(!cogs_share_base_grid(&[a.clone(), diff_size.clone()]));
        assert!(validate_multi_cog_grid(&[a.clone(), diff_size], 0).is_err());

        // Different CRS rejected
        assert!(!cogs_share_base_grid(&[a.clone(), diff_crs.clone()]));
        assert!(validate_multi_cog_grid(&[a, diff_crs], 0).is_err());
    }

    #[test]
    fn affines_match_uses_pixel_coordinates_on_large_origins_and_rotated_grids() {
        let base = Affine2D {
            a: 1.0,
            b: 0.0,
            c: 500_000.0,
            d: 0.0,
            e: -1.0,
            f: 4_100_000.0,
        };
        assert!(affines_match(&base, &base));

        // Subpixel noise within tolerance (1e-9 px) still matches
        let tiny_jitter = Affine2D {
            c: 500_000.0 + 1e-9,
            f: 4_100_000.0 - 1e-9,
            ..base
        };
        assert!(affines_match(&base, &tiny_jitter));

        // Fractional-pixel displacement (0.49 px) at large UTM easting is rejected
        let shifted = Affine2D {
            c: 500_000.49,
            ..base
        };
        assert!(!affines_match(&base, &shifted));

        // Rotated / sheared grid: exact match passes, fractional pixel shift along rotated axis fails
        let rotated = Affine2D {
            a: 10.0,
            b: 3.0,
            c: 500_000.0,
            d: -2.0,
            e: 8.0,
            f: 4_100_000.0,
        };
        assert!(affines_match(&rotated, &rotated));
        let (c_shift, f_shift) = rotated.forward(0.01, 0.0);
        assert!(!affines_match(
            &rotated,
            &Affine2D {
                c: c_shift,
                f: f_shift,
                ..rotated
            }
        ));
        // Basis mismatch on rotated grid is rejected
        assert!(!affines_match(
            &rotated,
            &Affine2D {
                b: 3.01,
                ..rotated
            }
        ));
    }
}
