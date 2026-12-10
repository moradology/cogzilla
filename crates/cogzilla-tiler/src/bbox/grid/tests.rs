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
    let epsg4326 = {
        let mut gk = GeoKeys::default();
        gk.model_type = Some(2);
        gk.geographic_type = Some(4326);
        gk
    };
    let epsg3857 = {
        let mut gk = GeoKeys::default();
        gk.model_type = Some(1);
        gk.projected_cs_type = Some(3857);
        gk
    };
    assert!(geo_keys_match(&epsg4326, &epsg4326));
    assert!(geo_keys_match(&epsg3857, &epsg3857));
    assert!(!geo_keys_match(&epsg4326, &epsg3857));

    // User-defined projected CS (32767) requires full equality
    let mut custom_a = {
        let mut gk = GeoKeys::default();
        gk.model_type = Some(1);
        gk.projected_cs_type = Some(32767);
        gk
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

#[cfg(feature = "mosaic")]
#[test]
fn mosaic_accepts_subpixel_shear_at_large_origin() {
    use cogzilla_tiff::fixture::{CogIndexBuilder, IfdMetaBuilder};

    let cog = |shear| {
        let affine = Affine2D::from_gdal([500_000., 1., shear, 4_100_000., 0., -1.]);
        let ifd = IfdMetaBuilder::new(16, 16).pixel_to_crs(affine).build();
        Arc::new(OpenedCog::from_index(
            1,
            "mem://grid",
            CogIndexBuilder::from_ifd(ifd).build(),
        ))
    };
    for (shear, expected) in [(1e-8, true), (0.01, false)] {
        let cogs = [cog(0.), cog(shear)];
        assert_eq!(crate::mosaic::on_one_grid(&cogs), expected);
        assert_eq!(validate_multi_cog_grid(&cogs, 0).is_ok(), expected);
    }
}
