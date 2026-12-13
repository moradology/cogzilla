use std::sync::Arc;

use cogzilla_io::{MemoryByteStore, OpenedCog};
use cogzilla_tiff::{Affine2D, GeoKeys};

use super::*;

fn synthetic_cog(id: u64, is_georeferenced: bool, geo_keys: GeoKeys) -> OpenedCog {
    let ifd = cogzilla_tiff::fixture::IfdMetaBuilder::new(16, 16)
        .pixel_to_crs(Affine2D::from_gdal([0.0, 1.0, 0.0, 16.0, 0.0, -1.0]))
        .offsets_and_counts(vec![256], vec![256])
        .build();
    let mut index = cogzilla_tiff::fixture::CogIndexBuilder::from_ifd(ifd)
        .geo_keys(geo_keys)
        .georeferenced(is_georeferenced)
        .build();
    index.band_descriptions = vec!["b1".into()];
    OpenedCog::from_index(id, "mem://meta_test.tif", index)
}

#[test]
fn ungeoreferenced_cog_metadata_outcomes_are_explicit() {
    let ctx = Arc::new(TilerContext::new(MemoryByteStore::new(), 1024 * 1024));
    let cog = synthetic_cog(9001, false, GeoKeys::default());
    let ortho = crate::ortho::OrthoOptions::default();

    // /cog/info returns explicit nulls for geo fields (never silent EPSG:4326 / world bounds).
    let info = build_cog_info_with_ortho(&ctx, &cog, &ortho).expect("info json");
    assert!(
        info["crs"].is_null(),
        "expected null crs, got {}",
        info["crs"]
    );
    assert!(
        info["bounds"].is_null(),
        "expected null bounds, got {}",
        info["bounds"]
    );
    assert!(
        info["wgs84_bounds"].is_null(),
        "expected null wgs84_bounds, got {}",
        info["wgs84_bounds"]
    );
    assert!(info["minzoom"].is_null());
    assert!(info["maxzoom"].is_null());

    // /cog/info.geojson must return an explicit BadRequest error rather than fabricating bounds.
    let geojson_err = build_cog_info_geojson_with_ortho(&ctx, &cog, &ortho)
        .expect_err("ungeoreferenced cog geojson must fail");
    assert!(
        matches!(geojson_err, TilerError::BadRequest(_)),
        "expected BadRequest, got {geojson_err:?}"
    );

    // /cog/validate returns null GEO fields and records a warning.
    let val = build_cog_validate(&ctx, &cog, "mem://meta_test.tif", false).expect("validate");
    assert!(val["GEO"]["CRS"].is_null());
    assert!(val["GEO"]["BoundingBox"].is_null());
    let warnings = val["COG_warnings"].as_array().expect("warnings array");
    assert!(
        warnings
            .iter()
            .any(|w| w.as_str().is_some_and(|s| s.contains("no georeferencing"))),
        "expected missing-georeferencing warning, got {warnings:?}"
    );
}

#[test]
fn unsupported_crs_cog_metadata_outcomes_are_explicit() {
    let ctx = Arc::new(TilerContext::new(MemoryByteStore::new(), 1024 * 1024));
    let cog = synthetic_cog(9002, true, {
        let mut gk = GeoKeys::default();
        gk.model_type = Some(1);
        gk.projected_cs_type = Some(65000);
        gk
    });
    let ortho = crate::ortho::OrthoOptions::default();

    // /cog/info and /cog/info.geojson must return explicit Proj errors (never silent EPSG:4326).
    let info_err = build_cog_info_with_ortho(&ctx, &cog, &ortho)
        .expect_err("unsupported EPSG must fail /cog/info");
    assert!(
        matches!(info_err, TilerError::Proj(_)),
        "expected TilerError::Proj, got {info_err:?}"
    );
    let geojson_err = build_cog_info_geojson_with_ortho(&ctx, &cog, &ortho)
        .expect_err("unsupported EPSG must fail /cog/info.geojson");
    assert!(
        matches!(geojson_err, TilerError::Proj(_)),
        "expected TilerError::Proj, got {geojson_err:?}"
    );

    // /cog/validate reports null GEO fields and an explicit Unsupported CRS warning.
    let val = build_cog_validate(&ctx, &cog, "mem://meta_test.tif", false).expect("validate");
    assert!(val["GEO"]["CRS"].is_null());
    assert!(val["GEO"]["BoundingBox"].is_null());
    let warnings = val["COG_warnings"].as_array().expect("warnings array");
    assert!(
        warnings
            .iter()
            .any(|w| w.as_str().is_some_and(|s| s.contains("Unsupported CRS"))),
        "expected Unsupported CRS warning, got {warnings:?}"
    );
}

#[test]
fn uncompressed_ycbcr_1x1_advertises_honest_rgb_colorinterp_1698() {
    let mut cog_idx = (*synthetic_cog(9003, false, GeoKeys::default()).index).clone();
    let mut ifd = cog_idx.ifds[0].clone();
    ifd.photometric = 6;
    ifd.samples_per_pixel = 3;
    ifd.layout.photometric = 6;
    ifd.layout.samples_per_pixel = 3;
    cog_idx.ifds = std::sync::Arc::from([ifd]);
    let colorinterp = infer_colorinterp(cog_idx.full_res(), false);
    assert_eq!(colorinterp, vec!["red", "green", "blue"]);
}
