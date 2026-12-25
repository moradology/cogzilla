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

#[tokio::test]
async fn ungeoreferenced_cog_metadata_outcomes_are_explicit() {
    let ctx = Arc::new(TilerContext::new(MemoryByteStore::new(), 1024 * 1024));
    let cog = synthetic_cog(9001, false, GeoKeys::default());
    let ortho = crate::ortho::OrthoOptions::default();

    // /cog/info returns explicit nulls for geo fields (never silent EPSG:4326 / world bounds).
    let info = build_cog_info_with_ortho(&ctx, &cog, &ortho)
        .await
        .expect("info json");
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
        .await
        .expect_err("ungeoreferenced cog geojson must fail");
    assert!(
        matches!(geojson_err, TilerError::BadRequest(_)),
        "expected BadRequest, got {geojson_err:?}"
    );

    // /cog/validate returns null GEO fields and records a warning.
    let val = build_cog_validate(
        &ctx,
        &cog,
        "mem://meta_test.tif",
        false,
        &crate::ortho::OrthoOptions::default(),
    )
    .await
    .expect("validate");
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

#[tokio::test]
async fn unsupported_crs_cog_metadata_outcomes_are_explicit() {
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
        .await
        .expect_err("unsupported EPSG must fail /cog/info");
    assert!(
        matches!(info_err, TilerError::Proj(_)),
        "expected TilerError::Proj, got {info_err:?}"
    );
    let geojson_err = build_cog_info_geojson_with_ortho(&ctx, &cog, &ortho)
        .await
        .expect_err("unsupported EPSG must fail /cog/info.geojson");
    assert!(
        matches!(geojson_err, TilerError::Proj(_)),
        "expected TilerError::Proj, got {geojson_err:?}"
    );

    // /cog/validate reports null GEO fields and an explicit Unsupported CRS warning.
    let val = build_cog_validate(
        &ctx,
        &cog,
        "mem://meta_test.tif",
        false,
        &crate::ortho::OrthoOptions::default(),
    )
    .await
    .expect("validate");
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
    let colorinterp = infer_colorinterp(cog_idx.full_res(), false, &[]);
    assert_eq!(colorinterp, vec!["red", "green", "blue"]);
}

#[tokio::test]
async fn cog_info_separates_colorinterp_role_from_band_metadata() {
    let mut cog_idx = (*synthetic_cog(9004, false, GeoKeys::default()).index).clone();
    // A role-less `COLORINTERP` item is ordinary metadata; only `role="colorinterp"` sets the
    // colour interpretation, and GDAL maps a name it does not know to Undefined while keeping
    // the raw value as `COLOR_INTERPRETATION` metadata.
    cog_idx.band_metadata = vec![vec![
        ("COLORINTERP".to_string(), "Red".to_string()),
        ("STATISTICS_MINIMUM".to_string(), "0".to_string()),
    ]];
    cog_idx.band_color_interp = vec![Some("Thermal".to_string())];
    let cog = OpenedCog::from_index(9004, "mem://colorinterp.tif", cog_idx);
    let ctx = TilerContext::new(MemoryByteStore::new(), 1024 * 1024);
    let val = build_cog_info_with_ortho(&ctx, &cog, &crate::ortho::OrthoOptions::default())
        .await
        .expect("build_cog_info");
    let b1_meta = val["band_metadata"][0][1].as_object().expect("b1 metadata");
    let tag = |k: &str| b1_meta.get(k).and_then(|v| v.as_str());
    assert_eq!(tag("COLORINTERP"), Some("Red"));
    assert_eq!(tag("STATISTICS_MINIMUM"), Some("0"));
    assert_eq!(tag("COLOR_INTERPRETATION"), Some("Thermal"));
    assert_eq!(val["colorinterp"][0].as_str(), Some("undefined"));
}

#[test]
fn scalar_nodata_preserves_64bit_integers_3304() {
    use cogzilla_raster::ScalarValue;

    let big_i64 = (1_i64 << 53) + 1;
    assert_eq!(
        scalar_nodata_to_json(ScalarValue::I64(big_i64), false),
        serde_json::json!(big_i64)
    );
    assert_eq!(
        scalar_nodata_to_json(ScalarValue::U64(u64::MAX), true),
        serde_json::json!(u64::MAX)
    );
    // Small integers remain f64 JSON for backwards-compatible /cog/info snapshots.
    assert_eq!(
        scalar_nodata_to_json(ScalarValue::I64(-9999), false),
        serde_json::json!(-9999.0)
    );
    assert_eq!(
        scalar_nodata_to_json(ScalarValue::F64(f64::NAN), false),
        serde_json::Value::Null
    );
    assert_eq!(
        scalar_nodata_to_json(ScalarValue::F64(f64::NAN), true),
        serde_json::json!("nan")
    );
}

// GDAL COG driver, 257x17 Byte EPSG:3857, DEFLATE, BLOCKSIZE=128,
// OVERVIEW_COUNT=2, internal mask, BIGTIFF=NO/YES. Both pass rio-cogeo 7.0.4 strict.
const MASKED_COGS: [&[u8]; 2] = [
    include_bytes!("fixtures/classic.tif"),
    include_bytes!("fixtures/big.tif"),
];

async fn check_validation(index: cogzilla_tiff::CogIndex, expected: Option<&str>) {
    let ctx = TilerContext::new(MemoryByteStore::new(), 1024 * 1024);
    let cog = OpenedCog::from_index(9010, "mem://masked.tif", index);
    for strict in [false, true] {
        let v = build_cog_validate(
            &ctx,
            &cog,
            &cog.uri,
            strict,
            &crate::ortho::OrthoOptions::default(),
        )
        .await
        .unwrap();
        assert_eq!(v["Profile"]["InternalMask"], true);
        assert_eq!(v["COG"], expected.is_none(), "{v}");
        let errors = v["COG_errors"].as_array().unwrap();
        assert_eq!(errors.len(), usize::from(expected.is_some()), "{v}");
        if let Some(msg) = expected {
            assert!(errors[0].as_str().unwrap().contains(msg), "{v}");
        }
    }
}

#[tokio::test]
async fn validate_overview_directory_order() {
    for bytes in MASKED_COGS {
        let index = cogzilla_tiff::parse_cog(bytes).unwrap();
        let width = if index.is_bigtiff { 8 } else { 4 };
        let first = index.ifd_offsets[1] as usize;
        let second = index.ifd_offsets[2] as usize;
        check_validation(index, None).await;

        // These little-endian fixtures have two adjacent equal-size overview directories.
        // Move them and relink the preceding mask and finer overview, leaving blocks intact.
        let mut reversed = bytes.to_vec();
        let end = second + (second - first);
        reversed[first..end].rotate_left(second - first);
        reversed[first - width..first].copy_from_slice(&(second as u64).to_le_bytes()[..width]);
        reversed[end - width..end].copy_from_slice(&(first as u64).to_le_bytes()[..width]);
        let index = cogzilla_tiff::parse_cog(&reversed).unwrap();
        check_validation(index, Some("overview IFD offset")).await;
    }
}

#[tokio::test]
async fn validate_overview_decimation() {
    for bytes in MASKED_COGS {
        let mut index = cogzilla_tiff::parse_cog(bytes).unwrap();
        assert_eq!((index.ifds[0].width, index.ifds[0].height), (257, 17));
        Arc::make_mut(&mut index.ifds)[1].width = 201;
        check_validation(index.clone(), Some("Invalid Decimation 1")).await;
        Arc::make_mut(&mut index.ifds)[1].width = 65;
        check_validation(index, None).await;
    }
}

#[tokio::test]
async fn validate_gdal_ghost_header() {
    for bytes in MASKED_COGS {
        let mut edited = bytes.to_vec();
        let at = edited.windows(4).position(|s| s == b"NO\n ").unwrap();
        edited[at..at + 4].copy_from_slice(b"YES\n");
        let index = cogzilla_tiff::parse_cog(&edited).unwrap();
        check_validation(index, Some("KNOWN_INCOMPATIBLE_EDITION=YES")).await;
        let header = cogzilla_tiff::HeaderBytes::with_chunk(0, edited).unwrap();
        let cogzilla_tiff::HeaderParse::Complete(index) = header.parse().unwrap() else {
            panic!("complete fixture");
        };
        check_validation(*index, Some("KNOWN_INCOMPATIBLE_EDITION=YES")).await;
    }
}
