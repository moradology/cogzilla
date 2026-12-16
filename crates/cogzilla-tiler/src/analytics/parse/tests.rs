use super::*;
use cogzilla_io::MemoryByteStore;
use cogzilla_raster::SampleType;
use cogzilla_tiff::geotiff::{
    GeoTiffGridSpec, GeoTiffWriteOptions, write_geotiff_typed_f32_chw_with_options,
};
use std::sync::Arc;

fn make_matrix(rows: Vec<Vec<f64>>, n_bands: usize, in_bounds: usize) -> SampledPointMatrix {
    let names: Vec<String> = (1..=n_bands).map(|i| format!("b{i}")).collect();
    SampledPointMatrix {
        exact_values: Vec::new(),
        band_names: names.clone(),
        band_descriptions: names,
        rows,
        blocks_fetched: 1,
        in_bounds_points: in_bounds,
    }
}

#[cfg(feature = "expr-vm")]
#[test]
fn apply_batch_expression_evaluates_arithmetic_spectral_presets_and_nodata() {
    let mat = make_matrix(vec![vec![0.8, 0.2], vec![f64::NAN, 0.5]], 2, 2);

    // None expression is a passthrough
    let same = apply_batch_expression(mat.clone(), None).unwrap();
    assert_eq!(same.rows[0], vec![0.8, 0.2]);

    // Spectral preset: ndvi -> NormalizedDiff = (b1-b2)/(b1+b2) = 0.6/1.0 = 0.6
    let ndvi = apply_batch_expression(mat.clone(), Some("ndvi")).unwrap();
    assert_eq!(ndvi.band_names, vec!["b1"]);
    assert!((ndvi.rows[0][0] - 0.6).abs() < 1e-12);
    assert!(ndvi.rows[1][0].is_nan());

    let shared = apply_batch_expression(mat.clone(), Some("b1;b2")).unwrap();
    assert!(shared.rows[1].iter().all(|v| v.is_nan()));
    // Multi-part semicolon expression combining preset + custom math
    let multi = apply_batch_expression(mat, Some("diff;b1+b2;ratio")).unwrap();
    assert_eq!(multi.band_names, vec!["b1", "b2", "b3"]);
    assert!((multi.rows[0][0] - 0.6).abs() < 1e-12);
    assert!((multi.rows[0][1] - 1.0).abs() < 1e-12);
    assert!((multi.rows[0][2] - 4.0).abs() < 1e-12);
}

#[test]
fn apply_batch_expression_rejects_insufficient_bands_and_empty_expr() {
    let one_band = make_matrix(vec![vec![10.0]], 1, 1);
    let err = apply_batch_expression(one_band.clone(), Some("evi")).unwrap_err();
    assert!(matches!(err, TilerError::BadRequest(msg) if msg.contains("requires 3 bands")));

    let err_empty = apply_batch_expression(one_band, Some(" ; ; ")).unwrap_err();
    assert!(matches!(err_empty, TilerError::BadRequest(msg) if msg.contains("empty expression")));
}

#[test]
fn select_matrix_bands_reorders_and_rejects_out_of_range() {
    let mat = make_matrix(vec![vec![10.0, 20.0, 30.0]], 3, 1);
    let sel = select_matrix_bands(mat.clone(), &[3, 1]).unwrap();
    assert_eq!(sel.band_names, vec!["b3", "b1"]);
    assert_eq!(sel.rows[0], vec![30.0, 10.0]);

    assert!(matches!(
        select_matrix_bands(mat.clone(), &[0]),
        Err(TilerError::BadRequest(_))
    ));
    assert!(matches!(
        select_matrix_bands(mat, &[4]),
        Err(TilerError::BadRequest(_))
    ));
}

#[test]
fn build_points_and_profile_response_json_format_and_reject_empty_profile() {
    let mat = make_matrix(vec![vec![1.5, f64::NAN], vec![2.5, 3.5]], 2, 2);
    let pts_json = build_points_response_json(&[[-10.0, 40.0], [-9.5, 40.5]], &mat);
    assert_eq!(pts_json["band_names"], serde_json::json!(["b1", "b2"]));
    assert_eq!(pts_json["values"][0][0], serde_json::json!(1.5));
    assert!(pts_json["values"][0][1].is_null());

    let prof = DiscretizedProfile {
        lonlat_pts: vec![(-10.0, 40.0), (-9.5, 40.5)],
        distances_m: vec![0.0, 100.0],
        length_m: 100.0,
        part_breaks: Some(vec![1]),
    };
    let prof_json = build_profile_response_json(&prof, &mat).unwrap();
    assert_eq!(prof_json["length_m"], serde_json::json!(100.0));
    assert_eq!(prof_json["part_breaks"], serde_json::json!([1]));

    let oob_mat = make_matrix(vec![vec![f64::NAN]], 1, 0);
    assert!(matches!(
        build_profile_response_json(&prof, &oob_mat),
        Err(TilerError::OutOfBounds(_))
    ));
}

#[tokio::test]
async fn discretize_cog_profile_supports_geodesic_and_native_grid() {
    let (w, h) = (16u32, 16u32);
    let raw: Vec<u8> = (0..(w * h))
        .flat_map(|i| (i as f32).to_le_bytes())
        .collect();
    let tif = write_geotiff_typed_f32_chw_with_options(
        &raw,
        SampleType::Float32,
        None,
        None,
        |v| v,
        GeoTiffGridSpec {
            width: w,
            height: h,
            bbox: [-10.0, 40.0, -9.0, 41.0],
            epsg: 4326,
            return_mask: false,
            options: GeoTiffWriteOptions::default(),
        },
    )
    .to_vec();
    let store = MemoryByteStore::new();
    store.insert("mem://prof.tif", tif);
    let tiler = Arc::new(TilerContext::new(store, 4 * 1024 * 1024));
    let cog = tiler.open_cog("mem://prof.tif").await.unwrap();

    let parts = vec![vec![(-9.9, 40.1), (-9.1, 40.9)]];
    let (geo_p, step_m) = discretize_cog_profile(
        &tiler,
        &cog,
        &parts,
        false,
        &ProfileSampling::FixedSamples(8),
    )
    .unwrap();
    assert_eq!(geo_p.lonlat_pts.len(), 8);
    assert!(step_m.is_some_and(|s| s > 0.0));

    let (nat_p, nat_step) =
        discretize_cog_profile(&tiler, &cog, &parts, false, &ProfileSampling::NativeGrid).unwrap();
    assert!(nat_p.lonlat_pts.len() >= 2);
    assert!(nat_step.is_none());
}
