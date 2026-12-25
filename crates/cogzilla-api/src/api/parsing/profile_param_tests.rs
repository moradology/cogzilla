use super::*;
use cogzilla_tiler::profile::ProfileSampling;

#[test]
fn parse_points_body_accepts_coordinates_point_multipoint_feature_and_collection() {
    let (c1, crs1) =
        parse_points_body(br#"{"coordinates":[[-10.0,40.0],[-9.5,40.5]]}"#, 10).unwrap();
    assert_eq!(c1, vec![[-10.0, 40.0], [-9.5, 40.5]]);
    assert!(crs1.is_none());

    let (c2, _) = parse_points_body(br#"{"type":"Point","coordinates":[1.25,2.5]}"#, 10).unwrap();
    assert_eq!(c2, vec![[1.25, 2.5]]);

    let (c3, _) =
        parse_points_body(br#"{"type":"MultiPoint","coordinates":[[0,1],[2,3]]}"#, 10).unwrap();
    assert_eq!(c3, vec![[0.0, 1.0], [2.0, 3.0]]);

    let (c4, _) = parse_points_body(
        br#"{"type":"Feature","geometry":{"type":"Point","coordinates":[5.0,6.0]}}"#,
        10,
    )
    .unwrap();
    assert_eq!(c4, vec![[5.0, 6.0]]);

    let fc = br#"{
            "type":"FeatureCollection",
            "features":[
                {"type":"Feature","geometry":{"type":"Point","coordinates":[1.0,2.0]}},
                {"type":"Feature","geometry":{"type":"MultiPoint","coordinates":[[3.0,4.0],[5.0,6.0]]}}
            ]
        }"#;
    let (c5, _) = parse_points_body(fc, 10).unwrap();
    assert_eq!(c5, vec![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]);
}

#[test]
fn parse_points_body_rejects_empty_invalid_unsupported_and_over_limit() {
    assert!(matches!(
        parse_points_body(b"", 10),
        Err(TilerError::BadRequest(_))
    ));
    assert!(matches!(
        parse_points_body(b"{bad", 10),
        Err(TilerError::BadRequest(_))
    ));
    assert!(matches!(
        parse_points_body(br#"{"type":"Polygon","coordinates":[]}"#, 10),
        Err(TilerError::BadRequest(_))
    ));
    assert!(matches!(
        parse_points_body(br#"{"type":"Feature","geometry":null}"#, 10),
        Err(TilerError::BadRequest(_))
    ));
    assert!(matches!(
        parse_points_body(br#"{"coordinates":[[1.0]]}"#, 10),
        Err(TilerError::BadRequest(_))
    ));
    assert!(matches!(
        parse_points_body(br#"{"coordinates":[["a","b"]]}"#, 10),
        Err(TilerError::BadRequest(_))
    ));
    assert!(matches!(
        parse_points_body(br#"{"coordinates":[[0,0],[1,1],[2,2]]}"#, 2),
        Err(TilerError::BadRequest(msg)) if msg.contains("maximum limit")
    ));
}

#[test]
fn parse_profile_body_accepts_linestring_multilinestring_and_feature() {
    let (parts, is_multi, crs) =
        parse_profile_body(br#"{"type":"LineString","coordinates":[[0,0],[1,1]]}"#).unwrap();
    assert!(!is_multi);
    assert!(crs.is_none());
    assert_eq!(parts, vec![vec![[0.0, 0.0], [1.0, 1.0]]]);

    let (parts, is_multi, _) = parse_profile_body(
        br#"{"type":"MultiLineString","coordinates":[[[0,0],[1,0]],[[2,0],[3,0]]]}"#,
    )
    .unwrap();
    assert!(is_multi);
    assert_eq!(parts.len(), 2);

    let (parts, is_multi, _) = parse_profile_body(
        br#"{"type":"Feature","geometry":{"type":"LineString","coordinates":[[-10,40],[-9,41]]}}"#,
    )
    .unwrap();
    assert!(!is_multi);
    assert_eq!(parts, vec![vec![[-10.0, 40.0], [-9.0, 41.0]]]);

    assert!(parse_profile_body(b"").is_err());
    assert!(parse_profile_body(br#"{"type":"Point","coordinates":[0,0]}"#).is_err());
    assert!(parse_profile_body(br#"{"type":"LineString","coordinates":[[0,0]]}"#).is_err());
}

#[test]
fn profile_param_parser_enforces_defaults_and_bounds() {
    let p = parse_profile_params("", ResampleMode::Nearest, false).unwrap();
    assert_eq!(p.sampling, ProfileSampling::FixedSamples(256));
    assert_eq!(p.resample, ResampleMode::Bilinear);

    let p2 = parse_profile_params(
        "samples=512&resampling=nearest",
        ResampleMode::Nearest,
        true,
    )
    .unwrap();
    assert_eq!(p2.sampling, ProfileSampling::FixedSamples(512));
    assert_eq!(p2.resample, ResampleMode::Nearest);

    assert!(parse_profile_params("samples=1", ResampleMode::Nearest, false).is_err());
    assert!(parse_profile_params("samples=5000", ResampleMode::Nearest, false).is_err());
    assert!(parse_profile_params("step_m=0", ResampleMode::Nearest, false).is_err());
    assert!(parse_profile_params("samples=64&step_m=100", ResampleMode::Nearest, false).is_err());
    assert!(parse_profile_params("mode=native&samples=64", ResampleMode::Nearest, false).is_err());
    assert!(parse_profile_params("mode=bogus", ResampleMode::Nearest, false).is_err());
}

#[test]
fn parse_pixel_selection_matches_canonical_fromstr() {
    for raw in [
        "first",
        "highest",
        "Highest",
        "lowest",
        "mean",
        "median",
        "stdev",
        "std",
        "STD",
        "StDev",
        "count",
        "LastBandLow",
        "LASTBANDHIGH",
        "p10",
        "p25",
        "p50",
        "percentile_25",
        "PERCENTILE_50",
        "iqr",
        "IQR",
        "medoid",
        "MEDOID",
        "quality_high",
        "qualityhigh",
        "quality_low",
        "qualitylow",
        "sum",
        "",
        "stddev",
        "p0",
        "p100",
    ] {
        assert_eq!(
            parse_pixel_selection(raw),
            raw.parse::<Selection>().ok(),
            "pixel_selection '{raw}'"
        );
    }
}

#[test]
fn project_bounds_to_crs_preserves_exact_native_bounds_and_avoids_wgs84_inflation() {
    use cogzilla_tiler::CrsModel;

    let cases: &[(u16, [f64; 4], u16)] = &[
        // EPSG:3035 (ETRS89-LAEA Europe) -> also test reprojection to UTM 32N
        (
            3035,
            [4_000_000.0, 2_800_000.0, 4_100_000.0, 2_900_000.0],
            32632,
        ),
        // EPSG:2193 (NZGD2000 / NZTM2000) -> also test reprojection to UTM 60S
        (
            2193,
            [1_700_000.0, 5_400_000.0, 1_800_000.0, 5_500_000.0],
            32760,
        ),
        // EPSG:26711 (NAD27 / UTM zone 11N) -> also test reprojection to WGS84 UTM 11N
        (
            26711,
            [400_000.0, 3_700_000.0, 500_000.0, 3_800_000.0],
            32611,
        ),
    ];

    for &(native_epsg, native_bounds, other_epsg) in cases {
        let native_crs = CrsModel::from_epsg(u32::from(native_epsg)).unwrap();
        let wgs84_bounds = native_crs
            .transformer_to(&cogzilla_proj::CrsModel::WGS84)
            .bounds(cogzilla_proj::Bounds::from_array(native_bounds))
            .ok()
            .map(cogzilla_proj::Bounds::to_array)
            .unwrap();

        // 1. Requesting the dataset's native CRS returns exact native bounds (0.0 excess).
        let exact = project_bounds_to_crs(
            wgs84_bounds,
            Some((&native_crs, Some(native_epsg), native_bounds)),
            &native_crs,
            native_epsg,
        )
        .unwrap();
        assert_eq!(
            exact, native_bounds,
            "EPSG:{native_epsg} native bounds must be exact"
        );

        // Confirm the old WGS84-roundtrip path actually inflated the bounds.
        let roundtrip =
            cogzilla_tiler::geo::reproject_wgs84_bounds(wgs84_bounds, &native_crs).unwrap();
        let roundtrip_excess =
            (roundtrip[2] - roundtrip[0]) - (native_bounds[2] - native_bounds[0]);
        assert!(
            roundtrip_excess > 1.0,
            "expected WGS84 roundtrip to inflate EPSG:{native_epsg} width, got excess {roundtrip_excess}"
        );

        // 2. User-defined CRS (native_epsg == None) matching by CrsModel equality also returns exact bounds.
        let exact_no_epsg = project_bounds_to_crs(
            wgs84_bounds,
            Some((&native_crs, None, native_bounds)),
            &native_crs,
            native_epsg,
        )
        .unwrap();
        assert_eq!(exact_no_epsg, native_bounds);

        // 3. Requesting another projected CRS transforms the native footprint directly.
        let other_crs = CrsModel::from_epsg(u32::from(other_epsg)).unwrap();
        let direct = project_bounds_to_crs(
            wgs84_bounds,
            Some((&native_crs, Some(native_epsg), native_bounds)),
            &other_crs,
            other_epsg,
        )
        .unwrap();
        let expected = native_crs
            .transformer_to(&other_crs)
            .bounds(cogzilla_proj::Bounds::from_array(native_bounds))
            .ok()
            .map(cogzilla_proj::Bounds::to_array)
            .unwrap();
        assert_eq!(
            direct, expected,
            "EPSG:{native_epsg} -> EPSG:{other_epsg} must match direct transform_bbox"
        );

        // WebMercator also transforms directly from native footprint.
        let merc = project_bounds_to_crs(
            wgs84_bounds,
            Some((&native_crs, Some(native_epsg), native_bounds)),
            &CrsModel::WEB_MERCATOR,
            3857,
        )
        .unwrap();
        assert_eq!(
            merc,
            native_crs
                .transformer_to(&CrsModel::WEB_MERCATOR)
                .bounds(cogzilla_proj::Bounds::from_array(native_bounds))
                .ok()
                .map(cogzilla_proj::Bounds::to_array)
                .unwrap()
        );

        // 4. Requesting WGS84 (EPSG:4326) returns the WGS84 bounds cleanly.
        let as_wgs84 = project_bounds_to_crs(
            wgs84_bounds,
            Some((&native_crs, Some(native_epsg), native_bounds)),
            &CrsModel::WGS84,
            4326,
        )
        .unwrap();
        assert_eq!(as_wgs84, wgs84_bounds);

        // 5. apply_info_bounds_crs_with_native updates both `bounds` and `crs` URI.
        let mut info = serde_json::json!({ "bounds": wgs84_bounds });
        apply_info_bounds_crs_with_native(
            &mut info,
            wgs84_bounds,
            Some((&native_crs, Some(native_epsg), native_bounds)),
            Some(&(native_crs.clone(), native_epsg)),
        )
        .unwrap();
        assert_eq!(info["bounds"], serde_json::json!(native_bounds));
        assert_eq!(
            info["crs"],
            serde_json::json!(format!(
                "http://www.opengis.net/def/crs/EPSG/0/{native_epsg}"
            ))
        );
    }
}

#[test]
fn filter_tile_queries_drop_tile_matrix_set_id_in_any_case_3110() {
    let query = "url=a&TileMatrixSetId=WorldCRS84Quad&tilesize=256&tilematrixsetid=x\
                 &TILEMATRIXSETID&TileMatrix%53etId=y";
    assert_eq!(
        super::filter_tile_template_query(query),
        "url=a&tilesize=256"
    );
    assert_eq!(super::filter_tile_query(query, &[]), "url=a&tilesize=256");
}
