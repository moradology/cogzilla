use super::*;
use cogzilla_raster::{ComplexMode, CurvatureKind, OpennessKind};

#[test]
fn helper_primitives_validate_booleans_bands_and_ranges() {
    let mut errs: Vec<String> = Vec::new();
    let mut bad = |m: &str| errs.push(m.to_string());

    let mut flag = false;
    set_bool(&mut flag, "%20true%20", &mut bad);
    assert!(flag);
    set_bool(&mut flag, "0", &mut bad);
    assert!(!flag);
    set_bool(&mut flag, "notabool", &mut bad);
    assert!(!flag);
    assert_eq!(errs, vec!["expected boolean"]);

    errs.clear();
    let mut opt_flag = None;
    set_opt_bool(&mut opt_flag, "yes", &mut &mut |m: &str| {
        errs.push(m.to_string())
    });
    assert_eq!(opt_flag, Some(true));
    set_opt_bool(&mut opt_flag, "invalid", &mut |m: &str| {
        errs.push(m.to_string())
    });
    assert_eq!(opt_flag, Some(true));
    assert_eq!(errs, vec!["expected boolean"]);

    let mut map = Vec::new();
    push_bidx_entry(&mut map, "red", &[1, 2]);
    push_bidx_entry(&mut map, "nir", &[3]);
    push_bidx_entry(&mut map, "red", &[4]);
    assert_eq!(
        map,
        vec![
            ("red".to_string(), vec![1, 2, 4]),
            ("nir".to_string(), vec![3])
        ]
    );

    errs.clear();
    let bands = parse_pos_u16s("1, 0, 3, abc, -1, 65535", "bad band", &mut |m| {
        errs.push(m.to_string())
    });
    assert_eq!(bands, vec![1, 3, 65535]);
    assert_eq!(errs, vec!["bad band", "bad band", "bad band"]);

    assert_eq!(parse_f32_fin("1.5"), Some(1.5));
    assert_eq!(parse_f32_fin("NaN"), None);
    assert_eq!(parse_f32_fin("inf"), None);
    assert_eq!(parse_f32_fin("-inf"), None);
    assert_eq!(parse_f32_fin("nope"), None);

    errs.clear();
    assert_eq!(
        parse_f32_range("0.0", 0.0, 10.0, "oob", &mut |m| errs.push(m.to_string())),
        Some(0.0)
    );
    assert_eq!(
        parse_f32_range("10.0", 0.0, 10.0, "oob", &mut |m| errs.push(m.to_string())),
        Some(10.0)
    );
    assert_eq!(
        parse_f32_range("-0.1", 0.0, 10.0, "oob", &mut |m| errs.push(m.to_string())),
        None
    );
    assert_eq!(
        parse_f32_range("NaN", 0.0, 10.0, "oob", &mut |m| errs.push(m.to_string())),
        None
    );
    assert_eq!(errs, vec!["oob", "oob"]);

    errs.clear();
    assert_eq!(
        parse_u8_range("1", 1, 64, "bad u8", &mut |m| errs.push(m.to_string())),
        Some(1)
    );
    assert_eq!(
        parse_u8_range("64", 1, 64, "bad u8", &mut |m| errs.push(m.to_string())),
        Some(64)
    );
    assert_eq!(
        parse_u8_range("0", 1, 64, "bad u8", &mut |m| errs.push(m.to_string())),
        None
    );
    assert_eq!(
        parse_u8_range("65", 1, 64, "bad u8", &mut |m| errs.push(m.to_string())),
        None
    );
    assert_eq!(
        parse_u8_range("1.5", 1, 64, "bad u8", &mut |m| errs.push(m.to_string())),
        None
    );
    assert_eq!(errs, vec!["bad u8", "bad u8", "bad u8"]);
}

#[test]
fn empty_none_and_malformed_query_fragments_preserve_defaults() {
    let none_pq = parse_query(None);
    assert!(none_pq.urls.is_empty());
    assert!(none_pq.keys.is_empty());
    assert!(none_pq.errors.is_empty());
    assert_eq!(none_pq.tile_size, 256);
    assert_eq!(none_pq.image_max_size(), 1024);
    assert_eq!(none_pq.resample, ResampleMode::Nearest);
    assert_eq!(none_pq.colormap, ColormapName::Grayscale);

    let pq = parse_query(Some(
        "&&bare_flag&%75rl=https%3A%2F%2Fexample.com%2Fa%20b.tif&&url=s3%3A%2F%2Fbucket%2Fc.tif&URL=ignored.tif&trailing",
    ));
    assert!(pq.errors.is_empty(), "unexpected errors: {:?}", pq.errors);
    assert_eq!(
        pq.urls,
        vec!["https://example.com/a b.tif", "s3://bucket/c.tif"]
    );
    assert_eq!(pq.keys, vec!["bare_flag", "url", "url", "URL", "trailing"]);
}

#[test]
fn assets_comma_and_pipe_options_preserve_plus_and_merge_bidx() {
    let pq = parse_query(Some(concat!(
        "assets=red,,nir",
        "&assets=visual%7Cbidx=1,2%7Cexpression=b1+b2%7Cvariable=temp%7Cgroup=%20grp%20%7Csel=time=2024-01-01,level=500",
        "&assets=visual%7Cindexes=3",
        "&assets=%7Cbidx=1",
    )));
    assert!(pq.errors.is_empty(), "unexpected errors: {:?}", pq.errors);
    assert_eq!(pq.assets, vec!["red", "nir", "visual", "visual"]);
    assert_eq!(pq.asset_entries.len(), 4);
    assert!(pq.asset_entries.iter().all(|e| e.listed));

    let vis = &pq.asset_entries[2];
    assert_eq!(vis.name, "visual");
    assert_eq!(vis.bands, Some(vec![1, 2]));
    // percent_decode_opts(..., false) must keep literal '+' inside asset expressions.
    assert_eq!(vis.expression.as_deref(), Some("b1+b2"));
    assert_eq!(vis.variable.as_deref(), Some("temp"));
    assert_eq!(vis.group.as_deref(), Some("grp"));
    assert_eq!(vis.sel, vec!["time=2024-01-01", "level=500"]);

    assert_eq!(
        pq.asset_exprs,
        vec![("visual".to_string(), "b1+b2".to_string())]
    );
    // Repeated pipe entries for the same asset merge band indices via push_bidx_entry.
    assert_eq!(pq.asset_bidx, vec![("visual".to_string(), vec![1, 2, 3])]);
}

#[test]
fn assets_pipe_invalid_options_record_typed_errors() {
    let pq = parse_query(Some(
        "assets=a|bidx=0,bad&assets=b|variable=%20&assets=c|sel=%20",
    ));
    assert_eq!(pq.errors.len(), 4, "errors: {:?}", pq.errors);
    assert_eq!(pq.errors[0].kind, QueryErrorKind::InvalidAssetBidx);
    assert_eq!(pq.errors[1].kind, QueryErrorKind::InvalidAssetBidx);
    assert_eq!(pq.errors[2].kind, QueryErrorKind::InvalidValue);
    assert!(pq.errors[2].message.contains("|variable="));
    assert_eq!(pq.errors[3].kind, QueryErrorKind::InvalidValue);
    assert!(pq.errors[3].message.contains("|sel="));
    // Empty parsed bands vector becomes None on AssetEntry.bands.
    assert_eq!(pq.asset_entries[0].bands, None);
}

#[test]
fn asset_bidx_adds_unlisted_asset_merges_existing_and_rejects_malformed() {
    let pq = parse_query(Some(
        "assets=red&asset_bidx=red%7C1,2&asset_bidx=blue%7C3&asset_bidx=blue%7C4&asset_bidx=%7C1",
    ));
    assert!(pq.errors.is_empty(), "unexpected errors: {:?}", pq.errors);
    assert_eq!(pq.assets, vec!["red", "blue"]);
    assert!(pq.asset_entries[0].listed);
    assert!(!pq.asset_entries[1].listed);
    assert_eq!(
        pq.asset_bidx_by_name,
        vec![
            ("red".to_string(), vec![1, 2]),
            ("blue".to_string(), vec![3, 4])
        ]
    );
    assert_eq!(pq.asset_bidx, pq.asset_bidx_by_name);

    let bad_pq = parse_query(Some("asset_bidx=red&asset_bidx=red|0,nope"));
    assert_eq!(bad_pq.errors.len(), 3, "errors: {:?}", bad_pq.errors);
    assert!(
        bad_pq.errors[0]
            .message
            .contains("expected asset_bidx=name|1,2,3")
    );
    assert!(
        bad_pq.errors[1]
            .message
            .contains("positive integer band indices")
    );
}

#[test]
fn format_aliases_booleans_and_bbox_parsing_and_errors() {
    assert_eq!(
        parse_query(Some("format=%20GeoTIFF%20"))
            .format_param
            .as_deref(),
        Some("tif")
    );
    assert_eq!(
        parse_query(Some("f=RAW_F32")).format_param.as_deref(),
        Some("f32")
    );
    assert_eq!(
        parse_query(Some("f=PNG")).format_param.as_deref(),
        Some("png")
    );

    let bools = parse_query(Some(
        "asset_as_band=1&multidirectional=yes&normalize=true&cast_shadows=on",
    ));
    assert!(bools.errors.is_empty());
    assert!(
        bools.asset_as_band && bools.multidirectional && bools.dem_normalize && bools.cast_shadows
    );

    let bad_bools = parse_query(Some(
        "asset_as_band=nope&multidirectional=2&normalize=maybe&cast_shadows=x",
    ));
    assert_eq!(bad_bools.errors.len(), 4);

    let ok_bbox = parse_query(Some("bbox=-10.5%2C20.0%2C10.5%2C40.0"));
    assert!(ok_bbox.errors.is_empty());
    assert_eq!(ok_bbox.bbox_param, Some([-10.5, 20.0, 10.5, 40.0]));

    for bad_qs in [
        "bbox=1,2,3",
        "bbox=1,2,3,4,5",
        "bbox=a,b,c,d",
        "bbox=0,0,NaN,1",
    ] {
        let p = parse_query(Some(bad_qs));
        assert_eq!(p.bbox_param, None, "{bad_qs}");
        assert!(!p.errors.is_empty(), "expected error for {bad_qs}");
    }
}

#[test]
fn algorithm_params_json_object_populates_all_fields_and_handles_malformed() {
    let params_json = serde_json::json!({
        "azimuth": 45.0,
        "angle": 120.0,
        "zfactor": 0.0,
        "threshold": 0.75,
        "output_dtype": "Float32",
        "increment": 25.0,
        "thickness": 3,
        "minz": -10.5,
        "maxz": 250.5,
        "buffer": 4.0,
        "blend_intensity": 1.8,
        "multidirectional": true,
        "window": 7,
        "enl": 4.5,
        "to_db": false,
        "kind": "positive",
        "radius": 5,
        "radius_m": 250.0,
        "normalize": true,
        "directions": 16,
        "penumbra_deg": 2.5,
        "cast_shadows": true,
        "ambient_svf": 0.4,
        "shadow_radius": 24,
        "nodata_height": -50.0
    })
    .to_string();
    let mut pq = new_parsed_query();
    let mut errs = Vec::new();
    let serde_json::Value::Object(obj) = serde_json::from_str(&params_json).unwrap() else {
        unreachable!()
    };
    apply_algorithm_params_obj(&mut pq, obj, &mut |m| errs.push(m.to_string()));
    assert!(errs.is_empty(), "unexpected errors: {errs:?}");
    assert_eq!(pq.azimuth, 315.0);
    assert_eq!(pq.azimuth_param, Some(45.0));
    assert_eq!(pq.altitude, Some(90.0));
    assert_eq!(pq.z_factor, 1e-6);
    assert_eq!(pq.threshold, 0.75);
    assert_eq!(pq.cast_dtype.as_deref(), Some("float32"));
    assert_eq!(pq.contour_increment, 25.0);
    assert_eq!(pq.contour_increment_f64, Some(25.0));
    assert_eq!(pq.contour_thickness, 3);
    assert_eq!(pq.contour_minz_f64, Some(-10.5));
    assert_eq!(pq.contour_maxz_f64, Some(250.5));
    assert_eq!(pq.alg_buffer, Some(4.0));
    assert_eq!(pq.blend_intensity, 1.0);
    assert!(pq.multidirectional);
    assert_eq!(pq.speckle_window, 7);
    assert_eq!(pq.speckle_looks, 4.5);
    assert!(!pq.speckle_to_db);
    assert_eq!(pq.openness_kind, OpennessKind::Positive);
    assert_eq!(pq.radius, Some(5));
    assert_eq!(pq.tpi_radius_m, Some(250.0));
    assert!(pq.dem_normalize);
    assert_eq!(pq.directions, 16);
    assert_eq!(pq.penumbra_deg, 2.5);
    assert!(pq.cast_shadows);
    assert_eq!(pq.ambient_svf, 0.4);
    assert_eq!(pq.shadow_radius, 24);
    assert_eq!(pq.nodata_height, Some(-50.0));
    assert!(pq.algorithm_params.is_some());

    // Non-string output_dtype records an error.
    let bad_dtype = parse_query(Some(
        "algorithm=cast&algorithm_params=%7B%22output_dtype%22%3A123%7D",
    ));
    assert!(
        bad_dtype
            .errors
            .iter()
            .any(|e| e.message.contains("output_dtype must be a string"))
    );

    // Non-object JSON sets algorithm_error when algorithm is present, cleared when absent.
    let non_obj_with_alg = parse_query(Some("algorithm=hillshade&algorithm_params=%5B1%2C2%5D"));
    assert_eq!(
        non_obj_with_alg.algorithm_error.as_deref(),
        Some("algorithm_params should be a JSON object")
    );
    let non_obj_no_alg = parse_query(Some("algorithm_params=%5B1%2C2%5D"));
    assert_eq!(non_obj_no_alg.algorithm_error, None);

    // Unparseable JSON is captured in algorithm_params_unread.
    let unread = parse_query(Some("algorithm_params=%7Bnot-json"));
    assert_eq!(unread.algorithm_params_unread.as_deref(), Some("{not-json"));

    // Repeated algorithm_params uses only the effective (last) occurrence at its position.
    let dup_non_obj = parse_query(Some(
        "algorithm=hillshade&algorithm_params={}&algorithm_params=[]",
    ));
    assert_eq!(
        dup_non_obj.algorithm_error.as_deref(),
        Some("algorithm_params should be a JSON object")
    );
    assert!(dup_non_obj.algorithm_params.is_none());
    assert!(dup_non_obj.algorithm_params_unread.is_none());

    let dup_reset = parse_query(Some(
        "algorithm_params=%7B%22azimuth%22%3A180%7D&algorithm_params={}",
    ));
    assert_eq!(
        dup_reset.azimuth,
        cogzilla_tiler::algorithms::DemParams::default().azimuth
    );
    assert_eq!(dup_reset.azimuth_param, None);
    assert_eq!(dup_reset.algorithm_params, Some(serde_json::Map::new()));

    let ordered = parse_query(Some(
        "azimuth=120&algorithm_params=%7B%22azimuth%22%3A180%7D&algorithm_params={}",
    ));
    assert_eq!(ordered.azimuth, 120.0);
    assert_eq!(ordered.azimuth_param, None);
}

#[test]
fn top_level_dem_sar_contour_and_bidx_params_validate_and_clamp() {
    let pq = parse_query(Some(concat!(
        "azimuth=120&altitude=-150&z_factor=-2&blend_intensity=5",
        "&kind=profile&radius=10&radius_m=500&directions=8&shadow_radius=16",
        "&penumbra_deg=1.5&ambient_svf=0.25&complex_mode=db",
        "&increment=12.5&minz=-5&maxz=100&bidx=1,2&indexes=3",
    )));
    assert!(pq.errors.is_empty(), "unexpected errors: {:?}", pq.errors);
    assert_eq!(pq.azimuth, 120.0);
    assert_eq!(pq.azimuth_param, None);
    assert_eq!(pq.altitude, Some(-90.0));
    assert_eq!(pq.z_factor, 1e-6);
    assert_eq!(pq.blend_intensity, 1.0);
    assert_eq!(pq.curvature_kind, CurvatureKind::Profile);
    assert_eq!(pq.radius, Some(10));
    assert_eq!(pq.tpi_radius_m, Some(500.0));
    assert_eq!(pq.directions, 8);
    assert_eq!(pq.shadow_radius, 16);
    assert_eq!(pq.penumbra_deg, 1.5);
    assert_eq!(pq.ambient_svf, 0.25);
    assert_eq!(pq.complex_mode, Some(ComplexMode::Db));
    assert_eq!(pq.complex_mode_error, None);
    assert_eq!(pq.contour_increment_f64, Some(12.5));
    assert_eq!(pq.contour_minz_f64, Some(-5.0));
    assert_eq!(pq.contour_maxz_f64, Some(100.0));
    assert_eq!(pq.bidx, vec![1, 2, 3]);

    // Openness kind also parses through top-level `kind=`.
    let open_pq = parse_query(Some("kind=negative"));
    assert!(open_pq.errors.is_empty());
    assert_eq!(open_pq.openness_kind, OpennessKind::Negative);

    // Invalid values across each top-level parameter record errors.
    let bad = parse_query(Some(concat!(
        "azimuth=NaN&angle_altitude=inf&zfactor=abc&blend_intensity=NaN",
        "&kind=bogus&radius=0&radius_m=0&directions=2&shadow_radius=4",
        "&penumbra_deg=11&ambient_svf=1.5&complex_mode=bogus",
        "&increment=0&minz=inf&maxz=NaN&bidx=0,xyz",
    )));
    assert_eq!(bad.errors.len(), 17, "errors: {:?}", bad.errors);
    assert!(
        bad.complex_mode_error
            .as_deref()
            .is_some_and(|m| m.contains("unsupported complex_mode"))
    );
    assert!(bad.errors.iter().any(|e| e.message.contains("1-based")));
    assert!(
        bad.errors
            .iter()
            .any(|e| e.message.contains("expected band numbers"))
    );
}

#[test]
fn post_parse_colormap_precedence_and_algorithm_radius_range_check() {
    // colormap_name always clears custom_colormap_json regardless of parameter order.
    let cm = parse_query(Some(
        "colormap_name=viridis&colormap=plasma&colormap=%7B%220%22%3A%5B0%2C0%2C0%2C255%5D%7D",
    ));
    assert!(cm.errors.is_empty());
    assert!(cm.colormap_name_set && cm.colormap == ColormapName::Viridis);
    assert!(cm.custom_colormap_json.is_none());

    // Top-level radius valid in 1..=64 but outside a specific algorithm's narrower range
    // triggers the post-parse algorithm_error check.
    if let Some(def) = cogzilla_tiler::algorithms::lookup_algorithm("tpi")
        && let Some(pdef) = def.params.iter().find(|p| p.name == "radius")
        && pdef.max < 64.0
    {
        let over = (pdef.max as u8) + 1;
        let pq = parse_query(Some(&format!("algorithm=tpi&radius={over}")));
        assert!(
            pq.algorithm_error
                .as_deref()
                .is_some_and(|m| m.contains("out of range")),
            "expected radius out-of-range error, got {:?}",
            pq.algorithm_error
        );
    }
}

#[test]
fn statistics_and_tile_algorithm_params_agree() {
    use cogzilla_tiler::pgstac_ops::BandAlgorithm;
    use serde_json::json;

    for (params, altitude, z) in [
        (json!({"angle_altitude": "21", "z_factor": 3}), 21.0, 3.0),
        (
            json!({"altitude": 35, "angle_altitude": 21, "zfactor": 4}),
            35.0,
            4.0,
        ),
    ] {
        let name = "multidirectional_hillshade";
        let pq = parse_query(Some(&format!("algorithm_params={params}&algorithm={name}")));
        assert!(pq.algorithm_error.is_none());
        assert_eq!((pq.altitude, pq.z_factor), (Some(altitude), z));
        let stats = BandAlgorithm::from_checked_params(
            cogzilla_tiler::algorithms::lookup_algorithm(name).unwrap(),
            params.as_object().unwrap(),
        )
        .unwrap()
        .unwrap();
        assert!(
            matches!(stats, BandAlgorithm::MultidirectionalHillshade { altitude: a, z: v, .. }
            if a == f64::from(altitude) && v == f64::from(z))
        );
    }
    let pq = parse_query(Some(r#"algorithm=lee&algorithm_params={"enl":"6"}"#));
    assert_eq!(pq.speckle_looks, 6.0);
}
