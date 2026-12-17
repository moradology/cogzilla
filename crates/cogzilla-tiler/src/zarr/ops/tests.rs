use super::*;

fn default_render_spec_params<'a>() -> ZarrRenderSpecParams<'a> {
    ZarrRenderSpecParams {
        buffer: 0.0,
        algorithm: None,
        complex_mode: None,
        expression: None,
        custom_colormap_json: None,
        color_formula: None,
        has_rescale: false,
        is_percentile_rescale: false,
        colormap_type_linear: false,
        colormap_space: cogzilla_kernel::ColormapSpace::Srgb,
        cast_dtype: None,
        dem: DemParams::default(),
        threshold: 0.5,
        speckle_window: 5,
        speckle_looks: 1.0,
        speckle_to_db: false,
    }
}

#[test]
fn build_zarr_render_spec_validates_buffers_and_complex_mode() {
    let ok = build_zarr_render_spec(default_render_spec_params()).expect("default valid");
    assert!(ok.expr.is_none());
    assert!(ok.alg.is_none());
    assert!(ok.custom_cmap.is_none());
    assert!(ok.color_formula.is_none());

    // Boundary buffer values are accepted.
    let mut p = default_render_spec_params();
    p.buffer = 256.0;
    assert!(build_zarr_render_spec(p).is_ok());

    // #3355: Zarr cast preserves explicit output_dtype and inline JSON colormaps honor colormap_space.
    let mut p_cast = default_render_spec_params();
    p_cast.algorithm = Some("cast");
    p_cast.cast_dtype = Some("int16");
    let spec_cast = build_zarr_render_spec(p_cast).expect("int16 cast");
    assert!(matches!(
        spec_cast.alg,
        Some(ZarrAlg::Cast {
            target: cogzilla_raster::SampleType::Int16
        })
    ));
    let mut p_bad_cast = default_render_spec_params();
    p_bad_cast.algorithm = Some("cast");
    p_bad_cast.cast_dtype = Some("not_a_dtype");
    assert!(build_zarr_render_spec(p_bad_cast).is_err());

    let mut p_srgb = default_render_spec_params();
    p_srgb.custom_colormap_json = Some(r#"{"0":[255,0,0,255],"255":[0,255,0,255]}"#);
    p_srgb.colormap_type_linear = true;
    p_srgb.colormap_space = cogzilla_kernel::ColormapSpace::Srgb;
    let cmap_srgb = build_zarr_render_spec(p_srgb).unwrap().custom_cmap.unwrap();

    let mut p_oklab = default_render_spec_params();
    p_oklab.custom_colormap_json = Some(r#"{"0":[255,0,0,255],"255":[0,255,0,255]}"#);
    p_oklab.colormap_type_linear = true;
    p_oklab.colormap_space = cogzilla_kernel::ColormapSpace::Oklab;
    let cmap_oklab = build_zarr_render_spec(p_oklab)
        .unwrap()
        .custom_cmap
        .unwrap();
    // OKLab midpoint between pure red and pure green must match the registered OKLab equivalent.
    let registered_oklab = cmap_srgb
        .clone()
        .with_space(cogzilla_kernel::ColormapSpace::Oklab);
    assert_ne!(
        cmap_srgb.color(128.0, 0.0, 255.0),
        cmap_oklab.color(128.0, 0.0, 255.0)
    );
    assert_eq!(
        cmap_oklab.color(128.0, 0.0, 255.0),
        registered_oklab.color(128.0, 0.0, 255.0)
    );

    for bad_buf in [-0.1_f32, 0.25, 256.1, f32::NAN, f32::INFINITY] {
        let mut p = default_render_spec_params();
        p.buffer = bad_buf;
        let err = build_zarr_render_spec(p).unwrap_err().to_string();
        assert!(err.contains("out of range"), "unexpected err: {err}");
    }

    let mut p = default_render_spec_params();
    p.complex_mode = Some(ComplexMode::Coherence);
    assert!(
        build_zarr_render_spec(p)
            .unwrap_err()
            .to_string()
            .contains("requires 2 bands")
    );

    let mut p = default_render_spec_params();
    p.complex_mode = Some(ComplexMode::Amplitude);
    assert!(build_zarr_render_spec(p).is_ok());
}

#[test]
fn build_zarr_render_spec_handles_algorithms_expressions_cmap_and_formula() {
    // DEM + percentile rescale rejected (including shaded_relief).
    for dem_alg in ["hillshade", "terrarium", "shaded_relief"] {
        let mut p = default_render_spec_params();
        p.algorithm = Some(dem_alg);
        p.is_percentile_rescale = true;
        let err = build_zarr_render_spec(p).unwrap_err();
        assert!(
            matches!(err, ZarrError::InvalidSelection { ref detail } if detail.contains("percentile rescale")),
            "unexpected err for {dem_alg}: {err}"
        );
    }

    // DEM without percentile rescale succeeds.
    let mut p = default_render_spec_params();
    p.algorithm = Some("hillshade");
    let spec = build_zarr_render_spec(p).expect("hillshade ok");
    assert!(spec.alg.is_some());

    // Spatial expression + speckle filter rejected.
    let mut p = default_render_spec_params();
    p.expression = Some("focal_mean(b1, 1)");
    p.algorithm = Some("lee");
    let err = build_zarr_render_spec(p).unwrap_err().to_string();
    assert!(err.contains("speckle filtering"), "unexpected err: {err}");

    // Valid custom colormap and color formula.
    let mut p = default_render_spec_params();
    p.expression = Some("b1 * 2.0 + 1.0");
    p.custom_colormap_json = Some(r#"{"0":[0,0,0,255],"255":[255,255,255,255]}"#);
    p.color_formula = Some("Gamma RGB 1.5");
    let spec = build_zarr_render_spec(p).expect("valid full spec");
    assert!(spec.expr.is_some());
    assert!(spec.custom_cmap.is_some());
    assert!(spec.color_formula.is_some());

    // Empty custom colormap JSON (`{}` / `[]`) means no colormap (TiTiler parity).
    for empty in ["{}", "[]"] {
        let mut p = default_render_spec_params();
        p.custom_colormap_json = Some(empty);
        let spec = build_zarr_render_spec(p).expect("empty colormap should be treated as None");
        assert!(spec.custom_cmap.is_none(), "expected None for {empty}");
    }

    // Invalid custom colormap JSON rejected.
    let mut p = default_render_spec_params();
    p.custom_colormap_json = Some("not json");
    assert!(
        build_zarr_render_spec(p)
            .unwrap_err()
            .to_string()
            .contains("invalid colormap JSON")
    );

    let mut p = default_render_spec_params();
    p.custom_colormap_json = Some(r#"{"a":"zz"}"#);
    assert!(
        build_zarr_render_spec(p)
            .unwrap_err()
            .to_string()
            .contains("invalid colormap JSON")
    );

    // Invalid color formula rejected.
    let mut p = default_render_spec_params();
    p.color_formula = Some("NotARealOp RGB 1.0");
    assert!(
        build_zarr_render_spec(p)
            .unwrap_err()
            .to_string()
            .contains("invalid color_formula")
    );
}

#[test]
fn validate_point_query_spec_rejects_vector_alg_and_spatial_expr() {
    let plain = build_zarr_render_spec(default_render_spec_params()).unwrap();
    assert!(validate_point_query_spec(&plain).is_ok());

    let vec_spec = ZarrRenderSpec {
        expr: None,
        alg: Some(ZarrAlg::Vector("isobands")),
        custom_cmap: None,
        color_formula: None,
    };
    let err = validate_point_query_spec(&vec_spec)
        .unwrap_err()
        .to_string();
    assert!(err.contains("vector outputs"), "unexpected err: {err}");

    let mut p = default_render_spec_params();
    p.expression = Some("focal_mean(b1, 1)");
    let spatial_spec = build_zarr_render_spec(p).unwrap();
    let err = validate_point_query_spec(&spatial_spec)
        .unwrap_err()
        .to_string();
    assert!(err.contains("2D neighborhood"), "unexpected err: {err}");
}

#[test]
fn compile_zarr_pointwise_expressions_and_max_band() {
    assert!(
        compile_zarr_pointwise_expressions("   ;  ", 1)
            .unwrap_err()
            .to_string()
            .contains("empty expression")
    );

    let too_many = (0..17).map(|_| "b1").collect::<Vec<_>>().join(";");
    assert!(
        compile_zarr_pointwise_expressions(&too_many, 1)
            .unwrap_err()
            .to_string()
            .contains("max 16")
    );

    assert!(
        compile_zarr_pointwise_expressions("focal_mean(b1, 1)", 1)
            .unwrap_err()
            .to_string()
            .contains("2D neighborhood")
    );

    // Singular vs plural band error messages.
    let err1 = compile_zarr_pointwise_expressions("b2 + 1", 1)
        .unwrap_err()
        .to_string();
    assert!(err1.contains("only has 1 band") && !err1.contains("1 bands"));

    let err2 = compile_zarr_pointwise_expressions("b3", 2)
        .unwrap_err()
        .to_string();
    assert!(err2.contains("only has 2 bands"));

    let compiled = compile_zarr_pointwise_expressions("b1 + 1; b2 - b1", 2).unwrap();
    assert_eq!(compiled.len(), 2);
    assert_eq!(compiled[0].0, "b1 + 1");
    assert_eq!(compiled[1].0, "b2 - b1");

    assert_eq!(zarr_expression_max_band("b1 + b3; b2 * 2"), 3);
    assert_eq!(zarr_expression_max_band("42.0"), 1);
    assert_eq!(zarr_expression_max_band("???invalid"), 1);
}

#[test]
fn eval_zarr_expr_plane_and_scalar_f64() {
    // Band expression: b1 + 2 * b2
    let progs = compile_zarr_pointwise_expressions("b1 + 2.0 * b2; 99.0; b1 / b2", 2).unwrap();
    let b1 = vec![1.0_f32, f32::NAN, 10.0, f32::NAN];
    let b2 = vec![3.0_f32, f32::NAN, 0.0, 5.0];

    let r0 = eval_zarr_expr_plane(&progs[0].1, &[b1.clone(), b2.clone()], 4);
    assert!((r0[0] - 7.0).abs() < 1e-5);
    assert!(r0[1].is_nan());
    assert!((r0[2] - 10.0).abs() < 1e-5);
    assert!(r0[3].is_nan());

    // Constant expression: finite wherever ANY input band is finite, NaN when all NaN.
    let r1 = eval_zarr_expr_plane(&progs[1].1, &[b1.clone(), b2.clone()], 4);
    assert!((r1[0] - 99.0).abs() < 1e-5);
    assert!(r1[1].is_nan());
    assert!((r1[2] - 99.0).abs() < 1e-5);
    assert!((r1[3] - 99.0).abs() < 1e-5);

    // Division by zero yields non-finite -> coerced to NaN.
    let r2 = eval_zarr_expr_plane(&progs[2].1, &[b1, b2], 4);
    assert!(r2[2].is_nan());

    // eval_scalar_plane_expr_f64 without expr vs with expr.
    let plain_spec = build_zarr_render_spec(default_render_spec_params()).unwrap();
    let out_plain = eval_scalar_plane_expr_f64(vec![1.5, f32::NAN, -2.0], &plain_spec);
    assert_eq!(out_plain[0], 1.5);
    assert!(out_plain[1].is_nan());
    assert_eq!(out_plain[2], -2.0);

    let mut p = default_render_spec_params();
    p.expression = Some("b1 * 3.0 + 1.0");
    let expr_spec = build_zarr_render_spec(p).unwrap();
    let out_expr = eval_scalar_plane_expr_f64(vec![2.0, f32::NAN, -1.0], &expr_spec);
    assert!((out_expr[0] - 7.0).abs() < 1e-5);
    assert!(out_expr[1].is_nan());
    assert!((out_expr[2] - (-2.0)).abs() < 1e-5);
}

#[test]
fn scalar_plane_expr_uses_only_available_bands() {
    for expr in ["42", "b2", "b1+b2"] {
        let prog = crate::ExprProgram::compile(expr).unwrap();
        let plane = vec![7., f32::NAN];
        let values = eval_zarr_expr_plane(&prog, std::slice::from_ref(&plane), 2);
        let spec = ZarrRenderSpec {
            expr: Some(prog),
            ..Default::default()
        };
        for result in [values, eval_scalar_plane_expr_f32(plane, &spec)] {
            if expr == "42" {
                assert_eq!(result[0], 42.);
            } else {
                assert!(result[0].is_nan());
            }
            assert!(result[1].is_nan());
        }
    }
}

#[test]
fn parse_lon_lat_pair_handles_valid_and_invalid_inputs() {
    assert_eq!(
        parse_lon_lat_pair(" 12.5 , -34.25 ", "lon,lat").unwrap(),
        (12.5, -34.25)
    );
    assert!(
        parse_lon_lat_pair("12.5", "lon,lat")
            .unwrap_err()
            .to_string()
            .contains("lon,lat")
    );
    assert!(
        parse_lon_lat_pair("abc,10", "lon,lat")
            .unwrap_err()
            .to_string()
            .contains("invalid coordinates")
    );
    assert!(
        parse_lon_lat_pair("NaN,10", "lon,lat")
            .unwrap_err()
            .to_string()
            .contains("finite")
    );
    assert!(
        parse_lon_lat_pair("10,inf", "lon,lat")
            .unwrap_err()
            .to_string()
            .contains("finite")
    );
}

#[test]
fn bbox_reprojection_roundtrip_antimeridian_and_polar_cases() {
    let geo = CrsModel::WGS84;
    let wm = CrsModel::from_epsg(3857).expect("EPSG:3857");

    // Identity shortcut for WGS84.
    let b = [-10.0, 20.0, 30.0, 50.0];
    assert_eq!(zarr_bbox_to_wgs84(b, &geo).unwrap(), b);
    assert_eq!(reproject_zarr_wgs84_bounds(b, &geo).unwrap(), b);

    // WGS84 -> WebMercator -> WGS84 roundtrip.
    let wm_b = reproject_bbox_between_crs(b, &geo, &wm).unwrap();
    let back = zarr_bbox_to_wgs84(wm_b, &wm).unwrap();
    for i in 0..4 {
        assert!(
            (back[i] - b[i]).abs() < 1e-4,
            "idx {i}: {} vs {}",
            back[i],
            b[i]
        );
    }

    // Antimeridian crossing in reproject_zarr_wgs84_bounds (e < w).
    let anti = reproject_zarr_wgs84_bounds([170.0, -10.0, -170.0, 10.0], &wm).unwrap();
    assert!(anti[0] < anti[2] && anti[1] < anti[3]);

    // TransverseMercator clamps latitudes beyond ±89.35 -> empty span errors.
    let tm = CrsModel::from_epsg(32633).expect("UTM 33N");
    assert!(reproject_zarr_wgs84_bounds([10.0, 89.5, 20.0, 89.9], &tm).is_err());

    // Polar stereographic containing the North Pole expands to full [-180, 180] and max_lat=90.
    let nps = CrsModel::from_epsg(3413).expect("NSIDC North Polar Stereographic");
    let pole_wgs =
        zarr_bbox_to_wgs84([-100_000.0, -100_000.0, 100_000.0, 100_000.0], &nps).unwrap();
    assert_eq!(pole_wgs[0], -180.0);
    assert_eq!(pole_wgs[2], 180.0);
    assert_eq!(pole_wgs[3], 90.0);
}

#[test]
fn resolve_zarr_bbox_request_parses_wraps_reprojects_and_rejects_bad() {
    let (crs, epsg, bounds) = resolve_zarr_bbox_request("10,20,30,40", None, None).unwrap();
    assert!(crs.is_wgs84_degrees());
    assert_eq!(epsg, 4326);
    assert_eq!(bounds, [10.0, 20.0, 30.0, 40.0]);

    // Geographic antimeridian wrap: minx > maxx adds 360 to maxx.
    let (_, _, wrapped) = resolve_zarr_bbox_request("170,-10,-170,10", Some(4326), None).unwrap();
    assert_eq!(wrapped, [170.0, -10.0, 190.0, 10.0]);

    // Reproject 4326 -> 3857.
    let (dst_crs, dst_epsg, wm_bounds) =
        resolve_zarr_bbox_request("0,0,10,10", Some(4326), Some(3857)).unwrap();
    assert!(dst_crs.is_web_mercator());
    assert_eq!(dst_epsg, 3857);
    assert!(wm_bounds[2] > 1_000_000.0 && wm_bounds[3] > 1_000_000.0);

    // Errors: wrong part count, NaN, reversed Y, non-geographic reversed X, unsupported EPSG.
    assert!(resolve_zarr_bbox_request("1,2,3", None, None).is_err());
    assert!(resolve_zarr_bbox_request("1,NaN,3,4", None, None).is_err());
    assert!(resolve_zarr_bbox_request("0,20,10,10", None, None).is_err());
    assert!(resolve_zarr_bbox_request("100,0,50,100", Some(3857), None).is_err());
    assert!(matches!(
        resolve_zarr_bbox_request("0,0,1,1", Some(1), None),
        Err(ZarrError::UnsupportedCrs { .. })
    ));
}

#[cfg(feature = "zonal")]
#[test]
fn resolve_zarr_contours_and_feature_bounds() {
    let geo = ZarrGeo {
        crs: cogzilla_zarr::ZarrCrs {
            model: CrsModel::WGS84,
            epsg: Some(4326),
            description: "EPSG:4326".into(),
        },
        grid: cogzilla_zarr::ZarrGrid::Regular(cogzilla_zarr::Affine2D {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 0.0,
            e: -1.0,
            f: 4.0,
        }),
        width: 4,
        height: 4,
        bounds: [0.0, 0.0, 4.0, 4.0],
        x_dim: "x".into(),
        y_dim: "y".into(),
        lon_0_360: false,
        lon_wrap_shift: 0,
    };

    // Default (no bbox_param) in matching WGS84 CRS returns geo.bounds directly.
    let (crs, epsg, b) = resolve_zarr_contours_bounds(&geo, None, None, None, None).unwrap();
    assert!(crs.is_wgs84_degrees());
    assert_eq!(epsg, 4326);
    assert_eq!(b, [0.0, 0.0, 4.0, 4.0]);

    // Default (no bbox_param) reprojected to 3857.
    let (crs3857, epsg3857, b3857) =
        resolve_zarr_contours_bounds(&geo, None, None, None, Some(3857)).unwrap();
    assert!(crs3857.is_web_mercator());
    assert_eq!(epsg3857, 3857);
    assert!(b3857[2] > 400_000.0);

    // Explicit bbox with antimeridian wrap in geographic CRS.
    let (_, _, wrapped) = resolve_zarr_contours_bounds(
        &geo,
        Some([175.0, -5.0, -175.0, 5.0]),
        None,
        Some(4326),
        Some(4326),
    )
    .unwrap();
    assert_eq!(wrapped, [175.0, -5.0, 185.0, 5.0]);

    // Explicit invalid bbox (miny >= maxy) rejected.
    assert!(
        resolve_zarr_contours_bounds(&geo, Some([0.0, 5.0, 2.0, 5.0]), None, None, None).is_err()
    );

    // Feature bounds resolution.
    let poly = json!({
        "type": "Polygon",
        "coordinates": [[[1.0, 2.0], [3.0, 2.0], [3.0, 4.0], [1.0, 4.0], [1.0, 2.0]]]
    });
    let (mask, wgs_bbox) = PolygonMask::from_geojson_in_crs(&poly, None).expect("mask");

    let (fcrs, fepsg, fb) =
        resolve_zarr_feature_bounds(&mask, wgs_bbox, Some(4326), Some(4326)).unwrap();
    assert!(fcrs.is_wgs84_degrees());
    assert_eq!(fepsg, 4326);
    assert_eq!(fb, mask.raw_bbox);

    let (fcrs_wm, fepsg_wm, fb_wm) =
        resolve_zarr_feature_bounds(&mask, wgs_bbox, None, Some(3857)).unwrap();
    assert!(fcrs_wm.is_web_mercator());
    assert_eq!(fepsg_wm, 3857);
    assert!(fb_wm[0] > 100_000.0 && fb_wm[2] > fb_wm[0]);
}

#[test]
fn wrap_feature_statistics_and_format_zarr_stats_json() {
    let stats = json!({ "b1": { "mean": 42.0 } });

    // Bare geometry gets wrapped in a Feature.
    let geom = json!({ "type": "Point", "coordinates": [1.0, 2.0] });
    let wrapped = wrap_feature_statistics(geom.clone(), stats.clone());
    assert_eq!(wrapped["type"], "Feature");
    assert_eq!(wrapped["geometry"], geom);
    assert_eq!(wrapped["properties"]["statistics"], stats);

    // Feature with existing properties preserves them.
    let feat = json!({
        "type": "Feature",
        "geometry": geom,
        "properties": { "name": "zone-a" }
    });
    let wrapped_feat = wrap_feature_statistics(feat, stats.clone());
    assert_eq!(wrapped_feat["properties"]["name"], "zone-a");
    assert_eq!(wrapped_feat["properties"]["statistics"], stats);

    // Feature with null properties initializes an object.
    let null_props = json!({
        "type": "Feature",
        "geometry": geom,
        "properties": null
    });
    let wrapped_null = wrap_feature_statistics(null_props, stats.clone());
    assert_eq!(wrapped_null["properties"]["statistics"], stats);

    // format_zarr_stats_json maps all fields.
    let cache_stats = ZarrCacheStats {
        stores_opened: 3,
        chunks_fetched: 11,
        chunk_holes: 2,
        bytes_decoded: 4096,
        cap_refusals: 1,
        hierarchy_cache_entries: 5,
        remote_chunk_cache_bytes: 8192,
        ..Default::default()
    };
    let j = format_zarr_stats_json(&cache_stats);
    assert_eq!(j["stores_opened"], 3);
    assert_eq!(j["chunks_fetched"], 11);
    assert_eq!(j["chunk_holes"], 2);
    assert_eq!(j["bytes_decoded"], 4096);
    assert_eq!(j["cap_refusals"], 1);
    assert_eq!(j["hierarchy_cache_entries"], 5);
    assert_eq!(j["remote_chunk_cache_bytes"], 8192);
}

#[cfg(not(target_arch = "wasm32"))]
#[tokio::test]
async fn resolve_zarr_profile_target_falls_back_or_selects_coarser_pyramid_level() {
    use crate::zarr::store_open::open_store_and_hierarchy_url;
    use cogzilla_io::MemoryByteStore;

    let mem = MemoryByteStore::new();
    let base = "mem://pyr_profile.zarr";
    let b = cogzilla_zarr::fixture::ZarrFixtureBuilder::v2()
        .consolidated(true)
        .group_attrs(json!({ "multiscales": { "layout": [{ "asset": "0" }, { "asset": "1" }] } }))
        .group("0", json!({}))
        .coord_f64(
            "0/x",
            &[0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5],
            json!({"_ARRAY_DIMENSIONS": ["x"], "standard_name": "longitude"}),
        )
        .coord_f64(
            "0/y",
            &[7.5, 6.5, 5.5, 4.5, 3.5, 2.5, 1.5, 0.5],
            json!({"_ARRAY_DIMENSIONS": ["y"], "standard_name": "latitude"}),
        )
        .coord_f64(
            "0/time",
            &[10., 20., 30.],
            json!({"_ARRAY_DIMENSIONS":["time"]}),
        )
        .array_meta(
            "0/cube",
            &[3, 8, 8],
            &[1, 8, 8],
            "<f4",
            &["time", "y", "x"],
            json!("NaN"),
            json!({}),
        )
        .array_meta(
            "0/dem",
            &[8, 8],
            &[8, 8],
            "<f4",
            &["y", "x"],
            json!("NaN"),
            json!({}),
        )
        .group("1", json!({}))
        .coord_f64(
            "1/x",
            &[1.0, 3.0, 5.0, 7.0],
            json!({"_ARRAY_DIMENSIONS": ["x"], "standard_name": "longitude"}),
        )
        .coord_f64(
            "1/y",
            &[7.0, 5.0, 3.0, 1.0],
            json!({"_ARRAY_DIMENSIONS": ["y"], "standard_name": "latitude"}),
        )
        .coord_f64(
            "1/time",
            &[10., 30., 40.],
            json!({"_ARRAY_DIMENSIONS":["time"]}),
        )
        .array_meta(
            "1/cube",
            &[3, 4, 4],
            &[1, 4, 4],
            "<f4",
            &["time", "y", "x"],
            json!("NaN"),
            json!({}),
        )
        .array_meta(
            "1/dem",
            &[4, 4],
            &[4, 4],
            "<f4",
            &["y", "x"],
            json!("NaN"),
            json!({}),
        );
    for (k, v) in b.build_files() {
        mem.insert(format!("{base}/{k}"), v);
    }

    let caches = Arc::new(ZarrCaches::new());
    let (adapter, hierarchy, revision) = open_store_and_hierarchy_url(&mem, &caches, base)
        .await
        .expect("open");
    let sel_var = select_variable(&hierarchy, Some("0"), Some("dem")).expect("sel_var");
    let grp0 = hierarchy.group(Some("0")).expect("grp0");
    let base_geo = caches
        .resolve_geo_cached(&crate::zarr::cache::ZarrGeoResolveParams {
            url: Some(base),
            revision: &revision,
            store: &adapter,
            group: &grp0,
            group_path: Some("0"),
            variable: "dem",
            meta: sel_var.meta,
        })
        .await
        .expect("base_geo");

    // Without ds_m, stays at base level "0/dem".
    let base_target = resolve_zarr_profile_target(
        &caches,
        Some(base),
        &revision,
        &adapter,
        &hierarchy,
        None,
        &sel_var,
        Arc::clone(&base_geo),
        None,
        &[],
        None,
        true,
        None,
        None,
        None,
        None,
    )
    .await;
    assert_eq!(base_target.store_prefix, "0/dem");
    assert_eq!(base_target.geo.width, 8);

    // With very coarse spacing (500 km > 2 deg ~ 222 km), selects level "1/dem".
    let coarse_target = resolve_zarr_profile_target(
        &caches,
        Some(base),
        &revision,
        &adapter,
        &hierarchy,
        None,
        &sel_var,
        Arc::clone(&base_geo),
        None,
        &[],
        None,
        true,
        None,
        None,
        None,
        Some(500_000.0),
    )
    .await;
    assert_eq!(coarse_target.store_prefix, "1/dem");
    assert_eq!(coarse_target.geo.width, 4);

    // Each level has its own time index. Index 1 means 20 at base and 30 at overview.
    let cube = select_variable(&hierarchy, Some("0"), Some("cube")).unwrap();
    for (time, base_band, prefix, width) in [(30, 2, "1/cube", 4), (20, 1, "0/cube", 8)] {
        let target = resolve_zarr_profile_target(
            &caches,
            Some(base),
            &revision,
            &adapter,
            &hierarchy,
            None,
            &cube,
            Arc::clone(&base_geo),
            Some(base_band),
            &[format!("time={time}")],
            None,
            false,
            None,
            None,
            None,
            Some(500_000.0),
        )
        .await;
        assert_eq!(target.store_prefix, prefix, "time={time}");
        assert_eq!(target.band_idx, Some(1));
        assert_eq!(target.geo.width, width);
        assert_eq!(target.meta.shape, [3, width as u64, width as u64]);
        assert_eq!((target.x_axis, target.y_axis), (2, 1));
    }
}
