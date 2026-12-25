use super::*;

#[test]
fn denies_unknown_option_keys() {
    let err = serde_json::from_str::<RenderOptions>(r#"{"bogus_key": 1}"#).unwrap_err();
    assert!(
        err.to_string().contains("unknown field"),
        "expected unknown field error, got: {err}"
    );

    #[cfg(feature = "zarr")]
    {
        let zerr =
            serde_json::from_str::<ZarrRenderOptions>(r#"{"variable":"t2m","unknown_flag":true}"#)
                .unwrap_err();
        assert!(
            zerr.to_string().contains("unknown field"),
            "expected unknown field error, got: {zerr}"
        );
    }
}

#[test]
fn supports_canonical_aliases_and_existing_keys() {
    let legacy: RenderOptions =
        serde_json::from_str(r#"{"colormap_name":"viridis","reproject":"cubic"}"#).unwrap();
    assert_eq!(legacy.colormap_name.as_deref(), Some("viridis"));
    assert_eq!(legacy.reproject.as_deref(), Some("cubic"));

    let canonical: RenderOptions =
        serde_json::from_str(r#"{"colormap":"inferno","resample":"lanczos"}"#).unwrap();
    assert_eq!(canonical.colormap_name.as_deref(), Some("inferno"));
    assert_eq!(canonical.reproject.as_deref(), Some("lanczos"));

    #[cfg(feature = "zarr")]
    {
        let z_legacy: ZarrRenderOptions = serde_json::from_str(
            r#"{"variable":"t2m","colormap_name":"rdbu_r","reproject":"bilinear"}"#,
        )
        .unwrap();
        assert_eq!(z_legacy.colormap_name.as_deref(), Some("rdbu_r"));
        assert_eq!(z_legacy.reproject.as_deref(), Some("bilinear"));

        let z_canonical: ZarrRenderOptions = serde_json::from_str(
            r#"{"variable":"t2m","colormap":"coolwarm","resample":"nearest"}"#,
        )
        .unwrap();
        assert_eq!(z_canonical.colormap_name.as_deref(), Some("coolwarm"));
        assert_eq!(z_canonical.reproject.as_deref(), Some("nearest"));
    }
}

#[test]
fn rejects_unknown_enum_strings_instead_of_silent_fallback() {
    assert_eq!(parse_resample(None).unwrap(), DEFAULT_RESAMPLE_MODE);
    assert_eq!(parse_resample(Some("  ")).unwrap(), DEFAULT_RESAMPLE_MODE);
    assert_eq!(
        parse_resample(Some("lanczos")).unwrap(),
        ResampleMode::Lanczos
    );
    assert!(parse_resample(Some("biliner")).is_err());

    assert_eq!(
        parse_colormap(None, ColormapName::Viridis).unwrap(),
        ColormapName::Viridis
    );
    assert_eq!(
        parse_colormap(Some(""), ColormapName::Viridis).unwrap(),
        ColormapName::Viridis
    );
    assert_eq!(
        parse_colormap(Some("inferno"), ColormapName::Viridis).unwrap(),
        "inferno".parse::<ColormapName>().unwrap()
    );
    assert!(parse_colormap(Some("not_a_real_colormap"), ColormapName::Viridis).is_err());

    #[cfg(feature = "mosaic")]
    {
        assert_eq!(parse_pixel_selection(None).unwrap(), None);
        assert_eq!(parse_pixel_selection(Some("   ")).unwrap(), None);
        assert_eq!(
            parse_pixel_selection(Some("medoid")).unwrap(),
            Some(Selection::Medoid)
        );
        assert!(parse_pixel_selection(Some("bogus_selection")).is_err());
    }

    let bad_curv = RenderOptions {
        algorithm: Some("curvature".into()),
        curvature_kind: Some("bogus_kind".into()),
        ..Default::default()
    };
    assert!(build_render_plan(&bad_curv, 1, 1).is_err());
}

#[test]
fn wasm_option_parsers_match_canonical_fromstr() {
    for raw in [
        "nearest",
        "near",
        "BILINEAR",
        " linear ",
        "cubic",
        "cubic_spline",
        "cubicspline",
        "lanczos",
        "average",
        "avg",
        "mode",
        "gauss",
        "rms",
        "min",
        "max",
        "med",
        "median",
        "q1",
        "q3",
        "sum",
    ] {
        let expected = raw.parse::<ResampleMode>().unwrap();
        assert_eq!(
            parse_resample(Some(raw)).unwrap(),
            expected,
            "resample '{raw}'"
        );
    }

    for raw in [
        "viridis",
        " VIRIDIS ",
        "inferno",
        "magma",
        "terrain",
        "rdylgn",
        "ndvi",
        "gray",
        "grey",
        "grayscale",
        "rdbu_r",
    ] {
        let expected = raw.parse::<ColormapName>().unwrap();
        assert_eq!(
            parse_colormap(Some(raw), ColormapName::Grayscale).unwrap(),
            expected,
            "colormap '{raw}'"
        );
    }

    #[cfg(feature = "mosaic")]
    for raw in [
        "first",
        "HIGHEST",
        " lowest ",
        "mean",
        "median",
        "p50",
        "percentile_50",
        "stdev",
        "std",
        "STD",
        "count",
        "lastbandlow",
        "LastBandHigh",
        "p25",
        "percentile_25",
        "iqr",
        "medoid",
        "quality_high",
        "qualityhigh",
        "quality_low",
        "qualitylow",
    ] {
        let expected = raw.parse::<Selection>().unwrap();
        assert_eq!(
            parse_pixel_selection(Some(raw)).unwrap(),
            Some(expected),
            "pixel_selection '{raw}'"
        );
    }
}

#[test]
fn empty_json_deserializes_to_defaults_and_invalid_types_fail() {
    let opts: RenderOptions = serde_json::from_str("{}").unwrap();
    assert!(opts.extra_urls.is_empty());
    assert!(opts.algorithm.is_none());
    assert!(opts.expression.is_none());
    #[cfg(feature = "mosaic")]
    assert!(opts.pixel_selection.is_none());
    assert!(opts.colormap_name.is_none());
    assert!(opts.rescale.is_none());
    assert!(opts.rescale_rgb.is_none());
    assert!(opts.reproject.is_none());
    assert!(opts.bidx.is_none());
    assert!(opts.tms.is_none());

    #[cfg(feature = "zarr")]
    {
        let zopts: ZarrRenderOptions = serde_json::from_str("{}").unwrap();
        assert!(zopts.variable.is_empty());
        assert!(zopts.sel.is_empty());
        assert!(zopts.colormap_name.is_none());
        assert!(zopts.rescale.is_none());
        assert!(zopts.reproject.is_none());
        assert!(zopts.tms.is_none());
    }

    // Malformed field types fail deserialization
    assert!(serde_json::from_str::<RenderOptions>(r#"{"rescale":[0.0]}"#).is_err());
    assert!(serde_json::from_str::<RenderOptions>(r#"{"bidx":"one"}"#).is_err());
    #[cfg(feature = "zarr")]
    assert!(serde_json::from_str::<ZarrRenderOptions>(r#"{"sel":"not_a_list"}"#).is_err());
}

#[test]
fn metadata_and_stats_serde_round_trip() {
    let cog = CogMetadata {
        bounds: [-180.0, -85.0, 180.0, 85.0],
        minzoom: 0,
        maxzoom: 14,
        width: 4096,
        height: 2048,
        bands: 3,
        dtype: "uint8".into(),
        epsg: 3857,
    };
    let cog_json = serde_json::to_string(&cog).unwrap();
    assert_eq!(serde_json::from_str::<CogMetadata>(&cog_json).unwrap(), cog);

    let stats = WasmCacheStats::default();
    assert_eq!(stats.opened_cogs, 0);
    assert_eq!(stats.cached_blocks, 0);
    assert_eq!(stats.cache_hits, 0);
    assert_eq!(stats.cache_misses, 0);
    assert_eq!(stats.remote_bytes_fetched, 0);
    assert_eq!(stats.tiles_rendered, 0);
    let stats_json = serde_json::to_string(&stats).unwrap();
    assert_eq!(
        serde_json::from_str::<WasmCacheStats>(&stats_json).unwrap(),
        stats
    );

    #[cfg(feature = "zarr")]
    {
        let zarr = ZarrMetadata {
            bounds: [-120.0, 30.0, -70.0, 50.0],
            minzoom: 1,
            maxzoom: 8,
            width: 1024,
            height: 512,
            variable: "temperature_2m".into(),
            dtype: "float32".into(),
            time_steps: 24,
            selected_time_idx: 23,
            selection: std::collections::BTreeMap::new(),
        };
        let zarr_json = serde_json::to_string(&zarr).unwrap();
        assert_eq!(
            serde_json::from_str::<ZarrMetadata>(&zarr_json).unwrap(),
            zarr
        );
    }
}

#[test]
fn build_dem_params_overlays_fields_clamps_blend_and_filters_non_finite_nodata() {
    let default_params = build_dem_params(&RenderOptions::default());
    let canonical = DemParams::default();
    assert_eq!(default_params.azimuth, canonical.azimuth);
    assert_eq!(default_params.azimuth_param, canonical.azimuth_param);
    assert_eq!(default_params.altitude, canonical.altitude);
    assert_eq!(default_params.z_factor, canonical.z_factor);
    assert_eq!(default_params.blend_intensity, canonical.blend_intensity);
    assert_eq!(default_params.curvature_kind, canonical.curvature_kind);
    assert_eq!(default_params.nodata_height, canonical.nodata_height);

    let opts = RenderOptions {
        azimuth: Some(270.0),
        altitude: Some(30.0),
        z_factor: Some(2.5),
        blend_intensity: Some(1.75), // clamped to 1.0
        multidirectional: Some(true),
        cast_shadows: Some(true),
        ambient_svf: Some(0.35),
        shadow_radius: Some(12),
        penumbra_deg: Some(4.5),
        curvature_kind: Some("profile".into()),
        normalize: Some(true),
        radius: Some(5),
        radius_m: Some(250.0),
        interval: Some(50.0),
        contour_thickness: Some(3),
        contour_minz: Some(100.0),
        contour_maxz: Some(3000.0),
        nodata_height: Some(-9999.0),
        rescale: Some([10.0, 2000.0]),
        ..Default::default()
    };
    let p = build_dem_params(&opts);
    assert_eq!(p.azimuth, 270.0);
    assert_eq!(p.azimuth_param, Some(270.0));
    assert_eq!(p.altitude, Some(30.0));
    assert_eq!(p.z_factor, 2.5);
    assert_eq!(p.blend_intensity, 1.0);
    assert!(p.multidirectional);
    assert!(p.cast_shadows);
    assert_eq!(p.ambient_svf, 0.35);
    assert_eq!(p.shadow_radius, 12);
    assert_eq!(p.penumbra_deg, 4.5);
    assert_eq!(p.curvature_kind, CurvatureKind::Profile);
    assert!(p.dem_normalize);
    assert_eq!(p.radius, Some(5));
    assert_eq!(p.tpi_radius_m, Some(250.0));
    assert_eq!(p.contour_increment, 50.0);
    assert_eq!(p.contour_thickness, 3);
    assert_eq!(p.contour_minz, 100.0);
    assert_eq!(p.contour_maxz, 3000.0);
    assert_eq!(p.nodata_height, Some(-9999.0));
    assert_eq!(p.minz_opt, Some(10.0));
    assert_eq!(p.maxz_opt, Some(2000.0));

    // Negative blend_intensity clamps to 0.0; non-finite nodata_height is ignored
    for non_finite in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let edge = RenderOptions {
            blend_intensity: Some(-0.5),
            nodata_height: Some(non_finite),
            curvature_kind: Some("not_a_curvature".into()),
            ..Default::default()
        };
        let ep = build_dem_params(&edge);
        assert_eq!(ep.blend_intensity, 0.0);
        assert_eq!(ep.nodata_height, canonical.nodata_height);
        assert_eq!(ep.curvature_kind, canonical.curvature_kind);
    }
}

#[test]
fn resolve_tile_geobox_defaults_trims_and_rejects_invalid_inputs() {
    let def = resolve_tile_geobox(None, 0, 0, 0, 256).unwrap();
    let blank = resolve_tile_geobox(Some("   "), 0, 0, 0, 256).unwrap();
    let explicit = resolve_tile_geobox(Some(" WebMercatorQuad "), 0, 0, 0, 256).unwrap();
    assert_eq!(def.width, 256);
    assert_eq!(def.height, 256);
    assert_eq!(def.bounds(), blank.bounds());
    assert_eq!(def.bounds(), explicit.bounds());

    let unknown = resolve_tile_geobox(Some("DoesNotExistTMS"), 0, 0, 0, 256).unwrap_err();
    assert!(
        unknown.contains("unknown TileMatrixSet"),
        "unexpected error: {unknown}"
    );

    let oob = resolve_tile_geobox(None, 0, 1, 0, 256).unwrap_err();
    assert!(oob.contains("invalid tile"), "unexpected error: {oob}");
}

#[test]
fn resolve_render_style_and_build_render_plan_handle_valid_blank_and_invalid_options() {
    // Default single-band & 3-band RGB
    assert!(resolve_render_style(&RenderOptions::default(), 1, 1).is_ok());
    assert!(resolve_render_style(&RenderOptions::default(), 3, 1).is_ok());
    assert!(build_render_plan(&RenderOptions::default(), 3, 1).is_ok());

    // Blank/whitespace strings treated as omitted
    let blanks = RenderOptions {
        algorithm: Some("   ".into()),
        expression: Some("".into()),
        colormap_name: Some("  ".into()),
        reproject: Some(" ".into()),
        ..Default::default()
    };
    assert!(build_render_plan(&blanks, 1, 1).is_ok());

    // Named DEM algorithm & multi-COG expression
    let hillshade = RenderOptions {
        algorithm: Some("hillshade".into()),
        azimuth: Some(315.0),
        altitude: Some(45.0),
        ..Default::default()
    };
    assert!(build_render_plan(&hillshade, 1, 1).is_ok());

    let ndvi = RenderOptions {
        expression: Some("ndvi".into()),
        colormap_name: Some("rdylgn".into()),
        rescale: Some([-1.0, 1.0]),
        ..Default::default()
    };
    assert!(resolve_render_style(&ndvi, 1, 2).is_ok());
    assert!(build_render_plan(&ndvi, 1, 2).is_ok());

    // Unknown algorithm, colormap, and resample fail
    let bad_alg = RenderOptions {
        algorithm: Some("nonexistent_alg".into()),
        ..Default::default()
    };
    assert!(resolve_render_style(&bad_alg, 1, 1).is_err());

    let bad_cmap = RenderOptions {
        colormap_name: Some("not_a_cmap".into()),
        ..Default::default()
    };
    assert!(build_render_plan(&bad_cmap, 1, 1).is_err());

    let bad_resample = RenderOptions {
        reproject: Some("not_a_resample".into()),
        ..Default::default()
    };
    assert!(build_render_plan(&bad_resample, 1, 1).is_err());
}

#[cfg(feature = "zarr")]
#[test]
fn split_zarr_sel_shorthands_separates_latest_first_and_explicit_entries() {
    assert_eq!(split_zarr_sel_shorthands(&[]), ParsedWasmZarrSel::default());

    let input = vec![
        "init_time=latest".to_string(),
        " lead_time = FIRST ".to_string(),
        "time=nearest::2026-01-01".to_string(),
        "ensemble=LATEST".to_string(),
        "level=first".to_string(),
        "member=index::3".to_string(),
        "step=index:0".to_string(),
        "tag=exact::latest".to_string(),
        "bare_token".to_string(),
    ];
    let parsed = split_zarr_sel_shorthands(&input);
    assert_eq!(parsed.latest_dims, vec!["init_time", "ensemble"]);
    assert_eq!(parsed.first_dims, vec!["lead_time", "level"]);
    assert_eq!(
        parsed.index_pins,
        vec![("member".to_string(), 3), ("step".to_string(), 0)]
    );
    assert_eq!(
        parsed.explicit_sel,
        vec![
            "time=nearest::2026-01-01",
            "tag=exact::latest",
            "bare_token"
        ]
    );
}

#[test]
fn is_dem_algorithm_id_distinguishes_dem_from_non_dem_algorithms() {
    assert!(is_dem_algorithm_id(AlgorithmId::Hillshade));
    assert!(is_dem_algorithm_id(AlgorithmId::Slope));
    assert!(is_dem_algorithm_id(AlgorithmId::Aspect));
    assert!(is_dem_algorithm_id(AlgorithmId::Curvature));
    assert!(is_dem_algorithm_id(AlgorithmId::Terrarium));
    assert!(is_dem_algorithm_id(AlgorithmId::TerrainRgb));

    assert!(!is_dem_algorithm_id(AlgorithmId::Lee));
    assert!(!is_dem_algorithm_id(AlgorithmId::Grayscale));
    assert!(!is_dem_algorithm_id(AlgorithmId::NormalizedIndex));
}

#[test]
fn supports_canonical_dem_and_speckle_serde_aliases() {
    let legacy: RenderOptions = serde_json::from_str(
        r#"{
                "interval": 25.0,
                "normalize": true,
                "radius_m": 150.0,
                "window": 7,
                "looks": 4.0,
                "to_db": true
            }"#,
    )
    .unwrap();
    let canonical: RenderOptions = serde_json::from_str(
        r#"{
                "contour_increment": 25.0,
                "dem_normalize": true,
                "tpi_radius_m": 150.0,
                "speckle_window": 7,
                "speckle_looks": 4.0,
                "speckle_to_db": true
            }"#,
    )
    .unwrap();

    assert_eq!(legacy.interval, Some(25.0));
    assert_eq!(canonical.interval, Some(25.0));
    assert_eq!(legacy.normalize, Some(true));
    assert_eq!(canonical.normalize, Some(true));
    assert_eq!(legacy.radius_m, Some(150.0));
    assert_eq!(canonical.radius_m, Some(150.0));
    assert_eq!(legacy.window, Some(7));
    assert_eq!(canonical.window, Some(7));
    assert_eq!(legacy.looks, Some(4.0));
    assert_eq!(canonical.looks, Some(4.0));
    assert_eq!(legacy.to_db, Some(true));
    assert_eq!(canonical.to_db, Some(true));

    let legacy_dem = build_dem_params(&legacy);
    let canonical_dem = build_dem_params(&canonical);
    assert_eq!(legacy_dem, canonical_dem);
    assert_eq!(canonical_dem.contour_increment, 25.0);
    assert!(canonical_dem.dem_normalize);
    assert_eq!(canonical_dem.tpi_radius_m, Some(150.0));

    let tiler_opts = to_tiler_options(&canonical).unwrap();
    assert_eq!(tiler_opts.speckle_window, Some(7));
    assert_eq!(tiler_opts.speckle_looks, Some(4.0));
    assert_eq!(tiler_opts.speckle_to_db, Some(true));

    // Providing both the legacy key and its canonical alias is rejected as a duplicate field
    for dup_json in [
        r#"{"interval": 10.0, "contour_increment": 20.0}"#,
        r#"{"reproject": "nearest", "resample": "cubic"}"#,
        r#"{"colormap_name": "viridis", "colormap": "inferno"}"#,
        r#"{"normalize": true, "dem_normalize": false}"#,
        r#"{"radius_m": 100.0, "tpi_radius_m": 200.0}"#,
        r#"{"window": 3, "speckle_window": 5}"#,
        r#"{"looks": 1.0, "speckle_looks": 2.0}"#,
        r#"{"to_db": true, "speckle_to_db": false}"#,
    ] {
        let err = serde_json::from_str::<RenderOptions>(dup_json).unwrap_err();
        assert!(
            err.to_string().contains("duplicate field"),
            "expected duplicate field error for {dup_json}, got: {err}"
        );
    }
}

#[test]
fn parse_resample_handles_all_canonical_modes_case_insensitively_and_rejects_invalid() {
    let cases = [
        ("nearest", ResampleMode::Nearest),
        ("NEAR", ResampleMode::Nearest),
        ("  Nearest ", ResampleMode::Nearest),
        ("bilinear", ResampleMode::Bilinear),
        ("LINEAR", ResampleMode::Bilinear),
        ("cubic", ResampleMode::Cubic),
        ("CuBiC", ResampleMode::Cubic),
        ("cubic_spline", ResampleMode::CubicSpline),
        ("CUBICSPLINE", ResampleMode::CubicSpline),
        ("lanczos", ResampleMode::Lanczos),
        ("LANCZOS", ResampleMode::Lanczos),
        ("average", ResampleMode::Average),
        ("AVG", ResampleMode::Average),
        ("mode", ResampleMode::Mode),
        ("MODE", ResampleMode::Mode),
        ("gauss", ResampleMode::Gauss),
        ("GAUSS", ResampleMode::Gauss),
        ("rms", ResampleMode::Rms),
        ("RMS", ResampleMode::Rms),
        ("min", ResampleMode::Min),
        ("MIN", ResampleMode::Min),
        ("max", ResampleMode::Max),
        ("MAX", ResampleMode::Max),
        ("med", ResampleMode::Med),
        ("MEDIAN", ResampleMode::Med),
        ("q1", ResampleMode::Q1),
        ("Q1", ResampleMode::Q1),
        ("q3", ResampleMode::Q3),
        ("Q3", ResampleMode::Q3),
        ("sum", ResampleMode::Sum),
        ("SUM", ResampleMode::Sum),
    ];

    for (raw, expected) in cases {
        assert_eq!(
            parse_resample(Some(raw)).unwrap(),
            expected,
            "input '{raw}'"
        );

        // End-to-end JSON alias -> build_render_plan
        let json = format!(r#"{{"resample":"{raw}"}}"#);
        let opts: RenderOptions = serde_json::from_str(&json).unwrap();
        let plan = build_render_plan(&opts, 1, 1).unwrap();
        assert_eq!(plan.resample, expected, "render plan resample for '{raw}'");
    }

    // Invalid non-empty values return a descriptive error (never silently falling back to bilinear)
    for bad in ["biliner", "bicubic", "nearest_neighbor", "unknown_mode"] {
        let err = parse_resample(Some(bad)).unwrap_err();
        assert!(
            err.contains(bad),
            "expected error mentioning '{bad}', got: {err}"
        );
        let json = format!(r#"{{"resample":"{bad}"}}"#);
        let opts: RenderOptions = serde_json::from_str(&json).unwrap();
        assert!(
            build_render_plan(&opts, 1, 1).is_err(),
            "build_render_plan should reject invalid resample '{bad}'"
        );
    }
}

#[test]
fn build_dem_params_trims_curvature_kind_consistently_with_validation() {
    let opts: RenderOptions =
        serde_json::from_str(r#"{"algorithm":"curvature","curvature_kind":" profile "}"#).unwrap();
    assert_eq!(
        build_dem_params(&opts).curvature_kind,
        CurvatureKind::Profile
    );
    assert!(build_render_plan(&opts, 1, 1).is_ok());

    let bad: RenderOptions =
        serde_json::from_str(r#"{"algorithm":"curvature","curvature_kind":"Profile"}"#).unwrap();
    assert!(build_render_plan(&bad, 1, 1).is_err());
}

#[test]
fn bidx_accepts_single_or_array_and_forwards_unscale_nodata_color_formula() {
    let single: RenderOptions = serde_json::from_str(r#"{"bidx":2}"#).unwrap();
    let plan_s = build_render_plan(&single, 4, 1).unwrap();
    assert!(matches!(
        plan_s.style,
        RenderStyle::SingleBand { band_1based: 2, .. }
    ));

    let multi: RenderOptions = serde_json::from_str(
        r#"{"bands":[4,3,2],"unscale":true,"nodata":0.0,"color_formula":"Gamma RGB 1.5"}"#,
    )
    .unwrap();
    let plan_m = build_render_plan(&multi, 4, 1).unwrap();
    assert!(matches!(
        plan_m.style,
        RenderStyle::Rgb {
            bands_1based: [4, 3, 2],
            ..
        }
    ));
    assert!(plan_m.unscale);
    assert_eq!(plan_m.nodata_override, Some(0.0));
    assert!(plan_m.color_formula.is_some());
}

#[test]
fn bidx_rejects_empty_zero_and_excessive_band_counts() {
    let over_limit =
        serde_json::json!({"bidx": vec![1; cogzilla_tiler::MAX_BIDX_BANDS + 1]}).to_string();
    for bad_json in [
        r#"{"bidx":[]}"#,
        r#"{"bands":[]}"#,
        r#"{"bidx":0}"#,
        r#"{"bidx":[0,1,2]}"#,
        r#"{"bands":[1,0,3]}"#,
        &over_limit,
    ] {
        let opts: RenderOptions = serde_json::from_str(bad_json).unwrap();
        let err = build_render_plan(&opts, 16, 1).unwrap_err();
        assert!(
            err.contains("bidx"),
            "expected bidx validation error for {bad_json}, got: {err}"
        );
        assert!(resolve_render_style(&opts, 16, 1).is_err());
    }

    let limit = cogzilla_tiler::MAX_BIDX_BANDS;
    let max_valid: RenderOptions =
        serde_json::from_value(serde_json::json!({"bidx": (1..=limit).collect::<Vec<_>>()}))
            .unwrap();
    let plan = build_render_plan(&max_valid, limit as u16, 1).unwrap();
    assert!(matches!(
        plan.style,
        RenderStyle::MultiBand { ref bands_1based } if bands_1based.len() == limit
    ));
}

#[test]
fn non_empty_trimmed_normalizes_blank_and_padded_strings() {
    assert_eq!(non_empty_trimmed(None), None);
    assert_eq!(non_empty_trimmed(Some("")), None);
    assert_eq!(non_empty_trimmed(Some("   \t\n ")), None);
    assert_eq!(non_empty_trimmed(Some(" viridis ")), Some("viridis"));

    let opts: RenderOptions = serde_json::from_str(
        r#"{
                "colormap_name": "  ",
                "custom_colormap": " \t ",
                "color_formula": "  ",
                "reproject": " nearest "
            }"#,
    )
    .unwrap();
    let tiler_opts = to_tiler_options(&opts).unwrap();
    assert_eq!(tiler_opts.colormap, None);
    assert_eq!(tiler_opts.color_formula, None);
    assert_eq!(tiler_opts.resample.as_deref(), Some("nearest"));
    let plan = build_render_plan(&opts, 1, 1).unwrap();
    assert_eq!(plan.resample, ResampleMode::Nearest);
    assert!(plan.color_formula.is_none());
}

#[test]
fn custom_colormap_accepts_string_object_array_and_normalizes_blank_or_null() {
    // String (with whitespace) -> trimmed
    let from_str: RenderOptions =
        serde_json::from_str(r#"{"custom_colormap":"  {\"1\":[255,0,0,255]}  "}"#).unwrap();
    assert_eq!(
        from_str.custom_colormap.as_deref(),
        Some(r#"{"1":[255,0,0,255]}"#)
    );

    // Raw JSON object (no double-encoding needed)
    let from_obj: RenderOptions =
        serde_json::from_str(r#"{"custom_colormap":{"1":[255,0,0,255]}}"#).unwrap();
    assert_eq!(
        from_obj.custom_colormap.as_deref(),
        Some(r#"{"1":[255,0,0,255]}"#)
    );

    // Raw JSON interval array
    let from_arr: RenderOptions =
        serde_json::from_str(r#"{"custom_colormap":[[[0,10],[255,0,0,255]]]}"#).unwrap();
    assert_eq!(
        from_arr.custom_colormap.as_deref(),
        Some(r#"[[[0,10],[255,0,0,255]]]"#)
    );

    #[cfg(feature = "zarr")]
    {
        // ZarrRenderOptions supports all three forms as well
        let z_obj: ZarrRenderOptions =
            serde_json::from_str(r#"{"variable":"t2m","custom_colormap":{"10":[0,128,255,255]}}"#)
                .unwrap();
        assert_eq!(
            z_obj.custom_colormap.as_deref(),
            Some(r#"{"10":[0,128,255,255]}"#)
        );

        let z_arr: ZarrRenderOptions = serde_json::from_str(
            r#"{"variable":"t2m","custom_colormap":[[[0,10],[0,128,255,255]]]}"#,
        )
        .unwrap();
        assert_eq!(
            z_arr.custom_colormap.as_deref(),
            Some(r#"[[[0,10],[0,128,255,255]]]"#)
        );
    }

    // Blank strings, null, omitted, and empty JSON objects/arrays (raw or stringified) all normalize to None
    for empty_json in [
        r#"{}"#,
        r#"{"custom_colormap":null}"#,
        r#"{"custom_colormap":""}"#,
        r#"{"custom_colormap":"   \t\n "}"#,
        r#"{"custom_colormap":{}}"#,
        r#"{"custom_colormap":[]}"#,
        r#"{"custom_colormap":"{}"}"#,
        r#"{"custom_colormap":" { } "}"#,
        r#"{"custom_colormap":"[]"}"#,
        r#"{"custom_colormap":" [ ] "}"#,
    ] {
        let opts: RenderOptions = serde_json::from_str(empty_json).unwrap();
        assert_eq!(opts.custom_colormap, None, "expected None for {empty_json}");
        #[cfg(feature = "zarr")]
        {
            let zopts: ZarrRenderOptions = serde_json::from_str(empty_json).unwrap();
            assert_eq!(
                zopts.custom_colormap, None,
                "expected None for Zarr {empty_json}"
            );
        }
    }

    // Non-string/object/array JSON types fail cleanly
    for bad_json in [r#"{"custom_colormap":42}"#, r#"{"custom_colormap":true}"#] {
        assert!(
            serde_json::from_str::<RenderOptions>(bad_json).is_err(),
            "expected error for {bad_json}"
        );
        #[cfg(feature = "zarr")]
        assert!(
            serde_json::from_str::<ZarrRenderOptions>(bad_json).is_err(),
            "expected error for Zarr {bad_json}"
        );
    }
}

#[test]
fn nodata_accepts_numbers_special_float_strings_and_null_and_rejects_invalid() {
    // Numeric values
    let zero: RenderOptions = serde_json::from_str(r#"{"nodata":0}"#).unwrap();
    assert_eq!(zero.nodata, Some(0.0));
    let neg: RenderOptions = serde_json::from_str(r#"{"nodata":-9999.5}"#).unwrap();
    assert_eq!(neg.nodata, Some(-9999.5));
    #[cfg(feature = "zarr")]
    {
        let z_num: ZarrRenderOptions =
            serde_json::from_str(r#"{"variable":"t2m","nodata":-32768}"#).unwrap();
        assert_eq!(z_num.nodata, Some(-32768.0));
    }

    // Null and omitted
    assert_eq!(
        serde_json::from_str::<RenderOptions>(r#"{"nodata":null}"#)
            .unwrap()
            .nodata,
        None
    );
    #[cfg(feature = "zarr")]
    assert_eq!(
        serde_json::from_str::<ZarrRenderOptions>(r#"{"variable":"t2m","nodata":null}"#)
            .unwrap()
            .nodata,
        None
    );

    // Case-insensitive "nan"
    for s in ["nan", "NaN", "NAN", " nan "] {
        let json = format!(r#"{{"nodata":"{s}"}}"#);
        let opts: RenderOptions = serde_json::from_str(&json).unwrap();
        assert!(
            opts.nodata.is_some_and(f64::is_nan),
            "expected NaN for {json}"
        );
        let plan = build_render_plan(&opts, 1, 1).unwrap();
        assert!(plan.nodata_override.is_some_and(f64::is_nan));

        #[cfg(feature = "zarr")]
        {
            let zopts: ZarrRenderOptions = serde_json::from_str(&json).unwrap();
            assert!(
                zopts.nodata.is_some_and(f64::is_nan),
                "expected NaN for Zarr {json}"
            );
        }
    }

    // Case-insensitive +inf
    for s in ["inf", "+inf", " INF ", " +INF "] {
        let json = format!(r#"{{"nodata":"{s}"}}"#);
        let opts: RenderOptions = serde_json::from_str(&json).unwrap();
        assert_eq!(opts.nodata, Some(f64::INFINITY), "expected +inf for {json}");
        #[cfg(feature = "zarr")]
        {
            let zopts: ZarrRenderOptions = serde_json::from_str(&json).unwrap();
            assert_eq!(
                zopts.nodata,
                Some(f64::INFINITY),
                "expected +inf for Zarr {json}"
            );
        }
    }

    // Case-insensitive -inf
    for s in ["-inf", "-INF", " -Inf "] {
        let json = format!(r#"{{"nodata":"{s}"}}"#);
        let opts: RenderOptions = serde_json::from_str(&json).unwrap();
        assert_eq!(
            opts.nodata,
            Some(f64::NEG_INFINITY),
            "expected -inf for {json}"
        );
        #[cfg(feature = "zarr")]
        {
            let zopts: ZarrRenderOptions = serde_json::from_str(&json).unwrap();
            assert_eq!(
                zopts.nodata,
                Some(f64::NEG_INFINITY),
                "expected -inf for Zarr {json}"
            );
        }
    }

    // Finite numeric strings (matching server parse_nodata_value)
    for (s, expected) in [("0", 0.0), ("-9999.5", -9999.5), (" -32768 ", -32768.0)] {
        let json = format!(r#"{{"nodata":"{s}"}}"#);
        let opts: RenderOptions = serde_json::from_str(&json).unwrap();
        assert_eq!(
            opts.nodata,
            Some(expected),
            "expected {expected} for {json}"
        );
        #[cfg(feature = "zarr")]
        {
            let zopts: ZarrRenderOptions = serde_json::from_str(&json).unwrap();
            assert_eq!(
                zopts.nodata,
                Some(expected),
                "expected {expected} for Zarr {json}"
            );
        }
    }

    // Invalid strings and non-number/non-string types fail cleanly
    for bad_json in [
        r#"{"nodata":""}"#,
        r#"{"nodata":"   "}"#,
        r#"{"nodata":"infinity"}"#,
        r#"{"nodata":"+infinity"}"#,
        r#"{"nodata":"-infinity"}"#,
        r#"{"nodata":"not_a_number"}"#,
        r#"{"nodata":"null"}"#,
        r#"{"nodata":true}"#,
        r#"{"nodata":[]}"#,
        r#"{"nodata":{}}"#,
    ] {
        assert!(
            serde_json::from_str::<RenderOptions>(bad_json).is_err(),
            "expected error for {bad_json}"
        );
        #[cfg(feature = "zarr")]
        assert!(
            serde_json::from_str::<ZarrRenderOptions>(bad_json).is_err(),
            "expected error for Zarr {bad_json}"
        );
    }
}

#[test]
fn wasm_canonical_option_names_table_parity_973() {
    use cogzilla_tiler::CANONICAL_OPTION_NAMES;

    for spec in CANONICAL_OPTION_NAMES {
        match spec.concept {
            "bands" => {
                assert_eq!(spec.canonical, "bidx");
                // Canonical `bidx` (scalar + array) and deprecated alias `bands`.
                let single: RenderOptions =
                    serde_json::from_str(&format!(r#"{{"{}":2}}"#, spec.canonical)).unwrap();
                assert_eq!(single.bidx, Some(BandIndexInput::Single(2)));
                let multi: RenderOptions =
                    serde_json::from_str(&format!(r#"{{"{}":[4,3,2]}}"#, spec.canonical)).unwrap();
                assert_eq!(multi.bidx, Some(BandIndexInput::Multiple(vec![4, 3, 2])));
                let legacy: RenderOptions = serde_json::from_str(r#"{"bands":[4,3,2]}"#).unwrap();
                assert_eq!(legacy.bidx, Some(BandIndexInput::Multiple(vec![4, 3, 2])));
            }
            "resampling" => {
                assert_eq!(spec.canonical, "resampling");
                for key in [spec.canonical, "reproject", "resample"] {
                    let opts: RenderOptions =
                        serde_json::from_str(&format!(r#"{{"{key}":"cubic"}}"#)).unwrap();
                    assert_eq!(opts.reproject.as_deref(), Some("cubic"), "COG key {key}");
                    #[cfg(feature = "zarr")]
                    {
                        let zopts: ZarrRenderOptions = serde_json::from_str(&format!(
                            r#"{{"variable":"t2m","{key}":"cubic"}}"#
                        ))
                        .unwrap();
                        assert_eq!(zopts.reproject.as_deref(), Some("cubic"), "Zarr key {key}");
                    }
                }
            }
            "colormap" => {
                assert_eq!(spec.canonical, "colormap_name");
                for key in [spec.canonical, "colormap"] {
                    let opts: RenderOptions =
                        serde_json::from_str(&format!(r#"{{"{key}":"viridis"}}"#)).unwrap();
                    assert_eq!(
                        opts.colormap_name.as_deref(),
                        Some("viridis"),
                        "COG key {key}"
                    );
                    #[cfg(feature = "zarr")]
                    {
                        let zopts: ZarrRenderOptions = serde_json::from_str(&format!(
                            r#"{{"variable":"t2m","{key}":"viridis"}}"#
                        ))
                        .unwrap();
                        assert_eq!(
                            zopts.colormap_name.as_deref(),
                            Some("viridis"),
                            "Zarr key {key}"
                        );
                    }
                }
            }
            "rescale" => {
                assert_eq!(spec.canonical, "rescale");
                let opts: RenderOptions =
                    serde_json::from_str(&format!(r#"{{"{}":[0.0,255.0]}}"#, spec.canonical))
                        .unwrap();
                assert_eq!(opts.rescale, Some([0.0, 255.0]));
                #[cfg(feature = "zarr")]
                {
                    let zopts: ZarrRenderOptions = serde_json::from_str(&format!(
                        r#"{{"variable":"t2m","{}":[0.0,255.0]}}"#,
                        spec.canonical
                    ))
                    .unwrap();
                    assert_eq!(zopts.rescale, Some([0.0, 255.0]));
                }
            }
            "nodata" => {
                assert_eq!(spec.canonical, "nodata");
                let opts: RenderOptions =
                    serde_json::from_str(&format!(r#"{{"{}":-9999}}"#, spec.canonical)).unwrap();
                assert_eq!(opts.nodata, Some(-9999.0));
                #[cfg(feature = "zarr")]
                {
                    let zopts: ZarrRenderOptions = serde_json::from_str(&format!(
                        r#"{{"variable":"t2m","{}":-9999}}"#,
                        spec.canonical
                    ))
                    .unwrap();
                    assert_eq!(zopts.nodata, Some(-9999.0));
                }
            }
            "return_mask" => {
                assert_eq!(spec.canonical, "return_mask");
                #[cfg(feature = "export-cog")]
                for key in [spec.canonical, "include_mask"] {
                    let req: crate::export::CogExportRequest = serde_json::from_str(&format!(
                        r#"{{"bounds":[0,0,1,1],"width":16,"height":16,"{key}":false}}"#
                    ))
                    .unwrap();
                    assert_eq!(req.include_mask, Some(false), "export key {key}");
                }
            }
            "scan_limit" => {
                // Single-tile WASM surface has no catalog scan_limit concept.
            }
            other => panic!("unhandled concept '{other}' in WASM parity test"),
        }
    }
}

#[cfg(feature = "vector")]
#[test]
fn terrain_options_decode_strictly_and_preserve_band_for_validation() {
    let opts: TerrainTileOptions =
        serde_json::from_str(r#"{"grid_size":129,"mesh_error":4,"bidx":0}"#).unwrap();
    assert_eq!(
        (opts.grid_size, opts.mesh_error, opts.bidx),
        (Some(129), Some(4.0), Some(0))
    );
    assert!(
        serde_json::from_str::<TerrainTileOptions>(r#"{"typo":4}"#)
            .unwrap_err()
            .to_string()
            .contains("unknown field")
    );
}

#[cfg(feature = "vector")]
#[test]
fn viewshed_options_decode_aliases_and_require_observer() {
    for key in ["radius", "radius_m", "max_distance"] {
        let opts: ViewshedOptions = serde_json::from_value(serde_json::json!({
            "lon":-121.76, "lat":46.85, key:18000, "bidx":0
        }))
        .unwrap();
        assert_eq!((opts.radius, opts.bidx), (18000.0, Some(0)));
    }
    for (json, message) in [
        (r#"{"lat":0,"radius":100}"#, "missing field `lon`"),
        (
            r#"{"lon":0,"lat":0,"radius":100,"typo":1}"#,
            "unknown field",
        ),
    ] {
        assert!(
            serde_json::from_str::<ViewshedOptions>(json)
                .unwrap_err()
                .to_string()
                .contains(message)
        );
    }
}

#[test]
fn build_render_plan_attaches_and_validates_custom_colormap_3082() {
    // Exact #3082 reproducer: discrete custom_colormap on single-band plan.
    let opts: RenderOptions =
        serde_json::from_str(r#"{"bidx": [1], "custom_colormap": {"1": [255, 0, 0, 255]}}"#)
            .unwrap();
    let plan = build_render_plan(&opts, 1, 1).unwrap();
    let cmap = plan
        .custom_colormap
        .as_ref()
        .expect("build_render_plan must attach custom_colormap");
    assert_eq!(cmap.color(1.0, 0.0, 255.0), [255, 0, 0, 255]);
    assert_eq!(cmap.color(2.0, 0.0, 255.0), [0, 0, 0, 0]);

    // Interval custom_colormap with explicit rescale.
    let interval_opts: RenderOptions = serde_json::from_str(
        r#"{"bidx": [1], "rescale": [0, 100], "custom_colormap": [[[0, 10], [0, 255, 0, 255]]]}"#,
    )
    .unwrap();
    let interval_plan = build_render_plan(&interval_opts, 1, 1).unwrap();
    let icmap = interval_plan
        .custom_colormap
        .as_ref()
        .expect("interval custom_colormap must attach");
    assert_eq!(icmap.color(1.0, 0.0, 100.0), [0, 255, 0, 255]);
    assert_eq!(icmap.color(5.0, 0.0, 100.0), [0, 0, 0, 0]);

    // Blank/whitespace custom_colormap is treated as absent.
    let blank_opts: RenderOptions =
        serde_json::from_str(r#"{"bidx": [1], "custom_colormap": "   "}"#).unwrap();
    assert!(
        build_render_plan(&blank_opts, 1, 1)
            .unwrap()
            .custom_colormap
            .is_none()
    );

    // Invalid JSON and non-single-band styles fail cleanly, matching WasmEngine.
    let bad_json: RenderOptions =
        serde_json::from_str(r#"{"bidx": [1], "custom_colormap": "{not json"}"#).unwrap();
    assert!(build_render_plan(&bad_json, 1, 1).is_err());

    let rgb_opts: RenderOptions =
        serde_json::from_str(r#"{"bidx": [1, 2, 3], "custom_colormap": {"1": [255, 0, 0, 255]}}"#)
            .unwrap();
    assert!(
        build_render_plan(&rgb_opts, 3, 1)
            .unwrap_err()
            .contains("multi-band or RGB")
    );
}
