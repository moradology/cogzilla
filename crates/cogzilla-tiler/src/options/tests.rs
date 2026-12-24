use cogzilla_kernel::DemAlgorithm;

use super::*;

#[test]
fn single_band_and_rgb_defaults() {
    let opts = RenderOptions::default();

    // 1-band dataset -> SingleBand with canonical (0, 255) + Grayscale + Bilinear + PNG.
    let plan1 = opts.into_render_plan(|| 1).unwrap();
    assert_eq!(plan1.resample, ResampleMode::Bilinear);
    assert!(matches!(
        plan1.format,
        TilerOutputFormat::Raster(OutputFormat::Png)
    ));
    match plan1.style {
        RenderStyle::SingleBand {
            band_1based,
            rescale,
            colormap,
        } => {
            assert_eq!(band_1based, 1);
            assert_eq!(rescale, (0.0, 255.0));
            assert_eq!(colormap, ColormapName::Grayscale);
        }
        other => panic!("expected SingleBand, got {other:?}"),
    }

    // 3-band dataset -> Rgb [1, 2, 3] with canonical (0, 255).
    let plan3 = opts.into_render_plan(|| 3).unwrap();
    match plan3.style {
        RenderStyle::Rgb {
            require_all_valid: false,
            bands_1based,
            rescale_min,
            rescale_max,
        } => {
            assert_eq!(bands_1based, [1, 2, 3]);
            assert_eq!(rescale_min, [0.0; 3]);
            assert_eq!(rescale_max, [255.0; 3]);
        }
        other => panic!("expected Rgb, got {other:?}"),
    }

    // Explicit colormap on a 3-band dataset selects single-band with that colormap.
    let cmap_opts = RenderOptions {
        colormap: Some("viridis".into()),
        ..Default::default()
    };
    let plan_cmap = cmap_opts.into_render_plan(|| 3).unwrap();
    match plan_cmap.style {
        RenderStyle::SingleBand {
            band_1based,
            colormap,
            ..
        } => {
            assert_eq!(band_1based, 1);
            assert_eq!(colormap, ColormapName::Viridis);
        }
        other => panic!("expected SingleBand with explicit colormap, got {other:?}"),
    }
}

#[cfg(feature = "expr-vm")]
#[test]
fn expression_presets_multi_expr_and_sar_rgb() {
    // Spectral preset NDVI uses preset default rescale (-1, 1) and Grayscale default colormap.
    let ndvi = RenderOptions {
        expression: Some("ndvi".into()),
        ..Default::default()
    }
    .into_render_plan(|| 4)
    .unwrap();
    match ndvi.style {
        RenderStyle::ExprVm {
            rescale, colormap, ..
        } => {
            assert_eq!(rescale, (-1.0, 1.0));
            assert_eq!(colormap, ColormapName::Grayscale);
        }
        other => panic!("expected ExprVm, got {other:?}"),
    }

    // 3 semicolon-separated expressions -> ExprRgb.
    let rgb_expr = RenderOptions {
        expression: Some("b4;b3;b2".into()),
        rescale: Some((0.0, 3000.0)),
        ..Default::default()
    }
    .into_render_plan(|| 4)
    .unwrap();
    match rgb_expr.style {
        RenderStyle::ExprRgb {
            rescale_min,
            rescale_max,
            ..
        } => {
            assert_eq!(rescale_min, [0.0; 3]);
            assert_eq!(rescale_max, [3000.0; 3]);
        }
        other => panic!("expected ExprRgb, got {other:?}"),
    }

    // 2 semicolon-separated expressions -> ExprMulti.
    let multi_expr = RenderOptions {
        expression: Some("b1+1;b2*2".into()),
        ..Default::default()
    }
    .into_render_plan(|| 2)
    .unwrap();
    match multi_expr.style {
        RenderStyle::ExprMulti { progs } => assert_eq!(progs.len(), 2),
        other => panic!("expected ExprMulti, got {other:?}"),
    }

    // SAR RGB preset + aliases -> SarRgb with canonical dB windows.
    for alias in ["sar_rgb", "sarrgb", "dualpol"] {
        let sar = RenderOptions {
            expression: Some(alias.into()),
            ..Default::default()
        }
        .into_render_plan(|| 2)
        .unwrap();
        match sar.style {
            RenderStyle::SarRgb {
                bands_1based,
                rescale_min,
                rescale_max,
            } => {
                assert_eq!(bands_1based, [1, 2], "alias={alias}");
                assert_eq!(rescale_min, [-20.0, -28.0, 0.0]);
                assert_eq!(rescale_max, [0.0, -8.0, 14.0]);
            }
            other => panic!("expected SarRgb for '{alias}', got {other:?}"),
        }
    }
    assert!(matches!(
        RenderOptions {
            expression: Some("b1;sar_rgb".into()),
            ..Default::default()
        }
        .into_render_plan(|| 2),
        Err(TilerError::BadRequest(_))
    ));
}

#[test]
fn hillshade_defaults_to_identity_unless_gray_is_requested() {
    let gray = cogzilla_kernel::parse_catalog_name("gray").unwrap();
    assert_eq!(gray.lut().rgb_table()[33], [32; 3]);
    for name in ["hillshade", "multidirectional_hillshade"] {
        for (colormap, expected) in [(None, ColormapName::Grayscale), (Some("gray".into()), gray)] {
            let plan = RenderOptions {
                algorithm: Some(name.into()),
                colormap,
                ..Default::default()
            }
            .into_render_plan(|| 1)
            .unwrap();
            let RenderStyle::Dem { colormap, .. } = plan.style else {
                panic!("expected DEM style for {name}");
            };
            assert_eq!(colormap, expected);
        }
    }
}

#[cfg(feature = "expr-vm")]
#[test]
fn dem_and_expression_compose_instead_of_dropping_algorithm() {
    let plan = RenderOptions {
        algorithm: Some("hillshade".into()),
        expression: Some("b1*0.3048".into()),
        ..Default::default()
    }
    .into_render_plan(|| 1)
    .unwrap();

    match plan.style {
        RenderStyle::Dem {
            band_1based,
            algorithm,
            rescale,
            colormap,
            math,
        } => {
            assert_eq!(band_1based, 1);
            assert_eq!(
                algorithm,
                DemAlgorithm::Hillshade {
                    azimuth_deg: 315.0,
                    altitude_deg: 45.0,
                    z_factor: 1.0,
                }
            );
            assert_eq!(rescale, (0.0, 255.0));
            assert_eq!(colormap, ColormapName::Grayscale);
            assert!(math.is_some(), "pre-DEM math expression must be preserved");
        }
        other => panic!("expected Dem with math, got {other:?}"),
    }

    // Direct terrain encoding (terrarium) preserves pre-DEM math too.
    let terrarium = RenderOptions {
        algorithm: Some("terrarium".into()),
        expression: Some("b1*0.3048".into()),
        ..Default::default()
    }
    .into_render_plan(|| 1)
    .unwrap();
    match terrarium.style {
        RenderStyle::Terrain { math, .. } => assert!(math.is_some()),
        other => panic!("expected Terrain, got {other:?}"),
    }

    // Pre-DEM math validation matches style/resolve.rs: reject bandless/focal exprs & bad contour bounds,
    // ignore standalone spectral presets, and compile the first part of `;`-separated expressions.
    for expr in ["42", "focal_mean(b1, 1)"] {
        let err = RenderOptions {
            algorithm: Some("slope".into()),
            expression: Some(expr.into()),
            ..Default::default()
        }
        .into_render_plan(|| 1)
        .unwrap_err();
        assert!(
            matches!(err, TilerError::BadRequest(_)),
            "{expr}: got {err:?}"
        );
    }
    assert!(matches!(
        RenderOptions {
            algorithm: Some("terrarium".into()),
            expression: Some("ndvi".into()),
            ..Default::default()
        }
        .into_render_plan(|| 2)
        .unwrap()
        .style,
        RenderStyle::Terrain { math: None, .. }
    ));
    assert!(matches!(
        RenderOptions {
            algorithm: Some("terrarium".into()),
            expression: Some("b1*2;b2*3".into()),
            ..Default::default()
        }
        .into_render_plan(|| 2)
        .unwrap()
        .style,
        RenderStyle::Terrain { math: Some(_), .. }
    ));
    let bad_dem = DemParams {
        contour_minz: 100.0,
        contour_maxz: 100.0,
        ..Default::default()
    };
    assert!(matches!(
        RenderOptions {
            algorithm: Some("contours".into()),
            dem: bad_dem,
            ..Default::default()
        }
        .into_render_plan(|| 1),
        Err(TilerError::BadRequest(_))
    ));
}

#[test]
fn speckle_defaults_and_overrides() {
    let lee = RenderOptions {
        algorithm: Some("lee".into()),
        ..Default::default()
    }
    .into_render_plan(|| 1)
    .unwrap();
    match lee.style {
        RenderStyle::Speckle {
            algorithm,
            rescale_min,
            rescale_max,
            colormap,
            ..
        } => {
            assert_eq!(
                algorithm,
                SpeckleAlgorithm::Lee {
                    window: 7,
                    looks: 1.0,
                    to_db: false,
                }
            );
            assert_eq!(rescale_min, [0.0; 3]);
            assert_eq!(rescale_max, [1.0; 3]);
            assert_eq!(colormap, ColormapName::Grayscale);
        }
        other => panic!("expected Speckle, got {other:?}"),
    }

    let db_lee = RenderOptions {
        algorithm: Some("refined-lee".into()),
        speckle_to_db: Some(true),
        speckle_window: Some(5),
        ..Default::default()
    }
    .into_render_plan(|| 1)
    .unwrap();
    match db_lee.style {
        RenderStyle::Speckle {
            algorithm,
            rescale_min,
            rescale_max,
            ..
        } => {
            assert_eq!(
                algorithm,
                SpeckleAlgorithm::RefinedLee {
                    window: 5,
                    looks: 1.0,
                    to_db: true,
                }
            );
            assert_eq!(rescale_min, [-25.0; 3]);
            assert_eq!(rescale_max, [0.0; 3]);
        }
        other => panic!("expected Speckle, got {other:?}"),
    }
}

#[test]
fn rejects_unknown_resample_colormap_format_and_empty_expr() {
    assert!(parse_resample_mode("bogus_filter").is_err());
    assert!(parse_colormap("not_a_cmap").is_err());
    assert!(parse_output_format("bmp").is_err());

    assert!(
        RenderOptions {
            resample: Some("bogus".into()),
            ..Default::default()
        }
        .into_render_plan(|| 1)
        .is_err()
    );
    assert!(
        RenderOptions {
            colormap: Some("not_a_cmap".into()),
            ..Default::default()
        }
        .into_render_plan(|| 1)
        .is_err()
    );
    assert!(
        RenderOptions {
            expression: Some("   ".into()),
            ..Default::default()
        }
        .into_render_plan(|| 1)
        .is_err()
    );
}

#[test]
fn quality_and_color_formula_propagate() {
    let plan = RenderOptions {
        format: Some("jpeg".into()),
        jpeg_quality: Some(92),
        color_formula: Some("Gamma RGB 1.8".into()),
        resample: Some("lanczos".into()),
        unscale: true,
        nodata: Some(-9999.0),
        ..Default::default()
    }
    .into_render_plan(|| 3)
    .unwrap();

    assert!(matches!(
        plan.format,
        TilerOutputFormat::Raster(OutputFormat::Jpeg { quality: 92 })
    ));
    assert_eq!(plan.resample, ResampleMode::Lanczos);
    assert!(plan.unscale);
    assert_eq!(plan.nodata_override, Some(-9999.0));
    assert!(plan.color_formula.is_some());
}

#[cfg(feature = "expr-vm")]
#[test]
fn into_read_opts_matches_render_options() {
    let opts = RenderOptions {
        expression: Some("b1+1;b2*2".into()),
        resample: Some("cubic".into()),
        unscale: true,
        nodata: Some(0.0),
        ..Default::default()
    };
    let ro = opts.into_read_opts().unwrap();
    assert_eq!(ro.resample, ResampleMode::Cubic);
    assert!(ro.unscale);
    assert_eq!(ro.nodata_override, Some(0.0));
    assert!(matches!(ro.bands, BandSelection::ExprMulti(ref v) if v.len() == 2));

    let speckle_ro = RenderOptions {
        algorithm: Some("gamma_map".into()),
        bands: Some(vec![1, 2]),
        ..Default::default()
    }
    .into_read_opts()
    .unwrap();
    assert!(matches!(
        speckle_ro.bands,
        BandSelection::Speckle {
            ref bands_1based,
            algorithm: SpeckleAlgorithm::GammaMap { window: 7, .. },
            post: None,
        } if bands_1based == &[1, 2]
    ));
}

#[cfg(feature = "expr-vm")]
#[test]
fn into_read_opts_algorithm_precedence_and_unsupported_ops() {
    // DEM algorithm alone -> NotImplemented (cannot be represented in ReadOpts).
    let slope_err = RenderOptions {
        algorithm: Some("slope".into()),
        ..Default::default()
    }
    .into_read_opts()
    .unwrap_err();
    assert!(
        matches!(slope_err, TilerError::NotImplemented(_)),
        "expected NotImplemented for DEM algorithm, got {slope_err:?}"
    );

    // DEM algorithm + pre-DEM expression -> NotImplemented (algorithm checked before expression).
    let slope_expr_err = RenderOptions {
        algorithm: Some("slope".into()),
        expression: Some("b1*0.3048".into()),
        ..Default::default()
    }
    .into_read_opts()
    .unwrap_err();
    assert!(
        matches!(slope_expr_err, TilerError::NotImplemented(_)),
        "expected NotImplemented for DEM + expression, got {slope_expr_err:?}"
    );

    // Unknown algorithm -> BadRequest.
    let unknown_err = RenderOptions {
        algorithm: Some("unknown".into()),
        ..Default::default()
    }
    .into_read_opts()
    .unwrap_err();
    assert!(
        matches!(unknown_err, TilerError::BadRequest(_)),
        "expected BadRequest for unknown algorithm, got {unknown_err:?}"
    );

    // Speckle filter + compatible post-speckle SpectralExpr preserves both stages.
    let speckle_post = RenderOptions {
        algorithm: Some("gamma_map".into()),
        expression: Some("sar_rgb".into()),
        bands: Some(vec![1, 2]),
        ..Default::default()
    }
    .into_read_opts()
    .unwrap();
    assert!(matches!(
        speckle_post.bands,
        BandSelection::Speckle {
            ref bands_1based,
            algorithm: SpeckleAlgorithm::GammaMap { window: 7, .. },
            post: Some(SpectralExpr::SarRgb),
        } if bands_1based == &[1, 2]
    ));

    // Speckle filter + post-speckle preset with no explicit bands must default to
    // `required_bands()` identically in both `into_read_opts()` and `into_render_plan()`.
    let speckle_default_opts = RenderOptions {
        algorithm: Some("gamma_map".into()),
        expression: Some("sar_rgb".into()),
        ..Default::default()
    };
    let read_default = speckle_default_opts.into_read_opts().unwrap();
    let render_default = speckle_default_opts.into_render_plan(|| 2).unwrap();
    assert!(matches!(
        read_default.bands,
        BandSelection::Speckle {
            ref bands_1based,
            post: Some(SpectralExpr::SarRgb),
            ..
        } if bands_1based == &[1, 2]
    ));
    assert!(matches!(
        render_default.style,
        RenderStyle::Speckle {
            ref bands_1based,
            post: Some(SpectralExpr::SarRgb),
            ..
        } if bands_1based == &[1, 2]
    ));

    // Short explicit speckle bands for a multi-band post-preset -> BadRequest on both paths;
    // surplus explicit bands truncate to `required_bands()`.
    let short_speckle = RenderOptions {
        algorithm: Some("gamma_map".into()),
        expression: Some("sar_rgb".into()),
        bands: Some(vec![4]),
        ..Default::default()
    };
    assert!(matches!(
        short_speckle.into_read_opts(),
        Err(TilerError::BadRequest(_))
    ));
    assert!(matches!(
        short_speckle.into_render_plan(|| 4),
        Err(TilerError::BadRequest(_))
    ));

    let surplus_speckle = RenderOptions {
        algorithm: Some("gamma_map".into()),
        expression: Some("sar_rgb".into()),
        bands: Some(vec![2, 3, 4]),
        ..Default::default()
    };
    assert!(matches!(
        surplus_speckle.into_read_opts().unwrap().bands,
        BandSelection::Speckle { ref bands_1based, .. } if bands_1based == &[2, 3]
    ));
    assert!(matches!(
        surplus_speckle.into_render_plan(|| 4).unwrap().style,
        RenderStyle::Speckle { ref bands_1based, .. } if bands_1based == &[2, 3]
    ));

    // Speckle filter + non-preset expression -> BadRequest (matches resolve_style).
    let bad_post_err = RenderOptions {
        algorithm: Some("gamma_map".into()),
        expression: Some("b1 + 1".into()),
        ..Default::default()
    }
    .into_read_opts()
    .unwrap_err();
    assert!(
        matches!(bad_post_err, TilerError::BadRequest(_)),
        "expected BadRequest for unsupported post-speckle expression, got {bad_post_err:?}"
    );

    // Standalone multi-band preset `sar_rgb` (or inside `;`-separated list) -> NotImplemented.
    for expr in ["sar_rgb", "sarrgb", "dualpol", "b1;sar_rgb"] {
        let err = RenderOptions {
            expression: Some(expr.into()),
            ..Default::default()
        }
        .into_read_opts()
        .unwrap_err();
        assert!(
            matches!(err, TilerError::NotImplemented(_)),
            "expected NotImplemented for expression '{expr}', got {err:?}"
        );
    }
}

#[test]
fn optional_encoders_report_features_or_use_quality_overrides() {
    let parse = |name| parse_output_format_with_quality(name, Some(71), Some(84.0));
    if cfg!(all(feature = "avif-encode", not(target_arch = "wasm32"))) {
        assert!(matches!(
            parse("avif").unwrap(),
            TilerOutputFormat::Raster(OutputFormat::Avif { quality: 71, .. })
        ));
    } else {
        assert!(
            parse(" AVIF ")
                .unwrap_err()
                .to_string()
                .contains("requires the 'avif-encode' feature")
        );
    }
    if crate::JXL_ENCODE_ENABLED {
        assert!(matches!(
            parse("jxl").unwrap(),
            TilerOutputFormat::Raster(OutputFormat::Jxl {
                quality: Some(84.0),
                lossless: false,
                ..
            })
        ));
    } else {
        assert!(
            parse(" JXL ")
                .unwrap_err()
                .to_string()
                .contains("requires the 'jxl-encode' feature")
        );
    }
}

#[cfg(feature = "expr-vm")]
#[test]
fn default_and_preset_bands_skip_alpha() {
    use crate::output::select::DefaultBands;
    let layout = |bands: u16, extra: Vec<u16>| {
        let ifd = cogzilla_tiff::fixture::IfdMetaBuilder::new(4, 4)
            .bands(bands)
            .extra_samples(extra)
            .build();
        DefaultBands::of(&ifd)
    };
    let gray = layout(3, vec![2, 0]);
    let style = |expression: Option<&str>, bands: DefaultBands| {
        RenderOptions {
            expression: expression.map(str::to_string),
            ..Default::default()
        }
        .resolve_style(|| bands)
    };
    match style(Some("sar_rgb"), gray).unwrap() {
        RenderStyle::SarRgb { bands_1based, .. } => assert_eq!(bands_1based, [1, 3]),
        other => panic!("{other:?}"),
    }
    for (expr, used) in [("ndwi", [1, 3]), ("b1/b2", [1, 2])] {
        match style(Some(expr), gray).unwrap() {
            RenderStyle::ExprVm { prog, .. } => assert_eq!(prog.used_bands, used, "{expr}"),
            other => panic!("{other:?}"),
        }
    }
    let err = style(Some("bsi"), layout(4, vec![2])).unwrap_err();
    assert!(err.to_string().contains("requires 4 bands, got 3"), "{err}");
    // Two data bands and alpha are not a picture.
    assert!(!matches!(
        style(None, gray).unwrap(),
        RenderStyle::Rgb { .. }
    ));
    match style(None, layout(4, vec![2, 0, 0])).unwrap() {
        RenderStyle::Rgb { bands_1based, .. } => assert_eq!(bands_1based, [1, 3, 4]),
        other => panic!("{other:?}"),
    }
}

#[cfg(feature = "expr-vm")]
#[test]
fn presets_read_chosen_bands_and_refuse_too_few() {
    let opts = |expression: &str, bands: &[u16]| RenderOptions {
        expression: Some(expression.into()),
        bands: Some(bands.to_vec()),
        ..Default::default()
    };
    for expr in ["ndwi", "sar_rgb", "ndwi;b1"] {
        let err = opts(expr, &[5]).resolve_style(|| 6).unwrap_err();
        let few = err.to_string().contains("requires 2 bands, got 1");
        assert!(few && matches!(err, TilerError::BadRequest(_)), "{err}");
    }
    assert!(opts("ndwi", &[5]).into_read_opts().is_err());
    match opts("ndwi", &[5, 1]).resolve_style(|| 6).unwrap() {
        RenderStyle::ExprVm { prog, .. } => assert_eq!(prog.used_bands, [5, 1]),
        other => panic!("{other:?}"),
    }
}
