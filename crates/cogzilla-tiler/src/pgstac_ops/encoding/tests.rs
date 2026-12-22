use super::*;
use cogzilla_kernel::{ColorFormula, ColormapName, DemAlgorithm, SpectralExpr};
use cogzilla_raster::SpeckleAlgorithm;

#[test]
fn mosaic_colormap_parse_handles_empty_invalid_overflow_and_every_byte() {
    assert!(MosaicColormap::parse("{not valid json").is_err());
    assert!(MosaicColormap::parse("{}").unwrap().is_none());
    assert!(MosaicColormap::parse("[]").unwrap().is_none());

    // > MAX_COLORMAP_INTERVALS intervals must be rejected.
    let too_many: Vec<serde_json::Value> = (0..=MAX_COLORMAP_INTERVALS)
        .map(|i| serde_json::json!([[i, i + 1], [1, 2, 3, 255]]))
        .collect();
    let err = MosaicColormap::parse(&serde_json::to_string(&too_many).unwrap()).unwrap_err();
    assert!(matches!(err, TilerError::BadRequest(_)));

    // Sparse discrete object: every_byte is false.
    let sparse = MosaicColormap::parse(r#"{"1": [10, 20, 30, 255], "300": [40, 50, 60, 255]}"#)
        .unwrap()
        .expect("sparse colormap");
    assert!(!sparse.every_byte);

    // Full 0..256 discrete object: every_byte is true.
    let mut full_obj = serde_json::Map::new();
    for k in 0..256u16 {
        full_obj.insert(k.to_string(), serde_json::json!([k, 0, 255 - k, 255]));
    }
    let full = MosaicColormap::parse(&serde_json::Value::Object(full_obj).to_string())
        .unwrap()
        .expect("full byte colormap");
    assert!(full.every_byte);
}

#[test]
fn mosaic_colormap_colour_discrete_and_intervals() {
    // Sparse discrete: integer <256, integer >=256 (extra), fractional -> NOTHING, scaled.
    let sparse = MosaicColormap::parse(
        r#"{"1": [10, 20, 30, 255], "300": [40, 50, 60, 255], "255": [7, 8, 9, 255]}"#,
    )
    .unwrap()
    .unwrap();
    assert_eq!(sparse.colour(1.0, None), [10, 20, 30, 255]);
    assert_eq!(sparse.colour(300.0, None), [40, 50, 60, 255]);
    assert_eq!(sparse.colour(1.5, None), [0, 0, 0, 0]);
    assert_eq!(sparse.colour(999.0, None), [0, 0, 0, 0]);
    // Scaled maps 100.0 in (0.0, 100.0) -> byte 255 -> [7, 8, 9, 255].
    assert_eq!(sparse.colour(100.0, Some((0.0, 100.0))), [7, 8, 9, 255]);

    // Full 256-entry discrete wraps with rem_euclid(256) when unscaled.
    let mut full_obj = serde_json::Map::new();
    for k in 0..256u16 {
        full_obj.insert(k.to_string(), serde_json::json!([k, 1, 2, 255]));
    }
    let full = MosaicColormap::parse(&serde_json::Value::Object(full_obj).to_string())
        .unwrap()
        .unwrap();
    assert_eq!(full.colour(257.9, None), [1, 1, 2, 255]);
    assert_eq!(full.colour(-1.0, None), [255, 1, 2, 255]);

    // Intervals: half-open [low, high), overlapping picks the last matching span.
    let intervals =
        MosaicColormap::parse(r#"[[[0, 10], [255, 0, 0, 255]], [[5, 20], [0, 255, 0, 255]]]"#)
            .unwrap()
            .unwrap();
    assert!(!intervals.every_byte);
    assert_eq!(intervals.colour(2.0, None), [255, 0, 0, 255]);
    assert_eq!(intervals.colour(7.0, None), [0, 255, 0, 255]);
    assert_eq!(intervals.colour(20.0, None), [0, 0, 0, 0]);
    assert_eq!(intervals.colour(-1.0, None), [0, 0, 0, 0]);
    // Scaled interval lookup: 0.0 in (0.0, 255.0) -> 0.0 -> [255, 0, 0, 255].
    assert_eq!(intervals.colour(0.0, Some((0.0, 255.0))), [255, 0, 0, 255]);
}

#[test]
fn map_after_formula_take_and_colour_and_one_grey_band() {
    let formula = "gamma rgb 2".parse::<ColorFormula>().unwrap();

    // Single Grayscale -> None; one_grey_band -> true.
    let mut single_grey = RenderStyle::SingleBand {
        band_1based: 1,
        rescale: (0.0, 255.0),
        colormap: ColormapName::Grayscale,
    };
    assert!(one_grey_band(&single_grey));
    assert!(MapAfterFormula::take(&formula, &mut single_grey).is_none());

    // Single Viridis -> Some, mutates colormap to Grayscale.
    let mut single_viridis = RenderStyle::SingleBand {
        band_1based: 1,
        rescale: (0.0, 255.0),
        colormap: ColormapName::Viridis,
    };
    assert!(!one_grey_band(&single_viridis));
    let maf = MapAfterFormula::take(&formula, &mut single_viridis).expect("take viridis");
    assert!(one_grey_band(&single_viridis));
    assert_eq!(maf.colormap, ColormapName::Viridis);

    // Apply colour: opaque pixel maps through levels + LUT; transparent pixel untouched.
    let mut rgba = vec![128, 128, 128, 255, 99, 88, 77, 0];
    maf.colour(&mut rgba);
    let expected_level = maf.levels[128];
    let expected_rgb = ColormapName::Viridis.lut().rgb_table()[usize::from(expected_level)];
    assert_eq!(
        &rgba[0..4],
        &[expected_rgb[0], expected_rgb[1], expected_rgb[2], 255]
    );
    assert_eq!(&rgba[4..8], &[99, 88, 77, 0]);

    // RGB -> None and not one_grey_band.
    let mut rgb = RenderStyle::Rgb {
        require_all_valid: false,
        bands_1based: [1, 2, 3],
        rescale_min: [0.0; 3],
        rescale_max: [255.0; 3],
    };
    assert!(!one_grey_band(&rgb));
    assert!(MapAfterFormula::take(&formula, &mut rgb).is_none());

    // DEM: non-colorized (Slope) vs colorized RGBA (Terrarium).
    let mut dem_slope = RenderStyle::Dem {
        band_1based: 1,
        algorithm: DemAlgorithm::Slope { z_factor: 1.0 },
        rescale: (0.0, 90.0),
        colormap: ColormapName::Plasma,
        math: None,
    };
    assert!(MapAfterFormula::take(&formula, &mut dem_slope).is_some());
    assert!(one_grey_band(&dem_slope));

    let mut dem_terrarium = RenderStyle::Dem {
        band_1based: 1,
        algorithm: DemAlgorithm::Terrarium {
            nodata_height: None,
        },
        rescale: (0.0, 1.0),
        colormap: ColormapName::Plasma,
        math: None,
    };
    assert!(MapAfterFormula::take(&formula, &mut dem_terrarium).is_none());
    assert!(!one_grey_band(&RenderStyle::Dem {
        band_1based: 1,
        algorithm: DemAlgorithm::Terrarium {
            nodata_height: None
        },
        rescale: (0.0, 1.0),
        colormap: ColormapName::Grayscale,
        math: None,
    }));

    // Speckle: SarRgb -> None; 3 bands post=None -> None; 1 band post=Db -> Some.
    let lee = SpeckleAlgorithm::Lee {
        window: 3,
        looks: 1.0,
        to_db: false,
    };
    let mut speckle_sar = RenderStyle::Speckle {
        bands_1based: vec![1, 2],
        algorithm: lee,
        post: Some(SpectralExpr::SarRgb),
        rescale_min: [0.0; 3],
        rescale_max: [1.0; 3],
        colormap: ColormapName::Viridis,
    };
    assert!(MapAfterFormula::take(&formula, &mut speckle_sar).is_none());

    let mut speckle_3 = RenderStyle::Speckle {
        bands_1based: vec![1, 2, 3],
        algorithm: lee,
        post: None,
        rescale_min: [0.0; 3],
        rescale_max: [1.0; 3],
        colormap: ColormapName::Viridis,
    };
    assert!(MapAfterFormula::take(&formula, &mut speckle_3).is_none());

    let mut speckle_1 = RenderStyle::Speckle {
        bands_1based: vec![1],
        algorithm: lee,
        post: Some(SpectralExpr::Db),
        rescale_min: [-20.0; 3],
        rescale_max: [0.0; 3],
        colormap: ColormapName::Viridis,
    };
    assert!(MapAfterFormula::take(&formula, &mut speckle_1).is_some());
    assert!(one_grey_band(&speckle_1));
}

#[test]
fn paint_bands_covers_one_two_three_and_invalid_band_counts() {
    let formula = "gamma rgb 2".parse::<ColorFormula>().unwrap();

    // 1-band without custom colormap (with and without formula).
    let sel1 = Selected {
        values: vec![0.0, 127.5, f32::NAN],
        bands: 1,
    };
    let rgba_gray = paint_bands(
        &sel1,
        3,
        &[(0.0, 255.0)],
        (0.0, 1.0),
        ColormapName::Grayscale,
        None,
        None,
    )
    .unwrap();
    assert_eq!(rgba_gray.len(), 12);
    assert_eq!(&rgba_gray[0..4], &[0, 0, 0, 255]);
    assert_eq!(rgba_gray[11], 0); // NaN -> transparent

    let rgba_formula = paint_bands(
        &sel1,
        3,
        &[(0.0, 255.0)],
        (0.0, 1.0),
        ColormapName::Grayscale,
        None,
        Some(&formula),
    )
    .unwrap();
    assert_ne!(rgba_formula[4], rgba_gray[4]);

    // 1-band with custom colormap (unscaled, with NaN staying transparent).
    let custom = MosaicColormap::parse(r#"{"0": [1, 2, 3, 255], "128": [4, 5, 6, 255]}"#)
        .unwrap()
        .unwrap();
    let sel_custom = Selected {
        values: vec![0.0, 128.0, f32::NAN],
        bands: 1,
    };
    let rgba_custom = paint_bands(
        &sel_custom,
        3,
        &[],
        (0.0, 255.0),
        ColormapName::Grayscale,
        Some(&custom),
        None,
    )
    .unwrap();
    assert_eq!(&rgba_custom[0..4], &[1, 2, 3, 255]);
    assert_eq!(&rgba_custom[4..8], &[4, 5, 6, 255]);
    assert_eq!(&rgba_custom[8..12], &[0, 0, 0, 0]);

    // 1-band with custom colormap + before_map formula.
    let custom_all = MosaicColormap::parse(r#"{"0": [9, 9, 9, 255], "255": [200, 100, 50, 255]}"#)
        .unwrap()
        .unwrap();
    let sel_cf = Selected {
        values: vec![0.0, 255.0],
        bands: 1,
    };
    let rgba_cf = paint_bands(
        &sel_cf,
        2,
        &[(0.0, 255.0)],
        (0.0, 255.0),
        ColormapName::Grayscale,
        Some(&custom_all),
        Some(&formula),
    )
    .unwrap();
    assert_eq!(&rgba_cf[0..4], &[9, 9, 9, 255]);
    assert_eq!(&rgba_cf[4..8], &[200, 100, 50, 255]);

    // 2-band encoding: [b0, b1, valid?255:0, 255].
    let sel2 = Selected {
        // band 0: [0.0, 255.0, NaN], band 1: [255.0, NaN, NaN]
        values: vec![0.0, 255.0, f32::NAN, 255.0, f32::NAN, f32::NAN],
        bands: 2,
    };
    let rgba2 = paint_bands(
        &sel2,
        3,
        &[(0.0, 255.0)],
        (0.0, 1.0),
        ColormapName::Grayscale,
        None,
        None,
    )
    .unwrap();
    assert_eq!(&rgba2[0..4], &[0, 255, 255, 255]);
    assert_eq!(&rgba2[4..8], &[255, 0, 255, 255]);
    assert_eq!(&rgba2[8..12], &[0, 0, 0, 255]);

    // 3-band RGB with per-band rescale.
    let sel3 = Selected {
        values: vec![10.0, 50.0, 100.0],
        bands: 3,
    };
    let rgba3 = paint_bands(
        &sel3,
        1,
        &[(0.0, 10.0), (0.0, 100.0), (0.0, 100.0)],
        (0.0, 1.0),
        ColormapName::Grayscale,
        None,
        None,
    )
    .unwrap();
    assert_eq!(rgba3[0], 255);
    assert!((i16::from(rgba3[1]) - 128).abs() <= 1);
    assert_eq!(rgba3[2], 255);
    assert_eq!(rgba3[3], 255);

    // Unsupported band count returns Err(count).
    let sel4 = Selected {
        values: vec![0.0; 4],
        bands: 4,
    };
    assert_eq!(
        paint_bands(
            &sel4,
            1,
            &[],
            (0.0, 1.0),
            ColormapName::Grayscale,
            None,
            None
        ),
        Err(4)
    );
}

#[test]
fn mosaic_colormap_linear_interpolates_direct_and_rescaled() {
    let direct = MosaicColormap::parse_with_options(
        r#"{"0.0": [0, 0, 0, 255], "10.0": [200, 100, 0, 255]}"#,
        false,
        true,
    )
    .unwrap()
    .unwrap();
    let mid = direct.colour(5.0, None);
    assert_eq!(mid, [100, 50, 0, 255]);

    let rescaled = MosaicColormap::parse_with_options(
        r#"{"0": [0, 0, 0, 255], "255": [255, 0, 0, 255]}"#,
        true,
        true,
    )
    .unwrap()
    .unwrap();
    let half = rescaled.colour(50.0, Some((0.0, 100.0)));
    assert!((i16::from(half[0]) - 128).abs() <= 1 && half[3] == 255);

    // Exact fractional stop interpolation: 50 over [0, 100] -> 127.5 between stops 127 and 128
    // must interpolate to [100, 50, 0, 255] (truncating to 127 would yield black [0, 0, 0, 255]).
    let fractional = MosaicColormap::parse_with_options(
        r#"{"127": [0, 0, 0, 255], "128": [200, 100, 0, 255]}"#,
        true,
        true,
    )
    .unwrap()
    .unwrap();
    assert_eq!(
        fractional.colour(50.0, Some((0.0, 100.0))),
        [100, 50, 0, 255]
    );
}
