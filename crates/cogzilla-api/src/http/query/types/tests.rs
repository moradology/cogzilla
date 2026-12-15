use super::*;
use crate::http::query::parse_query;
use cogzilla_tiff::{Compression, Predictor};
use cogzilla_tiler::style::resolve::{PERCENTILE_RESCALE_ERR, numeric_rescale_at};

fn empty_query() -> ParsedQuery {
    parse_query(None)
}

#[test]
fn rescale_spec_helpers() {
    let num = RescaleSpec::Numeric(0.0, 255.0);
    assert!(!num.is_percentile());
    assert_eq!(num.as_numeric(), Some((0.0, 255.0)));

    let pct = RescaleSpec::Percentile(2.0, 98.0);
    assert!(pct.is_percentile());
    assert_eq!(pct.as_numeric(), None);
}

#[test]
fn has_explicit_tile_size_detects_all_size_keys() {
    let mut pq = empty_query();
    assert!(!pq.has_explicit_tile_size());

    pq.keys = vec![
        "assets".into(),
        "bidx".into(),
        "width".into(),
        "height".into(),
    ];
    assert!(!pq.has_explicit_tile_size());

    for key in ["tile_size", "tilesize", "size", "scale"] {
        pq.keys = vec!["assets".into(), key.into()];
        assert!(pq.has_explicit_tile_size(), "expected true for key '{key}'");
    }
}

#[cfg(feature = "pgstac")]
#[test]
fn forget_asset_entries_clears_structured_entries_but_keeps_asset_names() {
    let mut pq = empty_query();
    pq.assets = vec!["red".into(), "nir".into()];
    pq.asset_entries.push(AssetEntry {
        name: "red".into(),
        ..Default::default()
    });
    pq.asset_bidx_by_name.push(("red".into(), vec![1]));

    pq.forget_asset_entries();

    assert!(pq.asset_entries.is_empty());
    assert!(pq.asset_bidx_by_name.is_empty());
    assert_eq!(pq.assets, vec!["red".to_string(), "nir".to_string()]);
}

#[test]
fn has_temporal_windows_covers_named_and_repeatable_slots() {
    let pq = empty_query();
    assert!(!pq.has_temporal_windows());

    let mut single_dt = empty_query();
    single_dt.datetimes = vec!["2023-01-01T00:00:00Z".into()];
    assert!(!single_dt.has_temporal_windows());

    let mut two_dt = empty_query();
    two_dt.datetimes = vec!["2023-01-01T00:00:00Z".into(), "2023-06-01T00:00:00Z".into()];
    assert!(two_dt.has_temporal_windows());

    for set_slot in [
        |q: &mut ParsedQuery| q.datetime_a = Some("2023-01-01T00:00:00Z".into()),
        |q: &mut ParsedQuery| q.datetime_b = Some("2023-02-01T00:00:00Z".into()),
        |q: &mut ParsedQuery| q.datetime_c = Some("2023-03-01T00:00:00Z".into()),
        |q: &mut ParsedQuery| q.datetime_d = Some("2023-04-01T00:00:00Z".into()),
    ] {
        let mut q = empty_query();
        set_slot(&mut q);
        assert!(q.has_temporal_windows());
    }
}

#[test]
fn temporal_windows_validates_named_and_repeatable_forms() {
    // Empty / single datetime -> empty Vec
    assert_eq!(empty_query().temporal_windows().unwrap(), vec![]);
    let mut single = empty_query();
    single.datetimes = vec!["2023-01-01T00:00:00Z".into()];
    assert_eq!(single.temporal_windows().unwrap(), vec![]);

    // Valid named windows (a..=d) preserve per-window pixel_selection
    let mut named = empty_query();
    named.datetime_a = Some("2023-01-01T00:00:00Z/2023-03-01T00:00:00Z".into());
    named.datetime_b = Some("2023-04-01T00:00:00Z/2023-06-01T00:00:00Z".into());
    named.datetime_c = Some("2023-07-01T00:00:00Z/2023-09-01T00:00:00Z".into());
    named.pixel_selection_a = Some(Selection::First);
    named.pixel_selection_b = Some(Selection::Median);
    let windows = named.temporal_windows().unwrap();
    assert_eq!(
        windows,
        vec![
            EpochWindow {
                datetime: "2023-01-01T00:00:00Z/2023-03-01T00:00:00Z".into(),
                pixel_selection: Some(Selection::First),
            },
            EpochWindow {
                datetime: "2023-04-01T00:00:00Z/2023-06-01T00:00:00Z".into(),
                pixel_selection: Some(Selection::Median),
            },
            EpochWindow {
                datetime: "2023-07-01T00:00:00Z/2023-09-01T00:00:00Z".into(),
                pixel_selection: None,
            },
        ]
    );

    // Only datetime_a -> error
    let mut only_a = empty_query();
    only_a.datetime_a = Some("2023-01-01T00:00:00Z".into());
    let err = only_a.temporal_windows().unwrap_err();
    assert!(
        err.to_string()
            .contains("requires both datetime_a and datetime_b"),
        "{err}"
    );

    // Gap (datetime_a + datetime_c without datetime_b) -> error
    let mut gap = empty_query();
    gap.datetime_a = Some("2023-01-01T00:00:00Z".into());
    gap.datetime_c = Some("2023-03-01T00:00:00Z".into());
    let err = gap.temporal_windows().unwrap_err();
    assert!(err.to_string().contains("contiguous"), "{err}");

    // Mixing named with repeatable datetimes -> error
    let mut mixed = empty_query();
    mixed.datetime_a = Some("2023-01-01T00:00:00Z".into());
    mixed.datetimes = vec!["2023-02-01T00:00:00Z".into(), "2023-03-01T00:00:00Z".into()];
    let err = mixed.temporal_windows().unwrap_err();
    assert!(err.to_string().contains("cannot mix"), "{err}");

    // Valid repeatable datetimes pick up pixel_selection_a/b
    let mut rep = empty_query();
    rep.datetimes = vec![
        "2023-01-01T00:00:00Z/..".into(),
        "../2023-12-31T00:00:00Z".into(),
    ];
    rep.pixel_selection_b = Some(Selection::Mean);
    let windows = rep.temporal_windows().unwrap();
    assert_eq!(windows.len(), 2);
    assert_eq!(windows[0].pixel_selection, None);
    assert_eq!(windows[1].pixel_selection, Some(Selection::Mean));

    // Too many repeatable datetimes (> 4) -> error
    let mut too_many = empty_query();
    too_many.datetimes = vec!["2023-01-01T00:00:00Z".into(); 5];
    let err = too_many.temporal_windows().unwrap_err();
    assert!(
        err.to_string()
            .contains("too many temporal windows (5; max 4)"),
        "{err}"
    );

    // Invalid datetime in repeatable list reports 1-based window index
    let mut bad_dt = empty_query();
    bad_dt.datetimes = vec!["2023-01-01T00:00:00Z".into(), "not-a-date".into()];
    let err = bad_dt.temporal_windows().unwrap_err();
    assert!(err.to_string().contains("temporal window t2"), "{err}");
}

#[test]
fn geotiff_write_options_and_ortho_options_map_fields() {
    let mut pq = empty_query();
    pq.tiff_compression = Compression::Deflate;
    pq.tiff_predictor = Some(Predictor::HorizontalInt);
    pq.tiff_tiled = false;
    pq.tiff_tile_size = None;
    pq.tiff_overviews = false;
    let opts = pq.geotiff_write_options();
    assert_eq!(opts.compression, Compression::Deflate);
    assert_eq!(opts.predictor, Some(Predictor::HorizontalInt));
    assert_eq!(opts.tile_size, None);
    assert!(!opts.overviews);

    // tiff_tiled=true defaults tile_size to 256
    pq.tiff_tiled = true;
    assert_eq!(pq.geotiff_write_options().tile_size, Some(256));

    // explicit tiff_tile_size overrides the 256 default
    pq.tiff_tile_size = Some(512);
    pq.tiff_overviews = true;
    let opts = pq.geotiff_write_options();
    assert_eq!(opts.tile_size, Some(512));
    assert!(opts.overviews);

    // ortho_options forwards all RPC/DEM fields
    pq.rpc_override = Some(true);
    pq.rpc_height = Some(123.5);
    pq.dem_url = Some("https://example.invalid/dem.tif".into());
    pq.rpc_height_offset = -12.25;
    let ortho = pq.ortho_options();
    assert_eq!(ortho.rpc_override, Some(true));
    assert_eq!(ortho.rpc_height, Some(123.5));
    assert_eq!(
        ortho.dem_url.as_deref(),
        Some("https://example.invalid/dem.tif")
    );
    assert_eq!(ortho.rpc_height_offset, -12.25);
}

#[test]
fn parse_color_formula_accepts_valid_and_rejects_invalid() {
    let mut pq = empty_query();
    assert!(pq.parse_color_formula().unwrap().is_none());

    pq.color_formula = Some("Gamma RGB 1.5".into());
    assert!(pq.parse_color_formula().unwrap().is_some());

    pq.color_formula = Some("NotARealOp RGB 1.5".into());
    assert!(matches!(
        pq.parse_color_formula(),
        Err(TilerError::BadRequest(_))
    ));
}

#[test]
fn numeric_rescale_extractors_handle_empty_numeric_and_percentile() {
    let mut pq = empty_query();
    assert!(!pq.has_percentile_rescale());
    assert_eq!(numeric_rescale_at(&pq.rescale, 0).unwrap(), None);
    assert_eq!(pq.numeric_rescales().unwrap(), vec![]);
    assert!(pq.numeric_rescale_pairs().is_ok());

    pq.rescale = vec![
        RescaleSpec::Numeric(0.0, 100.0),
        RescaleSpec::Numeric(10.0, 200.0),
    ];
    assert!(!pq.has_percentile_rescale());
    assert_eq!(
        numeric_rescale_at(&pq.rescale, 0).unwrap(),
        Some((0.0, 100.0))
    );
    assert_eq!(
        numeric_rescale_at(&pq.rescale, 1).unwrap(),
        Some((10.0, 200.0))
    );
    assert_eq!(numeric_rescale_at(&pq.rescale, 2).unwrap(), None);
    assert_eq!(
        pq.numeric_rescales().unwrap(),
        vec![(0.0, 100.0), (10.0, 200.0)]
    );
    assert!(pq.numeric_rescale_pairs().is_ok());

    pq.rescale = vec![
        RescaleSpec::Numeric(0.0, 100.0),
        RescaleSpec::Percentile(2.0, 98.0),
    ];
    assert!(pq.has_percentile_rescale());
    assert_eq!(
        numeric_rescale_at(&pq.rescale, 0).unwrap(),
        Some((0.0, 100.0))
    );
    assert!(matches!(
        numeric_rescale_at(&pq.rescale, 1),
        Err(TilerError::BadRequest(_))
    ));
    assert!(matches!(
        pq.numeric_rescales(),
        Err(TilerError::BadRequest(_))
    ));
    assert_eq!(
        pq.numeric_rescale_pairs().unwrap_err(),
        PERCENTILE_RESCALE_ERR
    );
}

#[test]
fn parse_bool_and_parse_bool_encoded_cover_all_tokens() {
    for truthy in [
        "true", "TRUE", "1", "yes", "Yes", "on", "ON", "t", "T", "y", "Y",
    ] {
        assert_eq!(parse_bool(truthy), Some(true), "{truthy}");
    }
    for falsy in [
        "false", "FALSE", "0", "no", "No", "off", "OFF", "f", "F", "n", "N",
    ] {
        assert_eq!(parse_bool(falsy), Some(false), "{falsy}");
    }
    for invalid in ["", "2", "maybe", " true ", "false "] {
        assert_eq!(parse_bool(invalid), None, "{invalid}");
    }

    assert_eq!(parse_bool_encoded("%20true%20"), Some(true));
    assert_eq!(parse_bool_encoded("%66alse"), Some(false));
    assert_eq!(parse_bool_encoded("%20NO%09"), Some(false));
    assert_eq!(parse_bool_encoded("%20invalid%20"), None);
}

#[test]
fn parse_nodata_value_handles_special_floats_and_rejects_bad_input() {
    assert!(parse_nodata_value("nan").unwrap().is_nan());
    assert!(parse_nodata_value(" NaN ").unwrap().is_nan());
    assert_eq!(parse_nodata_value("inf"), Some(f64::INFINITY));
    assert_eq!(parse_nodata_value("+INF"), Some(f64::INFINITY));
    assert_eq!(parse_nodata_value("-inf"), Some(f64::NEG_INFINITY));
    assert_eq!(parse_nodata_value("0"), Some(0.0));
    assert_eq!(parse_nodata_value(" -9999.5 "), Some(-9999.5));

    assert_eq!(parse_nodata_value("infinity"), None);
    assert_eq!(parse_nodata_value(""), None);
    assert_eq!(parse_nodata_value("abc"), None);
}

#[test]
fn parse_histogram_bins_spec_validates_counts_and_edges() {
    assert_eq!(
        parse_histogram_bins_spec("10", 1000, 1001, true),
        Ok(HistogramBinsSpec::Count(
            cogzilla_tiler::HistogramBins::new(10).unwrap()
        ))
    );
    assert_eq!(
        parse_histogram_bins_spec(" 1 ", 1000, 1001, true),
        Ok(HistogramBinsSpec::Count(
            cogzilla_tiler::HistogramBins::new(1).unwrap()
        ))
    );
    assert_eq!(
        parse_histogram_bins_spec("100", 100, 101, true),
        Ok(HistogramBinsSpec::Count(
            cogzilla_tiler::HistogramBins::new(100).unwrap()
        ))
    );
    assert!(parse_histogram_bins_spec("0", 1000, 1001, true).is_err());
    assert!(parse_histogram_bins_spec("101", 100, 101, true).is_err());
    assert!(parse_histogram_bins_spec("-5", 1000, 1001, true).is_err());
    assert!(parse_histogram_bins_spec("abc", 1000, 1001, true).is_err());

    assert_eq!(
        parse_histogram_bins_spec("[0, 10, 20]", 1000, 1001, true),
        Ok(HistogramBinsSpec::Edges(vec![0.0, 10.0, 20.0]))
    );
    assert_eq!(
        parse_histogram_bins_spec("0,10,10", 1000, 1001, false),
        Ok(HistogramBinsSpec::Edges(vec![0.0, 10.0, 10.0]))
    );
    assert!(parse_histogram_bins_spec("0,10,10", 1000, 1001, true).is_err());
    assert!(parse_histogram_bins_spec("10,5", 1000, 1001, false).is_err());
    assert!(parse_histogram_bins_spec("5,", 1000, 1001, true).is_err());
    assert!(parse_histogram_bins_spec("0,1,2,3", 1000, 3, true).is_err());
    assert!(parse_histogram_bins_spec("0,nan,10", 1000, 1001, true).is_err());
    assert!(parse_histogram_bins_spec("0,inf", 1000, 1001, true).is_err());
}

#[test]
fn parse_histogram_range_spec_and_strict() {
    assert_eq!(parse_histogram_range_spec("0,100", false), Ok((0.0, 100.0)));
    assert_eq!(
        parse_histogram_range_spec("[ -5.5 , 12.5 ]", false),
        Ok((-5.5, 12.5))
    );
    assert!(parse_histogram_range_spec("5,5", false).is_err());
    assert_eq!(parse_histogram_range_spec("5,5", true), Ok((5.0, 5.0)));
    assert!(parse_histogram_range_spec("10,5", true).is_err());
    assert!(parse_histogram_range_spec("0,10,20", false).is_err());
    assert!(parse_histogram_range_spec("10", false).is_err());
    assert!(parse_histogram_range_spec("0,inf", false).is_err());

    assert_eq!(
        parse_histogram_range_strict("0,100", false),
        Ok((0.0, 100.0))
    );
    assert_eq!(parse_histogram_range_strict("5,5", true), Ok((5.0, 5.0)));
    assert!(parse_histogram_range_strict("5,5", false).is_err());
    assert!(parse_histogram_range_strict("[0,100]", false).is_err());
    assert!(parse_histogram_range_strict("0, 100", false).is_err());
    assert!(parse_histogram_range_strict("0,10,20", false).is_err());
    assert!(parse_histogram_range_strict("10", false).is_err());
}

#[test]
fn validate_stac_datetime_range_accepts_rfc3339_and_open_intervals() {
    for valid in [
        "2023-01-15T00:00:00Z",
        " 2023-06-01T12:30:00+02:00 ",
        "2023-01-01T00:00:00Z/2023-12-31T23:59:59Z",
        "2023-01-01T00:00:00Z/..",
        "../2023-12-31T23:59:59Z",
        "2023-01-01T00:00:00Z/",
        "/2023-12-31T23:59:59Z",
    ] {
        assert!(
            validate_stac_datetime_range(valid),
            "expected valid: {valid}"
        );
    }

    for invalid in [
        "",
        "   ",
        "..",
        "../..",
        "/",
        "../",
        "/..",
        "not-a-date",
        "2023-01-01T00:00:00Z/not-a-date",
        "2023-01-01T00:00:00Z/2023-06-01T00:00:00Z/2023-12-31T00:00:00Z",
    ] {
        assert!(
            !validate_stac_datetime_range(invalid),
            "expected invalid: {invalid}"
        );
    }
}

#[test]
fn parse_resample_mode_covers_all_modes_and_rejects_unknown() {
    let cases = [
        ("nearest", ResampleMode::Nearest),
        ("bilinear", ResampleMode::Bilinear),
        ("cubic", ResampleMode::Cubic),
        ("cubic_spline", ResampleMode::CubicSpline),
        ("cubicspline", ResampleMode::CubicSpline),
        ("lanczos", ResampleMode::Lanczos),
        ("average", ResampleMode::Average),
        ("mode", ResampleMode::Mode),
        ("gauss", ResampleMode::Gauss),
        ("rms", ResampleMode::Rms),
        ("min", ResampleMode::Min),
        ("max", ResampleMode::Max),
        ("med", ResampleMode::Med),
        ("q1", ResampleMode::Q1),
        ("q3", ResampleMode::Q3),
        ("sum", ResampleMode::Sum),
    ];
    for (raw, expected) in cases {
        assert_eq!(parse_resample_mode(raw), Some(expected), "{raw}");
    }
    assert_eq!(parse_resample_mode("NEAREST"), None);
    assert_eq!(parse_resample_mode("unknown"), None);
    assert_eq!(parse_resample_mode(""), None);
}

#[test]
fn parse_resample_mode_strict_enforces_parameter_specific_allowlists() {
    use super::super::dialect::parse_resample_mode_strict;
    // cubicspline alias is rejected for both parameters, while cubic_spline is accepted
    assert_eq!(
        parse_resample_mode_strict("resampling", "cubicspline"),
        None
    );
    assert_eq!(parse_resample_mode_strict("reproject", "cubicspline"), None);
    assert_eq!(
        parse_resample_mode_strict("resampling", "cubic_spline"),
        Some(ResampleMode::CubicSpline)
    );
    assert_eq!(
        parse_resample_mode_strict("reproject", "cubic_spline"),
        Some(ResampleMode::CubicSpline)
    );

    // gauss is valid for resampling, rejected for reproject
    assert_eq!(
        parse_resample_mode_strict("resampling", "gauss"),
        Some(ResampleMode::Gauss)
    );
    assert_eq!(parse_resample_mode_strict("reproject", "gauss"), None);

    // warp-only aggregate modes are valid for reproject, rejected for resampling
    for (name, expected) in [
        ("max", ResampleMode::Max),
        ("min", ResampleMode::Min),
        ("med", ResampleMode::Med),
        ("q1", ResampleMode::Q1),
        ("q3", ResampleMode::Q3),
        ("sum", ResampleMode::Sum),
    ] {
        assert_eq!(
            parse_resample_mode_strict("reproject", name),
            Some(expected),
            "reproject/{name}"
        );
        assert_eq!(
            parse_resample_mode_strict("resampling", name),
            None,
            "resampling/{name}"
        );
    }

    // common modes accepted for both
    for name in [
        "nearest", "bilinear", "cubic", "lanczos", "average", "mode", "rms",
    ] {
        assert!(
            parse_resample_mode_strict("resampling", name).is_some(),
            "resampling/{name}"
        );
        assert!(
            parse_resample_mode_strict("reproject", name).is_some(),
            "reproject/{name}"
        );
    }
    assert_eq!(parse_resample_mode_strict("resampling", "invalid"), None);
    assert_eq!(parse_resample_mode_strict("reproject", "invalid"), None);
}
