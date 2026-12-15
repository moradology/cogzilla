use super::*;

#[test]
fn resolve_levels_clamps_before_256_check_and_rejects_tiny_increment() {
    let spec_ok = ContourExtractSpec::from_opts(Some(10.0), None, None).unwrap();
    let lvls = resolve_contour_levels(1005.0, 1055.0, &spec_ok).unwrap();
    assert_eq!(lvls, vec![1010.0, 1020.0, 1030.0, 1040.0, 1050.0]);

    // Unclamped default minz=-12000..maxz=8000 wouldn't cause false 400 when data spans 1005..1055!
    let lvls_clamped = resolve_contour_levels(
        1005.0,
        1055.0,
        &ContourExtractSpec::from_opts(Some(1.0), Some(-12000.0), Some(8000.0)).unwrap(),
    )
    .unwrap();
    assert_eq!(lvls_clamped.len(), 51);

    // Truly excessive (>256 active levels) MUST fail fast with clear error naming range & increment
    let err = resolve_contour_levels(
        0.0,
        500.0,
        &ContourExtractSpec::from_opts(Some(1.0), None, None).unwrap(),
    )
    .unwrap_err();
    assert!(matches!(err, TilerError::BadRequest(_)));
    assert!(err.to_string().contains("256"));
}

#[test]
fn unwrap_lon_continuously_handles_extreme_values_in_o1() {
    // Antimeridian continuity
    assert!((unwrap_lon_continuously(179.0, -179.0) - (-181.0)).abs() < 1e-12);
    assert!((unwrap_lon_continuously(-179.0, 179.0) - 181.0).abs() < 1e-12);
    // 0..360 domain
    assert!((unwrap_lon_continuously(359.0, 1.0) - (-1.0)).abs() < 1e-12);
    // Exact boundary +/-180
    assert_eq!(unwrap_lon_continuously(180.0, 0.0), 180.0);
    assert_eq!(unwrap_lon_continuously(-180.0, 0.0), -180.0);
    // Extreme magnitudes previously hung in an infinite while loop
    for huge in [1e30, -1e30, 1e100, -1e100, f64::MAX, f64::MIN] {
        let out = unwrap_lon_continuously(huge, 0.0);
        assert!(
            out.is_finite() && (-180.0..=180.0).contains(&out),
            "huge={huge} -> {out}"
        );
    }
    // Difference overflow (lon - prev_lon == inf)
    let diff_ovf = unwrap_lon_continuously(f64::MAX, -f64::MAX);
    assert!(diff_ovf.is_finite());
    // Non-finite inputs return immediately without hanging
    assert!(unwrap_lon_continuously(f64::NAN, 0.0).is_nan());
    assert!(unwrap_lon_continuously(f64::INFINITY, 0.0).is_infinite());
    assert_eq!(unwrap_lon_continuously(10.0, f64::NAN), 10.0);
}

#[test]
fn contour_extract_spec_rejects_non_finite_minz_maxz() {
    assert!(ContourExtractSpec::from_opts(Some(10.0), Some(f64::NAN), None).is_err());
    assert!(ContourExtractSpec::from_opts(Some(10.0), None, Some(f64::INFINITY)).is_err());
    assert!(
        ContourExtractSpec::from_opts(Some(10.0), Some(f64::NEG_INFINITY), Some(100.0)).is_err()
    );
    assert!(ContourExtractSpec::from_opts(Some(10.0), Some(100.0), Some(100.0)).is_ok());
}

#[test]
fn contour_extract_spec_enforces_custom_max_levels() {
    let spec = ContourExtractSpec {
        increment: 10.0,
        minz: None,
        maxz: None,
        max_levels: 3,
    };
    assert!(resolve_contour_levels(0.0, 20.0, &spec).is_ok());
    assert!(resolve_contour_levels(0.0, 50.0, &spec).is_err());
    assert!(resolve_isoband_breaks(0.0, 20.0, &spec).is_ok());
    assert!(resolve_isoband_breaks(0.0, 50.0, &spec).is_err());
}

#[test]
fn narrow_isoband_range_at_large_elevation() {
    let spec = ContourExtractSpec::from_opts(Some(1e-6), None, None).unwrap();
    let breaks = resolve_isoband_breaks(1024.0, 1024.000010, &spec).unwrap();
    assert_eq!(breaks.len(), 11);
    assert_eq!(breaks[0], 1024.0);
    assert_eq!(breaks[10], 1024.000010);
    assert!(breaks.windows(2).all(|pair| pair[0] < pair[1]));
}
