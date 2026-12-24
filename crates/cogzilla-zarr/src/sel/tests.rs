use super::*;
use crate::{ChunkKeyEncoding, Endianness, SampleType, ZarrVersion};

fn time_meta(units: &str, calendar: Option<&str>) -> ArrayMeta {
    let mut attributes = BTreeMap::new();
    attributes.insert("units".into(), Value::String(units.into()));
    if let Some(cal) = calendar {
        attributes.insert("calendar".into(), Value::String(cal.into()));
    }
    ArrayMeta {
        version: ZarrVersion::V3,
        shape: vec![6],
        chunk_shape: vec![6],
        dtype: SampleType::Int64,
        string_dtype: None,
        endianness: Endianness::Little,
        fill_value: None,
        fill_value_typed: None,
        codecs: vec![],
        chunk_key: ChunkKeyEncoding::Default { separator: '/' },
        dimension_names: Some(vec![Some("time".into())]),
        attributes,
        unreadable: None,
        cf_unsigned: false,
        stage_plan: None,
    }
}

#[test]
fn mixed_calendar_reform_and_signed_proleptic_year() {
    let cf = |units, cal| {
        CfTimeUnits::from_meta(&time_meta(units, Some(cal)))
            .unwrap()
            .unwrap()
    };
    let mixed = cf("days since 1582-10-04", "standard");
    assert_eq!(mixed.encode_iso("1582-10-15").unwrap(), 1.0);
    assert_eq!(
        mixed.decode_to_iso(1.0).as_deref(),
        Some("1582-10-15T00:00:00")
    );
    for day in 5..15 {
        assert!(mixed.encode_iso(&format!("1582-10-{day:02}")).is_err());
    }
    let leap = mixed.encode_iso("1500-02-29").unwrap();
    assert_eq!(
        mixed.decode_to_iso(leap).as_deref(),
        Some("1500-02-29T00:00:00")
    );
    let proleptic = cf("days since 0000-01-01", "proleptic_gregorian");
    assert_eq!(proleptic.encode_iso("-0001-12-31").unwrap(), -1.0);
    assert_eq!(
        proleptic.decode_to_iso(-1.0).as_deref(),
        Some("-0001-12-31T00:00:00")
    );
}

#[test]
fn decode_to_iso_returns_none_for_non_finite_and_out_of_range_values() {
    let cf_sec = CfTimeUnits::from_meta(&time_meta("seconds since 2000-01-01T00:00:01", None))
        .unwrap()
        .unwrap();
    assert_eq!(cf_sec.decode_to_iso(f64::NAN), None);
    assert_eq!(cf_sec.decode_to_iso(f64::INFINITY), None);
    assert_eq!(cf_sec.decode_to_iso(f64::NEG_INFINITY), None);
    // 2^63 saturates float-to-i64 to i64::MAX, which previously panicked/wrapped when adding ref_sec_of_day.
    assert_eq!(cf_sec.decode_to_iso(2.0_f64.powi(63)), None);
    assert_eq!(cf_sec.decode_to_iso(-2.0_f64.powi(63)), None);
    assert_eq!(cf_sec.decode_to_iso(f64::MAX), None);
    assert_eq!(cf_sec.decode_to_iso(f64::MIN), None);
    // Finite value below 2^63 seconds whose resulting year still exceeds i32::MAX.
    assert_eq!(cf_sec.decode_to_iso(1e18), None);
    assert_eq!(cf_sec.decode_to_iso(-1e18), None);

    // Also check other calendars when year overflows i32.
    for cal in [
        "standard",
        "proleptic_gregorian",
        "noleap",
        "all_leap",
        "360_day",
    ] {
        let cf_days = CfTimeUnits::from_meta(&time_meta("days since 2000-01-01", Some(cal)))
            .unwrap()
            .unwrap();
        assert_eq!(
            cf_days.decode_to_iso(1e13),
            None,
            "calendar {cal} +1e13 days"
        );
        assert_eq!(
            cf_days.decode_to_iso(-1e13),
            None,
            "calendar {cal} -1e13 days"
        );
    }

    // CoordValues::format_label returns None for masked NaN / out-of-range numeric time coordinates.
    let coords = CoordValues::Numeric(vec![0.0, f64::NAN, 2.0_f64.powi(63)]);
    assert_eq!(
        coords.format_label(0, Some(&cf_sec)).as_deref(),
        Some("2000-01-01T00:00:01")
    );
    assert_eq!(coords.format_label(1, Some(&cf_sec)), None);
    assert_eq!(coords.format_label(2, Some(&cf_sec)), None);

    // Exact Int64/Uint64 timestamps above 2^53 do not lose precision through f64 rounding.
    let cf_360 = CfTimeUnits::from_meta(&time_meta("seconds since 2000-01-01", Some("360_day")))
        .unwrap()
        .unwrap();
    let max_360_sec: i64 = 66_795_269_179_391_999;
    assert_eq!(
        cf_360
            .decode_i128_to_iso(i128::from(max_360_sec))
            .as_deref(),
        Some("2147483647-12-30T23:59:59")
    );
    assert_eq!(cf_360.decode_i128_to_iso(i128::from(max_360_sec) + 1), None);
    assert_eq!(
        CoordValues::Int64(vec![max_360_sec])
            .format_label(0, Some(&cf_360))
            .as_deref(),
        Some("2147483647-12-30T23:59:59")
    );
    assert_eq!(
        CoordValues::Uint64(vec![max_360_sec as u64])
            .format_label(0, Some(&cf_360))
            .as_deref(),
        Some("2147483647-12-30T23:59:59")
    );
    assert_eq!(
        CoordValues::MaskedInteger(vec![Some(i128::from(max_360_sec)), None])
            .format_label(0, Some(&cf_360))
            .as_deref(),
        Some("2147483647-12-30T23:59:59")
    );
}

#[test]
fn fractional_label_compact_offset_and_submillisecond_range() {
    let cf = |units| {
        CfTimeUnits::from_meta(&time_meta(units, None))
            .unwrap()
            .unwrap()
    };
    let secs = cf("seconds since 2000-01-01");
    let axis = CoordValues::Numeric(vec![0.75]);
    let spec = parse_sel_params(&["time=2000-01-01T00:00:00.75".into()]).unwrap();
    let idx = resolve_sel_indices_values(&spec[0], &axis, Some(&secs)).unwrap()[0];
    let label = axis.format_label(idx, Some(&secs)).unwrap();
    assert_eq!(label, "2000-01-01T00:00:00.75");
    assert_eq!(secs.encode_iso(&label).unwrap(), 0.75);
    assert_eq!(
        cf("hours since 2000-01-01 00:00:00 +530")
            .encode_iso("2000-01-01T00:00:00Z")
            .unwrap(),
        5.5
    );
    let t = 1_700_000_000.0;
    let spec = parse_sel_params(&["time=1700000000..1700000000".into()]).unwrap();
    assert_eq!(
        resolve_sel_range_indices(&spec[0], &[t, t + 1.0 / 1024.0], None).unwrap(),
        [(0, t)]
    );
}

#[test]
fn fractional_cf_epoch_selects_coordinate_zero() {
    let cf = CfTimeUnits::from_meta(&time_meta("seconds since 2000-01-01T00:00:00.500", None))
        .unwrap()
        .unwrap();
    let spec = parse_sel_params(&["time=2000-01-01T00:00:00.500".into()]).unwrap();
    assert_eq!(
        resolve_sel_indices(&spec[0], &[0., 0.5], Some(&cf)).unwrap(),
        [0]
    );
    assert_eq!(cf.encode_iso("2000-01-01T00:00:01").unwrap(), 0.5);
}

#[test]
fn sel_dsl_parses_methods_repeats_and_rejects_conflicts() {
    let parsed = parse_sel_params(&[
        "time=nearest::2021-01-15".into(),
        "time=nearest::2021-02-15".into(),
        "level=500".into(),
    ])
    .unwrap();
    assert_eq!(parsed.len(), 2);
    assert_eq!(parsed[0].dim, "time");
    assert_eq!(parsed[0].method, SelMethod::Nearest);
    assert_eq!(parsed[0].values, vec!["2021-01-15", "2021-02-15"]);
    assert_eq!(parsed[1].dim, "level");
    assert_eq!(parsed[1].method, SelMethod::Exact);

    let conflict = parse_sel_params(&[
        "time=nearest::2021-01-15".into(),
        "time=ffill::2021-02-15".into(),
    ])
    .unwrap_err();
    assert!(
        matches!(conflict, ZarrError::InvalidSel { .. }),
        "{conflict}"
    );
}

#[test]
fn cf_time_gregorian_and_noleap_round_trip_and_refuse_out_of_range() {
    // 2000 is a leap year in Gregorian (Feb has 29 days), NOT in noleap (Feb has 28 days).
    let cf_std = CfTimeUnits::from_meta(&time_meta("days since 2000-01-01", Some("standard")))
        .unwrap()
        .unwrap();
    assert_eq!(
        cf_std.decode_to_iso(59.0).as_deref(),
        Some("2000-02-29T00:00:00")
    );
    assert_eq!(
        cf_std.decode_to_iso(60.0).as_deref(),
        Some("2000-03-01T00:00:00")
    );

    let cf_noleap = CfTimeUnits::from_meta(&time_meta("days since 2000-01-01", Some("noleap")))
        .unwrap()
        .unwrap();
    // In noleap, day 59 is March 1 (Feb only has 28 days!)
    assert_eq!(
        cf_noleap.decode_to_iso(59.0).as_deref(),
        Some("2000-03-01T00:00:00")
    );
    assert_eq!(cf_noleap.encode_iso("2000-03-01T00:00:00").unwrap(), 59.0);

    // Monthly noleap cube: [0, 31, 59, 90, 120, 151]
    let coords = [0.0, 31.0, 59.0, 90.0, 120.0, 151.0];
    // Exact match
    let exact = parse_sel_params(&["time=2000-03-01".into()]).unwrap();
    assert_eq!(
        resolve_sel_indices(&exact[0], &coords, Some(&cf_noleap)).unwrap(),
        vec![2]
    );
    // Nearest in between
    let near = parse_sel_params(&["time=nearest::2000-03-20".into()]).unwrap();
    assert_eq!(
        resolve_sel_indices(&near[0], &coords, Some(&cf_noleap)).unwrap(),
        vec![3] // closer to April 1 (day 90) than March 1 (day 59)
    );
    // Out of range MUST return SelOutOfRange (never clamp!)
    let oor = parse_sel_params(&["time=nearest::2001-01-01".into()]).unwrap();
    let err = resolve_sel_indices(&oor[0], &coords, Some(&cf_noleap)).unwrap_err();
    assert!(matches!(err, ZarrError::SelOutOfRange { .. }), "{err}");
}

#[test]
fn cf_calendars_reject_invalid_days_of_month() {
    let cf_noleap = CfTimeUnits::from_meta(&time_meta("days since 2000-01-01", Some("noleap")))
        .unwrap()
        .unwrap();
    assert!(matches!(
        cf_noleap.encode_iso("2000-02-29"),
        Err(ZarrError::InvalidSel { .. })
    ));
    assert!(matches!(
        cf_noleap.encode_iso("2000-04-31"),
        Err(ZarrError::InvalidSel { .. })
    ));

    let cf_std = CfTimeUnits::from_meta(&time_meta("days since 2000-01-01", Some("standard")))
        .unwrap()
        .unwrap();
    assert!(cf_std.encode_iso("2000-02-29").is_ok());
    assert!(matches!(
        cf_std.encode_iso("2001-02-29"),
        Err(ZarrError::InvalidSel { .. })
    ));
    assert!(matches!(
        cf_std.encode_iso("2000-04-31"),
        Err(ZarrError::InvalidSel { .. })
    ));

    let cf_all = CfTimeUnits::from_meta(&time_meta("days since 2001-01-01", Some("all_leap")))
        .unwrap()
        .unwrap();
    assert_eq!(cf_all.encode_iso("2001-02-29").unwrap(), 59.0);
    assert!(matches!(
        cf_all.encode_iso("2001-02-30"),
        Err(ZarrError::InvalidSel { .. })
    ));

    let cf_360 = CfTimeUnits::from_meta(&time_meta("days since 2000-01-01", Some("360_day")))
        .unwrap()
        .unwrap();
    assert_eq!(cf_360.encode_iso("2000-02-30").unwrap(), 59.0);
    assert!(matches!(
        cf_360.encode_iso("2000-02-31"),
        Err(ZarrError::InvalidSel { .. })
    ));
}

#[test]
fn sel_range_resolves_cf_dates_numeric_bounds_and_rejects_bad_ranges() {
    let cf = CfTimeUnits::from_meta(&time_meta("days since 2000-01-01", Some("360_day")))
        .unwrap()
        .unwrap();
    let coords: Vec<f64> = (0..12).map(|m| (m as f64) * 30.0).collect(); // 2000-01-01..2000-12-01
    let specs = parse_sel_params(&["time=2000-03-01..2000-06-01".into()]).unwrap();
    let got = resolve_sel_range_indices(&specs[0], &coords, Some(&cf)).unwrap();
    assert_eq!(
        got.iter().map(|&(i, _)| i).collect::<Vec<_>>(),
        vec![2, 3, 4, 5]
    );

    let open_end = parse_sel_params(&["time=2000-11-01..".into()]).unwrap();
    let got_end = resolve_sel_range_indices(&open_end[0], &coords, Some(&cf)).unwrap();
    assert_eq!(
        got_end.iter().map(|&(i, _)| i).collect::<Vec<_>>(),
        vec![10, 11]
    );

    let inverted = parse_sel_params(&["time=2000-06-01..2000-03-01".into()]).unwrap();
    assert!(matches!(
        resolve_sel_range_indices(&inverted[0], &coords, Some(&cf)),
        Err(ZarrError::InvalidSel { .. })
    ));

    let out_range = parse_sel_params(&["time=2010-01-01..2011-01-01".into()]).unwrap();
    assert!(matches!(
        resolve_sel_range_indices(&out_range[0], &coords, Some(&cf)),
        Err(ZarrError::SelOutOfRange { .. })
    ));
}

#[test]
fn string_coordinates_support_exact_match_and_refuse_nearest_or_missing() {
    let coords = CoordValues::String(vec![
        "ctrl".to_string(),
        "ens01".to_string(),
        "ens02".to_string(),
    ]);
    let ok_spec = parse_sel_params(&["member=ens01".into()]).unwrap();
    assert_eq!(
        resolve_sel_indices_values(&ok_spec[0], &coords, None).unwrap(),
        vec![1]
    );

    let near_spec = parse_sel_params(&["member=nearest::ens01".into()]).unwrap();
    let err_near = resolve_sel_indices_values(&near_spec[0], &coords, None).unwrap_err();
    assert!(
        matches!(err_near, ZarrError::InvalidSel { .. }),
        "{err_near}"
    );

    let miss_spec = parse_sel_params(&["member=ens99".into()]).unwrap();
    let err_miss = resolve_sel_indices_values(&miss_spec[0], &coords, None).unwrap_err();
    assert!(
        matches!(err_miss, ZarrError::SelOutOfRange { .. }),
        "{err_miss}"
    );
}

#[test]
fn sel_method_display_from_str_and_default() {
    assert_eq!(SelMethod::default(), SelMethod::Exact);
    for m in [
        SelMethod::Exact,
        SelMethod::Nearest,
        SelMethod::Pad,
        SelMethod::Backfill,
    ] {
        assert_eq!(m.to_string().parse::<SelMethod>().unwrap(), m);
    }
    assert_eq!("ffill".parse::<SelMethod>().unwrap(), SelMethod::Pad);
    assert_eq!("bfill".parse::<SelMethod>().unwrap(), SelMethod::Backfill);
    assert!(
        "bogus"
            .parse::<SelMethod>()
            .unwrap_err()
            .to_string()
            .contains("nearest")
    );
}

#[test]
fn exact_sel_handles_small_magnitude_and_wide_span_axes_1170() {
    // Small-magnitude coordinates (e.g. optical wavelengths in meters)
    let wavelengths = [4.5e-7, 5.5e-7, 6.5e-7];
    let spec_mid = parse_sel_params(&["wavelength=5.5e-7".into()]).unwrap();
    assert_eq!(
        resolve_sel_indices(&spec_mid[0], &wavelengths, None).unwrap(),
        vec![1]
    );
    let spec_hi = parse_sel_params(&["wavelength=6.5e-7".into()]).unwrap();
    assert_eq!(
        resolve_sel_indices(&spec_hi[0], &wavelengths, None).unwrap(),
        vec![2]
    );

    // Absent in-range value must error on Exact, not match index 0
    let spec_absent = parse_sel_params(&["wavelength=5.0e-7".into()]).unwrap();
    assert!(matches!(
        resolve_sel_indices(&spec_absent[0], &wavelengths, None),
        Err(ZarrError::SelOutOfRange { .. })
    ));
    // Out-of-range small value must also error
    let spec_zero = parse_sel_params(&["wavelength=0.0".into()]).unwrap();
    assert!(matches!(
        resolve_sel_indices(&spec_zero[0], &wavelengths, None),
        Err(ZarrError::SelOutOfRange { .. })
    ));
    // Nearest, pad, backfill still work on small-magnitude coordinates
    let spec_near = parse_sel_params(&["wavelength=nearest::5.4e-7".into()]).unwrap();
    assert_eq!(
        resolve_sel_indices(&spec_near[0], &wavelengths, None).unwrap(),
        vec![1]
    );
    let spec_pad = parse_sel_params(&["wavelength=pad::5.0e-7".into()]).unwrap();
    assert_eq!(
        resolve_sel_indices(&spec_pad[0], &wavelengths, None).unwrap(),
        vec![0]
    );
    let spec_bfill = parse_sel_params(&["wavelength=backfill::5.0e-7".into()]).unwrap();
    assert_eq!(
        resolve_sel_indices(&spec_bfill[0], &wavelengths, None).unwrap(),
        vec![1]
    );

    // Range selection on small-magnitude coordinates must not include neighbors via 1e-6 floor
    let spec_range = parse_sel_params(&["wavelength=5.0e-7..6.0e-7".into()]).unwrap();
    let ranged = resolve_sel_range_indices(&spec_range[0], &wavelengths, None).unwrap();
    assert_eq!(ranged.iter().map(|&(i, _)| i).collect::<Vec<_>>(), vec![1]);

    // Wide-span coordinate axis: span * 1e-9 must NOT pollute exact matching near 0..1
    let wide = [0.0, 1.0, 1_000_000_000.0];
    let spec_one = parse_sel_params(&["level=1".into()]).unwrap();
    assert_eq!(
        resolve_sel_indices(&spec_one[0], &wide, None).unwrap(),
        vec![1]
    );
    let spec_zero_w = parse_sel_params(&["level=0".into()]).unwrap();
    assert_eq!(
        resolve_sel_indices(&spec_zero_w[0], &wide, None).unwrap(),
        vec![0]
    );
    let spec_big = parse_sel_params(&["level=1000000000".into()]).unwrap();
    assert_eq!(
        resolve_sel_indices(&spec_big[0], &wide, None).unwrap(),
        vec![2]
    );
    let spec_half = parse_sel_params(&["level=0.5".into()]).unwrap();
    assert!(matches!(
        resolve_sel_indices(&spec_half[0], &wide, None),
        Err(ZarrError::SelOutOfRange { .. })
    ));

    // Closest candidate wins when multiple values fall within relative round-off tolerance
    let close = [1.0 - 5e-13, 1.0, 1.0 + 5e-13];
    let spec_exact = parse_sel_params(&["x=1.0".into()]).unwrap();
    assert_eq!(
        resolve_sel_indices(&spec_exact[0], &close, None).unwrap(),
        vec![1]
    );

    // Non-finite sel values are rejected
    let spec_nan = parse_sel_params(&["x=NaN".into()]).unwrap();
    assert!(matches!(
        resolve_sel_indices(&spec_nan[0], &wide, None),
        Err(ZarrError::InvalidSel { .. })
    ));
}

#[test]
fn cf_time_units_apply_utc_offsets_and_parse_strictly_1171() {
    // 1. Space-separated negative offset: -06:00 -> +6h in UTC
    let cf_minus6 = CfTimeUnits::from_meta(&time_meta(
        "hours since 2000-01-01 00:00:00 -06:00",
        Some("standard"),
    ))
    .unwrap()
    .unwrap();
    assert_eq!(
        cf_minus6.decode_to_iso(0.0).as_deref(),
        Some("2000-01-01T06:00:00")
    );
    assert_eq!(
        cf_minus6.decode_to_iso(6.0).as_deref(),
        Some("2000-01-01T12:00:00")
    );
    assert_eq!(
        cf_minus6.decode_to_iso(12.0).as_deref(),
        Some("2000-01-01T18:00:00")
    );
    assert_eq!(
        cf_minus6.decode_to_iso(18.0).as_deref(),
        Some("2000-01-02T00:00:00")
    );

    // 2. ISO-T positive half-hour offset: +05:30 -> previous day 18:30 UTC
    let cf_plus530 = CfTimeUnits::from_meta(&time_meta(
        "hours since 2000-01-01T00:00:00+05:30",
        Some("standard"),
    ))
    .unwrap()
    .unwrap();
    assert_eq!(
        cf_plus530.decode_to_iso(0.0).as_deref(),
        Some("1999-12-31T18:30:00")
    );
    assert_eq!(
        cf_plus530.decode_to_iso(6.0).as_deref(),
        Some("2000-01-01T00:30:00")
    );

    // 3. Trailing "UTC" after HH:MM must preserve minutes (not turn "30 UTC" into 0!)
    let cf_utc_hm = CfTimeUnits::from_meta(&time_meta(
        "minutes since 2000-01-01 12:30 UTC",
        Some("standard"),
    ))
    .unwrap()
    .unwrap();
    assert_eq!(
        cf_utc_hm.decode_to_iso(0.0).as_deref(),
        Some("2000-01-01T12:30:00")
    );
    assert_eq!(
        cf_utc_hm.decode_to_iso(60.0).as_deref(),
        Some("2000-01-01T13:30:00")
    );

    // 4. Bare HH:MM without timezone
    let cf_hm = CfTimeUnits::from_meta(&time_meta(
        "minutes since 2000-01-01 12:30",
        Some("standard"),
    ))
    .unwrap()
    .unwrap();
    assert_eq!(
        cf_hm.decode_to_iso(0.0).as_deref(),
        Some("2000-01-01T12:30:00")
    );

    // 5. 360_day calendar with positive offset rolling back across year boundary
    let cf_360 = CfTimeUnits::from_meta(&time_meta(
        "hours since 2000-01-01 00:00:00 +02:00",
        Some("360_day"),
    ))
    .unwrap()
    .unwrap();
    assert_eq!(
        cf_360.decode_to_iso(0.0).as_deref(),
        Some("1999-12-30T22:00:00")
    );

    // Compact offsets (+HHMM, -HHMM, +HH, -HH)
    let cf_compact = CfTimeUnits::from_meta(&time_meta(
        "hours since 2000-01-01T00:00:00+0530",
        Some("standard"),
    ))
    .unwrap()
    .unwrap();
    assert_eq!(
        cf_compact.decode_to_iso(0.0).as_deref(),
        Some("1999-12-31T18:30:00")
    );
    let cf_short_off = CfTimeUnits::from_meta(&time_meta(
        "hours since 2000-01-01T00:00:00-06",
        Some("standard"),
    ))
    .unwrap()
    .unwrap();
    assert_eq!(
        cf_short_off.decode_to_iso(0.0).as_deref(),
        Some("2000-01-01T06:00:00")
    );

    // sel=time= with UTC offsets against UTC axis [0, 6, 12, 18]
    let cf_utc = CfTimeUnits::from_meta(&time_meta(
        "hours since 2000-01-01 00:00:00",
        Some("standard"),
    ))
    .unwrap()
    .unwrap();
    let steps = [0.0, 6.0, 12.0, 18.0];

    let s1 = parse_sel_params(&["time=2000-01-01T11:00:00+05:00".into()]).unwrap();
    assert_eq!(
        resolve_sel_indices(&s1[0], &steps, Some(&cf_utc)).unwrap(),
        vec![1]
    );

    let s2 = parse_sel_params(&["time=2000-01-01T06:00:00+05:00".into()]).unwrap();
    assert!(matches!(
        resolve_sel_indices(&s2[0], &steps, Some(&cf_utc)),
        Err(ZarrError::SelOutOfRange { .. })
    ));

    let s3 = parse_sel_params(&["time=2000-01-01T06:00:00-06:00".into()]).unwrap();
    assert_eq!(
        resolve_sel_indices(&s3[0], &steps, Some(&cf_utc)).unwrap(),
        vec![2]
    );

    let s4 = parse_sel_params(&["time=2000-01-01T06:xx:00".into()]).unwrap();
    assert!(matches!(
        resolve_sel_indices(&s4[0], &steps, Some(&cf_utc)),
        Err(ZarrError::InvalidSel { .. })
    ));

    // Invalid timestamps and CF reference dates must error (never silently become 0)
    for bad in [
        "2000-01-01T06:xx:00",
        "2000-01-01T06:00:xx",
        "2000-01-01T06:00:00.",
        "2000-01-01T06:00:00.abc",
        "2000-01-01T24:00:00",
        "2000-01-01T06:60:00",
        "2000-01-01T06:00:60",
        "2000-01-01T06:00:00+24:00",
        "2000-01-01T06:00:00+05:60",
        "2000-01-01T06:00:00+05:xx",
        "2000-01-01T06:00:00 PST",
        "2000-01-01T06:00:00+05:00Z",
        "2000-01-01T",
        "2000-01-01T06:",
        "2000-01-01T06:00:00:00",
    ] {
        assert!(
            matches!(cf_utc.encode_iso(bad), Err(ZarrError::InvalidSel { .. })),
            "expected InvalidSel for {bad:?}"
        );
        let units = format!("hours since {bad}");
        assert!(
            matches!(
                CfTimeUnits::from_meta(&time_meta(&units, Some("standard"))),
                Err(ZarrError::BadField { .. })
            ),
            "expected BadField for CF units {units:?}"
        );
    }
}

#[test]
fn sel_pad_backfill_follow_index_order_and_nearest_prefers_larger_label_1877() {
    let sel = |expr: &str| parse_sel_params(&[expr.into()]).unwrap().pop().unwrap();

    // 1. Signed Int64: ascending [10, 20, 30] and descending [30, 20, 10]
    let i64_asc = CoordValues::Int64(vec![10, 20, 30]);
    let i64_desc = CoordValues::Int64(vec![30, 20, 10]);

    for m in ["pad", "ffill"] {
        assert_eq!(
            resolve_sel_indices_values(&sel(&format!("time={m}::25")), &i64_asc, None).unwrap(),
            vec![1], // 20
        );
        assert_eq!(
            resolve_sel_indices_values(&sel(&format!("time={m}::25")), &i64_desc, None).unwrap(),
            vec![0], // 30 (previous index on descending axis)
        );
        assert_eq!(
            resolve_sel_indices_values(&sel(&format!("time={m}::20")), &i64_desc, None).unwrap(),
            vec![1], // exact hit
        );
        assert_eq!(
            resolve_sel_indices_values(&sel(&format!("time={m}::30")), &i64_desc, None).unwrap(),
            vec![0],
        );
        assert_eq!(
            resolve_sel_indices_values(&sel(&format!("time={m}::10")), &i64_desc, None).unwrap(),
            vec![2],
        );
    }
    for m in ["backfill", "bfill"] {
        assert_eq!(
            resolve_sel_indices_values(&sel(&format!("time={m}::25")), &i64_asc, None).unwrap(),
            vec![2], // 30
        );
        assert_eq!(
            resolve_sel_indices_values(&sel(&format!("time={m}::25")), &i64_desc, None).unwrap(),
            vec![1], // 20 (next index on descending axis)
        );
        assert_eq!(
            resolve_sel_indices_values(&sel(&format!("time={m}::20")), &i64_desc, None).unwrap(),
            vec![1],
        );
        assert_eq!(
            resolve_sel_indices_values(&sel(&format!("time={m}::30")), &i64_desc, None).unwrap(),
            vec![0],
        );
        assert_eq!(
            resolve_sel_indices_values(&sel(&format!("time={m}::10")), &i64_desc, None).unwrap(),
            vec![2],
        );
    }
    // Equidistant nearest ties prefer the larger label regardless of storage order
    assert_eq!(
        resolve_sel_indices_values(&sel("time=nearest::15"), &i64_asc, None).unwrap(),
        vec![1], // 20 (larger label)
    );
    assert_eq!(
        resolve_sel_indices_values(&sel("time=nearest::15"), &i64_desc, None).unwrap(),
        vec![1], // 20
    );
    assert_eq!(
        resolve_sel_indices_values(&sel("time=nearest::25"), &i64_asc, None).unwrap(),
        vec![2], // 30
    );
    assert_eq!(
        resolve_sel_indices_values(&sel("time=nearest::25"), &i64_desc, None).unwrap(),
        vec![0], // 30
    );
    // Out-of-range edges still return SelOutOfRange on both ascending and descending axes
    for coords in [&i64_asc, &i64_desc] {
        for expr in [
            "time=pad::5",
            "time=backfill::5",
            "time=nearest::5",
            "time=pad::35",
            "time=backfill::35",
            "time=nearest::35",
        ] {
            assert!(
                matches!(
                    resolve_sel_indices_values(&sel(expr), coords, None),
                    Err(ZarrError::SelOutOfRange { .. })
                ),
                "expected SelOutOfRange for {expr}"
            );
        }
    }
    // Negative signed integers
    let neg_asc = CoordValues::Int64(vec![-30, -20, -10]);
    let neg_desc = CoordValues::Int64(vec![-10, -20, -30]);
    assert_eq!(
        resolve_sel_indices_values(&sel("z=nearest::-25"), &neg_asc, None).unwrap(),
        vec![1], // -20 > -30
    );
    assert_eq!(
        resolve_sel_indices_values(&sel("z=nearest::-25"), &neg_desc, None).unwrap(),
        vec![1], // -20 > -30
    );
    assert_eq!(
        resolve_sel_indices_values(&sel("z=pad::-15"), &neg_desc, None).unwrap(),
        vec![0], // -10
    );
    assert_eq!(
        resolve_sel_indices_values(&sel("z=backfill::-15"), &neg_desc, None).unwrap(),
        vec![1], // -20
    );

    // 2. Unsigned Uint64: ascending, descending, and > 2^53 midpoint tie
    let u64_asc = CoordValues::Uint64(vec![10, 20, 30]);
    let u64_desc = CoordValues::Uint64(vec![30, 20, 10]);
    for m in ["pad", "ffill"] {
        assert_eq!(
            resolve_sel_indices_values(&sel(&format!("t={m}::25")), &u64_asc, None).unwrap(),
            vec![1],
        );
        assert_eq!(
            resolve_sel_indices_values(&sel(&format!("t={m}::25")), &u64_desc, None).unwrap(),
            vec![0],
        );
    }
    for m in ["backfill", "bfill"] {
        assert_eq!(
            resolve_sel_indices_values(&sel(&format!("t={m}::25")), &u64_asc, None).unwrap(),
            vec![2],
        );
        assert_eq!(
            resolve_sel_indices_values(&sel(&format!("t={m}::25")), &u64_desc, None).unwrap(),
            vec![1],
        );
    }
    assert_eq!(
        resolve_sel_indices_values(&sel("t=nearest::15"), &u64_asc, None).unwrap(),
        vec![1],
    );
    assert_eq!(
        resolve_sel_indices_values(&sel("t=nearest::15"), &u64_desc, None).unwrap(),
        vec![1],
    );
    let big_asc = CoordValues::Uint64(vec![9_007_199_254_740_992, 9_007_199_254_740_994]);
    let big_desc = CoordValues::Uint64(vec![9_007_199_254_740_994, 9_007_199_254_740_992]);
    assert_eq!(
        resolve_sel_indices_values(&sel("t=nearest::9007199254740993"), &big_asc, None).unwrap(),
        vec![1], // larger label 9007199254740994
    );
    assert_eq!(
        resolve_sel_indices_values(&sel("t=nearest::9007199254740993"), &big_desc, None).unwrap(),
        vec![0], // larger label 9007199254740994
    );

    // 3. Floating-point f64: ascending and descending
    let f64_asc = [10.0, 20.0, 30.0];
    let f64_desc = [30.0, 20.0, 10.0];
    for m in ["pad", "ffill"] {
        assert_eq!(
            resolve_sel_indices(&sel(&format!("x={m}::25")), &f64_asc, None).unwrap(),
            vec![1],
        );
        assert_eq!(
            resolve_sel_indices(&sel(&format!("x={m}::25")), &f64_desc, None).unwrap(),
            vec![0],
        );
    }
    for m in ["backfill", "bfill"] {
        assert_eq!(
            resolve_sel_indices(&sel(&format!("x={m}::25")), &f64_asc, None).unwrap(),
            vec![2],
        );
        assert_eq!(
            resolve_sel_indices(&sel(&format!("x={m}::25")), &f64_desc, None).unwrap(),
            vec![1],
        );
    }
    assert_eq!(
        resolve_sel_indices(&sel("x=nearest::15"), &f64_asc, None).unwrap(),
        vec![1],
    );
    assert_eq!(
        resolve_sel_indices(&sel("x=nearest::15"), &f64_desc, None).unwrap(),
        vec![1],
    );
    assert_eq!(
        resolve_sel_indices(&sel("x=nearest::25"), &f64_asc, None).unwrap(),
        vec![2],
    );
    assert_eq!(
        resolve_sel_indices(&sel("x=nearest::25"), &f64_desc, None).unwrap(),
        vec![0],
    );

    // P1 regression: f64 Pad/Backfill use exact ordered comparisons without coord_tol, so large
    // magnitudes neither skip an exact hit nor cross to the wrong side when coord_tol spans a step.
    let large_desc = [1e12 + 1.0, 1e12, 1e12 - 1.0];
    let large_asc = [1e12 - 1.0, 1e12, 1e12 + 1.0];
    for coords in [&large_desc, &large_asc] {
        for m in ["pad", "ffill", "backfill", "bfill"] {
            assert_eq!(
                resolve_sel_indices(&sel(&format!("x={m}::1e12")), coords, None).unwrap(),
                vec![1],
                "expected exact hit index 1 for {m} on {coords:?}"
            );
        }
    }
    let large_mid = format!("{}", 1e12_f64 + 0.75);
    assert_eq!(
        resolve_sel_indices(&sel(&format!("x=pad::{large_mid}")), &large_asc, None).unwrap(),
        vec![1],
    );
    assert_eq!(
        resolve_sel_indices(&sel(&format!("x=backfill::{large_mid}")), &large_asc, None).unwrap(),
        vec![2],
    );
    assert_eq!(
        resolve_sel_indices(&sel(&format!("x=pad::{large_mid}")), &large_desc, None).unwrap(),
        vec![0],
    );
    assert_eq!(
        resolve_sel_indices(&sel(&format!("x=backfill::{large_mid}")), &large_desc, None).unwrap(),
        vec![1],
    );

    // P2 regression: f64 Nearest tie-break must pick the strictly closer same-side label when
    // (v - target).abs() rounds equally in IEEE-754 f64
    let wide_same_side_asc = [-1e20, 0.0, 1.0];
    let wide_same_side_desc = [1.0, 0.0, -1e20];
    assert_eq!(
        resolve_sel_indices(&sel("x=nearest::-1e19"), &wide_same_side_asc, None).unwrap(),
        vec![1], // 0.0 is strictly closer to -1e19 than 1.0
    );
    assert_eq!(
        resolve_sel_indices(&sel("x=nearest::-1e19"), &wide_same_side_desc, None).unwrap(),
        vec![1], // 0.0 is strictly closer to -1e19 than 1.0
    );

    // 4. Decoded CF time: ascending [2000-01-01, 2000-01-11, 2000-01-21] and descending
    let cf = CfTimeUnits::from_meta(&time_meta("days since 2000-01-01", Some("standard")))
        .unwrap()
        .unwrap();
    let cf_asc = CoordValues::Int64(vec![0, 10, 20]);
    let cf_desc = CoordValues::Int64(vec![20, 10, 0]);
    for m in ["pad", "ffill"] {
        assert_eq!(
            resolve_sel_indices_values(&sel(&format!("time={m}::2000-01-16")), &cf_asc, Some(&cf))
                .unwrap(),
            vec![1], // 2000-01-11
        );
        assert_eq!(
            resolve_sel_indices_values(&sel(&format!("time={m}::2000-01-16")), &cf_desc, Some(&cf))
                .unwrap(),
            vec![0], // 2000-01-21 (previous index on descending axis)
        );
    }
    for m in ["backfill", "bfill"] {
        assert_eq!(
            resolve_sel_indices_values(&sel(&format!("time={m}::2000-01-16")), &cf_asc, Some(&cf))
                .unwrap(),
            vec![2], // 2000-01-21
        );
        assert_eq!(
            resolve_sel_indices_values(&sel(&format!("time={m}::2000-01-16")), &cf_desc, Some(&cf))
                .unwrap(),
            vec![1], // 2000-01-11 (next index on descending axis)
        );
    }
    // Equidistant CF time midpoint: 2000-01-06 is 5 days from both 2000-01-01 and 2000-01-11
    assert_eq!(
        resolve_sel_indices_values(&sel("time=nearest::2000-01-06"), &cf_asc, Some(&cf)).unwrap(),
        vec![1], // 2000-01-11 (larger timestamp)
    );
    assert_eq!(
        resolve_sel_indices_values(&sel("time=nearest::2000-01-06"), &cf_desc, Some(&cf)).unwrap(),
        vec![1], // 2000-01-11 (larger timestamp)
    );
    assert_eq!(
        resolve_sel_indices_values(&sel("time=nearest::2000-01-16"), &cf_asc, Some(&cf)).unwrap(),
        vec![2], // 2000-01-21
    );
    assert_eq!(
        resolve_sel_indices_values(&sel("time=nearest::2000-01-16"), &cf_desc, Some(&cf)).unwrap(),
        vec![0], // 2000-01-21
    );
}

#[test]
fn masked_nan_axes_match_masked_integer_selection_2754() {
    let sel = |expr: &str| parse_sel_params(&[expr.into()]).unwrap().pop().unwrap();

    // Direct regression: an interior NaN must not make a descending axis look ascending.
    let desc = [30.0, f64::NAN, 20.0, 10.0];
    assert_eq!(
        resolve_sel_indices(&sel("x=pad::25"), &desc, None).unwrap(),
        vec![0], // 30 (previous index)
    );
    assert_eq!(
        resolve_sel_indices(&sel("x=backfill::25"), &desc, None).unwrap(),
        vec![2], // 20 (next index)
    );

    // Mixed finite/infinite axes: non-finite entries are unselectable and must not widen
    // c_min/c_max beyond the selectable finite domain [10, 30].
    let desc_pos_inf = [30.0, f64::INFINITY, 20.0, 10.0];
    assert_eq!(
        resolve_sel_indices(&sel("x=pad::25"), &desc_pos_inf, None).unwrap(),
        vec![0],
    );
    assert_eq!(
        resolve_sel_indices(&sel("x=backfill::25"), &desc_pos_inf, None).unwrap(),
        vec![2],
    );
    assert!(matches!(
        resolve_sel_indices(&sel("x=backfill::35"), &desc_pos_inf, None),
        Err(ZarrError::SelOutOfRange { .. })
    ));
    assert!(matches!(
        resolve_sel_indices(&sel("x=nearest::35"), &desc_pos_inf, None),
        Err(ZarrError::SelOutOfRange { .. })
    ));
    let desc_neg_inf = [30.0, 20.0, f64::NEG_INFINITY, 10.0];
    assert!(matches!(
        resolve_sel_indices(&sel("x=pad::5"), &desc_neg_inf, None),
        Err(ZarrError::SelOutOfRange { .. })
    ));
    assert!(matches!(
        resolve_sel_indices(&sel("x=nearest::5"), &desc_neg_inf, None),
        Err(ZarrError::SelOutOfRange { .. })
    ));

    // Parity oracle: a NaN-masked numeric axis resolves exactly like the same axis stored as
    // `MaskedInteger`, which strips missing entries before looking at direction.
    let descending: [&[Option<i128>]; 6] = [
        &[Some(30), None, Some(20), Some(10)],
        &[None, Some(30), Some(20), Some(10)],
        &[Some(30), Some(20), Some(10), None],
        &[None, Some(30), None, Some(10), None],
        &[Some(30), None, None, Some(20), Some(10)],
        &[Some(30), Some(30), None, Some(20), Some(20), Some(10)],
    ];
    let other: [&[Option<i128>]; 6] = [
        &[None, Some(10), None],                  // single valid entry
        &[None, None],                            // nothing valid
        &[Some(10), None, Some(10)],              // constant
        &[Some(10), None, Some(30), Some(20)],    // non-monotonic
        &[Some(20), Some(30), None, Some(10)],    // non-monotonic, first > last
        &[Some(-10), None, Some(-20), Some(-30)], // negative descending
    ];
    let ascending = descending
        .iter()
        .map(|axis| axis.iter().rev().copied().collect::<Vec<_>>());
    let axes = descending
        .iter()
        .chain(&other)
        .map(|axis| axis.to_vec())
        .chain(ascending);

    for masked in axes {
        let numeric = CoordValues::Numeric(
            masked
                .iter()
                .map(|v| v.map_or(f64::NAN, |n| n as f64))
                .collect(),
        );
        let masked = CoordValues::MaskedInteger(masked);
        for method in ["exact", "nearest", "pad", "backfill"] {
            // -35..=40 in steps of 2.5: exact hits, midpoints, off-grid values, and both
            // out-of-range sides, through the integer ("25") and float ("22.5") target paths.
            for step in -14..=16 {
                let spec = sel(&format!("x={method}::{}", f64::from(step) * 2.5));
                let got = resolve_sel_indices_values(&spec, &numeric, None);
                let want = resolve_sel_indices_values(&spec, &masked, None);
                assert_eq!(
                    format!("{got:?}"),
                    format!("{want:?}"),
                    "{spec:?} on {masked:?}"
                );
            }
        }
    }
}

#[test]
fn iso_parse_is_calendar_agnostic_and_calendar_specific_on_encode() {
    let cf = |cal| {
        CfTimeUnits::from_meta(&time_meta("days since 2000-01-01", Some(cal)))
            .unwrap()
            .unwrap()
    };
    // 360_day: Feb 30 is real; Feb 30 -> day 59.
    assert_eq!(cf("360_day").encode_iso("2000-02-30").unwrap(), 59.0);
    assert!(parse_iso_datetime("2000-02-30").is_ok());
    // all_leap accepts Feb 29 in a non-leap year; noleap rejects it; standard rejects Feb 30.
    assert_eq!(
        cf("all_leap").encode_iso("2001-02-29").unwrap(),
        366.0 + 59.0
    );
    assert!(cf("noleap").encode_iso("2000-02-29").is_err());
    assert!(cf("standard").encode_iso("2000-02-30").is_err());
}

#[test]
fn iso_parse_fraction_offset_and_negative_year() {
    let dt = parse_iso_datetime("2000-01-01T12:30:15.123456789012 +05:30").unwrap();
    assert_eq!(
        (dt.hour, dt.minute, dt.second, dt.offset_seconds),
        (12, 30, 15, 19_800)
    );
    assert_eq!(dt.frac_second, 0.123456789012_f64);
    assert_eq!(
        parse_iso_datetime("2000-01-01T00:00:00-0600")
            .unwrap()
            .offset_seconds,
        -21_600
    );
    assert_eq!(
        parse_iso_datetime("2000-01-01T00:00:00+05")
            .unwrap()
            .offset_seconds,
        18_000
    );
    assert_eq!(
        parse_iso_datetime("2000-01-01T00:00 UTC")
            .unwrap()
            .offset_seconds,
        0
    );
    assert_eq!(parse_iso_datetime("-0044-03-15").unwrap().year, -44);
    assert!(parse_iso_datetime("2000-13-01").is_err());
    assert!(parse_iso_datetime("2000-01-01T24:00:00").is_err());
    assert!(parse_iso_datetime("2000-01-01T00:00:60").is_err());
    assert!(parse_iso_datetime("2000-01-01T").is_err());
}

#[test]
fn integer_ranges_match_scaled_i128_oracle_2755() {
    const B: i128 = 1 << 53;
    const NS: i128 = 1_700_000_000_000_000_000;
    const U: i128 = 1 << 63;
    const MAX: i128 = u64::MAX as i128;

    // The oracle compares twice each label with independent half-unit endpoints.
    // Open ends use sentinels beyond all possible coordinates.
    let mut cases = vec![
        ("9007199254740992.5..".into(), 2 * B + 1, i128::MAX),
        ("..9007199254740992.5".into(), i128::MIN, 2 * B + 1),
        (
            "9.007199254740993e15..90071992547409940E-1".into(),
            2 * B + 2,
            2 * B + 4,
        ),
        (
            "-9007199254740993.5..-9007199254740992.5".into(),
            -2 * B - 3,
            -2 * B - 1,
        ),
        (
            "9223372036854775808.5..18446744073709551614.5".into(),
            2 * U + 1,
            2 * MAX - 1,
        ),
        ("-1e100..1e100".into(), i128::MIN, i128::MAX),
        ("1e-400..".into(), 1, i128::MAX),
        ("..-1e-400".into(), i128::MIN, -1),
        ("..-9223372036854775808.5".into(), i128::MIN, -2 * U - 1),
        ("18446744073709551616..".into(), 2 * MAX + 2, i128::MAX),
        (
            "9007199254740992.5..9007199254740992.5".into(),
            2 * B + 1,
            2 * B + 1,
        ),
    ];
    for n in [-U, -B - 1, 0, B, B + 1, B + 2, NS, U - 1, U + 1, MAX] {
        cases.push((format!("{n}..{n}"), 2 * n, 2 * n));
        cases.push((format!("{n}.."), 2 * n, i128::MAX));
        cases.push((format!("..{n}"), i128::MIN, 2 * n));
    }
    for mut axis in [
        vec![
            -U,
            -U + 1,
            -B - 2,
            -B - 1,
            -B,
            0,
            B,
            B + 1,
            B + 2,
            NS,
            NS + 1,
            U - 1,
        ],
        vec![
            0,
            B,
            B + 1,
            B + 2,
            NS,
            NS + 1,
            U,
            U + 1,
            U + 2,
            MAX - 1,
            MAX,
        ],
    ] {
        let signed = axis[0] < 0;
        for _ in 0..2 {
            let native = if signed {
                CoordValues::Int64(axis.iter().map(|&n| i64::try_from(n).unwrap()).collect())
            } else {
                CoordValues::Uint64(axis.iter().map(|&n| u64::try_from(n).unwrap()).collect())
            };
            let labels: Vec<_> = axis.iter().copied().map(Some).collect();
            let mut masked = labels.clone();
            masked[1] = None;
            masked[4] = None;
            for (coords, oracle) in [
                (native, labels),
                (CoordValues::MaskedInteger(masked.clone()), masked),
            ] {
                for (raw, lo, hi) in &cases {
                    let spec = parse_sel_params(&[format!("time={raw}")]).unwrap();
                    let expected: Vec<_> = oracle
                        .iter()
                        .enumerate()
                        .filter_map(|(i, n)| {
                            let n = (*n)?;
                            (*lo <= 2 * n && 2 * n <= *hi).then_some((i, n as f64))
                        })
                        .collect();
                    let got = resolve_sel_range_indices_values(&spec[0], &coords, None);
                    if expected.is_empty() {
                        assert!(
                            matches!(got, Err(ZarrError::SelOutOfRange { .. })),
                            "{raw}: {got:?}"
                        );
                    } else {
                        assert_eq!(got.unwrap(), expected, "{raw} on {coords:?}");
                    }
                }
            }
            axis.reverse();
        }
    }
}

#[test]
fn integer_range_validation_and_cf_parity_2755() {
    let coords = CoordValues::Int64(vec![3, 2, 1]);
    for raw in [
        "..",
        "9007199254740993..9007199254740992",
        "1.02..1.01",
        "-1.01..-1.02",
        "NaN..",
        "..inf",
        "nearest::1..2",
    ] {
        let spec = parse_sel_params(&[format!("time={raw}")]).unwrap();
        assert!(
            matches!(
                resolve_sel_range_indices_values(&spec[0], &coords, None),
                Err(ZarrError::InvalidSel { .. })
            ),
            "{raw}"
        );
    }
    let cf = CfTimeUnits::from_meta(&time_meta("days since 2024-01-01", None))
        .unwrap()
        .unwrap();
    let spec = parse_sel_params(&["time=2024-01-02..2024-01-03".into()]).unwrap();
    assert_eq!(
        resolve_sel_range_indices_values(&spec[0], &coords, Some(&cf)).unwrap(),
        vec![(1, 2.), (2, 1.)]
    );
}

#[test]
fn cf_range_errors_preserve_adjacent_integer_labels() {
    let cf = CfTimeUnits::from_meta(&time_meta("seconds since 2000-01-01", None))
        .unwrap()
        .unwrap();
    let coords = CoordValues::Int64(vec![9007199254740992, 9007199254740993]);
    let spec = parse_sel_params(&["time=..2000-01-01".into()]).unwrap();
    let err = resolve_sel_range_indices_values(&spec[0], &coords, Some(&cf)).unwrap_err();
    assert!(matches!(err, ZarrError::SelOutOfRange { min, max, .. } if min != max));
}

#[test]
fn cf_integer_ranges_preserve_nanosecond_bounds() {
    let cf = CfTimeUnits::from_meta(&time_meta("seconds since 1970-01-01", None))
        .unwrap()
        .unwrap();
    let coords = CoordValues::Int64(vec![1577836800, 1577836801]);
    for (range, expected) in [
        ("2020-01-01T00:00:00.000000001..", (1, 1577836801.)),
        ("..2020-01-01T00:00:00.999999999", (0, 1577836800.)),
    ] {
        let spec = parse_sel_params(&[format!("time={range}")]).unwrap();
        assert_eq!(
            resolve_sel_range_indices_values(&spec[0], &coords, Some(&cf)).unwrap(),
            vec![expected],
            "{range}"
        );
    }
}

#[test]
fn cf_narrow_integer_ranges_round_before_fractional_epoch() {
    let mut meta = time_meta("minutes since 2020-01-01T00:00:00.5", None);
    meta.dtype = SampleType::Int32;
    let cf = CfTimeUnits::from_meta(&meta).unwrap().unwrap();
    let coords = CoordValues::Numeric(vec![-2., -1., 0.]);
    for (range, expected) in [
        ("2019-12-31T23:59:00.500000001..", vec![(2, 0.)]),
        ("..2019-12-31T23:59:00.499999999", vec![(0, -2.)]),
        (
            "2019-12-31T23:59:00.5..2019-12-31T23:59:00.5",
            vec![(1, -1.)],
        ),
    ] {
        let spec = parse_sel_params(&[format!("time={range}")]).unwrap();
        assert_eq!(
            resolve_sel_range_indices_for_array(&spec[0], &coords, &meta, Some(&cf)).unwrap(),
            expected,
            "{range}"
        );
    }
}

#[test]
fn inclusive_range_with_fractional_epoch_keeps_both_endpoints() {
    let cf = CfTimeUnits::from_meta(&time_meta("seconds since 2000-01-01 00:00:00.2", None))
        .unwrap()
        .unwrap();
    let spec =
        parse_sel_params(&["time=2000-01-01T00:00:00.2..2000-01-01T00:00:00.7".into()]).unwrap();
    assert_eq!(
        resolve_sel_range_indices(&spec[0], &[0., 0.5, 0.5000000000000001], Some(&cf)).unwrap(),
        [(0, 0.), (1, 0.5)]
    );
    assert_eq!(cf.encode_iso("2000-01-01T00:00:01.34").unwrap(), 1.14);
    assert_eq!(
        cf.encode_iso("2000-01-01T00:00:00.200000000001").unwrap(),
        1e-12
    );
    assert_eq!(cf.encode_iso("1999-12-31T23:59:59.7").unwrap(), -0.5);
}

#[test]
fn cf_time_oracle_rows_3238() {
    let days = [
        "2000-01-01T00:00:00",
        "2000-01-02T00:00:00",
        "2000-01-03T00:00:00",
    ];
    for (units, calendar, values, expected) in [
        (
            "milliseconds since 1970-01-01",
            "standard",
            [946684800000_i128, 946771200000, 946857600000],
            days,
        ),
        (
            "microseconds since 2000-01-01",
            "proleptic_gregorian",
            [0, 86400000000, 172800000000],
            days,
        ),
        (
            "msec since 2000-01-01",
            "standard",
            [0, 1000, 86400000],
            [days[0], "2000-01-01T00:00:01", days[1]],
        ),
        ("days since 2000-01-01", "julian", [0, 1, 2], days),
        (
            "months since 2000-01-01",
            "360_day",
            [0, 1, 2],
            [days[0], "2000-02-01T00:00:00", "2000-03-01T00:00:00"],
        ),
    ] {
        let cf = CfTimeUnits::from_meta(&time_meta(units, Some(calendar)))
            .unwrap()
            .unwrap();
        for (value, label) in values.into_iter().zip(expected) {
            assert_eq!(
                cf.decode_i128_to_iso(value).as_deref(),
                Some(label),
                "{units}"
            );
            assert_eq!(
                cf.decode_to_iso(value as f64).as_deref(),
                Some(label),
                "{units}"
            );
            assert_eq!(cf.encode_iso(label).unwrap(), value as f64, "{units}");
        }
    }
}

#[test]
fn julian_leap_days_and_signed_cycles() {
    for year in [-400, -4, 0, 4, 1500, 1900, 2000, 2100] {
        let leap = date_to_days(year, 2, 29, CfCalendar::Julian).unwrap();
        for (offset, m, d) in [(-1, 2, 28), (0, 2, 29), (1, 3, 1)] {
            assert_eq!(
                days_to_date(leap + offset, CfCalendar::Julian),
                Some((year, m, d))
            );
            assert_eq!(
                date_to_days(year, m, d, CfCalendar::Julian).unwrap(),
                leap + offset
            );
        }
        assert!(date_to_days(year + 1, 2, 29, CfCalendar::Julian).is_err());
    }
    let cf = CfTimeUnits::from_meta(&time_meta("days since 1900-02-28", Some("julian")))
        .unwrap()
        .unwrap();
    assert_eq!(cf.decode_i128_to_iso(1).unwrap(), "1900-02-29T00:00:00");
    assert_eq!(cf.encode_iso("1900-02-29").unwrap(), 1.);
    assert_eq!(cf.encode_iso("1900-03-01").unwrap(), 2.);
}

#[test]
fn cf_metadata_errors_are_not_selection_errors() {
    for cal in [
        "standard",
        "gregorian",
        "proleptic_gregorian",
        "noleap",
        "all_leap",
        "julian",
    ] {
        let err =
            CfTimeUnits::from_meta(&time_meta("months since 2000-01-01", Some(cal))).unwrap_err();
        assert!(matches!(err, ZarrError::BadField { field: "units", .. }));
        assert!(!err.to_string().contains("invalid sel parameter"));
    }
    let err =
        CfTimeUnits::from_meta(&time_meta("days since 2000-01-01", Some("unknown"))).unwrap_err();
    assert!(matches!(err, ZarrError::UnsupportedCalendar { .. }));
    assert!(!err.to_string().contains("invalid sel parameter"));
}

#[test]
fn cf_subsecond_fractional_epoch_and_integer_bounds() {
    let cf = CfTimeUnits::from_meta(&time_meta("us since 2000-01-01T00:00:00.000001", None))
        .unwrap()
        .unwrap();
    for (n, label) in [
        (-2, "1999-12-31T23:59:59.999999"),
        (-1, "2000-01-01T00:00:00"),
        (1, "2000-01-01T00:00:00.000002"),
    ] {
        assert_eq!(cf.decode_i128_to_iso(n).unwrap(), label);
        assert_eq!(cf.encode_iso(label).unwrap(), n as f64);
    }
    let spec =
        parse_sel_params(&["time=1999-12-31T23:59:59.9999991..2000-01-01T00:00:00.0000009".into()])
            .unwrap();
    assert_eq!(
        resolve_sel_range_indices_values(&spec[0], &CoordValues::Int64(vec![-2, -1, 0]), Some(&cf))
            .unwrap(),
        vec![(1, -1.)]
    );
}

#[test]
fn cf_time_accepts_cftime_subsecond_aliases_3302() {
    let axis = CoordValues::Int64(vec![0, 1, 2]);
    for (unit, target, expected_label) in [
        (
            "millisec",
            "2000-01-01T00:00:00.001",
            "2000-01-01T00:00:00.001",
        ),
        (
            "millisecs",
            "2000-01-01T00:00:00.001",
            "2000-01-01T00:00:00.001",
        ),
        (
            "Millisec",
            "2000-01-01T00:00:00.001",
            "2000-01-01T00:00:00.001",
        ),
        (
            "microsec",
            "2000-01-01T00:00:00.000001",
            "2000-01-01T00:00:00.000001",
        ),
        (
            "microsecs",
            "2000-01-01T00:00:00.000001",
            "2000-01-01T00:00:00.000001",
        ),
        (
            "MICROSECS",
            "2000-01-01T00:00:00.000001",
            "2000-01-01T00:00:00.000001",
        ),
    ] {
        let units = format!("{unit} since 2000-01-01");
        let cf = CfTimeUnits::from_meta(&time_meta(&units, Some("standard")))
            .unwrap_or_else(|e| panic!("failed to parse {units:?}: {e}"))
            .expect("expected CF time units");
        let spec = parse_sel_params(&[format!("time={target}")]).unwrap();
        let idxs = resolve_sel_indices_values(&spec[0], &axis, Some(&cf)).unwrap();
        assert_eq!(idxs, vec![1], "unit={unit}");
        assert_eq!(
            axis.format_label(1, Some(&cf)).as_deref(),
            Some(expected_label),
            "unit={unit}"
        );
    }
}
