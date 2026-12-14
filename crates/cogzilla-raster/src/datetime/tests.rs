use super::*;

#[test]
fn format_rejects_days_outside_four_digit_years() {
    for ns in [i128::MIN, i128::from(i64::MAX) * NS_PER_DAY, i128::MAX] {
        assert_eq!(format_utc_ns_rfc3339(ns), None);
    }
    for date in ["0000-01-01T00:00:00Z", "9999-12-31T23:59:59.999999999Z"] {
        let (ns, _) = parse_rfc3339_to_utc_ns(date).unwrap();
        assert_eq!(format_utc_ns_rfc3339(ns).as_deref(), Some(date));
    }
}

#[test]
fn civil_fields_lenient_skips_calendar_validation() {
    let f = parse_civil_fields(
        "2000-02-30T01:02:03.123456789012+05:30",
        CivilParseOptions::LENIENT,
    )
    .unwrap();
    assert_eq!(
        (f.year, f.month, f.day, f.hour, f.minute, f.second),
        (2000, 2, 30, 1, 2, 3)
    );
    assert_eq!(f.frac_second, 0.123456789012_f64);
    assert_eq!(f.frac_nanos, 123_456_789);
    assert_eq!(
        (f.offset_seconds, f.has_tz, f.has_time),
        (19_800, true, true)
    );
    let neg = parse_civil_fields("-0044-03-15", CivilParseOptions::LENIENT).unwrap();
    assert_eq!((neg.year, neg.has_time), (-44, false));
    let d = parse_civil_fields("2000-02-31Z", CivilParseOptions::LENIENT).unwrap();
    assert!(d.has_tz && !d.has_time);
}

#[test]
fn strict_rfc3339_rejects_invalid_gregorian_and_shape() {
    for bad in [
        "2000-02-30",
        "2001-02-29",
        "2000-04-31T00:00:00Z",
        "2000-13-01",
        "2000-1-01",
        "2000-01-01T",
        "2000-01-01T1:00:00Z",
        "2000-01-01T00:00:00.Z",
        "2000-01-01T00:00:00 UTC",
        "2000-01-01T24:00:00Z",
        "2000-01-01T00:00:61Z",
        "-0044-03-15",
        "2000-01-01Z",
    ] {
        assert_eq!(parse_rfc3339_parts(bad), None, "{bad}");
    }
    assert!(parse_rfc3339_parts("2000-02-29").is_some());
    let p = parse_rfc3339_parts("2000-01-01T00:00:60.5+01:00").unwrap();
    assert!(p.is_leap_second && p.has_tz);
    assert_eq!(
        p.nanos_utc,
        (946_684_800 - 3600 + 60) as i128 * NS_PER_SEC + 500_000_000
    );
}
