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
