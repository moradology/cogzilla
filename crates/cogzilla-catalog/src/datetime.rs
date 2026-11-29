//! Unified proleptic-Gregorian civil calendar arithmetic and RFC 3339 / ISO-8601
//! datetime parsing (`#846`).
//!
//! All catalog backends (`InMemoryCatalog`, `MosaicJsonCatalog`, `GeoparquetCatalog`),
//! CQL2 evaluators, and CQL2-Text timestamp normalizers share this single source of
//! truth for calendar math so leap-century handling and day-of-month validation
//! cannot drift across modules.

/// Nanoseconds in one UTC second.
pub const NS_PER_SEC: i128 = 1_000_000_000;

/// Nanoseconds in one UTC day (`86_400 * 1_000_000_000`).
pub const NS_PER_DAY: i128 = 86_400 * NS_PER_SEC;

/// Whether `year` is a leap year in the proleptic Gregorian calendar.
#[inline]
pub const fn is_leap_year(year: i64) -> bool {
    (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
}

/// Days in `month` of `year`, proleptic Gregorian.
///
/// Returns `None` when `month` is outside `1..=12`, so no caller has to know a sentinel.
#[inline]
pub const fn days_in_month(year: i64, month: u32) -> Option<u32> {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => Some(31),
        4 | 6 | 9 | 11 => Some(30),
        2 => Some(if is_leap_year(year) { 29 } else { 28 }),
        _ => None,
    }
}

/// Days since `1970-01-01` of a proleptic-Gregorian civil date (Howard Hinnant's algorithm).
#[inline]
pub const fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let m = m as i64;
    let d = d as i64;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    era * 146_097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719_468
}

/// Proleptic-Gregorian civil date `(year, month, day)` from days since `1970-01-01`.
#[inline]
pub const fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (yoe + era * 400 + if m <= 2 { 1 } else { 0 }, m as u32, d as u32)
}

/// Validate that `(y, m, d)` is a real proleptic-Gregorian calendar date.
#[inline]
pub const fn checked_civil_date(y: i64, m: u32, d: u32) -> Option<()> {
    match days_in_month(y, m) {
        Some(dim) if d >= 1 && d <= dim => Some(()),
        _ => None,
    }
}

/// Parse an RFC 3339 date or date-time (`T`, `t`, space or `_` separator) into
/// `(utc_nanos_since_epoch, is_date_only)`.
pub fn parse_rfc3339_to_utc_ns(text: &str) -> Option<(i128, bool)> {
    let t = text.trim();
    let b = t.as_bytes();
    let num = |from: usize, len: usize| -> Option<i64> {
        let part = b.get(from..from + len)?;
        part.iter()
            .all(u8::is_ascii_digit)
            .then(|| part.iter().fold(0i64, |acc, d| acc * 10 + i64::from(d - b'0')))
    };
    let year = num(0, 4)?;
    if b.get(4) != Some(&b'-') {
        return None;
    }
    let month = u32::try_from(num(5, 2)?).ok()?;
    if b.get(7) != Some(&b'-') {
        return None;
    }
    let day = u32::try_from(num(8, 2)?).ok()?;
    checked_civil_date(year, month, day)?;
    let days = days_from_civil(year, month, day) as i128;
    if b.len() == 10 {
        return Some((days * NS_PER_DAY, true));
    }
    if !matches!(b.get(10), Some(b'T' | b't' | b' ' | b'_')) {
        return None;
    }
    let hour = num(11, 2)?;
    if b.get(13) != Some(&b':') {
        return None;
    }
    let minute = num(14, 2)?;
    let mut at = 16;
    let mut second = 0i64;
    let mut nanos = 0i128;
    if b.get(at) == Some(&b':') {
        second = num(at + 1, 2)?;
        at += 3;
        if b.get(at) == Some(&b'.') {
            at += 1;
            let start = at;
            let mut frac_ns = 0i128;
            let mut scale = 100_000_000i128;
            while let Some(&d) = b.get(at) {
                if !d.is_ascii_digit() {
                    break;
                }
                if scale > 0 {
                    frac_ns += i128::from(d - b'0') * scale;
                    scale /= 10;
                }
                at += 1;
            }
            if at == start {
                return None;
            }
            nanos = frac_ns;
        }
    }
    if hour >= 24 || minute >= 60 || second >= 60 {
        return None;
    }
    let offset_secs = match &t[at..] {
        "" | "Z" | "z" => 0i64,
        zone => {
            let zb = zone.as_bytes();
            let sign = match zb.first()? {
                b'+' => 1i64,
                b'-' => -1i64,
                _ => return None,
            };
            let (oh, om) = if zb.len() == 6 && zb[3] == b':' {
                (num(at + 1, 2)?, num(at + 4, 2)?)
            } else if zb.len() == 5 {
                (num(at + 1, 2)?, num(at + 3, 2)?)
            } else {
                return None;
            };
            if oh > 23 || om > 59 {
                return None;
            }
            sign * (oh * 3600 + om * 60)
        }
    };
    let total_secs = days * 86_400 + i128::from(hour * 3600 + minute * 60 + second - offset_secs);
    Some((total_secs * NS_PER_SEC + nanos, false))
}

/// Parse an ISO-8601 / RFC 3339 year, year-month, date, or timestamp into inclusive
/// `(start_ns, end_ns)` UTC nanoseconds.
pub fn parse_iso_datetime_bounds_ns(s: &str) -> Result<(i128, i128), String> {
    let s = s.trim();
    if s.len() == 4 && s.bytes().all(|b| b.is_ascii_digit()) {
        let y: i64 = s.parse().map_err(|_| format!("invalid year '{s}'"))?;
        let d0 = days_from_civil(y, 1, 1) as i128 * NS_PER_DAY;
        let d1 = days_from_civil(y + 1, 1, 1) as i128 * NS_PER_DAY - 1;
        return Ok((d0, d1));
    }
    if s.len() == 7 && s.as_bytes().get(4) == Some(&b'-') {
        let y: i64 = s[0..4]
            .parse()
            .map_err(|_| format!("invalid datetime '{s}'"))?;
        let m: u32 = s[5..7]
            .parse()
            .map_err(|_| format!("invalid datetime '{s}'"))?;
        let dim = days_in_month(y, m).ok_or_else(|| format!("invalid month in datetime '{s}'"))?;
        let d0 = days_from_civil(y, m, 1) as i128 * NS_PER_DAY;
        let d1 = (days_from_civil(y, m, dim) as i128 + 1) * NS_PER_DAY - 1;
        return Ok((d0, d1));
    }
    let (ns, date_only) =
        parse_rfc3339_to_utc_ns(s).ok_or_else(|| format!("invalid ISO-8601 datetime '{s}'"))?;
    if date_only {
        Ok((ns, ns + NS_PER_DAY - 1))
    } else {
        Ok((ns, ns))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn days_in_month_leap_centuries_and_invalid_months() {
        let years: &[(i64, u32)] = &[
            (1600, 29),
            (1700, 28),
            (1900, 28),
            (2000, 29),
            (2024, 29),
            (2100, 28),
        ];
        for &(year, feb_days) in years {
            assert_eq!(days_in_month(year, 0), None, "year={year} m=0");
            assert_eq!(days_in_month(year, 13), None, "year={year} m=13");
            assert_eq!(days_in_month(year, u32::MAX), None, "year={year} m=MAX");
            let expected = [31, feb_days, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
            for (idx, &want) in expected.iter().enumerate() {
                let m = (idx + 1) as u32;
                assert_eq!(days_in_month(year, m), Some(want), "year={year} m={m}");
            }
        }
    }

    #[test]
    fn civil_roundtrip_epoch_and_leap_day() {
        assert_eq!(days_from_civil(1970, 1, 1), 0);
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(days_from_civil(2000, 2, 29)), (2000, 2, 29));
        assert_eq!(civil_from_days(days_from_civil(1600, 2, 29)), (1600, 2, 29));
        assert_eq!(civil_from_days(days_from_civil(2024, 12, 31)), (2024, 12, 31));
    }

    #[test]
    fn iso_bounds_and_rfc3339_accept_and_reject_same_date_and_datetime_set() {
        let cases: &[(&str, bool)] = &[
            // Valid dates & leap centuries
            ("2024-02-29", true),
            ("1600-02-29", true),
            ("2000-02-29", true),
            ("2024-01-01", true),
            ("2024-12-31", true),
            // Valid date-times with all 4 separators and timezone forms
            ("2024-01-01_00:00:00", true),
            ("2024-01-01t00:00:00Z", true),
            ("2024-01-01T00:00:00z", true),
            ("2024-01-01 00:00:00+01:00", true),
            ("2024-01-01T12:30:45-05:30", true),
            ("2024-01-01T12:30:45+0200", true),
            ("2024-01-01T12:30", true),
            ("2024-01-01T12:30Z", true),
            ("2024-01-01T12:30:45.123456789Z", true),
            ("2024-01-01T23:59:59.5-00:00", true),
            // Invalid dates & leap centuries
            ("2023-02-29", false),
            ("1700-02-29", false),
            ("1900-02-29", false),
            ("2100-02-29", false),
            ("2024-13-01", false),
            ("2024-00-10", false),
            ("2024-04-31", false),
            ("2024-01-00", false),
            ("2024-01-32", false),
            // Invalid times & timezones
            ("2024-01-01T24:00:00Z", false),
            ("2024-01-01T12:60:00Z", false),
            ("2024-01-01T12:00:60Z", false),
            ("2024-01-01T12:00:00.Z", false),
            ("2024-01-01T12:00:00+24:00", false),
            ("2024-01-01T12:00:00+01:60", false),
            ("2024-01-01X00:00:00Z", false),
            ("2024-01-01T00:00:00Zextra", false),
            ("not-a-date", false),
        ];

        for &(s, expect_ok) in cases {
            let rfc = parse_rfc3339_to_utc_ns(s);
            let iso = parse_iso_datetime_bounds_ns(s);
            assert_eq!(rfc.is_some(), expect_ok, "parse_rfc3339_to_utc_ns({s:?})");
            assert_eq!(iso.is_ok(), expect_ok, "parse_iso_datetime_bounds_ns({s:?})");
            if let (Some((ns, date_only)), Ok((lo, hi))) = (rfc, iso) {
                assert_eq!(lo, ns, "start mismatch for {s:?}");
                if date_only {
                    assert_eq!(hi, ns + NS_PER_DAY - 1, "date end mismatch for {s:?}");
                } else {
                    assert_eq!(hi, ns, "instant end mismatch for {s:?}");
                }
            }
        }
    }

    #[test]
    fn iso_bounds_year_and_year_month_widening() {
        let (y0, y1) = parse_iso_datetime_bounds_ns("2024").unwrap();
        assert_eq!(y0, days_from_civil(2024, 1, 1) as i128 * NS_PER_DAY);
        assert_eq!(y1, days_from_civil(2025, 1, 1) as i128 * NS_PER_DAY - 1);

        let (m0, m1) = parse_iso_datetime_bounds_ns("2024-02").unwrap();
        assert_eq!(m0, days_from_civil(2024, 2, 1) as i128 * NS_PER_DAY);
        assert_eq!(m1, (days_from_civil(2024, 2, 29) as i128 + 1) * NS_PER_DAY - 1);

        assert!(parse_iso_datetime_bounds_ns("2024-00").is_err());
        assert!(parse_iso_datetime_bounds_ns("2024-13").is_err());
    }
}
