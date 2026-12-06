//! Proleptic-Gregorian civil calendar arithmetic and RFC 3339 / ISO-8601
//! datetime parsing and formatting.
//!
//! Shared across `cogzilla-catalog`, `cogzilla-io`, `cogzilla-zarr`, and
//! `cogzilla-wasm` so leap-century math, day-of-month validation, and UTC
//! timestamp parsing never drift across crates.

/// Nanoseconds in one UTC second.
pub const NS_PER_SEC: i128 = 1_000_000_000;

/// Nanoseconds in one UTC day (`86_400 * 1_000_000_000`).
pub const NS_PER_DAY: i128 = 86_400 * NS_PER_SEC;

/// Structured result returned by [`parse_rfc3339_parts`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParsedRfc3339 {
    /// UTC nanoseconds since `1970-01-01T00:00:00Z`.
    pub nanos_utc: i128,
    /// `true` when the input was a date-only string (`YYYY-MM-DD`).
    pub is_date_only: bool,
    /// `true` when an explicit timezone suffix (`Z`/`z` or `±HH:MM`/`±HHMM`) was present.
    pub has_tz: bool,
    /// `true` when the seconds field was `60` (leap second).
    pub is_leap_second: bool,
}

/// Whether `year` is a leap year in the proleptic Gregorian calendar.
#[inline]
#[must_use]
pub const fn is_leap_year(year: i64) -> bool {
    (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
}

/// Days in `month` of `year`, proleptic Gregorian.
///
/// Returns `None` when `month` is outside `1..=12`, so no caller has to know a sentinel.
#[inline]
#[must_use]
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
#[must_use]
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
#[must_use]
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
#[must_use]
pub const fn checked_civil_date(y: i64, m: u32, d: u32) -> Option<()> {
    match days_in_month(y, m) {
        Some(dim) if d >= 1 && d <= dim => Some(()),
        _ => None,
    }
}

/// Parse an RFC 3339 / ISO-8601 date or date-time (`T`, `t`, space, or `_` separator)
/// into [`ParsedRfc3339`].
///
/// A seconds field of `60` is accepted with `is_leap_second = true` and treated as `59`
/// plus one second, with fractional seconds and any timezone offset applied as usual.
#[must_use]
pub fn parse_rfc3339_parts(text: &str) -> Option<ParsedRfc3339> {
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
        return Some(ParsedRfc3339 {
            nanos_utc: days * NS_PER_DAY,
            is_date_only: true,
            has_tz: false,
            is_leap_second: false,
        });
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
    if hour >= 24 || minute >= 60 || second > 60 {
        return None;
    }
    let (offset_secs, has_tz) = match &t[at..] {
        "" => (0i64, false),
        "Z" | "z" => (0i64, true),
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
            (sign * (oh * 3600 + om * 60), true)
        }
    };
    let total_secs = days * 86_400 + i128::from(hour * 3600 + minute * 60 + second - offset_secs);
    Some(ParsedRfc3339 {
        nanos_utc: total_secs * NS_PER_SEC + nanos,
        is_date_only: false,
        has_tz,
        is_leap_second: second == 60,
    })
}

/// Parse an RFC 3339 date or date-time (`T`, `t`, space or `_` separator) into
/// `(utc_nanos_since_epoch, is_date_only)`.
#[must_use]
pub fn parse_rfc3339_to_utc_ns(text: &str) -> Option<(i128, bool)> {
    let p = parse_rfc3339_parts(text)?;
    Some((p.nanos_utc, p.is_date_only))
}

/// Format UTC nanoseconds since `1970-01-01T00:00:00Z` as canonical RFC 3339
/// (`YYYY-MM-DDTHH:MM:SS[.fff]Z`), preserving nanosecond precision and trimming
/// trailing fractional zeros. Returns `None` if the year falls outside `0000..=9999`.
#[must_use]
pub fn format_utc_ns_rfc3339(ns: i128) -> Option<String> {
    let total_secs = ns.div_euclid(NS_PER_SEC);
    let frac_ns = ns.rem_euclid(NS_PER_SEC) as u32;
    let days = i64::try_from(total_secs.div_euclid(86_400)).ok()?;
    let of_day = total_secs.rem_euclid(86_400) as u32;
    const DAYS: std::ops::Range<i64> = days_from_civil(0, 1, 1)..days_from_civil(10000, 1, 1);
    if !DAYS.contains(&days) {
        return None;
    }
    let (y, mo, d) = civil_from_days(days);
    let hh = of_day / 3600;
    let mm = (of_day % 3600) / 60;
    let ss = of_day % 60;
    if frac_ns == 0 {
        Some(format!("{y:04}-{mo:02}-{d:02}T{hh:02}:{mm:02}:{ss:02}Z"))
    } else {
        let frac_buf = format!("{frac_ns:09}");
        let frac = frac_buf.trim_end_matches('0');
        Some(format!("{y:04}-{mo:02}-{d:02}T{hh:02}:{mm:02}:{ss:02}.{frac}Z"))
    }
}

/// Normalize an RFC 3339 date-time (rejecting date-only strings and leading/trailing
/// whitespace) to canonical UTC `YYYY-MM-DDTHH:MM:SS[.fff]Z` with trailing fractional
/// zeros stripped.
#[must_use]
pub fn normalize_rfc3339_timestamp(text: &str) -> Option<String> {
    if text != text.trim() {
        return None;
    }
    let (ns, date_only) = parse_rfc3339_to_utc_ns(text)?;
    if date_only {
        return None;
    }
    format_utc_ns_rfc3339(ns)
}

#[cfg(test)]
mod tests {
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
}
