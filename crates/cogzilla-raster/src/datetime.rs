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
    (
        yoe + era * 400 + if m <= 2 { 1 } else { 0 },
        m as u32,
        d as u32,
    )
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

/// Fields of a parsed civil date/time with **no calendar validation** beyond
/// `month in 1..=12` and `day in 1..=31`, so `2000-02-30` is representable for 360-day,
/// `noleap`, and `all_leap` CF calendars. See [`parse_civil_fields`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CivilDateTimeFields {
    pub year: i64,
    pub month: u32,
    pub day: u32,
    pub hour: u32,
    pub minute: u32,
    /// Whole seconds (`0..=60` strict, `0..=59` lenient).
    pub second: u32,
    /// Fractional second as `f64` (`0.0..1.0`), parsed from the full digit string.
    pub frac_second: f64,
    /// Fractional second truncated to nanoseconds.
    pub frac_nanos: u32,
    /// UTC offset in seconds (`local - utc`), e.g. `+05:30` -> `19800`.
    pub offset_seconds: i64,
    /// `true` when a time component was present.
    pub has_time: bool,
    /// `true` when an explicit timezone designator was present.
    pub has_tz: bool,
}

/// Why [`parse_civil_fields`] rejected its input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CivilParseError {
    Empty,
    MissingTime,
    DateShape,
    Year,
    Month,
    Day,
    DateRange,
    TimeShape,
    Hour,
    Minute,
    Second,
    Fraction,
    TimeRange,
    TzSuffix,
    TzHours,
    TzMinutes,
    TzRange,
}

impl CivilParseError {
    /// Short human description (without the offending input).
    #[must_use]
    pub const fn describe(self) -> &'static str {
        match self {
            Self::Empty | Self::DateShape => "invalid ISO date (expected YYYY-MM-DD[THH:MM:SS])",
            Self::MissingTime => "missing time component after separator",
            Self::Year => "invalid year",
            Self::Month => "invalid month",
            Self::Day => "invalid day",
            Self::DateRange => "date out of range",
            Self::TimeShape => "invalid time component",
            Self::Hour => "invalid hour",
            Self::Minute => "invalid minute",
            Self::Second => "invalid second",
            Self::Fraction => "invalid fractional second",
            Self::TimeRange => "time out of range",
            Self::TzSuffix => "invalid timezone suffix",
            Self::TzHours => "invalid timezone offset hours",
            Self::TzMinutes => "invalid timezone offset minutes",
            Self::TzRange => "timezone offset out of range",
        }
    }
}

/// Grammar selection for [`parse_civil_fields`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CivilParseOptions {
    /// `true`: fixed-width RFC 3339 shape (`YYYY-MM-DD[(T| |_)HH:MM[:SS[.f+]][Z|±HH:MM|±HHMM]]`,
    /// leap second `60` allowed). `false`: lenient CF/ISO shape (signed 1-6 digit years,
    /// 1-2 digit fields, partial clocks, `UTC`/`±HH` zones, trailing `Z` on dates).
    pub strict_rfc3339: bool,
}

impl CivilParseOptions {
    pub const STRICT_RFC3339: Self = Self {
        strict_rfc3339: true,
    };
    pub const LENIENT: Self = Self {
        strict_rfc3339: false,
    };
}

fn digits(s: &str, min_len: usize, max_len: usize) -> Option<u32> {
    if !(min_len..=max_len).contains(&s.len()) || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    s.parse().ok()
}

fn parse_tz(tz: &str, strict: bool) -> Result<i64, CivilParseError> {
    use CivilParseError as E;
    if strict {
        let b = tz.as_bytes();
        let ok = matches!(tz, "" | "Z" | "z")
            || (matches!(b.first(), Some(b'+' | b'-'))
                && ((b.len() == 6 && b[3] == b':') || b.len() == 5));
        if !ok {
            return Err(E::TzSuffix);
        }
    }
    let tz = tz.trim();
    if tz.is_empty() || tz.eq_ignore_ascii_case("z") || tz.eq_ignore_ascii_case("utc") {
        return Ok(0);
    }
    let (sign, rest) = match tz.as_bytes().first() {
        Some(b'+') => (1_i64, &tz[1..]),
        Some(b'-') => (-1_i64, &tz[1..]),
        _ => return Err(E::TzSuffix),
    };
    let (hh, mm) = if let Some((h, m)) = rest.split_once(':') {
        (
            digits(h, 1, 2).ok_or(E::TzHours)?,
            digits(m, 2, 2).ok_or(E::TzMinutes)?,
        )
    } else if (3..=4).contains(&rest.len()) && rest.is_ascii() {
        let (h, m) = rest.split_at(rest.len() - 2);
        (
            digits(h, 1, 2).ok_or(E::TzHours)?,
            digits(m, 2, 2).ok_or(E::TzMinutes)?,
        )
    } else if (1..=2).contains(&rest.len()) {
        (digits(rest, 1, 2).ok_or(E::TzHours)?, 0)
    } else {
        return Err(E::TzSuffix);
    };
    if hh > 23 || mm > 59 {
        return Err(E::TzRange);
    }
    Ok(sign * (i64::from(hh) * 3600 + i64::from(mm) * 60))
}

/// Parse an ISO-8601 civil date or date-time into [`CivilDateTimeFields`] without any
/// calendar validation: `2000-02-30` parses (valid in `360_day`), and fractional seconds keep
/// full `f64` precision. Callers apply their own calendar rules (Gregorian via
/// [`checked_civil_date`], or CF calendars in `cogzilla-zarr`).
pub fn parse_civil_fields(
    text: &str,
    opts: CivilParseOptions,
) -> Result<CivilDateTimeFields, CivilParseError> {
    use CivilParseError as E;
    let strict = opts.strict_rfc3339;
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err(E::Empty);
    }
    let (date_raw, time_part) = if strict {
        match trimmed.len() {
            10 => (trimmed, None),
            n if n > 11 && matches!(trimmed.as_bytes()[10], b'T' | b't' | b' ' | b'_') => {
                (&trimmed[..10], trimmed.get(11..))
            }
            _ => return Err(E::DateShape),
        }
    } else {
        match trimmed.split_once(['T', 't', ' ']) {
            Some((_, t)) if t.trim().is_empty() => return Err(E::MissingTime),
            Some((d, t)) => (d, Some(t.trim())),
            None => (trimmed, None),
        }
    };
    let mut has_tz = false;
    let date_part = match time_part {
        None if !strict => {
            let stripped = date_raw.strip_suffix(['Z', 'z']);
            has_tz = stripped.is_some();
            stripped.unwrap_or(date_raw)
        }
        _ => date_raw,
    };

    let negative = !strict && date_part.starts_with('-');
    let body = if negative { &date_part[1..] } else { date_part };
    let d_parts: Vec<&str> = body.split('-').collect();
    if d_parts.len() != 3 {
        return Err(E::DateShape);
    }
    let (ylen, flen) = if strict {
        ((4, 4), (2, 2))
    } else {
        ((1, 6), (1, 2))
    };
    let year = digits(d_parts[0], ylen.0, ylen.1).ok_or(E::Year)?;
    let month = digits(d_parts[1], flen.0, flen.1).ok_or(E::Month)?;
    let day = digits(d_parts[2], flen.0, flen.1).ok_or(E::Day)?;
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return Err(E::DateRange);
    }
    let mut out = CivilDateTimeFields {
        year: if negative {
            -i64::from(year)
        } else {
            i64::from(year)
        },
        month,
        day,
        hour: 0,
        minute: 0,
        second: 0,
        frac_second: 0.0,
        frac_nanos: 0,
        offset_seconds: 0,
        has_time: false,
        has_tz,
    };
    let Some(tp) = time_part else {
        return Ok(out);
    };

    let tz_start = tp
        .bytes()
        .position(|b| !b.is_ascii_digit() && b != b':' && b != b'.')
        .unwrap_or(tp.len());
    let (clock, tz) = tp.split_at(tz_start);
    if clock.is_empty() {
        return Err(E::TimeShape);
    }
    out.offset_seconds = parse_tz(tz, strict)?;
    out.has_tz = !tz.trim().is_empty();
    out.has_time = true;

    let parts: Vec<&str> = clock.split(':').collect();
    let (min_parts, wlen) = if strict { (2, (2, 2)) } else { (1, (1, 2)) };
    if !(min_parts..=3).contains(&parts.len()) {
        return Err(E::TimeShape);
    }
    out.hour = digits(parts[0], wlen.0, wlen.1).ok_or(E::Hour)?;
    if let Some(m) = parts.get(1) {
        out.minute = digits(m, wlen.0, wlen.1).ok_or(E::Minute)?;
    }
    if let Some(sec) = parts.get(2) {
        let (whole, frac) = match sec.split_once('.') {
            Some((w, f)) => (w, Some(f)),
            None => (*sec, None),
        };
        out.second = digits(whole, wlen.0, wlen.1).ok_or(E::Second)?;
        if let Some(f) = frac {
            if f.is_empty() || !f.bytes().all(|b| b.is_ascii_digit()) {
                return Err(E::Fraction);
            }
            out.frac_second = format!("0.{f}").parse().map_err(|_| E::Fraction)?;
            let mut nanos = 0u32;
            for (i, b) in f.bytes().take(9).enumerate() {
                nanos += u32::from(b - b'0') * 10u32.pow(8 - i as u32);
            }
            out.frac_nanos = nanos;
        }
    }
    let max_sec = if strict { 60 } else { 59 };
    if out.hour > 23 || out.minute > 59 || out.second > max_sec {
        return Err(E::TimeRange);
    }
    Ok(out)
}

/// Parse an RFC 3339 / ISO-8601 date or date-time (`T`, `t`, space, or `_` separator)
/// into [`ParsedRfc3339`].
///
/// Delegates the grammar to [`parse_civil_fields`] (strict mode) and adds proleptic-Gregorian
/// day-of-month validation. A seconds field of `60` is accepted with `is_leap_second = true`
/// and treated as `59` plus one second, with fractional seconds and any timezone offset
/// applied as usual.
#[must_use]
pub fn parse_rfc3339_parts(text: &str) -> Option<ParsedRfc3339> {
    let f = parse_civil_fields(text, CivilParseOptions::STRICT_RFC3339).ok()?;
    checked_civil_date(f.year, f.month, f.day)?;
    let days = i128::from(days_from_civil(f.year, f.month, f.day));
    let secs = i128::from(f.hour * 3600 + f.minute * 60 + f.second) - i128::from(f.offset_seconds);
    Some(ParsedRfc3339 {
        nanos_utc: (days * 86_400 + secs) * NS_PER_SEC + i128::from(f.frac_nanos),
        is_date_only: !f.has_time,
        has_tz: f.has_tz,
        is_leap_second: f.second == 60,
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
        Some(format!(
            "{y:04}-{mo:02}-{d:02}T{hh:02}:{mm:02}:{ss:02}.{frac}Z"
        ))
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
mod tests;
