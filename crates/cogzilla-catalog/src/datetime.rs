//! Unified proleptic-Gregorian civil calendar arithmetic and RFC 3339 / ISO-8601
//! datetime parsing (`#846`).
//!
//! All catalog backends (`InMemoryCatalog`, `MosaicJsonCatalog`, `GeoparquetCatalog`),
//! CQL2 evaluators, and CQL2-Text timestamp normalizers share this single source of
//! truth for calendar math so leap-century handling and day-of-month validation
//! cannot drift across modules.

pub use cogzilla_raster::datetime::{
    NS_PER_DAY, NS_PER_SEC, checked_civil_date, civil_from_days, days_from_civil, days_in_month,
    format_utc_ns_rfc3339, is_leap_year, normalize_rfc3339_timestamp, parse_rfc3339_to_utc_ns,
};

/// Parse an ISO-8601 / RFC 3339 year, year-month, date, or timestamp into inclusive
/// `(start_ns, end_ns)` UTC nanoseconds.
pub fn parse_iso_datetime_bounds_ns(s: &str) -> Result<(i128, i128), crate::CatalogError> {
    let s = s.trim();
    if s.len() == 4 && s.bytes().all(|b| b.is_ascii_digit()) {
        let y: i64 = s
            .parse()
            .map_err(|_| crate::CatalogError::BadRequest(format!("invalid year '{s}'")))?;
        let d0 = days_from_civil(y, 1, 1) as i128 * NS_PER_DAY;
        let d1 = days_from_civil(y + 1, 1, 1) as i128 * NS_PER_DAY - 1;
        return Ok((d0, d1));
    }
    if s.len() == 7 && s.as_bytes().get(4) == Some(&b'-') {
        let y: i64 = s[0..4]
            .parse()
            .map_err(|_| crate::CatalogError::BadRequest(format!("invalid datetime '{s}'")))?;
        let m: u32 = s[5..7]
            .parse()
            .map_err(|_| crate::CatalogError::BadRequest(format!("invalid datetime '{s}'")))?;
        let dim = days_in_month(y, m).ok_or_else(|| {
            crate::CatalogError::BadRequest(format!("invalid month in datetime '{s}'"))
        })?;
        let d0 = days_from_civil(y, m, 1) as i128 * NS_PER_DAY;
        let d1 = (days_from_civil(y, m, dim) as i128 + 1) * NS_PER_DAY - 1;
        return Ok((d0, d1));
    }
    let (ns, date_only) = parse_rfc3339_to_utc_ns(s).ok_or_else(|| {
        crate::CatalogError::BadRequest(format!("invalid ISO-8601 datetime '{s}'"))
    })?;
    if date_only {
        Ok((ns, ns + NS_PER_DAY - 1))
    } else {
        Ok((ns, ns))
    }
}

/// Normalize a raw integer epoch timestamp (seconds, ms, us, or ns) to UTC nanoseconds.
pub fn epoch_int_to_ns(v: i64) -> i128 {
    let a = v.unsigned_abs();
    let v = v as i128;
    if a < 100_000_000_000 {
        v * 1_000_000_000
    } else if a < 100_000_000_000_000 {
        v * 1_000_000
    } else if a < 100_000_000_000_000_000 {
        v * 1_000
    } else {
        v
    }
}

/// Inclusive nanosecond interval in UTC nanoseconds since `1970-01-01T00:00:00Z`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DatetimeRange {
    pub start_ns: Option<i128>,
    pub end_ns: Option<i128>,
}

impl DatetimeRange {
    /// Parse an RFC 3339 / ISO-8601 instant or interval (`start/end`, `../end`, `start/..`,
    /// `YYYY-MM-DD`, `YYYY-MM`, or `YYYY`).
    pub fn parse(raw: &str) -> Result<Self, crate::CatalogError> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(crate::CatalogError::BadRequest("empty datetime filter".into()));
        }
        let range = if let Some((a, b)) = trimmed.split_once('/') {
            if b.contains('/') {
                return Err(crate::CatalogError::BadRequest(format!(
                    "invalid datetime interval '{raw}'"
                )));
            }
            let is_open = |s: &str| matches!(s.trim(), "" | "..");
            if is_open(a) && is_open(b) {
                return Err(crate::CatalogError::BadRequest(format!(
                    "datetime interval '{raw}' cannot be open on both ends"
                )));
            }
            let start_ns = if is_open(a) {
                None
            } else {
                Some(parse_iso_datetime_bounds_ns(a.trim())?.0)
            };
            let end_ns = if is_open(b) {
                None
            } else {
                Some(parse_iso_datetime_bounds_ns(b.trim())?.1)
            };
            Self { start_ns, end_ns }
        } else {
            if trimmed == ".." {
                return Err(crate::CatalogError::BadRequest(
                    "unbounded '..' datetime is invalid without the other endpoint".into(),
                ));
            }
            let (s, e) = parse_iso_datetime_bounds_ns(trimmed)?;
            Self {
                start_ns: Some(s),
                end_ns: Some(e),
            }
        };
        if let (Some(s), Some(e)) = (range.start_ns, range.end_ns)
            && s > e
        {
            return Err(crate::CatalogError::BadRequest(format!(
                "datetime interval '{raw}' has start after end"
            )));
        }
        Ok(range)
    }

    pub(crate) fn inclusive_bounds(self) -> (i128, i128) {
        (self.start_ns.unwrap_or(i128::MIN), self.end_ns.unwrap_or(i128::MAX))
    }

    #[inline]
    pub fn intersects(&self, item: (i128, i128)) -> bool {
        let (item_start, item_end) = item;
        if let Some(s) = self.start_ns
            && item_end < s
        {
            return false;
        }
        if let Some(e) = self.end_ns
            && item_start > e
        {
            return false;
        }
        true
    }

    #[inline]
    pub fn contains_instant(&self, ns: i128) -> bool {
        self.intersects((ns, ns))
    }

    #[inline]
    pub fn as_tuple(&self) -> (Option<i128>, Option<i128>) {
        (self.start_ns, self.end_ns)
    }

    pub fn normalized_key(&self) -> String {
        let s = self.start_ns.map_or_else(|| "..".to_string(), |v| v.to_string());
        let e = self.end_ns.map_or_else(|| "..".to_string(), |v| v.to_string());
        format!("{s}/{e}")
    }
}

/// Extract an optional [`DatetimeRange`] from a JSON object containing STAC/partition
/// datetime metadata (`datetime` string or `{min|start, max|end}` object, or
/// `start_datetime`/`datetime_min` and `end_datetime`/`datetime_max` fields).
pub fn extract_json_datetime_range(
    obj: &serde_json::Map<String, serde_json::Value>,
) -> Option<DatetimeRange> {
    if let Some(dt_val) = obj.get("datetime") {
        if let Some(s) = dt_val.as_str()
            && let Ok(range) = DatetimeRange::parse(s)
        {
            return Some(range);
        }
        if let Some(dt_obj) = dt_val.as_object() {
            let lo_s = dt_obj
                .get("min")
                .or_else(|| dt_obj.get("start"))
                .and_then(serde_json::Value::as_str);
            let hi_s = dt_obj
                .get("max")
                .or_else(|| dt_obj.get("end"))
                .and_then(serde_json::Value::as_str);
            if lo_s.is_some() || hi_s.is_some() {
                let start_ns = lo_s.and_then(|s| parse_iso_datetime_bounds_ns(s).ok()).map(|b| b.0);
                let end_ns = hi_s.and_then(|s| parse_iso_datetime_bounds_ns(s).ok()).map(|b| b.1);
                return Some(DatetimeRange { start_ns, end_ns });
            }
        }
    }
    let lo_s = obj
        .get("start_datetime")
        .or_else(|| obj.get("datetime_min"))
        .and_then(serde_json::Value::as_str);
    let hi_s = obj
        .get("end_datetime")
        .or_else(|| obj.get("datetime_max"))
        .and_then(serde_json::Value::as_str);
    if lo_s.is_some() || hi_s.is_some() {
        let start_ns = lo_s.and_then(|s| parse_iso_datetime_bounds_ns(s).ok()).map(|b| b.0);
        let end_ns = hi_s.and_then(|s| parse_iso_datetime_bounds_ns(s).ok()).map(|b| b.1);
        if start_ns.is_some() || end_ns.is_some() {
            return Some(DatetimeRange { start_ns, end_ns });
        }
    }
    None
}

/// Extract inclusive `(min_ns, max_ns)` bounds for partition/summary metadata pruning,
/// mapping open ends to `(i128::MIN, i128::MAX)`.
pub fn extract_json_datetime_bounds(
    obj: &serde_json::Map<String, serde_json::Value>,
) -> Option<(i128, i128)> {
    let r = extract_json_datetime_range(obj)?;
    Some(r.inclusive_bounds())
}

/// Extract an item's inclusive `(start_ns, end_ns)` interval from a STAC Feature or
/// plain catalog item JSON value (unwrapping `properties` if present).
pub fn extract_json_datetime_interval(v: &serde_json::Value) -> Option<(i128, i128)> {
    let props = v.get("properties").unwrap_or(v).as_object()?;
    if let Some(raw) = props.get("datetime").and_then(serde_json::Value::as_str)
        && let Ok(range) = DatetimeRange::parse(raw)
    {
        return Some(range.inclusive_bounds());
    }
    let r = extract_json_datetime_range(props)?;
    match (r.start_ns, r.end_ns) {
        (Some(s), Some(e)) => Some((s, e.max(s))),
        (Some(s), None) => Some((s, s)),
        (None, Some(e)) => Some((e, e)),
        (None, None) => None,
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
    fn leap_second_rolls_into_the_next_minute() {
        let midnight = parse_rfc3339_to_utc_ns("2017-01-01T00:00:00Z").unwrap();
        let leap_second = parse_rfc3339_to_utc_ns("2016-12-31T23:59:60Z").unwrap();
        assert_eq!(leap_second, midnight);
        assert!(!leap_second.1);
        assert_eq!(
            parse_rfc3339_to_utc_ns("2016-12-31T23:59:60.25Z").unwrap(),
            parse_rfc3339_to_utc_ns("2017-01-01T00:00:00.25Z").unwrap()
        );
        assert_eq!(
            parse_rfc3339_to_utc_ns("2017-01-01T05:29:60+05:30"),
            Some(midnight)
        );
        assert_eq!(
            parse_rfc3339_to_utc_ns("2024-06-15T12:00:60Z").unwrap(),
            parse_rfc3339_to_utc_ns("2024-06-15T12:01:00Z").unwrap()
        );

        for invalid in [
            "2016-12-31T23:59:61Z",
            "2016-12-31T23:60:00Z",
            "2016-12-31T24:00:00Z",
        ] {
            assert_eq!(parse_rfc3339_to_utc_ns(invalid), None, "{invalid}");
        }

        let year_10000_ns = i128::from(days_from_civil(10_000, 1, 1)) * NS_PER_DAY;
        assert_eq!(
            parse_rfc3339_to_utc_ns("9999-12-31T23:59:60Z"),
            Some((year_10000_ns, false))
        );
        assert_eq!(format_utc_ns_rfc3339(year_10000_ns), None);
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
            ("2016-12-31T23:59:60Z", true),
            ("2024-01-01T12:00:60Z", true),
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

    #[test]
    fn format_and_normalize_preserve_subsecond_precision_and_roundtrip() {
        let cases = [
            ("2024-06-30T23:59:59.999999999Z", "2024-06-30T23:59:59.999999999Z"),
            ("2024-06-30T23:59:59.000000001Z", "2024-06-30T23:59:59.000000001Z"),
            ("2024-06-30T23:59:59.500000000Z", "2024-06-30T23:59:59.5Z"),
            ("2024-06-30T23:59:59.000Z", "2024-06-30T23:59:59Z"),
            ("2024-01-01T00:00:00.123456+01:00", "2023-12-31T23:00:00.123456Z"),
            ("1969-12-31T23:59:59.250Z", "1969-12-31T23:59:59.25Z"),
            ("2016-12-31T23:59:60Z", "2017-01-01T00:00:00Z"),
        ];
        for (input, expected) in cases {
            let (ns, date_only) = parse_rfc3339_to_utc_ns(input).expect(input);
            assert!(!date_only, "{input}");
            let formatted = format_utc_ns_rfc3339(ns).expect(input);
            assert_eq!(formatted, expected, "format_utc_ns_rfc3339({input})");
            assert_eq!(
                normalize_rfc3339_timestamp(input).as_deref(),
                Some(expected),
                "normalize_rfc3339_timestamp({input})"
            );
            let (rt_ns, rt_date_only) = parse_rfc3339_to_utc_ns(&formatted).expect(&formatted);
            assert!(!rt_date_only);
            assert_eq!(rt_ns, ns, "roundtrip mismatch for {input}");
        }
        // Date-only and padded inputs are not normalized as timestamps.
        assert_eq!(normalize_rfc3339_timestamp("2024-06-30"), None);
        assert_eq!(normalize_rfc3339_timestamp(" 2024-06-30T00:00:00Z "), None);
    }

    #[test]
    fn all_catalog_datetime_parsers_agree() {
        let cases: &[(&str, bool)] = &[
            ("2024-02-29", true),
            ("2024-06-30T23:59:59.999999999Z", true),
            ("2024-06-30t12:30:00+0200", true),
            ("2024-06-30 12:30:00-05:30", true),
            ("2024-06-30T12:00:60Z", true),
            ("2023-02-29", false),
            ("2024-02-30", false),
            ("1900-02-29", false),
            ("2024-13-01", false),
            ("2024-06-30T24:00:00Z", false),
            ("2024-06-30T12:60:00Z", false),
            ("2024-06-30T12:00:00+24:00", false),
            ("not-a-date", false),
        ];
        for &(s, expect_ok) in cases {
            assert_eq!(
                crate::cql2::looks_like_rfc3339_datetime(s),
                expect_ok,
                "looks_like_rfc3339_datetime({s:?})"
            );
            assert_eq!(
                parse_rfc3339_to_utc_ns(s).is_some(),
                expect_ok,
                "parse_rfc3339_to_utc_ns({s:?})"
            );
            assert_eq!(
                parse_iso_datetime_bounds_ns(s).is_ok(),
                expect_ok,
                "parse_iso_datetime_bounds_ns({s:?})"
            );
            assert_eq!(
                DatetimeRange::parse(s).is_ok(),
                expect_ok,
                "DatetimeRange::parse({s:?})"
            );
            assert_eq!(
                crate::cql2::parse_datetime_param(s).is_ok(),
                expect_ok,
                "parse_datetime_param({s:?})"
            );
            if expect_ok {
                let r = DatetimeRange::parse(s).unwrap();
                let p = crate::cql2::parse_datetime_param(s).unwrap();
                assert_eq!(r.as_tuple(), p, "range vs param mismatch for {s:?}");
            }
        }
        // Intervals and year/year-month forms agree between DatetimeRange::parse and parse_datetime_param.
        for interval in [
            "2024",
            "2024-06",
            "2024-06-01/2024-06-30",
            "2024-06-01/..",
            "../2024-06-30T23:59:59.5Z",
        ] {
            let r = DatetimeRange::parse(interval).expect(interval);
            let p = crate::cql2::parse_datetime_param(interval).expect(interval);
            assert_eq!(r.as_tuple(), p, "interval mismatch for {interval:?}");
        }
    }

    #[test]
    fn json_datetime_extraction_handles_stac_and_partition_forms() {
        let stac_item = serde_json::json!({
            "properties": { "datetime": "2024-06-30T23:59:59.500Z" }
        });
        let (ns, _) = parse_rfc3339_to_utc_ns("2024-06-30T23:59:59.500Z").unwrap();
        assert_eq!(extract_json_datetime_interval(&stac_item), Some((ns, ns)));

        let open = serde_json::json!({"datetime": "1970-01-01T00:00:00Z/.."});
        assert!(
            DatetimeRange::parse("1970-01-01T00:00:01Z")
                .unwrap()
                .intersects(extract_json_datetime_interval(&open).unwrap())
        );

        let part_meta = serde_json::json!({
            "datetime": { "min": "2024-06-01", "max": "2024-06-30" }
        });
        let expected_range = DatetimeRange::parse("2024-06-01/2024-06-30").unwrap();
        assert_eq!(
            extract_json_datetime_bounds(part_meta.as_object().unwrap()),
            Some((expected_range.start_ns.unwrap(), expected_range.end_ns.unwrap()))
        );

        let open_start = serde_json::json!({ "start_datetime": "2024-06-01T00:00:00Z" });
        let (s0, _) = parse_rfc3339_to_utc_ns("2024-06-01T00:00:00Z").unwrap();
        assert_eq!(
            extract_json_datetime_bounds(open_start.as_object().unwrap()),
            Some((s0, i128::MAX))
        );
        assert_eq!(extract_json_datetime_interval(&open_start), Some((s0, s0)));
    }

    #[test]
    fn datetime_range_open_ended_inverted_and_boundary_intersections() {
        // Open-ended intervals with `..` and empty side.
        let open_lo_dots = DatetimeRange::parse("../2024-06-30").unwrap();
        let open_lo_empty = DatetimeRange::parse("/2024-06-30").unwrap();
        assert_eq!(open_lo_dots, open_lo_empty);
        assert!(open_lo_dots.start_ns.is_none());
        assert!(open_lo_dots.end_ns.is_some());
        assert!(open_lo_dots.normalized_key().starts_with("../"));

        let open_hi_dots = DatetimeRange::parse("2024-06-01/..").unwrap();
        let open_hi_empty = DatetimeRange::parse("2024-06-01/").unwrap();
        assert_eq!(open_hi_dots, open_hi_empty);
        assert!(open_hi_dots.start_ns.is_some());
        assert!(open_hi_dots.end_ns.is_none());
        assert!(open_hi_dots.normalized_key().ends_with("/.."));

        // Exact boundary intersections and containment.
        let jun = DatetimeRange::parse("2024-06-01/2024-06-30").unwrap();
        let s = jun.start_ns.unwrap();
        let e = jun.end_ns.unwrap();
        assert!(jun.contains_instant(s));
        assert!(jun.contains_instant(e));
        assert!(!jun.contains_instant(s - 1));
        assert!(!jun.contains_instant(e + 1));
        assert!(jun.intersects((s - 100, s)));
        assert!(jun.intersects((e, e + 100)));
        assert!(!jun.intersects((s - 100, s - 1)));
        assert!(!jun.intersects((e + 1, e + 100)));
        assert!(open_lo_dots.contains_instant(i128::MIN / 2));
        assert!(!open_lo_dots.contains_instant(e + 1));
        assert!(open_hi_dots.contains_instant(i128::MAX / 2));
        assert!(!open_hi_dots.contains_instant(s - 1));

        // Rejected malformed, unbounded, multi-slash, and inverted intervals.
        for bad in [
            "",
            "   ",
            "..",
            "../..",
            "/",
            "../",
            "/..",
            "2024-01-01/2024-06-01/2024-12-01",
            "2024-06-30/2024-06-01",
            // 12:00-02:00 is 14:00Z, which is after 13:00Z!
            "2024-06-01T12:00:00-02:00/2024-06-01T13:00:00Z",
            "2024-06-01/not-a-date",
        ] {
            assert!(
                matches!(DatetimeRange::parse(bad), Err(crate::CatalogError::BadRequest(_))),
                "expected BadRequest for {bad:?}"
            );
        }
    }

    #[test]
    fn epoch_int_to_ns_scales_all_units_and_negative_epochs() {
        assert_eq!(epoch_int_to_ns(i64::MIN), i128::from(i64::MIN));
        assert_eq!(epoch_int_to_ns(0), 0);
        // Seconds (< 1e11)
        assert_eq!(epoch_int_to_ns(1_700_000_000), 1_700_000_000_000_000_000);
        assert_eq!(epoch_int_to_ns(-86_400), -86_400_000_000_000);
        // Milliseconds (1e11..1e14)
        assert_eq!(epoch_int_to_ns(1_700_000_000_000), 1_700_000_000_000_000_000);
        assert_eq!(epoch_int_to_ns(-1_700_000_000_000), -1_700_000_000_000_000_000);
        // Microseconds (1e14..1e17)
        assert_eq!(epoch_int_to_ns(1_700_000_000_000_000), 1_700_000_000_000_000_000);
        assert_eq!(epoch_int_to_ns(-1_700_000_000_000_000), -1_700_000_000_000_000_000);
        // Nanoseconds (>= 1e17)
        assert_eq!(epoch_int_to_ns(1_700_000_000_000_000_123), 1_700_000_000_000_000_123);
        assert_eq!(epoch_int_to_ns(-1_700_000_000_000_000_123), -1_700_000_000_000_000_123);
    }

    #[test]
    fn rfc3339_offsets_subsecond_truncation_and_json_extraction_variants() {
        // Offsets crossing year boundaries (both positive and negative) and compact ±HHMM.
        let (pos_yr, _) = parse_rfc3339_to_utc_ns("2024-01-01T00:30:00+02:00").unwrap();
        assert_eq!(format_utc_ns_rfc3339(pos_yr).as_deref(), Some("2023-12-31T22:30:00Z"));

        let (neg_yr, _) = parse_rfc3339_to_utc_ns("2023-12-31T23:30:00-0200").unwrap();
        assert_eq!(format_utc_ns_rfc3339(neg_yr).as_deref(), Some("2024-01-01T01:30:00Z"));

        // >9 fractional digits truncate cleanly to nanosecond precision.
        let (sub, _) = parse_rfc3339_to_utc_ns("2024-06-15T12:00:00.123456789999Z").unwrap();
        assert_eq!(format_utc_ns_rfc3339(sub).as_deref(), Some("2024-06-15T12:00:00.123456789Z"));

        // Pre-1970 subsecond negative nanoseconds format properly; negative year returns None.
        assert_eq!(format_utc_ns_rfc3339(-1), Some("1969-12-31T23:59:59.999999999Z".into()));
        let neg_year_ns = i128::from(days_from_civil(-1, 12, 31)) * NS_PER_DAY;
        assert_eq!(format_utc_ns_rfc3339(neg_year_ns), None);

        // Malformed offsets and time components rejected.
        for bad in [
            "2024-06-15T12:00:00+01",
            "2024-06-15T12:00:00-24:00",
            "2024-06-15T12:00:00+00:60",
            "2024-06-15T1200:00Z",
            "2024-06-15T12:00:00.",
        ] {
            assert_eq!(parse_rfc3339_to_utc_ns(bad), None, "{bad}");
        }

        // JSON extraction variants: start/end, datetime_min/datetime_max, end-only, inverted clamping, missing.
        let start_end_obj = serde_json::json!({
            "datetime": { "start": "2024-01-01", "end": "2024-01-31" }
        });
        assert_eq!(
            extract_json_datetime_range(start_end_obj.as_object().unwrap()),
            Some(DatetimeRange::parse("2024-01-01/2024-01-31").unwrap())
        );

        let min_max_obj = serde_json::json!({
            "datetime_min": "2024-02-01T00:00:00Z",
            "datetime_max": "2024-02-29T23:59:59Z"
        });
        assert_eq!(
            extract_json_datetime_range(min_max_obj.as_object().unwrap()),
            Some(DatetimeRange::parse("2024-02-01T00:00:00Z/2024-02-29T23:59:59Z").unwrap())
        );

        let end_only = serde_json::json!({ "end_datetime": "2024-03-15T12:00:00Z" });
        let (e0, _) = parse_rfc3339_to_utc_ns("2024-03-15T12:00:00Z").unwrap();
        assert_eq!(extract_json_datetime_interval(&end_only), Some((e0, e0)));
        assert_eq!(
            extract_json_datetime_bounds(end_only.as_object().unwrap()),
            Some((i128::MIN, e0))
        );

        // Inverted start_datetime > end_datetime clamps end to start in extract_json_datetime_interval.
        let inverted = serde_json::json!({
            "start_datetime": "2024-08-01T00:00:00Z",
            "end_datetime": "2024-07-01T00:00:00Z"
        });
        let (aug, _) = parse_rfc3339_to_utc_ns("2024-08-01T00:00:00Z").unwrap();
        assert_eq!(extract_json_datetime_interval(&inverted), Some((aug, aug)));

        // Missing or unparseable fields return None.
        assert_eq!(extract_json_datetime_interval(&serde_json::json!({})), None);
        assert_eq!(
            extract_json_datetime_interval(&serde_json::json!({ "datetime": "not-a-date" })),
            None
        );
    }
}
