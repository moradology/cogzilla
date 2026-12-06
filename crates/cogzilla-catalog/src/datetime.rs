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
mod tests;
