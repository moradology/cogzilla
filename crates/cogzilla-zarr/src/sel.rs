//! `?sel=dim=value` DSL parser, coordinate index resolution, and CF time decoding (#371).

use std::collections::BTreeMap;

use serde_json::Value;

use crate::{ArrayMeta, ZarrError};

/// Values decoded from a 1-D Zarr coordinate array (floating-point, native 64-bit integer, or
/// string labels).
#[derive(Debug, Clone, PartialEq)]
pub enum CoordValues {
    /// Floating-point or sub-64-bit numeric coordinates (all exact in IEEE-754 `f64`).
    Numeric(Vec<f64>),
    /// Exact native signed 64-bit integer coordinates (preserves precision beyond `±2^53`).
    Int64(Vec<i64>),
    /// Exact native unsigned 64-bit integer coordinates (preserves precision beyond `2^53`).
    Uint64(Vec<u64>),
    /// Native integer coordinates with CF-invalid entries excluded from selection.
    MaskedInteger(Vec<Option<i128>>),
    /// String coordinate labels.
    String(Vec<String>),
}

impl CoordValues {
    pub fn len(&self) -> usize {
        match self {
            CoordValues::Numeric(v) => v.len(),
            CoordValues::Int64(v) => v.len(),
            CoordValues::Uint64(v) => v.len(),
            Self::MaskedInteger(v) => v.len(),
            CoordValues::String(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Convert numeric coordinate variants (`Numeric`, `Int64`, `Uint64`) to `Vec<f64>`.
    /// Returns `None` for [`CoordValues::String`].
    pub fn to_f64_vec(&self) -> Option<Vec<f64>> {
        match self {
            CoordValues::Numeric(v) => Some(v.clone()),
            CoordValues::Int64(v) => Some(v.iter().map(|&x| x as f64).collect()),
            CoordValues::Uint64(v) => Some(v.iter().map(|&x| x as f64).collect()),
            Self::MaskedInteger(v) => {
                Some(v.iter().map(|n| n.map_or(f64::NAN, |n| n as f64)).collect())
            }
            CoordValues::String(_) => None,
        }
    }

    /// Format the coordinate label at `index` in its native representation (or ISO-8601 when
    /// `cf_time` is provided for numeric coordinates).
    pub fn format_label(&self, index: usize, cf_time: Option<&CfTimeUnits>) -> Option<String> {
        match self {
            CoordValues::Numeric(v) => v.get(index).and_then(|&x| match cf_time {
                Some(cf) => cf.decode_to_iso(x),
                None => Some(format!("{x}")),
            }),
            CoordValues::Int64(v) => v.get(index).and_then(|&x| match cf_time {
                Some(cf) => cf.decode_i128_to_iso(i128::from(x)),
                None => Some(x.to_string()),
            }),
            CoordValues::Uint64(v) => v.get(index).and_then(|&x| match cf_time {
                Some(cf) => cf.decode_i128_to_iso(i128::from(x)),
                None => Some(x.to_string()),
            }),
            Self::MaskedInteger(v) => v.get(index)?.and_then(|n| match cf_time {
                Some(cf) => cf.decode_i128_to_iso(n),
                None => Some(n.to_string()),
            }),
            CoordValues::String(v) => v.get(index).cloned(),
        }
    }
}

/// Selection method matching `xarray.Dataset.sel(method=...)` and `titiler.xarray`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SelMethod {
    #[default]
    Exact,
    Nearest,
    /// `pad` / `ffill`: previous coordinate in index order if no exact match
    /// (last valid `<= target` on ascending axes; last valid `>= target` on descending axes).
    Pad,
    /// `backfill` / `bfill`: next coordinate in index order if no exact match
    /// (first valid `>= target` on ascending axes; first valid `<= target` on descending axes).
    Backfill,
}

impl SelMethod {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Nearest => "nearest",
            Self::Pad => "pad",
            Self::Backfill => "backfill",
        }
    }
}

impl std::fmt::Display for SelMethod {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for SelMethod {
    type Err = cogzilla_raster::ParseEnumError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "exact" => Ok(Self::Exact),
            "nearest" => Ok(Self::Nearest),
            "pad" | "ffill" => Ok(Self::Pad),
            "backfill" | "bfill" => Ok(Self::Backfill),
            _ => Err(cogzilla_raster::ParseEnumError(format!(
                "unknown sel method '{s}' (expected one of: exact, nearest, pad, ffill, backfill, bfill)"
            ))),
        }
    }
}

/// Parsed selector for one dimension (may hold multiple values if `?sel=dim=...` is repeated).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SelDimSpec {
    pub dim: String,
    pub method: SelMethod,
    pub values: Vec<String>,
}

/// Parse repeatable `?sel=` query parameter values (e.g. `["time=nearest::2021-01-01"]`).
///
/// Rules matching `titiler.xarray`:
/// - `dim=value` selects by exact coordinate value.
/// - `dim=method::value` sets the method (`exact`, `nearest`, `pad`, `ffill`, `backfill`, `bfill`).
/// - Repeating the same dimension selects multiple values.
/// - Specifying two different methods for the same dimension returns [`ZarrError::InvalidSel`].
pub fn parse_sel_params(params: &[String]) -> Result<Vec<SelDimSpec>, ZarrError> {
    let mut by_dim: BTreeMap<String, SelDimSpec> = BTreeMap::new();
    let mut order: Vec<String> = Vec::new();

    for raw in params {
        let Some((dim_raw, rhs)) = raw.split_once('=') else {
            return Err(ZarrError::InvalidSel {
                detail: format!("sel {raw:?} must have form 'dim=value' or 'dim=method::value'"),
            });
        };
        let dim = dim_raw.trim();
        if dim.is_empty() {
            return Err(ZarrError::InvalidSel {
                detail: format!("sel {raw:?} has an empty dimension name"),
            });
        }

        let (method, val_str) = if let Some((m_str, v_str)) = rhs.split_once("::") {
            let m = match m_str.trim().to_ascii_lowercase().as_str() {
                "exact" => SelMethod::Exact,
                "nearest" => SelMethod::Nearest,
                "pad" | "ffill" => SelMethod::Pad,
                "backfill" | "bfill" => SelMethod::Backfill,
                other => {
                    return Err(ZarrError::InvalidSel {
                        detail: format!(
                            "unsupported sel method {other:?} on dimension {dim:?} (expected exact, nearest, pad, ffill, backfill, bfill)"
                        ),
                    });
                }
            };
            (m, v_str.trim())
        } else {
            (SelMethod::Exact, rhs.trim())
        };

        if val_str.is_empty() {
            return Err(ZarrError::InvalidSel {
                detail: format!("sel {raw:?} has an empty value"),
            });
        }

        if let Some(existing) = by_dim.get_mut(dim) {
            if existing.method != method {
                return Err(ZarrError::InvalidSel {
                    detail: format!(
                        "conflicting sel methods {:?} and {:?} for dimension {dim:?}",
                        existing.method, method
                    ),
                });
            }
            existing.values.push(val_str.to_string());
        } else {
            order.push(dim.to_string());
            by_dim.insert(
                dim.to_string(),
                SelDimSpec {
                    dim: dim.to_string(),
                    method,
                    values: vec![val_str.to_string()],
                },
            );
        }
    }

    Ok(order
        .into_iter()
        .filter_map(|k| by_dim.remove(&k))
        .collect())
}

/// Supported CF calendars.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CfCalendar {
    Standard,
    ProlepticGregorian,
    Julian,
    NoLeap,
    AllLeap,
    Days360,
}

impl CfCalendar {
    pub fn parse(name: Option<&str>) -> Result<Self, ZarrError> {
        match name.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            None | Some("standard") | Some("gregorian") => Ok(Self::Standard),
            Some("proleptic_gregorian") => Ok(Self::ProlepticGregorian),
            Some("noleap") | Some("365_day") => Ok(Self::NoLeap),
            Some("all_leap") | Some("366_day") => Ok(Self::AllLeap),
            Some("julian") => Ok(Self::Julian),
            Some("360_day") => Ok(Self::Days360),
            Some(other) => Err(ZarrError::UnsupportedCalendar {
                calendar: other.to_string(),
                detail: "supported CF calendars: standard, gregorian, proleptic_gregorian, julian, noleap/365_day, all_leap/366_day, 360_day".into(),
            }),
        }
    }

    /// Mean calendar year length in days for `trend_unit=year`.
    pub const fn days_per_year(self) -> f64 {
        match self {
            Self::Standard | Self::ProlepticGregorian => 365.2425,
            Self::Julian => 365.25,
            Self::NoLeap => 365.0,
            Self::AllLeap => 366.0,
            Self::Days360 => 360.0,
        }
    }
}

/// Parsed CF time `units` (`"<step> since <ref_datetime>"`) + `calendar`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CfTimeUnits {
    pub step_seconds: f64,
    pub ref_days: i64,
    pub ref_sec_of_day: i64,
    /// Fractional part of the reference second, retained separately for precise differences.
    pub ref_fraction: f64,
    pub calendar: CfCalendar,
}

const PS: i128 = 1_000_000_000_000;

fn picoseconds(f: f64) -> Option<i128> {
    let ps = (f * PS as f64).round() as i128;
    (ps as f64 / PS as f64 == f).then_some(ps)
}

impl CfTimeUnits {
    /// Inspect an array's CF `units` and `calendar` attributes; returns `Ok(None)` if not a CF
    /// time coordinate, or `Err` if `units` looks like CF time (`"... since ..."`) with an
    /// unsupported unit or calendar.
    pub fn from_meta(meta: &ArrayMeta) -> Result<Option<Self>, ZarrError> {
        let Some(units) = meta.attributes.get("units").and_then(Value::as_str) else {
            return Ok(None);
        };
        let Some((step_raw, since_raw)) = split_since(units) else {
            return Ok(None);
        };
        let cal_str = meta.attributes.get("calendar").and_then(Value::as_str);
        let calendar = CfCalendar::parse(cal_str)?;
        let step_seconds = match step_raw.trim().to_ascii_lowercase().as_str() {
            "milliseconds" | "millisecond" | "msecs" | "msec" | "ms" => 1e-3,
            "microseconds" | "microsecond" | "usecs" | "usec" | "us" => 1e-6,
            "months" | "month" if calendar == CfCalendar::Days360 => 30.0 * 86400.0,
            "seconds" | "second" | "secs" | "sec" | "s" => 1.0,
            "minutes" | "minute" | "mins" | "min" => 60.0,
            "hours" | "hour" | "hrs" | "hr" | "h" => 3600.0,
            "days" | "day" | "d" => 86400.0,
            other => {
                return Err(ZarrError::BadField {
                    field: "units",
                    detail: format!("unsupported CF time unit step {other:?} in {units:?}"),
                });
            }
        };
        let units_error = |err| match err {
            ZarrError::InvalidSel { detail } => ZarrError::BadField {
                field: "units",
                detail,
            },
            other => other,
        };
        let dt = parse_iso_datetime(since_raw.trim()).map_err(units_error)?;
        let (ref_days, ref_sec_of_day) = dt.to_utc_days_and_secs(calendar).map_err(units_error)?;

        Ok(Some(Self {
            step_seconds,
            ref_days,
            ref_sec_of_day,
            ref_fraction: dt.frac_second,
            calendar,
        }))
    }

    fn ticks_per_second(&self) -> Option<i128> {
        match self.step_seconds {
            1e-3 => Some(1000),
            1e-6 => Some(1_000_000),
            _ => None,
        }
    }

    fn format_decoded_secs(&self, total_secs: i128, fraction: f64) -> Option<String> {
        let delta_days = i64::try_from(total_secs.div_euclid(86400)).ok()?;
        let sec_of_day = total_secs.rem_euclid(86400) as i64;
        let total_days = self.ref_days.checked_add(delta_days)?;
        let (y, m, d) = days_to_date(total_days, self.calendar)?;
        let hh = sec_of_day / 3600;
        let mm = (sec_of_day % 3600) / 60;
        let ss = sec_of_day % 60;
        let sign = if y < 0 { "-" } else { "" };
        let mut label = format!(
            "{sign}{:04}-{m:02}-{d:02}T{hh:02}:{mm:02}:{ss:02}",
            y.unsigned_abs()
        );
        if fraction > 0.0 {
            label.push_str(fraction.to_string().trim_start_matches('0'));
        }
        Some(label)
    }

    /// Decode an exact integer CF time value to an ISO-8601 string without `f64` rounding,
    /// returning `None` if outside the representable calendar range.
    pub fn decode_i128_to_iso(&self, value: i128) -> Option<String> {
        if let Some(ticks) = self.ticks_per_second() {
            let seconds = value.div_euclid(ticks) + i128::from(self.ref_sec_of_day);
            let remainder = value.rem_euclid(ticks);
            // Combine decimal reference and tick fractions before rounding to f64.
            let (carry, fraction) = if let Some(start) = picoseconds(self.ref_fraction) {
                let sum = start + remainder * (PS / ticks);
                (sum / PS, (sum % PS) as f64 / PS as f64)
            } else {
                let sum = self.ref_fraction + remainder as f64 / ticks as f64;
                (sum.floor() as i128, sum.fract())
            };
            return self.format_decoded_secs(seconds + carry, fraction);
        }
        let step = self.step_seconds as i128;
        let total_secs = value
            .checked_mul(step)?
            .checked_add(i128::from(self.ref_sec_of_day))?;
        self.format_decoded_secs(total_secs, self.ref_fraction)
    }

    /// Decode a numeric CF time value to an ISO-8601 string (`YYYY-MM-DDTHH:MM:SS`),
    /// returning `None` if `value` is non-finite or outside the representable calendar range.
    pub fn decode_to_iso(&self, value: f64) -> Option<String> {
        if !value.is_finite() {
            return None;
        }
        let seconds = if let Some(ticks) = self.ticks_per_second() {
            if value.fract() == 0.0 {
                return self.decode_i128_to_iso(value as i128);
            }
            value / ticks as f64
        } else {
            value * self.step_seconds
        };
        if !seconds.is_finite() {
            return None;
        }
        let sec_floor_f = seconds.floor();
        // `i64::MAX as f64` rounds up to `2^63`, which saturates on float-to-`i64` cast.
        if !(i64::MIN as f64..9_223_372_036_854_775_808.0_f64).contains(&sec_floor_f) {
            return None;
        }
        let sec_floor = sec_floor_f as i64;
        let fraction = (seconds - sec_floor_f) + self.ref_fraction;
        let frac_carry = fraction.floor() as i64;
        let fraction = fraction.fract();
        let total_secs =
            i128::from(sec_floor) + i128::from(self.ref_sec_of_day) + i128::from(frac_carry);
        self.format_decoded_secs(total_secs, fraction)
    }

    /// Encode an ISO-8601 date/datetime string back into numeric CF time units.
    pub fn encode_iso(&self, iso: &str) -> Result<f64, ZarrError> {
        let (seconds, fraction) = self.iso_parts(iso)?;
        if fraction == self.ref_fraction && self.ticks_per_second().is_none() {
            return Ok(seconds as f64 / self.step_seconds);
        }
        // The civil parser exposes fractions as f64. Every decimal through
        // picosecond precision round-trips to this integer scale. Subtract
        // before converting the offset, including across a second boundary.
        if let (Some(start), Some(end)) = (picoseconds(self.ref_fraction), picoseconds(fraction)) {
            let elapsed = seconds * PS + end - start;
            if let Some(ticks) = self.ticks_per_second() {
                let scale = PS / ticks;
                if elapsed % scale == 0 {
                    return Ok((elapsed / scale) as f64);
                }
                return Ok(elapsed as f64 / scale as f64);
            }
            // Parse the combined decimal once. Converting a large count
            // to f64 before scaling, or adding a rounded fraction to whole
            // seconds, can both round an inclusive bound the wrong way.
            let offset =
                format!("{elapsed}e-12")
                    .parse::<f64>()
                    .map_err(|_| ZarrError::InvalidSel {
                        detail: format!("invalid time offset for {iso:?}"),
                    })?;
            return Ok(offset / self.step_seconds);
        }
        // Preserve sub-picosecond inputs accepted by the civil parser.
        Ok((seconds as f64 + (fraction - self.ref_fraction)) / self.step_seconds)
    }

    // Keep the timestamp fraction separate from the whole-second offset so
    // even a nanosecond remains distinguishable far from the reference date.
    fn iso_parts(&self, iso: &str) -> Result<(i128, f64), ZarrError> {
        let dt = parse_iso_datetime(iso)?;
        let (days, sec_of_day) = dt.to_utc_days_and_secs(self.calendar)?;
        let seconds = (i128::from(days) - i128::from(self.ref_days)) * 86400
            + i128::from(sec_of_day)
            - i128::from(self.ref_sec_of_day);
        Ok((seconds, dt.frac_second))
    }
}

/// Resolve a [`SelDimSpec`] against floating-point, native 64-bit integer, or string 1-D
/// coordinate values.
///
/// Native `Int64` and `Uint64` coordinates preserve full 64-bit precision (including adjacent
/// values above `2^53`) during parsing and matching when no CF time calendar conversion is active.
/// Approximate methods (`nearest`, `pad`, `backfill`) are refused on string coordinates.
pub fn resolve_sel_indices_values(
    spec: &SelDimSpec,
    coords: &CoordValues,
    cf_time: Option<&CfTimeUnits>,
) -> Result<Vec<usize>, ZarrError> {
    match coords {
        CoordValues::Numeric(vals) => resolve_sel_indices(spec, vals, cf_time),
        CoordValues::Int64(vals) => resolve_sel_indices_int(spec, vals, cf_time),
        CoordValues::Uint64(vals) => resolve_sel_indices_int(spec, vals, cf_time),
        CoordValues::MaskedInteger(vals) => {
            let (indices, numbers): (Vec<_>, Vec<_>) = vals
                .iter()
                .enumerate()
                .filter_map(|(i, v)| v.map(|n| (i, n)))
                .unzip();
            Ok(resolve_sel_indices_int(spec, &numbers, cf_time)?
                .into_iter()
                .map(|i| indices[i])
                .collect())
        }
        CoordValues::String(strs) => {
            if strs.is_empty() {
                return Err(ZarrError::InvalidSel {
                    detail: format!("coordinate array for dimension {:?} is empty", spec.dim),
                });
            }
            if spec.method != SelMethod::Exact {
                return Err(ZarrError::InvalidSel {
                    detail: format!(
                        "sel method {:?} is not supported for string dimension {:?}; use exact value match",
                        spec.method, spec.dim
                    ),
                });
            }
            let min = strs.first().cloned().unwrap_or_default();
            let max = strs.last().cloned().unwrap_or_default();
            let mut indices = Vec::with_capacity(spec.values.len());
            for raw_val in &spec.values {
                let idx = strs.iter().position(|s| s == raw_val).ok_or_else(|| {
                    ZarrError::SelOutOfRange {
                        dim: spec.dim.clone(),
                        requested: raw_val.clone(),
                        min: min.clone(),
                        max: max.clone(),
                    }
                })?;
                indices.push(idx);
            }
            Ok(indices)
        }
    }
}

/// Return `true` when `coords` is monotonically non-increasing and strictly decreases from
/// first to last element (e.g. `[30, 20, 10]`). Returns `false` for ascending, constant,
/// single-element, empty, or non-monotonic sequences.
///
/// Callers pass only the selectable values (masked and non-finite entries removed), so a fill
/// value never hides the direction of an axis.
fn is_monotonic_descending<T: PartialOrd + Copy>(coords: impl IntoIterator<Item = T>) -> bool {
    let mut coords = coords.into_iter();
    let Some(first) = coords.next() else {
        return false;
    };
    let mut prev = first;
    coords.all(|v| {
        let non_increasing = prev >= v;
        prev = v;
        non_increasing
    }) && first > prev
}

trait IntCoord: Copy + Ord + std::str::FromStr + std::fmt::Display {
    const LABEL: &'static str;
    fn abs_diff(self, other: Self) -> u128;
    fn exact_from_f64(v: f64) -> Option<Self>;
    fn to_f64(self) -> f64;
}

impl IntCoord for i64 {
    const LABEL: &'static str = "integer";
    #[inline]
    fn abs_diff(self, other: Self) -> u128 {
        i64::abs_diff(self, other).into()
    }
    #[inline]
    fn exact_from_f64(v: f64) -> Option<Self> {
        (v.abs() < 9_007_199_254_740_992.0)
            .then(|| cogzilla_raster::exact_i64_from_f64(v))
            .flatten()
    }
    #[inline]
    fn to_f64(self) -> f64 {
        self as f64
    }
}

impl IntCoord for u64 {
    const LABEL: &'static str = "unsigned integer";
    #[inline]
    fn abs_diff(self, other: Self) -> u128 {
        u64::abs_diff(self, other).into()
    }
    #[inline]
    fn exact_from_f64(v: f64) -> Option<Self> {
        (0.0..9_007_199_254_740_992.0)
            .contains(&v)
            .then(|| cogzilla_raster::exact_u64_from_f64(v))
            .flatten()
    }
    #[inline]
    fn to_f64(self) -> f64 {
        self as f64
    }
}

impl IntCoord for i128 {
    const LABEL: &'static str = "integer";
    fn abs_diff(self, other: Self) -> u128 {
        self.abs_diff(other)
    }
    fn exact_from_f64(v: f64) -> Option<Self> {
        i64::exact_from_f64(v)
            .map(i128::from)
            .or_else(|| u64::exact_from_f64(v).map(i128::from))
    }
    fn to_f64(self) -> f64 {
        self as f64
    }
}

fn resolve_sel_indices_int<T: IntCoord>(
    spec: &SelDimSpec,
    coords: &[T],
    cf_time: Option<&CfTimeUnits>,
) -> Result<Vec<usize>, ZarrError> {
    if cf_time.is_some() {
        let fvals: Vec<f64> = coords.iter().map(|&v| v.to_f64()).collect();
        return resolve_sel_indices(spec, &fvals, cf_time);
    }
    let Some(&first) = coords.first() else {
        return Err(ZarrError::InvalidSel {
            detail: format!("coordinate array for dimension {:?} is empty", spec.dim),
        });
    };
    let c_min = coords.iter().copied().min().unwrap_or(first);
    let c_max = coords.iter().copied().max().unwrap_or(first);
    let descending = is_monotonic_descending(coords.iter().copied());
    let out_of_range = |raw_val: &str| ZarrError::SelOutOfRange {
        dim: spec.dim.clone(),
        requested: raw_val.to_string(),
        min: c_min.to_string(),
        max: c_max.to_string(),
    };

    let mut indices = Vec::with_capacity(spec.values.len());
    for raw_val in &spec.values {
        let trimmed = raw_val.trim();
        let exact_target = if let Ok(v) = trimmed.parse::<T>() {
            Some(v)
        } else if trimmed.parse::<i128>().is_ok() {
            return Err(out_of_range(raw_val));
        } else {
            let parsed = trimmed.parse::<f64>().map_err(|_| ZarrError::InvalidSel {
                detail: format!(
                    "cannot parse sel value {raw_val:?} as {} for dimension {:?}",
                    T::LABEL,
                    spec.dim
                ),
            })?;
            if !parsed.is_finite() {
                return Err(ZarrError::InvalidSel {
                    detail: format!(
                        "non-finite sel value {raw_val:?} for dimension {:?}",
                        spec.dim
                    ),
                });
            }
            T::exact_from_f64(parsed)
        };

        if let Some(target) = exact_target {
            if target < c_min || target > c_max {
                return Err(out_of_range(raw_val));
            }
            let idx = match spec.method {
                SelMethod::Exact => coords
                    .iter()
                    .position(|&v| v == target)
                    .ok_or_else(|| out_of_range(raw_val))?,
                SelMethod::Nearest => coords
                    .iter()
                    .enumerate()
                    .min_by_key(|&(_, &v)| (v.abs_diff(target), std::cmp::Reverse(v)))
                    .map(|(i, _)| i)
                    .ok_or_else(|| out_of_range(raw_val))?,
                SelMethod::Pad if descending => coords
                    .iter()
                    .enumerate()
                    .filter(|&(_, &v)| v >= target)
                    .min_by_key(|&(i, &v)| (v, std::cmp::Reverse(i)))
                    .map(|(i, _)| i)
                    .ok_or_else(|| out_of_range(raw_val))?,
                SelMethod::Pad => coords
                    .iter()
                    .enumerate()
                    .filter(|&(_, &v)| v <= target)
                    .max_by_key(|&(_, &v)| v)
                    .map(|(i, _)| i)
                    .ok_or_else(|| out_of_range(raw_val))?,
                SelMethod::Backfill if descending => coords
                    .iter()
                    .enumerate()
                    .filter(|&(_, &v)| v <= target)
                    .min_by_key(|&(i, &v)| (std::cmp::Reverse(v), i))
                    .map(|(i, _)| i)
                    .ok_or_else(|| out_of_range(raw_val))?,
                SelMethod::Backfill => coords
                    .iter()
                    .enumerate()
                    .filter(|&(_, &v)| v >= target)
                    .min_by_key(|&(_, &v)| v)
                    .map(|(i, _)| i)
                    .ok_or_else(|| out_of_range(raw_val))?,
            };
            indices.push(idx);
        } else {
            // Non-integer finite float string (e.g. "10.5"): exact cannot match an integer axis.
            if spec.method == SelMethod::Exact {
                return Err(out_of_range(raw_val));
            }
            let fcoords: Vec<f64> = coords.iter().map(|&v| v.to_f64()).collect();
            let sub = SelDimSpec {
                dim: spec.dim.clone(),
                method: spec.method,
                values: vec![raw_val.clone()],
            };
            let resolved = resolve_sel_indices(&sub, &fcoords, None)?;
            indices.extend(resolved);
        }
    }
    Ok(indices)
}

/// Relative floating-point round-off tolerance for comparing two coordinate values.
///
/// Scales purely with the magnitude of the two values being compared (never with total axis span)
/// and has no large absolute floor, so both small-magnitude axes (e.g. `1e-7` wavelengths) and
/// wide-span axes (e.g. `[0.0, 1.0, 1e9]`) resolve exact matches accurately.
#[inline]
fn coord_tol(a: f64, b: f64) -> f64 {
    a.abs().max(b.abs()) * 1e-12
}

/// Resolve a [`SelDimSpec`] against a 1-D coordinate array's values (with optional CF time units).
///
/// Out-of-range targets always return `ZarrError::SelOutOfRange` with the available `[min, max]`
/// range — never a silent clamp.
pub fn resolve_sel_indices(
    spec: &SelDimSpec,
    coords: &[f64],
    cf_time: Option<&CfTimeUnits>,
) -> Result<Vec<usize>, ZarrError> {
    // Non-finite entries (CF-masked `NaN`s) are never selectable, so an axis with no finite value
    // is empty for selection, exactly like an all-masked `CoordValues::MaskedInteger` axis.
    if !coords.iter().any(|v| v.is_finite()) {
        return Err(ZarrError::InvalidSel {
            detail: format!("coordinate array for dimension {:?} is empty", spec.dim),
        });
    }

    let c_min = coords
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f64::INFINITY, f64::min);
    let c_max = coords
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f64::NEG_INFINITY, f64::max);
    let descending = is_monotonic_descending(coords.iter().copied().filter(|v| v.is_finite()));
    let fmt_bound = |v: f64| match cf_time {
        Some(cf) => cf.decode_to_iso(v).unwrap_or_else(|| format!("{v}")),
        None => format!("{v}"),
    };

    let mut indices = Vec::with_capacity(spec.values.len());
    for raw_val in &spec.values {
        let target = match cf_time {
            Some(cf) => cf.encode_iso(raw_val)?,
            None => {
                let parsed = raw_val.parse::<f64>().map_err(|_| ZarrError::InvalidSel {
                    detail: format!(
                        "cannot parse sel value {raw_val:?} as number for dimension {:?}",
                        spec.dim
                    ),
                })?;
                if !parsed.is_finite() {
                    return Err(ZarrError::InvalidSel {
                        detail: format!(
                            "non-finite sel value {raw_val:?} for dimension {:?}",
                            spec.dim
                        ),
                    });
                }
                parsed
            }
        };

        let out_of_bounds = match spec.method {
            SelMethod::Pad | SelMethod::Backfill => target < c_min || target > c_max,
            SelMethod::Exact | SelMethod::Nearest => {
                target < c_min - coord_tol(c_min, target)
                    || target > c_max + coord_tol(c_max, target)
            }
        };
        if out_of_bounds {
            return Err(ZarrError::SelOutOfRange {
                dim: spec.dim.clone(),
                requested: raw_val.clone(),
                min: fmt_bound(c_min),
                max: fmt_bound(c_max),
            });
        }

        let out_of_range = || ZarrError::SelOutOfRange {
            dim: spec.dim.clone(),
            requested: raw_val.clone(),
            min: fmt_bound(c_min),
            max: fmt_bound(c_max),
        };
        let exact_match = || {
            coords
                .iter()
                .enumerate()
                .filter(|&(_, &v)| v.is_finite() && (v - target).abs() <= coord_tol(v, target))
                .min_by(|(_, a), (_, b)| (*a - target).abs().total_cmp(&(*b - target).abs()))
                .map(|(i, _)| i)
        };

        let idx = match spec.method {
            SelMethod::Exact => exact_match().ok_or_else(out_of_range)?,
            SelMethod::Nearest => coords
                .iter()
                .enumerate()
                .filter(|&(_, &v)| v.is_finite())
                .min_by(|(_, a), (_, b)| {
                    (*a - target)
                        .abs()
                        .total_cmp(&(*b - target).abs())
                        .then_with(|| {
                            if **a >= target && **b >= target {
                                a.total_cmp(b)
                            } else {
                                b.total_cmp(a)
                            }
                        })
                })
                .map(|(i, _)| i)
                .ok_or_else(out_of_range)?,
            SelMethod::Pad if descending => coords
                .iter()
                .enumerate()
                .filter(|&(_, &v)| v.is_finite() && v >= target)
                .min_by(|(ia, a), (ib, b)| a.total_cmp(b).then_with(|| ib.cmp(ia)))
                .map(|(i, _)| i)
                .ok_or_else(out_of_range)?,
            SelMethod::Pad => coords
                .iter()
                .enumerate()
                .filter(|&(_, &v)| v.is_finite() && v <= target)
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .map(|(i, _)| i)
                .ok_or_else(out_of_range)?,
            SelMethod::Backfill if descending => coords
                .iter()
                .enumerate()
                .filter(|&(_, &v)| v.is_finite() && v <= target)
                .min_by(|(ia, a), (ib, b)| b.total_cmp(a).then_with(|| ia.cmp(ib)))
                .map(|(i, _)| i)
                .ok_or_else(out_of_range)?,
            SelMethod::Backfill => coords
                .iter()
                .enumerate()
                .filter(|&(_, &v)| v.is_finite() && v >= target)
                .min_by(|(_, a), (_, b)| a.total_cmp(b))
                .map(|(i, _)| i)
                .ok_or_else(out_of_range)?,
        };
        indices.push(idx);
    }

    Ok(indices)
}

fn numeric_bound(s: &str, spec: &SelDimSpec) -> Result<f64, ZarrError> {
    let parsed = s.parse::<f64>().map_err(|_| ZarrError::InvalidSel {
        detail: format!(
            "cannot parse range bound {s:?} as number for dimension {:?}",
            spec.dim
        ),
    })?;
    if !parsed.is_finite() {
        return Err(ZarrError::InvalidSel {
            detail: format!("non-finite range bound {s:?} for dimension {:?}", spec.dim),
        });
    }
    Ok(parsed)
}

fn range_parts(spec: &SelDimSpec, empty: bool) -> Result<(&str, &str), ZarrError> {
    if empty {
        return Err(ZarrError::InvalidSel {
            detail: format!("coordinate array for dimension {:?} is empty", spec.dim),
        });
    }
    if spec.method != SelMethod::Exact {
        return Err(ZarrError::InvalidSel {
            detail: format!(
                "range syntax '..' on dimension {:?} cannot be combined with method {:?}",
                spec.dim, spec.method
            ),
        });
    }
    if spec.values.len() != 1 {
        return Err(ZarrError::InvalidSel {
            detail: format!(
                "range syntax '..' on dimension {:?} cannot be repeated with additional sel values",
                spec.dim
            ),
        });
    }
    let raw = spec.values[0].as_str();
    let Some((start_raw, end_raw)) = raw.split_once("..") else {
        return Err(ZarrError::InvalidSel {
            detail: format!(
                "expected 'start..end' range on dimension {:?}, got {raw:?}",
                spec.dim
            ),
        });
    };
    let start_s = start_raw.trim();
    let end_s = end_raw.trim();
    if start_s.is_empty() && end_s.is_empty() {
        return Err(ZarrError::InvalidSel {
            detail: format!("empty range '..' on dimension {:?}", spec.dim),
        });
    }
    if start_s.contains("..") || end_s.contains("..") {
        return Err(ZarrError::InvalidSel {
            detail: format!("invalid range syntax {raw:?} on dimension {:?}", spec.dim),
        });
    }

    Ok((start_s, end_s))
}

fn range_bounds<T: PartialOrd>(
    spec: &SelDimSpec,
    (start_s, end_s): (&str, &str),
    parse: impl Fn(&str) -> Result<T, ZarrError>,
) -> Result<(Option<T>, Option<T>), ZarrError> {
    let lo = (!start_s.is_empty()).then(|| parse(start_s)).transpose()?;
    let hi = (!end_s.is_empty()).then(|| parse(end_s)).transpose()?;
    if matches!((&lo, &hi), (Some(l), Some(h)) if l > h) {
        return Err(ZarrError::InvalidSel {
            detail: format!(
                "range start {start_s:?} must be <= end {end_s:?} on dimension {:?}",
                spec.dim
            ),
        });
    }

    Ok((lo, hi))
}

// Compare normalized decimal magnitudes by decimal point position, then significant
// digits. This also orders reversed fractional bounds within the same integer gap.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
enum DecimalBound {
    Negative(std::cmp::Reverse<(i128, String)>),
    Zero,
    Positive((i128, String)),
}

impl DecimalBound {
    fn parse(s: &str, spec: &SelDimSpec) -> Result<Self, ZarrError> {
        // Use the same finite-number grammar as floating axes, but never use the
        // rounded result for ordering or membership.
        numeric_bound(s, spec)?;
        let unsigned = s.strip_prefix(['-', '+']).unwrap_or(s);
        let (mantissa, exponent) = unsigned.split_once(['e', 'E']).unwrap_or((unsigned, "0"));
        let exponent = exponent
            .parse::<i128>()
            .map_err(|_| ZarrError::InvalidSel {
                detail: format!("range exponent out of bounds in {s:?}"),
            })?;
        let point = mantissa.find('.').unwrap_or(mantissa.len());
        let digits = mantissa.replace('.', "");
        let significant = digits.trim_start_matches('0');
        if significant.is_empty() {
            return Ok(Self::Zero);
        }
        let leading = digits.len() - significant.len();
        let position = exponent
            .checked_add(point as i128 - leading as i128)
            .ok_or_else(|| ZarrError::InvalidSel {
                detail: format!("range exponent out of bounds in {s:?}"),
            })?;
        let magnitude = (position, significant.trim_end_matches('0').to_owned());
        Ok(if s.starts_with('-') {
            Self::Negative(std::cmp::Reverse(magnitude))
        } else {
            Self::Positive(magnitude)
        })
    }

    // Round lower bounds up and upper bounds down. Any magnitude with more
    // than 20 whole digits is strictly outside every signed or unsigned 64-bit axis.
    fn integer_limit(&self, lower: bool) -> i128 {
        let (negative, (position, digits)) = match self {
            Self::Zero => return 0,
            Self::Negative(std::cmp::Reverse(n)) => (true, n),
            Self::Positive(n) => (false, n),
        };
        let whole = (*position).clamp(0, 21) as usize;
        let mut magnitude = digits
            .bytes()
            .chain(std::iter::repeat(b'0'))
            .take(whole)
            .fold(0_i128, |n, d| n * 10 + i128::from(d - b'0'));
        if digits.len() > whole && lower != negative {
            magnitude += 1;
        }
        if negative { -magnitude } else { magnitude }
    }
}

/// Resolve an inclusive temporal range, preserving raw integer precision until
/// the selected values are returned. CF bounds are expressed as ISO timestamps.
pub fn resolve_sel_range_indices_values(
    spec: &SelDimSpec,
    coords: &CoordValues,
    cf_time: Option<&CfTimeUnits>,
) -> Result<Vec<(usize, f64)>, ZarrError> {
    match coords {
        CoordValues::Numeric(v) => resolve_sel_range_indices(spec, v, cf_time),
        CoordValues::String(_) => Err(ZarrError::InvalidSel {
            detail: format!(
                "range '..' is not supported on string coordinate {:?}",
                spec.dim
            ),
        }),
        CoordValues::Int64(v) => {
            integer_range(spec, v.iter().map(|&n| Some(i128::from(n))), cf_time)
        }
        CoordValues::Uint64(v) => {
            integer_range(spec, v.iter().map(|&n| Some(i128::from(n))), cf_time)
        }
        CoordValues::MaskedInteger(v) => integer_range(spec, v.iter().copied(), cf_time),
    }
}

/// Resolve a range using the source dtype to distinguish narrow integers from
/// floats in [`CoordValues::Numeric`]. Packing and CF time change the label domain.
pub fn resolve_sel_range_indices_for_array(
    spec: &SelDimSpec,
    coords: &CoordValues,
    meta: &ArrayMeta,
    cf_time: Option<&CfTimeUnits>,
) -> Result<Vec<(usize, f64)>, ZarrError> {
    use cogzilla_raster::SampleType::*;
    if let CoordValues::Numeric(values) = coords
        && matches!(meta.dtype, Int8 | Uint8 | Int16 | Uint16 | Int32 | Uint32)
        && meta.scale_offset_f64().is_none()
    {
        // Widening these coordinates was lossless, but parsing decimal bounds
        // through f64 can round a fractional endpoint onto an integer label.
        return integer_range(
            spec,
            values.iter().map(|&v| v.is_finite().then_some(v as i128)),
            cf_time,
        );
    }
    resolve_sel_range_indices_values(spec, coords, cf_time)
}

fn integer_limits(
    spec: &SelDimSpec,
    parts: (&str, &str),
    cf_time: Option<&CfTimeUnits>,
) -> Result<(i128, i128), ZarrError> {
    if let Some(cf) = cf_time {
        let (lo, hi) = range_bounds(spec, parts, |s| cf.iso_parts(s))?;
        if let Some(ticks) = cf.ticks_per_second() {
            let bound = |(seconds, fraction): (i128, f64), lower: bool| {
                let offset = match (picoseconds(fraction), picoseconds(cf.ref_fraction)) {
                    (Some(end), Some(start)) => {
                        let scale = PS / ticks;
                        if lower {
                            -(start - end).div_euclid(scale)
                        } else {
                            (end - start).div_euclid(scale)
                        }
                    }
                    _ => {
                        let delta = (fraction - cf.ref_fraction) * ticks as f64;
                        if lower {
                            delta.ceil() as i128
                        } else {
                            delta.floor() as i128
                        }
                    }
                };
                seconds * ticks + offset
            };
            return Ok((
                lo.map_or(i128::MIN, |v| bound(v, true)),
                hi.map_or(i128::MAX, |v| bound(v, false)),
            ));
        }
        let step = cf.step_seconds as i128;
        if step <= 0 || step as f64 != cf.step_seconds {
            return Err(ZarrError::InvalidSel {
                detail: "expected a positive whole-second CF time step".into(),
            });
        }
        // Remaining steps are whole seconds. Round to a second first,
        // then use Euclidean division for bounds before and after the epoch.
        return Ok((
            lo.map_or(i128::MIN, |(seconds, fraction)| {
                let ceil = seconds + i128::from(fraction > cf.ref_fraction);
                -(-ceil).div_euclid(step)
            }),
            hi.map_or(i128::MAX, |(seconds, fraction)| {
                let floor = seconds - i128::from(fraction < cf.ref_fraction);
                floor.div_euclid(step)
            }),
        ));
    }
    let parse_int = |s: &str, default| {
        if s.is_empty() {
            Ok(default)
        } else {
            s.parse::<i128>()
        }
    };
    if let (Ok(lo), Ok(hi)) = (parse_int(parts.0, i128::MIN), parse_int(parts.1, i128::MAX))
        && lo <= hi
    {
        return Ok((lo, hi));
    }
    // Decimal and scientific notation need exact ordering before rounding.
    let (start, end) = range_bounds(spec, parts, |s| DecimalBound::parse(s, spec))?;
    Ok((
        start.map_or(i128::MIN, |v| v.integer_limit(true)),
        end.map_or(i128::MAX, |v| v.integer_limit(false)),
    ))
}

fn integer_range(
    spec: &SelDimSpec,
    coords: impl ExactSizeIterator<Item = Option<i128>>,
    cf_time: Option<&CfTimeUnits>,
) -> Result<Vec<(usize, f64)>, ZarrError> {
    let parts = range_parts(spec, coords.len() == 0)?;
    let (lo, hi) = integer_limits(spec, parts, cf_time)?;
    let mut matched = Vec::new();
    let mut min = i128::MAX;
    let mut max = i128::MIN;
    for (i, value) in coords.enumerate() {
        let Some(n) = value else { continue };
        min = min.min(n);
        max = max.max(n);
        if (lo..=hi).contains(&n) {
            matched.push((i, n as f64));
        }
    }
    if matched.is_empty() {
        let label = |n: i128| {
            cf_time
                .and_then(|cf| cf.decode_i128_to_iso(n))
                .unwrap_or_else(|| n.to_string())
        };
        return Err(ZarrError::SelOutOfRange {
            dim: spec.dim.clone(),
            requested: spec.values[0].clone(),
            min: if min > max { "inf".into() } else { label(min) },
            max: if min > max { "-inf".into() } else { label(max) },
        });
    }
    Ok(matched)
}

/// Resolve an inclusive range selector (`start..end`, `start..`, or `..end`) into matching
/// `(slice_index, raw_coordinate_value)` pairs for temporal reductions.
pub fn resolve_sel_range_indices(
    spec: &SelDimSpec,
    coords: &[f64],
    cf_time: Option<&CfTimeUnits>,
) -> Result<Vec<(usize, f64)>, ZarrError> {
    let parts = range_parts(spec, coords.is_empty())?;
    let (lo, hi) = range_bounds(spec, parts, |s| match cf_time {
        Some(cf) => cf.encode_iso(s),
        None => numeric_bound(s, spec),
    })?;
    let lo = lo.unwrap_or(f64::NEG_INFINITY);
    let hi = hi.unwrap_or(f64::INFINITY);
    let raw = &spec.values[0];
    let c_min = coords.iter().copied().fold(f64::INFINITY, f64::min);
    let c_max = coords.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let fmt_bound = |v: f64| match cf_time {
        Some(cf) => cf.decode_to_iso(v).unwrap_or_else(|| format!("{v}")),
        None => format!("{v}"),
    };

    if hi < c_min || lo > c_max {
        return Err(ZarrError::SelOutOfRange {
            dim: spec.dim.clone(),
            requested: raw.to_string(),
            min: fmt_bound(c_min),
            max: fmt_bound(c_max),
        });
    }

    let matched: Vec<(usize, f64)> = coords
        .iter()
        .copied()
        .enumerate()
        .filter(|&(_, c)| c >= lo && c <= hi)
        .collect();
    if matched.is_empty() {
        return Err(ZarrError::SelOutOfRange {
            dim: spec.dim.clone(),
            requested: raw.to_string(),
            min: fmt_bound(c_min),
            max: fmt_bound(c_max),
        });
    }
    Ok(matched)
}

#[derive(Debug, Clone, Copy)]
struct SimpleDateTime {
    year: i32,
    month: u32,
    day: u32,
    hour: u32,
    minute: u32,
    second: u32,
    frac_second: f64,
    /// UTC offset in seconds (`local_time - utc_time`), e.g. `+05:30` -> `+19800`, `-06:00` -> `-21600`.
    offset_seconds: i64,
}

impl SimpleDateTime {
    /// Convert this parsed datetime into UTC `(days, sec_of_day)` in `calendar`, applying its UTC offset.
    fn to_utc_days_and_secs(self, calendar: CfCalendar) -> Result<(i64, i64), ZarrError> {
        let local_days = date_to_days(self.year, self.month, self.day, calendar)?;
        let local_sec_of_day =
            (self.hour as i64) * 3600 + (self.minute as i64) * 60 + (self.second as i64);
        let utc_secs = local_sec_of_day - self.offset_seconds;
        let delta_days = utc_secs.div_euclid(86400);
        let sec_of_day = utc_secs.rem_euclid(86400);
        Ok((local_days + delta_days, sec_of_day))
    }
}

fn split_since(units: &str) -> Option<(&str, &str)> {
    let lower = units.to_ascii_lowercase();
    let idx = lower.find(" since ")?;
    Some((&units[..idx], &units[idx + 7..]))
}

fn parse_iso_datetime(s: &str) -> Result<SimpleDateTime, ZarrError> {
    use cogzilla_raster::datetime::{CivilParseOptions, parse_civil_fields};
    // Calendar-agnostic: `2000-02-30` is valid in `360_day`; calendar checks live in `date_to_days`.
    let f =
        parse_civil_fields(s, CivilParseOptions::LENIENT).map_err(|e| ZarrError::InvalidSel {
            detail: format!("{} in {s:?}", e.describe()),
        })?;
    Ok(SimpleDateTime {
        year: f.year as i32,
        month: f.month,
        day: f.day,
        hour: f.hour,
        minute: f.minute,
        second: f.second,
        frac_second: f.frac_second,
        offset_seconds: f.offset_seconds,
    })
}

const NOLEAP_MONTH_STARTS: [i64; 13] = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334, 365];
const ALLLEAP_MONTH_STARTS: [i64; 13] =
    [0, 31, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335, 366];

const JULIAN_EPOCH: i64 = 719_530; // Days from Julian 0000-01-01 to Gregorian 1970-01-01.

fn julian_days(y: i32, m: u32, d: u32) -> Result<i64, ZarrError> {
    let starts = if y % 4 == 0 {
        ALLLEAP_MONTH_STARTS
    } else {
        NOLEAP_MONTH_STARTS
    };
    if d == 0 || i64::from(d) > starts[m as usize] - starts[m as usize - 1] {
        return Err(ZarrError::InvalidSel {
            detail: format!("invalid Julian calendar date {y}-{m}-{d}"),
        });
    }
    // Julian years in four-year cycles, with day zero aligned to the Unix epoch.
    let y = i64::from(y);
    Ok(365 * y + (y + 3).div_euclid(4) + starts[m as usize - 1] + i64::from(d) - 1 - JULIAN_EPOCH)
}

fn julian_date(days: i64) -> Option<(i32, u32, u32)> {
    let z = days.checked_add(JULIAN_EPOCH)?;
    let cycle_day = z.rem_euclid(1461);
    let year = z
        .div_euclid(1461)
        .checked_mul(4)?
        .checked_add((cycle_day - 1).max(0) / 365)?;
    let year = i32::try_from(year).ok()?;
    let doy = if cycle_day < 366 {
        cycle_day
    } else {
        (cycle_day - 366) % 365
    };
    let starts = if cycle_day < 366 {
        ALLLEAP_MONTH_STARTS
    } else {
        NOLEAP_MONTH_STARTS
    };
    let m = starts.partition_point(|&s| s <= doy);
    Some((year, m as u32, (doy - starts[m - 1] + 1) as u32))
}

fn date_to_days(y: i32, m: u32, d: u32, cal: CfCalendar) -> Result<i64, ZarrError> {
    if !(1..=12).contains(&m) {
        return Err(ZarrError::InvalidSel {
            detail: format!("month {m} invalid in {cal:?} calendar"),
        });
    }
    match cal {
        CfCalendar::Julian => julian_days(y, m, d),
        CfCalendar::Standard if (y, m, d) < (1582, 10, 15) => {
            if y < 0 || (y, m, d) > (1582, 10, 4) {
                return Err(ZarrError::InvalidSel {
                    detail: format!("invalid standard calendar date {y}-{m}-{d}"),
                });
            }
            julian_days(y, m, d)
        }
        CfCalendar::Standard | CfCalendar::ProlepticGregorian => {
            if cogzilla_raster::datetime::checked_civil_date(i64::from(y), m, d).is_none() {
                return Err(ZarrError::InvalidSel {
                    detail: format!("day {d} invalid for {y:04}-{m:02} in {cal:?} calendar"),
                });
            }
            Ok(cogzilla_raster::datetime::days_from_civil(
                i64::from(y),
                m,
                d,
            ))
        }
        CfCalendar::NoLeap => {
            let max_d =
                (NOLEAP_MONTH_STARTS[m as usize] - NOLEAP_MONTH_STARTS[(m - 1) as usize]) as u32;
            if d == 0 || d > max_d {
                return Err(ZarrError::InvalidSel {
                    detail: format!("day {d} invalid for {y:04}-{m:02} in noleap calendar"),
                });
            }
            Ok((y as i64) * 365 + NOLEAP_MONTH_STARTS[(m - 1) as usize] + (d as i64 - 1))
        }
        CfCalendar::AllLeap => {
            let max_d =
                (ALLLEAP_MONTH_STARTS[m as usize] - ALLLEAP_MONTH_STARTS[(m - 1) as usize]) as u32;
            if d == 0 || d > max_d {
                return Err(ZarrError::InvalidSel {
                    detail: format!("day {d} invalid for {y:04}-{m:02} in all_leap calendar"),
                });
            }
            Ok((y as i64) * 366 + ALLLEAP_MONTH_STARTS[(m - 1) as usize] + (d as i64 - 1))
        }
        CfCalendar::Days360 => {
            if d == 0 || d > 30 {
                return Err(ZarrError::InvalidSel {
                    detail: format!("day {d} invalid in 360_day calendar"),
                });
            }
            Ok((y as i64) * 360 + ((m - 1) as i64) * 30 + (d as i64 - 1))
        }
    }
}

fn days_to_date(days: i64, cal: CfCalendar) -> Option<(i32, u32, u32)> {
    match cal {
        CfCalendar::Julian => julian_date(days),
        CfCalendar::Standard if days < cogzilla_raster::datetime::days_from_civil(1582, 10, 15) => {
            julian_date(days)
        }
        CfCalendar::Standard | CfCalendar::ProlepticGregorian => {
            days.checked_add(719_468)?;
            let (year, month, day) = cogzilla_raster::datetime::civil_from_days(days);
            let year = i32::try_from(year).ok()?;
            Some((year, month, day))
        }
        CfCalendar::NoLeap => {
            let y = i32::try_from(days.div_euclid(365)).ok()?;
            let doy = days.rem_euclid(365);
            let m = NOLEAP_MONTH_STARTS.partition_point(|&s| s <= doy);
            let d = doy - NOLEAP_MONTH_STARTS[m - 1] + 1;
            Some((y, m as u32, d as u32))
        }
        CfCalendar::AllLeap => {
            let y = i32::try_from(days.div_euclid(366)).ok()?;
            let doy = days.rem_euclid(366);
            let m = ALLLEAP_MONTH_STARTS.partition_point(|&s| s <= doy);
            let d = doy - ALLLEAP_MONTH_STARTS[m - 1] + 1;
            Some((y, m as u32, d as u32))
        }
        CfCalendar::Days360 => {
            let y = i32::try_from(days.div_euclid(360)).ok()?;
            let doy = days.rem_euclid(360);
            let m = (doy / 30) + 1;
            let d = (doy % 30) + 1;
            Some((y, m as u32, d as u32))
        }
    }
}

#[cfg(test)]
mod tests;
