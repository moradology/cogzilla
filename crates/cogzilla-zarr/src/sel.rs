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
            Self::MaskedInteger(v) => Some(v.iter().map(|n| n.map_or(f64::NAN, |n| n as f64)).collect()),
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
/// - `dim=method::value` sets the method (`nearest`, `pad`, `ffill`, `backfill`, `bfill`).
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
                "nearest" => SelMethod::Nearest,
                "pad" | "ffill" => SelMethod::Pad,
                "backfill" | "bfill" => SelMethod::Backfill,
                other => {
                    return Err(ZarrError::InvalidSel {
                        detail: format!(
                            "unsupported sel method {other:?} on dimension {dim:?} (expected nearest, pad, ffill, backfill, bfill)"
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
            Some("360_day") => Ok(Self::Days360),
            Some(other) => Err(ZarrError::UnsupportedCalendar {
                calendar: other.to_string(),
                detail: "supported CF calendars: standard, gregorian, proleptic_gregorian, noleap/365_day, all_leap/366_day, 360_day".into(),
            }),
        }
    }

    /// Mean calendar year length in days for `trend_unit=year`.
    pub const fn days_per_year(self) -> f64 {
        match self {
            Self::Standard | Self::ProlepticGregorian => 365.2425,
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
        let step_seconds = match step_raw.trim().to_ascii_lowercase().as_str() {
            "seconds" | "second" | "secs" | "sec" | "s" => 1.0,
            "minutes" | "minute" | "mins" | "min" => 60.0,
            "hours" | "hour" | "hrs" | "hr" | "h" => 3600.0,
            "days" | "day" | "d" => 86400.0,
            other => {
                return Err(ZarrError::InvalidSel {
                    detail: format!("unsupported CF time unit step {other:?} in {units:?}"),
                });
            }
        };
        let cal_str = meta.attributes.get("calendar").and_then(Value::as_str);
        let calendar = CfCalendar::parse(cal_str)?;
        let dt = parse_iso_datetime(since_raw.trim())?;
        let (ref_days, ref_sec_of_day) = dt.to_utc_days_and_secs(calendar)?;

        Ok(Some(Self {
            step_seconds,
            ref_days,
            ref_sec_of_day,
            ref_fraction: dt.frac_second,
            calendar,
        }))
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
        let mut label = format!("{sign}{:04}-{m:02}-{d:02}T{hh:02}:{mm:02}:{ss:02}", y.unsigned_abs());
        if fraction > 0.0 {
            label.push_str(fraction.to_string().trim_start_matches('0'));
        }
        Some(label)
    }

    /// Decode an exact integer CF time value to an ISO-8601 string without `f64` rounding,
    /// returning `None` if outside the representable calendar range.
    pub fn decode_i128_to_iso(&self, value: i128) -> Option<String> {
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
        let seconds = value * self.step_seconds;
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
        let total_secs = i128::from(sec_floor) + i128::from(self.ref_sec_of_day) + i128::from(frac_carry);
        self.format_decoded_secs(total_secs, fraction)
    }

    /// Encode an ISO-8601 date/datetime string back into numeric CF time units.
    pub fn encode_iso(&self, iso: &str) -> Result<f64, ZarrError> {
        let dt = parse_iso_datetime(iso)?;
        let (days, sec_of_day) = dt.to_utc_days_and_secs(self.calendar)?;
        let delta_secs = ((days - self.ref_days) * 86400 + (sec_of_day - self.ref_sec_of_day))
            as f64
            + (dt.frac_second - self.ref_fraction);
        Ok(delta_secs / self.step_seconds)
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
            let (indices, numbers): (Vec<_>, Vec<_>) =
                vals.iter().enumerate().filter_map(|(i, v)| v.map(|n| (i, n))).unzip();
            Ok(resolve_sel_indices_int(spec, &numbers, cf_time)?.into_iter().map(|i| indices[i]).collect())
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
/// single-element, non-monotonic, or NaN-containing slices.
fn is_monotonic_descending<T: PartialOrd>(coords: &[T]) -> bool {
    coords.len() >= 2
        && coords[0] > coords[coords.len() - 1]
        && coords.windows(2).all(|w| w[0] >= w[1])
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
        i64::exact_from_f64(v).map(i128::from).or_else(|| u64::exact_from_f64(v).map(i128::from))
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
    let descending = is_monotonic_descending(coords);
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
    if coords.is_empty() {
        return Err(ZarrError::InvalidSel {
            detail: format!("coordinate array for dimension {:?} is empty", spec.dim),
        });
    }

    let c_min = coords.iter().copied().fold(f64::INFINITY, f64::min);
    let c_max = coords.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let descending = is_monotonic_descending(coords);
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

        if target < c_min - coord_tol(c_min, target) || target > c_max + coord_tol(c_max, target) {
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
                .min_by(|(_, a), (_, b)| {
                    (*a - target)
                        .abs()
                        .total_cmp(&(*b - target).abs())
                })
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
            SelMethod::Pad if descending => exact_match()
                .or_else(|| {
                    coords
                        .iter()
                        .enumerate()
                        .filter(|&(_, &v)| v.is_finite() && v >= target)
                        .min_by(|(ia, a), (ib, b)| a.total_cmp(b).then_with(|| ib.cmp(ia)))
                        .map(|(i, _)| i)
                })
                .ok_or_else(out_of_range)?,
            SelMethod::Pad => exact_match()
                .or_else(|| {
                    coords
                        .iter()
                        .enumerate()
                        .filter(|&(_, &v)| v.is_finite() && v <= target)
                        .max_by(|(_, a), (_, b)| a.total_cmp(b))
                        .map(|(i, _)| i)
                })
                .ok_or_else(out_of_range)?,
            SelMethod::Backfill if descending => exact_match()
                .or_else(|| {
                    coords
                        .iter()
                        .enumerate()
                        .filter(|&(_, &v)| v.is_finite() && v <= target)
                        .min_by(|(ia, a), (ib, b)| b.total_cmp(a).then_with(|| ia.cmp(ib)))
                        .map(|(i, _)| i)
                })
                .ok_or_else(out_of_range)?,
            SelMethod::Backfill => exact_match()
                .or_else(|| {
                    coords
                        .iter()
                        .enumerate()
                        .filter(|&(_, &v)| v.is_finite() && v >= target)
                        .min_by(|(_, a), (_, b)| a.total_cmp(b))
                        .map(|(i, _)| i)
                })
                .ok_or_else(out_of_range)?,
        };
        indices.push(idx);
    }

    Ok(indices)
}

/// Resolve an inclusive range selector (`start..end`, `start..`, or `..end`) into matching
/// `(slice_index, raw_coordinate_value)` pairs for temporal reductions.
pub fn resolve_sel_range_indices(
    spec: &SelDimSpec,
    coords: &[f64],
    cf_time: Option<&CfTimeUnits>,
) -> Result<Vec<(usize, f64)>, ZarrError> {
    if coords.is_empty() {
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
            detail: format!("expected 'start..end' range on dimension {:?}, got {raw:?}", spec.dim),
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

    let parse_bound = |s: &str| -> Result<f64, ZarrError> {
        match cf_time {
            Some(cf) => cf.encode_iso(s),
            None => {
                let parsed = s.parse::<f64>().map_err(|_| ZarrError::InvalidSel {
                    detail: format!(
                        "cannot parse range bound {s:?} as number for dimension {:?}",
                        spec.dim
                    ),
                })?;
                if !parsed.is_finite() {
                    return Err(ZarrError::InvalidSel {
                        detail: format!(
                            "non-finite range bound {s:?} for dimension {:?}",
                            spec.dim
                        ),
                    });
                }
                Ok(parsed)
            }
        }
    };

    let lo = if start_s.is_empty() { f64::NEG_INFINITY } else { parse_bound(start_s)? };
    let hi = if end_s.is_empty() { f64::INFINITY } else { parse_bound(end_s)? };
    if lo > hi {
        return Err(ZarrError::InvalidSel {
            detail: format!("range start {start_s:?} must be <= end {end_s:?} on dimension {:?}", spec.dim),
        });
    }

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

fn parse_u32_digits(s: &str, min_len: usize, max_len: usize) -> Option<u32> {
    if !(min_len..=max_len).contains(&s.len()) || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    s.parse().ok()
}

fn parse_tz_offset(tz: &str, full_input: &str) -> Result<i64, ZarrError> {
    let tz = tz.trim();
    if tz.is_empty() || tz.eq_ignore_ascii_case("z") || tz.eq_ignore_ascii_case("utc") {
        return Ok(0);
    }
    let (sign, rest) = match tz.as_bytes().first() {
        Some(b'+') => (1_i64, &tz[1..]),
        Some(b'-') => (-1_i64, &tz[1..]),
        _ => {
            return Err(ZarrError::InvalidSel {
                detail: format!("invalid timezone suffix {tz:?} in {full_input:?}"),
            });
        }
    };
    let (hh, mm) = if let Some((hh_s, mm_s)) = rest.split_once(':') {
        let Some(h) = parse_u32_digits(hh_s, 1, 2) else {
            return Err(ZarrError::InvalidSel {
                detail: format!("invalid timezone offset hours in {full_input:?}"),
            });
        };
        let Some(m) = parse_u32_digits(mm_s, 2, 2) else {
            return Err(ZarrError::InvalidSel {
                detail: format!("invalid timezone offset minutes in {full_input:?}"),
            });
        };
        (h, m)
    } else if (3..=4).contains(&rest.len()) && rest.is_ascii() {
        let (hours, minutes) = rest.split_at(rest.len() - 2);
        let Some(h) = parse_u32_digits(hours, 1, 2) else {
            return Err(ZarrError::InvalidSel {
                detail: format!("invalid timezone offset hours in {full_input:?}"),
            });
        };
        let Some(m) = parse_u32_digits(minutes, 2, 2) else {
            return Err(ZarrError::InvalidSel {
                detail: format!("invalid timezone offset minutes in {full_input:?}"),
            });
        };
        (h, m)
    } else if (1..=2).contains(&rest.len()) {
        let Some(h) = parse_u32_digits(rest, 1, 2) else {
            return Err(ZarrError::InvalidSel {
                detail: format!("invalid timezone offset hours in {full_input:?}"),
            });
        };
        (h, 0)
    } else {
        return Err(ZarrError::InvalidSel {
            detail: format!("invalid timezone offset {tz:?} in {full_input:?}"),
        });
    };

    if hh > 23 || mm > 59 {
        return Err(ZarrError::InvalidSel {
            detail: format!("timezone offset out of range in {full_input:?}"),
        });
    }
    Ok(sign * ((hh as i64) * 3600 + (mm as i64) * 60))
}

fn parse_iso_datetime(s: &str) -> Result<SimpleDateTime, ZarrError> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Err(ZarrError::InvalidSel {
            detail: format!("invalid ISO date {s:?} (expected YYYY-MM-DD[THH:MM:SS])"),
        });
    }
    let (date_raw, time_part) = match trimmed.split_once(['T', 't', ' ']) {
        Some((d, t)) => {
            let t_trimmed = t.trim();
            if t_trimmed.is_empty() {
                return Err(ZarrError::InvalidSel {
                    detail: format!("missing time component after separator in {s:?}"),
                });
            }
            (d, Some(t_trimmed))
        }
        None => (trimmed, None),
    };

    // Allow a single trailing `Z`/`z` on date-only strings (e.g. `2000-01-01Z`).
    let date_part = if time_part.is_none() {
        date_raw
            .strip_suffix('Z')
            .or_else(|| date_raw.strip_suffix('z'))
            .unwrap_or(date_raw)
    } else {
        date_raw
    };

    let negative_year = date_part.starts_with('-');
    let d_parts: Vec<&str> = date_part.strip_prefix('-').unwrap_or(date_part).split('-').collect();
    if d_parts.len() != 3 {
        return Err(ZarrError::InvalidSel {
            detail: format!("invalid ISO date {s:?} (expected YYYY-MM-DD[THH:MM:SS])"),
        });
    }
    let year_u = parse_u32_digits(d_parts[0], 1, 6).ok_or_else(|| ZarrError::InvalidSel {
        detail: format!("invalid year in {s:?}"),
    })?;
    let year = if negative_year { -(year_u as i32) } else { year_u as i32 };
    let month = parse_u32_digits(d_parts[1], 1, 2).ok_or_else(|| ZarrError::InvalidSel {
        detail: format!("invalid month in {s:?}"),
    })?;
    let day = parse_u32_digits(d_parts[2], 1, 2).ok_or_else(|| ZarrError::InvalidSel {
        detail: format!("invalid day in {s:?}"),
    })?;
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return Err(ZarrError::InvalidSel {
            detail: format!("date out of range in {s:?}"),
        });
    }

    let (hour, minute, second, frac_second, offset_seconds) = if let Some(tp) = time_part {
        // Split clock fields (`HH[:MM[:SS[.fff]]]`) from optional timezone suffix
        // (`Z`, `UTC`, `+HH:MM`, `-HH:MM`, `+HHMM`, `-HHMM`, `+HH`, `-HH`, with optional space).
        let tz_start = tp
            .bytes()
            .position(|b| !b.is_ascii_digit() && b != b':' && b != b'.')
            .unwrap_or(tp.len());
        let (clock_str, tz_str) = tp.split_at(tz_start);
        if clock_str.is_empty() {
            return Err(ZarrError::InvalidSel {
                detail: format!("invalid time component in {s:?}"),
            });
        }
        let offset_seconds = parse_tz_offset(tz_str, s)?;

        let t_parts: Vec<&str> = clock_str.split(':').collect();
        if !(1..=3).contains(&t_parts.len()) {
            return Err(ZarrError::InvalidSel {
                detail: format!("invalid time component in {s:?}"),
            });
        }
        let h = parse_u32_digits(t_parts[0], 1, 2).ok_or_else(|| ZarrError::InvalidSel {
            detail: format!("invalid hour in {s:?}"),
        })?;
        let m = if let Some(m_str) = t_parts.get(1) {
            parse_u32_digits(m_str, 1, 2).ok_or_else(|| ZarrError::InvalidSel {
                detail: format!("invalid minute in {s:?}"),
            })?
        } else {
            0
        };
        let (sec, frac) = if let Some(sec_str) = t_parts.get(2) {
            if let Some((sec_int_s, frac_s)) = sec_str.split_once('.') {
                let sec_int =
                    parse_u32_digits(sec_int_s, 1, 2).ok_or_else(|| ZarrError::InvalidSel {
                        detail: format!("invalid second in {s:?}"),
                    })?;
                if frac_s.is_empty() || !frac_s.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(ZarrError::InvalidSel {
                        detail: format!("invalid fractional second in {s:?}"),
                    });
                }
                let frac_val: f64 =
                    format!("0.{frac_s}")
                        .parse()
                        .map_err(|_| ZarrError::InvalidSel {
                            detail: format!("invalid fractional second in {s:?}"),
                        })?;
                (sec_int, frac_val)
            } else {
                let sec_int =
                    parse_u32_digits(sec_str, 1, 2).ok_or_else(|| ZarrError::InvalidSel {
                        detail: format!("invalid second in {s:?}"),
                    })?;
                (sec_int, 0.0)
            }
        } else {
            (0, 0.0)
        };

        if h > 23 || m > 59 || sec > 59 {
            return Err(ZarrError::InvalidSel {
                detail: format!("time out of range in {s:?}"),
            });
        }
        (h, m, sec, frac, offset_seconds)
    } else {
        (0, 0, 0, 0.0, 0)
    };

    Ok(SimpleDateTime {
        year,
        month,
        day,
        hour,
        minute,
        second,
        frac_second,
        offset_seconds,
    })
}

const NOLEAP_MONTH_STARTS: [i64; 13] = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334, 365];
const ALLLEAP_MONTH_STARTS: [i64; 13] = [0, 31, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335, 366];

const JULIAN_EPOCH: i64 = 719_530; // Days from Julian 0000-01-01 to Gregorian 1970-01-01.

fn date_to_days(y: i32, m: u32, d: u32, cal: CfCalendar) -> Result<i64, ZarrError> {
    if !(1..=12).contains(&m) {
        return Err(ZarrError::InvalidSel {
            detail: format!("month {m} invalid in {cal:?} calendar"),
        });
    }
    match cal {
        CfCalendar::Standard if (y, m, d) < (1582, 10, 15) => {
            let starts = if y % 4 == 0 { ALLLEAP_MONTH_STARTS } else { NOLEAP_MONTH_STARTS };
            if y < 0
                || (y, m, d) > (1582, 10, 4)
                || d == 0
                || i64::from(d) > starts[m as usize] - starts[m as usize - 1]
            {
                return Err(ZarrError::InvalidSel { detail: format!("invalid standard calendar date {y}-{m}-{d}") });
            }
            // Julian years in four-year cycles, with day zero aligned to the Unix epoch.
            let y = i64::from(y);
            Ok(365 * y + (y + 3).div_euclid(4) + starts[m as usize - 1] + i64::from(d) - 1 - JULIAN_EPOCH)
        }
        CfCalendar::Standard | CfCalendar::ProlepticGregorian => {
            if cogzilla_raster::datetime::checked_civil_date(i64::from(y), m, d).is_none() {
                return Err(ZarrError::InvalidSel {
                    detail: format!("day {d} invalid for {y:04}-{m:02} in {cal:?} calendar"),
                });
            }
            Ok(cogzilla_raster::datetime::days_from_civil(i64::from(y), m, d))
        }
        CfCalendar::NoLeap => {
            let max_d = (NOLEAP_MONTH_STARTS[m as usize] - NOLEAP_MONTH_STARTS[(m - 1) as usize]) as u32;
            if d == 0 || d > max_d {
                return Err(ZarrError::InvalidSel {
                    detail: format!("day {d} invalid for {y:04}-{m:02} in noleap calendar"),
                });
            }
            Ok((y as i64) * 365 + NOLEAP_MONTH_STARTS[(m - 1) as usize] + (d as i64 - 1))
        }
        CfCalendar::AllLeap => {
            let max_d = (ALLLEAP_MONTH_STARTS[m as usize] - ALLLEAP_MONTH_STARTS[(m - 1) as usize]) as u32;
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
        CfCalendar::Standard if days < cogzilla_raster::datetime::days_from_civil(1582, 10, 15) => {
            let z = days.checked_add(JULIAN_EPOCH)?;
            let cycle_day = z.rem_euclid(1461);
            let year = z
                .div_euclid(1461)
                .checked_mul(4)?
                .checked_add((cycle_day - 1).max(0) / 365)?;
            let year = i32::try_from(year).ok()?;
            let doy = if cycle_day < 366 { cycle_day } else { (cycle_day - 366) % 365 };
            let starts = if cycle_day < 366 { ALLLEAP_MONTH_STARTS } else { NOLEAP_MONTH_STARTS };
            let m = starts.partition_point(|&s| s <= doy);
            Some((year, m as u32, (doy - starts[m - 1] + 1) as u32))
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
mod tests {
    use super::*;
    use crate::{ChunkKeyEncoding, SampleType, Endianness, ZarrVersion};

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
        }
    }

    #[test]
    fn mixed_calendar_reform_and_signed_proleptic_year() {
        let cf = |units, cal| CfTimeUnits::from_meta(&time_meta(units, Some(cal))).unwrap().unwrap();
        let mixed = cf("days since 1582-10-04", "standard");
        assert_eq!(mixed.encode_iso("1582-10-15").unwrap(), 1.0);
        assert_eq!(mixed.decode_to_iso(1.0).as_deref(), Some("1582-10-15T00:00:00"));
        for day in 5..15 {
            assert!(mixed.encode_iso(&format!("1582-10-{day:02}")).is_err());
        }
        let leap = mixed.encode_iso("1500-02-29").unwrap();
        assert_eq!(mixed.decode_to_iso(leap).as_deref(), Some("1500-02-29T00:00:00"));
        let proleptic = cf("days since 0000-01-01", "proleptic_gregorian");
        assert_eq!(proleptic.encode_iso("-0001-12-31").unwrap(), -1.0);
        assert_eq!(proleptic.decode_to_iso(-1.0).as_deref(), Some("-0001-12-31T00:00:00"));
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
        for cal in ["standard", "proleptic_gregorian", "noleap", "all_leap", "360_day"] {
            let cf_days = CfTimeUnits::from_meta(&time_meta("days since 2000-01-01", Some(cal)))
                .unwrap()
                .unwrap();
            assert_eq!(cf_days.decode_to_iso(1e13), None, "calendar {cal} +1e13 days");
            assert_eq!(cf_days.decode_to_iso(-1e13), None, "calendar {cal} -1e13 days");
        }

        // CoordValues::format_label returns None for masked NaN / out-of-range numeric time coordinates.
        let coords = CoordValues::Numeric(vec![0.0, f64::NAN, 2.0_f64.powi(63)]);
        assert_eq!(coords.format_label(0, Some(&cf_sec)).as_deref(), Some("2000-01-01T00:00:01"));
        assert_eq!(coords.format_label(1, Some(&cf_sec)), None);
        assert_eq!(coords.format_label(2, Some(&cf_sec)), None);

        // Exact Int64/Uint64 timestamps above 2^53 do not lose precision through f64 rounding.
        let cf_360 = CfTimeUnits::from_meta(&time_meta("seconds since 2000-01-01", Some("360_day")))
            .unwrap()
            .unwrap();
        let max_360_sec: i64 = 66_795_269_179_391_999;
        assert_eq!(
            cf_360.decode_i128_to_iso(i128::from(max_360_sec)).as_deref(),
            Some("2147483647-12-30T23:59:59")
        );
        assert_eq!(cf_360.decode_i128_to_iso(i128::from(max_360_sec) + 1), None);
        assert_eq!(
            CoordValues::Int64(vec![max_360_sec]).format_label(0, Some(&cf_360)).as_deref(),
            Some("2147483647-12-30T23:59:59")
        );
        assert_eq!(
            CoordValues::Uint64(vec![max_360_sec as u64]).format_label(0, Some(&cf_360)).as_deref(),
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
        let cf = |units| CfTimeUnits::from_meta(&time_meta(units, None)).unwrap().unwrap();
        let secs = cf("seconds since 2000-01-01");
        let axis = CoordValues::Numeric(vec![0.75]);
        let spec = parse_sel_params(&["time=2000-01-01T00:00:00.75".into()]).unwrap();
        let idx = resolve_sel_indices_values(&spec[0], &axis, Some(&secs)).unwrap()[0];
        let label = axis.format_label(idx, Some(&secs)).unwrap();
        assert_eq!(label, "2000-01-01T00:00:00.75");
        assert_eq!(secs.encode_iso(&label).unwrap(), 0.75);
        assert_eq!(cf("hours since 2000-01-01 00:00:00 +530").encode_iso("2000-01-01T00:00:00Z").unwrap(), 5.5);
        let t = 1_700_000_000.0;
        let spec = parse_sel_params(&["time=1700000000..1700000000".into()]).unwrap();
        assert_eq!(resolve_sel_range_indices(&spec[0], &[t, t + 1.0 / 1024.0], None).unwrap(), [(0, t)]);
    }

    #[test]
    fn fractional_cf_epoch_selects_coordinate_zero() {
        let cf = CfTimeUnits::from_meta(&time_meta("seconds since 2000-01-01T00:00:00.500", None))
            .unwrap()
            .unwrap();
        let spec = parse_sel_params(&["time=2000-01-01T00:00:00.500".into()]).unwrap();
        assert_eq!(resolve_sel_indices(&spec[0], &[0., 0.5], Some(&cf)).unwrap(), [0]);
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
        assert!(matches!(conflict, ZarrError::InvalidSel { .. }), "{conflict}");
    }

    #[test]
    fn cf_time_gregorian_and_noleap_round_trip_and_refuse_out_of_range() {
        // 2000 is a leap year in Gregorian (Feb has 29 days), NOT in noleap (Feb has 28 days).
        let cf_std = CfTimeUnits::from_meta(&time_meta("days since 2000-01-01", Some("standard")))
            .unwrap()
            .unwrap();
        assert_eq!(cf_std.decode_to_iso(59.0).as_deref(), Some("2000-02-29T00:00:00"));
        assert_eq!(cf_std.decode_to_iso(60.0).as_deref(), Some("2000-03-01T00:00:00"));

        let cf_noleap = CfTimeUnits::from_meta(&time_meta("days since 2000-01-01", Some("noleap")))
            .unwrap()
            .unwrap();
        // In noleap, day 59 is March 1 (Feb only has 28 days!)
        assert_eq!(cf_noleap.decode_to_iso(59.0).as_deref(), Some("2000-03-01T00:00:00"));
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
        assert_eq!(got.iter().map(|&(i, _)| i).collect::<Vec<_>>(), vec![2, 3, 4, 5]);

        let open_end = parse_sel_params(&["time=2000-11-01..".into()]).unwrap();
        let got_end = resolve_sel_range_indices(&open_end[0], &coords, Some(&cf)).unwrap();
        assert_eq!(got_end.iter().map(|&(i, _)| i).collect::<Vec<_>>(), vec![10, 11]);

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
        assert!(matches!(err_near, ZarrError::InvalidSel { .. }), "{err_near}");

        let miss_spec = parse_sel_params(&["member=ens99".into()]).unwrap();
        let err_miss = resolve_sel_indices_values(&miss_spec[0], &coords, None).unwrap_err();
        assert!(matches!(err_miss, ZarrError::SelOutOfRange { .. }), "{err_miss}");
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
        assert!("bogus".parse::<SelMethod>().unwrap_err().to_string().contains("nearest"));
    }

    #[test]
    fn exact_sel_handles_small_magnitude_and_wide_span_axes_1170() {
        // Small-magnitude coordinates (e.g. optical wavelengths in meters)
        let wavelengths = [4.5e-7, 5.5e-7, 6.5e-7];
        let spec_mid = parse_sel_params(&["wavelength=5.5e-7".into()]).unwrap();
        assert_eq!(resolve_sel_indices(&spec_mid[0], &wavelengths, None).unwrap(), vec![1]);
        let spec_hi = parse_sel_params(&["wavelength=6.5e-7".into()]).unwrap();
        assert_eq!(resolve_sel_indices(&spec_hi[0], &wavelengths, None).unwrap(), vec![2]);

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
        assert_eq!(resolve_sel_indices(&spec_near[0], &wavelengths, None).unwrap(), vec![1]);
        let spec_pad = parse_sel_params(&["wavelength=pad::5.0e-7".into()]).unwrap();
        assert_eq!(resolve_sel_indices(&spec_pad[0], &wavelengths, None).unwrap(), vec![0]);
        let spec_bfill = parse_sel_params(&["wavelength=backfill::5.0e-7".into()]).unwrap();
        assert_eq!(resolve_sel_indices(&spec_bfill[0], &wavelengths, None).unwrap(), vec![1]);

        // Range selection on small-magnitude coordinates must not include neighbors via 1e-6 floor
        let spec_range = parse_sel_params(&["wavelength=5.0e-7..6.0e-7".into()]).unwrap();
        let ranged = resolve_sel_range_indices(&spec_range[0], &wavelengths, None).unwrap();
        assert_eq!(ranged.iter().map(|&(i, _)| i).collect::<Vec<_>>(), vec![1]);

        // Wide-span coordinate axis: span * 1e-9 must NOT pollute exact matching near 0..1
        let wide = [0.0, 1.0, 1_000_000_000.0];
        let spec_one = parse_sel_params(&["level=1".into()]).unwrap();
        assert_eq!(resolve_sel_indices(&spec_one[0], &wide, None).unwrap(), vec![1]);
        let spec_zero_w = parse_sel_params(&["level=0".into()]).unwrap();
        assert_eq!(resolve_sel_indices(&spec_zero_w[0], &wide, None).unwrap(), vec![0]);
        let spec_big = parse_sel_params(&["level=1000000000".into()]).unwrap();
        assert_eq!(resolve_sel_indices(&spec_big[0], &wide, None).unwrap(), vec![2]);
        let spec_half = parse_sel_params(&["level=0.5".into()]).unwrap();
        assert!(matches!(
            resolve_sel_indices(&spec_half[0], &wide, None),
            Err(ZarrError::SelOutOfRange { .. })
        ));

        // Closest candidate wins when multiple values fall within relative round-off tolerance
        let close = [1.0 - 5e-13, 1.0, 1.0 + 5e-13];
        let spec_exact = parse_sel_params(&["x=1.0".into()]).unwrap();
        assert_eq!(resolve_sel_indices(&spec_exact[0], &close, None).unwrap(), vec![1]);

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
        assert_eq!(cf_minus6.decode_to_iso(0.0).as_deref(), Some("2000-01-01T06:00:00"));
        assert_eq!(cf_minus6.decode_to_iso(6.0).as_deref(), Some("2000-01-01T12:00:00"));
        assert_eq!(cf_minus6.decode_to_iso(12.0).as_deref(), Some("2000-01-01T18:00:00"));
        assert_eq!(cf_minus6.decode_to_iso(18.0).as_deref(), Some("2000-01-02T00:00:00"));

        // 2. ISO-T positive half-hour offset: +05:30 -> previous day 18:30 UTC
        let cf_plus530 = CfTimeUnits::from_meta(&time_meta(
            "hours since 2000-01-01T00:00:00+05:30",
            Some("standard"),
        ))
        .unwrap()
        .unwrap();
        assert_eq!(cf_plus530.decode_to_iso(0.0).as_deref(), Some("1999-12-31T18:30:00"));
        assert_eq!(cf_plus530.decode_to_iso(6.0).as_deref(), Some("2000-01-01T00:30:00"));

        // 3. Trailing "UTC" after HH:MM must preserve minutes (not turn "30 UTC" into 0!)
        let cf_utc_hm = CfTimeUnits::from_meta(&time_meta(
            "minutes since 2000-01-01 12:30 UTC",
            Some("standard"),
        ))
        .unwrap()
        .unwrap();
        assert_eq!(cf_utc_hm.decode_to_iso(0.0).as_deref(), Some("2000-01-01T12:30:00"));
        assert_eq!(cf_utc_hm.decode_to_iso(60.0).as_deref(), Some("2000-01-01T13:30:00"));

        // 4. Bare HH:MM without timezone
        let cf_hm = CfTimeUnits::from_meta(&time_meta(
            "minutes since 2000-01-01 12:30",
            Some("standard"),
        ))
        .unwrap()
        .unwrap();
        assert_eq!(cf_hm.decode_to_iso(0.0).as_deref(), Some("2000-01-01T12:30:00"));

        // 5. 360_day calendar with positive offset rolling back across year boundary
        let cf_360 = CfTimeUnits::from_meta(&time_meta(
            "hours since 2000-01-01 00:00:00 +02:00",
            Some("360_day"),
        ))
        .unwrap()
        .unwrap();
        assert_eq!(cf_360.decode_to_iso(0.0).as_deref(), Some("1999-12-30T22:00:00"));

        // Compact offsets (+HHMM, -HHMM, +HH, -HH)
        let cf_compact = CfTimeUnits::from_meta(&time_meta(
            "hours since 2000-01-01T00:00:00+0530",
            Some("standard"),
        ))
        .unwrap()
        .unwrap();
        assert_eq!(cf_compact.decode_to_iso(0.0).as_deref(), Some("1999-12-31T18:30:00"));
        let cf_short_off = CfTimeUnits::from_meta(&time_meta(
            "hours since 2000-01-01T00:00:00-06",
            Some("standard"),
        ))
        .unwrap()
        .unwrap();
        assert_eq!(cf_short_off.decode_to_iso(0.0).as_deref(), Some("2000-01-01T06:00:00"));

        // sel=time= with UTC offsets against UTC axis [0, 6, 12, 18]
        let cf_utc = CfTimeUnits::from_meta(&time_meta(
            "hours since 2000-01-01 00:00:00",
            Some("standard"),
        ))
        .unwrap()
        .unwrap();
        let steps = [0.0, 6.0, 12.0, 18.0];

        let s1 = parse_sel_params(&["time=2000-01-01T11:00:00+05:00".into()]).unwrap();
        assert_eq!(resolve_sel_indices(&s1[0], &steps, Some(&cf_utc)).unwrap(), vec![1]);

        let s2 = parse_sel_params(&["time=2000-01-01T06:00:00+05:00".into()]).unwrap();
        assert!(matches!(
            resolve_sel_indices(&s2[0], &steps, Some(&cf_utc)),
            Err(ZarrError::SelOutOfRange { .. })
        ));

        let s3 = parse_sel_params(&["time=2000-01-01T06:00:00-06:00".into()]).unwrap();
        assert_eq!(resolve_sel_indices(&s3[0], &steps, Some(&cf_utc)).unwrap(), vec![2]);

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
                    Err(ZarrError::InvalidSel { .. })
                ),
                "expected InvalidSel for CF units {units:?}"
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
                resolve_sel_indices_values(&sel(&format!("time={m}::25")), &i64_desc, None)
                    .unwrap(),
                vec![0], // 30 (previous index on descending axis)
            );
            assert_eq!(
                resolve_sel_indices_values(&sel(&format!("time={m}::20")), &i64_desc, None)
                    .unwrap(),
                vec![1], // exact hit
            );
            assert_eq!(
                resolve_sel_indices_values(&sel(&format!("time={m}::30")), &i64_desc, None)
                    .unwrap(),
                vec![0],
            );
            assert_eq!(
                resolve_sel_indices_values(&sel(&format!("time={m}::10")), &i64_desc, None)
                    .unwrap(),
                vec![2],
            );
        }
        for m in ["backfill", "bfill"] {
            assert_eq!(
                resolve_sel_indices_values(&sel(&format!("time={m}::25")), &i64_asc, None).unwrap(),
                vec![2], // 30
            );
            assert_eq!(
                resolve_sel_indices_values(&sel(&format!("time={m}::25")), &i64_desc, None)
                    .unwrap(),
                vec![1], // 20 (next index on descending axis)
            );
            assert_eq!(
                resolve_sel_indices_values(&sel(&format!("time={m}::20")), &i64_desc, None)
                    .unwrap(),
                vec![1],
            );
            assert_eq!(
                resolve_sel_indices_values(&sel(&format!("time={m}::30")), &i64_desc, None)
                    .unwrap(),
                vec![0],
            );
            assert_eq!(
                resolve_sel_indices_values(&sel(&format!("time={m}::10")), &i64_desc, None)
                    .unwrap(),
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
            resolve_sel_indices_values(&sel("t=nearest::9007199254740993"), &big_asc, None)
                .unwrap(),
            vec![1], // larger label 9007199254740994
        );
        assert_eq!(
            resolve_sel_indices_values(&sel("t=nearest::9007199254740993"), &big_desc, None)
                .unwrap(),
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

        // P1 regression: f64 Pad/Backfill must not skip an exact hit when coord_tol spans a grid step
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
                resolve_sel_indices_values(
                    &sel(&format!("time={m}::2000-01-16")),
                    &cf_asc,
                    Some(&cf)
                )
                .unwrap(),
                vec![1], // 2000-01-11
            );
            assert_eq!(
                resolve_sel_indices_values(
                    &sel(&format!("time={m}::2000-01-16")),
                    &cf_desc,
                    Some(&cf)
                )
                .unwrap(),
                vec![0], // 2000-01-21 (previous index on descending axis)
            );
        }
        for m in ["backfill", "bfill"] {
            assert_eq!(
                resolve_sel_indices_values(
                    &sel(&format!("time={m}::2000-01-16")),
                    &cf_asc,
                    Some(&cf)
                )
                .unwrap(),
                vec![2], // 2000-01-21
            );
            assert_eq!(
                resolve_sel_indices_values(
                    &sel(&format!("time={m}::2000-01-16")),
                    &cf_desc,
                    Some(&cf)
                )
                .unwrap(),
                vec![1], // 2000-01-11 (next index on descending axis)
            );
        }
        // Equidistant CF time midpoint: 2000-01-06 is 5 days from both 2000-01-01 and 2000-01-11
        assert_eq!(
            resolve_sel_indices_values(&sel("time=nearest::2000-01-06"), &cf_asc, Some(&cf))
                .unwrap(),
            vec![1], // 2000-01-11 (larger timestamp)
        );
        assert_eq!(
            resolve_sel_indices_values(&sel("time=nearest::2000-01-06"), &cf_desc, Some(&cf))
                .unwrap(),
            vec![1], // 2000-01-11 (larger timestamp)
        );
        assert_eq!(
            resolve_sel_indices_values(&sel("time=nearest::2000-01-16"), &cf_asc, Some(&cf))
                .unwrap(),
            vec![2], // 2000-01-21
        );
        assert_eq!(
            resolve_sel_indices_values(&sel("time=nearest::2000-01-16"), &cf_desc, Some(&cf))
                .unwrap(),
            vec![0], // 2000-01-21
        );
    }
}
