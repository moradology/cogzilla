//! Pure-Rust CQL2 evaluator for STAC-GeoParquet partition pruning, RowGroup statistics
//! pushdown, and row-level filtering (compatible with `default-features = false` builds).

use std::collections::BTreeSet;

use cogzilla_parquet::{ColumnOrder, ColumnStats, FileMetaData, LeafColumn, PhysicalType, RowGroupMetaData, TimeUnit};
use serde_json::Value;

use crate::CatalogError;
use crate::datetime::{DatetimeRange, NS_PER_DAY};
pub use crate::datetime::parse_rfc3339_to_utc_ns;
use super::text as cql2_text;

/// Three-valued Kleene logic used for conservative interval pruning and SQL/CQL2 row evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TriBool {
    True,
    False,
    Unknown,
}

impl TriBool {
    #[inline]
    pub fn and(self, other: Self) -> Self {
        match (self, other) {
            (Self::False, _) | (_, Self::False) => Self::False,
            (Self::True, Self::True) => Self::True,
            _ => Self::Unknown,
        }
    }

    #[inline]
    pub fn or(self, other: Self) -> Self {
        match (self, other) {
            (Self::True, _) | (_, Self::True) => Self::True,
            (Self::False, Self::False) => Self::False,
            _ => Self::Unknown,
        }
    }

    #[inline]
    pub fn negate(self) -> Self {
        match self {
            Self::True => Self::False,
            Self::False => Self::True,
            Self::Unknown => Self::Unknown,
        }
    }
}

impl std::ops::Not for TriBool {
    type Output = Self;

    #[inline]
    fn not(self) -> Self {
        self.negate()
    }
}

/// Conservative partition/RowGroup pruning outcome.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PruneDecision {
    MaybeMatch,
    DefiniteSkip,
}

/// Summary statistics for a single property at partition or RowGroup granularity.
#[derive(Debug, Clone)]
pub enum PropertyBound {
    Int(i64, i64),
    Float(f64, f64),
    TimestampNs(i128, i128),
    StrRange(String, String),
    StrValues(Vec<String>),
    Bool(bool, bool),
}

#[derive(Debug, Clone)]
pub struct ColumnStatSummary {
    pub bound: Option<PropertyBound>,
    pub null_count: Option<i64>,
    pub num_rows: Option<i64>,
}

/// Typed value of a single cell in a decoded row.
#[derive(Debug, Clone, PartialEq)]
pub enum RowValue {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    TimestampNs(i128),
    Bbox([f64; 4]),
}

/// Compiled CQL2 predicate supporting partition/RowGroup stats pruning and exact row evaluation.
#[derive(Debug, Clone)]
pub struct Cql2Filter {
    ast: Value,
    canonical: String,
    properties: Vec<String>,
}

impl Cql2Filter {
    /// Parse a CQL2-text or CQL2-JSON filter into canonical AST form using `http::cql2_text`.
    pub fn parse(filter: &str, filter_lang: Option<&str>) -> Result<Self, CatalogError> {
        let lang = filter_lang.unwrap_or("cql2-text");
        if !matches!(lang, "cql2-text" | "cql2-json") {
            return Err(CatalogError::BadRequest(format!(
                "unsupported filter-lang '{lang}' (expected 'cql2-text' or 'cql2-json')"
            )));
        }
        let ast = if lang == "cql2-json" {
            let given: Value = serde_json::from_str(filter)
                .map_err(|e| CatalogError::InvalidCql2(format!("invalid CQL2 JSON filter: {e}")))?;
            cql2_text::json_to_json_exact(&given)?
        } else if filter.trim_start().starts_with('{') {
            let given: Value = serde_json::from_str(filter)
                .map_err(|e| CatalogError::InvalidCql2(format!("invalid CQL2 JSON filter: {e}")))?;
            cql2_text::json_to_json_exact(&given)?
        } else {
            cql2_text::to_json_exact(filter)?
        };
        validate_supported_ops(&ast)?;
        let canonical = ast.to_string();
        let mut props = BTreeSet::new();
        collect_properties(&ast, &mut props);
        Ok(Self {
            ast,
            canonical,
            properties: props.into_iter().collect(),
        })
    }

    pub fn canonical_json(&self) -> &str {
        &self.canonical
    }

    pub fn referenced_properties(&self) -> &[String] {
        &self.properties
    }

    /// Prune a partition or abstract summary store using three-valued interval logic.
    pub fn prune_with<F>(&self, lookup: &F) -> PruneDecision
    where
        F: Fn(&str) -> Option<ColumnStatSummary>,
    {
        match eval_node_bounds(&self.ast, lookup) {
            TriBool::False => PruneDecision::DefiniteSkip,
            TriBool::True | TriBool::Unknown => PruneDecision::MaybeMatch,
        }
    }

    /// Prune a Parquet `RowGroupMetaData` using `ColumnStats` + `ColumnOrder::TypeDefinedOrder`.
    pub fn prune_row_group<F>(
        &self,
        meta: &FileMetaData,
        rg: &RowGroupMetaData,
        leaf_lookup: &F,
    ) -> PruneDecision
    where
        F: Fn(&str) -> Option<usize>,
    {
        let lookup = |prop: &str| -> Option<ColumnStatSummary> {
            let li = leaf_lookup(prop)?;
            let leaf = meta.leaves.get(li)?;
            let cm = rg.columns.get(li)?.meta_data.as_ref()?;
            let st = cm.statistics.as_ref()?;
            let order = meta.column_order(li);
            Some(summary_from_parquet_stats(
                leaf,
                order,
                st,
                rg.num_rows,
            ))
        };
        self.prune_with(&lookup)
    }

    /// Exact row-level evaluation; returns `true` iff the predicate evaluates to `TriBool::True`.
    pub fn eval_row<F>(&self, row_lookup: &F) -> bool
    where
        F: Fn(&str) -> Option<RowValue>,
    {
        eval_node_row(&self.ast, row_lookup) == TriBool::True
    }
}

/// Convert Parquet `ColumnStats` + `LeafColumn` + `ColumnOrder` into a typed [`ColumnStatSummary`].
pub fn summary_from_parquet_stats(
    leaf: &LeafColumn,
    order: ColumnOrder,
    stats: &ColumnStats,
    num_rows: i64,
) -> ColumnStatSummary {
    let bound = if let Some((unit, _utc)) = leaf.timestamp_unit() {
        stats
            .min_max_i64(leaf, order)
            .map(|(lo, hi)| PropertyBound::TimestampNs(scale_ts_to_ns(lo, unit), scale_ts_to_ns(hi, unit)))
    } else if leaf.is_date() {
        stats.min_max_i64(leaf, order).map(|(lo, hi)| {
            PropertyBound::TimestampNs((lo as i128) * NS_PER_DAY, (hi as i128) * NS_PER_DAY)
        })
    } else {
        match leaf.physical_type {
            PhysicalType::Int32 | PhysicalType::Int64 => stats
                .min_max_i64(leaf, order)
                .map(|(lo, hi)| PropertyBound::Int(lo, hi)),
            PhysicalType::Float | PhysicalType::Double => stats
                .min_max_f64(leaf, order)
                .map(|(lo, hi)| PropertyBound::Float(lo, hi)),
            PhysicalType::Boolean => stats
                .min_max_bool(leaf, order)
                .map(|(lo, hi)| PropertyBound::Bool(lo, hi)),
            PhysicalType::ByteArray => stats.min_max_str(leaf, order).map(|(lo, hi)| {
                PropertyBound::StrRange(lo.to_string(), hi.to_string())
            }),
            _ => None,
        }
    };
    ColumnStatSummary {
        bound,
        null_count: stats.null_count,
        num_rows: Some(num_rows),
    }
}

#[inline]
pub fn scale_ts_to_ns(v: i64, unit: TimeUnit) -> i128 {
    match unit {
        TimeUnit::Millis => (v as i128) * 1_000_000,
        TimeUnit::Micros => (v as i128) * 1_000,
        TimeUnit::Nanos => v as i128,
    }
}

fn is_supported_geoparquet_op(op: &str) -> bool {
    matches!(
        op,
        "and"
            | "or"
            | "not"
            | "isNull"
            | "="
            | "<>"
            | "<"
            | "<="
            | ">"
            | ">="
            | "between"
            | "in"
            | "like"
            | "t_after"
            | "t_before"
            | "t_during"
            | "t_intersects"
            | "t_equals"
            | "t_contains"
            | "t_disjoint"
            | "t_overlaps"
            | "t_meets"
            | "t_metBy"
            | "t_starts"
            | "t_startedBy"
            | "t_finishes"
            | "t_finishedBy"
            | "t_overlappedBy"
            | "+"
            | "-"
            | "*"
            | "/"
            | "%"
            | "^"
            | "div"
            | "casei"
            | "accenti"
    )
}

fn validate_supported_ops(v: &Value) -> Result<(), CatalogError> {
    match v {
        Value::Object(map) => {
            if let Some(op) = map.get("op").and_then(Value::as_str) {
                if !is_supported_geoparquet_op(op) {
                    return Err(CatalogError::InvalidCql2(format!(
                        "unsupported CQL2 operator '{op}' for GeoParquet evaluation"
                    )));
                }
                if let Some(args) = map.get("args").and_then(Value::as_array) {
                    for arg in args {
                        validate_supported_ops(arg)?;
                    }
                }
            } else {
                for val in map.values() {
                    validate_supported_ops(val)?;
                }
            }
        }
        Value::Array(arr) => {
            for item in arr {
                validate_supported_ops(item)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn collect_properties(v: &Value, out: &mut BTreeSet<String>) {
    match v {
        Value::Object(map) => {
            if let Some(p) = map.get("property").and_then(Value::as_str) {
                out.insert(p.to_string());
            } else {
                for val in map.values() {
                    collect_properties(val, out);
                }
            }
        }
        Value::Array(arr) => {
            for item in arr {
                collect_properties(item, out);
            }
        }
        _ => {}
    }
}

/// Parse an OGC/STAC `datetime=` parameter (instant or `start/end` interval with `..` open bounds)
/// into inclusive UTC nanosecond bounds `(Option<start_ns>, Option<end_ns>)`.
pub fn parse_datetime_param(dt: &str) -> Result<(Option<i128>, Option<i128>), CatalogError> {
    let range = DatetimeRange::parse(dt)?;
    Ok(range.as_tuple())
}

#[inline]
pub fn datetime_interval_intersects(
    query: (Option<i128>, Option<i128>),
    range: (i128, i128),
) -> bool {
    DatetimeRange {
        start_ns: query.0,
        end_ns: query.1,
    }
    .intersects(range)
}

#[inline]
pub fn datetime_contains_instant(query: (Option<i128>, Option<i128>), ns: i128) -> bool {
    DatetimeRange {
        start_ns: query.0,
        end_ns: query.1,
    }
    .contains_instant(ns)
}

#[derive(Debug, Clone)]
enum Literal {
    Null,
    Bool(bool),
    Int(i128),
    Float(f64),
    Str(String),
    TimestampNs(i128),
    Interval(Option<i128>, Option<i128>),
}

fn parse_literal(v: &Value) -> Option<Literal> {
    match v {
        Value::Null => Some(Literal::Null),
        Value::Bool(b) => Some(Literal::Bool(*b)),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Some(Literal::Int(i128::from(i)))
            } else if let Some(u) = n.as_u64() {
                Some(Literal::Int(i128::from(u)))
            } else {
                n.as_f64().filter(|x| x.is_finite()).map(Literal::Float)
            }
        }
        Value::String(s) => Some(Literal::Str(s.clone())),
        Value::Object(map) => {
            if let Some(ts) = map.get("timestamp").and_then(Value::as_str) {
                let (ns, _) = parse_rfc3339_to_utc_ns(ts)?;
                return Some(Literal::TimestampNs(ns));
            }
            if let Some(d) = map.get("date").and_then(Value::as_str) {
                let (ns, _) = parse_rfc3339_to_utc_ns(d)?;
                return Some(Literal::TimestampNs(ns));
            }
            if let Some(ends) = map.get("interval").and_then(Value::as_array)
                && ends.len() == 2
            {
                let parse_side = |item: &Value, is_upper: bool| -> Option<Option<i128>> {
                    match item {
                        Value::String(s) if s == ".." => Some(None),
                        Value::String(s) => {
                            let (ns, date_only) = parse_rfc3339_to_utc_ns(s)?;
                            Some(Some(if is_upper && date_only {
                                ns + NS_PER_DAY - 1
                            } else {
                                ns
                            }))
                        }
                        Value::Object(m) => {
                            let raw = m
                                .get("timestamp")
                                .or_else(|| m.get("date"))
                                .and_then(Value::as_str)?;
                            let (ns, date_only) = parse_rfc3339_to_utc_ns(raw)?;
                            Some(Some(if is_upper && date_only {
                                ns + NS_PER_DAY - 1
                            } else {
                                ns
                            }))
                        }
                        _ => None,
                    }
                };
                return Some(Literal::Interval(
                    parse_side(&ends[0], false)?,
                    parse_side(&ends[1], true)?,
                ));
            }
            None
        }
        _ => None,
    }
}

fn literal_to_ts_interval(lit: &Literal) -> Option<(Option<i128>, Option<i128>)> {
    match lit {
        Literal::TimestampNs(ns) => Some((Some(*ns), Some(*ns))),
        Literal::Interval(a, b) => Some((*a, *b)),
        Literal::Str(s) => {
            let (ns, date_only) = parse_rfc3339_to_utc_ns(s)?;
            Some((
                Some(ns),
                Some(if date_only { ns + NS_PER_DAY - 1 } else { ns }),
            ))
        }
        _ => None,
    }
}

fn summary_all_null(s: &ColumnStatSummary) -> bool {
    matches!((s.null_count, s.num_rows), (Some(nc), Some(nr)) if nr > 0 && nc >= nr)
}

fn summary_no_nulls(s: &ColumnStatSummary) -> bool {
    matches!(s.null_count, Some(0))
}

fn eval_cql2_node<F>(node: &Value, eval_leaf: &F) -> TriBool
where
    F: Fn(&str, &[Value]) -> TriBool,
{
    if let Some(b) = node.as_bool() {
        return if b { TriBool::True } else { TriBool::False };
    }
    let Some(obj) = node.as_object() else {
        return TriBool::Unknown;
    };
    let Some(op) = obj.get("op").and_then(Value::as_str) else {
        return TriBool::Unknown;
    };
    let Some(args) = obj.get("args").and_then(Value::as_array) else {
        return TriBool::Unknown;
    };

    match op {
        "and" => {
            let mut acc = TriBool::True;
            for a in args {
                acc = acc.and(eval_cql2_node(a, eval_leaf));
                if acc == TriBool::False {
                    return TriBool::False;
                }
            }
            acc
        }
        "or" => {
            let mut acc = TriBool::False;
            for a in args {
                acc = acc.or(eval_cql2_node(a, eval_leaf));
                if acc == TriBool::True {
                    return TriBool::True;
                }
            }
            acc
        }
        "not" if args.len() == 1 => eval_cql2_node(&args[0], eval_leaf).negate(),
        _ => eval_leaf(op, args),
    }
}

fn eval_node_bounds<F>(node: &Value, lookup: &F) -> TriBool
where
    F: Fn(&str) -> Option<ColumnStatSummary>,
{
    eval_cql2_node(node, &|op, args| match op {
        "isNull" if args.len() == 1 => {
            let Some(prop) = args[0].get("property").and_then(Value::as_str) else {
                return TriBool::Unknown;
            };
            let Some(st) = lookup(prop) else {
                return TriBool::Unknown;
            };
            if summary_all_null(&st) {
                TriBool::True
            } else if summary_no_nulls(&st) {
                TriBool::False
            } else {
                TriBool::Unknown
            }
        }
        "=" | "<>" | "<" | "<=" | ">" | ">=" if args.len() == 2 => {
            eval_cmp_bounds(op, &args[0], &args[1], lookup)
        }
        "between" if args.len() == 3 => {
            let Some(prop) = args[0].get("property").and_then(Value::as_str) else {
                return TriBool::Unknown;
            };
            let (Some(lo), Some(hi)) = (parse_literal(&args[1]), parse_literal(&args[2])) else {
                return TriBool::Unknown;
            };
            let c1 = eval_cmp_prop_lit(">=", prop, &lo, lookup);
            let c2 = eval_cmp_prop_lit("<=", prop, &hi, lookup);
            c1.and(c2)
        }
        "in" if args.len() == 2 => {
            let Some(prop) = args[0].get("property").and_then(Value::as_str) else {
                return TriBool::Unknown;
            };
            let Some(items) = args[1].as_array() else {
                return TriBool::Unknown;
            };
            let mut acc = TriBool::False;
            for item in items {
                let Some(lit) = parse_literal(item) else {
                    return TriBool::Unknown;
                };
                acc = acc.or(eval_cmp_prop_lit("=", prop, &lit, lookup));
                if acc == TriBool::True {
                    return TriBool::True;
                }
            }
            acc
        }
        "t_after" | "t_before" | "t_during" | "t_intersects" | "t_equals" | "t_contains"
        | "t_disjoint" if args.len() == 2 => eval_temporal_bounds(op, &args[0], &args[1], lookup),
        _ => TriBool::Unknown,
    })
}

fn flip_cmp_op(op: &str) -> &'static str {
    match op {
        "<" => ">",
        "<=" => ">=",
        ">" => "<",
        ">=" => "<=",
        "=" => "=",
        "<>" => "<>",
        _ => "=",
    }
}

fn eval_cmp_bounds<F>(op: &str, left: &Value, right: &Value, lookup: &F) -> TriBool
where
    F: Fn(&str) -> Option<ColumnStatSummary>,
{
    if let (Some(prop), Some(lit)) = (
        left.get("property").and_then(Value::as_str),
        parse_literal(right),
    ) {
        return eval_cmp_prop_lit(op, prop, &lit, lookup);
    }
    if let (Some(lit), Some(prop)) = (
        parse_literal(left),
        right.get("property").and_then(Value::as_str),
    ) {
        return eval_cmp_prop_lit(flip_cmp_op(op), prop, &lit, lookup);
    }
    TriBool::Unknown
}

fn eval_cmp_prop_lit<F>(op: &str, prop: &str, lit: &Literal, lookup: &F) -> TriBool
where
    F: Fn(&str) -> Option<ColumnStatSummary>,
{
    let Some(st) = lookup(prop) else {
        return TriBool::Unknown;
    };
    if summary_all_null(&st) {
        return TriBool::False;
    }
    let no_nulls = summary_no_nulls(&st);
    let Some(bound) = st.bound else {
        return TriBool::Unknown;
    };
    match (bound, lit) {
        (PropertyBound::Float(bmin, bmax), Literal::Float(c)) => {
            interval_cmp_f64(op, bmin, bmax, *c, no_nulls)
        }
        (PropertyBound::Float(bmin, bmax), Literal::Int(c)) => {
            let (Some(min_vs_c), Some(max_vs_c)) =
                (cmp_f64_i128(bmin, *c), cmp_f64_i128(bmax, *c))
            else {
                return TriBool::Unknown;
            };
            interval_cmp_asym(op, min_vs_c, max_vs_c, bmin == bmax, no_nulls)
        }
        (PropertyBound::Int(bmin, bmax), Literal::Int(c)) => {
            interval_cmp_ord(op, i128::from(bmin), i128::from(bmax), *c, no_nulls)
        }
        (PropertyBound::Int(bmin, bmax), Literal::Float(c)) => {
            let (Some(min_vs_c), Some(max_vs_c)) =
                (cmp_i128_f64(i128::from(bmin), *c), cmp_i128_f64(i128::from(bmax), *c))
            else {
                return TriBool::Unknown;
            };
            interval_cmp_asym(op, min_vs_c, max_vs_c, bmin == bmax, no_nulls)
        }
        (PropertyBound::Bool(bmin, bmax), Literal::Bool(c)) => {
            interval_cmp_ord(op, bmin, bmax, *c, no_nulls)
        }
        (PropertyBound::StrRange(bmin, bmax), Literal::Str(c)) => {
            interval_cmp_ord(op, bmin.as_str(), bmax.as_str(), c.as_str(), no_nulls)
        }
        (PropertyBound::StrValues(vals), Literal::Str(c)) => {
            eval_str_values_cmp(op, &vals, c, no_nulls)
        }
        (PropertyBound::TimestampNs(bmin, bmax), Literal::TimestampNs(c)) => {
            interval_cmp_ord(op, bmin, bmax, *c, no_nulls)
        }
        (PropertyBound::TimestampNs(bmin, bmax), Literal::Str(s)) => {
            let Some((c, _)) = parse_rfc3339_to_utc_ns(s) else {
                return TriBool::Unknown;
            };
            interval_cmp_ord(op, bmin, bmax, c, no_nulls)
        }
        (PropertyBound::StrRange(bmin, bmax), Literal::TimestampNs(c)) => {
            // Only compare string datetime ranges against timestamp bounds when both ends are
            // canonical UTC 'Z' / date-only RFC3339 strings so lexicographic order matches UTC.
            if !is_canonical_utc_str(&bmin) || !is_canonical_utc_str(&bmax) {
                return TriBool::Unknown;
            }
            let (Some((tmin, _)), Some((tmax, dmax))) = (
                parse_rfc3339_to_utc_ns(&bmin),
                parse_rfc3339_to_utc_ns(&bmax),
            ) else {
                return TriBool::Unknown;
            };
            let hi = if dmax { tmax + NS_PER_DAY - 1 } else { tmax };
            interval_cmp_ord(op, tmin, hi, *c, no_nulls)
        }
        _ => TriBool::Unknown,
    }
}

fn is_canonical_utc_str(s: &str) -> bool {
    let t = s.trim();
    t.ends_with('Z') || (t.len() == 10 && parse_rfc3339_to_utc_ns(t).is_some())
}

fn eval_str_values_cmp(op: &str, vals: &[String], c: &str, no_nulls: bool) -> TriBool {
    if vals.is_empty() {
        return TriBool::Unknown;
    }
    let mut any_true = false;
    let mut all_true = true;
    for v in vals {
        let hit = match op {
            "=" => v == c,
            "<>" => v != c,
            "<" => v.as_str() < c,
            "<=" => v.as_str() <= c,
            ">" => v.as_str() > c,
            ">=" => v.as_str() >= c,
            _ => return TriBool::Unknown,
        };
        any_true |= hit;
        all_true &= hit;
    }
    if !any_true {
        TriBool::False
    } else if all_true && no_nulls {
        TriBool::True
    } else {
        TriBool::Unknown
    }
}

/// Exact mathematical comparison of an `i128` against a finite `f64` without rounding `i` to `f64`.
fn cmp_i128_f64(i: i128, f: f64) -> Option<std::cmp::Ordering> {
    use std::cmp::Ordering;
    if !f.is_finite() {
        return None;
    }
    // 2^127 and -2^127 are exact in IEEE 754 f64.
    const TWO_POW_127: f64 = 170_141_183_460_469_231_731_687_303_715_884_105_728.0;
    if f >= TWO_POW_127 {
        return Some(Ordering::Less);
    }
    if f < -TWO_POW_127 {
        return Some(Ordering::Greater);
    }
    let trunc = f.trunc();
    let t = trunc as i128;
    let frac = f - trunc;
    Some(match i.cmp(&t) {
        Ordering::Less => Ordering::Less,
        Ordering::Greater => Ordering::Greater,
        Ordering::Equal => {
            if frac > 0.0 {
                Ordering::Less
            } else if frac < 0.0 {
                Ordering::Greater
            } else {
                Ordering::Equal
            }
        }
    })
}

fn cmp_f64_i128(f: f64, i: i128) -> Option<std::cmp::Ordering> {
    cmp_i128_f64(i, f).map(std::cmp::Ordering::reverse)
}

fn cmp_finite_f64(a: f64, b: f64) -> Option<std::cmp::Ordering> {
    if !a.is_finite() || !b.is_finite() {
        return None;
    }
    a.partial_cmp(&b)
}

fn interval_cmp_f64(op: &str, bmin: f64, bmax: f64, c: f64, no_nulls: bool) -> TriBool {
    let (Some(min_vs_c), Some(max_vs_c)) = (cmp_finite_f64(bmin, c), cmp_finite_f64(bmax, c)) else {
        return TriBool::Unknown;
    };
    interval_cmp_asym(op, min_vs_c, max_vs_c, bmin == bmax, no_nulls)
}

fn interval_cmp_ord<T: Ord + Copy>(op: &str, bmin: T, bmax: T, c: T, no_nulls: bool) -> TriBool {
    interval_cmp_asym(op, bmin.cmp(&c), bmax.cmp(&c), bmin == bmax, no_nulls)
}

fn interval_cmp_asym(
    op: &str,
    min_vs_c: std::cmp::Ordering,
    max_vs_c: std::cmp::Ordering,
    single_point: bool,
    no_nulls: bool,
) -> TriBool {
    use std::cmp::Ordering::{Equal, Greater, Less};
    match op {
        "=" => {
            if min_vs_c == Greater || max_vs_c == Less {
                TriBool::False
            } else if no_nulls && single_point && min_vs_c == Equal {
                TriBool::True
            } else {
                TriBool::Unknown
            }
        }
        "<>" => {
            if single_point && min_vs_c == Equal {
                if no_nulls {
                    TriBool::False
                } else {
                    TriBool::Unknown
                }
            } else if no_nulls && (min_vs_c == Greater || max_vs_c == Less) {
                TriBool::True
            } else {
                TriBool::Unknown
            }
        }
        "<" => {
            if min_vs_c != Less {
                TriBool::False
            } else if no_nulls && max_vs_c == Less {
                TriBool::True
            } else {
                TriBool::Unknown
            }
        }
        "<=" => {
            if min_vs_c == Greater {
                TriBool::False
            } else if no_nulls && max_vs_c != Greater {
                TriBool::True
            } else {
                TriBool::Unknown
            }
        }
        ">" => {
            if max_vs_c != Greater {
                TriBool::False
            } else if no_nulls && min_vs_c == Greater {
                TriBool::True
            } else {
                TriBool::Unknown
            }
        }
        ">=" => {
            if max_vs_c == Less {
                TriBool::False
            } else if no_nulls && min_vs_c != Less {
                TriBool::True
            } else {
                TriBool::Unknown
            }
        }
        _ => TriBool::Unknown,
    }
}

fn eval_temporal_bounds<F>(op: &str, left: &Value, right: &Value, lookup: &F) -> TriBool
where
    F: Fn(&str) -> Option<ColumnStatSummary>,
{
    let Some(prop) = left.get("property").and_then(Value::as_str) else {
        return TriBool::Unknown;
    };
    let Some(lit) = parse_literal(right) else {
        return TriBool::Unknown;
    };
    let Some((t0, t1)) = literal_to_ts_interval(&lit) else {
        return TriBool::Unknown;
    };
    let Some(st) = lookup(prop) else {
        return TriBool::Unknown;
    };
    if summary_all_null(&st) {
        return TriBool::False;
    }
    let no_nulls = summary_no_nulls(&st);
    let Some(bound) = st.bound else {
        return TriBool::Unknown;
    };
    let (bmin, bmax) = match bound {
        PropertyBound::TimestampNs(lo, hi) => (lo, hi),
        PropertyBound::StrRange(lo, hi) if is_canonical_utc_str(&lo) && is_canonical_utc_str(&hi) => {
            let (Some((a, _)), Some((b, db))) =
                (parse_rfc3339_to_utc_ns(&lo), parse_rfc3339_to_utc_ns(&hi))
            else {
                return TriBool::Unknown;
            };
            (a, if db { b + NS_PER_DAY - 1 } else { b })
        }
        _ => return TriBool::Unknown,
    };

    match op {
        "t_after" => {
            let Some(hi) = t1 else {
                return TriBool::False;
            };
            if bmax <= hi {
                TriBool::False
            } else if no_nulls && bmin > hi {
                TriBool::True
            } else {
                TriBool::Unknown
            }
        }
        "t_before" => {
            let Some(lo) = t0 else {
                return TriBool::False;
            };
            if bmin >= lo {
                TriBool::False
            } else if no_nulls && bmax < lo {
                TriBool::True
            } else {
                TriBool::Unknown
            }
        }
        "t_during" | "t_intersects" => {
            if let Some(lo) = t0
                && bmax < lo
            {
                return TriBool::False;
            }
            if let Some(hi) = t1
                && bmin > hi
            {
                return TriBool::False;
            }
            if no_nulls && t0.is_none_or(|lo| bmin >= lo) && t1.is_none_or(|hi| bmax <= hi) {
                TriBool::True
            } else {
                TriBool::Unknown
            }
        }
        "t_disjoint" => {
            if no_nulls && (t0.is_some_and(|lo| bmax < lo) || t1.is_some_and(|hi| bmin > hi)) {
                TriBool::True
            } else if t0.is_none_or(|lo| bmin >= lo) && t1.is_none_or(|hi| bmax <= hi) {
                TriBool::False
            } else {
                TriBool::Unknown
            }
        }
        "t_equals" => match (t0, t1) {
            (Some(lo), Some(hi)) if lo == hi => interval_cmp_ord("=", bmin, bmax, lo, no_nulls),
            _ => TriBool::Unknown,
        },
        _ => TriBool::Unknown,
    }
}

#[derive(Debug, Clone, PartialEq)]
enum EvalValue {
    Null,
    Bool(bool),
    Int(i128),
    Float(f64),
    Str(String),
    TimestampNs(i128),
    Bbox([f64; 4]),
}

impl From<RowValue> for EvalValue {
    fn from(v: RowValue) -> Self {
        match v {
            RowValue::Null => Self::Null,
            RowValue::Bool(b) => Self::Bool(b),
            RowValue::Int(i) => Self::Int(i128::from(i)),
            RowValue::Float(f) => Self::Float(f),
            RowValue::Str(s) => Self::Str(s),
            RowValue::TimestampNs(ns) => Self::TimestampNs(ns),
            RowValue::Bbox(bb) => Self::Bbox(bb),
        }
    }
}

fn eval_node_row<F>(node: &Value, lookup: &F) -> TriBool
where
    F: Fn(&str) -> Option<RowValue>,
{
    eval_cql2_node(node, &|op, args| match op {
        "isNull" if args.len() == 1 => match eval_expr_row(&args[0], lookup) {
            Some(EvalValue::Null) | None => TriBool::True,
            Some(_) => TriBool::False,
        },
        "=" | "<>" | "<" | "<=" | ">" | ">=" if args.len() == 2 => {
            let Some(lv) = eval_expr_row(&args[0], lookup) else {
                return TriBool::Unknown;
            };
            let Some(rv) = eval_expr_row(&args[1], lookup) else {
                return TriBool::Unknown;
            };
            if matches!(lv, EvalValue::Null) || matches!(rv, EvalValue::Null) {
                return TriBool::Unknown;
            }
            compare_eval_values(op, &lv, &rv)
        }
        "between" if args.len() == 3 => {
            let Some(xv) = eval_expr_row(&args[0], lookup) else {
                return TriBool::Unknown;
            };
            let Some(lo) = eval_expr_row(&args[1], lookup) else {
                return TriBool::Unknown;
            };
            let Some(hi) = eval_expr_row(&args[2], lookup) else {
                return TriBool::Unknown;
            };
            if matches!(xv, EvalValue::Null)
                || matches!(lo, EvalValue::Null)
                || matches!(hi, EvalValue::Null)
            {
                return TriBool::Unknown;
            }
            compare_eval_values(">=", &xv, &lo).and(compare_eval_values("<=", &xv, &hi))
        }
        "in" if args.len() == 2 => {
            let Some(xv) = eval_expr_row(&args[0], lookup) else {
                return TriBool::Unknown;
            };
            if matches!(xv, EvalValue::Null) {
                return TriBool::Unknown;
            }
            let Some(items) = args[1].as_array() else {
                return TriBool::Unknown;
            };
            let mut acc = TriBool::False;
            for item in items {
                let Some(iv) = eval_expr_row(item, lookup) else {
                    acc = acc.or(TriBool::Unknown);
                    continue;
                };
                if matches!(iv, EvalValue::Null) {
                    acc = acc.or(TriBool::Unknown);
                    continue;
                }
                acc = acc.or(compare_eval_values("=", &xv, &iv));
                if acc == TriBool::True {
                    return TriBool::True;
                }
            }
            acc
        }
        "like" if args.len() == 2 => {
            let (Some((mut ls, l_ci, l_ai)), Some((mut ps, p_ci, p_ai))) = (
                eval_char_row(&args[0], lookup),
                eval_char_row(&args[1], lookup),
            ) else {
                return TriBool::Unknown;
            };
            if l_ai || p_ai {
                ls = fold_accents(&ls);
                ps = fold_accents(&ps);
            }
            if l_ci || p_ci {
                ls = ls.to_lowercase();
                ps = ps.to_lowercase();
            }
            let matched = like_match(&ls, &ps);
            if matched { TriBool::True } else { TriBool::False }
        }
        "t_after" | "t_before" | "t_during" | "t_intersects" | "t_equals" | "t_contains"
        | "t_disjoint" | "t_overlaps" | "t_meets" | "t_metBy" | "t_starts" | "t_startedBy"
        | "t_finishes" | "t_finishedBy" | "t_overlappedBy"
            if args.len() == 2 =>
        {
            eval_temporal_row(op, &args[0], &args[1], lookup)
        }
        _ => TriBool::Unknown,
    })
}

fn eval_char_row<F>(node: &Value, lookup: &F) -> Option<(String, bool, bool)>
where
    F: Fn(&str) -> Option<RowValue>,
{
    if let Some(obj) = node.as_object()
        && let Some(op) = obj.get("op").and_then(Value::as_str)
        && let Some(args) = obj.get("args").and_then(Value::as_array)
        && args.len() == 1
    {
        if op == "casei" {
            let (s, _, ai) = eval_char_row(&args[0], lookup)?;
            return Some((s, true, ai));
        }
        if op == "accenti" {
            let (s, ci, _) = eval_char_row(&args[0], lookup)?;
            return Some((s, ci, true));
        }
    }
    match eval_expr_row(node, lookup)? {
        EvalValue::Str(s) => Some((s, false, false)),
        _ => None,
    }
}

fn eval_expr_row<F>(node: &Value, lookup: &F) -> Option<EvalValue>
where
    F: Fn(&str) -> Option<RowValue>,
{
    match node {
        Value::Null => Some(EvalValue::Null),
        Value::Bool(b) => Some(EvalValue::Bool(*b)),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Some(EvalValue::Int(i128::from(i)))
            } else if let Some(u) = n.as_u64() {
                Some(EvalValue::Int(i128::from(u)))
            } else {
                n.as_f64().filter(|f| f.is_finite()).map(EvalValue::Float)
            }
        }
        Value::String(s) => Some(EvalValue::Str(s.clone())),
        Value::Object(obj) => {
            if let Some(prop) = obj.get("property").and_then(Value::as_str) {
                return Some(lookup(prop).map_or(EvalValue::Null, EvalValue::from));
            }
            if let Some(ts) = obj.get("timestamp").and_then(Value::as_str) {
                let (ns, _) = parse_rfc3339_to_utc_ns(ts)?;
                return Some(EvalValue::TimestampNs(ns));
            }
            if let Some(d) = obj.get("date").and_then(Value::as_str) {
                let (ns, _) = parse_rfc3339_to_utc_ns(d)?;
                return Some(EvalValue::TimestampNs(ns));
            }
            if let Some(op) = obj.get("op").and_then(Value::as_str)
                && let Some(args) = obj.get("args").and_then(Value::as_array)
            {
                if matches!(op, "+" | "-" | "*" | "/" | "%" | "^" | "div") && args.len() == 2 {
                    let lv = eval_expr_row(&args[0], lookup)?;
                    let rv = eval_expr_row(&args[1], lookup)?;
                    if let (EvalValue::Int(a), EvalValue::Int(b)) = (&lv, &rv) {
                        match op {
                            "+" => {
                                if let Some(v) = a.checked_add(*b) {
                                    return Some(EvalValue::Int(v));
                                }
                            }
                            "-" => {
                                if let Some(v) = a.checked_sub(*b) {
                                    return Some(EvalValue::Int(v));
                                }
                            }
                            "*" => {
                                if let Some(v) = a.checked_mul(*b) {
                                    return Some(EvalValue::Int(v));
                                }
                            }
                            "%" => {
                                if *b == 0 {
                                    return None;
                                }
                                if let Some(v) = a.checked_rem(*b) {
                                    return Some(EvalValue::Int(v));
                                }
                            }
                            "div" => {
                                if *b == 0 {
                                    return None;
                                }
                                if let Some(v) = a.checked_div(*b) {
                                    return Some(EvalValue::Int(v));
                                }
                            }
                            _ => {}
                        }
                    }
                    let a = eval_as_f64(&lv)?;
                    let b = eval_as_f64(&rv)?;
                    let out = match op {
                        "+" => a + b,
                        "-" => a - b,
                        "*" => a * b,
                        "/" => {
                            if b == 0.0 {
                                return None;
                            }
                            a / b
                        }
                        "%" => {
                            if b == 0.0 {
                                return None;
                            }
                            a % b
                        }
                        "div" => {
                            if b == 0.0 {
                                return None;
                            }
                            (a / b).trunc()
                        }
                        "^" => a.powf(b),
                        _ => return None,
                    };
                    return out.is_finite().then_some(EvalValue::Float(out));
                }
                if op == "casei" && args.len() == 1 {
                    let s = match eval_expr_row(&args[0], lookup)? {
                        EvalValue::Str(s) => s,
                        EvalValue::Null => return Some(EvalValue::Null),
                        _ => return None,
                    };
                    return Some(EvalValue::Str(s.to_lowercase()));
                }
                if op == "accenti" && args.len() == 1 {
                    let s = match eval_expr_row(&args[0], lookup)? {
                        EvalValue::Str(s) => s,
                        EvalValue::Null => return Some(EvalValue::Null),
                        _ => return None,
                    };
                    return Some(EvalValue::Str(fold_accents(&s)));
                }
            }
            None
        }
        _ => None,
    }
}

fn eval_as_f64(v: &EvalValue) -> Option<f64> {
    match v {
        EvalValue::Int(i) => Some(*i as f64),
        EvalValue::Float(f) if f.is_finite() => Some(*f),
        _ => None,
    }
}

fn compare_eval_values(op: &str, a: &EvalValue, b: &EvalValue) -> TriBool {
    use std::cmp::Ordering;
    let ord: Option<Ordering> = match (a, b) {
        (EvalValue::Int(x), EvalValue::Int(y)) => Some(x.cmp(y)),
        (EvalValue::Int(x), EvalValue::Float(y)) => cmp_i128_f64(*x, *y),
        (EvalValue::Float(x), EvalValue::Int(y)) => cmp_f64_i128(*x, *y),
        (EvalValue::Float(x), EvalValue::Float(y)) => cmp_finite_f64(*x, *y),
        (EvalValue::Str(x), EvalValue::Str(y)) => Some(x.cmp(y)),
        (EvalValue::Bool(x), EvalValue::Bool(y)) => Some(x.cmp(y)),
        (EvalValue::TimestampNs(x), EvalValue::TimestampNs(y)) => Some(x.cmp(y)),
        (EvalValue::TimestampNs(x), EvalValue::Str(y)) => {
            parse_rfc3339_to_utc_ns(y).map(|(yn, _)| x.cmp(&yn))
        }
        (EvalValue::Str(x), EvalValue::TimestampNs(y)) => {
            parse_rfc3339_to_utc_ns(x).map(|(xn, _)| xn.cmp(y))
        }
        _ => None,
    };
    let Some(ord) = ord else {
        return TriBool::Unknown;
    };
    let hit = match op {
        "=" => ord == Ordering::Equal,
        "<>" => ord != Ordering::Equal,
        "<" => ord == Ordering::Less,
        "<=" => ord != Ordering::Greater,
        ">" => ord == Ordering::Greater,
        ">=" => ord != Ordering::Less,
        _ => return TriBool::Unknown,
    };
    if hit { TriBool::True } else { TriBool::False }
}

/// Evaluate a CQL2 temporal predicate (`t_*`) against a single row.
///
/// ## Boundary semantics
/// - `t_during(a, b)` and its exact dual `t_contains(a, b)` intentionally use **closed-interval
///   (inclusive)** boundary semantics (`a.start >= b.start && a.end <= b.end`, with open-ended
///   `..` bounds on the enclosing interval always satisfied). This matches STAC `[start, end]`
///   datetime interval queries and stays consistent with [`eval_temporal_bounds`] row-group
///   pruning (where `bmin >= lo && bmax <= hi` yields `TriBool::True`). Note that unlike strict
///   Allen's interval algebra / OGC CQL2 Table 15 (`a.start > b.start && a.end < b.end`), a
///   sub-interval sharing a start (`t_starts`), end (`t_finishes`), or both endpoints
///   (`t_equals`) with the enclosing interval is also considered `t_during` / `t_contains`.
/// - The remaining Allen relations follow strict inequality semantics on non-shared endpoints:
///   `t_before` / `t_after` (`a.end < b.start` / `a.start > b.end`),
///   `t_meets` / `t_metBy` (`a.end == b.start` / `a.start == b.end`),
///   `t_starts` / `t_startedBy` (`a.start == b.start && a.end < b.end` / `a.end > b.end`),
///   `t_finishes` / `t_finishedBy` (`a.end == b.end && a.start > b.start` / `a.start < b.start`),
///   `t_overlaps` / `t_overlappedBy` (`a.start < b.start < a.end < b.end` / dual),
///   `t_equals` (`a.start == b.start && a.end == b.end`), and
///   `t_intersects` / `t_disjoint` (exact logical complements).
fn eval_temporal_row<F>(op: &str, left: &Value, right: &Value, lookup: &F) -> TriBool
where
    F: Fn(&str) -> Option<RowValue>,
{
    let parse_arg = |v: &Value| -> Option<(Option<i128>, Option<i128>)> {
        if let Some(lit) = parse_literal(v) {
            return literal_to_ts_interval(&lit);
        }
        match eval_expr_row(v, lookup)? {
            EvalValue::TimestampNs(ns) => Some((Some(ns), Some(ns))),
            EvalValue::Str(s) => {
                let (ns, date_only) = parse_rfc3339_to_utc_ns(&s)?;
                Some((
                    Some(ns),
                    Some(if date_only { ns + NS_PER_DAY - 1 } else { ns }),
                ))
            }
            EvalValue::Null => None,
            _ => None,
        }
    };
    let (Some((a0, a1)), Some((b0, b1))) = (parse_arg(left), parse_arg(right)) else {
        return TriBool::Unknown;
    };
    let matched = match op {
        "t_after" => matches!((a0, b1), (Some(s), Some(e)) if s > e),
        "t_before" => matches!((a1, b0), (Some(e), Some(s)) if e < s),
        "t_during" => {
            let lo_ok = b0.is_none_or(|bs| a0.is_some_and(|as_| as_ >= bs));
            let hi_ok = b1.is_none_or(|be| a1.is_some_and(|ae| ae <= be));
            lo_ok && hi_ok
        }
        "t_contains" => {
            let lo_ok = a0.is_none_or(|as_| b0.is_some_and(|bs| bs >= as_));
            let hi_ok = a1.is_none_or(|ae| b1.is_some_and(|be| be <= ae));
            lo_ok && hi_ok
        }
        "t_intersects" => {
            let not_before = match (a1, b0) {
                (Some(ae), Some(bs)) => ae >= bs,
                _ => true,
            };
            let not_after = match (a0, b1) {
                (Some(as_), Some(be)) => as_ <= be,
                _ => true,
            };
            not_before && not_after
        }
        "t_disjoint" => {
            matches!((a1, b0), (Some(ae), Some(bs)) if ae < bs)
                || matches!((a0, b1), (Some(as_), Some(be)) if as_ > be)
        }
        "t_equals" => a0 == b0 && a1 == b1,
        "t_meets" => matches!((a1, b0), (Some(ae), Some(bs)) if ae == bs),
        "t_metBy" => matches!((a0, b1), (Some(as_), Some(be)) if as_ == be),
        "t_starts" => a0 == b0 && matches!((a1, b1), (Some(ae), Some(be)) if ae < be),
        "t_startedBy" => a0 == b0 && matches!((a1, b1), (Some(ae), Some(be)) if ae > be),
        "t_finishes" => a1 == b1 && matches!((a0, b0), (Some(as_), Some(bs)) if as_ > bs),
        "t_finishedBy" => a1 == b1 && matches!((a0, b0), (Some(as_), Some(bs)) if as_ < bs),
        "t_overlaps" => matches!(
            (a0, a1, b0, b1),
            (Some(as_), Some(ae), Some(bs), Some(be)) if as_ < bs && bs < ae && ae < be
        ),
        "t_overlappedBy" => matches!(
            (a0, a1, b0, b1),
            (Some(as_), Some(ae), Some(bs), Some(be)) if bs < as_ && as_ < be && be < ae
        ),
        _ => return TriBool::Unknown,
    };
    if matched { TriBool::True } else { TriBool::False }
}

/// Strip diacritical marks while preserving letter case (for OGC CQL2 `ACCENTI`).
///
/// Handles both precomposed Latin characters (Latin-1 Supplement, Latin Extended-A,
/// common Latin Extended-B, and Latin Extended Additional) and decomposed Unicode
/// combining diacritical marks (`Mn`), leaving ASCII and letter case untouched.
fn fold_accents(s: &str) -> String {
    if s.is_ascii() {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        if is_combining_diacritic(c) {
            continue;
        }
        out.push(strip_latin_diacritic(c));
    }
    out
}

#[inline]
fn is_combining_diacritic(c: char) -> bool {
    matches!(
        c,
        '\u{0300}'..='\u{036F}'
            | '\u{1AB0}'..='\u{1AFF}'
            | '\u{1DC0}'..='\u{1DFF}'
            | '\u{20D0}'..='\u{20FF}'
            | '\u{FE20}'..='\u{FE2F}'
    )
}

#[inline]
fn strip_latin_diacritic(c: char) -> char {
    match c {
        // Latin-1 Supplement (U+00C0..=U+00FF)
        'À' | 'Á' | 'Â' | 'Ã' | 'Ä' | 'Å' => 'A',
        'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' => 'a',
        'Ç' => 'C',
        'ç' => 'c',
        'È' | 'É' | 'Ê' | 'Ë' => 'E',
        'è' | 'é' | 'ê' | 'ë' => 'e',
        'Ì' | 'Í' | 'Î' | 'Ï' => 'I',
        'ì' | 'í' | 'î' | 'ï' => 'i',
        'Ñ' => 'N',
        'ñ' => 'n',
        'Ò' | 'Ó' | 'Ô' | 'Õ' | 'Ö' | 'Ø' => 'O',
        'ò' | 'ó' | 'ô' | 'õ' | 'ö' | 'ø' => 'o',
        'Ù' | 'Ú' | 'Û' | 'Ü' => 'U',
        'ù' | 'ú' | 'û' | 'ü' => 'u',
        'Ý' => 'Y',
        'ý' | 'ÿ' => 'y',
        // Latin Extended-A (U+0100..=U+017F)
        'Ā' | 'Ă' | 'Ą' => 'A',
        'ā' | 'ă' | 'ą' => 'a',
        'Ć' | 'Ĉ' | 'Ċ' | 'Č' => 'C',
        'ć' | 'ĉ' | 'ċ' | 'č' => 'c',
        'Ď' | 'Đ' => 'D',
        'ď' | 'đ' => 'd',
        'Ē' | 'Ĕ' | 'Ė' | 'Ę' | 'Ě' => 'E',
        'ē' | 'ĕ' | 'ė' | 'ę' | 'ě' => 'e',
        'Ĝ' | 'Ğ' | 'Ġ' | 'Ģ' => 'G',
        'ĝ' | 'ğ' | 'ġ' | 'ģ' => 'g',
        'Ĥ' | 'Ħ' => 'H',
        'ĥ' | 'ħ' => 'h',
        'Ĩ' | 'Ī' | 'Ĭ' | 'Į' | 'İ' => 'I',
        'ĩ' | 'ī' | 'ĭ' | 'į' | 'ı' => 'i',
        'Ĵ' => 'J',
        'ĵ' => 'j',
        'Ķ' => 'K',
        'ķ' => 'k',
        'Ĺ' | 'Ļ' | 'Ľ' | 'Ŀ' | 'Ł' => 'L',
        'ĺ' | 'ļ' | 'ľ' | 'ŀ' | 'ł' => 'l',
        'Ń' | 'Ņ' | 'Ň' => 'N',
        'ń' | 'ņ' | 'ň' => 'n',
        'Ō' | 'Ŏ' | 'Ő' => 'O',
        'ō' | 'ŏ' | 'ő' => 'o',
        'Ŕ' | 'Ŗ' | 'Ř' => 'R',
        'ŕ' | 'ŗ' | 'ř' => 'r',
        'Ś' | 'Ŝ' | 'Ş' | 'Š' => 'S',
        'ś' | 'ŝ' | 'ş' | 'š' => 's',
        'Ţ' | 'Ť' | 'Ŧ' => 'T',
        'ţ' | 'ť' | 'ŧ' => 't',
        'Ũ' | 'Ū' | 'Ŭ' | 'Ů' | 'Ű' | 'Ų' => 'U',
        'ũ' | 'ū' | 'ŭ' | 'ů' | 'ű' | 'ų' => 'u',
        'Ŵ' => 'W',
        'ŵ' => 'w',
        'Ŷ' | 'Ÿ' => 'Y',
        'ŷ' => 'y',
        'Ź' | 'Ż' | 'Ž' => 'Z',
        'ź' | 'ż' | 'ž' => 'z',
        // Common Latin Extended-B precomposed diacritics
        'Ǎ' | 'Ǟ' | 'Ǡ' | 'Ǻ' | 'Ȁ' | 'Ȃ' | 'Ȧ' => 'A',
        'ǎ' | 'ǟ' | 'ǡ' | 'ǻ' | 'ȁ' | 'ȃ' | 'ȧ' => 'a',
        'Ǧ' | 'Ǵ' => 'G',
        'ǧ' | 'ǵ' => 'g',
        'Ǐ' | 'Ȉ' | 'Ȋ' => 'I',
        'ǐ' | 'ȉ' | 'ȋ' => 'i',
        'ǰ' => 'j',
        'Ǩ' => 'K',
        'ǩ' => 'k',
        'Ǹ' => 'N',
        'ǹ' => 'n',
        'Ǒ' | 'Ǫ' | 'Ǭ' | 'Ǿ' | 'Ȍ' | 'Ȏ' | 'Ȫ' | 'Ȭ' | 'Ȯ' | 'Ȱ' => 'O',
        'ǒ' | 'ǫ' | 'ǭ' | 'ǿ' | 'ȍ' | 'ȏ' | 'ȫ' | 'ȭ' | 'ȯ' | 'ȱ' => 'o',
        'Ȑ' | 'Ȓ' => 'R',
        'ȑ' | 'ȓ' => 'r',
        'Ș' => 'S',
        'ș' => 's',
        'Ț' => 'T',
        'ț' => 't',
        'Ǔ' | 'Ǖ' | 'Ǘ' | 'Ǚ' | 'Ǜ' | 'Ȕ' | 'Ȗ' => 'U',
        'ǔ' | 'ǖ' | 'ǘ' | 'ǚ' | 'ǜ' | 'ȕ' | 'ȗ' => 'u',
        'Ȳ' => 'Y',
        'ȳ' => 'y',
        'Ȩ' | 'Ȅ' | 'Ȇ' => 'E',
        'ȩ' | 'ȅ' | 'ȇ' => 'e',
        'Ȟ' => 'H',
        'ȟ' => 'h',
        // Latin Extended Additional (Vietnamese & common European)
        'Ạ' | 'Ả' | 'Ấ' | 'Ầ' | 'Ẩ' | 'Ẫ' | 'Ậ' | 'Ắ' | 'Ằ' | 'Ẳ' | 'Ẵ' | 'Ặ' => 'A',
        'ạ' | 'ả' | 'ấ' | 'ầ' | 'ẩ' | 'ẫ' | 'ậ' | 'ắ' | 'ằ' | 'ẳ' | 'ẵ' | 'ặ' => 'a',
        'Ẹ' | 'Ẻ' | 'Ẽ' | 'Ế' | 'Ề' | 'Ể' | 'Ễ' | 'Ệ' => 'E',
        'ẹ' | 'ẻ' | 'ẽ' | 'ế' | 'ề' | 'ể' | 'ễ' | 'ệ' => 'e',
        'Ỉ' | 'Ị' => 'I',
        'ỉ' | 'ị' => 'i',
        'Ọ' | 'Ỏ' | 'Ố' | 'Ồ' | 'Ổ' | 'Ỗ' | 'Ộ' | 'Ớ' | 'Ờ' | 'Ở' | 'Ỡ' | 'Ợ' => 'O',
        'ọ' | 'ỏ' | 'ố' | 'ồ' | 'ổ' | 'ỗ' | 'ộ' | 'ớ' | 'ờ' | 'ở' | 'ỡ' | 'ợ' => 'o',
        'Ụ' | 'Ủ' | 'Ứ' | 'Ừ' | 'Ử' | 'Ữ' | 'Ự' => 'U',
        'ụ' | 'ủ' | 'ứ' | 'ừ' | 'ử' | 'ữ' | 'ự' => 'u',
        'Ỳ' | 'Ỵ' | 'Ỷ' | 'Ỹ' => 'Y',
        'ỳ' | 'ỵ' | 'ỷ' | 'ỹ' => 'y',
        _ => c,
    }
}

fn like_match(text: &str, pattern: &str) -> bool {
    let t: Vec<char> = text.chars().collect();
    let p: Vec<char> = pattern.chars().collect();
    let mut ti = 0usize;
    let mut pi = 0usize;
    let mut star_pi: Option<usize> = None;
    let mut star_ti = 0usize;

    while ti < t.len() {
        if pi < p.len() && p[pi] == '\\' && pi + 1 < p.len() {
            if t[ti] == p[pi + 1] {
                ti += 1;
                pi += 2;
                continue;
            }
        } else if pi < p.len() && p[pi] == '%' {
            star_pi = Some(pi);
            pi += 1;
            star_ti = ti;
            continue;
        } else if pi < p.len() && (p[pi] == '_' || p[pi] == t[ti]) {
            ti += 1;
            pi += 1;
            continue;
        }
        if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '%' {
        pi += 1;
    }
    pi == p.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cql2_text_and_json_prune_and_eval() {
        let f = Cql2Filter::parse(
            "eo:cloud_cover <= 15 AND platform = 'sentinel-2b'",
            Some("cql2-text"),
        )
        .unwrap();
        assert_eq!(
            f.referenced_properties(),
            &["eo:cloud_cover".to_string(), "platform".to_string()]
        );

        let keep_summary = |p: &str| match p {
            "eo:cloud_cover" => Some(ColumnStatSummary {
                bound: Some(PropertyBound::Float(5.0, 25.0)),
                null_count: Some(0),
                num_rows: Some(10),
            }),
            "platform" => Some(ColumnStatSummary {
                bound: Some(PropertyBound::StrRange(
                    "sentinel-2a".into(),
                    "sentinel-2c".into(),
                )),
                null_count: Some(0),
                num_rows: Some(10),
            }),
            _ => None,
        };
        assert_eq!(f.prune_with(&keep_summary), PruneDecision::MaybeMatch);

        let skip_cloud = |p: &str| match p {
            "eo:cloud_cover" => Some(ColumnStatSummary {
                bound: Some(PropertyBound::Float(20.0, 80.0)),
                null_count: Some(0),
                num_rows: Some(10),
            }),
            _ => keep_summary(p),
        };
        assert_eq!(f.prune_with(&skip_cloud), PruneDecision::DefiniteSkip);

        let skip_platform = |p: &str| match p {
            "platform" => Some(ColumnStatSummary {
                bound: Some(PropertyBound::StrRange(
                    "landsat-8".into(),
                    "landsat-9".into(),
                )),
                null_count: Some(0),
                num_rows: Some(10),
            }),
            _ => keep_summary(p),
        };
        assert_eq!(f.prune_with(&skip_platform), PruneDecision::DefiniteSkip);

        // Missing stats conservatively keeps RowGroup
        assert_eq!(f.prune_with(&|_| None), PruneDecision::MaybeMatch);

        // Row-level evaluation
        assert!(f.eval_row(&|p| match p {
            "eo:cloud_cover" => Some(RowValue::Float(10.0)),
            "platform" => Some(RowValue::Str("sentinel-2b".into())),
            _ => None,
        }));
        assert!(!f.eval_row(&|p| match p {
            "eo:cloud_cover" => Some(RowValue::Float(10.0)),
            "platform" => Some(RowValue::Str("sentinel-2a".into())),
            _ => None,
        }));
    }

    #[test]
    fn cql2_temporal_and_pre1970_timestamps_work() {
        let (pre_ns, _) = parse_rfc3339_to_utc_ns("1969-12-31T23:59:59Z").unwrap();
        assert_eq!(pre_ns, -1_000_000_000);
        let (post_ns, _) = parse_rfc3339_to_utc_ns("2024-06-15T12:00:00+02:00").unwrap();
        let (utc_ns, _) = parse_rfc3339_to_utc_ns("2024-06-15T10:00:00Z").unwrap();
        assert_eq!(post_ns, utc_ns);

        let f = Cql2Filter::parse(
            "T_DURING(datetime, INTERVAL('2024-06-01', '2024-08-31'))",
            None,
        )
        .unwrap();
        let (may_lo, _) = parse_rfc3339_to_utc_ns("2024-05-01T00:00:00Z").unwrap();
        let (may_hi, _) = parse_rfc3339_to_utc_ns("2024-05-31T23:59:59Z").unwrap();
        assert_eq!(
            f.prune_with(&|_| Some(ColumnStatSummary {
                bound: Some(PropertyBound::TimestampNs(may_lo, may_hi)),
                null_count: Some(0),
                num_rows: Some(5),
            })),
            PruneDecision::DefiniteSkip
        );
        let (jul_ns, _) = parse_rfc3339_to_utc_ns("2024-07-15T00:00:00Z").unwrap();
        assert!(f.eval_row(&|_| Some(RowValue::TimestampNs(jul_ns))));
        assert!(!f.eval_row(&|_| Some(RowValue::TimestampNs(pre_ns))));
    }

    #[test]
    fn cql2_null_not_in_between_like() {
        let f = Cql2Filter::parse(
            "eo:cloud_cover BETWEEN 5 AND 15 AND collection IN ('s2', 'l9') AND id LIKE 'S2B_%' AND extra IS NOT NULL",
            None,
        )
        .unwrap();
        assert!(f.eval_row(&|p| match p {
            "eo:cloud_cover" => Some(RowValue::Int(10)),
            "collection" => Some(RowValue::Str("s2".into())),
            "id" => Some(RowValue::Str("S2B_20240615".into())),
            "extra" => Some(RowValue::Str("ok".into())),
            _ => None,
        }));
        assert!(!f.eval_row(&|p| match p {
            "eo:cloud_cover" => Some(RowValue::Int(10)),
            "collection" => Some(RowValue::Str("s2".into())),
            "id" => Some(RowValue::Str("S2B_20240615".into())),
            _ => Some(RowValue::Null),
        }));
    }

    #[test]
    fn cql2_int64_precision_around_two_pow_53_text_json_and_pruning() {
        const A: i64 = 9_007_199_254_740_992; // 2^53
        const B: i64 = 9_007_199_254_740_993; // 2^53 + 1
        const C: i64 = 9_007_199_254_740_994; // 2^53 + 2
        let rows = [("A", A), ("B", B), ("C", C)];

        let cases: &[(&str, &str, &[&str])] = &[
            (
                "scene_no = 9007199254740993",
                r#"{"op":"=","args":[{"property":"scene_no"},9007199254740993]}"#,
                &["B"],
            ),
            (
                "scene_no > 9007199254740992",
                r#"{"op":">","args":[{"property":"scene_no"},9007199254740992]}"#,
                &["B", "C"],
            ),
            (
                "scene_no < 9007199254740994",
                r#"{"op":"<","args":[{"property":"scene_no"},9007199254740994]}"#,
                &["A", "B"],
            ),
            (
                "scene_no != 9007199254740993",
                r#"{"op":"<>","args":[{"property":"scene_no"},9007199254740993]}"#,
                &["A", "C"],
            ),
            (
                "scene_no <= 9007199254740993",
                r#"{"op":"<=","args":[{"property":"scene_no"},9007199254740993]}"#,
                &["A", "B"],
            ),
            (
                "scene_no >= 9007199254740993",
                r#"{"op":">=","args":[{"property":"scene_no"},9007199254740993]}"#,
                &["B", "C"],
            ),
            (
                "scene_no BETWEEN 9007199254740993 AND 9007199254740994",
                r#"{"op":"between","args":[{"property":"scene_no"},9007199254740993,9007199254740994]}"#,
                &["B", "C"],
            ),
            (
                "scene_no IN (9007199254740993, 9007199254740994)",
                r#"{"op":"in","args":[{"property":"scene_no"},[9007199254740993,9007199254740994]]}"#,
                &["B", "C"],
            ),
        ];

        for &(text_expr, json_expr, expected) in cases {
            for (expr, lang) in [(text_expr, "cql2-text"), (json_expr, "cql2-json")] {
                let f = Cql2Filter::parse(expr, Some(lang)).unwrap();
                let eval_hits: Vec<&str> = rows
                    .iter()
                    .filter(|&&(_, v)| f.eval_row(&|_| Some(RowValue::Int(v))))
                    .map(|&(name, _)| name)
                    .collect();
                assert_eq!(eval_hits, expected, "eval_row failed for {lang}: {expr}");

                // Single-value row-group stats must prune non-matching groups identically.
                let prune_hits: Vec<&str> = rows
                    .iter()
                    .filter(|&&(_, v)| {
                        f.prune_with(&|_| {
                            Some(ColumnStatSummary {
                                bound: Some(PropertyBound::Int(v, v)),
                                null_count: Some(0),
                                num_rows: Some(1),
                            })
                        }) == PruneDecision::MaybeMatch
                    })
                    .map(|&(name, _)| name)
                    .collect();
                assert_eq!(prune_hits, expected, "prune_with failed for {lang}: {expr}");
            }
        }
    }

    #[test]
    fn cql2_negative_int64_and_mixed_int_float_comparisons() {
        const NA: i64 = -9_007_199_254_740_994;
        const NB: i64 = -9_007_199_254_740_993;
        const NC: i64 = -9_007_199_254_740_992;
        let rows = [("NA", NA), ("NB", NB), ("NC", NC)];

        let cases: &[(&str, &str, &[&str])] = &[
            (
                "scene_no = -9007199254740993",
                r#"{"op":"=","args":[{"property":"scene_no"},-9007199254740993]}"#,
                &["NB"],
            ),
            (
                "scene_no > -9007199254740994",
                r#"{"op":">","args":[{"property":"scene_no"},-9007199254740994]}"#,
                &["NB", "NC"],
            ),
            (
                "scene_no < -9007199254740992",
                r#"{"op":"<","args":[{"property":"scene_no"},-9007199254740992]}"#,
                &["NA", "NB"],
            ),
            (
                "scene_no BETWEEN -9007199254740994 AND -9007199254740993",
                r#"{"op":"between","args":[{"property":"scene_no"},-9007199254740994,-9007199254740993]}"#,
                &["NA", "NB"],
            ),
            (
                "scene_no IN (-9007199254740993)",
                r#"{"op":"in","args":[{"property":"scene_no"},[-9007199254740993]]}"#,
                &["NB"],
            ),
        ];

        for &(text_expr, json_expr, expected) in cases {
            for (expr, lang) in [(text_expr, "cql2-text"), (json_expr, "cql2-json")] {
                let f = Cql2Filter::parse(expr, Some(lang)).unwrap();
                let eval_hits: Vec<&str> = rows
                    .iter()
                    .filter(|&&(_, v)| f.eval_row(&|_| Some(RowValue::Int(v))))
                    .map(|&(name, _)| name)
                    .collect();
                assert_eq!(eval_hits, expected, "eval_row failed for {lang}: {expr}");

                let prune_hits: Vec<&str> = rows
                    .iter()
                    .filter(|&&(_, v)| {
                        f.prune_with(&|_| {
                            Some(ColumnStatSummary {
                                bound: Some(PropertyBound::Int(v, v)),
                                null_count: Some(0),
                                num_rows: Some(1),
                            })
                        }) == PruneDecision::MaybeMatch
                    })
                    .map(|&(name, _)| name)
                    .collect();
                assert_eq!(prune_hits, expected, "prune_with failed for {lang}: {expr}");
            }
        }

        // Exact i128 vs f64 total ordering without casting i64 -> f64.
        use std::cmp::Ordering;
        assert_eq!(
            cmp_i128_f64(9_007_199_254_740_993, 9_007_199_254_740_992.0),
            Some(Ordering::Greater)
        );
        assert_eq!(
            cmp_i128_f64(9_007_199_254_740_992, 9_007_199_254_740_992.0),
            Some(Ordering::Equal)
        );
        assert_eq!(
            cmp_i128_f64(-9_007_199_254_740_993, -9_007_199_254_740_992.0),
            Some(Ordering::Less)
        );
        assert_eq!(
            cmp_i128_f64(i128::from(i64::MAX), 9_223_372_036_854_775_808.0),
            Some(Ordering::Less)
        );
        assert_eq!(
            cmp_i128_f64(i128::from(i64::MIN), -9_223_372_036_854_775_808.0),
            Some(Ordering::Equal)
        );
        // Fractional controls (positive and negative).
        assert_eq!(cmp_i128_f64(1, 1.5), Some(Ordering::Less));
        assert_eq!(cmp_i128_f64(2, 1.5), Some(Ordering::Greater));
        assert_eq!(cmp_i128_f64(0, 0.5), Some(Ordering::Less));
        assert_eq!(cmp_i128_f64(1, 0.5), Some(Ordering::Greater));
        assert_eq!(cmp_i128_f64(0, -0.5), Some(Ordering::Greater));
        assert_eq!(cmp_i128_f64(-1, -0.5), Some(Ordering::Less));
        assert_eq!(cmp_i128_f64(-1, -1.5), Some(Ordering::Greater));
        assert_eq!(cmp_i128_f64(-2, -1.5), Some(Ordering::Less));
        assert_eq!(cmp_i128_f64(0, -0.0), Some(Ordering::Equal));
        assert_eq!(cmp_i128_f64(0, f64::NAN), None);
        assert_eq!(cmp_i128_f64(0, f64::INFINITY), None);

        // Mixed Int row vs Float literal filter (e.g., 9007199254740992.0).
        let f_gt_float = Cql2Filter::parse("scene_no > 9007199254740992.0", None).unwrap();
        assert!(!f_gt_float.eval_row(&|_| Some(RowValue::Int(9_007_199_254_740_992))));
        assert!(f_gt_float.eval_row(&|_| Some(RowValue::Int(9_007_199_254_740_993))));
        assert_eq!(
            f_gt_float.prune_with(&|_| Some(ColumnStatSummary {
                bound: Some(PropertyBound::Int(
                    9_007_199_254_740_992,
                    9_007_199_254_740_992
                )),
                null_count: Some(0),
                num_rows: Some(1),
            })),
            PruneDecision::DefiniteSkip
        );
        assert_eq!(
            f_gt_float.prune_with(&|_| Some(ColumnStatSummary {
                bound: Some(PropertyBound::Int(
                    9_007_199_254_740_993,
                    9_007_199_254_740_993
                )),
                null_count: Some(0),
                num_rows: Some(1),
            })),
            PruneDecision::MaybeMatch
        );

        // Fractional float control on both Int and Float rows.
        let f_frac = Cql2Filter::parse("cloud_cover < 10.5", None).unwrap();
        assert!(f_frac.eval_row(&|_| Some(RowValue::Float(10.4))));
        assert!(!f_frac.eval_row(&|_| Some(RowValue::Float(10.5))));
        assert!(f_frac.eval_row(&|_| Some(RowValue::Int(10))));
        assert!(!f_frac.eval_row(&|_| Some(RowValue::Int(11))));
    }

    #[test]
    fn cql2_rejects_unsupported_and_unknown_operators_1186() {
        let unsupported: &[(&str, &str, &str)] = &[
            (
                "S_INTERSECTS(geometry, POLYGON((0 0, 1 0, 1 1, 0 1, 0 0)))",
                "cql2-text",
                "s_intersects",
            ),
            (
                r#"{"op":"s_intersects","args":[{"property":"geometry"},{"type":"Polygon","coordinates":[[[0,0],[1,0],[1,1],[0,1],[0,0]]]}]}"#,
                "cql2-json",
                "s_intersects",
            ),
            (
                "NOT S_INTERSECTS(geometry, POLYGON((0 0, 1 0, 1 1, 0 1, 0 0)))",
                "cql2-text",
                "s_intersects",
            ),
            (
                "S_INTERSECTS(geometry, POLYGON((0 0, 1 0, 1 1, 0 1, 0 0))) OR eo:cloud_cover <= 20",
                "cql2-text",
                "s_intersects",
            ),
            ("A_CONTAINS(keywords, ('a'))", "cql2-text", "a_contains"),
            (
                r#"{"op":"a_containedBy","args":[{"property":"keywords"},["a","b"]]}"#,
                "cql2-json",
                "a_containedBy",
            ),
            ("frobnicate(platform) = 'x'", "cql2-text", "frobnicate"),
            (
                r#"{"op":"frobnicate","args":[{"property":"platform"}]}"#,
                "cql2-json",
                "frobnicate",
            ),
        ];

        for &(expr, lang, expected_op) in unsupported {
            let err = Cql2Filter::parse(expr, Some(lang))
                .expect_err(&format!("expected error for {lang}: {expr}"));
            let msg = err.to_string();
            assert!(
                matches!(err, CatalogError::InvalidCql2(_)),
                "expected InvalidCql2 for {expr}, got {err:?}"
            );
            assert!(
                msg.contains(expected_op),
                "error message for {expr} should name '{expected_op}', got: {msg}"
            );
        }
    }

    #[test]
    fn cql2_camelcase_temporal_ops_match_text_and_json_1186() {
        let t1 = parse_rfc3339_to_utc_ns("2024-06-01T00:00:00Z").unwrap().0;
        let t2 = parse_rfc3339_to_utc_ns("2024-07-01T00:00:00Z").unwrap().0;
        let t3 = parse_rfc3339_to_utc_ns("2024-08-01T00:00:00Z").unwrap().0;

        // Instant meets interval end => t_metBy is true for t2 against [t1, t2]
        let f_text = Cql2Filter::parse(
            "T_METBY(datetime, INTERVAL('2024-06-01T00:00:00Z', '2024-07-01T00:00:00Z'))",
            Some("cql2-text"),
        )
        .unwrap();
        let f_json_camel = Cql2Filter::parse(
            r#"{"op":"t_metBy","args":[{"property":"datetime"},{"interval":["2024-06-01T00:00:00Z","2024-07-01T00:00:00Z"]}]}"#,
            Some("cql2-json"),
        )
        .unwrap();
        let f_json_lower = Cql2Filter::parse(
            r#"{"op":"t_metby","args":[{"property":"datetime"},{"interval":["2024-06-01T00:00:00Z","2024-07-01T00:00:00Z"]}]}"#,
            Some("cql2-json"),
        )
        .unwrap();
        assert_eq!(f_text.canonical_json(), f_json_camel.canonical_json());
        assert_eq!(f_text.canonical_json(), f_json_lower.canonical_json());

        for f in [&f_text, &f_json_camel, &f_json_lower] {
            assert!(!f.eval_row(&|_| Some(RowValue::TimestampNs(t1))));
            assert!(f.eval_row(&|_| Some(RowValue::TimestampNs(t2))));
            assert!(!f.eval_row(&|_| Some(RowValue::TimestampNs(t3))));
        }

        // All four camelCase temporal operators canonicalize identically in JSON and text.
        for (text_op, json_op) in [
            ("T_METBY", "t_metBy"),
            ("T_STARTEDBY", "t_startedBy"),
            ("T_FINISHEDBY", "t_finishedBy"),
            ("T_OVERLAPPEDBY", "t_overlappedBy"),
        ] {
            let text_expr = format!(
                "{text_op}(INTERVAL('2024-06-01T00:00:00Z', '2024-08-01T00:00:00Z'), INTERVAL('2024-06-01T00:00:00Z', '2024-07-01T00:00:00Z'))"
            );
            let json_expr = format!(
                r#"{{"op":"{json_op}","args":[{{"interval":["2024-06-01T00:00:00Z","2024-08-01T00:00:00Z"]}},{{"interval":["2024-06-01T00:00:00Z","2024-07-01T00:00:00Z"]}}]}}"#
            );
            let ft = Cql2Filter::parse(&text_expr, Some("cql2-text")).unwrap();
            let fj = Cql2Filter::parse(&json_expr, Some("cql2-json")).unwrap();
            assert_eq!(ft.canonical_json(), fj.canonical_json(), "{text_op} vs {json_op}");
            assert_eq!(ft.eval_row(&|_| None), fj.eval_row(&|_| None));
        }

        // Interval vs interval positive checks for t_startedBy, t_finishedBy, t_overlappedBy
        let started_by = Cql2Filter::parse(
            r#"{"op":"t_startedBy","args":[{"interval":["2024-06-01T00:00:00Z","2024-08-01T00:00:00Z"]},{"interval":["2024-06-01T00:00:00Z","2024-07-01T00:00:00Z"]}]}"#,
            Some("cql2-json"),
        )
        .unwrap();
        assert!(started_by.eval_row(&|_| None));

        let finished_by = Cql2Filter::parse(
            r#"{"op":"t_finishedBy","args":[{"interval":["2024-06-01T00:00:00Z","2024-08-01T00:00:00Z"]},{"interval":["2024-07-01T00:00:00Z","2024-08-01T00:00:00Z"]}]}"#,
            Some("cql2-json"),
        )
        .unwrap();
        assert!(finished_by.eval_row(&|_| None));

        let overlapped_by = Cql2Filter::parse(
            r#"{"op":"t_overlappedBy","args":[{"interval":["2024-07-01T00:00:00Z","2024-09-01T00:00:00Z"]},{"interval":["2024-06-01T00:00:00Z","2024-08-01T00:00:00Z"]}]}"#,
            Some("cql2-json"),
        )
        .unwrap();
        assert!(overlapped_by.eval_row(&|_| None));
    }

    #[test]
    fn cql2_eval_conformance_vectors_1187() {
        let t_before = parse_rfc3339_to_utc_ns("2024-06-01T00:00:00Z").unwrap().0;
        let t_after = parse_rfc3339_to_utc_ns("2024-08-01T00:00:00Z").unwrap().0;

        // 1. NOT over temporal operators must exclude null and unparseable datetimes (3-valued logic).
        let temporal_vectors: &[(&str, &str, Option<RowValue>, bool)] = &[
            (
                "T_AFTER(datetime, TIMESTAMP('2024-07-01T00:00:00Z'))",
                r#"{"op":"t_after","args":[{"property":"datetime"},{"timestamp":"2024-07-01T00:00:00Z"}]}"#,
                Some(RowValue::TimestampNs(t_after)),
                true,
            ),
            (
                "T_AFTER(datetime, TIMESTAMP('2024-07-01T00:00:00Z'))",
                r#"{"op":"t_after","args":[{"property":"datetime"},{"timestamp":"2024-07-01T00:00:00Z"}]}"#,
                Some(RowValue::Null),
                false,
            ),
            (
                "NOT T_AFTER(datetime, TIMESTAMP('2024-07-01T00:00:00Z'))",
                r#"{"op":"not","args":[{"op":"t_after","args":[{"property":"datetime"},{"timestamp":"2024-07-01T00:00:00Z"}]}]}"#,
                Some(RowValue::TimestampNs(t_before)),
                true,
            ),
            (
                "NOT T_AFTER(datetime, TIMESTAMP('2024-07-01T00:00:00Z'))",
                r#"{"op":"not","args":[{"op":"t_after","args":[{"property":"datetime"},{"timestamp":"2024-07-01T00:00:00Z"}]}]}"#,
                Some(RowValue::TimestampNs(t_after)),
                false,
            ),
            (
                "NOT T_AFTER(datetime, TIMESTAMP('2024-07-01T00:00:00Z'))",
                r#"{"op":"not","args":[{"op":"t_after","args":[{"property":"datetime"},{"timestamp":"2024-07-01T00:00:00Z"}]}]}"#,
                Some(RowValue::Null),
                false,
            ),
            (
                "NOT T_AFTER(datetime, TIMESTAMP('2024-07-01T00:00:00Z'))",
                r#"{"op":"not","args":[{"op":"t_after","args":[{"property":"datetime"},{"timestamp":"2024-07-01T00:00:00Z"}]}]}"#,
                None,
                false,
            ),
            (
                "NOT T_AFTER(datetime, TIMESTAMP('2024-07-01T00:00:00Z'))",
                r#"{"op":"not","args":[{"op":"t_after","args":[{"property":"datetime"},{"timestamp":"2024-07-01T00:00:00Z"}]}]}"#,
                Some(RowValue::Str("not-a-timestamp".into())),
                false,
            ),
            (
                "NOT T_BEFORE(datetime, TIMESTAMP('2024-07-01T00:00:00Z'))",
                r#"{"op":"not","args":[{"op":"t_before","args":[{"property":"datetime"},{"timestamp":"2024-07-01T00:00:00Z"}]}]}"#,
                Some(RowValue::Null),
                false,
            ),
            (
                "NOT T_BEFORE(datetime, TIMESTAMP('2024-07-01T00:00:00Z'))",
                r#"{"op":"not","args":[{"op":"t_before","args":[{"property":"datetime"},{"timestamp":"2024-07-01T00:00:00Z"}]}]}"#,
                Some(RowValue::TimestampNs(t_after)),
                true,
            ),
        ];

        for (text_expr, json_expr, val, expected) in temporal_vectors {
            for (expr, lang) in [(*text_expr, "cql2-text"), (*json_expr, "cql2-json")] {
                let f = Cql2Filter::parse(expr, Some(lang)).unwrap();
                assert_eq!(
                    f.eval_row(&|_| val.clone()),
                    *expected,
                    "temporal vector failed for {lang} '{expr}' with {val:?}"
                );
            }
        }

        // 2. LIKE % wildcard across literal '%' and escaped '\%'.
        let like_vectors: &[(&str, &str, &str, bool)] = &[
            (
                "title LIKE '100%'",
                r#"{"op":"like","args":[{"property":"title"},"100%"]}"#,
                "100% cloud free",
                true,
            ),
            (
                "title LIKE '100%'",
                r#"{"op":"like","args":[{"property":"title"},"100%"]}"#,
                "100x cloud",
                true,
            ),
            (
                "title LIKE '100%'",
                r#"{"op":"like","args":[{"property":"title"},"100%"]}"#,
                "100%",
                true,
            ),
            (
                "title LIKE '100%'",
                r#"{"op":"like","args":[{"property":"title"},"100%"]}"#,
                "100",
                true,
            ),
            (
                r"title LIKE '100\% %'",
                r#"{"op":"like","args":[{"property":"title"},"100\\% %"]}"#,
                "100% cloud free",
                true,
            ),
            (
                r"title LIKE '100\% %'",
                r#"{"op":"like","args":[{"property":"title"},"100\\% %"]}"#,
                "100x cloud free",
                false,
            ),
            (
                "title LIKE 'a%c'",
                r#"{"op":"like","args":[{"property":"title"},"a%c"]}"#,
                "a%b%c",
                true,
            ),
            (
                r"title LIKE 'a\_b'",
                r#"{"op":"like","args":[{"property":"title"},"a\\_b"]}"#,
                "a_b",
                true,
            ),
            (
                r"title LIKE 'a\_b'",
                r#"{"op":"like","args":[{"property":"title"},"a\\_b"]}"#,
                "axb",
                false,
            ),
        ];

        for &(text_expr, json_expr, title, expected) in like_vectors {
            for (expr, lang) in [(text_expr, "cql2-text"), (json_expr, "cql2-json")] {
                let f = Cql2Filter::parse(expr, Some(lang)).unwrap();
                assert_eq!(
                    f.eval_row(&|_| Some(RowValue::Str(title.into()))),
                    expected,
                    "LIKE vector failed for {lang} '{expr}' on '{title}'"
                );
            }
        }

        // 3. ACCENTI folds diacritics while preserving case; CASEI folds case only;
        //    CASEI(ACCENTI(x)) folds both.
        let accenti_vectors: &[(&str, &str, &str, bool)] = &[
            (
                "ACCENTI(title) = ACCENTI('Cafe')",
                r#"{"op":"=","args":[{"op":"accenti","args":[{"property":"title"}]},{"op":"accenti","args":["Cafe"]}]}"#,
                "Café",
                true,
            ),
            (
                "ACCENTI(title) = ACCENTI('Cafe')",
                r#"{"op":"=","args":[{"op":"accenti","args":[{"property":"title"}]},{"op":"accenti","args":["Cafe"]}]}"#,
                "Cafe\u{0301}",
                true,
            ),
            (
                "ACCENTI(title) = ACCENTI('cafe')",
                r#"{"op":"=","args":[{"op":"accenti","args":[{"property":"title"}]},{"op":"accenti","args":["cafe"]}]}"#,
                "café",
                true,
            ),
            (
                "ACCENTI(title) = ACCENTI('cafe')",
                r#"{"op":"=","args":[{"op":"accenti","args":[{"property":"title"}]},{"op":"accenti","args":["cafe"]}]}"#,
                "Café",
                false,
            ),
            (
                "ACCENTI(title) = ACCENTI('cafe')",
                r#"{"op":"=","args":[{"op":"accenti","args":[{"property":"title"}]},{"op":"accenti","args":["cafe"]}]}"#,
                "CAFE",
                false,
            ),
            (
                "ACCENTI(title) = ACCENTI('cafe')",
                r#"{"op":"=","args":[{"op":"accenti","args":[{"property":"title"}]},{"op":"accenti","args":["cafe"]}]}"#,
                "cafe",
                true,
            ),
            (
                "CASEI(title) = CASEI('cafe')",
                r#"{"op":"=","args":[{"op":"casei","args":[{"property":"title"}]},{"op":"casei","args":["cafe"]}]}"#,
                "CAFE",
                true,
            ),
            (
                "CASEI(title) = CASEI('cafe')",
                r#"{"op":"=","args":[{"op":"casei","args":[{"property":"title"}]},{"op":"casei","args":["cafe"]}]}"#,
                "Café",
                false,
            ),
            (
                "CASEI(ACCENTI(title)) = CASEI(ACCENTI('cafe'))",
                r#"{"op":"=","args":[{"op":"casei","args":[{"op":"accenti","args":[{"property":"title"}]}]},{"op":"casei","args":[{"op":"accenti","args":["cafe"]}]}]}"#,
                "Café",
                true,
            ),
            (
                "CASEI(ACCENTI(title)) = CASEI(ACCENTI('cafe'))",
                r#"{"op":"=","args":[{"op":"casei","args":[{"op":"accenti","args":[{"property":"title"}]}]},{"op":"casei","args":[{"op":"accenti","args":["cafe"]}]}]}"#,
                "CAFE",
                true,
            ),
            (
                "ACCENTI(title) LIKE 'Cafe%'",
                r#"{"op":"like","args":[{"op":"accenti","args":[{"property":"title"}]},"Cafe%"]}"#,
                "Café Noir",
                true,
            ),
            (
                "ACCENTI(title) LIKE 'cafe%'",
                r#"{"op":"like","args":[{"op":"accenti","args":[{"property":"title"}]},"cafe%"]}"#,
                "Café Noir",
                false,
            ),
            (
                "CASEI(ACCENTI(title)) LIKE 'cafe%'",
                r#"{"op":"like","args":[{"op":"casei","args":[{"op":"accenti","args":[{"property":"title"}]}]},"cafe%"]}"#,
                "Café Noir",
                true,
            ),
        ];

        for &(text_expr, json_expr, title, expected) in accenti_vectors {
            for (expr, lang) in [(text_expr, "cql2-text"), (json_expr, "cql2-json")] {
                let f = Cql2Filter::parse(expr, Some(lang)).unwrap();
                assert_eq!(
                    f.eval_row(&|_| Some(RowValue::Str(title.into()))),
                    expected,
                    "ACCENTI/CASEI vector failed for {lang} '{expr}' on '{title}'"
                );
            }
        }
    }

    #[test]
    fn cql2_boolean_precedence_and_kleene_three_valued_logic() {
        // Exhaustive Kleene truth table for TriBool.
        use TriBool::{False as F, True as T, Unknown as U};
        assert_eq!(T.and(T), T);
        assert_eq!(T.and(F), F);
        assert_eq!(T.and(U), U);
        assert_eq!(F.and(U), F);
        assert_eq!(U.and(F), F);
        assert_eq!(U.and(U), U);
        assert_eq!(T.or(F), T);
        assert_eq!(T.or(U), T);
        assert_eq!(U.or(T), T);
        assert_eq!(F.or(F), F);
        assert_eq!(F.or(U), U);
        assert_eq!(U.or(U), U);
        assert_eq!(!T, F);
        assert_eq!(!F, T);
        assert_eq!(!U, U);

        // Precedence: AND binds tighter than OR.
        let f_prec = Cql2Filter::parse("a = 1 OR b = 2 AND c = 3", None).unwrap();
        let f_paren = Cql2Filter::parse("(a = 1 OR b = 2) AND c = 3", None).unwrap();
        let row = |p: &str| match p {
            "a" => Some(RowValue::Int(1)),
            "b" => Some(RowValue::Int(0)),
            "c" => Some(RowValue::Int(0)),
            _ => None,
        };
        assert!(f_prec.eval_row(&row));
        assert!(!f_paren.eval_row(&row));

        // Precedence: NOT binds tighter than AND.
        let f_not_and = Cql2Filter::parse("NOT a = 1 AND b = 2", None).unwrap();
        assert!(f_not_and.eval_row(&|p| match p {
            "a" => Some(RowValue::Int(0)),
            "b" => Some(RowValue::Int(2)),
            _ => None,
        }));
        assert!(!f_not_and.eval_row(&|p| match p {
            "a" => Some(RowValue::Int(1)),
            "b" => Some(RowValue::Int(2)),
            _ => None,
        }));

        // Missing property & Null follow SQL/CQL2 3-valued logic.
        let f_eq = Cql2Filter::parse("missing = 1", None).unwrap();
        let f_not_eq = Cql2Filter::parse("NOT (missing = 1)", None).unwrap();
        let f_or_true = Cql2Filter::parse("missing = 1 OR a = 1", None).unwrap();
        let f_not_and_false = Cql2Filter::parse("NOT (missing = 1 AND a = 0)", None).unwrap();
        let row_a1 = |p: &str| (p == "a").then_some(RowValue::Int(1));
        assert!(!f_eq.eval_row(&row_a1));
        assert!(!f_not_eq.eval_row(&row_a1));
        assert!(f_or_true.eval_row(&row_a1));
        // Unknown AND False == False; NOT False == True.
        assert!(f_not_and_false.eval_row(&row_a1));
    }

    #[test]
    fn cql2_in_between_and_is_null_edge_cases() {
        // BETWEEN / NOT BETWEEN: inclusive endpoints, inverted range, int/float coercion, missing.
        let f_btw = Cql2Filter::parse("x BETWEEN 5 AND 15", None).unwrap();
        let f_not_btw = Cql2Filter::parse("x NOT BETWEEN 5 AND 15", None).unwrap();
        assert!(f_btw.eval_row(&|_| Some(RowValue::Int(5))));
        assert!(f_btw.eval_row(&|_| Some(RowValue::Float(15.0))));
        assert!(!f_btw.eval_row(&|_| Some(RowValue::Float(4.99))));
        assert!(!f_btw.eval_row(&|_| Some(RowValue::Int(16))));
        assert!(!f_btw.eval_row(&|_| None));
        assert!(!f_btw.eval_row(&|_| Some(RowValue::Null)));
        assert!(f_not_btw.eval_row(&|_| Some(RowValue::Int(4))));
        assert!(!f_not_btw.eval_row(&|_| Some(RowValue::Int(10))));
        // Unknown negated is still Unknown -> false.
        assert!(!f_not_btw.eval_row(&|_| None));

        let f_inv_btw = Cql2Filter::parse("x BETWEEN 15 AND 5", None).unwrap();
        assert!(!f_inv_btw.eval_row(&|_| Some(RowValue::Int(10))));

        // IN / NOT IN with int/float coercion and missing property.
        let f_in = Cql2Filter::parse("x IN (1, 2.5, 3)", None).unwrap();
        let f_not_in = Cql2Filter::parse("x NOT IN (1, 2.5, 3)", None).unwrap();
        assert!(f_in.eval_row(&|_| Some(RowValue::Float(1.0))));
        assert!(f_in.eval_row(&|_| Some(RowValue::Float(2.5))));
        assert!(!f_in.eval_row(&|_| Some(RowValue::Int(4))));
        assert!(!f_in.eval_row(&|_| None));
        assert!(f_not_in.eval_row(&|_| Some(RowValue::Int(4))));
        assert!(!f_not_in.eval_row(&|_| Some(RowValue::Int(1))));
        assert!(!f_not_in.eval_row(&|_| Some(RowValue::Null)));

        // IS NULL / IS NOT NULL on Null, missing (None), and present value.
        let f_null = Cql2Filter::parse("x IS NULL", None).unwrap();
        let f_not_null = Cql2Filter::parse("x IS NOT NULL", None).unwrap();
        assert!(f_null.eval_row(&|_| Some(RowValue::Null)));
        assert!(f_null.eval_row(&|_| None));
        assert!(!f_null.eval_row(&|_| Some(RowValue::Int(0))));
        assert!(!f_not_null.eval_row(&|_| Some(RowValue::Null)));
        assert!(!f_not_null.eval_row(&|_| None));
        assert!(f_not_null.eval_row(&|_| Some(RowValue::Int(0))));

        // Pruning with null counts and StrValues.
        let all_null = ColumnStatSummary {
            bound: None,
            null_count: Some(10),
            num_rows: Some(10),
        };
        let no_null = ColumnStatSummary {
            bound: Some(PropertyBound::Int(1, 3)),
            null_count: Some(0),
            num_rows: Some(10),
        };
        let some_null = ColumnStatSummary {
            bound: Some(PropertyBound::Int(1, 3)),
            null_count: Some(2),
            num_rows: Some(10),
        };
        assert_eq!(f_null.prune_with(&|_| Some(all_null.clone())), PruneDecision::MaybeMatch);
        assert_eq!(f_null.prune_with(&|_| Some(no_null.clone())), PruneDecision::DefiniteSkip);
        assert_eq!(f_null.prune_with(&|_| Some(some_null.clone())), PruneDecision::MaybeMatch);
        assert_eq!(f_not_null.prune_with(&|_| Some(all_null.clone())), PruneDecision::DefiniteSkip);
        assert_eq!(f_not_null.prune_with(&|_| Some(no_null.clone())), PruneDecision::MaybeMatch);
        assert_eq!(f_btw.prune_with(&|_| Some(no_null.clone())), PruneDecision::DefiniteSkip);
        assert_eq!(f_btw.prune_with(&|_| Some(all_null.clone())), PruneDecision::DefiniteSkip);

        let f_str_in = Cql2Filter::parse("platform IN ('s2a', 's2b')", None).unwrap();
        assert_eq!(
            f_str_in.prune_with(&|_| Some(ColumnStatSummary {
                bound: Some(PropertyBound::StrValues(vec!["l8".into(), "l9".into()])),
                null_count: Some(0),
                num_rows: Some(5),
            })),
            PruneDecision::DefiniteSkip
        );
        assert_eq!(
            f_str_in.prune_with(&|_| Some(ColumnStatSummary {
                bound: Some(PropertyBound::StrValues(vec!["l8".into(), "s2b".into()])),
                null_count: Some(0),
                num_rows: Some(5),
            })),
            PruneDecision::MaybeMatch
        );
    }

    #[test]
    fn cql2_like_wildcards_escapes_and_nulls() {
        let cases: &[(&str, &str, bool)] = &[
            // `%` matches 0, 1, or many chars including consecutive `%%`
            ("s LIKE '%'", "", true),
            ("s LIKE '%%'", "abc", true),
            ("s LIKE ''", "", true),
            ("s LIKE ''", "a", false),
            ("s LIKE '%bar'", "foobar", true),
            ("s LIKE '%bar'", "bar", true),
            ("s LIKE '%bar'", "barx", false),
            // `_` matches exactly one char (ASCII or multi-byte UTF-8)
            ("s LIKE 'a_c'", "abc", true),
            ("s LIKE 'a_c'", "aéc", true),
            ("s LIKE 'a_c'", "a🌍c", true),
            ("s LIKE 'a_c'", "ac", false),
            ("s LIKE 'a_c'", "abbc", false),
            // Escaped `%`, `_`, and `\\`
            (r"s LIKE '50\%'", "50%", true),
            (r"s LIKE '50\%'", "500", false),
            (r"s LIKE 'a\_b'", "a_b", true),
            (r"s LIKE 'a\_b'", "a1b", false),
            (r"s LIKE 'a\\b'", r"a\b", true),
            (r"s LIKE 'a\\b'", "ab", false),
            // NOT LIKE
            ("s NOT LIKE 'S2%'", "L9_001", true),
            ("s NOT LIKE 'S2%'", "S2A_001", false),
        ];
        for &(expr, val, expected) in cases {
            let f = Cql2Filter::parse(expr, None).unwrap();
            assert_eq!(
                f.eval_row(&|_| Some(RowValue::Str(val.into()))),
                expected,
                "{expr} on {val:?}"
            );
        }

        // Null, missing, or non-string property evaluates to Unknown (false) for both LIKE and NOT LIKE.
        let f_like = Cql2Filter::parse("s LIKE '%'", None).unwrap();
        let f_not_like = Cql2Filter::parse("s NOT LIKE 'x%'", None).unwrap();
        for val in [None, Some(RowValue::Null), Some(RowValue::Int(42))] {
            assert!(!f_like.eval_row(&|_| val.clone()), "LIKE with {val:?}");
            assert!(!f_not_like.eval_row(&|_| val.clone()), "NOT LIKE with {val:?}");
        }
    }

    #[test]
    fn cql2_temporal_operators_eval_and_pruning() {
        let t_may = parse_rfc3339_to_utc_ns("2024-05-15T00:00:00Z").unwrap().0;
        let t_jun1 = parse_rfc3339_to_utc_ns("2024-06-01T00:00:00Z").unwrap().0;
        let t_jun15 = parse_rfc3339_to_utc_ns("2024-06-15T12:00:00Z").unwrap().0;
        let t_jun30 = parse_rfc3339_to_utc_ns("2024-06-30T23:59:59Z").unwrap().0;
        let t_jul = parse_rfc3339_to_utc_ns("2024-07-15T00:00:00Z").unwrap().0;

        // t_before / t_after strict boundary semantics
        let f_before = Cql2Filter::parse("T_BEFORE(dt, TIMESTAMP('2024-06-01T00:00:00Z'))", None).unwrap();
        assert!(f_before.eval_row(&|_| Some(RowValue::TimestampNs(t_may))));
        assert!(!f_before.eval_row(&|_| Some(RowValue::TimestampNs(t_jun1))));
        assert!(!f_before.eval_row(&|_| Some(RowValue::TimestampNs(t_jul))));

        let f_after = Cql2Filter::parse("T_AFTER(dt, TIMESTAMP('2024-06-01T00:00:00Z'))", None).unwrap();
        assert!(!f_after.eval_row(&|_| Some(RowValue::TimestampNs(t_may))));
        assert!(!f_after.eval_row(&|_| Some(RowValue::TimestampNs(t_jun1))));
        assert!(f_after.eval_row(&|_| Some(RowValue::TimestampNs(t_jul))));
        // Also works when row stores an RFC 3339 string with a timezone offset.
        assert!(f_after.eval_row(&|_| Some(RowValue::Str("2024-06-01T03:00:00+02:00".into()))));
        assert!(!f_after.eval_row(&|_| Some(RowValue::Str("2024-06-01T01:00:00+02:00".into()))));

        // Open-ended intervals in T_DURING (use interior instants to stay agnostic to boundary inclusivity)
        let f_open_lo = Cql2Filter::parse("T_DURING(dt, INTERVAL('..', '2024-06-30'))", None).unwrap();
        assert!(f_open_lo.eval_row(&|_| Some(RowValue::TimestampNs(t_may))));
        assert!(f_open_lo.eval_row(&|_| Some(RowValue::TimestampNs(t_jun15))));
        assert!(!f_open_lo.eval_row(&|_| Some(RowValue::TimestampNs(t_jul))));

        let f_open_hi = Cql2Filter::parse("T_DURING(dt, INTERVAL('2024-06-01', '..'))", None).unwrap();
        assert!(!f_open_hi.eval_row(&|_| Some(RowValue::TimestampNs(t_may))));
        assert!(f_open_hi.eval_row(&|_| Some(RowValue::TimestampNs(t_jun15))));
        assert!(f_open_hi.eval_row(&|_| Some(RowValue::TimestampNs(t_jul))));

        // t_disjoint, t_intersects, t_equals, t_meets, t_starts, t_finishes, t_overlaps
        let f_disjoint = Cql2Filter::parse("T_DISJOINT(dt, INTERVAL('2024-06-01', '2024-06-30'))", None).unwrap();
        assert!(f_disjoint.eval_row(&|_| Some(RowValue::TimestampNs(t_may))));
        assert!(!f_disjoint.eval_row(&|_| Some(RowValue::TimestampNs(t_jun15))));
        assert!(f_disjoint.eval_row(&|_| Some(RowValue::TimestampNs(t_jul))));

        let f_eq = Cql2Filter::parse("T_EQUALS(dt, TIMESTAMP('2024-06-15T12:00:00Z'))", None).unwrap();
        assert!(f_eq.eval_row(&|_| Some(RowValue::TimestampNs(t_jun15))));
        assert!(!f_eq.eval_row(&|_| Some(RowValue::TimestampNs(t_jun1))));

        let f_overlaps = Cql2Filter::parse(
            "T_OVERLAPS(INTERVAL('2024-06-01T00:00:00Z', '2024-07-01T00:00:00Z'), INTERVAL('2024-06-15T00:00:00Z', '2024-08-01T00:00:00Z'))",
            None,
        )
        .unwrap();
        assert!(f_overlaps.eval_row(&|_| None));

        // Pruning on TimestampNs, canonical UTC StrRange, and non-UTC StrRange.
        let jun_summary = ColumnStatSummary {
            bound: Some(PropertyBound::TimestampNs(t_jun1, t_jun30)),
            null_count: Some(0),
            num_rows: Some(10),
        };
        assert_eq!(f_before.prune_with(&|_| Some(jun_summary.clone())), PruneDecision::DefiniteSkip);
        assert_eq!(f_after.prune_with(&|_| Some(jun_summary.clone())), PruneDecision::MaybeMatch);
        assert_eq!(f_disjoint.prune_with(&|_| Some(jun_summary.clone())), PruneDecision::DefiniteSkip);

        let utc_str_summary = ColumnStatSummary {
            bound: Some(PropertyBound::StrRange(
                "2024-07-01T00:00:00Z".into(),
                "2024-07-31T23:59:59Z".into(),
            )),
            null_count: Some(0),
            num_rows: Some(5),
        };
        assert_eq!(f_open_lo.prune_with(&|_| Some(utc_str_summary.clone())), PruneDecision::DefiniteSkip);

        // Non-UTC offset string stats cannot be ordered lexicographically -> conservative MaybeMatch.
        let non_utc_summary = ColumnStatSummary {
            bound: Some(PropertyBound::StrRange(
                "2024-07-01T00:00:00+02:00".into(),
                "2024-07-31T23:59:59+02:00".into(),
            )),
            null_count: Some(0),
            num_rows: Some(5),
        };
        assert_eq!(f_open_lo.prune_with(&|_| Some(non_utc_summary.clone())), PruneDecision::MaybeMatch);
    }

    #[test]
    fn cql2_temporal_boundary_semantics_and_allen_duality() {
        let t_jun1 = parse_rfc3339_to_utc_ns("2024-06-01T00:00:00Z").unwrap().0;
        let t_jun15 = parse_rfc3339_to_utc_ns("2024-06-15T12:00:00Z").unwrap().0;
        let t_jun30 = parse_rfc3339_to_utc_ns("2024-06-30T23:59:59Z").unwrap().0;

        // T_DURING closed-interval boundary semantics for instants:
        // start-equals, end-equals, and strictly-inside all match; 1 ns outside does not.
        let f_during_closed = Cql2Filter::parse(
            "T_DURING(dt, INTERVAL('2024-06-01T00:00:00Z', '2024-06-30T23:59:59Z'))",
            None,
        )
        .unwrap();
        assert!(!f_during_closed.eval_row(&|_| Some(RowValue::TimestampNs(t_jun1 - 1))));
        assert!(f_during_closed.eval_row(&|_| Some(RowValue::TimestampNs(t_jun1))));
        assert!(f_during_closed.eval_row(&|_| Some(RowValue::TimestampNs(t_jun15))));
        assert!(f_during_closed.eval_row(&|_| Some(RowValue::TimestampNs(t_jun30))));
        assert!(!f_during_closed.eval_row(&|_| Some(RowValue::TimestampNs(t_jun30 + 1))));

        // Open-ended intervals in T_DURING are also inclusive at the finite endpoint.
        let f_open_lo = Cql2Filter::parse(
            "T_DURING(dt, INTERVAL('..', '2024-06-30T23:59:59Z'))",
            None,
        )
        .unwrap();
        assert!(f_open_lo.eval_row(&|_| Some(RowValue::TimestampNs(t_jun30))));
        assert!(!f_open_lo.eval_row(&|_| Some(RowValue::TimestampNs(t_jun30 + 1))));

        let f_open_hi = Cql2Filter::parse(
            "T_DURING(dt, INTERVAL('2024-06-01T00:00:00Z', '..'))",
            None,
        )
        .unwrap();
        assert!(!f_open_hi.eval_row(&|_| Some(RowValue::TimestampNs(t_jun1 - 1))));
        assert!(f_open_hi.eval_row(&|_| Some(RowValue::TimestampNs(t_jun1))));

        // T_DURING / T_CONTAINS interval-to-interval boundary matrix:
        // strictly-inside, start-equals, end-equals, both-equal, outside, and open-ended.
        let interval_cases = [
            // (a, b, expected t_during(a, b))
            (
                "INTERVAL('2024-06-10T00:00:00Z', '2024-06-20T00:00:00Z')",
                "INTERVAL('2024-06-01T00:00:00Z', '2024-06-30T23:59:59Z')",
                true, // strictly inside
            ),
            (
                "INTERVAL('2024-06-01T00:00:00Z', '2024-06-20T00:00:00Z')",
                "INTERVAL('2024-06-01T00:00:00Z', '2024-06-30T23:59:59Z')",
                true, // start-equals (closed boundary)
            ),
            (
                "INTERVAL('2024-06-10T00:00:00Z', '2024-06-30T23:59:59Z')",
                "INTERVAL('2024-06-01T00:00:00Z', '2024-06-30T23:59:59Z')",
                true, // end-equals (closed boundary)
            ),
            (
                "INTERVAL('2024-06-01T00:00:00Z', '2024-06-30T23:59:59Z')",
                "INTERVAL('2024-06-01T00:00:00Z', '2024-06-30T23:59:59Z')",
                true, // both-equal (closed boundary)
            ),
            (
                "INTERVAL('2024-05-31T23:59:59Z', '2024-06-20T00:00:00Z')",
                "INTERVAL('2024-06-01T00:00:00Z', '2024-06-30T23:59:59Z')",
                false, // extends before start
            ),
            (
                "INTERVAL('2024-06-10T00:00:00Z', '2024-07-01T00:00:00Z')",
                "INTERVAL('2024-06-01T00:00:00Z', '2024-06-30T23:59:59Z')",
                false, // extends past end
            ),
            (
                "INTERVAL('..', '2024-06-20T00:00:00Z')",
                "INTERVAL('2024-06-01T00:00:00Z', '2024-06-30T23:59:59Z')",
                false, // unbounded-below not during lower-bounded
            ),
            (
                "INTERVAL('..', '2024-06-20T00:00:00Z')",
                "INTERVAL('..', '2024-06-30T23:59:59Z')",
                true, // both unbounded-below, end inside
            ),
        ];
        for (a, b, expected) in interval_cases {
            let f_during = Cql2Filter::parse(&format!("T_DURING({a}, {b})"), None).unwrap();
            let f_contains = Cql2Filter::parse(&format!("T_CONTAINS({b}, {a})"), None).unwrap();
            assert_eq!(f_during.eval_row(&|_| None), expected, "T_DURING({a}, {b})");
            assert_eq!(f_contains.eval_row(&|_| None), expected, "T_CONTAINS({b}, {a})");
        }

        // Pruning consistency for T_DURING at exact boundaries:
        // - Range touching lo or hi must NOT skip (MaybeMatch).
        // - Range strictly outside skips (DefiniteSkip).
        // - NOT T_DURING on an exact-boundary enclosed non-null range returns DefiniteSkip
        //   because eval_temporal_bounds evaluates T_DURING to TriBool::True at [lo, hi].
        let mk_summary = |lo: i128, hi: i128| ColumnStatSummary {
            bound: Some(PropertyBound::TimestampNs(lo, hi)),
            null_count: Some(0),
            num_rows: Some(10),
        };
        assert_eq!(
            f_during_closed.prune_with(&|_| Some(mk_summary(t_jun1 - 100, t_jun1 - 1))),
            PruneDecision::DefiniteSkip
        );
        assert_eq!(
            f_during_closed.prune_with(&|_| Some(mk_summary(t_jun1 - 100, t_jun1))),
            PruneDecision::MaybeMatch
        );
        assert_eq!(
            f_during_closed.prune_with(&|_| Some(mk_summary(t_jun30, t_jun30 + 100))),
            PruneDecision::MaybeMatch
        );
        assert_eq!(
            f_during_closed.prune_with(&|_| Some(mk_summary(t_jun30 + 1, t_jun30 + 100))),
            PruneDecision::DefiniteSkip
        );
        let f_not_during = Cql2Filter::parse(
            "NOT T_DURING(dt, INTERVAL('2024-06-01T00:00:00Z', '2024-06-30T23:59:59Z'))",
            None,
        )
        .unwrap();
        assert_eq!(
            f_not_during.prune_with(&|_| Some(mk_summary(t_jun1, t_jun30))),
            PruneDecision::DefiniteSkip
        );

        // Full Allen relation duality and boundary checks across all 15 temporal operators.
        let eval_op = |op: &str, a: &str, b: &str| {
            Cql2Filter::parse(&format!("{op}({a}, {b})"), None)
                .unwrap()
                .eval_row(&|_| None)
        };
        let i_base = "INTERVAL('2024-06-10T00:00:00Z', '2024-06-20T00:00:00Z')";
        let i_before = "INTERVAL('2024-06-01T00:00:00Z', '2024-06-09T00:00:00Z')";
        let i_meets = "INTERVAL('2024-06-01T00:00:00Z', '2024-06-10T00:00:00Z')";
        let i_starts = "INTERVAL('2024-06-10T00:00:00Z', '2024-06-15T00:00:00Z')";
        let i_finishes = "INTERVAL('2024-06-15T00:00:00Z', '2024-06-20T00:00:00Z')";
        let i_overlaps = "INTERVAL('2024-06-05T00:00:00Z', '2024-06-15T00:00:00Z')";

        // Exact duality pairs: op(a, b) == dual(b, a)
        assert!(eval_op("T_BEFORE", i_before, i_base));
        assert!(eval_op("T_AFTER", i_base, i_before));
        assert!(!eval_op("T_BEFORE", i_meets, i_base));
        assert!(!eval_op("T_AFTER", i_base, i_meets));

        assert!(eval_op("T_MEETS", i_meets, i_base));
        assert!(eval_op("T_METBY", i_base, i_meets));
        assert!(!eval_op("T_MEETS", i_before, i_base));

        assert!(eval_op("T_STARTS", i_starts, i_base));
        assert!(eval_op("T_STARTEDBY", i_base, i_starts));
        assert!(!eval_op("T_STARTS", i_base, i_base));
        assert!(!eval_op("T_STARTEDBY", i_base, i_base));

        assert!(eval_op("T_FINISHES", i_finishes, i_base));
        assert!(eval_op("T_FINISHEDBY", i_base, i_finishes));
        assert!(!eval_op("T_FINISHES", i_base, i_base));
        assert!(!eval_op("T_FINISHEDBY", i_base, i_base));

        assert!(eval_op("T_OVERLAPS", i_overlaps, i_base));
        assert!(eval_op("T_OVERLAPPEDBY", i_base, i_overlaps));
        assert!(!eval_op("T_OVERLAPS", i_meets, i_base));
        assert!(!eval_op("T_OVERLAPS", i_starts, i_base));
        assert!(!eval_op("T_OVERLAPS", i_finishes, i_base));

        assert!(eval_op("T_EQUALS", i_base, i_base));
        assert!(!eval_op("T_EQUALS", i_starts, i_base));

        // T_INTERSECTS and T_DISJOINT are exact complements on all pairs.
        for other in [i_before, i_meets, i_starts, i_finishes, i_overlaps, i_base] {
            let inter = eval_op("T_INTERSECTS", other, i_base);
            let disj = eval_op("T_DISJOINT", other, i_base);
            assert_ne!(inter, disj, "T_INTERSECTS vs T_DISJOINT for {other}");
        }
        assert!(eval_op("T_DISJOINT", i_before, i_base));
        assert!(eval_op("T_INTERSECTS", i_meets, i_base));
    }

    #[test]
    fn cql2_numeric_coercion_arithmetic_and_parse_errors() {
        // Mixed int/float arithmetic and comparisons.
        let f_arith = Cql2Filter::parse("a + b * 2 - 1 = 10", None).unwrap();
        assert!(f_arith.eval_row(&|p| match p {
            "a" => Some(RowValue::Int(3)),
            "b" => Some(RowValue::Int(4)),
            _ => None,
        }));
        assert!(f_arith.eval_row(&|p| match p {
            "a" => Some(RowValue::Float(3.0)),
            "b" => Some(RowValue::Int(4)),
            _ => None,
        }));

        // Integer `div`, `%`, `/`, `^`, and division-by-zero returning Unknown (false).
        let f_div = Cql2Filter::parse("a div b = 3", None).unwrap();
        assert!(f_div.eval_row(&|p| match p {
            "a" => Some(RowValue::Int(10)),
            "b" => Some(RowValue::Int(3)),
            _ => None,
        }));
        assert!(!f_div.eval_row(&|p| match p {
            "a" => Some(RowValue::Int(10)),
            "b" => Some(RowValue::Int(0)),
            _ => None,
        }));

        let f_mod = Cql2Filter::parse("a % b = 1", None).unwrap();
        assert!(f_mod.eval_row(&|p| match p {
            "a" => Some(RowValue::Int(10)),
            "b" => Some(RowValue::Int(3)),
            _ => None,
        }));
        assert!(!f_mod.eval_row(&|p| match p {
            "a" => Some(RowValue::Int(10)),
            "b" => Some(RowValue::Int(0)),
            _ => None,
        }));

        let f_fdiv = Cql2Filter::parse("a / b = 2.5", None).unwrap();
        assert!(f_fdiv.eval_row(&|p| match p {
            "a" => Some(RowValue::Int(5)),
            "b" => Some(RowValue::Int(2)),
            _ => None,
        }));
        // Division by zero yields unknown (not +Inf), so even `> 0` and `<> 2.5` evaluate false.
        let f_fdiv_gt = Cql2Filter::parse("a / b > 0", None).unwrap();
        let f_fdiv_ne = Cql2Filter::parse("a / b <> 2.5", None).unwrap();
        let div_zero_row = |p: &str| match p {
            "a" => Some(RowValue::Float(5.0)),
            "b" => Some(RowValue::Float(0.0)),
            _ => None,
        };
        assert!(!f_fdiv_gt.eval_row(&div_zero_row));
        assert!(!f_fdiv_ne.eval_row(&div_zero_row));

        let f_pow = Cql2Filter::parse("a ^ 3 = 8", None).unwrap();
        assert!(f_pow.eval_row(&|_| Some(RowValue::Int(2))));

        // NaN / Inf row values never match comparisons (even predicates that would be true under plain IEEE).
        let f_gt = Cql2Filter::parse("x > 100", None).unwrap();
        let f_ne = Cql2Filter::parse("x <> 1", None).unwrap();
        assert!(!f_gt.eval_row(&|_| Some(RowValue::Float(f64::INFINITY))));
        assert!(!f_ne.eval_row(&|_| Some(RowValue::Float(f64::NAN))));
        assert!(!f_ne.eval_row(&|_| Some(RowValue::Float(f64::INFINITY))));

        // Flipped literal-on-left comparison in both eval_row and prune_with.
        let f_flipped = Cql2Filter::parse("10 < eo:cloud_cover", None).unwrap();
        assert!(f_flipped.eval_row(&|_| Some(RowValue::Float(15.0))));
        assert!(!f_flipped.eval_row(&|_| Some(RowValue::Float(10.0))));
        assert_eq!(
            f_flipped.prune_with(&|_| Some(ColumnStatSummary {
                bound: Some(PropertyBound::Float(0.0, 10.0)),
                null_count: Some(0),
                num_rows: Some(5),
            })),
            PruneDecision::DefiniteSkip
        );
        assert_eq!(
            f_flipped.prune_with(&|_| Some(ColumnStatSummary {
                bound: Some(PropertyBound::Float(5.0, 20.0)),
                null_count: Some(0),
                num_rows: Some(5),
            })),
            PruneDecision::MaybeMatch
        );

        // Parse error paths: unsupported filter-lang, malformed JSON, auto-detected JSON error.
        assert!(matches!(
            Cql2Filter::parse("a = 1", Some("sql")),
            Err(CatalogError::BadRequest(_))
        ));
        assert!(matches!(
            Cql2Filter::parse("{not valid json", Some("cql2-json")),
            Err(CatalogError::InvalidCql2(_))
        ));
        assert!(matches!(
            Cql2Filter::parse("{not valid json", None),
            Err(CatalogError::InvalidCql2(_))
        ));
        // Auto-detected valid JSON when filter_lang is None.
        let auto_json = Cql2Filter::parse(
            r#"{"op":"=","args":[{"property":"platform"},"s2b"]}"#,
            None,
        )
        .unwrap();
        assert!(auto_json.eval_row(&|_| Some(RowValue::Str("s2b".into()))));

        // Timestamp scaling helper.
        assert_eq!(scale_ts_to_ns(1_000, TimeUnit::Millis), 1_000_000_000);
        assert_eq!(scale_ts_to_ns(1_000, TimeUnit::Micros), 1_000_000);
        assert_eq!(scale_ts_to_ns(1_000, TimeUnit::Nanos), 1_000);
    }
}
