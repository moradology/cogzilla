//! Pure-Rust CQL2 evaluator for STAC-GeoParquet partition pruning, RowGroup statistics
//! pushdown, and row-level filtering (compatible with `default-features = false` builds).

use std::collections::BTreeSet;

#[cfg(feature = "parquet")]
use parqour::{
    ColumnOrder, ColumnStats, FileMetaData, LeafColumn, PhysicalType, RowGroupMetaData, TimeUnit,
};
use serde_json::Value;

use super::text as cql2_text;
use crate::CatalogError;
pub use crate::datetime::parse_rfc3339_to_utc_ns;
use crate::datetime::{DatetimeRange, NS_PER_DAY};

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
    Uint(u64),
    Float(f64),
    Str(String),
    TimestampNs(i128),
    Bbox([f64; 4]),
    /// Defined group or opaque value, usable for NULL tests.
    Present,
    /// Actual leaf entries in one scene, including explicit NULL elements.
    Repeated(Vec<RowValue>),
}

/// Compiled CQL2 predicate supporting partition/RowGroup stats pruning and exact row evaluation.
#[derive(Debug, Clone)]
pub struct Cql2Filter {
    ast: Value,
    canonical: String,
    properties: Vec<String>,
}

impl Cql2Filter {
    /// Parse a CQL2-text or CQL2-JSON filter into canonical AST form. Without a
    /// language, a leading `{` selects JSON. An explicit language always wins.
    pub fn parse(filter: &str, filter_lang: Option<&str>) -> Result<Self, CatalogError> {
        let lang = filter_lang.unwrap_or("cql2-text");
        if !matches!(lang, "cql2-text" | "cql2-json") {
            return Err(CatalogError::BadRequest(format!(
                "unsupported filter-lang '{lang}' (expected 'cql2-text' or 'cql2-json')"
            )));
        }
        let ast = if lang == "cql2-json"
            || (filter_lang.is_none() && filter.trim_start().starts_with('{'))
        {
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
    #[cfg(feature = "parquet")]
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
            let leaf = meta.leaves().get(li)?;
            let cm = rg.columns().get(li)?.meta_data()?;
            let st = cm.statistics()?;
            let order = meta.column_order(li);
            Some(summary_from_parquet_stats(leaf, order, st, rg.num_rows()))
        };
        self.prune_with(&lookup)
    }

    /// Exact row-level evaluation; returns `true` iff the predicate evaluates to `TriBool::True`.
    pub fn eval_row<F>(&self, row_lookup: &F) -> bool
    where
        F: Fn(&str) -> Option<RowValue>,
    {
        let values: Vec<_> = self.properties.iter().map(|p| row_lookup(p)).collect();
        self.eval_row_ref(&|prop| {
            let i = self
                .properties
                .binary_search_by(|p| p.as_str().cmp(prop))
                .ok()?;
            values[i].as_ref()
        })
    }

    /// Evaluate the complete predicate per entry, like side-by-side UNNEST, so
    /// even NOT and multiple references to a leaf use the same element.
    /// Empty or absent lists contribute no entries. Shorter lists are NULL padded.
    pub(crate) fn eval_row_ref<'a>(&self, lookup: &impl Fn(&str) -> Option<&'a RowValue>) -> bool {
        let entries = self
            .properties
            .iter()
            .filter_map(|p| match lookup(p)? {
                RowValue::Repeated(values) => Some(values.len()),
                _ => None,
            })
            .max()
            .unwrap_or(1);
        (0..entries).any(|i| {
            eval_node_row(&self.ast, &|prop| match lookup(prop)? {
                RowValue::Repeated(values) => values.get(i).cloned(),
                scalar => Some(scalar.clone()),
            }) == TriBool::True
        })
    }
}

/// Convert Parquet `ColumnStats` + `LeafColumn` + `ColumnOrder` into a typed [`ColumnStatSummary`].
#[cfg(feature = "parquet")]
pub fn summary_from_parquet_stats(
    leaf: &LeafColumn,
    order: ColumnOrder,
    stats: &ColumnStats,
    num_rows: u64,
) -> ColumnStatSummary {
    let bound = if leaf.is_decimal() {
        None
    } else if let Some(tu) = leaf.timestamp_unit() {
        stats.min_max_i64(leaf, order).map(|(lo, hi)| {
            PropertyBound::TimestampNs(scale_ts_to_ns(lo, tu.unit), scale_ts_to_ns(hi, tu.unit))
        })
    } else if leaf.is_date() {
        stats.min_max_i64(leaf, order).map(|(lo, hi)| {
            PropertyBound::TimestampNs((lo as i128) * NS_PER_DAY, (hi as i128) * NS_PER_DAY)
        })
    } else {
        match leaf.physical_type() {
            PhysicalType::Int32 | PhysicalType::Int64 => stats
                .min_max_i64(leaf, order)
                .map(|(lo, hi)| PropertyBound::Int(lo, hi)),
            PhysicalType::Float | PhysicalType::Double => stats
                .min_max_f64(leaf, order)
                .map(|(lo, hi)| PropertyBound::Float(lo, hi)),
            PhysicalType::Boolean => stats
                .min_max_bool(leaf, order)
                .map(|(lo, hi)| PropertyBound::Bool(lo, hi)),
            PhysicalType::ByteArray => stats
                .min_max_str(leaf, order)
                .map(|(lo, hi)| PropertyBound::StrRange(lo.to_string(), hi.to_string())),
            _ => None,
        }
    };
    ColumnStatSummary {
        bound,
        // Repeated statistics count slots (including empty-list markers), not
        // scenes. Min/max still bound every defined element, but cannot prove
        // row presence or absence of NULLs.
        null_count: if leaf.is_repeated() {
            None
        } else {
            stats.null_count().and_then(|n| i64::try_from(n).ok())
        },
        num_rows: Some(i64::try_from(num_rows).unwrap_or(i64::MAX)),
    }
}

#[inline]
#[cfg(feature = "parquet")]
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

fn parse_str_ts_interval(s: &str) -> Option<(Option<i128>, Option<i128>)> {
    let (ns, date_only) = parse_rfc3339_to_utc_ns(s)?;
    Some((
        Some(ns),
        Some(if date_only { ns + NS_PER_DAY - 1 } else { ns }),
    ))
}

fn parse_ts_or_date_obj(map: &serde_json::Map<String, Value>) -> Option<i128> {
    let raw = map
        .get("timestamp")
        .or_else(|| map.get("date"))
        .and_then(Value::as_str)?;
    parse_rfc3339_to_utc_ns(raw).map(|(ns, _)| ns)
}

fn parse_ts_or_date_literal(map: &serde_json::Map<String, Value>) -> Option<Literal> {
    if let Some(raw) = map.get("timestamp").and_then(Value::as_str) {
        return parse_rfc3339_to_utc_ns(raw).map(|(ns, _)| Literal::TimestampNs(ns));
    }
    if let Some(raw) = map.get("date").and_then(Value::as_str) {
        let (ns, _) = parse_rfc3339_to_utc_ns(raw)?;
        return Some(Literal::Interval(Some(ns), Some(ns + NS_PER_DAY - 1)));
    }
    None
}

fn parse_interval(ends: &[Value], lookup: &impl Fn(&str) -> Option<RowValue>) -> Option<Literal> {
    let side = |v: &Value, upper: bool| -> Option<Option<i128>> {
        let parse = |s: &str| {
            let (lo, hi) = parse_str_ts_interval(s)?;
            Some(if upper { hi } else { lo })
        };
        if let Some(prop) = v.get("property").and_then(Value::as_str) {
            return match lookup(prop)? {
                RowValue::TimestampNs(ns) => Some(Some(ns)),
                RowValue::Str(s) => parse(&s),
                _ => None,
            };
        }
        match v {
            Value::String(s) if s == ".." => Some(None),
            Value::String(s) => parse(s),
            Value::Object(m) => parse(m.get("timestamp").or_else(|| m.get("date"))?.as_str()?),
            _ => None,
        }
    };
    let [start, end] = ends else { return None };
    Some(Literal::Interval(side(start, false)?, side(end, true)?))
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
            if let Some(lit) = parse_ts_or_date_literal(map) {
                return Some(lit);
            }
            if let Some(ends) = map.get("interval").and_then(Value::as_array) {
                return parse_interval(ends, &|_| None);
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
        Literal::Str(s) => parse_str_ts_interval(s),
        _ => None,
    }
}

fn summary_all_null(s: &ColumnStatSummary) -> bool {
    // Partition summaries can also contain leaf counts, without a schema.
    // A non-null range contradicts an all-null inference from those counts.
    s.bound.is_none()
        && matches!((s.null_count, s.num_rows), (Some(nc), Some(nr)) if nr > 0 && nc == nr)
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
        "between" if args.len() == 3 => eval_cmp_bounds(">=", &args[0], &args[1], lookup)
            .and(eval_cmp_bounds("<=", &args[0], &args[2], lookup)),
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
        | "t_disjoint"
            if args.len() == 2 =>
        {
            eval_temporal_bounds(op, &args[0], &args[1], lookup)
        }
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
            let (Some(min_vs_c), Some(max_vs_c)) = (cmp_f64_i128(bmin, *c), cmp_f64_i128(bmax, *c))
            else {
                return TriBool::Unknown;
            };
            interval_cmp_asym(op, min_vs_c, max_vs_c, bmin == bmax, no_nulls)
        }
        (PropertyBound::Int(bmin, bmax), Literal::Int(c)) => {
            interval_cmp_ord(op, i128::from(bmin), i128::from(bmax), *c, no_nulls)
        }
        (PropertyBound::Int(bmin, bmax), Literal::Float(c)) => {
            let (Some(min_vs_c), Some(max_vs_c)) = (
                cmp_i128_f64(i128::from(bmin), *c),
                cmp_i128_f64(i128::from(bmax), *c),
            ) else {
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
        // Do not prune temporal comparisons over StrRange: lexical order of RFC3339 strings
        // does not match chronological order (e.g. "00Z" > "00.500Z" and mixed offsets).
        _ => TriBool::Unknown,
    }
}

#[inline]
fn cmp_op_matches(op: &str, ord: std::cmp::Ordering) -> Option<bool> {
    use std::cmp::Ordering::{Equal, Greater, Less};
    Some(match op {
        "=" => ord == Equal,
        "<>" => ord != Equal,
        "<" => ord == Less,
        "<=" => ord != Greater,
        ">" => ord == Greater,
        ">=" => ord != Less,
        _ => return None,
    })
}

fn eval_str_values_cmp(op: &str, vals: &[String], c: &str, no_nulls: bool) -> TriBool {
    if vals.is_empty() {
        return TriBool::Unknown;
    }
    let mut any_true = false;
    let mut all_true = true;
    for v in vals {
        let Some(hit) = cmp_op_matches(op, v.as_str().cmp(c)) else {
            return TriBool::Unknown;
        };
        any_true |= hit;
        all_true &= hit;
    }
    tri_from_bounds(!any_true, all_true, no_nulls)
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
    let (Some(min_vs_c), Some(max_vs_c)) = (cmp_finite_f64(bmin, c), cmp_finite_f64(bmax, c))
    else {
        return TriBool::Unknown;
    };
    interval_cmp_asym(op, min_vs_c, max_vs_c, bmin == bmax, no_nulls)
}

fn interval_cmp_ord<T: Ord + Copy>(op: &str, bmin: T, bmax: T, c: T, no_nulls: bool) -> TriBool {
    interval_cmp_asym(op, bmin.cmp(&c), bmax.cmp(&c), bmin == bmax, no_nulls)
}

#[inline]
fn tri_from_bounds(def_false: bool, def_true: bool, no_nulls: bool) -> TriBool {
    if def_false {
        TriBool::False
    } else if no_nulls && def_true {
        TriBool::True
    } else {
        TriBool::Unknown
    }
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
        "=" => tri_from_bounds(
            min_vs_c == Greater || max_vs_c == Less,
            single_point && min_vs_c == Equal,
            no_nulls,
        ),
        "<>" => {
            if !no_nulls {
                TriBool::Unknown
            } else if single_point && min_vs_c == Equal {
                TriBool::False
            } else if min_vs_c == Greater || max_vs_c == Less {
                TriBool::True
            } else {
                TriBool::Unknown
            }
        }
        "<" => tri_from_bounds(min_vs_c != Less, max_vs_c == Less, no_nulls),
        "<=" => tri_from_bounds(min_vs_c == Greater, max_vs_c != Greater, no_nulls),
        ">" => tri_from_bounds(max_vs_c != Greater, min_vs_c == Greater, no_nulls),
        ">=" => tri_from_bounds(max_vs_c == Less, min_vs_c != Less, no_nulls),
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
    // Only prune typed TimestampNs bounds; lexical StrRange min/max does not preserve
    // chronological order (e.g. "00Z" > "00.500Z" or mixed offsets).
    let (bmin, bmax) = match bound {
        PropertyBound::TimestampNs(lo, hi) => (lo, hi),
        _ => return TriBool::Unknown,
    };

    match op {
        "t_after" => t1.map_or(TriBool::False, |hi| {
            tri_from_bounds(bmax <= hi, bmin > hi, no_nulls)
        }),
        "t_before" => t0.map_or(TriBool::False, |lo| {
            tri_from_bounds(bmin >= lo, bmax < lo, no_nulls)
        }),
        "t_during" | "t_intersects" => tri_from_bounds(
            t0.is_some_and(|lo| bmax < lo) || t1.is_some_and(|hi| bmin > hi),
            t0.is_none_or(|lo| bmin >= lo) && t1.is_none_or(|hi| bmax <= hi),
            no_nulls,
        ),
        "t_disjoint" => tri_from_bounds(
            t0.is_none_or(|lo| bmin >= lo) && t1.is_none_or(|hi| bmax <= hi),
            t0.is_some_and(|lo| bmax < lo) || t1.is_some_and(|hi| bmin > hi),
            no_nulls,
        ),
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
    Present,
}

impl From<RowValue> for EvalValue {
    fn from(v: RowValue) -> Self {
        match v {
            RowValue::Null => Self::Null,
            RowValue::Bool(b) => Self::Bool(b),
            RowValue::Int(i) => Self::Int(i128::from(i)),
            RowValue::Uint(i) => Self::Int(i128::from(i)),
            RowValue::Float(f) => Self::Float(f),
            RowValue::Str(s) => Self::Str(s),
            RowValue::TimestampNs(ns) => Self::TimestampNs(ns),
            RowValue::Bbox(bb) => Self::Bbox(bb),
            RowValue::Present | RowValue::Repeated(_) => Self::Present,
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
            let (Some(lv), Some(rv)) = (
                eval_expr_row(&args[0], lookup),
                eval_expr_row(&args[1], lookup),
            ) else {
                return TriBool::Unknown;
            };
            if matches!(lv, EvalValue::Null) || matches!(rv, EvalValue::Null) {
                return TriBool::Unknown;
            }
            compare_eval_values(op, &lv, &rv)
        }
        "between" if args.len() == 3 => {
            let Some(x) = eval_expr_row(&args[0], lookup) else {
                return TriBool::Unknown;
            };
            // A NULL bound makes just that comparison unknown. The other
            // comparison can still be false, making NOT BETWEEN true.
            let compare = |op, bound| {
                eval_expr_row(bound, lookup)
                    .map_or(TriBool::Unknown, |v| compare_eval_values(op, &x, &v))
            };
            compare(">=", &args[1]).and(compare("<=", &args[2]))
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
            if matched {
                TriBool::True
            } else {
                TriBool::False
            }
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
            if let Some(ns) = parse_ts_or_date_obj(obj) {
                return Some(EvalValue::TimestampNs(ns));
            }
            if let Some(op) = obj.get("op").and_then(Value::as_str)
                && let Some(args) = obj.get("args").and_then(Value::as_array)
            {
                if matches!(op, "+" | "-" | "*" | "/" | "%" | "^" | "div") && args.len() == 2 {
                    let lv = eval_expr_row(&args[0], lookup)?;
                    let rv = eval_expr_row(&args[1], lookup)?;
                    if let (EvalValue::Int(a), EvalValue::Int(b)) = (&lv, &rv) {
                        if matches!(op, "%" | "div") && *b == 0 {
                            return None;
                        }
                        let int_res = match op {
                            "+" => a.checked_add(*b),
                            "-" => a.checked_sub(*b),
                            "*" => a.checked_mul(*b),
                            "%" => a.checked_rem(*b),
                            "div" => a.checked_div(*b),
                            _ => None,
                        };
                        if let Some(v) = int_res {
                            return Some(EvalValue::Int(v));
                        }
                    }
                    let (a, b) = (eval_as_f64(&lv)?, eval_as_f64(&rv)?);
                    if matches!(op, "/" | "%" | "div") && b == 0.0 {
                        return None;
                    }
                    let out = match op {
                        "+" => a + b,
                        "-" => a - b,
                        "*" => a * b,
                        "/" => a / b,
                        "%" => a % b,
                        "div" => (a / b).trunc(),
                        "^" => a.powf(b),
                        _ => return None,
                    };
                    return out.is_finite().then_some(EvalValue::Float(out));
                }
                if matches!(op, "casei" | "accenti") && args.len() == 1 {
                    return match eval_expr_row(&args[0], lookup)? {
                        EvalValue::Str(s) => Some(EvalValue::Str(if op == "casei" {
                            s.to_lowercase()
                        } else {
                            fold_accents(&s)
                        })),
                        EvalValue::Null => Some(EvalValue::Null),
                        _ => None,
                    };
                }
                // The remaining supported operators are predicates, including those
                // used as operands of IS NULL.
                return Some(match eval_node_row(node, lookup) {
                    TriBool::True => EvalValue::Bool(true),
                    TriBool::False => EvalValue::Bool(false),
                    TriBool::Unknown => EvalValue::Null,
                });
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
    let Some(hit) = ord.and_then(|o| cmp_op_matches(op, o)) else {
        return TriBool::Unknown;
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
        if let Some(ends) = v.get("interval").and_then(Value::as_array) {
            return literal_to_ts_interval(&parse_interval(ends, lookup)?);
        }
        if let Some(lit) = parse_literal(v) {
            return literal_to_ts_interval(&lit);
        }
        match eval_expr_row(v, lookup)? {
            EvalValue::TimestampNs(ns) => Some((Some(ns), Some(ns))),
            EvalValue::Str(s) => parse_str_ts_interval(&s),
            _ => None,
        }
    };
    let (Some((a0, a1)), Some((b0, b1))) = (parse_arg(left), parse_arg(right)) else {
        return TriBool::Unknown;
    };
    #[derive(PartialEq, Eq, PartialOrd, Ord)]
    enum Endpoint {
        Past,
        At(i128),
        Future,
    }
    let (a0, a1) = (
        a0.map_or(Endpoint::Past, Endpoint::At),
        a1.map_or(Endpoint::Future, Endpoint::At),
    );
    let (b0, b1) = (
        b0.map_or(Endpoint::Past, Endpoint::At),
        b1.map_or(Endpoint::Future, Endpoint::At),
    );
    let matched = match op {
        "t_after" => a0 > b1,
        "t_before" => a1 < b0,
        "t_during" => b0 <= a0 && a1 <= b1,
        "t_contains" => a0 <= b0 && b1 <= a1,
        "t_intersects" => a1 >= b0 && a0 <= b1,
        "t_disjoint" => a1 < b0 || a0 > b1,
        "t_equals" => a0 == b0 && a1 == b1,
        "t_meets" => a1 == b0,
        "t_metBy" => a0 == b1,
        "t_starts" => a0 == b0 && a1 < b1,
        "t_startedBy" => a0 == b0 && a1 > b1,
        "t_finishes" => a1 == b1 && a0 > b0,
        "t_finishedBy" => a1 == b1 && a0 < b0,
        "t_overlaps" => a0 < b0 && b0 < a1 && a1 < b1,
        "t_overlappedBy" => b0 < a0 && a0 < b1 && b1 < a1,
        _ => return TriBool::Unknown,
    };
    if matched {
        TriBool::True
    } else {
        TriBool::False
    }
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
        'Ạ' | 'Ả' | 'Ấ' | 'Ầ' | 'Ẩ' | 'Ẫ' | 'Ậ' | 'Ắ' | 'Ằ' | 'Ẳ' | 'Ẵ' | 'Ặ' => {
            'A'
        }
        'ạ' | 'ả' | 'ấ' | 'ầ' | 'ẩ' | 'ẫ' | 'ậ' | 'ắ' | 'ằ' | 'ẳ' | 'ẵ' | 'ặ' => {
            'a'
        }
        'Ẹ' | 'Ẻ' | 'Ẽ' | 'Ế' | 'Ề' | 'Ể' | 'Ễ' | 'Ệ' => 'E',
        'ẹ' | 'ẻ' | 'ẽ' | 'ế' | 'ề' | 'ể' | 'ễ' | 'ệ' => 'e',
        'Ỉ' | 'Ị' => 'I',
        'ỉ' | 'ị' => 'i',
        'Ọ' | 'Ỏ' | 'Ố' | 'Ồ' | 'Ổ' | 'Ỗ' | 'Ộ' | 'Ớ' | 'Ờ' | 'Ở' | 'Ỡ' | 'Ợ' => {
            'O'
        }
        'ọ' | 'ỏ' | 'ố' | 'ồ' | 'ổ' | 'ỗ' | 'ộ' | 'ớ' | 'ờ' | 'ở' | 'ỡ' | 'ợ' => {
            'o'
        }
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
mod tests;
