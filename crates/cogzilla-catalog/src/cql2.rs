//! OGC CQL2-Text parser, CQL2-JSON normalizer, AST evaluator, and Parquet row-group pruning.

pub mod eval;
pub mod text;

pub use eval::{
    ColumnStatSummary, Cql2Filter, PropertyBound, PruneDecision, RowValue,
    datetime_contains_instant, datetime_interval_intersects, parse_datetime_param,
    parse_rfc3339_to_utc_ns,
};
#[cfg(feature = "parquet")]
pub use eval::{scale_ts_to_ns, summary_from_parquet_stats};
pub use text::{json_to_json, json_to_json_exact, to_json, to_json_exact};

/// Whether `s` is a valid RFC 3339 date or date-time.
pub fn looks_like_rfc3339_datetime(s: &str) -> bool {
    crate::datetime::parse_rfc3339_to_utc_ns(s).is_some()
}
