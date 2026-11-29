//! OGC CQL2-Text parser, CQL2-JSON normalizer, AST evaluator, and Parquet row-group pruning.

pub mod eval;
pub mod text;

pub use eval::{
    ColumnStatSummary, Cql2Filter, PropertyBound, PruneDecision, RowValue,
    datetime_contains_instant, datetime_interval_intersects, parse_datetime_param,
    parse_rfc3339_to_utc_ns, scale_ts_to_ns, summary_from_parquet_stats,
};
pub use text::{json_to_json, to_json};

/// Whether `s` is a date, or a date and a time, as RFC 3339 writes them.
pub fn looks_like_rfc3339_datetime(s: &str) -> bool {
    let b = s.as_bytes();
    let digits = |from: usize, n: usize| {
        b.get(from..from + n)
            .is_some_and(|d| d.iter().all(u8::is_ascii_digit))
    };
    if !(digits(0, 4)
        && b.get(4) == Some(&b'-')
        && digits(5, 2)
        && b.get(7) == Some(&b'-')
        && digits(8, 2))
    {
        return false;
    }
    if b.len() == 10 {
        return true;
    }
    if !(matches!(b[10], b'T' | b't' | b' ' | b'_')
        && digits(11, 2)
        && b.get(13) == Some(&b':')
        && digits(14, 2))
    {
        return false;
    }
    let mut at = 16;
    if b.get(at) == Some(&b':') && digits(at + 1, 2) {
        at += 3;
        if b.get(at) == Some(&b'.') {
            at += 1;
            let start = at;
            while b.get(at).is_some_and(u8::is_ascii_digit) {
                at += 1;
            }
            if at == start {
                return false;
            }
        }
    }
    match &b[at..] {
        [] | [b'Z' | b'z'] => true,
        [b'+' | b'-', rest @ ..] => {
            matches!(rest, [h1, h2, b':', m1, m2] | [h1, h2, m1, m2] if [h1, h2, m1, m2].iter().all(|c| c.is_ascii_digit()))
        }
        _ => false,
    }
}
