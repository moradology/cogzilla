use std::collections::{BTreeMap, HashMap};

use cogzilla_parquet::{DecodedColumn, FileMetaData, PhysicalType, TypedValues};
use serde_json::Value;

use crate::CatalogError;
use crate::catalog::DEFAULT_SCENE_ASSET_PRIORITY as DEFAULT_ASSET_PRIORITY;
use crate::cql2::{RowValue, scale_ts_to_ns};
use crate::datetime::{DatetimeRange, NS_PER_DAY};

#[derive(Debug, Clone)]
pub(super) enum AssetSchema {
    Map {
        key_leaf: usize,
        href_leaf: usize,
    },
    StructHrefs(Vec<(String, usize)>),
    JsonString(usize),
    DirectHref(usize),
    None,
}

pub(super) fn parse_bbox4_ordered(v: &Value) -> Option<[f64; 4]> {
    crate::catalog::parse_bbox4(v).filter(|coords| coords[0] <= coords[2] && coords[1] <= coords[3])
}

pub(super) fn detect_asset_schema(meta: &FileMetaData) -> Result<AssetSchema, CatalogError> {
    // 1) Parquet MAP<STRING, STRUCT<href: STRING, ...>>
    if let (Some(kl), Some(hl)) = (
        meta.leaf_by_path(&["assets", "key_value", "key"])
            .or_else(|| meta.leaf_by_path(&["assets", "map", "key"])),
        meta.leaf_by_path(&["assets", "key_value", "value", "href"])
            .or_else(|| meta.leaf_by_path(&["assets", "map", "value", "href"])),
    ) {
        return Ok(AssetSchema::Map {
            key_leaf: kl.leaf_index,
            href_leaf: hl.leaf_index,
        });
    }

    // 2) STRUCT<asset_name: STRUCT<href: STRING>> (discover ALL asset leaves at open time!)
    let mut struct_hrefs: Vec<(String, usize)> = Vec::new();
    for leaf in &meta.leaves {
        if leaf.path.len() == 3 && leaf.path[0] == "assets" && leaf.path[2] == "href" {
            struct_hrefs.push((leaf.path[1].clone(), leaf.leaf_index));
        }
    }
    if !struct_hrefs.is_empty() {
        let mut ordered = Vec::with_capacity(struct_hrefs.len());
        for p in DEFAULT_ASSET_PRIORITY {
            if let Some((n, li)) = struct_hrefs.iter().find(|(n, _)| n == p) {
                ordered.push((n.clone(), *li));
            }
        }
        for (n, li) in struct_hrefs {
            if !ordered.iter().any(|(on, _)| on == &n) {
                ordered.push((n, li));
            }
        }
        return Ok(AssetSchema::StructHrefs(ordered));
    }

    // 3) JSON string 'assets' column
    if let Some(jl) = meta.leaf_by_path(&["assets"])
        && jl.physical_type == PhysicalType::ByteArray
    {
        return Ok(AssetSchema::JsonString(jl.leaf_index));
    }

    // 4) Direct 'href' / 'url' column
    if let Some(dl) = meta
        .leaf_by_path(&["href"])
        .or_else(|| meta.leaf_by_path(&["url"]))
        && dl.physical_type == PhysicalType::ByteArray
    {
        return Ok(AssetSchema::DirectHref(dl.leaf_index));
    }

    Err(CatalogError::BadRequest(
        "GeoParquet schema has no recognizable 'assets' (MAP, STRUCT, JSON) or 'href'/'url' column"
            .into(),
    ))
}

pub(super) fn decode_datetime_intervals_column(
    dc: DecodedColumn,
    leaf: &cogzilla_parquet::LeafColumn,
    n_rows: usize,
) -> Result<Vec<Option<(i128, i128)>>, cogzilla_parquet::ParquetError> {
    match dc.values {
        TypedValues::ByteArray(_) => {
            let strs = dc.into_flat_strings()?;
            Ok(strs
                .into_iter()
                .map(|s| s.and_then(|v| DatetimeRange::parse(&v).ok().map(DatetimeRange::inclusive_bounds)))
                .collect())
        }
        TypedValues::Int64(_) | TypedValues::Int32(_) => {
            let ints = dc.into_flat_i64()?;
            let unit_opt = leaf.timestamp_unit();
            let is_date = leaf.is_date();
            Ok(ints
                .into_iter()
                .map(|v| {
                    v.map(|n| {
                        if let Some((unit, _)) = unit_opt {
                            let ns = scale_ts_to_ns(n, unit);
                            (ns, ns)
                        } else if is_date {
                            let start = (n as i128) * NS_PER_DAY;
                            (start, start + NS_PER_DAY - 1)
                        } else {
                            // Heuristic fallback for untagged legacy epoch integers:
                            // >= 1e16 -> ns, >= 1e13 -> us, else ms.
                            let abs = n.unsigned_abs();
                            let ns = if abs >= 10_000_000_000_000_000 {
                                n as i128
                            } else if abs >= 10_000_000_000_000 {
                                (n as i128) * 1_000
                            } else {
                                (n as i128) * 1_000_000
                            };
                            (ns, ns)
                        }
                    })
                })
                .collect())
        }
        _ => Ok(vec![None; n_rows]),
    }
}

fn map_def_values<T>(
    dc: &DecodedColumn,
    vals: &[T],
    out: &mut Vec<RowValue>,
    leaf: &cogzilla_parquet::LeafColumn,
    mut map: impl FnMut(&T) -> RowValue,
) -> Result<(), cogzilla_parquet::ParquetError> {
    let mut vi = 0usize;
    for &d in &dc.def_levels {
        if d == dc.max_def_level {
            let v = vals.get(vi).ok_or_else(|| {
                cogzilla_parquet::ParquetError::Format(format!(
                    "corrupt Parquet column {:?}: fewer non-null values than definition levels",
                    leaf.path.join(".")
                ))
            })?;
            vi += 1;
            out.push(map(v));
        } else {
            out.push(RowValue::Null);
        }
    }
    Ok(())
}

pub(super) fn is_datetime_string_leaf(leaf: &cogzilla_parquet::LeafColumn) -> bool {
    leaf.physical_type == PhysicalType::ByteArray
        && leaf.path.last().is_some_and(|name| name == "datetime" || name == "timestamp")
}

/// Convert a decoded Parquet column into `n_rows` CQL2 [`RowValue`]s with bounds-checked
/// definition-level alignment. When `parse_dt_strings` is `true`, UTF-8 byte-array columns
/// named `datetime` or `timestamp` are parsed as RFC 3339 [`RowValue::TimestampNs`].
pub fn decoded_column_to_row_values_with_dt(
    dc: &DecodedColumn,
    leaf: &cogzilla_parquet::LeafColumn,
    n_rows: usize,
    parse_dt_strings: bool,
) -> Result<Vec<RowValue>, cogzilla_parquet::ParquetError> {
    if leaf.is_decimal() {
        return Err(cogzilla_parquet::ParquetError::Unsupported(format!(
            "CQL2 DECIMAL operand {:?}",
            leaf.path.join(".")
        )));
    }
    let cap = n_rows.max(dc.def_levels.len());
    let mut out = Vec::new();
    out.try_reserve_exact(cap).map_err(|_| {
        cogzilla_parquet::ParquetError::Format(format!(
            "cannot allocate {cap} row values for column {:?}",
            leaf.path.join(".")
        ))
    })?;
    match &dc.values {
        TypedValues::Boolean(vals) => map_def_values(dc, vals, &mut out, leaf, |&b| RowValue::Bool(b))?,
        TypedValues::Int32(vals) => {
            let (is_date, is_unsigned) = (leaf.is_date(), leaf.is_unsigned_int());
            map_def_values(dc, vals, &mut out, leaf, |&raw| {
                let v = if is_unsigned { i64::from(raw as u32) } else { i64::from(raw) };
                if is_date { RowValue::TimestampNs(i128::from(v) * NS_PER_DAY) } else { RowValue::Int(v) }
            })?;
        }
        TypedValues::Int64(vals) => {
            let ts_unit = leaf.timestamp_unit();
            map_def_values(dc, vals, &mut out, leaf, |&v| {
                if let Some((unit, _)) = ts_unit {
                    RowValue::TimestampNs(scale_ts_to_ns(v, unit))
                } else if leaf.is_unsigned_int() {
                    RowValue::Uint(v as u64)
                } else {
                    RowValue::Int(v)
                }
            })?;
        }
        TypedValues::Float(vals) => map_def_values(dc, vals, &mut out, leaf, |&v| RowValue::Float(f64::from(v)))?,
        TypedValues::Double(vals) => map_def_values(dc, vals, &mut out, leaf, |&v| RowValue::Float(v))?,
        TypedValues::ByteArray(vals) => {
            let is_dt_col = parse_dt_strings && is_datetime_string_leaf(leaf);
            map_def_values(dc, vals, &mut out, leaf, |raw| {
                let s = if parse_dt_strings {
                    String::from_utf8_lossy(raw).into_owned()
                } else {
                    std::str::from_utf8(raw).map(str::to_string).unwrap_or_default()
                };
                if is_dt_col
                    && let Some((ns, _)) = crate::datetime::parse_rfc3339_to_utc_ns(&s)
                {
                    RowValue::TimestampNs(ns)
                } else {
                    RowValue::Str(s)
                }
            })?;
        }
    }
    out.resize(out.len().max(n_rows), RowValue::Null);
    Ok(out)
}

pub(super) fn decoded_column_to_row_values(
    dc: &DecodedColumn,
    leaf: &cogzilla_parquet::LeafColumn,
    n_rows: usize,
) -> Result<Vec<RowValue>, cogzilla_parquet::ParquetError> {
    decoded_column_to_row_values_with_dt(dc, leaf, n_rows, false)
}

pub(super) fn extract_row_assets(
    schema: &AssetSchema,
    projected_struct_cols: &[(String, usize)],
    cols: &mut HashMap<usize, DecodedColumn>,
    n_rows: usize,
    wanted: &[String],
) -> Result<Vec<BTreeMap<String, String>>, CatalogError> {
    let priority: Vec<&str> = if wanted.is_empty() {
        DEFAULT_ASSET_PRIORITY.to_vec()
    } else {
        wanted.iter().map(String::as_str).collect()
    };

    match schema {
        AssetSchema::Map { key_leaf, href_leaf } => {
            let Some(keys) = cols.remove(key_leaf) else {
                return Ok(vec![BTreeMap::new(); n_rows]);
            };
            // A Parquet MAP key is required, so its definition level identifies an entry.
            let entry_level = keys.max_def_level;
            let keys_by_row = keys.into_row_grouped_strings_at(n_rows, entry_level)?;
            let hrefs_by_row = match cols.remove(href_leaf) {
                Some(dc) => dc.into_row_grouped_strings_at(n_rows, entry_level)?,
                None => vec![Vec::new(); n_rows],
            };
            let mut out = vec![BTreeMap::new(); n_rows];
            for row in 0..n_rows {
                for (k_opt, h_opt) in keys_by_row[row].iter().zip(hrefs_by_row[row].iter()) {
                    if let (Some(k), Some(h)) = (k_opt, h_opt)
                        && !h.is_empty()
                    {
                        out[row].insert(k.clone(), h.clone());
                    }
                }
            }
            Ok(out)
        }
        AssetSchema::StructHrefs(_) => {
            let mut decoded: Vec<(String, Vec<Option<String>>)> =
                Vec::with_capacity(projected_struct_cols.len());
            for (name, li) in projected_struct_cols {
                let vals = match cols.remove(li) {
                    Some(dc) => dc.into_flat_strings()?,
                    None => vec![None; n_rows],
                };
                decoded.push((name.clone(), vals));
            }
            let mut out = vec![BTreeMap::new(); n_rows];
            for row in 0..n_rows {
                for (name, band_vals) in &decoded {
                    if let Some(Some(h)) = band_vals.get(row)
                        && !h.is_empty()
                    {
                        out[row].insert(name.clone(), h.clone());
                    }
                }
            }
            Ok(out)
        }
        AssetSchema::JsonString(li) => {
            let jsons = match cols.remove(li) {
                Some(dc) => dc.into_flat_strings()?,
                None => vec![None; n_rows],
            };
            let mut out = vec![BTreeMap::new(); n_rows];
            for row in 0..n_rows {
                let Some(ref raw) = jsons[row] else {
                    continue;
                };
                let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(raw) else {
                    continue;
                };
                if wanted.is_empty() {
                    for &p in &priority {
                        if let Some(h) = obj
                            .get(p)
                            .and_then(|v| v.get("href"))
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                        {
                            out[row].insert(p.to_string(), h.to_string());
                        }
                    }
                    for (k, v) in &obj {
                        if let Some(h) = v
                            .get("href")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                        {
                            out[row].entry(k.clone()).or_insert_with(|| h.to_string());
                        }
                    }
                } else {
                    for w in wanted {
                        if let Some(h) = obj
                            .get(w)
                            .and_then(|v| v.get("href"))
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                        {
                            out[row].insert(w.clone(), h.to_string());
                        }
                    }
                }
            }
            Ok(out)
        }
        AssetSchema::DirectHref(li) => {
            let vals = match cols.remove(li) {
                Some(dc) => dc.into_flat_strings()?,
                None => vec![None; n_rows],
            };
            let key = wanted
                .first()
                .cloned()
                .unwrap_or_else(|| "data".to_string());
            let mut out = vec![BTreeMap::new(); n_rows];
            for row in 0..n_rows {
                if let Some(ref h) = vals[row]
                    && !h.is_empty()
                {
                    out[row].insert(key.clone(), h.clone());
                }
            }
            Ok(out)
        }
        AssetSchema::None => Ok(vec![BTreeMap::new(); n_rows]),
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_parquet::{LeafColumn, LogicalType, TimeUnit};
    use serde_json::json;

    fn make_leaf(
        leaf_index: usize,
        path: &[&str],
        physical_type: PhysicalType,
        logical_type: Option<LogicalType>,
        converted_type: Option<i32>,
    ) -> LeafColumn {
        LeafColumn {
            leaf_index,
            path: path.iter().map(|s| (*s).to_string()).collect(),
            physical_type,
            type_length: None,
            max_def_level: 1,
            max_rep_level: 0,
            converted_type,
            logical_type,
        }
    }

    fn make_meta(leaves: Vec<LeafColumn>) -> FileMetaData {
        FileMetaData {
            version: 2,
            schema: Vec::new(),
            leaves,
            num_rows: 0,
            row_groups: Vec::new(),
            key_value_metadata: HashMap::new(),
            column_orders: Vec::new(),
        }
    }

    fn flat_strings(vals: Vec<Option<&str>>) -> DecodedColumn {
        let mut def_levels = Vec::with_capacity(vals.len());
        let mut bytes = Vec::new();
        for v in vals {
            match v {
                Some(s) => {
                    def_levels.push(1);
                    bytes.push(s.as_bytes().to_vec());
                }
                None => def_levels.push(0),
            }
        }
        DecodedColumn {
            max_def_level: 1,
            max_rep_level: 0,
            def_levels,
            rep_levels: Vec::new(),
            values: TypedValues::ByteArray(bytes),
        }
    }

    #[test]
    fn parse_bbox4_ordered_validates_shape_and_ordering() {
        assert_eq!(
            parse_bbox4_ordered(&json!([-10.5, -20.0, 15.25, 30.0])),
            Some([-10.5, -20.0, 15.25, 30.0])
        );
        // Point bbox (west == east, south == north) is allowed
        assert_eq!(
            parse_bbox4_ordered(&json!([1.0, 2.0, 1.0, 2.0])),
            Some([1.0, 2.0, 1.0, 2.0])
        );
        // Reversed X or Y rejected
        assert_eq!(parse_bbox4_ordered(&json!([10.0, 0.0, -10.0, 5.0])), None);
        assert_eq!(parse_bbox4_ordered(&json!([0.0, 10.0, 5.0, -10.0])), None);
        // Wrong arity / non-numeric / non-array rejected
        assert_eq!(parse_bbox4_ordered(&json!([0.0, 1.0, 2.0])), None);
        assert_eq!(parse_bbox4_ordered(&json!([0.0, 1.0, 2.0, 3.0, 4.0])), None);
        assert_eq!(parse_bbox4_ordered(&json!(["0", 1, 2, 3])), None);
        assert_eq!(parse_bbox4_ordered(&json!({"xmin": 0})), None);
    }

    #[test]
    fn detect_asset_schema_covers_all_variants_and_precedence() {
        // 1a) Standard MAP<STRING, STRUCT<href>> via key_value
        let meta_kv = make_meta(vec![
            make_leaf(0, &["assets", "key_value", "key"], PhysicalType::ByteArray, None, None),
            make_leaf(
                1,
                &["assets", "key_value", "value", "href"],
                PhysicalType::ByteArray,
                None,
                None,
            ),
            make_leaf(2, &["href"], PhysicalType::ByteArray, None, None),
        ]);
        match detect_asset_schema(&meta_kv).unwrap() {
            AssetSchema::Map {
                key_leaf,
                href_leaf,
            } => {
                assert_eq!(key_leaf, 0);
                assert_eq!(href_leaf, 1);
            }
            other => panic!("expected Map, got {other:?}"),
        }

        // 1b) Alternate MAP path via assets.map.{key, value.href}
        let meta_map = make_meta(vec![
            make_leaf(3, &["assets", "map", "key"], PhysicalType::ByteArray, None, None),
            make_leaf(
                4,
                &["assets", "map", "value", "href"],
                PhysicalType::ByteArray,
                None,
                None,
            ),
        ]);
        match detect_asset_schema(&meta_map).unwrap() {
            AssetSchema::Map {
                key_leaf,
                href_leaf,
            } => {
                assert_eq!(key_leaf, 3);
                assert_eq!(href_leaf, 4);
            }
            other => panic!("expected Map, got {other:?}"),
        }

        // 2) STRUCT<asset: STRUCT<href>> ordered with DEFAULT_ASSET_PRIORITY first,
        // ignoring non-href sibling leaves and deeper paths.
        let meta_struct = make_meta(vec![
            make_leaf(0, &["assets", "custom_b", "href"], PhysicalType::ByteArray, None, None),
            make_leaf(1, &["assets", "visual", "type"], PhysicalType::ByteArray, None, None),
            make_leaf(2, &["assets", "data", "href"], PhysicalType::ByteArray, None, None),
            make_leaf(3, &["assets", "visual", "href"], PhysicalType::ByteArray, None, None),
            make_leaf(4, &["assets", "custom_a", "href"], PhysicalType::ByteArray, None, None),
            make_leaf(
                5,
                &["assets", "nested", "extra", "href"],
                PhysicalType::ByteArray,
                None,
                None,
            ),
        ]);
        match detect_asset_schema(&meta_struct).unwrap() {
            AssetSchema::StructHrefs(cols) => {
                assert_eq!(
                    cols,
                    vec![
                        ("visual".to_string(), 3),
                        ("data".to_string(), 2),
                        ("custom_b".to_string(), 0),
                        ("custom_a".to_string(), 4),
                    ]
                );
            }
            other => panic!("expected StructHrefs, got {other:?}"),
        }

        // 3) JSON string 'assets' column (only when ByteArray)
        let meta_json = make_meta(vec![make_leaf(
            7,
            &["assets"],
            PhysicalType::ByteArray,
            None,
            None,
        )]);
        assert!(matches!(
            detect_asset_schema(&meta_json).unwrap(),
            AssetSchema::JsonString(7)
        ));

        // Non-ByteArray 'assets' falls through to 'url'
        let meta_url = make_meta(vec![
            make_leaf(0, &["assets"], PhysicalType::Int64, None, None),
            make_leaf(2, &["url"], PhysicalType::ByteArray, None, None),
        ]);
        assert!(matches!(
            detect_asset_schema(&meta_url).unwrap(),
            AssetSchema::DirectHref(2)
        ));

        // 'href' beats 'url'
        let meta_href = make_meta(vec![
            make_leaf(1, &["url"], PhysicalType::ByteArray, None, None),
            make_leaf(5, &["href"], PhysicalType::ByteArray, None, None),
        ]);
        assert!(matches!(
            detect_asset_schema(&meta_href).unwrap(),
            AssetSchema::DirectHref(5)
        ));

        // Missing or wrong-typed columns return BadRequest
        let meta_none = make_meta(vec![
            make_leaf(0, &["href"], PhysicalType::Int32, None, None),
            make_leaf(1, &["id"], PhysicalType::ByteArray, None, None),
        ]);
        let err = detect_asset_schema(&meta_none).unwrap_err();
        assert!(matches!(err, CatalogError::BadRequest(_)));
    }

    #[test]
    fn decode_datetime_intervals_column_strings_and_open_bounds() {
        let leaf = make_leaf(0, &["datetime"], PhysicalType::ByteArray, None, None);
        let dc = flat_strings(vec![
            Some("2024-06-15T12:00:00Z"),
            Some("2024-06-15"),
            Some("2024-06-01T00:00:00Z/2024-06-02T00:00:00Z"),
            Some("2024-06-01T00:00:00Z/.."),
            Some("../2024-06-02T00:00:00Z"),
            Some("../.."),
            Some("not-a-date"),
            None,
        ]);
        let out = decode_datetime_intervals_column(dc, &leaf, 8).unwrap();
        assert_eq!(out.len(), 8);

        // Instant
        let (t0_lo, t0_hi) = out[0].unwrap();
        assert_eq!(t0_lo, t0_hi);

        // Date-only spans a full day minus 1 ns
        let (d_lo, d_hi) = out[1].unwrap();
        assert_eq!(d_hi - d_lo, NS_PER_DAY - 1);

        // Closed interval
        let (iv_lo, iv_hi) = out[2].unwrap();
        assert_eq!(iv_hi - iv_lo, NS_PER_DAY);

        assert_eq!(out[3], Some((iv_lo, i128::MAX)));
        assert_eq!(out[4], Some((i128::MIN, iv_hi)));
        // Unbounded, invalid, and null all yield None
        assert_eq!(out[5], None);
        assert_eq!(out[6], None);
        assert_eq!(out[7], None);
    }

    #[test]
    fn decode_datetime_intervals_column_ints_dates_and_heuristics() {
        // Explicit timestamp unit (micros)
        let ts_leaf = make_leaf(
            0,
            &["datetime"],
            PhysicalType::Int64,
            Some(LogicalType::Timestamp {
                is_adjusted_to_utc: true,
                unit: TimeUnit::Micros,
            }),
            None,
        );
        let dc_ts = DecodedColumn {
            max_def_level: 1,
            max_rep_level: 0,
            def_levels: vec![1, 0, 1],
            rep_levels: Vec::new(),
            values: TypedValues::Int64(vec![1_000, -500]),
        };
        let out_ts = decode_datetime_intervals_column(dc_ts, &ts_leaf, 3).unwrap();
        assert_eq!(
            out_ts,
            vec![
                Some((1_000_000, 1_000_000)),
                None,
                Some((-500_000, -500_000)),
            ]
        );

        // Parquet DATE (Int32 days since epoch)
        let date_leaf = make_leaf(
            1,
            &["date"],
            PhysicalType::Int32,
            Some(LogicalType::Date),
            None,
        );
        let dc_date = DecodedColumn {
            max_def_level: 1,
            max_rep_level: 0,
            def_levels: vec![1, 1, 0],
            rep_levels: Vec::new(),
            values: TypedValues::Int32(vec![0, -1]),
        };
        let out_date = decode_datetime_intervals_column(dc_date, &date_leaf, 3).unwrap();
        assert_eq!(
            out_date,
            vec![
                Some((0, NS_PER_DAY - 1)),
                Some((-NS_PER_DAY, -1)),
                None,
            ]
        );

        // Untagged legacy Int64 heuristic: >= 1e16 -> ns, >= 1e13 -> us, else ms
        let untagged_leaf = make_leaf(2, &["datetime"], PhysicalType::Int64, None, None);
        let ns_val: i64 = 1_700_000_000_000_000_000;
        let us_val: i64 = 1_700_000_000_000_000;
        let ms_val: i64 = 1_700_000_000_000;
        let neg_ms_val: i64 = -1_000;
        let dc_heur = DecodedColumn {
            max_def_level: 0,
            max_rep_level: 0,
            def_levels: vec![0, 0, 0, 0],
            rep_levels: Vec::new(),
            values: TypedValues::Int64(vec![ns_val, us_val, ms_val, neg_ms_val]),
        };
        let out_heur = decode_datetime_intervals_column(dc_heur, &untagged_leaf, 4).unwrap();
        assert_eq!(
            out_heur,
            vec![
                Some((ns_val as i128, ns_val as i128)),
                Some(((us_val as i128) * 1_000, (us_val as i128) * 1_000)),
                Some(((ms_val as i128) * 1_000_000, (ms_val as i128) * 1_000_000)),
                Some(((neg_ms_val as i128) * 1_000_000, (neg_ms_val as i128) * 1_000_000)),
            ]
        );

        // Unsupported physical type yields vec![None; n_rows]
        let bool_leaf = make_leaf(3, &["flag"], PhysicalType::Boolean, None, None);
        let dc_bool = DecodedColumn {
            max_def_level: 0,
            max_rep_level: 0,
            def_levels: vec![0, 0],
            rep_levels: Vec::new(),
            values: TypedValues::Boolean(vec![true, false]),
        };
        assert_eq!(
            decode_datetime_intervals_column(dc_bool, &bool_leaf, 2).unwrap(),
            vec![None, None]
        );
    }

    #[test]
    fn decoded_column_to_row_values_covers_all_types_nulls_and_padding() {
        // Boolean + trailing padding to n_rows
        let bool_leaf = make_leaf(0, &["b"], PhysicalType::Boolean, None, None);
        let dc_bool = DecodedColumn {
            max_def_level: 1,
            max_rep_level: 0,
            def_levels: vec![1, 0, 1],
            rep_levels: Vec::new(),
            values: TypedValues::Boolean(vec![true, false]),
        };
        assert_eq!(
            decoded_column_to_row_values(&dc_bool, &bool_leaf, 5).unwrap(),
            vec![
                RowValue::Bool(true),
                RowValue::Null,
                RowValue::Bool(false),
                RowValue::Null,
                RowValue::Null,
            ]
        );

        // Int32: signed, unsigned, and date
        let i32_signed = make_leaf(1, &["i"], PhysicalType::Int32, None, None);
        let i32_unsigned = make_leaf(
            2,
            &["u"],
            PhysicalType::Int32,
            Some(LogicalType::Integer {
                bit_width: 32,
                is_signed: false,
            }),
            None,
        );
        let i32_date = make_leaf(3, &["d"], PhysicalType::Int32, Some(LogicalType::Date), None);
        let dc_i32 = DecodedColumn {
            max_def_level: 1,
            max_rep_level: 0,
            def_levels: vec![1, 0, 1],
            rep_levels: Vec::new(),
            values: TypedValues::Int32(vec![-1, 10]),
        };
        assert_eq!(
            decoded_column_to_row_values(&dc_i32, &i32_signed, 3).unwrap(),
            vec![RowValue::Int(-1), RowValue::Null, RowValue::Int(10)]
        );
        assert_eq!(
            decoded_column_to_row_values(&dc_i32, &i32_unsigned, 3).unwrap(),
            vec![
                RowValue::Int(u32::MAX as i64),
                RowValue::Null,
                RowValue::Int(10),
            ]
        );
        assert_eq!(
            decoded_column_to_row_values(&dc_i32, &i32_date, 3).unwrap(),
            vec![
                RowValue::TimestampNs(-NS_PER_DAY),
                RowValue::Null,
                RowValue::TimestampNs(10 * NS_PER_DAY),
            ]
        );

        let decimal = make_leaf(
            0,
            &["v"],
            PhysicalType::Int32,
            Some(LogicalType::Decimal { precision: 4, scale: 2 }),
            None,
        );
        let raw =
            DecodedColumn { values: TypedValues::Int32(vec![125]), def_levels: vec![1], ..dc_i32.clone() };
        let err = decoded_column_to_row_values(&raw, &decimal, 1).unwrap_err();
        assert!(matches!(err, cogzilla_parquet::ParquetError::Unsupported(msg) if msg.contains("DECIMAL")));

        let unsigned = make_leaf(
            0,
            &["v"],
            PhysicalType::Int64,
            Some(LogicalType::Integer { bit_width: 64, is_signed: false }),
            None,
        );
        let raw = DecodedColumn { values: TypedValues::Int64(vec![-1]), ..raw };
        let vals = decoded_column_to_row_values(&raw, &unsigned, 1).unwrap();
        assert_eq!(vals, [RowValue::Uint(u64::MAX)]);
        assert!(!crate::cql2::Cql2Filter::parse("v < 0", None).unwrap().eval_row(&|_| Some(vals[0].clone())));

        // Int64: plain int vs timestamp (converted_type = 9 -> Millis)
        let i64_plain = make_leaf(4, &["x"], PhysicalType::Int64, None, None);
        let i64_ts = make_leaf(5, &["ts"], PhysicalType::Int64, None, Some(9));
        let dc_i64 = DecodedColumn {
            max_def_level: 1,
            max_rep_level: 0,
            def_levels: vec![1, 0],
            rep_levels: Vec::new(),
            values: TypedValues::Int64(vec![42]),
        };
        assert_eq!(
            decoded_column_to_row_values(&dc_i64, &i64_plain, 2).unwrap(),
            vec![RowValue::Int(42), RowValue::Null]
        );
        assert_eq!(
            decoded_column_to_row_values(&dc_i64, &i64_ts, 2).unwrap(),
            vec![RowValue::TimestampNs(42_000_000), RowValue::Null]
        );

        // Float & Double
        let f_leaf = make_leaf(6, &["f"], PhysicalType::Float, None, None);
        let dc_f = DecodedColumn {
            max_def_level: 1,
            max_rep_level: 0,
            def_levels: vec![1, 0],
            rep_levels: Vec::new(),
            values: TypedValues::Float(vec![1.5]),
        };
        assert_eq!(
            decoded_column_to_row_values(&dc_f, &f_leaf, 2).unwrap(),
            vec![RowValue::Float(1.5), RowValue::Null]
        );

        let d_leaf = make_leaf(7, &["d"], PhysicalType::Double, None, None);
        let dc_d = DecodedColumn {
            max_def_level: 1,
            max_rep_level: 0,
            def_levels: vec![0, 1],
            rep_levels: Vec::new(),
            values: TypedValues::Double(vec![-3.25]),
        };
        assert_eq!(
            decoded_column_to_row_values(&dc_d, &d_leaf, 2).unwrap(),
            vec![RowValue::Null, RowValue::Float(-3.25)]
        );

        // ByteArray: valid UTF-8, invalid UTF-8 falls back to empty string, null -> Null
        let s_leaf = make_leaf(8, &["s"], PhysicalType::ByteArray, None, None);
        let dc_s = DecodedColumn {
            max_def_level: 1,
            max_rep_level: 0,
            def_levels: vec![1, 1, 0],
            rep_levels: Vec::new(),
            values: TypedValues::ByteArray(vec![b"hello".to_vec(), vec![0xff, 0xfe]]),
        };
        assert_eq!(
            decoded_column_to_row_values(&dc_s, &s_leaf, 3).unwrap(),
            vec![
                RowValue::Str("hello".into()),
                RowValue::Str(String::new()),
                RowValue::Null,
            ]
        );
    }

    #[test]
    fn null_map_value_preserves_the_following_href_key() {
        let keys = DecodedColumn {
            max_def_level: 2,
            max_rep_level: 1,
            def_levels: vec![2, 2],
            rep_levels: vec![0, 1],
            values: TypedValues::ByteArray(vec![b"red".to_vec(), b"nir".to_vec()]),
        };
        let hrefs = DecodedColumn {
            max_def_level: 4,
            def_levels: vec![2, 4],
            values: TypedValues::ByteArray(vec![b"nir.tif".to_vec()]),
            ..keys.clone()
        };
        let mut cols = HashMap::from([(0, keys), (1, hrefs)]);
        let rows =
            extract_row_assets(&AssetSchema::Map { key_leaf: 0, href_leaf: 1 }, &[], &mut cols, 1, &[])
                .unwrap();
        assert_eq!(rows, [BTreeMap::from([("nir".into(), "nir.tif".into())])]);
    }

    #[test]
    fn extract_row_assets_map_struct_json_and_direct_href() {
        // 1) Map schema with 3 rows: row 0 has 2 assets (one empty href skipped), row 1 empty, row 2 has 1 asset
        let key_col = DecodedColumn {
            max_def_level: 2,
            max_rep_level: 1,
            def_levels: vec![2, 2, 0, 2],
            rep_levels: vec![0, 1, 0, 0],
            values: TypedValues::ByteArray(vec![
                b"visual".to_vec(),
                b"empty".to_vec(),
                b"nir".to_vec(),
            ]),
        };
        let href_col = DecodedColumn {
            max_def_level: 3,
            max_rep_level: 1,
            def_levels: vec![3, 3, 0, 3],
            rep_levels: vec![0, 1, 0, 0],
            values: TypedValues::ByteArray(vec![
                b"s3://b/v.tif".to_vec(),
                b"".to_vec(),
                b"s3://b/n.tif".to_vec(),
            ]),
        };
        let mut map_cols = HashMap::from([(0usize, key_col), (1usize, href_col)]);
        let map_assets = extract_row_assets(
            &AssetSchema::Map {
                key_leaf: 0,
                href_leaf: 1,
            },
            &[],
            &mut map_cols,
            3,
            &[],
        )
        .unwrap();
        assert_eq!(map_assets.len(), 3);
        assert_eq!(
            map_assets[0],
            BTreeMap::from([("visual".into(), "s3://b/v.tif".into())])
        );
        assert!(map_assets[1].is_empty());
        assert_eq!(
            map_assets[2],
            BTreeMap::from([("nir".into(), "s3://b/n.tif".into())])
        );

        // 2) StructHrefs schema with nulls, empty href, and a missing projected column
        let projected = vec![
            ("visual".to_string(), 10usize),
            ("red".to_string(), 11usize),
            ("missing".to_string(), 12usize),
        ];
        let mut struct_cols = HashMap::from([
            (10, flat_strings(vec![Some("s3://b/v0.tif"), Some("")])),
            (11, flat_strings(vec![None, Some("s3://b/r1.tif")])),
        ]);
        let struct_assets = extract_row_assets(
            &AssetSchema::StructHrefs(projected.clone()),
            &projected,
            &mut struct_cols,
            2,
            &[],
        )
        .unwrap();
        assert_eq!(
            struct_assets[0],
            BTreeMap::from([("visual".into(), "s3://b/v0.tif".into())])
        );
        assert_eq!(
            struct_assets[1],
            BTreeMap::from([("red".into(), "s3://b/r1.tif".into())])
        );

        // 3a) JsonString schema with wanted=[] extracts all valid non-empty hrefs
        let row0_json = r#"{"visual":{"href":"s3://b/v.tif"},"extra":{"href":"s3://b/e.tif"},"blank":{"href":""}}"#;
        let mut json_cols = HashMap::from([(
            20usize,
            flat_strings(vec![Some(row0_json), Some("not-json"), Some("[1,2]"), None]),
        )]);
        let json_all = extract_row_assets(&AssetSchema::JsonString(20), &[], &mut json_cols, 4, &[])
            .unwrap();
        assert_eq!(
            json_all[0],
            BTreeMap::from([
                ("extra".into(), "s3://b/e.tif".into()),
                ("visual".into(), "s3://b/v.tif".into()),
            ])
        );
        assert!(json_all[1].is_empty());
        assert!(json_all[2].is_empty());
        assert!(json_all[3].is_empty());

        // 3b) JsonString schema with explicit wanted filters to requested keys only
        let mut json_cols_w = HashMap::from([(20usize, flat_strings(vec![Some(row0_json)]))]);
        let json_filtered = extract_row_assets(
            &AssetSchema::JsonString(20),
            &[],
            &mut json_cols_w,
            1,
            &["extra".to_string(), "absent".to_string()],
        )
        .unwrap();
        assert_eq!(
            json_filtered[0],
            BTreeMap::from([("extra".into(), "s3://b/e.tif".into())])
        );

        // 4) DirectHref schema: default key "data", or wanted[0] when provided
        let mut direct_cols = HashMap::from([(
            30usize,
            flat_strings(vec![Some("s3://b/scene.tif"), Some(""), None]),
        )]);
        let direct_default =
            extract_row_assets(&AssetSchema::DirectHref(30), &[], &mut direct_cols, 3, &[])
                .unwrap();
        assert_eq!(
            direct_default[0],
            BTreeMap::from([("data".into(), "s3://b/scene.tif".into())])
        );
        assert!(direct_default[1].is_empty());
        assert!(direct_default[2].is_empty());

        let mut direct_cols_named =
            HashMap::from([(30usize, flat_strings(vec![Some("s3://b/scene.tif")]))]);
        let direct_named = extract_row_assets(
            &AssetSchema::DirectHref(30),
            &[],
            &mut direct_cols_named,
            1,
            &["visual".to_string()],
        )
        .unwrap();
        assert_eq!(
            direct_named[0],
            BTreeMap::from([("visual".into(), "s3://b/scene.tif".into())])
        );
    }

}
