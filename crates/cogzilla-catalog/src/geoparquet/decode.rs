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
mod tests;
