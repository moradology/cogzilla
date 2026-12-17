use std::collections::BTreeMap;

use parqour::{DecodedColumn, FileMetaData, PhysicalType, TypedValues};
use serde_json::Value;

use crate::CatalogError;
use crate::catalog::DEFAULT_SCENE_ASSET_PRIORITY as DEFAULT_ASSET_PRIORITY;
use crate::cql2::{RowValue, scale_ts_to_ns};
use crate::datetime::{DatetimeRange, NS_PER_DAY};

#[derive(Debug, Clone)]
pub(super) enum AssetSchema {
    Map { key_leaf: usize, href_leaf: usize },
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
            key_leaf: kl.leaf_index(),
            href_leaf: hl.leaf_index(),
        });
    }

    // 2) STRUCT<asset_name: STRUCT<href: STRING>> (discover ALL asset leaves at open time!)
    let mut struct_hrefs: Vec<(String, usize)> = Vec::new();
    for leaf in meta.leaves() {
        if leaf.path().len() == 3 && leaf.path()[0] == "assets" && leaf.path()[2] == "href" {
            struct_hrefs.push((leaf.path()[1].clone(), leaf.leaf_index()));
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
        && jl.physical_type() == PhysicalType::ByteArray
    {
        return Ok(AssetSchema::JsonString(jl.leaf_index()));
    }

    // 4) Direct 'href' / 'url' column
    if let Some(dl) = meta
        .leaf_by_path(&["href"])
        .or_else(|| meta.leaf_by_path(&["url"]))
        && dl.physical_type() == PhysicalType::ByteArray
    {
        return Ok(AssetSchema::DirectHref(dl.leaf_index()));
    }

    Err(CatalogError::BadRequest(
        "GeoParquet schema has no recognizable 'assets' (MAP, STRUCT, JSON) or 'href'/'url' column"
            .into(),
    ))
}

pub(super) fn decode_datetime_intervals_column(
    dc: DecodedColumn,
    leaf: &parqour::LeafColumn,
    n_rows: usize,
) -> Result<Vec<Option<(i128, i128)>>, parqour::ParquetError> {
    match dc.values() {
        TypedValues::ByteArray(_) => dc
            .iter_flat_str()?
            .map(|res| {
                Ok(res?.and_then(|v| {
                    DatetimeRange::parse(v)
                        .ok()
                        .map(DatetimeRange::inclusive_bounds)
                }))
            })
            .collect(),
        TypedValues::Int64(_) | TypedValues::Int32(_) => {
            let ints = dc.read::<Vec<Option<i64>>>()?;
            let unit_opt = leaf.timestamp_unit();
            let is_date = leaf.is_date();
            Ok(ints
                .into_iter()
                .map(|v| {
                    v.map(|n| {
                        if let Some(tu) = unit_opt {
                            let ns = scale_ts_to_ns(n, tu.unit);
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

fn map_def_iter<T>(
    dc: &DecodedColumn,
    mut vals: impl Iterator<Item = T>,
    out: &mut Vec<RowValue>,
    leaf: &parqour::LeafColumn,
    mut map: impl FnMut(T) -> RowValue,
) -> Result<(), parqour::ParquetError> {
    let Some(defs) = dc.levels().def_levels() else {
        out.extend(vals.map(map));
        return Ok(());
    };
    let max_def = dc.levels().max_def_level();
    let repeated = dc.levels().rep_levels().zip(leaf.repeated_def_level());
    for (slot, &d) in defs.iter().enumerate() {
        let target = if let Some((reps, entry_level)) = repeated {
            // Only rep=0 starts a scene, even through multiple nested LISTs.
            let rep = *reps.get(slot).ok_or_else(|| {
                corrupt(format!(
                    "corrupt Parquet column {:?}: fewer repetition levels than definition levels",
                    leaf.path().join(".")
                ))
            })?;
            if rep == 0 {
                out.push(RowValue::Repeated(Vec::new()));
            }
            let Some(RowValue::Repeated(entries)) = out.last_mut() else {
                return Err(corrupt("repeated column starts mid-row".into()));
            };
            // Below this threshold the innermost entry doesn't exist. A
            // defined entry below max_def, by contrast, is a NULL element.
            if d < entry_level {
                continue;
            }
            entries
        } else {
            &mut *out
        };
        if d == max_def {
            let v = vals.next().ok_or_else(|| {
                corrupt(format!(
                    "corrupt Parquet column {:?}: fewer non-null values than definition levels",
                    leaf.path().join(".")
                ))
            })?;
            target.push(map(v));
        } else {
            target.push(RowValue::Null);
        }
    }
    Ok(())
}

fn corrupt(msg: String) -> parqour::ParquetError {
    parqour::ParquetError::Corrupt {
        stage: parqour::Stage::Encoding,
        msg,
    }
}

pub(super) fn is_datetime_string_leaf(leaf: &parqour::LeafColumn) -> bool {
    leaf.physical_type() == PhysicalType::ByteArray
        && leaf
            .path()
            .last()
            .is_some_and(|name| name == "datetime" || name == "timestamp")
}

/// Convert a decoded Parquet column into `n_rows` CQL2 [`RowValue`]s with bounds-checked
/// definition-level alignment. Repeated paths yield one [`RowValue::Repeated`] per scene,
/// containing only entries that reach the innermost repeated group. When `parse_dt_strings`
/// is `true`, UTF-8 byte-array columns named `datetime` or `timestamp` are parsed as RFC 3339
/// [`RowValue::TimestampNs`].
pub fn decoded_column_to_row_values_with_dt(
    dc: &DecodedColumn,
    leaf: &parqour::LeafColumn,
    n_rows: usize,
    parse_dt_strings: bool,
) -> Result<Vec<RowValue>, parqour::ParquetError> {
    if leaf.is_decimal() {
        return Err(parqour::ParquetError::Unsupported(
            parqour::Unsupported::Type(format!("CQL2 DECIMAL operand {:?}", leaf.path().join("."))),
        ));
    }
    if dc.levels().max_rep_level() != leaf.max_rep_level()
        || dc
            .levels()
            .rep_levels()
            .is_some_and(|rep| rep.iter().filter(|&&r| r == 0).count() != n_rows)
    {
        return Err(corrupt(format!(
            "repetition levels for {:?} do not match schema and {n_rows} rows",
            leaf.path()
        )));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(n_rows).map_err(|_| {
        corrupt(format!(
            "cannot allocate {n_rows} row values for column {:?}",
            leaf.path().join(".")
        ))
    })?;
    match &dc.values() {
        TypedValues::Boolean(vals) => {
            map_def_iter(dc, vals.iter(), &mut out, leaf, |&b| RowValue::Bool(b))?
        }
        TypedValues::Int32(vals) => {
            let (is_date, is_unsigned) = (leaf.is_date(), leaf.is_unsigned_int());
            map_def_iter(dc, vals.iter(), &mut out, leaf, |&raw| {
                let v = if is_unsigned {
                    i64::from(raw as u32)
                } else {
                    i64::from(raw)
                };
                if is_date {
                    RowValue::TimestampNs(i128::from(v) * NS_PER_DAY)
                } else {
                    RowValue::Int(v)
                }
            })?;
        }
        TypedValues::Int64(vals) => {
            let ts_unit = leaf.timestamp_unit();
            map_def_iter(dc, vals.iter(), &mut out, leaf, |&v| {
                if let Some(tu) = ts_unit {
                    RowValue::TimestampNs(scale_ts_to_ns(v, tu.unit))
                } else if leaf.is_unsigned_int() {
                    RowValue::Uint(v as u64)
                } else {
                    RowValue::Int(v)
                }
            })?;
        }
        TypedValues::Float(vals) => map_def_iter(dc, vals.iter(), &mut out, leaf, |&v| {
            RowValue::Float(f64::from(v))
        })?,
        TypedValues::Double(vals) => {
            map_def_iter(dc, vals.iter(), &mut out, leaf, |&v| RowValue::Float(v))?
        }
        TypedValues::ByteArray(vals) => {
            let is_dt_col = parse_dt_strings && is_datetime_string_leaf(leaf);
            map_def_iter(dc, vals.iter(), &mut out, leaf, |raw| {
                let s = if parse_dt_strings {
                    String::from_utf8_lossy(raw).into_owned()
                } else {
                    std::str::from_utf8(raw)
                        .map(str::to_string)
                        .unwrap_or_default()
                };
                if is_dt_col && let Some((ns, _)) = crate::datetime::parse_rfc3339_to_utc_ns(&s) {
                    RowValue::TimestampNs(ns)
                } else {
                    RowValue::Str(s)
                }
            })?;
        }
        _ => {
            return Err(parqour::ParquetError::Unsupported(
                parqour::Unsupported::Type(format!(
                    "unsupported decoded value type for column {:?}",
                    leaf.path().join(".")
                )),
            ));
        }
    }
    out.resize(out.len().max(n_rows), RowValue::Null);
    Ok(out)
}

pub(super) fn decoded_column_to_row_values(
    dc: &DecodedColumn,
    leaf: &parqour::LeafColumn,
    n_rows: usize,
) -> Result<Vec<RowValue>, parqour::ParquetError> {
    decoded_column_to_row_values_with_dt(dc, leaf, n_rows, is_datetime_string_leaf(leaf))
}

pub(super) trait TakeColumn {
    fn take_col(&mut self, leaf: usize) -> Option<DecodedColumn>;
}

impl TakeColumn for parqour::DecodedRowGroup {
    #[inline]
    fn take_col(&mut self, leaf: usize) -> Option<DecodedColumn> {
        self.take(leaf)
    }
}

#[cfg(test)]
impl TakeColumn for std::collections::HashMap<usize, DecodedColumn> {
    #[inline]
    fn take_col(&mut self, leaf: usize) -> Option<DecodedColumn> {
        self.remove(&leaf)
    }
}

pub(super) fn extract_row_assets(
    schema: &AssetSchema,
    projected_struct_cols: &[(String, usize)],
    cols: &mut impl TakeColumn,
    n_rows: usize,
    wanted: &[String],
) -> Result<Vec<BTreeMap<String, String>>, CatalogError> {
    match schema {
        AssetSchema::Map {
            key_leaf,
            href_leaf,
        } => {
            let Some(keys) = cols.take_col(*key_leaf) else {
                return Ok(vec![BTreeMap::new(); n_rows]);
            };
            // A Parquet MAP key is required, so its definition level identifies an entry.
            let entry_level = keys.levels().max_def_level();
            let keys_by_row = keys.into_row_grouped_strings_at(n_rows, entry_level)?;
            let hrefs_by_row = match cols.take_col(*href_leaf) {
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
            let mut out = vec![BTreeMap::new(); n_rows];
            for (name, li) in projected_struct_cols {
                let Some(dc) = cols.take_col(*li) else {
                    continue;
                };
                for (row, item) in dc.iter_flat_str()?.enumerate() {
                    if row >= n_rows {
                        break;
                    }
                    if let Some(h) = item?
                        && !h.is_empty()
                    {
                        out[row].insert(name.clone(), h.to_string());
                    }
                }
            }
            Ok(out)
        }
        AssetSchema::JsonString(li) => {
            let mut out = vec![BTreeMap::new(); n_rows];
            let Some(dc) = cols.take_col(*li) else {
                return Ok(out);
            };
            for (row, item) in dc.iter_flat_str()?.enumerate() {
                if row >= n_rows {
                    break;
                }
                let Some(raw) = item? else {
                    continue;
                };
                let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(raw) else {
                    continue;
                };
                if wanted.is_empty() {
                    for (k, v) in &obj {
                        if let Some(h) = v
                            .get("href")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                        {
                            out[row].insert(k.clone(), h.to_string());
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
            let mut out = vec![BTreeMap::new(); n_rows];
            let Some(dc) = cols.take_col(*li) else {
                return Ok(out);
            };
            let key = wanted
                .first()
                .cloned()
                .unwrap_or_else(|| "data".to_string());
            for (row, item) in dc.iter_flat_str()?.enumerate() {
                if row >= n_rows {
                    break;
                }
                if let Some(h) = item?
                    && !h.is_empty()
                {
                    out[row].insert(key.clone(), h.to_string());
                }
            }
            Ok(out)
        }
        AssetSchema::None => Ok(vec![BTreeMap::new(); n_rows]),
    }
}
#[cfg(test)]
mod tests;
