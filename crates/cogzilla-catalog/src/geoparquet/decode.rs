use std::collections::{BTreeMap, HashMap};

use cogzilla_parquet::{DecodedColumn, FileMetaData, PhysicalType, TypedValues};
use cogzilla_raster::coverage::Polygon;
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

fn parse_datetime_interval_str(s: &str) -> Option<(i128, i128)> {
    let r = DatetimeRange::parse(s).ok()?;
    match (r.start_ns, r.end_ns) {
        (Some(lo), Some(hi)) => Some((lo, hi.max(lo))),
        (Some(lo), None) => Some((lo, lo)),
        (None, Some(hi)) => Some((hi, hi)),
        (None, None) => None,
    }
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
                .map(|s| s.and_then(|v| parse_datetime_interval_str(&v)))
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

pub(super) fn decoded_column_to_row_values(
    dc: &DecodedColumn,
    leaf: &cogzilla_parquet::LeafColumn,
    n_rows: usize,
) -> Result<Vec<RowValue>, cogzilla_parquet::ParquetError> {
    let mut out = Vec::with_capacity(n_rows);
    let mut vi = 0usize;
    match &dc.values {
        TypedValues::Boolean(vals) => {
            for &d in &dc.def_levels {
                if d == dc.max_def_level {
                    out.push(RowValue::Bool(vals[vi]));
                    vi += 1;
                } else {
                    out.push(RowValue::Null);
                }
            }
        }
        TypedValues::Int32(vals) => {
            let is_date = leaf.is_date();
            let is_unsigned = leaf.is_unsigned_int();
            for &d in &dc.def_levels {
                if d == dc.max_def_level {
                    let raw = vals[vi];
                    let v = if is_unsigned {
                        (raw as u32) as i64
                    } else {
                        raw as i64
                    };
                    if is_date {
                        out.push(RowValue::TimestampNs((v as i128) * NS_PER_DAY));
                    } else {
                        out.push(RowValue::Int(v));
                    }
                    vi += 1;
                } else {
                    out.push(RowValue::Null);
                }
            }
        }
        TypedValues::Int64(vals) => {
            let ts_unit = leaf.timestamp_unit();
            for &d in &dc.def_levels {
                if d == dc.max_def_level {
                    let v = vals[vi];
                    if let Some((unit, _)) = ts_unit {
                        out.push(RowValue::TimestampNs(scale_ts_to_ns(v, unit)));
                    } else {
                        out.push(RowValue::Int(v));
                    }
                    vi += 1;
                } else {
                    out.push(RowValue::Null);
                }
            }
        }
        TypedValues::Float(vals) => {
            for &d in &dc.def_levels {
                if d == dc.max_def_level {
                    out.push(RowValue::Float(vals[vi] as f64));
                    vi += 1;
                } else {
                    out.push(RowValue::Null);
                }
            }
        }
        TypedValues::Double(vals) => {
            for &d in &dc.def_levels {
                if d == dc.max_def_level {
                    out.push(RowValue::Float(vals[vi]));
                    vi += 1;
                } else {
                    out.push(RowValue::Null);
                }
            }
        }
        TypedValues::ByteArray(vals) => {
            for &d in &dc.def_levels {
                if d == dc.max_def_level {
                    let s = std::str::from_utf8(&vals[vi])
                        .map(|x| x.to_string())
                        .unwrap_or_default();
                    out.push(RowValue::Str(s));
                    vi += 1;
                } else {
                    out.push(RowValue::Null);
                }
            }
        }
    }
    while out.len() < n_rows {
        out.push(RowValue::Null);
    }
    Ok(out)
}

pub(super) fn extract_row_assets(
    schema: &AssetSchema,
    projected_struct_cols: &[(String, usize)],
    cols: &mut HashMap<usize, DecodedColumn>,
    n_rows: usize,
    wanted: &[String],
) -> Result<Vec<BTreeMap<String, String>>, String> {
    let priority: Vec<&str> = if wanted.is_empty() {
        DEFAULT_ASSET_PRIORITY.to_vec()
    } else {
        wanted.iter().map(String::as_str).collect()
    };

    match schema {
        AssetSchema::Map { key_leaf, href_leaf } => {
            let keys_by_row = match cols.remove(key_leaf) {
                Some(dc) => dc
                    .into_row_grouped_strings(n_rows)
                    .map_err(|e| e.to_string())?,
                None => vec![Vec::new(); n_rows],
            };
            let hrefs_by_row = match cols.remove(href_leaf) {
                Some(dc) => dc
                    .into_row_grouped_strings(n_rows)
                    .map_err(|e| e.to_string())?,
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
                    Some(dc) => dc.into_flat_strings().map_err(|e| e.to_string())?,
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
                Some(dc) => dc.into_flat_strings().map_err(|e| e.to_string())?,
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
                Some(dc) => dc.into_flat_strings().map_err(|e| e.to_string())?,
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
    }
}

pub(super) fn polys_bbox(polys: &[Polygon]) -> Option<[f64; 4]> {
    let mut b = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
    let mut any = false;
    for p in polys {
        for r in p {
            for &(x, y) in r {
                b[0] = b[0].min(x);
                b[1] = b[1].min(y);
                b[2] = b[2].max(x);
                b[3] = b[3].max(y);
                any = true;
            }
        }
    }
    any.then_some(b)
}
