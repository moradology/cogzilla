//! Pure-Rust GeoParquet 1.0 & 1.1 `"geo"` metadata parser and spatial bbox helpers.
//!
//! Shared between the serverless STAC-GeoParquet catalog (`#716`) and `zones_url=` GeoParquet
//! zonal statistics streaming (`#784`).

use std::collections::HashMap;

use serde_json::Value;

use crate::ParquetError;
use crate::metadata::{FileMetaData, LeafColumn, PhysicalType, RowGroupMetaData};

/// Return `true` when `uri` has a `.parquet`, `.geoparquet`, or `.parq` extension (ignoring
/// query strings and fragments).
pub fn is_geoparquet_path(uri: &str) -> bool {
    let base = uri.split(['?', '#']).next().unwrap_or(uri).trim();
    let lower = base.to_ascii_lowercase();
    lower.ends_with(".parquet") || lower.ends_with(".geoparquet") || lower.ends_with(".parq")
}

/// Leaf column indices of a GeoParquet 1.1 `covering.bbox` or conventional `bbox.{xmin,ymin,xmax,ymax}` struct.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BboxCols {
    pub xmin: usize,
    pub ymin: usize,
    pub xmax: usize,
    pub ymax: usize,
}

/// Per-RowGroup spatial bounds extracted from `bbox` column chunk statistics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RowGroupBboxStat {
    pub xmin: f64,
    pub ymin: f64,
    pub xmax: f64,
    pub ymax: f64,
}

/// Column paths inside `columns.<col>.covering.bbox`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BboxCovering {
    pub xmin: Vec<String>,
    pub ymin: Vec<String>,
    pub xmax: Vec<String>,
    pub ymax: Vec<String>,
}

/// Parsed GeoParquet `columns.<col>.crs` value (PROJJSON object or string identifier).
#[derive(Debug, Clone, PartialEq)]
pub struct GeoCrs {
    pub authority: Option<String>,
    pub code: Option<i64>,
    pub code_str: Option<String>,
    pub name: Option<String>,
    pub crs_type: Option<String>,
    pub raw: Value,
}

impl GeoCrs {
    /// Parse a GeoParquet `crs` JSON value. Returns `None` for JSON `null` (which means default `OGC:CRS84`).
    pub fn from_json(val: &Value) -> Option<Self> {
        if val.is_null() {
            return None;
        }
        if let Some(s) = val.as_str() {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return None;
            }
            let (authority, code, code_str) = if let Some((auth, rest)) = trimmed.split_once(':') {
                let c_num = rest.trim().parse::<i64>().ok();
                (
                    Some(auth.trim().to_string()),
                    c_num,
                    Some(rest.trim().to_string()),
                )
            } else {
                (None, None, Some(trimmed.to_string()))
            };
            return Some(Self {
                authority,
                code,
                code_str,
                name: Some(trimmed.to_string()),
                crs_type: None,
                raw: val.clone(),
            });
        }

        let id = val.get("id");
        let authority = id
            .and_then(|i| i.get("authority"))
            .and_then(Value::as_str)
            .map(str::to_string);
        let code = id.and_then(|i| {
            i.get("code")
                .and_then(Value::as_i64)
                .or_else(|| i.get("code").and_then(Value::as_str).and_then(|s| s.parse().ok()))
        });
        let code_str = id.and_then(|i| {
            i.get("code")
                .and_then(Value::as_str)
                .map(str::to_string)
                .or_else(|| i.get("code").and_then(Value::as_i64).map(|n| n.to_string()))
        });
        let name = val.get("name").and_then(Value::as_str).map(str::to_string);
        let crs_type = val.get("type").and_then(Value::as_str).map(str::to_string);

        Some(Self {
            authority,
            code,
            code_str,
            name,
            crs_type,
            raw: val.clone(),
        })
    }

    /// Return `true` when this CRS denotes geographic WGS84 lon/lat (`EPSG:4326` or `OGC:CRS84`).
    pub fn is_wgs84(&self) -> bool {
        if self
            .crs_type
            .as_deref()
            .is_some_and(|t| t.eq_ignore_ascii_case("ProjectedCRS"))
        {
            return false;
        }
        if let Some(auth) = self.authority.as_deref() {
            if auth.eq_ignore_ascii_case("EPSG") && self.code == Some(4326) {
                return true;
            }
            if auth.eq_ignore_ascii_case("OGC")
                && self
                    .code_str
                    .as_deref()
                    .is_some_and(|c| c.eq_ignore_ascii_case("CRS84") || c.eq_ignore_ascii_case("CRS84h"))
            {
                return true;
            }
            if self.code.is_some() || self.code_str.is_some() {
                return false;
            }
        }
        if let Some(s) = self.raw.as_str() {
            let up = s.to_ascii_uppercase();
            return up.contains("4326") || up.contains("CRS84") || up.contains("WGS 84");
        }
        self.name.as_deref().is_some_and(|n| {
            let up = n.trim().to_ascii_uppercase();
            up == "WGS 84"
                || up == "WGS84"
                || up.contains("CRS84")
                || up.contains("CRS 84")
                || up.contains("4326")
        })
    }
}

/// Parsed per-column entry in GeoParquet `"geo"` `columns.<name>`.
#[derive(Debug, Clone)]
pub struct GeoColumnMeta {
    pub encoding: String,
    pub geometry_types: Vec<String>,
    pub crs: Option<GeoCrs>,
    pub bbox: Option<[f64; 4]>,
    pub covering_bbox: Option<BboxCovering>,
}

/// Parsed GeoParquet `"geo"` file-level key-value metadata.
#[derive(Debug, Clone)]
pub struct GeoParquetMeta {
    pub version: Option<String>,
    pub primary_column: String,
    pub columns: HashMap<String, GeoColumnMeta>,
}

impl GeoParquetMeta {
    pub fn primary(&self) -> Option<&GeoColumnMeta> {
        self.columns.get(&self.primary_column)
    }
}

/// Parse the Parquet `"geo"` key-value metadata JSON, if present.
///
/// Returns `Ok(None)` when no `"geo"` key exists in `FileMetaData.key_value_metadata`.
pub fn parse_geo_metadata(meta: &FileMetaData) -> Result<Option<GeoParquetMeta>, ParquetError> {
    let Some(geo_raw) = meta.key_value_metadata.get("geo") else {
        return Ok(None);
    };
    let val: Value = serde_json::from_str(geo_raw)
        .map_err(|e| ParquetError::Format(format!("invalid GeoParquet 'geo' metadata JSON: {e}")))?;
    let version = val.get("version").and_then(Value::as_str).map(str::to_string);
    let primary_column = val
        .get("primary_column")
        .and_then(Value::as_str)
        .unwrap_or("geometry")
        .to_string();

    let mut columns = HashMap::new();
    if let Some(cols_obj) = val.get("columns").and_then(Value::as_object) {
        for (col_name, col) in cols_obj {
            let encoding = col
                .get("encoding")
                .and_then(Value::as_str)
                .unwrap_or("WKB")
                .to_string();
            let geometry_types = col
                .get("geometry_types")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default();
            let crs = col.get("crs").and_then(GeoCrs::from_json);
            let bbox = col.get("bbox").and_then(Value::as_array).and_then(|arr| {
                // GeoParquet allows 4-element [xmin, ymin, xmax, ymax] or 6-element [xmin, ymin, zmin, xmax, ymax, zmax].
                let coords = if arr.len() == 6 {
                    [
                        arr[0].as_f64()?,
                        arr[1].as_f64()?,
                        arr[3].as_f64()?,
                        arr[4].as_f64()?,
                    ]
                } else if arr.len() >= 4 {
                    [
                        arr[0].as_f64()?,
                        arr[1].as_f64()?,
                        arr[2].as_f64()?,
                        arr[3].as_f64()?,
                    ]
                } else {
                    return None;
                };
                coords.iter().all(|v| v.is_finite()).then_some(coords)
            });
            let covering_bbox = col
                .get("covering")
                .and_then(|c| c.get("bbox"))
                .and_then(Value::as_object)
                .and_then(|bb| {
                    let get_path = |k: &str| -> Option<Vec<String>> {
                        let arr = bb.get(k)?.as_array()?;
                        let parts: Vec<String> = arr
                            .iter()
                            .filter_map(|v| v.as_str().map(str::to_string))
                            .collect();
                        (!parts.is_empty()).then_some(parts)
                    };
                    Some(BboxCovering {
                        xmin: get_path("xmin")?,
                        ymin: get_path("ymin")?,
                        xmax: get_path("xmax")?,
                        ymax: get_path("ymax")?,
                    })
                });
            columns.insert(
                col_name.clone(),
                GeoColumnMeta {
                    encoding,
                    geometry_types,
                    crs,
                    bbox,
                    covering_bbox,
                },
            );
        }
    }

    Ok(Some(GeoParquetMeta {
        version,
        primary_column,
        columns,
    }))
}

/// Locate the 4 scalar leaf indices (`xmin`, `ymin`, `xmax`, `ymax`) from `covering.bbox`,
/// conventional `bbox.*` / `bounds.*` structs, or top-level `xmin/ymin/xmax/ymax` columns.
pub fn find_bbox_cols(
    meta: &FileMetaData,
    covering: Option<&BboxCovering>,
) -> Option<BboxCols> {
    let is_numeric = |li: usize| {
        meta.leaves.get(li).is_some_and(|l| {
            matches!(
                l.physical_type,
                PhysicalType::Double | PhysicalType::Float
            )
        })
    };
    let check = |xmin: usize, ymin: usize, xmax: usize, ymax: usize| -> Option<BboxCols> {
        (is_numeric(xmin) && is_numeric(ymin) && is_numeric(xmax) && is_numeric(ymax)).then_some(
            BboxCols {
                xmin,
                ymin,
                xmax,
                ymax,
            },
        )
    };

    if let Some(cov) = covering {
        let find_path = |p: &[String]| {
            let refs: Vec<&str> = p.iter().map(String::as_str).collect();
            meta.leaf_by_path(&refs).map(|l| l.leaf_index)
        };
        if let (Some(xmin), Some(ymin), Some(xmax), Some(ymax)) = (
            find_path(&cov.xmin),
            find_path(&cov.ymin),
            find_path(&cov.xmax),
            find_path(&cov.ymax),
        ) && let Some(cols) = check(xmin, ymin, xmax, ymax)
        {
            return Some(cols);
        }
    }

    for prefix in ["bbox", "bounds"] {
        if let (Some(xmin), Some(ymin), Some(xmax), Some(ymax)) = (
            meta.leaf_by_path(&[prefix, "xmin"]),
            meta.leaf_by_path(&[prefix, "ymin"]),
            meta.leaf_by_path(&[prefix, "xmax"]),
            meta.leaf_by_path(&[prefix, "ymax"]),
        ) && let Some(cols) = check(
            xmin.leaf_index,
            ymin.leaf_index,
            xmax.leaf_index,
            ymax.leaf_index,
        ) {
            return Some(cols);
        }
    }

    if let (Some(xmin), Some(ymin), Some(xmax), Some(ymax)) = (
        meta.leaf_by_path(&["xmin"]),
        meta.leaf_by_path(&["ymin"]),
        meta.leaf_by_path(&["xmax"]),
        meta.leaf_by_path(&["ymax"]),
    ) && let Some(cols) = check(
        xmin.leaf_index,
        ymin.leaf_index,
        xmax.leaf_index,
        ymax.leaf_index,
    ) {
        return Some(cols);
    }

    None
}

fn stat_f64(raw: &[u8], ptype: PhysicalType) -> Option<f64> {
    match ptype {
        PhysicalType::Double if raw.len() == 8 => Some(f64::from_le_bytes(raw.try_into().ok()?)),
        PhysicalType::Float if raw.len() == 4 => {
            Some(f32::from_le_bytes(raw.try_into().ok()?) as f64)
        }
        _ => None,
    }
}

/// Extract per-RowGroup `[xmin, ymin, xmax, ymax]` bounds from `bbox` column chunk statistics,
/// returning `None` for empty/all-null RowGroups or non-finite/inverted statistics.
pub fn extract_rg_bbox_stat(
    rg: &RowGroupMetaData,
    bbox_cols: Option<BboxCols>,
    leaves: &[LeafColumn],
) -> Option<RowGroupBboxStat> {
    if rg.num_rows <= 0 {
        return None;
    }
    let bb = bbox_cols?;
    let stat_for = |li: usize| -> Option<(f64, f64)> {
        let cm = rg.columns.get(li)?.meta_data.as_ref()?;
        let st = cm.statistics.as_ref()?;
        if st.null_count.is_some_and(|nc| nc >= rg.num_rows) {
            return None;
        }
        let pt = leaves.get(li)?.physical_type;
        let min_v = stat_f64(st.min_value.as_deref()?, pt)?;
        let max_v = stat_f64(st.max_value.as_deref()?, pt)?;
        (min_v.is_finite() && max_v.is_finite()).then_some((min_v, max_v))
    };
    let (xmin, _) = stat_for(bb.xmin)?;
    let (ymin, _) = stat_for(bb.ymin)?;
    let (_, xmax) = stat_for(bb.xmax)?;
    let (_, ymax) = stat_for(bb.ymax)?;
    if xmin > xmax || ymin > ymax {
        return None;
    }
    Some(RowGroupBboxStat {
        xmin,
        ymin,
        xmax,
        ymax,
    })
}

/// Aggregate file-wide `[xmin, ymin, xmax, ymax]` bounds from per-RowGroup bbox statistics.
pub fn aggregate_rg_bounds(stats: &[Option<RowGroupBboxStat>]) -> Option<[f64; 4]> {
    let mut b = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
    let mut any = false;
    for st in stats.iter().flatten() {
        if st.xmin.is_finite()
            && st.ymin.is_finite()
            && st.xmax.is_finite()
            && st.ymax.is_finite()
        {
            b[0] = b[0].min(st.xmin);
            b[1] = b[1].min(st.ymin);
            b[2] = b[2].max(st.xmax);
            b[3] = b[3].max(st.ymax);
            any = true;
        }
    }
    any.then_some(b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compact::{CompactType, CompactWriter};
    use crate::metadata::{LogicalType, Repetition, parse_file_metadata};

    #[test]
    fn parses_geoparquet_meta_crs_and_3d_bbox() {
        let geo_json = serde_json::json!({
            "version": "1.1.0",
            "primary_column": "geom",
            "columns": {
                "geom": {
                    "encoding": "WKB",
                    "geometry_types": ["Polygon"],
                    "crs": {
                        "type": "ProjectedCRS",
                        "name": "WGS 84 / UTM zone 10N",
                        "id": { "authority": "EPSG", "code": 32610 }
                    },
                    "bbox": [500000.0, 4190000.0, 0.0, 505000.0, 4200000.0, 100.0],
                    "covering": {
                        "bbox": {
                            "xmin": ["bbox", "xmin"],
                            "ymin": ["bbox", "ymin"],
                            "xmax": ["bbox", "xmax"],
                            "ymax": ["bbox", "ymax"]
                        }
                    }
                }
            }
        });
        let mut kv = HashMap::new();
        kv.insert("geo".to_string(), geo_json.to_string());
        let fmd = FileMetaData {
            version: 2,
            schema: vec![],
            leaves: vec![],
            num_rows: 1,
            row_groups: vec![],
            key_value_metadata: kv,
            column_orders: vec![],
        };
        let parsed = parse_geo_metadata(&fmd).unwrap().unwrap();
        assert_eq!(parsed.primary_column, "geom");
        let col = parsed.primary().unwrap();
        assert_eq!(col.encoding, "WKB");
        assert_eq!(col.bbox, Some([500000.0, 4190000.0, 505000.0, 4200000.0]));
        let crs = col.crs.as_ref().unwrap();
        assert!(!crs.is_wgs84(), "Projected UTM WGS 84 must not match geographic WGS84");
        assert_eq!(crs.authority.as_deref(), Some("EPSG"));
        assert_eq!(crs.code, Some(32610));
        assert!(col.covering_bbox.is_some());
    }

    #[test]
    fn parses_schema_logical_types_and_guards_nan_null_rg_stats() {
        let mut fmd = CompactWriter::new();
        let mut fl = 0;
        fmd.write_i32_field(&mut fl, 1, 2);
        fmd.write_field_hdr(&mut fl, 2, CompactType::List);
        fmd.write_list_header(CompactType::Struct, 4);
        // root
        let mut sl = 0;
        fmd.write_str_field(&mut sl, 4, "schema");
        fmd.write_i32_field(&mut sl, 5, 3);
        fmd.write_stop();
        // id: INT64 unsigned LogicalType::INTEGER(64, false)
        let mut sl = 0;
        fmd.write_i32_field(&mut sl, 1, PhysicalType::Int64 as i32);
        fmd.write_i32_field(&mut sl, 3, Repetition::Required as i32);
        fmd.write_str_field(&mut sl, 4, "uid");
        fmd.write_field_hdr(&mut sl, 10, CompactType::Struct);
        let mut ltl = 0;
        fmd.write_field_hdr(&mut ltl, 10, CompactType::Struct);
        let mut itl = 0;
        fmd.write_field_hdr(&mut itl, 1, CompactType::Byte);
        fmd.buf.push(64);
        fmd.write_bool_field(&mut itl, 2, false);
        fmd.write_stop();
        fmd.write_stop();
        fmd.write_stop();
        // uuid: FIXED_LEN_BYTE_ARRAY(16) LogicalType::UUID
        let mut sl = 0;
        fmd.write_i32_field(&mut sl, 1, PhysicalType::FixedLenByteArray as i32);
        fmd.write_i32_field(&mut sl, 2, 16);
        fmd.write_i32_field(&mut sl, 3, Repetition::Optional as i32);
        fmd.write_str_field(&mut sl, 4, "uuid_col");
        fmd.write_field_hdr(&mut sl, 10, CompactType::Struct);
        let mut ltl = 0;
        fmd.write_field_hdr(&mut ltl, 14, CompactType::Struct);
        fmd.write_stop();
        fmd.write_stop();
        fmd.write_stop();
        // payload: BYTE_ARRAY LogicalType::JSON
        let mut sl = 0;
        fmd.write_i32_field(&mut sl, 1, PhysicalType::ByteArray as i32);
        fmd.write_i32_field(&mut sl, 3, Repetition::Optional as i32);
        fmd.write_str_field(&mut sl, 4, "meta");
        fmd.write_field_hdr(&mut sl, 10, CompactType::Struct);
        let mut ltl = 0;
        fmd.write_field_hdr(&mut ltl, 12, CompactType::Struct);
        fmd.write_stop();
        fmd.write_stop();
        fmd.write_stop();

        fmd.write_i64_field(&mut fl, 3, 0);
        fmd.write_field_hdr(&mut fl, 4, CompactType::List);
        fmd.write_list_header(CompactType::Struct, 0);
        fmd.write_stop();

        let parsed = parse_file_metadata(&fmd.buf).unwrap();
        assert_eq!(
            parsed.leaf_by_path(&["uid"]).unwrap().logical_type,
            Some(LogicalType::Integer {
                bit_width: 64,
                is_signed: false
            })
        );
        assert_eq!(
            parsed.leaf_by_path(&["uuid_col"]).unwrap().logical_type,
            Some(LogicalType::Uuid)
        );
        assert_eq!(
            parsed.leaf_by_path(&["meta"]).unwrap().logical_type,
            Some(LogicalType::Json)
        );
    }
}
