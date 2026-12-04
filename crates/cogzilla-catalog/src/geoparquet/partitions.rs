use std::collections::HashMap;
use std::sync::Arc;

use cogzilla_io::{ByteStore, RemoteValidator, is_local_or_non_remote_uri};
use cogzilla_parquet::{
    GeoCrsState, PhysicalType, SPECULATIVE_FOOTER_BYTES, SpatialBoundEvidence,
    aggregate_spatial_bounds, extract_rg_bbox_evidence_with_meta, find_bbox_cols,
    is_geoparquet_path, parse_footer_with_fetch, parse_geo_metadata,
};
use serde_json::Value;

use crate::CatalogError;
use crate::cql2::{ColumnStatSummary, PropertyBound};
use crate::datetime::{
    DatetimeRange, NS_PER_DAY, days_from_civil, days_in_month, extract_json_datetime_bounds,
    parse_rfc3339_to_utc_ns,
};

use super::decode::{detect_asset_schema, parse_bbox4_ordered};
use super::{CatalogSourceKind, MAX_MANIFEST_BYTES, OpenedPartition, PartitionSource};

pub(super) fn collect_local_hive_keys(uri: &str, max_keys: usize) -> Result<Vec<String>, CatalogError> {
    cogzilla_io::check_uri_allowed(uri)?;
    let local = uri.strip_prefix("file://").unwrap_or(uri);
    let root = std::path::Path::new(local);
    let mut stack = vec![root.to_path_buf()];
    let mut out = Vec::new();
    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in rd.flatten() {
            let path = entry.path();
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if ft.is_dir() {
                stack.push(path);
            } else if ft.is_file()
                && let Ok(rel) = path.strip_prefix(root)
            {
                let rel_str = rel.to_string_lossy().replace('\\', "/");
                if is_geoparquet_path(&rel_str) {
                    out.push(rel_str);
                    if out.len() >= max_keys {
                        break;
                    }
                }
            }
        }
        if out.len() >= max_keys {
            break;
        }
    }
    out.sort();
    out.dedup();
    Ok(out)
}

pub(super) fn check_child_uri_allowed(parent_is_remote: bool, child_uri: &str) -> Result<(), CatalogError> {
    if parent_is_remote && is_local_or_non_remote_uri(child_uri) {
        return Err(CatalogError::Io(cogzilla_io::IoError::Forbidden(format!(
            "remote GeoParquet catalog forbidden from referencing local href {child_uri:?}"
        ))));
    }
    cogzilla_io::check_uri_allowed(child_uri)?;
    Ok(())
}

pub(super) fn uri_is_remote(uri: &str) -> bool {
    !is_local_or_non_remote_uri(uri) && !uri.starts_with("file://") && !uri.starts_with('/')
}

pub(super) fn resolve_child_uri(base_uri: &str, child: &str) -> String {
    let trimmed = child.trim();
    if trimmed.contains("://") || trimmed.starts_with('/') {
        return trimmed.to_string();
    }
    let rel = trimmed.trim_start_matches("./");
    if let Some(scheme_end) = base_uri.find("://") {
        let base_no_qf = base_uri.split(['?', '#']).next().unwrap_or(base_uri);
        if base_no_qf.ends_with('/') {
            format!("{base_no_qf}{rel}")
        } else {
            let after_scheme = scheme_end + 3;
            if let Some(rel_idx) = base_no_qf[after_scheme..].rfind('/') {
                format!("{}/{rel}", &base_no_qf[..after_scheme + rel_idx])
            } else {
                format!("{base_no_qf}/{rel}")
            }
        }
    } else {
        let base_path = std::path::Path::new(base_uri);
        let dir = if base_uri.ends_with('/') || base_path.is_dir() {
            base_path
        } else {
            base_path.parent().unwrap_or_else(|| std::path::Path::new(""))
        };
        if dir.as_os_str().is_empty() {
            rel.to_string()
        } else {
            dir.join(rel).to_string_lossy().into_owned()
        }
    }
}

pub(super) async fn open_parquet_partition<S: ByteStore>(
    io: &S,
    uri: &str,
) -> Result<Arc<OpenedPartition>, CatalogError> {
    cogzilla_io::check_uri_allowed(uri)?;
    let (tail, file_size, tail_start, mut validator) =
        match io.get_suffix(uri, SPECULATIVE_FOOTER_BYTES).await? {
            Some(resp) if resp.total_size.is_some() => {
                let total = resp.total_size.unwrap_or(0);
                let tstart = total.saturating_sub(resp.bytes.len() as u64);
                let val = RemoteValidator::from_response(&resp);
                (resp.bytes, total, tstart, val)
            }
            _ => {
                const MAX_FALLBACK_DISCOVERY_ATTEMPTS: usize = 3;
                let mut attempt = 0usize;
                loop {
                    let Some(size) = io.get_size(uri).await? else {
                        return Err(CatalogError::NotFound(format!(
                            "GeoParquet catalog not found at {uri:?}"
                        )));
                    };
                    let start = size.saturating_sub(SPECULATIVE_FOOTER_BYTES);
                    let len = size.saturating_sub(start);
                    let resp = io.get_range(uri, start, len).await?;
                    let total_matches = resp.total_size.is_none_or(|t| t == size);
                    let len_matches = resp.bytes.len() as u64 == len;
                    if total_matches && len_matches {
                        let val = RemoteValidator::from_response(&resp);
                        break (resp.bytes, size, start, val);
                    }
                    attempt += 1;
                    if attempt >= MAX_FALLBACK_DISCOVERY_ATTEMPTS {
                        return Err(CatalogError::Io(cogzilla_io::IoError::SourceChanged {
                            url: cogzilla_io::redact_http_url(uri),
                        }));
                    }
                }
            }
        };

    let meta = parse_footer_with_fetch(
        &tail,
        file_size,
        |offset, length| {
            let val_slot = &mut validator;
            async move {
                let resp = io
                    .get_range_validated(uri, offset, length, val_slot.as_ref())
                    .await
                    .map_err(CatalogError::from)?;
                if val_slot.is_none() {
                    *val_slot = RemoteValidator::from_response(&resp);
                }
                Ok(resp.bytes)
            }
        },
        |e| CatalogError::BadRequest(format!("invalid GeoParquet footer: {e}")),
    )
    .await?;

    let geo_meta = parse_geo_metadata(&meta)
        .map_err(|e| CatalogError::BadRequest(e.to_string()))?;
    let geom_col_name = geo_meta
        .as_ref()
        .map(|g| g.primary_column.clone())
        .unwrap_or_else(|| "geometry".to_string());
    let primary_geo = geo_meta.as_ref().and_then(|g| g.primary());
    if let Some(col) = primary_geo {
        match col.crs_state() {
            GeoCrsState::DefaultCrs84 => {}
            GeoCrsState::Unknown => {
                return Err(CatalogError::BadRequest(format!(
                    "GeoParquet column {geom_col_name:?} has unknown CRS (\"crs\": null); declare EPSG:4326 / OGC:CRS84 or omit \"crs\" for default OGC:CRS84"
                )));
            }
            GeoCrsState::Declared(crs) if !crs.is_wgs84() => {
                return Err(CatalogError::BadRequest(format!(
                    "GeoParquet column {geom_col_name:?} uses non-WGS84 CRS; reproject catalog to EPSG:4326 / OGC:CRS84"
                )));
            }
            GeoCrsState::Declared(_) => {}
        }
    }
    let bounds_from_geo = primary_geo.and_then(|c| c.bbox);
    let covering_bbox = primary_geo.and_then(|c| c.covering_bbox.as_ref());
    let bbox_cols = find_bbox_cols(&meta, covering_bbox);
    let geometry_leaf = meta
        .leaf_by_path(&[geom_col_name.as_str()])
        .filter(|l| l.physical_type == PhysicalType::ByteArray)
        .map(|l| l.leaf_index);
    let datetime_leaf = meta
        .leaf_by_path(&["datetime"])
        .or_else(|| meta.leaf_by_path(&["properties", "datetime"]))
        .map(|l| l.leaf_index);
    let start_datetime_leaf = meta
        .leaf_by_path(&["start_datetime"])
        .or_else(|| meta.leaf_by_path(&["properties", "start_datetime"]))
        .map(|l| l.leaf_index);
    let end_datetime_leaf = meta
        .leaf_by_path(&["end_datetime"])
        .or_else(|| meta.leaf_by_path(&["properties", "end_datetime"]))
        .map(|l| l.leaf_index);
    let collection_leaf = meta
        .leaf_by_path(&["collection"])
        .or_else(|| meta.leaf_by_path(&["properties", "collection"]))
        .map(|l| l.leaf_index);
    let id_leaf = meta
        .leaf_by_path(&["id"])
        .or_else(|| meta.leaf_by_path(&["properties", "id"]))
        .map(|l| l.leaf_index);
    let asset_schema = detect_asset_schema(&meta)?;

    let rg_bounds: Vec<SpatialBoundEvidence> = meta
        .row_groups
        .iter()
        .map(|rg| extract_rg_bbox_evidence_with_meta(rg, bbox_cols, &meta))
        .collect();

    let bounds_wgs84 = match bounds_from_geo {
        Some(b) => SpatialBoundEvidence::KnownOuterBound(b),
        None => aggregate_spatial_bounds(&rg_bounds),
    };
    let mut prop_leaves = HashMap::new();
    for leaf in &meta.leaves {
        if leaf.path.len() == 1 {
            prop_leaves.insert(leaf.path[0].clone(), leaf.leaf_index);
            prop_leaves.insert(format!("properties.{}", leaf.path[0]), leaf.leaf_index);
        } else if leaf.path.len() == 2 && leaf.path[0] == "properties" {
            prop_leaves.insert(leaf.path[1].clone(), leaf.leaf_index);
            prop_leaves.insert(format!("properties.{}", leaf.path[1]), leaf.leaf_index);
        } else {
            prop_leaves.insert(leaf.path.join("."), leaf.leaf_index);
        }
    }

    Ok(Arc::new(OpenedPartition {
        uri: uri.to_string(),
        file_size,
        validator,
        tail,
        tail_start,
        meta: Arc::new(meta),
        bbox_cols,
        rg_bounds,
        geometry_leaf,
        datetime_leaf,
        start_datetime_leaf,
        end_datetime_leaf,
        collection_leaf,
        id_leaf,
        asset_schema,
        bounds_wgs84,
        prop_leaves,
    }))
}

pub(super) type HivePartitionMetadata = (
    Option<(i128, i128)>,
    Option<Vec<String>>,
    HashMap<String, ColumnStatSummary>,
);

pub(super) fn parse_hive_partition_metadata(rel_path: &str) -> HivePartitionMetadata {
    let mut year: Option<i64> = None;
    let mut month: Option<i64> = None;
    let mut day: Option<i64> = None;
    let mut date_range: Option<(i128, i128)> = None;
    let mut collections: Option<Vec<String>> = None;
    let mut props: HashMap<String, ColumnStatSummary> = HashMap::new();

    for seg in rel_path.split('/') {
        let Some((k_raw, v_raw)) = seg.split_once('=') else {
            continue;
        };
        let k = k_raw.trim();
        let v = v_raw.trim();
        if k.is_empty() || v.is_empty() || v == "__HIVE_DEFAULT_PARTITION__" {
            continue;
        }
        match k {
            "year" => {
                if let Ok(y) = v.parse::<i64>() {
                    year = Some(y);
                    props.insert(
                        "year".into(),
                        ColumnStatSummary {
                            bound: Some(PropertyBound::Int(y, y)),
                            null_count: Some(0),
                            num_rows: None,
                        },
                    );
                }
            }
            "month" => {
                if let Ok(m) = v.parse::<i64>()
                    && (1..=12).contains(&m)
                {
                    month = Some(m);
                    props.insert(
                        "month".into(),
                        ColumnStatSummary {
                            bound: Some(PropertyBound::Int(m, m)),
                            null_count: Some(0),
                            num_rows: None,
                        },
                    );
                }
            }
            "day" => {
                if let Ok(d) = v.parse::<i64>()
                    && (1..=31).contains(&d)
                {
                    day = Some(d);
                    props.insert(
                        "day".into(),
                        ColumnStatSummary {
                            bound: Some(PropertyBound::Int(d, d)),
                            null_count: Some(0),
                            num_rows: None,
                        },
                    );
                }
            }
            "date" | "datetime" => {
                if let Ok(DatetimeRange {
                    start_ns: Some(a),
                    end_ns: Some(b),
                }) = DatetimeRange::parse(v)
                {
                    date_range = Some((a, b));
                }
            }
            "collection" => {
                collections = Some(vec![v.to_string()]);
                props.insert(
                    "collection".into(),
                    ColumnStatSummary {
                        bound: Some(PropertyBound::StrValues(vec![v.to_string()])),
                        null_count: Some(0),
                        num_rows: None,
                    },
                );
            }
            other => {
                let bound = if let Ok(n) = v.parse::<i64>() {
                    PropertyBound::Int(n, n)
                } else if let Ok(f) = v.parse::<f64>()
                    && f.is_finite()
                {
                    PropertyBound::Float(f, f)
                } else {
                    PropertyBound::StrValues(vec![v.to_string()])
                };
                props.insert(
                    other.to_string(),
                    ColumnStatSummary {
                        bound: Some(bound),
                        null_count: Some(0),
                        num_rows: None,
                    },
                );
            }
        }
    }

    let dt_ns = date_range.or_else(|| {
        let y = year?;
        let (m0, m1) = match month {
            Some(m) => (u32::try_from(m).ok()?, u32::try_from(m).ok()?),
            None => (1, 12),
        };
        let (d0, d1) = match day {
            Some(d) => (u32::try_from(d).ok()?, u32::try_from(d).ok()?),
            None => (1, days_in_month(y, m1)?),
        };
        crate::datetime::checked_civil_date(y, m0, d0)?;
        crate::datetime::checked_civil_date(y, m1, d1)?;
        let ns0 = days_from_civil(y, m0, d0) as i128 * NS_PER_DAY;
        let ns1 = days_from_civil(y, m1, d1) as i128 * NS_PER_DAY;
        Some((ns0, ns1 + NS_PER_DAY - 1))
    });

    (dt_ns, collections, props)
}

fn parse_property_bound_value(prop: &str, v: &Value, num_rows: Option<i64>) -> Option<ColumnStatSummary> {
    if let Some(obj) = v.as_object() {
        if let Some(vals) = obj.get("values").and_then(Value::as_array) {
            let strs: Vec<String> = vals
                .iter()
                .filter_map(|x| x.as_str().map(str::to_string))
                .collect();
            if !strs.is_empty() {
                return Some(ColumnStatSummary {
                    bound: Some(PropertyBound::StrValues(strs)),
                    null_count: obj.get("null_count").and_then(Value::as_i64),
                    num_rows,
                });
            }
        }
        let lo_v = obj.get("min").or_else(|| obj.get("lower_bound"))?;
        let hi_v = obj.get("max").or_else(|| obj.get("upper_bound"))?;
        let null_count = obj.get("null_count").and_then(Value::as_i64);
        return parse_min_max_pair(prop, lo_v, hi_v, null_count, num_rows);
    }
    if let Some(arr) = v.as_array()
        && arr.len() == 2
    {
        return parse_min_max_pair(prop, &arr[0], &arr[1], None, num_rows);
    }
    parse_min_max_pair(prop, v, v, Some(0), num_rows)
}

fn parse_min_max_pair(
    prop: &str,
    lo_v: &Value,
    hi_v: &Value,
    null_count: Option<i64>,
    num_rows: Option<i64>,
) -> Option<ColumnStatSummary> {
    let bound = match (lo_v, hi_v) {
        (Value::Number(a), Value::Number(b)) => {
            if let (Some(ia), Some(ib)) = (a.as_i64(), b.as_i64()) {
                PropertyBound::Int(ia, ib)
            } else {
                let fa = a.as_f64()?;
                let fb = b.as_f64()?;
                if !fa.is_finite() || !fb.is_finite() || fa > fb {
                    return None;
                }
                PropertyBound::Float(fa, fb)
            }
        }
        (Value::Bool(a), Value::Bool(b)) => PropertyBound::Bool(*a, *b),
        (Value::String(a), Value::String(b)) => {
            if (prop == "datetime" || prop == "properties.datetime")
                && let (Some((ta, _)), Some((tb, db))) =
                    (parse_rfc3339_to_utc_ns(a), parse_rfc3339_to_utc_ns(b))
            {
                PropertyBound::TimestampNs(ta, if db { tb + NS_PER_DAY - 1 } else { tb })
            } else {
                PropertyBound::StrRange(a.clone(), b.clone())
            }
        }
        _ => return None,
    };
    Some(ColumnStatSummary {
        bound: Some(bound),
        null_count,
        num_rows,
    })
}

pub(super) type ParsedJsonManifest = (
    CatalogSourceKind,
    Vec<PartitionSource>,
    Option<[f64; 4]>,
    Vec<String>,
);

pub(super) fn parse_json_manifest(
    manifest_uri: &str,
    is_remote: bool,
    val: &Value,
) -> Result<ParsedJsonManifest, CatalogError> {
    let arr = val
        .get("partitions")
        .and_then(Value::as_array)
        .ok_or_else(|| CatalogError::BadRequest("missing 'partitions' array".into()))?;
    let mut partitions = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        let Some(obj) = item.as_object() else {
            return Err(CatalogError::BadRequest(format!(
                "manifest partition {i} must be an object"
            )));
        };
        let raw_uri = obj
            .get("uri")
            .or_else(|| obj.get("href"))
            .or_else(|| obj.get("url"))
            .or_else(|| obj.get("path"))
            .and_then(Value::as_str)
            .ok_or_else(|| {
                CatalogError::BadRequest(format!("manifest partition {i} missing uri/href/path"))
            })?;
        let part_uri = resolve_child_uri(manifest_uri, raw_uri);
        check_child_uri_allowed(is_remote, &part_uri)?;

        let num_rows = obj.get("num_rows").and_then(Value::as_u64);
        let bbox_wgs84 = if num_rows == Some(0) {
            SpatialBoundEvidence::Empty
        } else if let Some(b) = obj.get("bbox").and_then(parse_bbox4_ordered) {
            SpatialBoundEvidence::KnownOuterBound(b)
        } else {
            SpatialBoundEvidence::Unknown
        };
        let datetime_ns = extract_json_datetime_bounds(obj);
        let collections = obj
            .get("collections")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_str().map(str::to_string))
                    .collect::<Vec<_>>()
            })
            .or_else(|| {
                obj.get("collection")
                    .and_then(Value::as_str)
                    .map(|s| vec![s.to_string()])
            });

        let mut properties_bounds = HashMap::new();
        if let Some(pb) = obj.get("properties_bounds").and_then(Value::as_object) {
            for (k, v) in pb {
                if let Some(sum) = parse_property_bound_value(k, v, num_rows.map(|n| n as i64)) {
                    properties_bounds.insert(k.clone(), sum);
                }
            }
        }
        partitions.push(PartitionSource {
            uri: part_uri,
            bbox_wgs84,
            datetime_ns,
            collections,
            properties_bounds,
            num_rows,
        });
    }
    let bounds = val.get("bounds").and_then(parse_bbox4_ordered);
    let known_assets = val
        .get("assets")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    Ok((
        CatalogSourceKind::JsonManifest,
        partitions,
        bounds,
        known_assets,
    ))
}

pub(super) fn is_iceberg_metadata(val: &Value) -> bool {
    val.get("format-version").is_some()
        && (val.get("snapshots").is_some()
            || val.get("current-snapshot-id").is_some()
            || val.get("partition-specs").is_some()
            || val.get("partition-spec").is_some())
}

pub(super) async fn parse_iceberg_metadata<S: ByteStore>(
    io: &S,
    metadata_uri: &str,
    is_remote: bool,
    val: &Value,
) -> Result<Vec<PartitionSource>, CatalogError> {
    let table_loc = if let Some(loc) = val.get("location").and_then(Value::as_str) {
        check_child_uri_allowed(is_remote, loc)?;
        if loc.ends_with('/') {
            loc.to_string()
        } else {
            format!("{loc}/")
        }
    } else {
        metadata_uri.to_string()
    };

    // Build field-id -> field-name map from current schema
    let cur_schema_id = val.get("current-schema-id").and_then(Value::as_i64);
    let schema_obj = val
        .get("schemas")
        .and_then(Value::as_array)
        .and_then(|arr| {
            cur_schema_id
                .and_then(|sid| {
                    arr.iter()
                        .find(|s| s.get("schema-id").and_then(Value::as_i64) == Some(sid))
                })
                .or_else(|| arr.last())
        })
        .or_else(|| val.get("schema"));

    let mut id_to_name: HashMap<i64, String> = HashMap::new();
    let mut id_to_type: HashMap<i64, String> = HashMap::new();
    if let Some(fields) = schema_obj.and_then(|s| s.get("fields")).and_then(Value::as_array) {
        collect_iceberg_fields(fields, "", &mut id_to_name, &mut id_to_type);
    }

    // Partition spec fields
    let def_spec_id = val.get("default-spec-id").and_then(Value::as_i64);
    let spec_fields: Vec<(&str, i64, &str)> = val
        .get("partition-specs")
        .and_then(Value::as_array)
        .and_then(|arr| {
            def_spec_id
                .and_then(|sid| {
                    arr.iter()
                        .find(|s| s.get("spec-id").and_then(Value::as_i64) == Some(sid))
                })
                .or_else(|| arr.last())
        })
        .and_then(|s| s.get("fields"))
        .or_else(|| val.get("partition-spec"))
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|f| {
                    let name = f.get("name")?.as_str()?;
                    let src_id = f.get("source-id")?.as_i64()?;
                    let transform = f.get("transform").and_then(Value::as_str).unwrap_or("identity");
                    Some((name, src_id, transform))
                })
                .collect()
        })
        .unwrap_or_default();

    // Locate target snapshot
    let target_snap_id = val
        .get("current-snapshot-id")
        .and_then(Value::as_i64)
        .or_else(|| {
            val.pointer("/refs/main/snapshot-id")
                .and_then(Value::as_i64)
        });
    let snap_obj = val
        .get("snapshots")
        .and_then(Value::as_array)
        .and_then(|snaps| {
            target_snap_id
                .and_then(|id| {
                    snaps
                        .iter()
                        .find(|s| s.get("snapshot-id").and_then(Value::as_i64) == Some(id))
                })
                .or_else(|| snaps.last())
        });

    let Some(snap) = snap_obj else {
        return Ok(Vec::new());
    };

    let mut data_entries: Vec<Value> = Vec::new();

    if let Some(inline_files) = snap
        .get("data-files")
        .or_else(|| snap.get("entries"))
        .and_then(Value::as_array)
    {
        data_entries.extend(inline_files.iter().cloned());
    } else if let Some(manifests) = snap.get("manifests").and_then(Value::as_array) {
        collect_iceberg_manifest_entries(
            io,
            metadata_uri,
            is_remote,
            manifests,
            &mut data_entries,
        )
        .await?;
    } else if let Some(ml_path) = snap.get("manifest-list").and_then(Value::as_str) {
        let ml_uri = resolve_child_uri(&table_loc, ml_path);
        check_child_uri_allowed(is_remote, &ml_uri)?;
        if ml_uri
            .split(['?', '#'])
            .next()
            .unwrap_or(&ml_uri)
            .to_ascii_lowercase()
            .ends_with(".avro")
        {
            return Err(CatalogError::BadRequest(
                "Iceberg Avro manifest-list is unsupported without apache-avro; export JSON manifest-list or JSON partition manifest".into(),
            ));
        }
        let ml_bytes = io.get_bytes_capped(&ml_uri, MAX_MANIFEST_BYTES).await?;
        let ml_val: Value = serde_json::from_slice(&ml_bytes).map_err(|e| {
            CatalogError::BadRequest(format!("invalid Iceberg manifest-list JSON {ml_uri:?}: {e}"))
        })?;
        let manifests = if let Some(arr) = ml_val.as_array() {
            arr.as_slice()
        } else if let Some(arr) = ml_val.get("manifests").and_then(Value::as_array) {
            arr.as_slice()
        } else {
            return Err(CatalogError::BadRequest(
                "Iceberg JSON manifest-list must be an array or object with 'manifests'".into(),
            ));
        };
        collect_iceberg_manifest_entries(io, &ml_uri, is_remote, manifests, &mut data_entries)
            .await?;
    }

    let mut partitions = Vec::with_capacity(data_entries.len());
    for entry in data_entries {
        if iceberg_entry_is_deleted(&entry) {
            continue;
        }
        let df = entry.get("data_file").unwrap_or(&entry);
        let Some(raw_path) = df
            .get("file_path")
            .or_else(|| df.get("uri"))
            .or_else(|| df.get("path"))
            .and_then(Value::as_str)
        else {
            continue;
        };
        let part_uri = resolve_child_uri(&table_loc, raw_path);
        check_child_uri_allowed(is_remote, &part_uri)?;
        let num_rows = df.get("record_count").and_then(Value::as_u64);
        let nr_i64 = num_rows.map(|n| n as i64);

        let mut properties_bounds: HashMap<String, ColumnStatSummary> = HashMap::new();
        let mut collections: Option<Vec<String>> = None;
        let mut dt_lo: Option<i128> = None;
        let mut dt_hi: Option<i128> = None;
        let mut bbox_mins = [None::<f64>; 4]; // xmin, ymin, xmax, ymax
        let mut bbox_has_nulls = false;

        // Extract partition values
        let part_ctx = IcebergPartitionCtx {
            spec_fields: &spec_fields,
            id_to_name: &id_to_name,
            nr: nr_i64,
        };
        let mut part_acc = IcebergPartitionAcc {
            props: &mut properties_bounds,
            collections: &mut collections,
            dt_lo: &mut dt_lo,
            dt_hi: &mut dt_hi,
        };
        if let Some(p_obj) = df.get("partition").and_then(Value::as_object) {
            for (k, v) in p_obj {
                apply_iceberg_partition_kv(k, v, &part_ctx, &mut part_acc);
            }
        } else if let Some(p_arr) = df.get("partition").and_then(Value::as_array) {
            for ((name, _, _), v) in spec_fields.iter().zip(p_arr.iter()) {
                apply_iceberg_partition_kv(name, v, &part_ctx, &mut part_acc);
            }
        }

        // Extract column lower_bounds / upper_bounds
        let null_counts = df.get("null_value_counts").and_then(Value::as_object);
        let nan_counts = df.get("nan_value_counts").and_then(Value::as_object);
        if let (Some(lbs), Some(ubs)) = (
            df.get("lower_bounds").and_then(Value::as_object),
            df.get("upper_bounds").and_then(Value::as_object),
        ) {
            for (key, lb_val) in lbs {
                let Some(ub_val) = ubs.get(key) else {
                    continue;
                };
                let (prop_name, ftype) = if let Ok(fid) = key.parse::<i64>() {
                    (
                        id_to_name.get(&fid).cloned().unwrap_or_else(|| key.clone()),
                        id_to_type.get(&fid).map(String::as_str),
                    )
                } else {
                    (key.clone(), None)
                };
                let nc = null_counts
                    .and_then(|m| m.get(key))
                    .and_then(Value::as_i64);
                let nan_ok = if matches!(ftype, Some("int" | "long")) {
                    true
                } else {
                    nan_counts
                        .and_then(|m| m.get(key))
                        .and_then(Value::as_i64)
                        == Some(0)
                };
                let bbox_component_proven_clean = nc == Some(0) && nan_ok;
                if let Some(sum) =
                    iceberg_bounds_to_summary(&prop_name, ftype, lb_val, ub_val, nc, nr_i64)
                {
                    match prop_name.as_str() {
                        "bbox.xmin" | "xmin" => {
                            if !bbox_component_proven_clean {
                                bbox_has_nulls = true;
                            } else if let Some(PropertyBound::Float(lo, _)) = sum.bound {
                                bbox_mins[0] = Some(lo);
                            }
                        }
                        "bbox.ymin" | "ymin" => {
                            if !bbox_component_proven_clean {
                                bbox_has_nulls = true;
                            } else if let Some(PropertyBound::Float(lo, _)) = sum.bound {
                                bbox_mins[1] = Some(lo);
                            }
                        }
                        "bbox.xmax" | "xmax" => {
                            if !bbox_component_proven_clean {
                                bbox_has_nulls = true;
                            } else if let Some(PropertyBound::Float(_, hi)) = sum.bound {
                                bbox_mins[2] = Some(hi);
                            }
                        }
                        "bbox.ymax" | "ymax" => {
                            if !bbox_component_proven_clean {
                                bbox_has_nulls = true;
                            } else if let Some(PropertyBound::Float(_, hi)) = sum.bound {
                                bbox_mins[3] = Some(hi);
                            }
                        }
                        "datetime" | "properties.datetime" => {
                            if let Some(PropertyBound::TimestampNs(a, b)) = sum.bound {
                                dt_lo = Some(a);
                                dt_hi = Some(b);
                            }
                        }
                        _ => {}
                    }
                    properties_bounds.insert(prop_name, sum);
                }
            }
        }

        let bbox_wgs84 = if num_rows == Some(0) {
            SpatialBoundEvidence::Empty
        } else if let Some(b) = df.get("bbox").and_then(parse_bbox4_ordered) {
            SpatialBoundEvidence::KnownOuterBound(b)
        } else if !bbox_has_nulls
            && let [Some(x0), Some(y0), Some(x1), Some(y1)] = bbox_mins
            && x0 <= x1
            && y0 <= y1
        {
            SpatialBoundEvidence::KnownOuterBound([x0, y0, x1, y1])
        } else {
            SpatialBoundEvidence::Unknown
        };
        let datetime_ns = match (dt_lo, dt_hi) {
            (Some(a), Some(b)) => Some((a, b)),
            _ => None,
        };

        partitions.push(PartitionSource {
            uri: part_uri,
            bbox_wgs84,
            datetime_ns,
            collections,
            properties_bounds,
            num_rows,
        });
    }

    Ok(partitions)
}

/// Returns `true` when an Iceberg manifest entry has `status` equal to `DELETED` (`2` or
/// `"DELETED"`, case-insensitive) per the Iceberg manifest schema (`0` = `EXISTING`,
/// `1` = `ADDED`, `2` = `DELETED`). Bare-file JSON entries without a `status` field return `false`.
fn iceberg_entry_is_deleted(entry: &Value) -> bool {
    match entry.get("status") {
        Some(Value::Number(n)) => n.as_i64() == Some(2),
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            trimmed.eq_ignore_ascii_case("deleted") || trimmed == "2"
        }
        _ => false,
    }
}

fn collect_iceberg_fields(
    fields: &[Value],
    prefix: &str,
    id_to_name: &mut HashMap<i64, String>,
    id_to_type: &mut HashMap<i64, String>,
) {
    for f in fields {
        let Some(fid) = f.get("id").and_then(Value::as_i64) else {
            continue;
        };
        let Some(name) = f.get("name").and_then(Value::as_str) else {
            continue;
        };
        let full = if prefix.is_empty() {
            name.to_string()
        } else {
            format!("{prefix}.{name}")
        };
        id_to_name.insert(fid, full.clone());
        if let Some(ts) = f.get("type").and_then(Value::as_str) {
            id_to_type.insert(fid, ts.to_string());
        } else if let Some(tobj) = f.get("type").and_then(Value::as_object)
            && tobj.get("type").and_then(Value::as_str) == Some("struct")
            && let Some(sub) = tobj.get("fields").and_then(Value::as_array)
        {
            collect_iceberg_fields(sub, &full, id_to_name, id_to_type);
        }
    }
}

async fn collect_iceberg_manifest_entries<S: ByteStore>(
    io: &S,
    base_uri: &str,
    is_remote: bool,
    manifests: &[Value],
    out_entries: &mut Vec<Value>,
) -> Result<(), CatalogError> {
    for m in manifests {
        if let Some(entries) = m.get("entries").or_else(|| m.get("data_files")).and_then(Value::as_array) {
            out_entries.extend(entries.iter().cloned());
            continue;
        }
        let Some(m_path) = m
            .get("manifest_path")
            .or_else(|| m.get("path"))
            .or_else(|| m.get("uri"))
            .and_then(Value::as_str)
        else {
            continue;
        };
        let m_uri = resolve_child_uri(base_uri, m_path);
        check_child_uri_allowed(is_remote, &m_uri)?;
        let bytes = io.get_bytes_capped(&m_uri, MAX_MANIFEST_BYTES).await?;
        let mv: Value = serde_json::from_slice(&bytes).map_err(|e| {
            CatalogError::BadRequest(format!("invalid Iceberg manifest JSON {m_uri:?}: {e}"))
        })?;
        if let Some(arr) = mv.as_array() {
            out_entries.extend(arr.iter().cloned());
        } else if let Some(arr) = mv
            .get("entries")
            .or_else(|| mv.get("data_files"))
            .and_then(Value::as_array)
        {
            out_entries.extend(arr.iter().cloned());
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Copy)]
struct IcebergPartitionCtx<'a> {
    spec_fields: &'a [(&'a str, i64, &'a str)],
    id_to_name: &'a HashMap<i64, String>,
    nr: Option<i64>,
}

#[derive(Debug)]
struct IcebergPartitionAcc<'a> {
    props: &'a mut HashMap<String, ColumnStatSummary>,
    collections: &'a mut Option<Vec<String>>,
    dt_lo: &'a mut Option<i128>,
    dt_hi: &'a mut Option<i128>,
}

fn apply_iceberg_partition_kv(
    key: &str,
    val: &Value,
    ctx: &IcebergPartitionCtx<'_>,
    acc: &mut IcebergPartitionAcc<'_>,
) {
    let spec_match = ctx.spec_fields.iter().find(|(n, _, _)| *n == key);
    if let Some((_, src_id, transform)) = spec_match {
        let src_name = ctx.id_to_name.get(src_id).map(String::as_str).unwrap_or(key);
        if matches!(*transform, "year" | "month" | "day")
            && matches!(src_name, "datetime" | "properties.datetime")
            && let Some(n) = val.as_i64()
        {
            // Iceberg transforms: year = years since 1970, or calendar year if >= 1900;
            // day = days since 1970-01-01.
            let range = match *transform {
                "year" => {
                    let cal_y = if n >= 1900 { n } else { 1970 + n };
                    let d0 = days_from_civil(cal_y, 1, 1) as i128 * NS_PER_DAY;
                    let d1 = days_from_civil(cal_y + 1, 1, 1) as i128 * NS_PER_DAY - 1;
                    Some((d0, d1))
                }
                "day" => {
                    let ns = (n as i128) * NS_PER_DAY;
                    Some((ns, ns + NS_PER_DAY - 1))
                }
                _ => None,
            };
            if let Some((a, b)) = range {
                *acc.dt_lo = Some(a);
                *acc.dt_hi = Some(b);
            }
        }
    }
    if key == "collection"
        && let Some(s) = val.as_str()
    {
        *acc.collections = Some(vec![s.to_string()]);
    }
    if let Some(sum) = parse_min_max_pair(key, val, val, Some(0), ctx.nr) {
        acc.props.insert(key.to_string(), sum);
    }
}

fn iceberg_bounds_to_summary(
    prop: &str,
    ftype: Option<&str>,
    lb: &Value,
    ub: &Value,
    null_count: Option<i64>,
    num_rows: Option<i64>,
) -> Option<ColumnStatSummary> {
    if matches!(ftype, Some("timestamptz" | "timestamp"))
        && let (Some(a), Some(b)) = (lb.as_i64(), ub.as_i64())
    {
        // Iceberg timestamps are microseconds since Unix epoch
        return Some(ColumnStatSummary {
            bound: Some(PropertyBound::TimestampNs(
                (a as i128) * 1_000,
                (b as i128) * 1_000,
            )),
            null_count,
            num_rows,
        });
    }
    if ftype == Some("date")
        && let (Some(a), Some(b)) = (lb.as_i64(), ub.as_i64())
    {
        return Some(ColumnStatSummary {
            bound: Some(PropertyBound::TimestampNs(
                (a as i128) * NS_PER_DAY,
                (b as i128) * NS_PER_DAY,
            )),
            null_count,
            num_rows,
        });
    }
    parse_min_max_pair(prop, lb, ub, null_count, num_rows)
}

pub(super) fn union_partition_bounds(parts: &[PartitionSource]) -> SpatialBoundEvidence {
    let mut acc = SpatialBoundEvidence::Empty;
    for p in parts {
        let ev = if p.num_rows == Some(0) {
            SpatialBoundEvidence::Empty
        } else {
            p.bbox_wgs84
        };
        acc = acc.merge(ev);
    }
    acc
}

pub(super) fn sum_partition_rows(parts: &[PartitionSource]) -> Option<usize> {
    if parts.is_empty() {
        return Some(0);
    }
    let mut total = 0usize;
    for p in parts {
        let nr = p.num_rows?;
        total = total.saturating_add(nr as usize);
    }
    Some(total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_io::{IoError, MemoryByteStore, RangeResponse};
    use serde_json::json;
    use std::sync::atomic::{AtomicU64, Ordering};

    #[derive(Clone)]
    struct NoSuffixStore(MemoryByteStore);

    impl ByteStore for NoSuffixStore {
        fn get_range(
            &self,
            uri: &str,
            offset: u64,
            len: u64,
        ) -> impl std::future::Future<Output = Result<RangeResponse, IoError>> + Send {
            self.0.get_range(uri, offset, len)
        }

        fn get_suffix(
            &self,
            _uri: &str,
            _suffix_len: u64,
        ) -> impl std::future::Future<Output = Result<Option<RangeResponse>, IoError>> + Send {
            std::future::ready(Ok(None))
        }

        fn get_size(
            &self,
            uri: &str,
        ) -> impl std::future::Future<Output = Result<Option<u64>, IoError>> + Send {
            self.0.get_size(uri)
        }

        fn get_bytes_capped(
            &self,
            uri: &str,
            max_bytes: usize,
        ) -> impl std::future::Future<Output = Result<cogzilla_io::Bytes, IoError>> + Send {
            self.0.get_bytes_capped(uri, max_bytes)
        }
    }

    struct TempDirGuard(std::path::PathBuf);

    impl TempDirGuard {
        fn new(tag: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let n = COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "cogzilla-cat-part-{}-{}-{n}",
                tag,
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn make_part(bbox: SpatialBoundEvidence, num_rows: Option<u64>) -> PartitionSource {
        PartitionSource {
            uri: "https://cdn.example/p.parquet".into(),
            bbox_wgs84: bbox,
            datetime_ns: None,
            collections: None,
            properties_bounds: HashMap::new(),
            num_rows,
        }
    }

    #[test]
    fn uri_is_remote_and_resolve_child_uri_edge_cases() {
        assert!(uri_is_remote("https://cdn.example/cat.parquet"));
        assert!(uri_is_remote("http://cdn.example/cat.parquet"));
        assert!(uri_is_remote("s3://bucket/prefix/cat.parquet"));
        assert!(uri_is_remote("gs://bucket/cat.parquet"));
        assert!(!uri_is_remote("/local/cat.parquet"));
        assert!(!uri_is_remote("file:///local/cat.parquet"));
        assert!(!uri_is_remote("relative/cat.parquet"));

        // Absolute children returned trimmed as-is
        assert_eq!(
            resolve_child_uri("https://a.example/dir/m.json", "  https://b.example/p.parquet "),
            "https://b.example/p.parquet"
        );
        assert_eq!(
            resolve_child_uri("s3://b/dir/", "/abs/p.parquet"),
            "/abs/p.parquet"
        );

        // Relative children resolved against directory or file base, stripping leading "./"
        assert_eq!(
            resolve_child_uri("s3://bucket/hive/", "./year=2024/part.parquet"),
            "s3://bucket/hive/year=2024/part.parquet"
        );
        assert_eq!(
            resolve_child_uri("https://cdn.example/cat/manifest.json", "./parts/p0.parquet"),
            "https://cdn.example/cat/parts/p0.parquet"
        );
        assert_eq!(
            resolve_child_uri("manifest.json", "p0.parquet"),
            "p0.parquet"
        );
    }

    #[test]
    fn check_child_uri_allowed_enforces_remote_local_isolation() {
        assert!(check_child_uri_allowed(true, "https://cdn.example/p.parquet").is_ok());
        assert!(check_child_uri_allowed(true, "s3://bucket/p.parquet").is_ok());
        assert!(check_child_uri_allowed(false, "/tmp/p.parquet").is_ok());
        assert!(check_child_uri_allowed(false, "file:///tmp/p.parquet").is_ok());

        for local in ["/etc/passwd", "file:///etc/passwd", "relative/part.parquet"] {
            let err = check_child_uri_allowed(true, local).unwrap_err();
            assert!(matches!(err, CatalogError::Io(IoError::Forbidden(_))));
            assert!(err.is_fatal());
        }
    }

    #[test]
    fn collect_local_hive_keys_filters_sorts_normalizes_and_caps() {
        let guard = TempDirGuard::new("hive");
        let root = &guard.0;
        std::fs::create_dir_all(root.join("year=2024/month=01")).unwrap();
        std::fs::create_dir_all(root.join("year=2024/month=02")).unwrap();
        std::fs::write(root.join("year=2024/month=02/b.geoparquet"), b"x").unwrap();
        std::fs::write(root.join("year=2024/month=01/a.parquet"), b"x").unwrap();
        std::fs::write(root.join("year=2024/month=01/ignore.json"), b"{}").unwrap();
        std::fs::write(root.join("README.txt"), b"hi").unwrap();

        let keys = collect_local_hive_keys(root.to_str().unwrap(), 100).unwrap();
        assert_eq!(
            keys,
            vec![
                "year=2024/month=01/a.parquet".to_string(),
                "year=2024/month=02/b.geoparquet".to_string(),
            ]
        );

        // file:// URI prefix works identically
        let file_uri = format!("file://{}", root.to_str().unwrap());
        assert_eq!(collect_local_hive_keys(&file_uri, 100).unwrap(), keys);

        // max_keys cap is enforced
        let capped = collect_local_hive_keys(root.to_str().unwrap(), 1).unwrap();
        assert_eq!(capped.len(), 1);
    }

    #[test]
    fn parse_hive_partition_metadata_dates_leap_years_and_custom_props() {
        // Year-only spans Jan 1 .. Dec 31 inclusive
        let (dt, cols, props) = parse_hive_partition_metadata("year=2024/part-0.parquet");
        let y24_start = days_from_civil(2024, 1, 1) as i128 * NS_PER_DAY;
        let y24_end = days_from_civil(2024, 12, 31) as i128 * NS_PER_DAY + NS_PER_DAY - 1;
        assert_eq!(dt, Some((y24_start, y24_end)));
        assert_eq!(cols, None);
        assert!(matches!(
            props.get("year").and_then(|s| s.bound.as_ref()),
            Some(PropertyBound::Int(2024, 2024))
        ));

        // Leap-year Feb vs non-leap Feb
        let (dt_leap, _, _) = parse_hive_partition_metadata("year=2024/month=2/p.parquet");
        let (dt_noleap, _, _) = parse_hive_partition_metadata("year=2023/month=2/p.parquet");
        let (l0, l1) = dt_leap.unwrap();
        let (n0, n1) = dt_noleap.unwrap();
        assert_eq!((l1 - l0 + 1) / NS_PER_DAY, 29);
        assert_eq!((n1 - n0 + 1) / NS_PER_DAY, 28);

        // Invalid calendar date (Feb 29 on non-leap year) yields dt = None
        let (dt_bad, _, _) = parse_hive_partition_metadata("year=2023/month=2/day=29/p.parquet");
        assert_eq!(dt_bad, None);

        // Out-of-range month/day ignored; explicit date= takes precedence over year/month/day
        let (dt_override, cols2, props2) = parse_hive_partition_metadata(
            "year=2024/month=13/day=0/date=2024-05-01/collection=sentinel-2-l2a/\
             eo_cloud_cover=15/gsd=10.5/bad_float=NaN/mgrs=18TXL/\
             skip=__HIVE_DEFAULT_PARTITION__/=empty/empty=/part.parquet",
        );
        let may1 = days_from_civil(2024, 5, 1) as i128 * NS_PER_DAY;
        assert_eq!(dt_override, Some((may1, may1 + NS_PER_DAY - 1)));
        assert_eq!(cols2, Some(vec!["sentinel-2-l2a".to_string()]));
        assert!(!props2.contains_key("month"));
        assert!(!props2.contains_key("day"));
        assert!(!props2.contains_key("skip"));
        assert!(!props2.contains_key("empty"));
        assert!(matches!(
            props2.get("eo_cloud_cover").and_then(|s| s.bound.as_ref()),
            Some(PropertyBound::Int(15, 15))
        ));
        assert!(matches!(
            props2.get("gsd").and_then(|s| s.bound.as_ref()),
            Some(PropertyBound::Float(lo, hi)) if (*lo - 10.5).abs() < 1e-12 && (*hi - 10.5).abs() < 1e-12
        ));
        // Non-finite float string falls back to StrValues
        assert!(matches!(
            props2.get("bad_float").and_then(|s| s.bound.as_ref()),
            Some(PropertyBound::StrValues(vals)) if vals == &["NaN"]
        ));
        assert!(matches!(
            props2.get("mgrs").and_then(|s| s.bound.as_ref()),
            Some(PropertyBound::StrValues(vals)) if vals == &["18TXL"]
        ));
    }

    #[test]
    fn parse_property_bound_value_covers_objects_arrays_scalars_and_errors() {
        // Discrete string values
        let s = parse_property_bound_value(
            "platform",
            &json!({"values": ["s2a", "s2b"], "null_count": 2}),
            Some(10),
        )
        .unwrap();
        assert!(matches!(
            s.bound,
            Some(PropertyBound::StrValues(ref vals)) if vals == &["s2a", "s2b"]
        ));
        assert_eq!(s.null_count, Some(2));
        assert_eq!(s.num_rows, Some(10));

        // lower_bound / upper_bound aliases with floats + reversed float rejection
        let f = parse_property_bound_value(
            "eo:cloud_cover",
            &json!({"lower_bound": 0.5, "upper_bound": 12.5, "null_count": 0}),
            Some(5),
        )
        .unwrap();
        assert!(matches!(
            f.bound,
            Some(PropertyBound::Float(lo, hi)) if (lo - 0.5).abs() < 1e-12 && (hi - 12.5).abs() < 1e-12
        ));
        assert!(
            parse_property_bound_value(
                "eo:cloud_cover",
                &json!({"min": 20.5, "max": 10.5}),
                None
            )
            .is_none()
        );

        // 2-element array for bools and datetime strings (date-only upper bound extends to end of day)
        let b = parse_property_bound_value("valid", &json!([false, true]), None).unwrap();
        assert!(matches!(b.bound, Some(PropertyBound::Bool(false, true))));

        let dt = parse_property_bound_value(
            "datetime",
            &json!(["2024-06-01", "2024-06-02"]),
            None,
        )
        .unwrap();
        let d1 = days_from_civil(2024, 6, 1) as i128 * NS_PER_DAY;
        let d2_end = days_from_civil(2024, 6, 2) as i128 * NS_PER_DAY + NS_PER_DAY - 1;
        assert!(matches!(
            dt.bound,
            Some(PropertyBound::TimestampNs(a, b)) if a == d1 && b == d2_end
        ));

        // Non-datetime string uses StrRange
        let sr = parse_property_bound_value("mgrs", &json!(["10S", "18T"]), None).unwrap();
        assert!(matches!(
            sr.bound,
            Some(PropertyBound::StrRange(ref a, ref b)) if a == "10S" && b == "18T"
        ));

        // Scalar literal produces tight [v, v] with null_count = 0
        let sc = parse_property_bound_value("zoom", &json!(12), Some(3)).unwrap();
        assert!(matches!(sc.bound, Some(PropertyBound::Int(12, 12))));
        assert_eq!(sc.null_count, Some(0));

        // Mismatched types rejected
        assert!(parse_property_bound_value("x", &json!([1, "two"]), None).is_none());
    }

    #[test]
    fn parse_json_manifest_valid_and_error_cases() {
        let manifest = json!({
            "bounds": [-10.0, -5.0, 20.0, 15.0],
            "assets": ["visual", "nir"],
            "partitions": [
                {
                    "uri": "part0.parquet",
                    "bbox": [-10.0, -5.0, 0.0, 5.0],
                    "datetime": "2024-06-01T00:00:00Z/2024-06-30T00:00:00Z",
                    "collections": ["s2", "l8"],
                    "num_rows": 100,
                    "properties_bounds": {
                        "eo:cloud_cover": {"min": 0, "max": 25}
                    }
                },
                {
                    "href": "./sub/part1.parquet",
                    "collection": "s2",
                    "num_rows": 50
                }
            ]
        });
        let (kind, parts, bounds, assets) =
            parse_json_manifest("https://cdn.example/cat/manifest.json", true, &manifest).unwrap();
        assert_eq!(kind, CatalogSourceKind::JsonManifest);
        assert_eq!(bounds, Some([-10.0, -5.0, 20.0, 15.0]));
        assert_eq!(assets, vec!["visual", "nir"]);
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0].uri, "https://cdn.example/cat/part0.parquet");
        assert_eq!(
            parts[0].bbox_wgs84,
            SpatialBoundEvidence::KnownOuterBound([-10.0, -5.0, 0.0, 5.0])
        );
        assert!(parts[0].datetime_ns.is_some());
        assert_eq!(
            parts[0].collections,
            Some(vec!["s2".to_string(), "l8".to_string()])
        );
        assert!(matches!(
            parts[0]
                .properties_bounds
                .get("eo:cloud_cover")
                .and_then(|s| s.bound.as_ref()),
            Some(PropertyBound::Int(0, 25))
        ));
        assert_eq!(parts[1].uri, "https://cdn.example/cat/sub/part1.parquet");
        assert_eq!(parts[1].collections, Some(vec!["s2".to_string()]));

        // Error: missing partitions array
        assert!(matches!(
            parse_json_manifest("https://cdn.example/m.json", true, &json!({})),
            Err(CatalogError::BadRequest(_))
        ));
        // Error: non-object partition item
        assert!(matches!(
            parse_json_manifest(
                "https://cdn.example/m.json",
                true,
                &json!({"partitions": ["bad"]})
            ),
            Err(CatalogError::BadRequest(_))
        ));
        // Error: missing uri/href/url/path
        assert!(matches!(
            parse_json_manifest(
                "https://cdn.example/m.json",
                true,
                &json!({"partitions": [{"num_rows": 1}]})
            ),
            Err(CatalogError::BadRequest(_))
        ));
        // Error: remote manifest referencing local path blocked by SSRF guard
        assert!(matches!(
            parse_json_manifest(
                "https://cdn.example/m.json",
                true,
                &json!({"partitions": [{"path": "/etc/passwd"}]}),
            ),
            Err(CatalogError::Io(IoError::Forbidden(_)))
        ));
    }

    #[test]
    fn is_iceberg_metadata_checks_format_version_and_table_keys() {
        assert!(is_iceberg_metadata(&json!({"format-version": 2, "snapshots": []})));
        assert!(is_iceberg_metadata(&json!({"format-version": 2, "current-snapshot-id": 1})));
        assert!(is_iceberg_metadata(&json!({"format-version": 1, "partition-spec": []})));
        assert!(is_iceberg_metadata(&json!({"format-version": 2, "partition-specs": []})));
        assert!(!is_iceberg_metadata(&json!({"snapshots": []})));
        assert!(!is_iceberg_metadata(&json!({"format-version": 2})));
    }

    #[tokio::test]
    async fn parse_iceberg_metadata_inline_bounds_transforms_and_manifests() {
        let store = MemoryByteStore::new();

        // 1) Inline data-files with nested bbox struct, timestamptz/date bounds, and partition transforms
        let meta = json!({
            "format-version": 2,
            "location": "https://cdn.example/warehouse/stac",
            "current-schema-id": 1,
            "schemas": [{
                "schema-id": 1,
                "fields": [
                    {"id": 1, "name": "datetime", "type": "timestamptz"},
                    {"id": 2, "name": "acq_date", "type": "date"},
                    {"id": 3, "name": "bbox", "type": {
                        "type": "struct",
                        "fields": [
                            {"id": 10, "name": "xmin", "type": "double"},
                            {"id": 11, "name": "ymin", "type": "double"},
                            {"id": 12, "name": "xmax", "type": "double"},
                            {"id": 13, "name": "ymax", "type": "double"}
                        ]
                    }}
                ]
            }],
            "default-spec-id": 0,
            "partition-specs": [{
                "spec-id": 0,
                "fields": [
                    {"name": "dt_year", "source-id": 1, "transform": "year"},
                    {"name": "collection", "source-id": 99, "transform": "identity"}
                ]
            }],
            "refs": {"main": {"snapshot-id": 42}},
            "snapshots": [
                {"snapshot-id": 10, "data-files": []},
                {
                    "snapshot-id": 42,
                    "data-files": [
                        {
                            "file_path": "data/p0.parquet",
                            "record_count": 25,
                            "partition": [54, "sentinel-2"],
                            "null_value_counts": {"1": 0, "2": 1, "10": 0, "11": 0, "12": 0, "13": 0},
                            "nan_value_counts": {"10": 0, "11": 0, "12": 0, "13": 0},
                            "lower_bounds": {
                                "1": 1_700_000_000_000_000i64,
                                "2": 19723,
                                "10": -5.0,
                                "11": 10.0,
                                "12": -1.0,
                                "13": 12.0
                            },
                            "upper_bounds": {
                                "1": 1_700_000_100_000_000i64,
                                "2": 19724,
                                "10": 0.0,
                                "11": 11.0,
                                "12": 4.0,
                                "13": 15.0
                            }
                        },
                        {
                            "file_path": "data/p1.parquet",
                            "record_count": 5,
                            "partition": {"dt_year": 2024, "collection": "landsat"}
                        }
                    ]
                }
            ]
        });

        let parts = parse_iceberg_metadata(
            &store,
            "https://cdn.example/warehouse/stac/metadata/v1.metadata.json",
            true,
            &meta,
        )
        .await
        .unwrap();
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0].uri, "https://cdn.example/warehouse/stac/data/p0.parquet");
        assert_eq!(parts[0].num_rows, Some(25));
        assert_eq!(
            parts[0].bbox_wgs84,
            SpatialBoundEvidence::KnownOuterBound([-5.0, 10.0, 4.0, 15.0])
        );
        assert_eq!(
            parts[0].datetime_ns,
            Some((1_700_000_000_000_000_000, 1_700_000_100_000_000_000))
        );
        assert_eq!(parts[0].collections, Some(vec!["sentinel-2".to_string()]));
        assert!(matches!(
            parts[0]
                .properties_bounds
                .get("acq_date")
                .and_then(|s| s.bound.as_ref()),
            Some(PropertyBound::TimestampNs(a, b))
                if *a == 19723 * NS_PER_DAY && *b == 19724 * NS_PER_DAY
        ));

        // Second partition gets full calendar year 2024 from dt_year transform
        let y24_start = days_from_civil(2024, 1, 1) as i128 * NS_PER_DAY;
        let y24_end = days_from_civil(2025, 1, 1) as i128 * NS_PER_DAY - 1;
        assert_eq!(parts[1].datetime_ns, Some((y24_start, y24_end)));
        assert_eq!(parts[1].collections, Some(vec!["landsat".to_string()]));

        // 2) JSON manifest-list -> JSON manifest file resolution via ByteStore
        store.insert(
            "https://cdn.example/warehouse/stac/snap-1.json",
            serde_json::to_vec(&json!({
                "manifests": [{"manifest_path": "m0.json"}]
            }))
            .unwrap(),
        );
        store.insert(
            "https://cdn.example/warehouse/stac/m0.json",
            serde_json::to_vec(&json!({
                "entries": [{"data_file": {"file_path": "data/from_manifest.parquet", "record_count": 7}}]
            }))
            .unwrap(),
        );
        let ml_meta = json!({
            "format-version": 2,
            "location": "https://cdn.example/warehouse/stac/",
            "current-snapshot-id": 1,
            "snapshots": [{"snapshot-id": 1, "manifest-list": "snap-1.json"}]
        });
        let ml_parts = parse_iceberg_metadata(
            &store,
            "https://cdn.example/warehouse/stac/metadata.json",
            true,
            &ml_meta,
        )
        .await
        .unwrap();
        assert_eq!(ml_parts.len(), 1);
        assert_eq!(
            ml_parts[0].uri,
            "https://cdn.example/warehouse/stac/data/from_manifest.parquet"
        );
        assert_eq!(ml_parts[0].num_rows, Some(7));

        // 3) Avro manifest-list rejected with clear BadRequest
        let avro_meta = json!({
            "format-version": 2,
            "location": "https://cdn.example/warehouse/stac/",
            "current-snapshot-id": 1,
            "snapshots": [{"snapshot-id": 1, "manifest-list": "snap-1.avro?sig=abc"}]
        });
        assert!(matches!(
            parse_iceberg_metadata(
                &store,
                "https://cdn.example/warehouse/stac/metadata.json",
                true,
                &avro_meta,
            )
            .await,
            Err(CatalogError::BadRequest(_))
        ));

        // 4) Empty snapshots returns empty partition list
        let empty_meta = json!({"format-version": 2, "snapshots": []});
        assert!(
            parse_iceberg_metadata(&store, "https://cdn.example/m.json", true, &empty_meta)
                .await
                .unwrap()
                .is_empty()
        );

        // 5) Remote Iceberg metadata with local location rejected
        let ssrf_meta = json!({
            "format-version": 2,
            "location": "file:///etc/",
            "snapshots": []
        });
        assert!(matches!(
            parse_iceberg_metadata(&store, "https://cdn.example/m.json", true, &ssrf_meta).await,
            Err(CatalogError::Io(IoError::Forbidden(_)))
        ));
    }

    #[tokio::test]
    async fn parse_iceberg_metadata_skips_deleted_manifest_entries() {
        let store = MemoryByteStore::new();

        // Manifest list -> JSON manifest with DELETED, ADDED, EXISTING (numeric & string), and bare-file entries
        store.insert(
            "https://cdn.example/warehouse/stac/snap-compact.json",
            serde_json::to_vec(&json!({
                "manifests": [{"manifest_path": "m-compact.json"}]
            }))
            .unwrap(),
        );
        store.insert(
            "https://cdn.example/warehouse/stac/m-compact.json",
            serde_json::to_vec(&json!({
                "entries": [
                    {
                        "status": 2,
                        "data_file": {"file_path": "data/old.parquet", "record_count": 100}
                    },
                    {
                        "status": "DELETED",
                        "data_file": {"file_path": "data/old_str.parquet", "record_count": 50}
                    },
                    {
                        "status": "deleted",
                        "data_file": {"file_path": "data/old_lower.parquet", "record_count": 25}
                    },
                    {
                        "status": 1,
                        "data_file": {"file_path": "data/replacement.parquet", "record_count": 120}
                    },
                    {
                        "status": 0,
                        "data_file": {"file_path": "data/kept.parquet", "record_count": 80}
                    },
                    {
                        "status": "ADDED",
                        "data_file": {"file_path": "data/added_str.parquet", "record_count": 10}
                    },
                    {
                        "status": "EXISTING",
                        "data_file": {"file_path": "data/existing_str.parquet", "record_count": 15}
                    },
                    {
                        "file_path": "data/bare.parquet",
                        "record_count": 3
                    },
                    {
                        "data_file": {"file_path": "data/no_status.parquet", "record_count": 4}
                    }
                ]
            }))
            .unwrap(),
        );

        let meta = json!({
            "format-version": 2,
            "location": "https://cdn.example/warehouse/stac/",
            "current-snapshot-id": 2,
            "snapshots": [{"snapshot-id": 2, "manifest-list": "snap-compact.json"}]
        });
        let parts = parse_iceberg_metadata(
            &store,
            "https://cdn.example/warehouse/stac/metadata.json",
            true,
            &meta,
        )
        .await
        .unwrap();

        let uris: Vec<&str> = parts.iter().map(|p| p.uri.as_str()).collect();
        assert_eq!(
            uris,
            vec![
                "https://cdn.example/warehouse/stac/data/replacement.parquet",
                "https://cdn.example/warehouse/stac/data/kept.parquet",
                "https://cdn.example/warehouse/stac/data/added_str.parquet",
                "https://cdn.example/warehouse/stac/data/existing_str.parquet",
                "https://cdn.example/warehouse/stac/data/bare.parquet",
                "https://cdn.example/warehouse/stac/data/no_status.parquet",
            ]
        );

        // Inline snapshot entries with DELETED + ADDED + EXISTING
        let inline_meta = json!({
            "format-version": 2,
            "location": "https://cdn.example/warehouse/stac/",
            "current-snapshot-id": 3,
            "snapshots": [{
                "snapshot-id": 3,
                "entries": [
                    {"status": 2, "data_file": {"file_path": "data/old.parquet", "record_count": 10}},
                    {"status": 1, "data_file": {"file_path": "data/replacement.parquet", "record_count": 12}},
                    {"status": 0, "data_file": {"file_path": "data/kept.parquet", "record_count": 8}},
                    {"file_path": "data/bare_inline.parquet", "record_count": 1}
                ]
            }]
        });
        let inline_parts = parse_iceberg_metadata(
            &store,
            "https://cdn.example/warehouse/stac/metadata.json",
            true,
            &inline_meta,
        )
        .await
        .unwrap();
        let inline_uris: Vec<&str> = inline_parts.iter().map(|p| p.uri.as_str()).collect();
        assert_eq!(
            inline_uris,
            vec![
                "https://cdn.example/warehouse/stac/data/replacement.parquet",
                "https://cdn.example/warehouse/stac/data/kept.parquet",
                "https://cdn.example/warehouse/stac/data/bare_inline.parquet",
            ]
        );
    }

    #[test]
    fn union_partition_bounds_and_sum_partition_rows_edge_cases() {
        assert_eq!(union_partition_bounds(&[]), SpatialBoundEvidence::Empty);
        assert_eq!(
            union_partition_bounds(&[make_part(SpatialBoundEvidence::Unknown, None)]),
            SpatialBoundEvidence::Unknown
        );
        assert_eq!(
            union_partition_bounds(&[
                make_part(SpatialBoundEvidence::KnownOuterBound([-10.0, 2.0, 5.0, 8.0]), Some(10)),
                make_part(SpatialBoundEvidence::Unknown, Some(5)),
                make_part(SpatialBoundEvidence::KnownOuterBound([-2.0, -4.0, 12.0, 6.0]), Some(20)),
            ]),
            SpatialBoundEvidence::Unknown
        );
        assert_eq!(
            union_partition_bounds(&[
                make_part(SpatialBoundEvidence::KnownOuterBound([-10.0, 2.0, 5.0, 8.0]), Some(10)),
                make_part(SpatialBoundEvidence::Empty, Some(0)),
                make_part(SpatialBoundEvidence::KnownOuterBound([-2.0, -4.0, 12.0, 6.0]), Some(20)),
            ]),
            SpatialBoundEvidence::KnownOuterBound([-10.0, -4.0, 12.0, 8.0])
        );

        assert_eq!(sum_partition_rows(&[]), Some(0));
        assert_eq!(
            sum_partition_rows(&[
                make_part(SpatialBoundEvidence::Unknown, Some(10)),
                make_part(SpatialBoundEvidence::Unknown, Some(25)),
            ]),
            Some(35)
        );
        assert_eq!(
            sum_partition_rows(&[
                make_part(SpatialBoundEvidence::Unknown, Some(10)),
                make_part(SpatialBoundEvidence::Unknown, None),
            ]),
            None
        );
    }

    #[tokio::test]
    async fn open_parquet_partition_handles_not_found_and_no_suffix_fallback() {
        let mem = MemoryByteStore::new();
        let no_suffix = NoSuffixStore(mem.clone());

        // Missing file -> NotFound via get_size() == Ok(None)
        assert!(matches!(
            open_parquet_partition(&no_suffix, "https://cdn.example/missing.parquet").await,
            Err(CatalogError::NotFound(_))
        ));

        // Valid STAC-GeoParquet opened via get_size + get_range fallback
        let (parquet_bytes, _) = super::super::test_fixtures::build_custom_stac_geoparquet(&[(
            [-10.0, -5.0, 10.0, 5.0],
            "https://cdn.example/scene.tif",
        )]);
        mem.insert("https://cdn.example/valid.parquet", parquet_bytes);

        let opened = open_parquet_partition(&no_suffix, "https://cdn.example/valid.parquet")
            .await
            .unwrap();
        assert_eq!(opened.meta.num_rows, 1);
        assert_eq!(
            opened.bounds_wgs84,
            SpatialBoundEvidence::KnownOuterBound([-10.0, -5.0, 10.0, 5.0])
        );
        assert!(opened.bbox_cols.is_some());
    }
}
