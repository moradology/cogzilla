//! Pure-Rust GeoParquet 1.0 & 1.1 `"geo"` metadata parser and spatial bbox helpers.
//!
//! Shared between the serverless STAC-GeoParquet catalog (`#716`) and `zones_url=` GeoParquet
//! zonal statistics streaming (`#784`).

use std::collections::HashMap;

use serde_json::Value;

use crate::ParquetError;
use crate::metadata::{ColumnOrder, FileMetaData, LeafColumn, PhysicalType, RowGroupMetaData};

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

/// Explicit spatial pruning evidence for a row group, file, or partition.
///
/// Distinguishes proven-empty units from units with unknown bounds so callers never
/// silently drop a nonempty unit with missing/partial statistics when aggregating bounds
/// or deciding whether a spatial query can prune a file, partition, or row group.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SpatialBoundEvidence {
    /// Unit is proven to contain zero rows and can always be skipped spatially.
    Empty,
    /// Unit has a proven outer 2D bounding box `[xmin, ymin, xmax, ymax]` covering all rows.
    /// A query disjoint from this box can safely prune the unit.
    KnownOuterBound([f64; 4]),
    /// Spatial extent cannot be proven (e.g., missing bbox columns/statistics, non-zero or
    /// unknown `null_count` on optional bbox columns, legacy `min`/`max` statistics,
    /// `ColumnOrder::Undefined`, or a nonempty child with `Unknown` bounds).
    /// Must NOT be pruned spatially.
    Unknown,
}

impl SpatialBoundEvidence {
    /// Return the proven outer `[xmin, ymin, xmax, ymax]` bound, if known.
    #[inline]
    pub fn known_outer_bound(self) -> Option<[f64; 4]> {
        match self {
            Self::KnownOuterBound(b) => Some(b),
            Self::Empty | Self::Unknown => None,
        }
    }

    /// Return `true` when this unit can be safely pruned for `query` (`[west, south, east, north]`).
    ///
    /// - [`Self::Empty`] is always pruned.
    /// - [`Self::KnownOuterBound`] is pruned when disjoint from `query`.
    /// - [`Self::Unknown`] is never pruned.
    #[inline]
    pub fn can_prune_for_query(self, query: [f64; 4]) -> bool {
        match self {
            Self::Empty => true,
            Self::KnownOuterBound([x0, y0, x1, y1]) => {
                x1 < query[0] || x0 > query[2] || y1 < query[1] || y0 > query[3]
            }
            Self::Unknown => false,
        }
    }

    /// Combine two spatial bound evidences across sibling row groups or partitions.
    ///
    /// - [`Self::Empty`] is the identity element.
    /// - [`Self::Unknown`] is absorbing (any nonempty unknown child makes the aggregate `Unknown`).
    /// - Two valid [`Self::KnownOuterBound`] values combine to their 2D union.
    #[inline]
    pub fn merge(self, other: Self) -> Self {
        match (self, other) {
            (Self::Empty, x) | (x, Self::Empty) => x,
            (Self::Unknown, _) | (_, Self::Unknown) => Self::Unknown,
            (Self::KnownOuterBound(a), Self::KnownOuterBound(b)) => {
                if a.iter().all(|v| v.is_finite())
                    && b.iter().all(|v| v.is_finite())
                    && a[0] <= a[2]
                    && a[1] <= a[3]
                    && b[0] <= b[2]
                    && b[1] <= b[3]
                {
                    Self::KnownOuterBound([
                        a[0].min(b[0]),
                        a[1].min(b[1]),
                        a[2].max(b[2]),
                        a[3].max(b[3]),
                    ])
                } else {
                    Self::Unknown
                }
            }
        }
    }
}

/// Column paths inside `columns.<col>.covering.bbox`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BboxCovering {
    pub xmin: Vec<String>,
    pub ymin: Vec<String>,
    pub xmax: Vec<String>,
    pub ymax: Vec<String>,
}

/// GeoParquet 1.1 CRS state for a geometry column (`columns.<col>.crs`).
///
/// GeoParquet 1.1 distinguishes three states:
/// - [`GeoCrsState::DefaultCrs84`]: `"crs"` key is omitted — coordinates default to `OGC:CRS84` (WGS84 lon/lat).
/// - [`GeoCrsState::Unknown`]: `"crs": null` was explicitly written — coordinate reference system is unknown.
/// - [`GeoCrsState::Declared`]: `"crs"` is a declared PROJJSON object or CRS identifier string.
#[derive(Debug, Clone, PartialEq)]
pub enum GeoCrsState {
    /// `"crs"` field was omitted; GeoParquet 1.1 defines this as default `OGC:CRS84`.
    DefaultCrs84,
    /// `"crs": null` was explicitly written; GeoParquet 1.1 defines this as an unknown CRS.
    Unknown,
    /// `"crs"` was explicitly declared (PROJJSON object or string identifier).
    Declared(GeoCrs),
}

impl GeoCrsState {
    /// Return `true` when `"crs"` was omitted and defaults to `OGC:CRS84`.
    pub fn is_default_crs84(&self) -> bool {
        matches!(self, Self::DefaultCrs84)
    }

    /// Return `true` when `"crs": null` explicitly declared an unknown CRS.
    pub fn is_unknown(&self) -> bool {
        matches!(self, Self::Unknown)
    }

    /// Return the declared [`GeoCrs`], if any.
    pub fn declared(&self) -> Option<&GeoCrs> {
        match self {
            Self::Declared(crs) => Some(crs),
            Self::DefaultCrs84 | Self::Unknown => None,
        }
    }

    /// Return `true` when coordinates are known to be geographic WGS84 lon/lat
    /// (omitted default `OGC:CRS84`, or explicitly declared `EPSG:4326` / `OGC:CRS84`).
    ///
    /// Returns `false` for [`GeoCrsState::Unknown`] and non-WGS84 declared CRSs.
    pub fn is_wgs84(&self) -> bool {
        match self {
            Self::DefaultCrs84 => true,
            Self::Unknown => false,
            Self::Declared(crs) => crs.is_wgs84(),
        }
    }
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
    /// Parse a declared GeoParquet `crs` JSON value (non-null PROJJSON object or non-empty string).
    fn parse_declared(val: &Value) -> Result<Self, &'static str> {
        match val {
            Value::String(s) => {
                let trimmed = s.trim();
                if trimmed.is_empty() {
                    return Err("empty CRS string");
                }
                let (authority, code, code_str) =
                    if let Some((auth, rest)) = trimmed.split_once(':') {
                        let c_num = rest.trim().parse::<i64>().ok();
                        (
                            Some(auth.trim().to_string()),
                            c_num,
                            Some(rest.trim().to_string()),
                        )
                    } else {
                        (None, None, Some(trimmed.to_string()))
                    };
                Ok(Self {
                    authority,
                    code,
                    code_str,
                    name: Some(trimmed.to_string()),
                    crs_type: None,
                    raw: val.clone(),
                })
            }
            Value::Object(map) => {
                if map.is_empty() {
                    return Err("empty PROJJSON object");
                }
                let id = val.get("id");
                let authority = id
                    .and_then(|i| i.get("authority"))
                    .and_then(Value::as_str)
                    .map(str::to_string);
                let code = id.and_then(|i| {
                    i.get("code").and_then(Value::as_i64).or_else(|| {
                        i.get("code")
                            .and_then(Value::as_str)
                            .and_then(|s| s.parse().ok())
                    })
                });
                let code_str = id.and_then(|i| {
                    i.get("code")
                        .and_then(Value::as_str)
                        .map(str::to_string)
                        .or_else(|| i.get("code").and_then(Value::as_i64).map(|n| n.to_string()))
                });
                let name = val.get("name").and_then(Value::as_str).map(str::to_string);
                let crs_type = val.get("type").and_then(Value::as_str).map(str::to_string);

                Ok(Self {
                    authority,
                    code,
                    code_str,
                    name,
                    crs_type,
                    raw: val.clone(),
                })
            }
            Value::Null => Err("null is not a declared CRS"),
            _ => Err("expected PROJJSON object, CRS string, or null"),
        }
    }

    /// Parse a GeoParquet `crs` JSON value.
    ///
    /// Returns `None` for JSON `null` (unknown CRS in GeoParquet 1.1) or invalid CRS JSON values.
    /// Prefer [`GeoColumnMeta::crs_state`] to distinguish omitted `"crs"` ([`GeoCrsState::DefaultCrs84`])
    /// from explicit `"crs": null` ([`GeoCrsState::Unknown`]).
    pub fn from_json(val: &Value) -> Option<Self> {
        Self::parse_declared(val).ok()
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
            let up = s.trim().to_ascii_uppercase();
            if up.contains("PROJCRS") || up.contains("PROJCS") {
                return false;
            }
            return up == "WGS 84"
                || up == "WGS84"
                || up.contains("4326")
                || up.contains("CRS84")
                || up.contains("CRS 84");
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
    /// Declared CRS when explicitly present and non-null.
    ///
    /// Prefer [`Self::crs_state`] to distinguish omitted `"crs"` ([`GeoCrsState::DefaultCrs84`])
    /// from explicit `"crs": null` ([`GeoCrsState::Unknown`]).
    pub crs: Option<GeoCrs>,
    /// Full GeoParquet 1.1 CRS state (`DefaultCrs84`, `Unknown`, or `Declared`).
    pub crs_state: GeoCrsState,
    pub bbox: Option<[f64; 4]>,
    pub covering_bbox: Option<BboxCovering>,
}

impl GeoColumnMeta {
    /// Return the GeoParquet 1.1 CRS state for this geometry column.
    pub fn crs_state(&self) -> &GeoCrsState {
        &self.crs_state
    }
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

/// Parse a 2D (`[xmin, ymin, xmax, ymax]`) or 3D (`[xmin, ymin, zmin, xmax, ymax, zmax]`) JSON
/// bbox array into finite 2D `[xmin, ymin, xmax, ymax]` coordinates.
pub fn parse_bbox_json(v: &Value) -> Option<[f64; 4]> {
    let arr = v.as_array()?;
    let coords = match arr.len() {
        4 => [
            arr[0].as_f64()?,
            arr[1].as_f64()?,
            arr[2].as_f64()?,
            arr[3].as_f64()?,
        ],
        6 => [
            arr[0].as_f64()?,
            arr[1].as_f64()?,
            arr[3].as_f64()?,
            arr[4].as_f64()?,
        ],
        _ => return None,
    };
    coords.iter().all(|x| x.is_finite()).then_some(coords)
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
            let crs_state = match col.get("crs") {
                None => GeoCrsState::DefaultCrs84,
                Some(Value::Null) => GeoCrsState::Unknown,
                Some(crs_val) => {
                    let parsed = GeoCrs::parse_declared(crs_val).map_err(|msg| {
                        ParquetError::Format(format!(
                            "invalid GeoParquet 'crs' metadata for column {col_name:?}: {msg}"
                        ))
                    })?;
                    GeoCrsState::Declared(parsed)
                }
            };
            let crs = crs_state.declared().cloned();
            let bbox = col.get("bbox").and_then(parse_bbox_json);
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
                    crs_state,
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

fn extract_rg_bbox_evidence_inner(
    rg: &RowGroupMetaData,
    bbox_cols: Option<BboxCols>,
    leaves: &[LeafColumn],
    column_order: impl Fn(usize) -> ColumnOrder,
) -> SpatialBoundEvidence {
    if rg.num_rows <= 0 {
        return SpatialBoundEvidence::Empty;
    }
    let Some(bb) = bbox_cols else {
        return SpatialBoundEvidence::Unknown;
    };
    let stat_for = |li: usize| -> Option<(f64, f64)> {
        let cm = rg.columns.get(li)?.meta_data.as_ref()?;
        let st = cm.statistics.as_ref()?;
        let leaf = leaves.get(li)?;
        // If any row in this non-empty row group may have a null bbox value, that row
        // could still carry a valid geometry requiring WKB inspection, so we cannot prune
        // the row group from non-null bbox statistics alone.
        let proven_no_nulls = match st.null_count {
            Some(0) => true,
            Some(_) => false,
            None => leaf.max_def_level == 0,
        };
        if !proven_no_nulls {
            return None;
        }
        // For floating-point bbox columns, Parquet excludes NaN from min_value/max_value.
        // Per PARQUET-2249, an absent nan_count means NaNs may be present, and a row with a
        // NaN bbox component falls back to WKB inspection at query time; require proven
        // nan_count == Some(0) before promoting to KnownOuterBound.
        if matches!(leaf.physical_type, PhysicalType::Float | PhysicalType::Double)
            && st.nan_count != Some(0)
        {
            return None;
        }
        st.min_max_f64(leaf, column_order(li))
    };
    let Some((xmin, _)) = stat_for(bb.xmin) else {
        return SpatialBoundEvidence::Unknown;
    };
    let Some((ymin, _)) = stat_for(bb.ymin) else {
        return SpatialBoundEvidence::Unknown;
    };
    let Some((_, xmax)) = stat_for(bb.xmax) else {
        return SpatialBoundEvidence::Unknown;
    };
    let Some((_, ymax)) = stat_for(bb.ymax) else {
        return SpatialBoundEvidence::Unknown;
    };
    if xmin > xmax || ymin > ymax {
        return SpatialBoundEvidence::Unknown;
    }
    SpatialBoundEvidence::KnownOuterBound([xmin, ymin, xmax, ymax])
}

/// Extract explicit per-RowGroup [`SpatialBoundEvidence`] from `bbox` column chunk statistics.
///
/// Prefer [`extract_rg_bbox_evidence_with_meta`] when a full [`FileMetaData`] is available so
/// explicit `ColumnOrder::Undefined` entries are also treated as [`SpatialBoundEvidence::Unknown`].
pub fn extract_rg_bbox_evidence(
    rg: &RowGroupMetaData,
    bbox_cols: Option<BboxCols>,
    leaves: &[LeafColumn],
) -> SpatialBoundEvidence {
    extract_rg_bbox_evidence_inner(rg, bbox_cols, leaves, |_| ColumnOrder::TypeDefinedOrder)
}

/// Extract explicit per-RowGroup [`SpatialBoundEvidence`] from `bbox` column chunk statistics,
/// enforcing `FileMetaData::column_order` (`ColumnOrder::TypeDefinedOrder`), requiring proven
/// zero nulls on optional bbox columns, and rejecting legacy `min`/`max` or inverted statistics.
pub fn extract_rg_bbox_evidence_with_meta(
    rg: &RowGroupMetaData,
    bbox_cols: Option<BboxCols>,
    meta: &FileMetaData,
) -> SpatialBoundEvidence {
    extract_rg_bbox_evidence_inner(rg, bbox_cols, &meta.leaves, |li| meta.column_order(li))
}

/// Extract per-RowGroup `[xmin, ymin, xmax, ymax]` bounds from `bbox` column chunk statistics,
/// returning `None` for empty/null-bearing RowGroups, legacy `min`/`max` statistics, or
/// non-finite/inverted statistics.
///
/// Prefer [`extract_rg_bbox_evidence_with_meta`] (or [`extract_rg_bbox_stat_with_meta`]) when a
/// full [`FileMetaData`] is available so explicit `ColumnOrder::Undefined` entries are rejected.
pub fn extract_rg_bbox_stat(
    rg: &RowGroupMetaData,
    bbox_cols: Option<BboxCols>,
    leaves: &[LeafColumn],
) -> Option<RowGroupBboxStat> {
    extract_rg_bbox_evidence(rg, bbox_cols, leaves)
        .known_outer_bound()
        .map(|[xmin, ymin, xmax, ymax]| RowGroupBboxStat {
            xmin,
            ymin,
            xmax,
            ymax,
        })
}

/// Extract per-RowGroup `[xmin, ymin, xmax, ymax]` bounds from `bbox` column chunk statistics,
/// enforcing `FileMetaData::column_order` (`ColumnOrder::TypeDefinedOrder`), rejecting legacy
/// `min`/`max` statistics, empty/null-bearing RowGroups, and non-finite/inverted bounds.
pub fn extract_rg_bbox_stat_with_meta(
    rg: &RowGroupMetaData,
    bbox_cols: Option<BboxCols>,
    meta: &FileMetaData,
) -> Option<RowGroupBboxStat> {
    extract_rg_bbox_evidence_with_meta(rg, bbox_cols, meta)
        .known_outer_bound()
        .map(|[xmin, ymin, xmax, ymax]| RowGroupBboxStat {
            xmin,
            ymin,
            xmax,
            ymax,
        })
}

/// Aggregate file-wide or partition-wide [`SpatialBoundEvidence`] across child units.
///
/// Empty children are ignored; any nonempty child with [`SpatialBoundEvidence::Unknown`] makes
/// the aggregate [`SpatialBoundEvidence::Unknown`].
pub fn aggregate_spatial_bounds(evidence: &[SpatialBoundEvidence]) -> SpatialBoundEvidence {
    evidence
        .iter()
        .copied()
        .fold(SpatialBoundEvidence::Empty, SpatialBoundEvidence::merge)
}

/// Aggregate file-wide `[xmin, ymin, xmax, ymax]` bounds from per-RowGroup bbox statistics.
///
/// Returns `None` if `stats` is empty or if any entry is `None` (since `None` cannot distinguish
/// an empty row group from a non-empty row group with unknown bounds). Prefer
/// [`aggregate_spatial_bounds`] with [`SpatialBoundEvidence`].
pub fn aggregate_rg_bounds(stats: &[Option<RowGroupBboxStat>]) -> Option<[f64; 4]> {
    let mut acc = SpatialBoundEvidence::Empty;
    for st in stats {
        let Some(st) = st else {
            return None;
        };
        acc = acc.merge(SpatialBoundEvidence::KnownOuterBound([
            st.xmin, st.ymin, st.xmax, st.ymax,
        ]));
    }
    acc.known_outer_bound()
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

    #[test]
    fn crs_is_wgs84_rejects_utm_without_epsg_id_and_accepts_4326_and_crs84() {
        // ProjectedCRS without an id block (only type + name containing "WGS 84")
        let utm_no_id = serde_json::json!({
            "type": "ProjectedCRS",
            "name": "WGS 84 / UTM zone 33N"
        });
        assert!(!GeoCrs::from_json(&utm_no_id).unwrap().is_wgs84());

        // Raw string containing "WGS 84" for a projected CRS
        let utm_str = serde_json::json!("WGS 84 / UTM zone 33N");
        assert!(!GeoCrs::from_json(&utm_str).unwrap().is_wgs84());

        // WKT2 projected CRS embedding base EPSG:4326
        let utm_wkt = serde_json::json!(
            r#"PROJCRS["WGS 84 / UTM zone 33N",BASEGEOGCRS["WGS 84",ID["EPSG",4326]]]"#
        );
        assert!(!GeoCrs::from_json(&utm_wkt).unwrap().is_wgs84());

        // Accepted geographic WGS84 representations
        for ok in [
            serde_json::json!("EPSG:4326"),
            serde_json::json!("OGC:CRS84"),
            serde_json::json!("CRS84"),
            serde_json::json!({
                "type": "GeographicCRS",
                "name": "WGS 84",
                "id": { "authority": "EPSG", "code": 4326 }
            }),
            serde_json::json!({
                "type": "GeographicCRS",
                "name": "WGS 84 (CRS84)",
                "id": { "authority": "OGC", "code": "CRS84" }
            }),
        ] {
            assert!(
                GeoCrs::from_json(&ok).unwrap().is_wgs84(),
                "expected {ok} to be accepted as WGS84"
            );
        }
    }

    #[test]
    fn extract_rg_bbox_stat_rejects_legacy_all_null_empty_and_undefined_order() {
        use crate::metadata::{
            ColumnChunkMetaData, ColumnMetaData, ColumnStats, CompressionCodec,
        };

        let make_leaf = |idx: usize, name: &str| LeafColumn {
            leaf_index: idx,
            path: vec!["bbox".to_string(), name.to_string()],
            physical_type: PhysicalType::Double,
            type_length: None,
            max_def_level: 1,
            max_rep_level: 0,
            converted_type: None,
            logical_type: None,
        };
        let leaves = vec![
            make_leaf(0, "xmin"),
            make_leaf(1, "ymin"),
            make_leaf(2, "xmax"),
            make_leaf(3, "ymax"),
        ];
        let bbox_cols = Some(BboxCols {
            xmin: 0,
            ymin: 1,
            xmax: 2,
            ymax: 3,
        });

        let make_col = |lo: f64, hi: f64, null_count: Option<i64>, is_legacy: bool| {
            ColumnChunkMetaData {
                file_path: None,
                file_offset: 0,
                meta_data: Some(ColumnMetaData {
                    physical_type: PhysicalType::Double,
                    encodings: vec![],
                    path_in_schema: vec![],
                    codec: CompressionCodec::Uncompressed,
                    num_values: 2,
                    total_uncompressed_size: 16,
                    total_compressed_size: 16,
                    data_page_offset: 0,
                    index_page_offset: None,
                    dictionary_page_offset: None,
                    statistics: Some(ColumnStats {
                        min_value: Some(lo.to_le_bytes().to_vec()),
                        max_value: Some(hi.to_le_bytes().to_vec()),
                        null_count,
                        nan_count: Some(0),
                        is_legacy_min_max: is_legacy,
                    }),
                }),
            }
        };

        let make_rg = |num_rows: i64, null_count: Option<i64>, is_legacy: bool| RowGroupMetaData {
            columns: vec![
                make_col(-10.0, -5.0, null_count, is_legacy),
                make_col(20.0, 25.0, null_count, is_legacy),
                make_col(5.0, 10.0, null_count, is_legacy),
                make_col(30.0, 35.0, null_count, is_legacy),
            ],
            total_byte_size: 64,
            num_rows,
        };

        // Valid modern stats succeed
        let valid_rg = make_rg(2, Some(0), false);
        assert_eq!(
            extract_rg_bbox_stat(&valid_rg, bbox_cols, &leaves),
            Some(RowGroupBboxStat {
                xmin: -10.0,
                ymin: 20.0,
                xmax: 10.0,
                ymax: 35.0,
            })
        );

        // Legacy min/max stats are rejected
        let legacy_rg = make_rg(2, Some(0), true);
        assert_eq!(extract_rg_bbox_stat(&legacy_rg, bbox_cols, &leaves), None);

        // All-null row group is rejected
        let all_null_rg = make_rg(2, Some(2), false);
        assert_eq!(extract_rg_bbox_stat(&all_null_rg, bbox_cols, &leaves), None);

        // Empty row group is rejected
        let empty_rg = make_rg(0, Some(0), false);
        assert_eq!(extract_rg_bbox_stat(&empty_rg, bbox_cols, &leaves), None);

        // Explicit ColumnOrder::Undefined is rejected by extract_rg_bbox_stat_with_meta
        let meta_undef = FileMetaData {
            version: 2,
            schema: vec![],
            leaves: leaves.clone(),
            num_rows: 2,
            row_groups: vec![valid_rg.clone()],
            key_value_metadata: HashMap::new(),
            column_orders: vec![ColumnOrder::Undefined; 4],
        };
        assert_eq!(
            extract_rg_bbox_stat_with_meta(&valid_rg, bbox_cols, &meta_undef),
            None
        );

        // Explicit ColumnOrder::TypeDefinedOrder is accepted
        let meta_ok = FileMetaData {
            column_orders: vec![ColumnOrder::TypeDefinedOrder; 4],
            ..meta_undef.clone()
        };
        assert!(extract_rg_bbox_stat_with_meta(&valid_rg, bbox_cols, &meta_ok).is_some());

        // Partial null_count > 0 or unknown null_count on optional bbox columns must yield Unknown
        let partial_null_rg = make_rg(2, Some(1), false);
        assert_eq!(
            extract_rg_bbox_evidence_with_meta(&partial_null_rg, bbox_cols, &meta_ok),
            SpatialBoundEvidence::Unknown
        );
        let unknown_null_rg = make_rg(2, None, false);
        assert_eq!(
            extract_rg_bbox_evidence_with_meta(&unknown_null_rg, bbox_cols, &meta_ok),
            SpatialBoundEvidence::Unknown
        );

        // Floating bbox columns with nan_count > 0 or omitted nan_count must yield Unknown
        let mut nonzero_nan_rg = valid_rg.clone();
        nonzero_nan_rg.columns[0]
            .meta_data
            .as_mut()
            .unwrap()
            .statistics
            .as_mut()
            .unwrap()
            .nan_count = Some(1);
        assert_eq!(
            extract_rg_bbox_evidence_with_meta(&nonzero_nan_rg, bbox_cols, &meta_ok),
            SpatialBoundEvidence::Unknown
        );
        let mut missing_nan_rg = valid_rg.clone();
        missing_nan_rg.columns[0]
            .meta_data
            .as_mut()
            .unwrap()
            .statistics
            .as_mut()
            .unwrap()
            .nan_count = None;
        assert_eq!(
            extract_rg_bbox_evidence_with_meta(&missing_nan_rg, bbox_cols, &meta_ok),
            SpatialBoundEvidence::Unknown
        );

        // Required bbox columns (max_def_level == 0) cannot have nulls even when null_count is omitted
        let req_leaves: Vec<LeafColumn> = leaves
            .iter()
            .cloned()
            .map(|mut l| {
                l.max_def_level = 0;
                l
            })
            .collect();
        let meta_req = FileMetaData {
            leaves: req_leaves,
            ..meta_ok.clone()
        };
        assert_eq!(
            extract_rg_bbox_evidence_with_meta(&unknown_null_rg, bbox_cols, &meta_req),
            SpatialBoundEvidence::KnownOuterBound([-10.0, 20.0, 10.0, 35.0])
        );

        // Empty row group yields SpatialBoundEvidence::Empty
        assert_eq!(
            extract_rg_bbox_evidence_with_meta(&empty_rg, bbox_cols, &meta_ok),
            SpatialBoundEvidence::Empty
        );

        // ColumnOrder::Undefined yields SpatialBoundEvidence::Unknown
        assert_eq!(
            extract_rg_bbox_evidence_with_meta(&valid_rg, bbox_cols, &meta_undef),
            SpatialBoundEvidence::Unknown
        );

        // Aggregation: Empty is identity, Unknown is absorbing
        let known_a = SpatialBoundEvidence::KnownOuterBound([0.0, 0.0, 5.0, 5.0]);
        let known_b = SpatialBoundEvidence::KnownOuterBound([2.0, -1.0, 8.0, 3.0]);
        assert_eq!(
            aggregate_spatial_bounds(&[known_a, SpatialBoundEvidence::Empty, known_b]),
            SpatialBoundEvidence::KnownOuterBound([0.0, -1.0, 8.0, 5.0])
        );
        assert_eq!(
            aggregate_spatial_bounds(&[known_a, SpatialBoundEvidence::Unknown]),
            SpatialBoundEvidence::Unknown
        );
        assert_eq!(
            aggregate_spatial_bounds(&[]),
            SpatialBoundEvidence::Empty
        );
        assert!(!SpatialBoundEvidence::Unknown.can_prune_for_query([100.0, 100.0, 101.0, 101.0]));
        assert!(SpatialBoundEvidence::Empty.can_prune_for_query([0.0, 0.0, 1.0, 1.0]));
        assert!(known_a.can_prune_for_query([10.0, 10.0, 11.0, 11.0]));
        assert!(!known_a.can_prune_for_query([5.0, 5.0, 6.0, 6.0]));

        // Legacy aggregate_rg_bounds returns None when any entry is None
        let st_a = RowGroupBboxStat {
            xmin: 0.0,
            ymin: 0.0,
            xmax: 5.0,
            ymax: 5.0,
        };
        assert_eq!(aggregate_rg_bounds(&[Some(st_a), None]), None);
        assert_eq!(aggregate_rg_bounds(&[Some(st_a)]), Some([0.0, 0.0, 5.0, 5.0]));
    }
}
