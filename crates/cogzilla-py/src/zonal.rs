//! Vector label burning (`burn_zones`), zonal statistics (`zonal_stats`),
//! and Arrow C Stream [`PyTable`] (zero `unsafe`).

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use cogzilla_io::zones::{ZoneFeature, ZoneGeometry, ZoneValue};
use cogzilla_io::{ByteStore, wkb_to_zone_geometry};
use cogzilla_proj::CrsModel;
use cogzilla_tiler::{
    DatasetReader, ReadOpts, ZoneStatsRecord, ZoneStreamOptions, burn_zones_to_geobox,
    compute_dataset_polygon_stats, compute_dataset_zone_stats, open_zone_stream,
};
use cogzilla_zonal::{
    BurnMerge, BurnMode, PolygonMask, StatsOptions, compute_f32_band_stats, extract_geojson_crs,
    zone_value_to_json,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::arrow_ffi::{
    ArrowColumn, ArrowColumnData, ArrowTable, arrow_table_to_c_stream_capsule,
    read_arrow_c_stream_wkb,
};
use crate::context::{PyContext, resolve_context};
use crate::error::{io_err, tiler_err};
use crate::ffi_buffer::burned_labels_to_numpy;
use crate::geobox::{PyGeoBox, parse_crs};
use crate::readers::{PyDatasetReader, build_read_opts};

/// Convert a [`serde_json::Value`] into a native Python object (`None`, `bool`, `int`, `float`,
/// `str`, `list`, `dict`).
pub fn json_to_py(py: Python<'_>, val: &serde_json::Value) -> PyResult<Py<PyAny>> {
    match val {
        serde_json::Value::Null => Ok(py.None()),
        serde_json::Value::Bool(b) => Ok(b.into_pyobject(py)?.to_owned().into_any().unbind()),
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(i.into_pyobject(py)?.into_any().unbind())
            } else if let Some(u) = n.as_u64() {
                Ok(u.into_pyobject(py)?.into_any().unbind())
            } else if let Some(f) = n.as_f64() {
                Ok(f.into_pyobject(py)?.into_any().unbind())
            } else {
                Ok(py.None())
            }
        }
        serde_json::Value::String(s) => Ok(s.into_pyobject(py)?.into_any().unbind()),
        serde_json::Value::Array(arr) => {
            let list = PyList::empty(py);
            for item in arr {
                list.append(json_to_py(py, item)?)?;
            }
            Ok(list.into_any().unbind())
        }
        serde_json::Value::Object(map) => {
            let dict = PyDict::new(py);
            for (k, v) in map {
                dict.set_item(k, json_to_py(py, v)?)?;
            }
            Ok(dict.into_any().unbind())
        }
    }
}

/// Convert a Python object (e.g. `dict` / `list` / scalar) to [`serde_json::Value`] via Python's
/// `json.dumps`.
pub fn py_to_json(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<serde_json::Value> {
    let json_mod = py.import("json")?;
    let dumped: String = json_mod.call_method1("dumps", (obj,))?.extract()?;
    serde_json::from_str(&dumped)
        .map_err(|e| PyValueError::new_err(format!("failed to serialize Python object as JSON: {e}")))
}

/// Tabular output from `zonal_stats` and `Catalog.search` implementing the Arrow PyCapsule
/// Interface (`__arrow_c_stream__`) and `.to_dicts()`.
///
/// Materializes typed Arrow column buffers from JSON row records and retains both so
/// `__arrow_c_stream__` and `.to_dicts()` can be called repeatedly.
#[pyclass(name = "Table")]
#[derive(Clone)]
pub struct PyTable {
    pub arrow: Arc<ArrowTable>,
    pub rows: Vec<serde_json::Map<String, serde_json::Value>>,
}

impl PyTable {
    /// Build a [`PyTable`] from a list of JSON row objects, inferring typed Arrow columns
    /// (`Int64`, `Float64`, `Bool`, or `Utf8` fallback).
    pub fn from_json_rows(rows: Vec<serde_json::Map<String, serde_json::Value>>) -> Self {
        let num_rows = rows.len();
        let mut col_names: Vec<String> = Vec::new();
        for row in &rows {
            for k in row.keys() {
                if !col_names.contains(k) {
                    col_names.push(k.clone());
                }
            }
        }

        #[derive(Clone, Copy, PartialEq, Eq)]
        enum ColKind {
            Unknown,
            Bool,
            Int64,
            Float64,
            Utf8,
        }

        let mut columns = Vec::with_capacity(col_names.len());
        for name in col_names {
            let mut kind = ColKind::Unknown;
            for row in &rows {
                let Some(val) = row.get(&name) else { continue };
                match val {
                    serde_json::Value::Null => {}
                    serde_json::Value::Bool(_) => {
                        kind = match kind {
                            ColKind::Unknown | ColKind::Bool => ColKind::Bool,
                            _ => ColKind::Utf8,
                        };
                    }
                    serde_json::Value::Number(n) => {
                        if n.is_i64() {
                            kind = match kind {
                                ColKind::Unknown | ColKind::Int64 => ColKind::Int64,
                                ColKind::Float64 => ColKind::Float64,
                                _ => ColKind::Utf8,
                            };
                        } else {
                            kind = match kind {
                                ColKind::Unknown | ColKind::Int64 | ColKind::Float64 => {
                                    ColKind::Float64
                                }
                                _ => ColKind::Utf8,
                            };
                        }
                    }
                    _ => {
                        kind = ColKind::Utf8;
                    }
                }
            }

            let data = match kind {
                ColKind::Bool => ArrowColumnData::Bool(
                    rows.iter()
                        .map(|r| r.get(&name).and_then(|v| v.as_bool()))
                        .collect(),
                ),
                ColKind::Int64 => ArrowColumnData::Int64(
                    rows.iter()
                        .map(|r| r.get(&name).and_then(|v| v.as_i64()))
                        .collect(),
                ),
                ColKind::Float64 => ArrowColumnData::Float64(
                    rows.iter()
                        .map(|r| r.get(&name).and_then(|v| v.as_f64()))
                        .collect(),
                ),
                ColKind::Unknown | ColKind::Utf8 => ArrowColumnData::Utf8(
                    rows.iter()
                        .map(|r| match r.get(&name) {
                            None | Some(serde_json::Value::Null) => None,
                            Some(serde_json::Value::String(s)) => Some(s.clone()),
                            Some(other) => Some(other.to_string()),
                        })
                        .collect(),
                ),
            };
            columns.push(ArrowColumn { name, data });
        }

        Self {
            arrow: Arc::new(ArrowTable::new(num_rows, columns)),
            rows,
        }
    }
}

#[pymethods]
impl PyTable {
    /// Arrow PyCapsule Interface: returns `PyCapsule("arrow_array_stream")` exporting the
    /// materialized Arrow column buffers for `pyarrow.table(tbl)`, `polars.from_arrow(tbl)`, etc.
    #[pyo3(signature = (requested_schema=None))]
    fn __arrow_c_stream__(
        &self,
        py: Python<'_>,
        requested_schema: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let _ = requested_schema;
        arrow_table_to_c_stream_capsule(py, Arc::clone(&self.arrow))
    }

    /// Return rows as a Python `list[dict]`.
    fn to_dicts(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let list = PyList::empty(py);
        for row in &self.rows {
            let dict = PyDict::new(py);
            for (k, v) in row {
                dict.set_item(k, json_to_py(py, v)?)?;
            }
            list.append(dict)?;
        }
        Ok(list.into_any().unbind())
    }

    #[getter]
    fn column_names(&self) -> Vec<String> {
        self.arrow.columns.iter().map(|c| c.name.clone()).collect()
    }

    fn __len__(&self) -> usize {
        self.rows.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "Table(rows={}, columns={:?})",
            self.rows.len(),
            self.column_names()
        )
    }
}

// ---------------------------------------------------------------------------
// GeoJSON -> ZoneFeature conversion
// ---------------------------------------------------------------------------

fn json_to_zone_value(val: &serde_json::Value) -> ZoneValue {
    match val {
        serde_json::Value::Null => ZoneValue::Null,
        serde_json::Value::Bool(b) => ZoneValue::Bool(*b),
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                ZoneValue::Int(i)
            } else if let Some(u) = n.as_u64() {
                ZoneValue::UInt(u)
            } else if let Some(f) = n.as_f64() {
                ZoneValue::Float(f)
            } else {
                ZoneValue::Null
            }
        }
        serde_json::Value::String(s) => ZoneValue::String(s.clone()),
        other => ZoneValue::String(other.to_string()),
    }
}

fn parse_xy_pair(v: &serde_json::Value) -> Option<[f64; 2]> {
    let arr = v.as_array()?;
    if arr.len() < 2 {
        return None;
    }
    Some([arr[0].as_f64()?, arr[1].as_f64()?])
}

fn parse_ring(v: &serde_json::Value) -> Vec<[f64; 2]> {
    v.as_array()
        .map(|a| a.iter().filter_map(parse_xy_pair).collect())
        .unwrap_or_default()
}

fn parse_polygon_rings(v: &serde_json::Value) -> Vec<Vec<[f64; 2]>> {
    v.as_array()
        .map(|a| a.iter().map(parse_ring).collect())
        .unwrap_or_default()
}

fn json_to_zone_geometry(geom: &serde_json::Value) -> ZoneGeometry {
    let Some(obj) = geom.as_object() else {
        return ZoneGeometry::Null;
    };
    let gtype = obj.get("type").and_then(|v| v.as_str()).unwrap_or("");
    let coords = obj.get("coordinates");
    match gtype {
        "Point" => coords
            .and_then(parse_xy_pair)
            .map(ZoneGeometry::Point)
            .unwrap_or(ZoneGeometry::Null),
        "MultiPoint" => coords
            .map(|c| ZoneGeometry::MultiPoint(parse_ring(c)))
            .unwrap_or(ZoneGeometry::Null),
        "LineString" => coords
            .map(|c| ZoneGeometry::LineString(parse_ring(c)))
            .unwrap_or(ZoneGeometry::Null),
        "MultiLineString" => coords
            .map(|c| ZoneGeometry::MultiLineString(parse_polygon_rings(c)))
            .unwrap_or(ZoneGeometry::Null),
        "Polygon" => coords
            .map(|c| ZoneGeometry::Polygon(parse_polygon_rings(c)))
            .unwrap_or(ZoneGeometry::Null),
        "MultiPolygon" => coords
            .and_then(|c| c.as_array())
            .map(|polys| {
                ZoneGeometry::MultiPolygon(polys.iter().map(parse_polygon_rings).collect())
            })
            .unwrap_or(ZoneGeometry::Null),
        "GeometryCollection" => obj
            .get("geometries")
            .and_then(|g| g.as_array())
            .map(|geoms| {
                ZoneGeometry::GeometryCollection(geoms.iter().map(json_to_zone_geometry).collect())
            })
            .unwrap_or(ZoneGeometry::Null),
        _ => ZoneGeometry::Null,
    }
}

fn geojson_value_to_zone_features(
    val: &serde_json::Value,
) -> Result<(Vec<ZoneFeature>, Option<CrsModel>), String> {
    let crs = extract_geojson_crs(val).map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    match val.get("type").and_then(|v| v.as_str()) {
        Some("FeatureCollection") => {
            let feats = val
                .get("features")
                .and_then(|v| v.as_array())
                .ok_or_else(|| "FeatureCollection missing 'features' array".to_string())?;
            for (idx, f) in feats.iter().enumerate() {
                let geom = f
                    .get("geometry")
                    .map(json_to_zone_geometry)
                    .unwrap_or(ZoneGeometry::Null);
                let mut props = BTreeMap::new();
                if let Some(map) = f.get("properties").and_then(|p| p.as_object()) {
                    for (k, v) in map {
                        props.insert(k.clone(), json_to_zone_value(v));
                    }
                }
                let id = f
                    .get("id")
                    .map(json_to_zone_value)
                    .or(Some(ZoneValue::UInt(idx as u64)));
                out.push(ZoneFeature {
                    id,
                    geometry: geom,
                    properties: props,
                    srid: None,
                });
            }
        }
        Some("Feature") => {
            let geom = val
                .get("geometry")
                .map(json_to_zone_geometry)
                .unwrap_or(ZoneGeometry::Null);
            let mut props = BTreeMap::new();
            if let Some(map) = val.get("properties").and_then(|p| p.as_object()) {
                for (k, v) in map {
                    props.insert(k.clone(), json_to_zone_value(v));
                }
            }
            let id = val.get("id").map(json_to_zone_value);
            out.push(ZoneFeature {
                id,
                geometry: geom,
                properties: props,
                srid: None,
            });
        }
        Some(_) => {
            out.push(ZoneFeature {
                id: None,
                geometry: json_to_zone_geometry(val),
                properties: BTreeMap::new(),
                srid: None,
            });
        }
        None => return Err("GeoJSON object missing 'type' field".to_string()),
    }
    Ok((out, crs))
}

/// Burn vector zones onto a `GeoBox` grid, returning a read-only NumPy array backed by the
/// Rust `BurnedLabels` buffer (`(H, W)` `int32`/`uint32` or `(K, H, W)` `float32`).
#[pyfunction]
#[pyo3(signature = (
    geobox,
    zones,
    attribute=None,
    mode="class_id",
    all_touched=false,
    background=0,
    fill_value=1,
    num_classes=1,
    class_map=None,
    source_crs=None,
    ctx=None
))]
#[allow(clippy::too_many_arguments)]
pub fn burn_zones(
    py: Python<'_>,
    geobox: &PyGeoBox,
    zones: &Bound<'_, PyAny>,
    attribute: Option<String>,
    mode: &str,
    all_touched: bool,
    background: i32,
    fill_value: i32,
    num_classes: usize,
    class_map: Option<HashMap<String, i32>>,
    source_crs: Option<&str>,
    ctx: Option<&PyContext>,
) -> PyResult<Py<PyAny>> {
    let explicit_crs = source_crs.map(parse_crs).transpose()?;
    let (features, detected_crs): (Vec<ZoneFeature>, Option<CrsModel>) =
        if zones.hasattr("__arrow_c_stream__")? {
            let wkb_rows = read_arrow_c_stream_wkb(zones, attribute.as_deref())?;
            let mut feats = Vec::with_capacity(wkb_rows.len());
            for (idx, row) in wkb_rows.into_iter().enumerate() {
                let geom = match row.wkb {
                    Some(bytes) if !bytes.is_empty() => wkb_to_zone_geometry(&bytes)
                        .map_err(|e| PyValueError::new_err(format!("invalid WKB at row {idx}: {e}")))?
                        .0,
                    _ => ZoneGeometry::Null,
                };
                let mut props = BTreeMap::new();
                if let Some(ref attr_name) = attribute {
                    if let Some(i) = row.attr_i64 {
                        props.insert(attr_name.clone(), ZoneValue::Int(i));
                    } else if let Some(s) = row.attr_str {
                        props.insert(attr_name.clone(), ZoneValue::String(s));
                    } else {
                        props.insert(attr_name.clone(), ZoneValue::Null);
                    }
                }
                feats.push(ZoneFeature {
                    id: Some(ZoneValue::UInt(idx as u64)),
                    geometry: geom,
                    properties: props,
                    srid: None,
                });
            }
            (feats, None)
        } else if let Ok(s) = zones.extract::<String>() {
            let trimmed = s.trim();
            if trimmed.starts_with('{') {
                let val: serde_json::Value = serde_json::from_str(trimmed)
                    .map_err(|e| PyValueError::new_err(format!("invalid GeoJSON string: {e}")))?;
                geojson_value_to_zone_features(&val).map_err(PyValueError::new_err)?
            } else {
                let context = resolve_context(ctx)?;
                let tiler = context.tiler().map_err(PyValueError::new_err)?;
                let store = tiler.store.clone();
                let lower = trimmed.to_ascii_lowercase();
                if lower.ends_with(".geojson") || lower.ends_with(".json") {
                    let uri = trimmed.to_string();
                    let raw = context.run_gil_free(
                        py,
                        async move { store.get_bytes_capped(&uri, 256 * 1024 * 1024).await },
                        io_err,
                    )?;
                    let val: serde_json::Value = serde_json::from_slice(&raw)
                        .map_err(|e| PyValueError::new_err(format!("invalid GeoJSON file: {e}")))?;
                    geojson_value_to_zone_features(&val).map_err(PyValueError::new_err)?
                } else {
                    let uri = trimmed.to_string();
                    let cols = attribute.clone().map(|a| vec![a]);
                    let wgs84_bbox = Some(geobox.inner.bounds_wgs84());
                    let exp_crs = explicit_crs.clone();
                    context.run_gil_free(
                        py,
                        async move {
                            let stream_opts = ZoneStreamOptions {
                                columns: cols,
                                explicit_coord_crs: exp_crs,
                                wgs84_bounds: wgs84_bbox,
                                ..ZoneStreamOptions::default()
                            };
                            let (mut stream, resolved_crs) =
                                open_zone_stream(store, &uri, &stream_opts).await?;
                            let mut feats = Vec::new();
                            while let Some(batch) = stream.next_batch().await? {
                                feats.extend(batch);
                            }
                            Ok::<_, cogzilla_tiler::TilerError>((feats, resolved_crs))
                        },
                        tiler_err,
                    )?
                }
            }
        } else if let Ok(raw_bytes) = zones.extract::<Vec<u8>>() {
            let val: serde_json::Value = serde_json::from_slice(&raw_bytes)
                .map_err(|e| PyValueError::new_err(format!("invalid GeoJSON bytes: {e}")))?;
            geojson_value_to_zone_features(&val).map_err(PyValueError::new_err)?
        } else {
            let val = py_to_json(py, zones)?;
            geojson_value_to_zone_features(&val).map_err(PyValueError::new_err)?
        };

    let src_crs = explicit_crs
        .or(detected_crs)
        .unwrap_or(CrsModel::Geographic);
    let gbox = geobox.inner.clone();
    let mode_lower = mode.to_ascii_lowercase();
    let attr_owned = attribute.clone();
    let frac_class_map: Option<HashMap<String, usize>> = class_map.as_ref().map(|m| {
        m.iter()
            .filter_map(|(k, &v)| usize::try_from(v).ok().map(|u| (k.clone(), u)))
            .collect()
    });

    let burned = py
        .detach(move || {
            let burn_mode = match mode_lower.as_str() {
                "constant" | "binary" => BurnMode::Constant {
                    fill_value,
                    background,
                    all_touched,
                },
                "instance_id" | "instance" => BurnMode::InstanceId {
                    all_touched,
                    merge: BurnMerge::Last,
                },
                "fractional" | "exact_fractional" => BurnMode::ExactFractional {
                    attribute: attr_owned.as_deref(),
                    num_classes: num_classes.max(1),
                    class_map: frac_class_map.as_ref(),
                    max_bytes: None,
                },
                "class_id" | "class" => {
                    if let Some(ref attr) = attr_owned {
                        BurnMode::ClassId {
                            attribute: attr.as_str(),
                            class_map: class_map.as_ref(),
                            background,
                            all_touched,
                            merge: BurnMerge::Last,
                        }
                    } else {
                        BurnMode::Constant {
                            fill_value,
                            background,
                            all_touched,
                        }
                    }
                }
                other => {
                    return Err(cogzilla_tiler::TilerError::BadRequest(format!(
                        "unsupported burn mode '{other}' (expected 'class_id', 'constant', 'instance_id', or 'fractional')"
                    )));
                }
            };
            burn_zones_to_geobox(&gbox, &features, &src_crs, burn_mode)
        })
        .map_err(tiler_err)?;

    burned_labels_to_numpy(py, burned)
}

// ---------------------------------------------------------------------------
// Zonal statistics -> PyTable (__arrow_c_stream__ + .to_dicts())
// ---------------------------------------------------------------------------

fn flatten_zone_record(
    rec: ZoneStatsRecord,
    requested_stats: Option<&[String]>,
) -> serde_json::Map<String, serde_json::Value> {
    let mut row = serde_json::Map::new();
    if !rec.id.is_null() {
        row.insert("id".to_string(), rec.id);
    }
    for (k, v) in rec.properties {
        row.insert(k, v);
    }
    if let Some(bands_obj) = rec.statistics.as_object() {
        let single_band = bands_obj.len() == 1;
        for (band_key, band_val) in bands_obj {
            if let Some(stat_map) = band_val.as_object() {
                for (sk, sv) in stat_map {
                    if let Some(req) = requested_stats
                        && !req.iter().any(|r| r.eq_ignore_ascii_case(sk))
                    {
                        continue;
                    }
                    if sv.is_object() || sv.is_array() {
                        continue;
                    }
                    let col = if single_band {
                        sk.clone()
                    } else {
                        format!("{band_key}_{sk}")
                    };
                    row.insert(col, sv.clone());
                }
            }
        }
    }
    row
}

fn build_stats_options(stats: Option<&[String]>) -> StatsOptions {
    let mut opts = StatsOptions::default();
    if let Some(list) = stats {
        let mut pcts: Vec<f64> = Vec::new();
        for s in list {
            let lower = s.to_ascii_lowercase();
            if let Some(rest) = lower.strip_prefix('p')
                && let Ok(p) = rest.parse::<f64>()
                && (0.0..=100.0).contains(&p)
            {
                pcts.push(p);
            }
        }
        if !pcts.is_empty() {
            opts.percentiles = pcts;
        }
    }
    opts
}

async fn compute_dataset_polygon_stats_mode<R: DatasetReader>(
    reader: &R,
    pm: &PolygonMask,
    bbox_wgs84: [f64; 4],
    max_size: u32,
    read_opts: &ReadOpts,
    stats_opts: &StatsOptions,
    exact: bool,
) -> Result<serde_json::Value, cogzilla_tiler::TilerError> {
    if exact {
        return compute_dataset_polygon_stats(
            reader,
            pm,
            bbox_wgs84,
            max_size,
            read_opts,
            stats_opts,
        )
        .await;
    }
    // Non-exact mode: evaluate pixel-center binary containment (`PolygonMask::contains`)
    // and compute unweighted band statistics on the resulting grid.
    let dim = max_size.clamp(16, 4096);
    let dx = (bbox_wgs84[2] - bbox_wgs84[0]).abs().max(1e-9);
    let dy = (bbox_wgs84[3] - bbox_wgs84[1]).abs().max(1e-9);
    let (w, h) = if dx >= dy {
        (dim, ((dim as f64 * (dy / dx)).round() as u32).clamp(1, dim))
    } else {
        (((dim as f64 * (dx / dy)).round() as u32).clamp(1, dim), dim)
    };
    let geobox = cogzilla_tms::GeoBox::from_bbox(bbox_wgs84, CrsModel::Geographic, w, h)?;
    let buf = reader.read(&geobox, read_opts).await?;
    let n = buf.pixels();
    let alpha = buf.mask.to_alpha_vec(n);
    let w_us = w as usize;
    let h_us = h as usize;
    let mut center_inside = vec![false; n];
    for r in 0..h_us {
        let lat = bbox_wgs84[3] - (r as f64 + 0.5) * dy / (h as f64);
        for c in 0..w_us {
            let lon = bbox_wgs84[0] + (c as f64 + 0.5) * dx / (w as f64);
            if pm.contains(lon, lat) {
                center_inside[r * w_us + c] = true;
            }
        }
    }
    let mut out = serde_json::Map::new();
    for b in 0..buf.bands() {
        let mut p = buf
            .band_to_f32(b)
            .ok_or_else(|| cogzilla_tiler::TilerError::BadRequest(format!("missing band {b}")))?;
        for (i, v) in p.iter_mut().enumerate() {
            if alpha[i] == 0 || !center_inside[i] {
                *v = f32::NAN;
            }
        }
        let key = format!("b{}", b + 1);
        let name = buf
            .band_meta
            .get(b)
            .map(|m| m.name.clone())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| key.clone());
        out.insert(key, compute_f32_band_stats(&p, &name, stats_opts));
    }
    Ok(serde_json::Value::Object(out))
}

#[allow(clippy::too_many_arguments)]
async fn run_zonal_on_reader<R: DatasetReader + 'static>(
    store: crate::store::PyByteStore,
    reader: Arc<R>,
    zones_input: ZonesInput,
    read_opts: ReadOpts,
    stats_opts: StatsOptions,
    max_size: u32,
    id_field: Option<String>,
    exact: bool,
) -> Result<Vec<ZoneStatsRecord>, cogzilla_tiler::TilerError> {
    match zones_input {
        ZonesInput::Url(url) => {
            let stream_opts = ZoneStreamOptions {
                id_field,
                return_geometry: false,
                ..ZoneStreamOptions::default()
            };
            if exact {
                compute_dataset_zone_stats(
                    store,
                    reader,
                    &url,
                    max_size,
                    read_opts,
                    stats_opts,
                    &stream_opts,
                )
                .await
            } else {
                let (mut stream, resolved_crs) = open_zone_stream(store, &url, &stream_opts).await?;
                let mut records = Vec::new();
                let mut row_idx = 0u64;
                while let Some(batch) = stream.next_batch().await? {
                    for feat in batch {
                        let mut props = serde_json::Map::new();
                        for (k, v) in feat.properties {
                            props.insert(k, zone_value_to_json(&v));
                        }
                        let id = stream_opts
                            .id_field
                            .as_ref()
                            .and_then(|k| props.get(k).cloned())
                            .or_else(|| feat.id.as_ref().map(zone_value_to_json))
                            .unwrap_or_else(|| serde_json::Value::from(row_idx));
                        row_idx += 1;
                        let (pm, bbox) = PolygonMask::from_zone_geometry_in_crs(
                            &feat.geometry,
                            resolved_crs.as_ref(),
                        )
                        .map_err(|e| cogzilla_tiler::TilerError::BadRequest(e.to_string()))?;
                        let stats_json = compute_dataset_polygon_stats_mode(
                            reader.as_ref(),
                            &pm,
                            bbox,
                            max_size,
                            &read_opts,
                            &stats_opts,
                            false,
                        )
                        .await?;
                        records.push(ZoneStatsRecord {
                            id,
                            properties: props,
                            geometry: None,
                            statistics: stats_json,
                        });
                    }
                }
                Ok(records)
            }
        }
        ZonesInput::GeoJson(val) => {
            let crs = extract_geojson_crs(&val)
                .map_err(|e| cogzilla_tiler::TilerError::BadRequest(e.to_string()))?;
            let items: Vec<(serde_json::Value, serde_json::Map<String, serde_json::Value>, &serde_json::Value)> =
                match val.get("type").and_then(|v| v.as_str()) {
                    Some("FeatureCollection") => val
                        .get("features")
                        .and_then(|f| f.as_array())
                        .ok_or_else(|| {
                            cogzilla_tiler::TilerError::BadRequest(
                                "FeatureCollection missing 'features'".into(),
                            )
                        })?
                        .iter()
                        .enumerate()
                        .map(|(i, f)| {
                            let props = f
                                .get("properties")
                                .and_then(|p| p.as_object())
                                .cloned()
                                .unwrap_or_default();
                            let id = id_field
                                .as_ref()
                                .and_then(|k| props.get(k).cloned())
                                .or_else(|| f.get("id").cloned())
                                .unwrap_or_else(|| serde_json::Value::from(i as u64));
                            (id, props, f)
                        })
                        .collect(),
                    Some("Feature") => {
                        let props = val
                            .get("properties")
                            .and_then(|p| p.as_object())
                            .cloned()
                            .unwrap_or_default();
                        let id = id_field
                            .as_ref()
                            .and_then(|k| props.get(k).cloned())
                            .or_else(|| val.get("id").cloned())
                            .unwrap_or_else(|| serde_json::Value::from(0u64));
                        vec![(id, props, &val)]
                    }
                    _ => vec![(serde_json::Value::from(0u64), serde_json::Map::new(), &val)],
                };

            let mut records = Vec::with_capacity(items.len());
            for (id, props, feat_val) in items {
                let (pm, bbox) = if let Some(ref c) = crs {
                    PolygonMask::from_geojson_in_crs(feat_val, Some(c))
                } else {
                    PolygonMask::from_geojson(feat_val)
                }
                .map_err(|e| cogzilla_tiler::TilerError::BadRequest(e.to_string()))?;
                let stats_json = compute_dataset_polygon_stats_mode(
                    reader.as_ref(),
                    &pm,
                    bbox,
                    max_size,
                    &read_opts,
                    &stats_opts,
                    exact,
                )
                .await?;
                records.push(ZoneStatsRecord {
                    id,
                    properties: props,
                    geometry: None,
                    statistics: stats_json,
                });
            }
            Ok(records)
        }
    }
}

enum ZonesInput {
    Url(String),
    GeoJson(serde_json::Value),
}

/// Compute zonal statistics over vector zones against any Cogzilla reader (`CogReader`,
/// `ZarrReader`, `StacReader`, or `MosaicReader`), returning a [`Table`] implementing
/// `__arrow_c_stream__` and `.to_dicts()`.
///
/// When `exact=True` (default), uses analytical sub-pixel fractional coverage weighting;
/// when `exact=False`, uses unweighted pixel-center binary containment.
#[pyfunction]
#[pyo3(signature = (
    ds,
    zones,
    stats=None,
    exact=true,
    bands=None,
    expression=None,
    unscale=false,
    nodata=None,
    max_size=1024,
    id_field=None,
    ctx=None,
    resample="nearest"
))]
#[allow(clippy::too_many_arguments)]
pub fn zonal_stats(
    py: Python<'_>,
    ds: &Bound<'_, PyAny>,
    zones: &Bound<'_, PyAny>,
    stats: Option<Vec<String>>,
    exact: bool,
    bands: Option<Vec<u16>>,
    expression: Option<&str>,
    unscale: bool,
    nodata: Option<f64>,
    max_size: u32,
    id_field: Option<String>,
    ctx: Option<&PyContext>,
    resample: &str,
) -> PyResult<PyTable> {
    let read_opts = build_read_opts(bands, expression, resample, unscale, nodata, None)?;
    let stats_opts = build_stats_options(stats.as_deref());

    let zones_input = if let Ok(s) = zones.extract::<String>() {
        let trimmed = s.trim();
        if trimmed.starts_with('{') {
            let val: serde_json::Value = serde_json::from_str(trimmed)
                .map_err(|e| PyValueError::new_err(format!("invalid GeoJSON: {e}")))?;
            ZonesInput::GeoJson(val)
        } else {
            ZonesInput::Url(trimmed.to_string())
        }
    } else if let Ok(raw) = zones.extract::<Vec<u8>>() {
        let val: serde_json::Value = serde_json::from_slice(&raw)
            .map_err(|e| PyValueError::new_err(format!("invalid GeoJSON bytes: {e}")))?;
        ZonesInput::GeoJson(val)
    } else {
        ZonesInput::GeoJson(py_to_json(py, zones)?)
    };

    let context = resolve_context(ctx)?;
    let tiler = context.tiler().map_err(PyValueError::new_err)?;
    let store = tiler.store.clone();

    let reader_ref = ds.extract::<PyRef<'_, PyDatasetReader>>().map_err(|_| {
        PyValueError::new_err(
            "ds must be a CogReader, ZarrReader, StacReader, or MosaicReader",
        )
    })?;
    let reader = Arc::new(reader_ref.reader.clone());
    let records = context.run_gil_free(
        py,
        run_zonal_on_reader(
            store,
            reader,
            zones_input,
            read_opts,
            stats_opts,
            max_size,
            id_field,
            exact,
        ),
        tiler_err,
    )?;

    let rows: Vec<serde_json::Map<String, serde_json::Value>> = records
        .into_iter()
        .map(|rec| flatten_zone_record(rec, stats.as_deref()))
        .collect();
    // Ensure deterministic key order across rows when building Arrow columns.
    let ordered_rows: Vec<serde_json::Map<String, serde_json::Value>> = rows
        .into_iter()
        .map(|m| {
            let bt: BTreeMap<String, serde_json::Value> = m.into_iter().collect();
            bt.into_iter().collect()
        })
        .collect();
    Ok(PyTable::from_json_rows(ordered_rows))
}

#[cfg(test)]
mod tests {
    use pyo3::types::{PyBytes, PyString};

    use super::*;
    use crate::readers::open_cog;

    /// Build a valid uncompressed single-band uint8 EPSG:4326 GeoTIFF covering `[0, 0, w, h]`.
    fn make_geotiff(width: u32, height: u32, fill: u8) -> Vec<u8> {
        let pixel_data = vec![fill; (width * height) as usize];
        let ifd_offset: u32 = 8;
        let scale_offset: u32 = 176;
        let tie_offset: u32 = 200;
        let geokey_offset: u32 = 248;
        let strip_offset: u32 = 272;

        let entries: [(u16, u16, u32, u32); 13] = [
            (256, 4, 1, width),
            (257, 4, 1, height),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (262, 3, 1, 1),
            (273, 4, 1, strip_offset),
            (277, 3, 1, 1),
            (278, 4, 1, height),
            (279, 4, 1, pixel_data.len() as u32),
            (339, 3, 1, 1),
            (33550, 12, 3, scale_offset),
            (33922, 12, 6, tie_offset),
            (34735, 3, 8, geokey_offset),
        ];

        let mut buf = Vec::with_capacity(strip_offset as usize + pixel_data.len());
        buf.extend_from_slice(b"II");
        buf.extend_from_slice(&42u16.to_le_bytes());
        buf.extend_from_slice(&ifd_offset.to_le_bytes());
        buf.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        for (tag, typ, count, val) in entries {
            buf.extend_from_slice(&tag.to_le_bytes());
            buf.extend_from_slice(&typ.to_le_bytes());
            buf.extend_from_slice(&count.to_le_bytes());
            buf.extend_from_slice(&val.to_le_bytes());
        }
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.resize(scale_offset as usize, 0);
        for v in [1.0f64, 1.0, 0.0] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for v in [0.0f64, 0.0, 0.0, 0.0, height as f64, 0.0] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for v in [1u16, 1, 0, 1, 2048, 0, 1, 4326] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf.resize(strip_offset as usize, 0);
        buf.extend_from_slice(&pixel_data);
        buf
    }

    #[test]
    fn zonal_stats_honours_exact_and_resample() {
        Python::initialize();
        let raw_tif = make_geotiff(16, 16, 50);
        // Right triangle covering half of [0, 0, 16, 16]: exact area = 128.0 px on 16x16 grid,
        // while pixel-center containment excludes the 16 diagonal boundary pixels (or includes a
        // strictly integer count different from the fractional triangle area when slightly skewed).
        let geojson = r#"{
            "type": "Feature",
            "id": "tri",
            "properties": {},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[0.0, 0.0], [16.0, 0.0], [16.0, 15.6], [0.0, 0.0]]]
            }
        }"#;

        Python::attach(|py| {
            let bytes = PyBytes::new(py, &raw_tif);
            let ds = open_cog(py, bytes.as_any(), None).unwrap();
            let zones = PyString::new(py, geojson);

            let exact_tbl = zonal_stats(
                py,
                ds.bind(py).as_any(),
                zones.as_any(),
                Some(vec!["count".to_string(), "mean".to_string()]),
                true,
                None,
                None,
                false,
                None,
                16,
                None,
                None,
                "nearest",
            )
            .unwrap();
            let approx_tbl = zonal_stats(
                py,
                ds.bind(py).as_any(),
                zones.as_any(),
                Some(vec!["count".to_string(), "mean".to_string()]),
                false,
                None,
                None,
                false,
                None,
                16,
                None,
                None,
                "bilinear",
            )
            .unwrap();

            let exact_count = exact_tbl.rows[0]["count"].as_f64().unwrap();
            let approx_count = approx_tbl.rows[0]["count"].as_f64().unwrap();
            // Exact coverage on a skewed triangle has fractional area; pixel-center count is an integer.
            assert!(
                (exact_count - approx_count).abs() > 0.1,
                "expected exact ({exact_count}) and non-exact ({approx_count}) counts to differ"
            );
            assert!(
                (approx_count - approx_count.round()).abs() < 1e-9,
                "non-exact pixel-center count should be an integer, got {approx_count}"
            );

            // Invalid resample mode must raise ValueError rather than being silently ignored.
            let bad_resample = zonal_stats(
                py,
                ds.bind(py).as_any(),
                zones.as_any(),
                None,
                true,
                None,
                None,
                false,
                None,
                16,
                None,
                None,
                "not_a_resample_mode",
            );
            assert!(bad_resample.is_err());
            assert!(bad_resample.err().unwrap().is_instance_of::<PyValueError>(py));
        });
    }
}
