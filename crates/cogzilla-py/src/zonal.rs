//! Vector label burning (`burn_zones`), zonal statistics (`zonal_stats`),
//! and Arrow C Stream [`PyTable`] (zero `unsafe`).

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use cogzilla_tiler::zones::{
    ZoneFeature, ZoneGeometry, ZoneValue, geojson_value_to_zone_features,
};
use cogzilla_tiler::{
    BurnMerge, BurnMode, ByteStore, CrsModel, DatasetReader, GeoBox, PolygonMask, ReadOpts,
    StatsOptions, ZoneStatsRecord, ZoneStreamOptions, burn_zones_to_geobox,
    compute_dataset_polygon_stats, compute_dataset_zone_stats, compute_f32_band_stats,
    extract_geojson_crs, open_zone_stream, wkb_to_zone_geometry, zone_value_to_json,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::arrow_ffi::read_arrow_c_stream_wkb;
use crate::context::{PyContext, resolve_context};
use crate::error::{CogzillaError, io_err, tiler_err};
use crate::ffi_buffer::burned_labels_to_numpy;
use crate::geobox::{PyGeoBox, parse_crs};
use crate::readers::{PyDatasetReader, build_read_opts};
pub use crate::table::{PyTable, json_to_py, py_to_json};

fn geojson_value_to_zone_features_with_crs(
    val: &serde_json::Value,
) -> Result<(Vec<ZoneFeature>, Option<CrsModel>), String> {
    let crs = extract_geojson_crs(val).map_err(|e| e.to_string())?;
    let out = geojson_value_to_zone_features(val).map_err(|e| e.to_string())?;
    Ok((out, crs))
}

/// Validate that a batch of features does not mix distinct embedded EWKB SRIDs and, when
/// `resolve_crs` is true, resolve the shared `u32` SRID via [`CrsModel::from_crs`] (so codes like
/// `900913` resolve identically to explicit `EPSG:900913`).
fn resolve_batch_srid(
    features: &[ZoneFeature],
    resolve_crs: bool,
    source_label: &str,
) -> PyResult<Option<CrsModel>> {
    let mut batch_srid: Option<u32> = None;
    for (idx, feat) in features.iter().enumerate() {
        if let Some(s) = feat.srid.filter(|&s| s > 0) {
            if let Some(prev) = batch_srid {
                if prev != s {
                    return Err(PyValueError::new_err(format!(
                        "mixed EWKB SRIDs in {source_label}: row {idx} has SRID {s}, expected {prev}"
                    )));
                }
            } else {
                batch_srid = Some(s);
            }
        }
    }
    if !resolve_crs {
        return Ok(None);
    }
    match batch_srid {
        Some(srid) => {
            let crs = CrsModel::from_crs(&cogzilla_tiler::Crs::Epsg(srid)).map_err(|e| {
                    PyValueError::new_err(format!(
                        "unsupported EWKB SRID {srid} in {source_label}: {e} (specify source_crs)"
                    ))
                },
            )?;
            Ok(Some(crs))
        }
        None => Ok(None),
    }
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
                let (geom, srid) = match row.wkb {
                    Some(bytes) if !bytes.is_empty() => wkb_to_zone_geometry(&bytes)
                        .map_err(|e| PyValueError::new_err(format!("invalid WKB at row {idx}: {e}")))?,
                    _ => (ZoneGeometry::Null, None),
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
                    srid,
                });
            }
            let detected = resolve_batch_srid(&feats, explicit_crs.is_none(), "Arrow zone stream")?;
            (feats, detected)
        } else if let Ok(s) = zones.extract::<String>() {
            let trimmed = s.trim();
            if trimmed.starts_with('{') {
                let val: serde_json::Value = serde_json::from_str(trimmed)
                    .map_err(|e| PyValueError::new_err(format!("invalid GeoJSON string: {e}")))?;
                geojson_value_to_zone_features_with_crs(&val).map_err(PyValueError::new_err)?
            } else {
                let context = resolve_context(ctx)?;
                let tiler = context.tiler().map_err(CogzillaError::new_err)?;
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
                    geojson_value_to_zone_features_with_crs(&val).map_err(PyValueError::new_err)?
                } else {
                    let uri = trimmed.to_string();
                    let cols = attribute.clone().map(|a| vec![a]);
                    let wgs84_bbox = Some(geobox.inner.bounds_wgs84());
                    let exp_crs = explicit_crs.clone();
                    let (feats, resolved_crs) = context.run_gil_free(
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
                    )?;
                    let srid_crs = resolve_batch_srid(
                        &feats,
                        resolved_crs.is_none() && explicit_crs.is_none(),
                        "zone file",
                    )?;
                    let detected = resolved_crs.or(srid_crs);
                    (feats, detected)
                }
            }
        } else if let Ok(raw_bytes) = zones.extract::<Vec<u8>>() {
            let val: serde_json::Value = serde_json::from_slice(&raw_bytes)
                .map_err(|e| PyValueError::new_err(format!("invalid GeoJSON bytes: {e}")))?;
            geojson_value_to_zone_features_with_crs(&val).map_err(PyValueError::new_err)?
        } else {
            let val = py_to_json(py, zones)?;
            geojson_value_to_zone_features_with_crs(&val).map_err(PyValueError::new_err)?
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
    let geobox = GeoBox::from_bbox(bbox_wgs84, CrsModel::Geographic, w, h)?;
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

struct ZonalRunOpts {
    read_opts: ReadOpts,
    stats_opts: StatsOptions,
    max_size: u32,
    id_field: Option<String>,
    exact: bool,
}

async fn run_zonal_on_reader<R: DatasetReader + 'static>(
    store: crate::store::PyByteStore,
    reader: Arc<R>,
    zones_input: ZonesInput,
    opts: ZonalRunOpts,
) -> Result<Vec<ZoneStatsRecord>, cogzilla_tiler::TilerError> {
    let ZonalRunOpts {
        read_opts,
        stats_opts,
        max_size,
        id_field,
        exact,
    } = opts;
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
/// `ZarrReader`, `StacReader`, or `MosaicReader`), returning a [`PyTable`] implementing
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
    let tiler = context.tiler().map_err(CogzillaError::new_err)?;
    let store = tiler.store.clone();

    let reader_ref = ds.extract::<PyRef<'_, PyDatasetReader>>().map_err(|_| {
        PyValueError::new_err(
            "ds must be a CogReader, ZarrReader, StacReader, or MosaicReader",
        )
    })?;
    let reader = Arc::new(reader_ref.current_reader(py)?);
    let records = context.run_gil_free(
        py,
        run_zonal_on_reader(
            store,
            reader,
            zones_input,
            ZonalRunOpts {
                read_opts,
                stats_opts,
                max_size,
                id_field,
                exact,
            },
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

    #[test]
    fn build_stats_options_parses_valid_percentiles_and_ignores_invalid() {
        let default_opts = build_stats_options(None);
        assert_eq!(default_opts.percentiles, StatsOptions::default().percentiles);

        let requested = vec![
            "mean".to_string(),
            "p5".to_string(),
            "P50".to_string(),
            "p95.5".to_string(),
            "p101".to_string(),
            "p-1".to_string(),
            "pabc".to_string(),
        ];
        let parsed = build_stats_options(Some(&requested));
        assert_eq!(parsed.percentiles, vec![5.0, 50.0, 95.5]);
    }

    #[test]
    fn flatten_zone_record_handles_single_and_multi_band_and_filters_stats() {
        let mut props = serde_json::Map::new();
        props.insert("name".to_string(), serde_json::json!("parcel-1"));

        let single_rec = ZoneStatsRecord {
            id: serde_json::json!(7),
            properties: props.clone(),
            statistics: serde_json::json!({
                "b1": { "mean": 12.5, "count": 4, "histogram": [1, 2, 1] }
            }),
            geometry: None,
        };
        let flat_single = flatten_zone_record(
            single_rec,
            Some(&["MEAN".to_string(), "count".to_string()]),
        );
        assert_eq!(flat_single.get("id"), Some(&serde_json::json!(7)));
        assert_eq!(flat_single.get("name"), Some(&serde_json::json!("parcel-1")));
        assert_eq!(flat_single.get("mean"), Some(&serde_json::json!(12.5)));
        assert_eq!(flat_single.get("count"), Some(&serde_json::json!(4)));
        assert!(!flat_single.contains_key("histogram"));

        let multi_rec = ZoneStatsRecord {
            id: serde_json::Value::Null,
            properties: props,
            statistics: serde_json::json!({
                "b1": { "mean": 1.0, "nested": { "a": 1 } },
                "b2": { "mean": 2.0, "std": 0.5 }
            }),
            geometry: None,
        };
        let flat_multi = flatten_zone_record(multi_rec, None);
        assert!(!flat_multi.contains_key("id"));
        assert_eq!(flat_multi.get("b1_mean"), Some(&serde_json::json!(1.0)));
        assert_eq!(flat_multi.get("b2_mean"), Some(&serde_json::json!(2.0)));
        assert_eq!(flat_multi.get("b2_std"), Some(&serde_json::json!(0.5)));
        assert!(!flat_multi.contains_key("b1_nested"));
    }
}
