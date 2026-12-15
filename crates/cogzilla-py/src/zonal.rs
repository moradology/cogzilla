//! Vector label burning (`burn_zones`), zonal statistics (`zonal_stats`),
//! and Arrow C Stream [`PyTable`] (zero `unsafe`).

use cogzilla_tiler::PolygonMaskCrsExt;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use cogzilla_tiler::zonal_ext::intersect_wgs84_bounds;
use cogzilla_tiler::zones::{ZoneFeature, ZoneGeometry, ZoneValue, geojson_value_to_zone_features};
use cogzilla_tiler::{
    BurnMerge, BurnMode, ByteStore, CrsModel, DatasetReader, PolygonMask, ReadOpts, StatsOptions,
    ZoneStatsRecord, ZoneStreamOptions, burn_zones_to_geobox,
    compute_dataset_polygon_stats_with_mode, compute_dataset_zone_stats_with_mode,
    extract_geojson_crs, open_zone_stream, percentile_key, wkb_to_zone_geometry,
    zone_value_to_json,
};
use futures_util::{StreamExt, TryStreamExt};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::arrow_ffi::read_arrow_c_stream_wkb;
use crate::context::{PyContext, resolve_context};
use crate::error::{CogzillaError, io_err, tiler_err};
use crate::ffi_buffer::burned_labels_to_numpy;
use crate::geobox::{PyGeoBox, parse_crs};
use crate::readers::{
    PyBandIndex, PyDatasetReader, build_read_opts, resolve_bands_arg, resolve_resampling_arg,
};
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
            let crs = CrsModel::from_epsg(srid).map_err(|e| {
                PyValueError::new_err(format!(
                    "unsupported EWKB SRID {srid} in {source_label}: {e} (specify source_crs)"
                ))
            })?;
            Ok(Some(crs))
        }
        None => Ok(None),
    }
}

fn parse_fractional_class_map(map: HashMap<String, i64>) -> Result<HashMap<String, usize>, String> {
    map.into_iter()
        .map(|(key, value)| {
            let index = usize::try_from(value).map_err(|_| {
                format!("fractional class_map[{key:?}] must be a non-negative usize, got {value}")
            })?;
            Ok((key, index))
        })
        .collect()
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
    class_map: Option<&Bound<'_, PyAny>>,
    source_crs: Option<&str>,
    ctx: Option<&PyContext>,
) -> PyResult<Py<PyAny>> {
    let mode_lower = mode.to_ascii_lowercase();
    let (frac_class_map, class_map) = match (mode_lower.as_str(), class_map) {
        ("fractional" | "exact_fractional", Some(map)) => (
            Some(parse_fractional_class_map(map.extract()?).map_err(PyValueError::new_err)?),
            None,
        ),
        (_, Some(map)) => (None, Some(map.extract::<HashMap<String, i32>>()?)),
        (_, None) => (None, None),
    };
    let explicit_crs = source_crs.map(parse_crs).transpose()?;
    let (features, detected_crs): (Vec<ZoneFeature>, Option<CrsModel>) = if zones
        .hasattr("__arrow_c_stream__")?
    {
        let (wkb_rows, arrow_crs) =
            read_arrow_c_stream_wkb(zones, attribute.as_deref(), explicit_crs.is_some())?;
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
        let srid_crs = resolve_batch_srid(
            &feats,
            explicit_crs.is_none() && arrow_crs.is_none(),
            "Arrow zone stream",
        )?;
        (feats, arrow_crs.or(srid_crs))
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
                let wgs84_bounds = intersect_wgs84_bounds(Some(geobox.inner.bounds_wgs84()), None);
                let exp_crs = explicit_crs.clone();
                let (feats, resolved_crs) = context.run_gil_free(
                    py,
                    async move {
                        let stream_opts = ZoneStreamOptions {
                            columns: cols,
                            explicit_coord_crs: exp_crs,
                            wgs84_bounds,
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

    let src_crs = explicit_crs.or(detected_crs).unwrap_or(CrsModel::WGS84);
    let gbox = geobox.inner.clone();
    let attr_owned = attribute.clone();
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

/// Parse a percentile selector (`p95`, `P99.5`, `percentile_95`) into its `0.0..=100.0` value.
fn parse_percentile_selector(stat: &str) -> Option<f64> {
    let lower = stat.to_ascii_lowercase();
    let rest = lower
        .strip_prefix("percentile_")
        .or_else(|| lower.strip_prefix('p'))?;
    rest.parse::<f64>()
        .ok()
        .filter(|p| (0.0..=100.0).contains(p))
}

/// Validate selectors and build matching engine options and output keys in one pass.
fn build_stats_options(stats: Option<&[String]>) -> PyResult<(StatsOptions, Option<Vec<String>>)> {
    let mut opts = StatsOptions::default();
    let Some(stats) = stats else {
        return Ok((opts, None));
    };
    let mut keys = Vec::with_capacity(stats.len());
    let mut percentiles = Vec::new();
    for stat in stats {
        if let Some(p) = parse_percentile_selector(stat) {
            if !percentiles.contains(&p) {
                percentiles.push(p);
            }
            keys.push(percentile_key(p));
            continue;
        }
        let key = stat.to_ascii_lowercase();
        match key.as_str() {
            "min" | "max" | "mean" | "count" | "sum" | "std" | "median" | "majority"
            | "minority" | "unique" | "valid_percent" | "masked_pixels" | "valid_pixels"
            | "area" | "length" | "description" => keys.push(key),
            _ => return Err(PyValueError::new_err(format!("unknown statistic {stat:?}"))),
        }
    }
    if !percentiles.is_empty() {
        opts.percentiles = percentiles;
    }
    Ok((opts, Some(keys)))
}

/// Flatten one zone record into a table row. `requested_keys` are engine statistics keys
/// (see [`build_stats_options`]); `None` keeps every scalar statistic.
fn flatten_zone_record(
    rec: ZoneStatsRecord,
    requested_keys: Option<&[String]>,
) -> serde_json::Map<String, serde_json::Value> {
    let mut row = rec.properties;
    // The resolved zone identifier (`id_field`, feature id, or row index) owns the `"id"`
    // column; a feature property that happens to be named `"id"` must not replace it.
    if !rec.id.is_null() {
        row.insert("id".to_string(), rec.id);
    }
    if let Some(bands_obj) = rec.statistics.as_object() {
        let single_band = bands_obj.len() == 1;
        for (band_key, band_val) in bands_obj {
            if let Some(stat_map) = band_val.as_object() {
                for (sk, sv) in stat_map {
                    if let Some(req) = requested_keys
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

struct ZonalRunOpts {
    read_opts: ReadOpts,
    stats_opts: StatsOptions,
    max_size: u32,
    id_field: Option<String>,
    exact: bool,
}

#[allow(clippy::too_many_arguments)]
async fn eval_zone_features<R: DatasetReader>(
    reader: &R,
    features: impl IntoIterator<Item = ZoneFeature>,
    crs: Option<&CrsModel>,
    id_field: Option<&str>,
    row_idx: &mut u64,
    max_size: u32,
    read_opts: &ReadOpts,
    stats_opts: &StatsOptions,
    exact: bool,
    records: &mut Vec<ZoneStatsRecord>,
) -> Result<(), cogzilla_tiler::TilerError> {
    // Resolve ids / properties sequentially so row numbering is deterministic, then evaluate
    // the zones concurrently while preserving input order.
    let mut prepared = Vec::new();
    for feat in features {
        let props: serde_json::Map<String, serde_json::Value> = feat
            .properties
            .into_iter()
            .map(|(k, v)| (k, zone_value_to_json(&v)))
            .collect();
        let id = id_field
            .and_then(|k| props.get(k).cloned())
            .or_else(|| feat.id.as_ref().map(zone_value_to_json))
            .unwrap_or_else(|| serde_json::Value::from(*row_idx));
        *row_idx += 1;
        let feat_crs = if crs.is_none()
            && let Some(srid) = feat.srid.filter(|&s| s > 0 && s != 4326)
        {
            Some(
                CrsModel::from_epsg(srid)
                    .map_err(|e| cogzilla_tiler::TilerError::BadRequest(e.to_string()))?,
            )
        } else {
            None
        };
        prepared.push((id, props, feat.geometry, feat_crs));
    }
    let results: Vec<ZoneStatsRecord> = futures_util::stream::iter(prepared)
        .map(|(id, props, geometry, feat_crs)| async move {
            let eff_crs = crs.or(feat_crs.as_ref());
            let (pm, bbox) = PolygonMask::from_zone_geometry_in_crs(&geometry, eff_crs)
                .map_err(|e| cogzilla_tiler::TilerError::BadRequest(e.to_string()))?;
            let statistics = compute_dataset_polygon_stats_with_mode(
                reader, &pm, bbox, max_size, read_opts, stats_opts, exact,
            )
            .await?;
            Ok::<_, cogzilla_tiler::TilerError>(ZoneStatsRecord {
                id,
                properties: props,
                geometry: None,
                statistics,
            })
        })
        .buffered(4)
        .try_collect()
        .await?;
    records.extend(results);
    Ok(())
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
            compute_dataset_zone_stats_with_mode(
                store,
                reader,
                &url,
                max_size,
                read_opts,
                stats_opts,
                &stream_opts,
                exact,
            )
            .await
        }
        ZonesInput::GeoJson(val) => {
            let (features, crs) = geojson_value_to_zone_features_with_crs(&val)
                .map_err(cogzilla_tiler::TilerError::BadRequest)?;
            let mut records = Vec::with_capacity(features.len());
            let mut row_idx = 0u64;
            eval_zone_features(
                reader.as_ref(),
                features,
                crs.as_ref(),
                id_field.as_deref(),
                &mut row_idx,
                max_size,
                &read_opts,
                &stats_opts,
                exact,
                &mut records,
            )
            .await?;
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
    resample=None,
    *,
    bidx=None,
    resampling=None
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
    resample: Option<&str>,
    bidx: Option<PyBandIndex>,
    resampling: Option<&str>,
) -> PyResult<PyTable> {
    let resolved_bands = resolve_bands_arg(bidx, bands)?;
    let resolved_resample = resolve_resampling_arg(resampling, resample, "nearest")?;
    let read_opts = build_read_opts(
        resolved_bands,
        expression,
        resolved_resample,
        unscale,
        nodata,
        None,
    )?;
    let (stats_opts, requested_keys) = build_stats_options(stats.as_deref())?;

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

    let reader_ref = ds.extract::<PyRef<'_, PyDatasetReader>>().map_err(|_| {
        PyValueError::new_err("ds must be a CogReader, ZarrReader, StacReader, or MosaicReader")
    })?;
    let context = ctx.map_or(&reader_ref.ctx, |c| &c.inner);
    let tiler = context.tiler().map_err(CogzillaError::new_err)?;
    let store = tiler.store.clone();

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
        .map(|rec| flatten_zone_record(rec, requested_keys.as_deref()))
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
mod tests;
