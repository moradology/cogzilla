//! Generic streaming `ZoneSource` evaluation (`GeoJSON`, FlatGeobuf `.fgb`, and GeoParquet
//! `zones_url` #812) returning structured [`ZoneStatsRecord`]s, plus a [`DatasetReader`]-generic
//! zonal statistics helper.

use std::collections::HashMap;
use std::future::Future;
use std::sync::Arc;

use cogzilla_io::{ByteStore, MaybeSend, MaybeSync};
use cogzilla_proj::CrsModel;
use cogzilla_tms::GeoBox;
use cogzilla_zonal::zones::{ZoneCrsInfo, ZoneCrsMeta, ZoneFeature, ZoneFeatureStream, ZoneSource};
use cogzilla_zonal::{
    PolygonMask, StatsOptions, compute_exact_grid_polygon_stats, zone_geometry_to_geojson,
    zone_value_to_json,
};

use crate::error::TilerError;
use crate::plan::ReadOpts;
use crate::reader::DatasetReader;

/// One evaluated zone record with its identifier, attributes, optional geometry, and computed
/// per-band statistics JSON.
#[derive(Debug, Clone)]
pub struct ZoneStatsRecord {
    pub id: serde_json::Value,
    pub properties: serde_json::Map<String, serde_json::Value>,
    pub geometry: Option<serde_json::Value>,
    pub statistics: serde_json::Value,
}

impl ZoneStatsRecord {
    /// Convert this record into a GeoJSON `Feature` with `properties.statistics`.
    pub fn into_geojson_feature(mut self, return_geometry: bool) -> serde_json::Value {
        self.properties.insert("statistics".into(), self.statistics);
        let mut obj = serde_json::Map::new();
        obj.insert("type".into(), serde_json::Value::String("Feature".into()));
        if !self.id.is_null() {
            obj.insert("id".into(), self.id);
        }
        let geom = if return_geometry { self.geometry.unwrap_or(serde_json::Value::Null) } else { serde_json::Value::Null };
        obj.insert("geometry".into(), geom);
        obj.insert("properties".into(), serde_json::Value::Object(self.properties));
        serde_json::Value::Object(obj)
    }

    /// Append this record as a single Newline-Delimited JSON (`application/x-ndjson`) line.
    pub fn append_ndjson_line(&self, out: &mut String, return_geometry: bool) {
        let mut line = serde_json::Map::new();
        if !self.id.is_null() {
            line.insert("id".into(), self.id.clone());
        }
        if return_geometry {
            line.insert("geometry".into(), self.geometry.clone().unwrap_or(serde_json::Value::Null));
        }
        line.insert("properties".into(), serde_json::Value::Object(self.properties.clone()));
        line.insert("statistics".into(), self.statistics.clone());
        if let Ok(s) = serde_json::to_string(&serde_json::Value::Object(line)) {
            out.push_str(&s);
            out.push('\n');
        }
    }
}

/// Configuration for opening and streaming a cloud-native `ZoneSource` (FlatGeobuf / GeoParquet).
#[derive(Debug, Clone)]
pub struct ZoneStreamOptions {
    pub id_field: Option<String>,
    pub columns: Option<Vec<String>>,
    pub return_geometry: bool,
    pub explicit_coord_crs: Option<CrsModel>,
    pub wgs84_bounds: Option<[f64; 4]>,
    pub max_zones_bytes: u64,
    pub max_features: usize,
    pub max_workers: usize,
}

impl Default for ZoneStreamOptions {
    fn default() -> Self {
        Self {
            id_field: None,
            columns: None,
            return_geometry: true,
            explicit_coord_crs: None,
            wgs84_bounds: None,
            max_zones_bytes: 256 * 1024 * 1024,
            max_features: 10_000,
            max_workers: 4,
        }
    }
}

/// Parse an EPSG / OGC CRS string (`EPSG:3857`, `OGC:CRS84`, `http://www.opengis.net/def/crs/EPSG/0/4326`, etc.).
pub fn parse_crs_identifier(raw: &str) -> Result<CrsModel, TilerError> {
    let s = raw.trim();
    if let Ok((model, _)) = CrsModel::from_user_str(s) {
        return Ok(model);
    }
    if let Ok(code) = s.parse::<u16>() {
        return CrsModel::from_epsg(code)
            .map_err(|e| TilerError::BadRequest(format!("unsupported CRS '{s}': {e}")));
    }
    Err(TilerError::BadRequest(format!(
        "unsupported CRS identifier '{s}'"
    )))
}

fn non_wgs84_epsg(code: u16, label: &str) -> Result<Option<CrsModel>, TilerError> {
    let model = CrsModel::from_epsg(code)
        .map_err(|e| TilerError::BadRequest(format!("unsupported {label} EPSG:{code}: {e}")))?;
    Ok((!model.is_wgs84_degrees()).then_some(model))
}

/// Intersect two optional WGS84 `[min_lon, min_lat, max_lon, max_lat]` bounding boxes.
pub fn intersect_wgs84_bounds(
    dataset_wgs84_bounds: Option<[f64; 4]>,
    query_wgs84_bounds: Option<[f64; 4]>,
) -> Option<[f64; 4]> {
    match (dataset_wgs84_bounds, query_wgs84_bounds) {
        (Some(ds), Some(qb)) => Some([
            ds[0].max(qb[0]),
            ds[1].max(qb[1]),
            ds[2].min(qb[2]),
            ds[3].min(qb[3]),
        ]),
        (Some(ds), None) => Some(ds),
        (None, Some(qb)) => Some(qb),
        (None, None) => None,
    }
}

/// Resolve the incoming zone coordinate CRS from optional explicit `coord_crs` (which takes
/// precedence) or FlatGeobuf / GeoParquet header metadata, plus the query bounding box in that CRS
/// for R-tree / GeoParquet RowGroup spatial pruning.
pub fn resolve_zone_crs_and_bbox(
    explicit_coord_crs: Option<&CrsModel>,
    zone_crs: Option<&ZoneCrsInfo>,
    wgs84_bounds: Option<[f64; 4]>,
    zone_file_bbox: Option<[f64; 4]>,
) -> Result<(Option<CrsModel>, Option<[f64; 4]>), TilerError> {
    let effective_crs: Option<CrsModel> = if let Some(crs) = explicit_coord_crs {
        if crs.is_wgs84_degrees() {
            None
        } else {
            Some(crs.clone())
        }
    } else if let Some(info) = zone_crs {
        match info {
            ZoneCrsInfo::Fgb(meta) => resolve_fgb_meta_crs(meta)?,
            #[cfg(feature = "parquet")]
            ZoneCrsInfo::GeoParquet(geo_crs) => resolve_geoparquet_crs(geo_crs)?,
        }
    } else {
        None
    };

    let query_bbox = wgs84_bounds.and_then(|wb| {
        if !wb.iter().all(|v| v.is_finite()) {
            return None;
        }
        if wb[2] < wb[0] || wb[3] < wb[1] {
            return Some([
                f64::INFINITY,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NEG_INFINITY,
            ]);
        }
        if explicit_coord_crs.is_none()
            && zone_crs.is_none()
            && zone_file_bbox.is_none_or(|fb| {
                fb[0] < -360.0 || fb[2] > 360.0 || fb[1] < -90.0 || fb[3] > 90.0
            })
        {
            return None;
        }
        if (wb[2] - wb[0]) >= 359.0 {
            return None;
        }
        match effective_crs.as_ref() {
            None => Some([
                (wb[0] - 1e-6).max(-360.0),
                (wb[1] - 1e-6).max(-90.0),
                (wb[2] + 1e-6).min(360.0),
                (wb[3] + 1e-6).min(90.0),
            ]),
            Some(crs) => {
                let mut b = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
                for iy in 0..=4 {
                    let la = wb[1] + (wb[3] - wb[1]) * (iy as f64) / 4.0;
                    for ix in 0..=4 {
                        let lo = wb[0] + (wb[2] - wb[0]) * (ix as f64) / 4.0;
                        let (x, y) = crs.from_lonlat_deg(lo, la);
                        if !x.is_finite() || !y.is_finite() {
                            return None;
                        }
                        b = [b[0].min(x), b[1].min(y), b[2].max(x), b[3].max(y)];
                    }
                }
                if !b[0].is_finite() || !b[1].is_finite() || b[2] <= b[0] || b[3] <= b[1] {
                    None
                } else {
                    let (padx, pady) = ((b[2] - b[0]) * 0.01, (b[3] - b[1]) * 0.01);
                    Some([b[0] - padx, b[1] - pady, b[2] + padx, b[3] + pady])
                }
            }
        }
    });

    Ok((effective_crs, query_bbox))
}

#[cfg(feature = "parquet")]
fn validate_geoparquet_projjson(
    raw: &serde_json::Value,
    code: u16,
    model: &CrsModel,
) -> Result<(), TilerError> {
    let Some(obj) = raw.as_object() else {
        return Ok(());
    };
    let mut params = cogzilla_proj::DeclaredCrsParams::default();
    let crs_type = obj.get("type").and_then(|v| v.as_str()).unwrap_or("");
    if crs_type.eq_ignore_ascii_case("ProjectedCRS") {
        params.is_geographic = Some(false);
    } else if crs_type.eq_ignore_ascii_case("GeographicCRS")
        || crs_type.eq_ignore_ascii_case("GeodeticCRS")
    {
        params.is_geographic = Some(true);
    }
    let geog_obj = if params.is_geographic == Some(false) {
        obj.get("base_crs").and_then(|v| v.as_object())
    } else {
        Some(obj)
    };
    if let Some(datum) = geog_obj.and_then(|geog| {
        geog.get("datum")
            .or_else(|| geog.get("datum_ensemble"))
            .and_then(|v| v.as_object())
    }) {
        params.datum_name = datum
            .get("name")
            .and_then(|v| v.as_str())
            .map(String::from);
        if let Some(ellip) = datum.get("ellipsoid").and_then(|v| v.as_object()) {
            params.ellipsoid_name = ellip
                .get("name")
                .and_then(|v| v.as_str())
                .map(String::from);
            if let Some(a) = ellip
                .get("semi_major_axis")
                .or_else(|| ellip.get("radius"))
                .and_then(|v| v.as_f64())
                .filter(|v| v.is_finite())
            {
                let rf = ellip
                    .get("inverse_flattening")
                    .and_then(|v| v.as_f64())
                    .filter(|v| v.is_finite())
                    .or_else(|| {
                        ellip
                            .get("semi_minor_axis")
                            .and_then(|v| v.as_f64())
                            .filter(|v| v.is_finite())
                            .map(|b| if (a - b).abs() < 1e-9 { 0.0 } else { a / (a - b) })
                    })
                    .unwrap_or(0.0);
                params.ellipsoid = Some((a, rf));
            }
        }
    }
    if let Some(conv) = obj.get("conversion").and_then(|v| v.as_object()) {
        if let Some(method) = conv.get("method").and_then(|v| v.as_object()) {
            params.projection_method = method
                .get("name")
                .and_then(|v| v.as_str())
                .map(String::from);
        }
        if let Some(ps) = conv.get("parameters").and_then(|v| v.as_array()) {
            for p in ps {
                let Some(pobj) = p.as_object() else { continue };
                let Some(name) = pobj.get("name").and_then(|v| v.as_str()) else {
                    continue;
                };
                let Some(val) = pobj
                    .get("value")
                    .and_then(|v| v.as_f64())
                    .filter(|v| v.is_finite())
                else {
                    continue;
                };
                let norm = name.trim().to_ascii_lowercase().replace(['_', '-'], " ");
                match norm.as_str() {
                    "central meridian"
                    | "longitude of natural origin"
                    | "longitude of false origin"
                    | "longitude of origin" => params.lon0_deg = Some(val),
                    "latitude of origin"
                    | "latitude of natural origin"
                    | "latitude of false origin" => params.lat0_deg = Some(val),
                    "scale factor" | "scale factor at natural origin" => params.k0 = Some(val),
                    "standard parallel 1" | "latitude of 1st standard parallel" => {
                        params.std_parallel_1_deg = Some(val);
                    }
                    "standard parallel 2" | "latitude of 2nd standard parallel" => {
                        params.std_parallel_2_deg = Some(val);
                    }
                    "false easting" | "easting at false origin" => {
                        params.false_easting_m = Some(val);
                    }
                    "false northing" | "northing at false origin" => {
                        params.false_northing_m = Some(val);
                    }
                    _ => {}
                }
            }
        }
    }
    cogzilla_proj::validate_crs_params_against_epsg(code, model, &params).map_err(|detail| {
        TilerError::BadRequest(format!(
            "GeoParquet PROJJSON parameters contradict EPSG:{code}: {detail} (specify coord_crs)"
        ))
    })
}

#[cfg(feature = "parquet")]
fn resolve_geoparquet_crs(
    crs_state: &cogzilla_parquet::GeoCrsState,
) -> Result<Option<CrsModel>, TilerError> {
    let geo_crs = match crs_state {
        cogzilla_parquet::GeoCrsState::DefaultCrs84 => return Ok(None),
        cogzilla_parquet::GeoCrsState::Unknown => {
            return Err(TilerError::BadRequest(
                "GeoParquet geometry column declares an unknown CRS (\"crs\": null); specify coord_crs"
                    .into(),
            ));
        }
        cogzilla_parquet::GeoCrsState::Declared(geo_crs) => geo_crs,
    };
    if geo_crs
        .authority
        .as_deref()
        .is_some_and(|a| a.eq_ignore_ascii_case("EPSG"))
        && let Some(code) = geo_crs.code.and_then(|c| u16::try_from(c).ok())
        && let Ok(model) = CrsModel::from_epsg(code)
    {
        validate_geoparquet_projjson(&geo_crs.raw, code, &model)?;
    }
    if geo_crs.is_wgs84() {
        return Ok(None);
    }
    if geo_crs
        .authority
        .as_deref()
        .is_some_and(|a| a.eq_ignore_ascii_case("EPSG"))
    {
        return match geo_crs.code.and_then(|c| u16::try_from(c).ok()) {
            Some(code) => non_wgs84_epsg(code, "GeoParquet CRS"),
            None => Err(TilerError::BadRequest(format!(
                "unsupported GeoParquet CRS {:?}:{:?} (specify coord_crs)",
                geo_crs.authority, geo_crs.code
            ))),
        };
    }
    if let Some(s) = geo_crs.raw.as_str() {
        if let Ok(model) = parse_crs_identifier(s) {
            return Ok((!model.is_wgs84_degrees()).then_some(model));
        }
        if s.contains('[') || s.contains('(') {
            let (model, _) = CrsModel::from_wkt(s).map_err(|e| {
                TilerError::BadRequest(format!(
                    "invalid GeoParquet WKT CRS: {e} (specify coord_crs)"
                ))
            })?;
            return Ok((!model.is_wgs84_degrees()).then_some(model));
        }
    }
    Err(TilerError::BadRequest(
        "GeoParquet contains CRS without a recognized EPSG code; specify coord_crs"
            .into(),
    ))
}

fn resolve_fgb_meta_crs(meta: &ZoneCrsMeta) -> Result<Option<CrsModel>, TilerError> {
    let org_is_ogc = meta
        .org
        .as_deref()
        .is_some_and(|o| o.eq_ignore_ascii_case("OGC"));
    if org_is_ogc
        && (meta.code == 84
            || meta.name.as_deref().is_some_and(|n| {
                let u = n.to_ascii_uppercase();
                u.contains("CRS 84") || u.contains("CRS84")
            })
            || meta
                .code_string
                .as_deref()
                .is_some_and(|c| c.to_ascii_uppercase().contains("CRS84")))
    {
        return Ok(None);
    }
    let trimmed_wkt = meta.wkt.as_deref().map(str::trim).filter(|s| !s.is_empty());
    if meta.code > 0 {
        return match u16::try_from(meta.code) {
            Ok(code) => {
                let model = CrsModel::from_epsg(code).map_err(|e| {
                    TilerError::BadRequest(format!(
                        "unsupported FlatGeobuf CRS EPSG:{code}: {e} (specify coord_crs)"
                    ))
                })?;
                if let Some(wkt) = trimmed_wkt {
                    cogzilla_proj::validate_wkt_against_epsg(wkt, code, &model).map_err(|detail| {
                        TilerError::BadRequest(format!(
                            "FlatGeobuf WKT parameters contradict EPSG:{code}: {detail} (specify coord_crs)"
                        ))
                    })?;
                }
                Ok((!model.is_wgs84_degrees()).then_some(model))
            }
            Err(_) => Err(TilerError::BadRequest(format!(
                "unsupported FlatGeobuf CRS code {} (specify coord_crs)",
                meta.code
            ))),
        };
    }
    if let Some(cs) = meta
        .code_string
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        && let Ok(model) = parse_crs_identifier(cs)
    {
        return Ok((!model.is_wgs84_degrees()).then_some(model));
    }
    if let Some(wkt) = trimmed_wkt {
        let (model, _) = CrsModel::from_wkt(wkt).map_err(|e| {
            TilerError::BadRequest(format!(
                "FlatGeobuf WKT CRS error: {e}; specify coord_crs"
            ))
        })?;
        return Ok((!model.is_wgs84_degrees()).then_some(model));
    }
    Ok(None)
}

/// Evaluate a batch of [`ZoneFeature`]s using `compute`, returning structured [`ZoneStatsRecord`]s
/// and the first non-empty asset provenance list.
pub async fn process_zone_batch<F, Fut>(
    batch: Vec<ZoneFeature>,
    effective_crs: Option<&CrsModel>,
    return_geometry: bool,
    max_workers: usize,
    compute: &Arc<F>,
) -> Result<(Vec<ZoneStatsRecord>, Vec<String>), TilerError>
where
    F: Fn(Arc<PolygonMask>, [f64; 4]) -> Fut + MaybeSend + MaybeSync + 'static,
    Fut: Future<Output = Result<(serde_json::Value, Vec<String>), TilerError>>
        + MaybeSend
        + 'static,
{
    let n = batch.len();
    let mut prepped = Vec::with_capacity(n);
    let mut srid_cache: HashMap<u32, Option<CrsModel>> = HashMap::new();
    for (idx, zf) in batch.into_iter().enumerate() {
        let srid_crs: Option<&CrsModel> = if effective_crs.is_some() {
            effective_crs
        } else if let Some(srid) = zf.srid.filter(|&s| s > 0 && s != 4326) {
            if let std::collections::hash_map::Entry::Vacant(e) = srid_cache.entry(srid) {
                let model = CrsModel::from_crs(&cogzilla_proj::Crs::Epsg(srid)).map_err(|err| {
                    TilerError::BadRequest(format!(
                        "unsupported zone EWKB SRID {srid}: {err} (specify coord_crs)"
                    ))
                })?;
                e.insert((!model.is_wgs84_degrees()).then_some(model));
            }
            srid_cache.get(&srid).and_then(|o| o.as_ref())
        } else {
            None
        };
        let (mask, bbox) = PolygonMask::from_zone_geometry_in_crs(&zf.geometry, srid_crs)
            .map_err(|e| match TilerError::from(e) {
                TilerError::BadRequest(msg) => {
                    TilerError::BadRequest(format!("zone feature[{idx}]: {msg}"))
                }
                other => other,
            })?;
        let geom_json = if return_geometry {
            Some(zone_geometry_to_geojson(&zf.geometry, srid_crs))
        } else {
            None
        };
        let mut props_obj = serde_json::Map::new();
        for (k, v) in zf.properties {
            props_obj.insert(k, zone_value_to_json(&v));
        }
        let id_val = zf
            .id
            .as_ref()
            .map(zone_value_to_json)
            .unwrap_or(serde_json::Value::Null);
        prepped.push((Arc::new(mask), bbox, id_val, props_obj, geom_json));
    }

    let mut stats_slots: Vec<Option<(serde_json::Value, Vec<String>)>> = vec![None; n];
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    let ran_parallel = if n > 1 && max_workers > 1 {
        let tasks: Arc<Vec<(Arc<PolygonMask>, [f64; 4])>> = Arc::new(
            prepped
                .iter()
                .map(|(m, b, _, _, _)| (m.clone(), *b))
                .collect(),
        );
        let next_idx = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let workers = max_workers.min(n);
        let mut set = tokio::task::JoinSet::new();
        for _ in 0..workers {
            let tasks_c = tasks.clone();
            let next_c = next_idx.clone();
            let compute_c = compute.clone();
            set.spawn(async move {
                let mut local = Vec::new();
                let mut local_busy = Vec::new();
                loop {
                    let i = next_c.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i >= tasks_c.len() {
                        break;
                    }
                    let (ref mask, bbox) = tasks_c[i];
                    match compute_c(mask.clone(), bbox).await {
                        Ok(res) => local.push((i, res)),
                        Err(TilerError::Work(cogzilla_raster::WorkError::Busy { .. })) => {
                            local_busy.push(i);
                        }
                        Err(e) => return Err(e),
                    }
                }
                Ok::<_, TilerError>((local, local_busy))
            });
        }
        let mut busy_indices = Vec::new();
        while let Some(joined) = set.join_next().await {
            let (worker_res, worker_busy) = joined
                .map_err(|e| TilerError::BadRequest(format!("zone worker failed: {e}")))??;
            for (i, res) in worker_res {
                stats_slots[i] = Some(res);
            }
            busy_indices.extend(worker_busy);
        }
        if !busy_indices.is_empty() {
            busy_indices.sort_unstable();
            for i in busy_indices {
                let (ref mask, bbox) = tasks[i];
                stats_slots[i] = Some(compute(mask.clone(), bbox).await?);
            }
        }
        true
    } else {
        false
    };
    #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
    let ran_parallel = {
        let _ = max_workers;
        false
    };
    if !ran_parallel {
        for (idx, (mask, bbox, _, _, _)) in prepped.iter().enumerate() {
            stats_slots[idx] = Some(compute(mask.clone(), *bbox).await?);
        }
    }

    let mut out = Vec::with_capacity(n);
    let mut x_assets = Vec::new();
    for (idx, (_, _, id, properties, geometry)) in prepped.into_iter().enumerate() {
        let Some((statistics, used)) = stats_slots[idx].take() else {
            return Err(TilerError::BadRequest(
                "internal error: zone batch slot missing after worker completion".into(),
            ));
        };
        if x_assets.is_empty() && !used.is_empty() {
            x_assets = used;
        }
        out.push(ZoneStatsRecord {
            id,
            properties,
            geometry,
            statistics,
        });
    }
    Ok((out, x_assets))
}

/// Open a cloud-native zone source (`zones_url` FlatGeobuf `.fgb` or GeoParquet `.parquet`)
/// over any [`ByteStore`] and prepare its spatially pruned [`ZoneFeatureStream`].
pub async fn open_zone_stream<S: ByteStore>(
    store: S,
    zones_url: &str,
    opts: &ZoneStreamOptions,
) -> Result<(ZoneFeatureStream<S>, Option<CrsModel>), TilerError> {
    let reader = ZoneSource::open_with_store(store, zones_url, opts.max_zones_bytes).await?;
    let crs_info = reader.crs_info();
    let zone_file_bbox = reader.file_bbox();
    let (effective_crs, query_bbox) = resolve_zone_crs_and_bbox(
        opts.explicit_coord_crs.as_ref(),
        crs_info.as_ref(),
        opts.wgs84_bounds,
        zone_file_bbox,
    )?;
    let stream = reader
        .prepare_query(
            query_bbox,
            opts.id_field.as_deref(),
            opts.columns.as_deref(),
            opts.max_features,
        )
        .await?;
    Ok((stream, effective_crs))
}

/// Stream all zones from `zones_url` (`FlatGeobuf` / `GeoParquet`) over `store`, evaluate
/// `compute` per zone, and collect structured [`ZoneStatsRecord`]s.
pub async fn collect_zone_stats<S, F, Fut>(
    store: S,
    zones_url: &str,
    opts: &ZoneStreamOptions,
    compute: F,
) -> Result<(Vec<ZoneStatsRecord>, Vec<String>), TilerError>
where
    S: ByteStore,
    F: Fn(Arc<PolygonMask>, [f64; 4]) -> Fut + MaybeSend + MaybeSync + 'static,
    Fut: Future<Output = Result<(serde_json::Value, Vec<String>), TilerError>>
        + MaybeSend
        + 'static,
{
    let (mut stream, effective_crs) = open_zone_stream(store, zones_url, opts).await?;
    let compute = Arc::new(compute);
    let mut records = Vec::new();
    let mut x_assets = Vec::new();
    while let Some(batch) = stream.next_batch().await? {
        if batch.is_empty() {
            continue;
        }
        let (processed, used) = process_zone_batch(
            batch,
            effective_crs.as_ref(),
            opts.return_geometry,
            opts.max_workers,
            &compute,
        )
        .await?;
        if x_assets.is_empty() && !used.is_empty() {
            x_assets = used;
        }
        records.extend(processed);
    }
    Ok((records, x_assets))
}

/// Estimate peak transient working memory (bytes) for [`compute_dataset_polygon_stats`]
/// after [`DatasetReader::read`] returns `buf`: the larger of the conversion peak
/// (`typed_buf + alpha + f32_planes`) and the rasterization peak (`f32_planes + 24*N + 8*H`).
pub(crate) fn estimate_dataset_zonal_working_bytes(
    w: usize,
    h: usize,
    bands: usize,
    typed_sample_bytes: usize,
) -> Option<u64> {
    let n = cogzilla_raster::checked_working_bytes(&[w, h])?;
    let bands = bands.max(1);
    let planes_bytes = cogzilla_raster::checked_working_bytes(&[w, h, bands, 4])?;
    let coverage_bytes = n
        .checked_mul(24)?
        .checked_add((h as u64).checked_mul(8)?)?;
    let stats_peak = planes_bytes.checked_add(coverage_bytes)?;
    let typed_bytes =
        cogzilla_raster::checked_working_bytes(&[w, h, bands, typed_sample_bytes.max(1)])?;
    let convert_peak = typed_bytes.checked_add(n)?.checked_add(planes_bytes)?;
    Some(convert_peak.max(stats_peak))
}

/// Compute zonal statistics for a single [`PolygonMask`] against any [`DatasetReader`] by reading
/// a [`GeoBox`] sized up to `max_size` and applying exact coverage-weighted polygon statistics.
pub async fn compute_dataset_polygon_stats<R: DatasetReader>(
    reader: &R,
    pm: &PolygonMask,
    bbox_wgs84: [f64; 4],
    max_size: u32,
    read_opts: &ReadOpts,
    stats_opts: &StatsOptions,
) -> Result<serde_json::Value, TilerError> {
    let dim = max_size.clamp(16, 4096);
    let dx = (bbox_wgs84[2] - bbox_wgs84[0]).abs().max(1e-9);
    let dy = (bbox_wgs84[3] - bbox_wgs84[1]).abs().max(1e-9);
    let (w, h) = if dx >= dy {
        (dim, ((dim as f64 * (dy / dx)).round() as u32).clamp(1, dim))
    } else {
        (((dim as f64 * (dx / dy)).round() as u32).clamp(1, dim), dim)
    };
    let geobox = GeoBox::from_bbox(bbox_wgs84, CrsModel::Geographic, w, h)?;
    // Let `reader.read` admit its own I/O & decode buffers without holding a nested reservation
    // for downstream conversion/coverage buffers that do not exist yet (#1904).
    let buf = reader.read(&geobox, read_opts).await?;
    let n = buf.pixels();
    let sample_bytes = match &buf.storage {
        crate::buffer::RasterStorage::ContiguousChw { data, .. } => {
            data.sample_type().bytes_per_sample().max(1)
        }
        crate::buffer::RasterStorage::Heterogeneous(bands) => bands
            .iter()
            .map(|b| match b {
                crate::buffer::BandBuffer::Scalar(p) => p.sample_type().bytes_per_sample(),
                crate::buffer::BandBuffer::ComplexF32 { .. } => 8,
                crate::buffer::BandBuffer::ComplexF64 { .. } => 16,
            })
            .max()
            .unwrap_or(4)
            .max(1),
    };
    let mut work_lease = if let Some(budget) = reader.working_mem() {
        let exact_peak = estimate_dataset_zonal_working_bytes(
            buf.width(),
            buf.height(),
            buf.bands(),
            sample_bytes,
        )
        .ok_or_else(|| {
            TilerError::Work(budget.reject_too_large_at(
                cogzilla_raster::WorkingMemorySite::StatisticsPolygonPlanes,
                u64::MAX,
            ))
        })?;
        if exact_peak >= crate::context::WORKING_MEM_RESERVE_THRESHOLD {
            budget.try_acquire_at(
                cogzilla_raster::WorkingMemorySite::StatisticsPolygonPlanes,
                exact_peak,
            )?
        } else {
            cogzilla_raster::WorkingMemoryLease::inert()
        }
    } else {
        cogzilla_raster::WorkingMemoryLease::inert()
    };
    let alpha = buf.mask.to_alpha_vec(n);
    let (mut planes, mut keys, mut names) =
        (Vec::with_capacity(buf.bands()), Vec::with_capacity(buf.bands()), Vec::with_capacity(buf.bands()));
    for b in 0..buf.bands() {
        let mut p = buf
            .band_to_f32(b)
            .ok_or_else(|| TilerError::BadRequest(format!("missing band {b}")))?;
        for (v, &a) in p.iter_mut().zip(alpha.iter()) {
            if a == 0 {
                *v = f32::NAN;
            }
        }
        let key = format!("b{}", b + 1);
        let name = buf.band_meta.get(b).map(|m| m.name.clone()).filter(|s| !s.is_empty()).unwrap_or_else(|| key.clone());
        planes.push(p);
        keys.push(key);
        names.push(name);
    }
    let n_bands = planes.len();
    drop(buf);
    drop(alpha);
    let stats_peak = cogzilla_raster::checked_working_bytes(&[w as usize, h as usize, n_bands.max(1), 4])
        .and_then(|p| {
            let n_px = cogzilla_raster::checked_working_bytes(&[w as usize, h as usize])?;
            p.checked_add(
                n_px.checked_mul(24)?
                    .checked_add((h as u64).checked_mul(8)?)?,
            )
        })
        .unwrap_or(u64::MAX);
    work_lease.shrink_to(stats_peak);
    let band_slices: Vec<(&str, &str, &[f32])> = planes
        .iter()
        .enumerate()
        .map(|(i, p)| (keys[i].as_str(), names[i].as_str(), p.as_slice()))
        .collect();
    Ok(compute_exact_grid_polygon_stats(&band_slices, bbox_wgs84, w as usize, h as usize, pm, stats_opts)?)
}

/// Stream zonal statistics from a cloud-native `zones_url` (`FlatGeobuf` / `GeoParquet`) against
/// any [`DatasetReader`].
pub async fn compute_dataset_zone_stats<S: ByteStore, R: DatasetReader + 'static>(
    store: S,
    reader: Arc<R>,
    zones_url: &str,
    max_size: u32,
    read_opts: ReadOpts,
    stats_opts: StatsOptions,
    stream_opts: &ZoneStreamOptions,
) -> Result<Vec<ZoneStatsRecord>, TilerError> {
    let (read_opts, stats_opts) = (Arc::new(read_opts), Arc::new(stats_opts));
    let (records, _) = collect_zone_stats(store, zones_url, stream_opts, move |pm, bbox| {
        let (reader, read_opts, stats_opts) =
            (Arc::clone(&reader), Arc::clone(&read_opts), Arc::clone(&stats_opts));
        async move {
            let stats = compute_dataset_polygon_stats(reader.as_ref(), &pm, bbox, max_size, &read_opts, &stats_opts).await?;
            Ok((stats, Vec::new()))
        }
    })
    .await?;
    Ok(records)
}

#[cfg(all(test, feature = "parquet"))]
mod tests {
    use super::*;
    use cogzilla_parquet::{GeoCrs, GeoCrsState};
    use serde_json::json;

    #[test]
    fn resolve_zone_crs_distinguishes_default_unknown_crs84_and_projected() {
        let wgs84_bounds = Some([-122.5, 37.7, -122.4, 37.8]);

        // Omitted CRS -> DefaultCrs84 -> None (WGS84 lon/lat) + WGS84 query bbox
        let default_info = ZoneCrsInfo::GeoParquet(GeoCrsState::DefaultCrs84);
        let (crs, qbbox) =
            resolve_zone_crs_and_bbox(None, Some(&default_info), wgs84_bounds, None).unwrap();
        assert!(crs.is_none(), "DefaultCrs84 should resolve to WGS84 (None)");
        assert!(qbbox.is_some(), "DefaultCrs84 should preserve WGS84 query bbox");

        // Explicit `"crs": null` -> Unknown -> BadRequest when no explicit coord_crs override
        let unknown_info = ZoneCrsInfo::GeoParquet(GeoCrsState::Unknown);
        let err = resolve_zone_crs_and_bbox(None, Some(&unknown_info), wgs84_bounds, None)
            .expect_err("Unknown GeoParquet CRS must be rejected when coord_crs is absent");
        assert!(
            matches!(err, TilerError::BadRequest(ref msg) if msg.contains("unknown CRS")),
            "expected BadRequest mentioning unknown CRS, got {err:?}"
        );

        // Explicit `"crs": null` with explicit coord_crs override -> allowed
        let explicit_utm = CrsModel::from_epsg(32610).unwrap();
        let (crs_override, _) = resolve_zone_crs_and_bbox(
            Some(&explicit_utm),
            Some(&unknown_info),
            wgs84_bounds,
            None,
        )
        .unwrap();
        assert!(crs_override.is_some());

        // Explicit OGC:CRS84 -> WGS84 (None)
        let crs84_json = json!({
            "type": "GeographicCRS",
            "name": "WGS 84 (CRS84)",
            "id": { "authority": "OGC", "code": "CRS84" }
        });
        let crs84_info = ZoneCrsInfo::GeoParquet(GeoCrsState::Declared(
            GeoCrs::from_json(&crs84_json).unwrap(),
        ));
        let (crs, _) =
            resolve_zone_crs_and_bbox(None, Some(&crs84_info), wgs84_bounds, None).unwrap();
        assert!(crs.is_none());

        // Explicit projected CRS (EPSG:32610) -> Some(CrsModel)
        let utm_json = json!({
            "type": "ProjectedCRS",
            "name": "WGS 84 / UTM zone 10N",
            "id": { "authority": "EPSG", "code": 32610 }
        });
        let utm_info = ZoneCrsInfo::GeoParquet(GeoCrsState::Declared(
            GeoCrs::from_json(&utm_json).unwrap(),
        ));
        let (crs, _) =
            resolve_zone_crs_and_bbox(None, Some(&utm_info), wgs84_bounds, None).unwrap();
        assert!(crs.is_some(), "Projected EPSG:32610 must resolve to projected CrsModel");
    }
}

#[cfg(test)]
mod unit_tests {
    use super::*;
    use std::collections::BTreeMap;
    use cogzilla_io::MemoryByteStore;
    use cogzilla_raster::SampleType;
    use cogzilla_tiff::geotiff::{GeoTiffGridSpec, GeoTiffWriteOptions, write_geotiff_typed_f32_chw_with_options};
    use cogzilla_zonal::zones::{ZoneGeometry, ZoneValue};

    use crate::cog::TilerContext;
    use crate::cog_reader::CogReader;

    fn square_poly(x0: f64, y0: f64, x1: f64, y1: f64) -> ZoneGeometry {
        ZoneGeometry::Polygon(vec![vec![
            [x0, y0],
            [x1, y0],
            [x1, y1],
            [x0, y1],
            [x0, y0],
        ]])
    }

    #[test]
    fn zone_stats_record_geojson_and_ndjson_formatting() {
        let mut props = serde_json::Map::new();
        props.insert("name".into(), serde_json::json!("parcel-1"));
        let rec = ZoneStatsRecord {
            id: serde_json::json!(42),
            properties: props,
            geometry: Some(serde_json::json!({"type": "Point", "coordinates": [0.0, 0.0]})),
            statistics: serde_json::json!({"b1": {"mean": 12.5}}),
        };

        let mut ndjson = String::new();
        rec.append_ndjson_line(&mut ndjson, false);
        let parsed_nd: serde_json::Value = serde_json::from_str(ndjson.trim()).unwrap();
        assert_eq!(parsed_nd["id"], 42);
        assert!(parsed_nd.get("geometry").is_none());
        assert_eq!(parsed_nd["statistics"]["b1"]["mean"], 12.5);

        let feat_with_geom = rec.clone().into_geojson_feature(true);
        assert_eq!(feat_with_geom["type"], "Feature");
        assert_eq!(feat_with_geom["id"], 42);
        assert_eq!(feat_with_geom["geometry"]["type"], "Point");
        assert_eq!(feat_with_geom["properties"]["statistics"]["b1"]["mean"], 12.5);

        let feat_no_geom = rec.into_geojson_feature(false);
        assert!(feat_no_geom["geometry"].is_null());
    }

    #[test]
    fn parse_crs_identifier_and_intersect_wgs84_bounds() {
        assert!(parse_crs_identifier("EPSG:4326").unwrap().is_wgs84_degrees());
        assert!(!parse_crs_identifier("EPSG:3857").unwrap().is_wgs84_degrees());
        assert!(!parse_crs_identifier("3857").unwrap().is_wgs84_degrees());
        assert!(matches!(parse_crs_identifier("NOT_A_CRS"), Err(TilerError::BadRequest(_))));

        assert_eq!(intersect_wgs84_bounds(None, None), None);
        assert_eq!(
            intersect_wgs84_bounds(Some([-10.0, 40.0, -9.0, 41.0]), None),
            Some([-10.0, 40.0, -9.0, 41.0])
        );
        assert_eq!(
            intersect_wgs84_bounds(None, Some([-9.5, 40.2, -8.5, 40.8])),
            Some([-9.5, 40.2, -8.5, 40.8])
        );
        assert_eq!(
            intersect_wgs84_bounds(
                Some([-10.0, 40.0, -9.0, 41.0]),
                Some([-9.5, 40.2, -8.5, 40.8])
            ),
            Some([-9.5, 40.2, -9.0, 40.8])
        );
    }

    #[test]
    fn resolve_zone_crs_and_bbox_covers_fgb_meta_and_edge_bboxes() {
        let bounds = Some([-10.0, 40.0, -9.0, 41.0]);

        // OGC CRS84 FGB metadata -> None (WGS84)
        let crs84 = ZoneCrsInfo::Fgb(ZoneCrsMeta {
            org: Some("OGC".into()),
            code: 84,
            name: Some("WGS 84 (CRS84)".into()),
            code_string: None,
            wkt: None,
        });
        let (c, qb) = resolve_zone_crs_and_bbox(None, Some(&crs84), bounds, None).unwrap();
        assert!(c.is_none());
        assert!(qb.is_some());

        // Projected EPSG:3857 FGB metadata -> projected CrsModel + projected query bbox
        let epsg3857 = ZoneCrsInfo::Fgb(ZoneCrsMeta {
            org: Some("EPSG".into()),
            code: 3857,
            name: None,
            code_string: None,
            wkt: None,
        });
        let (c2, qb2) = resolve_zone_crs_and_bbox(None, Some(&epsg3857), bounds, None).unwrap();
        assert!(c2.is_some());
        let qb2 = qb2.unwrap();
        assert!(qb2[0] < -1_000_000.0 && qb2[2] > qb2[0]);

        // Inverted bbox yields empty sentinel [inf, inf, -inf, -inf]
        let (_, inv) = resolve_zone_crs_and_bbox(None, None, Some([10.0, 40.0, 5.0, 41.0]), None).unwrap();
        assert!(inv.unwrap()[0].is_infinite());

        // Global-width bbox (>= 359 deg) skips spatial pruning
        let (_, wide) = resolve_zone_crs_and_bbox(None, None, Some([-180.0, -80.0, 180.0, 80.0]), None).unwrap();
        assert!(wide.is_none());

        // Projected file bbox with no CRS metadata skips pruning
        let (_, proj_fb) = resolve_zone_crs_and_bbox(
            None,
            None,
            bounds,
            Some([-1_200_000.0, 4_800_000.0, -1_000_000.0, 5_000_000.0]),
        )
        .unwrap();
        assert!(proj_fb.is_none());
    }

    #[tokio::test]
    async fn process_zone_batch_evaluates_multiple_features_and_rejects_bad_srid() {
        let mut props = BTreeMap::new();
        props.insert("zone".into(), ZoneValue::String("A".into()));
        let batch = vec![
            ZoneFeature {
                id: Some(ZoneValue::Int(1)),
                properties: props.clone(),
                geometry: square_poly(-9.8, 40.2, -9.2, 40.8),
                srid: None,
            },
            ZoneFeature {
                id: Some(ZoneValue::Int(2)),
                properties: props,
                geometry: square_poly(-9.6, 40.4, -9.4, 40.6),
                srid: None,
            },
        ];
        let compute = Arc::new(|_pm: Arc<PolygonMask>, bbox: [f64; 4]| async move {
            Ok::<_, TilerError>((
                serde_json::json!({"width": bbox[2] - bbox[0]}),
                vec!["mem://a.tif".to_string()],
            ))
        });
        let (records, assets) = process_zone_batch(batch, None, true, 2, &compute).await.unwrap();
        assert_eq!(records.len(), 2);
        assert_eq!(records[0].id, serde_json::json!(1));
        assert_eq!(records[1].id, serde_json::json!(2));
        assert!(records[0].geometry.is_some());
        assert_eq!(assets, vec!["mem://a.tif".to_string()]);

        // Unsupported EWKB SRID > u16::MAX returns BadRequest
        let bad = vec![ZoneFeature {
            id: None,
            properties: BTreeMap::new(),
            geometry: square_poly(0.0, 0.0, 1.0, 1.0),
            srid: Some(999_999),
        }];
        let err = process_zone_batch(bad, None, false, 1, &compute).await.unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(msg) if msg.contains("SRID")));
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[tokio::test]
    async fn process_zone_batch_retries_busy_zones_sequentially_preserving_order_1904() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use cogzilla_raster::WorkingMemoryBudget;

        // 4 zones that each need 12 MiB on a 16 MiB budget: each fits singly, but never 2 concurrently.
        let batch: Vec<ZoneFeature> = (0..4)
            .map(|i| ZoneFeature {
                id: Some(ZoneValue::Int(i + 1)),
                properties: BTreeMap::new(),
                geometry: square_poly(i as f64, 0.0, (i + 1) as f64, 1.0),
                srid: None,
            })
            .collect();

        let budget = Arc::new(WorkingMemoryBudget::new(16 * 1024 * 1024));
        let saw_busy = Arc::new(AtomicUsize::new(0));
        let busy_notify = Arc::new(tokio::sync::Notify::new());

        let compute = Arc::new({
            let budget = Arc::clone(&budget);
            let saw_busy = Arc::clone(&saw_busy);
            let busy_notify = Arc::clone(&busy_notify);
            move |_mask: Arc<PolygonMask>, bbox: [f64; 4]| {
                let budget = Arc::clone(&budget);
                let saw_busy = Arc::clone(&saw_busy);
                let busy_notify = Arc::clone(&busy_notify);
                async move {
                    let _lease = match budget.try_acquire(12 * 1024 * 1024) {
                        Ok(l) => l,
                        Err(e) => {
                            saw_busy.fetch_add(1, Ordering::Relaxed);
                            busy_notify.notify_waiters();
                            return Err(TilerError::Work(e));
                        }
                    };
                    // Hold the lease briefly until a sibling worker hits WorkError::Busy so
                    // intra-request contention is deterministically exercised.
                    if saw_busy.load(Ordering::Relaxed) == 0 {
                        let _ = tokio::time::timeout(
                            std::time::Duration::from_millis(50),
                            busy_notify.notified(),
                        )
                        .await;
                    }
                    Ok((serde_json::json!({ "x0": bbox[0] }), vec!["mem://z.tif".to_string()]))
                }
            }
        });

        let (records, assets) = process_zone_batch(batch, None, false, 4, &compute)
            .await
            .expect("busy sibling zones should be retried sequentially and succeed");
        assert!(
            saw_busy.load(Ordering::Relaxed) >= 1,
            "expected at least one WorkError::Busy during parallel batch"
        );
        assert_eq!(records.len(), 4);
        for (i, rec) in records.iter().enumerate() {
            assert_eq!(rec.id, serde_json::json!(i + 1));
            assert_eq!(rec.statistics["x0"], serde_json::json!(i as f64));
        }
        assert_eq!(assets, vec!["mem://z.tif".to_string()]);
        assert_eq!(budget.snapshot().live_bytes, 0);
    }

    #[tokio::test]
    async fn compute_dataset_polygon_stats_covers_continuous_nodata_empty_and_categorical() {
        // 16x16 raster on [-10, 40, -9, 41]: left half = 1.0, right half = 2.0, row 0 = NaN (nodata)
        let (w, h) = (16u32, 16u32);
        let mut raw = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let v: f32 = if y == 0 {
                    f32::NAN
                } else if x < w / 2 {
                    1.0
                } else {
                    2.0
                };
                raw.extend_from_slice(&v.to_le_bytes());
            }
        }
        let tif = write_geotiff_typed_f32_chw_with_options(
            &raw,
            SampleType::Float32,
            None,
            None,
            |v| v,
            GeoTiffGridSpec {
                width: w,
                height: h,
                bbox: [-10.0, 40.0, -9.0, 41.0],
                epsg: 4326,
                return_mask: false,
                options: GeoTiffWriteOptions::default(),
            },
        )
        .to_vec();
        let store = MemoryByteStore::new();
        store.insert("mem://z.tif", tif);
        let ctx = Arc::new(TilerContext::new(store, 4 * 1024 * 1024));
        let reader = CogReader::open(ctx, "mem://z.tif").await.unwrap();

        // Continuous stats over full raster footprint (excludes NaN row)
        let (pm_full, bbox_full) =
            PolygonMask::from_zone_geometry_in_crs(&square_poly(-10.0, 40.0, -9.0, 41.0), None).unwrap();
        let cont = compute_dataset_polygon_stats(
            &reader,
            &pm_full,
            bbox_full,
            16,
            &ReadOpts::default(),
            &StatsOptions::default(),
        )
        .await
        .unwrap();
        let mean = cont["b1"]["mean"].as_f64().unwrap();
        assert!((mean - 1.5).abs() < 0.05, "expected mean ~1.5, got {mean}");
        assert!(cont["b1"]["valid_percent"].as_f64().unwrap() < 99.0);

        // Categorical stats count distinct classes 1 and 2
        let cat_opts = StatsOptions { categorical: true, ..StatsOptions::default() };
        let cat = compute_dataset_polygon_stats(
            &reader,
            &pm_full,
            bbox_full,
            16,
            &ReadOpts::default(),
            &cat_opts,
        )
        .await
        .unwrap();
        let cats = cat["b1"]["categories"].as_object().unwrap();
        assert!(cats.contains_key("1") && cats.contains_key("2"));

        // Disjoint polygon -> NotFound (outside dataset bounds)
        let (pm_out, bbox_out) =
            PolygonMask::from_zone_geometry_in_crs(&square_poly(10.0, 10.0, 11.0, 11.0), None).unwrap();
        let empty_err = compute_dataset_polygon_stats(
            &reader,
            &pm_out,
            bbox_out,
            16,
            &ReadOpts::default(),
            &StatsOptions::default(),
        )
        .await
        .unwrap_err();
        assert!(matches!(empty_err, TilerError::NotFound(_)));
    }

    #[tokio::test]
    async fn compute_dataset_polygon_stats_enforces_working_mem_too_large_and_busy_1904() {
        use cogzilla_raster::{WorkError, WorkingMemoryBudget};

        let raw: Vec<u8> = vec![5.0f32; 16 * 16]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let tif = write_geotiff_typed_f32_chw_with_options(
            &raw,
            SampleType::Float32,
            None,
            None,
            |v| v,
            GeoTiffGridSpec {
                width: 16,
                height: 16,
                bbox: [-10.0, 40.0, -9.0, 41.0],
                epsg: 4326,
                return_mask: false,
                options: GeoTiffWriteOptions::default(),
            },
        )
        .to_vec();
        let (pm, bbox) =
            PolygonMask::from_zone_geometry_in_crs(&square_poly(-10.0, 40.0, -9.0, 41.0), None)
                .unwrap();

        // 1024x1024 1-band f32 post-read peak: max(4 + 1 + 4 = 9 MiB, 4 + 24 MiB + 8 KiB = 28 MiB + 8 KiB).
        assert_eq!(
            estimate_dataset_zonal_working_bytes(1024, 1024, 1, 4),
            Some(28 * 1024 * 1024 + 8 * 1024)
        );

        // 1. Oversized (16 MiB budget < 28 MiB peak) -> WorkError::TooLarge.
        let store1 = MemoryByteStore::new();
        store1.insert("mem://ds_wm.tif", tif.clone());
        let tight = Arc::new(WorkingMemoryBudget::new(16 * 1024 * 1024));
        let ctx1 =
            Arc::new(TilerContext::new(store1, 4 * 1024 * 1024).with_working_mem(Arc::clone(&tight)));
        let reader1 = CogReader::open(ctx1, "mem://ds_wm.tif").await.unwrap();
        let err = compute_dataset_polygon_stats(
            &reader1,
            &pm,
            bbox,
            1024,
            &ReadOpts::default(),
            &StatsOptions::default(),
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err, TilerError::Work(WorkError::TooLarge { .. })),
            "expected WorkError::TooLarge, got {err:?}"
        );
        assert_eq!(tight.snapshot().live_bytes, 0);

        // 2. Contended (32 MiB budget with 12 MiB held -> 20 MiB free < 28 MiB) -> WorkError::Busy.
        let store2 = MemoryByteStore::new();
        store2.insert("mem://ds_wm.tif", tif);
        let shared = Arc::new(WorkingMemoryBudget::new(32 * 1024 * 1024));
        let ctx2 = Arc::new(
            TilerContext::new(store2, 4 * 1024 * 1024).with_working_mem(Arc::clone(&shared)),
        );
        let reader2 = CogReader::open(ctx2, "mem://ds_wm.tif").await.unwrap();
        let held = shared.try_acquire(12 * 1024 * 1024).unwrap();
        let err_busy = compute_dataset_polygon_stats(
            &reader2,
            &pm,
            bbox,
            1024,
            &ReadOpts::default(),
            &StatsOptions::default(),
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err_busy, TilerError::Work(WorkError::Busy { .. })),
            "expected WorkError::Busy, got {err_busy:?}"
        );

        // 3. Idle 32 MiB budget succeeds on a 1024x1024 1-band COG read (no nested Busy with reader.read).
        drop(held);
        let ok = compute_dataset_polygon_stats(
            &reader2,
            &pm,
            bbox,
            1024,
            &ReadOpts::default(),
            &StatsOptions::default(),
        )
        .await
        .unwrap();
        assert!((ok["b1"]["mean"].as_f64().unwrap() - 5.0).abs() < 1e-4);
        assert_eq!(shared.snapshot().live_bytes, 0);
    }
}
