//! Generic streaming `ZoneSource` evaluation (`GeoJSON`, FlatGeobuf `.fgb`, and GeoParquet
//! `zones_url` #812) returning structured [`ZoneStatsRecord`]s, plus a [`DatasetReader`]-generic
//! zonal statistics helper.

use std::collections::HashMap;
use std::future::Future;
use std::sync::Arc;

use cogzilla_io::zones::{ZoneCrsInfo, ZoneCrsMeta, ZoneFeature, ZoneFeatureStream, ZoneSource};
use cogzilla_io::{ByteStore, MaybeSend, MaybeSync};
use cogzilla_proj::CrsModel;
use cogzilla_tms::GeoBox;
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
        self.properties
            .insert("statistics".into(), self.statistics);
        let mut obj = serde_json::Map::new();
        obj.insert("type".into(), serde_json::Value::String("Feature".into()));
        if !self.id.is_null() {
            obj.insert("id".into(), self.id);
        }
        obj.insert(
            "geometry".into(),
            if return_geometry {
                self.geometry.unwrap_or(serde_json::Value::Null)
            } else {
                serde_json::Value::Null
            },
        );
        obj.insert(
            "properties".into(),
            serde_json::Value::Object(self.properties),
        );
        serde_json::Value::Object(obj)
    }

    /// Append this record as a single Newline-Delimited JSON (`application/x-ndjson`) line.
    pub fn append_ndjson_line(&self, out: &mut String, return_geometry: bool) {
        let mut line = serde_json::Map::new();
        if !self.id.is_null() {
            line.insert("id".into(), self.id.clone());
        }
        if return_geometry {
            line.insert(
                "geometry".into(),
                self.geometry.clone().unwrap_or(serde_json::Value::Null),
            );
        }
        line.insert(
            "properties".into(),
            serde_json::Value::Object(self.properties.clone()),
        );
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
    if s.eq_ignore_ascii_case("OGC:CRS84")
        || s.eq_ignore_ascii_case("CRS84")
        || s.eq_ignore_ascii_case("http://www.opengis.net/def/crs/OGC/1.3/CRS84")
        || s.eq_ignore_ascii_case("urn:ogc:def:crs:OGC:1.3:CRS84")
    {
        return Ok(CrsModel::Geographic);
    }
    if let Some(code_str) = s
        .strip_prefix("EPSG:")
        .or_else(|| s.strip_prefix("epsg:"))
        .or_else(|| s.rsplit('/').next().filter(|_| s.contains("EPSG")))
        .or_else(|| s.rsplit(':').next().filter(|_| s.to_ascii_uppercase().contains("EPSG")))
        && let Ok(code) = code_str.trim().parse::<u16>()
    {
        return CrsModel::from_epsg(code)
            .map_err(|e| TilerError::BadRequest(format!("unsupported CRS '{s}': {e}")));
    }
    if let Ok(code) = s.parse::<u16>() {
        return CrsModel::from_epsg(code)
            .map_err(|e| TilerError::BadRequest(format!("unsupported CRS '{s}': {e}")));
    }
    Err(TilerError::BadRequest(format!(
        "unsupported CRS identifier '{s}'"
    )))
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
        if effective_crs.is_none()
            && zone_crs.is_none()
            && zone_file_bbox.is_some_and(|fb| {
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
                let mut xmin = f64::INFINITY;
                let mut ymin = f64::INFINITY;
                let mut xmax = f64::NEG_INFINITY;
                let mut ymax = f64::NEG_INFINITY;
                for iy in 0..=4 {
                    let la = wb[1] + (wb[3] - wb[1]) * (iy as f64) / 4.0;
                    for ix in 0..=4 {
                        let lo = wb[0] + (wb[2] - wb[0]) * (ix as f64) / 4.0;
                        let (x, y) = crs.from_lonlat_deg(lo, la);
                        if !x.is_finite() || !y.is_finite() {
                            return None;
                        }
                        xmin = xmin.min(x);
                        ymin = ymin.min(y);
                        xmax = xmax.max(x);
                        ymax = ymax.max(y);
                    }
                }
                if !xmin.is_finite() || !ymin.is_finite() || xmax <= xmin || ymax <= ymin {
                    None
                } else {
                    let padx = (xmax - xmin) * 0.01;
                    let pady = (ymax - ymin) * 0.01;
                    Some([xmin - padx, ymin - pady, xmax + padx, ymax + pady])
                }
            }
        }
    });

    Ok((effective_crs, query_bbox))
}

fn resolve_geoparquet_crs(
    geo_crs: &cogzilla_parquet::GeoCrs,
) -> Result<Option<CrsModel>, TilerError> {
    if geo_crs.is_wgs84() {
        return Ok(None);
    }
    if let Some(auth) = geo_crs.authority.as_deref()
        && auth.eq_ignore_ascii_case("EPSG")
    {
        if let Some(code_i64) = geo_crs.code
            && let Ok(code) = u16::try_from(code_i64)
        {
            let model = CrsModel::from_epsg(code).map_err(|e| {
                TilerError::BadRequest(format!("unsupported GeoParquet CRS EPSG:{code}: {e}"))
            })?;
            return Ok((!model.is_wgs84_degrees()).then_some(model));
        }
        return Err(TilerError::BadRequest(format!(
            "unsupported GeoParquet CRS {:?}:{:?} (pass ?coord_crs=EPSG:<code>)",
            geo_crs.authority, geo_crs.code
        )));
    }
    if let Some(s) = geo_crs.raw.as_str()
        && let Ok(model) = parse_crs_identifier(s)
    {
        return Ok((!model.is_wgs84_degrees()).then_some(model));
    }
    Err(TilerError::BadRequest(
        "GeoParquet contains CRS without a recognized EPSG code; pass ?coord_crs=EPSG:<code>"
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
    if meta.code > 0 {
        if let Ok(code) = u16::try_from(meta.code) {
            let model = CrsModel::from_epsg(code).map_err(|e| {
                TilerError::BadRequest(format!("unsupported FlatGeobuf CRS EPSG:{code}: {e}"))
            })?;
            return Ok((!model.is_wgs84_degrees()).then_some(model));
        }
        return Err(TilerError::BadRequest(format!(
            "unsupported FlatGeobuf CRS code {} (pass ?coord_crs=EPSG:<code>)",
            meta.code
        )));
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
    if let Some(wkt) = meta.wkt.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        if let Some(code) = extract_epsg_from_wkt(wkt) {
            let model = CrsModel::from_epsg(code).map_err(|e| {
                TilerError::BadRequest(format!(
                    "unsupported FlatGeobuf WKT CRS EPSG:{code}: {e}"
                ))
            })?;
            return Ok((!model.is_wgs84_degrees()).then_some(model));
        }
        return Err(TilerError::BadRequest(
            "FlatGeobuf contains WKT CRS without a recognized EPSG code; pass ?coord_crs=EPSG:<code>"
                .into(),
        ));
    }
    Ok(None)
}

fn extract_epsg_from_wkt(wkt: &str) -> Option<u16> {
    for pat in [r#"ID["EPSG","#, r#"AUTHORITY["EPSG","#] {
        if let Some(pos) = wkt.rfind(pat) {
            let rest = &wkt[pos + pat.len()..];
            let digits: String = rest
                .trim_start_matches(|c: char| c == '"' || c.is_ascii_whitespace())
                .chars()
                .take_while(|c| c.is_ascii_digit())
                .collect();
            if let Ok(code) = digits.parse::<u16>() {
                return Some(code);
            }
        }
    }
    None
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
                let resolved = if let Ok(code) = u16::try_from(srid) {
                    let model = CrsModel::from_epsg(code).map_err(|err| {
                        TilerError::BadRequest(format!(
                            "unsupported zone EWKB SRID EPSG:{code}: {err}"
                        ))
                    })?;
                    (!model.is_wgs84_degrees()).then_some(model)
                } else {
                    return Err(TilerError::BadRequest(format!(
                        "unsupported zone EWKB SRID {srid} (pass ?coord_crs=EPSG:<code>)"
                    )));
                };
                e.insert(resolved);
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
    if n > 1 && max_workers > 1 {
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
                loop {
                    let i = next_c.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i >= tasks_c.len() {
                        break;
                    }
                    let (ref mask, bbox) = tasks_c[i];
                    let res = compute_c(mask.clone(), bbox).await?;
                    local.push((i, res));
                }
                Ok::<_, TilerError>(local)
            });
        }
        while let Some(joined) = set.join_next().await {
            let worker_res = joined
                .map_err(|e| TilerError::BadRequest(format!("zone worker failed: {e}")))??;
            for (i, res) in worker_res {
                stats_slots[i] = Some(res);
            }
        }
    } else {
        for (idx, (mask, bbox, _, _, _)) in prepped.iter().enumerate() {
            let res = compute(mask.clone(), *bbox).await?;
            stats_slots[idx] = Some(res);
        }
    }
    #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
    {
        let _ = max_workers;
        for (idx, (mask, bbox, _, _, _)) in prepped.iter().enumerate() {
            let res = compute(mask.clone(), *bbox).await?;
            stats_slots[idx] = Some(res);
        }
    }

    let mut out = Vec::with_capacity(n);
    let mut x_assets = Vec::new();
    for (idx, (_, _, id, properties, geometry)) in prepped.into_iter().enumerate() {
        let (statistics, used) = stats_slots[idx].take().expect("all batch slots populated");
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
    let buf = reader.read(&geobox, read_opts).await?;
    let n = buf.pixels();
    let alpha = buf.mask.to_alpha_vec(n);
    let mut planes = Vec::with_capacity(buf.bands());
    let mut keys = Vec::with_capacity(buf.bands());
    let mut names = Vec::with_capacity(buf.bands());
    for b in 0..buf.bands() {
        let mut p = buf
            .band_to_f32(b)
            .ok_or_else(|| TilerError::BadRequest(format!("missing band {b}")))?;
        for (v, &a) in p.iter_mut().zip(alpha.iter()) {
            if a == 0 {
                *v = f32::NAN;
            }
        }
        planes.push(p);
        keys.push(format!("b{}", b + 1));
        let name = buf
            .band_meta
            .get(b)
            .map(|m| m.name.clone())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| format!("b{}", b + 1));
        names.push(name);
    }
    let band_slices: Vec<(&str, &str, &[f32])> = planes
        .iter()
        .enumerate()
        .map(|(i, p)| (keys[i].as_str(), names[i].as_str(), p.as_slice()))
        .collect();
    Ok(compute_exact_grid_polygon_stats(
        &band_slices,
        bbox_wgs84,
        w as usize,
        h as usize,
        pm,
        stats_opts,
    ))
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
    let read_opts = Arc::new(read_opts);
    let stats_opts = Arc::new(stats_opts);
    let (records, _) = collect_zone_stats(store, zones_url, stream_opts, move |pm, bbox| {
        let reader = Arc::clone(&reader);
        let read_opts = Arc::clone(&read_opts);
        let stats_opts = Arc::clone(&stats_opts);
        async move {
            let stats = compute_dataset_polygon_stats(
                reader.as_ref(),
                &pm,
                bbox,
                max_size,
                &read_opts,
                &stats_opts,
            )
            .await?;
            Ok((stats, Vec::new()))
        }
    })
    .await?;
    Ok(records)
}
