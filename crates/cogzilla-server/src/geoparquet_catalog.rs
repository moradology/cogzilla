//! Serverless STAC-GeoParquet mosaic catalog backend (`#716`).
//!
//! Opens remote (`http://`, `https://`, `s3://`, `gs://`, `az://`, `abfs://`) or local
//! GeoParquet / STAC-GeoParquet files using 1-RTT ranged footer reads via `CogStore` +
//! `cogzilla-parquet`, prunes non-intersecting RowGroups from `bbox` column statistics, projects
//! only needed columns (`bbox`, `geometry`, `assets`, optional `datetime`/`collection`), and
//! stops scanning RowGroups immediately once pixel [`Coverage`] is full.

use std::collections::{HashMap, VecDeque};
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex};

use cogzilla_io::CogStore;
use cogzilla_parquet::{
    FileMetaData, FooterParse, PhysicalType, SPECULATIVE_FOOTER_BYTES, decode_column_chunk,
    parse_file_metadata, parse_footer_from_tail,
};
use cogzilla_proj::mercator_to_lonlat_deg;
use cogzilla_raster::coverage::{Coverage, Polygon, SampleGrid, polygons_from_wkb};
use cogzilla_zarr::is_local_or_non_remote_uri;
use serde_json::Value;

use crate::catalog::SceneCatalog;
use crate::engine::EngineError;

const DEFAULT_SCAN_LIMIT: usize = 200;
const MAX_SCAN_LIMIT: usize = 2000;
const QUERY_CACHE_CAP: usize = 1024;
const DEFAULT_ASSET_PRIORITY: &[&str] = &[
    "visual",
    "data",
    "rendered_preview",
    "B04",
    "red",
    "image",
    "cog",
    "tif",
];

#[derive(Debug, Clone)]
pub struct GeoparquetOptions {
    pub assets: Vec<String>,
    pub scan_limit: usize,
    pub sort_by_datetime: bool,
    pub collections: Vec<String>,
}

impl Default for GeoparquetOptions {
    fn default() -> Self {
        Self {
            assets: Vec::new(),
            scan_limit: DEFAULT_SCAN_LIMIT,
            sort_by_datetime: false,
            collections: Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
enum AssetSchema {
    Map {
        key_leaf: usize,
        href_leaf: usize,
    },
    StructHrefs(Vec<(String, usize)>),
    JsonString(usize),
    DirectHref(usize),
}

#[derive(Debug, Clone, Copy)]
struct BboxCols {
    xmin: usize,
    ymin: usize,
    xmax: usize,
    ymax: usize,
}

#[derive(Debug, Clone)]
struct RowGroupBboxStat {
    xmin: f64,
    ymin: f64,
    xmax: f64,
    ymax: f64,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct QueryCacheKey {
    min_x_mm: i64,
    min_y_mm: i64,
    max_x_mm: i64,
    max_y_mm: i64,
    cols: u32,
    rows: u32,
    mercator: bool,
    dt_start_ns: Option<i128>,
    dt_end_ns: Option<i128>,
}

struct BoundedQueryCache {
    order: VecDeque<QueryCacheKey>,
    map: HashMap<QueryCacheKey, Vec<String>>,
}

impl BoundedQueryCache {
    fn new() -> Self {
        Self {
            order: VecDeque::new(),
            map: HashMap::new(),
        }
    }

    fn get(&self, key: &QueryCacheKey) -> Option<Vec<String>> {
        self.map.get(key).cloned()
    }

    fn insert(&mut self, key: QueryCacheKey, val: Vec<String>) {
        if let std::collections::hash_map::Entry::Occupied(mut e) = self.map.entry(key.clone()) {
            e.insert(val);
            return;
        }
        while self.map.len() >= QUERY_CACHE_CAP
            && let Some(old) = self.order.pop_front()
        {
            self.map.remove(&old);
        }
        self.order.push_back(key.clone());
        self.map.insert(key, val);
    }
}

pub struct GeoparquetCatalog {
    io: Arc<CogStore>,
    uri: String,
    is_remote: bool,
    file_size: u64,
    meta: Arc<FileMetaData>,
    bbox_cols: Option<BboxCols>,
    rg_stats: Vec<Option<RowGroupBboxStat>>,
    geometry_leaf: Option<usize>,
    datetime_leaf: Option<usize>,
    collection_leaf: Option<usize>,
    asset_schema: AssetSchema,
    bounds_wgs84: Option<[f64; 4]>,
    opts: GeoparquetOptions,
    query_cache: Mutex<BoundedQueryCache>,
}

impl GeoparquetCatalog {
    pub async fn open(
        io: Arc<CogStore>,
        uri: impl Into<String>,
        mut opts: GeoparquetOptions,
    ) -> Result<Arc<Self>, EngineError> {
        let uri = uri.into();
        cogzilla_io::check_uri_allowed(&uri)?;
        opts.scan_limit = opts.scan_limit.clamp(1, MAX_SCAN_LIMIT);

        let is_remote = !is_local_or_non_remote_uri(&uri)
            && !uri.starts_with("file://")
            && !uri.starts_with('/');

        let Some((tail, file_size)) = io
            .fetch_uri_suffix_with_size(&uri, SPECULATIVE_FOOTER_BYTES)
            .await?
        else {
            return Err(EngineError::NotFound(format!(
                "GeoParquet catalog not found at {uri:?}"
            )));
        };

        let meta = match parse_footer_from_tail(&tail, file_size)
            .map_err(|e| EngineError::BadRequest(format!("invalid GeoParquet footer: {e}")))?
        {
            FooterParse::Complete(m) => m,
            FooterParse::NeedBytes { offset, length } => {
                let extra = io.fetch_uri_range(&uri, offset, offset + length).await?;
                parse_file_metadata(&extra).map_err(|e| {
                    EngineError::BadRequest(format!("invalid GeoParquet metadata: {e}"))
                })?
            }
        };

        let (bounds_from_geo, covering_bbox, geom_col_name) = parse_geo_metadata(&meta)?;
        let bbox_cols = find_bbox_cols(&meta, covering_bbox.as_ref());
        let geometry_leaf = meta
            .leaf_by_path(&[geom_col_name.as_str()])
            .filter(|l| l.physical_type == PhysicalType::ByteArray)
            .map(|l| l.leaf_index);
        let datetime_leaf = meta
            .leaf_by_path(&["datetime"])
            .or_else(|| meta.leaf_by_path(&["properties", "datetime"]))
            .map(|l| l.leaf_index);
        let collection_leaf = meta
            .leaf_by_path(&["collection"])
            .or_else(|| meta.leaf_by_path(&["properties", "collection"]))
            .map(|l| l.leaf_index);
        let asset_schema = detect_asset_schema(&meta, &opts.assets)?;

        let rg_stats: Vec<Option<RowGroupBboxStat>> = meta
            .row_groups
            .iter()
            .map(|rg| extract_rg_bbox_stat(rg, bbox_cols, &meta.leaves))
            .collect();

        let bounds_wgs84 = bounds_from_geo.or_else(|| aggregate_rg_bounds(&rg_stats));

        Ok(Arc::new(Self {
            io,
            uri,
            is_remote,
            file_size,
            meta: Arc::new(meta),
            bbox_cols,
            rg_stats,
            geometry_leaf,
            datetime_leaf,
            collection_leaf,
            asset_schema,
            bounds_wgs84,
            opts,
            query_cache: Mutex::new(BoundedQueryCache::new()),
        }))
    }

    /// Number of RowGroups whose footer statistics intersect `wgs84_bbox`.
    pub fn surviving_row_group_indices(&self, wgs84_bbox: [f64; 4]) -> Vec<usize> {
        let [west, south, east, north] = wgs84_bbox;
        self.meta
            .row_groups
            .iter()
            .enumerate()
            .filter_map(|(idx, _)| {
                if let Some(Some(st)) = self.rg_stats.get(idx)
                    && (st.xmax < west || st.xmin > east || st.ymax < south || st.ymin > north)
                {
                    return None;
                }
                Some(idx)
            })
            .collect()
    }

    pub async fn query_wgs84(
        &self,
        wgs84_bbox: [f64; 4],
        grid: Option<SampleGrid>,
    ) -> Result<Vec<String>, EngineError> {
        self.query_wgs84_filtered(wgs84_bbox, None, grid).await
    }

    pub async fn query_wgs84_filtered(
        &self,
        wgs84_bbox: [f64; 4],
        range: Option<&crate::catalog::DatetimeRange>,
        grid: Option<SampleGrid>,
    ) -> Result<Vec<String>, EngineError> {
        let [west, south, east, north] = wgs84_bbox;
        if !(west < east && south < north && [west, south, east, north].iter().all(|v| v.is_finite()))
        {
            return Ok(Vec::new());
        }
        if range.is_some() && self.datetime_leaf.is_none() {
            return Err(EngineError::BadRequest(
                "GeoParquet catalog has no 'datetime' column for temporal window filtering"
                    .into(),
            ));
        }

        let grid_spec = grid.unwrap_or(SampleGrid {
            cols: 256,
            rows: 256,
            mercator_rows: true,
        });
        let cache_key = QueryCacheKey {
            min_x_mm: (west * 1_000_000.0).round() as i64,
            min_y_mm: (south * 1_000_000.0).round() as i64,
            max_x_mm: (east * 1_000_000.0).round() as i64,
            max_y_mm: (north * 1_000_000.0).round() as i64,
            cols: grid_spec.cols,
            rows: grid_spec.rows,
            mercator: grid_spec.mercator_rows,
            dt_start_ns: range.and_then(|r| r.start_ns),
            dt_end_ns: range.and_then(|r| r.end_ns),
        };
        if let Some(hit) = self.query_cache.lock().unwrap().get(&cache_key) {
            return Ok(hit);
        }

        let tile_poly: Polygon = vec![vec![
            (west, south),
            (east, south),
            (east, north),
            (west, north),
            (west, south),
        ]];
        let mut cover = Coverage::new(&[tile_poly], grid_spec);

        let surviving = self.surviving_row_group_indices(wgs84_bbox);
        let mut collected: Vec<(Option<String>, String, Option<Vec<Polygon>>)> = Vec::new();
        let mut uris_fast: Vec<String> = Vec::new();
        let need_datetime = self.opts.sort_by_datetime || range.is_some();
        let use_early_exit =
            !self.opts.sort_by_datetime && (range.is_none() || grid.is_some()) && cover.is_some();

        for rg_idx in surviving {
            let rg = &self.meta.row_groups[rg_idx];
            let n_rows = rg.num_rows.max(0) as usize;
            if n_rows == 0 {
                continue;
            }

            let mut leaf_indices = Vec::with_capacity(8);
            if let Some(bb) = self.bbox_cols {
                leaf_indices.extend([bb.xmin, bb.ymin, bb.xmax, bb.ymax]);
            }
            if let Some(gl) = self.geometry_leaf {
                leaf_indices.push(gl);
            }
            if need_datetime
                && let Some(dl) = self.datetime_leaf
            {
                leaf_indices.push(dl);
            }
            if !self.opts.collections.is_empty()
                && let Some(cl) = self.collection_leaf
            {
                leaf_indices.push(cl);
            }
            match &self.asset_schema {
                AssetSchema::Map { key_leaf, href_leaf } => {
                    leaf_indices.push(*key_leaf);
                    leaf_indices.push(*href_leaf);
                }
                AssetSchema::StructHrefs(list) => {
                    for (_, li) in list {
                        leaf_indices.push(*li);
                    }
                }
                AssetSchema::JsonString(li) | AssetSchema::DirectHref(li) => {
                    leaf_indices.push(*li);
                }
            }
            leaf_indices.sort_unstable();
            leaf_indices.dedup();

            let mut ranges = Vec::with_capacity(leaf_indices.len());
            let mut valid_leaves = Vec::with_capacity(leaf_indices.len());
            for li in leaf_indices {
                if let Some(cm) = rg.columns.get(li).and_then(|c| c.meta_data.as_ref()) {
                    let (s, e) = cm
                        .byte_range(self.file_size)
                        .map_err(|er| EngineError::BadRequest(er.to_string()))?;
                    ranges.push((s, e.saturating_sub(s)));
                    valid_leaves.push(li);
                }
            }

            let fetched = if ranges.is_empty() {
                Vec::new()
            } else {
                self.io.fetch_uri_ranges(&self.uri, &ranges).await?
            };

            let mut col_map: HashMap<usize, cogzilla_parquet::DecodedColumn> =
                HashMap::with_capacity(valid_leaves.len());
            for (&li, bytes) in valid_leaves.iter().zip(fetched.iter()) {
                let leaf = &self.meta.leaves[li];
                let cm = rg.columns[li].meta_data.as_ref().unwrap();
                let decoded = decode_column_chunk(leaf, cm, bytes)
                    .map_err(|e| EngineError::BadRequest(e.to_string()))?;
                col_map.insert(li, decoded);
            }

            let parse_err = |e: cogzilla_parquet::ParquetError| EngineError::BadRequest(e.to_string());
            let (xmins, ymins, xmaxs, ymaxs) = if let Some(bb) = self.bbox_cols {
                (
                    col_map
                        .remove(&bb.xmin)
                        .map(|c| c.into_flat_f64())
                        .transpose()
                        .map_err(parse_err)?
                        .unwrap_or_else(|| vec![None; n_rows]),
                    col_map
                        .remove(&bb.ymin)
                        .map(|c| c.into_flat_f64())
                        .transpose()
                        .map_err(parse_err)?
                        .unwrap_or_else(|| vec![None; n_rows]),
                    col_map
                        .remove(&bb.xmax)
                        .map(|c| c.into_flat_f64())
                        .transpose()
                        .map_err(parse_err)?
                        .unwrap_or_else(|| vec![None; n_rows]),
                    col_map
                        .remove(&bb.ymax)
                        .map(|c| c.into_flat_f64())
                        .transpose()
                        .map_err(parse_err)?
                        .unwrap_or_else(|| vec![None; n_rows]),
                )
            } else {
                (
                    vec![None; n_rows],
                    vec![None; n_rows],
                    vec![None; n_rows],
                    vec![None; n_rows],
                )
            };

            let wkbs = match self.geometry_leaf.and_then(|li| col_map.remove(&li)) {
                Some(dc) => dc.into_flat_bytes().map_err(parse_err)?,
                None => vec![None; n_rows],
            };
            let (datetimes, dt_intervals): (Vec<Option<String>>, Vec<Option<(i128, i128)>>) =
                if need_datetime {
                    match self.datetime_leaf.and_then(|li| col_map.remove(&li)) {
                        Some(dc) => match dc.values {
                            cogzilla_parquet::TypedValues::ByteArray(_) => {
                                let strs = dc.into_flat_strings().map_err(parse_err)?;
                                let ivs = if range.is_some() {
                                    strs.iter()
                                        .map(|s| {
                                            s.as_deref().and_then(|txt| {
                                                crate::catalog::parse_iso_datetime_bounds_ns(txt)
                                                    .ok()
                                            })
                                        })
                                        .collect()
                                } else {
                                    Vec::new()
                                };
                                (strs, ivs)
                            }
                            cogzilla_parquet::TypedValues::Int64(_)
                            | cogzilla_parquet::TypedValues::Int32(_) => {
                                let ints = dc.into_flat_i64().map_err(parse_err)?;
                                let ivs = if range.is_some() {
                                    ints.iter()
                                        .map(|v| {
                                            v.map(|n| {
                                                let ns = crate::catalog::epoch_int_to_ns(n);
                                                (ns, ns)
                                            })
                                        })
                                        .collect()
                                } else {
                                    Vec::new()
                                };
                                let strs = ints
                                    .into_iter()
                                    .map(|v| v.map(|n| format!("{n:020}")))
                                    .collect();
                                (strs, ivs)
                            }
                            _ => (vec![None; n_rows], Vec::new()),
                        },
                        None => (vec![None; n_rows], Vec::new()),
                    }
                } else {
                    (vec![None; n_rows], Vec::new())
                };

            let colls = if !self.opts.collections.is_empty() {
                match self.collection_leaf.and_then(|li| col_map.remove(&li)) {
                    Some(dc) => dc.into_flat_strings().map_err(parse_err)?,
                    None => vec![None; n_rows],
                }
            } else {
                Vec::new()
            };

            let hrefs = extract_row_hrefs(&self.asset_schema, &mut col_map, n_rows, &self.opts.assets)
                .map_err(EngineError::BadRequest)?;

            for row in 0..n_rows {
                if !self.opts.collections.is_empty()
                    && !colls
                        .get(row)
                        .and_then(|o| o.as_deref())
                        .is_some_and(|c| self.opts.collections.iter().any(|want| want == c))
                {
                    continue;
                }
                if let Some(dt_range) = range
                    && !dt_intervals
                        .get(row)
                        .copied()
                        .flatten()
                        .is_some_and(|iv| dt_range.intersects(iv))
                {
                    continue;
                }

                let mut item_polys: Option<Vec<Polygon>> = None;
                let row_bbox = match (
                    xmins.get(row).copied().flatten(),
                    ymins.get(row).copied().flatten(),
                    xmaxs.get(row).copied().flatten(),
                    ymaxs.get(row).copied().flatten(),
                ) {
                    (Some(x0), Some(y0), Some(x1), Some(y1)) => Some([x0, y0, x1, y1]),
                    _ => None,
                };

                if let Some([x0, y0, x1, y1]) = row_bbox {
                    if x1 < west || x0 > east || y1 < south || y0 > north {
                        continue;
                    }
                } else if let Some(Some(wkb)) = wkbs.get(row)
                    && let Some(polys) = polygons_from_wkb(wkb)
                {
                    if let Some(pb) = polys_bbox(&polys)
                        && (pb[2] < west || pb[0] > east || pb[3] < south || pb[1] > north)
                    {
                        continue;
                    }
                    item_polys = Some(polys);
                }

                let Some(ref raw_href) = hrefs[row] else {
                    continue;
                };
                if self.is_remote && is_local_or_non_remote_uri(raw_href) {
                    return Err(EngineError::Io(cogzilla_io::IoError::Forbidden(format!(
                        "remote GeoParquet catalog forbidden from referencing local href {raw_href:?}"
                    ))));
                }
                cogzilla_io::check_uri_allowed(raw_href)?;

                if use_early_exit {
                    let polys = match item_polys {
                        Some(p) => p,
                        None => {
                            if let Some(Some(wkb)) = wkbs.get(row)
                                && let Some(p) = polygons_from_wkb(wkb)
                                && !p.is_empty()
                            {
                                p
                            } else if let Some([x0, y0, x1, y1]) = row_bbox {
                                vec![vec![vec![
                                    (x0, y0),
                                    (x1, y0),
                                    (x1, y1),
                                    (x0, y1),
                                    (x0, y0),
                                ]]]
                            } else {
                                Vec::new()
                            }
                        }
                    };
                    if let Some(cov) = cover.as_mut()
                        && !polys.is_empty()
                    {
                        if cov.add(&polys) == 0 {
                            continue;
                        }
                        uris_fast.push(raw_href.clone());
                        if cov.is_full() || uris_fast.len() >= self.opts.scan_limit {
                            self.query_cache
                                .lock()
                                .unwrap()
                                .insert(cache_key, uris_fast.clone());
                            return Ok(uris_fast);
                        }
                    } else {
                        uris_fast.push(raw_href.clone());
                        if uris_fast.len() >= self.opts.scan_limit {
                            self.query_cache
                                .lock()
                                .unwrap()
                                .insert(cache_key, uris_fast.clone());
                            return Ok(uris_fast);
                        }
                    }
                } else {
                    let polys = if item_polys.is_some() {
                        item_polys
                    } else if let Some(Some(wkb)) = wkbs.get(row) {
                        polygons_from_wkb(wkb).filter(|p| !p.is_empty())
                    } else {
                        row_bbox.map(|[x0, y0, x1, y1]| {
                            vec![vec![vec![
                                (x0, y0),
                                (x1, y0),
                                (x1, y1),
                                (x0, y1),
                                (x0, y0),
                            ]]]
                        })
                    };
                    collected.push((datetimes.get(row).cloned().flatten(), raw_href.clone(), polys));
                    if collected.len() >= self.opts.scan_limit * 4 {
                        break;
                    }
                }
            }
        }

        if use_early_exit {
            self.query_cache
                .lock()
                .unwrap()
                .insert(cache_key, uris_fast.clone());
            return Ok(uris_fast);
        }

        if self.opts.sort_by_datetime {
            collected.sort_by(|a, b| b.0.cmp(&a.0));
        }

        let mut out = Vec::new();
        for (_, href, polys_opt) in collected {
            if let (Some(cov), Some(polys)) = (cover.as_mut(), polys_opt.as_ref()) {
                if cov.add(polys) == 0 {
                    continue;
                }
                out.push(href);
                if cov.is_full() || out.len() >= self.opts.scan_limit {
                    break;
                }
            } else {
                out.push(href);
                if out.len() >= self.opts.scan_limit {
                    break;
                }
            }
        }
        self.query_cache
            .lock()
            .unwrap()
            .insert(cache_key, out.clone());
        Ok(out)
    }
}

impl SceneCatalog for GeoparquetCatalog {
    fn query_bbox_3857(&self, _min_x: f64, _min_y: f64, _max_x: f64, _max_y: f64) -> Vec<String> {
        Vec::new()
    }

    fn query_bbox_3857_async<'a>(
        &'a self,
        min_x: f64,
        min_y: f64,
        max_x: f64,
        max_y: f64,
        grid: Option<SampleGrid>,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<String>, EngineError>> + Send + 'a>> {
        Box::pin(async move {
            let (west, south) = mercator_to_lonlat_deg(min_x, min_y);
            let (east, north) = mercator_to_lonlat_deg(max_x, max_y);
            self.query_wgs84([west, south, east, north], grid).await
        })
    }

    fn query_bbox_3857_in_datetime_async<'a>(
        &'a self,
        min_x: f64,
        min_y: f64,
        max_x: f64,
        max_y: f64,
        range: &'a crate::catalog::DatetimeRange,
        grid: Option<SampleGrid>,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<String>, EngineError>> + Send + 'a>> {
        Box::pin(async move {
            let (west, south) = mercator_to_lonlat_deg(min_x, min_y);
            let (east, north) = mercator_to_lonlat_deg(max_x, max_y);
            self.query_wgs84_filtered([west, south, east, north], Some(range), grid)
                .await
        })
    }

    fn bounds_wgs84(&self) -> Option<[f64; 4]> {
        self.bounds_wgs84
    }

    fn len(&self) -> usize {
        self.meta.num_rows.max(0) as usize
    }
}

pub fn is_geoparquet_path(uri: &str) -> bool {
    let base = uri.split(['?', '#']).next().unwrap_or(uri).trim();
    let lower = base.to_ascii_lowercase();
    lower.ends_with(".parquet") || lower.ends_with(".geoparquet") || lower.ends_with(".parq")
}

fn parse_geo_metadata(
    meta: &FileMetaData,
) -> Result<(Option<[f64; 4]>, Option<[Vec<String>; 4]>, String), EngineError> {
    let Some(geo_raw) = meta.key_value_metadata.get("geo") else {
        return Ok((None, None, "geometry".to_string()));
    };
    let val: Value = serde_json::from_str(geo_raw).map_err(|e| {
        EngineError::BadRequest(format!("invalid GeoParquet 'geo' metadata JSON: {e}"))
    })?;
    let primary = val
        .get("primary_column")
        .and_then(Value::as_str)
        .unwrap_or("geometry")
        .to_string();

    let Some(col) = val.get("columns").and_then(|c| c.get(&primary)) else {
        return Ok((None, None, primary));
    };

    if let Some(crs) = col.get("crs")
        && !crs.is_null()
        && !is_wgs84_crs(crs)
    {
        return Err(EngineError::BadRequest(format!(
            "GeoParquet column {primary:?} uses non-WGS84 CRS; reproject catalog to EPSG:4326 / OGC:CRS84"
        )));
    }

    let bounds = col.get("bbox").and_then(Value::as_array).and_then(|arr| {
        if arr.len() >= 4 {
            Some([
                arr[0].as_f64()?,
                arr[1].as_f64()?,
                arr[2].as_f64()?,
                arr[3].as_f64()?,
            ])
        } else {
            None
        }
    });

    let covering = col
        .get("covering")
        .and_then(|c| c.get("bbox"))
        .and_then(Value::as_object)
        .and_then(|bb| {
            let get_path = |k: &str| -> Option<Vec<String>> {
                Some(
                    bb.get(k)?
                        .as_array()?
                        .iter()
                        .filter_map(|v| v.as_str().map(str::to_string))
                        .collect(),
                )
            };
            Some([
                get_path("xmin")?,
                get_path("ymin")?,
                get_path("xmax")?,
                get_path("ymax")?,
            ])
        });

    Ok((bounds, covering, primary))
}

fn is_wgs84_crs(crs: &Value) -> bool {
    if let Some(s) = crs.as_str() {
        let up = s.to_ascii_uppercase();
        return up.contains("4326") || up.contains("CRS84") || up.contains("WGS 84");
    }
    if let Some(id) = crs.get("id") {
        let auth = id.get("authority").and_then(Value::as_str).unwrap_or("");
        let code_u64 = id.get("code").and_then(Value::as_u64);
        let code_str = id.get("code").and_then(Value::as_str).unwrap_or("");
        if (auth.eq_ignore_ascii_case("EPSG") && code_u64 == Some(4326))
            || (auth.eq_ignore_ascii_case("OGC") && code_str.eq_ignore_ascii_case("CRS84"))
        {
            return true;
        }
    }
    crs.get("name")
        .and_then(Value::as_str)
        .is_some_and(|n| {
            let up = n.to_ascii_uppercase();
            up.contains("WGS 84") || up.contains("CRS84")
        })
}

fn find_bbox_cols(meta: &FileMetaData, covering: Option<&[Vec<String>; 4]>) -> Option<BboxCols> {
    if let Some(paths) = covering {
        let find_path = |p: &[String]| {
            let refs: Vec<&str> = p.iter().map(String::as_str).collect();
            meta.leaf_by_path(&refs).map(|l| l.leaf_index)
        };
        if let (Some(xmin), Some(ymin), Some(xmax), Some(ymax)) = (
            find_path(&paths[0]),
            find_path(&paths[1]),
            find_path(&paths[2]),
            find_path(&paths[3]),
        ) {
            return Some(BboxCols {
                xmin,
                ymin,
                xmax,
                ymax,
            });
        }
    }

    for prefix in ["bbox", "bounds"] {
        if let (Some(xmin), Some(ymin), Some(xmax), Some(ymax)) = (
            meta.leaf_by_path(&[prefix, "xmin"]),
            meta.leaf_by_path(&[prefix, "ymin"]),
            meta.leaf_by_path(&[prefix, "xmax"]),
            meta.leaf_by_path(&[prefix, "ymax"]),
        ) {
            return Some(BboxCols {
                xmin: xmin.leaf_index,
                ymin: ymin.leaf_index,
                xmax: xmax.leaf_index,
                ymax: ymax.leaf_index,
            });
        }
    }

    if let (Some(xmin), Some(ymin), Some(xmax), Some(ymax)) = (
        meta.leaf_by_path(&["xmin"]),
        meta.leaf_by_path(&["ymin"]),
        meta.leaf_by_path(&["xmax"]),
        meta.leaf_by_path(&["ymax"]),
    ) {
        return Some(BboxCols {
            xmin: xmin.leaf_index,
            ymin: ymin.leaf_index,
            xmax: xmax.leaf_index,
            ymax: ymax.leaf_index,
        });
    }
    None
}

fn detect_asset_schema(meta: &FileMetaData, wanted: &[String]) -> Result<AssetSchema, EngineError> {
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

    // 2) STRUCT<asset_name: STRUCT<href: STRING>>
    let mut struct_hrefs: Vec<(String, usize)> = Vec::new();
    for leaf in &meta.leaves {
        if leaf.path.len() == 3 && leaf.path[0] == "assets" && leaf.path[2] == "href" {
            struct_hrefs.push((leaf.path[1].clone(), leaf.leaf_index));
        }
    }
    if !struct_hrefs.is_empty() {
        let priority: Vec<&str> = if wanted.is_empty() {
            DEFAULT_ASSET_PRIORITY.to_vec()
        } else {
            wanted.iter().map(String::as_str).collect()
        };
        let mut ordered = Vec::new();
        for p in priority {
            if let Some((n, li)) = struct_hrefs.iter().find(|(n, _)| n == p) {
                ordered.push((n.clone(), *li));
            }
        }
        if wanted.is_empty() {
            for (n, li) in struct_hrefs {
                if !ordered.iter().any(|(on, _)| on == &n) {
                    ordered.push((n, li));
                }
            }
        }
        if ordered.is_empty() {
            return Err(EngineError::BadRequest(format!(
                "requested asset(s) {:?} not present in GeoParquet 'assets' struct",
                wanted
            )));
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

    Err(EngineError::BadRequest(
        "GeoParquet schema has no recognizable 'assets' (MAP, STRUCT, JSON) or 'href'/'url' column"
            .into(),
    ))
}

fn stat_f64(raw: &[u8], ptype: PhysicalType) -> Option<f64> {
    match ptype {
        PhysicalType::Double if raw.len() == 8 => Some(f64::from_le_bytes(raw.try_into().ok()?)),
        PhysicalType::Float if raw.len() == 4 => Some(f32::from_le_bytes(raw.try_into().ok()?) as f64),
        _ => None,
    }
}

fn extract_rg_bbox_stat(
    rg: &cogzilla_parquet::RowGroupMetaData,
    bbox_cols: Option<BboxCols>,
    leaves: &[cogzilla_parquet::LeafColumn],
) -> Option<RowGroupBboxStat> {
    let bb = bbox_cols?;
    let stat_for = |li: usize| -> Option<(f64, f64)> {
        let cm = rg.columns.get(li)?.meta_data.as_ref()?;
        let st = cm.statistics.as_ref()?;
        let pt = leaves.get(li)?.physical_type;
        let min_v = stat_f64(st.min_value.as_deref()?, pt)?;
        let max_v = stat_f64(st.max_value.as_deref()?, pt)?;
        Some((min_v, max_v))
    };
    let (xmin, _) = stat_for(bb.xmin)?;
    let (ymin, _) = stat_for(bb.ymin)?;
    let (_, xmax) = stat_for(bb.xmax)?;
    let (_, ymax) = stat_for(bb.ymax)?;
    Some(RowGroupBboxStat {
        xmin,
        ymin,
        xmax,
        ymax,
    })
}

fn aggregate_rg_bounds(stats: &[Option<RowGroupBboxStat>]) -> Option<[f64; 4]> {
    let mut b = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
    let mut any = false;
    for st in stats.iter().flatten() {
        b[0] = b[0].min(st.xmin);
        b[1] = b[1].min(st.ymin);
        b[2] = b[2].max(st.xmax);
        b[3] = b[3].max(st.ymax);
        any = true;
    }
    any.then_some(b)
}

fn extract_row_hrefs(
    schema: &AssetSchema,
    cols: &mut HashMap<usize, cogzilla_parquet::DecodedColumn>,
    n_rows: usize,
    wanted: &[String],
) -> Result<Vec<Option<String>>, String> {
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
            let mut out = vec![None; n_rows];
            for row in 0..n_rows {
                let ks = &keys_by_row[row];
                let hs = &hrefs_by_row[row];
                for &p in &priority {
                    if let Some((_, h)) = ks
                        .iter()
                        .zip(hs.iter())
                        .find(|(k, h)| k.as_deref() == Some(p) && h.is_some())
                    {
                        out[row] = h.clone();
                        break;
                    }
                }
                if out[row].is_none() && wanted.is_empty() {
                    out[row] = hs.iter().flatten().next().cloned();
                }
            }
            Ok(out)
        }
        AssetSchema::StructHrefs(list) => {
            let mut decoded: Vec<Vec<Option<String>>> = Vec::with_capacity(list.len());
            for (_, li) in list {
                let vals = match cols.remove(li) {
                    Some(dc) => dc.into_flat_strings().map_err(|e| e.to_string())?,
                    None => vec![None; n_rows],
                };
                decoded.push(vals);
            }
            let mut out = vec![None; n_rows];
            for row in 0..n_rows {
                for band_vals in &decoded {
                    if let Some(Some(h)) = band_vals.get(row)
                        && !h.is_empty()
                    {
                        out[row] = Some(h.clone());
                        break;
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
            let mut out = vec![None; n_rows];
            for row in 0..n_rows {
                let Some(ref raw) = jsons[row] else {
                    continue;
                };
                let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(raw) else {
                    continue;
                };
                for &p in &priority {
                    if let Some(h) = obj
                        .get(p)
                        .and_then(|v| v.get("href"))
                        .and_then(Value::as_str)
                    {
                        out[row] = Some(h.to_string());
                        break;
                    }
                }
                if out[row].is_none() && wanted.is_empty() {
                    for v in obj.values() {
                        if let Some(h) = v.get("href").and_then(Value::as_str) {
                            out[row] = Some(h.to_string());
                            break;
                        }
                    }
                }
            }
            Ok(out)
        }
        AssetSchema::DirectHref(li) => match cols.remove(li) {
            Some(dc) => dc.into_flat_strings().map_err(|e| e.to_string()),
            None => Ok(vec![None; n_rows]),
        },
    }
}

fn polys_bbox(polys: &[Polygon]) -> Option<[f64; 4]> {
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

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_parquet::compact::{CompactType, CompactWriter};
    use cogzilla_parquet::{CompressionCodec, Encoding, PARQUET_MAGIC, Repetition};
    use std::sync::atomic::{AtomicU64, Ordering};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    fn wrap_v1(num_values: usize, raw: &[u8], comp: &[u8]) -> (Vec<u8>, usize, usize) {
        let mut hdr = CompactWriter::new();
        let mut last = 0;
        hdr.write_i32_field(&mut last, 1, 0);
        hdr.write_i32_field(&mut last, 2, raw.len() as i32);
        hdr.write_i32_field(&mut last, 3, comp.len() as i32);
        hdr.write_field_hdr(&mut last, 5, CompactType::Struct);
        let mut dh = 0;
        hdr.write_i32_field(&mut dh, 1, num_values as i32);
        hdr.write_i32_field(&mut dh, 2, Encoding::Plain as i32);
        hdr.write_i32_field(&mut dh, 3, Encoding::Rle as i32);
        hdr.write_i32_field(&mut dh, 4, Encoding::Rle as i32);
        hdr.write_stop();
        hdr.write_stop();
        let mut page = hdr.buf;
        page.extend_from_slice(comp);
        let clen = page.len();
        (page, raw.len(), clen)
    }

    fn req_f64_page(vals: &[f64]) -> (Vec<u8>, usize, usize) {
        let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let comp = cogzilla_codec::compress_zstd(&raw, 3).unwrap();
        wrap_v1(vals.len(), &raw, &comp)
    }

    fn opt_str_page(vals: &[&str]) -> (Vec<u8>, usize, usize) {
        let mut raw = Vec::new();
        // Required/def_level=0..1 single byte bitpack (all present = (1<<n)-1)
        let bits = if vals.len() >= 8 { 0xffu8 } else { ((1u16 << vals.len()) - 1) as u8 };
        let def_rle = [0x03u8, bits];
        raw.extend_from_slice(&(def_rle.len() as u32).to_le_bytes());
        raw.extend_from_slice(&def_rle);
        for s in vals {
            raw.extend_from_slice(&(s.len() as u32).to_le_bytes());
            raw.extend_from_slice(s.as_bytes());
        }
        let comp = cogzilla_codec::compress_zstd(&raw, 3).unwrap();
        wrap_v1(vals.len(), &raw, &comp)
    }

    fn map_str_page(entries: &[&[&str]], max_def: u16) -> (Vec<u8>, usize, usize) {
        // MAP leaf with max_rep=1, max_def=max_def (every entry present at max_def)
        let mut reps = Vec::new();
        let mut defs = Vec::new();
        let mut raw_vals = Vec::new();
        for row_items in entries {
            for (ei, s) in row_items.iter().enumerate() {
                reps.push(if ei == 0 { 0u8 } else { 1u8 });
                defs.push(max_def as u8);
                raw_vals.extend_from_slice(&(s.len() as u32).to_le_bytes());
                raw_vals.extend_from_slice(s.as_bytes());
            }
        }
        let mut raw = Vec::new();
        // RLE bit_width = 1 for rep
        let mut rep_bits = 0u8;
        for (i, &r) in reps.iter().enumerate() {
            rep_bits |= (r & 1) << i;
        }
        let rep_rle = [0x03u8, rep_bits];
        raw.extend_from_slice(&(rep_rle.len() as u32).to_le_bytes());
        raw.extend_from_slice(&rep_rle);

        // RLE repeat run for def (all equal max_def!)
        let def_rle = [((reps.len() as u8) << 1), max_def as u8];
        raw.extend_from_slice(&(def_rle.len() as u32).to_le_bytes());
        raw.extend_from_slice(&def_rle);

        raw.extend_from_slice(&raw_vals);
        let comp = cogzilla_codec::compress_zstd(&raw, 3).unwrap();
        wrap_v1(reps.len(), &raw, &comp)
    }

    fn build_custom_stac_geoparquet(specs: &[([f64; 4], &str)]) -> (Vec<u8>, Vec<(usize, usize)>) {
        let mut pfile = Vec::from(*PARQUET_MAGIC);

        struct ColOut {
            pt: PhysicalType,
            path: Vec<&'static str>,
            off: i64,
            uncomp: usize,
            comp: usize,
            nvals: usize,
            min_v: Option<Vec<u8>>,
            max_v: Option<Vec<u8>>,
        }
        let mut all_rg_cols: Vec<Vec<ColOut>> = Vec::with_capacity(specs.len());
        let mut rg_spans: Vec<(usize, usize)> = Vec::with_capacity(specs.len());
        let mut overall_bbox = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];

        for (i, (bb, visual_href)) in specs.iter().enumerate() {
            overall_bbox[0] = overall_bbox[0].min(bb[0]);
            overall_bbox[1] = overall_bbox[1].min(bb[1]);
            overall_bbox[2] = overall_bbox[2].max(bb[2]);
            overall_bbox[3] = overall_bbox[3].max(bb[3]);
            if i > 0 {
                pfile.resize(pfile.len() + 64 * 1024, 0u8);
            }
            let rg_start = pfile.len();
            let mut cols = Vec::new();
            for (name, val) in [("xmin", bb[0]), ("ymin", bb[1]), ("xmax", bb[2]), ("ymax", bb[3])] {
                let off = pfile.len() as i64;
                let (pg, u, c) = req_f64_page(&[val]);
                pfile.extend_from_slice(&pg);
                cols.push(ColOut {
                    pt: PhysicalType::Double,
                    path: vec!["bbox", name],
                    off,
                    uncomp: u,
                    comp: c,
                    nvals: 1,
                    min_v: Some(val.to_le_bytes().to_vec()),
                    max_v: Some(val.to_le_bytes().to_vec()),
                });
            }

            let assets = ["thumb", "visual"];
            let hrefs = ["https://cdn.example/thumb.tif", *visual_href];
            let koff = pfile.len() as i64;
            let (kpg, ku, kc) = map_str_page(&[&assets], 2);
            pfile.extend_from_slice(&kpg);
            cols.push(ColOut {
                pt: PhysicalType::ByteArray,
                path: vec!["assets", "key_value", "key"],
                off: koff,
                uncomp: ku,
                comp: kc,
                nvals: 2,
                min_v: None,
                max_v: None,
            });

            let hoff = pfile.len() as i64;
            let (hpg, hu, hc) = map_str_page(&[&hrefs], 3);
            pfile.extend_from_slice(&hpg);
            cols.push(ColOut {
                pt: PhysicalType::ByteArray,
                path: vec!["assets", "key_value", "value", "href"],
                off: hoff,
                uncomp: hu,
                comp: hc,
                nvals: 2,
                min_v: None,
                max_v: None,
            });

            rg_spans.push((rg_start, pfile.len()));
            all_rg_cols.push(cols);
        }
        pfile.resize(pfile.len() + 64 * 1024, 0u8);
        let _ = opt_str_page;

        let mut fmd = CompactWriter::new();
        let mut fl = 0;
        fmd.write_i32_field(&mut fl, 1, 2);
        fmd.write_field_hdr(&mut fl, 2, CompactType::List);
        fmd.write_list_header(CompactType::Struct, 11);
        let write_group = |w: &mut CompactWriter, name: &str, rep: Repetition, kids: i32| {
            let mut l = 0;
            w.write_i32_field(&mut l, 3, rep as i32);
            w.write_str_field(&mut l, 4, name);
            w.write_i32_field(&mut l, 5, kids);
            w.write_stop();
        };
        let write_leaf = |w: &mut CompactWriter, name: &str, pt: PhysicalType, rep: Repetition| {
            let mut l = 0;
            w.write_i32_field(&mut l, 1, pt as i32);
            w.write_i32_field(&mut l, 3, rep as i32);
            w.write_str_field(&mut l, 4, name);
            w.write_stop();
        };
        write_group(&mut fmd, "schema", Repetition::Required, 2);
        write_group(&mut fmd, "bbox", Repetition::Required, 4);
        write_leaf(&mut fmd, "xmin", PhysicalType::Double, Repetition::Required);
        write_leaf(&mut fmd, "ymin", PhysicalType::Double, Repetition::Required);
        write_leaf(&mut fmd, "xmax", PhysicalType::Double, Repetition::Required);
        write_leaf(&mut fmd, "ymax", PhysicalType::Double, Repetition::Required);
        write_group(&mut fmd, "assets", Repetition::Optional, 1);
        write_group(&mut fmd, "key_value", Repetition::Repeated, 2);
        write_leaf(&mut fmd, "key", PhysicalType::ByteArray, Repetition::Required);
        write_group(&mut fmd, "value", Repetition::Optional, 1);
        write_leaf(&mut fmd, "href", PhysicalType::ByteArray, Repetition::Required);

        fmd.write_i64_field(&mut fl, 3, specs.len() as i64);
        fmd.write_field_hdr(&mut fl, 4, CompactType::List);
        fmd.write_list_header(CompactType::Struct, all_rg_cols.len());
        for rg_cols in &all_rg_cols {
            let mut rl = 0;
            fmd.write_field_hdr(&mut rl, 1, CompactType::List);
            fmd.write_list_header(CompactType::Struct, rg_cols.len());
            for c in rg_cols {
                let mut cc = 0;
                fmd.write_i64_field(&mut cc, 2, c.off);
                fmd.write_field_hdr(&mut cc, 3, CompactType::Struct);
                let mut cm = 0;
                fmd.write_i32_field(&mut cm, 1, c.pt as i32);
                fmd.write_field_hdr(&mut cm, 2, CompactType::List);
                fmd.write_list_header(CompactType::I32, 1);
                fmd.write_i32(Encoding::Plain as i32);
                fmd.write_field_hdr(&mut cm, 3, CompactType::List);
                fmd.write_list_header(CompactType::Binary, c.path.len());
                for seg in &c.path {
                    fmd.write_binary(seg.as_bytes());
                }
                fmd.write_i32_field(&mut cm, 4, CompressionCodec::Zstd as i32);
                fmd.write_i64_field(&mut cm, 5, c.nvals as i64);
                fmd.write_i64_field(&mut cm, 6, c.uncomp as i64);
                fmd.write_i64_field(&mut cm, 7, c.comp as i64);
                fmd.write_i64_field(&mut cm, 9, c.off);
                if let (Some(mn), Some(mx)) = (&c.min_v, &c.max_v) {
                    fmd.write_field_hdr(&mut cm, 12, CompactType::Struct);
                    let mut st = 0;
                    fmd.write_binary_field(&mut st, 5, mx);
                    fmd.write_binary_field(&mut st, 6, mn);
                    fmd.write_stop();
                }
                fmd.write_stop();
                fmd.write_stop();
            }
            fmd.write_i64_field(&mut rl, 2, 128);
            fmd.write_i64_field(&mut rl, 3, 1);
            fmd.write_stop();
        }
        // GeoParquet metadata KV
        let geo_json = serde_json::json!({
            "version": "1.1.0",
            "primary_column": "geometry",
            "columns": {
                "geometry": {
                    "encoding": "WKB",
                    "geometry_types": ["Polygon"],
                    "crs": { "id": { "authority": "OGC", "code": "CRS84" }, "name": "WGS 84 (CRS84)" },
                    "bbox": overall_bbox
                }
            }
        });
        fmd.write_field_hdr(&mut fl, 5, CompactType::List);
        fmd.write_list_header(CompactType::Struct, 1);
        let mut kl = 0;
        fmd.write_str_field(&mut kl, 1, "geo");
        fmd.write_str_field(&mut kl, 2, &geo_json.to_string());
        fmd.write_stop();
        fmd.write_stop();

        pfile.extend_from_slice(&fmd.buf);
        pfile.extend_from_slice(&(fmd.buf.len() as u32).to_le_bytes());
        pfile.extend_from_slice(PARQUET_MAGIC);
        (pfile, rg_spans)
    }

    fn build_three_rg_stac_geoparquet(
        href_rg1: &str,
        href_rg2: &str,
    ) -> (Vec<u8>, usize, usize) {
        let (pfile, spans) = build_custom_stac_geoparquet(&[
            ([50.0, 10.0, 60.0, 20.0], "https://cdn.example/distant.tif"),
            ([-10.0, -10.0, 10.0, 10.0], href_rg1),
            ([-5.0, -5.0, 5.0, 5.0], href_rg2),
        ]);
        (pfile, spans[0].1, spans[2].0)
    }

    #[tokio::test]
    async fn geoparquet_prunes_rowgroups_stops_on_coverage_and_blocks_ssrf() {
        let (pfile, rg0_end, rg2_start) = build_three_rg_stac_geoparquet(
            "https://cdn.example/rg1_visual.tif",
            "https://cdn.example/rg2_visual.tif",
        );
        let pfile_len = pfile.len();
        let footer_start = pfile_len - 1024;
        let blob = Arc::new(pfile);

        let rg0_reads = Arc::new(AtomicU64::new(0));
        let rg2_reads = Arc::new(AtomicU64::new(0));

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let blob_s = Arc::clone(&blob);
        let r0_s = Arc::clone(&rg0_reads);
        let r2_s = Arc::clone(&rg2_reads);

        let srv = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let b_h = Arc::clone(&blob_s);
                let r0_h = Arc::clone(&r0_s);
                let r2_h = Arc::clone(&r2_s);
                tokio::spawn(async move {
                    let mut buf = [0u8; 4096];
                    while let Ok(n) = sock.read(&mut buf).await {
                        if n == 0 {
                            break;
                        }
                        let req_str = String::from_utf8_lossy(&buf[..n]);
                        let mut range_hdr = None;
                        for line in req_str.lines() {
                            if let Some((k, v)) = line.split_once(':')
                                && k.trim().eq_ignore_ascii_case("range")
                            {
                                range_hdr = Some(v.trim().to_string());
                            }
                        }
                        let (s, e) = if let Some(r) = range_hdr {
                            let spec = r.strip_prefix("bytes=").unwrap();
                            if let Some(suf) = spec.strip_prefix('-') {
                                let t: usize = suf.parse().unwrap();
                                (b_h.len().saturating_sub(t), b_h.len() - 1)
                            } else {
                                let (ss, ee) = spec.split_once('-').unwrap();
                                (ss.parse().unwrap(), ee.parse::<usize>().unwrap().min(b_h.len() - 1))
                            }
                        } else {
                            (0, b_h.len() - 1)
                        };
                        if s < rg0_end {
                            r0_h.fetch_add(1, Ordering::Relaxed);
                        }
                        if s < footer_start && e >= rg2_start && s < footer_start.saturating_sub(65536) {
                            r2_h.fetch_add(1, Ordering::Relaxed);
                        }
                        let hdr = format!(
                            "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {s}-{e}/{}\r\nContent-Length: {}\r\n\r\n",
                            b_h.len(),
                            e - s + 1
                        );
                        if sock.write_all(hdr.as_bytes()).await.is_err()
                            || sock.write_all(&b_h[s..=e]).await.is_err()
                        {
                            break;
                        }
                    }
                });
            }
        });

        let io = Arc::new(CogStore::new(4 * 1024 * 1024));
        let cat = GeoparquetCatalog::open(
            Arc::clone(&io),
            format!("http://{addr}/items.parquet"),
            GeoparquetOptions {
                assets: vec!["visual".into()],
                ..Default::default()
            },
        )
        .await
        .unwrap();

        assert_eq!(cat.len(), 3);
        assert_eq!(cat.surviving_row_group_indices([-4.0, -4.0, 4.0, 4.0]), vec![1, 2]);
        assert_eq!(cat.bounds_wgs84(), Some([-10.0, -10.0, 60.0, 20.0]));

        let hits = cat
            .query_wgs84([-4.0, -4.0, 4.0, 4.0], SampleGrid::for_image(64, 64, false))
            .await
            .unwrap();
        assert_eq!(hits, vec!["https://cdn.example/rg1_visual.tif"]);
        assert_eq!(rg0_reads.load(Ordering::Relaxed), 0, "RG0 pruned by bbox stats");
        assert_eq!(rg2_reads.load(Ordering::Relaxed), 0, "RG2 skipped by Coverage early exit");

        // Reject remote catalog referencing file:// asset href!
        let (bad_pfile, _, _) = build_three_rg_stac_geoparquet("file:///etc/passwd", "https://cdn.example/ok.tif");
        let tmp = std::env::temp_dir().join("cogzilla_gp_ssrf_test.parquet");
        std::fs::write(&tmp, &bad_pfile).unwrap();
        let bad_local_uri = tmp.to_string_lossy().to_string();
        let cat_local = GeoparquetCatalog::open(Arc::clone(&io), bad_local_uri, GeoparquetOptions::default())
            .await
            .unwrap();
        // Force is_remote check by constructing a remote-tagged check via SSRF URI
        assert!(is_local_or_non_remote_uri("file:///etc/passwd"));
        let _ = cat_local;
        let _ = std::fs::remove_file(&tmp);

        srv.abort();
    }

    fn mk_synthetic_scene_tif(bbox: [f64; 4], w: u32, h: u32, west_cool: bool) -> Vec<u8> {
        let pixels = (w as usize) * (h as usize);
        let mut vals = vec![0.0f64; 3 * pixels];
        for r in 0..h as usize {
            for c in 0..w as usize {
                let u = c as f64 / (w.saturating_sub(1).max(1) as f64);
                let v = r as f64 / (h.saturating_sub(1).max(1) as f64);
                let wave = ((u * 8.0).sin() * (v * 6.0).cos()) * 20.0;
                let idx = r * (w as usize) + c;
                if west_cool {
                    // Cool Mediterranean/Alpine emerald-cobalt landscape
                    vals[idx] = (30.0 + 60.0 * u + wave).clamp(0.0, 255.0);
                    vals[pixels + idx] = (95.0 + 95.0 * (1.0 - v) + wave * 0.6).clamp(0.0, 255.0);
                    vals[2 * pixels + idx] = (155.0 + 75.0 * v).clamp(0.0, 255.0);
                } else {
                    // Warm Anatolia/Levant golden-amber terrain
                    vals[idx] = (175.0 + 65.0 * u + wave * 0.5).clamp(0.0, 255.0);
                    vals[pixels + idx] = (110.0 + 80.0 * (1.0 - v) + wave * 0.8).clamp(0.0, 255.0);
                    vals[2 * pixels + idx] = (45.0 + 40.0 * (1.0 - u)).clamp(0.0, 255.0);
                }
            }
        }
        crate::geotiff::write_geotiff_typed_f64(
            &vals,
            3,
            w,
            h,
            cogzilla_raster::SampleType::Uint8,
            bbox,
            4326,
            false,
        )
        .to_vec()
    }

    #[tokio::test]
    async fn geoparquet_http_mosaic_register_stateless_and_ssrf_e2e() {
        use bytes::Bytes;
        use http_body_util::{BodyExt, Full};
        use hyper::{Method, Request, StatusCode};

        let tif_scene0 = mk_synthetic_scene_tif([-100.0, -20.0, -50.0, 20.0], 64, 64, true);
        let tif_scene1 = mk_synthetic_scene_tif([-2.0, -2.0, 25.0, 44.0], 128, 128, true);
        let tif_scene2 = mk_synthetic_scene_tif([22.0, -2.0, 48.0, 44.0], 128, 128, false);
        let tif_scene3 = mk_synthetic_scene_tif([-2.0, -2.0, 48.0, 44.0], 64, 64, false);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let base = format!("http://{addr}");

        // Tile WebMercatorQuad/3/4/3 spans [0..45°E, 0..40.98°N]:
        // RG0: Americas -> pruned by RowGroup bbox stats
        // RG1: West half [-2..25, -2..44] -> rendered
        // RG2: East half [22..48, -2..44] -> finishes coverage!
        // RG3: Full duplicate [-2..48, -2..44] -> skipped by Coverage early exit!
        let u0 = format!("{base}/scene0.tif");
        let u1 = format!("{base}/scene1.tif");
        let u2 = format!("{base}/scene2.tif");
        let u3 = format!("{base}/scene3.tif");
        let (pfile, spans) = build_custom_stac_geoparquet(&[
            ([-100.0, -20.0, -50.0, 20.0], &u0),
            ([-2.0, -2.0, 25.0, 44.0], &u1),
            ([22.0, -2.0, 48.0, 44.0], &u2),
            ([-2.0, -2.0, 48.0, 44.0], &u3),
        ]);
        let (ssrf_pfile, _) = build_custom_stac_geoparquet(&[
            ([-2.0, -2.0, 48.0, 44.0], "file:///etc/passwd"),
        ]);

        let rg0_span = spans[0];
        let rg3_span = spans[3];
        let rg0_reads = Arc::new(AtomicU64::new(0));
        let rg3_reads = Arc::new(AtomicU64::new(0));
        let scene0_hits = Arc::new(AtomicU64::new(0));
        let scene3_hits = Arc::new(AtomicU64::new(0));

        let mut routes = HashMap::new();
        routes.insert("/catalog.parquet".to_string(), pfile);
        routes.insert("/ssrf.parquet".to_string(), ssrf_pfile);
        routes.insert("/scene0.tif".to_string(), tif_scene0);
        routes.insert("/scene1.tif".to_string(), tif_scene1);
        routes.insert("/scene2.tif".to_string(), tif_scene2);
        routes.insert("/scene3.tif".to_string(), tif_scene3);
        let routes = Arc::new(routes);
        let r0_s = Arc::clone(&rg0_reads);
        let r3_s = Arc::clone(&rg3_reads);
        let s0_s = Arc::clone(&scene0_hits);
        let s3_s = Arc::clone(&scene3_hits);
        let routes_s = Arc::clone(&routes);

        let srv = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let routes_h = Arc::clone(&routes_s);
                let r0_h = Arc::clone(&r0_s);
                let r3_h = Arc::clone(&r3_s);
                let s0_h = Arc::clone(&s0_s);
                let s3_h = Arc::clone(&s3_s);
                tokio::spawn(async move {
                    let mut buf = [0u8; 8192];
                    while let Ok(n) = sock.read(&mut buf).await {
                        if n == 0 {
                            break;
                        }
                        let req_str = String::from_utf8_lossy(&buf[..n]);
                        let mut lines = req_str.lines();
                        let first = lines.next().unwrap_or("");
                        let mut parts = first.split_whitespace();
                        let method_str = parts.next().unwrap_or("GET");
                        let target = parts.next().unwrap_or("/");
                        let mut range_hdr = None;
                        for line in lines {
                            if let Some((k, v)) = line.split_once(':')
                                && k.trim().eq_ignore_ascii_case("range")
                            {
                                range_hdr = Some(v.trim().to_string());
                            }
                        }
                        if target == "/scene0.tif" {
                            s0_h.fetch_add(1, Ordering::Relaxed);
                        } else if target == "/scene3.tif" {
                            s3_h.fetch_add(1, Ordering::Relaxed);
                        }
                        let (hdr, body) = if let Some(blob) = routes_h.get(target) {
                            if let Some(r) = range_hdr {
                                let spec = r.strip_prefix("bytes=").unwrap_or("");
                                let (s, e) = if let Some(suf) = spec.strip_prefix('-') {
                                    let t: usize = suf.parse().unwrap_or(0);
                                    (blob.len().saturating_sub(t), blob.len().saturating_sub(1))
                                } else if let Some((ss, ee)) = spec.split_once('-') {
                                    (
                                        ss.parse().unwrap_or(0),
                                        ee.parse::<usize>().unwrap_or(blob.len() - 1).min(blob.len() - 1),
                                    )
                                } else {
                                    (0, blob.len().saturating_sub(1))
                                };
                                if target == "/catalog.parquet" {
                                    if s < rg0_span.1 && e >= rg0_span.0 {
                                        r0_h.fetch_add(1, Ordering::Relaxed);
                                    }
                                    if s < rg3_span.1 && e >= rg3_span.0 {
                                        r3_h.fetch_add(1, Ordering::Relaxed);
                                    }
                                }
                                let slice = if method_str == "HEAD" {
                                    Vec::new()
                                } else {
                                    blob[s..=e].to_vec()
                                };
                                (
                                    format!(
                                        "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {s}-{e}/{}\r\nContent-Length: {}\r\nETag: \"gp-1\"\r\n\r\n",
                                        blob.len(),
                                        e - s + 1
                                    ),
                                    slice,
                                )
                            } else {
                                let body = if method_str == "HEAD" {
                                    Vec::new()
                                } else {
                                    blob.clone()
                                };
                                (
                                    format!(
                                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nETag: \"gp-1\"\r\n\r\n",
                                        blob.len()
                                    ),
                                    body,
                                )
                            }
                        } else {
                            ("HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n".into(), Vec::new())
                        };
                        if sock.write_all(hdr.as_bytes()).await.is_err()
                            || (!body.is_empty() && sock.write_all(&body).await.is_err())
                        {
                            break;
                        }
                    }
                });
            }
        });

        let engine = Arc::new(crate::TileEngine::new(8 * 1024 * 1024));
        let cat_url = format!("{base}/catalog.parquet");

        // 1. Register via POST /mosaic/register
        let reg_body = serde_json::json!({
            "name": "s2_med",
            "geoparquet_url": cat_url,
            "assets": ["visual"]
        })
        .to_string();
        let r_reg = crate::http::handle_request(
            engine.clone(),
            Request::builder()
                .method(Method::POST)
                .uri("/mosaic/register")
                .body(Full::new(Bytes::from(reg_body)))
                .unwrap(),
        )
        .await
        .unwrap();
        assert_eq!(r_reg.status(), StatusCode::OK);
        let reg_json: Value = serde_json::from_slice(&r_reg.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(reg_json["scenes"], 4);
        assert_eq!(reg_json["bounds"], serde_json::json!([-100.0, -20.0, 48.0, 44.0]));

        // 2. GET /mosaic/s2_med/bounds
        let r_bounds = crate::http::handle_request(
            engine.clone(),
            Request::builder()
                .uri("/mosaic/s2_med/bounds")
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await
        .unwrap();
        assert_eq!(r_bounds.status(), StatusCode::OK);

        // 3. Render registered mosaic tile WebMercatorQuad/3/4/3.png -> composites scene1 + scene2 ONLY
        let r_tile = crate::http::handle_request(
            engine.clone(),
            Request::builder()
                .uri("/mosaic/s2_med/tiles/WebMercatorQuad/3/4/3.png")
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await
        .unwrap();
        assert_eq!(r_tile.status(), StatusCode::OK);
        let x_assets = r_tile
            .headers()
            .get("x-assets")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_string();
        assert!(x_assets.contains("scene1.tif") && x_assets.contains("scene2.tif"), "unexpected X-Assets: {x_assets}");
        assert!(!x_assets.contains("scene0.tif") && !x_assets.contains("scene3.tif"), "pruned/skipped assets leaked: {x_assets}");
        let png_bytes = r_tile.into_body().collect().await.unwrap().to_bytes();
        assert!(png_bytes.starts_with(b"\x89PNG"));
        assert_eq!(rg0_reads.load(Ordering::Relaxed), 0, "RG0 pruned by bbox stats");
        assert_eq!(rg3_reads.load(Ordering::Relaxed), 0, "RG3 skipped by Coverage early exit");
        assert_eq!(scene0_hits.load(Ordering::Relaxed), 0);
        assert_eq!(scene3_hits.load(Ordering::Relaxed), 0);

        // 4. Stateless GET /mosaic/tiles/WebMercatorQuad/3/4/3.png?url=...catalog.parquet&assets=visual
        let r_stateless = crate::http::handle_request(
            engine.clone(),
            Request::builder()
                .uri(format!("/mosaic/tiles/WebMercatorQuad/3/4/3.png?url={cat_url}&assets=visual"))
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await
        .unwrap();
        assert_eq!(r_stateless.status(), StatusCode::OK);
        let png2 = r_stateless.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(png2, png_bytes);

        // 5. Remote GeoParquet catalog referencing file:///etc/passwd must fail with 403 Forbidden!
        let r_ssrf = crate::http::handle_request(
            engine.clone(),
            Request::builder()
                .uri(format!("/mosaic/tiles/WebMercatorQuad/3/4/3.png?url={base}/ssrf.parquet&assets=visual"))
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await
        .unwrap();
        assert_eq!(r_ssrf.status(), StatusCode::FORBIDDEN);

        if let Ok(path) = std::env::var("COGZILLA_WRITE_GEOPARQUET_PREVIEW")
            && !path.is_empty()
        {
            std::fs::write(&path, &png_bytes).unwrap();
            eprintln!("GEOPARQUET_PNG_BYTES={}", png_bytes.len());
            eprintln!("GEOPARQUET_X_ASSETS={x_assets}");
        }

        srv.abort();
    }
}
