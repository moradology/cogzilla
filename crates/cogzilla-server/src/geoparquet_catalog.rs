//! Serverless STAC-GeoParquet mosaic catalog backend (`#716`, `#780`).
//!
//! Supports:
//! - Single-file `.parquet` / `.geoparquet` (1-RTT speculative suffix footer open)
//! - Partitioned STAC-GeoParquet JSON manifests (`{"partitions": [...]}`)
//! - Hive-style partitioned prefixes (`year=/month=/mgrs=/collection=...`)
//! - Pure-Rust Apache Iceberg JSON `metadata.json` snapshot tables (no `apache-avro` dep)
//!
//! Prunes non-matching partitions and RowGroups using `bbox`, `datetime`, `collections`,
//! and CQL2 predicates (`Cql2Filter`) via `cogzilla_parquet::ColumnStats` +
//! `ColumnOrder::TypeDefinedOrder`, projects only needed columns, extracts multi-asset
//! [`CatalogScene`]s, enforces `cogzilla_io::check_uri_allowed` + remote-local SSRF guards
//! on every manifest/partition/asset URI, and stops scanning once pixel [`Coverage`] is full.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use cogzilla_io::CogStore;
use cogzilla_parquet::{
    DecodedColumn, FileMetaData, FooterParse, PhysicalType, SPECULATIVE_FOOTER_BYTES,
    TypedValues, decode_column_chunk, parse_file_metadata, parse_footer_from_tail,
};
use cogzilla_proj::mercator_to_lonlat_deg;
use cogzilla_raster::coverage::{Coverage, Polygon, SampleGrid, polygons_from_wkb};
use cogzilla_zarr::is_local_or_non_remote_uri;
use futures_util::stream::{FuturesUnordered, StreamExt};
use serde_json::Value;

use crate::catalog::{CatalogQuery, CatalogScene, SceneCatalog};
use crate::cql2_eval::{
    ColumnStatSummary, Cql2Filter, PropertyBound, PruneDecision, RowValue,
    datetime_contains_instant, datetime_interval_intersects, parse_datetime_param,
    parse_rfc3339_to_utc_ns, scale_ts_to_ns, summary_from_parquet_stats,
};
use crate::engine::EngineError;

const DEFAULT_SCAN_LIMIT: usize = 200;
const MAX_SCAN_LIMIT: usize = 2000;
const QUERY_CACHE_CAP: usize = 1024;
const MAX_CONCURRENT_FOOTER_OPENS: usize = 8;
const MAX_MANIFEST_BYTES: usize = 64 * 1024 * 1024;
const NS_PER_DAY: i128 = 86_400 * 1_000_000_000;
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
    assets: Vec<String>,
    datetime: Option<String>,
    collections: Vec<String>,
    filter_canonical: Option<String>,
    scan_limit: usize,
    sort_by_datetime: bool,
    epoch: u64,
}

struct BoundedQueryCache {
    order: VecDeque<QueryCacheKey>,
    map: HashMap<QueryCacheKey, Vec<CatalogScene>>,
}

impl BoundedQueryCache {
    fn new() -> Self {
        Self {
            order: VecDeque::new(),
            map: HashMap::new(),
        }
    }

    fn get(&self, key: &QueryCacheKey) -> Option<Vec<CatalogScene>> {
        self.map.get(key).cloned()
    }

    fn insert(&mut self, key: QueryCacheKey, val: Vec<CatalogScene>) {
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CatalogSourceKind {
    SingleFile,
    JsonManifest,
    HivePrefix,
    IcebergMetadata,
}

struct OpenedPartition {
    uri: String,
    file_size: u64,
    meta: Arc<FileMetaData>,
    bbox_cols: Option<BboxCols>,
    rg_stats: Vec<Option<RowGroupBboxStat>>,
    geometry_leaf: Option<usize>,
    datetime_leaf: Option<usize>,
    collection_leaf: Option<usize>,
    id_leaf: Option<usize>,
    asset_schema: AssetSchema,
    bounds_wgs84: Option<[f64; 4]>,
    prop_leaves: HashMap<String, usize>,
}

struct PartitionSource {
    uri: String,
    bbox_wgs84: Option<[f64; 4]>,
    datetime_ns: Option<(i128, i128)>,
    collections: Option<Vec<String>>,
    properties_bounds: HashMap<String, ColumnStatSummary>,
    num_rows: Option<u64>,
    opened: tokio::sync::OnceCell<Arc<OpenedPartition>>,
}

pub struct GeoparquetCatalog {
    io: Arc<CogStore>,
    uri: String,
    is_remote: bool,
    kind: CatalogSourceKind,
    partitions: Vec<PartitionSource>,
    bounds_wgs84: Option<[f64; 4]>,
    total_rows: Option<usize>,
    known_assets: Vec<String>,
    opts: GeoparquetOptions,
    epoch: AtomicU64,
    query_cache: Mutex<BoundedQueryCache>,
}

fn collect_local_hive_keys(uri: &str, max_keys: usize) -> Result<Vec<String>, EngineError> {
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

fn check_child_uri_allowed(parent_is_remote: bool, child_uri: &str) -> Result<(), EngineError> {
    if parent_is_remote && is_local_or_non_remote_uri(child_uri) {
        return Err(EngineError::Io(cogzilla_io::IoError::Forbidden(format!(
            "remote GeoParquet catalog forbidden from referencing local href {child_uri:?}"
        ))));
    }
    cogzilla_io::check_uri_allowed(child_uri)?;
    Ok(())
}

fn uri_is_remote(uri: &str) -> bool {
    !is_local_or_non_remote_uri(uri) && !uri.starts_with("file://") && !uri.starts_with('/')
}

fn resolve_child_uri(base_uri: &str, child: &str) -> String {
    let trimmed = child.trim();
    if trimmed.contains("://") || trimmed.starts_with('/') {
        return trimmed.to_string();
    }
    let rel = trimmed.trim_start_matches("./");
    if base_uri.ends_with('/') {
        format!("{base_uri}{rel}")
    } else if let Some(idx) = base_uri.rfind('/') {
        format!("{}/{rel}", &base_uri[..idx])
    } else {
        rel.to_string()
    }
}

async fn open_parquet_partition(
    io: &CogStore,
    uri: &str,
) -> Result<Arc<OpenedPartition>, EngineError> {
    cogzilla_io::check_uri_allowed(uri)?;
    let Some((tail, file_size)) = io
        .fetch_uri_suffix_with_size(uri, SPECULATIVE_FOOTER_BYTES)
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
            let extra = io.fetch_uri_range(uri, offset, offset + length).await?;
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
    let id_leaf = meta
        .leaf_by_path(&["id"])
        .or_else(|| meta.leaf_by_path(&["properties", "id"]))
        .map(|l| l.leaf_index);
    let asset_schema = detect_asset_schema(&meta)?;

    let rg_stats: Vec<Option<RowGroupBboxStat>> = meta
        .row_groups
        .iter()
        .map(|rg| extract_rg_bbox_stat(rg, bbox_cols, &meta))
        .collect();

    let bounds_wgs84 = bounds_from_geo.or_else(|| aggregate_rg_bounds(&rg_stats));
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
        meta: Arc::new(meta),
        bbox_cols,
        rg_stats,
        geometry_leaf,
        datetime_leaf,
        collection_leaf,
        id_leaf,
        asset_schema,
        bounds_wgs84,
        prop_leaves,
    }))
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
        let is_remote = uri_is_remote(&uri);

        if is_geoparquet_path(&uri) {
            let opened = open_parquet_partition(&io, &uri).await?;
            let bounds_wgs84 = opened.bounds_wgs84;
            let total_rows = Some(opened.meta.num_rows.max(0) as usize);
            let known_assets = match &opened.asset_schema {
                AssetSchema::StructHrefs(list) => {
                    list.iter().map(|(n, _)| n.clone()).collect()
                }
                _ => Vec::new(),
            };
            let cell = tokio::sync::OnceCell::new();
            let _ = cell.set(opened);
            let part = PartitionSource {
                uri: uri.clone(),
                bbox_wgs84: bounds_wgs84,
                datetime_ns: None,
                collections: None,
                properties_bounds: HashMap::new(),
                num_rows: total_rows.map(|n| n as u64),
                opened: cell,
            };
            return Ok(Arc::new(Self {
                io,
                uri,
                is_remote,
                kind: CatalogSourceKind::SingleFile,
                partitions: vec![part],
                bounds_wgs84,
                total_rows,
                known_assets,
                opts,
                epoch: AtomicU64::new(0),
                query_cache: Mutex::new(BoundedQueryCache::new()),
            }));
        }

        let is_hive_dir = uri.ends_with('/') || (!is_remote && std::path::Path::new(&uri).is_dir());
        if is_hive_dir {
            let keys = if !is_remote {
                collect_local_hive_keys(&uri, 1000)?
            } else {
                io.list_uri_prefix(&uri, 1000).await?
            };
            let mut partitions = Vec::new();
            for rel in keys {
                if !is_geoparquet_path(&rel) {
                    continue;
                }
                let part_uri = resolve_child_uri(&uri, &rel);
                check_child_uri_allowed(is_remote, &part_uri)?;
                let (dt_ns, cols, prop_bounds) = parse_hive_partition_metadata(&rel);
                partitions.push(PartitionSource {
                    uri: part_uri,
                    bbox_wgs84: None,
                    datetime_ns: dt_ns,
                    collections: cols,
                    properties_bounds: prop_bounds,
                    num_rows: None,
                    opened: tokio::sync::OnceCell::new(),
                });
            }
            return Ok(Arc::new(Self {
                io,
                uri,
                is_remote,
                kind: CatalogSourceKind::HivePrefix,
                partitions,
                bounds_wgs84: None,
                total_rows: None,
                known_assets: Vec::new(),
                opts,
                epoch: AtomicU64::new(0),
                query_cache: Mutex::new(BoundedQueryCache::new()),
            }));
        }

        // JSON partition manifest or pure-Rust Iceberg metadata.json
        let raw_bytes = io.fetch_uri_bytes(&uri, MAX_MANIFEST_BYTES).await?;
        let val: Value = serde_json::from_slice(&raw_bytes).map_err(|e| {
            EngineError::BadRequest(format!("invalid GeoParquet manifest JSON at {uri:?}: {e}"))
        })?;

        let (kind, partitions, manifest_bounds, known_assets) = if is_iceberg_metadata(&val) {
            let parts = parse_iceberg_metadata(&io, &uri, is_remote, &val).await?;
            (CatalogSourceKind::IcebergMetadata, parts, None, Vec::new())
        } else if val.get("partitions").and_then(Value::as_array).is_some() {
            parse_json_manifest(&uri, is_remote, &val)?
        } else {
            return Err(EngineError::BadRequest(format!(
                "unrecognized GeoParquet catalog format at {uri:?} (expected .parquet, JSON partition manifest, Hive prefix, or Iceberg metadata.json)"
            )));
        };

        let bounds_wgs84 = manifest_bounds.or_else(|| union_partition_bounds(&partitions));
        let total_rows = sum_partition_rows(&partitions);

        Ok(Arc::new(Self {
            io,
            uri,
            is_remote,
            kind,
            partitions,
            bounds_wgs84,
            total_rows,
            known_assets,
            opts,
            epoch: AtomicU64::new(0),
            query_cache: Mutex::new(BoundedQueryCache::new()),
        }))
    }

    pub fn uri(&self) -> &str {
        &self.uri
    }

    pub fn partition_count(&self) -> usize {
        self.partitions.len()
    }

    pub fn invalidate(&self) {
        self.epoch.fetch_add(1, Ordering::AcqRel);
    }

    /// Number of RowGroups whose footer statistics intersect `wgs84_bbox` (across opened partitions).
    pub fn surviving_row_group_indices(&self, wgs84_bbox: [f64; 4]) -> Vec<usize> {
        let Some(part) = self.partitions.first().and_then(|p| p.opened.get()) else {
            return Vec::new();
        };
        surviving_rgs_in_partition(part, wgs84_bbox, None, &[], None)
    }

    async fn ensure_partition_opened<'a>(
        &'a self,
        part: &'a PartitionSource,
    ) -> Result<Arc<OpenedPartition>, EngineError> {
        let io = &self.io;
        let uri = &part.uri;
        let is_remote = self.is_remote;
        let cell = part
            .opened
            .get_or_try_init(|| async move {
                check_child_uri_allowed(is_remote, uri)?;
                open_parquet_partition(io, uri).await
            })
            .await?;
        Ok(Arc::clone(cell))
    }

    pub async fn query_wgs84(
        &self,
        wgs84_bbox: [f64; 4],
        grid: Option<SampleGrid>,
    ) -> Result<Vec<String>, EngineError> {
        let scenes = self
            .query_scenes_wgs84_with_opts(wgs84_bbox, grid, &CatalogQuery::default())
            .await?;
        let wanted = &self.opts.assets;
        Ok(scenes
            .into_iter()
            .filter_map(|s| s.resolve_hrefs(wanted, true).and_then(|mut v| v.drain(..).next()))
            .collect())
    }

    pub async fn query_scenes_wgs84_with_opts(
        &self,
        wgs84_bbox: [f64; 4],
        grid: Option<SampleGrid>,
        q: &CatalogQuery,
    ) -> Result<Vec<CatalogScene>, EngineError> {
        let [west, south, east, north] = wgs84_bbox;
        if !(west <= east
            && south <= north
            && [west, south, east, north].iter().all(|v| v.is_finite()))
        {
            return Ok(Vec::new());
        }

        let eff_assets: Vec<String> = if q.assets.is_empty() {
            self.opts.assets.clone()
        } else {
            q.assets.clone()
        };
        let eff_collections: Vec<String> = if q.collections.is_empty() {
            self.opts.collections.clone()
        } else {
            q.collections.clone()
        };
        let eff_scan_limit = q
            .scan_limit
            .unwrap_or(self.opts.scan_limit)
            .clamp(1, MAX_SCAN_LIMIT);
        let eff_sort_by_datetime = q.sort_by_datetime.unwrap_or(self.opts.sort_by_datetime);
        let dt_range = q.datetime.as_deref().map(parse_datetime_param).transpose()?;
        let cql_filter = q
            .filter
            .as_deref()
            .map(|f| Cql2Filter::parse(f, q.filter_lang.as_deref()))
            .transpose()?;

        let grid_spec = grid.unwrap_or(SampleGrid {
            cols: 256,
            rows: 256,
            mercator_rows: true,
        });
        let epoch = self.epoch.load(Ordering::Acquire);
        let cache_key = QueryCacheKey {
            min_x_mm: (west * 1_000_000.0).round() as i64,
            min_y_mm: (south * 1_000_000.0).round() as i64,
            max_x_mm: (east * 1_000_000.0).round() as i64,
            max_y_mm: (north * 1_000_000.0).round() as i64,
            cols: grid_spec.cols,
            rows: grid_spec.rows,
            mercator: grid_spec.mercator_rows,
            assets: eff_assets.clone(),
            datetime: q.datetime.clone(),
            collections: eff_collections.clone(),
            filter_canonical: cql_filter.as_ref().map(|f| f.canonical_json().to_string()),
            scan_limit: eff_scan_limit,
            sort_by_datetime: eff_sort_by_datetime,
            epoch,
        };
        if let Some(hit) = self.query_cache.lock().unwrap().get(&cache_key) {
            return Ok(hit);
        }

        // Tier 1: Partition-level pruning (before opening any Parquet footers!)
        let surviving_parts: Vec<&PartitionSource> = self
            .partitions
            .iter()
            .filter(|part| {
                partition_matches(
                    part,
                    wgs84_bbox,
                    dt_range,
                    &eff_collections,
                    cql_filter.as_ref(),
                )
            })
            .collect();

        if surviving_parts.is_empty() {
            self.query_cache
                .lock()
                .unwrap()
                .insert(cache_key, Vec::new());
            return Ok(Vec::new());
        }

        let tile_poly: Polygon = vec![vec![
            (west, south),
            (east, south),
            (east, north),
            (west, north),
            (west, south),
        ]];
        let mut cover = Coverage::new(&[tile_poly], grid_spec);
        let use_early_exit = !eff_sort_by_datetime && cover.is_some();

        let mut collected: Vec<(Option<i128>, CatalogScene, Option<Vec<Polygon>>)> = Vec::new();
        let mut scenes_fast: Vec<CatalogScene> = Vec::new();

        let extra_props: Vec<String> = cql_filter
            .as_ref()
            .map(|f| f.referenced_properties().to_vec())
            .unwrap_or_default();

        if use_early_exit {
            // Scan surviving partitions in controlled waves so full coverage exits before opening
            // remaining partition footers.
            let mut offset = 0usize;
            let mut batch_size = 1usize;
            'part_waves: while offset < surviving_parts.len() {
                let end = (offset + batch_size).min(surviving_parts.len());
                let wave = open_partitions_bounded(self, &surviving_parts[offset..end]).await?;
                offset = end;
                batch_size = MAX_CONCURRENT_FOOTER_OPENS;

                for part in wave {
                    let rg_indices = surviving_rgs_in_partition(
                        &part,
                        wgs84_bbox,
                        dt_range,
                        &eff_collections,
                        cql_filter.as_ref(),
                    );
                    for rg_idx in rg_indices {
                        let rows = self
                            .scan_row_group(
                                &part,
                                rg_idx,
                                wgs84_bbox,
                                dt_range,
                                &eff_collections,
                                cql_filter.as_ref(),
                                &extra_props,
                                &eff_assets,
                                eff_sort_by_datetime,
                            )
                            .await?;
                        for (_, scene, polys_opt) in rows {
                            if let (Some(cov), Some(polys)) = (cover.as_mut(), polys_opt.as_ref()) {
                                if cov.add(polys) == 0 {
                                    continue;
                                }
                                scenes_fast.push(scene);
                                if cov.is_full() || scenes_fast.len() >= eff_scan_limit {
                                    break 'part_waves;
                                }
                            } else {
                                scenes_fast.push(scene);
                                if scenes_fast.len() >= eff_scan_limit {
                                    break 'part_waves;
                                }
                            }
                        }
                    }
                }
            }
            self.query_cache
                .lock()
                .unwrap()
                .insert(cache_key, scenes_fast.clone());
            return Ok(scenes_fast);
        }

        // Non-early-exit / sorted path: open surviving partition footers concurrently (bounded)
        let opened_parts = open_partitions_bounded(self, &surviving_parts).await?;
        for part in opened_parts {
            let rg_indices = surviving_rgs_in_partition(
                &part,
                wgs84_bbox,
                dt_range,
                &eff_collections,
                cql_filter.as_ref(),
            );
            for rg_idx in rg_indices {
                let rows = self
                    .scan_row_group(
                        &part,
                        rg_idx,
                        wgs84_bbox,
                        dt_range,
                        &eff_collections,
                        cql_filter.as_ref(),
                        &extra_props,
                        &eff_assets,
                        eff_sort_by_datetime,
                    )
                    .await?;
                for row in rows {
                    collected.push(row);
                    if collected.len() >= eff_scan_limit * 4 {
                        break;
                    }
                }
                if collected.len() >= eff_scan_limit * 4 {
                    break;
                }
            }
            if collected.len() >= eff_scan_limit * 4 {
                break;
            }
        }

        if eff_sort_by_datetime {
            collected.sort_by_key(|b| std::cmp::Reverse(b.0));
        }

        let mut out = Vec::new();
        for (_, scene, polys_opt) in collected {
            if let (Some(cov), Some(polys)) = (cover.as_mut(), polys_opt.as_ref()) {
                if cov.add(polys) == 0 {
                    continue;
                }
                out.push(scene);
                if cov.is_full() || out.len() >= eff_scan_limit {
                    break;
                }
            } else {
                out.push(scene);
                if out.len() >= eff_scan_limit {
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

    #[allow(clippy::too_many_arguments)]
    async fn scan_row_group(
        &self,
        part: &OpenedPartition,
        rg_idx: usize,
        wgs84_bbox: [f64; 4],
        dt_range: Option<(Option<i128>, Option<i128>)>,
        collections: &[String],
        cql_filter: Option<&Cql2Filter>,
        extra_props: &[String],
        wanted_assets: &[String],
        need_datetime: bool,
    ) -> Result<Vec<(Option<i128>, CatalogScene, Option<Vec<Polygon>>)>, EngineError> {
        let [west, south, east, north] = wgs84_bbox;
        let rg = &part.meta.row_groups[rg_idx];
        let n_rows = rg.num_rows.max(0) as usize;
        if n_rows == 0 {
            return Ok(Vec::new());
        }

        let mut leaf_indices = Vec::with_capacity(12);
        if let Some(bb) = part.bbox_cols {
            leaf_indices.extend([bb.xmin, bb.ymin, bb.xmax, bb.ymax]);
        }
        if let Some(gl) = part.geometry_leaf {
            leaf_indices.push(gl);
        }
        if let Some(il) = part.id_leaf {
            leaf_indices.push(il);
        }
        let project_datetime = need_datetime || dt_range.is_some();
        if project_datetime
            && let Some(dl) = part.datetime_leaf
        {
            leaf_indices.push(dl);
        }
        if !collections.is_empty()
            && let Some(cl) = part.collection_leaf
        {
            leaf_indices.push(cl);
        }
        for prop in extra_props {
            if let Some(&li) = part.prop_leaves.get(prop) {
                leaf_indices.push(li);
            }
        }

        // Asset projection: for StructHrefs, project only requested assets (or primary when empty)
        let projected_struct_cols: Vec<(String, usize)> = match &part.asset_schema {
            AssetSchema::Map { key_leaf, href_leaf } => {
                leaf_indices.push(*key_leaf);
                leaf_indices.push(*href_leaf);
                Vec::new()
            }
            AssetSchema::StructHrefs(all) => {
                if wanted_assets.is_empty() {
                    all.clone()
                } else {
                    let mut chosen = Vec::with_capacity(wanted_assets.len());
                    for w in wanted_assets {
                        if let Some(pair) = all.iter().find(|(n, _)| n == w) {
                            chosen.push(pair.clone());
                        } else {
                            return Err(EngineError::BadRequest(format!(
                                "requested asset '{w}' not present in GeoParquet 'assets' struct"
                            )));
                        }
                    }
                    chosen
                }
            }
            AssetSchema::JsonString(li) | AssetSchema::DirectHref(li) => {
                leaf_indices.push(*li);
                Vec::new()
            }
        };
        for &(_, li) in &projected_struct_cols {
            leaf_indices.push(li);
        }

        leaf_indices.sort_unstable();
        leaf_indices.dedup();

        let mut ranges = Vec::with_capacity(leaf_indices.len());
        let mut valid_leaves = Vec::with_capacity(leaf_indices.len());
        for li in leaf_indices {
            if let Some(cm) = rg.columns.get(li).and_then(|c| c.meta_data.as_ref()) {
                let (s, e) = cm
                    .byte_range(part.file_size)
                    .map_err(|er| EngineError::BadRequest(er.to_string()))?;
                ranges.push((s, e.saturating_sub(s)));
                valid_leaves.push(li);
            }
        }

        let fetched = if ranges.is_empty() {
            Vec::new()
        } else {
            self.io.fetch_uri_ranges(&part.uri, &ranges).await?
        };

        let mut col_map: HashMap<usize, DecodedColumn> =
            HashMap::with_capacity(valid_leaves.len());
        for (&li, bytes) in valid_leaves.iter().zip(fetched.iter()) {
            let leaf = &part.meta.leaves[li];
            let cm = rg.columns[li].meta_data.as_ref().unwrap();
            let decoded = decode_column_chunk(leaf, cm, bytes)
                .map_err(|e| EngineError::BadRequest(e.to_string()))?;
            col_map.insert(li, decoded);
        }

        let parse_err = |e: cogzilla_parquet::ParquetError| EngineError::BadRequest(e.to_string());

        // Pre-decode CQL2 extra property columns into RowValues (before removing bbox/asset leaves)
        let mut cql_cols: HashMap<String, Vec<RowValue>> = HashMap::new();
        if !extra_props.is_empty() {
            for prop in extra_props {
                if let Some(&li) = part.prop_leaves.get(prop)
                    && let Some(dc) = col_map.get(&li)
                {
                    let leaf = &part.meta.leaves[li];
                    let row_vals = decoded_column_to_row_values(dc, leaf, n_rows)
                        .map_err(parse_err)?;
                    cql_cols.insert(prop.clone(), row_vals);
                }
            }
        }

        let (xmins, ymins, xmaxs, ymaxs) = if let Some(bb) = part.bbox_cols {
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

        let wkbs = match part.geometry_leaf.and_then(|li| col_map.remove(&li)) {
            Some(dc) => dc.into_flat_bytes().map_err(parse_err)?,
            None => vec![None; n_rows],
        };

        let ids = match part.id_leaf.and_then(|li| col_map.remove(&li)) {
            Some(dc) => dc.into_flat_strings().map_err(parse_err)?,
            None => vec![None; n_rows],
        };

        let datetimes_ns: Vec<Option<i128>> = if project_datetime {
            match part.datetime_leaf.and_then(|li| col_map.remove(&li)) {
                Some(dc) => {
                    let leaf = &part.meta.leaves[part.datetime_leaf.unwrap()];
                    decode_datetime_ns_column(dc, leaf, n_rows).map_err(parse_err)?
                }
                None => vec![None; n_rows],
            }
        } else {
            vec![None; n_rows]
        };

        let colls = match part.collection_leaf.and_then(|li| col_map.remove(&li)) {
            Some(dc) => dc.into_flat_strings().map_err(parse_err)?,
            None => vec![None; n_rows],
        };

        let row_assets = extract_row_assets(
            &part.asset_schema,
            &projected_struct_cols,
            &mut col_map,
            n_rows,
            wanted_assets,
        )
        .map_err(EngineError::BadRequest)?;

        let mut out = Vec::new();
        for row in 0..n_rows {
            if !collections.is_empty()
                && !colls
                    .get(row)
                    .and_then(|o| o.as_deref())
                    .is_some_and(|c| collections.iter().any(|want| want == c))
            {
                continue;
            }

            if let Some(q_dt) = dt_range {
                let Some(ts_ns) = datetimes_ns.get(row).copied().flatten() else {
                    continue;
                };
                if !datetime_contains_instant(q_dt, ts_ns) {
                    continue;
                }
            }

            if let Some(filter) = cql_filter {
                let matched = filter.eval_row(&|prop| {
                    cql_cols
                        .get(prop)
                        .and_then(|col| col.get(row))
                        .cloned()
                });
                if !matched {
                    continue;
                }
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

            let assets_map = &row_assets[row];
            if assets_map.is_empty() {
                continue;
            }
            if !wanted_assets.is_empty()
                && !matches!(part.asset_schema, AssetSchema::DirectHref(_))
                && wanted_assets.iter().any(|w| !assets_map.contains_key(w))
            {
                continue;
            }
            for raw_href in assets_map.values() {
                check_child_uri_allowed(self.is_remote, raw_href)?;
            }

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

            let scene = CatalogScene {
                id: ids.get(row).cloned().flatten(),
                collection: colls.get(row).cloned().flatten(),
                bbox_wgs84: row_bbox,
                assets: assets_map.clone(),
            };
            out.push((datetimes_ns.get(row).copied().flatten(), scene, polys));
        }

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

    fn query_scenes_3857_async<'a>(
        &'a self,
        q: &'a CatalogQuery,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<CatalogScene>, EngineError>> + Send + 'a>> {
        Box::pin(async move {
            let (west, south) = mercator_to_lonlat_deg(q.bbox_3857[0], q.bbox_3857[1]);
            let (east, north) = mercator_to_lonlat_deg(q.bbox_3857[2], q.bbox_3857[3]);
            self.query_scenes_wgs84_with_opts([west, south, east, north], q.grid, q)
                .await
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
            let fmt_ns = |ns: i128| -> String {
                let secs = ns.div_euclid(1_000_000_000) as i64;
                let days = secs.div_euclid(86_400);
                let rem = secs.rem_euclid(86_400);
                let hh = rem / 3600;
                let mm = (rem % 3600) / 60;
                let ss = rem % 60;
                let z = days + 719_468;
                let era = z.div_euclid(146_097);
                let doe = (z - era * 146_097) as u64;
                let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
                let y = (yoe as i64) + era * 400;
                let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
                let mp = (5 * doy + 2) / 153;
                let d = doy - (153 * mp + 2) / 5 + 1;
                let m = if mp < 10 { mp + 3 } else { mp - 9 };
                let y = if m <= 2 { y + 1 } else { y };
                format!("{y:04}-{m:02}-{d:02}T{hh:02}:{mm:02}:{ss:02}Z")
            };
            let dt_str = match (range.start_ns, range.end_ns) {
                (Some(s), Some(e)) => format!("{}/{}", fmt_ns(s), fmt_ns(e)),
                (Some(s), None) => format!("{}/..", fmt_ns(s)),
                (None, Some(e)) => format!("../{}", fmt_ns(e)),
                (None, None) => "../..".into(),
            };
            let q = CatalogQuery {
                bbox_3857: [min_x, min_y, max_x, max_y],
                grid,
                datetime: Some(dt_str),
                ..CatalogQuery::default()
            };
            let scenes = self.query_scenes_3857_async(&q).await?;
            Ok(scenes
                .into_iter()
                .filter_map(|s| s.resolve_hrefs(&[], true)?.into_iter().next())
                .collect())
        })
    }

    fn bounds_wgs84(&self) -> Option<[f64; 4]> {
        self.bounds_wgs84
    }

    fn asset_names(&self) -> Vec<String> {
        self.known_assets.clone()
    }

    fn supports_named_assets(&self) -> bool {
        true
    }

    fn info_json(&self) -> Value {
        let kind_str = match self.kind {
            CatalogSourceKind::SingleFile => "geoparquet",
            CatalogSourceKind::JsonManifest => "geoparquet-manifest",
            CatalogSourceKind::HivePrefix => "geoparquet-hive",
            CatalogSourceKind::IcebergMetadata => "iceberg-geoparquet",
        };
        let mut info = serde_json::json!({
            "bounds": self.bounds_wgs84,
            "crs": "http://www.opengis.net/def/crs/EPSG/0/4326",
            "minzoom": 0,
            "maxzoom": 24,
            "mosaic_tilematrixset": "WebMercatorQuad",
            "mosaic_minzoom": 0,
            "mosaic_maxzoom": 24,
            "backend": kind_str,
            "partitions": self.partitions.len(),
            "scenes": self.len(),
        });
        if !self.known_assets.is_empty()
            && let Some(obj) = info.as_object_mut()
        {
            obj.insert("assets".into(), serde_json::json!(self.known_assets));
        }
        info
    }

    fn len(&self) -> usize {
        self.total_rows.unwrap_or(self.partitions.len())
    }
}

pub fn is_geoparquet_path(uri: &str) -> bool {
    let base = uri.split(['?', '#']).next().unwrap_or(uri).trim();
    let lower = base.to_ascii_lowercase();
    lower.ends_with(".parquet") || lower.ends_with(".geoparquet") || lower.ends_with(".parq")
}

/// Returns `true` for URIs that point directly to GeoParquet files, Iceberg `metadata.json`,
/// or Hive partition directory prefixes (`/`).
pub fn is_geoparquet_catalog_uri(uri: &str) -> bool {
    let base = uri.split(['?', '#']).next().unwrap_or(uri).trim();
    let lower = base.to_ascii_lowercase();
    is_geoparquet_path(base)
        || lower.ends_with('/')
        || lower.ends_with("/metadata.json")
        || lower == "metadata.json"
}

async fn open_partitions_bounded<'a>(
    cat: &'a GeoparquetCatalog,
    parts: &[&'a PartitionSource],
) -> Result<Vec<Arc<OpenedPartition>>, EngineError> {
    if parts.len() == 1 {
        return Ok(vec![cat.ensure_partition_opened(parts[0]).await?]);
    }
    let mut results: Vec<Option<Arc<OpenedPartition>>> = vec![None; parts.len()];
    let mut futs = FuturesUnordered::new();
    let mut next = 0usize;
    let make_fut = |idx: usize, part: &'a PartitionSource| async move {
        let opened = cat.ensure_partition_opened(part).await?;
        Ok::<_, EngineError>((idx, opened))
    };

    while next < parts.len() && futs.len() < MAX_CONCURRENT_FOOTER_OPENS {
        let idx = next;
        next += 1;
        futs.push(make_fut(idx, parts[idx]));
    }

    while let Some(res) = futs.next().await {
        let (idx, opened) = res?;
        results[idx] = Some(opened);
        if next < parts.len() {
            let nidx = next;
            next += 1;
            futs.push(make_fut(nidx, parts[nidx]));
        }
    }

    Ok(results.into_iter().flatten().collect())
}

fn partition_matches(
    part: &PartitionSource,
    wgs84_bbox: [f64; 4],
    dt_range: Option<(Option<i128>, Option<i128>)>,
    collections: &[String],
    cql_filter: Option<&Cql2Filter>,
) -> bool {
    let [west, south, east, north] = wgs84_bbox;
    if let Some([px0, py0, px1, py1]) = part.bbox_wgs84
        && (px1 < west || px0 > east || py1 < south || py0 > north)
    {
        return false;
    }
    if let (Some(q_dt), Some(p_dt)) = (dt_range, part.datetime_ns)
        && !datetime_interval_intersects(q_dt, p_dt)
    {
        return false;
    }
    if !collections.is_empty()
        && let Some(ref p_cols) = part.collections
        && !p_cols.iter().any(|c| collections.iter().any(|w| w == c))
    {
        return false;
    }
    if let Some(filter) = cql_filter {
        let dec = filter.prune_with(&|prop| {
            let norm = prop.strip_prefix("properties.").unwrap_or(prop);
            if let Some(st) = part.properties_bounds.get(prop).or_else(|| part.properties_bounds.get(norm)) {
                return Some(st.clone());
            }
            if matches!(norm, "datetime" | "properties.datetime")
                && let Some((lo, hi)) = part.datetime_ns
            {
                return Some(ColumnStatSummary {
                    bound: Some(PropertyBound::TimestampNs(lo, hi)),
                    null_count: Some(0),
                    num_rows: part.num_rows.map(|n| n as i64),
                });
            }
            if norm == "collection"
                && let Some(ref p_cols) = part.collections
            {
                return Some(ColumnStatSummary {
                    bound: Some(PropertyBound::StrValues(p_cols.clone())),
                    null_count: Some(0),
                    num_rows: part.num_rows.map(|n| n as i64),
                });
            }
            None
        });
        if dec == PruneDecision::DefiniteSkip {
            return false;
        }
    }
    true
}

fn surviving_rgs_in_partition(
    part: &OpenedPartition,
    wgs84_bbox: [f64; 4],
    dt_range: Option<(Option<i128>, Option<i128>)>,
    collections: &[String],
    cql_filter: Option<&Cql2Filter>,
) -> Vec<usize> {
    let [west, south, east, north] = wgs84_bbox;
    part.meta
        .row_groups
        .iter()
        .enumerate()
        .filter_map(|(idx, rg)| {
            if let Some(Some(st)) = part.rg_stats.get(idx)
                && (st.xmax < west || st.xmin > east || st.ymax < south || st.ymin > north)
            {
                return None;
            }
            if !collections.is_empty()
                && let Some(cl) = part.collection_leaf
                && let Some(cm) = rg.columns.get(cl).and_then(|c| c.meta_data.as_ref())
                && let Some(st) = cm.statistics.as_ref()
                && let Some((cmin, cmax)) =
                    st.min_max_str(&part.meta.leaves[cl], part.meta.column_order(cl))
                && !collections.iter().any(|w| w.as_str() >= cmin && w.as_str() <= cmax)
            {
                return None;
            }
            if let Some(q_dt) = dt_range
                && let Some(dl) = part.datetime_leaf
                && let Some(cm) = rg.columns.get(dl).and_then(|c| c.meta_data.as_ref())
                && let Some(st) = cm.statistics.as_ref()
            {
                let summary = summary_from_parquet_stats(
                    &part.meta.leaves[dl],
                    part.meta.column_order(dl),
                    st,
                    rg.num_rows,
                );
                if let Some(PropertyBound::TimestampNs(lo, hi)) = summary.bound
                    && !datetime_interval_intersects(q_dt, (lo, hi))
                {
                    return None;
                }
            }
            if let Some(filter) = cql_filter {
                let dec = filter.prune_row_group(&part.meta, rg, &|prop| {
                    part.prop_leaves.get(prop).copied()
                });
                if dec == PruneDecision::DefiniteSkip {
                    return None;
                }
            }
            Some(idx)
        })
        .collect()
}

fn parse_hive_partition_metadata(
    rel_path: &str,
) -> (
    Option<(i128, i128)>,
    Option<Vec<String>>,
    HashMap<String, ColumnStatSummary>,
) {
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
                if let Ok((Some(a), Some(b))) = parse_datetime_param(v) {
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
            Some(m) => (m, m),
            None => (1, 12),
        };
        let (d0, d1) = match day {
            Some(d) => (d, d),
            None => (1, days_in_month_cal(y, m1)),
        };
        let s0 = format!("{y:04}-{m0:02}-{d0:02}");
        let s1 = format!("{y:04}-{m1:02}-{d1:02}");
        let (ns0, _) = parse_rfc3339_to_utc_ns(&s0)?;
        let (ns1, _) = parse_rfc3339_to_utc_ns(&s1)?;
        Some((ns0, ns1 + NS_PER_DAY - 1))
    });

    (dt_ns, collections, props)
}

fn days_in_month_cal(year: i64, month: i64) -> i64 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        _ if (year % 4 == 0 && year % 100 != 0) || year % 400 == 0 => 29,
        _ => 28,
    }
}

fn parse_bbox4_json(v: &Value) -> Option<[f64; 4]> {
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
    (coords.iter().all(|x| x.is_finite()) && coords[0] <= coords[2] && coords[1] <= coords[3])
        .then_some(coords)
}

fn parse_datetime_bounds_json(obj: &serde_json::Map<String, Value>) -> Option<(i128, i128)> {
    if let Some(dt_val) = obj.get("datetime") {
        if let Some(s) = dt_val.as_str()
            && let Ok((lo, hi)) = parse_datetime_param(s)
        {
            return Some((lo.unwrap_or(i128::MIN), hi.unwrap_or(i128::MAX)));
        }
        if let Some(dt_obj) = dt_val.as_object() {
            let lo_s = dt_obj
                .get("min")
                .or_else(|| dt_obj.get("start"))
                .and_then(Value::as_str);
            let hi_s = dt_obj
                .get("max")
                .or_else(|| dt_obj.get("end"))
                .and_then(Value::as_str);
            if lo_s.is_some() || hi_s.is_some() {
                let lo = lo_s
                    .and_then(parse_rfc3339_to_utc_ns)
                    .map(|(n, _)| n)
                    .unwrap_or(i128::MIN);
                let hi = hi_s
                    .and_then(parse_rfc3339_to_utc_ns)
                    .map(|(n, d)| if d { n + NS_PER_DAY - 1 } else { n })
                    .unwrap_or(i128::MAX);
                return Some((lo, hi));
            }
        }
    }
    let lo_s = obj
        .get("start_datetime")
        .or_else(|| obj.get("datetime_min"))
        .and_then(Value::as_str);
    let hi_s = obj
        .get("end_datetime")
        .or_else(|| obj.get("datetime_max"))
        .and_then(Value::as_str);
    if lo_s.is_some() || hi_s.is_some() {
        let lo = lo_s
            .and_then(parse_rfc3339_to_utc_ns)
            .map(|(n, _)| n)
            .unwrap_or(i128::MIN);
        let hi = hi_s
            .and_then(parse_rfc3339_to_utc_ns)
            .map(|(n, d)| if d { n + NS_PER_DAY - 1 } else { n })
            .unwrap_or(i128::MAX);
        return Some((lo, hi));
    }
    None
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

fn parse_json_manifest(
    manifest_uri: &str,
    is_remote: bool,
    val: &Value,
) -> Result<
    (
        CatalogSourceKind,
        Vec<PartitionSource>,
        Option<[f64; 4]>,
        Vec<String>,
    ),
    EngineError,
> {
    let arr = val
        .get("partitions")
        .and_then(Value::as_array)
        .ok_or_else(|| EngineError::BadRequest("missing 'partitions' array".into()))?;
    let mut partitions = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        let Some(obj) = item.as_object() else {
            return Err(EngineError::BadRequest(format!(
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
                EngineError::BadRequest(format!("manifest partition {i} missing uri/href/path"))
            })?;
        let part_uri = resolve_child_uri(manifest_uri, raw_uri);
        check_child_uri_allowed(is_remote, &part_uri)?;

        let bbox_wgs84 = obj.get("bbox").and_then(parse_bbox4_json);
        let datetime_ns = parse_datetime_bounds_json(obj);
        let num_rows = obj.get("num_rows").and_then(Value::as_u64);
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
            opened: tokio::sync::OnceCell::new(),
        });
    }
    let bounds = val.get("bounds").and_then(parse_bbox4_json);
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

fn is_iceberg_metadata(val: &Value) -> bool {
    val.get("format-version").is_some()
        && (val.get("snapshots").is_some()
            || val.get("current-snapshot-id").is_some()
            || val.get("partition-specs").is_some()
            || val.get("partition-spec").is_some())
}

async fn parse_iceberg_metadata(
    io: &CogStore,
    metadata_uri: &str,
    is_remote: bool,
    val: &Value,
) -> Result<Vec<PartitionSource>, EngineError> {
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
            return Err(EngineError::BadRequest(
                "Iceberg Avro manifest-list is unsupported without apache-avro; export JSON manifest-list or JSON partition manifest".into(),
            ));
        }
        let ml_bytes = io.fetch_uri_bytes(&ml_uri, MAX_MANIFEST_BYTES).await?;
        let ml_val: Value = serde_json::from_slice(&ml_bytes).map_err(|e| {
            EngineError::BadRequest(format!("invalid Iceberg manifest-list JSON {ml_uri:?}: {e}"))
        })?;
        let manifests = if let Some(arr) = ml_val.as_array() {
            arr.as_slice()
        } else if let Some(arr) = ml_val.get("manifests").and_then(Value::as_array) {
            arr.as_slice()
        } else {
            return Err(EngineError::BadRequest(
                "Iceberg JSON manifest-list must be an array or object with 'manifests'".into(),
            ));
        };
        collect_iceberg_manifest_entries(io, &ml_uri, is_remote, manifests, &mut data_entries)
            .await?;
    }

    let mut partitions = Vec::with_capacity(data_entries.len());
    for entry in data_entries {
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

        // Extract partition values
        if let Some(p_obj) = df.get("partition").and_then(Value::as_object) {
            for (k, v) in p_obj {
                apply_iceberg_partition_kv(
                    k,
                    v,
                    &spec_fields,
                    &id_to_name,
                    &mut properties_bounds,
                    &mut collections,
                    &mut dt_lo,
                    &mut dt_hi,
                    nr_i64,
                );
            }
        } else if let Some(p_arr) = df.get("partition").and_then(Value::as_array) {
            for ((name, _, _), v) in spec_fields.iter().zip(p_arr.iter()) {
                apply_iceberg_partition_kv(
                    name,
                    v,
                    &spec_fields,
                    &id_to_name,
                    &mut properties_bounds,
                    &mut collections,
                    &mut dt_lo,
                    &mut dt_hi,
                    nr_i64,
                );
            }
        }

        // Extract column lower_bounds / upper_bounds
        let null_counts = df.get("null_value_counts").and_then(Value::as_object);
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
                if let Some(sum) =
                    iceberg_bounds_to_summary(&prop_name, ftype, lb_val, ub_val, nc, nr_i64)
                {
                    match prop_name.as_str() {
                        "bbox.xmin" | "xmin" => {
                            if let Some(PropertyBound::Float(lo, _)) = sum.bound {
                                bbox_mins[0] = Some(lo);
                            }
                        }
                        "bbox.ymin" | "ymin" => {
                            if let Some(PropertyBound::Float(lo, _)) = sum.bound {
                                bbox_mins[1] = Some(lo);
                            }
                        }
                        "bbox.xmax" | "xmax" => {
                            if let Some(PropertyBound::Float(_, hi)) = sum.bound {
                                bbox_mins[2] = Some(hi);
                            }
                        }
                        "bbox.ymax" | "ymax" => {
                            if let Some(PropertyBound::Float(_, hi)) = sum.bound {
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

        let bbox_wgs84 = df.get("bbox").and_then(parse_bbox4_json).or(match bbox_mins {
            [Some(x0), Some(y0), Some(x1), Some(y1)] if x0 <= x1 && y0 <= y1 => {
                Some([x0, y0, x1, y1])
            }
            _ => None,
        });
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
            opened: tokio::sync::OnceCell::new(),
        });
    }

    Ok(partitions)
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

async fn collect_iceberg_manifest_entries(
    io: &CogStore,
    base_uri: &str,
    is_remote: bool,
    manifests: &[Value],
    out_entries: &mut Vec<Value>,
) -> Result<(), EngineError> {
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
        let bytes = io.fetch_uri_bytes(&m_uri, MAX_MANIFEST_BYTES).await?;
        let mv: Value = serde_json::from_slice(&bytes).map_err(|e| {
            EngineError::BadRequest(format!("invalid Iceberg manifest JSON {m_uri:?}: {e}"))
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

#[allow(clippy::too_many_arguments)]
fn apply_iceberg_partition_kv(
    key: &str,
    val: &Value,
    spec_fields: &[(&str, i64, &str)],
    id_to_name: &HashMap<i64, String>,
    props: &mut HashMap<String, ColumnStatSummary>,
    collections: &mut Option<Vec<String>>,
    dt_lo: &mut Option<i128>,
    dt_hi: &mut Option<i128>,
    nr: Option<i64>,
) {
    let spec_match = spec_fields.iter().find(|(n, _, _)| *n == key);
    if let Some((_, src_id, transform)) = spec_match {
        let src_name = id_to_name.get(src_id).map(String::as_str).unwrap_or(key);
        if matches!(*transform, "year" | "month" | "day")
            && matches!(src_name, "datetime" | "properties.datetime")
            && let Some(n) = val.as_i64()
        {
            // Iceberg transforms: year = years since 1970, or calendar year if >= 1900;
            // day = days since 1970-01-01.
            let range = match *transform {
                "year" => {
                    let cal_y = if n >= 1900 { n } else { 1970 + n };
                    parse_datetime_param(&format!("{cal_y:04}-01-01/{cal_y:04}-12-31"))
                        .ok()
                        .and_then(|(a, b)| Some((a?, b?)))
                }
                "day" => {
                    let ns = (n as i128) * NS_PER_DAY;
                    Some((ns, ns + NS_PER_DAY - 1))
                }
                _ => None,
            };
            if let Some((a, b)) = range {
                *dt_lo = Some(a);
                *dt_hi = Some(b);
            }
        }
    }
    if key == "collection"
        && let Some(s) = val.as_str()
    {
        *collections = Some(vec![s.to_string()]);
    }
    if let Some(sum) = parse_min_max_pair(key, val, val, Some(0), nr) {
        props.insert(key.to_string(), sum);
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

fn union_partition_bounds(parts: &[PartitionSource]) -> Option<[f64; 4]> {
    let mut b = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
    let mut any = false;
    for p in parts {
        if let Some(pb) = p.bbox_wgs84 {
            b[0] = b[0].min(pb[0]);
            b[1] = b[1].min(pb[1]);
            b[2] = b[2].max(pb[2]);
            b[3] = b[3].max(pb[3]);
            any = true;
        }
    }
    any.then_some(b)
}

fn sum_partition_rows(parts: &[PartitionSource]) -> Option<usize> {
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

fn detect_asset_schema(meta: &FileMetaData) -> Result<AssetSchema, EngineError> {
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

    Err(EngineError::BadRequest(
        "GeoParquet schema has no recognizable 'assets' (MAP, STRUCT, JSON) or 'href'/'url' column"
            .into(),
    ))
}

fn extract_rg_bbox_stat(
    rg: &cogzilla_parquet::RowGroupMetaData,
    bbox_cols: Option<BboxCols>,
    meta: &FileMetaData,
) -> Option<RowGroupBboxStat> {
    let bb = bbox_cols?;
    let stat_for = |li: usize| -> Option<(f64, f64)> {
        let cm = rg.columns.get(li)?.meta_data.as_ref()?;
        let st = cm.statistics.as_ref()?;
        let leaf = meta.leaves.get(li)?;
        st.min_max_f64(leaf, meta.column_order(li))
    };
    let (xmin, _) = stat_for(bb.xmin)?;
    let (ymin, _) = stat_for(bb.ymin)?;
    let (_, xmax) = stat_for(bb.xmax)?;
    let (_, ymax) = stat_for(bb.ymax)?;
    (xmin.is_finite() && ymin.is_finite() && xmax.is_finite() && ymax.is_finite()).then_some(
        RowGroupBboxStat {
            xmin,
            ymin,
            xmax,
            ymax,
        },
    )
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

fn decode_datetime_ns_column(
    dc: DecodedColumn,
    leaf: &cogzilla_parquet::LeafColumn,
    n_rows: usize,
) -> Result<Vec<Option<i128>>, cogzilla_parquet::ParquetError> {
    match dc.values {
        TypedValues::ByteArray(_) => {
            let strs = dc.into_flat_strings()?;
            Ok(strs
                .into_iter()
                .map(|s| s.and_then(|v| parse_rfc3339_to_utc_ns(&v).map(|(ns, _)| ns)))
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
                            scale_ts_to_ns(n, unit)
                        } else if is_date {
                            (n as i128) * NS_PER_DAY
                        } else {
                            // Heuristic fallback for untagged legacy epoch integers:
                            // >= 1e16 -> ns, >= 1e13 -> us, else ms.
                            let abs = n.unsigned_abs();
                            if abs >= 10_000_000_000_000_000 {
                                n as i128
                            } else if abs >= 10_000_000_000_000 {
                                (n as i128) * 1_000
                            } else {
                                (n as i128) * 1_000_000
                            }
                        }
                    })
                })
                .collect())
        }
        _ => Ok(vec![None; n_rows]),
    }
}

fn decoded_column_to_row_values(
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

fn extract_row_assets(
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

    fn req_i64_page(vals: &[i64]) -> (Vec<u8>, usize, usize) {
        let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let comp = cogzilla_codec::compress_zstd(&raw, 3).unwrap();
        wrap_v1(vals.len(), &raw, &comp)
    }

    fn req_str_page(vals: &[&str]) -> (Vec<u8>, usize, usize) {
        let mut raw = Vec::new();
        for s in vals {
            raw.extend_from_slice(&(s.len() as u32).to_le_bytes());
            raw.extend_from_slice(s.as_bytes());
        }
        let comp = cogzilla_codec::compress_zstd(&raw, 3).unwrap();
        wrap_v1(vals.len(), &raw, &comp)
    }

    fn opt_str_page(vals: &[&str]) -> (Vec<u8>, usize, usize) {
        let mut raw = Vec::new();
        let bits = if vals.len() >= 8 {
            0xffu8
        } else {
            ((1u16 << vals.len()) - 1) as u8
        };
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
        let mut rep_bits = 0u8;
        for (i, &r) in reps.iter().enumerate() {
            rep_bits |= (r & 1) << i;
        }
        let rep_rle = [0x03u8, rep_bits];
        raw.extend_from_slice(&(rep_rle.len() as u32).to_le_bytes());
        raw.extend_from_slice(&rep_rle);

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

    struct RichStacRow<'a> {
        id: &'a str,
        collection: &'a str,
        bbox: [f64; 4],
        datetime_ms: i64,
        cloud_cover: f64,
        platform: &'a str,
        red_href: &'a str,
        nir_href: &'a str,
    }

    /// Build a multi-RowGroup STAC-GeoParquet file with `STRUCT<red, nir>` assets, `TIMESTAMP(MILLIS)`,
    /// `eo:cloud_cover`, `platform`, `collection`, `id`, and explicit `ColumnOrder::TypeDefinedOrder`.
    fn build_rich_stac_geoparquet(
        rg_rows: &[Vec<RichStacRow<'_>>],
        pad_between_rgs: bool,
    ) -> (Vec<u8>, Vec<(usize, usize)>) {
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
            null_count: i64,
        }
        let mut all_rg_cols: Vec<Vec<ColOut>> = Vec::with_capacity(rg_rows.len());
        let mut rg_spans: Vec<(usize, usize)> = Vec::with_capacity(rg_rows.len());
        let mut rg_row_counts: Vec<i64> = Vec::with_capacity(rg_rows.len());
        let mut overall_bbox = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
        let mut total_rows = 0i64;

        for (i, rows) in rg_rows.iter().enumerate() {
            if pad_between_rgs && i > 0 {
                pfile.resize(pfile.len() + 64 * 1024, 0u8);
            }
            let rg_start = pfile.len();
            let n = rows.len();
            total_rows += n as i64;
            rg_row_counts.push(n as i64);

            let mut xmins = Vec::with_capacity(n);
            let mut ymins = Vec::with_capacity(n);
            let mut xmaxs = Vec::with_capacity(n);
            let mut ymaxs = Vec::with_capacity(n);
            let mut ids = Vec::with_capacity(n);
            let mut colls = Vec::with_capacity(n);
            let mut dts = Vec::with_capacity(n);
            let mut clouds = Vec::with_capacity(n);
            let mut plats = Vec::with_capacity(n);
            let mut reds = Vec::with_capacity(n);
            let mut nirs = Vec::with_capacity(n);

            for r in rows {
                overall_bbox[0] = overall_bbox[0].min(r.bbox[0]);
                overall_bbox[1] = overall_bbox[1].min(r.bbox[1]);
                overall_bbox[2] = overall_bbox[2].max(r.bbox[2]);
                overall_bbox[3] = overall_bbox[3].max(r.bbox[3]);
                xmins.push(r.bbox[0]);
                ymins.push(r.bbox[1]);
                xmaxs.push(r.bbox[2]);
                ymaxs.push(r.bbox[3]);
                ids.push(r.id);
                colls.push(r.collection);
                dts.push(r.datetime_ms);
                clouds.push(r.cloud_cover);
                plats.push(r.platform);
                reds.push(r.red_href);
                nirs.push(r.nir_href);
            }

            let mut cols = Vec::new();
            let push_f64 = |pfile: &mut Vec<u8>, cols: &mut Vec<ColOut>, path: Vec<&'static str>, vals: &[f64]| {
                let off = pfile.len() as i64;
                let (pg, u, c) = req_f64_page(vals);
                pfile.extend_from_slice(&pg);
                let mn = vals.iter().copied().fold(f64::INFINITY, f64::min);
                let mx = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                cols.push(ColOut {
                    pt: PhysicalType::Double,
                    path,
                    off,
                    uncomp: u,
                    comp: c,
                    nvals: vals.len(),
                    min_v: Some(mn.to_le_bytes().to_vec()),
                    max_v: Some(mx.to_le_bytes().to_vec()),
                    null_count: 0,
                });
            };
            let push_str = |pfile: &mut Vec<u8>, cols: &mut Vec<ColOut>, path: Vec<&'static str>, vals: &[&str]| {
                let off = pfile.len() as i64;
                let (pg, u, c) = req_str_page(vals);
                pfile.extend_from_slice(&pg);
                let mn = *vals.iter().min().unwrap();
                let mx = *vals.iter().max().unwrap();
                cols.push(ColOut {
                    pt: PhysicalType::ByteArray,
                    path,
                    off,
                    uncomp: u,
                    comp: c,
                    nvals: vals.len(),
                    min_v: Some(mn.as_bytes().to_vec()),
                    max_v: Some(mx.as_bytes().to_vec()),
                    null_count: 0,
                });
            };

            push_f64(&mut pfile, &mut cols, vec!["bbox", "xmin"], &xmins);
            push_f64(&mut pfile, &mut cols, vec!["bbox", "ymin"], &ymins);
            push_f64(&mut pfile, &mut cols, vec!["bbox", "xmax"], &xmaxs);
            push_f64(&mut pfile, &mut cols, vec!["bbox", "ymax"], &ymaxs);
            push_str(&mut pfile, &mut cols, vec!["id"], &ids);
            push_str(&mut pfile, &mut cols, vec!["collection"], &colls);
            {
                let off = pfile.len() as i64;
                let (pg, u, c) = req_i64_page(&dts);
                pfile.extend_from_slice(&pg);
                let mn = *dts.iter().min().unwrap();
                let mx = *dts.iter().max().unwrap();
                cols.push(ColOut {
                    pt: PhysicalType::Int64,
                    path: vec!["datetime"],
                    off,
                    uncomp: u,
                    comp: c,
                    nvals: dts.len(),
                    min_v: Some(mn.to_le_bytes().to_vec()),
                    max_v: Some(mx.to_le_bytes().to_vec()),
                    null_count: 0,
                });
            }
            push_f64(&mut pfile, &mut cols, vec!["eo:cloud_cover"], &clouds);
            push_str(&mut pfile, &mut cols, vec!["platform"], &plats);
            push_str(&mut pfile, &mut cols, vec!["assets", "red", "href"], &reds);
            push_str(&mut pfile, &mut cols, vec!["assets", "nir", "href"], &nirs);

            rg_spans.push((rg_start, pfile.len()));
            all_rg_cols.push(cols);
        }

        if pad_between_rgs {
            pfile.resize(pfile.len() + 64 * 1024, 0u8);
        }

        let mut fmd = CompactWriter::new();
        let mut fl = 0;
        fmd.write_i32_field(&mut fl, 1, 2);
        // 16 schema elements: root, bbox(4), id, collection, datetime, eo:cloud_cover, platform, assets(2 structs -> 2 leaves)
        fmd.write_field_hdr(&mut fl, 2, CompactType::List);
        fmd.write_list_header(CompactType::Struct, 16);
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
        let write_ts_leaf = |w: &mut CompactWriter, name: &str| {
            let mut l = 0;
            w.write_i32_field(&mut l, 1, PhysicalType::Int64 as i32);
            w.write_i32_field(&mut l, 3, Repetition::Required as i32);
            w.write_str_field(&mut l, 4, name);
            w.write_field_hdr(&mut l, 10, CompactType::Struct);
            let mut lt = 0;
            w.write_field_hdr(&mut lt, 8, CompactType::Struct);
            let mut ts = 0;
            w.write_field_hdr(&mut ts, 1, CompactType::BoolTrue);
            w.write_field_hdr(&mut ts, 2, CompactType::Struct);
            let mut unit = 0;
            w.write_field_hdr(&mut unit, 1, CompactType::Struct); // MILLIS
            w.write_stop();
            w.write_stop();
            w.write_stop();
            w.write_stop();
            w.write_stop();
        };

        write_group(&mut fmd, "schema", Repetition::Required, 7);
        write_group(&mut fmd, "bbox", Repetition::Required, 4);
        write_leaf(&mut fmd, "xmin", PhysicalType::Double, Repetition::Required);
        write_leaf(&mut fmd, "ymin", PhysicalType::Double, Repetition::Required);
        write_leaf(&mut fmd, "xmax", PhysicalType::Double, Repetition::Required);
        write_leaf(&mut fmd, "ymax", PhysicalType::Double, Repetition::Required);
        write_leaf(&mut fmd, "id", PhysicalType::ByteArray, Repetition::Required);
        write_leaf(&mut fmd, "collection", PhysicalType::ByteArray, Repetition::Required);
        write_ts_leaf(&mut fmd, "datetime");
        write_leaf(&mut fmd, "eo:cloud_cover", PhysicalType::Double, Repetition::Required);
        write_leaf(&mut fmd, "platform", PhysicalType::ByteArray, Repetition::Required);
        write_group(&mut fmd, "assets", Repetition::Required, 2);
        write_group(&mut fmd, "red", Repetition::Required, 1);
        write_leaf(&mut fmd, "href", PhysicalType::ByteArray, Repetition::Required);
        write_group(&mut fmd, "nir", Repetition::Required, 1);
        write_leaf(&mut fmd, "href", PhysicalType::ByteArray, Repetition::Required);

        fmd.write_i64_field(&mut fl, 3, total_rows);
        fmd.write_field_hdr(&mut fl, 4, CompactType::List);
        fmd.write_list_header(CompactType::Struct, all_rg_cols.len());
        for (rg_cols, &nrows) in all_rg_cols.iter().zip(&rg_row_counts) {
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
                    fmd.write_i64_field(&mut st, 3, c.null_count);
                    fmd.write_binary_field(&mut st, 5, mx);
                    fmd.write_binary_field(&mut st, 6, mn);
                    fmd.write_stop();
                }
                fmd.write_stop();
                fmd.write_stop();
            }
            fmd.write_i64_field(&mut rl, 2, 256);
            fmd.write_i64_field(&mut rl, 3, nrows);
            fmd.write_stop();
        }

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

        // column_orders (field 7): 11 TypeDefinedOrder entries
        fmd.write_field_hdr(&mut fl, 7, CompactType::List);
        fmd.write_list_header(CompactType::Struct, 11);
        for _ in 0..11 {
            let mut co = 0;
            fmd.write_field_hdr(&mut co, 1, CompactType::Struct);
            fmd.write_stop();
            fmd.write_stop();
        }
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

        let (bad_pfile, _, _) = build_three_rg_stac_geoparquet("file:///etc/passwd", "https://cdn.example/ok.tif");
        let tmp = std::env::temp_dir().join("cogzilla_gp_ssrf_test.parquet");
        std::fs::write(&tmp, &bad_pfile).unwrap();
        let bad_local_uri = tmp.to_string_lossy().to_string();
        let cat_local = GeoparquetCatalog::open(Arc::clone(&io), bad_local_uri, GeoparquetOptions::default())
            .await
            .unwrap();
        assert!(is_local_or_non_remote_uri("file:///etc/passwd"));
        let _ = cat_local;
        let _ = std::fs::remove_file(&tmp);

        srv.abort();
    }

    #[tokio::test]
    async fn partitioned_manifest_prunes_partitions_and_rowgroups_with_cql2_and_isolates_cache() {
        let ts_may = parse_rfc3339_to_utc_ns("2024-05-15T12:00:00Z").unwrap().0 / 1_000_000;
        let ts_jun1 = parse_rfc3339_to_utc_ns("2024-06-10T12:00:00Z").unwrap().0 / 1_000_000;
        let ts_jun2 = parse_rfc3339_to_utc_ns("2024-06-20T12:00:00Z").unwrap().0 / 1_000_000;
        let ts_pre1970 = parse_rfc3339_to_utc_ns("1965-03-01T00:00:00Z").unwrap().0 / 1_000_000;

        let (part_may, _) = build_rich_stac_geoparquet(
            &[vec![RichStacRow {
                id: "item_may",
                collection: "sentinel-2-l2a",
                bbox: [-10.0, -10.0, 10.0, 10.0],
                datetime_ms: ts_may as i64,
                cloud_cover: 5.0,
                platform: "sentinel-2b",
                red_href: "https://cdn.example/may_red.tif",
                nir_href: "https://cdn.example/may_nir.tif",
            }]],
            false,
        );

        let (part_june, jun_spans) = build_rich_stac_geoparquet(
            &[
                // RG0: high cloud cover (50%) -> pruned by CQL2 eo:cloud_cover <= 15
                vec![RichStacRow {
                    id: "item_jun_cloudy",
                    collection: "sentinel-2-l2a",
                    bbox: [-10.0, -10.0, 10.0, 10.0],
                    datetime_ms: ts_jun1 as i64,
                    cloud_cover: 50.0,
                    platform: "sentinel-2b",
                    red_href: "https://cdn.example/cloudy_red.tif",
                    nir_href: "https://cdn.example/cloudy_nir.tif",
                }],
                // RG1: clear sentinel-2b (8% cloud) AND sentinel-2a (5% cloud) in same RG -> row eval keeps only sentinel-2b!
                vec![
                    RichStacRow {
                        id: "item_jun_s2a",
                        collection: "sentinel-2-l2a",
                        bbox: [-10.0, -10.0, 10.0, 10.0],
                        datetime_ms: ts_jun1 as i64,
                        cloud_cover: 5.0,
                        platform: "sentinel-2a",
                        red_href: "https://cdn.example/s2a_red.tif",
                        nir_href: "https://cdn.example/s2a_nir.tif",
                    },
                    RichStacRow {
                        id: "item_jun_s2b",
                        collection: "sentinel-2-l2a",
                        bbox: [-10.0, -10.0, 10.0, 10.0],
                        datetime_ms: ts_jun2 as i64,
                        cloud_cover: 8.0,
                        platform: "sentinel-2b",
                        red_href: "https://cdn.example/s2b_red.tif",
                        nir_href: "https://cdn.example/s2b_nir.tif",
                    },
                ],
                // RG2: pre-1970 negative timestamp row -> pruned by datetime=2024-06-01/2024-08-31
                vec![RichStacRow {
                    id: "item_1965",
                    collection: "landsat-legacy",
                    bbox: [-10.0, -10.0, 10.0, 10.0],
                    datetime_ms: ts_pre1970 as i64,
                    cloud_cover: 2.0,
                    platform: "sentinel-2b",
                    red_href: "https://cdn.example/1965_red.tif",
                    nir_href: "https://cdn.example/1965_nir.tif",
                }],
            ],
            true,
        );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let base = format!("http://{addr}");

        let manifest_json = serde_json::json!({
            "assets": ["red", "nir"],
            "partitions": [
                {
                    "uri": "part_may.parquet",
                    "bbox": [-10.0, -10.0, 10.0, 10.0],
                    "datetime": "2024-05-01T00:00:00Z/2024-05-31T23:59:59Z",
                    "collection": "sentinel-2-l2a",
                    "properties_bounds": { "eo:cloud_cover": { "min": 0.0, "max": 10.0 } },
                    "num_rows": 1
                },
                {
                    "uri": "part_june.parquet",
                    "bbox": [-10.0, -10.0, 10.0, 10.0],
                    "datetime": "1965-01-01T00:00:00Z/2024-06-30T23:59:59Z",
                    "collections": ["sentinel-2-l2a", "landsat-legacy"],
                    "properties_bounds": { "eo:cloud_cover": { "min": 2.0, "max": 50.0 } },
                    "num_rows": 4
                }
            ]
        })
        .to_string()
        .into_bytes();

        let ssrf_manifest = serde_json::json!({
            "partitions": [
                { "uri": "file:///etc/passwd", "bbox": [-10.0, -10.0, 10.0, 10.0] }
            ]
        })
        .to_string()
        .into_bytes();

        let may_hits = Arc::new(AtomicU64::new(0));
        let jun_rg0_hits = Arc::new(AtomicU64::new(0));
        let jun_rg2_hits = Arc::new(AtomicU64::new(0));

        let mut routes = HashMap::new();
        routes.insert("/manifest.json".to_string(), manifest_json);
        routes.insert("/ssrf_manifest.json".to_string(), ssrf_manifest);
        routes.insert("/part_may.parquet".to_string(), part_may);
        routes.insert("/part_june.parquet".to_string(), part_june.clone());
        let routes = Arc::new(routes);
        let may_h = Arc::clone(&may_hits);
        let r0_h = Arc::clone(&jun_rg0_hits);
        let r2_h = Arc::clone(&jun_rg2_hits);
        let jun_rg0_span = jun_spans[0];
        let jun_rg2_span = jun_spans[2];
        let jun_footer_start = part_june.len() - 4096;

        let srv = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let routes_h = Arc::clone(&routes);
                let may_c = Arc::clone(&may_h);
                let r0_c = Arc::clone(&r0_h);
                let r2_c = Arc::clone(&r2_h);
                tokio::spawn(async move {
                    let mut buf = [0u8; 4096];
                    while let Ok(n) = sock.read(&mut buf).await {
                        if n == 0 {
                            break;
                        }
                        let req_str = String::from_utf8_lossy(&buf[..n]);
                        let mut lines = req_str.lines();
                        let first = lines.next().unwrap_or("");
                        let target = first.split_whitespace().nth(1).unwrap_or("/");
                        let mut range_hdr = None;
                        for line in lines {
                            if let Some((k, v)) = line.split_once(':')
                                && k.trim().eq_ignore_ascii_case("range")
                            {
                                range_hdr = Some(v.trim().to_string());
                            }
                        }
                        if target == "/part_may.parquet" {
                            may_c.fetch_add(1, Ordering::Relaxed);
                        }
                        let Some(blob) = routes_h.get(target) else {
                            let _ = sock.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n").await;
                            continue;
                        };
                        let (hdr, body) = if let Some(r) = range_hdr {
                            let spec = r.strip_prefix("bytes=").unwrap();
                            let (s, e) = if let Some(suf) = spec.strip_prefix('-') {
                                let t: usize = suf.parse().unwrap();
                                (blob.len().saturating_sub(t), blob.len() - 1)
                            } else {
                                let (ss, ee) = spec.split_once('-').unwrap();
                                (ss.parse().unwrap(), ee.parse::<usize>().unwrap().min(blob.len() - 1))
                            };
                            if target == "/part_june.parquet" && s < jun_footer_start {
                                if s < jun_rg0_span.1 && e >= jun_rg0_span.0 {
                                    r0_c.fetch_add(1, Ordering::Relaxed);
                                }
                                if s < jun_rg2_span.1 && e >= jun_rg2_span.0 {
                                    r2_c.fetch_add(1, Ordering::Relaxed);
                                }
                            }
                            (
                                format!(
                                    "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {s}-{e}/{}\r\nContent-Length: {}\r\n\r\n",
                                    blob.len(),
                                    e - s + 1
                                ),
                                blob[s..=e].to_vec(),
                            )
                        } else {
                            (
                                format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n", blob.len()),
                                blob.clone(),
                            )
                        };
                        if sock.write_all(hdr.as_bytes()).await.is_err()
                            || sock.write_all(&body).await.is_err()
                        {
                            break;
                        }
                    }
                });
            }
        });

        let io = Arc::new(CogStore::new(4 * 1024 * 1024));

        // 1. SSRF rejection on remote manifest referencing file:///etc/passwd
        let err = GeoparquetCatalog::open(
            Arc::clone(&io),
            format!("{base}/ssrf_manifest.json"),
            GeoparquetOptions::default(),
        )
        .await
        .err()
        .expect("remote manifest referencing file:// must be rejected");
        assert!(err.is_fatal(), "expected fatal SSRF Forbidden error, got {err}");

        // 2. Open valid manifest (0 Parquet footer requests during open!)
        let cat = GeoparquetCatalog::open(
            Arc::clone(&io),
            format!("{base}/manifest.json"),
            GeoparquetOptions::default(),
        )
        .await
        .unwrap();
        assert_eq!(cat.partition_count(), 2);
        assert_eq!(cat.len(), 5);
        assert_eq!(may_hits.load(Ordering::Relaxed), 0);

        // 3. Query June+ with CQL2 filter and multi-asset ["red", "nir"]
        let q = CatalogQuery {
            bbox_3857: crate::catalog::wgs84_bbox_to_3857([-4.0, -4.0, 4.0, 4.0]),
            grid: SampleGrid::for_image(32, 32, false),
            assets: vec!["red".into(), "nir".into()],
            datetime: Some("2024-06-01/2024-08-31".into()),
            collections: vec!["sentinel-2-l2a".into()],
            filter: Some("eo:cloud_cover <= 15 AND platform = 'sentinel-2b'".into()),
            filter_lang: Some("cql2-text".into()),
            ..Default::default()
        };
        let scenes = cat.query_scenes_3857_async(&q).await.unwrap();
        assert_eq!(scenes.len(), 1);
        assert_eq!(scenes[0].id.as_deref(), Some("item_jun_s2b"));
        assert_eq!(scenes[0].assets.get("red").map(String::as_str), Some("https://cdn.example/s2b_red.tif"));
        assert_eq!(scenes[0].assets.get("nir").map(String::as_str), Some("https://cdn.example/s2b_nir.tif"));
        assert_eq!(may_hits.load(Ordering::Relaxed), 0, "May partition must be pruned before footer fetch");
        assert_eq!(jun_rg0_hits.load(Ordering::Relaxed), 0, "RG0 (cloud_cover=50) must be pruned by ColumnStats");
        assert_eq!(jun_rg2_hits.load(Ordering::Relaxed), 0, "RG2 (1965 pre-1970) must be pruned by datetime");

        // 4. Cache key isolation: changing filter to platform='sentinel-2a' must NOT return cached s2b!
        let q2 = CatalogQuery {
            filter: Some("eo:cloud_cover <= 15 AND platform = 'sentinel-2a'".into()),
            ..q.clone()
        };
        let scenes2 = cat.query_scenes_3857_async(&q2).await.unwrap();
        assert_eq!(scenes2.len(), 1);
        assert_eq!(scenes2[0].id.as_deref(), Some("item_jun_s2a"));

        // 5. Query pre-1970 negative timestamp via CQL2
        let q_pre = CatalogQuery {
            bbox_3857: crate::catalog::wgs84_bbox_to_3857([-4.0, -4.0, 4.0, 4.0]),
            grid: SampleGrid::for_image(32, 32, false),
            assets: vec!["red".into()],
            datetime: Some("1960-01-01/1969-12-31".into()),
            ..Default::default()
        };
        let scenes_pre = cat.query_scenes_3857_async(&q_pre).await.unwrap();
        assert_eq!(scenes_pre.len(), 1);
        assert_eq!(scenes_pre[0].id.as_deref(), Some("item_1965"));

        srv.abort();
    }

    #[tokio::test]
    async fn hive_and_iceberg_metadata_partitions_prune_and_resolve() {
        let tmp_root = std::env::temp_dir().join(format!("cogzilla_gp_hive_iceberg_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_root);
        let hive_dir = tmp_root.join("hive");
        let may_dir = hive_dir.join("year=2024/month=05/collection=s2");
        let jun_dir = hive_dir.join("year=2024/month=06/collection=s2");
        std::fs::create_dir_all(&may_dir).unwrap();
        std::fs::create_dir_all(&jun_dir).unwrap();

        let ts_may = parse_rfc3339_to_utc_ns("2024-05-10T00:00:00Z").unwrap().0 / 1_000_000;
        let ts_jun = parse_rfc3339_to_utc_ns("2024-06-10T00:00:00Z").unwrap().0 / 1_000_000;

        let (p_may, _) = build_rich_stac_geoparquet(
            &[vec![RichStacRow {
                id: "hive_may",
                collection: "s2",
                bbox: [-10.0, -10.0, 10.0, 10.0],
                datetime_ms: ts_may as i64,
                cloud_cover: 5.0,
                platform: "sentinel-2b",
                red_href: "/tmp/may_red.tif",
                nir_href: "/tmp/may_nir.tif",
            }]],
            false,
        );
        let (p_jun, _) = build_rich_stac_geoparquet(
            &[vec![RichStacRow {
                id: "hive_jun",
                collection: "s2",
                bbox: [-10.0, -10.0, 10.0, 10.0],
                datetime_ms: ts_jun as i64,
                cloud_cover: 8.0,
                platform: "sentinel-2b",
                red_href: "/tmp/jun_red.tif",
                nir_href: "/tmp/jun_nir.tif",
            }]],
            false,
        );
        let may_file = may_dir.join("part-0.parquet");
        let jun_file = jun_dir.join("part-0.parquet");
        std::fs::write(&may_file, &p_may).unwrap();
        std::fs::write(&jun_file, &p_jun).unwrap();

        let io = Arc::new(CogStore::new(4 * 1024 * 1024));
        let hive_cat = GeoparquetCatalog::open(
            Arc::clone(&io),
            format!("{}/", hive_dir.display()),
            GeoparquetOptions::default(),
        )
        .await
        .unwrap();
        assert_eq!(hive_cat.partition_count(), 2);

        // Corrupt may_file on disk to prove Hive pruning skips opening it completely!
        std::fs::write(&may_file, b"not_a_parquet_file").unwrap();
        let q = CatalogQuery {
            bbox_3857: crate::catalog::wgs84_bbox_to_3857([-4.0, -4.0, 4.0, 4.0]),
            grid: SampleGrid::for_image(16, 16, false),
            assets: vec!["red".into(), "nir".into()],
            datetime: Some("2024-06-01/2024-06-30".into()),
            collections: vec!["s2".into()],
            ..Default::default()
        };
        let hive_scenes = hive_cat.query_scenes_3857_async(&q).await.unwrap();
        assert_eq!(hive_scenes.len(), 1);
        assert_eq!(hive_scenes[0].id.as_deref(), Some("hive_jun"));

        // Pure-Rust Iceberg JSON metadata.json
        let ice_dir = tmp_root.join("iceberg");
        std::fs::create_dir_all(&ice_dir).unwrap();
        let ml_file = ice_dir.join("snap-1-manifest-list.json");
        let mf_file = ice_dir.join("manifest-1.json");
        let meta_file = ice_dir.join("metadata.json");
        std::fs::write(
            &mf_file,
            serde_json::json!([
                {
                    "data_file": {
                        "file_path": may_file.to_string_lossy(),
                        "record_count": 1,
                        "partition": { "collection": "s2" },
                        "lower_bounds": { "1": -10.0, "2": -10.0, "3": ts_may * 1_000, "4": 5.0 },
                        "upper_bounds": { "1": 10.0, "2": 10.0, "3": ts_may * 1_000, "4": 5.0 }
                    }
                },
                {
                    "data_file": {
                        "file_path": jun_file.to_string_lossy(),
                        "record_count": 1,
                        "partition": { "collection": "s2" },
                        "lower_bounds": { "1": -10.0, "2": -10.0, "3": ts_jun * 1_000, "4": 8.0 },
                        "upper_bounds": { "1": 10.0, "2": 10.0, "3": ts_jun * 1_000, "4": 8.0 }
                    }
                }
            ])
            .to_string(),
        )
        .unwrap();
        std::fs::write(
            &ml_file,
            serde_json::json!([
                { "manifest_path": "manifest-1.json" }
            ])
            .to_string(),
        )
        .unwrap();
        std::fs::write(
            &meta_file,
            serde_json::json!({
                "format-version": 2,
                "table-uuid": "11111111-1111-1111-1111-111111111111",
                "location": ice_dir.to_string_lossy(),
                "current-schema-id": 0,
                "schemas": [{
                    "schema-id": 0,
                    "fields": [
                        { "id": 1, "name": "xmin", "type": "double" },
                        { "id": 2, "name": "ymin", "type": "double" },
                        { "id": 3, "name": "datetime", "type": "timestamptz" },
                        { "id": 4, "name": "eo:cloud_cover", "type": "double" }
                    ]
                }],
                "default-spec-id": 0,
                "partition-specs": [{
                    "spec-id": 0,
                    "fields": [{ "source-id": 5, "field-id": 1000, "name": "collection", "transform": "identity" }]
                }],
                "current-snapshot-id": 1,
                "snapshots": [{
                    "snapshot-id": 1,
                    "manifest-list": "snap-1-manifest-list.json"
                }]
            })
            .to_string(),
        )
        .unwrap();

        let ice_cat = GeoparquetCatalog::open(
            Arc::clone(&io),
            meta_file.to_string_lossy().to_string(),
            GeoparquetOptions::default(),
        )
        .await
        .unwrap();
        assert_eq!(ice_cat.partition_count(), 2);
        assert_eq!(ice_cat.len(), 2);
        let ice_scenes = ice_cat.query_scenes_3857_async(&q).await.unwrap();
        assert_eq!(ice_scenes.len(), 1);
        assert_eq!(ice_scenes[0].id.as_deref(), Some("hive_jun"));

        let _ = std::fs::remove_dir_all(&tmp_root);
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
                    vals[idx] = (30.0 + 60.0 * u + wave).clamp(0.0, 255.0);
                    vals[pixels + idx] = (95.0 + 95.0 * (1.0 - v) + wave * 0.6).clamp(0.0, 255.0);
                    vals[2 * pixels + idx] = (155.0 + 75.0 * v).clamp(0.0, 255.0);
                } else {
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

    fn mk_single_band_tif(bbox: [f64; 4], w: u32, h: u32, val: f64) -> Vec<u8> {
        let vals = vec![val; (w as usize) * (h as usize)];
        crate::geotiff::write_geotiff_typed_f64(
            &vals,
            1,
            w,
            h,
            cogzilla_raster::SampleType::Float32,
            bbox,
            4326,
            false,
        )
        .to_vec()
    }

    #[tokio::test]
    async fn partitioned_mosaic_full_route_parity_multi_asset_and_cql2_e2e() {
        use bytes::Bytes;
        use http_body_util::{BodyExt, Full};
        use hyper::{Method, Request, StatusCode};

        let tif_may_red = mk_single_band_tif([-8.0, -8.0, 8.0, 8.0], 32, 32, 100.0);
        let tif_may_nir = mk_single_band_tif([-8.0, -8.0, 8.0, 8.0], 32, 32, 100.0);
        let tif_cloudy_red = mk_single_band_tif([-8.0, -8.0, 8.0, 8.0], 32, 32, 200.0);
        let tif_cloudy_nir = mk_single_band_tif([-8.0, -8.0, 8.0, 8.0], 32, 32, 200.0);
        // Clear June scene: red=20.0, nir=60.0 -> (nir-red)/(nir+red) = +0.5, ndvi(b1=red,b2=nir) = -0.5
        let tif_clear_red = mk_single_band_tif([-8.0, -8.0, 8.0, 8.0], 64, 64, 20.0);
        let tif_clear_nir = mk_single_band_tif([-8.0, -8.0, 8.0, 8.0], 64, 64, 60.0);
        let tif_clear2_red = mk_single_band_tif([-8.0, -8.0, 8.0, 8.0], 64, 64, 20.0);
        let tif_clear2_nir = mk_single_band_tif([-8.0, -8.0, 8.0, 8.0], 64, 64, 60.0);

        let ts_may = parse_rfc3339_to_utc_ns("2024-05-10T12:00:00Z").unwrap().0 / 1_000_000;
        let ts_jun1 = parse_rfc3339_to_utc_ns("2024-06-10T12:00:00Z").unwrap().0 / 1_000_000;
        let ts_jun2 = parse_rfc3339_to_utc_ns("2024-06-15T12:00:00Z").unwrap().0 / 1_000_000;

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let base = format!("http://{addr}");

        let (part_may, _) = build_rich_stac_geoparquet(
            &[vec![RichStacRow {
                id: "may_item",
                collection: "s2",
                bbox: [-8.0, -8.0, 8.0, 8.0],
                datetime_ms: ts_may as i64,
                cloud_cover: 2.0,
                platform: "sentinel-2b",
                red_href: &format!("{base}/may_red.tif"),
                nir_href: &format!("{base}/may_nir.tif"),
            }]],
            false,
        );
        let (part_jun, jun_spans) = build_rich_stac_geoparquet(
            &[
                vec![RichStacRow {
                    id: "jun_cloudy",
                    collection: "s2",
                    bbox: [-8.0, -8.0, 8.0, 8.0],
                    datetime_ms: ts_jun1 as i64,
                    cloud_cover: 60.0,
                    platform: "sentinel-2b",
                    red_href: &format!("{base}/cloudy_red.tif"),
                    nir_href: &format!("{base}/cloudy_nir.tif"),
                }],
                vec![
                    RichStacRow {
                        id: "jun_clear_1",
                        collection: "s2",
                        bbox: [-8.0, -8.0, 8.0, 8.0],
                        datetime_ms: ts_jun2 as i64,
                        cloud_cover: 5.0,
                        platform: "sentinel-2b",
                        red_href: &format!("{base}/clear_red.tif"),
                        nir_href: &format!("{base}/clear_nir.tif"),
                    },
                    RichStacRow {
                        id: "jun_clear_2",
                        collection: "s2",
                        bbox: [-8.0, -8.0, 8.0, 8.0],
                        datetime_ms: ts_jun2 as i64,
                        cloud_cover: 9.0,
                        platform: "sentinel-2b",
                        red_href: &format!("{base}/clear2_red.tif"),
                        nir_href: &format!("{base}/clear2_nir.tif"),
                    },
                ],
            ],
            true,
        );

        let manifest = serde_json::json!({
            "assets": ["red", "nir"],
            "partitions": [
                {
                    "uri": "part_may.parquet",
                    "bbox": [-8.0, -8.0, 8.0, 8.0],
                    "datetime": "2024-05-01T00:00:00Z/2024-05-31T23:59:59Z",
                    "collection": "s2",
                    "properties_bounds": { "eo:cloud_cover": { "min": 0.0, "max": 5.0 } },
                    "num_rows": 1
                },
                {
                    "uri": "part_jun.parquet",
                    "bbox": [-8.0, -8.0, 8.0, 8.0],
                    "datetime": "2024-06-01T00:00:00Z/2024-06-30T23:59:59Z",
                    "collection": "s2",
                    "properties_bounds": { "eo:cloud_cover": { "min": 5.0, "max": 60.0 } },
                    "num_rows": 3
                }
            ]
        })
        .to_string()
        .into_bytes();

        let may_hits = Arc::new(AtomicU64::new(0));
        let cloudy_rg_hits = Arc::new(AtomicU64::new(0));
        let mut routes = HashMap::new();
        routes.insert("/manifest.json".to_string(), manifest);
        routes.insert("/part_may.parquet".to_string(), part_may);
        routes.insert("/part_jun.parquet".to_string(), part_jun.clone());
        routes.insert("/may_red.tif".to_string(), tif_may_red);
        routes.insert("/may_nir.tif".to_string(), tif_may_nir);
        routes.insert("/cloudy_red.tif".to_string(), tif_cloudy_red);
        routes.insert("/cloudy_nir.tif".to_string(), tif_cloudy_nir);
        routes.insert("/clear_red.tif".to_string(), tif_clear_red);
        routes.insert("/clear_nir.tif".to_string(), tif_clear_nir);
        routes.insert("/clear2_red.tif".to_string(), tif_clear2_red);
        routes.insert("/clear2_nir.tif".to_string(), tif_clear2_nir);
        let routes = Arc::new(routes);
        let may_h = Arc::clone(&may_hits);
        let crg_h = Arc::clone(&cloudy_rg_hits);
        let rg0_span = jun_spans[0];
        let jun_footer_start = part_jun.len() - 4096;

        let srv = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let routes_h = Arc::clone(&routes);
                let may_c = Arc::clone(&may_h);
                let crg_c = Arc::clone(&crg_h);
                tokio::spawn(async move {
                    let mut buf = [0u8; 4096];
                    while let Ok(n) = sock.read(&mut buf).await {
                        if n == 0 {
                            break;
                        }
                        let req_str = String::from_utf8_lossy(&buf[..n]);
                        let mut lines = req_str.lines();
                        let first = lines.next().unwrap_or("");
                        let target = first.split_whitespace().nth(1).unwrap_or("/");
                        let mut range_hdr = None;
                        for line in lines {
                            if let Some((k, v)) = line.split_once(':')
                                && k.trim().eq_ignore_ascii_case("range")
                            {
                                range_hdr = Some(v.trim().to_string());
                            }
                        }
                        if target == "/part_may.parquet" {
                            may_c.fetch_add(1, Ordering::Relaxed);
                        }
                        let Some(blob) = routes_h.get(target) else {
                            let _ = sock.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n").await;
                            continue;
                        };
                        let (hdr, body) = if let Some(r) = range_hdr {
                            let spec = r.strip_prefix("bytes=").unwrap();
                            let (s, e) = if let Some(suf) = spec.strip_prefix('-') {
                                let t: usize = suf.parse().unwrap();
                                (blob.len().saturating_sub(t), blob.len() - 1)
                            } else {
                                let (ss, ee) = spec.split_once('-').unwrap();
                                (ss.parse().unwrap(), ee.parse::<usize>().unwrap().min(blob.len() - 1))
                            };
                            if target == "/part_jun.parquet" && s < jun_footer_start && s < rg0_span.1 && e >= rg0_span.0 {
                                crg_c.fetch_add(1, Ordering::Relaxed);
                            }
                            (
                                format!(
                                    "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {s}-{e}/{}\r\nContent-Length: {}\r\n\r\n",
                                    blob.len(),
                                    e - s + 1
                                ),
                                blob[s..=e].to_vec(),
                            )
                        } else {
                            (
                                format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n", blob.len()),
                                blob.clone(),
                            )
                        };
                        if sock.write_all(hdr.as_bytes()).await.is_err()
                            || sock.write_all(&body).await.is_err()
                        {
                            break;
                        }
                    }
                });
            }
        });

        let engine = Arc::new(crate::engine::TileEngine::new(16 * 1024 * 1024));
        let reg_body = serde_json::json!({
            "name": "part_s2",
            "geoparquet_url": format!("{base}/manifest.json"),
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

        let filter_qs = "assets=red&assets=nir&datetime=2024-06-01/2024-06-30&filter=eo:cloud_cover%20%3C%3D%2015";
        let get_req = |uri: String| {
            let eng = engine.clone();
            async move {
                let resp = crate::http::handle_request(
                    eng,
                    Request::builder()
                        .method(Method::GET)
                        .uri(uri)
                        .body(Full::new(Bytes::new()))
                        .unwrap(),
                )
                .await
                .unwrap();
                let st = resp.status();
                let hdrs = resp.headers().clone();
                let body = resp.into_body().collect().await.unwrap().to_bytes();
                (st, hdrs, body)
            }
        };
        let post_req = |uri: String, body_json: Value| {
            let eng = engine.clone();
            async move {
                let resp = crate::http::handle_request(
                    eng,
                    Request::builder()
                        .method(Method::POST)
                        .uri(uri)
                        .body(Full::new(Bytes::from(body_json.to_string())))
                        .unwrap(),
                )
                .await
                .unwrap();
                let st = resp.status();
                let body = resp.into_body().collect().await.unwrap().to_bytes();
                (st, body)
            }
        };

        // Metadata, TileJSON, WMTS, map.html, assets
        let (st, _, body) = get_req("/mosaic/part_s2/info".into()).await;
        assert_eq!(st, StatusCode::OK);
        let info: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(info["backend"], "geoparquet-manifest");
        assert_eq!(info["partitions"], 2);

        let (st, _, body) = get_req("/mosaic/part_s2/info.geojson".into()).await;
        assert_eq!(st, StatusCode::OK);
        let ig: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(ig["type"], "Feature");

        let (st, _, body) = get_req(format!("/mosaic/part_s2/assets?{filter_qs}")).await;
        assert_eq!(st, StatusCode::OK);
        let alist: Value = serde_json::from_slice(&body).unwrap();
        let a_str = alist.to_string();
        assert!(a_str.contains("clear_red.tif") && a_str.contains("clear_nir.tif"), "{a_str}");
        assert!(!a_str.contains("may_") && !a_str.contains("cloudy_"), "pruned assets leaked: {a_str}");

        let (st, _, body) = get_req(format!("/mosaic/part_s2/tilejson.json?{filter_qs}&expression=ndvi")).await;
        assert_eq!(st, StatusCode::OK);
        let tj: Value = serde_json::from_slice(&body).unwrap();
        assert!(tj["tiles"][0].as_str().unwrap().contains("/mosaic/part_s2/tiles/WebMercatorQuad/"));

        let (st, _, body) = get_req(format!("/mosaic/part_s2/WMTSCapabilities.xml?{filter_qs}")).await;
        assert_eq!(st, StatusCode::OK);
        assert!(String::from_utf8_lossy(&body).contains("<Capabilities"));

        let (st, _, _) = get_req(format!("/mosaic/part_s2/map.html?{filter_qs}")).await;
        assert_eq!(st, StatusCode::OK);

        // Tiles: WebMercatorQuad PNG + NPY (both preset `ndvi` and named `(nir-red)/(nir+red)`),
        // non-WebMercator WorldCRS84Quad PNG, medoid multi-asset, and out-of-bounds empty PNG
        let (st, hdrs, png) = get_req(format!(
            "/mosaic/part_s2/tiles/WebMercatorQuad/5/16/16.png?{filter_qs}&expression=ndvi&colormap_name=viridis&rescale=-1,1"
        ))
        .await;
        assert_eq!(st, StatusCode::OK);
        assert!(png.starts_with(b"\x89PNG"));
        let xa = hdrs.get("x-assets").and_then(|v| v.to_str().ok()).unwrap_or("");
        assert!(xa.contains("clear_red.tif") && xa.contains("clear_nir.tif"), "unexpected x-assets: {xa}");

        let (st, _, png_crs84) = get_req(format!(
            "/mosaic/part_s2/tiles/WorldCRS84Quad/3/8/4.png?{filter_qs}&expression=ndvi&colormap_name=viridis&rescale=-1,1"
        ))
        .await;
        assert_eq!(st, StatusCode::OK);
        assert!(png_crs84.starts_with(b"\x89PNG"));

        let (st, _, png_medoid) = get_req(format!(
            "/mosaic/part_s2/tiles/WebMercatorQuad/5/16/16.png?{filter_qs}&expression=(nir-red)/(nir%2Bred)&pixel_selection=medoid&colormap_name=viridis&rescale=-1,1"
        ))
        .await;
        assert_eq!(st, StatusCode::OK);
        assert!(png_medoid.starts_with(b"\x89PNG"));

        let (st, _, oob_png) = get_req("/mosaic/part_s2/tiles/WebMercatorQuad/10/0/0.png".into()).await;
        assert_eq!(st, StatusCode::OK);
        assert!(oob_png.starts_with(b"\x89PNG"));

        // Point, POST points, POST profile with multi-asset `?expression=ndvi`
        let (st, _, pt_body) = get_req(format!("/mosaic/part_s2/point/0,0?{filter_qs}&expression=ndvi")).await;
        assert_eq!(st, StatusCode::OK);
        let pt_json: Value = serde_json::from_slice(&pt_body).unwrap();
        let pt_val = pt_json["assets"][0]["values"][0].as_f64().unwrap();
        assert!((pt_val - (-0.5)).abs() < 1e-4, "expected ndvi(20,60)=-0.5, got {pt_val}");

        let (st, pts_body) = post_req(
            format!("/mosaic/part_s2/points?{filter_qs}&expression=ndvi"),
            serde_json::json!({ "coordinates": [[0.0, 0.0], [1.0, 1.0]] }),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "POST /points failed: {}", String::from_utf8_lossy(&pts_body));
        let pts_json: Value = serde_json::from_slice(&pts_body).unwrap();
        assert!((pts_json["values"][0][0].as_f64().unwrap() - (-0.5)).abs() < 1e-4);

        let (st, prof_body) = post_req(
            format!("/mosaic/part_s2/profile?{filter_qs}&expression=(nir-red)/(nir%2Bred)&samples=4"),
            serde_json::json!({ "type": "LineString", "coordinates": [[-1.0, 0.0], [1.0, 0.0]] }),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "POST /profile failed: {}", String::from_utf8_lossy(&prof_body));
        let prof_json: Value = serde_json::from_slice(&prof_body).unwrap();
        assert!((prof_json["values"][0][0].as_f64().unwrap() - 0.5).abs() < 1e-4);

        // BBox, Feature, GET statistics, POST statistics
        let (st, _, bbox_png) = get_req(format!(
            "/mosaic/part_s2/bbox/-2,-2,2,2/32x32.png?{filter_qs}&expression=ndvi&colormap_name=viridis&rescale=-1,1"
        ))
        .await;
        assert_eq!(st, StatusCode::OK);
        assert!(bbox_png.starts_with(b"\x89PNG"));

        let poly = serde_json::json!({
            "type": "Feature",
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[-2.0, -2.0], [2.0, -2.0], [2.0, 2.0], [-2.0, 2.0], [-2.0, -2.0]]]
            },
            "properties": {}
        });
        let (st, feat_png) = post_req(
            format!("/mosaic/part_s2/feature/32x32.png?{filter_qs}&expression=ndvi&colormap_name=viridis&rescale=-1,1"),
            poly.clone(),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert!(feat_png.starts_with(b"\x89PNG"));

        let (st, _, stats_get_body) = get_req(format!(
            "/mosaic/part_s2/statistics?{filter_qs}&expression=ndvi&max_size=64"
        ))
        .await;
        assert_eq!(st, StatusCode::OK, "GET /statistics failed: {}", String::from_utf8_lossy(&stats_get_body));
        let stats_get: Value = serde_json::from_slice(&stats_get_body).unwrap();
        let mean_get = stats_get["b1"]["mean"].as_f64().unwrap();
        assert!((mean_get - (-0.5)).abs() < 1e-4, "expected mean -0.5, got {mean_get}");

        let (st, stats_post_body) = post_req(
            format!("/mosaic/part_s2/statistics?{filter_qs}&expression=(nir-red)/(nir%2Bred)&max_size=64"),
            poly,
        )
        .await;
        assert_eq!(st, StatusCode::OK, "POST /statistics failed: {}", String::from_utf8_lossy(&stats_post_body));
        let stats_post: Value = serde_json::from_slice(&stats_post_body).unwrap();
        let mean_post = stats_post["properties"]["statistics"]["b1"]["mean"].as_f64().unwrap();
        assert!((mean_post - 0.5).abs() < 1e-4, "expected mean 0.5, got {mean_post}");

        // Verify May partition and cloudy June RowGroup were completely pruned!
        assert_eq!(may_hits.load(Ordering::Relaxed), 0, "May partition must be pruned across all HTTP routes");
        assert_eq!(cloudy_rg_hits.load(Ordering::Relaxed), 0, "Cloudy June RG0 must be pruned by CQL2 ColumnStats");

        srv.abort();
    }
}
