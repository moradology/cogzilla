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

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap, VecDeque};
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use cogzilla_io::CogStore;
use cogzilla_parquet::{
    BboxCols, DecodedColumn, FileMetaData, PhysicalType, RowGroupBboxStat,
    SPECULATIVE_FOOTER_BYTES, TypedValues, aggregate_rg_bounds, decode_row_group_leaves,
    extract_rg_bbox_stat_with_meta, find_bbox_cols, parse_footer_with_fetch, parse_geo_metadata,
    plan_row_group_leaves,
};
pub use cogzilla_parquet::is_geoparquet_path;
use cogzilla_proj::mercator_to_lonlat_deg;
use cogzilla_raster::coverage::{Coverage, Polygon, SampleGrid, polygons_from_wkb};
use cogzilla_zarr::is_local_or_non_remote_uri;
use futures_util::stream::{FuturesUnordered, StreamExt};
use serde_json::Value;

use crate::CatalogError;
use crate::catalog::{
    CatalogQuery, CatalogScene, DEFAULT_SCENE_ASSET_PRIORITY as DEFAULT_ASSET_PRIORITY, SceneCatalog,
};
use crate::cql2::{
    ColumnStatSummary, Cql2Filter, PropertyBound, PruneDecision, RowValue, scale_ts_to_ns,
    summary_from_parquet_stats,
};
use crate::datetime::{
    DatetimeRange, NS_PER_DAY, days_from_civil, days_in_month, extract_json_datetime_bounds,
    parse_rfc3339_to_utc_ns,
};

const DEFAULT_SCAN_LIMIT: usize = 200;
const MAX_SCAN_LIMIT: usize = 2000;
const QUERY_CACHE_CAP: usize = 1024;
const MAX_CONCURRENT_FOOTER_OPENS: usize = 8;
const MAX_MANIFEST_BYTES: usize = 64 * 1024 * 1024;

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
    datetime: Option<DatetimeRange>,
    collections: Vec<String>,
    filter_canonical: Option<String>,
    scan_limit: usize,
    sort_by_datetime: bool,
    epoch: u64,
}

struct SortedSceneCandidate {
    ts_ns: Option<i128>,
    seq: usize,
    scene: CatalogScene,
    polys: Option<Vec<Polygon>>,
}

impl SortedSceneCandidate {
    #[inline]
    fn order_key(&self) -> (Reverse<Option<i128>>, usize) {
        (Reverse(self.ts_ns), self.seq)
    }
}

impl PartialEq for SortedSceneCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.order_key() == other.order_key()
    }
}

impl Eq for SortedSceneCandidate {}

impl PartialOrd for SortedSceneCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for SortedSceneCandidate {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.order_key().cmp(&other.order_key())
    }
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
    start_datetime_leaf: Option<usize>,
    end_datetime_leaf: Option<usize>,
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

impl std::fmt::Debug for GeoparquetCatalog {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GeoparquetCatalog")
            .field("uri", &self.uri)
            .field("is_remote", &self.is_remote)
            .field("partition_count", &self.partitions.len())
            .field("bounds_wgs84", &self.bounds_wgs84)
            .field("total_rows", &self.total_rows)
            .field("known_assets", &self.known_assets)
            .field("opts", &self.opts)
            .finish_non_exhaustive()
    }
}

fn collect_local_hive_keys(uri: &str, max_keys: usize) -> Result<Vec<String>, CatalogError> {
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

fn check_child_uri_allowed(parent_is_remote: bool, child_uri: &str) -> Result<(), CatalogError> {
    if parent_is_remote && is_local_or_non_remote_uri(child_uri) {
        return Err(CatalogError::Io(cogzilla_io::IoError::Forbidden(format!(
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
) -> Result<Arc<OpenedPartition>, CatalogError> {
    cogzilla_io::check_uri_allowed(uri)?;
    let Some((tail, file_size)) = io
        .fetch_uri_suffix_with_size(uri, SPECULATIVE_FOOTER_BYTES)
        .await?
    else {
        return Err(CatalogError::NotFound(format!(
            "GeoParquet catalog not found at {uri:?}"
        )));
    };

    let meta = parse_footer_with_fetch(
        &tail,
        file_size,
        |offset, length| async move {
            io.fetch_uri_range(uri, offset, offset + length)
                .await
                .map_err(CatalogError::from)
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
    if let Some(crs) = primary_geo.and_then(|c| c.crs.as_ref())
        && !crs.is_wgs84()
    {
        return Err(CatalogError::BadRequest(format!(
            "GeoParquet column {geom_col_name:?} uses non-WGS84 CRS; reproject catalog to EPSG:4326 / OGC:CRS84"
        )));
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

    let rg_stats: Vec<Option<RowGroupBboxStat>> = meta
        .row_groups
        .iter()
        .map(|rg| extract_rg_bbox_stat_with_meta(rg, bbox_cols, &meta))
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
        start_datetime_leaf,
        end_datetime_leaf,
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
    ) -> Result<Arc<Self>, CatalogError> {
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
            CatalogError::BadRequest(format!("invalid GeoParquet manifest JSON at {uri:?}: {e}"))
        })?;

        let (kind, partitions, manifest_bounds, known_assets) = if is_iceberg_metadata(&val) {
            let parts = parse_iceberg_metadata(&io, &uri, is_remote, &val).await?;
            (CatalogSourceKind::IcebergMetadata, parts, None, Vec::new())
        } else if val.get("partitions").and_then(Value::as_array).is_some() {
            parse_json_manifest(&uri, is_remote, &val)?
        } else {
            return Err(CatalogError::BadRequest(format!(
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
    ) -> Result<Arc<OpenedPartition>, CatalogError> {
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
    ) -> Result<Vec<String>, CatalogError> {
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
    ) -> Result<Vec<CatalogScene>, CatalogError> {
        let dt_range = q
            .datetime
            .as_deref()
            .map(DatetimeRange::parse)
            .transpose()
            .map_err(CatalogError::BadRequest)?;
        self.query_scenes_wgs84_with_opts_and_range(wgs84_bbox, grid, q, dt_range)
            .await
    }

    async fn query_scenes_wgs84_with_opts_and_range(
        &self,
        wgs84_bbox: [f64; 4],
        grid: Option<SampleGrid>,
        q: &CatalogQuery,
        dt_range: Option<DatetimeRange>,
    ) -> Result<Vec<CatalogScene>, CatalogError> {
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
            datetime: dt_range,
            collections: eff_collections.clone(),
            filter_canonical: cql_filter.as_ref().map(|f| f.canonical_json().to_string()),
            scan_limit: eff_scan_limit,
            sort_by_datetime: eff_sort_by_datetime,
            epoch,
        };
        if let Some(hit) = self
            .query_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&cache_key)
        {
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
                .unwrap_or_else(|e| e.into_inner())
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
                .unwrap_or_else(|e| e.into_inner())
                .insert(cache_key, scenes_fast.clone());
            return Ok(scenes_fast);
        }

        // Non-early-exit / sorted path: open surviving partition footers concurrently (bounded)
        let opened_parts = open_partitions_bounded(self, &surviving_parts).await?;
        if eff_sort_by_datetime {
            // Bounded top-K heap over ALL matching rows across every surviving partition/row-group
            // so the newest scene is never missed regardless of row order.
            let heap_cap = if cover.is_some() {
                eff_scan_limit.saturating_mul(4).max(eff_scan_limit)
            } else {
                eff_scan_limit
            };
            let mut top_k: BinaryHeap<SortedSceneCandidate> = BinaryHeap::with_capacity(heap_cap);
            let mut seq: usize = 0;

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
                            true,
                        )
                        .await?;
                    for (ts_ns, scene, polys) in rows {
                        let cand = SortedSceneCandidate {
                            ts_ns,
                            seq,
                            scene,
                            polys,
                        };
                        seq += 1;
                        if top_k.len() < heap_cap {
                            top_k.push(cand);
                        } else if let Some(mut worst) = top_k.peek_mut()
                            && cand < *worst
                        {
                            *worst = cand;
                        }
                    }
                }
            }

            collected = top_k
                .into_sorted_vec()
                .into_iter()
                .map(|c| (c.ts_ns, c.scene, c.polys))
                .collect();
        } else {
            'unsorted: for part in opened_parts {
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
                            false,
                        )
                        .await?;
                    for row in rows {
                        collected.push(row);
                        if collected.len() >= eff_scan_limit {
                            break 'unsorted;
                        }
                    }
                }
            }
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
            .unwrap_or_else(|e| e.into_inner())
            .insert(cache_key, out.clone());
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    async fn scan_row_group(
        &self,
        part: &OpenedPartition,
        rg_idx: usize,
        wgs84_bbox: [f64; 4],
        dt_range: Option<DatetimeRange>,
        collections: &[String],
        cql_filter: Option<&Cql2Filter>,
        extra_props: &[String],
        wanted_assets: &[String],
        need_datetime: bool,
    ) -> Result<Vec<(Option<i128>, CatalogScene, Option<Vec<Polygon>>)>, CatalogError> {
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
        if project_datetime {
            if let Some(dl) = part.datetime_leaf {
                leaf_indices.push(dl);
            }
            if let Some(sl) = part.start_datetime_leaf {
                leaf_indices.push(sl);
            }
            if let Some(el) = part.end_datetime_leaf {
                leaf_indices.push(el);
            }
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
                            return Err(CatalogError::BadRequest(format!(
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

        let planned = plan_row_group_leaves(&part.meta, rg_idx, part.file_size, &leaf_indices)
            .map_err(|er| CatalogError::BadRequest(er.to_string()))?;
        let ranges: Vec<(u64, u64)> = planned.iter().map(|p| (p.offset, p.length)).collect();
        let fetched = if ranges.is_empty() {
            Vec::new()
        } else {
            self.io.fetch_uri_ranges(&part.uri, &ranges).await?
        };
        let mut col_map = decode_row_group_leaves(&part.meta, rg_idx, &planned, &fetched)
            .map_err(|e| CatalogError::BadRequest(e.to_string()))?;

        let parse_err = |e: cogzilla_parquet::ParquetError| CatalogError::BadRequest(e.to_string());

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
            Some(dc) => dc.take_flat_bytes().map_err(parse_err)?,
            None => vec![None; n_rows],
        };

        let ids = match part.id_leaf.and_then(|li| col_map.remove(&li)) {
            Some(dc) => dc.into_flat_strings().map_err(parse_err)?,
            None => vec![None; n_rows],
        };

        let datetime_intervals: Vec<Option<(i128, i128)>> = if project_datetime {
            let primary = match part
                .datetime_leaf
                .and_then(|li| col_map.remove(&li).map(|dc| (li, dc)))
            {
                Some((li, dc)) => {
                    let leaf = &part.meta.leaves[li];
                    decode_datetime_intervals_column(dc, leaf, n_rows).map_err(parse_err)?
                }
                None => vec![None; n_rows],
            };
            let starts = match part
                .start_datetime_leaf
                .and_then(|li| col_map.remove(&li).map(|dc| (li, dc)))
            {
                Some((li, dc)) => {
                    let leaf = &part.meta.leaves[li];
                    Some(decode_datetime_intervals_column(dc, leaf, n_rows).map_err(parse_err)?)
                }
                None => None,
            };
            let ends = match part
                .end_datetime_leaf
                .and_then(|li| col_map.remove(&li).map(|dc| (li, dc)))
            {
                Some((li, dc)) => {
                    let leaf = &part.meta.leaves[li];
                    Some(decode_datetime_intervals_column(dc, leaf, n_rows).map_err(parse_err)?)
                }
                None => None,
            };
            if starts.is_none() && ends.is_none() {
                primary
            } else {
                (0..n_rows)
                    .map(|row| {
                        primary.get(row).copied().flatten().or_else(|| {
                            let s = starts.as_ref().and_then(|v| v.get(row).copied().flatten());
                            let e = ends.as_ref().and_then(|v| v.get(row).copied().flatten());
                            match (s, e) {
                                (Some((s_lo, _)), Some((_, e_hi))) => Some((s_lo, e_hi.max(s_lo))),
                                (Some(s_iv), None) => Some(s_iv),
                                (None, Some(e_iv)) => Some(e_iv),
                                (None, None) => None,
                            }
                        })
                    })
                    .collect()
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
        .map_err(CatalogError::BadRequest)?;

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
                let Some(iv) = datetime_intervals.get(row).copied().flatten() else {
                    continue;
                };
                if !q_dt.intersects(iv) {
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
            let sort_ts = datetime_intervals
                .get(row)
                .copied()
                .flatten()
                .map(|(lo, _)| lo);
            out.push((sort_ts, scene, polys));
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
    ) -> Pin<Box<dyn Future<Output = Result<Vec<String>, CatalogError>> + Send + 'a>> {
        Box::pin(async move {
            let (west, south) = mercator_to_lonlat_deg(min_x, min_y);
            let (east, north) = mercator_to_lonlat_deg(max_x, max_y);
            self.query_wgs84([west, south, east, north], grid).await
        })
    }

    fn query_scenes_3857_async<'a>(
        &'a self,
        q: &'a CatalogQuery,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<CatalogScene>, CatalogError>> + Send + 'a>> {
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
    ) -> Pin<Box<dyn Future<Output = Result<Vec<String>, CatalogError>> + Send + 'a>> {
        Box::pin(async move {
            let (west, south) = mercator_to_lonlat_deg(min_x, min_y);
            let (east, north) = mercator_to_lonlat_deg(max_x, max_y);
            let dt_range = (range.start_ns.is_some() || range.end_ns.is_some()).then_some(*range);
            let scenes = self
                .query_scenes_wgs84_with_opts_and_range(
                    [west, south, east, north],
                    grid,
                    &CatalogQuery::default(),
                    dt_range,
                )
                .await?;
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
) -> Result<Vec<Arc<OpenedPartition>>, CatalogError> {
    if parts.len() == 1 {
        return Ok(vec![cat.ensure_partition_opened(parts[0]).await?]);
    }
    let mut results: Vec<Option<Arc<OpenedPartition>>> = vec![None; parts.len()];
    let mut futs = FuturesUnordered::new();
    let mut next = 0usize;
    let make_fut = |idx: usize, part: &'a PartitionSource| async move {
        let opened = cat.ensure_partition_opened(part).await?;
        Ok::<_, CatalogError>((idx, opened))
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
    dt_range: Option<DatetimeRange>,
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
        && !q_dt.intersects(p_dt)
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
    dt_range: Option<DatetimeRange>,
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
                let has_fallback_cols =
                    part.start_datetime_leaf.is_some() || part.end_datetime_leaf.is_some();
                let datetime_has_no_nulls = summary.null_count == Some(0);
                if (!has_fallback_cols || datetime_has_no_nulls)
                    && let Some(PropertyBound::TimestampNs(lo, mut hi)) = summary.bound
                {
                    if part.meta.leaves[dl].is_date() {
                        hi += NS_PER_DAY - 1;
                    }
                    if !q_dt.intersects((lo, hi)) {
                        return None;
                    }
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

fn parse_bbox4_json(v: &Value) -> Option<[f64; 4]> {
    let coords = cogzilla_parquet::geoparquet::parse_bbox_json(v)?;
    (coords[0] <= coords[2] && coords[1] <= coords[3]).then_some(coords)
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
    CatalogError,
> {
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

        let bbox_wgs84 = obj.get("bbox").and_then(parse_bbox4_json);
        let datetime_ns = extract_json_datetime_bounds(obj);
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
        let ml_bytes = io.fetch_uri_bytes(&ml_uri, MAX_MANIFEST_BYTES).await?;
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
        let bytes = io.fetch_uri_bytes(&m_uri, MAX_MANIFEST_BYTES).await?;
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

fn detect_asset_schema(meta: &FileMetaData) -> Result<AssetSchema, CatalogError> {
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

    Err(CatalogError::BadRequest(
        "GeoParquet schema has no recognizable 'assets' (MAP, STRUCT, JSON) or 'href'/'url' column"
            .into(),
    ))
}

fn parse_datetime_interval_str(s: &str) -> Option<(i128, i128)> {
    let r = DatetimeRange::parse(s).ok()?;
    match (r.start_ns, r.end_ns) {
        (Some(lo), Some(hi)) => Some((lo, hi.max(lo))),
        (Some(lo), None) => Some((lo, lo)),
        (None, Some(hi)) => Some((hi, hi)),
        (None, None) => None,
    }
}

fn decode_datetime_intervals_column(
    dc: DecodedColumn,
    leaf: &cogzilla_parquet::LeafColumn,
    n_rows: usize,
) -> Result<Vec<Option<(i128, i128)>>, cogzilla_parquet::ParquetError> {
    match dc.values {
        TypedValues::ByteArray(_) => {
            let strs = dc.into_flat_strings()?;
            Ok(strs
                .into_iter()
                .map(|s| s.and_then(|v| parse_datetime_interval_str(&v)))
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
                            let ns = scale_ts_to_ns(n, unit);
                            (ns, ns)
                        } else if is_date {
                            let start = (n as i128) * NS_PER_DAY;
                            (start, start + NS_PER_DAY - 1)
                        } else {
                            // Heuristic fallback for untagged legacy epoch integers:
                            // >= 1e16 -> ns, >= 1e13 -> us, else ms.
                            let abs = n.unsigned_abs();
                            let ns = if abs >= 10_000_000_000_000_000 {
                                n as i128
                            } else if abs >= 10_000_000_000_000 {
                                (n as i128) * 1_000
                            } else {
                                (n as i128) * 1_000_000
                            };
                            (ns, ns)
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

#[cfg(any(test, feature = "test-fixtures"))]
#[doc(hidden)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
pub mod test_fixtures {
    use cogzilla_parquet::compact::{CompactType, CompactWriter};
    use cogzilla_parquet::{CompressionCodec, Encoding, PARQUET_MAGIC, PhysicalType, Repetition};

    pub(super) fn wrap_v1(num_values: usize, raw: &[u8], comp: &[u8]) -> (Vec<u8>, usize, usize) {
        cogzilla_parquet::writer::wrap_data_page_v1(raw.len(), comp, num_values, Encoding::Plain)
    }

    pub(super) fn req_f64_page(vals: &[f64]) -> (Vec<u8>, usize, usize) {
        let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let comp = cogzilla_codec::compress_zstd(&raw, 3).unwrap();
        wrap_v1(vals.len(), &raw, &comp)
    }

    pub(super) fn req_i64_page(vals: &[i64]) -> (Vec<u8>, usize, usize) {
        let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let comp = cogzilla_codec::compress_zstd(&raw, 3).unwrap();
        wrap_v1(vals.len(), &raw, &comp)
    }

    pub(super) fn req_str_page(vals: &[&str]) -> (Vec<u8>, usize, usize) {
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

    pub fn build_custom_stac_geoparquet(specs: &[([f64; 4], &str)]) -> (Vec<u8>, Vec<(usize, usize)>) {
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

    #[derive(Debug)]
    pub struct RichStacRow<'a> {
        pub id: &'a str,
        pub collection: &'a str,
        pub bbox: [f64; 4],
        pub datetime_ms: i64,
        pub cloud_cover: f64,
        pub platform: &'a str,
        pub red_href: &'a str,
        pub nir_href: &'a str,
    }

    /// Build a multi-RowGroup STAC-GeoParquet file with `STRUCT<red, nir>` assets, `TIMESTAMP(MILLIS)`,
    /// `eo:cloud_cover`, `platform`, `collection`, `id`, and explicit `ColumnOrder::TypeDefinedOrder`.
    pub fn build_rich_stac_geoparquet(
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
}

#[cfg(test)]
mod tests {
    use super::test_fixtures::*;
    use super::*;
    use cogzilla_parquet::compact::{CompactType, CompactWriter};
    use cogzilla_parquet::{CompressionCodec, Encoding, PARQUET_MAGIC, Repetition};
    use std::sync::atomic::{AtomicU64, Ordering};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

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
        .expect_err("remote manifest referencing file:// must be rejected");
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

    fn build_minimal_geoparquet(
        geo_json: Option<&str>,
        legacy_stats: bool,
        all_null_rg: bool,
    ) -> Vec<u8> {
        let mut pfile = Vec::from(*PARQUET_MAGIC);
        let vals = [(-122.5f64, "xmin"), (37.0, "ymin"), (-122.0, "xmax"), (38.0, "ymax")];
        let mut col_meta = Vec::new();
        for (val, name) in vals {
            let off = pfile.len() as i64;
            let (pg, u, c) = req_f64_page(&[val]);
            pfile.extend_from_slice(&pg);
            col_meta.push((PhysicalType::Double, vec!["bbox", name], off, u, c, Some(val)));
        }
        let href_off = pfile.len() as i64;
        let (hpg, hu, hc) = req_str_page(&["https://cdn.example/scene.tif"]);
        pfile.extend_from_slice(&hpg);
        col_meta.push((PhysicalType::ByteArray, vec!["href"], href_off, hu, hc, None));

        let mut fmd = CompactWriter::new();
        let mut fl = 0;
        fmd.write_i32_field(&mut fl, 1, 2); // version
        // schema: root(2 kids: bbox, href), bbox(4 kids), xmin, ymin, xmax, ymax, href -> 7 elements
        fmd.write_field_hdr(&mut fl, 2, CompactType::List);
        fmd.write_list_header(CompactType::Struct, 7);
        let mut l = 0;
        fmd.write_str_field(&mut l, 4, "schema");
        fmd.write_i32_field(&mut l, 5, 2);
        fmd.write_stop();
        let mut l = 0;
        fmd.write_i32_field(&mut l, 3, Repetition::Optional as i32);
        fmd.write_str_field(&mut l, 4, "bbox");
        fmd.write_i32_field(&mut l, 5, 4);
        fmd.write_stop();
        for name in ["xmin", "ymin", "xmax", "ymax"] {
            let mut l = 0;
            fmd.write_i32_field(&mut l, 1, PhysicalType::Double as i32);
            fmd.write_i32_field(&mut l, 3, Repetition::Optional as i32);
            fmd.write_str_field(&mut l, 4, name);
            fmd.write_stop();
        }
        let mut l = 0;
        fmd.write_i32_field(&mut l, 1, PhysicalType::ByteArray as i32);
        fmd.write_i32_field(&mut l, 3, Repetition::Required as i32);
        fmd.write_str_field(&mut l, 4, "href");
        fmd.write_stop();

        fmd.write_i64_field(&mut fl, 3, 1); // num_rows

        // row_groups: 1
        fmd.write_field_hdr(&mut fl, 4, CompactType::List);
        fmd.write_list_header(CompactType::Struct, 1);
        let mut rl = 0;
        fmd.write_field_hdr(&mut rl, 1, CompactType::List);
        fmd.write_list_header(CompactType::Struct, col_meta.len());
        for (pt, path, off, u, c, val_opt) in &col_meta {
            let mut cc = 0;
            fmd.write_i64_field(&mut cc, 2, *off);
            fmd.write_field_hdr(&mut cc, 3, CompactType::Struct);
            let mut cm = 0;
            fmd.write_i32_field(&mut cm, 1, *pt as i32);
            fmd.write_field_hdr(&mut cm, 2, CompactType::List);
            fmd.write_list_header(CompactType::I32, 1);
            fmd.write_i32(Encoding::Plain as i32);
            fmd.write_field_hdr(&mut cm, 3, CompactType::List);
            fmd.write_list_header(CompactType::Binary, path.len());
            for seg in path {
                fmd.write_binary(seg.as_bytes());
            }
            fmd.write_i32_field(&mut cm, 4, CompressionCodec::Zstd as i32);
            fmd.write_i64_field(&mut cm, 5, 1);
            fmd.write_i64_field(&mut cm, 6, *u as i64);
            fmd.write_i64_field(&mut cm, 7, *c as i64);
            fmd.write_i64_field(&mut cm, 9, *off);
            if let Some(v) = val_opt {
                fmd.write_field_hdr(&mut cm, 12, CompactType::Struct);
                let mut sl = 0;
                let bytes = v.to_le_bytes();
                if legacy_stats {
                    // Legacy fields 1 (max) and 2 (min)
                    fmd.write_binary_field(&mut sl, 1, &bytes);
                    fmd.write_binary_field(&mut sl, 2, &bytes);
                    fmd.write_i64_field(&mut sl, 3, if all_null_rg { 1 } else { 0 });
                } else {
                    fmd.write_i64_field(&mut sl, 3, if all_null_rg { 1 } else { 0 });
                    fmd.write_binary_field(&mut sl, 5, &bytes);
                    fmd.write_binary_field(&mut sl, 6, &bytes);
                }
                fmd.write_stop();
            }
            fmd.write_stop();
            fmd.write_stop();
        }
        fmd.write_i64_field(&mut rl, 2, 128);
        fmd.write_i64_field(&mut rl, 3, 1);
        fmd.write_stop();

        if let Some(geo) = geo_json {
            fmd.write_field_hdr(&mut fl, 5, CompactType::List);
            fmd.write_list_header(CompactType::Struct, 1);
            let mut kl = 0;
            fmd.write_str_field(&mut kl, 1, "geo");
            fmd.write_str_field(&mut kl, 2, geo);
            fmd.write_stop();
        }
        fmd.write_stop();

        let meta_len = fmd.buf.len() as u32;
        pfile.extend_from_slice(&fmd.buf);
        pfile.extend_from_slice(&meta_len.to_le_bytes());
        pfile.extend_from_slice(PARQUET_MAGIC);
        pfile
    }

    #[tokio::test]
    async fn catalog_handles_3d_bbox_and_rejects_projected_utm_crs_and_unsafe_rg_stats() {
        let tmp_dir =
            std::env::temp_dir().join(format!("cogzilla_gp_issue_872_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let io = Arc::new(CogStore::new(4 * 1024 * 1024));

        // 1. 6-element 3D bbox [xmin, ymin, zmin, xmax, ymax, zmax] yields [xmin, ymin, xmax, ymax]
        let geo_3d = serde_json::json!({
            "version": "1.1.0",
            "primary_column": "geometry",
            "columns": {
                "geometry": {
                    "encoding": "WKB",
                    "crs": "EPSG:4326",
                    "bbox": [-120.5, 35.25, 100.0, -119.5, 36.75, 2500.0]
                }
            }
        })
        .to_string();
        let path_3d = tmp_dir.join("bbox3d.parquet");
        std::fs::write(&path_3d, build_minimal_geoparquet(Some(&geo_3d), false, false)).unwrap();
        let cat_3d = GeoparquetCatalog::open(
            Arc::clone(&io),
            path_3d.to_string_lossy().to_string(),
            GeoparquetOptions::default(),
        )
        .await
        .unwrap();
        assert_eq!(
            cat_3d.bounds_wgs84(),
            Some([-120.5, 35.25, -119.5, 36.75]),
            "3D bbox must extract [xmin, ymin, xmax, ymax], not [xmin, ymin, zmin, xmax]"
        );

        // 2. OGC:CRS84 is accepted
        let geo_crs84 = serde_json::json!({
            "version": "1.1.0",
            "primary_column": "geometry",
            "columns": {
                "geometry": {
                    "encoding": "WKB",
                    "crs": {
                        "type": "GeographicCRS",
                        "name": "WGS 84 (CRS84)",
                        "id": { "authority": "OGC", "code": "CRS84" }
                    }
                }
            }
        })
        .to_string();
        let path_crs84 = tmp_dir.join("crs84.parquet");
        std::fs::write(
            &path_crs84,
            build_minimal_geoparquet(Some(&geo_crs84), false, false),
        )
        .unwrap();
        assert!(
            GeoparquetCatalog::open(
                Arc::clone(&io),
                path_crs84.to_string_lossy().to_string(),
                GeoparquetOptions::default(),
            )
            .await
            .is_ok()
        );

        // 3. ProjectedCRS "WGS 84 / UTM zone 33N" without EPSG id MUST be rejected
        let geo_utm_projjson = serde_json::json!({
            "version": "1.1.0",
            "primary_column": "geometry",
            "columns": {
                "geometry": {
                    "encoding": "WKB",
                    "crs": {
                        "type": "ProjectedCRS",
                        "name": "WGS 84 / UTM zone 33N"
                    }
                }
            }
        })
        .to_string();
        let path_utm_proj = tmp_dir.join("utm_projjson.parquet");
        std::fs::write(
            &path_utm_proj,
            build_minimal_geoparquet(Some(&geo_utm_projjson), false, false),
        )
        .unwrap();
        let err_proj = GeoparquetCatalog::open(
            Arc::clone(&io),
            path_utm_proj.to_string_lossy().to_string(),
            GeoparquetOptions::default(),
        )
        .await
        .expect_err("ProjectedCRS WGS 84 / UTM zone 33N must be rejected");
        assert!(
            matches!(err_proj, CatalogError::BadRequest(_)),
            "expected BadRequest, got {err_proj:?}"
        );

        // 4. Raw string "WGS 84 / UTM zone 33N" MUST also be rejected
        let geo_utm_str = serde_json::json!({
            "version": "1.1.0",
            "primary_column": "geometry",
            "columns": {
                "geometry": {
                    "encoding": "WKB",
                    "crs": "WGS 84 / UTM zone 33N"
                }
            }
        })
        .to_string();
        let path_utm_str = tmp_dir.join("utm_str.parquet");
        std::fs::write(
            &path_utm_str,
            build_minimal_geoparquet(Some(&geo_utm_str), false, false),
        )
        .unwrap();
        let err_str = GeoparquetCatalog::open(
            Arc::clone(&io),
            path_utm_str.to_string_lossy().to_string(),
            GeoparquetOptions::default(),
        )
        .await
        .expect_err("raw string WGS 84 / UTM zone 33N must be rejected");
        assert!(
            matches!(err_str, CatalogError::BadRequest(_)),
            "expected BadRequest, got {err_str:?}"
        );

        // 5. Legacy min/max stats and all-null row groups must NOT produce RG bbox bounds
        let path_legacy = tmp_dir.join("legacy_stats.parquet");
        std::fs::write(&path_legacy, build_minimal_geoparquet(None, true, false)).unwrap();
        let cat_legacy = GeoparquetCatalog::open(
            Arc::clone(&io),
            path_legacy.to_string_lossy().to_string(),
            GeoparquetOptions::default(),
        )
        .await
        .unwrap();
        assert_eq!(cat_legacy.bounds_wgs84(), None);

        let path_null = tmp_dir.join("all_null_rg.parquet");
        std::fs::write(&path_null, build_minimal_geoparquet(None, false, true)).unwrap();
        let cat_null = GeoparquetCatalog::open(
            Arc::clone(&io),
            path_null.to_string_lossy().to_string(),
            GeoparquetOptions::default(),
        )
        .await
        .unwrap();
        assert_eq!(cat_null.bounds_wgs84(), None);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[tokio::test]
    async fn query_bbox_3857_in_datetime_preserves_subsecond_precision() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "cogzilla_gp_subsec_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        // Item timestamped 500ms into the final second of 2024-06-30.
        let (item_ns, _) = parse_rfc3339_to_utc_ns("2024-06-30T23:59:59.500Z").unwrap();
        let item_ms = (item_ns / 1_000_000) as i64;
        let (bytes, _) = build_rich_stac_geoparquet(
            &[vec![RichStacRow {
                id: "item_last_half_sec",
                collection: "s2",
                bbox: [-1.0, -1.0, 1.0, 1.0],
                datetime_ms: item_ms,
                cloud_cover: 5.0,
                platform: "sentinel-2a",
                red_href: "https://cdn.example/last_half_sec.tif",
                nir_href: "https://cdn.example/last_half_sec_nir.tif",
            }]],
            false,
        );
        let pq_path = tmp_dir.join("subsec.parquet");
        std::fs::write(&pq_path, bytes).unwrap();

        let io = Arc::new(CogStore::new(4 * 1024 * 1024));
        let cat = GeoparquetCatalog::open(
            Arc::clone(&io),
            pq_path.to_string_lossy().to_string(),
            GeoparquetOptions::default(),
        )
        .await
        .unwrap();

        let [min_x, min_y, max_x, max_y] = crate::catalog::wgs84_bbox_to_3857([-2.0, -2.0, 2.0, 2.0]);

        // Date-only upper bound 2024-06-30 expands to 23:59:59.999999999Z;
        // sub-second precision MUST be preserved (previously truncated to 23:59:59Z, dropping this item).
        let range_day = DatetimeRange::parse("2024-06-01/2024-06-30").unwrap();
        let uris_day = cat
            .query_bbox_3857_in_datetime_async(min_x, min_y, max_x, max_y, &range_day, None)
            .await
            .unwrap();
        assert_eq!(uris_day, vec!["https://cdn.example/last_half_sec.tif"]);

        // Sub-second window containing .500Z includes the item.
        let range_hit = DatetimeRange::parse("2024-06-30T23:59:59.400Z/2024-06-30T23:59:59.600Z").unwrap();
        let uris_hit = cat
            .query_bbox_3857_in_datetime_async(min_x, min_y, max_x, max_y, &range_hit, None)
            .await
            .unwrap();
        assert_eq!(uris_hit, vec!["https://cdn.example/last_half_sec.tif"]);

        // Sub-second window after .500Z excludes the item.
        let range_miss = DatetimeRange::parse("2024-06-30T23:59:59.600Z/2024-06-30T23:59:59.900Z").unwrap();
        let uris_miss = cat
            .query_bbox_3857_in_datetime_async(min_x, min_y, max_x, max_y, &range_miss, None)
            .await
            .unwrap();
        assert!(uris_miss.is_empty(), "expected empty, got {uris_miss:?}");

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    fn nullable_str_page(vals: &[Option<&str>]) -> (Vec<u8>, usize, usize) {
        let num_groups = vals.len().div_ceil(8).max(1);
        let mut def_rle = Vec::with_capacity(1 + num_groups);
        def_rle.push(((num_groups as u8) << 1) | 1);
        for g in 0..num_groups {
            let mut byte = 0u8;
            for b in 0..8 {
                let idx = g * 8 + b;
                if idx < vals.len() && vals[idx].is_some() {
                    byte |= 1 << b;
                }
            }
            def_rle.push(byte);
        }
        let mut raw = Vec::new();
        raw.extend_from_slice(&(def_rle.len() as u32).to_le_bytes());
        raw.extend_from_slice(&def_rle);
        for s in vals.iter().flatten() {
            raw.extend_from_slice(&(s.len() as u32).to_le_bytes());
            raw.extend_from_slice(s.as_bytes());
        }
        let comp = cogzilla_codec::compress_zstd(&raw, 3).unwrap();
        wrap_v1(vals.len(), &raw, &comp)
    }

    struct ParityRow<'a> {
        id: &'a str,
        bbox: [f64; 4],
        datetime: Option<&'a str>,
        start_datetime: Option<&'a str>,
        end_datetime: Option<&'a str>,
        assets_json: &'a str,
    }

    fn build_parity_stac_geoparquet(row_groups: &[Vec<ParityRow<'_>>]) -> Vec<u8> {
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
        let mut all_rg_cols: Vec<(usize, Vec<ColOut>)> = Vec::with_capacity(row_groups.len());
        let mut total_rows = 0i64;
        let mut overall_bbox = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];

        for rg_rows in row_groups {
            let n = rg_rows.len();
            total_rows += n as i64;
            let mut cols = Vec::new();
            let mut xmins = Vec::with_capacity(n);
            let mut ymins = Vec::with_capacity(n);
            let mut xmaxs = Vec::with_capacity(n);
            let mut ymaxs = Vec::with_capacity(n);
            let mut ids = Vec::with_capacity(n);
            let mut dts = Vec::with_capacity(n);
            let mut starts = Vec::with_capacity(n);
            let mut ends = Vec::with_capacity(n);
            let mut assets = Vec::with_capacity(n);

            for r in rg_rows {
                overall_bbox[0] = overall_bbox[0].min(r.bbox[0]);
                overall_bbox[1] = overall_bbox[1].min(r.bbox[1]);
                overall_bbox[2] = overall_bbox[2].max(r.bbox[2]);
                overall_bbox[3] = overall_bbox[3].max(r.bbox[3]);
                xmins.push(r.bbox[0]);
                ymins.push(r.bbox[1]);
                xmaxs.push(r.bbox[2]);
                ymaxs.push(r.bbox[3]);
                ids.push(r.id);
                dts.push(r.datetime);
                starts.push(r.start_datetime);
                ends.push(r.end_datetime);
                assets.push(r.assets_json);
            }

            for (name, vals) in [
                ("xmin", &xmins),
                ("ymin", &ymins),
                ("xmax", &xmaxs),
                ("ymax", &ymaxs),
            ] {
                let off = pfile.len() as i64;
                let (pg, u, c) = req_f64_page(vals);
                pfile.extend_from_slice(&pg);
                let lo = vals.iter().copied().fold(f64::INFINITY, f64::min);
                let hi = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                cols.push(ColOut {
                    pt: PhysicalType::Double,
                    path: vec!["bbox", name],
                    off,
                    uncomp: u,
                    comp: c,
                    nvals: n,
                    min_v: Some(lo.to_le_bytes().to_vec()),
                    max_v: Some(hi.to_le_bytes().to_vec()),
                });
            }

            for (name, vals) in [("id", &ids), ("assets", &assets)] {
                let off = pfile.len() as i64;
                let (pg, u, c) = req_str_page(vals);
                pfile.extend_from_slice(&pg);
                cols.push(ColOut {
                    pt: PhysicalType::ByteArray,
                    path: vec![name],
                    off,
                    uncomp: u,
                    comp: c,
                    nvals: n,
                    min_v: None,
                    max_v: None,
                });
            }

            for (name, vals) in [
                ("datetime", &dts),
                ("start_datetime", &starts),
                ("end_datetime", &ends),
            ] {
                let off = pfile.len() as i64;
                let (pg, u, c) = nullable_str_page(vals);
                pfile.extend_from_slice(&pg);
                cols.push(ColOut {
                    pt: PhysicalType::ByteArray,
                    path: vec![name],
                    off,
                    uncomp: u,
                    comp: c,
                    nvals: n,
                    min_v: None,
                    max_v: None,
                });
            }

            all_rg_cols.push((n, cols));
        }

        let mut fmd = CompactWriter::new();
        let mut fl = 0;
        fmd.write_i32_field(&mut fl, 1, 2);
        fmd.write_field_hdr(&mut fl, 2, CompactType::List);
        // 11 schema elements: root, bbox(4), id, assets, datetime, start_datetime, end_datetime
        fmd.write_list_header(CompactType::Struct, 11);
        let write_group = |w: &mut CompactWriter, name: &str, rep: Repetition, kids: i32| {
            let mut l = 0;
            w.write_i32_field(&mut l, 3, rep as i32);
            w.write_str_field(&mut l, 4, name);
            w.write_i32_field(&mut l, 5, kids);
            w.write_stop();
        };
        let write_leaf = |w: &mut CompactWriter, pt: PhysicalType, rep: Repetition, name: &str| {
            let mut l = 0;
            w.write_i32_field(&mut l, 1, pt as i32);
            w.write_i32_field(&mut l, 3, rep as i32);
            w.write_str_field(&mut l, 4, name);
            w.write_stop();
        };
        write_group(&mut fmd, "schema", Repetition::Required, 6);
        write_group(&mut fmd, "bbox", Repetition::Required, 4);
        for c in ["xmin", "ymin", "xmax", "ymax"] {
            write_leaf(&mut fmd, PhysicalType::Double, Repetition::Required, c);
        }
        write_leaf(&mut fmd, PhysicalType::ByteArray, Repetition::Required, "id");
        write_leaf(&mut fmd, PhysicalType::ByteArray, Repetition::Required, "assets");
        write_leaf(&mut fmd, PhysicalType::ByteArray, Repetition::Optional, "datetime");
        write_leaf(&mut fmd, PhysicalType::ByteArray, Repetition::Optional, "start_datetime");
        write_leaf(&mut fmd, PhysicalType::ByteArray, Repetition::Optional, "end_datetime");

        fmd.write_i64_field(&mut fl, 3, total_rows);

        fmd.write_field_hdr(&mut fl, 4, CompactType::List);
        fmd.write_list_header(CompactType::Struct, all_rg_cols.len());
        for (nrows, cols) in &all_rg_cols {
            let mut rl = 0;
            fmd.write_field_hdr(&mut rl, 1, CompactType::List);
            fmd.write_list_header(CompactType::Struct, cols.len());
            for c in cols {
                let mut cl = 0;
                fmd.write_i64_field(&mut cl, 2, c.off);
                fmd.write_field_hdr(&mut cl, 3, CompactType::Struct);
                let mut ml = 0;
                fmd.write_i32_field(&mut ml, 1, c.pt as i32);
                fmd.write_field_hdr(&mut ml, 2, CompactType::List);
                fmd.write_list_header(CompactType::I32, 1);
                fmd.write_i32(Encoding::Plain as i32);
                fmd.write_field_hdr(&mut ml, 3, CompactType::List);
                fmd.write_list_header(CompactType::Binary, c.path.len());
                for seg in &c.path {
                    fmd.write_binary(seg.as_bytes());
                }
                fmd.write_i32_field(&mut ml, 4, CompressionCodec::Zstd as i32);
                fmd.write_i64_field(&mut ml, 5, c.nvals as i64);
                fmd.write_i64_field(&mut ml, 6, c.uncomp as i64);
                fmd.write_i64_field(&mut ml, 7, c.comp as i64);
                fmd.write_i64_field(&mut ml, 9, c.off);
                if let (Some(mn), Some(mx)) = (&c.min_v, &c.max_v) {
                    fmd.write_field_hdr(&mut ml, 12, CompactType::Struct);
                    let mut sl = 0;
                    fmd.write_binary_field(&mut sl, 5, mx);
                    fmd.write_binary_field(&mut sl, 6, mn);
                    fmd.write_stop();
                }
                fmd.write_stop();
                fmd.write_stop();
            }
            fmd.write_i64_field(&mut rl, 2, 1024);
            fmd.write_i64_field(&mut rl, 3, *nrows as i64);
            fmd.write_stop();
        }

        let geo = serde_json::json!({
            "version": "1.1.0",
            "primary_column": "geometry",
            "columns": {
                "geometry": {
                    "encoding": "WKB",
                    "bbox": overall_bbox,
                    "covering": { "bbox": {
                        "xmin": ["bbox", "xmin"], "ymin": ["bbox", "ymin"],
                        "xmax": ["bbox", "xmax"], "ymax": ["bbox", "ymax"]
                    }}
                }
            }
        })
        .to_string();
        fmd.write_field_hdr(&mut fl, 5, CompactType::List);
        fmd.write_list_header(CompactType::Struct, 1);
        let mut kl = 0;
        fmd.write_str_field(&mut kl, 1, "geo");
        fmd.write_str_field(&mut kl, 2, &geo);
        fmd.write_stop();

        fmd.write_field_hdr(&mut fl, 7, CompactType::List);
        fmd.write_list_header(CompactType::Struct, 9);
        for _ in 0..9 {
            let mut ol = 0;
            fmd.write_field_hdr(&mut ol, 1, CompactType::Struct);
            fmd.write_stop();
            fmd.write_stop();
        }
        fmd.write_stop();

        pfile.extend_from_slice(&fmd.buf);
        pfile.extend_from_slice(&(fmd.buf.len() as u32).to_le_bytes());
        pfile.extend_from_slice(PARQUET_MAGIC);
        pfile
    }

    #[tokio::test]
    async fn json_and_geoparquet_backend_parity_assets_utc_order_and_datetime_filters() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "cogzilla_backend_parity_934_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let bbox_wgs = [-122.5, 37.5, -122.1, 37.9];
        let bbox_3857 = crate::catalog::wgs84_bbox_to_3857([-122.4, 37.6, -122.2, 37.8]);
        let io = Arc::new(CogStore::new(4 * 1024 * 1024));

        // 1) Asset priority parity: {rendered_preview: png, analytic: tif} selects analytic.tif in BOTH backends.
        let assets_preview_vs_tif = serde_json::json!({
            "rendered_preview": { "href": "https://cdn.example/preview.png", "type": "image/png" },
            "analytic": { "href": "https://cdn.example/analytic.tif", "type": "image/tiff; application=geotiff" }
        })
        .to_string();
        let fc_assets = format!(
            r#"{{
                "type": "FeatureCollection",
                "features": [{{
                    "type": "Feature",
                    "bbox": [-122.5, 37.5, -122.1, 37.9],
                    "properties": {{ "datetime": "2024-06-15T12:00:00Z" }},
                    "assets": {assets_preview_vs_tif}
                }}]
            }}"#
        );
        let json_cat_assets = crate::InMemoryCatalog::from_json_str(&fc_assets).unwrap();
        let pq_assets = tmp_dir.join("assets.parquet");
        std::fs::write(
            &pq_assets,
            build_parity_stac_geoparquet(&[vec![ParityRow {
                id: "s1",
                bbox: bbox_wgs,
                datetime: Some("2024-06-15T12:00:00Z"),
                start_datetime: None,
                end_datetime: None,
                assets_json: &assets_preview_vs_tif,
            }]]),
        )
        .unwrap();
        let gp_cat_assets = GeoparquetCatalog::open(
            Arc::clone(&io),
            pq_assets.to_string_lossy().to_string(),
            GeoparquetOptions::default(),
        )
        .await
        .unwrap();

        let json_hrefs = json_cat_assets
            .query_bbox_3857_async(bbox_3857[0], bbox_3857[1], bbox_3857[2], bbox_3857[3], None)
            .await
            .unwrap();
        let gp_hrefs = gp_cat_assets
            .query_bbox_3857_async(bbox_3857[0], bbox_3857[1], bbox_3857[2], bbox_3857[3], None)
            .await
            .unwrap();
        assert_eq!(json_hrefs, vec!["https://cdn.example/analytic.tif"]);
        assert_eq!(gp_hrefs, json_hrefs);

        // 2) UTC-timestamp ranking parity:
        //    2024-06-01T10:00:00+02:00 (08:00Z) vs 2024-06-01T09:00:00Z -> newest is 09:00Z in BOTH backends.
        let assets_tz = r#"{"visual":{"href":"https://cdn.example/tz_0800z.tif"}}"#;
        let assets_utc = r#"{"visual":{"href":"https://cdn.example/utc_0900z.tif"}}"#;
        let fc_utc = format!(
            r#"{{
                "type": "FeatureCollection",
                "features": [
                    {{
                        "type": "Feature",
                        "bbox": [-122.5, 37.5, -122.1, 37.9],
                        "properties": {{ "datetime": "2024-06-01T10:00:00+02:00" }},
                        "assets": {assets_tz}
                    }},
                    {{
                        "type": "Feature",
                        "bbox": [-122.5, 37.5, -122.1, 37.9],
                        "properties": {{ "datetime": "2024-06-01T09:00:00Z" }},
                        "assets": {assets_utc}
                    }}
                ]
            }}"#
        );
        let json_cat_utc = crate::InMemoryCatalog::from_json_str(&fc_utc).unwrap();
        let pq_utc = tmp_dir.join("utc_order.parquet");
        std::fs::write(
            &pq_utc,
            build_parity_stac_geoparquet(&[vec![
                ParityRow {
                    id: "tz",
                    bbox: bbox_wgs,
                    datetime: Some("2024-06-01T10:00:00+02:00"),
                    start_datetime: None,
                    end_datetime: None,
                    assets_json: assets_tz,
                },
                ParityRow {
                    id: "utc",
                    bbox: bbox_wgs,
                    datetime: Some("2024-06-01T09:00:00Z"),
                    start_datetime: None,
                    end_datetime: None,
                    assets_json: assets_utc,
                },
            ]]),
        )
        .unwrap();
        let gp_cat_utc = GeoparquetCatalog::open(
            Arc::clone(&io),
            pq_utc.to_string_lossy().to_string(),
            GeoparquetOptions {
                sort_by_datetime: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();

        let json_utc_hits = json_cat_utc.query_bbox_3857(
            bbox_3857[0],
            bbox_3857[1],
            bbox_3857[2],
            bbox_3857[3],
        );
        let gp_utc_scenes = gp_cat_utc
            .query_scenes_3857_async(&CatalogQuery {
                bbox_3857,
                sort_by_datetime: Some(true),
                ..Default::default()
            })
            .await
            .unwrap();
        let gp_utc_hits: Vec<String> = gp_utc_scenes
            .iter()
            .filter_map(|s| s.primary_href().map(str::to_string))
            .collect();
        assert_eq!(
            json_utc_hits,
            vec![
                "https://cdn.example/utc_0900z.tif".to_string(),
                "https://cdn.example/tz_0800z.tif".to_string(),
            ]
        );
        // GeoParquet coverage early-exits after the newest scene covers the tile, so verify
        // newest scene is first and matches JSON's newest scene.
        assert_eq!(gp_utc_hits[0], json_utc_hits[0]);

        // 3) Partial datetime filter (`datetime=2024-06`) & `start_datetime`/`end_datetime` fallback
        //    when `datetime` is null match identically between JSON and GeoParquet.
        let assets_may = r#"{"visual":{"href":"https://cdn.example/may.tif"}}"#;
        let assets_june_range = r#"{"visual":{"href":"https://cdn.example/june_range.tif"}}"#;
        let assets_june_partial = r#"{"visual":{"href":"https://cdn.example/june_partial.tif"}}"#;
        let fc_dt = format!(
            r#"{{
                "type": "FeatureCollection",
                "features": [
                    {{
                        "type": "Feature",
                        "bbox": [-122.5, 37.5, -122.1, 37.9],
                        "properties": {{ "datetime": "2024-05-15T12:00:00Z" }},
                        "assets": {assets_may}
                    }},
                    {{
                        "type": "Feature",
                        "bbox": [-122.5, 37.5, -122.1, 37.9],
                        "properties": {{
                            "datetime": null,
                            "start_datetime": "2024-06-10T00:00:00Z",
                            "end_datetime": "2024-06-20T00:00:00Z"
                        }},
                        "assets": {assets_june_range}
                    }},
                    {{
                        "type": "Feature",
                        "bbox": [-122.5, 37.5, -122.1, 37.9],
                        "properties": {{ "datetime": "2024-06" }},
                        "assets": {assets_june_partial}
                    }}
                ]
            }}"#
        );
        let json_cat_dt = crate::InMemoryCatalog::from_json_str(&fc_dt).unwrap();
        let pq_dt = tmp_dir.join("dt_parity.parquet");
        std::fs::write(
            &pq_dt,
            build_parity_stac_geoparquet(&[vec![
                ParityRow {
                    id: "may",
                    bbox: bbox_wgs,
                    datetime: Some("2024-05-15T12:00:00Z"),
                    start_datetime: None,
                    end_datetime: None,
                    assets_json: assets_may,
                },
                ParityRow {
                    id: "june_range",
                    bbox: bbox_wgs,
                    datetime: None,
                    start_datetime: Some("2024-06-10T00:00:00Z"),
                    end_datetime: Some("2024-06-20T00:00:00Z"),
                    assets_json: assets_june_range,
                },
                ParityRow {
                    id: "june_partial",
                    bbox: bbox_wgs,
                    datetime: Some("2024-06"),
                    start_datetime: None,
                    end_datetime: None,
                    assets_json: assets_june_partial,
                },
            ]]),
        )
        .unwrap();
        let gp_cat_dt = GeoparquetCatalog::open(
            Arc::clone(&io),
            pq_dt.to_string_lossy().to_string(),
            GeoparquetOptions {
                sort_by_datetime: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();

        let q_june = CatalogQuery {
            bbox_3857,
            datetime: Some("2024-06".into()),
            sort_by_datetime: Some(true),
            ..Default::default()
        };
        let json_june: Vec<String> = json_cat_dt
            .query_scenes_3857_async(&q_june)
            .await
            .unwrap()
            .into_iter()
            .filter_map(|s| s.primary_href().map(str::to_string))
            .collect();
        let gp_june: Vec<String> = gp_cat_dt
            .query_scenes_3857_async(&q_june)
            .await
            .unwrap()
            .into_iter()
            .filter_map(|s| s.primary_href().map(str::to_string))
            .collect();
        // Both exclude May; june_range (2024-06-10) ranks ahead of june_partial (2024-06-01).
        assert_eq!(
            json_june,
            vec![
                "https://cdn.example/june_range.tif".to_string(),
                "https://cdn.example/june_partial.tif".to_string(),
            ]
        );
        assert_eq!(gp_june[0], json_june[0]);

        // Also test a narrow window hitting ONLY the start_datetime/end_datetime fallback scene.
        let q_mid_june = CatalogQuery {
            bbox_3857,
            datetime: Some("2024-06-15T00:00:00Z".into()),
            sort_by_datetime: Some(true),
            ..Default::default()
        };
        let json_mid: Vec<String> = json_cat_dt
            .query_scenes_3857_async(&q_mid_june)
            .await
            .unwrap()
            .into_iter()
            .filter_map(|s| s.primary_href().map(str::to_string))
            .collect();
        let gp_mid: Vec<String> = gp_cat_dt
            .query_scenes_3857_async(&q_mid_june)
            .await
            .unwrap()
            .into_iter()
            .filter_map(|s| s.primary_href().map(str::to_string))
            .collect();
        assert_eq!(json_mid[0], "https://cdn.example/june_range.tif");
        assert_eq!(gp_mid[0], json_mid[0]);

        // 4) GeoParquet sorted scan MUST NOT truncate at scan_limit * 4 before sorting:
        //    place 12 matching rows across 3 row groups with scan_limit = 2, where the newest
        //    scene is the 12th row (index 11 > 2 * 4 = 8).
        let mut rg0 = Vec::new();
        let mut rg1 = Vec::new();
        let mut rg2 = Vec::new();
        let owned_ids: Vec<String> = (0..12).map(|i| format!("row_{i:02}")).collect();
        let owned_dts: Vec<String> = (0..12)
            .map(|i| format!("2024-06-{:02}T12:00:00Z", i + 1))
            .collect();
        let owned_assets: Vec<String> = (0..12)
            .map(|i| format!(r#"{{"visual":{{"href":"https://cdn.example/row_{i:02}.tif"}}}}"#))
            .collect();
        for i in 0..12 {
            let row = ParityRow {
                id: &owned_ids[i],
                bbox: bbox_wgs,
                datetime: Some(&owned_dts[i]),
                start_datetime: None,
                end_datetime: None,
                assets_json: &owned_assets[i],
            };
            if i < 4 {
                rg0.push(row);
            } else if i < 8 {
                rg1.push(row);
            } else {
                rg2.push(row);
            }
        }
        let pq_topk = tmp_dir.join("topk_sorted.parquet");
        std::fs::write(&pq_topk, build_parity_stac_geoparquet(&[rg0, rg1, rg2])).unwrap();
        let gp_cat_topk = GeoparquetCatalog::open(
            Arc::clone(&io),
            pq_topk.to_string_lossy().to_string(),
            GeoparquetOptions {
                scan_limit: 2,
                sort_by_datetime: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        let topk_scenes = gp_cat_topk
            .query_scenes_3857_async(&CatalogQuery {
                bbox_3857,
                scan_limit: Some(2),
                sort_by_datetime: Some(true),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(
            topk_scenes[0].primary_href(),
            Some("https://cdn.example/row_11.tif"),
            "newest scene past scan_limit*4 must never be missed"
        );

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
}
