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
//! on every manifest/partition/asset URI, and stops scanning once pixel [`crate::coverage::Coverage`] is full.

mod decode;
mod partitions;
mod query;
#[cfg(any(test, feature = "test-fixtures"))]
#[doc(hidden)]
pub mod test_fixtures;
#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex, RwLock};

use cogzilla_io::{ByteStore, Bytes, CogStore, RemoteValidator, TileByteReq};
pub use cogzilla_parquet::is_geoparquet_path;
use cogzilla_parquet::{BboxCols, FileMetaData, SpatialBoundEvidence};
use cogzilla_proj::mercator_to_lonlat_deg;
use crate::coverage::SampleGrid;
use serde_json::Value;

use crate::CatalogError;
use crate::catalog::{CatalogQuery, CatalogScene, SceneCatalog, next_cache_generation};
use crate::cql2::ColumnStatSummary;

use decode::AssetSchema;
use partitions::{
    check_child_uri_allowed, collect_local_hive_keys, is_iceberg_metadata, open_parquet_partition,
    parse_hive_partition_metadata, parse_iceberg_metadata, parse_json_manifest, resolve_child_uri,
    sum_partition_rows, union_partition_bounds, uri_is_remote,
};
use query::{BoundedQueryCache, surviving_rgs_in_partition};

const DEFAULT_SCAN_LIMIT: usize = 200;
const MAX_SCAN_LIMIT: usize = 2000;
const QUERY_CACHE_CAP: usize = 1024;
const MAX_CONCURRENT_FOOTER_OPENS: usize = 8;
const MAX_MANIFEST_BYTES: usize = 64 * 1024 * 1024;
/// Most objects (remote) or partition files (local) accepted in one hive directory.
const HIVE_MAX_KEYS: usize = 10_000;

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
    validator: Option<RemoteValidator>,
    tail: Bytes,
    tail_start: u64,
    meta: Arc<FileMetaData>,
    bbox_cols: Option<BboxCols>,
    rg_bounds: Vec<SpatialBoundEvidence>,
    geometry_leaf: Option<usize>,
    datetime_leaf: Option<usize>,
    start_datetime_leaf: Option<usize>,
    end_datetime_leaf: Option<usize>,
    collection_leaf: Option<usize>,
    id_leaf: Option<usize>,
    asset_schema: AssetSchema,
    bounds_wgs84: SpatialBoundEvidence,
    prop_leaves: HashMap<String, usize>,
}

impl OpenedPartition {
    /// Read `ranges` (`(offset, len)`) pinned to this partition's revision: bytes covered by the
    /// cached tail are served directly from `self.tail`, and any ranges outside the cached tail
    /// are fetched via [`ByteStore::get_ranges_validated`] / [`ByteStore::get_range_validated`]
    /// using `self.validator`.
    pub(super) async fn read_ranges<S: ByteStore>(
        &self,
        io: &S,
        ranges: &[(u64, u64)],
        max_concurrency: usize,
    ) -> Result<Vec<Bytes>, CatalogError> {
        let mut results: Vec<Bytes> = vec![Bytes::new(); ranges.len()];
        let mut uncached_slots: Vec<usize> = Vec::new();
        let mut uncached_ranges: Vec<(u64, u64)> = Vec::new();

        for (slot, &(start, len)) in ranges.iter().enumerate() {
            if len == 0 {
                continue;
            }
            let end = start.saturating_add(len);
            if start >= self.tail_start && end <= self.file_size {
                let s = (start - self.tail_start) as usize;
                let e = (end - self.tail_start) as usize;
                if e <= self.tail.len() {
                    results[slot] = self.tail.slice(s..e);
                    continue;
                }
            }
            uncached_slots.push(slot);
            uncached_ranges.push((start, len));
        }

        if uncached_ranges.is_empty() {
            return Ok(results);
        }

        if uncached_ranges.iter().all(|&(_, len)| u32::try_from(len).is_ok()) {
            let reqs: Vec<TileByteReq> = uncached_ranges
                .iter()
                .enumerate()
                .map(|(slot, &(offset, len))| TileByteReq {
                    slot,
                    offset,
                    len: len as u32,
                })
                .collect();
            let fetched = io
                .get_ranges_validated(&self.uri, &reqs, max_concurrency, self.validator.as_ref())
                .await?;
            for (slot, bytes) in uncached_slots.into_iter().zip(fetched) {
                results[slot] = bytes;
            }
        } else {
            for (slot, (offset, len)) in uncached_slots.into_iter().zip(uncached_ranges) {
                let resp = io
                    .get_range_validated(&self.uri, offset, len, self.validator.as_ref())
                    .await?;
                results[slot] = resp.bytes;
            }
        }
        Ok(results)
    }
}

struct PartitionSource {
    uri: String,
    bbox_wgs84: SpatialBoundEvidence,
    datetime_ns: Option<(i128, i128)>,
    collections: Option<Vec<String>>,
    properties_bounds: HashMap<String, ColumnStatSummary>,
    num_rows: Option<u64>,
}

struct CatalogEpochState {
    generation: u64,
    opened_partitions: Vec<tokio::sync::OnceCell<Arc<OpenedPartition>>>,
    query_cache: Mutex<BoundedQueryCache>,
}

impl CatalogEpochState {
    fn new(partition_count: usize) -> Self {
        Self {
            generation: next_cache_generation(),
            opened_partitions: (0..partition_count)
                .map(|_| tokio::sync::OnceCell::new())
                .collect(),
            query_cache: Mutex::new(BoundedQueryCache::new()),
        }
    }

    fn with_single_opened(opened: Arc<OpenedPartition>) -> Self {
        Self {
            generation: next_cache_generation(),
            opened_partitions: vec![tokio::sync::OnceCell::new_with(Some(opened))],
            query_cache: Mutex::new(BoundedQueryCache::new()),
        }
    }
}

#[derive(Clone)]
struct CurrentCatalogMetadata {
    bounds_wgs84: Option<[f64; 4]>,
    total_rows: usize,
    known_assets: Vec<String>,
}

impl CurrentCatalogMetadata {
    fn from_opened(part: &OpenedPartition) -> Self {
        let known_assets = match &part.asset_schema {
            AssetSchema::StructHrefs(list) => list.iter().map(|(n, _)| n.clone()).collect(),
            _ => Vec::new(),
        };
        Self {
            bounds_wgs84: part.bounds_wgs84.known_outer_bound(),
            total_rows: part.meta.num_rows.max(0) as usize,
            known_assets,
        }
    }
}

pub struct GeoparquetCatalog<S: ByteStore = CogStore> {
    io: Arc<S>,
    uri: String,
    is_remote: bool,
    kind: CatalogSourceKind,
    partitions: Vec<PartitionSource>,
    bounds_wgs84: SpatialBoundEvidence,
    total_rows: Option<usize>,
    known_assets: Vec<String>,
    /// Last-known metadata snapshot for single-file catalogs so `len()`, `bounds_wgs84()`,
    /// `asset_names()`, and `info_json()` never report an empty catalog between epoch rotation
    /// (`invalidate()` / `rotate_epoch_if_current()`) and the next partition reopen.
    last_known_single_file_meta: RwLock<Option<CurrentCatalogMetadata>>,
    opts: GeoparquetOptions,
    epoch: RwLock<Arc<CatalogEpochState>>,
}

impl<S: ByteStore> std::fmt::Debug for GeoparquetCatalog<S> {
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

impl<S: ByteStore> GeoparquetCatalog<S> {
    pub async fn open(
        io: Arc<S>,
        uri: impl Into<String>,
        mut opts: GeoparquetOptions,
    ) -> Result<Arc<Self>, CatalogError> {
        let uri = uri.into();
        cogzilla_io::check_uri_allowed(&uri)?;
        opts.scan_limit = opts.scan_limit.clamp(1, MAX_SCAN_LIMIT);
        let is_remote = uri_is_remote(&uri);

        if is_geoparquet_path(&uri) {
            let opened = open_parquet_partition(io.as_ref(), &uri).await?;
            let bounds_wgs84 = opened.bounds_wgs84;
            let total_rows = Some(opened.meta.num_rows.max(0) as usize);
            let known_assets = match &opened.asset_schema {
                AssetSchema::StructHrefs(list) => {
                    list.iter().map(|(n, _)| n.clone()).collect()
                }
                _ => Vec::new(),
            };
            let part = PartitionSource {
                uri: uri.clone(),
                bbox_wgs84: SpatialBoundEvidence::Unknown,
                datetime_ns: None,
                collections: None,
                properties_bounds: HashMap::new(),
                num_rows: total_rows.map(|n| n as u64),
            };
            let last_known = CurrentCatalogMetadata::from_opened(&opened);
            return Ok(Arc::new(Self {
                io,
                uri,
                is_remote,
                kind: CatalogSourceKind::SingleFile,
                partitions: vec![part],
                bounds_wgs84,
                total_rows,
                known_assets,
                last_known_single_file_meta: RwLock::new(Some(last_known)),
                opts,
                epoch: RwLock::new(Arc::new(CatalogEpochState::with_single_opened(opened))),
            }));
        }

        let is_local_dir = !is_remote
            && std::path::Path::new(uri.strip_prefix("file://").unwrap_or(&uri)).is_dir();
        let is_hive_dir = uri.ends_with('/') || is_local_dir;
        if is_hive_dir {
            // One more than the limit is requested so a directory over the limit is refused
            // instead of being opened with some of its partitions missing.
            let keys = if is_local_dir {
                collect_local_hive_keys(&uri, HIVE_MAX_KEYS + 1)?
            } else {
                io.list_prefix(&uri, HIVE_MAX_KEYS + 1).await?
            };
            if keys.len() > HIVE_MAX_KEYS {
                return Err(CatalogError::BadRequest(format!(
                    "hive directory lists more than {HIVE_MAX_KEYS} objects; point the catalog at a narrower prefix or a manifest"
                )));
            }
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
                    bbox_wgs84: SpatialBoundEvidence::Unknown,
                    datetime_ns: dt_ns,
                    collections: cols,
                    properties_bounds: prop_bounds,
                    num_rows: None,
                });
            }
            let bounds_wgs84 = union_partition_bounds(&partitions);
            let partition_count = partitions.len();
            return Ok(Arc::new(Self {
                io,
                uri,
                is_remote,
                kind: CatalogSourceKind::HivePrefix,
                partitions,
                bounds_wgs84,
                total_rows: None,
                known_assets: Vec::new(),
                last_known_single_file_meta: RwLock::new(None),
                opts,
                epoch: RwLock::new(Arc::new(CatalogEpochState::new(partition_count))),
            }));
        }

        // JSON partition manifest or pure-Rust Iceberg metadata.json
        let raw_bytes = io.get_bytes_capped(&uri, MAX_MANIFEST_BYTES).await?;
        let val: Value = serde_json::from_slice(&raw_bytes).map_err(|e| {
            CatalogError::BadRequest(format!("invalid GeoParquet manifest JSON at {uri:?}: {e}"))
        })?;

        let (kind, partitions, manifest_bounds, known_assets) = if is_iceberg_metadata(&val) {
            let parts = parse_iceberg_metadata(io.as_ref(), &uri, is_remote, &val).await?;
            (CatalogSourceKind::IcebergMetadata, parts, None, Vec::new())
        } else if val.get("partitions").and_then(Value::as_array).is_some() {
            parse_json_manifest(&uri, is_remote, &val)?
        } else {
            return Err(CatalogError::BadRequest(format!(
                "unrecognized GeoParquet catalog format at {uri:?} (expected .parquet, JSON partition manifest, Hive prefix, or Iceberg metadata.json)"
            )));
        };

        let bounds_wgs84 = match manifest_bounds {
            Some(b) => SpatialBoundEvidence::KnownOuterBound(b),
            None => union_partition_bounds(&partitions),
        };
        let total_rows = sum_partition_rows(&partitions);
        let partition_count = partitions.len();

        Ok(Arc::new(Self {
            io,
            uri,
            is_remote,
            kind,
            partitions,
            bounds_wgs84,
            total_rows,
            known_assets,
            last_known_single_file_meta: RwLock::new(None),
            opts,
            epoch: RwLock::new(Arc::new(CatalogEpochState::new(partition_count))),
        }))
    }

    pub fn uri(&self) -> &str {
        &self.uri
    }

    pub fn partition_count(&self) -> usize {
        self.partitions.len()
    }

    fn current_epoch(&self) -> Arc<CatalogEpochState> {
        Arc::clone(&self.epoch.read().unwrap_or_else(|e| e.into_inner()))
    }

    pub fn invalidate(&self) {
        let next = Arc::new(CatalogEpochState::new(self.partitions.len()));
        *self.epoch.write().unwrap_or_else(|e| e.into_inner()) = next;
    }

    /// Number of RowGroups whose footer statistics intersect `wgs84_bbox` (across opened partitions).
    pub fn surviving_row_group_indices(&self, wgs84_bbox: [f64; 4]) -> Vec<usize> {
        let epoch = self.current_epoch();
        let Some(part) = epoch.opened_partitions.first().and_then(|slot| slot.get()) else {
            return Vec::new();
        };
        surviving_rgs_in_partition(part, wgs84_bbox, None, &[], None)
    }

    fn rotate_epoch_if_current(
        &self,
        observed_epoch: &Arc<CatalogEpochState>,
        part_idx: usize,
        stale: &Arc<OpenedPartition>,
    ) {
        let mut epoch_guard = self.epoch.write().unwrap_or_else(|e| e.into_inner());
        if !Arc::ptr_eq(&*epoch_guard, observed_epoch) {
            return;
        }
        let is_still_current = epoch_guard
            .opened_partitions
            .get(part_idx)
            .and_then(|slot| slot.get())
            .is_some_and(|cur| Arc::ptr_eq(cur, stale));
        if is_still_current {
            *epoch_guard = Arc::new(CatalogEpochState::new(self.partitions.len()));
        }
    }

    async fn ensure_partition_opened(
        &self,
        epoch: &Arc<CatalogEpochState>,
        part_idx: usize,
    ) -> Result<Arc<OpenedPartition>, CatalogError> {
        let slot = &epoch.opened_partitions[part_idx];
        let opened = slot
            .get_or_try_init(|| async {
                let part = &self.partitions[part_idx];
                check_child_uri_allowed(self.is_remote, &part.uri)?;
                let opened = open_parquet_partition(self.io.as_ref(), &part.uri).await?;
                if self.kind == CatalogSourceKind::SingleFile && part_idx == 0 {
                    *self
                        .last_known_single_file_meta
                        .write()
                        .unwrap_or_else(|e| e.into_inner()) =
                        Some(CurrentCatalogMetadata::from_opened(&opened));
                }
                Ok::<_, CatalogError>(opened)
            })
            .await?;
        Ok(Arc::clone(opened))
    }

    fn current_metadata(&self) -> CurrentCatalogMetadata {
        if self.kind == CatalogSourceKind::SingleFile {
            let epoch = self.current_epoch();
            if let Some(part) = epoch.opened_partitions.first().and_then(|slot| slot.get()) {
                return CurrentCatalogMetadata::from_opened(part);
            }
            if let Some(last) = self
                .last_known_single_file_meta
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .clone()
            {
                return last;
            }
        }
        CurrentCatalogMetadata {
            bounds_wgs84: self.bounds_wgs84.known_outer_bound(),
            total_rows: self.total_rows.unwrap_or(self.partitions.len()),
            known_assets: self.known_assets.clone(),
        }
    }
}

impl<S: ByteStore> SceneCatalog for GeoparquetCatalog<S> {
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
            let wgs84_bbox = q.wgs84_bbox.unwrap_or_else(|| {
                let (west, south) = mercator_to_lonlat_deg(q.bbox_3857[0], q.bbox_3857[1]);
                let (east, north) = mercator_to_lonlat_deg(q.bbox_3857[2], q.bbox_3857[3]);
                [west, south, east, north]
            });
            self.query_scenes_wgs84_with_opts(wgs84_bbox, q.grid, q)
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
                    &CatalogQuery {
                        allow_coverage_pruning: grid.is_some(),
                        ..Default::default()
                    },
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
        self.current_metadata().bounds_wgs84
    }

    fn asset_names(&self) -> Vec<String> {
        self.current_metadata().known_assets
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
        let meta = self.current_metadata();
        let mut info = serde_json::json!({
            "bounds": meta.bounds_wgs84,
            "crs": "http://www.opengis.net/def/crs/EPSG/0/4326",
            "minzoom": 0,
            "maxzoom": 24,
            "mosaic_tilematrixset": "WebMercatorQuad",
            "mosaic_minzoom": 0,
            "mosaic_maxzoom": 24,
            "backend": kind_str,
            "partitions": self.partitions.len(),
            "scenes": meta.total_rows,
        });
        if !meta.known_assets.is_empty()
            && let Some(obj) = info.as_object_mut()
        {
            obj.insert("assets".into(), serde_json::json!(meta.known_assets));
        }
        info
    }

    fn len(&self) -> usize {
        self.current_metadata().total_rows
    }

    fn cache_generation(&self) -> u64 {
        self.current_epoch().generation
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

#[cfg(test)]
mod unit_tests {
    use super::test_fixtures::{RichStacRow, build_custom_stac_geoparquet, build_rich_stac_geoparquet};
    use super::*;
    use crate::catalog::{CatalogQuery, DatetimeRange, wgs84_bbox_to_3857};
    use crate::datetime::parse_rfc3339_to_utc_ns;
    use cogzilla_io::MemoryByteStore;

    #[test]
    fn is_geoparquet_catalog_uri_classifies_supported_and_unsupported_uris() {
        // Direct parquet / geoparquet paths (case-insensitive, with query/fragment/whitespace)
        assert!(is_geoparquet_catalog_uri("s3://bucket/items.parquet"));
        assert!(is_geoparquet_catalog_uri("https://example.com/items.geoparquet?sig=abc#frag"));
        assert!(is_geoparquet_catalog_uri("  /data/ITEMS.PARQUET  "));

        // Hive directory prefixes (trailing slash)
        assert!(is_geoparquet_catalog_uri("s3://bucket/hive/"));
        assert!(is_geoparquet_catalog_uri("mem://hive/?list-type=2"));
        assert!(is_geoparquet_catalog_uri("/var/data/partitions/"));

        // Iceberg metadata.json
        assert!(is_geoparquet_catalog_uri("metadata.json"));
        assert!(is_geoparquet_catalog_uri("s3://bucket/table/metadata/metadata.json"));
        assert!(is_geoparquet_catalog_uri("https://example.com/iceberg/METADATA.JSON?v=2#top"));

        // Unsupported / non-geoparquet URIs
        assert!(!is_geoparquet_catalog_uri(""));
        assert!(!is_geoparquet_catalog_uri("s3://bucket/catalog.json"));
        assert!(!is_geoparquet_catalog_uri("s3://bucket/stac-metadata.json"));
        assert!(!is_geoparquet_catalog_uri("s3://bucket/scene.tif"));
        assert!(!is_geoparquet_catalog_uri("s3://bucket/hive"));
    }

    #[test]
    fn geoparquet_options_default_values() {
        let opts = GeoparquetOptions::default();
        assert!(opts.assets.is_empty());
        assert_eq!(opts.scan_limit, DEFAULT_SCAN_LIMIT);
        assert!(!opts.sort_by_datetime);
        assert!(opts.collections.is_empty());
    }

    #[tokio::test]
    async fn open_clamps_scan_limit_and_reports_single_file_metadata_and_debug() {
        let ts = parse_rfc3339_to_utc_ns("2025-02-01T00:00:00Z").unwrap().0 / 1_000_000;
        let (pfile, _) = build_rich_stac_geoparquet(
            &[
                vec![RichStacRow {
                    id: "a",
                    collection: "s2",
                    bbox: [-10.0, -5.0, 10.0, 5.0],
                    datetime_ms: ts as i64,
                    cloud_cover: 1.0,
                    platform: "s2a",
                    red_href: "https://cdn.example/a_red.tif",
                    nir_href: "https://cdn.example/a_nir.tif",
                }],
                vec![RichStacRow {
                    id: "b",
                    collection: "s2",
                    bbox: [20.0, 10.0, 30.0, 20.0],
                    datetime_ms: ts as i64,
                    cloud_cover: 2.0,
                    platform: "s2b",
                    red_href: "https://cdn.example/b_red.tif",
                    nir_href: "https://cdn.example/b_nir.tif",
                }],
            ],
            false,
        );
        let store = Arc::new(MemoryByteStore::new());
        store.insert("mem://single/items.parquet", pfile);

        let cat_low = GeoparquetCatalog::open(
            Arc::clone(&store),
            "mem://single/items.parquet",
            GeoparquetOptions {
                scan_limit: 0,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(cat_low.opts.scan_limit, 1);

        let cat_high = GeoparquetCatalog::open(
            Arc::clone(&store),
            "mem://single/items.parquet",
            GeoparquetOptions {
                scan_limit: MAX_SCAN_LIMIT + 500,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(cat_high.opts.scan_limit, MAX_SCAN_LIMIT);

        assert_eq!(cat_high.uri(), "mem://single/items.parquet");
        assert_eq!(cat_high.partition_count(), 1);
        assert_eq!(cat_high.len(), 2);
        assert_eq!(cat_high.bounds_wgs84(), Some([-10.0, -5.0, 30.0, 20.0]));
        assert_eq!(
            cat_high.asset_names(),
            vec!["red".to_string(), "nir".to_string()]
        );
        assert!(cat_high.supports_named_assets());

        // Sync stub always returns empty vec
        assert!(cat_high.query_bbox_3857(0.0, 0.0, 100.0, 100.0).is_empty());

        // info_json reflects single-file backend, bounds, partitions, scenes, and assets
        let info = cat_high.info_json();
        assert_eq!(info["backend"], "geoparquet");
        assert_eq!(info["partitions"], 1);
        assert_eq!(info["scenes"], 2);
        assert_eq!(info["assets"], serde_json::json!(["red", "nir"]));
        assert_eq!(info["bounds"], serde_json::json!([-10.0, -5.0, 30.0, 20.0]));

        // Distinct instances have distinct cache generations; invalidate allocates a fresh generation
        let g_low = cat_low.cache_generation();
        let g_high = cat_high.cache_generation();
        assert_ne!(g_low, g_high);
        cat_high.invalidate();
        assert_ne!(cat_high.cache_generation(), g_high);
        assert_ne!(cat_high.cache_generation(), g_low);

        // Debug representation includes struct name and key fields
        let dbg = format!("{cat_high:?}");
        assert!(dbg.contains("GeoparquetCatalog"));
        assert!(dbg.contains("mem://single/items.parquet"));
        assert!(dbg.contains("partition_count"));
    }

    #[tokio::test]
    async fn open_rejects_invalid_and_unrecognized_manifest_json() {
        let store = Arc::new(MemoryByteStore::new());
        store.insert("mem://bad/corrupt.json", b"{not valid json".to_vec());
        store.insert("mem://bad/unknown.json", br#"{"hello": "world"}"#.to_vec());

        let err_corrupt = GeoparquetCatalog::open(
            Arc::clone(&store),
            "mem://bad/corrupt.json",
            GeoparquetOptions::default(),
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err_corrupt, CatalogError::BadRequest(ref msg) if msg.contains("invalid GeoParquet manifest JSON")),
            "unexpected error: {err_corrupt:?}"
        );

        let err_unknown = GeoparquetCatalog::open(
            Arc::clone(&store),
            "mem://bad/unknown.json",
            GeoparquetOptions::default(),
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err_unknown, CatalogError::BadRequest(ref msg) if msg.contains("unrecognized GeoParquet catalog format")),
            "unexpected error: {err_unknown:?}"
        );
    }

    #[tokio::test]
    async fn info_json_and_metadata_for_manifest_hive_and_iceberg_backends() {
        let (pfile, _) = build_custom_stac_geoparquet(&[(
            [-2.0, -2.0, 2.0, 2.0],
            "https://cdn.example/tile.tif",
        )]);
        let store = Arc::new(MemoryByteStore::new());
        store.insert("mem://cat/p0.parquet", pfile.clone());
        store.insert("mem://cat/p1.parquet", pfile.clone());

        // 1. JSON manifest: unions partition bounds, sums num_rows, omits assets when empty,
        //    and surviving_row_group_indices is empty before lazy open.
        let manifest = serde_json::json!({
            "partitions": [
                { "href": "p0.parquet", "bbox": [-10.0, -5.0, 0.0, 5.0], "num_rows": 3 },
                { "href": "p1.parquet", "bbox": [5.0, 0.0, 20.0, 15.0], "num_rows": 7 }
            ]
        });
        store.insert("mem://cat/manifest.json", serde_json::to_vec(&manifest).unwrap());

        let m_cat = GeoparquetCatalog::open(
            Arc::clone(&store),
            "mem://cat/manifest.json",
            GeoparquetOptions::default(),
        )
        .await
        .unwrap();
        assert_eq!(m_cat.partition_count(), 2);
        assert_eq!(m_cat.len(), 10);
        assert_eq!(m_cat.bounds_wgs84(), Some([-10.0, -5.0, 20.0, 15.0]));
        assert!(m_cat.asset_names().is_empty());
        assert!(
            m_cat.surviving_row_group_indices([-5.0, -5.0, 5.0, 5.0]).is_empty(),
            "lazy unopened manifest partition has no opened row groups yet"
        );
        let m_info = m_cat.info_json();
        assert_eq!(m_info["backend"], "geoparquet-manifest");
        assert_eq!(m_info["partitions"], 2);
        assert_eq!(m_info["scenes"], 10);
        assert!(m_info.get("assets").is_none());

        // 2. Hive prefix: ignores non-parquet files, reports geoparquet-hive backend,
        //    and falls back to partition_count() for len() when total_rows is None.
        store.insert("mem://hive/year=2025/_SUCCESS", Vec::new());
        store.insert("mem://hive/year=2025/README.txt", b"ignore me".to_vec());
        store.insert("mem://hive/year=2025/part-0.parquet", pfile.clone());
        store.insert("mem://hive/year=2026/part-1.geoparquet", pfile);

        let h_cat = GeoparquetCatalog::open(
            Arc::clone(&store),
            "mem://hive/",
            GeoparquetOptions::default(),
        )
        .await
        .unwrap();
        assert_eq!(h_cat.partition_count(), 2);
        assert_eq!(h_cat.len(), 2);
        assert_eq!(h_cat.bounds_wgs84(), None);
        let h_info = h_cat.info_json();
        assert_eq!(h_info["backend"], "geoparquet-hive");
        assert_eq!(h_info["partitions"], 2);
        assert_eq!(h_info["scenes"], 2);

        // 3. Iceberg metadata.json (empty table with no snapshots -> 0 partitions, iceberg backend)
        let iceberg_meta = serde_json::json!({
            "format-version": 2,
            "location": "mem://iceberg",
            "snapshots": []
        });
        store.insert(
            "mem://iceberg/metadata/metadata.json",
            serde_json::to_vec(&iceberg_meta).unwrap(),
        );
        let i_cat = GeoparquetCatalog::open(
            Arc::clone(&store),
            "mem://iceberg/metadata/metadata.json",
            GeoparquetOptions::default(),
        )
        .await
        .unwrap();
        assert_eq!(i_cat.partition_count(), 0);
        assert_eq!(i_cat.len(), 0);
        assert_eq!(i_cat.info_json()["backend"], "iceberg-geoparquet");
    }

    #[tokio::test]
    async fn scene_catalog_3857_async_methods_convert_bbox_and_handle_open_datetime_range() {
        let ts_jan = parse_rfc3339_to_utc_ns("2025-01-15T12:00:00Z").unwrap().0 / 1_000_000;
        let ts_jul = parse_rfc3339_to_utc_ns("2025-07-15T12:00:00Z").unwrap().0 / 1_000_000;

        let (pfile, _) = build_rich_stac_geoparquet(
            &[vec![
                RichStacRow {
                    id: "jan_scene",
                    collection: "s2",
                    bbox: [0.0, 0.0, 5.0, 5.0],
                    datetime_ms: ts_jan as i64,
                    cloud_cover: 5.0,
                    platform: "s2a",
                    red_href: "https://cdn.example/jan_red.tif",
                    nir_href: "https://cdn.example/jan_nir.tif",
                },
                RichStacRow {
                    id: "jul_scene",
                    collection: "s2",
                    bbox: [0.0, 0.0, 5.0, 5.0],
                    datetime_ms: ts_jul as i64,
                    cloud_cover: 5.0,
                    platform: "s2b",
                    red_href: "https://cdn.example/jul_red.tif",
                    nir_href: "https://cdn.example/jul_nir.tif",
                },
            ]],
            false,
        );
        let store = Arc::new(MemoryByteStore::new());
        store.insert("mem://s3857/items.parquet", pfile);

        let cat = GeoparquetCatalog::open(
            Arc::clone(&store),
            "mem://s3857/items.parquet",
            GeoparquetOptions {
                assets: vec!["red".into()],
                ..Default::default()
            },
        )
        .await
        .unwrap();

        let bbox_3857 = wgs84_bbox_to_3857([1.0, 1.0, 4.0, 4.0]);

        // query_bbox_3857_async returns both scenes without coverage grid
        let hrefs = cat
            .query_bbox_3857_async(bbox_3857[0], bbox_3857[1], bbox_3857[2], bbox_3857[3], None)
            .await
            .unwrap();
        assert_eq!(
            hrefs,
            vec![
                "https://cdn.example/jan_red.tif",
                "https://cdn.example/jul_red.tif"
            ]
        );

        // query_scenes_3857_async returns full CatalogScene records
        let scenes = cat
            .query_scenes_3857_async(&CatalogQuery {
                bbox_3857,
                assets: vec!["nir".into()],
                ..Default::default()
            })
            .await
            .unwrap();
        let ids: Vec<_> = scenes.iter().filter_map(|s| s.id.as_deref()).collect();
        assert_eq!(ids, vec!["jan_scene", "jul_scene"]);
        assert_eq!(
            scenes[0].assets.get("nir").map(String::as_str),
            Some("https://cdn.example/jan_nir.tif")
        );

        // query_bbox_3857_in_datetime_async with unbounded range returns all matching scenes
        let open_range = DatetimeRange {
            start_ns: None,
            end_ns: None,
        };
        let all_dt = cat
            .query_bbox_3857_in_datetime_async(
                bbox_3857[0],
                bbox_3857[1],
                bbox_3857[2],
                bbox_3857[3],
                &open_range,
                None,
            )
            .await
            .unwrap();
        assert_eq!(all_dt.len(), 2);

        // Bounded range restricts to July scene only
        let jul_only = DatetimeRange::parse("2025-06-01T00:00:00Z/2025-08-01T00:00:00Z").unwrap();
        let filtered = cat
            .query_bbox_3857_in_datetime_async(
                bbox_3857[0],
                bbox_3857[1],
                bbox_3857[2],
                bbox_3857[3],
                &jul_only,
                None,
            )
            .await
            .unwrap();
        assert_eq!(filtered.len(), 1);
        assert!(filtered[0].contains("jul_"));
    }

    #[tokio::test]
    async fn query_scenes_3857_async_honors_wgs84_bbox_for_polar_scenes_1884() {
        let (pfile, _) = build_custom_stac_geoparquet(&[
            ([-20.0, 86.0, 20.0, 88.0], "https://cdn.example/north_polar.tif"),
            ([-20.0, -88.0, 20.0, -86.0], "https://cdn.example/south_polar.tif"),
            ([-10.0, 40.0, 10.0, 45.0], "https://cdn.example/mid_lat.tif"),
        ]);
        let store = Arc::new(MemoryByteStore::new());
        store.insert("mem://polar/items.parquet", pfile);

        let cat = GeoparquetCatalog::open(
            Arc::clone(&store),
            "mem://polar/items.parquet",
            GeoparquetOptions {
                assets: vec!["visual".into()],
                ..Default::default()
            },
        )
        .await
        .unwrap();

        // Without wgs84_bbox, Web Mercator clamping at ±85.051129° misses polar scenes.
        let clamped_north = cat
            .query_scenes_3857_async(&CatalogQuery {
                bbox_3857: wgs84_bbox_to_3857([0.0, 87.0, 0.0, 87.0]),
                ..Default::default()
            })
            .await
            .unwrap();
        assert!(clamped_north.is_empty());

        // With wgs84_bbox set, north and south polar point & bbox queries hit cleanly.
        let north_pt = cat
            .query_scenes_3857_async(&CatalogQuery {
                bbox_3857: wgs84_bbox_to_3857([0.0, 87.0, 0.0, 87.0]),
                wgs84_bbox: Some([0.0, 87.0, 0.0, 87.0]),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(north_pt.len(), 1);
        assert_eq!(
            north_pt[0].assets.get("visual").map(String::as_str),
            Some("https://cdn.example/north_polar.tif")
        );

        let south_box = cat
            .query_scenes_3857_async(&CatalogQuery {
                bbox_3857: wgs84_bbox_to_3857([-10.0, -87.5, 10.0, -86.5]),
                wgs84_bbox: Some([-10.0, -87.5, 10.0, -86.5]),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(south_box.len(), 1);
        assert_eq!(
            south_box[0].assets.get("visual").map(String::as_str),
            Some("https://cdn.example/south_polar.tif")
        );

        // Mid-latitude control
        let mid = cat
            .query_scenes_3857_async(&CatalogQuery {
                bbox_3857: wgs84_bbox_to_3857([0.0, 42.0, 0.0, 42.0]),
                wgs84_bbox: Some([0.0, 42.0, 0.0, 42.0]),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(mid.len(), 1);
        assert_eq!(
            mid[0].assets.get("visual").map(String::as_str),
            Some("https://cdn.example/mid_lat.tif")
        );

        // Non-intersecting polar query returns empty.
        let miss = cat
            .query_scenes_3857_async(&CatalogQuery {
                bbox_3857: wgs84_bbox_to_3857([50.0, 86.5, 60.0, 87.5]),
                wgs84_bbox: Some([50.0, 86.5, 60.0, 87.5]),
                ..Default::default()
            })
            .await
            .unwrap();
        assert!(miss.is_empty());
    }
}
