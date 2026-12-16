//! Serverless STAC-GeoParquet mosaic catalog backend (`#716`, `#780`).
//!
//! Supports:
//! - Single-file `.parquet` / `.geoparquet` (1-RTT speculative suffix footer open)
//! - Partitioned STAC-GeoParquet JSON manifests (`{"partitions": [...]}`)
//! - Hive-style partitioned prefixes (`year=/month=/mgrs=/collection=...`)
//! - Pure-Rust Apache Iceberg JSON `metadata.json` snapshot tables (no `apache-avro` dep)
//!
//! Prunes non-matching partitions and RowGroups using `bbox`, `datetime`, `collections`,
//! and CQL2 predicates (`Cql2Filter`) via `parqour::ColumnStats` +
//! `ColumnOrder::TypeDefinedOrder`, projects only needed columns, extracts multi-asset
//! [`CatalogScene`]s, enforces `cogzilla_io::check_uri_allowed` + remote-local SSRF guards
//! on every manifest/partition/asset URI, and stops scanning once pixel [`crate::coverage::Coverage`] is full.

mod decode;
#[cfg(test)]
mod filter_tests;
mod partitions;
mod query;
#[cfg(any(test, feature = "test-fixtures"))]
#[doc(hidden)]
pub mod test_fixtures;
#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::sync::{Arc, Mutex, RwLock};

#[cfg(not(target_arch = "wasm32"))]
use crate::coverage::SampleGrid;
#[cfg(not(target_arch = "wasm32"))]
use cogzilla_io::CogStore;
use cogzilla_io::{ByteStore, Bytes};
#[cfg(not(target_arch = "wasm32"))]
use cogzilla_proj::mercator_to_lonlat_deg;
pub use cogzilla_rt::uri::is_geoparquet_path;
pub use decode::decoded_column_to_row_values_with_dt;
use parqour::geoparquet::{BboxCols, SpatialBoundEvidence};
use parqour::{FileMetaData, ParquetFile};
use serde_json::Value;

use crate::CatalogError;
#[cfg(not(target_arch = "wasm32"))]
use crate::catalog::{
    CatalogFuture, CatalogQuery, CatalogScene, SceneCatalog, next_cache_generation,
};
use crate::cql2::ColumnStatSummary;

use decode::AssetSchema;
use partitions::{
    check_child_uri_allowed, collect_local_hive_keys, is_iceberg_metadata, open_parquet_partition,
    parse_hive_partition_metadata, parse_iceberg_metadata, parse_json_manifest, resolve_child_uri,
    sum_partition_rows, union_partition_bounds, uri_is_remote,
};
use query::{BoundedQueryCache, surviving_rgs_in_partition};
pub use query::{SceneExtent, normalize_query_bbox, query_geoparquet_extents};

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

#[derive(Clone, Copy)]
struct FilterColumn {
    leaf: usize,
    // For a group, a descendant leaf witnesses presence at this definition
    // level. Its own statistics describe the child, never the group.
    group_def: Option<u16>,
}

impl FilterColumn {
    fn value(leaf: usize) -> Self {
        Self {
            leaf,
            group_def: None,
        }
    }
}

struct OpenedPartition {
    tail: cogzilla_io::PinnedTailReader,
    file: ParquetFile,
    bbox_cols: Option<BboxCols>,
    spherical_edges: bool,
    rg_bounds: Vec<SpatialBoundEvidence>,
    geometry_leaf: Option<usize>,
    datetime_leaf: Option<usize>,
    start_datetime_leaf: Option<usize>,
    end_datetime_leaf: Option<usize>,
    collection_leaf: Option<usize>,
    id_leaf: Option<usize>,
    asset_schema: AssetSchema,
    bounds_wgs84: SpatialBoundEvidence,
    filter_columns: HashMap<String, FilterColumn>,
}

impl OpenedPartition {
    /// Parsed Parquet footer of this partition.
    pub(super) fn meta(&self) -> &FileMetaData {
        self.file.metadata()
    }

    /// Read `ranges` (`(offset, len)`) pinned to this partition's revision via [`PinnedTailReader`].
    pub(super) async fn read_ranges<S: ByteStore>(
        &self,
        io: &S,
        ranges: &[(u64, u64)],
        max_concurrency: usize,
    ) -> Result<Vec<Bytes>, CatalogError> {
        Ok(self
            .tail
            .read_ranges(io, ranges, max_concurrency, None)
            .await?)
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
    #[cfg(not(target_arch = "wasm32"))]
    generation: u64,
    opened_partitions: Vec<tokio::sync::OnceCell<Arc<OpenedPartition>>>,
    query_cache: Mutex<BoundedQueryCache>,
}

impl CatalogEpochState {
    fn new(partition_count: usize) -> Self {
        Self {
            #[cfg(not(target_arch = "wasm32"))]
            generation: next_cache_generation(),
            opened_partitions: (0..partition_count)
                .map(|_| tokio::sync::OnceCell::new())
                .collect(),
            query_cache: Mutex::new(BoundedQueryCache::new()),
        }
    }

    fn with_single_opened(opened: Arc<OpenedPartition>) -> Self {
        Self {
            #[cfg(not(target_arch = "wasm32"))]
            generation: next_cache_generation(),
            opened_partitions: vec![tokio::sync::OnceCell::new_with(Some(opened))],
            query_cache: Mutex::new(BoundedQueryCache::new()),
        }
    }
}

#[derive(Clone)]
#[cfg(not(target_arch = "wasm32"))]
struct CurrentCatalogMetadata {
    bounds_wgs84: Option<[f64; 4]>,
    total_rows: usize,
    known_assets: Vec<String>,
}

#[cfg(not(target_arch = "wasm32"))]
impl CurrentCatalogMetadata {
    fn from_opened(part: &OpenedPartition) -> Self {
        let known_assets = match &part.asset_schema {
            AssetSchema::StructHrefs(list) => list.iter().map(|(n, _)| n.clone()).collect(),
            _ => Vec::new(),
        };
        Self {
            bounds_wgs84: part.bounds_wgs84.known_outer_bound(),
            total_rows: usize::try_from(part.meta().num_rows()).unwrap_or(usize::MAX),
            known_assets,
        }
    }
}

struct CatalogState {
    current_epoch: Arc<CatalogEpochState>,
    /// Single-file metadata retained across epoch rotations until the current epoch reopens.
    #[cfg(not(target_arch = "wasm32"))]
    last_known_metadata: Option<CurrentCatalogMetadata>,
}

pub struct GeoparquetCatalog<
    #[cfg(not(target_arch = "wasm32"))] S: ByteStore = CogStore,
    #[cfg(target_arch = "wasm32")] S: ByteStore,
> {
    io: Arc<S>,
    uri: String,
    is_remote: bool,
    kind: CatalogSourceKind,
    partitions: Vec<PartitionSource>,
    bounds_wgs84: SpatialBoundEvidence,
    total_rows: Option<usize>,
    known_assets: Vec<String>,
    opts: GeoparquetOptions,
    state: RwLock<CatalogState>,
}

impl<S: ByteStore> std::fmt::Debug for GeoparquetCatalog<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GeoparquetCatalog")
            .field("uri", &self.uri)
            .field("kind", &self.kind)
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
            let total_rows = Some(usize::try_from(opened.meta().num_rows()).unwrap_or(usize::MAX));
            let known_assets = match &opened.asset_schema {
                AssetSchema::StructHrefs(list) => list.iter().map(|(n, _)| n.clone()).collect(),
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
            #[cfg(not(target_arch = "wasm32"))]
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
                opts,
                state: RwLock::new(CatalogState {
                    current_epoch: Arc::new(CatalogEpochState::with_single_opened(opened)),
                    #[cfg(not(target_arch = "wasm32"))]
                    last_known_metadata: Some(last_known),
                }),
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
            partitions::infer_hive_types(
                partitions
                    .iter_mut()
                    .map(|part| &mut part.properties_bounds),
            );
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
                opts,
                state: RwLock::new(CatalogState {
                    current_epoch: Arc::new(CatalogEpochState::new(partition_count)),
                    #[cfg(not(target_arch = "wasm32"))]
                    last_known_metadata: None,
                }),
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
            opts,
            state: RwLock::new(CatalogState {
                current_epoch: Arc::new(CatalogEpochState::new(partition_count)),
                #[cfg(not(target_arch = "wasm32"))]
                last_known_metadata: None,
            }),
        }))
    }

    pub fn uri(&self) -> &str {
        &self.uri
    }

    pub fn partition_count(&self) -> usize {
        self.partitions.len()
    }

    fn current_epoch(&self) -> Arc<CatalogEpochState> {
        let state = self.state.read().unwrap_or_else(|e| e.into_inner());
        Arc::clone(&state.current_epoch)
    }

    pub fn invalidate(&self) {
        let next = Arc::new(CatalogEpochState::new(self.partitions.len()));
        let mut state = self.state.write().unwrap_or_else(|e| e.into_inner());
        state.current_epoch = next;
    }

    /// Number of RowGroups whose footer statistics intersect `wgs84_bbox` (across opened partitions).
    pub fn surviving_row_group_indices(&self, wgs84_bbox: [f64; 4]) -> Vec<usize> {
        let epoch = self.current_epoch();
        let Some(part) = epoch.opened_partitions.first().and_then(|slot| slot.get()) else {
            return Vec::new();
        };
        let Some(wgs84_bbox) = query::normalize_query_bbox(wgs84_bbox) else {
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
        let mut state = self.state.write().unwrap_or_else(|e| e.into_inner());
        if !Arc::ptr_eq(&state.current_epoch, observed_epoch) {
            return;
        }
        let is_still_current = state
            .current_epoch
            .opened_partitions
            .get(part_idx)
            .and_then(|slot| slot.get())
            .is_some_and(|cur| Arc::ptr_eq(cur, stale));
        if is_still_current {
            state.current_epoch = Arc::new(CatalogEpochState::new(self.partitions.len()));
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
                #[cfg(not(target_arch = "wasm32"))]
                if self.kind == CatalogSourceKind::SingleFile && part_idx == 0 {
                    let mut state = self.state.write().unwrap_or_else(|e| e.into_inner());
                    if Arc::ptr_eq(&state.current_epoch, epoch) {
                        state.last_known_metadata =
                            Some(CurrentCatalogMetadata::from_opened(&opened));
                    }
                }
                Ok::<_, CatalogError>(opened)
            })
            .await?;
        Ok(Arc::clone(opened))
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn current_metadata(&self) -> CurrentCatalogMetadata {
        if self.kind == CatalogSourceKind::SingleFile {
            let state = self.state.read().unwrap_or_else(|e| e.into_inner());
            if let Some(last) = &state.last_known_metadata {
                return last.clone();
            }
        }
        CurrentCatalogMetadata {
            bounds_wgs84: self.bounds_wgs84.known_outer_bound(),
            total_rows: self.total_rows.unwrap_or(self.partitions.len()),
            known_assets: self.known_assets.clone(),
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl<S: ByteStore> SceneCatalog for GeoparquetCatalog<S> {
    fn supports_wrapped_bbox(&self) -> bool {
        true
    }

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
    ) -> CatalogFuture<'a, Vec<String>> {
        Box::pin(async move {
            let (west, south) = mercator_to_lonlat_deg(min_x, min_y);
            let (east, north) = mercator_to_lonlat_deg(max_x, max_y);
            self.query_wgs84([west, south, east, north], grid).await
        })
    }

    fn query_scenes_3857_async<'a>(
        &'a self,
        q: &'a CatalogQuery,
    ) -> CatalogFuture<'a, Vec<CatalogScene>> {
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
    ) -> CatalogFuture<'a, Vec<String>> {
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
mod unit_tests;
