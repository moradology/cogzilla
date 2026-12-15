use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, VecDeque};
use std::sync::Arc;

use crate::coverage::{
    Coverage, Polygon, SampleGrid, WkbDecodeError, decode_wkb_with_edges, walk_catalog_wkb,
};
use cogzilla_io::ByteStore;
use cogzilla_raster::Wgs84Extent;
use futures_util::stream::{FuturesUnordered, StreamExt};
use parqour::geoparquet::SpatialBoundEvidence;

use crate::CatalogError;
use crate::catalog::{CatalogQuery, CatalogScene};
use crate::cql2::{
    ColumnStatSummary, Cql2Filter, PropertyBound, PruneDecision, RowValue, scale_ts_to_ns,
    summary_from_parquet_stats,
};
use crate::datetime::{DatetimeRange, NS_PER_DAY, format_utc_ns_rfc3339};

use super::decode::{
    AssetSchema, decode_datetime_intervals_column, decoded_column_to_row_values,
    decoded_column_to_row_values_with_dt, extract_row_assets,
};
use super::partitions::{check_child_uri_allowed, open_parquet_partition_inner};
use super::{
    CatalogEpochState, CatalogSourceKind, FilterColumn, GeoparquetCatalog,
    MAX_CONCURRENT_FOOTER_OPENS, MAX_SCAN_LIMIT, OpenedPartition, PartitionSource, QUERY_CACHE_CAP,
};

type ScannedRow = (Option<i128>, CatalogScene, Option<Vec<Polygon>>);

struct SceneCollector {
    scenes: Vec<CatalogScene>,
    cover: Option<Coverage>,
    contributing: usize,
    redundant: usize,
    max_redundant: usize,
    scan_limit: usize,
}

impl SceneCollector {
    fn new(cover: Option<Coverage>, scan_limit: usize) -> Self {
        let max_redundant = if scan_limit <= 1 {
            0
        } else {
            (scan_limit / 10).clamp(4, 16).min(scan_limit - 1)
        };
        Self {
            scenes: Vec::new(),
            cover,
            contributing: 0,
            redundant: 0,
            max_redundant,
            scan_limit,
        }
    }

    /// Push a scene, applying optional polygon-coverage pruning. Returns `true` when the scan
    /// limit or full coverage has been reached and the caller should stop early.
    fn push(&mut self, scene: CatalogScene, polys_opt: Option<&[Polygon]>) -> bool {
        let full = if let (Some(cov), Some(polys)) = (self.cover.as_mut(), polys_opt) {
            // Keep a bounded ordered prefix of redundant scenes (so a nodata hole in `A` can still
            // be filled by `B` before `C`), without letting deep stacks of edge-overlapping scenes
            // starve `scan_limit` and drop the full-tile scene `C`.
            if cov.add(polys) == 0 {
                if self.redundant < self.max_redundant {
                    self.redundant += 1;
                    self.scenes.push(scene);
                }
                return cov.is_full();
            }
            cov.is_full()
        } else {
            false
        };
        self.scenes.push(scene);
        self.contributing += 1;
        full || self.contributing >= self.scan_limit
    }
}

#[derive(Debug, Clone, Copy)]
struct RowGroupScanParams<'a> {
    wgs84_bbox: [f64; 4],
    dt_range: Option<DatetimeRange>,
    collections: &'a [String],
    cql_filter: Option<&'a Cql2Filter>,
    extra_props: &'a [String],
    wanted_assets: &'a [String],
    need_datetime: bool,
}

#[inline]
fn canonical_f64_bits(v: f64) -> u64 {
    if v == 0.0 {
        0.0f64.to_bits()
    } else {
        v.to_bits()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) struct QueryCacheKey {
    min_x_bits: u64,
    min_y_bits: u64,
    max_x_bits: u64,
    max_y_bits: u64,
    coverage_grid: Option<SampleGrid>,
    assets: Vec<String>,
    datetime: Option<DatetimeRange>,
    collections: Vec<String>,
    filter_canonical: Option<String>,
    scan_limit: usize,
    sort_by_datetime: bool,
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

pub(super) struct BoundedQueryCache {
    order: VecDeque<QueryCacheKey>,
    map: HashMap<QueryCacheKey, Vec<CatalogScene>>,
}

impl BoundedQueryCache {
    pub(super) fn new() -> Self {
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

impl FilterColumn {
    fn stats_leaf(self, part: &OpenedPartition) -> Option<usize> {
        // Child stats cannot prove group validity. RFC 3339 offsets make
        // lexical bounds unsafe after timestamp coercion.
        (self.group_def.is_none()
            && !super::decode::is_datetime_string_leaf(&part.meta().leaves()[self.leaf]))
        .then_some(self.leaf)
    }
}

fn decode_filter_columns<'a>(
    part: &OpenedPartition,
    cols: &parqour::DecodedRowGroup,
    projection: &[(&'a str, FilterColumn)],
    n_rows: usize,
    parse_dt_strings: bool,
) -> Result<HashMap<&'a str, Vec<RowValue>>, CatalogError> {
    let mut result = HashMap::new();
    for &(prop, column) in projection {
        let li = column.leaf;
        let dc = cols.column(li).ok_or_else(|| {
            CatalogError::BadRequest(format!(
                "missing decoded column for filter property {prop:?}"
            ))
        })?;
        let leaf = &part.meta().leaves()[li];
        // WKB is opaque to the scalar evaluator. Test its own validity, never
        // the derived scene extent or a covering bbox.
        let presence = column
            .group_def
            .or_else(|| (Some(li) == part.geometry_leaf).then_some(leaf.max_def_level()));
        let values = if let Some(level) = presence {
            let levels = dc.levels();
            let slots = dc.num_slots();
            if let Some(rep) = levels.rep_levels()
                && rep.len() < slots
            {
                return Err(CatalogError::BadRequest(format!(
                    "corrupt repetition levels for {prop:?}"
                )));
            }
            if let Some(def) = levels.def_levels()
                && def.len() < slots
            {
                return Err(CatalogError::BadRequest(format!(
                    "corrupt definition levels for {prop:?}"
                )));
            }
            (0..slots)
                .filter(|&i| levels.rep_levels().is_none_or(|rep| rep[i] == 0))
                .map(|i| {
                    if levels.def_levels().is_none_or(|def| def[i] >= level) {
                        RowValue::Present
                    } else {
                        RowValue::Null
                    }
                })
                .collect()
        } else if parse_dt_strings {
            decoded_column_to_row_values_with_dt(dc, leaf, n_rows, true)?
        } else {
            decoded_column_to_row_values(dc, leaf, n_rows)?
        };
        if values.len() != n_rows {
            return Err(CatalogError::BadRequest(format!(
                "column length mismatch for {prop:?}"
            )));
        }
        result.insert(prop, values);
    }
    Ok(result)
}

/// Lightweight scene footprint metadata returned by [`query_geoparquet_extents`]
/// for catalogs that may not carry STAC asset href columns (e.g. ML patch sampling).
#[derive(Debug, Clone)]
pub struct SceneExtent {
    pub id: String,
    pub bbox: [f64; 4],
    pub timestamp: Option<String>,
}

/// Read matching scene extents (`id`, WGS84 `bbox`, optional `timestamp`) from a single
/// GeoParquet file with revision-pinned range reads, row-group bbox & CQL2 statistics pruning,
/// lazy WKB fallback for null/non-finite bboxes, and strict CQL2 property validation.
pub async fn query_geoparquet_extents<S: ByteStore>(
    io: &S,
    uri: &str,
    query_bbox: Option<[f64; 4]>,
    cql2: Option<&Cql2Filter>,
) -> Result<Vec<SceneExtent>, CatalogError> {
    let query_bbox = match query_bbox {
        Some(bbox) => {
            let Some(bounds) = normalize_query_bbox(bbox) else {
                return Ok(Vec::new());
            };
            Some(bounds)
        }
        None => None,
    };
    let part = open_parquet_partition_inner(io, uri, false).await?;
    if part.bbox_cols.is_none() && part.geometry_leaf.is_none() {
        return Err(CatalogError::BadRequest(format!(
            "GeoParquet catalog {uri:?} has no bbox covering columns or WKB geometry column"
        )));
    }
    let id_leaf = part.id_leaf.or_else(|| {
        part.meta()
            .leaf_by_path(&["href"])
            .or_else(|| part.meta().leaf_by_path(&["patch_id"]))
            .map(|l| l.leaf_index())
    });
    let dt_leaf = part.datetime_leaf.or_else(|| {
        part.meta()
            .leaf_by_path(&["timestamp"])
            .map(|l| l.leaf_index())
    });

    let resolve_prop = |prop: &str| {
        part.filter_columns
            .get(prop)
            .copied()
            .or_else(|| match prop {
                "datetime" | "timestamp" => dt_leaf.map(FilterColumn::value),
                "id" => id_leaf.map(FilterColumn::value),
                _ => None,
            })
    };
    let mut projection = Vec::new();
    if let Some(filter) = cql2 {
        for prop in filter.referenced_properties() {
            if let Some(column) = resolve_prop(prop) {
                projection.push((prop.as_str(), column));
            } else {
                return Err(CatalogError::BadRequest(format!(
                    "--filter references property {prop:?} which is not present in catalog {uri:?}"
                )));
            }
        }
    }

    let mut scenes = Vec::new();
    let probe = cogzilla_io::current_cancel_probe();
    for (rg_idx, rg) in part.meta().row_groups().iter().enumerate() {
        cogzilla_io::parquet_bridge::check_cancelled(&probe)?;
        if let Some(qb) = query_bbox
            && part.rg_bounds[rg_idx].can_prune_geographic(qb)
        {
            continue;
        }
        if let Some(filter) = cql2
            && filter.prune_row_group(part.meta(), rg, &|prop| {
                resolve_prop(prop)?.stats_leaf(&part)
            }) == PruneDecision::DefiniteSkip
        {
            continue;
        }

        let mut leaves = Vec::new();
        let mut push_leaf = |li: usize| {
            if !leaves.contains(&li) {
                leaves.push(li);
            }
        };
        if let Some(bb) = part.bbox_cols {
            for li in [bb.xmin, bb.ymin, bb.xmax, bb.ymax] {
                push_leaf(li);
            }
        } else if let Some(gl) = part.geometry_leaf {
            push_leaf(gl);
        }
        if let Some(l) = id_leaf {
            push_leaf(l);
        }
        if let Some(l) = dt_leaf {
            push_leaf(l);
        }
        for &(_, column) in &projection {
            push_leaf(column.leaf);
        }

        let mut cols = read_and_decode_row_group(io, &part, rg_idx, &leaves, 4).await?;

        let cql_cols =
            decode_filter_columns(&part, &cols, &projection, rg.num_rows() as usize, true)?;

        let (row_bboxes, mut geom_col, n_rows) = if let Some(bb) = part.bbox_cols {
            let rbs = extract_row_bboxes(&mut cols, bb, None, uri, rg_idx)?;
            let n = rbs.len();
            let gcol = part.geometry_leaf.and_then(|gl| cols.take(gl));
            if let Some(dc) = gcol.as_ref() {
                let g_len = dc.iter_flat_bytes()?.len();
                if g_len != n {
                    return Err(CatalogError::BadRequest(format!(
                        "catalog {uri:?} row group {rg_idx} geometry column length {g_len} != {n}"
                    )));
                }
            }
            (rbs, gcol, n)
        } else {
            let gl = part
                .geometry_leaf
                .ok_or_else(|| CatalogError::BadRequest("missing geometry column".into()))?;
            let gcol = cols
                .take(gl)
                .ok_or_else(|| CatalogError::BadRequest("missing geometry column".into()))?;
            let n = gcol.iter_flat_bytes()?.len();
            (vec![None; n], Some(gcol), n)
        };

        let _geometry_rg;
        if geom_col.is_none()
            && row_bboxes.iter().any(Option::is_none)
            && let Some(gl) = part.geometry_leaf
        {
            let mut gcols = read_and_decode_row_group(io, &part, rg_idx, &[gl], 4).await?;
            if let Some(dc) = gcols.take(gl) {
                let g_len = dc.iter_flat_bytes()?.len();
                if g_len != n_rows {
                    return Err(CatalogError::BadRequest(format!(
                        "catalog {uri:?} row group {rg_idx} geometry column length {g_len} != {n_rows}"
                    )));
                }
                geom_col = Some(dc);
            }
            _geometry_rg = gcols;
        }
        let wkbs: Option<Vec<Option<&[u8]>>> = match geom_col.as_ref() {
            Some(dc) => Some(dc.iter_flat_bytes()?.collect()),
            None => None,
        };

        let ids = match id_leaf.and_then(|l| cols.take(l)) {
            Some(dc) => dc.into_flat_strings()?,
            None => vec![None; n_rows],
        };
        let dts = match dt_leaf.and_then(|li| {
            cols.take(li)
                .map(|dc| (dc, part.meta().leaves()[li].timestamp_unit()))
        }) {
            Some((dc, Some(tu))) if tu.is_adjusted_to_utc => dc
                .into_flat_i64()?
                .into_iter()
                .map(|v| v.and_then(|n| format_utc_ns_rfc3339(scale_ts_to_ns(n, tu.unit))))
                .collect(),
            Some((dc, _)) => dc
                .into_flat_strings()
                .unwrap_or_else(|_| vec![None; n_rows]),
            None => vec![None; n_rows],
        };
        if ids.len() != n_rows
            || dts.len() != n_rows
            || cql_cols.values().any(|v| v.len() != n_rows)
        {
            return Err(CatalogError::BadRequest(format!(
                "catalog {uri:?} row group {rg_idx} column length mismatch"
            )));
        }

        for i in 0..n_rows {
            let bb = if let Some(bb) = row_bboxes[i] {
                bb
            } else if let Some(wkb) = wkbs.as_ref().and_then(|v| v.get(i).copied().flatten()) {
                let Some(eb) = walk_catalog_wkb(wkb, None, part.spherical_edges).map_err(|r| {
                    CatalogError::BadRequest(format!(
                        "invalid WKB geometry in {uri:?} row group {rg_idx} row {i}: {r}"
                    ))
                })?
                else {
                    continue;
                };
                eb
            } else {
                continue;
            };
            if let Some(qb) = query_bbox
                && SpatialBoundEvidence::KnownOuterBound(bb).can_prune_geographic(qb)
            {
                continue;
            }
            if let Some(filter) = cql2
                && !filter.eval_row_ref(&|prop| cql_cols.get(prop)?.get(i))
            {
                continue;
            }
            scenes.push(SceneExtent {
                id: ids[i]
                    .clone()
                    .unwrap_or_else(|| format!("rg{rg_idx}_row{i}")),
                bbox: bb,
                timestamp: dts[i].clone(),
            });
        }
    }
    Ok(scenes)
}

/// Plan, admit into working memory, fetch, and decode the requested leaf columns for a single
/// Parquet row group, returning the decoded row group (which holds the working-memory lease).
async fn read_and_decode_row_group<S: ByteStore>(
    io: &S,
    part: &OpenedPartition,
    rg_idx: usize,
    leaves: &[usize],
    concurrency: usize,
) -> Result<parqour::DecodedRowGroup, CatalogError> {
    let probe = cogzilla_io::current_cancel_probe();
    let pool = cogzilla_io::parquet_bridge::memory_pool(io.decode_working_memory());
    let admitted = part.file.plan(rg_idx, leaves)?.admit(&pool)?;
    let ranges: Vec<(u64, u64)> = admitted
        .ranges()
        .map(parqour::ByteRange::to_offset_len)
        .collect();
    let chunks = part.read_ranges(io, &ranges, concurrency).await?;
    let cancel = cogzilla_io::parquet_bridge::cancel_fn(probe);
    Ok(admitted.decode(&chunks, &parqour::DecodeOptions::new().with_cancel(&cancel))?)
}

/// Extract per-row finite `[xmin, ymin, xmax, ymax]` bboxes from decoded Parquet columns.
///
/// When `expected_rows` is `None`, all 4 bbox columns must be present and share identical length;
/// when `Some(n)`, missing columns fall back to `None` entries and lengths are bounded to `n`.
fn extract_row_bboxes(
    cols: &mut parqour::DecodedRowGroup,
    bb: parqour::geoparquet::BboxCols,
    expected_rows: Option<usize>,
    uri: &str,
    rg_idx: usize,
) -> Result<Vec<Option<[f64; 4]>>, CatalogError> {
    let mut take_f64 = |li: usize| -> Result<Vec<Option<f64>>, CatalogError> {
        match expected_rows {
            Some(n) => Ok(cols
                .take(li)
                .map(|c| c.into_flat_f64())
                .transpose()?
                .unwrap_or_else(|| vec![None; n])),
            None => {
                let dc = cols
                    .take(li)
                    .ok_or_else(|| CatalogError::BadRequest("missing bbox column".into()))?;
                Ok(dc.into_flat_f64()?)
            }
        }
    };
    let (xs0, ys0, xs1, ys1) = (
        take_f64(bb.xmin)?,
        take_f64(bb.ymin)?,
        take_f64(bb.xmax)?,
        take_f64(bb.ymax)?,
    );
    let n = match expected_rows {
        Some(n) => n,
        None => {
            let n = xs0.len();
            if ys0.len() != n || xs1.len() != n || ys1.len() != n {
                return Err(CatalogError::BadRequest(format!(
                    "catalog {uri:?} row group {rg_idx} has mismatched bbox column lengths"
                )));
            }
            n
        }
    };
    Ok((0..n)
        .map(|i| {
            match (
                xs0.get(i).copied().flatten(),
                ys0.get(i).copied().flatten(),
                xs1.get(i).copied().flatten(),
                ys1.get(i).copied().flatten(),
            ) {
                (Some(x0), Some(y0), Some(x1), Some(y1))
                    if x0.is_finite() && y0.is_finite() && x1.is_finite() && y1.is_finite() =>
                {
                    Some([x0, y0, x1, y1])
                }
                _ => None,
            }
        })
        .collect())
}

impl<S: ByteStore> GeoparquetCatalog<S> {
    pub async fn query_wgs84(
        &self,
        wgs84_bbox: [f64; 4],
        grid: Option<SampleGrid>,
    ) -> Result<Vec<String>, CatalogError> {
        let q = CatalogQuery {
            allow_coverage_pruning: grid.is_some(),
            ..Default::default()
        };
        let scenes = self
            .query_scenes_wgs84_with_opts(wgs84_bbox, grid, &q)
            .await?;
        let wanted = &self.opts.assets;
        Ok(scenes
            .into_iter()
            .filter_map(|s| {
                s.resolve_hrefs(wanted, true)
                    .and_then(|mut v| v.drain(..).next())
            })
            .collect())
    }

    /// Query a WGS84 box, accepting wrapped and unwrapped antimeridian crossings.
    /// Latitude is clipped to the poles. Non-finite, inverted-latitude or wholly
    /// out-of-latitude-range boxes return no scenes.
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
            .transpose()?;
        self.query_scenes_wgs84_with_opts_and_range(wgs84_bbox, grid, q, dt_range)
            .await
    }

    pub(super) async fn query_scenes_wgs84_with_opts_and_range(
        &self,
        wgs84_bbox: [f64; 4],
        grid: Option<SampleGrid>,
        q: &CatalogQuery,
        dt_range: Option<DatetimeRange>,
    ) -> Result<Vec<CatalogScene>, CatalogError> {
        let Some(wgs84_bbox) = normalize_query_bbox(wgs84_bbox) else {
            return Ok(Vec::new());
        };
        let [west, south, east, north] = wgs84_bbox;
        // An explicit zero limit asks for no scenes, as in the other catalogs; returning here
        // keeps it out of the query cache, where clamping would alias it with `Some(1)`.
        if q.scan_limit == Some(0) {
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

        // A planar sample grid between reversed endpoints covers the complement
        // of the requested arc. Keep both sides eligible for the global limit.
        let coverage_grid = (q.allow_coverage_pruning && west <= east).then(|| {
            grid.unwrap_or(SampleGrid {
                cols: 256,
                rows: 256,
                mercator_rows: true,
            })
        });
        let epoch = self.current_epoch();
        let cache_key = QueryCacheKey {
            min_x_bits: canonical_f64_bits(west),
            min_y_bits: canonical_f64_bits(south),
            max_x_bits: canonical_f64_bits(east),
            max_y_bits: canonical_f64_bits(north),
            coverage_grid,
            assets: eff_assets.clone(),
            datetime: dt_range,
            collections: eff_collections.clone(),
            filter_canonical: cql_filter.as_ref().map(|f| f.canonical_json().to_string()),
            scan_limit: eff_scan_limit,
            sort_by_datetime: eff_sort_by_datetime,
        };
        if let Some(hit) = epoch
            .query_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&cache_key)
        {
            return Ok(hit);
        }

        // Tier 1: Partition-level pruning (before opening any Parquet footers!)
        let surviving_parts: Vec<usize> = self
            .partitions
            .iter()
            .enumerate()
            .filter(|(_, part)| {
                partition_matches(
                    part,
                    wgs84_bbox,
                    dt_range,
                    &eff_collections,
                    cql_filter.as_ref(),
                )
            })
            .map(|(idx, _)| idx)
            .collect();

        if surviving_parts.is_empty() {
            epoch
                .query_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(cache_key, Vec::new());
            return Ok(Vec::new());
        }

        let cover = coverage_grid.and_then(|grid| {
            let tile_poly: Polygon = vec![vec![
                [west, south],
                [east, south],
                [east, north],
                [west, north],
                [west, south],
            ]];
            Coverage::new(&[tile_poly], grid)
        });
        let extra_props: Vec<String> = cql_filter
            .as_ref()
            .map(|f| f.referenced_properties().to_vec())
            .unwrap_or_default();
        let scan_params = RowGroupScanParams {
            wgs84_bbox,
            dt_range,
            collections: &eff_collections,
            cql_filter: cql_filter.as_ref(),
            extra_props: &extra_props,
            wanted_assets: &eff_assets,
            need_datetime: eff_sort_by_datetime,
        };

        let mut collector = SceneCollector::new(cover, eff_scan_limit);
        if !eff_sort_by_datetime {
            // Start with one footer so a small query can finish in the first partition.
            let (first, rest) = surviving_parts.split_at(1);
            for parts in std::iter::once(first).chain(rest.chunks(MAX_CONCURRENT_FOOTER_OPENS)) {
                let wave = open_partitions_bounded(self, &epoch, parts).await?;
                if self
                    .scan_partition_wave(&epoch, wave, scan_params, |rows| {
                        rows.into_iter()
                            .any(|(_, scene, polys)| collector.push(scene, polys.as_deref()))
                    })
                    .await?
                {
                    break;
                }
            }
        } else {
            let opened_parts = open_partitions_bounded(self, &epoch, &surviving_parts).await?;
            // With coverage, even the oldest candidate may supply the first open sample.
            let mut top_k = BinaryHeap::with_capacity(eff_scan_limit);
            let mut seq: usize = 0;
            self.scan_partition_wave(&epoch, opened_parts, scan_params, |rows| {
                for (ts_ns, scene, polys) in rows {
                    let cand = SortedSceneCandidate {
                        ts_ns,
                        seq,
                        scene,
                        polys,
                    };
                    seq += 1;
                    if collector.cover.is_some() || top_k.len() < eff_scan_limit {
                        top_k.push(cand);
                    } else if let Some(mut worst) = top_k.peek_mut()
                        && cand < *worst
                    {
                        *worst = cand;
                    }
                }
                false
            })
            .await?;
            for candidate in top_k.into_sorted_vec() {
                if collector.push(candidate.scene, candidate.polys.as_deref()) {
                    break;
                }
            }
        }

        let out = collector.scenes;
        epoch
            .query_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(cache_key, out.clone());
        Ok(out)
    }

    async fn scan_partition_wave(
        &self,
        epoch: &Arc<CatalogEpochState>,
        parts: Vec<(usize, Arc<OpenedPartition>)>,
        params: RowGroupScanParams<'_>,
        mut on_rows: impl FnMut(Vec<ScannedRow>) -> bool,
    ) -> Result<bool, CatalogError> {
        let probe = cogzilla_io::current_cancel_probe();
        for (part_idx, part) in parts {
            if part.bounds_wgs84.can_prune_geographic(params.wgs84_bbox) {
                continue;
            }
            let rg_indices = surviving_rgs_in_partition(
                &part,
                params.wgs84_bbox,
                params.dt_range,
                params.collections,
                params.cql_filter,
            );
            for rg_idx in rg_indices {
                cogzilla_io::parquet_bridge::check_cancelled(&probe)?;
                let rows = self
                    .scan_row_group(epoch, part_idx, &part, rg_idx, params)
                    .await?;
                if on_rows(rows) {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    async fn scan_row_group(
        &self,
        epoch: &Arc<CatalogEpochState>,
        part_idx: usize,
        part: &Arc<OpenedPartition>,
        rg_idx: usize,
        params: RowGroupScanParams<'_>,
    ) -> Result<Vec<ScannedRow>, CatalogError> {
        let RowGroupScanParams {
            wgs84_bbox,
            dt_range,
            collections,
            cql_filter,
            extra_props,
            wanted_assets,
            need_datetime,
        } = params;
        let part_source = self.partitions.get(part_idx);
        let rg = &part.meta().row_groups()[rg_idx];
        let n_rows = rg.num_rows() as usize;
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
        // Always projected: `CatalogScene.collection` must not depend on the filter.
        if let Some(cl) = part.collection_leaf {
            leaf_indices.push(cl);
        }
        let projection: Vec<_> = extra_props
            .iter()
            .filter_map(|prop| {
                let column = *part.filter_columns.get(prop)?;
                leaf_indices.push(column.leaf);
                Some((prop.as_str(), column))
            })
            .collect();

        // Asset projection: for StructHrefs, project only requested assets (or primary when empty)
        let projected_struct_cols: Vec<(String, usize)> = match &part.asset_schema {
            AssetSchema::Map {
                key_leaf,
                href_leaf,
            } => {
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
            AssetSchema::None => Vec::new(),
        };
        for &(_, li) in &projected_struct_cols {
            leaf_indices.push(li);
        }

        let mut col_map =
            match read_and_decode_row_group(self.io.as_ref(), part, rg_idx, &leaf_indices, 8).await
            {
                Ok(v) => v,
                Err(CatalogError::Io(io_err))
                    if matches!(io_err.root(), cogzilla_io::IoError::SourceChanged { .. }) =>
                {
                    self.rotate_epoch_if_current(epoch, part_idx, part);
                    return Err(CatalogError::Io(io_err));
                }
                Err(e) => return Err(e),
            };

        let cql_cols = decode_filter_columns(part, &col_map, &projection, n_rows, false)?;
        let hive_consts: HashMap<&str, RowValue> = if self.kind == CatalogSourceKind::HivePrefix
            && let Some(p) = part_source
        {
            extra_props
                .iter()
                .filter(|prop| !cql_cols.contains_key(prop.as_str()))
                .filter_map(|prop| hive_constant(p, prop).map(|val| (prop.as_str(), val)))
                .collect()
        } else {
            HashMap::new()
        };

        let row_bboxes = if let Some(bb) = part.bbox_cols {
            extract_row_bboxes(&mut col_map, bb, Some(n_rows), &part.tail.uri, rg_idx)?
        } else {
            vec![None; n_rows]
        };

        let geom_col = part.geometry_leaf.and_then(|li| col_map.take(li));
        let wkbs: Vec<Option<&[u8]>> = match geom_col.as_ref() {
            Some(dc) => dc.iter_flat_bytes()?.collect(),
            None => vec![None; n_rows],
        };

        let ids = match part.id_leaf.and_then(|li| col_map.take(li)) {
            Some(dc) => dc.into_flat_strings()?,
            None => vec![None; n_rows],
        };

        let datetime_intervals: Vec<Option<(i128, i128)>> = if project_datetime {
            let mut take_dt_col = |leaf_opt: Option<usize>| {
                leaf_opt
                    .and_then(|li| col_map.take(li).map(|dc| (li, dc)))
                    .map(|(li, dc)| {
                        decode_datetime_intervals_column(dc, &part.meta().leaves()[li], n_rows)
                    })
                    .transpose()
            };
            let primary_col = take_dt_col(part.datetime_leaf)?;
            let starts = take_dt_col(part.start_datetime_leaf)?;
            let ends = take_dt_col(part.end_datetime_leaf)?;
            // No datetime column at all: fall back to the Hive path's partition-level range.
            let primary = primary_col.unwrap_or_else(|| {
                let fallback = if starts.is_none() && ends.is_none() {
                    part_source.and_then(|p| p.datetime_ns)
                } else {
                    None
                };
                vec![fallback; n_rows]
            });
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

        let colls = match part.collection_leaf.and_then(|li| col_map.take(li)) {
            Some(dc) => dc.into_flat_strings()?,
            None => {
                // No collection column: use the single partition-level value from the Hive path.
                let fallback = part_source
                    .and_then(|p| p.collections.as_deref())
                    .and_then(|c| match c {
                        [one] => Some(one.clone()),
                        _ => None,
                    });
                vec![fallback; n_rows]
            }
        };

        let row_assets = extract_row_assets(
            &part.asset_schema,
            &projected_struct_cols,
            &mut col_map,
            n_rows,
            wanted_assets,
        )?;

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

            if let Some(filter) = cql_filter
                && !filter.eval_row_ref(&|prop| match cql_cols.get(prop) {
                    Some(values) => values.get(row),
                    None => hive_consts.get(prop),
                })
            {
                continue;
            }

            let row_bbox = row_bboxes[row];

            let wkb_err = |reason: &str| {
                CatalogError::BadRequest(format!(
                    "invalid WKB geometry in {:?} row group {rg_idx} row {row}: {reason}",
                    part.tail.uri
                ))
            };
            let mut decoded_wkb_polys: Option<Vec<Polygon>> = None;
            let effective_bbox = if let Some(bb) = row_bbox {
                if SpatialBoundEvidence::KnownOuterBound(bb).can_prune_geographic(wgs84_bbox) {
                    continue;
                }
                Some(bb)
            } else if let Some(Some(wkb)) = wkbs.get(row) {
                match decode_wkb_with_edges(wkb, part.spherical_edges) {
                    Ok(decoded) => {
                        let Some(eb) = decoded.envelope else {
                            continue;
                        };
                        if SpatialBoundEvidence::KnownOuterBound(eb)
                            .can_prune_geographic(wgs84_bbox)
                        {
                            continue;
                        }
                        decoded_wkb_polys = Some(decoded.polygons);
                        Some(eb)
                    }
                    Err(WkbDecodeError::UnsupportedType(_)) => {
                        // Valid-but-unsupported ISO WKB geometry (e.g. curve/surface kind > 7):
                        // do not fail the whole row group; fall back to unknown bbox/no polygon.
                        decoded_wkb_polys = Some(Vec::new());
                        None
                    }
                    Err(WkbDecodeError::Malformed(reason) | WkbDecodeError::NonFinite(reason)) => {
                        return Err(wkb_err(&reason));
                    }
                    Err(other) => return Err(wkb_err(&other.to_string())),
                }
            } else {
                None
            };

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

            let polys = if let Some(p) = decoded_wkb_polys {
                (!p.is_empty()).then_some(p)
            } else if let Some(Some(wkb)) = wkbs.get(row) {
                match decode_wkb_with_edges(wkb, part.spherical_edges) {
                    Ok(decoded) => (!decoded.polygons.is_empty()).then_some(decoded.polygons),
                    Err(WkbDecodeError::UnsupportedType(_) | WkbDecodeError::NonFinite(_)) => {
                        // Valid row bbox already exists; fall back to no polygon coverage without
                        // failing the whole row group.
                        None
                    }
                    Err(WkbDecodeError::Malformed(reason)) => return Err(wkb_err(&reason)),
                    Err(other) => return Err(wkb_err(&other.to_string())),
                }
            } else if part.spherical_edges {
                None
            } else {
                effective_bbox
                    .and_then(Wgs84Extent::from_bounds)
                    .map(|extent| {
                        let lat = extent.latitude();
                        let (s, n) = (lat.south(), lat.north());
                        extent
                            .segments()
                            .into_iter()
                            .map(|[w, e]| vec![vec![[w, s], [e, s], [e, n], [w, n], [w, s]]])
                            .collect()
                    })
            };

            let scene = CatalogScene {
                id: ids.get(row).cloned().flatten(),
                collection: colls.get(row).cloned().flatten(),
                bbox_wgs84: effective_bbox,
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

async fn open_partitions_bounded<'a, S: ByteStore>(
    cat: &'a GeoparquetCatalog<S>,
    epoch: &'a Arc<CatalogEpochState>,
    part_indices: &[usize],
) -> Result<Vec<(usize, Arc<OpenedPartition>)>, CatalogError> {
    if part_indices.len() == 1 {
        let part_idx = part_indices[0];
        return Ok(vec![(
            part_idx,
            cat.ensure_partition_opened(epoch, part_idx).await?,
        )]);
    }
    let mut results: Vec<Option<(usize, Arc<OpenedPartition>)>> = vec![None; part_indices.len()];
    let mut futs = FuturesUnordered::new();
    let mut next = 0usize;
    let make_fut = |slot_idx: usize, part_idx: usize| async move {
        let opened = cat.ensure_partition_opened(epoch, part_idx).await?;
        Ok::<_, CatalogError>((slot_idx, part_idx, opened))
    };

    while next < part_indices.len() && futs.len() < MAX_CONCURRENT_FOOTER_OPENS {
        let slot_idx = next;
        next += 1;
        futs.push(make_fut(slot_idx, part_indices[slot_idx]));
    }

    while let Some(res) = futs.next().await {
        let (slot_idx, part_idx, opened) = res?;
        results[slot_idx] = Some((part_idx, opened));
        if next < part_indices.len() {
            let nidx = next;
            next += 1;
            futs.push(make_fut(nidx, part_indices[nidx]));
        }
    }

    Ok(results.into_iter().flatten().collect())
}

// parqour splits west > east into [west, 180] and [-180, east] at every
// pruning tier. One scan visits each matching row once, in catalog order,
// with a single datetime heap and scan limit across the two intervals.
/// Wrap longitudes and clip latitude to WGS84 bounds. A normalized west
/// greater than east denotes an antimeridian crossing.
pub fn normalize_query_bbox(bbox: [f64; 4]) -> Option<[f64; 4]> {
    let [west, south, east, north] = bbox;
    let south = south.max(-90.0);
    let north = north.min(90.0);
    if !bbox.into_iter().all(f64::is_finite) || south > north {
        return None;
    }
    Wgs84Extent::from_bounds([
        world_edge_longitude(west),
        south,
        world_edge_longitude(east),
        north,
    ])
    .map(Wgs84Extent::to_array)
}

// Inverse Web Mercator can put a world-edge tile one ULP outside
// [-180, 180]. Restore that endpoint before wrapping larger excursions.
fn world_edge_longitude(lon: f64) -> f64 {
    if lon.abs() == 180.0_f64.next_up() {
        180.0_f64.copysign(lon)
    } else {
        lon
    }
}

fn hive_constant(part: &PartitionSource, prop: &str) -> Option<RowValue> {
    let bounds = &part.properties_bounds;
    let stat = bounds
        .get(prop)
        .or_else(|| bounds.get(prop.strip_prefix("properties.")?))?;
    match stat.bound.as_ref()? {
        PropertyBound::Int(lo, hi) if lo == hi => Some(RowValue::Int(*lo)),
        PropertyBound::Float(lo, hi) if lo == hi => Some(RowValue::Float(*lo)),
        PropertyBound::StrValues(values) if values.len() == 1 => {
            Some(RowValue::Str(values[0].clone()))
        }
        _ => None,
    }
}

fn partition_matches(
    part: &PartitionSource,
    wgs84_bbox: [f64; 4],
    dt_range: Option<DatetimeRange>,
    collections: &[String],
    cql_filter: Option<&Cql2Filter>,
) -> bool {
    if part.bbox_wgs84.can_prune_geographic(wgs84_bbox) {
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
            if let Some(st) = part
                .properties_bounds
                .get(prop)
                .or_else(|| part.properties_bounds.get(norm))
            {
                // Lexical bounds are unsafe once RFC 3339 strings compare as instants.
                if matches!(norm.rsplit('.').next(), Some("datetime" | "timestamp"))
                    && matches!(
                        st.bound,
                        Some(PropertyBound::StrRange(..) | PropertyBound::StrValues(..))
                    )
                {
                    return None;
                }
                return Some(st.clone());
            }
            if matches!(norm, "datetime" | "properties.datetime")
                && let Some((lo, hi)) = part.datetime_ns
            {
                return Some(ColumnStatSummary {
                    bound: Some(PropertyBound::TimestampNs(lo, hi)),
                    null_count: None,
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

pub(super) fn surviving_rgs_in_partition(
    part: &OpenedPartition,
    wgs84_bbox: [f64; 4],
    dt_range: Option<DatetimeRange>,
    collections: &[String],
    cql_filter: Option<&Cql2Filter>,
) -> Vec<usize> {
    part.meta()
        .row_groups()
        .iter()
        .enumerate()
        .filter_map(|(idx, rg)| {
            if let Some(&ev) = part.rg_bounds.get(idx)
                && ev.can_prune_geographic(wgs84_bbox)
            {
                return None;
            }
            if !collections.is_empty()
                && let Some(cl) = part.collection_leaf
                && let Some(cm) = rg.columns().get(cl).and_then(|c| c.meta_data())
                && let Some(st) = cm.statistics()
                && let Some((cmin, cmax)) =
                    st.min_max_str(&part.meta().leaves()[cl], part.meta().column_order(cl))
                && !collections
                    .iter()
                    .any(|w| w.as_str() >= cmin && w.as_str() <= cmax)
            {
                return None;
            }
            if let Some(q_dt) = dt_range
                && let Some(dl) = part.datetime_leaf
                && let Some(cm) = rg.columns().get(dl).and_then(|c| c.meta_data())
                && let Some(st) = cm.statistics()
            {
                let summary = summary_from_parquet_stats(
                    &part.meta().leaves()[dl],
                    part.meta().column_order(dl),
                    st,
                    rg.num_rows(),
                );
                let has_fallback_cols =
                    part.start_datetime_leaf.is_some() || part.end_datetime_leaf.is_some();
                let datetime_has_no_nulls = summary.null_count == Some(0);
                if (!has_fallback_cols || datetime_has_no_nulls)
                    && let Some(PropertyBound::TimestampNs(lo, mut hi)) = summary.bound
                {
                    if part.meta().leaves()[dl].is_date() {
                        hi += NS_PER_DAY - 1;
                    }
                    if !q_dt.intersects((lo, hi)) {
                        return None;
                    }
                }
            }
            if let Some(filter) = cql_filter {
                let dec = filter.prune_row_group(part.meta(), rg, &|prop| {
                    part.filter_columns.get(prop)?.stats_leaf(part)
                });
                if dec == PruneDecision::DefiniteSkip {
                    return None;
                }
            }
            Some(idx)
        })
        .collect()
}

#[cfg(test)]
mod tests;
