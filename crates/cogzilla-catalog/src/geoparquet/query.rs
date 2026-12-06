use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, VecDeque};
use std::sync::Arc;

use cogzilla_io::ByteStore;
use cogzilla_parquet::{SpatialBoundEvidence, decode_row_group_leaves, plan_row_group_leaves};
use crate::coverage::{
    Coverage, Polygon, SampleGrid, WkbDecodeError, decode_wkb_with_edges, walk_catalog_wkb,
};
use futures_util::stream::{FuturesUnordered, StreamExt};

use crate::CatalogError;
use crate::catalog::{CatalogQuery, CatalogScene};
use crate::cql2::{
    ColumnStatSummary, Cql2Filter, PropertyBound, PruneDecision, RowValue,
    scale_ts_to_ns, summary_from_parquet_stats,
};
use crate::datetime::{DatetimeRange, NS_PER_DAY, format_utc_ns_rfc3339};

use super::decode::{
    AssetSchema, decode_datetime_intervals_column, decoded_column_to_row_values,
    decoded_column_to_row_values_with_dt, extract_row_assets,
};
use super::partitions::{check_child_uri_allowed, open_parquet_partition_inner};
use super::{
    CatalogEpochState, GeoparquetCatalog, MAX_CONCURRENT_FOOTER_OPENS, MAX_SCAN_LIMIT,
    OpenedPartition, PartitionSource, QUERY_CACHE_CAP,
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
        if let (Some(cov), Some(polys)) = (self.cover.as_mut(), polys_opt) {
            // Keep a bounded ordered prefix of redundant scenes (so a nodata hole in `A` can still
            // be filled by `B` before `C`), without letting deep stacks of edge-overlapping scenes
            // starve `scan_limit` and drop the full-tile scene `C`.
            if cov.add(polys) > 0 {
                self.contributing += 1;
                self.scenes.push(scene);
            } else if self.redundant < self.max_redundant {
                self.redundant += 1;
                self.scenes.push(scene);
            }
            cov.is_full() || self.contributing >= self.scan_limit
        } else {
            self.scenes.push(scene);
            self.contributing += 1;
            self.contributing >= self.scan_limit
        }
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
    cols: u32,
    rows: u32,
    mercator: bool,
    allow_coverage_pruning: bool,
    assets: Vec<String>,
    datetime: Option<DatetimeRange>,
    collections: Vec<String>,
    filter_canonical: Option<String>,
    scan_limit: usize,
    sort_by_datetime: bool,
    generation: u64,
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
    let part = open_parquet_partition_inner(io, uri, false).await?;
    if part.bbox_cols.is_none() && part.geometry_leaf.is_none() {
        return Err(CatalogError::BadRequest(format!(
            "GeoParquet catalog {uri:?} has no bbox covering columns or WKB geometry column"
        )));
    }
    let id_leaf = part.id_leaf.or_else(|| {
        part.meta
            .leaf_by_path(&["href"])
            .or_else(|| part.meta.leaf_by_path(&["patch_id"]))
            .map(|l| l.leaf_index)
    });
    let dt_leaf = part
        .datetime_leaf
        .or_else(|| part.meta.leaf_by_path(&["timestamp"]).map(|l| l.leaf_index));

    let resolve_prop = |prop: &str| -> Option<usize> {
        part.prop_leaves.get(prop).copied().or(match prop {
            "datetime" | "timestamp" => dt_leaf,
            "id" => id_leaf,
            _ => None,
        })
    };
    let mut cql_prop_leaves: Vec<(String, usize)> = Vec::new();
    if let Some(filter) = cql2 {
        for prop in filter.referenced_properties() {
            if matches!(prop.as_str(), "bbox" | "geometry") {
                continue;
            }
            let Some(li) = resolve_prop(prop) else {
                return Err(CatalogError::BadRequest(format!(
                    "--filter references property {prop:?} which is not present in catalog {uri:?}"
                )));
            };
            cql_prop_leaves.push((prop.clone(), li));
        }
    }

    let mut scenes = Vec::new();
    for (rg_idx, rg) in part.meta.row_groups.iter().enumerate() {
        if let Some(qb) = query_bbox
            && part.rg_bounds[rg_idx].can_prune_for_query(qb)
        {
            continue;
        }
        if let Some(filter) = cql2
            && filter.prune_row_group(&part.meta, rg, &|prop| {
                let li = resolve_prop(prop)?;
                let leaf = &part.meta.leaves[li];
                // RFC 3339 offsets make lexical bounds unsafe after timestamp coercion.
                (!super::decode::is_datetime_string_leaf(leaf)).then_some(li)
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
        for &(_, li) in &cql_prop_leaves {
            push_leaf(li);
        }

        let planned = plan_row_group_leaves(&part.meta, rg_idx, part.tail.file_size, &leaves)?;
        let ranges: Vec<(u64, u64)> = planned.iter().map(|p| (p.offset, p.length)).collect();
        let fetched = part.read_ranges(io, &ranges, 4).await?;
        let mut cols = decode_row_group_leaves(&part.meta, rg_idx, &planned, &fetched)?;

        let mut cql_cols: HashMap<String, Vec<RowValue>> = HashMap::new();
        for (prop, li) in &cql_prop_leaves {
            let dc = cols.get(li).ok_or_else(|| {
                CatalogError::BadRequest(format!("missing decoded column for --filter property {prop:?}"))
            })?;
            let vals = decoded_column_to_row_values_with_dt(dc, &part.meta.leaves[*li], dc.def_levels.len(), true)?;
            cql_cols.insert(prop.clone(), vals);
        }

        let (row_bboxes, mut wkbs, n_rows) = if let Some(bb) = part.bbox_cols {
            let mut take_f64 = |li: usize| -> Result<Vec<Option<f64>>, CatalogError> {
                let dc = cols.remove(&li).ok_or_else(|| CatalogError::BadRequest("missing bbox column".into()))?;
                Ok(dc.into_flat_f64()?)
            };
            let (xs0, ys0, xs1, ys1) = (take_f64(bb.xmin)?, take_f64(bb.ymin)?, take_f64(bb.xmax)?, take_f64(bb.ymax)?);
            let n = xs0.len();
            if ys0.len() != n || xs1.len() != n || ys1.len() != n {
                return Err(CatalogError::BadRequest(format!("catalog {uri:?} row group {rg_idx} has mismatched bbox column lengths")));
            }
            let rbs = (0..n)
                .map(|i| match (xs0[i], ys0[i], xs1[i], ys1[i]) {
                    (Some(x0), Some(y0), Some(x1), Some(y1))
                        if x0.is_finite() && y0.is_finite() && x1.is_finite() && y1.is_finite() =>
                    {
                        Some([x0, y0, x1, y1])
                    }
                    _ => None,
                })
                .collect();
            (rbs, None, n)
        } else {
            let gl = part.geometry_leaf.ok_or_else(|| CatalogError::BadRequest("missing geometry column".into()))?;
            let geom_bytes = cols.remove(&gl).ok_or_else(|| CatalogError::BadRequest("missing geometry column".into()))?.take_flat_bytes()?;
            let n = geom_bytes.len();
            (vec![None; n], Some(geom_bytes), n)
        };

        if wkbs.is_none()
            && row_bboxes.iter().any(Option::is_none)
            && let Some(gl) = part.geometry_leaf
        {
            let gp = plan_row_group_leaves(&part.meta, rg_idx, part.tail.file_size, &[gl])?;
            let gr: Vec<(u64, u64)> = gp.iter().map(|p| (p.offset, p.length)).collect();
            let gf = part.read_ranges(io, &gr, 4).await?;
            if let Some(dc) = decode_row_group_leaves(&part.meta, rg_idx, &gp, &gf)?.remove(&gl) {
                let gb = dc.take_flat_bytes()?;
                if gb.len() != n_rows {
                    return Err(CatalogError::BadRequest(format!("catalog {uri:?} row group {rg_idx} geometry column length {} != {n_rows}", gb.len())));
                }
                wkbs = Some(gb);
            }
        }

        let ids = match id_leaf.and_then(|l| cols.remove(&l)) {
            Some(dc) => dc.into_flat_strings()?,
            None => vec![None; n_rows],
        };
        let dts = match dt_leaf
            .and_then(|li| cols.remove(&li).map(|dc| (dc, part.meta.leaves[li].timestamp_unit())))
        {
            Some((dc, Some((unit, true)))) => dc
                .into_flat_i64()?
                .into_iter()
                .map(|v| v.and_then(|n| format_utc_ns_rfc3339(scale_ts_to_ns(n, unit))))
                .collect(),
            Some((dc, _)) => dc.into_flat_strings().unwrap_or_else(|_| vec![None; n_rows]),
            None => vec![None; n_rows],
        };
        if ids.len() != n_rows || dts.len() != n_rows || cql_cols.values().any(|v| v.len() != n_rows) {
            return Err(CatalogError::BadRequest(format!("catalog {uri:?} row group {rg_idx} column length mismatch")));
        }

        for i in 0..n_rows {
            let bb = if let Some(bb) = row_bboxes[i] {
                bb
            } else if let Some(wkb) = wkbs.as_ref().and_then(|v| v.get(i)).and_then(Option::as_deref) {
                let Some(eb) = walk_catalog_wkb(wkb, None, part.spherical_edges).map_err(|r| {
                    CatalogError::BadRequest(format!("invalid WKB geometry in {uri:?} row group {rg_idx} row {i}: {r}"))
                })? else {
                    continue;
                };
                eb
            } else {
                continue;
            };
            if let Some(qb) = query_bbox
                && SpatialBoundEvidence::KnownOuterBound(bb).can_prune_for_query(qb)
            {
                continue;
            }
            if let Some(filter) = cql2
                && !filter.eval_row(&|prop| {
                    if matches!(prop, "bbox" | "geometry") {
                        return Some(RowValue::Bbox(bb));
                    }
                    cql_cols.get(prop).and_then(|col| col.get(i)).cloned()
                })
            {
                continue;
            }
            scenes.push(SceneExtent {
                id: ids[i].clone().unwrap_or_else(|| format!("rg{rg_idx}_row{i}")),
                bbox: bb,
                timestamp: dts[i].clone(),
            });
        }
    }
    Ok(scenes)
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

        let allow_coverage_pruning = q.allow_coverage_pruning;
        let grid_spec = grid.unwrap_or(SampleGrid {
            cols: 256,
            rows: 256,
            mercator_rows: true,
        });
        let (cache_cols, cache_rows, cache_mercator) = if allow_coverage_pruning {
            (grid_spec.cols, grid_spec.rows, grid_spec.mercator_rows)
        } else {
            (0, 0, false)
        };
        let epoch = self.current_epoch();
        let generation = epoch.generation;
        let cache_key = QueryCacheKey {
            min_x_bits: canonical_f64_bits(west),
            min_y_bits: canonical_f64_bits(south),
            max_x_bits: canonical_f64_bits(east),
            max_y_bits: canonical_f64_bits(north),
            cols: cache_cols,
            rows: cache_rows,
            mercator: cache_mercator,
            allow_coverage_pruning,
            assets: eff_assets.clone(),
            datetime: dt_range,
            collections: eff_collections.clone(),
            filter_canonical: cql_filter.as_ref().map(|f| f.canonical_json().to_string()),
            scan_limit: eff_scan_limit,
            sort_by_datetime: eff_sort_by_datetime,
            generation,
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
            if Arc::ptr_eq(&self.current_epoch(), &epoch) {
                epoch
                    .query_cache
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(cache_key, Vec::new());
            }
            return Ok(Vec::new());
        }

        let cover = if allow_coverage_pruning {
            let tile_poly: Polygon = vec![vec![
                [west, south],
                [east, south],
                [east, north],
                [west, north],
                [west, south],
            ]];
            Coverage::new(&[tile_poly], grid_spec)
        } else {
            None
        };
        let use_early_exit = allow_coverage_pruning && !eff_sort_by_datetime && cover.is_some();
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
        if use_early_exit {
            // Scan surviving partitions in controlled waves so full coverage exits before opening
            // remaining partition footers.
            let mut offset = 0usize;
            let mut batch_size = 1usize;
            while offset < surviving_parts.len() {
                let end = (offset + batch_size).min(surviving_parts.len());
                let wave =
                    open_partitions_bounded(self, &epoch, &surviving_parts[offset..end]).await?;
                offset = end;
                batch_size = MAX_CONCURRENT_FOOTER_OPENS;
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
            // Non-early-exit / sorted path: open surviving partition footers concurrently (bounded)
            let opened_parts = open_partitions_bounded(self, &epoch, &surviving_parts).await?;
            let collected: Vec<ScannedRow> = if eff_sort_by_datetime {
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
                top_k
                    .into_sorted_vec()
                    .into_iter()
                    .map(|c| (c.ts_ns, c.scene, c.polys))
                    .collect()
            } else {
                let mut collected = Vec::new();
                self.scan_partition_wave(&epoch, opened_parts, scan_params, |rows| {
                    for row in rows {
                        collected.push(row);
                        if collected.len() >= eff_scan_limit {
                            return true;
                        }
                    }
                    false
                })
                .await?;
                collected
            };
            for (_, scene, polys) in collected {
                if collector.push(scene, polys.as_deref()) {
                    break;
                }
            }
        }

        let out = collector.scenes;
        if Arc::ptr_eq(&self.current_epoch(), &epoch) {
            epoch
                .query_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(cache_key, out.clone());
        }
        Ok(out)
    }

    async fn scan_partition_wave(
        &self,
        epoch: &Arc<CatalogEpochState>,
        parts: Vec<(usize, Arc<OpenedPartition>)>,
        params: RowGroupScanParams<'_>,
        mut on_rows: impl FnMut(Vec<ScannedRow>) -> bool,
    ) -> Result<bool, CatalogError> {
        for (part_idx, part) in parts {
            if part.bounds_wgs84.can_prune_for_query(params.wgs84_bbox) {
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
            AssetSchema::None => Vec::new(),
        };
        for &(_, li) in &projected_struct_cols {
            leaf_indices.push(li);
        }

        let planned = plan_row_group_leaves(&part.meta, rg_idx, part.tail.file_size, &leaf_indices)
            .map_err(|er| CatalogError::BadRequest(er.to_string()))?;
        let fetched = if planned.is_empty() {
            Vec::new()
        } else {
            let ranges: Vec<(u64, u64)> = planned.iter().map(|p| (p.offset, p.length)).collect();
            match part.read_ranges(self.io.as_ref(), &ranges, 8).await {
                Ok(v) => v,
                Err(CatalogError::Io(io_err))
                    if matches!(io_err.root(), cogzilla_io::IoError::SourceChanged { .. }) =>
                {
                    self.rotate_epoch_if_current(epoch, part_idx, part);
                    return Err(CatalogError::Io(io_err));
                }
                Err(e) => return Err(e),
            }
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

        let mut take_f64_col = |leaf_idx: usize| -> Result<Vec<Option<f64>>, CatalogError> {
            Ok(col_map
                .remove(&leaf_idx)
                .map(|c| c.into_flat_f64())
                .transpose()
                .map_err(parse_err)?
                .unwrap_or_else(|| vec![None; n_rows]))
        };
        let (xmins, ymins, xmaxs, ymaxs) = if let Some(bb) = part.bbox_cols {
            (
                take_f64_col(bb.xmin)?,
                take_f64_col(bb.ymin)?,
                take_f64_col(bb.xmax)?,
                take_f64_col(bb.ymax)?,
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
            let mut take_dt_col = |leaf_opt: Option<usize>| {
                leaf_opt
                    .and_then(|li| col_map.remove(&li).map(|dc| (li, dc)))
                    .map(|(li, dc)| {
                        decode_datetime_intervals_column(dc, &part.meta.leaves[li], n_rows)
                            .map_err(parse_err)
                    })
                    .transpose()
            };
            let primary = take_dt_col(part.datetime_leaf)?.unwrap_or_else(|| vec![None; n_rows]);
            let starts = take_dt_col(part.start_datetime_leaf)?;
            let ends = take_dt_col(part.end_datetime_leaf)?;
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

            let row_bbox = match (
                xmins.get(row).copied().flatten(),
                ymins.get(row).copied().flatten(),
                xmaxs.get(row).copied().flatten(),
                ymaxs.get(row).copied().flatten(),
            ) {
                (Some(x0), Some(y0), Some(x1), Some(y1))
                    if x0.is_finite() && y0.is_finite() && x1.is_finite() && y1.is_finite() =>
                {
                    Some([x0, y0, x1, y1])
                }
                _ => None,
            };

            let wkb_err = |reason: &str| {
                CatalogError::BadRequest(format!(
                    "invalid WKB geometry in {:?} row group {rg_idx} row {row}: {reason}",
                    part.tail.uri
                ))
            };
            let mut decoded_wkb_polys: Option<Vec<Polygon>> = None;
            let effective_bbox = if let Some(bb) = row_bbox {
                if SpatialBoundEvidence::KnownOuterBound(bb).can_prune_for_query(wgs84_bbox) {
                    continue;
                }
                Some(bb)
            } else if let Some(Some(wkb)) = wkbs.get(row) {
                match decode_wkb_with_edges(wkb, part.spherical_edges) {
                    Ok(decoded) => {
                        let Some(eb) = decoded.envelope else {
                            continue;
                        };
                        if SpatialBoundEvidence::KnownOuterBound(eb).can_prune_for_query(wgs84_bbox) {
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
                }
            } else if part.spherical_edges {
                None
            } else {
                effective_bbox.map(|[x0, y0, x1, y1]| {
                    let rect = |w, e| vec![vec![[w, y0], [e, y0], [e, y1], [w, y1], [w, y0]]];
                    if x0 > x1 { vec![rect(x0, 180.0), rect(-180.0, x1)] } else { vec![rect(x0, x1)] }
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

fn partition_matches(
    part: &PartitionSource,
    wgs84_bbox: [f64; 4],
    dt_range: Option<DatetimeRange>,
    collections: &[String],
    cql_filter: Option<&Cql2Filter>,
) -> bool {
    if part.bbox_wgs84.can_prune_for_query(wgs84_bbox) {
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
    part.meta
        .row_groups
        .iter()
        .enumerate()
        .filter_map(|(idx, rg)| {
            if let Some(&ev) = part.rg_bounds.get(idx)
                && ev.can_prune_for_query(wgs84_bbox)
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

#[cfg(test)]
mod tests {
    use super::super::GeoparquetOptions;
    use super::super::test_fixtures::{
        RichStacRow, build_custom_stac_geoparquet, build_rich_stac_geoparquet,
    };
    use super::*;
    use crate::datetime::parse_rfc3339_to_utc_ns;
    use cogzilla_io::MemoryByteStore;

    fn dummy_scene(id: &str) -> CatalogScene {
        CatalogScene {
            id: Some(id.to_string()),
            collection: None,
            bbox_wgs84: None,
            assets: std::collections::BTreeMap::new(),
        }
    }

    fn cache_key_with_id(id: i64) -> QueryCacheKey {
        QueryCacheKey {
            min_x_bits: (id as f64).to_bits(),
            min_y_bits: 0.0f64.to_bits(),
            max_x_bits: ((id + 1) as f64).to_bits(),
            max_y_bits: 1.0f64.to_bits(),
            cols: 0,
            rows: 0,
            mercator: false,
            allow_coverage_pruning: false,
            assets: Vec::new(),
            datetime: None,
            collections: Vec::new(),
            filter_canonical: None,
            scan_limit: 200,
            sort_by_datetime: false,
            generation: 0,
        }
    }

    fn empty_partition_source() -> PartitionSource {
        PartitionSource {
            uri: "mem://p.parquet".to_string(),
            bbox_wgs84: cogzilla_parquet::SpatialBoundEvidence::Unknown,
            datetime_ns: None,
            collections: None,
            properties_bounds: HashMap::new(),
            num_rows: None,
        }
    }

    #[test]
    fn sorted_scene_candidate_orders_newest_first_then_seq_and_none_last() {
        let candidates = vec![
            SortedSceneCandidate {
                ts_ns: None,
                seq: 0,
                scene: dummy_scene("none_0"),
                polys: None,
            },
            SortedSceneCandidate {
                ts_ns: Some(100),
                seq: 1,
                scene: dummy_scene("ts100_seq1"),
                polys: None,
            },
            SortedSceneCandidate {
                ts_ns: Some(200),
                seq: 2,
                scene: dummy_scene("ts200_seq2"),
                polys: None,
            },
            SortedSceneCandidate {
                ts_ns: Some(200),
                seq: 0,
                scene: dummy_scene("ts200_seq0"),
                polys: None,
            },
            SortedSceneCandidate {
                ts_ns: None,
                seq: 3,
                scene: dummy_scene("none_3"),
                polys: None,
            },
        ];

        // Simulate bounded top-K heap with cap = 3 (mirrors query.rs sorted path)
        let cap = 3;
        let mut heap: BinaryHeap<SortedSceneCandidate> = BinaryHeap::with_capacity(cap);
        for cand in candidates {
            if heap.len() < cap {
                heap.push(cand);
            } else if let Some(mut worst) = heap.peek_mut()
                && cand < *worst
            {
                *worst = cand;
            }
        }
        let ids: Vec<String> = heap
            .into_sorted_vec()
            .into_iter()
            .filter_map(|c| c.scene.id)
            .collect();
        assert_eq!(ids, vec!["ts200_seq0", "ts200_seq2", "ts100_seq1"]);
    }

    #[test]
    fn bounded_query_cache_handles_hit_miss_update_and_fifo_eviction() {
        let mut cache = BoundedQueryCache::new();
        let k0 = cache_key_with_id(0);
        assert!(cache.get(&k0).is_none());

        cache.insert(k0.clone(), vec![dummy_scene("v1")]);
        assert_eq!(cache.get(&k0).unwrap()[0].id.as_deref(), Some("v1"));

        // Overwriting an existing key updates in-place without duplicating queue entries
        cache.insert(k0.clone(), vec![dummy_scene("v2")]);
        assert_eq!(cache.get(&k0).unwrap()[0].id.as_deref(), Some("v2"));
        assert_eq!(cache.order.len(), 1);
        assert_eq!(cache.map.len(), 1);

        // Fill up to QUERY_CACHE_CAP and insert one more -> k0 (oldest) is evicted
        for i in 1..=(QUERY_CACHE_CAP as i64) {
            cache.insert(cache_key_with_id(i), vec![dummy_scene(&format!("s{i}"))]);
        }
        assert_eq!(cache.map.len(), QUERY_CACHE_CAP);
        assert_eq!(cache.order.len(), QUERY_CACHE_CAP);
        assert!(cache.get(&k0).is_none(), "oldest key should be evicted");
        assert!(
            cache.get(&cache_key_with_id(1)).is_some(),
            "second-oldest key should remain"
        );
        assert!(
            cache.get(&cache_key_with_id(QUERY_CACHE_CAP as i64)).is_some(),
            "newest key should be present"
        );
    }

    #[test]
    fn partition_matches_prunes_by_bbox_datetime_collections_and_cql2() {
        let mut part = empty_partition_source();
        // No metadata -> cannot prune
        assert!(partition_matches(&part, [0.0, 0.0, 10.0, 10.0], None, &[], None));

        // Bbox pruning (all 4 disjoint directions + touching edge)
        part.bbox_wgs84 =
            cogzilla_parquet::SpatialBoundEvidence::KnownOuterBound([10.0, 20.0, 30.0, 40.0]);
        assert!(!partition_matches(&part, [31.0, 20.0, 40.0, 40.0], None, &[], None)); // east
        assert!(!partition_matches(&part, [0.0, 20.0, 9.0, 40.0], None, &[], None)); // west
        assert!(!partition_matches(&part, [10.0, 41.0, 30.0, 50.0], None, &[], None)); // north
        assert!(!partition_matches(&part, [10.0, 0.0, 30.0, 19.0], None, &[], None)); // south
        assert!(partition_matches(&part, [30.0, 40.0, 35.0, 45.0], None, &[], None)); // touching corner

        // Datetime pruning
        let (t1, _) = parse_rfc3339_to_utc_ns("2025-05-01T00:00:00Z").unwrap();
        let (t2, _) = parse_rfc3339_to_utc_ns("2025-05-31T23:59:59Z").unwrap();
        part.datetime_ns = Some((t1, t2));
        let june = DatetimeRange::parse("2025-06-01T00:00:00Z/2025-06-30T23:59:59Z").unwrap();
        let may = DatetimeRange::parse("2025-05-15T00:00:00Z/2025-05-16T00:00:00Z").unwrap();
        assert!(!partition_matches(&part, [10.0, 20.0, 30.0, 40.0], Some(june), &[], None));
        assert!(partition_matches(&part, [10.0, 20.0, 30.0, 40.0], Some(may), &[], None));

        // Collection pruning
        part.collections = Some(vec!["s2-l2a".into(), "landsat".into()]);
        assert!(!partition_matches(
            &part,
            [10.0, 20.0, 30.0, 40.0],
            None,
            &["naip".into()],
            None
        ));
        assert!(partition_matches(
            &part,
            [10.0, 20.0, 30.0, 40.0],
            None,
            &["naip".into(), "landsat".into()],
            None
        ));

        // CQL2 pruning via properties_bounds (both bare and "properties."-prefixed)
        part.num_rows = Some(10);
        part.properties_bounds.insert(
            "eo:cloud_cover".into(),
            ColumnStatSummary {
                bound: Some(PropertyBound::Float(40.0, 80.0)),
                null_count: Some(0),
                num_rows: Some(10),
            },
        );
        let f_cloud_miss = Cql2Filter::parse("eo:cloud_cover < 20", None).unwrap();
        let f_cloud_prefixed_miss =
            Cql2Filter::parse("properties.eo:cloud_cover < 20", None).unwrap();
        let f_cloud_hit = Cql2Filter::parse("eo:cloud_cover <= 50", None).unwrap();
        assert!(!partition_matches(
            &part,
            [10.0, 20.0, 30.0, 40.0],
            None,
            &[],
            Some(&f_cloud_miss)
        ));
        assert!(!partition_matches(
            &part,
            [10.0, 20.0, 30.0, 40.0],
            None,
            &[],
            Some(&f_cloud_prefixed_miss)
        ));
        assert!(partition_matches(
            &part,
            [10.0, 20.0, 30.0, 40.0],
            None,
            &[],
            Some(&f_cloud_hit)
        ));

        // CQL2 pruning via synthetic datetime stat from part.datetime_ns
        let f_dt_miss =
            Cql2Filter::parse("datetime > TIMESTAMP('2025-07-01T00:00:00Z')", None).unwrap();
        assert!(!partition_matches(
            &part,
            [10.0, 20.0, 30.0, 40.0],
            None,
            &[],
            Some(&f_dt_miss)
        ));

        // CQL2 pruning via synthetic collection stat from part.collections
        let f_col_miss = Cql2Filter::parse("collection = 'naip'", None).unwrap();
        let f_col_hit = Cql2Filter::parse("collection = 's2-l2a'", None).unwrap();
        assert!(!partition_matches(
            &part,
            [10.0, 20.0, 30.0, 40.0],
            None,
            &[],
            Some(&f_col_miss)
        ));
        assert!(partition_matches(
            &part,
            [10.0, 20.0, 30.0, 40.0],
            None,
            &[],
            Some(&f_col_hit)
        ));

        // Unknown property -> cannot prune (PossibleMatch)
        let f_unknown = Cql2Filter::parse("sun_elevation > 45", None).unwrap();
        assert!(partition_matches(
            &part,
            [10.0, 20.0, 30.0, 40.0],
            None,
            &[],
            Some(&f_unknown)
        ));
    }

    #[tokio::test]
    async fn surviving_rgs_respects_fallback_datetime_null_guard_and_collection_and_cql2_stats() {
        let ts_may = parse_rfc3339_to_utc_ns("2025-05-10T12:00:00Z").unwrap().0 / 1_000_000;
        let ts_aug = parse_rfc3339_to_utc_ns("2025-08-10T12:00:00Z").unwrap().0 / 1_000_000;

        let (pfile, _) = build_rich_stac_geoparquet(
            &[
                vec![RichStacRow {
                    id: "r0",
                    collection: "alpha",
                    bbox: [-10.0, -10.0, 0.0, 0.0],
                    datetime_ms: ts_may as i64,
                    cloud_cover: 10.0,
                    platform: "p1",
                    red_href: "https://cdn.example/r0_red.tif",
                    nir_href: "https://cdn.example/r0_nir.tif",
                }],
                vec![RichStacRow {
                    id: "r1",
                    collection: "zeta",
                    bbox: [10.0, 10.0, 20.0, 20.0],
                    datetime_ms: ts_aug as i64,
                    cloud_cover: 75.0,
                    platform: "p2",
                    red_href: "https://cdn.example/r1_red.tif",
                    nir_href: "https://cdn.example/r1_nir.tif",
                }],
            ],
            false,
        );
        let store = Arc::new(MemoryByteStore::new());
        store.insert("mem://rg/items.parquet", pfile);
        let cat = GeoparquetCatalog::open(
            Arc::clone(&store),
            "mem://rg/items.parquet",
            GeoparquetOptions::default(),
        )
        .await
        .unwrap();
        let epoch = cat.current_epoch();
        let opened = epoch.opened_partitions[0].get().unwrap().clone();
        let opened = opened.as_ref();

        // Collection stat pruning
        assert_eq!(
            surviving_rgs_in_partition(opened, [-20.0, -20.0, 30.0, 30.0], None, &["alpha".into()], None),
            vec![0]
        );
        assert_eq!(
            surviving_rgs_in_partition(opened, [-20.0, -20.0, 30.0, 30.0], None, &["middle".into()], None),
            Vec::<usize>::new()
        );

        // Datetime pruning when datetime has no nulls
        let aug_range = DatetimeRange::parse("2025-08-01T00:00:00Z/2025-08-31T23:59:59Z").unwrap();
        assert_eq!(
            surviving_rgs_in_partition(opened, [-20.0, -20.0, 30.0, 30.0], Some(aug_range), &[], None),
            vec![1]
        );

        // CQL2 row-group pruning
        let low_cloud = Cql2Filter::parse("eo:cloud_cover <= 20", None).unwrap();
        assert_eq!(
            surviving_rgs_in_partition(opened, [-20.0, -20.0, 30.0, 30.0], None, &[], Some(&low_cloud)),
            vec![0]
        );

        // Fallback datetime guard: if start_datetime_leaf is present AND datetime column has nulls
        // (null_count != Some(0)), RG must NOT be pruned by datetime stats.
        let mut meta_with_nulls = (*opened.meta).clone();
        let dl = opened.datetime_leaf.unwrap();
        if let Some(st) = meta_with_nulls.row_groups[0].columns[dl]
            .meta_data
            .as_mut()
            .and_then(|cm| cm.statistics.as_mut())
        {
            st.null_count = Some(1);
        }
        let opened_with_fallback = OpenedPartition {
            tail: opened.tail.clone(),
            meta: Arc::new(meta_with_nulls),
            bbox_cols: opened.bbox_cols,
            rg_bounds: opened.rg_bounds.clone(),
            geometry_leaf: opened.geometry_leaf,
            datetime_leaf: opened.datetime_leaf,
            start_datetime_leaf: Some(dl),
            end_datetime_leaf: None,
            collection_leaf: opened.collection_leaf,
            id_leaf: opened.id_leaf,
            asset_schema: opened.asset_schema.clone(),
            bounds_wgs84: opened.bounds_wgs84,
            spherical_edges: opened.spherical_edges,
            prop_leaves: opened.prop_leaves.clone(),
        };
        assert_eq!(
            surviving_rgs_in_partition(
                &opened_with_fallback,
                [-20.0, -20.0, 30.0, 30.0],
                Some(aug_range),
                &[],
                None,
            ),
            vec![0, 1],
            "RG0 has datetime nulls with fallback start_datetime column so it must not be pruned"
        );
    }

    #[tokio::test]
    async fn query_rejects_degenerate_bboxes_without_io_and_handles_missing_asset_error() {
        let ts = parse_rfc3339_to_utc_ns("2025-02-01T00:00:00Z").unwrap().0 / 1_000_000;
        let (pfile, _) = build_rich_stac_geoparquet(
            &[vec![RichStacRow {
                id: "s0",
                collection: "c",
                bbox: [-5.0, -5.0, 5.0, 5.0],
                datetime_ms: ts as i64,
                cloud_cover: 1.0,
                platform: "p",
                red_href: "https://cdn.example/scene_red.tif",
                nir_href: "https://cdn.example/scene_nir.tif",
            }]],
            false,
        );
        let store = Arc::new(MemoryByteStore::new());
        store.insert("mem://deg/items.parquet", pfile);

        let cat = GeoparquetCatalog::open(
            Arc::clone(&store),
            "mem://deg/items.parquet",
            GeoparquetOptions::default(),
        )
        .await
        .unwrap();
        let reqs_after_open = store.requests();

        for bad_bbox in [
            [5.0, -5.0, -5.0, 5.0],            // west > east
            [-5.0, 5.0, 5.0, -5.0],            // south > north
            [f64::NAN, -1.0, 1.0, 1.0],        // NaN
            [f64::NEG_INFINITY, -1.0, 1.0, 1.0],
            [-1.0, -1.0, f64::INFINITY, 1.0],
        ] {
            let hits = cat.query_wgs84(bad_bbox, None).await.unwrap();
            assert!(hits.is_empty(), "expected empty result for {bad_bbox:?}");
        }
        assert_eq!(
            store.requests(),
            reqs_after_open,
            "degenerate bboxes must short-circuit before any store I/O"
        );

        // Requesting an asset not present in the StructHrefs schema yields BadRequest
        let err = cat
            .query_scenes_wgs84_with_opts(
                [-1.0, -1.0, 1.0, 1.0],
                None,
                &CatalogQuery {
                    assets: vec!["nonexistent_band".into()],
                    ..Default::default()
                },
            )
            .await
            .unwrap_err();
        assert!(
            matches!(err, CatalogError::BadRequest(ref msg) if msg.contains("nonexistent_band")),
            "unexpected error: {err:?}"
        );
    }

    #[tokio::test]
    async fn scan_limit_and_sort_by_datetime_and_cache_invalidation_work_across_paths() {
        let ts1 = parse_rfc3339_to_utc_ns("2025-01-01T00:00:00Z").unwrap().0 / 1_000_000;
        let ts2 = parse_rfc3339_to_utc_ns("2025-03-01T00:00:00Z").unwrap().0 / 1_000_000;
        let ts3 = parse_rfc3339_to_utc_ns("2025-06-01T00:00:00Z").unwrap().0 / 1_000_000;
        let ts4 = parse_rfc3339_to_utc_ns("2025-09-01T00:00:00Z").unwrap().0 / 1_000_000;

        let (pfile, _) = build_rich_stac_geoparquet(
            &[vec![
                RichStacRow {
                    id: "s_jan",
                    collection: "c",
                    bbox: [0.0, 0.0, 2.0, 2.0],
                    datetime_ms: ts1 as i64,
                    cloud_cover: 1.0,
                    platform: "p",
                    red_href: "https://cdn.example/1.tif",
                    nir_href: "https://cdn.example/1n.tif",
                },
                RichStacRow {
                    id: "s_sep",
                    collection: "c",
                    bbox: [2.0, 0.0, 4.0, 2.0],
                    datetime_ms: ts4 as i64,
                    cloud_cover: 1.0,
                    platform: "p",
                    red_href: "https://cdn.example/4.tif",
                    nir_href: "https://cdn.example/4n.tif",
                },
                RichStacRow {
                    id: "s_mar",
                    collection: "c",
                    bbox: [4.0, 0.0, 6.0, 2.0],
                    datetime_ms: ts2 as i64,
                    cloud_cover: 1.0,
                    platform: "p",
                    red_href: "https://cdn.example/2.tif",
                    nir_href: "https://cdn.example/2n.tif",
                },
                RichStacRow {
                    id: "s_jun",
                    collection: "c",
                    bbox: [6.0, 0.0, 8.0, 2.0],
                    datetime_ms: ts3 as i64,
                    cloud_cover: 1.0,
                    platform: "p",
                    red_href: "https://cdn.example/3.tif",
                    nir_href: "https://cdn.example/3n.tif",
                },
            ]],
            false,
        );
        let store = Arc::new(MemoryByteStore::new());
        store.insert("mem://lim/items.parquet", pfile);

        let cat = GeoparquetCatalog::open(
            Arc::clone(&store),
            "mem://lim/items.parquet",
            GeoparquetOptions {
                assets: vec!["red".into()],
                ..Default::default()
            },
        )
        .await
        .unwrap();

        // 1. Unsorted non-coverage path respects scan_limit
        let unsorted = cat
            .query_scenes_wgs84_with_opts(
                [0.0, 0.0, 8.0, 2.0],
                None,
                &CatalogQuery {
                    scan_limit: Some(2),
                    sort_by_datetime: Some(false),
                    allow_coverage_pruning: false,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        let unsorted_ids: Vec<_> = unsorted.iter().filter_map(|s| s.id.as_deref()).collect();
        assert_eq!(unsorted_ids, vec!["s_jan", "s_sep"]);

        // 2. Early-exit coverage path respects scan_limit even before full coverage
        let early = cat
            .query_scenes_wgs84_with_opts(
                [0.0, 0.0, 8.0, 2.0],
                SampleGrid::for_image(32, 32, false),
                &CatalogQuery {
                    scan_limit: Some(2),
                    sort_by_datetime: Some(false),
                    allow_coverage_pruning: true,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(early.len(), 2);

        // 3. Sorted path with scan_limit=2 picks the 2 newest scenes (Sep, Jun)
        let sorted = cat
            .query_scenes_wgs84_with_opts(
                [0.0, 0.0, 8.0, 2.0],
                None,
                &CatalogQuery {
                    scan_limit: Some(2),
                    sort_by_datetime: Some(true),
                    allow_coverage_pruning: false,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        let sorted_ids: Vec<_> = sorted.iter().filter_map(|s| s.id.as_deref()).collect();
        assert_eq!(sorted_ids, vec!["s_sep", "s_jun"]);

        // 4. Query cache hit avoids additional store requests; invalidate() forces a fresh scan
        let reqs_before_hit = store.requests();
        let cached = cat
            .query_scenes_wgs84_with_opts(
                [0.0, 0.0, 8.0, 2.0],
                None,
                &CatalogQuery {
                    scan_limit: Some(2),
                    sort_by_datetime: Some(true),
                    allow_coverage_pruning: false,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(cached.len(), 2);
        assert_eq!(store.requests(), reqs_before_hit, "cache hit should do 0 I/O");

        cat.invalidate();
        let after_inv = cat
            .query_scenes_wgs84_with_opts(
                [0.0, 0.0, 8.0, 2.0],
                None,
                &CatalogQuery {
                    scan_limit: Some(2),
                    sort_by_datetime: Some(true),
                    allow_coverage_pruning: false,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(after_inv.len(), 2);
        assert!(
            store.requests() > reqs_before_hit,
            "invalidate() must bump epoch and bypass stale cache entry"
        );
    }

    #[tokio::test]
    async fn open_partitions_bounded_preserves_order_above_concurrency_limit() {
        let count = MAX_CONCURRENT_FOOTER_OPENS + 4;
        let store = Arc::new(MemoryByteStore::new());
        let mut part_entries = Vec::with_capacity(count);
        for i in 0..count {
            let x0 = (i as f64) * 2.0;
            let href = format!("https://cdn.example/p{i}.tif");
            let (pfile, _) = build_custom_stac_geoparquet(&[([x0, 0.0, x0 + 1.5, 1.5], &href)]);
            let name = format!("p{i}.parquet");
            store.insert(format!("mem://many/{name}"), pfile);
            part_entries.push(serde_json::json!({
                "href": name,
                "bbox": [x0, 0.0, x0 + 1.5, 1.5],
                "num_rows": 1
            }));
        }
        let manifest = serde_json::json!({ "partitions": part_entries });
        store.insert("mem://many/manifest.json", serde_json::to_vec(&manifest).unwrap());

        let cat = GeoparquetCatalog::open(
            Arc::clone(&store),
            "mem://many/manifest.json",
            GeoparquetOptions {
                assets: vec!["visual".into()],
                ..Default::default()
            },
        )
        .await
        .unwrap();

        let scenes = cat
            .query_scenes_wgs84_with_opts(
                [0.0, 0.0, (count as f64) * 2.0, 2.0],
                None,
                &CatalogQuery {
                    allow_coverage_pruning: false,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(scenes.len(), count);
        for (i, scene) in scenes.iter().enumerate() {
            let expected = format!("https://cdn.example/p{i}.tif");
            assert_eq!(
                scene.assets.get("visual").map(String::as_str),
                Some(expected.as_str()),
                "partition {i} out of order"
            );
        }
    }
}
