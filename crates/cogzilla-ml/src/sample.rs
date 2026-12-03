//! `cogzilla-ml sample` — stratified, deterministic, 64-bit Morton-ordered `GeoBox` patch
//! manifest generator (`GeoParquet v1.1` or `JSONL`).

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;

use cogzilla_tiler::cql2::{
    Cql2Filter, PruneDecision, RowValue, parse_rfc3339_to_utc_ns, scale_ts_to_ns,
};
use cogzilla_tiler::parquet::{
    DecodedColumn, LeafColumn, SPECULATIVE_FOOTER_BYTES, TypedValues, decode_row_group_leaves,
    find_bbox_cols, footer_tail_range, is_geoparquet_path, parse_footer_with_fetch,
    parse_geo_metadata, plan_row_group_leaves,
};
use cogzilla_tiler::{
    Affine2D, BurnMode, BurnedLabels, ByteStore, CogBlockStore, CogReader, CrsModel, DatasetReader,
    GeoBox, TileByteReq, TilerContext, auto_utm_epsg, burn_zones_to_grid, wkb_envelope,
};

use crate::MlError;
use crate::manifest::{ManifestPatch, write_manifest};
use crate::morton::{SplitMix64, patch_morton_key};
use crate::zones_loader::{bboxes_intersect, load_zone_features};

/// Configuration for [`sample_patches_with_store`].
#[derive(Debug, Clone)]
pub struct SampleConfig {
    /// GeoParquet STAC catalog URI or direct COG URI.
    pub catalog: String,
    /// Optional AOI vector file (GeoParquet / FlatGeobuf / GeoJSON).
    pub aoi: Option<String>,
    /// Optional explicit WGS84 bbox `[minx, miny, maxx, maxy]`.
    pub bbox: Option<[f64; 4]>,
    /// Optional CQL2-Text or CQL2-JSON filter expression.
    pub filter: Option<String>,
    /// Patch width and height in pixels.
    pub patch_size: u32,
    /// Pixel resolution in target CRS units (e.g. `10.0` meters in UTM).
    pub resolution: f64,
    /// Stride in pixels between adjacent patches (`stride <= patch_size` for overlap/halo).
    pub stride: u32,
    /// `"auto-utm"` or `"EPSG:XXXX"`.
    pub crs: String,
    /// Optional vector label URI for positive-fraction filtering.
    pub labels: Option<String>,
    /// Minimum fraction of pixels covered by `--labels` (`0.0..=1.0`).
    pub min_positive_fraction: Option<f64>,
    /// Optional cap on number of emitted patches (deterministically sampled with `seed`).
    pub max_patches: Option<usize>,
    /// Deterministic `SplitMix64` PRNG seed.
    pub seed: u64,
    /// Output manifest path (`.parquet` GeoParquet v1.1 or `.jsonl`).
    pub out: Option<PathBuf>,
}

impl Default for SampleConfig {
    fn default() -> Self {
        Self {
            catalog: String::new(),
            aoi: None,
            bbox: None,
            filter: None,
            patch_size: 256,
            resolution: 10.0,
            stride: 256,
            crs: "auto-utm".to_string(),
            labels: None,
            min_positive_fraction: None,
            max_patches: None,
            seed: 42,
            out: None,
        }
    }
}

#[derive(Debug, Clone)]
struct SampleScene {
    id: String,
    bbox: [f64; 4],
    timestamp: Option<String>,
}

/// Generate a deterministic, Morton-ordered list of [`ManifestPatch`]es (and write to `cfg.out`
/// if provided).
pub async fn sample_patches_with_store<S>(
    store: S,
    cfg: &SampleConfig,
) -> Result<Vec<ManifestPatch>, MlError>
where
    S: CogBlockStore + ByteStore + Clone + 'static,
{
    if cfg.patch_size == 0 || cfg.stride == 0 {
        return Err(MlError::InvalidArgument(
            "patch_size and stride must be > 0".into(),
        ));
    }
    if !cfg.resolution.is_finite() || cfg.resolution <= 0.0 {
        return Err(MlError::InvalidArgument(
            "resolution must be finite and > 0".into(),
        ));
    }

    // Validate CQL2 filter syntax upfront if provided.
    let parsed_cql2 = match cfg.filter.as_deref() {
        Some(f) if !f.trim().is_empty() => Some(Cql2Filter::parse(f, None)?),
        _ => None,
    };

    // 1. Load optional AOI polygons and derive AOI WGS84 bounds.
    let mut aoi_bboxes: Vec<[f64; 4]> = Vec::new();
    let mut aoi_union: Option<[f64; 4]> = cfg.bbox;
    if let Some(ref aoi_uri) = cfg.aoi {
        let (feats, aoi_crs) = load_zone_features(store.clone(), aoi_uri, cfg.bbox, None).await?;
        for feat in &feats {
            if let Some(bb) = feat.geometry.bbox() {
                let wgs = bbox_to_wgs84(&aoi_crs, bb)?;
                aoi_bboxes.push(wgs);
                aoi_union = Some(match aoi_union {
                    Some(cur) => [
                        cur[0].min(wgs[0]),
                        cur[1].min(wgs[1]),
                        cur[2].max(wgs[2]),
                        cur[3].max(wgs[3]),
                    ],
                    None => wgs,
                });
            }
        }
    }

    // 2. Discover scenes from GeoParquet catalog or single COG URI.
    let scenes = if is_geoparquet_path(&cfg.catalog) {
        read_catalog_scenes(&store, &cfg.catalog, aoi_union, parsed_cql2.as_ref()).await?
    } else {
        let ctx = Arc::new(TilerContext::new(store.clone(), 16 * 1024 * 1024));
        let reader = CogReader::open(ctx, &cfg.catalog).await?;
        let info = reader.info();
        let scene = SampleScene {
            id: cfg.catalog.clone(),
            bbox: info.bounds_wgs84,
            timestamp: None,
        };
        if let Some(ref cql2) = parsed_cql2 {
            for prop in cql2.referenced_properties() {
                if !matches!(prop.as_str(), "id" | "bbox" | "geometry") {
                    return Err(MlError::InvalidArgument(format!(
                        "--filter references property {prop:?} which is unavailable for direct COG input {:?}",
                        cfg.catalog
                    )));
                }
            }
            let matched = cql2.eval_row(&|prop| match prop {
                "id" => Some(RowValue::Str(scene.id.clone())),
                "bbox" | "geometry" => Some(RowValue::Bbox(scene.bbox)),
                _ => None,
            });
            if matched { vec![scene] } else { Vec::new() }
        } else {
            vec![scene]
        }
    };

    if scenes.is_empty() {
        if let Some(ref out_path) = cfg.out {
            write_manifest(out_path, &[])?;
        }
        return Ok(Vec::new());
    }

    // Compute overall sampling WGS84 bbox = AOI union (if given) else union of scenes.
    let sample_wgs84 = if let Some(bb) = aoi_union {
        bb
    } else {
        let mut u = scenes[0].bbox;
        for s in scenes.iter().skip(1) {
            u[0] = u[0].min(s.bbox[0]);
            u[1] = u[1].min(s.bbox[1]);
            u[2] = u[2].max(s.bbox[2]);
            u[3] = u[3].max(s.bbox[3]);
        }
        u
    };

    // 3. Resolve target metric CRS (`auto-utm` or explicit `EPSG:XXXX`).
    let center_lon = 0.5 * (sample_wgs84[0] + sample_wgs84[2]);
    let center_lat = 0.5 * (sample_wgs84[1] + sample_wgs84[3]);
    let epsg = resolve_target_epsg(&cfg.crs, center_lon, center_lat)?;
    let target_crs = CrsModel::from_epsg(epsg)?;

    // Project sampling bounds into target CRS and snap origin to integer multiples of resolution.
    let native_bbox = wgs84_bbox_to_crs(&target_crs, sample_wgs84)?;
    let res = cfg.resolution;
    let origin_col = (native_bbox[0] / res).floor() as i64;
    let origin_row_top = (native_bbox[3] / res).ceil() as i64;
    let max_col = (native_bbox[2] / res).ceil() as i64;
    let min_row_bot = (native_bbox[1] / res).floor() as i64;

    let total_cols = (max_col - origin_col).max(1);
    let total_rows = (origin_row_top - min_row_bot).max(1);

    // Optional labels loaded once over the sampling region for positive-fraction filtering.
    let label_data = if let Some(ref lbl_uri) = cfg.labels {
        Some(load_zone_features(store.clone(), lbl_uri, Some(sample_wgs84), None).await?)
    } else {
        None
    };

    // 4. Generate snapped GeoBox patches.
    let mut candidates: Vec<((u16, u64, u64), ManifestPatch)> = Vec::new();
    let stride_i = i64::from(cfg.stride);
    let patch_i = i64::from(cfg.patch_size);

    let mut r_off = 0i64;
    while r_off < total_rows {
        let mut c_off = 0i64;
        while c_off < total_cols {
            let g_col = origin_col + c_off;
            let g_row_top = origin_row_top - r_off;
            let xmin = (g_col as f64) * res;
            let ymax = (g_row_top as f64) * res;
            let affine = Affine2D {
                a: res,
                b: 0.0,
                c: xmin,
                d: 0.0,
                e: -res,
                f: ymax,
            };
            let gbox = GeoBox::new(target_crs.clone(), affine, cfg.patch_size, cfg.patch_size)?
                .try_with_epsg(epsg)?;
            let patch_wgs = gbox.bounds_wgs84();

            // Filter by AOI polygon bboxes when AOI was supplied.
            if !aoi_bboxes.is_empty() && !aoi_bboxes.iter().any(|&ab| bboxes_intersect(ab, patch_wgs)) {
                c_off += stride_i;
                if c_off + patch_i > total_cols && c_off < total_cols && total_cols <= patch_i {
                    break;
                }
                continue;
            }

            // Attach intersecting scenes.
            let mut matching_scenes = Vec::new();
            let mut timestamp = None;
            for sc in &scenes {
                if bboxes_intersect(sc.bbox, patch_wgs) {
                    matching_scenes.push(sc.id.clone());
                    if timestamp.is_none() {
                        timestamp = sc.timestamp.clone();
                    }
                }
            }
            if matching_scenes.is_empty() {
                c_off += stride_i;
                continue;
            }

            // Optional positive-fraction gate via `burn_zones_to_grid`.
            if let (Some((lbl_feats, lbl_crs)), Some(min_pos)) = (&label_data, cfg.min_positive_fraction) {
                let burned = burn_zones_to_grid(
                    &gbox.crs,
                    gbox.affine,
                    gbox.width,
                    gbox.height,
                    lbl_feats,
                    lbl_crs,
                    BurnMode::Constant {
                        fill_value: 1,
                        background: 0,
                        all_touched: false,
                    },
                )?;
                let pos_frac = match burned {
                    BurnedLabels::I32 { data, .. } => {
                        let pos = data.iter().filter(|&&v| v != 0).count();
                        (pos as f64) / (data.len().max(1) as f64)
                    }
                    _ => 0.0,
                };
                if pos_frac < min_pos {
                    c_off += stride_i;
                    continue;
                }
            }

            let scene_cluster = stable_scene_hash(&matching_scenes[0]);
            let sort_key = patch_morton_key(epsg, scene_cluster, g_col, g_row_top);

            candidates.push((
                sort_key,
                ManifestPatch {
                    patch_id: String::new(),
                    epsg,
                    affine: [affine.a, affine.b, affine.c, affine.d, affine.e, affine.f],
                    width: cfg.patch_size,
                    height: cfg.patch_size,
                    bbox: patch_wgs,
                    scene_ids: matching_scenes,
                    timestamp,
                },
            ));

            c_off += stride_i;
            if total_cols <= patch_i {
                break;
            }
        }
        r_off += stride_i;
        if total_rows <= patch_i {
            break;
        }
    }

    // 5. Optional deterministic subsampling via SplitMix64 when `--max-patches` is set.
    if let Some(max_n) = cfg.max_patches
        && candidates.len() > max_n
    {
        let mut rng = SplitMix64::new(cfg.seed);
        rng.shuffle(&mut candidates);
        candidates.truncate(max_n);
    }

    // 6. Sort along 64-bit Morton Z-order curve for downstream L1/L2 cache hit rates.
    candidates.sort_by_key(|(k, _)| *k);

    let patches: Vec<ManifestPatch> = candidates
        .into_iter()
        .enumerate()
        .map(|(i, (_, mut p))| {
            p.patch_id = format!("patch_{i:06}");
            p
        })
        .collect();

    if let Some(ref out_path) = cfg.out {
        write_manifest(out_path, &patches)?;
    }
    Ok(patches)
}

/// Deterministic, toolchain-independent 64-bit FNV-1a hash for scene-id clustering
/// in the Morton sort key.
#[inline]
pub fn stable_scene_hash(scene_id: &str) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in scene_id.as_bytes() {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn resolve_target_epsg(crs_spec: &str, lon: f64, lat: f64) -> Result<u16, MlError> {
    let trimmed = crs_spec.trim();
    if trimmed.eq_ignore_ascii_case("auto-utm") || trimmed.eq_ignore_ascii_case("utm") {
        return Ok(auto_utm_epsg(lon, lat)?);
    }
    let code_str = trimmed
        .strip_prefix("EPSG:")
        .or_else(|| trimmed.strip_prefix("epsg:"))
        .unwrap_or(trimmed);
    code_str
        .parse::<u16>()
        .map_err(|_| MlError::InvalidArgument(format!("invalid --crs {crs_spec:?}")))
}

async fn read_catalog_scenes<S: ByteStore>(
    store: &S,
    uri: &str,
    query_bbox: Option<[f64; 4]>,
    cql2: Option<&Cql2Filter>,
) -> Result<Vec<SampleScene>, MlError> {
    let total_size = store
        .get_size(uri)
        .await?
        .ok_or_else(|| MlError::InvalidArgument(format!("unable to determine size of {uri:?}")))?;
    let (tail_start, tail_len) = footer_tail_range(total_size, SPECULATIVE_FOOTER_BYTES);
    let tail = store.get_range(uri, tail_start, tail_len).await?;
    let meta = parse_footer_with_fetch(
        &tail.bytes,
        total_size,
        |offset, length| async move { Ok::<_, MlError>(store.get_range(uri, offset, length).await?.bytes) },
        MlError::Parquet,
    )
    .await?;

    let geo = parse_geo_metadata(&meta)?;
    let primary_geo = geo.as_ref().and_then(|g| g.primary());
    if let Some(col) = primary_geo {
        match col.crs_state() {
            cogzilla_tiler::parquet::GeoCrsState::DefaultCrs84 => {}
            cogzilla_tiler::parquet::GeoCrsState::Unknown => {
                return Err(MlError::InvalidArgument(format!(
                    "GeoParquet catalog {uri:?} has unknown CRS (\"crs\": null); declare EPSG:4326 / OGC:CRS84 or omit \"crs\" for default OGC:CRS84"
                )));
            }
            cogzilla_tiler::parquet::GeoCrsState::Declared(crs) if !crs.is_wgs84() => {
                return Err(MlError::InvalidArgument(format!(
                    "GeoParquet catalog {uri:?} uses non-WGS84 CRS; reproject catalog to EPSG:4326 / OGC:CRS84"
                )));
            }
            cogzilla_tiler::parquet::GeoCrsState::Declared(_) => {}
        }
    }
    let covering = primary_geo.and_then(|c| c.covering_bbox.as_ref());
    let bbox_cols = find_bbox_cols(&meta, covering);
    let geom_leaf = {
        let primary_name = geo
            .as_ref()
            .map(|g| g.primary_column.as_str())
            .unwrap_or("geometry");
        let wkb_ok = primary_geo
            .is_none_or(|c| c.encoding.is_empty() || c.encoding.eq_ignore_ascii_case("WKB"));
        if wkb_ok {
            meta.leaf_by_path(&[primary_name])
                .or_else(|| {
                    let parts: Vec<&str> = primary_name.split('.').collect();
                    meta.leaf_by_path(&parts)
                })
                .or_else(|| meta.leaf_by_path(&["geometry"]))
        } else {
            None
        }
    };
    if bbox_cols.is_none() && geom_leaf.is_none() {
        return Err(MlError::InvalidArgument(format!(
            "GeoParquet catalog {uri:?} has no bbox covering columns or WKB geometry column"
        )));
    }

    let id_leaf = meta
        .leaf_by_path(&["id"])
        .or_else(|| meta.leaf_by_path(&["href"]))
        .or_else(|| meta.leaf_by_path(&["patch_id"]));
    let dt_leaf = meta
        .leaf_by_path(&["datetime"])
        .or_else(|| meta.leaf_by_path(&["timestamp"]));

    // Map CQL2 property names to Parquet leaf indices.
    let mut prop_leaves: HashMap<String, usize> = HashMap::new();
    for leaf in &meta.leaves {
        if leaf.path.len() == 1 {
            prop_leaves.insert(leaf.path[0].clone(), leaf.leaf_index);
            prop_leaves.insert(format!("properties.{}", leaf.path[0]), leaf.leaf_index);
        } else if leaf.path.len() == 2 && leaf.path[0] == "properties" {
            prop_leaves.insert(leaf.path[1].clone(), leaf.leaf_index);
            prop_leaves.insert(format!("properties.{}", leaf.path[1]), leaf.leaf_index);
        }
        prop_leaves.insert(leaf.path.join("."), leaf.leaf_index);
    }
    if let Some(dt) = dt_leaf {
        prop_leaves.entry("datetime".into()).or_insert(dt.leaf_index);
        prop_leaves.entry("timestamp".into()).or_insert(dt.leaf_index);
    }
    if let Some(idl) = id_leaf {
        prop_leaves.entry("id".into()).or_insert(idl.leaf_index);
    }

    // Validate that every CQL2-referenced property can be evaluated against this catalog.
    let mut cql_prop_leaves: Vec<(String, usize)> = Vec::new();
    if let Some(filter) = cql2 {
        for prop in filter.referenced_properties() {
            if matches!(prop.as_str(), "bbox" | "geometry") {
                continue;
            }
            let Some(&li) = prop_leaves.get(prop) else {
                return Err(MlError::InvalidArgument(format!(
                    "--filter references property {prop:?} which is not present in catalog {uri:?}"
                )));
            };
            cql_prop_leaves.push((prop.clone(), li));
        }
    }

    let mut scenes = Vec::new();
    for (rg_idx, rg) in meta.row_groups.iter().enumerate() {
        // Row-group bbox pruning!
        if let Some(qb) = query_bbox
            && cogzilla_tiler::parquet::extract_rg_bbox_evidence_with_meta(
                rg,
                bbox_cols,
                &meta,
            )
            .can_prune_for_query(qb)
        {
            continue;
        }
        // Row-group CQL2 statistics pruning!
        if let Some(filter) = cql2
            && filter.prune_row_group(&meta, rg, &|prop| prop_leaves.get(prop).copied())
                == PruneDecision::DefiniteSkip
        {
            continue;
        }

        let mut leaf_set = HashSet::new();
        let mut leaves = Vec::new();
        if let Some(bb) = bbox_cols {
            for li in [bb.xmin, bb.ymin, bb.xmax, bb.ymax] {
                if leaf_set.insert(li) {
                    leaves.push(li);
                }
            }
        } else if let Some(gl) = geom_leaf
            && leaf_set.insert(gl.leaf_index)
        {
            leaves.push(gl.leaf_index);
        }
        if let Some(l) = id_leaf
            && leaf_set.insert(l.leaf_index)
        {
            leaves.push(l.leaf_index);
        }
        if let Some(l) = dt_leaf
            && leaf_set.insert(l.leaf_index)
        {
            leaves.push(l.leaf_index);
        }
        for &(_, li) in &cql_prop_leaves {
            if leaf_set.insert(li) {
                leaves.push(li);
            }
        }
        for &li in &leaves {
            if li >= rg.columns.len() {
                return Err(MlError::InvalidArgument(format!(
                    "catalog {uri:?} row group {rg_idx} missing column {li} (only {} columns)",
                    rg.columns.len()
                )));
            }
        }
        let planned = plan_row_group_leaves(&meta, rg_idx, total_size, &leaves)?;
        let reqs: Vec<TileByteReq> = planned
            .iter()
            .enumerate()
            .map(|(slot, p)| {
                let len = u32::try_from(p.length).map_err(|_| {
                    MlError::InvalidArgument("Parquet column chunk exceeds 4 GiB span".into())
                })?;
                Ok(TileByteReq {
                    slot,
                    offset: p.offset,
                    len,
                })
            })
            .collect::<Result<_, MlError>>()?;
        let fetched = store.get_ranges(uri, &reqs, 4).await?;
        let mut cols = decode_row_group_leaves(&meta, rg_idx, &planned, &fetched)?;

        // Pre-decode CQL2 columns before consuming id/dt leaves from `cols`.
        let mut cql_cols: HashMap<String, Vec<RowValue>> = HashMap::new();
        for (prop, li) in &cql_prop_leaves {
            let dc = cols.get(li).ok_or_else(|| {
                MlError::InvalidArgument(format!(
                    "missing decoded column for --filter property {prop:?}"
                ))
            })?;
            let leaf = meta.leaves.get(*li).ok_or_else(|| {
                MlError::InvalidArgument(format!("missing leaf metadata for column {li}"))
            })?;
            let vals = decoded_column_to_row_values(dc, leaf)?;
            cql_cols.insert(prop.clone(), vals);
        }

        let take_f64 = |li: usize,
                        map: &mut HashMap<usize, DecodedColumn>|
         -> Result<Vec<Option<f64>>, MlError> {
            let dc = map
                .remove(&li)
                .ok_or_else(|| MlError::InvalidArgument("missing column metadata".into()))?;
            Ok(dc.into_flat_f64()?)
        };
        let (row_bboxes, mut wkbs, n_rows) = if let Some(bb) = bbox_cols {
            let xmins = take_f64(bb.xmin, &mut cols)?;
            let ymins = take_f64(bb.ymin, &mut cols)?;
            let xmaxs = take_f64(bb.xmax, &mut cols)?;
            let ymaxs = take_f64(bb.ymax, &mut cols)?;
            let n_rows = xmins.len();
            if ymins.len() != n_rows || xmaxs.len() != n_rows || ymaxs.len() != n_rows {
                return Err(MlError::InvalidArgument(format!(
                    "catalog {uri:?} row group {rg_idx} has mismatched bbox column lengths"
                )));
            }
            let row_bboxes: Vec<Option<[f64; 4]>> = (0..n_rows)
                .map(|i| match (xmins[i], ymins[i], xmaxs[i], ymaxs[i]) {
                    (Some(x0), Some(y0), Some(x1), Some(y1))
                        if x0.is_finite()
                            && y0.is_finite()
                            && x1.is_finite()
                            && y1.is_finite() =>
                    {
                        Some([x0, y0, x1, y1])
                    }
                    _ => None,
                })
                .collect();
            (row_bboxes, None::<Vec<Option<Vec<u8>>>>, n_rows)
        } else {
            let gl = geom_leaf.ok_or_else(|| {
                MlError::InvalidArgument("missing geometry column metadata".into())
            })?;
            let dc = cols.remove(&gl.leaf_index).ok_or_else(|| {
                MlError::InvalidArgument("missing geometry column metadata".into())
            })?;
            let geom_bytes = dc.take_flat_bytes()?;
            let n_rows = geom_bytes.len();
            (vec![None; n_rows], Some(geom_bytes), n_rows)
        };
        // Lazily fetch the geometry column when any row has a null or non-finite bbox.
        if wkbs.is_none()
            && row_bboxes.iter().any(Option::is_none)
            && let Some(gl) = geom_leaf
        {
            if gl.leaf_index >= rg.columns.len() {
                return Err(MlError::InvalidArgument(format!(
                    "catalog {uri:?} row group {rg_idx} missing geometry column {} (only {} columns)",
                    gl.leaf_index,
                    rg.columns.len()
                )));
            }
            let geom_planned =
                plan_row_group_leaves(&meta, rg_idx, total_size, &[gl.leaf_index])?;
            let geom_reqs: Vec<TileByteReq> = geom_planned
                .iter()
                .enumerate()
                .map(|(slot, p)| {
                    let len = u32::try_from(p.length).map_err(|_| {
                        MlError::InvalidArgument("Parquet column chunk exceeds 4 GiB span".into())
                    })?;
                    Ok(TileByteReq {
                        slot,
                        offset: p.offset,
                        len,
                    })
                })
                .collect::<Result<_, MlError>>()?;
            let geom_fetched = store.get_ranges(uri, &geom_reqs, 4).await?;
            let mut geom_cols =
                decode_row_group_leaves(&meta, rg_idx, &geom_planned, &geom_fetched)?;
            if let Some(dc) = geom_cols.remove(&gl.leaf_index) {
                let geom_bytes = dc.take_flat_bytes()?;
                if geom_bytes.len() != n_rows {
                    return Err(MlError::InvalidArgument(format!(
                        "catalog {uri:?} row group {rg_idx} geometry column length {} != {n_rows}",
                        geom_bytes.len()
                    )));
                }
                wkbs = Some(geom_bytes);
            }
        }
        let ids = match id_leaf.and_then(|l| cols.remove(&l.leaf_index)) {
            Some(dc) => dc.into_flat_strings()?,
            None => vec![None; n_rows],
        };
        if ids.len() != n_rows {
            return Err(MlError::InvalidArgument(format!(
                "catalog {uri:?} row group {rg_idx} id column length {} != {n_rows}",
                ids.len()
            )));
        }
        let dts = match dt_leaf.and_then(|l| cols.remove(&l.leaf_index)) {
            Some(dc) => dc.into_flat_strings().unwrap_or_else(|_| vec![None; n_rows]),
            None => vec![None; n_rows],
        };
        if dts.len() != n_rows {
            return Err(MlError::InvalidArgument(format!(
                "catalog {uri:?} row group {rg_idx} datetime column length {} != {n_rows}",
                dts.len()
            )));
        }
        for (prop, vals) in &cql_cols {
            if vals.len() != n_rows {
                return Err(MlError::InvalidArgument(format!(
                    "catalog {uri:?} row group {rg_idx} property {prop:?} length {} != {n_rows}",
                    vals.len()
                )));
            }
        }

        for i in 0..n_rows {
            let bb = if let Some(bb) = row_bboxes[i] {
                bb
            } else if let Some(wkb) = wkbs.as_ref().and_then(|v| v.get(i)).and_then(Option::as_deref) {
                let env = wkb_envelope(wkb).map_err(|reason| {
                    MlError::InvalidArgument(format!(
                        "invalid WKB geometry in {uri:?} row group {rg_idx} row {i}: {reason}"
                    ))
                })?;
                let Some(eb) = env else {
                    continue;
                };
                eb
            } else {
                continue;
            };
            if let Some(qb) = query_bbox
                && !bboxes_intersect(bb, qb)
            {
                continue;
            }
            if let Some(filter) = cql2 {
                let matched = filter.eval_row(&|prop| {
                    if matches!(prop, "bbox" | "geometry") {
                        return Some(RowValue::Bbox(bb));
                    }
                    cql_cols.get(prop).and_then(|col| col.get(i)).cloned()
                });
                if !matched {
                    continue;
                }
            }
            let id = ids[i]
                .clone()
                .unwrap_or_else(|| format!("rg{rg_idx}_row{i}"));
            scenes.push(SampleScene {
                id,
                bbox: bb,
                timestamp: dts[i].clone(),
            });
        }
    }
    Ok(scenes)
}

fn decoded_column_to_row_values(
    dc: &DecodedColumn,
    leaf: &LeafColumn,
) -> Result<Vec<RowValue>, MlError> {
    const NS_PER_DAY: i128 = 86_400_000_000_000;
    let n_rows = dc.def_levels.len();
    let mut out = Vec::new();
    out.try_reserve_exact(n_rows).map_err(|_| {
        MlError::InvalidArgument(format!(
            "cannot allocate {n_rows} row values for column {:?}",
            leaf.path.join(".")
        ))
    })?;
    let mut vi = 0usize;
    let next_val = |vi: &mut usize, len: usize| -> Result<usize, MlError> {
        if *vi >= len {
            return Err(MlError::InvalidArgument(format!(
                "corrupt Parquet column {:?}: fewer non-null values than definition levels",
                leaf.path.join(".")
            )));
        }
        let idx = *vi;
        *vi += 1;
        Ok(idx)
    };
    match &dc.values {
        TypedValues::Boolean(vals) => {
            for &d in &dc.def_levels {
                if d == dc.max_def_level {
                    let idx = next_val(&mut vi, vals.len())?;
                    out.push(RowValue::Bool(vals[idx]));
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
                    let idx = next_val(&mut vi, vals.len())?;
                    let raw = vals[idx];
                    let v = if is_unsigned {
                        i64::from(raw as u32)
                    } else {
                        i64::from(raw)
                    };
                    if is_date {
                        out.push(RowValue::TimestampNs(i128::from(v) * NS_PER_DAY));
                    } else {
                        out.push(RowValue::Int(v));
                    }
                } else {
                    out.push(RowValue::Null);
                }
            }
        }
        TypedValues::Int64(vals) => {
            let ts_unit = leaf.timestamp_unit();
            for &d in &dc.def_levels {
                if d == dc.max_def_level {
                    let idx = next_val(&mut vi, vals.len())?;
                    let v = vals[idx];
                    if let Some((unit, _)) = ts_unit {
                        out.push(RowValue::TimestampNs(scale_ts_to_ns(v, unit)));
                    } else {
                        out.push(RowValue::Int(v));
                    }
                } else {
                    out.push(RowValue::Null);
                }
            }
        }
        TypedValues::Float(vals) => {
            for &d in &dc.def_levels {
                if d == dc.max_def_level {
                    let idx = next_val(&mut vi, vals.len())?;
                    out.push(RowValue::Float(f64::from(vals[idx])));
                } else {
                    out.push(RowValue::Null);
                }
            }
        }
        TypedValues::Double(vals) => {
            for &d in &dc.def_levels {
                if d == dc.max_def_level {
                    let idx = next_val(&mut vi, vals.len())?;
                    out.push(RowValue::Float(vals[idx]));
                } else {
                    out.push(RowValue::Null);
                }
            }
        }
        TypedValues::ByteArray(vals) => {
            let is_dt_col = leaf
                .path
                .last()
                .is_some_and(|name| name == "datetime" || name == "timestamp");
            for &d in &dc.def_levels {
                if d == dc.max_def_level {
                    let idx = next_val(&mut vi, vals.len())?;
                    let s = String::from_utf8_lossy(&vals[idx]).into_owned();
                    if is_dt_col && let Some((ns, _)) = parse_rfc3339_to_utc_ns(&s) {
                        out.push(RowValue::TimestampNs(ns));
                    } else {
                        out.push(RowValue::Str(s));
                    }
                } else {
                    out.push(RowValue::Null);
                }
            }
        }
    }
    Ok(out)
}

fn wgs84_bbox_to_crs(crs: &CrsModel, wgs: [f64; 4]) -> Result<[f64; 4], MlError> {
    if crs.is_geographic() {
        return Ok(wgs);
    }
    let pts = [
        (wgs[0], wgs[1]),
        (wgs[2], wgs[1]),
        (wgs[2], wgs[3]),
        (wgs[0], wgs[3]),
        (0.5 * (wgs[0] + wgs[2]), wgs[1]),
        (0.5 * (wgs[0] + wgs[2]), wgs[3]),
    ];
    let mut xmin = f64::INFINITY;
    let mut ymin = f64::INFINITY;
    let mut xmax = f64::NEG_INFINITY;
    let mut ymax = f64::NEG_INFINITY;
    for (lon, lat) in pts {
        let (x, y) = crs.from_lonlat_deg(lon, lat);
        xmin = xmin.min(x);
        ymin = ymin.min(y);
        xmax = xmax.max(x);
        ymax = ymax.max(y);
    }
    Ok([xmin, ymin, xmax, ymax])
}

fn bbox_to_wgs84(crs: &CrsModel, bb: [f64; 4]) -> Result<[f64; 4], MlError> {
    if crs.is_geographic() {
        return Ok(bb);
    }
    if bb[2] > bb[0] && bb[3] > bb[1] {
        return Ok(GeoBox::from_bbox(bb, crs.clone(), 16, 16)?.bounds_wgs84());
    }
    // Degenerate point or zero-area line segment: project endpoints directly.
    let (lon0, lat0) = crs.to_lonlat_deg(bb[0], bb[1]);
    let (lon1, lat1) = crs.to_lonlat_deg(bb[2], bb[3]);
    Ok([
        lon0.min(lon1),
        lat0.min(lat1),
        lon0.max(lon1),
        lat0.max(lat1),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_tiler::MemoryByteStore;
    use cogzilla_tiler::parquet::writer::{
        GeoParquetV11Spec, ParquetWriterOptions, WriteColumn, WriteColumnData,
        encode_wkb_bbox_polygon, write_geoparquet,
    };

    #[test]
    fn stable_scene_hash_is_deterministic_fnv1a() {
        // Standard IETF FNV-1a 64-bit test vectors: "" and "foobar".
        assert_eq!(stable_scene_hash(""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(stable_scene_hash("foobar"), 0x8594_4171_f739_67e8);
        assert_eq!(stable_scene_hash("scene-a"), stable_scene_hash("scene-a"));
        assert_ne!(stable_scene_hash("scene-a"), stable_scene_hash("scene-b"));
    }

    fn build_test_catalog_geoparquet() -> Vec<u8> {
        let bb_clear = [-122.50, 37.70, -122.49, 37.71];
        let bb_cloudy = [-122.48, 37.70, -122.47, 37.71];
        let cols = vec![
            WriteColumn::required(
                "id",
                WriteColumnData::Utf8(vec![
                    Some("scene-clear".into()),
                    Some("scene-cloudy".into()),
                ]),
            ),
            WriteColumn::required(
                "cloud_cover",
                WriteColumnData::Float64(vec![Some(5.0), Some(85.0)]),
            ),
            WriteColumn::required(
                "datetime",
                WriteColumnData::Utf8(vec![
                    Some("2024-06-01T00:00:00Z".into()),
                    Some("2024-06-02T00:00:00Z".into()),
                ]),
            ),
            WriteColumn::required("bbox", WriteColumnData::BboxStruct(vec![bb_clear, bb_cloudy])),
            WriteColumn::required(
                "geometry",
                WriteColumnData::Binary(vec![
                    Some(encode_wkb_bbox_polygon(bb_clear)),
                    Some(encode_wkb_bbox_polygon(bb_cloudy)),
                ]),
            ),
        ];
        let geo = GeoParquetV11Spec {
            primary_column: "geometry".into(),
            geometry_types: vec!["Polygon".into()],
            bbox: Some([-122.50, 37.70, -122.47, 37.71]),
            bbox_column: Some("bbox".into()),
            crs: None,
        };
        write_geoparquet(&cols, &geo, ParquetWriterOptions::default()).unwrap()
    }

    #[tokio::test]
    async fn filter_actually_filters_catalog_scenes_and_rejects_unknown_property() {
        let store = MemoryByteStore::new();
        store.insert("mem://catalog.parquet", build_test_catalog_geoparquet());

        let base_cfg = SampleConfig {
            catalog: "mem://catalog.parquet".into(),
            patch_size: 64,
            resolution: 100.0,
            stride: 64,
            crs: "EPSG:32610".into(),
            ..Default::default()
        };

        let all_patches = sample_patches_with_store(store.clone(), &base_cfg)
            .await
            .unwrap();
        assert!(
            all_patches
                .iter()
                .any(|p| p.scene_ids.iter().any(|s| s == "scene-cloudy")),
            "unfiltered catalog must include scene-cloudy"
        );

        let filtered_cfg = SampleConfig {
            filter: Some("cloud_cover < 20".into()),
            ..base_cfg.clone()
        };
        let filtered = sample_patches_with_store(store.clone(), &filtered_cfg)
            .await
            .unwrap();
        assert!(!filtered.is_empty(), "filtered catalog must keep scene-clear");
        for p in &filtered {
            assert!(
                p.scene_ids.iter().all(|s| s == "scene-clear"),
                "filtered patches must only contain scene-clear, got {:?}",
                p.scene_ids
            );
        }

        let bad_cfg = SampleConfig {
            filter: Some("nonexistent_prop = 'foo'".into()),
            ..base_cfg
        };
        let err = sample_patches_with_store(store, &bad_cfg).await.unwrap_err();
        assert!(
            err.to_string().contains("nonexistent_prop"),
            "expected clear error for unknown property, got: {err}"
        );
    }

    #[test]
    fn resolve_target_epsg_handles_auto_utm_explicit_and_errors() {
        assert_eq!(resolve_target_epsg("auto-utm", -122.4, 37.8).unwrap(), 32610);
        assert_eq!(resolve_target_epsg("UTM", 151.2, -33.9).unwrap(), 32756);
        assert_eq!(resolve_target_epsg("EPSG:32610", 0.0, 0.0).unwrap(), 32610);
        assert_eq!(resolve_target_epsg("epsg:4326", 0.0, 0.0).unwrap(), 4326);
        assert_eq!(resolve_target_epsg("3857", 0.0, 0.0).unwrap(), 3857);
        assert!(resolve_target_epsg("not-a-crs", 0.0, 0.0).is_err());
    }

    #[tokio::test]
    async fn sample_patches_rejects_invalid_config_parameters() {
        let store = MemoryByteStore::new();
        for bad in [
            SampleConfig {
                catalog: "mem://c.tif".into(),
                patch_size: 0,
                stride: 16,
                resolution: 10.0,
                ..Default::default()
            },
            SampleConfig {
                catalog: "mem://c.tif".into(),
                patch_size: 16,
                stride: 0,
                resolution: 10.0,
                ..Default::default()
            },
            SampleConfig {
                catalog: "mem://c.tif".into(),
                patch_size: 16,
                stride: 16,
                resolution: 0.0,
                ..Default::default()
            },
            SampleConfig {
                catalog: "mem://c.tif".into(),
                patch_size: 16,
                stride: 16,
                resolution: -5.0,
                ..Default::default()
            },
            SampleConfig {
                catalog: "mem://c.tif".into(),
                patch_size: 16,
                stride: 16,
                resolution: f64::NAN,
                ..Default::default()
            },
            SampleConfig {
                catalog: "mem://c.tif".into(),
                patch_size: 16,
                stride: 16,
                resolution: 10.0,
                filter: Some("((( invalid cql2".into()),
                ..Default::default()
            },
        ] {
            assert!(sample_patches_with_store(store.clone(), &bad).await.is_err());
        }
    }

    #[tokio::test]
    async fn sample_patches_generates_snapped_overlapping_morton_ordered_windows() {
        use crate::tensor::f32_slice_to_le_bytes;
        use cogzilla_tiler::SampleType;
        use cogzilla_tiler::geotiff::{
            GeoTiffGridSpec, GeoTiffWriteOptions, write_geotiff_typed_f32_chw_with_options,
        };

        // Tiny 32x32 1-band F32 GeoTIFF in EPSG:32610 @ 10m resolution (320m x 320m).
        let vals = vec![1.0f32; 32 * 32];
        let raw = f32_slice_to_le_bytes(&vals);
        let cog_bytes = write_geotiff_typed_f32_chw_with_options(
            &raw,
            SampleType::Float32,
            None,
            None,
            |v| v,
            GeoTiffGridSpec {
                width: 32,
                height: 32,
                bbox: [500_000.0, 4_199_680.0, 500_320.0, 4_200_000.0],
                epsg: 32610,
                return_mask: false,
                options: GeoTiffWriteOptions {
                    compression: cogzilla_tiler::Compression::Deflate,
                    tile_size: Some(16),
                    overviews: false,
                    ..Default::default()
                },
            },
        )
        .to_vec();

        let store = MemoryByteStore::new();
        store.insert("mem://tiny.tif", cog_bytes);

        // Stride 8 with patch_size 16 produces overlapping 16x16 windows snapped to 10m grid.
        let cfg = SampleConfig {
            catalog: "mem://tiny.tif".into(),
            patch_size: 16,
            resolution: 10.0,
            stride: 8,
            crs: "EPSG:32610".into(),
            ..Default::default()
        };
        let patches = sample_patches_with_store(store.clone(), &cfg).await.unwrap();
        assert!(patches.len() >= 4, "expected overlapping windows, got {}", patches.len());

        // Verify snapping, dimensions, sequential patch IDs, and strictly non-decreasing Morton keys.
        let mut prev_key = None;
        for (i, p) in patches.iter().enumerate() {
            assert_eq!(p.patch_id, format!("patch_{i:06}"));
            assert_eq!(p.epsg, 32610);
            assert_eq!((p.width, p.height), (16, 16));
            assert_eq!(p.affine[0], 10.0);
            assert_eq!(p.affine[4], -10.0);
            assert_eq!((p.affine[2] % 10.0).abs(), 0.0);
            assert_eq!((p.affine[5] % 10.0).abs(), 0.0);
            let g_col = (p.affine[2] / 10.0).round() as i64;
            let g_row = (p.affine[5] / 10.0).round() as i64;
            let key = patch_morton_key(p.epsg, stable_scene_hash(&p.scene_ids[0]), g_col, g_row);
            if let Some(pk) = prev_key {
                assert!(key >= pk, "Morton key out of order at patch {i}");
            }
            prev_key = Some(key);
        }

        // Deterministic subsampling with max_patches + seed.
        let sub_cfg = SampleConfig {
            max_patches: Some(3),
            seed: 99,
            ..cfg.clone()
        };
        let sub_a = sample_patches_with_store(store.clone(), &sub_cfg).await.unwrap();
        let sub_b = sample_patches_with_store(store.clone(), &sub_cfg).await.unwrap();
        assert_eq!(sub_a.len(), 3);
        assert_eq!(sub_a, sub_b);

        // Direct COG CQL2 filter on unavailable property is rejected.
        let bad_filter_cfg = SampleConfig {
            filter: Some("cloud_cover < 10".into()),
            ..cfg
        };
        assert!(sample_patches_with_store(store, &bad_filter_cfg).await.is_err());
    }

    #[tokio::test]
    async fn sample_patches_aoi_and_positive_fraction_filtering() {
        let store = MemoryByteStore::new();
        store.insert("mem://catalog.parquet", build_test_catalog_geoparquet());

        // AOI covering only the clear scene (-122.50..-122.49, 37.70..37.71).
        let aoi_geojson = r#"{
            "type": "FeatureCollection",
            "features": [{
                "type": "Feature",
                "properties": {},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[
                        [-122.50, 37.70], [-122.49, 37.70],
                        [-122.49, 37.71], [-122.50, 37.71],
                        [-122.50, 37.70]
                    ]]
                }
            }]
        }"#;
        store.insert("mem://aoi.geojson", aoi_geojson.as_bytes().to_vec());

        // Label polygon covering the same AOI so positive fraction > 0.1 passes,
        // while requiring min_positive_fraction = 1.0 filters out edge patches.
        let cfg = SampleConfig {
            catalog: "mem://catalog.parquet".into(),
            aoi: Some("mem://aoi.geojson".into()),
            labels: Some("mem://aoi.geojson".into()),
            min_positive_fraction: Some(0.1),
            patch_size: 32,
            resolution: 20.0,
            stride: 32,
            crs: "EPSG:32610".into(),
            ..Default::default()
        };
        let patches = sample_patches_with_store(store.clone(), &cfg).await.unwrap();
        assert!(!patches.is_empty());
        for p in &patches {
            assert!(p.scene_ids.iter().all(|s| s == "scene-clear"));
        }

        let strict_cfg = SampleConfig {
            min_positive_fraction: Some(1.0),
            ..cfg
        };
        let strict_patches = sample_patches_with_store(store.clone(), &strict_cfg)
            .await
            .unwrap();
        assert!(
            strict_patches.len() < patches.len(),
            "min_positive_fraction=1.0 should filter out partial edge patches ({} vs {})",
            strict_patches.len(),
            patches.len()
        );

        // Degenerate point bbox projection helper handles zero-area bboxes without error.
        let utm = CrsModel::from_epsg(32610).unwrap();
        let pt_wgs = bbox_to_wgs84(&utm, [500_000.0, 4_200_000.0, 500_000.0, 4_200_000.0]).unwrap();
        assert!((pt_wgs[0] - pt_wgs[2]).abs() < 1e-12);
        assert!((pt_wgs[1] - pt_wgs[3]).abs() < 1e-12);
    }

    #[tokio::test]
    async fn read_catalog_scenes_recovers_null_bbox_row_from_wkb_geometry() {
        use cogzilla_tiler::parquet::writer::{
            ParquetWriterOptions, WriteColumn, WriteColumnData, write_parquet,
        };

        // Build a WKB Polygon covering [-122.50, 37.70, -122.49, 37.71].
        let mut wkb = Vec::new();
        wkb.push(1u8); // little-endian
        wkb.extend_from_slice(&3u32.to_le_bytes()); // Polygon
        wkb.extend_from_slice(&1u32.to_le_bytes()); // 1 ring
        wkb.extend_from_slice(&5u32.to_le_bytes()); // 5 vertices
        for [x, y] in [
            [-122.50f64, 37.70],
            [-122.49, 37.70],
            [-122.49, 37.71],
            [-122.50, 37.71],
            [-122.50, 37.70],
        ] {
            wkb.extend_from_slice(&x.to_le_bytes());
            wkb.extend_from_slice(&y.to_le_bytes());
        }

        // Row 0: distant non-null bbox [100.0, 10.0, 101.0, 11.0].
        // Row 1: NULL bbox, but valid WKB intersecting the query bbox.
        let cols = vec![
            WriteColumn {
                name: "id".into(),
                nullable: false,
                data: WriteColumnData::Utf8(vec![
                    Some("scene-distant".into()),
                    Some("scene-null-bbox-matching-wkb".into()),
                ]),
            },
            WriteColumn {
                name: "xmin".into(),
                nullable: true,
                data: WriteColumnData::Float64(vec![Some(100.0), None]),
            },
            WriteColumn {
                name: "ymin".into(),
                nullable: true,
                data: WriteColumnData::Float64(vec![Some(10.0), None]),
            },
            WriteColumn {
                name: "xmax".into(),
                nullable: true,
                data: WriteColumnData::Float64(vec![Some(101.0), None]),
            },
            WriteColumn {
                name: "ymax".into(),
                nullable: true,
                data: WriteColumnData::Float64(vec![Some(11.0), None]),
            },
            WriteColumn {
                name: "geometry".into(),
                nullable: true,
                data: WriteColumnData::Binary(vec![None, Some(wkb)]),
            },
        ];
        let geo_meta = serde_json::json!({
            "version": "1.1.0",
            "primary_column": "geometry",
            "columns": {
                "geometry": {
                    "encoding": "WKB",
                    "covering": {
                        "bbox": {
                            "xmin": ["xmin"],
                            "ymin": ["ymin"],
                            "xmax": ["xmax"],
                            "ymax": ["ymax"]
                        }
                    }
                }
            }
        })
        .to_string();
        let mut opts = ParquetWriterOptions::default();
        opts.key_value_metadata.insert("geo".into(), geo_meta);
        let pq_bytes = write_parquet(&cols, &opts).unwrap();

        let store = MemoryByteStore::new();
        store.insert("mem://partly_null.parquet", pq_bytes);

        let query_bbox = [-122.50, 37.70, -122.49, 37.71];
        let scenes = read_catalog_scenes(&store, "mem://partly_null.parquet", Some(query_bbox), None)
            .await
            .unwrap();
        assert_eq!(scenes.len(), 1);
        assert_eq!(scenes[0].id, "scene-null-bbox-matching-wkb");
        assert_eq!(scenes[0].bbox, query_bbox);

        // Also run through full sample_patches_with_store to verify end-to-end ML selection.
        let cfg = SampleConfig {
            catalog: "mem://partly_null.parquet".into(),
            bbox: Some(query_bbox),
            patch_size: 32,
            resolution: 50.0,
            stride: 32,
            crs: "EPSG:32610".into(),
            ..Default::default()
        };
        let patches = sample_patches_with_store(store, &cfg).await.unwrap();
        assert!(!patches.is_empty());
        assert!(patches
            .iter()
            .all(|p| p.scene_ids == vec!["scene-null-bbox-matching-wkb".to_string()]));
    }
}
