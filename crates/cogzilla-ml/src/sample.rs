//! `cogzilla-ml sample` — stratified, deterministic, 64-bit Morton-ordered `GeoBox` patch
//! manifest generator (`GeoParquet v1.1` or `JSONL`).

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::PathBuf;
use std::sync::Arc;

use cogzilla_catalog::cql2::Cql2Filter;
use cogzilla_io::ByteStore;
use cogzilla_parquet::{
    FooterParse, SPECULATIVE_FOOTER_BYTES, decode_column_chunk, find_bbox_cols,
    is_geoparquet_path, parse_file_metadata, parse_footer_from_tail, parse_geo_metadata,
};
use cogzilla_proj::CrsModel;
use cogzilla_raster::Affine2D;
use cogzilla_tiler::{CogBlockStore, CogReader, DatasetReader, TilerContext};
use cogzilla_tms::{GeoBox, auto_utm_epsg};
use cogzilla_zonal::{BurnMode, BurnedLabels, burn_zones_to_grid};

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
        vec![SampleScene {
            id: cfg.catalog.clone(),
            bbox: info.bounds_wgs84,
            timestamp: None,
        }]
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
            let gbox = GeoBox::new(target_crs.clone(), affine, cfg.patch_size, cfg.patch_size)?;
            let patch_wgs = geobox_wgs84_bbox(&gbox)?;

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

            let mut hasher = DefaultHasher::new();
            matching_scenes[0].hash(&mut hasher);
            let scene_cluster = hasher.finish();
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

    let mut patches: Vec<ManifestPatch> = candidates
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
    // Keep clippy happy on mutable binding
    let _ = &mut patches;
    Ok(patches)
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
    _cql2: Option<&Cql2Filter>,
) -> Result<Vec<SampleScene>, MlError> {
    let total_size = store
        .get_size(uri)
        .await?
        .ok_or_else(|| MlError::InvalidArgument(format!("unable to determine size of {uri:?}")))?;
    let tail_len = SPECULATIVE_FOOTER_BYTES.min(total_size);
    let tail_start = total_size.saturating_sub(tail_len);
    let tail = store.get_range(uri, tail_start, tail_len).await?;
    let meta = match parse_footer_from_tail(&tail.bytes, total_size)? {
        FooterParse::Complete(m) => m,
        FooterParse::NeedBytes { offset, length } => {
            let full = store.get_range(uri, offset, length).await?;
            parse_file_metadata(&full.bytes)?
        }
    };

    let geo = parse_geo_metadata(&meta)?;
    let covering = geo
        .as_ref()
        .and_then(|g| g.primary())
        .and_then(|c| c.covering_bbox.as_ref());
    let bbox_cols = find_bbox_cols(&meta, covering).ok_or_else(|| {
        MlError::InvalidArgument(format!(
            "GeoParquet catalog {uri:?} has no bbox covering columns"
        ))
    })?;

    let id_leaf = meta
        .leaf_by_path(&["id"])
        .or_else(|| meta.leaf_by_path(&["href"]))
        .or_else(|| meta.leaf_by_path(&["patch_id"]));
    let dt_leaf = meta
        .leaf_by_path(&["datetime"])
        .or_else(|| meta.leaf_by_path(&["timestamp"]));

    let mut scenes = Vec::new();
    for (rg_idx, rg) in meta.row_groups.iter().enumerate() {
        // Row-group bbox pruning!
        if let Some(qb) = query_bbox
            && let Some(stat) =
                cogzilla_parquet::extract_rg_bbox_stat(rg, Some(bbox_cols), &meta.leaves)
            && !bboxes_intersect([stat.xmin, stat.ymin, stat.xmax, stat.ymax], qb)
        {
            continue;
        }

        let decode_leaf = |leaf_idx: usize| -> Result<cogzilla_parquet::DecodedColumn, MlError> {
            let leaf = &meta.leaves[leaf_idx];
            let cm = rg.columns[leaf_idx]
                .meta_data
                .as_ref()
                .ok_or_else(|| MlError::InvalidArgument("missing column metadata".into()))?;
            let (s, e) = cm.byte_range(total_size)?;
            // Synchronous helper not possible for async store; handled below.
            let _ = (leaf, s, e);
            unreachable!()
        };
        let _ = decode_leaf;

        let xmins = read_f64_col(store, uri, total_size, &meta.leaves[bbox_cols.xmin], rg).await?;
        let ymins = read_f64_col(store, uri, total_size, &meta.leaves[bbox_cols.ymin], rg).await?;
        let xmaxs = read_f64_col(store, uri, total_size, &meta.leaves[bbox_cols.xmax], rg).await?;
        let ymaxs = read_f64_col(store, uri, total_size, &meta.leaves[bbox_cols.ymax], rg).await?;
        let ids = if let Some(l) = id_leaf {
            read_str_col(store, uri, total_size, l, rg).await?
        } else {
            vec![None; xmins.len()]
        };
        let dts = if let Some(l) = dt_leaf {
            read_str_col(store, uri, total_size, l, rg).await.unwrap_or_else(|_| vec![None; xmins.len()])
        } else {
            vec![None; xmins.len()]
        };

        for i in 0..xmins.len() {
            let (Some(x0), Some(y0), Some(x1), Some(y1)) = (xmins[i], ymins[i], xmaxs[i], ymaxs[i])
            else {
                continue;
            };
            let bb = [x0, y0, x1, y1];
            if let Some(qb) = query_bbox
                && !bboxes_intersect(bb, qb)
            {
                continue;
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

async fn read_f64_col<S: ByteStore>(
    store: &S,
    uri: &str,
    total_size: u64,
    leaf: &cogzilla_parquet::LeafColumn,
    rg: &cogzilla_parquet::RowGroupMetaData,
) -> Result<Vec<Option<f64>>, MlError> {
    let cm = rg.columns[leaf.leaf_index]
        .meta_data
        .as_ref()
        .ok_or_else(|| MlError::InvalidArgument("missing column metadata".into()))?;
    let (s, e) = cm.byte_range(total_size)?;
    let rr = store.get_range(uri, s, e - s).await?;
    let dc = decode_column_chunk(leaf, cm, &rr.bytes)?;
    Ok(dc.into_flat_f64()?)
}

async fn read_str_col<S: ByteStore>(
    store: &S,
    uri: &str,
    total_size: u64,
    leaf: &cogzilla_parquet::LeafColumn,
    rg: &cogzilla_parquet::RowGroupMetaData,
) -> Result<Vec<Option<String>>, MlError> {
    let cm = rg.columns[leaf.leaf_index]
        .meta_data
        .as_ref()
        .ok_or_else(|| MlError::InvalidArgument("missing column metadata".into()))?;
    let (s, e) = cm.byte_range(total_size)?;
    let rr = store.get_range(uri, s, e - s).await?;
    let dc = decode_column_chunk(leaf, cm, &rr.bytes)?;
    Ok(dc.into_flat_strings()?)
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
    let pts = [
        (bb[0], bb[1]),
        (bb[2], bb[1]),
        (bb[2], bb[3]),
        (bb[0], bb[3]),
    ];
    let mut xmin = f64::INFINITY;
    let mut ymin = f64::INFINITY;
    let mut xmax = f64::NEG_INFINITY;
    let mut ymax = f64::NEG_INFINITY;
    for (x, y) in pts {
        let (lon, lat) = crs.to_lonlat_deg(x, y);
        xmin = xmin.min(lon);
        ymin = ymin.min(lat);
        xmax = xmax.max(lon);
        ymax = ymax.max(lat);
    }
    Ok([xmin, ymin, xmax, ymax])
}

fn geobox_wgs84_bbox(gbox: &GeoBox) -> Result<[f64; 4], MlError> {
    let a = gbox.affine;
    let w = f64::from(gbox.width);
    let h = f64::from(gbox.height);
    let corners = [
        (a.c, a.f),
        (a.a * w + a.c, a.d * w + a.f),
        (a.b * h + a.c, a.e * h + a.f),
        (a.a * w + a.b * h + a.c, a.d * w + a.e * h + a.f),
    ];
    let mut xmin = f64::INFINITY;
    let mut ymin = f64::INFINITY;
    let mut xmax = f64::NEG_INFINITY;
    let mut ymax = f64::NEG_INFINITY;
    for (x, y) in corners {
        let (lon, lat) = if gbox.crs.is_geographic() {
            (x, y)
        } else {
            gbox.crs.to_lonlat_deg(x, y)
        };
        xmin = xmin.min(lon);
        ymin = ymin.min(lat);
        xmax = xmax.max(lon);
        ymax = ymax.max(lat);
    }
    Ok([xmin, ymin, xmax, ymax])
}
