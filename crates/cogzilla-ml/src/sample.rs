//! `cogzilla-ml sample` — stratified, deterministic, 64-bit Morton-ordered `GeoBox` patch
//! manifest generator (`GeoParquet v1.1` or `JSONL`).

use std::collections::{BTreeMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;

use cogzilla_tiler::cql2::{Cql2Filter, RowValue};
use cogzilla_tiler::is_geoparquet_path;
use cogzilla_tiler::{
    Affine2D, BurnMode, BurnedLabels, ByteStore, COV_EPS, CogBlockStore, CogReader, CrsModel,
    DatasetReader, GeoBox, LonSpan, SceneExtent, TilerContext, auto_utm_epsg, burn_zones_to_grid,
    query_geoparquet_extents,
};

use crate::MlError;
use crate::manifest::{ManifestPatch, write_manifest};
use crate::morton::{SplitMix64, patch_morton_key};
use crate::zones_loader::{load_wgs84_zones, wgs84_bbox_to_crs};
use cogzilla_tiler::geo::wgs84_bboxes_intersect;
use cogzilla_tiler::zones::{ZoneFeature, ZoneGeometry};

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
    let explicit = cfg.bbox.map(canonical_bbox).transpose()?;
    let mut aoi_union = explicit;
    let aoi = if let Some(uri) = &cfg.aoi {
        let (features, crs) =
            load_wgs84_zones(store.clone(), uri, explicit.map(catalog_envelope)).await?;
        let mut indexed = Vec::new();
        for feature in features {
            if let Some(bb) = feature.geometry.bbox() {
                indexed.push((bbox_to_wgs84(&crs, bb)?, feature));
            }
        }
        aoi_union = union_bbox(
            cfg.bbox
                .into_iter()
                .chain(indexed.iter().map(|(bb, _)| *bb)),
        )?;
        Some((indexed, crs))
    } else {
        None
    };

    // 2. Discover scenes from GeoParquet catalog or single COG URI.
    let mut direct_cog = None;
    let scenes = if is_geoparquet_path(&cfg.catalog) {
        query_geoparquet_extents(
            &store,
            &cfg.catalog,
            aoi_union.map(catalog_envelope),
            parsed_cql2.as_ref(),
        )
        .await?
    } else {
        let ctx = Arc::new(TilerContext::new(store.clone(), 16 * 1024 * 1024));
        let reader = CogReader::open(ctx, &cfg.catalog).await?;
        let info = reader.info();
        // RPC/GCP datasets have no regular native grid. Keep their WGS84 footprint.
        if let (Some(crs), Some(affine)) = (info.crs, info.native_affine) {
            let grid = GeoBox::new(crs, affine, info.width, info.height)?;
            direct_cog = Some((grid, canonical_bbox(info.bounds_wgs84)?.0));
        }
        let scene = SceneExtent {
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

    if scenes.is_empty()
        || aoi
            .as_ref()
            .is_some_and(|(features, _)| features.is_empty())
    {
        if let Some(ref out_path) = cfg.out {
            write_manifest(out_path, &[])?;
        }
        return Ok(Vec::new());
    }

    // Compute overall sampling WGS84 bbox = AOI union (if given) else union of scenes.
    let (span, south, north) = match aoi_union {
        Some(extent) => extent,
        None => union_bbox(scenes.iter().map(|s| s.bbox))?.expect("nonempty scene list"),
    };

    // 3. Resolve target metric CRS (`auto-utm` or explicit `EPSG:XXXX`).
    let epsg = resolve_target_epsg(&cfg.crs, span.midpoint(), south.midpoint(north))?;
    let target_crs = CrsModel::from_epsg(u32::from(epsg))?;
    let footprint = direct_cog
        .as_ref()
        .and_then(|(grid, scene_span)| CogFootprint::in_crs(grid, &target_crs, *scene_span));

    let label_data = if let Some(uri) = &cfg.labels {
        Some(
            load_wgs84_zones(
                store.clone(),
                uri,
                Some(catalog_envelope((span, south, north))),
            )
            .await?,
        )
    } else {
        None
    };
    let mut candidates = Vec::new();
    // An explicit bbox or AOI still sets the grid origin, even if only part of
    // it overlaps the COG. Catalog scenes provide only WGS84 extents.
    let grids = match &footprint {
        Some(cog) if aoi_union.is_none() => vec![cog.bounds],
        _ => span
            .parts()
            .map(|(west, east)| wgs84_bbox_to_crs(&target_crs, [west, south, east, north]))
            .collect::<Result<Vec<_>, _>>()?,
    };
    let crossing = grids.len() > 1;
    let mut seen = HashSet::new();
    let res = cfg.resolution;
    for native in grids {
        for (g_col, g_row_top) in snapped_origins(native, cfg) {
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
                .try_with_epsg(u32::from(epsg))?;
            let patch_wgs = gbox.bounds_wgs84();

            if let Some((features, crs)) = &aoi
                && !intersects_aoi(&gbox, patch_wgs, features, crs)?
            {
                continue;
            }

            // Attach intersecting scenes.
            let mut matching_scenes = Vec::new();
            let mut timestamp = None;
            for sc in &scenes {
                let intersects = match &footprint {
                    Some(cog) => cog.intersects(&gbox)?,
                    None => wgs84_bboxes_intersect(sc.bbox, patch_wgs),
                };
                if intersects {
                    matching_scenes.push(sc.id.clone());
                    if timestamp.is_none() {
                        timestamp = sc.timestamp.clone();
                    }
                }
            }
            if matching_scenes.is_empty() {
                continue;
            }

            // Optional positive-fraction gate via `burn_zones_to_grid`.
            if let (Some((lbl_feats, lbl_crs)), Some(min_pos)) =
                (&label_data, cfg.min_positive_fraction)
            {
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
                    continue;
                }
            }
            if crossing && !seen.insert((g_col, g_row_top)) {
                continue;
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
        }
    }

    if let Some(cap) = cfg.max_patches
        && candidates.len() > cap
    {
        candidates = stratified_sample(candidates, cap, cfg.seed);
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
    cogzilla_tiler::hash::fnv1a64(scene_id.as_bytes())
}

fn resolve_target_epsg(crs_spec: &str, lon: f64, lat: f64) -> Result<u16, MlError> {
    let trimmed = crs_spec.trim();
    if trimmed.eq_ignore_ascii_case("auto-utm") || trimmed.eq_ignore_ascii_case("utm") {
        let code = auto_utm_epsg(lon, lat)?;
        return u16::try_from(code).map_err(|_| {
            MlError::InvalidArgument(format!("auto-utm EPSG:{code} does not fit in u16"))
        });
    }
    let code_str = trimmed
        .strip_prefix("EPSG:")
        .or_else(|| trimmed.strip_prefix("epsg:"))
        .unwrap_or(trimmed);
    code_str
        .parse::<u16>()
        .map_err(|_| MlError::InvalidArgument(format!("invalid --crs {crs_spec:?}")))
}

fn canonical_bbox(bb: [f64; 4]) -> Result<(LonSpan, f64, f64), MlError> {
    LonSpan::from_west_east(bb[0], bb[2])
        .filter(|_| bb[1].is_finite() && bb[3].is_finite())
        .map(|span| (span, bb[1], bb[3]))
        .ok_or_else(|| MlError::InvalidArgument(format!("non-finite WGS84 bounds {bb:?}")))
}

fn union_bbox(
    boxes: impl Iterator<Item = [f64; 4]>,
) -> Result<Option<(LonSpan, f64, f64)>, MlError> {
    let (mut south, mut north) = (f64::INFINITY, f64::NEG_INFINITY);
    let mut spans = Vec::new();
    for bb in boxes {
        let (span, s, n) = canonical_bbox(bb)?;
        spans.push(span);
        south = south.min(s);
        north = north.max(n);
    }
    Ok(LonSpan::enclosing(spans).map(|span| (span, south, north)))
}

// A linear index needs one ordinary envelope even when the sampling grid is split.
fn catalog_envelope((span, s, n): (LonSpan, f64, f64)) -> [f64; 4] {
    let mut parts = span.parts();
    let (w, e) = parts
        .next()
        .expect("a longitude span has at least one part");
    [w, s, parts.next().map_or(e, |p| p.1), n]
}

/// A direct COG's extent in the sampling CRS. Reprojecting its WGS84
/// envelope back to UTM would expand both axes and shift the patch grid.
struct CogFootprint {
    bounds: [f64; 4],
    outline: Option<ZoneFeature>,
}

impl CogFootprint {
    fn in_crs(grid: &GeoBox, target: &CrsModel, span: LonSpan) -> Option<Self> {
        let same_crs = grid.crs == *target;
        let bounds = grid.bounds();
        // Keep the split WGS84 grid for wrapped longitudes and projections
        // across the seam, where one planar envelope can span the world.
        if (grid.crs.is_geographic() && (bounds[0] < -180.0 || bounds[2] > 180.0))
            || (!same_crs && (span.parts().count() > 1 || span.width() >= 180.0))
        {
            return None;
        }
        if same_crs && grid.affine.is_axis_aligned() {
            return Some(Self {
                bounds,
                outline: None,
            });
        }

        // Trace the actual outer pixel edges, including rotation. Subdivide
        // curved edges as in Transformer::bounds before taking their envelope.
        let transform = grid.crs.transformer_to(target);
        let steps = if same_crs { 1 } else { 16 };
        let (w, h) = (f64::from(grid.width), f64::from(grid.height));
        let corners = [(0., 0.), (w, 0.), (w, h), (0., h), (0., 0.)];
        let mut ring = Vec::new();
        for edge in corners.windows(2) {
            let ((x, y), (end_x, end_y)) = (edge[0], edge[1]);
            for i in 0..steps {
                let t = f64::from(i) / f64::from(steps);
                let (sx, sy) = grid
                    .affine
                    .forward(x + t * (end_x - x), y + t * (end_y - y));
                let (dx, dy) = transform.point(sx, sy).ok()?;
                ring.push([dx, dy]);
            }
        }
        ring.push(ring[0]);
        let geometry = ZoneGeometry::Polygon(vec![ring]);
        Some(Self {
            bounds: geometry.bbox()?,
            outline: Some(ZoneFeature::new(geometry)),
        })
    }

    fn intersects(&self, patch: &GeoBox) -> Result<bool, MlError> {
        let [west, south, east, north] = self.bounds;
        let bounds @ [left, bottom, right, top] = patch.bounds();
        // Sharing an edge does not cover any pixels.
        if right <= west || left >= east || top <= south || bottom >= north {
            return Ok(false);
        }
        let Some(outline) = &self.outline else {
            return Ok(true);
        };
        // Measure positive area in a single cell covering the patch. The
        // reader's out-of-bounds check allows a half-pixel resampling margin.
        let cell = GeoBox::from_bbox(bounds, patch.crs.clone(), 1, 1)?;
        let burned = burn_zones_to_grid(
            &cell.crs,
            cell.affine,
            1,
            1,
            std::slice::from_ref(outline),
            &cell.crs,
            BurnMode::ExactFractional {
                attribute: None,
                num_classes: 1,
                class_map: None,
                max_bytes: None,
            },
        )?;
        // Since exactcover 0.3 (#145 origin-subtracted `Grid::world_to_pixel`),
        // round-off residue (e.g. 5.6e-17 where a reprojected edge grazes a window
        // corner) is written whenever `c > 0.0`; it is not overlap.
        Ok(matches!(
            burned,
            BurnedLabels::FractionalF32 { data, .. } if f64::from(data[0]) > COV_EPS
        ))
    }
}

fn snapped_origins(bb: [f64; 4], cfg: &SampleConfig) -> impl Iterator<Item = (i64, i64)> {
    let res = cfg.resolution;
    let left = (bb[0] / res).floor() as i64;
    let top = (bb[3] / res).ceil() as i64;
    let offsets = |span: i64| {
        let end = if span <= i64::from(cfg.patch_size) {
            1
        } else {
            span
        };
        (0..end).step_by(cfg.stride as usize)
    };
    let cols = offsets((bb[2] / res).ceil() as i64 - left);
    offsets(top - (bb[1] / res).floor() as i64)
        .flat_map(move |row| cols.clone().map(move |col| (left + col, top - row)))
}

fn intersects_aoi(
    patch: &GeoBox,
    wgs: [f64; 4],
    features: &[([f64; 4], ZoneFeature)],
    crs: &CrsModel,
) -> Result<bool, MlError> {
    // One all-touched cell covers the exact patch footprint, including subpixel AOIs.
    let cell = GeoBox::from_bbox(patch.bounds(), patch.crs.clone(), 1, 1)?;
    for (bb, feature) in features {
        if wgs84_bboxes_intersect(*bb, wgs) {
            let burned = burn_zones_to_grid(
                &cell.crs,
                cell.affine,
                1,
                1,
                std::slice::from_ref(feature),
                crs,
                BurnMode::Constant {
                    fill_value: 1,
                    background: 0,
                    all_touched: true,
                },
            )?;
            if matches!(burned, BurnedLabels::I32 { data, .. } if data[0] == 1) {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

type Candidate = ((u16, u64, u64), ManifestPatch);

fn stratified_sample(candidates: Vec<Candidate>, cap: usize, seed: u64) -> Vec<Candidate> {
    let total = candidates.len() as u128;
    let mut strata = BTreeMap::<_, Vec<_>>::new();
    for candidate in candidates {
        strata
            .entry(candidate.1.scene_ids[0].clone())
            .or_default()
            .push(candidate);
    }
    // Largest remainders apportion exactly cap slots, even for small strata.
    let mut groups: Vec<_> = strata
        .into_values()
        .map(|group| {
            let quota = group.len() as u128 * cap as u128;
            ((quota / total) as usize, quota % total, group)
        })
        .collect();
    let mut rng = SplitMix64::new(seed);
    rng.shuffle(&mut groups); // Break equal remainders reproducibly.
    groups.sort_by_key(|(_, remainder, _)| std::cmp::Reverse(*remainder));
    let extra = cap - groups.iter().map(|(n, _, _)| n).sum::<usize>();
    let mut sampled = Vec::with_capacity(cap);
    for (i, (n, _, mut group)) in groups.into_iter().enumerate() {
        rng.shuffle(&mut group);
        sampled.extend(group.into_iter().take(n + usize::from(i < extra)));
    }
    sampled
}

fn bbox_to_wgs84(crs: &CrsModel, bb: [f64; 4]) -> Result<[f64; 4], MlError> {
    if crs.is_wgs84_degrees() {
        return Ok(bb);
    }
    crs.transformer_to(&CrsModel::WGS84)
        .bounds(cogzilla_tiler::Bounds::from_array(bb))
        .map(cogzilla_tiler::Bounds::to_array)
        .map_err(|_| MlError::InvalidArgument(format!("cannot project bounds {bb:?} to WGS84")))
}

#[cfg(test)]
mod tests;
