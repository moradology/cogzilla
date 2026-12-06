//! `cogzilla-ml sample` — stratified, deterministic, 64-bit Morton-ordered `GeoBox` patch
//! manifest generator (`GeoParquet v1.1` or `JSONL`).

use std::collections::{BTreeMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;

use cogzilla_tiler::cql2::{Cql2Filter, RowValue};
use cogzilla_tiler::parquet::is_geoparquet_path;
use cogzilla_tiler::{
    Affine2D, BurnMode, BurnedLabels, ByteStore, CogBlockStore, CogReader, CrsModel, DatasetReader,
    GeoBox, SceneExtent, TilerContext, auto_utm_epsg, burn_zones_to_grid, query_geoparquet_extents,
};

use crate::MlError;
use crate::manifest::{ManifestPatch, write_manifest};
use crate::morton::{SplitMix64, patch_morton_key};
use crate::zones_loader::{load_wgs84_zones, wgs84_bbox_to_crs};
use cogzilla_tiler::geo::wgs84_bboxes_intersect;
use cogzilla_tiler::zones::ZoneFeature;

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
    let explicit = cfg.bbox.map(canonical_bbox);
    let mut aoi_union = explicit;
    let aoi = if let Some(uri) = &cfg.aoi {
        let (features, crs) = load_wgs84_zones(store.clone(), uri, catalog_envelope(explicit)).await?;
        let mut indexed = Vec::new();
        for feature in features {
            if let Some(bb) = feature.geometry.bbox() {
                let wgs = canonical_bbox(bbox_to_wgs84(&crs, bb)?);
                aoi_union = Some(aoi_union.map_or(wgs, |old| union_bbox(old, wgs)));
                indexed.push((wgs, feature));
            }
        }
        Some((indexed, crs))
    } else {
        None
    };

    // 2. Discover scenes from GeoParquet catalog or single COG URI.
    let scenes = if is_geoparquet_path(&cfg.catalog) {
        query_geoparquet_extents(&store, &cfg.catalog, catalog_envelope(aoi_union), parsed_cql2.as_ref())
            .await?
    } else {
        let ctx = Arc::new(TilerContext::new(store.clone(), 16 * 1024 * 1024));
        let reader = CogReader::open(ctx, &cfg.catalog).await?;
        let info = reader.info();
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

    if scenes.is_empty() || aoi.as_ref().is_some_and(|(features, _)| features.is_empty()) {
        if let Some(ref out_path) = cfg.out {
            write_manifest(out_path, &[])?;
        }
        return Ok(Vec::new());
    }

    // Compute overall sampling WGS84 bbox = AOI union (if given) else union of scenes.
    let sample_wgs84 = if let Some(bb) = aoi_union {
        bb
    } else {
        scenes[1..]
            .iter()
            .fold(canonical_bbox(scenes[0].bbox), |bb, s| union_bbox(bb, canonical_bbox(s.bbox)))
    };

    // 3. Resolve target metric CRS (`auto-utm` or explicit `EPSG:XXXX`).
    let [west, south, east, north] = sample_wgs84;
    let crossing = west > east;
    let center_lon = 0.5 * (west + east) + if crossing { 180.0 } else { 0.0 };
    let center_lat = 0.5 * (south + north);
    let epsg = resolve_target_epsg(&cfg.crs, center_lon, center_lat)?;
    let target_crs = CrsModel::from_epsg(epsg)?;

    let regions = if crossing {
        vec![[west, south, 180.0, north], [-180.0, south, east, north]]
    } else {
        vec![sample_wgs84]
    };
    let label_data = if let Some(uri) = &cfg.labels {
        Some(load_wgs84_zones(store.clone(), uri, catalog_envelope(Some(sample_wgs84))).await?)
    } else {
        None
    };
    let mut candidates = Vec::new();
    let mut seen = HashSet::new();
    let res = cfg.resolution;
    for region in regions {
        if crossing && region[0] == region[2] {
            continue;
        }
        let native = wgs84_bbox_to_crs(&target_crs, region)?;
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
                .try_with_epsg(epsg)?;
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
                if wgs84_bboxes_intersect(sc.bbox, patch_wgs) {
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

fn canonical_bbox([w, s, e, n]: [f64; 4]) -> [f64; 4] {
    if e - w >= 360.0 {
        return [-180.0, s, 180.0, n];
    }
    let wrap = |lon: f64| {
        if (-180.0..=180.0).contains(&lon) { lon } else { (lon + 180.0).rem_euclid(360.0) - 180.0 }
    };
    [wrap(w), s, wrap(e), n]
}

fn union_bbox(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    // Unwrap both east edges and choose the shorter enclosing interval.
    let east = |bb: [f64; 4]| if bb[2] < bb[0] { bb[2] + 360.0 } else { bb[2] };
    let interval = |shift| (a[0].min(b[0] + shift), east(a).max(east(b) + shift));
    let (mut west, mut right) = interval(0.0);
    for shift in [-360.0, 360.0] {
        let (w, e) = interval(shift);
        if e - w < right - west {
            (west, right) = (w, e);
        }
    }
    canonical_bbox([west, a[1].min(b[1]), right, a[3].max(b[3])])
}

// A linear spatial index needs an ordinary envelope. The grid and final scene
// intersection retain the two narrow intervals on either side of the dateline.
fn catalog_envelope(bbox: Option<[f64; 4]>) -> Option<[f64; 4]> {
    bbox.map(|[w, s, e, n]| if w > e { [-180.0, s, 180.0, n] } else { [w, s, e, n] })
}

fn snapped_origins(bb: [f64; 4], cfg: &SampleConfig) -> impl Iterator<Item = (i64, i64)> {
    let res = cfg.resolution;
    let left = (bb[0] / res).floor() as i64;
    let top = (bb[3] / res).ceil() as i64;
    let offsets = |span: i64| {
        let end = if span <= i64::from(cfg.patch_size) { 1 } else { span };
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
                BurnMode::Constant { fill_value: 1, background: 0, all_touched: true },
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
        strata.entry(candidate.1.scene_ids[0].clone()).or_default().push(candidate);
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
    crs.wgs84_bounds_of_bbox(bb)
        .ok_or_else(|| MlError::InvalidArgument(format!("cannot project bounds {bb:?} to WGS84")))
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
        two_scene_catalog([-122.50, 37.70, -122.49, 37.71], [-122.48, 37.70, -122.47, 37.71])
    }

    fn two_scene_catalog(bb_clear: [f64; 4], bb_cloudy: [f64; 4]) -> Vec<u8> {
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
            bbox: Some(union_bbox(bb_clear, bb_cloudy)),
            bbox_column: Some("bbox".into()),
            crs: None,
        };
        write_geoparquet(&cols, &geo, ParquetWriterOptions::default()).unwrap()
    }

    #[test]
    fn sampling_bounds_preserve_datum_shifts_and_polar_extrema() {
        let nad27 = CrsModel::from_epsg(4267).unwrap();
        let point = [-100.0, 40.0, -100.0, 40.0];
        let wgs = bbox_to_wgs84(&nad27, point).unwrap();
        let native = wgs84_bbox_to_crs(&nad27, point).unwrap();
        assert!((wgs[0] + 100.00041762).abs() < 1e-8 && (wgs[1] - 40.00000948).abs() < 1e-8);
        assert!((native[0] + 99.99958239).abs() < 1e-8 && (native[1] - 39.99999052).abs() < 1e-8);
        let polar = CrsModel::from_epsg(3413).unwrap();
        for west in [-90.0, -87.0] {
            let projected = wgs84_bbox_to_crs(&polar, [west, 70.0, 90.0, 75.0]).unwrap();
            assert!((projected[2] - 2_187_927.65).abs() < 0.01);
        }
    }

    fn pixel_config() -> SampleConfig {
        SampleConfig {
            catalog: "mem://catalog.parquet".into(),
            patch_size: 1,
            stride: 1,
            resolution: 1.0,
            crs: "EPSG:4326".into(),
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn dateline_cells_and_proportional_scene_cap() {
        let store = MemoryByteStore::new();
        let cfg = SampleConfig { bbox: Some([179.0, 0.0, -179.0, 1.0]), ..pixel_config() };
        store.insert(
            &cfg.catalog,
            two_scene_catalog([-180.0, -90.0, 180.0, 90.0], [-179.8, 0.2, -179.2, 0.8]),
        );
        let patches = sample_patches_with_store(store.clone(), &cfg).await.unwrap();
        assert_eq!(patches.len(), 2);
        let east = patches.iter().find(|p| p.bbox == [179.0, 0.0, 180.0, 1.0]).unwrap();
        let west = patches.iter().find(|p| p.bbox == [-180.0, 0.0, -179.0, 1.0]).unwrap();
        assert_eq!(east.scene_ids.len(), 1);
        assert_eq!(west.scene_ids.len(), 2);

        let unwrapped = SampleConfig { bbox: Some([179.0, 0.0, 181.0, 1.0]), ..cfg.clone() };
        assert_eq!(sample_patches_with_store(store.clone(), &unwrapped).await.unwrap(), patches);

        store.insert(&cfg.catalog, two_scene_catalog([0.1, 0.1, 1.9, 0.9], [2.1, 0.1, 3.9, 0.9]));
        let cfg = SampleConfig { max_patches: Some(2), seed: 2, ..pixel_config() };
        let patches = sample_patches_with_store(store, &cfg).await.unwrap();
        assert_eq!(patches.len(), 2);
        assert_ne!(patches[0].scene_ids, patches[1].scene_ids);
    }

    #[tokio::test]
    async fn one_pixel_sampling_respects_empty_holed_aois_and_projected_labels() {
        let store = MemoryByteStore::new();
        let mut cfg = SampleConfig { bbox: Some([1.0, 1.0, 2.0, 2.0]), ..pixel_config() };
        store.insert(&cfg.catalog, two_scene_catalog([0.0, 0.0, 5.0, 5.0], [8.0, 8.0, 9.0, 9.0]));
        let labels = "mem://labels.geojson";
        store.insert(labels, br#"{"type":"Polygon","crs":{"type":"name","properties":{"name":"EPSG:3857"}},
            "coordinates":[[[100000,100000],[230000,100000],[230000,230000],[100000,230000],[100000,100000]]]}"#.to_vec());
        cfg.labels = Some(labels.into());
        cfg.min_positive_fraction = Some(1.0);
        assert_eq!(sample_patches_with_store(store.clone(), &cfg).await.unwrap().len(), 1);

        let aoi = "mem://aoi.geojson";
        cfg.aoi = Some(aoi.into());
        store.insert(aoi, br#"{"type":"FeatureCollection","features":[]}"#.to_vec());
        assert!(sample_patches_with_store(store.clone(), &cfg).await.unwrap().is_empty());
        cfg.labels = None;
        cfg.bbox = Some([2.0, 2.0, 3.0, 3.0]);
        store.insert(
            aoi,
            br#"{"type":"Polygon","coordinates":[[[0,0],[5,0],[5,5],[0,5],[0,0]],
            [[1,1],[1,4],[4,4],[4,1],[1,1]]]}"#
                .to_vec(),
        );
        let patches = sample_patches_with_store(store, &cfg).await.unwrap();
        assert!(patches.iter().all(|p| p.bbox != [2.0, 2.0, 3.0, 3.0]));
        assert!(patches.iter().any(|p| p.bbox == [0.0, 0.0, 1.0, 1.0]));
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
        let scenes = query_geoparquet_extents(&store, "mem://partly_null.parquet", Some(query_bbox), None)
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
