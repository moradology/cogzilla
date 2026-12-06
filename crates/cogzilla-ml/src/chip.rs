//! `cogzilla-ml chip` and `cogzilla-ml pipe` — multi-modal `GeoBox` co-registration,
//! on-the-fly vector label burning, atomic `--resume`, DDP `--shard` partitioning, and
//! zero-disk WebDataset `.tar` streaming to `stdout`.

use std::collections::{BTreeMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use bytes::BufMut;
use cogzilla_tiler::geotiff::{
    GeoTiffLayout, GeoTiffPhotometric, GeoTiffSample, GeoTiffSpec, GeoTiffWriteOptions,
    retype_f32_geotiff_with_options, try_write_geotiff_affine_with_options,
};
use cogzilla_tiler::zones::ZoneFeature;
use cogzilla_tiler::{
    BurnMerge, BurnMode, BurnedLabels, ByteStore, CogBlockStore, CogReader, CogStore, CrsModel,
    DatasetReader, GeoBox, GeoparquetCatalog, GeoparquetOptions, InMemoryCatalog, MosaicQuery,
    MosaicReader, RasterBuffer, RasterMask, ReadOpts, RenderOptions, SampleType, SceneCatalog,
    SceneEntry, SpeckleAlgorithm, StacReader, TilerContext, ZarrByteStore, ZarrCaches,
    ZarrOpenOpts, ZarrReader, burn_zones_to_grid, is_geoparquet_catalog_uri, load_catalog_json_str,
    parse_speckle_algorithm, wgs84_bbox_to_3857,
};
use futures_util::future::try_join_all;
use futures_util::stream::{self, StreamExt};
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::MlError;
use crate::manifest::{ManifestPatch, write_atomic};
use crate::tensor::{
    SafeTensorDtype, TarWriter, TensorEntry, encode_safetensors, f32_slice_to_le_bytes,
    i32_slice_to_le_bytes, parse_tar_entries, u32_slice_to_le_bytes,
};
use crate::morton::{SplitMix64, belongs_to_shard, parse_shard_spec};
use crate::recipe::{DatasetRecipe, LabelSpec, ModalityKind, ModalitySpec};
use crate::zones_loader::load_zone_features;

/// Sidecar filename written to `out_dir` to detect changed inputs on `--resume`.
pub const RESUME_FINGERPRINT_FILE: &str = ".cogzilla-ml-resume.json";

/// Sidecar suffix written next to a WebDataset `.tar` shard when one or more assigned patches
/// failed under `--continue-on-error`, marking the shard as incomplete for `--resume`.
pub const INCOMPLETE_SHARD_SUFFIX: &str = ".incomplete.json";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct IncompleteShardState {
    version: u32,
    emitted_patch_ids: Vec<String>,
    skipped_valid_patch_ids: Vec<String>,
    failed_patch_ids: Vec<String>,
}

fn incomplete_shard_path(final_path: &Path) -> PathBuf {
    let mut os = final_path.as_os_str().to_os_string();
    os.push(INCOMPLETE_SHARD_SUFFIX);
    PathBuf::from(os)
}

/// Output format for `cogzilla-ml chip`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChipFormat {
    /// Sharded WebDataset `.tar` archives (`shard-00000.tar`, ...).
    #[default]
    WebDatasetTar,
    /// Directory of `{patch_id}.safetensors` + `{patch_id}.json` files.
    SafeTensorsDir,
    /// Directory of compressed tiled `{patch_id}.tif` + `{patch_id}.json` files.
    GeoTiffDir,
}

impl ChipFormat {
    const fn as_str(self) -> &'static str {
        match self {
            Self::WebDatasetTar => "tar",
            Self::SafeTensorsDir => "safetensors",
            Self::GeoTiffDir => "tif",
        }
    }
}

/// Configuration for `chip` and `pipe`.
#[derive(Debug, Clone)]
pub struct ChipConfig {
    pub recipe: DatasetRecipe,
    pub format: ChipFormat,
    pub out_dir: PathBuf,
    pub shard_size: usize,
    pub min_valid: f64,
    pub seed: u64,
    pub shuffle: bool,
    pub shard: Option<String>,
    pub resume: bool,
    pub continue_on_error: bool,
    pub concurrency: usize,
    pub prefetch: usize,
}

impl Default for ChipConfig {
    fn default() -> Self {
        Self {
            recipe: DatasetRecipe::default(),
            format: ChipFormat::WebDatasetTar,
            out_dir: PathBuf::from("chips"),
            shard_size: 256,
            min_valid: 0.0,
            seed: 42,
            shuffle: false,
            shard: None,
            resume: false,
            continue_on_error: false,
            concurrency: 16,
            prefetch: 32,
        }
    }
}

/// Record of a patch that failed evaluation when `continue_on_error` is enabled.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FailedPatch {
    pub patch_id: String,
    pub error: String,
}

/// Summary returned by [`run_chip_with_store`] / [`run_pipe_with_store`].
#[derive(Debug, Clone, Default)]
pub struct ChipSummary {
    pub patches_processed: usize,
    pub patches_emitted: usize,
    pub patches_skipped_valid: usize,
    pub patches_skipped_resume: usize,
    pub patches_failed: usize,
    pub failed_patches: Vec<FailedPatch>,
    pub shards_written: usize,
}

/// Evaluated multi-modal patch ready for serialization or statistics accumulation.
#[derive(Debug, Clone)]
pub struct EvaluatedPatch {
    pub patch: ManifestPatch,
    /// `(modality_name, channels, f32 CHW data, u8 HW valid mask, band_names)`
    pub modalities: Vec<EvaluatedModality>,
    pub label: Option<BurnedLabels>,
}

#[derive(Debug, Clone)]
pub struct EvaluatedModality {
    pub name: String,
    pub channels: usize,
    pub width: usize,
    pub height: usize,
    pub data_f32: Vec<f32>,
    pub valid_mask: Vec<u8>,
    pub band_names: Vec<String>,
    pub nodata: Option<f64>,
}

/// Prepare patch list applying deterministic `--seed`/`--shuffle` and `--shard RANK/WORLD_SIZE`.
pub fn select_and_order_patches(
    patches: &[ManifestPatch],
    seed: u64,
    shuffle: bool,
    shard: Option<&str>,
) -> Result<Vec<ManifestPatch>, MlError> {
    let mut ordered = patches.to_vec();
    if shuffle {
        let mut rng = SplitMix64::new(seed);
        rng.shuffle(&mut ordered);
    }
    if let Some(spec) = shard {
        let (rank, world) = parse_shard_spec(spec).map_err(MlError::InvalidArgument)?;
        ordered = ordered
            .into_iter()
            .enumerate()
            .filter(|(i, _)| belongs_to_shard(*i, rank, world))
            .map(|(_, p)| p)
            .collect();
    }
    Ok(ordered)
}

/// Shared label feature cache loaded once per run.
pub type LoadedLabels = Arc<(Vec<ZoneFeature>, CrsModel, LabelSpec)>;

/// Pre-load vector labels from `recipe.labels` (if configured).
pub async fn preload_labels<S: ByteStore + Clone>(
    store: S,
    recipe: &DatasetRecipe,
) -> Result<Option<LoadedLabels>, MlError> {
    let Some(ref spec) = recipe.labels else {
        return Ok(None);
    };
    let (feats, crs) =
        load_zone_features(store, &spec.uri, None, spec.attribute.as_deref()).await?;
    Ok(Some(Arc::new((feats, crs, spec.clone()))))
}

/// Evaluate all modalities (concurrently) + optional burned labels for a single [`ManifestPatch`].
/// Returns `Ok(None)` when valid-pixel fraction falls below `min_valid`.
pub async fn evaluate_patch<S>(
    ctx: Arc<TilerContext<S>>,
    zarr_caches: Arc<ZarrCaches>,
    patch: &ManifestPatch,
    recipe: &DatasetRecipe,
    loaded_labels: Option<&LoadedLabels>,
    min_valid: f64,
) -> Result<Option<EvaluatedPatch>, MlError>
where
    S: CogBlockStore + ByteStore + ZarrByteStore + Clone + 'static,
{
    let gbox = patch.to_geobox().map_err(|e| MlError::PatchFailed {
        patch_id: patch.patch_id.clone(),
        source: Box::new(e),
    })?;
    let w = gbox.width as usize;
    let h = gbox.height as usize;

    // Fetch all modalities concurrently in one wave.
    let futs = recipe.modalities.iter().map(|m| {
        let ctx_c = ctx.clone();
        let zc = zarr_caches.clone();
        let gb = gbox.clone();
        let patch_scenes = patch.scene_ids.clone();
        let patch_ts = patch.timestamp.clone();
        let pid = patch.patch_id.clone();
        let m_cloned = m.clone();
        async move {
            fetch_modality(ctx_c, zc, &m_cloned, &gb, &patch_scenes, patch_ts.as_deref())
                .await
                .map_err(|e| MlError::ModalityFailed {
                    patch_id: pid,
                    modality: m_cloned.name.clone(),
                    uri: m_cloned.uri.clone(),
                    source: Box::new(e),
                })
        }
    });
    let modalities = try_join_all(futs).await?;

    // Check `--min-valid` gate on the primary modality (or all modalities if multiple).
    if min_valid > 0.0 && !modalities.is_empty() {
        let primary = &modalities[0];
        let valid_px = primary.valid_mask.iter().filter(|&&v| v != 0).count();
        let frac = (valid_px as f64) / ((w * h).max(1) as f64);
        if frac < min_valid {
            return Ok(None);
        }
    }

    // Burn optional vector labels onto exact GeoBox.
    let label = if let Some(lbl) = loaded_labels {
        let (feats, src_crs, spec) = lbl.as_ref();
        Some(
            burn_labels_for_geobox(&gbox, feats, src_crs, spec).map_err(|e| {
                MlError::PatchFailed {
                    patch_id: patch.patch_id.clone(),
                    source: Box::new(e),
                }
            })?,
        )
    } else {
        None
    };

    Ok(Some(EvaluatedPatch {
        patch: patch.clone(),
        modalities,
        label,
    }))
}

async fn fetch_modality<S>(
    ctx: Arc<TilerContext<S>>,
    zarr_caches: Arc<ZarrCaches>,
    spec: &ModalitySpec,
    gbox: &GeoBox,
    patch_scenes: &[String],
    patch_timestamp: Option<&str>,
) -> Result<EvaluatedModality, MlError>
where
    S: CogBlockStore + ByteStore + ZarrByteStore + Clone + 'static,
{
    let buf = match spec.kind {
        ModalityKind::Zarr => {
            let mut zopts = ZarrOpenOpts::default_pinned();
            if let Some(ts) = patch_timestamp {
                zopts.sel.push(format!("time={ts}"));
            }
            let reader = ZarrReader::open(
                &ctx.store,
                &zarr_caches,
                cogzilla_tiler::GpuSlot::none(),
                None,
                &spec.uri,
                spec.variable.as_deref(),
                None,
                &zopts,
            )
            .await?;
            reader.read(gbox, &build_modality_read_opts(spec, true, false)?).await?
        }
        ModalityKind::Stac => {
            if spec
                .sar_filter
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty())
            {
                return Err(MlError::InvalidArgument(format!(
                    "modality '{}': sar_filter is not supported on STAC modalities (use cog or mosaic instead)",
                    spec.name
                )));
            }
            let item_uri = if !spec.uri.trim().is_empty() {
                spec.uri.as_str()
            } else if !patch_scenes.is_empty() {
                patch_scenes[0].as_str()
            } else {
                return Err(MlError::InvalidArgument(
                    "stac modality requires a non-empty uri or patch scene_ids".into(),
                ));
            };
            let reader = StacReader::open(
                ctx,
                item_uri,
                &spec.assets,
                spec.expression.as_deref(),
                spec.nodata,
            )
            .await?;
            reader.read(gbox, &build_modality_read_opts(spec, false, false)?).await?
        }
        ModalityKind::Mosaic => {
            let catalog = open_mosaic_catalog(&ctx.store, spec, gbox, patch_scenes).await?;
            let query = MosaicQuery {
                assets: spec.assets.clone(),
                ..MosaicQuery::default()
            };
            let reader = MosaicReader::new(ctx, catalog, query);
            reader.read(gbox, &build_modality_read_opts(spec, true, true)?).await?
        }
        ModalityKind::Cog => {
            let reader = CogReader::open(ctx, &spec.uri).await?;
            reader.read(gbox, &build_modality_read_opts(spec, true, true)?).await?
        }
    };
    raster_buffer_to_evaluated(&spec.name, &buf)
}

fn build_modality_read_opts(
    spec: &ModalitySpec,
    allow_expr: bool,
    allow_sar_filter: bool,
) -> Result<ReadOpts, MlError> {
    RenderOptions {
        bands: (!spec.bands.is_empty()).then(|| spec.bands.clone()),
        expression: allow_expr.then(|| spec.expression.clone()).flatten(),
        algorithm: allow_sar_filter.then(|| spec.sar_filter.clone()).flatten(),
        resample: Some(spec.resample.clone()),
        unscale: spec.unscale,
        nodata: spec.nodata,
        ..Default::default()
    }
    .into_read_opts()
    .map_err(|e| MlError::InvalidArgument(e.to_string()))
}

async fn open_mosaic_catalog<S: ByteStore>(
    store: &S,
    spec: &ModalitySpec,
    gbox: &GeoBox,
    patch_scenes: &[String],
) -> Result<Arc<dyn SceneCatalog>, MlError> {
    let uri = spec.uri.trim();
    if uri.is_empty() {
        if patch_scenes.is_empty() {
            return Err(MlError::InvalidArgument(
                "mosaic modality requires a non-empty uri or patch scene_ids".into(),
            ));
        }
        let bbox_3857 = wgs84_bbox_to_3857(gbox.bounds_wgs84());
        let entries: Vec<SceneEntry> = patch_scenes
            .iter()
            .map(|scene_uri| SceneEntry {
                uri: scene_uri.clone(),
                bbox_3857,
                priority: 0,
            })
            .collect();
        return Ok(Arc::new(InMemoryCatalog::new(entries)));
    }

    if is_geoparquet_catalog_uri(uri) {
        let catalog = GeoparquetCatalog::open(
            Arc::new(CogStore::new(16 * 1024 * 1024)),
            uri,
            GeoparquetOptions::default(),
        )
        .await?;
        return Ok(catalog);
    }

    let rr = store.get_range(uri, 0, 64 * 1024 * 1024).await?;
    let raw = String::from_utf8(rr.bytes.to_vec()).map_err(|e| {
        MlError::InvalidArgument(format!("mosaic catalog {uri:?} is not valid UTF-8: {e}"))
    })?;
    let catalog = load_catalog_json_str(&raw).map_err(|e| {
        MlError::InvalidArgument(format!("failed to parse mosaic catalog {uri:?}: {e}"))
    })?;
    Ok(catalog)
}

/// Resolve a SAR speckle filter name or alias using [`cogzilla_tiler::parse_speckle_algorithm`]
/// so default `window`, `looks`, and `to_db` parameters stay in lockstep with the server
/// and WASM crates.
pub fn parse_speckle_algo(s: &str) -> Result<SpeckleAlgorithm, MlError> {
    parse_speckle_algorithm(s, None, None, None)
        .map_err(|e| MlError::InvalidArgument(e.to_string()))
}

fn raster_buffer_to_evaluated(name: &str, buf: &RasterBuffer) -> Result<EvaluatedModality, MlError> {
    let w = buf.geobox.width as usize;
    let h = buf.geobox.height as usize;
    let pixels = w * h;
    let channels = buf.bands();
    let mut data_f32 = Vec::with_capacity(channels * pixels);
    for c in 0..channels {
        let plane = buf
            .band_to_f32(c)
            .ok_or_else(|| MlError::Raster(format!("failed to extract band {c} as f32")))?;
        data_f32.extend_from_slice(&plane);
    }
    let valid_mask = match &buf.mask {
        RasterMask::AllValid => vec![1u8; pixels],
        RasterMask::AlphaU8(v) => v.iter().map(|&b| u8::from(b != 0)).collect(),
    };
    let band_names: Vec<String> = buf.band_meta.iter().map(|b| b.name.clone()).collect();
    let nodata = buf.band_meta.first().and_then(|b| b.nodata);
    Ok(EvaluatedModality {
        name: name.to_string(),
        channels,
        width: w,
        height: h,
        data_f32,
        valid_mask,
        band_names,
        nodata,
    })
}

fn burn_labels_for_geobox(
    gbox: &GeoBox,
    features: &[ZoneFeature],
    source_crs: &CrsModel,
    spec: &LabelSpec,
) -> Result<BurnedLabels, MlError> {
    let mode_lc = spec.mode.trim().to_ascii_lowercase();
    let mode = match mode_lc.as_str() {
        "constant" | "binary" => BurnMode::Constant {
            fill_value: spec.fill_value,
            background: spec.background,
            all_touched: spec.all_touched,
        },
        "class_id" | "class" => {
            let attr = spec.attribute.as_deref().unwrap_or("class_id");
            BurnMode::ClassId {
                attribute: attr,
                class_map: spec.class_map.as_ref(),
                background: spec.background,
                all_touched: spec.all_touched,
                merge: BurnMerge::Last,
            }
        }
        "instance_id" | "instance" => BurnMode::InstanceId {
            all_touched: spec.all_touched,
            merge: BurnMerge::Last,
        },
        "fractional" | "exact_fractional" => {
            let usize_map = spec.class_map.as_ref().map(|m| {
                m.iter()
                    .filter_map(|(k, &v)| usize::try_from(v).ok().map(|u| (k.clone(), u)))
                    .collect()
            });
            // Burn with local map inside match branch
            return Ok(burn_zones_to_grid(
                &gbox.crs,
                gbox.affine,
                gbox.width,
                gbox.height,
                features,
                source_crs,
                BurnMode::ExactFractional {
                    attribute: spec.attribute.as_deref(),
                    num_classes: spec.num_classes.max(1),
                    class_map: usize_map.as_ref(),
                    max_bytes: None,
                },
            )?);
        }
        other => {
            return Err(MlError::InvalidArgument(format!(
                "unsupported label burn mode {other:?}"
            )));
        }
    };
    Ok(burn_zones_to_grid(
        &gbox.crs,
        gbox.affine,
        gbox.width,
        gbox.height,
        features,
        source_crs,
        mode,
    )?)
}

/// Encode an [`EvaluatedModality`] into 64-byte-aligned SafeTensors bytes (`"data"` + `"valid_mask"`).
pub fn encode_modality_safetensors(
    patch: &ManifestPatch,
    m: &EvaluatedModality,
) -> Result<Vec<u8>, MlError> {
    let mut meta = BTreeMap::new();
    meta.insert("crs".into(), format!("EPSG:{}", patch.epsg));
    meta.insert("affine".into(), serde_json::to_string(&patch.affine)?);
    meta.insert("band_names".into(), serde_json::to_string(&m.band_names)?);
    if let Some(nd) = m.nodata {
        meta.insert("nodata".into(), nd.to_string());
    }
    let f32_bytes = f32_slice_to_le_bytes(&m.data_f32);
    let data_shape = [m.channels, m.height, m.width];
    let mask_shape = [m.height, m.width];
    let encoded = encode_safetensors(
        &[
            TensorEntry {
                name: "data",
                dtype: SafeTensorDtype::F32,
                shape: &data_shape,
                data: &f32_bytes,
            },
            TensorEntry {
                name: "valid_mask",
                dtype: SafeTensorDtype::U8,
                shape: &mask_shape,
                data: &m.valid_mask,
            },
        ],
        &meta,
    )?;
    Ok(encoded)
}

/// Encode burned labels into 64-byte-aligned SafeTensors bytes (`"label"`).
pub fn encode_label_safetensors(
    patch: &ManifestPatch,
    lbl: &BurnedLabels,
) -> Result<Vec<u8>, MlError> {
    let mut meta = BTreeMap::new();
    meta.insert("crs".into(), format!("EPSG:{}", patch.epsg));
    meta.insert("affine".into(), serde_json::to_string(&patch.affine)?);
    let (dtype, shape, bytes): (SafeTensorDtype, Vec<usize>, Vec<u8>) = match lbl {
        BurnedLabels::I32 { data, width, height } => (
            SafeTensorDtype::I32,
            vec![*height as usize, *width as usize],
            i32_slice_to_le_bytes(data),
        ),
        BurnedLabels::U32 { data, width, height } => (
            SafeTensorDtype::U32,
            vec![*height as usize, *width as usize],
            u32_slice_to_le_bytes(data),
        ),
        BurnedLabels::FractionalF32 { data, classes, width, height } => (
            SafeTensorDtype::F32,
            vec![*classes, *height as usize, *width as usize],
            f32_slice_to_le_bytes(data),
        ),
    };
    Ok(encode_safetensors(
        &[TensorEntry {
            name: "label",
            dtype,
            shape: &shape,
            data: &bytes,
        }],
        &meta,
    )?)
}

/// Build the JSON sidecar metadata payload for a patch.
pub fn patch_sidecar_json(ep: &EvaluatedPatch) -> Result<Vec<u8>, MlError> {
    let mods: Vec<serde_json::Value> = ep
        .modalities
        .iter()
        .map(|m| {
            json!({
                "name": m.name,
                "channels": m.channels,
                "width": m.width,
                "height": m.height,
                "band_names": m.band_names,
                "nodata": m.nodata,
            })
        })
        .collect();
    let val = json!({
        "patch_id": ep.patch.patch_id,
        "epsg": ep.patch.epsg,
        "affine": ep.patch.affine,
        "width": ep.patch.width,
        "height": ep.patch.height,
        "bbox": ep.patch.bbox,
        "scene_ids": ep.patch.scene_ids,
        "timestamp": ep.patch.timestamp,
        "modalities": mods,
        "has_label": ep.label.is_some(),
    });
    Ok(serde_json::to_vec_pretty(&val)?)
}

/// Validate that a `patch_id` (or modality name) is a safe single filename component
/// that cannot traverse outside the output directory.
pub fn validate_patch_id(patch_id: &str) -> Result<(), MlError> {
    validate_filename_component("patch_id", patch_id)
}

fn validate_filename_component(field: &str, value: &str) -> Result<(), MlError> {
    if value.is_empty()
        || value == "."
        || value.contains("..")
        || value.contains('/')
        || value.contains('\\')
        || value.contains('\0')
    {
        return Err(MlError::InvalidArgument(format!(
            "invalid {field} {value:?}: must be a non-empty single filename component without '..', '/', '\\', or NUL"
        )));
    }
    Ok(())
}

/// Write a single [`EvaluatedPatch`] into a [`TarWriter`] as WebDataset entries.
pub fn write_patch_to_tar<W: Write>(
    tw: &mut TarWriter<W>,
    ep: &EvaluatedPatch,
) -> Result<(), MlError> {
    let pid = &ep.patch.patch_id;
    validate_patch_id(pid)?;
    for m in &ep.modalities {
        validate_filename_component("modality name", &m.name)?;
        let st = encode_modality_safetensors(&ep.patch, m)?;
        let entry_name = format!("{pid}.{}.safetensors", m.name);
        tw.write_entry(&entry_name, &st)?;
    }
    if let Some(ref lbl) = ep.label {
        let st = encode_label_safetensors(&ep.patch, lbl)?;
        let entry_name = format!("{pid}.mask.safetensors");
        tw.write_entry(&entry_name, &st)?;
    }
    let meta = patch_sidecar_json(ep)?;
    tw.write_entry(&format!("{pid}.json"), &meta)?;
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct ResumeFingerprint {
    version: u32,
    format: String,
    shard_size: usize,
    min_valid_bits: u64,
    seed: u64,
    shuffle: bool,
    shard: Option<String>,
    recipe_hash: String,
    manifest_patch_count: usize,
    manifest_hash: String,
}

fn fnv1a_64_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn hash_canonical_json_value(val: &serde_json::Value, hash: &mut u64) {
    match val {
        serde_json::Value::Null => *hash = fnv1a_64_update(*hash, b"null;"),
        serde_json::Value::Bool(b) => {
            *hash = fnv1a_64_update(*hash, if *b { b"true;" } else { b"false;" });
        }
        serde_json::Value::Number(n) => {
            *hash = fnv1a_64_update(*hash, n.to_string().as_bytes());
            *hash = fnv1a_64_update(*hash, b";");
        }
        serde_json::Value::String(s) => {
            *hash = fnv1a_64_update(*hash, &(s.len() as u64).to_le_bytes());
            *hash = fnv1a_64_update(*hash, s.as_bytes());
            *hash = fnv1a_64_update(*hash, b";");
        }
        serde_json::Value::Array(arr) => {
            *hash = fnv1a_64_update(*hash, b"[");
            for item in arr {
                hash_canonical_json_value(item, hash);
            }
            *hash = fnv1a_64_update(*hash, b"]");
        }
        serde_json::Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            *hash = fnv1a_64_update(*hash, b"{");
            for k in keys {
                *hash = fnv1a_64_update(*hash, &(k.len() as u64).to_le_bytes());
                *hash = fnv1a_64_update(*hash, k.as_bytes());
                *hash = fnv1a_64_update(*hash, b":");
                hash_canonical_json_value(&map[k], hash);
            }
            *hash = fnv1a_64_update(*hash, b"}");
        }
    }
}

fn build_resume_fingerprint(
    ordered: &[ManifestPatch],
    cfg: &ChipConfig,
) -> Result<ResumeFingerprint, MlError> {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    let recipe_val = serde_json::to_value(&cfg.recipe)?;
    let mut recipe_h = FNV_OFFSET;
    hash_canonical_json_value(&recipe_val, &mut recipe_h);

    let mut manifest_h = FNV_OFFSET;
    for p in ordered {
        manifest_h = fnv1a_64_update(manifest_h, &(p.patch_id.len() as u64).to_le_bytes());
        manifest_h = fnv1a_64_update(manifest_h, p.patch_id.as_bytes());
        manifest_h = fnv1a_64_update(manifest_h, &p.epsg.to_le_bytes());
        manifest_h = fnv1a_64_update(manifest_h, &p.width.to_le_bytes());
        manifest_h = fnv1a_64_update(manifest_h, &p.height.to_le_bytes());
        for a in p.affine {
            manifest_h = fnv1a_64_update(manifest_h, &a.to_bits().to_le_bytes());
        }
        for s in &p.scene_ids {
            manifest_h = fnv1a_64_update(manifest_h, &(s.len() as u64).to_le_bytes());
            manifest_h = fnv1a_64_update(manifest_h, s.as_bytes());
        }
        if let Some(ref ts) = p.timestamp {
            manifest_h = fnv1a_64_update(manifest_h, ts.as_bytes());
        }
        manifest_h = fnv1a_64_update(manifest_h, b"\n");
    }

    Ok(ResumeFingerprint {
        version: 1,
        format: cfg.format.as_str().to_string(),
        shard_size: cfg.shard_size.max(1),
        min_valid_bits: cfg.min_valid.to_bits(),
        seed: cfg.seed,
        shuffle: cfg.shuffle,
        shard: cfg.shard.clone(),
        recipe_hash: format!("{recipe_h:016x}"),
        manifest_patch_count: ordered.len(),
        manifest_hash: format!("{manifest_h:016x}"),
    })
}

#[derive(Serialize, Deserialize)]
enum ResumeState {
    Replacing,
    // Keep existing fingerprint sidecars readable in both directions.
    #[serde(untagged)]
    Resumable(ResumeFingerprint),
}

impl ResumeState {
    fn write(&self, path: &Path) -> Result<(), MlError> {
        write_atomic(path, &serde_json::to_vec_pretty(self)?)
    }
}

/// A replacement publishes its new fingerprint only after all old completion markers
/// for the current run have been superseded.
fn prepare_resume_state(
    ordered: &[ManifestPatch],
    cfg: &ChipConfig,
    fp_path: &Path,
) -> Result<Option<ResumeFingerprint>, MlError> {
    let current = build_resume_fingerprint(ordered, cfg)?;
    if cfg.resume && fp_path.try_exists()? {
        let raw = std::fs::read_to_string(fp_path)?;
        let state: ResumeState = serde_json::from_str(&raw).map_err(|e| {
            MlError::InvalidArgument(format!(
                "corrupt resume fingerprint {}: {e}",
                fp_path.display()
            ))
        })?;
        let ResumeState::Resumable(existing) = state else {
            return Ok(Some(current));
        };
        let mut diffs = Vec::new();
        if existing.format != current.format {
            diffs.push(format!(
                "format changed ({} -> {})",
                existing.format, current.format
            ));
        }
        if existing.shard_size != current.shard_size {
            diffs.push(format!(
                "shard_size changed ({} -> {})",
                existing.shard_size, current.shard_size
            ));
        }
        if existing.recipe_hash != current.recipe_hash {
            diffs.push("recipe changed".to_string());
        }
        if existing.min_valid_bits != current.min_valid_bits {
            diffs.push(format!(
                "min_valid changed ({} -> {})",
                f64::from_bits(existing.min_valid_bits),
                f64::from_bits(current.min_valid_bits)
            ));
        }
        if existing.seed != current.seed {
            diffs.push(format!("seed changed ({} -> {})", existing.seed, current.seed));
        }
        if existing.shuffle != current.shuffle {
            diffs.push(format!(
                "shuffle changed ({} -> {})",
                existing.shuffle, current.shuffle
            ));
        }
        if existing.shard != current.shard {
            diffs.push(format!(
                "shard changed ({:?} -> {:?})",
                existing.shard, current.shard
            ));
        }
        if existing.manifest_patch_count != current.manifest_patch_count
            || existing.manifest_hash != current.manifest_hash
        {
            diffs.push(format!(
                "manifest changed ({} -> {} patches)",
                existing.manifest_patch_count, current.manifest_patch_count
            ));
        }
        if !diffs.is_empty() {
            return Err(MlError::InvalidArgument(format!(
                "cannot --resume in {}: input configuration changed since existing outputs were written ({}); use a fresh --out directory or remove {} to override",
                cfg.out_dir.display(),
                diffs.join(", "),
                RESUME_FINGERPRINT_FILE
            )));
        }
    } else if !cfg.resume && std::fs::read_dir(&cfg.out_dir)?.next().transpose()?.is_some() {
        ResumeState::Replacing.write(fp_path)?;
        return Ok(Some(current));
    } else {
        ResumeState::Resumable(current).write(fp_path)?;
    }

    Ok(None)
}

struct ChipRuntime<S: CogBlockStore> {
    ctx: Arc<TilerContext<S>>,
    zarr_caches: Arc<ZarrCaches>,
    loaded_labels: Option<LoadedLabels>,
    recipe: Arc<DatasetRecipe>,
    min_valid: f64,
}

impl<S: CogBlockStore + ByteStore + ZarrByteStore + Clone + 'static> ChipRuntime<S> {
    async fn prepare(
        store: S,
        patches: &[ManifestPatch],
        cfg: &ChipConfig,
    ) -> Result<(Self, Vec<ManifestPatch>), MlError> {
        for m in &cfg.recipe.modalities {
            validate_filename_component("modality name", &m.name)?;
        }
        let ordered =
            select_and_order_patches(patches, cfg.seed, cfg.shuffle, cfg.shard.as_deref())?;
        for p in &ordered {
            validate_patch_id(&p.patch_id)?;
        }
        let rt = Self {
            ctx: Arc::new(TilerContext::new(store.clone(), 64 * 1024 * 1024)),
            zarr_caches: Arc::new(ZarrCaches::default()),
            loaded_labels: preload_labels(store, &cfg.recipe).await?,
            recipe: Arc::new(cfg.recipe.clone()),
            min_valid: cfg.min_valid,
        };
        Ok((rt, ordered))
    }

    fn eval_stream(
        &self,
        patches: Vec<ManifestPatch>,
        buffered: usize,
    ) -> impl futures_util::Stream<Item = (String, Result<Option<EvaluatedPatch>, MlError>)> {
        let ctx_s = self.ctx.clone();
        let zc_s = self.zarr_caches.clone();
        let rec_s = self.recipe.clone();
        let lbl_s = self.loaded_labels.clone();
        let min_valid = self.min_valid;
        stream::iter(patches.into_iter().map(move |patch| {
            let ctx_c = ctx_s.clone();
            let zc = zc_s.clone();
            let rec_c = rec_s.clone();
            let lbl_c = lbl_s.clone();
            let pid = patch.patch_id.clone();
            async move {
                let res =
                    evaluate_patch(ctx_c, zc, &patch, &rec_c, lbl_c.as_ref(), min_valid).await;
                (pid, res)
            }
        }))
        .buffered(buffered)
    }
}

fn handle_patch_error(
    summary: &mut ChipSummary,
    continue_on_error: bool,
    patch_id: String,
    err: MlError,
) -> Result<(), MlError> {
    if continue_on_error {
        tracing::warn!(patch_id = %patch_id, error = %err, "skipping failed patch");
        summary.patches_failed += 1;
        summary.failed_patches.push(FailedPatch {
            patch_id,
            error: err.to_string(),
        });
        Ok(())
    } else {
        Err(err)
    }
}

/// Execute `cogzilla-ml chip` writing sharded WebDataset `.tar` archives or per-patch
/// `.safetensors` / `.tif` files with atomic `--resume` checkpointing.
pub async fn run_chip_with_store<S>(
    store: S,
    patches: &[ManifestPatch],
    cfg: &ChipConfig,
) -> Result<ChipSummary, MlError>
where
    S: CogBlockStore + ByteStore + ZarrByteStore + Clone + 'static,
{
    let (rt, ordered) = ChipRuntime::prepare(store, patches, cfg).await?;
    if !matches!(cfg.format, ChipFormat::WebDatasetTar)
        && let Some(p) = ordered
            .iter()
            .find(|p| format!("{}.json", p.patch_id).eq_ignore_ascii_case(RESUME_FINGERPRINT_FILE))
    {
        return Err(MlError::InvalidArgument(format!(
            "patch metadata {}.json conflicts with the resume sidecar",
            p.patch_id
        )));
    }
    std::fs::create_dir_all(&cfg.out_dir)?;
    let fp_path = cfg.out_dir.join(RESUME_FINGERPRINT_FILE);
    let replacement = prepare_resume_state(&ordered, cfg, &fp_path)?;
    let resume = cfg.resume && replacement.is_none();

    let concurrency = cfg.concurrency.max(1);
    let mut summary = ChipSummary::default();

    match cfg.format {
        ChipFormat::WebDatasetTar => {
            let shard_size = cfg.shard_size.max(1);
            let modality_names: Vec<&str> = cfg
                .recipe
                .modalities
                .iter()
                .map(|m| m.name.as_str())
                .collect();
            let expect_label = cfg.recipe.labels.is_some();

            for (shard_idx, chunk) in ordered.chunks(shard_size).enumerate() {
                let final_path = cfg.out_dir.join(format!("shard-{shard_idx:05}.tar"));
                let incomplete_path = incomplete_shard_path(&final_path);

                if resume && final_path.exists() && !incomplete_path.exists() {
                    summary.patches_skipped_resume += chunk.len();
                    continue;
                }

                let mut kept_entries: Vec<(String, Vec<u8>)> = Vec::new();
                let mut existing_entries_len = 0usize;
                let mut kept_emitted_ids: Vec<String> = Vec::new();
                let mut kept_skipped_valid_ids: Vec<String> = Vec::new();

                let pending: Vec<ManifestPatch> = if resume && incomplete_path.exists() {
                    let raw_state = std::fs::read_to_string(&incomplete_path)?;
                    let state: IncompleteShardState =
                        serde_json::from_str(&raw_state).map_err(|e| {
                            MlError::InvalidArgument(format!(
                                "corrupt incomplete shard marker {}: {e}",
                                incomplete_path.display()
                            ))
                        })?;

                    let existing_entries: Vec<(String, Vec<u8>)> = if final_path.exists() {
                        let raw_tar = std::fs::read(&final_path)?;
                        parse_tar_entries(&raw_tar)?
                    } else {
                        Vec::new()
                    };
                    existing_entries_len = existing_entries.len();
                    let existing_names: HashSet<&str> =
                        existing_entries.iter().map(|(n, _)| n.as_str()).collect();

                    let recorded_emitted: HashSet<&str> =
                        state.emitted_patch_ids.iter().map(String::as_str).collect();
                    let recorded_skipped_valid: HashSet<&str> = state
                        .skipped_valid_patch_ids
                        .iter()
                        .map(String::as_str)
                        .collect();

                    let mut allowed_entry_names: HashSet<String> = HashSet::new();
                    let mut to_retry = Vec::new();

                    for patch in chunk {
                        let pid = patch.patch_id.as_str();
                        if recorded_emitted.contains(pid) {
                            let json_name = format!("{pid}.json");
                            let has_all_modalities = modality_names.iter().all(|m| {
                                existing_names.contains(format!("{pid}.{m}.safetensors").as_str())
                            });
                            let has_label = !expect_label
                                || existing_names
                                    .contains(format!("{pid}.mask.safetensors").as_str());
                            if existing_names.contains(json_name.as_str())
                                && has_all_modalities
                                && has_label
                            {
                                kept_emitted_ids.push(patch.patch_id.clone());
                                allowed_entry_names.insert(json_name);
                                for m in &modality_names {
                                    allowed_entry_names.insert(format!("{pid}.{m}.safetensors"));
                                }
                                if expect_label {
                                    allowed_entry_names.insert(format!("{pid}.mask.safetensors"));
                                }
                                summary.patches_skipped_resume += 1;
                                continue;
                            }
                        } else if recorded_skipped_valid.contains(pid) {
                            kept_skipped_valid_ids.push(patch.patch_id.clone());
                            summary.patches_skipped_resume += 1;
                            continue;
                        }
                        to_retry.push(patch.clone());
                    }

                    let mut seen_entry_names: HashSet<String> = HashSet::new();
                    for (name, data) in existing_entries {
                        if allowed_entry_names.contains(&name)
                            && seen_entry_names.insert(name.clone())
                        {
                            kept_entries.push((name, data));
                        }
                    }

                    to_retry
                } else {
                    chunk.to_vec()
                };

                struct PartFileGuard {
                    path: std::path::PathBuf,
                    committed: bool,
                }
                impl Drop for PartFileGuard {
                    fn drop(&mut self) {
                        if !self.committed {
                            let _ = std::fs::remove_file(&self.path);
                        }
                    }
                }
                static PART_SEQ: std::sync::atomic::AtomicU64 =
                    std::sync::atomic::AtomicU64::new(1);
                // Arm `PartFileGuard` ONLY *after* exclusive `create_new` succeeds so an
                // `AlreadyExists` error can never unlink a pre-existing file (#1667).
                let (file, part_path) = {
                    let mut attempts = 0u32;
                    loop {
                        let part_seq =
                            PART_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let cand = cfg.out_dir.join(format!(
                            "shard-{shard_idx:05}.tar.part.{}.{part_seq}",
                            std::process::id()
                        ));
                        match std::fs::OpenOptions::new()
                            .write(true)
                            .create_new(true)
                            .open(&cand)
                        {
                            Ok(f) => break (f, cand),
                            Err(e)
                                if e.kind() == std::io::ErrorKind::AlreadyExists
                                    && attempts < 8 =>
                            {
                                attempts += 1;
                            }
                            Err(e) => return Err(e.into()),
                        }
                    }
                };
                // Declare `part_guard` BEFORE `tw` so Rust closes/drops `tw` before `PartFileGuard::drop`
                // unlinks `part_path` on async cancellation or error (#1667).
                let mut part_guard = PartFileGuard {
                    path: part_path.clone(),
                    committed: false,
                };
                let mut tw = TarWriter::new(std::io::BufWriter::new(file));
                for (name, data) in &kept_entries {
                    tw.write_entry(name, data)?;
                }
                let mut emitted_ids = kept_emitted_ids;
                let mut skipped_valid_ids = kept_skipped_valid_ids;
                let mut failed_ids: Vec<String> = Vec::new();
                let mut newly_emitted_in_shard = 0usize;

                let mut st = rt.eval_stream(pending, concurrency);

                while let Some((patch_id, res)) = st.next().await {
                    summary.patches_processed += 1;
                    match res {
                        Ok(Some(ep)) => {
                            write_patch_to_tar(&mut tw, &ep)?;
                            emitted_ids.push(patch_id);
                            newly_emitted_in_shard += 1;
                            summary.patches_emitted += 1;
                        }
                        Ok(None) => {
                            skipped_valid_ids.push(patch_id);
                            summary.patches_skipped_valid += 1;
                        }
                        Err(e) => {
                            handle_patch_error(
                                &mut summary,
                                cfg.continue_on_error,
                                patch_id.clone(),
                                e,
                            )?;
                            failed_ids.push(patch_id);
                        }
                    }
                }

                let need_write = !emitted_ids.is_empty()
                    && (newly_emitted_in_shard > 0
                        || !final_path.exists()
                        || kept_entries.len() != existing_entries_len);
                let has_failures = !failed_ids.is_empty();
                // Publish incomplete state *before* exposing a partial tar so `--resume` can
                // never treat a partial shard as complete if writing the marker fails (#1667).
                if has_failures {
                    let state = IncompleteShardState {
                        version: 1,
                        emitted_patch_ids: emitted_ids,
                        skipped_valid_patch_ids: skipped_valid_ids,
                        failed_patch_ids: failed_ids,
                    };
                    let bytes = serde_json::to_vec_pretty(&state)?;
                    write_atomic(&incomplete_path, &bytes)?;
                }
                if need_write {
                    tw.finish()?;
                    std::fs::rename(&part_path, &final_path)?;
                    part_guard.committed = true;
                    summary.shards_written += 1;
                } else {
                    drop(tw);
                    if replacement.is_some() && final_path.try_exists()? {
                        std::fs::remove_file(&final_path)?;
                    }
                }
                if !has_failures && incomplete_path.exists() {
                    std::fs::remove_file(&incomplete_path)?;
                }
            }
        }
        ChipFormat::SafeTensorsDir | ChipFormat::GeoTiffDir => {
            let ext = match cfg.format {
                ChipFormat::SafeTensorsDir => "safetensors",
                ChipFormat::GeoTiffDir => "tif",
                ChipFormat::WebDatasetTar => unreachable!(),
            };
            let mut todo = Vec::new();
            for p in &ordered {
                let data_path = cfg.out_dir.join(format!("{}.{ext}", p.patch_id));
                let json_path = cfg.out_dir.join(format!("{}.json", p.patch_id));
                if resume && data_path.exists() && json_path.exists() {
                    summary.patches_skipped_resume += 1;
                    continue;
                }
                todo.push(p.clone());
            }

            // Stream directory outputs incrementally so peak RAM stays O(concurrency) instead of
            // buffering every pending patch in memory.
            let mut st = rt.eval_stream(todo, concurrency);

            while let Some((patch_id, res)) = st.next().await {
                summary.patches_processed += 1;
                if replacement.is_some() && !matches!(res, Ok(Some(_))) {
                    let marker = cfg.out_dir.join(format!("{patch_id}.json"));
                    if marker.try_exists()? {
                        std::fs::remove_file(marker)?;
                    }
                }
                match res {
                    Ok(Some(ep)) => {
                        write_dir_patch(&cfg.out_dir, &ep, cfg.format)?;
                        summary.patches_emitted += 1;
                    }
                    Ok(None) => {
                        summary.patches_skipped_valid += 1;
                    }
                    Err(e) => {
                        handle_patch_error(&mut summary, cfg.continue_on_error, patch_id, e)?;
                    }
                }
            }
        }
    }

    if let Some(current) = replacement {
        ResumeState::Resumable(current).write(&fp_path)?;
    }
    Ok(summary)
}

fn encode_modality_geotiff(
    patch: &ManifestPatch,
    m: &EvaluatedModality,
) -> Result<bytes::Bytes, MlError> {
    let pixels = m.valid_mask.len();
    if (m.width, m.height) != (patch.width as usize, patch.height as usize)
        || pixels == 0
        || Some(pixels) != m.width.checked_mul(m.height)
        || m.channels == 0
        || pixels.checked_mul(m.channels) != Some(m.data_f32.len())
    {
        return Err(MlError::InvalidArgument(format!("invalid modality shape for {:?}", m.name)));
    }
    let mask = m.nodata.is_none() && m.valid_mask.contains(&0);
    let nodata = m.nodata.map(|v| f64::from(v as f32).to_string());
    // A chunky uncompressed TIFF lets the internal-mask encoder read directly
    // from a single strip, with the final plane supplying pixel validity.
    let options = if mask { Default::default() } else { chip_tiff_options() };
    let encoded = encode_chip_geotiff(
        patch,
        GeoTiffSample::F32,
        m.channels + usize::from(mask),
        nodata.as_deref(),
        GeoTiffLayout::Chunky,
        options,
        |dst| {
            for (i, &valid) in m.valid_mask.iter().enumerate() {
                for c in 0..m.channels {
                    let value = m.data_f32[c * pixels + i];
                    let value = match m.nodata {
                        Some(nd) if valid == 0 || value.is_nan() => nd as f32,
                        _ => value,
                    };
                    dst.put_f32_le(value);
                }
                if mask {
                    dst.put_f32_le(f32::from(valid != 0));
                }
            }
        },
    )?;
    if mask {
        retype_f32_geotiff_with_options(
            &encoded,
            SampleType::Float32,
            true,
            Some(f64::NAN),
            |v| v,
            chip_tiff_options(),
        )
        .ok_or_else(|| MlError::Raster("failed to encode chip validity mask".into()))
    } else {
        Ok(encoded)
    }
}

fn encode_label_geotiff(
    patch: &ManifestPatch,
    lbl: &BurnedLabels,
) -> Result<bytes::Bytes, MlError> {
    let (sample, bands, width, height, raw_bytes) = match lbl {
        BurnedLabels::I32 { data, width, height } => {
            (GeoTiffSample::I32, 1, *width, *height, i32_slice_to_le_bytes(data))
        }
        BurnedLabels::U32 { data, width, height } => {
            (GeoTiffSample::U32, 1, *width, *height, u32_slice_to_le_bytes(data))
        }
        BurnedLabels::FractionalF32 { data, classes, width, height } => {
            (GeoTiffSample::F32, *classes, *width, *height, f32_slice_to_le_bytes(data))
        }
    };

    if (width, height) != (patch.width, patch.height) {
        return Err(MlError::InvalidArgument("label dimensions differ from patch".into()));
    }
    encode_chip_geotiff(patch, sample, bands, None, GeoTiffLayout::Planar, chip_tiff_options(), |dst| {
        dst.extend_from_slice(&raw_bytes)
    })
}

fn chip_tiff_options() -> GeoTiffWriteOptions {
    GeoTiffWriteOptions {
        compression: cogzilla_tiler::Compression::Deflate,
        tile_size: Some(256),
        ..Default::default()
    }
}

fn encode_chip_geotiff(
    patch: &ManifestPatch,
    sample: GeoTiffSample,
    bands: usize,
    nodata: Option<&str>,
    layout: GeoTiffLayout,
    options: GeoTiffWriteOptions,
    write_pixels: impl FnOnce(&mut bytes::BytesMut),
) -> Result<bytes::Bytes, MlError> {
    let bands = u16::try_from(bands)
        .map_err(|_| MlError::InvalidArgument(format!("band count {bands} exceeds GeoTIFF u16 limit")))?;
    let spec = GeoTiffSpec {
        width: patch.width,
        height: patch.height,
        bands,
        sample,
        sample_format_tag: true,
        layout,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &vec![0; usize::from(bands.saturating_sub(1))],
        nodata,
        bbox: patch.native_bounds(),
        epsg: patch.epsg,
    };
    try_write_geotiff_affine_with_options(&spec, patch.affine, options, write_pixels)
        .map_err(|e| MlError::Raster(format!("failed to encode chip GeoTIFF: {e}")))
}

fn write_dir_patch(out_dir: &Path, ep: &EvaluatedPatch, format: ChipFormat) -> Result<(), MlError> {
    let pid = &ep.patch.patch_id;
    validate_patch_id(pid)?;
    type ModEncoder = fn(&ManifestPatch, &EvaluatedModality) -> Result<bytes::Bytes, MlError>;
    type LblEncoder = fn(&ManifestPatch, &BurnedLabels) -> Result<bytes::Bytes, MlError>;
    let (ext, encode_mod, encode_lbl): (&str, ModEncoder, LblEncoder) = match format {
        ChipFormat::SafeTensorsDir => (
            "safetensors",
            |p, m| encode_modality_safetensors(p, m).map(bytes::Bytes::from),
            |p, l| encode_label_safetensors(p, l).map(bytes::Bytes::from),
        ),
        ChipFormat::GeoTiffDir => ("tif", encode_modality_geotiff, encode_label_geotiff),
        ChipFormat::WebDatasetTar => unreachable!(),
    };
    if let Some(primary) = ep.modalities.first() {
        write_atomic(&out_dir.join(format!("{pid}.{ext}")), &encode_mod(&ep.patch, primary)?)?;
    }
    for extra in ep.modalities.iter().skip(1) {
        validate_filename_component("modality name", &extra.name)?;
        write_atomic(
            &out_dir.join(format!("{pid}.{}.{ext}", extra.name)),
            &encode_mod(&ep.patch, extra)?,
        )?;
    }
    if let Some(ref lbl) = ep.label {
        write_atomic(&out_dir.join(format!("{pid}.mask.{ext}")), &encode_lbl(&ep.patch, lbl)?)?;
    }
    let meta = patch_sidecar_json(ep)?;
    write_atomic(&out_dir.join(format!("{pid}.json")), &meta)?;
    Ok(())
}

/// Stream deterministic WebDataset `.tar` records directly to `writer` (e.g. `BufWriter<StdoutLock>`)
/// with bounded async prefetch and DDP `--shard` support.
pub async fn run_pipe_with_store<S, W>(
    store: S,
    patches: &[ManifestPatch],
    cfg: &ChipConfig,
    writer: W,
) -> Result<ChipSummary, MlError>
where
    S: CogBlockStore + ByteStore + ZarrByteStore + Clone + 'static,
    W: Write,
{
    let (rt, ordered) = ChipRuntime::prepare(store, patches, cfg).await?;
    let prefetch = cfg.prefetch.max(1).min(cfg.concurrency.max(1) * 4);

    let mut tw = TarWriter::new(writer);
    let mut summary = ChipSummary::default();

    // Bounded ordered lookahead stream preserves deterministic patch order while overlapping fetches.
    let mut st = rt.eval_stream(ordered, prefetch);

    while let Some((_patch_id, res)) = st.next().await {
        summary.patches_processed += 1;
        match res? {
            Some(ep) => {
                write_patch_to_tar(&mut tw, &ep)?;
                tw.flush()?;
                summary.patches_emitted += 1;
            }
            None => {
                summary.patches_skipped_valid += 1;
            }
        }
    }

    tw.finish()?;
    Ok(summary)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_patch_id_rejects_traversal_and_unsafe_characters() {
        assert!(validate_patch_id("patch_000001").is_ok());
        assert!(validate_patch_id("tile-1.a").is_ok());
        for bad in [
            "",
            ".",
            "..",
            "../escape",
            "a/../b",
            "sub/patch",
            "sub\\patch",
            "bad\0id",
        ] {
            let err = validate_patch_id(bad).unwrap_err();
            assert!(
                matches!(err, MlError::InvalidArgument(_)),
                "expected InvalidArgument for {bad:?}, got {err:?}"
            );
        }
    }

    fn dummy_patch(id: &str) -> ManifestPatch {
        ManifestPatch {
            patch_id: id.into(),
            epsg: 32610,
            affine: [10.0, 0.0, 500_000.0, 0.0, -10.0, 4_200_000.0],
            width: 4,
            height: 4,
            bbox: [-122.5, 37.7, -122.4, 37.8],
            scene_ids: vec!["scene-0".into()],
            timestamp: Some("2024-06-01T00:00:00Z".into()),
        }
    }

    fn dummy_modality(name: &str, channels: usize, w: usize, h: usize) -> EvaluatedModality {
        let pixels = w * h;
        let data_f32: Vec<f32> = (0..(channels * pixels)).map(|i| i as f32 * 0.5).collect();
        let mut valid_mask = vec![1u8; pixels];
        if !valid_mask.is_empty() {
            valid_mask[0] = 0;
        }
        EvaluatedModality {
            name: name.into(),
            channels,
            width: w,
            height: h,
            data_f32,
            valid_mask,
            band_names: (1..=channels).map(|c| format!("B{c}")).collect(),
            nodata: Some(-9999.0),
        }
    }

    #[test]
    fn select_and_order_patches_shuffle_determinism_and_ddp_sharding() {
        let patches: Vec<ManifestPatch> = (0..12).map(|i| dummy_patch(&format!("p_{i:02}"))).collect();

        // Unshuffled preserves order.
        let unshuffled = select_and_order_patches(&patches, 42, false, None).unwrap();
        assert_eq!(unshuffled, patches);

        // Shuffled is deterministic for same seed and differs from unshuffled.
        let shuf_a = select_and_order_patches(&patches, 42, true, None).unwrap();
        let shuf_b = select_and_order_patches(&patches, 42, true, None).unwrap();
        assert_eq!(shuf_a, shuf_b);
        assert_ne!(shuf_a, patches);

        // DDP shards 0/3, 1/3, 2/3 partition all 12 patches disjointly.
        let mut seen = HashSet::new();
        for rank in 0..3 {
            let shard =
                select_and_order_patches(&patches, 42, true, Some(&format!("{rank}/3"))).unwrap();
            assert_eq!(shard.len(), 4);
            for p in shard {
                assert!(seen.insert(p.patch_id));
            }
        }
        assert_eq!(seen.len(), 12);

        // Invalid shard spec returns InvalidArgument.
        assert!(select_and_order_patches(&patches, 42, false, Some("3/3")).is_err());
    }

    #[test]
    fn encode_modality_and_label_safetensors_roundtrip_all_variants() {
        use crate::tensor::decode_safetensors;

        let patch = dummy_patch("patch_000001");
        let modality = dummy_modality("rgb", 2, 4, 4);

        let st_bytes = encode_modality_safetensors(&patch, &modality).unwrap();
        let hdr_len = u64::from_le_bytes(st_bytes[0..8].try_into().unwrap()) as usize;
        assert_eq!((8 + hdr_len) % 64, 0);

        let decoded = decode_safetensors(&st_bytes).unwrap();
        assert_eq!(decoded.metadata["crs"], "EPSG:32610");
        assert_eq!(decoded.metadata["nodata"], "-9999");
        assert_eq!(decoded.tensors["data"].0, SafeTensorDtype::F32);
        assert_eq!(decoded.tensors["data"].1, vec![2, 4, 4]);
        assert_eq!(decoded.tensors["valid_mask"].0, SafeTensorDtype::U8);
        assert_eq!(decoded.tensors["valid_mask"].1, vec![4, 4]);
        assert_eq!(decoded.tensors["valid_mask"].2, modality.valid_mask.as_slice());

        // I32, U32, and FractionalF32 label variants.
        let lbl_i32 = BurnedLabels::I32 {
            data: vec![0, 1, 2, 3],
            width: 2,
            height: 2,
        };
        let enc_i32 = encode_label_safetensors(&patch, &lbl_i32).unwrap();
        let dec_i32 = decode_safetensors(&enc_i32).unwrap();
        assert_eq!(dec_i32.tensors["label"].0, SafeTensorDtype::I32);
        assert_eq!(dec_i32.tensors["label"].1, vec![2, 2]);

        let lbl_u32 = BurnedLabels::U32 {
            data: vec![10, 20, 30, 40],
            width: 2,
            height: 2,
        };
        let enc_u32 = encode_label_safetensors(&patch, &lbl_u32).unwrap();
        let dec_u32 = decode_safetensors(&enc_u32).unwrap();
        assert_eq!(dec_u32.tensors["label"].0, SafeTensorDtype::U32);
        assert_eq!(dec_u32.tensors["label"].1, vec![2, 2]);

        let lbl_frac = BurnedLabels::FractionalF32 {
            data: vec![0.25; 3 * 2 * 2],
            classes: 3,
            width: 2,
            height: 2,
        };
        let enc_frac = encode_label_safetensors(&patch, &lbl_frac).unwrap();
        let dec_frac = decode_safetensors(&enc_frac).unwrap();
        assert_eq!(dec_frac.tensors["label"].0, SafeTensorDtype::F32);
        assert_eq!(dec_frac.tensors["label"].1, vec![3, 2, 2]);
    }

    #[test]
    fn write_patch_to_tar_and_sidecar_json_roundtrip_and_safety() {
        let ep = EvaluatedPatch {
            patch: dummy_patch("patch_000007"),
            modalities: vec![dummy_modality("image", 2, 4, 4), dummy_modality("dem", 1, 4, 4)],
            label: Some(BurnedLabels::I32 {
                data: vec![1; 16],
                width: 4,
                height: 4,
            }),
        };

        let mut tar_buf = Vec::new();
        {
            let mut tw = TarWriter::new(&mut tar_buf);
            write_patch_to_tar(&mut tw, &ep).unwrap();
            tw.finish().unwrap();
        }
        let entries = parse_tar_entries(&tar_buf).unwrap();
        let names: Vec<&str> = entries.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "patch_000007.image.safetensors",
                "patch_000007.dem.safetensors",
                "patch_000007.mask.safetensors",
                "patch_000007.json",
            ]
        );
        let sidecar: serde_json::Value = serde_json::from_slice(&entries[3].1).unwrap();
        assert_eq!(sidecar["patch_id"], "patch_000007");
        assert_eq!(sidecar["epsg"], 32610);
        assert_eq!(sidecar["has_label"], true);
        assert_eq!(sidecar["modalities"].as_array().unwrap().len(), 2);

        // Traversal modality name must be rejected.
        let mut bad_ep = ep;
        bad_ep.modalities[0].name = "../evil".into();
        let mut sink = Vec::new();
        let mut tw = TarWriter::new(&mut sink);
        assert!(write_patch_to_tar(&mut tw, &bad_ep).is_err());
    }

    #[tokio::test]
    async fn chip_geotiffs_keep_the_manifest_affine_for_modality_and_label() {
        let store = cogzilla_tiler::MemoryByteStore::new();
        let ctx = Arc::new(TilerContext::new(store.clone(), 1 << 20));
        let label = BurnedLabels::I32 { data: vec![1, 2, 3, 4], width: 2, height: 2 };
        let mut image = dummy_modality("image", 1, 2, 2);
        image.nodata = None;
        for (i, affine) in [[1., 0., 0., 0., 1., 0.], [0., 1., 0., -1., 0., 2.]].into_iter().enumerate() {
            let patch = ManifestPatch { width: 2, height: 2, epsg: 4326, affine, ..dummy_patch("p") };
            for (name, tif) in [
                ("image", encode_modality_geotiff(&patch, &image)),
                ("label", encode_label_geotiff(&patch, &label)),
            ] {
                let uri = format!("mem://{name}_{i}.tif");
                store.insert(&uri, tif.unwrap().to_vec());
                let reader = CogReader::open(ctx.clone(), &uri).await.unwrap();
                assert_eq!(reader.cog.index.full_res().pixel_to_crs, patch.to_geobox().unwrap().affine);
            }
        }
    }

    #[tokio::test]
    async fn exported_channels_and_dataset_mask_round_trip() {
        let store = cogzilla_tiler::MemoryByteStore::new();
        let ctx = Arc::new(TilerContext::new(store.clone(), 1 << 20));
        for (width, channels) in [(1, 16), (2, 1), (2, 16)] {
            let patch = ManifestPatch {
                width,
                height: 1,
                epsg: 4326,
                affine: [1., 0., 0., 0., -1., 1.],
                ..dummy_patch("p")
            };
            let mut m = dummy_modality("image", channels, width as usize, 1);
            m.nodata = None;
            m.valid_mask = if width == 1 { vec![1] } else { vec![1, 0] };
            m.data_f32 = if width == 1 {
                (1..=16).map(|i| i as f32).collect()
            } else {
                (0..channels).flat_map(|c| [7.0 + c as f32, 9.0]).collect()
            };
            let uri = format!("mem://{width}_{channels}.tif");
            store.insert(&uri, encode_modality_geotiff(&patch, &m).unwrap().to_vec());
            let reader = CogReader::open(ctx.clone(), &uri).await.unwrap();
            let ifd = reader.cog.index.full_res();
            assert_eq!(usize::from(ifd.samples_per_pixel), channels);
            let opts = ReadOpts { resample: cogzilla_tiler::ResampleMode::Nearest, ..Default::default() };
            let buf = reader.read(&patch.to_geobox().unwrap(), &opts).await.unwrap();
            if width == 1 {
                for c in 0..channels {
                    assert_eq!(buf.band_to_f32(c).unwrap(), [(c + 1) as f32]);
                }
            } else {
                assert!(ifd.mask_ifd.is_some());
                assert!(matches!(buf.mask, RasterMask::AlphaU8(ref v) if v[0] != 0 && v[1] == 0));
                assert_eq!(buf.band_to_f32(channels - 1).unwrap()[0], 7.0 + (channels - 1) as f32);
            }
        }
    }

    #[tokio::test]
    async fn zarr_expression_reaches_chip_and_corpus_stats() {
        let store = cogzilla_tiler::MemoryByteStore::new();
        let base = "mem://cube.zarr";
        let array = |shape: &[usize]| {
            json!({"zarr_format":2,"shape":shape,"chunks":shape,
            "dtype":"<f4","compressor":null,"fill_value":null,"order":"C","filters":null})
        };
        let meta = json!({"zarr_consolidated_format":1,"metadata":{
            ".zgroup":{"zarr_format":2}, ".zattrs":{},
            "lon/.zarray":array(&[2]), "lon/.zattrs":{"_ARRAY_DIMENSIONS":["lon"]},
            "lat/.zarray":array(&[2]), "lat/.zattrs":{"_ARRAY_DIMENSIONS":["lat"]},
            "v/.zarray":array(&[2,2]), "v/.zattrs":{"_ARRAY_DIMENSIONS":["lat","lon"]}
        }});
        store.insert(format!("{base}/.zmetadata"), meta.to_string().into_bytes());
        for (key, values) in [("lon/0", &[0.5, 1.5][..]), ("lat/0", &[1.5, 0.5]), ("v/0.0", &[3.; 4])] {
            store.insert(format!("{base}/{key}"), f32_slice_to_le_bytes(values));
        }
        let recipe: DatasetRecipe = serde_json::from_value(json!({"modalities":[{
            "name":"image","kind":"zarr","uri":base,"variable":"v","expression":"b1*2","resample":"nearest"
        }]}))
        .unwrap();
        let patch = ManifestPatch {
            width: 1,
            height: 1,
            epsg: 4326,
            affine: [1., 0., 0., 0., -1., 1.],
            timestamp: None,
            ..dummy_patch("p")
        };
        let ctx = Arc::new(TilerContext::new(store.clone(), 1 << 20));
        let ep = evaluate_patch(ctx, Arc::default(), &patch, &recipe, None, 0.0).await.unwrap().unwrap();
        assert_eq!(ep.modalities[0].data_f32, [6.0]);
        let cfg = crate::stats::StatsConfig { recipe, ..Default::default() };
        let stats = crate::stats::run_stats_with_store(store, &[patch], &cfg).await.unwrap();
        assert_eq!(stats.modalities["image"][0].mean, 6.0);
    }

    #[tokio::test]
    async fn encode_modality_and_label_geotiff_produce_valid_readable_cogs() {
        use cogzilla_tiler::MemoryByteStore;

        let patch = dummy_patch("patch_tif");
        let modality = dummy_modality("image", 2, 4, 4);
        let mod_tif = encode_modality_geotiff(&patch, &modality).unwrap();

        let store = MemoryByteStore::new();
        store.insert("mem://mod.tif", mod_tif.to_vec());
        let ctx = Arc::new(TilerContext::new(store.clone(), 4 * 1024 * 1024));
        let reader = CogReader::open(ctx.clone(), "mem://mod.tif").await.unwrap();
        let full = reader.cog.index.full_res();
        assert_eq!((full.width, full.height), (4, 4));
        assert_eq!(reader.cog.index.geo_keys.projected_cs_type, Some(32610));

        // Verify all three BurnedLabels variants encode as valid readable GeoTIFFs.
        let labels = [
            (
                "mem://lbl_i32.tif",
                BurnedLabels::I32 {
                    data: vec![0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3],
                    width: 4,
                    height: 4,
                },
                1u16,
            ),
            (
                "mem://lbl_u32.tif",
                BurnedLabels::U32 {
                    data: vec![10; 16],
                    width: 4,
                    height: 4,
                },
                1u16,
            ),
            (
                "mem://lbl_frac.tif",
                BurnedLabels::FractionalF32 {
                    data: vec![0.5; 3 * 16],
                    classes: 3,
                    width: 4,
                    height: 4,
                },
                3u16,
            ),
        ];
        for (uri, lbl, expected_bands) in labels {
            let tif = encode_label_geotiff(&patch, &lbl).unwrap();
            store.insert(uri, tif.to_vec());
            let r = CogReader::open(ctx.clone(), uri).await.unwrap();
            let f = r.cog.index.full_res();
            assert_eq!((f.width, f.height, f.samples_per_pixel), (4, 4, expected_bands));
        }
    }

    #[test]
    fn resume_fingerprint_is_canonical_and_detects_mutations() {
        let patches = vec![dummy_patch("p0"), dummy_patch("p1")];
        let cfg = ChipConfig::default();
        let fp_base = build_resume_fingerprint(&patches, &cfg).unwrap();
        assert_eq!(fp_base, build_resume_fingerprint(&patches, &cfg).unwrap());

        // Canonical JSON hashing is invariant to object key insertion order.
        let v1 = json!({"b": 2, "a": [true, null, "hi"]});
        let v2 = json!({"a": [true, null, "hi"], "b": 2});
        let mut h1 = 0xcbf2_9ce4_8422_2325u64;
        let mut h2 = 0xcbf2_9ce4_8422_2325u64;
        hash_canonical_json_value(&v1, &mut h1);
        hash_canonical_json_value(&v2, &mut h2);
        assert_eq!(h1, h2);

        // Mutating format, shard_size, min_valid, seed, shuffle, shard, or manifest changes fingerprint.
        let mut cfg_fmt = cfg.clone();
        cfg_fmt.format = ChipFormat::SafeTensorsDir;
        assert_ne!(build_resume_fingerprint(&patches, &cfg_fmt).unwrap(), fp_base);

        let mut cfg_seed = cfg.clone();
        cfg_seed.seed = 999;
        assert_ne!(build_resume_fingerprint(&patches, &cfg_seed).unwrap(), fp_base);

        let mut cfg_shard = cfg.clone();
        cfg_shard.shard = Some("0/2".into());
        assert_ne!(build_resume_fingerprint(&patches, &cfg_shard).unwrap(), fp_base);

        let fp_shorter = build_resume_fingerprint(&patches[..1], &cfg).unwrap();
        assert_ne!(fp_shorter.manifest_hash, fp_base.manifest_hash);
    }

    struct TestTempDir(PathBuf);

    impl TestTempDir {
        fn new(label: &str) -> Self {
            use std::sync::atomic::{AtomicU64, Ordering};
            static SEQ: AtomicU64 = AtomicU64::new(1);
            let seq = SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "cogzilla_ml_chip_{label}_{}_{seq}",
                std::process::id()
            ));
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TestTempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn sorted_entry_names(dir: &Path) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }

    fn assert_no_stray_temp_or_part_files(dir: &Path) {
        let stray: Vec<String> = sorted_entry_names(dir)
            .into_iter()
            .filter(|n| n.contains(".tmp.") || n.contains(".tar.part"))
            .collect();
        assert!(
            stray.is_empty(),
            "expected zero stray temp/part files in {}, found: {stray:?}",
            dir.display()
        );
    }

    fn single_cog_recipe(uri: &str) -> DatasetRecipe {
        DatasetRecipe {
            version: Some(1),
            modalities: vec![ModalitySpec {
                name: "image".into(),
                kind: ModalityKind::Cog,
                uri: uri.into(),
                bands: vec![],
                assets: vec![],
                variable: None,
                expression: None,
                sar_filter: None,
                resample: "nearest".into(),
                nodata: None,
                unscale: false,
            }],
            labels: None,
        }
    }

    #[tokio::test]
    async fn run_chip_webdataset_tar_atomic_write_and_overwrite_leave_no_part_or_tmp_files() {
        use cogzilla_tiler::MemoryByteStore;

        let tmp = TestTempDir::new("tar_atomic");
        let patch0 = dummy_patch("patch_000000");
        let cog_bytes = encode_modality_geotiff(&patch0, &dummy_modality("image", 1, 4, 4)).unwrap();

        let store = MemoryByteStore::new();
        store.insert("mem://tiny.tif", cog_bytes.to_vec());

        let cfg = ChipConfig {
            recipe: single_cog_recipe("mem://tiny.tif"),
            format: ChipFormat::WebDatasetTar,
            out_dir: tmp.path().to_path_buf(),
            shard_size: 16,
            resume: false,
            continue_on_error: false,
            concurrency: 2,
            ..ChipConfig::default()
        };

        // Initial atomic shard creation.
        let summary1 = run_chip_with_store(store.clone(), std::slice::from_ref(&patch0), &cfg)
            .await
            .unwrap();
        assert_eq!(summary1.patches_emitted, 1);
        assert_eq!(summary1.shards_written, 1);
        assert_no_stray_temp_or_part_files(tmp.path());

        let shard_path = tmp.path().join("shard-00000.tar");
        let entries1 = parse_tar_entries(&std::fs::read(&shard_path).unwrap()).unwrap();
        let names1: Vec<&str> = entries1.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(
            names1,
            vec!["patch_000000.image.safetensors", "patch_000000.json"]
        );

        // Atomic overwrite of the existing shard with 2 patches.
        let patch1 = dummy_patch("patch_000001");
        let summary2 = run_chip_with_store(store, &[patch0, patch1], &cfg)
            .await
            .unwrap();
        assert_eq!(summary2.patches_emitted, 2);
        assert_eq!(summary2.shards_written, 1);
        assert_no_stray_temp_or_part_files(tmp.path());

        let entries2 = parse_tar_entries(&std::fs::read(&shard_path).unwrap()).unwrap();
        let names2: Vec<&str> = entries2.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(
            names2,
            vec![
                "patch_000000.image.safetensors",
                "patch_000000.json",
                "patch_000001.image.safetensors",
                "patch_000001.json",
            ]
        );
    }

    #[tokio::test]
    async fn run_chip_webdataset_tar_error_cleans_up_part_file_and_preserves_existing_shard() {
        use cogzilla_tiler::MemoryByteStore;

        let tmp = TestTempDir::new("tar_err");
        let shard_path = tmp.path().join("shard-00000.tar");
        let sentinel = b"existing-good-shard-bytes";
        std::fs::write(&shard_path, sentinel).unwrap();

        let store = MemoryByteStore::new();
        let cfg = ChipConfig {
            recipe: single_cog_recipe("mem://missing.tif"),
            format: ChipFormat::WebDatasetTar,
            out_dir: tmp.path().to_path_buf(),
            shard_size: 4,
            resume: false,
            continue_on_error: false,
            concurrency: 1,
            ..ChipConfig::default()
        };

        let err = run_chip_with_store(store, &[dummy_patch("patch_fail")], &cfg)
            .await
            .unwrap_err();
        assert!(!err.to_string().is_empty());

        // Original shard must remain untouched and PartFileGuard must unlink the `.tar.part.*` file.
        assert_eq!(std::fs::read(&shard_path).unwrap(), sentinel);
        assert_no_stray_temp_or_part_files(tmp.path());
    }

    #[derive(Clone)]
    struct PendingStore {
        entered: Arc<tokio::sync::Notify>,
    }

    impl ByteStore for PendingStore {
        async fn get_range(
            &self,
            _uri: &str,
            _offset: u64,
            _len: u64,
        ) -> Result<cogzilla_tiler::RangeResponse, cogzilla_tiler::IoError> {
            self.entered.notify_waiters();
            std::future::pending().await
        }

        async fn get_suffix(
            &self,
            _uri: &str,
            _suffix_len: u64,
        ) -> Result<Option<cogzilla_tiler::RangeResponse>, cogzilla_tiler::IoError> {
            self.entered.notify_waiters();
            std::future::pending().await
        }

        async fn get_size(&self, _uri: &str) -> Result<Option<u64>, cogzilla_tiler::IoError> {
            self.entered.notify_waiters();
            std::future::pending().await
        }

        async fn get_bytes_capped(
            &self,
            _uri: &str,
            _max_bytes: usize,
        ) -> Result<bytes::Bytes, cogzilla_tiler::IoError> {
            self.entered.notify_waiters();
            std::future::pending().await
        }
    }

    impl CogBlockStore for PendingStore {}
    impl ZarrByteStore for PendingStore {}

    #[tokio::test]
    async fn run_chip_webdataset_tar_drop_cancels_cleanly_and_unlinks_part_file() {
        let tmp = TestTempDir::new("tar_cancel");
        let shard_path = tmp.path().join("shard-00000.tar");
        let sentinel = b"existing-good-shard-before-cancel";
        std::fs::write(&shard_path, sentinel).unwrap();

        let entered = Arc::new(tokio::sync::Notify::new());
        let store = PendingStore {
            entered: Arc::clone(&entered),
        };
        let cfg = ChipConfig {
            recipe: single_cog_recipe("mem://hangs.tif"),
            format: ChipFormat::WebDatasetTar,
            out_dir: tmp.path().to_path_buf(),
            shard_size: 4,
            resume: false,
            continue_on_error: false,
            concurrency: 1,
            ..ChipConfig::default()
        };
        let patches = vec![dummy_patch("patch_cancel")];

        {
            let mut fut = std::pin::pin!(run_chip_with_store(store, &patches, &cfg));
            let notified = entered.notified();
            tokio::select! {
                _ = &mut fut => panic!("PendingStore must never resolve"),
                () = notified => {}
            }

            // Confirm the `.tar.part.*` file is actually live on disk while suspended at `st.next().await`.
            let part_files: Vec<String> = sorted_entry_names(tmp.path())
                .into_iter()
                .filter(|n| n.starts_with("shard-00000.tar.part."))
                .collect();
            assert_eq!(
                part_files.len(),
                1,
                "expected active .tar.part.* file before cancellation, found: {part_files:?}"
            );
            // `fut` drops here, exercising `PartFileGuard::drop` after `TarWriter` drops.
        }

        assert_no_stray_temp_or_part_files(tmp.path());
        assert_eq!(std::fs::read(&shard_path).unwrap(), sentinel);
    }

    #[test]
    fn write_dir_patch_atomic_write_overwrite_and_failure_cleanup() {
        use crate::tensor::decode_safetensors;

        let tmp = TestTempDir::new("dir_patch");
        let ep_v1 = EvaluatedPatch {
            patch: dummy_patch("patch_dir_01"),
            modalities: vec![dummy_modality("image", 1, 4, 4)],
            label: None,
        };

        write_dir_patch(tmp.path(), &ep_v1, ChipFormat::SafeTensorsDir).unwrap();
        assert_eq!(
            sorted_entry_names(tmp.path()),
            vec!["patch_dir_01.json", "patch_dir_01.safetensors"]
        );
        let raw_v1 = std::fs::read(tmp.path().join("patch_dir_01.safetensors")).unwrap();
        let decoded_v1 = decode_safetensors(&raw_v1).unwrap();
        assert_eq!(decoded_v1.tensors["data"].1, vec![1, 4, 4]);

        // Overwrite existing patch outputs atomically with 2 channels.
        let ep_v2 = EvaluatedPatch {
            patch: dummy_patch("patch_dir_01"),
            modalities: vec![dummy_modality("image", 2, 4, 4)],
            label: None,
        };
        write_dir_patch(tmp.path(), &ep_v2, ChipFormat::SafeTensorsDir).unwrap();
        assert_eq!(
            sorted_entry_names(tmp.path()),
            vec!["patch_dir_01.json", "patch_dir_01.safetensors"]
        );
        let raw_v2 = std::fs::read(tmp.path().join("patch_dir_01.safetensors")).unwrap();
        let decoded_v2 = decode_safetensors(&raw_v2).unwrap();
        assert_eq!(decoded_v2.tensors["data"].1, vec![2, 4, 4]);

        // Blocking the target `.json` with a directory causes atomic rename to fail;
        // the directory stays intact and zero `.tmp.*` files leak.
        let blocked = tmp.path().join("patch_dir_02.json");
        std::fs::create_dir(&blocked).unwrap();
        let ep_blocked = EvaluatedPatch {
            patch: dummy_patch("patch_dir_02"),
            modalities: vec![dummy_modality("image", 1, 4, 4)],
            label: None,
        };
        assert!(write_dir_patch(tmp.path(), &ep_blocked, ChipFormat::SafeTensorsDir).is_err());
        assert!(blocked.is_dir());
        assert_no_stray_temp_or_part_files(tmp.path());
    }
}
