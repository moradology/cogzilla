//! `cogzilla-ml chip` and `cogzilla-ml pipe` — multi-modal `GeoBox` co-registration,
//! on-the-fly vector label burning, atomic `--resume`, DDP `--shard` partitioning, and
//! zero-disk WebDataset `.tar` streaming to `stdout`.

use cogzilla_tiler::hash::{FNV1A64_OFFSET_BASIS, fnv1a64_update};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use bytes::BufMut;
use cogzilla_tiff::geotiff::{
    GeoTiffLayout, GeoTiffPhotometric, GeoTiffSample, GeoTiffSpec, GeoTiffWriteOptions,
    retype_f32_geotiff_with_options, try_write_geotiff_affine_with_options,
};
use cogzilla_tiler::zones::ZoneFeature;
use cogzilla_tiler::{
    BurnMerge, BurnMode, BurnedLabels, ByteStore, CogBlockStore, CogReader, CrsModel,
    DatasetReader, GeoBox, GeoparquetCatalog, GeoparquetOptions, InMemoryCatalog, MosaicQuery,
    MosaicReader, RasterBuffer, RasterMask, ReadOpts, RenderOptions, SampleType, SceneCatalog,
    SceneEntry, SpeckleAlgorithm, StacReader, TilerContext, ZarrCaches, ZarrOpenOpts, ZarrReader,
    burn_zones_to_grid, is_geoparquet_catalog_uri, load_catalog_json_str, parse_speckle_algorithm,
    wgs84_bbox_to_3857,
};
use futures_util::future::try_join_all;
use futures_util::stream::{self, StreamExt};
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::MlError;
use crate::manifest::{ManifestPatch, TempFileGuard, write_atomic};
use crate::morton::{SplitMix64, belongs_to_shard, parse_shard_spec};
use crate::recipe::{DatasetRecipe, LabelMode, LabelSpec, ModalityKind, ModalitySpec};
use crate::tensor::{
    SafeTensorDtype, TarWriter, TensorEntry, encode_safetensors, f32_slice_to_le_bytes,
    i32_slice_to_le_bytes, parse_tar_entries, u32_slice_to_le_bytes,
};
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

pub(crate) type MosaicCatalogCache =
    std::sync::Mutex<std::collections::HashMap<String, Arc<dyn SceneCatalog>>>;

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
    S: CogBlockStore + ByteStore + Clone + 'static,
{
    evaluate_patch_inner(
        ctx,
        zarr_caches,
        None,
        patch,
        recipe,
        loaded_labels,
        min_valid,
    )
    .await
}

pub(crate) async fn evaluate_patch_inner<S>(
    ctx: Arc<TilerContext<S>>,
    zarr_caches: Arc<ZarrCaches>,
    mosaic_catalogs: Option<Arc<MosaicCatalogCache>>,
    patch: &ManifestPatch,
    recipe: &DatasetRecipe,
    loaded_labels: Option<&LoadedLabels>,
    min_valid: f64,
) -> Result<Option<EvaluatedPatch>, MlError>
where
    S: CogBlockStore + ByteStore + Clone + 'static,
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
        let mc = mosaic_catalogs.clone();
        let gb = gbox.clone();
        let patch_scenes = patch.scene_ids.clone();
        let patch_ts = patch.timestamp.clone();
        let pid = patch.patch_id.clone();
        let m_cloned = m.clone();
        async move {
            fetch_modality(
                ctx_c,
                zc,
                mc.as_deref(),
                &m_cloned,
                &gb,
                &patch_scenes,
                patch_ts.as_deref(),
            )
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
    mosaic_catalogs: Option<&MosaicCatalogCache>,
    spec: &ModalitySpec,
    gbox: &GeoBox,
    patch_scenes: &[String],
    patch_timestamp: Option<&str>,
) -> Result<EvaluatedModality, MlError>
where
    S: CogBlockStore + ByteStore + Clone + 'static,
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
            reader
                .read(gbox, &build_modality_read_opts(spec, true, false)?)
                .await?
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
            reader
                .read(gbox, &build_modality_read_opts(spec, false, false)?)
                .await?
        }
        ModalityKind::Mosaic => {
            let catalog =
                open_mosaic_catalog(&ctx.store, mosaic_catalogs, spec, gbox, patch_scenes).await?;
            let query = MosaicQuery {
                assets: spec.assets.clone(),
                ..MosaicQuery::default()
            };
            let reader = MosaicReader::new(ctx, catalog, query);
            reader
                .read(gbox, &build_modality_read_opts(spec, true, true)?)
                .await?
        }
        ModalityKind::Cog => {
            let reader = CogReader::open(ctx, &spec.uri).await?;
            reader
                .read(gbox, &build_modality_read_opts(spec, true, true)?)
                .await?
        }
    };
    raster_buffer_to_evaluated(spec, &buf)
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

async fn open_mosaic_catalog<S: ByteStore + Clone + 'static>(
    store: &S,
    cache: Option<&MosaicCatalogCache>,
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

    if let Some(cache) = cache
        && let Ok(guard) = cache.lock()
        && let Some(cat) = guard.get(uri)
    {
        return Ok(Arc::clone(cat));
    }

    let catalog: Arc<dyn SceneCatalog> = if is_geoparquet_catalog_uri(uri) {
        GeoparquetCatalog::open(Arc::new(store.clone()), uri, GeoparquetOptions::default()).await?
    } else {
        let rr = store.get_range(uri, 0, 64 * 1024 * 1024).await?;
        let raw = String::from_utf8(rr.bytes.to_vec()).map_err(|e| {
            MlError::InvalidArgument(format!("mosaic catalog {uri:?} is not valid UTF-8: {e}"))
        })?;
        load_catalog_json_str(&raw).map_err(|e| {
            MlError::InvalidArgument(format!("failed to parse mosaic catalog {uri:?}: {e}"))
        })?
    };

    if let Some(cache) = cache
        && let Ok(mut guard) = cache.lock()
    {
        return Ok(Arc::clone(guard.entry(uri.to_string()).or_insert(catalog)));
    }
    Ok(catalog)
}

/// Resolve a SAR speckle filter name or alias using [`cogzilla_tiler::parse_speckle_algorithm`]
/// so default `window`, `looks`, and `to_db` parameters stay in lockstep with the server
/// and WASM crates.
pub fn parse_speckle_algo(s: &str) -> Result<SpeckleAlgorithm, MlError> {
    parse_speckle_algorithm(s, None, None, None)
        .map_err(|e| MlError::InvalidArgument(e.to_string()))
}

fn raster_buffer_to_evaluated(
    spec: &ModalitySpec,
    buf: &RasterBuffer,
) -> Result<EvaluatedModality, MlError> {
    let w = buf.geobox().width as usize;
    let h = buf.geobox().height as usize;
    let pixels = w * h;
    let channels = buf.bands();
    let mut data_f32 = Vec::with_capacity(channels * pixels);
    for c in 0..channels {
        let plane = buf
            .band_to_f32(c)
            .ok_or_else(|| MlError::Raster(format!("failed to extract band {c} as f32")))?;
        data_f32.extend_from_slice(&plane);
    }
    let valid_mask = match buf.mask() {
        RasterMask::AllValid => vec![1u8; pixels],
        RasterMask::AlphaU8(v) => v.iter().map(|&b| u8::from(b != 0)).collect(),
    };
    let band_names: Vec<String> = buf.band_meta().iter().map(|b| b.name.clone()).collect();
    // Only a shared packed sentinel can describe the entire modality. Unscaled
    // values can equal that sentinel, and different assets can disagree on it.
    let nodata = if spec.unscale {
        None
    } else {
        let meta = buf.band_meta();
        meta.first().and_then(|b| b.nodata).filter(|&nd| {
            meta.iter().all(|b| {
                b.nodata
                    .is_some_and(|v| v == nd || (v.is_nan() && nd.is_nan()))
            })
        })
    };
    Ok(EvaluatedModality {
        name: spec.name.clone(),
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
    let mode = match spec.burn_mode()? {
        LabelMode::Constant => BurnMode::Constant {
            fill_value: spec.fill_value,
            background: spec.background,
            all_touched: spec.all_touched,
        },
        LabelMode::ClassId => {
            let attr = spec.attribute.as_deref().unwrap_or("class_id");
            BurnMode::ClassId {
                attribute: attr,
                class_map: spec.class_map.as_ref(),
                background: spec.background,
                all_touched: spec.all_touched,
                merge: BurnMerge::Last,
            }
        }
        LabelMode::InstanceId => BurnMode::InstanceId {
            all_touched: spec.all_touched,
            merge: BurnMerge::Last,
        },
        LabelMode::Fractional => {
            let usize_map = spec
                .class_map
                .as_ref()
                .map(|m| {
                    m.iter()
                        .map(|(k, &v)| {
                            usize::try_from(v)
                                .map(|u| (k.clone(), u))
                                .map_err(|_| {
                                    MlError::InvalidArgument(format!(
                                        "fractional label class_map entry {k:?} has negative class index {v} (must be >= 0)"
                                    ))
                                })
                        })
                        .collect::<Result<std::collections::HashMap<String, usize>, MlError>>()
                })
                .transpose()?;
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
        BurnedLabels::I32 {
            data,
            width,
            height,
        } => (
            SafeTensorDtype::I32,
            vec![*height as usize, *width as usize],
            i32_slice_to_le_bytes(data),
        ),
        BurnedLabels::U32 {
            data,
            width,
            height,
        } => (
            SafeTensorDtype::U32,
            vec![*height as usize, *width as usize],
            u32_slice_to_le_bytes(data),
        ),
        BurnedLabels::FractionalF32 {
            data,
            classes,
            width,
            height,
        } => (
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
    encode_sidecar(ep, None)
}

fn encode_sidecar(ep: &EvaluatedPatch, format: Option<ChipFormat>) -> Result<Vec<u8>, MlError> {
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
    let mut val = json!({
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
    if let Some(format) = format {
        val["cogzilla_ml_format"] = json!(format.as_str());
    }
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

/// Suffix reserved for burned labels (`<id>.mask.<ext>`).
const LABEL_SUFFIX: &str = "mask";

/// Validate the full set of modality names that become output filename suffixes:
/// each must be a safe filename component, none may be the reserved label suffix
/// `mask`, and no two may be equal. Reserved/duplicate checks are case-insensitive
/// so outputs cannot collide on case-insensitive filesystems either.
pub(crate) fn validate_modality_names<'a>(
    names: impl IntoIterator<Item = &'a str>,
) -> Result<(), MlError> {
    let mut seen = HashSet::new();
    for name in names {
        validate_filename_component("modality name", name)?;
        let folded = name.to_lowercase();
        if folded == LABEL_SUFFIX {
            return Err(MlError::InvalidArgument(format!(
                "invalid modality name {name:?}: '{LABEL_SUFFIX}' is reserved for burned labels"
            )));
        }
        if !seen.insert(folded) {
            return Err(MlError::InvalidArgument(format!(
                "duplicate modality name {name:?}: modality names must be unique (case-insensitive)"
            )));
        }
    }
    Ok(())
}

/// Reject manifests where one patch's outputs would overwrite another's. Patch `a` writes
/// the stems `a` (sidecar), `a.<modality>` and `a.mask`; any stem produced by two patches
/// (compared case-insensitively, for case-insensitive filesystems) is a collision. This
/// covers repeated IDs, `a` vs `a.mask`, and indirect clashes such as `a` + modality `b.c`
/// vs `a.b` + modality `c`.
fn reject_output_name_collisions(
    patches: &[ManifestPatch],
    recipe: &DatasetRecipe,
) -> Result<(), MlError> {
    let suffixes: Vec<&str> = recipe
        .modalities
        .iter()
        .map(|m| m.name.as_str())
        .chain(recipe.labels.is_some().then_some(LABEL_SUFFIX))
        .collect();
    let mut owners: HashMap<String, &str> = HashMap::new();
    for p in patches {
        let pid = p.patch_id.as_str();
        let stems = std::iter::once(pid.to_lowercase())
            .chain(suffixes.iter().map(|s| format!("{pid}.{s}").to_lowercase()));
        for stem in stems {
            if let Some(other) = owners.insert(stem.clone(), pid) {
                return Err(MlError::InvalidArgument(
                    if other.to_lowercase() == pid.to_lowercase() {
                        format!(
                            "duplicate patch_id {pid:?}: patch IDs must be unique (case-insensitive)"
                        )
                    } else {
                        format!(
                            "patch_id {pid:?} and {other:?} both produce output {stem:?} \
                         (case-insensitive)"
                        )
                    },
                ));
            }
        }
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
    validate_modality_names(ep.modalities.iter().map(|m| m.name.as_str()))?;
    for m in &ep.modalities {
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

fn hash_canonical_json_value(val: &serde_json::Value, hash: &mut u64) {
    match val {
        serde_json::Value::Null => *hash = fnv1a64_update(*hash, b"null;"),
        serde_json::Value::Bool(b) => {
            *hash = fnv1a64_update(*hash, if *b { b"true;" } else { b"false;" });
        }
        serde_json::Value::Number(n) => {
            *hash = fnv1a64_update(*hash, n.to_string().as_bytes());
            *hash = fnv1a64_update(*hash, b";");
        }
        serde_json::Value::String(s) => {
            *hash = fnv1a64_update(*hash, &(s.len() as u64).to_le_bytes());
            *hash = fnv1a64_update(*hash, s.as_bytes());
            *hash = fnv1a64_update(*hash, b";");
        }
        serde_json::Value::Array(arr) => {
            *hash = fnv1a64_update(*hash, b"[");
            for item in arr {
                hash_canonical_json_value(item, hash);
            }
            *hash = fnv1a64_update(*hash, b"]");
        }
        serde_json::Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            *hash = fnv1a64_update(*hash, b"{");
            for k in keys {
                *hash = fnv1a64_update(*hash, &(k.len() as u64).to_le_bytes());
                *hash = fnv1a64_update(*hash, k.as_bytes());
                *hash = fnv1a64_update(*hash, b":");
                hash_canonical_json_value(&map[k], hash);
            }
            *hash = fnv1a64_update(*hash, b"}");
        }
    }
}

fn build_resume_fingerprint(
    ordered: &[ManifestPatch],
    cfg: &ChipConfig,
) -> Result<ResumeFingerprint, MlError> {
    let recipe_val = serde_json::to_value(&cfg.recipe)?;
    let mut recipe_h = FNV1A64_OFFSET_BASIS;
    hash_canonical_json_value(&recipe_val, &mut recipe_h);

    let mut manifest_h = FNV1A64_OFFSET_BASIS;
    for p in ordered {
        hash_canonical_json_value(&serde_json::to_value(p)?, &mut manifest_h);
    }

    Ok(ResumeFingerprint {
        version: 2,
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

fn remove_if_present(path: &Path) -> std::io::Result<()> {
    match std::fs::remove_file(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        result => result,
    }
}

// Match only names produced by the shard writer, including orphaned markers and
// TempFileGuard's .part.<pid>.<seq> files. The unranked prefix also starts ranked names.
fn shard_index(name: &str, prefix: &str) -> Option<usize> {
    let (digits, suffix) = name.strip_prefix(prefix)?.split_once(".tar")?;
    let idx = digits.parse::<usize>().ok()?;
    if digits != format!("{idx:05}") {
        return None;
    }
    match suffix {
        "" | INCOMPLETE_SHARD_SUFFIX | ".part" => Some(idx),
        _ => {
            let (pid, seq) = suffix.strip_prefix(".part.")?.split_once('.')?;
            pid.parse::<u32>().ok()?;
            seq.parse::<u64>().ok()?;
            Some(idx)
        }
    }
}

fn output_namespace(cfg: &ChipConfig) -> Result<(String, PathBuf), MlError> {
    let legacy = cfg.out_dir.join(RESUME_FINGERPRINT_FILE);
    let Some(spec) = &cfg.shard else {
        return Ok(("shard-".into(), legacy));
    };
    let (rank, world) = parse_shard_spec(spec).map_err(MlError::InvalidArgument)?;
    let pad = world.to_string().len();
    let prefix = format!("shard-r{rank:0pad$}of{world}-");
    let path = cfg
        .out_dir
        .join(format!(".cogzilla-ml-resume.r{rank}of{world}.json"));
    if !path.try_exists()? {
        let raw = match std::fs::read(&legacy) {
            Ok(raw) => raw,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok((prefix, path)),
            Err(e) => return Err(e.into()),
        };
        let state = serde_json::from_slice(&raw);
        if matches!(state, Ok(ResumeState::Replacing)) {
            // The legacy marker has no rank. Leave it for other ranks and force
            // this rank to regenerate before publishing a resumable fingerprint.
            ResumeState::Replacing.write(&path)?;
        } else if let Ok(ResumeState::Resumable(old)) = state
            && old.shard == cfg.shard
        {
            // Move the fingerprint last so interrupted migrations can be retried.
            if old.format == ChipFormat::WebDatasetTar.as_str() {
                for entry in std::fs::read_dir(&cfg.out_dir)? {
                    let entry = entry?;
                    let name = entry.file_name();
                    let Some(name) = name.to_str() else { continue };
                    if shard_index(name, "shard-").is_some()
                        && (name.ends_with(".tar") || name.ends_with(INCOMPLETE_SHARD_SUFFIX))
                    {
                        let dest = cfg.out_dir.join(name.replacen("shard-", &prefix, 1));
                        if dest.try_exists()? {
                            return Err(MlError::InvalidArgument(format!(
                                "cannot migrate legacy shard over {}",
                                dest.display()
                            )));
                        }
                        std::fs::rename(entry.path(), dest)?;
                    }
                }
            }
            std::fs::rename(legacy, &path)?;
        }
    }
    Ok((prefix, path))
}

fn is_resume_stem(stem: &str) -> bool {
    let stem = stem.to_ascii_lowercase();
    stem == ".cogzilla-ml-resume"
        || stem
            .strip_prefix(".cogzilla-ml-resume.r")
            .and_then(|s| s.split_once("of"))
            .is_some_and(|(r, w)| r.parse::<usize>().is_ok() && w.parse::<usize>().is_ok())
}

fn clean_directory(
    cfg: &ChipConfig,
    patches: &[ManifestPatch],
    ext: &str,
    not_emitted: &HashSet<String>,
) -> Result<(), MlError> {
    #[derive(Deserialize)]
    struct Modality {
        name: String,
    }
    #[derive(Deserialize)]
    struct DirectorySidecar {
        cogzilla_ml_format: String,
        patch_id: String,
        modalities: Vec<Modality>,
        has_label: bool,
    }

    // All ranks share the directory. An extension alone never establishes ownership.
    let keep: HashSet<_> = patches
        .iter()
        .map(|p| p.patch_id.as_str())
        .filter(|id| !not_emitted.contains(*id))
        .map(str::to_lowercase)
        .collect();
    let auxiliary: Vec<_> = cfg
        .recipe
        .modalities
        .iter()
        .skip(1)
        .map(|m| format!(".{}", m.name.to_lowercase()))
        .chain(
            cfg.recipe
                .labels
                .is_some()
                .then(|| format!(".{LABEL_SUFFIX}")),
        )
        .collect();
    for entry in std::fs::read_dir(&cfg.out_dir)? {
        let entry = entry?;
        let name = entry.file_name();
        let Some(id) = name.to_str().and_then(|n| n.strip_suffix(".json")) else {
            continue;
        };
        if keep.contains(&id.to_lowercase()) || is_resume_stem(id) || validate_patch_id(id).is_err()
        {
            continue;
        }
        match entry.file_type() {
            Ok(kind) if !kind.is_file() => continue,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e.into()),
            Ok(_) => {}
        }
        let Ok(file) = std::fs::File::open(entry.path()) else {
            continue;
        };
        let Ok(old) = serde_json::from_reader::<_, DirectorySidecar>(std::io::BufReader::new(file))
        else {
            continue;
        };
        if old.cogzilla_ml_format != ext
            || old.patch_id != id
            || old.modalities.is_empty()
            || validate_modality_names(old.modalities.iter().map(|m| m.name.as_str())).is_err()
        {
            continue;
        }
        // Remove the completion marker first, then only its declared outputs.
        remove_if_present(&entry.path())?;
        let stems = std::iter::once(id.to_owned())
            .chain(
                old.modalities
                    .iter()
                    .skip(1)
                    .map(|m| format!("{id}.{}", m.name)),
            )
            .chain(old.has_label.then(|| format!("{id}.{LABEL_SUFFIX}")));
        for stem in stems {
            let folded = stem.to_lowercase();
            if !keep.contains(&folded)
                && !auxiliary.iter().any(|suffix| {
                    folded
                        .strip_suffix(suffix)
                        .is_some_and(|owner| keep.contains(owner))
                })
            {
                remove_if_present(&cfg.out_dir.join(format!("{stem}.{ext}")))?;
            }
        }
    }
    // A failed or filtered patch must never turn an unowned pair into a
    // completion marker when the replacement fingerprint is published.
    for id in not_emitted {
        if cfg.out_dir.join(format!("{id}.json")).try_exists()?
            && cfg.out_dir.join(format!("{id}.{ext}")).try_exists()?
        {
            return Err(MlError::InvalidArgument(format!(
                "cannot safely replace unrecognized outputs for patch {id:?} in {}",
                cfg.out_dir.display()
            )));
        }
    }
    Ok(())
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
        if existing == current {
            return Ok(None);
        }
        let mut diffs = Vec::new();
        if existing.version != current.version {
            diffs.push(format!(
                "version changed ({} -> {})",
                existing.version, current.version
            ));
        }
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
            diffs.push(format!(
                "seed changed ({} -> {})",
                existing.seed, current.seed
            ));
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
        return Err(MlError::InvalidArgument(format!(
            "cannot --resume in {}: input configuration changed since existing outputs were written ({}); use a fresh --out directory or remove {} to override",
            cfg.out_dir.display(),
            diffs.join(", "),
            fp_path.display()
        )));
    } else if !cfg.resume
        && std::fs::read_dir(&cfg.out_dir)?
            .next()
            .transpose()?
            .is_some()
    {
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
    mosaic_catalogs: Arc<MosaicCatalogCache>,
    loaded_labels: Option<LoadedLabels>,
    recipe: Arc<DatasetRecipe>,
    min_valid: f64,
}

impl<S: CogBlockStore + ByteStore + Clone + 'static> ChipRuntime<S> {
    async fn prepare(
        store: S,
        patches: &[ManifestPatch],
        cfg: &ChipConfig,
    ) -> Result<(Self, Vec<ManifestPatch>), MlError> {
        if !(0.0..=1.0).contains(&cfg.min_valid) {
            return Err(MlError::InvalidArgument(
                "--min-valid must be between 0 and 1 inclusive".into(),
            ));
        }
        validate_modality_names(cfg.recipe.modalities.iter().map(|m| m.name.as_str()))?;
        reject_output_name_collisions(patches, &cfg.recipe)?;
        let ordered =
            select_and_order_patches(patches, cfg.seed, cfg.shuffle, cfg.shard.as_deref())?;
        for p in &ordered {
            validate_patch_id(&p.patch_id)?;
        }
        let rt = Self {
            ctx: Arc::new(TilerContext::new(store.clone(), 64 * 1024 * 1024)),
            zarr_caches: Arc::new(ZarrCaches::default()),
            mosaic_catalogs: Arc::default(),
            loaded_labels: preload_labels(store, &cfg.recipe).await?,
            recipe: Arc::new(cfg.recipe.clone()),
            min_valid: cfg.min_valid,
        };
        Ok((rt, ordered))
    }

    /// Evaluate `patches` in order, keeping up to `lookahead` results queued but never more
    /// than `concurrency` evaluations in flight.
    fn eval_stream(
        &self,
        patches: Vec<ManifestPatch>,
        lookahead: usize,
        concurrency: usize,
    ) -> impl futures_util::Stream<Item = (String, Result<Option<EvaluatedPatch>, MlError>)> {
        let ctx_s = self.ctx.clone();
        let zc_s = self.zarr_caches.clone();
        let mc_s = self.mosaic_catalogs.clone();
        let rec_s = self.recipe.clone();
        let lbl_s = self.loaded_labels.clone();
        let min_valid = self.min_valid;
        bounded_ordered(patches, lookahead, concurrency, move |patch| {
            let ctx_c = ctx_s.clone();
            let zc = zc_s.clone();
            let mc = mc_s.clone();
            let rec_c = rec_s.clone();
            let lbl_c = lbl_s.clone();
            async move {
                let res = evaluate_patch_inner(
                    ctx_c,
                    zc,
                    Some(mc),
                    &patch,
                    &rec_c,
                    lbl_c.as_ref(),
                    min_valid,
                )
                .await;
                (patch.patch_id, res)
            }
        })
    }
}

/// Map `items` through `f` in order, polling at most `lookahead` futures at once and letting
/// at most `concurrency` of them run their body concurrently. `lookahead` alone sets the
/// queue depth, so a small prefetch is never widened by a larger concurrency.
fn bounded_ordered<T, F, Fut>(
    items: Vec<T>,
    lookahead: usize,
    concurrency: usize,
    f: F,
) -> impl futures_util::Stream<Item = Fut::Output>
where
    F: Fn(T) -> Fut,
    Fut: std::future::Future,
{
    let permits = Arc::new(tokio::sync::Semaphore::new(concurrency.max(1)));
    stream::iter(items.into_iter().map(move |item| {
        let permits = permits.clone();
        let fut = f(item);
        async move {
            let _permit = permits
                .acquire_owned()
                .await
                .expect("semaphore never closed");
            fut.await
        }
    }))
    .buffered(lookahead.max(1))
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

fn expected_patch_files(pid: &str, cfg: &ChipConfig) -> Vec<String> {
    let mut names = vec![format!("{pid}.json")];
    let mut modalities = cfg.recipe.modalities.iter();
    let ext = if cfg.format == ChipFormat::WebDatasetTar {
        "safetensors"
    } else {
        // Directory output omits the primary modality's name.
        let ext = cfg.format.as_str();
        names.push(format!("{pid}.{ext}"));
        modalities.next();
        ext
    };
    names.extend(modalities.map(|m| format!("{pid}.{}.{ext}", m.name)));
    if cfg.recipe.labels.is_some() {
        names.push(format!("{pid}.{LABEL_SUFFIX}.{ext}"));
    }
    names
}

/// Execute `cogzilla-ml chip` writing sharded WebDataset `.tar` archives or per-patch
/// `.safetensors` / `.tif` files with atomic `--resume` checkpointing.
pub async fn run_chip_with_store<S>(
    store: S,
    patches: &[ManifestPatch],
    cfg: &ChipConfig,
) -> Result<ChipSummary, MlError>
where
    S: CogBlockStore + ByteStore + Clone + 'static,
{
    let (rt, ordered) = ChipRuntime::prepare(store, patches, cfg).await?;
    if !matches!(cfg.format, ChipFormat::WebDatasetTar)
        && let Some(p) = patches.iter().find(|p| is_resume_stem(&p.patch_id))
    {
        return Err(MlError::InvalidArgument(format!(
            "patch metadata {}.json conflicts with the resume sidecar",
            p.patch_id
        )));
    }
    std::fs::create_dir_all(&cfg.out_dir)?;
    let (prefix, fp_path) = output_namespace(cfg)?;
    let replacement = prepare_resume_state(&ordered, cfg, &fp_path)?;
    let resume = cfg.resume && replacement.is_none();

    let concurrency = cfg.concurrency.max(1);
    let mut summary = ChipSummary::default();

    match cfg.format {
        ChipFormat::WebDatasetTar => {
            let shard_size = cfg.shard_size.max(1);
            for (shard_idx, chunk) in ordered.chunks(shard_size).enumerate() {
                let final_path = cfg.out_dir.join(format!("{prefix}{shard_idx:05}.tar"));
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
                            let expected_names = expected_patch_files(pid, cfg);
                            if expected_names
                                .iter()
                                .all(|name| existing_names.contains(name.as_str()))
                            {
                                kept_emitted_ids.push(patch.patch_id.clone());
                                allowed_entry_names.extend(expected_names);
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

                let (part_guard, file) = TempFileGuard::sibling(&final_path, "part")?;
                let mut tw = TarWriter::new(std::io::BufWriter::new(file));
                for (name, data) in &kept_entries {
                    tw.write_entry(name, data)?;
                }
                let mut emitted_ids = kept_emitted_ids;
                let mut skipped_valid_ids = kept_skipped_valid_ids;
                let mut failed_ids: Vec<String> = Vec::new();
                let mut newly_emitted_in_shard = 0usize;

                let mut st = rt.eval_stream(pending, concurrency, concurrency);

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

                let empty = emitted_ids.is_empty();
                let need_write = !empty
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
                    part_guard.commit()?;
                    summary.shards_written += 1;
                } else {
                    drop(tw);
                    if empty {
                        remove_if_present(&final_path)?;
                    }
                }
                if !has_failures {
                    remove_if_present(&incomplete_path)?;
                }
            }
            if replacement.is_some() {
                let chunk_count = ordered.len().div_ceil(shard_size);
                for entry in std::fs::read_dir(&cfg.out_dir)? {
                    let entry = entry?;
                    if let Some(name) = entry.file_name().to_str()
                        && shard_index(name, &prefix).is_some_and(|idx| idx >= chunk_count)
                    {
                        remove_if_present(&entry.path())?;
                    }
                }
            }
        }
        ChipFormat::SafeTensorsDir | ChipFormat::GeoTiffDir => {
            let mut not_emitted = HashSet::new();
            let mut todo = Vec::new();
            for p in &ordered {
                if resume
                    && expected_patch_files(&p.patch_id, cfg)
                        .iter()
                        .all(|name| cfg.out_dir.join(name).is_file())
                {
                    summary.patches_skipped_resume += 1;
                    continue;
                }
                todo.push(p.clone());
            }

            // Stream directory outputs incrementally so peak RAM stays O(concurrency) instead of
            // buffering every pending patch in memory.
            let mut st = rt.eval_stream(todo, concurrency, concurrency);

            while let Some((patch_id, res)) = st.next().await {
                summary.patches_processed += 1;
                if replacement.is_some() && !matches!(res, Ok(Some(_))) {
                    not_emitted.insert(patch_id.clone());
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
            if replacement.is_some() {
                clean_directory(cfg, patches, cfg.format.as_str(), &not_emitted)?;
            }
        }
    }

    if let Some(current) = replacement {
        ResumeState::Resumable(current).write(&fp_path)?;
    }
    Ok(summary)
}

fn chip_geotiff_nodata(m: &EvaluatedModality) -> Option<f32> {
    // Nodata was applied before conversion to f32. A valid sample can now
    // round to the sentinel, or be close enough for GDAL's float mask test.
    if let Some(nd) = m.nodata.map(|v| v as f32) {
        let collides =
            |&v: &f32| v.is_finite() && (v - nd).abs() <= 2.0 * f32::EPSILON * (v + nd).abs();
        if nd.is_nan() || (nd.is_finite() && !m.data_f32.iter().any(collides)) {
            return Some(nd);
        }
    }

    // A dataset mask takes precedence over per-band nodata in GDAL. Use
    // tagged NaNs if a missing sample shares a pixel with a valid band.
    let partial = m.channels > 1
        && m.data_f32.chunks_exact(m.valid_mask.len()).any(|band| {
            band.iter()
                .zip(&m.valid_mask)
                .any(|(&v, &valid)| valid != 0 && !v.is_finite())
        });
    partial.then_some(f32::NAN)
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
        return Err(MlError::InvalidArgument(format!(
            "invalid modality shape for {:?}",
            m.name
        )));
    }
    let fill = chip_geotiff_nodata(m);
    let mask = fill.is_none() && m.valid_mask.contains(&0);
    let nodata = fill.map(|v| f64::from(v).to_string());
    // A chunky uncompressed TIFF lets the internal-mask encoder read directly
    // from a single strip, with the final plane supplying pixel validity.
    let options = if mask {
        Default::default()
    } else {
        chip_tiff_options()
    };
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
                    let value = match fill {
                        Some(nd) if valid == 0 || !value.is_finite() => nd,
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
        BurnedLabels::I32 {
            data,
            width,
            height,
        } => (
            GeoTiffSample::I32,
            1,
            *width,
            *height,
            i32_slice_to_le_bytes(data),
        ),
        BurnedLabels::U32 {
            data,
            width,
            height,
        } => (
            GeoTiffSample::U32,
            1,
            *width,
            *height,
            u32_slice_to_le_bytes(data),
        ),
        BurnedLabels::FractionalF32 {
            data,
            classes,
            width,
            height,
        } => (
            GeoTiffSample::F32,
            *classes,
            *width,
            *height,
            f32_slice_to_le_bytes(data),
        ),
    };

    if (width, height) != (patch.width, patch.height) {
        return Err(MlError::InvalidArgument(
            "label dimensions differ from patch".into(),
        ));
    }
    encode_chip_geotiff(
        patch,
        sample,
        bands,
        None,
        GeoTiffLayout::Planar,
        chip_tiff_options(),
        |dst| dst.extend_from_slice(&raw_bytes),
    )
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
    let bands = u16::try_from(bands).map_err(|_| {
        MlError::InvalidArgument(format!("band count {bands} exceeds GeoTIFF u16 limit"))
    })?;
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
    validate_modality_names(ep.modalities.iter().map(|m| m.name.as_str()))?;
    if let Some(primary) = ep.modalities.first() {
        write_atomic(
            &out_dir.join(format!("{pid}.{ext}")),
            &encode_mod(&ep.patch, primary)?,
        )?;
    }
    for extra in ep.modalities.iter().skip(1) {
        write_atomic(
            &out_dir.join(format!("{pid}.{}.{ext}", extra.name)),
            &encode_mod(&ep.patch, extra)?,
        )?;
    }
    if let Some(ref lbl) = ep.label {
        write_atomic(
            &out_dir.join(format!("{pid}.mask.{ext}")),
            &encode_lbl(&ep.patch, lbl)?,
        )?;
    }
    let meta = encode_sidecar(ep, Some(format))?;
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
    S: CogBlockStore + ByteStore + Clone + 'static,
    W: Write,
{
    let (rt, ordered) = ChipRuntime::prepare(store, patches, cfg).await?;
    let concurrency = cfg.concurrency.max(1);
    let prefetch = cfg.prefetch.max(1).min(concurrency * 4);

    let mut tw = TarWriter::new(writer);
    let mut summary = ChipSummary::default();

    // Bounded ordered lookahead stream preserves deterministic patch order while overlapping fetches.
    let mut st = rt.eval_stream(ordered, prefetch, concurrency);

    while let Some((patch_id, res)) = st.next().await {
        summary.patches_processed += 1;
        match res {
            Ok(Some(ep)) => {
                write_patch_to_tar(&mut tw, &ep)?;
                tw.flush()?;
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

    tw.finish()?;
    Ok(summary)
}

#[cfg(test)]
mod tests;
