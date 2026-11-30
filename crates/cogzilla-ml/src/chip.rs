//! `cogzilla-ml chip` and `cogzilla-ml pipe` — multi-modal `GeoBox` co-registration,
//! on-the-fly vector label burning, atomic `--resume`, DDP `--shard` partitioning, and
//! zero-disk WebDataset `.tar` streaming to `stdout`.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use cogzilla_catalog::{
    GeoparquetCatalog, GeoparquetOptions, InMemoryCatalog, SceneCatalog, SceneEntry,
    is_geoparquet_catalog_uri, load_catalog_json_str, wgs84_bbox_to_3857,
};
use cogzilla_io::zones::ZoneFeature;
use cogzilla_io::{ByteStore, CogStore};
use cogzilla_kernel::geotiff::{
    GeoTiffCompression, GeoTiffWriteOptions, write_geotiff_typed_f32_chw_with_options,
};
use cogzilla_kernel::render::tensor::{
    SafeTensorDtype, TarWriter, TensorEntry, encode_safetensors, f32_slice_to_le_bytes,
    i32_slice_to_le_bytes, u32_slice_to_le_bytes,
};
use cogzilla_kernel::{ExprProgram, SpeckleAlgorithm};
use cogzilla_proj::CrsModel;
use cogzilla_raster::SampleType;
use cogzilla_tiler::{
    BandSelection, CogBlockStore, CogReader, DatasetReader, MosaicQuery, MosaicReader,
    RasterBuffer, RasterMask, ReadOpts, StacReader, TilerContext, ZarrByteStore, ZarrCaches,
    ZarrOpenOpts, ZarrReader, lookup_algorithm,
};
use cogzilla_zonal::{BurnMerge, BurnMode, BurnedLabels, burn_zones_to_grid};
use futures_util::future::try_join_all;
use futures_util::stream::{self, StreamExt};
use serde_json::json;

use crate::MlError;
use crate::manifest::{ManifestPatch, write_atomic};
use crate::morton::{SplitMix64, belongs_to_shard, parse_shard_spec};
use crate::recipe::{DatasetRecipe, LabelSpec, ModalitySpec, parse_resample_mode};
use crate::zones_loader::load_zone_features;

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
            concurrency: 16,
            prefetch: 32,
        }
    }
}

/// Summary returned by [`run_chip_with_store`] / [`run_pipe_with_store`].
#[derive(Debug, Clone, Default)]
pub struct ChipSummary {
    pub patches_processed: usize,
    pub patches_emitted: usize,
    pub patches_skipped_valid: usize,
    pub patches_skipped_resume: usize,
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
    let gbox = patch.to_geobox()?;
    let w = gbox.width as usize;
    let h = gbox.height as usize;

    // Fetch all modalities concurrently in one wave.
    let futs = recipe.modalities.iter().map(|m| {
        let ctx_c = ctx.clone();
        let zc = zarr_caches.clone();
        let gb = gbox.clone();
        let patch_scenes = patch.scene_ids.clone();
        let patch_ts = patch.timestamp.clone();
        let m_cloned = m.clone();
        async move { fetch_modality(ctx_c, zc, &m_cloned, &gb, &patch_scenes, patch_ts.as_deref()).await }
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
        Some(burn_labels_for_geobox(&gbox, feats, src_crs, spec)?)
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
    gbox: &cogzilla_tms::GeoBox,
    patch_scenes: &[String],
    patch_timestamp: Option<&str>,
) -> Result<EvaluatedModality, MlError>
where
    S: CogBlockStore + ByteStore + ZarrByteStore + Clone + 'static,
{
    let resample = parse_resample_mode(&spec.resample)?;
    let kind = spec.kind.trim().to_ascii_lowercase();

    if kind == "zarr" {
        let mut zopts = ZarrOpenOpts::default_pinned();
        if let Some(ts) = patch_timestamp {
            zopts.sel.push(format!("time={ts}"));
        }
        let reader = ZarrReader::open(
            &ctx.store,
            &zarr_caches,
            None,
            None,
            &spec.uri,
            spec.variable.as_deref(),
            None,
            &zopts,
        )
        .await?;
        let opts = ReadOpts {
            bands: if spec.bands.is_empty() {
                BandSelection::All
            } else {
                BandSelection::Indices(spec.bands.clone())
            },
            resample,
            unscale: spec.unscale,
            nodata_override: spec.nodata,
            return_mask: true,
            ..Default::default()
        };
        let buf = reader.read(gbox, &opts).await?;
        return raster_buffer_to_evaluated(&spec.name, &buf);
    }

    if kind == "stac" {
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
            spec.nodata.map(|v| v as f32),
        )
        .await?;
        let bands = build_band_selection(spec, false)?;
        let opts = ReadOpts {
            bands,
            resample,
            unscale: spec.unscale,
            nodata_override: spec.nodata,
            return_mask: true,
            ..Default::default()
        };
        let buf = reader.read(gbox, &opts).await?;
        return raster_buffer_to_evaluated(&spec.name, &buf);
    }

    if kind == "mosaic" {
        let catalog = open_mosaic_catalog(&ctx.store, spec, gbox, patch_scenes).await?;
        let query = MosaicQuery {
            assets: spec.assets.clone(),
            ..MosaicQuery::default()
        };
        let reader = MosaicReader::new(ctx, catalog, query);
        let bands = build_band_selection(spec, true)?;
        let opts = ReadOpts {
            bands,
            resample,
            unscale: spec.unscale,
            nodata_override: spec.nodata,
            return_mask: true,
            ..Default::default()
        };
        let buf = reader.read(gbox, &opts).await?;
        return raster_buffer_to_evaluated(&spec.name, &buf);
    }

    // COG / DEM / SAR / Expr
    let reader = CogReader::open(ctx, &spec.uri).await?;
    let bands = build_band_selection(spec, true)?;
    let opts = ReadOpts {
        bands,
        resample,
        unscale: spec.unscale,
        nodata_override: spec.nodata,
        return_mask: true,
        ..Default::default()
    };
    let buf = reader.read(gbox, &opts).await?;
    raster_buffer_to_evaluated(&spec.name, &buf)
}

fn build_band_selection(spec: &ModalitySpec, allow_expr: bool) -> Result<BandSelection, MlError> {
    if allow_expr && let Some(ref expr_str) = spec.expression {
        let prog = ExprProgram::compile(expr_str).map_err(|e| {
            MlError::InvalidArgument(format!("invalid expression {expr_str:?}: {e}"))
        })?;
        Ok(BandSelection::Expr(prog))
    } else if let Some(ref sar_f) = spec.sar_filter {
        let algo = parse_speckle_algo(sar_f)?;
        let indices = if spec.bands.is_empty() {
            vec![1]
        } else {
            spec.bands.clone()
        };
        Ok(BandSelection::Speckle {
            bands_1based: indices,
            algorithm: algo,
            post: None,
        })
    } else if spec.bands.is_empty() {
        Ok(BandSelection::All)
    } else {
        Ok(BandSelection::Indices(spec.bands.clone()))
    }
}

async fn open_mosaic_catalog<S: ByteStore>(
    store: &S,
    spec: &ModalitySpec,
    gbox: &cogzilla_tms::GeoBox,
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

/// Resolve a SAR speckle filter name or alias using the authoritative `cogzilla-tiler` algorithm
/// registry so default `window`, `looks`, and `to_db` parameters stay in lockstep with the server
/// and WASM crates.
pub fn parse_speckle_algo(s: &str) -> Result<SpeckleAlgorithm, MlError> {
    let trimmed = s.trim();
    let def = lookup_algorithm(trimmed).ok_or_else(|| {
        MlError::InvalidArgument(format!("unsupported SAR speckle filter {trimmed:?}"))
    })?;
    let meta = def.to_metadata_json();
    let params = &meta["parameters"];
    let window = params["window"]["default"]
        .as_u64()
        .and_then(|v| u8::try_from(v).ok())
        .ok_or_else(|| {
            MlError::InvalidArgument(format!("unsupported SAR speckle filter {trimmed:?}"))
        })?;
    let looks = params["looks"]["default"]
        .as_f64()
        .map(|v| v as f32)
        .ok_or_else(|| {
            MlError::InvalidArgument(format!("unsupported SAR speckle filter {trimmed:?}"))
        })?;
    let to_db = params["to_db"]["default"].as_bool().ok_or_else(|| {
        MlError::InvalidArgument(format!("unsupported SAR speckle filter {trimmed:?}"))
    })?;
    def.id
        .to_speckle_algorithm(window, looks, to_db)
        .ok_or_else(|| {
            MlError::InvalidArgument(format!("unsupported SAR speckle filter {trimmed:?}"))
        })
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
    gbox: &cogzilla_tms::GeoBox,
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
    match lbl {
        BurnedLabels::I32 {
            data,
            width,
            height,
        } => {
            let bytes = i32_slice_to_le_bytes(data);
            let shape = [*height as usize, *width as usize];
            Ok(encode_safetensors(
                &[TensorEntry {
                    name: "label",
                    dtype: SafeTensorDtype::I32,
                    shape: &shape,
                    data: &bytes,
                }],
                &meta,
            )?)
        }
        BurnedLabels::U32 {
            data,
            width,
            height,
        } => {
            let bytes = u32_slice_to_le_bytes(data);
            let shape = [*height as usize, *width as usize];
            Ok(encode_safetensors(
                &[TensorEntry {
                    name: "label",
                    dtype: SafeTensorDtype::U32,
                    shape: &shape,
                    data: &bytes,
                }],
                &meta,
            )?)
        }
        BurnedLabels::FractionalF32 {
            data,
            classes,
            width,
            height,
        } => {
            let bytes = f32_slice_to_le_bytes(data);
            let shape = [*classes, *height as usize, *width as usize];
            Ok(encode_safetensors(
                &[TensorEntry {
                    name: "label",
                    dtype: SafeTensorDtype::F32,
                    shape: &shape,
                    data: &bytes,
                }],
                &meta,
            )?)
        }
    }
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

/// Write a single [`EvaluatedPatch`] into a [`TarWriter`] as WebDataset entries.
pub fn write_patch_to_tar<W: Write>(
    tw: &mut TarWriter<W>,
    ep: &EvaluatedPatch,
) -> Result<(), MlError> {
    let pid = &ep.patch.patch_id;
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
    let ordered = select_and_order_patches(patches, cfg.seed, cfg.shuffle, cfg.shard.as_deref())?;
    std::fs::create_dir_all(&cfg.out_dir)?;

    let ctx = Arc::new(TilerContext::new(store.clone(), 64 * 1024 * 1024));
    let zarr_caches = Arc::new(ZarrCaches::default());
    let loaded_labels = preload_labels(store, &cfg.recipe).await?;
    let mut summary = ChipSummary::default();

    match cfg.format {
        ChipFormat::WebDatasetTar => {
            let shard_size = cfg.shard_size.max(1);
            for (shard_idx, chunk) in ordered.chunks(shard_size).enumerate() {
                let final_path = cfg.out_dir.join(format!("shard-{shard_idx:05}.tar"));
                if cfg.resume && final_path.exists() {
                    summary.patches_skipped_resume += chunk.len();
                    continue;
                }
                let part_path = cfg.out_dir.join(format!("shard-{shard_idx:05}.tar.part"));
                let evaluated = eval_chunk_bounded(
                    ctx.clone(),
                    zarr_caches.clone(),
                    chunk,
                    &cfg.recipe,
                    loaded_labels.as_ref(),
                    cfg.min_valid,
                    cfg.concurrency,
                )
                .await?;

                let file = std::fs::File::create(&part_path)?;
                let mut tw = TarWriter::new(std::io::BufWriter::new(file));
                let mut emitted_in_shard = 0usize;
                for item in evaluated {
                    summary.patches_processed += 1;
                    match item {
                        Some(ep) => {
                            write_patch_to_tar(&mut tw, &ep)?;
                            emitted_in_shard += 1;
                            summary.patches_emitted += 1;
                        }
                        None => {
                            summary.patches_skipped_valid += 1;
                        }
                    }
                }
                if emitted_in_shard > 0 {
                    tw.finish()?;
                    std::fs::rename(&part_path, &final_path)?;
                    summary.shards_written += 1;
                } else {
                    drop(tw);
                    let _ = std::fs::remove_file(&part_path);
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
                if cfg.resume && data_path.exists() && json_path.exists() {
                    summary.patches_skipped_resume += 1;
                    continue;
                }
                todo.push(p.clone());
            }

            let evaluated = eval_chunk_bounded(
                ctx,
                zarr_caches,
                &todo,
                &cfg.recipe,
                loaded_labels.as_ref(),
                cfg.min_valid,
                cfg.concurrency,
            )
            .await?;

            for item in evaluated {
                summary.patches_processed += 1;
                let Some(ep) = item else {
                    summary.patches_skipped_valid += 1;
                    continue;
                };
                write_dir_patch(&cfg.out_dir, &ep, cfg.format)?;
                summary.patches_emitted += 1;
            }
        }
    }

    Ok(summary)
}

fn write_dir_patch(out_dir: &Path, ep: &EvaluatedPatch, format: ChipFormat) -> Result<(), MlError> {
    let pid = &ep.patch.patch_id;
    match format {
        ChipFormat::SafeTensorsDir => {
            if let Some(primary) = ep.modalities.first() {
                let bytes = encode_modality_safetensors(&ep.patch, primary)?;
                write_atomic(&out_dir.join(format!("{pid}.safetensors")), &bytes)?;
            }
            for extra in ep.modalities.iter().skip(1) {
                let bytes = encode_modality_safetensors(&ep.patch, extra)?;
                write_atomic(&out_dir.join(format!("{pid}.{}.safetensors", extra.name)), &bytes)?;
            }
            if let Some(ref lbl) = ep.label {
                let bytes = encode_label_safetensors(&ep.patch, lbl)?;
                write_atomic(&out_dir.join(format!("{pid}.mask.safetensors")), &bytes)?;
            }
        }
        ChipFormat::GeoTiffDir => {
            if let Some(primary) = ep.modalities.first() {
                let bounds = ep.patch.native_bounds();
                let opts = GeoTiffWriteOptions {
                    compression: GeoTiffCompression::Deflate,
                    tile_size: Some(256),
                    overviews: false,
                    ..Default::default()
                };
                let raw_bytes = f32_slice_to_le_bytes(&primary.data_f32);
                let alpha_f32: Vec<f32> = primary
                    .valid_mask
                    .iter()
                    .map(|&v| if v != 0 { 1.0 } else { 0.0 })
                    .collect();
                let tif = write_geotiff_typed_f32_chw_with_options(
                    &raw_bytes,
                    primary.width as u32,
                    primary.height as u32,
                    SampleType::Float32,
                    Some(&alpha_f32),
                    bounds,
                    ep.patch.epsg,
                    false,
                    primary.nodata,
                    |v| v,
                    opts,
                );
                write_atomic(&out_dir.join(format!("{pid}.tif")), &tif)?;
            }
        }
        ChipFormat::WebDatasetTar => unreachable!(),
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
    let ordered = select_and_order_patches(patches, cfg.seed, cfg.shuffle, cfg.shard.as_deref())?;
    let ctx = Arc::new(TilerContext::new(store.clone(), 64 * 1024 * 1024));
    let zarr_caches = Arc::new(ZarrCaches::default());
    let loaded_labels = preload_labels(store, &cfg.recipe).await?;
    let recipe = Arc::new(cfg.recipe.clone());
    let min_valid = cfg.min_valid;
    let prefetch = cfg.prefetch.max(1).min(cfg.concurrency.max(1) * 4);

    let mut tw = TarWriter::new(writer);
    let mut summary = ChipSummary::default();

    // Bounded ordered lookahead stream preserves deterministic patch order while overlapping fetches.
    let mut st = stream::iter(ordered.into_iter().map(move |patch| {
        let ctx_c = ctx.clone();
        let zc = zarr_caches.clone();
        let rec = recipe.clone();
        let lbl = loaded_labels.clone();
        async move { evaluate_patch(ctx_c, zc, &patch, &rec, lbl.as_ref(), min_valid).await }
    }))
    .buffered(prefetch);

    while let Some(res) = st.next().await {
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

async fn eval_chunk_bounded<S>(
    ctx: Arc<TilerContext<S>>,
    zarr_caches: Arc<ZarrCaches>,
    patches: &[ManifestPatch],
    recipe: &DatasetRecipe,
    loaded_labels: Option<&LoadedLabels>,
    min_valid: f64,
    concurrency: usize,
) -> Result<Vec<Option<EvaluatedPatch>>, MlError>
where
    S: CogBlockStore + ByteStore + ZarrByteStore + Clone + 'static,
{
    let rec = Arc::new(recipe.clone());
    let lbl = loaded_labels.cloned();
    let results: Vec<Result<Option<EvaluatedPatch>, MlError>> =
        stream::iter(patches.iter().cloned().map(move |patch| {
            let ctx_c = ctx.clone();
            let zc = zarr_caches.clone();
            let rec_c = rec.clone();
            let lbl_c = lbl.clone();
            async move { evaluate_patch(ctx_c, zc, &patch, &rec_c, lbl_c.as_ref(), min_valid).await }
        }))
        .buffered(concurrency.max(1))
        .collect()
        .await;

    let mut out = Vec::with_capacity(results.len());
    for r in results {
        out.push(r?);
    }
    Ok(out)
}
