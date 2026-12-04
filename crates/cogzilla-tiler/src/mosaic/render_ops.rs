//! Mosaic tile rendering, scene opening, and pixel-selection compositing helpers.

use std::sync::Arc;

use bytes::{Bytes, BytesMut};
use cogzilla_kernel::pixel_selection::{Fold, Selected, Selection};
use cogzilla_io::OpenedCog;
use cogzilla_kernel::{ColorFormula, CustomColormap, OutputFormat, ResampleMode};
use cogzilla_proj::CrsModel;
use cogzilla_raster::SampleType;
use cogzilla_zonal::PolygonMask;
use futures_util::stream::{FuturesOrdered, StreamExt};

use crate::array_type::{DtypeRule, wider_type};
use crate::bbox::render_crs_bbox_style_with_ortho;
use crate::block_store::{CogBlockStore, next_block_store_cog_id};
use crate::cog::{TileDispatch, TilerContext, block_in_place_if_multithread};
use crate::plan::RenderStyle;
use crate::encode::{encode_mosaic_rgba_output, encode_rgba_output};
use crate::error::{TilerError, asset_fetch_error};
use crate::geo::web_mercator_buffered_3857_bbox;
use crate::mosaic::engine::{
    catalog_err_to_tiler, composite_float_first, composite_rgba_first, is_skippable_scene_error,
    on_one_grid,
};
use crate::mosaic::gpu::FoldGpuExt;
use crate::ortho::OrthoOptions;
use crate::stac::multi_asset::render_multi_asset_bbox_with_ortho;

/// Hard memory budget (64 MiB) for `pixel_selection=median`, which must buffer
/// per-scene planes in order to compute exact per-pixel medians.
pub const MAX_MEDIAN_BUFFER_BYTES: usize = 64 * 1024 * 1024;

/// Paint a composited [`Selected`] raster into an RGBA byte buffer using `bands`, optional
/// per-band numeric rescales, colormap, custom LUT, and color formula.
pub fn paint_selected(
    mut selected: Selected,
    pixels: usize,
    bands: &RenderStyle,
    rescales: &[(f32, f32)],
    colormap: cogzilla_kernel::ColormapName,
    custom: Option<&CustomColormap>,
    formula: Option<&ColorFormula>,
) -> Vec<u8> {
    use crate::style::paint::{self, Paint};

    let three = selected.bands >= 3;
    let paint = match (Paint::of(bands), bands) {
        (Some(p @ (Paint::Rgb { .. } | Paint::Lupton(_))), _) if three => p,
        (Some(p @ Paint::Gray { .. }), _) if !three => p,
        (_, RenderStyle::ExprRgb { rescale_min, rescale_max, .. }) if three => {
            Paint::Rgb { min: *rescale_min, max: *rescale_max }
        }
        (_, RenderStyle::MultiBand { .. }) if three && !rescales.is_empty() => {
            let r0 = rescales[0];
            let r1 = rescales.get(1).copied().unwrap_or(r0);
            let r2 = rescales.get(2).copied().unwrap_or(r0);
            Paint::Rgb { min: [r0.0, r1.0, r2.0], max: [r0.1, r1.1, r2.1] }
        }
        (_, RenderStyle::MultiBand { .. }) if !three && !rescales.is_empty() => {
            let (min, max) = rescales[0];
            Paint::Gray { min, max, colormap }
        }
        _ if three => Paint::Rgb { min: [0.0; 3], max: [255.0; 3] },
        _ => Paint::Gray { min: 0.0, max: 255.0, colormap },
    };
    if three {
        selected.bands = 3;
        let mut rgba = paint.rgba(&selected, pixels);
        if let Some(f) = formula {
            f.apply_buffer_in_place(&mut rgba, 4);
        }
        return rgba;
    }
    if let (Some(custom), Paint::Gray { min, max, .. }) = (custom, paint) {
        let inv = 255.0 / cogzilla_kernel::safe_rescale_denom(min, max);
        let mut rgba = vec![0u8; pixels * 4];
        for (px, v) in rgba.chunks_exact_mut(4).zip(&selected.values) {
            if v.is_finite() {
                px.copy_from_slice(&custom.lookup(*v, min, inv));
            }
        }
        if let Some(f) = formula {
            f.apply_buffer_in_place(&mut rgba, 4);
        }
        return rgba;
    }
    match formula {
        Some(f) => paint.rgba_through(&selected, pixels, &paint::formula_levels(f)),
        None => paint.rgba(&selected, pixels),
    }
}

pub fn default_raw_band_count(bands: &RenderStyle, pixel_selection: Selection) -> usize {
    if pixel_selection == Selection::Count {
        return 1;
    }
    let raw_nb = bands.output_bands();
    if pixel_selection.by_last_band() {
        raw_nb.saturating_sub(1).max(1)
    } else {
        raw_nb
    }
}

pub fn reads_whole_numbers(unscale: bool, bands: &RenderStyle, sample_type: SampleType) -> bool {
    !unscale
        && matches!(
            bands,
            RenderStyle::SingleBand { .. } | RenderStyle::Rgb { .. } | RenderStyle::MultiBand { .. }
        )
        && sample_type.storable_range().is_some()
}

fn style_is_full_identity_bands(style: &RenderStyle, data_bands: u16) -> bool {
    match style {
        RenderStyle::SingleBand { band_1based: 1, .. } => data_bands == 1,
        RenderStyle::Rgb {
            bands_1based: [1, 2, 3],
            ..
        } => data_bands == 3,
        RenderStyle::MultiBand { bands_1based } => {
            bands_1based.len() == usize::from(data_bands)
                && bands_1based
                    .iter()
                    .enumerate()
                    .all(|(i, &b)| usize::from(b) == i + 1)
        }
        _ => false,
    }
}

pub fn scene_data_bands_and_dtype(cogs: &[Arc<OpenedCog>]) -> (u16, SampleType) {
    if cogs.len() == 1 {
        let full = cogs[0].index.full_res();
        let db = if cogzilla_codec::alpha_channel_index(
            full.samples_per_pixel as usize,
            &full.extra_samples,
        )
        .is_some()
        {
            full.samples_per_pixel.saturating_sub(1).max(1)
        } else {
            full.samples_per_pixel
        };
        (db, full.sample_type)
    } else {
        let st = cogs
            .iter()
            .map(|c| c.index.full_res().sample_type)
            .reduce(wider_type)
            .unwrap_or(SampleType::Float32);
        (cogs.len().min(u16::MAX as usize) as u16, st)
    }
}

/// Concurrently probe scene headers (bounded to 8 in-flight opens) to widen an optional
/// initial sample type before choosing `f32` vs `f64` or 16-bit PNG output formats.
/// Callers should cap the number of scenes before flattening into `uris`.
pub async fn prescan_widest_sample_type<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    uris: Vec<String>,
    initial: Option<SampleType>,
) -> Option<SampleType> {
    let mut rule = initial.map_or(DtypeRule::empty(), DtypeRule::of);
    let mut stream = futures_util::stream::iter(uris)
        .map(|href| async move { tiler.open_cog(&href).await })
        .buffer_unordered(8);
    while let Some(res) = stream.next().await {
        if let Ok(cog) = res {
            rule.insert(cog.index.full_res().sample_type);
        }
    }
    rule.resolve()
}

pub async fn open_scene_cogs<S: CogBlockStore>(
    store: &S,
    scene: &[String],
    nodata: Option<f64>,
) -> Result<Vec<Arc<OpenedCog>>, TilerError> {
    if scene.is_empty() {
        return Err(TilerError::BadRequest(
            "missing required 'url' parameter".to_string(),
        ));
    }
    if scene.len() > 16 {
        return Err(TilerError::BadRequest(format!(
            "too many 'url' parameters ({}; max 16)",
            scene.len()
        )));
    }
    if scene.len() == 1 {
        let cog = store
            .open_cog(&scene[0], next_block_store_cog_id())
            .await
            .map_err(|e| asset_fetch_error(&scene[0], e))?;
        return Ok(vec![store.with_nodata(&cog, nodata)]);
    }
    let mut js = tokio::task::JoinSet::new();
    for (idx, u) in scene.iter().enumerate() {
        let s = store.clone();
        let url = u.clone();
        js.spawn(async move {
            let res = s
                .open_cog(&url, next_block_store_cog_id())
                .await
                .map_err(|e| asset_fetch_error(&url, e));
            (idx, res)
        });
    }
    let mut slots: Vec<Option<Arc<OpenedCog>>> = vec![None; scene.len()];
    let mut first_err: Option<(usize, TilerError)> = None;
    while let Some(res) = js.join_next().await {
        match res {
            Ok((idx, Ok(cog))) => slots[idx] = Some(store.with_nodata(&cog, nodata)),
            Ok((_, Err(e))) if e.is_fatal() => return Err(e),
            Ok((idx, Err(e))) => {
                if first_err.as_ref().is_none_or(|(best, _)| idx < *best) {
                    first_err = Some((idx, e));
                }
            }
            Err(e) => {
                first_err.get_or_insert((
                    usize::MAX,
                    TilerError::BadGateway(format!("scene open task failed: {e}")),
                ));
            }
        }
    }
    if let Some((_, err)) = first_err {
        return Err(err);
    }
    Ok(slots.into_iter().flatten().collect())
}

pub async fn open_first_mosaic_scene_cogs<S: CogBlockStore>(
    store: &S,
    scenes: &[Vec<String>],
) -> Result<Vec<Arc<OpenedCog>>, TilerError> {
    let mut last_err: Option<TilerError> = None;
    for scene in scenes.iter().take(16) {
        match open_scene_cogs(store, scene, None).await {
            Ok(cogs) => return Ok(cogs),
            Err(e) if is_skippable_scene_error(&e) => last_err = Some(e),
            Err(e) => return Err(e),
        }
    }
    Err(last_err
        .unwrap_or_else(|| TilerError::BadGateway("mosaic contains no readable scenes".into())))
}

/// Open one scene's COGs using the unified mosaic error policy: skippable per-scene errors
/// record the scene URLs (if `failed_out` is provided) and return `Ok(None)`, while fatal
/// or request-level errors (`BadRequest`, `PayloadTooLarge`, etc.) propagate immediately.
pub(crate) async fn try_open_scene_cogs<S: CogBlockStore>(
    store: &S,
    scene: &[String],
    nodata: Option<f64>,
    failed_out: Option<&mut Vec<String>>,
    last_err: &mut Option<TilerError>,
) -> Result<Option<Vec<Arc<OpenedCog>>>, TilerError> {
    match open_scene_cogs(store, scene, nodata).await {
        Ok(cogs) => Ok(Some(cogs)),
        Err(e) if is_skippable_scene_error(&e) => {
            if let Some(failed) = failed_out {
                failed.extend(scene.iter().cloned());
            }
            *last_err = Some(e);
            Ok(None)
        }
        Err(e) => Err(e),
    }
}

/// Outcome of rendering one scene inside a mosaic loop.
pub(crate) enum SceneRenderStep {
    Rendered(Bytes),
    OutOfBounds,
    Skipped,
}

/// Classify a per-scene render result using the unified mosaic error policy.
pub(crate) fn classify_scene_render_result(
    res: Result<Bytes, TilerError>,
    scene: &[String],
    failed_out: Option<&mut Vec<String>>,
    last_err: &mut Option<TilerError>,
) -> Result<SceneRenderStep, TilerError> {
    match res {
        Ok(bytes) => Ok(SceneRenderStep::Rendered(bytes)),
        Err(TilerError::NotFound(_)) => Ok(SceneRenderStep::OutOfBounds),
        Err(e) if is_skippable_scene_error(&e) => {
            if let Some(failed) = failed_out {
                failed.extend(scene.iter().cloned());
            }
            *last_err = Some(e);
            Ok(SceneRenderStep::Skipped)
        }
        Err(e) => Err(e),
    }
}

pub(crate) struct RawSceneFoldParams<'a> {
    pub(crate) raw: &'a [u8],
    pub(crate) score_raw: Option<&'a [u8]>,
    pub(crate) n_px: usize,
    pub(crate) method: Selection,
    pub(crate) integer: bool,
    pub(crate) absent: f32,
    pub(crate) quality_expr: Option<&'a str>,
    pub(crate) limit_hint: &'a str,
}

/// Validate, lazily initialize, check memory budgets, and fold one raw `f32` CHW scene
/// into `fold`. Returns `Ok(true)` if the scene was added or `Ok(false)` if its shape
/// did not match.
pub(crate) fn push_raw_f32_scene_to_fold(
    fold: &mut Option<Fold>,
    taken: &mut usize,
    p: &RawSceneFoldParams<'_>,
) -> Result<bool, TilerError> {
    let RawSceneFoldParams {
        raw,
        score_raw,
        n_px,
        method,
        integer,
        absent,
        quality_expr,
        limit_hint,
    } = *p;
    if n_px == 0 || !raw.len().is_multiple_of(n_px * 4) {
        return Ok(false);
    }
    let nb = raw.len() / (n_px * 4);
    if nb == 0 {
        return Ok(false);
    }
    let score_pair = match score_raw {
        Some(sr) if method.accepts_quality_expr() => {
            if !sr.len().is_multiple_of(n_px * 4) {
                return Ok(false);
            }
            let snb = sr.len() / (n_px * 4);
            if snb == 0 {
                return Ok(false);
            }
            Some((sr, snb))
        }
        _ => None,
    };
    let score_nb = score_pair.map_or(nb, |(_, snb)| snb);
    let f = match fold {
        Some(f) => f,
        None => {
            if method.by_last_band() && nb < 2 {
                return Err(TilerError::BadRequest(
                    "pixel_selection by the last band needs at least two bands".into(),
                ));
            }
            Fold::<f32>::check_working_limit(
                method,
                nb,
                n_px,
                MAX_MEDIAN_BUFFER_BYTES,
                limit_hint,
            )
            .map_err(catalog_err_to_tiler)?;
            fold.insert(
                Fold::try_new_with_score_bands(method, nb, score_nb, n_px, integer, quality_expr)
                    .map_err(catalog_err_to_tiler)?
                    .absent_as(absent),
            )
        }
    };
    if f.bands() != nb || (score_pair.is_some() && f.score_bands() != score_nb) {
        return Ok(false);
    }
    if !integer {
        f.set_non_integer();
    }
    *taken += 1;
    Fold::<f32>::check_held_limit(
        method,
        *taken,
        nb,
        n_px,
        MAX_MEDIAN_BUFFER_BYTES,
        limit_hint,
    )
    .map_err(catalog_err_to_tiler)?;
    if let Some((sr, _)) = score_pair {
        let score_vals: Vec<f32> = sr
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        f.add_with_score_planes(
            raw.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)),
            &score_vals,
        );
    } else {
        f.add_le_bytes(raw);
    }
    Ok(true)
}

pub(crate) struct RawSceneFoldF64Params<'a> {
    pub(crate) raw: &'a [u8],
    pub(crate) score_raw: Option<&'a [u8]>,
    pub(crate) expected_nb: usize,
    pub(crate) n_px: usize,
    pub(crate) method: Selection,
    pub(crate) integer: bool,
    pub(crate) absent: f64,
    pub(crate) quality_expr: Option<&'a str>,
    pub(crate) limit_hint: &'a str,
}

/// Validate, lazily initialize, check memory budgets, and fold one raw `f64` (or fallback `f32`)
/// CHW scene into `fold`. Returns `Ok(true)` if the scene was added or `Ok(false)` if its shape
/// did not match.
pub(crate) fn push_raw_f64_scene_to_fold(
    fold: &mut Option<Fold<f64>>,
    taken: &mut usize,
    p: &RawSceneFoldF64Params<'_>,
) -> Result<bool, TilerError> {
    let RawSceneFoldF64Params {
        raw,
        score_raw,
        expected_nb,
        n_px,
        method,
        integer,
        absent,
        quality_expr,
        limit_hint,
    } = *p;
    if n_px == 0 {
        return Ok(false);
    }
    let nb = expected_nb.max(1);
    crate::buffer::ChwShape::new(nb, 1, n_px).validate_byte_len(8, raw.len())?;
    let score_pair = match score_raw {
        Some(sr) if method.accepts_quality_expr() => {
            if !sr.len().is_multiple_of(n_px * 8) {
                return Ok(false);
            }
            let snb = sr.len() / (n_px * 8);
            if snb == 0 {
                return Ok(false);
            }
            Some((sr, snb))
        }
        _ => None,
    };
    let score_nb = score_pair.map_or(nb, |(_, snb)| snb);
    let f = match fold {
        Some(f) => f,
        None => {
            if method.by_last_band() && nb < 2 {
                return Err(TilerError::BadRequest(
                    "pixel_selection by the last band needs at least two bands".into(),
                ));
            }
            Fold::<f64>::check_working_limit(
                method,
                nb,
                n_px,
                MAX_MEDIAN_BUFFER_BYTES,
                limit_hint,
            )
            .map_err(catalog_err_to_tiler)?;
            fold.insert(
                Fold::<f64>::try_new_with_score_bands(
                    method,
                    nb,
                    score_nb,
                    n_px,
                    integer,
                    quality_expr,
                )
                .map_err(catalog_err_to_tiler)?
                .absent_as(absent),
            )
        }
    };
    if f.bands() != nb || (score_pair.is_some() && f.score_bands() != score_nb) {
        return Ok(false);
    }
    if !integer {
        f.set_non_integer();
    }
    *taken += 1;
    Fold::<f64>::check_held_limit(
        method,
        *taken,
        nb,
        n_px,
        MAX_MEDIAN_BUFFER_BYTES,
        limit_hint,
    )
    .map_err(catalog_err_to_tiler)?;
    if let Some((sr, _)) = score_pair {
        let score_vals: Vec<f64> = sr
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&c| f64::from_le_bytes(c))
            .collect();
        f.add_with_score_planes(
            raw.as_chunks::<8>().0.iter().map(|&c| f64::from_le_bytes(c)),
            &score_vals,
        );
    } else {
        f.add(raw.as_chunks::<8>().0.iter().map(|&c| f64::from_le_bytes(c)));
    }
    Ok(true)
}

/// Parameters for [`render_scene_crs_bbox`].
#[derive(Debug)]
pub struct SceneCrsBboxParams<'a> {
    pub cogs: &'a [Arc<OpenedCog>],
    pub bbox: [f64; 4],
    pub dst_crs: &'a CrsModel,
    pub out_w: u32,
    pub out_h: u32,
    pub poly_mask: Option<&'a PolygonMask>,
    pub bands: &'a RenderStyle,
    pub resample: ResampleMode,
    pub fmt: OutputFormat,
    pub nodata: Option<f64>,
    pub custom_lut: Option<&'a CustomColormap>,
    pub cf: Option<&'a ColorFormula>,
    pub return_mask: bool,
    pub unscale: bool,
}

pub async fn render_scene_crs_bbox<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    p: &SceneCrsBboxParams<'_>,
) -> Result<Bytes, TilerError> {
    let SceneCrsBboxParams {
        cogs,
        bbox,
        dst_crs,
        out_w,
        out_h,
        poly_mask,
        bands,
        resample,
        fmt,
        nodata,
        custom_lut,
        cf,
        return_mask,
        unscale,
    } = *p;
    if cogs.len() > 1 && !on_one_grid(cogs) {
        let slot_bands = vec![1u16; cogs.len()];
        let default_ortho = OrthoOptions::default();
        return render_multi_asset_bbox_with_ortho(
            tiler,
            cogs,
            &slot_bands,
            &crate::bbox::BboxRenderRequest {
                bbox,
                dst_crs,
                native_preview: false,
                width: out_w,
                height: out_h,
                poly_mask,
                style: bands,
                resample,
                format: fmt,
                nodata_override: nodata,
                custom_lut,
                color_formula: cf,
                return_mask,
                unscale,
                ortho: &default_ortho,
            },
        )
        .await;
    }
    render_crs_bbox_style_with_ortho(
        tiler,
        cogs,
        bbox,
        dst_crs,
        out_w,
        out_h,
        poly_mask,
        bands,
        resample,
        fmt,
        nodata,
        custom_lut,
        cf,
        return_mask,
        unscale,
        &OrthoOptions::default(),
    )
    .await
}

/// Request parameters needed by mosaic tile rendering and pixel selection.
#[derive(Debug, Clone)]
pub struct MosaicTileRenderOpts<'a> {
    pub pixel_selection: Selection,
    pub nodata: Option<f64>,
    pub buffer: f32,
    pub unscale: bool,
    pub return_mask: bool,
    pub bidx_empty: bool,
    pub has_expr: bool,
    pub has_algorithm: bool,
    pub has_custom_colormap: bool,
    pub colormap_explicit: bool,
    pub color_formula: Option<&'a ColorFormula>,
    pub quality_expr: Option<&'a str>,
}

/// Tile target & styling parameters for [`render_mosaic_scenes_styled`].
#[derive(Debug, Clone)]
pub struct MosaicTileSpec {
    pub tile: cogzilla_proj::TileCoord,
    pub tile_size: u32,
    pub style: RenderStyle,
    pub resample: ResampleMode,
    pub format: OutputFormat,
    pub unscale: bool,
}

/// Callbacks for [`render_mosaic_scenes_pixel_selection`].
pub struct MosaicPixelSelectionCallbacks<FUnscale, FLut, FResample, FPaint> {
    pub apply_unscale: FUnscale,
    pub resolve_lut: FLut,
    pub resolve_resample: FResample,
    pub paint_fn: FPaint,
}

impl<FUnscale, FLut, FResample, FPaint> std::fmt::Debug
    for MosaicPixelSelectionCallbacks<FUnscale, FLut, FResample, FPaint>
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MosaicPixelSelectionCallbacks")
            .finish_non_exhaustive()
    }
}

pub async fn render_mosaic_scenes_pixel_selection<S: CogBlockStore, FUnscale, FLut, FResample, FPaint>(
    tiler: &TilerContext<S>,
    scenes: &[Vec<String>],
    treq: MosaicTileSpec,
    opts: &MosaicTileRenderOpts<'_>,
    failed_out: &mut Vec<String>,
    cb: MosaicPixelSelectionCallbacks<FUnscale, FLut, FResample, FPaint>,
) -> Result<Bytes, TilerError>
where
    FUnscale: Fn(&mut RenderStyle, &[Arc<OpenedCog>]),
    FLut: Fn(&OpenedCog, &RenderStyle) -> Result<Option<CustomColormap>, TilerError>,
    FResample: Fn(&OpenedCog) -> ResampleMode,
    FPaint: Fn(Selected, usize, &RenderStyle, Option<&CustomColormap>) -> Result<Vec<u8>, TilerError>,
{
    let MosaicPixelSelectionCallbacks {
        apply_unscale,
        resolve_lut,
        resolve_resample,
        paint_fn,
    } = cb;
    let scenes = &scenes[..scenes.len().min(64)];
    let out_dim = (treq.tile_size as f32 + 2.0 * opts.buffer).round() as u32;
    let bbox_3857 = web_mercator_buffered_3857_bbox(
        treq.tile.z,
        treq.tile.x,
        treq.tile.y,
        opts.buffer,
        treq.tile_size,
    );
    let n_px = (out_dim as usize) * (out_dim as usize);
    let mut first_lut: Option<CustomColormap> = None;

    let method = opts.pixel_selection;
    let wide_f64 =
        method != Selection::Count && matches!(treq.format, OutputFormat::RawF64 | OutputFormat::NpyF64);
    let mut fold: Option<Fold> = None;
    let mut fold_f64: Option<Fold<f64>> = None;
    let mut dtype_rule = DtypeRule::empty();
    let mut taken = 0usize;
    let mut any_ok = false;
    let mut last_err: Option<TilerError> = None;

    // Non-`First` pixel selections never early-exit, so pipeline up to `MOSAIC_SCENES_AHEAD`
    // scenes concurrently in `FuturesOrdered` while preserving 100% deterministic scene ordering
    // for `first_lut`, `resolve_lut` error ordering, tie-breaking, `failed_out`, and `last_err`.
    struct OpenedSceneOutcome {
        lut_info: (Arc<OpenedCog>, RenderStyle),
        step: Result<SceneRenderStep, TilerError>,
        score_raw: Option<Bytes>,
        dtype_rule: DtypeRule,
        integer: bool,
        absent: f64,
    }
    struct ScenePipelineOutcome {
        local_failed: Vec<String>,
        local_err: Option<TilerError>,
        opened: Option<Box<OpenedSceneOutcome>>,
    }

    let make_scene_fut = |scene_idx: usize| {
        let scene = &scenes[scene_idx];
        let apply_unscale = &apply_unscale;
        let resolve_resample = &resolve_resample;
        let treq_style = &treq.style;
        async move {
            let mut local_failed = Vec::new();
            let mut local_err: Option<TilerError> = None;
            let Some(cogs) = try_open_scene_cogs(
                &tiler.store,
                scene,
                opts.nodata,
                Some(&mut local_failed),
                &mut local_err,
            )
            .await?
            else {
                return Ok::<_, TilerError>(ScenePipelineOutcome {
                    local_failed,
                    local_err,
                    opened: None,
                });
            };
            let (data_bands, sample_type) = scene_data_bands_and_dtype(&cogs);
            let scene_dtype_rule: DtypeRule = cogs
                .iter()
                .map(|c| c.index.full_res().sample_type)
                .collect();
            let mut scene_bands = treq_style.clone();
            scene_bands.drop_terrain_nodata_height();
            if method.by_last_band()
                && opts.bidx_empty
                && !opts.has_expr
                && !opts.has_algorithm
                && data_bands >= 2
                && matches!(
                    scene_bands,
                    RenderStyle::SingleBand { .. } | RenderStyle::Rgb { .. }
                )
            {
                scene_bands = RenderStyle::MultiBand {
                    bands_1based: (1..=data_bands).collect(),
                };
            }
            if opts.unscale {
                apply_unscale(&mut scene_bands, &cogs);
            }
            let resample = resolve_resample(&cogs[0]);
            let fmt = if wide_f64 {
                OutputFormat::RawF64
            } else {
                OutputFormat::RawF32
            };
            let step = classify_scene_render_result(
                render_scene_crs_bbox(
                    tiler,
                    &SceneCrsBboxParams {
                        cogs: &cogs,
                        bbox: bbox_3857,
                        dst_crs: &CrsModel::Epsg3857,
                        out_w: out_dim,
                        out_h: out_dim,
                        poly_mask: None,
                        bands: &scene_bands,
                        resample,
                        fmt,
                        nodata: None,
                        custom_lut: None,
                        cf: None,
                        return_mask: opts.return_mask || scenes.len() > 1,
                        unscale: opts.unscale,
                    },
                )
                .await,
                scene,
                Some(&mut local_failed),
                &mut local_err,
            );
            let score_raw = if matches!(step, Ok(SceneRenderStep::Rendered(_)))
                && opts.has_expr
                && method.accepts_quality_expr()
                && data_bands >= 1
                && !style_is_full_identity_bands(&scene_bands, data_bands)
            {
                let raw_style = RenderStyle::MultiBand {
                    bands_1based: (1..=data_bands).collect(),
                };
                match render_scene_crs_bbox(
                    tiler,
                    &SceneCrsBboxParams {
                        cogs: &cogs,
                        bbox: bbox_3857,
                        dst_crs: &CrsModel::Epsg3857,
                        out_w: out_dim,
                        out_h: out_dim,
                        poly_mask: None,
                        bands: &raw_style,
                        resample,
                        fmt,
                        nodata: None,
                        custom_lut: None,
                        cf: None,
                        return_mask: opts.return_mask || scenes.len() > 1,
                        unscale: opts.unscale,
                    },
                )
                .await
                {
                    Ok(bytes) => Some(bytes),
                    Err(TilerError::NotFound(_)) => None,
                    Err(e) => return Err(e),
                }
            } else {
                None
            };
            let integer = reads_whole_numbers(opts.unscale, &scene_bands, sample_type)
                && scene_dtype_rule.is_all_integer();
            let absent_cog = cogs.last().unwrap_or(&cogs[0]);
            let absent = opts
                .nodata
                .or(absent_cog.index.nodata_f64)
                .or_else(|| absent_cog.index.nodata.map(f64::from))
                .unwrap_or(0.0);
            let lut_info = (Arc::clone(&cogs[0]), scene_bands);
            Ok(ScenePipelineOutcome {
                local_failed,
                local_err,
                opened: Some(Box::new(OpenedSceneOutcome {
                    lut_info,
                    step,
                    score_raw,
                    dtype_rule: scene_dtype_rule,
                    integer,
                    absent,
                })),
            })
        }
    };

    let mut in_flight = FuturesOrdered::new();
    let mut next_idx = 0usize;
    let initial = scenes.len().min(super::MOSAIC_SCENES_AHEAD);
    while next_idx < initial {
        in_flight.push_back(make_scene_fut(next_idx));
        next_idx += 1;
    }

    while let Some(res) = in_flight.next().await {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        tokio::task::consume_budget().await;
        if next_idx < scenes.len() {
            in_flight.push_back(make_scene_fut(next_idx));
            next_idx += 1;
        }
        let ScenePipelineOutcome {
            local_failed,
            local_err,
            opened,
        } = res?;
        let Some(opened) = opened else {
            failed_out.extend(local_failed);
            if let Some(e) = local_err {
                last_err = Some(e);
            }
            continue;
        };
        let OpenedSceneOutcome {
            lut_info: (first_cog, scene_bands),
            step,
            score_raw,
            dtype_rule: scene_dtype_rule,
            integer,
            absent,
        } = *opened;
        dtype_rule = dtype_rule.merge(scene_dtype_rule);
        if first_lut.is_none() && (opts.has_custom_colormap || !method.skips_custom_lut()) {
            first_lut = resolve_lut(&first_cog, &scene_bands)?;
        }
        failed_out.extend(local_failed);
        if let Some(e) = local_err {
            last_err = Some(e);
        }
        match step? {
            SceneRenderStep::Rendered(raw) => {
                any_ok = true;
                if wide_f64 {
                    push_raw_f64_scene_to_fold(
                        &mut fold_f64,
                        &mut taken,
                        &RawSceneFoldF64Params {
                            raw: &raw,
                            score_raw: score_raw.as_deref(),
                            expected_nb: default_raw_band_count(&scene_bands, Selection::First),
                            n_px,
                            method,
                            integer,
                            absent,
                            quality_expr: opts.quality_expr,
                            limit_hint: "tile_size, buffer, or band count",
                        },
                    )?;
                } else {
                    push_raw_f32_scene_to_fold(
                        &mut fold,
                        &mut taken,
                        &RawSceneFoldParams {
                            raw: &raw,
                            score_raw: score_raw.as_deref(),
                            n_px,
                            method,
                            integer,
                            absent: absent as f32,
                            quality_expr: opts.quality_expr,
                            limit_hint: "tile_size, buffer, or band count",
                        },
                    )?;
                }
            }
            SceneRenderStep::OutOfBounds => {
                any_ok = true;
            }
            SceneRenderStep::Skipped => {}
        }
    }

    let widest_sample_type = dtype_rule.resolve();

    if !any_ok
        && let Some(err) = last_err
    {
        return Err(err);
    }
    if wide_f64 {
        let offload_cpu =
            fold_f64.is_some() && n_px >= 256 * 256 && (method.holds_scenes() || n_px >= 512 * 512);
        return block_in_place_if_multithread(offload_cpu, || {
            let selected = fold_f64.and_then(Fold::finish).unwrap_or_else(|| {
                let bands = default_raw_band_count(&treq.style, method);
                Selected {
                    bands,
                    values: vec![f64::NAN; bands * n_px],
                }
            });
            if matches!(treq.format, OutputFormat::NpyF64) {
                let kind = match method {
                    Selection::Count => {
                        if scenes.len() <= 255 {
                            SampleType::Uint8
                        } else {
                            SampleType::Uint16
                        }
                    }
                    Selection::Stdev => SampleType::Float64,
                    Selection::Iqr => SampleType::Float32,
                    _ if opts.unscale => SampleType::Float64,
                    _ => widest_sample_type.unwrap_or(SampleType::Float64),
                };
                return Ok(cogzilla_kernel::encode_npy_typed_f64(
                    &selected.values,
                    selected.bands,
                    out_dim as usize,
                    out_dim as usize,
                    kind,
                    crate::output::select::npy_absent_fill(
                        opts.unscale,
                        opts.return_mask,
                        opts.nodata,
                    ),
                    opts.return_mask,
                ));
            }
            let mut out = BytesMut::with_capacity(selected.values.len() * 8);
            for v in selected.values {
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok(out.freeze())
        });
    }
    let gpu_selected: Option<Selected<f32>> = fold
        .as_ref()
        .and_then(|f| f.try_gpu_composite(tiler, out_dim, out_dim));

    let offload_cpu = gpu_selected.is_none()
        && fold.is_some()
        && n_px >= 256 * 256
        && (method.holds_scenes() || n_px >= 512 * 512);
    block_in_place_if_multithread(offload_cpu, || {
        let selected = gpu_selected
            .or_else(|| fold.and_then(Fold::finish))
            .unwrap_or_else(|| {
                let bands = default_raw_band_count(&treq.style, method);
                Selected {
                    bands,
                    values: vec![f32::NAN; bands * n_px],
                }
            });

        if matches!(
            treq.format,
            OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64
        ) {
            if matches!(treq.format, OutputFormat::RawF64 | OutputFormat::NpyF64) {
                let vals_f64: Vec<f64> = selected.values.iter().map(|&v| f64::from(v)).collect();
                if matches!(treq.format, OutputFormat::NpyF64) {
                    let kind = match method {
                        Selection::Count => {
                            if scenes.len() <= 255 {
                                SampleType::Uint8
                            } else {
                                SampleType::Uint16
                            }
                        }
                        Selection::Stdev => SampleType::Float64,
                        Selection::Iqr => SampleType::Float32,
                        _ if opts.unscale => SampleType::Float64,
                        _ => widest_sample_type.unwrap_or(SampleType::Float64),
                    };
                    return Ok(cogzilla_kernel::encode_npy_typed_f64(
                        &vals_f64,
                        selected.bands,
                        out_dim as usize,
                        out_dim as usize,
                        kind,
                        crate::output::select::npy_absent_fill(
                            opts.unscale,
                            opts.return_mask,
                            opts.nodata,
                        ),
                        opts.return_mask,
                    ));
                }
                let mut out = BytesMut::with_capacity(vals_f64.len() * 8);
                for v in vals_f64 {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                return Ok(out.freeze());
            }
            let mut out = BytesMut::with_capacity(selected.values.len() * 4);
            for v in &selected.values {
                out.extend_from_slice(&v.to_le_bytes());
            }
            let raw = out.freeze();
            if matches!(treq.format, OutputFormat::Npy) {
                return Ok(cogzilla_kernel::wrap_raw_f32_as_npy_with_mask(
                    raw,
                    selected.bands,
                    out_dim,
                    out_dim,
                    opts.return_mask,
                ));
            }
            return Ok(raw);
        }

        let mut rgba = paint_fn(selected, n_px, &treq.style, first_lut.as_ref())?;
        if let Some(fill) = treq.style.terrain_nodata_fill() {
            crate::encode::fill_clear_pixels(&mut rgba, fill);
        }
        #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
        if let Some(gpu) = tiler.accelerated() {
            return Ok(gpu.encode_rgba_output(
                out_dim as usize,
                out_dim as usize,
                &rgba,
                treq.format,
                opts.return_mask,
            ));
        }
        Ok(encode_rgba_output(
            out_dim as usize,
            out_dim as usize,
            &rgba,
            treq.format,
            opts.return_mask,
        ))
    })
}

/// Rendered mosaic tile bytes together with exact pre-encoding pixel coverage.
#[derive(Debug, Clone)]
pub struct MosaicStyledTile {
    pub bytes: Bytes,
    /// `true` iff at least one output pixel had no valid data across all folded scenes
    /// (evaluated before output encoding / `return_mask=false` strips alpha or mask planes).
    ///
    /// Populated for [`Selection::First`]; always `false` for non-`First` selections,
    /// which do not use two-phase coverage-pruning fallback.
    pub has_unfilled_pixels: bool,
}

/// Inspects an encoded tile produced with `return_mask == true` (for example from the fused
/// single-scene XYZ fast path) to determine whether any pixel remains unfilled/nodata.
pub fn masked_output_has_unfilled_pixels(fmt: OutputFormat, bytes: &[u8], n_px: usize) -> bool {
    if n_px == 0 || bytes.is_empty() {
        return false;
    }
    match fmt {
        OutputFormat::RawRgba => bytes.chunks_exact(4).any(|px| px[3] == 0),
        OutputFormat::Png => cogzilla_codec::decode_png_rgba(bytes)
            .is_ok_and(|(_, _, rgba)| rgba.chunks_exact(4).any(|px| px[3] == 0)),
        OutputFormat::RawF32 => {
            if bytes.len() < n_px * 4 || !bytes.len().is_multiple_of(n_px * 4) {
                return false;
            }
            let nb = bytes.len() / (n_px * 4);
            (0..n_px).any(|i| {
                (0..nb).all(|b| {
                    let off = (b * n_px + i) * 4;
                    f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
                        .is_nan()
                })
            })
        }
        OutputFormat::RawF64 => {
            if bytes.len() < n_px * 8 || !bytes.len().is_multiple_of(n_px * 8) {
                return false;
            }
            let nb = bytes.len() / (n_px * 8);
            (0..n_px).any(|i| {
                (0..nb).all(|b| {
                    let off = (b * n_px + i) * 8;
                    f64::from_le_bytes([
                        bytes[off],
                        bytes[off + 1],
                        bytes[off + 2],
                        bytes[off + 3],
                        bytes[off + 4],
                        bytes[off + 5],
                        bytes[off + 6],
                        bytes[off + 7],
                    ])
                    .is_nan()
                })
            })
        }
        OutputFormat::Npy | OutputFormat::NpyF64 => {
            if bytes.len() <= 10 || &bytes[0..6] != b"\x93NUMPY" {
                return false;
            }
            let (hdr_len, hdr_start): (usize, usize) = if bytes[6] == 1 {
                (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10)
            } else if bytes.len() >= 12 {
                (
                    u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
                    12,
                )
            } else {
                return false;
            };
            let data_start = hdr_start.saturating_add(hdr_len);
            if data_start >= bytes.len() {
                return false;
            }
            let Ok(hdr) = std::str::from_utf8(&bytes[hdr_start..data_start]) else {
                return false;
            };
            enum MaskKind {
                F64,
                F32,
                U(usize),
                I8,
                I16,
                I32,
                I64,
            }
            let mask_kind = if hdr.contains("f8") {
                MaskKind::F64
            } else if hdr.contains("f4") {
                MaskKind::F32
            } else if hdr.contains("u8") {
                MaskKind::U(8)
            } else if hdr.contains("u4") {
                MaskKind::U(4)
            } else if hdr.contains("u2") {
                MaskKind::U(2)
            } else if hdr.contains("u1") {
                MaskKind::U(1)
            } else if hdr.contains("i8") {
                MaskKind::I64
            } else if hdr.contains("i4") {
                MaskKind::I32
            } else if hdr.contains("i2") {
                MaskKind::I16
            } else if hdr.contains("i1") {
                MaskKind::I8
            } else {
                return true;
            };
            let elem_bytes = match mask_kind {
                MaskKind::F64 | MaskKind::I64 => 8,
                MaskKind::F32 | MaskKind::I32 => 4,
                MaskKind::I16 => 2,
                MaskKind::I8 => 1,
                MaskKind::U(n) => n,
            };
            let data = &bytes[data_start..];
            let plane_bytes = n_px.saturating_mul(elem_bytes);
            if plane_bytes == 0 || data.len() < plane_bytes || !data.len().is_multiple_of(plane_bytes)
            {
                return false;
            }
            let mask_plane = &data[data.len() - plane_bytes..];
            match mask_kind {
                MaskKind::F64 => mask_plane.chunks_exact(8).any(|c| {
                    let v = f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
                    !v.is_finite() || v <= 0.0
                }),
                MaskKind::F32 => mask_plane.chunks_exact(4).any(|c| {
                    let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    !v.is_finite() || v <= 0.0
                }),
                MaskKind::U(n) => mask_plane
                    .chunks_exact(n)
                    .any(|c| c.iter().all(|&b| b == 0)),
                MaskKind::I8 => mask_plane.iter().any(|&b| (b as i8) <= 0),
                MaskKind::I16 => mask_plane
                    .chunks_exact(2)
                    .any(|c| i16::from_le_bytes([c[0], c[1]]) <= 0),
                MaskKind::I32 => mask_plane
                    .chunks_exact(4)
                    .any(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) <= 0),
                MaskKind::I64 => mask_plane
                    .chunks_exact(8)
                    .any(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) <= 0),
            }
        }
        // Conservative default for formats whose alpha/nodata mask is not cheaply inspected
        // here (WebP, JPEG, GeoTIFF, JXL): assume unfilled pixels may remain so the caller
        // falls back to the unpruned scene list rather than silently dropping rear scenes.
        _ => true,
    }
}

#[allow(clippy::too_many_arguments)]
pub async fn render_mosaic_scenes_styled<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    scenes: &[Vec<String>],
    treq: MosaicTileSpec,
    opts: &MosaicTileRenderOpts<'_>,
    first_has_colormap: bool,
    first_on_one_grid: bool,
    failed_out: &mut Vec<String>,
    apply_unscale: impl Fn(&mut RenderStyle, &[Arc<OpenedCog>]),
    resolve_lut: impl Fn(&OpenedCog, &RenderStyle) -> Result<Option<CustomColormap>, TilerError>,
    resolve_resample: impl Fn(&OpenedCog) -> ResampleMode,
    paint_fn: impl Fn(Selected, usize, &RenderStyle, Option<&CustomColormap>) -> Result<Vec<u8>, TilerError>,
) -> Result<Bytes, TilerError> {
    render_mosaic_scenes_styled_with_coverage(
        tiler,
        scenes,
        treq,
        opts,
        first_has_colormap,
        first_on_one_grid,
        false,
        failed_out,
        apply_unscale,
        resolve_lut,
        resolve_resample,
        paint_fn,
    )
    .await
    .map(|out| out.bytes)
}

#[allow(clippy::too_many_arguments)]
pub async fn render_mosaic_scenes_styled_with_coverage<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    scenes: &[Vec<String>],
    mut treq: MosaicTileSpec,
    opts: &MosaicTileRenderOpts<'_>,
    first_has_colormap: bool,
    first_on_one_grid: bool,
    probe_unfilled: bool,
    failed_out: &mut Vec<String>,
    apply_unscale: impl Fn(&mut RenderStyle, &[Arc<OpenedCog>]),
    resolve_lut: impl Fn(&OpenedCog, &RenderStyle) -> Result<Option<CustomColormap>, TilerError>,
    resolve_resample: impl Fn(&OpenedCog) -> ResampleMode,
    paint_fn: impl Fn(Selected, usize, &RenderStyle, Option<&CustomColormap>) -> Result<Vec<u8>, TilerError>,
) -> Result<MosaicStyledTile, TilerError> {
    if opts.pixel_selection != Selection::First {
        let bytes = render_mosaic_scenes_pixel_selection(
            tiler,
            scenes,
            treq,
            opts,
            failed_out,
            MosaicPixelSelectionCallbacks {
                apply_unscale,
                resolve_lut,
                resolve_resample,
                paint_fn,
            },
        )
        .await?;
        return Ok(MosaicStyledTile {
            bytes,
            has_unfilled_pixels: false,
        });
    }
    let fast_check = crate::plan::XyzFastPathCheck {
        style: &treq.style,
        format: treq.format,
        resample: treq.resample,
        unscale: treq.unscale,
        tile_size: treq.tile_size,
        has_buffer: opts.buffer > 0.0,
        has_nodata_override: opts.nodata.is_some(),
        has_custom_colormap: opts.has_custom_colormap,
        has_color_formula: opts.color_formula.is_some(),
        return_mask: opts.return_mask,
        mosaic_mode: true,
    };
    let mut needs_bbox_mosaic = !first_on_one_grid || !fast_check.can_use_fast_path();
    if !needs_bbox_mosaic
        && !opts.colormap_explicit
        && !opts.has_custom_colormap
        && first_has_colormap
    {
        needs_bbox_mosaic = true;
    }

    if needs_bbox_mosaic {
        let scenes = &scenes[..scenes.len().min(64)];
        let out_dim = (treq.tile_size as f32 + 2.0 * opts.buffer).round() as u32;
        let bbox_3857 = web_mercator_buffered_3857_bbox(
            treq.tile.z,
            treq.tile.x,
            treq.tile.y,
            opts.buffer,
            treq.tile_size,
        );
        let n_px = (out_dim as usize) * (out_dim as usize);
        // Only force per-scene masking when multiple scenes are being composited or when
        // probing a coverage-pruned front scene for unfilled holes. For a single scene with
        // `return_mask == false` and no rear scenes to probe, preserve raw RGB/band values
        // behind `alpha == 0` / nodata to match `/cog/tiles`.
        let per_scene_mask = opts.return_mask || scenes.len() > 1 || probe_unfilled;
        if matches!(treq.format, OutputFormat::RawF64 | OutputFormat::NpyF64) {
            let mut acc_f64: Option<(usize, Vec<f64>)> = None;
            let mut out_kind: Option<SampleType> = None;
            let mut filled_mask = vec![false; n_px];
            let mut filled = 0usize;
            let mut any_ok = false;
            let mut last_err: Option<TilerError> = None;
            for (scene_i, scene) in scenes.iter().enumerate() {
                if scene_i > 0 {
                    tokio::task::consume_budget().await;
                }
                let Some(cogs) = try_open_scene_cogs(
                    &tiler.store,
                    scene,
                    opts.nodata,
                    Some(failed_out),
                    &mut last_err,
                )
                .await?
                else {
                    continue;
                };
                let (_, st) = scene_data_bands_and_dtype(&cogs);
                out_kind = Some(match out_kind {
                    Some(prev) => wider_type(prev, st),
                    None => st,
                });
                let mut scene_bands = treq.style.clone();
                scene_bands.drop_terrain_nodata_height();
                if opts.unscale {
                    apply_unscale(&mut scene_bands, &cogs);
                }
                let resample = resolve_resample(&cogs[0]);
                let raw = match classify_scene_render_result(
                    render_scene_crs_bbox(
                        tiler,
                        &SceneCrsBboxParams {
                            cogs: &cogs,
                            bbox: bbox_3857,
                            dst_crs: &CrsModel::Epsg3857,
                            out_w: out_dim,
                            out_h: out_dim,
                            poly_mask: None,
                            bands: &scene_bands,
                            resample,
                            fmt: OutputFormat::RawF64,
                            nodata: None,
                            custom_lut: None,
                            cf: None,
                            return_mask: per_scene_mask,
                            unscale: opts.unscale,
                        },
                    )
                    .await,
                    scene,
                    Some(failed_out),
                    &mut last_err,
                )? {
                    SceneRenderStep::Rendered(b) => b,
                    SceneRenderStep::OutOfBounds => {
                        any_ok = true;
                        continue;
                    }
                    SceneRenderStep::Skipped => continue,
                };
                any_ok = true;
                if n_px == 0 {
                    continue;
                }
                let expected_nb = scene_bands.output_bands().max(1);
                crate::buffer::ChwShape::new(expected_nb, out_dim as usize, out_dim as usize)
                    .validate_byte_len(8, raw.len())?;
                let (acc_nb, acc) = acc_f64
                    .get_or_insert_with(|| (expected_nb, vec![f64::NAN; expected_nb * n_px]));
                if *acc_nb != expected_nb {
                    continue;
                }
                composite_float_first::<f64, f64>(
                    acc,
                    &mut filled_mask,
                    &raw,
                    expected_nb,
                    n_px,
                    &mut filled,
                );
                if filled >= n_px {
                    break;
                }
            }
            if !any_ok
                && let Some(err) = last_err
            {
                return Err(err);
            }
            let has_unfilled_pixels = n_px > 0 && filled < n_px;
            let default_nb = default_raw_band_count(&treq.style, opts.pixel_selection);
            let (nb, acc) =
                acc_f64.unwrap_or_else(|| (default_nb, vec![f64::NAN; default_nb * n_px]));
            if matches!(treq.format, OutputFormat::NpyF64) {
                let kind = if opts.unscale {
                    SampleType::Float64
                } else {
                    out_kind.unwrap_or(SampleType::Float64)
                };
                return Ok(MosaicStyledTile {
                    bytes: cogzilla_kernel::encode_npy_typed_f64(
                        &acc,
                        nb,
                        out_dim as usize,
                        out_dim as usize,
                        kind,
                        None,
                        opts.return_mask,
                    ),
                    has_unfilled_pixels,
                });
            }
            let mut out = BytesMut::with_capacity(acc.len() * 8);
            for v in acc {
                out.extend_from_slice(&v.to_le_bytes());
            }
            return Ok(MosaicStyledTile {
                bytes: out.freeze(),
                has_unfilled_pixels,
            });
        }
        if matches!(treq.format, OutputFormat::RawF32 | OutputFormat::Npy) {
            let mut acc_f32: Option<(usize, Vec<f32>)> = None;
            let mut filled_mask = vec![false; n_px];
            let mut filled = 0usize;
            let mut any_ok = false;
            let mut last_err: Option<TilerError> = None;
            for (scene_i, scene) in scenes.iter().enumerate() {
                if scene_i > 0 {
                    tokio::task::consume_budget().await;
                }
                let Some(cogs) = try_open_scene_cogs(
                    &tiler.store,
                    scene,
                    opts.nodata,
                    Some(failed_out),
                    &mut last_err,
                )
                .await?
                else {
                    continue;
                };
                let mut scene_bands = treq.style.clone();
                scene_bands.drop_terrain_nodata_height();
                if opts.unscale {
                    apply_unscale(&mut scene_bands, &cogs);
                }
                let resample = resolve_resample(&cogs[0]);
                let raw = match classify_scene_render_result(
                    render_scene_crs_bbox(
                        tiler,
                        &SceneCrsBboxParams {
                            cogs: &cogs,
                            bbox: bbox_3857,
                            dst_crs: &CrsModel::Epsg3857,
                            out_w: out_dim,
                            out_h: out_dim,
                            poly_mask: None,
                            bands: &scene_bands,
                            resample,
                            fmt: OutputFormat::RawF32,
                            nodata: None,
                            custom_lut: None,
                            cf: None,
                            return_mask: per_scene_mask,
                            unscale: opts.unscale,
                        },
                    )
                    .await,
                    scene,
                    Some(failed_out),
                    &mut last_err,
                )? {
                    SceneRenderStep::Rendered(b) => b,
                    SceneRenderStep::OutOfBounds => {
                        any_ok = true;
                        continue;
                    }
                    SceneRenderStep::Skipped => continue,
                };
                any_ok = true;
                if n_px == 0 || !raw.len().is_multiple_of(n_px * 4) {
                    continue;
                }
                let nb = raw.len() / (n_px * 4);
                if nb == 0 {
                    continue;
                }
                let (acc_nb, acc) =
                    acc_f32.get_or_insert_with(|| (nb, vec![f32::NAN; nb * n_px]));
                if *acc_nb != nb {
                    continue;
                }
                composite_float_first::<f32, f32>(
                    acc,
                    &mut filled_mask,
                    &raw,
                    nb,
                    n_px,
                    &mut filled,
                );
                if filled >= n_px {
                    break;
                }
            }
            if !any_ok
                && let Some(err) = last_err
            {
                return Err(err);
            }
            let has_unfilled_pixels = n_px > 0 && filled < n_px;
            let default_nb = default_raw_band_count(&treq.style, opts.pixel_selection);
            let (nb, acc) =
                acc_f32.unwrap_or_else(|| (default_nb, vec![f32::NAN; default_nb * n_px]));
            let mut out = BytesMut::with_capacity(acc.len() * 4);
            for v in acc {
                out.extend_from_slice(&v.to_le_bytes());
            }
            let raw = out.freeze();
            if matches!(treq.format, OutputFormat::Npy) {
                return Ok(MosaicStyledTile {
                    bytes: cogzilla_kernel::wrap_raw_f32_as_npy_with_mask(
                        raw,
                        nb,
                        out_dim,
                        out_dim,
                        opts.return_mask,
                    ),
                    has_unfilled_pixels,
                });
            }
            return Ok(MosaicStyledTile {
                bytes: raw,
                has_unfilled_pixels,
            });
        }
        let mut comp = vec![0u8; n_px * 4];
        let mut filled = 0usize;
        let mut opaque = 0usize;
        let mut any_ok = false;
        let mut last_err: Option<TilerError> = None;

        for (scene_i, scene) in scenes.iter().enumerate() {
            if scene_i > 0 {
                tokio::task::consume_budget().await;
            }
            let Some(cogs) = try_open_scene_cogs(
                &tiler.store,
                scene,
                opts.nodata,
                Some(failed_out),
                &mut last_err,
            )
            .await?
            else {
                continue;
            };
            let mut scene_bands = treq.style.clone();
            scene_bands.drop_terrain_nodata_height();
            if opts.unscale {
                apply_unscale(&mut scene_bands, &cogs);
            }
            let scene_lut = resolve_lut(&cogs[0], &scene_bands)?;
            let resample = resolve_resample(&cogs[0]);
            let scene_rgba = match classify_scene_render_result(
                render_scene_crs_bbox(
                    tiler,
                    &SceneCrsBboxParams {
                        cogs: &cogs,
                        bbox: bbox_3857,
                        dst_crs: &CrsModel::Epsg3857,
                        out_w: out_dim,
                        out_h: out_dim,
                        poly_mask: None,
                        bands: &scene_bands,
                        resample,
                        fmt: OutputFormat::RawRgba,
                        nodata: None,
                        custom_lut: scene_lut.as_ref(),
                        cf: opts.color_formula,
                        return_mask: per_scene_mask,
                        unscale: opts.unscale,
                    },
                )
                .await,
                scene,
                Some(failed_out),
                &mut last_err,
            )? {
                SceneRenderStep::Rendered(b) => b,
                SceneRenderStep::OutOfBounds => {
                    any_ok = true;
                    continue;
                }
                SceneRenderStep::Skipped => continue,
            };
            any_ok = true;
            composite_rgba_first(&mut comp, &scene_rgba, &mut filled, &mut opaque);
            if filled >= n_px {
                break;
            }
        }
        if !any_ok
            && let Some(err) = last_err
        {
            return Err(err);
        }
        let has_unfilled_pixels = n_px > 0 && filled < n_px;
        return Ok(MosaicStyledTile {
            bytes: encode_mosaic_rgba_output(
                &treq.style,
                out_dim as usize,
                out_dim as usize,
                &comp,
                treq.format,
                opts.return_mask,
            ),
            has_unfilled_pixels,
        });
    }

    if (opts.color_formula.is_some() || !opts.return_mask)
        && !matches!(
            treq.format,
            OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64
        )
    {
        let orig_format = treq.format;
        treq.format = OutputFormat::RawRgba;
        let dispatch = TileDispatch {
            tile: treq.tile,
            tile_size: treq.tile_size,
            style: &treq.style,
            resample: treq.resample,
            format: treq.format,
            unscale: treq.unscale,
        };
        let (raw, failed) = tiler.render_mosaic_scenes_style_with_report(scenes, dispatch).await?;
        failed_out.extend(failed);
        let has_unfilled_pixels = treq.style.terrain_nodata_fill().is_some()
            || raw.chunks_exact(4).any(|px| px[3] == 0);
        let dim = treq.tile_size as usize;
        let data = if let Some(cf) = opts.color_formula {
            let mut buf = raw.to_vec();
            cf.apply_buffer_in_place(&mut buf, 4);
            encode_rgba_output(dim, dim, &buf, orig_format, opts.return_mask)
        } else {
            encode_rgba_output(dim, dim, &raw, orig_format, opts.return_mask)
        };
        Ok(MosaicStyledTile {
            bytes: data,
            has_unfilled_pixels,
        })
    } else {
        let dispatch = TileDispatch {
            tile: treq.tile,
            tile_size: treq.tile_size,
            style: &treq.style,
            resample: treq.resample,
            format: treq.format,
            unscale: treq.unscale,
        };
        let (raw, failed) = tiler.render_mosaic_scenes_style_with_report(scenes, dispatch).await?;
        failed_out.extend(failed);
        let n_px = (treq.tile_size as usize) * (treq.tile_size as usize);
        let has_unfilled_pixels = treq.style.terrain_nodata_fill().is_some()
            || masked_output_has_unfilled_pixels(treq.format, &raw, n_px);
        Ok(MosaicStyledTile {
            bytes: raw,
            has_unfilled_pixels,
        })
    }
}

/// Parameters for [`freshen_mosaic_tile_urls`].
pub struct MosaicTileFreshenParams<'a> {
    pub mosaic: &'a crate::mosaic::catalog_ops::ResolvedMosaic,
    pub tms: &'a str,
    pub z: u8,
    pub x: u32,
    pub y: u32,
    pub buffer: f32,
    pub params: &'a crate::mosaic::catalog_ops::CatalogFilterParams,
}

impl std::fmt::Debug for MosaicTileFreshenParams<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MosaicTileFreshenParams")
            .field("tms", &self.tms)
            .field("z", &self.z)
            .field("x", &self.x)
            .field("y", &self.y)
            .field("buffer", &self.buffer)
            .finish_non_exhaustive()
    }
}

/// Freshen cached store validators for scenes intersecting a mosaic tile.
pub async fn freshen_mosaic_tile_urls<S: CogBlockStore>(
    store: &S,
    p: &MosaicTileFreshenParams<'_>,
) -> bool {
    let MosaicTileFreshenParams {
        mosaic,
        tms,
        z,
        x,
        y,
        buffer,
        params,
    } = *p;
    let Some(tms_def) = cogzilla_tms::lookup_tms(tms) else {
        return false;
    };
    let Some(b) = tms_def.tile_bounds(z, x, y, buffer, 256) else {
        return false;
    };
    let query_bbox = if tms_def.id == "WebMercatorQuad" {
        b
    } else {
        [
            -cogzilla_proj::ORIGIN_SHIFT,
            -cogzilla_proj::ORIGIN_SHIFT,
            cogzilla_proj::ORIGIN_SHIFT,
            cogzilla_proj::ORIGIN_SHIFT,
        ]
    };
    let urls = crate::mosaic::catalog_ops::query_scenes_3857(mosaic, query_bbox, params, None)
        .await
        .map(|(_, g)| crate::mosaic::catalog_ops::flatten_grouped_hrefs(&g))
        .unwrap_or_default();
    if urls.is_empty() {
        return false;
    }
    let _ = store.ensure_uris_fresh(&urls).await;
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cog::{BandRequest, TileRequest};
    use crate::mosaic::composite_ops::{
        MosaicBboxCompositeOpts, render_mosaic_scenes_bbox_composite,
    };
    use cogzilla_kernel::ColormapName;
    use cogzilla_tiff::geotiff::{GeoTiffWriteOptions, write_geotiff_typed_f32_chw_with_options};
    use cogzilla_proj::{TileCoord, tile_bounds_3857};

    fn write_temp_cog(name: &str, tile: TileCoord, bands: usize, val: f32) -> std::path::PathBuf {
        let dim = 8u32;
        let (min_x, min_y, max_x, max_y) = tile_bounds_3857(tile);
        let n_px = (dim * dim) as usize;
        let mut raw = Vec::with_capacity(bands * n_px * 4);
        for _ in 0..(bands * n_px) {
            raw.extend_from_slice(&val.to_le_bytes());
        }
        let bytes = write_geotiff_typed_f32_chw_with_options(
            &raw,
            SampleType::Float32,
            None,
            None,
            |v| v,
            cogzilla_tiff::geotiff::GeoTiffGridSpec {
                width: dim,
                height: dim,
                bbox: [min_x, min_y, max_x, max_y],
                epsg: 3857,
                return_mask: false,
                options: GeoTiffWriteOptions::default(),
            },
        );
        let dir = std::env::temp_dir().join(format!(
            "cogzilla-mosaic-err-policy-{}-{name}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("scene.tif");
        std::fs::write(&path, bytes).unwrap();
        path
    }

    #[tokio::test]
    async fn failing_scene_error_policy_is_consistent_across_all_mosaic_paths() {
        let tile = TileCoord { z: 0, x: 0, y: 0 };
        let one_band_path = write_temp_cog("one-band", tile, 1, 42.0);
        let three_band_path = write_temp_cog("three-band", tile, 3, 99.0);
        let missing_path = one_band_path.with_file_name("does-not-exist.tif");

        let one_band_uri = one_band_path.to_string_lossy().into_owned();
        let three_band_uri = three_band_path.to_string_lossy().into_owned();
        let missing_uri = missing_path.to_string_lossy().into_owned();

        let store = cogzilla_io::CogStore::new(16 * 1024 * 1024);
        let tiler = TilerContext::new(store, 16 * 1024 * 1024);

        // --- Case A: BadRequest (band 3 requested on a 1-band scene followed by a 3-band scene) ---
        // Every mosaic path must surface BadRequest (400) rather than silently skipping it.
        let bad_req_scenes = vec![vec![one_band_uri.clone()], vec![three_band_uri.clone()]];
        let band3_style = RenderStyle::SingleBand {
            band_1based: 3,
            rescale: (0.0, 255.0),
            colormap: ColormapName::Grayscale,
        };
        let band3_req = TileRequest {
            tile,
            tile_size: 256,
            bands: BandRequest::Single {
                band_1based: 3,
                rescale: (0.0, 255.0),
                colormap: ColormapName::Grayscale,
            },
            resample: ResampleMode::Nearest,
            format: OutputFormat::Png,
            unscale: false,
        };

        // 1) engine.rs fast path
        let err_engine = tiler
            .render_mosaic_scenes_with_report(&bad_req_scenes, &band3_req)
            .await
            .unwrap_err();
        assert!(
            matches!(err_engine, TilerError::BadRequest(_)),
            "engine.rs expected BadRequest, got {err_engine:?}"
        );

        // 2) render_ops.rs needs_bbox_mosaic RGBA path (buffer > 0)
        let mut failed = Vec::new();
        let opts_buf = MosaicTileRenderOpts {
            pixel_selection: Selection::First,
            nodata: None,
            buffer: 1.0,
            unscale: false,
            return_mask: true,
            bidx_empty: false,
            has_expr: false,
            has_algorithm: false,
            has_custom_colormap: false,
            colormap_explicit: true,
            color_formula: None,
            quality_expr: None,
        };
        let err_styled_rgba = render_mosaic_scenes_styled(
            &tiler,
            &bad_req_scenes,
            MosaicTileSpec {
                tile,
                tile_size: 8,
                style: band3_style.clone(),
                resample: ResampleMode::Nearest,
                format: OutputFormat::Png,
                unscale: false,
            },
            &opts_buf,
            false,
            true,
            &mut failed,
            |_, _| {},
            |_, _| Ok(None),
            |_| ResampleMode::Nearest,
            |_, n_px, _, _| Ok(vec![255u8; n_px * 4]),
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err_styled_rgba, TilerError::BadRequest(_)),
            "render_ops.rs RGBA path expected BadRequest, got {err_styled_rgba:?}"
        );

        // 3) render_ops.rs needs_bbox_mosaic Npy path
        let err_styled_npy = render_mosaic_scenes_styled(
            &tiler,
            &bad_req_scenes,
            MosaicTileSpec {
                tile,
                tile_size: 8,
                style: band3_style.clone(),
                resample: ResampleMode::Nearest,
                format: OutputFormat::Npy,
                unscale: false,
            },
            &opts_buf,
            false,
            true,
            &mut failed,
            |_, _| {},
            |_, _| Ok(None),
            |_| ResampleMode::Nearest,
            |_, n_px, _, _| Ok(vec![255u8; n_px * 4]),
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err_styled_npy, TilerError::BadRequest(_)),
            "render_ops.rs Npy path expected BadRequest, got {err_styled_npy:?}"
        );

        // 4) render_ops.rs pixel_selection=Mean path
        let mut opts_mean = opts_buf.clone();
        opts_mean.pixel_selection = Selection::Mean;
        let err_mean = render_mosaic_scenes_styled(
            &tiler,
            &bad_req_scenes,
            MosaicTileSpec {
                tile,
                tile_size: 8,
                style: band3_style.clone(),
                resample: ResampleMode::Nearest,
                format: OutputFormat::Png,
                unscale: false,
            },
            &opts_mean,
            false,
            true,
            &mut failed,
            |_, _| {},
            |_, _| Ok(None),
            |_| ResampleMode::Nearest,
            |_, n_px, _, _| Ok(vec![255u8; n_px * 4]),
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err_mean, TilerError::BadRequest(_)),
            "render_ops.rs pixel_selection=Mean expected BadRequest, got {err_mean:?}"
        );

        // 5) composite_ops.rs bbox composite path
        let (min_x, min_y, max_x, max_y) = tile_bounds_3857(tile);
        let bbox_opts = MosaicBboxCompositeOpts {
            pixel_selection: Selection::First,
            nodata: None,
            unscale: false,
            return_mask: true,
            bidx_empty: false,
            has_expr: false,
            has_algorithm: false,
            has_custom_colormap: false,
            colormap: ColormapName::Grayscale,
            color_formula: None,
            quality_expr: None,
        };
        let err_bbox = render_mosaic_scenes_bbox_composite(
            &tiler,
            &bad_req_scenes,
            [min_x, min_y, max_x, max_y],
            &CrsModel::Epsg3857,
            8,
            8,
            None,
            &bbox_opts,
            OutputFormat::Png,
            "image/png",
            |_, _| Ok(band3_style.clone()),
            |_, _, _| OutputFormat::Png,
            |_, _| {},
            |_, _| Ok(None),
            |_| ResampleMode::Nearest,
            |_, n_px, _, _| Ok(vec![255u8; n_px * 4]),
            |b, _, _| b,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err_bbox, TilerError::BadRequest(_)),
            "composite_ops.rs expected BadRequest, got {err_bbox:?}"
        );

        // --- Case B: Skippable missing scene followed by a valid scene ---
        // Every mosaic path must skip the unreadable scene and succeed with the valid scene.
        let skippable_scenes = vec![vec![missing_uri.clone()], vec![three_band_uri.clone()]];
        let band1_style = RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 255.0),
            colormap: ColormapName::Grayscale,
        };
        let band1_req = TileRequest {
            tile,
            tile_size: 256,
            bands: BandRequest::Single {
                band_1based: 1,
                rescale: (0.0, 255.0),
                colormap: ColormapName::Grayscale,
            },
            resample: ResampleMode::Nearest,
            format: OutputFormat::Png,
            unscale: false,
        };

        let (ok_engine, failed_engine) = tiler
            .render_mosaic_scenes_with_report(&skippable_scenes, &band1_req)
            .await
            .unwrap();
        assert!(!ok_engine.is_empty());
        assert_eq!(failed_engine.len(), 1);

        let mut failed_styled = Vec::new();
        let ok_styled = render_mosaic_scenes_styled(
            &tiler,
            &skippable_scenes,
            MosaicTileSpec {
                tile,
                tile_size: 8,
                style: band1_style.clone(),
                resample: ResampleMode::Nearest,
                format: OutputFormat::Png,
                unscale: false,
            },
            &opts_buf,
            false,
            true,
            &mut failed_styled,
            |_, _| {},
            |_, _| Ok(None),
            |_| ResampleMode::Nearest,
            |_, n_px, _, _| Ok(vec![255u8; n_px * 4]),
        )
        .await
        .unwrap();
        assert!(!ok_styled.is_empty());
        assert_eq!(failed_styled.len(), 1);

        let (ok_bbox, used_bbox, _failed_bbox) = render_mosaic_scenes_bbox_composite(
            &tiler,
            &skippable_scenes,
            [min_x, min_y, max_x, max_y],
            &CrsModel::Epsg3857,
            8,
            8,
            None,
            &bbox_opts,
            OutputFormat::Png,
            "image/png",
            |_, _| Ok(band1_style.clone()),
            |_, _, _| OutputFormat::Png,
            |_, _| {},
            |_, _| Ok(None),
            |_| ResampleMode::Nearest,
            |_, n_px, _, _| Ok(vec![255u8; n_px * 4]),
            |b, _, _| b,
        )
        .await
        .unwrap();
        assert!(!ok_bbox.is_empty());
        assert_eq!(used_bbox, vec![three_band_uri]);

        let _ = std::fs::remove_dir_all(one_band_path.parent().unwrap());
        let _ = std::fs::remove_dir_all(three_band_path.parent().unwrap());
    }

    #[tokio::test]
    async fn styled_mosaic_npy_f64_and_raw_f64_preserve_header_bands_and_nodata() {
        use cogzilla_proj::{TileCoord, tile_bounds_3857};
        use cogzilla_tiff::geotiff::{
            GeoTiffLayout, GeoTiffPhotometric, GeoTiffSample, GeoTiffSpec, write_geotiff,
        };
        use std::path::PathBuf;

        let tile = TileCoord { z: 9, x: 270, y: 173 };
        let (min_x, min_y, max_x, max_y) = tile_bounds_3857(tile);
        let dim = 16u32;
        let dir = std::env::temp_dir().join(format!(
            "cogzilla_render_ops_npy_f64_{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&dir);

        let write_scene = |name: &str, sample: GeoTiffSample, top_val: f64, bot_val: f64| -> PathBuf {
            let p = dir.join(name);
            let spec = GeoTiffSpec {
                width: dim,
                height: dim,
                bands: 2,
                sample,
                sample_format_tag: true,
                layout: GeoTiffLayout::Planar,
                photometric: GeoTiffPhotometric::MinIsBlack,
                extra_samples: &[],
                nodata: None,
                bbox: [min_x, min_y, max_x, max_y],
                epsg: 3857,
            };
            let bytes = write_geotiff(&spec, |buf| {
                for b in 0..2 {
                    for y in 0..dim {
                        for _x in 0..dim {
                            let base = if y < dim / 2 { top_val } else { bot_val };
                            let v = if base == -9999.0 { base } else { base + (b as f64) * 10.0 };
                            match sample {
                                GeoTiffSample::I32 => buf.extend_from_slice(&(v as i32).to_le_bytes()),
                                GeoTiffSample::F64 => buf.extend_from_slice(&v.to_le_bytes()),
                                _ => unreachable!(),
                            }
                        }
                    }
                }
            });
            std::fs::write(&p, bytes).unwrap();
            p
        };

        // Scene 1 has nodata (-9999) in top half and 16_777_217 in bottom half.
        // Scene 2 fills top half with 33_554_433.
        let s1_i32 = write_scene("s1_i32.tif", GeoTiffSample::I32, -9999.0, 16_777_217.0);
        let s2_i32 = write_scene("s2_i32.tif", GeoTiffSample::I32, 33_554_433.0, -9999.0);
        let s1_f64 = write_scene("s1_f64.tif", GeoTiffSample::F64, -9999.0, 16_777_217.25);

        let store = cogzilla_io::CogStore::new(16 * 1024 * 1024);
        let tiler = TilerContext::new(store, 16 * 1024 * 1024);

        let opts = MosaicTileRenderOpts {
            pixel_selection: Selection::First,
            nodata: Some(-9999.0),
            buffer: 0.0,
            unscale: false,
            return_mask: true,
            bidx_empty: false,
            has_expr: false,
            has_algorithm: false,
            has_custom_colormap: false,
            colormap_explicit: false,
            color_formula: None,
            quality_expr: None,
        };
        let style_2b = RenderStyle::MultiBand {
            bands_1based: vec![1, 2],
        };

        // 1. Multi-scene Int32 NpyF64 with nodata=-9999 -> scene 2 fills scene 1's masked top half.
        let scenes_i32 = vec![
            vec![s1_i32.to_string_lossy().into_owned()],
            vec![s2_i32.to_string_lossy().into_owned()],
        ];
        let mut failed = Vec::new();
        let npy_i32 = render_mosaic_scenes_styled(
            &tiler,
            &scenes_i32,
            MosaicTileSpec {
                tile,
                tile_size: dim,
                style: style_2b.clone(),
                resample: ResampleMode::Nearest,
                format: OutputFormat::NpyF64,
                unscale: false,
            },
            &opts,
            false,
            true,
            &mut failed,
            |_, _| {},
            |_, _| Ok(None),
            |_| ResampleMode::Nearest,
            |_, n_px, _, _| Ok(vec![0u8; n_px * 4]),
        )
        .await
        .unwrap();
        assert!(npy_i32.starts_with(b"\x93NUMPY"), "must have NPY header");
        let hdr_len = usize::from(u16::from_le_bytes([npy_i32[8], npy_i32[9]]));
        let hdr = std::str::from_utf8(&npy_i32[10..10 + hdr_len]).unwrap();
        assert!(hdr.contains("'<i4'"), "expected <i4 dtype, got {hdr}");
        assert!(hdr.contains("(3, 16, 16)"), "expected (3, 16, 16) shape, got {hdr}");
        let body = &npy_i32[10 + hdr_len..];
        let n_px = (dim * dim) as usize;
        assert_eq!(body.len(), 3 * n_px * 4);
        // Top-left came from scene 2 (33_554_433, 33_554_443); bottom-left came from scene 1 (16_777_217, 16_777_227).
        let top_b1 = i32::from_le_bytes(body[0..4].try_into().unwrap());
        let top_b2 = i32::from_le_bytes(body[n_px * 4..n_px * 4 + 4].try_into().unwrap());
        let bot_idx = (dim / 2 * dim) as usize;
        let bot_b1 = i32::from_le_bytes(body[bot_idx * 4..bot_idx * 4 + 4].try_into().unwrap());
        let bot_b2 = i32::from_le_bytes(
            body[(n_px + bot_idx) * 4..(n_px + bot_idx) * 4 + 4]
                .try_into()
                .unwrap(),
        );
        assert_eq!(top_b1, 33_554_433);
        assert_eq!(top_b2, 33_554_443);
        assert_eq!(bot_b1, 16_777_217);
        assert_eq!(bot_b2, 16_777_227);

        // 2. Single-scene Float64 RawF64 with nodata=-9999 -> top half NaN, bottom half exact f64.
        let scenes_f64 = vec![vec![s1_f64.to_string_lossy().into_owned()]];
        let raw_f64 = render_mosaic_scenes_styled(
            &tiler,
            &scenes_f64,
            MosaicTileSpec {
                tile,
                tile_size: dim,
                style: style_2b,
                resample: ResampleMode::Nearest,
                format: OutputFormat::RawF64,
                unscale: false,
            },
            &opts,
            false,
            true,
            &mut failed,
            |_, _| {},
            |_, _| Ok(None),
            |_| ResampleMode::Nearest,
            |_, n_px, _, _| Ok(vec![0u8; n_px * 4]),
        )
        .await
        .unwrap();
        assert_eq!(raw_f64.len(), 2 * n_px * 8);
        let f_top = f64::from_le_bytes(raw_f64[0..8].try_into().unwrap());
        let f_bot_b1 = f64::from_le_bytes(raw_f64[bot_idx * 8..bot_idx * 8 + 8].try_into().unwrap());
        let f_bot_b2 = f64::from_le_bytes(
            raw_f64[(n_px + bot_idx) * 8..(n_px + bot_idx) * 8 + 8]
                .try_into()
                .unwrap(),
        );
        assert!(f_top.is_nan(), "top half should be masked NaN");
        assert_eq!(f_bot_b1, 16_777_217.25);
        assert_eq!(f_bot_b2, 16_777_227.25);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn push_raw_f64_scene_to_fold_preserves_wide_values_1281() {
        let vals_a = [16_777_217.0_f64, 4_294_967_294.0, -1e300, 0.6];
        let vals_b = [2_147_483_647.0_f64, 4_294_967_295.0, 1e300, 0.6];
        let to_bytes = |xs: &[f64]| -> Vec<u8> {
            xs.iter().flat_map(|v| v.to_le_bytes()).collect()
        };
        let raw_a = to_bytes(&vals_a);
        let raw_b = to_bytes(&vals_b);

        let mut fold: Option<Fold<f64>> = None;
        let mut taken = 0usize;
        for raw in [&raw_a, &raw_b] {
            assert!(
                push_raw_f64_scene_to_fold(
                    &mut fold,
                    &mut taken,
                    &RawSceneFoldF64Params {
                        raw,
                        score_raw: None,
                        expected_nb: 1,
                        n_px: 4,
                        method: Selection::Highest,
                        integer: false,
                        absent: 0.0,
                        quality_expr: None,
                        limit_hint: "test",
                    },
                )
                .unwrap()
            );
        }
        let sel = fold.unwrap().finish().unwrap();
        assert_eq!(sel.bands, 1);
        assert_eq!(sel.values[0], 2_147_483_647.0);
        assert_eq!(sel.values[1], 4_294_967_295.0);
        assert_eq!(sel.values[2].to_bits(), 1e300_f64.to_bits());
        assert_eq!(sel.values[3].to_bits(), 0.6_f64.to_bits());
    }

    #[tokio::test]
    async fn open_scene_cogs_validates_bounds_and_reports_failing_asset_uri() {
        let store = cogzilla_io::MemoryByteStore::new();

        let err_empty = open_scene_cogs(&store, &[], None).await.unwrap_err();
        assert!(matches!(err_empty, TilerError::BadRequest(_)));

        let too_many: Vec<String> = (0..17).map(|i| format!("https://example.com/{i}.tif")).collect();
        let err_many = open_scene_cogs(&store, &too_many, None).await.unwrap_err();
        assert!(matches!(err_many, TilerError::BadRequest(_)));

        // Insert a valid tiny COG for the first asset, omit the second so it fails to fetch.
        let valid_uri = "https://example.com/ok.tif";
        let missing_uri = "https://example.com/missing-band.tif";
        let raw: Vec<u8> = vec![1.0f32; 16]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let tiff = write_geotiff_typed_f32_chw_with_options(
            &raw,
            SampleType::Float32,
            None,
            None,
            |v| v,
            cogzilla_tiff::geotiff::GeoTiffGridSpec {
                width: 4,
                height: 4,
                bbox: [0.0, 0.0, 100.0, 100.0],
                epsg: 3857,
                return_mask: false,
                options: GeoTiffWriteOptions::default(),
            },
        );
        store.insert(valid_uri, tiff);

        let err = open_scene_cogs(
            &store,
            &[valid_uri.to_string(), missing_uri.to_string()],
            None,
        )
        .await
        .unwrap_err();
        match err {
            TilerError::BadGateway(msg) => {
                assert!(
                    msg.contains("missing-band.tif"),
                    "expected failing asset URI in error, got: {msg}"
                );
                assert!(
                    !msg.contains("ok.tif"),
                    "must not blame first asset when second asset failed, got: {msg}"
                );
            }
            other => panic!("expected BadGateway for missing asset, got: {other:?}"),
        }
    }

    #[tokio::test]
    async fn open_scene_cogs_surfaces_fatal_error_over_earlier_recoverable_error() {
        use cogzilla_io::{ByteStore, IoError, RangeResponse};

        #[derive(Clone)]
        struct SlowFatalStore;

        impl ByteStore for SlowFatalStore {
            async fn get_range(
                &self,
                uri: &str,
                _offset: u64,
                _len: u64,
            ) -> Result<RangeResponse, IoError> {
                if uri.contains("forbidden") {
                    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
                    Err(IoError::Forbidden("ssrf blocked".into()))
                } else {
                    Err(IoError::HttpStatus {
                        status: 404,
                        url: uri.to_string(),
                    })
                }
            }

            async fn get_suffix(
                &self,
                _uri: &str,
                _suffix_len: u64,
            ) -> Result<Option<RangeResponse>, IoError> {
                Ok(None)
            }

            async fn get_size(&self, _uri: &str) -> Result<Option<u64>, IoError> {
                Ok(None)
            }

            async fn get_bytes_capped(
                &self,
                uri: &str,
                _max_bytes: usize,
            ) -> Result<Bytes, IoError> {
                Err(IoError::HttpStatus {
                    status: 404,
                    url: uri.to_string(),
                })
            }
        }

        impl CogBlockStore for SlowFatalStore {}

        // Asset 0 returns a fatal Forbidden error slower than asset 1's immediate 404;
        // open_scene_cogs must not let the earlier recoverable error swallow the fatal error.
        let err = open_scene_cogs(
            &SlowFatalStore,
            &[
                "https://blocked.internal/forbidden.tif".to_string(),
                "https://example.com/missing.tif".to_string(),
            ],
            None,
        )
        .await
        .unwrap_err();
        assert!(
            err.is_fatal(),
            "expected fatal Forbidden error to surface over earlier 404, got: {err:?}"
        );
    }

    #[tokio::test]
    async fn render_mosaic_scenes_pixel_selection_quality_expr_scores_raw_bands_with_expr() {
        use cogzilla_io::MemoryByteStore;
        use cogzilla_kernel::{ColormapName, ExprProgram};
        use cogzilla_proj::{TileCoord, tile_bounds_3857};
        use cogzilla_tiff::geotiff::{
            GeoTiffGridSpec, GeoTiffWriteOptions, write_geotiff_typed_f64_with_nodata_and_options,
        };

        let tile = TileCoord { z: 4, x: 8, y: 5 };
        let (w, s, e, n) = tile_bounds_3857(tile);
        let bbox_3857 = [w, s, e, n];
        let tile_size = 8u32;
        let px = (tile_size * tile_size) as usize;

        let make_cog = |b1: f64, b2: f64| -> Vec<u8> {
            let mut vals = Vec::with_capacity(2 * px);
            vals.extend(std::iter::repeat_n(b1, px));
            vals.extend(std::iter::repeat_n(b2, px));
            write_geotiff_typed_f64_with_nodata_and_options(
                &vals,
                2,
                SampleType::Float32,
                None,
                GeoTiffGridSpec {
                    width: tile_size,
                    height: tile_size,
                    bbox: bbox_3857,
                    epsg: 3857,
                    return_mask: false,
                    options: GeoTiffWriteOptions::default(),
                },
            )
            .to_vec()
        };

        let store = MemoryByteStore::new();
        store.insert("mem://render_ops_qe_a.tif", make_cog(20.0, 90.0));
        store.insert("mem://render_ops_qe_b.tif", make_cog(80.0, 10.0));
        let tiler = TilerContext::new(store, 4 * 1024 * 1024);
        let scenes = vec![
            vec!["mem://render_ops_qe_a.tif".to_string()],
            vec!["mem://render_ops_qe_b.tif".to_string()],
        ];
        let prog = ExprProgram::compile("b1").unwrap();

        for (style, quality_expr, method, expected) in [
            (
                RenderStyle::ExprVm {
                    prog: prog.clone(),
                    rescale: (0.0, 100.0),
                    colormap: ColormapName::Grayscale,
                },
                "b2",
                Selection::QualityHigh,
                20.0f32,
            ),
            (
                RenderStyle::ExprVm {
                    prog: prog.clone(),
                    rescale: (0.0, 100.0),
                    colormap: ColormapName::Grayscale,
                },
                "b2",
                Selection::QualityLow,
                80.0f32,
            ),
            // Lowered `expression=b1&quality_expr=b2` -> SingleBand(1) must still score raw b2!
            (
                RenderStyle::SingleBand {
                    band_1based: 1,
                    rescale: (0.0, 100.0),
                    colormap: ColormapName::Grayscale,
                },
                "b2",
                Selection::QualityHigh,
                20.0f32,
            ),
            (
                RenderStyle::SingleBand {
                    band_1based: 1,
                    rescale: (0.0, 100.0),
                    colormap: ColormapName::Grayscale,
                },
                "b2",
                Selection::QualityLow,
                80.0f32,
            ),
            // Lowered `expression=b2&quality_expr=b1` -> SingleBand(2) must score raw b1 (Scene B: 80 > 20 -> b2=10)!
            (
                RenderStyle::SingleBand {
                    band_1based: 2,
                    rescale: (0.0, 100.0),
                    colormap: ColormapName::Grayscale,
                },
                "b1",
                Selection::QualityHigh,
                10.0f32,
            ),
        ] {
            let mut failed = Vec::new();
            let raw = render_mosaic_scenes_pixel_selection(
                &tiler,
                &scenes,
                MosaicTileSpec {
                    tile,
                    tile_size,
                    style,
                    resample: ResampleMode::Nearest,
                    format: OutputFormat::RawF32,
                    unscale: false,
                },
                &MosaicTileRenderOpts {
                    pixel_selection: method,
                    nodata: None,
                    buffer: 0.0,
                    unscale: false,
                    return_mask: true,
                    bidx_empty: false,
                    has_expr: true,
                    has_algorithm: false,
                    has_custom_colormap: false,
                    colormap_explicit: false,
                    color_formula: None,
                    quality_expr: Some(quality_expr),
                },
                &mut failed,
                MosaicPixelSelectionCallbacks {
                    apply_unscale: |_: &mut RenderStyle, _: &[Arc<OpenedCog>]| {},
                    resolve_lut: |_: &OpenedCog, _: &RenderStyle| Ok(None),
                    resolve_resample: |_: &OpenedCog| ResampleMode::Nearest,
                    paint_fn: |_: Selected, _: usize, _: &RenderStyle, _: Option<&CustomColormap>| {
                        Ok(Vec::new())
                    },
                },
            )
            .await
            .unwrap();
            assert_eq!(raw.len(), px * 4);
            let vals: Vec<f32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect();
            assert!(
                vals.iter().all(|&v| (v - expected).abs() < 1e-4),
                "quality_expr={quality_expr} method={method:?}: expected {expected}, got {:?}",
                &vals[..4]
            );
        }
    }

    #[tokio::test]
    async fn render_mosaic_scenes_bidx_without_expression_scores_selected_band() {
        use cogzilla_io::MemoryByteStore;
        use cogzilla_kernel::ColormapName;
        use cogzilla_proj::{TileCoord, tile_bounds_3857};
        use cogzilla_tiff::geotiff::{
            GeoTiffGridSpec, GeoTiffWriteOptions, write_geotiff_typed_f64_with_nodata_and_options,
        };

        let tile = TileCoord { z: 4, x: 8, y: 5 };
        let (w, s, e, n) = tile_bounds_3857(tile);
        let bbox_3857 = [w, s, e, n];
        let tile_size = 8u32;
        let px = (tile_size * tile_size) as usize;

        let make_4band = |bands: [f64; 4]| -> Vec<u8> {
            let mut vals = Vec::with_capacity(4 * px);
            for b in bands {
                vals.extend(std::iter::repeat_n(b, px));
            }
            write_geotiff_typed_f64_with_nodata_and_options(
                &vals,
                4,
                SampleType::Float32,
                None,
                GeoTiffGridSpec {
                    width: tile_size,
                    height: tile_size,
                    bbox: bbox_3857,
                    epsg: 3857,
                    return_mask: false,
                    options: GeoTiffWriteOptions::default(),
                },
            )
            .to_vec()
        };

        // bidx=2&quality_expr=b1&pixel_selection=quality_high (no expression -> has_expr=false)
        // Scene 1: (10, 200, 50, 90), Scene 2: (20, 100, 150, 10) -> scene 1 (200) must win!
        let store = MemoryByteStore::new();
        store.insert("mem://render_ops_bidx_s1.tif", make_4band([10.0, 200.0, 50.0, 90.0]));
        store.insert("mem://render_ops_bidx_s2.tif", make_4band([20.0, 100.0, 150.0, 10.0]));
        let tiler = TilerContext::new(store, 4 * 1024 * 1024);
        let scenes = vec![
            vec!["mem://render_ops_bidx_s1.tif".to_string()],
            vec!["mem://render_ops_bidx_s2.tif".to_string()],
        ];

        let mut failed = Vec::new();
        let raw = render_mosaic_scenes_pixel_selection(
            &tiler,
            &scenes,
            MosaicTileSpec {
                tile,
                tile_size,
                style: RenderStyle::SingleBand {
                    band_1based: 2,
                    rescale: (0.0, 255.0),
                    colormap: ColormapName::Grayscale,
                },
                resample: ResampleMode::Nearest,
                format: OutputFormat::RawF32,
                unscale: false,
            },
            &MosaicTileRenderOpts {
                pixel_selection: Selection::QualityHigh,
                nodata: None,
                buffer: 0.0,
                unscale: false,
                return_mask: true,
                bidx_empty: false,
                has_expr: false,
                has_algorithm: false,
                has_custom_colormap: false,
                colormap_explicit: false,
                color_formula: None,
                quality_expr: Some("b1"),
            },
            &mut failed,
            MosaicPixelSelectionCallbacks {
                apply_unscale: |_: &mut RenderStyle, _: &[Arc<OpenedCog>]| {},
                resolve_lut: |_: &OpenedCog, _: &RenderStyle| Ok(None),
                resolve_resample: |_: &OpenedCog| ResampleMode::Nearest,
                paint_fn: |_: Selected, _: usize, _: &RenderStyle, _: Option<&CustomColormap>| {
                    Ok(Vec::new())
                },
            },
        )
        .await
        .unwrap();
        assert_eq!(raw.len(), px * 4);
        let vals: Vec<f32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        assert!(
            vals.iter().all(|&v| (v - 200.0).abs() < 1e-4),
            "bidx=2&quality_expr=b1 without expression: expected scene 1 (200.0), got {:?}",
            &vals[..4]
        );
    }

    #[tokio::test]
    async fn render_mosaic_scenes_quality_expr_skips_nan_expression_output() {
        use cogzilla_io::MemoryByteStore;
        use cogzilla_kernel::{ColormapName, ExprProgram};
        use cogzilla_proj::{TileCoord, tile_bounds_3857};
        use cogzilla_tiff::geotiff::{
            GeoTiffGridSpec, GeoTiffWriteOptions, write_geotiff_typed_f64_with_nodata_and_options,
        };

        let tile = TileCoord { z: 4, x: 8, y: 5 };
        let (w, s, e, n) = tile_bounds_3857(tile);
        let bbox_3857 = [w, s, e, n];
        let tile_size = 8u32;
        let px = (tile_size * tile_size) as usize;

        let make_cog = |b1: f64, b2: f64, nodata: Option<f64>| -> Vec<u8> {
            let mut vals = Vec::with_capacity(2 * px);
            vals.extend(std::iter::repeat_n(b1, px));
            vals.extend(std::iter::repeat_n(b2, px));
            write_geotiff_typed_f64_with_nodata_and_options(
                &vals,
                2,
                SampleType::Float32,
                nodata,
                GeoTiffGridSpec {
                    width: tile_size,
                    height: tile_size,
                    bbox: bbox_3857,
                    epsg: 3857,
                    return_mask: false,
                    options: GeoTiffWriteOptions::default(),
                },
            )
            .to_vec()
        };

        let store = MemoryByteStore::new();
        // Case 1: expression=(b1-b2)/(b1+b2)&quality_expr=b1&pixel_selection=quality_low
        // Scene 1: (0, 0) -> 0/0=NaN, raw b1=0; Scene 2: (3, 1) -> 0.5, raw b1=3 -> Scene 2 (0.5) must win!
        store.insert("mem://render_ops_nan_div_s1.tif", make_cog(0.0, 0.0, None));
        store.insert("mem://render_ops_nan_div_s2.tif", make_cog(3.0, 1.0, None));
        // Case 2: expression=b1&quality_expr=b2&pixel_selection=quality_high with nodata in b1
        // Scene 1: (-9999, 90) with nodata=-9999 -> b1=NaN, raw b2=90; Scene 2: (80, 10) -> b1=80, raw b2=10 -> Scene 2 (80) must win!
        store.insert("mem://render_ops_nan_nd_s1.tif", make_cog(-9999.0, 90.0, Some(-9999.0)));
        store.insert("mem://render_ops_nan_nd_s2.tif", make_cog(80.0, 10.0, Some(-9999.0)));
        let tiler = TilerContext::new(store, 4 * 1024 * 1024);

        let div_prog = ExprProgram::compile("(b1-b2)/(b1+b2)").unwrap();
        let b1_prog = ExprProgram::compile("b1").unwrap();

        for (scenes, style, quality_expr, method, expected) in [
            (
                vec![
                    vec!["mem://render_ops_nan_div_s1.tif".to_string()],
                    vec!["mem://render_ops_nan_div_s2.tif".to_string()],
                ],
                RenderStyle::ExprVm {
                    prog: div_prog,
                    rescale: (-1.0, 1.0),
                    colormap: ColormapName::Grayscale,
                },
                "b1",
                Selection::QualityLow,
                0.5f32,
            ),
            (
                vec![
                    vec!["mem://render_ops_nan_nd_s1.tif".to_string()],
                    vec!["mem://render_ops_nan_nd_s2.tif".to_string()],
                ],
                RenderStyle::ExprVm {
                    prog: b1_prog,
                    rescale: (0.0, 100.0),
                    colormap: ColormapName::Grayscale,
                },
                "b2",
                Selection::QualityHigh,
                80.0f32,
            ),
        ] {
            let mut failed = Vec::new();
            let raw = render_mosaic_scenes_pixel_selection(
                &tiler,
                &scenes,
                MosaicTileSpec {
                    tile,
                    tile_size,
                    style,
                    resample: ResampleMode::Nearest,
                    format: OutputFormat::RawF32,
                    unscale: false,
                },
                &MosaicTileRenderOpts {
                    pixel_selection: method,
                    nodata: None,
                    buffer: 0.0,
                    unscale: false,
                    return_mask: true,
                    bidx_empty: false,
                    has_expr: true,
                    has_algorithm: false,
                    has_custom_colormap: false,
                    colormap_explicit: false,
                    color_formula: None,
                    quality_expr: Some(quality_expr),
                },
                &mut failed,
                MosaicPixelSelectionCallbacks {
                    apply_unscale: |_: &mut RenderStyle, _: &[Arc<OpenedCog>]| {},
                    resolve_lut: |_: &OpenedCog, _: &RenderStyle| Ok(None),
                    resolve_resample: |_: &OpenedCog| ResampleMode::Nearest,
                    paint_fn: |_: Selected, _: usize, _: &RenderStyle, _: Option<&CustomColormap>| {
                        Ok(Vec::new())
                    },
                },
            )
            .await
            .unwrap();
            let vals: Vec<f32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect();
            assert!(
                vals.iter().all(|&v| (v - expected).abs() < 1e-4),
                "quality_expr={quality_expr} method={method:?}: expected {expected}, got {:?}",
                &vals[..4]
            );
        }
    }

    #[test]
    fn paint_selected_renders_gray_rgb_rescales_custom_lut_and_formula() {
        // 1-band MultiBand with numeric rescale (0..10) -> mid value 5 maps near 128 gray.
        let sel1 = Selected { bands: 1, values: vec![0.0, 5.0, 10.0, f32::NAN] };
        let style1 = RenderStyle::MultiBand { bands_1based: vec![1] };
        let rgba = paint_selected(
            sel1.clone(),
            4,
            &style1,
            &[(0.0, 10.0)],
            cogzilla_kernel::ColormapName::Grayscale,
            None,
            None,
        );
        assert_eq!(&rgba[0..4], &[0, 0, 0, 255]);
        assert!((rgba[4] as i16 - 128).abs() <= 1 && rgba[7] == 255);
        assert_eq!(&rgba[8..12], &[255, 255, 255, 255]);
        assert_eq!(&rgba[12..16], &[0, 0, 0, 0]);

        // 3-band MultiBand with per-band rescales.
        let sel3 = Selected { bands: 3, values: vec![5.0, 10.0, 20.0] };
        let style3 = RenderStyle::MultiBand { bands_1based: vec![1, 2, 3] };
        let rgba3 = paint_selected(
            sel3,
            1,
            &style3,
            &[(0.0, 10.0), (0.0, 10.0), (0.0, 20.0)],
            cogzilla_kernel::ColormapName::Grayscale,
            None,
            None,
        );
        assert!((rgba3[0] as i16 - 128).abs() <= 1);
        assert_eq!((rgba3[1], rgba3[2], rgba3[3]), (255, 255, 255));

        // Custom colormap lookup on 1-band Gray.
        let custom = CustomColormap::parse_opt(r#"{"0":[10,20,30,255],"10":[40,50,60,255]}"#, false, false)
            .unwrap()
            .unwrap();
        let rgba_lut = paint_selected(
            sel1,
            4,
            &style1,
            &[],
            cogzilla_kernel::ColormapName::Grayscale,
            Some(&custom),
            None,
        );
        assert_eq!(&rgba_lut[0..4], &[10, 20, 30, 255]);
        assert_eq!(&rgba_lut[8..12], &[40, 50, 60, 255]);
        assert_eq!(&rgba_lut[12..16], &[0, 0, 0, 0]);
    }
}
