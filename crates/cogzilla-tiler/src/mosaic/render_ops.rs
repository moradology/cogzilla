//! Mosaic tile rendering, scene opening, and pixel-selection compositing helpers.

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::pixel_selection::{Fold, Selected, Selection};
use cogzilla_kernel::{
    ColorFormula, ColormapName, CustomColormapLookup, OutputFormat, ResampleMode,
};
use cogzilla_proj::CrsModel;
use cogzilla_raster::SampleType;
use futures_util::stream::{FuturesUnordered, StreamExt};

use crate::array_type::{DtypeRule, SceneRounding, wider_type_many};
use crate::bbox::{BboxRenderRequest, render_bbox_with_request};
use crate::block_store::{CogBlockStore, next_block_store_cog_id};
use crate::cog::{TileDispatch, TilerContext, block_in_place_if_multithread};
use crate::encode::{encode_mosaic_rgba_output, encode_raw_f32_or_npy, encode_rgba_output};
use crate::error::{TilerError, asset_fetch_error};
use crate::geo::web_mercator_buffered_3857_bbox;
use crate::mosaic::count::{CountAlgorithm, CountGrid, CountPart};
use crate::mosaic::engine::{MAX_MOSAIC_SCENES_PER_TILE, is_skippable_scene_error, on_one_grid};
use crate::mosaic::fold::{
    FirstCanvas, FoldStep, MosaicFoldState, OpenFold, SceneErrorTracker,
    encode_f64_raw_or_npy_with_alpha, encode_rgba_with_gpu_fallback, promote_by_last_band_style,
    resolve_f64_npy_sample_type, scene_absent_f64, scene_samples, style_is_full_identity_bands,
};
use crate::mosaic::loader::OrderedLoads;
pub use crate::mosaic::loader::headers::MosaicHeaders;
use crate::ortho::OrthoOptions;
use crate::output::select::DefaultBands;
use crate::plan::RenderStyle;
use crate::plan::dims::apply_unscale_cogs;
use crate::plan::tile::ResolvedTileRequest;
use crate::stac::multi_asset::render_mixed_grid_bbox_with_ortho;
use crate::style::resolve::{RescaleSpec, numeric_rescale_at};

/// Hard memory budget (64 MiB) for `pixel_selection=median`, which must buffer
/// per-scene planes in order to compute exact per-pixel medians.
pub const MAX_MEDIAN_BUFFER_BYTES: usize = 64 * 1024 * 1024;

pub use crate::style::paint::paint_selected;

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

pub use crate::plan::dims::reads_whole_numbers;

pub fn scene_data_bands_and_dtype(cogs: &[Arc<OpenedCog>]) -> (u16, SampleType) {
    let (bands, sample_type) = scene_default_bands_and_dtype(cogs);
    (bands.count(), sample_type)
}

/// The bands a scene gives by default: a lone raster's data bands, or one band per asset.
pub fn scene_default_bands_and_dtype(cogs: &[Arc<OpenedCog>]) -> (DefaultBands, SampleType) {
    if let [cog] = cogs {
        let full = cog.index.full_res();
        (DefaultBands::of(full), full.sample_type)
    } else {
        let st = wider_type_many(cogs.iter().map(|c| c.index.full_res().sample_type))
            .unwrap_or(SampleType::Float32);
        ((cogs.len().min(u16::MAX as usize) as u16).into(), st)
    }
}

pub async fn open_scene_cogs<S: CogBlockStore>(
    store: &S,
    scene: &[String],
    nodata: Option<f64>,
) -> Result<Vec<Arc<OpenedCog>>, TilerError> {
    open_scene_cogs_with_headers(store, scene, nodata, None).await
}

async fn open_scene_cogs_with_headers<S: CogBlockStore>(
    store: &S,
    scene: &[String],
    nodata: Option<f64>,
    headers: Option<&MosaicHeaders>,
) -> Result<Vec<Arc<OpenedCog>>, TilerError> {
    crate::work::current_cancel_probe().check()?;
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
    if let [href] = scene {
        let cog = match headers.and_then(|headers| headers.get(href)) {
            Some(result) => result,
            None => store.open_cog(href, next_block_store_cog_id()).await,
        }
        .map_err(|e| asset_fetch_error(href, e))?;
        return Ok(vec![store.with_nodata(&cog, nodata)]);
    }
    // Poll concurrent opens in the render task so its COG read scope sees every asset.
    let mut opens = FuturesUnordered::new();
    for (idx, url) in scene.iter().enumerate() {
        opens.push(async move {
            let result = match headers.and_then(|headers| headers.get(url)) {
                Some(result) => result,
                None => store.open_cog(url, next_block_store_cog_id()).await,
            }
            .map_err(|e| asset_fetch_error(url, e));
            (idx, result)
        });
    }
    let mut slots: Vec<Option<Arc<OpenedCog>>> = vec![None; scene.len()];
    let mut first_err: Option<(usize, TilerError)> = None;
    while let Some((idx, result)) = opens.next().await {
        match result {
            Ok(cog) => slots[idx] = Some(store.with_nodata(&cog, nodata)),
            Err(e) if e.is_fatal() => return Err(e),
            Err(e) => {
                if first_err.as_ref().is_none_or(|(best, _)| idx < *best) {
                    first_err = Some((idx, e));
                }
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
    let probe = crate::work::current_cancel_probe();
    for scene in scenes {
        probe.check()?;
        match open_scene_cogs(store, scene, None).await {
            Ok(cogs) => return Ok(cogs),
            Err(e) if is_skippable_scene_error(&e) => last_err = Some(e),
            Err(e) => return Err(e),
        }
    }
    Err(last_err
        .unwrap_or_else(|| TilerError::Upstream("mosaic contains no readable scenes".into())))
}

/// Open one scene's COGs using the unified mosaic error policy: skippable per-scene errors
/// (including open-time `NotFound`) record the scene URLs and `last_err` in `tracker` and return
/// `Ok(None)`, while fatal or request-level errors (`BadRequest`, `PayloadTooLarge`, etc.)
/// propagate immediately.
pub(crate) async fn try_open_scene_cogs<S: CogBlockStore>(
    store: &S,
    scene: &[String],
    nodata: Option<f64>,
    tracker: &mut SceneErrorTracker,
    headers: Option<&MosaicHeaders>,
) -> Result<Option<Vec<Arc<OpenedCog>>>, TilerError> {
    match open_scene_cogs_with_headers(store, scene, nodata, headers).await {
        Ok(cogs) => Ok(Some(cogs)),
        Err(e) => {
            tracker.record_open_error(scene, e, true, false)?;
            Ok(None)
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct SceneFoldMeta {
    pub(crate) dtype_rule: DtypeRule,
    pub(crate) integer: bool,
    /// The scene's [`SceneRounding`], put on `raw` as it enters the fold.
    pub(crate) round: Option<SceneRounding>,
    /// The [`SceneRounding`] of the bands in `score_raw`, which may differ from `round` (an
    /// expression's output is not rounded, the plain bands it scores on are).
    pub(crate) score_round: Option<SceneRounding>,
    pub(crate) absent: f64,
}

impl SceneFoldMeta {
    pub(crate) fn for_scene(
        cogs: &[Arc<OpenedCog>],
        bands: &RenderStyle,
        sample_type: SampleType,
        resample: ResampleMode,
        unscale: bool,
        nodata: Option<f64>,
    ) -> Self {
        let dtype_rule: DtypeRule = cogs
            .iter()
            .map(|c| c.index.full_res().sample_type)
            .collect();
        let integer =
            reads_whole_numbers(unscale, bands, sample_type) && dtype_rule.is_all_integer();
        let round = SceneRounding::of(integer, sample_type, resample);
        let score_round = SceneRounding::of(
            !unscale && dtype_rule.is_all_integer(),
            sample_type,
            resample,
        );
        let absent = last_band_absent(bands, cogs, nodata);
        Self {
            dtype_rule,
            integer,
            round,
            score_round,
            absent,
        }
    }
}

pub(crate) struct RawSceneFoldParams<'a> {
    pub working_limit: usize,
    pub(crate) raw: &'a [u8],
    pub(crate) score_raw: Option<&'a [u8]>,
    pub(crate) last_band_scores: Option<&'a SampledLastBand>,
    pub(crate) n_px: usize,
    pub(crate) method: Selection,
    pub(crate) meta: SceneFoldMeta,
    pub(crate) quality_expr: Option<&'a str>,
    pub(crate) limit_hint: &'a str,
}

fn push_raw_scene_to_fold<'a, T>(
    step: &mut Option<FoldStep<T>>,
    taken: &mut usize,
    nb: usize,
    p: &RawSceneFoldParams<'a>,
) -> Result<bool, TilerError>
where
    T: cogzilla_kernel::pixel_selection::Sample
        + super::engine::FloatPixel
        + crate::array_type::RoundSample,
{
    let RawSceneFoldParams {
        working_limit,
        raw,
        score_raw,
        last_band_scores,
        n_px,
        method,
        meta:
            SceneFoldMeta {
                dtype_rule,
                integer,
                round,
                score_round,
                absent,
            },
        quality_expr,
        limit_hint,
    } = *p;
    if step.as_ref().is_some_and(FoldStep::is_done) {
        return Ok(false);
    }
    let stride_bytes = n_px * T::BYTES;
    let score_pair = match score_raw {
        Some(sr) if method.accepts_quality_expr() => {
            if !sr.len().is_multiple_of(stride_bytes) {
                return Ok(false);
            }
            let snb = sr.len() / stride_bytes;
            if snb == 0 {
                return Ok(false);
            }
            Some((sr, snb))
        }
        _ => None,
    };
    // Count follows the validity of the first selected band, whatever the scene's
    // other bands are. A count fold therefore admits one plane from each scene.
    crate::work::current_cancel_probe().check()?;
    let fold_bands = if method == Selection::Count { 1 } else { nb };
    let score_nb = score_pair.map_or(fold_bands, |(_, snb)| snb);
    let open = match step.take() {
        Some(FoldStep::Continue(open)) => open,
        Some(done @ FoldStep::Done(_)) => {
            *step = Some(done);
            return Ok(false);
        }
        None => {
            super::fold::validate_last_band_input(method, nb)?;
            Fold::<T>::check_working_limit(method, fold_bands, n_px, working_limit, limit_hint)?;
            let fold = Fold::<T>::try_new_with_score_bands(
                method,
                fold_bands,
                score_nb,
                n_px,
                quality_expr,
            )?;
            OpenFold::new(
                fold,
                dtype_rule.resolve().unwrap_or(SampleType::Float32),
                dtype_rule,
            )
        }
    };
    if method.by_last_band() && open.bands() != fold_bands {
        return Err(super::fold::inconsistent_last_band_layout(
            method,
            open.bands(),
            fold_bands,
        ));
    }
    if open.bands() != fold_bands
        || (method.accepts_quality_expr() && open.score_bands() != score_nb)
    {
        *step = Some(FoldStep::Continue(open));
        return Ok(false);
    }
    *taken += 1;
    Fold::<T>::check_held_limit(
        method,
        *taken,
        fold_bands,
        n_px,
        MAX_MEDIAN_BUFFER_BYTES,
        limit_hint,
    )?;
    let score_vals: Option<Vec<T>> =
        score_pair.map(|(sr, _)| scene_samples(sr, score_round).collect());
    let vals = scene_samples(raw, round);
    *step = Some(match score_vals.as_deref() {
        _ if method.by_last_band() => open.push_last_band_scene(
            vals,
            dtype_rule,
            integer,
            T::from_f64(absent),
            last_band_scores.map(SampledLastBand::borrowed),
        ),
        Some(score) => open.push_scene_with_score_planes(vals, score, dtype_rule, integer),
        None => open.push_scene(vals, dtype_rule, integer),
    });
    Ok(true)
}

/// Validate, lazily initialize, check memory budgets, and fold one raw `f32` CHW scene
/// into `step`. Returns `Ok(true)` if the scene was added or `Ok(false)` if its shape
/// did not match.
pub(crate) fn push_raw_f32_scene_to_fold(
    step: &mut Option<FoldStep<f32>>,
    taken: &mut usize,
    p: &RawSceneFoldParams<'_>,
) -> Result<bool, TilerError> {
    if p.n_px == 0 || !p.raw.len().is_multiple_of(p.n_px * 4) {
        return Ok(false);
    }
    let nb = p.raw.len() / (p.n_px * 4);
    if nb == 0 {
        return Ok(false);
    }
    push_raw_scene_to_fold(step, taken, nb, p)
}

/// Validate, lazily initialize, check memory budgets, and fold one raw `f64` CHW scene
/// into `step`. Returns `Ok(true)` if the scene was added or `Ok(false)` if its shape
/// did not match.
pub(crate) fn push_raw_f64_scene_to_fold(
    step: &mut Option<FoldStep<f64>>,
    taken: &mut usize,
    expected_nb: usize,
    p: &RawSceneFoldParams<'_>,
) -> Result<bool, TilerError> {
    if p.n_px == 0 {
        return Ok(false);
    }
    let nb = expected_nb.max(1);
    crate::buffer::ChwShape::new(nb, 1, p.n_px).validate_byte_len(8, p.raw.len())?;
    push_raw_scene_to_fold(step, taken, nb, p)
}

use crate::mosaic::fold::SampledLastBand;

/// Sample the comparison band in its source representation. For a single COG the same
/// sampler also supplies the payload, so the score and its data use identical coordinates.
async fn sample_wide_last_band_scene<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    base: &BboxRenderRequest<'_>,
    absent: Option<f64>,
) -> Result<Option<(Option<Bytes>, SampledLastBand)>, TilerError> {
    use crate::exact_f64::{ExactF64RenderRequest, ExactSamples, sample_exact_array};

    let Some(bands) = base.style.direct_band_indices() else {
        return Ok(None);
    };
    let Some(&score_band) = bands.last() else {
        return Ok(None);
    };
    let score_only = [1];
    let (cog, bands_to_sample) = if let [cog] = cogs {
        (cog, bands)
    } else {
        let Some(cog) = cogs.get(usize::from(score_band.saturating_sub(1))) else {
            return Ok(None);
        };
        (cog, score_only.as_slice())
    };
    let kind = cog.index.full_res().sample_type;
    if !kind.needs_f64() && !base.unscale && base.resample == ResampleMode::Nearest {
        return Ok(None);
    }
    let pixels = base.width as usize * base.height as usize;
    if base.width > 4096 || base.height > 4096 {
        return Err(TilerError::BadRequest(
            "last-band score grid exceeds the sampler dimensions".into(),
        ));
    }
    let _reservation = tiler.reserve_exact_sampling(pixels, bands_to_sample.len())?;
    let ortho = OrthoOptions::default();
    let req = ExactF64RenderRequest {
        bbox: base.bbox,
        dst_crs: base.dst_crs,
        native_preview: false,
        width: base.width,
        height: base.height,
        poly_mask: base.poly_mask,
        bands_1based: bands_to_sample,
        resample: base.resample,
        nodata_override: base.nodata_override,
        unscale: base.unscale,
        out_kind: kind,
        return_mask: true,
        as_raw_f64: false,
        allow_empty: cogs.len() != 1,
        ortho: &ortho,
    };
    fn raw_scene(
        cogs: &[Arc<OpenedCog>],
        fmt: OutputFormat,
        values: impl Iterator<Item = f64>,
    ) -> Option<Bytes> {
        if cogs.len() != 1 {
            return None;
        }
        Some(if matches!(fmt, OutputFormat::RawF64) {
            values.flat_map(f64::to_le_bytes).collect::<Vec<_>>().into()
        } else {
            values
                .flat_map(|v| (v as f32).to_le_bytes())
                .collect::<Vec<_>>()
                .into()
        })
    }
    let samples = sample_exact_array(tiler, cog, &req).await?;
    let raw = match &samples {
        ExactSamples::Signed(v) => raw_scene(
            cogs,
            base.format,
            v.iter().map(|v| v.map_or(f64::NAN, |v| v as f64)),
        ),
        ExactSamples::Unsigned(v) => raw_scene(
            cogs,
            base.format,
            v.iter().map(|v| v.map_or(f64::NAN, |v| v as f64)),
        ),
        ExactSamples::Float(v) => raw_scene(cogs, base.format, v.iter().copied()),
    };
    let (_, scores) = SampledLastBand::from_exact_samples(
        samples,
        bands_to_sample.len(),
        pixels,
        kind,
        &cog.index,
        absent,
        base.unscale,
        base.resample,
        false,
    );
    Ok(Some((raw, scores)))
}

/// Resolve the nodata sentinel from the source of the selected score band.
pub(crate) fn last_band_absent(
    style: &RenderStyle,
    cogs: &[Arc<OpenedCog>],
    nodata_override: Option<f64>,
) -> f64 {
    let cog = style
        .direct_band_indices()
        .and_then(|bands| bands.last())
        .and_then(|band| cogs.get(usize::from(band.saturating_sub(1))))
        .or_else(|| cogs.last());
    cog.map_or(nodata_override.unwrap_or(0.0), |cog| {
        scene_absent_f64(nodata_override, cog)
    })
}

pub(super) fn visual_rgb_fold(
    method: Selection,
    format: OutputFormat,
    style: &RenderStyle,
    has_expr: bool,
) -> bool {
    !has_expr
        && matches!(style, RenderStyle::Rgb { .. })
        && matches!(
            method,
            Selection::Highest
                | Selection::Lowest
                | Selection::Mean
                | Selection::Median
                | Selection::Stdev
        )
        && crate::cog::visual_rgb_format(format)
}

/// Carry opacity independently of scene rounding and RGB styling. A scene with
/// no continuous alpha contributes opaque coverage wherever it has valid RGB.
#[derive(Default)]
pub(super) struct OpacityFold {
    fold: Option<Fold<f32>>,
    // Until the first translucent scene, only counts are needed (at most 64 scenes).
    opaque: Vec<u8>,
    scenes: usize,
}
impl OpacityFold {
    pub(super) fn active(&self) -> bool {
        self.fold.is_some()
    }

    pub(super) fn push(
        &mut self,
        method: Selection,
        raw: &[u8],
        alpha: Option<&[u8]>,
        pixels: usize,
    ) -> Result<(), TilerError> {
        // Variance describes color, not coverage. Equal opacities must remain visible.
        let reducer = if method == Selection::Stdev {
            Selection::Mean
        } else {
            method
        };
        let at = |buf: &[u8], i: usize| {
            let b = &buf[4 * i..4 * i + 4];
            f32::from_le_bytes([b[0], b[1], b[2], b[3]])
        };
        let valid = |i: usize| (0..3).any(|c| at(raw, c * pixels + i).is_finite());
        self.scenes += 1;
        if alpha.is_none() && self.fold.is_none() {
            self.opaque.resize(pixels, 0);
            for (i, n) in self.opaque.iter_mut().enumerate() {
                *n += u8::from(valid(i));
            }
            return Ok(());
        }
        Fold::<f32>::check_held_limit(
            reducer,
            self.scenes,
            4,
            pixels,
            MAX_MEDIAN_BUFFER_BYTES,
            "mosaic dimensions",
        )?;
        let fold = match &mut self.fold {
            Some(fold) => fold,
            None => {
                let mut fold = Fold::try_new(reducer, 1, pixels, None)?;
                // These reducers are order independent. Reconstruct the prior opaque
                // contributions without retaining an extra plane per RGB scene.
                for rank in 0..self.scenes - 1 {
                    fold.add(
                        self.opaque.iter().map(|&n| {
                            if rank < usize::from(n) {
                                255.
                            } else {
                                f32::NAN
                            }
                        }),
                        false,
                    );
                }
                self.opaque = Vec::new();
                self.fold.insert(fold)
            }
        };
        fold.add(
            (0..pixels).map(|i| {
                if valid(i) {
                    alpha.map_or(255., |a| at(a, i))
                } else {
                    f32::NAN
                }
            }),
            false,
        );
        Ok(())
    }
    pub(super) fn apply(self, rgba: &mut [u8]) {
        if let Some(alpha) = self.fold.and_then(Fold::finish) {
            cogzilla_kernel::apply_continuous_alpha_to_rgba(rgba, &alpha.values);
        }
    }
}

pub(crate) struct RenderedFoldScene {
    pub alpha: Option<Bytes>,
    pub raw: Bytes,
    pub score_raw: Option<Bytes>,
    pub last_band_scores: Option<SampledLastBand>,
}

/// Render one scene's output buffer together with optional raw pre-expression score planes
/// as a single fallible operation so callers can pass the pair through
/// [`SceneErrorTracker::observe_render`] once.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn render_scene_with_prepaid_score_raw<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    has_expr: bool,
    method: Selection,
    data_bands: DefaultBands,
    cogs: &[Arc<OpenedCog>],
    base: &BboxRenderRequest<'_>,
    nodata_override: Option<f64>,
    visual_rgb: bool,
    (data_credit, score_credit): (u64, u64),
) -> Result<RenderedFoldScene, TilerError> {
    let (raw, last_band_scores) = if method.by_last_band() {
        sample_wide_last_band_scene(tiler, cogs, base, nodata_override)
            .await?
            .map_or((None, None), |(raw, scores)| (raw, Some(scores)))
    } else {
        (None, None)
    };
    let mut raw = match raw {
        Some(raw) => raw,
        None => {
            crate::bbox::core::with_scene_scratch(
                data_credit,
                render_scene_inner(tiler, cogs, base, visual_rgb),
            )
            .await?
        }
    };
    let score_raw = if has_expr
        && method.accepts_quality_expr()
        && data_bands.count() >= 1
        && !style_is_full_identity_bands(base.style, data_bands)
    {
        let raw_style = RenderStyle::MultiBand {
            bands_1based: data_bands.iter().collect(),
        };
        Some(
            crate::bbox::core::with_scene_scratch(
                score_credit,
                render_scene_crs_bbox(
                    tiler,
                    cogs,
                    &BboxRenderRequest {
                        style: &raw_style,
                        ..*base
                    },
                ),
            )
            .await?,
        )
    } else {
        None
    };
    let pixels = base.width as usize * base.height as usize;
    let alpha = (visual_rgb && raw.len() == 16 * pixels).then(|| raw.split_off(12 * pixels));
    Ok(RenderedFoldScene {
        alpha,
        raw,
        score_raw,
        last_band_scores,
    })
}

/// Render a scene to be counted, one of the `parts` of its grid at a time.
pub(super) async fn render_count_scene<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    base: &BboxRenderRequest<'_>,
    parts: &[CountPart],
    credit: u64,
) -> Result<RenderedFoldScene, TilerError> {
    let wide = base.format == OutputFormat::RawF64;
    let sample = if wide { 8 } else { 4 };
    let pixels = base.width as usize * base.height as usize;
    let mut raw = Vec::new();
    let mut absent = None;
    for part in parts {
        let req = BboxRenderRequest {
            bbox: part.grid.bbox,
            width: part.grid.width,
            height: part.grid.height,
            ..*base
        };
        let render = render_scene_crs_bbox(tiler, cogs, &req);
        let bytes = match crate::bbox::core::with_scene_scratch(credit, render).await {
            Ok(bytes) => bytes,
            // The scene is elsewhere on the grid, if anywhere.
            Err(err @ (TilerError::NotFound(_) | TilerError::OutOfBounds(_))) => {
                absent = Some(err);
                continue;
            }
            Err(err) => return Err(err),
        };
        if raw.is_empty() {
            let values = bytes.len() / sample / part.grid.pixels() * pixels;
            raw = if wide {
                f64::NAN.to_le_bytes().repeat(values)
            } else {
                f32::NAN.to_le_bytes().repeat(values)
            };
        }
        part.copy(&bytes, &mut raw, (base.width, base.height), sample);
    }
    match absent {
        Some(err) if raw.is_empty() => Err(err),
        _ => Ok(RenderedFoldScene {
            alpha: None,
            raw: raw.into(),
            score_raw: None,
            last_band_scores: None,
        }),
    }
}

/// Complete single-scene payload for `Selection::First` compositing, fetched atomically so
/// [`SceneErrorTracker::observe_render`] can skip a failed companion alpha read cleanly.
pub(crate) enum FirstScenePayload {
    Raw(Bytes),
    PackedNpy(Bytes),
    RawWithAlpha { raw: Bytes, alpha_npy: Bytes },
}

impl FirstScenePayload {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn push_f64(
        &self,
        acc: &mut FirstCanvas,
        expected_nb: usize,
        h: usize,
        w: usize,
        round: Option<SceneRounding>,
        scene_rule: DtypeRule,
        alpha_out: Option<&mut [f32]>,
        used_continuous_alpha: &mut bool,
    ) -> Result<bool, TilerError> {
        crate::work::current_cancel_probe().check()?;
        let (pushed, continuous_alpha) = match self {
            Self::PackedNpy(raw) => (
                alpha_out.map_or(Ok(false), |a| {
                    acc.push_f32_npy_into_f64_with_alpha(raw, expected_nb, h, w, round, a)
                })?,
                true,
            ),
            Self::RawWithAlpha { raw, alpha_npy } => (
                alpha_out.map_or(Ok(false), |a| {
                    acc.push_f64_bytes_with_npy_alpha(raw, alpha_npy, expected_nb, h, w, round, a)
                })?,
                true,
            ),
            Self::Raw(raw) => (
                acc.push_f64_bytes_exact_with_alpha(raw, expected_nb, h, w, round, alpha_out)?,
                false,
            ),
        };
        if pushed {
            *used_continuous_alpha |= continuous_alpha;
            acc.merge_dtype(scene_rule);
        }
        Ok(pushed)
    }
}

pub(crate) async fn render_first_scene_payload<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    req: &BboxRenderRequest<'_>,
    carry_alpha: bool,
    credit: u64,
    alpha_credit: u64,
) -> Result<FirstScenePayload, TilerError> {
    let has_alpha = matches!(req.format, OutputFormat::RawF64)
        && carry_alpha
        && cogs.iter().any(|c| {
            let full = c.index.full_res();
            cogzilla_codec::alpha_channel_index(
                full.samples_per_pixel as usize,
                &full.extra_samples,
            )
            .is_some()
        });
    if !has_alpha {
        return Ok(FirstScenePayload::Raw(
            crate::bbox::core::with_scene_scratch(credit, render_scene_crs_bbox(tiler, cogs, req))
                .await?,
        ));
    }
    let alpha_req = BboxRenderRequest {
        format: OutputFormat::Npy,
        custom_lut: None,
        color_formula: None,
        ..*req
    };
    if !cogs
        .iter()
        .any(|c| c.index.full_res().sample_type.needs_f64())
    {
        return Ok(FirstScenePayload::PackedNpy(
            crate::bbox::core::with_scene_scratch(
                credit,
                render_scene_crs_bbox(tiler, cogs, &alpha_req),
            )
            .await?,
        ));
    }
    let raw =
        crate::bbox::core::with_scene_scratch(credit, render_scene_crs_bbox(tiler, cogs, req))
            .await?;
    let alpha_npy = crate::bbox::core::with_scene_scratch(
        alpha_credit,
        render_scene_crs_bbox(tiler, cogs, &alpha_req),
    )
    .await?;
    Ok(FirstScenePayload::RawWithAlpha { raw, alpha_npy })
}

/// Render one mosaic scene over a bbox; assets on different grids are resampled one by one.
pub async fn render_scene_crs_bbox<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    req: &BboxRenderRequest<'_>,
) -> Result<Bytes, TilerError> {
    render_scene_inner(tiler, cogs, req, false).await
}

async fn render_scene_inner<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    req: &BboxRenderRequest<'_>,
    visual_rgb: bool,
) -> Result<Bytes, TilerError> {
    if visual_rgb
        && let [cog] = cogs
        && !cog.index.full_res().has_usable_mask_ifd()
        && let Some((idx, _)) = cog.index.full_res().alpha_channel()
        && let RenderStyle::Rgb { bands_1based, .. } = req.style
        && !bands_1based.contains(&(idx as u16 + 1))
    {
        return crate::bbox::core::render_scene_bytes(tiler, cogs, req, true).await;
    }
    if cogs.len() > 1 && !on_one_grid(cogs) {
        let slot_bands = vec![1u16; cogs.len()];
        return render_mixed_grid_bbox_with_ortho(tiler, cogs, req, Some(&slot_bands)).await;
    }
    render_bbox_with_request(tiler, cogs, req).await
}

pub use crate::mosaic::engine::CommonNodata;

/// Request parameters needed by mosaic tile rendering and pixel selection.
#[derive(Debug, Clone)]
pub struct MosaicTileRenderOpts<'a> {
    pub headers: Option<&'a MosaicHeaders>,
    pub common_nodata: Option<&'a CommonNodata>,
    pub output_dtype: Option<SampleType>,
    pub pixel_selection: Selection,
    pub nodata: Option<f64>,
    pub buffer: f32,
    pub unscale: bool,
    pub return_mask: bool,
    pub bidx_empty: bool,
    pub has_expr: bool,
    pub has_algorithm: bool,
    pub look: MosaicLook<'a>,
    pub quality_expr: Option<&'a str>,
    /// Default bands the style was built for, when the request leaves each scene to its own.
    pub style_bands: Option<DefaultBands>,
    /// The request's algorithm when `pixel_selection` is [`Selection::Count`]. It works on the
    /// count, and the style is then what is read of each scene.
    pub count_algorithm: Option<CountAlgorithm>,
}

impl MosaicTileRenderOpts<'_> {
    /// `style` over the bands of the scene `cogs`.
    fn scene_style(&self, style: &RenderStyle, cogs: &[Arc<OpenedCog>]) -> RenderStyle {
        self.style_bands
            .and_then(|from| {
                style.for_default_bands(from, crate::output::select::default_bands(cogs))
            })
            .unwrap_or_else(|| style.clone())
    }
}

/// How selected mosaic pixels are coloured and resampled, as the request gave it.
#[derive(Debug, Clone, Copy)]
pub struct MosaicLook<'a> {
    pub colormap: ColormapName,
    pub colormap_explicit: bool,
    pub custom_colormap_json: Option<&'a str>,
    pub colormap_type_linear: bool,
    /// Colour space a linear ramp is blended in (`colormap_space=`).
    pub colormap_space: cogzilla_kernel::ColormapSpace,
    /// A map the host registered under the request's `colormap_name`; it wins over
    /// `custom_colormap_json` and the raster's palette.
    pub registered_colormap: Option<&'a CustomColormapLookup>,
    pub rescale: &'a [RescaleSpec],
    pub color_formula: Option<&'a ColorFormula>,
    pub resample: ResampleMode,
    pub reproject: ResampleMode,
}

impl MosaicLook<'_> {
    pub fn has_custom_colormap(&self) -> bool {
        self.custom_colormap_json.is_some() || self.registered_colormap.is_some()
    }

    /// The colour map for `bands` read from `cog`: the registered one, else the request's own,
    /// else the raster's palette.
    pub fn custom_lut(
        &self,
        cog: &OpenedCog,
        bands: &RenderStyle,
    ) -> Result<Option<CustomColormapLookup>, TilerError> {
        if let Some(registered) = self.registered_colormap {
            return Ok(Some(registered.clone().with_space(self.colormap_space)));
        }
        crate::plan::dims::resolve_custom_lut(
            self.custom_colormap_json,
            !self.rescale.is_empty(),
            crate::plan::dims::colormap_json_kind(self.colormap_type_linear, self.colormap_space),
            self.colormap_explicit,
            Some(cog),
            bands,
        )
    }

    /// The resampling a read of `cog` into `target_epsg` uses.
    pub fn resample_for<S: CogBlockStore>(
        &self,
        tiler: &TilerContext<S>,
        cog: &OpenedCog,
        target_epsg: u16,
    ) -> ResampleMode {
        crate::plan::dims::resolve_resample(
            Some(tiler),
            self.resample,
            self.reproject,
            Some(cog),
            target_epsg,
        )
    }

    /// Paint `selected`, a `method` fold's result, as RGBA.
    pub fn paint(
        &self,
        method: Selection,
        selected: Selected,
        pixels: usize,
        style: &RenderStyle,
        lut: Option<&CustomColormapLookup>,
    ) -> Result<Vec<u8>, TilerError> {
        let result_style;
        let style = if method.by_last_band() || method == Selection::Count {
            let bands = selected.bands;
            if !matches!(bands, 1 | 3) {
                return Err(TilerError::BadRequest(format!(
                    "pixel_selection={} produced {bands} data bands; images require one or three bands (use .npy or .tif)",
                    method.name(),
                )));
            }
            if bands != 1 && (self.colormap_explicit || self.has_custom_colormap()) {
                return Err(TilerError::BadRequest(
                    "a mosaic colormap requires a single data band after pixel selection".into(),
                ));
            }
            if !self.rescale.is_empty() && self.rescale.len() != 1 && self.rescale.len() != bands {
                return Err(TilerError::BadRequest(format!(
                    "expected one rescale pair or one pair per mosaic output band ({bands})",
                )));
            }
            result_style = RenderStyle::MultiBand {
                bands_1based: (1..=bands as u16).collect(),
            };
            &result_style
        } else {
            style
        };
        self.paint_styled(selected, pixels, style, lut)
    }

    /// Paint `selected` as RGBA with `style`, whatever selected it.
    pub fn paint_styled(
        &self,
        selected: Selected,
        pixels: usize,
        style: &RenderStyle,
        lut: Option<&CustomColormapLookup>,
    ) -> Result<Vec<u8>, TilerError> {
        let rescales = paint_rescales(self.rescale, style, selected.bands)?;
        Ok(paint_selected(
            selected,
            pixels,
            style,
            &rescales,
            self.colormap,
            lut,
            self.color_formula,
        ))
    }
}

/// The rescale pairs a three-band or single-band paint of a `MultiBand` style uses.
pub fn paint_rescales(
    rescale: &[RescaleSpec],
    bands: &RenderStyle,
    selected_bands: usize,
) -> Result<Vec<(f32, f32)>, TilerError> {
    if !matches!(bands, RenderStyle::MultiBand { .. }) || rescale.is_empty() {
        return Ok(Vec::new());
    }
    let r0 = numeric_rescale_at(rescale, 0)?.unwrap_or((0.0, 255.0));
    if selected_bands >= 3 {
        let r1 = numeric_rescale_at(rescale, 1)?.unwrap_or(r0);
        let r2 = numeric_rescale_at(rescale, 2)?.unwrap_or(r0);
        Ok(vec![r0, r1, r2])
    } else {
        Ok(vec![r0])
    }
}

pub async fn render_mosaic_scenes_pixel_selection<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    scenes: &[Vec<String>],
    treq: ResolvedTileRequest,
    opts: &MosaicTileRenderOpts<'_>,
    failed_out: &mut Vec<String>,
) -> Result<Bytes, TilerError> {
    let scenes = &scenes[..scenes.len().min(MAX_MOSAIC_SCENES_PER_TILE)];
    let out_dim = (treq.tile_size as f32 + 2.0 * opts.buffer).round() as u32;
    let bbox_3857 = web_mercator_buffered_3857_bbox(
        treq.tile.z,
        treq.tile.x,
        treq.tile.y,
        opts.buffer,
        treq.tile_size,
    );
    let method = opts.pixel_selection;
    let count_algorithm = opts
        .count_algorithm
        .as_ref()
        .filter(|_| method == Selection::Count);
    let out_grid = CountGrid {
        bbox: bbox_3857,
        width: out_dim,
        height: out_dim,
    };
    let out_px = out_grid.pixels();
    // Scenes are folded on `read_grid`: the output, with the halo an algorithm on the count needs.
    let read_grid = count_algorithm.map_or(out_grid, |algorithm| {
        algorithm.read_grid(out_grid, &CrsModel::WEB_MERCATOR)
    });
    let parts = count_algorithm
        .map(|_| read_grid.parts(&CrsModel::WEB_MERCATOR))
        .unwrap_or_default();
    let fold_limit = read_grid.fold_limit(out_grid, size_of::<f32>());
    let n_px = read_grid.pixels();
    let mut first_lut: Option<CustomColormapLookup> = None;

    let visual_rgb = visual_rgb_fold(method, treq.format, &treq.style, opts.has_expr);
    let mut opacity = OpacityFold::default();
    let wide_f64 = method != Selection::Count
        && matches!(treq.format, OutputFormat::RawF64 | OutputFormat::NpyF64);
    let mut fold_state = if wide_f64 {
        MosaicFoldState::new_f64()
    } else {
        MosaicFoldState::new_f32()
    };
    let mut tracker = SceneErrorTracker::default();

    // Non-`First` pixel selections never early-exit, so pipeline up to `MOSAIC_SCENES_AHEAD`
    // scenes concurrently in `FuturesOrdered` while preserving 100% deterministic scene ordering
    // for `first_lut`, `resolve_lut` error ordering, tie-breaking, `failed_out`, and `last_err`.
    struct OpenedSceneOutcome {
        lut_info: (Arc<OpenedCog>, RenderStyle),
        rendered: Result<Option<RenderedFoldScene>, TilerError>,
        meta: SceneFoldMeta,
    }
    struct ScenePipelineOutcome {
        local_tracker: SceneErrorTracker,
        opened: Option<Box<OpenedSceneOutcome>>,
    }

    let make_scene_fut = |scene_idx: usize| {
        let scene = &scenes[scene_idx];
        let treq_style = &treq.style;
        let parts = parts.as_slice();
        async move {
            let mut local_tracker = SceneErrorTracker::default();
            let Some(cogs) = try_open_scene_cogs(
                &tiler.store,
                scene,
                opts.nodata,
                &mut local_tracker,
                opts.headers,
            )
            .await?
            else {
                return Ok::<_, TilerError>(ScenePipelineOutcome {
                    local_tracker,
                    opened: None,
                });
            };
            if let Some(nd) = opts.common_nodata {
                nd.observe(&cogs);
            }
            let (data_bands, sample_type) = scene_default_bands_and_dtype(&cogs);
            let scene_style = opts.scene_style(treq_style, &cogs);
            let mut scene_bands = scene_style
                .terrain_elevation_scene_style()
                .unwrap_or(scene_style);
            scene_bands.drop_terrain_nodata_height();
            promote_by_last_band_style(
                &mut scene_bands,
                method,
                opts.bidx_empty,
                opts.has_expr,
                opts.has_algorithm,
                &cogs,
            );
            super::fold::validate_last_band_input(method, scene_bands.output_bands())?;
            if opts.unscale {
                apply_unscale_cogs(&mut scene_bands, &cogs, None);
            }
            let resample = opts.look.resample_for(tiler, &cogs[0], 3857);
            let fmt = if wide_f64 {
                OutputFormat::RawF64
            } else {
                OutputFormat::RawF32
            };
            let web_mercator = CrsModel::WEB_MERCATOR;
            let base_req = BboxRenderRequest::new(
                read_grid.bbox,
                read_grid.width,
                read_grid.height,
                &scene_bands,
                fmt,
            )
            .dst_crs(&web_mercator)
            .resample(resample)
            .return_mask(opts.return_mask || scenes.len() > 1)
            .unscale(opts.unscale);
            let rendered = local_tracker.observe_render(
                if parts.len() <= 1 {
                    render_scene_with_prepaid_score_raw(
                        tiler,
                        opts.has_expr,
                        method,
                        data_bands,
                        &cogs,
                        &base_req,
                        opts.nodata,
                        visual_rgb,
                        (0, 0),
                    )
                    .await
                } else {
                    render_count_scene(tiler, &cogs, &base_req, parts, 0).await
                },
                scene,
                true,
            );
            let meta = SceneFoldMeta::for_scene(
                &cogs,
                &scene_bands,
                sample_type,
                resample,
                opts.unscale,
                opts.nodata,
            );
            let lut_info = (Arc::clone(&cogs[0]), scene_bands);
            Ok(ScenePipelineOutcome {
                local_tracker,
                opened: Some(Box::new(OpenedSceneOutcome {
                    lut_info,
                    rendered,
                    meta,
                })),
            })
        }
    };

    let _mosaic_bulk_permit = if n_px > crate::context::BULK_EXPORT_PIXEL_THRESHOLD as usize {
        Some(tiler.try_acquire_bulk_export_permit(0)?)
    } else {
        None
    };

    {
        let probe = crate::work::current_cancel_probe();
        let mut in_flight = OrderedLoads::new((0..scenes.len()).map(make_scene_fut));

        while let Some(res) =
            TilerContext::<S>::scope_bulk_export(in_flight.next(super::MOSAIC_SCENES_AHEAD)).await
        {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            tokio::task::consume_budget().await;
            probe.check()?;
            let ScenePipelineOutcome {
                local_tracker,
                opened,
            } = res?;
            let Some(opened) = opened else {
                tracker.merge(local_tracker);
                continue;
            };
            let OpenedSceneOutcome {
                lut_info: (first_cog, scene_bands),
                rendered,
                meta,
            } = *opened;
            if first_lut.is_none()
                && (opts.look.has_custom_colormap() || !method.skips_custom_lut())
            {
                first_lut = opts.look.custom_lut(&first_cog, &scene_bands)?;
            }
            tracker.merge(local_tracker);
            if let Some(RenderedFoldScene {
                alpha,
                raw,
                score_raw,
                last_band_scores,
            }) = rendered?
                && fold_state.push_raw(
                    default_raw_band_count(&scene_bands, Selection::First),
                    &RawSceneFoldParams {
                        working_limit: fold_limit,
                        raw: &raw,
                        score_raw: score_raw.as_deref(),
                        last_band_scores: last_band_scores.as_ref(),
                        n_px,
                        method,
                        meta,
                        quality_expr: opts.quality_expr,
                        limit_hint: "tile_size, buffer, or band count",
                    },
                )?
                && visual_rgb
                && opts.return_mask
                && (alpha.is_some() || scenes.len() > 1)
            {
                opacity.push(method, &raw, alpha.as_deref(), n_px)?;
            }
        }
    }

    let widest_sample_type = fold_state.widest_sample_type();
    failed_out.append(&mut tracker.failed_assets);

    if !tracker.any_ok()
        && let Some(err) = tracker.last_err.take()
    {
        return Err(err);
    }
    let default_nb = default_raw_band_count(&treq.style, method);
    let encode_f64_tile = |vals: &[f64], bands: usize, alpha: Option<&[f32]>| {
        let kind = opts.output_dtype.unwrap_or_else(|| {
            if count_algorithm.is_some() {
                SampleType::Float32
            } else {
                resolve_f64_npy_sample_type(method, scenes.len(), opts.unscale, widest_sample_type)
            }
        });
        encode_f64_raw_or_npy_with_alpha(
            vals,
            bands,
            out_dim as usize,
            out_dim as usize,
            treq.format,
            kind,
            crate::output::select::npy_absent_fill(opts.unscale, opts.return_mask, opts.nodata),
            alpha,
            opts.return_mask,
        )
    };
    if wide_f64 {
        let offload_cpu = widest_sample_type.is_some()
            && n_px >= 256 * 256
            && (method.holds_scenes() || n_px >= 512 * 512);
        return block_in_place_if_multithread(offload_cpu, || {
            let selected = fold_state.finish_f64(default_nb, n_px, f64::NAN);
            Ok(encode_f64_tile(&selected.values, selected.bands, None))
        });
    }
    let offload_cpu = widest_sample_type.is_some()
        && n_px >= 256 * 256
        && (method.holds_scenes() || n_px >= 512 * 512);
    let empty_fill = if method == Selection::Count {
        0.0
    } else {
        f32::NAN
    };
    let (mut selected, gpu_used) = fold_state.finish_f32(
        tiler,
        read_grid.width,
        read_grid.height,
        offload_cpu,
        default_nb,
        n_px,
        empty_fill,
    );
    let offload_cpu =
        (offload_cpu && !gpu_used) || (count_algorithm.is_some() && n_px >= 256 * 256);
    let numeric = matches!(
        treq.format,
        OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64
    );
    block_in_place_if_multithread(offload_cpu, || {
        let mut count_alpha = None;
        if let Some(algorithm) = count_algorithm {
            let result = algorithm.apply(
                selected.values,
                out_grid,
                &CrsModel::WEB_MERCATOR,
                first_lut.as_ref(),
                None,
                numeric,
            )?;
            selected = result.selected;
            count_alpha = result.alpha;
        } else if let RenderStyle::Terrain { algorithm, .. } = treq.style
            && method != Selection::Count
            && selected.bands == 1
        {
            selected = crate::style::paint::encode_selected_terrain_f32(selected, n_px, algorithm);
        }

        if numeric {
            if matches!(treq.format, OutputFormat::RawF64 | OutputFormat::NpyF64) {
                let vals_f64: Vec<f64> = selected.values.iter().map(|&v| f64::from(v)).collect();
                return Ok(encode_f64_tile(
                    &vals_f64,
                    selected.bands,
                    count_alpha.as_deref(),
                ));
            }
            return Ok(encode_raw_f32_or_npy(
                &selected.values,
                selected.bands,
                out_dim,
                out_dim,
                treq.format == OutputFormat::Npy,
                count_alpha.as_deref(),
                opts.return_mask,
            ));
        }

        let count_style = count_algorithm.and_then(CountAlgorithm::paint_style);
        let mut rgba = match count_style {
            Some(style) => opts
                .look
                .paint_styled(selected, out_px, style, first_lut.as_ref())?,
            None => opts
                .look
                .paint(method, selected, out_px, &treq.style, first_lut.as_ref())?,
        };
        opacity.apply(&mut rgba);
        if let Some(alpha) = &count_alpha {
            cogzilla_kernel::apply_continuous_alpha_to_rgba(&mut rgba, alpha);
        }
        if let Some(fill) = count_style.unwrap_or(&treq.style).terrain_nodata_fill() {
            crate::encode::fill_clear_pixels(&mut rgba, fill);
        }
        Ok(encode_rgba_with_gpu_fallback(
            tiler,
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

#[allow(clippy::too_many_arguments)]
pub async fn render_mosaic_scenes_styled_with_coverage<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    scenes: &[Vec<String>],
    treq: ResolvedTileRequest,
    opts: &MosaicTileRenderOpts<'_>,
    first_has_colormap: bool,
    first_on_one_grid: bool,
    probe_unfilled: bool,
    failed_out: &mut Vec<String>,
) -> Result<MosaicStyledTile, TilerError> {
    if opts.pixel_selection != Selection::First {
        let bytes =
            render_mosaic_scenes_pixel_selection(tiler, scenes, treq, opts, failed_out).await?;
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
        has_custom_colormap: opts.look.has_custom_colormap(),
        has_custom_algorithm: false,
        has_color_formula: opts.look.color_formula.is_some(),
        return_mask: opts.return_mask,
        mosaic_mode: true,
    };
    let mut needs_bbox_mosaic = !first_on_one_grid
        || !fast_check.can_use_fast_path()
        || opts.output_dtype.is_some()
        || (treq.format == OutputFormat::NpyF64 && scenes.len() > 1);
    if !needs_bbox_mosaic
        && !opts.look.colormap_explicit
        && !opts.look.has_custom_colormap()
        && first_has_colormap
    {
        needs_bbox_mosaic = true;
    }

    if needs_bbox_mosaic {
        let scenes = &scenes[..scenes.len().min(MAX_MOSAIC_SCENES_PER_TILE)];
        let out_dim = (treq.tile_size as f32 + 2.0 * opts.buffer).round() as u32;
        let bbox_3857 = web_mercator_buffered_3857_bbox(
            treq.tile.z,
            treq.tile.x,
            treq.tile.y,
            opts.buffer,
            treq.tile_size,
        );
        let n_px = (out_dim as usize) * (out_dim as usize);
        // NPY has no metadata writer to supply a tracker. Reuse the GeoTIFF
        // tracker when present so the fill and tag reflect the same scenes.
        let local_nodata = CommonNodata::default();
        let inherited = (treq.format == OutputFormat::NpyF64
            && !opts.has_expr
            && opts.nodata.is_none()
            && !opts.return_mask
            && !opts.unscale)
            .then_some(opts.common_nodata.unwrap_or(&local_nodata));
        // Only force per-scene masking when multiple scenes are being composited or when
        // probing a coverage-pruned front scene for unfilled holes. For a single scene with
        // `return_mask == false` and no rear scenes to probe, preserve raw RGB/band values
        // behind `alpha == 0` / nodata to match `/cog/tiles`.
        let per_scene_mask = opts.return_mask || scenes.len() > 1 || probe_unfilled;
        let carry_npy_alpha =
            matches!(treq.format, OutputFormat::Npy | OutputFormat::NpyF64) && opts.return_mask;
        let (scene_fmt, mut acc) = match treq.format {
            OutputFormat::RawF64 | OutputFormat::NpyF64 => {
                (OutputFormat::RawF64, FirstCanvas::f64(n_px, None))
            }
            OutputFormat::Npy if carry_npy_alpha => {
                (OutputFormat::Npy, FirstCanvas::f32(n_px, None))
            }
            OutputFormat::RawF32 | OutputFormat::Npy => {
                (OutputFormat::RawF32, FirstCanvas::f32(n_px, None))
            }
            _ => (OutputFormat::RawRgba, FirstCanvas::rgba(n_px)),
        };
        let mut alpha_out = carry_npy_alpha.then(|| vec![0.0f32; n_px]);
        let mut used_continuous_alpha = false;
        let mut tracker = SceneErrorTracker::default();
        let probe = crate::work::current_cancel_probe();
        {
            let mut opens = OrderedLoads::new((0..scenes.len()).map(|scene_i| {
                let scene = &scenes[scene_i];
                async move {
                    if scene_i > 0 {
                        tokio::task::consume_budget().await;
                    }
                    let mut local_tracker = SceneErrorTracker::default();
                    let cogs = try_open_scene_cogs(
                        &tiler.store,
                        scene,
                        opts.nodata,
                        &mut local_tracker,
                        opts.headers,
                    )
                    .await?;
                    Ok::<_, TilerError>((scene.as_slice(), cogs, local_tracker))
                }
            }));
            while !acc.is_complete() {
                probe.check()?;
                let Some(res) = opens.next(1).await else {
                    break;
                };
                let (scene, cogs, local_tracker) = res?;
                tracker.merge(local_tracker);
                let Some(cogs) = cogs else {
                    continue;
                };
                if let Some(nd) = opts.common_nodata.or(inherited) {
                    nd.observe(&cogs);
                }
                let scene_rule = matches!(scene_fmt, OutputFormat::RawF64).then(|| {
                    cogs.iter()
                        .map(|c| c.index.full_res().sample_type)
                        .collect::<DtypeRule>()
                });
                let mut scene_bands = opts.scene_style(&treq.style, &cogs);
                scene_bands.drop_terrain_nodata_height();
                if opts.unscale {
                    apply_unscale_cogs(&mut scene_bands, &cogs, None);
                }
                let is_rgba = matches!(scene_fmt, OutputFormat::RawRgba);
                let scene_lut = if is_rgba {
                    opts.look.custom_lut(&cogs[0], &scene_bands)?
                } else {
                    None
                };
                let resample = opts.look.resample_for(tiler, &cogs[0], 3857);
                let Some(payload) = tracker.observe_render(
                    render_first_scene_payload(
                        tiler,
                        &cogs,
                        &BboxRenderRequest::new(
                            bbox_3857,
                            out_dim,
                            out_dim,
                            &scene_bands,
                            scene_fmt,
                        )
                        .dst_crs(&CrsModel::WEB_MERCATOR)
                        .resample(resample)
                        .styling(
                            scene_lut.as_ref(),
                            is_rgba.then_some(opts.look.color_formula).flatten(),
                        )
                        .return_mask(per_scene_mask)
                        .unscale(opts.unscale),
                        carry_npy_alpha,
                        0,
                        0,
                    )
                    .await,
                    scene,
                    true,
                )?
                else {
                    continue;
                };
                match (scene_fmt, payload) {
                    (OutputFormat::RawF64, payload) => {
                        let rule = scene_rule.unwrap_or_else(DtypeRule::empty);
                        let round = rule.resolve().and_then(|kind| {
                            SceneRounding::of(
                                reads_whole_numbers(opts.unscale, &scene_bands, kind),
                                kind,
                                resample,
                            )
                        });
                        payload.push_f64(
                            &mut acc,
                            scene_bands.output_bands().max(1),
                            out_dim as usize,
                            out_dim as usize,
                            round,
                            rule,
                            alpha_out.as_deref_mut(),
                            &mut used_continuous_alpha,
                        )?;
                    }
                    (OutputFormat::Npy, FirstScenePayload::Raw(raw)) => {
                        if let Some(alpha_buf) = alpha_out.as_mut() {
                            acc.push_f32_npy_with_alpha(
                                &raw,
                                out_dim as usize,
                                out_dim as usize,
                                alpha_buf,
                            )?;
                        }
                    }
                    (OutputFormat::RawF32, FirstScenePayload::Raw(raw)) => {
                        acc.push_f32_bytes(&raw)?;
                    }
                    (_, FirstScenePayload::Raw(raw)) => {
                        acc.push_rgba(&raw);
                    }
                    _ => unreachable!("non-RawF64 render_first_scene_payload always returns Raw"),
                }
            }
        }
        failed_out.append(&mut tracker.failed_assets);
        if !tracker.any_ok()
            && let Some(err) = tracker.last_err.take()
        {
            return Err(err);
        }
        let has_unfilled_pixels = acc.has_unfilled();
        if matches!(treq.format, OutputFormat::RawF64 | OutputFormat::NpyF64) {
            let default_nb = default_raw_band_count(&treq.style, opts.pixel_selection);
            let (nb, vals, _, _, out_kind) = acc.into_f64(default_nb);
            let kind = opts.output_dtype.unwrap_or_else(|| {
                if opts.unscale {
                    SampleType::Float64
                } else {
                    out_kind.unwrap_or(SampleType::Float64)
                }
            });
            let bytes = encode_f64_raw_or_npy_with_alpha(
                &vals,
                nb,
                out_dim as usize,
                out_dim as usize,
                treq.format,
                kind,
                crate::output::select::npy_absent_fill(
                    opts.unscale,
                    opts.return_mask,
                    opts.nodata.or_else(|| inherited?.shared_fill()),
                ),
                alpha_out.as_deref().filter(|_| used_continuous_alpha),
                opts.return_mask,
            );
            return Ok(MosaicStyledTile {
                bytes,
                has_unfilled_pixels,
            });
        }
        if matches!(treq.format, OutputFormat::RawF32 | OutputFormat::Npy) {
            let default_nb = default_raw_band_count(&treq.style, opts.pixel_selection);
            let (nb, mut vals, _, _) = acc.into_f32(default_nb);
            if nb == 3 {
                let alpha = alpha_out.as_deref_mut();
                crate::style::paint::fill_missing_terrain_planes(&mut vals, alpha, &treq.style);
            }
            let bytes = encode_raw_f32_or_npy(
                &vals,
                nb,
                out_dim,
                out_dim,
                treq.format == OutputFormat::Npy,
                alpha_out.as_deref(),
                opts.return_mask,
            );
            return Ok(MosaicStyledTile {
                bytes,
                has_unfilled_pixels,
            });
        }
        let (comp, _, _) = acc.into_rgba();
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

    let dispatch = TileDispatch {
        tile: treq.tile,
        tile_size: treq.tile_size,
        style: &treq.style,
        resample: treq.resample,
        format: treq.format,
        unscale: treq.unscale,
    };
    if (opts.look.color_formula.is_some() || !opts.return_mask)
        && !matches!(
            treq.format,
            OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64
        )
    {
        let dispatch = TileDispatch {
            format: OutputFormat::RawRgba,
            ..dispatch
        };
        let (raw, failed) = tiler
            .render_mosaic_scenes_style_with_report(scenes, dispatch, opts.style_bands)
            .await?;
        failed_out.extend(failed);
        let has_unfilled_pixels =
            treq.style.terrain_nodata_fill().is_some() || raw.chunks_exact(4).any(|px| px[3] == 0);
        let dim = treq.tile_size as usize;
        let data = if let Some(cf) = opts.look.color_formula {
            let mut buf = raw.to_vec();
            cf.apply_rgba(
                buf.as_chunks_mut::<4>().0,
                cogzilla_kernel::color_formula::Transparent::Skip,
            );
            encode_rgba_output(dim, dim, &buf, treq.format, opts.return_mask)
        } else {
            encode_rgba_output(dim, dim, &raw, treq.format, opts.return_mask)
        };
        Ok(MosaicStyledTile {
            bytes: data,
            has_unfilled_pixels,
        })
    } else {
        let (raw, failed, _, has_unfilled) = tiler
            .render_mosaic_scenes_style_with_coverage(
                scenes,
                dispatch,
                true,
                probe_unfilled,
                opts.style_bands,
            )
            .await?;
        failed_out.extend(failed);
        let has_unfilled_pixels = treq.style.terrain_nodata_fill().is_some() || has_unfilled;
        Ok(MosaicStyledTile {
            bytes: raw,
            has_unfilled_pixels,
        })
    }
}

#[cfg(test)]
mod tests;
