//! Multi-scene mosaic & catalog tile rendering on [`TilerContext<S>`] with `MOSAIC_SCENES_AHEAD`
//! read-ahead and early-exit pixel coverage.

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::{
    ColormapName, OutputFormat, ResampleMode, empty_tile_bytes, encode_rgba_tile,
};
use cogzilla_proj::CrsModel;
use futures_util::future::try_join_all;

pub use crate::bbox::grid::cogs_share_base_grid as on_one_grid;
use crate::block_store::CogBlockStore;
use crate::cog::{TileDispatch, TileRequest, TilerContext, format_float_tile};
use crate::dispatch::PathChoice;
use crate::encode::f32_slice_to_le_bytes;
use crate::error::{TilerError, asset_fetch_error};
use crate::mosaic::fold::{
    FirstCanvas, SceneErrorTracker, SceneRaster, encode_f64_raw_or_npy_with_alpha,
    ramp_mosaic_ahead,
};
use crate::mosaic::loader::OrderedLoads;
use crate::plan::RenderStyle;

/// Maximum scenes read ahead in parallel during front-to-back mosaic compositing.
pub const MOSAIC_SCENES_AHEAD: usize = 8;

/// Maximum bands of one raster [`TilerContext::raster_planes`] reads for one tile.
pub const MAX_PLANES_PER_RASTER: usize = 32;

/// Maximum scenes rendered by the WebMercator XYZ tile mosaic engine.
pub const MAX_MOSAIC_SCENES_PER_TILE: usize = 64;

/// Track metadata only for assets opened by the fold, preserving lazy First reads.
#[derive(Debug, Default)]
pub struct CommonNodata {
    first: std::sync::OnceLock<Option<String>>,
    mixed: std::sync::atomic::AtomicBool,
}

impl CommonNodata {
    pub fn source(cog: &OpenedCog) -> Option<String> {
        cog.index
            .nodata_i64
            .map(|v| v.to_string())
            .or_else(|| cog.index.nodata_u64.map(|v| v.to_string()))
            .or_else(|| cog.index.nodata_f64.map(|v| v.to_string()))
    }

    pub(crate) fn observe(&self, cogs: &[Arc<OpenedCog>]) {
        for cog in cogs {
            let value = Self::source(cog);
            if self.first.get_or_init(|| value.clone()) != &value {
                self.mixed.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }

    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) fn shared_fill(&self) -> Option<f64> {
        self.shared()?
            .parse::<f64>()
            .ok()
            .filter(|v| !v.is_infinite())
    }

    pub fn shared(&self) -> Option<&str> {
        if self.mixed.load(std::sync::atomic::Ordering::Relaxed) {
            return None;
        }
        self.first.get()?.as_deref()
    }
}

/// Catalogs have bounds but no single pixel grid. Use the first usable source,
/// preserving lazy scene opening and the caller's failure policy.
#[cfg(feature = "polygon-stats")]
pub(crate) async fn stats_reference_cog<'a, S: CogBlockStore>(
    ctx: &TilerContext<S>,
    uris: impl Iterator<Item = &'a str>,
    tolerate: bool,
) -> Result<Arc<OpenedCog>, TilerError> {
    for uri in uris {
        match ctx.open_cog(uri).await {
            Err(e) if tolerate && is_skippable_scene_error(&e) => continue,
            result => return result,
        }
    }
    Err(TilerError::NotFound("no mosaic reference scene".into()))
}

enum SceneFailure {
    Unopened(TilerError),
    Unread(TilerError),
}

/// Whether a per-scene open or read error should be skipped (recording the scene as failed
/// and continuing to the next scene) rather than aborting the entire mosaic request.
///
/// Fatal security/policy errors (`err.is_fatal()`) and client/request-level errors
/// (`BadRequest`, `LimitExceeded`, `NotImplemented`, `Tms`, `Empty`)
/// always abort immediately so a bad request returns 400/413/501 consistently across every
/// mosaic tile, bbox, and pixel-selection path.
pub(crate) fn is_skippable_scene_error(err: &TilerError) -> bool {
    if err.is_fatal() || err.is_source_changed() {
        return false;
    }
    match err {
        TilerError::Io(_)
        | TilerError::Upstream(_)
        | TilerError::RequestTimeout(_)
        | TilerError::NotFound(_)
        | TilerError::OutOfBounds(_)
        | TilerError::Proj(_) => true,
        #[cfg(feature = "zarr")]
        TilerError::Zarr(_) => true,
        TilerError::Shared(inner) => is_skippable_scene_error(inner),
        TilerError::Catalog(c) => c.kind() == crate::ErrorKind::NotFound,
        #[cfg(feature = "polygon-stats")]
        TilerError::Zonal(_) => false,
        TilerError::BadRequest(_)
        | TilerError::Internal(_)
        | TilerError::LimitExceeded(_)
        | TilerError::NotImplemented(_)
        | TilerError::Tms(_)
        | TilerError::Empty
        | TilerError::Work(_) => false,
    }
}

/// Float sample trait for unified `Selection::First` compositing across `f32` and `f64`.
pub(crate) trait FloatPixel: Copy {
    const BYTES: usize;
    fn read_le(src: &[u8], elem_idx: usize) -> Self;
    const NAN: Self;
    fn eligible(self, policy: cogzilla_raster::NumericEligibility) -> bool;
}

impl FloatPixel for f32 {
    const BYTES: usize = 4;

    #[inline(always)]
    fn read_le(src: &[u8], elem_idx: usize) -> Self {
        Self::from_le_bytes(src.as_chunks::<4>().0[elem_idx])
    }

    const NAN: Self = f32::NAN;

    #[inline(always)]
    fn eligible(self, policy: cogzilla_raster::NumericEligibility) -> bool {
        policy.is_eligible_f32(self)
    }
}

impl FloatPixel for f64 {
    const BYTES: usize = 8;

    #[inline(always)]
    fn read_le(src: &[u8], elem_idx: usize) -> Self {
        Self::from_le_bytes(src.as_chunks::<8>().0[elem_idx])
    }

    const NAN: Self = f64::NAN;

    #[inline(always)]
    fn eligible(self, policy: cogzilla_raster::NumericEligibility) -> bool {
        policy.is_eligible_f64(self)
    }
}

/// Write a terrain encoding's `nodata_height` ([`RenderStyle::terrain_nodata_fill`]) into the
/// pixels of a three-plane float canvas that no scene filled. Does nothing for any other style.
fn fill_unfilled_planes<T: From<u8> + Copy>(
    canvas: &mut [T],
    filled_mask: &[bool],
    style: &RenderStyle,
) {
    let Some([r, g, b, _]) = style.terrain_nodata_fill() else {
        return;
    };
    let n = filled_mask.len();
    if canvas.len() != 3 * n {
        return;
    }
    for (plane, value) in canvas.chunks_exact_mut(n).zip([r, g, b]) {
        for (px, &filled) in plane.iter_mut().zip(filled_mask) {
            if !filled {
                *px = T::from(value);
            }
        }
    }
}

/// Composite one RGBA scene onto `canvas` using `Selection::First` semantics: the first
/// scene with `alpha > 0` claims the pixel (incrementing `filled`), while `opaque` counts
/// fully opaque (`alpha == 255`) pixels.
pub(crate) fn composite_rgba_first(
    canvas: &mut [u8],
    src: &[u8],
    filled: &mut usize,
    opaque: &mut usize,
) {
    let total_pixels = canvas.len() / 4;
    if src.len() != total_pixels * 4 {
        return;
    }
    for i in 0..total_pixels {
        let off = i * 4;
        let a = src[off + 3];
        if canvas[off + 3] == 0 && a > 0 {
            canvas[off..off + 4].copy_from_slice(&src[off..off + 4]);
            *filled += 1;
            if a == 255 {
                *opaque += 1;
            }
        }
    }
}

struct MosaicSceneFoldParams<'a, H> {
    scenes: &'a [H],
    scene_req: TileDispatch<'a>,
    reproject: Option<ResampleMode>,
    unscale: bool,
    ahead: usize,
    max_ahead: usize,
    skip_unopened: bool,
}

impl SceneFailure {
    fn into_error(self) -> TilerError {
        match self {
            Self::Unopened(e) | Self::Unread(e) => e,
        }
    }
}

/// Resolve bands to read from a raster with `count` total samples and `extra` extra samples.
pub fn wanted_bands(
    count: u16,
    extra: usize,
    bands_1based: &[u16],
) -> Result<Vec<u16>, TilerError> {
    let own = count
        .saturating_sub(extra.min(usize::from(u16::MAX)) as u16)
        .max(1)
        .min(count);
    let wanted: Vec<u16> = if bands_1based.is_empty() {
        (1..=own).collect()
    } else {
        bands_1based.to_vec()
    };
    if let Some(bad) = wanted.iter().find(|b| **b == 0 || **b > count) {
        let known: Vec<String> = (1..=count).map(|b| b.to_string()).collect();
        let tail = if count == 1 { "," } else { "" };
        return Err(TilerError::BadRequest(format!(
            "band index {bad} out of range (not in ({}{tail}))",
            known.join(", ")
        )));
    }
    if wanted.len() > MAX_PLANES_PER_RASTER {
        return Err(TilerError::BadRequest(format!(
            "{} bands of one asset are too many to read at once (at most {}); choose bands with `bidx`",
            wanted.len(),
            MAX_PLANES_PER_RASTER
        )));
    }
    Ok(wanted)
}

/// Output band count for a [`RenderStyle`].
pub fn value_bands(bands: &RenderStyle) -> usize {
    bands.output_bands()
}

fn fold_scene_unscale(cog: &OpenedCog, style: &RenderStyle, unscale: bool) -> Option<RenderStyle> {
    if unscale
        && matches!(
            style,
            RenderStyle::SingleBand { .. } | RenderStyle::Rgb { .. }
        )
    {
        let mut s = style.clone();
        s.fold_unscale(|b1| {
            let i = b1.saturating_sub(1) as usize;
            (cog.index.band_scale_f64(i), cog.index.band_offset_f64(i))
        });
        Some(s)
    } else {
        None
    }
}

impl<S: CogBlockStore> TilerContext<S> {
    /// Render a dynamic front-to-back mosaic across pre-grouped multi-asset scenes.
    pub async fn render_mosaic_scenes_with_report(
        &self,
        scenes: &[Vec<String>],
        req: &TileRequest,
    ) -> Result<(Bytes, Vec<String>), TilerError> {
        let dispatch = req.dispatch(&req.bands);
        self.render_mosaic_scenes_style_with_report(scenes, dispatch)
            .await
    }

    pub(crate) async fn render_mosaic_scenes_style_with_report(
        &self,
        scenes: &[Vec<String>],
        req: TileDispatch<'_>,
    ) -> Result<(Bytes, Vec<String>), TilerError> {
        let (bytes, failed, _, _) = self
            .render_mosaic_scenes_style_with_coverage(scenes, req, true, false)
            .await?;
        Ok((bytes, failed))
    }

    pub(crate) async fn render_mosaic_scenes_style_with_coverage<H, U>(
        &self,
        scenes: &[H],
        req: TileDispatch<'_>,
        skip_unopened: bool,
        probe_unfilled: bool,
    ) -> Result<(Bytes, Vec<String>, crate::plan::RenderPath, bool), TilerError>
    where
        H: AsRef<[U]>,
        U: AsRef<str>,
    {
        if scenes.is_empty() {
            return Err(TilerError::BadRequest(
                "mosaic requires at least one scene".into(),
            ));
        }
        let scenes = &scenes[..scenes.len().min(MAX_MOSAIC_SCENES_PER_TILE)];
        self.render_mosaic_impl(
            scenes,
            req,
            None,
            1,
            MOSAIC_SCENES_AHEAD,
            skip_unopened,
            probe_unfilled,
        )
        .await
    }

    async fn open_scene<U: AsRef<str>>(
        &self,
        scene: &[U],
    ) -> Result<Vec<Arc<OpenedCog>>, TilerError> {
        if let [only] = scene {
            let only = only.as_ref();
            return Ok(vec![self.open_cog(only).await.map_err(|e| match e {
                TilerError::Io(io) => asset_fetch_error(only, io),
                other => other,
            })?]);
        }
        let futs = scene.iter().map(|uri| async move {
            let uri = uri.as_ref();
            self.open_cog(uri).await.map_err(|e| match e {
                TilerError::Io(io) => asset_fetch_error(uri, io),
                other => other,
            })
        });
        try_join_all(futs).await
    }

    fn scene_resample(
        &self,
        cog: &OpenedCog,
        resampling: ResampleMode,
        reproject: Option<ResampleMode>,
    ) -> Result<ResampleMode, TilerError> {
        if let Some(mode) = reproject
            && mode != resampling
            && !matches!(self.get_or_build_crs(cog)?, CrsModel::WEB_MERCATOR)
        {
            return Ok(mode);
        }
        Ok(resampling)
    }

    async fn render_mosaic_scene<U: AsRef<str>>(
        &self,
        scene: &[U],
        base: TileDispatch<'_>,
        reproject: Option<ResampleMode>,
        unscale: bool,
    ) -> Result<(SceneRaster, crate::array_type::DtypeRule, ResampleMode), SceneFailure> {
        let cogs = self
            .open_scene(scene)
            .await
            .map_err(SceneFailure::Unopened)?;
        let resample = self
            .scene_resample(&cogs[0], base.resample, reproject)
            .map_err(SceneFailure::Unread)?;
        let scene_rule: crate::array_type::DtypeRule = cogs
            .iter()
            .map(|c| c.index.full_res().sample_type)
            .collect();
        let folded = if unscale && !base.style.needs_source_unscale(base.format) {
            let mut s = base.style.clone();
            crate::plan::dims::apply_unscale_cogs(&mut s, &cogs, None);
            Some(s)
        } else {
            None
        };
        let scene_req = TileDispatch {
            style: folded.as_ref().unwrap_or(base.style),
            resample,
            ..base
        };
        let ortho = crate::ortho::OrthoOptions::default();
        let (bytes, receipt) = match cogs.as_slice() {
            [only] => {
                self.render_tile_style_with_ortho_and_receipt(only, scene_req, &ortho)
                    .await
            }
            _ => {
                self.render_multi_cog_tile_style_with_ortho_and_receipt(&cogs, scene_req, &ortho)
                    .await
            }
        }
        .map_err(SceneFailure::Unread)?;
        let raster = SceneRaster::classify(
            bytes,
            scene_req.format,
            receipt,
            (scene_req.tile_size as usize).pow(2),
            scene_req.style.output_bands(),
        )
        .ok_or_else(|| {
            SceneFailure::Unread(TilerError::Internal(
                "unexpected raster layout from mosaic scene renderer".into(),
            ))
        })?;
        Ok((raster, scene_rule, resample))
    }

    /// Read `f32` band planes of one raster over a WebMercator tile.
    pub async fn raster_planes(
        &self,
        uri: &str,
        bands_1based: &[u16],
        req: &TileRequest,
        resampling: ResampleMode,
        reproject: ResampleMode,
        _nodata: Option<f64>,
    ) -> Result<(Vec<Vec<f32>>, cogzilla_raster::SampleType), TilerError> {
        let cog = self.open_cog(uri).await?;
        let full = cog.index.full_res();
        let sample_type = full.sample_type;
        let wanted = wanted_bands(
            full.samples_per_pixel,
            full.extra_samples.len(),
            bands_1based,
        )?;
        let resample = match self.get_or_build_crs(&cog)? {
            CrsModel::WEB_MERCATOR => resampling,
            _ => reproject,
        };
        let pixels = (req.tile_size as usize).pow(2);
        if wanted.len() > 1
            && let Some((slab, _lease)) = self
                .read_xyz_bands_to_slab(
                    &cog,
                    req.tile,
                    req.tile_size,
                    &wanted,
                    resample,
                    req.unscale,
                )
                .await?
        {
            let planes = slab
                .as_slice()
                .chunks_exact(pixels)
                .map(<[f32]>::to_vec)
                .collect();
            return Ok((planes, sample_type));
        }

        let mut one = req.clone();
        one.format = OutputFormat::RawF32;
        one.resample = resample;
        let mut planes = Vec::with_capacity(wanted.len());
        for band in &wanted {
            one.bands = RenderStyle::SingleBand {
                band_1based: *band,
                rescale: (0.0, 255.0),
                colormap: ColormapName::Grayscale,
            };
            let values = self
                .render_tile_with_ortho(&cog, &one, &crate::ortho::OrthoOptions::default())
                .await?;
            if values.len() != pixels * 4 {
                return Err(TilerError::BadRequest(
                    "unexpected plane size from the renderer".into(),
                ));
            }
            planes.push(
                values
                    .chunks_exact(4)
                    .map(|v| f32::from_le_bytes([v[0], v[1], v[2], v[3]]))
                    .collect(),
            );
        }
        Ok((planes, sample_type))
    }

    /// Stream each contributing scene's raw `f64` CHW values over the tile to `each`,
    /// merging every opened scene's sample-type rule into `opened_rule` regardless of pixel content.
    pub async fn mosaic_scene_values_f64(
        &self,
        scenes: &[Vec<String>],
        req: &TileRequest,
        opened_rule: &mut crate::array_type::DtypeRule,
        mut each: impl FnMut(&[u8], Option<cogzilla_raster::SampleType>),
    ) -> Result<(), TilerError> {
        self.stream_mosaic_values(
            scenes,
            req,
            OutputFormat::RawF64,
            None,
            opened_rule,
            |bytes, kind, _| each(bytes, kind),
        )
        .await
    }

    /// Stream each contributing scene's raw `f32` CHW values over the tile to `each`.
    pub async fn mosaic_scene_values(
        &self,
        scenes: &[Vec<String>],
        req: &TileRequest,
        each: impl FnMut(&[u8], Option<cogzilla_raster::SampleType>),
    ) -> Result<(), TilerError> {
        let mut ignored = crate::array_type::DtypeRule::default();
        self.mosaic_scene_values_with_rule(scenes, req, &mut ignored, each)
            .await
    }

    /// Like [`Self::mosaic_scene_values`], also merging every opened scene's sample-type rule
    /// into `opened_rule` regardless of pixel content.
    pub async fn mosaic_scene_values_with_rule(
        &self,
        scenes: &[Vec<String>],
        req: &TileRequest,
        opened_rule: &mut crate::array_type::DtypeRule,
        mut each: impl FnMut(&[u8], Option<cogzilla_raster::SampleType>),
    ) -> Result<(), TilerError> {
        self.stream_mosaic_values(
            scenes,
            req,
            OutputFormat::RawF32,
            None,
            opened_rule,
            |bytes, kind, _| each(bytes, kind),
        )
        .await
    }

    pub(crate) async fn stream_mosaic_values(
        &self,
        scenes: &[Vec<String>],
        req: &TileRequest,
        format: OutputFormat,
        reproject: Option<ResampleMode>,
        opened_rule: &mut crate::array_type::DtypeRule,
        mut each: impl FnMut(&[u8], Option<cogzilla_raster::SampleType>, ResampleMode),
    ) -> Result<(), TilerError> {
        let dispatch = req.dispatch(&req.bands);
        if scenes.is_empty() || scenes.iter().any(|s| s.is_empty()) {
            return Err(TilerError::BadRequest(
                "mosaic requires at least one asset per scene".into(),
            ));
        }
        let scene_req = TileDispatch { format, ..dispatch };
        let mut reading = OrderedLoads::new(
            (0..scenes.len())
                .map(|i| self.render_mosaic_scene(&scenes[i], scene_req, reproject, false)),
        );
        let nothing_f64 = |scene: &[u8]| {
            scene
                .as_chunks::<8>()
                .0
                .iter()
                .all(|&v| f64::from_le_bytes(v).is_nan())
        };
        let nothing_f32 = |scene: &[u8]| {
            scene
                .as_chunks::<4>()
                .0
                .iter()
                .all(|&v| f32::from_le_bytes(v).is_nan())
        };
        let mut widened: Vec<u8> = Vec::new();
        while let Some(scene) = reading.next(MOSAIC_SCENES_AHEAD).await {
            let (scene, kind, resample) = scene.map_err(SceneFailure::into_error)?;
            *opened_rule = opened_rule.merge(kind);
            match scene {
                SceneRaster::F64 { data, .. } if !nothing_f64(&data) => {
                    each(&data, kind.resolve(), resample);
                }
                SceneRaster::F32 { data, .. } if !nothing_f32(&data) => {
                    if format == OutputFormat::RawF32 {
                        each(&data, kind.resolve(), resample);
                        continue;
                    }
                    widened.clear();
                    widened.reserve(data.len() * 2);
                    for &c in data.as_chunks::<4>().0 {
                        widened.extend_from_slice(&f64::from(f32::from_le_bytes(c)).to_le_bytes());
                    }
                    each(&widened, kind.resolve(), resample);
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Render a front-to-back mosaic across `scenes` with default read-ahead (`1`, doubling up to `MOSAIC_SCENES_AHEAD`).
    pub async fn render_mosaic_scenes(
        &self,
        scenes: &[Vec<String>],
        req: &TileRequest,
    ) -> Result<Bytes, TilerError> {
        let dispatch = req.dispatch(&req.bands);
        Ok(self
            .render_mosaic_impl(scenes, dispatch, None, 1, MOSAIC_SCENES_AHEAD, true, false)
            .await?
            .0)
    }

    /// Render a front-to-back mosaic across `scenes` directly from [`TileDispatch`] and return
    /// the exact [`crate::plan::RenderPath`] executed.
    pub(crate) async fn render_mosaic_scenes_style_with_path<H, U>(
        &self,
        scenes: &[H],
        req: TileDispatch<'_>,
        skip_unopened: bool,
    ) -> Result<(Bytes, crate::plan::RenderPath), TilerError>
    where
        H: AsRef<[U]>,
        U: AsRef<str>,
    {
        let (bytes, _, path, _) = self
            .render_mosaic_impl(
                scenes,
                req,
                None,
                1,
                MOSAIC_SCENES_AHEAD,
                skip_unopened,
                false,
            )
            .await?;
        Ok((bytes, path))
    }

    /// Render a front-to-back mosaic across `scenes`, reading up to `ahead` scenes at once from the start.
    pub async fn render_mosaic_scenes_ahead(
        &self,
        scenes: &[Vec<String>],
        req: &TileRequest,
        ahead: usize,
    ) -> Result<Bytes, TilerError> {
        let dispatch = req.dispatch(&req.bands);
        Ok(self
            .render_mosaic_impl(
                scenes,
                dispatch,
                None,
                ahead,
                MOSAIC_SCENES_AHEAD,
                false,
                false,
            )
            .await?
            .0)
    }

    #[cfg(all(feature = "native-io", feature = "zonal", not(target_arch = "wasm32")))]
    pub(crate) async fn render_mosaic_scenes_serial(
        &self,
        scenes: &[Vec<String>],
        req: &TileRequest,
        reproject: ResampleMode,
    ) -> Result<Bytes, TilerError> {
        let dispatch = req.dispatch(&req.bands);
        Ok(self
            .render_mosaic_impl(scenes, dispatch, Some(reproject), 1, 1, false, false)
            .await?
            .0)
    }

    /// Read and reduce one scene at a time, retaining the dtype of the consumed inputs.
    #[cfg(all(feature = "native-io", feature = "zonal", not(target_arch = "wasm32")))]
    pub(crate) async fn render_mosaic_first_values(
        &self,
        scenes: &[Vec<String>],
        req: &TileRequest,
        reproject: ResampleMode,
    ) -> Result<(Vec<f64>, Option<cogzilla_raster::SampleType>), TilerError> {
        let bands = req.bands.output_bands();
        let (acc, _) = self
            .fold_mosaic_numeric(
                &MosaicSceneFoldParams {
                    scenes,
                    scene_req: req.dispatch(&req.bands),
                    reproject: Some(reproject),
                    unscale: false,
                    ahead: 1,
                    max_ahead: 1,
                    skip_unopened: false,
                },
                bands,
            )
            .await?;
        let (_, values, _, _, kind) = acc.into_f64(bands);
        Ok((values, kind))
    }

    async fn fold_mosaic_numeric<H, U>(
        &self,
        params: &MosaicSceneFoldParams<'_, H>,
        bands: usize,
    ) -> Result<(FirstCanvas, SceneErrorTracker), TilerError>
    where
        H: AsRef<[U]>,
        U: AsRef<str>,
    {
        let req = params.scene_req;
        let mut acc = FirstCanvas::f64((req.tile_size as usize).pow(2), Some(bands));
        let tracker = self.fold_mosaic_scenes(params, &mut acc).await?;
        Ok((acc, tracker))
    }

    async fn fold_mosaic_scenes<H, U>(
        &self,
        p: &MosaicSceneFoldParams<'_, H>,
        acc: &mut FirstCanvas,
    ) -> Result<SceneErrorTracker, TilerError>
    where
        H: AsRef<[U]>,
        U: AsRef<str>,
    {
        let MosaicSceneFoldParams {
            scenes,
            scene_req,
            reproject,
            unscale,
            ahead,
            max_ahead,
            skip_unopened,
        } = *p;
        let mut tracker = SceneErrorTracker::default();
        let scene_style = scene_req.style.for_mosaic_scene();
        let scene_req = TileDispatch {
            style: &scene_style,
            ..scene_req
        };
        let mut window = ahead.clamp(1, max_ahead);
        let mut reading = OrderedLoads::new((0..scenes.len()).map(|i| {
            let scene = scenes[i].as_ref();
            async move {
                (
                    scene,
                    self.render_mosaic_scene(scene, scene_req, reproject, unscale)
                        .await,
                )
            }
        }));

        while !acc.is_complete() {
            let Some((scene_urls, src)) = reading.next(window).await else {
                break;
            };
            window = ramp_mosaic_ahead(window, max_ahead);
            let (src, st, resample) = match src {
                Ok(rendered) => {
                    tracker.rendered_any = true;
                    rendered
                }
                Err(SceneFailure::Unread(TilerError::NotFound(_) | TilerError::OutOfBounds(_))) => {
                    tracker.saw_oob = true;
                    continue;
                }
                Err(failure) if skip_unopened => {
                    tracker.record_open_error(scene_urls, failure.into_error(), true, true)?;
                    continue;
                }
                Err(failure) => return Err(failure.into_error()),
            };
            acc.merge_dtype(st);
            let round = if matches!(acc, FirstCanvas::F64(..)) {
                st.resolve().and_then(|kind| {
                    let whole = crate::plan::dims::reads_whole_numbers(
                        scene_req.unscale,
                        scene_req.style,
                        kind,
                    );
                    crate::array_type::SceneRounding::of(whole, kind, resample)
                })
            } else {
                None
            };
            acc.push_scene(&src, round)?;
        }

        Ok(tracker)
    }

    #[allow(clippy::too_many_arguments)]
    async fn render_mosaic_impl<H, U>(
        &self,
        scenes: &[H],
        req: TileDispatch<'_>,
        reproject: Option<ResampleMode>,
        ahead: usize,
        max_ahead: usize,
        skip_unopened: bool,
        probe_unfilled: bool,
    ) -> Result<(Bytes, Vec<String>, crate::plan::RenderPath, bool), TilerError>
    where
        H: AsRef<[U]>,
        U: AsRef<str>,
    {
        use crate::plan::RenderPath;
        if scenes.is_empty() || scenes.iter().any(|s| s.as_ref().is_empty()) {
            return Err(TilerError::BadRequest(
                "mosaic requires at least one asset per scene".into(),
            ));
        }
        let n = req.tile_size as usize;
        let total_pixels = n * n;
        let f32_bands: usize = req.style.output_bands();

        // 1-scene fast path: zero-decode JPEG/WebP passthrough & 8-bit indexed PLTE PNG.
        // When `probe_unfilled` is true, still attempt aligned zero-decode passthrough for
        // JPEG/WebP (which guarantees full-tile coverage when `PathChoice::Passthrough` fires);
        // otherwise fall through to `FirstCanvas` so exact pre-encode coverage is known without
        // decoding PNGs or reparsing NPY headers (#3354).
        if (!probe_unfilled
            || matches!(
                req.format,
                OutputFormat::Jpeg { .. } | OutputFormat::Webp { .. }
            ))
            && scenes.len() == 1
            && scenes[0].as_ref().len() == 1
        {
            let only_uri = scenes[0].as_ref()[0].as_ref();
            let cog = self.open_cog(only_uri).await.map_err(|e| match e {
                TilerError::Io(io) => asset_fetch_error(only_uri, io),
                other => other,
            })?;
            let f64_out = matches!(req.format, OutputFormat::RawF64 | OutputFormat::NpyF64);
            if !f64_out || cog.index.full_res().sample_type.needs_f64() {
                let folded = fold_scene_unscale(&cog, req.style, req.unscale);
                let scene_req = TileDispatch {
                    resample: self.scene_resample(&cog, req.resample, reproject)?,
                    style: folded.as_ref().unwrap_or(req.style),
                    ..req
                };
                let (bytes, receipt) = self
                    .render_tile_style_with_ortho_and_receipt(
                        &cog,
                        scene_req,
                        &crate::ortho::OrthoOptions::default(),
                    )
                    .await?;
                // The general path fills unreached terrain pixels with nodata_height.
                let unfilled = receipt.path == PathChoice::SynthesizedEmpty
                    && req.style.terrain_nodata_fill().is_some();
                if !unfilled {
                    let has_unfilled = if probe_unfilled {
                        receipt.path != PathChoice::ZeroDecodePassthrough
                    } else {
                        false
                    };
                    return Ok((bytes, Vec::new(), receipt.to_render_path(), has_unfilled));
                }
            }
        }

        // Exact f64 mosaic path (`RawF64` / `NpyF64`).
        if matches!(req.format, OutputFormat::RawF64 | OutputFormat::NpyF64) {
            let (acc, mut tracker) = self
                .fold_mosaic_numeric(
                    &MosaicSceneFoldParams {
                        reproject,
                        scenes,
                        scene_req: TileDispatch {
                            format: OutputFormat::RawF64,
                            ..req
                        },
                        unscale: false,
                        ahead,
                        max_ahead,
                        skip_unopened,
                    },
                    f32_bands,
                )
                .await?;

            let has_unfilled = !acc.is_complete();
            let (_, mut canvas, filled_mask, filled, sample_type) = acc.into_f64(f32_bands);
            let opened_any = tracker.any_ok();
            if filled == 0
                && !opened_any
                && let Some(err) = tracker.last_err.take()
            {
                return Err(err);
            }
            if opened_any {
                fill_unfilled_planes(&mut canvas, &filled_mask, req.style);
            }
            let ts = req.tile_size as usize;
            let kind = if req.unscale {
                cogzilla_raster::SampleType::Float64
            } else {
                sample_type.unwrap_or(cogzilla_raster::SampleType::Float64)
            };
            let bytes = encode_f64_raw_or_npy_with_alpha(
                &canvas, f32_bands, ts, ts, req.format, kind, None, None, true,
            );
            return Ok((
                bytes,
                tracker.failed_assets,
                RenderPath::FusedCpu,
                has_unfilled,
            ));
        }

        // RawF32 / Npy mosaic path.
        if matches!(req.format, OutputFormat::RawF32 | OutputFormat::Npy) {
            let mut acc = FirstCanvas::f32(total_pixels, Some(f32_bands));
            let scene_req = TileDispatch {
                format: OutputFormat::RawF32,
                ..req
            };
            let mut tracker = self
                .fold_mosaic_scenes(
                    &MosaicSceneFoldParams {
                        reproject,
                        scenes,
                        scene_req,
                        unscale: false,
                        ahead,
                        max_ahead,
                        skip_unopened,
                    },
                    &mut acc,
                )
                .await?;

            let has_unfilled = !acc.is_complete();
            let (_, mut canvas, filled_mask, filled) = acc.into_f32(f32_bands);
            let opened_any = tracker.any_ok();
            let nodata_fill = req.style.terrain_nodata_fill().filter(|_| opened_any);
            if nodata_fill.is_some() {
                fill_unfilled_planes(&mut canvas, &filled_mask, req.style);
            } else if filled == 0 {
                if !opened_any && let Some(err) = tracker.last_err.take() {
                    return Err(err);
                }
                let raw = empty_tile_bytes(req.tile_size, OutputFormat::RawF32, f32_bands);
                return Ok((
                    format_float_tile(raw, f32_bands, req.tile_size, req.format),
                    tracker.failed_assets,
                    RenderPath::FusedCpu,
                    true,
                ));
            }
            let raw = f32_slice_to_le_bytes(&canvas);
            return Ok((
                format_float_tile(raw, f32_bands, req.tile_size, req.format),
                tracker.failed_assets,
                RenderPath::FusedCpu,
                has_unfilled,
            ));
        }

        // Standard RGBA compositing path.
        let mut acc = FirstCanvas::rgba(total_pixels);

        let base_scene_req = TileDispatch {
            format: OutputFormat::RawRgba,
            ..req
        };
        let mut tracker = self
            .fold_mosaic_scenes(
                &MosaicSceneFoldParams {
                    reproject,
                    scenes,
                    scene_req: base_scene_req,
                    unscale: req.unscale,
                    ahead,
                    max_ahead,
                    skip_unopened,
                },
                &mut acc,
            )
            .await?;

        let has_unfilled = !acc.is_complete();
        let (mut canvas, filled, opaque_pixels) = acc.into_rgba();
        let opened_any = tracker.any_ok();
        // A terrain encoding's `nodata_height` goes into the pixels no scene reached, which is
        // all of them when the scenes that opened have no elevation here.
        let nodata_fill = req.style.terrain_nodata_fill().filter(|_| opened_any);
        if filled == 0 && nodata_fill.is_none() {
            if !opened_any && let Some(err) = tracker.last_err.take() {
                return Err(err);
            }
            return Ok((
                empty_tile_bytes(req.tile_size, req.format, f32_bands),
                tracker.failed_assets,
                RenderPath::FusedCpu,
                true,
            ));
        }
        let opaque = opaque_pixels == total_pixels;
        let bytes = if req.style.draws_one_grey_band()
            && canvas
                .chunks_exact(4)
                .all(|p| p[3] == 0 || (p[0] == p[1] && p[1] == p[2]))
        {
            cogzilla_kernel::encode_grey_rgba_tile(&canvas, req.tile_size, opaque, req.format)
        } else {
            let fill = nodata_fill.filter(|_| !opaque);
            if let Some(fill) = fill {
                crate::encode::fill_clear_pixels(&mut canvas, fill);
            }
            let effective_opaque = if fill.is_some() {
                canvas.chunks_exact(4).all(|p| p[3] == 255)
            } else {
                opaque
            };
            encode_rgba_tile(&canvas, req.tile_size, effective_opaque, req.format)
        };
        Ok((
            bytes,
            tracker.failed_assets,
            RenderPath::FusedCpu,
            has_unfilled,
        ))
    }
}

#[cfg(test)]
mod tests;
