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
use crate::encode::f32_slice_to_le_bytes;
use crate::error::{TilerError, asset_fetch_error};
use crate::mosaic::fold::{
    FirstAccumulator, SceneErrorTracker, encode_f64_raw_or_npy, ramp_mosaic_ahead,
};
use crate::mosaic::loader::OrderedLoads;
use crate::plan::RenderStyle;

/// Maximum scenes read ahead in parallel during front-to-back mosaic compositing.
pub const MOSAIC_SCENES_AHEAD: usize = 8;

/// Maximum bands of one raster [`TilerContext::raster_planes`] reads for one tile.
pub const MAX_PLANES_PER_RASTER: usize = 32;

/// Maximum scenes rendered by the WebMercator XYZ tile mosaic engine.
pub const MAX_MOSAIC_SCENES_PER_TILE: usize = 64;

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
    fn is_nan(self) -> bool;
}

impl FloatPixel for f32 {
    const BYTES: usize = 4;

    #[inline(always)]
    fn read_le(src: &[u8], elem_idx: usize) -> Self {
        let off = elem_idx * 4;
        f32::from_le_bytes([src[off], src[off + 1], src[off + 2], src[off + 3]])
    }

    #[inline(always)]
    fn is_nan(self) -> bool {
        f32::is_nan(self)
    }
}

impl FloatPixel for f64 {
    const BYTES: usize = 8;

    #[inline(always)]
    fn read_le(src: &[u8], elem_idx: usize) -> Self {
        let off = elem_idx * 8;
        f64::from_le_bytes([
            src[off],
            src[off + 1],
            src[off + 2],
            src[off + 3],
            src[off + 4],
            src[off + 5],
            src[off + 6],
            src[off + 7],
        ])
    }

    #[inline(always)]
    fn is_nan(self) -> bool {
        f64::is_nan(self)
    }
}

/// Composite one CHW float scene (`f32` or `f64`) onto `canvas` using `Selection::First`
/// semantics: a pixel is claimed by the first scene where **any** band at that pixel is
/// non-NaN (masking a pixel only when **all** bands are nodata/NaN, matching `/cog`,
/// RGBA/GeoTIFF mosaics, and rasterio), tracked via `filled_mask` so `filled` can never
/// double-count or exit early.
pub(crate) fn composite_float_first<Src: FloatPixel, Dst: From<Src>>(
    canvas: &mut [Dst],
    filled_mask: &mut [bool],
    src: &[u8],
    bands: usize,
    total_pixels: usize,
    filled: &mut usize,
) {
    *filled += composite_float_first_with(
        canvas,
        filled_mask,
        src,
        bands,
        total_pixels,
        0..total_pixels,
        |v| v,
    );
}

/// [`composite_float_first`], passing each value a pixel takes through `prepare` (a scene's
/// [`crate::array_type::SceneRounding`]) on its way into `canvas`.
pub(crate) fn composite_float_first_with<Src: FloatPixel, Dst: From<Src>>(
    canvas: &mut [Dst],
    filled_mask: &mut [bool],
    src: &[u8],
    bands: usize,
    total_pixels: usize,
    pixels: std::ops::Range<usize>,
    prepare: impl Fn(Dst) -> Dst,
) -> usize {
    if src.len() != bands * total_pixels * Src::BYTES {
        return 0;
    }
    let mut added = 0;
    for i in pixels {
        if filled_mask[i] {
            continue;
        }
        let mut any_valid = false;
        for b in 0..bands {
            if !Src::read_le(src, b * total_pixels + i).is_nan() {
                any_valid = true;
                break;
            }
        }
        if any_valid {
            for b in 0..bands {
                canvas[b * total_pixels + i] =
                    prepare(Dst::from(Src::read_le(src, b * total_pixels + i)));
            }
            filled_mask[i] = true;
            added += 1;
        }
    }
    added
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
            (
                cog.index.scales.get(i).copied().unwrap_or(1.0),
                cog.index.offsets.get(i).copied().unwrap_or(0.0),
            )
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
        let (bytes, failed, _) = self
            .render_mosaic_scenes_style_with_report_and_path(scenes, req, true)
            .await?;
        Ok((bytes, failed))
    }

    pub(crate) async fn render_mosaic_scenes_style_with_report_and_path<H, U>(
        &self,
        scenes: &[H],
        req: TileDispatch<'_>,
        skip_unopened: bool,
    ) -> Result<(Bytes, Vec<String>, crate::plan::RenderPath), TilerError>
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
        self.render_mosaic_impl(scenes, req, 1, MOSAIC_SCENES_AHEAD, skip_unopened)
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

    async fn render_mosaic_scene<U: AsRef<str>>(
        &self,
        scene: &[U],
        base: TileDispatch<'_>,
        unscale: bool,
    ) -> Result<(Bytes, crate::array_type::DtypeRule), SceneFailure> {
        let cogs = self
            .open_scene(scene)
            .await
            .map_err(SceneFailure::Unopened)?;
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
            ..base
        };
        self.render_multi_cog_tile_style_with_ortho_and_path(
            &cogs,
            scene_req,
            &crate::ortho::OrthoOptions::default(),
        )
        .await
        .map(|(b, _)| (b, scene_rule))
        .map_err(SceneFailure::Unread)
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
        let mut one = req.clone();
        one.format = OutputFormat::RawF32;
        one.resample = match self.get_or_build_crs(&cog)? {
            CrsModel::WEB_MERCATOR => resampling,
            _ => reproject,
        };
        let pixels = (req.tile_size as usize).pow(2);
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
        let dispatch = req.dispatch(&req.bands);
        if scenes.is_empty() || scenes.iter().any(|s| s.is_empty()) {
            return Err(TilerError::BadRequest(
                "mosaic requires at least one asset per scene".into(),
            ));
        }
        let len_f64 = dispatch.style.output_bands() * (dispatch.tile_size as usize).pow(2) * 8;
        let len_f32 = len_f64 / 2;
        let scene_req = TileDispatch {
            format: OutputFormat::RawF64,
            ..dispatch
        };
        let mut reading = OrderedLoads::new(
            (0..scenes.len()).map(|i| self.render_mosaic_scene(&scenes[i], scene_req, false)),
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
            let (scene, kind) = scene.map_err(SceneFailure::into_error)?;
            opened_rule.merge(kind);
            if scene.len() == len_f64 && !nothing_f64(&scene) {
                each(&scene, kind.resolve());
            } else if scene.len() == len_f32 && !nothing_f32(&scene) {
                widened.clear();
                widened.reserve(len_f64);
                for &c in scene.as_chunks::<4>().0 {
                    widened.extend_from_slice(&f64::from(f32::from_le_bytes(c)).to_le_bytes());
                }
                each(&widened, kind.resolve());
            }
        }
        Ok(())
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
        each: impl FnMut(&[u8], Option<cogzilla_raster::SampleType>),
    ) -> Result<(), TilerError> {
        let dispatch = req.dispatch(&req.bands);
        self.mosaic_scene_values_style(scenes, dispatch, opened_rule, each)
            .await
    }

    pub(crate) async fn mosaic_scene_values_style(
        &self,
        scenes: &[Vec<String>],
        req: TileDispatch<'_>,
        opened_rule: &mut crate::array_type::DtypeRule,
        mut each: impl FnMut(&[u8], Option<cogzilla_raster::SampleType>),
    ) -> Result<(), TilerError> {
        if scenes.is_empty() || scenes.iter().any(|s| s.is_empty()) {
            return Err(TilerError::BadRequest(
                "mosaic requires at least one asset per scene".into(),
            ));
        }
        let len = req.style.output_bands() * (req.tile_size as usize).pow(2) * 4;
        let scene_req = TileDispatch {
            format: OutputFormat::RawF32,
            ..req
        };
        let mut reading = OrderedLoads::new(
            (0..scenes.len()).map(|i| self.render_mosaic_scene(&scenes[i], scene_req, false)),
        );
        let nothing = |scene: &[u8]| {
            scene
                .chunks_exact(4)
                .all(|v| f32::from_le_bytes([v[0], v[1], v[2], v[3]]).is_nan())
        };
        while let Some(scene) = reading.next(MOSAIC_SCENES_AHEAD).await {
            let (scene, kind) = scene.map_err(SceneFailure::into_error)?;
            opened_rule.merge(kind);
            if scene.len() == len && !nothing(&scene) {
                each(&scene, kind.resolve());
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
            .render_mosaic_impl(scenes, dispatch, 1, MOSAIC_SCENES_AHEAD, true)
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
        let (bytes, _, path) = self
            .render_mosaic_impl(scenes, req, 1, MOSAIC_SCENES_AHEAD, skip_unopened)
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
            .render_mosaic_impl(scenes, dispatch, ahead, MOSAIC_SCENES_AHEAD, false)
            .await?
            .0)
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    pub(crate) async fn render_mosaic_scenes_serial(
        &self,
        scenes: &[Vec<String>],
        req: &TileRequest,
    ) -> Result<Bytes, TilerError> {
        let dispatch = req.dispatch(&req.bands);
        Ok(self
            .render_mosaic_impl(scenes, dispatch, 1, 1, false)
            .await?
            .0)
    }

    /// Read and reduce one scene at a time, retaining the dtype of the consumed inputs.
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    pub(crate) async fn render_mosaic_first_values(
        &self,
        scenes: &[Vec<String>],
        req: &TileRequest,
    ) -> Result<(Vec<f64>, Option<cogzilla_raster::SampleType>), TilerError> {
        let bands = req.bands.output_bands();
        let (acc, _) = self
            .fold_mosaic_numeric(
                &MosaicSceneFoldParams {
                    scenes,
                    scene_req: req.dispatch(&req.bands),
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
    ) -> Result<(FirstAccumulator, SceneErrorTracker), TilerError>
    where
        H: AsRef<[U]>,
        U: AsRef<str>,
    {
        let req = params.scene_req;
        let mut acc = FirstAccumulator::f64((req.tile_size as usize).pow(2), Some(bands));
        let tracker = self
            .fold_mosaic_scenes(params, &mut acc, |acc, src, rule| {
                let round = rule.resolve().and_then(|kind| {
                    let whole =
                        crate::plan::dims::reads_whole_numbers(req.unscale, req.style, kind);
                    crate::array_type::SceneRounding::of(whole, kind, req.resample)
                });
                acc.push_f64_or_widened_f32_bytes(src, round)
            })
            .await?;
        Ok((acc, tracker))
    }

    async fn fold_mosaic_scenes<H, U>(
        &self,
        p: &MosaicSceneFoldParams<'_, H>,
        acc: &mut FirstAccumulator,
        mut on_scene: impl FnMut(
            &mut FirstAccumulator,
            &Bytes,
            crate::array_type::DtypeRule,
        ) -> Result<(), TilerError>,
    ) -> Result<SceneErrorTracker, TilerError>
    where
        H: AsRef<[U]>,
        U: AsRef<str>,
    {
        let MosaicSceneFoldParams {
            scenes,
            scene_req,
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
                    self.render_mosaic_scene(scene, scene_req, unscale).await,
                )
            }
        }));

        while !acc.is_complete() {
            let Some((scene_urls, src)) = reading.next(window).await else {
                break;
            };
            window = ramp_mosaic_ahead(window, max_ahead);
            let (src, st) = match src {
                Ok((bytes, st)) => {
                    tracker.rendered_any = true;
                    (bytes, st)
                }
                Err(SceneFailure::Unread(TilerError::NotFound(_))) => {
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
            on_scene(acc, &src, st)?;
        }

        Ok(tracker)
    }

    async fn render_mosaic_impl<H, U>(
        &self,
        scenes: &[H],
        req: TileDispatch<'_>,
        ahead: usize,
        max_ahead: usize,
        skip_unopened: bool,
    ) -> Result<(Bytes, Vec<String>, crate::plan::RenderPath), TilerError>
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
        // `RawF64` / `NpyF64` stay on it only for sources the single-COG renderer encodes
        // exactly (wide types, incl. exact 64-bit integers); narrower ones need the f64 mosaic
        // path below to be widened and typed (#2031).
        if scenes.len() == 1 && scenes[0].as_ref().len() == 1 {
            let only_uri = scenes[0].as_ref()[0].as_ref();
            let cog = self.open_cog(only_uri).await.map_err(|e| match e {
                TilerError::Io(io) => asset_fetch_error(only_uri, io),
                other => other,
            })?;
            let f64_out = matches!(req.format, OutputFormat::RawF64 | OutputFormat::NpyF64);
            if !f64_out || cog.index.full_res().sample_type.needs_f64() {
                let folded = fold_scene_unscale(&cog, req.style, req.unscale);
                let scene_req = TileDispatch {
                    style: folded.as_ref().unwrap_or(req.style),
                    ..req
                };
                let (bytes, path) = self
                    .render_tile_style_with_ortho_and_path(
                        &cog,
                        scene_req,
                        &crate::ortho::OrthoOptions::default(),
                    )
                    .await?;
                // A tile the scene does not reach comes back as the shared empty tile. With a
                // terrain `nodata_height` that goes on to the general path, which fills it.
                let unfilled = req.style.terrain_nodata_fill().is_some()
                    && bytes.as_ptr()
                        == empty_tile_bytes(req.tile_size, req.format, f32_bands).as_ptr();
                if !unfilled {
                    return Ok((bytes, Vec::new(), path));
                }
            }
        }

        // Exact f64 mosaic path (`RawF64` / `NpyF64`).
        if matches!(req.format, OutputFormat::RawF64 | OutputFormat::NpyF64) {
            let (acc, mut tracker) = self
                .fold_mosaic_numeric(
                    &MosaicSceneFoldParams {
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
            let bytes =
                encode_f64_raw_or_npy(&canvas, f32_bands, ts, ts, req.format, kind, None, true);
            return Ok((bytes, tracker.failed_assets, RenderPath::FusedCpu));
        }

        // RawF32 / Npy mosaic path.
        if matches!(req.format, OutputFormat::RawF32 | OutputFormat::Npy) {
            let mut acc = FirstAccumulator::f32(total_pixels, Some(f32_bands));
            let scene_req = TileDispatch {
                format: OutputFormat::RawF32,
                ..req
            };
            let empty_f32_sentinel =
                empty_tile_bytes(req.tile_size, OutputFormat::RawF32, f32_bands);
            let mut tracker = self
                .fold_mosaic_scenes(
                    &MosaicSceneFoldParams {
                        scenes,
                        scene_req,
                        unscale: false,
                        ahead,
                        max_ahead,
                        skip_unopened,
                    },
                    &mut acc,
                    |acc, src, _| {
                        if src.as_ptr() != empty_f32_sentinel.as_ptr() {
                            acc.push_f32_bytes(src, false);
                        }
                        Ok(())
                    },
                )
                .await?;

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
                ));
            }
            let raw = f32_slice_to_le_bytes(&canvas);
            return Ok((
                format_float_tile(raw, f32_bands, req.tile_size, req.format),
                tracker.failed_assets,
                RenderPath::FusedCpu,
            ));
        }

        // Standard RGBA compositing path.
        let mut acc = FirstAccumulator::rgba(total_pixels);

        let base_scene_req = TileDispatch {
            format: OutputFormat::RawRgba,
            ..req
        };
        let empty_rgba_sentinel = empty_tile_bytes(req.tile_size, OutputFormat::RawRgba, 1);

        let mut tracker = self
            .fold_mosaic_scenes(
                &MosaicSceneFoldParams {
                    scenes,
                    scene_req: base_scene_req,
                    unscale: req.unscale,
                    ahead,
                    max_ahead,
                    skip_unopened,
                },
                &mut acc,
                |acc, src, _| {
                    if src.as_ptr() != empty_rgba_sentinel.as_ptr() {
                        acc.push_rgba(src);
                    }
                    Ok(())
                },
            )
            .await?;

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
        Ok((bytes, tracker.failed_assets, RenderPath::FusedCpu))
    }
}

#[cfg(test)]
mod tests;
