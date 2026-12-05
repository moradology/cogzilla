//! Multi-scene mosaic & catalog tile rendering on [`TilerContext<S>`] with `MOSAIC_SCENES_AHEAD`
//! read-ahead and early-exit pixel coverage.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use bytes::Bytes;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::{ColormapName, OutputFormat, ResampleMode, empty_tile_bytes, encode_rgba_tile};
use cogzilla_proj::CrsModel;
use futures_util::future::try_join_all;
use futures_util::stream::{FuturesOrdered, StreamExt};

use crate::block_store::CogBlockStore;
use crate::cog::{
    BandRequest, TileDispatch, TileRequest, TilerContext, format_float_tile,
};
use crate::plan::RenderStyle;
use crate::error::{TilerError, asset_fetch_error};
use crate::bbox::grid::validate_multi_cog_grid;

/// Maximum scenes read ahead in parallel during front-to-back mosaic compositing.
pub const MOSAIC_SCENES_AHEAD: usize = 8;

/// Maximum bands of one raster [`TilerContext::raster_planes`] reads for one tile.
pub const MAX_PLANES_PER_RASTER: usize = 32;

/// Maximum scenes handled by the fast-path WebMercator XYZ tile mosaic renderer.
pub(crate) const MAX_MOSAIC_SCENES_PER_TILE: usize = 64;

pub(crate) fn catalog_err_to_tiler(err: impl Into<TilerError>) -> TilerError {
    err.into()
}

#[cfg(not(target_arch = "wasm32"))]
type SceneRead<'a> = Pin<
    Box<dyn Future<Output = Result<(Bytes, crate::array_type::DtypeRule), SceneFailure>> + Send + 'a>,
>;
#[cfg(target_arch = "wasm32")]
type SceneRead<'a> =
    Pin<Box<dyn Future<Output = Result<(Bytes, crate::array_type::DtypeRule), SceneFailure>> + 'a>>;

struct ScenesInOrder<'a, S: CogBlockStore> {
    ctx: &'a TilerContext<S>,
    scenes: &'a [Vec<String>],
    base: TileDispatch<'a>,
    unscale: bool,
    next: usize,
    window: usize,
    reading: FuturesOrdered<SceneRead<'a>>,
}

enum SceneFailure {
    Unopened(TilerError),
    Unread(TilerError),
}

/// Whether a per-scene open or read error should be skipped (recording the scene as failed
/// and continuing to the next scene) rather than aborting the entire mosaic request.
///
/// Fatal security/policy errors (`err.is_fatal()`) and client/request-level errors
/// (`BadRequest`, `PayloadTooLarge`, `NotImplemented`, `MethodNotAllowed`, `Tms`, `NoContent`)
/// always abort immediately so a bad request returns 400/413/501 consistently across every
/// mosaic tile, bbox, and pixel-selection path.
pub(crate) fn is_skippable_scene_error(err: &TilerError) -> bool {
    if err.is_fatal() || err.is_source_changed() {
        return false;
    }
    match err {
        TilerError::Io(_)
        | TilerError::BadGateway(_)
        | TilerError::RequestTimeout(_)
        | TilerError::NotFound(_)
        | TilerError::Proj(_) => true,
        #[cfg(feature = "zarr")]
        TilerError::Zarr(_) => true,
        TilerError::Shared(inner) => is_skippable_scene_error(inner),
        TilerError::BadRequest(_)
        | TilerError::PayloadTooLarge(_)
        | TilerError::NotImplemented(_)
        | TilerError::MethodNotAllowed(_)
        | TilerError::Tms(_)
        | TilerError::NoContent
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
    if src.len() != bands * total_pixels * Src::BYTES {
        return;
    }
    for i in 0..total_pixels {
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
                canvas[b * total_pixels + i] = Dst::from(Src::read_le(src, b * total_pixels + i));
            }
            filled_mask[i] = true;
            *filled += 1;
        }
    }
}

/// Write a terrain encoding's `nodata_height` ([`RenderStyle::terrain_nodata_fill`]) into the
/// pixels of a three-plane float canvas that no scene filled. Does nothing for any other style.
fn fill_unfilled_planes<T: From<u8> + Copy>(canvas: &mut [T], filled_mask: &[bool], style: &RenderStyle) {
    let Some([r, g, b, _]) = style.terrain_nodata_fill() else { return };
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

struct MosaicSceneFoldParams<'a> {
    scenes: &'a [Vec<String>],
    scene_req: TileDispatch<'a>,
    unscale: bool,
    ahead: usize,
    skip_unopened: bool,
    total_pixels: usize,
}

struct SceneFoldOutcome {
    filled: usize,
    opened_any: bool,
    last_err: Option<TilerError>,
    failed_assets: Vec<String>,
    sample_type: Option<cogzilla_raster::SampleType>,
}

impl SceneFailure {
    fn into_error(self) -> TilerError {
        match self {
            Self::Unopened(e) | Self::Unread(e) => e,
        }
    }
}

impl<'a, S: CogBlockStore> ScenesInOrder<'a, S> {
    async fn next(&mut self) -> Option<Result<(Bytes, crate::array_type::DtypeRule), SceneFailure>> {
        while self.reading.len() < self.window && self.next < self.scenes.len() {
            let scene = &self.scenes[self.next];
            self.reading.push_back(Box::pin(
                self.ctx
                    .render_mosaic_scene(scene, self.base, self.unscale),
            ));
            self.next += 1;
        }
        let scene = self.reading.next().await;
        self.window = (self.window * 2).min(MOSAIC_SCENES_AHEAD);
        scene
    }
}

/// Whether rasters lie on one grid, pixel for pixel at every overview and in the same place.
pub fn on_one_grid(cogs: &[Arc<OpenedCog>]) -> bool {
    let Some(first) = cogs.first() else {
        return true;
    };
    let placed = |c: &OpenedCog| {
        let t = &c.index.full_res().crs_to_pixel;
        [t.a, t.b, t.c, t.d, t.e, t.f]
    };
    let origin = placed(first);
    cogs.iter().all(|c| {
        c.index.ifds.len() == first.index.ifds.len()
            && placed(c)
                .iter()
                .zip(&origin)
                .all(|(a, b)| (a - b).abs() <= 1e-9 * b.abs().max(1.0))
    }) && (0..first.index.ifds.len()).all(|ifd| validate_multi_cog_grid(cogs, ifd).is_ok())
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

/// Output band count for a [`BandRequest`].
pub fn value_bands(bands: &BandRequest) -> usize {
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
        let style = RenderStyle::from(&req.bands);
        let dispatch = TileDispatch {
            tile: req.tile,
            tile_size: req.tile_size,
            style: &style,
            resample: req.resample,
            format: req.format,
            unscale: req.unscale,
        };
        self.render_mosaic_scenes_style_with_report(scenes, dispatch).await
    }

    pub(crate) async fn render_mosaic_scenes_style_with_report(
        &self,
        scenes: &[Vec<String>],
        req: TileDispatch<'_>,
    ) -> Result<(Bytes, Vec<String>), TilerError> {
        let (bytes, failed, _) = self
            .render_mosaic_scenes_style_with_report_and_path(scenes, req)
            .await?;
        Ok((bytes, failed))
    }

    pub(crate) async fn render_mosaic_scenes_style_with_report_and_path(
        &self,
        scenes: &[Vec<String>],
        req: TileDispatch<'_>,
    ) -> Result<(Bytes, Vec<String>, crate::plan::RenderPath), TilerError> {
        if scenes.is_empty() {
            return Err(TilerError::BadRequest(
                "mosaic requires at least one scene".into(),
            ));
        }
        let scenes = &scenes[..scenes.len().min(MAX_MOSAIC_SCENES_PER_TILE)];
        self.render_mosaic_impl(scenes, req, 1, true).await
    }

    async fn open_scene(&self, scene: &[String]) -> Result<Vec<Arc<OpenedCog>>, TilerError> {
        if let [only] = scene {
            return Ok(vec![self.open_cog(only).await.map_err(|e| match e {
                TilerError::Io(io) => asset_fetch_error(only, io),
                other => other,
            })?]);
        }
        let futs = scene.iter().map(|uri| async move {
            self.open_cog(uri).await.map_err(|e| match e {
                TilerError::Io(io) => asset_fetch_error(uri, io),
                other => other,
            })
        });
        try_join_all(futs).await
    }

    async fn render_mosaic_scene(
        &self,
        scene: &[String],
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

    fn mosaic_scenes_in_order<'a>(
        &'a self,
        scenes: &'a [Vec<String>],
        base: TileDispatch<'a>,
        unscale: bool,
        ahead: usize,
    ) -> ScenesInOrder<'a, S> {
        ScenesInOrder {
            ctx: self,
            scenes,
            base,
            unscale,
            next: 0,
            window: ahead.clamp(1, MOSAIC_SCENES_AHEAD),
            reading: FuturesOrdered::new(),
        }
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
            CrsModel::Epsg3857 => resampling,
            _ => reproject,
        };
        let pixels = (req.tile_size as usize).pow(2);
        let mut planes = Vec::with_capacity(wanted.len());
        for band in &wanted {
            one.bands = BandRequest::Single {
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

    /// Stream each contributing scene's raw `f32` CHW values over the tile to `each`.
    pub async fn mosaic_scene_values(
        &self,
        scenes: &[Vec<String>],
        req: &TileRequest,
        each: impl FnMut(&[u8]),
    ) -> Result<(), TilerError> {
        let style = RenderStyle::from(&req.bands);
        let dispatch = TileDispatch {
            tile: req.tile,
            tile_size: req.tile_size,
            style: &style,
            resample: req.resample,
            format: req.format,
            unscale: req.unscale,
        };
        self.mosaic_scene_values_style(scenes, dispatch, each).await
    }

    pub(crate) async fn mosaic_scene_values_style(
        &self,
        scenes: &[Vec<String>],
        req: TileDispatch<'_>,
        mut each: impl FnMut(&[u8]),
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
        let mut reading =
            self.mosaic_scenes_in_order(scenes, scene_req, false, MOSAIC_SCENES_AHEAD);
        let nothing = |scene: &[u8]| {
            scene
                .chunks_exact(4)
                .all(|v| f32::from_le_bytes([v[0], v[1], v[2], v[3]]).is_nan())
        };
        while let Some(scene) = reading.next().await {
            let (scene, _) = scene.map_err(SceneFailure::into_error)?;
            if scene.len() == len && !nothing(&scene) {
                each(&scene);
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
        let style = RenderStyle::from(&req.bands);
        let dispatch = TileDispatch {
            tile: req.tile,
            tile_size: req.tile_size,
            style: &style,
            resample: req.resample,
            format: req.format,
            unscale: req.unscale,
        };
        Ok(self.render_mosaic_impl(scenes, dispatch, 1, true).await?.0)
    }

    /// Render a front-to-back mosaic across `scenes` directly from [`TileDispatch`] and return
    /// the exact [`crate::plan::RenderPath`] executed.
    pub(crate) async fn render_mosaic_scenes_style_with_path(
        &self,
        scenes: &[Vec<String>],
        req: TileDispatch<'_>,
        skip_unopened: bool,
    ) -> Result<(Bytes, crate::plan::RenderPath), TilerError> {
        let (bytes, _, path) = self.render_mosaic_impl(scenes, req, 1, skip_unopened).await?;
        Ok((bytes, path))
    }

    /// Render a front-to-back mosaic across `scenes`, reading up to `ahead` scenes at once from the start.
    pub async fn render_mosaic_scenes_ahead(
        &self,
        scenes: &[Vec<String>],
        req: &TileRequest,
        ahead: usize,
    ) -> Result<Bytes, TilerError> {
        let style = RenderStyle::from(&req.bands);
        let dispatch = TileDispatch {
            tile: req.tile,
            tile_size: req.tile_size,
            style: &style,
            resample: req.resample,
            format: req.format,
            unscale: req.unscale,
        };
        Ok(self.render_mosaic_impl(scenes, dispatch, ahead, false).await?.0)
    }

    async fn fold_mosaic_scenes(
        &self,
        p: &MosaicSceneFoldParams<'_>,
        mut on_scene: impl FnMut(&Bytes, &mut usize),
    ) -> Result<SceneFoldOutcome, TilerError> {
        let MosaicSceneFoldParams {
            scenes,
            scene_req,
            unscale,
            ahead,
            skip_unopened,
            total_pixels,
        } = *p;
        let mut filled = 0usize;
        let mut opened_any = false;
        let mut last_err: Option<TilerError> = None;
        let mut failed_assets: Vec<String> = Vec::new();
        let mut dtype_rule = crate::array_type::DtypeRule::empty();
        let mut scene_i = 0usize;
        let scene_style = scene_req.style.for_mosaic_scene();
        let scene_req = TileDispatch { style: &scene_style, ..scene_req };
        let mut reading = self.mosaic_scenes_in_order(scenes, scene_req, unscale, ahead);

        while filled < total_pixels {
            let scene_urls = &scenes[scene_i.min(scenes.len() - 1)];
            scene_i += 1;
            let Some(src) = reading.next().await else {
                break;
            };
            let (src, st) = match src {
                Ok(pair) => {
                    opened_any = true;
                    pair
                }
                Err(SceneFailure::Unread(TilerError::NotFound(_))) => {
                    opened_any = true;
                    continue;
                }
                Err(failure) if skip_unopened => {
                    let err = failure.into_error();
                    if is_skippable_scene_error(&err) {
                        failed_assets
                            .extend(scene_urls.iter().map(|u| cogzilla_io::redact_http_url(u)));
                        last_err = Some(match err {
                            TilerError::Io(io) => asset_fetch_error(&scene_urls[0], io),
                            other => other,
                        });
                        continue;
                    }
                    return Err(err);
                }
                Err(failure) => return Err(failure.into_error()),
            };
            dtype_rule = dtype_rule.merge(st);
            on_scene(&src, &mut filled);
        }

        Ok(SceneFoldOutcome {
            filled,
            opened_any,
            last_err,
            failed_assets,
            sample_type: dtype_rule.resolve(),
        })
    }

    async fn render_mosaic_impl(
        &self,
        scenes: &[Vec<String>],
        req: TileDispatch<'_>,
        ahead: usize,
        skip_unopened: bool,
    ) -> Result<(Bytes, Vec<String>, crate::plan::RenderPath), TilerError> {
        use crate::plan::RenderPath;
        if scenes.is_empty() || scenes.iter().any(|s| s.is_empty()) {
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
        if scenes.len() == 1 && scenes[0].len() == 1 {
            let cog = self.open_cog(&scenes[0][0]).await.map_err(|e| match e {
                TilerError::Io(io) => asset_fetch_error(&scenes[0][0], io),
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
                    && bytes.as_ptr() == empty_tile_bytes(req.tile_size, req.format, f32_bands).as_ptr();
                if !unfilled {
                    return Ok((bytes, Vec::new(), path));
                }
            }
        }

        // Exact f64 mosaic path (`RawF64` / `NpyF64`).
        if matches!(req.format, OutputFormat::RawF64 | OutputFormat::NpyF64) {
            let mut canvas = vec![f64::NAN; f32_bands * total_pixels];
            let mut filled_mask = vec![false; total_pixels];
            let scene_req = TileDispatch {
                format: OutputFormat::RawF64,
                ..req
            };
            let outcome = self
                .fold_mosaic_scenes(
                    &MosaicSceneFoldParams {
                        scenes,
                        scene_req,
                        unscale: false,
                        ahead,
                        skip_unopened,
                        total_pixels,
                    },
                    |src, filled| {
                        if src.len() == f32_bands * total_pixels * 8 {
                            composite_float_first::<f64, f64>(
                                &mut canvas,
                                &mut filled_mask,
                                src,
                                f32_bands,
                                total_pixels,
                                filled,
                            );
                        } else {
                            composite_float_first::<f32, f64>(
                                &mut canvas,
                                &mut filled_mask,
                                src,
                                f32_bands,
                                total_pixels,
                                filled,
                            );
                        }
                    },
                )
                .await?;

            if outcome.filled == 0
                && !outcome.opened_any
                && let Some(err) = outcome.last_err
            {
                return Err(err);
            }
            if outcome.opened_any {
                fill_unfilled_planes(&mut canvas, &filled_mask, req.style);
            }
            if req.format == OutputFormat::NpyF64 {
                let ts = req.tile_size as usize;
                let kind = if req.unscale {
                    cogzilla_raster::SampleType::Float64
                } else {
                    outcome
                        .sample_type
                        .unwrap_or(cogzilla_raster::SampleType::Float64)
                };
                return Ok((
                    cogzilla_kernel::encode_npy_typed_f64(
                        &canvas,
                        f32_bands,
                        ts,
                        ts,
                        kind,
                        None,
                        true,
                    ),
                    outcome.failed_assets,
                    RenderPath::FusedCpu,
                ));
            }
            let mut out = bytes::BytesMut::with_capacity(f32_bands * total_pixels * 8);
            for v in canvas {
                out.extend_from_slice(&v.to_le_bytes());
            }
            return Ok((out.freeze(), outcome.failed_assets, RenderPath::FusedCpu));
        }

        // RawF32 / Npy mosaic path.
        if matches!(req.format, OutputFormat::RawF32 | OutputFormat::Npy) {
            let mut canvas = vec![f32::NAN; f32_bands * total_pixels];
            let mut filled_mask = vec![false; total_pixels];
            let scene_req = TileDispatch {
                format: OutputFormat::RawF32,
                ..req
            };
            let empty_f32_sentinel =
                empty_tile_bytes(req.tile_size, OutputFormat::RawF32, f32_bands);
            let outcome = self
                .fold_mosaic_scenes(
                    &MosaicSceneFoldParams {
                        scenes,
                        scene_req,
                        unscale: false,
                        ahead,
                        skip_unopened,
                        total_pixels,
                    },
                    |src, filled| {
                        if src.as_ptr() == empty_f32_sentinel.as_ptr() {
                            return;
                        }
                        composite_float_first::<f32, f32>(
                            &mut canvas,
                            &mut filled_mask,
                            src,
                            f32_bands,
                            total_pixels,
                            filled,
                        );
                    },
                )
                .await?;

            let nodata_fill = req.style.terrain_nodata_fill().filter(|_| outcome.opened_any);
            if nodata_fill.is_some() {
                fill_unfilled_planes(&mut canvas, &filled_mask, req.style);
            } else if outcome.filled == 0 {
                if !outcome.opened_any
                    && let Some(err) = outcome.last_err
                {
                    return Err(err);
                }
                let raw = empty_tile_bytes(req.tile_size, OutputFormat::RawF32, f32_bands);
                return Ok((
                    format_float_tile(raw, f32_bands, req.tile_size, req.format),
                    outcome.failed_assets,
                    RenderPath::FusedCpu,
                ));
            }
            let mut out = bytes::BytesMut::with_capacity(f32_bands * total_pixels * 4);
            for v in canvas {
                out.extend_from_slice(&v.to_le_bytes());
            }
            let raw = out.freeze();
            return Ok((
                format_float_tile(raw, f32_bands, req.tile_size, req.format),
                outcome.failed_assets,
                RenderPath::FusedCpu,
            ));
        }

        // Standard RGBA compositing path.
        let mut canvas = vec![0u8; total_pixels * 4];
        let mut opaque_pixels = 0usize;

        let base_scene_req = TileDispatch {
            format: OutputFormat::RawRgba,
            ..req
        };
        let empty_rgba_sentinel = empty_tile_bytes(req.tile_size, OutputFormat::RawRgba, 1);

        let outcome = self
            .fold_mosaic_scenes(
                &MosaicSceneFoldParams {
                    scenes,
                    scene_req: base_scene_req,
                    unscale: req.unscale,
                    ahead,
                    skip_unopened,
                    total_pixels,
                },
                |src, filled| {
                    if src.as_ptr() == empty_rgba_sentinel.as_ptr() {
                        return;
                    }
                    composite_rgba_first(&mut canvas, src, filled, &mut opaque_pixels);
                },
            )
            .await?;

        // A terrain encoding's `nodata_height` goes into the pixels no scene reached, which is
        // all of them when the scenes that opened have no elevation here.
        let nodata_fill = req.style.terrain_nodata_fill().filter(|_| outcome.opened_any);
        if outcome.filled == 0 && nodata_fill.is_none() {
            if !outcome.opened_any
                && let Some(err) = outcome.last_err
            {
                return Err(err);
            }
            return Ok((
                empty_tile_bytes(req.tile_size, req.format, f32_bands),
                outcome.failed_assets,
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
            encode_rgba_tile(&canvas, req.tile_size, opaque || fill.is_some(), req.format)
        };
        Ok((bytes, outcome.failed_assets, RenderPath::FusedCpu))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_io::{IoError, MemoryByteStore};
    use cogzilla_tiff::geotiff::{
        GeoTiffLayout, GeoTiffPhotometric, GeoTiffSample, GeoTiffSpec, GeoTiffWriteOptions,
        write_geotiff, write_geotiff_typed_f32_chw_with_options,
    };
    use cogzilla_proj::{TileCoord, tile_bounds_3857};
    use cogzilla_raster::SampleType;

    fn make_3band_f64_3857_cog(
        tile: TileCoord,
        dim: u32,
        pixel_fn: impl Fn(u32, u32) -> [f64; 3],
    ) -> Vec<u8> {
        let (min_x, min_y, max_x, max_y) = tile_bounds_3857(tile);
        let spec = GeoTiffSpec {
            width: dim,
            height: dim,
            bands: 3,
            sample: GeoTiffSample::F64,
            sample_format_tag: true,
            layout: GeoTiffLayout::Planar,
            photometric: GeoTiffPhotometric::Rgb,
            extra_samples: &[],
            nodata: None,
            bbox: [min_x, min_y, max_x, max_y],
            epsg: 3857,
        };
        write_geotiff(&spec, |buf| {
            for b in 0..3 {
                for y in 0..dim {
                    for x in 0..dim {
                        let v = pixel_fn(x, y)[b];
                        buf.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
        })
        .to_vec()
    }

    fn make_3band_3857_cog(
        tile: TileCoord,
        dim: u32,
        pixel_fn: impl Fn(u32, u32) -> [f32; 3],
    ) -> Vec<u8> {
        let (min_x, min_y, max_x, max_y) = tile_bounds_3857(tile);
        let n_px = (dim * dim) as usize;
        let mut raw = vec![0u8; 3 * n_px * 4];
        for y in 0..dim {
            for x in 0..dim {
                let idx = (y * dim + x) as usize;
                let vals = pixel_fn(x, y);
                for (b, v) in vals.into_iter().enumerate() {
                    let off = (b * n_px + idx) * 4;
                    raw[off..off + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
        }
        write_geotiff_typed_f32_chw_with_options(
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
        )
        .to_vec()
    }

    fn parse_npy_header_len(npy: &[u8]) -> usize {
        assert!(npy.len() >= 10 && &npy[..6] == b"\x93NUMPY");
        let hlen = u16::from_le_bytes([npy[8], npy[9]]) as usize;
        10 + hlen
    }

    fn decode_npy_f32_planes(npy: &[u8]) -> Vec<f32> {
        let start = parse_npy_header_len(npy);
        npy[start..]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn decode_npy_f64_planes(npy: &[u8]) -> Vec<f64> {
        let start = parse_npy_header_len(npy);
        npy[start..]
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .collect()
    }

    #[tokio::test]
    async fn mosaic_f64_matches_f32_with_partial_band_coverage_and_no_early_exit() {
        let tile = TileCoord { z: 0, x: 0, y: 0 };
        let dim = 256u32;
        let n_px = (dim * dim) as usize;

        // Scene 1 (Float64): left half has band 0 = NaN, bands 1..2 = valid; right half all NaN.
        // Previously RawF64/NpyF64 used `any_valid` + `!canvas[i].is_nan()`, causing it to
        // write (NaN, 10, 20) and increment `filled`, then re-enter on Scene 2 and double-count
        // `filled`, hitting `filled >= total_pixels` and exiting BEFORE reading Scene 3!
        let scene1 = make_3band_f64_3857_cog(tile, dim, |x, _y| {
            if x < dim / 2 {
                [f64::NAN, 10.0, 20.0]
            } else {
                [f64::NAN, f64::NAN, f64::NAN]
            }
        });
        // Scene 2 (Float64): left half all valid (100, 200, 300); right half all NaN.
        let scene2 = make_3band_f64_3857_cog(tile, dim, |x, _y| {
            if x < dim / 2 {
                [100.0, 200.0, 300.0]
            } else {
                [f64::NAN, f64::NAN, f64::NAN]
            }
        });
        // Scene 3 (Float32): right half (x >= dim/2, y < dim-2) all valid (40, 50, 60);
        // bottom-right all NaN. Also exercises heterogeneous f32-into-f64 compositing!
        let scene3 = make_3band_3857_cog(tile, dim, |x, y| {
            if x >= dim / 2 && y < dim - 2 {
                [40.0, 50.0, 60.0]
            } else {
                [f32::NAN, f32::NAN, f32::NAN]
            }
        });

        let store = MemoryByteStore::new();
        store.insert("mem://s1.tif", scene1);
        store.insert("mem://s2.tif", scene2);
        store.insert("mem://s3.tif", scene3);
        let ctx = TilerContext::new(store, 16 * 1024 * 1024);

        let scenes = vec![
            vec!["mem://s1.tif".to_string()],
            vec!["mem://s2.tif".to_string()],
            vec!["mem://s3.tif".to_string()],
        ];
        let base_req = TileRequest {
            tile,
            tile_size: dim,
            bands: BandRequest::Rgb {
                bands_1based: [1, 2, 3],
                rescale_min: [0.0; 3],
                rescale_max: [255.0; 3],
            },
            resample: ResampleMode::Nearest,
            format: OutputFormat::Npy,
            unscale: false,
        };
        let mut req_f64 = base_req.clone();
        req_f64.format = OutputFormat::NpyF64;

        let npy_f32 = ctx.render_mosaic_scenes(&scenes, &base_req).await.unwrap();
        let npy_f64 = ctx.render_mosaic_scenes(&scenes, &req_f64).await.unwrap();

        let vals_f32 = decode_npy_f32_planes(&npy_f32);
        let vals_f64 = decode_npy_f64_planes(&npy_f64);
        // 3 data bands + 1 validity mask band.
        assert_eq!(vals_f32.len(), 4 * n_px);
        assert_eq!(vals_f64.len(), 4 * n_px);

        // Data bands (0..3*n_px): exact value parity (including NaN positions).
        for idx in 0..(3 * n_px) {
            let a = vals_f32[idx] as f64;
            let b = vals_f64[idx];
            if a.is_nan() {
                assert!(b.is_nan(), "data mismatch at elem {idx}: f32=NaN, f64={b}");
            } else {
                assert_eq!(a, b, "data mismatch at elem {idx}: f32={a}, f64={b}");
            }
        }
        // Mask band (3*n_px..4*n_px): identical per-pixel validity (f32 uses 255.0, typed f64 uses f64::MAX).
        for i in 0..n_px {
            let m32 = vals_f32[3 * n_px + i] > 0.0;
            let m64 = vals_f64[3 * n_px + i] > 0.0;
            assert_eq!(m32, m64, "mask mismatch at pixel {i}: f32={m32}, f64={m64}");
        }

        // Verify left half came from scene 1 (NaN, 10, 20) — a pixel is valid as long as ANY
        // band is non-NaN, and `filled_mask` prevents scene 2 from overwriting or double-counting
        // `filled`; right-top came from scene 3 (40, 50, 60) proving scene 3 was NOT skipped by
        // early exit; and bottom-right (all bands NaN) is masked.
        let left_px = 0usize;
        assert!(vals_f64[left_px].is_nan());
        assert_eq!(vals_f64[n_px + left_px], 10.0);
        assert_eq!(vals_f64[2 * n_px + left_px], 20.0);
        assert!(vals_f64[3 * n_px + left_px] > 0.0);
        assert_eq!(vals_f32[3 * n_px + left_px], 255.0);

        let right_top_px = (dim / 2) as usize;
        assert_eq!(vals_f64[right_top_px], 40.0);
        assert_eq!(vals_f64[n_px + right_top_px], 50.0);
        assert_eq!(vals_f64[2 * n_px + right_top_px], 60.0);
        assert!(vals_f64[3 * n_px + right_top_px] > 0.0);
        assert_eq!(vals_f32[3 * n_px + right_top_px], 255.0);

        let right_bot_px = ((dim - 1) * dim + dim - 1) as usize;
        assert!(vals_f64[right_bot_px].is_nan());
        assert!(vals_f64[3 * n_px + right_bot_px] <= 0.0);
        assert_eq!(vals_f32[3 * n_px + right_bot_px], 0.0);
    }

    #[test]
    fn composite_rgba_first_tracks_partial_alpha_filled_and_opaque_separately() {
        let mut canvas = vec![0u8; 2 * 4];
        let mut filled = 0usize;
        let mut opaque = 0usize;

        // Pixel 0: semi-transparent (alpha = 128), Pixel 1: opaque (alpha = 255).
        let scene1 = [10, 20, 30, 128, 40, 50, 60, 255];
        composite_rgba_first(&mut canvas, &scene1, &mut filled, &mut opaque);
        assert_eq!(filled, 2);
        assert_eq!(opaque, 1);

        // Second scene must not overwrite already-claimed partial-alpha pixel 0.
        let scene2 = [99, 99, 99, 255, 88, 88, 88, 255];
        composite_rgba_first(&mut canvas, &scene2, &mut filled, &mut opaque);
        assert_eq!(filled, 2);
        assert_eq!(opaque, 1);
        assert_eq!(&canvas[..4], &[10, 20, 30, 128]);
        assert_eq!(&canvas[4..8], &[40, 50, 60, 255]);
    }

    #[test]
    fn skippable_scene_error_policy_classifies_variants_consistently() {
        // Skippable per-scene errors:
        assert!(is_skippable_scene_error(&TilerError::Io(IoError::from(
            std::io::Error::new(std::io::ErrorKind::NotFound, "missing")
        ))));
        assert!(is_skippable_scene_error(&TilerError::BadGateway("upstream 502".into())));
        assert!(is_skippable_scene_error(&TilerError::RequestTimeout("timed out".into())));
        assert!(is_skippable_scene_error(&TilerError::NotFound("no overlap".into())));
        assert!(is_skippable_scene_error(&TilerError::Shared(Arc::new(
            TilerError::BadGateway("shared 502".into())
        ))));

        // Non-skippable fatal or client/request errors:
        assert!(!is_skippable_scene_error(&TilerError::Io(IoError::Forbidden("ssrf".into()))));
        assert!(!is_skippable_scene_error(&TilerError::Shared(Arc::new(
            TilerError::Io(IoError::Forbidden("ssrf".into()))
        ))));
        assert!(!is_skippable_scene_error(&TilerError::BadRequest("band out of range".into())));
        assert!(!is_skippable_scene_error(&TilerError::PayloadTooLarge("budget".into())));
        assert!(!is_skippable_scene_error(&TilerError::NotImplemented("unsupported".into())));
        assert!(!is_skippable_scene_error(&TilerError::MethodNotAllowed("POST")));
    }

    #[test]
    fn composite_float_first_masks_only_when_all_bands_are_nan() {
        // 3 bands, 4 pixels:
        // px 0: band 0 = NaN, bands 1..2 valid -> valid (claimed by scene 1)
        // px 1: bands 0, 2 = NaN, band 1 valid -> valid (claimed by scene 1)
        // px 2: all bands NaN -> invalid in scene 1, claimed by scene 2
        // px 3: all bands NaN in both scenes -> remains NaN / unfilled
        let bands = 3usize;
        let n_px = 4usize;
        let encode_f32 = |vals: &[f32]| -> Vec<u8> {
            vals.iter().flat_map(|v| v.to_le_bytes()).collect()
        };
        let scene1 = encode_f32(&[
            // band 0
            f32::NAN, f32::NAN, f32::NAN, f32::NAN,
            // band 1
            10.0, 20.0, f32::NAN, f32::NAN,
            // band 2
            30.0, f32::NAN, f32::NAN, f32::NAN,
        ]);
        let scene2 = encode_f32(&[
            // band 0
            100.0, 101.0, 102.0, f32::NAN,
            // band 1
            200.0, 201.0, 202.0, f32::NAN,
            // band 2
            300.0, 301.0, 302.0, f32::NAN,
        ]);

        let mut canvas = vec![f32::NAN; bands * n_px];
        let mut filled_mask = vec![false; n_px];
        let mut filled = 0usize;

        composite_float_first::<f32, f32>(
            &mut canvas,
            &mut filled_mask,
            &scene1,
            bands,
            n_px,
            &mut filled,
        );
        assert_eq!(filled, 2);
        assert_eq!(filled_mask, [true, true, false, false]);

        composite_float_first::<f32, f32>(
            &mut canvas,
            &mut filled_mask,
            &scene2,
            bands,
            n_px,
            &mut filled,
        );
        assert_eq!(filled, 3);
        assert_eq!(filled_mask, [true, true, true, false]);

        // px 0 & 1 retained scene 1's values (not overwritten by scene 2).
        assert!(canvas[0].is_nan());
        assert_eq!(canvas[n_px], 10.0);
        assert_eq!(canvas[2 * n_px], 30.0);

        assert!(canvas[1].is_nan());
        assert_eq!(canvas[n_px + 1], 20.0);
        assert!(canvas[2 * n_px + 1].is_nan());

        // px 2 came from scene 2.
        assert_eq!(canvas[2], 102.0);
        assert_eq!(canvas[n_px + 2], 202.0);
        assert_eq!(canvas[2 * n_px + 2], 302.0);

        // px 3 remains all-NaN.
        assert!(canvas[3].is_nan());
        assert!(canvas[n_px + 3].is_nan());
        assert!(canvas[2 * n_px + 3].is_nan());
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    fn make_3band_nodata_u8_cog(
        tile: TileCoord,
        dim: u32,
        nodata: &str,
        pixel_fn: impl Fn(u32, u32) -> [u8; 3],
    ) -> Vec<u8> {
        let (min_x, min_y, max_x, max_y) = tile_bounds_3857(tile);
        let spec = GeoTiffSpec {
            width: dim,
            height: dim,
            bands: 3,
            sample: GeoTiffSample::U8,
            sample_format_tag: false,
            layout: GeoTiffLayout::Chunky,
            photometric: GeoTiffPhotometric::Rgb,
            extra_samples: &[],
            nodata: Some(nodata),
            bbox: [min_x, min_y, max_x, max_y],
            epsg: 3857,
        };
        write_geotiff(&spec, |buf| {
            for y in 0..dim {
                for x in 0..dim {
                    buf.extend_from_slice(&pixel_fn(x, y));
                }
            }
        })
        .to_vec()
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    fn make_3band_nodata_i16_cog(
        tile: TileCoord,
        dim: u32,
        nodata: &str,
        pixel_fn: impl Fn(u32, u32) -> [i16; 3],
    ) -> Vec<u8> {
        let (min_x, min_y, max_x, max_y) = tile_bounds_3857(tile);
        let spec = GeoTiffSpec {
            width: dim,
            height: dim,
            bands: 3,
            sample: GeoTiffSample::I16,
            sample_format_tag: true,
            layout: GeoTiffLayout::Planar,
            photometric: GeoTiffPhotometric::Rgb,
            extra_samples: &[],
            nodata: Some(nodata),
            bbox: [min_x, min_y, max_x, max_y],
            epsg: 3857,
        };
        write_geotiff(&spec, |buf| {
            for b in 0..3 {
                for y in 0..dim {
                    for x in 0..dim {
                        buf.extend_from_slice(&pixel_fn(x, y)[b].to_le_bytes());
                    }
                }
            }
        })
        .to_vec()
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[tokio::test]
    async fn mosaic_npy_single_band_nodata_matches_cog_for_u8_and_i16() {
        use crate::mosaic::render_ops::{
            MosaicTileRenderOpts, MosaicTileSpec, render_mosaic_scenes_styled,
        };
        use cogzilla_kernel::pixel_selection::Selection;

        let tile = TileCoord { z: 9, x: 270, y: 173 };
        let dim = 256u32;
        let n_px = (dim * dim) as usize;

        // 53 pixels with only band 0 == 7, 10 pixels with all 3 bands == 7, rest != 7.
        let u8_cog = make_3band_nodata_u8_cog(tile, dim, "7", |x, y| {
            let idx = y * dim + x;
            if idx < 10 {
                [7, 7, 7]
            } else if idx < 63 {
                [7, 50, 100]
            } else {
                [20, 40, 60]
            }
        });
        let i16_cog = make_3band_nodata_i16_cog(tile, dim, "7", |x, y| {
            let idx = y * dim + x;
            if idx < 10 {
                [7, 7, 7]
            } else if idx < 63 {
                [7, -50, 100]
            } else {
                [20, 40, 60]
            }
        });

        let store = MemoryByteStore::new();
        store.insert("mem://u8_nd7.tif", u8_cog);
        store.insert("mem://i16_nd7.tif", i16_cog);
        let ctx = TilerContext::new(store, 16 * 1024 * 1024);

        let expected_valid = n_px - 10;
        for uri in ["mem://u8_nd7.tif", "mem://i16_nd7.tif"] {
            let cog = ctx.open_cog(uri).await.unwrap();
            let req = TileRequest {
                tile,
                tile_size: dim,
                bands: BandRequest::Rgb {
                    bands_1based: [1, 2, 3],
                    rescale_min: [0.0; 3],
                    rescale_max: [255.0; 3],
                },
                resample: ResampleMode::Nearest,
                format: OutputFormat::Npy,
                unscale: false,
            };

            // 1. Direct /cog tile .npy
            let cog_npy = ctx
                .render_tile_with_ortho(&cog, &req, &crate::ortho::OrthoOptions::default())
                .await
                .unwrap();
            let cog_vals = decode_npy_f32_planes(&cog_npy);
            let cog_valid = cog_vals[3 * n_px..4 * n_px]
                .iter()
                .filter(|&&m| m > 0.0)
                .count();
            assert_eq!(cog_valid, expected_valid, "{uri}: /cog valid pixel count");

            // 2. Mosaic styled .npy path (used by /mosaicjson/tiles/...npy and /mosaic/{name}/tiles/...npy)
            let scenes = vec![vec![uri.to_string()]];
            let mut failed = Vec::new();
            let style = RenderStyle::from(&req.bands);
            let opts = MosaicTileRenderOpts {
                pixel_selection: Selection::First,
                nodata: None,
                buffer: 0.0,
                unscale: false,
                return_mask: true,
                bidx_empty: true,
                has_expr: false,
                has_algorithm: false,
                has_custom_colormap: false,
                colormap_explicit: false,
                color_formula: None,
                quality_expr: None,
            };
            let treq = MosaicTileSpec {
                tile,
                tile_size: dim,
                style,
                resample: ResampleMode::Nearest,
                format: OutputFormat::Npy,
                unscale: false,
            };
            let mosaic_npy = render_mosaic_scenes_styled(
                &ctx,
                &scenes,
                treq,
                &opts,
                false,
                true,
                &mut failed,
                |_, _| {},
                |_, _| Ok(None),
                |_| ResampleMode::Nearest,
                |_, _, _, _| unreachable!("npy does not paint RGBA"),
            )
            .await
            .unwrap();
            let mosaic_vals = decode_npy_f32_planes(&mosaic_npy);
            let mosaic_valid = mosaic_vals[3 * n_px..4 * n_px]
                .iter()
                .filter(|&&m| m > 0.0)
                .count();
            assert_eq!(
                mosaic_valid, cog_valid,
                "{uri}: mosaic styled .npy valid pixel count must match /cog .npy"
            );

            // 3. Multi-scene engine .npy path (render_mosaic_impl -> composite_float_first)
            let two_scenes = vec![vec![uri.to_string()], vec![uri.to_string()]];
            let multi_npy = ctx.render_mosaic_scenes(&two_scenes, &req).await.unwrap();
            let multi_vals = decode_npy_f32_planes(&multi_npy);
            let multi_valid = multi_vals[3 * n_px..4 * n_px]
                .iter()
                .filter(|&&m| m > 0.0)
                .count();
            assert_eq!(
                multi_valid, cog_valid,
                "{uri}: multi-scene mosaic .npy valid pixel count must match /cog .npy"
            );
        }
    }
}
