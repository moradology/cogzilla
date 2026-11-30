//! Multi-scene mosaic & catalog tile rendering on [`TilerContext<S>`] with `MOSAIC_SCENES_AHEAD`
//! read-ahead and early-exit pixel coverage.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use bytes::Bytes;
use cogzilla_catalog::{CatalogError, SceneCatalog};
use cogzilla_io::OpenedCog;
use cogzilla_kernel::{ColormapName, OutputFormat, ResampleMode, empty_tile_bytes, encode_rgba_tile};
use cogzilla_proj::{CrsModel, tile_bounds_3857};
use futures_util::future::try_join_all;
use futures_util::stream::{FuturesOrdered, StreamExt};

use crate::block_store::CogBlockStore;
use crate::cog::{
    BandRequest, TileRequest, TilerContext, draws_one_grey_band, format_float_tile,
};
use crate::error::{TilerError, asset_fetch_error};
use crate::multi_cog::validate_multi_cog_grid;

/// Maximum scenes read ahead in parallel during front-to-back mosaic compositing.
pub const MOSAIC_SCENES_AHEAD: usize = 8;

/// Maximum bands of one raster [`TilerContext::raster_planes`] reads for one tile.
pub const MAX_PLANES_PER_RASTER: usize = 32;

pub(crate) fn catalog_err_to_tiler(err: CatalogError) -> TilerError {
    match err {
        CatalogError::Io(e) => TilerError::Io(e),
        CatalogError::NotFound(msg) => TilerError::NotFound(msg),
        CatalogError::BadRequest(msg)
        | CatalogError::InvalidJson(msg)
        | CatalogError::InvalidCql2(msg) => TilerError::BadRequest(msg),
        CatalogError::Parquet(e) => TilerError::BadRequest(e.to_string()),
        CatalogError::Codec(e) => TilerError::BadRequest(e.to_string()),
    }
}

#[cfg(not(target_arch = "wasm32"))]
type SceneRead<'a> =
    Pin<Box<dyn Future<Output = Result<Bytes, SceneFailure>> + Send + 'a>>;
#[cfg(target_arch = "wasm32")]
type SceneRead<'a> = Pin<Box<dyn Future<Output = Result<Bytes, SceneFailure>> + 'a>>;

struct ScenesInOrder<'a, S: CogBlockStore> {
    ctx: &'a TilerContext<S>,
    scenes: &'a [Vec<String>],
    base: &'a TileRequest,
    unscale: bool,
    next: usize,
    window: usize,
    reading: FuturesOrdered<SceneRead<'a>>,
}

enum SceneFailure {
    Unopened(TilerError),
    Unread(TilerError),
}

fn refused(e: &TilerError) -> bool {
    e.is_fatal()
}

impl SceneFailure {
    fn into_error(self) -> TilerError {
        match self {
            Self::Unopened(e) | Self::Unread(e) => e,
        }
    }
}

impl<'a, S: CogBlockStore> ScenesInOrder<'a, S> {
    async fn next(&mut self) -> Option<Result<Bytes, SceneFailure>> {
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

fn fold_scene_unscale(cog: &OpenedCog, base: &TileRequest) -> TileRequest {
    if base.unscale
        && matches!(
            base.bands,
            BandRequest::Single { .. } | BandRequest::Rgb { .. }
        )
    {
        let mut sr = base.clone();
        let adj = |b1: u16, mn: f32, mx: f32| -> (f32, f32) {
            let i = b1.saturating_sub(1) as usize;
            let sc = cog.index.scales.get(i).copied().unwrap_or(1.0);
            let off = cog.index.offsets.get(i).copied().unwrap_or(0.0);
            if ((sc - 1.0).abs() < 1e-9 && off.abs() < 1e-9) || sc.abs() < 1e-12 {
                (mn, mx)
            } else {
                ((mn - off) / sc, (mx - off) / sc)
            }
        };
        match &mut sr.bands {
            BandRequest::Single {
                band_1based,
                rescale,
                ..
            } => {
                *rescale = adj(*band_1based, rescale.0, rescale.1);
            }
            BandRequest::Rgb {
                bands_1based,
                rescale_min,
                rescale_max,
            } => {
                for k in 0..3 {
                    let (mn, mx) = adj(bands_1based[k], rescale_min[k], rescale_max[k]);
                    rescale_min[k] = mn;
                    rescale_max[k] = mx;
                }
            }
            _ => {}
        }
        sr
    } else {
        base.clone()
    }
}

impl<S: CogBlockStore> TilerContext<S> {
    /// Render a dynamic front-to-back mosaic across `urls` with early-exit pixel coverage.
    pub async fn render_mosaic_tile(
        &self,
        urls: &[String],
        req: &TileRequest,
    ) -> Result<Bytes, TilerError> {
        Ok(self.render_mosaic_tile_with_report(urls, req).await?.0)
    }

    /// Render a dynamic front-to-back mosaic across `urls`, returning `(tile_bytes, failed_assets)`.
    pub async fn render_mosaic_tile_with_report(
        &self,
        urls: &[String],
        req: &TileRequest,
    ) -> Result<(Bytes, Vec<String>), TilerError> {
        if urls.is_empty() {
            return Err(TilerError::BadRequest(
                "mosaic requires at least one ?url= parameter".into(),
            ));
        }
        const MAX_MOSAIC_SCENES_PER_TILE: usize = 64;
        let scenes: Vec<Vec<String>> = urls
            .iter()
            .take(MAX_MOSAIC_SCENES_PER_TILE)
            .map(|u| vec![u.clone()])
            .collect();
        let (bytes, failed, _) = self.render_mosaic_impl(&scenes, req, 1, true).await?;
        Ok((bytes, failed))
    }

    /// Render a dynamic front-to-back mosaic across pre-grouped multi-asset scenes.
    pub async fn render_mosaic_scenes_with_report(
        &self,
        scenes: &[Vec<String>],
        req: &TileRequest,
    ) -> Result<(Bytes, Vec<String>), TilerError> {
        if scenes.is_empty() {
            return Err(TilerError::BadRequest(
                "mosaic requires at least one scene".into(),
            ));
        }
        const MAX_MOSAIC_SCENES_PER_TILE: usize = 64;
        let scenes = &scenes[..scenes.len().min(MAX_MOSAIC_SCENES_PER_TILE)];
        let (bytes, failed, _) = self.render_mosaic_impl(scenes, req, 1, true).await?;
        Ok((bytes, failed))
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
        base: &TileRequest,
        unscale: bool,
    ) -> Result<Bytes, SceneFailure> {
        let cogs = self
            .open_scene(scene)
            .await
            .map_err(SceneFailure::Unopened)?;
        let scene_req = if unscale && cogs.len() == 1 {
            fold_scene_unscale(&cogs[0], base)
        } else {
            base.clone()
        };
        self.render_multi_cog_tile(&cogs, &scene_req)
            .await
            .map_err(SceneFailure::Unread)
    }

    fn mosaic_scenes_in_order<'a>(
        &'a self,
        scenes: &'a [Vec<String>],
        base: &'a TileRequest,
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
    #[allow(clippy::too_many_arguments)]
    pub async fn raster_planes(
        &self,
        uri: &str,
        bands_1based: &[u16],
        req: &TileRequest,
        resampling: ResampleMode,
        reproject: ResampleMode,
        _nodata: Option<f32>,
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
            let values = self.render_tile(&cog, &one).await?;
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
        mut each: impl FnMut(&[u8]),
    ) -> Result<(), TilerError> {
        if scenes.is_empty() || scenes.iter().any(|s| s.is_empty()) {
            return Err(TilerError::BadRequest(
                "mosaic requires at least one asset per scene".into(),
            ));
        }
        let len = value_bands(&req.bands) * (req.tile_size as usize).pow(2) * 4;
        let mut scene_req = req.clone();
        scene_req.format = OutputFormat::RawF32;
        let mut reading =
            self.mosaic_scenes_in_order(scenes, &scene_req, false, MOSAIC_SCENES_AHEAD);
        let nothing = |scene: &[u8]| {
            scene
                .chunks_exact(4)
                .all(|v| f32::from_le_bytes([v[0], v[1], v[2], v[3]]).is_nan())
        };
        while let Some(scene) = reading.next().await {
            let scene = scene.map_err(SceneFailure::into_error)?;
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
        Ok(self.render_mosaic_impl(scenes, req, 1, true).await?.0)
    }

    /// Render a front-to-back mosaic across `scenes` and return the exact [`crate::plan::RenderPath`] executed.
    pub(crate) async fn render_mosaic_scenes_with_path(
        &self,
        scenes: &[Vec<String>],
        req: &TileRequest,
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
        Ok(self.render_mosaic_impl(scenes, req, ahead, false).await?.0)
    }

    async fn render_mosaic_impl(
        &self,
        scenes: &[Vec<String>],
        req: &TileRequest,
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
        let f32_bands: usize = req.bands.output_bands();

        // 1-scene fast path: zero-decode JPEG/WebP passthrough & 8-bit indexed PLTE PNG.
        if scenes.len() == 1 && scenes[0].len() == 1 {
            let cog = self.open_cog(&scenes[0][0]).await.map_err(|e| match e {
                TilerError::Io(io) => asset_fetch_error(&scenes[0][0], io),
                other => other,
            })?;
            let scene_req = fold_scene_unscale(&cog, req);
            let (bytes, path) = self
                .render_tile_with_ortho_and_path(
                    &cog,
                    &scene_req,
                    &crate::ortho::OrthoOptions::default(),
                )
                .await?;
            return Ok((bytes, Vec::new(), path));
        }

        // Exact f64 mosaic path (`RawF64` / `NpyF64`).
        if matches!(req.format, OutputFormat::RawF64 | OutputFormat::NpyF64) {
            let mut canvas = vec![f64::NAN; f32_bands * total_pixels];
            let mut filled = 0usize;
            let mut scene_req = req.clone();
            scene_req.format = OutputFormat::RawF64;

            let mut opened_any = false;
            let mut last_open_err: Option<TilerError> = None;
            let mut failed_assets: Vec<String> = Vec::new();
            let mut scene_i = 0usize;
            let mut reading = self.mosaic_scenes_in_order(scenes, &scene_req, false, ahead);
            while filled < total_pixels {
                let scene_urls = &scenes[scene_i.min(scenes.len() - 1)];
                scene_i += 1;
                let Some(src) = reading.next().await else {
                    break;
                };
                let src = match src {
                    Ok(src) => {
                        opened_any = true;
                        src
                    }
                    Err(SceneFailure::Unopened(e)) if skip_unopened && !refused(&e) => {
                        failed_assets
                            .extend(scene_urls.iter().map(|u| cogzilla_io::redact_http_url(u)));
                        last_open_err = Some(e);
                        continue;
                    }
                    Err(SceneFailure::Unread(TilerError::Io(e)))
                        if skip_unopened && !e.is_fatal() =>
                    {
                        failed_assets
                            .extend(scene_urls.iter().map(|u| cogzilla_io::redact_http_url(u)));
                        last_open_err = Some(asset_fetch_error(&scene_urls[0], e));
                        continue;
                    }
                    Err(failure) => return Err(failure.into_error()),
                };
                if src.len() != f32_bands * total_pixels * 8 {
                    continue;
                }
                for i in 0..total_pixels {
                    if !canvas[i].is_nan() {
                        continue;
                    }
                    let mut any_valid = false;
                    for b in 0..f32_bands {
                        let byte_off = (b * total_pixels + i) * 8;
                        let v =
                            f64::from_le_bytes(src[byte_off..byte_off + 8].try_into().unwrap());
                        if !v.is_nan() {
                            any_valid = true;
                            break;
                        }
                    }
                    if any_valid {
                        for b in 0..f32_bands {
                            let byte_off = (b * total_pixels + i) * 8;
                            canvas[b * total_pixels + i] = f64::from_le_bytes(
                                src[byte_off..byte_off + 8].try_into().unwrap(),
                            );
                        }
                        filled += 1;
                    }
                }
            }

            if filled == 0
                && !opened_any
                && let Some(err) = last_open_err
            {
                return Err(err);
            }
            if req.format == OutputFormat::NpyF64 {
                let ts = req.tile_size as usize;
                return Ok((
                    cogzilla_kernel::encode_npy_typed_f64(
                        &canvas,
                        f32_bands,
                        ts,
                        ts,
                        cogzilla_raster::SampleType::Float64,
                        None,
                        true,
                    ),
                    failed_assets,
                    RenderPath::FusedCpu,
                ));
            }
            let mut out = bytes::BytesMut::with_capacity(f32_bands * total_pixels * 8);
            for v in canvas {
                out.extend_from_slice(&v.to_le_bytes());
            }
            return Ok((out.freeze(), failed_assets, RenderPath::FusedCpu));
        }

        // RawF32 / Npy mosaic path.
        if matches!(req.format, OutputFormat::RawF32 | OutputFormat::Npy) {
            let mut canvas = vec![f32::NAN; f32_bands * total_pixels];
            let mut filled = 0usize;
            let mut scene_req = req.clone();
            scene_req.format = OutputFormat::RawF32;
            let empty_f32_sentinel =
                empty_tile_bytes(req.tile_size, OutputFormat::RawF32, f32_bands);

            let mut opened_any = false;
            let mut last_open_err: Option<TilerError> = None;
            let mut failed_assets: Vec<String> = Vec::new();
            let mut scene_i = 0usize;
            let mut reading = self.mosaic_scenes_in_order(scenes, &scene_req, false, ahead);
            while filled < total_pixels {
                let scene_urls = &scenes[scene_i.min(scenes.len() - 1)];
                scene_i += 1;
                let Some(src) = reading.next().await else {
                    break;
                };
                let src = match src {
                    Ok(src) => {
                        opened_any = true;
                        src
                    }
                    Err(SceneFailure::Unopened(e)) if skip_unopened && !refused(&e) => {
                        failed_assets
                            .extend(scene_urls.iter().map(|u| cogzilla_io::redact_http_url(u)));
                        last_open_err = Some(e);
                        continue;
                    }
                    Err(SceneFailure::Unread(TilerError::Io(e)))
                        if skip_unopened && !e.is_fatal() =>
                    {
                        failed_assets
                            .extend(scene_urls.iter().map(|u| cogzilla_io::redact_http_url(u)));
                        last_open_err = Some(asset_fetch_error(&scene_urls[0], e));
                        continue;
                    }
                    Err(failure) => return Err(failure.into_error()),
                };
                if src.len() != f32_bands * total_pixels * 4
                    || src.as_ptr() == empty_f32_sentinel.as_ptr()
                {
                    continue;
                }
                for i in 0..total_pixels {
                    if !canvas[i].is_nan() {
                        continue;
                    }
                    let mut all_valid = true;
                    for b in 0..f32_bands {
                        let byte_off = (b * total_pixels + i) * 4;
                        let v = f32::from_le_bytes([
                            src[byte_off],
                            src[byte_off + 1],
                            src[byte_off + 2],
                            src[byte_off + 3],
                        ]);
                        if v.is_nan() {
                            all_valid = false;
                            break;
                        }
                    }
                    if all_valid {
                        for b in 0..f32_bands {
                            let byte_off = (b * total_pixels + i) * 4;
                            canvas[b * total_pixels + i] = f32::from_le_bytes([
                                src[byte_off],
                                src[byte_off + 1],
                                src[byte_off + 2],
                                src[byte_off + 3],
                            ]);
                        }
                        filled += 1;
                    }
                }
            }

            if filled == 0 {
                if !opened_any
                    && let Some(err) = last_open_err
                {
                    return Err(err);
                }
                let raw = empty_tile_bytes(req.tile_size, OutputFormat::RawF32, f32_bands);
                return Ok((
                    format_float_tile(raw, f32_bands, req.tile_size, req.format),
                    failed_assets,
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
                failed_assets,
                RenderPath::FusedCpu,
            ));
        }

        // Standard RGBA compositing path.
        let mut canvas = vec![0u8; total_pixels * 4];
        let mut filled = 0usize;

        let mut base_scene_req = req.clone();
        base_scene_req.format = OutputFormat::RawRgba;
        let empty_rgba_sentinel = empty_tile_bytes(req.tile_size, OutputFormat::RawRgba, 1);

        let mut opened_any = false;
        let mut last_open_err: Option<TilerError> = None;
        let mut failed_assets: Vec<String> = Vec::new();
        let mut scene_i = 0usize;
        let mut reading = self.mosaic_scenes_in_order(scenes, &base_scene_req, req.unscale, ahead);
        while filled < total_pixels {
            let scene_urls = &scenes[scene_i.min(scenes.len() - 1)];
            scene_i += 1;
            let Some(src) = reading.next().await else {
                break;
            };
            let src = match src {
                Ok(src) => {
                    opened_any = true;
                    src
                }
                Err(SceneFailure::Unopened(e)) if skip_unopened && !refused(&e) => {
                    failed_assets
                        .extend(scene_urls.iter().map(|u| cogzilla_io::redact_http_url(u)));
                    last_open_err = Some(e);
                    continue;
                }
                Err(SceneFailure::Unread(TilerError::Io(e)))
                    if skip_unopened && !e.is_fatal() =>
                {
                    failed_assets
                        .extend(scene_urls.iter().map(|u| cogzilla_io::redact_http_url(u)));
                    last_open_err = Some(asset_fetch_error(&scene_urls[0], e));
                    continue;
                }
                Err(failure) => return Err(failure.into_error()),
            };
            if src.len() != total_pixels * 4 || src.as_ptr() == empty_rgba_sentinel.as_ptr() {
                continue;
            }
            for i in 0..total_pixels {
                let off = i * 4;
                if canvas[off + 3] == 0 && src[off + 3] > 0 {
                    canvas[off] = src[off];
                    canvas[off + 1] = src[off + 1];
                    canvas[off + 2] = src[off + 2];
                    canvas[off + 3] = src[off + 3];
                    if src[off + 3] == 255 {
                        filled += 1;
                    }
                }
            }
        }

        if filled == 0 && canvas.chunks_exact(4).all(|p| p[3] == 0) {
            if !opened_any
                && let Some(err) = last_open_err
            {
                return Err(err);
            }
            return Ok((
                empty_tile_bytes(req.tile_size, req.format, f32_bands),
                failed_assets,
                RenderPath::FusedCpu,
            ));
        }
        let opaque = filled == total_pixels;
        let bytes = if draws_one_grey_band(&req.bands)
            && canvas
                .chunks_exact(4)
                .all(|p| p[3] == 0 || (p[0] == p[1] && p[1] == p[2]))
        {
            cogzilla_kernel::encode_grey_rgba_tile(&canvas, req.tile_size, opaque, req.format)
        } else {
            encode_rgba_tile(&canvas, req.tile_size, opaque, req.format)
        };
        Ok((bytes, failed_assets, RenderPath::FusedCpu))
    }

    /// Query a pluggable [`SceneCatalog`] for the requested tile's EPSG:3857 bounding box
    /// and render an early-exit mosaic across the intersecting scenes.
    pub async fn render_catalog_mosaic_tile(
        &self,
        catalog: &dyn SceneCatalog,
        req: &TileRequest,
    ) -> Result<Bytes, TilerError> {
        let (min_x, min_y, max_x, max_y) = tile_bounds_3857(req.tile);
        let grid =
            cogzilla_raster::coverage::SampleGrid::for_image(req.tile_size, req.tile_size, true);
        let urls = catalog
            .query_bbox_3857_async(min_x, min_y, max_x, max_y, grid)
            .await
            .map_err(catalog_err_to_tiler)?;
        if urls.is_empty() {
            self.stats
                .empty_short_circuits
                .fetch_add(1, Ordering::Relaxed);
            let f32_bands = value_bands(&req.bands);
            if matches!(
                req.format,
                OutputFormat::Npy | OutputFormat::RawF64 | OutputFormat::NpyF64
            ) {
                let raw = empty_tile_bytes(req.tile_size, OutputFormat::RawF32, f32_bands);
                return Ok(format_float_tile(raw, f32_bands, req.tile_size, req.format));
            }
            return Ok(empty_tile_bytes(req.tile_size, req.format, f32_bands));
        }
        self.render_mosaic_tile(&urls, req).await
    }
}
