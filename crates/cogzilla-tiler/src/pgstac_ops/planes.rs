//! Plane-based mosaic reading, compositing, and picture rendering for pgSTAC routes.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use bytes::Bytes;
use cogzilla_kernel::pixel_selection::{Fold, Sample, Selected, Selection};
use cogzilla_kernel::point_expr::Program;
use cogzilla_kernel::{ColorFormula, ColormapName, OutputFormat, ResampleMode};
use cogzilla_proj::{CrsModel, tile_bounds_3857};
use cogzilla_raster::SampleType;
use cogzilla_zonal::PolygonMask;

use crate::block_store::CogBlockStore;
use crate::cog::{TileRequest, TilerContext};
use crate::error::TilerError;
use crate::array_type::{DtypeRule, default_rescale_for_dtype};
use crate::mosaic::fold::{
    FoldStep, OpenFold, initial_mosaic_ahead, ramp_mosaic_ahead,
};
use crate::mosaic::loader::{OrderedLoads, headers::MosaicHeaders};
use crate::mosaic::{FoldGpuExt as _, MOSAIC_SCENES_AHEAD, wanted_bands};

use super::encoding::{
    MosaicColormap, encode_picture, npy_array, paint_bands, png_of_16_bits, rescale_byte,
};
use super::warp_io::{
    PlaneFloat, ResampledPlanesParams, WarpNearestParams, resampled_planes_typed,
    warp_nearest_typed,
};
use super::warp_math::{
    AssetSpec, MAX_PART_SIDE, PartSize, WarpPath, engine_gathers_too_little,
    fold_within_limits_with_score_bands, part_dims, resize_nearest, warped_resolution,
};

/// The most values, bands times pixels, one item's assets may be read into for an image.
pub const MAX_PLANE_VALUES: usize = 64 * 1024 * 1024;

/// The most bands the assets of one item may stack up to on a tile.
pub const MAX_BANDS_PER_ITEM: usize = 32;

/// A polygon an image is cut to, and which of the picture's pixels are inside it once computed.
pub type PartMask = (Arc<PolygonMask>, tokio::sync::OnceCell<Vec<bool>>);

/// Burn callback turning a WGS84 [`PolygonMask`] into a boolean inside-mask on an output grid.
pub type BurnMaskFn = fn(&PolygonMask, [f64; 4], (usize, usize), bool) -> Result<Vec<bool>, TilerError>;

/// What a mosaic of planes is read over.
#[derive(Debug)]
pub enum Window {
    Tile(TileRequest),
    Part {
        bbox: [f64; 4],
        mercator: bool,
        width: u32,
        height: u32,
        size: PartSize,
        mask: Option<PartMask>,
        burn_mask: BurnMaskFn,
        unscale: bool,
    },
}

/// A tile made from planes: what to read of each item and what to make of it.
#[derive(Debug)]
pub struct PlanesTile {
    pub assets: Vec<AssetSpec>,
    pub as_band: bool,
    pub expression: Option<String>,
    pub selection: Selection,
    pub quality_expr: Option<String>,
    pub resampling: ResampleMode,
    pub reproject: ResampleMode,
    pub window: Window,
    pub nodata: Option<f64>,
    pub array: bool,
    pub pool: bool,
    pub index: bool,
}

/// The bands one item brings to a tile.
#[derive(Debug)]
pub struct ItemBands<T = f32> {
    pub bands: Vec<Vec<T>>,
    pub(crate) score_bands: Option<Vec<Vec<T>>>,
    pub stacked: usize,
    pub integer: bool,
    pub sample_type: SampleType,
    pub widest: SampleType,
    pub(crate) dtype_rule: DtypeRule,
    pub(crate) source_nodata: Option<f64>,
}

/// What one asset brings: its planes, its sample type, and whether they are its own numbers.
pub type AssetRead<T = f32> = (Vec<Vec<T>>, SampleType, bool);

/// A read under way.
pub type Reading<'a, T> = Pin<Box<dyn Future<Output = Result<T, TilerError>> + Send + 'a>>;

/// How the bands a mosaic of planes leaves are to be shown.
#[derive(Debug)]
pub struct Look<'a> {
    pub rescale: &'a [(f32, f32)],
    pub colormap: ColormapName,
    pub custom: Option<&'a MosaicColormap>,
    pub formula: Option<&'a ColorFormula>,
    pub asked: Option<(OutputFormat, &'static str)>,
    pub jpeg_quality: u8,
    pub return_mask: bool,
    pub mapped: bool,
}

/// Parameters for [`Window::read`].
#[derive(Debug)]
pub struct WindowReadParams<'a> {
    pub href: &'a str,
    pub bands_1based: &'a [u16],
    pub resampling: ResampleMode,
    pub reproject: ResampleMode,
    pub max_values: usize,
    pub pool: bool,
    pub nodata: Option<f64>,
}

impl Window {
    pub fn dims(&self) -> (u32, u32) {
        match self {
            Window::Tile(request) => (request.tile_size, request.tile_size),
            Window::Part { width, height, .. } => (*width, *height),
        }
    }

    pub fn pixels(&self) -> usize {
        match self {
            Window::Tile(request) => (request.tile_size as usize).pow(2),
            Window::Part { width, height, .. } => *width as usize * *height as usize,
        }
    }

    pub fn unscale(&self) -> bool {
        match self {
            Window::Tile(request) => request.unscale,
            Window::Part { unscale, .. } => *unscale,
        }
    }

    async fn read_typed<T: PlaneFloat, S: CogBlockStore>(
        &self,
        tiler: &TilerContext<S>,
        p: &WindowReadParams<'_>,
        headers: &MosaicHeaders,
    ) -> Result<(Vec<Vec<T>>, SampleType, Option<f64>), TilerError> {
        let WindowReadParams {
            href, bands_1based, resampling, reproject, max_values, pool, nodata,
        } = *p;
        let cog = headers.open(tiler, href, nodata).await?;
        let source_nodata = cog.index.nodata_f64.or_else(|| cog.index.nodata.map(f64::from));
        let full = cog.index.full_res();
        let sample_type = full.sample_type;
        let (bbox, mercator, width, height, size, mask, burn_mask, unscale) = match self {
            Window::Tile(request) => {
                let crs = tiler.get_or_build_crs(&cog)?;
                let resample = if matches!(crs, CrsModel::Epsg3857) { resampling } else { reproject };
                let wanted = wanted_bands(full.samples_per_pixel, full.extra_samples.len(), bands_1based)?;
                let (w, s, e, n) = tile_bounds_3857(request.tile);
                let side = request.tile_size as usize;
                let Some(res) = warped_resolution(&crs, &cog, true).filter(|_| resample == ResampleMode::Nearest) else {
                    if T::USE_RASTER_PLANES_FAST_PATH
                        && nodata.is_none()
                        && matches!(request.tile_size, 256 | 512)
                        && !engine_gathers_too_little(&crs, &cog, resample, request.tile.z)
                    {
                        let (planes, sample_type) = tiler.raster_planes(href, bands_1based, request, resampling, reproject, nodata).await?;
                        return Ok((T::in_raster_type(T::from_f32_planes(planes), sample_type, request.unscale), sample_type, source_nodata));
                    }
                    if wanted.len() * side * side > max_values {
                        return Err(TilerError::BadRequest(format!(
                            "{} bands of an asset are too many to hold for a tile; choose fewer with `bidx`",
                            wanted.len()
                        )));
                    }
                    let planes = match resampled_planes_typed::<T, S>(
                        tiler,
                        &ResampledPlanesParams {
                            cog: &cog,
                            bounds: [w, s, e, n],
                            mercator: true,
                            size: (side, side),
                            bands: &wanted,
                            shape: None,
                            resample,
                            unscale: request.unscale,
                            nodata,
                        },
                    )
                    .await
                    {
                        Ok(planes) => planes,
                        Err(TilerError::NotFound(_)) => vec![vec![T::NAN; side * side]; wanted.len()],
                        Err(e) => return Err(e),
                    };
                    return Ok((T::in_raster_type(planes, full.sample_type, request.unscale), full.sample_type, source_nodata));
                };
                if wanted.len() * side * side > max_values {
                    return Err(TilerError::BadRequest(format!(
                        "{} bands of an asset are too many to hold for a tile; choose fewer with `bidx`",
                        wanted.len()
                    )));
                }
                let own = |span: f64| ((span / res).round() as u64).max(1);
                let read = warp_nearest_typed::<T, S>(
                    tiler,
                    &WarpNearestParams {
                        cog: &cog,
                        crs: &crs,
                        bounds: [w, s, e, n],
                        mercator: true,
                        size: (side, side),
                        native: (own(e - w), own(n - s)),
                        path: WarpPath::Direct,
                        unscale: request.unscale,
                        pool,
                        only: &wanted,
                        every_pixel: true,
                        nodata,
                    },
                )
                .await?;
                let mut planes = Vec::with_capacity(wanted.len());
                for band in &wanted {
                    planes.push(read.get(usize::from(*band) - 1).cloned().ok_or_else(|| {
                        TilerError::BadRequest("unexpected number of planes from the reader".into())
                    })?);
                }
                return Ok((planes, full.sample_type, source_nodata));
            }
            Window::Part { bbox, mercator, width, height, size, mask, burn_mask, unscale } => {
                (*bbox, *mercator, *width, *height, *size, mask, *burn_mask, *unscale)
            }
        };
        let wanted = wanted_bands(full.samples_per_pixel, full.extra_samples.len(), bands_1based)?;
        let pixels = self.pixels();
        if wanted.len() * pixels > max_values {
            return Err(TilerError::BadRequest(format!(
                "{} bands of an asset at {width}x{height} pixels are too many to hold; pass max_size, or width and height",
                wanted.len()
            )));
        }
        let resample = match tiler.get_or_build_crs(&cog)? {
            CrsModel::Geographic if !mercator => resampling,
            CrsModel::Epsg3857 if mercator => resampling,
            _ => reproject,
        };
        let lines_or_points = mask.as_ref().is_some_and(|(m, _)| !m.lines.is_empty() || !m.points.is_empty());
        if resample == ResampleMode::Nearest || mercator || lines_or_points {
            let out = (width as usize, height as usize);
            let mut planes: Vec<Vec<T>> = if resample != ResampleMode::Nearest {
                match resampled_planes_typed::<T, S>(
                    tiler,
                    &ResampledPlanesParams {
                        cog: &cog,
                        bounds: bbox,
                        mercator,
                        size: out,
                        bands: &wanted,
                        shape: None,
                        resample,
                        unscale,
                        nodata,
                    },
                )
                .await
                {
                    Ok(planes) => T::in_raster_type(planes, sample_type, unscale),
                    Err(TilerError::NotFound(_)) => vec![vec![T::NAN; out.0 * out.1]; wanted.len()],
                    Err(e) => return Err(e),
                }
            } else {
                let crs = tiler.get_or_build_crs(&cog)?;
                let res = warped_resolution(&crs, &cog, mercator)
                    .ok_or_else(|| TilerError::BadRequest("cannot place an asset in WGS84".into()))?;
                let native = part_dims(PartSize::Query { max_size: None, width: None, height: None }, bbox, res);
                let (w, h) = part_dims(size, bbox, res);
                let all = usize::from(full.samples_per_pixel);
                let own = if w > u64::from(MAX_PART_SIDE) || h > u64::from(MAX_PART_SIDE) || all as u64 * w * h > max_values as u64 {
                    (width as usize, height as usize)
                } else {
                    (w as usize, h as usize)
                };
                if all * own.0 * own.1 > max_values {
                    return Err(TilerError::BadRequest(format!(
                        "{all} bands of an asset at {}x{} pixels are too many to hold; pass max_size, or width and height",
                        own.0, own.1
                    )));
                }
                let read = match warp_nearest_typed::<T, S>(
                    tiler,
                    &WarpNearestParams {
                        cog: &cog,
                        crs: &crs,
                        bounds: bbox,
                        mercator,
                        size: own,
                        native,
                        path: WarpPath::Direct,
                        unscale,
                        pool: true,
                        only: &[],
                        every_pixel: true,
                        nodata,
                    },
                )
                .await
                {
                    Ok(read) => read,
                    Err(TilerError::NotFound(_)) => vec![vec![T::NAN; own.0 * own.1]; all],
                    Err(e) => return Err(e),
                };
                let mut planes: Vec<Vec<T>> = Vec::with_capacity(wanted.len());
                for band in &wanted {
                    let plane = read.get(usize::from(*band) - 1).cloned().ok_or_else(|| {
                        TilerError::BadRequest("unexpected number of planes from the reader".into())
                    })?;
                    planes.push(resize_nearest(plane, own, out));
                }
                planes
            };
            if let Some((mask, inside)) = mask {
                let inside = inside
                    .get_or_try_init(|| async {
                        let mask = mask.clone();
                        tiler
                            .store
                            .run_heavy_cpu(move || burn_mask(&mask, bbox, out, mercator))
                            .await?
                    })
                    .await?;
                for plane in &mut planes {
                    for (v, inside) in plane.iter_mut().zip(inside) {
                        if !inside {
                            *v = T::NAN;
                        }
                    }
                }
            }
            return Ok((planes, sample_type, source_nodata));
        }
        let shape = mask.as_ref().map(|(mask, _)| mask.as_ref());
        let planes = resampled_planes_typed::<T, S>(
            tiler,
            &ResampledPlanesParams {
                cog: &cog,
                bounds: bbox,
                mercator: false,
                size: (width as usize, height as usize),
                bands: &wanted,
                shape,
                resample,
                unscale,
                nodata,
            },
        )
        .await?;
        Ok((T::in_raster_type(planes, sample_type, unscale), sample_type, source_nodata))
    }

    /// Bands of one raster over the window, each a plane of `f32` on the window's grid.
    pub async fn read<S: CogBlockStore>(
        &self,
        tiler: &TilerContext<S>,
        p: &WindowReadParams<'_>,
    ) -> Result<(Vec<Vec<f32>>, SampleType), TilerError> {
        self.read_typed::<f32, S>(tiler, p, &MosaicHeaders::default()).await.map(|(p, st, _)| (p, st))
    }

    /// `f64` twin of [`Self::read`], preserving full precision for wide rasters.
    pub async fn read_f64<S: CogBlockStore>(
        &self,
        tiler: &TilerContext<S>,
        p: &WindowReadParams<'_>,
    ) -> Result<(Vec<Vec<f64>>, SampleType), TilerError> {
        self.read_typed::<f64, S>(tiler, p, &MosaicHeaders::default()).await.map(|(p, st, _)| (p, st))
    }
}

impl PlanesTile {
    async fn asset_typed<T: PlaneFloat, S: CogBlockStore>(
        &self,
        tiler: &TilerContext<S>,
        href: &str,
        spec: &AssetSpec,
        headers: &MosaicHeaders,
    ) -> Result<(AssetRead<T>, Option<f64>), TilerError> {
        let wanted: &[u16] = match (&spec.expression, &spec.indexes) {
            (None, Some(indexes)) => indexes,
            _ => &[],
        };
        let (planes, sample_type, source_nodata) = self
            .window
            .read_typed::<T, S>(
                tiler,
                &WindowReadParams {
                    href,
                    bands_1based: wanted,
                    resampling: self.resampling,
                    reproject: self.reproject,
                    max_values: MAX_PLANE_VALUES / self.assets.len().max(1),
                    pool: self.pool,
                    nodata: self.nodata,
                },
                headers,
            )
            .await?;
        let planes = match &spec.expression {
            Some(expression) => T::eval_band_math(expression, &planes)?,
            None => planes,
        };
        if self.as_band && planes.len() != 1 {
            return Err(TilerError::BadRequest("Can't use `asset_as_band` for multibands asset".into()));
        }
        Ok(((planes, sample_type, spec.expression.is_none()), source_nodata))
    }

    pub async fn asset<S: CogBlockStore>(
        &self,
        tiler: &TilerContext<S>,
        href: &str,
        spec: &AssetSpec,
    ) -> Result<AssetRead, TilerError> {
        self.asset_typed::<f32, S>(tiler, href, spec, &MosaicHeaders::default()).await.map(|(r, _)| r)
    }

    #[allow(clippy::type_complexity)]
    fn assemble_item<T>(
        &self,
        parts: Vec<(AssetRead<T>, Option<f64>)>,
        eval_math: fn(&str, &[Vec<T>]) -> Result<Vec<Vec<T>>, TilerError>,
    ) -> Result<ItemBands<T>, TilerError> {
        let sample_type = parts.first().map_or(SampleType::Uint8, |((_, st, _), _)| *st);
        let dtype_rule: DtypeRule = parts.iter().map(|((_, st, _), _)| *st).collect();
        let widest = dtype_rule.resolve().unwrap_or(sample_type);
        let source_nodata = parts.last().and_then(|(_, nd)| *nd);
        let integer = self.expression.is_none()
            && !self.window.unscale()
            && dtype_rule.is_all_integer()
            && parts.iter().all(|((_, _, own), _)| *own);
        let stacked: usize = parts.iter().map(|((planes, _, _), _)| planes.len()).sum();
        if stacked > MAX_BANDS_PER_ITEM {
            return Err(TilerError::BadRequest(format!(
                "{stacked} bands per item are too many for a tile (at most {MAX_BANDS_PER_ITEM}); choose bands with `bidx`"
            )));
        }
        let mut bands: Vec<Vec<T>> = parts.into_iter().flat_map(|((planes, _, _), _)| planes).collect();
        let score_bands = if let Some(expression) = &self.expression {
            if self.selection.accepts_quality_expr() {
                let raw = bands;
                bands = eval_math(expression, &raw)?;
                Some(raw)
            } else {
                bands = eval_math(expression, &bands)?;
                None
            }
        } else {
            None
        };
        Ok(ItemBands {
            bands,
            score_bands,
            stacked,
            integer,
            sample_type,
            widest,
            dtype_rule,
            source_nodata,
        })
    }

    async fn item_typed<T: PlaneFloat, S: CogBlockStore>(
        &self,
        tiler: &TilerContext<S>,
        hrefs: &[String],
        headers: &MosaicHeaders,
    ) -> Result<ItemBands<T>, TilerError> {
        let mut reads: Vec<Reading<'_, (AssetRead<T>, Option<f64>)>> = Vec::with_capacity(hrefs.len());
        for (href, spec) in hrefs.iter().zip(&self.assets) {
            reads.push(Box::pin(self.asset_typed::<T, S>(tiler, href, spec, headers)));
        }
        let parts = futures_util::future::try_join_all(reads).await?;
        self.assemble_item(parts, T::eval_band_math)
    }

    pub async fn item<S: CogBlockStore>(&self, tiler: &TilerContext<S>, hrefs: &[String]) -> Result<ItemBands, TilerError> {
        self.item_typed::<f32, S>(tiler, hrefs, &MosaicHeaders::default()).await
    }

    async fn mosaic_items<T, F, I>(
        &self,
        items: I,
        max_read_ahead: usize,
        finish: impl FnOnce(Fold<T>) -> Option<Selected<T>>,
    ) -> Result<Option<(Selected<T>, SampleType, SampleType)>, TilerError>
    where
        T: Sample,
        F: Future<Output = Result<ItemBands<T>, TilerError>>,
        I: ExactSizeIterator<Item = F>,
    {
        let pixels = self.window.pixels();
        let scene_count = items.len();
        let mut fold_step: Option<FoldStep<T>> = None;
        let small = matches!(self.window, Window::Tile(_)) && pixels <= 512 * 512;
        let mut ahead = initial_mosaic_ahead(self.selection, small, max_read_ahead);
        {
            let mut reading = OrderedLoads::new(items);
            while let Some(item) = reading.next(ahead).await {
                let item = item?;
                let max_ahead = if small {
                    max_read_ahead
                } else {
                    (2 * MAX_PLANE_VALUES / (item.stacked.max(item.bands.len()).max(1) * pixels).max(1))
                        .clamp(1, max_read_ahead)
                };
                let open = match fold_step.take() {
                    Some(FoldStep::Continue(open)) => open,
                    Some(done @ FoldStep::Done(_)) => {
                        fold_step = Some(done);
                        break;
                    }
                    None => {
                        let bands = item.bands.len();
                        if bands == 0 || (self.selection.by_last_band() && bands < 2) {
                            return Err(TilerError::BadRequest(
                                "pixel_selection by the last band needs at least two bands".into(),
                            ));
                        }
                        let score_bands = item.score_bands.as_ref().map_or(bands, Vec::len);
                        let new = fold_within_limits_with_score_bands::<T>(
                            self.selection,
                            self.quality_expr.as_deref(),
                            scene_count,
                            bands,
                            score_bands,
                            pixels,
                            true,
                        )?;
                        let absent = self.nodata.or(item.source_nodata).unwrap_or(0.0);
                        OpenFold::new(new.absent_as(T::from_f64(absent)), item.sample_type, item.dtype_rule)
                    }
                };
                if item.bands.len() != open.bands()
                    || item
                        .score_bands
                        .as_ref()
                        .is_some_and(|sb| sb.len() != open.score_bands())
                {
                    return Err(TilerError::BadRequest(
                        "the items under the tile do not have the same number of bands".into(),
                    ));
                }
                let left = match self.selection {
                    Selection::Count => 1,
                    method if method.by_last_band() => open.bands() - 1,
                    _ => open.bands(),
                };
                let step = if let Some(ref sb) = item.score_bands {
                    open.push_scene_with_score_slices(
                        item.bands.iter().flatten().copied(),
                        sb,
                        item.dtype_rule,
                        item.integer,
                    )
                } else {
                    open.push_scene(item.bands.iter().flatten().copied(), item.dtype_rule, item.integer)
                };
                match step {
                    done @ FoldStep::Done(_) => {
                        fold_step = Some(done);
                        break;
                    }
                    FoldStep::Continue(next_open) => {
                        if left > 4 && !self.array {
                            fold_step = Some(FoldStep::Done(next_open.close()));
                            break;
                        }
                        fold_step = Some(FoldStep::Continue(next_open));
                        ahead = ramp_mosaic_ahead(ahead, max_ahead);
                    }
                }
            }
        }
        Ok(fold_step.map(FoldStep::into_closed).and_then(|c| {
            let (fold, sample_type, widest) = c.into_parts();
            finish(fold).map(|selected| (selected, sample_type, widest))
        }))
    }

    pub async fn mosaic<S: CogBlockStore>(
        &self,
        tiler: &TilerContext<S>,
        scenes: &[Vec<String>],
    ) -> Result<Option<(Selected, SampleType, SampleType)>, TilerError> {
        self.mosaic_f32(tiler, scenes, &MosaicHeaders::default(), MOSAIC_SCENES_AHEAD).await
    }

    async fn mosaic_f32<S: CogBlockStore>(
        &self,
        tiler: &TilerContext<S>,
        scenes: &[Vec<String>],
        headers: &MosaicHeaders,
        max_read_ahead: usize,
    ) -> Result<Option<(Selected, SampleType, SampleType)>, TilerError> {
        let (w, h) = self.window.dims();
        self.mosaic_items(
            (0..scenes.len()).map(|i| self.item_typed::<f32, S>(tiler, &scenes[i], headers)),
            max_read_ahead,
            |fold| fold.try_gpu_composite(tiler, w, h).or_else(|| fold.finish()),
        )
        .await
    }

    async fn mosaic_f64<S: CogBlockStore>(
        &self,
        tiler: &TilerContext<S>,
        scenes: &[Vec<String>],
        headers: &MosaicHeaders,
    ) -> Result<Option<(Selected<f64>, SampleType, SampleType)>, TilerError> {
        self.mosaic_items(
            (0..scenes.len()).map(|i| self.item_typed::<f64, S>(tiler, &scenes[i], headers)),
            MOSAIC_SCENES_AHEAD,
            Fold::finish,
        )
        .await
    }

    async fn first_item<S: CogBlockStore>(
        &self,
        tiler: &TilerContext<S>,
        hrefs: &[String],
    ) -> Result<ItemBands<f64>, TilerError> {
        // Admit one scene at a time, using only the assets item_typed will read.
        let used = &hrefs[..hrefs.len().min(self.assets.len())];
        let headers = MosaicHeaders::scan(tiler, used.to_vec(), &[], true).await;
        if headers.needs_f64() {
            return self.item_typed::<f64, S>(tiler, used, &headers).await;
        }
        let ItemBands { bands, score_bands, stacked, integer, sample_type, widest, dtype_rule, source_nodata } =
            self.item_typed::<f32, S>(tiler, used, &headers).await?;
        // Keep the f32 sampling and expression semantics for narrow sources.
        Ok(ItemBands {
            bands: f64::from_f32_planes(bands),
            score_bands: score_bands.map(f64::from_f32_planes),
            stacked,
            integer,
            sample_type,
            widest,
            dtype_rule,
            source_nodata,
        })
    }

    /// The mosaic as a picture of `width` by `height`, using `resolve_kind` to determine
    /// the array output dtype when writing `.npy` or 16-bit `.png`.
    pub async fn picture<S: CogBlockStore>(
        &self,
        tiler: &TilerContext<S>,
        scenes: &[Vec<String>],
        width: usize,
        height: usize,
        look: &Look<'_>,
        resolve_kind: impl Fn(SampleType, bool) -> SampleType,
    ) -> Result<(Bytes, &'static str), TilerError> {
        for expression in self.assets.iter().filter_map(|a| a.expression.as_deref()) {
            if Program::parse(expression, usize::from(u16::MAX)).is_ok_and(|p| !p.plain()) {
                return Err(TilerError::BadRequest(format!(
                    "expression '{expression}' is read on points and statistics; pictures and arrays take arithmetic and the functions of one argument"
                )));
            }
        }
        let pixels = width * height;
        let shown = !look.rescale.is_empty() || look.mapped || look.custom.is_some() || look.formula.is_some();
        let raw_npy = match look.asked {
            Some((OutputFormat::Npy, content_type)) if !shown && !self.window.unscale() => Some(content_type),
            _ => None,
        };
        // A first-valid fold only needs the headers of the scenes it actually reads.
        // Keep its values in f64 so a later wide scene can fill holes without a new pass.
        let first = self.selection == Selection::First;
        let headers = if raw_npy.is_some() && !first {
            let hrefs = scenes
                .iter()
                .flat_map(|scene| scene.iter().take(self.assets.len()).cloned())
                .collect();
            MosaicHeaders::scan(tiler, hrefs, &[], true).await
        } else {
            MosaicHeaders::default()
        };
        if let Some(content_type) = raw_npy {
            let selected = if first {
                self.mosaic_items(
                    (0..scenes.len()).map(|i| self.first_item(tiler, &scenes[i])),
                    1,
                    Fold::finish,
                ).await?
            } else if headers.needs_f64() {
                self.mosaic_f64(tiler, scenes, &headers).await?
            } else {
                None
            };
            if let Some((selected, _sample_type, widest)) = selected {
                let math = self.expression.is_some() || self.assets.iter().any(|a| a.expression.is_some());
                let kind = resolve_kind(widest, math);
                return Ok((
                    cogzilla_kernel::encode_npy_typed_f64(
                        &selected.values,
                        selected.bands,
                        height,
                        width,
                        kind,
                        self.nodata,
                        look.return_mask,
                    ),
                    content_type,
                ));
            }
        }
        let mut formula = look.formula;
        let max_read_ahead = if first { 1 } else { MOSAIC_SCENES_AHEAD };
        let (rgba, bands, full) = match self.mosaic_f32(tiler, scenes, &headers, max_read_ahead).await? {
            None => (vec![0u8; pixels * 4], 1, false),
            Some((selected, sample_type, widest)) => {
                let math = self.expression.is_some() || self.assets.iter().any(|a| a.expression.is_some());
                let default = match (math, selected.bands) {
                    (false, bands) => default_rescale_for_dtype(sample_type, bands == 1),
                    (true, 3) => default_rescale_for_dtype(widest, false),
                    (true, _) => (-1.0, 1.0),
                };
                let per_band = selected.values.len() / selected.bands.max(1);
                let full =
                    (0..per_band).all(|i| selected.values.iter().skip(i).step_by(per_band).any(|v| !v.is_nan()));
                let driver = match look.asked {
                    Some((OutputFormat::Jpeg { .. }, _)) => "JPEG",
                    Some((OutputFormat::Webp { .. }, _)) => "WEBP",
                    Some(_) => "PNG",
                    None if full => "JPEG",
                    None => "PNG",
                };
                if (look.custom.is_some() || look.mapped) && selected.bands != 1 {
                    return Err(TilerError::BadRequest("Source data must be 1 band".into()));
                }
                let shown = !look.rescale.is_empty() || look.mapped || look.custom.is_some() || look.formula.is_some();
                if let (Some((OutputFormat::Png, content_type)), false, 1..=4) =
                    (look.asked, shown, selected.bands + usize::from(look.return_mask))
                    && matches!(resolve_kind(widest, math), SampleType::Uint12 | SampleType::Uint16)
                {
                    return Ok((png_of_16_bits(&selected.values, selected.bands, width, height, look.return_mask), content_type));
                }
                if let (Some((OutputFormat::Npy, content_type)), false) = (look.asked, shown) {
                    let kind = resolve_kind(widest, math);
                    return Ok((npy_array(&selected.values, selected.bands, width, height, kind, look.return_mask, self.nodata.map(|v| v as f32)), content_type));
                }
                if matches!(look.asked, Some((OutputFormat::Npy, _))) && !look.mapped && look.custom.is_none() && look.formula.is_none() {
                    let range = |band: usize| match look.rescale {
                        [] => default,
                        several if several.len() == selected.bands => several[band],
                        several => several[0],
                    };
                    let values: Vec<f32> = selected
                        .values
                        .chunks(per_band.max(1))
                        .enumerate()
                        .flat_map(|(band, plane)| {
                            let (min, max) = range(band);
                            plane.iter().map(move |v| if v.is_nan() { f32::NAN } else { f32::from(rescale_byte(*v, min, max)) })
                        })
                        .collect();
                    let content_type = look.asked.map_or("application/x-binary", |(_, ct)| ct);
                    return Ok((npy_array(&values, selected.bands, width, height, SampleType::Uint8, look.return_mask, None), content_type));
                }
                let before_map = formula.filter(|_| selected.bands == 1 && (look.mapped || look.custom.is_some()));
                if before_map.is_some() {
                    formula = None;
                }
                let rgba = paint_bands(&selected, pixels, look.rescale, default, look.colormap, look.custom, before_map).map_err(|bands| {
                    TilerError::BadRequest(format!(
                        "Could not encode array of shape ({bands},{height},{width}) and of datatype `uint8` using {driver} driver"
                    ))
                })?;
                let full = if look.custom.is_some() { rgba.chunks_exact(4).all(|p| p[3] != 0) } else { full };
                (rgba, selected.bands, full)
            }
        };
        let asked = match look.asked {
            Some(asked) => asked,
            None => {
                if full {
                    (OutputFormat::Jpeg { quality: look.jpeg_quality }, "image/jpeg")
                } else {
                    (OutputFormat::Png, "image/png")
                }
            }
        };
        if bands == 2 && matches!(asked.0, OutputFormat::Jpeg { .. }) {
            return Err(TilerError::BadRequest(format!(
                "Could not encode array of shape (2,{height},{width}) and of datatype `uint8` using JPEG driver"
            )));
        }
        let grey = bands == 1 && !look.mapped && look.custom.is_none();
        if let (OutputFormat::Npy, content_type) = asked {
            let mut rgba = rgba;
            if let Some(formula) = formula {
                formula.apply_buffer_in_place(&mut rgba, 4);
            }
            let shown = if grey { 1 } else { 3 };
            let mut values = Vec::with_capacity(shown * pixels);
            for band in 0..shown {
                values.extend(rgba.chunks_exact(4).map(|p| if p[3] == 0 { f32::NAN } else { f32::from(p[band]) }));
            }
            return Ok((npy_array(&values, shown, width, height, SampleType::Uint8, look.return_mask, None), content_type));
        }
        encode_picture(
            rgba,
            width,
            height,
            crate::encode::EncodePictureOptions {
                formula,
                asked: Some(asked),
                jpeg_quality: look.jpeg_quality,
                return_mask: look.return_mask,
                grey,
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use cogzilla_io::MemoryByteStore;
    use cogzilla_proj::TileCoord;
    use cogzilla_tiff::fixture::GeoTiffBuilder;

    use crate::cog::BandRequest;
    use crate::pgstac_ops::tms_ops::burn_polygon_mask;

    #[allow(clippy::too_many_arguments)]
    fn make_typed_cog(
        bands: usize,
        w: u32,
        h: u32,
        bbox: [f64; 4],
        epsg: u16,
        kind: SampleType,
        nodata: Option<f64>,
        pixel_fn: impl Fn(usize, u32, u32) -> f64,
    ) -> Vec<u8> {
        GeoTiffBuilder::new(w, h)
            .bounds(bbox)
            .epsg(epsg)
            .nodata(nodata)
            .build_typed_f64_fn(kind, bands, pixel_fn)
    }

    fn make_part_window(bbox: [f64; 4], width: u32, height: u32, mask: Option<PartMask>, unscale: bool) -> Window {
        Window::Part {
            bbox,
            mercator: false,
            width,
            height,
            size: PartSize::Query {
                max_size: None,
                width: Some(width),
                height: Some(height),
            },
            mask,
            burn_mask: burn_polygon_mask,
            unscale,
        }
    }

    fn make_planes_tile(assets: Vec<AssetSpec>, window: Window) -> PlanesTile {
        PlanesTile {
            assets,
            as_band: false,
            expression: None,
            selection: Selection::First,
            quality_expr: None,
            resampling: ResampleMode::Nearest,
            reproject: ResampleMode::Nearest,
            window,
            nodata: None,
            array: false,
            pool: false,
            index: false,
        }
    }

    fn default_look<'a>() -> Look<'a> {
        Look {
            rescale: &[],
            colormap: ColormapName::Grayscale,
            custom: None,
            formula: None,
            asked: None,
            jpeg_quality: 85,
            return_mask: true,
            mapped: false,
        }
    }

    fn make_tile_request(z: u8, x: u32, y: u32, tile_size: u32, unscale: bool) -> TileRequest {
        TileRequest {
            tile: TileCoord { z, x, y },
            tile_size,
            bands: BandRequest::Single {
                band_1based: 1,
                rescale: (0.0, 255.0),
                colormap: ColormapName::Grayscale,
            },
            resample: ResampleMode::Nearest,
            format: OutputFormat::Png,
            unscale,
        }
    }

    #[test]
    fn window_dims_pixels_and_unscale() {
        let tile_win = Window::Tile(make_tile_request(4, 5, 6, 128, true));
        assert_eq!(tile_win.dims(), (128, 128));
        assert_eq!(tile_win.pixels(), 128 * 128);
        assert!(tile_win.unscale());

        let part_win = make_part_window([0.0, 0.0, 1.0, 1.0], 16, 10, None, false);
        assert_eq!(part_win.dims(), (16, 10));
        assert_eq!(part_win.pixels(), 160);
        assert!(!part_win.unscale());
    }

    #[tokio::test]
    async fn window_read_part_nearest_bilinear_oob_mask_and_max_values() {
        let store = MemoryByteStore::new();
        let uri = "mem://pgstac_planes_window_read.tif";
        let bbox = [0.0, 0.0, 1.0, 1.0];
        store.insert(
            uri,
            make_typed_cog(2, 8, 8, bbox, 4326, SampleType::Uint8, None, |b, _, _| {
                if b == 0 { 10.0 } else { 200.0 }
            }),
        );
        let tiler = TilerContext::new(store, 4 * 1024 * 1024);

        // Nearest read selects requested band
        let win = make_part_window(bbox, 4, 4, None, false);
        let (planes, st) = win
            .read(
                &tiler,
                &WindowReadParams {
                    href: uri,
                    bands_1based: &[2],
                    resampling: ResampleMode::Nearest,
                    reproject: ResampleMode::Nearest,
                    max_values: MAX_PLANE_VALUES,
                    pool: false,
                    nodata: None,
                },
            )
            .await
            .expect("nearest read");
        assert_eq!(st, SampleType::Uint8);
        assert_eq!(planes.len(), 1);
        assert_eq!(planes[0].len(), 16);
        assert!(planes[0].iter().all(|&v| (v - 200.0).abs() < 1e-3));

        // Bilinear read (takes resampled_planes path)
        let (planes_bi, _) = win
            .read(
                &tiler,
                &WindowReadParams {
                    href: uri,
                    bands_1based: &[1],
                    resampling: ResampleMode::Bilinear,
                    reproject: ResampleMode::Bilinear,
                    max_values: MAX_PLANE_VALUES,
                    pool: false,
                    nodata: None,
                },
            )
            .await
            .expect("bilinear read");
        assert_eq!(planes_bi.len(), 1);
        assert!(planes_bi[0].iter().all(|&v| (v - 10.0).abs() < 1e-3));

        // Out-of-bounds bbox returns all-NaN planes rather than failing
        let oob_win = make_part_window([50.0, 50.0, 51.0, 51.0], 4, 4, None, false);
        let (oob_planes, _) = oob_win
            .read(
                &tiler,
                &WindowReadParams {
                    href: uri,
                    bands_1based: &[1],
                    resampling: ResampleMode::Nearest,
                    reproject: ResampleMode::Nearest,
                    max_values: MAX_PLANE_VALUES,
                    pool: false,
                    nodata: None,
                },
            )
            .await
            .expect("oob read");
        assert!(oob_planes[0].iter().all(|v| v.is_nan()));

        // Exceeding max_values returns BadRequest
        let too_big = win
            .read(
                &tiler,
                &WindowReadParams {
                    href: uri,
                    bands_1based: &[1, 2],
                    resampling: ResampleMode::Nearest,
                    reproject: ResampleMode::Nearest,
                    max_values: 8,
                    pool: false,
                    nodata: None,
                },
            )
            .await
            .expect_err("max_values exceeded");
        assert!(matches!(too_big, TilerError::BadRequest(_)));

        // Polygon mask zeroes out exterior pixels to NaN and caches burned mask in OnceCell
        static BURN_CALLS: AtomicUsize = AtomicUsize::new(0);
        fn counting_burn(
            m: &PolygonMask,
            b: [f64; 4],
            dims: (usize, usize),
            merc: bool,
        ) -> Result<Vec<bool>, TilerError> {
            BURN_CALLS.fetch_add(1, Ordering::SeqCst);
            burn_polygon_mask(m, b, dims, merc)
        }
        let (poly, _) = PolygonMask::from_geojson(&serde_json::json!({
            "type": "Polygon",
            "coordinates": [[[0.0, 0.0], [0.5, 0.0], [0.5, 1.0], [0.0, 1.0], [0.0, 0.0]]]
        }))
        .expect("polygon");
        let masked_win = Window::Part {
            bbox,
            mercator: false,
            width: 4,
            height: 4,
            size: PartSize::Query {
                max_size: None,
                width: Some(4),
                height: Some(4),
            },
            mask: Some((Arc::new(poly), tokio::sync::OnceCell::new())),
            burn_mask: counting_burn,
            unscale: false,
        };
        let params = WindowReadParams {
            href: uri,
            bands_1based: &[1],
            resampling: ResampleMode::Nearest,
            reproject: ResampleMode::Nearest,
            max_values: MAX_PLANE_VALUES,
            pool: false,
            nodata: None,
        };
        let (masked_1, _) = masked_win.read(&tiler, &params).await.expect("masked read 1");
        let (masked_2, _) = masked_win.read(&tiler, &params).await.expect("masked read 2");
        assert_eq!(BURN_CALLS.load(Ordering::SeqCst), 1, "OnceCell must cache mask burn");
        let valid_count = masked_1[0].iter().filter(|v| !v.is_nan()).count();
        assert!(valid_count > 0 && valid_count < 16, "expected partial mask, got {valid_count}/16");
        assert_eq!(
            masked_2[0].iter().filter(|v| !v.is_nan()).count(),
            valid_count
        );
    }

    #[tokio::test]
    async fn window_read_tile_and_read_f64_precision() {
        let store = MemoryByteStore::new();
        let uri_3857 = "mem://pgstac_planes_tile_3857.tif";
        let tile = TileCoord { z: 2, x: 1, y: 1 };
        let (w, s, e, n) = tile_bounds_3857(tile);
        store.insert(
            uri_3857,
            make_typed_cog(1, 16, 16, [w, s, e, n], 3857, SampleType::Uint8, None, |_, _, _| 77.0),
        );

        let uri_f64 = "mem://pgstac_planes_f64_prec.tif";
        let exact_val = 1_000_000_000.125_f64;
        store.insert(
            uri_f64,
            make_typed_cog(1, 8, 8, [0.0, 0.0, 1.0, 1.0], 4326, SampleType::Float64, None, |_, _, _| {
                exact_val
            }),
        );

        let tiler = TilerContext::new(store, 4 * 1024 * 1024);

        // Window::Tile nearest read
        let tile_win = Window::Tile(make_tile_request(2, 1, 1, 16, false));
        let (tile_planes, st) = tile_win
            .read(
                &tiler,
                &WindowReadParams {
                    href: uri_3857,
                    bands_1based: &[1],
                    resampling: ResampleMode::Nearest,
                    reproject: ResampleMode::Nearest,
                    max_values: MAX_PLANE_VALUES,
                    pool: false,
                    nodata: None,
                },
            )
            .await
            .expect("tile read");
        assert_eq!(st, SampleType::Uint8);
        assert_eq!(tile_planes[0].len(), 16 * 16);
        assert!(tile_planes[0].iter().all(|&v| (v - 77.0).abs() < 1e-3));

        // Window::Tile max_values guard
        let tile_err = tile_win
            .read(
                &tiler,
                &WindowReadParams {
                    href: uri_3857,
                    bands_1based: &[1],
                    resampling: ResampleMode::Nearest,
                    reproject: ResampleMode::Nearest,
                    max_values: 10,
                    pool: false,
                    nodata: None,
                },
            )
            .await
            .expect_err("tile max_values");
        assert!(matches!(tile_err, TilerError::BadRequest(_)));

        // Window::read_f64 preserves precision beyond f32's 24-bit significand
        let f64_win = make_part_window([0.0, 0.0, 1.0, 1.0], 4, 4, None, false);
        let (planes_f64, st64) = f64_win
            .read_f64(
                &tiler,
                &WindowReadParams {
                    href: uri_f64,
                    bands_1based: &[1],
                    resampling: ResampleMode::Nearest,
                    reproject: ResampleMode::Nearest,
                    max_values: MAX_PLANE_VALUES,
                    pool: false,
                    nodata: None,
                },
            )
            .await
            .expect("read_f64");
        assert_eq!(st64, SampleType::Float64);
        assert!(planes_f64[0].iter().all(|&v| (v - exact_val).abs() == 0.0));
    }

    #[tokio::test]
    async fn planes_tile_asset_and_item_stacking_math_and_guards() {
        let store = MemoryByteStore::new();
        let bbox = [0.0, 0.0, 1.0, 1.0];
        let uri_u8 = "mem://pgstac_planes_item_u8.tif";
        let uri_u16 = "mem://pgstac_planes_item_u16.tif";
        let uri_multi = "mem://pgstac_planes_item_multi.tif";
        store.insert(
            uri_u8,
            make_typed_cog(1, 8, 8, bbox, 4326, SampleType::Uint8, None, |_, _, _| 10.0),
        );
        store.insert(
            uri_u16,
            make_typed_cog(1, 8, 8, bbox, 4326, SampleType::Uint16, None, |_, _, _| 300.0),
        );
        store.insert(
            uri_multi,
            make_typed_cog(3, 8, 8, bbox, 4326, SampleType::Uint8, None, |b, _, _| {
                (b as f64 + 1.0) * 5.0
            }),
        );
        let tiler = TilerContext::new(store, 4 * 1024 * 1024);

        // Stacking two integer assets tracks widest = Uint16 and integer = true
        let pt = make_planes_tile(
            vec![
                AssetSpec { name: "a".into(), indexes: None, expression: None },
                AssetSpec { name: "b".into(), indexes: None, expression: None },
            ],
            make_part_window(bbox, 4, 4, None, false),
        );
        let item = pt
            .item(&tiler, &[uri_u8.into(), uri_u16.into()])
            .await
            .expect("stacked item");
        assert_eq!(item.stacked, 2);
        assert_eq!(item.bands.len(), 2);
        assert_eq!(item.sample_type, SampleType::Uint8);
        assert_eq!(item.widest, SampleType::Uint16);
        assert!(item.integer);

        // Top-level expression combines bands and sets integer = false
        let mut pt_expr = make_planes_tile(
            vec![
                AssetSpec { name: "a".into(), indexes: None, expression: None },
                AssetSpec { name: "b".into(), indexes: None, expression: None },
            ],
            make_part_window(bbox, 4, 4, None, false),
        );
        pt_expr.expression = Some("b1 + b2".into());
        let expr_item = pt_expr
            .item(&tiler, &[uri_u8.into(), uri_u16.into()])
            .await
            .expect("expr item");
        assert_eq!(expr_item.bands.len(), 1);
        assert!(!expr_item.integer);
        assert!(expr_item.bands[0].iter().all(|&v| (v - 310.0).abs() < 1e-3));

        // as_band = true rejects multi-band asset
        let mut pt_as_band = make_planes_tile(
            vec![AssetSpec { name: "m".into(), indexes: None, expression: None }],
            make_part_window(bbox, 4, 4, None, false),
        );
        pt_as_band.as_band = true;
        let err = pt_as_band
            .asset(&tiler, uri_multi, &pt_as_band.assets[0])
            .await
            .expect_err("as_band multiband");
        assert!(matches!(err, TilerError::BadRequest(_)));

        // Exceeding MAX_BANDS_PER_ITEM returns BadRequest
        let too_many_specs: Vec<AssetSpec> = (0..=MAX_BANDS_PER_ITEM)
            .map(|i| AssetSpec { name: format!("a{i}"), indexes: None, expression: None })
            .collect();
        let too_many_hrefs: Vec<String> = (0..=MAX_BANDS_PER_ITEM).map(|_| uri_u8.into()).collect();
        let pt_many = make_planes_tile(too_many_specs, make_part_window(bbox, 2, 2, None, false));
        let many_err = pt_many
            .item(&tiler, &too_many_hrefs)
            .await
            .expect_err("exceeds MAX_BANDS_PER_ITEM");
        assert!(matches!(many_err, TilerError::BadRequest(_)));
    }

    #[tokio::test]
    async fn planes_tile_mosaic_compositing_and_validation() {
        let store = MemoryByteStore::new();
        let bbox = [0.0, 0.0, 1.0, 1.0];
        let uri_s1 = "mem://pgstac_planes_mosaic_s1.tif";
        let uri_s2 = "mem://pgstac_planes_mosaic_s2.tif";
        let uri_2b = "mem://pgstac_planes_mosaic_2b.tif";

        // Scene 1: left half = 20, right half = nodata (0.0)
        store.insert(
            uri_s1,
            make_typed_cog(1, 8, 8, bbox, 4326, SampleType::Uint8, Some(0.0), |_, x, _| {
                if x < 4 { 20.0 } else { 0.0 }
            }),
        );
        // Scene 2: full coverage = 80
        store.insert(
            uri_s2,
            make_typed_cog(1, 8, 8, bbox, 4326, SampleType::Uint8, Some(0.0), |_, _, _| 80.0),
        );
        // 3-band scene for mismatch test
        store.insert(
            uri_2b,
            make_typed_cog(3, 8, 8, bbox, 4326, SampleType::Uint8, None, |_, _, _| 50.0),
        );

        let tiler = TilerContext::new(store, 4 * 1024 * 1024);
        let spec = vec![AssetSpec { name: "data".into(), indexes: None, expression: None }];

        // Empty scenes -> Ok(None)
        let pt_first = make_planes_tile(spec.clone(), make_part_window(bbox, 4, 4, None, false));
        assert!(pt_first.mosaic(&tiler, &[]).await.expect("empty").is_none());

        // Selection::First fills gaps in scene 1 from scene 2
        let (sel_first, st, widest) = pt_first
            .mosaic(&tiler, &[vec![uri_s1.into()], vec![uri_s2.into()]])
            .await
            .expect("first mosaic")
            .expect("some selected");
        assert_eq!(st, SampleType::Uint8);
        assert_eq!(widest, SampleType::Uint8);
        assert_eq!(sel_first.bands, 1);
        assert_eq!(sel_first.values.len(), 16);
        let count_20 = sel_first.values.iter().filter(|&&v| (v - 20.0).abs() < 1e-3).count();
        let count_80 = sel_first.values.iter().filter(|&&v| (v - 80.0).abs() < 1e-3).count();
        assert_eq!(count_20, 8);
        assert_eq!(count_80, 8);

        // Selection::Highest picks 80 everywhere
        let mut pt_high = make_planes_tile(spec.clone(), make_part_window(bbox, 4, 4, None, false));
        pt_high.selection = Selection::Highest;
        let (sel_high, _, _) = pt_high
            .mosaic(&tiler, &[vec![uri_s1.into()], vec![uri_s2.into()]])
            .await
            .expect("highest mosaic")
            .expect("some");
        assert!(sel_high.values.iter().all(|&v| (v - 80.0).abs() < 1e-3));

        // Selection::LastBandHigh on 1-band items returns BadRequest
        let mut pt_lb = make_planes_tile(spec.clone(), make_part_window(bbox, 4, 4, None, false));
        pt_lb.selection = Selection::LastBandHigh;
        let lb_err = pt_lb
            .mosaic(&tiler, &[vec![uri_s2.into()]])
            .await
            .expect_err("last_band needs >= 2 bands");
        assert!(matches!(lb_err, TilerError::BadRequest(_)));

        // Band count mismatch across scenes returns BadRequest (use Highest so scene 2 is read)
        let mut pt_mis = make_planes_tile(spec, make_part_window(bbox, 4, 4, None, false));
        pt_mis.selection = Selection::Highest;
        let mis_err = pt_mis
            .mosaic(&tiler, &[vec![uri_s2.into()], vec![uri_2b.into()]])
            .await
            .expect_err("band count mismatch");
        assert!(matches!(mis_err, TilerError::BadRequest(_)));
    }

    #[tokio::test]
    async fn planes_tile_picture_formats_and_error_guards() {
        let store = MemoryByteStore::new();
        let bbox = [0.0, 0.0, 1.0, 1.0];
        let uri_rgb = "mem://pgstac_planes_pic_rgb.tif";
        let uri_partial = "mem://pgstac_planes_pic_partial.tif";
        let uri_u16 = "mem://pgstac_planes_pic_u16.tif";
        let uri_f64 = "mem://pgstac_planes_pic_f64.tif";

        store.insert(
            uri_rgb,
            make_typed_cog(3, 8, 8, bbox, 4326, SampleType::Uint8, None, |b, _, _| {
                (b as f64 + 1.0) * 60.0
            }),
        );
        store.insert(
            uri_partial,
            make_typed_cog(1, 8, 8, bbox, 4326, SampleType::Uint8, Some(0.0), |_, x, _| {
                if x < 4 { 120.0 } else { 0.0 }
            }),
        );
        store.insert(
            uri_u16,
            make_typed_cog(1, 8, 8, bbox, 4326, SampleType::Uint16, None, |_, _, _| 1000.0),
        );
        store.insert(
            uri_f64,
            make_typed_cog(1, 8, 8, bbox, 4326, SampleType::Float64, None, |_, _, _| {
                123_456_789.5
            }),
        );

        let tiler = TilerContext::new(store, 4 * 1024 * 1024);
        let spec = vec![AssetSpec { name: "data".into(), indexes: None, expression: None }];
        let resolve_kind = |st: SampleType, math: bool| if math { SampleType::Float32 } else { st };

        // 1. Non-plain per-asset expression is rejected upfront
        let pt_nonplain = make_planes_tile(
            vec![AssetSpec {
                name: "data".into(),
                indexes: None,
                expression: Some("where(b1 > 0, b1, 0)".into()),
            }],
            make_part_window(bbox, 4, 4, None, false),
        );
        let np_err = pt_nonplain
            .picture(&tiler, &[vec![uri_partial.into()]], 4, 4, &default_look(), resolve_kind)
            .await
            .expect_err("non-plain expr rejected");
        assert!(matches!(np_err, TilerError::BadRequest(_)));

        // 2. Empty scenes -> transparent PNG
        let pt = make_planes_tile(spec.clone(), make_part_window(bbox, 4, 4, None, false));
        let (empty_bytes, ct) = pt
            .picture(&tiler, &[], 4, 4, &default_look(), resolve_kind)
            .await
            .expect("empty picture");
        assert_eq!(ct, "image/png");
        assert!(empty_bytes.starts_with(b"\x89PNG\r\n\x1a\n"));

        // 3. Auto format: full-coverage RGB -> JPEG; partial-coverage -> PNG
        let (jpeg_bytes, ct_jpeg) = pt
            .picture(&tiler, &[vec![uri_rgb.into()]], 4, 4, &default_look(), resolve_kind)
            .await
            .expect("auto jpeg");
        assert_eq!(ct_jpeg, "image/jpeg");
        assert!(jpeg_bytes.starts_with(&[0xFF, 0xD8, 0xFF]));

        let (png_bytes, ct_png) = pt
            .picture(&tiler, &[vec![uri_partial.into()]], 4, 4, &default_look(), resolve_kind)
            .await
            .expect("auto png");
        assert_eq!(ct_png, "image/png");
        assert!(png_bytes.starts_with(b"\x89PNG\r\n\x1a\n"));

        // 4. 16-bit PNG path for Uint16 when unshown
        let mut look_png = default_look();
        look_png.asked = Some((OutputFormat::Png, "image/png"));
        let (png16, ct16) = pt
            .picture(&tiler, &[vec![uri_u16.into()]], 4, 4, &look_png, resolve_kind)
            .await
            .expect("16-bit png");
        assert_eq!(ct16, "image/png");
        assert!(png16.starts_with(b"\x89PNG\r\n\x1a\n"));

        // 5. Float64 NPY takes mosaic_f64 path and emits f8 NPY header
        let mut look_npy = default_look();
        look_npy.asked = Some((OutputFormat::Npy, "application/x-binary"));
        let (npy_f64, ct_npy) = pt
            .picture(&tiler, &[vec![uri_f64.into()]], 4, 4, &look_npy, resolve_kind)
            .await
            .expect("f64 npy");
        assert_eq!(ct_npy, "application/x-binary");
        assert!(npy_f64.starts_with(b"\x93NUMPY"));
        let header = String::from_utf8_lossy(&npy_f64[..128.min(npy_f64.len())]);
        assert!(header.contains("<f8"), "expected f64 dtype in NPY header: {header}");

        // 6. Rescaled NPY writes uint8 NPY
        let mut look_npy_rescaled = default_look();
        look_npy_rescaled.asked = Some((OutputFormat::Npy, "application/x-binary"));
        look_npy_rescaled.rescale = &[(0.0, 255.0)];
        let (npy_u8, _) = pt
            .picture(&tiler, &[vec![uri_partial.into()]], 4, 4, &look_npy_rescaled, resolve_kind)
            .await
            .expect("rescaled npy");
        assert!(npy_u8.starts_with(b"\x93NUMPY"));

        // 7. Custom colormap on 3-band source returns BadRequest
        let cmap = MosaicColormap::parse(r#"{"1": [255, 0, 0, 255]}"#)
            .expect("parse cmap")
            .expect("non-empty cmap");
        let mut look_cmap = default_look();
        look_cmap.custom = Some(&cmap);
        let cmap_err = pt
            .picture(&tiler, &[vec![uri_rgb.into()]], 4, 4, &look_cmap, resolve_kind)
            .await
            .expect_err("custom cmap on 3-band");
        assert!(matches!(cmap_err, TilerError::BadRequest(_)));

        // 8. 2-band mosaic encoded as JPEG returns BadRequest
        let pt_2b = make_planes_tile(
            vec![AssetSpec {
                name: "data".into(),
                indexes: Some(vec![1, 2]),
                expression: None,
            }],
            make_part_window(bbox, 4, 4, None, false),
        );
        let mut look_jpeg = default_look();
        look_jpeg.asked = Some((OutputFormat::Jpeg { quality: 85 }, "image/jpeg"));
        let jpeg2_err = pt_2b
            .picture(&tiler, &[vec![uri_rgb.into()]], 4, 4, &look_jpeg, resolve_kind)
            .await
            .expect_err("2-band jpeg");
        assert!(matches!(jpeg2_err, TilerError::BadRequest(_)));
    }

    #[tokio::test]
    async fn first_mosaic_small_tile_opens_two_ahead_and_ramps_on_partial_coverage() {
        use std::sync::Arc;
        use cogzilla_io::{ByteStore, IoError, RangeResponse};

        #[derive(Clone)]
        struct CountingStore {
            inner: MemoryByteStore,
            calls: Arc<AtomicUsize>,
        }
        impl ByteStore for CountingStore {
            async fn get_range(&self, uri: &str, offset: u64, len: u64) -> Result<RangeResponse, IoError> {
                self.calls.fetch_add(1, Ordering::Relaxed);
                self.inner.get_range(uri, offset, len).await
            }
            async fn get_suffix(&self, uri: &str, len: u64) -> Result<Option<RangeResponse>, IoError> {
                self.calls.fetch_add(1, Ordering::Relaxed);
                self.inner.get_suffix(uri, len).await
            }
            async fn get_size(&self, uri: &str) -> Result<Option<u64>, IoError> {
                self.calls.fetch_add(1, Ordering::Relaxed);
                self.inner.get_size(uri).await
            }
            async fn get_bytes_capped(&self, uri: &str, max_bytes: usize) -> Result<bytes::Bytes, IoError> {
                self.calls.fetch_add(1, Ordering::Relaxed);
                self.inner.get_bytes_capped(uri, max_bytes).await
            }
        }
        impl CogBlockStore for CountingStore {}

        let tile = TileCoord { z: 4, x: 5, y: 6 };
        let (minx, miny, maxx, maxy) = cogzilla_proj::tile_bounds_3857(tile);
        let bbox_3857 = [minx, miny, maxx, maxy];
        let tile_size = 16u32;

        // Test 1, 2, 4, and 8 scenes needed out of 8 candidates.
        // Each scene fills a vertical slice so the tile completes on scene `needed`.
        for (needed, expected_max_calls) in [(1usize, 4usize), (2, 4), (4, 12), (8, 16)] {
            let mem = MemoryByteStore::new();
            let mut scenes: Vec<Vec<String>> = Vec::with_capacity(8);
            for s in 0..8 {
                let uri = format!("mem://ahead/{needed}/s{s}.tif");
                let x_lo = (s * (tile_size as usize)) / needed.max(1);
                let x_hi = ((s + 1) * (tile_size as usize)) / needed.max(1);
                let cog = make_typed_cog(
                    1,
                    tile_size,
                    tile_size,
                    bbox_3857,
                    3857,
                    SampleType::Float32,
                    Some(-9999.0),
                    |_, x, _| {
                        if s < needed && (x as usize) >= x_lo && (x as usize) < x_hi {
                            (s + 1) as f64 * 10.0
                        } else {
                            -9999.0
                        }
                    },
                );
                mem.insert(&uri, cog);
                scenes.push(vec![uri]);
            }

            let calls = Arc::new(AtomicUsize::new(0));
            let store = CountingStore { inner: mem, calls: Arc::clone(&calls) };
            let tiler = TilerContext::new(store, 0);
            let pt = make_planes_tile(
                vec![AssetSpec { name: "data".into(), indexes: Some(vec![1]), expression: None }],
                Window::Tile(make_tile_request(tile.z, tile.x, tile.y, tile_size, false)),
            );
            let (selected, _, _) = pt
                .mosaic(&tiler, &scenes)
                .await
                .expect("first mosaic")
                .expect("non-empty mosaic");
            assert_eq!(selected.values.len(), (tile_size * tile_size) as usize);
            for y in 0..(tile_size as usize) {
                for x in 0..(tile_size as usize) {
                    let expected_scene = (0..needed)
                        .find(|&s| {
                            let x_lo = (s * (tile_size as usize)) / needed;
                            let x_hi = ((s + 1) * (tile_size as usize)) / needed;
                            x >= x_lo && x < x_hi
                        })
                        .expect("pixel covered by some scene");
                    let expected_val = (expected_scene + 1) as f32 * 10.0;
                    let got_val = selected.values[y * (tile_size as usize) + x];
                    assert_eq!(
                        got_val, expected_val,
                        "needed={needed} px=({x},{y}): expected scene {} value {expected_val}, got {got_val}",
                        expected_scene + 1
                    );
                }
            }
            let got_calls = calls.load(Ordering::Relaxed);
            assert!(
                got_calls <= expected_max_calls,
                "needed={needed}: expected <= {expected_max_calls} store calls with ahead=2 ramp, got {got_calls}"
            );
        }
    }

    #[tokio::test]
    async fn quality_expr_scores_raw_pre_expression_bands_and_validates_band_count() {
        let store = MemoryByteStore::new();
        let bbox = [0.0, 0.0, 1.0, 1.0];
        let uri_a = "mem://planes_qe_a.tif";
        let uri_b = "mem://planes_qe_b.tif";
        let uri_1b = "mem://planes_qe_1b.tif";
        // Scene A: 3-band Uint8 RGB (no extra_samples) with b1=20, b2=90, b3=0 (high raw quality score, low b1).
        store.insert(
            uri_a,
            make_typed_cog(3, 4, 4, bbox, 4326, SampleType::Uint8, None, |b, _, _| {
                [20.0, 90.0, 0.0][b]
            }),
        );
        // Scene B: 3-band Uint8 RGB with b1=80, b2=10, b3=0 (low raw quality score, high b1).
        store.insert(
            uri_b,
            make_typed_cog(3, 4, 4, bbox, 4326, SampleType::Uint8, None, |b, _, _| {
                [80.0, 10.0, 0.0][b]
            }),
        );
        // Scene C: 1-band Uint8 -> raw score band mismatch (still evaluates "b1" to 1 output band!).
        store.insert(
            uri_1b,
            make_typed_cog(1, 4, 4, bbox, 4326, SampleType::Uint8, None, |_, _, _| 50.0),
        );
        let tiler = TilerContext::new(store, 4 * 1024 * 1024);
        let scenes = vec![vec![uri_a.to_string()], vec![uri_b.to_string()]];

        for (selection, expected) in [
            (Selection::QualityHigh, 20.0f32),
            (Selection::QualityLow, 80.0f32),
        ] {
            let mut pt = make_planes_tile(
                vec![AssetSpec { name: "data".into(), indexes: None, expression: None }],
                make_part_window(bbox, 4, 4, None, false),
            );
            pt.expression = Some("b1".into());
            pt.selection = selection;
            pt.quality_expr = Some("b2".into());
            let (sel, _, _) = pt.mosaic(&tiler, &scenes).await.unwrap().unwrap();
            assert_eq!(sel.bands, 1);
            assert!(
                sel.values.iter().all(|&v| (v - expected).abs() < 1e-4),
                "selection={selection:?}: expected {expected}, got {:?}",
                &sel.values[..4]
            );
        }

        // Mismatched raw band count across scenes returns BadRequest.
        let mut pt_bad = make_planes_tile(
            vec![AssetSpec { name: "data".into(), indexes: None, expression: None }],
            make_part_window(bbox, 4, 4, None, false),
        );
        pt_bad.expression = Some("b1".into());
        pt_bad.selection = Selection::QualityHigh;
        pt_bad.quality_expr = Some("b2".into());
        let err = pt_bad
            .mosaic(&tiler, &[vec![uri_a.to_string()], vec![uri_1b.to_string()]])
            .await
            .unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(_)));
    }

    #[tokio::test]
    async fn mixed_dtype_mean_is_order_independent_175() {
        let store = MemoryByteStore::new();
        let bbox = [0.0, 0.0, 1.0, 1.0];
        let uri_u16 = "mem://planes_mean_u16.tif";
        let uri_f32 = "mem://planes_mean_f32.tif";
        store.insert(
            uri_u16,
            make_typed_cog(1, 4, 4, bbox, 4326, SampleType::Uint16, None, |_, _, _| 2.0),
        );
        store.insert(
            uri_f32,
            make_typed_cog(1, 4, 4, bbox, 4326, SampleType::Float32, None, |_, _, _| 1.5),
        );
        let tiler = TilerContext::new(store, 4 * 1024 * 1024);

        for order in [
            vec![vec![uri_u16.to_string()], vec![uri_f32.to_string()]],
            vec![vec![uri_f32.to_string()], vec![uri_u16.to_string()]],
        ] {
            let mut pt = make_planes_tile(
                vec![AssetSpec { name: "data".into(), indexes: Some(vec![1]), expression: None }],
                make_part_window(bbox, 4, 4, None, false),
            );
            pt.selection = Selection::Mean;
            let (sel, _, widest) = pt.mosaic(&tiler, &order).await.unwrap().unwrap();
            assert_eq!(widest, SampleType::Float32);
            assert!(
                sel.values.iter().all(|&v| (v - 1.75).abs() < 1e-4),
                "order={order:?}: expected 1.75, got {:?}",
                &sel.values[..4]
            );
        }
    }

    #[tokio::test]
    async fn quality_expr_skips_nan_expression_output_in_planes() {
        let store = MemoryByteStore::new();
        let bbox = [0.0, 0.0, 1.0, 1.0];
        // Case 1: expression=(b1-b2)/(b1+b2)&quality_expr=b1&pixel_selection=quality_low
        // Scene 1: (0, nodata, 0) -> expression output is NaN while raw b1=0 (lowest score);
        // Scene 2: (3, 1, 0) -> expression output is 0.5, raw b1=3 -> Scene 2 (0.5) must win!
        store.insert(
            "mem://planes_nan_div_s1.tif",
            make_typed_cog(3, 4, 4, bbox, 4326, SampleType::Float32, Some(-9999.0), |b, _, _| {
                [0.0, -9999.0, 0.0][b]
            }),
        );
        store.insert(
            "mem://planes_nan_div_s2.tif",
            make_typed_cog(3, 4, 4, bbox, 4326, SampleType::Float32, Some(-9999.0), |b, _, _| {
                [3.0, 1.0, 0.0][b]
            }),
        );
        // Case 2: expression=b1&quality_expr=b2&pixel_selection=quality_high with nodata in b1
        // Scene 1: (-9999, 90, 0) with nodata=-9999 -> b1=NaN, raw b2=90; Scene 2: (80, 10, 0) -> Scene 2 (80) wins!
        store.insert(
            "mem://planes_nan_nd_s1.tif",
            make_typed_cog(3, 4, 4, bbox, 4326, SampleType::Float32, Some(-9999.0), |b, _, _| {
                [-9999.0, 90.0, 0.0][b]
            }),
        );
        store.insert(
            "mem://planes_nan_nd_s2.tif",
            make_typed_cog(3, 4, 4, bbox, 4326, SampleType::Float32, Some(-9999.0), |b, _, _| {
                [80.0, 10.0, 0.0][b]
            }),
        );
        let tiler = TilerContext::new(store, 4 * 1024 * 1024);

        for (scenes, expr, qexpr, sel, expected) in [
            (
                vec![
                    vec!["mem://planes_nan_div_s1.tif".to_string()],
                    vec!["mem://planes_nan_div_s2.tif".to_string()],
                ],
                "(b1-b2)/(b1+b2)",
                "b1",
                Selection::QualityLow,
                0.5f32,
            ),
            (
                vec![
                    vec!["mem://planes_nan_nd_s1.tif".to_string()],
                    vec!["mem://planes_nan_nd_s2.tif".to_string()],
                ],
                "b1",
                "b2",
                Selection::QualityHigh,
                80.0f32,
            ),
        ] {
            let mut pt = make_planes_tile(
                vec![AssetSpec { name: "data".into(), indexes: Some(vec![1, 2]), expression: None }],
                make_part_window(bbox, 4, 4, None, false),
            );
            pt.expression = Some(expr.into());
            pt.selection = sel;
            pt.quality_expr = Some(qexpr.into());
            let (out, _, _) = pt.mosaic(&tiler, &scenes).await.unwrap().unwrap();
            assert_eq!(out.bands, 1);
            assert!(
                out.values.iter().all(|&v| (v - expected).abs() < 1e-4),
                "expr={expr} qexpr={qexpr} sel={sel:?}: expected {expected}, got {:?}",
                &out.values[..4]
            );
        }
    }

    #[tokio::test]
    async fn four_band_u16_png_folds_all_scenes_when_highest() {
        let store = MemoryByteStore::new();
        let bbox = [-10.0, 40.0, -9.0, 41.0];
        store.insert(
            "mem://u16_4b_s1.tif",
            make_typed_cog(4, 4, 4, bbox, 4326, SampleType::Uint16, None, |_, _, _| 10.0),
        );
        store.insert(
            "mem://u16_4b_s2.tif",
            make_typed_cog(4, 4, 4, bbox, 4326, SampleType::Uint16, None, |_, _, _| 20.0),
        );
        let tiler = TilerContext::new(store, 16 * 1024 * 1024);
        let mut pt = make_planes_tile(
            vec![AssetSpec { name: "data".into(), indexes: Some(vec![1, 2, 3, 4]), expression: None }],
            make_part_window(bbox, 4, 4, None, false),
        );
        pt.selection = Selection::Highest;
        let scenes = vec![
            vec!["mem://u16_4b_s1.tif".to_string()],
            vec!["mem://u16_4b_s2.tif".to_string()],
        ];
        let (out, _, _) = pt.mosaic(&tiler, &scenes).await.unwrap().unwrap();
        assert_eq!(out.bands, 4);
        assert!(
            out.values.iter().all(|&v| (v - 20.0).abs() < 1e-4),
            "4-band non-array Highest mosaic must fold scene 2 (20), got {:?}",
            &out.values[..4]
        );
    }

    #[tokio::test]
    async fn issue_1983_pgstac_delayed_head_order_and_cancellation() {
        use crate::mosaic::loader::gated_store::{GateMode, GatedStore};

        let tile = TileCoord { z: 4, x: 5, y: 6 };
        let (minx, miny, maxx, maxy) = tile_bounds_3857(tile);
        let bbox = [minx, miny, maxx, maxy];
        let mem = MemoryByteStore::new();
        for (name, val) in [("s0", 11.0), ("s1", 22.0), ("s2", 33.0)] {
            mem.insert(
                format!("mem://1983_pg/{name}.tif"),
                make_typed_cog(1, 8, 8, bbox, 3857, SampleType::Float32, None, |_, _, _| val),
            );
        }
        let scenes = vec![
            vec!["mem://1983_pg/s0.tif".to_string()],
            vec!["mem://1983_pg/s1.tif".to_string()],
            vec!["mem://1983_pg/s2.tif".to_string()],
        ];
        let pt = make_planes_tile(
            vec![AssetSpec { name: "data".into(), indexes: Some(vec![1]), expression: None }],
            Window::Tile(make_tile_request(tile.z, tile.x, tile.y, 8, false)),
        );

        // 1. Small tile First opens two ahead: s1 completes before s0 is released, yet s0 wins
        //    and s2 is untouched.
        let store = GatedStore::new(
            mem.clone(),
            GateMode::Prefix("mem://1983_pg/s0".to_string()),
            Some("mem://1983_pg/s1.tif"),
        );
        let tiler = TilerContext::new(store.clone(), 0);
        let release = store.clone().spawn_release_after_signal(
            "s1 must make progress while s0 is gated under ahead=2",
        );
        let (sel, _, _) = pt.mosaic(&tiler, &scenes).await.unwrap().unwrap();
        release.await.unwrap();
        assert!(sel.values.iter().all(|&v| v == 11.0));
        assert!(store.opened.lock().unwrap().iter().all(|u| u != "mem://1983_pg/s2.tif"));

        // 2. Cancelling while both two-ahead reads are in flight drops both and opens no s2.
        let store = GatedStore::new(mem, GateMode::Prefix("mem://1983_pg/".to_string()), None);
        let tiler = TilerContext::new(store.clone(), 0);
        {
            let fut = pt.mosaic(&tiler, &scenes);
            tokio::pin!(fut);
            let wait_both = async {
                while store.active.load(Ordering::SeqCst) < 2 {
                    store.entered.notified().await;
                }
            };
            tokio::select! {
                _ = &mut fut => panic!("gated mosaic should not finish before release"),
                _ = tokio::time::timeout(std::time::Duration::from_secs(5), wait_both) => {}
            }
            assert_eq!(store.active.load(Ordering::SeqCst), 2);
        }
        assert_eq!(store.active.load(Ordering::SeqCst), 0);
        assert!(store.opened.lock().unwrap().iter().all(|u| u != "mem://1983_pg/s2.tif"));
    }

    #[tokio::test]
    async fn planes_mosaic_last_asset_absent_as_respects_source_nodata_1902() {
        let tile = TileCoord { z: 4, x: 5, y: 6 };
        let (minx, miny, maxx, maxy) = tile_bounds_3857(tile);
        let bbox = [minx, miny, maxx, maxy];
        let scenes = vec![
            vec!["mem://p_a_data.tif".to_string(), "mem://p_a_qual.tif".to_string()],
            vec!["mem://p_b_data.tif".to_string(), "mem://p_b_qual.tif".to_string()],
        ];
        let mut pt = make_planes_tile(
            vec![
                AssetSpec { name: "data".into(), indexes: Some(vec![1]), expression: None },
                AssetSpec { name: "qual".into(), indexes: Some(vec![1]), expression: None },
            ],
            Window::Tile(make_tile_request(tile.z, tile.x, tile.y, 8, false)),
        );
        pt.selection = Selection::LastBandHigh;

        // Source nodata=-9999 (< -5) selects scene B (42.0); explicit nodata override (-1.0 > -5.0) flips to scene A (100.0).
        for (qual_nodata, nodata_override, expected) in [
            (Some(-9999.0), None, 42.0f32),
            (None, Some(-1.0), 100.0f32),
        ] {
            let mem = MemoryByteStore::new();
            for (uri, nd, val) in [
                ("mem://p_a_data.tif", Some(0.0), 100.0),
                ("mem://p_a_qual.tif", qual_nodata, f64::NAN),
                ("mem://p_b_data.tif", Some(0.0), 42.0),
                ("mem://p_b_qual.tif", qual_nodata, -5.0),
            ] {
                mem.insert(uri.to_string(), make_typed_cog(1, 8, 8, bbox, 3857, SampleType::Float32, nd, |_, _, _| val));
            }
            let tiler = TilerContext::new(mem, 0);
            pt.nodata = nodata_override;
            let (sel, _, _) = pt.mosaic(&tiler, &scenes).await.unwrap().unwrap();
            assert!(sel.values.iter().all(|&v| (v - expected).abs() < 1e-4), "got {:?}", &sel.values[..4]);
        }
    }

    #[tokio::test]
    async fn numeric_mosaic_keeps_a_wide_sample_after_scene_64() {
        let store = MemoryByteStore::new();
        let bbox = [0.0, 0.0, 1.0, 1.0];
        let narrow = "mem://1804_planes_narrow.tif";
        let wide = "mem://1804_planes_wide.tif";
        store.insert(
            narrow,
            make_typed_cog(1, 4, 4, bbox, 4326, SampleType::Uint8, None, |_, _, _| 1.0),
        );
        store.insert(
            wide,
            make_typed_cog(1, 4, 4, bbox, 4326, SampleType::Int32, None, |_, _, _| 16_777_217.0),
        );
        let tiler = TilerContext::new(store, 4 * 1024 * 1024);
        let mut pt = make_planes_tile(
            vec![AssetSpec {
                name: "data".into(),
                indexes: Some(vec![1]),
                expression: None,
            }],
            make_part_window(bbox, 4, 4, None, false),
        );
        pt.array = true;
        pt.selection = Selection::Highest;
        let mut look = default_look();
        look.asked = Some((OutputFormat::Npy, "application/x-binary"));
        look.return_mask = false;
        for position in [64, 65] {
            let mut scenes = vec![vec![narrow.to_string()]; 65];
            scenes[position - 1] = vec![wide.to_string()];
            let (npy, _) = pt
                .picture(&tiler, &scenes, 4, 4, &look, |st, _| st)
                .await
                .unwrap();
            let start = 10 + usize::from(u16::from_le_bytes(npy[8..10].try_into().unwrap()));
            let header = std::str::from_utf8(&npy[10..start]).unwrap();
            assert!(header.contains("<i4"), "{header}");
            let sample = i32::from_le_bytes(npy[start..start + 4].try_into().unwrap());
            assert_eq!(sample, 16_777_217, "wide scene at position {position}");
        }
    }

    #[tokio::test]
    async fn numeric_first_only_opens_scenes_needed_for_coverage() {
        use crate::mosaic::loader::gated_store::{GateMode, GatedStore};

        let tile = TileCoord { z: 4, x: 5, y: 6 };
        let (west, south, east, north) = tile_bounds_3857(tile);
        let bbox = [west, south, east, north];
        let mem = MemoryByteStore::new();
        let full = "mem://first/full.tif";
        let hole = "mem://first/hole.tif";
        let wide = "mem://first/wide.tif";
        let rear = "mem://first/rear.tif";
        mem.insert(full, make_typed_cog(1, 4, 4, bbox, 3857, SampleType::Uint8, None, |_, _, _| 7.0));
        mem.insert(hole, make_typed_cog(1, 4, 4, bbox, 3857, SampleType::Uint8, Some(0.0), |_, x, _| {
            if x < 2 { 7.0 } else { 0.0 }
        }));
        mem.insert(wide, make_typed_cog(1, 4, 4, bbox, 3857, SampleType::Int32, None, |_, _, _| 16_777_217.0));
        mem.insert(rear, make_typed_cog(1, 4, 4, bbox, 3857, SampleType::Float64, None, |_, _, _| 1.25));

        let mut pt = make_planes_tile(
            vec![AssetSpec { name: "data".into(), indexes: Some(vec![1]), expression: None }],
            Window::Tile(make_tile_request(tile.z, tile.x, tile.y, 4, false)),
        );
        pt.array = true;
        let mut look = default_look();
        look.asked = Some((OutputFormat::Npy, "application/x-binary"));
        look.return_mask = false;

        for (front, descr, filled_right, expected_opens) in [
            (full, "|u1", 7, vec![full]),
            (hole, "<i4", 16_777_217, vec![hole, wide]),
        ] {
            let scenes: Vec<_> = [front, wide, rear].map(|href| vec![href.to_owned()]).into();
            let store = GatedStore::new(mem.clone(), GateMode::Exact(front.into()), None);
            let tiler = TilerContext::new(store.clone(), 0);
            let render = pt.picture(&tiler, &scenes, 4, 4, &look, |st, _| st);
            tokio::pin!(render);
            tokio::select! {
                biased;
                _ = &mut render => panic!("front scene must wait for release"),
                _ = std::future::ready(()) => {}
            }
            assert_eq!(*store.opened.lock().unwrap(), [front]);
            store.release();

            let (npy, _) = render.await.unwrap();
            let start = 10 + usize::from(u16::from_le_bytes(npy[8..10].try_into().unwrap()));
            let header = std::str::from_utf8(&npy[10..start]).unwrap();
            assert!(header.contains(descr), "{header}");
            let sample = |i| {
                if descr == "|u1" {
                    i32::from(npy[start + i])
                } else {
                    let offset = start + i * 4;
                    i32::from_le_bytes(npy[offset..offset + 4].try_into().unwrap())
                }
            };
            assert_eq!((sample(0), sample(2)), (7, filled_right));
            let mut opened = store.opened.lock().unwrap().clone();
            opened.dedup();
            assert_eq!(opened, expected_opens);
        }
    }
}
