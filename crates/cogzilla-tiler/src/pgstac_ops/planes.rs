//! Plane-based mosaic reading, compositing, and picture rendering for pgSTAC routes.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use bytes::Bytes;
use cogzilla_kernel::pixel_selection::{Sample, Selected, Selection};
use cogzilla_kernel::point_expr::NumexprProgram as Program;
use cogzilla_kernel::{ColorFormula, ColormapName, OutputFormat, ResampleMode};
use cogzilla_proj::{CrsModel, tile_bounds_3857};
use cogzilla_raster::SampleType;
use cogzilla_zonal::PolygonMask;

use crate::array_type::{DtypeRule, default_rescale_for_dtype};
use crate::block_store::CogBlockStore;
use crate::cog::{TileRequest, TilerContext};
use crate::error::TilerError;
use crate::mosaic::fold::{FoldStep, OpenFold, initial_mosaic_ahead, ramp_mosaic_ahead};
use crate::mosaic::loader::{OrderedLoads, headers::MosaicHeaders};
use crate::mosaic::{MOSAIC_SCENES_AHEAD, wanted_bands};

use super::encoding::{
    MosaicColormap, encode_picture, npy_array, paint_bands, png_of_16_bits, rescale_byte,
};
use super::warp_io::{
    PlaneFloat, ResampledPlanesParams, WarpNearestParams, resampled_planes_typed,
    warp_nearest_typed,
};
use super::warp_math::{
    AssetSpec, FoldMemory, MAX_PART_SIDE, PartSize, WarpPath, create_fold,
    engine_gathers_too_little, part_dims, resize_nearest, warped_resolution,
};

/// The most values, bands times pixels, one item's assets may be read into for an image.
pub const MAX_PLANE_VALUES: usize = 64 * 1024 * 1024;

/// The most bands the assets of one item may stack up to on a tile.
pub const MAX_BANDS_PER_ITEM: usize = 32;

/// A polygon an image is cut to, and which of the picture's pixels are inside it once computed.
pub type PartMask = (Arc<PolygonMask>, tokio::sync::OnceCell<Vec<bool>>);

/// Burn callback turning a WGS84 [`PolygonMask`] into a boolean inside-mask on an output grid.
pub type BurnMaskFn =
    fn(&PolygonMask, [f64; 4], (usize, usize), bool) -> Result<Vec<bool>, TilerError>;

/// What a mosaic of planes is read over.
#[derive(Debug)]
#[allow(clippy::large_enum_variant)]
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

pub(super) fn apply_exclusion_mask<T: Copy>(values: &mut [T], inside: &[bool], nan: T) {
    for (value, &keep) in values.iter_mut().zip(inside) {
        if !keep {
            *value = nan;
        }
    }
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
            href,
            bands_1based,
            resampling,
            reproject,
            max_values,
            pool,
            nodata,
        } = *p;
        let cog = headers.open(tiler, href, nodata).await?;
        let source_nodata = cog
            .index
            .nodata_f64
            .or_else(|| cog.index.nodata.map(f64::from));
        let full = cog.index.full_res();
        let sample_type = full.sample_type;
        let (bbox, mercator, width, height, size, mask, burn_mask, unscale) = match self {
            Window::Tile(request) => {
                let crs = tiler.get_or_build_crs(&cog)?;
                let resample = if matches!(crs, CrsModel::WEB_MERCATOR) {
                    resampling
                } else {
                    reproject
                };
                let wanted = wanted_bands(
                    full.samples_per_pixel,
                    full.extra_samples.len(),
                    bands_1based,
                )?;
                let [w, s, e, n] = tile_bounds_3857(request.tile).to_array();
                let side = request.tile_size as usize;
                let Some(res) = warped_resolution(&crs, &cog, true)
                    .filter(|_| resample == ResampleMode::Nearest)
                else {
                    if T::USE_RASTER_PLANES_FAST_PATH
                        && nodata.is_none()
                        && matches!(request.tile_size, 256 | 512)
                        && !engine_gathers_too_little(&crs, &cog, resample, request.tile.z)
                    {
                        let (planes, sample_type) = tiler
                            .raster_planes(
                                href,
                                bands_1based,
                                request,
                                resampling,
                                reproject,
                                nodata,
                            )
                            .await?;
                        return Ok((
                            T::in_raster_type(
                                T::from_f32_planes(planes),
                                sample_type,
                                request.unscale,
                            ),
                            sample_type,
                            source_nodata,
                        ));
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
                        Err(TilerError::NotFound(_) | TilerError::OutOfBounds(_)) => {
                            vec![vec![T::NAN; side * side]; wanted.len()]
                        }
                        Err(e) => return Err(e),
                    };
                    return Ok((
                        T::in_raster_type(planes, full.sample_type, request.unscale),
                        full.sample_type,
                        source_nodata,
                    ));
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
                    0,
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
            Window::Part {
                bbox,
                mercator,
                width,
                height,
                size,
                mask,
                burn_mask,
                unscale,
            } => (
                *bbox, *mercator, *width, *height, *size, mask, *burn_mask, *unscale,
            ),
        };
        let wanted = wanted_bands(
            full.samples_per_pixel,
            full.extra_samples.len(),
            bands_1based,
        )?;
        let pixels = self.pixels();
        if wanted.len() * pixels > max_values {
            return Err(TilerError::BadRequest(format!(
                "{} bands of an asset at {width}x{height} pixels are too many to hold; pass max_size, or width and height",
                wanted.len()
            )));
        }
        let resample = match tiler.get_or_build_crs(&cog)? {
            CrsModel::WGS84 if !mercator => resampling,
            CrsModel::WEB_MERCATOR if mercator => resampling,
            _ => reproject,
        };
        let lines_or_points = mask
            .as_ref()
            .is_some_and(|(m, _)| !m.lines().is_empty() || !m.points().is_empty());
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
                    Err(TilerError::NotFound(_) | TilerError::OutOfBounds(_)) => {
                        vec![vec![T::NAN; out.0 * out.1]; wanted.len()]
                    }
                    Err(e) => return Err(e),
                }
            } else {
                let crs = tiler.get_or_build_crs(&cog)?;
                let res = warped_resolution(&crs, &cog, mercator).ok_or_else(|| {
                    TilerError::BadRequest("cannot place an asset in WGS84".into())
                })?;
                let native = part_dims(
                    PartSize::Query {
                        max_size: None,
                        width: None,
                        height: None,
                    },
                    bbox,
                    res,
                );
                let (w, h) = part_dims(size, bbox, res);
                let all = usize::from(full.samples_per_pixel);
                let own = if w > u64::from(MAX_PART_SIDE)
                    || h > u64::from(MAX_PART_SIDE)
                    || all as u64 * w * h > max_values as u64
                {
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
                    0,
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
                    Err(TilerError::NotFound(_) | TilerError::OutOfBounds(_)) => {
                        vec![vec![T::NAN; own.0 * own.1]; all]
                    }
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
                    apply_exclusion_mask(plane, inside, T::NAN);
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
        Ok((
            T::in_raster_type(planes, sample_type, unscale),
            sample_type,
            source_nodata,
        ))
    }

    /// Bands of one raster over the window, each a plane of `f32` on the window's grid.
    pub async fn read<S: CogBlockStore>(
        &self,
        tiler: &TilerContext<S>,
        p: &WindowReadParams<'_>,
    ) -> Result<(Vec<Vec<f32>>, SampleType), TilerError> {
        self.read_typed::<f32, S>(tiler, p, &MosaicHeaders::default())
            .await
            .map(|(p, st, _)| (p, st))
    }

    /// `f64` twin of [`Self::read`], preserving full precision for wide rasters.
    pub async fn read_f64<S: CogBlockStore>(
        &self,
        tiler: &TilerContext<S>,
        p: &WindowReadParams<'_>,
    ) -> Result<(Vec<Vec<f64>>, SampleType), TilerError> {
        self.read_typed::<f64, S>(tiler, p, &MosaicHeaders::default())
            .await
            .map(|(p, st, _)| (p, st))
    }
}

impl PlanesTile {
    /// The type an array of this job is written in: `widest` read, or what band math makes of it.
    pub fn array_kind(&self, widest: SampleType, math: bool) -> SampleType {
        let math_of = || {
            self.expression
                .iter()
                .chain(self.assets.iter().filter_map(|a| a.expression.as_ref()))
        };
        crate::array_type::ArrayRule::Selection {
            unscale: self.window.unscale(),
            selection: self.selection,
            index: self.index,
        }
        .kind_with_exprs(&[widest], math.then(math_of))
        .unwrap_or(widest)
    }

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
        super::warp_math::validate_asset_as_band(self.as_band, planes.len())?;
        Ok((
            (planes, sample_type, spec.expression.is_none()),
            source_nodata,
        ))
    }

    pub async fn asset<S: CogBlockStore>(
        &self,
        tiler: &TilerContext<S>,
        href: &str,
        spec: &AssetSpec,
    ) -> Result<AssetRead, TilerError> {
        self.asset_typed::<f32, S>(tiler, href, spec, &MosaicHeaders::default())
            .await
            .map(|(r, _)| r)
    }

    #[allow(clippy::type_complexity)]
    fn assemble_item<T>(
        &self,
        parts: Vec<(AssetRead<T>, Option<f64>)>,
        eval_math: fn(&str, &[Vec<T>]) -> Result<Vec<Vec<T>>, TilerError>,
    ) -> Result<ItemBands<T>, TilerError> {
        let sample_type = parts
            .first()
            .map_or(SampleType::Uint8, |((_, st, _), _)| *st);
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
        let mut bands: Vec<Vec<T>> = parts
            .into_iter()
            .flat_map(|((planes, _, _), _)| planes)
            .collect();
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
        let mut reads: Vec<Reading<'_, (AssetRead<T>, Option<f64>)>> =
            Vec::with_capacity(hrefs.len());
        for (href, spec) in hrefs.iter().zip(&self.assets) {
            reads.push(Box::pin(
                self.asset_typed::<T, S>(tiler, href, spec, headers),
            ));
        }
        let parts = futures_util::future::try_join_all(reads).await?;
        self.assemble_item(parts, T::eval_band_math)
    }

    pub async fn item<S: CogBlockStore>(
        &self,
        tiler: &TilerContext<S>,
        hrefs: &[String],
    ) -> Result<ItemBands, TilerError> {
        self.item_typed::<f32, S>(tiler, hrefs, &MosaicHeaders::default())
            .await
    }

    async fn mosaic_items<T, F, I>(
        &self,
        mut memory: FoldMemory<'_>,
        items: I,
        max_read_ahead: usize,
        finish: impl FnOnce(
            crate::mosaic::fold::ClosedFold<T>,
        ) -> Option<(Selected<T>, SampleType, SampleType)>,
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
                    (2 * MAX_PLANE_VALUES
                        / (item.stacked.max(item.bands.len()).max(1) * pixels).max(1))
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
                        let new = create_fold::<T>(
                            self.selection,
                            self.quality_expr.as_deref(),
                            scene_count,
                            bands,
                            score_bands,
                            pixels,
                            true,
                            &mut memory,
                        )?;
                        OpenFold::new(new, item.sample_type, item.dtype_rule)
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
                let step = if self.selection.by_last_band() {
                    let absent = self.nodata.or(item.source_nodata).unwrap_or(0.0);
                    open.push_last_band_scene(
                        item.bands.iter().flatten().copied(),
                        item.dtype_rule,
                        item.integer,
                        T::from_f64(absent),
                        None,
                    )
                } else if let Some(ref sb) = item.score_bands {
                    open.push_scene_with_score_slices(
                        item.bands.iter().flatten().copied(),
                        sb,
                        item.dtype_rule,
                        item.integer,
                    )
                } else {
                    open.push_scene(
                        item.bands.iter().flatten().copied(),
                        item.dtype_rule,
                        item.integer,
                    )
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
        let mut result = fold_step.map(FoldStep::into_closed).and_then(finish);
        // Count turns missing observations into valid zeros, including outside the cutline.
        if self.selection == Selection::Count
            && let Some((selected, _, _)) = &mut result
            && let Window::Part {
                mask: Some((mask, inside)),
                burn_mask,
                bbox,
                mercator,
                width,
                height,
                ..
            } = &self.window
        {
            let inside = inside
                .get_or_try_init(|| async {
                    burn_mask(mask, *bbox, (*width as usize, *height as usize), *mercator)
                })
                .await?;
            apply_exclusion_mask(&mut selected.values, inside, T::NAN);
        }
        Ok(result)
    }

    pub async fn mosaic<S: CogBlockStore>(
        &self,
        tiler: &TilerContext<S>,
        scenes: &[Vec<String>],
    ) -> Result<Option<(Selected, SampleType, SampleType)>, TilerError> {
        self.mosaic_f32(
            tiler,
            scenes,
            &MosaicHeaders::default(),
            MOSAIC_SCENES_AHEAD,
        )
        .await
    }

    async fn mosaic_f32<S: CogBlockStore>(
        &self,
        tiler: &TilerContext<S>,
        scenes: &[Vec<String>],
        headers: &MosaicHeaders,
        max_read_ahead: usize,
    ) -> Result<Option<(Selected, SampleType, SampleType)>, TilerError> {
        let (w, h) = self.window.dims();
        let mut fold_lease = tiler.working_mem.try_acquire(0)?;
        self.mosaic_items(
            FoldMemory::for_context(tiler.working_mem_configured, &mut fold_lease),
            (0..scenes.len()).map(|i| self.item_typed::<f32, S>(tiler, &scenes[i], headers)),
            max_read_ahead,
            |closed| {
                let (selected, sample_type, widest, _) =
                    closed.finish_with_backend(tiler, w, h, false);
                selected.map(|s| (s, sample_type, widest))
            },
        )
        .await
    }

    async fn mosaic_f64<S: CogBlockStore>(
        &self,
        tiler: &TilerContext<S>,
        scenes: &[Vec<String>],
        headers: &MosaicHeaders,
    ) -> Result<Option<(Selected<f64>, SampleType, SampleType)>, TilerError> {
        let mut fold_lease = tiler.working_mem.try_acquire(0)?;
        self.mosaic_items(
            FoldMemory::for_context(tiler.working_mem_configured, &mut fold_lease),
            (0..scenes.len()).map(|i| self.item_typed::<f64, S>(tiler, &scenes[i], headers)),
            MOSAIC_SCENES_AHEAD,
            crate::mosaic::fold::ClosedFold::finish_cpu,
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
        let ItemBands {
            bands,
            score_bands,
            stacked,
            integer,
            sample_type,
            widest,
            dtype_rule,
            source_nodata,
        } = self.item_typed::<f32, S>(tiler, used, &headers).await?;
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
            if Program::parse(expression, usize::from(u16::MAX)).is_ok_and(|p| !p.arithmetic_only())
            {
                return Err(TilerError::BadRequest(format!(
                    "expression '{expression}' is read on points and statistics; pictures and arrays take arithmetic and the functions of one argument"
                )));
            }
        }
        let pixels = width * height;
        let shown = !look.rescale.is_empty()
            || look.mapped
            || look.custom.is_some()
            || look.formula.is_some();
        let raw_npy = match look.asked {
            Some((OutputFormat::Npy, content_type)) if !shown && !self.window.unscale() => {
                Some(content_type)
            }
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
                let mut fold_lease = tiler.working_mem.try_acquire(0)?;
                self.mosaic_items(
                    FoldMemory::for_context(tiler.working_mem_configured, &mut fold_lease),
                    (0..scenes.len()).map(|i| self.first_item(tiler, &scenes[i])),
                    1,
                    crate::mosaic::fold::ClosedFold::finish_cpu,
                )
                .await?
            } else if headers.needs_f64() {
                self.mosaic_f64(tiler, scenes, &headers).await?
            } else {
                None
            };
            if let Some((selected, _sample_type, widest)) = selected {
                let math =
                    self.expression.is_some() || self.assets.iter().any(|a| a.expression.is_some());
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
        let (rgba, bands) = match self
            .mosaic_f32(tiler, scenes, &headers, max_read_ahead)
            .await?
        {
            None => (vec![0u8; pixels * 4], 1),
            Some((selected, sample_type, widest)) => {
                let math =
                    self.expression.is_some() || self.assets.iter().any(|a| a.expression.is_some());
                let default = match (math, selected.bands) {
                    (false, bands) => default_rescale_for_dtype(sample_type, bands == 1),
                    (true, 3) => default_rescale_for_dtype(widest, false),
                    (true, _) => (-1.0, 1.0),
                };
                let per_band = selected.values.len() / selected.bands.max(1);
                if (look.custom.is_some() || look.mapped) && selected.bands != 1 {
                    return Err(TilerError::BadRequest("Source data must be 1 band".into()));
                }
                let shown = !look.rescale.is_empty()
                    || look.mapped
                    || look.custom.is_some()
                    || look.formula.is_some();
                if let (Some((OutputFormat::Png, content_type)), false, 1..=4) = (
                    look.asked,
                    shown,
                    selected.bands + usize::from(look.return_mask),
                ) && matches!(
                    resolve_kind(widest, math),
                    SampleType::Uint12 | SampleType::Uint16
                ) {
                    return Ok((
                        png_of_16_bits(
                            &selected.values,
                            selected.bands,
                            width,
                            height,
                            look.return_mask,
                        ),
                        content_type,
                    ));
                }
                if let (
                    Some((
                        OutputFormat::Jxl {
                            intent: cogzilla_kernel::JxlIntent::Scientific,
                            ..
                        },
                        content_type,
                    )),
                    false,
                ) = (look.asked, shown)
                {
                    let kind = resolve_kind(widest, math);
                    if let Some(bytes) = encode_planes_scientific_jxl(
                        &selected.values,
                        selected.bands,
                        width,
                        height,
                        kind,
                        look.return_mask,
                        self.nodata,
                    )? {
                        return Ok((bytes, content_type));
                    }
                }
                if let (Some((OutputFormat::Npy, content_type)), false) = (look.asked, shown) {
                    let kind = resolve_kind(widest, math);
                    return Ok((
                        npy_array(
                            &selected.values,
                            selected.bands,
                            width,
                            height,
                            kind,
                            look.return_mask,
                            self.nodata.map(|v| v as f32),
                        ),
                        content_type,
                    ));
                }
                if matches!(look.asked, Some((OutputFormat::Npy, _)))
                    && !look.mapped
                    && look.custom.is_none()
                    && look.formula.is_none()
                {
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
                            plane.iter().map(move |v| {
                                if v.is_nan() {
                                    f32::NAN
                                } else {
                                    f32::from(rescale_byte(*v, min, max))
                                }
                            })
                        })
                        .collect();
                    let content_type = look.asked.map_or("application/x-binary", |(_, ct)| ct);
                    return Ok((
                        npy_array(
                            &values,
                            selected.bands,
                            width,
                            height,
                            SampleType::Uint8,
                            look.return_mask,
                            None,
                        ),
                        content_type,
                    ));
                }
                let before_map = formula
                    .filter(|_| selected.bands == 1 && (look.mapped || look.custom.is_some()));
                if before_map.is_some() {
                    formula = None;
                }
                let rgba = paint_bands(&selected, pixels, look.rescale, default, look.colormap, look.custom, before_map).map_err(|bands| {
                    let driver = match look.asked {
                        Some((OutputFormat::Jpeg { .. }, _)) => "JPEG",
                        Some((OutputFormat::Webp { .. }, _)) => "WEBP",
                        Some((OutputFormat::Avif { .. }, _)) => "AVIF",
                        Some((OutputFormat::Jxl { .. }, _)) => "JXL",
                        Some(_) => "PNG",
                        None if (0..per_band).all(|i| selected.values.iter().skip(i).step_by(per_band).any(|v| !v.is_nan())) => "JPEG",
                        None => "PNG",
                    };
                    TilerError::BadRequest(format!(
                        "Could not encode array of shape ({bands},{height},{width}) and of datatype `uint8` using {driver} driver"
                    ))
                })?;
                (rgba, selected.bands)
            }
        };
        let grey = bands == 1 && !look.mapped && look.custom.is_none();
        if let Some((OutputFormat::Npy, content_type)) = look.asked {
            let mut rgba = rgba;
            if let Some(formula) = formula {
                formula.apply_rgba(
                    rgba.as_chunks_mut::<4>().0,
                    cogzilla_kernel::color_formula::Transparent::Skip,
                );
            }
            let shown = if grey { 1 } else { 3 };
            let mut values = Vec::with_capacity(shown * pixels);
            for band in 0..shown {
                values.extend(rgba.chunks_exact(4).map(|p| {
                    if p[3] == 0 {
                        f32::NAN
                    } else {
                        f32::from(p[band])
                    }
                }));
            }
            return Ok((
                npy_array(
                    &values,
                    shown,
                    width,
                    height,
                    SampleType::Uint8,
                    look.return_mask,
                    None,
                ),
                content_type,
            ));
        }
        encode_picture(
            rgba,
            width,
            height,
            crate::encode::EncodePictureOptions {
                formula,
                asked: look.asked,
                two_band: bands == 2,
                jpeg_quality: look.jpeg_quality,
                return_mask: look.return_mask,
                grey,
            },
        )
    }
}

/// Encode unstyled lossless `PlanesTile` scientific bands (`Uint16`, `Float32`, or multi-band `Uint8`)
/// as Modular JPEG-XL before `paint_bands`. Returns `Ok(None)` for 1/3-band `Uint8` so standard
/// visual lossless 8-bit JXL handles it, and `Err(TilerError::BadRequest)` for wide raw types.
pub(super) fn encode_planes_scientific_jxl(
    values: &[f32],
    bands: usize,
    width: usize,
    height: usize,
    kind: SampleType,
    return_mask: bool,
    nodata: Option<f64>,
) -> Result<Option<Bytes>, TilerError> {
    #[cfg(not(all(feature = "jxl-encode", not(target_arch = "wasm32"))))]
    {
        let _ = (values, bands, width, height, kind, return_mask, nodata);
        Ok(None)
    }
    #[cfg(all(feature = "jxl-encode", not(target_arch = "wasm32")))]
    {
        use cogzilla_codec::jxl_encode::{
            JxlBitDepth, JxlEncodeOptions, JxlPlanes, encode_jxl_planes,
        };

        let invalid_dimensions = || {
            TilerError::BadRequest(format!(
                "invalid PlanesTile dimensions ({bands},{height},{width}) for JPEG-XL encoding"
            ))
        };
        let w = u32::try_from(width).map_err(|_| invalid_dimensions())?;
        let h = u32::try_from(height).map_err(|_| invalid_dimensions())?;
        let pixels = width
            .checked_mul(height)
            .filter(|&n| n > 0)
            .ok_or_else(invalid_dimensions)?;
        let len = bands
            .checked_mul(pixels)
            .filter(|&n| n > 0)
            .ok_or_else(invalid_dimensions)?;
        let values = values.get(..len).ok_or_else(invalid_dimensions)?;

        match kind {
            SampleType::Uint8 if matches!(bands, 1 | 3) => Ok(None),
            SampleType::Uint8
            | SampleType::Bool
            | SampleType::Uint1
            | SampleType::Uint4
            | SampleType::Uint12
            | SampleType::Uint16 => {
                use crate::output::scientific_jxl::{IntegerDepth, encode_integer_planes};
                if bands + usize::from(return_mask) > 259 {
                    return Err(TilerError::BadRequest(format!(
                        "band count {bands} exceeds JPEG-XL 259-channel limit"
                    )));
                }
                let depth = if kind == SampleType::Uint8 {
                    IntegerDepth::U8
                } else {
                    IntegerDepth::U16
                };
                let refs: Vec<_> = values.chunks_exact(pixels).collect();
                encode_integer_planes(&refs, (w, h), depth, None, return_mask, nodata)
                    .map(|b| Some(Bytes::from(b)))
                    .map_err(|e| TilerError::Io(e.into()))
            }
            SampleType::Int8 | SampleType::Int16 | SampleType::Float16 | SampleType::Float32 => {
                if bands > 259 {
                    return Err(TilerError::BadRequest(format!(
                        "band count {bands} exceeds JPEG-XL 259-channel limit"
                    )));
                }
                let refs: Vec<&[f32]> = (0..bands)
                    .map(|b| &values[b * pixels..(b + 1) * pixels])
                    .collect();
                encode_jxl_planes(
                    JxlPlanes::F32(&refs),
                    w,
                    h,
                    JxlBitDepth::Float32,
                    JxlEncodeOptions::lossless(),
                )
                .map(|b| Some(Bytes::from(b)))
                .map_err(|e| TilerError::Io(e.into()))
            }
            SampleType::Uint32
            | SampleType::Int32
            | SampleType::Uint64
            | SampleType::Int64
            | SampleType::Float64
            | SampleType::CInt16
            | SampleType::CInt32
            | SampleType::CFloat32
            | SampleType::CFloat64 => Err(TilerError::BadRequest(format!(
                "lossless scientific JPEG-XL (.jxl) cannot represent raw `{}` without precision loss; pass `rescale=`/`colormap_name=` or `quality=<1..99>` for visual 8-bit JXL, or use `.tif`/`.npy` for wide numeric output",
                kind.numpy_name()
            ))),
        }
    }
}

#[cfg(test)]
mod tests;
