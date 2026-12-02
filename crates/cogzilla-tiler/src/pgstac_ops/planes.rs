//! Plane-based mosaic reading, compositing, and picture rendering for pgSTAC routes.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use bytes::Bytes;
use cogzilla_kernel::pixel_selection::{Fold, Selected, Selection};
use cogzilla_kernel::point_expr::Program;
use cogzilla_kernel::{ColorFormula, ColormapName, OutputFormat, ResampleMode};
use cogzilla_proj::{CrsModel, tile_bounds_3857};
use cogzilla_raster::SampleType;
use cogzilla_zonal::PolygonMask;

use crate::block_store::CogBlockStore;
use crate::cog::{TileRequest, TilerContext};
use crate::error::TilerError;
use crate::array_type::{default_rescale_for_dtype, wider_type};
use crate::mosaic::{FoldGpuExt as _, MOSAIC_SCENES_AHEAD, wanted_bands};

use super::encoding::{
    MosaicColormap, encode_picture, npy_array, paint_bands, png_of_16_bits, rescale_byte,
};
use super::warp_io::{
    ResampledPlanesParams, WarpNearestParams, resampled_planes, resampled_planes_f64, warp_nearest,
    warp_nearest_f64,
};
use super::warp_math::{
    AssetSpec, MAX_PART_SIDE, PartSize, WarpPath, band_math, band_math_f64,
    engine_gathers_too_little, fold_within_limits, in_raster_type, in_raster_type_f64, part_dims,
    resize_nearest, warped_resolution,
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
    pub nodata: Option<f32>,
    pub array: bool,
    pub pool: bool,
    pub index: bool,
}

/// The bands one item brings to a tile.
#[derive(Debug)]
pub struct ItemBands {
    pub bands: Vec<Vec<f32>>,
    pub stacked: usize,
    pub integer: bool,
    pub sample_type: SampleType,
    pub widest: SampleType,
}

/// What one asset brings: its planes, its sample type, and whether they are its own numbers.
pub type AssetRead = (Vec<Vec<f32>>, SampleType, bool);

/// `f64` twin of [`ItemBands`] for wide sample types (`int32`, `uint32`, `int64`, `uint64`, `float64`).
struct ItemBandsF64 {
    bands: Vec<Vec<f64>>,
    stacked: usize,
    integer: bool,
    sample_type: SampleType,
    widest: SampleType,
}

type AssetReadF64 = (Vec<Vec<f64>>, SampleType, bool);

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
    pub nodata: Option<f32>,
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

    /// Bands of one raster over the window, each a plane of `f32` on the window's grid.
    pub async fn read<S: CogBlockStore>(
        &self,
        tiler: &TilerContext<S>,
        p: &WindowReadParams<'_>,
    ) -> Result<(Vec<Vec<f32>>, SampleType), TilerError> {
        let WindowReadParams {
            href,
            bands_1based,
            resampling,
            reproject,
            max_values,
            pool,
            nodata,
        } = *p;
        let (bbox, mercator, width, height, size, mask, burn_mask, unscale) = match self {
            Window::Tile(request) => {
                let cog = tiler.open_cog(href).await.map(|c| tiler.store.with_nodata(&c, nodata.map(f64::from)))?;
                let crs = tiler.get_or_build_crs(&cog)?;
                let resample = if matches!(crs, CrsModel::Epsg3857) { resampling } else { reproject };
                let Some(res) = warped_resolution(&crs, &cog, true).filter(|_| resample == ResampleMode::Nearest) else {
                    if nodata.is_some()
                        || !matches!(request.tile_size, 256 | 512)
                        || engine_gathers_too_little(&crs, &cog, resample, request.tile.z)
                    {
                        let full = cog.index.full_res();
                        let wanted = wanted_bands(full.samples_per_pixel, full.extra_samples.len(), bands_1based)?;
                        let (w, s, e, n) = tile_bounds_3857(request.tile);
                        let side = request.tile_size as usize;
                        if wanted.len() * side * side > max_values {
                            return Err(TilerError::BadRequest(format!(
                                "{} bands of an asset are too many to hold for a tile; choose fewer with `bidx`",
                                wanted.len()
                            )));
                        }
                        let planes = match resampled_planes(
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
                            Err(TilerError::NotFound(_)) => vec![vec![f32::NAN; side * side]; wanted.len()],
                            Err(e) => return Err(e),
                        };
                        return Ok((in_raster_type(planes, full.sample_type, request.unscale), full.sample_type));
                    }
                    let (planes, sample_type) = tiler.raster_planes(href, bands_1based, request, resampling, reproject, nodata).await?;
                    return Ok((in_raster_type(planes, sample_type, request.unscale), sample_type));
                };
                let full = cog.index.full_res();
                let wanted = wanted_bands(full.samples_per_pixel, full.extra_samples.len(), bands_1based)?;
                let (w, s, e, n) = tile_bounds_3857(request.tile);
                let side = request.tile_size as usize;
                if wanted.len() * side * side > max_values {
                    return Err(TilerError::BadRequest(format!(
                        "{} bands of an asset are too many to hold for a tile; choose fewer with `bidx`",
                        wanted.len()
                    )));
                }
                let own = |span: f64| ((span / res).round() as u64).max(1);
                let read = warp_nearest(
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
                return Ok((planes, full.sample_type));
            }
            Window::Part { bbox, mercator, width, height, size, mask, burn_mask, unscale } => {
                (*bbox, *mercator, *width, *height, *size, mask, *burn_mask, *unscale)
            }
        };
        let cog = tiler.open_cog(href).await.map(|c| tiler.store.with_nodata(&c, nodata.map(f64::from)))?;
        let full = cog.index.full_res();
        let sample_type = full.sample_type;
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
            let mut planes: Vec<Vec<f32>> = if resample != ResampleMode::Nearest {
                match resampled_planes(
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
                    Ok(planes) => in_raster_type(planes, sample_type, unscale),
                    Err(TilerError::NotFound(_)) => vec![vec![f32::NAN; out.0 * out.1]; wanted.len()],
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
                let read = match warp_nearest(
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
                    Err(TilerError::NotFound(_)) => vec![vec![f32::NAN; own.0 * own.1]; all],
                    Err(e) => return Err(e),
                };
                let mut planes: Vec<Vec<f32>> = Vec::with_capacity(wanted.len());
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
                            *v = f32::NAN;
                        }
                    }
                }
            }
            return Ok((planes, sample_type));
        }
        let shape = mask.as_ref().map(|(mask, _)| mask.as_ref());
        let planes = resampled_planes(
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
        Ok((in_raster_type(planes, sample_type, unscale), sample_type))
    }

    /// `f64` twin of [`Self::read`], preserving full precision for wide rasters.
    pub async fn read_f64<S: CogBlockStore>(
        &self,
        tiler: &TilerContext<S>,
        p: &WindowReadParams<'_>,
    ) -> Result<(Vec<Vec<f64>>, SampleType), TilerError> {
        let WindowReadParams {
            href,
            bands_1based,
            resampling,
            reproject,
            max_values,
            pool,
            nodata,
        } = *p;
        let (bbox, mercator, width, height, size, mask, burn_mask, unscale) = match self {
            Window::Tile(request) => {
                let cog = tiler.open_cog(href).await.map(|c| tiler.store.with_nodata(&c, nodata.map(f64::from)))?;
                let crs = tiler.get_or_build_crs(&cog)?;
                let resample = if matches!(crs, CrsModel::Epsg3857) { resampling } else { reproject };
                let full = cog.index.full_res();
                let wanted = wanted_bands(full.samples_per_pixel, full.extra_samples.len(), bands_1based)?;
                let (w, s, e, n) = tile_bounds_3857(request.tile);
                let side = request.tile_size as usize;
                if wanted.len() * side * side > max_values {
                    return Err(TilerError::BadRequest(format!(
                        "{} bands of an asset are too many to hold for a tile; choose fewer with `bidx`",
                        wanted.len()
                    )));
                }
                if let Some(res) = warped_resolution(&crs, &cog, true).filter(|_| resample == ResampleMode::Nearest) {
                    let own = |span: f64| ((span / res).round() as u64).max(1);
                    let read = warp_nearest_f64(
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
                    return Ok((planes, full.sample_type));
                }
                let planes = match resampled_planes_f64(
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
                    Err(TilerError::NotFound(_)) => vec![vec![f64::NAN; side * side]; wanted.len()],
                    Err(e) => return Err(e),
                };
                return Ok((in_raster_type_f64(planes, full.sample_type, request.unscale), full.sample_type));
            }
            Window::Part { bbox, mercator, width, height, size, mask, burn_mask, unscale } => {
                (*bbox, *mercator, *width, *height, *size, mask, *burn_mask, *unscale)
            }
        };
        let cog = tiler.open_cog(href).await.map(|c| tiler.store.with_nodata(&c, nodata.map(f64::from)))?;
        let full = cog.index.full_res();
        let sample_type = full.sample_type;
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
            let mut planes: Vec<Vec<f64>> = if resample != ResampleMode::Nearest {
                match resampled_planes_f64(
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
                    Ok(planes) => in_raster_type_f64(planes, sample_type, unscale),
                    Err(TilerError::NotFound(_)) => vec![vec![f64::NAN; out.0 * out.1]; wanted.len()],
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
                let read = match warp_nearest_f64(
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
                    Err(TilerError::NotFound(_)) => vec![vec![f64::NAN; own.0 * own.1]; all],
                    Err(e) => return Err(e),
                };
                let mut planes: Vec<Vec<f64>> = Vec::with_capacity(wanted.len());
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
                            *v = f64::NAN;
                        }
                    }
                }
            }
            return Ok((planes, sample_type));
        }
        let shape = mask.as_ref().map(|(mask, _)| mask.as_ref());
        let planes = resampled_planes_f64(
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
        Ok((in_raster_type_f64(planes, sample_type, unscale), sample_type))
    }
}

impl PlanesTile {
    pub async fn asset<S: CogBlockStore>(
        &self,
        tiler: &TilerContext<S>,
        href: &str,
        spec: &AssetSpec,
    ) -> Result<AssetRead, TilerError> {
        let wanted: &[u16] = match (&spec.expression, &spec.indexes) {
            (None, Some(indexes)) => indexes,
            _ => &[],
        };
        let (planes, sample_type) = self
            .window
            .read(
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
            )
            .await?;
        let planes = match &spec.expression {
            Some(expression) => band_math(expression, &planes)?,
            None => planes,
        };
        if self.as_band && planes.len() != 1 {
            return Err(TilerError::BadRequest("Can't use `asset_as_band` for multibands asset".into()));
        }
        Ok((planes, sample_type, spec.expression.is_none()))
    }

    pub async fn item<S: CogBlockStore>(&self, tiler: &TilerContext<S>, hrefs: &[String]) -> Result<ItemBands, TilerError> {
        let mut reads: Vec<Reading<'_, AssetRead>> = Vec::with_capacity(hrefs.len());
        for (href, spec) in hrefs.iter().zip(&self.assets) {
            reads.push(Box::pin(self.asset(tiler, href, spec)));
        }
        let parts = futures_util::future::try_join_all(reads).await?;
        let sample_type = parts.first().map_or(SampleType::Uint8, |(_, st, _)| *st);
        let widest = parts.iter().map(|(_, st, _)| *st).reduce(wider_type).unwrap_or(sample_type);
        let integer = self.expression.is_none()
            && !self.window.unscale()
            && parts.iter().all(|(_, st, own)| *own && !matches!(st, SampleType::Float32 | SampleType::Float64));
        let stacked: usize = parts.iter().map(|(planes, _, _)| planes.len()).sum();
        if stacked > MAX_BANDS_PER_ITEM {
            return Err(TilerError::BadRequest(format!(
                "{stacked} bands per item are too many for a tile (at most {MAX_BANDS_PER_ITEM}); choose bands with `bidx`"
            )));
        }
        let mut bands: Vec<Vec<f32>> = parts.into_iter().flat_map(|(planes, _, _)| planes).collect();
        if let Some(expression) = &self.expression {
            bands = band_math(expression, &bands)?;
        }
        Ok(ItemBands { bands, stacked, integer, sample_type, widest })
    }

    pub async fn mosaic<S: CogBlockStore>(
        &self,
        tiler: &TilerContext<S>,
        scenes: &[Vec<String>],
    ) -> Result<Option<(Selected, SampleType, SampleType)>, TilerError> {
        use futures_util::StreamExt;
        let pixels = self.window.pixels();
        let mut reading: futures_util::stream::FuturesOrdered<Reading<'_, ItemBands>> =
            futures_util::stream::FuturesOrdered::new();
        let mut next = 0;
        let mut fold: Option<(Fold, SampleType, SampleType)> = None;
        let small = matches!(self.window, Window::Tile(_)) && pixels <= 512 * 512;
        let mut ahead = if small { MOSAIC_SCENES_AHEAD } else { 1 };
        loop {
            while reading.len() < ahead && next < scenes.len() {
                reading.push_back(Box::pin(self.item(tiler, &scenes[next])));
                next += 1;
            }
            let Some(item) = reading.next().await else {
                break;
            };
            let item = item?;
            if !small {
                ahead = (2 * MAX_PLANE_VALUES / (item.stacked.max(item.bands.len()).max(1) * pixels).max(1))
                    .clamp(1, MOSAIC_SCENES_AHEAD);
            }
            let (fold, _, _) = match &mut fold {
                Some(fold) => fold,
                None => {
                    let bands = item.bands.len();
                    if bands == 0 || (self.selection.by_last_band() && bands < 2) {
                        return Err(TilerError::BadRequest(
                            "pixel_selection by the last band needs at least two bands".into(),
                        ));
                    }
                    let new = fold_within_limits::<f32>(
                        self.selection,
                        self.quality_expr.as_deref(),
                        scenes.len(),
                        bands,
                        pixels,
                        item.integer,
                        true,
                    )?;
                    fold.insert((new.absent_as(self.nodata.unwrap_or(0.0)), item.sample_type, item.widest))
                }
            };
            if item.bands.len() != fold.bands() {
                return Err(TilerError::BadRequest(
                    "the items under the tile do not have the same number of bands".into(),
                ));
            }
            fold.add(item.bands.iter().flatten().copied());
            let left = match self.selection {
                Selection::Count => 1,
                method if method.by_last_band() => fold.bands() - 1,
                _ => fold.bands(),
            };
            if fold.is_done() || (left > 3 && !self.array) {
                break;
            }
        }
        let (w, h) = self.window.dims();
        Ok(fold.and_then(|(fold, sample_type, widest)| {
            fold.try_gpu_composite(tiler, w, h)
                .or_else(|| fold.finish())
                .map(|selected| (selected, sample_type, widest))
        }))
    }

    async fn asset_f64<S: CogBlockStore>(
        &self,
        tiler: &TilerContext<S>,
        href: &str,
        spec: &AssetSpec,
    ) -> Result<AssetReadF64, TilerError> {
        let wanted: &[u16] = match (&spec.expression, &spec.indexes) {
            (None, Some(indexes)) => indexes,
            _ => &[],
        };
        let (planes, sample_type) = self
            .window
            .read_f64(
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
            )
            .await?;
        let planes = match &spec.expression {
            Some(expression) => band_math_f64(expression, &planes)?,
            None => planes,
        };
        if self.as_band && planes.len() != 1 {
            return Err(TilerError::BadRequest("Can't use `asset_as_band` for multibands asset".into()));
        }
        Ok((planes, sample_type, spec.expression.is_none()))
    }

    async fn item_f64<S: CogBlockStore>(&self, tiler: &TilerContext<S>, hrefs: &[String]) -> Result<ItemBandsF64, TilerError> {
        let mut reads: Vec<Reading<'_, AssetReadF64>> = Vec::with_capacity(hrefs.len());
        for (href, spec) in hrefs.iter().zip(&self.assets) {
            reads.push(Box::pin(self.asset_f64(tiler, href, spec)));
        }
        let parts = futures_util::future::try_join_all(reads).await?;
        let sample_type = parts.first().map_or(SampleType::Uint8, |(_, st, _)| *st);
        let widest = parts.iter().map(|(_, st, _)| *st).reduce(wider_type).unwrap_or(sample_type);
        let integer = self.expression.is_none()
            && !self.window.unscale()
            && parts.iter().all(|(_, st, own)| *own && !matches!(st, SampleType::Float32 | SampleType::Float64));
        let stacked: usize = parts.iter().map(|(planes, _, _)| planes.len()).sum();
        if stacked > MAX_BANDS_PER_ITEM {
            return Err(TilerError::BadRequest(format!(
                "{stacked} bands per item are too many for a tile (at most {MAX_BANDS_PER_ITEM}); choose bands with `bidx`"
            )));
        }
        let mut bands: Vec<Vec<f64>> = parts.into_iter().flat_map(|(planes, _, _)| planes).collect();
        if let Some(expression) = &self.expression {
            bands = band_math_f64(expression, &bands)?;
        }
        Ok(ItemBandsF64 { bands, stacked, integer, sample_type, widest })
    }

    async fn mosaic_f64<S: CogBlockStore>(
        &self,
        tiler: &TilerContext<S>,
        scenes: &[Vec<String>],
    ) -> Result<Option<(Selected<f64>, SampleType, SampleType)>, TilerError> {
        use futures_util::StreamExt;
        let pixels = self.window.pixels();
        let mut reading: futures_util::stream::FuturesOrdered<Reading<'_, ItemBandsF64>> =
            futures_util::stream::FuturesOrdered::new();
        let mut next = 0;
        let mut fold: Option<(Fold<f64>, SampleType, SampleType)> = None;
        let small = matches!(self.window, Window::Tile(_)) && pixels <= 512 * 512;
        let mut ahead = if small { MOSAIC_SCENES_AHEAD } else { 1 };
        loop {
            while reading.len() < ahead && next < scenes.len() {
                reading.push_back(Box::pin(self.item_f64(tiler, &scenes[next])));
                next += 1;
            }
            let Some(item) = reading.next().await else {
                break;
            };
            let item = item?;
            if !small {
                ahead = (2 * MAX_PLANE_VALUES / (item.stacked.max(item.bands.len()).max(1) * pixels).max(1))
                    .clamp(1, MOSAIC_SCENES_AHEAD);
            }
            let (fold, _, widest_acc) = match &mut fold {
                Some(fold) => fold,
                None => {
                    let bands = item.bands.len();
                    if bands == 0 || (self.selection.by_last_band() && bands < 2) {
                        return Err(TilerError::BadRequest(
                            "pixel_selection by the last band needs at least two bands".into(),
                        ));
                    }
                    let new = fold_within_limits::<f64>(
                        self.selection,
                        self.quality_expr.as_deref(),
                        scenes.len(),
                        bands,
                        pixels,
                        item.integer,
                        true,
                    )?;
                    fold.insert((new.absent_as(self.nodata.map_or(0.0, f64::from)), item.sample_type, item.widest))
                }
            };
            *widest_acc = wider_type(*widest_acc, item.widest);
            if item.bands.len() != fold.bands() {
                return Err(TilerError::BadRequest(
                    "the items under the tile do not have the same number of bands".into(),
                ));
            }
            fold.add(item.bands.iter().flatten().copied());
            let left = match self.selection {
                Selection::Count => 1,
                method if method.by_last_band() => fold.bands() - 1,
                _ => fold.bands(),
            };
            if fold.is_done() || (left > 3 && !self.array) {
                break;
            }
        }
        Ok(fold.and_then(|(fold, sample_type, widest)| {
            fold.finish().map(|selected| (selected, sample_type, widest))
        }))
    }

    async fn first_scene_needs_f64<S: CogBlockStore>(
        &self,
        tiler: &TilerContext<S>,
        scenes: &[Vec<String>],
    ) -> bool {
        let Some(first) = scenes.first() else {
            return false;
        };
        for href in first {
            if let Ok(cog) = tiler.open_cog(href).await
                && cog.index.full_res().sample_type.needs_f64()
            {
                return true;
            }
        }
        false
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
        if let (Some((OutputFormat::Npy, content_type)), false) = (look.asked, shown)
            && !self.window.unscale()
            && self.first_scene_needs_f64(tiler, scenes).await
            && let Some((selected, _sample_type, widest)) = self.mosaic_f64(tiler, scenes).await?
        {
            let math = self.expression.is_some() || self.assets.iter().any(|a| a.expression.is_some());
            let kind = resolve_kind(widest, math);
            return Ok((
                cogzilla_kernel::encode_npy_typed_f64(
                    &selected.values,
                    selected.bands,
                    height,
                    width,
                    kind,
                    self.nodata.map(f64::from),
                    look.return_mask,
                ),
                content_type,
            ));
        }
        let mut formula = look.formula;
        let (rgba, bands, full) = match self.mosaic(tiler, scenes).await? {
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
                if look.custom.is_some() && selected.bands != 1 {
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
                    return Ok((npy_array(&selected.values, selected.bands, width, height, kind, look.return_mask, self.nodata), content_type));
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
