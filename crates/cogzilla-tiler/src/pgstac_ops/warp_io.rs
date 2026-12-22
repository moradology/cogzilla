//! Native async COG warping and resampled plane reads for pgSTAC mosaics.

use std::sync::Arc;

use cogzilla_io::OpenedCog;
use cogzilla_kernel::{ColormapName, OutputFormat, ResampleMode};
use cogzilla_proj::{CrsModel, mercator_to_lonlat_deg};
use cogzilla_zonal::PolygonMask;

use crate::bbox::{BboxRenderRequest, render_bbox_with_request};
use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::error::TilerError;
use crate::plan::RenderStyle;

use super::warp_math::{
    MAX_PART_SIDE, MAX_WORKING_BYTES, WarpPath, f32s, f64s, gdal_overview_level, nodata_fits,
    row_source_positions, source_cell,
};

/// Parameters for [`warp_nearest`].
#[derive(Debug)]
pub struct WarpNearestParams<'a> {
    pub cog: &'a Arc<OpenedCog>,
    pub crs: &'a CrsModel,
    pub bounds: [f64; 4],
    pub mercator: bool,
    pub size: (usize, usize),
    pub native: (u64, u64),
    pub path: WarpPath,
    pub unscale: bool,
    pub pool: bool,
    pub only: &'a [u16],
    pub every_pixel: bool,
    pub nodata: Option<f64>,
}

struct WarpNearestPrepared {
    tile_lease: cogzilla_rt::WorkingMemoryLease,
    level: usize,
    bands: usize,
    planar: bool,
    tx0: u32,
    ty0: u32,
    grid_w: u32,
    grid_h: u32,
    cells: Vec<(i32, i32)>,
    tiles: Vec<Vec<Option<Arc<cogzilla_codec::DecodedTile>>>>,
    skip: Vec<bool>,
}

async fn prepare_warp_nearest<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    parent_bytes: u64,
    p: &WarpNearestParams<'_>,
) -> Result<Option<WarpNearestPrepared>, TilerError> {
    let WarpNearestParams {
        cog,
        crs,
        bounds,
        mercator,
        size: (width, height),
        native,
        path,
        unscale: _,
        pool,
        only,
        every_pixel,
        nodata,
    } = *p;
    if let (Some(named), Some(ifd)) = (nodata, cog.index.ifds.first())
        && !nodata_fits(named, ifd.sample_type)
    {
        return Err(TilerError::BadRequest(format!(
            "`nodata` of {named} is not a value the raster's samples can hold"
        )));
    }
    let sizes: Vec<(u32, u32)> = cog.index.ifds.iter().map(|i| (i.width, i.height)).collect();
    let (level, (grid_w, grid_h), block) = match path {
        WarpPath::Direct => (
            gdal_overview_level(&sizes, native, (width, height)),
            (width, height),
            width,
        ),
        WarpPath::Blocks => {
            let (full_w, full_h) = sizes.first().copied().unwrap_or((1, 1));
            let reduced: Vec<(u32, u32)> = sizes
                .iter()
                .map(|&(w, h)| {
                    let across = native.0 as f64 / (f64::from(full_w) / f64::from(w.max(1)));
                    let down = native.1 as f64 / (f64::from(full_h) / f64::from(h.max(1)));
                    (((across + 0.5) as u32).max(1), ((down + 0.5) as u32).max(1))
                })
                .collect();
            let level = gdal_overview_level(&reduced, native, (width, height));
            let grid = if level == 0 {
                (native.0 as usize, native.1 as usize)
            } else {
                (reduced[level].0 as usize, reduced[level].1 as usize)
            };
            if grid.0 > 16 * width.max(MAX_PART_SIDE as usize) {
                (
                    gdal_overview_level(&sizes, native, (width, height)),
                    (width, height),
                    width,
                )
            } else {
                (level, grid, grid.0.min(512))
            }
        }
    };
    let ifd = &cog.index.ifds[level];
    let bands = ifd.samples_per_pixel as usize;
    let (dx, dy) = (
        (bounds[2] - bounds[0]) / grid_w as f64,
        (bounds[3] - bounds[1]) / grid_h as f64,
    );

    let cells_bytes = cogzilla_rt::checked_working_bytes(&[width, height, size_of::<(i32, i32)>()])
        .ok_or_else(|| tiler.working_mem.reject_too_large(u64::MAX))?;
    let coordinate_peak = cogzilla_rt::checked_working_bytes(&[grid_w, size_of::<(f64, f64)>()])
        .and_then(|row| cells_bytes.checked_add(row))
        .ok_or_else(|| tiler.working_mem.reject_too_large(u64::MAX))?;
    let check_request_peak = |scratch: u64| -> Result<(), TilerError> {
        let peak = parent_bytes.saturating_add(scratch);
        if peak > tiler.working_mem.limit_bytes() {
            return Err(tiler.working_mem.reject_too_large(peak).into());
        }
        Ok(())
    };
    let probe = crate::work::current_cancel_probe();
    probe.check()?;
    check_request_peak(coordinate_peak)?;
    let coordinate_lease = tiler.working_mem.try_acquire(coordinate_peak)?;
    let (cog_for_cells, crs_for_cells, probe_for_cells) = (cog.clone(), crs.clone(), probe.clone());
    let work = move || -> Result<_, TilerError> {
        let (cog, crs, probe) = (cog_for_cells, crs_for_cells, probe_for_cells);
        probe.check()?;
        let ifd = &cog.index.ifds[level];
        let mut cells: Vec<(i32, i32)> = Vec::with_capacity(width * height);
        let mut row_positions = vec![(0f64, 0f64); grid_w];
        let (mut c0, mut c1, mut r0, mut r1) = (i32::MAX, i32::MIN, i32::MAX, i32::MIN);
        let midpoint = crs.is_geographic().then(|| {
            ifd.pixel_to_crs
                .forward(f64::from(ifd.width) * 0.5, f64::from(ifd.height) * 0.5)
                .0
        });
        let mut worked_row = usize::MAX;
        for j in 0..height {
            probe.check()?;
            let grid_row = if grid_h == height {
                j
            } else {
                ((2 * j + 1) * grid_h / (2 * height)).min(grid_h - 1)
            };
            let lat = bounds[3] - (grid_row as f64 + 0.5) * dy;
            let exact = |i: usize| {
                let across = bounds[0] + (i as f64 + 0.5) * dx;
                if mercator && matches!(crs, CrsModel::WEB_MERCATOR) {
                    return ifd.crs_to_pixel.forward(across, lat);
                }
                let (lon, lat) = if mercator {
                    mercator_to_lonlat_deg(across, lat)
                } else {
                    (across, lat)
                };
                let (x, y) = crs.from_lonlat_deg_raw(lon, lat);
                let x = midpoint.map_or(x, |mid| cogzilla_proj::unwrap_lon_near(x, mid));
                ifd.crs_to_pixel.forward(x, y)
            };
            if grid_row != worked_row {
                row_source_positions(&exact, block, every_pixel, &mut row_positions);
                worked_row = grid_row;
            }
            for i in 0..width {
                let grid_col = if grid_w == width {
                    i
                } else {
                    ((2 * i + 1) * grid_w / (2 * width)).min(grid_w - 1)
                };
                match source_cell(
                    row_positions[grid_col],
                    (ifd.width, ifd.height),
                    every_pixel,
                    || exact(grid_col),
                ) {
                    Some((col, row)) => {
                        (c0, c1, r0, r1) = (c0.min(col), c1.max(col), r0.min(row), r1.max(row));
                        cells.push((col, row));
                    }
                    None => cells.push((-1, -1)),
                }
            }
        }
        Ok((coordinate_lease, cells, c0, c1, r0, r1))
    };
    let (mut tile_lease, cells, c0, c1, r0, r1) = if pool {
        tiler.store.run_heavy_cpu(work).await??
    } else {
        work()?
    };
    let read = |band: usize| only.is_empty() || only.contains(&(band as u16 + 1));
    if c0 > c1 {
        return Ok(None);
    }

    let (tx0, tx1) = (c0 as u32 / ifd.tile_width, c1 as u32 / ifd.tile_width);
    let (ty0, ty1) = (r0 as u32 / ifd.tile_height, r1 as u32 / ifd.tile_height);
    let (grid_w, grid_h) = (tx1 - tx0 + 1, ty1 - ty0 + 1);
    let planar = ifd.planar_config == cogzilla_tiff::PlanarConfig::Planar;
    let fetches = if planar { bands } else { 1 };
    let mut tiles = Vec::with_capacity(fetches);
    let decoded_bands = if planar {
        (0..fetches).filter(|b| !planar || read(*b)).count()
    } else {
        bands
    };
    let held = cogzilla_rt::checked_working_bytes(&[
        decoded_bands,
        grid_w as usize,
        grid_h as usize,
        ifd.tile_width as usize,
        ifd.tile_height as usize,
        if ifd.sample_type.needs_f64() { 8 } else { 4 },
    ])
    .ok_or_else(|| tiler.working_mem.reject_too_large(u64::MAX))?;
    if !tiler.working_mem_configured && planar && held > MAX_WORKING_BYTES as u64 {
        return Err(TilerError::BadRequest(
            "the bands asked for are too many to read at this size; choose fewer with `bidx`"
                .into(),
        ));
    }
    tile_lease.shrink_to(cells_bytes);
    let tile_peak = cells_bytes
        .checked_add(held)
        .ok_or_else(|| tiler.working_mem.reject_too_large(u64::MAX))?;
    check_request_peak(tile_peak)?;
    tile_lease.try_grow_to(tile_peak)?;
    for plane in 0..fetches {
        probe.check()?;
        if planar && !read(plane) {
            tiles.push(Vec::new());
            continue;
        }
        let mut indices = Vec::with_capacity((grid_w * grid_h) as usize);
        for ty in ty0..=ty1 {
            for tx in tx0..=tx1 {
                indices.push(Some(ifd.tile_index(tx, ty, plane as u16) as u32));
            }
        }
        tiles.push(tiler.get_blocks(cog, level, &indices).await?);
    }
    let skip: Vec<bool> = if only.is_empty() {
        Vec::new()
    } else {
        (0..bands).map(|b| !read(b)).collect()
    };
    Ok(Some(WarpNearestPrepared {
        tile_lease,
        level,
        bands,
        planar,
        tx0,
        ty0,
        grid_w,
        grid_h,
        cells,
        tiles,
        skip,
    }))
}

pub(crate) trait PlaneFloat: Copy + Into<f64> + Send + Sync + 'static {
    const NAN: Self;
    const RAW_FORMAT: OutputFormat;
    const USE_RASTER_PLANES_FAST_PATH: bool;
    fn is_nan(self) -> bool;
    fn to_f64(self) -> f64;
    fn from_f64(v: f64) -> Self;
    fn own_nodata(cog: &OpenedCog, own_f64: Option<f64>) -> Option<Self>;
    fn sample_checked(src: &cogzilla_kernel::BandSource<'_>, col: i32, row: i32) -> Self;
    fn decode_raw_plane(raw: &[u8], pixels: usize) -> Result<Vec<Self>, TilerError>;
    fn from_f32_planes(planes: Vec<Vec<f32>>) -> Vec<Vec<Self>>;
    fn in_raster_type(
        planes: Vec<Vec<Self>>,
        sample_type: cogzilla_raster::SampleType,
        unscale: bool,
    ) -> Vec<Vec<Self>>;
    fn eval_band_math(expr: &str, planes: &[Vec<Self>]) -> Result<Vec<Vec<Self>>, TilerError>;
}

impl PlaneFloat for f32 {
    const NAN: Self = f32::NAN;
    const RAW_FORMAT: OutputFormat = OutputFormat::RawF32;
    const USE_RASTER_PLANES_FAST_PATH: bool = true;
    #[inline]
    fn is_nan(self) -> bool {
        f32::is_nan(self)
    }
    #[inline]
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
    #[inline]
    fn from_f64(v: f64) -> Self {
        v as f32
    }
    #[inline]
    fn own_nodata(cog: &OpenedCog, _own_f64: Option<f64>) -> Option<Self> {
        cog.index.nodata.filter(|n| !n.is_nan())
    }
    #[inline]
    fn sample_checked(src: &cogzilla_kernel::BandSource<'_>, col: i32, row: i32) -> Self {
        src.sample_checked(col, row)
    }
    fn decode_raw_plane(raw: &[u8], pixels: usize) -> Result<Vec<Self>, TilerError> {
        if raw.len() != pixels * 4 {
            return Err(TilerError::BadRequest(
                "unexpected array size from the renderer".into(),
            ));
        }
        Ok(f32s(raw))
    }
    fn from_f32_planes(planes: Vec<Vec<f32>>) -> Vec<Vec<Self>> {
        planes
    }
    fn in_raster_type(
        planes: Vec<Vec<Self>>,
        sample_type: cogzilla_raster::SampleType,
        unscale: bool,
    ) -> Vec<Vec<Self>> {
        super::warp_math::in_raster_type(planes, sample_type, unscale)
    }
    fn eval_band_math(expr: &str, planes: &[Vec<Self>]) -> Result<Vec<Vec<Self>>, TilerError> {
        super::warp_math::band_math(expr, planes)
    }
}

impl PlaneFloat for f64 {
    const NAN: Self = f64::NAN;
    const RAW_FORMAT: OutputFormat = OutputFormat::RawF64;
    const USE_RASTER_PLANES_FAST_PATH: bool = false;
    #[inline]
    fn is_nan(self) -> bool {
        f64::is_nan(self)
    }
    #[inline]
    fn to_f64(self) -> f64 {
        self
    }
    #[inline]
    fn from_f64(v: f64) -> Self {
        v
    }
    #[inline]
    fn own_nodata(_cog: &OpenedCog, own_f64: Option<f64>) -> Option<Self> {
        own_f64.filter(|n| !n.is_nan())
    }
    #[inline]
    fn sample_checked(src: &cogzilla_kernel::BandSource<'_>, col: i32, row: i32) -> Self {
        src.sample_f64_checked(col, row)
    }
    fn decode_raw_plane(raw: &[u8], pixels: usize) -> Result<Vec<Self>, TilerError> {
        if raw.len() == pixels * 8 {
            Ok(f64s(raw))
        } else if raw.len() == pixels * 4 {
            Ok(f32s(raw).into_iter().map(f64::from).collect())
        } else {
            Err(TilerError::BadRequest(
                "unexpected array size from the renderer".into(),
            ))
        }
    }
    fn from_f32_planes(planes: Vec<Vec<f32>>) -> Vec<Vec<Self>> {
        planes
            .into_iter()
            .map(|p| p.into_iter().map(f64::from).collect())
            .collect()
    }
    fn in_raster_type(
        planes: Vec<Vec<Self>>,
        sample_type: cogzilla_raster::SampleType,
        unscale: bool,
    ) -> Vec<Vec<Self>> {
        super::warp_math::in_raster_type_f64(planes, sample_type, unscale)
    }
    fn eval_band_math(expr: &str, planes: &[Vec<Self>]) -> Result<Vec<Vec<Self>>, TilerError> {
        super::warp_math::band_math_f64(expr, planes)
    }
}

pub(crate) async fn warp_nearest_typed<T: PlaneFloat, S: CogBlockStore>(
    tiler: &TilerContext<S>,
    parent_bytes: u64,
    p: &WarpNearestParams<'_>,
) -> Result<Vec<Vec<T>>, TilerError> {
    let (width, height) = p.size;
    let Some(prep) = prepare_warp_nearest(tiler, parent_bytes, p).await? else {
        let bands = p.cog.index.full_res().samples_per_pixel as usize;
        let read = |band: usize| p.only.is_empty() || p.only.contains(&(band as u16 + 1));
        return Ok((0..bands)
            .map(|b| {
                if read(b) {
                    vec![T::NAN; width * height]
                } else {
                    Vec::new()
                }
            })
            .collect());
    };
    let probe = crate::work::current_cancel_probe();
    let (cog_for_planes, unscale, nodata, pool) = (p.cog.clone(), p.unscale, p.nodata, p.pool);
    let work = move || {
        let WarpNearestPrepared {
            tile_lease: _tile_lease,
            level,
            bands,
            planar,
            tx0,
            ty0,
            grid_w,
            grid_h,
            cells,
            tiles,
            skip,
        } = prep;
        let cog = cog_for_planes;
        let ifd = &cog.index.ifds[level];
        let own_f64 = cog
            .index
            .nodata_f64
            .or_else(|| cog.index.nodata.map(f64::from));
        let post_nodata = nodata.filter(|&named| {
            !own_f64.is_some_and(|o| o == named || (o.is_nan() && named.is_nan()))
        });
        let block_size = crate::work::CANCEL_BLOCK_PIXELS;
        let mut planes = Vec::with_capacity(bands);
        for band in 0..bands {
            probe.check()?;
            if !skip.is_empty() && skip[band] {
                planes.push(Vec::new());
                continue;
            }
            let blocks: Vec<Option<&cogzilla_codec::DecodedBand>> = if planar {
                tiles[band]
                    .iter()
                    .map(|t| t.as_ref().and_then(|t| t.bands.first()))
                    .collect()
            } else {
                tiles[0]
                    .iter()
                    .map(|t| t.as_ref().and_then(|t| t.bands.get(band)))
                    .collect()
            };
            let mut source = cogzilla_kernel::BandSource::new(
                ifd.width,
                ifd.height,
                ifd.tile_width,
                ifd.tile_height,
                tx0,
                ty0,
                grid_w,
                grid_h,
                &blocks,
            );
            if unscale && post_nodata.is_none() {
                source = source.with_scale_offset_f64(
                    cog.index.band_scale_f64(band),
                    cog.index.band_offset_f64(band),
                );
            }
            let mut plane = Vec::with_capacity(cells.len());
            for block in cells.chunks(block_size) {
                probe.check()?;
                plane.extend(
                    block
                        .iter()
                        .map(|&(col, row)| T::sample_checked(&source, col, row)),
                );
            }
            planes.push(plane);
        }
        if let Some(named) = post_nodata {
            let own = T::own_nodata(&cog, own_f64);
            for plane in planes.iter_mut().filter(|p| !p.is_empty()) {
                for (values, coords) in plane.chunks_mut(block_size).zip(cells.chunks(block_size)) {
                    probe.check()?;
                    for (v, &(col, _)) in values.iter_mut().zip(coords) {
                        if col < 0 {
                            continue;
                        }
                        if let (true, Some(own)) = (v.is_nan(), own) {
                            *v = own;
                        }
                        if v.to_f64() == named {
                            *v = T::NAN;
                        }
                    }
                }
            }
            if unscale {
                for (band, plane) in planes.iter_mut().enumerate() {
                    let (scale, offset) = (
                        cog.index.band_scale_f64(band),
                        cog.index.band_offset_f64(band),
                    );
                    if scale != 1.0 || offset != 0.0 {
                        for block in plane.chunks_mut(block_size) {
                            probe.check()?;
                            for v in block {
                                *v = T::from_f64(v.to_f64() * scale + offset);
                            }
                        }
                    }
                }
            }
        }
        Ok(planes)
    };
    if pool {
        tiler.store.run_heavy_cpu(work).await?
    } else {
        work()
    }
}

/// Every band of one raster on a WGS84 grid, or with `mercator` on a Web Mercator one,
/// read the way GDAL's nearest-neighbour warp reads it.
pub async fn warp_nearest<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    p: &WarpNearestParams<'_>,
) -> Result<Vec<Vec<f32>>, TilerError> {
    warp_nearest_typed::<f32, S>(tiler, 0, p).await
}

/// `f64` twin of [`warp_nearest`], preserving full precision for wide integer (`int32`, `uint32`,
/// `int64`, `uint64`) and `float64` rasters.
pub async fn warp_nearest_f64<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    p: &WarpNearestParams<'_>,
) -> Result<Vec<Vec<f64>>, TilerError> {
    warp_nearest_typed::<f64, S>(tiler, 0, p).await
}

/// Parameters for [`resampled_planes`].
#[derive(Debug)]
pub struct ResampledPlanesParams<'a> {
    pub cog: &'a Arc<OpenedCog>,
    pub bounds: [f64; 4],
    pub mercator: bool,
    pub size: (usize, usize),
    pub bands: &'a [u16],
    pub shape: Option<&'a PolygonMask>,
    pub resample: ResampleMode,
    pub unscale: bool,
    pub nodata: Option<f64>,
}

pub(crate) async fn resampled_planes_typed<T: PlaneFloat, S: CogBlockStore>(
    tiler: &TilerContext<S>,
    p: &ResampledPlanesParams<'_>,
) -> Result<Vec<Vec<T>>, TilerError> {
    let ResampledPlanesParams {
        cog,
        bounds,
        mercator,
        size: (width, height),
        bands,
        shape,
        resample,
        unscale,
        nodata,
    } = *p;
    let mut planes = Vec::with_capacity(bands.len());
    let cogs = std::slice::from_ref(cog);
    let (w, h) = (width as u32, height as u32);
    let probe = crate::work::current_cancel_probe();
    for band in bands {
        probe.check()?;
        let one = RenderStyle::SingleBand {
            band_1based: *band,
            rescale: (0.0, 1.0),
            colormap: ColormapName::Grayscale,
        };
        let req = BboxRenderRequest::new(bounds, w, h, &one, T::RAW_FORMAT)
            .resample(resample)
            .nodata(nodata)
            .unscale(unscale);
        let web_mercator = cogzilla_proj::CrsModel::WEB_MERCATOR;
        let req = if mercator {
            req.dst_crs(&web_mercator)
        } else {
            req.poly_mask(shape).return_mask(shape.is_some())
        };
        let raw = render_bbox_with_request(tiler, cogs, &req).await?;
        planes.push(T::decode_raw_plane(&raw, width * height)?);
    }
    Ok(planes)
}

/// Bands of one raster on a grid in degrees or Web Mercator metres through the shared renderer.
pub async fn resampled_planes<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    p: &ResampledPlanesParams<'_>,
) -> Result<Vec<Vec<f32>>, TilerError> {
    resampled_planes_typed::<f32, S>(tiler, p).await
}

/// `f64` twin of [`resampled_planes`], requesting `OutputFormat::RawF64` from the shared renderer
/// and decoding `f64` (or falling back to `f32 -> f64` if the renderer fell back to `f32`).
pub async fn resampled_planes_f64<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    p: &ResampledPlanesParams<'_>,
) -> Result<Vec<Vec<f64>>, TilerError> {
    resampled_planes_typed::<f64, S>(tiler, p).await
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
