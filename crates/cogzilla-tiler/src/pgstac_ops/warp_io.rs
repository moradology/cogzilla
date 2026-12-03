//! Native async COG warping and resampled plane reads for pgSTAC mosaics.

use std::sync::Arc;

use cogzilla_io::OpenedCog;
use cogzilla_kernel::{ColormapName, OutputFormat, ResampleMode};
use cogzilla_proj::{CrsModel, mercator_to_lonlat_deg};
use cogzilla_zonal::PolygonMask;

use crate::bbox::{render_mercator_bbox_with_ortho, render_wgs84_bbox_with_ortho};
use crate::block_store::CogBlockStore;
use crate::ortho::OrthoOptions;
use crate::cog::{BandRequest, TilerContext};
use crate::error::TilerError;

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
        WarpPath::Direct => (gdal_overview_level(&sizes, native, (width, height)), (width, height), width),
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
                (gdal_overview_level(&sizes, native, (width, height)), (width, height), width)
            } else {
                (level, grid, grid.0.min(512))
            }
        }
    };
    let ifd = &cog.index.ifds[level];
    let bands = ifd.samples_per_pixel as usize;
    let (dx, dy) = ((bounds[2] - bounds[0]) / grid_w as f64, (bounds[3] - bounds[1]) / grid_h as f64);

    let (cog_for_cells, crs_for_cells) = (cog.clone(), crs.clone());
    let work = move || {
        let (cog, crs) = (cog_for_cells, crs_for_cells);
        let ifd = &cog.index.ifds[level];
        let mut cells: Vec<(i32, i32)> = Vec::with_capacity(width * height);
        let mut row_positions = vec![(0f64, 0f64); grid_w];
        let (mut c0, mut c1, mut r0, mut r1) = (i32::MAX, i32::MIN, i32::MAX, i32::MIN);
        let mut worked_row = usize::MAX;
        for j in 0..height {
            let grid_row = if grid_h == height { j } else { ((2 * j + 1) * grid_h / (2 * height)).min(grid_h - 1) };
            let lat = bounds[3] - (grid_row as f64 + 0.5) * dy;
            let exact = |i: usize| {
                let across = bounds[0] + (i as f64 + 0.5) * dx;
                if mercator && matches!(crs, CrsModel::Epsg3857) {
                    return ifd.crs_to_pixel.forward(across, lat);
                }
                let (lon, lat) = if mercator { mercator_to_lonlat_deg(across, lat) } else { (across, lat) };
                let (x, y) = crs.from_lonlat_deg(lon, lat);
                ifd.crs_to_pixel.forward(x, y)
            };
            if grid_row != worked_row {
                row_source_positions(&exact, block, every_pixel, &mut row_positions);
                worked_row = grid_row;
            }
            for i in 0..width {
                let grid_col = if grid_w == width { i } else { ((2 * i + 1) * grid_w / (2 * width)).min(grid_w - 1) };
                match source_cell(row_positions[grid_col], (ifd.width, ifd.height), every_pixel, || exact(grid_col)) {
                    Some((col, row)) => {
                        (c0, c1, r0, r1) = (c0.min(col), c1.max(col), r0.min(row), r1.max(row));
                        cells.push((col, row));
                    }
                    None => cells.push((-1, -1)),
                }
            }
        }
        (cells, c0, c1, r0, r1)
    };
    let (cells, c0, c1, r0, r1) = if pool { tiler.store.run_heavy_cpu(work).await? } else { work() };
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
    let held = (0..fetches).filter(|b| !planar || read(*b)).count() as u64
        * u64::from(grid_w) * u64::from(grid_h) * u64::from(ifd.tile_width) * u64::from(ifd.tile_height) * 4;
    if planar && held > MAX_WORKING_BYTES as u64 {
        return Err(TilerError::BadRequest(
            "the bands asked for are too many to read at this size; choose fewer with `bidx`".into(),
        ));
    }
    for plane in 0..fetches {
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
    let skip: Vec<bool> = if only.is_empty() { Vec::new() } else { (0..bands).map(|b| !read(b)).collect() };
    Ok(Some(WarpNearestPrepared {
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

/// Every band of one raster on a WGS84 grid, or with `mercator` on a Web Mercator one,
/// read the way GDAL's nearest-neighbour warp reads it.
pub async fn warp_nearest<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    p: &WarpNearestParams<'_>,
) -> Result<Vec<Vec<f32>>, TilerError> {
    let (width, height) = p.size;
    let Some(prep) = prepare_warp_nearest(tiler, p).await? else {
        let bands = p.cog.index.full_res().samples_per_pixel as usize;
        let read = |band: usize| p.only.is_empty() || p.only.contains(&(band as u16 + 1));
        return Ok((0..bands).map(|b| if read(b) { vec![f32::NAN; width * height] } else { Vec::new() }).collect());
    };
    let (cog_for_planes, unscale, nodata, pool) = (p.cog.clone(), p.unscale, p.nodata, p.pool);
    let work = move || {
        let WarpNearestPrepared { level, bands, planar, tx0, ty0, grid_w, grid_h, cells, tiles, skip } = prep;
        let cog = cog_for_planes;
        let ifd = &cog.index.ifds[level];
        let own_f64 = cog.index.nodata_f64.or_else(|| cog.index.nodata.map(f64::from));
        let post_nodata = nodata.filter(|&named| {
            !own_f64.is_some_and(|o| o == named || (o.is_nan() && named.is_nan()))
        });
        let mut planes = Vec::with_capacity(bands);
        for band in 0..bands {
            if !skip.is_empty() && skip[band] {
                planes.push(Vec::new());
                continue;
            }
            let blocks: Vec<Option<&cogzilla_codec::DecodedBand>> = if planar {
                tiles[band].iter().map(|t| t.as_ref().and_then(|t| t.bands.first())).collect()
            } else {
                tiles[0].iter().map(|t| t.as_ref().and_then(|t| t.bands.get(band))).collect()
            };
            let mut source = cogzilla_kernel::BandSource::new(
                ifd.width, ifd.height, ifd.tile_width, ifd.tile_height,
                tx0, ty0, grid_w, grid_h, &blocks,
            );
            if unscale && post_nodata.is_none() {
                let scale = cog.index.band_scale_f64(band);
                let offset = cog.index.band_offset_f64(band);
                source = source.with_scale_offset_f64(scale, offset);
            }
            planes.push(cells.iter().map(|&(col, row)| source.sample_checked(col, row)).collect::<Vec<f32>>());
        }
        if let Some(named) = post_nodata {
            let own = cog.index.nodata.filter(|n| !n.is_nan());
            for plane in planes.iter_mut().filter(|p| !p.is_empty()) {
                for (v, &(col, _)) in plane.iter_mut().zip(&cells) {
                    if col < 0 {
                        continue;
                    }
                    if let (true, Some(own)) = (v.is_nan(), own) {
                        *v = own;
                    }
                    if f64::from(*v) == named {
                        *v = f32::NAN;
                    }
                }
            }
            if unscale {
                for (band, plane) in planes.iter_mut().enumerate() {
                    let scale = cog.index.band_scale_f64(band);
                    let offset = cog.index.band_offset_f64(band);
                    if scale != 1.0 || offset != 0.0 {
                        plane.iter_mut().for_each(|v| *v = (f64::from(*v) * scale + offset) as f32);
                    }
                }
            }
        }
        planes
    };
    Ok(if pool { tiler.store.run_heavy_cpu(work).await? } else { work() })
}

/// `f64` twin of [`warp_nearest`], preserving full precision for wide integer (`int32`, `uint32`,
/// `int64`, `uint64`) and `float64` rasters.
pub async fn warp_nearest_f64<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    p: &WarpNearestParams<'_>,
) -> Result<Vec<Vec<f64>>, TilerError> {
    let (width, height) = p.size;
    let Some(prep) = prepare_warp_nearest(tiler, p).await? else {
        let bands = p.cog.index.full_res().samples_per_pixel as usize;
        let read = |band: usize| p.only.is_empty() || p.only.contains(&(band as u16 + 1));
        return Ok((0..bands).map(|b| if read(b) { vec![f64::NAN; width * height] } else { Vec::new() }).collect());
    };
    let (cog_for_planes, unscale, nodata, pool) = (p.cog.clone(), p.unscale, p.nodata, p.pool);
    let work = move || {
        let WarpNearestPrepared { level, bands, planar, tx0, ty0, grid_w, grid_h, cells, tiles, skip } = prep;
        let cog = cog_for_planes;
        let ifd = &cog.index.ifds[level];
        let own_f64 = cog.index.nodata_f64.or_else(|| cog.index.nodata.map(f64::from));
        let post_nodata = nodata.filter(|&named| {
            !own_f64.is_some_and(|o| o == named || (o.is_nan() && named.is_nan()))
        });
        let mut planes = Vec::with_capacity(bands);
        for band in 0..bands {
            if !skip.is_empty() && skip[band] {
                planes.push(Vec::new());
                continue;
            }
            let blocks: Vec<Option<&cogzilla_codec::DecodedBand>> = if planar {
                tiles[band].iter().map(|t| t.as_ref().and_then(|t| t.bands.first())).collect()
            } else {
                tiles[0].iter().map(|t| t.as_ref().and_then(|t| t.bands.get(band))).collect()
            };
            let mut source = cogzilla_kernel::BandSource::new(
                ifd.width, ifd.height, ifd.tile_width, ifd.tile_height,
                tx0, ty0, grid_w, grid_h, &blocks,
            );
            if unscale && post_nodata.is_none() {
                let scale = cog.index.band_scale_f64(band);
                let offset = cog.index.band_offset_f64(band);
                source = source.with_scale_offset_f64(scale, offset);
            }
            planes.push(cells.iter().map(|&(col, row)| source.sample_f64_checked(col, row)).collect::<Vec<f64>>());
        }
        if let Some(named) = post_nodata {
            let own = own_f64.filter(|n| !n.is_nan());
            for plane in planes.iter_mut().filter(|p| !p.is_empty()) {
                for (v, &(col, _)) in plane.iter_mut().zip(&cells) {
                    if col < 0 {
                        continue;
                    }
                    if let (true, Some(own)) = (v.is_nan(), own) {
                        *v = own;
                    }
                    if *v == named {
                        *v = f64::NAN;
                    }
                }
            }
            if unscale {
                for (band, plane) in planes.iter_mut().enumerate() {
                    let scale = cog.index.band_scale_f64(band);
                    let offset = cog.index.band_offset_f64(band);
                    if scale != 1.0 || offset != 0.0 {
                        plane.iter_mut().for_each(|v| *v = *v * scale + offset);
                    }
                }
            }
        }
        planes
    };
    Ok(if pool { tiler.store.run_heavy_cpu(work).await? } else { work() })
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

/// Bands of one raster on a grid in degrees or Web Mercator metres through the shared renderer.
pub async fn resampled_planes<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    p: &ResampledPlanesParams<'_>,
) -> Result<Vec<Vec<f32>>, TilerError> {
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
    for band in bands {
        let one = BandRequest::Single {
            band_1based: *band,
            rescale: (0.0, 1.0),
            colormap: ColormapName::Grayscale,
        };
        let ortho = OrthoOptions::default();
        let raw = if mercator {
            render_mercator_bbox_with_ortho(
                tiler,
                cogs,
                &crate::bbox::BboxBandRenderRequest {
                    bbox: bounds,
                    dst_crs: &cogzilla_proj::CrsModel::Epsg3857,
                    native_preview: false,
                    width: w,
                    height: h,
                    poly_mask: None,
                    bands: &one,
                    resample,
                    format: OutputFormat::RawF32,
                    nodata_override: nodata,
                    custom_lut: None,
                    color_formula: None,
                    return_mask: false,
                    unscale,
                    ortho: &ortho,
                },
            )
            .await?
        } else {
            render_wgs84_bbox_with_ortho(tiler, cogs, bounds, w, h, shape, &one, resample, OutputFormat::RawF32, nodata, None, None, shape.is_some(), unscale, &ortho).await?
        };
        if raw.len() != width * height * 4 {
            return Err(TilerError::BadRequest("unexpected array size from the renderer".into()));
        }
        planes.push(f32s(&raw));
    }
    Ok(planes)
}

/// `f64` twin of [`resampled_planes`], requesting `OutputFormat::RawF64` from the shared renderer
/// and decoding `f64` (or falling back to `f32 -> f64` if the renderer fell back to `f32`).
pub async fn resampled_planes_f64<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    p: &ResampledPlanesParams<'_>,
) -> Result<Vec<Vec<f64>>, TilerError> {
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
    for band in bands {
        let one = BandRequest::Single {
            band_1based: *band,
            rescale: (0.0, 1.0),
            colormap: ColormapName::Grayscale,
        };
        let ortho = OrthoOptions::default();
        let raw = if mercator {
            render_mercator_bbox_with_ortho(
                tiler,
                cogs,
                &crate::bbox::BboxBandRenderRequest {
                    bbox: bounds,
                    dst_crs: &cogzilla_proj::CrsModel::Epsg3857,
                    native_preview: false,
                    width: w,
                    height: h,
                    poly_mask: None,
                    bands: &one,
                    resample,
                    format: OutputFormat::RawF64,
                    nodata_override: nodata,
                    custom_lut: None,
                    color_formula: None,
                    return_mask: false,
                    unscale,
                    ortho: &ortho,
                },
            )
            .await?
        } else {
            render_wgs84_bbox_with_ortho(tiler, cogs, bounds, w, h, shape, &one, resample, OutputFormat::RawF64, nodata, None, None, shape.is_some(), unscale, &ortho).await?
        };
        if raw.len() == width * height * 8 {
            planes.push(f64s(&raw));
        } else if raw.len() == width * height * 4 {
            planes.push(f32s(&raw).into_iter().map(f64::from).collect());
        } else {
            return Err(TilerError::BadRequest("unexpected array size from the renderer".into()));
        }
    }
    Ok(planes)
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use cogzilla_io::MemoryByteStore;
    use cogzilla_raster::SampleType;
    use cogzilla_tiff::geotiff::{
        GeoTiffGridSpec, GeoTiffWriteOptions, write_geotiff_typed_f64_with_nodata_and_options,
    };

    fn lonlat_to_mercator_m(lon: f64, lat: f64) -> (f64, f64) {
        CrsModel::Epsg3857.from_lonlat_deg(lon, lat)
    }

    #[allow(clippy::too_many_arguments)]
    fn make_cog(
        values: &[f64],
        bands: usize,
        w: u32,
        h: u32,
        kind: SampleType,
        nodata: Option<f64>,
        bbox: [f64; 4],
        epsg: u16,
    ) -> Vec<u8> {
        write_geotiff_typed_f64_with_nodata_and_options(
            values,
            bands,
            kind,
            nodata,
            GeoTiffGridSpec {
                width: w,
                height: h,
                bbox,
                epsg,
                return_mask: false,
                options: GeoTiffWriteOptions::default(),
            },
        )
        .to_vec()
    }

    #[tokio::test]
    async fn warp_nearest_rejects_unrepresentable_nodata_and_handles_out_of_bounds() {
        let store = MemoryByteStore::new();
        let vals: Vec<f64> = (0..32).map(|i| f64::from(i % 200)).collect();
        store.insert(
            "mem://warp_io_u8_oob.tif",
            make_cog(&vals, 2, 4, 4, SampleType::Uint8, None, [0.0, 0.0, 4.0, 4.0], 4326),
        );
        let tiler = TilerContext::new(store, 4 * 1024 * 1024);
        let cog = tiler.open_cog("mem://warp_io_u8_oob.tif").await.unwrap();
        let crs = tiler.get_or_build_crs(&cog).unwrap();

        // nodata = 300.0 cannot fit in UInt8 -> BadRequest.
        let err = warp_nearest(
            &tiler,
            &WarpNearestParams {
                cog: &cog,
                crs: &crs,
                bounds: [0.0, 0.0, 4.0, 4.0],
                mercator: false,
                size: (4, 4),
                native: (4, 4),
                path: WarpPath::Direct,
                unscale: false,
                pool: false,
                only: &[],
                every_pixel: false,
                nodata: Some(300.0),
            },
        )
        .await
        .unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(_)));

        // Out-of-bounds returns all-NaN for requested bands and empty Vec for skipped bands.
        let planes = warp_nearest(
            &tiler,
            &WarpNearestParams {
                cog: &cog,
                crs: &crs,
                bounds: [20.0, 20.0, 24.0, 24.0],
                mercator: false,
                size: (3, 2),
                native: (4, 4),
                path: WarpPath::Direct,
                unscale: false,
                pool: false,
                only: &[2],
                every_pixel: false,
                nodata: None,
            },
        )
        .await
        .unwrap();
        assert_eq!(planes.len(), 2);
        assert!(planes[0].is_empty());
        assert_eq!(planes[1].len(), 6);
        assert!(planes[1].iter().all(|v| v.is_nan()));
    }

    #[tokio::test]
    async fn warp_nearest_direct_blocks_mercator_pool_only_and_nodata_override() {
        let store = MemoryByteStore::new();
        // 2-band 4x4 Float32 COG with own nodata = -999.0 (pixel 0 is NaN -> encoded as -999.0).
        // Band 1: [NaN, 1, 2, ..., 15]; Band 2: [100, 101, ..., 115]
        let mut vals = Vec::with_capacity(32);
        for i in 0..16 {
            vals.push(if i == 0 { f64::NAN } else { i as f64 });
        }
        for i in 0..16 {
            vals.push(100.0 + i as f64);
        }
        store.insert(
            "mem://warp_io_f32_2band.tif",
            make_cog(
                &vals,
                2,
                4,
                4,
                SampleType::Float32,
                Some(-999.0),
                [0.0, 0.0, 4.0, 4.0],
                4326,
            ),
        );
        let tiler = TilerContext::new(store, 4 * 1024 * 1024);
        let cog = tiler.open_cog("mem://warp_io_f32_2band.tif").await.unwrap();
        let crs = tiler.get_or_build_crs(&cog).unwrap();

        // Direct path, pool=false, all bands, native nodata respected.
        let direct = warp_nearest(
            &tiler,
            &WarpNearestParams {
                cog: &cog,
                crs: &crs,
                bounds: [0.0, 0.0, 4.0, 4.0],
                mercator: false,
                size: (4, 4),
                native: (4, 4),
                path: WarpPath::Direct,
                unscale: false,
                pool: false,
                only: &[],
                every_pixel: true,
                nodata: None,
            },
        )
        .await
        .unwrap();
        assert_eq!(direct.len(), 2);
        assert!(direct[0][0].is_nan());
        assert!((direct[0][1] - 1.0).abs() < 1e-5);
        assert!((direct[0][15] - 15.0).abs() < 1e-5);
        assert!((direct[1][0] - 100.0).abs() < 1e-5);

        // Blocks path with pool=true produces matching values.
        let blocks = warp_nearest(
            &tiler,
            &WarpNearestParams {
                cog: &cog,
                crs: &crs,
                bounds: [0.0, 0.0, 4.0, 4.0],
                mercator: false,
                size: (4, 4),
                native: (4, 4),
                path: WarpPath::Blocks,
                unscale: false,
                pool: true,
                only: &[],
                every_pixel: false,
                nodata: None,
            },
        )
        .await
        .unwrap();
        assert!(blocks[0][0].is_nan());
        assert!((blocks[0][1] - 1.0).abs() < 1e-5);
        assert!((blocks[1][15] - 115.0).abs() < 1e-5);

        // Nodata override to 5.0: pixel with value 5.0 becomes NaN, while original -999.0 is restored!
        let overridden = warp_nearest(
            &tiler,
            &WarpNearestParams {
                cog: &cog,
                crs: &crs,
                bounds: [0.0, 0.0, 4.0, 4.0],
                mercator: false,
                size: (4, 4),
                native: (4, 4),
                path: WarpPath::Direct,
                unscale: false,
                pool: false,
                only: &[1],
                every_pixel: false,
                nodata: Some(5.0),
            },
        )
        .await
        .unwrap();
        assert_eq!(overridden[0].len(), 16);
        assert!(overridden[1].is_empty());
        assert!((overridden[0][0] - (-999.0)).abs() < 1e-4);
        assert!(overridden[0][5].is_nan());
        assert!((overridden[0][6] - 6.0).abs() < 1e-5);

        // Web Mercator bounds covering [0, 0, 4, 4] deg.
        let (x0, y0) = lonlat_to_mercator_m(0.0, 0.0);
        let (x1, y1) = lonlat_to_mercator_m(4.0, 4.0);
        let merc = warp_nearest(
            &tiler,
            &WarpNearestParams {
                cog: &cog,
                crs: &crs,
                bounds: [x0, y0, x1, y1],
                mercator: true,
                size: (4, 4),
                native: (4, 4),
                path: WarpPath::Direct,
                unscale: false,
                pool: false,
                only: &[2],
                every_pixel: false,
                nodata: None,
            },
        )
        .await
        .unwrap();
        assert!(merc[0].is_empty());
        assert_eq!(merc[1].len(), 16);
        assert!(merc[1].iter().all(|v| (100.0..=115.0).contains(v)));
    }

    #[tokio::test]
    async fn warp_nearest_f64_preserves_double_precision_and_handles_oob_and_nodata() {
        let store = MemoryByteStore::new();
        let base = 1_000_000_000.25_f64;
        let vals: Vec<f64> = (0..16).map(|i| base + f64::from(i)).collect();
        store.insert(
            "mem://warp_io_f64_prec.tif",
            make_cog(&vals, 1, 4, 4, SampleType::Float64, None, [0.0, 0.0, 4.0, 4.0], 4326),
        );
        let tiler = TilerContext::new(store, 4 * 1024 * 1024);
        let cog = tiler.open_cog("mem://warp_io_f64_prec.tif").await.unwrap();
        let crs = tiler.get_or_build_crs(&cog).unwrap();

        let planes = warp_nearest_f64(
            &tiler,
            &WarpNearestParams {
                cog: &cog,
                crs: &crs,
                bounds: [0.0, 0.0, 4.0, 4.0],
                mercator: false,
                size: (4, 4),
                native: (4, 4),
                path: WarpPath::Direct,
                unscale: false,
                pool: false,
                only: &[],
                every_pixel: true,
                nodata: Some(base + 3.0),
            },
        )
        .await
        .unwrap();
        assert_eq!(planes.len(), 1);
        assert!((planes[0][0] - base).abs() < 1e-9);
        assert!((planes[0][1] - (base + 1.0)).abs() < 1e-9);
        assert!(planes[0][3].is_nan());
        assert!((planes[0][15] - (base + 15.0)).abs() < 1e-9);

        // Out-of-bounds returns all-NaN f64 plane.
        let oob = warp_nearest_f64(
            &tiler,
            &WarpNearestParams {
                cog: &cog,
                crs: &crs,
                bounds: [50.0, 50.0, 54.0, 54.0],
                mercator: false,
                size: (2, 2),
                native: (4, 4),
                path: WarpPath::Direct,
                unscale: false,
                pool: false,
                only: &[],
                every_pixel: false,
                nodata: None,
            },
        )
        .await
        .unwrap();
        assert_eq!(oob.len(), 1);
        assert_eq!(oob[0].len(), 4);
        assert!(oob[0].iter().all(|v| v.is_nan()));
    }

    #[tokio::test]
    async fn resampled_planes_and_f64_support_wgs84_mercator_and_polygon_mask() {
        let store = MemoryByteStore::new();
        let base = 1_000_000_000.5_f64;
        let mut vals = Vec::with_capacity(32);
        for i in 0..16 {
            vals.push(base + f64::from(i));
        }
        for i in 0..16 {
            vals.push(10.0 + f64::from(i));
        }
        store.insert(
            "mem://warp_io_resampled_wgs84.tif",
            make_cog(&vals, 2, 4, 4, SampleType::Float64, None, [0.0, 0.0, 4.0, 4.0], 4326),
        );
        let (x0, y0) = lonlat_to_mercator_m(0.0, 0.0);
        let (x1, y1) = lonlat_to_mercator_m(4.0, 4.0);
        store.insert(
            "mem://warp_io_resampled_merc.tif",
            make_cog(&vals, 2, 4, 4, SampleType::Float64, None, [x0, y0, x1, y1], 3857),
        );

        let tiler = TilerContext::new(store, 4 * 1024 * 1024);
        let cog_wgs = tiler.open_cog("mem://warp_io_resampled_wgs84.tif").await.unwrap();
        let cog_merc = tiler.open_cog("mem://warp_io_resampled_merc.tif").await.unwrap();

        // WGS84 f32 resampled_planes with Bilinear
        let p32 = resampled_planes(
            &tiler,
            &ResampledPlanesParams {
                cog: &cog_wgs,
                bounds: [0.0, 0.0, 4.0, 4.0],
                mercator: false,
                size: (4, 4),
                bands: &[2],
                shape: None,
                resample: ResampleMode::Bilinear,
                unscale: false,
                nodata: None,
            },
        )
        .await
        .unwrap();
        assert_eq!(p32.len(), 1);
        assert_eq!(p32[0].len(), 16);
        assert!((p32[0][0] - 10.0).abs() < 1e-3);
        assert!((p32[0][15] - 25.0).abs() < 1e-3);

        // WGS84 with PolygonMask covering only the top-left quadrant [0, 2] x [2, 4]
        let poly = serde_json::json!({
            "type": "Polygon",
            "coordinates": [[[0.0, 2.0], [2.0, 2.0], [2.0, 4.0], [0.0, 4.0], [0.0, 2.0]]]
        });
        let (mask, _) = PolygonMask::from_geojson_in_crs(&poly, None).unwrap();
        let masked = resampled_planes(
            &tiler,
            &ResampledPlanesParams {
                cog: &cog_wgs,
                bounds: [0.0, 0.0, 4.0, 4.0],
                mercator: false,
                size: (4, 4),
                bands: &[2],
                shape: Some(&mask),
                resample: ResampleMode::Nearest,
                unscale: false,
                nodata: None,
            },
        )
        .await
        .unwrap();
        assert!(masked[0][0].is_finite());
        assert!(masked[0][15].is_nan());

        // WGS84 f64 resampled_planes_f64 preserves double precision
        let p64 = resampled_planes_f64(
            &tiler,
            &ResampledPlanesParams {
                cog: &cog_wgs,
                bounds: [0.0, 0.0, 4.0, 4.0],
                mercator: false,
                size: (4, 4),
                bands: &[1, 2],
                shape: None,
                resample: ResampleMode::Nearest,
                unscale: false,
                nodata: None,
            },
        )
        .await
        .unwrap();
        assert_eq!(p64.len(), 2);
        assert!((p64[0][0] - base).abs() < 1e-9);
        assert!((p64[1][15] - 25.0).abs() < 1e-9);

        // Mercator f32 and f64 resampled planes
        let m32 = resampled_planes(
            &tiler,
            &ResampledPlanesParams {
                cog: &cog_merc,
                bounds: [x0, y0, x1, y1],
                mercator: true,
                size: (4, 4),
                bands: &[2],
                shape: None,
                resample: ResampleMode::Nearest,
                unscale: false,
                nodata: None,
            },
        )
        .await
        .unwrap();
        assert_eq!(m32.len(), 1);
        assert!((m32[0][0] - 10.0).abs() < 1e-3);

        let m64 = resampled_planes_f64(
            &tiler,
            &ResampledPlanesParams {
                cog: &cog_merc,
                bounds: [x0, y0, x1, y1],
                mercator: true,
                size: (4, 4),
                bands: &[1],
                shape: None,
                resample: ResampleMode::Nearest,
                unscale: false,
                nodata: None,
            },
        )
        .await
        .unwrap();
        assert_eq!(m64.len(), 1);
        assert!((m64[0][0] - base).abs() < 1e-9);
    }

    fn with_scales_offsets(
        cog: &OpenedCog,
        new_id: u64,
        scales: Vec<f64>,
        offsets: Vec<f64>,
    ) -> Arc<OpenedCog> {
        let mut index = (*cog.index).clone();
        index.scales = scales.iter().map(|&v| v as f32).collect();
        index.offsets = offsets.iter().map(|&v| v as f32).collect();
        index.scales_f64 = scales;
        index.offsets_f64 = offsets;
        Arc::new(OpenedCog::from_index(new_id, cog.uri.clone(), index))
    }

    #[allow(clippy::too_many_arguments)]
    fn make_planar_uncompressed_cog(
        id: u64,
        uri: &str,
        width: u32,
        height: u32,
        tile_width: u32,
        tile_height: u32,
        bands: u16,
        bbox: [f64; 4],
        tile_offsets: Vec<u64>,
        tile_byte_counts: Vec<u32>,
    ) -> Arc<OpenedCog> {
        use cogzilla_tiff::{
            Affine2D, BlockLayout, ByteOrder, CogIndex, Compression, GeoKeys, IfdMeta,
            PlanarConfig, Predictor,
        };
        let res_x = (bbox[2] - bbox[0]) / f64::from(width);
        let res_y = (bbox[3] - bbox[1]) / f64::from(height);
        let pixel_to_crs = Affine2D {
            a: res_x,
            b: 0.0,
            c: bbox[0],
            d: 0.0,
            e: -res_y,
            f: bbox[3],
        };
        let crs_to_pixel = pixel_to_crs.invert().expect("invertible affine");
        let tiles_across = width.div_ceil(tile_width);
        let tiles_down = height.div_ceil(tile_height);
        let ifd = IfdMeta {
            width,
            height,
            tile_width,
            tile_height,
            tiles_across,
            tiles_down,
            sample_type: SampleType::Uint8,
            samples_per_pixel: bands,
            planar_config: PlanarConfig::Planar,
            compression: Compression::None,
            predictor: Predictor::None,
            photometric: if bands >= 3 { 2 } else { 1 },
            extra_samples: Vec::new(),
            jpeg_tables: None,
            mask_ifd: None,
            is_stripped: false,
            layout: BlockLayout {
                tile_width,
                tile_height,
                sample_type: SampleType::Uint8,
                samples_per_pixel: bands,
                planar_config: PlanarConfig::Planar,
                compression: Compression::None,
                predictor: Predictor::None,
                byte_order: ByteOrder::Little,
                photometric: if bands >= 3 { 2 } else { 1 },
                extra_samples: Vec::new(),
                jpeg_tables: None,
                is_stripped: false,
                ycbcr: None,
            },
            pixel_to_crs,
            crs_to_pixel,
            gcp_poly: None,
            tile_offsets: tile_offsets.into_boxed_slice(),
            tile_byte_counts: tile_byte_counts.into_boxed_slice(),
        };
        let n_bands = usize::from(bands);
        let index = CogIndex {
            byte_order: ByteOrder::Little,
            is_bigtiff: false,
            is_georeferenced: true,
            has_geo_transform: true,
            has_rpc: false,
            rpc: None,
            main_ifd_offset: 8,
            ifd_offsets: vec![8],
            gcp_residual_px: None,
            geo_keys: GeoKeys {
                model_type: Some(2),
                geographic_type: Some(4326),
                ..GeoKeys::default()
            },
            nodata: None,
            nodata_f64: None,
            nodata_i64: None,
            nodata_u64: None,
            nodata_raw: None,
            scales: vec![1.0; n_bands],
            offsets: vec![0.0; n_bands],
            scales_f64: vec![1.0; n_bands],
            offsets_f64: vec![0.0; n_bands],
            band_metadata: vec![Vec::new(); n_bands],
            band_descriptions: vec![String::new(); n_bands],
            color_map: None,
            ifds: vec![ifd].into(),
        };
        Arc::new(OpenedCog::from_index(id, uri, index))
    }

    #[tokio::test]
    async fn warp_nearest_and_f64_unscale_with_and_without_nodata_override() {
        let store = MemoryByteStore::new();
        // 2-band 4x4 Float32 COG on [0, 0, 4, 4] with own nodata = -999.0.
        // Band 1: [NaN (-999), 1, 2, ..., 15]; Band 2: [10, 11, ..., 25].
        let mut vals = Vec::with_capacity(32);
        for i in 0..16 {
            vals.push(if i == 0 { f64::NAN } else { i as f64 });
        }
        for i in 0..16 {
            vals.push(10.0 + i as f64);
        }
        store.insert(
            "mem://warp_io_unscale.tif",
            make_cog(
                &vals,
                2,
                4,
                4,
                SampleType::Float32,
                Some(-999.0),
                [0.0, 0.0, 4.0, 4.0],
                4326,
            ),
        );
        let tiler = TilerContext::new(store, 4 * 1024 * 1024);
        let raw_cog = tiler.open_cog("mem://warp_io_unscale.tif").await.unwrap();
        let cog = with_scales_offsets(&raw_cog, 9001, vec![0.5, 2.0], vec![10.0, -5.0]);
        let crs = tiler.get_or_build_crs(&cog).unwrap();

        // 1. unscale=true, nodata=None -> post_nodata is None, scale/offset applied in BandSource.
        let p32 = warp_nearest(
            &tiler,
            &WarpNearestParams {
                cog: &cog,
                crs: &crs,
                bounds: [0.0, 0.0, 4.0, 4.0],
                mercator: false,
                size: (4, 4),
                native: (4, 4),
                path: WarpPath::Direct,
                unscale: true,
                pool: false,
                only: &[],
                every_pixel: true,
                nodata: None,
            },
        )
        .await
        .unwrap();
        assert!(p32[0][0].is_nan());
        assert!((p32[0][4] - (4.0 * 0.5 + 10.0)).abs() < 1e-4);
        assert!((p32[1][0] - (10.0 * 2.0 - 5.0)).abs() < 1e-4);

        // 2. nodata matching own nodata (-999.0) also takes the post_nodata=None path.
        let p64_same = warp_nearest_f64(
            &tiler,
            &WarpNearestParams {
                cog: &cog,
                crs: &crs,
                bounds: [0.0, 0.0, 4.0, 4.0],
                mercator: false,
                size: (4, 4),
                native: (4, 4),
                path: WarpPath::Direct,
                unscale: true,
                pool: true,
                only: &[],
                every_pixel: true,
                nodata: Some(-999.0),
            },
        )
        .await
        .unwrap();
        assert!(p64_same[0][0].is_nan());
        assert!((p64_same[0][4] - 12.0).abs() < 1e-6);
        assert!((p64_same[1][0] - 15.0).abs() < 1e-6);

        // 3. Partial-overlap bounds [-1, 0, 3, 4] with unscale=true and nodata override = 2.0:
        //    - col 0 of output is OOB (x in [-1, 0], col < 0) -> must stay NaN (not restored to -999).
        //    - col 1, row 0 hits source (0, 0) which had own nodata -999 -> restored and unscaled: -999*0.5 + 10 = -489.5.
        //    - col 3, row 0 hits source (2, 0) which has raw value 2.0 -> masked to NaN.
        //    - col 2, row 0 hits source (1, 0) which has raw value 1.0 -> unscaled: 1*0.5 + 10 = 10.5.
        let p32_ovr = warp_nearest(
            &tiler,
            &WarpNearestParams {
                cog: &cog,
                crs: &crs,
                bounds: [-1.0, 0.0, 3.0, 4.0],
                mercator: false,
                size: (4, 4),
                native: (4, 4),
                path: WarpPath::Direct,
                unscale: true,
                pool: false,
                only: &[],
                every_pixel: true,
                nodata: Some(2.0),
            },
        )
        .await
        .unwrap();
        assert!(p32_ovr[0][0].is_nan(), "OOB pixel must remain NaN under post_nodata");
        assert!(p32_ovr[1][0].is_nan(), "OOB pixel must remain NaN in band 2");
        assert!((p32_ovr[0][1] - (-489.5)).abs() < 1e-3);
        assert!((p32_ovr[0][2] - 10.5).abs() < 1e-4);
        assert!(p32_ovr[0][3].is_nan(), "overridden nodata pixel must be NaN");
        assert!((p32_ovr[1][1] - 15.0).abs() < 1e-4);

        let p64_ovr = warp_nearest_f64(
            &tiler,
            &WarpNearestParams {
                cog: &cog,
                crs: &crs,
                bounds: [-1.0, 0.0, 3.0, 4.0],
                mercator: false,
                size: (4, 4),
                native: (4, 4),
                path: WarpPath::Direct,
                unscale: true,
                pool: true,
                only: &[],
                every_pixel: true,
                nodata: Some(2.0),
            },
        )
        .await
        .unwrap();
        assert!(p64_ovr[0][0].is_nan());
        assert!((p64_ovr[0][1] - (-489.5)).abs() < 1e-6);
        assert!((p64_ovr[0][2] - 10.5).abs() < 1e-6);
        assert!(p64_ovr[0][3].is_nan());
        assert!((p64_ovr[1][1] - 15.0).abs() < 1e-6);
    }

    #[tokio::test]
    async fn warp_nearest_and_f64_planar_config_band_selection_and_working_bytes_limit() {
        let store = MemoryByteStore::new();
        // 3-band 4x4 Planar Uint8 COG stored as 3 separate 16-byte planes.
        let mut raw = Vec::with_capacity(48);
        raw.extend(0u8..16);
        raw.extend(100u8..116);
        raw.extend(200u8..216);
        store.insert("mem://warp_io_planar.tif", raw);

        let cog = make_planar_uncompressed_cog(
            9101,
            "mem://warp_io_planar.tif",
            4,
            4,
            4,
            4,
            3,
            [0.0, 0.0, 4.0, 4.0],
            vec![0, 16, 32],
            vec![16, 16, 16],
        );
        let tiler = TilerContext::new(store.clone(), 4 * 1024 * 1024);
        let crs = tiler.get_or_build_crs(&cog).unwrap();

        // All bands via warp_nearest
        let all32 = warp_nearest(
            &tiler,
            &WarpNearestParams {
                cog: &cog,
                crs: &crs,
                bounds: [0.0, 0.0, 4.0, 4.0],
                mercator: false,
                size: (4, 4),
                native: (4, 4),
                path: WarpPath::Direct,
                unscale: false,
                pool: false,
                only: &[],
                every_pixel: true,
                nodata: None,
            },
        )
        .await
        .unwrap();
        assert_eq!(all32.len(), 3);
        assert_eq!(all32[0][5], 5.0);
        assert_eq!(all32[1][5], 105.0);
        assert_eq!(all32[2][5], 205.0);

        // Single band selection (`only: &[2]`) skips fetching planes 0 and 2.
        let only2_f32 = warp_nearest(
            &tiler,
            &WarpNearestParams {
                cog: &cog,
                crs: &crs,
                bounds: [0.0, 0.0, 4.0, 4.0],
                mercator: false,
                size: (4, 4),
                native: (4, 4),
                path: WarpPath::Direct,
                unscale: false,
                pool: false,
                only: &[2],
                every_pixel: true,
                nodata: None,
            },
        )
        .await
        .unwrap();
        assert!(only2_f32[0].is_empty());
        assert_eq!(only2_f32[1][0], 100.0);
        assert_eq!(only2_f32[1][15], 115.0);
        assert!(only2_f32[2].is_empty());

        // f64 planar read with band selection
        let only3_f64 = warp_nearest_f64(
            &tiler,
            &WarpNearestParams {
                cog: &cog,
                crs: &crs,
                bounds: [0.0, 0.0, 4.0, 4.0],
                mercator: false,
                size: (4, 4),
                native: (4, 4),
                path: WarpPath::Direct,
                unscale: false,
                pool: false,
                only: &[3],
                every_pixel: true,
                nodata: None,
            },
        )
        .await
        .unwrap();
        assert!(only3_f64[0].is_empty());
        assert!(only3_f64[1].is_empty());
        assert_eq!(only3_f64[2][0], 200.0);
        assert_eq!(only3_f64[2][15], 215.0);

        // Planar working-bytes guard: 129 bands * 1024 * 1024 * 4 = 541_065_216 > MAX_WORKING_BYTES (512 MiB).
        let bands = 129u16;
        let huge_planar = make_planar_uncompressed_cog(
            9102,
            "mem://warp_io_planar_huge.tif",
            1024,
            1024,
            1024,
            1024,
            bands,
            [0.0, 0.0, 4.0, 4.0],
            vec![0; usize::from(bands)],
            vec![0; usize::from(bands)],
        );
        let err = warp_nearest(
            &tiler,
            &WarpNearestParams {
                cog: &huge_planar,
                crs: &crs,
                bounds: [0.0, 0.0, 4.0, 4.0],
                mercator: false,
                size: (4, 4),
                native: (1024, 1024),
                path: WarpPath::Direct,
                unscale: false,
                pool: false,
                only: &[],
                every_pixel: false,
                nodata: None,
            },
        )
        .await
        .unwrap_err();
        assert!(
            matches!(&err, TilerError::BadRequest(msg) if msg.contains("bidx")),
            "expected BadRequest mentioning bidx, got {err:?}"
        );
    }

    #[tokio::test]
    async fn warp_nearest_blocks_path_overviews_subsampling_upsampling_and_huge_grid_fallback() {
        let store = MemoryByteStore::new();
        // 64x64 tiled Float32 COG with 16x16 tiles and 2x overview pyramid (64x64 -> 32x32 -> 16x16).
        // Pixel value = row * 100 + col so spatial orientation is verifiable.
        let mut vals = Vec::with_capacity(64 * 64);
        for r in 0..64 {
            for c in 0..64 {
                vals.push((r * 100 + c) as f64);
            }
        }
        let bytes = write_geotiff_typed_f64_with_nodata_and_options(
            &vals,
            1,
            SampleType::Float32,
            None,
            GeoTiffGridSpec {
                width: 64,
                height: 64,
                bbox: [0.0, 0.0, 64.0, 64.0],
                epsg: 4326,
                return_mask: false,
                options: GeoTiffWriteOptions {
                    tile_size: Some(16),
                    overviews: true,
                    ..GeoTiffWriteOptions::default()
                },
            },
        )
        .to_vec();
        store.insert("mem://warp_io_tiled_ovr.tif", bytes);
        let tiler = TilerContext::new(store, 4 * 1024 * 1024);
        let cog = tiler.open_cog("mem://warp_io_tiled_ovr.tif").await.unwrap();
        assert!(cog.index.ifds.len() >= 2, "expected overview IFDs");
        let crs = tiler.get_or_build_crs(&cog).unwrap();

        // 1. Blocks path downsampling: size=(8, 8), native=(64, 64) -> selects overview (level > 0)
        //    and exercises reduced grid subsampling (grid_w != width, grid_h != height).
        let down = warp_nearest(
            &tiler,
            &WarpNearestParams {
                cog: &cog,
                crs: &crs,
                bounds: [0.0, 0.0, 64.0, 64.0],
                mercator: false,
                size: (8, 8),
                native: (64, 64),
                path: WarpPath::Blocks,
                unscale: false,
                pool: false,
                only: &[],
                every_pixel: false,
                nodata: None,
            },
        )
        .await
        .unwrap();
        assert_eq!(down[0].len(), 64);
        assert!(down[0].iter().all(|v| v.is_finite()));
        // Top-left value should be much smaller than bottom-right value.
        assert!(down[0][0] < 1000.0);
        assert!(down[0][63] > 5000.0);

        // 2. Blocks path upsampling: size=(16, 16), native=(8, 8) -> height > grid_h so
        //    consecutive output rows reuse cached `row_positions` (`grid_row == worked_row`).
        let up = warp_nearest(
            &tiler,
            &WarpNearestParams {
                cog: &cog,
                crs: &crs,
                bounds: [0.0, 0.0, 64.0, 64.0],
                mercator: false,
                size: (16, 16),
                native: (8, 8),
                path: WarpPath::Blocks,
                unscale: false,
                pool: false,
                only: &[],
                every_pixel: false,
                nodata: None,
            },
        )
        .await
        .unwrap();
        assert_eq!(up[0].len(), 256);
        assert!(up[0].iter().all(|v| v.is_finite()));
        assert_eq!(up[0][0], up[0][1]);
        assert_eq!(up[0][0], up[0][16]);

        // 3. Blocks path huge native grid fallback: grid.0 > 16 * MAX_PART_SIDE falls back to Direct grid.
        let fallback = warp_nearest(
            &tiler,
            &WarpNearestParams {
                cog: &cog,
                crs: &crs,
                bounds: [0.0, 0.0, 64.0, 64.0],
                mercator: false,
                size: (4, 4),
                native: (1_000_000, 1_000_000),
                path: WarpPath::Blocks,
                unscale: false,
                pool: false,
                only: &[],
                every_pixel: false,
                nodata: None,
            },
        )
        .await
        .unwrap();
        assert_eq!(fallback[0].len(), 16);
        assert!(fallback[0].iter().all(|v| v.is_finite()));

        // 4. Direct path across multiple tiles (4x4 tiles at full res).
        let direct = warp_nearest(
            &tiler,
            &WarpNearestParams {
                cog: &cog,
                crs: &crs,
                bounds: [0.0, 0.0, 64.0, 64.0],
                mercator: false,
                size: (64, 64),
                native: (64, 64),
                path: WarpPath::Direct,
                unscale: false,
                pool: false,
                only: &[],
                every_pixel: true,
                nodata: None,
            },
        )
        .await
        .unwrap();
        assert_eq!(direct[0].len(), 64 * 64);
        assert_eq!(direct[0][0], 0.0);
        assert_eq!(direct[0][63], 63.0);
        assert_eq!(direct[0][63 * 64 + 63], 6363.0);
    }

    #[tokio::test]
    async fn warp_nearest_and_f64_mercator_fast_path_cross_crs_int32_precision_and_nan_nodata() {
        let store = MemoryByteStore::new();
        let (x0, y0) = lonlat_to_mercator_m(0.0, 0.0);
        let (x1, y1) = lonlat_to_mercator_m(4.0, 4.0);

        // Int32 COG in EPSG:3857 with values > 2^24 (exceeding f32 exact integer precision).
        let base_i32 = 100_000_001_f64;
        let i32_vals: Vec<f64> = (0..16).map(|i| base_i32 + f64::from(i)).collect();
        store.insert(
            "mem://warp_io_3857_i32.tif",
            make_cog(&i32_vals, 1, 4, 4, SampleType::Int32, None, [x0, y0, x1, y1], 3857),
        );

        // Float32 COG with own nodata = NaN.
        let nan_vals: Vec<f64> = (0..16).map(|i| if i == 0 { f64::NAN } else { f64::from(i) }).collect();
        store.insert(
            "mem://warp_io_nan_nodata.tif",
            make_cog(&nan_vals, 1, 4, 4, SampleType::Float32, Some(f64::NAN), [0.0, 0.0, 4.0, 4.0], 4326),
        );

        let tiler = TilerContext::new(store, 4 * 1024 * 1024);
        let cog_3857 = tiler.open_cog("mem://warp_io_3857_i32.tif").await.unwrap();
        let crs_3857 = tiler.get_or_build_crs(&cog_3857).unwrap();
        assert!(matches!(crs_3857, CrsModel::Epsg3857));

        // 1. EPSG:3857 + mercator=true fast path preserves exact Int32 values in f64.
        let fast = warp_nearest_f64(
            &tiler,
            &WarpNearestParams {
                cog: &cog_3857,
                crs: &crs_3857,
                bounds: [x0, y0, x1, y1],
                mercator: true,
                size: (4, 4),
                native: (4, 4),
                path: WarpPath::Direct,
                unscale: false,
                pool: false,
                only: &[],
                every_pixel: true,
                nodata: None,
            },
        )
        .await
        .unwrap();
        assert_eq!(fast[0][0], base_i32);
        assert_eq!(fast[0][1], base_i32 + 1.0);
        assert_eq!(fast[0][15], base_i32 + 15.0);

        // 2. EPSG:3857 COG warped to WGS84 grid (mercator=false).
        let cross = warp_nearest(
            &tiler,
            &WarpNearestParams {
                cog: &cog_3857,
                crs: &crs_3857,
                bounds: [0.0, 0.0, 4.0, 4.0],
                mercator: false,
                size: (4, 4),
                native: (4, 4),
                path: WarpPath::Direct,
                unscale: false,
                pool: false,
                only: &[],
                every_pixel: false,
                nodata: None,
            },
        )
        .await
        .unwrap();
        assert_eq!(cross[0].len(), 16);
        assert!(cross[0].iter().all(|v| v.is_finite()));

        // 3. warp_nearest_f64 rejects unrepresentable nodata for Int32.
        let err = warp_nearest_f64(
            &tiler,
            &WarpNearestParams {
                cog: &cog_3857,
                crs: &crs_3857,
                bounds: [x0, y0, x1, y1],
                mercator: true,
                size: (4, 4),
                native: (4, 4),
                path: WarpPath::Direct,
                unscale: false,
                pool: false,
                only: &[],
                every_pixel: false,
                nodata: Some(1e15),
            },
        )
        .await
        .unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(_)));

        // 4. Own nodata = NaN: nodata=Some(NaN) matches own; nodata=Some(5.0) keeps original NaN as NaN.
        let cog_nan = tiler.open_cog("mem://warp_io_nan_nodata.tif").await.unwrap();
        let crs_4326 = tiler.get_or_build_crs(&cog_nan).unwrap();
        let same_nan = warp_nearest(
            &tiler,
            &WarpNearestParams {
                cog: &cog_nan,
                crs: &crs_4326,
                bounds: [0.0, 0.0, 4.0, 4.0],
                mercator: false,
                size: (4, 4),
                native: (4, 4),
                path: WarpPath::Direct,
                unscale: false,
                pool: false,
                only: &[],
                every_pixel: true,
                nodata: Some(f64::NAN),
            },
        )
        .await
        .unwrap();
        assert!(same_nan[0][0].is_nan());
        assert_eq!(same_nan[0][5], 5.0);

        let override_on_nan = warp_nearest_f64(
            &tiler,
            &WarpNearestParams {
                cog: &cog_nan,
                crs: &crs_4326,
                bounds: [0.0, 0.0, 4.0, 4.0],
                mercator: false,
                size: (4, 4),
                native: (4, 4),
                path: WarpPath::Direct,
                unscale: false,
                pool: false,
                only: &[],
                every_pixel: true,
                nodata: Some(5.0),
            },
        )
        .await
        .unwrap();
        assert!(override_on_nan[0][0].is_nan());
        assert!(override_on_nan[0][5].is_nan());
        assert_eq!(override_on_nan[0][6], 6.0);
    }

    #[tokio::test]
    async fn resampled_planes_and_f64_unscale_nodata_mask_empty_bands_oob_and_errors() {
        let store = MemoryByteStore::new();
        let mut vals = Vec::with_capacity(32);
        for i in 0..16 {
            vals.push(f64::from(i));
        }
        for i in 0..16 {
            vals.push(10.0 + f64::from(i));
        }
        store.insert(
            "mem://warp_io_res_scaled.tif",
            make_cog(&vals, 2, 4, 4, SampleType::Float64, None, [0.0, 0.0, 4.0, 4.0], 4326),
        );
        let u8_vals: Vec<f64> = (0..16).map(f64::from).collect();
        store.insert(
            "mem://warp_io_res_u8.tif",
            make_cog(&u8_vals, 1, 4, 4, SampleType::Uint8, None, [0.0, 0.0, 4.0, 4.0], 4326),
        );

        let tiler = TilerContext::new(store, 4 * 1024 * 1024);
        let raw_cog = tiler.open_cog("mem://warp_io_res_scaled.tif").await.unwrap();
        let cog = with_scales_offsets(&raw_cog, 9201, vec![2.0, 0.5], vec![1.0, 100.0]);
        let cog_u8 = tiler.open_cog("mem://warp_io_res_u8.tif").await.unwrap();

        // 1. Empty bands slice returns empty Vec for both f32 and f64.
        let empty32 = resampled_planes(
            &tiler,
            &ResampledPlanesParams {
                cog: &cog,
                bounds: [0.0, 0.0, 4.0, 4.0],
                mercator: false,
                size: (4, 4),
                bands: &[],
                shape: None,
                resample: ResampleMode::Nearest,
                unscale: false,
                nodata: None,
            },
        )
        .await
        .unwrap();
        assert!(empty32.is_empty());

        let empty64 = resampled_planes_f64(
            &tiler,
            &ResampledPlanesParams {
                cog: &cog,
                bounds: [0.0, 0.0, 4.0, 4.0],
                mercator: false,
                size: (4, 4),
                bands: &[],
                shape: None,
                resample: ResampleMode::Nearest,
                unscale: false,
                nodata: None,
            },
        )
        .await
        .unwrap();
        assert!(empty64.is_empty());

        // 2. unscale=true + nodata override on resampled_planes and resampled_planes_f64.
        let u32_out = resampled_planes(
            &tiler,
            &ResampledPlanesParams {
                cog: &cog,
                bounds: [0.0, 0.0, 4.0, 4.0],
                mercator: false,
                size: (4, 4),
                bands: &[1, 2],
                shape: None,
                resample: ResampleMode::Nearest,
                unscale: true,
                nodata: Some(3.0),
            },
        )
        .await
        .unwrap();
        assert!((u32_out[0][0] - 1.0).abs() < 1e-4); // 0*2 + 1
        assert!(u32_out[0][3].is_nan()); // raw 3.0 masked as nodata
        assert!((u32_out[1][0] - 105.0).abs() < 1e-4); // 10*0.5 + 100

        let u64_out = resampled_planes_f64(
            &tiler,
            &ResampledPlanesParams {
                cog: &cog,
                bounds: [0.0, 0.0, 4.0, 4.0],
                mercator: false,
                size: (4, 4),
                bands: &[1, 2],
                shape: None,
                resample: ResampleMode::Nearest,
                unscale: true,
                nodata: Some(3.0),
            },
        )
        .await
        .unwrap();
        assert!((u64_out[0][0] - 1.0).abs() < 1e-9);
        assert!(u64_out[0][3].is_nan());
        assert!((u64_out[1][0] - 105.0).abs() < 1e-9);

        // 3. PolygonMask on resampled_planes_f64.
        let poly = serde_json::json!({
            "type": "Polygon",
            "coordinates": [[[0.0, 2.0], [2.0, 2.0], [2.0, 4.0], [0.0, 4.0], [0.0, 2.0]]]
        });
        let (mask, _) = PolygonMask::from_geojson_in_crs(&poly, None).unwrap();
        let masked64 = resampled_planes_f64(
            &tiler,
            &ResampledPlanesParams {
                cog: &cog,
                bounds: [0.0, 0.0, 4.0, 4.0],
                mercator: false,
                size: (4, 4),
                bands: &[2],
                shape: Some(&mask),
                resample: ResampleMode::Nearest,
                unscale: false,
                nodata: None,
            },
        )
        .await
        .unwrap();
        assert!(masked64[0][0].is_finite());
        assert!(masked64[0][15].is_nan());

        // 4. resampled_planes_f64 on Uint8 COG (covers f32->f64 fallback if renderer returns RawF32).
        let u8_f64 = resampled_planes_f64(
            &tiler,
            &ResampledPlanesParams {
                cog: &cog_u8,
                bounds: [0.0, 0.0, 4.0, 4.0],
                mercator: false,
                size: (4, 4),
                bands: &[1],
                shape: None,
                resample: ResampleMode::Nearest,
                unscale: false,
                nodata: None,
            },
        )
        .await
        .unwrap();
        assert_eq!(u8_f64[0].len(), 16);
        assert!((u8_f64[0][0] - 0.0).abs() < 1e-6);
        assert!((u8_f64[0][15] - 15.0).abs() < 1e-6);

        // 5. Out-of-bounds propagates TilerError::NotFound from the shared bbox renderer.
        let oob64 = resampled_planes_f64(
            &tiler,
            &ResampledPlanesParams {
                cog: &cog,
                bounds: [40.0, 40.0, 44.0, 44.0],
                mercator: false,
                size: (3, 2),
                bands: &[1],
                shape: None,
                resample: ResampleMode::Nearest,
                unscale: false,
                nodata: None,
            },
        )
        .await
        .unwrap_err();
        assert!(matches!(oob64, TilerError::NotFound(_)));

        // 6. Invalid band index propagates error.
        let bad_band = resampled_planes(
            &tiler,
            &ResampledPlanesParams {
                cog: &cog,
                bounds: [0.0, 0.0, 4.0, 4.0],
                mercator: false,
                size: (4, 4),
                bands: &[99],
                shape: None,
                resample: ResampleMode::Nearest,
                unscale: false,
                nodata: None,
            },
        )
        .await;
        assert!(bad_band.is_err());
    }
}
