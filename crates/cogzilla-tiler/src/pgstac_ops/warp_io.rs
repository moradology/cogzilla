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
                let scale = cog.index.scales.get(band).copied().unwrap_or(1.0);
                let offset = cog.index.offsets.get(band).copied().unwrap_or(0.0);
                source = source.with_scale_offset(scale, offset);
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
                    let scale = cog.index.scales.get(band).copied().unwrap_or(1.0);
                    let offset = cog.index.offsets.get(band).copied().unwrap_or(0.0);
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
                let scale = cog.index.scales.get(band).copied().unwrap_or(1.0);
                let offset = cog.index.offsets.get(band).copied().unwrap_or(0.0);
                source = source.with_scale_offset(scale, offset);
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
                    let scale = f64::from(cog.index.scales.get(band).copied().unwrap_or(1.0));
                    let offset = f64::from(cog.index.offsets.get(band).copied().unwrap_or(0.0));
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
}
