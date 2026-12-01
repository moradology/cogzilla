//! Decoded PMTiles tile assembly (3×3 neighbor halo) and fast 256/512 + GPU/CPU kernel dispatch.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use bytes::Bytes;
use cogzilla_codec::{DecodedBand, TerrainEncoding};
use cogzilla_kernel::{
    ColorFormula, CustomColormap, OutputFormat, ResampleMode, apply_continuous_alpha_to_rgba,
    has_intermediate_alpha,
};
use cogzilla_proj::{TileCoord, tile_bounds_3857};
use cogzilla_raster::SampleType;
use futures_util::future::join_all;

use super::cache::OpenedPmTiles;
use super::dispatch::{dispatch_raster_n, dispatch_terrain_n, render_alpha_plane_n};
use super::general::{
    PmTilesGeneralOpts, render_pmtiles_general_raster, render_pmtiles_general_terrain,
};
use super::io::{fetch_and_decode_elevation, fetch_and_decode_raster};
use super::{
    PmTilesState, apply_expr_to_band, pmtiles_needs_dem_halo, pmtiles_needs_expr_halo,
    resolve_pmtiles_tile_size, web_mercator_buffered_3857_bbox,
};
use crate::cog::BandRequest;
use crate::engine_stats::EngineStats;
use crate::encode::encode_rgba_output;
use crate::error::TilerError;
use crate::gpu::GpuBackend;

struct PmTilesGrid<T> {
    tile_px: u32,
    tile_size: u32,
    out_dim: u32,
    grid_w: u32,
    grid_h: u32,
    gx_center: u32,
    gy_center: u32,
    items: Vec<Option<Arc<T>>>,
}

#[allow(clippy::too_many_arguments)]
async fn assemble_pmtiles_grid<T, Fut, Fetch, Valid>(
    center: Arc<T>,
    center_w: u32,
    center_h: u32,
    x: u32,
    y: u32,
    n_tiles: u32,
    needs_neighbors: bool,
    params: &PmTilesRenderParams<'_>,
    mut fetch_neighbor: Fetch,
    is_valid_neighbor: Valid,
) -> Result<PmTilesGrid<T>, TilerError>
where
    Fetch: FnMut(u32, u32) -> Fut,
    Fut: std::future::Future<Output = Result<Option<Arc<T>>, TilerError>>,
    Valid: Fn(&T, u32) -> bool,
{
    let tile_px = center_w.max(1);
    if center_h != tile_px {
        return Err(TilerError::BadRequest(format!(
            "PMTiles tile dimensions {center_w}x{center_h} are not square",
        )));
    }
    let tile_size = resolve_pmtiles_tile_size(
        tile_px,
        params.scale_opt,
        params.has_explicit_ts,
        params.requested_tile_size,
        params.max_ts,
    )?;
    let out_dim = (tile_size as f32 + 2.0 * params.buffer).round() as u32;
    if out_dim == 0 || out_dim > 4096 {
        return Err(TilerError::BadRequest(format!(
            "buffered tile size {out_dim} out of allowed range 1..=4096"
        )));
    }

    let (tx0, tx1, ty0, ty1) = if needs_neighbors {
        (
            x.saturating_sub(1),
            (x + 1).min(n_tiles - 1),
            y.saturating_sub(1),
            (y + 1).min(n_tiles - 1),
        )
    } else {
        (x, x, y, y)
    };
    let grid_w = tx1 - tx0 + 1;
    let grid_h = ty1 - ty0 + 1;
    let gx_center = x - tx0;
    let gy_center = y - ty0;

    let mut items: Vec<Option<Arc<T>>> = vec![None; (grid_w * grid_h) as usize];
    let mut futs = Vec::new();
    for ny in ty0..=ty1 {
        for nx in tx0..=tx1 {
            let slot = ((ny - ty0) * grid_w + (nx - tx0)) as usize;
            if nx == x && ny == y {
                items[slot] = Some(Arc::clone(&center));
            } else {
                let fut = fetch_neighbor(nx, ny);
                futs.push(async move { (slot, fut.await) });
            }
        }
    }
    for (slot, res) in join_all(futs).await {
        if let Some(item) = res?
            && is_valid_neighbor(&item, tile_px)
        {
            items[slot] = Some(item);
        }
    }

    Ok(PmTilesGrid {
        tile_px,
        tile_size,
        out_dim,
        grid_w,
        grid_h,
        gx_center,
        gy_center,
        items,
    })
}

/// Request parameters for rendering a decoded PMTiles tile.
#[derive(Debug)]
pub struct PmTilesRenderParams<'a> {
    pub z: u8,
    pub x: u32,
    pub y: u32,
    pub scale_opt: Option<u32>,
    pub has_explicit_ts: bool,
    pub requested_tile_size: u32,
    pub max_ts: u32,
    pub buffer: f32,
    pub resample: ResampleMode,
    pub nodata: Option<f32>,
    pub return_mask: bool,
    pub algorithm: Option<&'a str>,
    pub expr_raw: Option<&'a str>,
    pub terrain_encoding: Option<TerrainEncoding>,
    pub use_terrain_decode: bool,
    pub color_formula: Option<&'a ColorFormula>,
    pub custom_cmap: Option<&'a CustomColormap>,
}

/// Output of decoded PMTiles rendering before HTTP-level GeoTIFF/NPY wrapping.
#[derive(Debug)]
pub struct PmTilesRenderedTile {
    pub raw_bytes: Bytes,
    pub eff_fmt: OutputFormat,
    pub out_dim: u32,
    pub bbox_3857: [f64; 4],
}

#[allow(clippy::too_many_arguments)]
pub async fn render_pmtiles_decoded<F>(
    pmtiles: &PmTilesState,
    gpu: Option<&GpuBackend>,
    stats: &EngineStats,
    cpu_render_sem: &tokio::sync::Semaphore,
    archive: &Arc<OpenedPmTiles>,
    params: &PmTilesRenderParams<'_>,
    resolve_plan: F,
) -> Result<PmTilesRenderedTile, TilerError>
where
    F: FnOnce(u16, SampleType) -> Result<(BandRequest, OutputFormat), TilerError>,
{
    let z = params.z;
    let x = params.x;
    let y = params.y;
    let n_tiles = 1u32 << (z as u32);
    let needs_dem_halo = pmtiles_needs_dem_halo(params.algorithm);
    let needs_expr_halo = pmtiles_needs_expr_halo(params.expr_raw);
    let needs_neighbors = needs_dem_halo
        || needs_expr_halo
        || params.resample != ResampleMode::Nearest
        || params.buffer > 0.0;

    let general_opts = PmTilesGeneralOpts {
        resample: params.resample,
        nodata: params.nodata,
        return_mask: params.return_mask,
    };

    if params.use_terrain_decode {
        let Some(encoding) = params.terrain_encoding else {
            return Err(TilerError::BadRequest(
                "missing terrain encoding for PMTiles terrain decode".into(),
            ));
        };
        let Some(center_band) =
            fetch_and_decode_elevation(pmtiles, archive, z, x, y, encoding).await?
        else {
            pmtiles.metrics.tile_holes.fetch_add(1, Ordering::Relaxed);
            return Err(TilerError::NoContent);
        };
        let (center_w, center_h) = (center_band.width, center_band.height);
        let PmTilesGrid {
            tile_px,
            tile_size,
            out_dim,
            grid_w,
            grid_h,
            gx_center,
            gy_center,
            items: grid_bands,
        } = assemble_pmtiles_grid(
            center_band,
            center_w,
            center_h,
            x,
            y,
            n_tiles,
            needs_neighbors,
            params,
            |nx, ny| {
                let arch = Arc::clone(archive);
                async move {
                    fetch_and_decode_elevation(pmtiles, &arch, z, nx, ny, encoding).await
                }
            },
            |b, px| b.width == px && b.height == px,
        )
        .await?;

        let (bands, eff_fmt) = resolve_plan(1, SampleType::Float32)?;

        let transformed_bands: Option<Vec<Option<DecodedBand>>> = match &bands {
            BandRequest::Dem {
                math: Some(prog), ..
            }
            | BandRequest::Terrain {
                math: Some(prog), ..
            } => Some(
                grid_bands
                    .iter()
                    .map(|opt| opt.as_ref().map(|b| apply_expr_to_band(b, prog)))
                    .collect(),
            ),
            _ => None,
        };
        let block_refs: Vec<Option<&DecodedBand>> = if let Some(ref tb) = transformed_bands {
            tb.iter().map(|opt| opt.as_ref()).collect()
        } else {
            grid_bands.iter().map(|opt| opt.as_deref()).collect()
        };
        let mut src = cogzilla_kernel::BandSource::new(
            grid_w * tile_px,
            grid_h * tile_px,
            tile_px,
            tile_px,
            0,
            0,
            grid_w,
            grid_h,
            &block_refs,
        );
        if let Some(nd) = params.nodata {
            src = src.with_nodata_override(Some(nd));
        }

        let (bx0, by0, bx1, by1) = tile_bounds_3857(TileCoord { z, x, y });
        let raw_pixel_size_m = (bx1 - bx0) / (tile_size as f64);
        let uses_ground = matches!(
            &bands,
            BandRequest::Dem { algorithm, .. }
                if algorithm.resolve_for_pixel_size(raw_pixel_size_m).uses_ground_meters()
        );
        let pixel_size_m = if uses_ground {
            (raw_pixel_size_m * cogzilla_proj::mercator_cos_lat(0.5 * (by0 + by1))) as f32
        } else {
            raw_pixel_size_m as f32
        };
        let bbox_3857 = web_mercator_buffered_3857_bbox(z, x, y, params.buffer, tile_size);

        let needs_post_rgba = params.color_formula.is_some()
            || params.custom_cmap.is_some()
            || !params.return_mask
            || (out_dim != 256 && out_dim != 512);

        let raw_bytes = if !needs_post_rgba && (out_dim == 256 || out_dim == 512) {
            if out_dim == 256 {
                dispatch_terrain_n::<256>(
                    gpu,
                    stats,
                    cpu_render_sem,
                    &src,
                    &bands,
                    tile_px,
                    tile_size,
                    params.buffer,
                    gx_center * tile_px,
                    gy_center * tile_px,
                    grid_w,
                    grid_h,
                    pixel_size_m,
                    params.resample,
                    eff_fmt,
                )
                .await?
            } else {
                dispatch_terrain_n::<512>(
                    gpu,
                    stats,
                    cpu_render_sem,
                    &src,
                    &bands,
                    tile_px,
                    tile_size,
                    params.buffer,
                    gx_center * tile_px,
                    gy_center * tile_px,
                    grid_w,
                    grid_h,
                    pixel_size_m,
                    params.resample,
                    eff_fmt,
                )
                .await?
            }
        } else {
            render_pmtiles_general_terrain(
                &src,
                &bands,
                tile_px,
                tile_size,
                out_dim,
                params.buffer,
                gx_center * tile_px,
                gy_center * tile_px,
                pixel_size_m,
                general_opts,
                eff_fmt,
                params.color_formula,
                params.custom_cmap,
            )?
        };

        return Ok(PmTilesRenderedTile {
            raw_bytes,
            eff_fmt,
            out_dim,
            bbox_3857,
        });
    }

    // Plain RGB / RGBA / Grayscale raster PMTiles decode path
    let Some(center_tile) =
        fetch_and_decode_raster(pmtiles, archive, z, x, y, params.return_mask).await?
    else {
        pmtiles.metrics.tile_holes.fetch_add(1, Ordering::Relaxed);
        return Err(TilerError::NoContent);
    };
    let n_channels = center_tile.bands.len();
    if n_channels == 0 {
        return Err(TilerError::BadGateway(
            "decoded raster tile has 0 bands".into(),
        ));
    }
    let (center_w, center_h) = (center_tile.bands[0].width, center_tile.bands[0].height);
    let PmTilesGrid {
        tile_px,
        tile_size,
        out_dim,
        grid_w,
        grid_h,
        gx_center,
        gy_center,
        items: grid_tiles,
    } = assemble_pmtiles_grid(
        center_tile,
        center_w,
        center_h,
        x,
        y,
        n_tiles,
        needs_neighbors,
        params,
        |nx, ny| {
            let arch = Arc::clone(archive);
            let rm = params.return_mask;
            async move { fetch_and_decode_raster(pmtiles, &arch, z, nx, ny, rm).await }
        },
        |t, px| t.bands.len() == n_channels && t.bands[0].width == px && t.bands[0].height == px,
    )
    .await?;

    let data_bands: u16 = if n_channels == 4 { 3 } else { n_channels as u16 };
    let (bands, eff_fmt) = resolve_plan(data_bands, SampleType::Uint8)?;
    let bbox_3857 = web_mercator_buffered_3857_bbox(z, x, y, params.buffer, tile_size);

    let has_alpha_band = n_channels == 4 && params.return_mask;
    let alpha_refs: Vec<Option<&DecodedBand>> = if has_alpha_band {
        grid_tiles
            .iter()
            .map(|opt| opt.as_ref().and_then(|t| t.bands.get(3)))
            .collect()
    } else {
        Vec::new()
    };
    let alpha_src = has_alpha_band.then(|| {
        cogzilla_kernel::BandSource::new(
            grid_w * tile_px,
            grid_h * tile_px,
            tile_px,
            tile_px,
            0,
            0,
            grid_w,
            grid_h,
            &alpha_refs,
        )
    });
    let continuous_alpha = alpha_src
        .as_ref()
        .is_some_and(|a| has_intermediate_alpha(a, 255.0));

    let needs_post_rgba = (params.color_formula.is_some() || !params.return_mask || continuous_alpha)
        && !matches!(eff_fmt, OutputFormat::RawF32 | OutputFormat::Npy);
    let can_fast_n = params.custom_cmap.is_none()
        && (out_dim == 256 || out_dim == 512)
        && !matches!(
            bands,
            BandRequest::MultiBand { .. } | BandRequest::CustomExprMulti { .. }
        );

    let raw_bytes = if can_fast_n {
        let target_fmt = if needs_post_rgba {
            OutputFormat::RawRgba
        } else {
            eff_fmt
        };
        let rendered = if out_dim == 256 {
            dispatch_raster_n::<256>(
                cpu_render_sem,
                &grid_tiles,
                n_channels,
                &bands,
                tile_px,
                tile_size,
                params.buffer,
                gx_center * tile_px,
                gy_center * tile_px,
                grid_w,
                grid_h,
                params.resample,
                params.nodata,
                target_fmt,
            )
            .await?
        } else {
            dispatch_raster_n::<512>(
                cpu_render_sem,
                &grid_tiles,
                n_channels,
                &bands,
                tile_px,
                tile_size,
                params.buffer,
                gx_center * tile_px,
                gy_center * tile_px,
                grid_w,
                grid_h,
                params.resample,
                params.nodata,
                target_fmt,
            )
            .await?
        };
        if needs_post_rgba {
            let mut rgba = rendered.to_vec();
            if continuous_alpha
                && let Some(ref a_src) = alpha_src
            {
                let a_plane = if out_dim == 256 {
                    render_alpha_plane_n::<256>(
                        a_src,
                        tile_px,
                        tile_size,
                        params.buffer,
                        gx_center * tile_px,
                        gy_center * tile_px,
                        grid_w,
                        grid_h,
                        params.resample,
                    )
                } else {
                    render_alpha_plane_n::<512>(
                        a_src,
                        tile_px,
                        tile_size,
                        params.buffer,
                        gx_center * tile_px,
                        gy_center * tile_px,
                        grid_w,
                        grid_h,
                        params.resample,
                    )
                };
                let alpha_f32: Vec<f32> = a_plane
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                apply_continuous_alpha_to_rgba(&mut rgba, &alpha_f32);
            }
            if let Some(cf) = params.color_formula {
                cf.apply_buffer_in_place(&mut rgba, 4);
            }
            encode_rgba_output(
                out_dim as usize,
                out_dim as usize,
                &rgba,
                eff_fmt,
                params.return_mask,
            )
        } else {
            rendered
        }
    } else {
        render_pmtiles_general_raster(
            &grid_tiles,
            grid_w,
            grid_h,
            n_channels,
            alpha_src.as_ref(),
            continuous_alpha,
            &bands,
            tile_px,
            tile_size,
            out_dim,
            params.buffer,
            gx_center * tile_px,
            gy_center * tile_px,
            general_opts,
            eff_fmt,
            params.color_formula,
            params.custom_cmap,
        )?
    };

    Ok(PmTilesRenderedTile {
        raw_bytes,
        eff_fmt,
        out_dim,
        bbox_3857,
    })
}
