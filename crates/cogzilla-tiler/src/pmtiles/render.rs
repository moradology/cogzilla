//! Decoded PMTiles tile assembly (3×3 neighbor halo) and fast 256/512 + GPU/CPU kernel dispatch.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use bytes::Bytes;
use cogzilla_codec::{DecodedBand, TerrainEncoding};
use cogzilla_kernel::{
    ColorFormula, CustomColormapLookup, OutputFormat, ResampleMode, has_intermediate_alpha,
};
use cogzilla_proj::{TileCoord, tile_bounds_3857};
use cogzilla_raster::SampleType;
use futures_util::future::try_join_all;

use super::cache::OpenedPmTiles;
use super::dispatch::{
    PmTilesGridLayout, RasterDispatchParams, TerrainDispatchParams, dispatch_raster_n,
    dispatch_terrain_n, render_alpha_plane_n,
};
use super::general::{
    PmTilesGeneralOpts, PmTilesGeneralOutput, PmTilesRasterGrid, render_pmtiles_general_raster,
    render_pmtiles_general_terrain,
};
use super::io::{GridDecodeBudget, fetch_grid_elevation, fetch_grid_raster};
use super::{
    PmTilesState, apply_expr_to_band_with_nodata, pmtiles_needs_dem_halo, pmtiles_needs_expr_halo,
    resolve_pmtiles_tile_size, web_mercator_buffered_3857_bbox,
};
use crate::engine_stats::EngineStats;
use crate::error::TilerError;
use crate::gpu::GpuBackend;
use crate::plan::RenderStyle;

#[derive(Debug)]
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

#[derive(Debug, Clone, Copy)]
struct PmTilesGridCenter {
    center_w: u32,
    center_h: u32,
    x: u32,
    y: u32,
    n_tiles: u32,
    needs_neighbors: bool,
}

/// Single capability predicate deciding whether a PMTiles output dimension can take the
/// fixed-size (`256` / `512`) SIMD/GPU dispatch path.
#[inline]
pub(crate) const fn pmtiles_supports_fixed_n_dim(out_dim: u32) -> bool {
    out_dim == 256 || out_dim == 512
}

/// Maximum total decoded bytes allowed across a PMTiles center + neighbor grid (up to 3×3 tiles)
/// before neighbor fetches or render materialization (#1689).
pub const MAX_PMTILES_GRID_DECODED_BYTES: usize = 256 * 1024 * 1024;

struct PmTilesGridPlanSpec {
    center_w: u32,
    center_h: u32,
    needs_neighbors: bool,
    band_count: u16,
    sample_type: SampleType,
}

struct PreparedPmTilesGrid<T> {
    items: Vec<Option<Arc<T>>>,
    layout: PmTilesGridLayout,
    out_dim: u32,
    bbox_3857: [f64; 4],
    bands: RenderStyle,
    eff_fmt: OutputFormat,
}

fn require_center_tile<T>(
    pmtiles: &PmTilesState,
    center: Option<Arc<T>>,
) -> Result<Arc<T>, TilerError> {
    match center {
        Some(tile) => Ok(tile),
        None => {
            pmtiles.metrics.tile_holes.fetch_add(1, Ordering::Relaxed);
            Err(TilerError::Empty)
        }
    }
}

async fn prepare_pmtiles_grid_and_plan<T, Fut, Fetch, Valid, SizeOf, Resolve>(
    center: Arc<T>,
    spec: PmTilesGridPlanSpec,
    params: &PmTilesRenderParams<'_>,
    fetch_neighbor: Fetch,
    is_valid_neighbor: Valid,
    tile_bytes: SizeOf,
    resolve_plan: Resolve,
) -> Result<PreparedPmTilesGrid<T>, TilerError>
where
    Fetch: FnMut(u32, u32) -> Fut,
    Fut: std::future::Future<Output = Result<Option<Arc<T>>, TilerError>>,
    Valid: Fn(&T, u32) -> bool,
    SizeOf: Fn(&T) -> usize,
    Resolve: FnOnce(u16, SampleType) -> Result<(RenderStyle, OutputFormat), TilerError>,
{
    let grid = assemble_pmtiles_grid(
        center,
        PmTilesGridCenter {
            center_w: spec.center_w,
            center_h: spec.center_h,
            x: params.x,
            y: params.y,
            n_tiles: 1u32 << (params.z as u32),
            needs_neighbors: spec.needs_neighbors,
        },
        params,
        fetch_neighbor,
        is_valid_neighbor,
        tile_bytes,
        MAX_PMTILES_GRID_DECODED_BYTES,
    )
    .await?;
    let (bands, eff_fmt) = resolve_plan(spec.band_count, spec.sample_type)?;
    let layout = PmTilesGridLayout {
        tile_px: grid.tile_px,
        tile_size: grid.tile_size,
        buffer: params.buffer,
        ox: grid.gx_center * grid.tile_px,
        oy: grid.gy_center * grid.tile_px,
        grid_w: grid.grid_w,
        grid_h: grid.grid_h,
    };
    let bbox_3857 = web_mercator_buffered_3857_bbox(
        params.z,
        params.x,
        params.y,
        params.buffer,
        grid.tile_size,
    );
    Ok(PreparedPmTilesGrid {
        items: grid.items,
        layout,
        out_dim: grid.out_dim,
        bbox_3857,
        bands,
        eff_fmt,
    })
}

async fn assemble_pmtiles_grid<T, Fut, Fetch, Valid, SizeOf>(
    center: Arc<T>,
    meta: PmTilesGridCenter,
    params: &PmTilesRenderParams<'_>,
    mut fetch_neighbor: Fetch,
    is_valid_neighbor: Valid,
    tile_bytes: SizeOf,
    max_grid_bytes: usize,
) -> Result<PmTilesGrid<T>, TilerError>
where
    Fetch: FnMut(u32, u32) -> Fut,
    Fut: std::future::Future<Output = Result<Option<Arc<T>>, TilerError>>,
    Valid: Fn(&T, u32) -> bool,
    SizeOf: Fn(&T) -> usize,
{
    let PmTilesGridCenter {
        center_w,
        center_h,
        x,
        y,
        n_tiles,
        needs_neighbors,
    } = meta;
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

    // Preflight decoded grid memory BEFORE fetching/decoding up to 8 neighbor tiles (#1689).
    let grid_slots = (grid_w as usize).saturating_mul(grid_h as usize);
    let center_bytes = tile_bytes(&center);
    let est_grid_bytes = grid_slots.saturating_mul(center_bytes);
    if est_grid_bytes > max_grid_bytes {
        return Err(TilerError::BadRequest(format!(
            "PMTiles {grid_w}x{grid_h} neighbor grid estimated decoded size ({est_grid_bytes} bytes) exceeds {max_grid_bytes}-byte limit"
        )));
    }

    let mut items: Vec<Option<Arc<T>>> = vec![None; grid_slots];
    let mut futs = Vec::new();
    for ny in ty0..=ty1 {
        for nx in tx0..=tx1 {
            let slot = ((ny - ty0) * grid_w + (nx - tx0)) as usize;
            if nx == x && ny == y {
                items[slot] = Some(Arc::clone(&center));
            } else {
                let fut = fetch_neighbor(nx, ny);
                futs.push(async move { Ok::<_, TilerError>((slot, fut.await?)) });
            }
        }
    }
    let mut actual_grid_bytes = center_bytes;
    for (slot, maybe_item) in try_join_all(futs).await? {
        if let Some(item) = maybe_item
            && is_valid_neighbor(&item, tile_px)
        {
            actual_grid_bytes = actual_grid_bytes.saturating_add(tile_bytes(&item));
            if actual_grid_bytes > max_grid_bytes {
                return Err(TilerError::BadRequest(format!(
                    "PMTiles neighbor grid decoded size ({actual_grid_bytes} bytes) exceeds {max_grid_bytes}-byte limit"
                )));
            }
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
    pub nodata: Option<f64>,
    pub return_mask: bool,
    pub algorithm: Option<&'a str>,
    pub expr_raw: Option<&'a str>,
    pub terrain_encoding: Option<TerrainEncoding>,
    pub use_terrain_decode: bool,
    pub color_formula: Option<&'a ColorFormula>,
    pub custom_cmap: Option<&'a CustomColormapLookup>,
}

/// Output of decoded PMTiles rendering before HTTP-level GeoTIFF/NPY wrapping.
#[derive(Debug)]
pub struct PmTilesRenderedTile {
    pub raw_bytes: Bytes,
    pub eff_fmt: OutputFormat,
    pub out_dim: u32,
    pub bbox_3857: [f64; 4],
}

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
    F: FnOnce(u16, SampleType) -> Result<(RenderStyle, OutputFormat), TilerError>,
{
    let budget = pmtiles
        .working_mem
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let grid_budget = GridDecodeBudget::new(&budget);
    let grid = Some(&grid_budget);
    let z = params.z;
    let x = params.x;
    let y = params.y;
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

    crate::work::current_cancel_probe().check()?;
    if params.use_terrain_decode {
        let Some(encoding) = params.terrain_encoding else {
            return Err(TilerError::BadRequest(
                "missing terrain encoding for PMTiles terrain decode".into(),
            ));
        };
        let center_band = require_center_tile(
            pmtiles,
            fetch_grid_elevation(pmtiles, archive, z, x, y, encoding, grid).await?,
        )?;
        let spec = PmTilesGridPlanSpec {
            center_w: center_band.width,
            center_h: center_band.height,
            needs_neighbors,
            band_count: 1,
            sample_type: SampleType::Float32,
        };
        let PreparedPmTilesGrid {
            items: grid_bands,
            layout,
            out_dim,
            bbox_3857,
            bands,
            eff_fmt,
        } = prepare_pmtiles_grid_and_plan(
            center_band,
            spec,
            params,
            |nx, ny| {
                let arch = Arc::clone(archive);
                async move { fetch_grid_elevation(pmtiles, &arch, z, nx, ny, encoding, grid).await }
            },
            |b, px| b.width == px && b.height == px,
            |b| b.data.byte_len(),
            resolve_plan,
        )
        .await?;

        let transformed_bands: Option<Vec<Option<DecodedBand>>> = match &bands {
            RenderStyle::Dem {
                math: Some(prog), ..
            }
            | RenderStyle::Terrain {
                math: Some(prog), ..
            } => Some(
                grid_bands
                    .iter()
                    .map(|opt| {
                        opt.as_ref()
                            .map(|b| apply_expr_to_band_with_nodata(b, prog, params.nodata))
                    })
                    .collect(),
            ),
            _ => None,
        };
        let block_refs: Vec<Option<&DecodedBand>> = if let Some(ref tb) = transformed_bands {
            tb.iter().map(|opt| opt.as_ref()).collect()
        } else {
            grid_bands.iter().map(|opt| opt.as_deref()).collect()
        };
        // Transformed bands already encode source nodata as NaN. A valid result
        // can equal the original sentinel.
        let nodata = if transformed_bands.is_some() {
            None
        } else {
            params.nodata
        };
        let src = layout.band_source(&block_refs, nodata);

        let tile = TileCoord::new(z, x, y);
        let [bx0, _by0, bx1, _by1] = tile_bounds_3857(tile).to_array();
        let raw_pixel_size_m = (bx1 - bx0) / (layout.tile_size as f64);
        let pixel_size_m = match &bands {
            RenderStyle::Dem { algorithm, .. } => {
                crate::algorithms::ResolvedDemGrid::from_tile_3857(
                    *algorithm,
                    tile,
                    layout.tile_size,
                    raw_pixel_size_m,
                )
                .dx_m
            }
            _ => raw_pixel_size_m as f32,
        };

        let needs_post_rgba = params.color_formula.is_some()
            || params.custom_cmap.is_some()
            || !params.return_mask
            || !pmtiles_supports_fixed_n_dim(out_dim);

        let raw_bytes = if !needs_post_rgba && pmtiles_supports_fixed_n_dim(out_dim) {
            let terrain_params = TerrainDispatchParams {
                src: &src,
                bands: &bands,
                layout,
                pixel_size_m,
                resample: params.resample,
                format: eff_fmt,
            };
            if out_dim == 256 {
                dispatch_terrain_n::<256>(gpu, stats, cpu_render_sem, &terrain_params).await?
            } else {
                dispatch_terrain_n::<512>(gpu, stats, cpu_render_sem, &terrain_params).await?
            }
        } else {
            render_pmtiles_general_terrain(
                &src,
                &bands,
                layout.general_layout(out_dim),
                pixel_size_m,
                PmTilesGeneralOutput {
                    opts: general_opts,
                    format: eff_fmt,
                    color_formula: params.color_formula,
                    custom_cmap: params.custom_cmap,
                },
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
    let center_tile = require_center_tile(
        pmtiles,
        fetch_grid_raster(pmtiles, archive, z, x, y, params.return_mask, grid).await?,
    )?;
    let n_channels = center_tile.bands.len();
    if n_channels == 0 {
        return Err(TilerError::Upstream(
            "decoded raster tile has 0 bands".into(),
        ));
    }
    let spec = PmTilesGridPlanSpec {
        center_w: center_tile.bands[0].width,
        center_h: center_tile.bands[0].height,
        needs_neighbors,
        band_count: if n_channels == 4 {
            3
        } else {
            n_channels as u16
        },
        sample_type: SampleType::Uint8,
    };
    let PreparedPmTilesGrid {
        items: grid_tiles,
        layout,
        out_dim,
        bbox_3857,
        bands,
        eff_fmt,
    } = prepare_pmtiles_grid_and_plan(
        center_tile,
        spec,
        params,
        |nx, ny| {
            let arch = Arc::clone(archive);
            let rm = params.return_mask;
            async move { fetch_grid_raster(pmtiles, &arch, z, nx, ny, rm, grid).await }
        },
        |t, px| t.bands.len() == n_channels && t.bands[0].width == px && t.bands[0].height == px,
        |t| t.bands.iter().map(|b| b.data.byte_len()).sum(),
        resolve_plan,
    )
    .await?;

    let has_alpha_band = n_channels == 4 && params.return_mask;
    let alpha_refs: Vec<Option<&DecodedBand>> = if has_alpha_band {
        grid_tiles
            .iter()
            .map(|opt| opt.as_ref().and_then(|t| t.bands.get(3)))
            .collect()
    } else {
        Vec::new()
    };
    let alpha_src = has_alpha_band.then(|| layout.band_source(&alpha_refs, None));
    let continuous_alpha = alpha_src
        .as_ref()
        .is_some_and(|a| has_intermediate_alpha(a, 255.0));

    let needs_post_rgba =
        (params.color_formula.is_some() || !params.return_mask || continuous_alpha)
            && !matches!(eff_fmt, OutputFormat::RawF32 | OutputFormat::Npy);
    let can_fast_n = params.custom_cmap.is_none()
        && pmtiles_supports_fixed_n_dim(out_dim)
        && !matches!(
            bands,
            RenderStyle::MultiBand { .. } | RenderStyle::ExprMulti { .. }
        );

    let raw_bytes = if can_fast_n {
        let target_fmt = if needs_post_rgba {
            OutputFormat::RawRgba
        } else {
            eff_fmt
        };
        let raster_params = RasterDispatchParams {
            grid_tiles: &grid_tiles,
            n_channels,
            bands: &bands,
            layout,
            resample: params.resample,
            nodata_override: params.nodata,
            format: target_fmt,
        };
        let rendered = if out_dim == 256 {
            dispatch_raster_n::<256>(cpu_render_sem, &raster_params).await?
        } else {
            dispatch_raster_n::<512>(cpu_render_sem, &raster_params).await?
        };
        if needs_post_rgba {
            let mut rgba = rendered.to_vec();
            let alpha_f32 = if continuous_alpha && let Some(ref a_src) = alpha_src {
                let a_plane = if out_dim == 256 {
                    render_alpha_plane_n::<256>(a_src, layout, params.resample)
                } else {
                    render_alpha_plane_n::<512>(a_src, layout, params.resample)
                };
                Some(
                    a_plane
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .copied()
                        .map(f32::from_le_bytes)
                        .collect::<Vec<f32>>(),
                )
            } else {
                None
            };
            super::general::finalize_pmtiles_rgba(
                &mut rgba,
                alpha_f32.as_deref(),
                params.color_formula,
                out_dim as usize,
                eff_fmt,
                params.return_mask,
            )
        } else {
            rendered
        }
    } else {
        render_pmtiles_general_raster(
            &PmTilesRasterGrid {
                grid_tiles: &grid_tiles,
                grid_w: layout.grid_w,
                grid_h: layout.grid_h,
                n_channels,
                alpha_src: alpha_src.as_ref(),
                continuous_alpha,
            },
            &bands,
            layout.general_layout(out_dim),
            PmTilesGeneralOutput {
                opts: general_opts,
                format: eff_fmt,
                color_formula: params.color_formula,
                custom_cmap: params.custom_cmap,
            },
        )?
    };

    Ok(PmTilesRenderedTile {
        raw_bytes,
        eff_fmt,
        out_dim,
        bbox_3857,
    })
}

#[cfg(test)]
mod tests;
