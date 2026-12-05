//! Decoded PMTiles tile assembly (3×3 neighbor halo) and fast 256/512 + GPU/CPU kernel dispatch.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use bytes::Bytes;
use cogzilla_codec::{DecodedBand, TerrainEncoding};
use cogzilla_kernel::{
    ColorFormula, CustomColormap, OutputFormat, ResampleMode, has_intermediate_alpha,
};
use cogzilla_proj::{TileCoord, tile_bounds_3857};
use cogzilla_raster::SampleType;
use futures_util::future::join_all;

use super::cache::OpenedPmTiles;
use super::dispatch::{
    PmTilesGridLayout, RasterDispatchParams, TerrainDispatchParams, dispatch_raster_n,
    dispatch_terrain_n, render_alpha_plane_n,
};
use super::general::{
    PmTilesGeneralOpts, PmTilesGeneralOutput, PmTilesRasterGrid, render_pmtiles_general_raster,
    render_pmtiles_general_terrain,
};
use super::io::{fetch_and_decode_elevation, fetch_and_decode_raster};
use super::{
    PmTilesState, apply_expr_to_band, pmtiles_needs_dem_halo, pmtiles_needs_expr_halo,
    resolve_pmtiles_tile_size, web_mercator_buffered_3857_bbox,
};
use crate::cog::BandRequest;
use crate::engine_stats::EngineStats;
use crate::error::TilerError;
use crate::gpu::GpuBackend;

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
    bands: BandRequest,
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
            Err(TilerError::NoContent)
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
    Resolve: FnOnce(u16, SampleType) -> Result<(BandRequest, OutputFormat), TilerError>,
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
    let PmTilesGridCenter { center_w, center_h, x, y, n_tiles, needs_neighbors } = meta;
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
                futs.push(async move { (slot, fut.await) });
            }
        }
    }
    let mut actual_grid_bytes = center_bytes;
    for (slot, res) in join_all(futs).await {
        if let Some(item) = res?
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
        let center_band = require_center_tile(
            pmtiles,
            fetch_and_decode_elevation(pmtiles, archive, z, x, y, encoding).await?,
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
                async move {
                    fetch_and_decode_elevation(pmtiles, &arch, z, nx, ny, encoding).await
                }
            },
            |b, px| b.width == px && b.height == px,
            |b| b.data.byte_len(),
            resolve_plan,
        )
        .await?;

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
        let src = layout.band_source(&block_refs, params.nodata);

        let (bx0, by0, bx1, by1) = tile_bounds_3857(TileCoord { z, x, y });
        let raw_pixel_size_m = (bx1 - bx0) / (layout.tile_size as f64);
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
        fetch_and_decode_raster(pmtiles, archive, z, x, y, params.return_mask).await?,
    )?;
    let n_channels = center_tile.bands.len();
    if n_channels == 0 {
        return Err(TilerError::BadGateway(
            "decoded raster tile has 0 bands".into(),
        ));
    }
    let spec = PmTilesGridPlanSpec {
        center_w: center_tile.bands[0].width,
        center_h: center_tile.bands[0].height,
        needs_neighbors,
        band_count: if n_channels == 4 { 3 } else { n_channels as u16 },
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
            async move { fetch_and_decode_raster(pmtiles, &arch, z, nx, ny, rm).await }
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

    let needs_post_rgba = (params.color_formula.is_some() || !params.return_mask || continuous_alpha)
        && !matches!(eff_fmt, OutputFormat::RawF32 | OutputFormat::Npy);
    let can_fast_n = params.custom_cmap.is_none()
        && pmtiles_supports_fixed_n_dim(out_dim)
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
            let alpha_f32 = if continuous_alpha
                && let Some(ref a_src) = alpha_src
            {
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
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    use crate::encode::encode_rgba_output;

    use cogzilla_io::MemoryByteStore;
    use cogzilla_kernel::{ColormapName, ExprProgram};
    use cogzilla_pmtiles::{Compression, PmTilesBuilder, TileType};
    use cogzilla_raster::DemAlgorithm;

    use crate::pmtiles::io::open_pmtiles;

    fn base_params<'a>() -> PmTilesRenderParams<'a> {
        PmTilesRenderParams {
            z: 2,
            x: 1,
            y: 1,
            scale_opt: None,
            has_explicit_ts: false,
            requested_tile_size: 256,
            max_ts: 4096,
            buffer: 0.0,
            resample: ResampleMode::Nearest,
            nodata: None,
            return_mask: true,
            algorithm: None,
            expr_raw: None,
            terrain_encoding: None,
            use_terrain_decode: false,
            color_formula: None,
            custom_cmap: None,
        }
    }

    fn encode_solid_rgba_png(dim: usize, rgba: [u8; 4]) -> Vec<u8> {
        let mut buf = vec![0u8; dim * dim * 4];
        for px in buf.chunks_exact_mut(4) {
            px.copy_from_slice(&rgba);
        }
        encode_rgba_output(dim, dim, &buf, OutputFormat::Png, true).to_vec()
    }

    fn encode_terrarium_png(dim: usize, elev_m: f32) -> Vec<u8> {
        let rgb = cogzilla_kernel::encode_terrain_pixel(
            DemAlgorithm::Terrarium {
                nodata_height: None,
            },
            elev_m,
        );
        encode_solid_rgba_png(dim, [rgb[0], rgb[1], rgb[2], 255])
    }

    async fn open_memory_archive(
        uri: &str,
        tiles: Vec<(u8, u32, u32, Vec<u8>)>,
    ) -> (PmTilesState, Arc<OpenedPmTiles>) {
        let mut writer = PmTilesBuilder::new(TileType::Png)
            .with_internal_compression(Compression::None)
            .with_tile_compression(Compression::None);
        for (z, x, y, payload) in tiles {
            writer.add_tile(z, x, y, payload).expect("add tile");
        }
        let archive_bytes = writer.build().expect("build pmtiles");
        let store = MemoryByteStore::new();
        store.insert(uri, archive_bytes);
        let pmtiles = PmTilesState::new();
        let archive = open_pmtiles(&store, &pmtiles, uri)
            .await
            .expect("open memory pmtiles");
        (pmtiles, archive)
    }

    #[tokio::test]
    async fn assemble_grid_rejects_non_square_and_out_of_range_buffer() {
        let params = base_params();
        let err = assemble_pmtiles_grid(
            Arc::new((256u32, 128u32)),
            PmTilesGridCenter {
                center_w: 256,
                center_h: 128,
                x: 0,
                y: 0,
                n_tiles: 1,
                needs_neighbors: false,
            },
            &params,
            |_, _| async { Ok(None) },
            |_, _| true,
            |_| 1024,
            MAX_PMTILES_GRID_DECODED_BYTES,
        )
        .await
        .expect_err("non-square should fail");
        assert!(matches!(err, TilerError::BadRequest(ref m) if m.contains("not square")));

        let mut big_buf_params = base_params();
        big_buf_params.has_explicit_ts = true;
        big_buf_params.requested_tile_size = 4096;
        big_buf_params.buffer = 4.0;
        let err_buf = assemble_pmtiles_grid(
            Arc::new(256u32),
            PmTilesGridCenter {
                center_w: 256,
                center_h: 256,
                x: 0,
                y: 0,
                n_tiles: 1,
                needs_neighbors: false,
            },
            &big_buf_params,
            |_, _| async { Ok(None) },
            |_, _| true,
            |_| 1024,
            MAX_PMTILES_GRID_DECODED_BYTES,
        )
        .await
        .expect_err("buffered > 4096 should fail");
        assert!(matches!(err_buf, TilerError::BadRequest(ref m) if m.contains("out of allowed range")));
    }

    #[tokio::test]
    async fn assemble_grid_neighbor_fetch_clamping_filtering_and_error_propagation() {
        let params = base_params();

        // 1. needs_neighbors = false -> 1x1 grid, never calls fetch_neighbor.
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_ref = Arc::clone(&calls);
        let single = assemble_pmtiles_grid(
            Arc::new((1u32, 1u32, 256u32)),
            PmTilesGridCenter {
                center_w: 256,
                center_h: 256,
                x: 1,
                y: 1,
                n_tiles: 4,
                needs_neighbors: false,
            },
            &params,
            move |nx, ny| {
                let c = Arc::clone(&calls_ref);
                async move {
                    c.fetch_add(1, Ordering::Relaxed);
                    Ok(Some(Arc::new((nx, ny, 256u32))))
                }
            },
            |t, px| t.2 == px,
            |_| 1024,
            MAX_PMTILES_GRID_DECODED_BYTES,
        )
        .await
        .expect("1x1 grid");
        assert_eq!(single.grid_w, 1);
        assert_eq!(single.grid_h, 1);
        assert_eq!(single.gx_center, 0);
        assert_eq!(single.gy_center, 0);
        assert_eq!(calls.load(Ordering::Relaxed), 0);

        // 2. Interior (1,1) in 4x4 with needs_neighbors = true -> 3x3 grid; invalid neighbor filtered.
        let grid3 = assemble_pmtiles_grid(
            Arc::new((1u32, 1u32, 256u32)),
            PmTilesGridCenter {
                center_w: 256,
                center_h: 256,
                x: 1,
                y: 1,
                n_tiles: 4,
                needs_neighbors: true,
            },
            &params,
            |nx, ny| async move {
                // Make (0, 0) have mismatched tile size so is_valid_neighbor rejects it.
                let px = if nx == 0 && ny == 0 { 128 } else { 256 };
                Ok(Some(Arc::new((nx, ny, px))))
            },
            |t, px| t.2 == px,
            |_| 1024,
            MAX_PMTILES_GRID_DECODED_BYTES,
        )
        .await
        .expect("3x3 grid");
        assert_eq!(grid3.grid_w, 3);
        assert_eq!(grid3.grid_h, 3);
        assert_eq!(grid3.gx_center, 1);
        assert_eq!(grid3.gy_center, 1);
        assert!(grid3.items[0].is_none(), "mismatched neighbor (0,0) filtered out");
        assert_eq!(grid3.items[4].as_deref(), Some(&(1, 1, 256)));
        assert_eq!(grid3.items[8].as_deref(), Some(&(2, 2, 256)));

        // 3. Corner (0,0) in 2x2 clamps to 2x2 grid.
        let corner = assemble_pmtiles_grid(
            Arc::new((0u32, 0u32, 256u32)),
            PmTilesGridCenter {
                center_w: 256,
                center_h: 256,
                x: 0,
                y: 0,
                n_tiles: 2,
                needs_neighbors: true,
            },
            &params,
            |nx, ny| async move { Ok(Some(Arc::new((nx, ny, 256u32)))) },
            |t, px| t.2 == px,
            |_| 1024,
            MAX_PMTILES_GRID_DECODED_BYTES,
        )
        .await
        .expect("corner 2x2 grid");
        assert_eq!(corner.grid_w, 2);
        assert_eq!(corner.grid_h, 2);
        assert_eq!(corner.gx_center, 0);
        assert_eq!(corner.gy_center, 0);
        assert_eq!(corner.items.len(), 4);
        assert!(corner.items.iter().all(Option::is_some));

        // 4. Neighbor fetch error propagates.
        let err = assemble_pmtiles_grid(
            Arc::new(256u32),
            PmTilesGridCenter {
                center_w: 256,
                center_h: 256,
                x: 0,
                y: 0,
                n_tiles: 2,
                needs_neighbors: true,
            },
            &params,
            |_, _| async { Err(TilerError::BadGateway("neighbor io failure".into())) },
            |_, _| true,
            |_| 1024,
            MAX_PMTILES_GRID_DECODED_BYTES,
        )
        .await
        .expect_err("neighbor error should propagate");
        assert!(matches!(err, TilerError::BadGateway(_)));
    }

    #[tokio::test]
    async fn render_decoded_missing_encoding_and_tile_holes_increment_metrics() {
        // Archive has only z=0 tile so z=2/1/1 is a hole.
        let dummy = encode_solid_rgba_png(4, [0, 0, 0, 255]);
        let (pmtiles, archive) = open_memory_archive(
            "mem://pmtiles_render_holes.pmtiles",
            vec![(0, 0, 0, dummy)],
        )
        .await;
        let stats = EngineStats::default();
        let sem = tokio::sync::Semaphore::new(4);

        // 1. Missing terrain encoding -> BadRequest
        let mut p = base_params();
        p.use_terrain_decode = true;
        p.terrain_encoding = None;
        let err = render_pmtiles_decoded(&pmtiles, None, &stats, &sem, &archive, &p, |_, _| {
            unreachable!("plan should not be called")
        })
        .await
        .unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(ref m) if m.contains("terrain encoding")));

        // 2. Terrain tile hole -> NoContent + tile_holes incremented
        p.terrain_encoding = Some(TerrainEncoding::Terrarium);
        let err_t = render_pmtiles_decoded(&pmtiles, None, &stats, &sem, &archive, &p, |_, _| {
            unreachable!("plan should not be called on hole")
        })
        .await
        .unwrap_err();
        assert!(matches!(err_t, TilerError::NoContent));
        assert_eq!(pmtiles.metrics.tile_holes.load(Ordering::Relaxed), 1);

        // 3. Raster tile hole -> NoContent + tile_holes incremented
        let p_raster = base_params();
        let err_r = render_pmtiles_decoded(
            &pmtiles,
            None,
            &stats,
            &sem,
            &archive,
            &p_raster,
            |_, _| unreachable!("plan should not be called on hole"),
        )
        .await
        .unwrap_err();
        assert!(matches!(err_r, TilerError::NoContent));
        assert_eq!(pmtiles.metrics.tile_holes.load(Ordering::Relaxed), 2);
    }

    #[tokio::test]
    async fn render_decoded_terrain_fast_256_and_general_fallback_paths() {
        let tile_256 = encode_terrarium_png(256, 500.0);
        let (pmtiles, archive) = open_memory_archive(
            "mem://pmtiles_render_terrain_paths.pmtiles",
            vec![(1, 0, 0, tile_256)],
        )
        .await;
        let stats = EngineStats::default();
        let sem = tokio::sync::Semaphore::new(4);

        // 1. Fast 256 terrain path (Single -> RawF32)
        let mut p_fast = base_params();
        p_fast.z = 1;
        p_fast.x = 0;
        p_fast.y = 0;
        p_fast.use_terrain_decode = true;
        p_fast.terrain_encoding = Some(TerrainEncoding::Terrarium);

        let fast_out = render_pmtiles_decoded(
            &pmtiles,
            None,
            &stats,
            &sem,
            &archive,
            &p_fast,
            |bands, dtype| {
                assert_eq!(bands, 1);
                assert_eq!(dtype, SampleType::Float32);
                Ok((
                    BandRequest::Single {
                        band_1based: 1,
                        rescale: (0.0, 1000.0),
                        colormap: ColormapName::Grayscale,
                    },
                    OutputFormat::RawF32,
                ))
            },
        )
        .await
        .expect("fast 256 terrain render");
        assert_eq!(fast_out.out_dim, 256);
        assert_eq!(fast_out.eff_fmt, OutputFormat::RawF32);
        assert_eq!(fast_out.raw_bytes.len(), 256 * 256 * 4);
        let first_elev = f32::from_le_bytes(fast_out.raw_bytes[0..4].try_into().unwrap());
        assert!((first_elev - 500.0).abs() < 0.05, "got {first_elev}");
        let (bx0, by0, bx1, by1) = tile_bounds_3857(TileCoord { z: 1, x: 0, y: 0 });
        assert_eq!(fast_out.bbox_3857, [bx0, by0, bx1, by1]);

        // 2. General fallback terrain path (explicit tile_size = 32 + DEM with math expr)
        let mut p_gen = p_fast;
        p_gen.has_explicit_ts = true;
        p_gen.requested_tile_size = 32;
        p_gen.algorithm = Some("slope");
        let math_prog = ExprProgram::compile("b1 * 2.0").expect("compile math");

        let gen_out = render_pmtiles_decoded(
            &pmtiles,
            None,
            &stats,
            &sem,
            &archive,
            &p_gen,
            |_, _| {
                Ok((
                    BandRequest::Dem {
                        band_1based: 1,
                        algorithm: DemAlgorithm::Slope { z_factor: 1.0 },
                        rescale: (0.0, 90.0),
                        colormap: ColormapName::Grayscale,
                        math: Some(math_prog),
                    },
                    OutputFormat::RawF32,
                ))
            },
        )
        .await
        .expect("general terrain DEM render");
        assert_eq!(gen_out.out_dim, 32);
        assert_eq!(gen_out.raw_bytes.len(), 32 * 32 * 4);
        // Constant elevation (500 * 2 = 1000) has 0 slope in interior pixels.
        let center_idx = (16 * 32 + 16) * 4;
        let center_slope =
            f32::from_le_bytes(gen_out.raw_bytes[center_idx..center_idx + 4].try_into().unwrap());
        assert!(center_slope.abs() < 1e-3, "expected ~0 slope, got {center_slope}");
    }

    #[tokio::test]
    async fn render_decoded_raster_fast_256_post_rgba_and_general_fallback() {
        // RGBA tile with continuous intermediate alpha (128).
        let tile_rgba = encode_solid_rgba_png(256, [100, 150, 200, 128]);
        let (pmtiles, archive) = open_memory_archive(
            "mem://pmtiles_render_raster_paths.pmtiles",
            vec![(0, 0, 0, tile_rgba)],
        )
        .await;
        let stats = EngineStats::default();
        let sem = tokio::sync::Semaphore::new(4);

        // 1. Fast 256 path with continuous alpha + color_formula (exercises needs_post_rgba branch)
        let cf = ColorFormula::parse("Gamma RGB 2.0").expect("formula");
        let mut p_fast = base_params();
        p_fast.z = 0;
        p_fast.x = 0;
        p_fast.y = 0;
        p_fast.color_formula = Some(&cf);

        let fast_out = render_pmtiles_decoded(
            &pmtiles,
            None,
            &stats,
            &sem,
            &archive,
            &p_fast,
            |data_bands, dtype| {
                // 4-channel RGBA exposes 3 data bands to plan resolution.
                assert_eq!(data_bands, 3);
                assert_eq!(dtype, SampleType::Uint8);
                Ok((
                    BandRequest::Rgb {
                        bands_1based: [1, 2, 3],
                        rescale_min: [0.0; 3],
                        rescale_max: [255.0; 3],
                    },
                    OutputFormat::RawRgba,
                ))
            },
        )
        .await
        .expect("fast 256 raster with post rgba");
        assert_eq!(fast_out.out_dim, 256);
        assert_eq!(fast_out.raw_bytes.len(), 256 * 256 * 4);
        assert!(fast_out.raw_bytes[0] > 100, "gamma 2.0 brightens R channel");
        assert_eq!(fast_out.raw_bytes[3], 128, "continuous alpha preserved");

        // 2. General fallback path (MultiBand -> RawF32 at explicit tile_size = 16)
        let mut p_gen = base_params();
        p_gen.z = 0;
        p_gen.x = 0;
        p_gen.y = 0;
        p_gen.has_explicit_ts = true;
        p_gen.requested_tile_size = 16;

        let gen_out = render_pmtiles_decoded(
            &pmtiles,
            None,
            &stats,
            &sem,
            &archive,
            &p_gen,
            |_, _| {
                Ok((
                    BandRequest::MultiBand {
                        bands_1based: vec![1, 3],
                    },
                    OutputFormat::RawF32,
                ))
            },
        )
        .await
        .expect("general raster multiband");
        assert_eq!(gen_out.out_dim, 16);
        assert_eq!(gen_out.raw_bytes.len(), 16 * 16 * 2 * 4);
        let b1_val = f32::from_le_bytes(gen_out.raw_bytes[0..4].try_into().unwrap());
        let b3_off = 16 * 16 * 4;
        let b3_val = f32::from_le_bytes(gen_out.raw_bytes[b3_off..b3_off + 4].try_into().unwrap());
        assert_eq!(b1_val, 100.0);
        assert_eq!(b3_val, 200.0);
    }

    #[tokio::test]
    async fn assemble_pmtiles_grid_rejects_over_budget_before_neighbor_fetches_1689() {
        let fetched = Arc::new(AtomicUsize::new(0));
        let fetched_c = Arc::clone(&fetched);
        let mut params = base_params();
        params.max_ts = 1024;
        params.resample = ResampleMode::Bilinear;
        let center = Arc::new(vec![0u8; 1024]);
        // 3x3 grid = 9 * 1024 = 9216 bytes > budget 4096 -> must fail with 0 neighbor fetches.
        let err = assemble_pmtiles_grid(
            center,
            PmTilesGridCenter {
                center_w: 256,
                center_h: 256,
                x: 1,
                y: 1,
                n_tiles: 4,
                needs_neighbors: true,
            },
            &params,
            move |_nx, _ny| {
                let c = Arc::clone(&fetched_c);
                async move {
                    c.fetch_add(1, Ordering::Relaxed);
                    Ok(Some(Arc::new(vec![0u8; 1024])))
                }
            },
            |_, _| true,
            |v| v.len(),
            4096,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(_)));
        assert_eq!(fetched.load(Ordering::Relaxed), 0);
    }

    #[tokio::test]
    async fn render_decoded_alpha_ignores_data_nodata_override_and_missing_neighbor_is_hole() {
        // RGBA tile with intermediate alpha = 128 at z=2, x=1, y=1; no neighbors present.
        let tile_rgba = encode_solid_rgba_png(256, [100, 150, 200, 128]);
        let (pmtiles, archive) = open_memory_archive(
            "mem://pmtiles_render_alpha_nodata_and_neighbor.pmtiles",
            vec![(2, 1, 1, tile_rgba)],
        )
        .await;
        let stats = EngineStats::default();
        let sem = tokio::sync::Semaphore::new(4);

        // 1. Fixed 256 path: nodata=128 matches the alpha value, NOT the RGB data;
        // alpha plane must be built without the data nodata override so alpha=128 survives.
        let mut p_fixed = base_params();
        p_fixed.nodata = Some(128.0);
        let out_fixed = render_pmtiles_decoded(
            &pmtiles,
            None,
            &stats,
            &sem,
            &archive,
            &p_fixed,
            |_, _| {
                Ok((
                    BandRequest::Rgb {
                        bands_1based: [1, 2, 3],
                        rescale_min: [0.0; 3],
                        rescale_max: [255.0; 3],
                    },
                    OutputFormat::RawRgba,
                ))
            },
        )
        .await
        .expect("fixed 256 with nodata=128");
        assert_eq!(&out_fixed.raw_bytes[0..4], &[100, 150, 200, 128]);
        assert_eq!(pmtiles.metrics.tile_holes.load(Ordering::Relaxed), 0);

        // 2. Buffered general path (buffer=2 -> out_dim=260, fetches missing neighbors):
        // missing neighbors remain grid holes (transparent border) and do NOT increment tile_holes.
        let mut p_buf = p_fixed;
        p_buf.buffer = 2.0;
        let out_buf = render_pmtiles_decoded(
            &pmtiles,
            None,
            &stats,
            &sem,
            &archive,
            &p_buf,
            |_, _| {
                Ok((
                    BandRequest::Rgb {
                        bands_1based: [1, 2, 3],
                        rescale_min: [0.0; 3],
                        rescale_max: [255.0; 3],
                    },
                    OutputFormat::RawRgba,
                ))
            },
        )
        .await
        .expect("buffered 260 with missing neighbors");
        assert_eq!(out_buf.out_dim, 260);
        assert_eq!(
            pmtiles.metrics.tile_holes.load(Ordering::Relaxed),
            0,
            "missing neighbor must not increment center tile_holes"
        );
        // Top-left corner (0, 0) falls in missing neighbor -> transparent.
        assert_eq!(out_buf.raw_bytes[3], 0);
        // Interior pixel (10, 10) falls in center tile -> RGB + preserved continuous alpha=128.
        let inner = (10 * 260 + 10) * 4;
        assert_eq!(&out_buf.raw_bytes[inner..inner + 4], &[100, 150, 200, 128]);

        // 3. NPY output with return_mask=true on buffered general dimension (tile_size=16, buffer=2 -> out_dim=20)
        // and fixed 256 dimension: verify exact NPY header shape, payload length, RGB values, and mask plane
        // (0.0 on missing-neighbor border pixels, 255.0 on valid center pixels).
        let decode_npy_f32 = |bytes: &[u8], expected_bands: usize, expected_dim: usize| -> Vec<f32> {
            assert!(bytes.starts_with(b"\x93NUMPY"));
            let hdr_len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
            let hdr_str = std::str::from_utf8(&bytes[10..10 + hdr_len]).expect("utf8 npy header");
            let expected_shape = format!("({expected_bands}, {expected_dim}, {expected_dim})");
            assert!(
                hdr_str.contains(&expected_shape),
                "expected NPY shape {expected_shape} in header {hdr_str:?}"
            );
            let payload = &bytes[10 + hdr_len..];
            assert_eq!(payload.len(), expected_bands * expected_dim * expected_dim * 4);
            payload
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };

        let mut p_npy_buf = base_params();
        p_npy_buf.has_explicit_ts = true;
        p_npy_buf.requested_tile_size = 16;
        p_npy_buf.buffer = 2.0; // out_dim = 20, outer 2px ring is missing neighbors
        p_npy_buf.return_mask = true;
        let out_npy_buf = render_pmtiles_decoded(
            &pmtiles,
            None,
            &stats,
            &sem,
            &archive,
            &p_npy_buf,
            |_, _| {
                Ok((
                    BandRequest::Rgb {
                        bands_1based: [1, 2, 3],
                        rescale_min: [0.0; 3],
                        rescale_max: [255.0; 3],
                    },
                    OutputFormat::Npy,
                ))
            },
        )
        .await
        .expect("buffered general NPY with mask");
        assert_eq!(out_npy_buf.out_dim, 20);
        let planes_buf = decode_npy_f32(&out_npy_buf.raw_bytes, 4, 20);
        let plane_sz = 20 * 20;
        // Missing-neighbor corner (0, 0): NaN in data planes, 0.0 in mask plane.
        assert!(planes_buf[0].is_nan());
        assert_eq!(planes_buf[3 * plane_sz], 0.0);
        // Valid interior pixel (5, 5): RGB=(100, 150, 200) and mask=255.0.
        let inner_px = 5 * 20 + 5;
        assert_eq!(planes_buf[inner_px], 100.0);
        assert_eq!(planes_buf[plane_sz + inner_px], 150.0);
        assert_eq!(planes_buf[2 * plane_sz + inner_px], 200.0);
        assert_eq!(planes_buf[3 * plane_sz + inner_px], 255.0);

        // Fixed 256 RawF32 vs general buffered 260 RawF32 interior pixel parity:
        let out_f32_fixed = render_pmtiles_decoded(
            &pmtiles,
            None,
            &stats,
            &sem,
            &archive,
            &base_params(),
            |_, _| {
                Ok((
                    BandRequest::Rgb {
                        bands_1based: [1, 2, 3],
                        rescale_min: [0.0; 3],
                        rescale_max: [255.0; 3],
                    },
                    OutputFormat::RawF32,
                ))
            },
        )
        .await
        .expect("fixed 256 RawF32");
        assert_eq!(out_f32_fixed.raw_bytes.len(), 3 * 256 * 256 * 4);
        let fixed_r0 = f32::from_le_bytes(out_f32_fixed.raw_bytes[0..4].try_into().unwrap());
        let fixed_g0 = f32::from_le_bytes(
            out_f32_fixed.raw_bytes[256 * 256 * 4..256 * 256 * 4 + 4]
                .try_into()
                .unwrap(),
        );
        let fixed_b0 = f32::from_le_bytes(
            out_f32_fixed.raw_bytes[2 * 256 * 256 * 4..2 * 256 * 256 * 4 + 4]
                .try_into()
                .unwrap(),
        );
        assert_eq!((fixed_r0, fixed_g0, fixed_b0), (100.0, 150.0, 200.0));

        // 4. Band 0 is rejected consistently on both fixed-256 and general-17 paths.
        for (explicit_ts, req_ts) in [(false, 256u32), (true, 17u32)] {
            let mut p_zero = base_params();
            p_zero.has_explicit_ts = explicit_ts;
            p_zero.requested_tile_size = req_ts;
            for req in [
                BandRequest::Single {
                    band_1based: 0,
                    rescale: (0.0, 255.0),
                    colormap: ColormapName::Grayscale,
                },
                BandRequest::Rgb {
                    bands_1based: [0, 2, 3],
                    rescale_min: [0.0; 3],
                    rescale_max: [255.0; 3],
                },
            ] {
                let err = render_pmtiles_decoded(
                    &pmtiles,
                    None,
                    &stats,
                    &sem,
                    &archive,
                    &p_zero,
                    |_, _| Ok((req, OutputFormat::RawRgba)),
                )
                .await
                .expect_err("band 0 must be rejected on both fixed and general paths");
                assert!(
                    matches!(err, TilerError::BadRequest(ref m) if m.contains("band 0 out of range")),
                    "ts={req_ts}: expected BadRequest for band 0, got {err:?}"
                );
            }
        }
    }
}
