//! Fast 256×256 and 512×512 GPU/CPU kernel dispatch for decoded PMTiles terrain and raster tiles.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use bytes::Bytes;
use cogzilla_codec::{DecodedBand, DecodedTile};
use cogzilla_kernel::{
    ColormapName, OutputFormat, ResampleMode, RgbStyle, SingleBandStyle, render_bandmath1,
    render_bandmath2, render_bandmath3, render_dem_algorithm, render_expr_vm, render_rgb_bands,
    render_sar_rgb, render_single_band, render_terrain_tile,
};

use super::build_pmtiles_coord_plan;
use crate::cog::{BandRequest, run_cpu_render_with_semaphore, run_heavy_cpu_render_with_semaphore};
use crate::engine_stats::EngineStats;
use crate::encode::encode_rgba_output;
use crate::error::TilerError;
use crate::gpu::GpuBackend;

/// Tile-grid layout for fixed-size (`N x N`) PMTiles tile rendering.
#[derive(Debug, Clone, Copy)]
pub struct PmTilesGridLayout {
    /// Source tile edge size in pixels.
    pub tile_px: u32,
    /// Unbuffered output tile edge size in pixels.
    pub tile_size: u32,
    /// Border buffer in output pixels.
    pub buffer: f32,
    /// Center-tile X offset in the assembled grid (pixels).
    pub ox: u32,
    /// Center-tile Y offset in the assembled grid (pixels).
    pub oy: u32,
    /// Assembled grid width in tiles.
    pub grid_w: u32,
    /// Assembled grid height in tiles.
    pub grid_h: u32,
}

/// Parameters for [`dispatch_terrain_n`].
#[derive(Debug, Clone, Copy)]
pub struct TerrainDispatchParams<'a> {
    /// Assembled elevation band source.
    pub src: &'a cogzilla_kernel::BandSource<'a>,
    /// Band/DEM/terrain rendering request.
    pub bands: &'a BandRequest,
    /// Tile-grid layout.
    pub layout: PmTilesGridLayout,
    /// Ground or Mercator pixel size in meters.
    pub pixel_size_m: f32,
    /// Resampling kernel.
    pub resample: ResampleMode,
    /// Encoded output format.
    pub format: OutputFormat,
}

pub async fn dispatch_terrain_n<const N: usize>(
    gpu: Option<&GpuBackend>,
    stats: &EngineStats,
    cpu_render_sem: &tokio::sync::Semaphore,
    params: &TerrainDispatchParams<'_>,
) -> Result<Bytes, TilerError> {
    let TerrainDispatchParams {
        src,
        bands,
        layout: PmTilesGridLayout { tile_px, tile_size, buffer, ox, oy, grid_w, grid_h },
        pixel_size_m,
        resample,
        format,
    } = *params;
    let plan = build_pmtiles_coord_plan::<N>(tile_px, tile_size, buffer, ox, oy, grid_w, grid_h);
    match bands {
        BandRequest::Dem {
            algorithm,
            rescale,
            colormap,
            ..
        } => {
            let style = SingleBandStyle {
                rescale_min: rescale.0,
                rescale_max: rescale.1,
                colormap: *colormap,
                resample,
                format,
            };
            if let Some(gpu) = gpu
                && let Some(bytes) = gpu
                    .try_render_dem::<N>(
                        None,
                        &plan,
                        src,
                        crate::gpu_types::DemTileParams::isotropic(*algorithm, pixel_size_m),
                        &style,
                    )
                    .await
            {
                stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                return Ok(bytes);
            }
            Ok(run_cpu_render_with_semaphore(cpu_render_sem, N, resample, || {
                render_dem_algorithm::<N>(&plan, src, *algorithm, pixel_size_m, &style)
            })
            .await)
        }
        BandRequest::Terrain { algorithm, .. } => {
            if let Some(gpu) = gpu
                && let Some(bytes) = gpu
                    .try_render_terrain::<N>(
                        None,
                        &plan,
                        src,
                        crate::gpu_types::TerrainOutputParams {
                            algorithm: *algorithm,
                            resample,
                            format,
                        },
                    )
                    .await
            {
                stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                return Ok(bytes);
            }
            Ok(run_cpu_render_with_semaphore(cpu_render_sem, N, resample, || {
                render_terrain_tile::<N>(&plan, src, *algorithm, resample, format)
            })
            .await)
        }
        BandRequest::Single {
            rescale, colormap, ..
        } => {
            let style = SingleBandStyle {
                rescale_min: rescale.0,
                rescale_max: rescale.1,
                colormap: *colormap,
                resample,
                format,
            };
            Ok(run_cpu_render_with_semaphore(cpu_render_sem, N, resample, || render_single_band::<N>(&plan, src, &style)).await)
        }
        BandRequest::CustomExpr {
            prog,
            rescale,
            colormap,
        } => {
            for &b in &prog.used_bands {
                if b > 1 {
                    return Err(TilerError::BadRequest(format!(
                        "expression references band b{b}, but terrain PMTiles has 1 elevation band"
                    )));
                }
            }
            let style = SingleBandStyle {
                rescale_min: rescale.0,
                rescale_max: rescale.1,
                colormap: *colormap,
                resample,
                format,
            };
            let ifd_dims = (grid_w * tile_px, grid_h * tile_px);
            Ok(run_heavy_cpu_render_with_semaphore(cpu_render_sem, || {
                render_expr_vm::<N>(&plan, std::slice::from_ref(src), prog, &style, ifd_dims)
            })
            .await)
        }
        _ => Err(TilerError::BadRequest(
            "requested multi-band operation is not supported on 1-band terrain PMTiles".into(),
        )),
    }
}

/// Parameters for [`dispatch_raster_n`].
#[derive(Debug, Clone, Copy)]
pub struct RasterDispatchParams<'a> {
    /// Decoded source tiles in row-major grid order.
    pub grid_tiles: &'a [Option<Arc<DecodedTile>>],
    /// Number of channels per decoded tile.
    pub n_channels: usize,
    /// Band/expression rendering request.
    pub bands: &'a BandRequest,
    /// Tile-grid layout.
    pub layout: PmTilesGridLayout,
    /// Resampling kernel.
    pub resample: ResampleMode,
    /// Optional nodata override.
    pub nodata_override: Option<f64>,
    /// Encoded output format.
    pub format: OutputFormat,
}

pub async fn dispatch_raster_n<const N: usize>(
    cpu_render_sem: &tokio::sync::Semaphore,
    params: &RasterDispatchParams<'_>,
) -> Result<Bytes, TilerError> {
    let RasterDispatchParams {
        grid_tiles,
        n_channels,
        bands,
        layout: PmTilesGridLayout { tile_px, tile_size, buffer, ox, oy, grid_w, grid_h },
        resample,
        nodata_override,
        format,
    } = *params;
    let plan = build_pmtiles_coord_plan::<N>(tile_px, tile_size, buffer, ox, oy, grid_w, grid_h);
    let make_src = |b0: usize| -> Result<Vec<Option<&DecodedBand>>, TilerError> {
        if b0 >= n_channels {
            return Err(TilerError::BadRequest(format!(
                "band {} out of range (PMTiles tile has {n_channels} channels)",
                b0 + 1
            )));
        }
        Ok(grid_tiles
            .iter()
            .map(|opt| opt.as_ref().and_then(|t| t.bands.get(b0)))
            .collect())
    };
    fn wrap_src<'a>(
        refs: &'a [Option<&'a DecodedBand>],
        grid_w: u32,
        grid_h: u32,
        tile_px: u32,
        nodata_override: Option<f64>,
    ) -> cogzilla_kernel::BandSource<'a> {
        cogzilla_kernel::BandSource::new(
            grid_w * tile_px,
            grid_h * tile_px,
            tile_px,
            tile_px,
            0,
            0,
            grid_w,
            grid_h,
            refs,
        )
        .with_nodata_override(nodata_override)
    }
    macro_rules! band_src {
        ($refs:expr) => {
            wrap_src($refs, grid_w, grid_h, tile_px, nodata_override)
        };
    }

    match bands {
        BandRequest::Single {
            band_1based,
            rescale,
            colormap,
        } => {
            let refs = make_src(band_1based.saturating_sub(1) as usize)?;
            let src = band_src!(&refs);
            let style = SingleBandStyle {
                rescale_min: rescale.0,
                rescale_max: rescale.1,
                colormap: *colormap,
                resample,
                format,
            };
            Ok(run_cpu_render_with_semaphore(cpu_render_sem, N, resample, || render_single_band::<N>(&plan, &src, &style)).await)
        }
        BandRequest::Rgb {
            bands_1based,
            rescale_min,
            rescale_max,
        } => {
            let r_refs = make_src(bands_1based[0].saturating_sub(1) as usize)?;
            let g_refs = make_src(bands_1based[1].saturating_sub(1) as usize)?;
            let b_refs = make_src(bands_1based[2].saturating_sub(1) as usize)?;
            let srcs = [band_src!(&r_refs), band_src!(&g_refs), band_src!(&b_refs)];
            let style = RgbStyle {
                rescale_min: *rescale_min,
                rescale_max: *rescale_max,
                resample,
                format,
            };
            Ok(run_cpu_render_with_semaphore(cpu_render_sem, N, resample, || render_rgb_bands::<N>(&plan, &srcs, &style)).await)
        }
        BandRequest::Spectral {
            expr,
            bands_1based,
            rescale,
            colormap,
        } => {
            let style = SingleBandStyle {
                rescale_min: rescale.0,
                rescale_max: rescale.1,
                colormap: *colormap,
                resample,
                format,
            };
            match expr.required_bands() {
                1 => {
                    let refs = make_src(bands_1based[0].saturating_sub(1) as usize)?;
                    let src = band_src!(&refs);
                    Ok(run_cpu_render_with_semaphore(cpu_render_sem, N, resample, || {
                        render_bandmath1::<N>(&plan, &src, *expr, &style)
                    })
                    .await)
                }
                2 => {
                    let a_refs = make_src(bands_1based[0].saturating_sub(1) as usize)?;
                    let b_refs = make_src(bands_1based[1].saturating_sub(1) as usize)?;
                    let srcs = [band_src!(&a_refs), band_src!(&b_refs)];
                    Ok(run_cpu_render_with_semaphore(cpu_render_sem, N, resample, || {
                        render_bandmath2::<N>(&plan, &srcs, *expr, &style)
                    })
                    .await)
                }
                _ => {
                    let a_refs = make_src(bands_1based[0].saturating_sub(1) as usize)?;
                    let b_refs = make_src(bands_1based[1].saturating_sub(1) as usize)?;
                    let c_refs = make_src(bands_1based[2].saturating_sub(1) as usize)?;
                    let srcs = [band_src!(&a_refs), band_src!(&b_refs), band_src!(&c_refs)];
                    Ok(run_cpu_render_with_semaphore(cpu_render_sem, N, resample, || {
                        render_bandmath3::<N>(&plan, &srcs, *expr, &style)
                    })
                    .await)
                }
            }
        }
        BandRequest::SarRgb {
            bands_1based,
            rescale_min,
            rescale_max,
        } => {
            let a_refs = make_src(bands_1based[0].saturating_sub(1) as usize)?;
            let b_refs = make_src(bands_1based[1].saturating_sub(1) as usize)?;
            let srcs = [band_src!(&a_refs), band_src!(&b_refs)];
            let style = RgbStyle {
                rescale_min: *rescale_min,
                rescale_max: *rescale_max,
                resample,
                format,
            };
            Ok(run_cpu_render_with_semaphore(cpu_render_sem, N, resample, || render_sar_rgb::<N>(&plan, &srcs, &style)).await)
        }
        BandRequest::CustomExpr {
            prog,
            rescale,
            colormap,
        } => {
            let mut ref_vecs = Vec::with_capacity(prog.used_bands.len());
            for &b in &prog.used_bands {
                ref_vecs.push(make_src(b.saturating_sub(1) as usize)?);
            }
            let srcs: Vec<_> = ref_vecs.iter().map(|r| band_src!(r)).collect();
            let style = SingleBandStyle {
                rescale_min: rescale.0,
                rescale_max: rescale.1,
                colormap: *colormap,
                resample,
                format,
            };
            let ifd_dims = (grid_w * tile_px, grid_h * tile_px);
            Ok(run_heavy_cpu_render_with_semaphore(cpu_render_sem, || {
                render_expr_vm::<N>(&plan, &srcs, prog, &style, ifd_dims)
            })
            .await)
        }
        BandRequest::CustomExprRgb {
            progs,
            rescale_min,
            rescale_max,
        } => {
            let mut max_b = 1usize;
            for p in progs {
                for &b in &p.used_bands {
                    max_b = max_b.max(b as usize);
                }
            }
            let mut ref_vecs = Vec::with_capacity(max_b);
            for b0 in 0..max_b {
                ref_vecs.push(make_src(b0)?);
            }
            let srcs: Vec<_> = ref_vecs.iter().map(|r| band_src!(r)).collect();
            let ifd_dims = (grid_w * tile_px, grid_h * tile_px);
            Ok(run_heavy_cpu_render_with_semaphore(cpu_render_sem, || {
                let mut raw = Vec::with_capacity(N * N * 12);
                for ch in 0..3 {
                    let st = SingleBandStyle {
                        rescale_min: rescale_min[ch],
                        rescale_max: rescale_max[ch],
                        colormap: ColormapName::Grayscale,
                        resample,
                        format: OutputFormat::RawF32,
                    };
                    let b_bytes = render_expr_vm::<N>(&plan, &srcs, &progs[ch], &st, ifd_dims);
                    raw.extend_from_slice(&b_bytes);
                }
                let mut rgba = vec![0u8; N * N * 4];
                let n_px = N * N;
                let raw_chunks = raw.as_chunks::<4>().0;
                for i in 0..n_px {
                    let mut valid = true;
                    for ch in 0..3 {
                        let v = f32::from_le_bytes(raw_chunks[ch * n_px + i]);
                        if v.is_nan() {
                            valid = false;
                            break;
                        }
                        let denom =
                            cogzilla_kernel::safe_rescale_denom(rescale_min[ch], rescale_max[ch]);
                        rgba[i * 4 + ch] = (((v - rescale_min[ch]) / denom) * 255.0)
                            .round()
                            .clamp(0.0, 255.0) as u8;
                    }
                    rgba[i * 4 + 3] = if valid { 255 } else { 0 };
                }
                encode_rgba_output(N, N, &rgba, format, true)
            })
            .await)
        }
        _ => Err(TilerError::BadRequest(
            "unsupported band request on PMTiles tile".into(),
        )),
    }
}

pub(super) fn render_alpha_plane_n<const N: usize>(
    a_src: &cogzilla_kernel::BandSource<'_>,
    layout: PmTilesGridLayout,
    resample: ResampleMode,
) -> Bytes {
    let PmTilesGridLayout { tile_px, tile_size, buffer, ox, oy, grid_w, grid_h } = layout;
    let plan = build_pmtiles_coord_plan::<N>(tile_px, tile_size, buffer, ox, oy, grid_w, grid_h);
    let st = SingleBandStyle {
        rescale_min: 0.0,
        rescale_max: 255.0,
        colormap: ColormapName::Grayscale,
        resample,
        format: OutputFormat::RawF32,
    };
    render_single_band::<N>(&plan, a_src, &st)
}
