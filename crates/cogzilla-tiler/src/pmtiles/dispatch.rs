//! Fast 256×256 and 512×512 GPU/CPU kernel dispatch for decoded PMTiles terrain and raster tiles.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use bytes::Bytes;
use cogzilla_codec::{DecodedBand, DecodedTile};
use cogzilla_kernel::{
    ColormapName, OutputFormat, ResampleMode, RgbStyle, SingleBandStyle, render_bandmath1,
    render_bandmath2, render_bandmath3, render_bandmath4, render_dem_algorithm, render_expr_vm,
    render_rgb_bands, render_sar_rgb, render_single_band, render_terrain_tile,
};

use super::build_pmtiles_coord_plan;
use crate::cog::{run_cpu_render_with_semaphore, run_heavy_cpu_render_with_semaphore};
use crate::encode::encode_rgba_output;
use crate::engine_stats::EngineStats;
use crate::error::TilerError;
use crate::gpu::GpuBackend;
use crate::plan::RenderStyle;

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

impl PmTilesGridLayout {
    pub(super) fn band_source<'a>(
        &self,
        refs: &'a [Option<&'a DecodedBand>],
        nodata_override: Option<f64>,
    ) -> cogzilla_kernel::BandSource<'a> {
        cogzilla_kernel::BandSource::new(
            self.grid_w * self.tile_px,
            self.grid_h * self.tile_px,
            self.tile_px,
            self.tile_px,
            0,
            0,
            self.grid_w,
            self.grid_h,
            refs,
        )
        .with_origin(super::pmtiles_origin(self.ox, self.oy))
        .with_nodata_override(nodata_override)
    }

    pub(super) fn general_layout(&self, out_dim: u32) -> super::general::PmTilesGeneralLayout {
        super::general::PmTilesGeneralLayout {
            tile_px: self.tile_px,
            tile_size: self.tile_size,
            out_dim,
            buffer: self.buffer,
            ox: self.ox,
            oy: self.oy,
        }
    }
}

pub(super) fn channel_refs(
    grid_tiles: &[Option<Arc<DecodedTile>>],
    n_channels: usize,
    b0: usize,
) -> Result<Vec<Option<&DecodedBand>>, TilerError> {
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
}

pub(super) fn channel_refs_1based(
    grid_tiles: &[Option<Arc<DecodedTile>>],
    n_channels: usize,
    b: u16,
) -> Result<Vec<Option<&DecodedBand>>, TilerError> {
    if b == 0 || (b as usize) > n_channels {
        return Err(TilerError::BadRequest(format!(
            "band {b} out of range (PMTiles tile has {n_channels} channels)"
        )));
    }
    channel_refs(grid_tiles, n_channels, (b - 1) as usize)
}

pub(super) fn rescale_rgb_planes_to_rgba(
    planes: [&[f32]; 3],
    rescale_min: [f32; 3],
    rescale_max: [f32; 3],
    require_finite: bool,
) -> Vec<u8> {
    let n_px = planes[0].len();
    let mut rgba = vec![0u8; n_px * 4];
    let ramps = cogzilla_raster::RescaleSpec::rgb(rescale_min, rescale_max);
    for i in 0..n_px {
        let vals = [planes[0][i], planes[1][i], planes[2][i]];
        let valid = if require_finite {
            vals.iter().all(|v| v.is_finite())
        } else {
            vals.iter().all(|v| !v.is_nan())
        };
        if valid {
            for ch in 0..3 {
                rgba[i * 4 + ch] = ramps[ch].apply_u8(vals[ch]);
            }
            rgba[i * 4 + 3] = 255;
        }
    }
    rgba
}

/// Parameters for [`dispatch_terrain_n`].
#[derive(Debug, Clone, Copy)]
pub struct TerrainDispatchParams<'a> {
    /// Assembled elevation band source.
    pub src: &'a cogzilla_kernel::BandSource<'a>,
    /// Band/DEM/terrain rendering request.
    pub bands: &'a RenderStyle,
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
        layout:
            PmTilesGridLayout {
                tile_px,
                tile_size,
                buffer,
                ox,
                oy,
                grid_w,
                grid_h,
            },
        pixel_size_m,
        resample,
        format,
    } = *params;
    let make_style = |rescale: (f32, f32), colormap| SingleBandStyle {
        rescale_min: rescale.0,
        rescale_max: rescale.1,
        colormap,
        resample,
        format,
    };
    let plan = build_pmtiles_coord_plan::<N>(tile_px, tile_size, buffer, ox, oy, grid_w, grid_h);
    let src = &src.with_origin(plan.origin());
    match bands {
        RenderStyle::Dem {
            algorithm,
            rescale,
            colormap,
            ..
        } => {
            let style = make_style(*rescale, *colormap);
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
            Ok(
                run_cpu_render_with_semaphore(cpu_render_sem, N, resample, || {
                    render_dem_algorithm::<N>(&plan, src, *algorithm, pixel_size_m, &style)
                })
                .await,
            )
        }
        RenderStyle::Terrain { algorithm, .. } => {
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
            Ok(
                run_cpu_render_with_semaphore(cpu_render_sem, N, resample, || {
                    render_terrain_tile::<N>(&plan, src, *algorithm, resample, format)
                })
                .await,
            )
        }
        RenderStyle::SingleBand {
            rescale, colormap, ..
        } => {
            let style = make_style(*rescale, *colormap);
            Ok(
                run_cpu_render_with_semaphore(cpu_render_sem, N, resample, || {
                    render_single_band::<N>(&plan, src, &style)
                })
                .await,
            )
        }
        RenderStyle::ExprVm {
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
            let style = make_style(*rescale, *colormap);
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
    pub bands: &'a RenderStyle,
    /// Tile-grid layout.
    pub layout: PmTilesGridLayout,
    /// Resampling kernel.
    pub resample: ResampleMode,
    /// Optional nodata override.
    pub nodata_override: Option<f64>,
    /// Encoded output format.
    pub format: OutputFormat,
}

struct RasterSourcePrep<'a> {
    params: &'a RasterDispatchParams<'a>,
    cpu_render_sem: &'a tokio::sync::Semaphore,
}

impl<'a> RasterSourcePrep<'a> {
    fn channel_refs_1based(&self, b: u16) -> Result<Vec<Option<&'a DecodedBand>>, TilerError> {
        channel_refs_1based(self.params.grid_tiles, self.params.n_channels, b)
    }

    fn collect_refs_1based(
        &self,
        bands_1based: &[u16],
    ) -> Result<Vec<Vec<Option<&'a DecodedBand>>>, TilerError> {
        bands_1based
            .iter()
            .map(|&b| self.channel_refs_1based(b))
            .collect()
    }

    fn band_sources<'b>(
        &self,
        ref_vecs: &'b [Vec<Option<&'b DecodedBand>>],
    ) -> Vec<cogzilla_kernel::BandSource<'b>> {
        ref_vecs
            .iter()
            .map(|r| {
                self.params
                    .layout
                    .band_source(r, self.params.nodata_override)
            })
            .collect()
    }

    async fn run_array<const N: usize, const K: usize>(
        &self,
        bands_1based: [u16; K],
        render: impl FnOnce(&[cogzilla_kernel::BandSource<'_>; K]) -> Bytes,
    ) -> Result<Bytes, TilerError> {
        let ref_vecs = self.collect_refs_1based(&bands_1based)?;
        let srcs: [cogzilla_kernel::BandSource<'_>; K] = std::array::from_fn(|i| {
            self.params
                .layout
                .band_source(&ref_vecs[i], self.params.nodata_override)
        });
        Ok(
            run_cpu_render_with_semaphore(self.cpu_render_sem, N, self.params.resample, || {
                render(&srcs)
            })
            .await,
        )
    }

    async fn run_heavy(
        &self,
        bands_1based: &[u16],
        render: impl FnOnce(&[cogzilla_kernel::BandSource<'_>]) -> Bytes,
    ) -> Result<Bytes, TilerError> {
        let ref_vecs = self.collect_refs_1based(bands_1based)?;
        let srcs = self.band_sources(&ref_vecs);
        Ok(run_heavy_cpu_render_with_semaphore(self.cpu_render_sem, || render(&srcs)).await)
    }
}

pub async fn dispatch_raster_n<const N: usize>(
    cpu_render_sem: &tokio::sync::Semaphore,
    params: &RasterDispatchParams<'_>,
) -> Result<Bytes, TilerError> {
    let RasterDispatchParams {
        grid_tiles,
        n_channels,
        bands,
        layout,
        resample,
        format,
        ..
    } = *params;
    let PmTilesGridLayout {
        tile_px,
        tile_size,
        buffer,
        ox,
        oy,
        grid_w,
        grid_h,
    } = layout;
    let plan = build_pmtiles_coord_plan::<N>(tile_px, tile_size, buffer, ox, oy, grid_w, grid_h);
    let prep = RasterSourcePrep {
        params,
        cpu_render_sem,
    };
    let single_style = |rescale: (f32, f32), colormap| SingleBandStyle {
        rescale_min: rescale.0,
        rescale_max: rescale.1,
        colormap,
        resample,
        format,
    };
    let rgb_style = |rescale_min, rescale_max| RgbStyle {
        rescale_min,
        rescale_max,
        resample,
        format,
    };

    match bands {
        RenderStyle::SingleBand {
            band_1based,
            rescale,
            colormap,
        } => {
            let style = single_style(*rescale, *colormap);
            prep.run_array::<N, 1>([*band_1based], |[src]| {
                render_single_band::<N>(&plan, src, &style)
            })
            .await
        }
        RenderStyle::Rgb {
            require_all_valid,
            bands_1based,
            rescale_min,
            rescale_max,
        } => {
            let style = rgb_style(*rescale_min, *rescale_max);
            prep.run_array::<N, 3>(*bands_1based, |srcs| {
                if *require_all_valid {
                    cogzilla_kernel::render_rgb_bands_strict(&plan, srcs, &style)
                } else {
                    render_rgb_bands::<N>(&plan, srcs, &style)
                }
            })
            .await
        }
        RenderStyle::Spectral {
            expr,
            bands_1based,
            rescale,
            colormap,
        } => {
            let style = single_style(*rescale, *colormap);
            match expr.required_bands() {
                1 => {
                    prep.run_array::<N, 1>([bands_1based[0]], |[src]| {
                        render_bandmath1::<N>(&plan, src, *expr, &style)
                    })
                    .await
                }
                2 => {
                    prep.run_array::<N, 2>([bands_1based[0], bands_1based[1]], |srcs| {
                        render_bandmath2::<N>(&plan, srcs, *expr, &style)
                    })
                    .await
                }
                3 => {
                    prep.run_array::<N, 3>(
                        [bands_1based[0], bands_1based[1], bands_1based[2]],
                        |srcs| render_bandmath3::<N>(&plan, srcs, *expr, &style),
                    )
                    .await
                }
                4 => {
                    prep.run_array::<N, 4>(*bands_1based, |srcs| {
                        render_bandmath4::<N>(&plan, srcs, *expr, &style)
                    })
                    .await
                }
                req => Err(TilerError::BadRequest(format!(
                    "unsupported spectral expression band count {req}"
                ))),
            }
        }
        RenderStyle::SarRgb {
            bands_1based,
            rescale_min,
            rescale_max,
        } => {
            let style = rgb_style(*rescale_min, *rescale_max);
            prep.run_array::<N, 2>(*bands_1based, |srcs| {
                render_sar_rgb::<N>(&plan, srcs, &style)
            })
            .await
        }
        RenderStyle::ExprVm {
            prog,
            rescale,
            colormap,
        } => {
            let style = single_style(*rescale, *colormap);
            let ifd_dims = (grid_w * tile_px, grid_h * tile_px);
            prep.run_heavy(&prog.used_bands, |srcs| {
                render_expr_vm::<N>(&plan, srcs, prog, &style, ifd_dims)
            })
            .await
        }
        RenderStyle::ExprRgb {
            progs,
            rescale_min,
            rescale_max,
        } => {
            let mut ch_ref_vecs: [Vec<Vec<Option<&DecodedBand>>>; 3] =
                [Vec::new(), Vec::new(), Vec::new()];
            for ch in 0..3 {
                if progs[ch].used_bands.is_empty() {
                    if n_channels > 0 {
                        ch_ref_vecs[ch].push(channel_refs(grid_tiles, n_channels, 0)?);
                    }
                } else {
                    ch_ref_vecs[ch] = prep.collect_refs_1based(&progs[ch].used_bands)?;
                }
            }
            let ch_srcs: [Vec<_>; 3] =
                std::array::from_fn(|ch| prep.band_sources(&ch_ref_vecs[ch]));
            let ifd_dims = (grid_w * tile_px, grid_h * tile_px);
            Ok(run_heavy_cpu_render_with_semaphore(cpu_render_sem, || {
                let planes: [Vec<f32>; 3] = std::array::from_fn(|ch| {
                    let st = SingleBandStyle {
                        rescale_min: rescale_min[ch],
                        rescale_max: rescale_max[ch],
                        colormap: ColormapName::Grayscale,
                        resample,
                        format: OutputFormat::RawF32,
                    };
                    let b_bytes =
                        render_expr_vm::<N>(&plan, &ch_srcs[ch], &progs[ch], &st, ifd_dims);
                    b_bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .copied()
                        .map(f32::from_le_bytes)
                        .collect()
                });
                let rgba = rescale_rgb_planes_to_rgba(
                    [&planes[0], &planes[1], &planes[2]],
                    *rescale_min,
                    *rescale_max,
                    false,
                );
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
    let PmTilesGridLayout {
        tile_px,
        tile_size,
        buffer,
        ox,
        oy,
        grid_w,
        grid_h,
    } = layout;
    let plan = build_pmtiles_coord_plan::<N>(tile_px, tile_size, buffer, ox, oy, grid_w, grid_h);
    let st = SingleBandStyle {
        rescale_min: 0.0,
        rescale_max: 255.0,
        colormap: ColormapName::Grayscale,
        resample,
        format: OutputFormat::RawF32,
    };
    render_single_band::<N>(&plan, &a_src.with_origin(plan.origin()), &st)
}

#[cfg(test)]
mod tests;
