//! Sized tile rendering implementation across all `RenderStyle` modes.

use cogzilla_raster::hash::{FNV1A64_OFFSET_BASIS, fnv1a64_update};
use std::sync::Arc;
use std::sync::atomic::Ordering;

use crate::shims::render_expr_vm;
use bytes::Bytes;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::{
    BandSource, ResampleMode, RgbStyle, SingleBandStyle, render_bandmath,
    render_complex_coherence_tile, render_complex_tile, render_dem_algorithm, render_lupton_rgb,
    render_rgb_bands, render_sar_rgb, render_single_band, render_speckle_tile, render_terrain_tile,
};
use cogzilla_proj::{CoordPlan, tile_bounds_3857};
use cogzilla_tiff::{IfdMeta, PlanarConfig};

use crate::block_store::CogBlockStore;
use crate::dispatch::{ExecutionReceipt, GpuDecision};
use crate::error::TilerError;
#[cfg(test)]
use crate::plan::RenderPath;
use crate::plan::RenderStyle;

use super::context::band_scale_offset;
use super::{TileDispatch, TilerContext, tile_fetch_range_for_plan};

/// Resolve a DEM algorithm and its effective pixel size in metres for `tile` at size `tile_size`.
///
/// Algorithms whose derivatives are defined in ground metres (`curvature`, `svf`, `openness`,
/// `shadows`, and shadow/SVF-enabled `shaded_relief`) use the tile-center ground spacing from
/// [`cogzilla_proj::tile_ground_dxy_3857`], while Web Mercator-native algorithms use the raw
/// EPSG:3857 pixel spacing.
#[inline]
pub(crate) fn resolve_dem_algorithm_and_pixel_size(
    algorithm: cogzilla_kernel::DemAlgorithm,
    tile: cogzilla_proj::TileCoord,
    tile_size: u32,
    tile_pixel_size_m: f64,
) -> (cogzilla_kernel::DemAlgorithm, f32) {
    let dem = crate::algorithms::ResolvedDemGrid::from_tile_3857(
        algorithm,
        tile,
        tile_size,
        tile_pixel_size_m,
    );
    (dem.algorithm, dem.dx_m)
}

enum ElevationMode {
    Terrain {
        algorithm: cogzilla_kernel::DemAlgorithm,
    },
    Dem {
        algorithm: cogzilla_kernel::DemAlgorithm,
        pixel_size_m: f32,
        style: SingleBandStyle,
    },
}

struct ElevationDispatch<'a> {
    band_1based: u16,
    math: Option<&'a crate::shims::ExprProgram>,
    mode: ElevationMode,
}

struct FetchedTileBands {
    tiles: Vec<Option<Arc<cogzilla_codec::DecodedTile>>>,
    planar: PlanarConfig,
    grid_len: usize,
    b0: Vec<u16>,
    plane_slots: Vec<usize>,
}

impl FetchedTileBands {
    fn band_refs(&self) -> Vec<Vec<Option<&cogzilla_codec::DecodedBand>>> {
        match self.planar {
            PlanarConfig::Chunky => self
                .b0
                .iter()
                .map(|&band| {
                    self.tiles
                        .iter()
                        .map(|o| o.as_ref().and_then(|t| t.bands.get(band as usize)))
                        .collect()
                })
                .collect(),
            PlanarConfig::Planar => self
                .plane_slots
                .iter()
                .map(|&slot| {
                    self.tiles[slot * self.grid_len..(slot + 1) * self.grid_len]
                        .iter()
                        .map(|o| o.as_ref().and_then(|t| t.bands.first()))
                        .collect()
                })
                .collect(),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct BandSourceGrid<'a> {
    ifd: &'a IfdMeta,
    tx0: u32,
    ty0: u32,
    grid_w: u32,
    grid_h: u32,
    cog: &'a OpenedCog,
}

impl FetchedTileBands {
    fn make_source<'a>(
        &self,
        slot_idx: usize,
        grid: BandSourceGrid<'_>,
        refs: &'a [Option<&'a cogzilla_codec::DecodedBand>],
        apply_unscale: bool,
        origin: cogzilla_proj::PlanOrigin,
    ) -> BandSource<'a> {
        let band = self.b0[slot_idx];
        let (sc, off) = if apply_unscale {
            (
                grid.cog.index.band_scale_f64(band as usize),
                grid.cog.index.band_offset_f64(band as usize),
            )
        } else {
            (1.0, 0.0)
        };
        BandSource::new(
            grid.ifd.width,
            grid.ifd.height,
            grid.ifd.tile_width,
            grid.ifd.tile_height,
            grid.tx0,
            grid.ty0,
            grid.grid_w,
            grid.grid_h,
            refs,
        )
        .with_origin(origin)
        .with_scale_offset_f64(sc, off)
    }

    fn band_sources<'a>(
        &self,
        grid: BandSourceGrid<'_>,
        refs: &'a [Vec<Option<&'a cogzilla_codec::DecodedBand>>],
        apply_unscale: bool,
        origin: cogzilla_proj::PlanOrigin,
    ) -> Vec<BandSource<'a>> {
        (0..self.b0.len())
            .map(|i| self.make_source(i, grid, &refs[i], apply_unscale, origin))
            .collect()
    }
}

#[derive(Clone, Copy)]
pub(crate) enum TileSourceKind<'a> {
    Single {
        cog: &'a OpenedCog,
        ifd_idx: usize,
        tile_range: (u32, u32, u32, u32),
    },
    Multi {
        cogs: &'a [Arc<OpenedCog>],
        ifd_idx: usize,
        ifd: &'a IfdMeta,
        tile_range: (u32, u32, u32, u32),
        all_refs: &'a [Vec<Option<&'a cogzilla_codec::DecodedBand>>],
    },
}

impl<'a> TileSourceKind<'a> {
    fn ifd(&self) -> &'a IfdMeta {
        match *self {
            Self::Single { cog, ifd_idx, .. } => &cog.index.ifds[ifd_idx],
            Self::Multi { ifd, .. } => ifd,
        }
    }

    fn tile_range(&self) -> (u32, u32, u32, u32) {
        match *self {
            Self::Single { tile_range, .. } | Self::Multi { tile_range, .. } => tile_range,
        }
    }

    fn ifd_idx(&self) -> usize {
        match *self {
            Self::Single { ifd_idx, .. } | Self::Multi { ifd_idx, .. } => ifd_idx,
        }
    }

    fn single_gpu_id(&self, band_1based: u16) -> crate::gpu_types::CogBandSourceId {
        match *self {
            Self::Single { cog, ifd_idx, .. } => crate::gpu_types::CogBandSourceId {
                cog_id: cog.id,
                ifd_idx,
                band0: band_1based.saturating_sub(1),
            },
            Self::Multi { cogs, ifd_idx, .. } => crate::gpu_types::CogBandSourceId {
                cog_id: cogs[band_1based.saturating_sub(1) as usize].id,
                ifd_idx,
                band0: 0,
            },
        }
    }

    fn miniswhite_cog(&self, band_1based: u16) -> &'a OpenedCog {
        match *self {
            Self::Single { cog, .. } => cog,
            Self::Multi { cogs, .. } => &cogs[band_1based.saturating_sub(1) as usize],
        }
    }

    fn scene_cog_id(&self, bands_1based: &[u16]) -> u64 {
        match *self {
            Self::Single { cog, .. } => cog.id,
            Self::Multi { cogs, .. } => {
                // Deterministic FNV-1a hash with high-bit tag so multi-COG scene keys never collide
                // with single-COG `OpenedCog::id` values in `GpuMultiBandCache`.
                let mut h = FNV1A64_OFFSET_BASIS;
                for &b in bands_1based {
                    let cid = cogs.get(b.saturating_sub(1) as usize).map_or(0, |c| c.id);
                    h = fnv1a64_update(h, &cid.to_le_bytes());
                }
                h | (1u64 << 63)
            }
        }
    }

    fn make_multi_src(
        &self,
        b_1based: u16,
        apply_unscale: bool,
        origin: cogzilla_proj::PlanOrigin,
    ) -> Result<BandSource<'a>, TilerError> {
        let Self::Multi {
            cogs,
            ifd,
            tile_range: (tx0, tx1, ty0, ty1),
            all_refs,
            ..
        } = *self
        else {
            unreachable!("make_multi_src only called on Multi")
        };
        let idx = b_1based.saturating_sub(1) as usize;
        if b_1based == 0 || idx >= all_refs.len() {
            return Err(TilerError::BadRequest(format!(
                "band b{b_1based} out of range (only {} assets were provided)",
                all_refs.len()
            )));
        }
        let (sc, off) = if apply_unscale {
            (
                cogs[idx].index.band_scale_f64(0),
                cogs[idx].index.band_offset_f64(0),
            )
        } else {
            (1.0, 0.0)
        };
        Ok(BandSource::new(
            ifd.width,
            ifd.height,
            ifd.tile_width,
            ifd.tile_height,
            tx0,
            ty0,
            tx1 - tx0 + 1,
            ty1 - ty0 + 1,
            &all_refs[idx],
        )
        .with_origin(origin)
        .with_scale_offset_f64(sc, off))
    }
}

enum ResolvedBandBatch<'a> {
    Single {
        fetched: FetchedTileBands,
        grid: BandSourceGrid<'a>,
        apply_unscale: bool,
    },
    Multi {
        source: TileSourceKind<'a>,
        bands_1based: Vec<u16>,
        apply_unscale: bool,
    },
}

impl<'a> ResolvedBandBatch<'a> {
    fn single_refs(&self) -> Vec<Vec<Option<&cogzilla_codec::DecodedBand>>> {
        match self {
            Self::Single { fetched, .. } => fetched.band_refs(),
            Self::Multi { .. } => Vec::new(),
        }
    }

    fn sources<'b>(
        &'b self,
        refs: &'b [Vec<Option<&'b cogzilla_codec::DecodedBand>>],
        origin: cogzilla_proj::PlanOrigin,
    ) -> Vec<BandSource<'b>>
    where
        'a: 'b,
    {
        match self {
            Self::Single {
                fetched,
                grid,
                apply_unscale,
            } => fetched.band_sources(*grid, refs, *apply_unscale, origin),
            Self::Multi {
                source,
                bands_1based,
                apply_unscale,
            } => bands_1based
                .iter()
                .map(|&b| {
                    source
                        .make_multi_src(b, *apply_unscale, origin)
                        .unwrap_or_else(|e| unreachable!("validated in prepare_tile_bands: {e}"))
                })
                .collect(),
        }
    }
}

impl<S: CogBlockStore> TilerContext<S> {
    async fn prepare_tile_bands<'a>(
        &self,
        source: &TileSourceKind<'a>,
        bands_1based: &[u16],
        apply_unscale: bool,
        require_nonzero: bool,
        expr_err_fmt: bool,
    ) -> Result<ResolvedBandBatch<'a>, TilerError> {
        match *source {
            TileSourceKind::Single {
                cog,
                ifd_idx,
                tile_range,
            } => {
                let fetched = self
                    .fetch_tile_bands(
                        cog,
                        ifd_idx,
                        tile_range,
                        bands_1based,
                        require_nonzero,
                        expr_err_fmt,
                    )
                    .await?;
                let (tx0, tx1, ty0, ty1) = tile_range;
                let grid = BandSourceGrid {
                    ifd: &cog.index.ifds[ifd_idx],
                    tx0,
                    ty0,
                    grid_w: tx1 - tx0 + 1,
                    grid_h: ty1 - ty0 + 1,
                    cog,
                };
                Ok(ResolvedBandBatch::Single {
                    fetched,
                    grid,
                    apply_unscale,
                })
            }
            TileSourceKind::Multi { .. } => {
                for &b in bands_1based {
                    let _ = source.make_multi_src(b, apply_unscale, Default::default())?;
                }
                Ok(ResolvedBandBatch::Multi {
                    source: *source,
                    bands_1based: bands_1based.to_vec(),
                    apply_unscale,
                })
            }
        }
    }
    async fn fetch_tile_bands(
        &self,
        cog: &OpenedCog,
        ifd_idx: usize,
        (tx0, tx1, ty0, ty1): (u32, u32, u32, u32),
        bands_1based: &[u16],
        require_nonzero: bool,
        expr_err_fmt: bool,
    ) -> Result<FetchedTileBands, TilerError> {
        let ifd = &cog.index.ifds[ifd_idx];
        let mut b0 = Vec::with_capacity(bands_1based.len());
        for &b1 in bands_1based {
            let idx0 = b1.saturating_sub(1);
            if (require_nonzero && b1 == 0) || idx0 >= ifd.samples_per_pixel {
                return Err(if expr_err_fmt {
                    TilerError::BadRequest(format!(
                        "expression band b{b1} out of range (dataset has {} bands)",
                        ifd.samples_per_pixel
                    ))
                } else {
                    TilerError::band_out_of_range(
                        usize::from(if require_nonzero { b1 } else { idx0 + 1 }),
                        usize::from(ifd.samples_per_pixel),
                    )
                });
            }
            b0.push(idx0);
        }
        let grid_w = tx1 - tx0 + 1;
        let grid_h = ty1 - ty0 + 1;
        let grid_len = (grid_w * grid_h) as usize;
        let (tiles, plane_slots) = match ifd.planar_config {
            PlanarConfig::Chunky => {
                let mut indices = Vec::with_capacity(grid_len);
                for ty in ty0..=ty1 {
                    for tx in tx0..=tx1 {
                        indices.push(Some(ifd.tile_index(tx, ty, 0) as u32));
                    }
                }
                let tiles = self.get_blocks(cog, ifd_idx, &indices).await?;
                (tiles, Vec::new())
            }
            PlanarConfig::Planar => {
                let mut uniq: Vec<u16> = Vec::new();
                let mut slots = Vec::with_capacity(b0.len());
                for &band in &b0 {
                    let pos = uniq.iter().position(|&x| x == band).unwrap_or_else(|| {
                        uniq.push(band);
                        uniq.len() - 1
                    });
                    slots.push(pos);
                }
                let mut indices = Vec::with_capacity(grid_len * uniq.len());
                for &band in &uniq {
                    for ty in ty0..=ty1 {
                        for tx in tx0..=tx1 {
                            indices.push(Some(ifd.tile_index(tx, ty, band) as u32));
                        }
                    }
                }
                let tiles = self.get_blocks(cog, ifd_idx, &indices).await?;
                (tiles, slots)
            }
        };
        Ok(FetchedTileBands {
            tiles,
            planar: ifd.planar_config,
            grid_len,
            b0,
            plane_slots,
        })
    }

    async fn render_elevation_tile<const N: usize>(
        &self,
        source: &TileSourceKind<'_>,
        plan: &CoordPlan<N>,
        req: TileDispatch<'_>,
        elev: ElevationDispatch<'_>,
    ) -> Result<(Bytes, ExecutionReceipt), TilerError> {
        let ifd = source.ifd();
        let ifd_idx = source.ifd_idx();
        let tile_range @ (tx0, tx1, ty0, ty1) = source.tile_range();
        let grid_w = tx1 - tx0 + 1;
        let grid_h = ty1 - ty0 + 1;
        // Read the GPU slot once: it may fill mid-request, and the branches below must agree.
        let gpu = self.gpu.get();

        let math_blocks = if let Some(prog) = elev.math {
            Some(match *source {
                TileSourceKind::Single { cog, .. } => {
                    let fetched = Box::pin(self.read_terrain_blocks(
                        cog,
                        ifd_idx,
                        tile_range,
                        &prog.used_bands,
                    ))
                    .await?;
                    if let Some(gpu) = gpu {
                        let ref_vecs: Vec<_> =
                            prog.used_bands.iter().map(|&b| fetched.band(b)).collect();
                        let srcs: Vec<BandSource<'_>> = prog
                            .used_bands
                            .iter()
                            .zip(&ref_vecs)
                            .map(|(&b, refs)| {
                                let (sc, off) = if req.unscale {
                                    band_scale_offset(cog, b)
                                } else {
                                    (1.0, 0.0)
                                };
                                BandSource::new(
                                    ifd.width,
                                    ifd.height,
                                    ifd.tile_width,
                                    ifd.tile_height,
                                    tx0,
                                    ty0,
                                    grid_w,
                                    grid_h,
                                    refs,
                                )
                                .with_origin(plan.origin())
                                .with_scale_offset_f64(sc, off)
                            })
                            .collect();
                        let cache_key = crate::gpu::GpuBackend::multiband_key(
                            cog.id,
                            ifd_idx,
                            cogzilla_raster::DecodeMask::Apply,
                            &prog.used_bands,
                            &srcs,
                        );
                        if let Some(bytes) = Self::try_gpu_elevation_expr::<N>(
                            gpu, cache_key, plan, &srcs, prog, req, &elev.mode,
                        )
                        .await
                        {
                            self.stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                            return Ok((bytes, ExecutionReceipt::gpu()));
                        }
                    }
                    fetched.eval_math(cog, prog, req.unscale)
                }
                TileSourceKind::Multi { cogs, all_refs, .. } => {
                    let apply_unscale = req.unscale && req.style.needs_source_unscale(req.format);
                    let srcs = prog
                        .used_bands
                        .iter()
                        .map(|&b| source.make_multi_src(b, apply_unscale, plan.origin()))
                        .collect::<Result<Vec<_>, _>>()?;
                    if let Some(gpu) = gpu
                        && let Some(bytes) = Self::try_gpu_elevation_expr::<N>(
                            gpu, None, plan, &srcs, prog, req, &elev.mode,
                        )
                        .await
                    {
                        self.stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                        return Ok((bytes, ExecutionReceipt::gpu()));
                    }
                    let mut inputs = Vec::with_capacity(prog.used_bands.len());
                    for &b in &prog.used_bands {
                        let idx = b.saturating_sub(1) as usize;
                        let scale_offset = req.unscale.then(|| {
                            (
                                cogs[idx].index.band_scale_f64(0),
                                cogs[idx].index.band_offset_f64(0),
                            )
                        });
                        inputs.push((&all_refs[idx][..], None, scale_offset));
                    }
                    super::block_in_place_if_multithread(true, || {
                        crate::shims::band_math_blocks(prog, &inputs)
                    })
                }
            })
        } else {
            None
        };

        let mut gpu_decision = if elev.math.is_some() && gpu.is_some() {
            GpuDecision::Declined
        } else {
            GpuDecision::NotAttempted
        };

        let batch;
        let batch_refs;
        let math_refs;
        let src = if let Some(blocks) = &math_blocks {
            math_refs = blocks.iter().map(Option::as_ref).collect::<Vec<_>>();
            BandSource::new(
                ifd.width,
                ifd.height,
                ifd.tile_width,
                ifd.tile_height,
                tx0,
                ty0,
                grid_w,
                grid_h,
                &math_refs,
            )
            .with_origin(plan.origin())
        } else {
            let apply_unscale = match source {
                TileSourceKind::Single { .. } => req.unscale,
                TileSourceKind::Multi { .. } => {
                    req.unscale && req.style.needs_source_unscale(req.format)
                }
            };
            batch = self
                .prepare_tile_bands(source, &[elev.band_1based], apply_unscale, false, false)
                .await?;
            batch_refs = batch.single_refs();
            batch.sources(&batch_refs, plan.origin()).swap_remove(0)
        };

        if matches!(source, TileSourceKind::Single { .. }) && src.all_nodata() {
            self.stats
                .empty_short_circuits
                .fetch_add(1, Ordering::Relaxed);
        }

        if elev.math.is_none()
            && let Some(gpu) = gpu
        {
            let source_id = Some(source.single_gpu_id(elev.band_1based));
            let gpu_bytes = match &elev.mode {
                ElevationMode::Terrain { algorithm } => {
                    gpu.try_render_terrain::<N>(
                        source_id,
                        plan,
                        &src,
                        crate::gpu_types::TerrainOutputParams {
                            algorithm: *algorithm,
                            resample: req.resample,
                            format: req.format,
                        },
                    )
                    .await
                }
                ElevationMode::Dem {
                    algorithm,
                    pixel_size_m,
                    style,
                } => {
                    gpu.try_render_dem::<N>(
                        source_id,
                        plan,
                        &src,
                        crate::gpu_types::DemTileParams::isotropic(*algorithm, *pixel_size_m),
                        style,
                    )
                    .await
                }
            };
            if let Some(bytes) = gpu_bytes {
                self.stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                return Ok((bytes, ExecutionReceipt::gpu()));
            }
            gpu_decision = GpuDecision::Declined;
        }

        let bytes = match elev.mode {
            ElevationMode::Terrain { algorithm } => {
                self.run_cpu_render(N, req.resample, || {
                    render_terrain_tile::<N>(plan, &src, algorithm, req.resample, req.format)
                })
                .await
            }
            ElevationMode::Dem {
                algorithm,
                pixel_size_m,
                style,
            } => {
                self.run_cpu_render(N, style.resample, || {
                    render_dem_algorithm::<N>(plan, &src, algorithm, pixel_size_m, &style)
                })
                .await
            }
        };
        Ok((bytes, ExecutionReceipt::fused_cpu(gpu_decision)))
    }

    async fn try_gpu_elevation_expr<const N: usize>(
        gpu: &crate::gpu::GpuBackend,
        cache_key: Option<crate::gpu::MultiBandCacheKey>,
        plan: &CoordPlan<N>,
        srcs: &[BandSource<'_>],
        prog: &crate::shims::ExprProgram,
        req: TileDispatch<'_>,
        mode: &ElevationMode,
    ) -> Option<Bytes> {
        match mode {
            ElevationMode::Terrain { algorithm } => {
                gpu.try_render_terrain_from_expr::<N>(
                    cache_key,
                    plan,
                    srcs,
                    prog,
                    crate::gpu_types::TerrainOutputParams {
                        algorithm: *algorithm,
                        resample: req.resample,
                        format: req.format,
                    },
                )
                .await
            }
            ElevationMode::Dem {
                algorithm,
                pixel_size_m,
                style,
            } => {
                gpu.try_render_dem_from_expr::<N>(
                    cache_key,
                    plan,
                    srcs,
                    prog,
                    crate::gpu_types::DemTileParams::isotropic(*algorithm, *pixel_size_m),
                    style,
                )
                .await
            }
        }
    }

    async fn finish_gpu_or_cpu<'a, GFut, Fut>(
        &'a self,
        gpu_try: impl FnOnce(&'a crate::gpu::GpuBackend) -> GFut,
        cpu_fallback: impl FnOnce() -> Fut,
    ) -> Result<(Bytes, ExecutionReceipt), TilerError>
    where
        GFut: std::future::Future<Output = Option<Bytes>>,
        Fut: std::future::Future<Output = Bytes>,
    {
        let gpu_decision = match self.gpu.as_deref() {
            Some(gpu) => match gpu_try(gpu).await {
                Some(bytes) => {
                    self.stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                    return Ok((bytes, ExecutionReceipt::gpu()));
                }
                None => GpuDecision::Declined,
            },
            None => GpuDecision::NotAttempted,
        };
        Ok((
            cpu_fallback().await,
            ExecutionReceipt::fused_cpu(gpu_decision),
        ))
    }

    async fn finish_gpu_or_cpu_fallible<'a, GFut, Fut>(
        &'a self,
        gpu_try: impl FnOnce(&'a crate::gpu::GpuBackend) -> GFut,
        cpu_fallback: impl FnOnce() -> Fut,
    ) -> Result<(Bytes, ExecutionReceipt), TilerError>
    where
        GFut: std::future::Future<Output = Option<Bytes>>,
        Fut: std::future::Future<Output = Result<Bytes, TilerError>>,
    {
        let gpu_decision = match self.gpu.as_deref() {
            Some(gpu) => match gpu_try(gpu).await {
                Some(bytes) => {
                    self.stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                    return Ok((bytes, ExecutionReceipt::gpu()));
                }
                None => GpuDecision::Declined,
            },
            None => GpuDecision::NotAttempted,
        };
        Ok((
            cpu_fallback().await?,
            ExecutionReceipt::fused_cpu(gpu_decision),
        ))
    }

    #[cfg(test)]
    pub(super) async fn render_tile_sized_with_ortho<const N: usize>(
        &self,
        cog: &OpenedCog,
        req: TileDispatch<'_>,
        ortho: &crate::ortho::OrthoOptions,
    ) -> Result<(Bytes, RenderPath), TilerError> {
        let (bytes, receipt) = self
            .render_tile_sized_with_ortho_receipt::<N>(cog, req, ortho)
            .await?;
        Ok((bytes, receipt.to_render_path()))
    }

    pub(super) async fn render_tile_sized_with_ortho_receipt<const N: usize>(
        &self,
        cog: &OpenedCog,
        req: TileDispatch<'_>,
        ortho: &crate::ortho::OrthoOptions,
    ) -> Result<(Bytes, ExecutionReceipt), TilerError> {
        let rpc_active = crate::ortho::resolve_cog_rpc(cog, ortho)?.is_some();
        let (ifd_idx, plan) = if rpc_active {
            let Some((_crs, ifd_idx, plan)) = self
                .build_tile_plan_with_ortho::<N>(cog, req.tile, ortho)
                .await?
            else {
                self.stats
                    .empty_short_circuits
                    .fetch_add(1, Ordering::Relaxed);
                return Ok((
                    crate::encode::empty_tile_for_style(N as u32, req.format, req.style),
                    ExecutionReceipt::synthesized_empty(),
                ));
            };
            (ifd_idx, plan)
        } else {
            let crs = self.get_or_build_crs_arc(cog)?;
            let (target_rx, target_ry) =
                cogzilla_proj::target_resolution_for_tile(&crs, req.tile, N as u32);
            let ifd_idx = cog.index.select_ifd(target_rx, target_ry);
            let ifd = &cog.index.ifds[ifd_idx];

            // Zero-decode pass-through for WebMercator-aligned JPEG/WebP COGs:
            // when the requested XYZ tile matches an internal IFD tile 1:1 with identity RGB
            // styling and matching compression, stream raw compressed bytes straight through
            // without decoding, resampling, or re-encoding.
            if let Some((bytes, receipt)) = self
                .try_zero_decode_passthrough::<N>(cog, &crs, ifd_idx, ifd, req)
                .await?
            {
                return Ok((bytes, receipt));
            }

            let Some(plan) = CoordPlan::<N>::build(
                &crs,
                &ifd.crs_to_pixel,
                ifd.gcp_poly.as_deref(),
                ifd.width,
                ifd.height,
                req.tile,
            ) else {
                self.stats
                    .empty_short_circuits
                    .fetch_add(1, Ordering::Relaxed);
                return Ok((
                    crate::encode::empty_tile_for_style(N as u32, req.format, req.style),
                    ExecutionReceipt::synthesized_empty(),
                ));
            };
            (ifd_idx, plan)
        };
        let ifd = &cog.index.ifds[ifd_idx];

        let [bx0, _, bx1, _] = tile_bounds_3857(req.tile).to_array();
        let tile_pixel_size_m = (bx1 - bx0) / N as f64;
        let Some(tile_range) = tile_fetch_range_for_plan(
            &plan,
            req.resample,
            req.style.halo_out_px_for_pixel_size(tile_pixel_size_m),
            ifd,
        ) else {
            self.stats
                .empty_short_circuits
                .fetch_add(1, Ordering::Relaxed);
            return Ok((
                crate::encode::empty_tile_for_style(N as u32, req.format, req.style),
                ExecutionReceipt::synthesized_empty(),
            ));
        };
        self.dispatch_tile_style::<N>(
            TileSourceKind::Single {
                cog,
                ifd_idx,
                tile_range,
            },
            &plan,
            req,
            tile_pixel_size_m,
        )
        .await
    }

    pub(crate) async fn dispatch_tile_style<const N: usize>(
        &self,
        source: TileSourceKind<'_>,
        plan: &CoordPlan<N>,
        req: TileDispatch<'_>,
        tile_pixel_size_m: f64,
    ) -> Result<(Bytes, ExecutionReceipt), TilerError> {
        let ifd = source.ifd();
        let ifd_idx = source.ifd_idx();
        let is_single = matches!(source, TileSourceKind::Single { .. });
        let apply_unscale_visual = req.unscale
            && !req.style.can_fold_unscale(req.format, |b1| match &source {
                TileSourceKind::Single { cog, .. } => {
                    let b0 = usize::from(b1.saturating_sub(1));
                    (cog.index.band_scale_f64(b0), cog.index.band_offset_f64(b0))
                }
                TileSourceKind::Multi { cogs, .. } => {
                    let idx = usize::from(b1.saturating_sub(1)).min(cogs.len().saturating_sub(1));
                    cogs.get(idx).map_or((1.0, 0.0), |c| {
                        (c.index.band_scale_f64(0), c.index.band_offset_f64(0))
                    })
                }
            });
        let apply_unscale_math = if is_single {
            req.unscale
        } else {
            apply_unscale_visual
        };

        match req.style {
            RenderStyle::SingleBand { band_1based, rescale, colormap } => {
                let batch = self
                    .prepare_tile_bands(&source, &[*band_1based], apply_unscale_visual, false, false)
                    .await?;
                let refs = batch.single_refs();
                let src = batch.sources(&refs,plan.origin()).swap_remove(0);
                if is_single && src.all_nodata() {
                    self.stats.empty_short_circuits.fetch_add(1, Ordering::Relaxed);
                }
                let eff_rescale = crate::output::select::apply_miniswhite_visual_rescale(
                    source.miniswhite_cog(*band_1based),
                    *rescale,
                    *colormap,
                    req.format,
                    false,
                );
                let style = SingleBandStyle {
                    rescale_min: eff_rescale.0,
                    rescale_max: eff_rescale.1,
                    colormap: *colormap,
                    resample: req.resample,
                    format: req.format,
                };
                let src_id = source.single_gpu_id(*band_1based);
                self.finish_gpu_or_cpu(
                    |gpu| gpu.try_render_single_band::<N>(src_id, plan, &src, &style),
                    || self.run_cpu_render(N, style.resample, || render_single_band::<N>(plan, &src, &style)),
                )
                .await
            }
            RenderStyle::Terrain { band_1based, algorithm, math } => {
                self.render_elevation_tile::<N>(
                    &source,
                    plan,
                    req,
                    ElevationDispatch {
                        band_1based: *band_1based,
                        math: math.as_ref(),
                        mode: ElevationMode::Terrain { algorithm: *algorithm },
                    },
                )
                .await
            }
            RenderStyle::Dem { band_1based, algorithm, rescale, colormap, math } => {
                let (resolved_algorithm, pixel_size_m) = resolve_dem_algorithm_and_pixel_size(
                    *algorithm, req.tile, N as u32, tile_pixel_size_m,
                );
                let style = SingleBandStyle {
                    rescale_min: rescale.0,
                    rescale_max: rescale.1,
                    colormap: *colormap,
                    resample: req.resample,
                    format: req.format,
                };
                self.render_elevation_tile::<N>(
                    &source,
                    plan,
                    req,
                    ElevationDispatch {
                        band_1based: *band_1based,
                        math: math.as_ref(),
                        mode: ElevationMode::Dem { algorithm: resolved_algorithm, pixel_size_m, style },
                    },
                )
                .await
            }
            RenderStyle::Spectral { expr, bands_1based, rescale, colormap } => {
                let nb = expr.required_bands();
                let active_1based = &bands_1based[..nb];
                let style = SingleBandStyle {
                    rescale_min: rescale.0,
                    rescale_max: rescale.1,
                    colormap: *colormap,
                    resample: req.resample,
                    format: req.format,
                };
                let batch = self
                    .prepare_tile_bands(&source, active_1based, apply_unscale_math, false, false)
                    .await?;
                let refs = batch.single_refs();
                let srcs = batch.sources(&refs,plan.origin());
                let sid = source.scene_cog_id(active_1based);
                let seq_bands: Vec<u16> = (1..=nb as u16).collect();
                let gpu_bands = if is_single { active_1based } else { &seq_bands };
                self.finish_gpu_or_cpu(
                    |gpu| {
                        gpu.try_render_spectral::<N>(
                            crate::gpu_types::CogMultiBandSourceId { cog_id: sid, ifd_idx, bands_1based: gpu_bands },
                            plan, &srcs, *expr, &style,
                        )
                    },
                    || self.run_cpu_render(N, style.resample, || render_bandmath::<N>(plan, &srcs, *expr, &style)),
                )
                .await
            }
            RenderStyle::LuptonRgb { bands_1based, params } => {
                let batch = self
                    .prepare_tile_bands(&source, bands_1based, apply_unscale_math, false, false)
                    .await?;
                let refs = batch.single_refs();
                let Ok(srcs): Result<[BandSource<'_>; 3], _> = batch.sources(&refs,plan.origin()).try_into() else {
                    unreachable!("LuptonRgb always requests 3 bands")
                };
                let sid = source.scene_cog_id(bands_1based);
                let gpu_bands: &[u16] = if is_single { bands_1based } else { &[1, 2, 3] };
                self.finish_gpu_or_cpu(
                    |gpu| {
                        gpu.try_render_lupton_rgb::<N>(
                            crate::gpu_types::CogMultiBandSourceId { cog_id: sid, ifd_idx, bands_1based: gpu_bands },
                            plan, &srcs, params, req.resample, req.format,
                        )
                    },
                    || self.run_cpu_render(N, req.resample, || render_lupton_rgb::<N>(plan, &srcs, params, req.resample, req.format)),
                )
                .await
            }
            RenderStyle::SarRgb { bands_1based, rescale_min, rescale_max } => {
                let style = RgbStyle {
                    rescale_min: *rescale_min,
                    rescale_max: *rescale_max,
                    resample: req.resample,
                    format: req.format,
                };
                let batch = self
                    .prepare_tile_bands(&source, bands_1based, apply_unscale_math, false, false)
                    .await?;
                let refs = batch.single_refs();
                let Ok(srcs): Result<[BandSource<'_>; 2], _> = batch.sources(&refs,plan.origin()).try_into() else {
                    unreachable!("SarRgb always requests 2 bands")
                };
                let sid = source.scene_cog_id(bands_1based);
                let gpu_bands = if is_single { *bands_1based } else { [1, 2] };
                self.finish_gpu_or_cpu(
                    |gpu| gpu.try_render_sar_rgb::<N>(sid, ifd_idx, gpu_bands, plan, &srcs, &style),
                    || self.run_cpu_render(N, style.resample, || render_sar_rgb::<N>(plan, &srcs, &style)),
                )
                .await
            }
            RenderStyle::Rgb { require_all_valid, bands_1based, rescale_min, rescale_max } => {
                let style = RgbStyle {
                    rescale_min: *rescale_min,
                    rescale_max: *rescale_max,
                    resample: req.resample,
                    format: req.format,
                };
                let batch = self
                    .prepare_tile_bands(&source, bands_1based, apply_unscale_visual, false, false)
                    .await?;
                let refs = batch.single_refs();
                let Ok(srcs): Result<[BandSource<'_>; 3], _> = batch.sources(&refs,plan.origin()).try_into() else {
                    unreachable!("Rgb always requests 3 bands")
                };
                if is_single && srcs[0].all_nodata() && srcs[1].all_nodata() && srcs[2].all_nodata() {
                    self.stats.empty_short_circuits.fetch_add(1, Ordering::Relaxed);
                }
                if *require_all_valid {
                    let bytes = self.run_cpu_render(N, style.resample, || {
                        cogzilla_kernel::render_rgb_bands_strict(plan, &srcs, &style)
                    }).await;
                    return Ok((bytes, ExecutionReceipt::fused_cpu(GpuDecision::NotAttempted)));
                }
                let sid = source.scene_cog_id(bands_1based);
                let gpu_bands = if is_single { *bands_1based } else { [1, 2, 3] };
                self.finish_gpu_or_cpu(
                    |gpu| gpu.try_render_rgb::<N>(sid, ifd_idx, gpu_bands, plan, &srcs, &style),
                    || self.run_cpu_render(N, style.resample, || render_rgb_bands::<N>(plan, &srcs, &style)),
                )
                .await
            }
            RenderStyle::ExprRgb { .. }
            | RenderStyle::ExprMulti { .. }
            | RenderStyle::Pansharpen { .. }
            | RenderStyle::MultiBand { .. }
            | RenderStyle::Vector { .. } => Err(TilerError::BadRequest(
                "multi-band custom expressions, pansharpening, and vector extraction are rendered via bbox/vector pipeline".into(),
            )),
            RenderStyle::ExprVm { prog, rescale, colormap } => {
                let style = SingleBandStyle {
                    rescale_min: rescale.0,
                    rescale_max: rescale.1,
                    colormap: *colormap,
                    resample: req.resample,
                    format: req.format,
                };
                if is_single && prog.used_bands.is_empty() {
                    return Ok((
                        self.run_heavy_cpu_render(|| {
                            render_expr_vm::<N>(plan, &[], prog, &style, (ifd.width, ifd.height))
                        })
                        .await,
                        ExecutionReceipt::fused_cpu(GpuDecision::NotAttempted),
                    ));
                }
                let batch = self
                    .prepare_tile_bands(&source, &prog.used_bands, apply_unscale_math, true, true)
                    .await?;
                let refs = batch.single_refs();
                let srcs = batch.sources(&refs,plan.origin());
                let sid = source.scene_cog_id(&prog.used_bands);
                self.finish_gpu_or_cpu(
                    |gpu| gpu.try_render_expr::<N>(sid, ifd_idx, plan, &srcs, prog, &style),
                    || {
                        self.run_heavy_cpu_render(|| {
                            render_expr_vm::<N>(plan, &srcs, prog, &style, (ifd.width, ifd.height))
                        })
                    },
                )
                .await
            }
            RenderStyle::Speckle {
                bands_1based, algorithm, post, rescale_min, rescale_max, colormap,
            } => {
                let single_style = SingleBandStyle {
                    rescale_min: rescale_min[0],
                    rescale_max: rescale_max[0],
                    colormap: *colormap,
                    resample: req.resample,
                    format: req.format,
                };
                let rgb_style = RgbStyle {
                    rescale_min: *rescale_min,
                    rescale_max: *rescale_max,
                    resample: req.resample,
                    format: req.format,
                };
                let batch = self
                    .prepare_tile_bands(&source, bands_1based, apply_unscale_math, true, false)
                    .await?;
                let refs = batch.single_refs();
                let srcs = batch.sources(&refs,plan.origin());
                let spec = crate::gpu_types::SpeckleTileSpec {
                    algorithm: *algorithm,
                    post: *post,
                    single_style: &single_style,
                    rgb_style: Some(&rgb_style),
                };
                let src_refs: Vec<&BandSource<'_>> = srcs.iter().collect();
                let (gpu_cog_id, gpu_ifd_idx) = match source {
                    TileSourceKind::Single { cog, ifd_idx, .. } => (cog.id, ifd_idx),
                    TileSourceKind::Multi { .. } => (0, 0),
                };
                self.finish_gpu_or_cpu_fallible(
                    |gpu| {
                        gpu.try_render_speckle::<N>(
                            crate::gpu_types::CogMultiBandSourceId {
                                cog_id: gpu_cog_id,
                                ifd_idx: gpu_ifd_idx,
                                bands_1based,
                            },
                            plan, &srcs, &spec,
                        )
                    },
                    || {
                        let render = self.run_cpu_render(N, ResampleMode::Cubic, || {
                            render_speckle_tile::<N>(plan, &src_refs, *algorithm, *post, &single_style, Some(&rgb_style))
                        });
                        async move { render.await.map_err(TilerError::BadRequest) }
                    },
                )
                .await
            }
            RenderStyle::Complex { band_1based, mode, rescale, colormap } => {
                let batch = self
                    .prepare_tile_bands(&source, &[*band_1based], apply_unscale_math, true, false)
                    .await?;
                let refs = batch.single_refs();
                let src = batch.sources(&refs,plan.origin()).swap_remove(0);
                let style = SingleBandStyle {
                    rescale_min: rescale.0,
                    rescale_max: rescale.1,
                    colormap: *colormap,
                    resample: req.resample,
                    format: req.format,
                };
                let mode = *mode;
                Ok((
                    self.run_cpu_render(N, req.resample, || render_complex_tile::<N>(plan, &src, &style, mode)).await,
                    ExecutionReceipt::fused_cpu(GpuDecision::NotAttempted),
                ))
            }
            RenderStyle::ComplexCoherence { bands_1based, window, rescale, colormap } => {
                let batch = self
                    .prepare_tile_bands(&source, bands_1based, apply_unscale_math, true, false)
                    .await?;
                let refs = batch.single_refs();
                let Ok([src0, src1]): Result<[BandSource<'_>; 2], _> = batch.sources(&refs,plan.origin()).try_into() else {
                    unreachable!("ComplexCoherence always requests 2 bands")
                };
                let style = SingleBandStyle {
                    rescale_min: rescale.0,
                    rescale_max: rescale.1,
                    colormap: *colormap,
                    resample: req.resample,
                    format: req.format,
                };
                let window = *window;
                Ok((
                    self.run_cpu_render(N, ResampleMode::Cubic, || {
                        render_complex_coherence_tile::<N>(plan, &src0, &src1, window, &style)
                    })
                    .await,
                    ExecutionReceipt::fused_cpu(GpuDecision::NotAttempted),
                ))
            }
        }
    }

    /// Sample direct source bands (`SingleBand` / `Rgb` / `MultiBand`) for a WebMercator XYZ tile
    /// directly into a pooled [`cogzilla_codec::AlignedF32Slab`], avoiding intermediate
    /// `OutputFormat::RawF32` byte buffers and `to_le_bytes`/`from_le_bytes` passes.
    pub(crate) async fn read_xyz_bands_to_slab(
        &self,
        cog: &OpenedCog,
        tile: cogzilla_proj::TileCoord,
        tile_size: u32,
        bands_1based: &[u16],
        resample: ResampleMode,
        unscale: bool,
    ) -> Result<
        Option<(
            cogzilla_codec::AlignedF32Slab,
            cogzilla_rt::WorkingMemoryLease,
        )>,
        TilerError,
    > {
        #[cfg(not(target_arch = "wasm32"))]
        match tile_size {
            256 => {
                self.read_xyz_bands_to_slab_sized::<256>(cog, tile, bands_1based, resample, unscale)
                    .await
            }
            512 => {
                self.read_xyz_bands_to_slab_sized::<512>(cog, tile, bands_1based, resample, unscale)
                    .await
            }
            _ => Ok(None),
        }
        #[cfg(target_arch = "wasm32")]
        match tile_size {
            256 => {
                self.read_xyz_bands_to_slab_sized::<256>(cog, tile, bands_1based, resample, unscale)
                    .await
            }
            _ => Ok(None),
        }
    }

    async fn read_xyz_bands_to_slab_sized<const N: usize>(
        &self,
        cog: &OpenedCog,
        tile: cogzilla_proj::TileCoord,
        bands_1based: &[u16],
        resample: ResampleMode,
        unscale: bool,
    ) -> Result<
        Option<(
            cogzilla_codec::AlignedF32Slab,
            cogzilla_rt::WorkingMemoryLease,
        )>,
        TilerError,
    > {
        if bands_1based.is_empty()
            || crate::ortho::resolve_cog_rpc(cog, &crate::ortho::OrthoOptions::default())?.is_some()
        {
            return Ok(None);
        }
        let crs = self.get_or_build_crs_arc(cog)?;
        let (target_rx, target_ry) =
            cogzilla_proj::target_resolution_for_tile(&crs, tile, N as u32);
        let ifd_idx = cog.index.select_ifd(target_rx, target_ry);
        let ifd = &cog.index.ifds[ifd_idx];
        if ifd.sample_type.is_complex() {
            return Ok(None);
        }
        for &b1 in bands_1based {
            if b1 == 0 || b1 > ifd.samples_per_pixel {
                return Err(TilerError::band_out_of_range(
                    usize::from(b1),
                    usize::from(ifd.samples_per_pixel),
                ));
            }
        }
        let npix = N * N;
        let (total, est_working_bytes) = (|| {
            let total = bands_1based.len().checked_mul(npix)?;
            let slab_bytes_usize = total.checked_mul(std::mem::size_of::<f32>())?;
            let slab_bytes = u64::try_from(slab_bytes_usize).ok()?;
            // Match `estimate_bbox_working_bytes_with_mask_width` (`2×` plane bytes + 1-byte mask)
            // so repeated-band XYZ reads enforce the exact same working-memory budget as `bbox`.
            let est = slab_bytes.checked_mul(2)?.checked_add(npix as u64)?;
            Some((total, est))
        })()
        .ok_or_else(|| {
            TilerError::Work(
                self.working_mem
                    .reject_too_large_at(cogzilla_rt::WorkingMemorySite::BboxRender, u64::MAX),
            )
        })?;
        let lease = if est_working_bytes > crate::context::WORKING_MEM_RESERVE_THRESHOLD {
            self.working_mem.try_acquire_at(
                cogzilla_rt::WorkingMemorySite::BboxRender,
                crate::bbox::core::uncovered_scene_bytes(est_working_bytes),
            )?
        } else {
            cogzilla_rt::WorkingMemoryLease::inert()
        };
        self.stats.tiles_served.fetch_add(1, Ordering::Relaxed);
        let Some(plan) = CoordPlan::<N>::build(
            &crs,
            &ifd.crs_to_pixel,
            ifd.gcp_poly.as_deref(),
            ifd.width,
            ifd.height,
            tile,
        ) else {
            self.stats
                .empty_short_circuits
                .fetch_add(1, Ordering::Relaxed);
            let mut slab = cogzilla_codec::AlignedF32Slab::new_uninit(total);
            slab.as_mut_slice().fill(f32::NAN);
            return Ok(Some((slab, lease)));
        };
        let Some(tile_range) = tile_fetch_range_for_plan(&plan, resample, 0, ifd) else {
            self.stats
                .empty_short_circuits
                .fetch_add(1, Ordering::Relaxed);
            let mut slab = cogzilla_codec::AlignedF32Slab::new_uninit(total);
            slab.as_mut_slice().fill(f32::NAN);
            return Ok(Some((slab, lease)));
        };
        let fetched = self
            .fetch_tile_bands(cog, ifd_idx, tile_range, bands_1based, true, false)
            .await?;
        let (tx0, tx1, ty0, ty1) = tile_range;
        let grid = BandSourceGrid {
            ifd,
            tx0,
            ty0,
            grid_w: tx1 - tx0 + 1,
            grid_h: ty1 - ty0 + 1,
            cog,
        };
        let refs = fetched.band_refs();
        let srcs = fetched.band_sources(grid, &refs, unscale, plan.origin());
        if srcs.iter().all(BandSource::all_nodata) {
            self.stats
                .empty_short_circuits
                .fetch_add(1, Ordering::Relaxed);
        }
        let slab = self
            .run_cpu_render(N, resample, || {
                let mut slab = cogzilla_codec::AlignedF32Slab::new_uninit(total);
                cogzilla_kernel::sample_bands_into::<N>(
                    &plan,
                    &srcs,
                    resample,
                    slab.as_mut_slice(),
                );
                slab
            })
            .await;
        Ok(Some((slab, lease)))
    }
}

#[cfg(test)]
mod tests;
