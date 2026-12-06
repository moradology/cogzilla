//! Sized tile rendering implementation across all `RenderStyle` modes.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use bytes::Bytes;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::{
    BandSource, ResampleMode, RgbStyle, SingleBandStyle, render_bandmath,
    render_complex_coherence_tile, render_complex_tile, render_dem_algorithm, render_expr_vm,
    render_lupton_rgb, render_rgb_bands, render_sar_rgb, render_single_band, render_speckle_tile,
    render_terrain_tile,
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
    math: Option<&'a cogzilla_kernel::ExprProgram>,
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
    ) -> BandSource<'a> {
        let band = self.b0[slot_idx];
        let (sc, off) = if apply_unscale {
            (
                grid.cog.index.scales.get(band as usize).copied().unwrap_or(1.0),
                grid.cog.index.offsets.get(band as usize).copied().unwrap_or(0.0),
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
        .with_scale_offset(sc, off)
    }

    fn band_sources<'a>(
        &self,
        grid: BandSourceGrid<'_>,
        refs: &'a [Vec<Option<&'a cogzilla_codec::DecodedBand>>],
        apply_unscale: bool,
    ) -> Vec<BandSource<'a>> {
        (0..self.b0.len())
            .map(|i| self.make_source(i, grid, &refs[i], apply_unscale))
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
                let mut h: u64 = 0xcbf2_9ce4_8422_2325;
                for &b in bands_1based {
                    let cid = cogs.get(b.saturating_sub(1) as usize).map_or(0, |c| c.id);
                    for byte in cid.to_le_bytes() {
                        h ^= byte as u64;
                        h = h.wrapping_mul(0x0000_0100_0000_01b3);
                    }
                }
                h | (1u64 << 63)
            }
        }
    }

    fn make_multi_src(&self, b_1based: u16, apply_unscale: bool) -> Result<BandSource<'a>, TilerError> {
        let Self::Multi { cogs, ifd, tile_range: (tx0, tx1, ty0, ty1), all_refs, .. } = *self else {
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
                cogs[idx].index.scales.first().copied().unwrap_or(1.0),
                cogs[idx].index.offsets.first().copied().unwrap_or(0.0),
            )
        } else {
            (1.0, 0.0)
        };
        Ok(BandSource::new(
            ifd.width, ifd.height, ifd.tile_width, ifd.tile_height,
            tx0, ty0, tx1 - tx0 + 1, ty1 - ty0 + 1, &all_refs[idx],
        )
        .with_scale_offset(sc, off))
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

    fn sources<'b>(&'b self, refs: &'b [Vec<Option<&'b cogzilla_codec::DecodedBand>>]) -> Vec<BandSource<'b>>
    where
        'a: 'b,
    {
        match self {
            Self::Single { fetched, grid, apply_unscale } => {
                fetched.band_sources(*grid, refs, *apply_unscale)
            }
            Self::Multi { source, bands_1based, apply_unscale } => bands_1based
                .iter()
                .map(|&b| {
                    source
                        .make_multi_src(b, *apply_unscale)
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
            TileSourceKind::Single { cog, ifd_idx, tile_range } => {
                let fetched = self
                    .fetch_tile_bands(cog, ifd_idx, tile_range, bands_1based, require_nonzero, expr_err_fmt)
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
                Ok(ResolvedBandBatch::Single { fetched, grid, apply_unscale })
            }
            TileSourceKind::Multi { .. } => {
                for &b in bands_1based {
                    let _ = source.make_multi_src(b, apply_unscale)?;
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

        let mut single_math_read = None;
        let mut multi_math_blocks = None;

        if let Some(prog) = elev.math {
            match *source {
                TileSourceKind::Single { cog, .. } => {
                    let mut read = Box::pin(self.read_terrain_blocks(
                        cog,
                        ifd_idx,
                        super::context::TerrainBlockRead {
                            tile_range,
                            band_1based: elev.band_1based,
                            math: Some(prog),
                            unscale: req.unscale,
                            defer_math: gpu.is_some(),
                        },
                    ))
                    .await?;
                    if let Some(gpu) = gpu {
                        let ref_vecs: Vec<_> = prog.used_bands.iter().map(|&b| read.band(b)).collect();
                        let srcs: Vec<BandSource<'_>> = prog
                            .used_bands
                            .iter()
                            .zip(&ref_vecs)
                            .map(|(&b, refs)| {
                                let (sc, off) = if req.unscale { band_scale_offset(cog, b) } else { (1.0, 0.0) };
                                BandSource::new(
                                    ifd.width, ifd.height, ifd.tile_width, ifd.tile_height,
                                    tx0, ty0, grid_w, grid_h, refs,
                                )
                                .with_scale_offset(sc, off)
                            })
                            .collect();
                        let cache_key = crate::gpu::GpuBackend::multiband_key(
                            cog.id, ifd_idx, cogzilla_raster::DecodeMask::Apply, &prog.used_bands, &srcs,
                        );
                        if let Some(bytes) = Self::try_gpu_elevation_expr::<N>(gpu, cache_key, plan, &srcs, prog, req, &elev.mode).await {
                            self.stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                            return Ok((bytes, ExecutionReceipt::gpu()));
                        }
                    }
                    read.compute_math(cog, prog, req.unscale);
                    single_math_read = Some(read);
                }
                TileSourceKind::Multi { cogs, all_refs, .. } => {
                    let apply_unscale = req.unscale && req.style.needs_source_unscale(req.format);
                    let srcs = prog
                        .used_bands
                        .iter()
                        .map(|&b| source.make_multi_src(b, apply_unscale))
                        .collect::<Result<Vec<_>, _>>()?;
                    if let Some(gpu) = gpu
                        && let Some(bytes) = Self::try_gpu_elevation_expr::<N>(gpu, None, plan, &srcs, prog, req, &elev.mode).await
                    {
                        self.stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                        return Ok((bytes, ExecutionReceipt::gpu()));
                    }
                    let mut inputs = Vec::with_capacity(prog.used_bands.len());
                    for &b in &prog.used_bands {
                        let idx = b.saturating_sub(1) as usize;
                        let scale_offset = req.unscale.then(|| {
                            (
                                cogs[idx].index.scales.first().copied().unwrap_or(1.0),
                                cogs[idx].index.offsets.first().copied().unwrap_or(0.0),
                            )
                        });
                        inputs.push((&all_refs[idx][..], None, scale_offset));
                    }
                    multi_math_blocks = Some(super::block_in_place_if_multithread(true, || {
                        cogzilla_kernel::band_math_blocks(prog, &inputs)
                    }));
                }
            }
        }

        let mut gpu_decision = if elev.math.is_some() && gpu.is_some() {
            GpuDecision::Declined
        } else {
            GpuDecision::NotAttempted
        };

        let batch;
        let batch_refs;
        let math_refs;
        let multi_refs;
        let src = if let Some(read) = &single_math_read {
            math_refs = read.refs(elev.band_1based);
            BandSource::new(
                ifd.width, ifd.height, ifd.tile_width, ifd.tile_height,
                tx0, ty0, grid_w, grid_h, &math_refs,
            )
        } else if let Some(blocks) = &multi_math_blocks {
            multi_refs = blocks.iter().map(Option::as_ref).collect::<Vec<_>>();
            BandSource::new(
                ifd.width, ifd.height, ifd.tile_width, ifd.tile_height,
                tx0, ty0, grid_w, grid_h, &multi_refs,
            )
        } else {
            let apply_unscale = match source {
                TileSourceKind::Single { .. } => req.unscale,
                TileSourceKind::Multi { .. } => req.unscale && req.style.needs_source_unscale(req.format),
            };
            batch = self
                .prepare_tile_bands(source, &[elev.band_1based], apply_unscale, false, false)
                .await?;
            batch_refs = batch.single_refs();
            batch.sources(&batch_refs).swap_remove(0)
        };

        if matches!(source, TileSourceKind::Single { .. }) && src.all_nodata() {
            self.stats.empty_short_circuits.fetch_add(1, Ordering::Relaxed);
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
                ElevationMode::Dem { algorithm, pixel_size_m, style } => {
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
            ElevationMode::Dem { algorithm, pixel_size_m, style } => {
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
        cache_key: Option<crate::gpu::MultiBandSlabKey>,
        plan: &CoordPlan<N>,
        srcs: &[BandSource<'_>],
        prog: &cogzilla_kernel::ExprProgram,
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
            ElevationMode::Dem { algorithm, pixel_size_m, style } => {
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
        Ok((cpu_fallback().await, ExecutionReceipt::fused_cpu(gpu_decision)))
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
            let Some((_crs, ifd_idx, plan)) =
                self.build_tile_plan_with_ortho::<N>(cog, req.tile, ortho).await?
            else {
                self.stats.empty_short_circuits.fetch_add(1, Ordering::Relaxed);
                return Ok((
                    crate::encode::empty_tile_for_style(N as u32, req.format, req.style),
                    ExecutionReceipt::synthesized_empty(),
                ));
            };
            (ifd_idx, plan)
        } else {
            let crs = self.get_or_build_crs_arc(cog)?;
            let (target_rx, target_ry) = crs.target_resolution_for_tile(req.tile, N as u32);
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
                self.stats.empty_short_circuits.fetch_add(1, Ordering::Relaxed);
                return Ok((
                    crate::encode::empty_tile_for_style(N as u32, req.format, req.style),
                    ExecutionReceipt::synthesized_empty(),
                ));
            };
            (ifd_idx, plan)
        };
        let ifd = &cog.index.ifds[ifd_idx];

        let (bx0, _, bx1, _) = tile_bounds_3857(req.tile);
        let tile_pixel_size_m = (bx1 - bx0) / N as f64;
        let tile_range = tile_fetch_range_for_plan(
            &plan,
            req.resample,
            req.style.halo_out_px_for_pixel_size(tile_pixel_size_m),
            ifd,
        );
        self.dispatch_tile_style::<N>(
            TileSourceKind::Single { cog, ifd_idx, tile_range },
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
        let apply_unscale_visual = req.unscale && req.style.needs_source_unscale(req.format);
        let apply_unscale_math = if is_single { req.unscale } else { apply_unscale_visual };

        match req.style {
            RenderStyle::SingleBand { band_1based, rescale, colormap } => {
                let batch = self
                    .prepare_tile_bands(&source, &[*band_1based], apply_unscale_visual, false, false)
                    .await?;
                let refs = batch.single_refs();
                let src = batch.sources(&refs).swap_remove(0);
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
                let srcs = batch.sources(&refs);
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
                let Ok(srcs): Result<[BandSource<'_>; 3], _> = batch.sources(&refs).try_into() else {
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
                let Ok(srcs): Result<[BandSource<'_>; 2], _> = batch.sources(&refs).try_into() else {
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
            RenderStyle::Rgb { bands_1based, rescale_min, rescale_max } => {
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
                let Ok(srcs): Result<[BandSource<'_>; 3], _> = batch.sources(&refs).try_into() else {
                    unreachable!("Rgb always requests 3 bands")
                };
                if is_single && srcs[0].all_nodata() && srcs[1].all_nodata() && srcs[2].all_nodata() {
                    self.stats.empty_short_circuits.fetch_add(1, Ordering::Relaxed);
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
                let srcs = batch.sources(&refs);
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
                let srcs = batch.sources(&refs);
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
                self.finish_gpu_or_cpu(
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
                        self.run_cpu_render(N, ResampleMode::Cubic, || {
                            render_speckle_tile::<N>(plan, &src_refs, *algorithm, *post, &single_style, Some(&rgb_style))
                        })
                    },
                )
                .await
            }
            RenderStyle::Complex { band_1based, mode, rescale, colormap } => {
                let batch = self
                    .prepare_tile_bands(&source, &[*band_1based], apply_unscale_math, true, false)
                    .await?;
                let refs = batch.single_refs();
                let src = batch.sources(&refs).swap_remove(0);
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
                let Ok([src0, src1]): Result<[BandSource<'_>; 2], _> = batch.sources(&refs).try_into() else {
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
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::Ordering;

    use cogzilla_codec::{AlignedF32Slab, BandData, BlockStats, DecodedBand, DecodedTile};
    use cogzilla_io::MemoryByteStore;
    use cogzilla_kernel::{
        ColormapName, ComplexMode, DemAlgorithm, ExprProgram, OutputFormat, PansharpenParams,
        ResampleMode, SpectralExpr,
    };
    use cogzilla_proj::{TileCoord, tile_bounds_3857, tile_ground_dxy_3857};
    use cogzilla_raster::{CurvatureKind, SampleType};
    use cogzilla_tiff::PlanarConfig;
    use cogzilla_tiff::geotiff::{
        GeoTiffGridSpec, GeoTiffWriteOptions, write_geotiff_typed_f32_chw_with_options,
    };

    use crate::cog::{TileDispatch, TilerContext};
    use crate::error::TilerError;
    use crate::ortho::OrthoOptions;
    use crate::plan::{ContourExtractSpec, RenderPath, RenderStyle, VectorExtractMode};

    use super::{BandSourceGrid, FetchedTileBands, resolve_dem_algorithm_and_pixel_size};

    fn make_const_bands_cog(
        w: u32,
        h: u32,
        bbox: [f64; 4],
        band_vals: &[f32],
    ) -> Vec<u8> {
        let mut raw = Vec::with_capacity(band_vals.len() * (w as usize) * (h as usize) * 4);
        for &val in band_vals {
            let bytes = val.to_le_bytes();
            for _ in 0..(w * h) {
                raw.extend_from_slice(&bytes);
            }
        }
        write_geotiff_typed_f32_chw_with_options(
            &raw,
            SampleType::Float32,
            None,
            None,
            |v| v,
            GeoTiffGridSpec {
                width: w,
                height: h,
                bbox,
                epsg: 4326,
                return_mask: false,
                options: GeoTiffWriteOptions::default(),
            },
        )
        .to_vec()
    }

    async fn open_mem_cog(
        key: &str,
        bytes: Vec<u8>,
    ) -> (TilerContext<MemoryByteStore>, Arc<cogzilla_io::OpenedCog>) {
        let store = MemoryByteStore::new();
        store.insert(key, bytes);
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let cog = ctx.open_cog(key).await.expect("open synthetic COG");
        (ctx, cog)
    }

    fn make_decoded_band(val: f32) -> DecodedBand {
        let mut slab = AlignedF32Slab::new_uninit(16);
        slab.as_mut_slice().fill(val);
        DecodedBand {
            data: BandData::F32(slab),
            width: 4,
            height: 4,
            stats: BlockStats {
                all_nodata: val.is_nan(),
                no_nodata: !val.is_nan(),
                min: val,
                max: val,
            },
        }
    }

    #[test]
    fn resolve_dem_algorithm_and_pixel_size_distinguishes_ground_vs_mercator() {
        // High-latitude tile (~66°N) where cos(lat) shrinks ground spacing significantly.
        let tile = TileCoord { z: 4, x: 8, y: 2 };
        let tile_size = 256u32;
        let (bx0, _, bx1, _) = tile_bounds_3857(tile);
        let tile_px_m = (bx1 - bx0) / tile_size as f64;
        let expected_ground = tile_ground_dxy_3857(tile, tile_size).0 as f32;
        assert!(
            expected_ground < (tile_px_m as f32) * 0.6,
            "expected high-latitude ground spacing ({expected_ground}) << mercator ({tile_px_m})"
        );

        // Web Mercator-native algorithms keep tile_pixel_size_m.
        let (alg, px_m) = resolve_dem_algorithm_and_pixel_size(
            DemAlgorithm::Slope { z_factor: 1.0 },
            tile,
            tile_size,
            tile_px_m,
        );
        assert_eq!(alg, DemAlgorithm::Slope { z_factor: 1.0 });
        assert!((px_m - tile_px_m as f32).abs() < 1e-3);

        let (_, sr_plain_px) = resolve_dem_algorithm_and_pixel_size(
            DemAlgorithm::ShadedRelief {
                azimuth_deg: 315.0,
                altitude_deg: 45.0,
                z_factor: 1.0,
                blend_intensity: 0.5,
                multidirectional: false,
                cast_shadows: false,
                ambient_svf: 0.0,
                shadow_radius: 4,
                penumbra_deg: 0.0,
            },
            tile,
            tile_size,
            tile_px_m,
        );
        assert!((sr_plain_px - tile_px_m as f32).abs() < 1e-3);

        // Ground-metre algorithms use tile_ground_dxy_3857.
        for metric_alg in [
            DemAlgorithm::Curvature {
                kind: CurvatureKind::Mean,
                z_factor: 1.0,
            },
            DemAlgorithm::Svf {
                radius: 4,
                directions: 8,
                z_factor: 1.0,
            },
            DemAlgorithm::Shadows {
                azimuth_deg: 315.0,
                altitude_deg: 45.0,
                radius: 4,
                z_factor: 1.0,
                penumbra_deg: 0.0,
            },
            DemAlgorithm::ShadedRelief {
                azimuth_deg: 315.0,
                altitude_deg: 45.0,
                z_factor: 1.0,
                blend_intensity: 0.5,
                multidirectional: false,
                cast_shadows: true,
                ambient_svf: 0.0,
                shadow_radius: 4,
                penumbra_deg: 0.0,
            },
        ] {
            let (_, m_px) =
                resolve_dem_algorithm_and_pixel_size(metric_alg, tile, tile_size, tile_px_m);
            assert!(
                (m_px - expected_ground).abs() < 1e-3,
                "expected ground meters {expected_ground} for {metric_alg:?}, got {m_px}"
            );
        }

        // World-space TPI radius_m uses ground metres at the tile latitude.
        let (resolved_tpi, tpi_px) = resolve_dem_algorithm_and_pixel_size(
            DemAlgorithm::Tpi {
                radius: 1,
                radius_m: Some((expected_ground * 5.0) as f32),
                normalize: false,
            },
            tile,
            tile_size,
            tile_px_m,
        );
        assert!(
            (tpi_px - expected_ground).abs() < 1e-3,
            "expected ground meters {expected_ground} for TPI radius_m, got {tpi_px}"
        );
        assert_eq!(
            resolved_tpi,
            DemAlgorithm::Tpi {
                radius: 5,
                radius_m: None,
                normalize: false,
            }
        );
    }

    #[tokio::test]
    async fn fetched_tile_bands_chunky_planar_refs_and_unscale_sources() {
        let bytes = make_const_bands_cog(4, 4, [0.0, 0.0, 4.0, 4.0], &[1.0, 2.0]);
        let (ctx, cog_arc) = open_mem_cog("mem://scale_test.tif", bytes).await;
        drop(ctx);
        let mut cog = Arc::try_unwrap(cog_arc).expect("sole OpenedCog owner after dropping ctx");
        let mut idx = (*cog.index).clone();
        idx.scales = vec![2.5]; // only band 0 has explicit scale/offset; band 1 falls back to (1, 0)
        idx.offsets = vec![10.0];
        cog.index = Arc::new(idx);

        // Chunky: 2 tiles (first present with 2 bands, second missing/None), requesting b0=[1, 0, 5]
        let chunky_tile = Arc::new(DecodedTile {
            bands: vec![make_decoded_band(4.0), make_decoded_band(9.0)],
        });
        let chunky = FetchedTileBands {
            tiles: vec![Some(chunky_tile), None],
            planar: PlanarConfig::Chunky,
            grid_len: 2,
            b0: vec![1, 0, 5],
            plane_slots: Vec::new(),
        };
        let refs = chunky.band_refs();
        assert_eq!(refs.len(), 3);
        assert!(refs[0][0].is_some() && refs[0][1].is_none());
        assert!(refs[1][0].is_some() && refs[1][1].is_none());
        assert!(refs[2][0].is_none() && refs[2][1].is_none());

        let grid = BandSourceGrid {
            ifd: &cog.index.ifds[0],
            tx0: 0,
            ty0: 0,
            grid_w: 2,
            grid_h: 1,
            cog: &cog,
        };
        // apply_unscale = false -> raw values (band 1 = 9.0, band 0 = 4.0)
        let raw_srcs = chunky.band_sources(grid, &refs, false);
        assert_eq!(raw_srcs.len(), 3);
        assert!((raw_srcs[0].sample_checked(0, 0) - 9.0).abs() < 1e-5);
        assert!((raw_srcs[1].sample_checked(0, 0) - 4.0).abs() < 1e-5);

        // apply_unscale = true -> band 0 gets 4.0 * 2.5 + 10.0 = 20.0; band 1 falls back to (1.0, 0.0)
        let unscaled_srcs = chunky.band_sources(grid, &refs, true);
        assert!((unscaled_srcs[0].sample_checked(0, 0) - 9.0).abs() < 1e-5);
        assert!((unscaled_srcs[1].sample_checked(0, 0) - 20.0).abs() < 1e-5);

        // Planar: 2 unique planes across grid_len=2, plane_slots=[1, 0, 1]
        let p0_t0 = Arc::new(DecodedTile { bands: vec![make_decoded_band(11.0)] });
        let p1_t0 = Arc::new(DecodedTile { bands: vec![make_decoded_band(22.0)] });
        let planar = FetchedTileBands {
            tiles: vec![Some(p0_t0), None, Some(p1_t0), None],
            planar: PlanarConfig::Planar,
            grid_len: 2,
            b0: vec![1, 0, 1],
            plane_slots: vec![1, 0, 1],
        };
        let p_refs = planar.band_refs();
        assert_eq!(p_refs.len(), 3);
        let p_srcs = planar.band_sources(grid, &p_refs, false);
        assert!((p_srcs[0].sample_checked(0, 0) - 22.0).abs() < 1e-5);
        assert!((p_srcs[1].sample_checked(0, 0) - 11.0).abs() < 1e-5);
        assert!((p_srcs[2].sample_checked(0, 0) - 22.0).abs() < 1e-5);
    }

    #[tokio::test]
    async fn fetch_tile_bands_validates_band_bounds_and_error_messages() {
        let bytes = make_const_bands_cog(8, 8, [0.0, 0.0, 8.0, 8.0], &[1.0, 2.0]);
        let (ctx, cog) = open_mem_cog("mem://bounds_check.tif", bytes).await;

        // require_nonzero = true rejects band 0 with both message formats
        let err = ctx
            .fetch_tile_bands(&cog, 0, (0, 0, 0, 0), &[0], true, false)
            .await
            .err()
            .expect("band 0 should fail when require_nonzero=true");
        assert!(
            matches!(&err, TilerError::BadRequest(msg) if msg.contains("band 0 out of range (dataset has 2 bands)")),
            "unexpected error: {err:?}"
        );

        let err = ctx
            .fetch_tile_bands(&cog, 0, (0, 0, 0, 0), &[0], true, true)
            .await
            .err()
            .expect("expression band b0 should fail when require_nonzero=true");
        assert!(
            matches!(&err, TilerError::BadRequest(msg) if msg.contains("expression band b0 out of range (dataset has 2 bands)")),
            "unexpected error: {err:?}"
        );

        // require_nonzero = false saturates band 0 to index 0
        let ok = ctx
            .fetch_tile_bands(&cog, 0, (0, 0, 0, 0), &[0], false, false)
            .await
            .expect("band 0 saturates when require_nonzero=false");
        assert_eq!(ok.b0, vec![0]);

        // Out-of-range band 3 (> 2) fails with both formats
        let err = ctx
            .fetch_tile_bands(&cog, 0, (0, 0, 0, 0), &[3], false, false)
            .await
            .err()
            .expect("band 3 should fail on 2-band dataset");
        assert!(
            matches!(&err, TilerError::BadRequest(msg) if msg.contains("band 3 out of range")),
            "unexpected error: {err:?}"
        );

        let err = ctx
            .fetch_tile_bands(&cog, 0, (0, 0, 0, 0), &[3], true, true)
            .await
            .err()
            .expect("expression band b3 should fail on 2-band dataset");
        assert!(
            matches!(&err, TilerError::BadRequest(msg) if msg.contains("expression band b3 out of range")),
            "unexpected error: {err:?}"
        );

        // Valid repeated bands succeed with 0-based indices preserved
        let fetched = ctx
            .fetch_tile_bands(&cog, 0, (0, 0, 0, 0), &[2, 1, 2], true, false)
            .await
            .expect("valid repeated bands");
        assert_eq!(fetched.b0, vec![1, 0, 1]);
    }

    #[tokio::test]
    async fn render_tile_sized_out_of_bounds_and_bbox_only_style_errors() {
        let bytes = make_const_bands_cog(16, 16, [0.0, 0.0, 20.0, 20.0], &[10.0, 20.0, 30.0]);
        let (ctx, cog) = open_mem_cog("mem://oob_and_styles.tif", bytes).await;
        let ortho = OrthoOptions::default();

        // Tile completely outside [0, 0, 20, 20] -> short-circuits with empty tile
        let style = RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 255.0),
            colormap: ColormapName::Grayscale,
        };
        let before = ctx.stats.empty_short_circuits.load(Ordering::Relaxed);
        let (raw, path) = ctx
            .render_tile_sized_with_ortho::<64>(
                &cog,
                TileDispatch {
                    tile: TileCoord { z: 4, x: 0, y: 0 },
                    tile_size: 64,
                    style: &style,
                    resample: ResampleMode::Nearest,
                    format: OutputFormat::RawF32,
                    unscale: false,
                },
                &ortho,
            )
            .await
            .expect("OOB tile should return empty tile");
        assert_eq!(path, RenderPath::FusedCpu);
        assert_eq!(raw.len(), 64 * 64 * 4);
        assert!(raw.chunks_exact(4).all(|c| f32::from_le_bytes(c.try_into().unwrap()).is_nan()));
        assert_eq!(ctx.stats.empty_short_circuits.load(Ordering::Relaxed), before + 1);

        // Intersecting tile (z=4, x=8, y=7 covers [0..22.5°, 0..~21.9°]) rejects bbox/vector-only styles
        let prog = ExprProgram::compile("b1").expect("compile b1");
        let unsupported_styles = [
            RenderStyle::MultiBand {
                bands_1based: vec![1, 2],
            },
            RenderStyle::ExprMulti {
                progs: vec![prog.clone()],
            },
            RenderStyle::ExprRgb {
                progs: [prog.clone(), prog.clone(), prog.clone()],
                rescale_min: [0.0; 3],
                rescale_max: [255.0; 3],
            },
            RenderStyle::Pansharpen {
                bands_1based: [1, 2, 3, 1, 0],
                band_count: 4,
                params: PansharpenParams::default(),
                ms_resample: ResampleMode::Bilinear,
                rescale_min: [0.0; 3],
                rescale_max: [255.0; 3],
            },
            RenderStyle::Vector {
                band_1based: 1,
                math: None,
                mode: VectorExtractMode::Contours,
                spec: ContourExtractSpec::default(),
                mvt_extent: 4096,
                mvt_buffer: 64,
                corner_lattice: false,
            },
        ];
        for bad_style in &unsupported_styles {
            let err = ctx
                .render_tile_sized_with_ortho::<64>(
                    &cog,
                    TileDispatch {
                        tile: TileCoord { z: 4, x: 8, y: 7 },
                        tile_size: 64,
                        style: bad_style,
                        resample: ResampleMode::Nearest,
                        format: OutputFormat::RawF32,
                        unscale: false,
                    },
                    &ortho,
                )
                .await
                .unwrap_err();
            assert!(
                matches!(&err, TilerError::BadRequest(m) if m.contains("bbox/vector pipeline")),
                "expected bbox/vector BadRequest for {bad_style:?}, got {err:?}"
            );
        }
    }

    #[tokio::test]
    async fn render_tile_sized_single_rgb_spectral_and_expr_vm() {
        let bytes = make_const_bands_cog(16, 16, [-20.0, -20.0, 25.0, 25.0], &[10.0, 30.0, 50.0]);
        let (ctx, cog) = open_mem_cog("mem://multi_style.tif", bytes).await;
        let ortho = OrthoOptions::default();
        // z=4, x=8, y=7 covers [0..22.5°, 0..~21.9°], completely inside [-20..25°, -20..25°]
        let tile = TileCoord { z: 4, x: 8, y: 7 };
        let center_idx = 32 * 64 + 32;

        // 1. SingleBand (band 2 = 30.0)
        let sb_style = RenderStyle::SingleBand {
            band_1based: 2,
            rescale: (0.0, 100.0),
            colormap: ColormapName::Grayscale,
        };
        let (raw, path) = ctx
            .render_tile_sized_with_ortho::<64>(
                &cog,
                TileDispatch {
                    tile,
                    tile_size: 64,
                    style: &sb_style,
                    resample: ResampleMode::Nearest,
                    format: OutputFormat::RawF32,
                    unscale: false,
                },
                &ortho,
            )
            .await
            .expect("single band render");
        assert!(matches!(path, RenderPath::FusedCpu | RenderPath::Gpu));
        assert_eq!(raw.len(), 64 * 64 * 4);
        let center_val = f32::from_le_bytes(raw[center_idx * 4..center_idx * 4 + 4].try_into().unwrap());
        assert!((center_val - 30.0).abs() < 1e-4, "got {center_val}");

        // 2. RGB ([1, 2, 3] -> 10.0, 30.0, 50.0 in band-major RawF32)
        let rgb_style = RenderStyle::Rgb {
            bands_1based: [1, 2, 3],
            rescale_min: [0.0; 3],
            rescale_max: [100.0; 3],
        };
        let (raw, path) = ctx
            .render_tile_sized_with_ortho::<64>(
                &cog,
                TileDispatch {
                    tile,
                    tile_size: 64,
                    style: &rgb_style,
                    resample: ResampleMode::Nearest,
                    format: OutputFormat::RawF32,
                    unscale: false,
                },
                &ortho,
            )
            .await
            .expect("rgb render");
        assert!(matches!(path, RenderPath::FusedCpu | RenderPath::Gpu));
        assert_eq!(raw.len(), 3 * 64 * 64 * 4);
        for (band_i, expected) in [10.0f32, 30.0, 50.0].into_iter().enumerate() {
            let off = (band_i * 64 * 64 + center_idx) * 4;
            let v = f32::from_le_bytes(raw[off..off + 4].try_into().unwrap());
            assert!((v - expected).abs() < 1e-4, "band {band_i}: got {v}, expected {expected}");
        }

        // 3. Spectral NormalizedDiff on [b2=30, b1=10] -> (30-10)/(30+10) = 0.5
        let spec_style = RenderStyle::Spectral {
            expr: SpectralExpr::NormalizedDiff,
            bands_1based: [2, 1, 1, 1],
            rescale: (-1.0, 1.0),
            colormap: ColormapName::Grayscale,
        };
        let (raw, path) = ctx
            .render_tile_sized_with_ortho::<64>(
                &cog,
                TileDispatch {
                    tile,
                    tile_size: 64,
                    style: &spec_style,
                    resample: ResampleMode::Nearest,
                    format: OutputFormat::RawF32,
                    unscale: false,
                },
                &ortho,
            )
            .await
            .expect("spectral render");
        assert!(matches!(path, RenderPath::FusedCpu | RenderPath::Gpu));
        let ndvi = f32::from_le_bytes(raw[center_idx * 4..center_idx * 4 + 4].try_into().unwrap());
        assert!((ndvi - 0.5).abs() < 1e-4, "expected 0.5, got {ndvi}");

        // 4. ExprVm constant (used_bands.is_empty() fast path)
        let const_style = RenderStyle::ExprVm {
            prog: ExprProgram::compile("42.5").expect("const expr"),
            rescale: (0.0, 100.0),
            colormap: ColormapName::Grayscale,
        };
        let (raw, path) = ctx
            .render_tile_sized_with_ortho::<64>(
                &cog,
                TileDispatch {
                    tile,
                    tile_size: 64,
                    style: &const_style,
                    resample: ResampleMode::Nearest,
                    format: OutputFormat::RawF32,
                    unscale: false,
                },
                &ortho,
            )
            .await
            .expect("constant expr render");
        assert_eq!(path, RenderPath::FusedCpu);
        let cval = f32::from_le_bytes(raw[center_idx * 4..center_idx * 4 + 4].try_into().unwrap());
        assert!((cval - 42.5).abs() < 1e-4, "got {cval}");

        // 5. ExprVm with bands: b1 + b3 * 0.5 = 10 + 25 = 35.0
        let expr_style = RenderStyle::ExprVm {
            prog: ExprProgram::compile("b1 + b3 * 0.5").expect("band expr"),
            rescale: (0.0, 100.0),
            colormap: ColormapName::Grayscale,
        };
        let (raw, path) = ctx
            .render_tile_sized_with_ortho::<64>(
                &cog,
                TileDispatch {
                    tile,
                    tile_size: 64,
                    style: &expr_style,
                    resample: ResampleMode::Nearest,
                    format: OutputFormat::RawF32,
                    unscale: false,
                },
                &ortho,
            )
            .await
            .expect("band expr render");
        assert!(matches!(path, RenderPath::FusedCpu | RenderPath::Gpu));
        let eval = f32::from_le_bytes(raw[center_idx * 4..center_idx * 4 + 4].try_into().unwrap());
        assert!((eval - 35.0).abs() < 1e-4, "got {eval}");

        // 6. ExprVm out-of-range band -> BadRequest
        let bad_expr = RenderStyle::ExprVm {
            prog: ExprProgram::compile("b9").expect("b9 expr"),
            rescale: (0.0, 100.0),
            colormap: ColormapName::Grayscale,
        };
        let err = ctx
            .render_tile_sized_with_ortho::<64>(
                &cog,
                TileDispatch {
                    tile,
                    tile_size: 64,
                    style: &bad_expr,
                    resample: ResampleMode::Nearest,
                    format: OutputFormat::RawF32,
                    unscale: false,
                },
                &ortho,
            )
            .await
            .unwrap_err();
        assert!(
            matches!(&err, TilerError::BadRequest(m) if m.contains("expression band b9 out of range")),
            "got {err:?}"
        );
    }

    #[tokio::test]
    async fn render_tile_sized_dem_terrain_nodata_and_complex_validation() {
        let bytes = make_const_bands_cog(16, 16, [-20.0, -20.0, 25.0, 25.0], &[100.0]);
        let (ctx, cog) = open_mem_cog("mem://flat_dem.tif", bytes).await;
        let ortho = OrthoOptions::default();
        let tile = TileCoord { z: 4, x: 8, y: 7 };
        let center_idx = 32 * 64 + 32;

        // Flat DEM slope -> 0.0 degrees
        let dem_style = RenderStyle::Dem {
            band_1based: 1,
            algorithm: DemAlgorithm::Slope { z_factor: 1.0 },
            rescale: (0.0, 90.0),
            colormap: ColormapName::Grayscale,
            math: None,
        };
        let (raw, path) = ctx
            .render_tile_sized_with_ortho::<64>(
                &cog,
                TileDispatch {
                    tile,
                    tile_size: 64,
                    style: &dem_style,
                    resample: ResampleMode::Bilinear,
                    format: OutputFormat::RawF32,
                    unscale: false,
                },
                &ortho,
            )
            .await
            .expect("dem slope render");
        assert!(matches!(path, RenderPath::FusedCpu | RenderPath::Gpu));
        let slope = f32::from_le_bytes(raw[center_idx * 4..center_idx * 4 + 4].try_into().unwrap());
        assert!(slope.is_finite() && slope.abs() < 1e-3, "expected flat slope 0, got {slope}");

        // DEM with math expression (b1 * 2.0 is still flat -> slope 0.0)
        let dem_math = RenderStyle::Dem {
            band_1based: 1,
            algorithm: DemAlgorithm::Slope { z_factor: 1.0 },
            rescale: (0.0, 90.0),
            colormap: ColormapName::Grayscale,
            math: Some(ExprProgram::compile("b1 * 2.0").expect("compile math")),
        };
        let (raw, path) = ctx
            .render_tile_sized_with_ortho::<64>(
                &cog,
                TileDispatch {
                    tile,
                    tile_size: 64,
                    style: &dem_math,
                    resample: ResampleMode::Bilinear,
                    format: OutputFormat::RawF32,
                    unscale: false,
                },
                &ortho,
            )
            .await
            .expect("dem math render");
        assert!(matches!(path, RenderPath::FusedCpu | RenderPath::Gpu));
        let slope_m = f32::from_le_bytes(raw[center_idx * 4..center_idx * 4 + 4].try_into().unwrap());
        assert!(slope_m.is_finite() && slope_m.abs() < 1e-3, "got {slope_m}");

        // Terrain Terrarium PNG output
        let terrain_style = RenderStyle::Terrain {
            band_1based: 1,
            algorithm: DemAlgorithm::Terrarium { nodata_height: None },
            math: None,
        };
        let (png, path) = ctx
            .render_tile_sized_with_ortho::<64>(
                &cog,
                TileDispatch {
                    tile,
                    tile_size: 64,
                    style: &terrain_style,
                    resample: ResampleMode::Bilinear,
                    format: OutputFormat::Png,
                    unscale: false,
                },
                &ortho,
            )
            .await
            .expect("terrain terrarium render");
        assert!(matches!(path, RenderPath::FusedCpu | RenderPath::Gpu));
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"), "expected PNG header");

        // Complex with band_1based = 0 hits require_nonzero validation
        let complex_zero = RenderStyle::Complex {
            band_1based: 0,
            mode: ComplexMode::Amplitude,
            rescale: (0.0, 1.0),
            colormap: ColormapName::Grayscale,
        };
        let err = ctx
            .render_tile_sized_with_ortho::<64>(
                &cog,
                TileDispatch {
                    tile,
                    tile_size: 64,
                    style: &complex_zero,
                    resample: ResampleMode::Nearest,
                    format: OutputFormat::RawF32,
                    unscale: false,
                },
                &ortho,
            )
            .await
            .unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(_)), "got {err:?}");

        // All-NaN COG increments empty_short_circuits
        let nan_bytes = make_const_bands_cog(16, 16, [-20.0, -20.0, 25.0, 25.0], &[f32::NAN]);
        let (nan_ctx, nan_cog) = open_mem_cog("mem://all_nan.tif", nan_bytes).await;
        let sb_style = RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 100.0),
            colormap: ColormapName::Grayscale,
        };
        let before = nan_ctx.stats.empty_short_circuits.load(Ordering::Relaxed);
        let _ = nan_ctx
            .render_tile_sized_with_ortho::<64>(
                &nan_cog,
                TileDispatch {
                    tile,
                    tile_size: 64,
                    style: &sb_style,
                    resample: ResampleMode::Nearest,
                    format: OutputFormat::RawF32,
                    unscale: false,
                },
                &ortho,
            )
            .await
            .expect("all-nan render");
        assert_eq!(nan_ctx.stats.empty_short_circuits.load(Ordering::Relaxed), before + 1);
    }
}
