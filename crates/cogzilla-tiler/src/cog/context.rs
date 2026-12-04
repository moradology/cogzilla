//! COG tile planning, terrain block reading, and batch tile dispatch on [`TilerContext`].

use std::sync::Arc;
use std::sync::atomic::Ordering;

use bytes::Bytes;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::{
    BandSource, ColormapName, ExprProgram, OutputFormat, ResampleMode, SingleBandStyle,
    render_single_band,
};
use cogzilla_proj::{CoordPlan, CrsModel, RpcPlanSpec, tile_bounds_3857};
use cogzilla_tiff::PlanarConfig;

use crate::block_store::CogBlockStore;
use crate::error::TilerError;

use crate::plan::RenderStyle;

use super::{
    BandRequest, TileDispatch, TileRequest, TilerContext, block_in_place_if_multithread,
    tile_fetch_range_for_plan,
};

/// Outcome of inspecting an RGBA / Gray+Alpha COG's alpha band for a tile.
enum AlphaTileSample {
    /// Tile does not intersect the COG; caller can short-circuit to an empty tile.
    OutOfBounds,
    /// Tile intersects the COG but has only opaque or binary `0/255` alpha.
    NoIntermediateAlpha,
    /// Tile contains intermediate translucency (`0 < alpha < 255`), resampled to tile space.
    Continuous(Vec<f32>),
}

/// The blocks a terrain algorithm reads over a tile's window: one band's, or band math's
/// over the bands it reads, block by block ([`cogzilla_kernel::band_math_blocks`]).
pub(super) struct TerrainBlocks {
    tiles: Vec<Option<Arc<cogzilla_codec::DecodedTile>>>,
    planar: bool,
    planes: Vec<u16>,
    per_plane: usize,
    math: Option<Vec<Option<cogzilla_codec::DecodedBand>>>,
}

impl TerrainBlocks {
    pub(super) fn band(&self, b_1based: u16) -> Vec<Option<&cogzilla_codec::DecodedBand>> {
        let (blocks, in_decoded) = if self.planar {
            let at = self.planes.iter().position(|&p| p + 1 == b_1based).unwrap_or(0);
            (&self.tiles[at * self.per_plane..(at + 1) * self.per_plane], 0)
        } else {
            (&self.tiles[..], usize::from(b_1based - 1))
        };
        blocks.iter().map(|opt| opt.as_ref().and_then(|t| t.bands.get(in_decoded))).collect()
    }

    /// The blocks read as the algorithm's one band.
    pub(super) fn refs(&self, band_1based: u16) -> Vec<Option<&cogzilla_codec::DecodedBand>> {
        match &self.math {
            Some(blocks) => blocks.iter().map(Option::as_ref).collect(),
            None => self.band(band_1based),
        }
    }

    pub(super) fn compute_math(&mut self, cog: &OpenedCog, prog: &ExprProgram, unscale: bool) {
        if self.math.is_some() {
            return;
        }
        let refs: Vec<_> = prog.used_bands.iter().map(|&b| self.band(b)).collect();
        let inputs: Vec<_> = prog
            .used_bands
            .iter()
            .zip(&refs)
            .map(|(&b, r)| (&r[..], None, unscale.then(|| band_scale_offset(cog, b))))
            .collect();
        let blocks = block_in_place_if_multithread(true, || cogzilla_kernel::band_math_blocks(prog, &inputs));
        self.math = Some(blocks);
    }
}

pub(super) fn band_scale_offset(cog: &OpenedCog, b_1based: u16) -> (f32, f32) {
    let b = usize::from(b_1based.saturating_sub(1));
    (cog.index.scales.get(b).copied().unwrap_or(1.0), cog.index.offsets.get(b).copied().unwrap_or(0.0))
}

/// Parameters for reading terrain or band-math blocks for a tile range.
pub(super) struct TerrainBlockRead<'a> {
    pub(super) tile_range: (u32, u32, u32, u32),
    pub(super) band_1based: u16,
    pub(super) math: Option<&'a ExprProgram>,
    pub(super) unscale: bool,
    pub(super) defer_math: bool,
}

impl<S: CogBlockStore> TilerContext<S> {
    pub(super) async fn read_terrain_blocks(
        &self,
        cog: &OpenedCog,
        ifd_idx: usize,
        req: TerrainBlockRead<'_>,
    ) -> Result<TerrainBlocks, TilerError> {
        let (tx0, tx1, ty0, ty1) = req.tile_range;
        let ifd = &cog.index.ifds[ifd_idx];
        // The bands read: the one asked for, or those of the band math over them.
        let wanted: Vec<u16> = req
            .math
            .map_or_else(|| vec![req.band_1based], |prog| prog.used_bands.clone());
        for &b in &wanted {
            if b == 0 || b > ifd.samples_per_pixel {
                return Err(TilerError::BadRequest(format!(
                    "band {} out of range (dataset has {} bands)",
                    b, ifd.samples_per_pixel
                )));
            }
        }
        // A chunky raster's blocks hold every band; a planar one's, one band each.
        let planar = matches!(ifd.planar_config, PlanarConfig::Planar);
        let planes: Vec<u16> = if planar { wanted.iter().map(|b| b - 1).collect() } else { vec![wanted[0] - 1] };
        let per_plane = ((tx1 - tx0 + 1) * (ty1 - ty0 + 1)) as usize;
        let mut indices = Vec::with_capacity(per_plane * planes.len());
        for &plane in &planes {
            for ty in ty0..=ty1 {
                for tx in tx0..=tx1 {
                    indices.push(Some(ifd.tile_index(tx, ty, plane) as u32));
                }
            }
        }
        let tiles = self.get_blocks(cog, ifd_idx, &indices).await?;
        let mut read = TerrainBlocks { tiles, planar, planes, per_plane, math: None };
        if let Some(prog) = req.math
            && !req.defer_math
        {
            read.compute_math(cog, prog, req.unscale);
        }
        Ok(read)
    }
}

fn unsupported_tile_size_err(other: u32) -> TilerError {
    #[cfg(not(target_arch = "wasm32"))]
    let expected = "256 or 512";
    #[cfg(target_arch = "wasm32")]
    let expected = "256";
    TilerError::BadRequest(format!("unsupported tile_size={other}, expected {expected}"))
}

impl<S: CogBlockStore> TilerContext<S> {
    /// Render a single XYZ tile for an already-opened COG with optional RPC/DEM orthorectification.
    pub async fn render_tile_with_ortho(
        &self,
        cog: &OpenedCog,
        req: &TileRequest,
        ortho: &crate::ortho::OrthoOptions,
    ) -> Result<Bytes, TilerError> {
        let style = RenderStyle::from(&req.bands);
        let dispatch = TileDispatch {
            tile: req.tile,
            tile_size: req.tile_size,
            style: &style,
            resample: req.resample,
            format: req.format,
            unscale: req.unscale,
        };
        Ok(self.render_tile_style_with_ortho_and_path(cog, dispatch, ortho).await?.0)
    }

    /// Render a single XYZ tile directly from [`TileDispatch`] and report the exact [`crate::plan::RenderPath`] executed.
    pub(crate) async fn render_tile_style_with_ortho_and_path(
        &self,
        cog: &OpenedCog,
        req: TileDispatch<'_>,
        ortho: &crate::ortho::OrthoOptions,
    ) -> Result<(Bytes, crate::plan::RenderPath), TilerError> {
        let (bytes, receipt) = self
            .render_tile_style_with_ortho_and_receipt(cog, req, ortho)
            .await?;
        Ok((bytes, receipt.to_render_path()))
    }

    /// Render a single XYZ tile directly from [`TileDispatch`] and mint an honest
    /// [`crate::dispatch::ExecutionReceipt`].
    pub(crate) async fn render_tile_style_with_ortho_and_receipt(
        &self,
        cog: &OpenedCog,
        req: TileDispatch<'_>,
        ortho: &crate::ortho::OrthoOptions,
    ) -> Result<(Bytes, crate::dispatch::ExecutionReceipt), TilerError> {
        use crate::dispatch::{ExecutionReceipt, GpuDecision};
        self.stats.tiles_served.fetch_add(1, Ordering::Relaxed);
        if matches!(req.format, OutputFormat::RawF64 | OutputFormat::NpyF64)
            && !req.unscale
            && crate::output::select::supports_exact_f64_resample(req.resample)
            && cog.index.full_res().sample_type.needs_f64()
        {
            let bands_1based: Option<Vec<u16>> = match req.style {
                RenderStyle::SingleBand { band_1based, .. } => Some(vec![*band_1based]),
                RenderStyle::Rgb { bands_1based, .. } => Some(bands_1based.to_vec()),
                RenderStyle::MultiBand { bands_1based } => Some(bands_1based.clone()),
                _ => None,
            };
            if let Some(b1) = bands_1based {
                let kind = cog.index.full_res().sample_type;
                let (minx, miny, maxx, maxy) = cogzilla_proj::tile_bounds_3857(req.tile);
                let bytes = Box::pin(crate::exact_f64::render_exact_f64_array_with_ortho(
                    self,
                    cog,
                    &crate::exact_f64::ExactF64RenderRequest {
                        bbox: [minx, miny, maxx, maxy],
                        dst_crs: &CrsModel::Epsg3857,
                        native_preview: false,
                        width: req.tile_size,
                        height: req.tile_size,
                        poly_mask: None,
                        bands_1based: &b1,
                        resample: req.resample,
                        nodata_override: None,
                        unscale: req.unscale,
                        out_kind: kind,
                        return_mask: true,
                        as_raw_f64: matches!(req.format, OutputFormat::RawF64),
                        allow_empty: true,
                        ortho,
                    },
                ))
                .await?;
                return Ok((bytes, ExecutionReceipt::fused_cpu(GpuDecision::NotAttempted)));
            }
        }
        let has_alpha_channel = {
            let full = cog.index.full_res();
            cogzilla_codec::alpha_channel_index(full.samples_per_pixel as usize, &full.extra_samples)
                .is_some()
        };
        if req.format == OutputFormat::Npy {
            let mut raw_req = req;
            raw_req.format = OutputFormat::RawF32;
            let (raw, receipt) = match raw_req.tile_size {
                256 => Box::pin(self.render_tile_sized_with_ortho_receipt::<256>(cog, raw_req, ortho)).await?,
                #[cfg(not(target_arch = "wasm32"))]
                512 => Box::pin(self.render_tile_sized_with_ortho_receipt::<512>(cog, raw_req, ortho)).await?,
                other => return Err(unsupported_tile_size_err(other)),
            };
            let continuous_alpha = if has_alpha_channel {
                let sample = match req.tile_size {
                    256 => Box::pin(self.sample_continuous_alpha_tile_with_ortho::<256>(cog, req.tile, req.resample, ortho)).await?,
                    #[cfg(not(target_arch = "wasm32"))]
                    512 => Box::pin(self.sample_continuous_alpha_tile_with_ortho::<512>(cog, req.tile, req.resample, ortho)).await?,
                    _ => AlphaTileSample::NoIntermediateAlpha,
                };
                match sample {
                    AlphaTileSample::Continuous(alpha) => Some(alpha),
                    AlphaTileSample::OutOfBounds | AlphaTileSample::NoIntermediateAlpha => None,
                }
            } else {
                None
            };
            let nb = req.style.output_bands();
            return Ok((
                cogzilla_kernel::wrap_raw_f32_as_npy_with_alpha_mask(
                    raw,
                    nb,
                    req.tile_size,
                    req.tile_size,
                    continuous_alpha.as_deref(),
                    true,
                ),
                receipt,
            ));
        }
        if has_alpha_channel
            && matches!(
                req.format,
                OutputFormat::Png | OutputFormat::Webp { .. } | OutputFormat::RawRgba
            )
        {
            let alpha_sample = match req.tile_size {
                256 => Box::pin(self.sample_continuous_alpha_tile_with_ortho::<256>(cog, req.tile, req.resample, ortho)).await?,
                #[cfg(not(target_arch = "wasm32"))]
                512 => Box::pin(self.sample_continuous_alpha_tile_with_ortho::<512>(cog, req.tile, req.resample, ortho)).await?,
                other => return Err(unsupported_tile_size_err(other)),
            };
            match alpha_sample {
                AlphaTileSample::OutOfBounds => {
                    self.stats
                        .empty_short_circuits
                        .fetch_add(1, Ordering::Relaxed);
                    return Ok((
                        crate::encode::empty_tile_for_style(req.tile_size, req.format, req.style),
                        ExecutionReceipt::synthesized_empty(),
                    ));
                }
                AlphaTileSample::Continuous(alpha) => {
                    let mut rgba_req = req;
                    rgba_req.format = OutputFormat::RawRgba;
                    let (raw, receipt) = match rgba_req.tile_size {
                        256 => Box::pin(self.render_tile_sized_with_ortho_receipt::<256>(cog, rgba_req, ortho)).await?,
                        #[cfg(not(target_arch = "wasm32"))]
                        512 => Box::pin(self.render_tile_sized_with_ortho_receipt::<512>(cog, rgba_req, ortho)).await?,
                        _ => unreachable!(),
                    };
                    let mut rgba = raw.to_vec();
                    cogzilla_kernel::apply_continuous_alpha_to_rgba(&mut rgba, &alpha);
                    let dim = req.tile_size as usize;
                    return Ok((
                        crate::encode::encode_rgba_output(
                            dim,
                            dim,
                            &rgba,
                            req.format,
                            true,
                        ),
                        receipt,
                    ));
                }
                AlphaTileSample::NoIntermediateAlpha => {}
            }
        }
        match req.tile_size {
            256 => Box::pin(self.render_tile_sized_with_ortho_receipt::<256>(cog, req, ortho)).await,
            #[cfg(not(target_arch = "wasm32"))]
            512 => Box::pin(self.render_tile_sized_with_ortho_receipt::<512>(cog, req, ortho)).await,
            other => Err(unsupported_tile_size_err(other)),
        }
    }

    pub(crate) async fn build_tile_plan_with_ortho<const N: usize>(
        &self,
        cog: &OpenedCog,
        tile: cogzilla_proj::TileCoord,
        ortho: &crate::ortho::OrthoOptions,
    ) -> Result<Option<(Arc<CrsModel>, usize, CoordPlan<N>)>, TilerError> {
        let crs = self.get_or_build_crs_arc(cog)?;
        if let Some(resolved_rpc) = crate::ortho::resolve_cog_rpc(cog, ortho)? {
            let (target_rx, target_ry) = CrsModel::Geographic.target_resolution_for_tile(tile, N as u32);
            let ifd_idx =
                crate::ortho::select_rpc_ifd(&cog.index, &resolved_rpc.model, target_rx, target_ry);
            let full = cog.index.full_res();
            let ifd = &cog.index.ifds[ifd_idx];
            let scale_x = (full.width as f64) / (ifd.width.max(1) as f64);
            let scale_y = (full.height as f64) / (ifd.height.max(1) as f64);
            let rpc_spec = RpcPlanSpec {
                rpc_height: resolved_rpc.base_height,
                scale_x,
                scale_y,
                ifd_w: ifd.width,
                ifd_h: ifd.height,
            };
            let plan = if let Some(ref dem_url) = ortho.dem_url {
                let (mx0, my0, mx1, my1) = tile_bounds_3857(tile);
                let (w, s) = cogzilla_proj::mercator_to_lonlat_deg(mx0, my0);
                let (e, n) = cogzilla_proj::mercator_to_lonlat_deg(mx1, my1);
                let dem = crate::ortho::prefetch_dem_for_wgs84_bounds(
                    self,
                    dem_url,
                    [w, s, e, n],
                    (target_rx, target_ry),
                    ortho.rpc_height_offset,
                )
                .await?;
                CoordPlan::<N>::build_rpc(&resolved_rpc.model, Some(&dem), rpc_spec, tile)
            } else {
                CoordPlan::<N>::build_rpc(&resolved_rpc.model, None, rpc_spec, tile)
            };
            return Ok(plan.map(|p| (crs, ifd_idx, p)));
        }
        let (target_rx, target_ry) = crs.target_resolution_for_tile(tile, N as u32);
        let ifd_idx = cog.index.select_ifd(target_rx, target_ry);
        let ifd = &cog.index.ifds[ifd_idx];
        let plan = CoordPlan::<N>::build(
            &crs,
            &ifd.crs_to_pixel,
            ifd.gcp_poly.as_deref(),
            ifd.width,
            ifd.height,
            tile,
        );
        Ok(plan.map(|p| (crs, ifd_idx, p)))
    }

    /// Resample an RGBA / Gray+Alpha COG's `ExtraSamples` alpha band onto the tile's
    /// `CoordPlan` when any intersecting block contains intermediate translucency values
    /// (`0 < alpha < full_opaque`). Returns `NoIntermediateAlpha` in O(blocks) for opaque or
    /// binary `0/255` alpha tiles so they stay on the fast path, and `OutOfBounds` when the
    /// tile does not intersect the COG so callers can skip rebuilding `CoordPlan`.
    async fn sample_continuous_alpha_tile_with_ortho<const N: usize>(
        &self,
        cog: &OpenedCog,
        tile: cogzilla_proj::TileCoord,
        resample: ResampleMode,
        ortho: &crate::ortho::OrthoOptions,
    ) -> Result<AlphaTileSample, TilerError> {
        let (ifd_idx, plan, alpha_idx) = if crate::ortho::resolve_cog_rpc(cog, ortho)?.is_some() {
            let Some((_crs, ifd_idx, plan)) =
                self.build_tile_plan_with_ortho::<N>(cog, tile, ortho).await?
            else {
                return Ok(AlphaTileSample::OutOfBounds);
            };
            let ifd = &cog.index.ifds[ifd_idx];
            let Some(alpha_idx) =
                cogzilla_codec::alpha_channel_index(ifd.samples_per_pixel as usize, &ifd.extra_samples)
            else {
                return Ok(AlphaTileSample::NoIntermediateAlpha);
            };
            (ifd_idx, plan, alpha_idx)
        } else {
            let crs = self.get_or_build_crs_arc(cog)?;
            let (target_rx, target_ry) = crs.target_resolution_for_tile(tile, N as u32);
            let ifd_idx = cog.index.select_ifd(target_rx, target_ry);
            let ifd = &cog.index.ifds[ifd_idx];
            let Some(alpha_idx) =
                cogzilla_codec::alpha_channel_index(ifd.samples_per_pixel as usize, &ifd.extra_samples)
            else {
                return Ok(AlphaTileSample::NoIntermediateAlpha);
            };
            let Some(plan) = CoordPlan::<N>::build(
                &crs,
                &ifd.crs_to_pixel,
                ifd.gcp_poly.as_deref(),
                ifd.width,
                ifd.height,
                tile,
            ) else {
                return Ok(AlphaTileSample::OutOfBounds);
            };
            (ifd_idx, plan, alpha_idx)
        };
        let ifd = &cog.index.ifds[ifd_idx];
        let (tx0, tx1, ty0, ty1) = tile_fetch_range_for_plan(&plan, resample, 0, ifd);
        let grid_w = tx1 - tx0 + 1;
        let grid_h = ty1 - ty0 + 1;
        let fetch_band = match ifd.planar_config {
            PlanarConfig::Chunky => 0u16,
            PlanarConfig::Planar => alpha_idx as u16,
        };
        let mut indices = Vec::with_capacity((grid_w * grid_h) as usize);
        for ty in ty0..=ty1 {
            for tx in tx0..=tx1 {
                indices.push(Some(ifd.tile_index(tx, ty, fetch_band) as u32));
            }
        }
        let tiles = if let Some(cached) = self.try_get_blocks_sync(cog, ifd_idx, &indices)? {
            cached
        } else {
            self.get_blocks(cog, ifd_idx, &indices).await?
        };
        let band_in_decoded = match ifd.planar_config {
            PlanarConfig::Chunky => alpha_idx,
            PlanarConfig::Planar => 0,
        };
        let block_refs: Vec<Option<&cogzilla_codec::DecodedBand>> = tiles
            .iter()
            .map(|opt| opt.as_ref().and_then(|t| t.bands.get(band_in_decoded)))
            .collect();
        let full_opaque = cogzilla_kernel::alpha_full_opaque(ifd.sample_type);
        let alpha_src = BandSource::new(
            ifd.width,
            ifd.height,
            ifd.tile_width,
            ifd.tile_height,
            tx0,
            ty0,
            grid_w,
            grid_h,
            &block_refs,
        )
        .with_scale_offset(255.0 / full_opaque, 0.0);
        if !cogzilla_kernel::has_intermediate_alpha(&alpha_src, full_opaque) {
            return Ok(AlphaTileSample::NoIntermediateAlpha);
        }
        let style = SingleBandStyle {
            rescale_min: 0.0,
            rescale_max: 255.0,
            colormap: ColormapName::Grayscale,
            resample,
            format: OutputFormat::RawF32,
        };
        let raw = render_single_band::<N>(&plan, &alpha_src, &style);
        let mut alpha = Vec::with_capacity(N * N);
        for chunk in raw.chunks_exact(4) {
            alpha.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(AlphaTileSample::Continuous(alpha))
    }

    /// Render a batch of XYZ tiles for a single COG (e.g. a map viewport burst or pyramid
    /// cache-warming pass).
    ///
    /// When built with `--features gpu` and a hardware GPU is active, eligible single-band
    /// separable tiles that share the same `(ifd_idx, band, tile-block neighborhood, style)` are
    /// fused into a single 3D GPU micro-batch (`GpuTileBatcher`), amortizing the Metal/Vulkan
    /// dispatch floor across all `K` tiles. Any remaining tiles fall back transparently to
    /// [`Self::render_tile_with_ortho`].
    pub async fn render_tiles_batch(
        &self,
        cog: &OpenedCog,
        reqs: &[TileRequest],
    ) -> Vec<Result<Bytes, TilerError>> {
        if reqs.is_empty() {
            return Vec::new();
        }
        let mut results: Vec<Option<Result<Bytes, TilerError>>> =
            (0..reqs.len()).map(|_| None).collect();

        if reqs.len() >= 2
            && cog.index.has_geo_transform
            && let Some(ref gpu) = self.gpu
            && let Ok(crs) = self.get_or_build_crs_arc(cog)
        {
            #[derive(Hash, PartialEq, Eq)]
            struct BatchKey {
                ifd_idx: usize,
                band0: u16,
                tx0: u32,
                ty0: u32,
                grid_w: u32,
                grid_h: u32,
                tile_size: u32,
                resample: u8,
                rmin_bits: u32,
                rmax_bits: u32,
                colormap: String,
                format_tag: u8,
                format_q: u32,
            }
            struct BatchItem {
                req_idx: usize,
                u: Vec<f32>,
                v: Vec<f32>,
            }
            let mut groups: std::collections::HashMap<BatchKey, (SingleBandStyle, Vec<BatchItem>)> =
                std::collections::HashMap::new();

            for (idx, req) in reqs.iter().enumerate() {
                if req.unscale {
                    continue;
                }
                let BandRequest::Single {
                    band_1based,
                    rescale,
                    colormap,
                } = req.bands
                else {
                    continue;
                };
                if req.tile_size != 256 && req.tile_size != 512 {
                    continue;
                }
                let (format_tag, format_q) = match req.format {
                    OutputFormat::Png => (0u8, 0u32),
                    OutputFormat::RawRgba => (1u8, 0u32),
                    OutputFormat::Webp { quality } => {
                        (2u8, quality.map(f32::to_bits).unwrap_or(0))
                    }
                    OutputFormat::Jpeg { quality } => (3u8, quality as u32),
                    _ => continue,
                };
                let (target_rx, target_ry) = crs.target_resolution_for_tile(req.tile, req.tile_size);
                let ifd_idx = cog.index.select_ifd(target_rx, target_ry);
                let ifd = &cog.index.ifds[ifd_idx];
                if cogzilla_codec::alpha_channel_index(
                    ifd.samples_per_pixel as usize,
                    &ifd.extra_samples,
                )
                .is_some()
                {
                    continue;
                }
                let band0 = band_1based.saturating_sub(1);
                if band0 >= ifd.samples_per_pixel {
                    continue;
                }
                let pad = match req.resample {
                    ResampleMode::Nearest => 0i64,
                    ResampleMode::Bilinear => 1i64,
                    ResampleMode::Cubic => 2i64,
                    _ => 3i64,
                };
                type SeparableUvBounds = (Vec<f32>, Vec<f32>, f32, f32, f32, f32);
                let uv_bounds: Option<SeparableUvBounds> =
                    if req.tile_size == 256 {
                        CoordPlan::<256>::build(
                            &crs,
                            &ifd.crs_to_pixel,
                            ifd.gcp_poly.as_deref(),
                            ifd.width,
                            ifd.height,
                            req.tile,
                        )
                        .and_then(|p| match p {
                            CoordPlan::Separable1D { u, v, .. } => {
                                let (mut u0, mut u1) = (f32::INFINITY, f32::NEG_INFINITY);
                                let (mut v0, mut v1) = (f32::INFINITY, f32::NEG_INFINITY);
                                for &x in u.iter() {
                                    u0 = u0.min(x);
                                    u1 = u1.max(x);
                                }
                                for &y in v.iter() {
                                    v0 = v0.min(y);
                                    v1 = v1.max(y);
                                }
                                Some((u.to_vec(), v.to_vec(), u0, u1, v0, v1))
                            }
                            _ => None,
                        })
                    } else {
                        #[cfg(target_arch = "wasm32")]
                        {
                            None
                        }
                        #[cfg(not(target_arch = "wasm32"))]
                        CoordPlan::<512>::build(
                            &crs,
                            &ifd.crs_to_pixel,
                            ifd.gcp_poly.as_deref(),
                            ifd.width,
                            ifd.height,
                            req.tile,
                        )
                        .and_then(|p| match p {
                            CoordPlan::Separable1D { u, v, .. } => {
                                let (mut u0, mut u1) = (f32::INFINITY, f32::NEG_INFINITY);
                                let (mut v0, mut v1) = (f32::INFINITY, f32::NEG_INFINITY);
                                for &x in u.iter() {
                                    u0 = u0.min(x);
                                    u1 = u1.max(x);
                                }
                                for &y in v.iter() {
                                    v0 = v0.min(y);
                                    v1 = v1.max(y);
                                }
                                Some((u.to_vec(), v.to_vec(), u0, u1, v0, v1))
                            }
                            _ => None,
                        })
                    };
                let Some((u_vec, v_vec, min_u, max_u, min_v, max_v)) = uv_bounds else {
                    continue;
                };
                if !min_u.is_finite() || !min_v.is_finite() {
                    continue;
                }
                let px0 = (min_u.floor() as i64 - pad).clamp(0, ifd.width.saturating_sub(1) as i64) as u32;
                let py0 = (min_v.floor() as i64 - pad).clamp(0, ifd.height.saturating_sub(1) as i64) as u32;
                let px1 = (max_u.ceil() as i64 + pad).clamp(0, ifd.width.saturating_sub(1) as i64) as u32;
                let py1 = (max_v.ceil() as i64 + pad).clamp(0, ifd.height.saturating_sub(1) as i64) as u32;
                let tx0 = px0 / ifd.tile_width;
                let ty0 = py0 / ifd.tile_height;
                let tx1 = (px1 / ifd.tile_width).min(ifd.tiles_across.saturating_sub(1));
                let ty1 = (py1 / ifd.tile_height).min(ifd.tiles_down.saturating_sub(1));
                let grid_w = tx1 - tx0 + 1;
                let grid_h = ty1 - ty0 + 1;

                let eff_rescale = crate::output::select::apply_miniswhite_visual_rescale(
                    cog,
                    rescale,
                    colormap,
                    req.format,
                    false,
                );
                let key = BatchKey {
                    ifd_idx,
                    band0,
                    tx0,
                    ty0,
                    grid_w,
                    grid_h,
                    tile_size: req.tile_size,
                    resample: req.resample as u8,
                    rmin_bits: eff_rescale.0.to_bits(),
                    rmax_bits: eff_rescale.1.to_bits(),
                    colormap: format!("{colormap:?}"),
                    format_tag,
                    format_q,
                };
                let style = SingleBandStyle {
                    rescale_min: eff_rescale.0,
                    rescale_max: eff_rescale.1,
                    colormap,
                    resample: req.resample,
                    format: req.format,
                };
                groups
                    .entry(key)
                    .or_insert_with(|| (style, Vec::new()))
                    .1
                    .push(BatchItem {
                        req_idx: idx,
                        u: u_vec,
                        v: v_vec,
                    });
            }

            for (key, (style, items)) in groups {
                if items.len() < 2 {
                    continue;
                }
                let ifd = &cog.index.ifds[key.ifd_idx];
                let mut indices = Vec::with_capacity((key.grid_w * key.grid_h) as usize);
                for ty in key.ty0..key.ty0 + key.grid_h {
                    for tx in key.tx0..key.tx0 + key.grid_w {
                        indices.push(Some(ifd.tile_index(tx, ty, key.band0) as u32));
                    }
                }
                let Ok(tiles) = self.get_blocks(cog, key.ifd_idx, &indices).await else {
                    continue;
                };
                let band_in_decoded = match ifd.planar_config {
                    PlanarConfig::Chunky => key.band0 as usize,
                    PlanarConfig::Planar => 0,
                };
                let block_refs: Vec<Option<&cogzilla_codec::DecodedBand>> = tiles
                    .iter()
                    .map(|opt| opt.as_ref().and_then(|t| t.bands.get(band_in_decoded)))
                    .collect();
                let src = BandSource::new(
                    ifd.width,
                    ifd.height,
                    ifd.tile_width,
                    ifd.tile_height,
                    key.tx0,
                    key.ty0,
                    key.grid_w,
                    key.grid_h,
                    &block_refs,
                );
                let uvs: Vec<(&[f32], &[f32])> = items
                    .iter()
                    .map(|it| (it.u.as_slice(), it.v.as_slice()))
                    .collect();
                if let Some(batch_out) = gpu.try_render_single_band_batch(
                    crate::gpu_types::CogBandSourceId {
                        cog_id: cog.id,
                        ifd_idx: key.ifd_idx,
                        band0: key.band0,
                    },
                    key.tile_size as usize,
                    &uvs,
                    &src,
                    &style,
                ) {
                    self.stats
                        .tiles_served
                        .fetch_add(items.len() as u64, Ordering::Relaxed);
                    self.stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                    for (item, bytes) in items.into_iter().zip(batch_out) {
                        results[item.req_idx] = Some(Ok(bytes));
                    }
                }
            }
        }

        let mut final_out = Vec::with_capacity(reqs.len());
        for (slot, req) in results.into_iter().zip(reqs.iter()) {
            match slot {
                Some(res) => final_out.push(res),
                None => final_out.push(
                    self.render_tile_with_ortho(cog, req, &crate::ortho::OrthoOptions::default())
                        .await,
                ),
            }
        }
        final_out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use cogzilla_codec::{DecodedBand, DecodedTile};
    use cogzilla_io::MemoryByteStore;
    use cogzilla_proj::TileCoord;
    use cogzilla_raster::{Affine2D, AlignedF32Slab, BandData, BlockStats, SampleType};
    use cogzilla_tiff::{
        BlockLayout, ByteOrder, CogIndex, Compression, GeoKeys, IfdMeta, Predictor,
    };

    fn make_const_band(w: u32, h: u32, val: f32) -> DecodedBand {
        DecodedBand {
            data: BandData::F32(AlignedF32Slab::filled((w * h) as usize, val)),
            width: w,
            height: h,
            stats: BlockStats {
                all_nodata: false,
                no_nodata: true,
                min: val,
                max: val,
            },
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn make_uncompressed_cog(
        uri: &str,
        tile: TileCoord,
        samples_per_pixel: u16,
        planar_config: PlanarConfig,
        extra_samples: Vec<u16>,
        tile_offsets: Vec<u64>,
        tile_byte_counts: Vec<u32>,
        scales: Vec<f32>,
        offsets: Vec<f32>,
    ) -> OpenedCog {
        let (min_x, min_y, max_x, max_y) = tile_bounds_3857(tile);
        let tile_size = 256u32;
        let res_x = (max_x - min_x) / tile_size as f64;
        let res_y = (max_y - min_y) / tile_size as f64;
        let pixel_to_crs = Affine2D {
            a: res_x,
            b: 0.0,
            c: min_x,
            d: 0.0,
            e: -res_y,
            f: max_y,
        };
        let crs_to_pixel = pixel_to_crs.invert().expect("invertible affine");
        let ifd = IfdMeta {
            width: tile_size,
            height: tile_size,
            tile_width: tile_size,
            tile_height: tile_size,
            tiles_across: 1,
            tiles_down: 1,
            sample_type: SampleType::Uint8,
            samples_per_pixel,
            planar_config,
            compression: Compression::None,
            predictor: Predictor::None,
            photometric: if samples_per_pixel >= 3 { 2 } else { 1 },
            extra_samples: extra_samples.clone(),
            jpeg_tables: None,
            mask_ifd: None,
            is_stripped: false,
            layout: BlockLayout {
                tile_width: tile_size,
                tile_height: tile_size,
                sample_type: SampleType::Uint8,
                samples_per_pixel,
                planar_config,
                compression: Compression::None,
                predictor: Predictor::None,
                byte_order: ByteOrder::Little,
                photometric: if samples_per_pixel >= 3 { 2 } else { 1 },
                extra_samples,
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
        let n_bands = samples_per_pixel as usize;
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
                model_type: Some(1),
                projected_cs_type: Some(3857),
                ..GeoKeys::default()
            },
            nodata: None,
            nodata_f64: None,
            nodata_i64: None,
            nodata_u64: None,
            nodata_raw: None,
            scales: scales.clone(),
            offsets: offsets.clone(),
            scales_f64: scales.iter().map(|&v| f64::from(v)).collect(),
            offsets_f64: offsets.iter().map(|&v| f64::from(v)).collect(),
            band_metadata: vec![Vec::new(); n_bands],
            band_descriptions: vec![String::new(); n_bands],
            color_map: None,
            ifds: vec![ifd].into(),
        };
        OpenedCog::from_index(101, uri, index)
    }

    #[test]
    fn band_scale_offset_handles_valid_zero_and_out_of_range_bands() {
        let tile = TileCoord { z: 4, x: 5, y: 6 };
        let cog = make_uncompressed_cog(
            "mem://scales.tif",
            tile,
            2,
            PlanarConfig::Chunky,
            Vec::new(),
            vec![0],
            vec![0],
            vec![0.5, 2.5],
            vec![10.0, -4.0],
        );

        assert_eq!(band_scale_offset(&cog, 1), (0.5, 10.0));
        assert_eq!(band_scale_offset(&cog, 2), (2.5, -4.0));
        // Band 0 saturates to index 0
        assert_eq!(band_scale_offset(&cog, 0), (0.5, 10.0));
        // Out-of-range band falls back to identity (1.0, 0.0)
        assert_eq!(band_scale_offset(&cog, 3), (1.0, 0.0));
        assert_eq!(band_scale_offset(&cog, 99), (1.0, 0.0));
    }

    #[test]
    fn terrain_blocks_chunky_planar_and_compute_math_with_and_without_unscale() {
        let tile = TileCoord { z: 4, x: 5, y: 6 };
        let cog = make_uncompressed_cog(
            "mem://math.tif",
            tile,
            2,
            PlanarConfig::Chunky,
            Vec::new(),
            vec![0],
            vec![0],
            vec![2.0, 0.5],
            vec![1.0, 10.0],
        );

        // Chunky layout with one present tile and one sparse (None) tile
        let t0 = Arc::new(DecodedTile {
            bands: vec![make_const_band(2, 2, 3.0), make_const_band(2, 2, 4.0)],
        });
        let mut chunky = TerrainBlocks {
            tiles: vec![Some(t0), None],
            planar: false,
            planes: vec![0],
            per_plane: 2,
            math: None,
        };
        let b1 = chunky.band(1);
        assert_eq!(b1.len(), 2);
        assert_eq!(b1[0].unwrap().data.get_f32(0), 3.0);
        assert!(b1[1].is_none());
        assert_eq!(chunky.refs(2)[0].unwrap().data.get_f32(0), 4.0);

        // Compute math without unscale: b1 + b2 * 2 = 3 + 4 * 2 = 11
        let prog = ExprProgram::compile("b1 + b2 * 2").expect("valid expr");
        chunky.compute_math(&cog, &prog, false);
        let refs = chunky.refs(1);
        assert_eq!(refs.len(), 2);
        assert!((refs[0].unwrap().data.get_f32(0) - 11.0).abs() < 1e-5);
        assert!(refs[1].is_none());

        // Calling compute_math a second time is a no-op (keeps first computed result)
        let other_prog = ExprProgram::compile("b1 * 100").expect("valid expr");
        chunky.compute_math(&cog, &other_prog, false);
        assert!((chunky.refs(1)[0].unwrap().data.get_f32(0) - 11.0).abs() < 1e-5);

        // Planar layout with unscale = true:
        // b1_phys = 3*2 + 1 = 7, b2_phys = 4*0.5 + 10 = 12 => b1 + b2 * 2 = 31
        let p0 = Arc::new(DecodedTile {
            bands: vec![make_const_band(2, 2, 3.0)],
        });
        let p1 = Arc::new(DecodedTile {
            bands: vec![make_const_band(2, 2, 4.0)],
        });
        let mut planar = TerrainBlocks {
            tiles: vec![Some(p0), Some(p1)],
            planar: true,
            planes: vec![0, 1],
            per_plane: 1,
            math: None,
        };
        assert_eq!(planar.band(1)[0].unwrap().data.get_f32(0), 3.0);
        assert_eq!(planar.band(2)[0].unwrap().data.get_f32(0), 4.0);
        planar.compute_math(&cog, &prog, true);
        assert!((planar.refs(1)[0].unwrap().data.get_f32(0) - 31.0).abs() < 1e-5);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[tokio::test]
    async fn read_terrain_blocks_validates_band_bounds_and_reads_chunky_and_planar() {
        let tile = TileCoord { z: 4, x: 5, y: 6 };
        let px_count = 256 * 256;

        // Chunky 2-band uncompressed tile: band 1 = 10, band 2 = 20
        let mut chunky_bytes = Vec::with_capacity(px_count * 2);
        for _ in 0..px_count {
            chunky_bytes.push(10u8);
            chunky_bytes.push(20u8);
        }
        let store = MemoryByteStore::new();
        store.insert("mem://chunky.tif", chunky_bytes.clone());
        let cog = make_uncompressed_cog(
            "mem://chunky.tif",
            tile,
            2,
            PlanarConfig::Chunky,
            Vec::new(),
            vec![0],
            vec![chunky_bytes.len() as u32],
            vec![1.0, 1.0],
            vec![0.0, 0.0],
        );
        let ctx = TilerContext::new(store.clone(), 4 * 1024 * 1024);

        // Band 0 rejected
        let err_zero = ctx
            .read_terrain_blocks(
                &cog,
                0,
                TerrainBlockRead {
                    tile_range: (0, 0, 0, 0),
                    band_1based: 0,
                    math: None,
                    unscale: false,
                    defer_math: false,
                },
            )
            .await;
        assert!(matches!(err_zero, Err(TilerError::BadRequest(_))));

        // Band > samples_per_pixel rejected
        let err_oob = ctx
            .read_terrain_blocks(
                &cog,
                0,
                TerrainBlockRead {
                    tile_range: (0, 0, 0, 0),
                    band_1based: 3,
                    math: None,
                    unscale: false,
                    defer_math: false,
                },
            )
            .await;
        assert!(matches!(err_oob, Err(TilerError::BadRequest(_))));

        // Expression referencing out-of-range band rejected
        let bad_prog = ExprProgram::compile("b1 + b4").expect("valid expr");
        let err_expr = ctx
            .read_terrain_blocks(
                &cog,
                0,
                TerrainBlockRead {
                    tile_range: (0, 0, 0, 0),
                    band_1based: 1,
                    math: Some(&bad_prog),
                    unscale: false,
                    defer_math: false,
                },
            )
            .await;
        assert!(matches!(err_expr, Err(TilerError::BadRequest(_))));

        // Valid chunky read with defer_math = true leaves math=None until compute_math is called
        let prog = ExprProgram::compile("b1 + b2").expect("valid expr");
        let mut deferred = ctx
            .read_terrain_blocks(
                &cog,
                0,
                TerrainBlockRead {
                    tile_range: (0, 0, 0, 0),
                    band_1based: 1,
                    math: Some(&prog),
                    unscale: false,
                    defer_math: true,
                },
            )
            .await
            .expect("deferred read ok");
        assert!(deferred.math.is_none());
        assert_eq!(deferred.refs(1)[0].unwrap().data.get_f32(0), 10.0);
        deferred.compute_math(&cog, &prog, false);
        assert_eq!(deferred.refs(1)[0].unwrap().data.get_f32(0), 30.0);

        // Valid planar read with defer_math = false evaluates immediately
        let mut planar_bytes = vec![7u8; px_count];
        planar_bytes.extend(vec![13u8; px_count]);
        store.insert("mem://planar.tif", planar_bytes);
        let mut planar_cog = make_uncompressed_cog(
            "mem://planar.tif",
            tile,
            2,
            PlanarConfig::Planar,
            Vec::new(),
            vec![0, px_count as u64],
            vec![px_count as u32, px_count as u32],
            vec![1.0, 1.0],
            vec![0.0, 0.0],
        );
        planar_cog.id = 102;
        let eager = ctx
            .read_terrain_blocks(
                &planar_cog,
                0,
                TerrainBlockRead {
                    tile_range: (0, 0, 0, 0),
                    band_1based: 1,
                    math: Some(&prog),
                    unscale: false,
                    defer_math: false,
                },
            )
            .await
            .expect("planar eager read ok");
        assert!(eager.math.is_some());
        assert_eq!(eager.refs(1)[0].unwrap().data.get_f32(0), 20.0);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[tokio::test]
    async fn render_tile_rejects_unsupported_sizes_and_handles_rgba_alpha_and_batch() {
        let tile = TileCoord { z: 6, x: 10, y: 20 };
        let oob_tile = TileCoord { z: 6, x: 40, y: 40 };
        let px_count = 256 * 256;

        // RGBA COG with intermediate translucency (alpha = 128)
        let mut rgba_bytes = Vec::with_capacity(px_count * 4);
        for _ in 0..px_count {
            rgba_bytes.extend_from_slice(&[200, 100, 50, 128]);
        }
        let store = MemoryByteStore::new();
        store.insert("mem://rgba.tif", rgba_bytes.clone());
        let cog = make_uncompressed_cog(
            "mem://rgba.tif",
            tile,
            4,
            PlanarConfig::Chunky,
            vec![2], // unassociated alpha
            vec![0],
            vec![rgba_bytes.len() as u32],
            vec![1.0; 4],
            vec![0.0; 4],
        );
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let ortho = crate::ortho::OrthoOptions::default();

        // build_tile_plan_with_ortho: in-bounds returns Some, out-of-bounds returns None
        assert!(
            ctx.build_tile_plan_with_ortho::<256>(&cog, tile, &ortho)
                .await
                .unwrap()
                .is_some()
        );
        assert!(
            ctx.build_tile_plan_with_ortho::<256>(&cog, oob_tile, &ortho)
                .await
                .unwrap()
                .is_none()
        );

        // Unsupported tile_size rejected across RawRgba, Npy, and RawF32
        let style = RenderStyle::Rgb {
            bands_1based: [1, 2, 3],
            rescale_min: [0.0; 3],
            rescale_max: [255.0; 3],
        };
        for fmt in [OutputFormat::RawRgba, OutputFormat::Npy, OutputFormat::RawF32] {
            let bad_req = TileDispatch {
                tile,
                tile_size: 128,
                style: &style,
                resample: ResampleMode::Nearest,
                format: fmt,
                unscale: false,
            };
            let res = ctx
                .render_tile_style_with_ortho_and_path(&cog, bad_req, &ortho)
                .await;
            assert!(
                matches!(res, Err(TilerError::BadRequest(_))),
                "expected BadRequest for tile_size=128 with format {fmt:?}"
            );
        }

        // Out-of-bounds tile on RGBA COG short-circuits and increments empty_short_circuits
        let oob_req = TileDispatch {
            tile: oob_tile,
            tile_size: 256,
            style: &style,
            resample: ResampleMode::Nearest,
            format: OutputFormat::RawRgba,
            unscale: false,
        };
        let (empty_bytes, _) = ctx
            .render_tile_style_with_ortho_and_path(&cog, oob_req, &ortho)
            .await
            .expect("oob rgba ok");
        assert_eq!(empty_bytes.len(), px_count * 4);
        assert!(empty_bytes.iter().all(|&b| b == 0));
        assert_eq!(ctx.stats.empty_short_circuits.load(Ordering::Relaxed), 1);

        // In-bounds tile preserves continuous intermediate alpha (128) in RawRgba output
        let in_req = TileDispatch {
            tile,
            tile_size: 256,
            style: &style,
            resample: ResampleMode::Nearest,
            format: OutputFormat::RawRgba,
            unscale: false,
        };
        let (rgba_out, _) = ctx
            .render_tile_style_with_ortho_and_path(&cog, in_req, &ortho)
            .await
            .expect("in-bounds rgba ok");
        assert_eq!(rgba_out.len(), px_count * 4);
        assert_eq!(&rgba_out[0..4], &[200, 100, 50, 128]);

        // render_tiles_batch: empty slice returns empty vec; 2-tile batch returns ordered results
        assert!(ctx.render_tiles_batch(&cog, &[]).await.is_empty());
        let batch_reqs = vec![
            TileRequest {
                tile,
                tile_size: 256,
                bands: BandRequest::Rgb {
                    bands_1based: [1, 2, 3],
                    rescale_min: [0.0; 3],
                    rescale_max: [255.0; 3],
                },
                resample: ResampleMode::Nearest,
                format: OutputFormat::RawRgba,
                unscale: false,
            },
            TileRequest {
                tile: oob_tile,
                tile_size: 256,
                bands: BandRequest::Rgb {
                    bands_1based: [1, 2, 3],
                    rescale_min: [0.0; 3],
                    rescale_max: [255.0; 3],
                },
                resample: ResampleMode::Nearest,
                format: OutputFormat::RawRgba,
                unscale: false,
            },
        ];
        let batch_out = ctx.render_tiles_batch(&cog, &batch_reqs).await;
        assert_eq!(batch_out.len(), 2);
        assert_eq!(&batch_out[0].as_ref().unwrap()[0..4], &[200, 100, 50, 128]);
        assert_eq!(&batch_out[1].as_ref().unwrap()[0..4], &[0, 0, 0, 0]);
    }
}
