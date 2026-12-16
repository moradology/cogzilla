//! COG tile planning, terrain block reading, and batch tile dispatch on [`TilerContext`].

use std::sync::Arc;
use std::sync::atomic::Ordering;

use crate::shims::ExprProgram;
use bytes::Bytes;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::{BandSource, OutputFormat, ResampleMode, SingleBandStyle};
use cogzilla_proj::{CoordPlan, CrsModel, RpcPlanSpec, tile_bounds_3857};
use cogzilla_tiff::PlanarConfig;

use crate::block_store::CogBlockStore;
use crate::error::TilerError;

use crate::plan::RenderStyle;

use super::{
    TileDispatch, TileRequest, TilerContext, block_in_place_if_multithread,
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
    /// Straight RGB was sampled together with the alpha band on CPU.
    Weighted(Bytes),
}

/// Fetched COG blocks for a tile range before band-math evaluation.
pub(super) struct TerrainBlocks {
    tiles: Vec<Option<Arc<cogzilla_codec::DecodedTile>>>,
    planar: bool,
    planes: Vec<u16>,
    per_plane: usize,
}

impl TerrainBlocks {
    pub(super) fn band(&self, b_1based: u16) -> Vec<Option<&cogzilla_codec::DecodedBand>> {
        let (blocks, in_decoded) = if self.planar {
            let at = self
                .planes
                .iter()
                .position(|&p| p + 1 == b_1based)
                .unwrap_or(0);
            (
                &self.tiles[at * self.per_plane..(at + 1) * self.per_plane],
                0,
            )
        } else {
            (&self.tiles[..], usize::from(b_1based - 1))
        };
        blocks
            .iter()
            .map(|opt| opt.as_ref().and_then(|t| t.bands.get(in_decoded)))
            .collect()
    }

    /// Consume the fetched input blocks and evaluate `prog` block-by-block on the CPU.
    pub(super) fn eval_math(
        self,
        cog: &OpenedCog,
        prog: &ExprProgram,
        unscale: bool,
    ) -> Vec<Option<cogzilla_codec::DecodedBand>> {
        let refs: Vec<_> = prog.used_bands.iter().map(|&b| self.band(b)).collect();
        let inputs: Vec<_> = prog
            .used_bands
            .iter()
            .zip(&refs)
            .map(|(&b, r)| (&r[..], None, unscale.then(|| band_scale_offset(cog, b))))
            .collect();
        block_in_place_if_multithread(true, || crate::shims::band_math_blocks(prog, &inputs))
    }
}

pub(super) fn band_scale_offset(cog: &OpenedCog, b_1based: u16) -> (f64, f64) {
    let b = usize::from(b_1based.saturating_sub(1));
    (cog.index.band_scale_f64(b), cog.index.band_offset_f64(b))
}

impl<S: CogBlockStore> TilerContext<S> {
    pub(super) async fn read_terrain_blocks(
        &self,
        cog: &OpenedCog,
        ifd_idx: usize,
        tile_range: (u32, u32, u32, u32),
        bands: &[u16],
    ) -> Result<TerrainBlocks, TilerError> {
        let (tx0, tx1, ty0, ty1) = tile_range;
        let ifd = &cog.index.ifds[ifd_idx];
        for &b in bands {
            if b == 0 || b > ifd.samples_per_pixel {
                return Err(TilerError::band_out_of_range(
                    usize::from(b),
                    usize::from(ifd.samples_per_pixel),
                ));
            }
        }
        // A chunky raster's blocks hold every band; a planar one's, one band each.
        let planar = matches!(ifd.planar_config, PlanarConfig::Planar);
        let planes: Vec<u16> = if planar {
            bands.iter().map(|b| b - 1).collect()
        } else {
            bands.first().map(|&b| b - 1).into_iter().collect()
        };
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
        Ok(TerrainBlocks {
            tiles,
            planar,
            planes,
            per_plane,
        })
    }
}

fn unsupported_tile_size_err(other: u32) -> TilerError {
    #[cfg(not(target_arch = "wasm32"))]
    let expected = "256 or 512";
    #[cfg(target_arch = "wasm32")]
    let expected = "256";
    TilerError::BadRequest(format!(
        "unsupported tile_size={other}, expected {expected}"
    ))
}

impl<S: CogBlockStore> TilerContext<S> {
    /// Render a single XYZ tile for an already-opened COG with optional RPC/DEM orthorectification.
    pub async fn render_tile_with_ortho(
        &self,
        cog: &OpenedCog,
        req: &TileRequest,
        ortho: &crate::ortho::OrthoOptions,
    ) -> Result<Bytes, TilerError> {
        let dispatch = req.dispatch(&req.bands);
        Ok(self
            .render_tile_style_with_ortho_and_path(cog, dispatch, ortho)
            .await?
            .0)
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
        self.stats.tiles_served.fetch_add(1, Ordering::Relaxed);
        #[cfg(not(target_arch = "wasm32"))]
        {
            type TileStyleOut = Result<(Bytes, crate::dispatch::ExecutionReceipt), TilerError>;
            let fut: futures_util::future::BoxFuture<'_, TileStyleOut> = match req.tile_size {
                256 => Box::pin(self.render_tile_style_sized::<256>(cog, req, ortho)),
                512 => Box::pin(self.render_tile_style_sized::<512>(cog, req, ortho)),
                other => return Err(unsupported_tile_size_err(other)),
            };
            fut.await
        }
        #[cfg(target_arch = "wasm32")]
        match req.tile_size {
            256 => Box::pin(self.render_tile_style_sized::<256>(cog, req, ortho)).await,
            other => Err(unsupported_tile_size_err(other)),
        }
    }

    async fn render_tile_style_sized<const N: usize>(
        &self,
        cog: &OpenedCog,
        req: TileDispatch<'_>,
        ortho: &crate::ortho::OrthoOptions,
    ) -> Result<(Bytes, crate::dispatch::ExecutionReceipt), TilerError> {
        use crate::dispatch::{ExecutionReceipt, GpuDecision};
        let expr = req.style.pointwise_expression();
        if matches!(req.format, OutputFormat::RawF64 | OutputFormat::NpyF64)
            && (!req.unscale || expr.is_some())
            && crate::output::select::supports_exact_f64_resample(req.resample)
            && cog.index.full_res().sample_type.needs_f64()
            && let Some(b1) = req
                .style
                .direct_band_indices()
                .or_else(|| expr.map(|p| p.used_bands.as_slice()))
        {
            let kind = cog.index.full_res().sample_type;
            let [minx, miny, maxx, maxy] = cogzilla_proj::tile_bounds_3857(req.tile).to_array();
            let exact = crate::exact_f64::ExactF64RenderRequest {
                bbox: [minx, miny, maxx, maxy],
                dst_crs: &CrsModel::WEB_MERCATOR,
                native_preview: false,
                width: N as u32,
                height: N as u32,
                poly_mask: None,
                bands_1based: b1,
                resample: req.resample,
                nodata_override: None,
                unscale: req.unscale,
                out_kind: if expr.is_some() {
                    cogzilla_raster::SampleType::Float64
                } else {
                    kind
                },
                return_mask: true,
                as_raw_f64: matches!(req.format, OutputFormat::RawF64),
                allow_empty: true,
                ortho,
            };
            let samples = Box::pin(crate::exact_f64::sample_exact_array_with_expr(
                self, cog, &exact, expr,
            ))
            .await?;
            return Ok((
                samples.encode(&exact, Some(&cog.index), req.style.output_bands()),
                ExecutionReceipt::fused_cpu(GpuDecision::NotAttempted),
            ));
        }
        let has_alpha_channel = cog.index.full_res().alpha_channel().is_some();
        if req.format == OutputFormat::Npy {
            let mut raw_req = req;
            raw_req.format = OutputFormat::RawF32;
            let (raw, receipt) =
                Box::pin(self.render_tile_sized_with_ortho_receipt::<N>(cog, raw_req, ortho))
                    .await?;
            let continuous_alpha = if has_alpha_channel {
                let sample =
                    Box::pin(self.sample_continuous_alpha_tile_with_ortho::<N>(cog, req, ortho))
                        .await?;
                match sample {
                    AlphaTileSample::Continuous(alpha) => Some(alpha),
                    AlphaTileSample::Weighted(_) => unreachable!("Npy uses raw colors"),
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
                    N as u32,
                    N as u32,
                    continuous_alpha.as_deref(),
                    true,
                ),
                receipt,
            ));
        }
        if has_alpha_channel
            && (matches!(
                req.format,
                OutputFormat::Png
                    | OutputFormat::Webp { .. }
                    | OutputFormat::Avif { .. }
                    | OutputFormat::Jxl { .. }
                    | OutputFormat::RawRgba
            ) || (matches!(req.format, OutputFormat::Jpeg { .. })
                && super::straight_rgb_alpha(
                    cog.index.full_res(),
                    req.style,
                    req.resample,
                    req.format,
                )
                .is_some()))
        {
            let alpha_sample =
                Box::pin(self.sample_continuous_alpha_tile_with_ortho::<N>(cog, req, ortho))
                    .await?;
            match alpha_sample {
                AlphaTileSample::OutOfBounds => {
                    self.stats
                        .empty_short_circuits
                        .fetch_add(1, Ordering::Relaxed);
                    return Ok((
                        crate::encode::empty_tile_for_style(N as u32, req.format, req.style),
                        ExecutionReceipt::synthesized_empty(),
                    ));
                }
                AlphaTileSample::Weighted(bytes) => {
                    return Ok((
                        bytes,
                        ExecutionReceipt::fused_cpu(GpuDecision::NotAttempted),
                    ));
                }
                AlphaTileSample::Continuous(_)
                    if matches!(req.format, OutputFormat::Jpeg { .. }) => {}
                AlphaTileSample::Continuous(alpha) => {
                    let mut rgba_req = req;
                    rgba_req.format = OutputFormat::RawRgba;
                    let (raw, receipt) = Box::pin(
                        self.render_tile_sized_with_ortho_receipt::<N>(cog, rgba_req, ortho),
                    )
                    .await?;
                    let mut rgba = raw.to_vec();
                    cogzilla_kernel::apply_continuous_alpha_to_rgba(&mut rgba, &alpha);

                    return Ok((
                        crate::encode::encode_rgba_output(N, N, &rgba, req.format, true),
                        receipt,
                    ));
                }
                AlphaTileSample::NoIntermediateAlpha => {}
            }
        }
        Box::pin(self.render_tile_sized_with_ortho_receipt::<N>(cog, req, ortho)).await
    }

    pub(crate) async fn build_tile_plan_with_ortho<const N: usize>(
        &self,
        cog: &OpenedCog,
        tile: cogzilla_proj::TileCoord,
        ortho: &crate::ortho::OrthoOptions,
    ) -> Result<Option<(Arc<CrsModel>, usize, CoordPlan<N>)>, TilerError> {
        let crs = self.get_or_build_crs_arc(cog)?;
        if let Some(resolved_rpc) = crate::ortho::resolve_cog_rpc(cog, ortho)? {
            let (target_rx, target_ry) =
                cogzilla_proj::target_resolution_for_tile(&CrsModel::WGS84, tile, N as u32);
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
                let [mx0, my0, mx1, my1] = tile_bounds_3857(tile).to_array();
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
        let (target_rx, target_ry) =
            cogzilla_proj::target_resolution_for_tile(&crs, tile, N as u32);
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
        req: TileDispatch<'_>,
        ortho: &crate::ortho::OrthoOptions,
    ) -> Result<AlphaTileSample, TilerError> {
        let TileDispatch { tile, resample, .. } = req;
        let (ifd_idx, plan, alpha_idx) = if crate::ortho::resolve_cog_rpc(cog, ortho)?.is_some() {
            let Some((_crs, ifd_idx, plan)) = self
                .build_tile_plan_with_ortho::<N>(cog, tile, ortho)
                .await?
            else {
                return Ok(AlphaTileSample::OutOfBounds);
            };
            let ifd = &cog.index.ifds[ifd_idx];
            let Some((alpha_idx, _)) = ifd.alpha_channel() else {
                return Ok(AlphaTileSample::NoIntermediateAlpha);
            };
            (ifd_idx, plan, alpha_idx)
        } else {
            let crs = self.get_or_build_crs_arc(cog)?;
            let (target_rx, target_ry) =
                cogzilla_proj::target_resolution_for_tile(&crs, tile, N as u32);
            let ifd_idx = cog.index.select_ifd(target_rx, target_ry);
            let ifd = &cog.index.ifds[ifd_idx];
            let Some((alpha_idx, _)) = ifd.alpha_channel() else {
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
        let Some((tx0, tx1, ty0, ty1)) = tile_fetch_range_for_plan(&plan, resample, 0, ifd) else {
            return Ok(AlphaTileSample::OutOfBounds);
        };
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
        let fetched = TerrainBlocks {
            tiles,
            planar: ifd.planar_config == PlanarConfig::Planar,
            planes: vec![fetch_band],
            per_plane: indices.len(),
        };
        let block_refs = fetched.band(alpha_idx as u16 + 1);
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
        .with_origin(plan.origin())
        .with_scale_offset(255.0 / full_opaque, 0.0);
        if !cogzilla_kernel::has_intermediate_alpha(&alpha_src, full_opaque) {
            return Ok(AlphaTileSample::NoIntermediateAlpha);
        }
        let mut alpha = vec![0.0; N * N];
        cogzilla_kernel::sample_single_band_into(&plan, &alpha_src, resample, &mut alpha);
        if super::straight_rgb_alpha(ifd, req.style, resample, req.format).is_some()
            && let RenderStyle::Rgb {
                require_all_valid,
                bands_1based,
                rescale_min,
                rescale_max,
            } = req.style
        {
            // Chunky alpha reads already fetched all color bands.
            let planar;
            let blocks = if fetched.planar {
                planar = self
                    .read_terrain_blocks(cog, ifd_idx, (tx0, tx1, ty0, ty1), bands_1based)
                    .await?;
                &planar
            } else {
                for &band in bands_1based {
                    if band == 0 || band > ifd.samples_per_pixel {
                        return Err(TilerError::band_out_of_range(
                            band.into(),
                            ifd.samples_per_pixel.into(),
                        ));
                    }
                }
                &fetched
            };
            let bytes = self
                .run_cpu_render(N, resample, || {
                    let ramps = cogzilla_raster::RescaleSpec::rgb(*rescale_min, *rescale_max);
                    let mut rgba = vec![0; N * N * 4];
                    for (channel, &band) in bands_1based.iter().enumerate() {
                        let refs = blocks.band(band);
                        let mut src = BandSource::new(
                            ifd.width,
                            ifd.height,
                            ifd.tile_width,
                            ifd.tile_height,
                            tx0,
                            ty0,
                            grid_w,
                            grid_h,
                            &refs,
                        );
                        if req.unscale
                            && !req.style.can_fold_unscale(req.format, |b1| {
                                band_scale_offset(cog, b1)
                            })
                        {
                            let (scale, offset) = band_scale_offset(cog, band);
                            src = src.with_scale_offset_f64(scale, offset);
                        }
                        let plane = cogzilla_kernel::sample_alpha_weighted(
                            &src,
                            &alpha_src,
                            &alpha,
                            |product| {
                                let mut out = vec![0.0; N * N];
                                cogzilla_kernel::sample_single_band_into(
                                    &plan, product, resample, &mut out,
                                );
                                out
                            },
                        );
                        for (pixel, value) in rgba.chunks_exact_mut(4).zip(plane) {
                            if *require_all_valid && !value.is_finite() {
                                pixel[3] = 0;
                            } else if value.is_finite() {
                                pixel[channel] = ramps[channel].apply_u8(value);
                                if !*require_all_valid || channel == 0 {
                                    pixel[3] = 255;
                                }
                            }
                        }
                    }
                    cogzilla_kernel::apply_continuous_alpha_to_rgba(&mut rgba, &alpha);
                    crate::encode::encode_rgba_output(N, N, &rgba, req.format, true)
                })
                .await;
            return Ok(AlphaTileSample::Weighted(bytes));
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
            && cog.index.has_geo_transform()
            && let Some(gpu) = self.gpu.get()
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
                format: (u8, Option<u32>),
            }
            struct BatchItem {
                origin: cogzilla_proj::PlanOrigin,
                req_idx: usize,
                u: Vec<f32>,
                v: Vec<f32>,
            }
            type TileRange = (u32, u32, u32, u32);

            fn batch_item<const N: usize>(
                plan: CoordPlan<N>,
                resample: ResampleMode,
                ifd: &cogzilla_tiff::IfdMeta,
                req_idx: usize,
            ) -> Option<(TileRange, BatchItem)> {
                if let CoordPlan::Separable1D { u, v, .. } = &plan {
                    let range = tile_fetch_range_for_plan(&plan, resample, 0, ifd)?;
                    Some((
                        range,
                        BatchItem {
                            origin: plan.origin(),
                            req_idx,
                            u: u.to_vec(),
                            v: v.to_vec(),
                        },
                    ))
                } else {
                    None
                }
            }

            let mut groups: std::collections::HashMap<BatchKey, (SingleBandStyle, Vec<BatchItem>)> =
                std::collections::HashMap::new();

            for (idx, req) in reqs.iter().enumerate() {
                if req.unscale {
                    continue;
                }
                let RenderStyle::SingleBand {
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
                let format = match req.format {
                    OutputFormat::Png => (0, None),
                    OutputFormat::RawRgba => (1, None),
                    OutputFormat::Webp { quality } => (2, quality.map(f32::to_bits)),
                    OutputFormat::Jpeg { quality } => (3, Some(u32::from(quality))),
                    OutputFormat::Avif { quality, speed } => {
                        (4, Some((u32::from(quality) << 8) | u32::from(speed)))
                    }
                    OutputFormat::Jxl {
                        quality, lossless, ..
                    } => (if lossless { 5 } else { 6 }, quality.map(f32::to_bits)),
                    _ => continue,
                };
                let (target_rx, target_ry) =
                    cogzilla_proj::target_resolution_for_tile(&crs, req.tile, req.tile_size);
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
                let item = match req.tile_size {
                    256 => CoordPlan::<256>::build(
                        &crs,
                        &ifd.crs_to_pixel,
                        ifd.gcp_poly.as_deref(),
                        ifd.width,
                        ifd.height,
                        req.tile,
                    )
                    .and_then(|plan| batch_item(plan, req.resample, ifd, idx)),
                    #[cfg(not(target_arch = "wasm32"))]
                    512 => CoordPlan::<512>::build(
                        &crs,
                        &ifd.crs_to_pixel,
                        ifd.gcp_poly.as_deref(),
                        ifd.width,
                        ifd.height,
                        req.tile,
                    )
                    .and_then(|plan| batch_item(plan, req.resample, ifd, idx)),
                    _ => None,
                };
                let Some(((tx0, tx1, ty0, ty1), item)) = item else {
                    continue;
                };
                let grid_w = tx1 - tx0 + 1;
                let grid_h = ty1 - ty0 + 1;

                let eff_rescale = crate::output::select::apply_miniswhite_visual_rescale(
                    cog, rescale, colormap, req.format, false,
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
                    format,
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
                    .push(item);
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
                let uvs: Vec<_> = items
                    .iter()
                    .map(|it| (it.u.as_slice(), it.v.as_slice(), it.origin))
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
mod tests;
