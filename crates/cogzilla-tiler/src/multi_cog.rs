//! Multi-COG / STAC grid validation and co-registered multi-asset tile rendering.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use bytes::Bytes;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::{
    BandSource, ExprProgram, OutputFormat, RgbStyle, SingleBandStyle, empty_tile_bytes,
    render_bandmath, render_dem_algorithm, render_expr_vm, render_lupton_rgb, render_rgb_bands,
    render_sar_rgb, render_single_band, render_speckle_tile, render_terrain_tile,
};
use cogzilla_proj::tile_bounds_3857;

use crate::block_store::CogBlockStore;
use crate::cog::{
    BandRequest, TileDispatch, TileRequest, TilerContext, format_float_tile,
    tile_fetch_range_for_plan,
};
use crate::plan::RenderStyle;
use crate::error::TilerError;

/// Multi-COG reader handle over co-registered single-band assets (`[B4, B3, B2]`, `[VV, VH]`, etc.).
#[derive(Clone)]
pub struct MultiCogReader<S: CogBlockStore> {
    pub ctx: Arc<TilerContext<S>>,
    pub cogs: Vec<Arc<OpenedCog>>,
}

impl<S: CogBlockStore> std::fmt::Debug for MultiCogReader<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MultiCogReader")
            .field("cog_count", &self.cogs.len())
            .finish_non_exhaustive()
    }
}

impl<S: CogBlockStore> MultiCogReader<S> {
    pub fn new(ctx: Arc<TilerContext<S>>, cogs: Vec<Arc<OpenedCog>>) -> Self {
        Self { ctx, cogs }
    }

    pub async fn render_tile(&self, req: &TileRequest) -> Result<Bytes, TilerError> {
        self.ctx.render_multi_cog_tile(&self.cogs, req).await
    }
}

pub use crate::bbox::grid::{
    affines_match, cogs_share_base_grid, geo_keys_match, validate_multi_cog_grid,
};

impl<S: CogBlockStore> TilerContext<S> {
    /// Render a single XYZ tile by compositing 2 or 3 separate co-registered single-band COGs
    /// in parallel (e.g., Landsat C2 `[SR_B4, SR_B3, SR_B2]` RGB or OPERA RTC-S1 `[VV, VH]` SAR-RGB).
    pub async fn render_multi_cog_tile(
        &self,
        cogs: &[Arc<OpenedCog>],
        req: &TileRequest,
    ) -> Result<Bytes, TilerError> {
        self.render_multi_cog_tile_with_ortho(cogs, req, &crate::ortho::OrthoOptions::default())
            .await
    }

    pub async fn render_multi_cog_tile_with_ortho(
        &self,
        cogs: &[Arc<OpenedCog>],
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
        Ok(self.render_multi_cog_tile_style_with_ortho_and_path(cogs, dispatch, ortho).await?.0)
    }

    pub(crate) async fn render_multi_cog_tile_style_with_ortho_and_path(
        &self,
        cogs: &[Arc<OpenedCog>],
        req: TileDispatch<'_>,
        ortho: &crate::ortho::OrthoOptions,
    ) -> Result<(Bytes, crate::plan::RenderPath), TilerError> {
        use crate::plan::RenderPath;
        if cogs.len() == 1 {
            return self.render_tile_style_with_ortho_and_path(&cogs[0], req, ortho).await;
        }
        self.stats.tiles_served.fetch_add(1, Ordering::Relaxed);
        if matches!(req.format, OutputFormat::RawF64 | OutputFormat::NpyF64)
            && !req.unscale
            && matches!(
                req.resample,
                cogzilla_kernel::ResampleMode::Nearest
                    | cogzilla_kernel::ResampleMode::Bilinear
                    | cogzilla_kernel::ResampleMode::Average
                    | cogzilla_kernel::ResampleMode::Mode
            )
        {
            let bands_1based: Option<Vec<u16>> = match req.style {
                RenderStyle::SingleBand { band_1based, .. } => Some(vec![*band_1based]),
                RenderStyle::Rgb { bands_1based, .. } => Some(bands_1based.to_vec()),
                RenderStyle::MultiBand { bands_1based } => Some(bands_1based.clone()),
                _ => None,
            };
            if let Some(b1) = bands_1based {
                let (minx, miny, maxx, maxy) = cogzilla_proj::tile_bounds_3857(req.tile);
                let ts = req.tile_size as usize;
                let n_px = ts * ts;
                let mut vals = Vec::with_capacity(b1.len() * n_px);
                let mut kind = cogzilla_raster::SampleType::Float64;
                let mut first_kind = true;
                for &band_1 in &b1 {
                    let slot = (band_1.saturating_sub(1) as usize).min(cogs.len() - 1);
                    let cog = &cogs[slot];
                    let st = cog.index.full_res().sample_type;
                    if first_kind {
                        kind = st;
                        first_kind = false;
                    } else if kind != st {
                        kind = cogzilla_raster::SampleType::Float64;
                    }
                    let plane_bytes = Box::pin(crate::bbox::render_exact_f64_array_with_ortho(
                        self,
                        cog,
                        &crate::bbox::ExactF64RenderRequest {
                            bbox: [minx, miny, maxx, maxy],
                            dst_crs: &cogzilla_proj::CrsModel::Epsg3857,
                            native_preview: false,
                            width: req.tile_size,
                            height: req.tile_size,
                            poly_mask: None,
                            bands_1based: &[1],
                            resample: req.resample,
                            nodata_override: None,
                            unscale: false,
                            out_kind: st,
                            return_mask: true,
                            as_raw_f64: true,
                            allow_empty: true,
                            ortho,
                        },
                    ))
                    .await?;
                    if plane_bytes.len() == n_px * 8 {
                        for &chunk in plane_bytes.as_chunks::<8>().0 {
                            vals.push(f64::from_le_bytes(chunk));
                        }
                    } else {
                        vals.resize(vals.len() + n_px, f64::NAN);
                    }
                }
                if req.format == OutputFormat::RawF64 {
                    let mut out = bytes::BytesMut::with_capacity(vals.len() * 8);
                    for v in vals {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                    return Ok((out.freeze(), RenderPath::FusedCpu));
                }
                return Ok((
                    cogzilla_kernel::encode_npy_typed_f64(
                        &vals,
                        b1.len(),
                        ts,
                        ts,
                        kind,
                        None,
                        true,
                    ),
                    RenderPath::FusedCpu,
                ));
            }
        }
        if matches!(
            req.format,
            OutputFormat::Npy | OutputFormat::RawF64 | OutputFormat::NpyF64
        ) {
            let mut raw_req = req;
            raw_req.format = OutputFormat::RawF32;
            let (raw, path) = match raw_req.tile_size {
                256 => self.render_multi_cog_sized_with_ortho::<256>(cogs, raw_req, ortho).await?,
                #[cfg(not(target_arch = "wasm32"))]
                512 => self.render_multi_cog_sized_with_ortho::<512>(cogs, raw_req, ortho).await?,
                other => {
                    return Err(TilerError::BadRequest(format!(
                        "unsupported tile_size={other}, expected 256 or 512"
                    )));
                }
            };
            let nb = req.style.output_bands();
            return Ok((format_float_tile(raw, nb, req.tile_size, req.format), path));
        }
        match req.tile_size {
            256 => self.render_multi_cog_sized_with_ortho::<256>(cogs, req, ortho).await,
            #[cfg(not(target_arch = "wasm32"))]
            512 => self.render_multi_cog_sized_with_ortho::<512>(cogs, req, ortho).await,
            other => Err(TilerError::BadRequest(format!(
                "unsupported tile_size={other}, expected 256 or 512"
            ))),
        }
    }

    async fn render_multi_cog_sized_with_ortho<const N: usize>(
        &self,
        cogs: &[Arc<OpenedCog>],
        req: TileDispatch<'_>,
        ortho: &crate::ortho::OrthoOptions,
    ) -> Result<(Bytes, crate::plan::RenderPath), TilerError> {
        use crate::plan::RenderPath;
        if cogs.is_empty() || cogs.len() > 16 {
            return Err(TilerError::BadRequest(format!(
                "multi-COG compositing supports 1..=16 assets, got {}",
                cogs.len()
            )));
        }
        let primary = &cogs[0];
        let Some((_crs, ifd_idx, plan)) =
            self.build_tile_plan_with_ortho::<N>(primary, req.tile, ortho).await?
        else {
            self.stats.empty_short_circuits.fetch_add(1, Ordering::Relaxed);
            return Ok((empty_tile_bytes(N as u32, req.format, req.style.output_bands()), RenderPath::FusedCpu));
        };
        validate_multi_cog_grid(cogs, ifd_idx)?;
        let ifd = &primary.index.ifds[ifd_idx];

        let (bx0, _, bx1, _) = tile_bounds_3857(req.tile);
        let tile_pixel_size_m = (bx1 - bx0) / N as f64;
        let (tx0, tx1, ty0, ty1) = tile_fetch_range_for_plan(
            &plan,
            req.resample,
            req.style.halo_out_px_for_pixel_size(tile_pixel_size_m),
            ifd,
        );
        let grid_w = tx1 - tx0 + 1;
        let grid_h = ty1 - ty0 + 1;
        let mut indices = Vec::with_capacity((grid_w * grid_h) as usize);
        for ty in ty0..=ty1 {
            for tx in tx0..=tx1 {
                indices.push(Some(ifd.tile_index(tx, ty, 0) as u32));
            }
        }

        // Fetch all co-registered COGs concurrently via try_join_all (native + wasm32).
        let all_tiles = futures_util::future::try_join_all(
            cogs.iter().map(|c| self.get_blocks(c, ifd_idx, &indices)),
        )
        .await?;
        let all_refs: Vec<Vec<Option<&cogzilla_codec::DecodedBand>>> = all_tiles
            .iter()
            .map(|ts| {
                ts.iter()
                    .map(|o| o.as_ref().and_then(|t| t.bands.first()))
                    .collect()
            })
            .collect();

        let apply_unscale = req.unscale && req.style.needs_source_unscale(req.format);
        let make_src = |b_1based: u16| -> Result<BandSource<'_>, TilerError> {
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
                ifd.width,
                ifd.height,
                ifd.tile_width,
                ifd.tile_height,
                tx0,
                ty0,
                grid_w,
                grid_h,
                &all_refs[idx],
            )
            .with_scale_offset(sc, off))
        };

        let scene_cog_id = |bands_1based: &[u16]| -> u64 {
            // Deterministic FNV-1a hash with high-bit tag so multi-COG scene keys never collide
            // with single-COG `OpenedCog::id` values in `GpuMultiBandCache`.
            let mut h: u64 = 0xcbf2_9ce4_8422_2325;
            for &b in bands_1based {
                let cid = cogs
                    .get(b.saturating_sub(1) as usize)
                    .map(|c| c.id)
                    .unwrap_or(0);
                for byte in cid.to_le_bytes() {
                    h ^= byte as u64;
                    h = h.wrapping_mul(0x0000_0100_0000_01b3);
                }
            }
            h | (1u64 << 63)
        };

        // Validate math bands up front, and defer CPU `band_math_blocks` unless GPU declines.
        if let RenderStyle::Dem { math: Some(prog), .. } | RenderStyle::Terrain { math: Some(prog), .. } = req.style {
            for &b in &prog.used_bands {
                let idx = b.saturating_sub(1) as usize;
                if b == 0 || idx >= all_refs.len() {
                    return Err(TilerError::BadRequest(format!(
                        "band b{b} out of range (only {} assets were provided)",
                        all_refs.len()
                    )));
                }
            }
        }
        let eval_math_blocks = |prog: &ExprProgram| -> Vec<Option<cogzilla_codec::DecodedBand>> {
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
            crate::cog::block_in_place_if_multithread(true, || cogzilla_kernel::band_math_blocks(prog, &inputs))
        };
        let math_srcs = |prog: &ExprProgram| -> Result<Vec<BandSource<'_>>, TilerError> {
            prog.used_bands.iter().map(|&b| make_src(b)).collect()
        };
        match req.style {
            RenderStyle::SingleBand {
                band_1based,
                rescale,
                colormap,
            } => {
                let src = make_src(*band_1based)?;
                let eff_rescale = crate::output::select::apply_miniswhite_visual_rescale(
                    &cogs[band_1based.saturating_sub(1) as usize],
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
                if let Some(gpu) = &self.gpu {
                    let cid = cogs[band_1based.saturating_sub(1) as usize].id;
                    if let Some(bytes) = gpu
                        .try_render_single_band::<N>(
                            crate::gpu_types::CogBandSourceId {
                                cog_id: cid,
                                ifd_idx,
                                band0: 0,
                            },
                            &plan,
                            &src,
                            &style,
                        )
                        .await
                    {
                        self.stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                        return Ok((bytes, RenderPath::Gpu));
                    }
                }
                Ok((self.run_cpu_render(N, style.resample, || {
                    render_single_band::<N>(&plan, &src, &style)
                }).await, RenderPath::FusedCpu))
            }
            RenderStyle::Terrain {
                band_1based,
                algorithm,
                math,
            } => {
                if let Some(prog) = math {
                    if let Some(gpu) = self.gpu.as_ref() {
                        let srcs = math_srcs(prog)?;
                        if let Some(bytes) = gpu
                            .try_render_terrain_from_expr::<N>(
                                None,
                                &plan,
                                &srcs,
                                prog,
                                crate::gpu_types::TerrainOutputParams {
                                    algorithm: *algorithm,
                                    resample: req.resample,
                                    format: req.format,
                                },
                            )
                            .await
                        {
                            self.stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                            return Ok((bytes, RenderPath::Gpu));
                        }
                    }
                    let blocks = eval_math_blocks(prog);
                    let refs: Vec<Option<&cogzilla_codec::DecodedBand>> =
                        blocks.iter().map(Option::as_ref).collect();
                    let src = BandSource::new(
                        ifd.width, ifd.height, ifd.tile_width, ifd.tile_height,
                        tx0, ty0, grid_w, grid_h, &refs,
                    );
                    return Ok((self.run_cpu_render(N, req.resample, || {
                        render_terrain_tile::<N>(&plan, &src, *algorithm, req.resample, req.format)
                    }).await, RenderPath::FusedCpu));
                }
                let src = make_src(*band_1based)?;
                if let Some(gpu) = self.gpu.as_ref() {
                    let source_id = Some(crate::gpu_types::CogBandSourceId {
                        cog_id: cogs[band_1based.saturating_sub(1) as usize].id,
                        ifd_idx,
                        band0: 0,
                    });
                    if let Some(bytes) = gpu
                        .try_render_terrain::<N>(
                            source_id,
                            &plan,
                            &src,
                            crate::gpu_types::TerrainOutputParams {
                                algorithm: *algorithm,
                                resample: req.resample,
                                format: req.format,
                            },
                        )
                        .await
                    {
                        self.stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                        return Ok((bytes, RenderPath::Gpu));
                    }
                }
                Ok((self.run_cpu_render(N, req.resample, || {
                    render_terrain_tile::<N>(&plan, &src, *algorithm, req.resample, req.format)
                }).await, RenderPath::FusedCpu))
            }
            RenderStyle::Dem {
                band_1based,
                algorithm,
                rescale,
                colormap,
                math,
            } => {
                let resolved_algorithm = algorithm.resolve_for_pixel_size(tile_pixel_size_m);
                let pixel_size_m = if resolved_algorithm.uses_ground_meters() {
                    cogzilla_proj::tile_ground_dxy_3857(req.tile, N as u32).0 as f32
                } else {
                    tile_pixel_size_m as f32
                };
                let style = SingleBandStyle {
                    rescale_min: rescale.0,
                    rescale_max: rescale.1,
                    colormap: *colormap,
                    resample: req.resample,
                    format: req.format,
                };
                if let Some(prog) = math {
                    if let Some(gpu) = self.gpu.as_ref() {
                        let srcs = math_srcs(prog)?;
                        if let Some(bytes) = gpu
                            .try_render_dem_from_expr::<N>(
                                None,
                                &plan,
                                &srcs,
                                prog,
                                crate::gpu_types::DemTileParams::isotropic(
                                    resolved_algorithm,
                                    pixel_size_m,
                                ),
                                &style,
                            )
                            .await
                        {
                            self.stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                            return Ok((bytes, RenderPath::Gpu));
                        }
                    }
                    let blocks = eval_math_blocks(prog);
                    let refs: Vec<Option<&cogzilla_codec::DecodedBand>> =
                        blocks.iter().map(Option::as_ref).collect();
                    let src = BandSource::new(
                        ifd.width, ifd.height, ifd.tile_width, ifd.tile_height,
                        tx0, ty0, grid_w, grid_h, &refs,
                    );
                    return Ok((self.run_cpu_render(N, style.resample, || {
                        render_dem_algorithm::<N>(&plan, &src, resolved_algorithm, pixel_size_m, &style)
                    }).await, RenderPath::FusedCpu));
                }
                let src = make_src(*band_1based)?;
                if let Some(gpu) = self.gpu.as_ref() {
                    let source_id = Some(crate::gpu_types::CogBandSourceId {
                        cog_id: cogs[band_1based.saturating_sub(1) as usize].id,
                        ifd_idx,
                        band0: 0,
                    });
                    if let Some(bytes) = gpu
                        .try_render_dem::<N>(
                            source_id,
                            &plan,
                            &src,
                            crate::gpu_types::DemTileParams::isotropic(
                                resolved_algorithm,
                                pixel_size_m,
                            ),
                            &style,
                        )
                        .await
                    {
                        self.stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                        return Ok((bytes, RenderPath::Gpu));
                    }
                }
                Ok((self.run_cpu_render(N, style.resample, || {
                    render_dem_algorithm::<N>(&plan, &src, resolved_algorithm, pixel_size_m, &style)
                }).await, RenderPath::FusedCpu))
            }
            RenderStyle::Spectral {
                expr,
                bands_1based,
                rescale,
                colormap,
            } => {
                let nb = expr.required_bands();
                let active = &bands_1based[..nb];
                let srcs: Vec<BandSource<'_>> = active
                    .iter()
                    .map(|&b| make_src(b))
                    .collect::<Result<_, _>>()?;
                let style = SingleBandStyle {
                    rescale_min: rescale.0,
                    rescale_max: rescale.1,
                    colormap: *colormap,
                    resample: req.resample,
                    format: req.format,
                };
                if let Some(gpu) = &self.gpu {
                    let sid = scene_cog_id(active);
                    let seq_bands: Vec<u16> = (1..=nb as u16).collect();
                    if let Some(bytes) = gpu
                        .try_render_spectral::<N>(
                            crate::gpu_types::CogMultiBandSourceId {
                                cog_id: sid,
                                ifd_idx,
                                bands_1based: &seq_bands,
                            },
                            &plan,
                            &srcs,
                            *expr,
                            &style,
                        )
                        .await
                    {
                        self.stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                        return Ok((bytes, RenderPath::Gpu));
                    }
                }
                Ok((self.run_cpu_render(N, style.resample, || {
                    render_bandmath::<N>(&plan, &srcs, *expr, &style)
                })
                .await, RenderPath::FusedCpu))
            }
            RenderStyle::LuptonRgb {
                bands_1based,
                params,
            } => {
                let srcs = [
                    make_src(bands_1based[0])?,
                    make_src(bands_1based[1])?,
                    make_src(bands_1based[2])?,
                ];
                if let Some(gpu) = &self.gpu {
                    let sid = scene_cog_id(bands_1based);
                    if let Some(bytes) = gpu
                        .try_render_lupton_rgb::<N>(
                            crate::gpu_types::CogMultiBandSourceId {
                                cog_id: sid,
                                ifd_idx,
                                bands_1based: &[1, 2, 3],
                            },
                            &plan,
                            &srcs,
                            params,
                            req.resample,
                            req.format,
                        )
                        .await
                    {
                        self.stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                        return Ok((bytes, RenderPath::Gpu));
                    }
                }
                Ok((self.run_cpu_render(N, req.resample, || {
                    render_lupton_rgb::<N>(&plan, &srcs, params, req.resample, req.format)
                })
                .await, RenderPath::FusedCpu))
            }
            RenderStyle::SarRgb {
                bands_1based,
                rescale_min,
                rescale_max,
            } => {
                let srcs = [make_src(bands_1based[0])?, make_src(bands_1based[1])?];
                let style = RgbStyle {
                    rescale_min: *rescale_min,
                    rescale_max: *rescale_max,
                    resample: req.resample,
                    format: req.format,
                };
                if let Some(gpu) = &self.gpu {
                    let sid = scene_cog_id(bands_1based);
                    if let Some(bytes) = gpu
                        .try_render_sar_rgb::<N>(sid, ifd_idx, [1, 2], &plan, &srcs, &style)
                        .await
                    {
                        self.stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                        return Ok((bytes, RenderPath::Gpu));
                    }
                }
                Ok((self.run_cpu_render(N, style.resample, || {
                    render_sar_rgb::<N>(&plan, &srcs, &style)
                }).await, RenderPath::FusedCpu))
            }
            RenderStyle::Rgb {
                bands_1based,
                rescale_min,
                rescale_max,
            } => {
                let srcs = [
                    make_src(bands_1based[0])?,
                    make_src(bands_1based[1])?,
                    make_src(bands_1based[2])?,
                ];
                let style = RgbStyle {
                    rescale_min: *rescale_min,
                    rescale_max: *rescale_max,
                    resample: req.resample,
                    format: req.format,
                };
                if let Some(gpu) = &self.gpu {
                    let sid = scene_cog_id(bands_1based);
                    if let Some(bytes) = gpu
                        .try_render_rgb::<N>(sid, ifd_idx, [1, 2, 3], &plan, &srcs, &style)
                        .await
                    {
                        self.stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                        return Ok((bytes, RenderPath::Gpu));
                    }
                }
                Ok((self.run_cpu_render(N, style.resample, || {
                    render_rgb_bands::<N>(&plan, &srcs, &style)
                }).await, RenderPath::FusedCpu))
            }
            RenderStyle::ExprRgb { .. }
            | RenderStyle::ExprMulti { .. }
            | RenderStyle::Pansharpen { .. }
            | RenderStyle::MultiBand { .. }
            | RenderStyle::Vector { .. } => Err(TilerError::BadRequest(
                "multi-band custom expressions, pansharpening, and vector extraction are rendered via bbox/vector pipeline".into(),
            )),
            RenderStyle::ExprVm {
                prog,
                rescale,
                colormap,
            } => {
                let style = SingleBandStyle {
                    rescale_min: rescale.0,
                    rescale_max: rescale.1,
                    colormap: *colormap,
                    resample: req.resample,
                    format: req.format,
                };
                let mut ordered = Vec::with_capacity(prog.used_bands.len());
                for &b in &prog.used_bands {
                    ordered.push(make_src(b)?);
                }
                if let Some(gpu) = &self.gpu {
                    let sid = scene_cog_id(&prog.used_bands);
                    if let Some(bytes) = gpu
                        .try_render_expr::<N>(sid, ifd_idx, &plan, &ordered, prog, &style)
                        .await
                    {
                        self.stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                        return Ok((bytes, RenderPath::Gpu));
                    }
                }
                Ok((self.run_cpu_render(N, style.resample, || {
                    render_expr_vm::<N>(&plan, &ordered, prog, &style, (ifd.width, ifd.height))
                }).await, RenderPath::FusedCpu))
            }
            RenderStyle::Speckle {
                bands_1based,
                algorithm,
                post,
                rescale_min,
                rescale_max,
                colormap,
            } => {
                let mut srcs = Vec::with_capacity(bands_1based.len());
                for &b1 in bands_1based {
                    srcs.push(make_src(b1)?);
                }
                let src_refs: Vec<&BandSource<'_>> = srcs.iter().collect();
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
                if let Some(ref gpu) = self.gpu
                    && let Some(bytes) = gpu
                        .try_render_speckle::<N>(
                            crate::gpu_types::CogMultiBandSourceId {
                                cog_id: 0,
                                ifd_idx: 0,
                                bands_1based,
                            },
                            &plan,
                            &srcs,
                            &crate::gpu_types::SpeckleTileSpec {
                                algorithm: *algorithm,
                                post: *post,
                                single_style: &single_style,
                                rgb_style: Some(&rgb_style),
                            },
                        )
                        .await
                {
                    self.stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                    return Ok((bytes, RenderPath::Gpu));
                }
                Ok((self.run_cpu_render(N, cogzilla_kernel::ResampleMode::Cubic, || {
                    render_speckle_tile::<N>(
                        &plan,
                        &src_refs,
                        *algorithm,
                        *post,
                        &single_style,
                        Some(&rgb_style),
                    )
                })
                .await, RenderPath::FusedCpu))
            }
            RenderStyle::Complex {
                band_1based,
                mode,
                rescale,
                colormap,
            } => {
                let src = make_src(*band_1based)?;
                let style = SingleBandStyle {
                    rescale_min: rescale.0,
                    rescale_max: rescale.1,
                    colormap: *colormap,
                    resample: req.resample,
                    format: req.format,
                };
                let mode = *mode;
                Ok((self.run_cpu_render(N, req.resample, || {
                    cogzilla_kernel::render_complex_tile::<N>(&plan, &src, &style, mode)
                })
                .await, RenderPath::FusedCpu))
            }
            RenderStyle::ComplexCoherence {
                bands_1based,
                window,
                rescale,
                colormap,
            } => {
                let src0 = make_src(bands_1based[0])?;
                let src1 = make_src(bands_1based[1])?;
                let style = SingleBandStyle {
                    rescale_min: rescale.0,
                    rescale_max: rescale.1,
                    colormap: *colormap,
                    resample: req.resample,
                    format: req.format,
                };
                let window = *window;
                Ok((self.run_cpu_render(N, cogzilla_kernel::ResampleMode::Cubic, || {
                    cogzilla_kernel::render_complex_coherence_tile::<N>(&plan, &src0, &src1, window, &style)
                })
                .await, RenderPath::FusedCpu))
            }
        }
    }
}

impl<S: CogBlockStore> MultiCogReader<S> {
    fn build_band_meta(&self, indices_1based: &[u16]) -> Vec<crate::buffer::BandMeta> {
        indices_1based
            .iter()
            .map(|&b1| {
                let idx = usize::from(b1.saturating_sub(1));
                let cog = self.cogs.get(idx).or_else(|| self.cogs.first());
                let Some(cog) = cog else {
                    return crate::buffer::BandMeta {
                        name: format!("b{b1}"),
                        ..crate::buffer::BandMeta::default()
                    };
                };
                let full = cog.index.full_res();
                let desc = cog
                    .index
                    .band_descriptions
                    .first()
                    .filter(|s| !s.is_empty())
                    .cloned();
                crate::buffer::BandMeta {
                    name: desc.clone().unwrap_or_else(|| format!("b{b1}")),
                    source_sample_type: full.sample_type,
                    nodata: cog.index.nodata.map(f64::from),
                    scale: cog.index.scales_f64.first().copied().unwrap_or(1.0),
                    offset: cog.index.offsets_f64.first().copied().unwrap_or(0.0),
                    description: desc,
                    wavelength: None,
                    colorinterp: None,
                }
            })
            .collect()
    }
}

impl<S: CogBlockStore> crate::reader::DatasetReader for MultiCogReader<S> {
    fn info(&self) -> crate::plan::DatasetInfo {
        let Some(primary) = self.cogs.first() else {
            return crate::plan::DatasetInfo {
                bounds_wgs84: [-180.0, -90.0, 180.0, 90.0],
                minzoom: 0,
                maxzoom: 0,
                width: 0,
                height: 0,
                band_count: 0,
                sample_type: cogzilla_raster::SampleType::Float32,
                nodata: None,
                band_descriptions: Vec::new(),
                crs: None,
            };
        };
        let full = primary.index.full_res();
        let ortho = crate::ortho::OrthoOptions::default();
        let bounds_wgs84 =
            crate::ortho::cog_wgs84_bounds_with_ortho(&self.ctx, primary, &ortho)
                .unwrap_or([-180.0, -90.0, 180.0, 90.0]);
        let (minzoom, maxzoom) =
            crate::ortho::cog_web_mercator_zoom_range_with_ortho(&self.ctx, primary, &ortho)
                .unwrap_or((0, 0));
        let band_descriptions = self
            .cogs
            .iter()
            .enumerate()
            .map(|(i, c)| {
                c.index
                    .band_descriptions
                    .first()
                    .filter(|s| !s.is_empty())
                    .cloned()
                    .unwrap_or_else(|| format!("b{}", i + 1))
            })
            .collect();
        crate::plan::DatasetInfo {
            bounds_wgs84,
            minzoom,
            maxzoom,
            width: full.width,
            height: full.height,
            band_count: self.cogs.len() as u16,
            sample_type: full.sample_type,
            nodata: primary.index.nodata.map(f64::from),
            band_descriptions,
            crs: self.ctx.get_or_build_crs(primary).ok(),
        }
    }

    fn try_info(&self) -> Result<crate::plan::DatasetInfo, TilerError> {
        let Some(primary) = self.cogs.first() else {
            return Err(TilerError::BadRequest(
                "multi-COG dataset has no bands; bounds are unavailable".into(),
            ));
        };
        let full = primary.index.full_res();
        let ortho = crate::ortho::OrthoOptions::default();
        let crs = self.ctx.get_or_build_crs(primary)?;
        let bounds_wgs84 =
            crate::ortho::cog_wgs84_bounds_with_ortho(&self.ctx, primary, &ortho)?;
        if !bounds_wgs84.iter().all(|v| v.is_finite()) || bounds_wgs84[1] >= bounds_wgs84[3] {
            return Err(TilerError::BadRequest(
                "multi-COG dataset has non-finite or empty WGS84 bounds".into(),
            ));
        }
        let (minzoom, maxzoom) =
            crate::ortho::cog_web_mercator_zoom_range_with_ortho(&self.ctx, primary, &ortho)?;
        let band_descriptions = self
            .cogs
            .iter()
            .enumerate()
            .map(|(i, c)| {
                c.index
                    .band_descriptions
                    .first()
                    .filter(|s| !s.is_empty())
                    .cloned()
                    .unwrap_or_else(|| format!("b{}", i + 1))
            })
            .collect();
        Ok(crate::plan::DatasetInfo {
            bounds_wgs84,
            minzoom,
            maxzoom,
            width: full.width,
            height: full.height,
            band_count: self.cogs.len() as u16,
            sample_type: full.sample_type,
            nodata: primary.index.nodata.map(f64::from),
            band_descriptions,
            crs: Some(crs),
        })
    }

    fn read(
        &self,
        geobox: &cogzilla_tms::GeoBox,
        opts: &crate::plan::ReadOpts,
    ) -> impl std::future::Future<Output = Result<crate::buffer::RasterBuffer, TilerError>>
    + cogzilla_io::MaybeSend {
        let ctx = Arc::clone(&self.ctx);
        let cogs = self.cogs.clone();
        let geobox = geobox.clone();
        let opts = opts.clone();
        let meta_builder = self.clone();
        async move {
            if cogs.is_empty() {
                return Err(TilerError::BadRequest(
                    "MultiCogReader requires at least one COG".into(),
                ));
            }
            let bbox = geobox.bounds();
            let w = geobox.width;
            let h = geobox.height;
            let pixels = (w as usize).saturating_mul(h as usize);
            let cogs: Vec<Arc<OpenedCog>> = cogs
                .iter()
                .map(|c| ctx.store.with_nodata(c, opts.nodata_override))
                .collect();
            let nodata_f32: Option<f64> = None;

            let (style, out_bands, band_meta) = match &opts.bands {
                crate::plan::BandSelection::All => {
                    let indices: Vec<u16> = (1..=(cogs.len() as u16)).collect();
                    let meta = meta_builder.build_band_meta(&indices);
                    let req = if indices.len() == 1 {
                        RenderStyle::SingleBand {
                            band_1based: indices[0],
                            rescale: (0.0, 1.0),
                            colormap: cogzilla_kernel::ColormapName::Grayscale,
                        }
                    } else {
                        RenderStyle::MultiBand {
                            bands_1based: indices.clone(),
                        }
                    };
                    (req, indices.len(), meta)
                }
                crate::plan::BandSelection::Indices(indices) => {
                    if indices.is_empty() {
                        return Err(TilerError::BadRequest(
                            "BandSelection::Indices must be non-empty".into(),
                        ));
                    }
                    let meta = meta_builder.build_band_meta(indices);
                    let req = if indices.len() == 1 {
                        RenderStyle::SingleBand {
                            band_1based: indices[0],
                            rescale: (0.0, 1.0),
                            colormap: cogzilla_kernel::ColormapName::Grayscale,
                        }
                    } else {
                        RenderStyle::MultiBand {
                            bands_1based: indices.clone(),
                        }
                    };
                    (req, indices.len(), meta)
                }
                crate::plan::BandSelection::Expr(prog) => (
                    RenderStyle::ExprVm {
                        prog: prog.clone(),
                        rescale: (0.0, 1.0),
                        colormap: cogzilla_kernel::ColormapName::Grayscale,
                    },
                    1,
                    vec![crate::buffer::BandMeta {
                        name: "expr".into(),
                        source_sample_type: cogzilla_raster::SampleType::Float32,
                        ..crate::buffer::BandMeta::default()
                    }],
                ),
                crate::plan::BandSelection::ExprMulti(progs) => {
                    let n = progs.len();
                    let meta = (0..n)
                        .map(|i| crate::buffer::BandMeta {
                            name: format!("expr_{}", i + 1),
                            source_sample_type: cogzilla_raster::SampleType::Float32,
                            ..crate::buffer::BandMeta::default()
                        })
                        .collect();
                    (
                        RenderStyle::ExprMulti {
                            progs: progs.clone(),
                        },
                        n,
                        meta,
                    )
                }
                crate::plan::BandSelection::Complex { band_1based, mode } => (
                    RenderStyle::Complex {
                        band_1based: *band_1based,
                        mode: mode.unwrap_or(cogzilla_kernel::ComplexMode::Amplitude),
                        rescale: (0.0, 1.0),
                        colormap: cogzilla_kernel::ColormapName::Grayscale,
                    },
                    1,
                    meta_builder.build_band_meta(&[*band_1based]),
                ),
                crate::plan::BandSelection::ComplexCoherence {
                    bands_1based,
                    window,
                } => (
                    RenderStyle::ComplexCoherence {
                        bands_1based: *bands_1based,
                        window: *window,
                        rescale: (0.0, 1.0),
                        colormap: cogzilla_kernel::ColormapName::Grayscale,
                    },
                    1,
                    vec![crate::buffer::BandMeta {
                        name: "coherence".into(),
                        source_sample_type: cogzilla_raster::SampleType::Float32,
                        ..crate::buffer::BandMeta::default()
                    }],
                ),
                crate::plan::BandSelection::Speckle {
                    bands_1based,
                    algorithm,
                    post,
                } => {
                    let req = RenderStyle::Speckle {
                        bands_1based: bands_1based.clone(),
                        algorithm: *algorithm,
                        post: *post,
                        rescale_min: [0.0; 3],
                        rescale_max: [1.0; 3],
                        colormap: cogzilla_kernel::ColormapName::Grayscale,
                    };
                    let n = req.output_bands();
                    let meta = (0..n)
                        .map(|i| crate::buffer::BandMeta {
                            name: format!("speckle_{}", i + 1),
                            source_sample_type: cogzilla_raster::SampleType::Float32,
                            ..crate::buffer::BandMeta::default()
                        })
                        .collect();
                    (req, n, meta)
                }
                crate::plan::BandSelection::Pansharpen {
                    bands_1based,
                    band_count,
                    params,
                    ms_resample,
                } => (
                    RenderStyle::Pansharpen {
                        bands_1based: *bands_1based,
                        band_count: *band_count,
                        params: *params,
                        ms_resample: *ms_resample,
                        rescale_min: [0.0; 3],
                        rescale_max: [1.0; 3],
                    },
                    3,
                    meta_builder.build_band_meta(&bands_1based[..3]),
                ),
            };

            let raw = crate::bbox::render_crs_bbox_style_with_ortho(
                &ctx,
                &cogs,
                bbox,
                &geobox.crs,
                w,
                h,
                None,
                &style,
                opts.resample,
                OutputFormat::RawF32,
                nodata_f32,
                None,
                None,
                opts.return_mask,
                opts.unscale,
                &opts.ortho,
            )
            .await?;

            let (slab, mask) = crate::cog_reader::raw_f32_bytes_to_contiguous_slab(
                &raw,
                out_bands,
                pixels,
                opts.return_mask,
            )?;
            Ok(crate::buffer::RasterBuffer {
                geobox,
                storage: crate::buffer::RasterStorage::ContiguousChw {
                    bands: out_bands,
                    data: crate::buffer::RasterPlanes::F32(slab),
                },
                mask,
                band_meta,
            })
        }
    }

    fn render(
        &self,
        geobox: &cogzilla_tms::GeoBox,
        plan: &crate::plan::RenderPlan,
    ) -> impl std::future::Future<Output = Result<crate::plan::EncodedOutput, TilerError>>
    + cogzilla_io::MaybeSend {
        let ctx = Arc::clone(&self.ctx);
        let cogs = self.cogs.clone();
        let geobox = if plan.buffer_px > 0 {
            geobox
                .pad_pixels(plan.buffer_px)
                .unwrap_or_else(|_| geobox.clone())
        } else {
            geobox.clone()
        };
        let plan = plan.clone();
        async move {
            if cogs.is_empty() {
                return Err(TilerError::BadRequest(
                    "MultiCogReader requires at least one COG".into(),
                ));
            }
            let cogs: Vec<Arc<OpenedCog>> = cogs
                .iter()
                .map(|c| ctx.store.with_nodata(c, plan.nodata_override))
                .collect();
            #[cfg(target_arch = "wasm32")]
            if matches!(plan.style, crate::plan::RenderStyle::Vector { .. }) {
                return Err(TilerError::NotImplemented(
                    "vector tile extraction is not enabled on wasm32".into(),
                ));
            }
            #[cfg(not(target_arch = "wasm32"))]
            if let crate::plan::RenderStyle::Vector {
                band_1based,
                math,
                mode,
                spec,
                mvt_buffer,
                corner_lattice,
                ..
            } = &plan.style
            {
                let vec_mode = match mode {
                    crate::plan::VectorExtractMode::Contours => {
                        crate::vector::VectorExtractMode::Contours
                    }
                    crate::plan::VectorExtractMode::Isobands => {
                        crate::vector::VectorExtractMode::Isobands
                    }
                    crate::plan::VectorExtractMode::Polygonize => {
                        crate::vector::VectorExtractMode::Polygonize
                    }
                };
                let band_req = match math {
                    Some(prog) => BandRequest::CustomExpr {
                        prog: prog.clone(),
                        rescale: (0.0, 1.0),
                        colormap: cogzilla_kernel::ColormapName::Grayscale,
                    },
                    None => BandRequest::Single {
                        band_1based: *band_1based,
                        rescale: (0.0, 1.0),
                        colormap: cogzilla_kernel::ColormapName::Grayscale,
                    },
                };
                let tile_bbox = geobox.bounds();
                let (render_bbox, grid_w, grid_h) = if *corner_lattice {
                    let n = geobox.width.max(geobox.height);
                    let (exp_bbox, n_verts) = crate::vector::expanded_corner_bbox(tile_bbox, n);
                    (exp_bbox, n_verts, n_verts)
                } else {
                    (tile_bbox, geobox.width, geobox.height)
                };
                let grid_vals = crate::vector::sample_cog_scalar_grid_with_ortho(
                    &ctx,
                    &cogs,
                    &crate::vector::CogScalarGridRequest {
                        render_bbox,
                        grid_crs: &geobox.crs,
                        width: grid_w,
                        height: grid_h,
                        bands: &band_req,
                        resample: plan.resample,
                        nodata_override: plan.nodata_override,
                        unscale: plan.unscale,
                        ortho: &plan.ortho,
                    },
                )
                .await?;
                let grid = if *corner_lattice {
                    cogzilla_kernel::vector::ContourGrid::from_vertex_corners(
                        tile_bbox,
                        grid_w as usize,
                        grid_h as usize,
                        grid_vals,
                    )
                } else {
                    cogzilla_kernel::vector::ContourGrid::from_pixel_centers(
                        tile_bbox,
                        grid_w as usize,
                        grid_h as usize,
                        grid_vals,
                    )
                }
                .map_err(TilerError::BadRequest)?;
                let vec_spec = crate::vector::ContourExtractSpec::from_opts(
                    Some(f64::from(spec.increment)),
                    spec.minz.map(f64::from),
                    spec.maxz.map(f64::from),
                )?;
                let bytes = match plan.format {
                    crate::plan::TilerOutputFormat::Mvt => crate::vector::extract_vector_mvt(
                        &grid,
                        tile_bbox,
                        vec_mode,
                        &vec_spec,
                        *mvt_buffer,
                    )?,
                    crate::plan::TilerOutputFormat::GeoJson => {
                        crate::vector::extract_vector_geojson(
                            &grid,
                            &geobox.crs,
                            &cogzilla_proj::CrsModel::Geographic,
                            vec_mode,
                            &vec_spec,
                        )?
                    }
                    _ => {
                        return Err(TilerError::BadRequest(
                            "RenderStyle::Vector requires TilerOutputFormat::Mvt or GeoJson".into(),
                        ));
                    }
                };
                return Ok(crate::plan::EncodedOutput {
                    bytes: Bytes::from(bytes),
                    content_type: plan.format.content_type(),
                    path: crate::plan::RenderPath::FusedCpu,
                });
            }

            #[cfg(target_arch = "wasm32")]
            if matches!(plan.format, crate::plan::TilerOutputFormat::GeoTiff(_)) {
                return Err(TilerError::NotImplemented(
                    "GeoTIFF output encoding is not enabled on wasm32".into(),
                ));
            }
            #[cfg(not(target_arch = "wasm32"))]
            if let crate::plan::TilerOutputFormat::GeoTiff(ref gt_opts) = plan.format {
                let epsg = crate::reader::geobox_geotiff_epsg(&geobox)?;
                let (raw, path) = crate::bbox::render_crs_bbox_style_with_ortho_and_path(
                    &ctx,
                    &cogs,
                    &crate::bbox::BboxRenderRequest {
                        bbox: geobox.bounds(),
                        dst_crs: &geobox.crs,
                        native_preview: false,
                        width: geobox.width,
                        height: geobox.height,
                        poly_mask: None,
                        style: &plan.style,
                        resample: plan.resample,
                        format: OutputFormat::RawF32,
                        nodata_override: plan.nodata_override,
                        custom_lut: None,
                        color_formula: None,
                        return_mask: plan.return_mask,
                        unscale: plan.unscale,
                        ortho: &plan.ortho,
                    },
                )
                .await?;
                let tif_bytes = cogzilla_tiff::geotiff::write_geotiff_typed_f32_chw_with_options(
                    &raw,
                    cogzilla_raster::SampleType::Float32,
                    None,
                    cogs[0].index.nodata.map(f64::from),
                    |v| v,
                    cogzilla_tiff::geotiff::GeoTiffGridSpec {
                        width: geobox.width,
                        height: geobox.height,
                        bbox: geobox.bounds(),
                        epsg,
                        return_mask: plan.return_mask,
                        options: *gt_opts,
                    },
                );
                return Ok(crate::plan::EncodedOutput {
                    bytes: tif_bytes,
                    content_type: "image/tiff; application=geotiff",
                    path,
                });
            }

            let raster_fmt = match plan.format {
                crate::plan::TilerOutputFormat::Raster(f) => f,
                crate::plan::TilerOutputFormat::Auto => OutputFormat::Png,
                _ => {
                    return Err(TilerError::BadRequest(
                        "vector output format requires RenderStyle::Vector".into(),
                    ));
                }
            };
            let fast_check = crate::plan::XyzFastPathCheck {
                style: &plan.style,
                format: raster_fmt,
                resample: plan.resample,
                unscale: plan.unscale,
                tile_size: geobox.width,
                has_buffer: plan.buffer_px != 0,
                has_nodata_override: plan.nodata_override.is_some(),
                has_custom_colormap: plan.custom_colormap.is_some(),
                has_color_formula: plan.color_formula.is_some(),
                return_mask: plan.return_mask,
                mosaic_mode: false,
            };
            if fast_check.can_use_fast_path()
                && cogs_share_base_grid(&cogs)
                && let Some(tile) = crate::cog_reader::match_webmercator_xyz_tile(&geobox)
            {
                let dispatch = TileDispatch {
                    tile,
                    tile_size: geobox.width,
                    style: &plan.style,
                    resample: plan.resample,
                    format: raster_fmt,
                    unscale: plan.unscale,
                };
                let (bytes, path) = ctx
                    .render_multi_cog_tile_style_with_ortho_and_path(&cogs, dispatch, &plan.ortho)
                    .await?;
                return Ok(crate::plan::EncodedOutput {
                    bytes,
                    content_type: crate::encode::raster_content_type(raster_fmt),
                    path,
                });
            }

            let (bytes, path) = crate::bbox::render_crs_bbox_style_with_ortho_and_path(
                &ctx,
                &cogs,
                &crate::bbox::BboxRenderRequest {
                    bbox: geobox.bounds(),
                    dst_crs: &geobox.crs,
                    native_preview: false,
                    width: geobox.width,
                    height: geobox.height,
                    poly_mask: None,
                    style: &plan.style,
                    resample: plan.resample,
                    format: raster_fmt,
                    nodata_override: plan.nodata_override,
                    custom_lut: plan.custom_colormap.as_ref(),
                    color_formula: plan.color_formula.as_ref(),
                    return_mask: plan.return_mask,
                    unscale: plan.unscale,
                    ortho: &plan.ortho,
                },
            )
            .await?;
            Ok(crate::plan::EncodedOutput {
                bytes,
                content_type: crate::encode::raster_content_type(raster_fmt),
                path,
            })
        }
    }

    fn point(
        &self,
        lon: f64,
        lat: f64,
        opts: &crate::plan::PointOpts,
    ) -> impl std::future::Future<Output = Result<crate::plan::PointResult, TilerError>>
    + cogzilla_io::MaybeSend {
        let ctx = Arc::clone(&self.ctx);
        let cogs = self.cogs.clone();
        let opts = opts.clone();
        async move {
            if cogs.is_empty() {
                return Err(TilerError::BadRequest(
                    "MultiCogReader requires at least one COG".into(),
                ));
            }
            let Some(norm_lon) = cogzilla_proj::normalize_geographic_lon(lon) else {
                return Err(TilerError::NotFound(format!(
                    "point ({lon}, {lat}) is outside dataset bounds"
                )));
            };
            let futs = cogs.iter().map(|cog| {
                let ctx = Arc::clone(&ctx);
                let cog = Arc::clone(cog);
                let opts = opts.clone();
                async move {
                    let cog = ctx.store.with_nodata(&cog, opts.nodata_override);
                    crate::point_batch::sample_cog_points_at_ifd_with_ortho(
                        &ctx,
                        &cog,
                        &[(norm_lon, lat)],
                        &crate::point_batch::CogPointSampleOptions {
                            ifd_idx: 0,
                            selected_bands_1based: Some(&[1]),
                            resample: cogzilla_kernel::ResampleMode::Nearest,
                            unscale: opts.unscale,
                            nodata_override: None,
                            max_blocks: 0,
                            ortho: &opts.ortho,
                        },
                    )
                    .await
                }
            });
            let results = futures_util::future::try_join_all(futs).await?;
            if results.iter().all(|s| s.blocks_fetched == 0) {
                return Err(TilerError::NotFound(format!(
                    "point ({lon}, {lat}) is outside dataset bounds"
                )));
            }
            let mut values = Vec::with_capacity(results.len());
            let mut band_names = Vec::with_capacity(results.len());
            for (i, sampled) in results.into_iter().enumerate() {
                let val = sampled
                    .values_as_json_rows()
                    .into_iter()
                    .next()
                    .and_then(|row| row.into_iter().next())
                    .and_then(|v| v.as_f64());
                values.push(val);
                let name = sampled
                    .band_names
                    .into_iter()
                    .next()
                    .filter(|s| !s.is_empty() && s != "b1")
                    .unwrap_or_else(|| format!("b{}", i + 1));
                band_names.push(name);
            }
            Ok(crate::plan::PointResult {
                coordinates: [lon, lat],
                values,
                band_names,
            })
        }
    }

    fn statistics(
        &self,
        opts: &crate::plan::DatasetStatsOpts,
    ) -> impl std::future::Future<Output = Result<crate::plan::DatasetStatistics, TilerError>>
    + cogzilla_io::MaybeSend {
        let ctx = Arc::clone(&self.ctx);
        let cogs = self.cogs.clone();
        let opts = opts.clone();
        async move {
            if cogs.is_empty() {
                return Err(TilerError::BadRequest(
                    "MultiCogReader requires at least one COG".into(),
                ));
            }
            let futs = cogs.iter().map(|cog| {
                let ctx = Arc::clone(&ctx);
                let cog = Arc::clone(cog);
                let opts = opts.clone();
                async move {
                    let cog = ctx.store.with_nodata(&cog, opts.nodata_override);
                    crate::statistics::compute_statistics_with_options_and_ortho(
                        &ctx,
                        &cog,
                        opts.max_size,
                        None,
                        opts.unscale,
                        None,
                        &opts.stats,
                        &opts.ortho,
                    )
                    .await
                }
            });
            let results = futures_util::future::try_join_all(futs).await?;
            let mut bands = std::collections::BTreeMap::new();
            for (i, json) in results.into_iter().enumerate() {
                if let Some(obj) = json.as_object()
                    && let Some((_, v)) = obj.iter().next()
                {
                    bands.insert(format!("b{}", i + 1), crate::reader::json_to_band_stats(v));
                }
            }
            Ok(crate::plan::DatasetStatistics { bands })
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use crate::plan::{
        BandSelection, DatasetStatsOpts, PointOpts, ReadOpts, RenderPlan, RenderStyle,
        TilerOutputFormat,
    };
    use crate::reader::DatasetReader;
    use cogzilla_io::MemoryByteStore;
    use cogzilla_tiff::geotiff::{GeoTiffWriteOptions, write_geotiff_typed_f32_chw_with_options};
    use cogzilla_proj::CrsModel;
    use cogzilla_raster::SampleType;
    use cogzilla_tms::GeoBox;

    fn make_single_band_cog(val: f32) -> Vec<u8> {
        let (w, h) = (16u32, 16u32);
        let mut raw = Vec::with_capacity((w * h * 4) as usize);
        for _ in 0..(w * h) {
            raw.extend_from_slice(&val.to_le_bytes());
        }
        write_geotiff_typed_f32_chw_with_options(
            &raw,
            SampleType::Float32,
            None,
            None,
            |v| v,
            cogzilla_tiff::geotiff::GeoTiffGridSpec {
                width: w,
                height: h,
                bbox: [-10.0, 40.0, -9.0, 41.0],
                epsg: 4326,
                return_mask: false,
                options: GeoTiffWriteOptions::default(),
            },
        )
        .to_vec()
    }

    async fn exercise_dataset_reader<R: DatasetReader>(reader: &R, geobox: &GeoBox) {
        let info = reader.info();
        assert_eq!(info.band_count, 3);
        assert_eq!(info.width, 16);
        assert_eq!(info.height, 16);

        let buf = reader
            .read(
                geobox,
                &ReadOpts {
                    bands: BandSelection::All,
                    ..ReadOpts::default()
                },
            )
            .await
            .expect("read");
        assert_eq!(buf.bands(), 3);
        let b0 = buf.band_to_f32(0).expect("b0");
        let b1 = buf.band_to_f32(1).expect("b1");
        let b2 = buf.band_to_f32(2).expect("b2");
        assert!((b0[0] - 10.0).abs() < 1e-3);
        assert!((b1[0] - 20.0).abs() < 1e-3);
        assert!((b2[0] - 30.0).abs() < 1e-3);

        let rendered = reader
            .render(
                geobox,
                &RenderPlan::new(
                    RenderStyle::Rgb {
                        bands_1based: [1, 2, 3],
                        rescale_min: [0.0; 3],
                        rescale_max: [100.0; 3],
                    },
                    TilerOutputFormat::Raster(OutputFormat::Png),
                ),
            )
            .await
            .expect("render");
        assert_eq!(rendered.content_type, "image/png");
        assert!(rendered.bytes.starts_with(b"\x89PNG"));

        let pt = reader
            .point(-9.5, 40.5, &PointOpts::default())
            .await
            .expect("point");
        assert_eq!(pt.values.len(), 3);
        assert!((pt.values[0].unwrap() - 10.0).abs() < 1e-3);
        assert!((pt.values[1].unwrap() - 20.0).abs() < 1e-3);
        assert!((pt.values[2].unwrap() - 30.0).abs() < 1e-3);

        let stats = reader
            .statistics(&DatasetStatsOpts::default())
            .await
            .expect("statistics");
        assert_eq!(stats.bands.len(), 3);
        assert!((stats.bands["b1"].mean.unwrap() - 10.0).abs() < 1e-3);
        assert!((stats.bands["b2"].mean.unwrap() - 20.0).abs() < 1e-3);
        assert!((stats.bands["b3"].mean.unwrap() - 30.0).abs() < 1e-3);
    }

    #[tokio::test]
    async fn multi_cog_reader_implements_dataset_reader() {
        let store = MemoryByteStore::new();
        store.insert("mem://r.tif", make_single_band_cog(10.0));
        store.insert("mem://g.tif", make_single_band_cog(20.0));
        store.insert("mem://b.tif", make_single_band_cog(30.0));

        let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
        let cogs = vec![
            ctx.open_cog("mem://r.tif").await.unwrap(),
            ctx.open_cog("mem://g.tif").await.unwrap(),
            ctx.open_cog("mem://b.tif").await.unwrap(),
        ];
        let reader = MultiCogReader::new(ctx, cogs);
        let geobox = GeoBox::from_bbox([-10.0, 40.0, -9.0, 41.0], CrsModel::Geographic, 8, 8).unwrap();
        exercise_dataset_reader(&reader, &geobox).await;
    }
}
