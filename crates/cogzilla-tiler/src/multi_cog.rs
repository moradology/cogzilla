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
#[cfg(not(target_arch = "wasm32"))]
use crate::cog::BandRequest;
use crate::cog::{TileDispatch, TileRequest, format_float_tile, tile_fetch_range_for_plan};
use crate::context::TilerContext;
use crate::error::TilerError;
use crate::plan::RenderStyle;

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
            && crate::output::select::supports_exact_f64_resample(req.resample)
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
                let mut dtype_rule = crate::array_type::DtypeRule::empty();
                for &band_1 in &b1 {
                    let slot =
                        crate::plan::stack::Band0::from_1based_slot(band_1, cogs.len() as u16)?
                            .as_usize();
                    let cog = &cogs[slot];
                    let st = cog.index.full_res().sample_type;
                    dtype_rule.insert(st);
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
                let kind = dtype_rule.resolve().unwrap_or(cogzilla_raster::SampleType::Float64);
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
                Ok((self.run_heavy_cpu_render(|| {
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
    fn working_mem(&self) -> Option<&Arc<cogzilla_raster::WorkingMemoryBudget>> {
        Some(&self.ctx.working_mem)
    }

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
            crate::plan::grid::ValidatedGrid::try_new(&geobox)?
                .require_north_up("MultiCogReader::read")?;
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
                            "band selection indices must be non-empty".into(),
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
            let _ = crate::output::product::ValidatedProduct::classify(&plan.style, &plan.format)?;
            let cogs: Vec<Arc<OpenedCog>> = cogs
                .iter()
                .map(|c| ctx.store.with_nodata(c, plan.nodata_override))
                .collect();
            let grid = crate::plan::grid::ValidatedGrid::try_new(&geobox)?;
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
                let tile_bbox = grid.require_axis_aligned("MultiCogReader::render(Vector)")?;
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
                            "vector style requires MVT or GeoJSON output format".into(),
                        ));
                    }
                };
                return Ok(crate::plan::EncodedOutput {
                    bytes: Bytes::from(bytes),
                    content_type: plan.format.content_type(),
                    path: crate::plan::RenderPath::FusedCpu,
                });
            }

            let nu_bbox = grid.require_north_up("MultiCogReader::render")?.bbox();
            #[cfg(target_arch = "wasm32")]
            if matches!(plan.format, crate::plan::TilerOutputFormat::GeoTiff(_)) {
                return Err(TilerError::NotImplemented(
                    "GeoTIFF output encoding is not enabled on wasm32".into(),
                ));
            }
            #[cfg(not(target_arch = "wasm32"))]
            if let crate::plan::TilerOutputFormat::GeoTiff(ref gt_opts) = plan.format {
                crate::reader::check_geotiff_render_dims(&geobox)?;
                let epsg = crate::reader::geobox_geotiff_epsg(&geobox)?;
                let (raw, path) = crate::bbox::render_crs_bbox_style_with_ortho_and_path(
                    &ctx,
                    &cogs,
                    &crate::bbox::BboxRenderRequest {
                        bbox: nu_bbox,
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
                    if plan.unscale {
                        None
                    } else {
                        plan.nodata_override
                            .or(cogs[0].index.nodata_f64)
                            .or_else(|| cogs[0].index.nodata.map(f64::from))
                    },
                    |v| v,
                    cogzilla_tiff::geotiff::GeoTiffGridSpec {
                        width: geobox.width,
                        height: geobox.height,
                        bbox: nu_bbox,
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
                        "vector output format requires a vector style".into(),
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
            let folded_style = crate::cog_reader::fold_plan_unscale_for_cogs(
                &plan.style,
                plan.unscale,
                raster_fmt,
                &cogs,
            );
            let eff_style: &RenderStyle = folded_style.as_deref().unwrap_or(&plan.style);
            if fast_check.can_use_fast_path()
                && cogs_share_base_grid(&cogs)
                && let Some(tile) = crate::cog_reader::match_webmercator_xyz_tile(&geobox)
            {
                let dispatch = TileDispatch {
                    tile,
                    tile_size: geobox.width,
                    style: eff_style,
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
                    bbox: nu_bbox,
                    dst_crs: &geobox.crs,
                    native_preview: false,
                    width: geobox.width,
                    height: geobox.height,
                    poly_mask: None,
                    style: eff_style,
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
        let rgba = decode_png_rgba_checked(&rendered.bytes, 8, 8);
        assert_all_opaque(&rgba, "exercise_dataset_reader rgb");
        assert_rgb_close(rgba_pixel(&rgba, 8, 4, 4), [26, 51, 77], 1, "exercise_dataset_reader rgb center");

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

    fn make_single_band_cog_with(
        w: u32,
        h: u32,
        bbox: [f64; 4],
        epsg: u16,
        sample_type: SampleType,
        nodata: Option<f64>,
        val_fn: impl Fn(u32, u32) -> f32,
    ) -> Vec<u8> {
        let mut raw = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                raw.extend_from_slice(&val_fn(x, y).to_le_bytes());
            }
        }
        write_geotiff_typed_f32_chw_with_options(
            &raw,
            sample_type,
            None,
            nodata,
            |v| v,
            cogzilla_tiff::geotiff::GeoTiffGridSpec {
                width: w,
                height: h,
                bbox,
                epsg,
                return_mask: false,
                options: GeoTiffWriteOptions::default(),
            },
        )
        .to_vec()
    }

    fn test_tile() -> cogzilla_proj::TileCoord {
        cogzilla_proj::TileCoord { z: 4, x: 7, y: 6 }
    }

    fn test_tile_bbox_3857() -> [f64; 4] {
        let (minx, miny, maxx, maxy) = tile_bounds_3857(test_tile());
        [minx, miny, maxx, maxy]
    }

    async fn make_3857_stack_fn<F>(
        n_bands: usize,
        val_fn: F,
    ) -> (Arc<TilerContext<MemoryByteStore>>, Vec<Arc<OpenedCog>>)
    where
        F: Fn(usize, u32, u32) -> f32 + Copy,
    {
        let store = MemoryByteStore::new();
        let bbox = test_tile_bbox_3857();
        let mut uris = Vec::with_capacity(n_bands);
        for i in 0..n_bands {
            let uri = format!("mem://band_{i}.tif");
            store.insert(
                uri.clone(),
                make_single_band_cog_with(
                    16,
                    16,
                    bbox,
                    3857,
                    SampleType::Float32,
                    None,
                    move |x, y| val_fn(i, x, y),
                ),
            );
            uris.push(uri);
        }
        let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
        let mut cogs = Vec::with_capacity(uris.len());
        for uri in uris {
            cogs.push(ctx.open_cog(&uri).await.unwrap());
        }
        (ctx, cogs)
    }

    fn decode_png_rgba_checked(bytes: &[u8], expected_w: u32, expected_h: u32) -> Vec<u8> {
        assert!(
            bytes.starts_with(b"\x89PNG\r\n\x1a\n"),
            "expected PNG magic header"
        );
        let (w, h, rgba) = cogzilla_codec::png::decode_png_rgba(bytes)
            .expect("PNG bytes should decode cleanly");
        assert_eq!((w, h), (expected_w, expected_h), "unexpected PNG dimensions");
        assert_eq!(rgba.len(), (expected_w as usize) * (expected_h as usize) * 4);
        rgba
    }

    fn rgba_pixel(rgba: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
        let off = ((y as usize) * (width as usize) + (x as usize)) * 4;
        [rgba[off], rgba[off + 1], rgba[off + 2], rgba[off + 3]]
    }

    fn assert_all_opaque(rgba: &[u8], label: &str) {
        assert!(
            rgba.chunks_exact(4).all(|px| px[3] == 255),
            "{label}: expected all pixels to be opaque (alpha == 255)"
        );
    }

    fn assert_all_grayscale(rgba: &[u8], label: &str) {
        assert!(
            rgba.chunks_exact(4).all(|px| px[0] == px[1] && px[1] == px[2]),
            "{label}: expected grayscale RGB (R == G == B)"
        );
    }

    fn assert_rgb_close(got: [u8; 4], expected: [u8; 3], tol: u8, label: &str) {
        assert_eq!(got[3], 255, "{label}: expected opaque alpha");
        for c in 0..3 {
            let diff = got[c].abs_diff(expected[c]);
            assert!(
                diff <= tol,
                "{label}: channel {c} mismatch: got {got:?}, expected {expected:?} (tol {tol})"
            );
        }
    }

    fn rescale_to_u8(val: f32, min: f32, max: f32) -> u8 {
        (((val - min) / (max - min)).clamp(0.0, 1.0) * 255.0).round() as u8
    }

    fn decode_terrarium_elev(px: [u8; 4]) -> f64 {
        (f64::from(px[0]) * 256.0 + f64::from(px[1]) + f64::from(px[2]) / 256.0) - 32768.0
    }

    async fn make_3857_stack(vals: &[f32]) -> (Arc<TilerContext<MemoryByteStore>>, Vec<Arc<OpenedCog>>) {
        let store = MemoryByteStore::new();
        let bbox = test_tile_bbox_3857();
        let mut uris = Vec::with_capacity(vals.len());
        for (i, &v) in vals.iter().enumerate() {
            let uri = format!("mem://band_{i}.tif");
            store.insert(
                uri.clone(),
                make_single_band_cog_with(16, 16, bbox, 3857, SampleType::Float32, None, move |_, _| v),
            );
            uris.push(uri);
        }
        let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
        let mut cogs = Vec::with_capacity(uris.len());
        for uri in uris {
            cogs.push(ctx.open_cog(&uri).await.unwrap());
        }
        (ctx, cogs)
    }

    fn tile_dispatch<'a>(
        tile: cogzilla_proj::TileCoord,
        tile_size: u32,
        style: &'a RenderStyle,
        resample: cogzilla_kernel::ResampleMode,
        format: OutputFormat,
        unscale: bool,
    ) -> TileDispatch<'a> {
        TileDispatch {
            tile,
            tile_size,
            style,
            resample,
            format,
            unscale,
        }
    }

    #[tokio::test]
    async fn multi_cog_reader_debug_empty_info_and_try_info() {
        let store = MemoryByteStore::new();
        store.insert("mem://a.tif", make_single_band_cog(5.0));
        store.insert("mem://b.tif", make_single_band_cog(15.0));
        let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));

        let empty = MultiCogReader::new(Arc::clone(&ctx), Vec::new());
        assert!(format!("{empty:?}").contains("cog_count: 0"));

        let empty_info = empty.info();
        assert_eq!(empty_info.bounds_wgs84, [-180.0, -90.0, 180.0, 90.0]);
        assert_eq!(empty_info.width, 0);
        assert_eq!(empty_info.height, 0);
        assert_eq!(empty_info.band_count, 0);
        assert!(empty_info.crs.is_none());
        assert!(empty_info.band_descriptions.is_empty());

        let err = empty.try_info().unwrap_err();
        assert!(
            matches!(err, TilerError::BadRequest(ref m) if m.contains("no bands")),
            "unexpected error: {err:?}"
        );

        let cogs = vec![
            ctx.open_cog("mem://a.tif").await.unwrap(),
            ctx.open_cog("mem://b.tif").await.unwrap(),
        ];
        let reader = MultiCogReader::new(ctx, cogs);
        assert!(format!("{reader:?}").contains("cog_count: 2"));

        let info = reader.try_info().expect("try_info");
        assert_eq!(info.band_count, 2);
        assert_eq!(info.width, 16);
        assert_eq!(info.height, 16);
        assert!(info.crs.is_some());
        assert_eq!(info.band_descriptions, vec!["b1".to_string(), "b2".to_string()]);
        assert!(info.bounds_wgs84.iter().all(|v| v.is_finite()));
        assert!(info.bounds_wgs84[1] < info.bounds_wgs84[3]);
    }

    #[tokio::test]
    async fn build_band_meta_handles_empty_in_range_zero_and_out_of_range() {
        let store = MemoryByteStore::new();
        let bbox = [-10.0, 40.0, -9.0, 41.0];
        store.insert(
            "mem://u8.tif",
            make_single_band_cog_with(16, 16, bbox, 4326, SampleType::Uint8, Some(255.0), |_, _| 7.0),
        );
        store.insert(
            "mem://f32.tif",
            make_single_band_cog_with(16, 16, bbox, 4326, SampleType::Float32, Some(-9999.0), |_, _| 3.5),
        );
        let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));

        let empty = MultiCogReader::new(Arc::clone(&ctx), Vec::new());
        let empty_meta = empty.build_band_meta(&[1, 3]);
        assert_eq!(empty_meta.len(), 2);
        assert_eq!(empty_meta[0].name, "b1");
        assert_eq!(empty_meta[1].name, "b3");

        let c0 = ctx.open_cog("mem://u8.tif").await.unwrap();
        let c1 = ctx.open_cog("mem://f32.tif").await.unwrap();
        let cogs = vec![
            ctx.store.with_nodata(&c0, Some(255.0)),
            ctx.store.with_nodata(&c1, Some(-9999.0)),
        ];
        let reader = MultiCogReader::new(ctx, cogs);
        let meta = reader.build_band_meta(&[1, 2, 0, 99]);
        assert_eq!(meta.len(), 4);
        assert_eq!(meta[0].name, "b1");
        assert_eq!(meta[0].source_sample_type, SampleType::Uint8);
        assert_eq!(meta[0].nodata, Some(255.0));
        assert_eq!(meta[1].name, "b2");
        assert_eq!(meta[1].source_sample_type, SampleType::Float32);
        assert_eq!(meta[1].nodata, Some(-9999.0));
        // b1=0 saturates to index 0; b1=99 falls back to first COG.
        assert_eq!(meta[2].name, "b0");
        assert_eq!(meta[2].source_sample_type, SampleType::Uint8);
        assert_eq!(meta[3].name, "b99");
        assert_eq!(meta[3].source_sample_type, SampleType::Uint8);
    }

    #[tokio::test]
    async fn empty_multi_cog_reader_rejects_read_render_point_and_statistics() {
        let store = MemoryByteStore::new();
        let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
        let empty = MultiCogReader::new(ctx, Vec::new());
        let geobox = GeoBox::from_bbox([-10.0, 40.0, -9.0, 41.0], CrsModel::Geographic, 8, 8).unwrap();

        let err = empty.read(&geobox, &ReadOpts::default()).await.unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(ref m) if m.contains("at least one COG")));

        let plan = RenderPlan::new(
            RenderStyle::SingleBand {
                band_1based: 1,
                rescale: (0.0, 100.0),
                colormap: cogzilla_kernel::ColormapName::Grayscale,
            },
            TilerOutputFormat::Raster(OutputFormat::Png),
        );
        let err = empty.render(&geobox, &plan).await.unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(ref m) if m.contains("at least one COG")));

        let err = empty.point(-9.5, 40.5, &PointOpts::default()).await.unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(ref m) if m.contains("at least one COG")));

        let err = empty.statistics(&DatasetStatsOpts::default()).await.unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(ref m) if m.contains("at least one COG")));
    }

    #[tokio::test]
    async fn render_multi_cog_tile_rejects_empty_and_over_16_assets() {
        let store = MemoryByteStore::new();
        let bbox = test_tile_bbox_3857();
        store.insert(
            "mem://one.tif",
            make_single_band_cog_with(16, 16, bbox, 3857, SampleType::Float32, None, |_, _| 1.0),
        );
        let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
        let cog = ctx.open_cog("mem://one.tif").await.unwrap();

        let req = TileRequest {
            tile: test_tile(),
            tile_size: 256,
            bands: BandRequest::Single {
                band_1based: 1,
                rescale: (0.0, 10.0),
                colormap: cogzilla_kernel::ColormapName::Grayscale,
            },
            resample: cogzilla_kernel::ResampleMode::Nearest,
            format: OutputFormat::Png,
            unscale: false,
        };

        let err = ctx.render_multi_cog_tile(&[], &req).await.unwrap_err();
        assert!(
            matches!(err, TilerError::BadRequest(ref m) if m.contains("1..=16") && m.contains("got 0")),
            "unexpected error: {err:?}"
        );

        let too_many: Vec<Arc<OpenedCog>> = (0..17).map(|_| Arc::clone(&cog)).collect();
        let err = ctx.render_multi_cog_tile(&too_many, &req).await.unwrap_err();
        assert!(
            matches!(err, TilerError::BadRequest(ref m) if m.contains("1..=16") && m.contains("got 17")),
            "unexpected error: {err:?}"
        );
    }

    #[tokio::test]
    async fn render_multi_cog_tile_rejects_unsupported_tile_size_for_raster_and_float() {
        let (ctx, cogs) = make_3857_stack(&[10.0, 20.0]).await;
        let style = RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 100.0),
            colormap: cogzilla_kernel::ColormapName::Grayscale,
        };
        let ortho = crate::ortho::OrthoOptions::default();

        for fmt in [OutputFormat::Png, OutputFormat::Npy] {
            let err = ctx
                .render_multi_cog_tile_style_with_ortho_and_path(
                    &cogs,
                    tile_dispatch(
                        test_tile(),
                        128,
                        &style,
                        cogzilla_kernel::ResampleMode::Nearest,
                        fmt,
                        false,
                    ),
                    &ortho,
                )
                .await
                .unwrap_err();
            assert!(
                matches!(err, TilerError::BadRequest(ref m) if m.contains("unsupported tile_size=128")),
                "unexpected error for {fmt:?}: {err:?}"
            );
        }
    }

    #[tokio::test]
    async fn render_multi_cog_tile_rejects_mismatched_grids_and_reexports_work() {
        let store = MemoryByteStore::new();
        let bbox = test_tile_bbox_3857();
        store.insert(
            "mem://g16.tif",
            make_single_band_cog_with(16, 16, bbox, 3857, SampleType::Float32, None, |_, _| 10.0),
        );
        store.insert(
            "mem://g32.tif",
            make_single_band_cog_with(32, 32, bbox, 3857, SampleType::Float32, None, |_, _| 20.0),
        );
        let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
        let c1 = ctx.open_cog("mem://g16.tif").await.unwrap();
        let c2 = ctx.open_cog("mem://g32.tif").await.unwrap();

        assert!(cogs_share_base_grid(&[Arc::clone(&c1), Arc::clone(&c1)]));
        assert!(!cogs_share_base_grid(&[Arc::clone(&c1), Arc::clone(&c2)]));
        assert!(validate_multi_cog_grid(&[Arc::clone(&c1), Arc::clone(&c2)], 0).is_err());

        let reader = MultiCogReader::new(ctx, vec![c1, c2]);
        let req = TileRequest {
            tile: test_tile(),
            tile_size: 256,
            bands: BandRequest::Rgb {
                bands_1based: [1, 2, 1],
                rescale_min: [0.0; 3],
                rescale_max: [100.0; 3],
            },
            resample: cogzilla_kernel::ResampleMode::Nearest,
            format: OutputFormat::Png,
            unscale: false,
        };
        assert!(reader.render_tile(&req).await.is_err());
    }

    #[tokio::test]
    async fn render_multi_cog_tile_single_cog_delegates_and_outside_tile_short_circuits() {
        let (ctx, cogs) = make_3857_stack(&[10.0, 20.0]).await;
        let single_reader = MultiCogReader::new(Arc::clone(&ctx), vec![Arc::clone(&cogs[0])]);
        let req = TileRequest {
            tile: test_tile(),
            tile_size: 256,
            bands: BandRequest::Single {
                band_1based: 1,
                rescale: (0.0, 100.0),
                colormap: cogzilla_kernel::ColormapName::Grayscale,
            },
            resample: cogzilla_kernel::ResampleMode::Nearest,
            format: OutputFormat::Png,
            unscale: false,
        };
        let single_png = single_reader.render_tile(&req).await.expect("single cog delegate");
        let single_rgba = decode_png_rgba_checked(&single_png, 256, 256);
        assert_all_opaque(&single_rgba, "single cog delegate");
        assert_all_grayscale(&single_rgba, "single cog delegate");
        assert_rgb_close(
            rgba_pixel(&single_rgba, 256, 128, 128),
            [26, 26, 26],
            1,
            "single cog delegate center",
        );

        // Tile (4, 0, 0) is far outside tile (4, 7, 6) and should short-circuit to empty tile.
        let before = ctx.stats.empty_short_circuits.load(Ordering::Relaxed);
        let style = RenderStyle::Rgb {
            bands_1based: [1, 2, 1],
            rescale_min: [0.0; 3],
            rescale_max: [100.0; 3],
        };
        let (empty_bytes, path) = ctx
            .render_multi_cog_tile_style_with_ortho_and_path(
                &cogs,
                tile_dispatch(
                    cogzilla_proj::TileCoord { z: 4, x: 0, y: 0 },
                    256,
                    &style,
                    cogzilla_kernel::ResampleMode::Nearest,
                    OutputFormat::Png,
                    false,
                ),
                &crate::ortho::OrthoOptions::default(),
            )
            .await
            .expect("empty short-circuit");
        assert_eq!(path, crate::plan::RenderPath::FusedCpu);
        let empty_rgba = decode_png_rgba_checked(&empty_bytes, 256, 256);
        assert!(
            empty_rgba.chunks_exact(4).all(|px| px[3] == 0),
            "outside tile short-circuit should be fully transparent"
        );
        assert_eq!(
            ctx.stats.empty_short_circuits.load(Ordering::Relaxed),
            before + 1
        );
    }

    #[tokio::test]
    async fn render_multi_cog_tile_exact_raw_f64_and_npy_f64_paths() {
        let store = MemoryByteStore::new();
        let bbox = test_tile_bbox_3857();
        store.insert(
            "mem://u8_a.tif",
            make_single_band_cog_with(16, 16, bbox, 3857, SampleType::Uint8, None, |_, _| 10.0),
        );
        store.insert(
            "mem://u8_b.tif",
            make_single_band_cog_with(16, 16, bbox, 3857, SampleType::Uint8, None, |_, _| 25.0),
        );
        store.insert(
            "mem://f32_c.tif",
            make_single_band_cog_with(16, 16, bbox, 3857, SampleType::Float32, None, |_, _| 42.5),
        );
        let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
        let u8_a = ctx.open_cog("mem://u8_a.tif").await.unwrap();
        let u8_b = ctx.open_cog("mem://u8_b.tif").await.unwrap();
        let f32_c = ctx.open_cog("mem://f32_c.tif").await.unwrap();
        let ortho = crate::ortho::OrthoOptions::default();

        // Heterogeneous stack [UInt8, Float32] -> RawF64 SingleBand(2)
        let hetero = vec![Arc::clone(&u8_a), Arc::clone(&f32_c)];
        let sb_style = RenderStyle::SingleBand {
            band_1based: 2,
            rescale: (0.0, 100.0),
            colormap: cogzilla_kernel::ColormapName::Grayscale,
        };
        let (raw_sb, path) = ctx
            .render_multi_cog_tile_style_with_ortho_and_path(
                &hetero,
                tile_dispatch(
                    test_tile(),
                    256,
                    &sb_style,
                    cogzilla_kernel::ResampleMode::Nearest,
                    OutputFormat::RawF64,
                    false,
                ),
                &ortho,
            )
            .await
            .expect("raw f64 single band");
        assert_eq!(path, crate::plan::RenderPath::FusedCpu);
        assert_eq!(raw_sb.len(), 256 * 256 * 8);
        let center_px = (128 * 256 + 128) * 8;
        let center_val = f64::from_le_bytes(raw_sb[center_px..center_px + 8].try_into().unwrap());
        assert!((center_val - 42.5).abs() < 1e-6);

        // Heterogeneous stack -> RawF64 Rgb([1, 2, 1])
        let rgb_style = RenderStyle::Rgb {
            bands_1based: [1, 2, 1],
            rescale_min: [0.0; 3],
            rescale_max: [100.0; 3],
        };
        let (raw_rgb, _) = ctx
            .render_multi_cog_tile_style_with_ortho_and_path(
                &hetero,
                tile_dispatch(
                    test_tile(),
                    256,
                    &rgb_style,
                    cogzilla_kernel::ResampleMode::Nearest,
                    OutputFormat::RawF64,
                    false,
                ),
                &ortho,
            )
            .await
            .expect("raw f64 rgb");
        let n_px = 256 * 256;
        assert_eq!(raw_rgb.len(), 3 * n_px * 8);
        let b0 = f64::from_le_bytes(raw_rgb[center_px..center_px + 8].try_into().unwrap());
        let b1 = f64::from_le_bytes(
            raw_rgb[(n_px * 8 + center_px)..(n_px * 8 + center_px + 8)]
                .try_into()
                .unwrap(),
        );
        assert!((b0 - 10.0).abs() < 1e-6);
        assert!((b1 - 42.5).abs() < 1e-6);

        // Heterogeneous stack -> NpyF64 MultiBand promotes dtype to <f8
        let mb_style = RenderStyle::MultiBand {
            bands_1based: vec![1, 2],
        };
        let (npy_hetero, _) = ctx
            .render_multi_cog_tile_style_with_ortho_and_path(
                &hetero,
                tile_dispatch(
                    test_tile(),
                    256,
                    &mb_style,
                    cogzilla_kernel::ResampleMode::Nearest,
                    OutputFormat::NpyF64,
                    false,
                ),
                &ortho,
            )
            .await
            .expect("npy f64 hetero");
        assert!(npy_hetero.starts_with(b"\x93NUMPY"));
        let hdr_hetero = String::from_utf8_lossy(&npy_hetero[..128.min(npy_hetero.len())]);
        // Heterogeneous Uint8 + Float32 stack widens via wider_type -> <f4 (#1678)
        assert!(hdr_hetero.contains("<f4"), "expected <f4 header, got: {hdr_hetero}");

        // Homogeneous UInt8 stack -> NpyF64 keeps |u1 dtype
        let homo = vec![u8_a, u8_b];
        let (npy_homo, _) = ctx
            .render_multi_cog_tile_style_with_ortho_and_path(
                &homo,
                tile_dispatch(
                    test_tile(),
                    256,
                    &mb_style,
                    cogzilla_kernel::ResampleMode::Nearest,
                    OutputFormat::NpyF64,
                    false,
                ),
                &ortho,
            )
            .await
            .expect("npy f64 homo");
        assert!(npy_homo.starts_with(b"\x93NUMPY"));
        let hdr_homo = String::from_utf8_lossy(&npy_homo[..128.min(npy_homo.len())]);
        assert!(hdr_homo.contains("|u1"), "expected |u1 header, got: {hdr_homo}");
    }

    #[tokio::test]
    async fn render_multi_cog_tile_float_format_fallback_npy_and_cubic_raw_f64() {
        let (ctx, cogs) = make_3857_stack(&[12.0, 24.0]).await;
        let ortho = crate::ortho::OrthoOptions::default();
        let style = RenderStyle::Rgb {
            bands_1based: [1, 2, 1],
            rescale_min: [0.0; 3],
            rescale_max: [100.0; 3],
        };

        let (npy, path) = ctx
            .render_multi_cog_tile_style_with_ortho_and_path(
                &cogs,
                tile_dispatch(
                    test_tile(),
                    256,
                    &style,
                    cogzilla_kernel::ResampleMode::Nearest,
                    OutputFormat::Npy,
                    false,
                ),
                &ortho,
            )
            .await
            .expect("npy fallback");
        assert_eq!(path, crate::plan::RenderPath::FusedCpu);
        assert!(npy.starts_with(b"\x93NUMPY"));

        // Cubic resample bypasses the exact f64 fast path and uses RawF32 -> format_float_tile.
        let (raw_f64, _) = ctx
            .render_multi_cog_tile_style_with_ortho_and_path(
                &cogs,
                tile_dispatch(
                    test_tile(),
                    256,
                    &style,
                    cogzilla_kernel::ResampleMode::Cubic,
                    OutputFormat::RawF64,
                    false,
                ),
                &ortho,
            )
            .await
            .expect("cubic raw f64 fallback");
        assert_eq!(raw_f64.len(), 3 * 256 * 256 * 8);
    }

    #[tokio::test]
    async fn render_multi_cog_tile_single_rgb_sar_rgb_and_lupton_rgb() {
        // Spatially varying, X/Y-asymmetric 3-band fixture so flips, transposes,
        // and channel swaps all fail pixel verification. Values stay in (0.004, 0.70)
        // so SingleBand, Rgb, SarRgb (dB), and LuptonRgb all remain unsaturated.
        let band_val = |b: usize, x: u32, y: u32| -> f32 {
            let (xf, yf) = (x as f32, y as f32);
            match b {
                0 => 0.02 + 0.04 * xf + 0.005 * yf,
                1 => 0.004 + 0.002 * xf + 0.006 * yf,
                _ => 0.05 + 0.01 * xf + 0.03 * yf,
            }
        };
        let (ctx, cogs) = make_3857_stack_fn(3, band_val).await;
        let ortho = crate::ortho::OrthoOptions::default();
        // Asymmetric interior source pixel centers -> output pixel (sx*16+8, sy*16+8).
        let probes: [(u32, u32); 4] = [(2, 3), (13, 3), (2, 12), (13, 12)];

        let render_png = |style: RenderStyle| {
            let ctx = Arc::clone(&ctx);
            let cogs = cogs.clone();
            let ortho = ortho.clone();
            async move {
                let (bytes, path) = ctx
                    .render_multi_cog_tile_style_with_ortho_and_path(
                        &cogs,
                        tile_dispatch(
                            test_tile(),
                            256,
                            &style,
                            cogzilla_kernel::ResampleMode::Nearest,
                            OutputFormat::Png,
                            false,
                        ),
                        &ortho,
                    )
                    .await
                    .unwrap_or_else(|e| panic!("style {style:?} failed: {e:?}"));
                assert!(
                    matches!(
                        path,
                        crate::plan::RenderPath::FusedCpu | crate::plan::RenderPath::Gpu
                    ),
                    "unexpected render path: {path:?}"
                );
                decode_png_rgba_checked(&bytes, 256, 256)
            }
        };

        // 1. SingleBand (Viridis colormap on band 2)
        let viridis_rgba = render_png(RenderStyle::SingleBand {
            band_1based: 2,
            rescale: (0.0, 0.15),
            colormap: cogzilla_kernel::ColormapName::Viridis,
        })
        .await;
        assert_all_opaque(&viridis_rgba, "SingleBand Viridis");
        assert!(
            viridis_rgba
                .chunks_exact(4)
                .any(|px| px[0] != px[1] || px[1] != px[2]),
            "SingleBand Viridis should produce non-grayscale RGB pixels"
        );
        let viridis_lut = cogzilla_kernel::ColormapName::Viridis.lut();
        for (sx, sy) in probes {
            let idx = rescale_to_u8(band_val(1, sx, sy), 0.0, 0.15) as usize;
            let got = rgba_pixel(&viridis_rgba, 256, sx * 16 + 8, sy * 16 + 8);
            assert_rgb_close(
                got,
                viridis_lut.rgb[idx],
                2,
                &format!("SingleBand Viridis at ({sx},{sy})"),
            );
        }
        assert_ne!(
            rgba_pixel(&viridis_rgba, 256, 13 * 16 + 8, 3 * 16 + 8),
            rgba_pixel(&viridis_rgba, 256, 2 * 16 + 8, 12 * 16 + 8),
            "SingleBand Viridis must vary asymmetrically between (13,3) and (2,12)"
        );

        // 2. SingleBand (Grayscale on band 2) for colormap contrast
        let gray_rgba = render_png(RenderStyle::SingleBand {
            band_1based: 2,
            rescale: (0.0, 0.15),
            colormap: cogzilla_kernel::ColormapName::Grayscale,
        })
        .await;
        assert_all_opaque(&gray_rgba, "SingleBand Grayscale");
        assert_all_grayscale(&gray_rgba, "SingleBand Grayscale");
        for (sx, sy) in probes {
            let g = rescale_to_u8(band_val(1, sx, sy), 0.0, 0.15);
            let got = rgba_pixel(&gray_rgba, 256, sx * 16 + 8, sy * 16 + 8);
            assert_rgb_close(
                got,
                [g, g, g],
                1,
                &format!("SingleBand Grayscale at ({sx},{sy})"),
            );
        }

        // 3. Rgb ([1, 2, 3])
        let rgb_rgba = render_png(RenderStyle::Rgb {
            bands_1based: [1, 2, 3],
            rescale_min: [0.0; 3],
            rescale_max: [1.0, 0.15, 0.8],
        })
        .await;
        assert_all_opaque(&rgb_rgba, "Rgb");
        for (sx, sy) in probes {
            let expected = [
                rescale_to_u8(band_val(0, sx, sy), 0.0, 1.0),
                rescale_to_u8(band_val(1, sx, sy), 0.0, 0.15),
                rescale_to_u8(band_val(2, sx, sy), 0.0, 0.8),
            ];
            let got = rgba_pixel(&rgb_rgba, 256, sx * 16 + 8, sy * 16 + 8);
            assert_rgb_close(got, expected, 1, &format!("Rgb at ({sx},{sy})"));
        }

        // 4. SarRgb ([1, 2] -> VV dB, VH dB, VV_dB - VH_dB)
        let sar_min = [-25.0, -30.0, -5.0];
        let sar_max = [0.0, -5.0, 15.0];
        let sar_rgba = render_png(RenderStyle::SarRgb {
            bands_1based: [1, 2],
            rescale_min: sar_min,
            rescale_max: sar_max,
        })
        .await;
        assert_all_opaque(&sar_rgba, "SarRgb");
        for (sx, sy) in probes {
            let vv_db = 10.0 * band_val(0, sx, sy).log10();
            let vh_db = 10.0 * band_val(1, sx, sy).log10();
            let expected = [
                rescale_to_u8(vv_db, sar_min[0], sar_max[0]),
                rescale_to_u8(vh_db, sar_min[1], sar_max[1]),
                rescale_to_u8(vv_db - vh_db, sar_min[2], sar_max[2]),
            ];
            let got = rgba_pixel(&sar_rgba, 256, sx * 16 + 8, sy * 16 + 8);
            assert!(
                got[0] > 0 && got[0] < 255 && got[1] > 0 && got[1] < 255 && got[2] > 0 && got[2] < 255,
                "SarRgb at ({sx},{sy}) should be unsaturated, got {got:?}"
            );
            assert_rgb_close(got, expected, 2, &format!("SarRgb at ({sx},{sy})"));
        }

        // 5. LuptonRgb ([1, 2, 3])
        let lupton_params = cogzilla_kernel::LuptonParams::default();
        let lupton_rgba = render_png(RenderStyle::LuptonRgb {
            bands_1based: [1, 2, 3],
            params: lupton_params,
        })
        .await;
        assert_all_opaque(&lupton_rgba, "LuptonRgb");
        for (sx, sy) in probes {
            let expected = cogzilla_kernel::lupton_rgb_u8(
                band_val(0, sx, sy),
                band_val(1, sx, sy),
                band_val(2, sx, sy),
                &lupton_params,
            );
            let got = rgba_pixel(&lupton_rgba, 256, sx * 16 + 8, sy * 16 + 8);
            assert_rgb_close(got, expected, 2, &format!("LuptonRgb at ({sx},{sy})"));
        }

        // All five styles must produce pairwise distinct decoded RGBA images.
        let outputs: [(&str, &[u8]); 5] = [
            ("SingleBand Viridis", &viridis_rgba),
            ("SingleBand Grayscale", &gray_rgba),
            ("Rgb", &rgb_rgba),
            ("SarRgb", &sar_rgba),
            ("LuptonRgb", &lupton_rgba),
        ];
        for i in 0..outputs.len() {
            for j in (i + 1)..outputs.len() {
                assert_ne!(
                    outputs[i].1, outputs[j].1,
                    "{} and {} should produce distinct rendered pixels",
                    outputs[i].0, outputs[j].0
                );
            }
        }
    }

    #[tokio::test]
    async fn render_multi_cog_tile_spectral_and_expr_vm_math() {
        let band_val = |b: usize, x: u32, y: u32| -> f32 {
            let (xf, yf) = (x as f32, y as f32);
            match b {
                0 => 10.0 + 3.0 * xf + 1.0 * yf,
                _ => 20.0 + 1.0 * xf + 4.0 * yf,
            }
        };
        let (ctx, cogs) = make_3857_stack_fn(2, band_val).await;
        let ortho = crate::ortho::OrthoOptions::default();
        let probes: [(u32, u32); 4] = [(2, 3), (13, 3), (2, 12), (13, 12)];

        let spectral = RenderStyle::Spectral {
            expr: cogzilla_kernel::SpectralExpr::NormalizedDiff,
            bands_1based: [2, 1, 0, 0],
            rescale: (-1.0, 1.0),
            colormap: cogzilla_kernel::ColormapName::Viridis,
        };
        let (spec_png, path) = ctx
            .render_multi_cog_tile_style_with_ortho_and_path(
                &cogs,
                tile_dispatch(
                    test_tile(),
                    256,
                    &spectral,
                    cogzilla_kernel::ResampleMode::Nearest,
                    OutputFormat::Png,
                    false,
                ),
                &ortho,
            )
            .await
            .expect("spectral ndvi");
        assert!(
            matches!(
                path,
                crate::plan::RenderPath::FusedCpu | crate::plan::RenderPath::Gpu
            ),
            "unexpected render path: {path:?}"
        );
        let spec_rgba = decode_png_rgba_checked(&spec_png, 256, 256);
        assert_all_opaque(&spec_rgba, "Spectral NormalizedDiff");
        assert!(
            spec_rgba
                .chunks_exact(4)
                .any(|px| px[0] != px[1] || px[1] != px[2]),
            "Spectral Viridis should produce non-grayscale RGB"
        );
        let viridis_lut = cogzilla_kernel::ColormapName::Viridis.lut();
        for (sx, sy) in probes {
            let b1 = band_val(0, sx, sy);
            let b2 = band_val(1, sx, sy);
            let ndvi = (b2 - b1) / (b2 + b1);
            let idx = rescale_to_u8(ndvi, -1.0, 1.0) as usize;
            let got = rgba_pixel(&spec_rgba, 256, sx * 16 + 8, sy * 16 + 8);
            assert_rgb_close(
                got,
                viridis_lut.rgb[idx],
                2,
                &format!("Spectral NormalizedDiff at ({sx},{sy})"),
            );
        }

        let prog = ExprProgram::compile("(b2 - b1) / (b2 + b1)").expect("compile expr");
        let expr_style = RenderStyle::ExprVm {
            prog,
            rescale: (-1.0, 1.0),
            colormap: cogzilla_kernel::ColormapName::Grayscale,
        };
        let (raw, _) = ctx
            .render_multi_cog_tile_style_with_ortho_and_path(
                &cogs,
                tile_dispatch(
                    test_tile(),
                    256,
                    &expr_style,
                    cogzilla_kernel::ResampleMode::Nearest,
                    OutputFormat::RawF32,
                    false,
                ),
                &ortho,
            )
            .await
            .expect("expr vm raw f32");
        assert_eq!(raw.len(), 256 * 256 * 4);
        for (sx, sy) in probes {
            let px = (sy * 16 + 8) as usize * 256 + (sx * 16 + 8) as usize;
            let off = px * 4;
            let v = f32::from_le_bytes(raw[off..off + 4].try_into().unwrap());
            let b1 = band_val(0, sx, sy);
            let b2 = band_val(1, sx, sy);
            let expected = (b2 - b1) / (b2 + b1);
            assert!(
                (v - expected).abs() < 1e-4,
                "ExprVm RawF32 at ({sx},{sy}): expected {expected}, got {v}"
            );
        }

        let (expr_png, _) = ctx
            .render_multi_cog_tile_style_with_ortho_and_path(
                &cogs,
                tile_dispatch(
                    test_tile(),
                    256,
                    &expr_style,
                    cogzilla_kernel::ResampleMode::Nearest,
                    OutputFormat::Png,
                    false,
                ),
                &ortho,
            )
            .await
            .expect("expr vm png");
        let expr_rgba = decode_png_rgba_checked(&expr_png, 256, 256);
        assert_all_opaque(&expr_rgba, "ExprVm Grayscale");
        assert_all_grayscale(&expr_rgba, "ExprVm Grayscale");
        assert_ne!(
            expr_rgba, spec_rgba,
            "Grayscale ExprVm and Viridis Spectral PNGs must differ"
        );
        for (sx, sy) in probes {
            let b1 = band_val(0, sx, sy);
            let b2 = band_val(1, sx, sy);
            let g = rescale_to_u8((b2 - b1) / (b2 + b1), -1.0, 1.0);
            let got = rgba_pixel(&expr_rgba, 256, sx * 16 + 8, sy * 16 + 8);
            assert_rgb_close(
                got,
                [g, g, g],
                1,
                &format!("ExprVm Grayscale at ({sx},{sy})"),
            );
        }
    }

    #[tokio::test]
    async fn render_multi_cog_tile_dem_terrain_and_speckle_with_and_without_math() {
        let dem1_val = |x: u32, y: u32| -> f32 { 100.0 + (x * 5 + y * 3) as f32 };
        let dem2_val = |x: u32, y: u32| -> f32 { 50.0 + (x * 2 + y * 4) as f32 };
        let store = MemoryByteStore::new();
        let bbox = test_tile_bbox_3857();
        store.insert(
            "mem://dem1.tif",
            make_single_band_cog_with(16, 16, bbox, 3857, SampleType::Float32, None, dem1_val),
        );
        store.insert(
            "mem://dem2.tif",
            make_single_band_cog_with(16, 16, bbox, 3857, SampleType::Float32, None, dem2_val),
        );
        let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
        let cogs = vec![
            ctx.open_cog("mem://dem1.tif").await.unwrap(),
            ctx.open_cog("mem://dem2.tif").await.unwrap(),
        ];
        let ortho = crate::ortho::OrthoOptions::default();
        let add_prog = ExprProgram::compile("b1 + b2").expect("compile b1+b2");
        // Scale z_factor so the linear ramps produce nontrivial (~35..55 deg) slopes at zoom 4.
        let z_factor = 20_000.0_f32;
        let probes: [(u32, u32); 4] = [(2, 3), (13, 3), (2, 12), (13, 12)];

        let render_png = |style: RenderStyle| {
            let ctx = Arc::clone(&ctx);
            let cogs = cogs.clone();
            let ortho = ortho.clone();
            async move {
                let (bytes, path) = ctx
                    .render_multi_cog_tile_style_with_ortho_and_path(
                        &cogs,
                        tile_dispatch(
                            test_tile(),
                            256,
                            &style,
                            cogzilla_kernel::ResampleMode::Bilinear,
                            OutputFormat::Png,
                            false,
                        ),
                        &ortho,
                    )
                    .await
                    .unwrap_or_else(|e| panic!("style {style:?} failed: {e:?}"));
                assert!(
                    matches!(
                        path,
                        crate::plan::RenderPath::FusedCpu | crate::plan::RenderPath::Gpu
                    ),
                    "unexpected render path: {path:?}"
                );
                decode_png_rgba_checked(&bytes, 256, 256)
            }
        };

        // 1. Dem::Hillshade (NW sun at 315 deg illuminates NW-facing slope z = 100 + 5x + 3y
        //    more brightly than SE sun at 135 deg).
        let hs_nw = render_png(RenderStyle::Dem {
            band_1based: 1,
            algorithm: cogzilla_kernel::DemAlgorithm::Hillshade {
                azimuth_deg: 315.0,
                altitude_deg: 45.0,
                z_factor,
            },
            rescale: (0.0, 255.0),
            colormap: cogzilla_kernel::ColormapName::Grayscale,
            math: None,
        })
        .await;
        let hs_se = render_png(RenderStyle::Dem {
            band_1based: 1,
            algorithm: cogzilla_kernel::DemAlgorithm::Hillshade {
                azimuth_deg: 135.0,
                altitude_deg: 45.0,
                z_factor,
            },
            rescale: (0.0, 255.0),
            colormap: cogzilla_kernel::ColormapName::Grayscale,
            math: None,
        })
        .await;
        assert_all_opaque(&hs_nw, "Dem::Hillshade NW");
        assert_all_grayscale(&hs_nw, "Dem::Hillshade NW");
        assert_all_opaque(&hs_se, "Dem::Hillshade SE");
        assert_all_grayscale(&hs_se, "Dem::Hillshade SE");
        let hs_nw_center = rgba_pixel(&hs_nw, 256, 128, 128)[0];
        let hs_se_center = rgba_pixel(&hs_se, 256, 128, 128)[0];
        assert!(
            hs_nw_center > 200 && hs_se_center < 140 && hs_nw_center > hs_se_center + 80,
            "expected NW sun ({hs_nw_center}) to strongly illuminate NW-facing slope vs SE sun ({hs_se_center})"
        );

        // 2. Dem::Slope with math: None vs math: Some(b1 + b2)
        let slope_none = render_png(RenderStyle::Dem {
            band_1based: 1,
            algorithm: cogzilla_kernel::DemAlgorithm::Slope { z_factor },
            rescale: (0.0, 90.0),
            colormap: cogzilla_kernel::ColormapName::Grayscale,
            math: None,
        })
        .await;
        let slope_math = render_png(RenderStyle::Dem {
            band_1based: 1,
            algorithm: cogzilla_kernel::DemAlgorithm::Slope { z_factor },
            rescale: (0.0, 90.0),
            colormap: cogzilla_kernel::ColormapName::Grayscale,
            math: Some(add_prog.clone()),
        })
        .await;
        assert_all_opaque(&slope_none, "Dem::Slope math=None");
        assert_all_grayscale(&slope_none, "Dem::Slope math=None");
        assert_all_opaque(&slope_math, "Dem::Slope math=b1+b2");
        assert_all_grayscale(&slope_math, "Dem::Slope math=b1+b2");
        // Analytical slope on the linear plane at interior pixel (128, 128):
        let src_px_m = (bbox[2] - bbox[0]) / 16.0;
        let expected_slope_deg = |dx: f64, dy: f64| -> f32 {
            let gx = (dx / src_px_m) * f64::from(z_factor);
            let gy = (dy / src_px_m) * f64::from(z_factor);
            gx.hypot(gy).atan().to_degrees() as f32
        };
        let exp_slope_none = rescale_to_u8(expected_slope_deg(5.0, 3.0), 0.0, 90.0);
        let exp_slope_math = rescale_to_u8(expected_slope_deg(7.0, 7.0), 0.0, 90.0);
        let got_slope_none = rgba_pixel(&slope_none, 256, 128, 128);
        let got_slope_math = rgba_pixel(&slope_math, 256, 128, 128);
        assert_rgb_close(
            got_slope_none,
            [exp_slope_none; 3],
            3,
            "Dem::Slope math=None center",
        );
        assert_rgb_close(
            got_slope_math,
            [exp_slope_math; 3],
            3,
            "Dem::Slope math=b1+b2 center",
        );
        assert!(
            got_slope_math[0] > got_slope_none[0] + 20,
            "b1+b2 slope ({}) should be steeper than b1 slope ({})",
            got_slope_math[0],
            got_slope_none[0]
        );

        // 3. Terrain::Terrarium (math: None) -> decoded elevation matches dem1(sx, sy)
        let terr_none = render_png(RenderStyle::Terrain {
            band_1based: 1,
            algorithm: cogzilla_kernel::DemAlgorithm::Terrarium { nodata_height: None },
            math: None,
        })
        .await;
        assert_all_opaque(&terr_none, "Terrain::Terrarium math=None");
        for (sx, sy) in probes {
            let px = rgba_pixel(&terr_none, 256, sx * 16 + 8, sy * 16 + 8);
            let elev = decode_terrarium_elev(px);
            let expected = f64::from(dem1_val(sx, sy));
            assert!(
                (elev - expected).abs() < 0.5,
                "Terrarium math=None at ({sx},{sy}): decoded {elev:.3}m, expected {expected:.3}m"
            );
        }
        let e_tl = decode_terrarium_elev(rgba_pixel(&terr_none, 256, 2 * 16 + 8, 3 * 16 + 8));
        let e_tr = decode_terrarium_elev(rgba_pixel(&terr_none, 256, 13 * 16 + 8, 3 * 16 + 8));
        let e_bl = decode_terrarium_elev(rgba_pixel(&terr_none, 256, 2 * 16 + 8, 12 * 16 + 8));
        assert!(
            (e_tr - e_tl) > (e_bl - e_tl) + 20.0,
            "Terrarium gradient must be steeper along X ({:.1}) than Y ({:.1})",
            e_tr - e_tl,
            e_bl - e_tl
        );

        // 4. Terrain::Terrarium (math: Some(b1 + b2)) -> decoded elevation matches dem1 + dem2
        let terr_math = render_png(RenderStyle::Terrain {
            band_1based: 1,
            algorithm: cogzilla_kernel::DemAlgorithm::Terrarium { nodata_height: None },
            math: Some(add_prog),
        })
        .await;
        assert_all_opaque(&terr_math, "Terrain::Terrarium math=b1+b2");
        assert_ne!(
            terr_math, terr_none,
            "Terrarium with math=b1+b2 must differ from math=None"
        );
        for (sx, sy) in probes {
            let px = rgba_pixel(&terr_math, 256, sx * 16 + 8, sy * 16 + 8);
            let elev = decode_terrarium_elev(px);
            let expected = f64::from(dem1_val(sx, sy) + dem2_val(sx, sy));
            assert!(
                (elev - expected).abs() < 0.5,
                "Terrarium math=b1+b2 at ({sx},{sy}): decoded {elev:.3}m, expected {expected:.3}m"
            );
        }

        // 5. Speckle::Lee on band 1 (smooth ramp -> Lee filter tracks local mean)
        let speckle = render_png(RenderStyle::Speckle {
            bands_1based: vec![1],
            algorithm: cogzilla_kernel::SpeckleAlgorithm::Lee {
                window: 3,
                looks: 4.0,
                to_db: false,
            },
            post: None,
            rescale_min: [0.0; 3],
            rescale_max: [300.0; 3],
            colormap: cogzilla_kernel::ColormapName::Grayscale,
        })
        .await;
        assert_all_opaque(&speckle, "Speckle::Lee");
        assert_all_grayscale(&speckle, "Speckle::Lee");
        for (sx, sy) in probes {
            let expected = rescale_to_u8(dem1_val(sx, sy), 0.0, 300.0);
            let got = rgba_pixel(&speckle, 256, sx * 16 + 8, sy * 16 + 8);
            assert_rgb_close(
                got,
                [expected; 3],
                4,
                &format!("Speckle::Lee at ({sx},{sy})"),
            );
        }
        let sp_tl = rgba_pixel(&speckle, 256, 2 * 16 + 8, 3 * 16 + 8)[0];
        let sp_tr = rgba_pixel(&speckle, 256, 13 * 16 + 8, 3 * 16 + 8)[0];
        let sp_bl = rgba_pixel(&speckle, 256, 2 * 16 + 8, 12 * 16 + 8)[0];
        assert!(
            sp_tr > sp_tl + 35 && sp_bl > sp_tl + 15 && sp_tr > sp_bl + 15,
            "Speckle::Lee must preserve asymmetric X/Y ramp (tl={sp_tl}, tr={sp_tr}, bl={sp_bl})"
        );

        // Up-front validation of out-of-range math band in Dem and Terrain.
        let bad_prog = ExprProgram::compile("b9").expect("compile b9");
        for bad_style in [
            RenderStyle::Dem {
                band_1based: 1,
                algorithm: cogzilla_kernel::DemAlgorithm::Slope { z_factor: 1.0 },
                rescale: (0.0, 90.0),
                colormap: cogzilla_kernel::ColormapName::Grayscale,
                math: Some(bad_prog.clone()),
            },
            RenderStyle::Terrain {
                band_1based: 1,
                algorithm: cogzilla_kernel::DemAlgorithm::Terrarium { nodata_height: None },
                math: Some(bad_prog),
            },
        ] {
            let err = ctx
                .render_multi_cog_tile_style_with_ortho_and_path(
                    &cogs,
                    tile_dispatch(
                        test_tile(),
                        256,
                        &bad_style,
                        cogzilla_kernel::ResampleMode::Nearest,
                        OutputFormat::Png,
                        false,
                    ),
                    &ortho,
                )
                .await
                .unwrap_err();
            assert!(
                matches!(err, TilerError::BadRequest(ref m) if m.contains("out of range")),
                "unexpected error: {err:?}"
            );
        }
    }

    #[tokio::test]
    async fn render_multi_cog_tile_rejects_out_of_range_bands_and_bbox_only_styles() {
        let (ctx, cogs) = make_3857_stack(&[10.0, 20.0]).await;
        let ortho = crate::ortho::OrthoOptions::default();

        let bad_band_styles = vec![
            RenderStyle::SingleBand {
                band_1based: 0,
                rescale: (0.0, 100.0),
                colormap: cogzilla_kernel::ColormapName::Grayscale,
            },
            RenderStyle::SingleBand {
                band_1based: 5,
                rescale: (0.0, 100.0),
                colormap: cogzilla_kernel::ColormapName::Grayscale,
            },
            RenderStyle::Rgb {
                bands_1based: [1, 2, 3],
                rescale_min: [0.0; 3],
                rescale_max: [100.0; 3],
            },
            RenderStyle::SarRgb {
                bands_1based: [1, 4],
                rescale_min: [-25.0; 3],
                rescale_max: [0.0; 3],
            },
            RenderStyle::LuptonRgb {
                bands_1based: [1, 2, 3],
                params: cogzilla_kernel::LuptonParams::default(),
            },
            RenderStyle::Spectral {
                expr: cogzilla_kernel::SpectralExpr::NormalizedDiff,
                bands_1based: [1, 3, 0, 0],
                rescale: (-1.0, 1.0),
                colormap: cogzilla_kernel::ColormapName::Grayscale,
            },
            RenderStyle::ExprVm {
                prog: ExprProgram::compile("b3").unwrap(),
                rescale: (0.0, 1.0),
                colormap: cogzilla_kernel::ColormapName::Grayscale,
            },
            RenderStyle::Speckle {
                bands_1based: vec![3],
                algorithm: cogzilla_kernel::SpeckleAlgorithm::Lee {
                    window: 3,
                    looks: 1.0,
                    to_db: false,
                },
                post: None,
                rescale_min: [0.0; 3],
                rescale_max: [1.0; 3],
                colormap: cogzilla_kernel::ColormapName::Grayscale,
            },
            RenderStyle::Complex {
                band_1based: 3,
                mode: cogzilla_kernel::ComplexMode::Amplitude,
                rescale: (0.0, 1.0),
                colormap: cogzilla_kernel::ColormapName::Grayscale,
            },
            RenderStyle::ComplexCoherence {
                bands_1based: [1, 3],
                window: 3,
                rescale: (0.0, 1.0),
                colormap: cogzilla_kernel::ColormapName::Grayscale,
            },
        ];

        for style in bad_band_styles {
            let err = ctx
                .render_multi_cog_tile_style_with_ortho_and_path(
                    &cogs,
                    tile_dispatch(
                        test_tile(),
                        256,
                        &style,
                        cogzilla_kernel::ResampleMode::Nearest,
                        OutputFormat::Png,
                        false,
                    ),
                    &ortho,
                )
                .await
                .unwrap_err();
            assert!(
                matches!(err, TilerError::BadRequest(ref m) if m.contains("out of range")),
                "expected out-of-range error for {style:?}, got {err:?}"
            );
        }

        let p = ExprProgram::compile("b1").unwrap();
        let bbox_only_styles = vec![
            RenderStyle::ExprRgb {
                progs: [p.clone(), p.clone(), p.clone()],
                rescale_min: [0.0; 3],
                rescale_max: [100.0; 3],
            },
            RenderStyle::ExprMulti { progs: vec![p] },
            RenderStyle::Pansharpen {
                bands_1based: [1, 2, 1, 2, 0],
                band_count: 4,
                params: cogzilla_kernel::PansharpenParams::default(),
                ms_resample: cogzilla_kernel::ResampleMode::Bilinear,
                rescale_min: [0.0; 3],
                rescale_max: [100.0; 3],
            },
            RenderStyle::MultiBand {
                bands_1based: vec![1, 2],
            },
            RenderStyle::Vector {
                band_1based: 1,
                math: None,
                mode: crate::plan::VectorExtractMode::Contours,
                spec: crate::plan::ContourExtractSpec::default(),
                mvt_extent: 4096,
                mvt_buffer: 64,
                corner_lattice: false,
            },
        ];

        for style in bbox_only_styles {
            let err = ctx
                .render_multi_cog_tile_style_with_ortho_and_path(
                    &cogs,
                    tile_dispatch(
                        test_tile(),
                        256,
                        &style,
                        cogzilla_kernel::ResampleMode::Nearest,
                        OutputFormat::Png,
                        false,
                    ),
                    &ortho,
                )
                .await
                .unwrap_err();
            assert!(
                matches!(err, TilerError::BadRequest(ref m) if m.contains("bbox/vector pipeline")),
                "expected bbox/vector error for {style:?}, got {err:?}"
            );
        }
    }

    #[tokio::test]
    async fn read_supports_indices_single_expr_expr_multi_speckle_pansharpen_and_nodata() {
        let store = MemoryByteStore::new();
        store.insert("mem://b1.tif", make_single_band_cog(10.0));
        store.insert("mem://b2.tif", make_single_band_cog(23.0));
        store.insert("mem://b3.tif", make_single_band_cog(30.0));
        store.insert("mem://b4.tif", make_single_band_cog(40.0));
        let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
        let cogs = vec![
            ctx.open_cog("mem://b1.tif").await.unwrap(),
            ctx.open_cog("mem://b2.tif").await.unwrap(),
            ctx.open_cog("mem://b3.tif").await.unwrap(),
            ctx.open_cog("mem://b4.tif").await.unwrap(),
        ];
        let geobox = GeoBox::from_bbox([-10.0, 40.0, -9.0, 41.0], CrsModel::Geographic, 8, 8).unwrap();

        // Single-COG reader with BandSelection::All hits SingleBand branch.
        let single_reader = MultiCogReader::new(Arc::clone(&ctx), vec![Arc::clone(&cogs[0])]);
        let buf_single = single_reader
            .read(&geobox, &ReadOpts::default())
            .await
            .expect("single band all");
        assert_eq!(buf_single.bands(), 1);
        assert!((buf_single.band_to_f32(0).unwrap()[0] - 10.0).abs() < 1e-3);

        let reader = MultiCogReader::new(ctx, cogs);

        // Empty Indices -> BadRequest
        let err = reader
            .read(
                &geobox,
                &ReadOpts {
                    bands: BandSelection::Indices(Vec::new()),
                    ..ReadOpts::default()
                },
            )
            .await
            .unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(ref m) if m.contains("non-empty")));

        // Single index -> SingleBand branch
        let buf_idx1 = reader
            .read(
                &geobox,
                &ReadOpts {
                    bands: BandSelection::Indices(vec![2]),
                    ..ReadOpts::default()
                },
            )
            .await
            .expect("single index");
        assert_eq!(buf_idx1.bands(), 1);
        assert!((buf_idx1.band_to_f32(0).unwrap()[0] - 23.0).abs() < 1e-3);

        // Reordered subset -> MultiBand branch
        let buf_idx2 = reader
            .read(
                &geobox,
                &ReadOpts {
                    bands: BandSelection::Indices(vec![3, 1]),
                    ..ReadOpts::default()
                },
            )
            .await
            .expect("reordered indices");
        assert_eq!(buf_idx2.bands(), 2);
        assert_eq!(buf_idx2.band_meta[0].name, "b3");
        assert_eq!(buf_idx2.band_meta[1].name, "b1");
        assert!((buf_idx2.band_to_f32(0).unwrap()[0] - 30.0).abs() < 1e-3);
        assert!((buf_idx2.band_to_f32(1).unwrap()[0] - 10.0).abs() < 1e-3);

        // Expr
        let buf_expr = reader
            .read(
                &geobox,
                &ReadOpts {
                    bands: BandSelection::Expr(ExprProgram::compile("b2 - b1").unwrap()),
                    ..ReadOpts::default()
                },
            )
            .await
            .expect("expr read");
        assert_eq!(buf_expr.bands(), 1);
        assert_eq!(buf_expr.band_meta[0].name, "expr");
        assert!((buf_expr.band_to_f32(0).unwrap()[0] - 13.0).abs() < 1e-3);

        // ExprMulti
        let buf_em = reader
            .read(
                &geobox,
                &ReadOpts {
                    bands: BandSelection::ExprMulti(vec![
                        ExprProgram::compile("b1 + b2").unwrap(),
                        ExprProgram::compile("b3 - b1").unwrap(),
                    ]),
                    ..ReadOpts::default()
                },
            )
            .await
            .expect("expr multi read");
        assert_eq!(buf_em.bands(), 2);
        assert_eq!(buf_em.band_meta[0].name, "expr_1");
        assert_eq!(buf_em.band_meta[1].name, "expr_2");
        assert!((buf_em.band_to_f32(0).unwrap()[0] - 33.0).abs() < 1e-3);
        assert!((buf_em.band_to_f32(1).unwrap()[0] - 20.0).abs() < 1e-3);

        // Speckle
        let buf_spk = reader
            .read(
                &geobox,
                &ReadOpts {
                    bands: BandSelection::Speckle {
                        bands_1based: vec![1],
                        algorithm: cogzilla_kernel::SpeckleAlgorithm::Lee {
                            window: 3,
                            looks: 4.0,
                            to_db: false,
                        },
                        post: None,
                    },
                    ..ReadOpts::default()
                },
            )
            .await
            .expect("speckle read");
        assert_eq!(buf_spk.bands(), 1);
        assert_eq!(buf_spk.band_meta[0].name, "speckle_1");

        // Pansharpen
        let buf_pan = reader
            .read(
                &geobox,
                &ReadOpts {
                    bands: BandSelection::Pansharpen {
                        bands_1based: [1, 2, 3, 4, 0],
                        band_count: 4,
                        params: cogzilla_kernel::PansharpenParams::default(),
                        ms_resample: cogzilla_kernel::ResampleMode::Bilinear,
                    },
                    ..ReadOpts::default()
                },
            )
            .await
            .expect("pansharpen read");
        assert_eq!(buf_pan.bands(), 3);
        assert_eq!(buf_pan.band_meta[0].name, "b1");
        assert_eq!(buf_pan.band_meta[1].name, "b2");
        assert_eq!(buf_pan.band_meta[2].name, "b3");

        // Nodata override masks matching band 1 pixels
        let buf_nd = reader
            .read(
                &geobox,
                &ReadOpts {
                    bands: BandSelection::Indices(vec![1]),
                    nodata_override: Some(10.0),
                    return_mask: true,
                    ..ReadOpts::default()
                },
            )
            .await
            .expect("nodata override read");
        let mask = buf_nd.mask.as_alpha_slice().expect("mask present");
        assert!(mask.iter().all(|&m| m == 0), "all pixels should be masked by nodata_override");
    }

    #[tokio::test]
    async fn render_geotiff_auto_buffer_px_and_xyz_fast_path() {
        let (ctx, cogs) = make_3857_stack(&[10.0, 20.0, 30.0]).await;
        let reader = MultiCogReader::new(Arc::clone(&ctx), cogs);
        let bbox = test_tile_bbox_3857();
        let small_box = GeoBox::from_bbox(bbox, CrsModel::Epsg3857, 16, 16).unwrap();

        // GeoTIFF output
        let gt_plan = RenderPlan::new(
            RenderStyle::SingleBand {
                band_1based: 1,
                rescale: (0.0, 100.0),
                colormap: cogzilla_kernel::ColormapName::Grayscale,
            },
            TilerOutputFormat::GeoTiff(GeoTiffWriteOptions::default()),
        );
        let gt = reader.render(&small_box, &gt_plan).await.expect("geotiff render");
        assert_eq!(gt.content_type, "image/tiff; application=geotiff");
        assert!(gt.bytes.starts_with(b"II*\0") || gt.bytes.starts_with(b"MM\0*"));

        // Auto output defaults to PNG, with buffer_px > 0
        let mut auto_plan = RenderPlan::new(
            RenderStyle::Rgb {
                bands_1based: [1, 2, 3],
                rescale_min: [0.0; 3],
                rescale_max: [100.0; 3],
            },
            TilerOutputFormat::Auto,
        );
        auto_plan.buffer_px = 4;
        let auto_out = reader.render(&small_box, &auto_plan).await.expect("auto+buffer render");
        assert_eq!(auto_out.content_type, "image/png");
        let auto_rgba = decode_png_rgba_checked(&auto_out.bytes, 24, 24);
        assert_rgb_close(
            rgba_pixel(&auto_rgba, 24, 12, 12),
            [26, 51, 77],
            1,
            "auto+buffer interior pixel",
        );

        // Exact 256x256 WebMercator XYZ tile GeoBox hits the XYZ fast path.
        let xyz_box = GeoBox::from_bbox(bbox, CrsModel::Epsg3857, 256, 256).unwrap();
        let xyz_plan = RenderPlan::new(
            RenderStyle::Rgb {
                bands_1based: [1, 2, 3],
                rescale_min: [0.0; 3],
                rescale_max: [100.0; 3],
            },
            TilerOutputFormat::Raster(OutputFormat::Png),
        );
        let served_before = ctx.stats.tiles_served.load(Ordering::Relaxed);
        let xyz_out = reader.render(&xyz_box, &xyz_plan).await.expect("xyz fast path render");
        assert_eq!(xyz_out.content_type, "image/png");
        let xyz_rgba = decode_png_rgba_checked(&xyz_out.bytes, 256, 256);
        assert_all_opaque(&xyz_rgba, "xyz fast path rgb");
        assert_rgb_close(
            rgba_pixel(&xyz_rgba, 256, 128, 128),
            [26, 51, 77],
            1,
            "xyz fast path rgb center",
        );
        assert_eq!(
            ctx.stats.tiles_served.load(Ordering::Relaxed),
            served_before + 1,
            "XYZ fast path should increment tiles_served"
        );
    }

    #[tokio::test]
    async fn render_vector_geojson_mvt_corner_lattice_math_and_format_errors() {
        let store = MemoryByteStore::new();
        let bbox = [-10.0, 40.0, -9.0, 41.0];
        store.insert(
            "mem://grad.tif",
            make_single_band_cog_with(16, 16, bbox, 4326, SampleType::Float32, None, |x, y| {
                ((x + y) * 10) as f32
            }),
        );
        store.insert(
            "mem://const.tif",
            make_single_band_cog_with(16, 16, bbox, 4326, SampleType::Float32, None, |_, _| 5.0),
        );
        let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
        let cogs = vec![
            ctx.open_cog("mem://grad.tif").await.unwrap(),
            ctx.open_cog("mem://const.tif").await.unwrap(),
        ];
        let reader = MultiCogReader::new(ctx, cogs);
        let geobox = GeoBox::from_bbox(bbox, CrsModel::Geographic, 16, 16).unwrap();

        let spec = crate::plan::ContourExtractSpec {
            increment: 50.0,
            minz: Some(0.0),
            maxz: Some(300.0),
            ..crate::plan::ContourExtractSpec::default()
        };

        // Contours GeoJSON (pixel centers, math: None)
        let gj = reader
            .render(
                &geobox,
                &RenderPlan::new(
                    RenderStyle::Vector {
                        band_1based: 1,
                        math: None,
                        mode: crate::plan::VectorExtractMode::Contours,
                        spec,
                        mvt_extent: 4096,
                        mvt_buffer: 64,
                        corner_lattice: false,
                    },
                    TilerOutputFormat::GeoJson,
                ),
            )
            .await
            .expect("contours geojson");
        let parsed: serde_json::Value = serde_json::from_slice(&gj.bytes).expect("valid json");
        assert_eq!(parsed["type"], "FeatureCollection");
        assert!(
            !parsed["features"].as_array().expect("features array").is_empty(),
            "contours GeoJSON should contain at least one feature"
        );

        // Isobands MVT (corner_lattice: true, math: Some(b1 + b2))
        let mvt = reader
            .render(
                &geobox,
                &RenderPlan::new(
                    RenderStyle::Vector {
                        band_1based: 1,
                        math: Some(ExprProgram::compile("b1 + b2").unwrap()),
                        mode: crate::plan::VectorExtractMode::Isobands,
                        spec,
                        mvt_extent: 4096,
                        mvt_buffer: 64,
                        corner_lattice: true,
                    },
                    TilerOutputFormat::Mvt,
                ),
            )
            .await
            .expect("isobands mvt");
        assert_eq!(mvt.content_type, TilerOutputFormat::Mvt.content_type());
        assert!(!mvt.bytes.is_empty(), "isobands MVT bytes should be non-empty");

        // Polygonize GeoJSON
        let poly = reader
            .render(
                &geobox,
                &RenderPlan::new(
                    RenderStyle::Vector {
                        band_1based: 2,
                        math: None,
                        mode: crate::plan::VectorExtractMode::Polygonize,
                        spec,
                        mvt_extent: 4096,
                        mvt_buffer: 64,
                        corner_lattice: false,
                    },
                    TilerOutputFormat::GeoJson,
                ),
            )
            .await
            .expect("polygonize geojson");
        let poly_json: serde_json::Value = serde_json::from_slice(&poly.bytes).expect("valid json");
        assert_eq!(poly_json["type"], "FeatureCollection");
        assert!(
            !poly_json["features"].as_array().expect("features array").is_empty(),
            "polygonize GeoJSON should contain at least one feature"
        );

        // Vector style with raster format -> BadRequest
        let err = reader
            .render(
                &geobox,
                &RenderPlan::new(
                    RenderStyle::Vector {
                        band_1based: 1,
                        math: None,
                        mode: crate::plan::VectorExtractMode::Contours,
                        spec,
                        mvt_extent: 4096,
                        mvt_buffer: 64,
                        corner_lattice: false,
                    },
                    TilerOutputFormat::Raster(OutputFormat::Png),
                ),
            )
            .await
            .unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(ref m) if m.contains("MVT or GeoJSON")));

        // Non-vector style with Mvt/GeoJson -> BadRequest
        for bad_fmt in [TilerOutputFormat::Mvt, TilerOutputFormat::GeoJson] {
            let err = reader
                .render(
                    &geobox,
                    &RenderPlan::new(
                        RenderStyle::SingleBand {
                            band_1based: 1,
                            rescale: (0.0, 100.0),
                            colormap: cogzilla_kernel::ColormapName::Grayscale,
                        },
                        bad_fmt.clone(),
                    ),
                )
                .await
                .unwrap_err();
            assert!(
                matches!(err, TilerError::BadRequest(ref m) if m.contains("requires RenderStyle::Vector")),
                "unexpected error for {bad_fmt:?}: {err:?}"
            );
        }
    }

    #[tokio::test]
    async fn point_and_statistics_handle_oob_non_finite_and_nodata_override() {
        let store = MemoryByteStore::new();
        store.insert("mem://p1.tif", make_single_band_cog(10.0));
        store.insert("mem://p2.tif", make_single_band_cog(20.0));
        let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
        let cogs = vec![
            ctx.open_cog("mem://p1.tif").await.unwrap(),
            ctx.open_cog("mem://p2.tif").await.unwrap(),
        ];
        let reader = MultiCogReader::new(ctx, cogs);

        // Non-finite longitude -> NotFound
        let err = reader
            .point(f64::NAN, 40.5, &PointOpts::default())
            .await
            .unwrap_err();
        assert!(matches!(err, TilerError::NotFound(_)));

        // Out-of-bounds point -> NotFound
        let err = reader
            .point(10.0, 0.0, &PointOpts::default())
            .await
            .unwrap_err();
        assert!(matches!(err, TilerError::NotFound(_)));

        // In-bounds with nodata_override matching band 1 -> [None, Some(20.0)]
        let pt = reader
            .point(
                -9.5,
                40.5,
                &PointOpts {
                    nodata_override: Some(10.0),
                    ..PointOpts::default()
                },
            )
            .await
            .expect("point with nodata override");
        assert_eq!(pt.coordinates, [-9.5, 40.5]);
        assert_eq!(pt.band_names, vec!["b1".to_string(), "b2".to_string()]);
        assert!(pt.values[0].is_none());
        assert!((pt.values[1].unwrap() - 20.0).abs() < 1e-3);

        // Statistics with nodata_override matching band 1 -> band 1 has 0 valid pixels, band 2 mean=20.0
        let stats = reader
            .statistics(&DatasetStatsOpts {
                nodata_override: Some(10.0),
                ..DatasetStatsOpts::default()
            })
            .await
            .expect("stats with nodata override");
        assert_eq!(stats.bands.len(), 2);
        assert!(matches!(stats.bands["b1"].valid_pixels, cogzilla_zonal::StatCount::Int(0)));
        assert!(stats.bands["b1"].mean.is_none());
        assert!((stats.bands["b2"].mean.unwrap() - 20.0).abs() < 1e-3);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[tokio::test]
    async fn multi_cog_render_vector_allows_axis_aligned_and_rejects_rotated() {
        let store = MemoryByteStore::new();
        store.insert("mem://v1.tif", make_single_band_cog(10.0));
        store.insert("mem://v2.tif", make_single_band_cog(20.0));
        let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
        let cogs = vec![
            ctx.open_cog("mem://v1.tif").await.unwrap(),
            ctx.open_cog("mem://v2.tif").await.unwrap(),
        ];
        let reader = MultiCogReader::new(ctx, cogs);

        let north_up = GeoBox::new(
            CrsModel::Geographic,
            cogzilla_raster::Affine2D { a: 0.25, b: 0.0, c: -10.0, d: 0.0, e: -0.25, f: 41.0 },
            4,
            4,
        )
        .unwrap();
        let south_up = GeoBox::new(
            CrsModel::Geographic,
            cogzilla_raster::Affine2D { a: 0.25, b: 0.0, c: -10.0, d: 0.0, e: 0.25, f: 40.0 },
            4,
            4,
        )
        .unwrap();
        let x_flipped = GeoBox::new(
            CrsModel::Geographic,
            cogzilla_raster::Affine2D { a: -0.25, b: 0.0, c: -9.0, d: 0.0, e: -0.25, f: 41.0 },
            4,
            4,
        )
        .unwrap();
        let rotated = GeoBox::new(
            CrsModel::Geographic,
            cogzilla_raster::Affine2D { a: 0.0, b: 0.25, c: -10.0, d: -0.25, e: 0.0, f: 41.0 },
            4,
            4,
        )
        .unwrap();

        for corner_lattice in [false, true] {
            let plan = RenderPlan::new(
                RenderStyle::Vector {
                    band_1based: 1,
                    math: None,
                    mode: crate::plan::VectorExtractMode::Contours,
                    spec: crate::plan::ContourExtractSpec {
                        increment: 5.0,
                        minz: None,
                        maxz: None,
                        max_levels: 100,
                    },
                    mvt_extent: 4096,
                    mvt_buffer: 0,
                    corner_lattice,
                },
                TilerOutputFormat::GeoJson,
            );
            let nu_out = reader.render(&north_up, &plan).await.unwrap();
            for (label, gb) in [("south_up", &south_up), ("x_flipped", &x_flipped)] {
                let out = reader.render(gb, &plan).await.unwrap();
                assert_eq!(
                    out.bytes, nu_out.bytes,
                    "{label} (corner_lattice={corner_lattice}): expected byte-identical GeoJSON contours"
                );
            }
            let err = reader.render(&rotated, &plan).await.unwrap_err();
            assert!(
                matches!(err, TilerError::NotImplemented(_)),
                "rotated (corner_lattice={corner_lattice}): expected NotImplemented, got {err:?}"
            );
        }

        // Raster render still rejects south-up grids.
        let raster_plan = RenderPlan::new(RenderStyle::default(), TilerOutputFormat::Raster(OutputFormat::Png));
        let err = reader.render(&south_up, &raster_plan).await.unwrap_err();
        assert!(matches!(err, TilerError::NotImplemented(_)), "got {err:?}");
    }

    #[tokio::test]
    async fn dem_constant_expression_returns_bad_request_without_panicking() {
        let store = MemoryByteStore::new();
        store.insert("mem://dem_c1.tif", make_single_band_cog(10.0));
        store.insert("mem://dem_c2.tif", make_single_band_cog(20.0));
        let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
        let c1 = ctx.open_cog("mem://dem_c1.tif").await.unwrap();
        let c2 = ctx.open_cog("mem://dem_c2.tif").await.unwrap();

        let geobox = GeoBox::from_bbox([-10.0, 40.0, -9.0, 41.0], CrsModel::Geographic, 4, 4).unwrap();
        let plan = RenderPlan::new(
            RenderStyle::Dem {
                band_1based: 1,
                algorithm: cogzilla_raster::DemAlgorithm::Slope { z_factor: 1.0 },
                rescale: (0.0, 90.0),
                colormap: cogzilla_kernel::ColormapName::Terrain,
                math: Some(cogzilla_kernel::ExprProgram::compile("5").unwrap()),
            },
            TilerOutputFormat::Raster(OutputFormat::Png),
        );

        let cog_reader = crate::CogReader::from_opened(Arc::clone(&ctx), Arc::clone(&c1));
        let err = cog_reader.render(&geobox, &plan).await.unwrap_err();
        assert!(
            matches!(&err, TilerError::BadRequest(msg) if msg.contains("a terrain algorithm's expression must read a band")),
            "CogReader: expected BadRequest, got {err:?}"
        );

        let multi_reader = MultiCogReader::new(ctx, vec![c1, c2]);
        let err = multi_reader.render(&geobox, &plan).await.unwrap_err();
        assert!(
            matches!(&err, TilerError::BadRequest(msg) if msg.contains("a terrain algorithm's expression must read a band")),
            "MultiCogReader: expected BadRequest, got {err:?}"
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[tokio::test]
    async fn multi_cog_render_geotiff_rejects_dimensions_over_4096() {
        let store = MemoryByteStore::new();
        store.insert("mem://gt1.tif", make_single_band_cog(10.0));
        store.insert("mem://gt2.tif", make_single_band_cog(20.0));
        let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
        let cogs = vec![
            ctx.open_cog("mem://gt1.tif").await.unwrap(),
            ctx.open_cog("mem://gt2.tif").await.unwrap(),
        ];
        let reader = MultiCogReader::new(ctx, cogs);

        let wide = GeoBox::from_bbox_epsg([-10.0, 40.0, -9.0, 41.0], 4326, 4100, 2).unwrap();
        let plan = RenderPlan::new(
            RenderStyle::SingleBand {
                band_1based: 1,
                rescale: (0.0, 100.0),
                colormap: cogzilla_kernel::ColormapName::Grayscale,
            },
            TilerOutputFormat::GeoTiff(Default::default()),
        );
        let err = reader.render(&wide, &plan).await.unwrap_err();
        assert!(
            matches!(&err, TilerError::BadRequest(msg) if msg.contains("exceed maximum 4096x4096")),
            "expected >4096 GeoTIFF BadRequest, got {err:?}"
        );
    }
}
