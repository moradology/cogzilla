//! Multi-COG / STAC grid validation and co-registered multi-asset tile rendering.

use std::sync::Arc;
use std::sync::atomic::Ordering;

#[cfg(all(test, feature = "expr-vm"))]
use crate::ExprProgram;
use bytes::Bytes;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::{OutputFormat, empty_tile_bytes};
use cogzilla_proj::tile_bounds_3857;

use crate::block_store::CogBlockStore;
use crate::cog::{TileDispatch, TileRequest, format_float_tile, tile_fetch_range_for_plan};
use crate::cog_reader::{cog_band_meta, cog_nodata};
use crate::context::TilerContext;
use crate::dispatch::{ExecutionReceipt, GpuDecision};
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
        let dispatch = req.dispatch(&req.bands);
        Ok(self
            .render_multi_cog_tile_style_with_ortho_and_path(cogs, dispatch, ortho)
            .await?
            .0)
    }

    pub(crate) async fn render_multi_cog_tile_style_with_ortho_and_path(
        &self,
        cogs: &[Arc<OpenedCog>],
        req: TileDispatch<'_>,
        ortho: &crate::ortho::OrthoOptions,
    ) -> Result<(Bytes, crate::plan::RenderPath), TilerError> {
        let (bytes, receipt) = self
            .render_multi_cog_tile_style_with_ortho_and_receipt(cogs, req, ortho)
            .await?;
        Ok((bytes, receipt.to_render_path()))
    }

    pub(crate) async fn render_multi_cog_tile_style_with_ortho_and_receipt(
        &self,
        cogs: &[Arc<OpenedCog>],
        req: TileDispatch<'_>,
        ortho: &crate::ortho::OrthoOptions,
    ) -> Result<(Bytes, ExecutionReceipt), TilerError> {
        if cogs.len() == 1 {
            return self
                .render_tile_style_with_ortho_and_receipt(&cogs[0], req, ortho)
                .await;
        }
        self.stats.tiles_served.fetch_add(1, Ordering::Relaxed);
        if let Some(b1) = crate::exact_f64::select_exact_f64_bands(
            req.style,
            None,
            req.format,
            req.resample,
            req.unscale,
            false,
        ) {
            let [minx, miny, maxx, maxy] = cogzilla_proj::tile_bounds_3857(req.tile).to_array();
            let ts = req.tile_size as usize;
            let n_px = ts * ts;
            let mut vals = Vec::with_capacity(b1.len() * n_px);
            let mut dtype_rule = crate::array_type::DtypeRule::empty();
            for &band_1 in b1 {
                let slot = crate::plan::stack::Band0::from_1based_slot(band_1, cogs.len() as u16)?
                    .as_usize();
                let cog = &cogs[slot];
                let st = cog.index.full_res().sample_type;
                dtype_rule.insert(st);
                let plane_bytes = Box::pin(crate::bbox::render_exact_f64_array_with_ortho(
                    self,
                    cog,
                    &crate::bbox::ExactF64RenderRequest {
                        bbox: [minx, miny, maxx, maxy],
                        dst_crs: &cogzilla_proj::CrsModel::WEB_MERCATOR,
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
                    let start = vals.len();
                    for &chunk in plane_bytes.as_chunks::<8>().0 {
                        vals.push(f64::from_le_bytes(chunk));
                    }
                    // Each asset is read into its own type, as TiTiler stacks them.
                    let npy = req.format == OutputFormat::NpyF64;
                    if let Some(round) = crate::array_type::SceneRounding::of(npy, st, req.resample)
                    {
                        round.apply_all(&mut vals[start..]);
                    }
                } else {
                    vals.resize(vals.len() + n_px, f64::NAN);
                }
            }
            if req.format == OutputFormat::RawF64 {
                return Ok((
                    crate::encode::f64_slice_to_le_bytes(&vals),
                    ExecutionReceipt::fused_cpu(GpuDecision::NotAttempted),
                ));
            }
            let kind = dtype_rule
                .resolve()
                .unwrap_or(cogzilla_raster::SampleType::Float64);
            return Ok((
                cogzilla_kernel::encode_npy_typed_f64(&vals, b1.len(), ts, ts, kind, None, true),
                ExecutionReceipt::fused_cpu(GpuDecision::NotAttempted),
            ));
        }
        if matches!(
            req.format,
            OutputFormat::Npy | OutputFormat::RawF64 | OutputFormat::NpyF64
        ) {
            let mut raw_req = req;
            raw_req.format = OutputFormat::RawF32;
            let (raw, receipt) = self
                .dispatch_multi_cog_tile_size(cogs, raw_req, ortho)
                .await?;
            let nb = req.style.output_bands();
            return Ok((
                format_float_tile(raw, nb, req.tile_size, req.format),
                receipt,
            ));
        }
        self.dispatch_multi_cog_tile_size(cogs, req, ortho).await
    }

    async fn dispatch_multi_cog_tile_size(
        &self,
        cogs: &[Arc<OpenedCog>],
        req: TileDispatch<'_>,
        ortho: &crate::ortho::OrthoOptions,
    ) -> Result<(Bytes, ExecutionReceipt), TilerError> {
        match req.tile_size {
            256 => {
                self.render_multi_cog_sized_with_ortho::<256>(cogs, req, ortho)
                    .await
            }
            #[cfg(not(target_arch = "wasm32"))]
            512 => {
                self.render_multi_cog_sized_with_ortho::<512>(cogs, req, ortho)
                    .await
            }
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
    ) -> Result<(Bytes, ExecutionReceipt), TilerError> {
        if cogs.is_empty() || cogs.len() > 16 {
            return Err(TilerError::BadRequest(format!(
                "multi-COG compositing supports 1..=16 assets, got {}",
                cogs.len()
            )));
        }
        let primary = &cogs[0];
        let Some((_crs, ifd_idx, plan)) = self
            .build_tile_plan_with_ortho::<N>(primary, req.tile, ortho)
            .await?
        else {
            self.stats
                .empty_short_circuits
                .fetch_add(1, Ordering::Relaxed);
            return Ok((
                empty_tile_bytes(N as u32, req.format, req.style.output_bands()),
                ExecutionReceipt::synthesized_empty(),
            ));
        };
        validate_multi_cog_grid(cogs, ifd_idx)?;
        let ifd = &primary.index.ifds[ifd_idx];

        let [bx0, _, bx1, _] = tile_bounds_3857(req.tile).to_array();
        let tile_pixel_size_m = (bx1 - bx0) / N as f64;
        let Some(tile_range @ (tx0, tx1, ty0, ty1)) = tile_fetch_range_for_plan(
            &plan,
            req.resample,
            req.style.halo_out_px_for_pixel_size(tile_pixel_size_m),
            ifd,
        ) else {
            self.stats
                .empty_short_circuits
                .fetch_add(1, Ordering::Relaxed);
            return Ok((
                empty_tile_bytes(N as u32, req.format, req.style.output_bands()),
                ExecutionReceipt::synthesized_empty(),
            ));
        };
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

        self.dispatch_tile_style::<N>(
            crate::cog::TileSourceKind::Multi {
                cogs,
                ifd_idx,
                ifd,
                tile_range,
                all_refs: &all_refs,
            },
            &plan,
            req,
            tile_pixel_size_m,
        )
        .await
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
                let mut meta = cog_band_meta(cog, 1);
                if meta.description.is_none() {
                    meta.name = format!("b{b1}");
                }
                meta
            })
            .collect()
    }
}

impl<S: CogBlockStore> MultiCogReader<S> {
    /// Render `plan` over `geobox` and return both the [`crate::plan::EncodedOutput`] and the
    /// authoritative [`crate::dispatch::ExecutionReceipt`].
    pub async fn render_with_receipt(
        &self,
        geobox: &cogzilla_tms::GeoBox,
        plan: &crate::plan::RenderPlan,
    ) -> Result<
        (
            crate::plan::EncodedOutput,
            crate::dispatch::ExecutionReceipt,
        ),
        TilerError,
    > {
        if plan.custom_algorithm.is_some() {
            let out = crate::reader::render_via_read(self, geobox, plan).await?;
            return Ok((
                out,
                crate::dispatch::ExecutionReceipt::generic(
                    crate::dispatch::GpuDecision::NotAttempted,
                ),
            ));
        }
        crate::cog_reader::render_cog_slice_with_receipt(
            &self.ctx,
            &self.cogs,
            geobox,
            plan,
            crate::cog_reader::CogRenderMode::Multi,
        )
        .await
    }
}

impl<S: CogBlockStore> crate::reader::DatasetReader for MultiCogReader<S> {
    fn working_mem(&self) -> Option<&Arc<cogzilla_rt::WorkingMemoryBudget>> {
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
                native_affine: None,
            };
        };
        let ortho = crate::ortho::OrthoOptions::default();
        let bounds_wgs84 = crate::ortho::cog_wgs84_bounds_with_ortho(&self.ctx, primary, &ortho)
            .unwrap_or([-180.0, -90.0, 180.0, 90.0]);
        let (minzoom, maxzoom) =
            crate::ortho::cog_web_mercator_zoom_range_with_ortho(&self.ctx, primary, &ortho)
                .unwrap_or((0, 0));
        build_multi_cog_dataset_info(
            &self.cogs,
            primary,
            bounds_wgs84,
            minzoom,
            maxzoom,
            self.ctx.get_or_build_crs(primary).ok(),
        )
    }

    fn try_info(&self) -> Result<crate::plan::DatasetInfo, TilerError> {
        let Some(primary) = self.cogs.first() else {
            return Err(TilerError::BadRequest(
                "multi-COG dataset has no bands; bounds are unavailable".into(),
            ));
        };
        let ortho = crate::ortho::OrthoOptions::default();
        let crs = self.ctx.get_or_build_crs(primary)?;
        let bounds_wgs84 = crate::ortho::cog_wgs84_bounds_with_ortho(&self.ctx, primary, &ortho)?;
        if !bounds_wgs84.iter().all(|v| v.is_finite()) || bounds_wgs84[1] >= bounds_wgs84[3] {
            return Err(TilerError::BadRequest(
                "multi-COG dataset has non-finite or empty WGS84 bounds".into(),
            ));
        }
        let (minzoom, maxzoom) =
            crate::ortho::cog_web_mercator_zoom_range_with_ortho(&self.ctx, primary, &ortho)?;
        Ok(build_multi_cog_dataset_info(
            &self.cogs,
            primary,
            bounds_wgs84,
            minzoom,
            maxzoom,
            Some(crs),
        ))
    }

    fn read(
        &self,
        geobox: &cogzilla_tms::GeoBox,
        opts: &crate::plan::ReadOpts,
    ) -> impl std::future::Future<Output = Result<crate::buffer::RasterBuffer, TilerError>>
    + cogzilla_io::MaybeSend {
        let mut reader = self.clone();
        let geobox = geobox.clone();
        let opts = opts.clone();
        async move {
            if reader.cogs.is_empty() {
                return Err(TilerError::BadRequest(
                    "MultiCogReader requires at least one COG".into(),
                ));
            }
            let grid = crate::plan::grid::ValidatedGrid::try_new(&geobox)?;
            crate::reader::check_geotiff_render_dims(&geobox)?;
            let bbox = grid.envelope();
            let w = geobox.width;
            let h = geobox.height;
            let pixels = (w as usize).saturating_mul(h as usize);
            for cog in &mut reader.cogs {
                *cog = reader.ctx.with_nodata(cog, opts.nodata_override);
            }

            let (style, out_bands, band_meta) = crate::reader::resolve_band_selection(
                &opts.bands,
                reader.cogs.len() as u16,
                |indices| reader.build_band_meta(indices),
            )?;

            let (slab, _) = crate::bbox::render_bbox_to_slab_with_ortho_and_affine(
                &reader.ctx,
                &reader.cogs,
                &crate::bbox::BboxRenderRequest {
                    bbox,
                    dst_crs: &geobox.crs,
                    native_preview: false,
                    width: w,
                    height: h,
                    poly_mask: None,
                    style: &style,
                    resample: opts.resample,
                    format: OutputFormat::RawF32,
                    nodata_override: None,
                    custom_lut: None,
                    color_formula: None,
                    return_mask: opts.return_mask,
                    unscale: opts.unscale,
                    ortho: &opts.ortho,
                },
                grid.general_affine(),
            )
            .await?;

            let expected_vals = out_bands.saturating_mul(pixels);
            if slab.len() != expected_vals {
                return Err(TilerError::BadRequest(format!(
                    "f32 slab length mismatch: expected {expected_vals} samples ({out_bands}x{pixels}), got {}",
                    slab.len()
                )));
            }
            let mask = crate::cog_reader::derive_slab_finite_mask(
                slab.as_slice(),
                out_bands,
                pixels,
                opts.return_mask,
            );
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
        let this = self.clone();
        let geobox = geobox.clone();
        let plan = plan.clone();
        async move {
            if plan.custom_algorithm.is_some() {
                return crate::reader::render_via_read(&this, &geobox, &plan).await;
            }
            let (out, _) = crate::cog_reader::render_cog_slice_with_receipt(
                &this.ctx,
                &this.cogs,
                &geobox,
                &plan,
                crate::cog_reader::CogRenderMode::Multi,
            )
            .await?;
            Ok(out)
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
                return Err(TilerError::OutOfBounds(format!(
                    "point ({lon}, {lat}) is outside dataset bounds"
                )));
            };
            let futs = cogs.iter().map(|cog| {
                let ctx = Arc::clone(&ctx);
                let cog = Arc::clone(cog);
                let opts = opts.clone();
                async move {
                    let cog = ctx.with_nodata(&cog, opts.nodata_override);
                    let mut sampled = crate::point_batch::sample_cog_points_at_ifd_with_ortho(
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
                    .await?;
                    let value = sampled.exact_values.pop().flatten();
                    Ok::<_, TilerError>((sampled, value))
                }
            });
            let results = futures_util::future::try_join_all(futs).await?;
            if results.iter().all(|(s, _)| s.blocks_fetched == 0) {
                return Err(TilerError::OutOfBounds(format!(
                    "point ({lon}, {lat}) is outside dataset bounds"
                )));
            }
            let mut exact_values = Vec::with_capacity(results.len());
            let mut values = Vec::with_capacity(results.len());
            let mut band_names = Vec::with_capacity(results.len());
            for (i, (sampled, exact)) in results.into_iter().enumerate() {
                exact_values.push(exact);
                values.push(sampled.rows[0][0].is_finite().then_some(sampled.rows[0][0]));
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
                exact_values,
                values,
                band_names,
            })
        }
    }

    #[cfg(feature = "zonal")]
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
            let cogs: Vec<Arc<OpenedCog>> = cogs
                .iter()
                .map(|c| ctx.with_nodata(c, opts.nodata_override))
                .collect();
            // `ctx.with_nodata` already normalized `opts.nodata_override` onto each COG view, so
            // pass `None` here to match HTTP's `effective_nodata_override` and avoid double-masking
            // (e.g. rounded f64 comparisons in `statistics/expr.rs`).
            let json = crate::statistics::compute_cog_stack_statistics(
                &ctx,
                &cogs,
                opts.max_size,
                None,
                opts.unscale,
                None,
                &opts.stats,
                &opts.ortho,
            )
            .await?;
            let mut bands = std::collections::BTreeMap::new();
            if let Some(obj) = json.as_object() {
                for (k, v) in obj {
                    bands.insert(k.clone(), crate::reader::json_to_band_stats(v));
                }
            }
            Ok(crate::plan::DatasetStatistics { bands })
        }
    }
}

fn build_multi_cog_dataset_info(
    cogs: &[Arc<OpenedCog>],
    primary: &OpenedCog,
    bounds_wgs84: [f64; 4],
    minzoom: u8,
    maxzoom: u8,
    crs: Option<cogzilla_proj::CrsModel>,
) -> crate::plan::DatasetInfo {
    let full = primary.index.full_res();
    let band_descriptions = cogs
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
        band_count: cogs.len() as u16,
        sample_type: full.sample_type,
        nodata: cog_nodata(primary),
        band_descriptions,
        crs,
        native_affine: None,
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
