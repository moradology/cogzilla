//! [`StacReader<S>`] and [`StacMultiEpochReader<S>`] implementing [`DatasetReader`].

use std::sync::Arc;

use cogzilla_kernel::ExprProgram;
use cogzilla_proj::CrsModel;
use cogzilla_raster::SampleType;
use cogzilla_tms::GeoBox;
use futures_util::future::try_join_all;

use crate::block_store::CogBlockStore;
use crate::buffer::{BandMeta, RasterBuffer, RasterMask, RasterPlanes, RasterStorage};
use crate::cog::{BandRequest, TilerContext};
use crate::cog_reader::CogReader;
use crate::error::TilerError;
use crate::plan::{
    BandSelection, DatasetInfo, DatasetStatistics, DatasetStatsOpts, EncodedOutput, PointOpts,
    PointResult, ReadOpts, RenderPlan, RenderStyle, TilerOutputFormat,
};
use crate::reader::{DatasetReader, encode_raster_buffer};
use crate::stac::assets::{
    ResolvedAssets, StacRasterAsset, finalize_multi_epoch_expr, multi_epoch_slot_epochs,
    open_multi_epoch_assets, open_stac_assets,
};
use crate::stac::item::{
    AssetSpec, EpochFootprintMode, MultiEpochPlan, StacItem, StacZarrSlotOpts, load_stac_epochs,
    load_stac_item, plan_multi_epoch_stac,
};
use crate::stac::multi_asset::{
    read_mixed_raster_geobox, render_mixed_raster_bbox_with_ortho, sample_slot_plane,
};

fn compute_assets_info<S: CogBlockStore>(
    ctx: &Arc<TilerContext<S>>,
    assets: &[StacRasterAsset],
    names: &[String],
    fallback_bbox: Option<[f64; 4]>,
    mode: EpochFootprintMode,
) -> DatasetInfo {
    let mut bounds: Option<[f64; 4]> = None;
    let mut minzoom = 0u8;
    let mut maxzoom = 24u8;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut sample_type = SampleType::Float32;
    let mut nodata = None;

    for (i, asset) in assets.iter().enumerate() {
        let ab = match asset {
            StacRasterAsset::Cog(cog) => {
                let reader = CogReader::from_opened(Arc::clone(ctx), Arc::clone(cog));
                let info = reader.info();
                if i == 0 {
                    minzoom = info.minzoom;
                    maxzoom = info.maxzoom;
                    width = info.width;
                    height = info.height;
                    sample_type = info.sample_type;
                    nodata = info.nodata;
                }
                info.bounds_wgs84
            }
            StacRasterAsset::Zarr(z) => {
                let info = z.info();
                if i == 0 {
                    minzoom = info.minzoom;
                    maxzoom = info.maxzoom;
                    width = info.width;
                    height = info.height;
                    sample_type = info.sample_type;
                    nodata = info.nodata;
                }
                info.bounds_wgs84
            }
        };
        bounds = Some(match (bounds, mode) {
            (None, _) => ab,
            (Some(cur), EpochFootprintMode::Union) => [
                cur[0].min(ab[0]),
                cur[1].min(ab[1]),
                cur[2].max(ab[2]),
                cur[3].max(ab[3]),
            ],
            (Some(cur), EpochFootprintMode::Intersection) => [
                cur[0].max(ab[0]),
                cur[1].max(ab[1]),
                cur[2].min(ab[2]),
                cur[3].min(ab[3]),
            ],
        });
    }

    let bounds_wgs84 = bounds.or(fallback_bbox).unwrap_or([-180.0, -90.0, 180.0, 90.0]);
    DatasetInfo {
        bounds_wgs84,
        minzoom,
        maxzoom,
        width,
        height,
        band_count: assets.len() as u16,
        sample_type,
        nodata,
        band_descriptions: names.to_vec(),
    }
}

/// Single-item STAC dataset reader supporting homogeneous COG, mixed-resolution COG+COG,
/// and mixed COG+Zarr (via [`crate::zarr_seam::ZarrAssetHandle`]) assets.
pub struct StacReader<S: CogBlockStore> {
    pub ctx: Arc<TilerContext<S>>,
    pub item: Arc<StacItem>,
    pub asset_names: Vec<String>,
    pub assets: ResolvedAssets,
    pub slot_bands: Option<Vec<u16>>,
    pub rewritten_expr: Option<String>,
}

impl<S: CogBlockStore> StacReader<S> {
    /// Load a STAC Item from `item_uri` and open its requested raster assets.
    pub async fn open(
        ctx: Arc<TilerContext<S>>,
        item_uri: &str,
        requested_assets: &[String],
        expr_raw: Option<&str>,
        nodata: Option<f32>,
    ) -> Result<Self, TilerError> {
        let item = load_stac_item(&ctx, item_uri).await?;
        Self::from_item(ctx, item, requested_assets, expr_raw, nodata).await
    }

    /// Open requested raster assets from an already-parsed [`StacItem`].
    pub async fn from_item(
        ctx: Arc<TilerContext<S>>,
        item: Arc<StacItem>,
        requested_assets: &[String],
        expr_raw: Option<&str>,
        nodata: Option<f32>,
    ) -> Result<Self, TilerError> {
        let (asset_names, assets, rewritten_expr) = open_stac_assets(
            &ctx,
            &item,
            requested_assets,
            &[],
            None,
            None,
            expr_raw,
            nodata,
        )
        .await?;
        Ok(Self {
            ctx,
            item,
            asset_names,
            assets,
            slot_bands: None,
            rewritten_expr,
        })
    }

    /// Open requested raster assets with per-slot Zarr options and optional per-slot band indices.
    #[allow(clippy::too_many_arguments)]
    pub async fn from_item_with_opts(
        ctx: Arc<TilerContext<S>>,
        item: Arc<StacItem>,
        requested_assets: &[String],
        slot_zarr_opts: &[StacZarrSlotOpts],
        slot_bands: Option<Vec<u16>>,
        top_variable: Option<&str>,
        top_group: Option<&str>,
        expr_raw: Option<&str>,
        nodata: Option<f32>,
    ) -> Result<Self, TilerError> {
        let (asset_names, assets, rewritten_expr) = open_stac_assets(
            &ctx,
            &item,
            requested_assets,
            slot_zarr_opts,
            top_variable,
            top_group,
            expr_raw,
            nodata,
        )
        .await?;
        Ok(Self {
            ctx,
            item,
            asset_names,
            assets,
            slot_bands,
            rewritten_expr,
        })
    }

    /// Return the rewritten `b1..bN` expression, if an asset-named expression was supplied.
    pub fn rewritten_expr(&self) -> Option<&str> {
        self.rewritten_expr.as_deref()
    }
}

impl<S: CogBlockStore> DatasetReader for StacReader<S> {
    fn info(&self) -> DatasetInfo {
        let poly = self.assets.as_polymorphic();
        compute_assets_info(
            &self.ctx,
            &poly,
            &self.asset_names,
            self.item.bbox,
            EpochFootprintMode::Union,
        )
    }

    fn read(
        &self,
        geobox: &GeoBox,
        opts: &ReadOpts,
    ) -> impl std::future::Future<Output = Result<RasterBuffer, TilerError>> + cogzilla_io::MaybeSend
    {
        let ctx = Arc::clone(&self.ctx);
        let assets = self.assets.clone();
        let slot_bands = self.slot_bands.clone();
        let asset_names = self.asset_names.clone();
        let rewritten_expr = self.rewritten_expr.clone();
        let geobox = geobox.clone();
        let mut opts = opts.clone();
        async move {
            if matches!(opts.bands, BandSelection::All)
                && let Some(ref expr_str) = rewritten_expr
            {
                let parts: Vec<ExprProgram> = expr_str
                    .split(';')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(|p| ExprProgram::compile(p).map_err(TilerError::BadRequest))
                    .collect::<Result<Vec<_>, _>>()?;
                if parts.len() == 1 {
                    opts.bands = BandSelection::Expr(parts.into_iter().next().unwrap());
                } else if !parts.is_empty() {
                    opts.bands = BandSelection::ExprMulti(parts);
                }
            }

            // Fast path: single COG without custom slot_bands.
            if slot_bands.is_none()
                && let ResolvedAssets::AllCog(ref cogs) = assets
                && cogs.len() == 1
            {
                let reader = CogReader::from_opened(Arc::clone(&ctx), Arc::clone(&cogs[0]));
                return reader.read(&geobox, &opts).await;
            }

            let poly = assets.as_polymorphic();
            read_mixed_raster_geobox(
                &ctx,
                &poly,
                slot_bands.as_deref(),
                &asset_names,
                &geobox,
                &opts,
            )
            .await
        }
    }

    fn render(
        &self,
        geobox: &GeoBox,
        plan: &RenderPlan,
    ) -> impl std::future::Future<Output = Result<EncodedOutput, TilerError>> + cogzilla_io::MaybeSend
    {
        let ctx = Arc::clone(&self.ctx);
        let assets = self.assets.clone();
        let slot_bands = self.slot_bands.clone();
        let asset_names = self.asset_names.clone();
        let geobox = geobox.clone();
        let plan = plan.clone();
        async move {
            let target_geobox = if plan.buffer_px > 0 {
                geobox
                    .pad_pixels(plan.buffer_px)
                    .unwrap_or_else(|_| geobox.clone())
            } else {
                geobox.clone()
            };

            // Vector contours / isobands / polygonize (#813).
            if let RenderStyle::Vector {
                band_1based,
                ref math,
                mode,
                spec,
                mvt_extent,
                mvt_buffer,
                ..
            } = plan.style
            {
                let bands = match math {
                    Some(prog) => BandSelection::Expr(prog.clone()),
                    None => BandSelection::Indices(vec![band_1based]),
                };
                let read_opts = ReadOpts {
                    bands,
                    resample: plan.resample,
                    unscale: plan.unscale,
                    nodata_override: plan.nodata_override.map(f64::from),
                    return_mask: true,
                    ortho: plan.ortho.clone(),
                };
                let poly = assets.as_polymorphic();
                let buf = read_mixed_raster_geobox(
                    &ctx,
                    &poly,
                    slot_bands.as_deref(),
                    &asset_names,
                    &target_geobox,
                    &read_opts,
                )
                .await?;
                let plane = buf
                    .band_to_f32(0)
                    .ok_or_else(|| TilerError::BadRequest("missing vector source band".into()))?;
                let w = target_geobox.width as usize;
                let h = target_geobox.height as usize;
                let bounds = target_geobox.bounds();
                let step_x = (bounds[2] - bounds[0]) / (w.max(1) as f64);
                let step_y = -(bounds[3] - bounds[1]) / (h.max(1) as f64);
                let grid = cogzilla_raster::ContourGrid {
                    width: w,
                    height: h,
                    origin_x: bounds[0] + 0.5 * step_x,
                    origin_y: bounds[3] + 0.5 * step_y,
                    step_x,
                    step_y,
                    values: plane.into_iter().map(f64::from).collect(),
                };
                let vmode = match mode {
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
                let cspec = crate::vector::ContourExtractSpec {
                    increment: f64::from(spec.increment),
                    minz: spec.minz.map(f64::from),
                    maxz: spec.maxz.map(f64::from),
                };
                let _ = mvt_extent;
                return match plan.format {
                    TilerOutputFormat::Mvt => {
                        let bytes = crate::vector::extract_vector_mvt(
                            &grid,
                            geobox.bounds(),
                            vmode,
                            &cspec,
                            mvt_buffer,
                        )?;
                        Ok(EncodedOutput {
                            bytes: bytes::Bytes::from(bytes),
                            content_type: TilerOutputFormat::Mvt.content_type(),
                        })
                    }
                    _ => {
                        let bytes = crate::vector::extract_vector_geojson(
                            &grid,
                            &target_geobox.crs,
                            &CrsModel::Geographic,
                            vmode,
                            &cspec,
                        )?;
                        Ok(EncodedOutput {
                            bytes: bytes::Bytes::from(bytes),
                            content_type: TilerOutputFormat::GeoJson.content_type(),
                        })
                    }
                };
            }

            // Fast path for LuptonRgb (GPU-accelerated) and raster styles via mixed renderer.
            if let TilerOutputFormat::Raster(out_fmt) = plan.format
                && let RenderStyle::LuptonRgb {
                    bands_1based,
                    params,
                } = plan.style
            {
                let poly = assets.as_polymorphic();
                let bytes = render_mixed_raster_bbox_with_ortho(
                    &ctx,
                    &poly,
                    target_geobox.bounds(),
                    &target_geobox.crs,
                    false,
                    target_geobox.width as usize,
                    target_geobox.height as usize,
                    None,
                    &BandRequest::LuptonRgb {
                        bands_1based,
                        params,
                    },
                    plan.resample,
                    out_fmt,
                    plan.nodata_override,
                    plan.custom_colormap.as_ref(),
                    plan.color_formula.as_ref(),
                    plan.return_mask,
                    plan.unscale,
                    slot_bands.as_deref(),
                    &plan.ortho,
                )
                .await?;
                return Ok(EncodedOutput {
                    bytes,
                    content_type: crate::encode::raster_content_type(out_fmt),
                });
            }

            let bands = match &plan.style {
                RenderStyle::SingleBand { band_1based, .. } => {
                    BandSelection::Indices(vec![*band_1based])
                }
                RenderStyle::Rgb { bands_1based, .. } => {
                    BandSelection::Indices(bands_1based.to_vec())
                }
                RenderStyle::MultiBand { bands_1based } => {
                    BandSelection::Indices(bands_1based.clone())
                }
                RenderStyle::ExprVm { prog, .. } => BandSelection::Expr(prog.clone()),
                RenderStyle::ExprRgb { progs, .. } => BandSelection::ExprMulti(progs.to_vec()),
                RenderStyle::ExprMulti { progs } => BandSelection::ExprMulti(progs.clone()),
                _ => BandSelection::All,
            };
            let read_opts = ReadOpts {
                bands,
                resample: plan.resample,
                unscale: plan.unscale,
                nodata_override: plan.nodata_override.map(f64::from),
                return_mask: plan.return_mask,
                ortho: plan.ortho.clone(),
            };
            let poly = assets.as_polymorphic();
            let buf = read_mixed_raster_geobox(
                &ctx,
                &poly,
                slot_bands.as_deref(),
                &asset_names,
                &target_geobox,
                &read_opts,
            )
            .await?;
            encode_raster_buffer(&buf, &plan)
        }
    }

    fn point(
        &self,
        lon: f64,
        lat: f64,
        opts: &PointOpts,
    ) -> impl std::future::Future<Output = Result<PointResult, TilerError>> + cogzilla_io::MaybeSend
    {
        let ctx = Arc::clone(&self.ctx);
        let poly = self.assets.as_polymorphic();
        let slot_bands = self.slot_bands.clone();
        let names = self.asset_names.clone();
        let opts = opts.clone();
        async move {
            let futs = poly.iter().enumerate().map(|(idx, asset)| {
                let ctx = Arc::clone(&ctx);
                let opts = opts.clone();
                let band_1based = slot_bands
                    .as_ref()
                    .and_then(|sb| sb.get(idx).copied())
                    .unwrap_or(1);
                async move {
                    match asset {
                        StacRasterAsset::Cog(cog) => {
                            let reader = CogReader::from_opened(ctx, Arc::clone(cog));
                            let pr = reader.point(lon, lat, &opts).await?;
                            Ok::<_, TilerError>(
                                pr.values
                                    .get((band_1based - 1) as usize)
                                    .copied()
                                    .flatten(),
                            )
                        }
                        StacRasterAsset::Zarr(z) => {
                            let pr = z.point(lon, lat, &opts).await?;
                            Ok::<_, TilerError>(pr.values.first().copied().flatten())
                        }
                    }
                }
            });
            let values = try_join_all(futs).await?;
            Ok(PointResult {
                coordinates: [lon, lat],
                values,
                band_names: names,
            })
        }
    }

    fn statistics(
        &self,
        opts: &DatasetStatsOpts,
    ) -> impl std::future::Future<Output = Result<DatasetStatistics, TilerError>> + cogzilla_io::MaybeSend
    {
        let ctx = Arc::clone(&self.ctx);
        let poly = self.assets.as_polymorphic();
        let names = self.asset_names.clone();
        let opts = opts.clone();
        async move {
            let mut stats = DatasetStatistics::new();
            for (idx, asset) in poly.iter().enumerate() {
                let name = names
                    .get(idx)
                    .cloned()
                    .unwrap_or_else(|| format!("b{}", idx + 1));
                let sub = match asset {
                    StacRasterAsset::Cog(cog) => {
                        let reader = CogReader::from_opened(Arc::clone(&ctx), Arc::clone(cog));
                        reader.statistics(&opts).await?
                    }
                    StacRasterAsset::Zarr(z) => z.statistics(&opts).await?,
                };
                if let Some((_, band_stat)) = sub.bands.into_iter().next() {
                    stats.bands.insert(name, band_stat);
                }
            }
            Ok(stats)
        }
    }
}

/// Multi-epoch (`2..=4` STAC items, `t1_`..`t4_` & `t{e}_b{k}`) dataset reader implementing
/// [`DatasetReader`], preserving `EpochFootprintMode::Intersection` vs `Op::Where` `Union` (#833).
pub struct StacMultiEpochReader<S: CogBlockStore> {
    pub ctx: Arc<TilerContext<S>>,
    pub items: Vec<Arc<StacItem>>,
    pub plan: MultiEpochPlan,
    pub assets: Vec<StacRasterAsset>,
    pub slot_bands: Option<Vec<u16>>,
    pub slot_epochs: Vec<usize>,
    pub rewritten_expr: Option<String>,
    pub slot_descriptions: Vec<String>,
}

impl<S: CogBlockStore> StacMultiEpochReader<S> {
    /// Load `2..=4` STAC Item URLs, plan asset slots, open all COG/Zarr assets concurrently,
    /// and finalize the rewritten `t1_`..`t4_` expression.
    #[allow(clippy::too_many_arguments)]
    pub async fn open(
        ctx: Arc<TilerContext<S>>,
        item_uris: &[String],
        asset_specs: &[AssetSpec],
        asset_bidx_by_name: &[(String, Vec<u16>)],
        expr_raw: Option<&str>,
        top_bidx: &[u16],
        nodata: Option<f32>,
        asset_as_band: bool,
    ) -> Result<Self, TilerError> {
        let items = load_stac_epochs(&ctx, item_uris).await?;
        Self::from_items(
            ctx,
            items,
            asset_specs,
            asset_bidx_by_name,
            expr_raw,
            top_bidx,
            nodata,
            asset_as_band,
        )
        .await
    }

    /// Construct a [`StacMultiEpochReader`] from already-parsed STAC items (`2..=4` epochs).
    #[allow(clippy::too_many_arguments)]
    pub async fn from_items(
        ctx: Arc<TilerContext<S>>,
        items: Vec<Arc<StacItem>>,
        asset_specs: &[AssetSpec],
        asset_bidx_by_name: &[(String, Vec<u16>)],
        expr_raw: Option<&str>,
        top_bidx: &[u16],
        nodata: Option<f32>,
        asset_as_band: bool,
    ) -> Result<Self, TilerError> {
        let plan = plan_multi_epoch_stac(
            &items,
            asset_specs,
            asset_bidx_by_name,
            expr_raw,
            top_bidx,
        )?;
        let resolved = open_multi_epoch_assets(&ctx, &items, &plan, None, None, nodata).await?;
        let pre_assets = resolved.into_raster_assets();
        let slot_epochs = multi_epoch_slot_epochs(&plan, &pre_assets, asset_as_band);
        let (assets, slot_bands, rewritten_expr, slot_descriptions) =
            finalize_multi_epoch_expr(&items, &plan, pre_assets, expr_raw, asset_as_band)?;
        Ok(Self {
            ctx,
            items,
            plan,
            assets,
            slot_bands,
            slot_epochs,
            rewritten_expr,
            slot_descriptions,
        })
    }

    /// Spatial footprint mode (`Intersection` for standard change algebra, `Union` for `where(...)`).
    pub fn footprint_mode(&self) -> EpochFootprintMode {
        self.plan.footprint_mode
    }

    /// Rewritten `b1..bN` expression across all epoch slots.
    pub fn rewritten_expr(&self) -> Option<&str> {
        self.rewritten_expr.as_deref()
    }
}

impl<S: CogBlockStore> DatasetReader for StacMultiEpochReader<S> {
    fn info(&self) -> DatasetInfo {
        compute_assets_info(
            &self.ctx,
            &self.assets,
            &self.slot_descriptions,
            self.items.first().and_then(|i| i.bbox),
            self.plan.footprint_mode,
        )
    }

    fn read(
        &self,
        geobox: &GeoBox,
        opts: &ReadOpts,
    ) -> impl std::future::Future<Output = Result<RasterBuffer, TilerError>> + cogzilla_io::MaybeSend
    {
        let ctx = Arc::clone(&self.ctx);
        let assets = self.assets.clone();
        let slot_bands = self.slot_bands.clone();
        let slot_descriptions = self.slot_descriptions.clone();
        let rewritten_expr = self.rewritten_expr.clone();
        let geobox = geobox.clone();
        let mut opts = opts.clone();
        async move {
            if matches!(opts.bands, BandSelection::All)
                && let Some(ref expr_str) = rewritten_expr
            {
                let parts: Vec<ExprProgram> = expr_str
                    .split(';')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(|p| ExprProgram::compile(p).map_err(TilerError::BadRequest))
                    .collect::<Result<Vec<_>, _>>()?;
                if parts.len() == 1 {
                    opts.bands = BandSelection::Expr(parts.into_iter().next().unwrap());
                } else if !parts.is_empty() {
                    opts.bands = BandSelection::ExprMulti(parts);
                }
            }
            read_mixed_raster_geobox(
                &ctx,
                &assets,
                slot_bands.as_deref(),
                &slot_descriptions,
                &geobox,
                &opts,
            )
            .await
        }
    }

    fn point(
        &self,
        lon: f64,
        lat: f64,
        opts: &PointOpts,
    ) -> impl std::future::Future<Output = Result<PointResult, TilerError>> + cogzilla_io::MaybeSend
    {
        let ctx = Arc::clone(&self.ctx);
        let assets = self.assets.clone();
        let slot_bands = self.slot_bands.clone();
        let names = self.slot_descriptions.clone();
        let rewritten_expr = self.rewritten_expr.clone();
        let opts = opts.clone();
        async move {
            let futs = assets.iter().enumerate().map(|(idx, asset)| {
                let ctx = Arc::clone(&ctx);
                let opts = opts.clone();
                let band_1based = slot_bands
                    .as_ref()
                    .and_then(|sb| sb.get(idx).copied())
                    .unwrap_or(1);
                async move {
                    match asset {
                        StacRasterAsset::Cog(cog) => {
                            let reader = CogReader::from_opened(ctx, Arc::clone(cog));
                            let pr = reader.point(lon, lat, &opts).await?;
                            Ok::<_, TilerError>(
                                pr.values
                                    .get((band_1based - 1) as usize)
                                    .copied()
                                    .flatten(),
                            )
                        }
                        StacRasterAsset::Zarr(z) => {
                            let pr = z.point(lon, lat, &opts).await?;
                            Ok::<_, TilerError>(pr.values.first().copied().flatten())
                        }
                    }
                }
            });
            let slot_vals = try_join_all(futs).await?;
            if let Some(ref expr_str) = rewritten_expr {
                let mut expr_vals = Vec::new();
                let mut expr_names = Vec::new();
                for (ei, part) in expr_str
                    .split(';')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .enumerate()
                {
                    let prog = ExprProgram::compile(part).map_err(TilerError::BadRequest)?;
                    let allow_nan = prog.contains_where();
                    let mut b_vals = Vec::with_capacity(prog.used_bands.len());
                    let mut all_valid = true;
                    for &b1 in &prog.used_bands {
                        match slot_vals.get((b1 - 1) as usize).copied().flatten() {
                            Some(v) if v.is_finite() => b_vals.push(v as f32),
                            _ if allow_nan => b_vals.push(f32::NAN),
                            _ => {
                                all_valid = false;
                                break;
                            }
                        }
                    }
                    let out_v = if all_valid {
                        let r = prog.eval(&b_vals);
                        r.is_finite().then_some(f64::from(r))
                    } else {
                        None
                    };
                    expr_vals.push(out_v);
                    expr_names.push(format!("b{}", ei + 1));
                }
                return Ok(PointResult {
                    coordinates: [lon, lat],
                    values: expr_vals,
                    band_names: expr_names,
                });
            }
            Ok(PointResult {
                coordinates: [lon, lat],
                values: slot_vals,
                band_names: names,
            })
        }
    }

    fn statistics(
        &self,
        opts: &DatasetStatsOpts,
    ) -> impl std::future::Future<Output = Result<DatasetStatistics, TilerError>> + cogzilla_io::MaybeSend
    {
        let info = self.info();
        let ctx = Arc::clone(&self.ctx);
        let assets = self.assets.clone();
        let slot_bands = self.slot_bands.clone();
        let slot_descriptions = self.slot_descriptions.clone();
        let rewritten_expr = self.rewritten_expr.clone();
        let opts = opts.clone();
        async move {
            let dim = opts.max_size.clamp(16, 1024);
            let geobox = GeoBox::from_bbox(info.bounds_wgs84, CrsModel::Geographic, dim, dim)?;
            let mut read_opts = ReadOpts {
                bands: BandSelection::All,
                unscale: opts.unscale,
                nodata_override: opts.nodata_override.map(f64::from),
                ortho: opts.ortho.clone(),
                ..Default::default()
            };
            if let Some(ref expr_str) = rewritten_expr {
                let parts: Vec<ExprProgram> = expr_str
                    .split(';')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(|p| ExprProgram::compile(p).map_err(TilerError::BadRequest))
                    .collect::<Result<Vec<_>, _>>()?;
                if parts.len() == 1 {
                    read_opts.bands = BandSelection::Expr(parts.into_iter().next().unwrap());
                } else if !parts.is_empty() {
                    read_opts.bands = BandSelection::ExprMulti(parts);
                }
            }
            let buf = read_mixed_raster_geobox(
                &ctx,
                &assets,
                slot_bands.as_deref(),
                &slot_descriptions,
                &geobox,
                &read_opts,
            )
            .await?;
            let n = buf.pixels();
            let alpha = buf.mask.to_alpha_vec(n);
            let mut stats = DatasetStatistics::new();
            for b in 0..buf.bands() {
                let vals = buf.band_to_f32(b).unwrap_or_default();
                let mut valid_vals = Vec::with_capacity(vals.len());
                for (v, &a) in vals.into_iter().zip(alpha.iter()) {
                    if a != 0 && v.is_finite() {
                        valid_vals.push(v);
                    }
                }
                let name = buf
                    .band_meta
                    .get(b)
                    .map(|m| m.name.clone())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| format!("b{}", b + 1));
                let jv = cogzilla_zonal::compute_f32_band_stats(&valid_vals, &name, &opts.stats);
                stats
                    .bands
                    .insert(format!("b{}", b + 1), json_to_band_stats(&jv));
            }
            Ok(stats)
        }
    }
}

fn json_to_band_stats(v: &serde_json::Value) -> cogzilla_zonal::BandStats {
    use cogzilla_zonal::{BandHistogram, BandStats, StatCount, StatScalar};
    let f = |k: &str| v.get(k).and_then(|x| x.as_f64());
    let u = |k: &str| v.get(k).and_then(|x| x.as_u64()).unwrap_or(0) as usize;
    let hist = v
        .get("histogram")
        .and_then(|h| h.as_array())
        .and_then(|arr| {
            let counts: Vec<u64> = arr
                .first()?
                .as_array()?
                .iter()
                .filter_map(|x| x.as_u64())
                .collect();
            let edges: Vec<f64> = arr
                .get(1)?
                .as_array()?
                .iter()
                .filter_map(|x| x.as_f64())
                .collect();
            Some(BandHistogram::NumericInt(counts, edges))
        })
        .unwrap_or_else(|| BandHistogram::NumericInt(Vec::new(), Vec::new()));
    BandStats {
        min: f("min").map(StatScalar::F64),
        max: f("max").map(StatScalar::F64),
        mean: f("mean"),
        count: StatCount::Int(u("count")),
        sum: f("sum").unwrap_or(0.0),
        std: f("std"),
        median: f("median").map(StatScalar::F64),
        majority: f("majority").map(StatScalar::F64),
        minority: f("minority").map(StatScalar::F64),
        unique: StatCount::Int(u("unique")),
        valid_percent: f("valid_percent").unwrap_or(0.0),
        masked_pixels: StatCount::Int(u("masked_pixels")),
        valid_pixels: StatCount::Int(u("valid_pixels")),
        percentiles: Vec::new(),
        histogram: hist,
        categories: None,
        category_areas: None,
        area: None,
        length: None,
        description: v
            .get("description")
            .and_then(|x| x.as_str())
            .map(str::to_string),
    }
}

/// Convenience helper: sample a single [`StacRasterAsset`] into a `(1, H, W)` [`RasterBuffer`].
pub async fn sample_asset_to_buffer<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    asset: &StacRasterAsset,
    band_1based: u16,
    geobox: &GeoBox,
    opts: &ReadOpts,
) -> Result<RasterBuffer, TilerError> {
    let w = geobox.width as usize;
    let h = geobox.height as usize;
    let plane = sample_slot_plane(
        ctx,
        asset,
        band_1based,
        geobox.bounds(),
        &geobox.crs,
        w,
        h,
        None,
        opts.resample,
        opts.nodata_override.map(|v| v as f32),
        opts.return_mask,
        opts.unscale,
        &opts.ortho,
        false,
    )
    .await?;
    let mut alpha = vec![255u8; w * h];
    let mut all_valid = true;
    for (i, &v) in plane.iter().enumerate() {
        if !v.is_finite() {
            alpha[i] = 0;
            all_valid = false;
        }
    }
    let data = RasterPlanes::from_f32_planes(&[plane.as_slice()]);
    Ok(RasterBuffer {
        geobox: geobox.clone(),
        storage: RasterStorage::ContiguousChw { bands: 1, data },
        mask: if all_valid {
            RasterMask::AllValid
        } else {
            RasterMask::AlphaU8(alpha)
        },
        band_meta: vec![BandMeta {
            name: format!("b{band_1based}"),
            source_sample_type: asset.sample_type(),
            ..Default::default()
        }],
    })
}
