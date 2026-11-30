//! [`StacReader<S>`] and [`StacMultiEpochReader<S>`] implementing [`DatasetReader`].

use std::sync::Arc;

use cogzilla_kernel::ExprProgram;
use cogzilla_proj::CrsModel;
use cogzilla_raster::SampleType;
use cogzilla_tms::GeoBox;
use futures_util::future::try_join_all;

use crate::block_store::CogBlockStore;
use crate::buffer::{BandMeta, RasterBuffer};
use crate::cog::TilerContext;
use crate::cog_reader::CogReader;
use crate::error::TilerError;
use crate::multi_cog::MultiCogReader;
use crate::plan::{
    BandSelection, DatasetInfo, DatasetStatistics, DatasetStatsOpts, EncodedOutput, PointOpts,
    PointResult, ReadOpts, RenderPath, RenderPlan, RenderStyle, TilerOutputFormat,
};
use crate::reader::{DatasetReader, render_via_read};
use crate::stac::assets::{
    ResolvedAssets, StacRasterAsset, finalize_multi_epoch_expr, multi_epoch_slot_epochs,
    open_multi_epoch_assets, open_stac_assets,
};
use crate::stac::item::{
    AssetSpec, EpochFootprintMode, MultiEpochPlan, StacItem, StacZarrSlotOpts, load_stac_epochs,
    load_stac_item, plan_multi_epoch_stac,
};
use crate::stac::multi_asset::{
    f32_planes_to_raster_buffer, read_mixed_raster_geobox, render_mixed_raster_bbox_with_ortho,
    sample_slot_plane,
};
use crate::stac::server_helpers::expression_parts;
use crate::zarr::{ZarrByteStore, compute_zarr_asset_stats_typed, query_zarr_point_value};

fn asset_dataset_info<S: CogBlockStore, Z: cogzilla_io::ByteStore>(
    ctx: &Arc<TilerContext<S>>,
    asset: &StacRasterAsset<Z>,
) -> DatasetInfo {
    match asset {
        StacRasterAsset::Cog(cog) => CogReader::from_opened(Arc::clone(ctx), Arc::clone(cog)).info(),
        StacRasterAsset::Zarr(z) => z.dataset_info(),
    }
}

fn asset_dataset_info_with_ortho<S: CogBlockStore, Z: cogzilla_io::ByteStore>(
    ctx: &Arc<TilerContext<S>>,
    asset: &StacRasterAsset<Z>,
    ortho: &crate::ortho::OrthoOptions,
) -> Result<DatasetInfo, TilerError> {
    match asset {
        StacRasterAsset::Cog(cog) => {
            CogReader::from_opened(Arc::clone(ctx), Arc::clone(cog)).info_with_ortho(ortho)
        }
        StacRasterAsset::Zarr(z) => Ok(z.dataset_info()),
    }
}

fn compute_assets_info<S: CogBlockStore, Z: cogzilla_io::ByteStore>(
    ctx: &Arc<TilerContext<S>>,
    assets: &[StacRasterAsset<Z>],
    names: &[String],
    fallback_bbox: Option<[f64; 4]>,
    mode: EpochFootprintMode,
) -> DatasetInfo {
    let infos: Vec<DatasetInfo> = assets.iter().map(|a| asset_dataset_info(ctx, a)).collect();
    combine_asset_infos(infos, names, fallback_bbox, mode)
}

fn compute_assets_info_with_ortho<S: CogBlockStore, Z: cogzilla_io::ByteStore>(
    ctx: &Arc<TilerContext<S>>,
    assets: &[StacRasterAsset<Z>],
    names: &[String],
    fallback_bbox: Option<[f64; 4]>,
    mode: EpochFootprintMode,
    ortho: &crate::ortho::OrthoOptions,
) -> Result<DatasetInfo, TilerError> {
    let infos: Vec<DatasetInfo> = assets
        .iter()
        .map(|a| asset_dataset_info_with_ortho(ctx, a, ortho))
        .collect::<Result<_, _>>()?;
    Ok(combine_asset_infos(infos, names, fallback_bbox, mode))
}

fn combine_asset_infos(
    infos: Vec<DatasetInfo>,
    names: &[String],
    fallback_bbox: Option<[f64; 4]>,
    mode: EpochFootprintMode,
) -> DatasetInfo {
    let mut bounds: Option<[f64; 4]> = None;
    let mut first_info: Option<DatasetInfo> = None;
    let n_assets = infos.len();

    for info in infos {
        let ab = info.bounds_wgs84;
        if first_info.is_none() {
            first_info = Some(info);
        }
        bounds = Some(match (bounds, mode) {
            (None, _) => ab,
            (Some(cur), EpochFootprintMode::Union) => {
                [cur[0].min(ab[0]), cur[1].min(ab[1]), cur[2].max(ab[2]), cur[3].max(ab[3])]
            }
            (Some(cur), EpochFootprintMode::Intersection) => {
                [cur[0].max(ab[0]), cur[1].max(ab[1]), cur[2].min(ab[2]), cur[3].min(ab[3])]
            }
        });
    }

    let bounds_wgs84 = bounds.or(fallback_bbox).unwrap_or([-180.0, -90.0, 180.0, 90.0]);
    match first_info {
        Some(base) => DatasetInfo {
            bounds_wgs84,
            band_count: n_assets as u16,
            band_descriptions: names.to_vec(),
            ..base
        },
        None => DatasetInfo {
            bounds_wgs84,
            minzoom: 0,
            maxzoom: 24,
            width: 0,
            height: 0,
            band_count: 0,
            sample_type: SampleType::Float32,
            nodata: None,
            band_descriptions: names.to_vec(),
            crs: None,
        },
    }
}

fn apply_rewritten_expr_selection(
    rewritten_expr: Option<&str>,
    bands: &mut BandSelection,
) -> Result<(), TilerError> {
    if matches!(bands, BandSelection::All)
        && let Some(expr_str) = rewritten_expr
    {
        let mut parts: Vec<ExprProgram> = expression_parts(expr_str)
            .map(|p| ExprProgram::compile(p).map_err(TilerError::BadRequest))
            .collect::<Result<Vec<_>, _>>()?;
        if parts.len() == 1
            && let Some(only) = parts.pop()
        {
            *bands = BandSelection::Expr(only);
        } else if !parts.is_empty() {
            *bands = BandSelection::ExprMulti(parts);
        }
    }
    Ok(())
}

async fn sample_assets_point_values<S: CogBlockStore, Z: ZarrByteStore>(
    ctx: &Arc<TilerContext<S>>,
    assets: &[StacRasterAsset<Z>],
    slot_bands: Option<&[u16]>,
    lon: f64,
    lat: f64,
    opts: &PointOpts,
) -> Result<Vec<Option<f64>>, TilerError> {
    let futs = assets.iter().enumerate().map(|(idx, asset)| {
        let ctx = Arc::clone(ctx);
        let opts = opts.clone();
        let band_1based = slot_bands.and_then(|sb| sb.get(idx).copied()).unwrap_or(1);
        async move {
            match asset {
                StacRasterAsset::Cog(cog) => {
                    let pr = CogReader::from_opened(ctx, Arc::clone(cog))
                        .point(lon, lat, &opts)
                        .await?;
                    Ok::<_, TilerError>(pr.values.get((band_1based - 1) as usize).copied().flatten())
                }
                StacRasterAsset::Zarr(z) => {
                    let pr = query_zarr_point_value(
                        z, lon, lat, lon, lat, opts.unscale, opts.nodata_override,
                    )
                    .await?;
                    Ok::<_, TilerError>(pr.values.first().copied().flatten())
                }
            }
        }
    });
    try_join_all(futs).await
}

/// Single-item STAC dataset reader supporting homogeneous COG, mixed-resolution COG+COG,
/// and mixed COG+Zarr assets.
pub struct StacReader<S: CogBlockStore, Z: ZarrByteStore = S> {
    pub ctx: Arc<TilerContext<S>>,
    pub item: Arc<StacItem>,
    pub asset_names: Vec<String>,
    pub assets: ResolvedAssets<Z>,
    pub slot_bands: Option<Vec<u16>>,
    pub rewritten_expr: Option<String>,
}

impl<S: CogBlockStore, Z: ZarrByteStore> std::fmt::Debug for StacReader<S, Z> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StacReader")
            .field("item_id", &self.item.id)
            .field("asset_names", &self.asset_names)
            .field("slot_bands", &self.slot_bands)
            .field("rewritten_expr", &self.rewritten_expr)
            .finish_non_exhaustive()
    }
}

impl<S: CogBlockStore, Z: ZarrByteStore> StacReader<S, Z> {
    /// Construct a [`StacReader`] from already-opened raster assets (preserving server caches,
    /// Zarr selection options, and expanded per-slot band indices).
    pub fn from_opened(
        ctx: Arc<TilerContext<S>>,
        item: Arc<StacItem>,
        asset_names: Vec<String>,
        assets: ResolvedAssets<Z>,
        slot_bands: Option<Vec<u16>>,
        rewritten_expr: Option<String>,
    ) -> Self {
        Self { ctx, item, asset_names, assets, slot_bands, rewritten_expr }
    }

    /// Return the rewritten `b1..bN` expression, if an asset-named expression was supplied.
    pub fn rewritten_expr(&self) -> Option<&str> {
        self.rewritten_expr.as_deref()
    }

    /// Compute dataset metadata applying explicit RPC00B orthorectification options to COG assets.
    pub fn info_with_ortho(
        &self,
        ortho: &crate::ortho::OrthoOptions,
    ) -> Result<DatasetInfo, TilerError> {
        let poly = self.assets.as_polymorphic();
        compute_assets_info_with_ortho(
            &self.ctx,
            &poly,
            &self.asset_names,
            self.item.bbox,
            EpochFootprintMode::Union,
            ortho,
        )
    }

    /// Sample every asset concurrently at `(lon, lat)`, preserving all bands of each asset
    /// (needed by HTTP `/stac/point/{lon},{lat}` when assets are multi-band COGs).
    pub async fn point_per_asset(
        &self,
        lon: f64,
        lat: f64,
        opts: &PointOpts,
    ) -> Result<Vec<PointResult>, TilerError> {
        let poly = self.assets.as_polymorphic();
        let futs = poly.into_iter().map(|asset| {
            let ctx = Arc::clone(&self.ctx);
            let opts = opts.clone();
            async move {
                match asset {
                    StacRasterAsset::Cog(cog) => {
                        CogReader::from_opened(ctx, cog).point(lon, lat, &opts).await
                    }
                    StacRasterAsset::Zarr(z) => {
                        query_zarr_point_value(
                            &z, lon, lat, lon, lat, opts.unscale, opts.nodata_override,
                        )
                        .await
                    }
                }
            }
        });
        try_join_all(futs).await
    }
}

impl<S: CogBlockStore + ZarrByteStore> StacReader<S, S> {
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
        Self::from_item_with_opts(ctx, item, requested_assets, &[], None, None, None, expr_raw, nodata).await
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
            &ctx, &item, requested_assets, slot_zarr_opts, top_variable, top_group, expr_raw, nodata,
        )
        .await?;
        Ok(Self { ctx, item, asset_names, assets, slot_bands, rewritten_expr })
    }
}

impl<S: CogBlockStore, Z: ZarrByteStore> DatasetReader for StacReader<S, Z> {
    fn info(&self) -> DatasetInfo {
        let poly = self.assets.as_polymorphic();
        compute_assets_info(&self.ctx, &poly, &self.asset_names, self.item.bbox, EpochFootprintMode::Union)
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
            apply_rewritten_expr_selection(rewritten_expr.as_deref(), &mut opts.bands)?;
            if slot_bands.is_none()
                && let ResolvedAssets::AllCog(ref cogs) = assets
                && cogs.len() == 1
            {
                return CogReader::from_opened(Arc::clone(&ctx), Arc::clone(&cogs[0]))
                    .read(&geobox, &opts)
                    .await;
            }
            let poly = assets.as_polymorphic();
            read_mixed_raster_geobox(&ctx, &poly, slot_bands.as_deref(), &asset_names, &geobox, &opts).await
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
            let poly = assets.as_polymorphic();

            // 1. Direct single-asset or all-COG delegation when no per-slot band remapping is needed:
            // preserves zero-decode JPEG/WebP passthrough, GPU compute, and fused SIMD/CPU paths.
            if slot_bands.is_none() {
                if let [StacRasterAsset::Cog(cog)] = poly.as_slice() {
                    return CogReader::from_opened(ctx, Arc::clone(cog))
                        .render(&geobox, &plan)
                        .await;
                }
                if poly.len() > 1 && poly.iter().all(|a| matches!(a, StacRasterAsset::Cog(_))) {
                    let cogs = poly
                        .iter()
                        .filter_map(|a| a.as_cog().cloned())
                        .collect();
                    return MultiCogReader::new(ctx, cogs)
                        .render(&geobox, &plan)
                        .await;
                }
            }

            let target_geobox = if plan.buffer_px > 0 {
                geobox.pad_pixels(plan.buffer_px).unwrap_or_else(|_| geobox.clone())
            } else {
                geobox.clone()
            };

            if let RenderStyle::Vector {
                band_1based, ref math, mode, spec, mvt_buffer, ..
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
                let buf = read_mixed_raster_geobox(
                    &ctx, &poly, slot_bands.as_deref(), &asset_names, &target_geobox, &read_opts,
                )
                .await?;
                let plane = buf
                    .band_to_f32(0)
                    .ok_or_else(|| TilerError::BadRequest("missing vector source band".into()))?;
                let (w, h) = (target_geobox.width as usize, target_geobox.height as usize);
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
                    crate::plan::VectorExtractMode::Contours => crate::vector::VectorExtractMode::Contours,
                    crate::plan::VectorExtractMode::Isobands => crate::vector::VectorExtractMode::Isobands,
                    crate::plan::VectorExtractMode::Polygonize => crate::vector::VectorExtractMode::Polygonize,
                };
                let cspec = crate::vector::ContourExtractSpec {
                    increment: f64::from(spec.increment),
                    minz: spec.minz.map(f64::from),
                    maxz: spec.maxz.map(f64::from),
                };
                return match plan.format {
                    TilerOutputFormat::Mvt => {
                        let bytes = crate::vector::extract_vector_mvt(&grid, geobox.bounds(), vmode, &cspec, mvt_buffer)?;
                        Ok(EncodedOutput {
                            bytes: bytes::Bytes::from(bytes),
                            content_type: TilerOutputFormat::Mvt.content_type(),
                            path: RenderPath::FusedCpu,
                        })
                    }
                    _ => {
                        let bytes = crate::vector::extract_vector_geojson(&grid, &target_geobox.crs, &CrsModel::Geographic, vmode, &cspec)?;
                        Ok(EncodedOutput {
                            bytes: bytes::Bytes::from(bytes),
                            content_type: TilerOutputFormat::GeoJson.content_type(),
                            path: RenderPath::FusedCpu,
                        })
                    }
                };
            }

            // 2. Fused polymorphic multi-asset renderer for mixed COG+Zarr or per-slot band remapping.
            let raster_fmt = match plan.format {
                TilerOutputFormat::Raster(out_fmt) => Some(out_fmt),
                TilerOutputFormat::Auto => Some(cogzilla_kernel::OutputFormat::Png),
                TilerOutputFormat::GeoTiff(_) => None,
                TilerOutputFormat::GeoJson | TilerOutputFormat::Mvt => {
                    return Err(TilerError::BadRequest(
                        "vector output format requires RenderStyle::Vector".into(),
                    ));
                }
            };
            if let Some(out_fmt) = raster_fmt
                && !matches!(plan.style, RenderStyle::Vector { .. })
            {
                let bytes = render_mixed_raster_bbox_with_ortho(
                    &ctx,
                    &poly,
                    target_geobox.bounds(),
                    &target_geobox.crs,
                    false,
                    target_geobox.width as usize,
                    target_geobox.height as usize,
                    None,
                    &plan.style,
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
                    path: RenderPath::FusedCpu,
                });
            }

            // 3. Fallback (e.g. GeoTIFF output over mixed COG+Zarr assets) via read + encode.
            let bands = match &plan.style {
                RenderStyle::SingleBand { band_1based, .. } => BandSelection::Indices(vec![*band_1based]),
                RenderStyle::Rgb { bands_1based, .. } => BandSelection::Indices(bands_1based.to_vec()),
                RenderStyle::MultiBand { bands_1based } => BandSelection::Indices(bands_1based.clone()),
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
            let buf = read_mixed_raster_geobox(
                &ctx, &poly, slot_bands.as_deref(), &asset_names, &target_geobox, &read_opts,
            )
            .await?;
            crate::reader::encode_raster_buffer(&buf, &plan)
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
            let values =
                sample_assets_point_values(&ctx, &poly, slot_bands.as_deref(), lon, lat, &opts).await?;
            Ok(PointResult { coordinates: [lon, lat], values, band_names: names })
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
                let name = names.get(idx).cloned().unwrap_or_else(|| format!("b{}", idx + 1));
                let sub = match asset {
                    StacRasterAsset::Cog(cog) => {
                        CogReader::from_opened(Arc::clone(&ctx), Arc::clone(cog)).statistics(&opts).await?
                    }
                    StacRasterAsset::Zarr(z) => {
                        compute_zarr_asset_stats_typed(
                            ctx.gpu.as_deref(),
                            Some(&ctx.stats),
                            z,
                            &opts,
                        )
                        .await?
                    }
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
pub struct StacMultiEpochReader<S: CogBlockStore + ZarrByteStore> {
    pub ctx: Arc<TilerContext<S>>,
    pub items: Vec<Arc<StacItem>>,
    pub plan: MultiEpochPlan,
    pub assets: Vec<StacRasterAsset<S>>,
    pub slot_bands: Option<Vec<u16>>,
    pub slot_epochs: Vec<usize>,
    pub rewritten_expr: Option<String>,
    pub slot_descriptions: Vec<String>,
}

impl<S: CogBlockStore + ZarrByteStore> std::fmt::Debug for StacMultiEpochReader<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StacMultiEpochReader")
            .field("item_count", &self.items.len())
            .field("plan", &self.plan)
            .field("asset_count", &self.assets.len())
            .field("slot_bands", &self.slot_bands)
            .field("rewritten_expr", &self.rewritten_expr)
            .finish_non_exhaustive()
    }
}

impl<S: CogBlockStore + ZarrByteStore> StacMultiEpochReader<S> {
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
        Self::from_items(ctx, items, asset_specs, asset_bidx_by_name, expr_raw, top_bidx, nodata, asset_as_band).await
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
        let plan = plan_multi_epoch_stac(&items, asset_specs, asset_bidx_by_name, expr_raw, top_bidx)?;
        let resolved = open_multi_epoch_assets(&ctx, &items, &plan, None, None, nodata).await?;
        let pre_assets = resolved.into_raster_assets();
        let slot_epochs = multi_epoch_slot_epochs(&plan, &pre_assets, asset_as_band);
        let (assets, slot_bands, rewritten_expr, slot_descriptions) =
            finalize_multi_epoch_expr(&items, &plan, pre_assets, expr_raw, asset_as_band)?;
        Ok(Self {
            ctx, items, plan, assets, slot_bands, slot_epochs, rewritten_expr, slot_descriptions,
        })
    }

    pub fn footprint_mode(&self) -> EpochFootprintMode {
        self.plan.footprint_mode
    }

    pub fn rewritten_expr(&self) -> Option<&str> {
        self.rewritten_expr.as_deref()
    }
}

impl<S: CogBlockStore + ZarrByteStore> DatasetReader for StacMultiEpochReader<S> {
    fn info(&self) -> DatasetInfo {
        compute_assets_info(
            &self.ctx, &self.assets, &self.slot_descriptions,
            self.items.first().and_then(|i| i.bbox), self.plan.footprint_mode,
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
            apply_rewritten_expr_selection(rewritten_expr.as_deref(), &mut opts.bands)?;
            read_mixed_raster_geobox(&ctx, &assets, slot_bands.as_deref(), &slot_descriptions, &geobox, &opts).await
        }
    }

    fn render(
        &self,
        geobox: &GeoBox,
        plan: &RenderPlan,
    ) -> impl std::future::Future<Output = Result<EncodedOutput, TilerError>> + cogzilla_io::MaybeSend
    {
        // Multi-epoch (`2..=4` STAC items) change-detection readers rewrite `t1_`..`t4_`
        // expressions across heterogeneous epoch assets with Intersection/Union footprint masking,
        // so rendering delegates through `read` -> `encode_raster_buffer` (`RenderPath::Generic`).
        let geobox = geobox.clone();
        let plan = plan.clone();
        async move { render_via_read(self, &geobox, &plan).await }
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
            let slot_vals =
                sample_assets_point_values(&ctx, &assets, slot_bands.as_deref(), lon, lat, &opts).await?;
            if let Some(ref expr_str) = rewritten_expr {
                let mut expr_vals = Vec::new();
                let mut expr_names = Vec::new();
                for (ei, part) in expression_parts(expr_str).enumerate() {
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
                    let out_v = all_valid.then(|| prog.eval(&b_vals)).filter(|r| r.is_finite()).map(f64::from);
                    expr_vals.push(out_v);
                    expr_names.push(format!("b{}", ei + 1));
                }
                return Ok(PointResult { coordinates: [lon, lat], values: expr_vals, band_names: expr_names });
            }
            Ok(PointResult { coordinates: [lon, lat], values: slot_vals, band_names: names })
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
            apply_rewritten_expr_selection(rewritten_expr.as_deref(), &mut read_opts.bands)?;
            let buf = read_mixed_raster_geobox(
                &ctx, &assets, slot_bands.as_deref(), &slot_descriptions, &geobox, &read_opts,
            )
            .await?;
            let alpha = buf.mask.to_alpha_vec(buf.pixels());
            let mut stats = DatasetStatistics::new();
            for b in 0..buf.bands() {
                let valid_vals: Vec<f32> = buf
                    .band_to_f32(b)
                    .unwrap_or_default()
                    .into_iter()
                    .zip(alpha.iter())
                    .filter_map(|(v, &a)| (a != 0 && v.is_finite()).then_some(v))
                    .collect();
                let name = buf
                    .band_meta
                    .get(b)
                    .map(|m| m.name.clone())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| format!("b{}", b + 1));
                let jv = cogzilla_zonal::compute_f32_band_stats(&valid_vals, &name, &opts.stats);
                stats.bands.insert(format!("b{}", b + 1), json_to_band_stats(&jv));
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
            let counts: Vec<u64> = arr.first()?.as_array()?.iter().filter_map(|x| x.as_u64()).collect();
            let edges: Vec<f64> = arr.get(1)?.as_array()?.iter().filter_map(|x| x.as_f64()).collect();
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
        description: v.get("description").and_then(|x| x.as_str()).map(str::to_string),
    }
}

/// Convenience helper: sample a single [`StacRasterAsset`] into a `(1, H, W)` [`RasterBuffer`].
pub async fn sample_asset_to_buffer<S: CogBlockStore, Z: ZarrByteStore>(
    ctx: &TilerContext<S>,
    asset: &StacRasterAsset<Z>,
    band_1based: u16,
    geobox: &GeoBox,
    opts: &ReadOpts,
) -> Result<RasterBuffer, TilerError> {
    let plane = sample_slot_plane(
        ctx, asset, band_1based, geobox.bounds(), &geobox.crs,
        geobox.width as usize, geobox.height as usize, None, opts.resample,
        opts.nodata_override.map(|v| v as f32), opts.return_mask, opts.unscale, &opts.ortho, false,
    )
    .await?;
    let meta = vec![BandMeta {
        name: format!("b{band_1based}"),
        source_sample_type: asset.sample_type(),
        ..Default::default()
    }];
    Ok(f32_planes_to_raster_buffer(geobox.clone(), vec![plane], meta))
}
