//! [`StacReader<S>`] and [`StacMultiEpochReader<S>`] implementing [`DatasetReader`].

use std::sync::Arc;

use cogzilla_kernel::ExprProgram;
use cogzilla_tiff::geotiff::write_geotiff_typed_f32_chw_with_options;
use cogzilla_proj::CrsModel;
use cogzilla_raster::SampleType;
use cogzilla_tms::GeoBox;
use futures_util::future::try_join_all;

use crate::block_store::CogBlockStore;
use crate::buffer::RasterBuffer;
use crate::cog::TilerContext;
use crate::cog_reader::{
    CogReader, encode_vector_grid, raster_buffer_to_statistics, vector_sample_geobox,
};
use crate::error::TilerError;
use crate::multi_cog::MultiCogReader;
use crate::plan::{
    BandSelection, DatasetInfo, DatasetStatistics, DatasetStatsOpts, EncodedOutput, PointOpts,
    PointResult, ReadOpts, RenderPath, RenderPlan, RenderStyle,
};
use crate::reader::{DatasetReader, render_via_read};
use crate::stac::assets::{
    ResolvedAssets, StacRasterAsset, finalize_multi_epoch_expr, multi_epoch_slot_epochs,
    open_multi_epoch_assets, open_stac_assets,
};
use crate::stac::item::{
    AssetSpec, EpochFootprintMode, MultiEpochPlan, StacItem, load_stac_epochs,
    load_stac_item, plan_multi_epoch_stac,
};
use crate::stac::multi_asset::{read_mixed_raster_geobox, render_mixed_raster_bbox_with_ortho};
use crate::stac::server_helpers::expression_parts;
use crate::stac::ZarrByteStore;
#[cfg(feature = "zarr")]
use crate::zarr::{compute_zarr_asset_stats_typed, query_zarr_point_value};

fn asset_dataset_info<S: CogBlockStore, Z: cogzilla_io::ByteStore>(
    ctx: &Arc<TilerContext<S>>,
    asset: &StacRasterAsset<Z>,
) -> DatasetInfo {
    match asset {
        StacRasterAsset::Cog(cog) => CogReader::from_opened(Arc::clone(ctx), Arc::clone(cog)).info(),
        #[cfg(feature = "zarr")]
        StacRasterAsset::Zarr(z) => z.dataset_info(),
        #[cfg(not(feature = "zarr"))]
        StacRasterAsset::_Phantom(_, never) => match *never {},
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
        #[cfg(feature = "zarr")]
        StacRasterAsset::Zarr(z) => Ok(z.dataset_info()),
        #[cfg(not(feature = "zarr"))]
        StacRasterAsset::_Phantom(_, never) => match *never {},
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
    if infos.is_empty() && fallback_bbox.is_none() {
        return Err(TilerError::BadRequest(
            "STAC item has no georeferenced assets or bbox; bounds are unavailable".into(),
        ));
    }
    let combined = combine_asset_infos(infos, names, fallback_bbox, mode);
    if !combined.bounds_wgs84.iter().all(|v| v.is_finite())
        || combined.bounds_wgs84[1] >= combined.bounds_wgs84[3]
    {
        return Err(TilerError::BadRequest(
            "STAC item has non-finite or empty WGS84 bounds".into(),
        ));
    }
    Ok(combined)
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
                #[cfg(feature = "zarr")]
                StacRasterAsset::Zarr(z) => {
                    let pr = query_zarr_point_value(
                        z, lon, lat, lon, lat, opts.unscale, opts.nodata_override,
                    )
                    .await?;
                    Ok::<_, TilerError>(pr.values.first().copied().flatten())
                }
                #[cfg(not(feature = "zarr"))]
                StacRasterAsset::_Phantom(_, never) => match *never {},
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
    /// Construct a [`StacReader`] from already-opened raster assets (preserving caches,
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
    /// (useful when assets are multi-band COGs).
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
                    #[cfg(feature = "zarr")]
                    StacRasterAsset::Zarr(z) => {
                        query_zarr_point_value(
                            &z, lon, lat, lon, lat, opts.unscale, opts.nodata_override,
                        )
                        .await
                    }
                    #[cfg(not(feature = "zarr"))]
                    StacRasterAsset::_Phantom(_, never) => match never {},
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
        nodata: Option<f64>,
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
        nodata: Option<f64>,
    ) -> Result<Self, TilerError> {
        Self::from_item_with_opts(
            ctx,
            item,
            requested_assets,
            None,
            &crate::stac::assets::OpenStacAssetsOpts {
                slot_zarr_opts: &[],
                top_variable: None,
                top_group: None,
                expr_raw,
                nodata,
            },
        )
        .await
    }

    /// Open requested raster assets with per-slot Zarr options and optional per-slot band indices.
    pub async fn from_item_with_opts(
        ctx: Arc<TilerContext<S>>,
        item: Arc<StacItem>,
        requested_assets: &[String],
        slot_bands: Option<Vec<u16>>,
        opts: &crate::stac::assets::OpenStacAssetsOpts<'_>,
    ) -> Result<Self, TilerError> {
        let (asset_names, assets, rewritten_expr) =
            open_stac_assets(&ctx, &item, requested_assets, opts).await?;
        Ok(Self { ctx, item, asset_names, assets, slot_bands, rewritten_expr })
    }
}

impl<S: CogBlockStore, Z: ZarrByteStore> DatasetReader for StacReader<S, Z> {
    fn working_mem(&self) -> Option<&Arc<cogzilla_raster::WorkingMemoryBudget>> {
        Some(&self.ctx.working_mem)
    }

    fn info(&self) -> DatasetInfo {
        let poly = self.assets.as_polymorphic();
        compute_assets_info(&self.ctx, &poly, &self.asset_names, self.item.bbox, EpochFootprintMode::Union)
    }

    fn try_info(&self) -> Result<DatasetInfo, TilerError> {
        self.info_with_ortho(&crate::ortho::OrthoOptions::default())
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
            use crate::output::product::ValidatedProduct;

            let product = ValidatedProduct::classify(&plan.style, &plan.format)?;
            let caller_grid = crate::plan::grid::ValidatedGrid::try_new(&geobox)?;
            let poly = assets.as_polymorphic();

            // 1. Direct single-asset or all-COG delegation when no per-slot band remapping is needed:
            // preserves zero-decode JPEG/WebP passthrough, GPU compute, and fused SIMD/CPU paths.
            // Pass the original `geobox` and `plan` so padding happens once inside the delegate.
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

            let target_geobox = caller_grid.padded_geobox(plan.buffer_px)?;
            let target_grid = crate::plan::grid::ValidatedGrid::try_new(&target_geobox)?;

            let out_fmt = match product {
                ValidatedProduct::VectorMvt | ValidatedProduct::VectorGeoJson => {
                    let RenderStyle::Vector {
                        band_1based,
                        ref math,
                        mode,
                        spec,
                        mvt_buffer,
                        corner_lattice,
                        ..
                    } = plan.style
                    else {
                        unreachable!("ValidatedProduct::Vector* guarantees RenderStyle::Vector");
                    };
                    let bands = match math {
                        Some(prog) => BandSelection::Expr(prog.clone()),
                        None => BandSelection::Indices(vec![band_1based]),
                    };
                    let sample_geobox = vector_sample_geobox(&target_geobox, corner_lattice)?;
                    let read_opts = ReadOpts {
                        bands,
                        resample: plan.resample,
                        unscale: plan.unscale,
                        nodata_override: plan.nodata_override,
                        return_mask: true,
                        ortho: plan.ortho.clone(),
                    };
                    let buf = read_mixed_raster_geobox(
                        &ctx,
                        &poly,
                        slot_bands.as_deref(),
                        &asset_names,
                        &sample_geobox,
                        &read_opts,
                    )
                    .await?;
                    let plane = buf
                        .band_to_f32(0)
                        .ok_or_else(|| TilerError::BadRequest("missing vector source band".into()))?;
                    let grid_vals: Vec<f64> = plane.into_iter().map(f64::from).collect();
                    return encode_vector_grid(
                        grid_vals,
                        &crate::cog_reader::EncodeVectorGridParams {
                            target_geobox: &target_geobox,
                            clip_bbox: geobox.bounds(),
                            grid_w: sample_geobox.width,
                            grid_h: sample_geobox.height,
                            mode,
                            spec: &spec,
                            mvt_buffer,
                            corner_lattice,
                            format: &plan.format,
                        },
                    );
                }
                // 2. GeoTIFF output over mixed COG+Zarr or per-slot band remapping via full renderer.
                ValidatedProduct::GeoTiff(gt_opts) => {
                    // Envelope-only polymorphic multi-asset raster paths require a north-up GeoBox.
                    target_grid.require_north_up("StacReader multi-asset render")?;
                    crate::reader::check_geotiff_render_dims(&target_geobox)?;
                    let epsg = crate::reader::geobox_geotiff_epsg(&target_geobox)?;
                    let all_cogs = poly.iter().all(|a| matches!(a, StacRasterAsset::Cog(_)));
                    let raw_style = matches!(
                        plan.style,
                        RenderStyle::SingleBand { .. }
                            | RenderStyle::Rgb { .. }
                            | RenderStyle::MultiBand { .. }
                    );
                    let out_sample_type = if all_cogs && raw_style && !plan.unscale {
                        poly.iter()
                            .filter_map(|a| match a {
                                StacRasterAsset::Cog(c) => Some(c.index.full_res().sample_type),
                                #[cfg(feature = "zarr")]
                                StacRasterAsset::Zarr(_) => None,
                                #[cfg(not(feature = "zarr"))]
                                StacRasterAsset::_Phantom(_, never) => match *never {},
                            })
                            .reduce(crate::array_type::wider_type)
                            .unwrap_or(SampleType::Float32)
                    } else {
                        SampleType::Float32
                    };
                    let use_wide_f64 = all_cogs
                        && raw_style
                        && !plan.unscale
                        && matches!(
                            out_sample_type,
                            SampleType::Uint32
                                | SampleType::Int32
                                | SampleType::Uint64
                                | SampleType::Int64
                                | SampleType::Float64
                        );
                    let raw = render_mixed_raster_bbox_with_ortho(
                        &ctx,
                        &poly,
                        &crate::bbox::BboxRenderRequest {
                            bbox: target_geobox.bounds(),
                            dst_crs: &target_geobox.crs,
                            native_preview: false,
                            width: target_geobox.width,
                            height: target_geobox.height,
                            poly_mask: None,
                            style: &plan.style,
                            resample: plan.resample,
                            format: if use_wide_f64 {
                                cogzilla_kernel::OutputFormat::RawF64
                            } else {
                                cogzilla_kernel::OutputFormat::RawF32
                            },
                            nodata_override: plan.nodata_override,
                            custom_lut: None,
                            color_formula: None,
                            return_mask: plan.return_mask,
                            unscale: plan.unscale,
                            ortho: &plan.ortho,
                        },
                        slot_bands.as_deref(),
                    )
                    .await?;
                    let nodata = if plan.unscale {
                        None
                    } else {
                        plan.nodata_override.or_else(|| {
                            poly.first().and_then(|a| match a {
                                StacRasterAsset::Cog(c) => {
                                    c.index.nodata_f64.or_else(|| c.index.nodata.map(f64::from))
                                }
                                #[cfg(feature = "zarr")]
                                StacRasterAsset::Zarr(z) => z.meta.effective_nodata(),
                                #[cfg(not(feature = "zarr"))]
                                StacRasterAsset::_Phantom(_, never) => match *never {},
                            })
                        })
                    };
                    let grid_spec = cogzilla_tiff::geotiff::GeoTiffGridSpec {
                        width: target_geobox.width,
                        height: target_geobox.height,
                        bbox: target_geobox.bounds(),
                        epsg,
                        return_mask: plan.return_mask,
                        options: gt_opts,
                    };
                    let tif_bytes = if use_wide_f64 {
                        let n_px = (target_geobox.width as usize)
                            .saturating_mul(target_geobox.height as usize);
                        let vals: Vec<f64> = raw
                            .as_chunks::<8>()
                            .0
                            .iter()
                            .map(|c| f64::from_le_bytes(*c))
                            .collect();
                        let bands = if n_px > 0 && vals.len() >= n_px {
                            vals.len() / n_px
                        } else {
                            1
                        };
                        cogzilla_tiff::geotiff::write_geotiff_typed_f64_with_nodata_and_options(
                            &vals,
                            bands,
                            out_sample_type,
                            nodata,
                            grid_spec,
                        )
                    } else {
                        write_geotiff_typed_f32_chw_with_options(
                            &raw,
                            out_sample_type,
                            None,
                            nodata,
                            |v| v,
                            grid_spec,
                        )
                    };
                    return Ok(EncodedOutput {
                        bytes: tif_bytes,
                        content_type: "image/tiff; application=geotiff",
                        path: RenderPath::FusedCpu,
                    });
                }
                // 3. Fused polymorphic multi-asset renderer for mixed COG+Zarr or per-slot band remapping.
                ValidatedProduct::AutoVisual => {
                    target_grid.require_north_up("StacReader multi-asset render")?;
                    cogzilla_kernel::OutputFormat::Png
                }
                ValidatedProduct::Visual(out_fmt) | ValidatedProduct::Numeric(out_fmt) => {
                    target_grid.require_north_up("StacReader multi-asset render")?;
                    out_fmt
                }
            };
            let folded_style = (plan.unscale
                && !plan.style.needs_source_unscale(out_fmt)
                && !poly.is_empty())
            .then(|| {
                let mut s = Box::new(plan.style.clone());
                let sb = slot_bands.as_deref();
                s.fold_unscale(|b1| {
                    let i = b1.saturating_sub(1) as usize;
                    let (slot, band) = if let Some(sb) = sb {
                        let slot = i.min(poly.len() - 1);
                        let band = sb.get(slot).map_or(0, |b| usize::from(b.saturating_sub(1)));
                        (slot, band)
                    } else if poly.len() > 1 {
                        (i.min(poly.len() - 1), 0)
                    } else {
                        (0, i)
                    };
                    match &poly[slot] {
                        StacRasterAsset::Cog(c) => (
                            c.index.scales.get(band).copied().unwrap_or(1.0),
                            c.index.offsets.get(band).copied().unwrap_or(0.0),
                        ),
                        #[cfg(feature = "zarr")]
                        StacRasterAsset::Zarr(z) => z.meta.scale_offset().unwrap_or((1.0, 0.0)),
                        #[cfg(not(feature = "zarr"))]
                        StacRasterAsset::_Phantom(_, never) => match *never {},
                    }
                });
                s
            });
            let eff_style: &RenderStyle = folded_style.as_deref().unwrap_or(&plan.style);
            let bytes = render_mixed_raster_bbox_with_ortho(
                &ctx,
                &poly,
                &crate::bbox::BboxRenderRequest {
                    bbox: target_geobox.bounds(),
                    dst_crs: &target_geobox.crs,
                    native_preview: false,
                    width: target_geobox.width,
                    height: target_geobox.height,
                    poly_mask: None,
                    style: eff_style,
                    resample: plan.resample,
                    format: out_fmt,
                    nodata_override: plan.nodata_override,
                    custom_lut: plan.custom_colormap.as_ref(),
                    color_formula: plan.color_formula.as_ref(),
                    return_mask: plan.return_mask,
                    unscale: plan.unscale,
                    ortho: &plan.ortho,
                },
                slot_bands.as_deref(),
            )
            .await?;
            Ok(EncodedOutput {
                bytes,
                content_type: crate::encode::raster_content_type(out_fmt),
                path: RenderPath::FusedCpu,
            })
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
        let slot_bands = self.slot_bands.clone();
        let opts = opts.clone();
        async move {
            let mut stats = DatasetStatistics::new();
            for (idx, asset) in poly.iter().enumerate() {
                let name = names.get(idx).cloned().unwrap_or_else(|| format!("b{}", idx + 1));
                let sub = match asset {
                    StacRasterAsset::Cog(cog) => {
                        CogReader::from_opened(Arc::clone(&ctx), Arc::clone(cog)).statistics(&opts).await?
                    }
                    #[cfg(feature = "zarr")]
                    StacRasterAsset::Zarr(z) => {
                        compute_zarr_asset_stats_typed(
                            ctx.gpu.as_deref(),
                            Some(&ctx.stats),
                            z,
                            &opts,
                        )
                        .await?
                    }
                    #[cfg(not(feature = "zarr"))]
                    StacRasterAsset::_Phantom(_, never) => match *never {},
                };
                if let Some(b1) = slot_bands.as_ref().and_then(|sb| sb.get(idx).copied()) {
                    let key = format!("b{b1}");
                    if let Some(band_stat) = sub.bands.get(&key).cloned() {
                        stats.bands.insert(name, band_stat);
                    }
                } else if sub.bands.len() == 1 {
                    if let Some((_, band_stat)) = sub.bands.into_iter().next() {
                        stats.bands.insert(name, band_stat);
                    }
                } else {
                    for (band_key, band_stat) in sub.bands {
                        stats.bands.insert(format!("{name}_{band_key}"), band_stat);
                    }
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

/// Options for opening a [`StacMultiEpochReader`].
#[derive(Debug, Clone, Copy)]
pub struct StacMultiEpochOpenOpts<'a> {
    /// Requested asset specifications.
    pub asset_specs: &'a [AssetSpec],
    /// Optional per-asset 1-based band indices keyed by asset name.
    pub asset_bidx_by_name: &'a [(String, Vec<u16>)],
    /// Optional raw temporal expression (`t1_...`, `t2_...`, etc.).
    pub expr_raw: Option<&'a str>,
    /// Top-level 1-based band index selection.
    pub top_bidx: &'a [u16],
    /// Optional nodata override.
    pub nodata: Option<f64>,
    /// Whether each asset acts as an individual band slot.
    pub asset_as_band: bool,
}

impl<S: CogBlockStore + ZarrByteStore> StacMultiEpochReader<S> {
    /// Load `2..=4` STAC Item URLs, plan asset slots, open all COG/Zarr assets concurrently,
    /// and finalize the rewritten `t1_`..`t4_` expression.
    pub async fn open(
        ctx: Arc<TilerContext<S>>,
        item_uris: &[String],
        opts: &StacMultiEpochOpenOpts<'_>,
    ) -> Result<Self, TilerError> {
        let items = load_stac_epochs(&ctx, item_uris).await?;
        Self::from_items(ctx, items, opts).await
    }

    /// Construct a [`StacMultiEpochReader`] from already-parsed STAC items (`2..=4` epochs).
    pub async fn from_items(
        ctx: Arc<TilerContext<S>>,
        items: Vec<Arc<StacItem>>,
        opts: &StacMultiEpochOpenOpts<'_>,
    ) -> Result<Self, TilerError> {
        let StacMultiEpochOpenOpts {
            asset_specs,
            asset_bidx_by_name,
            expr_raw,
            top_bidx,
            nodata,
            asset_as_band,
        } = *opts;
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

fn apply_multi_epoch_expr_info(mut info: DatasetInfo, rewritten_expr: Option<&str>) -> DatasetInfo {
    if let Some(expr_str) = rewritten_expr {
        let expr_count = expression_parts(expr_str).count();
        if expr_count > 0 {
            info.band_count = expr_count as u16;
            info.sample_type = SampleType::Float32;
            info.band_descriptions = (1..=expr_count).map(|i| format!("b{i}")).collect();
        }
    }
    info
}

impl<S: CogBlockStore + ZarrByteStore> DatasetReader for StacMultiEpochReader<S> {
    fn working_mem(&self) -> Option<&Arc<cogzilla_raster::WorkingMemoryBudget>> {
        Some(&self.ctx.working_mem)
    }

    fn info(&self) -> DatasetInfo {
        let info = compute_assets_info(
            &self.ctx,
            &self.assets,
            &self.slot_descriptions,
            self.items.first().and_then(|i| i.bbox),
            self.plan.footprint_mode,
        );
        apply_multi_epoch_expr_info(info, self.rewritten_expr.as_deref())
    }

    fn try_info(&self) -> Result<DatasetInfo, TilerError> {
        let info = compute_assets_info_with_ortho(
            &self.ctx,
            &self.assets,
            &self.slot_descriptions,
            self.items.first().and_then(|i| i.bbox),
            self.plan.footprint_mode,
            &crate::ortho::OrthoOptions::default(),
        )?;
        Ok(apply_multi_epoch_expr_info(info, self.rewritten_expr.as_deref()))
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
                nodata_override: opts.nodata_override,
                ortho: opts.ortho.clone(),
                ..Default::default()
            };
            apply_rewritten_expr_selection(rewritten_expr.as_deref(), &mut read_opts.bands)?;
            let buf = read_mixed_raster_geobox(
                &ctx, &assets, slot_bands.as_deref(), &slot_descriptions, &geobox, &read_opts,
            )
            .await?;
            Ok(raster_buffer_to_statistics(&buf, &opts.stats))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::TilerOutputFormat;

    fn sample_info(bounds: [f64; 4], sample_type: SampleType, width: u32, height: u32) -> DatasetInfo {
        DatasetInfo {
            bounds_wgs84: bounds,
            minzoom: 2,
            maxzoom: 12,
            width,
            height,
            band_count: 1,
            sample_type,
            nodata: Some(-9999.0),
            band_descriptions: vec!["raw".into()],
            crs: Some(CrsModel::Geographic),
        }
    }

    #[test]
    fn combine_asset_infos_union_intersection_and_fallbacks() {
        let a = sample_info([0.0, 10.0, 20.0, 30.0], SampleType::Uint16, 64, 64);
        let b = sample_info([10.0, 15.0, 30.0, 25.0], SampleType::Float32, 32, 32);
        let names = vec!["red".to_string(), "nir".to_string()];

        let union = combine_asset_infos(
            vec![a.clone(), b.clone()],
            &names,
            Some([-1.0, -1.0, 1.0, 1.0]),
            EpochFootprintMode::Union,
        );
        assert_eq!(union.bounds_wgs84, [0.0, 10.0, 30.0, 30.0]);
        assert_eq!(union.band_count, 2);
        assert_eq!(union.band_descriptions, names);
        assert_eq!(union.sample_type, SampleType::Uint16);
        assert_eq!((union.width, union.height), (64, 64));

        let inter = combine_asset_infos(
            vec![a, b],
            &names,
            None,
            EpochFootprintMode::Intersection,
        );
        assert_eq!(inter.bounds_wgs84, [10.0, 15.0, 20.0, 25.0]);
        assert_eq!(inter.band_count, 2);

        let fallback = combine_asset_infos(
            vec![],
            &[],
            Some([-5.0, -4.0, 5.0, 4.0]),
            EpochFootprintMode::Union,
        );
        assert_eq!(fallback.bounds_wgs84, [-5.0, -4.0, 5.0, 4.0]);
        assert_eq!(fallback.band_count, 0);
        assert_eq!((fallback.minzoom, fallback.maxzoom), (0, 24));
        assert_eq!(fallback.sample_type, SampleType::Float32);

        let global_default = combine_asset_infos(vec![], &[], None, EpochFootprintMode::Union);
        assert_eq!(global_default.bounds_wgs84, [-180.0, -90.0, 180.0, 90.0]);
    }

    #[test]
    fn apply_rewritten_expr_selection_handles_single_multi_existing_and_errors() {
        let mut bands = BandSelection::All;
        apply_rewritten_expr_selection(None, &mut bands).unwrap();
        assert!(matches!(bands, BandSelection::All));

        apply_rewritten_expr_selection(Some("b1 + b2"), &mut bands).unwrap();
        assert!(matches!(bands, BandSelection::Expr(_)));

        // Non-All selection must not be overwritten.
        let mut explicit = BandSelection::Indices(vec![1]);
        apply_rewritten_expr_selection(Some("b1 * 2"), &mut explicit).unwrap();
        assert!(matches!(explicit, BandSelection::Indices(ref v) if v == &[1]));

        // Multi-part semicolon expression becomes ExprMulti.
        let mut multi = BandSelection::All;
        apply_rewritten_expr_selection(Some("b1 + b2; b2 - b1"), &mut multi).unwrap();
        assert!(matches!(multi, BandSelection::ExprMulti(ref v) if v.len() == 2));

        // Invalid expression returns BadRequest.
        let mut bad = BandSelection::All;
        let err = apply_rewritten_expr_selection(Some("b1 + ("), &mut bad).unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(_)));
    }

    #[test]
    fn apply_multi_epoch_expr_info_updates_band_metadata() {
        let base = sample_info([0.0, 0.0, 1.0, 1.0], SampleType::Uint16, 16, 16);

        let unchanged = apply_multi_epoch_expr_info(base.clone(), None);
        assert_eq!(unchanged.band_count, 1);
        assert_eq!(unchanged.sample_type, SampleType::Uint16);
        assert_eq!(unchanged.band_descriptions, vec!["raw"]);

        let single = apply_multi_epoch_expr_info(base.clone(), Some("b2 - b1"));
        assert_eq!(single.band_count, 1);
        assert_eq!(single.sample_type, SampleType::Float32);
        assert_eq!(single.band_descriptions, vec!["b1"]);

        let multi = apply_multi_epoch_expr_info(base, Some("b2 - b1; b1 + b2"));
        assert_eq!(multi.band_count, 2);
        assert_eq!(multi.sample_type, SampleType::Float32);
        assert_eq!(multi.band_descriptions, vec!["b1", "b2"]);
    }

    #[cfg(not(target_arch = "wasm32"))]
    mod async_tests {
        use super::*;
        use crate::plan::{ContourExtractSpec, VectorExtractMode};
        use cogzilla_io::MemoryByteStore;
        use cogzilla_kernel::{ColormapName, OutputFormat, ResampleMode};
        use cogzilla_tiff::geotiff::{
            GeoTiffGridSpec, GeoTiffWriteOptions, write_geotiff_typed_f64_with_nodata_and_options,
        };
        use cogzilla_zonal::StatCount;

        fn make_cog_f32(w: u32, h: u32, bounds: [f64; 4], band_vals: &[f32]) -> Vec<u8> {
            let n = (w * h) as usize;
            let mut raw = Vec::with_capacity(band_vals.len() * n * 4);
            for &v in band_vals {
                for _ in 0..n {
                    raw.extend_from_slice(&v.to_le_bytes());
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
                    bbox: bounds,
                    epsg: 4326,
                    return_mask: false,
                    options: GeoTiffWriteOptions::default(),
                },
            )
            .to_vec()
        }

        fn make_ramp_cog_f32(w: u32, h: u32, bounds: [f64; 4]) -> Vec<u8> {
            let mut raw = Vec::with_capacity((w * h) as usize * 4);
            for y in 0..h {
                for x in 0..w {
                    let v = (x + y * 2) as f32;
                    raw.extend_from_slice(&v.to_le_bytes());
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
                    bbox: bounds,
                    epsg: 4326,
                    return_mask: false,
                    options: GeoTiffWriteOptions::default(),
                },
            )
            .to_vec()
        }

        fn make_cog_f64(w: u32, h: u32, bounds: [f64; 4], val: f64) -> Vec<u8> {
            let vals = vec![val; (w * h) as usize];
            write_geotiff_typed_f64_with_nodata_and_options(
                &vals,
                1,
                SampleType::Float64,
                None,
                GeoTiffGridSpec {
                    width: w,
                    height: h,
                    bbox: bounds,
                    epsg: 4326,
                    return_mask: false,
                    options: GeoTiffWriteOptions::default(),
                },
            )
            .to_vec()
        }

        #[cfg(feature = "zarr")]
        fn insert_const_zarr_v2(store: &MemoryByteStore, base: &str, bounds: [f64; 4], value: f32) {
            let zmeta = serde_json::json!({
                "zarr_consolidated_format": 1,
                "metadata": {
                    ".zgroup": { "zarr_format": 2 },
                    ".zattrs": {},
                    "x/.zarray": {
                        "zarr_format": 2, "shape": [4], "chunks": [4],
                        "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
                    },
                    "x/.zattrs": { "_ARRAY_DIMENSIONS": ["x"], "standard_name": "longitude" },
                    "y/.zarray": {
                        "zarr_format": 2, "shape": [4], "chunks": [4],
                        "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
                    },
                    "y/.zattrs": { "_ARRAY_DIMENSIONS": ["y"], "standard_name": "latitude" },
                    "temp/.zarray": {
                        "zarr_format": 2, "shape": [4, 4], "chunks": [4, 4],
                        "dtype": "<f4", "compressor": null, "fill_value": "NaN", "order": "C", "filters": null
                    },
                    "temp/.zattrs": { "_ARRAY_DIMENSIONS": ["y", "x"] }
                }
            });
            store.insert(format!("{base}/.zmetadata"), zmeta.to_string().into_bytes());
            let dx = (bounds[2] - bounds[0]) / 4.0;
            let dy = (bounds[3] - bounds[1]) / 4.0;
            let xs: Vec<u8> = (0..4)
                .flat_map(|i| (bounds[0] + (i as f64 + 0.5) * dx).to_le_bytes())
                .collect();
            let ys: Vec<u8> = (0..4)
                .flat_map(|i| (bounds[3] - (i as f64 + 0.5) * dy).to_le_bytes())
                .collect();
            let data: Vec<u8> = std::iter::repeat_n(value, 16)
                .flat_map(f32::to_le_bytes)
                .collect();
            store.insert(format!("{base}/x/0"), xs);
            store.insert(format!("{base}/y/0"), ys);
            store.insert(format!("{base}/temp/0.0"), data);
        }

        #[tokio::test]
        async fn compute_assets_info_with_ortho_validates_bounds() {
            let ctx = Arc::new(TilerContext::new(MemoryByteStore::new(), 4 * 1024 * 1024));
            let empty: Vec<StacRasterAsset<MemoryByteStore>> = Vec::new();
            let ortho = crate::ortho::OrthoOptions::default();

            let err = compute_assets_info_with_ortho(
                &ctx,
                &empty,
                &[],
                None,
                EpochFootprintMode::Union,
                &ortho,
            )
            .unwrap_err();
            assert!(matches!(err, TilerError::BadRequest(_)));

            // Inverted latitude bounds (miny >= maxy) must fail.
            let err_inv = compute_assets_info_with_ortho(
                &ctx,
                &empty,
                &[],
                Some([0.0, 10.0, 5.0, 10.0]),
                EpochFootprintMode::Union,
                &ortho,
            )
            .unwrap_err();
            assert!(matches!(err_inv, TilerError::BadRequest(_)));

            // Non-finite bounds must fail.
            let err_nan = compute_assets_info_with_ortho(
                &ctx,
                &empty,
                &[],
                Some([0.0, f64::NAN, 5.0, 10.0]),
                EpochFootprintMode::Union,
                &ortho,
            )
            .unwrap_err();
            assert!(matches!(err_nan, TilerError::BadRequest(_)));

            // Valid fallback bbox succeeds.
            let ok = compute_assets_info_with_ortho(
                &ctx,
                &empty,
                &[],
                Some([0.0, 1.0, 2.0, 3.0]),
                EpochFootprintMode::Union,
                &ortho,
            )
            .unwrap();
            assert_eq!(ok.bounds_wgs84, [0.0, 1.0, 2.0, 3.0]);
        }

        #[tokio::test]
        async fn stac_reader_single_cog_read_render_point_and_stats() {
            let bounds = [10.0, 20.0, 11.0, 21.0];
            let store = MemoryByteStore::new();
            store.insert(
                "mem://stac-reader-single/b1.tif",
                make_cog_f32(16, 16, bounds, &[42.0, 84.0]),
            );
            let item = serde_json::json!({
                "type": "Feature",
                "id": "stac-reader-single-item",
                "bbox": bounds,
                "assets": {
                    "spectral": { "href": "./b1.tif", "type": "image/tiff; application=geotiff" }
                }
            });
            store.insert(
                "mem://stac-reader-single/item.json",
                item.to_string().into_bytes(),
            );

            let ctx = Arc::new(TilerContext::new(store, 8 * 1024 * 1024));
            let reader = StacReader::open(
                Arc::clone(&ctx),
                "mem://stac-reader-single/item.json",
                &["spectral".into()],
                None,
                None,
            )
            .await
            .unwrap();

            assert!(format!("{reader:?}").contains("stac-reader-single-item"));
            assert_eq!(reader.rewritten_expr(), None);

            let info = reader.info();
            let try_info = reader.try_info().unwrap();
            assert_eq!(info.bounds_wgs84, try_info.bounds_wgs84);
            assert_eq!(info.band_count, 1);
            assert_eq!(info.band_descriptions, vec!["spectral"]);

            let geobox = GeoBox::from_bbox(bounds, CrsModel::Geographic, 8, 8).unwrap();
            let buf = reader.read(&geobox, &ReadOpts::default()).await.unwrap();
            assert_eq!((buf.width(), buf.height(), buf.bands()), (8, 8, 2));
            assert!((buf.band_to_f32(0).unwrap()[0] - 42.0).abs() < 1e-3);
            assert!((buf.band_to_f32(1).unwrap()[0] - 84.0).abs() < 1e-3);

            // Single-COG render delegates directly to CogReader.
            let png = reader
                .render(
                    &geobox,
                    &RenderPlan::new(
                        RenderStyle::SingleBand {
                            band_1based: 1,
                            rescale: (0.0, 100.0),
                            colormap: ColormapName::Viridis,
                        },
                        TilerOutputFormat::Raster(OutputFormat::Png),
                    ),
                )
                .await
                .unwrap();
            assert_eq!(png.content_type, "image/png");
            assert!(png.bytes.starts_with(b"\x89PNG"));

            // point() returns first band (slot default 1), while point_per_asset() preserves all bands.
            let pt = reader.point(10.5, 20.5, &PointOpts::default()).await.unwrap();
            assert_eq!(pt.band_names, vec!["spectral"]);
            assert!((pt.values[0].unwrap() - 42.0).abs() < 1e-3);

            let per_asset = reader
                .point_per_asset(10.5, 20.5, &PointOpts::default())
                .await
                .unwrap();
            assert_eq!(per_asset.len(), 1);
            assert_eq!(per_asset[0].values.len(), 2);
            assert!((per_asset[0].values[0].unwrap() - 42.0).abs() < 1e-3);
            assert!((per_asset[0].values[1].unwrap() - 84.0).abs() < 1e-3);

            // Multi-band COG without slot_bands prefixes statistics keys as `{name}_{band_key}`.
            let stats = reader.statistics(&DatasetStatsOpts::default()).await.unwrap();
            let s1 = stats.bands.get("spectral_b1").expect("spectral_b1");
            let s2 = stats.bands.get("spectral_b2").expect("spectral_b2");
            assert!((s1.mean.unwrap() - 42.0).abs() < 1e-3);
            assert!((s2.mean.unwrap() - 84.0).abs() < 1e-3);
        }

        #[tokio::test]
        async fn stac_reader_slot_bands_remapping_covers_geotiff_vector_auto_and_errors() {
            let bounds = [2.0, 3.0, 3.0, 4.0];
            let store = MemoryByteStore::new();
            store.insert(
                "mem://stac-reader-slots/multi.tif",
                make_cog_f32(16, 16, bounds, &[15.0, 75.0]),
            );
            store.insert(
                "mem://stac-reader-slots/ramp.tif",
                make_ramp_cog_f32(16, 16, bounds),
            );
            let item = serde_json::json!({
                "type": "Feature",
                "id": "stac-reader-slots-item",
                "bbox": bounds,
                "assets": {
                    "multi": { "href": "./multi.tif", "type": "image/tiff; application=geotiff" },
                    "ramp": { "href": "./ramp.tif", "type": "image/tiff; application=geotiff" }
                }
            });
            store.insert(
                "mem://stac-reader-slots/item.json",
                item.to_string().into_bytes(),
            );

            let ctx = Arc::new(TilerContext::new(store, 8 * 1024 * 1024));
            let parsed = load_stac_item(&ctx, "mem://stac-reader-slots/item.json")
                .await
                .unwrap();

            // Select band 2 of `multi` and band 1 of `ramp` via explicit `slot_bands`.
            let reader = StacReader::from_item_with_opts(
                Arc::clone(&ctx),
                parsed,
                &["multi".into(), "ramp".into()],
                Some(vec![2, 1]),
                &crate::stac::assets::OpenStacAssetsOpts {
                    slot_zarr_opts: &[],
                    top_variable: None,
                    top_group: None,
                    expr_raw: None,
                    nodata: None,
                },
            )
            .await
            .unwrap();

            let geobox = GeoBox::from_bbox(bounds, CrsModel::Geographic, 8, 8).unwrap();
            let buf = reader
                .read(
                    &geobox,
                    &ReadOpts {
                        resample: ResampleMode::Nearest,
                        ..Default::default()
                    },
                )
                .await
                .unwrap();
            assert_eq!(buf.bands(), 2);
            // Slot 0 picked band 2 of `multi` = 75.0.
            assert!((buf.band_to_f32(0).unwrap()[0] - 75.0).abs() < 1e-3);

            // Auto format with buffer_px > 0 exercises padded geobox + polymorphic render path.
            let mut auto_plan = RenderPlan::new(
                RenderStyle::SingleBand {
                    band_1based: 1,
                    rescale: (0.0, 100.0),
                    colormap: ColormapName::Viridis,
                },
                TilerOutputFormat::Auto,
            );
            auto_plan.buffer_px = 2;
            let auto_out = reader.render(&geobox, &auto_plan).await.unwrap();
            assert_eq!(auto_out.content_type, "image/png");
            assert!(auto_out.bytes.starts_with(b"\x89PNG"));

            // GeoTIFF output path over polymorphic slot_bands.
            let gt_out = reader
                .render(
                    &geobox,
                    &RenderPlan::new(
                        RenderStyle::SingleBand {
                            band_1based: 1,
                            rescale: (0.0, 100.0),
                            colormap: ColormapName::Grayscale,
                        },
                        TilerOutputFormat::GeoTiff(GeoTiffWriteOptions::default()),
                    ),
                )
                .await
                .unwrap();
            assert_eq!(gt_out.content_type, "image/tiff; application=geotiff");
            assert!(
                gt_out.bytes.starts_with(b"II*\0") || gt_out.bytes.starts_with(b"MM\0*"),
                "expected valid TIFF header"
            );

            // Vector contours over slot 2 (`ramp`).
            let vec_out = reader
                .render(
                    &geobox,
                    &RenderPlan::new(
                        RenderStyle::Vector {
                            band_1based: 2,
                            math: None,
                            mode: VectorExtractMode::Contours,
                            spec: ContourExtractSpec {
                                increment: 5.0,
                                minz: Some(5.0),
                                maxz: Some(35.0),
                                max_levels: 16,
                            },
                            mvt_extent: 4096,
                            mvt_buffer: 0,
                            corner_lattice: false,
                        },
                        TilerOutputFormat::GeoJson,
                    ),
                )
                .await
                .unwrap();
            assert_eq!(vec_out.content_type, "application/geo+json");
            let gj: serde_json::Value = serde_json::from_slice(&vec_out.bytes).unwrap();
            assert_eq!(gj["type"], "FeatureCollection");

            // Vector output format with non-vector style returns BadRequest.
            let bad_fmt = reader
                .render(
                    &geobox,
                    &RenderPlan::new(
                        RenderStyle::SingleBand {
                            band_1based: 1,
                            rescale: (0.0, 100.0),
                            colormap: ColormapName::Grayscale,
                        },
                        TilerOutputFormat::GeoJson,
                    ),
                )
                .await
                .unwrap_err();
            assert!(matches!(bad_fmt, TilerError::BadRequest(_)));

            // Point respects slot_bands (band 2 of `multi` = 75.0).
            let pt = reader.point(2.5, 3.5, &PointOpts::default()).await.unwrap();
            assert!((pt.values[0].unwrap() - 75.0).abs() < 1e-3);

            // Statistics with slot_bands keys directly by asset name using selected band.
            let stats = reader.statistics(&DatasetStatsOpts::default()).await.unwrap();
            let m_stat = stats.bands.get("multi").expect("multi band 2 stat");
            assert!((m_stat.mean.unwrap() - 75.0).abs() < 1e-3);
            assert!(stats.bands.contains_key("ramp"));
        }

        #[tokio::test]
        async fn stac_reader_multi_cog_union_bounds_expr_and_wide_f64_geotiff() {
            let b_left = [0.0, 0.0, 2.0, 2.0];
            let b_right = [1.0, 0.0, 3.0, 2.0];
            let store = MemoryByteStore::new();
            store.insert(
                "mem://stac-reader-multi/red.tif",
                make_cog_f32(16, 16, b_left, &[100.0]),
            );
            store.insert(
                "mem://stac-reader-multi/nir.tif",
                make_cog_f32(16, 16, b_right, &[300.0]),
            );
            store.insert(
                "mem://stac-reader-multi/wide.tif",
                make_cog_f64(8, 8, b_left, 1_000_000.25),
            );
            let item = serde_json::json!({
                "type": "Feature",
                "id": "stac-reader-multi-item",
                "bbox": [0.0, 0.0, 3.0, 2.0],
                "assets": {
                    "red": { "href": "./red.tif", "type": "image/tiff; application=geotiff" },
                    "nir": { "href": "./nir.tif", "type": "image/tiff; application=geotiff" },
                    "wide": { "href": "./wide.tif", "type": "image/tiff; application=geotiff" }
                }
            });
            store.insert(
                "mem://stac-reader-multi/item.json",
                item.to_string().into_bytes(),
            );

            let ctx = Arc::new(TilerContext::new(store, 8 * 1024 * 1024));
            let reader = StacReader::open(
                Arc::clone(&ctx),
                "mem://stac-reader-multi/item.json",
                &["nir".into(), "red".into()],
                Some("(nir - red) / (nir + red)"),
                None,
            )
            .await
            .unwrap();

            assert!(reader.rewritten_expr().is_some());
            let info = reader.info();
            assert_eq!(info.bounds_wgs84, [0.0, 0.0, 3.0, 2.0]);
            assert_eq!(info.band_count, 2);

            // Multi-COG render delegates to MultiCogReader.
            let overlap = GeoBox::from_bbox([1.0, 0.0, 2.0, 2.0], CrsModel::Geographic, 8, 8).unwrap();
            let png = reader
                .render(
                    &overlap,
                    &RenderPlan::new(
                        RenderStyle::SingleBand {
                            band_1based: 1,
                            rescale: (0.0, 400.0),
                            colormap: ColormapName::Grayscale,
                        },
                        TilerOutputFormat::Raster(OutputFormat::Png),
                    ),
                )
                .await
                .unwrap();
            assert_eq!(png.content_type, "image/png");
            assert!(png.bytes.starts_with(b"\x89PNG"));

            // Read applies rewritten NDVI expression = (300 - 100) / (300 + 100) = 0.5.
            let buf = reader
                .read(
                    &overlap,
                    &ReadOpts {
                        resample: ResampleMode::Nearest,
                        ..Default::default()
                    },
                )
                .await
                .unwrap();
            assert!((buf.band_to_f32(0).unwrap()[0] - 0.5).abs() < 1e-4);

            // Single-band COGs without slot_bands key statistics directly by asset name.
            let stats = reader.statistics(&DatasetStatsOpts::default()).await.unwrap();
            assert!((stats.bands["red"].mean.unwrap() - 100.0).abs() < 1e-3);
            assert!((stats.bands["nir"].mean.unwrap() - 300.0).abs() < 1e-3);

            // Float64 COG with explicit slot_bands exercises `use_wide_f64` GeoTIFF output branch.
            let parsed = load_stac_item(&ctx, "mem://stac-reader-multi/item.json")
                .await
                .unwrap();
            let wide_reader = StacReader::from_item_with_opts(
                Arc::clone(&ctx),
                parsed,
                &["wide".into()],
                Some(vec![1]),
                &crate::stac::assets::OpenStacAssetsOpts {
                    slot_zarr_opts: &[],
                    top_variable: None,
                    top_group: None,
                    expr_raw: None,
                    nodata: None,
                },
            )
            .await
            .unwrap();
            let wide_box = GeoBox::from_bbox(b_left, CrsModel::Geographic, 4, 4).unwrap();
            let gt = wide_reader
                .render(
                    &wide_box,
                    &RenderPlan::new(
                        RenderStyle::SingleBand {
                            band_1based: 1,
                            rescale: (0.0, 1.0),
                            colormap: ColormapName::Grayscale,
                        },
                        TilerOutputFormat::GeoTiff(GeoTiffWriteOptions::default()),
                    ),
                )
                .await
                .unwrap();
            assert_eq!(gt.content_type, "image/tiff; application=geotiff");
            assert!(gt.bytes.starts_with(b"II*\0") || gt.bytes.starts_with(b"MM\0*"));
        }

        #[cfg(feature = "zarr")]
        #[tokio::test]
        async fn stac_reader_mixed_cog_and_zarr_read_render_point_and_stats() {
            let bounds = [-5.0, 35.0, -4.0, 36.0];
            let store = MemoryByteStore::new();
            store.insert(
                "mem://stac-reader-mixed/cog.tif",
                make_cog_f32(8, 8, bounds, &[50.0]),
            );
            insert_const_zarr_v2(&store, "mem://stac-reader-mixed/era5.zarr", bounds, 20.0);
            let item = serde_json::json!({
                "type": "Feature",
                "id": "stac-reader-mixed-item",
                "bbox": bounds,
                "assets": {
                    "cog": { "href": "./cog.tif", "type": "image/tiff; application=geotiff" },
                    "zarr": { "href": "mem://stac-reader-mixed/era5.zarr", "type": "application/vnd+zarr" }
                }
            });
            store.insert(
                "mem://stac-reader-mixed/item.json",
                item.to_string().into_bytes(),
            );

            let ctx = Arc::new(TilerContext::new(store, 8 * 1024 * 1024));
            let reader = StacReader::open(
                Arc::clone(&ctx),
                "mem://stac-reader-mixed/item.json",
                &["cog".into(), "zarr".into()],
                None,
                None,
            )
            .await
            .unwrap();

            let info = reader.info();
            assert_eq!(info.band_count, 2);
            assert_eq!(info.band_descriptions, vec!["cog", "zarr"]);

            let geobox = GeoBox::from_bbox(bounds, CrsModel::Geographic, 8, 8).unwrap();
            let buf = reader.read(&geobox, &ReadOpts::default()).await.unwrap();
            assert_eq!(buf.bands(), 2);
            assert!((buf.band_to_f32(0).unwrap()[0] - 50.0).abs() < 1e-3);
            assert!((buf.band_to_f32(1).unwrap()[0] - 20.0).abs() < 1e-3);

            // Render PNG & GeoTIFF over mixed COG+Zarr assets.
            let png = reader
                .render(
                    &geobox,
                    &RenderPlan::new(
                        RenderStyle::SingleBand {
                            band_1based: 2,
                            rescale: (0.0, 50.0),
                            colormap: ColormapName::Viridis,
                        },
                        TilerOutputFormat::Raster(OutputFormat::Png),
                    ),
                )
                .await
                .unwrap();
            assert!(png.bytes.starts_with(b"\x89PNG"));

            let gt = reader
                .render(
                    &geobox,
                    &RenderPlan::new(
                        RenderStyle::SingleBand {
                            band_1based: 2,
                            rescale: (0.0, 50.0),
                            colormap: ColormapName::Grayscale,
                        },
                        TilerOutputFormat::GeoTiff(GeoTiffWriteOptions::default()),
                    ),
                )
                .await
                .unwrap();
            assert_eq!(gt.content_type, "image/tiff; application=geotiff");
            assert!(gt.bytes.starts_with(b"II*\0") || gt.bytes.starts_with(b"MM\0*"));

            // Point & point_per_asset & statistics.
            let pt = reader.point(-4.5, 35.5, &PointOpts::default()).await.unwrap();
            assert_eq!(pt.values.len(), 2);
            assert!((pt.values[0].unwrap() - 50.0).abs() < 1e-3);
            assert!((pt.values[1].unwrap() - 20.0).abs() < 1e-3);

            let per_asset = reader
                .point_per_asset(-4.5, 35.5, &PointOpts::default())
                .await
                .unwrap();
            assert_eq!(per_asset.len(), 2);
            assert!((per_asset[1].values[0].unwrap() - 20.0).abs() < 1e-3);

            let stats = reader.statistics(&DatasetStatsOpts::default()).await.unwrap();
            assert!((stats.bands["cog"].mean.unwrap() - 50.0).abs() < 1e-3);
            assert!((stats.bands["zarr"].mean.unwrap() - 20.0).abs() < 1e-3);
        }

        #[tokio::test]
        async fn stac_multi_epoch_reader_intersection_and_where_union_and_raw_slots() {
            let b1 = [0.0, 0.0, 2.0, 2.0];
            let b2 = [1.0, 0.0, 3.0, 2.0];
            let store = MemoryByteStore::new();
            store.insert(
                "mem://stac-me/t1_val.tif",
                make_cog_f32(16, 16, b1, &[10.0]),
            );
            // Left quarter of t2 ([1.0, 1.5)) is NaN (nodata); remaining [1.5, 3.0) is 35.0.
            let mut t2_raw = Vec::with_capacity(16 * 16 * 4);
            for _y in 0..16 {
                for x in 0..16 {
                    let v = if x < 4 { f32::NAN } else { 35.0 };
                    t2_raw.extend_from_slice(&v.to_le_bytes());
                }
            }
            let t2_bytes = write_geotiff_typed_f32_chw_with_options(
                &t2_raw,
                SampleType::Float32,
                None,
                None,
                |v| v,
                GeoTiffGridSpec {
                    width: 16,
                    height: 16,
                    bbox: b2,
                    epsg: 4326,
                    return_mask: false,
                    options: GeoTiffWriteOptions::default(),
                },
            )
            .to_vec();
            store.insert("mem://stac-me/t2_val.tif", t2_bytes);
            let item1 = serde_json::json!({
                "type": "Feature",
                "id": "stac-me-t1",
                "bbox": b1,
                "assets": {
                    "val": { "href": "./t1_val.tif", "type": "image/tiff; application=geotiff" }
                }
            });
            let item2 = serde_json::json!({
                "type": "Feature",
                "id": "stac-me-t2",
                "bbox": b2,
                "assets": {
                    "val": { "href": "./t2_val.tif", "type": "image/tiff; application=geotiff" }
                }
            });
            store.insert("mem://stac-me/item1.json", item1.to_string().into_bytes());
            store.insert("mem://stac-me/item2.json", item2.to_string().into_bytes());

            let ctx = Arc::new(TilerContext::new(store, 8 * 1024 * 1024));
            let uris = vec![
                "mem://stac-me/item1.json".to_string(),
                "mem://stac-me/item2.json".to_string(),
            ];
            let specs = vec![AssetSpec::named("val")];

            // 1. Standard difference expression uses Intersection mode.
            let diff_reader = StacMultiEpochReader::open(
                Arc::clone(&ctx),
                &uris,
                &StacMultiEpochOpenOpts {
                    asset_specs: &specs,
                    asset_bidx_by_name: &[],
                    expr_raw: Some("t2_val - t1_val"),
                    top_bidx: &[],
                    nodata: None,
                    asset_as_band: true,
                },
            )
            .await
            .unwrap();

            assert!(format!("{diff_reader:?}").contains("StacMultiEpochReader"));
            assert_eq!(diff_reader.footprint_mode(), EpochFootprintMode::Intersection);
            assert!(diff_reader.rewritten_expr().is_some());

            let info = diff_reader.info();
            let try_info = diff_reader.try_info().unwrap();
            assert_eq!(info.bounds_wgs84, [1.0, 0.0, 2.0, 2.0]);
            assert_eq!(try_info.bounds_wgs84, [1.0, 0.0, 2.0, 2.0]);
            assert_eq!(info.band_count, 1);
            assert_eq!(info.band_descriptions, vec!["b1"]);

            let overlap = GeoBox::from_bbox([1.0, 0.0, 2.0, 2.0], CrsModel::Geographic, 8, 8).unwrap();
            let buf = diff_reader
                .read(
                    &overlap,
                    &ReadOpts {
                        resample: ResampleMode::Nearest,
                        ..Default::default()
                    },
                )
                .await
                .unwrap();
            let diff_vals = buf.band_to_f32(0).unwrap();
            assert!(diff_vals[0].is_nan(), "left half of overlap has NaN in t2");
            assert!((diff_vals[7] - 25.0).abs() < 1e-3);

            let png = diff_reader
                .render(
                    &overlap,
                    &RenderPlan::new(
                        RenderStyle::SingleBand {
                            band_1based: 1,
                            rescale: (0.0, 50.0),
                            colormap: ColormapName::Viridis,
                        },
                        TilerOutputFormat::Raster(OutputFormat::Png),
                    ),
                )
                .await
                .unwrap();
            assert_eq!(png.content_type, "image/png");
            assert!(png.bytes.starts_with(b"\x89PNG"));

            // Point inside valid overlap evaluates to 35 - 10 = 25.
            let pt_in = diff_reader
                .point(1.75, 1.0, &PointOpts::default())
                .await
                .unwrap();
            assert_eq!(pt_in.band_names, vec!["b1"]);
            assert!((pt_in.values[0].unwrap() - 25.0).abs() < 1e-3);

            // Point inside overlap where t2 is NaN yields None for non-where expression.
            let pt_nan = diff_reader
                .point(1.25, 1.0, &PointOpts::default())
                .await
                .unwrap();
            assert_eq!(pt_nan.values, vec![None]);

            // Point completely outside t2 bounds returns NotFound.
            let pt_oob = diff_reader
                .point(0.5, 1.0, &PointOpts::default())
                .await
                .unwrap_err();
            assert!(matches!(pt_oob, TilerError::NotFound(_)));

            let stats = diff_reader
                .statistics(&DatasetStatsOpts::default())
                .await
                .unwrap();
            let b1_stat = stats.bands.get("b1").expect("b1 stats");
            assert!(matches!(b1_stat.valid_pixels, StatCount::Int(n) if n > 0));
            assert!((b1_stat.mean.unwrap() - 25.0).abs() < 1e-2);

            // 2. `where(...)` expression switches to Union mode and allows NaN slots in point().
            let where_reader = StacMultiEpochReader::open(
                Arc::clone(&ctx),
                &uris,
                &StacMultiEpochOpenOpts {
                    asset_specs: &specs,
                    asset_bidx_by_name: &[],
                    expr_raw: Some("where(isfinite(t2_val), t2_val, t1_val)"),
                    top_bidx: &[],
                    nodata: None,
                    asset_as_band: true,
                },
            )
            .await
            .unwrap();
            assert_eq!(where_reader.footprint_mode(), EpochFootprintMode::Union);
            assert_eq!(where_reader.info().bounds_wgs84, [0.0, 0.0, 3.0, 2.0]);
            // At (1.25, 1.0), t2_val is NaN, so `where` falls back to t1_val = 10.0.
            let pt_fallback = where_reader
                .point(1.25, 1.0, &PointOpts::default())
                .await
                .unwrap();
            assert!((pt_fallback.values[0].unwrap() - 10.0).abs() < 1e-3);

            // 3. Raw multi-epoch slots without expression return per-slot point values.
            let raw_reader = StacMultiEpochReader::open(
                Arc::clone(&ctx),
                &uris,
                &StacMultiEpochOpenOpts {
                    asset_specs: &specs,
                    asset_bidx_by_name: &[],
                    expr_raw: None,
                    top_bidx: &[],
                    nodata: None,
                    asset_as_band: true,
                },
            )
            .await
            .unwrap();
            assert_eq!(raw_reader.rewritten_expr(), None);
            let pt_raw = raw_reader
                .point(1.75, 1.0, &PointOpts::default())
                .await
                .unwrap();
            assert_eq!(pt_raw.values.len(), 2);
            assert!((pt_raw.values[0].unwrap() - 10.0).abs() < 1e-3);
            assert!((pt_raw.values[1].unwrap() - 35.0).abs() < 1e-3);
        }

        #[tokio::test]
        async fn stac_reader_vector_allows_axis_aligned_rejects_rotated_and_geotiff_caps_4096() {
            let bounds = [2.0, 3.0, 3.0, 4.0];
            let store = MemoryByteStore::new();
            store.insert(
                "mem://stac-vec/multi.tif",
                make_cog_f32(16, 16, bounds, &[15.0, 75.0]),
            );
            store.insert(
                "mem://stac-vec/ramp.tif",
                make_ramp_cog_f32(16, 16, bounds),
            );
            let item = serde_json::json!({
                "type": "Feature",
                "id": "stac-vec-item",
                "bbox": bounds,
                "assets": {
                    "multi": { "href": "./multi.tif", "type": "image/tiff; application=geotiff" },
                    "ramp": { "href": "./ramp.tif", "type": "image/tiff; application=geotiff" }
                }
            });
            store.insert("mem://stac-vec/item.json", item.to_string().into_bytes());

            let ctx = Arc::new(TilerContext::new(store, 8 * 1024 * 1024));
            let parsed = load_stac_item(&ctx, "mem://stac-vec/item.json").await.unwrap();
            // Explicit slot_bands forces the polymorphic StacReader render path.
            let reader = StacReader::from_item_with_opts(
                Arc::clone(&ctx),
                parsed,
                &["multi".into(), "ramp".into()],
                Some(vec![2, 1]),
                &crate::stac::assets::OpenStacAssetsOpts {
                    slot_zarr_opts: &[],
                    top_variable: None,
                    top_group: None,
                    expr_raw: None,
                    nodata: None,
                },
            )
            .await
            .unwrap();

            let north_up = GeoBox::new(
                CrsModel::Geographic,
                cogzilla_raster::Affine2D { a: 0.125, b: 0.0, c: 2.0, d: 0.0, e: -0.125, f: 4.0 },
                8,
                8,
            )
            .unwrap();
            let south_up = GeoBox::new(
                CrsModel::Geographic,
                cogzilla_raster::Affine2D { a: 0.125, b: 0.0, c: 2.0, d: 0.0, e: 0.125, f: 3.0 },
                8,
                8,
            )
            .unwrap();
            let x_flipped = GeoBox::new(
                CrsModel::Geographic,
                cogzilla_raster::Affine2D { a: -0.125, b: 0.0, c: 3.0, d: 0.0, e: -0.125, f: 4.0 },
                8,
                8,
            )
            .unwrap();
            let rotated = GeoBox::new(
                CrsModel::Geographic,
                cogzilla_raster::Affine2D { a: 0.0, b: 0.125, c: 2.0, d: -0.125, e: 0.0, f: 4.0 },
                8,
                8,
            )
            .unwrap();

            for corner_lattice in [false, true] {
                let plan = RenderPlan::new(
                    RenderStyle::Vector {
                        band_1based: 2,
                        math: None,
                        mode: crate::plan::VectorExtractMode::Contours,
                        spec: crate::plan::ContourExtractSpec {
                            increment: 10.0,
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
                        "{label} (corner_lattice={corner_lattice}): expected byte-identical GeoJSON"
                    );
                }
                let err = reader.render(&rotated, &plan).await.unwrap_err();
                assert!(
                    matches!(err, TilerError::NotImplemented(_)),
                    "rotated (corner_lattice={corner_lattice}): expected NotImplemented, got {err:?}"
                );
            }

            // Raster render on south-up still returns NotImplemented.
            let raster_plan = RenderPlan::new(
                RenderStyle::SingleBand {
                    band_1based: 1,
                    rescale: (0.0, 100.0),
                    colormap: ColormapName::Grayscale,
                },
                TilerOutputFormat::Raster(OutputFormat::Png),
            );
            let err = reader.render(&south_up, &raster_plan).await.unwrap_err();
            assert!(matches!(err, TilerError::NotImplemented(_)), "got {err:?}");

            // >4096px GeoTIFF request returns BadRequest instead of clamping to a corrupt TIFF.
            let wide = GeoBox::from_bbox_epsg(bounds, 4326, 4100, 2).unwrap();
            let gt_plan = RenderPlan::new(
                RenderStyle::SingleBand {
                    band_1based: 1,
                    rescale: (0.0, 100.0),
                    colormap: ColormapName::Grayscale,
                },
                TilerOutputFormat::GeoTiff(Default::default()),
            );
            let err = reader.render(&wide, &gt_plan).await.unwrap_err();
            assert!(
                matches!(&err, TilerError::BadRequest(msg) if msg.contains("exceed maximum 4096x4096")),
                "expected >4096 GeoTIFF BadRequest, got {err:?}"
            );
        }
    }
}
