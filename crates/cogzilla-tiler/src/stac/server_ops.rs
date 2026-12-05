//! Async STAC operations (`JoinSet` fanout for point queries and per-asset stats,
//! expression & DEM/spatial algorithm statistics, and polygon zonal stats) over
//! [`TilerContext`] and [`NativeStacAsset`].

use std::sync::Arc;

use cogzilla_io::OpenedCog;
use cogzilla_kernel::expr_vm::ExprProgram;
use cogzilla_kernel::{ColormapName, OutputFormat, ResampleMode};
use cogzilla_proj::{CrsModel, normalize_geographic_lon};
use cogzilla_zonal::{
    PolygonMask, StatsOptions, compute_exact_grid_polygon_stats_in_crs,
};
use serde_json::{Map, Value, json};

use crate::band_stats::compute_f32_band_stats_with_context;
use crate::bbox::{render_native_preview_stats_style, render_wgs84_bbox_stats_style_with_ortho};
use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::plan::RenderStyle;
use crate::error::TilerError;
use crate::geo::tile_box_intersects_cog;
use crate::ortho::{OrthoOptions, resolve_cog_rpc, tile_box_intersects_rpc};
use crate::point_batch::{CogPointSampleOptions, sample_cog_points_at_ifd_with_ortho};
use crate::stac::item::EpochFootprintMode;
use crate::stac::multi_asset::{le_bytes_to_f32_vec, render_mixed_raster_bbox_with_ortho};
use crate::stac::native_assets::NativeStacAsset;
use crate::stac::server_helpers::{
    aspect_preserving_dims, empty_alg_stats_map, empty_expr_stats_map, raw_f32_planes_to_stats_map,
    reproject_wgs84_bounds, resolve_query_dims,
};
use crate::statistics::{
    compute_statistics_with_options, compute_statistics_with_options_and_ortho,
};
#[cfg(feature = "zarr")]
use crate::zarr::{
    compute_zarr_asset_stats_json, compute_zarr_polygon_stats, query_zarr_point_value,
    zarr_asset_covers_bbox,
};
use crate::zonal_ext::native::compute_native_exact_multi_cog_expr_stats;

pub(crate) fn is_single_band_fast_stats(bands: &RenderStyle) -> bool {
    bands.output_bands() == 1
        && matches!(
            bands,
            RenderStyle::SingleBand { .. }
                | RenderStyle::Dem { .. }
                | RenderStyle::ExprVm { .. }
                | RenderStyle::Spectral { .. }
                | RenderStyle::Speckle { .. }
        )
}

async fn render_expr_f32_plane<S: CogBlockStore + crate::stac::ZarrByteStore>(
    ctx: &TilerContext<S>,
    tiler_assets: &[crate::stac::StacRasterAsset<Arc<S>>],
    req: &crate::bbox::BboxRenderRequest<'_>,
    slot_bands: Option<&[u16]>,
) -> Result<Vec<f32>, TilerError> {
    let raw = render_mixed_raster_bbox_with_ortho(ctx, tiler_assets, req, slot_bands).await?;
    Ok(le_bytes_to_f32_vec(&raw, (req.width as usize) * (req.height as usize)))
}

/// Query a single WGS84 point against a COG, returning `{coordinates, values, band_names, band_descriptions}`.
pub async fn query_cog_point_json<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    cog: &OpenedCog,
    lon: f64,
    lat: f64,
    unscale: bool,
    nodata_override: Option<f64>,
    ortho: &OrthoOptions,
) -> Result<Value, TilerError> {
    let Some(norm_lon) = normalize_geographic_lon(lon) else {
        return Err(TilerError::NotFound(format!(
            "point ({lon}, {lat}) is outside dataset bounds"
        )));
    };
    let sampled = sample_cog_points_at_ifd_with_ortho(
        ctx,
        cog,
        &[(norm_lon, lat)],
        &CogPointSampleOptions {
            ifd_idx: 0,
            selected_bands_1based: None,
            resample: ResampleMode::Nearest,
            unscale,
            nodata_override,
            max_blocks: 0,
            ortho,
        },
    )
    .await?;
    if sampled.blocks_fetched == 0 {
        return Err(TilerError::NotFound(format!(
            "point ({lon}, {lat}) is outside dataset bounds"
        )));
    }
    let values = sampled.values_as_json_rows().into_iter().next().unwrap_or_default();
    Ok(json!({
        "coordinates": [lon, lat],
        "values": values,
        "band_names": sampled.band_names,
        "band_descriptions": sampled.band_descriptions,
    }))
}

/// Concurrent point query fanout across format-polymorphic STAC assets.
#[allow(clippy::too_many_arguments)]
pub async fn fanout_stac_point_queries<S: CogBlockStore + crate::stac::ZarrByteStore>(
    ctx: &Arc<TilerContext<S>>,
    assets: Vec<NativeStacAsset<S>>,
    (x, y): (f64, f64),
    (lon, lat): (f64, f64),
    unscale: bool,
    nodata: Option<f64>,
    ortho: &OrthoOptions,
    tolerate_not_found: Option<EpochFootprintMode>,
) -> Result<Vec<Option<Value>>, TilerError> {
    let n = assets.len();
    let mut set = tokio::task::JoinSet::new();
    for (idx, asset) in assets.into_iter().enumerate() {
        let ctx_c = Arc::clone(ctx);
        let ortho_i = ortho.clone();
        set.spawn(async move {
            let res = match asset {
                NativeStacAsset::Cog(cog) => {
                    query_cog_point_json(&ctx_c, &cog, lon, lat, unscale, nodata, &ortho_i).await
                }
                #[cfg(feature = "zarr")]
                NativeStacAsset::Zarr(zarr) => {
                    query_zarr_point_value(&zarr, lon, lat, x, y, unscale, nodata)
                        .await
                        .map(|pt| json!({ "coordinates": pt.coordinates, "values": pt.values, "band_names": pt.band_names }))
                }
                #[cfg(not(feature = "zarr"))]
                NativeStacAsset::_Phantom(_, never) => {
                    let _ = (x, y);
                    match never {}
                }
            };
            (idx, res)
        });
    }
    let mut ordered: Vec<Option<Value>> = vec![None; n];
    let mut any_hit = false;
    while let Some(res) = set.join_next().await {
        let (idx, pt_res) = res.map_err(|e| TilerError::BadRequest(format!("join error: {e}")))?;
        match pt_res {
            Ok(pt) => {
                ordered[idx] = Some(pt);
                any_hit = true;
            }
            Err(e @ TilerError::NotFound(_)) => match tolerate_not_found {
                Some(EpochFootprintMode::Union) => {}
                Some(EpochFootprintMode::Intersection) | None => return Err(e),
            },
            Err(e) => return Err(e),
        }
    }
    if tolerate_not_found.is_some() && !any_hit {
        return Err(TilerError::NotFound("Point is outside all STAC epoch bounds".into()));
    }
    Ok(ordered)
}

/// Concurrent per-asset statistics fanout across COG and Zarr STAC assets.
#[allow(clippy::too_many_arguments)]
pub async fn fanout_per_asset_stats_native<S: CogBlockStore + crate::stac::ZarrByteStore>(
    ctx: &Arc<TilerContext<S>>,
    assets: Vec<NativeStacAsset<S>>,
    entry_opts: &[(Option<String>, Option<Vec<u16>>)],
    stats_opts: &StatsOptions,
    max_size: u32,
    mask: Option<Arc<PolygonMask>>,
    area_weighted: bool,
    unscale: bool,
    nodata: Option<f64>,
    ortho: Option<&OrthoOptions>,
    reject_spatial_own_expr: bool,
) -> Result<Vec<Option<(usize, Value)>>, TilerError> {
    let n = assets.len();
    let mut set = tokio::task::JoinSet::new();
    for (idx, asset) in assets.into_iter().enumerate() {
        let ctx_c = Arc::clone(ctx);
        let mask_c = mask.clone();
        let ortho_i = ortho.cloned();
        let mut opts_c = stats_opts.clone();
        if let Some(expr_str) = entry_opts[idx].0.as_deref() {
            let prog = ExprProgram::compile(expr_str).map_err(TilerError::BadRequest)?;
            if reject_spatial_own_expr && prog.halo_pixels() > 0 {
                return Err(TilerError::BadRequest(format!(
                    "spatial operator '{}' requires a 2D raster neighborhood and is not supported on statistics routes",
                    prog.first_spatial_op_name().unwrap_or("focal")
                )));
            }
            opts_c.expressions = Some(vec![(expr_str.to_string(), prog)]);
        } else if let Some(sel) = entry_opts[idx].1.as_deref() {
            opts_c.bidx = Some(sel.to_vec());
        }
        set.spawn(async move {
            let (nb, st) = match asset {
                NativeStacAsset::Cog(cog) => {
                    let nb = cog.index.full_res().samples_per_pixel as usize;
                    let st = if let Some(ref o) = ortho_i {
                        compute_statistics_with_options_and_ortho(
                            &ctx_c, &cog, max_size, mask_c.as_deref(), unscale, None, &opts_c, o,
                        )
                        .await?
                    } else {
                        compute_statistics_with_options(
                            &ctx_c, &cog, max_size, mask_c.as_deref(), unscale, None, &opts_c,
                        )
                        .await?
                    };
                    (nb, st)
                }
                #[cfg(feature = "zarr")]
                NativeStacAsset::Zarr(zarr) => {
                    let st = if let Some(ref m) = mask_c {
                        compute_zarr_polygon_stats(
                            ctx_c.gpu.as_deref(), Some(&ctx_c.stats), &zarr, m, area_weighted,
                            unscale, nodata, &opts_c,
                        )
                        .await?
                    } else {
                        compute_zarr_asset_stats_json(
                            ctx_c.gpu.as_deref(), Some(&ctx_c.stats), &zarr, max_size, unscale,
                            nodata, &opts_c,
                        )
                        .await?
                    };
                    (1usize, st)
                }
                #[cfg(not(feature = "zarr"))]
                NativeStacAsset::_Phantom(_, never) => {
                    let _ = (area_weighted, nodata);
                    match never {}
                }
            };
            Ok::<_, TilerError>((idx, nb, st))
        });
    }
    let mut ordered: Vec<Option<(usize, Value)>> = vec![None; n];
    while let Some(res) = set.join_next().await {
        let (idx, nb, st) = res.map_err(|e| TilerError::BadRequest(format!("join error: {e}")))??;
        ordered[idx] = Some((nb, st));
    }
    Ok(ordered)
}

/// Tile intersection target for [`asset_intersects_tile_native`] and
/// [`check_epochs_intersect_tile_native`].
#[derive(Debug, Clone, Copy)]
pub struct StacTileCheck<'a> {
    /// Destination tile CRS.
    pub dst_crs: &'a CrsModel,
    /// Tile bounding box in `dst_crs`.
    pub tile_bbox: [f64; 4],
    /// Orthorectification options.
    pub ortho: &'a OrthoOptions,
}

/// Check whether a single STAC asset (COG or Zarr) intersects a tile.
pub fn asset_intersects_tile_native<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    asset: &NativeStacAsset<S>,
    check: &StacTileCheck<'_>,
) -> Result<bool, TilerError> {
    let StacTileCheck { dst_crs, tile_bbox, ortho } = *check;
    match asset {
        NativeStacAsset::Cog(cog) => {
            let full = cog.index.full_res();
            if let Some(resolved) = resolve_cog_rpc(cog, ortho)? {
                return Ok(tile_box_intersects_rpc(
                    &resolved.model, full.width, full.height, resolved.base_height, dst_crs, tile_bbox,
                ));
            }
            let crs = ctx.get_or_build_crs(cog)?;
            Ok(tile_box_intersects_cog(&crs, full, dst_crs, tile_bbox))
        }
        #[cfg(feature = "zarr")]
        NativeStacAsset::Zarr(z) => Ok(zarr_asset_covers_bbox(z, dst_crs, tile_bbox)),
        #[cfg(not(feature = "zarr"))]
        NativeStacAsset::_Phantom(_, never) => match *never {},
    }
}

/// Check whether multi-epoch STAC assets intersect a tile under the requested footprint mode.
pub fn check_epochs_intersect_tile_native<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    assets: &[NativeStacAsset<S>],
    slot_epochs: &[usize],
    referenced_epochs: &[usize],
    footprint_mode: EpochFootprintMode,
    check: &StacTileCheck<'_>,
) -> Result<bool, TilerError> {
    let mut epoch_hit = vec![false; referenced_epochs.len()];
    let mut any_intersects = false;
    for (idx, asset) in assets.iter().enumerate() {
        if asset_intersects_tile_native(ctx, asset, check)? {
            any_intersects = true;
            let ep = slot_epochs.get(idx).copied().unwrap_or(1);
            if let Some(pos) = referenced_epochs.iter().position(|&e| e == ep) {
                epoch_hit[pos] = true;
            }
            if footprint_mode == EpochFootprintMode::Union {
                return Ok(true);
            }
        }
    }
    Ok(match footprint_mode {
        EpochFootprintMode::Intersection => !epoch_hit.is_empty() && epoch_hit.iter().all(|&h| h),
        EpochFootprintMode::Union => any_intersects,
    })
}

fn expr_band_key(idx: usize) -> String {
    format!("b{}", idx + 1)
}

fn build_expr_stats_style(
    prog: ExprProgram,
    unscale: bool,
    apply_unscale: &impl Fn(&mut RenderStyle),
) -> RenderStyle {
    let mut bands = RenderStyle::ExprVm {
        prog,
        rescale: (0.0, 1.0),
        colormap: ColormapName::Grayscale,
    };
    if unscale {
        apply_unscale(&mut bands);
    }
    bands
}

fn bbox_stats_req_from_render<'a>(
    req: &crate::bbox::BboxRenderRequest<'a>,
    description: &'a str,
    stats_opts: &'a StatsOptions,
) -> crate::bbox::BboxStatsRequest<'a> {
    crate::bbox::BboxStatsRequest {
        bbox: req.bbox,
        width: req.width,
        height: req.height,
        poly_mask: req.poly_mask,
        style: req.style,
        resample: req.resample,
        nodata_override: req.nodata_override,
        unscale: req.unscale,
        description,
        stats_opts,
        ortho: req.ortho,
    }
}

/// Pure accumulator for computing the union of `[min_x, min_y, max_x, max_y]` bounding boxes.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BoundsUnionAccumulator {
    acc: [f64; 4],
}

impl Default for BoundsUnionAccumulator {
    fn default() -> Self {
        Self::new()
    }
}

impl BoundsUnionAccumulator {
    pub(crate) const fn new() -> Self {
        Self {
            acc: [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY],
        }
    }

    pub(crate) fn include(&mut self, b: [f64; 4]) {
        self.acc = [
            self.acc[0].min(b[0]),
            self.acc[1].min(b[1]),
            self.acc[2].max(b[2]),
            self.acc[3].max(b[3]),
        ];
    }

    pub(crate) fn finish(self) -> Option<[f64; 4]> {
        self.acc.iter().all(|v| v.is_finite()).then_some(self.acc)
    }
}

/// Build a [`crate::bbox::BboxRenderRequest`] for `OutputFormat::RawF32` statistics extraction.
#[allow(clippy::too_many_arguments)]
pub(crate) fn raw_f32_stats_render_req<'a>(
    bbox: [f64; 4],
    dst_crs: &'a CrsModel,
    native_preview: bool,
    dims: (u32, u32),
    poly_mask: Option<&'a PolygonMask>,
    style: &'a RenderStyle,
    resample: ResampleMode,
    nodata_override: Option<f64>,
    unscale: bool,
    ortho: &'a OrthoOptions,
) -> crate::bbox::BboxRenderRequest<'a> {
    crate::bbox::BboxRenderRequest {
        bbox,
        dst_crs,
        native_preview,
        width: dims.0,
        height: dims.1,
        poly_mask,
        style,
        resample,
        format: OutputFormat::RawF32,
        nodata_override,
        custom_lut: None,
        color_formula: None,
        return_mask: true,
        unscale,
        ortho,
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn eval_spatial_alg_stats_core<S: CogBlockStore + crate::stac::ZarrByteStore>(
    ctx: &TilerContext<S>,
    assets: &[NativeStacAsset<S>],
    cogs_opt: Option<&[Arc<OpenedCog>]>,
    dem_slots: Option<&[u16]>,
    alg_name: &str,
    stats_opts: &StatsOptions,
    req: &crate::bbox::BboxRenderRequest<'_>,
) -> Result<Value, TilerError> {
    if let Some(cogs) = cogs_opt
        && dem_slots.is_none()
        && is_single_band_fast_stats(req.style)
    {
        let stats_req = bbox_stats_req_from_render(req, alg_name, stats_opts);
        let stat = if req.native_preview {
            render_native_preview_stats_style(ctx, cogs, &stats_req).await?
        } else {
            render_wgs84_bbox_stats_style_with_ortho(ctx, cogs, &stats_req).await?
        };
        return Ok(json!({ "b1": stat }));
    }
    let raw = if req.native_preview {
        crate::stac::tile_helpers::render_stac_raster_bbox_opt_with_ortho(ctx, assets, dem_slots, req).await?
    } else {
        render_mixed_raster_bbox_with_ortho(ctx, assets, req, dem_slots).await?
    };
    Ok(raw_f32_planes_to_stats_map(
        ctx, &raw, (req.width as usize) * (req.height as usize), alg_name, stats_opts,
    ))
}

/// Evaluate compiled expressions over a bbox for `GET /stac/statistics` (single- or multi-epoch).
#[allow(clippy::too_many_arguments)]
pub async fn eval_compiled_expr_stats_native<S: CogBlockStore + crate::stac::ZarrByteStore>(
    ctx: &TilerContext<S>,
    assets: &[NativeStacAsset<S>],
    slot_bands: Option<&[u16]>,
    compiled: Vec<(String, ExprProgram)>,
    bbox: [f64; 4],
    eval_crs: &CrsModel,
    native_preview: bool,
    out_w: u32,
    out_h: u32,
    resample: ResampleMode,
    nodata: Option<f64>,
    unscale: bool,
    stats_opts: &StatsOptions,
    apply_unscale: impl Fn(&mut RenderStyle),
) -> Result<Value, TilerError> {
    let all_cog = assets.iter().all(|a| matches!(a, NativeStacAsset::Cog(_)));
    let cogs_fast: Option<Vec<Arc<OpenedCog>>> = (native_preview && all_cog && slot_bands.is_none())
        .then(|| assets.iter().filter_map(|a| a.as_cog().cloned()).collect());
    let default_ortho = OrthoOptions::default();
    let mut map = Map::new();
    for (idx, (desc, prog)) in compiled.into_iter().enumerate() {
        let bands = build_expr_stats_style(prog, unscale, &apply_unscale);
        let req = raw_f32_stats_render_req(
            bbox, eval_crs, native_preview, (out_w, out_h), None,
            &bands, resample, nodata, unscale, &default_ortho,
        );
        let stat = if let Some(ref cogs) = cogs_fast {
            let stats_req = bbox_stats_req_from_render(&req, &desc, stats_opts);
            render_native_preview_stats_style(ctx, cogs, &stats_req).await?
        } else {
            let pixels = render_expr_f32_plane(ctx, assets, &req, slot_bands).await?;
            compute_f32_band_stats_with_context(ctx, &pixels, &desc, stats_opts)
        };
        map.insert(expr_band_key(idx), stat);
    }
    Ok(Value::Object(map))
}

/// Parameters for [`eval_post_dem_polygon_stats_native`].
#[derive(Debug, Clone, Copy)]
pub struct PostDemPolygonStatsParams<'a> {
    /// Optional all-COG slice for fast-path stats.
    pub cogs_opt: Option<&'a [Arc<OpenedCog>]>,
    /// Optional per-slot 1-based band indices.
    pub dem_slots: Option<&'a [u16]>,
    /// DEM/spatial algorithm rendering style.
    pub bands: &'a RenderStyle,
    /// Algorithm display name.
    pub alg_name: &'a str,
    /// Target polygon mask.
    pub mask: &'a PolygonMask,
    /// Polygon WGS84 bounding box.
    pub poly_bbox: [f64; 4],
    /// Maximum dimension for aspect-preserving sizing.
    pub max_size: u32,
    /// Optional explicit output width.
    pub width: Option<u32>,
    /// Optional explicit output height.
    pub height: Option<u32>,
    /// Resampling kernel.
    pub resample: ResampleMode,
    /// Optional nodata override.
    pub nodata: Option<f64>,
    /// Whether to apply band scale/offset unscaling.
    pub unscale: bool,
    /// Statistics options.
    pub stats_opts: &'a StatsOptions,
    /// Orthorectification options.
    pub ortho: &'a OrthoOptions,
}

/// Evaluate a DEM/spatial algorithm over a polygon mask for `POST /stac/statistics`.
pub async fn eval_post_dem_polygon_stats_native<S: CogBlockStore + crate::stac::ZarrByteStore>(
    ctx: &TilerContext<S>,
    assets: &[NativeStacAsset<S>],
    params: &PostDemPolygonStatsParams<'_>,
) -> Result<Value, TilerError> {
    let PostDemPolygonStatsParams {
        cogs_opt,
        dem_slots,
        bands,
        alg_name,
        mask,
        poly_bbox,
        max_size,
        width,
        height,
        resample,
        nodata,
        unscale,
        stats_opts,
        ortho,
    } = *params;
    if mask.is_empty() {
        return Ok(empty_alg_stats_map(alg_name, stats_opts));
    }
    let (def_w, def_h) = aspect_preserving_dims(poly_bbox, max_size);
    let dims = resolve_query_dims(def_w, def_h, width, height);
    let req = raw_f32_stats_render_req(
        poly_bbox, &CrsModel::Geographic, false, dims, Some(mask),
        bands, resample, nodata, unscale, ortho,
    );
    eval_spatial_alg_stats_core(ctx, assets, cogs_opt, dem_slots, alg_name, stats_opts, &req).await
}

/// Parameters for [`eval_post_expr_polygon_stats_native`].
#[derive(Debug, Clone, Copy)]
pub struct PostExprPolygonStatsParams<'a> {
    /// Optional all-COG slice for native-grid exact stats.
    pub cogs_opt: Option<&'a [Arc<OpenedCog>]>,
    /// Optional per-slot 1-based band indices.
    pub slots: Option<&'a [u16]>,
    /// Target polygon mask.
    pub mask: &'a PolygonMask,
    /// Polygon WGS84 bounding box.
    pub poly_bbox: [f64; 4],
    /// Optional explicit destination CRS.
    pub dst_crs: Option<&'a CrsModel>,
    /// Optional coordinate CRS of the polygon geometry.
    pub coord_crs: Option<&'a CrsModel>,
    /// Maximum dimension for aspect-preserving sizing.
    pub max_size: u32,
    /// Optional explicit output width.
    pub width: Option<u32>,
    /// Optional explicit output height.
    pub height: Option<u32>,
    /// Resampling kernel.
    pub resample: ResampleMode,
    /// Optional nodata override.
    pub nodata: Option<f64>,
    /// Whether to apply band scale/offset unscaling.
    pub unscale: bool,
    /// Statistics options.
    pub stats_opts: &'a StatsOptions,
    /// Orthorectification options.
    pub ortho: &'a OrthoOptions,
}

/// Evaluate compiled expressions over a polygon mask for `POST /stac/statistics`.
pub async fn eval_post_expr_polygon_stats_native<S: CogBlockStore + crate::stac::ZarrByteStore>(
    ctx: &TilerContext<S>,
    assets: &[NativeStacAsset<S>],
    compiled: Vec<(String, ExprProgram)>,
    params: &PostExprPolygonStatsParams<'_>,
    apply_unscale: impl Fn(&mut RenderStyle),
) -> Result<Value, TilerError> {
    let PostExprPolygonStatsParams {
        cogs_opt,
        slots,
        mask,
        poly_bbox,
        dst_crs,
        coord_crs,
        max_size,
        width,
        height,
        resample,
        nodata,
        unscale,
        stats_opts,
        ortho,
    } = *params;
    if mask.is_empty() {
        return Ok(empty_expr_stats_map(&compiled, stats_opts));
    }
    if width.is_none()
        && height.is_none()
        && !ortho.is_explicitly_requested()
        && let Some(cogs) = cogs_opt
        && cogs.iter().all(|c| c.index.has_geo_transform)
        && let Some(exact) = compute_native_exact_multi_cog_expr_stats(
            ctx,
            cogs,
            &crate::zonal_ext::native::MultiCogExprStatsParams {
                slot_bands: slots,
                pm: mask,
                max_size,
                unscale,
                nodata_override: nodata,
                exprs: &compiled,
                opts: stats_opts,
            },
        )
        .await?
    {
        return Ok(exact);
    }
    let eval_crs = if let Some(dst) = dst_crs {
        dst.clone()
    } else if let Some(cc) = coord_crs
        && !matches!(cc, CrsModel::Geographic)
    {
        cc.clone()
    } else if let Some(first) = assets.first()
        && let Ok((c, _, _, _, _, epsg_opt, _)) = first.crs_and_bounds_with_ortho(ctx, ortho)
        && epsg_opt.is_some()
        && !matches!(c, CrsModel::Geographic)
    {
        c
    } else {
        CrsModel::Geographic
    };
    let mut eval_bbox = if matches!(eval_crs, CrsModel::Geographic) {
        poly_bbox
    } else {
        let mut padded_wgs = poly_bbox;
        crate::geo::pad_degenerate_wgs84_bbox(&mut padded_wgs);
        reproject_wgs84_bounds(padded_wgs, &eval_crs)?
    };
    if eval_bbox[2] <= eval_bbox[0] || eval_bbox[3] <= eval_bbox[1] {
        let (px_dx, px_dy) = if matches!(eval_crs, CrsModel::Geographic) {
            if let Some(first) = assets.first()
                && let Ok((_, fw, fh, b, _, _, _)) = first.crs_and_bounds_with_ortho(ctx, ortho)
            {
                (
                    ((b[2] - b[0]).abs() / fw.max(1) as f64).max(1e-6),
                    ((b[3] - b[1]).abs() / fh.max(1) as f64).max(1e-6),
                )
            } else {
                (1e-5, 1e-5)
            }
        } else {
            (10.0, 10.0)
        };
        if eval_bbox[2] <= eval_bbox[0] {
            eval_bbox[0] -= 0.5 * px_dx;
            eval_bbox[2] += 0.5 * px_dx;
        }
        if eval_bbox[3] <= eval_bbox[1] {
            eval_bbox[1] -= 0.5 * px_dy;
            eval_bbox[3] += 0.5 * px_dy;
        }
    }
    let (def_w, def_h) = aspect_preserving_dims(eval_bbox, max_size);
    let (out_w, out_h) = resolve_query_dims(def_w, def_h, width, height);
    let mut rendered = Vec::with_capacity(compiled.len());
    for (idx, (desc, prog)) in compiled.into_iter().enumerate() {
        let bands = build_expr_stats_style(prog, unscale, &apply_unscale);
        let req = raw_f32_stats_render_req(
            eval_bbox, &eval_crs, false, (out_w, out_h), None,
            &bands, resample, nodata, unscale, ortho,
        );
        let pixels = render_expr_f32_plane(ctx, assets, &req, slots).await?;
        rendered.push((expr_band_key(idx), desc, pixels));
    }
    let plane_refs: Vec<(&str, &str, &[f32])> = rendered
        .iter()
        .map(|(k, d, p)| (k.as_str(), d.as_str(), p.as_slice()))
        .collect();
    Ok(compute_exact_grid_polygon_stats_in_crs(
        &plane_refs, eval_bbox, &eval_crs, out_w as usize, out_h as usize, mask, stats_opts,
    )?)
}

/// Compute union WGS84 bounds across a slice of [`NativeStacAsset`]s.
pub fn union_native_assets_bounds<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    assets: &[NativeStacAsset<S>],
    ortho: &OrthoOptions,
) -> Result<[f64; 4], TilerError> {
    let mut bounds = BoundsUnionAccumulator::new();
    for asset in assets {
        bounds.include(asset.wgs84_bounds_with_ortho(ctx, ortho)?);
    }
    bounds
        .finish()
        .ok_or_else(|| TilerError::BadRequest("STAC item has no valid bounds".into()))
}

/// Pre-resolved epoch assets and slot-to-epoch mapping for [`compute_epochs_wgs84_bounds_native`].
pub type PreResolvedEpochAssets<'a, S> =
    (&'a [NativeStacAsset<S>], &'a [usize], &'a [usize], EpochFootprintMode);

/// Compute single- or multi-epoch WGS84 bounds for STAC items, resolving fallback assets lazily
/// when items omit top-level `bbox`.
#[allow(clippy::too_many_arguments)]
pub async fn compute_epochs_wgs84_bounds_native<S: CogBlockStore, F, Fut>(
    ctx: &TilerContext<S>,
    items: &[Arc<crate::stac::StacItem>],
    pre_resolved: Option<PreResolvedEpochAssets<'_, S>>,
    requested_assets: &[String],
    asset_specs: &[crate::stac::AssetSpec],
    asset_bidx_by_name: &[(String, Vec<u16>)],
    expr_raw: Option<&str>,
    top_bidx: &[u16],
    ortho: &OrthoOptions,
    resolve_item_assets: F,
) -> Result<[f64; 4], TilerError>
where
    F: Fn(Arc<crate::stac::StacItem>, Vec<String>) -> Fut,
    Fut: std::future::Future<Output = Result<Vec<NativeStacAsset<S>>, TilerError>>,
{
    if items.len() <= 1 {
        let item = items
            .first()
            .ok_or_else(|| TilerError::BadRequest("missing STAC item".into()))?;
        if let Some(b) = item.bbox.filter(|_| !ortho.is_explicitly_requested()) {
            return Ok(b);
        }
        if let Some((a, _, _, _)) = pre_resolved {
            return union_native_assets_bounds(ctx, a, ortho);
        }
        let names: Vec<String> = if requested_assets.is_empty() && expr_raw.is_none() {
            item.assets.keys().take(16).cloned().collect()
        } else {
            crate::stac::select_stac_asset_names(item, requested_assets, expr_raw)?
        };
        let resolved = resolve_item_assets(Arc::clone(item), names).await?;
        return union_native_assets_bounds(ctx, &resolved, ortho);
    }

    let (mode, referenced_epochs) = if let Some((_, _, refs, mode)) = pre_resolved {
        (mode, refs.to_vec())
    } else if !requested_assets.is_empty() || expr_raw.is_some() {
        let plan = crate::stac::plan_multi_epoch_stac(
            items, asset_specs, asset_bidx_by_name, expr_raw, top_bidx,
        )?;
        (plan.footprint_mode, plan.referenced_epochs)
    } else {
        (EpochFootprintMode::Intersection, (1..=items.len()).collect())
    };

    let mut per_epoch = Vec::with_capacity(referenced_epochs.len());
    for epoch in referenced_epochs {
        let item = &items[epoch - 1];
        if let Some(b) = item.bbox {
            per_epoch.push(b);
            continue;
        }
        let mut ep_assets: Vec<NativeStacAsset<S>> = pre_resolved
            .map(|(assets, epochs, _, _)| {
                assets
                    .iter()
                    .zip(epochs)
                    .filter(|(_, ep)| **ep == epoch)
                    .map(|(a, _)| a.clone())
                    .collect()
            })
            .unwrap_or_default();
        if ep_assets.is_empty() {
            let names: Vec<String> = item.assets.keys().take(16).cloned().collect();
            ep_assets = resolve_item_assets(Arc::clone(item), names).await?;
        }
        per_epoch.push(
            union_native_assets_bounds(ctx, &ep_assets, ortho)
                .map_err(|_| TilerError::BadRequest(format!("STAC epoch t{epoch} has no valid bounds")))?,
        );
    }
    crate::stac::server_helpers::combine_epoch_bboxes(&per_epoch, mode)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use cogzilla_io::MemoryByteStore;
    use cogzilla_kernel::DemAlgorithm;
    use cogzilla_raster::{SampleType, SpeckleAlgorithm};
    use cogzilla_tiff::geotiff::{
        GeoTiffGridSpec, GeoTiffWriteOptions, write_geotiff_typed_f32_chw_with_options,
    };

    use crate::stac::{StacAssetMeta, StacItem};

    fn make_f32_cog(
        bands: usize,
        w: u32,
        h: u32,
        bbox: [f64; 4],
        epsg: u16,
        pixel_fn: impl Fn(usize, u32, u32) -> f32,
    ) -> Vec<u8> {
        let mut raw = Vec::with_capacity(bands * (w * h) as usize * 4);
        for b in 0..bands {
            for y in 0..h {
                for x in 0..w {
                    raw.extend_from_slice(&pixel_fn(b, x, y).to_le_bytes());
                }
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
                epsg,
                return_mask: false,
                options: GeoTiffWriteOptions::default(),
            },
        )
        .to_vec()
    }

    fn make_stac_item(id: &str, bbox: Option<[f64; 4]>, asset_names: &[&str]) -> Arc<StacItem> {
        let mut assets = BTreeMap::new();
        for &name in asset_names {
            assets.insert(
                name.to_string(),
                StacAssetMeta::cog(format!("mem://stac_server_ops_item_{id}_{name}.tif")),
            );
        }
        Arc::new(StacItem {
            id: id.to_string(),
            bbox,
            geometry: None,
            assets,
            cube_data_variables: Vec::new(),
            renders: BTreeMap::new(),
            item_rpc: None,
            rpc_sidecar_href: None,
        })
    }

    fn rect_polygon(min_lon: f64, min_lat: f64, max_lon: f64, max_lat: f64) -> (PolygonMask, [f64; 4]) {
        PolygonMask::from_geojson(&json!({
            "type": "Polygon",
            "coordinates": [[
                [min_lon, min_lat],
                [max_lon, min_lat],
                [max_lon, max_lat],
                [min_lon, max_lat],
                [min_lon, min_lat]
            ]]
        }))
        .expect("valid polygon geojson")
    }

    #[test]
    fn is_single_band_fast_stats_classifies_styles() {
        let single = RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 1.0),
            colormap: ColormapName::Grayscale,
        };
        assert!(is_single_band_fast_stats(&single));

        let dem = RenderStyle::Dem {
            band_1based: 1,
            algorithm: DemAlgorithm::Slope { z_factor: 1.0 },
            rescale: (0.0, 90.0),
            colormap: ColormapName::Grayscale,
            math: None,
        };
        assert!(is_single_band_fast_stats(&dem));

        let expr = RenderStyle::ExprVm {
            prog: ExprProgram::compile("b1 + 1").expect("compile"),
            rescale: (0.0, 1.0),
            colormap: ColormapName::Grayscale,
        };
        assert!(is_single_band_fast_stats(&expr));

        let speckle = RenderStyle::Speckle {
            bands_1based: vec![1],
            algorithm: SpeckleAlgorithm::Lee {
                window: 3,
                looks: 1.0,
                to_db: false,
            },
            post: None,
            rescale_min: [0.0; 3],
            rescale_max: [1.0; 3],
            colormap: ColormapName::Grayscale,
        };
        assert!(is_single_band_fast_stats(&speckle));

        let rgb = RenderStyle::Rgb {
            bands_1based: [1, 2, 3],
            rescale_min: [0.0; 3],
            rescale_max: [255.0; 3],
        };
        assert!(!is_single_band_fast_stats(&rgb));
    }

    #[tokio::test]
    async fn query_cog_point_json_in_bounds_oob_nan_and_nodata() {
        let store = MemoryByteStore::new();
        let uri = "mem://stac_server_ops_point_basic.tif";
        store.insert(
            uri,
            make_f32_cog(2, 8, 8, [-10.0, 40.0, -9.0, 41.0], 4326, |b, _x, _y| {
                if b == 0 { 42.0 } else { 100.0 }
            }),
        );
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let cog = ctx.open_cog(uri).await.expect("open cog");
        let ortho = OrthoOptions::default();

        // In-bounds hit
        let pt = query_cog_point_json(&ctx, &cog, -9.5, 40.5, false, None, &ortho)
            .await
            .expect("in-bounds point");
        assert_eq!(pt["coordinates"], json!([-9.5, 40.5]));
        assert_eq!(pt["values"], json!([42.0, 100.0]));
        assert_eq!(pt["band_names"].as_array().map(Vec::len), Some(2));

        // Out-of-bounds returns NotFound
        let err = query_cog_point_json(&ctx, &cog, 20.0, 20.0, false, None, &ortho)
            .await
            .expect_err("oob should fail");
        assert!(matches!(err, TilerError::NotFound(_)), "got {err:?}");

        // Non-finite longitude returns NotFound via normalize_geographic_lon
        let err_nan = query_cog_point_json(&ctx, &cog, f64::NAN, 40.5, false, None, &ortho)
            .await
            .expect_err("NaN lon should fail");
        assert!(matches!(err_nan, TilerError::NotFound(_)), "got {err_nan:?}");

        // nodata_override masks matching value to null
        let masked = query_cog_point_json(&ctx, &cog, -9.5, 40.5, false, Some(42.0), &ortho)
            .await
            .expect("nodata point");
        assert_eq!(masked["values"], json!([null, 100.0]));
    }

    #[tokio::test]
    async fn fanout_stac_point_queries_preserves_order_and_footprint_modes() {
        let store = MemoryByteStore::new();
        let uri_a = "mem://stac_server_ops_fanout_pt_a.tif";
        let uri_b = "mem://stac_server_ops_fanout_pt_b.tif";
        store.insert(
            uri_a,
            make_f32_cog(1, 8, 8, [0.0, 0.0, 1.0, 1.0], 4326, |_, _, _| 11.0),
        );
        store.insert(
            uri_b,
            make_f32_cog(1, 8, 8, [0.5, 0.0, 1.5, 1.0], 4326, |_, _, _| 22.0),
        );
        let ctx = Arc::new(TilerContext::new(store, 4 * 1024 * 1024));
        let cog_a = ctx.open_cog(uri_a).await.expect("open a");
        let cog_b = ctx.open_cog(uri_b).await.expect("open b");
        let ortho = OrthoOptions::default();

        // Overlap point (0.75, 0.5) hits both in order [a, b]
        let both = fanout_stac_point_queries(
            &ctx,
            vec![NativeStacAsset::Cog(Arc::clone(&cog_a)), NativeStacAsset::Cog(Arc::clone(&cog_b))],
            (0.75, 0.5),
            (0.75, 0.5),
            false,
            None,
            &ortho,
            None,
        )
        .await
        .expect("both hit");
        assert_eq!(both.len(), 2);
        assert_eq!(both[0].as_ref().unwrap()["values"], json!([11.0]));
        assert_eq!(both[1].as_ref().unwrap()["values"], json!([22.0]));

        // Point (0.25, 0.5) hits only asset A:
        // Union tolerates missing asset B and returns [Some, None]
        let union_res = fanout_stac_point_queries(
            &ctx,
            vec![NativeStacAsset::Cog(Arc::clone(&cog_a)), NativeStacAsset::Cog(Arc::clone(&cog_b))],
            (0.25, 0.5),
            (0.25, 0.5),
            false,
            None,
            &ortho,
            Some(EpochFootprintMode::Union),
        )
        .await
        .expect("union tolerates partial miss");
        assert!(union_res[0].is_some());
        assert!(union_res[1].is_none());

        // Intersection fails on partial miss
        let inter_err = fanout_stac_point_queries(
            &ctx,
            vec![NativeStacAsset::Cog(Arc::clone(&cog_a)), NativeStacAsset::Cog(Arc::clone(&cog_b))],
            (0.25, 0.5),
            (0.25, 0.5),
            false,
            None,
            &ortho,
            Some(EpochFootprintMode::Intersection),
        )
        .await
        .expect_err("intersection rejects partial miss");
        assert!(matches!(inter_err, TilerError::NotFound(_)));

        // Union fails when NO asset covers the point
        let all_miss = fanout_stac_point_queries(
            &ctx,
            vec![NativeStacAsset::Cog(cog_a), NativeStacAsset::Cog(cog_b)],
            (5.0, 5.0),
            (5.0, 5.0),
            false,
            None,
            &ortho,
            Some(EpochFootprintMode::Union),
        )
        .await
        .expect_err("union rejects total miss");
        assert!(matches!(all_miss, TilerError::NotFound(_)));
    }

    #[tokio::test]
    async fn fanout_per_asset_stats_native_handles_bidx_expr_and_spatial_rejection() {
        let store = MemoryByteStore::new();
        let uri_a = "mem://stac_server_ops_per_asset_a.tif";
        let uri_b = "mem://stac_server_ops_per_asset_b.tif";
        store.insert(
            uri_a,
            make_f32_cog(2, 8, 8, [0.0, 0.0, 1.0, 1.0], 4326, |b, _, _| {
                if b == 0 { 10.0 } else { 30.0 }
            }),
        );
        store.insert(
            uri_b,
            make_f32_cog(1, 8, 8, [0.0, 0.0, 1.0, 1.0], 4326, |_, _, _| 5.0),
        );
        let ctx = Arc::new(TilerContext::new(store, 4 * 1024 * 1024));
        let cog_a = ctx.open_cog(uri_a).await.expect("open a");
        let cog_b = ctx.open_cog(uri_b).await.expect("open b");
        let opts = StatsOptions::default();

        // Asset A selects band 2; Asset B evaluates expression b1 * 4
        let res = fanout_per_asset_stats_native(
            &ctx,
            vec![NativeStacAsset::Cog(Arc::clone(&cog_a)), NativeStacAsset::Cog(Arc::clone(&cog_b))],
            &[(None, Some(vec![2])), (Some("b1 * 4".into()), None)],
            &opts,
            64,
            None,
            false,
            false,
            None,
            None,
            true,
        )
        .await
        .expect("per-asset stats");
        assert_eq!(res.len(), 2);
        let (nb_a, st_a) = res[0].as_ref().expect("asset a stats");
        assert_eq!(*nb_a, 2);
        assert_eq!(st_a["b2"]["mean"].as_f64(), Some(30.0));
        let (nb_b, st_b) = res[1].as_ref().expect("asset b stats");
        assert_eq!(*nb_b, 1);
        assert_eq!(st_b["b1"]["mean"].as_f64(), Some(20.0));

        // Spatial operator rejected when reject_spatial_own_expr = true
        let spatial_err = fanout_per_asset_stats_native(
            &ctx,
            vec![NativeStacAsset::Cog(Arc::clone(&cog_b))],
            &[(Some("focal_mean(b1, 3)".into()), None)],
            &opts,
            64,
            None,
            false,
            false,
            None,
            None,
            true,
        )
        .await
        .expect_err("spatial expr should be rejected");
        assert!(matches!(spatial_err, TilerError::BadRequest(_)), "got {spatial_err:?}");

        // Syntax error rejected with BadRequest
        let syntax_err = fanout_per_asset_stats_native(
            &ctx,
            vec![NativeStacAsset::Cog(cog_b)],
            &[(Some("b1 + *".into()), None)],
            &opts,
            64,
            None,
            false,
            false,
            None,
            None,
            false,
        )
        .await
        .expect_err("invalid expr should fail");
        assert!(matches!(syntax_err, TilerError::BadRequest(_)));
    }

    #[tokio::test]
    async fn asset_and_epoch_tile_intersection_checks() {
        let store = MemoryByteStore::new();
        let uri_1 = "mem://stac_server_ops_tile_check_1.tif";
        let uri_2 = "mem://stac_server_ops_tile_check_2.tif";
        store.insert(
            uri_1,
            make_f32_cog(1, 8, 8, [0.0, 0.0, 2.0, 2.0], 4326, |_, _, _| 1.0),
        );
        store.insert(
            uri_2,
            make_f32_cog(1, 8, 8, [1.5, 0.0, 3.5, 2.0], 4326, |_, _, _| 2.0),
        );
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let a1 = NativeStacAsset::Cog(ctx.open_cog(uri_1).await.expect("open 1"));
        let a2 = NativeStacAsset::Cog(ctx.open_cog(uri_2).await.expect("open 2"));
        let ortho = OrthoOptions::default();

        let hit_only_1 = StacTileCheck {
            dst_crs: &CrsModel::Geographic,
            tile_bbox: [0.1, 0.1, 0.5, 0.5],
            ortho: &ortho,
        };
        let hit_both = StacTileCheck {
            dst_crs: &CrsModel::Geographic,
            tile_bbox: [1.6, 0.1, 1.9, 0.9],
            ortho: &ortho,
        };
        let hit_none = StacTileCheck {
            dst_crs: &CrsModel::Geographic,
            tile_bbox: [10.0, 10.0, 11.0, 11.0],
            ortho: &ortho,
        };

        assert!(asset_intersects_tile_native(&ctx, &a1, &hit_only_1).unwrap());
        assert!(!asset_intersects_tile_native(&ctx, &a2, &hit_only_1).unwrap());

        let assets = [a1, a2];
        let slot_epochs = [1usize, 2usize];
        let refs = [1usize, 2usize];

        assert!(check_epochs_intersect_tile_native(
            &ctx, &assets, &slot_epochs, &refs, EpochFootprintMode::Union, &hit_only_1
        ).unwrap());
        assert!(!check_epochs_intersect_tile_native(
            &ctx, &assets, &slot_epochs, &refs, EpochFootprintMode::Intersection, &hit_only_1
        ).unwrap());
        assert!(check_epochs_intersect_tile_native(
            &ctx, &assets, &slot_epochs, &refs, EpochFootprintMode::Intersection, &hit_both
        ).unwrap());
        assert!(!check_epochs_intersect_tile_native(
            &ctx, &assets, &slot_epochs, &refs, EpochFootprintMode::Union, &hit_none
        ).unwrap());
        // Empty referenced_epochs cannot satisfy Intersection
        assert!(!check_epochs_intersect_tile_native(
            &ctx, &assets, &slot_epochs, &[], EpochFootprintMode::Intersection, &hit_both
        ).unwrap());
    }

    #[tokio::test]
    async fn eval_compiled_expr_stats_native_fast_and_general_paths() {
        let store = MemoryByteStore::new();
        let uri_a = "mem://stac_server_ops_expr_stats_a.tif";
        let uri_b = "mem://stac_server_ops_expr_stats_b.tif";
        let bbox = [0.0, 0.0, 1.0, 1.0];
        store.insert(uri_a, make_f32_cog(1, 8, 8, bbox, 4326, |_, _, _| 10.0));
        store.insert(uri_b, make_f32_cog(1, 8, 8, bbox, 4326, |_, _, _| 30.0));
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let assets = [
            NativeStacAsset::Cog(ctx.open_cog(uri_a).await.expect("open a")),
            NativeStacAsset::Cog(ctx.open_cog(uri_b).await.expect("open b")),
        ];
        let stats_opts = StatsOptions::default();

        // Fast native-preview path (native_preview=true, slot_bands=None)
        let compiled_fast = vec![
            ("sum".to_string(), ExprProgram::compile("b1 + b2").expect("compile")),
            ("diff".to_string(), ExprProgram::compile("b2 - b1").expect("compile")),
        ];
        let fast = eval_compiled_expr_stats_native(
            &ctx,
            &assets,
            None,
            compiled_fast,
            bbox,
            &CrsModel::Geographic,
            true,
            8,
            8,
            ResampleMode::Nearest,
            None,
            false,
            &stats_opts,
            |_| {},
        )
        .await
        .expect("fast expr stats");
        assert_eq!(fast["b1"]["mean"].as_f64(), Some(40.0));
        assert_eq!(fast["b2"]["mean"].as_f64(), Some(20.0));

        // General path (native_preview=false, explicit slot_bands)
        let compiled_gen = vec![(
            "scaled".to_string(),
            ExprProgram::compile("b1 * 3 + b2").expect("compile"),
        )];
        let general = eval_compiled_expr_stats_native(
            &ctx,
            &assets,
            Some(&[1, 1]),
            compiled_gen,
            bbox,
            &CrsModel::Geographic,
            false,
            8,
            8,
            ResampleMode::Nearest,
            None,
            false,
            &stats_opts,
            |_| {},
        )
        .await
        .expect("general expr stats");
        assert_eq!(general["b1"]["mean"].as_f64(), Some(60.0));
    }

    #[tokio::test]
    async fn eval_post_dem_polygon_stats_native_empty_fast_and_fallback() {
        let store = MemoryByteStore::new();
        let uri = "mem://stac_server_ops_dem_poly.tif";
        let bbox = [0.0, 0.0, 1.0, 1.0];
        // Linear ramp along x so slope is strictly positive and deterministic
        store.insert(
            uri,
            make_f32_cog(1, 16, 16, bbox, 4326, |_, x, y| (x as f32) * 100.0 + (y as f32) * 50.0),
        );
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let cog = ctx.open_cog(uri).await.expect("open dem");
        let assets = [NativeStacAsset::Cog(Arc::clone(&cog))];
        let cogs = [Arc::clone(&cog)];
        let style = RenderStyle::Dem {
            band_1based: 1,
            algorithm: DemAlgorithm::Slope { z_factor: 1.0 },
            rescale: (0.0, 90.0),
            colormap: ColormapName::Grayscale,
            math: None,
        };
        let stats_opts = StatsOptions::default();
        let ortho = OrthoOptions::default();

        // 1. Empty polygon mask returns empty stats map
        let empty_mask = PolygonMask::empty();
        let empty_res = eval_post_dem_polygon_stats_native(
            &ctx,
            &assets,
            &PostDemPolygonStatsParams {
                cogs_opt: Some(&cogs),
                dem_slots: None,
                bands: &style,
                alg_name: "slope",
                mask: &empty_mask,
                poly_bbox: bbox,
                max_size: 32,
                width: Some(8),
                height: Some(8),
                resample: ResampleMode::Nearest,
                nodata: None,
                unscale: false,
                stats_opts: &stats_opts,
                ortho: &ortho,
            },
        )
        .await
        .expect("empty mask");
        assert_eq!(empty_res["b1"]["count"].as_u64(), Some(0));

        // 2. Fast path (cogs_opt = Some, dem_slots = None, single-band Dem)
        let (mask, poly_bbox) = rect_polygon(0.2, 0.2, 0.8, 0.8);
        let fast_res = eval_post_dem_polygon_stats_native(
            &ctx,
            &assets,
            &PostDemPolygonStatsParams {
                cogs_opt: Some(&cogs),
                dem_slots: None,
                bands: &style,
                alg_name: "slope",
                mask: &mask,
                poly_bbox,
                max_size: 32,
                width: Some(12),
                height: Some(12),
                resample: ResampleMode::Nearest,
                nodata: None,
                unscale: false,
                stats_opts: &stats_opts,
                ortho: &ortho,
            },
        )
        .await
        .expect("fast dem poly stats");
        assert!(fast_res["b1"]["count"].as_u64().unwrap_or(0) > 0);
        assert!(fast_res["b1"]["mean"].as_f64().unwrap_or(0.0) > 0.0);

        // 3. Fallback path (cogs_opt = None, explicit dem_slots)
        let fallback_res = eval_post_dem_polygon_stats_native(
            &ctx,
            &assets,
            &PostDemPolygonStatsParams {
                cogs_opt: None,
                dem_slots: Some(&[1]),
                bands: &style,
                alg_name: "slope",
                mask: &mask,
                poly_bbox,
                max_size: 32,
                width: Some(12),
                height: Some(12),
                resample: ResampleMode::Nearest,
                nodata: None,
                unscale: false,
                stats_opts: &stats_opts,
                ortho: &ortho,
            },
        )
        .await
        .expect("fallback dem poly stats");
        assert!(fallback_res["b1"]["count"].as_u64().unwrap_or(0) > 0);
    }

    #[tokio::test]
    async fn eval_post_expr_polygon_stats_native_empty_exact_and_explicit_dims() {
        let store = MemoryByteStore::new();
        let uri_a = "mem://stac_server_ops_expr_poly_a.tif";
        let uri_b = "mem://stac_server_ops_expr_poly_b.tif";
        let bbox = [0.0, 0.0, 1.0, 1.0];
        store.insert(uri_a, make_f32_cog(1, 16, 16, bbox, 4326, |_, _, _| 10.0));
        store.insert(uri_b, make_f32_cog(1, 16, 16, bbox, 4326, |_, _, _| 5.0));
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let cog_a = ctx.open_cog(uri_a).await.expect("open a");
        let cog_b = ctx.open_cog(uri_b).await.expect("open b");
        let assets = [
            NativeStacAsset::Cog(Arc::clone(&cog_a)),
            NativeStacAsset::Cog(Arc::clone(&cog_b)),
        ];
        let cogs = [cog_a, cog_b];
        let stats_opts = StatsOptions::default();
        let ortho = OrthoOptions::default();

        // 1. Empty polygon mask returns empty_expr_stats_map
        let empty_mask = PolygonMask::empty();
        let empty_res = eval_post_expr_polygon_stats_native(
            &ctx,
            &assets,
            vec![("b1 + b2".into(), ExprProgram::compile("b1 + b2").unwrap())],
            &PostExprPolygonStatsParams {
                cogs_opt: Some(&cogs),
                slots: None,
                mask: &empty_mask,
                poly_bbox: bbox,
                dst_crs: None,
                coord_crs: None,
                max_size: 32,
                width: None,
                height: None,
                resample: ResampleMode::Nearest,
                nodata: None,
                unscale: false,
                stats_opts: &stats_opts,
                ortho: &ortho,
            },
            |_| {},
        )
        .await
        .expect("empty expr poly");
        assert_eq!(empty_res["b1"]["count"].as_u64(), Some(0));

        // 2. Native-grid exact path (width=None, height=None, cogs_opt=Some)
        let (mask, poly_bbox) = rect_polygon(0.25, 0.25, 0.75, 0.75);
        let exact_res = eval_post_expr_polygon_stats_native(
            &ctx,
            &assets,
            vec![("b1 + b2".into(), ExprProgram::compile("b1 + b2").unwrap())],
            &PostExprPolygonStatsParams {
                cogs_opt: Some(&cogs),
                slots: None,
                mask: &mask,
                poly_bbox,
                dst_crs: None,
                coord_crs: None,
                max_size: 32,
                width: None,
                height: None,
                resample: ResampleMode::Nearest,
                nodata: None,
                unscale: false,
                stats_opts: &stats_opts,
                ortho: &ortho,
            },
            |_| {},
        )
        .await
        .expect("exact expr poly");
        assert!(exact_res["b1"]["count"].as_f64().unwrap_or(0.0) > 0.0);
        assert!((exact_res["b1"]["mean"].as_f64().unwrap() - 15.0).abs() < 1e-6);

        // 3. Explicit width/height fallback path with dst_crs = Geographic
        let grid_res = eval_post_expr_polygon_stats_native(
            &ctx,
            &assets,
            vec![("b1 - b2".into(), ExprProgram::compile("b1 - b2").unwrap())],
            &PostExprPolygonStatsParams {
                cogs_opt: Some(&cogs),
                slots: Some(&[1, 1]),
                mask: &mask,
                poly_bbox,
                dst_crs: Some(&CrsModel::Geographic),
                coord_crs: None,
                max_size: 32,
                width: Some(8),
                height: Some(8),
                resample: ResampleMode::Nearest,
                nodata: None,
                unscale: false,
                stats_opts: &stats_opts,
                ortho: &ortho,
            },
            |_| {},
        )
        .await
        .expect("explicit grid expr poly");
        assert!(grid_res["b1"]["count"].as_f64().unwrap_or(0.0) > 0.0);
        assert!((grid_res["b1"]["mean"].as_f64().unwrap() - 5.0).abs() < 1e-6);
    }

    #[tokio::test]
    async fn union_native_assets_bounds_and_compute_epochs_wgs84_bounds() {
        let store = MemoryByteStore::new();
        let uri_1 = "mem://stac_server_ops_bounds_1.tif";
        let uri_2 = "mem://stac_server_ops_bounds_2.tif";
        store.insert(uri_1, make_f32_cog(1, 8, 8, [0.0, 10.0, 2.0, 12.0], 4326, |_, _, _| 1.0));
        store.insert(uri_2, make_f32_cog(1, 8, 8, [1.0, 11.0, 4.0, 15.0], 4326, |_, _, _| 2.0));
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let a1 = NativeStacAsset::Cog(ctx.open_cog(uri_1).await.expect("open 1"));
        let a2 = NativeStacAsset::Cog(ctx.open_cog(uri_2).await.expect("open 2"));
        let ortho = OrthoOptions::default();

        // Empty slice fails
        let empty_assets: [NativeStacAsset<MemoryByteStore>; 0] = [];
        assert!(matches!(
            union_native_assets_bounds(&ctx, &empty_assets, &ortho),
            Err(TilerError::BadRequest(_))
        ));

        // Union of two assets
        let u = union_native_assets_bounds(&ctx, &[a1.clone(), a2.clone()], &ortho).expect("union");
        assert_eq!(u, [0.0, 10.0, 4.0, 15.0]);

        // compute_epochs_wgs84_bounds_native: empty items fails
        let empty_err = compute_epochs_wgs84_bounds_native(
            &ctx,
            &[],
            None,
            &[],
            &[],
            &[],
            None,
            &[],
            &ortho,
            |_, _| async { Ok(vec![]) },
        )
        .await
        .expect_err("empty items");
        assert!(matches!(empty_err, TilerError::BadRequest(_)));

        // Single item with top-level bbox does NOT invoke resolver
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_c = Arc::clone(&calls);
        let item_with_bbox = make_stac_item("single", Some([-5.0, 20.0, -4.0, 21.0]), &["red"]);
        let b_single = compute_epochs_wgs84_bounds_native(
            &ctx,
            &[item_with_bbox],
            None,
            &[],
            &[],
            &[],
            None,
            &[],
            &ortho,
            move |_, _| {
                let c = Arc::clone(&calls_c);
                async move {
                    c.fetch_add(1, Ordering::SeqCst);
                    Ok(vec![])
                }
            },
        )
        .await
        .expect("single bbox");
        assert_eq!(b_single, [-5.0, 20.0, -4.0, 21.0]);
        assert_eq!(calls.load(Ordering::SeqCst), 0);

        // Single item without bbox resolves lazily
        let item_no_bbox = make_stac_item("lazy", None, &["red"]);
        let a1_c = a1.clone();
        let b_lazy = compute_epochs_wgs84_bounds_native(
            &ctx,
            &[item_no_bbox],
            None,
            &[],
            &[],
            &[],
            None,
            &[],
            &ortho,
            move |_, names| {
                let asset = a1_c.clone();
                async move {
                    assert_eq!(names, vec!["red".to_string()]);
                    Ok(vec![asset])
                }
            },
        )
        .await
        .expect("lazy single");
        assert_eq!(b_lazy, [0.0, 10.0, 2.0, 12.0]);

        // Multi-epoch: Intersection vs Union, with epoch 2 falling back to pre_resolved
        let ep1 = make_stac_item("ep1", Some([0.0, 10.0, 2.0, 12.0]), &["red"]);
        let ep2 = make_stac_item("ep2", None, &["red"]);
        let pre_assets = [a1.clone(), a2.clone()];
        let slot_epochs = [1usize, 2usize];
        let refs = [1usize, 2usize];

        let inter = compute_epochs_wgs84_bounds_native(
            &ctx,
            &[Arc::clone(&ep1), Arc::clone(&ep2)],
            Some((&pre_assets, &slot_epochs, &refs, EpochFootprintMode::Intersection)),
            &[],
            &[],
            &[],
            None,
            &[],
            &ortho,
            |_, _| async { Ok(vec![]) },
        )
        .await
        .expect("multi-epoch intersection");
        assert_eq!(inter, [1.0, 11.0, 2.0, 12.0]);

        let uni = compute_epochs_wgs84_bounds_native(
            &ctx,
            &[ep1, ep2],
            Some((&pre_assets, &slot_epochs, &refs, EpochFootprintMode::Union)),
            &[],
            &[],
            &[],
            None,
            &[],
            &ortho,
            |_, _| async { Ok(vec![]) },
        )
        .await
        .expect("multi-epoch union");
        assert_eq!(uni, [0.0, 10.0, 4.0, 15.0]);
    }

    #[test]
    fn bounds_union_accumulator_and_expr_style_helpers() {
        let empty = BoundsUnionAccumulator::new();
        assert_eq!(empty.finish(), None);

        let mut acc = BoundsUnionAccumulator::new();
        acc.include([1.0, 2.0, 3.0, 4.0]);
        acc.include([-2.0, 3.0, 2.5, 8.0]);
        assert_eq!(acc.finish(), Some([-2.0, 2.0, 3.0, 8.0]));

        let mut non_finite = BoundsUnionAccumulator::new();
        non_finite.include([f64::INFINITY, 0.0, 1.0, 1.0]);
        assert_eq!(non_finite.finish(), None);

        assert_eq!(expr_band_key(0), "b1");
        assert_eq!(expr_band_key(2), "b3");

        let calls = AtomicUsize::new(0);
        let style_no_unscale = build_expr_stats_style(
            ExprProgram::compile("b1 + 1").expect("compile"),
            false,
            &|_| {
                calls.fetch_add(1, Ordering::SeqCst);
            },
        );
        assert!(matches!(style_no_unscale, RenderStyle::ExprVm { .. }));
        assert_eq!(calls.load(Ordering::SeqCst), 0);

        let style_unscale = build_expr_stats_style(
            ExprProgram::compile("b1 + 1").expect("compile"),
            true,
            &|_| {
                calls.fetch_add(1, Ordering::SeqCst);
            },
        );
        assert!(matches!(style_unscale, RenderStyle::ExprVm { .. }));
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn strict_vs_preview_bounds_union_error_and_partial_success() {
        let store = MemoryByteStore::new();
        let good_uri = "mem://stac_server_ops_bounds_good.tif";
        let bad_uri = "mem://stac_server_ops_bounds_bad_crs.tif";
        store.insert(good_uri, make_f32_cog(1, 8, 8, [2.0, 10.0, 5.0, 14.0], 4326, |_, _, _| 1.0));
        // Unsupported EPSG forces `wgs84_bounds_with_ortho` to return `Err`.
        store.insert(bad_uri, make_f32_cog(1, 8, 8, [0.0, 0.0, 1.0, 1.0], 65535, |_, _, _| 1.0));
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let good = NativeStacAsset::Cog(ctx.open_cog(good_uri).await.expect("open good"));
        let bad = NativeStacAsset::Cog(ctx.open_cog(bad_uri).await.expect("open bad"));
        let ortho = OrthoOptions::default();

        // Strict union propagates the first asset error.
        assert!(union_native_assets_bounds(&ctx, &[bad.clone(), good.clone()], &ortho).is_err());

        // Preview union skips individual asset errors and returns the union of remaining assets.
        assert_eq!(
            crate::stac::tile_helpers::union_assets_wgs84_bounds(&ctx, &[bad, good]),
            Some([2.0, 10.0, 5.0, 14.0])
        );
        let empty_assets: [NativeStacAsset<MemoryByteStore>; 0] = [];
        assert_eq!(
            crate::stac::tile_helpers::union_assets_wgs84_bounds(&ctx, &empty_assets),
            None
        );
    }
}
