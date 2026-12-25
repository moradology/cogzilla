//! Async STAC operations (`JoinSet` fanout for point queries and per-asset stats,
//! expression & DEM/spatial algorithm statistics, and polygon zonal stats) over
//! [`TilerContext`] and [`NativeStacAsset`].

use std::sync::Arc;

use crate::ExprProgram;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::{ColormapName, OutputFormat, ResampleMode};
use cogzilla_proj::CrsModel;
use cogzilla_zonal::{PolygonMask, StatsOptions, compute_exact_grid_polygon_stats_in_crs};
use serde_json::{Map, Value, json};

use crate::band_stats::compute_f32_band_stats_with_context;
use crate::bbox::{render_bbox_stats_in_crs, render_native_preview_stats_style};
use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::error::TilerError;
use crate::geo::tile_box_intersects_cog;
use crate::ortho::{OrthoOptions, resolve_cog_rpc, tile_box_intersects_rpc};
use crate::plan::RenderStyle;
use crate::point_batch::{PointBands, cog_band_descriptions_for_names, sample_single_cog_point};
use crate::stac::item::EpochFootprintMode;
use crate::stac::multi_asset::{le_bytes_to_f32_vec, render_mixed_raster_bbox_with_ortho};
use crate::stac::native_assets::NativeStacAsset;
use crate::stac::server_helpers::{
    combine_all_bounds, empty_alg_stats_map, empty_expr_stats_map, raw_f32_planes_to_stats_map,
    resolve_query_dims,
};
use crate::statistics::{
    compute_statistics_with_options, compute_statistics_with_options_and_ortho,
    expression_grid_mask, mask_grid_values,
};
#[cfg(feature = "zarr")]
use crate::zarr::{
    compute_zarr_asset_stats_json, compute_zarr_polygon_stats, query_zarr_point_value,
    zarr_asset_covers_bbox,
};
use crate::zonal_ext::native::compute_native_exact_multi_cog_expr_stats;

pub(crate) use crate::band_stats::is_single_band_fast_stats;

/// Query `bands` of a COG at a single WGS84 point, returning `{coordinates, values, band_names, band_descriptions}`.
#[allow(clippy::too_many_arguments)]
pub async fn query_cog_point_json<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    cog: &OpenedCog,
    lon: f64,
    lat: f64,
    bands: PointBands,
    unscale: bool,
    nodata_override: Option<f64>,
    ortho: &OrthoOptions,
) -> Result<Value, TilerError> {
    let sampled =
        sample_single_cog_point(ctx, cog, (lon, lat), bands, unscale, nodata_override, ortho)
            .await?;
    Ok(json!({
        "coordinates": [lon, lat],
        "values": sampled.json_values(),
        "band_names": sampled.band_names,
        "band_descriptions": cog_band_descriptions_for_names(cog, &sampled.band_names),
    }))
}

/// Concurrent point query fanout across format-polymorphic STAC assets.
///
/// Each result holds every source band, alpha included, so band numbers index it directly.
#[allow(clippy::too_many_arguments)]
pub async fn fanout_stac_point_queries<S: CogBlockStore>(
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
    let counts: Vec<_> = assets
        .iter()
        .map(|a| usize::from(a.default_bands().source_count()))
        .collect();
    let descriptions: Vec<Vec<String>> = assets
        .iter()
        .zip(&counts)
        .map(|(asset, &count)| {
            let names: Vec<String> = (1..=count).map(|b| format!("b{b}")).collect();
            match asset {
                NativeStacAsset::Cog(cog) => cog_band_descriptions_for_names(cog, &names),
                _ => names,
            }
        })
        .collect();
    let mut set = tokio::task::JoinSet::new();
    for (idx, asset) in assets.into_iter().enumerate() {
        let ctx_c = Arc::clone(ctx);
        let ortho_i = ortho.clone();
        set.spawn(async move {
            let res = match asset {
                NativeStacAsset::Cog(cog) => {
                    query_cog_point_json(
                        &ctx_c,
                        &cog,
                        lon,
                        lat,
                        PointBands::Source,
                        unscale,
                        nodata,
                        &ortho_i,
                    )
                    .await
                }
                #[cfg(feature = "zarr")]
                NativeStacAsset::Zarr(zarr) => {
                    query_zarr_point_value(&zarr, lon, lat, x, y, unscale, nodata)
                        .await
                        .map(|pt| json!({ "coordinates": pt.coordinates, "values": pt.json_values(), "band_names": pt.band_names }))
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
    while let Some(res) = set.join_next().await {
        let (idx, pt_res) = res.map_err(|e| TilerError::BadRequest(format!("join error: {e}")))?;
        match pt_res {
            Ok(pt) => ordered[idx] = Some(pt),
            Err(TilerError::NotFound(_) | TilerError::OutOfBounds(_))
                if tolerate_not_found != Some(EpochFootprintMode::Intersection) => {}
            Err(e) => return Err(e),
        }
    }
    if !ordered.is_empty() && ordered.iter().all(Option::is_none) {
        return Err(TilerError::OutOfBounds(
            "Point is outside all STAC asset bounds".into(),
        ));
    }
    if tolerate_not_found.is_none() {
        for ((entry, count), descriptions) in ordered.iter_mut().zip(counts).zip(descriptions) {
            entry.get_or_insert_with(|| {
                let names: Vec<_> = (1..=count).map(|b| format!("b{b}")).collect();
                json!({
                    "coordinates": [lon, lat],
                    "values": vec![Value::Null; count],
                    "band_names": names,
                    "band_descriptions": descriptions,
                })
            });
        }
    }
    Ok(ordered)
}

// Reconstructing a GeoBox from its bounds can round the far edge by an ulp.
fn same_footprint(a: [f64; 4], b: [f64; 4]) -> bool {
    a.into_iter()
        .zip(b)
        .all(|(x, y)| (x - y).abs() <= 2. * f64::EPSILON * x.abs().max(y.abs()).max(1.))
}

/// Concurrent per-asset statistics fanout across COG and Zarr STAC assets.
#[allow(clippy::too_many_arguments)]
pub async fn fanout_per_asset_stats_native<S: CogBlockStore>(
    ctx: &Arc<TilerContext<S>>,
    assets: Vec<NativeStacAsset<S>>,
    grid: Option<&cogzilla_tms::GeoBox>,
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
        let grid = grid.cloned();
        // Explicit query dimensions are capped. Leave them unset for native-size
        // statistics beyond that cap so matching sources keep their native reads.
        let oversized = grid
            .as_ref()
            .is_some_and(|g| g.width.max(g.height) > crate::reader::MAX_GEOTIFF_RENDER_DIM);
        if let Some(grid) = &grid
            && !oversized
        {
            opts_c.width = Some(grid.width);
            opts_c.height = Some(grid.height);
        }
        if let Some(expr_str) = entry_opts[idx].0.as_deref() {
            let prog = ExprProgram::compile(expr_str).map_err(TilerError::BadRequest)?;
            if reject_spatial_own_expr && prog.halo_pixels() > 0 {
                return Err(TilerError::BadRequest(format!(
                    "spatial operator '{}' requires a 2D raster neighborhood and is not supported on statistics routes",
                    prog.first_spatial_op_name().unwrap_or("focal")
                )));
            }
            opts_c.expressions = Some(vec![(expr_str.to_string(), prog.into_program())]);
        } else if let Some(sel) = entry_opts[idx].1.as_deref() {
            opts_c.bidx = Some(sel.to_vec());
        }
        set.spawn(async move {
            let (nb, st) = match asset {
                NativeStacAsset::Cog(cog) => {
                    let full = cog.index.full_res();
                    let nb = full.samples_per_pixel as usize;
                    // Equal footprints only need shared dimensions. A shifted asset
                    // must be sampled in place, not stretched across the union.
                    let st = if let Some(grid) = &grid
                        && (grid.crs != ctx_c.get_or_build_crs(&cog)?
                            || !same_footprint(
                                grid.bounds(),
                                crate::geo::cog_native_epsg_and_bounds(&cog).1,
                            )
                            || (oversized
                                && (full.width, full.height) != (grid.width, grid.height)))
                    {
                        crate::statistics::compute_cog_grid_statistics(
                            &ctx_c, &cog, grid, unscale, nodata, &opts_c,
                        )
                        .await?
                    } else if let Some(ref o) = ortho_i {
                        compute_statistics_with_options_and_ortho(
                            &ctx_c,
                            &cog,
                            max_size,
                            mask_c.as_deref(),
                            unscale,
                            None,
                            &opts_c,
                            o,
                        )
                        .await?
                    } else {
                        compute_statistics_with_options(
                            &ctx_c,
                            &cog,
                            max_size,
                            mask_c.as_deref(),
                            unscale,
                            None,
                            &opts_c,
                        )
                        .await?
                    };
                    (nb, st)
                }
                #[cfg(feature = "zarr")]
                NativeStacAsset::Zarr(zarr) => {
                    let st = if let Some(grid) = grid {
                        crate::zarr::compute_zarr_grid_stats(
                            ctx_c.gpu.as_deref(),
                            &zarr,
                            Some(&grid),
                            unscale,
                            nodata,
                            &opts_c,
                        )
                        .await?
                    } else if let Some(ref m) = mask_c {
                        compute_zarr_polygon_stats(
                            ctx_c.gpu.as_deref(),
                            Some(&ctx_c.stats),
                            &zarr,
                            m,
                            area_weighted,
                            unscale,
                            nodata,
                            &opts_c,
                        )
                        .await?
                    } else {
                        compute_zarr_asset_stats_json(
                            ctx_c.gpu.as_deref(),
                            Some(&ctx_c.stats),
                            &zarr,
                            max_size,
                            unscale,
                            nodata,
                            &opts_c,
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
        let (idx, nb, st) =
            res.map_err(|e| TilerError::BadRequest(format!("join error: {e}")))??;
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
    let StacTileCheck {
        dst_crs,
        tile_bbox,
        ortho,
    } = *check;
    match asset {
        NativeStacAsset::Cog(cog) => {
            let full = cog.index.full_res();
            if let Some(resolved) = resolve_cog_rpc(cog, ortho)? {
                return Ok(tile_box_intersects_rpc(
                    &resolved.model,
                    full.width,
                    full.height,
                    ortho.dem_url.is_none().then_some(resolved.base_height),
                    dst_crs,
                    tile_bbox,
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
    for (idx, asset) in assets.iter().enumerate() {
        if asset_intersects_tile_native(ctx, asset, check)? {
            if footprint_mode == EpochFootprintMode::Union {
                return Ok(true);
            }
            let ep = slot_epochs.get(idx).copied().unwrap_or(1);
            if let Some(pos) = referenced_epochs.iter().position(|&e| e == ep) {
                epoch_hit[pos] = true;
            }
        }
    }
    Ok(match footprint_mode {
        EpochFootprintMode::Intersection => !epoch_hit.is_empty() && epoch_hit.iter().all(|&h| h),
        EpochFootprintMode::Union => false,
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
        dst_crs,
        native_preview,
        poly_mask,
        resample,
        nodata_override,
        return_mask: true,
        unscale,
        ortho,
        ..crate::bbox::BboxRenderRequest::new(bbox, dims.0, dims.1, style, OutputFormat::RawF32)
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn eval_spatial_alg_stats_core<S: CogBlockStore>(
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
            render_bbox_stats_in_crs(ctx, cogs, &stats_req, req.dst_crs).await?
        };
        return Ok(json!({ "b1": stat }));
    }
    let raw = if req.native_preview {
        crate::stac::tile_helpers::render_stac_raster_bbox_opt_with_ortho(
            ctx, assets, dem_slots, req,
        )
        .await?
    } else {
        render_mixed_raster_bbox_with_ortho(ctx, assets, req, dem_slots).await?
    };
    Ok(raw_f32_planes_to_stats_map(
        ctx,
        &raw,
        (req.width as usize) * (req.height as usize),
        alg_name,
        stats_opts,
    ))
}

/// Evaluate compiled expressions over a bbox for `GET /stac/statistics` (single- or multi-epoch).
#[allow(clippy::too_many_arguments)]
pub async fn eval_compiled_expr_stats_native<S: CogBlockStore>(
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
    let cogs_fast: Option<Vec<Arc<OpenedCog>>> =
        (native_preview && all_cog && slot_bands.is_none())
            .then(|| assets.iter().filter_map(|a| a.as_cog().cloned()).collect());
    let default_ortho = OrthoOptions::default();
    let render = async |style: &RenderStyle| {
        let req = raw_f32_stats_render_req(
            bbox,
            eval_crs,
            native_preview,
            (out_w, out_h),
            None,
            style,
            resample,
            nodata,
            unscale,
            &default_ortho,
        );
        if let Some(cogs) = &cogs_fast {
            crate::bbox::render_bbox_with_request(ctx, cogs, &req).await
        } else {
            render_mixed_raster_bbox_with_ortho(ctx, assets, &req, slot_bands).await
        }
    };
    let n = out_w as usize * out_h as usize;
    let valid = expression_grid_mask(&compiled, n, async |style| render(&style).await).await?;
    let mut map = Map::new();
    for (idx, (desc, prog)) in compiled.into_iter().enumerate() {
        let bands = build_expr_stats_style(prog, unscale, &apply_unscale);
        let stat = if let Some(cogs) = &cogs_fast
            && valid.is_none()
        {
            let req = raw_f32_stats_render_req(
                bbox,
                eval_crs,
                native_preview,
                (out_w, out_h),
                None,
                &bands,
                resample,
                nodata,
                unscale,
                &default_ortho,
            );
            let stats_req = bbox_stats_req_from_render(&req, &desc, stats_opts);
            render_native_preview_stats_style(ctx, cogs, &stats_req).await?
        } else {
            let mut pixels = le_bytes_to_f32_vec(&render(&bands).await?, n);
            mask_grid_values(&mut pixels, valid.as_deref());
            compute_f32_band_stats_with_context(ctx, &pixels, &desc, stats_opts)
        };
        map.insert(expr_band_key(idx), stat);
    }
    Ok(Value::Object(map))
}

/// Parameters shared by the `POST /stac/statistics` polygon evaluators.
#[derive(Debug, Clone, Copy)]
pub struct PostPolygonStatsParams<'a> {
    /// Optional all-COG slice for the native-grid fast paths.
    pub cogs_opt: Option<&'a [Arc<OpenedCog>]>,
    /// Optional per-slot 1-based band indices.
    pub slots: Option<&'a [u16]>,
    /// Target polygon mask.
    pub mask: &'a Arc<PolygonMask>,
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

#[allow(clippy::too_many_arguments)]
fn stats_grid_dims<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    assets: &[NativeStacAsset<S>],
    ortho: &OrthoOptions,
    wgs: [f64; 4],
    bbox: [f64; 4],
    max_size: u32,
    width: Option<u32>,
    height: Option<u32>,
) -> Result<(u32, u32), TilerError> {
    if crate::MaxSize::from_raw(max_size) == crate::MaxSize::Native
        && let Some(first) = assets.first()
    {
        let (_, w, h, source, _, _) = first.crs_and_bounds_with_ortho(ctx, ortho)?;
        let (nw, nh) = crate::plan::dims::native_window_dims(wgs, source, w, h);
        return Ok(resolve_query_dims(nw, nh, width, height));
    }
    Ok(crate::plan::dims::bbox_aspect_dims(
        bbox, max_size, width, height,
    ))
}

/// Evaluate the DEM/spatial algorithm `alg_name`, rendered by `bands`, over a polygon mask for
/// `POST /stac/statistics`. The grid CRS is `params.stats_opts.dst_crs`.
pub async fn eval_post_dem_polygon_stats_native<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    assets: &[NativeStacAsset<S>],
    bands: &RenderStyle,
    alg_name: &str,
    params: &PostPolygonStatsParams<'_>,
) -> Result<Value, TilerError> {
    let PostPolygonStatsParams {
        cogs_opt,
        slots,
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
        ..
    } = *params;
    if mask.is_empty() {
        return Ok(empty_alg_stats_map(alg_name, stats_opts));
    }
    let wgs84 = CrsModel::WGS84;
    let dst = stats_opts.dst_crs.as_ref().unwrap_or(&wgs84);
    let bbox = crate::statistics::polygon_grid_bbox(mask, poly_bbox, dst)?;
    let dims = stats_grid_dims(ctx, assets, ortho, poly_bbox, bbox, max_size, width, height)?;
    let req = raw_f32_stats_render_req(
        bbox,
        dst,
        false,
        dims,
        Some(mask),
        bands,
        resample,
        nodata,
        unscale,
        ortho,
    );
    eval_spatial_alg_stats_core(ctx, assets, cogs_opt, slots, alg_name, stats_opts, &req).await
}

/// Evaluate compiled expressions over a polygon mask for `POST /stac/statistics`.
pub async fn eval_post_expr_polygon_stats_native<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    assets: &[NativeStacAsset<S>],
    compiled: Vec<(String, ExprProgram)>,
    params: &PostPolygonStatsParams<'_>,
    apply_unscale: impl Fn(&mut RenderStyle),
) -> Result<Value, TilerError> {
    let PostPolygonStatsParams {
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
    if dst_crs.is_none()
        && width.is_none()
        && height.is_none()
        && !ortho.is_explicitly_requested()
        && let Some(cogs) = cogs_opt
        && cogs.iter().all(|c| c.index.has_geo_transform())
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
        && *cc != CrsModel::WGS84
    {
        cc.clone()
    } else if let Some(first) = assets.first()
        && let Ok((c, _, _, _, epsg_opt, _)) = first.crs_and_bounds_with_ortho(ctx, ortho)
        && epsg_opt.is_some()
        && !matches!(c, CrsModel::WGS84)
    {
        c
    } else {
        CrsModel::WGS84
    };
    let mut eval_bbox = crate::statistics::polygon_grid_bbox(mask, poly_bbox, &eval_crs)?;
    if eval_bbox[2] <= eval_bbox[0] || eval_bbox[3] <= eval_bbox[1] {
        let (px_dx, px_dy) = if matches!(eval_crs, CrsModel::WGS84) {
            if let Some(first) = assets.first()
                && let Ok((_, fw, fh, b, _, _)) = first.crs_and_bounds_with_ortho(ctx, ortho)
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
    let (out_w, out_h) = stats_grid_dims(
        ctx, assets, ortho, poly_bbox, eval_bbox, max_size, width, height,
    )?;
    let render = async |style: &RenderStyle| {
        let req = raw_f32_stats_render_req(
            eval_bbox,
            &eval_crs,
            false,
            (out_w, out_h),
            None,
            style,
            resample,
            nodata,
            unscale,
            ortho,
        );
        render_mixed_raster_bbox_with_ortho(ctx, assets, &req, slots).await
    };
    let n = out_w as usize * out_h as usize;
    let valid = expression_grid_mask(&compiled, n, async |style| render(&style).await).await?;
    let mut rendered = Vec::with_capacity(compiled.len());
    for (idx, (desc, prog)) in compiled.into_iter().enumerate() {
        let bands = build_expr_stats_style(prog, unscale, &apply_unscale);
        let mut pixels = le_bytes_to_f32_vec(&render(&bands).await?, n);
        mask_grid_values(&mut pixels, valid.as_deref());
        rendered.push((expr_band_key(idx), desc, pixels));
    }
    let plane_refs: Vec<(&str, &str, &[f32])> = rendered
        .iter()
        .map(|(k, d, p)| (k.as_str(), d.as_str(), p.as_slice()))
        .collect();
    Ok(compute_exact_grid_polygon_stats_in_crs(
        &plane_refs,
        eval_bbox,
        &eval_crs,
        out_w as usize,
        out_h as usize,
        mask,
        stats_opts,
    )?)
}

/// Compute union WGS84 bounds across a slice of [`NativeStacAsset`]s.
pub async fn union_native_assets_bounds<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    assets: &[NativeStacAsset<S>],
    ortho: &OrthoOptions,
) -> Result<[f64; 4], TilerError> {
    let mut all = Vec::with_capacity(assets.len());
    for asset in assets {
        all.push(asset.wgs84_bounds_with_ortho(ctx, ortho).await?);
    }
    combine_all_bounds(all, EpochFootprintMode::Union)
        .ok_or_else(|| TilerError::BadRequest("STAC item has no valid bounds".into()))
}

/// Footprint of a STAC request from the WGS84 bounds already computed for each of its slots:
/// the union within an epoch, then epochs combined by `mode`.
pub fn combine_slot_wgs84_bounds(
    n_items: usize,
    slot_bounds: &[[f64; 4]],
    slot_epochs: &[usize],
    referenced_epochs: &[usize],
    mode: EpochFootprintMode,
) -> Result<[f64; 4], TilerError> {
    let union = |boxes: Vec<[f64; 4]>| {
        combine_all_bounds(boxes, EpochFootprintMode::Union)
            .ok_or_else(|| TilerError::BadRequest("STAC item has no valid bounds".into()))
    };
    if n_items <= 1 {
        return union(slot_bounds.to_vec());
    }
    let per_epoch = referenced_epochs
        .iter()
        .map(|epoch| {
            let slots = slot_bounds.iter().zip(slot_epochs);
            union(
                slots
                    .filter(|(_, e)| *e == epoch)
                    .map(|(b, _)| *b)
                    .collect(),
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    crate::stac::server_helpers::combine_epoch_bboxes(&per_epoch, mode)
}

/// Pre-resolved epoch assets and slot-to-epoch mapping for [`compute_epochs_wgs84_bounds_native`].
pub type PreResolvedEpochAssets<'a, S> = (
    &'a [NativeStacAsset<S>],
    &'a [usize],
    &'a [usize],
    EpochFootprintMode,
);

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
            return union_native_assets_bounds(ctx, a, ortho).await;
        }
        let names: Vec<String> = if requested_assets.is_empty() && expr_raw.is_none() {
            item.assets.keys().take(16).cloned().collect()
        } else {
            crate::stac::select_stac_asset_names(item, requested_assets, expr_raw)?
        };
        let resolved = resolve_item_assets(Arc::clone(item), names).await?;
        return union_native_assets_bounds(ctx, &resolved, ortho).await;
    }

    // `selections` keeps the planned asset names, so that unselected assets are never opened.
    let mut selections = Vec::new();
    let (mode, referenced_epochs) = if let Some((_, _, refs, mode)) = pre_resolved {
        (mode, refs.to_vec())
    } else if !requested_assets.is_empty() || expr_raw.is_some() {
        let plan = crate::stac::plan_multi_epoch_stac(
            items,
            asset_specs,
            asset_bidx_by_name,
            expr_raw,
            top_bidx,
        )?;
        selections = plan.selections;
        (plan.footprint_mode, plan.referenced_epochs)
    } else {
        (
            EpochFootprintMode::Intersection,
            (1..=items.len()).collect(),
        )
    };

    let mut per_epoch = Vec::with_capacity(referenced_epochs.len());
    for epoch in referenced_epochs {
        let item = &items[epoch - 1];
        if let Some(b) = item.bbox.filter(|_| !ortho.is_explicitly_requested()) {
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
            let mut names: Vec<String> = Vec::new();
            for selection in selections.iter().filter(|s| s.epoch_1based == epoch) {
                if !names.contains(&selection.asset_name) {
                    names.push(selection.asset_name.clone());
                }
            }
            if requested_assets.is_empty() && expr_raw.is_none() {
                names = item.assets.keys().take(16).cloned().collect();
            }
            ep_assets = resolve_item_assets(Arc::clone(item), names).await?;
        }
        per_epoch.push(
            union_native_assets_bounds(ctx, &ep_assets, ortho)
                .await
                .map_err(|_| {
                    TilerError::BadRequest(format!("STAC epoch t{epoch} has no valid bounds"))
                })?,
        );
    }
    crate::stac::server_helpers::combine_epoch_bboxes(&per_epoch, mode)
}

#[cfg(test)]
mod tests;
