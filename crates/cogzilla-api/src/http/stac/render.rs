//! Thin raster rendering handlers (`/map`, `/preview`, `/bbox`, `/feature`) for `/stac/*`,
//! backed by [`StacReader`](cogzilla_tiler::StacReader) (`DatasetReader`).

use super::StacRouteMode;
use super::helpers::{parse_dims_and_ext, resolve_bbox_dst_crs, resolve_feature_target};
use crate::engine::TileEngine;
use crate::http::array_resolve::{ArrayAsked, stac_array_product_in_its_type};
use crate::http::band_request::BboxDimsQuery;
use crate::http::format::{default_band_count, widest_sample_type};
use crate::http::geo::{bbox_to_wgs84, normalize_render_bbox, reproject_wgs84_bounds};
use crate::http::ogc::{
    FinalizeOutputSpec, OutputStyleSpec, PreparedRenderStyle, PreparedStyleSpec,
    effective_bbox_max_size, finalize_prepared_render_style,
};
use crate::http::parsing::{parse_bbox4, parse_pq_ext_format, resolve_input_bbox};
use crate::http::query::ParsedQuery;
use crate::http::request_helpers::read_feature_polygon_mask;
use crate::http::stac::helpers::{
    build_resolved_style_for_assets, check_epochs_intersect_wgs84, compute_epochs_wgs84_bounds,
    primary_query_dims_with_ortho, primary_resample, render_stac_with_plan,
    resolve_stac_epochs_for_render, target_grid_asset,
};
use crate::stac::StacRasterAsset;
use crate::stac::{StacItem, StacSource};
use crate::stats::PolygonMask;
use bytes::Bytes;
use cogzilla_tiler::GeoBox;
use cogzilla_tiler::ResampleMode;
use cogzilla_tiler::TilerError;
use cogzilla_tiler::stac::route_ops::{
    choose_stac_preview_plan, shared_grid_window_dims, shared_native_grid,
};
use cogzilla_tiler::stac::server_render::select_bbox_target_with_coord_crs;
use cogzilla_tiler::stac::tile_helpers::render_stac_raster_bbox_opt_with_ortho;
use hyper::Request;
use std::sync::Arc;

pub(super) struct StacRenderCtx<'a> {
    pub(super) engine: &'a TileEngine,
    pub(super) stac_source: &'a StacSource,
    pub(super) route_mode: StacRouteMode<'a>,
    pub(super) stac_array: Option<ArrayAsked>,
}

impl StacRenderCtx<'_> {
    #[inline]
    fn stac_has_typed_retype(&self) -> bool {
        matches!(self.stac_array, Some(ArrayAsked::Typed(..)))
    }
}

async fn prepare_render_style(
    engine: &TileEngine,
    pq: &mut ParsedQuery,
    assets: &[StacRasterAsset],
    slot_bands: Option<&[u16]>,
    ext: &str,
    auto_fmt: bool,
) -> Result<PreparedRenderStyle, TilerError> {
    let db = default_band_count(assets);
    let (raw_fmt, ct) = parse_pq_ext_format(ext, pq)?;
    let st = widest_sample_type(assets);
    let style = build_resolved_style_for_assets(
        engine,
        pq,
        assets,
        &OutputStyleSpec {
            slot_bands,
            default_bands: db,
            sample_type: st,
            fmt: raw_fmt,
            ct,
        },
    )
    .await?;
    let first_cog = target_grid_asset(assets, &style)
        .as_cog()
        .map(|c| c.as_ref());
    let all_cog = assets.iter().all(|a| matches!(a, StacRasterAsset::Cog(_)));
    finalize_prepared_render_style(
        pq,
        assets,
        style,
        &PreparedStyleSpec {
            raw_fmt,
            ct,
            auto_fmt,
            sample_type: st,
            primary_cog: first_cog,
            single_source: all_cog,
        },
    )
}

struct StacFinalizeSource<'a> {
    item: &'a Arc<StacItem>,
    names: Vec<String>,
    assets: &'a [StacRasterAsset],
    slot_bands: Option<&'a [u16]>,
    staged_sample_types: &'a [cogzilla_tiler::SampleType],
    selection_opts: &'a [(Option<String>, Option<Vec<u16>>)],
    rewritten_expr: Option<&'a str>,
    stac_array: Option<ArrayAsked>,
}

struct StacFinalizeTarget<'a> {
    render_bbox: [f64; 4],
    out_bbox: [f64; 4],
    dst_crs: &'a cogzilla_tiler::CrsModel,
    native_preview: bool,
    out_w: u32,
    out_h: u32,
    mask: Option<&'a PolygonMask>,
    resample: ResampleMode,
    ortho: &'a cogzilla_tiler::ortho::OrthoOptions,
    out_epsg: u16,
    stac_has_typed_retype: bool,
}

async fn render_and_finalize(
    engine: &TileEngine,
    src: StacFinalizeSource<'_>,
    target: &StacFinalizeTarget<'_>,
    style: &PreparedRenderStyle,
    pq: &ParsedQuery,
    geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>,
) -> Result<(Bytes, &'static str), TilerError> {
    let data = if !target.native_preview && target.mask.is_none() {
        let geobox = GeoBox::from_bbox(
            target.render_bbox,
            target.dst_crs.clone(),
            target.out_w,
            target.out_h,
        )?;
        let plan = style.to_render_plan(pq, target.resample, pq.nodata, target.ortho.clone());
        render_stac_with_plan(
            engine,
            src.item,
            src.names,
            src.assets,
            src.slot_bands.map(<[u16]>::to_vec),
            &geobox,
            &plan,
        )
        .await?
    } else {
        let mut eff_style = style.style.clone();
        if pq.unscale && !eff_style.needs_source_unscale(style.fmt) {
            crate::http::band_request::apply_unscale_cogs(
                &mut eff_style,
                src.assets,
                src.slot_bands,
            );
        }
        render_stac_raster_bbox_opt_with_ortho(
            &engine.tiler,
            src.assets,
            src.slot_bands,
            &cogzilla_tiler::bbox::BboxRenderRequest {
                bbox: target.render_bbox,
                dst_crs: target.dst_crs,
                native_preview: target.native_preview,
                width: target.out_w,
                height: target.out_h,
                poly_mask: target.mask,
                style: &eff_style,
                resample: target.resample,
                format: style.fmt,
                nodata_override: pq.nodata,
                custom_lut: style.custom_lut.as_ref(),
                color_formula: style.cf.as_ref(),
                return_mask: pq.return_mask,
                unscale: pq.unscale,
                ortho: target.ortho,
            },
        )
        .await?
    };
    let (product, ct) = style.finalize_output_product(
        pq,
        data,
        FinalizeOutputSpec {
            out_w: target.out_w,
            out_h: target.out_h,
            out_bbox: target.out_bbox,
            out_epsg: target.out_epsg,
            has_typed_retype: target.stac_has_typed_retype,
            set_geo_meta: true,
        },
        geo_meta,
    )?;
    let out = stac_array_product_in_its_type(
        src.stac_array,
        pq,
        src.assets,
        src.staged_sample_types,
        src.selection_opts,
        src.rewritten_expr,
        product,
    )?;
    Ok((out, ct))
}

pub(super) async fn handle_map(
    engine: &TileEngine,
    stac_source: &StacSource,
    route_mode: StacRouteMode<'_>,
    mut pq: ParsedQuery,
    stac_array: Option<ArrayAsked>,
    geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>,
    resolved_assets: &mut Option<Vec<String>>,
) -> Result<(Bytes, &'static str), TilerError> {
    let stac_has_typed_retype = matches!(stac_array, Some(ArrayAsked::Typed(..)));
    let ortho = pq.ortho_options();
    let r = resolve_stac_epochs_for_render(engine, stac_source, &mut pq, route_mode, true).await?;
    *resolved_assets = Some(r.names.clone());
    let (dst_crs, dst_epsg) = pq
        .dst_crs
        .clone()
        .or_else(|| pq.bounds_crs.clone())
        .unwrap_or((cogzilla_tiler::CrsModel::WGS84, 4326));
    let out_bbox = if let Some(raw_bbox) = pq.bbox_param {
        let raw_bbox = resolve_input_bbox(raw_bbox, pq.bbox_crs.as_ref().map(|(c, _)| c))?;
        let wb = bbox_to_wgs84(raw_bbox, pq.bbox_crs.as_ref().map(|(c, _)| c))?;
        check_epochs_intersect_wgs84(
            engine,
            &r.items,
            &r.assets,
            &r.slot_epochs,
            &r.referenced_epochs,
            r.footprint_mode,
            wb,
        )?;
        cogzilla_tiler::geo::map_output_bbox(
            raw_bbox,
            pq.bbox_crs.as_ref().map(|(c, _)| c),
            &dst_crs,
        )?
    } else {
        let wb = compute_epochs_wgs84_bounds(
            engine,
            &r.items,
            Some((
                &r.assets,
                &r.slot_epochs,
                &r.referenced_epochs,
                r.footprint_mode,
            )),
            &pq,
        )
        .await?;
        normalize_render_bbox(reproject_wgs84_bounds(wb, &dst_crs)?, &dst_crs)?
    };
    let ((out_w, out_h), ext) = (
        cogzilla_tiler::plan::dims::bbox_aspect_dims(
            out_bbox,
            pq.image_max_size(),
            pq.width,
            pq.height,
        ),
        pq.format_param.clone().unwrap_or_else(|| "png".into()),
    );
    let style = prepare_render_style(
        engine,
        &mut pq,
        &r.assets,
        r.slot_bands.as_deref(),
        &ext,
        false,
    )
    .await?;
    let resample = primary_resample(engine, &pq, &r.assets[0], dst_epsg);
    render_and_finalize(
        engine,
        StacFinalizeSource {
            item: &r.items[0],
            names: r.names,
            assets: &r.assets,
            slot_bands: r.slot_bands.as_deref(),
            staged_sample_types: &r.staged_sample_types,
            selection_opts: &r.selection_opts,
            rewritten_expr: r.rewritten_expr.as_deref(),
            stac_array,
        },
        &StacFinalizeTarget {
            render_bbox: out_bbox,
            out_bbox,
            dst_crs: &dst_crs,
            native_preview: false,
            out_w,
            out_h,
            mask: None,
            resample,
            ortho: &ortho,
            out_epsg: dst_epsg,
            stac_has_typed_retype,
        },
        &style,
        &pq,
        geo_meta,
    )
    .await
}

/// Pansharpening is anchored to the pan band even if another asset is finer.
fn grid_sources<'a>(
    assets: &'a [StacRasterAsset],
    style: &cogzilla_tiler::RenderStyle,
) -> &'a [StacRasterAsset] {
    if matches!(style, cogzilla_tiler::RenderStyle::Pansharpen { .. }) {
        std::slice::from_ref(target_grid_asset(assets, style))
    } else {
        assets
    }
}

fn stac_query_dims(
    engine: &TileEngine,
    assets: &[StacRasterAsset],
    query: &BboxDimsQuery<'_>,
) -> (u32, u32) {
    if assets.len() > 1
        && let Some(grid) = shared_native_grid(
            &engine.tiler,
            assets,
            crate::stac::EpochFootprintMode::Union,
            query.ortho,
        )
    {
        return shared_grid_window_dims(
            &grid,
            query.dst_crs,
            query.wgs_bbox,
            query.dst_bbox,
            query.max_dim,
            query.q_w,
            query.q_h,
        );
    }
    primary_query_dims_with_ortho(engine, &assets[0], query)
}

pub(super) async fn handle_preview(
    ctx: &StacRenderCtx<'_>,
    mut pq: ParsedQuery,
    explicit_dims: Option<(u32, u32)>,
    ext_opt: Option<&str>,
    geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>,
    resolved_assets: &mut Option<Vec<String>>,
) -> Result<(Bytes, &'static str), TilerError> {
    let engine = ctx.engine;
    let stac_source = ctx.stac_source;
    let route_mode = ctx.route_mode;
    let stac_has_typed_retype = ctx.stac_has_typed_retype();
    let (ortho, auto_fmt) = (
        pq.ortho_options(),
        explicit_dims.is_none()
            && crate::http::format::FormatRequest::is_auto_request(ext_opt, &pq),
    );
    let r = resolve_stac_epochs_for_render(engine, stac_source, &mut pq, route_mode, true).await?;
    *resolved_assets = Some(r.names.clone());
    let ext = ext_opt
        .or(pq.format_param.as_deref())
        .unwrap_or("png")
        .to_string();
    let style = prepare_render_style(
        engine,
        &mut pq,
        &r.assets,
        r.slot_bands.as_deref(),
        &ext,
        auto_fmt,
    )
    .await?;
    let sources = grid_sources(&r.assets, &style.style);
    let grid_asset = &sources[0];
    let bbox = if r.items.len() > 1 {
        compute_epochs_wgs84_bounds(
            engine,
            &r.items,
            Some((
                &r.assets,
                &r.slot_epochs,
                &r.referenced_epochs,
                r.footprint_mode,
            )),
            &pq,
        )
        .await?
    } else {
        grid_asset.wgs84_bounds_with_ortho(&engine.tiler, &ortho)?
    };
    let plan = choose_stac_preview_plan(
        &engine.tiler,
        sources,
        grid_asset,
        bbox,
        r.items.len() > 1,
        r.footprint_mode,
        pq.dst_crs.as_ref(),
        explicit_dims,
        pq.image_max_size(),
        pq.width,
        pq.height,
        style.ct,
        &ortho,
        |dst_crs, dst_bbox| {
            stac_query_dims(
                engine,
                sources,
                &BboxDimsQuery {
                    dst_crs,
                    wgs_bbox: bbox,
                    dst_bbox,
                    max_dim: pq.image_max_size(),
                    q_w: pq.width,
                    q_h: pq.height,
                    ortho: &ortho,
                },
            )
        },
    )?;
    let rs = if plan.use_primary_resample {
        primary_resample(engine, &pq, grid_asset, plan.out_epsg)
    } else {
        pq.resample
    };
    let eff_ortho = if plan.use_default_ortho {
        cogzilla_tiler::ortho::OrthoOptions::default()
    } else {
        ortho
    };
    render_and_finalize(
        engine,
        StacFinalizeSource {
            item: &r.items[0],
            names: r.names,
            assets: &r.assets,
            slot_bands: r.slot_bands.as_deref(),
            staged_sample_types: &r.staged_sample_types,
            selection_opts: &r.selection_opts,
            rewritten_expr: r.rewritten_expr.as_deref(),
            stac_array: ctx.stac_array.clone(),
        },
        &StacFinalizeTarget {
            render_bbox: plan.render_bbox,
            out_bbox: plan.out_bbox,
            dst_crs: &plan.dst_crs,
            native_preview: plan.native_preview,
            out_w: plan.out_w,
            out_h: plan.out_h,
            mask: None,
            resample: rs,
            ortho: &eff_ortho,
            out_epsg: plan.out_epsg,
            stac_has_typed_retype,
        },
        &style,
        &pq,
        geo_meta,
    )
    .await
}

pub(super) async fn handle_bbox(
    ctx: &StacRenderCtx<'_>,
    mut pq: ParsedQuery,
    bbox_seg: &str,
    dims_ext_opt: Option<&str>,
    geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>,
    resolved_assets: &mut Option<Vec<String>>,
) -> Result<(Bytes, &'static str), TilerError> {
    let engine = ctx.engine;
    let stac_source = ctx.stac_source;
    let route_mode = ctx.route_mode;
    let stac_has_typed_retype = ctx.stac_has_typed_retype();
    let Some((raw_bbox, bbox_ext)) = parse_bbox4(bbox_seg) else {
        return Err(TilerError::BadRequest("invalid bbox".into()));
    };
    let (ortho, bbox, (explicit_dims, ext_opt)) = (
        pq.ortho_options(),
        resolve_input_bbox(raw_bbox, pq.coord_crs.as_ref())?,
        parse_dims_and_ext(dims_ext_opt, bbox_ext)?,
    );
    let auto_fmt = explicit_dims.is_none()
        && crate::http::format::FormatRequest::is_auto_request(ext_opt, &pq);
    let r = resolve_stac_epochs_for_render(engine, stac_source, &mut pq, route_mode, true).await?;
    *resolved_assets = Some(r.names.clone());
    let wgs_bbox = bbox_to_wgs84(bbox, pq.coord_crs.as_ref())?;
    check_epochs_intersect_wgs84(
        engine,
        &r.items,
        &r.assets,
        &r.slot_epochs,
        &r.referenced_epochs,
        r.footprint_mode,
        wgs_bbox,
    )?;
    let ext = ext_opt
        .or(pq.format_param.as_deref())
        .unwrap_or("png")
        .to_string();
    let style = prepare_render_style(
        engine,
        &mut pq,
        &r.assets,
        r.slot_bands.as_deref(),
        &ext,
        auto_fmt,
    )
    .await?;
    let (dst_crs, out_bbox, epsg) = select_bbox_target_with_coord_crs(
        bbox,
        wgs_bbox,
        pq.coord_crs.as_ref(),
        resolve_bbox_dst_crs(&pq),
        pq.dst_crs.clone(),
        pq.coord_crs_epsg,
        pq.coord_crs_3857,
    )?;
    let sources = grid_sources(&r.assets, &style.style);
    let grid_asset = &sources[0];
    let (out_w, out_h) = explicit_dims.unwrap_or_else(|| {
        stac_query_dims(
            engine,
            sources,
            &BboxDimsQuery {
                dst_crs: &dst_crs,
                wgs_bbox,
                dst_bbox: out_bbox,
                max_dim: effective_bbox_max_size(&pq),
                q_w: pq.width,
                q_h: pq.height,
                ortho: &ortho,
            },
        )
    });
    render_and_finalize(
        engine,
        StacFinalizeSource {
            item: &r.items[0],
            names: r.names,
            assets: &r.assets,
            slot_bands: r.slot_bands.as_deref(),
            staged_sample_types: &r.staged_sample_types,
            selection_opts: &r.selection_opts,
            rewritten_expr: r.rewritten_expr.as_deref(),
            stac_array: ctx.stac_array.clone(),
        },
        &StacFinalizeTarget {
            render_bbox: out_bbox,
            out_bbox,
            dst_crs: &dst_crs,
            native_preview: false,
            out_w,
            out_h,
            mask: None,
            resample: primary_resample(engine, &pq, grid_asset, epsg),
            ortho: &ortho,
            out_epsg: epsg,
            stac_has_typed_retype,
        },
        &style,
        &pq,
        geo_meta,
    )
    .await
}

pub(super) async fn handle_feature<B>(
    ctx: &StacRenderCtx<'_>,
    mut pq: ParsedQuery,
    dims_ext_opt: Option<&str>,
    feat_ext_opt: Option<&str>,
    req: Request<B>,
    geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>,
    resolved_assets: &mut Option<Vec<String>>,
) -> Result<(Bytes, &'static str), TilerError>
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let engine = ctx.engine;
    let stac_source = ctx.stac_source;
    let route_mode = ctx.route_mode;
    let stac_has_typed_retype = ctx.stac_has_typed_retype();
    let (ortho, (explicit_dims, ext_opt)) = (
        pq.ortho_options(),
        parse_dims_and_ext(dims_ext_opt, feat_ext_opt)?,
    );
    let auto_fmt = explicit_dims.is_none()
        && crate::http::format::FormatRequest::is_auto_request(ext_opt, &pq);
    let (mask, bbox) = read_feature_polygon_mask(req.into_body(), pq.coord_crs.as_ref()).await?;
    let r = resolve_stac_epochs_for_render(engine, stac_source, &mut pq, route_mode, true).await?;
    *resolved_assets = Some(r.names.clone());
    check_epochs_intersect_wgs84(
        engine,
        &r.items,
        &r.assets,
        &r.slot_epochs,
        &r.referenced_epochs,
        r.footprint_mode,
        bbox,
    )?;
    let ext = ext_opt
        .or(pq.format_param.as_deref())
        .unwrap_or("png")
        .to_string();
    let style = prepare_render_style(
        engine,
        &mut pq,
        &r.assets,
        r.slot_bands.as_deref(),
        &ext,
        auto_fmt,
    )
    .await?;
    let sources = grid_sources(&r.assets, &style.style);
    let grid_asset = &sources[0];
    let (dst_crs, out_bbox, out_epsg) = resolve_feature_target(&pq, &mask)?;
    let (out_w, out_h) = explicit_dims.unwrap_or_else(|| {
        stac_query_dims(
            engine,
            sources,
            &BboxDimsQuery {
                dst_crs: &dst_crs,
                wgs_bbox: bbox,
                dst_bbox: out_bbox,
                max_dim: effective_bbox_max_size(&pq),
                q_w: pq.width,
                q_h: pq.height,
                ortho: &ortho,
            },
        )
    });
    render_and_finalize(
        engine,
        StacFinalizeSource {
            item: &r.items[0],
            names: r.names,
            assets: &r.assets,
            slot_bands: r.slot_bands.as_deref(),
            staged_sample_types: &r.staged_sample_types,
            selection_opts: &r.selection_opts,
            rewritten_expr: r.rewritten_expr.as_deref(),
            stac_array: ctx.stac_array.clone(),
        },
        &StacFinalizeTarget {
            render_bbox: out_bbox,
            out_bbox,
            dst_crs: &dst_crs,
            native_preview: false,
            out_w,
            out_h,
            mask: pq.shape_mask.then_some(&mask),
            resample: primary_resample(engine, &pq, grid_asset, out_epsg),
            ortho: &ortho,
            out_epsg,
            stac_has_typed_retype,
        },
        &style,
        &pq,
        geo_meta,
    )
    .await
}
