//! Thin raster rendering handlers (`/map`, `/preview`, `/bbox`, `/feature`) for `/stac/*`,
//! backed by [`StacReader`](cogzilla_tiler::StacReader) (`DatasetReader`).

use crate::http::stac::helpers::{build_resolved_style_for_assets, check_epochs_intersect_wgs84, compute_epochs_wgs84_bounds, primary_query_dims_with_ortho, primary_resample, render_stac_with_plan, resolve_stac_epochs_for_render, target_grid_asset};
use crate::stac::StacRasterAsset;
use cogzilla_tiler::RenderPlan;
use bytes::Bytes;
use cogzilla_kernel::{ColorFormula, OutputFormat, ResampleMode};
use cogzilla_tiler::{RenderStyle, TilerOutputFormat};
use crate::engine::{EngineError, TileEngine};
use crate::http::array_resolve::{finalize_image_output, geotiff_stage_options};
use crate::http::band_request::{apply_unscale_cogs, aspect_preserving_dims};
use crate::http::format::{render_output_format, widest_sample_type};
use crate::http::geo::{bbox_to_wgs84, normalize_render_bbox, reproject_wgs84_bounds};
use crate::http::ogc::effective_bbox_max_size;
use crate::http::parsing::{parse_bbox4, parse_ext_format, resolve_input_bbox, resolve_query_dims};
use crate::http::query::ParsedQuery;
use crate::http::request_helpers::{read_limited_body, resolve_custom_lut_opt};
use crate::http::stac_helpers::{parse_dims_and_ext, resolve_bbox_dst_crs};
use crate::stac::{StacItem, StacSource};
use crate::stats::PolygonMask;
use hyper::Request;
use std::sync::Arc;
use cogzilla_tiler::stac::route_ops::choose_stac_preview_plan;
use cogzilla_tiler::stac::server_render::select_bbox_target;
use cogzilla_tiler::stac::tile_helpers::render_stac_raster_bbox_opt_with_ortho;
use cogzilla_tms::GeoBox;


struct PreparedStacStyle {
    style: RenderStyle,
    fmt: OutputFormat,
    ct: &'static str,
    custom_lut: Option<cogzilla_kernel::CustomColormap>,
    cf: Option<ColorFormula>,
}

async fn prepare_render_style(
    engine: &TileEngine, pq: &mut ParsedQuery, assets: &[StacRasterAsset], slot_bands: Option<&[u16]>, ext: &str, auto_fmt: bool,
) -> Result<PreparedStacStyle, EngineError> {
    let db = if assets.len() > 1 { assets.len() as u16 } else { assets[0].band_count() };
    let (fmt, ct) = parse_ext_format(ext, pq.webp_quality, pq.jpeg_quality)?;
    let st = widest_sample_type(assets);
    let mut style = build_resolved_style_for_assets(engine, pq, assets, slot_bands, db, st, fmt, ct).await?;
    let first_cog = target_grid_asset(assets, &style).as_cog().map(|c| c.as_ref());
    let fmt = if auto_fmt { OutputFormat::RawRgba } else { render_output_format(fmt, ct, pq, first_cog, &style, st, slot_bands.is_none()) };
    if pq.unscale { apply_unscale_cogs(&mut style, assets, slot_bands); }
    let (custom_lut, cf) = (resolve_custom_lut_opt(pq, first_cog, &style)?, pq.parse_color_formula()?);
    Ok(PreparedStacStyle { style, fmt, ct, custom_lut, cf })
}

#[allow(clippy::too_many_arguments)]
async fn render_and_finalize(
    engine: &TileEngine, item: &Arc<StacItem>, names: Vec<String>, assets: &[StacRasterAsset],
    slot_bands: Option<&[u16]>, render_bbox: [f64; 4], out_bbox: [f64; 4],
    dst_crs: &cogzilla_proj::CrsModel, native_preview: bool, out_w: u32, out_h: u32,
    mask: Option<&PolygonMask>, resample: ResampleMode, style: &PreparedStacStyle,
    pq: &ParsedQuery, ortho: &cogzilla_tiler::ortho::OrthoOptions, auto_fmt: bool, out_epsg: u16,
    stac_has_typed_retype: bool, geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>,
) -> Result<(Bytes, &'static str), EngineError> {
    let data = if !native_preview && mask.is_none() {
        let geobox = GeoBox::from_bbox(render_bbox, dst_crs.clone(), out_w, out_h)?;
        let plan = RenderPlan {
            style: style.style.clone(),
            format: TilerOutputFormat::Raster(style.fmt),
            resample,
            unscale: pq.unscale,
            nodata_override: pq.nodata.map(|v| v as f32),
            return_mask: pq.return_mask,
            buffer_px: 0,
            custom_colormap: style.custom_lut.clone(),
            color_formula: style.cf.clone(),
            ortho: ortho.clone(),
        };
        render_stac_with_plan(engine, item, names, assets, slot_bands.map(<[u16]>::to_vec), &geobox, &plan).await?
    } else {
        render_stac_raster_bbox_opt_with_ortho(
            &engine.tiler, assets, slot_bands, render_bbox, dst_crs, native_preview, out_w, out_h, mask,
            &style.style, resample, style.fmt, pq.nodata.map(|v| v as f32), style.custom_lut.as_ref(), style.cf.as_ref(),
            pq.return_mask, pq.unscale, ortho,
        ).await?
    };
    let (data, ct) = finalize_image_output(
        data, style.ct, style.fmt, auto_fmt, out_w, out_h, out_bbox, out_epsg,
        pq.jpeg_quality, pq.return_mask, geotiff_stage_options(pq, style.fmt, style.ct, stac_has_typed_retype),
    );
    *geo_meta = Some((out_bbox, Some(out_epsg), false));
    Ok((data, ct))
}

pub(super) async fn handle_map(
    engine: &TileEngine, stac_source: &StacSource, stac_prefix: &str, mut pq: ParsedQuery,
    stac_has_typed_retype: bool, geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>,
) -> Result<(Bytes, &'static str), EngineError> {
    let ortho = pq.ortho_options();
    let r = resolve_stac_epochs_for_render(engine, stac_source, &mut pq, stac_prefix, true).await?;
    let (dst_crs, dst_epsg) = pq.dst_crs.clone().or_else(|| pq.bounds_crs.clone()).unwrap_or((cogzilla_proj::CrsModel::Geographic, 4326));
    let out_bbox = if let Some(raw_bbox) = pq.bbox_param {
        let raw_bbox = resolve_input_bbox(raw_bbox, pq.bbox_crs.as_ref().map(|(c, _)| c))?;
        let wb = bbox_to_wgs84(raw_bbox, pq.bbox_crs.as_ref().map(|(c, _)| c))?;
        check_epochs_intersect_wgs84(engine, &r.items, &r.assets, &r.slot_epochs, &r.referenced_epochs, r.footprint_mode, wb)?;
        let target = if pq.bbox_crs.as_ref().map(|(_, e)| *e) == Some(dst_epsg) || (pq.bbox_crs.is_none() && dst_epsg == 4326) { raw_bbox } else { reproject_wgs84_bounds(wb, &dst_crs)? };
        normalize_render_bbox(target, &dst_crs)?
    } else {
        let wb = compute_epochs_wgs84_bounds(engine, &r.items, Some((&r.assets, &r.slot_epochs, &r.referenced_epochs, r.footprint_mode)), &pq).await?;
        normalize_render_bbox(reproject_wgs84_bounds(wb, &dst_crs)?, &dst_crs)?
    };
    let (def_w, def_h) = aspect_preserving_dims(out_bbox, pq.max_size);
    let ((out_w, out_h), ext) = (resolve_query_dims(def_w, def_h, pq.width, pq.height), pq.format_param.clone().unwrap_or_else(|| "png".into()));
    let style = prepare_render_style(engine, &mut pq, &r.assets, r.slot_bands.as_deref(), &ext, false).await?;
    let resample = primary_resample(engine, &pq, &r.assets[0], dst_epsg);
    render_and_finalize(engine, &r.items[0], r.names, &r.assets, r.slot_bands.as_deref(), out_bbox, out_bbox, &dst_crs, false, out_w, out_h, None, resample, &style, &pq, &ortho, false, dst_epsg, stac_has_typed_retype, geo_meta).await
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn handle_preview(
    engine: &TileEngine, stac_source: &StacSource, stac_prefix: &str, mut pq: ParsedQuery,
    explicit_dims: Option<(u32, u32)>, ext_opt: Option<&str>, stac_has_typed_retype: bool,
    geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>,
) -> Result<(Bytes, &'static str), EngineError> {
    let (ortho, auto_fmt) = (pq.ortho_options(), explicit_dims.is_none() && ext_opt.is_none() && pq.format_param.is_none());
    let r = resolve_stac_epochs_for_render(engine, stac_source, &mut pq, stac_prefix, true).await?;
    let ext = ext_opt.or(pq.format_param.as_deref()).unwrap_or("png").to_string();
    let style = prepare_render_style(engine, &mut pq, &r.assets, r.slot_bands.as_deref(), &ext, auto_fmt).await?;
    let grid_asset = target_grid_asset(&r.assets, &style.style);
    let bbox = if r.items.len() > 1 {
        compute_epochs_wgs84_bounds(engine, &r.items, Some((&r.assets, &r.slot_epochs, &r.referenced_epochs, r.footprint_mode)), &pq).await?
    } else { grid_asset.wgs84_bounds_with_ortho(&engine.tiler, &ortho)? };
    let plan = choose_stac_preview_plan(
        &engine.tiler, &r.assets, grid_asset, bbox, r.items.len() > 1, r.footprint_mode,
        pq.dst_crs.as_ref(), explicit_dims, pq.max_size, pq.width, pq.height, style.ct, &ortho,
        |dst_crs, dst_bbox| primary_query_dims_with_ortho(engine, grid_asset, dst_crs, bbox, dst_bbox, pq.max_size, pq.width, pq.height, &ortho),
    )?;
    let rs = if plan.use_primary_resample { primary_resample(engine, &pq, grid_asset, plan.out_epsg) } else { pq.resample };
    let eff_ortho = if plan.use_default_ortho { cogzilla_tiler::ortho::OrthoOptions::default() } else { ortho };
    render_and_finalize(engine, &r.items[0], r.names, &r.assets, r.slot_bands.as_deref(), plan.render_bbox, plan.out_bbox, &plan.dst_crs, plan.native_preview, plan.out_w, plan.out_h, None, rs, &style, &pq, &eff_ortho, auto_fmt, plan.out_epsg, stac_has_typed_retype, geo_meta).await
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn handle_bbox(
    engine: &TileEngine, stac_source: &StacSource, stac_prefix: &str, mut pq: ParsedQuery,
    bbox_seg: &str, dims_ext_opt: Option<&str>, stac_has_typed_retype: bool,
    geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>,
) -> Result<(Bytes, &'static str), EngineError> {
    let Some((raw_bbox, bbox_ext)) = parse_bbox4(bbox_seg) else { return Err(EngineError::BadRequest("invalid bbox".into())); };
    let (ortho, bbox, (explicit_dims, ext_opt)) = (pq.ortho_options(), resolve_input_bbox(raw_bbox, pq.coord_crs.as_ref())?, parse_dims_and_ext(dims_ext_opt, bbox_ext)?);
    let auto_fmt = explicit_dims.is_none() && ext_opt.is_none() && pq.format_param.is_none();
    let r = resolve_stac_epochs_for_render(engine, stac_source, &mut pq, stac_prefix, true).await?;
    let wgs_bbox = bbox_to_wgs84(bbox, pq.coord_crs.as_ref())?;
    check_epochs_intersect_wgs84(engine, &r.items, &r.assets, &r.slot_epochs, &r.referenced_epochs, r.footprint_mode, wgs_bbox)?;
    let ext = ext_opt.or(pq.format_param.as_deref()).unwrap_or("png").to_string();
    let style = prepare_render_style(engine, &mut pq, &r.assets, r.slot_bands.as_deref(), &ext, auto_fmt).await?;
    let (dst_crs, out_bbox, epsg) = select_bbox_target(bbox, wgs_bbox, resolve_bbox_dst_crs(&pq), pq.dst_crs.clone(), pq.coord_crs_epsg, pq.coord_crs_3857)?;
    let grid_asset = if explicit_dims.is_none() { target_grid_asset(&r.assets, &style.style) } else { &r.assets[0] };
    let (out_w, out_h) = explicit_dims.unwrap_or_else(|| primary_query_dims_with_ortho(engine, grid_asset, &dst_crs, wgs_bbox, out_bbox, effective_bbox_max_size(&pq), pq.width, pq.height, &ortho));
    render_and_finalize(engine, &r.items[0], r.names, &r.assets, r.slot_bands.as_deref(), out_bbox, out_bbox, &dst_crs, false, out_w, out_h, None, primary_resample(engine, &pq, grid_asset, epsg), &style, &pq, &ortho, auto_fmt, epsg, stac_has_typed_retype, geo_meta).await
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn handle_feature<B>(
    engine: &TileEngine, stac_source: &StacSource, stac_prefix: &str, mut pq: ParsedQuery,
    dims_ext_opt: Option<&str>, feat_ext_opt: Option<&str>, req: Request<B>,
    stac_has_typed_retype: bool, geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>,
) -> Result<(Bytes, &'static str), EngineError>
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let (ortho, (explicit_dims, ext_opt)) = (pq.ortho_options(), parse_dims_and_ext(dims_ext_opt, feat_ext_opt)?);
    let auto_fmt = explicit_dims.is_none() && ext_opt.is_none() && pq.format_param.is_none();
    let geojson: serde_json::Value = serde_json::from_slice(&read_limited_body(req.into_body()).await?).map_err(|e| EngineError::BadRequest(format!("invalid GeoJSON: {e}")))?;
    let (mask, bbox) = PolygonMask::from_geojson_in_crs(&geojson, pq.coord_crs.as_ref())?;
    let r = resolve_stac_epochs_for_render(engine, stac_source, &mut pq, stac_prefix, true).await?;
    check_epochs_intersect_wgs84(engine, &r.items, &r.assets, &r.slot_epochs, &r.referenced_epochs, r.footprint_mode, bbox)?;
    let ext = ext_opt.or(pq.format_param.as_deref()).unwrap_or("png").to_string();
    let style = prepare_render_style(engine, &mut pq, &r.assets, r.slot_bands.as_deref(), &ext, auto_fmt).await?;
    let grid_asset = target_grid_asset(&r.assets, &style.style);
    let (dst_crs, out_bbox, out_epsg) = match resolve_bbox_dst_crs(&pq) {
        Some((c, e)) => (c.clone(), reproject_wgs84_bounds(bbox, &c)?, e),
        None => (cogzilla_proj::CrsModel::Geographic, bbox, 4326u16),
    };
    let (out_w, out_h) = explicit_dims.unwrap_or_else(|| primary_query_dims_with_ortho(engine, grid_asset, &dst_crs, bbox, out_bbox, effective_bbox_max_size(&pq), pq.width, pq.height, &ortho));
    render_and_finalize(engine, &r.items[0], r.names, &r.assets, r.slot_bands.as_deref(), out_bbox, out_bbox, &dst_crs, false, out_w, out_h, pq.shape_mask.then_some(&mask), primary_resample(engine, &pq, grid_asset, out_epsg), &style, &pq, &ortho, auto_fmt, out_epsg, stac_has_typed_retype, geo_meta).await
}
