//! Thin HTTP handlers for Zarr tiles, vector tiles, contours, point, preview, and bbox routes.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use bytes::Bytes;
use cogzilla_kernel::{OutputFormat, ResampleMode};
use cogzilla_proj::{CrsModel, TileCoord};
#[cfg(test)]
pub(super) use cogzilla_tiler::zarr::reproject_bbox_between_crs;
#[cfg(test)]
use cogzilla_tiler::zarr::ZarrRenderSpec;
use cogzilla_tiler::zarr::{
    ZarrBandSelection, eval_scalar_plane_expr_f64, parse_lon_lat_pair, render_zarr_contours_full,
    render_zarr_tile_raster_bytes, resolve_zarr_bbox_request, validate_point_query_spec,
};
use cogzilla_zarr::{ZarrError, ZarrGeo, ZarrHierarchy, select_variable};
use http_body_util::Full;
use hyper::Response;

use crate::engine::TileEngine;

use super::super::{parse_u8_like, parse_u32_like, parse_y_scale_ext};
use super::metadata::require_tms;
use super::query::{
    ZarrQuery, open_store_and_hierarchy, open_zarr_ctx, parse_output_format,
    resolve_zarr_selection, zarr_contour_spec, zarr_render_spec_from_query,
};
use super::routes::{binary_ok_from_cached_tile, binary_ok_with_etag, json_ok};
use super::{ServerZarrStore, resolve_geo_cached, server_zarr_caches, zarr_err_to_engine_err};

#[allow(clippy::too_many_arguments)]
pub(super) async fn resolve_zarr_auto_rescale(
    engine: &TileEngine,
    store: &ServerZarrStore,
    hierarchy: &ZarrHierarchy,
    sel_var: &cogzilla_zarr::SelectedVariable<'_>,
    selection: &ZarrBandSelection,
    q: &ZarrQuery,
    validator: &str,
) -> Result<(ZarrQuery, Option<String>), ZarrError> {
    let mut q_res = q.clone();
    let auto_etag = match selection {
        ZarrBandSelection::Single(_) => {
            crate::stats::auto_rescale::resolve_zarr_rescale(
                engine, store, hierarchy, sel_var, q.zp.group.as_deref(), q.zp.variable.as_deref(),
                selection.single_band_idx(), &mut q_res.rescale, q.common.expr_raw.as_deref(),
                q.common.algorithm.as_deref(), q.common.threshold, q.common.unscale,
                q.common.nodata, validator,
            )
            .await?
        }
        ZarrBandSelection::Temporal(_) => {
            if q.rescale.as_ref().is_some_and(|r| r.is_percentile()) {
                return Err(ZarrError::InvalidSelection {
                    detail: "rescale=auto / percentile rescale is not supported with temporal_op".into(),
                });
            }
            None
        }
    };
    Ok((q_res, auto_etag))
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn render_zarr_coords_to_bytes(
    engine: &TileEngine,
    store_url: &str,
    validator: &str,
    store: &ServerZarrStore,
    sel_var: &cogzilla_zarr::SelectedVariable<'_>,
    geo: &ZarrGeo,
    selection: &ZarrBandSelection,
    dst_crs: &CrsModel,
    dst_bounds: [f64; 4],
    dst_epsg: u16,
    out_w: u32,
    out_h: u32,
    poly_mask: Option<&crate::stats::PolygonMask>,
    q: &ZarrQuery,
    fmt: OutputFormat,
) -> Result<Bytes, ZarrError> {
    let spec = zarr_render_spec_from_query(q)?;
    cogzilla_tiler::zarr::render_zarr_coords_to_bytes(
        engine.gpu.as_deref(), Some(&engine.stats), server_zarr_caches(), store_url, validator,
        store, sel_var, geo, selection, dst_crs, dst_bounds, dst_epsg, out_w, out_h, poly_mask,
        &q.to_render_opts(), &spec, fmt,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub(super) fn encode_zarr_plane(
    plane: &[f32],
    out_w: u32,
    out_h: u32,
    dst_bounds: [f64; 4],
    dst_epsg: u16,
    q: &ZarrQuery,
    spec: &ZarrRenderSpec,
    fmt: OutputFormat,
) -> Bytes {
    cogzilla_tiler::zarr::encode_zarr_plane_typed(
        plane, out_w, out_h, dst_bounds, dst_epsg, &q.to_render_opts(), spec, fmt,
        cogzilla_raster::SampleType::Float32, false,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn handle_tile(
    engine: &Arc<TileEngine>,
    q: &ZarrQuery,
    path: &str,
    tms_id: &str,
    zs: &str,
    xs: &str,
    ys: &str,
    raw_query: &str,
    if_none_match: Option<&str>,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let tms = require_tms(tms_id)?;
    let (Some(z), Some(x), Some((y, scale_opt, ext_opt))) =
        (parse_u8_like(zs), parse_u32_like(xs), parse_y_scale_ext(ys))
    else {
        return Err(ZarrError::InvalidSelection {
            detail: format!("invalid tile coordinate z={zs} x={xs} y={ys}"),
        });
    };

    let tile_size = q.zp.tilesize.unwrap_or_else(|| 256 * scale_opt.unwrap_or(1).clamp(1, 4));
    let max_ts = crate::config::Config::global().max_tilesize;
    if tile_size == 0 || tile_size > max_ts {
        return Err(ZarrError::InvalidSelection {
            detail: format!("tilesize {tile_size} out of allowed range 1..={max_ts}"),
        });
    }

    let _spec = zarr_render_spec_from_query(q)?;
    let out_dim = (tile_size as f32 + 2.0 * q.common.buffer).round() as u32;
    let Some(tile_bounds) = tms.tile_bounds(z, x, y, q.common.buffer, tile_size) else {
        return Err(ZarrError::NotFound {
            key: format!("tile {z}/{x}/{y} is out of matrix bounds for {tms_id}"),
        });
    };
    let dst_crs = tms.crs_model().map_err(|e| ZarrError::UnsupportedCrs {
        crs: tms_id.to_string(),
        detail: e.to_string(),
    })?;

    let (store, hierarchy, validator) = open_store_and_hierarchy(&engine.store, q).await?;
    let eff_group = cogzilla_tiler::zarr::resolve_multiscale_group_for_tile(
        server_zarr_caches(), q.url(), &validator, &store, &hierarchy, q.zp.group.as_deref(),
        q.zp.variable.as_deref(), &dst_crs, tile_bounds, out_dim,
    )
    .await;
    let sel_var = select_variable(&hierarchy, eff_group.as_deref(), q.zp.variable.as_deref())?;
    let group = hierarchy.group(eff_group.as_deref())?;
    let geo = resolve_geo_cached(
        q.url(), &validator, &store, &group, eff_group.as_deref(), &sel_var.name, sel_var.meta,
    )
    .await?;
    let selection = resolve_zarr_selection(&store, &hierarchy, &group, &sel_var, q).await?;
    let cache_key = format!("{path}?{raw_query}#{validator}");

    if let Some(vfmt) = ext_opt.and_then(crate::stats::contours::VectorTileFormat::from_ext) {
        let spec = zarr_contour_spec(q)?;
        let mode = crate::stats::contours::VectorExtractMode::from_tile_algorithm(
            q.common.algorithm.as_deref(),
        )
        .map_err(|e| ZarrError::InvalidSelection { detail: e.to_string() })?;
        let out_epsg = q.dst_crs.unwrap_or(4326);
        let out_crs = CrsModel::from_epsg(out_epsg).map_err(|e| ZarrError::UnsupportedCrs {
            crs: format!("EPSG:{out_epsg}"),
            detail: e.to_string(),
        })?;
        let mode_rs = if q.resample_explicit() {
            q.zp.resample
        } else if mode == crate::stats::contours::VectorExtractMode::Polygonize {
            ResampleMode::Nearest
        } else {
            ResampleMode::Bilinear
        };
        let plan = super::super::contours::build_vector_tile_plan(
            tms, tms_id, TileCoord { z, x, y }, tile_size, q.common.algorithm.as_deref(), spec,
            mode_rs, q.buffer_explicit(), q.common.buffer, vfmt,
        )
        .map_err(|e| ZarrError::InvalidSelection { detail: e.to_string() })?;
        let gpu = engine.gpu.as_deref().and_then(|g| g.temporal_cube_gpu());
        let rendered = engine
            .tile_cache
            .get_or_render(cache_key, || async {
                let render_spec = zarr_render_spec_from_query(q).map_err(zarr_err_to_engine_err)?;
                let (plane, render_spec, _) = cogzilla_tiler::zarr::render_zarr_rect_scalar_plane(
                    &store, server_zarr_caches(), &sel_var, &geo, &selection, &dst_crs,
                    plan.render_bbox, plan.sample_w, plan.sample_h, &q.to_render_opts(),
                    render_spec, Some(plan.resample), gpu,
                )
                .await
                .map_err(zarr_err_to_engine_err)?;
                let vals = eval_scalar_plane_expr_f64(plane, &render_spec);
                super::super::contours::encode_vector_tile_bytes(&plan, vals, &dst_crs, &out_crs, vfmt)
            })
            .await;
        engine.stats.tiles_served.fetch_add(1, Ordering::Relaxed);
        return Ok(match rendered {
            Ok(cached) => binary_ok_from_cached_tile(cached, if_none_match),
            Err(e) => super::super::error_to_full_http_response(&e),
        });
    }

    let (fmt, content_type) = parse_output_format(ext_opt, q.common.format_param.as_deref());
    let rendered = engine
        .tile_cache
        .get_or_render_with_etag(cache_key, || async {
            let (q_res, auto_etag) = resolve_zarr_auto_rescale(
                engine, &store, &hierarchy, &sel_var, &selection, q, &validator,
            )
            .await
            .map_err(zarr_err_to_engine_err)?;
            let opts = q_res.to_render_opts();
            let spec = zarr_render_spec_from_query(&q_res).map_err(zarr_err_to_engine_err)?;
            let body = render_zarr_tile_raster_bytes(
                engine.gpu.as_deref(), Some(&engine.stats), server_zarr_caches(),
                q_res.url().unwrap_or(""), &validator, &store, &sel_var, &geo, &selection,
                tms_id, tms.epsg, TileCoord { z, x, y }, &dst_crs, tile_bounds, tile_size,
                out_dim, q_res.common.buffer, &opts, &spec, fmt,
            )
            .await
            .map_err(zarr_err_to_engine_err)?;
            Ok((body, content_type, auto_etag))
        })
        .await;

    engine.stats.tiles_served.fetch_add(1, Ordering::Relaxed);
    match rendered {
        Ok(mut cached) => {
            if validator.starts_with("icechunk:") {
                cached.etag = Some(crate::tile_cache::compute_tile_etag(Some(&validator), &cached.bytes));
            }
            let mut resp = binary_ok_from_cached_tile(cached, if_none_match);
            super::super::attach_geo_headers(&mut resp, tile_bounds, Some(tms.epsg), tms_id == "WorldCRS84Quad");
            Ok(resp)
        }
        Err(e) => Ok(super::super::error_to_full_http_response(&e)),
    }
}

pub(super) async fn handle_get_contours(
    engine: &Arc<TileEngine>,
    q: &ZarrQuery,
    raw_query: &str,
    if_none_match: Option<&str>,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let contour_spec = zarr_contour_spec(q)?;
    let ctx = open_zarr_ctx(&engine.store, q, true).await?;
    let (sel_var, group) = (ctx.select_var(q)?, ctx.group()?);
    let selection = resolve_zarr_selection(&ctx.store, &ctx.hierarchy, &group, &sel_var, q).await?;
    let render_spec = zarr_render_spec_from_query(q)?;
    let (bytes, dst_bounds, dst_epsg, out_w, out_h, content_type) = render_zarr_contours_full(
        engine.gpu.as_deref(), server_zarr_caches(), &ctx.store, &sel_var, &ctx.geo, &selection,
        q.common.algorithm.as_deref(), q.common.format_param.as_deref(), &contour_spec,
        q.common.bbox_param, q.common.bbox_crs.as_ref(), q.coord_crs, q.dst_crs,
        q.common.width, q.common.height, q.max_size(), q.resample_explicit(), q.zp.resample,
        &q.to_render_opts(), render_spec,
    )
    .await?;
    let etag_key = format!("zarr:contours:{out_w}x{out_h}?{raw_query}#{}", ctx.validator);
    let mut resp = binary_ok_with_etag(Bytes::from(bytes), content_type, &etag_key, if_none_match);
    super::super::attach_geo_headers(&mut resp, dst_bounds, Some(dst_epsg), false);
    Ok(resp)
}

pub(super) async fn handle_point(
    io: &Arc<cogzilla_io::CogStore>,
    q: &ZarrQuery,
    coords: &str,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    if q.common.expr_raw.is_some() {
        validate_point_query_spec(&zarr_render_spec_from_query(q)?)?;
    }
    let (px, py) = parse_lon_lat_pair(coords, "/zarr/point/{lon},{lat}")?;
    let ctx = open_zarr_ctx(io, q, false).await?;
    let (sel_var, group) = (ctx.select_var(q)?, ctx.group()?);
    let selection = resolve_zarr_selection(&ctx.store, &ctx.hierarchy, &group, &sel_var, q).await?;
    let body = cogzilla_tiler::zarr::query_zarr_point_single(
        server_zarr_caches(), &ctx.store, &sel_var, &ctx.geo, &selection, px, py,
        q.coord_crs, q.common.unscale, q.common.nodata, q.common.complex_mode,
    )
    .await?;
    Ok(json_ok(&body, "application/json"))
}

#[allow(clippy::too_many_arguments)]
async fn handle_rect_common(
    engine: &Arc<TileEngine>,
    q: &ZarrQuery,
    ext: Option<&str>,
    raw_query: &str,
    if_none_match: Option<&str>,
    etag_prefix: &str,
    target: Option<(CrsModel, u16, [f64; 4])>,
    dims: Option<(u32, u32)>,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let _spec = zarr_render_spec_from_query(q)?;
    let ctx = open_zarr_ctx(&engine.store, q, false).await?;
    let (sel_var, group) = (ctx.select_var(q)?, ctx.group()?);
    let selection = resolve_zarr_selection(&ctx.store, &ctx.hierarchy, &group, &sel_var, q).await?;
    let (q_res, auto_etag) = resolve_zarr_auto_rescale(
        engine, &ctx.store, &ctx.hierarchy, &sel_var, &selection, q, &ctx.validator,
    )
    .await?;
    let (dst_crs, dst_epsg, dst_bounds, (out_w, out_h)) = match target {
        Some((crs, epsg, bounds)) => (crs, epsg, bounds, dims.unwrap_or((256, 256))),
        None => {
            let wh = cogzilla_tiler::zarr::compute_preview_dims(
                sel_var.meta.shape[sel_var.dims.x_axis] as u32,
                sel_var.meta.shape[sel_var.dims.y_axis] as u32,
                dims,
                q_res.max_size(),
            );
            (ctx.geo.crs.model.clone(), ctx.geo.crs.epsg.unwrap_or(4326), ctx.geo.bounds, wh)
        }
    };
    let (fmt, content_type) = parse_output_format(ext, q_res.common.format_param.as_deref());
    let etag_key = match auto_etag {
        Some(tag) => format!("{etag_prefix}:{out_w}x{out_h}?{raw_query}#{}|{tag}", ctx.validator),
        None => format!("{etag_prefix}:{out_w}x{out_h}?{raw_query}#{}", ctx.validator),
    };
    let body = render_zarr_coords_to_bytes(
        engine, q_res.url().unwrap_or(""), &ctx.validator, &ctx.store, &sel_var, &ctx.geo,
        &selection, &dst_crs, dst_bounds, dst_epsg, out_w, out_h, None, &q_res, fmt,
    )
    .await?;
    let mut resp = binary_ok_with_etag(body, content_type, &etag_key, if_none_match);
    super::super::attach_geo_headers(&mut resp, dst_bounds, Some(dst_epsg), false);
    Ok(resp)
}

pub(super) async fn handle_preview(
    engine: &Arc<TileEngine>,
    q: &ZarrQuery,
    dims: Option<(u32, u32)>,
    ext: Option<&str>,
    raw_query: &str,
    if_none_match: Option<&str>,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    handle_rect_common(engine, q, ext, raw_query, if_none_match, "zarr:preview", None, dims).await
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn handle_bbox(
    engine: &Arc<TileEngine>,
    q: &ZarrQuery,
    bbox_str: &str,
    dims: Option<(u32, u32)>,
    ext: Option<&str>,
    raw_query: &str,
    if_none_match: Option<&str>,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let target = resolve_zarr_bbox_request(bbox_str, q.coord_crs, q.dst_crs)?;
    let prefix = format!("zarr:bbox:{bbox_str}");
    handle_rect_common(engine, q, ext, raw_query, if_none_match, &prefix, Some(target), dims).await
}
