//! Dual/multi-window temporal mosaic composite differencing (#800).

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_tiler::deps::catalog::catalog::DatetimeRange;
use cogzilla_tiler::deps::kernel::pixel_selection::{Selected, Selection};
use cogzilla_tiler::deps::kernel::OutputFormat;
use crate::pgstac_http::mosaic_meta::{
    build_statistics_feature, build_statistics_response, collect_window_hrefs,
    extract_window_scenes, query_temporal_window_items, register_temporal_windows,
};
use cogzilla_pgstac::{Lookup, MosaicItem, PgStac, SampleGrid, SearchLimits, SearchRecord};
use cogzilla_tiler::deps::proj::{CrsModel, TileCoord, tile_bounds_3857};
use cogzilla_tiler::deps::raster::SampleType;
use cogzilla_tiler::pgstac_ops::{
    TemporalRasterParams, TemporalWindowScenes, composite_windows_point, composite_windows_raster,
    compute_temporal_feature_stats, pad_degenerate_wgs84_bbox,
    resolve_temporal_part_dims, resolve_temporal_tile_geom, temporal_window_cache_sig,
};
use hyper::StatusCode;
use hyper::header::{CONTENT_TYPE, HeaderValue};
use serde_json::{Value, json};

use cogzilla_tiler::RenderStyle;
use crate::engine::{EngineError, TileEngine};
use crate::http::Resp;
use crate::http::array_resolve::attach_x_assets;
use crate::http::band_request::{apply_unscale_cogs, aspect_preserving_dims};
use crate::http::mosaic_bitemporal::{TemporalOutputSpec, encode_temporal_selected_output};
use crate::http::ogc::{TileRequestParams, build_tile_request};
use crate::http::parsing::{parse_ext_format, parse_y_scale_ext, reads_whole_numbers, resolve_query_dims};
use crate::http::query::ParsedQuery;
use crate::http::responses::{attach_tile_geo_headers, to_http_response_cached};
use crate::stats::{PolygonMask, extract_geojson_crs};
use crate::tile_cache::{TileHeaders, attach_cached_headers};

use crate::pgstac_http::query_params::{error_parameter, extract_posted_geometries, own_size_error, parse_feature_or_fc_capped};
use super::search::asset_hrefs;
use super::stats::stats_options;
use super::tile::checked_tile_side;
use super::validation::{
    MosaicQuery, check_coord_crs, check_temporal_mosaic_query, format_error, in_degrees,
    parse_feature_body, parse_feature_path, parse_limits, parse_lookup, part_grid,
    part_size_from_query, path_size, point_coords, point_query_error, render_query_error,
    resolve_coord_crs, resolve_dst_crs, resolve_pg_part_bboxes, tile_bounds_error, tile_grid,
};
use super::{
    Ctx, MAX_SCENES_PER_POINT, MAX_SCENES_PER_TILE, bad_request, bbox_polygon, db_error, detail,
    engine_error, invalid_param, item_name, json_resp, no_content, parse_bbox4,
    per_window_scene_cap, placed, placed_as, query_value,
};

struct WindowPlan {
    range: DatetimeRange,
    selection: Selection,
    search: Arc<SearchRecord>,
}

struct ResolvedWindows {
    plans: Vec<WindowPlan>,
    expr_raw: String,
    mode: crate::stac::EpochFootprintMode,
    referenced_epochs: Vec<usize>,
    asset_names: Vec<String>,
    query: MosaicQuery,
}

async fn resolve_pg_windows(
    pg: &PgStac,
    rec: &SearchRecord,
    pq: &ParsedQuery,
    pairs: &[(String, String)],
) -> Result<ResolvedWindows, Resp> {
    if pq.has_percentile_rescale() {
        return Err(detail(StatusCode::BAD_REQUEST, "rescale=auto / percentile rescale is not supported on multi-scene pgSTAC mosaic routes; supply numeric min,max"));
    }
    if pq.algorithm.is_some() {
        return Err(detail(StatusCode::BAD_REQUEST, "algorithm is not supported on dual-window mosaic differencing"));
    }
    let windows = pq.temporal_windows().map_err(|e| engine_error(&e))?;
    let query = check_temporal_mosaic_query(pq, pairs, windows.len())?;
    let expr_raw = pq.expr_raw.as_deref().ok_or_else(|| {
        bad_request("dual-window mosaic differencing requires ?expression= (e.g. t2_b1-t1_b1)".into())
    })?;
    let (mode, referenced_epochs) =
        crate::stac::inspect_temporal_window_expr(expr_raw, windows.len()).map_err(|e| engine_error(&e))?;
    let asset_names: Vec<String> = query.assets.iter().map(|a| a.name.clone()).collect();
    let dts: Vec<&str> = windows.iter().map(|w| w.datetime.as_str()).collect();
    let records = register_temporal_windows(pg, rec, &dts).await.map_err(|e| db_error(&e))?;
    let plans = windows
        .into_iter()
        .zip(records)
        .map(|(w, search)| {
            Ok(WindowPlan {
                range: DatetimeRange::parse(&w.datetime).map_err(|e| bad_request(e.to_string()))?,
                selection: w.pixel_selection.unwrap_or(pq.pixel_selection),
                search,
            })
        })
        .collect::<Result<Vec<_>, Resp>>()?;
    Ok(ResolvedWindows { plans, expr_raw: expr_raw.to_string(), mode, referenced_epochs, asset_names, query })
}

async fn query_window_items(
    pg: &PgStac,
    rw: &ResolvedWindows,
    geometry: &Value,
    base_limits: SearchLimits,
    grid: Option<SampleGrid>,
    lookup: Lookup,
) -> Result<Vec<Arc<Vec<MosaicItem>>>, Resp> {
    let win_specs: Vec<(Arc<SearchRecord>, bool)> =
        rw.plans.iter().map(|p| (Arc::clone(&p.search), p.selection == Selection::First)).collect();
    let is_inter = rw.mode == crate::stac::EpochFootprintMode::Intersection;
    query_temporal_window_items(
        pg,
        &crate::pgstac_http::mosaic_meta::TemporalWindowQuery {
            windows: &win_specs,
            geometry,
            base_limits,
            asset_names: &rw.asset_names,
            grid,
            lookup,
            is_intersection: is_inter,
            referenced_epochs: &rw.referenced_epochs,
        },
    )
    .await
    .map_err(|e| db_error(&e))?
    .ok_or_else(no_content)
}

fn build_window_scenes(
    plans: &[WindowPlan],
    per_win_items: &[Arc<Vec<MosaicItem>>],
    asset_names: &[String],
    per_win_cap: usize,
    strict: bool,
) -> Result<Vec<TemporalWindowScenes>, EngineError> {
    let raw = extract_window_scenes(per_win_items, asset_names, per_win_cap, strict)
        .map_err(|e| match e {
            crate::pgstac_http::query_params::ParamError::Forbidden(msg) => {
                EngineError::Io(cogzilla_tiler::deps::io::IoError::Forbidden(msg))
            }
            other => EngineError::BadRequest(other.to_string()),
        })?;
    Ok(plans.iter().zip(raw).map(|(p, scenes)| TemporalWindowScenes { selection: p.selection, scenes }).collect())
}

struct PgWindowRasterGrid<'a> {
    bbox: [f64; 4],
    dst_crs: &'a CrsModel,
    dst_epsg: u16,
    out_w: u32,
    out_h: u32,
    poly_mask: Option<&'a PolygonMask>,
}

async fn composite_pg_windows_raster(
    engine: &TileEngine,
    pq: &ParsedQuery,
    rw: &ResolvedWindows,
    per_win_items: &[Arc<Vec<MosaicItem>>],
    grid: &PgWindowRasterGrid<'_>,
) -> Result<(Selected, Vec<String>, Vec<String>), EngineError> {
    let PgWindowRasterGrid { bbox, dst_crs, dst_epsg, out_w, out_h, poly_mask } = *grid;
    let per_win_cap = per_window_scene_cap(MAX_SCENES_PER_TILE, rw.plans.len());
    let windows = build_window_scenes(&rw.plans, per_win_items, &rw.asset_names, per_win_cap, true)?;
    let params = TemporalRasterParams {
        assets: &rw.query.assets, asset_names: &rw.asset_names, bidx: &pq.bidx, expr_raw: &rw.expr_raw,
        resampling: rw.query.resampling, reproject: rw.query.reproject, quality_expr: rw.query.quality_expr.as_deref(),
        nodata: pq.nodata, unscale: pq.unscale, bbox, dst_crs, dst_epsg, out_w, out_h, poly_mask,
        max_scenes_per_tile: per_win_cap,
    };
    composite_windows_raster(
        &engine.tiler, &windows, &params,
        |req, cogs| {
            let mut style = RenderStyle::from(&*req);
            apply_unscale_cogs(&mut style, cogs, None);
            if let Ok(b) = crate::http::band_request::build_band_request_from_style(&style) {
                *req = b;
            }
        },
        |req, st| reads_whole_numbers(pq.unscale, &RenderStyle::from(req), st),
    )
    .await
}

pub(super) struct PgTemporalMosaicReq<'a> {
    pub(super) base: &'a str,
    pub(super) rec: &'a SearchRecord,
    pub(super) rest: &'a [&'a str],
    pub(super) body: Option<&'a Bytes>,
    pub(super) as_posted: Option<&'a Bytes>,
}

pub(super) async fn handle_pgstac_temporal_mosaic(
    ctx: &Ctx<'_>,
    pg: &PgStac,
    req: &PgTemporalMosaicReq<'_>,
    pq: ParsedQuery,
    pairs: &[(String, String)],
) -> Resp {
    let PgTemporalMosaicReq { base, rec, rest, body, as_posted } = *req;
    let res = match rest {
        ["point", coord] => handle_temporal_point(ctx, pg, rec, coord, &pq, pairs).await,
        ["tiles", tms, zs, xs, ys] => handle_temporal_tile(ctx, pg, rec, &PgTemporalTileReq { base, rest, tms, zs, xs, ys }, pq, pairs).await,
        [first, ..] if *first == "bbox" || *first == "feature" || first.starts_with("feature.") => {
            handle_temporal_part(ctx, pg, rec, rest, body, pq, pairs).await
        }
        ["statistics"] => handle_temporal_stats(ctx, pg, rec, body, as_posted, pq, pairs).await,
        _ => Err(detail(StatusCode::NOT_FOUND, "Not Found")),
    };
    match res { Ok(r) | Err(r) => r }
}

async fn handle_temporal_point(
    ctx: &Ctx<'_>, pg: &PgStac, rec: &SearchRecord, coord: &str, pq: &ParsedQuery, pairs: &[(String, String)],
) -> Result<Resp, Resp> {
    let (x, y) = point_coords(coord)?;
    if let Some(r) = point_query_error(pairs) { return Err(r); }
    let (lon, lat) = in_degrees(pq, pairs, x, y)?;
    let mut limits = parse_limits(pairs)?;
    (limits.exitwhenfull, limits.skipcovered) = (false, false);
    let rw = resolve_pg_windows(pg, rec, pq, pairs).await?;
    let per_win_cap = per_window_scene_cap(MAX_SCENES_PER_POINT, rw.plans.len());
    limits.items_limit = limits.items_limit.min(per_win_cap as i32);
    let per_win = query_window_items(pg, &rw, &json!({ "type": "Point", "coordinates": [lon, lat] }), limits, None, parse_lookup(pairs)?).await?;
    let windows = build_window_scenes(&rw.plans, &per_win, &rw.asset_names, per_win_cap, false).map_err(|e| engine_error(&e))?;
    let (values, band_names, band_descriptions, used) = composite_windows_point(
        &ctx.engine.tiler, &windows, &rw.query.assets, &rw.asset_names, rw.query.asset_as_band,
        &rw.expr_raw, rw.query.quality_expr.as_deref(), pq.nodata, pq.unscale, lon, lat, rw.mode, per_win_cap,
    ).await.map_err(|e| engine_error(&e))?;
    let mut resp = json_resp(StatusCode::OK, &json!({ "coordinates": [x, y], "values": values, "band_names": band_names, "band_descriptions": band_descriptions }));
    attach_x_assets(&mut resp, &used);
    Ok(resp)
}

struct PgTemporalTileReq<'a> {
    base: &'a str,
    rest: &'a [&'a str],
    tms: &'a str,
    zs: &'a str,
    xs: &'a str,
    ys: &'a str,
}

async fn handle_temporal_tile(
    ctx: &Ctx<'_>, pg: &PgStac, rec: &SearchRecord, req: &PgTemporalTileReq<'_>,
    pq: ParsedQuery, pairs: &[(String, String)],
) -> Result<Resp, Resp> {
    let PgTemporalTileReq { base, rest, tms, zs, xs, ys } = *req;
    if let Some(r) = tile_bounds_error(pairs).or_else(|| render_query_error(pairs)) { return Err(r); }
    let tms_def = cogzilla_tiler::deps::tms::lookup_tms(tms)
        .ok_or_else(|| invalid_param("path", "tileMatrixSetId", "Input should be a supported TileMatrixSet"))?;
    let (y, scale, ext_opt) = parse_y_scale_ext(ys).ok_or_else(|| invalid_param("path", "y", "Input should be a valid integer"))?;
    let side = checked_tile_side(scale, pq.tile_size)?;
    let ext = if ys.contains('.') { ext_opt.unwrap_or("") } else { "" };
    if let Some(r) = format_error(Some(ext)) { return Err(r); }
    let Some(tg) = resolve_temporal_tile_geom(tms_def, zs, xs, y, pq.buffer, side, crate::http::request_helpers::web_mercator_buffered_3857_bbox)
        .map_err(|e| match e { Ok(n) => invalid_param("path", n, "Input should be a valid integer"), Err(te) => engine_error(&te) })?
    else { return Ok(no_content()); };
    let rw = resolve_pg_windows(pg, rec, &pq, pairs).await?;
    let per_win_cap = per_window_scene_cap(MAX_SCENES_PER_TILE, rw.plans.len());
    let per_win = query_window_items(pg, &rw, &tg.geom, rw.query.limits, tile_grid(scale, &pq), rw.query.lookup).await?;
    let window_hrefs = collect_window_hrefs(&per_win, &rw.asset_names, per_win_cap);
    let _ = crate::http::request_helpers::ensure_sources_fresh_for_cache(ctx.engine, &window_hrefs, pq.dem_url.as_deref()).await;

    let sig_entries: Vec<_> = rw.plans.iter().zip(&per_win)
        .map(|(p, items)| (p.range.normalized_key(), p.selection.name().into_owned(), items.iter().map(item_name).collect()))
        .collect();
    let cache_key = format!("pgstac_twin:{base}:{}?{}|[{}]", rest.join("/"), ctx.raw_query, temporal_window_cache_sig(&sig_entries));
    let auto_fmt = ext.is_empty() && pq.format_param.is_none();
    let dim = (side as f32 + 2.0 * pq.buffer).round() as u32;
    let (pq_c, engine) = (pq.clone(), Arc::clone(ctx.engine));

    let cached = engine.tile_cache.get_or_render_with_headers(cache_key, || async {
        let mut pq_fmt = pq_c.clone();
        pq_fmt.expr_raw = None;
        let (treq, ct) = build_tile_request(Some(&engine), &pq_fmt, &TileRequestParams { tile: TileCoord { z: tg.z, x: tg.x, y: tg.y }, scale_opt: scale, ext_opt: (!ext.is_empty()).then_some(ext), default_bands: 1, sample_type: SampleType::Float32 }, false, None)?;
        let (selected, used, _) = composite_pg_windows_raster(&engine, &pq_c, &rw, &per_win, &PgWindowRasterGrid { bbox: tg.buf_bbox, dst_crs: &tg.dst_crs, dst_epsg: tms_def.epsg, out_w: dim, out_h: dim, poly_mask: None }).await?;
        let mut extra_headers = TileHeaders::new();
        extra_headers.push_assets(&used);
        let fmt = if ct == crate::http::format::GEOTIFF_CONTENT_TYPE { OutputFormat::RawF32 } else { treq.format };
        let (bytes, out_ct) = encode_temporal_selected_output(selected, &TemporalOutputSpec { out_w: dim, out_h: dim, bbox: tg.buf_bbox, epsg: tms_def.epsg, fmt, ct, auto_fmt }, &pq_c)?;
        Ok((bytes, out_ct, extra_headers))
    }).await;

    let extra_headers = cached.as_ref().ok().map(|t| (Arc::clone(&t.extra_headers), t.has_failed_assets()));
    let mut resp = to_http_response_cached(ctx.engine, cached, ctx.if_none_match);
    if tms_def.id == "WebMercatorQuad" {
        attach_tile_geo_headers(&mut resp, tms, tg.z, tg.x, tg.y, scale, &pq);
        let (w, s, e, n) = tile_bounds_3857(TileCoord { z: tg.z, x: tg.x, y: tg.y });
        resp = placed(resp, [w, s, e, n], 3857);
    } else {
        resp = placed_as(resp, tg.buf_bbox, tms_def.epsg, None);
    }
    if let Some((extra, has_failed)) = extra_headers {
        attach_cached_headers(&mut resp, &extra, has_failed);
    }
    Ok(resp)
}

async fn handle_temporal_part(
    ctx: &Ctx<'_>, pg: &PgStac, rec: &SearchRecord, rest: &[&str], body: Option<&Bytes>, mut pq: ParsedQuery, pairs: &[(String, String)],
) -> Result<Resp, Resp> {
    let (raw_bbox, is_feature, mask_opt, size, ext_opt) = match rest {
        ["bbox", seg] => {
            let Some((b, ext)) = parse_bbox4(seg) else {
                return Err(match seg.rsplit_once('.') {
                    Some((numbers, ext)) if parse_bbox4(numbers).is_some() => {
                        format_error(Some(ext)).unwrap_or_else(|| detail(StatusCode::NOT_FOUND, "Not Found"))
                    }
                    _ => detail(StatusCode::NOT_FOUND, "Not Found"),
                });
            };
            let ext = ext.ok_or_else(|| invalid_param("path", "format", "Input should be 'png', 'npy', 'tif', 'tiff', 'jpeg', 'jpg', 'jp2', 'webp' or 'pngraw'"))?;
            (b, false, None, part_size_from_query(pairs)?, Some(ext))
        }
        ["bbox", seg, dims] => {
            let Some((b, None)) = parse_bbox4(seg) else { return Err(detail(StatusCode::NOT_FOUND, "Not Found")); };
            let (size, ext) = path_size(dims, pairs)?;
            (b, false, None, size, ext)
        }
        [first, ..] if *first == "feature" || first.starts_with("feature.") => {
            let (size, ext_opt) = parse_feature_path(rest, pairs)?;
            let geojson = parse_feature_body(body)?;
            let body_crs = extract_geojson_crs(&geojson).map_err(|e| engine_error(&e.into()))?;
            let (mask, wgs_b) = PolygonMask::from_geojson_in_crs(&geojson, pq.coord_crs.as_ref().or(body_crs.as_ref())).map_err(|e| engine_error(&e.into()))?;
            (wgs_b, true, pq.shape_mask.then_some(mask), size, ext_opt)
        }
        _ => return Err(detail(StatusCode::NOT_FOUND, "Not Found")),
    };
    if let Some(r) = format_error(ext_opt).or_else(|| render_query_error(pairs)) { return Err(r); }
    pq.errors.retain(|e| !own_size_error(e));
    let (given_crs, given_epsg) = if is_feature {
        (CrsModel::Geographic, 4326)
    } else {
        resolve_coord_crs(&pq, pairs)?
    };
    let (dst_crs, dst_epsg) = resolve_dst_crs(pairs, (given_crs.clone(), given_epsg))?;
    let Some((wgs_bbox, out_bbox)) = resolve_pg_part_bboxes(
        raw_bbox, given_epsg, &given_crs, dst_epsg, &dst_crs, mask_opt.is_some(),
    )? else { return Ok(no_content()); };
    let geom = bbox_polygon(wgs_bbox);
    let ext = ext_opt.or(pq.format_param.as_deref()).unwrap_or("png");
    let (fmt, ct) = parse_ext_format(ext, pq.webp_quality, pq.jpeg_quality).map_err(|e| engine_error(&e))?;
    let rw = resolve_pg_windows(pg, rec, &pq, pairs).await?;
    let per_win = query_window_items(pg, &rw, &geom, rw.query.limits, part_grid(size, wgs_bbox), rw.query.lookup).await?;
    let first_cog = per_win.iter().find_map(|items| items.first()).and_then(|it| asset_hrefs(it, rw.asset_names.iter().map(String::as_str)).ok()).and_then(|hs| hs.into_iter().next());
    let (out_w, out_h) = resolve_temporal_part_dims(&ctx.engine.tiler, first_cog.as_deref(), size, out_bbox, &dst_crs, || {
        let (dw, dh) = aspect_preserving_dims(out_bbox, pq.max_size);
        resolve_query_dims(dw, dh, pq.width, pq.height)
    }).await;
    let (selected, used, _) = composite_pg_windows_raster(ctx.engine, &pq, &rw, &per_win, &PgWindowRasterGrid { bbox: out_bbox, dst_crs: &dst_crs, dst_epsg, out_w, out_h, poly_mask: mask_opt.as_ref() }).await.map_err(|e| engine_error(&e))?;
    let eff_fmt = if ct == crate::http::format::GEOTIFF_CONTENT_TYPE { OutputFormat::RawF32 } else { fmt };
    let (bytes, ct) = encode_temporal_selected_output(selected, &TemporalOutputSpec { out_w, out_h, bbox: out_bbox, epsg: dst_epsg, fmt: eff_fmt, ct, auto_fmt: false }, &pq).map_err(|e| engine_error(&e))?;
    let mut resp = placed_as(
        crate::http::request_helpers::plain_resp(StatusCode::OK, bytes, ct),
        out_bbox,
        dst_epsg,
        query_value(pairs, "dst_crs").or_else(|| query_value(pairs, "coord_crs")),
    );
    attach_x_assets(&mut resp, &used);
    Ok(resp)
}

async fn handle_temporal_stats(
    ctx: &Ctx<'_>, pg: &PgStac, rec: &SearchRecord, body: Option<&Bytes>, as_posted: Option<&Bytes>, mut pq: ParsedQuery, pairs: &[(String, String)],
) -> Result<Resp, Resp> {
    const OWN: [&str; 10] = ["width", "height", "categorical", "c", "p", "histogram_bins", "histogram_range", "cover_scale", "colormap", "colormap_name"];
    pq.errors.retain(|e| !error_parameter(e).is_some_and(|n| OWN.contains(&n)));
    let uncoloured: Vec<(String, String)> = pairs.iter().filter(|(k, _)| !matches!(k.as_str(), "colormap" | "colormap_name")).cloned().collect();
    check_coord_crs(&pq, pairs)?;
    let size = part_size_from_query(pairs)?;
    let (pg_stats_opts, _cover_scale) = stats_options(pairs)?;
    let mut stats_opts = pg_stats_opts.to_zonal_options();
    stats_opts.area_weighted = pq.area_weighted;
    let rw = resolve_pg_windows(pg, rec, &pq, &uncoloured).await?;
    let (features, single) = parse_feature_or_fc_capped(
        body.map(Bytes::as_ref),
        crate::http::request_helpers::max_statistics_features(),
    )
    .map_err(super::param_error)?;
    crate::http::request_helpers::check_feature_collection_len(features.len())
        .map_err(|e| engine_error(&e))?;
    let posted = extract_posted_geometries(as_posted.map(Bytes::as_ref));
    let mut out = Vec::with_capacity(features.len());
    for (nth, feature) in features.iter().enumerate() {
        let body_crs = extract_geojson_crs(feature).map_err(|e| engine_error(&e.into()))?;
        let (mask, mut wgs_b) = PolygonMask::from_geojson_in_crs(feature, pq.coord_crs.as_ref().or(body_crs.as_ref())).map_err(|e| engine_error(&e.into()))?;
        pad_degenerate_wgs84_bbox(&mut wgs_b);
        let per_win = query_window_items(pg, &rw, &feature["geometry"], rw.query.limits, part_grid(size, wgs_b), rw.query.lookup).await?;
        let (dw, dh) = aspect_preserving_dims(wgs_b, pq.max_size);
        let (out_w, out_h) = resolve_query_dims(dw, dh, pq.width, pq.height);
        let (selected, used, expr_descs) = composite_pg_windows_raster(
            ctx.engine, &pq, &rw, &per_win,
            &PgWindowRasterGrid { bbox: wgs_b, dst_crs: &CrsModel::Geographic, dst_epsg: 4326, out_w, out_h, poly_mask: None },
        ).await.map_err(|e| engine_error(&e))?;
        let stats = compute_temporal_feature_stats(&selected, &expr_descs, out_w, out_h, wgs_b, &mask, &stats_opts)
            .map_err(|e| engine_error(&e))?;
        out.push(build_statistics_feature(feature, posted.get(nth), stats, Some(used), false));
    }
    let mut resp = json_resp(StatusCode::OK, &build_statistics_response(out, single));
    resp.headers_mut().insert(CONTENT_TYPE, HeaderValue::from_static("application/geo+json"));
    Ok(resp)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_pgstac::PgStacConfig;
    use http_body_util::BodyExt;
    use std::collections::BTreeMap;

    fn lazy_pgstac() -> PgStac {
        let cfg = PgStacConfig::from_connection_string("postgres://user:pass@127.0.0.1:1/pgstac")
            .unwrap();
        PgStac::new(cfg).unwrap()
    }

    fn dummy_search_record(hash: &str) -> SearchRecord {
        SearchRecord {
            hash: hash.to_string(),
            search: json!({"collections": ["test-col"]}),
            where_clause: None,
            orderby: None,
            lastused: None,
            usecount: None,
            metadata: json!({"type": "mosaic"}),
        }
    }

    fn make_item(id: &str, assets: &[(&str, &str)], self_href: Option<&str>) -> MosaicItem {
        let mut map = BTreeMap::new();
        for (k, href) in assets {
            map.insert((*k).to_string(), json!({"href": href}));
        }
        MosaicItem {
            id: id.to_string(),
            collection: Some("col".to_string()),
            bbox: Some([0.0, 0.0, 1.0, 1.0]),
            assets: map,
            self_href: self_href.map(str::to_string),
        }
    }

    fn make_plan(dt: &str, selection: Selection) -> WindowPlan {
        WindowPlan {
            range: DatetimeRange::parse(dt).unwrap(),
            selection,
            search: Arc::new(dummy_search_record("h")),
        }
    }

    async fn resp_body_string(resp: Resp) -> String {
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        String::from_utf8_lossy(&bytes).into_owned()
    }

    #[test]
    fn build_window_scenes_preserves_selections_caps_items_and_handles_strict_and_forbidden() {
        let plans = vec![
            make_plan("2024-01-01T00:00:00Z/2024-01-31T00:00:00Z", Selection::First),
            make_plan("2024-06-01T00:00:00Z/2024-06-30T00:00:00Z", Selection::Median),
        ];
        let w1 = Arc::new(vec![
            make_item("i1", &[("red", "https://example.com/r1.tif")], None),
            make_item("i2", &[("red", "https://example.com/r2.tif")], None),
            make_item("i3", &[("red", "https://example.com/r3.tif")], None),
        ]);
        let w2 = Arc::new(vec![
            make_item("j1", &[("red", "https://example.com/j1.tif")], None),
            make_item("j2", &[("blue", "https://example.com/j2.tif")], None),
        ]);
        let assets = vec!["red".to_string()];

        // Non-strict mode skips items missing the requested asset and caps each window to per_win_cap.
        let scenes = build_window_scenes(&plans, &[Arc::clone(&w1), Arc::clone(&w2)], &assets, 2, false)
            .unwrap();
        assert_eq!(scenes.len(), 2);
        assert_eq!(scenes[0].selection, Selection::First);
        assert_eq!(scenes[0].scenes.len(), 2);
        assert_eq!(scenes[0].scenes[0].0, "col/i1");
        assert_eq!(scenes[0].scenes[1].0, "col/i2");
        assert_eq!(scenes[1].selection, Selection::Median);
        assert_eq!(scenes[1].scenes.len(), 1);
        assert_eq!(scenes[1].scenes[0].0, "col/j1");

        // Strict mode fails with BadRequest when an item lacks the requested asset.
        let err_strict = build_window_scenes(&plans, &[w1, w2], &assets, 5, true).unwrap_err();
        assert!(
            matches!(err_strict, EngineError::BadRequest(ref msg) if msg.contains("missing requested asset")),
            "expected BadRequest for missing asset, got {err_strict:?}"
        );

        // Remote self_href with local file:// asset href triggers Forbidden -> EngineError::Io(Forbidden).
        let forbidden_item = Arc::new(vec![make_item(
            "bad",
            &[("red", "file:///etc/passwd")],
            Some("https://example.com/stac/item.json"),
        )]);
        let err_forbidden = build_window_scenes(&plans[..1], &[forbidden_item], &assets, 5, false)
            .unwrap_err();
        assert!(
            matches!(
                err_forbidden,
                EngineError::Io(cogzilla_tiler::deps::io::IoError::Forbidden(_))
            ),
            "expected IoError::Forbidden, got {err_forbidden:?}"
        );
    }

    #[tokio::test]
    async fn resolve_pg_windows_validates_rescale_quality_expr_and_expression_before_db() {
        let pg = lazy_pgstac();
        let rec = dummy_search_record("abc123");

        // 1. Percentile / auto rescale is rejected before any DB query.
        let raw = "datetime_a=2024-01-01/2024-01-31&datetime_b=2024-06-01/2024-06-30&assets=red&expression=t2_b1-t1_b1&rescale=auto";
        let pq = crate::http::query::parse_query(Some(raw));
        let pairs = super::super::query_pairs(raw);
        let resp = resolve_pg_windows(&pg, &rec, &pq, &pairs).await.err().unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        assert!(resp_body_string(resp).await.contains("rescale=auto"));

        // 2. Per-window quality_high without quality_expr is rejected.
        let raw = "datetime_a=2024-01-01/2024-01-31&datetime_b=2024-06-01/2024-06-30&assets=red&expression=t2_b1-t1_b1&pixel_selection_b=quality_high";
        let pq = crate::http::query::parse_query(Some(raw));
        let pairs = super::super::query_pairs(raw);
        let resp = resolve_pg_windows(&pg, &rec, &pq, &pairs).await.err().unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        assert!(resp_body_string(resp).await.contains("quality_expr"));

        // 3. Missing ?expression= is rejected.
        let raw = "datetime_a=2024-01-01/2024-01-31&datetime_b=2024-06-01/2024-06-30&assets=red";
        let pq = crate::http::query::parse_query(Some(raw));
        let pairs = super::super::query_pairs(raw);
        let resp = resolve_pg_windows(&pg, &rec, &pq, &pairs).await.err().unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        assert!(resp_body_string(resp).await.contains("requires ?expression="));

        // 4. Out-of-range epoch reference in expression (t3_b1 with only 2 windows) is rejected.
        let raw = "datetime_a=2024-01-01/2024-01-31&datetime_b=2024-06-01/2024-06-30&assets=red&expression=t3_b1-t1_b1";
        let pq = crate::http::query::parse_query(Some(raw));
        let pairs = super::super::query_pairs(raw);
        let resp = resolve_pg_windows(&pg, &rec, &pq, &pairs).await.err().unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn handle_pgstac_temporal_mosaic_validates_routes_and_params_offline() {
        let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
        let pg = Arc::new(lazy_pgstac());
        let rec = dummy_search_record("abc123");

        let dispatch = |rest: &[&str], raw_query: &str, body: Option<&Bytes>| {
            let engine = Arc::clone(&engine);
            let pg = Arc::clone(&pg);
            let rec = rec.clone();
            let rest_owned: Vec<String> = rest.iter().map(|s| (*s).to_string()).collect();
            let raw_owned = raw_query.to_string();
            let body_owned = body.cloned();
            async move {
                let pairs = super::super::query_pairs(&raw_owned);
                let ctx = Ctx {
                    engine: &engine,
                    host: "http://localhost:8080",
                    forwarded_prefix: "",
                    path: "/searches/abc123",
                    raw_query: &raw_owned,
                    query_pairs: &pairs,
                    if_none_match: None,
                    only: None,
                };
                let rest_refs: Vec<&str> = rest_owned.iter().map(String::as_str).collect();
                let pq = crate::http::query::parse_query(Some(&raw_owned));
                handle_pgstac_temporal_mosaic(
                    &ctx,
                    &pg,
                    &PgTemporalMosaicReq {
                        base: "/searches/abc123",
                        rec: &rec,
                        rest: &rest_refs,
                        body: body_owned.as_ref(),
                        as_posted: body_owned.as_ref(),
                    },
                    pq,
                    &pairs,
                )
                .await
            }
        };

        // Unknown subroute -> 404.
        let r = dispatch(&["unknown"], "", None).await;
        assert_eq!(r.status(), StatusCode::NOT_FOUND);

        // Point route: missing comma -> 404; non-numeric coordinates -> 422; bad resampling -> 422.
        let r = dispatch(&["point", "not_a_coord"], "", None).await;
        assert_eq!(r.status(), StatusCode::NOT_FOUND);

        let r = dispatch(&["point", "abc,def"], "", None).await;
        assert_eq!(r.status(), StatusCode::UNPROCESSABLE_ENTITY);

        let r = dispatch(&["point", "10.0,20.0"], "resampling=not_a_kernel", None).await;
        assert_eq!(r.status(), StatusCode::UNPROCESSABLE_ENTITY);

        // Tile route: unknown TMS -> 422; bad y -> 422; unsupported ext -> 422; bad z -> 422; out-of-bounds -> 204.
        let r = dispatch(&["tiles", "NoSuchTMS", "0", "0", "0.png"], "", None).await;
        assert_eq!(r.status(), StatusCode::UNPROCESSABLE_ENTITY);

        let r = dispatch(&["tiles", "WebMercatorQuad", "0", "0", "bad.png"], "", None).await;
        assert_eq!(r.status(), StatusCode::UNPROCESSABLE_ENTITY);

        let r = dispatch(&["tiles", "WebMercatorQuad", "0", "0", "0.gif"], "", None).await;
        assert_eq!(r.status(), StatusCode::UNPROCESSABLE_ENTITY);

        let r = dispatch(&["tiles", "WebMercatorQuad", "badz", "0", "0.png"], "", None).await;
        assert_eq!(r.status(), StatusCode::UNPROCESSABLE_ENTITY);

        let r = dispatch(&["tiles", "WebMercatorQuad", "0", "99", "0.png"], "", None).await;
        assert_eq!(r.status(), StatusCode::NO_CONTENT);

        // BBox route: malformed bbox -> 404; missing format extension -> 422; unsupported format -> 422.
        let r = dispatch(&["bbox", "not_a_bbox"], "", None).await;
        assert_eq!(r.status(), StatusCode::NOT_FOUND);

        let r = dispatch(&["bbox", "0,0,1,1"], "", None).await;
        assert_eq!(r.status(), StatusCode::UNPROCESSABLE_ENTITY);

        let r = dispatch(&["bbox", "0,0,1,1.gif"], "", None).await;
        assert_eq!(r.status(), StatusCode::UNPROCESSABLE_ENTITY);

        // Feature route: missing body -> 422.
        let r = dispatch(&["feature.png"], "", None).await;
        assert_eq!(r.status(), StatusCode::UNPROCESSABLE_ENTITY);

        // Statistics route: non-4326 coord_crs -> 400; rescale=auto with colormap_name stripped -> 400.
        let r = dispatch(&["statistics"], "coord_crs=epsg:3857", None).await;
        assert_eq!(r.status(), StatusCode::BAD_REQUEST);
        assert!(resp_body_string(r).await.contains("not supported on pgSTAC mosaic routes"));

        let r = dispatch(
            &["statistics"],
            "datetime_a=2024-01-01/2024-01-31&datetime_b=2024-06-01/2024-06-30&assets=red&expression=t2_b1-t1_b1&colormap_name=viridis&rescale=auto",
            None,
        )
        .await;
        assert_eq!(r.status(), StatusCode::BAD_REQUEST);
        assert!(resp_body_string(r).await.contains("rescale=auto"));
    }

    #[tokio::test]
    async fn handle_pgstac_temporal_mosaic_rejects_algorithm_offline() {
        let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
        let pg = lazy_pgstac();
        let rec = dummy_search_record("abc123");
        let raw_query = "datetime_a=2024-01-01/2024-01-31&datetime_b=2024-06-01/2024-06-30&assets=red&expression=t2_b1-t1_b1&algorithm=hillshade";
        let pairs = super::super::query_pairs(raw_query);
        let ctx = Ctx {
            engine: &engine,
            host: "http://localhost:8080",
            forwarded_prefix: "",
            path: "/searches/abc123",
            raw_query,
            query_pairs: &pairs,
            if_none_match: None,
            only: None,
        };
        let pq = crate::http::query::parse_query(Some(raw_query));
        let resp = handle_pgstac_temporal_mosaic(
            &ctx,
            &pg,
            &PgTemporalMosaicReq {
                base: "/searches/abc123",
                rec: &rec,
                rest: &["tiles", "WebMercatorQuad", "0", "0", "0.png"],
                body: None,
                as_posted: None,
            },
            pq,
            &pairs,
        )
        .await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        assert!(resp_body_string(resp).await.contains("algorithm is not supported"));
    }
}
