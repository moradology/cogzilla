//! Dual/multi-window temporal mosaic composite differencing (#800).

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_catalog::catalog::DatetimeRange;
use cogzilla_kernel::pixel_selection::{Selected, Selection};
use cogzilla_kernel::OutputFormat;
use cogzilla_pgstac::mosaic_meta::{
    build_statistics_feature, build_statistics_response, collect_window_hrefs,
    extract_window_scenes, query_temporal_window_items, register_temporal_windows,
};
use cogzilla_pgstac::{Lookup, MosaicItem, PgStac, SampleGrid, SearchLimits, SearchRecord};
use cogzilla_proj::{CrsModel, TileCoord, tile_bounds_3857};
use cogzilla_raster::SampleType;
use cogzilla_tiler::pgstac_ops::{
    TemporalRasterParams, TemporalWindowScenes, composite_windows_point, composite_windows_raster,
    compute_temporal_feature_stats, encode_raw_f32_or_npy, pad_degenerate_wgs84_bbox,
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
use crate::http::format::wrap_geotiff_fmt;
use crate::http::geo::reproject_wgs84_bounds;
use crate::http::ogc::{build_stats_options, build_tile_request};
use crate::http::parsing::{parse_ext_format, parse_y_scale_ext, reads_whole_numbers, resolve_query_dims};
use crate::http::query::ParsedQuery;
use crate::http::responses::{attach_tile_geo_headers, to_http_response_cached};
use crate::stats::{PolygonMask, encode_rgba_output_colour, extract_geojson_crs};

use cogzilla_pgstac::query_params::{error_parameter, extract_posted_geometries, parse_feature_or_fc_capped};
use super::search::asset_hrefs;
use super::stats::stats_options;
use super::tile::checked_tile_side;
use super::validation::{
    MosaicQuery, check_coord_crs, check_mosaic_query, format_error, in_degrees, parse_limits,
    parse_lookup, part_grid, part_size_from_query, path_size, point_coords, point_query_error,
    render_query_error, tile_bounds_error, tile_grid,
};
use super::{
    Ctx, MAX_SCENES_PER_POINT, MAX_SCENES_PER_TILE, bad_request, bbox_polygon, db_error, detail,
    engine_error, invalid_param, item_name, json_resp, no_content, parse_bbox4,
    per_window_scene_cap, placed, placed_as, query_value,
};

struct WindowPlan {
    range: DatetimeRange,
    selection: Selection,
    search_hash: String,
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
    if pq.pixel_selection == Selection::First
        && [pq.pixel_selection_a, pq.pixel_selection_b, pq.pixel_selection_c, pq.pixel_selection_d]
            .into_iter()
            .flatten()
            .any(Selection::requires_quality_expr)
        && pq.quality_expr.is_none()
    {
        return Err(detail(StatusCode::BAD_REQUEST, "pixel_selection=quality_high/quality_low requires ?quality_expr=..."));
    }
    let windows = pq.temporal_windows().map_err(|e| engine_error(&e))?;
    let query = check_mosaic_query(pq, pairs)?;
    let expr_raw = pq.expr_raw.as_deref().ok_or_else(|| {
        bad_request("dual-window mosaic differencing requires ?expression= (e.g. t2_b1-t1_b1)".into())
    })?;
    let (mode, referenced_epochs) =
        crate::stac::inspect_temporal_window_expr(expr_raw, windows.len()).map_err(|e| engine_error(&e))?;
    let asset_names: Vec<String> = query.assets.iter().map(|a| a.name.clone()).collect();
    let dts: Vec<&str> = windows.iter().map(|w| w.datetime.as_str()).collect();
    let hashes = register_temporal_windows(pg, rec, &dts).await.map_err(|e| db_error(&e))?;
    let plans = windows
        .into_iter()
        .zip(hashes)
        .map(|(w, search_hash)| {
            Ok(WindowPlan {
                range: DatetimeRange::parse(&w.datetime).map_err(bad_request)?,
                selection: w.pixel_selection.unwrap_or(pq.pixel_selection),
                search_hash,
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
    let win_specs: Vec<(String, bool)> =
        rw.plans.iter().map(|p| (p.search_hash.clone(), p.selection == Selection::First)).collect();
    let is_inter = rw.mode == crate::stac::EpochFootprintMode::Intersection;
    query_temporal_window_items(
        pg, &win_specs, geometry, base_limits, &rw.asset_names, grid, lookup, is_inter, &rw.referenced_epochs,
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
            cogzilla_pgstac::query_params::ParamError::Forbidden(msg) => {
                EngineError::Io(cogzilla_io::IoError::Forbidden(msg))
            }
            other => EngineError::BadRequest(other.to_string()),
        })?;
    Ok(plans.iter().zip(raw).map(|(p, scenes)| TemporalWindowScenes { selection: p.selection, scenes }).collect())
}

#[allow(clippy::too_many_arguments)]
async fn composite_pg_windows_raster(
    engine: &TileEngine,
    pq: &ParsedQuery,
    rw: &ResolvedWindows,
    per_win_items: &[Arc<Vec<MosaicItem>>],
    bbox: [f64; 4],
    dst_crs: &CrsModel,
    dst_epsg: u16,
    out_w: u32,
    out_h: u32,
    poly_mask: Option<&PolygonMask>,
) -> Result<(Selected, Vec<String>, Vec<String>), EngineError> {
    let per_win_cap = per_window_scene_cap(MAX_SCENES_PER_TILE, rw.plans.len());
    let windows = build_window_scenes(&rw.plans, per_win_items, &rw.asset_names, per_win_cap, true)?;
    let params = TemporalRasterParams {
        assets: &rw.query.assets, asset_names: &rw.asset_names, bidx: &pq.bidx, expr_raw: &rw.expr_raw,
        resampling: rw.query.resampling, reproject: rw.query.reproject, quality_expr: rw.query.quality_expr.as_deref(),
        nodata: pq.nodata.map(|v| v as f32), unscale: pq.unscale, bbox, dst_crs, dst_epsg, out_w, out_h, poly_mask,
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

#[allow(clippy::too_many_arguments)]
fn encode_pg_output(
    selected: Selected,
    w: u32,
    h: u32,
    bbox: [f64; 4],
    epsg: u16,
    fmt: OutputFormat,
    ct: &'static str,
    auto_fmt: bool,
    pq: &ParsedQuery,
) -> Result<(Bytes, &'static str), EngineError> {
    if matches!(fmt, OutputFormat::RawF32 | OutputFormat::Npy) {
        let data = encode_raw_f32_or_npy(&selected.values, selected.bands, w, h, matches!(fmt, OutputFormat::Npy), pq.return_mask);
        return Ok((wrap_geotiff_fmt(data, ct, fmt, w, h, bbox, epsg, pq.return_mask, pq.geotiff_write_options()), ct));
    }
    if !(selected.bands == 1 || selected.bands == 3) {
        return Err(EngineError::BadRequest(format!("unsupported expression band count {} for visual output", selected.bands)));
    }
    let dummy_bands = cogzilla_tiler::RenderStyle::MultiBand { bands_1based: (1..=selected.bands as u16).collect() };
    let rgba = crate::http::mosaic_render::paint_selected(selected, (w as usize).saturating_mul(h as usize), &dummy_bands, pq, None)?;
    if auto_fmt {
        return Ok(crate::stats::encode_auto_image(w as usize, h as usize, &rgba, pq.jpeg_quality, pq.return_mask));
    }
    let enc = encode_rgba_output_colour(w as usize, h as usize, &Bytes::from(rgba), fmt, pq.return_mask);
    Ok(crate::http::array_resolve::finalize_image_output(enc, ct, fmt, false, w, h, bbox, epsg, pq.jpeg_quality, pq.return_mask, pq.geotiff_write_options()))
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn handle_pgstac_temporal_mosaic(
    ctx: &Ctx<'_>,
    pg: &PgStac,
    base: &str,
    rec: &SearchRecord,
    rest: &[&str],
    body: Option<&Bytes>,
    as_posted: Option<&Bytes>,
    pq: ParsedQuery,
    pairs: &[(String, String)],
) -> Resp {
    let res = match rest {
        ["point", coord] => handle_temporal_point(ctx, pg, rec, coord, &pq, pairs).await,
        ["tiles", tms, zs, xs, ys] => handle_temporal_tile(ctx, pg, base, rec, rest, tms, zs, xs, ys, pq, pairs).await,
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
        &rw.expr_raw, rw.query.quality_expr.as_deref(), pq.nodata.map(|v| v as f32), pq.unscale, lon, lat, rw.mode, per_win_cap,
    ).await.map_err(|e| engine_error(&e))?;
    let mut resp = json_resp(StatusCode::OK, &json!({ "coordinates": [x, y], "values": values, "band_names": band_names, "band_descriptions": band_descriptions }));
    attach_x_assets(&mut resp, &used);
    Ok(resp)
}

#[allow(clippy::too_many_arguments)]
async fn handle_temporal_tile(
    ctx: &Ctx<'_>, pg: &PgStac, base: &str, rec: &SearchRecord, rest: &[&str],
    tms: &str, zs: &str, xs: &str, ys: &str, pq: ParsedQuery, pairs: &[(String, String)],
) -> Result<Resp, Resp> {
    if let Some(r) = tile_bounds_error(pairs).or_else(|| render_query_error(pairs)) { return Err(r); }
    let tms_def = cogzilla_tms::lookup_tms(tms)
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
    let _ = ctx.engine.store.ensure_uris_fresh(&collect_window_hrefs(&per_win, &rw.asset_names, per_win_cap)).await;
    ctx.engine.sync_tile_cache_epoch();

    let sig_entries: Vec<_> = rw.plans.iter().zip(&per_win)
        .map(|(p, items)| (p.range.normalized_key(), p.selection.name().into_owned(), items.iter().map(item_name).collect()))
        .collect();
    let cache_key = format!("pgstac_twin:{base}:{}?{}|[{}]", rest.join("/"), ctx.raw_query, temporal_window_cache_sig(&sig_entries));
    let auto_fmt = ext.is_empty() && pq.format_param.is_none();
    let used_out = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
    let used_in = Arc::clone(&used_out);
    let dim = (side as f32 + 2.0 * pq.buffer).round() as u32;
    let (pq_c, engine) = (pq.clone(), Arc::clone(ctx.engine));

    let cached = engine.tile_cache.get_or_render(cache_key, || async {
        let mut pq_fmt = pq_c.clone();
        (pq_fmt.expr_raw, pq_fmt.algorithm) = (None, None);
        let (treq, ct) = build_tile_request(Some(&engine), TileCoord { z: tg.z, x: tg.x, y: tg.y }, scale, (!ext.is_empty()).then_some(ext), &pq_fmt, 1, SampleType::Float32, false, None)?;
        let (selected, used, _) = composite_pg_windows_raster(&engine, &pq_c, &rw, &per_win, tg.buf_bbox, &tg.dst_crs, tms_def.epsg, dim, dim, None).await?;
        if let Ok(mut g) = used_in.lock() { *g = used; }
        let fmt = if ct == crate::http::format::GEOTIFF_CONTENT_TYPE { OutputFormat::RawF32 } else { treq.format };
        encode_pg_output(selected, dim, dim, tg.buf_bbox, tms_def.epsg, fmt, ct, auto_fmt, &pq_c)
    }).await;

    let mut resp = to_http_response_cached(ctx.engine, cached, ctx.if_none_match);
    if tms_def.id == "WebMercatorQuad" {
        attach_tile_geo_headers(&mut resp, tms, tg.z, tg.x, tg.y, scale, &pq);
        let (w, s, e, n) = tile_bounds_3857(TileCoord { z: tg.z, x: tg.x, y: tg.y });
        resp = placed(resp, [w, s, e, n], 3857);
    } else {
        resp = placed_as(resp, tg.buf_bbox, tms_def.epsg, None);
    }
    if resp.status() == StatusCode::OK {
        attach_x_assets(&mut resp, &used_out.lock().map(|g| g.clone()).unwrap_or_default());
    }
    Ok(resp)
}

async fn handle_temporal_part(
    ctx: &Ctx<'_>, pg: &PgStac, rec: &SearchRecord, rest: &[&str], body: Option<&Bytes>, pq: ParsedQuery, pairs: &[(String, String)],
) -> Result<Resp, Resp> {
    let (geom, raw_bbox, mask_opt, size, ext_opt) = match rest {
        ["bbox", seg] => {
            let (b, ext) = parse_bbox4(seg).ok_or_else(|| detail(StatusCode::NOT_FOUND, "Not Found"))?;
            (bbox_polygon(b), b, None, part_size_from_query(pairs)?, Some(ext.ok_or_else(|| invalid_param("path", "format", "missing image format"))?))
        }
        ["bbox", seg, dims] => {
            let Some((b, None)) = parse_bbox4(seg) else { return Err(detail(StatusCode::NOT_FOUND, "Not Found")); };
            let (size, ext) = path_size(dims, pairs)?;
            (bbox_polygon(b), b, None, size, ext)
        }
        [first, ..] if *first == "feature" || first.starts_with("feature.") => {
            let ext = first.strip_prefix("feature.");
            let (size, ext_opt) = if rest.len() == 2 { let (s, e) = path_size(rest[1], pairs)?; (s, e.or(ext)) } else { (part_size_from_query(pairs)?, ext) };
            let geojson = body.and_then(|b| serde_json::from_slice::<Value>(b).ok()).ok_or_else(|| invalid_param("body", "body", "Input should be valid GeoJSON"))?;
            let body_crs = extract_geojson_crs(&geojson).map_err(|e| engine_error(&e.into()))?;
            let (mask, wgs_b) = PolygonMask::from_geojson_in_crs(&geojson, pq.coord_crs.as_ref().or(body_crs.as_ref())).map_err(|e| engine_error(&e.into()))?;
            (geojson["geometry"].clone(), wgs_b, pq.shape_mask.then_some(mask), size, ext_opt)
        }
        _ => return Err(detail(StatusCode::NOT_FOUND, "Not Found")),
    };
    if let Some(r) = render_query_error(pairs) { return Err(r); }
    let ext = ext_opt.or(pq.format_param.as_deref()).unwrap_or("png");
    let (fmt, ct) = parse_ext_format(ext, pq.webp_quality, pq.jpeg_quality).map_err(|e| engine_error(&e))?;
    let rw = resolve_pg_windows(pg, rec, &pq, pairs).await?;
    let (dst_crs, dst_epsg) = match query_value(pairs, "dst_crs") {
        Some(dst) => crate::http::parse_coord_crs_with_epsg(dst).map_err(|_| bad_request(format!("unsupported dst_crs '{dst}'")))?,
        None => (CrsModel::Geographic, 4326),
    };
    let out_bbox = if dst_epsg == 4326 { raw_bbox } else { reproject_wgs84_bounds(raw_bbox, &dst_crs).map_err(|e| engine_error(&e))? };
    let per_win = query_window_items(pg, &rw, &geom, rw.query.limits, part_grid(size, raw_bbox), rw.query.lookup).await?;
    let first_cog = per_win.iter().find_map(|items| items.first()).and_then(|it| asset_hrefs(it, rw.asset_names.iter().map(String::as_str)).ok()).and_then(|hs| hs.into_iter().next());
    let (out_w, out_h) = resolve_temporal_part_dims(&ctx.engine.tiler, first_cog.as_deref(), size, out_bbox, &dst_crs, || {
        let (dw, dh) = aspect_preserving_dims(out_bbox, pq.max_size);
        resolve_query_dims(dw, dh, pq.width, pq.height)
    }).await;
    let (selected, used, _) = composite_pg_windows_raster(ctx.engine, &pq, &rw, &per_win, out_bbox, &dst_crs, dst_epsg, out_w, out_h, mask_opt.as_ref()).await.map_err(|e| engine_error(&e))?;
    let eff_fmt = if ct == crate::http::format::GEOTIFF_CONTENT_TYPE { OutputFormat::RawF32 } else { fmt };
    let (bytes, ct) = encode_pg_output(selected, out_w, out_h, out_bbox, dst_epsg, eff_fmt, ct, false, &pq).map_err(|e| engine_error(&e))?;
    let mut resp = placed(crate::http::request_helpers::plain_resp(StatusCode::OK, bytes, ct), out_bbox, dst_epsg);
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
    let rw = resolve_pg_windows(pg, rec, &pq, &uncoloured).await?;
    let size = part_size_from_query(pairs)?;
    stats_options(pairs)?;
    let stats_opts = build_stats_options(&pq, false).map_err(|e| engine_error(&e))?;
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
        let (selected, used, expr_descs) = composite_pg_windows_raster(ctx.engine, &pq, &rw, &per_win, wgs_b, &CrsModel::Geographic, 4326, out_w, out_h, None).await.map_err(|e| engine_error(&e))?;
        let stats = compute_temporal_feature_stats(&selected, &expr_descs, out_w, out_h, wgs_b, &mask, &stats_opts);
        out.push(build_statistics_feature(feature, posted.get(nth), stats, Some(used), false));
    }
    let mut resp = json_resp(StatusCode::OK, &build_statistics_response(out, single));
    resp.headers_mut().insert(CONTENT_TYPE, HeaderValue::from_static("application/geo+json"));
    Ok(resp)
}
