//! Dual/multi-window temporal mosaic composite differencing (`datetime_a`..`datetime_d`,
//! `pixel_selection_a`..`pixel_selection_d`) for `#[cfg(feature = "pgstac")]` (`/searches/{id}/*`
//! and `/collections/{id}/*`) (#800).

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_kernel::OutputFormat;
use cogzilla_pgstac::{Lookup, MosaicItem, PgStac, SampleGrid, SearchLimits, SearchRecord};
use cogzilla_proj::{CrsModel, TileCoord, tile_bounds_3857};
use cogzilla_raster::SampleType;
use cogzilla_tiler::pgstac_ops::{
    TemporalRasterParams, TemporalWindowScenes, composite_windows_point, composite_windows_raster,
};
use hyper::header::{CONTENT_TYPE, HeaderValue};
use hyper::StatusCode;
use serde_json::{Value, json};

use cogzilla_catalog::catalog::DatetimeRange;
use crate::engine::{BandRequest, EngineError, TileEngine};
use cogzilla_catalog::pixel_selection::{Selected, Selection};
use crate::http::{
    ParsedQuery, Resp, apply_unscale_cogs, aspect_preserving_dims, attach_tile_geo_headers,
    attach_x_assets, build_stats_options, build_tile_request, parse_ext_format,
    parse_y_scale_ext, reads_whole_numbers, reproject_wgs84_bounds, resolve_query_dims,
    to_http_response_cached, wrap_geotiff_fmt,
};
use crate::stats::{PolygonMask, encode_rgba_output_colour, extract_geojson_crs};

use super::{
    Ctx, MAX_SCENES_PER_TILE, asset_hrefs, bad_request, bbox_polygon, check_coord_crs,
    check_mosaic_query, db_error, detail, engine_error, format_error, in_degrees, invalid_param,
    item_name, json_resp, no_content, parse_bbox4, parse_limits, parse_tms_addr, parse_zxy,
    part_dims, part_grid, part_size_from_query, path_size, placed, placed_as, point_coords,
    point_query_error, query_value, render_query_error, stats_options, tile_bounds_error,
    tile_grid, tile_polygon, tms_tile_polygon, warped_resolution_crs,
};

struct WindowPlan {
    range: DatetimeRange,
    selection: Selection,
    search_hash: String,
}

async fn resolve_pg_windows(
    pg: &PgStac,
    rec: &SearchRecord,
    pq: &ParsedQuery,
    pairs: &[(String, String)],
) -> Result<(Vec<WindowPlan>, String, crate::stac::EpochFootprintMode, Vec<usize>, Vec<String>, super::MosaicQuery), Resp> {
    if pq.has_percentile_rescale() {
        return Err(detail(
            StatusCode::BAD_REQUEST,
            "rescale=auto / percentile rescale is not supported on multi-scene pgSTAC mosaic routes; supply numeric min,max",
        ));
    }
    if pq.pixel_selection == Selection::First
        && [
            pq.pixel_selection_a,
            pq.pixel_selection_b,
            pq.pixel_selection_c,
            pq.pixel_selection_d,
        ]
        .into_iter()
        .flatten()
        .any(Selection::requires_quality_expr)
        && pq.quality_expr.is_none()
    {
        return Err(detail(
            StatusCode::BAD_REQUEST,
            "pixel_selection=quality_high/quality_low requires ?quality_expr=...",
        ));
    }
    let windows = pq.temporal_windows().map_err(|e| engine_error(&e))?;
    let query = check_mosaic_query(pq, pairs)?;
    let expr_raw = pq.expr_raw.as_deref().ok_or_else(|| {
        bad_request("dual-window mosaic differencing requires ?expression= (e.g. t2_b1-t1_b1)".into())
    })?;
    let (mode, referenced_epochs) =
        crate::stac::inspect_temporal_window_expr(expr_raw, windows.len())
            .map_err(|e| engine_error(&e))?;

    let asset_names: Vec<String> = query.assets.iter().map(|a| a.name.clone()).collect();
    let base_search = rec.search.as_object().cloned().unwrap_or_default();
    let mut plans = Vec::with_capacity(windows.len());
    for win in windows {
        let range = DatetimeRange::parse(&win.datetime).map_err(bad_request)?;
        let sel = win.pixel_selection.unwrap_or(pq.pixel_selection);
        let mut s_obj = base_search.clone();
        s_obj.insert("datetime".into(), Value::String(win.datetime.clone()));
        let key = format!("twin|{}|{}", rec.hash, win.datetime);
        let win_rec = pg
            .register_search_cached(&key, &Value::Object(s_obj), &rec.metadata)
            .await
            .map_err(|e| db_error(&e))?;
        plans.push(WindowPlan {
            range,
            selection: sel,
            search_hash: win_rec.hash.clone(),
        });
    }

    Ok((
        plans,
        expr_raw.to_string(),
        mode,
        referenced_epochs,
        asset_names,
        query,
    ))
}

#[allow(clippy::too_many_arguments)]
async fn query_window_items(
    ctx: &Ctx<'_>,
    pg: &PgStac,
    plans: &[WindowPlan],
    geometry: &Value,
    base_limits: SearchLimits,
    asset_names: &[String],
    grid: Option<SampleGrid>,
    lookup: Lookup,
    mode: crate::stac::EpochFootprintMode,
    referenced_epochs: &[usize],
) -> Result<Vec<Arc<Vec<MosaicItem>>>, Resp> {
    let mut per_win = Vec::with_capacity(plans.len());
    for plan in plans {
        let items = match ctx.engine.pgstac() {
            Some(pg_arc) => super::PgStacCatalog::new(
                Arc::clone(pg_arc),
                &plan.search_hash,
                base_limits,
                lookup,
            )
            .with_geometry_wgs84(geometry.clone())
            .with_assets_hint(asset_names.to_vec())
            .with_compositing_constraints(plan.selection, false)
            .query_items_pg([0.0; 4], asset_names, grid)
            .await
            .map_err(|e| db_error(&e))?,
            None => {
                let mut lim = base_limits;
                let win_grid = if plan.selection == Selection::First {
                    grid
                } else {
                    lim.exitwhenfull = false;
                    lim.skipcovered = false;
                    None
                };
                pg.items_for_pixels(
                    geometry,
                    &plan.search_hash,
                    lim,
                    asset_names,
                    win_grid,
                    lookup,
                )
                .await
                .map_err(|e| db_error(&e))?
            }
        };
        per_win.push(items);
    }

    let empty = match mode {
        crate::stac::EpochFootprintMode::Intersection => referenced_epochs
            .iter()
            .any(|&ep| per_win.get(ep - 1).is_none_or(|v| v.is_empty())),
        crate::stac::EpochFootprintMode::Union => referenced_epochs
            .iter()
            .all(|&ep| per_win.get(ep - 1).is_none_or(|v| v.is_empty())),
    };
    if empty {
        return Err(no_content());
    }
    Ok(per_win)
}

fn build_window_scenes(
    plans: &[WindowPlan],
    per_win_items: &[Arc<Vec<MosaicItem>>],
    asset_names: &[String],
    strict_assets: bool,
) -> Result<Vec<TemporalWindowScenes>, EngineError> {
    let mut windows = Vec::with_capacity(plans.len());
    for (plan, items) in plans.iter().zip(per_win_items) {
        let mut scenes = Vec::with_capacity(items.len().min(MAX_SCENES_PER_TILE));
        for item in items.iter().take(MAX_SCENES_PER_TILE) {
            match asset_hrefs(item, asset_names.iter().map(String::as_str)) {
                Ok(hrefs) => scenes.push((item_name(item), hrefs)),
                Err(_) if strict_assets => {
                    return Err(EngineError::BadRequest(format!(
                        "missing requested asset on item '{}'",
                        item_name(item)
                    )));
                }
                Err(_) => continue,
            }
        }
        windows.push(TemporalWindowScenes {
            selection: plan.selection,
            scenes,
        });
    }
    Ok(windows)
}

#[allow(clippy::too_many_arguments)]
async fn composite_pg_windows_raster(
    engine: &TileEngine,
    pq: &ParsedQuery,
    query: &super::MosaicQuery,
    plans: &[WindowPlan],
    per_win_items: &[Arc<Vec<MosaicItem>>],
    expr_raw: &str,
    asset_names: &[String],
    bbox: [f64; 4],
    dst_crs: &CrsModel,
    dst_epsg: u16,
    out_w: u32,
    out_h: u32,
    poly_mask: Option<&PolygonMask>,
) -> Result<(Selected, Vec<String>, Vec<String>), EngineError> {
    let windows = build_window_scenes(plans, per_win_items, asset_names, true)?;
    let params = TemporalRasterParams {
        assets: &query.assets,
        asset_names,
        bidx: &pq.bidx,
        expr_raw,
        resampling: query.resampling,
        reproject: query.reproject,
        quality_expr: query.quality_expr.as_deref(),
        nodata: pq.nodata,
        unscale: pq.unscale,
        bbox,
        dst_crs,
        dst_epsg,
        out_w,
        out_h,
        poly_mask,
        max_scenes_per_tile: MAX_SCENES_PER_TILE,
    };
    composite_windows_raster(
        &engine.tiler,
        &windows,
        &params,
        |req, cogs| apply_unscale_cogs(req, cogs, None),
        |req, st| reads_whole_numbers(pq.unscale, req, st),
    )
    .await
    .map_err(EngineError::from)
}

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
    let n_px = (w as usize).saturating_mul(h as usize);
    let out_nb = selected.bands as u16;
    if matches!(fmt, OutputFormat::RawF32 | OutputFormat::Npy) {
        let mut out = bytes::BytesMut::with_capacity(selected.values.len() * 4);
        for v in &selected.values {
            out.extend_from_slice(&v.to_le_bytes());
        }
        let raw = out.freeze();
        let data = if matches!(fmt, OutputFormat::Npy) {
            cogzilla_kernel::wrap_raw_f32_as_npy_with_mask(
                raw,
                selected.bands,
                w,
                h,
                pq.return_mask,
            )
        } else {
            raw
        };
        return Ok((
            wrap_geotiff_fmt(
                data,
                ct,
                fmt,
                w,
                h,
                bbox,
                epsg,
                pq.return_mask,
                pq.geotiff_write_options(),
            ),
            ct,
        ));
    }
    if !(selected.bands == 1 || selected.bands == 3) {
        return Err(EngineError::BadRequest(format!(
            "unsupported expression band count {} for visual output",
            selected.bands
        )));
    }
    let dummy_bands = BandRequest::MultiBand {
        bands_1based: (1..=out_nb).collect(),
    };
    let rgba = crate::http::paint_selected(selected, n_px, &dummy_bands, pq, None)?;
    if auto_fmt {
        return Ok(crate::http::encode_auto_image(
            w as usize,
            h as usize,
            &rgba,
            pq.jpeg_quality,
            pq.return_mask,
        ));
    }
    let raw_rgba = Bytes::from(rgba);
    let enc = encode_rgba_output_colour(
        w as usize,
        h as usize,
        &raw_rgba,
        fmt,
        pq.return_mask,
    );
    Ok(crate::http::finalize_image_output(
        enc,
        ct,
        fmt,
        false,
        w,
        h,
        bbox,
        epsg,
        pq.jpeg_quality,
        pq.return_mask,
        pq.geotiff_write_options(),
    ))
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
    if let ["point", coord] = rest {
        let (x, y) = match point_coords(coord) {
            Ok(xy) => xy,
            Err(r) => return r,
        };
        if let Some(r) = point_query_error(pairs) {
            return r;
        }
        let (lon, lat) = match in_degrees(&pq, pairs, x, y) {
            Ok(ll) => ll,
            Err(r) => return r,
        };
        let limits = match parse_limits(pairs) {
            Ok(mut l) => {
                l.exitwhenfull = false;
                l.skipcovered = false;
                l
            }
            Err(r) => return r,
        };
        let lookup = match super::parse_lookup(pairs) {
            Ok(l) => l,
            Err(r) => return r,
        };
        let (plans, expr_raw, mode, referenced_epochs, asset_names, query) =
            match resolve_pg_windows(pg, rec, &pq, pairs).await {
                Ok(v) => v,
                Err(r) => return r,
            };
        let point = json!({ "type": "Point", "coordinates": [lon, lat] });
        let per_win_items = match query_window_items(
            ctx,
            pg,
            &plans,
            &point,
            limits,
            &asset_names,
            None,
            lookup,
            mode,
            &referenced_epochs,
        )
        .await
        {
            Ok(v) => v,
            Err(r) => return r,
        };

        let windows = match build_window_scenes(&plans, &per_win_items, &asset_names, false) {
            Ok(w) => w,
            Err(e) => return engine_error(&e.into()),
        };
        let (out_vals, names, descs, used_assets) = match composite_windows_point(
            &ctx.engine.tiler,
            &windows,
            &query.assets,
            &asset_names,
            query.asset_as_band,
            &expr_raw,
            query.quality_expr.as_deref(),
            pq.nodata,
            pq.unscale,
            lon,
            lat,
            mode,
            MAX_SCENES_PER_TILE,
        )
        .await
        {
            Ok(v) => v,
            Err(e) => return engine_error(&e.into()),
        };
        let mut resp = json_resp(
            StatusCode::OK,
            &json!({
                "coordinates": [x, y],
                "values": out_vals,
                "band_names": names,
                "band_descriptions": descs,
            }),
        );
        attach_x_assets(&mut resp, &used_assets);
        return resp;
    }

    if let ["tiles", tms, zs, xs, ys] = rest {
        if let Some(r) = tile_bounds_error(pairs) {
            return r;
        }
        if let Some(r) = render_query_error(pairs) {
            return r;
        }
        let Some(tms_def) = cogzilla_tms::lookup_tms(tms) else {
            return invalid_param(
                "path",
                "tileMatrixSetId",
                "Input should be a supported TileMatrixSet",
            );
        };
        let Some((y, scale, ext_opt)) = parse_y_scale_ext(ys) else {
            return invalid_param("path", "y", "Input should be a valid integer");
        };
        if scale.is_some_and(|s| !(1..=8).contains(&s)) {
            return bad_request("a tile's scale is from @1x to @8x".into());
        }
        let ext = if ys.contains('.') {
            ext_opt.unwrap_or("")
        } else {
            ""
        };
        if let Some(r) = format_error(Some(ext)) {
            return r;
        }
        let (z, x, y, geom, buf_bbox, dst_crs) = if tms_def.id == "WebMercatorQuad" {
            let coord = match parse_zxy(zs, xs, y) {
                Ok(Some(c)) => c,
                Ok(None) => return no_content(),
                Err(r) => return r,
            };
            let side = scale.map_or(pq.tile_size, |s| s * 256);
            let bbox = if pq.buffer > 0.0 {
                crate::http::web_mercator_buffered_3857_bbox(coord.z, coord.x, coord.y, pq.buffer, side)
            } else {
                let (w, s, e, n) = tile_bounds_3857(coord);
                [w, s, e, n]
            };
            (
                coord.z,
                coord.x,
                coord.y,
                tile_polygon(coord),
                bbox,
                CrsModel::Epsg3857,
            )
        } else {
            let addr = match parse_tms_addr(tms_def, zs, xs, y) {
                Ok(Some(a)) => a,
                Ok(None) => return no_content(),
                Err(r) => return r,
            };
            let Some(geom) = tms_tile_polygon(tms_def, addr) else {
                return no_content();
            };
            let side = scale.map_or(pq.tile_size, |s| s * 256);
            let Some(bbox) = tms_def.tile_bounds_for_matrix(addr.matrix, addr.x, addr.y, pq.buffer, side) else {
                return no_content();
            };
            let crs = match tms_def.crs_model() {
                Ok(c) => c,
                Err(e) => return engine_error(&e.into()),
            };
            (0, addr.x, addr.y, geom, bbox, crs)
        };
        let (plans, expr_raw, mode, referenced_epochs, asset_names, query) =
            match resolve_pg_windows(pg, rec, &pq, pairs).await {
                Ok(v) => v,
                Err(r) => return r,
            };
        let grid = tile_grid(scale, &pq);
        let per_win_items = match query_window_items(
            ctx,
            pg,
            &plans,
            &geom,
            query.limits,
            &asset_names,
            grid,
            query.lookup,
            mode,
            &referenced_epochs,
        )
        .await
        {
            Ok(v) => v,
            Err(r) => return r,
        };

        let mut all_hrefs = Vec::new();
        for items in &per_win_items {
            for it in items.iter().take(MAX_SCENES_PER_TILE) {
                if let Ok(hs) = asset_hrefs(it, asset_names.iter().map(String::as_str)) {
                    all_hrefs.extend(hs);
                }
            }
        }
        let _ = ctx.engine.store.ensure_uris_fresh(&all_hrefs).await;
        ctx.engine.sync_tile_cache_epoch();

        let win_sig: Vec<String> = plans
            .iter()
            .zip(&per_win_items)
            .enumerate()
            .map(|(i, (p, items))| {
                let ids: Vec<String> = items.iter().map(item_name).collect();
                format!(
                    "t{}:dt={}:ps={}:items=[{}]",
                    i + 1,
                    p.range.normalized_key(),
                    p.selection.name(),
                    ids.join(",")
                )
            })
            .collect();
        let cache_key = format!("pgstac_twin:{base}:{}?{}|[{}]", rest.join("/"), ctx.raw_query, win_sig.join(";"));
        let auto_fmt = ext.is_empty() && pq.format_param.is_none();
        let used_out = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let used_in = Arc::clone(&used_out);
        let side = scale.map_or(pq.tile_size, |s| s * 256);
        let dim = (side as f32 + 2.0 * pq.buffer).round() as u32;
        let pq_c = pq.clone();
        let engine = Arc::clone(ctx.engine);

        let cached = engine
            .tile_cache
            .get_or_render(cache_key, || async {
                let tile_coord = TileCoord { z, x, y };
                let mut pq_fmt = pq_c.clone();
                pq_fmt.expr_raw = None;
                pq_fmt.algorithm = None;
                let (treq, ct) = build_tile_request(
                    Some(&engine),
                    tile_coord,
                    scale,
                    (!ext.is_empty()).then_some(ext),
                    &pq_fmt,
                    1,
                    SampleType::Float32,
                    false,
                    None,
                )?;
                let (selected, used, _) = composite_pg_windows_raster(
                    &engine,
                    &pq_c,
                    &query,
                    &plans,
                    &per_win_items,
                    &expr_raw,
                    &asset_names,
                    buf_bbox,
                    &dst_crs,
                    tms_def.epsg,
                    dim,
                    dim,
                    None,
                )
                .await?;
                if let Ok(mut g) = used_in.lock() {
                    *g = used;
                }
                let fmt = if ct == crate::http::GEOTIFF_CONTENT_TYPE {
                    OutputFormat::RawF32
                } else {
                    treq.format
                };
                encode_pg_output(
                    selected,
                    dim,
                    dim,
                    buf_bbox,
                    tms_def.epsg,
                    fmt,
                    ct,
                    auto_fmt,
                    &pq_c,
                )
            })
            .await;

        let mut resp = to_http_response_cached(ctx.engine, cached, ctx.if_none_match);
        if tms_def.id == "WebMercatorQuad" {
            attach_tile_geo_headers(&mut resp, tms, z, x, y, scale, &pq);
            let (west, south, east, north) = tile_bounds_3857(TileCoord { z, x, y });
            resp = placed(resp, [west, south, east, north], 3857);
        } else {
            resp = placed_as(resp, buf_bbox, tms_def.epsg, None);
        }
        if resp.status() == StatusCode::OK {
            let used = used_out.lock().map(|g| g.clone()).unwrap_or_default();
            attach_x_assets(&mut resp, &used);
        }
        return resp;
    }

    if matches!(rest, ["bbox", ..] | [_, ..] if rest[0] == "bbox" || rest[0] == "feature" || rest[0].starts_with("feature.")) {
        let (geom, raw_bbox, mask_opt, size, ext_opt) = match rest {
            ["bbox", seg] => {
                let Some((b, ext)) = parse_bbox4(seg) else {
                    return detail(StatusCode::NOT_FOUND, "Not Found");
                };
                let Some(ext) = ext else {
                    return invalid_param("path", "format", "missing image format");
                };
                let size = match part_size_from_query(pairs) {
                    Ok(s) => s,
                    Err(r) => return r,
                };
                (bbox_polygon(b), b, None, size, Some(ext))
            }
            ["bbox", seg, dims] => {
                let Some((b, None)) = parse_bbox4(seg) else {
                    return detail(StatusCode::NOT_FOUND, "Not Found");
                };
                let (size, ext) = match path_size(dims, pairs) {
                    Ok(p) => p,
                    Err(r) => return r,
                };
                (bbox_polygon(b), b, None, size, ext)
            }
            [first, ..] if *first == "feature" || first.starts_with("feature.") => {
                let ext = first.strip_prefix("feature.");
                let (size, ext_opt) = if rest.len() == 2 {
                    match path_size(rest[1], pairs) {
                        Ok((s, e)) => (s, e.or(ext)),
                        Err(r) => return r,
                    }
                } else {
                    match part_size_from_query(pairs) {
                        Ok(s) => (s, ext),
                        Err(r) => return r,
                    }
                };
                let Some(geojson) = body.and_then(|b| serde_json::from_slice::<Value>(b).ok()) else {
                    return invalid_param("body", "body", "Input should be valid GeoJSON");
                };
                let body_crs = match extract_geojson_crs(&geojson) {
                    Ok(c) => c,
                    Err(e) => return engine_error(&e.into()),
                };
                let eff_crs = pq.coord_crs.as_ref().or(body_crs.as_ref());
                let (mask, wgs_b) = match PolygonMask::from_geojson_in_crs(&geojson, eff_crs) {
                    Ok(v) => v,
                    Err(e) => return engine_error(&e.into()),
                };
                (geojson["geometry"].clone(), wgs_b, pq.shape_mask.then_some(mask), size, ext_opt)
            }
            _ => return detail(StatusCode::NOT_FOUND, "Not Found"),
        };
        if let Some(r) = render_query_error(pairs) {
            return r;
        }
        let ext = ext_opt.or(pq.format_param.as_deref()).unwrap_or("png");
        let (fmt, ct) = match parse_ext_format(ext, pq.webp_quality, pq.jpeg_quality) {
            Ok(v) => v,
            Err(e) => return engine_error(&e.into()),
        };
        let (plans, expr_raw, mode, referenced_epochs, asset_names, query) =
            match resolve_pg_windows(pg, rec, &pq, pairs).await {
                Ok(v) => v,
                Err(r) => return r,
            };
        let (dst_crs, dst_epsg) = match query_value(pairs, "dst_crs") {
            Some(dst) => match crate::http::parse_coord_crs_with_epsg(dst) {
                Ok(v) => v,
                Err(_) => return bad_request(format!("unsupported dst_crs '{dst}'")),
            },
            None => (CrsModel::Geographic, 4326),
        };
        let out_bbox = if dst_epsg == 4326 {
            raw_bbox
        } else {
            match reproject_wgs84_bounds(raw_bbox, &dst_crs) {
                Ok(b) => b,
                Err(e) => return engine_error(&e.into()),
            }
        };
        let grid = part_grid(size, raw_bbox);
        let per_win_items = match query_window_items(
            ctx,
            pg,
            &plans,
            &geom,
            query.limits,
            &asset_names,
            grid,
            query.lookup,
            mode,
            &referenced_epochs,
        )
        .await
        {
            Ok(v) => v,
            Err(r) => return r,
        };
        let first_cog = per_win_items
            .iter()
            .find_map(|items| items.first())
            .and_then(|it| asset_hrefs(it, asset_names.iter().map(String::as_str)).ok())
            .and_then(|hs| hs.into_iter().next());
        let (out_w, out_h) = if let Some(u) = first_cog {
            match ctx.engine.store.open_uri(&u).await {
                Ok(cog) => {
                    let crs = ctx.engine.get_or_build_crs(&cog).unwrap_or(CrsModel::Geographic);
                    let res = warped_resolution_crs(&crs, &cog, &dst_crs).unwrap_or(1.0);
                    let (w, h) = part_dims(size, out_bbox, res);
                    (w.clamp(1, 4096) as u32, h.clamp(1, 4096) as u32)
                }
                Err(_) => {
                    let (dw, dh) = aspect_preserving_dims(out_bbox, pq.max_size);
                    resolve_query_dims(dw, dh, pq.width, pq.height)
                }
            }
        } else {
            let (dw, dh) = aspect_preserving_dims(out_bbox, pq.max_size);
            resolve_query_dims(dw, dh, pq.width, pq.height)
        };
        let (selected, used, _) = match composite_pg_windows_raster(
            ctx.engine,
            &pq,
            &query,
            &plans,
            &per_win_items,
            &expr_raw,
            &asset_names,
            out_bbox,
            &dst_crs,
            dst_epsg,
            out_w,
            out_h,
            mask_opt.as_ref(),
        )
        .await
        {
            Ok(v) => v,
            Err(e) => return engine_error(&e.into()),
        };
        let eff_fmt = if ct == crate::http::GEOTIFF_CONTENT_TYPE {
            OutputFormat::RawF32
        } else {
            fmt
        };
        let (bytes, ct) = match encode_pg_output(
            selected, out_w, out_h, out_bbox, dst_epsg, eff_fmt, ct, false, &pq,
        ) {
            Ok(v) => v,
            Err(e) => return engine_error(&e.into()),
        };
        let mut resp = placed(
            crate::http::plain_resp(StatusCode::OK, bytes, ct),
            out_bbox,
            dst_epsg,
        );
        attach_x_assets(&mut resp, &used);
        return resp;
    }

    if rest == ["statistics"] {
        const OWN: [&str; 10] = [
            "width", "height", "categorical", "c", "p", "histogram_bins", "histogram_range",
            "cover_scale", "colormap", "colormap_name",
        ];
        let mut pq = pq;
        pq.errors.retain(|e| {
            !super::error_parameter(e).is_some_and(|n| OWN.contains(&n))
        });
        let uncoloured: Vec<(String, String)> = pairs
            .iter()
            .filter(|(k, _)| !matches!(k.as_str(), "colormap" | "colormap_name"))
            .cloned()
            .collect();
        if let Err(r) = check_coord_crs(&pq, pairs) {
            return r;
        }
        let (plans, expr_raw, mode, referenced_epochs, asset_names, query) =
            match resolve_pg_windows(pg, rec, &pq, &uncoloured).await {
                Ok(v) => v,
                Err(r) => return r,
            };
        let size = match part_size_from_query(pairs) {
            Ok(s) => s,
            Err(r) => return r,
        };
        if let Err(r) = stats_options(pairs) {
            return r;
        }
        let stats_opts = match build_stats_options(&pq, false) {
            Ok(so) => so,
            Err(e) => return engine_error(&e.into()),
        };
        let (features, single) = match super::parse_feature_or_fc(body.map(Bytes::as_ref)) {
            Ok(v) => v,
            Err(e) => return super::param_error(e),
        };
        let posted = super::extract_posted_geometries(as_posted.map(Bytes::as_ref));
        let mut out = Vec::with_capacity(features.len());
        for (nth, feature) in features.iter().enumerate() {
            let body_crs = match extract_geojson_crs(feature) {
                Ok(c) => c,
                Err(e) => return engine_error(&e.into()),
            };
            let eff_crs = pq.coord_crs.as_ref().or(body_crs.as_ref());
            let (mask, mut wgs_b) = match PolygonMask::from_geojson_in_crs(feature, eff_crs) {
                Ok(v) => v,
                Err(e) => return engine_error(&e.into()),
            };
            if wgs_b[2] <= wgs_b[0] {
                wgs_b[0] -= 1e-4;
                wgs_b[2] += 1e-4;
            }
            if wgs_b[3] <= wgs_b[1] {
                wgs_b[1] -= 1e-4;
                wgs_b[3] += 1e-4;
            }
            let grid = part_grid(size, wgs_b);
            let per_win_items = match query_window_items(
                ctx,
                pg,
                &plans,
                &feature["geometry"],
                query.limits,
                &asset_names,
                grid,
                query.lookup,
                mode,
                &referenced_epochs,
            )
            .await
            {
                Ok(v) => v,
                Err(r) => return r,
            };
            let (dw, dh) = aspect_preserving_dims(wgs_b, pq.max_size);
            let (out_w, out_h) = resolve_query_dims(dw, dh, pq.width, pq.height);
            let (selected, used, expr_descs) = match composite_pg_windows_raster(
                ctx.engine,
                &pq,
                &query,
                &plans,
                &per_win_items,
                &expr_raw,
                &asset_names,
                wgs_b,
                &CrsModel::Geographic,
                4326,
                out_w,
                out_h,
                None,
            )
            .await
            {
                Ok(v) => v,
                Err(e) => return engine_error(&e.into()),
            };
            let n_px = (out_w as usize).saturating_mul(out_h as usize);
            let keys: Vec<String> = (0..selected.bands).map(|b| format!("b{}", b + 1)).collect();
            let plane_refs: Vec<(&str, &str, &[f32])> = (0..selected.bands)
                .map(|b| {
                    let desc = expr_descs
                        .get(b)
                        .map(String::as_str)
                        .unwrap_or(keys[b].as_str());
                    (keys[b].as_str(), desc, &selected.values[b * n_px..(b + 1) * n_px])
                })
                .collect();
            let stats = cogzilla_zonal::compute_exact_grid_polygon_stats_in_crs(
                &plane_refs,
                wgs_b,
                &CrsModel::Geographic,
                out_w as usize,
                out_h as usize,
                &mask,
                &stats_opts,
            );
            let mut props = serde_json::Map::new();
            props.insert("statistics".into(), stats);
            for (k, v) in feature.get("properties").and_then(Value::as_object).into_iter().flatten() {
                if k != "statistics" && k != "used_assets" {
                    props.insert(k.clone(), v.clone());
                }
            }
            props.insert("used_assets".into(), json!(used));
            let mut one = serde_json::Map::new();
            one.insert("type".into(), json!("Feature"));
            one.insert("geometry".into(), posted.get(nth).unwrap_or(&feature["geometry"]).clone());
            one.insert("properties".into(), Value::Object(props));
            out.push(Value::Object(one));
        }
        let doc = if single {
            out.pop().unwrap_or(Value::Null)
        } else {
            json!({ "type": "FeatureCollection", "features": out })
        };
        let mut resp = json_resp(StatusCode::OK, &doc);
        resp.headers_mut()
            .insert(CONTENT_TYPE, HeaderValue::from_static("application/geo+json"));
        return resp;
    }

    detail(StatusCode::NOT_FOUND, "Not Found")
}
