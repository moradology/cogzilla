//! Dual/multi-window temporal mosaic composite differencing (#800).

use std::pin::Pin;
use std::sync::Arc;

use crate::pgstac_http::mosaic_meta::{
    build_statistics_feature, collect_window_hrefs, extract_window_scenes,
    query_temporal_window_items, register_temporal_windows,
};
use bytes::Bytes;
use cogzilla_pgstac::{Lookup, MosaicItem, PgStac, SampleGrid, SearchLimits, SearchRecord};
use cogzilla_tiler::DatetimeRange;
use cogzilla_tiler::SampleType;
use cogzilla_tiler::Selection;
use cogzilla_tiler::pgstac_ops::{
    TemporalRasterParams, TemporalWindowScenes, TemporalWindowSig, composite_windows_point,
    composite_windows_raster, compute_temporal_feature_stats, pad_degenerate_wgs84_bbox,
    resolve_temporal_part_dims, resolve_temporal_tile_geom, temporal_window_cache_sig,
};
use cogzilla_tiler::{CrsModel, TileCoord, tile_bounds_3857};
use hyper::StatusCode;
use serde_json::{Value, json};

use crate::engine::TileEngine;
use crate::http::Resp;
use crate::http::array_resolve::attach_x_assets;
use crate::http::mosaic_bitemporal::{TemporalOutputSpec, encode_temporal_selected_output};
use crate::http::ogc::{TileRequestParams, build_tile_request};
use crate::http::parsing::{parse_pq_ext_format, parse_y_scale_ext};
use crate::http::query::ParsedQuery;
use crate::http::request_helpers::cached_mosaic_tile_with_disposition;
use crate::http::responses::to_http_response_cached;
use crate::stats::{PolygonMask, extract_geojson_crs};
use crate::tile_cache::{TileHeaders, TileKey};
use cogzilla_tiler::TilerError;

use super::search::asset_hrefs;
use super::stats::stats_options;
use super::tile::checked_tile_side;
use super::validation::{
    MosaicQuery, check_coord_crs, check_temporal_mosaic_query, format_error, in_degrees,
    parse_feature_body, parse_feature_path, parse_limits, part_size_from_query, path_size,
    point_coords, point_query_error, render_query_error, resolve_coord_crs, resolve_dst_crs,
    resolve_pg_part_bboxes, tile_bounds_error, tile_grid,
};
use super::{
    Ctx, MAX_SCENES_PER_POINT, MAX_SCENES_PER_TILE, bbox_polygon, db_error, detail, engine_error,
    invalid_param, item_name, json_resp, no_content, parse_bbox4, per_window_scene_cap, placed,
    placed_as, query_value,
};
use crate::pgstac_http::query_params::{error_parameter, own_size_error, sample_grid_for_part};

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
        return Err(detail(
            StatusCode::BAD_REQUEST,
            "rescale=auto / percentile rescale is not supported on multi-scene pgSTAC mosaic routes; supply numeric min,max",
        ));
    }
    if pq.algorithm.is_some() {
        return Err(detail(
            StatusCode::BAD_REQUEST,
            "algorithm is not supported on dual-window mosaic differencing",
        ));
    }
    let parsed = pq.temporal_windows().map_err(|e| engine_error(&e))?;
    let query = check_temporal_mosaic_query(pq, pairs, parsed.len())?;
    let expr_raw = pq.expr_raw.as_deref().ok_or_else(|| {
        detail(
            StatusCode::BAD_REQUEST,
            "dual-window mosaic differencing requires ?expression= (e.g. t2_b1-t1_b1)",
        )
    })?;
    let raw: Vec<_> = parsed
        .iter()
        .map(|w| (w.datetime.clone(), w.pixel_selection))
        .collect();
    let windows = cogzilla_tiler::stac::route_ops::parse_temporal_windows_native(
        false,
        true,
        raw,
        pq.pixel_selection,
    )
    .map_err(|e| engine_error(&e))?;
    let (mode, referenced_epochs) =
        cogzilla_tiler::stac::inspect_temporal_window_expr(expr_raw, windows.len())
            .map_err(|e| engine_error(&e))?;
    let asset_names: Vec<String> = query.assets.iter().map(|a| a.name.clone()).collect();
    let dts: Vec<&str> = parsed.iter().map(|w| w.datetime.as_str()).collect();
    let records = register_temporal_windows(pg, rec, &dts)
        .await
        .map_err(|e| db_error(&e))?;
    let plans = windows
        .into_iter()
        .zip(records)
        .map(|(w, search)| WindowPlan {
            range: w.range,
            selection: w.selection,
            search,
        })
        .collect();
    Ok(ResolvedWindows {
        plans,
        expr_raw: expr_raw.to_string(),
        mode,
        referenced_epochs,
        asset_names,
        query,
    })
}

async fn query_window_items(
    pg: &PgStac,
    rw: &ResolvedWindows,
    geometry: &Value,
    base_limits: SearchLimits,
    grid: Option<SampleGrid>,
    lookup: Lookup,
) -> Result<Vec<Arc<Vec<MosaicItem>>>, Resp> {
    let win_specs: Vec<(Arc<SearchRecord>, bool)> = rw
        .plans
        .iter()
        .map(|p| (Arc::clone(&p.search), p.selection == Selection::First))
        .collect();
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
) -> Result<Vec<TemporalWindowScenes>, TilerError> {
    let raw = extract_window_scenes(per_win_items, asset_names, per_win_cap, strict).map_err(
        |e| match e {
            crate::pgstac_http::query_params::ParamError::Forbidden(msg) => {
                TilerError::Io(cogzilla_tiler::IoError::Forbidden(msg))
            }
            other => TilerError::BadRequest(other.to_string()),
        },
    )?;
    Ok(plans
        .iter()
        .zip(raw)
        .map(|(p, scenes)| TemporalWindowScenes {
            selection: p.selection,
            scenes,
        })
        .collect())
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
) -> Result<cogzilla_tiler::mosaic::bitemporal::TemporalComposite, TilerError> {
    let PgWindowRasterGrid {
        bbox,
        dst_crs,
        dst_epsg,
        out_w,
        out_h,
        poly_mask,
    } = *grid;
    let per_win_cap = per_window_scene_cap(MAX_SCENES_PER_TILE, rw.plans.len());
    let windows =
        build_window_scenes(&rw.plans, per_win_items, &rw.asset_names, per_win_cap, true)?;
    let assets = rw.query.resolved_assets(
        per_win_items
            .iter()
            .flat_map(|items| items.iter().take(per_win_cap)),
    )?;
    let params = TemporalRasterParams {
        assets: &assets,
        asset_names: &rw.asset_names,
        bidx: &pq.bidx,
        expr_raw: &rw.expr_raw,
        resampling: rw.query.resampling,
        reproject: rw.query.reproject,
        quality_expr: rw.query.quality_expr.as_deref(),
        nodata: pq.nodata,
        unscale: pq.unscale,
        bbox,
        dst_crs,
        dst_epsg,
        out_w,
        out_h,
        poly_mask,
        max_scenes_per_tile: per_win_cap,
    };
    composite_windows_raster(&engine.tiler, &windows, &params).await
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
    let PgTemporalMosaicReq {
        base,
        rec,
        rest,
        body,
        as_posted,
    } = *req;
    let res = match rest {
        ["point", coord] => handle_temporal_point(ctx, pg, rec, coord, &pq, pairs).await,
        ["tiles", tms, zs, xs, ys] => {
            handle_temporal_tile(
                ctx,
                pg,
                rec,
                &PgTemporalTileReq {
                    base,
                    rest,
                    tms,
                    zs,
                    xs,
                    ys,
                },
                pq,
                pairs,
            )
            .await
        }
        [first, ..] if *first == "bbox" || *first == "feature" || first.starts_with("feature.") => {
            handle_temporal_part(ctx, pg, rec, rest, body, pq, pairs).await
        }
        ["statistics"] => handle_temporal_stats(ctx, pg, rec, body, as_posted, pq, pairs).await,
        _ => Err(detail(StatusCode::NOT_FOUND, "Not Found")),
    };
    match res {
        Ok(r) | Err(r) => r,
    }
}

async fn handle_temporal_point(
    ctx: &Ctx<'_>,
    pg: &PgStac,
    rec: &SearchRecord,
    coord: &str,
    pq: &ParsedQuery,
    pairs: &[(String, String)],
) -> Result<Resp, Resp> {
    let (x, y) = point_coords(coord)?;
    if let Some(r) = point_query_error(pairs) {
        return Err(r);
    }
    let (lon, lat) = in_degrees(pq, pairs, x, y)?;
    let mut limits = parse_limits(pairs)?;
    (limits.exitwhenfull, limits.skipcovered) = (false, false);
    let rw = resolve_pg_windows(pg, rec, pq, pairs).await?;
    let per_win_cap = per_window_scene_cap(MAX_SCENES_PER_POINT, rw.plans.len());
    limits.items_limit = limits.items_limit.min(per_win_cap as i32);
    let per_win = query_window_items(
        pg,
        &rw,
        &json!({ "type": "Point", "coordinates": [lon, lat] }),
        limits,
        None,
        rw.query.lookup,
    )
    .await?;
    let windows = build_window_scenes(&rw.plans, &per_win, &rw.asset_names, per_win_cap, false)
        .map_err(|e| engine_error(&e))?;
    let assets = rw
        .query
        .resolved_assets(
            per_win
                .iter()
                .flat_map(|items| items.iter().take(per_win_cap)),
        )
        .map_err(|e| engine_error(&e))?;
    let (values, band_names, band_descriptions, used) = composite_windows_point(
        &ctx.engine.tiler,
        &windows,
        &assets,
        &rw.asset_names,
        rw.query.asset_as_band,
        &rw.expr_raw,
        rw.query.quality_expr.as_deref(),
        pq.nodata,
        pq.unscale,
        lon,
        lat,
        rw.mode,
        per_win_cap,
    )
    .await
    .map_err(|e| engine_error(&e))?;
    let mut resp = json_resp(
        StatusCode::OK,
        &json!({ "coordinates": [x, y], "values": values, "band_names": band_names, "band_descriptions": band_descriptions }),
    );
    attach_x_assets(&mut resp, &used);
    Ok(resp)
}

/// Temporal tile cache key; salted with the `Accept`-negotiated format so variants never collide.
fn temporal_tile_cache_key(
    base: &str,
    rest: &[&str],
    raw_query: &str,
    negotiation: &crate::http::accept::Negotiation,
    sig: &str,
) -> String {
    let path = format!("pgstac_twin:{base}:{}", rest.join("/"));
    let key =
        crate::http::accept::TileVariantKey::new(&path, negotiation, None).cache_key(raw_query);
    format!("{key}|[{sig}]")
}

/// Cache signature for a temporal tile: each window's datetime and selection plus every item's
/// ordered resolved asset hrefs, so a moved asset URL can never reuse a composite cached for the
/// old one (#2772). Items whose hrefs fail to resolve sign as no hrefs; they render nothing.
fn temporal_tile_sig(
    plans: &[WindowPlan],
    per_win: &[Arc<Vec<MosaicItem>>],
    asset_names: &[String],
) -> String {
    let entries: Vec<TemporalWindowSig> = plans
        .iter()
        .zip(per_win)
        .map(|(p, items)| {
            let scenes = items
                .iter()
                .map(|it| {
                    let hrefs =
                        asset_hrefs(it, asset_names.iter().map(String::as_str)).unwrap_or_default();
                    (item_name(it), hrefs)
                })
                .collect();
            (
                p.range.normalized_key(),
                p.selection.name().into_owned(),
                scenes,
            )
        })
        .collect();
    temporal_window_cache_sig(&entries)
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
    ctx: &Ctx<'_>,
    pg: &PgStac,
    rec: &SearchRecord,
    req: &PgTemporalTileReq<'_>,
    pq: ParsedQuery,
    pairs: &[(String, String)],
) -> Result<Resp, Resp> {
    let PgTemporalTileReq {
        base,
        rest,
        tms,
        zs,
        xs,
        ys,
    } = *req;
    if let Some(r) = tile_bounds_error(pairs).or_else(|| render_query_error(pairs)) {
        return Err(r);
    }
    let tms_def = cogzilla_tiler::lookup_tms(tms).ok_or_else(|| {
        invalid_param(
            "path",
            "tileMatrixSetId",
            "Input should be a supported TileMatrixSet",
        )
    })?;
    let (y, scale, ext_opt) = parse_y_scale_ext(ys)
        .ok_or_else(|| invalid_param("path", "y", "Input should be a valid integer"))?;
    let side = checked_tile_side(scale, pq.tile_size)?;
    let ext = if ys.contains('.') {
        ext_opt.unwrap_or("")
    } else {
        ""
    };
    if let Some(r) = format_error(Some(ext)) {
        return Err(r);
    }
    let Some(tg) = resolve_temporal_tile_geom(
        tms_def,
        zs,
        xs,
        y,
        pq.buffer,
        side,
        crate::http::request_helpers::web_mercator_buffered_3857_bbox,
    )
    .map_err(|e| match e {
        Ok(n) => invalid_param("path", n, "Input should be a valid integer"),
        Err(te) => engine_error(&te),
    })?
    else {
        return Ok(no_content());
    };
    let rw = resolve_pg_windows(pg, rec, &pq, pairs).await?;
    let per_win_cap = per_window_scene_cap(MAX_SCENES_PER_TILE, rw.plans.len());
    let per_win = query_window_items(
        pg,
        &rw,
        &tg.geom,
        rw.query.limits,
        tile_grid(scale, &pq),
        rw.query.lookup,
    )
    .await?;
    let window_hrefs = collect_window_hrefs(&per_win, &rw.asset_names, per_win_cap);
    let _ = crate::http::request_helpers::ensure_sources_fresh_for_cache(
        ctx.engine,
        &window_hrefs,
        pq.dem_url.as_deref(),
    )
    .await;

    let cache_key = temporal_tile_cache_key(
        base,
        rest,
        ctx.raw_query,
        &pq.negotiation,
        &temporal_tile_sig(&rw.plans, &per_win, &rw.asset_names),
    );
    let cache_key = TileKey::scoped_with_reads(cache_key, &window_hrefs, &pq.dem_url);
    let auto_fmt =
        crate::http::format::FormatRequest::is_auto_request((!ext.is_empty()).then_some(ext), &pq);
    let dim = (side as f32 + 2.0 * pq.buffer).round() as u32;
    let (pq_c, engine) = (pq.clone(), Arc::clone(ctx.engine));

    // `first` can fill a window without opening its later scenes, so only the scenes that were
    // read may decide whether the tile is still fresh (#3480).
    let cached = cached_mosaic_tile_with_disposition(&engine, cache_key, true, || {
        // Erased: nesting this type any deeper overflows the `Send` check of callers that spawn it.
        let render: Pin<Box<dyn Future<Output = Result<_, TilerError>> + Send + '_>> =
            Box::pin(async {
                let mut pq_fmt = pq_c.clone();
                pq_fmt.expr_raw = None;
                let (treq, ct) = build_tile_request(
                    Some(&engine),
                    &pq_fmt,
                    &TileRequestParams {
                        tile: TileCoord::new(tg.z, tg.x, tg.y),
                        scale_opt: scale,
                        ext_opt: (!ext.is_empty()).then_some(ext),
                        default_bands: 1.into(),
                        sample_type: SampleType::Float32,
                    },
                    false,
                    None,
                )?;
                let comp = composite_pg_windows_raster(
                    &engine,
                    &pq_c,
                    &rw,
                    &per_win,
                    &PgWindowRasterGrid {
                        bbox: tg.buf_bbox,
                        dst_crs: &tg.dst_crs,
                        dst_epsg: u16::try_from(tms_def.epsg).unwrap_or(0),
                        out_w: dim,
                        out_h: dim,
                        poly_mask: None,
                    },
                )
                .await?;
                let mut extra_headers = TileHeaders::new();
                extra_headers.push_assets(&comp.used_assets);
                extra_headers.push_failed_assets(&comp.failed_assets);
                let fmt = crate::http::mosaic_bitemporal::temporal_output_format(treq.format, ct);
                let (bytes, out_ct) = encode_temporal_selected_output(
                    comp.selected,
                    &TemporalOutputSpec {
                        out_w: dim,
                        out_h: dim,
                        bbox: tg.buf_bbox,
                        epsg: u16::try_from(tms_def.epsg).unwrap_or(0),
                        fmt,
                        ct,
                        auto_fmt,
                    },
                    &pq_c,
                )?;
                Ok((bytes, out_ct, extra_headers))
            });
        render
    })
    .await
    .map(|(tile, _)| tile);

    let resp = to_http_response_cached(ctx.engine, cached, ctx.if_none_match);
    let (bounds, epsg) = if tms_def.id == "WebMercatorQuad" {
        let [w, s, e, n] = tile_bounds_3857(TileCoord::new(tg.z, tg.x, tg.y)).to_array();
        ([w, s, e, n], 3857)
    } else {
        (tg.buf_bbox, u16::try_from(tms_def.epsg).unwrap_or(0))
    };
    Ok(placed(resp, bounds, epsg))
}

async fn handle_temporal_part(
    ctx: &Ctx<'_>,
    pg: &PgStac,
    rec: &SearchRecord,
    rest: &[&str],
    body: Option<&Bytes>,
    mut pq: ParsedQuery,
    pairs: &[(String, String)],
) -> Result<Resp, Resp> {
    let (raw_bbox, is_feature, mask_opt, size, ext_opt) = match rest {
        ["bbox", seg] => {
            let Some((b, ext)) = parse_bbox4(seg) else {
                return Err(match seg.rsplit_once('.') {
                    Some((numbers, ext)) if parse_bbox4(numbers).is_some() => {
                        format_error(Some(ext))
                            .unwrap_or_else(|| detail(StatusCode::NOT_FOUND, "Not Found"))
                    }
                    _ => detail(StatusCode::NOT_FOUND, "Not Found"),
                });
            };
            let ext = ext.ok_or_else(|| invalid_param("path", "format", "Input should be 'png', 'npy', 'tif', 'tiff', 'jpeg', 'jpg', 'jp2', 'webp' or 'pngraw'"))?;
            (b, false, None, part_size_from_query(pairs)?, Some(ext))
        }
        ["bbox", seg, dims] => {
            let Some((b, None)) = parse_bbox4(seg) else {
                return Err(detail(StatusCode::NOT_FOUND, "Not Found"));
            };
            let (size, ext) = path_size(dims, pairs)?;
            (b, false, None, size, ext)
        }
        [first, ..] if *first == "feature" || first.starts_with("feature.") => {
            let (size, ext_opt) = parse_feature_path(rest, pairs)?;
            let geojson = parse_feature_body(body)?;
            let body_crs = extract_geojson_crs(&geojson).map_err(|e| engine_error(&e.into()))?;
            let (mask, wgs_b) = PolygonMask::from_geojson_in_crs(
                &geojson,
                pq.coord_crs.as_ref().or(body_crs.as_ref()),
            )
            .map_err(|e| engine_error(&e.into()))?;
            (wgs_b, true, pq.shape_mask.then_some(mask), size, ext_opt)
        }
        _ => return Err(detail(StatusCode::NOT_FOUND, "Not Found")),
    };
    if let Some(r) = format_error(ext_opt).or_else(|| render_query_error(pairs)) {
        return Err(r);
    }
    pq.errors.retain(|e| !own_size_error(e));
    let (given_crs, given_epsg) = if is_feature {
        (CrsModel::WGS84, 4326)
    } else {
        resolve_coord_crs(&pq, pairs)?
    };
    let (dst_crs, dst_epsg) = resolve_dst_crs(pairs, (given_crs.clone(), given_epsg))?;
    let Some((wgs_bbox, out_bbox)) = resolve_pg_part_bboxes(
        raw_bbox,
        given_epsg,
        &given_crs,
        dst_epsg,
        &dst_crs,
        mask_opt.is_some(),
    )?
    else {
        return Ok(no_content());
    };
    let geom = bbox_polygon(wgs_bbox);
    let ext = ext_opt.or(pq.format_param.as_deref()).unwrap_or("png");
    let (fmt, ct) = parse_pq_ext_format(ext, &pq).map_err(|e| engine_error(&e))?;
    let rw = resolve_pg_windows(pg, rec, &pq, pairs).await?;
    let per_win = query_window_items(
        pg,
        &rw,
        &geom,
        rw.query.limits,
        sample_grid_for_part(size, wgs_bbox),
        rw.query.lookup,
    )
    .await?;
    let first_cog = per_win
        .iter()
        .find_map(|items| items.first())
        .and_then(|it| asset_hrefs(it, rw.asset_names.iter().map(String::as_str)).ok())
        .and_then(|hs| hs.into_iter().next());
    let (out_w, out_h) = resolve_temporal_part_dims(
        &ctx.engine.tiler,
        first_cog.as_deref(),
        size,
        out_bbox,
        &dst_crs,
        || {
            cogzilla_tiler::plan::dims::bbox_aspect_dims(
                out_bbox,
                pq.image_max_size(),
                pq.width,
                pq.height,
            )
        },
    )
    .await;
    let comp = composite_pg_windows_raster(
        ctx.engine,
        &pq,
        &rw,
        &per_win,
        &PgWindowRasterGrid {
            bbox: out_bbox,
            dst_crs: &dst_crs,
            dst_epsg,
            out_w,
            out_h,
            poly_mask: mask_opt.as_ref(),
        },
    )
    .await
    .map_err(|e| engine_error(&e))?;
    let eff_fmt = crate::http::mosaic_bitemporal::temporal_output_format(fmt, ct);
    let (bytes, ct) = encode_temporal_selected_output(
        comp.selected,
        &TemporalOutputSpec {
            out_w,
            out_h,
            bbox: out_bbox,
            epsg: dst_epsg,
            fmt: eff_fmt,
            ct,
            auto_fmt: false,
        },
        &pq,
    )
    .map_err(|e| engine_error(&e))?;
    let mut resp = placed_as(
        crate::http::request_helpers::plain_resp(StatusCode::OK, bytes, ct),
        out_bbox,
        dst_epsg,
        query_value(pairs, "dst_crs").or_else(|| query_value(pairs, "coord_crs")),
    );
    attach_x_assets(&mut resp, &comp.used_assets);
    if !comp.failed_assets.is_empty() {
        crate::tile_cache::attach_failed_assets(&mut resp, &comp.failed_assets);
    }
    Ok(resp)
}

async fn handle_temporal_stats(
    ctx: &Ctx<'_>,
    pg: &PgStac,
    rec: &SearchRecord,
    body: Option<&Bytes>,
    as_posted: Option<&Bytes>,
    mut pq: ParsedQuery,
    pairs: &[(String, String)],
) -> Result<Resp, Resp> {
    const OWN: [&str; 10] = [
        "width",
        "height",
        "categorical",
        "c",
        "p",
        "histogram_bins",
        "histogram_range",
        "cover_scale",
        "colormap",
        "colormap_name",
    ];
    pq.errors
        .retain(|e| !error_parameter(e).is_some_and(|n| OWN.contains(&n)));
    let uncoloured: Vec<(String, String)> = pairs
        .iter()
        .filter(|(k, _)| !matches!(k.as_str(), "colormap" | "colormap_name"))
        .cloned()
        .collect();
    check_coord_crs(&pq, pairs)?;
    let size = part_size_from_query(pairs)?;
    let (pg_stats_opts, _cover_scale) = stats_options(pairs)?;
    let mut stats_opts = pg_stats_opts.to_zonal_options();
    stats_opts.area_weighted = pq.area_weighted;
    let rw = resolve_pg_windows(pg, rec, &pq, &uncoloured).await?;
    let (features, single, posted) = super::stats::parse_stats_features(body, as_posted)?;
    let mut out = Vec::with_capacity(features.len());
    for (nth, feature) in features.iter().enumerate() {
        let body_crs = extract_geojson_crs(feature).map_err(|e| engine_error(&e.into()))?;
        let (mask, mut wgs_b) =
            PolygonMask::from_geojson_in_crs(feature, pq.coord_crs.as_ref().or(body_crs.as_ref()))
                .map_err(|e| engine_error(&e.into()))?;
        pad_degenerate_wgs84_bbox(&mut wgs_b);
        let per_win = query_window_items(
            pg,
            &rw,
            &feature["geometry"],
            rw.query.limits,
            sample_grid_for_part(size, wgs_b),
            rw.query.lookup,
        )
        .await?;
        let (out_w, out_h) = cogzilla_tiler::plan::dims::bbox_aspect_dims(
            wgs_b,
            pq.image_max_size(),
            pq.width,
            pq.height,
        );
        let comp = composite_pg_windows_raster(
            ctx.engine,
            &pq,
            &rw,
            &per_win,
            &PgWindowRasterGrid {
                bbox: wgs_b,
                dst_crs: &CrsModel::WGS84,
                dst_epsg: 4326,
                out_w,
                out_h,
                poly_mask: None,
            },
        )
        .await
        .map_err(|e| engine_error(&e))?;
        let stats = compute_temporal_feature_stats(
            &comp.selected,
            &comp.expr_descs,
            out_w,
            out_h,
            wgs_b,
            &mask,
            &stats_opts,
        )
        .map_err(|e| engine_error(&e))?;
        out.push(build_statistics_feature(
            feature,
            posted.get(nth),
            stats,
            Some(comp.used_assets),
            false,
        ));
    }
    Ok(super::stats::geojson_stats_resp(out, single))
}

#[cfg(test)]
mod tests;
