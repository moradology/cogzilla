//! Dual/multi-window temporal mosaic composite differencing (`datetime_a`..`datetime_d`,
//! `pixel_selection_a`..`pixel_selection_d`) for `#[cfg(feature = "pgstac")]` (`/searches/{id}/*`
//! and `/collections/{id}/*`) (#800).

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_kernel::OutputFormat;
use cogzilla_kernel::expr_vm::ExprProgram;
use cogzilla_pgstac::{Lookup, MosaicItem, PgStac, SampleGrid, SearchLimits, SearchRecord};
use cogzilla_proj::{CrsModel, TileCoord, tile_bounds_3857};
use cogzilla_raster::SampleType;
use hyper::header::{CONTENT_TYPE, HeaderValue};
use hyper::{StatusCode};
use serde_json::{Value, json};

use cogzilla_catalog::catalog::DatetimeRange;
use crate::engine::{BandRequest, EngineError, TileEngine};
use cogzilla_catalog::pixel_selection::{Fold, Selected, Selection};
use crate::http::{
    ParsedQuery, Resp, apply_unscale_cogs, aspect_preserving_dims, attach_tile_geo_headers,
    attach_x_assets, build_stats_options, build_tile_request, expression_parts, parse_ext_format,
    parse_y_scale_ext, reads_whole_numbers, reproject_wgs84_bounds, resolve_query_dims,
    to_http_response_cached, wrap_geotiff_fmt,
};
use cogzilla_tiler::bbox::render_crs_bbox;
use crate::stats::{PolygonMask, encode_rgba_output_colour, extract_geojson_crs, query_point};

use super::{
    Ctx, MAX_HELD_BYTES, MAX_SCENES_PER_TILE, MAX_WORKING_BYTES, asset_bands, asset_hrefs,
    bad_request, bbox_polygon, check_coord_crs, check_mosaic_query, db_error, detail, engine_error,
    format_error, in_degrees, invalid_param, item_name, json_resp, no_content, parse_bbox4,
    parse_limits, parse_tms_addr, parse_zxy, part_dims, part_grid, part_size_from_query,
    path_size, placed, placed_as, point_coords, point_query_error, query_value, render_query_error,
    stats_options, tile_bounds_error, tile_grid, tile_polygon, tms_tile_polygon,
    warped_resolution_crs,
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
    let out_w = out_w.clamp(1, 4096);
    let out_h = out_h.clamp(1, 4096);
    let total_px = (out_w as usize).saturating_mul(out_h as usize);
    let n_epochs = plans.len().max(1);
    let max_held_per_win = MAX_HELD_BYTES / n_epochs;
    let max_work_per_win = MAX_WORKING_BYTES / n_epochs;

    let mut per_window: Vec<Option<Selected>> = Vec::with_capacity(n_epochs);
    let mut used_assets = Vec::new();
    let mut ref_bands = None;

    for (w_idx, plan) in plans.iter().enumerate() {
        let items = &per_win_items[w_idx];
        if items.is_empty() {
            per_window.push(None);
            continue;
        }
        let method = plan.selection;
        let mut fold: Option<Fold> = None;
        let mut taken = 0usize;
        let mut any_ok = false;

        for (scene_i, item) in items.iter().take(MAX_SCENES_PER_TILE).enumerate() {
            if scene_i > 0 {
                tokio::task::consume_budget().await;
            }
            let hrefs = asset_hrefs(item, asset_names.iter().map(String::as_str)).map_err(|_| {
                EngineError::BadRequest(format!(
                    "missing requested asset on item '{}'",
                    item_name(item)
                ))
            })?;
            let mut cogs = Vec::with_capacity(hrefs.len());
            for h in &hrefs {
                cogs.push(
                    engine
                        .store
                        .open_uri(h)
                        .await
                        .map(|c| engine.store.with_nodata(&c, pq.nodata))?,
                );
            }
            let same_crs = cogs[0].index.geo_keys.projected_cs_type == Some(dst_epsg)
                || (dst_epsg == 4326 && cogs[0].index.geo_keys.projected_cs_type.is_none());
            let resample = if same_crs {
                query.resampling
            } else {
                query.reproject
            };

            // Read all requested asset bands for this scene into per-pixel f32 planes.
            let mut scene_bytes: Vec<u8> = Vec::new();
            let mut scene_nb = 0usize;
            let mut scene_integer = true;
            for (spec, cog) in query.assets.iter().zip(&cogs) {
                let db = cog.index.full_res().samples_per_pixel;
                let st = cog.index.full_res().sample_type;
                let bands_sel: Vec<u16> = if let Some(ref idx) = spec.indexes {
                    idx.clone()
                } else if !pq.bidx.is_empty() {
                    pq.bidx.clone()
                } else {
                    (1..=db.max(1)).collect()
                };
                for &b in &bands_sel {
                    if b == 0 || b > db {
                        return Err(EngineError::BadRequest(format!(
                            "band index b{b} out of range (dataset has {db} bands)"
                        )));
                    }
                }
                let mut band_req = BandRequest::MultiBand {
                    bands_1based: bands_sel.clone(),
                };
                let single = [cog.clone()];
                if pq.unscale {
                    apply_unscale_cogs(&mut band_req, &single, None);
                }
                scene_integer &= reads_whole_numbers(pq.unscale, &band_req, st);
                let raw = match render_crs_bbox(&engine.tiler,
                    &single,
                    bbox,
                    dst_crs,
                    out_w,
                    out_h,
                    poly_mask,
                    &band_req,
                    resample,
                    OutputFormat::RawF32,
                    pq.nodata,
                    None,
                    None,
                    true,
                    pq.unscale,
                )
                .await
                {
                    Ok(b) => b,
                    Err(cogzilla_tiler::TilerError::NotFound(_)) => {
                        scene_nb = 0;
                        break;
                    }
                    Err(e) => return Err(e.into()),
                };
                if total_px > 0 && raw.len() == bands_sel.len() * total_px * 4 {
                    scene_nb += bands_sel.len();
                    scene_bytes.extend_from_slice(&raw);
                }
            }
            if scene_nb == 0 || scene_bytes.len() != scene_nb * total_px * 4 {
                continue;
            }
            any_ok = true;
            let fold_ref = match &mut fold {
                Some(f) => f,
                None => {
                    if method.by_last_band() && scene_nb < 2 {
                        return Err(EngineError::BadRequest(
                            "pixel_selection by the last band needs at least two bands".into(),
                        ));
                    }
                    let working = Fold::<f32>::working_bytes(method, scene_nb, total_px);
                    if working > max_work_per_win {
                        return Err(EngineError::BadRequest(
                            "temporal window image exceeds pixel_selection working memory limit"
                                .into(),
                        ));
                    }
                    let absent = pq.nodata.or(cogs[0].index.nodata).unwrap_or(0.0);
                    fold.insert(
                        Fold::new(method, scene_nb, total_px, scene_integer)
                            .absent_as(absent)
                            .with_quality_expr(query.quality_expr.as_deref())?,
                    )
                }
            };
            if fold_ref.bands() != scene_nb {
                continue;
            }
            taken += 1;
            let held = Fold::<f32>::held_bytes(method, taken, scene_nb, total_px);
            if held > max_held_per_win {
                return Err(EngineError::BadRequest(format!(
                    "{taken} items exceed temporal window pixel_selection={} memory limit",
                    method.name()
                )));
            }
            fold_ref.add_le_bytes(&scene_bytes);
            used_assets.push(format!("t{}:{}", w_idx + 1, item_name(item)));
            if fold_ref.is_done() {
                break;
            }
        }
        if !any_ok {
            per_window.push(None);
            continue;
        }
        let finished = fold.and_then(Fold::finish);
        if let Some(ref sel) = finished {
            ref_bands.get_or_insert(sel.bands);
        }
        // Explicitly finish/drop `fold` before moving to the next epoch window.
        per_window.push(finished);
    }

    if per_window.iter().all(Option::is_none) {
        return Err(EngineError::NoContent);
    }
    let fallback_nb = ref_bands.unwrap_or_else(|| asset_names.len().max(1)).max(1);
    let mut window_bands = Vec::with_capacity(n_epochs);
    let mut stacked = Vec::new();
    for sel_opt in per_window {
        match sel_opt {
            Some(sel) => {
                window_bands.push(sel.bands);
                stacked.extend_from_slice(&sel.values);
            }
            None => {
                window_bands.push(fallback_nb);
                stacked.resize(stacked.len() + fallback_nb * total_px, f32::NAN);
            }
        }
    }
    let (rewritten, _, _) =
        crate::stac::rewrite_temporal_window_expr(expr_raw, &window_bands, Some(asset_names))?;
    let orig_parts: Vec<String> = expression_parts(expr_raw).map(str::to_string).collect();
    let rw_parts: Vec<&str> = expression_parts(&rewritten).collect();
    let mut progs = Vec::with_capacity(rw_parts.len());
    for part in rw_parts {
        progs.push(ExprProgram::compile_with_limit(part, 1024).map_err(|e| {
            EngineError::BadRequest(format!("invalid temporal expression '{part}': {e}"))
        })?);
    }
    let out_bands = progs.len().max(1);
    let mut out_vals = vec![f32::NAN; out_bands * total_px];
    let max_used = progs
        .iter()
        .map(|p| p.used_bands.len())
        .max()
        .unwrap_or(1)
        .max(1);
    let mut slot_vals = vec![f32::NAN; max_used];
    for px in 0..total_px {
        for (bi, prog) in progs.iter().enumerate() {
            for (si, &band_1) in prog.used_bands.iter().enumerate() {
                slot_vals[si] = stacked[(band_1 as usize - 1) * total_px + px];
            }
            out_vals[bi * total_px + px] = prog.eval(&slot_vals[..prog.used_bands.len()]);
        }
    }
    Ok((
        Selected {
            bands: out_bands,
            values: out_vals,
        },
        used_assets,
        orig_parts,
    ))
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

        let mut per_win_vals: Vec<Option<Vec<f64>>> = Vec::with_capacity(plans.len());
        let mut used_assets = Vec::new();
        let mut ref_nb = None;
        for (w_idx, plan) in plans.iter().enumerate() {
            let items = &per_win_items[w_idx];
            if items.is_empty() {
                per_win_vals.push(None);
                continue;
            }
            let mut fold: Option<Fold<f64>> = None;
            let mut raw_nb_opt: Option<usize> = None;
            let mut any_hit = false;
            for item in items.iter().take(MAX_SCENES_PER_TILE) {
                let Ok(hrefs) = asset_hrefs(item, asset_names.iter().map(String::as_str)) else {
                    continue;
                };
                let mut scene_vals = Vec::new();
                let mut missed = false;
                for (spec, href) in query.assets.iter().zip(&hrefs) {
                    let cog = match ctx
                        .engine
                        .store
                        .open_uri(href)
                        .await
                        .map(|c| ctx.engine.store.with_nodata(&c, pq.nodata))
                    {
                        Ok(c) => c,
                        Err(_) => {
                            missed = true;
                            break;
                        }
                    };
                    let pt = match query_point(ctx.engine, &cog, lon, lat, pq.unscale, pq.nodata).await {
                        Ok(p) => p,
                        Err(EngineError::NotFound(_)) => {
                            missed = true;
                            break;
                        }
                        Err(e) => return engine_error(&e),
                    };
                    let bands: Vec<f64> = pt["values"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .map(|v| v.as_f64().unwrap_or(f64::NAN))
                        .collect();
                    let (aplan, _) = match asset_bands(spec, bands.len(), query.asset_as_band) {
                        Ok(p) => p,
                        Err(e) => return bad_request(e),
                    };
                    aplan.pixel(&bands, &mut scene_vals);
                }
                if missed || scene_vals.is_empty() {
                    continue;
                }
                let nb = scene_vals.len();
                let f = match &mut fold {
                    Some(f) => f,
                    None => {
                        if plan.selection.by_last_band() && nb < 2 {
                            return bad_request(
                                "lastbandlow/lastbandhigh pixel_selection requires at least 2 bands"
                                    .into(),
                            );
                        }
                        raw_nb_opt = Some(nb);
                        let mut nf = Fold::<f64>::new(plan.selection, nb, 1, false);
                        if let Some(nd) = pq.nodata {
                            nf = nf.absent_as(f64::from(nd));
                        }
                        if let Some(ref qe) = query.quality_expr {
                            match nf.with_quality_expr(Some(qe)) {
                                Ok(x) => nf = x,
                                Err(e) => return engine_error(&EngineError::from(e)),
                            }
                        }
                        fold.insert(nf)
                    }
                };
                if raw_nb_opt == Some(nb) {
                    any_hit = true;
                    used_assets.push(format!("t{}:{}", w_idx + 1, item_name(item)));
                    f.add(scene_vals.into_iter());
                    if f.is_done() {
                        break;
                    }
                }
            }
            if !any_hit {
                per_win_vals.push(None);
                continue;
            }
            let vals = match fold.and_then(Fold::finish) {
                Some(s) => s.values,
                None => vec![f64::NAN; raw_nb_opt.unwrap_or(1)],
            };
            ref_nb.get_or_insert(vals.len());
            per_win_vals.push(Some(vals));
        }

        if per_win_vals.iter().all(Option::is_none) {
            return no_content();
        }
        let fallback = ref_nb.unwrap_or(asset_names.len().max(1)).max(1);
        let mut window_bands = Vec::with_capacity(plans.len());
        let mut row = Vec::new();
        for vo in per_win_vals {
            match vo {
                Some(v) => {
                    window_bands.push(v.len());
                    row.extend(v);
                }
                None => {
                    window_bands.push(fallback);
                    row.resize(row.len() + fallback, f64::NAN);
                }
            }
        }
        let (rewritten, _, _) = match crate::stac::rewrite_temporal_window_expr(
            &expr_raw,
            &window_bands,
            Some(&asset_names),
        ) {
            Ok(v) => v,
            Err(e) => return engine_error(&e),
        };
        let prog = match cogzilla_catalog::point_expr::Program::parse(&rewritten, row.len()) {
            Ok(p) => p,
            Err(e) => return bad_request(e),
        };
        let n_parts = prog.len();
        let descs: Vec<String> = expression_parts(&expr_raw).map(str::to_string).collect();
        let mut out_vals = Vec::with_capacity(n_parts);
        let mut names = Vec::with_capacity(n_parts);
        for p in 0..n_parts {
            let v = prog.eval(p, &row);
            out_vals.push(if v.is_finite() { json!(v) } else { Value::Null });
            names.push(format!("b{}", p + 1));
        }
        if out_vals.iter().all(Value::is_null)
            && mode == crate::stac::EpochFootprintMode::Intersection
        {
            return no_content();
        }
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
            Err(e) => return engine_error(&e),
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
                Err(e) => return engine_error(&e),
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
            Err(e) => return engine_error(&e),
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
            Err(e) => return engine_error(&e),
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
            Err(e) => return engine_error(&e),
        };
        let bad_body = || invalid_param("body", "body", "Input should be a GeoJSON Feature or FeatureCollection");
        let Some(geojson) = body.and_then(|b| serde_json::from_slice::<Value>(b).ok()) else {
            return bad_body();
        };
        let is_feature = |v: &Value| v.get("type").and_then(Value::as_str) == Some("Feature") && v.get("geometry").is_some();
        let (features, single): (Vec<Value>, bool) = match geojson.get("type").and_then(Value::as_str) {
            Some("Feature") if is_feature(&geojson) => (vec![geojson.clone()], true),
            Some("FeatureCollection") => match geojson.get("features").and_then(Value::as_array) {
                Some(list) if list.iter().all(is_feature) => (list.clone(), false),
                _ => return bad_body(),
            },
            _ => return bad_body(),
        };
        let posted: Vec<Value> = match as_posted.and_then(|b| serde_json::from_slice::<Value>(b).ok()) {
            Some(mut doc) => match doc.get_mut("features").and_then(Value::as_array_mut) {
                Some(list) => list.iter_mut().map(|f| f["geometry"].take()).collect(),
                None => vec![doc["geometry"].take()],
            },
            None => Vec::new(),
        };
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
                Err(e) => return engine_error(&e),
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
