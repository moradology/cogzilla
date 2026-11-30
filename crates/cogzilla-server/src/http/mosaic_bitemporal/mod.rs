//! Dual/multi-window temporal mosaic composite differencing (`datetime_a`..`datetime_d`,
//! `pixel_selection_a`..`pixel_selection_d`) across `/mosaicjson/*` and `/mosaic/*` (#800).

mod points;
mod stats;

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_catalog::catalog::{
    DatetimeRange, SceneCatalog, load_catalog_json_str, wgs84_bbox_to_3857,
};
use cogzilla_catalog::pixel_selection::{Fold, Selected, Selection};
use cogzilla_kernel::OutputFormat;
use cogzilla_kernel::expr_vm::ExprProgram;
use cogzilla_proj::{CrsModel, TileCoord};
use cogzilla_raster::SampleType;
use cogzilla_raster::coverage::SampleGrid;
use hyper::{Method, StatusCode};
use serde_json::Value;

use crate::engine::{BandRequest, EngineError, TileEngine};
use cogzilla_tiler::band_stats::compute_f32_band_stats_with_context;
use cogzilla_tiler::bbox::render_crs_bbox;
use crate::stats::{PolygonMask, compute_f32_band_stats};

use super::query::EpochWindow;
use super::{
    MAX_MEDIAN_BUFFER_BYTES, MAX_POST_BODY_BYTES, ParsedQuery, Resp, apply_unscale_cogs,
    aspect_preserving_dims, attach_geo_headers, attach_tile_geo_headers, attach_x_assets,
    bbox_to_wgs84, build_stats_options, build_tile_request, data_band_count, encode_rgba_output,
    expression_parts, finalize_image_output, parse_ext_format, parse_wxh_ext, read_limited_body,
    reads_whole_numbers, reproject_wgs84_bounds, resolve_bbox_dst_crs, resolve_input_bbox,
    resolve_query_dims, resolve_resample, to_http_response, to_http_response_cached,
    wrap_geotiff_fmt, paint_selected,
};

pub(super) async fn resolve_mosaic_catalog_for_url(
    engine: &TileEngine,
    uri: &str,
    raw_query: &str,
) -> Result<Arc<dyn SceneCatalog>, EngineError> {
    cogzilla_io::check_uri_allowed(uri)?;
    if cogzilla_catalog::geoparquet::is_geoparquet_path(uri) {
        let opts = super::mosaicjson::geoparquet_opts_from_query(raw_query);
        let cat = super::mosaicjson::resolve_geoparquet_catalog(engine, uri, opts).await?;
        return Ok(cat as Arc<dyn SceneCatalog>);
    }
    let bytes = engine.store.fetch_uri_bytes(uri, MAX_POST_BODY_BYTES).await?;
    let decoded_buf: Vec<u8>;
    let json_bytes: &[u8] = if bytes.len() >= 2 && bytes[0] == 0x1f && bytes[1] == 0x8b {
        decoded_buf = cogzilla_codec::decompress_gzip_limited(&bytes, MAX_POST_BODY_BYTES)
            .map_err(|e| EngineError::BadRequest(format!("invalid gzipped catalog: {e}")))?;
        &decoded_buf
    } else {
        &bytes
    };
    load_catalog_json_str(&String::from_utf8_lossy(json_bytes)).map_err(EngineError::BadRequest)
}

pub(super) fn parse_window_specs(
    pq: &ParsedQuery,
) -> Result<Vec<(EpochWindow, DatetimeRange, Selection)>, EngineError> {
    if pq.has_percentile_rescale() {
        return Err(EngineError::BadRequest(
            "rescale=auto / percentile rescale is not supported on dual-window mosaic differencing; supply numeric min,max"
                .into(),
        ));
    }
    if pq.expr_raw.is_none() {
        return Err(EngineError::BadRequest(
            "dual-window mosaic differencing requires ?expression= (e.g. t2_b1-t1_b1)".into(),
        ));
    }
    let windows = pq.temporal_windows()?;
    let mut out = Vec::with_capacity(windows.len());
    for w in windows {
        let range = DatetimeRange::parse(&w.datetime).map_err(EngineError::BadRequest)?;
        let sel = w.pixel_selection.unwrap_or(pq.pixel_selection);
        out.push((w, range, sel));
    }
    Ok(out)
}

fn cache_key_for_windows(
    path: &str,
    raw_query: &str,
    windows: &[(EpochWindow, DatetimeRange, Selection)],
    window_urls: &[Vec<String>],
) -> String {
    let win_part: Vec<String> = windows
        .iter()
        .zip(window_urls)
        .enumerate()
        .map(|(i, ((_, dt, sel), urls))| {
            let cap = urls.len().min(64);
            format!(
                "t{}:dt={}:ps={}:u=[{}]",
                i + 1,
                dt.normalized_key(),
                sel.name(),
                urls[..cap].join(",")
            )
        })
        .collect();
    format!("{path}?{raw_query}|twin=[{}]", win_part.join(";"))
}

struct TemporalComposite {
    selected: Selected,
    used_assets: Vec<String>,
    expr_descs: Vec<String>,
}

async fn query_catalog_windows(
    catalog: &dyn SceneCatalog,
    windows: &[(EpochWindow, DatetimeRange, Selection)],
    bbox_3857: [f64; 4],
    grid: Option<SampleGrid>,
) -> Result<Vec<Vec<String>>, EngineError> {
    let mut out = Vec::with_capacity(windows.len());
    for (_, range, sel) in windows {
        let win_grid = (*sel == Selection::First).then_some(grid).flatten();
        let urls = catalog
            .query_bbox_3857_in_datetime_async(
                bbox_3857[0],
                bbox_3857[1],
                bbox_3857[2],
                bbox_3857[3],
                range,
                win_grid,
            )
            .await?;
        out.push(urls);
    }
    Ok(out)
}

fn check_windows_availability(
    window_urls: &[Vec<String>],
    referenced_epochs: &[usize],
    mode: crate::stac::EpochFootprintMode,
    empty_err: fn() -> EngineError,
) -> Result<(), EngineError> {
    let empty = match mode {
        crate::stac::EpochFootprintMode::Intersection => referenced_epochs
            .iter()
            .any(|&ep| window_urls.get(ep - 1).is_none_or(Vec::is_empty)),
        crate::stac::EpochFootprintMode::Union => referenced_epochs
            .iter()
            .all(|&ep| window_urls.get(ep - 1).is_none_or(Vec::is_empty)),
    };
    if empty {
        return Err(empty_err());
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn composite_temporal_windows_raster(
    engine: &TileEngine,
    pq: &ParsedQuery,
    windows: &[(EpochWindow, DatetimeRange, Selection)],
    window_urls: &[Vec<String>],
    bbox: [f64; 4],
    dst_crs: &CrsModel,
    dst_epsg: u16,
    out_w: u32,
    out_h: u32,
    poly_mask: Option<&PolygonMask>,
    empty_err: fn() -> EngineError,
) -> Result<TemporalComposite, EngineError> {
    let expr_raw = pq.expr_raw.as_deref().ok_or_else(|| {
        EngineError::BadRequest(
            "dual-window mosaic differencing requires ?expression= (e.g. t2_b1-t1_b1)".into(),
        )
    })?;
    let (mode, referenced_epochs) =
        crate::stac::inspect_temporal_window_expr(expr_raw, windows.len())?;
    check_windows_availability(window_urls, &referenced_epochs, mode, empty_err)?;

    let out_w = out_w.clamp(1, 4096);
    let out_h = out_h.clamp(1, 4096);
    let total_px = (out_w as usize).saturating_mul(out_h as usize);
    let n_epochs = windows.len().max(1);
    let per_window_budget = MAX_MEDIAN_BUFFER_BYTES / n_epochs;

    let mut per_window: Vec<Option<Selected>> = Vec::with_capacity(n_epochs);
    let mut used_assets = Vec::new();
    let mut ref_bands: Option<usize> = None;

    for (w_idx, (_, _, method)) in windows.iter().enumerate() {
        let urls = &window_urls[w_idx][..window_urls[w_idx].len().min(64)];
        if urls.is_empty() {
            per_window.push(None);
            continue;
        }
        let mut fold: Option<Fold> = None;
        let mut taken = 0usize;
        let mut any_ok = false;
        let mut last_err: Option<EngineError> = None;

        for (scene_i, u) in urls.iter().enumerate() {
            if scene_i > 0 {
                tokio::task::consume_budget().await;
            }
            let cog = match engine
                .store
                .open_uri(u)
                .await
                .map(|c| engine.store.with_nodata(&c, pq.nodata))
            {
                Ok(c) => c,
                Err(e) if e.is_fatal() => return Err(EngineError::Io(e)),
                Err(e) => {
                    last_err = Some(crate::engine::asset_fetch_error(u, e));
                    continue;
                }
            };
            let cogs = [cog];
            let full = cogs[0].index.full_res();
            let db = data_band_count(full).max(1);
            let mut scene_bands = if pq.bidx.is_empty() {
                BandRequest::MultiBand {
                    bands_1based: (1..=db).collect(),
                }
            } else {
                for &b in &pq.bidx {
                    if b == 0 || b > full.samples_per_pixel {
                        return Err(EngineError::BadRequest(format!(
                            "band index b{b} out of range (dataset has {} bands)",
                            full.samples_per_pixel
                        )));
                    }
                }
                BandRequest::MultiBand {
                    bands_1based: pq.bidx.clone(),
                }
            };
            if pq.unscale {
                apply_unscale_cogs(&mut scene_bands, &cogs, None);
            }
            let resample = resolve_resample(Some(engine), pq, Some(&cogs[0]), dst_epsg);
            let raw = match render_crs_bbox(&engine.tiler,
                &cogs,
                bbox,
                dst_crs,
                out_w,
                out_h,
                poly_mask,
                &scene_bands,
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
                Err(cogzilla_tiler::TilerError::NotFound(_)) => continue,
                Err(e) => return Err(e.into()),
            };
            any_ok = true;
            if total_px == 0 || raw.len() % (total_px * 4) != 0 {
                continue;
            }
            let nb = raw.len() / (total_px * 4);
            if nb == 0 {
                continue;
            }
            let fold_ref = match &mut fold {
                Some(f) => f,
                None => {
                    if method.by_last_band() && nb < 2 {
                        return Err(EngineError::BadRequest(
                            "pixel_selection by the last band needs at least two bands".into(),
                        ));
                    }
                    Fold::<f32>::check_working_limit(
                        *method,
                        nb,
                        total_px,
                        per_window_budget,
                        "temporal window tile_size, width, height, or band count",
                    )?;
                    let integer = reads_whole_numbers(pq.unscale, &scene_bands, full.sample_type);
                    let absent = pq.nodata.or(cogs[0].index.nodata).unwrap_or(0.0);
                    fold.insert(
                        Fold::new(*method, nb, total_px, integer)
                            .absent_as(absent)
                            .with_quality_expr(pq.quality_expr.as_deref())?,
                    )
                }
            };
            if fold_ref.bands() != nb {
                continue;
            }
            taken += 1;
            Fold::<f32>::check_held_limit(
                *method,
                taken,
                nb,
                total_px,
                per_window_budget,
                "temporal window scene count, tile_size, or band count",
            )?;
            fold_ref.add_le_bytes(&raw);
            used_assets.push(format!("t{}:{u}", w_idx + 1));
            if fold_ref.is_done() {
                break;
            }
        }

        if !any_ok
            && let Some(err) = last_err
        {
            return Err(err);
        }
        let finished = fold.and_then(Fold::finish);
        if let Some(ref sel) = finished {
            ref_bands.get_or_insert(sel.bands);
        }
        per_window.push(finished);
    }

    if per_window.iter().all(Option::is_none) {
        return Err(empty_err());
    }

    let fallback_nb = ref_bands
        .unwrap_or(if pq.bidx.is_empty() { 1 } else { pq.bidx.len() })
        .max(1);
    let mut window_bands = Vec::with_capacity(n_epochs);
    let mut all_planes: Vec<Vec<f32>> = Vec::new();
    for sel_opt in per_window {
        match sel_opt {
            Some(sel) => {
                window_bands.push(sel.bands);
                for b in 0..sel.bands {
                    all_planes.push(sel.values[b * total_px..(b + 1) * total_px].to_vec());
                }
            }
            None => {
                window_bands.push(fallback_nb);
                for _ in 0..fallback_nb {
                    all_planes.push(vec![f32::NAN; total_px]);
                }
            }
        }
    }

    let (rewritten, _, _) =
        crate::stac::rewrite_temporal_window_expr(expr_raw, &window_bands, None)?;
    let orig_parts: Vec<&str> = expression_parts(expr_raw).collect();
    let rw_parts: Vec<&str> = expression_parts(&rewritten).collect();
    let mut out_vals = Vec::with_capacity(rw_parts.len().max(1) * total_px);
    for part in &rw_parts {
        let prog = ExprProgram::compile_with_limit(part, 1024).map_err(|e| {
            EngineError::BadRequest(format!("invalid temporal window expression '{part}': {e}"))
        })?;
        let plane =
            cogzilla_tiler::stac::multi_asset::eval_expr_on_planes(&prog, &all_planes, total_px)?;
        out_vals.extend_from_slice(&plane);
    }

    Ok(TemporalComposite {
        selected: Selected {
            bands: rw_parts.len().max(1),
            values: out_vals,
        },
        used_assets,
        expr_descs: orig_parts.into_iter().map(str::to_string).collect(),
    })
}

#[allow(clippy::too_many_arguments)]
fn encode_temporal_selected_output(
    selected: Selected,
    out_w: u32,
    out_h: u32,
    bbox: [f64; 4],
    epsg: u16,
    fmt: OutputFormat,
    ct: &'static str,
    auto_fmt: bool,
    pq: &ParsedQuery,
) -> Result<(Bytes, &'static str), EngineError> {
    let total_px = (out_w as usize).saturating_mul(out_h as usize);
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
                out_w,
                out_h,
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
                out_w,
                out_h,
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
            "unsupported expression band count {} for visual output (expected 1 or 3; use .tif, .npy, or .f32)",
            selected.bands
        )));
    }
    let dummy_bands = BandRequest::MultiBand {
        bands_1based: (1..=out_nb).collect(),
    };
    let rgba = paint_selected(selected, total_px, &dummy_bands, pq, None)?;
    if auto_fmt {
        return Ok(super::encode_auto_image(
            out_w as usize,
            out_h as usize,
            &rgba,
            pq.jpeg_quality,
            pq.return_mask,
        ));
    }
    let encoded = encode_rgba_output(
        out_w as usize,
        out_h as usize,
        &Bytes::from(rgba),
        fmt,
        pq.return_mask,
    );
    Ok(finalize_image_output(
        encoded,
        ct,
        fmt,
        false,
        out_w,
        out_h,
        bbox,
        epsg,
        pq.jpeg_quality,
        pq.return_mask,
        pq.geotiff_write_options(),
    ))
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn render_temporal_mosaic_tile(
    engine: &TileEngine,
    catalog: Arc<dyn SceneCatalog>,
    tms: &str,
    (z, x, y, sc, ext): (u8, u32, u32, Option<u32>, Option<&str>),
    pq: &ParsedQuery,
    path: &str,
    raw_query: &str,
    if_none_match: Option<&str>,
) -> Resp {
    if z > 30 {
        return to_http_response(
            engine,
            Err(EngineError::BadRequest(format!(
                "invalid zoom level z={z} (expected 0..=30)"
            ))),
            if_none_match,
        );
    }
    let windows = match parse_window_specs(pq) {
        Ok(w) => w,
        Err(e) => return to_http_response(engine, Err(e), if_none_match),
    };
    let Some(tms_def) = cogzilla_tms::lookup_tms(tms) else {
        return to_http_response(
            engine,
            Err(EngineError::NotFound(format!("unknown TileMatrixSet '{tms}'"))),
            if_none_match,
        );
    };
    let tile = TileCoord { z, x, y };
    let query_ts = match sc {
        Some(s) if (1..=4).contains(&s) => s * 256,
        _ => pq.tile_size,
    };
    let Some(buf_bbox) = tms_def.tile_bounds(z, x, y, pq.buffer, query_ts) else {
        return to_http_response(
            engine,
            Err(EngineError::NotFound(format!(
                "tile coordinate ({tms}/{z}/{x}/{y}) out of range"
            ))),
            if_none_match,
        );
    };
    let dst_crs = match tms_def.crs_model() {
        Ok(c) => c,
        Err(e) => return to_http_response(engine, Err(e.into()), if_none_match),
    };
    let out_dim = (query_ts as f32 + 2.0 * pq.buffer).round() as u32;
    let bbox_3857 = if tms_def.epsg == 3857 {
        buf_bbox
    } else {
        match bbox_to_wgs84(buf_bbox, Some(&dst_crs)) {
            Ok(wgs) => wgs84_bbox_to_3857(wgs),
            Err(e) => return to_http_response(engine, Err(e), if_none_match),
        }
    };
    let grid = SampleGrid::for_image(out_dim, out_dim, tms_def.epsg == 3857);
    let window_urls = match query_catalog_windows(catalog.as_ref(), &windows, bbox_3857, grid).await {
        Ok(u) => u,
        Err(e) => return to_http_response(engine, Err(e), if_none_match),
    };

    let all_urls: Vec<String> = window_urls.iter().flatten().cloned().collect();
    let _ = engine.store.ensure_uris_fresh(&all_urls).await;
    engine.sync_tile_cache_epoch();

    let cache_key = cache_key_for_windows(path, raw_query, &windows, &window_urls);
    let used_assets_out = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
    let used_assets_inner = Arc::clone(&used_assets_out);
    let auto_fmt = ext.is_none() && pq.format_param.is_none();

    let pq_owned = pq.clone();
    let windows_owned = windows.clone();
    let urls_owned = window_urls.clone();
    let dst_epsg = tms_def.epsg;

    let cached = engine
        .tile_cache
        .get_or_render(cache_key, || async move {
            let mut pq_fmt = pq_owned.clone();
            pq_fmt.expr_raw = None;
            pq_fmt.algorithm = None;
            let (treq, ct) = build_tile_request(
                Some(engine),
                tile,
                sc,
                ext,
                &pq_fmt,
                1,
                SampleType::Float32,
                false,
                None,
            )?;
            let comp = composite_temporal_windows_raster(
                engine,
                &pq_owned,
                &windows_owned,
                &urls_owned,
                buf_bbox,
                &dst_crs,
                dst_epsg,
                out_dim,
                out_dim,
                None,
                || EngineError::NoContent,
            )
            .await?;
            if let Ok(mut guard) = used_assets_inner.lock() {
                *guard = comp.used_assets;
            }
            let fmt = if ct == super::GEOTIFF_CONTENT_TYPE {
                OutputFormat::RawF32
            } else {
                treq.format
            };
            encode_temporal_selected_output(
                comp.selected,
                out_dim,
                out_dim,
                buf_bbox,
                dst_epsg,
                fmt,
                ct,
                auto_fmt,
                &pq_owned,
            )
        })
        .await;

    let mut resp = to_http_response_cached(engine, cached, if_none_match);
    attach_tile_geo_headers(&mut resp, tms, z, x, y, sc, pq);
    if resp.status() == StatusCode::OK {
        let mut used = used_assets_out.lock().map(|g| g.clone()).unwrap_or_default();
        if used.is_empty() {
            for (i, ulist) in window_urls.iter().enumerate() {
                for u in ulist {
                    used.push(format!("t{}:{u}", i + 1));
                }
            }
        }
        attach_x_assets(&mut resp, &used);
    }
    resp
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn render_temporal_mosaic_bbox(
    engine: &TileEngine,
    catalog: &dyn SceneCatalog,
    out_bbox: [f64; 4],
    wgs_bbox: [f64; 4],
    dst_crs: &CrsModel,
    dst_epsg: u16,
    out_w: u32,
    out_h: u32,
    poly_mask: Option<&PolygonMask>,
    pq: &ParsedQuery,
    ext: &str,
) -> Result<(Bytes, &'static str, Vec<String>), EngineError> {
    let windows = parse_window_specs(pq)?;
    let (fmt, ct) = parse_ext_format(ext, pq.webp_quality, pq.jpeg_quality)?;
    let eff_fmt = if ct == super::GEOTIFF_CONTENT_TYPE {
        OutputFormat::RawF32
    } else {
        fmt
    };
    let bbox_3857 = wgs84_bbox_to_3857(wgs_bbox);
    let grid = SampleGrid::for_image(out_w.max(1), out_h.max(1), dst_epsg == 3857);
    let window_urls = query_catalog_windows(catalog, &windows, bbox_3857, grid).await?;
    let comp = composite_temporal_windows_raster(
        engine,
        pq,
        &windows,
        &window_urls,
        out_bbox,
        dst_crs,
        dst_epsg,
        out_w,
        out_h,
        poly_mask,
        || EngineError::NotFound("no matching scenes in temporal windows".into()),
    )
    .await?;
    let (bytes, ct) = encode_temporal_selected_output(
        comp.selected,
        out_w,
        out_h,
        out_bbox,
        dst_epsg,
        eff_fmt,
        ct,
        false,
        pq,
    )?;
    Ok((bytes, ct, comp.used_assets))
}

/// Dispatch dual/multi-window requests for `/mosaic/{name}/*` (bbox, feature, point, points,
/// profile, statistics, tiles) sharing a resolved `Arc<dyn SceneCatalog>`.
#[allow(clippy::too_many_arguments)]
pub(super) async fn handle_catalog_subroute<B>(
    engine: Arc<TileEngine>,
    catalog: Arc<dyn SceneCatalog>,
    method: Method,
    sub: &[&str],
    pq: ParsedQuery,
    req: hyper::Request<B>,
    path: &str,
    raw_query: &str,
    if_none_match: Option<&str>,
) -> Resp
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    if matches!(sub, ["statistics"]) && matches!(method, Method::GET | Method::POST) {
        return match stats::handle_temporal_mosaic_statistics(&engine, &method, pq, catalog, req).await {
            Ok(r) => r,
            Err(e) => super::error_to_http_response(&e),
        };
    }

    let mut geo_meta = None;
    let mut x_assets = Vec::new();
    let res: Result<(Bytes, &'static str), EngineError> = match (&method, sub) {
        (&Method::GET, ["point", coord]) => {
            points::handle_temporal_mosaic_point(&engine, catalog.as_ref(), coord, &pq)
                .await
                .map(|(b, ct, u)| {
                    x_assets = u;
                    (b, ct)
                })
        }
        (&Method::POST, ["points"]) => async {
            let body_bytes = read_limited_body(req.into_body()).await?;
            let (b, ct, u) =
                points::handle_temporal_mosaic_points(&engine, &pq, catalog.as_ref(), &body_bytes)
                    .await?;
            x_assets = u;
            Ok((b, ct))
        }
        .await,
        (&Method::POST, ["profile"]) => async {
            let body_bytes = read_limited_body(req.into_body()).await?;
            let (b, ct, u) = points::handle_temporal_mosaic_profile(
                &engine,
                &pq,
                catalog.as_ref(),
                raw_query,
                &body_bytes,
            )
            .await?;
            x_assets = u;
            Ok((b, ct))
        }
        .await,
        (&Method::GET, ["bbox", bbox_seg]) | (&Method::GET, ["bbox", bbox_seg, _]) => async {
            let dims_ext_opt = (sub.len() == 3).then_some(sub[2]);
            let Some((raw_bbox, bbox_ext)) = super::parse_bbox4(bbox_seg) else {
                return Err(EngineError::BadRequest("invalid bbox".into()));
            };
            let bbox = resolve_input_bbox(raw_bbox, pq.coord_crs.as_ref())?;
            let (explicit_dims, ext_opt) = match dims_ext_opt {
                Some(de) => {
                    let (w, h, e) = parse_wxh_ext(de).map_err(EngineError::BadRequest)?;
                    (Some((w, h)), e)
                }
                None => (None, bbox_ext),
            };
            let wgs_bbox = bbox_to_wgs84(bbox, pq.coord_crs.as_ref())?;
            let (dst_crs, dst_epsg) = resolve_bbox_dst_crs(&pq).unwrap_or({
                if pq.coord_crs_3857 {
                    (CrsModel::Epsg3857, 3857)
                } else {
                    (CrsModel::Geographic, 4326)
                }
            });
            let out_bbox = if pq.coord_crs_epsg == Some(dst_epsg) {
                bbox
            } else {
                reproject_wgs84_bounds(wgs_bbox, &dst_crs)?
            };
            let (out_w, out_h) = explicit_dims.unwrap_or_else(|| {
                let (dw, dh) = aspect_preserving_dims(out_bbox, pq.max_size);
                resolve_query_dims(dw, dh, pq.width, pq.height)
            });
            let ext = ext_opt.or(pq.format_param.as_deref()).unwrap_or("png");
            let (b, ct, used) = render_temporal_mosaic_bbox(
                &engine,
                catalog.as_ref(),
                out_bbox,
                wgs_bbox,
                &dst_crs,
                dst_epsg,
                out_w,
                out_h,
                None,
                &pq,
                ext,
            )
            .await?;
            x_assets = used;
            geo_meta = Some((out_bbox, Some(dst_epsg), false));
            Ok((b, ct))
        }
        .await,
        (&Method::POST, [s]) if *s == "feature" || s.starts_with("feature.") => {
            handle_temporal_feature(
                &engine,
                catalog.as_ref(),
                &pq,
                None,
                s.strip_prefix("feature."),
                req,
                &mut geo_meta,
                &mut x_assets,
            )
            .await
        }
        (&Method::POST, ["feature", dims_ext]) => {
            handle_temporal_feature(
                &engine,
                catalog.as_ref(),
                &pq,
                Some(dims_ext),
                None,
                req,
                &mut geo_meta,
                &mut x_assets,
            )
            .await
        }
        _ => return super::json_error_resp(StatusCode::NOT_FOUND, path),
    };

    let mut resp = to_http_response(&engine, res, if_none_match);
    if let Some((b, epsg, is_crs84)) = geo_meta {
        attach_geo_headers(&mut resp, b, epsg, is_crs84);
    }
    attach_x_assets(&mut resp, &x_assets);
    resp
}

#[allow(clippy::too_many_arguments)]
async fn handle_temporal_feature<B>(
    engine: &TileEngine,
    catalog: &dyn SceneCatalog,
    pq: &ParsedQuery,
    dims_ext_opt: Option<&str>,
    feat_ext_opt: Option<&str>,
    req: hyper::Request<B>,
    geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>,
    x_assets: &mut Vec<String>,
) -> Result<(Bytes, &'static str), EngineError>
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let (explicit_dims, ext_opt) = match dims_ext_opt {
        Some(de) => {
            let (w, h, e) = parse_wxh_ext(de).map_err(EngineError::BadRequest)?;
            (Some((w, h)), e)
        }
        None => (None, feat_ext_opt),
    };
    let body_bytes = read_limited_body(req.into_body()).await?;
    let geojson: Value = serde_json::from_slice(&body_bytes)
        .map_err(|e| EngineError::BadRequest(format!("invalid GeoJSON: {e}")))?;
    let (mask, wgs_bbox) = PolygonMask::from_geojson_in_crs(&geojson, pq.coord_crs.as_ref())?;
    let (dst_crs, dst_epsg) = resolve_bbox_dst_crs(pq).unwrap_or((CrsModel::Geographic, 4326));
    let out_bbox = if pq.coord_crs_epsg == Some(dst_epsg) {
        mask.raw_bbox
    } else if let Some(b) = mask.bbox_in_crs(&dst_crs) {
        b
    } else {
        reproject_wgs84_bounds(wgs_bbox, &dst_crs)?
    };
    let (out_w, out_h) = explicit_dims.unwrap_or_else(|| {
        let (dw, dh) = aspect_preserving_dims(out_bbox, pq.max_size);
        resolve_query_dims(dw, dh, pq.width, pq.height)
    });
    let mask_opt = pq.shape_mask.then_some(&mask);
    let ext = ext_opt.or(pq.format_param.as_deref()).unwrap_or("png");
    let (b, ct, used) = render_temporal_mosaic_bbox(
        engine, catalog, out_bbox, wgs_bbox, &dst_crs, dst_epsg, out_w, out_h, mask_opt, pq, ext,
    )
    .await?;
    *x_assets = used;
    *geo_meta = Some((out_bbox, Some(dst_epsg), false));
    Ok((b, ct))
}
