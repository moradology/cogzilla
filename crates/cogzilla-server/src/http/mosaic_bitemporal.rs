//! Dual/multi-window temporal mosaic composite differencing (`datetime_a`..`datetime_d`,
//! `pixel_selection_a`..`pixel_selection_d`) across `/mosaicjson/*` and `/mosaic/*` (#800).

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use bytes::Bytes;
use cogzilla_kernel::OutputFormat;
use cogzilla_kernel::expr_vm::ExprProgram;
use cogzilla_proj::{CrsModel, TileCoord};
use cogzilla_raster::SampleType;
use cogzilla_raster::coverage::SampleGrid;
use hyper::{Method, StatusCode};
use serde_json::Value;

use cogzilla_catalog::catalog::{DatetimeRange, SceneCatalog, load_catalog_json_str, wgs84_bbox_to_3857};
use crate::engine::{BandRequest, EngineError, TileEngine};
use crate::stats::point_batch::{
    SampledPointMatrix, normalize_batch_coords, sample_cog_points_at_ifd,
};
use cogzilla_tiler::profile::{
    MAX_PROFILE_OUTPUT_SAMPLES, ProfileSampling, discretize_geodesic_profile,
    discretize_native_profile, normalize_profile_parts, parse_profile_body, parse_profile_params,
    select_cog_profile_ifd,
};
use crate::stats::{PolygonMask, compute_f32_band_stats, compute_f32_band_stats_with_engine, query_point, render_crs_bbox};

use super::analytics::{
    apply_batch_expression, build_points_response_json, build_profile_response_json,
    parse_points_body,
};
use cogzilla_catalog::pixel_selection::{Fold, Selected, Selection};
use super::query::EpochWindow;
use super::{
    MAX_MEDIAN_BUFFER_BYTES, MAX_POST_BODY_BYTES, ParsedQuery, Resp, apply_unscale_cogs,
    aspect_preserving_dims, attach_geo_headers, attach_tile_geo_headers, attach_x_assets,
    bbox_to_wgs84, build_stats_options, build_tile_request, coord_to_lonlat, data_band_count,
    encode_rgba_output, expression_parts, finalize_image_output,
    lonlat_deg_to_mercator, paint_selected, parse_ext_format, parse_feature_mask_or_null,
    parse_point_coord, parse_wxh_ext, read_limited_body, reads_whole_numbers,
    reproject_wgs84_bounds, resolve_bbox_dst_crs, resolve_input_bbox, resolve_query_dims,
    resolve_resample, run_feature_collection_stats, to_http_response, to_http_response_cached,
    wrap_geotiff_fmt,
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
    let bytes = engine
        .store
        .fetch_uri_bytes(uri, MAX_POST_BODY_BYTES)
        .await?;
    let decoded_buf: Vec<u8>;
    let json_bytes: &[u8] = if bytes.len() >= 2 && bytes[0] == 0x1f && bytes[1] == 0x8b {
        decoded_buf = cogzilla_codec::decompress_gzip_limited(&bytes, MAX_POST_BODY_BYTES)
            .map_err(|e| EngineError::BadRequest(format!("invalid gzipped catalog: {e}")))?;
        &decoded_buf
    } else {
        &bytes
    };
    let text = String::from_utf8_lossy(json_bytes);
    load_catalog_json_str(&text).map_err(EngineError::BadRequest)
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
    match mode {
        crate::stac::EpochFootprintMode::Intersection => {
            if referenced_epochs
                .iter()
                .any(|&ep| window_urls.get(ep - 1).is_none_or(Vec::is_empty))
            {
                return Err(empty_err());
            }
        }
        crate::stac::EpochFootprintMode::Union => {
            if referenced_epochs
                .iter()
                .all(|&ep| window_urls.get(ep - 1).is_none_or(Vec::is_empty))
            {
                return Err(empty_err());
            }
        }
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
            let raw = match render_crs_bbox(
                engine,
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
                Err(EngineError::NotFound(_)) => continue,
                Err(e) => return Err(e),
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
        // `fold` has been consumed here, releasing this window's buffer before the next epoch.
        per_window.push(finished);
    }

    if per_window.iter().all(Option::is_none) {
        return Err(empty_err());
    }

    let fallback_nb = ref_bands
        .unwrap_or(if pq.bidx.is_empty() { 1 } else { pq.bidx.len() })
        .max(1);
    let mut window_bands = Vec::with_capacity(n_epochs);
    let mut stacked_planes: Vec<f32> = Vec::new();
    for sel_opt in per_window {
        match sel_opt {
            Some(sel) => {
                window_bands.push(sel.bands);
                stacked_planes.extend_from_slice(&sel.values);
            }
            None => {
                window_bands.push(fallback_nb);
                stacked_planes.resize(stacked_planes.len() + fallback_nb * total_px, f32::NAN);
            }
        }
    }

    let (rewritten, _, _) =
        crate::stac::rewrite_temporal_window_expr(expr_raw, &window_bands, None)?;
    let orig_parts: Vec<&str> = expression_parts(expr_raw).collect();
    let rw_parts: Vec<&str> = expression_parts(&rewritten).collect();
    let mut progs = Vec::with_capacity(rw_parts.len());
    for part in &rw_parts {
        let prog = ExprProgram::compile_with_limit(part, 1024).map_err(|e| {
            EngineError::BadRequest(format!("invalid temporal window expression '{part}': {e}"))
        })?;
        progs.push(prog);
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
                slot_vals[si] = stacked_planes[(band_1 as usize - 1) * total_px + px];
            }
            out_vals[bi * total_px + px] = prog.eval(&slot_vals[..prog.used_bands.len()]);
        }
    }

    let expr_descs = orig_parts.into_iter().map(str::to_string).collect();
    Ok(TemporalComposite {
        selected: Selected {
            bands: out_bands,
            values: out_vals,
        },
        used_assets,
        expr_descs,
    })
}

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
    let raw_rgba = Bytes::from(rgba);
    let encoded = encode_rgba_output(
        out_w as usize,
        out_h as usize,
        &raw_rgba,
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
    let Some(tms_def) = crate::tms::lookup_tms(tms) else {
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
        Err(e) => return to_http_response(engine, Err(e), if_none_match),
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
            let fmt = if matches!(treq.format, OutputFormat::RawF32 | OutputFormat::Npy)
                || ct == super::GEOTIFF_CONTENT_TYPE
            {
                if ct == super::GEOTIFF_CONTENT_TYPE {
                    OutputFormat::RawF32
                } else {
                    treq.format
                }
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
        let mut used = used_assets_out
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();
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

pub(super) async fn handle_temporal_mosaic_point(
    engine: &TileEngine,
    catalog: &dyn SceneCatalog,
    coord: &str,
    pq: &ParsedQuery,
) -> Result<(Bytes, &'static str, Vec<String>), EngineError> {
    let windows = parse_window_specs(pq)?;
    let expr_raw = pq.expr_raw.as_deref().ok_or_else(|| {
        EngineError::BadRequest("dual-window mosaic point requires ?expression=".into())
    })?;
    let (mode, referenced_epochs) =
        crate::stac::inspect_temporal_window_expr(expr_raw, windows.len())?;
    let Some((x, y)) = parse_point_coord(coord) else {
        return Err(EngineError::BadRequest("expected /point/{lon},{lat}".into()));
    };
    let (lon, lat) = coord_to_lonlat(x, y, pq.coord_crs.as_ref())?;
    let (mx, my) = if pq.coord_crs_3857 {
        (x, y)
    } else {
        lonlat_deg_to_mercator(lon, lat)
    };
    let eps = 1e-6;
    let window_urls = query_catalog_windows(
        catalog,
        &windows,
        [mx - eps, my - eps, mx + eps, my + eps],
        None,
    )
    .await?;
    check_windows_availability(&window_urls, &referenced_epochs, mode, || EngineError::NoContent)?;

    let mut per_win_vals: Vec<Option<Vec<f64>>> = Vec::with_capacity(windows.len());
    let mut used_assets = Vec::new();
    let mut ref_bands = None;

    for (w_idx, (_, _, method)) in windows.iter().enumerate() {
        let urls = &window_urls[w_idx][..window_urls[w_idx].len().min(64)];
        if urls.is_empty() {
            per_win_vals.push(None);
            continue;
        }
        let mut fold: Option<Fold<f64>> = None;
        let mut raw_nb_opt: Option<usize> = None;
        let mut any_hit = false;

        for u in urls {
            let cog = match engine
                .store
                .open_uri(u)
                .await
                .map(|c| engine.store.with_nodata(&c, pq.nodata))
            {
                Ok(c) => c,
                Err(e) if e.is_fatal() => return Err(EngineError::Io(e)),
                Err(_) => continue,
            };
            let pt = match query_point(engine, &cog, lon, lat, pq.unscale, pq.nodata).await {
                Ok(p) => p,
                Err(EngineError::NotFound(_)) => continue,
                Err(e) => return Err(e),
            };
            let vals_all: Vec<f64> = pt["values"]
                .as_array()
                .map(|arr| arr.iter().map(|v| v.as_f64().unwrap_or(f64::NAN)).collect())
                .unwrap_or_default();
            let sel_vals: Vec<f64> = if pq.bidx.is_empty() {
                vals_all
            } else {
                let mut out = Vec::with_capacity(pq.bidx.len());
                for &b in &pq.bidx {
                    if b == 0 || b as usize > vals_all.len() {
                        return Err(EngineError::BadRequest(format!(
                            "band index b{b} out of range (dataset has {} bands)",
                            vals_all.len()
                        )));
                    }
                    out.push(vals_all[b as usize - 1]);
                }
                out
            };
            let nb = sel_vals.len();
            if nb == 0 {
                continue;
            }
            let f = match &mut fold {
                Some(f) => f,
                None => {
                    if method.by_last_band() && nb < 2 {
                        return Err(EngineError::BadRequest(
                            "lastbandlow/lastbandhigh pixel_selection requires at least 2 bands"
                                .into(),
                        ));
                    }
                    raw_nb_opt = Some(nb);
                    let mut nf = Fold::<f64>::new(*method, nb, 1, false);
                    if let Some(nd) = pq.nodata {
                        nf = nf.absent_as(f64::from(nd));
                    }
                    if let Some(qe) = pq.quality_expr.as_deref() {
                        nf = nf.with_quality_expr(Some(qe))?;
                    }
                    fold.insert(nf)
                }
            };
            if raw_nb_opt == Some(nb) {
                any_hit = true;
                used_assets.push(format!("t{}:{u}", w_idx + 1));
                f.add(sel_vals.into_iter());
                if f.is_done() {
                    break;
                }
            }
        }
        if !any_hit {
            per_win_vals.push(None);
            continue;
        }
        let res_vals = match fold.and_then(Fold::finish) {
            Some(sel) => sel.values,
            None => vec![f64::NAN; raw_nb_opt.unwrap_or(1)],
        };
        ref_bands.get_or_insert(res_vals.len());
        per_win_vals.push(Some(res_vals));
    }

    if per_win_vals.iter().all(Option::is_none) {
        return Err(EngineError::NoContent);
    }
    let fallback_nb = ref_bands
        .unwrap_or(if pq.bidx.is_empty() { 1 } else { pq.bidx.len() })
        .max(1);
    let mut window_bands = Vec::with_capacity(windows.len());
    let mut stacked_row: Vec<f64> = Vec::new();
    for v_opt in per_win_vals {
        match v_opt {
            Some(v) => {
                window_bands.push(v.len());
                stacked_row.extend_from_slice(&v);
            }
            None => {
                window_bands.push(fallback_nb);
                stacked_row.resize(stacked_row.len() + fallback_nb, f64::NAN);
            }
        }
    }
    let (rewritten, _, _) =
        crate::stac::rewrite_temporal_window_expr(expr_raw, &window_bands, None)?;
    let prog = cogzilla_catalog::point_expr::Program::parse(&rewritten, stacked_row.len())
        .map_err(EngineError::BadRequest)?;
    let n_parts = prog.len();
    let orig_parts: Vec<String> = expression_parts(expr_raw).map(str::to_string).collect();
    let mut out_json = Vec::with_capacity(n_parts);
    let mut band_names = Vec::with_capacity(n_parts);
    for p in 0..n_parts {
        let val = prog.eval(p, &stacked_row);
        out_json.push(if val.is_finite() {
            Value::from(val)
        } else {
            Value::Null
        });
        band_names.push(format!("b{}", p + 1));
    }
    if out_json.iter().all(Value::is_null)
        && mode == crate::stac::EpochFootprintMode::Intersection
    {
        return Err(EngineError::NoContent);
    }
    let body = serde_json::json!({
        "coordinates": [x, y],
        "values": out_json,
        "band_names": band_names,
        "band_descriptions": orig_parts,
    });
    Ok((Bytes::from(body.to_string()), "application/json", used_assets))
}

#[allow(clippy::too_many_arguments)]
async fn sample_temporal_mosaic_matrix(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    catalog: &dyn SceneCatalog,
    windows: &[(EpochWindow, DatetimeRange, Selection)],
    lonlat_pts: &[(f64, f64)],
    resample: cogzilla_kernel::ResampleMode,
    ds_m: Option<f64>,
) -> Result<(SampledPointMatrix, Vec<String>), EngineError> {
    let expr_raw = pq.expr_raw.as_deref().ok_or_else(|| {
        EngineError::BadRequest("dual-window mosaic batch sampling requires ?expression=".into())
    })?;
    let (mode, referenced_epochs) =
        crate::stac::inspect_temporal_window_expr(expr_raw, windows.len())?;

    let cfg = crate::config::Config::global();
    let n_pts = lonlat_pts.len();
    let band_sel: &[u16] = &pq.bidx;
    let eps = 1e-6;
    let mut per_window_mats: Vec<Option<(Vec<String>, Vec<Vec<f64>>)>> =
        Vec::with_capacity(windows.len());
    let mut used_assets = Vec::new();
    let mut ref_nb: Option<usize> = None;

    for (w_idx, (_, range, method)) in windows.iter().enumerate() {
        let mut point_scene_order: Vec<Vec<String>> = vec![Vec::new(); n_pts];
        let mut asset_point_indices: HashMap<String, Vec<usize>> = HashMap::new();
        let mut ordered_assets: Vec<String> = Vec::new();
        let mut seen_assets: HashSet<String> = HashSet::new();

        for (pt_i, &(lon, lat)) in lonlat_pts.iter().enumerate() {
            let (mx, my) = cogzilla_proj::mercator::lonlat_deg_to_mercator(lon, lat);
            let urls = catalog
                .query_bbox_3857_in_datetime_async(mx - eps, my - eps, mx + eps, my + eps, range, None)
                .await?;
            let capped: Vec<String> = urls.into_iter().take(64).collect();
            for url in &capped {
                if seen_assets.insert(url.clone()) {
                    ordered_assets.push(url.clone());
                }
                asset_point_indices.entry(url.clone()).or_default().push(pt_i);
            }
            point_scene_order[pt_i] = capped;
        }

        if ordered_assets.is_empty() {
            per_window_mats.push(None);
            continue;
        }

        let mut asset_samples: HashMap<String, SampledPointMatrix> =
            HashMap::with_capacity(ordered_assets.len());
        let mut ref_names: Option<Vec<String>> = None;
        for asset_url in ordered_assets {
            let pt_idxs = &asset_point_indices[&asset_url];
            let sub_pts: Vec<(f64, f64)> = pt_idxs.iter().map(|&i| lonlat_pts[i]).collect();
            let cog = match engine
                .store
                .open_uri(&asset_url)
                .await
                .map(|c| engine.store.with_nodata(&c, pq.nodata))
            {
                Ok(c) => c,
                Err(e) if e.is_fatal() => return Err(EngineError::Io(e)),
                Err(_) => continue,
            };
            let ifd_idx = match ds_m {
                Some(d) if d > 0.0 => {
                    let crs = engine.get_or_build_crs(&cog)?;
                    select_cog_profile_ifd(&cog, &crs, d)
                }
                _ => 0,
            };
            let mat = sample_cog_points_at_ifd(
                engine,
                &cog,
                ifd_idx,
                &sub_pts,
                (!band_sel.is_empty()).then_some(band_sel),
                resample,
                pq.unscale,
                pq.nodata,
                cfg.max_batch_blocks,
            )
            .await?;
            if ref_names.is_none() {
                ref_names = Some(mat.band_names.clone());
            }
            used_assets.push(format!("t{}:{asset_url}", w_idx + 1));
            asset_samples.insert(asset_url, mat);
        }

        let Some(band_names) = ref_names else {
            per_window_mats.push(None);
            continue;
        };
        let raw_nb = band_names.len().max(1);
        if method.by_last_band() && raw_nb < 2 {
            return Err(EngineError::BadRequest(
                "lastbandlow/lastbandhigh pixel_selection requires at least 2 bands".into(),
            ));
        }

        let mut scene_local_pos: HashMap<String, HashMap<usize, usize>> = HashMap::new();
        for (url, idxs) in &asset_point_indices {
            let mut m = HashMap::with_capacity(idxs.len());
            for (slot, &pt_i) in idxs.iter().enumerate() {
                m.insert(pt_i, slot);
            }
            scene_local_pos.insert(url.clone(), m);
        }

        let mut out_rows = Vec::with_capacity(n_pts);
        for (pt_i, scene_urls) in point_scene_order.iter().enumerate() {
            let mut fold = Fold::<f64>::new(*method, raw_nb, 1, false);
            if let Some(nd) = pq.nodata {
                fold = fold.absent_as(f64::from(nd));
            }
            if let Some(qe) = pq.quality_expr.as_deref() {
                fold = fold.with_quality_expr(Some(qe))?;
            }
            for url in scene_urls {
                if let Some(mat) = asset_samples.get(url)
                    && let Some(&local_i) = scene_local_pos.get(url).and_then(|m| m.get(&pt_i))
                {
                    let row = &mat.rows[local_i];
                    if row.len() == raw_nb {
                        fold.add(row.iter().copied());
                        if fold.is_done() {
                            break;
                        }
                    }
                }
            }
            let out_nb = if *method == Selection::Count {
                1
            } else if method.by_last_band() {
                raw_nb - 1
            } else {
                raw_nb
            };
            let folded = match fold.finish() {
                Some(sel) => sel.values,
                None => vec![f64::NAN; out_nb],
            };
            out_rows.push(folded);
        }
        let eff_nb = out_rows.first().map_or(raw_nb, Vec::len);
        ref_nb.get_or_insert(eff_nb);
        per_window_mats.push(Some((band_names, out_rows)));
    }

    let any_missing = referenced_epochs
        .iter()
        .any(|&ep| per_window_mats.get(ep - 1).is_none_or(Option::is_none));
    let all_missing = referenced_epochs
        .iter()
        .all(|&ep| per_window_mats.get(ep - 1).is_none_or(Option::is_none));
    if (mode == crate::stac::EpochFootprintMode::Intersection && any_missing) || all_missing {
        return Err(EngineError::NotFound(
            "no intersecting scenes across temporal windows for requested points".into(),
        ));
    }

    let fallback_nb = ref_nb.unwrap_or(1).max(1);
    let mut window_bands = Vec::with_capacity(windows.len());
    let mut merged_rows: Vec<Vec<f64>> = vec![Vec::new(); n_pts];
    let mut merged_names = Vec::new();
    for (w_idx, mat_opt) in per_window_mats.into_iter().enumerate() {
        match mat_opt {
            Some((names, rows)) => {
                let nb = rows.first().map_or(names.len(), Vec::len).max(1);
                window_bands.push(nb);
                for k in 0..nb {
                    merged_names.push(format!("t{}_b{}", w_idx + 1, k + 1));
                }
                for (pt_i, row) in rows.into_iter().enumerate() {
                    merged_rows[pt_i].extend(row);
                }
            }
            None => {
                window_bands.push(fallback_nb);
                for k in 0..fallback_nb {
                    merged_names.push(format!("t{}_b{}", w_idx + 1, k + 1));
                }
                for row in &mut merged_rows {
                    row.resize(row.len() + fallback_nb, f64::NAN);
                }
            }
        }
    }

    let (rewritten, _, _) =
        crate::stac::rewrite_temporal_window_expr(expr_raw, &window_bands, None)?;
    let mat = SampledPointMatrix {
        band_names: merged_names.clone(),
        band_descriptions: merged_names,
        rows: merged_rows,
        blocks_fetched: 0,
        in_bounds_points: n_pts,
    };
    let out_mat = apply_batch_expression(mat, Some(&rewritten))?;
    Ok((out_mat, used_assets))
}

pub(super) async fn handle_temporal_mosaic_points(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    catalog: &dyn SceneCatalog,
    body_bytes: &[u8],
) -> Result<(Bytes, &'static str, Vec<String>), EngineError> {
    let windows = parse_window_specs(pq)?;
    let (raw_coords, body_crs) = parse_points_body(body_bytes)?;
    let cfg = crate::config::Config::global();
    let eff_crs = pq.coord_crs.as_ref().or(body_crs.as_ref());
    let lonlat_pts = normalize_batch_coords(&raw_coords, eff_crs, cfg.max_batch_points)?;
    let (matrix, used) = sample_temporal_mosaic_matrix(
        engine,
        pq,
        catalog,
        &windows,
        &lonlat_pts,
        pq.resample,
        None,
    )
    .await?;
    let body = build_points_response_json(&raw_coords, &matrix);
    Ok((Bytes::from(body.to_string()), "application/json", used))
}

pub(super) async fn handle_temporal_mosaic_profile(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    catalog: &dyn SceneCatalog,
    raw_query: &str,
    body_bytes: &[u8],
) -> Result<(Bytes, &'static str, Vec<String>), EngineError> {
    let windows = parse_window_specs(pq)?;
    let resample_explicit = pq
        .keys
        .iter()
        .any(|k| matches!(k.as_str(), "resample" | "resampling"));
    let params = parse_profile_params(raw_query, pq.resample, resample_explicit)?;
    let (raw_parts, is_multi, body_crs) = parse_profile_body(body_bytes)?;
    let eff_crs = pq.coord_crs.as_ref().or(body_crs.as_ref());
    let norm_parts = normalize_profile_parts(&raw_parts, eff_crs)?;

    let (prof, ds_m) = match params.sampling {
        ProfileSampling::NativeGrid => {
            let mut mx_min = f64::INFINITY;
            let mut my_min = f64::INFINITY;
            let mut mx_max = f64::NEG_INFINITY;
            let mut my_max = f64::NEG_INFINITY;
            for part in &norm_parts {
                for &(lon, lat) in part {
                    let (mx, my) = cogzilla_proj::mercator::lonlat_deg_to_mercator(lon, lat);
                    if mx.is_finite() && my.is_finite() {
                        mx_min = mx_min.min(mx);
                        my_min = my_min.min(my);
                        mx_max = mx_max.max(mx);
                        my_max = my_max.max(my);
                    }
                }
            }
            let candidates = if mx_min.is_finite() {
                catalog
                    .query_bbox_3857_in_datetime_async(
                        mx_min,
                        my_min,
                        mx_max,
                        my_max,
                        &windows[0].1,
                        None,
                    )
                    .await?
            } else {
                Vec::new()
            };
            let first_url = candidates.first().ok_or_else(|| {
                EngineError::NotFound("profile transect is completely outside mosaic bounds".into())
            })?;
            let cog = engine
                .store
                .open_uri(first_url)
                .await
                .map_err(|e| crate::engine::asset_fetch_error(first_url, e))?;
            let crs = engine.get_or_build_crs(&cog)?;
            let ifd0 = cog.index.full_res();
            let p = discretize_native_profile(
                &norm_parts,
                is_multi,
                &crs,
                &ifd0.pixel_to_crs,
                ifd0.width,
                ifd0.height,
                MAX_PROFILE_OUTPUT_SAMPLES,
            )?;
            (p, None)
        }
        sampling => {
            let p = discretize_geodesic_profile(
                &norm_parts,
                is_multi,
                &sampling,
                MAX_PROFILE_OUTPUT_SAMPLES,
            )?;
            let step = p.avg_step_m();
            (p, Some(step))
        }
    };

    let (matrix, used) = sample_temporal_mosaic_matrix(
        engine,
        pq,
        catalog,
        &windows,
        &prof.lonlat_pts,
        params.resample,
        ds_m,
    )
    .await?;
    let body = build_profile_response_json(&prof, &matrix)?;
    Ok((Bytes::from(body.to_string()), "application/json", used))
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn handle_temporal_mosaic_statistics<B>(
    engine: &Arc<TileEngine>,
    method: &Method,
    pq: ParsedQuery,
    catalog: Arc<dyn SceneCatalog>,
    req: hyper::Request<B>,
) -> Result<Resp, EngineError>
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let windows = Arc::new(parse_window_specs(&pq)?);
    let accept_hdr = req
        .headers()
        .get(hyper::header::ACCEPT)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let ndjson = super::statistics::wants_ndjson(accept_hdr.as_deref(), pq.format_param.as_deref());
    let body_bytes = if *method == Method::POST {
        read_limited_body(req.into_body()).await?
    } else {
        Bytes::new()
    };
    super::statistics::reject_zones_url_with_body(pq.zones_url.as_deref(), &body_bytes)?;

    let cat_bounds = catalog.bounds_wgs84();
    let stats_opts = build_stats_options(&pq, false)?;
    let pq_shared = Arc::new(pq.clone());

    let compute_for_mask = {
        let eng_m = Arc::clone(engine);
        let cat_m = Arc::clone(&catalog);
        let win_m = Arc::clone(&windows);
        let opts_m = stats_opts.clone();
        let pq_m = Arc::clone(&pq_shared);
        Arc::new(move |mask: Arc<PolygonMask>, mut bbox: [f64; 4]| {
            let eng = Arc::clone(&eng_m);
            let cat_c = Arc::clone(&cat_m);
            let wins_c = Arc::clone(&win_m);
            let opts = opts_m.clone();
            let pq_c = Arc::clone(&pq_m);
            async move {
                if mask.is_empty() {
                    let mut empty = compute_f32_band_stats(&[], "b1", &opts);
                    if let Some(o) = empty.as_object_mut() {
                        o.insert("area".into(), Value::Null);
                    }
                    return Ok((serde_json::json!({"b1": empty}), Vec::new()));
                }
                if bbox[2] <= bbox[0] {
                    bbox[0] -= 1e-4;
                    bbox[2] += 1e-4;
                }
                if bbox[3] <= bbox[1] {
                    bbox[1] -= 1e-4;
                    bbox[3] += 1e-4;
                }
                let bbox_3857 = wgs84_bbox_to_3857(bbox);
                let window_urls =
                    query_catalog_windows(cat_c.as_ref(), &wins_c, bbox_3857, None).await?;
                let (def_w, def_h) = aspect_preserving_dims(bbox, pq_c.max_size);
                let (out_w, out_h) = resolve_query_dims(def_w, def_h, pq_c.width, pq_c.height);
                let comp = composite_temporal_windows_raster(
                    &eng,
                    &pq_c,
                    &wins_c,
                    &window_urls,
                    bbox,
                    &CrsModel::Geographic,
                    4326,
                    out_w,
                    out_h,
                    None,
                    || EngineError::NotFound("no matching scenes in temporal windows".into()),
                )
                .await?;
                let n_px = (out_w as usize).saturating_mul(out_h as usize);
                let mut keys = Vec::with_capacity(comp.selected.bands);
                for b in 0..comp.selected.bands {
                    keys.push(format!("b{}", b + 1));
                }
                let plane_refs: Vec<(&str, &str, &[f32])> = (0..comp.selected.bands)
                    .map(|b| {
                        let desc = comp
                            .expr_descs
                            .get(b)
                            .map(String::as_str)
                            .unwrap_or(keys[b].as_str());
                        (
                            keys[b].as_str(),
                            desc,
                            &comp.selected.values[b * n_px..(b + 1) * n_px],
                        )
                    })
                    .collect();
                let stats = crate::zonal::compute_exact_grid_polygon_stats_in_crs(
                    &plane_refs,
                    bbox,
                    &CrsModel::Geographic,
                    out_w as usize,
                    out_h as usize,
                    &mask,
                    &opts,
                );
                Ok((stats, comp.used_assets))
            }
        })
    };

    if let Some(zones_url) = pq.zones_url.as_deref() {
        return super::statistics::execute_zones_statistics(
            engine,
            zones_url,
            pq.id_field.as_deref(),
            pq.columns.as_deref(),
            pq.return_geometry,
            pq.coord_crs.as_ref(),
            cat_bounds,
            pq.bbox_param,
            pq.bbox_crs.as_ref().map(|(c, _)| c),
            ndjson,
            move |mask, bbox| compute_for_mask(mask, bbox),
        )
        .await;
    }

    if *method == Method::GET || body_bytes.is_empty() {
        let wgs_bbox = cat_bounds.ok_or_else(|| {
            EngineError::BadRequest(
                "GET /statistics on temporal catalog requires catalog bounds or POST GeoJSON geometry"
                    .into(),
            )
        })?;
        let bbox_3857 = wgs84_bbox_to_3857(wgs_bbox);
        let window_urls =
            query_catalog_windows(catalog.as_ref(), &windows, bbox_3857, None).await?;
        let (def_w, def_h) = aspect_preserving_dims(wgs_bbox, pq.max_size);
        let (out_w, out_h) = resolve_query_dims(def_w, def_h, pq.width, pq.height);
        let comp = composite_temporal_windows_raster(
            engine,
            &pq,
            &windows,
            &window_urls,
            wgs_bbox,
            &CrsModel::Geographic,
            4326,
            out_w,
            out_h,
            None,
            || EngineError::NotFound("no matching scenes in temporal windows".into()),
        )
        .await?;
        let n_px = (out_w as usize).saturating_mul(out_h as usize);
        let mut map = serde_json::Map::new();
        for b in 0..comp.selected.bands {
            let desc = comp
                .expr_descs
                .get(b)
                .cloned()
                .unwrap_or_else(|| format!("b{}", b + 1));
            map.insert(
                format!("b{}", b + 1),
                compute_f32_band_stats_with_engine(
                    engine,
                    &comp.selected.values[b * n_px..(b + 1) * n_px],
                    &desc,
                    &stats_opts,
                ),
            );
        }
        let mut resp = super::plain_resp(
            StatusCode::OK,
            Bytes::from(Value::Object(map).to_string()),
            "application/json",
        );
        attach_x_assets(&mut resp, &comp.used_assets);
        return Ok(resp);
    }

    let mut geojson: Value = serde_json::from_slice(&body_bytes)
        .map_err(|e| EngineError::BadRequest(format!("invalid GeoJSON: {e}")))?;
    let fc_crs = match pq.coord_crs.as_ref() {
        Some(c) => Some(c.clone()),
        None => crate::stats::extract_geojson_crs(&geojson)?,
    };
    if geojson.get("type").and_then(|v| v.as_str()) == Some("FeatureCollection") {
        let cfm = Arc::clone(&compute_for_mask);
        let used_batches =
            run_feature_collection_stats(&mut geojson, fc_crs.as_ref(), move |mask, bbox| {
                cfm(mask, bbox)
            })
            .await?;
        let mut x_assets = Vec::new();
        let mut seen = HashSet::new();
        for batch in used_batches {
            for a in batch {
                if seen.insert(a.clone()) {
                    x_assets.push(a);
                }
            }
        }
        Ok(super::statistics::format_statistics_response(
            geojson,
            pq.return_geometry,
            ndjson,
            Some(&x_assets),
        ))
    } else {
        let (mask, bbox) = parse_feature_mask_or_null(&geojson, fc_crs.as_ref())?;
        let (stats, used) = compute_for_mask(Arc::new(mask), bbox).await?;
        let feat = if geojson.get("type").and_then(|v| v.as_str()) == Some("Feature") {
            if let Some(props) = geojson.get_mut("properties").and_then(|v| v.as_object_mut()) {
                props.insert("statistics".into(), stats);
            } else if let Some(obj) = geojson.as_object_mut() {
                obj.insert("properties".into(), serde_json::json!({"statistics": stats}));
            }
            geojson
        } else {
            serde_json::json!({
                "type": "Feature",
                "geometry": geojson,
                "properties": { "statistics": stats },
            })
        };
        Ok(super::statistics::format_statistics_response(
            feat,
            pq.return_geometry,
            ndjson,
            Some(&used),
        ))
    }
}

/// Dispatch dual/multi-window requests for `/mosaic/{name}/*` (bbox, feature, point, points,
/// profile, statistics, tiles) sharing a resolved `Arc<dyn SceneCatalog>`.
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
    if method == Method::GET
        && let ["point", coord] = sub
    {
        let mut x_assets = Vec::new();
        let res = match handle_temporal_mosaic_point(&engine, catalog.as_ref(), coord, &pq).await {
            Ok((b, ct, u)) => {
                x_assets = u;
                Ok((b, ct))
            }
            Err(e) => Err(e),
        };
        let mut resp = to_http_response(&engine, res, if_none_match);
        attach_x_assets(&mut resp, &x_assets);
        return resp;
    }
    if method == Method::POST
        && let ["points"] = sub
    {
        let mut x_assets = Vec::new();
        let res = async {
            let body_bytes = read_limited_body(req.into_body()).await?;
            let (b, ct, u) =
                handle_temporal_mosaic_points(&engine, &pq, catalog.as_ref(), &body_bytes).await?;
            x_assets = u;
            Ok((b, ct))
        }
        .await;
        let mut resp = to_http_response(&engine, res, if_none_match);
        attach_x_assets(&mut resp, &x_assets);
        return resp;
    }
    if method == Method::POST
        && let ["profile"] = sub
    {
        let mut x_assets = Vec::new();
        let res = async {
            let body_bytes = read_limited_body(req.into_body()).await?;
            let (b, ct, u) = handle_temporal_mosaic_profile(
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
        .await;
        let mut resp = to_http_response(&engine, res, if_none_match);
        attach_x_assets(&mut resp, &x_assets);
        return resp;
    }
    if matches!(sub, ["statistics"]) && matches!(method, Method::GET | Method::POST) {
        return match handle_temporal_mosaic_statistics(&engine, &method, pq, catalog, req).await {
            Ok(r) => r,
            Err(e) => super::error_to_http_response(&e),
        };
    }
    if method == Method::GET
        && let ["bbox", bbox_seg] = sub
    {
        let mut geo_meta = None;
        let mut x_assets = Vec::new();
        let res = async {
            let Some((raw_bbox, ext_opt)) = super::parse_bbox4(bbox_seg) else {
                return Err(EngineError::BadRequest("invalid bbox".into()));
            };
            let bbox = resolve_input_bbox(raw_bbox, pq.coord_crs.as_ref())?;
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
            let (def_w, def_h) = aspect_preserving_dims(out_bbox, pq.max_size);
            let (out_w, out_h) = resolve_query_dims(def_w, def_h, pq.width, pq.height);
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
        .await;
        let mut resp = to_http_response(&engine, res, if_none_match);
        if let Some((b, epsg, is_crs84)) = geo_meta {
            attach_geo_headers(&mut resp, b, epsg, is_crs84);
        }
        attach_x_assets(&mut resp, &x_assets);
        return resp;
    }
    if method == Method::GET
        && let ["bbox", bbox_seg, dims_ext] = sub
    {
        let mut geo_meta = None;
        let mut x_assets = Vec::new();
        let res = async {
            let Some((raw_bbox, _)) = super::parse_bbox4(bbox_seg) else {
                return Err(EngineError::BadRequest("invalid bbox".into()));
            };
            let bbox = resolve_input_bbox(raw_bbox, pq.coord_crs.as_ref())?;
            let (out_w, out_h, ext_opt) = parse_wxh_ext(dims_ext).map_err(EngineError::BadRequest)?;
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
        .await;
        let mut resp = to_http_response(&engine, res, if_none_match);
        if let Some((b, epsg, is_crs84)) = geo_meta {
            attach_geo_headers(&mut resp, b, epsg, is_crs84);
        }
        attach_x_assets(&mut resp, &x_assets);
        return resp;
    }
    if method == Method::POST
        && (matches!(sub, [s] if *s == "feature" || s.starts_with("feature."))
            || matches!(sub, ["feature", _]))
    {
        let mut geo_meta = None;
        let mut x_assets = Vec::new();
        let res = async {
            let (dims_opt, ext_opt) = match sub {
                [s] => (None, s.strip_prefix("feature.")),
                ["feature", dims_ext] => {
                    let (w, h, e) = parse_wxh_ext(dims_ext).map_err(EngineError::BadRequest)?;
                    (Some((w, h)), e)
                }
                _ => unreachable!(),
            };
            let body_bytes = read_limited_body(req.into_body()).await?;
            let geojson: Value = serde_json::from_slice(&body_bytes)
                .map_err(|e| EngineError::BadRequest(format!("invalid GeoJSON: {e}")))?;
            let (mask, wgs_bbox) = PolygonMask::from_geojson_in_crs(&geojson, pq.coord_crs.as_ref())?;
            let (dst_crs, dst_epsg) =
                resolve_bbox_dst_crs(&pq).unwrap_or((CrsModel::Geographic, 4326));
            let out_bbox = if pq.coord_crs_epsg == Some(dst_epsg) {
                mask.raw_bbox
            } else if let Some(b) = mask.bbox_in_crs(&dst_crs) {
                b
            } else {
                reproject_wgs84_bounds(wgs_bbox, &dst_crs)?
            };
            let (out_w, out_h) = match dims_opt {
                Some(d) => d,
                None => {
                    let (dw, dh) = aspect_preserving_dims(out_bbox, pq.max_size);
                    resolve_query_dims(dw, dh, pq.width, pq.height)
                }
            };
            let mask_opt = pq.shape_mask.then_some(&mask);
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
                mask_opt,
                &pq,
                ext,
            )
            .await?;
            x_assets = used;
            geo_meta = Some((out_bbox, Some(dst_epsg), false));
            Ok((b, ct))
        }
        .await;
        let mut resp = to_http_response(&engine, res, if_none_match);
        if let Some((b, epsg, is_crs84)) = geo_meta {
            attach_geo_headers(&mut resp, b, epsg, is_crs84);
        }
        attach_x_assets(&mut resp, &x_assets);
        return resp;
    }

    super::json_error_resp(StatusCode::NOT_FOUND, path)
}
