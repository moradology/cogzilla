//! Thin tile rendering handler (`/stac/tiles/{tms}/{z}/{x}/{y}`) backed by
//! [`StacReader`](cogzilla_tiler::StacReader) (`DatasetReader`) with TileCache & ETag.

use crate::http::stac::helpers::{
    SelectedStacTilePlan, open_stac_tile_plan_for_render, plan_stac_tile_assets,
    render_stac_with_plan,
};
use crate::stac::StacRasterAsset;
use cogzilla_tiler::deps::proj::TileCoord;
use crate::http::{contours, zarr};
#[cfg(feature = "pgstac")]
use crate::http::pgstac;
use cogzilla_tiler::deps::kernel::OutputFormat;
use crate::engine::{EngineError, TileEngine};
use crate::http::Resp;
use crate::http::array_resolve::{ArrayAsked, finalize_image_output_with_nodata, geotiff_stage_options, stac_tile_in_its_type};
use crate::http::band_request::resolve_resample;
use crate::http::format::{data_band_count, geotiff_render_format, target_grid_cog, wants_u16_png, widest_sample_type};
use crate::http::ogc::{TileRequestParams, build_resolved_tile_request_for_tms, build_tile_request_for_tms, resolve_geotiff_nodata};
use crate::http::parsing::{parse_u32_like, parse_u8_like, parse_y_scale_ext};
use crate::http::query::ParsedQuery;
use crate::http::request_helpers::{ensure_sources_fresh_for_cache, resolve_custom_lut_opt};
use crate::http::responses::{
    TileGeoOpts, attach_tile_geo_headers_opts, error_to_http_response, to_http_response_cached,
};
use crate::stac::StacSource;
use crate::tile_cache::{TileHeaders, attach_cached_headers};
use std::sync::Arc;
use cogzilla_tiler::stac::route_ops::check_stac_tile_bounds_native;
use cogzilla_tiler::{RenderPlan, TilerOutputFormat};
use cogzilla_tiler::deps::tms::GeoBox;


#[derive(Debug, Clone, Copy)]
pub(super) struct StacTileReq<'a> {
    pub(super) stac_prefix: &'a str,
    pub(super) sub: &'a [&'a str],
    pub(super) tms: &'a str,
    pub(super) zs: &'a str,
    pub(super) xs: &'a str,
    pub(super) ys: &'a str,
    pub(super) path: &'a str,
    pub(super) raw_query: &'a str,
    pub(super) if_none_match: Option<&'a str>,
    pub(super) stac_has_typed_retype: bool,
}

/// Unambiguous 64-bit fingerprint of the resolved STAC assets for a tile request, so editing
/// a STAC item (URL or pgSTAC) to point at different asset hrefs immediately busts `TileCache`.
fn stac_plan_source_identity(plan: &SelectedStacTilePlan) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    plan.names.hash(&mut hasher);
    plan.cog_urls.hash(&mut hasher);
    plan.zarr_urls.hash(&mut hasher);
    for item in &plan.items {
        item.assets.hash(&mut hasher);
        item.rpc_sidecar_href.hash(&mut hasher);
    }
    hasher.finish()
}

pub(super) async fn handle_tile(
    engine: &Arc<TileEngine>,
    stac_source: StacSource,
    pq: ParsedQuery,
    req: &StacTileReq<'_>,
    stac_array: Option<ArrayAsked>,
) -> Resp {
    let StacTileReq { stac_prefix, sub: _sub, tms, zs, xs, ys, path, raw_query, if_none_match, stac_has_typed_retype } = *req;
    let plan = match plan_stac_tile_assets(engine, &stac_source, &pq).await {
        Ok(p) => p,
        Err(e) => {
            #[cfg(feature = "pgstac")]
            if stac_prefix != "stac" {
                return pgstac::engine_error(&e);
            }
            return error_to_http_response(&e);
        }
    };
    let zarr_val = zarr::zarr_validators_hash(&engine.store, &plan.zarr_urls).await;
    // Bypass Tier-0 encoded-tile retention whenever any selected STAC asset is a local
    // filesystem Zarr store so in-place chunk-only writes take effect immediately.
    let cache_ready = !zarr_val
        .as_deref()
        .is_some_and(|v| v.split(',').any(|p| p.starts_with("fs:")));
    let cache_policy = if cache_ready {
        crate::tile_cache::CachePolicy::CacheAndCoalesce
    } else {
        crate::tile_cache::CachePolicy::Bypass
    };
    let source_id = stac_plan_source_identity(&plan);
    let cache_key = match zarr_val {
        Some(zv) => format!("{path}?{raw_query}#{source_id:x}:{zv}"),
        None => format!("{path}?{raw_query}#{source_id:x}"),
    };
    let _ = ensure_sources_fresh_for_cache(engine, &plan.cog_urls, pq.dem_url.as_deref()).await;
    let (stac_tile_geo, stac_tile_source) = (TileGeoOpts::from_pq(&pq), stac_source.clone());

    if let (Some(z), Some(x), Some((y, sc, Some(ext)))) = (parse_u8_like(zs), parse_u32_like(xs), parse_y_scale_ext(ys))
        && let Some(vfmt) = cogzilla_tiler::vector::VectorTileFormat::from_ext(ext)
    {
        let cached = engine.tile_cache.get_or_render_with_policy(cache_key, cache_policy, || {
            contours::handle_stac_vector_tile(engine, &pq, stac_tile_source, tms, TileCoord { z, x, y }, sc, vfmt)
        }).await;
        return to_http_response_cached(engine, cached, if_none_match);
    }

    let cached = engine.tile_cache.get_or_render_with_etag_and_headers_policy(cache_key, cache_policy, || async move {
        let mut extra_headers = TileHeaders::new();
        extra_headers.push_assets(&plan.names);
        let (bytes, ct, auto_etag) = stac_tile_in_its_type(engine, stac_array.clone(), stac_tile_source, async {
            let mut pq_stac = pq;
            let r = open_stac_tile_plan_for_render(engine, plan, &mut pq_stac, stac_prefix, true).await?;
            let (Some(z), Some(x), Some((y, sc, ext))) = (parse_u8_like(zs), parse_u32_like(xs), parse_y_scale_ext(ys)) else {
                return Err(EngineError::BadRequest("invalid z/x/y tile coord".into()));
            };
            let all_cog = r.assets.iter().all(|a| matches!(a, StacRasterAsset::Cog(_)));
            let (slot_bands, ortho, item_route) = (r.slot_bands, pq_stac.ortho_options(), stac_prefix != "stac");
            let auto_fmt = ext.is_none() && pq_stac.format_param.is_none();
            let item_auto_format = item_route && auto_fmt;
            let (coord, first_cog) = (TileCoord { z, x, y }, r.assets[0].as_cog().map(|c| c.as_ref()));
            let db = if r.assets.len() > 1 { r.assets.len() as u16 } else { r.assets[0].band_count() };
            let st = widest_sample_type(&r.assets);

            let (mut treq, ct, auto_etag) = if all_cog {
                let cogs: Vec<_> = r.assets.iter().filter_map(|a| a.as_cog().cloned()).collect();
                let db_cog = if cogs.len() > 1 { cogs.len() as u16 } else { data_band_count(cogs[0].index.full_res()) };
                let (mut tr, ct, etag) = build_resolved_tile_request_for_tms(
                    engine, &mut pq_stac, &cogs, slot_bands.as_deref(),
                    &TileRequestParams { tile: coord, scale_opt: sc, ext_opt: ext, default_bands: db_cog, sample_type: st },
                    tms, true,
                ).await?;
                let grid_cog = target_grid_cog(&cogs, &tr.style);
                if !Arc::ptr_eq(grid_cog, &cogs[0]) {
                    tr.resample = resolve_resample(Some(engine), &pq_stac, Some(grid_cog), cogzilla_tiler::deps::tms::lookup_tms(tms).map_or(3857, |d| d.epsg));
                }
                (tr, ct, etag)
            } else {
                let (tr, ct) = build_tile_request_for_tms(Some(engine), &pq_stac, &TileRequestParams { tile: coord, scale_opt: sc, ext_opt: ext, default_bands: db, sample_type: st }, tms, first_cog, true)?;
                (tr, ct, None)
            };
            let ct = if item_route && ext == Some("jpg") { "image/jpg" } else { ct };
            if matches!(treq.format, OutputFormat::RawF32 | OutputFormat::Npy) {
                treq.format = geotiff_render_format(treq.format, ct, &pq_stac, first_cog, &treq.style, st, all_cog);
            }
            check_stac_tile_bounds_native(
                &engine.tiler, &r.assets, all_cog, &r.slot_epochs, &r.referenced_epochs,
                r.footprint_mode, tms, coord, pq_stac.buffer, treq.tile_size, &ortho,
            )?;
            if auto_fmt { treq.format = OutputFormat::RawRgba; }
            else if wants_u16_png(treq.format, ct, &pq_stac, first_cog, &treq.style, st) { treq.format = cogzilla_tiler::output::select::u16_png_render_format(first_cog, pq_stac.return_mask); }
            let custom_lut = resolve_custom_lut_opt(&pq_stac, first_cog, &treq.style)?;
            let cf = pq_stac.parse_color_formula()?;
            let tms_def = cogzilla_tiler::deps::tms::lookup_tms(tms)
                .ok_or_else(|| EngineError::BadRequest(format!("unsupported TMS '{tms}'")))?;

            let oob = || EngineError::NotFound(format!("Tile {z}/{x}/{y} is outside {tms} matrix"));
            let (geobox, buffer_px, out_dim, out_bbox) = if pq_stac.buffer.fract() == 0.0 {
                let gb = GeoBox::from_tms_tile(tms_def, z, x, y, Some(treq.tile_size)).map_err(|_| oob())?;
                let buf_px = pq_stac.buffer as u32;
                let (dim, bbox) = if buf_px == 0 {
                    (treq.tile_size, gb.bounds())
                } else {
                    let p = gb.pad_pixels(buf_px)?;
                    (p.width, p.bounds())
                };
                (gb, buf_px, dim, bbox)
            } else {
                let bbox = tms_def.tile_bounds(z, x, y, pq_stac.buffer, treq.tile_size).ok_or_else(oob)?;
                let out_dim = (treq.tile_size as f32 + 2.0 * pq_stac.buffer).round() as u32;
                (GeoBox::from_bbox(bbox, tms_def.crs_model()?, out_dim, out_dim)?, 0, out_dim, bbox)
            };

            let plan = RenderPlan {
                style: treq.style,
                format: TilerOutputFormat::Raster(treq.format),
                resample: treq.resample,
                unscale: pq_stac.unscale,
                nodata_override: pq_stac.nodata,
                return_mask: pq_stac.return_mask || item_auto_format,
                buffer_px,
                custom_colormap: custom_lut,
                color_formula: cf,
                ortho,
            };
            let data = render_stac_with_plan(
                engine, &r.items[0], r.names, &r.assets, slot_bands, &geobox, &plan,
            ).await?;
            if item_auto_format
                && !pq_stac.return_mask
                && data.len() == (out_dim as usize).pow(2) * 4
                && data.chunks_exact(4).any(|p| p[3] != 255)
            {
                let d = out_dim as usize;
                return Ok((
                    cogzilla_tiler::encode::encode_rgba_output(d, d, &data, OutputFormat::Png, false),
                    "image/png",
                    auto_etag,
                ));
            }
            let geotiff_nodata = resolve_geotiff_nodata(&pq_stac, first_cog);
            let (out_bytes, out_ct) = finalize_image_output_with_nodata(
                data, ct, treq.format, auto_fmt, out_dim, out_dim, out_bbox, tms_def.epsg,
                pq_stac.jpeg_quality, pq_stac.return_mask, geotiff_nodata.as_deref(),
                geotiff_stage_options(&pq_stac, treq.format, ct, stac_has_typed_retype),
            );
            Ok((out_bytes, out_ct, auto_etag))
        }).await?;
        Ok((bytes, ct, auto_etag, extra_headers))
    }).await;

    #[cfg(feature = "pgstac")]
    if stac_prefix != "stac" && let Err(e) = &cached { return pgstac::engine_error(e); }
    let extra_headers = cached.as_ref().ok().map(|t| (Arc::clone(&t.extra_headers), t.has_failed_assets()));
    let mut resp = to_http_response_cached(engine, cached, if_none_match);
    if let Some((extra, has_failed)) = extra_headers {
        attach_cached_headers(&mut resp, &extra, has_failed);
    }
    if let (Some(z), Some(x), Some((y, sc, _))) = (parse_u8_like(zs), parse_u32_like(xs), parse_y_scale_ext(ys)) {
        attach_tile_geo_headers_opts(&mut resp, tms, z, x, y, sc, stac_tile_geo);
    }
    #[cfg(feature = "pgstac")]
    if stac_prefix != "stac" { resp = pgstac::item_placed(resp, _sub, raw_query); }
    resp
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytes::Bytes;
    use http_body_util::{BodyExt, Full};
    use hyper::{Method, Request, StatusCode};
    use std::sync::atomic::Ordering;

    async fn send_get(
        engine: &Arc<TileEngine>,
        uri: &str,
        if_none_match: Option<&str>,
    ) -> (StatusCode, hyper::HeaderMap, Bytes) {
        let mut builder = Request::builder().method(Method::GET).uri(uri);
        if let Some(inm) = if_none_match {
            builder = builder.header("if-none-match", inm);
        }
        let req = builder.body(Full::new(Bytes::new())).unwrap();
        let resp = crate::http::router::handle_request(Arc::clone(engine), req).await.unwrap();
        let status = resp.status();
        let headers = resp.headers().clone();
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        (status, headers, body)
    }

    #[tokio::test]
    async fn stac_url_tile_revalidates_edited_item_and_busts_tile_cache() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let tmp_dir = std::env::temp_dir();
        let pid = std::process::id();
        let old_tif = tmp_dir.join(format!("cogzilla_1227_old_{pid}_{nanos}.tif"));
        let new_tif = tmp_dir.join(format!("cogzilla_1227_new_updated_{pid}_{nanos}.tif"));
        let item_path = tmp_dir.join(format!("cogzilla_1227_item_{pid}_{nanos}.json"));

        let world = 20_037_508.342_789_244_f64;
        let raw_old: Vec<u8> = (0..16 * 16).flat_map(|_| 20.0f32.to_le_bytes()).collect();
        let raw_new: Vec<u8> = (0..16 * 16).flat_map(|_| 220.0f32.to_le_bytes()).collect();
        std::fs::write(
            &old_tif,
            cogzilla_tiler::deps::tiff::geotiff::encode_geotiff_f32(
                16,
                16,
                &raw_old,
                [-world, -world, world, world],
                3857,
                false,
            ),
        )
        .unwrap();
        std::fs::write(
            &new_tif,
            cogzilla_tiler::deps::tiff::geotiff::encode_geotiff_f32(
                16,
                16,
                &raw_new,
                [-world, -world, world, world],
                3857,
                false,
            ),
        )
        .unwrap();

        let make_item = |id: &str, href: &std::path::Path| {
            serde_json::json!({
                "type": "Feature",
                "stac_version": "1.0.0",
                "id": id,
                "geometry": { "type": "Polygon", "coordinates": [[[-180.0,-85.0],[180.0,-85.0],[180.0,85.0],[-180.0,85.0],[-180.0,-85.0]]] },
                "bbox": [-180.0, -85.0, 180.0, 85.0],
                "properties": { "datetime": "2025-01-01T00:00:00Z" },
                "assets": {
                    "visual": { "href": href.display().to_string(), "type": "image/tiff; application=geotiff" }
                }
            })
        };
        std::fs::write(&item_path, make_item("item-old", &old_tif).to_string()).unwrap();

        let engine = Arc::new(TileEngine::with_store_and_tile_cache(
            Arc::new(cogzilla_tiler::deps::io::CogStore::new(16 * 1024 * 1024)),
            4 * 1024 * 1024,
        ));
        let stac_uri = format!(
            "/stac/tiles/WebMercatorQuad/0/0/0.png?url={}&assets=visual&rescale=0,255",
            item_path.display()
        );
        let direct_new_uri = format!(
            "/cog/tiles/WebMercatorQuad/0/0/0.png?url={}&rescale=0,255",
            new_tif.display()
        );

        // 1. Cold render of old.tif through /stac/tiles + warm cache hit check.
        let (st1, hdrs1, body1) = send_get(&engine, &stac_uri, None).await;
        assert_eq!(st1, StatusCode::OK, "body={}", String::from_utf8_lossy(&body1));
        assert!(body1.starts_with(b"\x89PNG"));
        let etag1 = hdrs1
            .get("etag")
            .expect("cached tile must return ETag")
            .to_str()
            .unwrap()
            .to_string();

        let (st1_hit, hdrs1_hit, body1_hit) = send_get(&engine, &stac_uri, None).await;
        assert_eq!(st1_hit, StatusCode::OK);
        assert_eq!(body1_hit, body1);
        assert_eq!(hdrs1_hit.get("etag").unwrap().to_str().unwrap(), etag1);
        assert_eq!(engine.tile_cache.hits.load(Ordering::Relaxed), 1);

        // 2. Edit item.json in place to point at new.tif (without modifying old.tif or new.tif).
        std::fs::write(&item_path, make_item("item-new-updated", &new_tif).to_string()).unwrap();

        // 3. Re-request the exact same URL (even with old If-None-Match): must re-read item.json,
        //    produce a distinct TileCache key, render new.tif's pixels, and return a new ETag.
        let (st2, hdrs2, body2) = send_get(&engine, &stac_uri, Some(&etag1)).await;
        assert_eq!(st2, StatusCode::OK, "edited STAC item must not return 304 for stale ETag");
        assert!(body2.starts_with(b"\x89PNG"));
        assert_ne!(body2, body1, "edited STAC item must serve new.tif pixels, not cached old.tif");
        let etag2 = hdrs2
            .get("etag")
            .expect("re-rendered tile must return ETag")
            .to_str()
            .unwrap()
            .to_string();
        assert_ne!(etag2, etag1, "edited STAC item must produce a new ETag");

        // Confirm the rendered bytes match new.tif directly.
        let (st_ref, _, body_ref) = send_get(&engine, &direct_new_uri, None).await;
        assert_eq!(st_ref, StatusCode::OK);
        assert_eq!(body2, body_ref, "re-rendered STAC tile must match new.tif");

        for p in [&old_tif, &new_tif, &item_path] {
            let _ = std::fs::remove_file(p);
        }
    }
}
