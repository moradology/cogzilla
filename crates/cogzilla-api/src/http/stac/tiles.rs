//! Thin tile rendering handler (`/stac/tiles/{tms}/{z}/{x}/{y}`) backed by
//! [`StacReader`](cogzilla_tiler::StacReader) (`DatasetReader`) with TileCache & ETag.

use crate::http::stac::helpers::{
    open_stac_tile_plan_for_render, plan_stac_tile_assets, render_stac_with_plan,
};
use crate::stac::StacRasterAsset;
use cogzilla_tiler::deps::proj::TileCoord;
use crate::http::{contours, zarr};
#[cfg(feature = "pgstac")]
use crate::http::pgstac;
use cogzilla_tiler::deps::kernel::OutputFormat;
use crate::engine::{EngineError, TileEngine};
use crate::http::Resp;
use crate::http::array_resolve::{ArrayAsked, finalize_image_output, geotiff_stage_options, stac_tile_in_its_type};
use crate::http::band_request::{apply_unscale_cogs, resolve_resample};
use crate::http::format::{data_band_count, geotiff_render_format, target_grid_cog, wants_u16_png, widest_sample_type};
use crate::http::ogc::{TileRequestParams, build_resolved_tile_request_for_tms, build_tile_request_for_tms};
use crate::http::parsing::{parse_u32_like, parse_u8_like, parse_y_scale_ext};
use crate::http::query::ParsedQuery;
use crate::http::request_helpers::resolve_custom_lut_opt;
use crate::http::responses::{
    TileGeoOpts, attach_tile_geo_headers_opts, error_to_http_response, to_http_response_cached,
};
use crate::stac::StacSource;
use crate::tile_cache::{attach_cached_headers, push_redacted_asset_header};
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
    let cache_key = match (&stac_source, zarr_val) {
        #[cfg(feature = "pgstac")]
        (StacSource::Item(item), Some(zv)) => format!("{path}?{raw_query}#{:x}:{zv}", pgstac::source_identity(&item.assets)),
        #[cfg(feature = "pgstac")]
        (StacSource::Item(item), None) => format!("{path}?{raw_query}#{:x}", pgstac::source_identity(&item.assets)),
        (_, Some(zv)) => format!("{path}?{raw_query}#{zv}"),
        (_, None) => format!("{path}?{raw_query}"),
    };
    if !plan.cog_urls.is_empty() {
        let _ = engine.store.ensure_uris_fresh(&plan.cog_urls).await;
        engine.sync_tile_cache_epoch();
    }
    let (stac_tile_geo, stac_tile_source) = (TileGeoOpts::from_pq(&pq), stac_source.clone());

    if let (Some(z), Some(x), Some((y, sc, Some(ext)))) = (parse_u8_like(zs), parse_u32_like(xs), parse_y_scale_ext(ys))
        && let Some(vfmt) = cogzilla_tiler::vector::VectorTileFormat::from_ext(ext)
    {
        let cached = engine.tile_cache.get_or_render(cache_key, || {
            contours::handle_stac_vector_tile(engine, &pq, stac_tile_source, tms, TileCoord { z, x, y }, sc, vfmt)
        }).await;
        return to_http_response_cached(engine, cached, if_none_match);
    }

    let cached = engine.tile_cache.get_or_render_with_etag_and_headers(cache_key, || async move {
        let mut extra_headers = Vec::new();
        push_redacted_asset_header(&mut extra_headers, "x-assets", &plan.names);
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
            if pq_stac.unscale { apply_unscale_cogs(&mut treq.style, &r.assets, slot_bands.as_deref()); }
            if slot_bands.is_none() && matches!(treq.format, OutputFormat::RawF32 | OutputFormat::Npy) {
                treq.format = geotiff_render_format(treq.format, ct, &pq_stac, first_cog, &treq.style, st, true);
            }
            check_stac_tile_bounds_native(
                &engine.tiler, &r.assets, all_cog, &r.slot_epochs, &r.referenced_epochs,
                r.footprint_mode, tms, coord, pq_stac.buffer, treq.tile_size, &ortho,
            )?;
            if auto_fmt { treq.format = OutputFormat::RawRgba; }
            else if wants_u16_png(treq.format, ct, &pq_stac, first_cog, &treq.style, st) { treq.format = OutputFormat::RawF32; }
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
                nodata_override: pq_stac.nodata.map(|v| v as f32),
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
            let (out_bytes, out_ct) = finalize_image_output(
                data, ct, treq.format, auto_fmt, out_dim, out_dim, out_bbox, tms_def.epsg,
                pq_stac.jpeg_quality, pq_stac.return_mask, geotiff_stage_options(&pq_stac, treq.format, ct, stac_has_typed_retype),
            );
            Ok((out_bytes, out_ct, auto_etag))
        }).await?;
        Ok((bytes, ct, auto_etag, extra_headers))
    }).await;

    #[cfg(feature = "pgstac")]
    if stac_prefix != "stac" && let Err(e) = &cached { return pgstac::engine_error(e); }
    let extra_headers = cached.as_ref().ok().map(|t| Arc::clone(&t.extra_headers));
    let mut resp = to_http_response_cached(engine, cached, if_none_match);
    if let Some(extra) = extra_headers {
        attach_cached_headers(&mut resp, &extra);
    }
    if let (Some(z), Some(x), Some((y, sc, _))) = (parse_u8_like(zs), parse_u32_like(xs), parse_y_scale_ext(ys)) {
        attach_tile_geo_headers_opts(&mut resp, tms, z, x, y, sc, stac_tile_geo);
    }
    #[cfg(feature = "pgstac")]
    if stac_prefix != "stac" { resp = pgstac::item_placed(resp, _sub, raw_query); }
    resp
}
