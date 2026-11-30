//! Thin tile rendering handler (`/stac/tiles/{tms}/{z}/{x}/{y}`) with TileCache & ETag.

use cogzilla_tiler::stac::route_ops::{
    check_stac_tile_bounds_native, collect_cached_stac_urls, render_fast_stac_tile_native,
};
use cogzilla_tiler::stac::server_render::needs_general_stac_tile;
use cogzilla_tiler::stac::tile_helpers::render_general_stac_tile_native;

use super::*;

#[allow(clippy::too_many_arguments)]
async fn render_general_stac_tile(
    engine: &TileEngine, assets: &[StacRasterAsset], slot_bands: Option<&[u16]>, pq: &ParsedQuery,
    tms: &str, coord: TileCoord, treq: &TileRequest, ct: &'static str, auto_fmt: bool,
    item_auto_format: bool, stac_has_typed_retype: bool, ortho: &cogzilla_tiler::ortho::OrthoOptions,
    auto_etag: Option<String>,
) -> Result<(Bytes, &'static str, Option<String>), EngineError> {
    let first_cog = assets[0].as_cog().map(|c| c.as_ref());
    let (custom_lut, cf) = (resolve_custom_lut_opt(pq, first_cog, &treq.bands)?, pq.parse_color_formula()?);
    let (data, out_dim, bbox, epsg, forced_png) = render_general_stac_tile_native(
        &engine.tiler, assets, slot_bands, tms, coord, pq.buffer, treq, pq.nodata,
        custom_lut.as_ref(), cf.as_ref(), pq.return_mask, pq.unscale, item_auto_format, ortho,
    ).await?;
    if forced_png { return Ok((data, "image/png", auto_etag)); }
    let (out_bytes, out_ct) = finalize_image_output(
        data, ct, treq.format, auto_fmt, out_dim, out_dim, bbox, epsg,
        pq.jpeg_quality, pq.return_mask, geotiff_stage_options(pq, treq.format, ct, stac_has_typed_retype),
    );
    Ok((out_bytes, out_ct, auto_etag))
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn handle_tile(
    engine: &Arc<TileEngine>, stac_source: StacSource, stac_prefix: &str, pq: ParsedQuery,
    _sub: &[&str], tms: &str, (zs, xs, ys): (&str, &str, &str), path: &str, raw_query: &str,
    if_none_match: Option<&str>, stac_array: Option<ArrayAsked>, stac_has_typed_retype: bool,
    attach_resolved_stac_assets: &(dyn Fn(&mut Resp) + Sync),
) -> Resp {
    if let StacSource::Urls(urls) = &stac_source && !urls.is_empty() && urls.iter().any(|u| !engine.stac_cache.contains_key(u)) {
        let _ = stac_source.load_epochs(engine).await;
    }
    let (item_opt, urls_slice) = match &stac_source {
        StacSource::Item(it) => (Some(it.as_ref()), &[][..]),
        StacSource::Urls(urls) => (None, urls.as_slice()),
    };
    let (zarr_urls, asset_urls) = collect_cached_stac_urls(&engine.stac_cache, item_opt, urls_slice);
    let zarr_val = zarr::zarr_validators_hash(&engine.store, &zarr_urls).await;
    let cache_key = match (&stac_source, zarr_val) {
        #[cfg(feature = "pgstac")]
        (StacSource::Item(item), Some(zv)) => format!("{path}?{raw_query}#{:x}:{zv}", pgstac::source_identity(&item.assets)),
        #[cfg(feature = "pgstac")]
        (StacSource::Item(item), None) => format!("{path}?{raw_query}#{:x}", pgstac::source_identity(&item.assets)),
        (_, Some(zv)) => format!("{path}?{raw_query}#{zv}"),
        (_, None) => format!("{path}?{raw_query}"),
    };
    if !asset_urls.is_empty() { let _ = engine.store.ensure_uris_fresh(&asset_urls).await; engine.sync_tile_cache_epoch(); }
    let (stac_tile_geo, stac_tile_source) = (TileGeoOpts::from_pq(&pq), stac_source.clone());

    if let (Some(z), Some(x), Some((y, sc, Some(ext)))) = (parse_u8_like(zs), parse_u32_like(xs), parse_y_scale_ext(ys))
        && let Some(vfmt) = cogzilla_tiler::vector::VectorTileFormat::from_ext(ext)
    {
        let cached = engine.tile_cache.get_or_render(cache_key, || {
            contours::handle_stac_vector_tile(engine, &pq, stac_tile_source, tms, TileCoord { z, x, y }, sc, vfmt)
        }).await;
        return to_http_response_cached(engine, cached, if_none_match);
    }

    let cached = engine.tile_cache.get_or_render_with_etag(cache_key, || {
        stac_tile_in_its_type(engine, stac_array.clone(), stac_tile_source, async {
            let mut pq_stac = pq;
            let r = resolve_stac_epochs_for_render(engine, &stac_source, &mut pq_stac, stac_prefix, true).await?;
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
                let db_cog = if cogs.len() > 1 { cogs.len() as u16 } else { cogs[0].index.full_res().samples_per_pixel };
                let (mut tr, ct, etag) = build_resolved_tile_request_for_tms(
                    engine, coord, sc, ext, &mut pq_stac, &cogs, slot_bands.as_deref(), db_cog, st, tms, true,
                ).await?;
                let grid_cog = target_grid_cog(&cogs, &tr.bands);
                if !Arc::ptr_eq(grid_cog, &cogs[0]) {
                    tr.resample = resolve_resample(Some(engine), &pq_stac, Some(grid_cog), cogzilla_tms::lookup_tms(tms).map_or(3857, |d| d.epsg));
                }
                (tr, ct, etag)
            } else {
                let (tr, ct) = build_tile_request_for_tms(Some(engine), coord, sc, ext, &pq_stac, db, st, tms, first_cog, true)?;
                (tr, ct, None)
            };
            let ct = if item_route && ext == Some("jpg") { "image/jpg" } else { ct };
            if pq_stac.unscale { apply_unscale_cogs(&mut treq.bands, &r.assets, slot_bands.as_deref()); }
            if slot_bands.is_none() && matches!(treq.format, OutputFormat::RawF32 | OutputFormat::Npy) {
                treq.format = geotiff_render_format(treq.format, ct, &pq_stac, first_cog, &treq.bands, st, true);
            }
            check_stac_tile_bounds_native(
                &engine.tiler, &r.assets, all_cog, &r.slot_epochs, &r.referenced_epochs,
                r.footprint_mode, tms, coord, pq_stac.buffer, treq.tile_size, &ortho,
            )?;
            if auto_fmt { treq.format = OutputFormat::RawRgba; }
            else if wants_u16_png(treq.format, ct, &pq_stac, first_cog, &treq.bands, st) { treq.format = OutputFormat::RawF32; }
            let cf = pq_stac.parse_color_formula()?;

            if !all_cog {
                return render_general_stac_tile(engine, &r.assets, slot_bands.as_deref(), &pq_stac, tms, coord, &treq, ct, auto_fmt, item_auto_format, stac_has_typed_retype, &ortho, None).await;
            }
            let cogs: Vec<_> = r.assets.iter().filter_map(|a| a.as_cog().cloned()).collect();
            if needs_general_stac_tile(
                tms, slot_bands.is_some(), pq_stac.buffer, pq_stac.nodata.is_some(),
                pq_stac.custom_colormap_json.is_some(), pq_stac.return_mask,
                pq_stac.color_formula.is_some(), has_embedded_palette(&pq_stac, &cogs[0], &treq.bands),
                &treq, &cogs,
            ) {
                return render_general_stac_tile(engine, &r.assets, slot_bands.as_deref(), &pq_stac, tms, coord, &treq, ct, auto_fmt, item_auto_format, stac_has_typed_retype, &ortho, auto_etag).await;
            }
            if item_auto_format {
                #[cfg(feature = "pgstac")]
                { let (b, c) = pgstac::item_tile_auto_format(engine, &cogs, treq, &pq_stac).await?; return Ok((b, c, auto_etag)); }
                #[cfg(not(feature = "pgstac"))]
                { let _ = &auto_etag; unreachable!() }
            }
            let ts = treq.tile_size;
            let (data, bbox, orig_fmt, auto_ct) = render_fast_stac_tile_native(
                &engine.tiler, &cogs, treq, &ortho, cf.as_ref(), pq_stac.return_mask, auto_fmt, pq_stac.jpeg_quality,
            ).await?;
            if let Some(out_ct) = auto_ct { return Ok((data, out_ct, auto_etag)); }
            let (out_bytes, out_ct) = finalize_image_output(
                data, ct, orig_fmt, auto_fmt && cf.is_none() && pq_stac.return_mask, ts, ts, bbox, 3857,
                pq_stac.jpeg_quality, pq_stac.return_mask, geotiff_stage_options(&pq_stac, orig_fmt, ct, stac_has_typed_retype),
            );
            Ok((out_bytes, out_ct, auto_etag))
        })
    }).await;

    #[cfg(feature = "pgstac")]
    if stac_prefix != "stac" && let Err(e) = &cached { return pgstac::engine_error(e); }
    let mut resp = to_http_response_cached(engine, cached, if_none_match);
    attach_resolved_stac_assets(&mut resp);
    if let (Some(z), Some(x), Some((y, sc, _))) = (parse_u8_like(zs), parse_u32_like(xs), parse_y_scale_ext(ys)) {
        attach_tile_geo_headers_opts(&mut resp, tms, z, x, y, sc, stac_tile_geo);
    }
    #[cfg(feature = "pgstac")]
    if stac_prefix != "stac" { resp = pgstac::item_placed(resp, _sub, raw_query); }
    resp
}
