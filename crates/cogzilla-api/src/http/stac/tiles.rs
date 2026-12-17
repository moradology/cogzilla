//! Thin tile rendering handler (`/stac/tiles/{tms}/{z}/{x}/{y}`) backed by
//! [`StacReader`](cogzilla_tiler::StacReader) (`DatasetReader`) with TileCache & ETag.

use super::StacRouteMode;
use crate::engine::TileEngine;
use crate::http::Resp;
use crate::http::array_resolve::{ArrayAsked, stac_array_in_its_type_opened};
use crate::http::band_request::resolve_resample;
use crate::http::format::{
    FormatRequest, FormatSource, data_band_count, default_band_count, target_grid_cog,
    widest_sample_type,
};
use crate::http::ogc::{
    TileRequestParams, build_resolved_tile_request_for_tms, build_tile_request_for_tms,
    resolve_geotiff_nodata,
};
use crate::http::parsing::parse_tile_path;
#[cfg(feature = "pgstac")]
use crate::http::pgstac;
use crate::http::query::ParsedQuery;
use crate::http::request_helpers::{
    TileGridPlan, build_tile_geobox, ensure_sources_fresh_for_cache, resolve_custom_lut_opt,
};
use crate::http::responses::{
    TileGeoOpts, attach_tile_geo_headers_opts, error_to_http_response, to_http_response_cached,
};
use crate::http::stac::helpers::{
    SelectedStacTilePlan, open_stac_tile_plan_for_render, plan_stac_tile_assets,
    render_stac_with_plan,
};
use crate::http::{contours, zarr};
use crate::stac::StacRasterAsset;
use crate::stac::StacSource;
use crate::tile_cache::TileHeaders;
use cogzilla_tiler::OutputFormat;
use cogzilla_tiler::TileCoord;
use cogzilla_tiler::TilerError;
use cogzilla_tiler::stac::route_ops::check_stac_tile_bounds_native;
use cogzilla_tiler::{RenderPlan, TilerOutputFormat};
use std::sync::Arc;

#[derive(Debug, Clone, Copy)]
pub(super) struct StacTileReq<'a> {
    pub(super) route_mode: StacRouteMode<'a>,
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
    let StacTileReq {
        route_mode,
        sub: _sub,
        tms,
        zs,
        xs,
        ys,
        path,
        raw_query,
        if_none_match,
        stac_has_typed_retype,
    } = *req;
    let plan = match plan_stac_tile_assets(engine, &stac_source, &pq).await {
        Ok(p) => p,
        Err(e) => {
            #[cfg(feature = "pgstac")]
            if route_mode.is_pgstac_item() {
                return pgstac::engine_error(&e);
            }
            return error_to_http_response(&e);
        }
    };
    let zarr_val =
        zarr::zarr_validators_hash(&engine.store, &engine.tiler.zarr_caches, &plan.zarr_urls).await;
    // Bypass Tier-0 encoded-tile retention whenever any selected STAC asset is a local
    // filesystem Zarr store so in-place chunk-only writes take effect immediately.
    let cache_ready = !zarr_val
        .as_ref()
        .is_some_and(|(_, any_local_mutable)| *any_local_mutable);
    let cache_policy = if cache_ready {
        crate::tile_cache::CachePolicy::CacheAndCoalesce
    } else {
        crate::tile_cache::CachePolicy::Bypass
    };
    let source_id = stac_plan_source_identity(&plan);
    let cache_key = match zarr_val {
        Some((zv, _)) => format!("{path}?{raw_query}#{source_id:x}:{zv}"),
        None => format!("{path}?{raw_query}#{source_id:x}"),
    };
    let _ = ensure_sources_fresh_for_cache(engine, &plan.cog_urls, pq.dem_url.as_deref()).await;

    let parsed_xyz = parse_tile_path(zs, xs, ys);
    if let Some((z, x, y, sc, Some(ext))) = parsed_xyz
        && let Some(vfmt) = cogzilla_tiler::vector::VectorTileFormat::from_ext(ext)
    {
        let cached = engine
            .tile_cache
            .get_or_render_with_policy(cache_key, cache_policy, || {
                contours::handle_stac_vector_tile(
                    engine,
                    &pq,
                    &plan.items,
                    tms,
                    TileCoord::new(z, x, y),
                    sc,
                    vfmt,
                )
            })
            .await;
        return to_http_response_cached(engine, cached, if_none_match);
    }

    let stac_tile_geo = TileGeoOpts::from_pq(&pq);
    let cached = engine
        .tile_cache
        .get_or_render_with_policy(cache_key, cache_policy, || async move {
            let mut extra_headers = TileHeaders::new();
            extra_headers.push_assets(&plan.names);
            let (bytes, ct, auto_etag) = {
                let mut pq_stac = pq;
                let Some((z, x, y, sc, ext)) = parsed_xyz else {
                    return Err(TilerError::BadRequest("invalid z/x/y tile coord".into()));
                };
                crate::http::ogc::prevalidate_tile_grid_for_tms(
                    &pq_stac,
                    TileCoord::new(z, x, y),
                    sc,
                    ext,
                    tms,
                )?;
                let r = open_stac_tile_plan_for_render(
                    engine,
                    plan,
                    &mut pq_stac,
                    route_mode,
                    true,
                )
                .await?;
                let all_cog = r
                    .assets
                    .iter()
                    .all(|a| matches!(a, StacRasterAsset::Cog(_)));
                let (slot_bands, ortho, item_route) = (
                    r.slot_bands.clone(),
                    pq_stac.ortho_options(),
                    route_mode.is_pgstac_item(),
                );
                let item_auto_format =
                    item_route && FormatRequest::is_auto_request(ext, &pq_stac);
                let (coord, first_cog) = (
                    TileCoord::new(z, x, y),
                    r.assets[0].as_cog().map(|c| c.as_ref()),
                );
                let db = default_band_count(&r.assets);
                let st = widest_sample_type(&r.assets);
                let vector_alg = pq_stac
                    .algorithm
                    .as_deref()
                    .and_then(cogzilla_tiler::vector_field_algorithm);
                if let Some(alg) = vector_alg {
                    if !all_cog {
                        return Err(TilerError::BadRequest(format!(
                            "algorithm '{alg}' reads its (U, V) assets as COGs"
                        )));
                    }
                    pq_stac.vector_field_route = true;
                }

                let (treq, ct, auto_etag) = if all_cog {
                        let cogs: Vec<_> = r
                            .assets
                            .iter()
                            .filter_map(|a| a.as_cog().cloned())
                            .collect();
                        let db_cog = if cogs.len() > 1 {
                            cogs.len() as u16
                        } else {
                            data_band_count(cogs[0].index.full_res())
                        };
                        let (mut tr, ct, etag) = build_resolved_tile_request_for_tms(
                            engine,
                            &mut pq_stac,
                            &cogs,
                            slot_bands.as_deref(),
                            &TileRequestParams {
                                tile: coord,
                                scale_opt: sc,
                                ext_opt: ext,
                                default_bands: db_cog,
                                sample_type: st,
                            },
                            tms,
                            true,
                        )
                        .await?;
                        let grid_cog = target_grid_cog(&cogs, &tr.style);
                        if !Arc::ptr_eq(grid_cog, &cogs[0]) {
                            tr.resample = resolve_resample(
                                Some(engine),
                                &pq_stac,
                                Some(grid_cog),
                                cogzilla_tiler::lookup_tms(tms)
                                    .and_then(|d| u16::try_from(d.epsg).ok())
                                    .unwrap_or(3857),
                            );
                        }
                        (tr, ct, etag)
                    } else {
                        let (tr, ct) = build_tile_request_for_tms(
                            Some(engine),
                            &pq_stac,
                            &TileRequestParams {
                                tile: coord,
                                scale_opt: sc,
                                ext_opt: ext,
                                default_bands: db,
                                sample_type: st,
                            },
                            tms,
                            first_cog,
                            true,
                        )?;
                        (tr, ct, None)
                    };
                    let ct = if item_route && ext == Some("jpg") {
                        "image/jpg"
                    } else {
                        ct
                    };
                    if let Some(alg) = vector_alg {
                        crate::http::vector_field::check_output(alg, treq.format, ct)?;
                    }
                    let vector_fmt = vector_alg.map(|alg| (alg, treq.format));
                    let rf = FormatRequest::from_request(ext, &pq_stac, (treq.format, ct))
                        .resolve(&FormatSource {
                            pq: &pq_stac,
                            source_cog: first_cog,
                            style: &treq.style,
                            sample_type: st,
                            allow_f64: all_cog,
                            will_retype: stac_has_typed_retype,
                        })?;
                    check_stac_tile_bounds_native(
                        &engine.tiler,
                        &r.assets,
                        all_cog,
                        &r.slot_epochs,
                        &r.referenced_epochs,
                        r.footprint_mode,
                        tms,
                        coord,
                        pq_stac.buffer,
                        treq.tile_size,
                        &ortho,
                    )?;
                    let custom_lut = resolve_custom_lut_opt(&pq_stac, first_cog, &treq.style)?;
                    let cf = pq_stac.parse_color_formula()?;
                    let tms_def = cogzilla_tiler::lookup_tms(tms).ok_or_else(|| {
                        TilerError::BadRequest(format!("unsupported TMS '{tms}'"))
                    })?;

                    let TileGridPlan {
                        geobox,
                        buffer_px,
                        out_dim,
                        out_bbox,
                    } = build_tile_geobox(tms_def, tms, z, x, y, treq.tile_size, pq_stac.buffer)?;

                    let plan = RenderPlan {
                        style: treq.style,
                        format: TilerOutputFormat::Raster(rf.render_fmt()),
                        resample: treq.resample,
                        unscale: pq_stac.unscale,
                        nodata_override: pq_stac.nodata,
                        return_mask: pq_stac.return_mask || item_auto_format,
                        buffer_px,
                        custom_colormap: custom_lut,
                        custom_algorithm: pq_stac.custom_algorithm_invocation(),
                        color_formula: cf,
                        ortho,
                    };
                    if let Some((alg, fmt)) = vector_fmt {
                        let cogs: Vec<_> = r
                            .assets
                            .iter()
                            .filter_map(|a| a.as_cog().cloned())
                            .collect();
                        let (out, ct) = crate::http::vector_field::render_cog_vector_tile(
                            engine,
                            &cogs,
                            tms_def,
                            (tms, z, x, y, treq.tile_size),
                            pq_stac.buffer,
                            plan,
                            &pq_stac,
                            alg,
                            fmt,
                            // The STAC reader applies the request's per-asset band selection (`asset_bidx`).
                            async |geobox, plan| {
                                render_stac_with_plan(
                                    engine,
                                    &r.items[0],
                                    r.names.clone(),
                                    &r.assets,
                                    slot_bands.clone(),
                                    &geobox,
                                    &plan,
                                )
                                .await
                            },
                        )
                        .await?;
                        return Ok((out, ct, auto_etag, extra_headers));
                    }
                    let data = render_stac_with_plan(
                        engine,
                        &r.items[0],
                        r.names.clone(),
                        &r.assets,
                        slot_bands,
                        &geobox,
                        &plan,
                    )
                    .await?;
                    if item_auto_format
                        && !pq_stac.return_mask
                        && data.len() == (out_dim as usize).pow(2) * 4
                        && data.chunks_exact(4).any(|p| p[3] != 255)
                    {
                        let d = out_dim as usize;
                        return Ok((
                            cogzilla_tiler::encode::encode_rgba_output(
                                d,
                                d,
                                &data,
                                OutputFormat::Png,
                                false,
                            ),
                            "image/png",
                            auto_etag,
                            extra_headers,
                        ));
                    }
                    let geotiff_nodata = resolve_geotiff_nodata(&pq_stac, first_cog);
                    let (out_bytes, out_ct) = rf.finalize(
                        data,
                        out_dim,
                        out_dim,
                        out_bbox,
                        u16::try_from(tms_def.epsg).unwrap_or(0),
                        pq_stac.jpeg_quality,
                        pq_stac.return_mask,
                        geotiff_nodata.as_deref(),
                    )?;
                    let out_bytes = stac_array_in_its_type_opened(
                        engine,
                        stac_array.clone(),
                        &r,
                        rf.render_fmt(),
                        out_ct,
                        out_bytes,
                    )
                    .await?;
                    (out_bytes, out_ct, auto_etag)
            };
            Ok((bytes, ct, auto_etag, extra_headers))
        })
        .await;

    #[cfg(feature = "pgstac")]
    if route_mode.is_pgstac_item()
        && let Err(e) = &cached
    {
        return pgstac::engine_error(e);
    }
    let mut resp = to_http_response_cached(engine, cached, if_none_match);
    if let Some((z, x, y, sc, _)) = parsed_xyz {
        let mut opts = stac_tile_geo;
        opts.use_python_float = route_mode.is_pgstac_item();
        attach_tile_geo_headers_opts(&mut resp, tms, z, x, y, sc, opts);
    }
    resp
}

#[cfg(test)]
mod tests;
