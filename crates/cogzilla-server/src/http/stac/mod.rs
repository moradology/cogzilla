//! `/stac/*` route family handler, modularized into `metadata`, `render`, `point`, and `stats`.

mod helpers;
mod metadata;
mod point;
mod render;
mod stats;
mod stats_post;
mod tiles;

use helpers::*;

use super::*;
use crate::stac::{EpochFootprintMode, ResolvedAssets, StacRasterAsset, StacZarrSlotOpts, select_stac_asset_names};

pub(super) fn stac_zarr_slot_opts(pq: &ParsedQuery, names: &[String]) -> Vec<StacZarrSlotOpts> {
    let to_opt = |e: &query::AssetEntry| StacZarrSlotOpts {
        variable: e.variable.clone(),
        group: e.group.clone(),
        sel: e.sel.clone(),
        bidx_0based: e
            .bands
            .as_ref()
            .and_then(|b| b.first())
            .map(|&v| u64::from(v.saturating_sub(1))),
    };
    let by_entry = pq.asset_entries.len() == names.len()
        && pq.asset_entries.iter().zip(names).all(|(e, n)| &e.name == n);
    if by_entry {
        return pq.asset_entries.iter().map(to_opt).collect();
    }
    names
        .iter()
        .map(|name| {
            pq.asset_entries
                .iter()
                .find(|e| &e.name == name)
                .map(to_opt)
                .unwrap_or_default()
        })
        .collect()
}
pub(super) struct StacContext<'a> {
    pub(super) prefix: &'a str,
    pub(super) pgstac_item: Option<Arc<StacItem>>,
    #[cfg(feature = "pgstac")]
    pub(super) pgstac_item_extent: Option<pgstac::ItemExtent>,
}

pub(super) async fn handle<B>(
    ctx: RequestCtx<'_>,
    method: Method,
    sub: &[&str],
    pq: ParsedQuery,
    stac: StacContext<'_>,
    req: Request<B>,
) -> Resp
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let RequestCtx {
        engine,
        path,
        raw_query,
        host,
        forwarded_prefix,
        if_none_match,
    } = ctx;
    let engine = Arc::clone(engine);
    let StacContext {
        prefix: stac_prefix,
        mut pgstac_item,
        #[cfg(feature = "pgstac")]
        pgstac_item_extent,
    } = stac;
    let stac_x_assets = pq.assets.clone();
    let stac_urls_hdr = pq.urls.clone();
    let stac_item_hdr = pgstac_item.clone();
    let stac_req_assets = pq.assets.clone();
    let stac_req_entries = pq.asset_entries.clone();
    let stac_req_bidx_by_name = pq.asset_bidx_by_name.clone();
    let stac_req_bidx = pq.bidx.clone();
    let stac_req_expr = pq.expr_raw.clone();
    let stac_array = array_asked(&pq, sub.last());
    let stac_has_typed_retype = matches!(stac_array, Some(ArrayAsked::Typed(..)));

    let attach_resolved_stac_assets = |resp: &mut super::Resp| {
        if !resp.status().is_success() {
            return;
        }
        if let Some(item) = stac_item_hdr.clone() {
            if let Ok(names) =
                select_stac_asset_names(&item, &stac_req_assets, stac_req_expr.as_deref())
            {
                attach_x_assets(resp, &names);
            }
            return;
        }
        if stac_urls_hdr.len() > 1 {
            let items: Vec<Arc<StacItem>> = stac_urls_hdr
                .iter()
                .filter_map(|u| engine.stac_cache.get(u).map(|it| it.value().clone()))
                .collect();
            if items.len() == stac_urls_hdr.len()
                && let Ok(plan) = crate::stac::plan_multi_epoch_stac(
                    &items,
                    &stac_req_entries,
                    &stac_req_bidx_by_name,
                    stac_req_expr.as_deref(),
                    &stac_req_bidx,
                )
            {
                attach_x_assets(resp, &plan.qualified_names);
            }
            return;
        }
        if let Some(u) = stac_urls_hdr.first()
            && let Some(item) = engine.stac_cache.get(u).map(|it| it.value().clone())
            && let Ok(names) =
                select_stac_asset_names(&item, &stac_req_assets, stac_req_expr.as_deref())
        {
            attach_x_assets(resp, &names);
        }
    };

    let stac_source = match pgstac_item.take() {
        Some(item) => StacSource::Item(item),
        None => match StacSource::from_urls(pq.urls.clone()) {
            Ok(src) => src,
            Err(e) => return error_to_http_response(&e),
        },
    };

    if (method == Method::POST && sub == ["statistics"])
        || (method == Method::GET && sub == ["statistics"] && pq.zones_url.is_some())
    {
        let mut resp = match stats_post::handle_post_statistics(
            &engine,
            &method,
            stac_source,
            stac_prefix,
            pq,
            req,
        )
        .await
        {
            Ok(r) => r,
            Err(e) => error_to_http_response(&e),
        };
        attach_resolved_stac_assets(&mut resp);
        return resp;
    }

    if method == Method::GET
        && matches!(sub, ["tiles", _, _, _, _] | ["tiles", _, _, _])
    {
        let (tms, zs, xs, ys) = match sub {
            ["tiles", tms, zs, xs, ys] => (*tms, *zs, *xs, *ys),
            ["tiles", zs, xs, ys] => ("WebMercatorQuad", *zs, *xs, *ys),
            _ => unreachable!(),
        };
        return tiles::handle_tile(
            &engine,
            stac_source,
            stac_prefix,
            pq,
            sub,
            tms,
            (zs, xs, ys),
            path,
            raw_query,
            if_none_match,
            stac_array,
            stac_has_typed_retype,
            &attach_resolved_stac_assets,
        )
        .await;
    }

    let mut geo_meta: Option<([f64; 4], Option<u16>, bool)> = None;
    let res: Result<(Bytes, &'static str), EngineError> = match (method.clone(), sub) {
        (Method::GET, ["assets"]) => metadata::handle_assets(&engine, &stac_source).await,
        (Method::GET, ["bounds"]) => metadata::handle_bounds(&engine, &stac_source, &pq).await,
        (Method::GET, ["info"]) => metadata::handle_info(&engine, &stac_source, &pq).await,
        (Method::GET, ["info.geojson"]) => {
            metadata::handle_info_geojson(&engine, &stac_source, &pq).await
        }
        (Method::GET, ["asset_statistics"]) => {
            stats::handle_asset_statistics(&engine, &stac_source, &pq).await
        }
        (Method::GET, ["statistics"]) => {
            stats::handle_get_statistics(&engine, stac_source, stac_prefix, pq).await
        }
        (Method::GET, ["tiles"]) => {
            metadata::handle_tiles_list(&engine, &stac_source, &pq, host, forwarded_prefix, raw_query)
                .await
        }
        (Method::GET, ["tiles", tms]) => {
            metadata::handle_tileset(
                &engine,
                &stac_source,
                &pq,
                host,
                forwarded_prefix,
                tms,
                raw_query,
            )
            .await
        }
        (Method::GET, [_, "tilejson.json"]) | (Method::GET, ["tilejson.json"]) => {
            let tms = if sub.len() == 2 { sub[0] } else { "WebMercatorQuad" };
            metadata::handle_tilejson(&engine, &stac_source, &pq, host, stac_prefix, tms, raw_query)
                .await
        }
        (Method::GET, ["viewer"]) if stac_prefix != "stac" => {
            Err(EngineError::NotFound("Not Found".into()))
        }
        (Method::GET, [_, "map.html"]) | (Method::GET, ["map.html"]) | (Method::GET, ["viewer"]) => {
            let tms = if sub.len() == 2 { sub[0] } else { "WebMercatorQuad" };
            let tj_url =
                format!("{forwarded_prefix}/{stac_prefix}/{tms}/tilejson.json?{raw_query}");
            Ok((Bytes::from(build_map_html(&tj_url)), "text/html; charset=utf-8"))
        }
        (Method::GET, ["renders"]) => {
            metadata::handle_renders(&engine, stac_source, host, forwarded_prefix, None).await
        }
        (Method::GET, ["renders", render_id]) => {
            metadata::handle_renders(&engine, stac_source, host, forwarded_prefix, Some(render_id))
                .await
        }
        (Method::GET, ["map"]) => {
            render::handle_map(
                &engine,
                &stac_source,
                stac_prefix,
                pq,
                stac_has_typed_retype,
                &mut geo_meta,
            )
            .await
        }
        (Method::GET, [_, "WMTSCapabilities.xml"]) | (Method::GET, ["WMTSCapabilities.xml"]) => {
            let explicit_tms = (sub.len() == 2).then_some(sub[0]);
            metadata::handle_wmts(&engine, &stac_source, &pq, host, explicit_tms, raw_query).await
        }
        (Method::GET, ["contours"]) => {
            contours::handle_stac_contours(&engine, stac_source, &pq).await
        }
        (Method::POST, ["points"]) => async {
            let body_bytes = read_limited_body(req.into_body()).await?;
            analytics::handle_stac_points(&engine, stac_source, stac_prefix, &pq, &body_bytes).await
        }
        .await,
        (Method::POST, ["profile"]) => async {
            let body_bytes = read_limited_body(req.into_body()).await?;
            analytics::handle_stac_profile(
                &engine,
                stac_source,
                stac_prefix,
                &pq,
                raw_query,
                &body_bytes,
            )
            .await
        }
        .await,
        (Method::GET, ["point", coord]) => {
            point::handle_point(&engine, &stac_source, stac_prefix, &pq, coord).await
        }
        (Method::GET, [p]) if *p == "preview" || p.starts_with("preview.") => {
            render::handle_preview(
                &engine,
                &stac_source,
                stac_prefix,
                pq,
                None,
                p.strip_prefix("preview."),
                stac_has_typed_retype,
                &mut geo_meta,
            )
            .await
        }
        (Method::GET, ["preview", dims_ext]) => match parse_wxh_ext(dims_ext) {
            Ok((w, h, ext_opt)) => {
                render::handle_preview(
                    &engine,
                    &stac_source,
                    stac_prefix,
                    pq,
                    Some((w, h)),
                    ext_opt,
                    stac_has_typed_retype,
                    &mut geo_meta,
                )
                .await
            }
            Err(e) => Err(EngineError::BadRequest(e)),
        },
        (Method::GET, ["bbox", bbox_seg]) => {
            render::handle_bbox(
                &engine,
                &stac_source,
                stac_prefix,
                pq,
                bbox_seg,
                None,
                stac_has_typed_retype,
                &mut geo_meta,
            )
            .await
        }
        (Method::GET, ["bbox", bbox_seg, dims_ext]) => {
            render::handle_bbox(
                &engine,
                &stac_source,
                stac_prefix,
                pq,
                bbox_seg,
                Some(dims_ext),
                stac_has_typed_retype,
                &mut geo_meta,
            )
            .await
        }
        (Method::POST, ["feature", dims_ext]) => {
            render::handle_feature(
                &engine,
                &stac_source,
                stac_prefix,
                pq,
                Some(dims_ext),
                None,
                req,
                stac_has_typed_retype,
                &mut geo_meta,
            )
            .await
        }
        (Method::POST, [feat_ext])
            if *feat_ext == "feature" || feat_ext.starts_with("feature.") =>
        {
            render::handle_feature(
                &engine,
                &stac_source,
                stac_prefix,
                pq,
                None,
                feat_ext.strip_prefix("feature."),
                req,
                stac_has_typed_retype,
                &mut geo_meta,
            )
            .await
        }
        (_, ["statistics"]) => Err(EngineError::MethodNotAllowed("GET, POST, HEAD")),
        (_, [f]) if *f == "feature" || f.starts_with("feature.") => {
            Err(EngineError::MethodNotAllowed("POST"))
        }
        (_, ["feature", _]) | (_, ["points"]) | (_, ["profile"]) => {
            Err(EngineError::MethodNotAllowed("POST"))
        }
        (
            _,
            ["info"]
            | ["info.geojson"]
            | ["bounds"]
            | ["assets"]
            | ["asset_statistics"]
            | ["tiles"]
            | ["tiles", ..]
            | ["contours"]
            | ["point", _]
            | ["preview", ..]
            | ["bbox", ..]
            | ["map"]
            | ["viewer"]
            | ["renders"]
            | ["renders", _]
            | ["tilejson.json"]
            | [_, "tilejson.json"]
            | ["map.html"]
            | [_, "map.html"]
            | ["WMTSCapabilities.xml"]
            | [_, "WMTSCapabilities.xml"],
        ) => Err(EngineError::MethodNotAllowed("GET, HEAD")),
        _ => Err(EngineError::NotFound(path.to_string())),
    };

    let res = match res {
        Ok((data, ct)) if stac_array.is_some() && may_be_f32_array(&data) => {
            let source = match &stac_item_hdr {
                Some(item) => StacSource::Item(item.clone()),
                None => StacSource::Urls(stac_urls_hdr.clone()),
            };
            match source.load_epochs(&engine).await {
                Ok(items) => Ok((
                    stac_items_array_in_its_type(&engine, stac_array, &items, data).await,
                    ct,
                )),
                Err(_) => Ok((data, ct)),
            }
        }
        res => res,
    };

    #[cfg(feature = "pgstac")]
    if stac_prefix != "stac" {
        return match res {
            Err(e) => pgstac::engine_error(&e),
            Ok((body, ct)) => {
                match pgstac::item_fixup(sub, pgstac_item_extent.as_ref(), raw_query, body, ct) {
                    Ok(fixed) => {
                        let mut resp = to_http_response(&engine, Ok(fixed), if_none_match);
                        attach_x_assets(&mut resp, &stac_x_assets);
                        let resp = if method == Method::GET {
                            pgstac::item_placed(resp, sub, raw_query)
                        } else {
                            resp
                        };
                        let resp = pgstac::item_drawn_placed(resp, sub, geo_meta);
                        pgstac_cacheable(resp, &method)
                    }
                    Err(resp) => resp,
                }
            }
        };
    }
    #[cfg(not(feature = "pgstac"))]
    let _ = (&stac_prefix, &stac_x_assets, &geo_meta);

    let mut resp = to_http_response(&engine, res, if_none_match);
    if !matches!(
        sub,
        ["assets"]
            | ["tiles"]
            | ["tiles", _]
            | [_, "map.html"]
            | ["map.html"]
            | ["viewer"]
            | ["renders"]
            | ["renders", _]
    ) {
        attach_resolved_stac_assets(&mut resp);
    }
    if let Some((bbox, epsg, is_crs84)) = geo_meta {
        attach_geo_headers(&mut resp, bbox, epsg, is_crs84);
    }
    resp
}
