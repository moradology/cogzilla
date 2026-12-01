//! Thin zonal and global statistics HTTP handler for multi-window temporal mosaics.

use bytes::Bytes;
use cogzilla_tiler::deps::catalog::catalog::SceneCatalog;
use crate::engine::{EngineError, TileEngine};
use crate::http::Resp;
use crate::http::array_resolve::attach_x_assets;
use crate::http::band_request::{apply_unscale_cogs, resolve_resample};
use crate::http::mosaic_bitemporal::{parse_window_specs, temporal_raster_opts};
use crate::http::query::ParsedQuery;
use crate::http::request_helpers::read_limited_body;
use crate::stats::PolygonMask;
use hyper::{Method, StatusCode};
use std::sync::Arc;
use cogzilla_tiler::mosaic::bitemporal::{
    compute_temporal_global_stats_native, compute_temporal_mask_stats_native,
};

use super::super::statistics;
use crate::http::ogc::build_stats_options;
use crate::http::request_helpers::plain_resp;

pub(super) async fn handle_temporal_mosaic_statistics<B>(
    engine: &Arc<TileEngine>, method: &Method, pq: ParsedQuery, catalog: Arc<dyn SceneCatalog>, req: hyper::Request<B>,
) -> Result<Resp, EngineError>
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let windows = Arc::new(parse_window_specs(&pq)?);
    let accept_hdr = req.headers().get(hyper::header::ACCEPT).and_then(|v| v.to_str().ok()).map(str::to_string);
    let ndjson = statistics::wants_ndjson(accept_hdr.as_deref(), pq.format_param.as_deref());
    let body_bytes = if *method == Method::POST { read_limited_body(req.into_body()).await? } else { Bytes::new() };
    statistics::reject_zones_url_with_body(pq.zones_url.as_deref(), &body_bytes)?;

    let (cat_bounds, stats_opts, pq_shared) = (catalog.bounds_wgs84(), build_stats_options(&pq, false)?, Arc::new(pq.clone()));
    let compute_for_mask = {
        let (eng_m, cat_m, win_m, opts_m, pq_m) = (Arc::clone(engine), Arc::clone(&catalog), Arc::clone(&windows), stats_opts.clone(), Arc::clone(&pq_shared));
        Arc::new(move |mask: Arc<PolygonMask>, bbox: [f64; 4]| {
            let (eng, cat_c, wins_c, opts, pq_c) = (Arc::clone(&eng_m), Arc::clone(&cat_m), Arc::clone(&win_m), opts_m.clone(), Arc::clone(&pq_m));
            async move {
                let r_opts = temporal_raster_opts(&pq_c)?;
                compute_temporal_mask_stats_native(
                    &eng.tiler, cat_c.as_ref(), &wins_c, &r_opts, &mask, bbox, pq_c.max_size, pq_c.width, pq_c.height, &opts,
                    |cog| resolve_resample(Some(&eng), &pq_c, Some(cog), 4326),
                    |b, cogs| apply_unscale_cogs(b, cogs, None),
                ).await
            }
        })
    };

    if let Some(zones_url) = pq.zones_url.as_deref() {
        return statistics::execute_zones_statistics(
            engine,
            &statistics::ZonesStatsRequest {
                zones_url,
                id_field: pq.id_field.as_deref(),
                columns: pq.columns.as_deref(),
                return_geometry: pq.return_geometry,
                explicit_coord_crs: pq.coord_crs.as_ref(),
                dataset_wgs84_bounds: cat_bounds,
                bbox_param: pq.bbox_param,
                bbox_crs: pq.bbox_crs.as_ref().map(|(c, _)| c),
                ndjson,
            },
            move |mask, bbox| compute_for_mask(mask, bbox),
        ).await;
    }
    if *method == Method::GET || body_bytes.is_empty() {
        let wgs_bbox = cat_bounds.ok_or_else(|| EngineError::BadRequest("GET /statistics on temporal catalog requires catalog bounds or POST GeoJSON geometry".into()))?;
        let (val, used) = compute_temporal_global_stats_native(
            &engine.tiler, catalog.as_ref(), &windows, &temporal_raster_opts(&pq)?, wgs_bbox,
            pq.max_size, pq.width, pq.height, &stats_opts,
            |cog| resolve_resample(Some(engine), &pq, Some(cog), 4326),
            |b, cogs| apply_unscale_cogs(b, cogs, None),
        ).await?;
        let mut resp = plain_resp(StatusCode::OK, Bytes::from(val.to_string()), "application/json");
        attach_x_assets(&mut resp, &used);
        return Ok(resp);
    }
    crate::http::statistics::dispatch_geojson_stats(&body_bytes, pq.coord_crs.as_ref(), pq.return_geometry, ndjson, true, compute_for_mask).await
}
