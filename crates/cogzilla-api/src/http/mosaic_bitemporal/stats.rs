//! Thin zonal and global statistics HTTP handler for multi-window temporal mosaics.

use crate::engine::TileEngine;
use crate::http::Resp;
use crate::http::band_request::{apply_unscale_cogs, resolve_resample};
use crate::http::mosaic_bitemporal::{parse_window_specs, temporal_raster_opts};
use crate::http::query::ParsedQuery;
use crate::stats::PolygonMask;
use cogzilla_tiler::SceneCatalog;
use cogzilla_tiler::TilerError;
use cogzilla_tiler::mosaic::bitemporal::{
    compute_temporal_global_stats_native, compute_temporal_mask_stats_native,
};
use hyper::Method;
use std::sync::Arc;

use super::super::statistics;
use crate::http::ogc::build_stats_options;

pub(super) async fn handle_temporal_mosaic_statistics<B>(
    engine: &Arc<TileEngine>,
    method: &Method,
    pq: ParsedQuery,
    catalog: Arc<dyn SceneCatalog>,
    req: hyper::Request<B>,
) -> Result<Resp, TilerError>
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let windows = Arc::new(parse_window_specs(&pq)?);
    let (ndjson, body_bytes) = statistics::prepare_statistics_request(method, &pq, req).await?;

    let (cat_bounds, stats_opts, pq_shared) = (
        catalog.bounds_wgs84(),
        build_stats_options(&pq, false)?,
        Arc::new(pq.clone()),
    );
    let failed_sink = statistics::FailedAssetSink::default();
    let compute_for_mask = {
        let (eng_m, cat_m, win_m, opts_m, pq_m, sink_m) = (
            Arc::clone(engine),
            Arc::clone(&catalog),
            Arc::clone(&windows),
            stats_opts.clone(),
            Arc::clone(&pq_shared),
            failed_sink.clone(),
        );
        Arc::new(move |mask: Arc<PolygonMask>, bbox: [f64; 4]| {
            let (eng, cat_c, wins_c, opts, pq_c, sink) = (
                Arc::clone(&eng_m),
                Arc::clone(&cat_m),
                Arc::clone(&win_m),
                opts_m.clone(),
                Arc::clone(&pq_m),
                sink_m.clone(),
            );
            async move {
                let r_opts = temporal_raster_opts(&pq_c)?;
                let (val, used, failed) = compute_temporal_mask_stats_native(
                    &eng.tiler,
                    cat_c.as_ref(),
                    &wins_c,
                    &r_opts,
                    &mask,
                    bbox,
                    pq_c.max_size.to_raw(),
                    pq_c.width,
                    pq_c.height,
                    &opts,
                    |cog| resolve_resample(Some(&eng), &pq_c, Some(cog), 4326),
                    |b, cogs| apply_unscale_cogs(b, cogs, None),
                )
                .await?;
                sink.extend(failed);
                Ok((val, used))
            }
        })
    };

    if pq.zones_url.is_none() && (*method == Method::GET || body_bytes.is_empty()) {
        let wgs_bbox = cat_bounds.ok_or_else(|| TilerError::BadRequest("GET /statistics on temporal catalog requires catalog bounds or POST GeoJSON geometry".into()))?;
        let (val, used, failed) = compute_temporal_global_stats_native(
            &engine.tiler,
            catalog.as_ref(),
            &windows,
            &temporal_raster_opts(&pq)?,
            wgs_bbox,
            pq.max_size.to_raw(),
            pq.width,
            pq.height,
            &stats_opts,
            |cog| resolve_resample(Some(engine), &pq, Some(cog), 4326),
            |b, cogs| apply_unscale_cogs(b, cogs, None),
        )
        .await?;
        return Ok(statistics::json_stats_with_assets_resp(
            &val, &used, &failed,
        ));
    }
    statistics::dispatch_zones_or_geojson_stats(
        engine,
        &pq,
        &body_bytes,
        pq.coord_crs.as_ref(),
        cat_bounds,
        ndjson,
        true,
        Some(&failed_sink),
        compute_for_mask,
    )
    .await
}
