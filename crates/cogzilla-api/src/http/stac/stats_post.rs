use super::{StacRouteMode, stats_input};
use crate::engine::TileEngine;
use crate::http::query::ParsedQuery;
use crate::stac::StacSource;
use cogzilla_tiler::TilerError;
use cogzilla_tiler::stac::statistics::StatsRoute;
use hyper::{Method, Request};
use std::sync::Arc;

pub(super) async fn handle_post_statistics<B>(
    engine: &Arc<TileEngine>,
    method: &Method,
    stac_source: StacSource,
    route_mode: StacRouteMode<'_>,
    pq: ParsedQuery,
    req: Request<B>,
) -> Result<super::Resp, TilerError>
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let (ndjson, body_bytes) =
        crate::http::statistics::prepare_statistics_request(method, &pq, req).await?;

    let plan = Arc::new(
        stats_input::resolve(engine, stac_source, route_mode, pq, StatsRoute::Polygon).await?,
    );
    let compute_plan = Arc::clone(&plan);
    let pq = plan.query();
    let tiler = Arc::clone(&engine.tiler);
    crate::http::statistics::dispatch_zones_or_geojson_stats(
        engine,
        pq,
        &body_bytes,
        pq.coord_crs.as_ref(),
        plan.bounds,
        ndjson,
        false,
        None,
        Arc::new(move |mask, bbox| {
            let plan = Arc::clone(&compute_plan);
            let tiler = Arc::clone(&tiler);
            async move { Ok((plan.evaluate(&tiler, mask, bbox).await?, Vec::new())) }
        }),
    )
    .await
}
