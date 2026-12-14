use super::{StacRouteMode, stats_input};
use crate::engine::TileEngine;
use crate::http::query::ParsedQuery;
use crate::stac::StacSource;
use bytes::Bytes;
use cogzilla_tiler::TilerError;
use cogzilla_tiler::stac::statistics::StatsRoute;
use std::sync::Arc;

pub(super) async fn handle_asset_statistics(
    engine: &Arc<TileEngine>,
    source: &StacSource,
    pq: &ParsedQuery,
) -> Result<(Bytes, &'static str), TilerError> {
    statistics(
        engine,
        source.clone(),
        StacRouteMode::Stac,
        pq.clone(),
        StatsRoute::Asset,
    )
    .await
}

pub(super) async fn handle_get_statistics(
    engine: &Arc<TileEngine>,
    source: StacSource,
    mode: StacRouteMode<'_>,
    pq: ParsedQuery,
) -> Result<(Bytes, &'static str), TilerError> {
    statistics(engine, source, mode, pq, StatsRoute::Summary).await
}

async fn statistics(
    engine: &TileEngine,
    source: StacSource,
    mode: StacRouteMode<'_>,
    pq: ParsedQuery,
    route: StatsRoute,
) -> Result<(Bytes, &'static str), TilerError> {
    let input = stats_input::resolve(engine, source, mode, pq, route).await?;
    let value = input.summary(&engine.tiler).await?;
    Ok((Bytes::from(value.to_string()), "application/json"))
}
