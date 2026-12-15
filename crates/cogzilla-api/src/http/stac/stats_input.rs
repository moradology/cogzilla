use super::{StacRouteMode, helpers::*};
use crate::engine::TileEngine;
use crate::http::{band_request::to_style_inputs, ogc::stats_inputs, query::ParsedQuery};
use crate::stac::StacSource;
use cogzilla_tiler::TilerError;
use cogzilla_tiler::output::select::StacAssetLike;
use cogzilla_tiler::stac::{
    route_ops::{ResolvedStacExpanded, ResolvedStacRaw},
    server_helpers::check_stats_algorithm,
    statistics::{EpochBounds, ResolvedStatsInput, StatsQuery, StatsRoute, StatsSettings},
};

impl StatsQuery for ParsedQuery {
    fn settings(&self) -> StatsSettings<'_> {
        StatsSettings {
            stats: stats_inputs(self),
            style: to_style_inputs(self),
            ortho: self.ortho_options(),
            nodata: self.nodata,
            max_size: self.max_size.to_raw(),
            asset_as_band: self.asset_as_band,
            dst_crs: self.dst_crs.as_ref().map(|(c, _)| c),
            coord_crs: self.coord_crs.as_ref(),
            has_asset_expr: !self.asset_exprs.is_empty(),
            multiple_entries: self.asset_entries.len() > 1,
        }
    }

    fn expand<A: StacAssetLike>(
        &mut self,
        names: &[String],
        assets: Vec<A>,
        expr: Option<String>,
        read_names: bool,
    ) -> Result<(Vec<A>, Option<Vec<u16>>), TilerError> {
        expand_stac_asset_bidx(self, names, assets, expr, read_names)
    }
    fn apply_epoch_selection(&mut self, expanded: &ResolvedStacExpanded) {
        apply_epoch_selection(self, expanded);
    }
    fn set_expression(&mut self, expr: String) {
        self.expr_raw = Some(expr);
    }
    fn entry_options(&self, names: &[String]) -> Vec<(Option<String>, Option<Vec<u16>>)> {
        stac_entry_options(self, names)
    }
    fn selected_bands(&self, name: &str) -> Option<&[u16]> {
        stac_asset_selected_bands(self, name)
    }
}

impl EpochBounds<ParsedQuery> for TileEngine {
    async fn epoch_bounds(
        &self,
        query: &ParsedQuery,
        items: &[std::sync::Arc<crate::stac::StacItem>],
        assets: &[crate::stac::StacRasterAsset],
        slots: &[usize],
        epochs: &[usize],
        footprint: crate::stac::EpochFootprintMode,
    ) -> Result<[f64; 4], TilerError> {
        compute_epochs_wgs84_bounds(self, items, Some((assets, slots, epochs, footprint)), query)
            .await
    }
}

pub(super) async fn resolve(
    engine: &TileEngine,
    source: StacSource,
    mode: StacRouteMode<'_>,
    pq: ParsedQuery,
    route: StatsRoute,
) -> Result<ResolvedStatsInput<ParsedQuery>, TilerError> {
    let multi = matches!(&source, StacSource::Urls(urls) if urls.len() > 1);
    if route == StatsRoute::Polygon || (multi && route == StatsRoute::Summary) {
        check_stats_algorithm(pq.algorithm.as_deref(), route == StatsRoute::Summary)?;
    }
    let items = if multi || route == StatsRoute::Asset {
        source.load_epochs(engine).await?
    } else {
        vec![source.load(engine).await?]
    };
    let expr = if route == StatsRoute::Asset {
        None
    } else {
        pq.expr_raw.as_deref()
    };
    let mut raw =
        resolve_stac_epochs_raw_from_items(engine, items, &pq, expr, pq.nodata, true).await?;
    if route == StatsRoute::Summary
        && mode.is_pgstac_item()
        && let ResolvedStacRaw::Single { rewritten_expr, .. } = &mut raw
    {
        rewritten_expr.clone_from(&pq.expr_raw);
        #[cfg(feature = "pgstac")]
        if let Some(expression) = rewritten_expr {
            crate::http::pgstac::check_item_band_math_names(expression)?;
        }
    }
    ResolvedStatsInput::resolve(&engine.tiler, raw, pq, mode, route, engine).await
}
