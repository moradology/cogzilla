//! Thin HTTP adapter over [`cogzilla_tiler::mosaic::render_ops`].

use bytes::Bytes;
use cogzilla_tiler::RenderStyle;
use cogzilla_tiler::plan::tile::ResolvedTileRequest;
use crate::engine::{EngineError, TileEngine};
use crate::http::band_request::{apply_unscale_cogs, resolve_resample};
use crate::http::query::ParsedQuery;
use crate::http::request_helpers::resolve_custom_lut;
use cogzilla_tiler::stac::tile_helpers::names_in_expression;
use std::sync::Arc;
use cogzilla_tiler::mosaic::render_ops::{self, MosaicTileRenderOpts, MosaicTileSpec};


pub(super) use cogzilla_tiler::mosaic::render_ops::{
    MAX_MEDIAN_BUFFER_BYTES, default_raw_band_count, scene_data_bands_and_dtype,
};

pub(super) fn filter_params_from_pq(pq: &ParsedQuery) -> cogzilla_tiler::mosaic::catalog_ops::CatalogFilterParams {
    cogzilla_tiler::mosaic::catalog_ops::CatalogFilterParams {
        assets: pq.assets.clone(),
        datetime: pq.datetime.clone(),
        collections: pq.collections.clone(),
        filter: pq.filter.clone(),
        filter_lang: pq.filter_lang.clone(),
        scan_limit: pq.scan_limit,
        sort_by_datetime: pq.sort_by_datetime,
        allow_coverage_pruning: pq.pixel_selection == cogzilla_tiler::deps::kernel::pixel_selection::Selection::First,
    }
}

pub(super) fn catalog_query_from_pq(
    pq: &ParsedQuery,
    bbox_3857: [f64; 4],
    grid: Option<cogzilla_tiler::deps::catalog::coverage::SampleGrid>,
) -> cogzilla_tiler::deps::catalog::catalog::CatalogQuery {
    filter_params_from_pq(pq).to_catalog_query(bbox_3857, grid)
}

pub(super) fn geoparquet_opts_from_pq(pq: &ParsedQuery) -> cogzilla_tiler::deps::catalog::geoparquet::GeoparquetOptions {
    let mut opts = cogzilla_tiler::deps::catalog::geoparquet::GeoparquetOptions::default();
    if !pq.assets.is_empty() {
        opts.assets = pq.assets.clone();
    }
    if !pq.collections.is_empty() {
        opts.collections = pq.collections.clone();
    }
    if let Some(n) = pq.scan_limit {
        opts.scan_limit = n;
    }
    if let Some(b) = pq.sort_by_datetime {
        opts.sort_by_datetime = b;
    }
    opts
}

pub(super) fn validate_mosaic_tile_params(_pq: &ParsedQuery, tile_size: u32) -> Result<(), EngineError> {
    let max_ts = crate::config::Config::global().max_tilesize;
    if !(64..=max_ts).contains(&tile_size) {
        return Err(EngineError::BadRequest(format!("mosaic tile_size must be in 64..={max_ts} (got {tile_size})")));
    }
    Ok(())
}

pub(super) fn prepare_mosaic_pq(pq: &ParsedQuery) -> Result<ParsedQuery, EngineError> {
    let Some(raw) = pq.expr_raw.as_deref().filter(|_| !pq.assets.is_empty()) else { return Ok(pq.clone()); };
    if !names_in_expression(raw, &pq.assets) { return Ok(pq.clone()); }
    let mut out = pq.clone();
    out.expr_raw = Some(crate::stac::rewrite_stac_expr(raw, &pq.assets)?);
    Ok(out)
}

pub(super) async fn open_first_mosaic_scene_cogs(engine: &TileEngine, scenes: &[Vec<String>]) -> Result<Vec<Arc<cogzilla_tiler::deps::io::OpenedCog>>, EngineError> {
    render_ops::open_first_mosaic_scene_cogs(&engine.store, scenes).await
}

pub(super) fn paint_rescales_from_pq(
    pq: &ParsedQuery,
    bands: &RenderStyle,
    selected_bands: usize,
) -> Result<Vec<(f32, f32)>, EngineError> {
    if !matches!(bands, RenderStyle::MultiBand { .. }) || pq.rescale.is_empty() {
        return Ok(Vec::new());
    }
    let r0 = pq.first_numeric_rescale()?.unwrap_or((0.0, 255.0));
    if selected_bands >= 3 {
        let r1 = pq.numeric_rescale_at(1)?.unwrap_or(r0);
        let r2 = pq.numeric_rescale_at(2)?.unwrap_or(r0);
        Ok(vec![r0, r1, r2])
    } else {
        Ok(vec![r0])
    }
}

pub(super) async fn render_mosaic_tile_styled(
    engine: &TileEngine, urls: &[String], treq: ResolvedTileRequest, pq: &ParsedQuery,
    first_has_colormap: bool, failed_out: &mut Vec<String>,
) -> Result<Bytes, EngineError> {
    let scenes: Vec<Vec<String>> = urls.iter().map(|u| vec![u.clone()]).collect();
    render_mosaic_scenes_styled_with_coverage(
        engine, &scenes, treq, pq, first_has_colormap, true, false, failed_out,
    )
    .await
    .map(|out| out.bytes)
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn render_mosaic_scenes_styled_with_coverage(
    engine: &TileEngine, scenes: &[Vec<String>], treq: ResolvedTileRequest, pq: &ParsedQuery,
    first_has_colormap: bool, first_on_one_grid: bool, probe_unfilled: bool, failed_out: &mut Vec<String>,
) -> Result<render_ops::MosaicStyledTile, EngineError> {
    let eff_pq = prepare_mosaic_pq(pq)?;
    let (pq, cf) = (&eff_pq, eff_pq.parse_color_formula()?);
    let spec = MosaicTileSpec {
        tile: treq.tile,
        tile_size: treq.tile_size,
        style: treq.style,
        resample: treq.resample,
        format: treq.format,
        unscale: treq.unscale,
    };
    let opts = MosaicTileRenderOpts {
        pixel_selection: pq.pixel_selection, nodata: pq.nodata, buffer: pq.buffer, unscale: pq.unscale,
        return_mask: pq.return_mask, bidx_empty: pq.bidx.is_empty(), has_expr: pq.expr_raw.is_some(),
        has_algorithm: pq.algorithm.is_some(), has_custom_colormap: pq.custom_colormap_json.is_some(),
        colormap_explicit: pq.colormap_explicit, color_formula: cf.as_ref(), quality_expr: pq.quality_expr.as_deref(),
    };
    render_ops::render_mosaic_scenes_styled_with_coverage(
        &engine.tiler, scenes, spec, &opts, first_has_colormap, first_on_one_grid, probe_unfilled, failed_out,
        |b, cogs| apply_unscale_cogs(b, cogs, None),
        |cog, b| resolve_custom_lut(pq, cog, b),
        |cog| resolve_resample(Some(engine), pq, Some(cog), 3857),
        |sel, px, b, lut| {
            let rescales = paint_rescales_from_pq(pq, b, sel.bands)?;
            Ok(render_ops::paint_selected(sel, px, b, &rescales, pq.colormap, lut, cf.as_ref()))
        },
    ).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http::query::parse_query;
    use cogzilla_tiler::deps::kernel::pixel_selection::Selection;

    #[test]
    fn filter_params_from_pq_propagates_filters_and_coverage_pruning_flag() {
        let pq_first = parse_query(Some(
            "assets=B04&assets=B03&datetime=2024-01-01/2024-12-31&collections=s2,l8&filter=eo:cloud_cover<10&filter-lang=cql2-text&scan_limit=50&sort_by_datetime=true&pixel_selection=first",
        ));
        let fp = filter_params_from_pq(&pq_first);
        assert_eq!(fp.assets, vec!["B04", "B03"]);
        assert_eq!(fp.datetime.as_deref(), Some("2024-01-01/2024-12-31"));
        assert_eq!(fp.collections, vec!["s2", "l8"]);
        assert_eq!(fp.filter.as_deref(), Some("eo:cloud_cover<10"));
        assert_eq!(fp.filter_lang.as_deref(), Some("cql2-text"));
        assert_eq!(fp.scan_limit, Some(50));
        assert_eq!(fp.sort_by_datetime, Some(true));
        assert!(fp.allow_coverage_pruning);

        let pq_mean = parse_query(Some("pixel_selection=mean"));
        assert_eq!(pq_mean.pixel_selection, Selection::Mean);
        assert!(!filter_params_from_pq(&pq_mean).allow_coverage_pruning);

        let pq_highest = parse_query(Some("pixel_selection=highest"));
        assert!(!filter_params_from_pq(&pq_highest).allow_coverage_pruning);
    }

    #[test]
    fn catalog_query_from_pq_propagates_bbox_and_filters() {
        let pq = parse_query(Some("collections=sentinel&scan_limit=12&pixel_selection=first"));
        let bbox = [-1000.0, -2000.0, 1000.0, 2000.0];
        let q = catalog_query_from_pq(&pq, bbox, None);
        assert_eq!(q.bbox_3857, bbox);
        assert_eq!(q.collections, vec!["sentinel"]);
        assert_eq!(q.scan_limit, Some(12));
        assert!(q.grid.is_none());
    }

    #[test]
    fn geoparquet_opts_from_pq_applies_overrides_and_keeps_defaults() {
        let def = geoparquet_opts_from_pq(&parse_query(None));
        let expected_def = cogzilla_tiler::deps::catalog::geoparquet::GeoparquetOptions::default();
        assert_eq!(def.assets, expected_def.assets);
        assert_eq!(def.collections, expected_def.collections);
        assert_eq!(def.scan_limit, expected_def.scan_limit);
        assert_eq!(def.sort_by_datetime, expected_def.sort_by_datetime);

        let pq = parse_query(Some(
            "assets=red,nir&collections=landsat&scan_limit=77&sort_by_datetime=false",
        ));
        let opts = geoparquet_opts_from_pq(&pq);
        assert_eq!(opts.assets, vec!["red", "nir"]);
        assert_eq!(opts.collections, vec!["landsat"]);
        assert_eq!(opts.scan_limit, 77);
        assert!(!opts.sort_by_datetime);

        // Partial overrides leave untouched fields at GeoparquetOptions::default().
        let partial = geoparquet_opts_from_pq(&parse_query(Some("scan_limit=15")));
        assert_eq!(partial.assets, expected_def.assets);
        assert_eq!(partial.collections, expected_def.collections);
        assert_eq!(partial.scan_limit, 15);
        assert_eq!(partial.sort_by_datetime, expected_def.sort_by_datetime);
    }

    #[test]
    fn validate_mosaic_tile_params_enforces_min_and_max_bounds() {
        let pq = parse_query(None);
        assert!(validate_mosaic_tile_params(&pq, 64).is_ok());
        assert!(validate_mosaic_tile_params(&pq, 256).is_ok());

        for bad in [0, 1, 63, u32::MAX] {
            let err = validate_mosaic_tile_params(&pq, bad).unwrap_err();
            assert!(
                matches!(err, EngineError::BadRequest(_)),
                "tile_size={bad} should return BadRequest, got {err:?}"
            );
        }
    }

    #[test]
    fn prepare_mosaic_pq_rewrites_asset_expressions_and_leaves_others_unchanged() {
        // No expression -> unchanged.
        let pq_none = parse_query(Some("assets=red,nir"));
        assert_eq!(prepare_mosaic_pq(&pq_none).unwrap().expr_raw, None);

        // Expression without assets -> unchanged.
        let pq_no_assets = parse_query(Some("expression=b1+b2"));
        assert_eq!(prepare_mosaic_pq(&pq_no_assets).unwrap().expr_raw.as_deref(), Some("b1+b2"));

        // Expression not referencing asset names -> unchanged.
        let pq_band_expr = parse_query(Some("assets=red,nir&expression=b1-b2"));
        assert_eq!(prepare_mosaic_pq(&pq_band_expr).unwrap().expr_raw.as_deref(), Some("b1-b2"));

        // Expression referencing asset names -> rewritten to b1/b2.
        let pq_asset_expr = parse_query(Some("assets=red,nir&expression=(nir-red)/(nir+red)"));
        let rewritten = prepare_mosaic_pq(&pq_asset_expr).unwrap();
        assert_eq!(rewritten.expr_raw.as_deref(), Some("(b2-b1)/(b2+b1)"));
    }

    #[test]
    fn paint_rescales_from_pq_respects_selected_band_count() {
        let style = RenderStyle::MultiBand { bands_1based: vec![1] };
        let pq_one = parse_query(Some("rescale=0,100"));
        assert_eq!(paint_rescales_from_pq(&pq_one, &style, 1).unwrap(), vec![(0.0, 100.0)]);
        assert_eq!(paint_rescales_from_pq(&pq_one, &style, 3).unwrap(), vec![(0.0, 100.0); 3]);

        // Unused 2nd channel percentile does not fail a 1-band gray selection, but fails 3-band RGB.
        let pq_extra_pct = parse_query(Some("rescale=0,100&rescale=p2,p98"));
        assert_eq!(paint_rescales_from_pq(&pq_extra_pct, &style, 1).unwrap(), vec![(0.0, 100.0)]);
        assert!(matches!(paint_rescales_from_pq(&pq_extra_pct, &style, 3), Err(EngineError::BadRequest(_))));
    }
}
