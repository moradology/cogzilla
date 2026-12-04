//! Thin HTTP adapter over [`cogzilla_tiler::mosaic::render_ops`].

use crate::http::paint;
use bytes::Bytes;
use cogzilla_tiler::deps::kernel::CustomColormap;
use cogzilla_tiler::deps::kernel::pixel_selection::Selected;
use cogzilla_tiler::RenderStyle;
use cogzilla_tiler::plan::tile::ResolvedTileRequest;
use crate::engine::{EngineError, TileEngine};
use crate::http::band_request::{apply_unscale_cogs, resolve_resample};
use crate::http::paint::Paint;
use crate::http::query::ParsedQuery;
use crate::http::request_helpers::resolve_custom_lut;
use crate::http::stac_helpers::names_in_expression;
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

pub(super) fn paint_selected(
    mut selected: Selected, pixels: usize, bands: &RenderStyle, pq: &ParsedQuery, custom: Option<&CustomColormap>,
) -> Result<Vec<u8>, EngineError> {
    let (formula, three) = (pq.parse_color_formula()?, selected.bands >= 3);
    let paint = match (Paint::of(bands), bands) {
        (Some(p @ (Paint::Rgb { .. } | Paint::Lupton(_))), _) if three => p,
        (Some(p @ Paint::Gray { .. }), _) if !three => p,
        (_, RenderStyle::ExprRgb { rescale_min, rescale_max, .. }) if three => Paint::Rgb { min: *rescale_min, max: *rescale_max },
        (_, RenderStyle::MultiBand { .. }) if three && !pq.rescale.is_empty() => {
            let r0 = pq.first_numeric_rescale()?.unwrap_or((0.0, 255.0));
            let (r1, r2) = (pq.numeric_rescale_at(1)?.unwrap_or(r0), pq.numeric_rescale_at(2)?.unwrap_or(r0));
            Paint::Rgb { min: [r0.0, r1.0, r2.0], max: [r0.1, r1.1, r2.1] }
        }
        (_, RenderStyle::MultiBand { .. }) if !three && !pq.rescale.is_empty() => {
            let (min, max) = pq.first_numeric_rescale()?.unwrap_or((0.0, 255.0));
            Paint::Gray { min, max, colormap: pq.colormap }
        }
        _ if three => Paint::Rgb { min: [0.0; 3], max: [255.0; 3] },
        _ => Paint::Gray { min: 0.0, max: 255.0, colormap: pq.colormap },
    };
    if three {
        selected.bands = 3;
        let mut rgba = paint.rgba(&selected, pixels);
        if let Some(f) = &formula { f.apply_buffer_in_place(&mut rgba, 4); }
        return Ok(rgba);
    }
    if let (Some(custom), Paint::Gray { min, max, .. }) = (custom, paint) {
        let inv = 255.0 / cogzilla_tiler::deps::kernel::safe_rescale_denom(min, max);
        let mut rgba = vec![0u8; pixels * 4];
        for (px, v) in rgba.chunks_exact_mut(4).zip(&selected.values) {
            if v.is_finite() { px.copy_from_slice(&custom.lookup(*v, min, inv)); }
        }
        if let Some(f) = &formula { f.apply_buffer_in_place(&mut rgba, 4); }
        return Ok(rgba);
    }
    Ok(match &formula {
        Some(f) => paint.rgba_through(&selected, pixels, &paint::formula_levels(f)),
        None => paint.rgba(&selected, pixels),
    })
}

pub(super) async fn render_mosaic_tile_styled(
    engine: &TileEngine, urls: &[String], treq: ResolvedTileRequest, pq: &ParsedQuery,
    first_has_colormap: bool, failed_out: &mut Vec<String>,
) -> Result<Bytes, EngineError> {
    let scenes: Vec<Vec<String>> = urls.iter().map(|u| vec![u.clone()]).collect();
    render_mosaic_scenes_styled(engine, &scenes, treq, pq, first_has_colormap, true, failed_out).await
}

pub(super) async fn render_mosaic_scenes_styled(
    engine: &TileEngine, scenes: &[Vec<String>], treq: ResolvedTileRequest, pq: &ParsedQuery,
    first_has_colormap: bool, first_on_one_grid: bool, failed_out: &mut Vec<String>,
) -> Result<Bytes, EngineError> {
    render_mosaic_scenes_styled_with_coverage(
        engine, scenes, treq, pq, first_has_colormap, first_on_one_grid, false, failed_out,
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
        |sel, px, b, lut| paint_selected(sel, px, b, pq, lut),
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
    fn paint_selected_single_band_gray_handles_nan_rescale_custom_lut_and_formula() {
        let pq = parse_query(Some("rescale=0,100"));
        let sel = Selected { values: vec![0.0, 50.0, 100.0, f32::NAN], bands: 1 };
        let style = RenderStyle::MultiBand { bands_1based: vec![1] };

        let rgba = paint_selected(sel.clone(), 4, &style, &pq, None).unwrap();
        assert_eq!(rgba.len(), 16);
        // 0 -> [0,0,0,255], 50 -> ~128, 100 -> [255,255,255,255], NaN -> [0,0,0,0]
        assert_eq!(&rgba[0..4], &[0, 0, 0, 255]);
        assert!((rgba[4] as i32 - 128).abs() <= 1);
        assert_eq!(rgba[7], 255);
        assert_eq!(&rgba[8..12], &[255, 255, 255, 255]);
        assert_eq!(&rgba[12..16], &[0, 0, 0, 0]);

        // Custom colormap path: maps finite pixels via LUT, keeps NaN transparent.
        let lut = CustomColormap::from_json_str(r#"{"0":[10,20,30,255],"100":[200,210,220,255]}"#, false).unwrap();
        let rgba_lut = paint_selected(sel.clone(), 4, &style, &pq, Some(&lut)).unwrap();
        assert_eq!(&rgba_lut[0..4], &[10, 20, 30, 255]);
        assert_eq!(&rgba_lut[8..12], &[200, 210, 220, 255]);
        assert_eq!(&rgba_lut[12..16], &[0, 0, 0, 0]);

        // Color formula path (Gamma RGB 2.0 brightens mid-gray 0.5 -> ~0.707).
        let pq_gamma = parse_query(Some("rescale=0,100&color_formula=Gamma%20RGB%202.0"));
        let rgba_gamma = paint_selected(sel.clone(), 4, &style, &pq_gamma, None).unwrap();
        assert!(rgba_gamma[4] > rgba[4], "gamma 2.0 should brighten mid-gray");
        assert_eq!(&rgba_gamma[12..16], &[0, 0, 0, 0]);

        // Invalid color formula returns BadRequest.
        let pq_bad = parse_query(Some("color_formula=NotARealOp%20RGB%201.0"));
        let err = paint_selected(sel, 4, &style, &pq_bad, None).unwrap_err();
        assert!(matches!(err, EngineError::BadRequest(_)));
    }

    #[test]
    fn paint_selected_three_band_rgb_supports_multiband_rescale_and_fallback() {
        let sel = Selected { values: vec![0.0, 100.0, 50.0, 200.0, 100.0, 100.0], bands: 3 };
        let pq_rescale = parse_query(Some("rescale=0,100&rescale=0,200&rescale=0,100"));
        let style = RenderStyle::MultiBand { bands_1based: vec![1, 2, 3] };

        let rgba = paint_selected(sel.clone(), 2, &style, &pq_rescale, None).unwrap();
        assert_eq!(rgba.len(), 8);
        assert_eq!(rgba[3], 255);
        assert_eq!(rgba[7], 255);

        // Fallback RGB [0, 255] when style is SingleBand / no rescale on 3-band Selected.
        let pq_plain = parse_query(None);
        let style_single = RenderStyle::SingleBand {
            band_1based: 1,
            colormap: pq_plain.colormap,
            rescale: (0.0, 255.0),
        };
        let rgba_fb = paint_selected(sel, 2, &style_single, &pq_plain, None).unwrap();
        assert_eq!(rgba_fb.len(), 8);
        assert_eq!(rgba_fb[3], 255);
        assert_eq!(rgba_fb[7], 255);
    }
}
