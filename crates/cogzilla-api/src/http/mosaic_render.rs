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

pub(super) fn geoparquet_opts_from_query(raw_query: &str) -> cogzilla_tiler::deps::catalog::geoparquet::GeoparquetOptions {
    let (pq, mut opts) = (
        super::query::parse_query(Some(raw_query)),
        cogzilla_tiler::deps::catalog::geoparquet::GeoparquetOptions::default(),
    );
    if !pq.assets.is_empty() {
        opts.assets = pq.assets;
    }
    if !pq.collections.is_empty() {
        opts.collections = pq.collections;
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
    render_ops::render_mosaic_scenes_styled(
        &engine.tiler, scenes, spec, &opts, first_has_colormap, first_on_one_grid, failed_out,
        |b, cogs| apply_unscale_cogs(b, cogs, None),
        |cog, b| resolve_custom_lut(pq, cog, b),
        |cog| resolve_resample(Some(engine), pq, Some(cog), 3857),
        |sel, px, b, lut| paint_selected(sel, px, b, pq, lut),
    ).await
}
