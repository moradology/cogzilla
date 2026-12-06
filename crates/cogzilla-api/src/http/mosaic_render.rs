//! Thin HTTP adapter over [`cogzilla_tiler::mosaic::render_ops`].

use cogzilla_tiler::RenderStyle;
use cogzilla_tiler::deps::io::OpenedCog;
use cogzilla_tiler::deps::kernel::{OutputFormat, pixel_selection::Selection};
use cogzilla_tiler::deps::raster::SampleType;
use cogzilla_tiler::output::select::u16_png_render_format;
use cogzilla_tiler::plan::tile::ResolvedTileRequest;
use crate::engine::{EngineError, TileEngine};
use crate::http::band_request::{apply_unscale_cogs, resolve_resample};
use crate::http::query::ParsedQuery;
use crate::http::format::{GEOTIFF_CONTENT_TYPE, geotiff_render_format, wants_u16_png};
use crate::http::request_helpers::resolve_custom_lut;
use cogzilla_tiler::stac::tile_helpers::names_in_expression;
use std::sync::Arc;
use cogzilla_tiler::mosaic::render_ops::{self, MosaicHeaders, MosaicTileRenderOpts, MosaicTileSpec};

fn parse_output_dtype(value: Option<&str>) -> Result<SampleType, EngineError> {
    value.and_then(|name| cogzilla_tiler::array_type::cast_type(Some(name)))
        .ok_or_else(|| EngineError::BadRequest("output_dtype must name a supported numeric dtype".into()))
}

pub(super) fn registered_output_dtype(value: Option<&serde_json::Value>) -> Result<Option<SampleType>, EngineError> {
    value.map(|value| parse_output_dtype(value.as_str())).transpose()
}

pub(super) fn numeric_mosaic_tile(pq: &ParsedQuery, ext: Option<&str>) -> bool {
    matches!(ext.filter(|ext| !ext.is_empty()).or(pq.format_param.as_deref()), Some("npy" | "tif" | "tiff"))
        && pq.rescale.is_empty()
        && pq.color_formula.is_none()
        && !pq.colormap_explicit
        && pq.custom_colormap_json.is_none()
        && pq.algorithm.is_none()
}

pub(super) fn resolve_output_dtype(
    pq: &ParsedQuery,
    ext: Option<&str>,
    default: Option<SampleType>,
) -> Result<Option<SampleType>, EngineError> {
    let requested = pq.output_dtype.as_deref().map(|name| parse_output_dtype(Some(name))).transpose()?;
    if numeric_mosaic_tile(pq, ext) {
        Ok(requested.or(default))
    } else if requested.is_some() {
        Err(EngineError::BadRequest("output_dtype requires a numeric .npy or .tif tile".into()))
    } else {
        Ok(None)
    }
}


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

pub(super) fn paint_mosaic_selection(
    pq: &ParsedQuery,
    selected: cogzilla_tiler::deps::kernel::pixel_selection::Selected,
    pixels: usize,
    style: &RenderStyle,
    lut: Option<&cogzilla_tiler::deps::kernel::CustomColormap>,
    formula: Option<&cogzilla_tiler::deps::kernel::ColorFormula>,
) -> Result<Vec<u8>, EngineError> {
    let result_style;
    let style = if pq.pixel_selection.by_last_band() || pq.pixel_selection == Selection::Count {
        let bands = selected.bands;
        if !matches!(bands, 1 | 3) {
            return Err(EngineError::BadRequest(format!(
                "pixel_selection={} produced {bands} data bands; images require one or three bands (use .npy or .tif)",
                pq.pixel_selection.name(),
            )));
        }
        if bands != 1 && (pq.colormap_explicit || pq.custom_colormap_json.is_some()) {
            return Err(EngineError::BadRequest(
                "a mosaic colormap requires a single data band after pixel selection".into(),
            ));
        }
        if !pq.rescale.is_empty() && pq.rescale.len() != 1 && pq.rescale.len() != bands {
            return Err(EngineError::BadRequest(format!(
                "expected one rescale pair or one pair per mosaic output band ({bands})",
            )));
        }
        result_style = RenderStyle::MultiBand { bands_1based: (1..=bands as u16).collect() };
        &result_style
    } else {
        style
    };
    let rescales = paint_rescales_from_pq(pq, style, selected.bands)?;
    Ok(render_ops::paint_selected(selected, pixels, style, &rescales, pq.colormap, lut, formula))
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn prepare_mosaic_tile_format(
    engine: &TileEngine,
    pq: &ParsedQuery,
    treq: &mut ResolvedTileRequest,
    content_type: &str,
    scenes: &[Vec<String>],
    first_cogs: &[Arc<OpenedCog>],
    mut sample_type: SampleType,
    auto_format: bool,
    may_composite: bool,
) -> Option<MosaicHeaders> {
    if auto_format {
        treq.format = OutputFormat::RawRgba;
        return None;
    }
    let raw = matches!(treq.format, OutputFormat::RawF32 | OutputFormat::Npy)
        || content_type == GEOTIFF_CONTENT_TYPE;
    let may_need_u16_png = content_type == "image/png"
        && !pq.unscale
        && pq.rescale.is_empty()
        && !pq.colormap_explicit
        && pq.custom_colormap_json.is_none()
        && pq.color_formula.is_none()
        && pq.algorithm.is_none()
        && pq.expr_raw.is_none();
    let headers = if scenes.len() > 1 && pq.pixel_selection != Selection::First && (raw || may_need_u16_png) {
        let hrefs = scenes.iter().flatten().cloned().collect();
        let headers = MosaicHeaders::scan(&engine.tiler, hrefs, first_cogs, false).await;
        sample_type = headers.sample_types().resolve().unwrap_or(sample_type);
        Some(headers)
    } else {
        None
    };
    let first_cog = first_cogs.first().map(Arc::as_ref);
    if raw {
        treq.format = geotiff_render_format(treq.format, content_type, pq, first_cog, &treq.style, sample_type, true);
    }
    if wants_u16_png(treq.format, content_type, pq, first_cog, &treq.style, sample_type) {
        treq.format = if pq.return_mask && may_composite && pq.pixel_selection == Selection::First {
            OutputFormat::Npy
        } else {
            u16_png_render_format(first_cog, pq.return_mask)
        };
    }
    headers
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn render_mosaic_scenes_styled_with_coverage(
    engine: &TileEngine, scenes: &[Vec<String>], treq: ResolvedTileRequest, pq: &ParsedQuery,
    first_has_colormap: bool, first_on_one_grid: bool, probe_unfilled: bool, failed_out: &mut Vec<String>,
    headers: Option<&MosaicHeaders>,
    output_dtype: Option<SampleType>,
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
        headers,
        output_dtype,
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
        |sel, px, b, lut| paint_mosaic_selection(pq, sel, px, b, lut, cf.as_ref()),
    ).await
}

#[cfg(test)]
mod tests;
