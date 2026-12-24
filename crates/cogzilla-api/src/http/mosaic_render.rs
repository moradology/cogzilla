//! Thin HTTP adapter over [`cogzilla_tiler::mosaic::render_ops`].

use crate::engine::TileEngine;
use crate::http::band_request::to_style_inputs;
use crate::http::format::{GEOTIFF_CONTENT_TYPE, output_inputs};
use crate::http::ogc::{TileRequestParams, build_tile_request_for_tms};
use crate::http::query::ParsedQuery;
use cogzilla_tiler::ColorFormula;
use cogzilla_tiler::OpenedCog;
use cogzilla_tiler::SampleType;
use cogzilla_tiler::TilerError;
use cogzilla_tiler::mosaic::count::CountAlgorithm;
use cogzilla_tiler::mosaic::render_ops::{self, MosaicHeaders, MosaicLook, MosaicTileRenderOpts};
use cogzilla_tiler::output::select as core_format;
use cogzilla_tiler::output::select::DefaultBands;
use cogzilla_tiler::output::select::masked_f32_render_format;
use cogzilla_tiler::plan::tile::ResolvedTileRequest;
use cogzilla_tiler::stac::tile_helpers::names_in_expression;
use cogzilla_tiler::style::resolve::{build_render_style, build_selection_read_style};
use cogzilla_tiler::{OutputFormat, RenderStyle, Selection};
use std::borrow::Cow;
use std::sync::Arc;

fn parse_output_dtype(value: Option<&str>) -> Result<SampleType, TilerError> {
    value
        .and_then(|name| cogzilla_tiler::array_type::cast_type(Some(name)))
        .ok_or_else(|| {
            TilerError::BadRequest("output_dtype must name a supported numeric dtype".into())
        })
}

pub(super) fn registered_output_dtype(
    value: Option<&serde_json::Value>,
) -> Result<Option<SampleType>, TilerError> {
    value
        .map(|value| parse_output_dtype(value.as_str()))
        .transpose()
}

pub(super) fn infer_first_dtype(pq: &ParsedQuery, ext: Option<&str>) -> bool {
    pq.pixel_selection == Selection::First
        && pq.expr_raw.is_none()
        && pq.asset_exprs.is_empty()
        && numeric_mosaic_output(pq, ext)
}

fn numeric_mosaic_output(pq: &ParsedQuery, ext: Option<&str>) -> bool {
    matches!(
        ext.filter(|ext| !ext.is_empty())
            .or(pq.format_param.as_deref()),
        Some("npy" | "tif" | "tiff")
    ) && pq.rescale.is_empty()
        && pq.color_formula.is_none()
        && !pq.colormap_explicit
        && pq.custom_colormap_json.is_none()
        && pq.algorithm.is_none()
}

pub(super) fn resolve_output_dtype(
    pq: &ParsedQuery,
    ext: Option<&str>,
    default: Option<SampleType>,
) -> Result<Option<SampleType>, TilerError> {
    let requested = pq
        .output_dtype
        .as_deref()
        .map(|name| parse_output_dtype(Some(name)))
        .transpose()?;
    if numeric_mosaic_output(pq, ext) {
        Ok(requested.or(default))
    } else if requested.is_some() {
        Err(TilerError::BadRequest(
            "output_dtype requires a numeric .npy or .tif tile".into(),
        ))
    } else {
        Ok(None)
    }
}

pub(super) use cogzilla_tiler::mosaic::render_ops::{
    MAX_MEDIAN_BUFFER_BYTES, default_raw_band_count, scene_default_bands_and_dtype,
};

pub(super) fn filter_params_from_pq(
    pq: &ParsedQuery,
) -> cogzilla_tiler::mosaic::catalog_ops::CatalogFilterParams {
    cogzilla_tiler::mosaic::catalog_ops::CatalogFilterParams {
        assets: pq.assets.clone(),
        datetime: pq.datetime.clone(),
        collections: pq.collections.clone(),
        filter: pq.filter.clone(),
        filter_lang: pq.filter_lang.clone(),
        scan_limit: pq.scan_limit,
        sort_by_datetime: pq.sort_by_datetime,
        allow_coverage_pruning: pq.pixel_selection == cogzilla_tiler::Selection::First,
    }
}

pub(super) fn catalog_query_from_pq(
    pq: &ParsedQuery,
    bbox_3857: [f64; 4],
    grid: Option<cogzilla_tiler::SampleGrid>,
) -> cogzilla_tiler::CatalogQuery {
    filter_params_from_pq(pq).to_catalog_query(bbox_3857, grid)
}

pub(super) fn geoparquet_opts_from_pq(pq: &ParsedQuery) -> cogzilla_tiler::GeoparquetOptions {
    let mut opts = cogzilla_tiler::GeoparquetOptions::default();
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

pub(super) fn validate_mosaic_tile_params(
    _pq: &ParsedQuery,
    tile_size: u32,
) -> Result<(), TilerError> {
    let max_ts = crate::config::Config::global().max_tilesize;
    if !(64..=max_ts).contains(&tile_size) {
        return Err(TilerError::BadRequest(format!(
            "mosaic tile_size must be in 64..={max_ts} (got {tile_size})"
        )));
    }
    Ok(())
}

pub(super) fn prepare_mosaic_pq(pq: &ParsedQuery) -> Result<Cow<'_, ParsedQuery>, TilerError> {
    if let Some(raw) = pq.expr_raw.as_deref()
        && !pq.assets.is_empty()
        && names_in_expression(raw, &pq.assets)
    {
        let rewritten = crate::stac::rewrite_stac_expr(raw, &pq.assets)?;
        return Ok(Cow::Owned(ParsedQuery {
            expr_raw: Some(rewritten),
            ..pq.clone()
        }));
    }
    Ok(Cow::Borrowed(pq))
}

/// The request a built-in `algorithm` of a `pixel_selection=count` mosaic is on its own: one
/// over a one-band raster, the count. What picks or computes a scene's bands is not in it.
fn count_algorithm_query(pq: &ParsedQuery) -> Option<ParsedQuery> {
    (pq.pixel_selection == Selection::Count
        && pq.algorithm.is_some()
        && pq.registered_algorithm.is_none())
    .then(|| ParsedQuery {
        pixel_selection: Selection::First,
        bidx: Default::default(),
        expr_raw: None,
        asset_exprs: Vec::new(),
        asset_math_stages: None,
        band_math_type: None,
        complex_mode: None,
        complex_mode_error: None,
        unscale: false,
        ..pq.clone()
    })
}

/// The `algorithm` of a `pixel_selection=count` mosaic, which works on the count (#3334).
pub(super) fn count_algorithm(pq: &ParsedQuery) -> Result<Option<CountAlgorithm>, TilerError> {
    if let Some(count_pq) = count_algorithm_query(pq) {
        let style = build_render_style(&to_style_inputs(&count_pq), 1, SampleType::Uint8)?;
        return Ok(Some(CountAlgorithm::Style(style)));
    }
    Ok(pq
        .custom_algorithm_invocation()
        .filter(|_| pq.pixel_selection == Selection::Count)
        .map(CountAlgorithm::Custom))
}

/// What a `pixel_selection=count` mosaic reads of each scene, without the algorithm that
/// follows the count.
pub(super) fn count_read_style(
    pq: &ParsedQuery,
    default_bands: DefaultBands,
    sample_type: SampleType,
) -> Result<RenderStyle, TilerError> {
    let mut inputs = to_style_inputs(pq);
    inputs.algorithm = None;
    build_selection_read_style(&inputs, default_bands, sample_type, Selection::Count)
}

/// Build a mosaic tile request. When an algorithm works on the scene count, the request's style
/// is that algorithm's, and the style each scene is read with comes back beside it.
pub(super) fn build_mosaic_tile_request(
    engine: &TileEngine,
    pq: &ParsedQuery,
    params: &TileRequestParams<'_>,
    tms_id: &str,
    source_cog: Option<&OpenedCog>,
    typed_arrays: bool,
) -> Result<(ResolvedTileRequest, &'static str, Option<RenderStyle>), TilerError> {
    let build = |pq: &ParsedQuery, params: &TileRequestParams<'_>| {
        build_tile_request_for_tms(Some(engine), pq, params, tms_id, source_cog, typed_arrays)
    };
    let Some(count_pq) = count_algorithm_query(pq) else {
        let (treq, ct) = build(pq, params)?;
        return Ok((treq, ct, None));
    };
    let read = count_read_style(pq, params.default_bands, params.sample_type)?;
    let (mut treq, ct) = build(
        &count_pq,
        &TileRequestParams {
            default_bands: 1.into(),
            sample_type: SampleType::Uint8,
            ..*params
        },
    )?;
    treq.unscale = pq.unscale;
    Ok((treq, ct, Some(read)))
}

pub(super) async fn open_first_mosaic_scene_cogs(
    engine: &TileEngine,
    scenes: &[Vec<String>],
) -> Result<Vec<Arc<cogzilla_tiler::OpenedCog>>, TilerError> {
    render_ops::open_first_mosaic_scene_cogs(&engine.store, scenes).await
}

pub(super) fn mosaic_look<'a>(
    pq: &'a ParsedQuery,
    color_formula: Option<&'a ColorFormula>,
) -> MosaicLook<'a> {
    MosaicLook {
        colormap: pq.colormap,
        colormap_explicit: pq.colormap_explicit,
        custom_colormap_json: pq.custom_colormap_json.as_deref(),
        colormap_type_linear: pq.colormap_type_linear,
        colormap_space: pq.colormap_space,
        registered_colormap: pq.registered_colormap.as_ref(),
        rescale: &pq.rescale,
        color_formula,
        resample: pq.resample,
        reproject: pq.reproject,
    }
}

/// Keep unstyled dispersion values numeric until the mosaic array pass writes
/// Float64. Painting a uint8 source first would discard the fractional part.
pub(super) fn mosaic_render_format(
    fmt: OutputFormat,
    ct: &str,
    pq: &ParsedQuery,
    cog: Option<&OpenedCog>,
    bands: &RenderStyle,
    sample_type: SampleType,
) -> OutputFormat {
    let fmt = core_format::render_output_format(
        fmt,
        ct,
        &output_inputs(pq, cog, bands),
        cog,
        bands,
        sample_type,
        true,
    );
    if ct == GEOTIFF_CONTENT_TYPE
        && fmt == OutputFormat::RawRgba
        && pq.pixel_selection.is_dispersion()
        && pq.algorithm.is_none()
        && !crate::http::array_type::shown(pq)
        && matches!(
            bands,
            RenderStyle::SingleBand { .. }
                | RenderStyle::Rgb { .. }
                | RenderStyle::MultiBand { .. }
                | RenderStyle::Pansharpen { .. }
        )
    {
        cogzilla_tiler::output::select::masked_f32_render_format(cog, pq.return_mask)
    } else {
        fmt
    }
}

/// `fmt`, or its form with a mask plane when a registered algorithm on the scene count may answer
/// with translucent pixels, which bare values cannot carry into a GeoTIFF, PNG or JPEG XL.
pub(super) fn count_alpha_format(pq: &ParsedQuery, fmt: OutputFormat, ct: &str) -> OutputFormat {
    let staged = matches!(ct, GEOTIFF_CONTENT_TYPE | "image/png" | "image/jxl");
    if !staged
        || !pq.return_mask
        || pq.pixel_selection != Selection::Count
        || pq.registered_algorithm.is_none()
    {
        return fmt;
    }
    match fmt {
        OutputFormat::RawF32 => OutputFormat::Npy,
        OutputFormat::RawF64 => OutputFormat::NpyF64,
        other => other,
    }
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
        || content_type == GEOTIFF_CONTENT_TYPE
        || cogzilla_tiler::output::select::is_unstyled(
            treq.format,
            content_type,
            cogzilla_tiler::output::select::JxlStyling {
                has_rescale: !pq.rescale.is_empty(),
                has_colormap: pq.colormap_explicit || pq.custom_colormap_json.is_some(),
                has_color_formula: pq.color_formula.is_some(),
                ..Default::default()
            },
        );
    let may_need_u16_png = content_type == "image/png"
        && !pq.unscale
        && pq.rescale.is_empty()
        && !pq.colormap_explicit
        && pq.custom_colormap_json.is_none()
        && pq.color_formula.is_none()
        && pq.algorithm.is_none()
        && pq.expr_raw.is_none();
    let headers = if scenes.len() > 1
        && pq.pixel_selection != Selection::First
        && (raw || may_need_u16_png)
    {
        let hrefs = scenes.iter().flatten().cloned().collect();
        let headers = MosaicHeaders::scan(&engine.tiler, hrefs, first_cogs, false).await;
        sample_type = headers.sample_types().resolve().unwrap_or(sample_type);
        Some(headers)
    } else {
        None
    };
    let first_cog = first_cogs.first().map(Arc::as_ref);
    if raw {
        treq.format = mosaic_render_format(
            treq.format,
            content_type,
            pq,
            first_cog,
            &treq.style,
            sample_type,
        );
    }
    if core_format::wants_u16_png(
        treq.format,
        content_type,
        &output_inputs(pq, first_cog, &treq.style),
        first_cog,
        &treq.style,
        sample_type,
    ) {
        treq.format = if pq.return_mask && may_composite && pq.pixel_selection == Selection::First {
            OutputFormat::Npy
        } else {
            masked_f32_render_format(first_cog, pq.return_mask)
        };
    }
    treq.format = count_alpha_format(pq, treq.format, content_type);
    headers
}

/// The default bands a style built for `first` was given, when the request leaves the bands of each
/// scene to its own layout.
pub(super) fn implicit_style_bands(pq: &ParsedQuery, first: DefaultBands) -> Option<DefaultBands> {
    cogzilla_tiler::algorithm_math::reads_default_bands(&pq.bidx, pq.expr_raw.as_deref())
        .then_some(first)
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn render_mosaic_scenes_styled_with_coverage(
    engine: &TileEngine,
    scenes: &[Vec<String>],
    mut treq: ResolvedTileRequest,
    count_read: Option<RenderStyle>,
    pq: &ParsedQuery,
    first_has_colormap: bool,
    first_on_one_grid: bool,
    probe_unfilled: bool,
    failed_out: &mut Vec<String>,
    common_nodata: Option<&render_ops::CommonNodata>,
    headers: Option<&MosaicHeaders>,
    output_dtype: Option<SampleType>,
    style_bands: Option<DefaultBands>,
) -> Result<render_ops::MosaicStyledTile, TilerError> {
    let cf = pq.parse_color_formula()?;
    if let Some(read) = count_read {
        treq.style = read;
    }
    let opts = MosaicTileRenderOpts {
        common_nodata,
        headers,
        output_dtype,
        pixel_selection: pq.pixel_selection,
        nodata: pq.nodata,
        buffer: pq.buffer,
        unscale: pq.unscale,
        return_mask: pq.return_mask,
        bidx_empty: pq.bidx.is_empty(),
        has_expr: pq.expr_raw.is_some(),
        has_algorithm: pq.algorithm.is_some(),
        look: mosaic_look(pq, cf.as_ref()),
        quality_expr: pq.quality_expr.as_deref(),
        style_bands,
        count_algorithm: count_algorithm(pq)?,
    };
    render_ops::render_mosaic_scenes_styled_with_coverage(
        &engine.tiler,
        scenes,
        treq,
        &opts,
        first_has_colormap,
        first_on_one_grid,
        probe_unfilled,
        failed_out,
    )
    .await
}

#[cfg(test)]
mod tests;
