//! Thin HTTP adapter over [`cogzilla_tiler::output::select`].

use crate::http::array_type;
use cogzilla_tiler::OutputFormat;
use cogzilla_tiler::RenderStyle;
use crate::http::query::ParsedQuery;
use crate::http::request_helpers::has_embedded_palette;
use cogzilla_tiler::output::select as core_format;

pub(super) use core_format::target_grid_cog;
pub(super) use core_format::{
    GEOTIFF_CONTENT_TYPE, ScientificJxlKind, StacAssetLike, data_band_count, default_band_count,
    may_be_f32_array, try_wrap_geotiff_fmt_with_nodata, widest_sample_type, wrap_geotiff_fmt,
};


fn output_inputs<'a>(
    pq: &'a ParsedQuery,
    source_cog: Option<&cogzilla_tiler::OpenedCog>,
    bands: &RenderStyle,
) -> core_format::OutputInputs<'a> {
    core_format::OutputInputs {
        unscale: pq.unscale,
        has_rescale: !pq.rescale.is_empty(),
        colormap_explicit: pq.colormap_explicit,
        has_custom_colormap: pq.custom_colormap_json.is_some(),
        has_color_formula: pq.color_formula.is_some(),
        is_shown: array_type::shown(pq),
        algorithm: pq.algorithm.as_deref(),
        has_expr_raw: pq.expr_raw.is_some(),
        resample: pq.resample,
        reproject: pq.reproject,
        return_mask: pq.return_mask,
        has_embedded_palette: source_cog.is_some_and(|c| has_embedded_palette(pq, c, bands)),
        accept_negotiated: pq.accept_negotiated,
    }
}

#[cfg(test)]
pub(super) fn wants_f32_geotiff(
    ct: &str,
    pq: &ParsedQuery,
    source_cog: Option<&cogzilla_tiler::OpenedCog>,
    bands: &RenderStyle,
    sample_type: cogzilla_tiler::SampleType,
) -> bool {
    let view = output_inputs(pq, source_cog, bands);
    core_format::wants_f32_geotiff(ct, &view, source_cog, bands, sample_type)
}

pub(super) fn geotiff_render_format(
    fmt: OutputFormat,
    ct: &str,
    pq: &ParsedQuery,
    source_cog: Option<&cogzilla_tiler::OpenedCog>,
    bands: &RenderStyle,
    sample_type: cogzilla_tiler::SampleType,
    allow_f64: bool,
) -> OutputFormat {
    let view = output_inputs(pq, source_cog, bands);
    core_format::geotiff_render_format(fmt, ct, &view, source_cog, bands, sample_type, allow_f64)
}

pub(super) fn wants_u16_png(
    fmt: OutputFormat,
    ct: &str,
    pq: &ParsedQuery,
    source_cog: Option<&cogzilla_tiler::OpenedCog>,
    bands: &RenderStyle,
    sample_type: cogzilla_tiler::SampleType,
) -> bool {
    let view = output_inputs(pq, source_cog, bands);
    core_format::wants_u16_png(fmt, ct, &view, bands, sample_type)
}

pub(super) fn render_output_format(
    fmt: OutputFormat,
    ct: &str,
    pq: &ParsedQuery,
    source_cog: Option<&cogzilla_tiler::OpenedCog>,
    bands: &RenderStyle,
    sample_type: cogzilla_tiler::SampleType,
    allow_f64: bool,
) -> OutputFormat {
    let view = output_inputs(pq, source_cog, bands);
    core_format::render_output_format(fmt, ct, &view, source_cog, bands, sample_type, allow_f64)
}

pub(super) fn wants_scientific_jxl(
    fmt: OutputFormat,
    ct: &str,
    pq: &ParsedQuery,
    source_cog: Option<&cogzilla_tiler::OpenedCog>,
    bands: &RenderStyle,
    sample_type: cogzilla_tiler::SampleType,
) -> Option<ScientificJxlKind> {
    let view = output_inputs(pq, source_cog, bands);
    core_format::wants_scientific_jxl(fmt, ct, &view, source_cog, bands, sample_type)
}

pub(super) fn validate_lossless_jxl_sample_type(
    fmt: OutputFormat,
    ct: &str,
    pq: &ParsedQuery,
    source_cog: Option<&cogzilla_tiler::OpenedCog>,
    bands: &RenderStyle,
    sample_type: cogzilla_tiler::SampleType,
) -> Result<(), cogzilla_tiler::TilerError> {
    let view = output_inputs(pq, source_cog, bands);
    core_format::validate_lossless_jxl_sample_type(fmt, ct, &view, source_cog, bands, sample_type)
}
