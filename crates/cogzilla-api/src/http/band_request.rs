//! Thin HTTP adapter over [`cogzilla_tiler::style::resolve`] and [`cogzilla_tiler::plan::dims`].

use crate::engine::TileEngine;
use crate::http::query::ParsedQuery;
#[cfg(test)]
use crate::http::query::RescaleSpec;
use cogzilla_tiler::RenderStyle;
use cogzilla_tiler::ResampleMode;
use cogzilla_tiler::TilerError;
use cogzilla_tiler::output::select::DefaultBands;
use cogzilla_tiler::plan::dims as core_dims;
use cogzilla_tiler::style::resolve as core_style;

#[cfg(test)]
pub(super) use cogzilla_tiler::array_type::default_rescale_for_dtype;
pub(super) use core_dims::apply_unscale_cogs;
#[cfg(test)]
pub(super) use core_dims::aspect_preserving_dims;

pub(super) fn dem_params(pq: &ParsedQuery) -> cogzilla_tiler::DemParams {
    cogzilla_tiler::algorithms::DemParams {
        azimuth: pq.azimuth,
        azimuth_param: pq.azimuth_param,
        altitude: pq.altitude,
        z_factor: pq.z_factor,
        blend_intensity: pq.blend_intensity,
        multidirectional: pq.multidirectional,
        cast_shadows: pq.cast_shadows,
        ambient_svf: pq.ambient_svf,
        shadow_radius: pq.shadow_radius,
        penumbra_deg: pq.penumbra_deg,
        curvature_kind: pq.curvature_kind,
        dem_normalize: pq.dem_normalize,
        radius: pq.radius,
        tpi_radius_m: pq.tpi_radius_m,
        directions: pq.directions,
        openness_kind: pq.openness_kind,
        minz_opt: pq.minz_opt,
        maxz_opt: pq.maxz_opt,
        contour_increment: pq.contour_increment,
        contour_thickness: pq.contour_thickness,
        contour_minz: pq.contour_minz,
        contour_maxz: pq.contour_maxz,
        nodata_height: pq.nodata_height,
        terrain_rgb: pq.terrain_rgb,
    }
}

pub(super) fn to_style_inputs(pq: &ParsedQuery) -> core_style::StyleInputs<'_> {
    core_style::StyleInputs {
        bidx: &pq.bidx,
        expr_raw: pq.expr_raw.as_deref(),
        expr_op_budget: pq.expr_op_budget,
        algorithm: if pq.registered_algorithm.is_some() {
            None
        } else {
            pq.algorithm.as_deref()
        },
        algorithm_params: pq.algorithm_params.as_ref(),
        cast_dtype: pq.cast_dtype.as_deref(),
        threshold: pq.threshold,
        unscale: pq.unscale,
        band_math_type: pq.band_math_type,
        complex_mode: pq.complex_mode,
        complex_mode_error: pq.complex_mode_error.as_deref(),
        colormap: pq.colormap,
        colormap_explicit: pq.colormap_explicit,
        colormap_name_set: pq.colormap_name_set,
        has_custom_colormap: pq.custom_colormap_json.is_some() || pq.registered_colormap.is_some(),
        rescale_vals: pq
            .numeric_rescale_pairs()
            .map_err(std::borrow::Cow::Borrowed),
        has_any_rescale: !pq.rescale.is_empty(),
        dem_params: dem_params(pq),
        speckle_window: pq.speckle_window,
        speckle_looks: pq.speckle_looks,
        speckle_to_db: pq.speckle_to_db,
        resample: pq.resample,
        has_explicit_resampling: pq
            .keys
            .iter()
            .any(|k| k == "resample" || k == "resampling" || k == "reproject"),
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct BboxDimsQuery<'a> {
    pub(super) dst_crs: &'a cogzilla_tiler::CrsModel,
    pub(super) wgs_bbox: [f64; 4],
    pub(super) dst_bbox: [f64; 4],
    pub(super) max_dim: u32,
    pub(super) q_w: Option<u32>,
    pub(super) q_h: Option<u32>,
    pub(super) ortho: &'a cogzilla_tiler::ortho::OrthoOptions,
}

pub(super) fn resolve_bbox_query_dims_with_ortho(
    engine: &TileEngine,
    cog: &cogzilla_tiler::OpenedCog,
    query: &BboxDimsQuery<'_>,
) -> (u32, u32) {
    core_dims::resolve_bbox_query_dims_with_ortho(
        &engine.tiler,
        cog,
        query.dst_crs,
        query.wgs_bbox,
        query.dst_bbox,
        query.max_dim,
        query.q_w,
        query.q_h,
        query.ortho,
    )
}

#[cfg(test)]
pub(super) fn algorithm_over_expression(
    pq: &ParsedQuery,
    read: Option<cogzilla_tiler::SampleType>,
) -> Result<Option<ParsedQuery>, TilerError> {
    let Some(c) = core_style::compose_algorithm_over_expression(
        pq.algorithm.as_deref(),
        pq.expr_raw.as_deref(),
        pq.band_math_type,
        pq.unscale,
        pq.cast_dtype.as_deref(),
        pq.threshold,
        read,
    )?
    else {
        return Ok(None);
    };
    let mut composed = pq.clone();
    composed.expr_raw = Some(c.expr_raw);
    composed.expr_op_budget = c.expr_op_budget;
    composed.algorithm = None;
    if composed.rescale.is_empty()
        && let Some(range) = c.default_rescale
    {
        composed.rescale = vec![RescaleSpec::Numeric(range.0, range.1)];
    }
    Ok(Some(composed))
}

pub(super) fn build_render_style(
    pq: &ParsedQuery,
    default_bands: impl Into<DefaultBands>,
    sample_type: cogzilla_tiler::SampleType,
) -> Result<RenderStyle, TilerError> {
    let inputs = to_style_inputs(pq);
    core_style::build_render_style(&inputs, default_bands, sample_type)
}

pub(super) fn resolve_resample(
    engine: Option<&TileEngine>,
    pq: &ParsedQuery,
    source_cog: Option<&cogzilla_tiler::OpenedCog>,
    target_epsg: u16,
) -> ResampleMode {
    core_dims::resolve_resample(
        engine.map(|e| e.tiler.as_ref()),
        pq.resample,
        pq.reproject,
        source_cog,
        target_epsg,
    )
}

pub(super) fn resolve_resample_for_tms(
    engine: Option<&TileEngine>,
    pq: &ParsedQuery,
    source_cog: Option<&cogzilla_tiler::OpenedCog>,
    tms_id: &str,
) -> ResampleMode {
    core_dims::resolve_resample_for_tms(
        engine.map(|e| e.tiler.as_ref()),
        pq.resample,
        pq.reproject,
        source_cog,
        tms_id,
    )
}

pub(crate) fn to_auto_channel_query(
    pq: &ParsedQuery,
) -> cogzilla_tiler::auto_rescale::AutoChannelQuery {
    cogzilla_tiler::auto_rescale::AutoChannelQuery {
        algorithm: pq.algorithm.clone(),
        expr_raw: pq.expr_raw.clone(),
        expr_op_budget: pq.expr_op_budget,
        bidx: pq.bidx.clone(),
        cast_dtype: pq.cast_dtype.clone(),
        threshold: pq.threshold,
        unscale: pq.unscale,
        nodata: pq.nodata,
        band_math_type: pq.band_math_type,
    }
}

#[cfg(test)]
mod tests;
