//! Thin HTTP adapter over [`cogzilla_tiler::style::resolve`] and [`cogzilla_tiler::plan::dims`].

use cogzilla_tiler::deps::kernel::ResampleMode;
use cogzilla_tiler::RenderStyle;
use crate::engine::{BandRequest, EngineError, TileEngine};
use crate::http::query::ParsedQuery;
#[cfg(test)]
use crate::http::query::RescaleSpec;
use cogzilla_tiler::plan::dims as core_dims;
use cogzilla_tiler::style::resolve as core_style;

#[cfg(test)]
pub(super) use cogzilla_tiler::array_type::default_rescale_for_dtype;
pub(super) use core_dims::{apply_unscale_cogs, aspect_preserving_dims};


pub(super) fn to_style_inputs(pq: &ParsedQuery) -> core_style::StyleInputs<'_> {
    core_style::StyleInputs {
        bidx: &pq.bidx,
        expr_raw: pq.expr_raw.as_deref(),
        expr_op_budget: pq.expr_op_budget,
        algorithm: pq.algorithm.as_deref(),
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
        has_custom_colormap: pq.custom_colormap_json.is_some(),
        rescale_vals: pq.numeric_rescale_pairs().map_err(std::borrow::Cow::Borrowed),
        has_any_rescale: !pq.rescale.is_empty(),
        dem_params: cogzilla_tiler::algorithms::DemParams {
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
        },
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
    pub(super) dst_crs: &'a cogzilla_tiler::deps::proj::CrsModel,
    pub(super) wgs_bbox: [f64; 4],
    pub(super) dst_bbox: [f64; 4],
    pub(super) max_dim: u32,
    pub(super) q_w: Option<u32>,
    pub(super) q_h: Option<u32>,
    pub(super) ortho: &'a cogzilla_tiler::ortho::OrthoOptions,
}

pub(super) fn resolve_bbox_query_dims_with_ortho(
    engine: &TileEngine,
    cog: &cogzilla_tiler::deps::io::OpenedCog,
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
    read: Option<cogzilla_tiler::deps::raster::SampleType>,
) -> Result<Option<ParsedQuery>, EngineError> {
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
    default_bands: u16,
    sample_type: cogzilla_tiler::deps::raster::SampleType,
) -> Result<RenderStyle, EngineError> {
    let inputs = to_style_inputs(pq);
    core_style::build_render_style(&inputs, default_bands, sample_type)
}

pub(super) fn build_band_request_from_style(
    style: &RenderStyle,
) -> Result<BandRequest, EngineError> {
    core_style::render_style_to_band_request(style)
}

pub(super) fn resolve_resample(
    engine: Option<&TileEngine>,
    pq: &ParsedQuery,
    source_cog: Option<&cogzilla_tiler::deps::io::OpenedCog>,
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

pub(crate) fn to_auto_channel_query(pq: &ParsedQuery) -> cogzilla_tiler::auto_rescale::AutoChannelQuery {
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
mod tests {
    use super::*;
    use crate::http::query::parse_query;
    use cogzilla_tiler::deps::kernel::ColormapName;
    use cogzilla_tiler::deps::raster::SampleType;

    #[test]
    fn to_style_inputs_maps_query_fields_and_explicit_resampling() {
        let pq_default = parse_query(Some("bidx=1&colormap_name=viridis&rescale=0,100&unscale=true"));
        let inputs = to_style_inputs(&pq_default);
        assert_eq!(inputs.bidx, &[1]);
        assert_eq!(inputs.colormap, ColormapName::Viridis);
        assert!(inputs.colormap_explicit);
        assert!(inputs.colormap_name_set);
        assert!(inputs.unscale);
        assert!(inputs.has_any_rescale);
        assert!(!inputs.has_explicit_resampling);
        assert_eq!(inputs.rescale_vals.unwrap().as_slice(), &[(0.0, 100.0)]);

        let pq_resamp = parse_query(Some("resampling=bilinear&algorithm=hillshade&azimuth=270&altitude=30"));
        let inputs_r = to_style_inputs(&pq_resamp);
        assert!(inputs_r.has_explicit_resampling);
        assert_eq!(inputs_r.resample, ResampleMode::Bilinear);
        assert_eq!(inputs_r.algorithm, Some("hillshade"));
        assert!((inputs_r.dem_params.azimuth - 270.0).abs() < 1e-6);
        assert!((inputs_r.dem_params.altitude.unwrap() - 30.0).abs() < 1e-6);

        let pq_reproj = parse_query(Some("reproject=cubic"));
        assert!(to_style_inputs(&pq_reproj).has_explicit_resampling);
    }

    #[test]
    fn build_render_style_and_band_request_cover_single_rgb_expr_and_errors() {
        // Default 1-band -> SingleBand.
        let pq_empty = parse_query(None);
        let style1 = build_render_style(&pq_empty, 1, SampleType::Uint8).unwrap();
        assert!(matches!(style1, RenderStyle::SingleBand { band_1based: 1, .. }));
        let req1 = build_band_request_from_style(&style1).unwrap();
        assert!(matches!(req1, BandRequest::Single { band_1based: 1, .. }));

        // Default 3-band -> Rgb.
        let style3 = build_render_style(&pq_empty, 3, SampleType::Uint8).unwrap();
        assert!(matches!(style3, RenderStyle::Rgb { bands_1based: [1, 2, 3], .. }));
        let req3 = build_band_request_from_style(&style3).unwrap();
        assert!(matches!(req3, BandRequest::Rgb { bands_1based: [1, 2, 3], .. }));

        // Explicit reversed RGB bidx.
        let pq_rgb = parse_query(Some("bidx=3,2,1"));
        let style_rgb = build_render_style(&pq_rgb, 4, SampleType::Uint16).unwrap();
        assert!(matches!(style_rgb, RenderStyle::Rgb { bands_1based: [3, 2, 1], .. }));

        // Band math expression.
        let pq_expr = parse_query(Some("expression=(b4-b3)/(b4+b3)&rescale=-1,1&colormap_name=rdylgn"));
        let style_expr = build_render_style(&pq_expr, 4, SampleType::Uint16).unwrap();
        let req_expr = build_band_request_from_style(&style_expr).unwrap();
        assert!(matches!(req_expr, BandRequest::CustomExpr { .. }));

        // Hillshade DEM algorithm.
        let pq_hillshade = parse_query(Some("algorithm=hillshade"));
        let style_hs = build_render_style(&pq_hillshade, 1, SampleType::Float32).unwrap();
        let req_hs = build_band_request_from_style(&style_hs).unwrap();
        assert!(matches!(req_hs, BandRequest::Dem { .. }));

        // Invalid expression (unbalanced parenthesis) -> BadRequest.
        let pq_bad_expr = parse_query(Some("expression=(b1*b2"));
        assert!(matches!(
            build_render_style(&pq_bad_expr, 2, SampleType::Float32),
            Err(EngineError::BadRequest(_))
        ));

        // Invalid complex_mode -> BadRequest.
        let pq_bad_complex = parse_query(Some("complex_mode=invalid_mode"));
        assert!(matches!(
            build_render_style(&pq_bad_complex, 1, SampleType::CFloat32),
            Err(EngineError::BadRequest(_))
        ));
    }

    #[test]
    fn algorithm_over_expression_returns_none_without_both_and_composes_when_applicable() {
        let pq_expr_only = parse_query(Some("expression=b1+b2"));
        assert!(algorithm_over_expression(&pq_expr_only, Some(SampleType::Float32)).unwrap().is_none());

        let pq_algo_only = parse_query(Some("algorithm=hillshade"));
        assert!(algorithm_over_expression(&pq_algo_only, Some(SampleType::Float32)).unwrap().is_none());

        // Cast over expression composes into a single expression.
        let pq_cast = parse_query(Some("expression=b1+b2&algorithm=cast&cast_dtype=uint8"));
        if let Some(composed) = algorithm_over_expression(&pq_cast, Some(SampleType::Float32)).unwrap() {
            assert!(composed.algorithm.is_none());
            assert!(composed.expr_raw.is_some());
        }
    }

    #[test]
    fn resolve_resample_and_to_auto_channel_query_preserve_settings() {
        let pq_bi = parse_query(Some("resampling=bilinear"));
        assert_eq!(resolve_resample(None, &pq_bi, None, 3857), ResampleMode::Bilinear);

        let pq_cubic = parse_query(Some("resampling=cubic"));
        assert_eq!(resolve_resample(None, &pq_cubic, None, 4326), ResampleMode::Cubic);

        let pq_full = parse_query(Some(
            "algorithm=hillshade&algorithm_params=%7B%22threshold%22%3A0.5%7D&expression=b1*2&bidx=1,2&unscale=true&nodata=-9999",
        ));
        let auto_q = to_auto_channel_query(&pq_full);
        assert_eq!(auto_q.algorithm.as_deref(), Some("hillshade"));
        assert_eq!(auto_q.expr_raw.as_deref(), Some("b1*2"));
        assert_eq!(auto_q.bidx, vec![1, 2]);
        assert!(auto_q.unscale);
        assert_eq!(auto_q.nodata, Some(-9999.0));
        assert!((auto_q.threshold - 0.5).abs() < 1e-6);
    }

    #[test]
    fn default_rescale_for_dtype_covers_integer_and_float_types() {
        assert_eq!(default_rescale_for_dtype(SampleType::Uint8, true), (0.0, 255.0));
        assert_eq!(default_rescale_for_dtype(SampleType::Uint16, true), (0.0, 65535.0));
        assert_eq!(default_rescale_for_dtype(SampleType::Int16, true), (-32768.0, 32767.0));
        assert_eq!(default_rescale_for_dtype(SampleType::Float32, true), (0.0, 1000.0));
        assert_eq!(default_rescale_for_dtype(SampleType::Float32, false), (0.0, 1.0));
        assert_eq!(default_rescale_for_dtype(SampleType::Int8, true), (-128.0, 127.0));
        assert_eq!(default_rescale_for_dtype(SampleType::Float64, false), (0.0, 1.0));
    }

    #[test]
    fn to_style_inputs_forwards_resample_alias_custom_colormap_dem_and_speckle_fields() {
        let pq_alias = parse_query(Some("resample=nearest"));
        let inputs_alias = to_style_inputs(&pq_alias);
        assert!(inputs_alias.has_explicit_resampling);
        assert_eq!(inputs_alias.resample, ResampleMode::Nearest);

        let pq_rich = parse_query(Some(
            "colormap=%7B%220%22%3A%5B0%2C0%2C0%2C255%5D%7D&z_factor=2.5&multidirectional=true&cast_shadows=true&algorithm_params=%7B%22window%22%3A5%2C%22looks%22%3A4%2C%22to_db%22%3Atrue%2C%22dtype%22%3A%22uint16%22%7D&complex_mode=phase",
        ));
        let inputs = to_style_inputs(&pq_rich);
        assert!(inputs.has_custom_colormap);
        assert!((inputs.dem_params.z_factor - 2.5).abs() < 1e-6);
        assert!(inputs.dem_params.multidirectional);
        assert!(inputs.dem_params.cast_shadows);
        assert_eq!(inputs.speckle_window, 5);
        assert!((inputs.speckle_looks - 4.0).abs() < 1e-6);
        assert!(inputs.speckle_to_db);
        assert_eq!(inputs.cast_dtype, Some("uint16"));
        assert!(inputs.complex_mode_error.is_none());

        // Percentile rescale keeps has_any_rescale=true while numeric_rescale_pairs returns Err.
        let pq_pct = parse_query(Some("rescale=p2,p98"));
        let inputs_pct = to_style_inputs(&pq_pct);
        assert!(inputs_pct.has_any_rescale);
        assert!(inputs_pct.rescale_vals.is_err());
    }

    #[test]
    fn build_render_style_and_band_request_cover_multiband_multiexpr_and_defaults() {
        // Explicit 2-band and 4-band bidx -> MultiBand -> BandRequest::Multi.
        let pq_2 = parse_query(Some("bidx=1,2"));
        let style_2 = build_render_style(&pq_2, 4, SampleType::Uint16).unwrap();
        assert!(matches!(style_2, RenderStyle::MultiBand { ref bands_1based, .. } if bands_1based == &[1, 2]));
        let req_2 = build_band_request_from_style(&style_2).unwrap();
        assert!(matches!(req_2, BandRequest::MultiBand { ref bands_1based } if bands_1based == &[1, 2]));

        let pq_4 = parse_query(Some("bidx=4,3,2,1"));
        let style_4 = build_render_style(&pq_4, 4, SampleType::Float32).unwrap();
        assert!(matches!(style_4, RenderStyle::MultiBand { ref bands_1based, .. } if bands_1based == &[4, 3, 2, 1]));

        // Multi-expression -> ExprMulti.
        let pq_mexpr = parse_query(Some("expression=b1+b2;b1-b2"));
        let style_mexpr = build_render_style(&pq_mexpr, 2, SampleType::Float32).unwrap();
        assert!(matches!(style_mexpr, RenderStyle::ExprMulti { .. }));
        let req_mexpr = build_band_request_from_style(&style_mexpr).unwrap();
        assert!(matches!(req_mexpr, BandRequest::CustomExprMulti { .. }));

        // Explicit single band on a multi-band dataset -> SingleBand { band_1based: 2 }.
        let pq_b2 = parse_query(Some("bidx=2"));
        let style_b2 = build_render_style(&pq_b2, 4, SampleType::Uint8).unwrap();
        assert!(matches!(style_b2, RenderStyle::SingleBand { band_1based: 2, .. }));

        // Default 4-band dataset without bidx selects RGB [1, 2, 3].
        let pq_empty = parse_query(None);
        let style_4def = build_render_style(&pq_empty, 4, SampleType::Uint8).unwrap();
        assert!(matches!(style_4def, RenderStyle::Rgb { bands_1based: [1, 2, 3], .. }));
    }

    #[test]
    fn algorithm_over_expression_preserves_explicit_rescale_and_populates_default() {
        // Without explicit rescale: populates default rescale from composed algorithm.
        let pq_auto = parse_query(Some("expression=b1+b2&algorithm=cast&cast_dtype=uint8"));
        let composed_auto = algorithm_over_expression(&pq_auto, Some(SampleType::Float32))
            .unwrap()
            .expect("cast over expression should compose");
        assert!(composed_auto.algorithm.is_none());
        assert!(composed_auto.expr_raw.is_some());
        assert_eq!(composed_auto.rescale, vec![RescaleSpec::Numeric(0.0, 255.0)]);

        // With explicit rescale: preserves caller's rescale unchanged.
        let pq_explicit = parse_query(Some("expression=b1+b2&algorithm=cast&cast_dtype=uint8&rescale=10,200"));
        let composed_explicit = algorithm_over_expression(&pq_explicit, Some(SampleType::Float32))
            .unwrap()
            .expect("cast over expression should compose");
        assert_eq!(composed_explicit.rescale, vec![RescaleSpec::Numeric(10.0, 200.0)]);
    }

    #[test]
    fn aspect_preserving_dims_handles_landscape_portrait_degenerate_and_clamping() {
        assert_eq!(aspect_preserving_dims([0.0, 0.0, 200.0, 100.0], 512), (512, 256));
        assert_eq!(aspect_preserving_dims([0.0, 0.0, 100.0, 200.0], 512), (256, 512));
        assert_eq!(aspect_preserving_dims([0.0, 0.0, 10.0, 10.0], 256), (256, 256));
        // Degenerate zero-area bbox falls back to square.
        assert_eq!(aspect_preserving_dims([5.0, 5.0, 5.0, 10.0], 128), (128, 128));
        // Clamping to 1..=4096.
        assert_eq!(aspect_preserving_dims([0.0, 0.0, 10.0, 10.0], 0), (1, 1));
        assert_eq!(aspect_preserving_dims([0.0, 0.0, 10.0, 10.0], 9999), (4096, 4096));
    }

    #[test]
    fn resolve_resample_defaults_to_nearest_and_to_auto_channel_query_defaults_cleanly() {
        let pq_empty = parse_query(None);
        assert_eq!(resolve_resample(None, &pq_empty, None, 3857), ResampleMode::Nearest);

        let auto_empty = to_auto_channel_query(&pq_empty);
        assert!(auto_empty.algorithm.is_none());
        assert!(auto_empty.expr_raw.is_none());
        assert!(auto_empty.bidx.is_empty());
        assert!(auto_empty.cast_dtype.is_none());
        assert!(!auto_empty.unscale);
        assert!(auto_empty.nodata.is_none());
        assert!(auto_empty.band_math_type.is_none());
    }
}
