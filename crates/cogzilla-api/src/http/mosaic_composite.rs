//! Thin HTTP adapter over [`cogzilla_tiler::mosaic::composite_ops`].

use crate::engine::TileEngine;
use crate::http::array_resolve::{ArrayAsked, array_asked, geotiff_stage_options};
use crate::http::band_request::resolve_resample_for_tms;
use crate::http::band_request::{
    BboxDimsQuery, resolve_bbox_query_dims_with_ortho, to_style_inputs,
};
use crate::http::format::output_inputs;
use crate::http::mosaic_render::{
    count_algorithm, count_alpha_format, count_read_style, mosaic_look, mosaic_render_format,
    prepare_mosaic_pq,
};
use crate::http::ogc::{build_style_for_output, resolve_mosaic_nodata};
use crate::http::query::ParsedQuery;
use crate::stats::PolygonMask;
use bytes::Bytes;
use cogzilla_tiler::OutputFormat;
use cogzilla_tiler::TilerError;
use cogzilla_tiler::mosaic::composite_ops::{self, MosaicBboxCompositeOpts, MosaicStatsOpts};
use cogzilla_tiler::mosaic::count::CountAlgorithm;
use cogzilla_tiler::output::select::{self as core_format, ScientificJxlKind};

pub(super) struct MosaicCompositeTarget<'a> {
    pub(super) bbox: [f64; 4],
    pub(super) dst_crs: &'a cogzilla_tiler::CrsModel,
    pub(super) out_w: u32,
    pub(super) out_h: u32,
    pub(super) poly_mask: Option<&'a PolygonMask>,
    pub(super) fmt: OutputFormat,
    pub(super) ct: &'static str,
    pub(super) epsg: u16,
    /// The tile matrix set of a tile request, whose CRS `epsg` alone cannot name.
    pub(super) tms: Option<&'a str>,
}

pub(super) async fn render_mosaic_scenes_bbox_composite(
    engine: &TileEngine,
    scenes: &[Vec<String>],
    target: &MosaicCompositeTarget<'_>,
    pq: &ParsedQuery,
    output_dtype: Option<cogzilla_tiler::SampleType>,
) -> Result<(Bytes, Vec<String>, Vec<String>), TilerError> {
    let MosaicCompositeTarget {
        bbox,
        dst_crs,
        out_w,
        out_h,
        poly_mask,
        fmt,
        ct,
        epsg,
        tms,
    } = *target;
    let eff_pq = prepare_mosaic_pq(pq)?;
    let (pq, cf) = (&eff_pq, eff_pq.parse_color_formula()?);
    let common = cogzilla_tiler::mosaic::render_ops::CommonNodata::default();
    let look = mosaic_look(pq, cf.as_ref());
    let opts = MosaicBboxCompositeOpts {
        common_nodata: (ct == crate::http::format::GEOTIFF_CONTENT_TYPE && !pq.return_mask)
            .then_some(&common),
        output_dtype,
        pixel_selection: pq.pixel_selection,
        nodata: pq.nodata,
        unscale: pq.unscale,
        return_mask: pq.return_mask,
        bidx_empty: pq.bidx.is_empty(),
        has_expr: pq.expr_raw.is_some(),
        has_algorithm: pq.algorithm.is_some(),
        has_custom_colormap: look.has_custom_colormap(),
        colormap: pq.colormap,
        color_formula: cf.as_ref(),
        quality_expr: pq.quality_expr.as_deref(),
        count_algorithm: count_algorithm(pq)?,
    };
    let count_style = match &opts.count_algorithm {
        Some(CountAlgorithm::Style(style)) => Some(style),
        _ => None,
    };
    let typed = matches!(array_asked(pq, None), Some(ArrayAsked::Typed(..)));
    let primary_jxl_kind: std::sync::OnceLock<Option<ScientificJxlKind>> =
        std::sync::OnceLock::new();
    composite_ops::render_mosaic_scenes_bbox_composite(
        &engine.tiler,
        scenes,
        bbox,
        dst_crs,
        out_w,
        out_h,
        poly_mask,
        &opts,
        fmt,
        ct,
        |db, st| {
            let style = if count_style.is_some() {
                count_read_style(pq, db, st)?
            } else if pq.pixel_selection.by_last_band()
                || pq.pixel_selection == cogzilla_tiler::Selection::Count
            {
                cogzilla_tiler::style::resolve::build_selection_read_style(
                    &to_style_inputs(pq),
                    db,
                    st,
                    pq.pixel_selection,
                )?
            } else {
                build_style_for_output(pq, db, st, fmt, ct)?
            };
            let shown = count_style.unwrap_or(&style);
            core_format::wants_scientific_jxl(
                fmt,
                ct,
                &output_inputs(pq, None, shown),
                None,
                shown,
                st,
            )?;
            Ok(style)
        },
        |cog, bands, st| {
            // Wide sample types were rejected when the style was built above.
            let _ = primary_jxl_kind.set(
                core_format::wants_scientific_jxl(
                    fmt,
                    ct,
                    &output_inputs(pq, Some(cog), bands),
                    Some(cog),
                    bands,
                    st,
                )
                .ok()
                .flatten(),
            );
            if fmt == OutputFormat::NpyF64 {
                fmt
            } else {
                let fmt = mosaic_render_format(fmt, ct, pq, Some(cog), bands, st);
                count_alpha_format(pq, fmt, ct)
            }
        },
        |cog, bands| look.custom_lut(cog, bands),
        |cog| match tms {
            Some(tms) => resolve_resample_for_tms(Some(engine), pq, Some(cog), tms),
            None => look.resample_for(engine.tiler.as_ref(), cog, epsg),
        },
        |sel, px, bands, lut| match count_style {
            Some(style) => look.paint_styled(sel, px, style, lut),
            None => look.paint(pq.pixel_selection, sel, px, bands, lut),
        },
        |data, f, staged| {
            let gt_opts = if staged {
                geotiff_stage_options(pq, f, ct, typed)
            } else {
                pq.geotiff_write_options()
            };
            let nodata = resolve_mosaic_nodata(pq, &common);
            let jxl_kind = primary_jxl_kind.get().copied().flatten();
            crate::http::array_resolve::finalize_route_output(
                data,
                ct,
                f,
                jxl_kind,
                false,
                out_w.clamp(1, 4096),
                out_h.clamp(1, 4096),
                bbox,
                epsg,
                pq.jpeg_quality,
                pq.return_mask,
                nodata.as_deref(),
                gt_opts,
            )
            .map(|(b, _)| b)
        },
    )
    .await
}

/// `(width, height)` of a mosaic `/bbox` or `/feature` window: the `/cog` rule, on the
/// resolution of the first of its `scenes` under `wgs_bbox`. The window's own aspect is used
/// only when there is none.
pub(super) async fn mosaic_window_sizer<'a>(
    engine: &'a TileEngine,
    scenes: &[Vec<String>],
    pq: &'a ParsedQuery,
    explicit_dims: Option<(u32, u32)>,
    wgs_bbox: [f64; 4],
) -> Result<impl FnOnce(&cogzilla_tiler::CrsModel, [f64; 4]) -> (u32, u32) + use<'a>, TilerError> {
    let fixed = explicit_dims.or_else(|| {
        pq.width
            .zip(pq.height)
            .map(|(w, h)| (w.clamp(1, 4096), h.clamp(1, 4096)))
    });
    let ortho = pq.ortho_options();
    let reference = match fixed {
        Some(_) => None,
        None => {
            cogzilla_tiler::mosaic::catalog_ops::mosaic_sizing_cog(
                &engine.tiler,
                scenes,
                wgs_bbox,
                &ortho,
            )
            .await?
        }
    };
    Ok(mosaic_window_sizer_with_cog(
        engine, reference, pq, fixed, wgs_bbox, ortho,
    ))
}

pub(super) fn mosaic_window_sizer_with_cog<'a>(
    engine: &'a TileEngine,
    reference: Option<std::sync::Arc<cogzilla_tiler::OpenedCog>>,
    pq: &'a ParsedQuery,
    fixed: Option<(u32, u32)>,
    wgs_bbox: [f64; 4],
    ortho: cogzilla_tiler::OrthoOptions,
) -> impl FnOnce(&cogzilla_tiler::CrsModel, [f64; 4]) -> (u32, u32) + use<'a> {
    move |dst_crs: &cogzilla_tiler::CrsModel, dst_bbox| {
        if let Some(dims) = fixed {
            return dims;
        }
        let max_dim = crate::http::ogc::effective_bbox_max_size(pq);
        match reference {
            Some(cog) => resolve_bbox_query_dims_with_ortho(
                engine,
                &cog,
                &BboxDimsQuery {
                    dst_crs,
                    wgs_bbox,
                    dst_bbox,
                    max_dim,
                    q_w: pq.width,
                    q_h: pq.height,
                    ortho: &ortho,
                },
            ),
            None => {
                cogzilla_tiler::plan::dims::bbox_aspect_dims(dst_bbox, max_dim, pq.width, pq.height)
            }
        }
    }
}

fn mosaic_stats_opts<'a>(
    pq: &'a ParsedQuery,
    orig_expr_raw: Option<&'a str>,
) -> MosaicStatsOpts<'a> {
    MosaicStatsOpts {
        pixel_selection: pq.pixel_selection,
        nodata: pq.nodata,
        unscale: pq.unscale,
        resample: pq.resample,
        max_size: pq.max_size.to_raw(),
        width: pq.width,
        height: pq.height,
        bidx: &pq.bidx,
        assets: &pq.assets,
        expr_raw: pq.expr_raw.as_deref(),
        orig_expr_raw,
        quality_expr: pq.quality_expr.as_deref(),
    }
}

pub(super) async fn compute_mosaic_empty_polygon_stats(
    engine: &TileEngine,
    mosaic: &cogzilla_tiler::mosaic::catalog_ops::ResolvedMosaic,
    mask: &PolygonMask,
    pq: &ParsedQuery,
    stats_opts: &crate::stats::StatsOptions,
) -> Result<(serde_json::Value, Vec<String>, Vec<String>), TilerError> {
    let (eff_pq, orig_expr_raw) = (prepare_mosaic_pq(pq)?, pq.expr_raw.as_deref());
    let pq = &eff_pq;
    let opts = mosaic_stats_opts(pq, orig_expr_raw);
    let params = crate::http::mosaic_render::filter_params_from_pq(pq);
    composite_ops::compute_mosaic_empty_polygon_stats_with_failures(
        &engine.tiler,
        mosaic,
        &params,
        mask,
        &opts,
        stats_opts,
        |db, st| {
            build_style_for_output(pq, db, st, OutputFormat::RawF32, "application/octet-stream")
        },
    )
    .await
}

pub(super) async fn compute_mosaic_scenes_statistics_with_fold(
    engine: &TileEngine,
    scenes: &[Vec<String>],
    wgs_bbox: [f64; 4],
    poly_mask: Option<&PolygonMask>,
    pq: &ParsedQuery,
    stats_opts: &crate::stats::StatsOptions,
) -> Result<(serde_json::Value, Vec<String>, Vec<String>), TilerError> {
    let (eff_pq, orig_expr_raw) = (prepare_mosaic_pq(pq)?, pq.expr_raw.as_deref());
    let pq = &eff_pq;
    let opts = mosaic_stats_opts(pq, orig_expr_raw);
    let dst = poly_mask.and(stats_opts.dst_crs.as_ref());
    composite_ops::compute_mosaic_scenes_statistics_with_fold(
        &engine.tiler,
        scenes,
        wgs_bbox,
        poly_mask,
        &opts,
        stats_opts,
        |db, st| {
            build_style_for_output(pq, db, st, OutputFormat::RawF32, "application/octet-stream")
        },
        |cog, eff_bbox, cap| {
            resolve_bbox_query_dims_with_ortho(
                engine,
                cog,
                &BboxDimsQuery {
                    dst_crs: dst.unwrap_or(&cogzilla_tiler::CrsModel::WGS84),
                    wgs_bbox: if dst.is_some_and(|c| !c.is_wgs84_degrees()) {
                        wgs_bbox
                    } else {
                        eff_bbox
                    },
                    dst_bbox: eff_bbox,
                    max_dim: cap,
                    q_w: pq.width,
                    q_h: pq.height,
                    ortho: &cogzilla_tiler::ortho::OrthoOptions::default(),
                },
            )
        },
    )
    .await
}
