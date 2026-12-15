//! Thin HTTP adapter over [`cogzilla_tiler::mosaic::composite_ops`].

use crate::engine::TileEngine;
use crate::http::array_resolve::{ArrayAsked, array_asked, geotiff_stage_options};
use crate::http::band_request::{
    BboxDimsQuery, apply_unscale_cogs, resolve_bbox_query_dims_with_ortho, to_style_inputs,
};
use crate::http::format::{
    ScientificJxlKind, try_wrap_geotiff_fmt_with_nodata, wants_scientific_jxl,
};
use crate::http::mosaic_render::{mosaic_look, mosaic_render_format, prepare_mosaic_pq};
use crate::http::ogc::{build_style_for_output, resolve_geotiff_nodata};
use crate::http::query::ParsedQuery;
use crate::stats::PolygonMask;
use bytes::Bytes;
use cogzilla_tiler::OutputFormat;
use cogzilla_tiler::TilerError;
use cogzilla_tiler::mosaic::composite_ops::{self, MosaicBboxCompositeOpts, MosaicStatsOpts};

pub(super) struct MosaicCompositeTarget<'a> {
    pub(super) bbox: [f64; 4],
    pub(super) dst_crs: &'a cogzilla_tiler::CrsModel,
    pub(super) out_w: u32,
    pub(super) out_h: u32,
    pub(super) poly_mask: Option<&'a PolygonMask>,
    pub(super) fmt: OutputFormat,
    pub(super) ct: &'static str,
    pub(super) epsg: u16,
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
    } = *target;
    let eff_pq = prepare_mosaic_pq(pq)?;
    let (pq, cf) = (&eff_pq, eff_pq.parse_color_formula()?);
    let opts = MosaicBboxCompositeOpts {
        output_dtype,
        pixel_selection: pq.pixel_selection,
        nodata: pq.nodata,
        unscale: pq.unscale,
        return_mask: pq.return_mask,
        bidx_empty: pq.bidx.is_empty(),
        has_expr: pq.expr_raw.is_some(),
        has_algorithm: pq.algorithm.is_some(),
        has_custom_colormap: pq.custom_colormap_json.is_some(),
        colormap: pq.colormap,
        color_formula: cf.as_ref(),
        quality_expr: pq.quality_expr.as_deref(),
    };
    let look = mosaic_look(pq, cf.as_ref());
    let typed = matches!(array_asked(pq, None), Some(ArrayAsked::Typed(..)));
    let primary_nodata: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    let primary_jxl_kind: std::sync::OnceLock<Option<ScientificJxlKind>> =
        std::sync::OnceLock::new();
    let wrap_err: std::sync::Mutex<Option<TilerError>> = std::sync::Mutex::new(None);
    let out = composite_ops::render_mosaic_scenes_bbox_composite(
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
            let style = if pq.pixel_selection.by_last_band()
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
            wants_scientific_jxl(fmt, ct, pq, None, &style, st)?;
            Ok(style)
        },
        |cog, bands, st| {
            let _ = primary_nodata.set(resolve_geotiff_nodata(pq, Some(cog)));
            // Wide sample types were rejected when the style was built above.
            let _ = primary_jxl_kind.set(
                wants_scientific_jxl(fmt, ct, pq, Some(cog), bands, st)
                    .ok()
                    .flatten(),
            );
            if fmt == OutputFormat::NpyF64 {
                fmt
            } else {
                mosaic_render_format(fmt, ct, pq, Some(cog), bands, st)
            }
        },
        |bands, cogs| apply_unscale_cogs(bands, cogs, None),
        |cog, bands| look.custom_lut(cog, bands),
        |cog| look.resample_for(engine.tiler.as_ref(), cog, epsg),
        |sel, px, bands, lut| look.paint(pq.pixel_selection, sel, px, bands, lut),
        |data, f, staged| {
            let gt_opts = if staged {
                geotiff_stage_options(pq, f, ct, typed)
            } else {
                pq.geotiff_write_options()
            };
            let fallback_nodata;
            let nodata = match primary_nodata.get() {
                Some(nd) => nd.as_deref(),
                None => {
                    fallback_nodata = resolve_geotiff_nodata(pq, None);
                    fallback_nodata.as_deref()
                }
            };
            let jxl_kind = primary_jxl_kind.get().copied().flatten();
            match try_wrap_geotiff_fmt_with_nodata(
                data,
                ct,
                f,
                jxl_kind,
                out_w.clamp(1, 4096),
                out_h.clamp(1, 4096),
                bbox,
                epsg,
                pq.return_mask,
                nodata,
                gt_opts,
            ) {
                Ok(b) => b,
                Err(e) => {
                    if let Ok(mut slot) = wrap_err.lock()
                        && slot.is_none()
                    {
                        *slot = Some(e);
                    }
                    Bytes::new()
                }
            }
        },
    )
    .await?;
    if let Ok(mut slot) = wrap_err.lock()
        && let Some(e) = slot.take()
    {
        return Err(e);
    }
    Ok(out)
}

pub(super) async fn compute_mosaic_empty_polygon_stats(
    engine: &TileEngine,
    mosaic: &cogzilla_tiler::mosaic::catalog_ops::ResolvedMosaic,
    mask: &PolygonMask,
    pq: &ParsedQuery,
    stats_opts: &crate::stats::StatsOptions,
) -> Result<(serde_json::Value, Vec<String>), TilerError> {
    let (eff_pq, orig_expr_raw) = (prepare_mosaic_pq(pq)?, pq.expr_raw.as_deref());
    let pq = &eff_pq;
    let opts = MosaicStatsOpts {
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
    };
    let params = crate::http::mosaic_render::filter_params_from_pq(pq);
    composite_ops::compute_mosaic_empty_polygon_stats(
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
    let opts = MosaicStatsOpts {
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
    };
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
