//! Thin HTTP adapter over [`cogzilla_tiler::mosaic::composite_ops`].

use bytes::Bytes;
use cogzilla_tiler::deps::kernel::OutputFormat;
use crate::engine::{EngineError, TileEngine};
use crate::http::array_resolve::{ArrayAsked, array_asked, geotiff_stage_options};
use crate::http::band_request::{apply_unscale_cogs, resolve_bbox_query_dims_with_ortho, resolve_resample};
use crate::http::format::{render_output_format, wrap_geotiff_fmt};
use crate::http::mosaic_render::{paint_selected, prepare_mosaic_pq};
use crate::http::ogc::build_style_for_output;
use crate::http::query::ParsedQuery;
use crate::http::request_helpers::resolve_custom_lut;
use crate::stats::PolygonMask;
use cogzilla_tiler::mosaic::composite_ops::{self, MosaicBboxCompositeOpts, MosaicStatsOpts};


#[allow(clippy::too_many_arguments)]
pub(super) async fn render_mosaic_scenes_bbox_composite(
    engine: &TileEngine, scenes: &[Vec<String>], bbox: [f64; 4], dst_crs: &cogzilla_tiler::deps::proj::CrsModel,
    out_w: u32, out_h: u32, poly_mask: Option<&PolygonMask>, pq: &ParsedQuery,
    fmt: OutputFormat, ct: &'static str, epsg: u16,
) -> Result<(Bytes, Vec<String>), EngineError> {
    let eff_pq = prepare_mosaic_pq(pq)?;
    let (pq, cf) = (&eff_pq, eff_pq.parse_color_formula()?);
    let opts = MosaicBboxCompositeOpts {
        pixel_selection: pq.pixel_selection, nodata: pq.nodata, unscale: pq.unscale,
        return_mask: pq.return_mask, bidx_empty: pq.bidx.is_empty(), has_expr: pq.expr_raw.is_some(),
        has_algorithm: pq.algorithm.is_some(), has_custom_colormap: pq.custom_colormap_json.is_some(),
        colormap: pq.colormap, color_formula: cf.as_ref(), quality_expr: pq.quality_expr.as_deref(),
    };
    let typed = matches!(array_asked(pq, None), Some(ArrayAsked::Typed(..)));
    composite_ops::render_mosaic_scenes_bbox_composite(
        &engine.tiler, scenes, bbox, dst_crs, out_w, out_h, poly_mask, &opts, fmt, ct,
        |db, st| build_style_for_output(pq, db, st, fmt, ct),
        |cog, bands, st| render_output_format(fmt, ct, pq, Some(cog), bands, st, false),
        |bands, cogs| apply_unscale_cogs(bands, cogs, None),
        |cog, bands| resolve_custom_lut(pq, cog, bands),
        |cog| resolve_resample(Some(engine), pq, Some(cog), epsg),
        |sel, px, bands, lut| paint_selected(sel, px, bands, pq, lut),
        |data, f, staged| {
            let gt_opts = if staged { geotiff_stage_options(pq, f, ct, typed) } else { pq.geotiff_write_options() };
            wrap_geotiff_fmt(data, ct, f, out_w.clamp(1, 4096), out_h.clamp(1, 4096), bbox, epsg, pq.return_mask, gt_opts)
        },
    ).await
}

pub(super) async fn compute_mosaic_scenes_statistics_with_fold(
    engine: &TileEngine, scenes: &[Vec<String>], wgs_bbox: [f64; 4], poly_mask: Option<&PolygonMask>,
    pq: &ParsedQuery, stats_opts: &crate::stats::StatsOptions,
) -> Result<(serde_json::Value, Vec<String>), EngineError> {
    let (eff_pq, orig_expr_raw) = (prepare_mosaic_pq(pq)?, pq.expr_raw.as_deref());
    let pq = &eff_pq;
    let opts = MosaicStatsOpts {
        pixel_selection: pq.pixel_selection, nodata: pq.nodata, unscale: pq.unscale,
        resample: pq.resample, max_size: pq.max_size, width: pq.width, height: pq.height,
        bidx: &pq.bidx, assets: &pq.assets, expr_raw: pq.expr_raw.as_deref(),
        orig_expr_raw, quality_expr: pq.quality_expr.as_deref(),
    };
    composite_ops::compute_mosaic_scenes_statistics_with_fold(
        &engine.tiler, scenes, wgs_bbox, poly_mask, &opts, stats_opts,
        |db, st| build_style_for_output(pq, db, st, OutputFormat::RawF32, "application/octet-stream"),
        |cog, eff_bbox, cap| resolve_bbox_query_dims_with_ortho(engine, cog, &cogzilla_tiler::deps::proj::CrsModel::Geographic, eff_bbox, eff_bbox, cap, pq.width, pq.height, &cogzilla_tiler::ortho::OrthoOptions::default()),
    ).await
}
