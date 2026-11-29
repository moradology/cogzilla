//! Transitional server wrapper delegating bbox and native-preview rendering to
//! [`cogzilla_tiler::bbox`], retaining only the `multi_asset` mixed-grid fallback until #856 (#854).

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::{ColorFormula, CustomColormap, OutputFormat, ResampleMode};
use cogzilla_proj::CrsModel;
use cogzilla_raster::SampleType;
use cogzilla_tiler::bbox::ResolvedCogGrid;

use crate::engine::{BandRequest, EngineError, TileEngine};
use super::{PolygonMask, StatsOptions};

#[allow(clippy::too_many_arguments)]
pub async fn render_exact_f64_array(
    engine: &TileEngine,
    cog: &OpenedCog,
    bbox: [f64; 4],
    dst_crs: &CrsModel,
    native_preview: bool,
    width: u32,
    height: u32,
    poly_mask: Option<&PolygonMask>,
    bands_1based: &[u16],
    resample: ResampleMode,
    nodata_override: Option<f32>,
    unscale: bool,
    out_kind: SampleType,
    return_mask: bool,
    as_raw_f64: bool,
    allow_empty: bool,
) -> Result<Bytes, EngineError> {
    cogzilla_tiler::bbox::render_exact_f64_array(
        &engine.tiler,
        cog,
        bbox,
        dst_crs,
        native_preview,
        width,
        height,
        poly_mask,
        bands_1based,
        resample,
        nodata_override,
        unscale,
        out_kind,
        return_mask,
        as_raw_f64,
        allow_empty,
    )
    .await
    .map_err(Into::into)
}

#[allow(clippy::too_many_arguments)]
pub async fn render_exact_f64_array_with_ortho(
    engine: &TileEngine,
    cog: &OpenedCog,
    bbox: [f64; 4],
    dst_crs: &CrsModel,
    native_preview: bool,
    width: u32,
    height: u32,
    poly_mask: Option<&PolygonMask>,
    bands_1based: &[u16],
    resample: ResampleMode,
    nodata_override: Option<f32>,
    unscale: bool,
    out_kind: SampleType,
    return_mask: bool,
    as_raw_f64: bool,
    allow_empty: bool,
    ortho: &cogzilla_tiler::ortho::OrthoOptions,
) -> Result<Bytes, EngineError> {
    cogzilla_tiler::bbox::render_exact_f64_array_with_ortho(
        &engine.tiler,
        cog,
        bbox,
        dst_crs,
        native_preview,
        width,
        height,
        poly_mask,
        bands_1based,
        resample,
        nodata_override,
        unscale,
        out_kind,
        return_mask,
        as_raw_f64,
        allow_empty,
        ortho,
    )
    .await
    .map_err(Into::into)
}

#[allow(clippy::too_many_arguments)]
pub async fn render_wgs84_bbox(
    engine: &TileEngine,
    cogs: &[Arc<OpenedCog>],
    bbox: [f64; 4],
    width: u32,
    height: u32,
    poly_mask: Option<&PolygonMask>,
    bands: &BandRequest,
    resample: ResampleMode,
    format: OutputFormat,
    nodata_override: Option<f32>,
    custom_lut: Option<&CustomColormap>,
    color_formula: Option<&ColorFormula>,
    return_mask: bool,
    unscale: bool,
) -> Result<Bytes, EngineError> {
    render_wgs84_bbox_with_ortho(
        engine,
        cogs,
        bbox,
        width,
        height,
        poly_mask,
        bands,
        resample,
        format,
        nodata_override,
        custom_lut,
        color_formula,
        return_mask,
        unscale,
        &cogzilla_tiler::ortho::OrthoOptions::default(),
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub async fn render_wgs84_bbox_with_ortho(
    engine: &TileEngine,
    cogs: &[Arc<OpenedCog>],
    bbox: [f64; 4],
    width: u32,
    height: u32,
    poly_mask: Option<&PolygonMask>,
    bands: &BandRequest,
    resample: ResampleMode,
    format: OutputFormat,
    nodata_override: Option<f32>,
    custom_lut: Option<&CustomColormap>,
    color_formula: Option<&ColorFormula>,
    return_mask: bool,
    unscale: bool,
    ortho: &cogzilla_tiler::ortho::OrthoOptions,
) -> Result<Bytes, EngineError> {
    render_bbox_impl_with_ortho(
        engine,
        cogs,
        bbox,
        &CrsModel::Geographic,
        false,
        width,
        height,
        poly_mask,
        bands,
        resample,
        format,
        nodata_override,
        custom_lut,
        color_formula,
        return_mask,
        unscale,
        ortho,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub async fn render_mercator_bbox(
    engine: &TileEngine,
    cogs: &[Arc<OpenedCog>],
    bbox: [f64; 4],
    width: u32,
    height: u32,
    bands: &BandRequest,
    resample: ResampleMode,
    format: OutputFormat,
    nodata_override: Option<f32>,
    custom_lut: Option<&CustomColormap>,
    color_formula: Option<&ColorFormula>,
    return_mask: bool,
    unscale: bool,
) -> Result<Bytes, EngineError> {
    render_mercator_bbox_with_ortho(
        engine,
        cogs,
        bbox,
        width,
        height,
        bands,
        resample,
        format,
        nodata_override,
        custom_lut,
        color_formula,
        return_mask,
        unscale,
        &cogzilla_tiler::ortho::OrthoOptions::default(),
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub async fn render_mercator_bbox_with_ortho(
    engine: &TileEngine,
    cogs: &[Arc<OpenedCog>],
    bbox: [f64; 4],
    width: u32,
    height: u32,
    bands: &BandRequest,
    resample: ResampleMode,
    format: OutputFormat,
    nodata_override: Option<f32>,
    custom_lut: Option<&CustomColormap>,
    color_formula: Option<&ColorFormula>,
    return_mask: bool,
    unscale: bool,
    ortho: &cogzilla_tiler::ortho::OrthoOptions,
) -> Result<Bytes, EngineError> {
    render_bbox_impl_with_ortho(
        engine,
        cogs,
        bbox,
        &CrsModel::Epsg3857,
        false,
        width,
        height,
        None,
        bands,
        resample,
        format,
        nodata_override,
        custom_lut,
        color_formula,
        return_mask,
        unscale,
        ortho,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub async fn render_crs_bbox(
    engine: &TileEngine,
    cogs: &[Arc<OpenedCog>],
    bbox: [f64; 4],
    dst_crs: &CrsModel,
    width: u32,
    height: u32,
    poly_mask: Option<&PolygonMask>,
    bands: &BandRequest,
    resample: ResampleMode,
    format: OutputFormat,
    nodata_override: Option<f32>,
    custom_lut: Option<&CustomColormap>,
    color_formula: Option<&ColorFormula>,
    return_mask: bool,
    unscale: bool,
) -> Result<Bytes, EngineError> {
    render_crs_bbox_with_ortho(
        engine,
        cogs,
        bbox,
        dst_crs,
        width,
        height,
        poly_mask,
        bands,
        resample,
        format,
        nodata_override,
        custom_lut,
        color_formula,
        return_mask,
        unscale,
        &cogzilla_tiler::ortho::OrthoOptions::default(),
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub async fn render_crs_bbox_with_ortho(
    engine: &TileEngine,
    cogs: &[Arc<OpenedCog>],
    bbox: [f64; 4],
    dst_crs: &CrsModel,
    width: u32,
    height: u32,
    poly_mask: Option<&PolygonMask>,
    bands: &BandRequest,
    resample: ResampleMode,
    format: OutputFormat,
    nodata_override: Option<f32>,
    custom_lut: Option<&CustomColormap>,
    color_formula: Option<&ColorFormula>,
    return_mask: bool,
    unscale: bool,
    ortho: &cogzilla_tiler::ortho::OrthoOptions,
) -> Result<Bytes, EngineError> {
    render_bbox_impl_with_ortho(
        engine,
        cogs,
        bbox,
        dst_crs,
        false,
        width,
        height,
        poly_mask,
        bands,
        resample,
        format,
        nodata_override,
        custom_lut,
        color_formula,
        return_mask,
        unscale,
        ortho,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub async fn render_native_preview(
    engine: &TileEngine,
    cogs: &[Arc<OpenedCog>],
    bbox_wgs84: [f64; 4],
    width: u32,
    height: u32,
    bands: &BandRequest,
    resample: ResampleMode,
    format: OutputFormat,
    nodata_override: Option<f32>,
    custom_lut: Option<&CustomColormap>,
    color_formula: Option<&ColorFormula>,
    return_mask: bool,
    unscale: bool,
) -> Result<Bytes, EngineError> {
    render_bbox_impl_with_ortho(
        engine,
        cogs,
        bbox_wgs84,
        &CrsModel::Geographic,
        true,
        width,
        height,
        None,
        bands,
        resample,
        format,
        nodata_override,
        custom_lut,
        color_formula,
        return_mask,
        unscale,
        &cogzilla_tiler::ortho::OrthoOptions::default(),
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub async fn render_native_preview_stats(
    engine: &TileEngine,
    cogs: &[Arc<OpenedCog>],
    bbox: [f64; 4],
    width: u32,
    height: u32,
    bands: &BandRequest,
    resample: ResampleMode,
    nodata_override: Option<f32>,
    unscale: bool,
    description: &str,
    stats_opts: &StatsOptions,
) -> Result<serde_json::Value, EngineError> {
    cogzilla_tiler::bbox::render_native_preview_stats(
        &engine.tiler,
        cogs,
        bbox,
        width,
        height,
        bands,
        resample,
        nodata_override,
        unscale,
        description,
        stats_opts,
    )
    .await
    .map_err(Into::into)
}

#[allow(clippy::too_many_arguments)]
pub async fn render_wgs84_bbox_stats(
    engine: &TileEngine,
    cogs: &[Arc<OpenedCog>],
    bbox: [f64; 4],
    width: u32,
    height: u32,
    poly_mask: Option<&PolygonMask>,
    bands: &BandRequest,
    resample: ResampleMode,
    nodata_override: Option<f32>,
    unscale: bool,
    description: &str,
    stats_opts: &StatsOptions,
) -> Result<serde_json::Value, EngineError> {
    cogzilla_tiler::bbox::render_wgs84_bbox_stats(
        &engine.tiler,
        cogs,
        bbox,
        width,
        height,
        poly_mask,
        bands,
        resample,
        nodata_override,
        unscale,
        description,
        stats_opts,
    )
    .await
    .map_err(Into::into)
}

#[allow(clippy::too_many_arguments)]
pub async fn render_wgs84_bbox_stats_with_ortho(
    engine: &TileEngine,
    cogs: &[Arc<OpenedCog>],
    bbox: [f64; 4],
    width: u32,
    height: u32,
    poly_mask: Option<&PolygonMask>,
    bands: &BandRequest,
    resample: ResampleMode,
    nodata_override: Option<f32>,
    unscale: bool,
    description: &str,
    stats_opts: &StatsOptions,
    ortho: &cogzilla_tiler::ortho::OrthoOptions,
) -> Result<serde_json::Value, EngineError> {
    cogzilla_tiler::bbox::render_wgs84_bbox_stats_with_ortho(
        &engine.tiler,
        cogs,
        bbox,
        width,
        height,
        poly_mask,
        bands,
        resample,
        nodata_override,
        unscale,
        description,
        stats_opts,
        ortho,
    )
    .await
    .map_err(Into::into)
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn render_bbox_impl_with_ortho(
    engine: &TileEngine,
    cogs: &[Arc<OpenedCog>],
    bbox: [f64; 4],
    dst_crs: &CrsModel,
    native_preview: bool,
    width: u32,
    height: u32,
    poly_mask: Option<&PolygonMask>,
    bands: &BandRequest,
    resample: ResampleMode,
    format: OutputFormat,
    nodata_override: Option<f32>,
    custom_lut: Option<&CustomColormap>,
    color_formula: Option<&ColorFormula>,
    return_mask: bool,
    unscale: bool,
    ortho: &cogzilla_tiler::ortho::OrthoOptions,
) -> Result<Bytes, EngineError> {
    if cogs.len() > 1 && !crate::engine::cogs_share_base_grid(cogs) {
        return Box::pin(crate::multi_asset::render_mixed_grid_bbox_with_ortho(
            engine,
            cogs,
            bbox,
            dst_crs,
            native_preview,
            width as usize,
            height as usize,
            poly_mask,
            bands,
            resample,
            format,
            nodata_override,
            custom_lut,
            color_formula,
            return_mask,
            unscale,
            None,
            ortho,
        ))
        .await;
    }
    Box::pin(cogzilla_tiler::bbox::render_bbox_impl_with_ortho(
        &engine.tiler,
        cogs,
        bbox,
        dst_crs,
        native_preview,
        width,
        height,
        poly_mask,
        bands,
        resample,
        format,
        nodata_override,
        custom_lut,
        color_formula,
        return_mask,
        unscale,
        ortho,
    ))
    .await
    .map_err(Into::into)
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn resolve_cog_grid_for_bbox(
    engine: &TileEngine,
    cogs: &[Arc<OpenedCog>],
    src_bands_1based: &[u16],
    bbox: [f64; 4],
    dst_crs: &CrsModel,
    w: usize,
    h: usize,
    poly_mask: Option<&PolygonMask>,
    resample: ResampleMode,
    return_mask: bool,
) -> Result<Option<ResolvedCogGrid>, EngineError> {
    cogzilla_tiler::bbox::resolve_cog_grid_for_bbox(
        &engine.tiler,
        cogs,
        src_bands_1based,
        bbox,
        dst_crs,
        w,
        h,
        poly_mask,
        resample,
        return_mask,
    )
    .await
    .map_err(Into::into)
}
