//! Bbox and native-preview renderers (extracted from `stats.rs` for #419).

mod coord_map;
pub(crate) mod core;
mod cpu_render;
mod geom;
mod gpu_dispatch;
pub(crate) mod grid;
pub(crate) mod mixed_grid;
mod render;
pub(crate) mod resolved_grid;
mod sampler;

pub use self::coord_map::BboxCoordMap;
pub use self::geom::select_ifd_for_bbox;
pub use crate::exact_f64::render_exact_f64_array_with_ortho;
pub use self::grid::{
    affines_match, cogs_share_base_grid, geo_keys_match, validate_multi_cog_grid,
};
pub use self::resolved_grid::{ResolvedCogGrid, resolve_cog_grid_for_bbox};

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::{ColorFormula, CustomColormap, OutputFormat, ResampleMode};
use cogzilla_zonal::{PolygonMask, StatsOptions};

use crate::band_stats::compute_f32_band_stats_with_context;
use crate::block_store::CogBlockStore;
use crate::cog::{BandRequest, TilerContext};
use crate::error::TilerError;
use crate::plan::RenderStyle;

use self::core::render_bbox_core_with_ortho;
use self::render::BboxRenderOutput;

/// Native pixel-space preview renderer taking [`RenderStyle`] directly.
#[allow(clippy::too_many_arguments)]
pub async fn render_native_preview_style<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    bbox_wgs84: [f64; 4],
    width: u32,
    height: u32,
    style: &RenderStyle,
    resample: ResampleMode,
    format: OutputFormat,
    nodata_override: Option<f32>,
    custom_lut: Option<&CustomColormap>,
    color_formula: Option<&ColorFormula>,
    return_mask: bool,
    unscale: bool,
) -> Result<Bytes, TilerError> {
    render_bbox_style_impl_with_ortho(
        engine,
        cogs,
        bbox_wgs84,
        &cogzilla_proj::CrsModel::Geographic,
        true,
        width,
        height,
        None,
        style,
        resample,
        format,
        nodata_override,
        custom_lut,
        color_formula,
        return_mask,
        unscale,
        &crate::ortho::OrthoOptions::default(),
    )
    .await
}

/// Native pixel-space preview renderer backing `/cog/preview*` and `/stac/preview*`,
/// matching TiTiler / `rio-tiler`'s `Reader.preview()` (reads directly in source pixel space
/// without reprojecting through an axis-aligned WGS84 bounding box).
#[allow(clippy::too_many_arguments)]
pub async fn render_native_preview<S: CogBlockStore>(
    engine: &TilerContext<S>,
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
) -> Result<Bytes, TilerError> {
    let style = RenderStyle::from(bands);
    render_native_preview_style(
        engine,
        cogs,
        bbox_wgs84,
        width,
        height,
        &style,
        resample,
        format,
        nodata_override,
        custom_lut,
        color_formula,
        return_mask,
        unscale,
    )
    .await
}

/// Arbitrary-dimensions WGS84 bounding-box renderer backing `/cog/bbox`,
/// `POST /cog/feature`, and `WorldCRS84Quad` tiles, with explicit RPC00B height / DEM
/// orthorectification options.
#[allow(clippy::too_many_arguments)]
pub async fn render_wgs84_bbox_with_ortho<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    bbox: [f64; 4], // [min_lon, min_lat, max_lon, max_lat]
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
    ortho: &crate::ortho::OrthoOptions,
) -> Result<Bytes, TilerError> {
    render_bbox_impl_with_ortho(
        engine,
        cogs,
        bbox,
        &cogzilla_proj::CrsModel::Geographic,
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

/// Arbitrary-CRS bounding-box renderer taking [`RenderStyle`] directly.
#[allow(clippy::too_many_arguments)]
pub async fn render_crs_bbox_style_with_ortho<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    bbox: [f64; 4],
    dst_crs: &cogzilla_proj::CrsModel,
    width: u32,
    height: u32,
    poly_mask: Option<&PolygonMask>,
    style: &RenderStyle,
    resample: ResampleMode,
    format: OutputFormat,
    nodata_override: Option<f32>,
    custom_lut: Option<&CustomColormap>,
    color_formula: Option<&ColorFormula>,
    return_mask: bool,
    unscale: bool,
    ortho: &crate::ortho::OrthoOptions,
) -> Result<Bytes, TilerError> {
    Ok(render_crs_bbox_style_with_ortho_and_path(
        engine,
        cogs,
        bbox,
        dst_crs,
        width,
        height,
        poly_mask,
        style,
        resample,
        format,
        nodata_override,
        custom_lut,
        color_formula,
        return_mask,
        unscale,
        ortho,
    )
    .await?
    .0)
}

/// Arbitrary-CRS bounding-box renderer backing `?dst_crs=` and all 13 OGC TileMatrixSets,
/// with explicit RPC00B height / DEM orthorectification options.
#[allow(clippy::too_many_arguments)]
pub async fn render_crs_bbox_with_ortho<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    bbox: [f64; 4],
    dst_crs: &cogzilla_proj::CrsModel,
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
    ortho: &crate::ortho::OrthoOptions,
) -> Result<Bytes, TilerError> {
    let style = RenderStyle::from(bands);
    render_crs_bbox_style_with_ortho(
        engine,
        cogs,
        bbox,
        dst_crs,
        width,
        height,
        poly_mask,
        &style,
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

/// [`render_crs_bbox_style_with_ortho`] returning the exact [`crate::plan::RenderPath`] taken.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn render_crs_bbox_style_with_ortho_and_path<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    bbox: [f64; 4],
    dst_crs: &cogzilla_proj::CrsModel,
    width: u32,
    height: u32,
    poly_mask: Option<&PolygonMask>,
    style: &RenderStyle,
    resample: ResampleMode,
    format: OutputFormat,
    nodata_override: Option<f32>,
    custom_lut: Option<&CustomColormap>,
    color_formula: Option<&ColorFormula>,
    return_mask: bool,
    unscale: bool,
    ortho: &crate::ortho::OrthoOptions,
) -> Result<(Bytes, crate::plan::RenderPath), TilerError> {
    render_bbox_style_impl_with_ortho_and_path(
        engine,
        cogs,
        bbox,
        dst_crs,
        false,
        width,
        height,
        poly_mask,
        style,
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

/// Arbitrary-dimensions EPSG:3857 Web Mercator bounding-box renderer backing `WebMercatorQuad`
/// tiles with `?nodata=`, `?buffer=`, or custom JSON `?colormap=` in true Web Mercator meters,
/// with explicit RPC00B height / DEM orthorectification options.
#[allow(clippy::too_many_arguments)]
pub async fn render_mercator_bbox_with_ortho<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    bbox_3857: [f64; 4],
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
    ortho: &crate::ortho::OrthoOptions,
) -> Result<Bytes, TilerError> {
    render_bbox_impl_with_ortho(
        engine,
        cogs,
        bbox_3857,
        &cogzilla_proj::CrsModel::Epsg3857,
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
async fn render_bbox_stats_core<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    bbox: [f64; 4],
    native_preview: bool,
    width: u32,
    height: u32,
    poly_mask: Option<&PolygonMask>,
    style: &RenderStyle,
    resample: ResampleMode,
    nodata_override: Option<f32>,
    unscale: bool,
    description: &str,
    stats_opts: &StatsOptions,
    ortho: &crate::ortho::OrthoOptions,
) -> Result<serde_json::Value, TilerError> {
    let n_px = (width.clamp(1, 4096) as usize) * (height.clamp(1, 4096) as usize);
    match Box::pin(render_bbox_core_with_ortho(
        engine,
        cogs,
        bbox,
        &cogzilla_proj::CrsModel::Geographic,
        native_preview,
        width,
        height,
        poly_mask,
        style,
        resample,
        OutputFormat::RawF32,
        nodata_override,
        None,
        None,
        true,
        unscale,
        Some((stats_opts, description)),
        ortho,
    ))
    .await?
    {
        BboxRenderOutput::Stats(val) => Ok(val),
        BboxRenderOutput::Bytes(raw, _) => {
            let pixels: Vec<f32> = raw
                .chunks_exact(4)
                .take(n_px)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            Ok(compute_f32_band_stats_with_context(
                engine,
                &pixels,
                description,
                stats_opts,
            ))
        }
    }
}

/// 1-pass fused GPU native-preview statistics taking [`RenderStyle`] directly.
#[allow(clippy::too_many_arguments)]
pub async fn render_native_preview_stats_style<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    bbox: [f64; 4],
    width: u32,
    height: u32,
    style: &RenderStyle,
    resample: ResampleMode,
    nodata_override: Option<f32>,
    unscale: bool,
    description: &str,
    stats_opts: &StatsOptions,
) -> Result<serde_json::Value, TilerError> {
    render_bbox_stats_core(
        engine,
        cogs,
        bbox,
        true,
        width,
        height,
        None,
        style,
        resample,
        nodata_override,
        unscale,
        description,
        stats_opts,
        &crate::ortho::OrthoOptions::default(),
    )
    .await
}

/// 1-pass fused GPU (with seamless CPU/2-pass fallback) native-preview band/expression statistics.
#[allow(clippy::too_many_arguments)]
pub async fn render_native_preview_stats<S: CogBlockStore>(
    engine: &TilerContext<S>,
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
) -> Result<serde_json::Value, TilerError> {
    let style = RenderStyle::from(bands);
    render_native_preview_stats_style(
        engine,
        cogs,
        bbox,
        width,
        height,
        &style,
        resample,
        nodata_override,
        unscale,
        description,
        stats_opts,
    )
    .await
}

/// 1-pass fused GPU WGS84 bbox / polygon-masked statistics taking [`RenderStyle`] directly.
#[allow(clippy::too_many_arguments)]
pub async fn render_wgs84_bbox_stats_style_with_ortho<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    bbox: [f64; 4],
    width: u32,
    height: u32,
    poly_mask: Option<&PolygonMask>,
    style: &RenderStyle,
    resample: ResampleMode,
    nodata_override: Option<f32>,
    unscale: bool,
    description: &str,
    stats_opts: &StatsOptions,
    ortho: &crate::ortho::OrthoOptions,
) -> Result<serde_json::Value, TilerError> {
    render_bbox_stats_core(
        engine,
        cogs,
        bbox,
        false,
        width,
        height,
        poly_mask,
        style,
        resample,
        nodata_override,
        unscale,
        description,
        stats_opts,
        ortho,
    )
    .await
}

/// 1-pass fused GPU (with seamless CPU/2-pass fallback) WGS84 bbox / polygon-masked statistics,
/// with explicit RPC00B height / DEM orthorectification options.
#[allow(clippy::too_many_arguments)]
pub async fn render_wgs84_bbox_stats_with_ortho<S: CogBlockStore>(
    engine: &TilerContext<S>,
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
    ortho: &crate::ortho::OrthoOptions,
) -> Result<serde_json::Value, TilerError> {
    let style = RenderStyle::from(bands);
    render_wgs84_bbox_stats_style_with_ortho(
        engine,
        cogs,
        bbox,
        width,
        height,
        poly_mask,
        &style,
        resample,
        nodata_override,
        unscale,
        description,
        stats_opts,
        ortho,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub async fn render_bbox_style_impl_with_ortho<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    bbox: [f64; 4],
    dst_crs: &cogzilla_proj::CrsModel,
    native_preview: bool,
    width: u32,
    height: u32,
    poly_mask: Option<&PolygonMask>,
    style: &RenderStyle,
    resample: ResampleMode,
    format: OutputFormat,
    nodata_override: Option<f32>,
    custom_lut: Option<&CustomColormap>,
    color_formula: Option<&ColorFormula>,
    return_mask: bool,
    unscale: bool,
    ortho: &crate::ortho::OrthoOptions,
) -> Result<Bytes, TilerError> {
    Ok(render_bbox_style_impl_with_ortho_and_path(
        engine,
        cogs,
        bbox,
        dst_crs,
        native_preview,
        width,
        height,
        poly_mask,
        style,
        resample,
        format,
        nodata_override,
        custom_lut,
        color_formula,
        return_mask,
        unscale,
        ortho,
    )
    .await?
    .0)
}

#[allow(clippy::too_many_arguments)]
pub async fn render_bbox_impl_with_ortho<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    bbox: [f64; 4],
    dst_crs: &cogzilla_proj::CrsModel,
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
    ortho: &crate::ortho::OrthoOptions,
) -> Result<Bytes, TilerError> {
    let style = RenderStyle::from(bands);
    render_bbox_style_impl_with_ortho(
        engine,
        cogs,
        bbox,
        dst_crs,
        native_preview,
        width,
        height,
        poly_mask,
        &style,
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
async fn render_bbox_style_impl_with_ortho_and_path<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    bbox: [f64; 4],
    dst_crs: &cogzilla_proj::CrsModel,
    native_preview: bool,
    width: u32,
    height: u32,
    poly_mask: Option<&PolygonMask>,
    style: &RenderStyle,
    resample: ResampleMode,
    format: OutputFormat,
    nodata_override: Option<f32>,
    custom_lut: Option<&CustomColormap>,
    color_formula: Option<&ColorFormula>,
    return_mask: bool,
    unscale: bool,
    ortho: &crate::ortho::OrthoOptions,
) -> Result<(Bytes, crate::plan::RenderPath), TilerError> {
    if cogs.len() > 1 && !self::grid::cogs_share_base_grid(cogs) {
        let bytes = Box::pin(
            self::mixed_grid::render_mixed_grid_bbox_with_ortho(
                engine,
                cogs,
                bbox,
                dst_crs,
                native_preview,
                width as usize,
                height as usize,
                poly_mask,
                style,
                resample,
                format,
                nodata_override,
                custom_lut,
                color_formula,
                return_mask,
                unscale,
                None,
                ortho,
            ),
        )
        .await?;
        return Ok((bytes, crate::plan::RenderPath::FusedCpu));
    }
    match Box::pin(render_bbox_core_with_ortho(
        engine,
        cogs,
        bbox,
        dst_crs,
        native_preview,
        width,
        height,
        poly_mask,
        style,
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
    .await?
    {
        BboxRenderOutput::Bytes(b, path) => Ok((b, path)),
        BboxRenderOutput::Stats(_) => unreachable!("fused_stats is None"),
    }
}
