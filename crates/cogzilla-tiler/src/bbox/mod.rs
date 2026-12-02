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
pub use self::core::BboxRenderRequest;
pub use self::geom::select_ifd_for_bbox;
pub use crate::exact_f64::render_exact_f64_array_with_ortho;
pub use self::grid::{
    affines_match, cogs_share_base_grid, geo_keys_match, validate_multi_cog_grid,
};
pub use self::resolved_grid::{ResolveCogGridRequest, ResolvedCogGrid, resolve_cog_grid_for_bbox};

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

/// Zero-overhead borrowed parameter bundle for bbox renders using [`BandRequest`].
#[derive(Debug, Clone, Copy)]
pub struct BboxBandRenderRequest<'a> {
    /// Target bounding box in `dst_crs` (or WGS84 when `native_preview` is `true`).
    pub bbox: [f64; 4],
    /// Destination coordinate reference system.
    pub dst_crs: &'a cogzilla_proj::CrsModel,
    /// When `true`, render directly in native pixel space without CRS reprojection.
    pub native_preview: bool,
    /// Output width in pixels.
    pub width: u32,
    /// Output height in pixels.
    pub height: u32,
    /// Optional polygon/line/point mask in `dst_crs`.
    pub poly_mask: Option<&'a PolygonMask>,
    /// Band/expression/algorithm request.
    pub bands: &'a BandRequest,
    /// Resampling kernel.
    pub resample: ResampleMode,
    /// Encoded output format.
    pub format: OutputFormat,
    /// Optional nodata override.
    pub nodata_override: Option<f64>,
    /// Optional custom colormap lookup table.
    pub custom_lut: Option<&'a CustomColormap>,
    /// Optional color formula applied to RGBA output.
    pub color_formula: Option<&'a ColorFormula>,
    /// Whether to preserve an alpha channel in encoded raster output.
    pub return_mask: bool,
    /// Whether to apply band scale/offset unscaling.
    pub unscale: bool,
    /// Orthorectification options (RPC00B height / DEM).
    pub ortho: &'a crate::ortho::OrthoOptions,
}

/// Zero-overhead borrowed parameter bundle for 1-pass fused bbox/preview statistics.
#[derive(Debug, Clone, Copy)]
pub struct BboxStatsRequest<'a> {
    /// Target bounding box (WGS84).
    pub bbox: [f64; 4],
    /// Output width in pixels.
    pub width: u32,
    /// Output height in pixels.
    pub height: u32,
    /// Optional polygon mask (ignored for native-preview stats).
    pub poly_mask: Option<&'a PolygonMask>,
    /// Band/expression/algorithm rendering style.
    pub style: &'a RenderStyle,
    /// Resampling kernel.
    pub resample: ResampleMode,
    /// Optional nodata override.
    pub nodata_override: Option<f64>,
    /// Whether to apply band scale/offset unscaling.
    pub unscale: bool,
    /// Output band/algorithm description label.
    pub description: &'a str,
    /// Statistics computation options.
    pub stats_opts: &'a StatsOptions,
    /// Orthorectification options (ignored for native-preview stats).
    pub ortho: &'a crate::ortho::OrthoOptions,
}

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
    nodata_override: Option<f64>,
    custom_lut: Option<&CustomColormap>,
    color_formula: Option<&ColorFormula>,
    return_mask: bool,
    unscale: bool,
) -> Result<Bytes, TilerError> {
    let ortho = crate::ortho::OrthoOptions::default();
    render_bbox_style_impl_with_ortho(
        engine,
        cogs,
        &BboxRenderRequest {
            bbox: bbox_wgs84,
            dst_crs: &cogzilla_proj::CrsModel::Geographic,
            native_preview: true,
            width,
            height,
            poly_mask: None,
            style,
            resample,
            format,
            nodata_override,
            custom_lut,
            color_formula,
            return_mask,
            unscale,
            ortho: &ortho,
        },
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
    nodata_override: Option<f64>,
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
    nodata_override: Option<f64>,
    custom_lut: Option<&CustomColormap>,
    color_formula: Option<&ColorFormula>,
    return_mask: bool,
    unscale: bool,
    ortho: &crate::ortho::OrthoOptions,
) -> Result<Bytes, TilerError> {
    render_bbox_impl_with_ortho(
        engine,
        cogs,
        &BboxBandRenderRequest {
            bbox,
            dst_crs: &cogzilla_proj::CrsModel::Geographic,
            native_preview: false,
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
        },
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
    nodata_override: Option<f64>,
    custom_lut: Option<&CustomColormap>,
    color_formula: Option<&ColorFormula>,
    return_mask: bool,
    unscale: bool,
    ortho: &crate::ortho::OrthoOptions,
) -> Result<Bytes, TilerError> {
    Ok(render_crs_bbox_style_with_ortho_and_path(
        engine,
        cogs,
        &BboxRenderRequest {
            bbox,
            dst_crs,
            native_preview: false,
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
        },
    )
    .await?
    .0)
}

/// Arbitrary-CRS bounding-box renderer backing `?dst_crs=` and all 13 OGC TileMatrixSets,
/// with explicit RPC00B height / DEM orthorectification options.
pub async fn render_crs_bbox_with_ortho<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    req: &BboxBandRenderRequest<'_>,
) -> Result<Bytes, TilerError> {
    let style = RenderStyle::from(req.bands);
    Ok(render_crs_bbox_style_with_ortho_and_path(
        engine,
        cogs,
        &BboxRenderRequest {
            bbox: req.bbox,
            dst_crs: req.dst_crs,
            native_preview: false,
            width: req.width,
            height: req.height,
            poly_mask: req.poly_mask,
            style: &style,
            resample: req.resample,
            format: req.format,
            nodata_override: req.nodata_override,
            custom_lut: req.custom_lut,
            color_formula: req.color_formula,
            return_mask: req.return_mask,
            unscale: req.unscale,
            ortho: req.ortho,
        },
    )
    .await?
    .0)
}

/// [`render_crs_bbox_style_with_ortho`] returning the exact [`crate::plan::RenderPath`] taken.
pub(crate) async fn render_crs_bbox_style_with_ortho_and_path<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    req: &BboxRenderRequest<'_>,
) -> Result<(Bytes, crate::plan::RenderPath), TilerError> {
    render_bbox_style_impl_with_ortho_and_path(
        engine,
        cogs,
        &BboxRenderRequest { native_preview: false, ..*req },
    )
    .await
}

/// Arbitrary-dimensions EPSG:3857 Web Mercator bounding-box renderer backing `WebMercatorQuad`
/// tiles with `?nodata=`, `?buffer=`, or custom JSON `?colormap=` in true Web Mercator meters,
/// with explicit RPC00B height / DEM orthorectification options.
pub async fn render_mercator_bbox_with_ortho<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    req: &BboxBandRenderRequest<'_>,
) -> Result<Bytes, TilerError> {
    render_bbox_impl_with_ortho(
        engine,
        cogs,
        &BboxBandRenderRequest {
            dst_crs: &cogzilla_proj::CrsModel::Epsg3857,
            native_preview: false,
            poly_mask: None,
            ..*req
        },
    )
    .await
}

async fn render_bbox_stats_core<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    req: &BboxRenderRequest<'_>,
    description: &str,
    stats_opts: &StatsOptions,
) -> Result<serde_json::Value, TilerError> {
    let n_px = (req.width.clamp(1, 4096) as usize) * (req.height.clamp(1, 4096) as usize);
    match Box::pin(render_bbox_core_with_ortho(
        engine,
        cogs,
        *req,
        Some((stats_opts, description)),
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
pub async fn render_native_preview_stats_style<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    req: &BboxStatsRequest<'_>,
) -> Result<serde_json::Value, TilerError> {
    let ortho = crate::ortho::OrthoOptions::default();
    render_bbox_stats_core(
        engine,
        cogs,
        &BboxRenderRequest {
            bbox: req.bbox,
            dst_crs: &cogzilla_proj::CrsModel::Geographic,
            native_preview: true,
            width: req.width,
            height: req.height,
            poly_mask: None,
            style: req.style,
            resample: req.resample,
            format: OutputFormat::RawF32,
            nodata_override: req.nodata_override,
            custom_lut: None,
            color_formula: None,
            return_mask: true,
            unscale: req.unscale,
            ortho: &ortho,
        },
        req.description,
        req.stats_opts,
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
    nodata_override: Option<f64>,
    unscale: bool,
    description: &str,
    stats_opts: &StatsOptions,
) -> Result<serde_json::Value, TilerError> {
    let style = RenderStyle::from(bands);
    let ortho = crate::ortho::OrthoOptions::default();
    render_native_preview_stats_style(
        engine,
        cogs,
        &BboxStatsRequest {
            bbox,
            width,
            height,
            poly_mask: None,
            style: &style,
            resample,
            nodata_override,
            unscale,
            description,
            stats_opts,
            ortho: &ortho,
        },
    )
    .await
}

/// 1-pass fused GPU WGS84 bbox / polygon-masked statistics taking [`RenderStyle`] directly.
pub async fn render_wgs84_bbox_stats_style_with_ortho<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    req: &BboxStatsRequest<'_>,
) -> Result<serde_json::Value, TilerError> {
    render_bbox_stats_core(
        engine,
        cogs,
        &BboxRenderRequest {
            bbox: req.bbox,
            dst_crs: &cogzilla_proj::CrsModel::Geographic,
            native_preview: false,
            width: req.width,
            height: req.height,
            poly_mask: req.poly_mask,
            style: req.style,
            resample: req.resample,
            format: OutputFormat::RawF32,
            nodata_override: req.nodata_override,
            custom_lut: None,
            color_formula: None,
            return_mask: true,
            unscale: req.unscale,
            ortho: req.ortho,
        },
        req.description,
        req.stats_opts,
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
    nodata_override: Option<f64>,
    unscale: bool,
    description: &str,
    stats_opts: &StatsOptions,
    ortho: &crate::ortho::OrthoOptions,
) -> Result<serde_json::Value, TilerError> {
    let style = RenderStyle::from(bands);
    render_wgs84_bbox_stats_style_with_ortho(
        engine,
        cogs,
        &BboxStatsRequest {
            bbox,
            width,
            height,
            poly_mask,
            style: &style,
            resample,
            nodata_override,
            unscale,
            description,
            stats_opts,
            ortho,
        },
    )
    .await
}

pub async fn render_bbox_style_impl_with_ortho<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    req: &BboxRenderRequest<'_>,
) -> Result<Bytes, TilerError> {
    Ok(render_bbox_style_impl_with_ortho_and_path(engine, cogs, req).await?.0)
}

pub async fn render_bbox_impl_with_ortho<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    req: &BboxBandRenderRequest<'_>,
) -> Result<Bytes, TilerError> {
    let style = RenderStyle::from(req.bands);
    render_bbox_style_impl_with_ortho(
        engine,
        cogs,
        &BboxRenderRequest {
            bbox: req.bbox,
            dst_crs: req.dst_crs,
            native_preview: req.native_preview,
            width: req.width,
            height: req.height,
            poly_mask: req.poly_mask,
            style: &style,
            resample: req.resample,
            format: req.format,
            nodata_override: req.nodata_override,
            custom_lut: req.custom_lut,
            color_formula: req.color_formula,
            return_mask: req.return_mask,
            unscale: req.unscale,
            ortho: req.ortho,
        },
    )
    .await
}

async fn render_bbox_style_impl_with_ortho_and_path<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    req: &BboxRenderRequest<'_>,
) -> Result<(Bytes, crate::plan::RenderPath), TilerError> {
    if cogs.len() > 1 && !self::grid::cogs_share_base_grid(cogs) {
        let bytes = Box::pin(self::mixed_grid::render_mixed_grid_bbox_with_ortho(
            engine, cogs, req, None,
        ))
        .await?;
        return Ok((bytes, crate::plan::RenderPath::FusedCpu));
    }
    match Box::pin(render_bbox_core_with_ortho(engine, cogs, *req, None)).await? {
        BboxRenderOutput::Bytes(b, path) => Ok((b, path)),
        BboxRenderOutput::Stats(_) => unreachable!("fused_stats is None"),
    }
}
