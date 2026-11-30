//! Bbox and native-preview renderers (extracted from `stats.rs` for #419).

mod coord_map;
mod core;
mod cpu_render;
mod exact_f64;
mod geom;
mod gpu_dispatch;
mod render;
mod resolved_grid;
mod sampler;

pub use self::coord_map::BboxCoordMap;
pub use self::core::select_ifd_for_bbox;
pub use self::exact_f64::render_exact_f64_array_with_ortho;
pub use self::resolved_grid::{ResolvedCogGrid, resolve_cog_grid_for_bbox};

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::{BandSource, ColorFormula, CustomColormap, OutputFormat, ResampleMode};
use cogzilla_zonal::{PolygonMask, StatsOptions};

use crate::band_stats::compute_f32_band_stats_with_context;
use crate::block_store::CogBlockStore;
use crate::cog::{BandRequest, TilerContext};
use crate::error::TilerError;
use crate::plan::RenderStyle;

use self::core::render_bbox_core_with_ortho;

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

pub(super) enum BboxRenderOutput {
    Bytes(Bytes, crate::plan::RenderPath),
    Stats(serde_json::Value),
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

/// Three bands of band math painted as RGB: each channel's program evaluated a run of pixels
/// at a time on the row VM (which works each value as the one-pixel VM does), each sampled at
/// `(u_map, v_map)`, and rescaled by `rescale_min` and `inv`; a pixel with no place or a
/// channel without a value is left as it is. Kept out of line, away from the other renders.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn paint_rgb_band_math(
    progs: &[cogzilla_kernel::ExprProgram; 3],
    all_srcs: &[Vec<BandSource<'_>>],
    sample: &impl Fn(&BandSource<'_>, f32, f32) -> f32,
    coord_map: &BboxCoordMap,
    w: usize,
    h: usize,
    rescale_min: [f32; 3],
    inv: [f32; 3],
    rgba: &mut [u8],
) {
    const RUN: usize = 64;
    let npix = w * h;
    let mut rows = vec![[0.0f32; RUN]; 16];
    let mut scratch: Vec<[f32; RUN]> = Vec::new();
    let mut rgb = [[0.0f32; RUN]; 3];
    let mut u_run = [0.0f32; RUN];
    let mut v_run = [0.0f32; RUN];
    for start in (0..npix).step_by(RUN) {
        let n = RUN.min(npix - start);
        for t in 0..n {
            let i = start + t;
            let (u, v) = coord_map.uv(i % w, i / w, w, h);
            u_run[t] = u;
            v_run[t] = v;
        }
        for c in 0..3 {
            let srcs = &all_srcs[c];
            let nb = srcs.len().min(16);
            for t in 0..n {
                let (u, v) = (u_run[t], v_run[t]);
                for k in 0..nb {
                    rows[k][t] = if u.is_nan() { f32::NAN } else { sample(&srcs[k], u, v) };
                }
            }
            progs[c].eval_row_with_scratch::<RUN>(&rows[..nb], &mut scratch, &mut rgb[c]);
        }
        for t in 0..n {
            let i = start + t;
            let px = [rgb[0][t], rgb[1][t], rgb[2][t]];
            if u_run[t].is_nan() || px.iter().any(|v| v.is_nan()) {
                continue;
            }
            for c in 0..3 {
                rgba[i * 4 + c] = ((px[c] - rescale_min[c]) * inv[c]).clamp(0.0, 255.0) as u8;
            }
            rgba[i * 4 + 3] = 255;
        }
    }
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
    if cogs.len() > 1 && !crate::multi_cog::cogs_share_base_grid(cogs) {
        let bytes = Box::pin(
            crate::stac::multi_asset::render_mixed_grid_bbox_with_ortho(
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
