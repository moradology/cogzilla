//! Bbox and native-preview renderers (extracted from `stats.rs` for #419).

mod coord_map;
pub(crate) mod core;
mod cpu_render;
pub(crate) mod geom;
mod gpu_dispatch;
pub(crate) mod grid;
pub(crate) mod mixed_grid;
mod render;
pub(crate) mod resolved_grid;
mod sampler;

#[cfg(not(feature = "zonal"))]
type StatsOptions = std::convert::Infallible;

pub use self::coord_map::BboxCoordMap;
pub use self::core::BboxRenderRequest;
pub use self::geom::select_ifd_for_bbox;
pub(crate) use self::geom::select_ifd_for_bbox_with_affine;
pub use self::grid::{
    affines_match, cogs_share_base_grid, geo_keys_match, validate_multi_cog_grid,
};
pub use self::resolved_grid::{ResolveCogGridRequest, ResolvedCogGrid, resolve_cog_grid_for_bbox};
pub use crate::exact_f64::{ExactF64RenderRequest, render_exact_f64_array_with_ortho};

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_io::OpenedCog;
#[cfg(feature = "zonal")]
use cogzilla_kernel::{OutputFormat, ResampleMode};
#[cfg(feature = "zonal")]
use cogzilla_zonal::{PolygonMask, StatsOptions};

#[cfg(feature = "zonal")]
use crate::band_stats::compute_f32_band_stats_with_context;
use crate::block_store::CogBlockStore;
use crate::context::TilerContext;
use crate::error::TilerError;
#[cfg(feature = "zonal")]
use crate::plan::RenderStyle;

#[cfg(feature = "zonal")]
use self::core::render_bbox_core_with_ortho;
#[cfg(feature = "zonal")]
use self::render::{BboxOutputTarget, BboxRenderOutput};

/// Zero-overhead borrowed parameter bundle for 1-pass fused bbox/preview statistics.
#[cfg(feature = "zonal")]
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

#[cfg(feature = "zonal")]
async fn render_bbox_stats_core<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    req: &BboxRenderRequest<'_>,
    description: &str,
    stats_opts: &StatsOptions,
) -> Result<serde_json::Value, TilerError> {
    let n_px = (req.width.clamp(1, 4096) as usize) * (req.height.clamp(1, 4096) as usize);
    if cogs.len() > 1 && !cogs_share_base_grid(cogs) {
        let (slab, _) = render_bbox_to_slab_with_ortho_and_affine(engine, cogs, req, None).await?;
        return Ok(compute_f32_band_stats_with_context(
            engine,
            &slab.as_slice()[..n_px.min(slab.len())],
            description,
            stats_opts,
        ));
    }
    match Box::pin(render_bbox_core_with_ortho(
        engine,
        cogs,
        *req,
        BboxOutputTarget::F32Slab,
        Some((stats_opts, description)),
    ))
    .await?
    {
        BboxRenderOutput::F32Slab(slab, _) => {
            let pixels = &slab.as_slice()[..n_px.min(slab.len())];
            Ok(compute_f32_band_stats_with_context(
                engine,
                pixels,
                description,
                stats_opts,
            ))
        }
        BboxRenderOutput::Bytes(..) => unreachable!("output_target is F32Slab"),
    }
}

/// 1-pass fused GPU native-preview statistics taking [`RenderStyle`] directly.
#[cfg(feature = "zonal")]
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
            native_preview: true,
            resample: req.resample,
            nodata_override: req.nodata_override,
            return_mask: true,
            unscale: req.unscale,
            ortho: &ortho,
            ..BboxRenderRequest::new(
                req.bbox,
                req.width,
                req.height,
                req.style,
                OutputFormat::RawF32,
            )
        },
        req.description,
        req.stats_opts,
    )
    .await
}

/// 1-pass fused GPU WGS84 bbox / polygon-masked statistics taking [`RenderStyle`] directly.
#[cfg(feature = "zonal")]
pub async fn render_wgs84_bbox_stats_style_with_ortho<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    req: &BboxStatsRequest<'_>,
) -> Result<serde_json::Value, TilerError> {
    render_bbox_stats_in_crs(engine, cogs, req, &cogzilla_proj::CrsModel::WGS84).await
}

#[cfg(feature = "zonal")]
/// Render statistics with the request bounds expressed in the destination CRS.
pub async fn render_bbox_stats_in_crs<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    req: &BboxStatsRequest<'_>,
    dst_crs: &cogzilla_proj::CrsModel,
) -> Result<serde_json::Value, TilerError> {
    render_bbox_stats_core(
        engine,
        cogs,
        &BboxRenderRequest {
            dst_crs,
            poly_mask: req.poly_mask,
            resample: req.resample,
            nodata_override: req.nodata_override,
            return_mask: true,
            unscale: req.unscale,
            ortho: req.ortho,
            ..BboxRenderRequest::new(
                req.bbox,
                req.width,
                req.height,
                req.style,
                OutputFormat::RawF32,
            )
        },
        req.description,
        req.stats_opts,
    )
    .await
}

/// Render a bbox, native preview, or arbitrary-CRS grid described by `req` — the single entry
/// point behind `/cog/bbox`, `/cog/preview`, `?dst_crs=`, and all OGC TileMatrixSets.
pub async fn render_bbox_with_request<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    req: &BboxRenderRequest<'_>,
) -> Result<Bytes, TilerError> {
    Ok(render_bbox_with_request_and_path(engine, cogs, req)
        .await?
        .0)
}

pub(crate) async fn render_bbox_style_with_ortho_and_affine<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    req: &BboxRenderRequest<'_>,
    dst_affine: Option<cogzilla_raster::Affine2D>,
) -> Result<(Bytes, crate::dispatch::ExecutionReceipt), TilerError> {
    let nodata_cogs: Vec<Arc<OpenedCog>>;
    let req_resolved: BboxRenderRequest<'_>;
    let (cogs, req) = if req.nodata_override.is_some() {
        let (resolved, eff_nd) = engine.resolve_nodata_views(cogs, req.nodata_override);
        nodata_cogs = resolved;
        req_resolved = BboxRenderRequest {
            nodata_override: eff_nd,
            ..*req
        };
        (&nodata_cogs[..], &req_resolved)
    } else {
        (cogs, req)
    };
    if cogs.len() > 1 && !self::grid::cogs_share_base_grid(cogs) {
        return Box::pin(self::mixed_grid::render_asset_slots_bbox_with_receipt(
            engine, cogs, req, None, dst_affine,
        ))
        .await;
    }
    self::core::render_same_grid_bbox_with_ortho_and_affine(engine, cogs, req, dst_affine).await
}

/// Direct-to-[`cogzilla_codec::AlignedF32Slab`] variant of
/// [`render_bbox_style_with_ortho_and_affine`] for `CogReader::read()` and `MultiCogReader::read()`.
pub(crate) async fn render_bbox_to_slab_with_ortho_and_affine<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    req: &BboxRenderRequest<'_>,
    dst_affine: Option<cogzilla_raster::Affine2D>,
) -> Result<
    (
        cogzilla_codec::AlignedF32Slab,
        crate::dispatch::ExecutionReceipt,
    ),
    TilerError,
> {
    let nodata_cogs: Vec<Arc<OpenedCog>>;
    let req_resolved: BboxRenderRequest<'_>;
    let (cogs, req) = if req.nodata_override.is_some() {
        let (resolved, eff_nd) = engine.resolve_nodata_views(cogs, req.nodata_override);
        nodata_cogs = resolved;
        req_resolved = BboxRenderRequest {
            nodata_override: eff_nd,
            ..*req
        };
        (&nodata_cogs[..], &req_resolved)
    } else {
        (cogs, req)
    };
    if cogs.len() > 1 && !self::grid::cogs_share_base_grid(cogs) {
        return Box::pin(
            self::mixed_grid::render_asset_slots_bbox_to_slab_with_receipt(
                engine, cogs, req, None, dst_affine,
            ),
        )
        .await;
    }
    self::core::render_same_grid_slab(engine, cogs, req, dst_affine, true).await
}

pub(crate) async fn render_bbox_with_request_and_path<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    req: &BboxRenderRequest<'_>,
) -> Result<(Bytes, crate::plan::RenderPath), TilerError> {
    let clamped = BboxRenderRequest {
        width: req.width.clamp(1, crate::reader::MAX_GEOTIFF_RENDER_DIM),
        height: req.height.clamp(1, crate::reader::MAX_GEOTIFF_RENDER_DIM),
        ..*req
    };
    let (b, receipt) =
        render_bbox_style_with_ortho_and_affine(engine, cogs, &clamped, None).await?;
    Ok((b, receipt.to_render_path()))
}

/// Carry the shared expression mask through numeric sinks that infer validity
/// from any finite plane. Ordinary band reads retain their per-band validity.
pub(crate) fn mask_expression_outputs(values: &mut [f32], pixels: usize) {
    if pixels == 0 || values.len() <= pixels {
        return;
    }
    for px in 0..pixels {
        if values[px..].iter().step_by(pixels).any(|v| !v.is_finite()) {
            for v in values[px..].iter_mut().step_by(pixels) {
                *v = f32::NAN;
            }
        }
    }
}

#[cfg(test)]
#[allow(dead_code)]
impl<'a> BboxRenderRequest<'a> {
    /// Test helper: WGS84, Nearest resampling, `return_mask: false`, default ortho,
    /// no mask/nodata/LUT/formula/unscale.
    pub(crate) fn test_default(
        bbox: [f64; 4],
        width: u32,
        height: u32,
        style: &'a crate::plan::RenderStyle,
        format: cogzilla_kernel::OutputFormat,
    ) -> Self {
        Self::new(bbox, width, height, style, format)
            .resample(cogzilla_kernel::ResampleMode::Nearest)
    }

    pub(crate) fn with_format(self, format: cogzilla_kernel::OutputFormat) -> Self {
        Self { format, ..self }
    }

    pub(crate) fn with_style(self, style: &'a crate::plan::RenderStyle) -> Self {
        Self { style, ..self }
    }

    pub(crate) fn with_dims(self, width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            ..self
        }
    }

    pub(crate) fn with_bbox(self, bbox: [f64; 4]) -> Self {
        Self { bbox, ..self }
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod oriented_tests;

#[cfg(test)]
mod halo_seam_tests;
