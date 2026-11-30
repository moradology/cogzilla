//! IFD selection and top-level bbox/preview render orchestration.

use std::sync::Arc;

use bytes::{BufMut, Bytes, BytesMut};
use cogzilla_io::OpenedCog;
use cogzilla_kernel::{ColorFormula, CustomColormap, OutputFormat, ResampleMode};
use cogzilla_zonal::{PolygonMask, StatsOptions};

use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::plan::RenderStyle;
use crate::error::TilerError;

use super::exact_f64::render_exact_f64_array_with_ortho;
use super::geom::build_bbox_grid_geom;
use super::grid::validate_multi_cog_grid;
use super::render::{BboxRenderOutput, render_bbox_with_geom};

/// Render a single-COG or already-validated same-grid multi-COG bbox directly without
/// dispatching to `stac::multi_asset` mixed-grid compositing.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn render_same_grid_bbox_with_ortho<S: CogBlockStore>(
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
        BboxRenderOutput::Bytes(b, _) => Ok(b),
        BboxRenderOutput::Stats(_) => unreachable!("fused_stats is None"),
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn render_bbox_core_with_ortho<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    mut bbox: [f64; 4],
    dst_crs: &cogzilla_proj::CrsModel,
    native_preview: bool,
    width: u32,
    height: u32,
    poly_mask: Option<&PolygonMask>,
    bands: &RenderStyle,
    resample: ResampleMode,
    format: OutputFormat,
    nodata_override: Option<f32>,
    custom_lut: Option<&CustomColormap>,
    color_formula: Option<&ColorFormula>,
    return_mask: bool,
    unscale: bool,
    fused_stats: Option<(&StatsOptions, &str)>,
    ortho: &crate::ortho::OrthoOptions,
) -> Result<BboxRenderOutput, TilerError> {
    if cogs.is_empty() || cogs.len() > 16 {
        return Err(TilerError::BadRequest(format!(
            "render_bbox supports 1..=16 assets, got {}",
            cogs.len()
        )));
    }
    if !native_preview {
        bbox = crate::geo::normalize_render_bbox(bbox, dst_crs)?;
    }
    if !matches!(format, OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64) {
        match bands {
            RenderStyle::MultiBand { bands_1based } => {
                return Err(TilerError::BadRequest(format!(
                    "unsupported bidx count {} for visual image output (expected 1 or 3 bands; use .tif, .npy, or .f32)",
                    bands_1based.len()
                )));
            }
            RenderStyle::ExprMulti { progs } => {
                return Err(TilerError::BadRequest(format!(
                    "unsupported expression count {} for visual image output (expected 1 or 3; use .tif, .npy, or .f32)",
                    progs.len()
                )));
            }
            _ => {}
        }
    }
    // Exact f64 data path for wide sample types (`Uint32`, `Int32`, `Uint64`, `Int64`, `Float64`,
    // including promoted multi-asset integer stacks like `Uint16 + Int16 -> Int32`) on unstyled
    // `.npy` / `.tif` requests (single-COG and multi-COG stacks): bypasses `f32` quantization
    // while leaving the hot 8-bit / f32 render path completely untouched (#619).
    if !cogs.is_empty()
        && !unscale
        && color_formula.is_none()
        && matches!(resample, ResampleMode::Nearest | ResampleMode::Bilinear)
        && matches!(format, OutputFormat::RawF64 | OutputFormat::NpyF64)
    {
        let bands_1based: Option<Vec<u16>> = match bands {
            RenderStyle::SingleBand { band_1based, .. } => Some(vec![*band_1based]),
            RenderStyle::Rgb { bands_1based, .. } => Some(bands_1based.to_vec()),
            RenderStyle::MultiBand { bands_1based } => Some(bands_1based.clone()),
            _ => None,
        };
        if let Some(b1) = bands_1based {
            if cogs.len() == 1 {
                let kind = cogs[0].index.full_res().sample_type;
                return render_exact_f64_array_with_ortho(
                    engine,
                    &cogs[0],
                    bbox,
                    dst_crs,
                    native_preview,
                    width,
                    height,
                    poly_mask,
                    &b1,
                    resample,
                    nodata_override,
                    unscale,
                    kind,
                    return_mask,
                    matches!(format, OutputFormat::RawF64),
                    false,
                    ortho,
                )
                .await
                .map(|b| BboxRenderOutput::Bytes(b, crate::plan::RenderPath::FusedCpu));
            }
            let w_us = width.clamp(1, 4096) as usize;
            let h_us = height.clamp(1, 4096) as usize;
            let n_px = w_us * h_us;
            let mut vals = Vec::with_capacity(b1.len() * n_px);
            let mut kind = cogzilla_raster::SampleType::Float64;
            let mut first_kind = true;
            for &band_1 in &b1 {
                let slot = (band_1.saturating_sub(1) as usize).min(cogs.len() - 1);
                let cog = &cogs[slot];
                let st = cog.index.full_res().sample_type;
                if first_kind {
                    kind = st;
                    first_kind = false;
                } else {
                    kind = crate::array_type::wider_type(kind, st);
                }
                let plane_bytes = render_exact_f64_array_with_ortho(
                    engine,
                    cog,
                    bbox,
                    dst_crs,
                    native_preview,
                    width,
                    height,
                    poly_mask,
                    &[1],
                    resample,
                    nodata_override,
                    unscale,
                    st,
                    return_mask,
                    true,
                    false,
                    ortho,
                )
                .await?;
                if plane_bytes.len() == n_px * 8 {
                    for &chunk in plane_bytes.as_chunks::<8>().0 {
                        vals.push(f64::from_le_bytes(chunk));
                    }
                } else {
                    vals.resize(vals.len() + n_px, f64::NAN);
                }
            }
            if format == OutputFormat::RawF64 {
                let mut out = BytesMut::with_capacity(vals.len() * 8);
                for v in vals {
                    out.put_slice(&v.to_le_bytes());
                }
                return Ok(BboxRenderOutput::Bytes(
                    out.freeze(),
                    crate::plan::RenderPath::FusedCpu,
                ));
            }
            return Ok(BboxRenderOutput::Bytes(
                cogzilla_kernel::encode_npy_typed_f64(
                    &vals,
                    b1.len(),
                    h_us,
                    w_us,
                    kind,
                    None,
                    return_mask,
                ),
                crate::plan::RenderPath::FusedCpu,
            ));
        }
    }
    // Never fall through to the RGBA path with `RawF64` / `NpyF64`.
    let format = match format {
        OutputFormat::RawF64 => OutputFormat::RawF32,
        OutputFormat::NpyF64 => OutputFormat::Npy,
        other => other,
    };
    let w = width.clamp(1, 4096) as usize;
    let h = height.clamp(1, 4096) as usize;
    let primary = &cogs[0];
    let rpc_ctx = if !native_preview {
        crate::ortho::resolve_cog_rpc(primary, ortho)?
    } else {
        None
    };

    let (crs, ifd_idx, dlx, dly, target_rx, target_ry) = if let Some(ref resolved) = rpc_ctx {
        let crs = engine.get_or_build_crs(primary)?;
        let dlx = (bbox[2] - bbox[0]) / (w as f64);
        let dly = (bbox[3] - bbox[1]) / (h as f64);
        let (target_rx, target_ry) = crate::ortho::target_deg_res_for_bbox(dst_crs, bbox, w, h);
        let idx = crate::ortho::select_rpc_ifd(&primary.index, &resolved.model, target_rx, target_ry);
        (crs, idx, dlx, dly, target_rx, target_ry)
    } else {
        super::geom::select_ifd_for_bbox(engine, primary, bbox, dst_crs, native_preview, w, h)?
    };
    if let Some(pm) = poly_mask {
        pm.check_work_budget(w.saturating_mul(h))?;
    }
    if cogs.len() > 1 && validate_multi_cog_grid(cogs, ifd_idx).is_err() {
        return Err(TilerError::BadRequest(
            "multi-COG assets have heterogeneous grids; mixed-grid compositing requires cogzilla-server multi_asset".into(),
        ));
    }
    let geom = build_bbox_grid_geom(
        engine,
        primary,
        &crs,
        ifd_idx,
        bbox,
        dst_crs,
        native_preview,
        w,
        h,
        dlx,
        dly,
        target_rx,
        target_ry,
        poly_mask,
        resample,
        bands.halo_out_px(),
        ortho,
        rpc_ctx,
    )
    .await?;
    render_bbox_with_geom(
        engine,
        cogs,
        bbox,
        dst_crs,
        native_preview,
        w,
        h,
        poly_mask,
        bands,
        resample,
        format,
        nodata_override,
        custom_lut,
        color_formula,
        return_mask,
        unscale,
        fused_stats,
        crs,
        ifd_idx,
        dlx,
        dly,
        geom,
    )
    .await
}
