//! IFD selection and top-level bbox/preview render orchestration.

use std::sync::Arc;

use bytes::{BufMut, BytesMut};
use cogzilla_io::OpenedCog;
use cogzilla_kernel::{ColorFormula, CustomColormap, OutputFormat, ResampleMode};
use cogzilla_zonal::{PolygonMask, StatsOptions};

use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::plan::RenderStyle;
use crate::error::TilerError;

use super::BboxRenderOutput;
use super::coord_map::BboxCoordMap;
use super::exact_f64::render_exact_f64_array_with_ortho;
use super::geom::build_bbox_grid_geom;
use super::render::render_bbox_with_geom;

pub(super) struct BboxGridGeom {
    pub(super) coord_map: BboxCoordMap,
    pub(super) footprint_sx: f32,
    pub(super) footprint_sy: f32,
    pub(super) widen_kernel: bool,
    pub(super) tx0: u32,
    pub(super) tx1: u32,
    pub(super) ty0: u32,
    pub(super) ty1: u32,
    pub(super) grid_w: u32,
    pub(super) grid_h: u32,
}

pub fn select_ifd_for_bbox<S: CogBlockStore>(
    engine: &TilerContext<S>,
    primary: &OpenedCog,
    bbox: [f64; 4],
    dst_crs: &cogzilla_proj::CrsModel,
    native_preview: bool,
    w: usize,
    h: usize,
) -> Result<(cogzilla_proj::CrsModel, usize, f64, f64, f64, f64), TilerError> {
    let crs = if native_preview && !primary.index.is_georeferenced {
        cogzilla_proj::CrsModel::Geographic
    } else {
        engine.get_or_build_crs(primary)?
    };

    let cx = 0.5 * (bbox[0] + bbox[2]);
    let cy = 0.5 * (bbox[1] + bbox[3]);
    let dlx = (bbox[2] - bbox[0]) / (w as f64);
    let dly = (bbox[3] - bbox[1]) / (h as f64);

    let (ifd_idx, target_rx, target_ry) = if native_preview {
        let full = primary.index.full_res();
        let rx0 = full.pixel_to_crs.a.hypot(full.pixel_to_crs.d);
        let ry0 = full.pixel_to_crs.b.hypot(full.pixel_to_crs.e);
        let target_rx = rx0 * (full.width as f64) / (w as f64);
        let target_ry = ry0 * (full.height as f64) / (h as f64);
        (primary.index.select_ifd(target_rx, target_ry), target_rx, target_ry)
    } else {
        let to_src_crs = |x: f64, y: f64| -> (f64, f64) {
            match dst_crs {
                cogzilla_proj::CrsModel::Epsg3857 => crs.from_3857(x, y),
                cogzilla_proj::CrsModel::Geographic => {
                    let lon = if x > 180.0 { x - 360.0 } else { x };
                    crs.from_lonlat_deg(lon, y)
                }
                other => {
                    let (lon, lat) = other.to_lonlat_deg(x, y);
                    if lon.is_finite() && lat.is_finite() {
                        crs.from_lonlat_deg(lon, lat)
                    } else {
                        (f64::NAN, f64::NAN)
                    }
                }
            }
        };

        // Estimate target CRS resolution to pick optimal overview IFD.
        // Probe bbox center first; if out of CRS domain (e.g. WorldCRS84Quad z=0/1 on a UTM COG >75°
        // from center), fall back to the raster's own center clamped into bbox, then 4 quadrant probes.
        let probe_res = |px: f64, py: f64| -> (f64, f64) {
            let (s0x, s0y) = to_src_crs(px, py);
            let (s1x, s1y) = to_src_crs(px + dlx, py);
            let (s2x, s2y) = to_src_crs(px, py + dly);
            let rx = ((s1x - s0x).powi(2) + (s1y - s0y).powi(2)).sqrt();
            let ry = ((s2x - s0x).powi(2) + (s2y - s0y).powi(2)).sqrt();
            (rx, ry)
        };
        let (mut target_rx, mut target_ry) = probe_res(cx, cy);
        if !target_rx.is_finite() || !target_ry.is_finite() {
            let full = primary.index.full_res();
            let rb = crs.wgs84_bounds(&full.pixel_to_crs, full.gcp_poly.as_deref(), full.width, full.height);
            let (mut rcx_raw, rcy_raw) =
                dst_crs.from_lonlat_deg(0.5 * (rb[0] + rb[2]), 0.5 * (rb[1] + rb[3]));
            if dst_crs.is_geographic()
                && rcx_raw < bbox[0]
                && rcx_raw + 360.0 <= bbox[2]
            {
                rcx_raw += 360.0;
            }
            let rcx = rcx_raw.clamp(bbox[0], bbox[2]);
            let rcy = rcy_raw.clamp(bbox[1], bbox[3]);
            let probes = [
                (rcx, rcy),
                (bbox[0] + 0.25 * (bbox[2] - bbox[0]), bbox[1] + 0.25 * (bbox[3] - bbox[1])),
                (bbox[0] + 0.75 * (bbox[2] - bbox[0]), bbox[1] + 0.25 * (bbox[3] - bbox[1])),
                (bbox[0] + 0.25 * (bbox[2] - bbox[0]), bbox[1] + 0.75 * (bbox[3] - bbox[1])),
                (bbox[0] + 0.75 * (bbox[2] - bbox[0]), bbox[1] + 0.75 * (bbox[3] - bbox[1])),
            ];
            for (px, py) in probes {
                let (rx, ry) = probe_res(px, py);
                if rx.is_finite() && ry.is_finite() && rx > 0.0 && ry > 0.0 {
                    target_rx = rx;
                    target_ry = ry;
                    break;
                }
            }
        }
        (primary.index.select_ifd(target_rx, target_ry), target_rx, target_ry)
    };
    Ok((crs, ifd_idx, dlx, dly, target_rx, target_ry))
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
        if !bbox.iter().all(|v| v.is_finite()) || bbox[1] >= bbox[3] {
            return Err(TilerError::BadRequest(format!(
                "invalid bbox: [{}, {}, {}, {}]",
                bbox[0], bbox[1], bbox[2], bbox[3]
            )));
        }
        // RFC 7946 antimeridian-crossing geographic bboxes use w > e (e.g. [177, -20, -178, -16]);
        // unwrap e into (180, 540] so dlx > 0 and clamp() never sees min > max.
        if dst_crs.is_geographic() && bbox[0] > bbox[2] {
            bbox[2] += 360.0;
        }
        if bbox[0] >= bbox[2] {
            return Err(TilerError::BadRequest(format!(
                "invalid bbox: [{}, {}, {}, {}]",
                bbox[0], bbox[1], bbox[2], bbox[3]
            )));
        }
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
                    kind = crate::helpers::wider_type(kind, st);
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
                    for chunk in plane_bytes.chunks_exact(8) {
                        vals.push(f64::from_le_bytes(chunk.try_into().unwrap()));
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
    let crs = if native_preview && !primary.index.is_georeferenced {
        cogzilla_proj::CrsModel::Geographic
    } else {
        engine.get_or_build_crs(primary)?
    };

    let cx = 0.5 * (bbox[0] + bbox[2]);
    let cy = 0.5 * (bbox[1] + bbox[3]);
    let dlx = (bbox[2] - bbox[0]) / (w as f64);
    let dly = (bbox[3] - bbox[1]) / (h as f64);

    let rpc_ctx = if !native_preview {
        crate::ortho::resolve_cog_rpc(primary, ortho)?
    } else {
        None
    };

    let (ifd_idx, target_rx, target_ry) = if native_preview {
        let full = primary.index.full_res();
        let rx0 = full.pixel_to_crs.a.hypot(full.pixel_to_crs.d);
        let ry0 = full.pixel_to_crs.b.hypot(full.pixel_to_crs.e);
        let target_rx = rx0 * (full.width as f64) / (w as f64);
        let target_ry = ry0 * (full.height as f64) / (h as f64);
        (primary.index.select_ifd(target_rx, target_ry), target_rx, target_ry)
    } else if let Some(ref resolved) = rpc_ctx {
        let (target_rx, target_ry) = crate::ortho::target_deg_res_for_bbox(dst_crs, bbox, w, h);
        let idx = crate::ortho::select_rpc_ifd(&primary.index, &resolved.model, target_rx, target_ry);
        (idx, target_rx, target_ry)
    } else {
        let to_src_crs = |x: f64, y: f64| -> (f64, f64) {
            match dst_crs {
                cogzilla_proj::CrsModel::Epsg3857 => crs.from_3857(x, y),
                cogzilla_proj::CrsModel::Geographic => {
                    let lon = if x > 180.0 { x - 360.0 } else { x };
                    crs.from_lonlat_deg(lon, y)
                }
                other => {
                    let (lon, lat) = other.to_lonlat_deg(x, y);
                    if lon.is_finite() && lat.is_finite() {
                        crs.from_lonlat_deg(lon, lat)
                    } else {
                        (f64::NAN, f64::NAN)
                    }
                }
            }
        };

        // Estimate target CRS resolution to pick optimal overview IFD.
        // Probe bbox center first; if out of CRS domain (e.g. WorldCRS84Quad z=0/1 on a UTM COG >75°
        // from center), fall back to the raster's own center clamped into bbox, then 4 quadrant probes.
        let probe_res = |px: f64, py: f64| -> (f64, f64) {
            let (s0x, s0y) = to_src_crs(px, py);
            let (s1x, s1y) = to_src_crs(px + dlx, py);
            let (s2x, s2y) = to_src_crs(px, py + dly);
            let rx = ((s1x - s0x).powi(2) + (s1y - s0y).powi(2)).sqrt();
            let ry = ((s2x - s0x).powi(2) + (s2y - s0y).powi(2)).sqrt();
            (rx, ry)
        };
        let (mut target_rx, mut target_ry) = probe_res(cx, cy);
        if !target_rx.is_finite() || !target_ry.is_finite() {
            let full = primary.index.full_res();
            let rb = crs.wgs84_bounds(&full.pixel_to_crs, full.gcp_poly.as_deref(), full.width, full.height);
            let (mut rcx_raw, rcy_raw) =
                dst_crs.from_lonlat_deg(0.5 * (rb[0] + rb[2]), 0.5 * (rb[1] + rb[3]));
            if dst_crs.is_geographic()
                && rcx_raw < bbox[0]
                && rcx_raw + 360.0 <= bbox[2]
            {
                rcx_raw += 360.0;
            }
            let rcx = rcx_raw.clamp(bbox[0], bbox[2]);
            let rcy = rcy_raw.clamp(bbox[1], bbox[3]);
            let probes = [
                (rcx, rcy),
                (bbox[0] + 0.25 * (bbox[2] - bbox[0]), bbox[1] + 0.25 * (bbox[3] - bbox[1])),
                (bbox[0] + 0.75 * (bbox[2] - bbox[0]), bbox[1] + 0.25 * (bbox[3] - bbox[1])),
                (bbox[0] + 0.25 * (bbox[2] - bbox[0]), bbox[1] + 0.75 * (bbox[3] - bbox[1])),
                (bbox[0] + 0.75 * (bbox[2] - bbox[0]), bbox[1] + 0.75 * (bbox[3] - bbox[1])),
            ];
            for (px, py) in probes {
                let (rx, ry) = probe_res(px, py);
                if rx.is_finite() && ry.is_finite() && rx > 0.0 && ry > 0.0 {
                    target_rx = rx;
                    target_ry = ry;
                    break;
                }
            }
        }
        (primary.index.select_ifd(target_rx, target_ry), target_rx, target_ry)
    };
    if let Some(pm) = poly_mask {
        pm.check_work_budget(w.saturating_mul(h))?;
    }
    if cogs.len() > 1 && crate::multi_cog::validate_multi_cog_grid(cogs, ifd_idx).is_err() {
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
