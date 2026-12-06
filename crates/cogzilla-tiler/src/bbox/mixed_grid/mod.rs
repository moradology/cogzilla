//! COG-only multi-asset mixed-grid bbox rendering and shared plane evaluation/encoding helpers.
//!
//! Used directly by [`crate::bbox`] for multi-COG requests with differing native grids, and
//! reused by format-polymorphic multi-asset renderers.

pub(crate) mod dem;
mod encode;
pub(crate) mod pansharpen;

use std::future::Future;
use std::sync::Arc;

use bytes::Bytes;
use cogzilla_io::{MaybeSend, MaybeSync, OpenedCog};
use cogzilla_kernel::{
    ColorFormula, ColormapName, CustomColormap, ExprProgram, OutputFormat, ResampleMode,
};
use cogzilla_proj::CrsModel;
use cogzilla_raster::Affine2D;
use cogzilla_zonal::PolygonMask;

use crate::bbox::core::{
    BboxRenderRequest, check_general_affine_render, render_same_grid_bbox_preleased,
    render_same_grid_bbox_with_ortho_and_affine, reserve_multi_asset_planes_working_mem,
};
use crate::block_store::CogBlockStore;
use crate::context::TilerContext;
use crate::error::TilerError;
use crate::ortho::OrthoOptions;
use crate::plan::RenderStyle;

use self::dem::{DemPlaneParams, eval_dem_planes, try_render_all_cog_dem};
use self::encode::{EvaluatedPlanes, VisualEncodeParams, encode_raw_or_npy, encode_visual_rgba};
use self::pansharpen::{PansharpenStripParams, render_pansharpen_strips};

/// Choose which asset index supplies the target native grid (the panchromatic band for
/// pansharpening, otherwise asset `0`).
#[cfg_attr(not(all(feature = "stac", feature = "server-compat")), allow(unreachable_pub))]
pub fn target_grid_asset_index(asset_count: usize, style: &RenderStyle) -> usize {
    if let RenderStyle::Pansharpen {
        bands_1based,
        band_count,
        ..
    } = style
        && asset_count > 1
    {
        let last_idx = usize::from(*band_count).saturating_sub(1).min(4);
        return usize::from(bands_1based[last_idx].saturating_sub(1)).min(asset_count - 1);
    }
    0
}

pub(crate) fn le_bytes_to_f32_vec(raw: &[u8], expected: usize) -> Vec<f32> {
    let mut vals = vec![f32::NAN; expected];
    for (dst, chunk) in vals.iter_mut().zip(raw.chunks_exact(4)) {
        *dst = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    vals
}

#[inline]
pub(crate) fn slot_band_at(asset_bands: Option<&[u16]>, b1: u16) -> u16 {
    asset_bands
        .and_then(|ab| ab.get((b1 - 1) as usize).copied())
        .unwrap_or(1)
}

#[inline]
pub(crate) fn pad_bbox_for_halo(
    bbox: [f64; 4],
    w: usize,
    h: usize,
    halo: usize,
) -> ([f64; 4], usize, usize) {
    let step_x = (bbox[2] - bbox[0]) / (w.max(1) as f64);
    let step_y = (bbox[3] - bbox[1]) / (h.max(1) as f64);
    let pad = [
        bbox[0] - (halo as f64) * step_x,
        bbox[1] - (halo as f64) * step_y,
        bbox[2] + (halo as f64) * step_x,
        bbox[3] + (halo as f64) * step_y,
    ];
    (pad, w + 2 * halo, h + 2 * halo)
}

#[inline]
fn pad_affine_and_bbox(
    bbox: [f64; 4],
    dst_affine: Option<Affine2D>,
    w: usize,
    h: usize,
    halo: usize,
) -> ([f64; 4], Option<Affine2D>, usize, usize) {
    let Some(aff) = dst_affine else {
        let (b, pw, ph) = pad_bbox_for_halo(bbox, w, h, halo);
        return (b, None, pw, ph);
    };
    let (pw, ph) = (w + 2 * halo, h + 2 * halo);
    let (c, f) = aff.forward(-(halo as f64), -(halo as f64));
    let pad_aff = Affine2D { c, f, ..aff };
    let pad_bbox = [(0.0, 0.0), (pw as f64, 0.0), (0.0, ph as f64), (pw as f64, ph as f64)]
        .into_iter()
        .map(|(x, y)| pad_aff.forward(x, y))
        .fold([f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY], |a, (x, y)| {
            [a[0].min(x), a[1].min(y), a[2].max(x), a[3].max(y)]
        });
    (pad_bbox, Some(pad_aff), pw, ph)
}

#[inline]
fn check_slot_dims(w: usize, h: usize, label: &str) -> Result<(), TilerError> {
    let max_dim = crate::reader::MAX_GEOTIFF_RENDER_DIM as usize;
    if w == 0 || h == 0 || w > max_dim || h > max_dim {
        return Err(TilerError::BadRequest(format!(
            "{label} dimensions {w}x{h} must be in 1..={max_dim}"
        )));
    }
    Ok(())
}

#[inline]
pub(crate) fn apply_bool_mask_nan(plane: &mut [f32], keep: &[bool]) {
    for (px, &ok) in plane.iter_mut().zip(keep.iter()) {
        if !ok {
            *px = f32::NAN;
        }
    }
}

#[inline]
pub(crate) fn crop_2d_f32(
    src: &[f32],
    src_w: usize,
    margin: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<f32> {
    let mut out = Vec::with_capacity(dst_w * dst_h);
    for r in 0..dst_h {
        let off = (r + margin) * src_w + margin;
        out.extend_from_slice(&src[off..off + dst_w]);
    }
    out
}

#[inline]
pub(super) fn inv3(rmin: [f32; 3], rmax: [f32; 3]) -> [f32; 3] {
    [
        255.0 / cogzilla_kernel::safe_rescale_denom(rmin[0], rmax[0]),
        255.0 / cogzilla_kernel::safe_rescale_denom(rmin[1], rmax[1]),
        255.0 / cogzilla_kernel::safe_rescale_denom(rmin[2], rmax[2]),
    ]
}

#[inline]
pub(super) fn wrap_raw_or_npy(
    raw: Bytes,
    nb: usize,
    w: usize,
    h: usize,
    format: OutputFormat,
    return_mask: bool,
) -> Result<Bytes, TilerError> {
    if !matches!(
        format,
        OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64
    ) {
        return Ok(raw);
    }
    let shape = crate::buffer::ChwShape::new(nb, h, w);
    let raw_chw = crate::buffer::RawChw::from_f32_bytes(shape, raw)?;
    match format {
        OutputFormat::Npy => Ok(cogzilla_kernel::wrap_raw_f32_as_npy_with_mask(
            raw_chw.into_bytes(),
            nb,
            h as u32,
            w as u32,
            return_mask,
        )),
        OutputFormat::NpyF64 => {
            let vals: Vec<f64> = raw_chw
                .bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f64::from(f32::from_le_bytes(c)))
                .collect();
            Ok(cogzilla_kernel::encode_npy_typed_f64(
                &vals,
                nb,
                h,
                w,
                cogzilla_raster::SampleType::Float64,
                None,
                return_mask,
            ))
        }
        OutputFormat::RawF64 => Ok(raw_chw.widen_f32_to_f64()?.into_bytes()),
        _ => Ok(raw_chw.into_bytes()),
    }
}

pub(crate) fn collect_needed_bands(bands: &RenderStyle, max_b: u16) -> Result<Vec<u16>, TilerError> {
    if let RenderStyle::Pansharpen { band_count, .. } = bands
        && !matches!(band_count, 4 | 5)
    {
        return Err(TilerError::BadRequest(format!(
            "pansharpen requires 4 or 5 bands, got {band_count}"
        )));
    }
    let mut needed: Vec<u16> = Vec::new();
    bands.op_view().try_visit_source_bands(|b| {
        if b == 0 || b > max_b {
            return Err(TilerError::BadRequest(format!(
                "band {b} out of range (dataset has {max_b} assets)"
            )));
        }
        if !needed.contains(&b) {
            needed.push(b);
        }
        Ok(())
    })?;
    Ok(needed)
}

/// Compute native CRS and native bounding box for a COG's full-resolution IFD.
pub(crate) fn cog_native_crs_and_bbox(cog: &OpenedCog) -> Result<(CrsModel, [f64; 4]), TilerError> {
    let crs = CrsModel::from_geo_keys(&cog.index.geo_keys)?;
    Ok((crs, crate::geo::cog_native_epsg_and_bounds(cog).1))
}

/// Parameters for sampling a single asset slot into a `(w * h)` `f32` plane.
#[derive(Debug, Clone, Copy)]
#[cfg_attr(not(feature = "stac"), allow(unreachable_pub))]
pub struct SlotPlaneParams<'a> {
    /// 1-based source band index.
    pub src_band: u16,
    /// Effective bounding box in `eff_crs`.
    pub eff_bbox: [f64; 4],
    /// Effective coordinate reference system.
    pub eff_crs: &'a CrsModel,
    /// Output width in pixels.
    pub w: usize,
    /// Output height in pixels.
    pub h: usize,
    /// Optional polygon mask in `eff_crs`.
    pub poly_mask: Option<&'a PolygonMask>,
    /// Resampling kernel.
    pub resample: ResampleMode,
    /// Optional nodata override.
    pub nodata_override: Option<f64>,
    /// Whether to preserve an alpha mask.
    pub return_mask: bool,
    /// Whether to apply band scale/offset unscaling.
    pub sub_unscale: bool,
    /// Orthorectification options.
    pub ortho: &'a OrthoOptions,
    /// Whether to render directly in native pixel space.
    pub native_preview: bool,
}

/// Parameters for footprint mask resolution across asset slots.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SlotFootprintParams<'a> {
    /// Effective bounding box in `eff_crs`.
    pub eff_bbox: [f64; 4],
    /// Optional non-north-up destination affine (`None` for north-up `eff_bbox`).
    pub dst_affine: Option<Affine2D>,
    /// Effective coordinate reference system.
    pub eff_crs: &'a CrsModel,
    /// Output width in pixels.
    pub w: usize,
    /// Output height in pixels.
    pub h: usize,
    /// Optional polygon mask in `eff_crs`.
    pub poly_mask: Option<&'a PolygonMask>,
    /// Pre-compiled constant-1 mask band style.
    pub mask_band: &'a RenderStyle,
    /// Orthorectification options.
    pub ortho: &'a OrthoOptions,
}

/// How per-slot footprint masks are combined across bands referenced by an expression.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FootprintCombine {
    /// Logical OR across referenced slots.
    Union,
    /// Logical AND across referenced slots.
    #[cfg_attr(not(feature = "stac"), allow(dead_code))]
    Intersection,
}

/// Static-dispatch raster slot source for mixed-grid multi-asset rendering and footprint masking.
///
/// Implemented by [`Arc<OpenedCog>`] (COG-only mixed-grid stacks) and by `StacRasterAsset<Z>`
/// (format-polymorphic COG + Zarr stacks when `feature = "stac"` is enabled), keeping
/// `S: CogBlockStore` independent of any Zarr store type `Z`.
pub(crate) trait AssetSlotSource: MaybeSync {
    /// Return the underlying [`OpenedCog`] when this slot is backed by a COG.
    fn as_cog(&self) -> Option<&Arc<OpenedCog>>;

    /// Native CRS and bounding box for `native_preview` target-grid resolution.
    fn native_crs_and_bbox(&self) -> Result<(CrsModel, [f64; 4]), TilerError>;

    /// Sample one `(w * h)` `f32` plane from this slot, assuming the caller has already
    /// reserved aggregate working memory for the multi-asset request.
    fn sample_plane_preleased<'a, S: CogBlockStore>(
        &'a self,
        ctx: &'a TilerContext<S>,
        params: &'a SlotPlaneParams<'a>,
        complex_mode: Option<cogzilla_raster::ComplexMode>,
        dst_affine: Option<Affine2D>,
    ) -> impl Future<Output = Result<Vec<f32>, TilerError>> + MaybeSend + 'a;

    /// Sample a `(w * h)` boolean footprint validity mask from this slot (pre-leased).
    fn sample_footprint_preleased<'a, S: CogBlockStore>(
        &'a self,
        ctx: &'a TilerContext<S>,
        params: &'a SlotFootprintParams<'a>,
    ) -> impl Future<Output = Result<Vec<bool>, TilerError>> + MaybeSend + 'a;
}

pub(crate) async fn sample_cog_slot_plane_inner<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    cog: &Arc<OpenedCog>,
    p: &SlotPlaneParams<'_>,
    complex_mode: Option<cogzilla_raster::ComplexMode>,
    dst_affine: Option<Affine2D>,
    reserve_working_mem: bool,
) -> Result<Vec<f32>, TilerError> {
    let single_cog = [Arc::clone(cog)];
    let single_band = match complex_mode {
        Some(mode) => RenderStyle::Complex {
            band_1based: p.src_band,
            mode,
            rescale: (0.0, 1.0),
            colormap: ColormapName::Grayscale,
        },
        None => RenderStyle::SingleBand {
            band_1based: p.src_band,
            rescale: (0.0, 1.0),
            colormap: ColormapName::Grayscale,
        },
    };
    check_slot_dims(p.w, p.h, "mixed-grid slot sample")?;
    let req = BboxRenderRequest {
        bbox: p.eff_bbox,
        dst_crs: p.eff_crs,
        native_preview: p.native_preview,
        width: p.w as u32,
        height: p.h as u32,
        poly_mask: p.poly_mask,
        style: &single_band,
        resample: p.resample,
        format: OutputFormat::RawF32,
        nodata_override: p.nodata_override,
        custom_lut: None,
        color_formula: None,
        return_mask: p.return_mask,
        unscale: p.sub_unscale,
        ortho: p.ortho,
    };
    let raw = if reserve_working_mem {
        Box::pin(render_same_grid_bbox_with_ortho_and_affine(ctx, &single_cog, &req, dst_affine))
            .await?
            .0
    } else {
        Box::pin(render_same_grid_bbox_preleased(ctx, &single_cog, &req, dst_affine)).await?
    };
    Ok(le_bytes_to_f32_vec(&raw, p.w * p.h))
}

impl AssetSlotSource for Arc<OpenedCog> {
    fn as_cog(&self) -> Option<&Arc<OpenedCog>> {
        Some(self)
    }

    fn native_crs_and_bbox(&self) -> Result<(CrsModel, [f64; 4]), TilerError> {
        cog_native_crs_and_bbox(self)
    }

    fn sample_plane_preleased<'a, S: CogBlockStore>(
        &'a self,
        ctx: &'a TilerContext<S>,
        params: &'a SlotPlaneParams<'a>,
        complex_mode: Option<cogzilla_raster::ComplexMode>,
        dst_affine: Option<Affine2D>,
    ) -> impl Future<Output = Result<Vec<f32>, TilerError>> + MaybeSend + 'a {
        sample_cog_slot_plane_inner(ctx, self, params, complex_mode, dst_affine, false)
    }

    async fn sample_footprint_preleased<S: CogBlockStore>(
        &self,
        ctx: &TilerContext<S>,
        p: &SlotFootprintParams<'_>,
    ) -> Result<Vec<bool>, TilerError> {
        check_slot_dims(p.w, p.h, "mixed-grid slot footprint")?;
        let single_cog = [Arc::clone(self)];
        let raw = Box::pin(render_same_grid_bbox_preleased(
            ctx,
            &single_cog,
            &BboxRenderRequest {
                bbox: p.eff_bbox,
                dst_crs: p.eff_crs,
                native_preview: false,
                width: p.w as u32,
                height: p.h as u32,
                poly_mask: p.poly_mask,
                style: p.mask_band,
                resample: ResampleMode::Nearest,
                format: OutputFormat::RawF32,
                nodata_override: None,
                custom_lut: None,
                color_formula: None,
                return_mask: false,
                unscale: false,
                ortho: p.ortho,
            },
            p.dst_affine,
        ))
        .await?;
        Ok(raw
            .chunks_exact(4)
            .take(p.w * p.h)
            .map(|c| !f32::from_le_bytes([c[0], c[1], c[2], c[3]]).is_nan())
            .collect())
    }
}

/// Combined slot footprint mask across all bands referenced by `prog`, using
/// [`FootprintCombine::Union`] (OR) or [`FootprintCombine::Intersection`] (AND),
/// with per-slot memoization in `cache`.
pub(crate) async fn resolve_expr_footprint_mask<S: CogBlockStore, A: AssetSlotSource>(
    ctx: &TilerContext<S>,
    slots: &[A],
    prog: &ExprProgram,
    p: &SlotFootprintParams<'_>,
    combine: FootprintCombine,
    cache: &mut Vec<(usize, Vec<bool>)>,
) -> Result<Vec<bool>, TilerError> {
    if slots.is_empty() {
        return Err(TilerError::BadRequest(
            "cannot resolve expression footprint with no assets".into(),
        ));
    }
    let slot_indices: Vec<usize> = if prog.used_bands.is_empty() {
        vec![0]
    } else {
        let mut s = Vec::new();
        for &b in &prog.used_bands {
            if b == 0 || (b as usize) > slots.len() {
                return Err(TilerError::BadRequest(format!(
                    "band {b} out of range (dataset has {} assets)",
                    slots.len()
                )));
            }
            let idx = (b - 1) as usize;
            if !s.contains(&idx) {
                s.push(idx);
            }
        }
        s
    };
    let mut combined = vec![combine == FootprintCombine::Intersection; p.w * p.h];
    for slot in slot_indices {
        let cached_idx = match cache.iter().position(|(k, _)| *k == slot) {
            Some(pos) => pos,
            None => {
                let mask_vec = slots[slot].sample_footprint_preleased(ctx, p).await?;
                cache.push((slot, mask_vec));
                cache.len() - 1
            }
        };
        let mask_vec = &cache[cached_idx].1;
        match combine {
            FootprintCombine::Union => {
                for (dst, &v) in combined.iter_mut().zip(mask_vec.iter()) {
                    *dst |= v;
                }
            }
            FootprintCombine::Intersection => {
                for (dst, &v) in combined.iter_mut().zip(mask_vec.iter()) {
                    *dst &= v;
                }
            }
        }
    }
    Ok(combined)
}

fn collect_all_cogs<A: AssetSlotSource>(slots: &[A]) -> Option<Vec<Arc<OpenedCog>>> {
    slots.iter().map(|s| s.as_cog().cloned()).collect()
}

pub(crate) struct MixedPlanesEncodeParams<'a> {
    pub dem_halo: Option<(cogzilla_raster::DemAlgorithm, usize)>,
    pub halo_poly_keep: Option<&'a [bool]>,
    pub expr_halo: usize,
    pub expr_progs: &'a [ExprProgram],
    pub expr_valid_mask: Option<&'a [bool]>,
    pub expr_rgb_masks: &'a [Option<Vec<bool>>; 3],
    pub expr_multi_masks: &'a [Option<Vec<bool>>],
    pub eff_bbox: [f64; 4],
    pub eff_crs: &'a CrsModel,
    pub w: usize,
    pub h: usize,
    pub format: OutputFormat,
    pub custom_lut: Option<&'a CustomColormap>,
    pub color_formula: Option<&'a ColorFormula>,
    pub return_mask: bool,
}

/// Evaluate derived planes (DEM, terrain math, speckle, halo expressions) and encode into the
/// requested output format (`RawF32`, `Npy`, or RGBA image).
pub(crate) fn evaluate_and_encode_mixed_planes<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    planes: &[(u16, Vec<f32>)],
    bands: &RenderStyle,
    p: &MixedPlanesEncodeParams<'_>,
) -> Result<Bytes, TilerError> {
    let MixedPlanesEncodeParams {
        dem_halo,
        halo_poly_keep,
        expr_halo,
        expr_progs,
        expr_valid_mask,
        expr_rgb_masks,
        expr_multi_masks,
        eff_bbox,
        eff_crs,
        w,
        h,
        format,
        custom_lut,
        color_formula,
        return_mask,
    } = *p;
    let get_plane = |b1: u16| -> &[f32] {
        planes
            .iter()
            .find(|(k, _)| *k == b1)
            .map(|(_, v)| v.as_slice())
            .unwrap_or(&[])
    };

    let (dem_derived, dem_shaded_rgba) = eval_dem_planes(
        bands,
        &get_plane,
        &DemPlaneParams {
            dem_halo,
            dem_poly_keep: dem_halo.and(halo_poly_keep),
            eff_bbox,
            eff_crs,
            w,
            h,
            custom_lut,
        },
    );

    let terrain_math: Option<Vec<f32>> = match bands {
        RenderStyle::Terrain { math: Some(prog), .. } => {
            let inputs: Vec<&[f32]> = prog.used_bands.iter().map(|&b| get_plane(b)).collect();
            let mut vals = vec![0.0f32; inputs.len()];
            Some(
                (0..w * h)
                    .map(|i| {
                        for (v, plane) in vals.iter_mut().zip(&inputs) {
                            *v = plane[i];
                        }
                        if vals.iter().any(|v| v.is_nan()) {
                            f32::NAN
                        } else {
                            cogzilla_kernel::band_math_nan_to_num(prog.eval(&vals))
                        }
                    })
                    .collect(),
            )
        }
        _ => None,
    };

    let speckle_outputs: Option<Vec<Vec<f32>>> = match bands {
        RenderStyle::Speckle { bands_1based, post, .. } => {
            let input_planes: Vec<Vec<f32>> =
                bands_1based.iter().map(|&b1| get_plane(b1).to_vec()).collect();
            Some(match post {
                Some(expr) => cogzilla_kernel::apply_speckle_post_planes(&input_planes, *expr, false),
                None => input_planes,
            })
        }
        RenderStyle::ComplexCoherence { .. } => Some(vec![get_plane(0).to_vec()]),
        _ => None,
    };

    let custom_expr_halo_outs: Option<Vec<Vec<f32>>> = if expr_halo > 0 && !expr_progs.is_empty() {
        let pw = w + 2 * expr_halo;
        Some(
            expr_progs
                .iter()
                .enumerate()
                .map(|(i, prog)| {
                    let hp = prog.halo_pixels();
                    let (fw, fh) = (w + 2 * hp, h + 2 * hp);
                    let mut out_plane = vec![f32::NAN; w * h];
                    if hp == expr_halo {
                        let p_refs: Vec<&[f32]> =
                            prog.used_bands.iter().map(|&b| get_plane(b)).collect();
                        prog.eval_plane_with_halo(&p_refs, fw, fh, &mut out_plane);
                    } else {
                        let margin = expr_halo - hp;
                        let cropped: Vec<Vec<f32>> = prog
                            .used_bands
                            .iter()
                            .map(|&b| crop_2d_f32(get_plane(b), pw, margin, fw, fh))
                            .collect();
                        let p_refs: Vec<&[f32]> = cropped.iter().map(Vec::as_slice).collect();
                        prog.eval_plane_with_halo(&p_refs, fw, fh, &mut out_plane);
                    }
                    let valid_mask = match bands {
                        RenderStyle::ExprVm { .. } => expr_valid_mask,
                        RenderStyle::ExprRgb { .. } => expr_rgb_masks[i].as_deref(),
                        RenderStyle::ExprMulti { .. } => {
                            expr_multi_masks.get(i).and_then(|m| m.as_deref())
                        }
                        _ => None,
                    };
                    if let Some(m) = valid_mask {
                        apply_bool_mask_nan(&mut out_plane, m);
                    }
                    if let Some(keep) = halo_poly_keep {
                        apply_bool_mask_nan(&mut out_plane, keep);
                    }
                    out_plane
                })
                .collect(),
        )
    } else {
        None
    };

    let ev = EvaluatedPlanes {
        planes,
        dem_derived: dem_derived.as_deref(),
        dem_shaded_rgba: dem_shaded_rgba.as_deref(),
        terrain_math: terrain_math.as_deref(),
        speckle_outputs: speckle_outputs.as_deref(),
        custom_expr_halo_outs: custom_expr_halo_outs.as_deref(),
        expr_valid_mask,
        expr_rgb_masks,
        expr_multi_masks,
    };

    if matches!(
        format,
        OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64
    ) {
        return encode_raw_or_npy(ctx, bands, &ev, w, h, format, return_mask);
    }

    encode_visual_rgba(
        ctx,
        bands,
        &ev,
        &VisualEncodeParams {
            w,
            h,
            format,
            custom_lut,
            color_formula,
            return_mask,
        },
    )
}

/// Exact `f64` data path for unstyled `.npy` / `.tif` requests (`NpyF64` / `RawF64`) over
/// multi-COG or per-slot band-remapped stacks (`slot_bands` / `asset_bands`), bypassing `f32`
/// quantization while honoring each slot's actual 1-based band index (#1273).
pub(crate) async fn try_render_exact_f64_multi_cog_bbox<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    req: &BboxRenderRequest<'_>,
    asset_bands: Option<&[u16]>,
) -> Result<Option<Bytes>, TilerError> {
    if cogs.is_empty()
        || (req.unscale && req.format != OutputFormat::RawF64)
        || req.color_formula.is_some()
        || !crate::output::select::supports_exact_f64_resample(req.resample)
        || !matches!(req.format, OutputFormat::RawF64 | OutputFormat::NpyF64)
    {
        return Ok(None);
    }
    let Some(bands_1based) = req.style.direct_band_indices() else {
        return Ok(None);
    };
    for &b1 in bands_1based {
        if b1 == 0 || (b1 as usize) > cogs.len() {
            return Err(TilerError::BadRequest(format!(
                "band {b1} out of range (dataset has {} assets)",
                cogs.len()
            )));
        }
    }

    let (w_u32, h_u32) = (req.width, req.height);
    let (w_us, h_us) = (w_u32 as usize, h_u32 as usize);
    check_slot_dims(w_us, h_us, "exact f64 multi-asset render")?;
    let n_px = w_us * h_us;

    let grid_idx = target_grid_asset_index(cogs.len(), req.style);
    let native_crs_owned;
    let (eff_bbox, eff_crs) = if req.native_preview {
        let (crs, native_bbox) = cog_native_crs_and_bbox(&cogs[grid_idx])?;
        native_crs_owned = crs;
        (native_bbox, &native_crs_owned)
    } else {
        (req.bbox, req.dst_crs)
    };
    let use_native = req.native_preview
        && (cogs.len() == 1 || crate::bbox::grid::cogs_share_base_grid(cogs));

    let exact = crate::exact_f64::ExactF64RenderRequest {
        bbox: eff_bbox,
        dst_crs: eff_crs,
        native_preview: use_native,
        width: w_u32,
        height: h_u32,
        poly_mask: req.poly_mask,
        bands_1based,
        resample: req.resample,
        nodata_override: req.nodata_override,
        unscale: req.unscale,
        out_kind: crate::exact_f64::exact_output_kind(cogs, bands_1based),
        return_mask: req.return_mask,
        as_raw_f64: req.format == OutputFormat::RawF64,
        allow_empty: cogs.len() > 1,
        ortho: req.ortho,
    };
    // Include the validity slot for exact integer planes and the two f64 coordinate maps.
    let sample_bytes = if exact.integer_planes() { size_of::<Option<i64>>() } else { 8 };
    let mixed_est_bytes = cogzilla_raster::checked_working_bytes(&[bands_1based.len(), n_px, sample_bytes])
        .and_then(|b| b.checked_add((n_px as u64).saturating_mul(16)))
        .ok_or_else(|| {
            TilerError::Work(ctx.working_mem.reject_too_large_at(
                cogzilla_raster::WorkingMemorySite::MixedGridBbox,
                u64::MAX,
            ))
        })?;
    let _mixed_lease = if mixed_est_bytes > crate::context::WORKING_MEM_RESERVE_THRESHOLD {
        ctx.working_mem
            .try_acquire_at(cogzilla_raster::WorkingMemorySite::MixedGridBbox, mixed_est_bytes)?
    } else {
        cogzilla_raster::WorkingMemoryLease::inert()
    };

    let slots: Vec<_> =
        bands_1based.iter().map(|&b| ((b - 1) as usize, slot_band_at(asset_bands, b))).collect();
    crate::exact_f64::render_exact_stack(ctx, cogs, &slots, exact, true).await.map(Some)
}

fn ground_step_x(bbox: [f64; 4], crs: &CrsModel, width: usize) -> f64 {
    let step = (bbox[2] - bbox[0]).abs() / width.max(1) as f64;
    let y = 0.5 * (bbox[1] + bbox[3]);
    if crs.is_geographic() {
        step * cogzilla_proj::Ellipsoid::WGS84.meters_per_degree(y).0
    } else if crs.is_web_mercator() {
        step * cogzilla_proj::mercator_cos_lat(y)
    } else {
        let x = 0.5 * (bbox[0] + bbox[2]);
        let (lon0, lat0) = crs.to_lonlat_deg(x - 0.5 * step, y);
        let (lon1, lat1) = crs.to_lonlat_deg(x + 0.5 * step, y);
        cogzilla_proj::geodesic_inverse(lon0, lat0, lon1, lat1).distance_m
    }
}

/// Render a multi-COG bbox request when input COGs do not share the same native grid.
#[cfg_attr(not(all(feature = "stac", feature = "server-compat")), allow(unreachable_pub))]
#[cfg_attr(not(any(feature = "stac", feature = "mosaic")), allow(dead_code))]
pub async fn render_mixed_grid_bbox_with_ortho<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    req: &BboxRenderRequest<'_>,
    asset_bands: Option<&[u16]>,
) -> Result<Bytes, TilerError> {
    render_asset_slots_bbox_with_ortho(ctx, cogs, req, asset_bands).await
}

/// Shared mixed-grid multi-asset bbox renderer over any static-dispatch [`AssetSlotSource`]
/// slice (`Arc<OpenedCog>` or `StacRasterAsset<Z>`), clamping legacy bbox dimensions to `1..=4096`.
#[cfg_attr(not(any(feature = "stac", feature = "mosaic")), allow(dead_code))]
pub(crate) async fn render_asset_slots_bbox_with_ortho<S: CogBlockStore, A: AssetSlotSource>(
    ctx: &TilerContext<S>,
    slots: &[A],
    req: &BboxRenderRequest<'_>,
    asset_bands: Option<&[u16]>,
) -> Result<Bytes, TilerError> {
    let clamped = BboxRenderRequest {
        width: req.width.clamp(1, crate::reader::MAX_GEOTIFF_RENDER_DIM),
        height: req.height.clamp(1, crate::reader::MAX_GEOTIFF_RENDER_DIM),
        ..*req
    };
    render_asset_slots_bbox_with_ortho_and_affine(ctx, slots, &clamped, asset_bands, None).await
}

/// Shared mixed-grid multi-asset renderer over any static-dispatch [`AssetSlotSource`] slice,
/// honoring an explicit `dst_affine` (from [`crate::plan::grid::ValidatedGrid::general_affine`])
/// and rejecting out-of-range dimensions instead of clamping.
pub(crate) async fn render_asset_slots_bbox_with_ortho_and_affine<
    S: CogBlockStore,
    A: AssetSlotSource,
>(
    ctx: &TilerContext<S>,
    slots: &[A],
    req: &BboxRenderRequest<'_>,
    asset_bands: Option<&[u16]>,
    dst_affine: Option<Affine2D>,
) -> Result<Bytes, TilerError> {
    let BboxRenderRequest {
        bbox,
        dst_crs,
        native_preview,
        width,
        height,
        poly_mask,
        style: bands,
        resample,
        format,
        nodata_override,
        custom_lut,
        color_formula,
        return_mask,
        unscale,
        ortho,
    } = *req;
    let (w, h) = (width as usize, height as usize);
    check_slot_dims(w, h, "mixed-grid render")?;
    if let Some(pm) = poly_mask {
        pm.check_work_budget(w.saturating_mul(h))
            .map_err(|e| TilerError::PayloadTooLarge(e.to_string()))?;
    }

    if let RenderStyle::Dem {
        math: Some(prog), ..
    } = bands
        && prog.used_bands.is_empty()
    {
        return Err(TilerError::BadRequest(
            "a terrain algorithm's expression must read a band".into(),
        ));
    }

    let slot_affine = if native_preview && !slots.is_empty() {
        None
    } else {
        dst_affine
    };
    if let Some(aff) = slot_affine {
        if slots.iter().any(|s| s.as_cog().is_none()) {
            return Err(TilerError::NotImplemented(
                "non-north-up GeoBox requires all-COG assets".into(),
            ));
        }
        let has_wide = slots
            .iter()
            .any(|s| s.as_cog().is_some_and(|c| c.index.full_res().sample_type.needs_f64()));
        check_general_affine_render(aff, req, has_wide)?;
    }

    if slot_affine.is_none()
        && matches!(bands, RenderStyle::Dem { algorithm, .. }
            if !matches!(algorithm, cogzilla_kernel::DemAlgorithm::Tpi { radius_m: Some(_), .. }))
        && let Some(cogs) = collect_all_cogs(slots)
        && let Some(bytes) = try_render_all_cog_dem(ctx, &cogs, req, asset_bands).await?
    {
        return Ok(bytes);
    }

    if slot_affine.is_none()
        && matches!(format, OutputFormat::RawF64 | OutputFormat::NpyF64)
        && let Some(cogs) = collect_all_cogs(slots)
        && let Some(bytes) = try_render_exact_f64_multi_cog_bbox(ctx, &cogs, req, asset_bands).await?
    {
        return Ok(bytes);
    }

    let grid_idx = target_grid_asset_index(slots.len(), bands);
    let native_crs_owned;
    let (eff_bbox, eff_crs) = if native_preview && !slots.is_empty() {
        let (crs, native_bbox) = slots[grid_idx].native_crs_and_bbox()?;
        native_crs_owned = crs;
        (native_bbox, &native_crs_owned)
    } else {
        (bbox, dst_crs)
    };

    let needed = collect_needed_bands(bands, slots.len() as u16)?;

    if let RenderStyle::Pansharpen {
        bands_1based, band_count, params, ms_resample, rescale_min, rescale_max,
    } = bands
    {
        let Some(cogs) = collect_all_cogs(slots) else {
            return Err(TilerError::BadRequest("pansharpen algorithm requires COG assets".into()));
        };
        return render_pansharpen_strips(
            ctx,
            &cogs,
            &PansharpenStripParams {
                ortho,
                asset_bands,
                eff_bbox,
                eff_crs,
                w,
                h,
                poly_mask,
                bands_1based,
                band_count: *band_count,
                params,
                ms_resample: *ms_resample,
                pan_resample: resample,
                rescale_min: *rescale_min,
                rescale_max: *rescale_max,
                format,
                nodata_override,
                color_formula,
                return_mask,
                unscale,
            },
        )
        .await;
    }

    let sub_unscale = unscale
        && (bands.needs_source_unscale(format)
            || custom_lut.is_some_and(CustomColormap::uses_direct_lookup));
    let mut planes: Vec<(u16, Vec<f32>)> = Vec::with_capacity(needed.len());
    let slot_complex_mode = match bands {
        RenderStyle::Complex { mode, .. } => Some(*mode),
        _ => None,
    };
    let speckle_cfg = match bands {
        RenderStyle::Speckle { algorithm, post, .. } => {
            let filter_alg = if post.is_some() && algorithm.to_db() {
                algorithm.with_to_db(false)
            } else {
                *algorithm
            };
            Some((algorithm.halo_pixels(), filter_alg))
        }
        _ => None,
    };
    let dem_halo = match bands {
        RenderStyle::Dem { algorithm, .. } => {
            let resolved =
                if matches!(algorithm, cogzilla_kernel::DemAlgorithm::Tpi { radius_m: Some(_), .. }) {
                    algorithm.resolve_for_pixel_size(ground_step_x(eff_bbox, eff_crs, w))
                } else {
                    *algorithm
                };
            Some((resolved, resolved.halo_pixels().max(1) as usize))
        }
        _ => None,
    };
    let expr_halo = match bands {
        RenderStyle::ExprVm { .. }
        | RenderStyle::ExprRgb { .. }
        | RenderStyle::ExprMulti { .. } => bands.halo_out_px(),
        _ => 0,
    };
    let spatial_halo = speckle_cfg.map_or(expr_halo, |(h, _)| h);
    let any_halo = spatial_halo.max(dem_halo.map_or(0, |(_, h)| h));
    let halo_poly_keep = (any_halo > 0)
        .then(|| poly_mask.map(|pm| pm.rasterize_all_touched(w, h, eff_bbox, eff_crs)))
        .flatten();

    // Reserve aggregate working memory once at the request level before per-asset sub-renders
    // so multi-asset requests exceeding the budget fail fast with `TooLarge` (413) instead of
    // self-contending into retryable `Busy` (503) (#1759).
    let (est_w, est_h, est_planes) = if let RenderStyle::ComplexCoherence { window, .. } = bands {
        let halo = usize::from(*window) / 2;
        (w + 2 * halo, h + 2 * halo, 4)
    } else if any_halo > 0 {
        (w + 2 * any_halo, h + 2 * any_halo, needed.len())
    } else {
        (w, h, needed.len())
    };
    check_slot_dims(est_w, est_h, "mixed-grid padded slot")?;
    let _req_lease = reserve_multi_asset_planes_working_mem(
        &ctx.working_mem,
        est_w,
        est_h,
        est_planes,
    )?;

    if let RenderStyle::ComplexCoherence { bands_1based, window, .. } = bands {
        let halo = usize::from(*window) / 2;
        let (pad_bbox, pad_aff, pw, ph) = pad_affine_and_bbox(eff_bbox, slot_affine, w, h, halo);
        let comp_pairs: Vec<(Vec<f32>, Vec<f32>)> = futures_util::future::try_join_all(
            bands_1based.iter().map(|&b1| async move {
                let src_band = slot_band_at(asset_bands, b1);
                let slot = &slots[(b1 - 1) as usize];
                let slot_params = SlotPlaneParams {
                    src_band,
                    eff_bbox: pad_bbox,
                    eff_crs,
                    w: pw,
                    h: ph,
                    poly_mask: None,
                    resample,
                    nodata_override,
                    return_mask,
                    sub_unscale,
                    ortho,
                    native_preview: false,
                };
                let (re, im) = futures_util::future::try_join(
                    slot.sample_plane_preleased(
                        ctx,
                        &slot_params,
                        Some(cogzilla_raster::ComplexMode::Real),
                        pad_aff,
                    ),
                    slot.sample_plane_preleased(
                        ctx,
                        &slot_params,
                        Some(cogzilla_raster::ComplexMode::Imag),
                        pad_aff,
                    ),
                )
                .await?;
                Ok::<_, TilerError>((re, im))
            }),
        )
        .await?;
        let mut coh = cogzilla_kernel::eval_coherence_plane(
            &comp_pairs[0].0, &comp_pairs[0].1, &comp_pairs[1].0, &comp_pairs[1].1, w, h, halo,
        );
        if let Some(pm) = poly_mask {
            apply_bool_mask_nan(&mut coh, &pm.rasterize_all_touched(w, h, eff_bbox, eff_crs));
        }
        planes.push((0, coh));
    } else {
        let (sample_bbox, sample_aff, sw, sh) = if any_halo > 0 {
            pad_affine_and_bbox(eff_bbox, slot_affine, w, h, any_halo)
        } else {
            (eff_bbox, slot_affine, w, h)
        };
        let fetched: Vec<(u16, Vec<f32>)> = futures_util::future::try_join_all(
            needed.iter().map(|&b1| {
                let halo_poly_keep = halo_poly_keep.as_ref();
                async move {
                    let slot = &slots[(b1 - 1) as usize];
                    let params = SlotPlaneParams {
                        src_band: slot_band_at(asset_bands, b1),
                        eff_bbox: sample_bbox,
                        eff_crs,
                        w: sw,
                        h: sh,
                        poly_mask: if any_halo > 0 { None } else { poly_mask },
                        resample,
                        nodata_override,
                        return_mask,
                        sub_unscale,
                        ortho,
                        native_preview: any_halo == 0 && native_preview && slots.len() == 1,
                    };
                    let mut vals = slot
                        .sample_plane_preleased(
                            ctx,
                            &params,
                            if any_halo > 0 { None } else { slot_complex_mode },
                            sample_aff,
                        )
                        .await?;
                    if let Some((_, filter_alg)) = speckle_cfg {
                        vals = cogzilla_kernel::speckle_filter_plane(&vals, w, h, filter_alg);
                        if let Some(keep) = halo_poly_keep {
                            apply_bool_mask_nan(&mut vals, keep);
                        }
                    }
                    Ok::<_, TilerError>((b1, vals))
                }
            }),
        )
        .await?;
        planes.extend(fetched);
    }

    let prog_needs_mask = |p: &ExprProgram| p.used_bands.is_empty() || p.contains_where();
    let mut expr_valid_mask: Option<Vec<bool>> = None;
    let mut expr_rgb_masks: [Option<Vec<bool>>; 3] = [None, None, None];
    let mut expr_multi_masks: Vec<Option<Vec<bool>>> = Vec::new();
    let expr_progs: &[ExprProgram] = match bands {
        RenderStyle::ExprVm { prog, .. } => std::slice::from_ref(prog),
        RenderStyle::ExprRgb { progs, .. } => progs.as_slice(),
        RenderStyle::ExprMulti { progs } => progs.as_slice(),
        _ => &[],
    };
    if expr_progs.iter().any(prog_needs_mask) {
        let mut single_slot_masks: Vec<(usize, Vec<bool>)> = Vec::new();
        let mask_band = RenderStyle::ExprVm {
            prog: ExprProgram::compile("1").map_err(TilerError::BadRequest)?,
            rescale: (0.0, 1.0),
            colormap: ColormapName::Grayscale,
        };
        let mut resolved = Vec::with_capacity(expr_progs.len());
        let fp_params = SlotFootprintParams {
            eff_bbox,
            dst_affine: slot_affine,
            eff_crs,
            w,
            h,
            poly_mask,
            mask_band: &mask_band,
            ortho,
        };
        for prog in expr_progs {
            if prog_needs_mask(prog) {
                resolved.push(Some(
                    resolve_expr_footprint_mask(
                        ctx,
                        slots,
                        prog,
                        &fp_params,
                        FootprintCombine::Union,
                        &mut single_slot_masks,
                    )
                    .await?,
                ));
            } else {
                resolved.push(None);
            }
        }
        match bands {
            RenderStyle::ExprVm { .. } => expr_valid_mask = resolved.into_iter().next().flatten(),
            RenderStyle::ExprRgb { .. } => {
                for (dst, src) in expr_rgb_masks.iter_mut().zip(resolved) {
                    *dst = src;
                }
            }
            RenderStyle::ExprMulti { .. } => expr_multi_masks = resolved,
            _ => {}
        }
    }

    evaluate_and_encode_mixed_planes(
        ctx,
        &planes,
        bands,
        &MixedPlanesEncodeParams {
            dem_halo,
            halo_poly_keep: halo_poly_keep.as_deref(),
            expr_halo,
            expr_progs,
            expr_valid_mask: expr_valid_mask.as_deref(),
            expr_rgb_masks: &expr_rgb_masks,
            expr_multi_masks: &expr_multi_masks,
            eff_bbox,
            eff_crs,
            w,
            h,
            format,
            custom_lut,
            color_formula,
            return_mask,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_io::MemoryByteStore;
    use cogzilla_kernel::{
        DemAlgorithm, LuptonParams, PansharpenMethod, PansharpenParams, SpeckleAlgorithm,
        SpectralExpr,
    };
    use cogzilla_raster::{ComplexMode, SampleType};
    use cogzilla_tiff::geotiff::{
        GeoTiffGridSpec, GeoTiffWriteOptions, write_geotiff_typed_f32_chw_with_options,
    };

    use crate::plan::{ContourExtractSpec, VectorExtractMode};

    fn make_const_cog_bytes(w: u32, h: u32, bbox: [f64; 4], val: f32) -> Vec<u8> {
        let mut raw = Vec::with_capacity((w * h * 4) as usize);
        for _ in 0..(w * h) {
            raw.extend_from_slice(&val.to_le_bytes());
        }
        write_geotiff_typed_f32_chw_with_options(
            &raw,
            SampleType::Float32,
            None,
            None,
            |v| v,
            GeoTiffGridSpec {
                width: w,
                height: h,
                bbox,
                epsg: 4326,
                return_mask: false,
                options: GeoTiffWriteOptions::default(),
            },
        )
        .to_vec()
    }

    async fn setup_mixed_cogs() -> (
        TilerContext<MemoryByteStore>,
        Arc<OpenedCog>,
        Arc<OpenedCog>,
        Arc<OpenedCog>,
        Arc<OpenedCog>,
    ) {
        let store = MemoryByteStore::new();
        // Deliberately differing native resolutions over the same geographic extent [0, 0, 8, 8]
        store.insert("mem://mg_b1.tif", make_const_cog_bytes(8, 8, [0.0, 0.0, 8.0, 8.0], 10.0));
        store.insert("mem://mg_b2.tif", make_const_cog_bytes(4, 4, [0.0, 0.0, 8.0, 8.0], 30.0));
        store.insert("mem://mg_b3.tif", make_const_cog_bytes(4, 4, [0.0, 0.0, 8.0, 8.0], 50.0));
        store.insert("mem://mg_pan.tif", make_const_cog_bytes(8, 8, [0.0, 0.0, 8.0, 8.0], 40.0));
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let c1 = ctx.open_cog("mem://mg_b1.tif").await.unwrap();
        let c2 = ctx.open_cog("mem://mg_b2.tif").await.unwrap();
        let c3 = ctx.open_cog("mem://mg_b3.tif").await.unwrap();
        let c4 = ctx.open_cog("mem://mg_pan.tif").await.unwrap();
        (ctx, c1, c2, c3, c4)
    }

    #[tokio::test]
    async fn tpi_radius_uses_ground_metres_in_web_mercator() {
        let crs = CrsModel::Epsg3857;
        let (_, y) = crs.from_lonlat_deg(0., 60.);
        let store = MemoryByteStore::new();
        store.insert(
            "mem://tpi",
            cogzilla_tiff::fixture::GeoTiffBuilder::new(5, 5)
                .bounds([-250., y - 250., 250., y + 250.])
                .epsg(3857)
                .build_f32_fn(1, |_, x, y| if x == 0 || y == 0 || x == 4 || y == 4 { 9. } else { 0. }),
        );
        let ctx = TilerContext::new(store, 1024 * 1024);
        let cogs = [ctx.open_cog("mem://tpi").await.unwrap()];
        let style = RenderStyle::Dem {
            band_1based: 1,
            rescale: (-10., 10.),
            colormap: cogzilla_kernel::ColormapName::Grayscale,
            algorithm: cogzilla_kernel::DemAlgorithm::Tpi {
                radius: 1,
                radius_m: Some(100.),
                normalize: false,
            },
            math: None,
        };
        let req = BboxRenderRequest {
            bbox: [-50., y - 50., 50., y + 50.],
            dst_crs: &crs,
            native_preview: false,
            width: 1,
            height: 1,
            poly_mask: None,
            style: &style,
            resample: ResampleMode::Nearest,
            format: OutputFormat::RawF32,
            nodata_override: None,
            custom_lut: None,
            color_formula: None,
            return_mask: false,
            unscale: false,
            ortho: &Default::default(),
        };
        let raw = render_mixed_grid_bbox_with_ortho(&ctx, &cogs, &req, None).await.unwrap();
        assert_eq!(le_bytes_to_f32_vec(&raw, 1), [-6.]);
    }

    #[test]
    fn target_grid_asset_index_selects_pan_band_or_zero() {
        let single = RenderStyle::SingleBand {
            band_1based: 2,
            rescale: (0.0, 1.0),
            colormap: ColormapName::Grayscale,
        };
        assert_eq!(target_grid_asset_index(4, &single), 0);

        let pan4 = RenderStyle::Pansharpen {
            bands_1based: [1, 2, 3, 4, 0],
            band_count: 4,
            params: PansharpenParams::default(),
            ms_resample: ResampleMode::Bilinear,
            rescale_min: [0.0; 3],
            rescale_max: [100.0; 3],
        };
        assert_eq!(target_grid_asset_index(1, &pan4), 0);
        assert_eq!(target_grid_asset_index(4, &pan4), 3);
        // Clamped to asset_count - 1 when pan index exceeds asset count
        assert_eq!(target_grid_asset_index(2, &pan4), 1);

        let pan5 = RenderStyle::Pansharpen {
            bands_1based: [1, 2, 3, 4, 5],
            band_count: 5,
            params: PansharpenParams {
                method: PansharpenMethod::Brovey,
                weights: [0.25; 4],
                has_nir: true,
                hpm_ratio: 2.0,
            },
            ms_resample: ResampleMode::Bilinear,
            rescale_min: [0.0; 3],
            rescale_max: [100.0; 3],
        };
        assert_eq!(target_grid_asset_index(5, &pan5), 4);
    }

    #[test]
    fn pure_array_bbox_mask_crop_and_wrap_helpers() {
        // le_bytes_to_f32_vec: exact, short (NaN-padded), long (truncated), trailing bytes
        let mut raw = Vec::new();
        raw.extend_from_slice(&1.5f32.to_le_bytes());
        raw.extend_from_slice(&(-2.25f32).to_le_bytes());
        raw.push(0xAA); // trailing incomplete byte ignored
        let v_short = le_bytes_to_f32_vec(&raw, 3);
        assert_eq!(v_short.len(), 3);
        assert_eq!(v_short[0], 1.5);
        assert_eq!(v_short[1], -2.25);
        assert!(v_short[2].is_nan());
        let v_trunc = le_bytes_to_f32_vec(&raw, 1);
        assert_eq!(v_trunc, vec![1.5]);

        // slot_band_at
        assert_eq!(slot_band_at(None, 1), 1);
        assert_eq!(slot_band_at(Some(&[3, 5]), 1), 3);
        assert_eq!(slot_band_at(Some(&[3, 5]), 2), 5);
        assert_eq!(slot_band_at(Some(&[3, 5]), 4), 1);

        // pad_bbox_for_halo
        let (pb, pw, ph) = pad_bbox_for_halo([10.0, 20.0, 18.0, 24.0], 4, 2, 1);
        assert_eq!((pw, ph), (6, 4));
        assert_eq!(pb, [8.0, 18.0, 20.0, 26.0]);
        let (pb0, pw0, ph0) = pad_bbox_for_halo([0.0, 0.0, 4.0, 4.0], 4, 4, 0);
        assert_eq!((pb0, pw0, ph0), ([0.0, 0.0, 4.0, 4.0], 4, 4));

        // apply_bool_mask_nan
        let mut plane = vec![1.0, 2.0, 3.0, 4.0];
        apply_bool_mask_nan(&mut plane, &[true, false, true, false]);
        assert_eq!(plane[0], 1.0);
        assert!(plane[1].is_nan());
        assert_eq!(plane[2], 3.0);
        assert!(plane[3].is_nan());

        // crop_2d_f32: 4x4 grid with margin=1 -> 2x2 center [5, 6, 9, 10]
        let grid: Vec<f32> = (0..16).map(|i| i as f32).collect();
        assert_eq!(crop_2d_f32(&grid, 4, 1, 2, 2), vec![5.0, 6.0, 9.0, 10.0]);
        assert_eq!(crop_2d_f32(&grid, 4, 0, 2, 2), vec![0.0, 1.0, 4.0, 5.0]);

        // inv3: normal and degenerate zero-span
        let inv = inv3([0.0, 10.0, 5.0], [255.0, 110.0, 5.0]);
        assert!((inv[0] - 1.0).abs() < 1e-6);
        assert!((inv[1] - 2.55).abs() < 1e-5);
        assert!(inv[2].is_finite() && inv[2] > 0.0);

        // wrap_raw_or_npy
        let raw_f32 = Bytes::from_iter(
            [1.0f32, 2.5, -3.0, 4.0]
                .into_iter()
                .flat_map(f32::to_le_bytes),
        );
        assert_eq!(
            wrap_raw_or_npy(raw_f32.clone(), 1, 2, 2, OutputFormat::RawF32, false).unwrap(),
            raw_f32
        );
        let raw_f64 =
            wrap_raw_or_npy(raw_f32.clone(), 1, 2, 2, OutputFormat::RawF64, false).unwrap();
        assert_eq!(raw_f64.len(), 32);
        let f64_vals: Vec<f64> = raw_f64
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&c| f64::from_le_bytes(c))
            .collect();
        assert_eq!(f64_vals, vec![1.0, 2.5, -3.0, 4.0]);

        let npy = wrap_raw_or_npy(raw_f32.clone(), 1, 2, 2, OutputFormat::Npy, false).unwrap();
        assert!(npy.starts_with(b"\x93NUMPY"));
        let npy_f64 = wrap_raw_or_npy(raw_f32.clone(), 1, 2, 2, OutputFormat::NpyF64, false).unwrap();
        assert!(npy_f64.starts_with(b"\x93NUMPY"));
        assert!(
            wrap_raw_or_npy(raw_f32.slice(..8), 1, 2, 2, OutputFormat::RawF64, false).is_err(),
            "mismatched CHW byte length must return an error"
        );
    }

    #[test]
    fn collect_needed_bands_covers_all_styles_dedup_and_bounds() {
        let p_b2_b1 = ExprProgram::compile("b2 + b1").unwrap();
        let p_b3 = ExprProgram::compile("b3 * 2").unwrap();

        assert_eq!(
            collect_needed_bands(
                &RenderStyle::SingleBand {
                    band_1based: 2,
                    rescale: (0.0, 1.0),
                    colormap: ColormapName::Grayscale,
                },
                3
            )
            .unwrap(),
            vec![2]
        );
        assert_eq!(
            collect_needed_bands(
                &RenderStyle::Rgb {
                    bands_1based: [3, 1, 3],
                    rescale_min: [0.0; 3],
                    rescale_max: [1.0; 3],
                },
                3
            )
            .unwrap(),
            vec![3, 1]
        );
        assert_eq!(
            collect_needed_bands(
                &RenderStyle::LuptonRgb {
                    bands_1based: [2, 3, 1],
                    params: LuptonParams::default(),
                },
                3
            )
            .unwrap(),
            vec![2, 3, 1]
        );
        // Spectral NormalizedDiff requires 2 bands -> ignores slots 2 and 3 even if out of range
        assert_eq!(
            collect_needed_bands(
                &RenderStyle::Spectral {
                    expr: SpectralExpr::NormalizedDiff,
                    bands_1based: [2, 1, 99, 99],
                    rescale: (-1.0, 1.0),
                    colormap: ColormapName::Viridis,
                },
                2
            )
            .unwrap(),
            vec![2, 1]
        );
        assert_eq!(
            collect_needed_bands(
                &RenderStyle::SarRgb {
                    bands_1based: [1, 2],
                    rescale_min: [0.0; 3],
                    rescale_max: [1.0; 3],
                },
                2
            )
            .unwrap(),
            vec![1, 2]
        );
        assert_eq!(
            collect_needed_bands(
                &RenderStyle::Complex {
                    band_1based: 2,
                    mode: ComplexMode::Amplitude,
                    rescale: (0.0, 1.0),
                    colormap: ColormapName::Grayscale,
                },
                2
            )
            .unwrap(),
            vec![2]
        );
        assert_eq!(
            collect_needed_bands(
                &RenderStyle::ComplexCoherence {
                    bands_1based: [1, 2],
                    window: 3,
                    rescale: (0.0, 1.0),
                    colormap: ColormapName::Grayscale,
                },
                2
            )
            .unwrap(),
            vec![1, 2]
        );
        assert_eq!(
            collect_needed_bands(
                &RenderStyle::ExprVm {
                    prog: p_b2_b1.clone(),
                    rescale: (0.0, 1.0),
                    colormap: ColormapName::Grayscale,
                },
                3
            )
            .unwrap(),
            vec![2, 1]
        );
        assert_eq!(
            collect_needed_bands(
                &RenderStyle::ExprRgb {
                    progs: [p_b2_b1.clone(), p_b3.clone(), p_b2_b1.clone()],
                    rescale_min: [0.0; 3],
                    rescale_max: [1.0; 3],
                },
                3
            )
            .unwrap(),
            vec![2, 1, 3]
        );
        assert_eq!(
            collect_needed_bands(
                &RenderStyle::ExprMulti {
                    progs: vec![p_b3.clone(), p_b2_b1.clone()],
                },
                3
            )
            .unwrap(),
            vec![3, 2, 1]
        );
        assert_eq!(
            collect_needed_bands(
                &RenderStyle::MultiBand {
                    bands_1based: vec![2, 1, 2],
                },
                3
            )
            .unwrap(),
            vec![2, 1]
        );
        assert_eq!(
            collect_needed_bands(
                &RenderStyle::Speckle {
                    bands_1based: vec![1, 3],
                    algorithm: SpeckleAlgorithm::Lee {
                        window: 3,
                        looks: 1.0,
                        to_db: false,
                    },
                    post: None,
                    rescale_min: [0.0; 3],
                    rescale_max: [1.0; 3],
                    colormap: ColormapName::Grayscale,
                },
                3
            )
            .unwrap(),
            vec![1, 3]
        );
        assert_eq!(
            collect_needed_bands(
                &RenderStyle::Dem {
                    band_1based: 1,
                    algorithm: DemAlgorithm::Slope { z_factor: 1.0 },
                    rescale: (0.0, 90.0),
                    colormap: ColormapName::Terrain,
                    math: Some(p_b2_b1.clone()),
                },
                3
            )
            .unwrap(),
            vec![2, 1]
        );
        assert_eq!(
            collect_needed_bands(
                &RenderStyle::Terrain {
                    band_1based: 2,
                    algorithm: DemAlgorithm::TerrainRgb { nodata_height: None },
                    math: None,
                },
                3
            )
            .unwrap(),
            vec![2]
        );
        assert_eq!(
            collect_needed_bands(
                &RenderStyle::Pansharpen {
                    bands_1based: [1, 2, 3, 4, 99],
                    band_count: 4,
                    params: PansharpenParams::default(),
                    ms_resample: ResampleMode::Bilinear,
                    rescale_min: [0.0; 3],
                    rescale_max: [100.0; 3],
                },
                4
            )
            .unwrap(),
            vec![1, 2, 3, 4]
        );
        assert_eq!(
            collect_needed_bands(
                &RenderStyle::Vector {
                    band_1based: 1,
                    math: Some(p_b3),
                    mode: VectorExtractMode::Contours,
                    spec: ContourExtractSpec::default(),
                    mvt_extent: 4096,
                    mvt_buffer: 0,
                    corner_lattice: false,
                },
                3
            )
            .unwrap(),
            vec![3]
        );

        // Out-of-range (0 and > max_b) -> BadRequest
        for bad in [0u16, 4u16] {
            let err = collect_needed_bands(
                &RenderStyle::SingleBand {
                    band_1based: bad,
                    rescale: (0.0, 1.0),
                    colormap: ColormapName::Grayscale,
                },
                3,
            )
            .unwrap_err();
            assert!(matches!(err, TilerError::BadRequest(_)), "got {err:?}");
        }
    }

    #[tokio::test]
    async fn cog_native_crs_and_bbox_and_exact_f64_multi_cog_guards_and_roundtrip() {
        let (ctx, c1, c2, _, _) = setup_mixed_cogs().await;
        let (crs, native_bbox) = cog_native_crs_and_bbox(&c1).unwrap();
        assert_eq!(crs, CrsModel::Geographic);
        assert_eq!(native_bbox, [0.0, 0.0, 8.0, 8.0]);

        let ortho = OrthoOptions::default();
        let multi_style = RenderStyle::MultiBand {
            bands_1based: vec![1, 2],
        };
        fn make_req<'a>(
            style: &'a RenderStyle,
            format: OutputFormat,
            resample: ResampleMode,
            ortho: &'a OrthoOptions,
        ) -> BboxRenderRequest<'a> {
            BboxRenderRequest {
                bbox: [0.0, 0.0, 8.0, 8.0],
                dst_crs: &CrsModel::Geographic,
                native_preview: false,
                width: 4,
                height: 4,
                poly_mask: None,
                style,
                resample,
                format,
                nodata_override: None,
                custom_lut: None,
                color_formula: None,
                return_mask: false,
                unscale: false,
                ortho,
            }
        }

        // Guard: empty cogs -> Ok(None)
        assert!(
            try_render_exact_f64_multi_cog_bbox(
                &ctx,
                &[],
                &make_req(&multi_style, OutputFormat::RawF64, ResampleMode::Nearest, &ortho),
                None,
            )
            .await
            .unwrap()
            .is_none()
        );

        // Guard: non-f64 format -> Ok(None)
        assert!(
            try_render_exact_f64_multi_cog_bbox(
                &ctx,
                &[c1.clone(), c2.clone()],
                &make_req(&multi_style, OutputFormat::RawF32, ResampleMode::Nearest, &ortho),
                None,
            )
            .await
            .unwrap()
            .is_none()
        );

        // Cubic and footprint modes (Rms) are natively supported in exact f64 (#1680)
        assert!(
            try_render_exact_f64_multi_cog_bbox(
                &ctx,
                &[c1.clone(), c2.clone()],
                &make_req(&multi_style, OutputFormat::RawF64, ResampleMode::Cubic, &ortho),
                None,
            )
            .await
            .unwrap()
            .is_some()
        );
        assert!(
            try_render_exact_f64_multi_cog_bbox(
                &ctx,
                &[c1.clone(), c2.clone()],
                &make_req(&multi_style, OutputFormat::RawF64, ResampleMode::Rms, &ortho),
                None,
            )
            .await
            .unwrap()
            .is_some()
        );

        // Guard: out-of-range band -> Err(BadRequest)
        let bad_style = RenderStyle::MultiBand {
            bands_1based: vec![1, 3],
        };
        let err = try_render_exact_f64_multi_cog_bbox(
            &ctx,
            &[c1.clone(), c2.clone()],
            &make_req(&bad_style, OutputFormat::RawF64, ResampleMode::Nearest, &ortho),
            None,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(_)));

        // Valid RawF64 mixed-grid 2-band render: 16 pixels of 10.0 followed by 16 pixels of 30.0
        let raw_f64 = try_render_exact_f64_multi_cog_bbox(
            &ctx,
            &[c1.clone(), c2.clone()],
            &make_req(&multi_style, OutputFormat::RawF64, ResampleMode::Nearest, &ortho),
            None,
        )
        .await
        .unwrap()
        .expect("raw f64 bytes");
        assert_eq!(raw_f64.len(), 2 * 16 * 8);
        let vals: Vec<f64> = raw_f64
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&c| f64::from_le_bytes(c))
            .collect();
        assert!(vals[..16].iter().all(|&v| (v - 10.0).abs() < 1e-9));
        assert!(vals[16..].iter().all(|&v| (v - 30.0).abs() < 1e-9));

        // Valid NpyF64 mixed-grid render starts with NPY magic
        let npy_f64 = try_render_exact_f64_multi_cog_bbox(
            &ctx,
            &[c1, c2],
            &make_req(&multi_style, OutputFormat::NpyF64, ResampleMode::Nearest, &ortho),
            None,
        )
        .await
        .unwrap()
        .expect("npy f64 bytes");
        assert!(npy_f64.starts_with(b"\x93NUMPY"));
    }

    #[tokio::test]
    async fn render_mixed_grid_bbox_with_ortho_evaluates_spectral_expr_terrain_pansharpen_and_png() {
        let (ctx, c1, c2, c3, c4) = setup_mixed_cogs().await;
        let ortho = OrthoOptions::default();
        fn make_req<'a>(
            style: &'a RenderStyle,
            format: OutputFormat,
            native_preview: bool,
            ortho: &'a OrthoOptions,
        ) -> BboxRenderRequest<'a> {
            BboxRenderRequest {
                bbox: [0.0, 0.0, 8.0, 8.0],
                dst_crs: &CrsModel::Geographic,
                native_preview,
                width: 4,
                height: 4,
                poly_mask: None,
                style,
                resample: ResampleMode::Nearest,
                format,
                nodata_override: None,
                custom_lut: None,
                color_formula: None,
                return_mask: false,
                unscale: false,
                ortho,
            }
        }

        // 1. Spectral NormalizedDiff over mixed-grid c1 (8x8 = 10) and c2 (4x4 = 30):
        //    (30 - 10) / (30 + 10) = 0.5
        let ndvi = RenderStyle::Spectral {
            expr: SpectralExpr::NormalizedDiff,
            bands_1based: [2, 1, 1, 1],
            rescale: (-1.0, 1.0),
            colormap: ColormapName::Viridis,
        };
        let raw_ndvi = render_mixed_grid_bbox_with_ortho(
            &ctx,
            &[c1.clone(), c2.clone()],
            &make_req(&ndvi, OutputFormat::RawF32, false, &ortho),
            None,
        )
        .await
        .unwrap();
        let ndvi_vals = le_bytes_to_f32_vec(&raw_ndvi, 16);
        assert!(
            ndvi_vals.iter().all(|&v| (v - 0.5).abs() < 1e-5),
            "expected all 0.5, got {ndvi_vals:?}"
        );

        // 2. ExprVm with `where(...)` (triggers resolve_cog_expr_footprint_mask)
        let where_style = RenderStyle::ExprVm {
            prog: ExprProgram::compile("where(b1 > 5, b2, 0)").unwrap(),
            rescale: (0.0, 100.0),
            colormap: ColormapName::Grayscale,
        };
        let raw_where = render_mixed_grid_bbox_with_ortho(
            &ctx,
            &[c1.clone(), c2.clone()],
            &make_req(&where_style, OutputFormat::RawF32, false, &ortho),
            None,
        )
        .await
        .unwrap();
        let where_vals = le_bytes_to_f32_vec(&raw_where, 16);
        assert!(where_vals.iter().all(|&v| (v - 30.0).abs() < 1e-5));

        // 3. Constant ExprVm (`used_bands.is_empty()` -> default slot 0 footprint mask)
        let const_style = RenderStyle::ExprVm {
            prog: ExprProgram::compile("42").unwrap(),
            rescale: (0.0, 100.0),
            colormap: ColormapName::Grayscale,
        };
        let raw_const = render_mixed_grid_bbox_with_ortho(
            &ctx,
            &[c1.clone(), c2.clone()],
            &make_req(&const_style, OutputFormat::RawF32, true, &ortho),
            None,
        )
        .await
        .unwrap();
        let const_vals = le_bytes_to_f32_vec(&raw_const, 16);
        assert!(const_vals.iter().all(|&v| (v - 42.0).abs() < 1e-5));

        // 4. Terrain with math = Some(b1 + b2) encoded to PNG
        let terrain_style = RenderStyle::Terrain {
            band_1based: 1,
            algorithm: DemAlgorithm::TerrainRgb { nodata_height: None },
            math: Some(ExprProgram::compile("b1 + b2").unwrap()),
        };
        let png_terrain = render_mixed_grid_bbox_with_ortho(
            &ctx,
            &[c1.clone(), c2.clone()],
            &make_req(&terrain_style, OutputFormat::Png, false, &ortho),
            None,
        )
        .await
        .unwrap();
        assert!(png_terrain.starts_with(b"\x89PNG\r\n\x1a\n"));

        // 5. Pansharpen (3 MS + 1 Pan on mixed grids) encoded to PNG
        let pan_style = RenderStyle::Pansharpen {
            bands_1based: [1, 2, 3, 4, 0],
            band_count: 4,
            params: PansharpenParams::default(),
            ms_resample: ResampleMode::Nearest,
            rescale_min: [0.0; 3],
            rescale_max: [100.0; 3],
        };
        let png_pan = render_mixed_grid_bbox_with_ortho(
            &ctx,
            &[c1, c2, c3, c4],
            &make_req(&pan_style, OutputFormat::Png, true, &ortho),
            None,
        )
        .await
        .unwrap();
        assert!(png_pan.starts_with(b"\x89PNG\r\n\x1a\n"));
    }

    #[tokio::test]
    async fn multi_asset_over_budget_returns_too_large_not_busy_1759() {
        let (ctx, c1, c2, c3, c4) = setup_mixed_cogs().await;
        let budget = Arc::new(cogzilla_raster::WorkingMemoryBudget::new(64 * 1024 * 1024));
        let ctx = ctx.with_working_mem(Arc::clone(&budget));
        let ortho = OrthoOptions::default();
        // 4 assets × 2048×2048 × 4 B × 2 = 128 MiB > 64 MiB budget.
        // Must fail fast at the request level with TooLarge (413), never Busy (503).
        let multi = RenderStyle::MultiBand {
            bands_1based: vec![1, 2, 3, 4],
        };
        let req = BboxRenderRequest {
            bbox: [0.0, 0.0, 8.0, 8.0],
            dst_crs: &CrsModel::Geographic,
            native_preview: false,
            width: 2048,
            height: 2048,
            poly_mask: None,
            style: &multi,
            resample: ResampleMode::Nearest,
            format: OutputFormat::RawF32,
            nodata_override: None,
            custom_lut: None,
            color_formula: None,
            return_mask: false,
            unscale: false,
            ortho: &ortho,
        };
        let err = render_mixed_grid_bbox_with_ortho(&ctx, &[c1, c2, c3, c4], &req, None)
            .await
            .expect_err("128 MiB multi-asset render must be rejected against 64 MiB budget");
        assert!(
            matches!(
                err,
                TilerError::Work(cogzilla_raster::WorkError::TooLarge {
                    needed: 134_217_728,
                    limit: 67_108_864,
                })
            ),
            "expected WorkError::TooLarge (413), got {err:?}"
        );
        assert_eq!(budget.live_bytes(), 0);
        assert_eq!(budget.snapshot().rejected_too_large, 1);
        assert_eq!(budget.snapshot().rejected_busy, 0);
    }

    #[tokio::test]
    async fn rendered_bbox_bytes_do_not_pin_working_memory_lease_1759() {
        let (ctx, c1, _, _, _) = setup_mixed_cogs().await;
        let budget = Arc::new(cogzilla_raster::WorkingMemoryBudget::new(64 * 1024 * 1024));
        let ctx = ctx.with_working_mem(Arc::clone(&budget));
        let ortho = OrthoOptions::default();
        let style = RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 255.0),
            colormap: ColormapName::Grayscale,
        };
        // 1536×1536 × 1 band × 4 B × 2 = 18 MiB > 8 MiB threshold -> acquires a real lease.
        let req = BboxRenderRequest {
            bbox: [0.0, 0.0, 8.0, 8.0],
            dst_crs: &CrsModel::Geographic,
            native_preview: false,
            width: 1536,
            height: 1536,
            poly_mask: None,
            style: &style,
            resample: ResampleMode::Nearest,
            format: OutputFormat::RawF32,
            nodata_override: None,
            custom_lut: None,
            color_formula: None,
            return_mask: false,
            unscale: false,
            ortho: &ortho,
        };
        let bytes = crate::bbox::core::render_same_grid_bbox_with_ortho(&ctx, &[c1], &req)
            .await
            .expect("18 MiB render must succeed against 64 MiB budget");
        assert!(!bytes.is_empty());
        assert!(
            budget.peak_bytes() >= 18 * 1024 * 1024,
            "render must have acquired a working-memory lease (peak={})",
            budget.peak_bytes()
        );
        // While `bytes` is still alive (e.g. stored in TileCache), live_bytes must be 0.
        assert_eq!(
            budget.live_bytes(),
            0,
            "cached/returned render bytes must not hold a WorkingMemoryLease"
        );
        drop(bytes);
    }
}
