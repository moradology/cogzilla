//! COG-only multi-asset mixed-grid bbox rendering and shared plane evaluation/encoding helpers.
//!
//! Used directly by [`crate::bbox`] for multi-COG requests with differing native grids, and
//! reused by format-polymorphic multi-asset renderers.

pub(crate) mod dem;
mod encode;
pub(crate) mod pansharpen;

#[cfg(feature = "zonal")]
#[allow(unused_imports)]
use cogzilla_zonal::PolygonMaskCrsExt;
use std::future::Future;
use std::sync::Arc;

use crate::PolygonMask;
use crate::shims::ExprProgram;
use bytes::Bytes;
use cogzilla_io::{MaybeSend, MaybeSync, OpenedCog};
use cogzilla_kernel::{
    ColorFormula, ColormapName, CustomColormapLookup, OutputFormat, ResampleMode,
};
use cogzilla_proj::CrsModel;
use cogzilla_raster::Affine2D;

use crate::bbox::core::{
    BboxRenderRequest, check_general_affine_render, render_same_grid_bbox_to_slab_preleased,
    render_same_grid_bbox_to_slab_with_ortho_and_affine, reserve_multi_asset_planes_working_mem,
};
use crate::block_store::CogBlockStore;
use crate::context::TilerContext;
use crate::error::TilerError;
use crate::ortho::OrthoOptions;
use crate::plan::RenderStyle;

use self::dem::{DemPlaneParams, eval_dem_planes, try_render_all_cog_dem};
use self::encode::{
    EvaluatedPlanes, VisualEncodeParams, encode_f32_slab, encode_raw_or_npy, encode_visual_rgba,
};
use self::pansharpen::{PansharpenStripParams, render_pansharpen_strips_with_receipt};

/// Choose which asset index supplies the target native grid (the panchromatic band for
/// pansharpening, otherwise asset `0`).
#[cfg_attr(not(feature = "stac"), allow(unreachable_pub))]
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
    let pad_bbox = [
        (0.0, 0.0),
        (pw as f64, 0.0),
        (0.0, ph as f64),
        (pw as f64, ph as f64),
    ]
    .into_iter()
    .map(|(x, y)| pad_aff.forward(x, y))
    .fold(
        [
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        ],
        |a, (x, y)| [a[0].min(x), a[1].min(y), a[2].max(x), a[3].max(y)],
    );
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
pub(super) fn wrap_raw_or_npy(
    raw: Bytes,
    nb: usize,
    w: usize,
    h: usize,
    format: OutputFormat,
    return_mask: bool,
) -> Result<Bytes, TilerError> {
    match format {
        // The typed f64 encoder masks any non-NaN pixel (`inf` included), unlike
        // `RawChw::encode_npy_f64_with_alpha_mask`, so it stays separate.
        OutputFormat::NpyF64 => {
            let shape = crate::buffer::ChwShape::new(nb, h, w);
            let raw_chw = crate::buffer::RawChw::from_f32_bytes(shape, raw)?;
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
        OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy => {
            encode_f32_float_sink(raw, nb, h, w, format, None, return_mask)
        }
        _ => Ok(raw),
    }
}

/// Wrap raw little-endian CHW `f32` bytes as the requested float output format.
pub(super) fn encode_f32_float_sink(
    raw: Bytes,
    bands: usize,
    height: usize,
    width: usize,
    format: OutputFormat,
    continuous_alpha: Option<&[f32]>,
    return_mask: bool,
) -> Result<Bytes, TilerError> {
    let shape = crate::buffer::ChwShape::new(bands, height, width);
    let raw_chw = crate::buffer::RawChw::from_f32_bytes(shape, raw)?;
    match format {
        OutputFormat::RawF32 => Ok(raw_chw.into_bytes()),
        OutputFormat::Npy => Ok(cogzilla_kernel::wrap_raw_f32_as_npy_with_alpha_mask(
            raw_chw.into_bytes(),
            bands,
            height as u32,
            width as u32,
            continuous_alpha,
            return_mask,
        )),
        OutputFormat::RawF64 => Ok(raw_chw.widen_f32_to_f64()?.into_bytes()),
        OutputFormat::NpyF64 => {
            raw_chw.encode_npy_f64_with_alpha_mask(continuous_alpha, return_mask)
        }
        other => Err(TilerError::BadRequest(format!(
            "unexpected non-float format {other:?} in float sink"
        ))),
    }
}

/// Validate `bands` (pansharpen band count, then each source band through `map`) and collect
/// the mapped source bands, deduplicated in first-visit order.
pub(super) fn dedup_source_bands(
    bands: &RenderStyle,
    mut map: impl FnMut(u16) -> Result<u16, TilerError>,
) -> Result<Vec<u16>, TilerError> {
    if let RenderStyle::Pansharpen { band_count, .. } = bands
        && !matches!(band_count, 4 | 5)
    {
        return Err(TilerError::BadRequest(format!(
            "pansharpen requires 4 or 5 bands, got {band_count}"
        )));
    }
    let mut out: Vec<u16> = Vec::new();
    bands.try_visit_source_bands(|b| {
        let v = map(b)?;
        if !out.contains(&v) {
            out.push(v);
        }
        Ok::<(), TilerError>(())
    })?;
    Ok(out)
}

pub(crate) fn collect_needed_bands(
    bands: &RenderStyle,
    max_b: u16,
) -> Result<Vec<u16>, TilerError> {
    dedup_source_bands(bands, |b| {
        if b == 0 || b > max_b {
            return Err(TilerError::BadRequest(format!(
                "band {b} out of range (dataset has {max_b} assets)"
            )));
        }
        Ok(b)
    })
}

/// Compute native CRS and native bounding box for a COG's full-resolution IFD.
pub(crate) fn cog_native_crs_and_bbox(cog: &OpenedCog) -> Result<(CrsModel, [f64; 4]), TilerError> {
    let crs = CrsModel::from_geokeys(&cog.index.geo_keys)?;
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
    let slab = if reserve_working_mem {
        Box::pin(render_same_grid_bbox_to_slab_with_ortho_and_affine(
            ctx,
            &single_cog,
            &req,
            dst_affine,
        ))
        .await?
        .0
    } else {
        Box::pin(render_same_grid_bbox_to_slab_preleased(
            ctx,
            &single_cog,
            &req,
            dst_affine,
        ))
        .await?
    };
    let expected = p.w * p.h;
    let src = slab.as_slice();
    if src.len() >= expected {
        Ok(src[..expected].to_vec())
    } else {
        let mut vals = vec![f32::NAN; expected];
        vals[..src.len()].copy_from_slice(src);
        Ok(vals)
    }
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
        let slab = Box::pin(render_same_grid_bbox_to_slab_preleased(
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
        Ok(slab
            .as_slice()
            .iter()
            .take(p.w * p.h)
            .map(|v| !v.is_nan())
            .collect())
    }
}

/// Preserve slot order and fail fast on errors other than spatial misses. An intersecting
/// slot can itself be entirely nodata, so never infer intersection from finite samples.
pub(crate) async fn join_asset_samples<T>(
    samples: impl IntoIterator<Item = impl std::future::Future<Output = Result<T, TilerError>>>,
    missing: impl Fn(usize) -> T,
) -> Result<Vec<T>, TilerError> {
    let results =
        futures_util::future::try_join_all(samples.into_iter().map(|sample| async move {
            match sample.await {
                Err(e) if !matches!(e, TilerError::NotFound(_) | TilerError::OutOfBounds(_)) => {
                    Err(e)
                }
                result => Ok(result),
            }
        }))
        .await?;
    if !results.is_empty() && results.iter().all(Result::is_err) {
        return results.into_iter().collect();
    }
    Ok(results
        .into_iter()
        .enumerate()
        .map(|(i, r)| r.unwrap_or_else(|_| missing(i)))
        .collect())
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
                let mask_vec = match slots[slot].sample_footprint_preleased(ctx, p).await {
                    Err(TilerError::NotFound(_) | TilerError::OutOfBounds(_))
                        if !prog.used_bands.is_empty() =>
                    {
                        vec![false; p.w * p.h]
                    }
                    result => result?,
                };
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
    pub custom_lut: Option<&'a CustomColormapLookup>,
    pub color_formula: Option<&'a ColorFormula>,
    pub return_mask: bool,
}

/// Evaluate derived planes (DEM, terrain math, speckle, halo expressions) and encode into the
enum MixedGridOutput {
    Bytes(Bytes),
    F32Slab(cogzilla_codec::AlignedF32Slab),
}

/// Evaluate derived planes (DEM, terrain math, speckle, custom-expression halos) and encode the
/// requested output format (`RawF32`, `Npy`, or RGBA image).
#[cfg(test)]
pub(crate) fn evaluate_and_encode_mixed_planes<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    planes: &[(u16, Vec<f32>)],
    bands: &RenderStyle,
    p: &MixedPlanesEncodeParams<'_>,
) -> Result<Bytes, TilerError> {
    match evaluate_mixed_planes_inner(ctx, planes, bands, p, false)? {
        MixedGridOutput::Bytes(b) => Ok(b),
        MixedGridOutput::F32Slab(_) => unreachable!("want_slab is false"),
    }
}

fn evaluate_mixed_planes_inner<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    planes: &[(u16, Vec<f32>)],
    bands: &RenderStyle,
    p: &MixedPlanesEncodeParams<'_>,
    want_slab: bool,
) -> Result<MixedGridOutput, TilerError> {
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

    let dem = eval_dem_planes(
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
        RenderStyle::Terrain {
            math: Some(prog), ..
        } => {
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
        RenderStyle::Speckle {
            bands_1based, post, ..
        } => {
            let input_planes: Vec<Vec<f32>> = bands_1based
                .iter()
                .map(|&b1| get_plane(b1).to_vec())
                .collect();
            Some(match post {
                Some(expr) => {
                    cogzilla_kernel::apply_speckle_post_planes(&input_planes, *expr, false)
                }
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
        dem: &dem,
        terrain_math: terrain_math.as_deref(),
        speckle_outputs: speckle_outputs.as_deref(),
        custom_expr_halo_outs: custom_expr_halo_outs.as_deref(),
        expr_valid_mask,
        expr_rgb_masks,
        expr_multi_masks,
    };

    if want_slab {
        let (slab, _) = encode_f32_slab(ctx, bands, &ev, w, h, return_mask)?;
        return Ok(MixedGridOutput::F32Slab(slab));
    }

    if matches!(
        format,
        OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64
    ) {
        return Ok(MixedGridOutput::Bytes(encode_raw_or_npy(
            ctx,
            bands,
            &ev,
            w,
            h,
            format,
            return_mask,
        )?));
    }

    Ok(MixedGridOutput::Bytes(encode_visual_rgba(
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
    )?))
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
    if cogs.is_empty() || req.color_formula.is_some() {
        return Ok(None);
    }
    let Some(bands_1based) = crate::exact_f64::select_exact_f64_bands(
        req.style,
        None,
        req.format,
        req.resample,
        req.unscale,
        true,
    ) else {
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
    let use_native =
        req.native_preview && (cogs.len() == 1 || crate::bbox::grid::cogs_share_base_grid(cogs));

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
        allow_empty: false,
        ortho: req.ortho,
    };
    // Include the validity slot for exact integer planes and the two f64 coordinate maps.
    let sample_bytes = if exact.integer_planes() {
        size_of::<Option<i64>>()
    } else {
        8
    };
    let mixed_est_bytes =
        cogzilla_rt::checked_working_bytes(&[bands_1based.len(), n_px, sample_bytes])
            .and_then(|b| b.checked_add((n_px as u64).saturating_mul(16)))
            .ok_or_else(|| {
                TilerError::Work(
                    ctx.working_mem.reject_too_large_at(
                        cogzilla_rt::WorkingMemorySite::MixedGridBbox,
                        u64::MAX,
                    ),
                )
            })?;
    let _mixed_lease = if mixed_est_bytes > crate::context::WORKING_MEM_RESERVE_THRESHOLD {
        ctx.working_mem.try_acquire_at(
            cogzilla_rt::WorkingMemorySite::MixedGridBbox,
            crate::bbox::core::uncovered_scene_bytes(mixed_est_bytes),
        )?
    } else {
        cogzilla_rt::WorkingMemoryLease::inert()
    };

    let slots: Vec<_> = bands_1based
        .iter()
        .map(|&b| ((b - 1) as usize, slot_band_at(asset_bands, b)))
        .collect();
    crate::exact_f64::render_exact_stack(ctx, cogs, &slots, exact, true, req.style)
        .await
        .map(Some)
}

/// Render a multi-COG bbox request when input COGs do not share the same native grid.
#[cfg_attr(not(any(feature = "stac", feature = "mosaic")), allow(dead_code))]
#[cfg_attr(not(feature = "stac"), allow(unreachable_pub))]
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
    Ok(
        render_asset_slots_bbox_with_receipt(ctx, slots, req, asset_bands, dst_affine)
            .await?
            .0,
    )
}

pub(crate) async fn render_asset_slots_bbox_with_receipt<S: CogBlockStore, A: AssetSlotSource>(
    ctx: &TilerContext<S>,
    slots: &[A],
    req: &BboxRenderRequest<'_>,
    asset_bands: Option<&[u16]>,
    dst_affine: Option<Affine2D>,
) -> Result<(Bytes, crate::dispatch::ExecutionReceipt), TilerError> {
    match render_asset_slots_bbox_inner(ctx, slots, req, asset_bands, dst_affine, false).await? {
        (MixedGridOutput::Bytes(b), receipt) => Ok((b, receipt)),
        (MixedGridOutput::F32Slab(_), _) => unreachable!("want_slab is false"),
    }
}

/// Direct-to-[`cogzilla_codec::AlignedF32Slab`] variant of
/// [`render_asset_slots_bbox_with_receipt`] for `MultiCogReader::read()`.
pub(crate) async fn render_asset_slots_bbox_to_slab_with_receipt<
    S: CogBlockStore,
    A: AssetSlotSource,
>(
    ctx: &TilerContext<S>,
    slots: &[A],
    req: &BboxRenderRequest<'_>,
    asset_bands: Option<&[u16]>,
    dst_affine: Option<Affine2D>,
) -> Result<
    (
        cogzilla_codec::AlignedF32Slab,
        crate::dispatch::ExecutionReceipt,
    ),
    TilerError,
> {
    let raw_req = BboxRenderRequest {
        format: OutputFormat::RawF32,
        ..*req
    };
    match render_asset_slots_bbox_inner(ctx, slots, &raw_req, asset_bands, dst_affine, true).await?
    {
        (MixedGridOutput::F32Slab(slab), receipt) => Ok((slab, receipt)),
        (MixedGridOutput::Bytes(_), _) => unreachable!("want_slab is true"),
    }
}

async fn render_asset_slots_bbox_inner<S: CogBlockStore, A: AssetSlotSource>(
    ctx: &TilerContext<S>,
    slots: &[A],
    req: &BboxRenderRequest<'_>,
    asset_bands: Option<&[u16]>,
    dst_affine: Option<Affine2D>,
    want_slab: bool,
) -> Result<(MixedGridOutput, crate::dispatch::ExecutionReceipt), TilerError> {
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
    #[cfg(feature = "zonal")]
    if let Some(pm) = poly_mask {
        pm.check_work_budget(w.saturating_mul(h))
            .map_err(|e| TilerError::LimitExceeded(e.to_string()))?;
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
        let has_wide = slots.iter().any(|s| {
            s.as_cog()
                .is_some_and(|c| c.index.full_res().sample_type.needs_f64())
        });
        check_general_affine_render(aff, req, has_wide)?;
    }

    let cpu_receipt =
        || crate::dispatch::ExecutionReceipt::fused_cpu(crate::dispatch::GpuDecision::NotAttempted);
    if slot_affine.is_none()
        && matches!(bands, RenderStyle::Dem { algorithm, .. }
            if !matches!(algorithm, cogzilla_kernel::DemAlgorithm::Tpi { radius_m: Some(_), .. }))
        && let Some(cogs) = collect_all_cogs(slots)
        && let Some(bytes) = try_render_all_cog_dem(ctx, &cogs, req, asset_bands).await?
    {
        return if want_slab {
            Ok((
                MixedGridOutput::F32Slab(crate::cog_reader::raw_f32_bytes_to_slab(
                    &bytes,
                    bands.output_bands(),
                    w * h,
                )?),
                cpu_receipt(),
            ))
        } else {
            Ok((MixedGridOutput::Bytes(bytes), cpu_receipt()))
        };
    }

    if !want_slab
        && slot_affine.is_none()
        && matches!(format, OutputFormat::RawF64 | OutputFormat::NpyF64)
        && let Some(cogs) = collect_all_cogs(slots)
        && let Some(bytes) =
            try_render_exact_f64_multi_cog_bbox(ctx, &cogs, req, asset_bands).await?
    {
        return Ok((MixedGridOutput::Bytes(bytes), cpu_receipt()));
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

    // A direct terrain encoding reads only one asset. Keep the target grid but let the
    // selected COG quantize its own samples before the mixed-grid f32 plane conversion.
    if let RenderStyle::Terrain {
        band_1based,
        algorithm,
        math: None,
    } = bands
        && algorithm.is_terrain_rgb_encoding()
        && let Some(cog) = slots[usize::from(*band_1based - 1)].as_cog()
        && cog.index.full_res().sample_type == cogzilla_raster::SampleType::Float64
    {
        let style = RenderStyle::Terrain {
            band_1based: slot_band_at(asset_bands, *band_1based),
            algorithm: *algorithm,
            math: None,
        };
        let single = BboxRenderRequest {
            bbox: eff_bbox,
            dst_crs: eff_crs,
            native_preview: native_preview && slots.len() == 1,
            style: &style,
            ..*req
        };
        let cogs = std::slice::from_ref(cog);
        return if want_slab {
            let (slab, receipt) = render_same_grid_bbox_to_slab_with_ortho_and_affine(
                ctx,
                cogs,
                &single,
                slot_affine,
            )
            .await?;
            Ok((MixedGridOutput::F32Slab(slab), receipt))
        } else {
            let (bytes, receipt) = super::core::render_same_grid_bbox_with_ortho_and_affine(
                ctx,
                cogs,
                &single,
                slot_affine,
            )
            .await?;
            Ok((MixedGridOutput::Bytes(bytes), receipt))
        };
    }

    if let RenderStyle::Pansharpen {
        bands_1based,
        band_count,
        params,
        ms_resample,
        rescale_min,
        rescale_max,
    } = bands
    {
        let Some(cogs) = collect_all_cogs(slots) else {
            return Err(TilerError::BadRequest(
                "pansharpen algorithm requires COG assets".into(),
            ));
        };
        let (bytes, receipt) = render_pansharpen_strips_with_receipt(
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
        .await?;
        return if want_slab {
            Ok((
                MixedGridOutput::F32Slab(crate::cog_reader::raw_f32_bytes_to_slab(
                    &bytes,
                    bands.output_bands(),
                    w * h,
                )?),
                receipt,
            ))
        } else {
            Ok((MixedGridOutput::Bytes(bytes), receipt))
        };
    }

    let sub_unscale = unscale
        && (custom_lut.is_some_and(|l| l.keys() == cogzilla_kernel::ColormapKeys::Raw)
            || !bands.can_fold_unscale(format, |b1| {
                let i = usize::from(b1.saturating_sub(1));
                let (slot, band) = if let Some(sb) = asset_bands {
                    let slot = i.min(slots.len().saturating_sub(1));
                    let band = sb.get(slot).map_or(0, |b| usize::from(b.saturating_sub(1)));
                    (slot, band)
                } else if slots.len() > 1 {
                    (i.min(slots.len().saturating_sub(1)), 0)
                } else {
                    (0, i)
                };
                slots
                    .get(slot)
                    .and_then(|s| s.as_cog())
                    .map_or((1.0, 0.0), |c| {
                        (c.index.band_scale_f64(band), c.index.band_offset_f64(band))
                    })
            }));
    let mut planes: Vec<(u16, Vec<f32>)> = Vec::with_capacity(needed.len());
    let slot_complex_mode = match bands {
        RenderStyle::Complex { mode, .. } => Some(*mode),
        _ => None,
    };
    let speckle_cfg = match bands {
        RenderStyle::Speckle {
            algorithm, post, ..
        } => {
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
                crate::algorithms::ResolvedDemGrid::from_bbox(*algorithm, eff_bbox, eff_crs, w, h);
            Some((resolved.algorithm, resolved.halo))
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
    #[cfg(not(feature = "zonal"))]
    let halo_poly_keep: Option<Vec<bool>> = None;
    #[cfg(feature = "zonal")]
    let halo_poly_keep = (any_halo > 0)
        .then(|| poly_mask.map(|pm| pm.rasterize_all_touched_in_crs(w, h, eff_bbox, eff_crs)))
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
    let _req_lease =
        reserve_multi_asset_planes_working_mem(&ctx.working_mem, est_w, est_h, est_planes)?;

    if let RenderStyle::ComplexCoherence {
        bands_1based,
        window,
        ..
    } = bands
    {
        let halo = usize::from(*window) / 2;
        let (pad_bbox, pad_aff, pw, ph) = pad_affine_and_bbox(eff_bbox, slot_affine, w, h, halo);
        let comp_pairs: Vec<(Vec<f32>, Vec<f32>)> = join_asset_samples(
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
            |_| (vec![f32::NAN; pw * ph], vec![f32::NAN; pw * ph]),
        )
        .await?;
        let coh = cogzilla_kernel::eval_coherence_plane(
            &comp_pairs[0].0,
            &comp_pairs[0].1,
            &comp_pairs[1].0,
            &comp_pairs[1].1,
            w,
            h,
            halo,
        );
        #[cfg(feature = "zonal")]
        let mut coh = coh;
        #[cfg(feature = "zonal")]
        if let Some(pm) = poly_mask {
            apply_bool_mask_nan(
                &mut coh,
                &pm.rasterize_all_touched_in_crs(w, h, eff_bbox, eff_crs),
            );
        }
        planes.push((0, coh));
    } else {
        let (sample_bbox, sample_aff, sw, sh) = if any_halo > 0 {
            pad_affine_and_bbox(eff_bbox, slot_affine, w, h, any_halo)
        } else {
            (eff_bbox, slot_affine, w, h)
        };
        let fetched: Vec<(u16, Vec<f32>)> = join_asset_samples(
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
                            if any_halo > 0 {
                                None
                            } else {
                                slot_complex_mode
                            },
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
            |i| (needed[i], vec![f32::NAN; sw * sh]),
        )
        .await?;
        planes.extend(fetched);
    }

    let prog_needs_mask = |p: &ExprProgram| p.used_bands.is_empty() || p.observes_nan();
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

    let mut lupton_gpu_declined = false;
    if let RenderStyle::LuptonRgb {
        bands_1based,
        params,
    } = bands
    {
        let is_float = want_slab
            || matches!(
                format,
                OutputFormat::RawF32
                    | OutputFormat::RawF64
                    | OutputFormat::Npy
                    | OutputFormat::NpyF64
            );
        if (is_float || custom_lut.is_none())
            && let Some(gpu) = ctx.gpu.get()
        {
            let get_p = |b1: u16| -> &[f32] {
                planes
                    .iter()
                    .find(|(k, _)| *k == b1)
                    .map(|(_, v)| v.as_slice())
                    .unwrap_or(&[])
            };
            let (p0, p1, p2) = (
                get_p(bands_1based[0]),
                get_p(bands_1based[1]),
                get_p(bands_1based[2]),
            );
            let work_class = crate::gpu_types::GpuWorkClass::for_render(w.saturating_mul(h), false);
            let gpu_fmt = if is_float {
                OutputFormat::RawF32
            } else {
                format
            };
            crate::work::current_cancel_probe().check()?;
            let gpu_out = gpu
                .try_eval_lupton_rgb_planes_async(
                    &crate::gpu_types::LuptonPlanesRequest {
                        planes: [p0, p1, p2],
                        w,
                        h,
                        params,
                        format: gpu_fmt,
                        color_formula: (!is_float).then_some(color_formula).flatten(),
                        return_mask,
                    },
                    work_class,
                    &ctx.working_mem,
                )
                .await;
            crate::work::current_cancel_probe().check()?;
            if let Some(raw) = gpu_out {
                ctx.stats
                    .gpu_dispatches
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let out = if want_slab {
                    MixedGridOutput::F32Slab(crate::cog_reader::raw_f32_bytes_to_slab(
                        &raw,
                        3,
                        w * h,
                    )?)
                } else if is_float {
                    MixedGridOutput::Bytes(wrap_raw_or_npy(raw, 3, w, h, format, return_mask)?)
                } else {
                    MixedGridOutput::Bytes(raw)
                };
                return Ok((out, crate::dispatch::ExecutionReceipt::gpu()));
            }
            lupton_gpu_declined = true;
        }
    }

    let output = evaluate_mixed_planes_inner(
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
        want_slab,
    )?;
    let receipt = if lupton_gpu_declined {
        crate::dispatch::ExecutionReceipt::fused_cpu(crate::dispatch::GpuDecision::Declined)
    } else {
        cpu_receipt()
    };
    Ok((output, receipt))
}

#[cfg(test)]
mod tests;
