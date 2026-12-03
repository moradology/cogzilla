//! Format-polymorphic multi-asset co-registration and rendering (mixed-resolution COG+COG,
//! Zarr+Zarr, and mixed COG+Zarr).

mod render;

use std::sync::Arc;

use cogzilla_kernel::{ColormapName, ExprProgram, OutputFormat, ResampleMode};
use cogzilla_proj::CrsModel;
use cogzilla_raster::SampleType;
use cogzilla_tms::GeoBox;
use cogzilla_zonal::PolygonMask;
use futures_util::future::try_join_all;

use crate::bbox::core::{
    BboxRenderRequest, render_same_grid_bbox_preleased, render_same_grid_bbox_with_ortho,
    reserve_multi_asset_planes_working_mem,
};
pub(crate) use crate::bbox::mixed_grid::{
    apply_bool_mask_nan, collect_needed_bands, crop_2d_f32, le_bytes_to_f32_vec, pad_bbox_for_halo,
    slot_band_at,
};
use crate::block_store::CogBlockStore;
use crate::buffer::{BandMeta, RasterBuffer, RasterMask, RasterPlanes, RasterStorage};
use crate::cog::{TilerContext, block_in_place_if_multithread};
use crate::error::TilerError;
use crate::ortho::OrthoOptions;
use crate::plan::{BandSelection, ReadOpts, RenderStyle};
use crate::stac::assets::StacRasterAsset;
use crate::stac::item::EpochFootprintMode;

pub use crate::bbox::mixed_grid::render_mixed_grid_bbox_with_ortho;
pub use self::render::{render_mixed_raster_bbox_with_ortho, render_multi_asset_bbox_with_ortho};

pub(crate) fn f32_planes_to_raster_buffer(
    geobox: GeoBox,
    planes: Vec<Vec<f32>>,
    band_meta: Vec<BandMeta>,
) -> RasterBuffer {
    let n = (geobox.width as usize) * (geobox.height as usize);
    let mut alpha = vec![255u8; n];
    let mut all_valid = true;
    for (i, a) in alpha.iter_mut().enumerate() {
        if planes.iter().any(|p| !p.get(i).copied().unwrap_or(f32::NAN).is_finite()) {
            *a = 0;
            all_valid = false;
        }
    }
    let refs: Vec<&[f32]> = planes.iter().map(Vec::as_slice).collect();
    let data = RasterPlanes::from_f32_planes(&refs);
    RasterBuffer {
        geobox,
        storage: RasterStorage::ContiguousChw {
            bands: planes.len(),
            data,
        },
        mask: if all_valid {
            RasterMask::AllValid
        } else {
            RasterMask::AlphaU8(alpha)
        },
        band_meta,
    }
}

/// Parameters for [`sample_slot_plane`] and [`sample_slot_plane_mode`].
#[derive(Debug, Clone, Copy)]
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

/// Sample one slot (`Cog` or `Zarr`) into a `(w * h)` `f32` plane in `(eff_bbox, eff_crs)`.
pub async fn sample_slot_plane<S: CogBlockStore, Z: crate::stac::ZarrByteStore>(
    ctx: &TilerContext<S>,
    asset: &StacRasterAsset<Z>,
    params: &SlotPlaneParams<'_>,
) -> Result<Vec<f32>, TilerError> {
    sample_slot_plane_mode(ctx, asset, params, None).await
}

pub async fn sample_slot_plane_mode<S: CogBlockStore, Z: crate::stac::ZarrByteStore>(
    ctx: &TilerContext<S>,
    asset: &StacRasterAsset<Z>,
    params: &SlotPlaneParams<'_>,
    complex_mode: Option<cogzilla_raster::ComplexMode>,
) -> Result<Vec<f32>, TilerError> {
    sample_slot_plane_mode_inner(ctx, asset, params, complex_mode, true).await
}

pub(crate) async fn sample_slot_plane_preleased<S: CogBlockStore, Z: crate::stac::ZarrByteStore>(
    ctx: &TilerContext<S>,
    asset: &StacRasterAsset<Z>,
    params: &SlotPlaneParams<'_>,
) -> Result<Vec<f32>, TilerError> {
    sample_slot_plane_mode_inner(ctx, asset, params, None, false).await
}

pub(crate) async fn sample_slot_plane_mode_preleased<
    S: CogBlockStore,
    Z: crate::stac::ZarrByteStore,
>(
    ctx: &TilerContext<S>,
    asset: &StacRasterAsset<Z>,
    params: &SlotPlaneParams<'_>,
    complex_mode: Option<cogzilla_raster::ComplexMode>,
) -> Result<Vec<f32>, TilerError> {
    sample_slot_plane_mode_inner(ctx, asset, params, complex_mode, false).await
}

async fn sample_slot_plane_mode_inner<S: CogBlockStore, Z: crate::stac::ZarrByteStore>(
    ctx: &TilerContext<S>,
    asset: &StacRasterAsset<Z>,
    params: &SlotPlaneParams<'_>,
    complex_mode: Option<cogzilla_raster::ComplexMode>,
    reserve_working_mem: bool,
) -> Result<Vec<f32>, TilerError> {
    let SlotPlaneParams {
        src_band,
        eff_bbox,
        eff_crs,
        w,
        h,
        poly_mask,
        resample,
        nodata_override,
        return_mask,
        sub_unscale,
        ortho,
        native_preview,
    } = *params;
    match asset {
        StacRasterAsset::Cog(cog) => {
            let single_cog = [Arc::clone(cog)];
            let single_band = match complex_mode {
                Some(mode) => RenderStyle::Complex {
                    band_1based: src_band,
                    mode,
                    rescale: (0.0, 1.0),
                    colormap: ColormapName::Grayscale,
                },
                None => RenderStyle::SingleBand {
                    band_1based: src_band,
                    rescale: (0.0, 1.0),
                    colormap: ColormapName::Grayscale,
                },
            };
            let req = BboxRenderRequest {
                bbox: eff_bbox,
                dst_crs: eff_crs,
                native_preview,
                width: w as u32,
                height: h as u32,
                poly_mask,
                style: &single_band,
                resample,
                format: OutputFormat::RawF32,
                nodata_override,
                custom_lut: None,
                color_formula: None,
                return_mask,
                unscale: sub_unscale,
                ortho,
            };
            let raw = if reserve_working_mem {
                Box::pin(render_same_grid_bbox_with_ortho(ctx, &single_cog, &req)).await?
            } else {
                Box::pin(render_same_grid_bbox_preleased(ctx, &single_cog, &req)).await?
            };
            Ok(le_bytes_to_f32_vec(&raw, w * h))
        }
        #[cfg(feature = "zarr")]
        StacRasterAsset::Zarr(zarr) => {
            crate::zarr::sample_zarr_plane(
                zarr, eff_bbox, eff_crs, w as u32, h as u32, poly_mask, resample,
                nodata_override, sub_unscale, native_preview,
            )
            .await
        }
        #[cfg(not(feature = "zarr"))]
        StacRasterAsset::_Phantom(_, never) => match *never {},
    }
}

/// Parameters for footprint mask resolution across STAC asset slots.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SlotFootprintParams<'a> {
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
    /// Pre-compiled constant-1 mask band style.
    pub mask_band: &'a RenderStyle,
    /// Orthorectification options.
    pub ortho: &'a OrthoOptions,
}

pub(crate) async fn sample_slot_footprint_with_mask_band<
    S: CogBlockStore,
    Z: crate::stac::ZarrByteStore,
>(
    ctx: &TilerContext<S>,
    asset: &StacRasterAsset<Z>,
    p: &SlotFootprintParams<'_>,
) -> Result<Vec<bool>, TilerError> {
    match asset {
        StacRasterAsset::Cog(cog) => {
            let single_cog = [Arc::clone(cog)];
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
            ))
            .await?;
            Ok(raw
                .chunks_exact(4)
                .take(p.w * p.h)
                .map(|c| !f32::from_le_bytes([c[0], c[1], c[2], c[3]]).is_nan())
                .collect())
        }
        #[cfg(feature = "zarr")]
        StacRasterAsset::Zarr(zarr) => Ok(crate::zarr::sample_zarr_footprint(
            zarr, p.eff_bbox, p.eff_crs, p.w as u32, p.h as u32, p.poly_mask,
        )),
        #[cfg(not(feature = "zarr"))]
        StacRasterAsset::_Phantom(_, never) => match *never {},
    }
}

/// Combined slot footprint mask across all bands referenced by `prog`, using
/// [`EpochFootprintMode::Union`] (OR) or [`EpochFootprintMode::Intersection`] (AND).
pub(crate) async fn resolve_expr_footprint_mask_with_mode<
    S: CogBlockStore,
    Z: crate::stac::ZarrByteStore,
>(
    ctx: &TilerContext<S>,
    assets: &[StacRasterAsset<Z>],
    prog: &ExprProgram,
    params: &SlotFootprintParams<'_>,
    mode: EpochFootprintMode,
    cache: &mut Vec<(usize, Vec<bool>)>,
) -> Result<Vec<bool>, TilerError> {
    let slots: Vec<usize> = if prog.used_bands.is_empty() {
        vec![0]
    } else {
        let mut s = Vec::new();
        for &b in &prog.used_bands {
            let idx = (b - 1) as usize;
            if !s.contains(&idx) {
                s.push(idx);
            }
        }
        s
    };
    let mut combined = vec![mode == EpochFootprintMode::Intersection; params.w * params.h];
    for slot in slots {
        let cached_idx = match cache.iter().position(|(k, _)| *k == slot) {
            Some(pos) => pos,
            None => {
                let mask_vec =
                    sample_slot_footprint_with_mask_band(ctx, &assets[slot], params).await?;
                cache.push((slot, mask_vec));
                cache.len() - 1
            }
        };
        let mask_vec = &cache[cached_idx].1;
        match mode {
            EpochFootprintMode::Union => {
                for (dst, &v) in combined.iter_mut().zip(mask_vec.iter()) {
                    *dst |= v;
                }
            }
            EpochFootprintMode::Intersection => {
                for (dst, &v) in combined.iter_mut().zip(mask_vec.iter()) {
                    *dst &= v;
                }
            }
        }
    }
    Ok(combined)
}

/// Combined slot footprint OR-mask across all bands referenced by `prog`.
pub(crate) async fn resolve_expr_footprint_mask<S: CogBlockStore, Z: crate::stac::ZarrByteStore>(
    ctx: &TilerContext<S>,
    assets: &[StacRasterAsset<Z>],
    prog: &ExprProgram,
    params: &SlotFootprintParams<'_>,
    cache: &mut Vec<(usize, Vec<bool>)>,
) -> Result<Vec<bool>, TilerError> {
    resolve_expr_footprint_mask_with_mode(
        ctx, assets, prog, params, EpochFootprintMode::Union, cache,
    )
    .await
}

/// Evaluate an [`ExprProgram`] over planar `f32` slot planes, respecting `Op::Where` NaN-propagation.
pub fn eval_expr_on_planes(
    prog: &ExprProgram,
    planes: &[Vec<f32>],
    n: usize,
) -> Result<Vec<f32>, TilerError> {
    let max_b = planes.len();
    for &b in &prog.used_bands {
        if (b as usize) == 0 || (b as usize) > max_b {
            return Err(TilerError::BadRequest(format!(
                "expression band b{b} out of range (dataset has {max_b} slots)"
            )));
        }
    }
    let allow_nan = prog.contains_where();
    let mut out = vec![f32::NAN; n];
    let mut b_vals = vec![0.0_f32; prog.used_bands.len()];
    for (i, dst) in out.iter_mut().enumerate() {
        let mut all_valid = true;
        for (slot, &b1) in prog.used_bands.iter().enumerate() {
            let v = planes[(b1 - 1) as usize][i];
            if !v.is_finite() {
                if allow_nan {
                    b_vals[slot] = f32::NAN;
                    continue;
                }
                all_valid = false;
                break;
            }
            b_vals[slot] = v;
        }
        if all_valid {
            let r = prog.eval(&b_vals);
            if r.is_finite() {
                *dst = r;
            }
        }
    }
    Ok(out)
}

fn push_checked_slots(
    out: &mut Vec<usize>,
    bands: &[u16],
    max_assets: usize,
    dedup: bool,
    err_prefix: &str,
) -> Result<(), TilerError> {
    for &b1 in bands {
        if b1 == 0 || (b1 as usize) > max_assets {
            return Err(TilerError::BadRequest(format!(
                "{err_prefix} b{b1} out of range for {max_assets} asset(s)"
            )));
        }
        let idx = (b1 - 1) as usize;
        if !dedup || !out.contains(&idx) {
            out.push(idx);
        }
    }
    Ok(())
}

/// Read co-registered `(C, H, W)` [`RasterBuffer`] from arbitrary mixed-resolution / mixed-format
/// [`StacRasterAsset`]s aligned to `geobox`.
pub async fn read_mixed_raster_geobox<S: CogBlockStore, Z: crate::stac::ZarrByteStore>(
    ctx: &TilerContext<S>,
    assets: &[StacRasterAsset<Z>],
    slot_bands: Option<&[u16]>,
    slot_names: &[String],
    geobox: &GeoBox,
    opts: &ReadOpts,
) -> Result<RasterBuffer, TilerError> {
    if assets.is_empty() {
        return Err(TilerError::BadRequest("no STAC assets provided".into()));
    }
    let halo = opts.bands.halo_pixels();
    let work_geobox = if halo > 0 {
        geobox.pad_pixels(halo as u32)?
    } else {
        geobox.clone()
    };
    let (w, h) = (work_geobox.width as usize, work_geobox.height as usize);
    let n = w * h;
    let work_bbox = work_geobox.bounds();
    let nodata_f32 = opts.nodata_override;

    let mut needed_slots = Vec::new();
    let progs: Option<Vec<ExprProgram>> = match &opts.bands {
        BandSelection::All => {
            needed_slots.extend(0..assets.len());
            None
        }
        BandSelection::Indices(indices) | BandSelection::Speckle { bands_1based: indices, .. } => {
            push_checked_slots(&mut needed_slots, indices, assets.len(), false, "band index")?;
            None
        }
        BandSelection::Complex { band_1based, .. } => {
            push_checked_slots(&mut needed_slots, &[*band_1based], assets.len(), false, "band index")?;
            None
        }
        BandSelection::ComplexCoherence { bands_1based, .. } => {
            push_checked_slots(&mut needed_slots, bands_1based, assets.len(), false, "band index")?;
            None
        }
        BandSelection::Pansharpen { bands_1based, band_count, .. } => {
            let cnt = (*band_count as usize).min(5);
            push_checked_slots(&mut needed_slots, &bands_1based[..cnt], assets.len(), false, "band index")?;
            None
        }
        BandSelection::Expr(prog) => {
            push_checked_slots(&mut needed_slots, &prog.used_bands, assets.len(), true, "expression band")?;
            Some(vec![prog.clone()])
        }
        BandSelection::ExprMulti(exprs) => {
            for prog in exprs {
                push_checked_slots(&mut needed_slots, &prog.used_bands, assets.len(), true, "expression band")?;
            }
            Some(exprs.clone())
        }
    };

    // Reserve aggregate working memory once at the request level before concurrent per-asset
    // sub-renders so oversized multi-asset requests fail fast with `TooLarge` (413) instead of
    // self-contending into retryable `Busy` (503) (#1759).
    let _req_lease = reserve_multi_asset_planes_working_mem(
        &ctx.working_mem,
        w,
        h,
        needed_slots.len(),
    )?;

    let work_crs = &work_geobox.crs;
    let sample_futs = needed_slots.iter().map(|&slot| {
        let asset = &assets[slot];
        let src_b = slot_bands.and_then(|sb| sb.get(slot).copied()).unwrap_or(1);
        async move {
            let plane = sample_slot_plane_preleased(
                ctx,
                asset,
                &SlotPlaneParams {
                    src_band: src_b,
                    eff_bbox: work_bbox,
                    eff_crs: work_crs,
                    w,
                    h,
                    poly_mask: None,
                    resample: opts.resample,
                    nodata_override: nodata_f32,
                    return_mask: opts.return_mask,
                    sub_unscale: opts.unscale,
                    ortho: &opts.ortho,
                    native_preview: false,
                },
            )
            .await?;
            Ok::<_, TilerError>((slot, plane))
        }
    });
    let sampled = try_join_all(sample_futs).await?;

    let (dst_w, dst_h) = (geobox.width as usize, geobox.height as usize);
    let (out_planes, band_meta): (Vec<Vec<f32>>, Vec<BandMeta>) = if let Some(exprs) = progs {
        let mut full_slots: Vec<Vec<f32>> = vec![Vec::new(); assets.len()];
        for (slot, plane) in sampled {
            full_slots[slot] = plane;
        }
        let mut out_p = Vec::with_capacity(exprs.len());
        let mut metas = Vec::with_capacity(exprs.len());
        for (ei, prog) in exprs.iter().enumerate() {
            let plane = if prog.halo_pixels() > 0 {
                let input_slices: Vec<&[f32]> = prog
                    .used_bands
                    .iter()
                    .map(|&b1| full_slots[(b1 - 1) as usize].as_slice())
                    .collect();
                let mut cropped = vec![f32::NAN; dst_w * dst_h];
                block_in_place_if_multithread(n >= 65_536, || {
                    prog.eval_plane_with_halo(&input_slices, w, h, &mut cropped);
                });
                cropped
            } else {
                let p = block_in_place_if_multithread(n >= 65_536, || {
                    eval_expr_on_planes(prog, &full_slots, n)
                })?;
                if halo > 0 { crop_2d_f32(&p, w, halo, dst_w, dst_h) } else { p }
            };
            out_p.push(plane);
            metas.push(BandMeta {
                name: format!("expr{}", ei + 1),
                source_sample_type: SampleType::Float32,
                ..Default::default()
            });
        }
        (out_p, metas)
    } else {
        let mut out_p = Vec::with_capacity(sampled.len());
        let mut metas = Vec::with_capacity(sampled.len());
        for (slot, plane) in sampled {
            out_p.push(if halo > 0 {
                crop_2d_f32(&plane, w, halo, dst_w, dst_h)
            } else {
                plane
            });
            metas.push(BandMeta {
                name: slot_names
                    .get(slot)
                    .cloned()
                    .unwrap_or_else(|| format!("b{}", slot + 1)),
                source_sample_type: assets[slot].sample_type(),
                ..Default::default()
            });
        }
        (out_p, metas)
    };

    Ok(f32_planes_to_raster_buffer(geobox.clone(), out_planes, band_meta))
}
