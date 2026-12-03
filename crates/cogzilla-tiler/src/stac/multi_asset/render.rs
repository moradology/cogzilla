//! Multi-asset bbox rendering orchestration: `render_multi_asset_bbox_with_ortho`
//! and `render_mixed_raster_bbox_with_ortho`.

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::{ColormapName, CustomColormap, ExprProgram};

use crate::bbox::core::{BboxRenderRequest, reserve_multi_asset_planes_working_mem};
use crate::bbox::mixed_grid::dem::try_render_all_cog_dem;
use crate::bbox::mixed_grid::pansharpen::{PansharpenStripParams, render_pansharpen_strips};
use crate::bbox::mixed_grid::{
    MixedPlanesEncodeParams, cog_native_crs_and_bbox, evaluate_and_encode_mixed_planes,
    render_mixed_grid_bbox_with_ortho, target_grid_asset_index,
    try_render_exact_f64_multi_cog_bbox,
};
use crate::block_store::CogBlockStore;
use crate::context::TilerContext;
use crate::error::TilerError;
use crate::plan::RenderStyle;
use crate::stac::assets::StacRasterAsset;

use super::{
    apply_bool_mask_nan, collect_needed_bands, pad_bbox_for_halo, resolve_expr_footprint_mask,
    sample_slot_plane_mode_preleased, sample_slot_plane_preleased, slot_band_at,
};

/// Render a multi-asset request where each slot in `cogs` selects a specific 1-based band
/// from `asset_bands`, with explicit RPC00B height / DEM orthorectification options.
pub async fn render_multi_asset_bbox_with_ortho<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    asset_bands: &[u16],
    req: &crate::bbox::BboxRenderRequest<'_>,
) -> Result<Bytes, TilerError> {
    render_mixed_grid_bbox_with_ortho(ctx, cogs, req, Some(asset_bands)).await
}

/// Format-polymorphic multi-asset renderer supporting COG+COG, Zarr+Zarr, and mixed COG+Zarr
/// compositing, band math, DEM, Terrain, Speckle, Complex/Coherence, SarRgb, Lupton asinh RGB
/// (CPU + GPU), and HPM pansharpening (CPU + GPU) (#715, #856).
pub async fn render_mixed_raster_bbox_with_ortho<
    S: CogBlockStore,
    Z: crate::stac::ZarrByteStore,
>(
    ctx: &TilerContext<S>,
    assets: &[StacRasterAsset<Z>],
    req: &crate::bbox::BboxRenderRequest<'_>,
    asset_bands: Option<&[u16]>,
) -> Result<Bytes, TilerError> {
    let crate::bbox::BboxRenderRequest {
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
    let w = (width as usize).clamp(1, 4096);
    let h = (height as usize).clamp(1, 4096);
    if let Some(pm) = poly_mask {
        pm.check_work_budget(w.saturating_mul(h))
            .map_err(|e| TilerError::PayloadTooLarge(e.to_string()))?;
    }

    if assets.iter().all(|a| matches!(a, StacRasterAsset::Cog(_))) {
        let cogs: Vec<Arc<OpenedCog>> = assets.iter().filter_map(|a| a.as_cog().cloned()).collect();
        if let Some(bytes) = try_render_all_cog_dem(
            ctx,
            &cogs,
            &BboxRenderRequest {
                bbox,
                dst_crs,
                native_preview,
                width: w as u32,
                height: h as u32,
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
            },
            asset_bands,
        )
        .await?
        {
            return Ok(bytes);
        }
        if let Some(bytes) = try_render_exact_f64_multi_cog_bbox(ctx, &cogs, req, asset_bands).await? {
            return Ok(bytes);
        }
    }

    let grid_idx = target_grid_asset_index(assets.len(), bands);
    let native_crs_owned;
    let (eff_bbox, eff_crs) = if native_preview && !assets.is_empty() {
        match &assets[grid_idx] {
            StacRasterAsset::Cog(cog0) => {
                let (crs, native_bbox) = cog_native_crs_and_bbox(cog0)?;
                native_crs_owned = crs;
                (native_bbox, &native_crs_owned)
            }
            #[cfg(feature = "zarr")]
            StacRasterAsset::Zarr(z0) => {
                native_crs_owned = z0.geo.crs.model.clone();
                (z0.geo.bounds, &native_crs_owned)
            }
            #[cfg(not(feature = "zarr"))]
            StacRasterAsset::_Phantom(_, never) => match *never {},
        }
    } else {
        (bbox, dst_crs)
    };

    let needed = collect_needed_bands(bands, assets.len() as u16)?;

    if let RenderStyle::Pansharpen {
        bands_1based, band_count, params, ms_resample, rescale_min, rescale_max,
    } = bands
    {
        if !assets.iter().all(|a| matches!(a, StacRasterAsset::Cog(_))) {
            return Err(TilerError::BadRequest("pansharpen algorithm requires COG assets".into()));
        }
        let cogs: Vec<Arc<OpenedCog>> = assets.iter().filter_map(|a| a.as_cog().cloned()).collect();
        return render_pansharpen_strips(
            ctx,
            &cogs,
            &PansharpenStripParams {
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
            let step_x = ((eff_bbox[2] - eff_bbox[0]) / (w.max(1) as f64)).abs().max(1e-12);
            let resolved = algorithm.resolve_for_pixel_size(step_x);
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
    let _req_lease = reserve_multi_asset_planes_working_mem(
        &ctx.working_mem,
        est_w,
        est_h,
        est_planes,
    )?;

    if let RenderStyle::ComplexCoherence { bands_1based, window, .. } = bands {
        let halo = usize::from(*window) / 2;
        let (pad_bbox, pw, ph) = pad_bbox_for_halo(eff_bbox, w, h, halo);
        let mut comp_pairs = Vec::with_capacity(2);
        for &b1 in bands_1based {
            let src_band = slot_band_at(asset_bands, b1);
            let asset = &assets[(b1 - 1) as usize];
            let slot_params = super::SlotPlaneParams {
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
            let re = sample_slot_plane_mode_preleased(
                ctx, asset, &slot_params, Some(cogzilla_raster::ComplexMode::Real),
            )
            .await?;
            let im = sample_slot_plane_mode_preleased(
                ctx, asset, &slot_params, Some(cogzilla_raster::ComplexMode::Imag),
            )
            .await?;
            comp_pairs.push((re, im));
        }
        let mut coh = cogzilla_kernel::eval_coherence_plane(
            &comp_pairs[0].0, &comp_pairs[0].1, &comp_pairs[1].0, &comp_pairs[1].1, w, h, halo,
        );
        if let Some(pm) = poly_mask {
            apply_bool_mask_nan(&mut coh, &pm.rasterize_all_touched(w, h, eff_bbox, eff_crs));
        }
        planes.push((0, coh));
    } else {
        for &b1 in &needed {
            let src_band = slot_band_at(asset_bands, b1);
            let vals = if any_halo > 0 {
                let (pad_bbox, pw, ph) = pad_bbox_for_halo(eff_bbox, w, h, any_halo);
                let padded = sample_slot_plane_preleased(
                    ctx,
                    &assets[(b1 - 1) as usize],
                    &super::SlotPlaneParams {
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
                    },
                )
                .await?;
                if let Some((_, filter_alg)) = speckle_cfg {
                    let mut filtered =
                        cogzilla_kernel::speckle_filter_plane(&padded, w, h, filter_alg);
                    if let Some(ref keep) = halo_poly_keep {
                        apply_bool_mask_nan(&mut filtered, keep);
                    }
                    filtered
                } else {
                    padded
                }
            } else {
                sample_slot_plane_mode_preleased(
                    ctx,
                    &assets[(b1 - 1) as usize],
                    &super::SlotPlaneParams {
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
                        native_preview: native_preview && assets.len() == 1,
                    },
                    slot_complex_mode,
                )
                .await?
            };
            planes.push((b1, vals));
        }
    }

    let prog_needs_mask = |p: &ExprProgram| p.used_bands.is_empty() || p.contains_where();
    let mut single_cog_masks: Vec<(usize, Vec<bool>)> = Vec::new();
    let mask_band = RenderStyle::ExprVm {
        prog: ExprProgram::compile("1").map_err(TilerError::BadRequest)?,
        rescale: (0.0, 1.0),
        colormap: ColormapName::Grayscale,
    };
    let mut expr_valid_mask: Option<Vec<bool>> = None;
    let mut expr_rgb_masks: [Option<Vec<bool>>; 3] = [None, None, None];
    let mut expr_multi_masks: Vec<Option<Vec<bool>>> = Vec::new();
    let expr_progs: &[ExprProgram] = match bands {
        RenderStyle::ExprVm { prog, .. } => std::slice::from_ref(prog),
        RenderStyle::ExprRgb { progs, .. } => progs.as_slice(),
        RenderStyle::ExprMulti { progs } => progs.as_slice(),
        _ => &[],
    };
    if !expr_progs.is_empty() {
        let mut resolved = Vec::with_capacity(expr_progs.len());
        let fp_params = super::SlotFootprintParams {
            eff_bbox,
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
                        ctx, assets, prog, &fp_params, &mut single_cog_masks,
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
