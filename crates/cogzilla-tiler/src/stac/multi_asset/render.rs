//! Multi-asset bbox rendering orchestration: `render_multi_asset_bbox`,
//! `render_multi_asset_bbox_with_ortho`, `render_mixed_grid_bbox_with_ortho`, and
//! `render_mixed_raster_bbox_with_ortho`.

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::{
    ColorFormula, ColormapName, CustomColormap, ExprProgram, OutputFormat, ResampleMode,
};
use cogzilla_proj::CrsModel;
use cogzilla_zonal::PolygonMask;

use crate::block_store::CogBlockStore;
use crate::cog::{BandRequest, TilerContext, needs_source_unscale};
use crate::error::TilerError;
use crate::ortho::OrthoOptions;
use crate::stac::assets::StacRasterAsset;

use super::dem::{eval_dem_planes, try_render_all_cog_dem};
use super::encode::{EvaluatedPlanes, encode_raw_or_npy, encode_visual_rgba};
use super::pansharpen::render_pansharpen_strips;
use super::{
    collect_needed_bands, resolve_expr_footprint_mask, sample_slot_plane, sample_slot_plane_mode,
};

/// Render a multi-asset request where each slot in `cogs` selects a specific 1-based band
/// from `asset_bands` (for multi-asset STAC `?asset_bidx=a|2&asset_bidx=b|1`).
#[allow(clippy::too_many_arguments)]
pub async fn render_multi_asset_bbox<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    asset_bands: &[u16],
    bbox: [f64; 4],
    dst_crs: &CrsModel,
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
) -> Result<Bytes, TilerError> {
    let w = (width as usize).clamp(1, 4096);
    let h = (height as usize).clamp(1, 4096);
    if let Some(pm) = poly_mask {
        pm.check_work_budget(w.saturating_mul(h))
            .map_err(|e| TilerError::PayloadTooLarge(e.to_string()))?;
    }
    render_mixed_grid_bbox_with_ortho(
        ctx,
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
        Some(asset_bands),
        &OrthoOptions::default(),
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub async fn render_multi_asset_bbox_with_ortho<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    asset_bands: &[u16],
    bbox: [f64; 4],
    dst_crs: &CrsModel,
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
    ortho: &OrthoOptions,
) -> Result<Bytes, TilerError> {
    let w = (width as usize).clamp(1, 4096);
    let h = (height as usize).clamp(1, 4096);
    if let Some(pm) = poly_mask {
        pm.check_work_budget(w.saturating_mul(h))
            .map_err(|e| TilerError::PayloadTooLarge(e.to_string()))?;
    }
    render_mixed_grid_bbox_with_ortho(
        ctx,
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
        Some(asset_bands),
        ortho,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub async fn render_mixed_grid_bbox_with_ortho<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    bbox: [f64; 4],
    dst_crs: &CrsModel,
    native_preview: bool,
    w: usize,
    h: usize,
    poly_mask: Option<&PolygonMask>,
    bands: &BandRequest,
    resample: ResampleMode,
    format: OutputFormat,
    nodata_override: Option<f32>,
    custom_lut: Option<&CustomColormap>,
    color_formula: Option<&ColorFormula>,
    return_mask: bool,
    unscale: bool,
    asset_bands: Option<&[u16]>,
    ortho: &OrthoOptions,
) -> Result<Bytes, TilerError> {
    let assets: Vec<StacRasterAsset> = cogs.iter().cloned().map(StacRasterAsset::Cog).collect();
    render_mixed_raster_bbox_with_ortho(
        ctx,
        &assets,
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
        asset_bands,
        ortho,
    )
    .await
}

/// Format-polymorphic multi-asset renderer supporting COG+COG, Zarr+Zarr, and mixed COG+Zarr
/// compositing, band math, DEM, Terrain, Speckle, Complex/Coherence, SarRgb, Lupton asinh RGB
/// (CPU + GPU), and HPM pansharpening (CPU + GPU) (#715, #856).
#[allow(clippy::too_many_arguments)]
pub async fn render_mixed_raster_bbox_with_ortho<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    assets: &[StacRasterAsset],
    bbox: [f64; 4],
    dst_crs: &CrsModel,
    native_preview: bool,
    w: usize,
    h: usize,
    poly_mask: Option<&PolygonMask>,
    bands: &BandRequest,
    resample: ResampleMode,
    format: OutputFormat,
    nodata_override: Option<f32>,
    custom_lut: Option<&CustomColormap>,
    color_formula: Option<&ColorFormula>,
    return_mask: bool,
    unscale: bool,
    asset_bands: Option<&[u16]>,
    ortho: &OrthoOptions,
) -> Result<Bytes, TilerError> {
    let w = w.clamp(1, 4096);
    let h = h.clamp(1, 4096);
    if let Some(pm) = poly_mask {
        pm.check_work_budget(w.saturating_mul(h))
            .map_err(|e| TilerError::PayloadTooLarge(e.to_string()))?;
    }

    if let Some(bytes) = try_render_all_cog_dem(
        ctx,
        assets,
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
        asset_bands,
        ortho,
    )
    .await?
    {
        return Ok(bytes);
    }

    // When `native_preview` is requested on a mixed-grid multi-COG / STAC composite, sample all
    // assets into the anchor asset's (`assets[0]`, or `PAN` for pansharpen) native CRS and native
    // full-resolution bounds so output pixels match the native GeoTIFF georeferencing header.
    let grid_idx = match bands {
        BandRequest::Pansharpen {
            bands_1based,
            band_count,
            ..
        } if assets.len() > 1 => {
            let last_idx = usize::from(*band_count).saturating_sub(1).min(4);
            usize::from(bands_1based[last_idx].saturating_sub(1)).min(assets.len() - 1)
        }
        _ => 0,
    };
    let native_crs_owned;
    let (eff_bbox, eff_crs) = if native_preview && !assets.is_empty() {
        match &assets[grid_idx] {
            StacRasterAsset::Cog(cog0) => {
                native_crs_owned = CrsModel::from_geo_keys(&cog0.index.geo_keys)?;
                let full = cog0.index.full_res();
                let a = &full.pixel_to_crs;
                let corners = [
                    a.forward(0.0, 0.0),
                    a.forward(full.width as f64, 0.0),
                    a.forward(0.0, full.height as f64),
                    a.forward(full.width as f64, full.height as f64),
                ];
                let min_x = corners.iter().map(|c| c.0).fold(f64::INFINITY, f64::min);
                let max_x = corners.iter().map(|c| c.0).fold(f64::NEG_INFINITY, f64::max);
                let min_y = corners.iter().map(|c| c.1).fold(f64::INFINITY, f64::min);
                let max_y = corners.iter().map(|c| c.1).fold(f64::NEG_INFINITY, f64::max);
                ([min_x, min_y, max_x, max_y], &native_crs_owned)
            }
            StacRasterAsset::Zarr(z0) => {
                if let Some((zb, zcrs)) = z0.native_grid() {
                    native_crs_owned = zcrs;
                    (zb, &native_crs_owned)
                } else {
                    (bbox, dst_crs)
                }
            }
        }
    } else {
        (bbox, dst_crs)
    };

    let needed = collect_needed_bands(bands, assets.len() as u16)?;

    if let BandRequest::Pansharpen {
        bands_1based,
        band_count,
        params,
        ms_resample,
        rescale_min,
        rescale_max,
    } = bands
    {
        if !assets.iter().all(|a| matches!(a, StacRasterAsset::Cog(_))) {
            return Err(TilerError::BadRequest(
                "pansharpen algorithm requires COG assets".into(),
            ));
        }
        let cogs: Vec<Arc<OpenedCog>> = assets.iter().filter_map(|a| a.as_cog().cloned()).collect();
        return render_pansharpen_strips(
            ctx,
            &cogs,
            asset_bands,
            eff_bbox,
            eff_crs,
            w,
            h,
            poly_mask,
            bands_1based,
            *band_count,
            params,
            *ms_resample,
            resample,
            *rescale_min,
            *rescale_max,
            format,
            nodata_override,
            color_formula,
            return_mask,
            unscale,
        )
        .await;
    }

    let sub_unscale = unscale
        && (needs_source_unscale(bands, format)
            || custom_lut.is_some_and(CustomColormap::uses_direct_lookup));
    let mut planes: Vec<(u16, Vec<f32>)> = Vec::with_capacity(needed.len());
    let slot_complex_mode = match bands {
        BandRequest::Complex { mode, .. } => Some(*mode),
        _ => None,
    };
    let speckle_cfg = match bands {
        BandRequest::Speckle {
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
        BandRequest::Dem { algorithm, .. } => {
            let step_x = ((eff_bbox[2] - eff_bbox[0]) / (w.max(1) as f64))
                .abs()
                .max(1e-12);
            let resolved = algorithm.resolve_for_pixel_size(step_x);
            Some((resolved, resolved.halo_pixels().max(1) as usize))
        }
        _ => None,
    };
    let dem_poly_keep = dem_halo
        .and_then(|_| poly_mask.map(|pm| pm.rasterize_all_touched(w, h, eff_bbox, eff_crs)));
    let expr_halo = match bands {
        BandRequest::CustomExpr { .. }
        | BandRequest::CustomExprRgb { .. }
        | BandRequest::CustomExprMulti { .. } => bands.halo_out_px(),
        _ => 0,
    };
    let spatial_halo = speckle_cfg.map_or(expr_halo, |(h, _)| h);
    let halo_poly_keep = (spatial_halo > 0)
        .then(|| poly_mask.map(|pm| pm.rasterize_all_touched(w, h, eff_bbox, eff_crs)))
        .flatten();

    if let BandRequest::ComplexCoherence {
        bands_1based,
        window,
        ..
    } = bands
    {
        let halo = usize::from(*window) / 2;
        let step_x = (eff_bbox[2] - eff_bbox[0]) / (w.max(1) as f64);
        let step_y = (eff_bbox[3] - eff_bbox[1]) / (h.max(1) as f64);
        let pad_bbox = [
            eff_bbox[0] - (halo as f64) * step_x,
            eff_bbox[1] - (halo as f64) * step_y,
            eff_bbox[2] + (halo as f64) * step_x,
            eff_bbox[3] + (halo as f64) * step_y,
        ];
        let pw = w + 2 * halo;
        let ph = h + 2 * halo;
        let mut comp_pairs = Vec::with_capacity(2);
        for &b1 in bands_1based {
            let src_band = asset_bands
                .and_then(|ab| ab.get((b1 - 1) as usize).copied())
                .unwrap_or(1);
            let asset = &assets[(b1 - 1) as usize];
            let re = sample_slot_plane_mode(
                ctx,
                asset,
                src_band,
                pad_bbox,
                eff_crs,
                pw,
                ph,
                None,
                resample,
                nodata_override,
                return_mask,
                sub_unscale,
                ortho,
                false,
                Some(cogzilla_raster::ComplexMode::Real),
            )
            .await?;
            let im = sample_slot_plane_mode(
                ctx,
                asset,
                src_band,
                pad_bbox,
                eff_crs,
                pw,
                ph,
                None,
                resample,
                nodata_override,
                return_mask,
                sub_unscale,
                ortho,
                false,
                Some(cogzilla_raster::ComplexMode::Imag),
            )
            .await?;
            comp_pairs.push((re, im));
        }
        let mut coh = cogzilla_kernel::eval_coherence_plane(
            &comp_pairs[0].0,
            &comp_pairs[0].1,
            &comp_pairs[1].0,
            &comp_pairs[1].1,
            w,
            h,
            halo,
        );
        if let Some(pm) = poly_mask {
            let keep = pm.rasterize_all_touched(w, h, eff_bbox, eff_crs);
            for (px, &ok) in coh.iter_mut().zip(keep.iter()) {
                if !ok {
                    *px = f32::NAN;
                }
            }
        }
        planes.push((0, coh));
    } else {
        for &b1 in &needed {
            let src_band = asset_bands
                .and_then(|ab| ab.get((b1 - 1) as usize).copied())
                .unwrap_or(1);
            let vals = if spatial_halo > 0 {
                let step_x = (eff_bbox[2] - eff_bbox[0]) / (w.max(1) as f64);
                let step_y = (eff_bbox[3] - eff_bbox[1]) / (h.max(1) as f64);
                let pad_bbox = [
                    eff_bbox[0] - (spatial_halo as f64) * step_x,
                    eff_bbox[1] - (spatial_halo as f64) * step_y,
                    eff_bbox[2] + (spatial_halo as f64) * step_x,
                    eff_bbox[3] + (spatial_halo as f64) * step_y,
                ];
                let pw = w + 2 * spatial_halo;
                let ph = h + 2 * spatial_halo;
                let padded = sample_slot_plane(
                    ctx,
                    &assets[(b1 - 1) as usize],
                    src_band,
                    pad_bbox,
                    eff_crs,
                    pw,
                    ph,
                    None,
                    resample,
                    nodata_override,
                    return_mask,
                    sub_unscale,
                    ortho,
                    false,
                )
                .await?;
                if let Some((_, filter_alg)) = speckle_cfg {
                    let mut filtered =
                        cogzilla_kernel::speckle_filter_plane(&padded, w, h, filter_alg);
                    if let Some(ref keep) = halo_poly_keep {
                        for (px, &ok) in filtered.iter_mut().zip(keep.iter()) {
                            if !ok {
                                *px = f32::NAN;
                            }
                        }
                    }
                    filtered
                } else {
                    padded
                }
            } else if let Some((_, halo)) = dem_halo {
                let step_x = (eff_bbox[2] - eff_bbox[0]) / (w.max(1) as f64);
                let step_y = (eff_bbox[3] - eff_bbox[1]) / (h.max(1) as f64);
                let pad_bbox = [
                    eff_bbox[0] - (halo as f64) * step_x,
                    eff_bbox[1] - (halo as f64) * step_y,
                    eff_bbox[2] + (halo as f64) * step_x,
                    eff_bbox[3] + (halo as f64) * step_y,
                ];
                let pw = w + 2 * halo;
                let ph = h + 2 * halo;
                sample_slot_plane(
                    ctx,
                    &assets[(b1 - 1) as usize],
                    src_band,
                    pad_bbox,
                    eff_crs,
                    pw,
                    ph,
                    None,
                    resample,
                    nodata_override,
                    return_mask,
                    sub_unscale,
                    ortho,
                    false,
                )
                .await?
            } else {
                sample_slot_plane_mode(
                    ctx,
                    &assets[(b1 - 1) as usize],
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
                    native_preview && assets.len() == 1,
                    slot_complex_mode,
                )
                .await?
            };
            planes.push((b1, vals));
        }
    }

    let prog_needs_mask =
        |p: &ExprProgram| p.used_bands.is_empty() || p.contains_where();
    let mut single_cog_masks: Vec<(usize, Vec<bool>)> = Vec::new();
    let one_prog = ExprProgram::compile("1").map_err(TilerError::BadRequest)?;
    let mask_band = BandRequest::CustomExpr {
        prog: one_prog,
        rescale: (0.0, 1.0),
        colormap: ColormapName::Grayscale,
    };
    let mut expr_valid_mask: Option<Vec<bool>> = None;
    let mut expr_rgb_masks: [Option<Vec<bool>>; 3] = [None, None, None];
    let mut expr_multi_masks: Vec<Option<Vec<bool>>> = Vec::new();
    match bands {
        BandRequest::CustomExpr { prog, .. } if prog_needs_mask(prog) => {
            expr_valid_mask = Some(
                resolve_expr_footprint_mask(
                    ctx,
                    assets,
                    prog,
                    eff_bbox,
                    eff_crs,
                    w,
                    h,
                    poly_mask,
                    &mask_band,
                    ortho,
                    &mut single_cog_masks,
                )
                .await?,
            );
        }
        BandRequest::CustomExprRgb { progs, .. } => {
            for c_idx in 0..3 {
                if !prog_needs_mask(&progs[c_idx]) {
                    continue;
                }
                expr_rgb_masks[c_idx] = Some(
                    resolve_expr_footprint_mask(
                        ctx,
                        assets,
                        &progs[c_idx],
                        eff_bbox,
                        eff_crs,
                        w,
                        h,
                        poly_mask,
                        &mask_band,
                        ortho,
                        &mut single_cog_masks,
                    )
                    .await?,
                );
            }
        }
        BandRequest::CustomExprMulti { progs } => {
            expr_multi_masks.resize_with(progs.len(), || None);
            for (p_idx, prog) in progs.iter().enumerate() {
                if !prog_needs_mask(prog) {
                    continue;
                }
                expr_multi_masks[p_idx] = Some(
                    resolve_expr_footprint_mask(
                        ctx,
                        assets,
                        prog,
                        eff_bbox,
                        eff_crs,
                        w,
                        h,
                        poly_mask,
                        &mask_band,
                        ortho,
                        &mut single_cog_masks,
                    )
                    .await?,
                );
            }
        }
        _ => {}
    }

    let get_plane = |b1: u16| -> &[f32] {
        planes
            .iter()
            .find(|(k, _)| *k == b1)
            .map(|(_, v)| v.as_slice())
            .unwrap()
    };

    let (dem_derived, dem_shaded_rgba) = eval_dem_planes(
        bands,
        &get_plane,
        dem_halo,
        dem_poly_keep.as_deref(),
        eff_bbox,
        eff_crs,
        w,
        h,
        custom_lut,
    );

    let terrain_math: Option<Vec<f32>> = match bands {
        BandRequest::Terrain {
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
                            return f32::NAN;
                        }
                        cogzilla_kernel::band_math_nan_to_num(prog.eval(&vals))
                    })
                    .collect(),
            )
        }
        _ => None,
    };

    let speckle_outputs: Option<Vec<Vec<f32>>> = match bands {
        BandRequest::Speckle {
            bands_1based,
            post,
            ..
        } => {
            let input_planes: Vec<Vec<f32>> = bands_1based
                .iter()
                .map(|&b1| get_plane(b1).to_vec())
                .collect();
            Some(match post {
                Some(expr) => cogzilla_kernel::apply_speckle_post_planes(&input_planes, *expr, false),
                None => input_planes,
            })
        }
        BandRequest::ComplexCoherence { .. } => Some(vec![get_plane(0).to_vec()]),
        _ => None,
    };

    let eval_expr_halo_plane =
        |prog: &ExprProgram, valid_mask: Option<&[bool]>| -> Vec<f32> {
            let hp = prog.halo_pixels();
            let fw = w + 2 * hp;
            let fh = h + 2 * hp;
            let pw = w + 2 * expr_halo;
            let mut out_plane = vec![f32::NAN; w * h];
            if hp == expr_halo {
                let p_refs: Vec<&[f32]> = prog.used_bands.iter().map(|&b| get_plane(b)).collect();
                prog.eval_plane_with_halo(&p_refs, fw, fh, &mut out_plane);
            } else {
                let margin = expr_halo - hp;
                let cropped: Vec<Vec<f32>> = prog
                    .used_bands
                    .iter()
                    .map(|&b| {
                        let src = get_plane(b);
                        let mut buf = Vec::with_capacity(fw * fh);
                        for y in 0..fh {
                            let off = (y + margin) * pw + margin;
                            buf.extend_from_slice(&src[off..off + fw]);
                        }
                        buf
                    })
                    .collect();
                let p_refs: Vec<&[f32]> = cropped.iter().map(Vec::as_slice).collect();
                prog.eval_plane_with_halo(&p_refs, fw, fh, &mut out_plane);
            }
            if let Some(m) = valid_mask {
                for (px, &ok) in out_plane.iter_mut().zip(m.iter()) {
                    if !ok {
                        *px = f32::NAN;
                    }
                }
            }
            if let Some(ref keep) = halo_poly_keep {
                for (px, &ok) in out_plane.iter_mut().zip(keep.iter()) {
                    if !ok {
                        *px = f32::NAN;
                    }
                }
            }
            out_plane
        };

    let custom_expr_halo_outs: Option<Vec<Vec<f32>>> = if expr_halo > 0 {
        match bands {
            BandRequest::CustomExpr { prog, .. } => {
                Some(vec![eval_expr_halo_plane(prog, expr_valid_mask.as_deref())])
            }
            BandRequest::CustomExprRgb { progs, .. } => Some(
                progs
                    .iter()
                    .enumerate()
                    .map(|(i, p)| eval_expr_halo_plane(p, expr_rgb_masks[i].as_deref()))
                    .collect(),
            ),
            BandRequest::CustomExprMulti { progs } => Some(
                progs
                    .iter()
                    .enumerate()
                    .map(|(i, p)| {
                        eval_expr_halo_plane(
                            p,
                            expr_multi_masks.get(i).and_then(|m| m.as_deref()),
                        )
                    })
                    .collect(),
            ),
            _ => None,
        }
    } else {
        None
    };

    let ev = EvaluatedPlanes {
        planes: &planes,
        dem_derived: dem_derived.as_deref(),
        dem_shaded_rgba: dem_shaded_rgba.as_deref(),
        terrain_math: terrain_math.as_deref(),
        speckle_outputs: speckle_outputs.as_deref(),
        custom_expr_halo_outs: custom_expr_halo_outs.as_deref(),
        expr_valid_mask: expr_valid_mask.as_deref(),
        expr_rgb_masks: &expr_rgb_masks,
        expr_multi_masks: &expr_multi_masks,
    };

    if matches!(format, OutputFormat::RawF32 | OutputFormat::Npy) {
        return encode_raw_or_npy(ctx, bands, &ev, w, h, format, return_mask);
    }

    encode_visual_rgba(
        ctx,
        bands,
        &ev,
        w,
        h,
        format,
        custom_lut,
        color_formula,
        return_mask,
    )
}
