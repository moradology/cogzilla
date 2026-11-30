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
use crate::stac::server_render::target_grid_asset_index;

use super::dem::{eval_dem_planes, try_render_all_cog_dem};
use super::encode::{EvaluatedPlanes, encode_raw_or_npy, encode_visual_rgba};
use super::pansharpen::render_pansharpen_strips;
use super::{
    apply_bool_mask_nan, collect_needed_bands, crop_2d_f32, pad_bbox_for_halo,
    resolve_expr_footprint_mask, sample_slot_plane, sample_slot_plane_mode, slot_band_at,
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
    render_multi_asset_bbox_with_ortho(
        ctx, cogs, asset_bands, bbox, dst_crs, native_preview, width, height, poly_mask, bands,
        resample, format, nodata_override, custom_lut, color_formula, return_mask, unscale,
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
    render_mixed_grid_bbox_with_ortho(
        ctx, cogs, bbox, dst_crs, native_preview, width as usize, height as usize, poly_mask, bands,
        resample, format, nodata_override, custom_lut, color_formula, return_mask, unscale,
        Some(asset_bands), ortho,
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
        ctx, &assets, bbox, dst_crs, native_preview, w, h, poly_mask, bands, resample, format,
        nodata_override, custom_lut, color_formula, return_mask, unscale, asset_bands, ortho,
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
        ctx, assets, bbox, dst_crs, native_preview, w, h, poly_mask, bands, resample, format,
        nodata_override, custom_lut, color_formula, return_mask, unscale, asset_bands, ortho,
    )
    .await?
    {
        return Ok(bytes);
    }

    let grid_idx = target_grid_asset_index(assets.len(), bands);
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
            StacRasterAsset::Zarr(z0) => match z0.native_grid() {
                Some((zb, zcrs)) => {
                    native_crs_owned = zcrs;
                    (zb, &native_crs_owned)
                }
                None => (bbox, dst_crs),
            },
        }
    } else {
        (bbox, dst_crs)
    };

    let needed = collect_needed_bands(bands, assets.len() as u16)?;

    if let BandRequest::Pansharpen {
        bands_1based, band_count, params, ms_resample, rescale_min, rescale_max,
    } = bands
    {
        if !assets.iter().all(|a| matches!(a, StacRasterAsset::Cog(_))) {
            return Err(TilerError::BadRequest("pansharpen algorithm requires COG assets".into()));
        }
        let cogs: Vec<Arc<OpenedCog>> = assets.iter().filter_map(|a| a.as_cog().cloned()).collect();
        return render_pansharpen_strips(
            ctx, &cogs, asset_bands, eff_bbox, eff_crs, w, h, poly_mask, bands_1based, *band_count,
            params, *ms_resample, resample, *rescale_min, *rescale_max, format, nodata_override,
            color_formula, return_mask, unscale,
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
        BandRequest::Speckle { algorithm, post, .. } => {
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
            let step_x = ((eff_bbox[2] - eff_bbox[0]) / (w.max(1) as f64)).abs().max(1e-12);
            let resolved = algorithm.resolve_for_pixel_size(step_x);
            Some((resolved, resolved.halo_pixels().max(1) as usize))
        }
        _ => None,
    };
    let expr_halo = match bands {
        BandRequest::CustomExpr { .. }
        | BandRequest::CustomExprRgb { .. }
        | BandRequest::CustomExprMulti { .. } => bands.halo_out_px(),
        _ => 0,
    };
    let spatial_halo = speckle_cfg.map_or(expr_halo, |(h, _)| h);
    let any_halo = spatial_halo.max(dem_halo.map_or(0, |(_, h)| h));
    let halo_poly_keep = (any_halo > 0)
        .then(|| poly_mask.map(|pm| pm.rasterize_all_touched(w, h, eff_bbox, eff_crs)))
        .flatten();

    if let BandRequest::ComplexCoherence { bands_1based, window, .. } = bands {
        let halo = usize::from(*window) / 2;
        let (pad_bbox, pw, ph) = pad_bbox_for_halo(eff_bbox, w, h, halo);
        let mut comp_pairs = Vec::with_capacity(2);
        for &b1 in bands_1based {
            let src_band = slot_band_at(asset_bands, b1);
            let asset = &assets[(b1 - 1) as usize];
            let re = sample_slot_plane_mode(
                ctx, asset, src_band, pad_bbox, eff_crs, pw, ph, None, resample, nodata_override,
                return_mask, sub_unscale, ortho, false, Some(cogzilla_raster::ComplexMode::Real),
            )
            .await?;
            let im = sample_slot_plane_mode(
                ctx, asset, src_band, pad_bbox, eff_crs, pw, ph, None, resample, nodata_override,
                return_mask, sub_unscale, ortho, false, Some(cogzilla_raster::ComplexMode::Imag),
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
                let padded = sample_slot_plane(
                    ctx, &assets[(b1 - 1) as usize], src_band, pad_bbox, eff_crs, pw, ph, None,
                    resample, nodata_override, return_mask, sub_unscale, ortho, false,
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
                sample_slot_plane_mode(
                    ctx, &assets[(b1 - 1) as usize], src_band, eff_bbox, eff_crs, w, h, poly_mask,
                    resample, nodata_override, return_mask, sub_unscale, ortho,
                    native_preview && assets.len() == 1, slot_complex_mode,
                )
                .await?
            };
            planes.push((b1, vals));
        }
    }

    let prog_needs_mask = |p: &ExprProgram| p.used_bands.is_empty() || p.contains_where();
    let mut single_cog_masks: Vec<(usize, Vec<bool>)> = Vec::new();
    let mask_band = BandRequest::CustomExpr {
        prog: ExprProgram::compile("1").map_err(TilerError::BadRequest)?,
        rescale: (0.0, 1.0),
        colormap: ColormapName::Grayscale,
    };
    let mut expr_valid_mask: Option<Vec<bool>> = None;
    let mut expr_rgb_masks: [Option<Vec<bool>>; 3] = [None, None, None];
    let mut expr_multi_masks: Vec<Option<Vec<bool>>> = Vec::new();
    let expr_progs: &[ExprProgram] = match bands {
        BandRequest::CustomExpr { prog, .. } => std::slice::from_ref(prog),
        BandRequest::CustomExprRgb { progs, .. } => progs.as_slice(),
        BandRequest::CustomExprMulti { progs } => progs.as_slice(),
        _ => &[],
    };
    if !expr_progs.is_empty() {
        let mut resolved = Vec::with_capacity(expr_progs.len());
        for prog in expr_progs {
            if prog_needs_mask(prog) {
                resolved.push(Some(
                    resolve_expr_footprint_mask(
                        ctx, assets, prog, eff_bbox, eff_crs, w, h, poly_mask, &mask_band, ortho,
                        &mut single_cog_masks,
                    )
                    .await?,
                ));
            } else {
                resolved.push(None);
            }
        }
        match bands {
            BandRequest::CustomExpr { .. } => expr_valid_mask = resolved.into_iter().next().flatten(),
            BandRequest::CustomExprRgb { .. } => {
                for (dst, src) in expr_rgb_masks.iter_mut().zip(resolved) {
                    *dst = src;
                }
            }
            BandRequest::CustomExprMulti { .. } => expr_multi_masks = resolved,
            _ => {}
        }
    }

    let get_plane = |b1: u16| -> &[f32] {
        planes.iter().find(|(k, _)| *k == b1).map(|(_, v)| v.as_slice()).unwrap()
    };

    let (dem_derived, dem_shaded_rgba) = eval_dem_planes(
        bands, &get_plane, dem_halo,
        dem_halo.and(halo_poly_keep.as_deref()),
        eff_bbox, eff_crs, w, h, custom_lut,
    );

    let terrain_math: Option<Vec<f32>> = match bands {
        BandRequest::Terrain { math: Some(prog), .. } => {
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
        BandRequest::Speckle { bands_1based, post, .. } => {
            let input_planes: Vec<Vec<f32>> =
                bands_1based.iter().map(|&b1| get_plane(b1).to_vec()).collect();
            Some(match post {
                Some(expr) => cogzilla_kernel::apply_speckle_post_planes(&input_planes, *expr, false),
                None => input_planes,
            })
        }
        BandRequest::ComplexCoherence { .. } => Some(vec![get_plane(0).to_vec()]),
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
                        BandRequest::CustomExpr { .. } => expr_valid_mask.as_deref(),
                        BandRequest::CustomExprRgb { .. } => expr_rgb_masks[i].as_deref(),
                        BandRequest::CustomExprMulti { .. } => {
                            expr_multi_masks.get(i).and_then(|m| m.as_deref())
                        }
                        _ => None,
                    };
                    if let Some(m) = valid_mask {
                        apply_bool_mask_nan(&mut out_plane, m);
                    }
                    if let Some(ref keep) = halo_poly_keep {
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
        ctx, bands, &ev, w, h, format, custom_lut, color_formula, return_mask,
    )
}
