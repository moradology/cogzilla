//! Format-polymorphic multi-asset co-registration and rendering (mixed-resolution COG+COG,
//! Zarr+Zarr, and mixed COG+Zarr via [`crate::zarr_seam::ZarrAssetHandle`]).

mod dem;
mod encode;
mod pansharpen;
mod render;

use std::sync::Arc;

use cogzilla_kernel::{ColormapName, ExprProgram, OutputFormat, ResampleMode};
use cogzilla_proj::CrsModel;
use cogzilla_raster::SampleType;
use cogzilla_tms::GeoBox;
use cogzilla_zonal::PolygonMask;
use futures_util::future::try_join_all;

use crate::bbox::render_bbox_impl_with_ortho;
use crate::block_store::CogBlockStore;
use crate::buffer::{BandMeta, RasterBuffer, RasterMask, RasterPlanes, RasterStorage};
use crate::cog::{BandRequest, TilerContext, block_in_place_if_multithread};
use crate::error::TilerError;
use crate::ortho::OrthoOptions;
use crate::plan::{BandSelection, ReadOpts};
use crate::stac::assets::StacRasterAsset;
use crate::stac::item::EpochFootprintMode;

pub use self::render::{
    render_mixed_grid_bbox_with_ortho, render_mixed_raster_bbox_with_ortho,
    render_multi_asset_bbox, render_multi_asset_bbox_with_ortho,
};

/// Sample one slot (`Cog` or `Zarr`) into a `(w * h)` `f32` plane in `(eff_bbox, eff_crs)`.
#[allow(clippy::too_many_arguments)]
pub async fn sample_slot_plane<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    asset: &StacRasterAsset,
    src_band: u16,
    eff_bbox: [f64; 4],
    eff_crs: &CrsModel,
    w: usize,
    h: usize,
    poly_mask: Option<&PolygonMask>,
    resample: ResampleMode,
    nodata_override: Option<f32>,
    return_mask: bool,
    sub_unscale: bool,
    ortho: &OrthoOptions,
    native_preview: bool,
) -> Result<Vec<f32>, TilerError> {
    sample_slot_plane_mode(
        ctx,
        asset,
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
        None,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub async fn sample_slot_plane_mode<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    asset: &StacRasterAsset,
    src_band: u16,
    eff_bbox: [f64; 4],
    eff_crs: &CrsModel,
    w: usize,
    h: usize,
    poly_mask: Option<&PolygonMask>,
    resample: ResampleMode,
    nodata_override: Option<f32>,
    return_mask: bool,
    sub_unscale: bool,
    ortho: &OrthoOptions,
    native_preview: bool,
    complex_mode: Option<cogzilla_raster::ComplexMode>,
) -> Result<Vec<f32>, TilerError> {
    match asset {
        StacRasterAsset::Cog(cog) => {
            let single_cog = [Arc::clone(cog)];
            let single_band = match complex_mode {
                Some(mode) => BandRequest::Complex {
                    band_1based: src_band,
                    mode,
                    rescale: (0.0, 1.0),
                    colormap: ColormapName::Grayscale,
                },
                None => BandRequest::Single {
                    band_1based: src_band,
                    rescale: (0.0, 1.0),
                    colormap: ColormapName::Grayscale,
                },
            };
            let raw = Box::pin(render_bbox_impl_with_ortho(
                ctx,
                &single_cog,
                eff_bbox,
                eff_crs,
                native_preview,
                w as u32,
                h as u32,
                poly_mask,
                &single_band,
                resample,
                OutputFormat::RawF32,
                nodata_override,
                None,
                None,
                return_mask,
                sub_unscale,
                ortho,
            ))
            .await?;
            let mut vals = vec![f32::NAN; w * h];
            for (i, chunk) in raw.chunks_exact(4).take(w * h).enumerate() {
                vals[i] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
            Ok(vals)
        }
        StacRasterAsset::Zarr(zarr) => {
            let geobox = GeoBox::from_bbox(eff_bbox, eff_crs.clone(), w as u32, h as u32)?;
            let read_opts = ReadOpts {
                bands: BandSelection::Indices(vec![src_band]),
                resample,
                unscale: sub_unscale,
                nodata_override: nodata_override.map(f64::from),
                return_mask: true,
                ortho: ortho.clone(),
            };
            let buf = if native_preview {
                zarr.read_native_preview(&geobox, &read_opts).await?
            } else {
                zarr.read(&geobox, &read_opts).await?
            };
            let n = w * h;
            let mut vals = buf.band_to_f32(0).unwrap_or_else(|| vec![f32::NAN; n]);
            vals.resize(n, f32::NAN);
            if let Some(alpha) = buf.mask.as_alpha_slice() {
                for (v, &a) in vals.iter_mut().zip(alpha.iter()) {
                    if a == 0 {
                        *v = f32::NAN;
                    }
                }
            }
            if let Some(pm) = poly_mask {
                let keep = pm.rasterize_all_touched(w, h, eff_bbox, eff_crs);
                for (v, &ok) in vals.iter_mut().zip(keep.iter()) {
                    if !ok {
                        *v = f32::NAN;
                    }
                }
            }
            Ok(vals)
        }
    }
}

/// Sample footprint mask (`true` where pixel lands inside `asset` and optional `poly_mask`).
///
/// Uses `CustomExpr("1")` for COGs so pixels inside the raster footprint return `true` even on
/// nodata pixels, and delegates to [`ZarrAssetHandle::footprint`] (with `read` fallback) for Zarr.
#[allow(clippy::too_many_arguments)]
pub async fn sample_slot_footprint<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    asset: &StacRasterAsset,
    eff_bbox: [f64; 4],
    eff_crs: &CrsModel,
    w: usize,
    h: usize,
    poly_mask: Option<&PolygonMask>,
    ortho: &OrthoOptions,
) -> Result<Vec<bool>, TilerError> {
    let one_prog = ExprProgram::compile("1").map_err(TilerError::BadRequest)?;
    let mask_band = BandRequest::CustomExpr {
        prog: one_prog,
        rescale: (0.0, 1.0),
        colormap: ColormapName::Grayscale,
    };
    sample_slot_footprint_with_mask_band(
        ctx, asset, eff_bbox, eff_crs, w, h, poly_mask, &mask_band, ortho,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn sample_slot_footprint_with_mask_band<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    asset: &StacRasterAsset,
    eff_bbox: [f64; 4],
    eff_crs: &CrsModel,
    w: usize,
    h: usize,
    poly_mask: Option<&PolygonMask>,
    mask_band: &BandRequest,
    ortho: &OrthoOptions,
) -> Result<Vec<bool>, TilerError> {
    match asset {
        StacRasterAsset::Cog(cog) => {
            let single_cog = [Arc::clone(cog)];
            let raw = Box::pin(render_bbox_impl_with_ortho(
                ctx,
                &single_cog,
                eff_bbox,
                eff_crs,
                false,
                w as u32,
                h as u32,
                poly_mask,
                mask_band,
                ResampleMode::Nearest,
                OutputFormat::RawF32,
                None,
                None,
                None,
                false,
                false,
                ortho,
            ))
            .await?;
            Ok(raw
                .chunks_exact(4)
                .take(w * h)
                .map(|c| !f32::from_le_bytes([c[0], c[1], c[2], c[3]]).is_nan())
                .collect())
        }
        StacRasterAsset::Zarr(zarr) => {
            if let Some(mask) = zarr.footprint(eff_bbox, eff_crs, w as u32, h as u32, poly_mask) {
                return Ok(mask);
            }
            let geobox = GeoBox::from_bbox(eff_bbox, eff_crs.clone(), w as u32, h as u32)?;
            let read_opts = ReadOpts {
                bands: BandSelection::Indices(vec![1]),
                resample: ResampleMode::Nearest,
                unscale: false,
                nodata_override: None,
                return_mask: true,
                ortho: ortho.clone(),
            };
            let buf = zarr.read(&geobox, &read_opts).await?;
            let n = w * h;
            let mut mask: Vec<bool> = buf.mask.to_alpha_vec(n).into_iter().map(|a| a != 0).collect();
            if let Some(pm) = poly_mask {
                let keep = pm.rasterize_all_touched(w, h, eff_bbox, eff_crs);
                for (m, &ok) in mask.iter_mut().zip(keep.iter()) {
                    *m &= ok;
                }
            }
            Ok(mask)
        }
    }
}

/// Combined slot footprint mask across all bands referenced by `prog`, using
/// [`EpochFootprintMode::Union`] (OR) or [`EpochFootprintMode::Intersection`] (AND).
#[allow(clippy::too_many_arguments)]
pub async fn resolve_expr_footprint_mask_with_mode<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    assets: &[StacRasterAsset],
    prog: &ExprProgram,
    eff_bbox: [f64; 4],
    eff_crs: &CrsModel,
    w: usize,
    h: usize,
    poly_mask: Option<&PolygonMask>,
    mask_band: &BandRequest,
    ortho: &OrthoOptions,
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
    let mut combined = match mode {
        EpochFootprintMode::Union => vec![false; w * h],
        EpochFootprintMode::Intersection => vec![true; w * h],
    };
    for slot in slots {
        let cached_idx = if let Some(pos) = cache.iter().position(|(k, _)| *k == slot) {
            pos
        } else {
            let mask_vec = sample_slot_footprint_with_mask_band(
                ctx,
                &assets[slot],
                eff_bbox,
                eff_crs,
                w,
                h,
                poly_mask,
                mask_band,
                ortho,
            )
            .await?;
            cache.push((slot, mask_vec));
            cache.len() - 1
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
#[allow(clippy::too_many_arguments)]
pub async fn resolve_expr_footprint_mask<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    assets: &[StacRasterAsset],
    prog: &ExprProgram,
    eff_bbox: [f64; 4],
    eff_crs: &CrsModel,
    w: usize,
    h: usize,
    poly_mask: Option<&PolygonMask>,
    mask_band: &BandRequest,
    ortho: &OrthoOptions,
    cache: &mut Vec<(usize, Vec<bool>)>,
) -> Result<Vec<bool>, TilerError> {
    resolve_expr_footprint_mask_with_mode(
        ctx,
        assets,
        prog,
        eff_bbox,
        eff_crs,
        w,
        h,
        poly_mask,
        mask_band,
        ortho,
        EpochFootprintMode::Union,
        cache,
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

/// Read co-registered `(C, H, W)` [`RasterBuffer`] from arbitrary mixed-resolution / mixed-format
/// [`StacRasterAsset`]s aligned to `geobox`.
pub async fn read_mixed_raster_geobox<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    assets: &[StacRasterAsset],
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
    let w = work_geobox.width as usize;
    let h = work_geobox.height as usize;
    let n = w * h;
    let work_bbox = work_geobox.bounds();
    let nodata_f32 = opts.nodata_override.map(|v| v as f32);

    let slot_band_for = |slot_0based: usize| -> u16 {
        slot_bands
            .and_then(|sb| sb.get(slot_0based).copied())
            .unwrap_or(1)
    };

    let (needed_slots, progs): (Vec<usize>, Option<Vec<ExprProgram>>) = match &opts.bands {
        BandSelection::All => ((0..assets.len()).collect(), None),
        BandSelection::Indices(indices) => {
            let mut s = Vec::with_capacity(indices.len());
            for &b1 in indices {
                if b1 == 0 || (b1 as usize) > assets.len() {
                    return Err(TilerError::BadRequest(format!(
                        "band index b{b1} out of range for {} asset(s)",
                        assets.len()
                    )));
                }
                s.push((b1 - 1) as usize);
            }
            (s, None)
        }
        BandSelection::Expr(prog) => {
            let mut s = Vec::new();
            for &b1 in &prog.used_bands {
                if b1 == 0 || (b1 as usize) > assets.len() {
                    return Err(TilerError::BadRequest(format!(
                        "expression band b{b1} out of range for {} asset(s)",
                        assets.len()
                    )));
                }
                let idx = (b1 - 1) as usize;
                if !s.contains(&idx) {
                    s.push(idx);
                }
            }
            (s, Some(vec![prog.clone()]))
        }
        BandSelection::ExprMulti(exprs) => {
            let mut s = Vec::new();
            for prog in exprs {
                for &b1 in &prog.used_bands {
                    if b1 == 0 || (b1 as usize) > assets.len() {
                        return Err(TilerError::BadRequest(format!(
                            "expression band b{b1} out of range for {} asset(s)",
                            assets.len()
                        )));
                    }
                    let idx = (b1 - 1) as usize;
                    if !s.contains(&idx) {
                        s.push(idx);
                    }
                }
            }
            (s, Some(exprs.clone()))
        }
        BandSelection::Complex { band_1based, .. } => {
            if *band_1based == 0 || (*band_1based as usize) > assets.len() {
                return Err(TilerError::BadRequest(format!(
                    "band index b{band_1based} out of range for {} asset(s)",
                    assets.len()
                )));
            }
            (vec![(*band_1based - 1) as usize], None)
        }
        BandSelection::ComplexCoherence { bands_1based, .. } => {
            let mut s = Vec::with_capacity(2);
            for &b1 in bands_1based {
                if b1 == 0 || (b1 as usize) > assets.len() {
                    return Err(TilerError::BadRequest(format!(
                        "band index b{b1} out of range for {} asset(s)",
                        assets.len()
                    )));
                }
                s.push((b1 - 1) as usize);
            }
            (s, None)
        }
        BandSelection::Speckle { bands_1based, .. } => {
            let mut s = Vec::with_capacity(bands_1based.len());
            for &b1 in bands_1based {
                if b1 == 0 || (b1 as usize) > assets.len() {
                    return Err(TilerError::BadRequest(format!(
                        "band index b{b1} out of range for {} asset(s)",
                        assets.len()
                    )));
                }
                s.push((b1 - 1) as usize);
            }
            (s, None)
        }
        BandSelection::Pansharpen {
            bands_1based,
            band_count,
            ..
        } => {
            let cnt = (*band_count as usize).min(5);
            let mut s = Vec::with_capacity(cnt);
            for &b1 in &bands_1based[..cnt] {
                if b1 == 0 || (b1 as usize) > assets.len() {
                    return Err(TilerError::BadRequest(format!(
                        "band index b{b1} out of range for {} asset(s)",
                        assets.len()
                    )));
                }
                s.push((b1 - 1) as usize);
            }
            (s, None)
        }
    };

    // Sample all needed slots concurrently via `try_join_all`.
    let work_crs = &work_geobox.crs;
    let sample_futs = needed_slots.iter().map(|&slot| {
        let asset = &assets[slot];
        let src_b = slot_band_for(slot);
        async move {
            let plane = sample_slot_plane(
                ctx,
                asset,
                src_b,
                work_bbox,
                work_crs,
                w,
                h,
                None,
                opts.resample,
                nodata_f32,
                opts.return_mask,
                opts.unscale,
                &opts.ortho,
                false,
            )
            .await?;
            Ok::<_, TilerError>((slot, plane))
        }
    });
    let sampled = try_join_all(sample_futs).await?;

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
                let dst_w = geobox.width as usize;
                let dst_h = geobox.height as usize;
                let mut cropped = vec![f32::NAN; dst_w * dst_h];
                block_in_place_if_multithread(n >= 65_536, || {
                    prog.eval_plane_with_halo(&input_slices, w, h, &mut cropped);
                });
                let mut padded = vec![f32::NAN; n];
                for r in 0..dst_h {
                    let src_off = r * dst_w;
                    let dst_off = (r + halo) * w + halo;
                    padded[dst_off..dst_off + dst_w]
                        .copy_from_slice(&cropped[src_off..src_off + dst_w]);
                }
                padded
            } else {
                block_in_place_if_multithread(n >= 65_536, || {
                    eval_expr_on_planes(prog, &full_slots, n)
                })?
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
            out_p.push(plane);
            let name = slot_names
                .get(slot)
                .cloned()
                .unwrap_or_else(|| format!("b{}", slot + 1));
            metas.push(BandMeta {
                name,
                source_sample_type: assets[slot].sample_type(),
                ..Default::default()
            });
        }
        (out_p, metas)
    };

    // Crop halo back to target `geobox` dimensions if needed.
    let dst_w = geobox.width as usize;
    let dst_h = geobox.height as usize;
    let dst_n = dst_w * dst_h;
    let cropped_planes: Vec<Vec<f32>> = if halo > 0 {
        out_planes
            .into_iter()
            .map(|p| {
                let mut c = vec![f32::NAN; dst_n];
                for r in 0..dst_h {
                    let src_off = (r + halo) * w + halo;
                    let dst_off = r * dst_w;
                    c[dst_off..dst_off + dst_w].copy_from_slice(&p[src_off..src_off + dst_w]);
                }
                c
            })
            .collect()
    } else {
        out_planes
    };

    // Build validity mask: valid where all output bands are finite.
    let mut alpha = vec![255u8; dst_n];
    let mut all_valid = true;
    for (i, a) in alpha.iter_mut().enumerate() {
        if cropped_planes.iter().any(|p| !p[i].is_finite()) {
            *a = 0;
            all_valid = false;
        }
    }
    let mask = if all_valid {
        RasterMask::AllValid
    } else {
        RasterMask::AlphaU8(alpha)
    };

    let refs: Vec<&[f32]> = cropped_planes.iter().map(Vec::as_slice).collect();
    let data = RasterPlanes::from_f32_planes(&refs);
    Ok(RasterBuffer {
        geobox: geobox.clone(),
        storage: RasterStorage::ContiguousChw {
            bands: cropped_planes.len(),
            data,
        },
        mask,
        band_meta,
    })
}

pub(super) fn collect_needed_bands(bands: &BandRequest, max_b: u16) -> Result<Vec<u16>, TilerError> {
    let mut needed: Vec<u16> = Vec::new();
    let mut push_b = |b: u16| -> Result<(), TilerError> {
        if b == 0 || b > max_b {
            return Err(TilerError::BadRequest(format!(
                "band {b} out of range (dataset has {max_b} assets)"
            )));
        }
        if !needed.contains(&b) {
            needed.push(b);
        }
        Ok(())
    };
    match bands {
        BandRequest::Terrain {
            math: Some(prog), ..
        }
        | BandRequest::Dem {
            math: Some(prog), ..
        } => {
            for &b in &prog.used_bands {
                push_b(b)?;
            }
        }
        BandRequest::Single { band_1based, .. }
        | BandRequest::Complex { band_1based, .. }
        | BandRequest::Terrain { band_1based, .. }
        | BandRequest::Dem { band_1based, .. } => push_b(*band_1based)?,
        BandRequest::ComplexCoherence { bands_1based, .. } => {
            push_b(bands_1based[0])?;
            push_b(bands_1based[1])?;
        }
        BandRequest::Spectral {
            expr, bands_1based, ..
        } => {
            for &b in &bands_1based[..expr.required_bands()] {
                push_b(b)?;
            }
        }
        BandRequest::SarRgb { bands_1based, .. } => {
            push_b(bands_1based[0])?;
            push_b(bands_1based[1])?;
        }
        BandRequest::Rgb { bands_1based, .. }
        | BandRequest::LuptonRgb { bands_1based, .. } => {
            push_b(bands_1based[0])?;
            push_b(bands_1based[1])?;
            push_b(bands_1based[2])?;
        }
        BandRequest::CustomExpr { prog, .. } => {
            for &b in &prog.used_bands {
                push_b(b)?;
            }
        }
        BandRequest::CustomExprRgb { progs, .. } => {
            for p in progs {
                for &b in &p.used_bands {
                    push_b(b)?;
                }
            }
        }
        BandRequest::CustomExprMulti { progs } => {
            for p in progs {
                for &b in &p.used_bands {
                    push_b(b)?;
                }
            }
        }
        BandRequest::MultiBand { bands_1based } | BandRequest::Speckle { bands_1based, .. } => {
            for &b in bands_1based {
                push_b(b)?;
            }
        }
        BandRequest::Pansharpen {
            bands_1based,
            band_count,
            ..
        } => {
            for &b in &bands_1based[..usize::from(*band_count)] {
                push_b(b)?;
            }
        }
    }
    Ok(needed)
}
