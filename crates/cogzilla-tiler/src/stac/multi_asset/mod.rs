//! Format-polymorphic multi-asset co-registration and rendering (mixed-resolution COG+COG,
//! Zarr+Zarr, and mixed COG+Zarr).

mod render;

use std::future::Future;
use std::sync::Arc;

use crate::ExprProgram;
use crate::bbox::mixed_grid::join_asset_samples;
use cogzilla_io::{MaybeSend, OpenedCog};
use cogzilla_proj::CrsModel;
use cogzilla_raster::{Affine2D, SampleType};
use cogzilla_tms::GeoBox;

use crate::bbox::core::reserve_multi_asset_planes_working_mem;
pub use crate::bbox::mixed_grid::SlotPlaneParams;
#[cfg(any(
    test,
    all(feature = "zonal", feature = "native-io", not(target_arch = "wasm32"))
))]
pub(crate) use crate::bbox::mixed_grid::le_bytes_to_f32_vec;
use crate::bbox::mixed_grid::{
    AssetSlotSource, cog_native_crs_and_bbox, sample_cog_slot_plane_inner,
};
pub(crate) use crate::bbox::mixed_grid::{SlotFootprintParams, crop_2d_f32};
use crate::block_store::CogBlockStore;
use crate::buffer::{BandMeta, RasterBuffer, RasterPlanes, RasterStorage};
use crate::cog::{TilerContext, block_in_place_if_multithread};
use crate::error::TilerError;
use crate::plan::{BandSelection, ReadOpts};
use crate::stac::assets::StacRasterAsset;

pub use self::render::{render_mixed_raster_bbox_with_ortho, render_multi_asset_bbox_with_ortho};
pub use crate::bbox::mixed_grid::render_mixed_grid_bbox_with_ortho;

pub(crate) fn f32_planes_to_raster_buffer(
    geobox: GeoBox,
    planes: Vec<Vec<f32>>,
    band_meta: Vec<BandMeta>,
    return_mask: bool,
) -> RasterBuffer {
    let n = (geobox.width as usize) * (geobox.height as usize);
    let mut slab = cogzilla_raster::AlignedF32Slab::new_uninit(planes.len() * n);
    for (dst, src) in slab.as_mut_slice().chunks_exact_mut(n).zip(&planes) {
        let len = n.min(src.len());
        dst[..len].copy_from_slice(&src[..len]);
        dst[len..].fill(f32::NAN);
    }
    // The shared mask is the union of valid output bands. Each plane retains its NaNs.
    let mask =
        crate::cog_reader::derive_slab_finite_mask(slab.as_slice(), planes.len(), n, return_mask);
    RasterBuffer {
        geobox,
        storage: RasterStorage::ContiguousChw {
            bands: planes.len(),
            data: RasterPlanes::F32(slab),
        },
        mask,
        band_meta,
    }
}

impl<Z: cogzilla_io::ByteStore> AssetSlotSource for StacRasterAsset<Z> {
    fn as_cog(&self) -> Option<&Arc<OpenedCog>> {
        StacRasterAsset::as_cog(self)
    }

    fn native_crs_and_bbox(&self) -> Result<(CrsModel, [f64; 4]), TilerError> {
        match self {
            Self::Cog(cog) => cog_native_crs_and_bbox(cog),
            #[cfg(feature = "zarr")]
            Self::Zarr(z) => Ok((z.geo.crs.model.clone(), z.geo.bounds)),
            #[cfg(not(feature = "zarr"))]
            Self::_Phantom(_, never) => match *never {},
        }
    }

    fn sample_plane_preleased<'a, S: CogBlockStore>(
        &'a self,
        ctx: &'a TilerContext<S>,
        params: &'a SlotPlaneParams<'a>,
        complex_mode: Option<cogzilla_raster::ComplexMode>,
        dst_affine: Option<Affine2D>,
    ) -> impl Future<Output = Result<Vec<f32>, TilerError>> + MaybeSend + 'a {
        sample_slot_plane_mode_inner(ctx, self, params, complex_mode, dst_affine, false)
    }

    async fn sample_footprint_preleased<S: CogBlockStore>(
        &self,
        ctx: &TilerContext<S>,
        p: &SlotFootprintParams<'_>,
    ) -> Result<Vec<bool>, TilerError> {
        match self {
            Self::Cog(cog) => cog.sample_footprint_preleased(ctx, p).await,
            #[cfg(feature = "zarr")]
            Self::Zarr(zarr) => {
                if p.dst_affine.is_some() {
                    return Err(TilerError::NotImplemented(
                        "non-north-up GeoBox is not supported for Zarr assets".into(),
                    ));
                }
                Ok(crate::zarr::sample_zarr_footprint(
                    zarr,
                    p.eff_bbox,
                    p.eff_crs,
                    p.w as u32,
                    p.h as u32,
                    p.poly_mask,
                ))
            }
            #[cfg(not(feature = "zarr"))]
            Self::_Phantom(_, never) => match *never {},
        }
    }
}

/// Sample one slot (`Cog` or `Zarr`) into a `(w * h)` `f32` plane in `(eff_bbox, eff_crs)`.
pub async fn sample_slot_plane<S: CogBlockStore, Z: cogzilla_io::ByteStore>(
    ctx: &TilerContext<S>,
    asset: &StacRasterAsset<Z>,
    params: &SlotPlaneParams<'_>,
) -> Result<Vec<f32>, TilerError> {
    sample_slot_plane_mode(ctx, asset, params, None).await
}

pub async fn sample_slot_plane_mode<S: CogBlockStore, Z: cogzilla_io::ByteStore>(
    ctx: &TilerContext<S>,
    asset: &StacRasterAsset<Z>,
    params: &SlotPlaneParams<'_>,
    complex_mode: Option<cogzilla_raster::ComplexMode>,
) -> Result<Vec<f32>, TilerError> {
    sample_slot_plane_mode_inner(ctx, asset, params, complex_mode, None, true).await
}

async fn sample_slot_plane_mode_inner<S: CogBlockStore, Z: cogzilla_io::ByteStore>(
    ctx: &TilerContext<S>,
    asset: &StacRasterAsset<Z>,
    params: &SlotPlaneParams<'_>,
    complex_mode: Option<cogzilla_raster::ComplexMode>,
    dst_affine: Option<Affine2D>,
    reserve_working_mem: bool,
) -> Result<Vec<f32>, TilerError> {
    match asset {
        StacRasterAsset::Cog(cog) => {
            sample_cog_slot_plane_inner(
                ctx,
                cog,
                params,
                complex_mode,
                dst_affine,
                reserve_working_mem,
            )
            .await
        }
        #[cfg(feature = "zarr")]
        StacRasterAsset::Zarr(zarr) => {
            if dst_affine.is_some() {
                return Err(TilerError::NotImplemented(
                    "non-north-up GeoBox is not supported for Zarr assets".into(),
                ));
            }
            // Zarr sampling otherwise returns an all-NaN plane even for disjoint bounds.
            if !params.native_preview
                && !crate::ortho::wgs84_boxes_intersect(
                    zarr.wgs84_bounds,
                    crate::ortho::wgs84_bounds_for_dst_bbox(params.eff_crs, params.eff_bbox),
                )
            {
                return Err(TilerError::OutOfBounds(
                    "request is outside Zarr asset bounds".into(),
                ));
            }
            crate::zarr::sample_zarr_plane(
                zarr,
                params.eff_bbox,
                params.eff_crs,
                params.w as u32,
                params.h as u32,
                params.poly_mask,
                params.resample,
                params.nodata_override,
                params.sub_unscale,
                params.native_preview,
            )
            .await
        }
        #[cfg(not(feature = "zarr"))]
        StacRasterAsset::_Phantom(_, never) => match *never {},
    }
}

fn validate_expr_bands(prog: &ExprProgram, max_b: usize) -> Result<(), TilerError> {
    for &b in &prog.used_bands {
        if (b as usize) == 0 || (b as usize) > max_b {
            return Err(TilerError::BadRequest(format!(
                "expression band b{b} out of range (dataset has {max_b} slots)"
            )));
        }
    }
    Ok(())
}

/// Evaluate an [`ExprProgram`] over planar `f32` slot planes, passing NaNs to programs that observe them.
pub fn eval_expr_on_planes(
    prog: &ExprProgram,
    planes: &[&[f32]],
    n: usize,
) -> Result<Vec<f32>, TilerError> {
    validate_expr_bands(prog, planes.len())?;
    let allow_nan = prog.observes_nan();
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

/// Evaluate one expression on a stack padded for the largest halo in the request.
/// The spatial VM consumes exactly its own halo and returns the unpadded window.
pub(crate) fn eval_window_expr(
    prog: &ExprProgram,
    full_slots: &[&[f32]],
    dst_w: usize,
    dst_h: usize,
    halo: usize,
) -> Result<Vec<f32>, TilerError> {
    let w = dst_w + 2 * halo;
    let n = w * (dst_h + 2 * halo);
    let hp = prog.halo_pixels();
    let plane = if hp > 0 {
        validate_expr_bands(prog, full_slots.len())?;
        let (fw, fh) = (dst_w + 2 * hp, dst_h + 2 * hp);
        let cropped_inputs: Vec<Vec<f32>> = if hp < halo {
            let margin = halo - hp;
            prog.used_bands
                .iter()
                .map(|&b1| crop_2d_f32(full_slots[(b1 - 1) as usize], w, margin, fw, fh))
                .collect()
        } else {
            Vec::new()
        };
        let input_slices: Vec<&[f32]> = if hp < halo {
            cropped_inputs.iter().map(Vec::as_slice).collect()
        } else {
            prog.used_bands
                .iter()
                .map(|&b1| full_slots[(b1 - 1) as usize])
                .collect()
        };
        let mut cropped = vec![f32::NAN; dst_w * dst_h];
        block_in_place_if_multithread(n >= 65_536, || {
            prog.eval_plane_with_halo(&input_slices, fw, fh, &mut cropped);
        });
        cropped
    } else {
        let p = block_in_place_if_multithread(n >= 65_536, || {
            eval_expr_on_planes(prog, full_slots, n)
        })?;
        if halo > 0 {
            crop_2d_f32(&p, w, halo, dst_w, dst_h)
        } else {
            p
        }
    };
    Ok(plane)
}

pub(crate) fn push_checked_slots(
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
pub async fn read_mixed_raster_geobox<S: CogBlockStore, Z: cogzilla_io::ByteStore>(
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
    let grid = crate::plan::grid::ValidatedGrid::try_new(geobox)?;
    crate::reader::check_geotiff_render_dims(geobox)?;
    if grid.general_affine().is_some() && assets.iter().any(|a| a.as_cog().is_none()) {
        return Err(TilerError::NotImplemented(
            "read_mixed_raster_geobox with non-north-up GeoBox requires all-COG assets".into(),
        ));
    }

    let mut needed_slots = Vec::new();
    let progs: Option<Vec<ExprProgram>> = match &opts.bands {
        BandSelection::All => {
            needed_slots.extend(0..assets.len());
            None
        }
        BandSelection::Indices(indices) => {
            push_checked_slots(
                &mut needed_slots,
                indices,
                assets.len(),
                false,
                "band index",
            )?;
            None
        }
        BandSelection::Speckle { bands_1based, .. } => {
            push_checked_slots(
                &mut needed_slots,
                bands_1based,
                assets.len(),
                false,
                "band index",
            )?;
            return Err(TilerError::NotImplemented(
                "BandSelection::Speckle is not supported for mixed-asset STAC read()".into(),
            ));
        }
        BandSelection::Complex { band_1based, .. } => {
            push_checked_slots(
                &mut needed_slots,
                &[*band_1based],
                assets.len(),
                false,
                "band index",
            )?;
            return Err(TilerError::NotImplemented(
                "BandSelection::Complex is not supported for mixed-asset STAC read()".into(),
            ));
        }
        BandSelection::ComplexCoherence { bands_1based, .. } => {
            push_checked_slots(
                &mut needed_slots,
                bands_1based,
                assets.len(),
                false,
                "band index",
            )?;
            return Err(TilerError::NotImplemented(
                "BandSelection::ComplexCoherence is not supported for mixed-asset STAC read()"
                    .into(),
            ));
        }
        BandSelection::Pansharpen {
            bands_1based,
            band_count,
            ..
        } => {
            let cnt = (*band_count as usize).min(5);
            push_checked_slots(
                &mut needed_slots,
                &bands_1based[..cnt],
                assets.len(),
                false,
                "band index",
            )?;
            return Err(TilerError::NotImplemented(
                "BandSelection::Pansharpen is not supported for mixed-asset STAC read()".into(),
            ));
        }
        BandSelection::Expr(prog) => {
            push_checked_slots(
                &mut needed_slots,
                &prog.used_bands,
                assets.len(),
                true,
                "expression band",
            )?;
            Some(vec![prog.clone()])
        }
        BandSelection::ExprMulti(exprs) => {
            for prog in exprs {
                push_checked_slots(
                    &mut needed_slots,
                    &prog.used_bands,
                    assets.len(),
                    true,
                    "expression band",
                )?;
            }
            Some(exprs.clone())
        }
    };

    let halo = opts.bands.halo_pixels();
    let work_geobox = if halo > 0 {
        geobox.pad_pixels(halo as u32)?
    } else {
        geobox.clone()
    };
    let work_grid = crate::plan::grid::ValidatedGrid::try_new(&work_geobox)?;
    crate::reader::check_geotiff_render_dims(&work_geobox)?;
    let work_affine = work_grid.general_affine();
    let (w, h) = (work_geobox.width as usize, work_geobox.height as usize);
    let n = w * h;
    let work_bbox = work_grid.envelope();
    let nodata_f32 = opts.nodata_override;

    // Reserve aggregate working memory once at the request level before concurrent per-asset
    // sub-renders so oversized multi-asset requests fail fast with `TooLarge` (413) instead of
    // self-contending into retryable `Busy` (503) (#1759).
    let _req_lease =
        reserve_multi_asset_planes_working_mem(&ctx.working_mem, w, h, needed_slots.len())?;

    let work_crs = &work_geobox.crs;
    let source_band = |slot: usize| slot_bands.and_then(|sb| sb.get(slot).copied()).unwrap_or(1);
    let sample_futs = needed_slots.iter().map(|&slot| {
        let asset = &assets[slot];
        let src_b = source_band(slot);
        async move {
            let plane = asset
                .sample_plane_preleased(
                    ctx,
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
                    None,
                    work_affine,
                )
                .await?;
            Ok::<_, TilerError>((slot, plane))
        }
    });
    let sampled = join_asset_samples(sample_futs, |i| (needed_slots[i], vec![f32::NAN; n])).await?;

    let (dst_w, dst_h) = (geobox.width as usize, geobox.height as usize);
    let (out_planes, band_meta): (Vec<Vec<f32>>, Vec<BandMeta>) = if let Some(exprs) = progs {
        let mut full_slots: Vec<Vec<f32>> = vec![Vec::new(); assets.len()];
        for (slot, plane) in sampled {
            full_slots[slot] = plane;
        }
        let mut fp_cache: Vec<(usize, Vec<bool>)> = Vec::new();
        let mask_style = exprs
            .iter()
            .any(|p| p.used_bands.is_empty() || p.observes_nan())
            .then(|| {
                Ok::<_, TilerError>(crate::plan::RenderStyle::ExprVm {
                    prog: ExprProgram::compile("1").map_err(TilerError::BadRequest)?,
                    rescale: (0.0, 1.0),
                    colormap: cogzilla_kernel::ColormapName::Grayscale,
                })
            })
            .transpose()?;
        let mut out_p = Vec::with_capacity(exprs.len());
        let mut metas = Vec::with_capacity(exprs.len());
        let full_slices: Vec<&[f32]> = full_slots.iter().map(Vec::as_slice).collect();
        for (ei, prog) in exprs.iter().enumerate() {
            let mut plane = eval_window_expr(prog, &full_slices, dst_w, dst_h, halo)?;
            if let Some(ref mask_band) = mask_style
                && (prog.used_bands.is_empty() || prog.observes_nan())
            {
                let fp = crate::bbox::mixed_grid::resolve_expr_footprint_mask(
                    ctx,
                    assets,
                    prog,
                    &SlotFootprintParams {
                        eff_bbox: grid.envelope(),
                        dst_affine: grid.general_affine(),
                        eff_crs: &geobox.crs,
                        w: dst_w,
                        h: dst_h,
                        poly_mask: None,
                        mask_band,
                        ortho: &opts.ortho,
                    },
                    crate::bbox::mixed_grid::FootprintCombine::Union,
                    &mut fp_cache,
                )
                .await?;
                crate::bbox::mixed_grid::apply_bool_mask_nan(&mut plane, &fp);
            }
            out_p.push(plane);
            metas.push(BandMeta {
                name: format!("expr{}", ei + 1),
                source_sample_type: SampleType::Float32,
                ..Default::default()
            });
        }
        if opts.return_mask && out_p.len() > 1 {
            for px in 0..dst_w * dst_h {
                if out_p.iter().any(|p| !p[px].is_finite()) {
                    for plane in &mut out_p {
                        plane[px] = f32::NAN;
                    }
                }
            }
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
            let mut meta = match &assets[slot] {
                StacRasterAsset::Cog(cog) => {
                    crate::cog_reader::cog_band_meta(cog, source_band(slot))
                }
                #[cfg(feature = "zarr")]
                StacRasterAsset::Zarr(z) => z.band_meta(),
                #[cfg(not(feature = "zarr"))]
                StacRasterAsset::_Phantom(_, never) => match *never {},
            };
            meta.name = slot_names
                .get(slot)
                .cloned()
                .unwrap_or_else(|| format!("b{}", slot + 1));
            metas.push(meta);
        }
        (out_p, metas)
    };

    Ok(f32_planes_to_raster_buffer(
        geobox.clone(),
        out_planes,
        band_meta,
        opts.return_mask,
    ))
}

#[cfg(test)]
mod tests;
