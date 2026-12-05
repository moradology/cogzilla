//! Format-polymorphic multi-asset co-registration and rendering (mixed-resolution COG+COG,
//! Zarr+Zarr, and mixed COG+Zarr).

mod render;

use std::future::Future;
use std::sync::Arc;

use cogzilla_io::{MaybeSend, OpenedCog};
use cogzilla_kernel::ExprProgram;
use cogzilla_proj::CrsModel;
use cogzilla_raster::{Affine2D, SampleType};
use cogzilla_tms::GeoBox;
use futures_util::future::try_join_all;

use crate::bbox::core::reserve_multi_asset_planes_working_mem;
use crate::bbox::mixed_grid::{
    AssetSlotSource, cog_native_crs_and_bbox, sample_cog_slot_plane_inner,
};
pub(crate) use crate::bbox::mixed_grid::{SlotFootprintParams, crop_2d_f32, le_bytes_to_f32_vec};
pub use crate::bbox::mixed_grid::SlotPlaneParams;
use crate::block_store::CogBlockStore;
use crate::buffer::{BandMeta, RasterBuffer, RasterMask, RasterPlanes, RasterStorage};
use crate::cog::{TilerContext, block_in_place_if_multithread};
use crate::error::TilerError;
use crate::plan::{BandSelection, ReadOpts};
use crate::stac::assets::StacRasterAsset;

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

impl<Z: crate::stac::ZarrByteStore> AssetSlotSource for StacRasterAsset<Z> {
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
                    zarr, p.eff_bbox, p.eff_crs, p.w as u32, p.h as u32, p.poly_mask,
                ))
            }
            #[cfg(not(feature = "zarr"))]
            Self::_Phantom(_, never) => match *never {},
        }
    }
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
    sample_slot_plane_mode_inner(ctx, asset, params, complex_mode, None, true).await
}

async fn sample_slot_plane_mode_inner<S: CogBlockStore, Z: crate::stac::ZarrByteStore>(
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

/// Evaluate an [`ExprProgram`] over planar `f32` slot planes, respecting `Op::Where` NaN-propagation.
pub fn eval_expr_on_planes(
    prog: &ExprProgram,
    planes: &[&[f32]],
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
            push_checked_slots(&mut needed_slots, indices, assets.len(), false, "band index")?;
            None
        }
        BandSelection::Speckle { bands_1based, .. } => {
            push_checked_slots(&mut needed_slots, bands_1based, assets.len(), false, "band index")?;
            return Err(TilerError::NotImplemented(
                "BandSelection::Speckle is not supported for mixed-asset STAC read()".into(),
            ));
        }
        BandSelection::Complex { band_1based, .. } => {
            push_checked_slots(&mut needed_slots, &[*band_1based], assets.len(), false, "band index")?;
            return Err(TilerError::NotImplemented(
                "BandSelection::Complex is not supported for mixed-asset STAC read()".into(),
            ));
        }
        BandSelection::ComplexCoherence { bands_1based, .. } => {
            push_checked_slots(&mut needed_slots, bands_1based, assets.len(), false, "band index")?;
            return Err(TilerError::NotImplemented(
                "BandSelection::ComplexCoherence is not supported for mixed-asset STAC read()".into(),
            ));
        }
        BandSelection::Pansharpen { bands_1based, band_count, .. } => {
            let cnt = (*band_count as usize).min(5);
            push_checked_slots(&mut needed_slots, &bands_1based[..cnt], assets.len(), false, "band index")?;
            return Err(TilerError::NotImplemented(
                "BandSelection::Pansharpen is not supported for mixed-asset STAC read()".into(),
            ));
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
    let sampled = try_join_all(sample_futs).await?;

    let (dst_w, dst_h) = (geobox.width as usize, geobox.height as usize);
    let (out_planes, band_meta): (Vec<Vec<f32>>, Vec<BandMeta>) = if let Some(exprs) = progs {
        let mut full_slots: Vec<Vec<f32>> = vec![Vec::new(); assets.len()];
        for (slot, plane) in sampled {
            full_slots[slot] = plane;
        }
        let mut fp_cache: Vec<(usize, Vec<bool>)> = Vec::new();
        let mask_style = exprs
            .iter()
            .any(|p| p.used_bands.is_empty() || p.contains_where())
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
        for (ei, prog) in exprs.iter().enumerate() {
            let hp = prog.halo_pixels();
            let mut plane = if hp > 0 {
                let (fw, fh) = (dst_w + 2 * hp, dst_h + 2 * hp);
                let cropped_inputs: Vec<Vec<f32>> = if hp < halo {
                    let margin = halo - hp;
                    prog.used_bands
                        .iter()
                        .map(|&b1| crop_2d_f32(&full_slots[(b1 - 1) as usize], w, margin, fw, fh))
                        .collect()
                } else {
                    Vec::new()
                };
                let input_slices: Vec<&[f32]> = if hp < halo {
                    cropped_inputs.iter().map(Vec::as_slice).collect()
                } else {
                    prog.used_bands
                        .iter()
                        .map(|&b1| full_slots[(b1 - 1) as usize].as_slice())
                        .collect()
                };
                let mut cropped = vec![f32::NAN; dst_w * dst_h];
                block_in_place_if_multithread(n >= 65_536, || {
                    prog.eval_plane_with_halo(&input_slices, fw, fh, &mut cropped);
                });
                cropped
            } else {
                let full_slices: Vec<&[f32]> = full_slots.iter().map(Vec::as_slice).collect();
                let p = block_in_place_if_multithread(n >= 65_536, || {
                    eval_expr_on_planes(prog, &full_slices, n)
                })?;
                if halo > 0 { crop_2d_f32(&p, w, halo, dst_w, dst_h) } else { p }
            };
            if let Some(ref mask_band) = mask_style
                && (prog.used_bands.is_empty() || prog.contains_where())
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bbox::mixed_grid::FootprintCombine;
    use crate::stac::item::EpochFootprintMode;

    async fn resolve_expr_footprint_mask_with_mode<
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
        let combine = match mode {
            EpochFootprintMode::Union => FootprintCombine::Union,
            EpochFootprintMode::Intersection => FootprintCombine::Intersection,
        };
        crate::bbox::mixed_grid::resolve_expr_footprint_mask(
            ctx, assets, prog, params, combine, cache,
        )
        .await
    }

    async fn resolve_expr_footprint_mask<S: CogBlockStore, Z: crate::stac::ZarrByteStore>(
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
    use crate::bbox::core::BboxRenderRequest;
    use crate::ortho::OrthoOptions;
    use crate::plan::RenderStyle;
    use cogzilla_io::MemoryByteStore;
    use cogzilla_kernel::{
        ColormapName, OutputFormat, PansharpenParams, ResampleMode, SpeckleAlgorithm,
    };
    use cogzilla_raster::WorkingMemoryBudget;
    use cogzilla_tiff::geotiff::{
        GeoTiffGridSpec, GeoTiffWriteOptions, write_geotiff_typed_f32_chw_with_options,
    };
    use cogzilla_zonal::PolygonMask;

    fn make_const_cog_bytes(w: u32, h: u32, bbox: [f64; 4], band_vals: &[f32]) -> Vec<u8> {
        cogzilla_tiff::fixture::GeoTiffBuilder::new(w, h)
            .bounds(bbox)
            .build_f32_const(band_vals)
    }

    fn make_split_cog_bytes(
        w: u32,
        h: u32,
        bbox: [f64; 4],
        left_val: f32,
        right_val: f32,
    ) -> Vec<u8> {
        let mut raw = Vec::with_capacity((w * h) as usize * 4);
        for _y in 0..h {
            for x in 0..w {
                let v = if x < w / 2 { left_val } else { right_val };
                raw.extend_from_slice(&v.to_le_bytes());
            }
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

    #[cfg(feature = "zarr")]
    fn insert_const_zarr_v2(store: &MemoryByteStore, base: &str, bounds: [f64; 4], value: f32) {
        let zmeta = serde_json::json!({
            "zarr_consolidated_format": 1,
            "metadata": {
                ".zgroup": { "zarr_format": 2 },
                ".zattrs": {},
                "x/.zarray": {
                    "zarr_format": 2, "shape": [4], "chunks": [4],
                    "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
                },
                "x/.zattrs": { "_ARRAY_DIMENSIONS": ["x"], "standard_name": "longitude" },
                "y/.zarray": {
                    "zarr_format": 2, "shape": [4], "chunks": [4],
                    "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
                },
                "y/.zattrs": { "_ARRAY_DIMENSIONS": ["y"], "standard_name": "latitude" },
                "temp/.zarray": {
                    "zarr_format": 2, "shape": [4, 4], "chunks": [4, 4],
                    "dtype": "<f4", "compressor": null, "fill_value": "NaN", "order": "C", "filters": null
                },
                "temp/.zattrs": { "_ARRAY_DIMENSIONS": ["y", "x"] }
            }
        });
        store.insert(format!("{base}/.zmetadata"), zmeta.to_string().into_bytes());
        let dx = (bounds[2] - bounds[0]) / 4.0;
        let dy = (bounds[3] - bounds[1]) / 4.0;
        let xs: Vec<u8> = (0..4)
            .flat_map(|i| (bounds[0] + (i as f64 + 0.5) * dx).to_le_bytes())
            .collect();
        let ys: Vec<u8> = (0..4)
            .flat_map(|i| (bounds[3] - (i as f64 + 0.5) * dy).to_le_bytes())
            .collect();
        let data: Vec<u8> = std::iter::repeat_n(value, 16)
            .flat_map(f32::to_le_bytes)
            .collect();
        store.insert(format!("{base}/x/0"), xs);
        store.insert(format!("{base}/y/0"), ys);
        store.insert(format!("{base}/temp/0.0"), data);
    }

    fn buffer_band_f32(buf: &RasterBuffer, band: usize) -> Vec<f32> {
        let (w, h) = (buf.geobox.width as usize, buf.geobox.height as usize);
        let n = w * h;
        match &buf.storage {
            RasterStorage::ContiguousChw { data, .. } => match data {
                RasterPlanes::F32(v) => v[band * n..(band + 1) * n].to_vec(),
                other => panic!("expected F32 planes, got {other:?}"),
            },
            other => panic!("expected ContiguousChw storage, got {other:?}"),
        }
    }

    #[test]
    fn f32_planes_to_raster_buffer_all_valid_and_metadata() {
        let geobox = GeoBox::from_bbox([0.0, 0.0, 2.0, 2.0], CrsModel::Geographic, 2, 2).unwrap();
        let planes = vec![vec![1.0, 2.0, 3.0, 4.0], vec![10.0, 20.0, 30.0, 40.0]];
        let meta = vec![
            BandMeta {
                name: "red".into(),
                source_sample_type: SampleType::Float32,
                ..Default::default()
            },
            BandMeta {
                name: "nir".into(),
                source_sample_type: SampleType::Uint16,
                ..Default::default()
            },
        ];

        let buf = f32_planes_to_raster_buffer(geobox.clone(), planes, meta);
        assert_eq!(buf.geobox, geobox);
        assert!(matches!(buf.mask, RasterMask::AllValid));
        assert_eq!(buf.band_meta.len(), 2);
        assert_eq!(buf.band_meta[0].name, "red");
        assert_eq!(buf.band_meta[1].name, "nir");
        assert_eq!(buf.band_meta[1].source_sample_type, SampleType::Uint16);
        assert_eq!(buffer_band_f32(&buf, 0), vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(buffer_band_f32(&buf, 1), vec![10.0, 20.0, 30.0, 40.0]);
    }

    #[test]
    fn f32_planes_to_raster_buffer_marks_non_finite_and_short_planes_invalid() {
        let geobox = GeoBox::from_bbox([0.0, 0.0, 4.0, 1.0], CrsModel::Geographic, 4, 1).unwrap();
        // Pixel 0: finite in both; Pixel 1: NaN in band 0; Pixel 2: +Inf in band 1; Pixel 3: short plane
        let planes = vec![
            vec![1.0, f32::NAN, 3.0, 4.0],
            vec![5.0, 6.0, f32::INFINITY],
        ];
        let buf = f32_planes_to_raster_buffer(geobox.clone(), planes, Vec::new());
        match &buf.mask {
            RasterMask::AlphaU8(alpha) => assert_eq!(alpha, &[255, 0, 0, 0]),
            other => panic!("expected AlphaU8 mask, got {other:?}"),
        }

        // Empty plane list -> AllValid with 0 bands
        let empty = f32_planes_to_raster_buffer(geobox, Vec::new(), Vec::new());
        assert!(matches!(empty.mask, RasterMask::AllValid));
        assert!(matches!(
            empty.storage,
            RasterStorage::ContiguousChw { bands: 0, .. }
        ));
    }

    #[test]
    fn eval_expr_on_planes_arithmetic_constant_nonfinite_and_where() {
        // NDVI-like arithmetic + division by zero producing NaN
        let prog = ExprProgram::compile("(b2 - b1) / (b2 + b1)").unwrap();
        let p1 = vec![10.0, 0.0, f32::NAN, f32::INFINITY];
        let p2 = vec![30.0, 0.0, 20.0, 10.0];
        let out = eval_expr_on_planes(&prog, &[p1.as_slice(), p2.as_slice()], 4).unwrap();
        assert!((out[0] - 0.5).abs() < 1e-6);
        assert!(out[1].is_nan(), "0/0 must yield NaN");
        assert!(out[2].is_nan(), "NaN input without where must yield NaN");
        assert!(out[3].is_nan(), "Inf input without where must yield NaN");

        // Constant expression (no used_bands)
        let cprog = ExprProgram::compile("42").unwrap();
        assert!(cprog.used_bands.is_empty());
        let cout = eval_expr_on_planes(&cprog, &[], 3).unwrap();
        assert_eq!(cout, vec![42.0, 42.0, 42.0]);

        // where(...) passes NaN through so `isnan`/`isfinite` can recover fallback values
        let wprog = ExprProgram::compile("where(isnan(b1), b2, b1)").unwrap();
        assert!(wprog.contains_where());
        let wout = eval_expr_on_planes(
            &wprog,
            &[&[5.0, f32::NAN, -1.0, f32::NAN], &[99.0, 88.0, 77.0, f32::NAN]],
            4,
        )
        .unwrap();
        assert_eq!(wout[0], 5.0);
        assert_eq!(wout[1], 88.0);
        assert_eq!(wout[2], -1.0);
        assert!(wout[3].is_nan());
    }

    #[test]
    fn eval_expr_on_planes_rejects_out_of_range_band() {
        let prog = ExprProgram::compile("b1 + b3").unwrap();
        let err = eval_expr_on_planes(&prog, &[&[1.0], &[2.0]], 1).unwrap_err();
        assert!(
            matches!(&err, TilerError::BadRequest(msg) if msg.contains("b3") && msg.contains("out of range")),
            "unexpected error: {err:?}"
        );

        let b1_prog = ExprProgram::compile("b1").unwrap();
        let err_empty = eval_expr_on_planes(&b1_prog, &[], 1).unwrap_err();
        assert!(matches!(err_empty, TilerError::BadRequest(_)));
    }

    #[test]
    fn push_checked_slots_validation_order_and_dedup() {
        let mut out = Vec::new();
        push_checked_slots(&mut out, &[2, 1, 2], 3, false, "band index").unwrap();
        assert_eq!(out, vec![1, 0, 1]);

        let mut deduped = Vec::new();
        push_checked_slots(&mut deduped, &[2, 1, 2, 3, 1], 3, true, "expression band").unwrap();
        assert_eq!(deduped, vec![1, 0, 2]);

        let mut err_out = Vec::new();
        let err_zero =
            push_checked_slots(&mut err_out, &[0], 2, false, "band index").unwrap_err();
        assert!(
            matches!(&err_zero, TilerError::BadRequest(msg) if msg.contains("band index") && msg.contains("b0")),
            "unexpected error: {err_zero:?}"
        );

        let err_high =
            push_checked_slots(&mut err_out, &[1, 3], 2, true, "expression band").unwrap_err();
        assert!(
            matches!(&err_high, TilerError::BadRequest(msg) if msg.contains("expression band") && msg.contains("b3")),
            "unexpected error: {err_high:?}"
        );
    }

    #[tokio::test]
    async fn sample_slot_plane_cog_band_selection_nodata_and_poly_mask() {
        let bounds = [0.0, 0.0, 8.0, 8.0];
        let store = MemoryByteStore::new();
        store.insert("mem://twoband.tif", make_const_cog_bytes(8, 8, bounds, &[12.0, 34.0]));
        store.insert("mem://split.tif", make_split_cog_bytes(8, 8, bounds, 5.0, 99.0));
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let twoband = StacRasterAsset::<MemoryByteStore>::Cog(
            ctx.open_cog("mem://twoband.tif").await.unwrap(),
        );
        let split =
            StacRasterAsset::<MemoryByteStore>::Cog(ctx.open_cog("mem://split.tif").await.unwrap());
        let ortho = OrthoOptions::default();

        // Select band 1 vs band 2
        let p_b1 = sample_slot_plane(
            &ctx,
            &twoband,
            &SlotPlaneParams {
                src_band: 1,
                eff_bbox: bounds,
                eff_crs: &CrsModel::Geographic,
                w: 4,
                h: 4,
                poly_mask: None,
                resample: ResampleMode::Nearest,
                nodata_override: None,
                return_mask: true,
                sub_unscale: false,
                ortho: &ortho,
                native_preview: false,
            },
        )
        .await
        .unwrap();
        assert_eq!(p_b1.len(), 16);
        assert!(p_b1.iter().all(|&v| (v - 12.0).abs() < 1e-4));

        let p_b2 = twoband
            .sample_plane_preleased(
                &ctx,
                &SlotPlaneParams {
                    src_band: 2,
                    eff_bbox: bounds,
                    eff_crs: &CrsModel::Geographic,
                    w: 4,
                    h: 4,
                    poly_mask: None,
                    resample: ResampleMode::Nearest,
                    nodata_override: None,
                    return_mask: true,
                    sub_unscale: false,
                    ortho: &ortho,
                    native_preview: true,
                },
                None,
                None,
            )
        .await
        .unwrap();
        assert_eq!(p_b2.len(), 16);
        assert!(p_b2.iter().all(|&v| (v - 34.0).abs() < 1e-4));

        // nodata_override masks right half (99.0) to NaN while preserving left half (5.0)
        let p_nodata = sample_slot_plane(
            &ctx,
            &split,
            &SlotPlaneParams {
                src_band: 1,
                eff_bbox: bounds,
                eff_crs: &CrsModel::Geographic,
                w: 4,
                h: 4,
                poly_mask: None,
                resample: ResampleMode::Nearest,
                nodata_override: Some(99.0),
                return_mask: true,
                sub_unscale: false,
                ortho: &ortho,
                native_preview: false,
            },
        )
        .await
        .unwrap();
        for y in 0..4 {
            assert!((p_nodata[y * 4] - 5.0).abs() < 1e-4);
            assert!((p_nodata[y * 4 + 1] - 5.0).abs() < 1e-4);
            assert!(p_nodata[y * 4 + 2].is_nan());
            assert!(p_nodata[y * 4 + 3].is_nan());
        }

        // poly_mask restricts valid pixels to the left half [0..4, 0..8]
        let gj = serde_json::json!({
            "type": "Polygon",
            "coordinates": [[[0.0, 0.0], [4.0, 0.0], [4.0, 8.0], [0.0, 8.0], [0.0, 0.0]]]
        });
        let (pm, _) = PolygonMask::from_geojson(&gj).unwrap();
        let p_poly = sample_slot_plane(
            &ctx,
            &twoband,
            &SlotPlaneParams {
                src_band: 1,
                eff_bbox: bounds,
                eff_crs: &CrsModel::Geographic,
                w: 4,
                h: 4,
                poly_mask: Some(&pm),
                resample: ResampleMode::Nearest,
                nodata_override: None,
                return_mask: true,
                sub_unscale: false,
                ortho: &ortho,
                native_preview: false,
            },
        )
        .await
        .unwrap();
        assert!(p_poly[0].is_finite(), "inside polygon must be finite");
        assert!(p_poly[3].is_nan(), "outside polygon must be NaN");
    }

    #[tokio::test]
    async fn resolve_expr_footprint_mask_union_intersection_constant_and_cache() {
        let store = MemoryByteStore::new();
        // Left asset covers [0..4, 0..4]; right asset covers [2..6, 0..4].
        // Over combined bbox [0..6, 0..4] at width=6, height=2:
        //   cols 0..2 -> left only
        //   cols 2..4 -> overlap
        //   cols 4..6 -> right only
        store.insert("mem://left.tif", make_const_cog_bytes(16, 16, [0.0, 0.0, 4.0, 4.0], &[10.0]));
        store.insert("mem://right.tif", make_const_cog_bytes(16, 16, [2.0, 0.0, 6.0, 4.0], &[20.0]));
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let assets: Vec<StacRasterAsset<MemoryByteStore>> = vec![
            StacRasterAsset::Cog(ctx.open_cog("mem://left.tif").await.unwrap()),
            StacRasterAsset::Cog(ctx.open_cog("mem://right.tif").await.unwrap()),
        ];

        let mask_band = RenderStyle::ExprVm {
            prog: ExprProgram::compile("1").unwrap(),
            rescale: (0.0, 1.0),
            colormap: ColormapName::Grayscale,
        };
        let ortho = OrthoOptions::default();
        let params = SlotFootprintParams {
            eff_bbox: [0.0, 0.0, 6.0, 4.0],
            dst_affine: None,
            eff_crs: &CrsModel::Geographic,
            w: 6,
            h: 2,
            poly_mask: None,
            mask_band: &mask_band,
            ortho: &ortho,
        };

        let prog = ExprProgram::compile("b1 + b2").unwrap();
        let mut cache = Vec::new();
        let union_mask = resolve_expr_footprint_mask(&ctx, &assets, &prog, &params, &mut cache)
            .await
            .unwrap();
        assert_eq!(union_mask.len(), 12);
        assert!(union_mask.iter().all(|&v| v), "union should cover all 6 columns");
        assert_eq!(cache.len(), 2, "both slots should be cached once");

        let inter_mask = resolve_expr_footprint_mask_with_mode(
            &ctx,
            &assets,
            &prog,
            &params,
            EpochFootprintMode::Intersection,
            &mut cache,
        )
        .await
        .unwrap();
        assert_eq!(cache.len(), 2, "second call should reuse cache");
        for row in 0..2 {
            let r = &inter_mask[row * 6..(row + 1) * 6];
            assert_eq!(r, &[false, false, true, true, false, false]);
        }

        // Constant expression (empty used_bands) falls back to slot 0 footprint
        let const_prog = ExprProgram::compile("1").unwrap();
        let mut const_cache = Vec::new();
        let const_mask = resolve_expr_footprint_mask_with_mode(
            &ctx,
            &assets,
            &const_prog,
            &params,
            EpochFootprintMode::Union,
            &mut const_cache,
        )
        .await
        .unwrap();
        assert_eq!(const_cache.len(), 1);
        assert_eq!(const_cache[0].0, 0);
        for row in 0..2 {
            let r = &const_mask[row * 6..(row + 1) * 6];
            assert_eq!(r, &[true, true, true, true, false, false]);
        }

        // Repeated band reference deduplicates slot lookup & respects pre-populated cache
        let dup_prog = ExprProgram::compile("b1 + b1").unwrap();
        let custom_mask = vec![false; 12];
        let mut pre_cache = vec![(0usize, custom_mask.clone())];
        let cached_out =
            resolve_expr_footprint_mask(&ctx, &assets, &dup_prog, &params, &mut pre_cache)
                .await
                .unwrap();
        assert_eq!(pre_cache.len(), 1);
        assert_eq!(cached_out, custom_mask);
    }

    #[tokio::test]
    async fn read_mixed_raster_geobox_empty_assets_and_out_of_range_errors() {
        let bounds = [0.0, 0.0, 4.0, 4.0];
        let store = MemoryByteStore::new();
        store.insert("mem://a1.tif", make_const_cog_bytes(4, 4, bounds, &[10.0]));
        store.insert("mem://a2.tif", make_const_cog_bytes(4, 4, bounds, &[20.0]));
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let assets: Vec<StacRasterAsset<MemoryByteStore>> = vec![
            StacRasterAsset::Cog(ctx.open_cog("mem://a1.tif").await.unwrap()),
            StacRasterAsset::Cog(ctx.open_cog("mem://a2.tif").await.unwrap()),
        ];
        let geobox = GeoBox::from_bbox(bounds, CrsModel::Geographic, 4, 4).unwrap();

        // Empty assets
        let empty: Vec<StacRasterAsset<MemoryByteStore>> = Vec::new();
        let err = read_mixed_raster_geobox(&ctx, &empty, None, &[], &geobox, &ReadOpts::default())
            .await
            .unwrap_err();
        assert!(matches!(&err, TilerError::BadRequest(msg) if msg.contains("no STAC assets")));

        // Out-of-range selections across every BandSelection variant
        let bad_selections = vec![
            BandSelection::Indices(vec![0]),
            BandSelection::Indices(vec![3]),
            BandSelection::Speckle {
                bands_1based: vec![3],
                algorithm: SpeckleAlgorithm::Lee { window: 3, looks: 1.0, to_db: false },
                post: None,
            },
            BandSelection::Complex { band_1based: 3, mode: None },
            BandSelection::ComplexCoherence { bands_1based: [1, 3], window: 3 },
            BandSelection::Pansharpen {
                bands_1based: [1, 2, 3, 4, 0],
                band_count: 4,
                params: PansharpenParams::default(),
                ms_resample: ResampleMode::Bilinear,
            },
            BandSelection::Expr(ExprProgram::compile("b3").unwrap()),
            BandSelection::ExprMulti(vec![
                ExprProgram::compile("b1").unwrap(),
                ExprProgram::compile("b4").unwrap(),
            ]),
        ];
        for sel in bad_selections {
            let opts = ReadOpts { bands: sel, ..Default::default() };
            let res = read_mixed_raster_geobox(&ctx, &assets, None, &[], &geobox, &opts).await;
            assert!(
                matches!(res, Err(TilerError::BadRequest(_))),
                "expected BadRequest, got {res:?}"
            );
        }
    }

    #[tokio::test]
    async fn read_mixed_raster_geobox_all_indices_slot_bands_and_names() {
        let bounds = [0.0, 0.0, 8.0, 8.0];
        let store = MemoryByteStore::new();
        // Mixed resolutions: 8x8 two-band COG + 4x4 single-band split COG
        store.insert("mem://hi.tif", make_const_cog_bytes(8, 8, bounds, &[10.0, 75.0]));
        store.insert("mem://lo.tif", make_split_cog_bytes(4, 4, bounds, 20.0, 99.0));
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let assets: Vec<StacRasterAsset<MemoryByteStore>> = vec![
            StacRasterAsset::Cog(ctx.open_cog("mem://hi.tif").await.unwrap()),
            StacRasterAsset::Cog(ctx.open_cog("mem://lo.tif").await.unwrap()),
        ];
        let geobox = GeoBox::from_bbox(bounds, CrsModel::Geographic, 4, 4).unwrap();

        // BandSelection::All with slot_bands=[2, 1] and partial slot_names=["nir"]
        let opts = ReadOpts {
            bands: BandSelection::All,
            resample: ResampleMode::Nearest,
            ..Default::default()
        };
        let buf = read_mixed_raster_geobox(
            &ctx,
            &assets,
            Some(&[2, 1]),
            &["nir".to_string()],
            &geobox,
            &opts,
        )
        .await
        .unwrap();
        assert!(matches!(buf.mask, RasterMask::AllValid));
        assert_eq!(buf.band_meta.len(), 2);
        assert_eq!(buf.band_meta[0].name, "nir");
        assert_eq!(buf.band_meta[1].name, "b2");
        assert_eq!(buf.band_meta[0].source_sample_type, SampleType::Float32);
        assert!(buffer_band_f32(&buf, 0).iter().all(|&v| (v - 75.0).abs() < 1e-4));

        // BandSelection::Indices([2, 1]) reorders output and nodata_override masks 99.0 -> AlphaU8
        let opts_idx = ReadOpts {
            bands: BandSelection::Indices(vec![2, 1]),
            resample: ResampleMode::Nearest,
            nodata_override: Some(99.0),
            ..Default::default()
        };
        let buf_idx = read_mixed_raster_geobox(
            &ctx,
            &assets,
            Some(&[2, 1]),
            &["nir".to_string(), "scl".to_string()],
            &geobox,
            &opts_idx,
        )
        .await
        .unwrap();
        assert_eq!(buf_idx.band_meta[0].name, "scl");
        assert_eq!(buf_idx.band_meta[1].name, "nir");
        match &buf_idx.mask {
            RasterMask::AlphaU8(alpha) => {
                // Left half (val=20.0) valid, right half (val=99.0 == nodata) invalid
                assert_eq!(alpha[0], 255);
                assert_eq!(alpha[3], 0);
            }
            other => panic!("expected AlphaU8 mask with nodata_override, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn read_mixed_raster_geobox_expr_expr_multi_halo_and_reprojection() {
        let bounds = [0.0, 0.0, 8.0, 8.0];
        let store = MemoryByteStore::new();
        store.insert("mem://red.tif", make_const_cog_bytes(8, 8, bounds, &[10.0]));
        store.insert("mem://nir.tif", make_const_cog_bytes(4, 4, bounds, &[30.0]));
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let assets: Vec<StacRasterAsset<MemoryByteStore>> = vec![
            StacRasterAsset::Cog(ctx.open_cog("mem://red.tif").await.unwrap()),
            StacRasterAsset::Cog(ctx.open_cog("mem://nir.tif").await.unwrap()),
        ];
        let geobox = GeoBox::from_bbox([1.0, 1.0, 7.0, 7.0], CrsModel::Geographic, 4, 4).unwrap();

        // Single Expr (NDVI = (30 - 10) / (30 + 10) = 0.5)
        let ndvi = read_mixed_raster_geobox(
            &ctx,
            &assets,
            None,
            &[],
            &geobox,
            &ReadOpts {
                bands: BandSelection::Expr(ExprProgram::compile("(b2 - b1) / (b2 + b1)").unwrap()),
                resample: ResampleMode::Nearest,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(ndvi.band_meta.len(), 1);
        assert_eq!(ndvi.band_meta[0].name, "expr1");
        assert!(buffer_band_f32(&ndvi, 0).iter().all(|&v| (v - 0.5).abs() < 1e-5));

        // ExprMulti
        let multi = read_mixed_raster_geobox(
            &ctx,
            &assets,
            None,
            &[],
            &geobox,
            &ReadOpts {
                bands: BandSelection::ExprMulti(vec![
                    ExprProgram::compile("b1 + b2").unwrap(),
                    ExprProgram::compile("b2 - b1").unwrap(),
                ]),
                resample: ResampleMode::Nearest,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(multi.band_meta.len(), 2);
        assert_eq!(multi.band_meta[0].name, "expr1");
        assert_eq!(multi.band_meta[1].name, "expr2");
        assert!(buffer_band_f32(&multi, 0).iter().all(|&v| (v - 40.0).abs() < 1e-4));
        assert!(buffer_band_f32(&multi, 1).iter().all(|&v| (v - 20.0).abs() < 1e-4));

        // Focal halo Expr (`focal_mean(b1, 3)`) pads work_geobox and crops back to 4x4
        let halo_expr = read_mixed_raster_geobox(
            &ctx,
            &assets,
            None,
            &[],
            &geobox,
            &ReadOpts {
                bands: BandSelection::Expr(ExprProgram::compile("focal_mean(b1, 3)").unwrap()),
                resample: ResampleMode::Nearest,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!((halo_expr.geobox.width, halo_expr.geobox.height), (4, 4));
        let halo_vals = buffer_band_f32(&halo_expr, 0);
        assert_eq!(halo_vals.len(), 16);
        assert!(halo_vals.iter().all(|&v| (v - 10.0).abs() < 1e-4));

        // Cross-CRS reprojection: read EPSG:4326 assets into an EPSG:3857 GeoBox
        let merc_geobox = GeoBox::from_bbox_epsg(
            [111_319.49, 111_325.14, 779_236.44, 781_200.0],
            3857,
            4,
            4,
        )
        .unwrap();
        let merc_buf = read_mixed_raster_geobox(
            &ctx,
            &assets,
            None,
            &[],
            &merc_geobox,
            &ReadOpts {
                bands: BandSelection::Expr(ExprProgram::compile("b1 + b2").unwrap()),
                resample: ResampleMode::Nearest,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(merc_buf.geobox.crs, merc_geobox.crs);
        assert!(buffer_band_f32(&merc_buf, 0).iter().all(|&v| (v - 40.0).abs() < 1e-4));
    }

    #[tokio::test]
    async fn read_mixed_raster_geobox_rejects_unsupported_ops_with_zero_fetches() {
        let bounds = [0.0, 0.0, 8.0, 8.0];
        let store = MemoryByteStore::new();
        for i in 1..=4 {
            store.insert(
                format!("mem://a{i}.tif"),
                make_const_cog_bytes(4, 4, bounds, &[i as f32 * 10.0]),
            );
        }
        let ctx = TilerContext::new(store.clone(), 4 * 1024 * 1024);
        let assets: Vec<StacRasterAsset<MemoryByteStore>> = vec![
            StacRasterAsset::Cog(ctx.open_cog("mem://a1.tif").await.unwrap()),
            StacRasterAsset::Cog(ctx.open_cog("mem://a2.tif").await.unwrap()),
            StacRasterAsset::Cog(ctx.open_cog("mem://a3.tif").await.unwrap()),
            StacRasterAsset::Cog(ctx.open_cog("mem://a4.tif").await.unwrap()),
        ];
        let geobox = GeoBox::from_bbox([1.0, 1.0, 7.0, 7.0], CrsModel::Geographic, 4, 4).unwrap();

        let unsupported = vec![
            BandSelection::Speckle {
                bands_1based: vec![1],
                algorithm: SpeckleAlgorithm::Lee { window: 3, looks: 1.0, to_db: false },
                post: None,
            },
            BandSelection::Complex { band_1based: 1, mode: None },
            BandSelection::ComplexCoherence { bands_1based: [1, 2], window: 3 },
            BandSelection::Pansharpen {
                bands_1based: [1, 2, 3, 4, 0],
                band_count: 4,
                params: PansharpenParams::default(),
                ms_resample: ResampleMode::Bilinear,
            },
        ];

        store.reset_counters();
        for sel in unsupported {
            let opts = ReadOpts {
                bands: sel,
                resample: ResampleMode::Nearest,
                ..Default::default()
            };
            let res = read_mixed_raster_geobox(&ctx, &assets, None, &[], &geobox, &opts).await;
            assert!(
                matches!(res, Err(TilerError::NotImplemented(_))),
                "expected NotImplemented, got {res:?}"
            );
        }
        assert_eq!(store.requests(), 0, "unsupported ops must fail before fetching any slot planes");
        assert_eq!(store.bytes_read(), 0, "unsupported ops must read zero bytes");
    }

    #[tokio::test]
    async fn read_mixed_raster_geobox_working_mem_limit_fails_fast() {
        let bounds = [0.0, 0.0, 4.0, 4.0];
        let store = MemoryByteStore::new();
        store.insert("mem://a1.tif", make_const_cog_bytes(4, 4, bounds, &[10.0]));
        // Budget (1 MiB) < est (2048 * 1024 * 1 * 4 * 2 = 16 MiB) > WORKING_MEM_RESERVE_THRESHOLD (8 MiB)
        let ctx = TilerContext::new(store, 4 * 1024 * 1024)
            .with_working_mem(Arc::new(WorkingMemoryBudget::new(1024 * 1024)));
        let assets: Vec<StacRasterAsset<MemoryByteStore>> =
            vec![StacRasterAsset::Cog(ctx.open_cog("mem://a1.tif").await.unwrap())];
        let geobox = GeoBox::from_bbox(bounds, CrsModel::Geographic, 2048, 1024).unwrap();

        let err = read_mixed_raster_geobox(&ctx, &assets, None, &[], &geobox, &ReadOpts::default())
            .await
            .unwrap_err();
        assert!(
            matches!(err, TilerError::Work(cogzilla_raster::WorkError::TooLarge { .. })),
            "expected WorkError::TooLarge when working_mem budget is exceeded, got {err:?}"
        );
    }

    #[tokio::test]
    async fn render_multi_asset_and_mixed_raster_bbox_cog_paths() {
        let bounds = [0.0, 0.0, 8.0, 8.0];
        let store = MemoryByteStore::new();
        store.insert("mem://b1.tif", make_const_cog_bytes(8, 8, bounds, &[10.0, 50.0]));
        store.insert("mem://b2.tif", make_const_cog_bytes(4, 4, bounds, &[25.0]));
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let c1 = ctx.open_cog("mem://b1.tif").await.unwrap();
        let c2 = ctx.open_cog("mem://b2.tif").await.unwrap();
        let ortho = OrthoOptions::default();

        // render_multi_asset_bbox_with_ortho selecting band 2 of c1 (50.0) + band 1 of c2 (25.0)
        let style_add = RenderStyle::ExprVm {
            prog: ExprProgram::compile("b1 + b2").unwrap(),
            rescale: (0.0, 100.0),
            colormap: ColormapName::Grayscale,
        };
        let req = BboxRenderRequest {
            bbox: bounds,
            dst_crs: &CrsModel::Geographic,
            native_preview: false,
            width: 4,
            height: 4,
            poly_mask: None,
            style: &style_add,
            resample: ResampleMode::Nearest,
            format: OutputFormat::RawF32,
            nodata_override: None,
            custom_lut: None,
            color_formula: None,
            return_mask: true,
            unscale: false,
            ortho: &ortho,
        };
        let raw = render_multi_asset_bbox_with_ortho(
            &ctx,
            &[Arc::clone(&c1), Arc::clone(&c2)],
            &[2, 1],
            &req,
        )
        .await
        .unwrap();
        let vals = le_bytes_to_f32_vec(&raw, 16);
        assert!(vals.iter().all(|&v| (v - 75.0).abs() < 1e-4));

        // render_mixed_raster_bbox_with_ortho with ExprVm where(...) + constant + native_preview
        let assets: Vec<StacRasterAsset<MemoryByteStore>> =
            vec![StacRasterAsset::Cog(c1), StacRasterAsset::Cog(c2)];
        let style_where = RenderStyle::ExprVm {
            prog: ExprProgram::compile("where(b1 > 0, b1 + b2, 0)").unwrap(),
            rescale: (0.0, 100.0),
            colormap: ColormapName::Grayscale,
        };
        let raw_where = render_mixed_raster_bbox_with_ortho(
            &ctx,
            &assets,
            &BboxRenderRequest { style: &style_where, native_preview: true, ..req },
            Some(&[1, 1]),
        )
        .await
        .unwrap();
        let vals_where = le_bytes_to_f32_vec(&raw_where, 16);
        assert!(vals_where.iter().all(|&v| (v - 35.0).abs() < 1e-4));

        // ExprMulti with 2 expressions (one constant to exercise footprint mask path)
        let style_multi = RenderStyle::ExprMulti {
            progs: vec![
                ExprProgram::compile("b1 + b2").unwrap(),
                ExprProgram::compile("7").unwrap(),
            ],
        };
        let raw_multi = render_mixed_raster_bbox_with_ortho(
            &ctx,
            &assets,
            &BboxRenderRequest { style: &style_multi, ..req },
            Some(&[1, 1]),
        )
        .await
        .unwrap();
        let vals_multi = le_bytes_to_f32_vec(&raw_multi, 32);
        assert!(vals_multi[..16].iter().all(|&v| (v - 35.0).abs() < 1e-4));
        assert!(vals_multi[16..].iter().all(|&v| (v - 7.0).abs() < 1e-4));

        // Tight working_mem budget fails fast with WorkError::TooLarge before sampling
        // (1024 * 1024 * 2 planes * 4 * 2 = 16 MiB > WORKING_MEM_RESERVE_THRESHOLD)
        let tight_ctx = TilerContext::new(MemoryByteStore::new(), 1024 * 1024)
            .with_working_mem(Arc::new(WorkingMemoryBudget::new(1024 * 1024)));
        let err = render_mixed_raster_bbox_with_ortho(
            &tight_ctx,
            &assets,
            &BboxRenderRequest { width: 1024, height: 1024, ..req },
            None,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err, TilerError::Work(cogzilla_raster::WorkError::TooLarge { .. })),
            "expected WorkError::TooLarge, got {err:?}"
        );
    }

    #[cfg(feature = "zarr")]
    #[tokio::test]
    async fn zarr_and_mixed_cog_zarr_sampling_footprint_read_and_render() {
        let bounds = [0.0, 0.0, 8.0, 8.0];
        let store = MemoryByteStore::new();
        store.insert("mem://cog.tif", make_const_cog_bytes(8, 8, bounds, &[10.0]));
        insert_const_zarr_v2(&store, "mem://grid.zarr", bounds, 25.0);
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);

        let cog_asset =
            StacRasterAsset::<MemoryByteStore>::Cog(ctx.open_cog("mem://cog.tif").await.unwrap());
        let zarr_opened = crate::zarr::open_zarr_asset(
            &ctx.store,
            &ctx.zarr_caches,
            "mem://grid.zarr",
            &crate::zarr::ZarrAssetOpenOpts {
                variable_hint: Some("temp"),
                group_hint: None,
                sel: &[],
                bidx_0based: None,
                decode_times: true,
                cube_vars_hint: None,
                require_pinned: true,
            },
        )
        .await
        .unwrap();
        let zarr_asset = StacRasterAsset::Zarr(zarr_opened);
        let ortho = OrthoOptions::default();

        // 1. Direct Zarr plane sampling
        let z_plane = sample_slot_plane(
            &ctx,
            &zarr_asset,
            &SlotPlaneParams {
                src_band: 1,
                eff_bbox: bounds,
                eff_crs: &CrsModel::Geographic,
                w: 4,
                h: 4,
                poly_mask: None,
                resample: ResampleMode::Nearest,
                nodata_override: None,
                return_mask: true,
                sub_unscale: false,
                ortho: &ortho,
                native_preview: false,
            },
        )
        .await
        .unwrap();
        assert_eq!(z_plane.len(), 16);
        assert!(z_plane.iter().all(|&v| (v - 25.0).abs() < 1e-4));

        // 2. Direct Zarr footprint sampling
        let mask_band = RenderStyle::ExprVm {
            prog: ExprProgram::compile("1").unwrap(),
            rescale: (0.0, 1.0),
            colormap: ColormapName::Grayscale,
        };
        let z_fp = zarr_asset
            .sample_footprint_preleased(
                &ctx,
                &SlotFootprintParams {
                    eff_bbox: bounds,
                    dst_affine: None,
                    eff_crs: &CrsModel::Geographic,
                    w: 4,
                    h: 4,
                    poly_mask: None,
                    mask_band: &mask_band,
                    ortho: &ortho,
                },
            )
            .await
            .unwrap();
        assert_eq!(z_fp.len(), 16);
        assert!(z_fp.iter().all(|&v| v));

        // 3. Mixed COG + Zarr read_mixed_raster_geobox
        let assets = vec![cog_asset, zarr_asset.clone()];
        let geobox = GeoBox::from_bbox(bounds, CrsModel::Geographic, 4, 4).unwrap();
        let buf = read_mixed_raster_geobox(
            &ctx,
            &assets,
            None,
            &["cog".into(), "zarr".into()],
            &geobox,
            &ReadOpts {
                bands: BandSelection::Expr(ExprProgram::compile("b1 + b2").unwrap()),
                resample: ResampleMode::Nearest,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert!(buffer_band_f32(&buf, 0).iter().all(|&v| (v - 35.0).abs() < 1e-4));

        // 4. Mixed COG + Zarr render_mixed_raster_bbox_with_ortho (ExprVm + native_preview on Zarr)
        let style_add = RenderStyle::ExprVm {
            prog: ExprProgram::compile("b1 + b2").unwrap(),
            rescale: (0.0, 100.0),
            colormap: ColormapName::Grayscale,
        };
        let req = BboxRenderRequest {
            bbox: bounds,
            dst_crs: &CrsModel::Geographic,
            native_preview: false,
            width: 4,
            height: 4,
            poly_mask: None,
            style: &style_add,
            resample: ResampleMode::Nearest,
            format: OutputFormat::RawF32,
            nodata_override: None,
            custom_lut: None,
            color_formula: None,
            return_mask: true,
            unscale: false,
            ortho: &ortho,
        };
        let raw = render_mixed_raster_bbox_with_ortho(&ctx, &assets, &req, None).await.unwrap();
        let vals = le_bytes_to_f32_vec(&raw, 16);
        assert!(vals.iter().all(|&v| (v - 35.0).abs() < 1e-4));

        let style_single = RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 100.0),
            colormap: ColormapName::Grayscale,
        };
        let z_native = render_mixed_raster_bbox_with_ortho(
            &ctx,
            &[zarr_asset],
            &BboxRenderRequest { style: &style_single, native_preview: true, ..req },
            None,
        )
        .await
        .unwrap();
        let z_vals = le_bytes_to_f32_vec(&z_native, 16);
        assert!(z_vals.iter().all(|&v| (v - 25.0).abs() < 1e-4));

        // 5. Pansharpen rejects non-COG assets
        let style_pan = RenderStyle::Pansharpen {
            bands_1based: [1, 2, 1, 2, 0],
            band_count: 4,
            params: PansharpenParams::default(),
            ms_resample: ResampleMode::Bilinear,
            rescale_min: [0.0; 3],
            rescale_max: [100.0; 3],
        };
        let err = render_mixed_raster_bbox_with_ortho(
            &ctx,
            &assets,
            &BboxRenderRequest { style: &style_pan, ..req },
            None,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(&err, TilerError::BadRequest(msg) if msg.contains("pansharpen algorithm requires COG assets")),
            "expected pansharpen COG-only BadRequest, got {err:?}"
        );
    }

    #[tokio::test]
    async fn read_mixed_raster_geobox_rejects_non_north_up_and_vector_sample_allows_axis_aligned() {
        use cogzilla_raster::Affine2D;

        let bounds = [0.0, 0.0, 4.0, 4.0];
        let store = MemoryByteStore::new();
        store.insert("mem://nu1.tif", make_const_cog_bytes(4, 4, bounds, &[10.0]));
        store.insert("mem://nu2.tif", make_const_cog_bytes(4, 4, bounds, &[20.0]));
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let assets: Vec<StacRasterAsset<MemoryByteStore>> = vec![
            StacRasterAsset::Cog(ctx.open_cog("mem://nu1.tif").await.unwrap()),
            StacRasterAsset::Cog(ctx.open_cog("mem://nu2.tif").await.unwrap()),
        ];

        let south_up = GeoBox::new(
            CrsModel::Geographic,
            Affine2D { a: 1.0, b: 0.0, c: 0.0, d: 0.0, e: 1.0, f: 0.0 },
            4,
            4,
        )
        .unwrap();
        let x_flipped = GeoBox::new(
            CrsModel::Geographic,
            Affine2D { a: -1.0, b: 0.0, c: 4.0, d: 0.0, e: -1.0, f: 4.0 },
            4,
            4,
        )
        .unwrap();
        let rotated = GeoBox::new(
            CrsModel::Geographic,
            Affine2D { a: 0.0, b: 1.0, c: 0.0, d: -1.0, e: 0.0, f: 4.0 },
            4,
            4,
        )
        .unwrap();

        let opts = ReadOpts::default();
        let names = vec!["b1".to_string(), "b2".to_string()];
        // All-COG stacks support south-up, x-flipped, and rotated GeoBoxes.
        for (label, gb) in [("south_up", &south_up), ("x_flipped", &x_flipped), ("rotated", &rotated)] {
            let buf = read_mixed_raster_geobox(&ctx, &assets, None, &names, gb, &opts)
                .await
                .unwrap_or_else(|e| panic!("{label}: expected Ok for all-COG, got {e:?}"));
            assert_eq!(buf.geobox.affine, gb.affine);
            assert!(buf.band_f32_slice(0).unwrap().iter().all(|&v| (v - 10.0).abs() < 1e-4));
            assert!(buf.band_f32_slice(1).unwrap().iter().all(|&v| (v - 20.0).abs() < 1e-4));
        }

        // Mixed COG+Zarr stacks still reject non-north-up GeoBoxes before sampling.
        #[cfg(feature = "zarr")]
        {
            let zstore = MemoryByteStore::new();
            insert_const_zarr_v2(&zstore, "mem://z_nu.zarr", bounds, 30.0);
            let zctx = TilerContext::new(zstore, 4 * 1024 * 1024);
            let zarr = crate::zarr::open_zarr_asset(
                &zctx.store,
                &zctx.zarr_caches,
                "mem://z_nu.zarr",
                &crate::zarr::ZarrAssetOpenOpts {
                    variable_hint: Some("temp"),
                    group_hint: None,
                    sel: &[],
                    bidx_0based: None,
                    decode_times: true,
                    cube_vars_hint: None,
                    require_pinned: true,
                },
            )
            .await
            .unwrap();
            let mixed: Vec<StacRasterAsset<MemoryByteStore>> =
                vec![assets[0].clone(), StacRasterAsset::Zarr(zarr)];
            for (label, gb) in [("south_up", &south_up), ("rotated", &rotated)] {
                let err = read_mixed_raster_geobox(&ctx, &mixed, None, &names, gb, &opts)
                    .await
                    .unwrap_err();
                assert!(
                    matches!(err, TilerError::NotImplemented(_)),
                    "mixed COG+Zarr {label}: expected NotImplemented, got {err:?}"
                );
            }
        }

        // Halo + footprint parity on a rotated GeoBox over heterogeneous COGs, plus padded >4096 guard.
        let mut ramp_raw = Vec::with_capacity(16 * 4);
        for r in 0..4u32 {
            for c in 0..4u32 {
                ramp_raw.extend_from_slice(&((r * 10 + c) as f32).to_le_bytes());
            }
        }
        let ramp_tif = write_geotiff_typed_f32_chw_with_options(
            &ramp_raw,
            SampleType::Float32,
            None,
            None,
            |v| v,
            GeoTiffGridSpec {
                width: 4,
                height: 4,
                bbox: bounds,
                epsg: 4326,
                return_mask: false,
                options: GeoTiffWriteOptions::default(),
            },
        )
        .to_vec();
        let left_half_tif = make_const_cog_bytes(2, 4, [0.0, 0.0, 2.0, 4.0], &[5.0]);
        let hstore = MemoryByteStore::new();
        hstore.insert("mem://hramp.tif", ramp_tif);
        hstore.insert("mem://hleft.tif", left_half_tif);
        let hctx = TilerContext::new(hstore, 4 * 1024 * 1024);
        let hassets: Vec<StacRasterAsset<MemoryByteStore>> = vec![
            StacRasterAsset::Cog(hctx.open_cog("mem://hramp.tif").await.unwrap()),
            StacRasterAsset::Cog(hctx.open_cog("mem://hleft.tif").await.unwrap()),
        ];
        // Focal mean(b1, 3) on rotated 2x2 center matches interior of rotated 4x4 grid.
        let rot_center = GeoBox::new(
            CrsModel::Geographic,
            Affine2D { a: 0.0, b: 1.0, c: 1.0, d: -1.0, e: 0.0, f: 3.0 },
            2,
            2,
        )
        .unwrap();
        let focal_prog = ExprProgram::compile("focal_mean(b1, 1)").unwrap();
        let focal_buf = read_mixed_raster_geobox(
            &hctx,
            &hassets,
            None,
            &names,
            &rot_center,
            &ReadOpts {
                bands: BandSelection::Expr(focal_prog.clone()),
                resample: ResampleMode::Nearest,
                ..ReadOpts::default()
            },
        )
        .await
        .unwrap();
        let got_focal = focal_buf.band_f32_slice(0).unwrap();
        // In rotated coords, (c=0,r=0) -> source (col=1,row=1)=11; 3x3 mean around (1,1) is 11.0;
        // (c=1,r=0) -> source (1,2)=21 -> mean 21.0; (c=0,r=1) -> (2,1)=12 -> mean 12.0; (1,1) -> (2,2)=22.
        for (i, &exp) in [11.0f32, 21.0, 12.0, 22.0].iter().enumerate() {
            assert!((got_focal[i] - exp).abs() < 1e-4, "rotated focal[{i}]: got {}, exp {exp}", got_focal[i]);
        }

        // Footprint mask for constant expr on partial-coverage rotated slot: only x in [0,2] -> rows 0..2 valid.
        let ortho = crate::ortho::OrthoOptions::default();
        let const_style = RenderStyle::ExprVm {
            prog: ExprProgram::compile("7").unwrap(),
            rescale: (0.0, 10.0),
            colormap: cogzilla_kernel::ColormapName::Grayscale,
        };
        let raw_const = crate::bbox::mixed_grid::render_asset_slots_bbox_with_ortho_and_affine(
            &hctx,
            &[hassets[1].clone()],
            &crate::bbox::BboxRenderRequest {
                bbox: rotated.bounds(),
                dst_crs: &rotated.crs,
                native_preview: false,
                width: 4,
                height: 4,
                poly_mask: None,
                style: &const_style,
                resample: ResampleMode::Nearest,
                format: cogzilla_kernel::OutputFormat::RawF32,
                nodata_override: None,
                custom_lut: None,
                color_formula: None,
                return_mask: true,
                unscale: false,
                ortho: &ortho,
            },
            None,
            Some(rotated.affine),
        )
        .await
        .unwrap();
        let const_vals = le_bytes_to_f32_vec(&raw_const, 16);
        for r in 0..4 {
            for c in 0..4 {
                let v = const_vals[r * 4 + c];
                if r < 2 {
                    assert!((v - 7.0).abs() < 1e-4, "rotated const ({c},{r}) expected 7, got {v}");
                } else {
                    assert!(v.is_nan(), "rotated const ({c},{r}) expected NaN, got {v}");
                }
            }
        }

        // Mixed-halo ExprMulti (`focal_mean(b1, 1)` + `focal_mean(b1, 2)`) must crop the radius-1
        // input instead of panicking on mismatched halo dimensions.
        let mixed_halo_buf = read_mixed_raster_geobox(
            &hctx,
            &hassets,
            None,
            &names,
            &rot_center,
            &ReadOpts {
                bands: BandSelection::ExprMulti(vec![
                    focal_prog.clone(),
                    ExprProgram::compile("focal_mean(b1, 2)").unwrap(),
                ]),
                resample: ResampleMode::Nearest,
                ..ReadOpts::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(mixed_halo_buf.band_f32_slice(0).unwrap(), got_focal);

        // read_mixed_raster_geobox constant expr on partial-coverage rotated slot matches render footprint
        // (and 2x upsample verifies [-0.5, size - 0.5) center-indexed bounds don't drop left/top edges).
        let read_const = read_mixed_raster_geobox(
            &hctx,
            &[hassets[1].clone()],
            None,
            &["b1".into()],
            &rotated,
            &ReadOpts {
                bands: BandSelection::Expr(ExprProgram::compile("7").unwrap()),
                resample: ResampleMode::Nearest,
                ..ReadOpts::default()
            },
        )
        .await
        .unwrap();
        let read_const_vals = read_const.band_f32_slice(0).unwrap();
        for r in 0..4 {
            for c in 0..4 {
                let v = read_const_vals[r * 4 + c];
                if r < 2 {
                    assert!((v - 7.0).abs() < 1e-4, "read rotated const ({c},{r}) expected 7, got {v}");
                } else {
                    assert!(v.is_nan(), "read rotated const ({c},{r}) expected NaN, got {v}");
                }
            }
        }
        let rot_2x = GeoBox::new(
            CrsModel::Geographic,
            Affine2D { a: 0.0, b: 0.5, c: 0.0, d: -0.5, e: 0.0, f: 4.0 },
            8,
            4,
        )
        .unwrap();
        let up_const = read_mixed_raster_geobox(
            &hctx,
            &[hassets[1].clone()],
            None,
            &["b1".into()],
            &rot_2x,
            &ReadOpts {
                bands: BandSelection::Expr(ExprProgram::compile("7").unwrap()),
                resample: ResampleMode::Nearest,
                ..ReadOpts::default()
            },
        )
        .await
        .unwrap();
        assert!(
            up_const.band_f32_slice(0).unwrap().iter().all(|&v| (v - 7.0).abs() < 1e-4),
            "2x upsampled constant expr must cover all 8x4 pixels inside [0,2]x[0,4]"
        );

        // 4096x1 target + halo=1 -> padded 4098 > 4096 must fail fast with BadRequest.
        let edge_4096 = GeoBox::from_bbox(bounds, CrsModel::Geographic, 4096, 1).unwrap();
        let err_halo = read_mixed_raster_geobox(
            &hctx,
            &hassets,
            None,
            &names,
            &edge_4096,
            &ReadOpts {
                bands: BandSelection::Expr(focal_prog),
                ..ReadOpts::default()
            },
        )
        .await
        .unwrap_err();
        assert!(matches!(err_halo, TilerError::BadRequest(_)), "expected BadRequest, got {err_halo:?}");

        // Vector sampling allows axis-aligned grids (producing canonical north-up sample GeoBoxes)
        // and rejects rotated/sheared grids.
        for (label, gb) in [("south_up", &south_up), ("x_flipped", &x_flipped)] {
            for corner_lattice in [false, true] {
                let sampled = crate::cog_reader::vector_sample_geobox(
                    gb,
                    crate::plan::VectorExtractMode::Contours,
                    corner_lattice,
                )
                .unwrap();
                assert!(
                    crate::plan::grid::ValidatedGrid::try_new(&sampled)
                        .unwrap()
                        .is_north_up(),
                    "{label} (corner_lattice={corner_lattice}): expected north-up sample GeoBox"
                );
            }
        }
        for corner_lattice in [false, true] {
            let verr = crate::cog_reader::vector_sample_geobox(
                &rotated,
                crate::plan::VectorExtractMode::Contours,
                corner_lattice,
            )
            .unwrap_err();
            assert!(
                matches!(verr, TilerError::NotImplemented(_)),
                "rotated (corner_lattice={corner_lattice}): expected NotImplemented, got {verr:?}"
            );
        }

        // A rectangular 8x4 grid over [0, 0, 4, 2] has 0.5-unit pixels on both axes. The corner
        // lattice is (W + 1) x (H + 1), with sample centers on the exact pixel corners; Polygonize
        // keeps pixel-center sampling even when corner_lattice is set.
        use crate::plan::VectorExtractMode::{Contours, Polygonize};
        let rect = GeoBox::from_bbox([0.0, 0.0, 4.0, 2.0], CrsModel::Geographic, 8, 4).unwrap();
        let lattice = crate::cog_reader::vector_sample_geobox(&rect, Contours, true).unwrap();
        assert_eq!((lattice.width, lattice.height), (9, 5));
        assert_eq!(lattice.bounds(), [-0.25, -0.25, 4.25, 2.25]);
        for corner_lattice in [false, true] {
            let poly = crate::cog_reader::vector_sample_geobox(&rect, Polygonize, corner_lattice).unwrap();
            assert_eq!((poly.width, poly.height, poly.bounds()), (8, 4, rect.bounds()));
        }
        // Polygonize accepts a single-row grid, which needs no 2x2 marching-squares cell.
        let row = GeoBox::from_bbox([0.0, 0.0, 4.0, 1.0], CrsModel::Geographic, 4, 1).unwrap();
        for corner_lattice in [false, true] {
            let out = crate::cog_reader::encode_vector_grid(
                vec![1.0, 1.0, 2.0, 2.0],
                &crate::cog_reader::EncodeVectorGridParams {
                    target_geobox: &row,
                    clip_bbox: row.bounds(),
                    grid_w: 4,
                    grid_h: 1,
                    mode: Polygonize,
                    spec: &crate::plan::ContourExtractSpec { increment: 1.0, minz: None, maxz: None, max_levels: 16 },
                    mvt_buffer: 0,
                    corner_lattice,
                    format: &crate::plan::TilerOutputFormat::GeoJson,
                    geojson_crs: None,
                },
            )
            .unwrap();
            let fc: serde_json::Value = serde_json::from_slice(&out.bytes).unwrap();
            assert_eq!(fc["features"].as_array().unwrap().len(), 2, "corner_lattice={corner_lattice}");
        }
    }
}
